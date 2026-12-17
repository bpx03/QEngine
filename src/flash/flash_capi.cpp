// C API of the Flash-Next engine for the server (server/qe_capi.h: tier 0, chunked prefill, cache, archive, monitor
// and the single functions). One sequence is resident on the GPUs; the other conversations wait in a host-RAM archive
// (KV segments + recurrent states, FLASH_KV_ARCHIVE_GB) and come back without a re-prefill; a new prompt starts from
// the longest cached prefix (the live sequence, an archived end state, or a checkpoint of the committed state at the
// system end / every FLASH_CKPT tokens / the prompt end - 1, or a pinned system-prompt prefix). The system-end
// checkpoint of every agent kind is also pinned (KV [0, system end) + its state) outside the archive's LRU, in its own
// host budget FLASH_PREFIX_GB: a full archive never makes the next agent of a known kind prefill its system prompt
// again (27B QE_PREFIX_GB). Built as libqflash.so.
#include "../env.h"
#include "../qe_log.h"
#include "../drv_gate.h"
#include "../disk_tier.h"
#include "ngram_ahead.h"
#include "../pool_order.h"
#include "../lk_budget.h"
#include "../slot_policy.h"
#include "../kernels/watchdog.cuh"
#include <optional>
#include <dirent.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <cerrno>
#include <csignal>
#include <limits.h>
#include <cuda_profiler_api.h>
#include <sys/mman.h>
#include <malloc.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cfloat>
#include <cmath>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <condition_variable>
#include <new>
#include <sstream>
#include <string>
#include <thread>
#include <future>
#include <unordered_set>
#include <vector>

#include "../json.h"
#include "flash.h"
#include "pp_plan.h"
#include "flash_pp.h"
#include "../kernels/comm_cache.h"
#include "card_probe.h"
#include "flash_steer.h"
#include "guard_rule.h"
#include "kv_evict.h"
#include "host_slabs.h"
#include "kv_disk.h"
#include "../host_mem.h"
#include "../host_budget.h"
[[noreturn]] void qe_wd_host_timeout(const char* what);  // kernels/watchdog.cu: report + exit 75
#include "../gpu_guard.h"
#include "../host_pressure.h"
#include "../gpu_diag.h"

using namespace flash;

namespace {
std::vector<std::string> split(const std::string& s, char c) {
    std::vector<std::string> v;
    std::string cur;
    for (char ch : s) {
        if (ch == c) { v.push_back(cur); cur.clear(); }
        else cur += ch;
    }
    if (!cur.empty()) v.push_back(cur);
    return v;
}

void ngram_row(const HostTables& ht, const std::vector<int>& h, int t, bf16* out) {
    // shifted token s is used iff no EOS sits in [t - s, t - 1] (the previous EOS ends the segment): only the two
    // previous positions decide (prefill-r4: the scan back to the last EOS was O(t) per token, O(n^2) per prompt:
    // 100K prompt 14 -> 60 ms of host time per 4K batch, serial with the GPU)
    // image rows (content ids >= kImgToken) hash as <|image_pad|>, like the HF / vLLM PLE input ids
    long long sh[3];
    sh[0] = dev_tok(h[t]);
    sh[1] = (t >= 1 && h[t - 1] != EOS) ? dev_tok(h[t - 1]) : EOS;
    sh[2] = (t >= 2 && h[t - 1] != EOS && h[t - 2] != EOS) ? dev_tok(h[t - 2]) : EOS;
    auto mul = [](long long a, long long b) { return (long long)((unsigned long long)a * (unsigned long long)b); };
    const long long big = mul(sh[0], ht.mult[0]) ^ mul(sh[1], ht.mult[1]);
    const long long tri = big ^ mul(sh[2], ht.mult[2]);
    for (int k = 0; k < PLE_HEADS; k++) {
        long long r = (k < 8 ? big : tri) % ht.vsz[k];
        if (r < 0) r += ht.vsz[k];
        const long long row = r + ht.voff[k];
        ht.row(row, out + k * PLE_DIM);
    }
}

// rows t0 .. t0 + m - 1 of the n-gram embedding (PLE input) in parallel: host reads of the n-gram table, serial with
// the GPU between prefill batches (prefill-r4)
// (persistent workers, ngram_ahead.h: no thread spawns per batch)
static void ngram_rows(const HostTables& ht, const std::vector<int>& h, int t0, int m, bf16* out,
                       const std::atomic<bool>* cancel = nullptr) {
    flash_ng::rows_par(h, t0, m, (unsigned short*)out, H, [&ht](const std::vector<int>& hh, int t, unsigned short* o) { ngram_row(ht, hh, t, (bf16*)o); },
                       cancel);
}

// ---------------------------------------------------------------- host memory of the KV archive
#ifdef _WIN32
// [win-arch-early] WDDM + FLASH_KV=ram: the archive's slabs are pinned synchronously BEFORE the model load
// (FLASH_ARCHIVE_EARLY, default 1 there, 0 elsewhere). Registered in the background after the load, they failed in
// 5 of 8 cold starts (2 cards, 1M context) part way, at 16.9 - 32.1 GB, with 79 - 94 GB mapped per card, with
// cudaErrorMemoryAllocation, and the next driver call failed too, so the engine ended the process. Not the mapping
// ceiling (pinned before the load the cards mapped 112 GB each, 3 of 3 starts clean), not the free VRAM (1 GB more
// margin, the pool charged to the registration reserve: still failed), not the process's working-set quota or commit
// (minimum working set 160 GB: failed; commit 152 of 291 GB at the failure). Stage 3 part D, logs\stage3\d_2x / d_6x
static bool archive_early() { return env_int("FLASH_ARCHIVE_EARLY", kv_ram_mode() ? 1 : 0) != 0; }
#endif
// Pinned slabs (THP 2 MB pages: 4 KB pages slow every driver call), pinned in the background after
// startup up to the archive budget and carved first-fit with coalescing; an allocation that finds no pinned range
// falls back to pageable memory (slower copies, same result).
class HostPool {
public:
    ~HostPool() { stop(); }
    // [q35-exit-race] stops the background pinning and waits for it (signal -> join): qe_destroy calls it, since the
    // engine object is never deleted and the thread otherwise kept registering slabs (cudaHostRegister) while the
    // process exited and the CUDA runtime was torn down (SIGSEGV seen once after Engine.close())
    void stop() {
        { std::lock_guard<std::mutex> l(mu_); stop_ = true; }
        cv_.notify_all();
        if (th_.joinable()) th_.join();
    }
    // pins slabs in the background while less than `headroom` pinned bytes are free (on demand: a full budget of
    // 2 MB pages takes minutes to fault in next to a large page cache), up to `budget`, and only while the host
    // keeps its margin (host_mem.h: MemAvailable - margin >= two slabs; else it waits and retries)
    void start(size_t budget, size_t slab, size_t headroom) {
        if (!budget || !slab) return;
        th_ = std::thread([this, budget, slab, headroom] {
            double secs = 0;
            bool held = false;
            int slow_n = 0;  // registrations in a row that took > 1 s (host memory pressure)
            while (!stop_) {
                {
                    std::unique_lock<std::mutex> l(mu_);
                    cv_.wait(l, [&] { return stop_ || (pinned_ < budget && pinned_ < used_ + headroom); });
                    if (stop_) return;
                }
                const size_t sz = std::min(slab, budget - pinned_);
                // the host is short of memory: not now. Issue #32 field data: with MemAvailable low (< ~16 GB at an 8 GB margin)
                // one 1 GB registration takes 6-16 s instead of 0.2-0.3 s, so the pool grows only with 8 slabs to spare
                // (host memory pressure, host_pressure.h stage >= 1: no growth either; the stage line says why)
                if (qe_memp::holding() || qe_hostmem::headroom(true) < sz + 8 * slab) {
                    if (!held)
                        fprintf(stderr, "[qflash] archive pool: pinning held at %.1f GB (MemAvailable %.1f GB, margin %.1f GB%s)\n",
                                pinned_ / 1e9, qe_hostmem::available() / 1e9, qe_hostmem::margin() / 1e9,
                                qe_memp::holding() ? ", host memory pressure" : "");
                    held = true;
                    std::unique_lock<std::mutex> l(mu_);
                    cv_.wait_for(l, std::chrono::seconds(2), [&] { return stop_.load(); });
                    continue;
                }
                if (held) fprintf(stderr, "[qflash] archive pool: pinning resumed at %.1f GB\n", pinned_ / 1e9);
                held = false;
                const auto t0 = std::chrono::steady_clock::now();
                void* p = nullptr;
                if (posix_memalign(&p, 1 << 21, sz) != 0 || !p) break;
                static const bool thp = env_int("FLASH_ARCHIVE_THP", 1);
                if (thp) madvise(p, sz, MADV_HUGEPAGE);
                memset(p, 0, sz);  // fault the pages in without the driver
                // one registration per slab (blobs are carved across the whole slab: a copy across two registrations
                // fails, flash.h), under the driver gate (drv_gate.h, issue #32): between engine jobs, never while a step's
                // ranks launch, in an idle gap of the scheduler when one comes within 2 s. (No QeWdSlow: a background
                // registration, minutes long at boot, would keep the device watchdog from catching a real hang; reviews
                // Flash-Next M6 / 27B L5)
                bool reg_ok = false;
                cudaError_t reg_err = cudaSuccess;
                double reg_ms = 0, wait_ms = 0;
                if (!stop_) {
                    // only in an idle gap of the scheduler (20 ms without an engine job), never by holding a step back:
                    // under sustained decode the pool waits and new archive blobs use pageable memory (slower copies, same
                    // result); a step that starts while a registration runs waits for it (it never overlaps a step)
                    const auto tw = std::chrono::steady_clock::now();
                    qe_drv::Reg g(&stop_, 20, INT_MAX);
                    if (!g.ok()) {
                        ::free(p);
                        break;
                    }
                    const auto tr = std::chrono::steady_clock::now();
                    reg_err = cudaHostRegister(p, sz, cudaHostRegisterPortable);
                    reg_ok = reg_err == cudaSuccess;
                    // (test: FLASH_ARCHIVE_REG_DELAY_TEST_MS makes the first registration that long, the slow start-up case)
                    static int delay_ms = env_int("FLASH_ARCHIVE_REG_DELAY_TEST_MS", 0);
                    if (delay_ms > 0) std::this_thread::sleep_for(std::chrono::milliseconds(std::exchange(delay_ms, 0)));
                    wait_ms = std::chrono::duration<double, std::milli>(tr - tw).count();
                    reg_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tr).count();
                }
                if (!reg_ok) {
                    cudaGetLastError();
                    ::free(p);
                    if (stop_) break;
                    fprintf(stderr, "[qflash] archive pool: cudaHostRegister failed at %.1f GB pinned (%s), retrying in 10 s\n",
                            pinned_ / 1e9, cudaGetErrorString(reg_err));
#ifdef _WIN32
                    {  // [win-reg-diag] the process's memory limits at the failure (stage 3 part D)
                        char d[512];
                        qe_win_mem_diag(d, sizeof d);
                        fprintf(stderr, "[qflash] archive pool: at the failure: %s\n", d);
                    }
#endif
                    std::unique_lock<std::mutex> l(mu_);
                    cv_.wait_for(l, std::chrono::seconds(10), [&] { return stop_.load(); });
                    continue;
                }
                secs += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                // a slow registration (> 1 s per GB, [q35-rev-l5]: at least 100 ms) on a host that is short of memory
                // (host_pressure.h slow_pin_is_pressure): pause pinning, 30 s doubling to 8 min. On a host with room
                // ([q4-pinpause]) pinning goes on: a pause only left new archive copies pageable (~10x slower writes)
                const bool slow = reg_ms > std::max(100.0, 1000.0 * sz / (1u << 30));
                if (slow && !qe_memp::slow_pin_is_pressure()) {
                    static bool said = false;
                    if (!said || env_int("FLASH_SLOT_LOG", 0))
                        fprintf(stderr, "[qflash] archive pool: a %zu MB slab registration took %.2f s (MemAvailable %.1f GB, no host "
                                "memory pressure): pinning goes on\n", sz >> 20, reg_ms / 1e3, qe_hostmem::available() / 1e9);
                    said = true;
                } else if (slow) {
                    const int pause_s = 30 << std::min(slow_n++, 4);
                    fprintf(stderr, "[qflash] archive pool: a %zu MB slab registration took %.2f s (host memory pressure; MemAvailable %.1f GB): "
                            "pinning paused for %d s, new archive copies use pageable memory meanwhile\n", sz >> 20, reg_ms / 1e3,
                            qe_hostmem::available() / 1e9, pause_s);
                    {
                        std::lock_guard<std::mutex> l(mu_);
                        slabs_.add((char*)p, sz);
                        pinned_ += sz;
                        qe_hostmem::charged() += sz;
                    }
                    std::unique_lock<std::mutex> l(mu_);
                    cv_.wait_for(l, std::chrono::seconds(pause_s), [&] { return stop_.load(); });
                    continue;
                }
                slow_n = 0;
                std::lock_guard<std::mutex> l(mu_);
                slabs_.add((char*)p, sz);
                pinned_ += sz;
                qe_hostmem::charged() += sz;
                if (env_int("FLASH_SLOT_LOG", 0))
                    fprintf(stderr, "[qflash] archive pool: %.1f GB pinned (%.1f s; this slab: registration %.0f ms after %.0f ms for a gap), %.2f GB used\n",
                            pinned_ / 1e9, secs, reg_ms, wait_ms, used_ / 1e9);
            }
        });
    }
#ifdef _WIN32
    // [win-arch-early] test (stage 3 part D, FLASH_ARCHIVE_EARLY=1): `bytes` of slabs registered now, synchronously,
    // before the model load (start() later pins only what is still missing). Returns the bytes pinned
    size_t preload(size_t bytes, size_t slab) {
        size_t got = 0;
        while (got < bytes) {
            const size_t sz = std::min(slab, bytes - got);
            void* p = nullptr;
            if (posix_memalign(&p, 1 << 21, sz) != 0 || !p) break;
            memset(p, 0, sz);
            const cudaError_t er = cudaHostRegister(p, sz, cudaHostRegisterPortable);
            if (er != cudaSuccess) {
                cudaGetLastError();
                ::free(p);
                char d[512];
                qe_win_mem_diag(d, sizeof d);
                fprintf(stderr, "[qflash] archive pool (early): cudaHostRegister failed at %.1f GB (%s): %s\n", got / 1e9,
                        cudaGetErrorString(er), d);
                break;
            }
            std::lock_guard<std::mutex> l(mu_);
            slabs_.add((char*)p, sz);
            pinned_ += sz;
            qe_hostmem::charged() += sz;
            got += sz;
        }
        return got;
    }
#endif
    char* alloc(size_t bytes, bool& pinned) {
        bytes = kve::SlabSet::round(bytes);
        {
            std::lock_guard<std::mutex> l(mu_);
            if (char* p = slabs_.carve(bytes)) {
                used_ += bytes;
                pused_ += bytes;
                pinned = true;
                cv_.notify_all();
                return p;
            }
            used_ += bytes;
        }
        cv_.notify_all();
        pinned = false;
        char* q = new (std::nothrow) char[bytes];
        if (q) qe_hostmem::charged() += bytes;
        else { std::lock_guard<std::mutex> l(mu_); used_ -= bytes; }  // (free(nullptr) returns early: the bytes would stay counted)
        return q;
    }
    void free(char* p, size_t bytes, bool pinned) {
        if (!p) return;
        bytes = kve::SlabSet::round(bytes);
        std::lock_guard<std::mutex> l(mu_);
        used_ -= bytes;
        if (!pinned) { delete[] p; qe_hostmem::charged() -= bytes; return; }
        pused_ -= bytes;
        slabs_.put_back(p, bytes);
    }
    // gives back to the host whole slabs nothing is carved from, up to `want` bytes (memory pressure); the
    // background pinning pins again once the host has room
    size_t release(size_t want) {
        qe_drv::Reg g;  // (before mu_: the gate, then the pool lock, everywhere)
        std::lock_guard<std::mutex> l(mu_);
        return slabs_.drop_free(want, [&](char* base, size_t size) {
            cudaHostUnregister(base);
            cudaGetLastError();
            ::free(base);
            pinned_ -= size;
            qe_hostmem::charged() -= size;
        });
    }
    // compaction (memory pressure, FE::compact_archive): the partly used slabs, least used first; one slab's bytes in use and
    // size; where its pieces would go (host_slabs.h plan); a planned range carved (claim: counted like an alloc, the source is
    // freed with free() after the copy, which the caller makes outside the lock)
    std::vector<const char*> slabs_by_use() const { std::lock_guard<std::mutex> l(mu_); return slabs_.by_use(); }
    std::pair<size_t, size_t> slab_use(const char* base) const {
        std::lock_guard<std::mutex> l(mu_);
        const auto* sl = slabs_.find(base);
        return sl ? std::make_pair(kve::SlabSet::used_of(*sl), sl->size) : std::make_pair((size_t)0, (size_t)0);
    }
    const char* slab_of(const char* p) const {
        std::lock_guard<std::mutex> l(mu_);
        for (auto& sl : slabs_.slabs)
            if (p >= sl.base && p < sl.base + sl.size) return sl.base;
        return nullptr;
    }
    bool plan(const char* from, const std::vector<size_t>& sizes, const std::vector<const char*>& avoid, std::vector<char*>& dst) const {
        std::lock_guard<std::mutex> l(mu_);
        return slabs_.plan(from, sizes, avoid, dst);
    }
    bool claim(char* p, size_t bytes) {
        bytes = kve::SlabSet::round(bytes);
        std::lock_guard<std::mutex> l(mu_);
        if (!slabs_.claim(p, bytes)) return false;
        used_ += bytes;
        pused_ += bytes;
        return true;
    }
    size_t used() const { std::lock_guard<std::mutex> l(mu_); return used_; }
    size_t pinned() const { std::lock_guard<std::mutex> l(mu_); return pinned_; }
    size_t pinned_free() const { std::lock_guard<std::mutex> l(mu_); return pinned_ - pused_; }
private:
    kve::SlabSet slabs_;
    mutable std::mutex mu_;
    std::condition_variable cv_;
    std::thread th_;
    std::atomic<bool> stop_{false};
    size_t pinned_ = 0, used_ = 0, pused_ = 0;
};

// one host buffer per GPU: a KV segment or a recurrent state
struct HBlob {
    HostPool* pool = nullptr;
    int layout = 0;           // the engine layout its pieces belong to (FE::layout: TP or the pipeline stages); never mixed
    std::vector<char*> p;
    std::vector<size_t> n;
    std::vector<char> pinned;
    size_t bytes = 0;
    uint64_t sum = 0;         // [q4-archive-nan] FLASH_ARCHIVE_CHECK=1: checksum of its bytes when they were written (sealed)
    bool sealed = false;
    HBlob() = default;
    HBlob(const HBlob&) = delete;
    ~HBlob() {
        for (size_t i = 0; i < p.size(); i++) pool->free(p[i], n[i], pinned[i]);
    }
    bool alloc(HostPool* pl, const std::vector<size_t>& sizes) {
        pool = pl;
        for (size_t s : sizes) {
            bool pin = false;
            char* q = pl->alloc(s, pin);
            p.push_back(q);
            n.push_back(s);
            pinned.push_back(pin);
            bytes += s;
            if (!q) return false;
        }
        return true;
    }
};
struct Seg : HBlob { int t0 = 0, t1 = 0; };          // KV of the positions [t0, t1)
// [q4-archive-nan] FLASH_ARCHIVE_CHECK=1 (debug, off by default): every archive blob gets a checksum when its bytes reach host
// memory and is checked when it is read back (a mismatch: the host bytes changed while archived: overlap / use after free);
// non-finite values are counted at both points (a state: fp32 throughout; a KV segment: fp8 e4m3 K / V, fp32 scales, bf16
// pooled indexer keys, 5 pieces per layer)
static bool arch_check_on() { static const bool on = env_int("FLASH_ARCHIVE_CHECK", 0) != 0; return on; }
static uint64_t arch_sum(const HBlob& b) {
    uint64_t h = 0x9e3779b97f4a7c15ull;
    for (size_t r = 0; r < b.p.size(); r++) {
        const char* p = b.p[r];
        if (!p) continue;
        const size_t n = b.n[r], nw = n / 8;
        const uint64_t* w = (const uint64_t*)p;
        for (size_t i = 0; i < nw; i++) h = (h ^ w[i]) * 0x100000001b3ull + (h >> 29);
        for (size_t i = nw * 8; i < n; i++) h = (h ^ (unsigned char)p[i]) * 0x100000001b3ull;
        h ^= (uint64_t)r << 56;
    }
    return h;
}
// non-finite fp32 words of rank r's buffer (a state; its trailing step counter is a small int: finite)
static size_t arch_nf_f32(const HBlob& b, int r) {
    size_t c = 0;
    const uint32_t* w = (const uint32_t*)b.p[r];
    for (size_t i = 0, n = b.n[r] / 4; i < n; i++) c += (w[i] & 0x7f800000u) == 0x7f800000u;
    return c;
}
struct State : HBlob {                               // recurrent state after the positions [0, pos)
    int pos = 0, prev_m = 0;
    bool pend = false;                               // with the deferred-commit rows of the last step (end state)
    int kind = 0;                                    // 0 end of a sequence, 1 hint (system end), 2 prompt end - 1, 3 periodic, 4 turn end
};
// A conversation known to the engine: resident in a sequence slot (its live tokens are the slot's hist) and/or
// archived in host memory.
struct Conv {
    int id = 0;
    int slot = -1;                            // resident in this slot (-1: archive only)
    std::vector<int> toks;                    // tokens of the archived state (resident: as of the last sync)
    std::vector<std::shared_ptr<Seg>> segs;   // archived KV, in order (later segments overwrite), covering [0, kv_n)
    int kv_n = 0;
    std::shared_ptr<State> end;               // state at toks.size() incl. the pending rows (null: none / dirty)
    std::vector<std::shared_ptr<State>> ck;   // committed states at positions <= kv_n (resident: <= live tokens)
    int prio = 1;                             // scheduling value of its latest request (0 finished, 1 normal, 2 main thread): logs and
                                              // qe_slot_info only; no eviction, reclaim or pause order reads it (user decision 2026-11-12)
    unsigned long long used = 0, affinity = 0;
    double t_used = 0;                        // wall clock of its last use (s, steady): the idle time in the event lines
    long long steer = -1;                     // steering key it was computed with (FE::steer_key): KV / states never serve another
    int parked = 0;                           // [qfn-ttft-park] parked replies of it (qe_park): its archive copy is never evicted
    // the disk cache (FE::dk): its file, what that file holds, when it was last queued; dk_no: a part read back for a branch, never written
    std::string dk_path;
    uint64_t dk_sig = 0;
    double dk_ms = -1e18;
    bool dk_no = false;
    int turns = 0;                            // [dyn-slots-r1] starts of it (requests; a fork starts at 0): a warm idle one (slot_policy.h)
};

// A pinned prefix (FLASH_PREFIX_GB): the KV rows [0, n) and the committed state at n of a system end (the server's
// hint: system prompt + tools of one agent kind), outside the archive LRU. Conversations started from it share its
// segment (their archives hold only the rows past n).
struct Pin {
    std::vector<int> toks;
    long long steer = -1;
    std::shared_ptr<Seg> kv;
    std::shared_ptr<State> st;
    size_t bytes = 0;         // host bytes of kv + st (counted in the pin budget, not the archive's)
    unsigned long long used = 0;
};
static size_t blob_bytes(const HBlob& b) {
    size_t t = 0;
    for (size_t x : b.n) t += (x + 4095) / 4096 * 4096;
    return t;
}

// A sequence slot: its recurrent state on the GPUs (Worker slot s) and a region of the KV pool in periods.
struct Slot {
    Conv* conv = nullptr;     // resident conversation (null: free)
    std::vector<int> hist;    // processed tokens
    int pending = -1;         // emitted, not yet processed
    int base = 0, cap = 0;    // KV region [base, base + cap) in periods (cap 0: none)
    bool active = false;      // a reply is being generated (qe_start* .. qe_release)
    int ck = -1;              // [qfn-mtp-conf] drafts the slot's last single step kept for the next (-1: e->k; reset with lk_stale)
    bool dirty = false;       // a step launched ahead was dropped (see FE::drain)
    bool synced = false;      // the conversation's archive matches the device
    // preemption: a paused slot stays active (taken, generating) without a KV region: its rows [0, hist) are in its
    // conversation's archive segments (held: a resident conversation is never evicted), its recurrent state, pending
    // rows, speculative state and lookup history stay in the slot's device storage (outside the pool)
    bool paused = false;
    unsigned long long admit = 0, pause_t = 0;  // admission / pause order
    bool lk_stale = false;    // its lookup history on the devices is behind (batched steps ran)
    int bhist = -1;           // tokens of its batched-lookup history on the devices (-1: none / stale)
    int remain = -1;          // tokens the reply may still emit (qe_set_limit; -1: no limit)
    // stop sequences (qe_watch_stops / qe_trim): the last step's first row position and rows (-1: not undoable)
    int rb_pos = -1, rb_rows = 0;
    bool want_drafts = false;
    bool noahead = false;     // a stop string may be near (qe_set_no_ahead): mode B steps it one round at a time
    bool con = false;         // grammar-constrained (qe_constrain); its host buffers live in FE (mask_host / spec_io)
    bool ban = false;         // [tool-choice-ban] a static token ban is on (qe_ban_tokens)
    int cut = -1;             // [q4-tc-batch] qe_cut_after: a step's tokens end at this token (-1: off)
    bool lp = false;          // logprobs on (qe_logits_capture): a constrained slot then steps alone (per-slot logits copy)
    // [q4-logprobs-batch] qe_logits_batched: the logprobs slot steps unconstrained in the batched launch (its rows reduced on
    // the device, qe_logits_top); lp_bstep: its last step was such a batched step
    bool lpb = false, lp_bstep = false;
    // [q4-stop-ahead] the drafts of the next step (speculative row 1..MAXM - 1), taken when the slot's last step finished, for
    // qe_drafts without a sync while a step launched ahead runs; valid while hist.size() == dr_h and pending == dr_p
    // dr_n: how many of them the next step may verify (review M1: long lookup drafts too; qe_drafts returns that many)
    std::vector<int> dr;
    int dr_h = -1, dr_p = -1, dr_n = 0;
    // [forced-batch] tokens the reply emits next whatever the model says (qe_force: the thinking budget's forced close),
    // fz[fi..] still to come; batched steps verify them as accepted drafts, single steps as a constrained step
    std::vector<int> fz;
    int fi = 0;
    std::vector<int> ppb_out; // mode B: tokens of steps the persistent pipeline made, filed at a settle, not yet returned
    bool pen = false;         // presence / frequency penalty on (qe_set_penalty): host-known tokens go to its counts
    bool nolk = false;        // lookup drafts off for this reply (qe_set_no_lookup: the server's loop guard)
    // [q35-lookup] long lookup drafts the devices found for its next batched step (valid while the devices' batched
    // history is in step with hist: bhist == hist.size() + 1)
    int blk = 0;
    int blk_last = 0;         // drafts of its last batched step when that step verified long lookup drafts (else 0)
    bool blk_full = false;    // ... and all of them were accepted
    bool fault = false;       // the NaN guard failed this reply (FE::fault): its conversation is dropped, qe_release frees it
    // [q4-archive-nan] a prompt that faulted after resuming from a state / archived or pinned KV: what it read, dropped on its
    // release (FE::drop_source) so a retry does not resume from the same bytes again
    std::shared_ptr<State> f_st;
    std::vector<std::shared_ptr<Seg>> f_segs;
    unsigned long long used = 0;
    double idle_ms = 0;       // when its last reply ended (qe_release; 0: never released)
    // draft statistics since the slot was created (qe_draft_stats): steps, MTP drafted / accepted, lookup drafted / accepted
    long long ds[5] = {0, 0, 0, 0, 0};
    void count_step(bool lookup, int drafted, int emitted) {
        const int acc = std::max(0, emitted - 1);
        ds[0]++;
        ds[lookup ? 3 : 1] += std::max(drafted, acc);
        ds[lookup ? 4 : 2] += acc;
    }
};

// FLASH_PAR=pp_prefill in the server: per-request hybrid. Stage workers with shared expert views
// (one per TP card) prefill a long prompt layer-pipelined while the TP ranks keep decoding the other slots; the prompt's
// KV goes to the TP slot batch by batch (overlapped), its recurrent state at the end; the TP path then runs the
// prompt's last row (sampled first token, MTP draft, the prompt-end checkpoint) and decodes it. One pipelined prompt at
// a time; the pick: at least `thr` uncached prompt tokens (planner model with the probed link rates, or
// FLASH_PP_MIN_TOKENS).
struct PpHy {
    std::vector<int> bounds;
    std::vector<Worker*> S;
    PpEngine* pp = nullptr;
    long long thr = -1;
    long long thr_busy = -1;  // [q35-pf2c2-xo] D3 only: the threshold while another slot decodes (-1: thr as when idle)
    long long thr_now = -1;   // the threshold the running / last started prompt was judged by
    std::thread drv;
    std::mutex mu;
    std::condition_variable cv;
    int st = 0;               // 0 idle, 1 the driver runs, 2 the driver finished (the state hand-over is next)
    int slot = -1, t0 = 0, t1 = 0, mb = 0;
    bool mtp = false;
    PpXfer* xf = nullptr;
    std::vector<int> toks;
    double t_start = 0;
    PpEngine::PfOut res;
    long long n_pp = 0, tok_pp = 0;
    double ms_pp = 0;
    // [q4cp-tp] FLASH_PP_CP=1 (with FLASH_PAR=pp_prefill, 2 cards): the "stages" are two full-layer C workers (views of
    // their TP rank's expert half), the prompt prefills context-parallel (cp_prefill), the hand-over is cp_handover
    bool cp = false;
    long long cp_ctx = 0;     // [q35-ctx-1m] the C workers' context: longer prompts prefill TP-wise
    CpCk ck;                  // [q35-d3-ckpt] the running prompt's cuts / checkpoint batches (read by the driver)
    std::shared_ptr<State> ck_check;  // FLASH_CP_CK_CHECK=1 (test): the C workers' state at t1, compared with the TP slot's
};

struct FE {
    std::vector<int> devs;
    int ng = 3, ctx = 0, kmax = 3;
    bool small = false;  // [small-vram] one small card (flash_pp::small_card): calibrated fit, slots before the context
    int small_retry = 0;  // [small-vram] (review M2) loads after a load-time out of memory ([small-fix] in this process)
    long long small_pool = 0;  // [small-fix] FLASH_KV=ram in small mode: the pool asked for (tokens; the fit caps it)
    // [q4-two-small-r2fix] (review L5) what the retry step needs to pick the drafter and the split again: every card's size (the
    // small-mode rule's), whether the split is the small-mode default (no --split, FLASH_SMALL_SPLIT on) and the margin extra
    std::vector<double> small_tots;
    bool small_auto_split = false;
    double small_extra = 0;  // (review M2) bytes per card the fit plans on top for a load margin above the calibrated one
    SafeTensors st;
    Checkpoint checkpoint;  // our INT8 additive route (the served lineage 5f053bdf): when the model directory carries
                            // qfn-int8-manifest.json the manifest loader opens the MTP block next to the inventory it
                            // validated (headers cross-checked); a manifest-less model just holds the recorded pair
    SafeTensors& mst = checkpoint.mtp;  // (both routes land here: Worker::load and the pipeline builders keep taking &e->mst)
    HostTables ht;
    // [qfn-pf-bgap] the next prefill batch's n-gram rows, built while the current batch runs (qe_prefill_more_slot)
    std::unique_ptr<flash_ng::RowsAhead> ra;
    NgramDev ngd{};
    Comm comm;
    int dc_path[2] = {-1, -1};  // decode_calibrate's pick: single-sequence, batched steps (-1: not timed, comm.dxfer)
    std::vector<Plan> plans;
    std::vector<Worker*> W;
    PpHy* pph = nullptr;      // FLASH_PAR=pp_prefill (per-request hybrid), else null
    // FLASH_PAR=pp (mode B): W are the pipeline stages (one per card, whole layers), driven by ppb's stage threads; every
    // job of run() runs on them (the bound slot cs re-bound first: prompts in flight re-bind the stages between jobs)
    PpEngine* ppb = nullptr;
    std::vector<int> ppb_bounds;
    int layout = 0;           // archive layout tag: 1 TP, 2 + bounds hash: stages (a blob of one never restores into the other)
    std::string par_json = "{}";  // the boot-time mode pick (qe_par_info, /api/stats)
    // host-RAM plan at boot (host_budget.h; qe_host_mem_info, /api/stats): the n-gram table pinned or read from the page
    // cache, the archive and pinned-prefix budgets
    qe_hostbudget::In hb_in;
    double hb_dfl = 0;  // [q35-dfl-rev2 L5] the DFlash2 drafter's pinned bytes counted in hb_in.fixed (0: none)
    qe_hostbudget::Out hb;
    qe_disktier::In dt_in;  // [disk-tier-r0] the expert-tier probe (disk_tier.h; Qwen4)
    bool ng_pinned = true;
    std::string hb_json = "{}";
    // runtime host-memory pressure (host_pressure.h): the policy (stepped by qe_mem_guard), the archive's cap while it holds
    // (SIZE_MAX: none), the n-gram table's file mapping per shard and its pinned copy (stage 5 unpins it)
    qe_memp::Policy mp{qe_memp::Config::from_env((double)qe_hostmem::margin())};
    size_t press_cap = SIZE_MAX;
    bool press_held = false;
    std::vector<const char*> ng_map;
    const char* ng_pin = nullptr;
    size_t ng_pin_bytes = 0;
    std::thread ng_unpin_th;
    std::atomic<bool> ng_unpin_stop{false};
    std::atomic<int> ng_unpin_state{0};  // 0 pinned / never, 1 the copy is being given back, 2 given back
    std::mutex press_mu;
    std::string press_json = "{}";  // (qe_host_mem_info: written by mem_pressure, read by the server's stats thread)
    // the archive / prefix budgets in GB: the env expression itself while the plan keeps the set value (bit-identical
    // budgets to 1.3.3 when nothing is reduced), the plan's default while it keeps that (48 + 8, / N in replica mode:
    // issue #72, the pool took the full default while the plan printed 1/N), else the plan's bytes
    double arch_gb() const {
        const bool u = hb_in.arch_user >= 0;
        if (hb.archive == (u ? hb_in.arch_user : hb_in.arch_def)) return u ? env_double("FLASH_KV_ARCHIVE_GB", 48.0) : hb_in.arch_def / 1e9;
        return hb.archive / 1e9;
    }
    double pref_gb() const {
        const bool u = hb_in.pref_user >= 0;
        if (hb.prefix == (u ? hb_in.pref_user : hb_in.pref_def) || hb.archive == 0)
            return u ? env_double("FLASH_PREFIX_GB", 8.0) : hb_in.pref_def / 1e9;
        return hb.prefix / 1e9;
    }
    long long ppb_jobs = 0, ppb_tok = 0, ppb_waits = 0;
    double ppb_ms = 0;
    // the worker with the head (tokens, logits, drafts): the last stage in PP (PP x TP: its rank 0)
    int hw() const { return ppb ? ppb->flat(ppb->nstage() - 1, 0) : 0; }
    // fn on every worker: directly (TP: nothing runs in the background) or as a run() job (PP: the stage threads)
    void each(const std::function<void(Worker*)>& fn, const char* tag = "each") {
        flash::tl_serving = true;
        if (!ppb) { for (int r = 0; r < ng; r++) fn(W[r]); return; }
        job = [&](int r) { fn(W[r]); };
        run(tag);
    }
    // a prompt of slot s in the stage queues: wait until it is done (before its region moves / it is released)
    void ppb_quiesce(int s, bool cancel) {
        if (!ppb) return;
        for (auto& x : pfs)
            if (x.slot == s && x.job && !x.job->done.load()) {
                if (cancel) x.job->cancel.store(true);
                const double t0 = now_ms();
                ppb->srv_wait(x.job.get(), 1e12);
                ppb_waits++;
                if (log || now_ms() - t0 > 50)
                    fprintf(stderr, "[qflash] PP: waited %.0f ms for slot %d's prompt in the pipeline (%s)\n", now_ms() - t0, s,
                            cancel ? "cancelled" : "region move");
            }
    }
    int pp_idle_polls = 0;    // prefill calls since the last decode step (a pipelined prompt in flight: wait a little)
    // the pipelined prompt's driver done and its overlapped KV copies landed (before a region move, a release, a reset)
    void pp_quiesce() {
        if (!pph || pph->st == 0) return;
        if (pph->drv.joinable()) pph->drv.join();
        if (pph->xf) pph->xf->wait();
    }
    void pp_drop() {  // the pipelined prompt abandoned (its request released / reset)
        if (!pph || pph->st == 0) return;
        pp_quiesce();
        delete pph->xf;
        pph->xf = nullptr;
        pph->st = 0;
        if (pph->cp) {  // [q35-d3-ckpt] review M2: the abandoned prompt's checkpoint plan and blobs go (the driver is joined)
            pph->ck = CpCk{};
            pph->ck_check.reset();
            if (Pf* q = pf_of(pph->slot)) { q->ckst.clear(); q->ckpos.clear(); q->ckk.clear(); }
        }
        pph->slot = -1;
        if (pph->cp) for (size_t r = 0; r < pph->S.size() && r < W.size(); r++) pph->S[r]->cp_release(W[r]);
        Worker::pp_hold_end();
        np_cap = 0;  // [q4pp-lend] the bands back to the pool
        refresh_np();
    }
    // persistent workers
    std::function<void(int)> job;
    std::atomic<unsigned> go{0};  // (unsigned: wraps after 2^32 runs without undefined behaviour)
    std::atomic<int> done{0};
    std::atomic<bool> quit{false};
    // idle workers (issue #5): a rank > 0 worker spins FLASH_TP_SPIN_US after its last job (decode steps and the jobs
    // of one step come back to back), then sleeps on `go` (futex) and counts itself in `go_sleepers`; every bump of
    // `go` goes through bump_go(), which wakes sleepers. Both sides are seq_cst (store-load): either the worker sees
    // the new `go` before it sleeps, or bump_go() sees its count, so no wake-up is lost.
    std::atomic<int> go_sleepers{0};
    unsigned bump_go() {
        const unsigned g = go.fetch_add(1, std::memory_order_seq_cst) + 1;
        if (go_sleepers.load(std::memory_order_seq_cst) > 0) go.notify_all();
        return g;
    }
    std::vector<std::thread> pool;
    // bounded run() (issue #3 D3): a worker stuck inside a CUDA call (driver, stalled device) used to hang the server
    // silently with rank 0 spinning here. The monitor thread ends the process with a diagnosis instead (the server
    // or its container is restarted): FLASH_RUN_TIMEOUT_S (default 120; 0 off).
    std::atomic<long long> run_t0{0};           // steady-clock ns when the current run() started; 0: none
    std::atomic<const char*> run_tag{"-"};       // what it runs (the job's caller)
    std::atomic<unsigned> rank_gen[16] = {};          // the run() generation each rank finished last
    std::thread mon;  // (rank_gen zeroed in start_monitor)
    // sequence slots; cs = the slot the single-sequence path (prefill, speculative steps) is bound to
    std::vector<Slot> sl;
    int cs = 0, np = 0, period = 1536, reserve = 1024;
    long long cp_ctx = 0;  // [q35-ctx-1m] review L5: the D3 C workers' context, fixed when their band is sized
    int np_cap = 0;  // [q4pp-lend] while the stages hold the TP ranks' bands: the pool ends below them (periods)
    // grammar tier host buffers per slot (pinned; the caller keeps views of them): outside Slot, which evictions and
    // qe_reset replace (a new buffer then would not be the one the caller fills)
    std::vector<unsigned*> mask_host;
    std::vector<int*> spec_io_h;
    std::vector<unsigned> conmask;  // mode B: the mask rows of a constrained step (ppb_con_step)
    unsigned* mh(int s) {
        if ((int)mask_host.size() < (int)sl.size()) mask_host.resize(sl.size(), nullptr);
        if (!mask_host.at(s)) {
            const size_t bytes = (size_t)Worker::MASK_ROWS * Worker::MASK_WORDS * 4;
            CUDA_CHECK(cudaSetDevice(devs[0]));
            CUDA_CHECK(cudaMallocHost((void**)&mask_host[s], bytes));
            memset(mask_host[s], 0xff, bytes);
        }
        return mask_host[s];
    }
    int* sio(int s) {
        if ((int)spec_io_h.size() < (int)sl.size()) spec_io_h.resize(sl.size(), nullptr);
        if (!spec_io_h.at(s)) {
            CUDA_CHECK(cudaSetDevice(devs[0]));
            CUDA_CHECK(cudaMallocHost((void**)&spec_io_h[s], 32 * 4));
            memset(spec_io_h[s], 0, 32 * 4);
        }
        return spec_io_h[s];
    }
    Slot& S() { return sl[cs]; }
    // the single-sequence decode of slot cs
    int k = 0;               // drafts of the running sequence (0: plain decoding)
    int lk_next = 0;         // device lookup drafts for the next step (FLASH_LOOKUP=1; 0: MTP step)
    bool prev_lk = false;    // the last step was a lookup step (only the fill's MTP draft exists)
    // lookahead (qe_set_lookahead): a step launched ahead, not yet returned
    bool lookahead = true, no_ahead = false, inflight = false, ahead_lk = false;
    int ahead_ks = 0;
    // [qfn-bdec4-ahead] a batched step launched ahead by the previous qe_step_batch (FLASH_BLOOKAHEAD): the caller's slot
    // list it was launched for (the next call with the same list takes it), the segments and their accept limits
    bool bin = false;
    int bin_kb = 0;
    std::vector<int> bin_slots, bin_lims, bin_rows;
    void bdrop() {  // the launched-ahead batch is not wanted: dropped, its slots' speculative rows back to the host's view
        bin = false;
        job = [this](int r) { W[r]->batch_discard(); };
        run("drain");
        const unsigned long long bad = take_nf();
        static const bool reuse_dirty = env_int("FLASH_REUSE_DIRTY", 1);
        for (size_t j = 0, r0 = 0; j < bin_slots.size(); r0 += bin_rows[j], j++) {
            const int s = bin_slots[j];
            Slot& q = sl[s];
            // (only the slots whose rows had non-finite values, as bapply maps them: review L1)
            const unsigned long long rows = guard_rows((int)r0, bin_lims[j]);  // ([scale-m64] 64-bit: up to 64 rows)
            if (bad && (bad & rows)) fault(s, "dropped batch step", (int)q.hist.size());
            q.rb_pos = -1;  // the dropped step committed the rows of the step before it: no undo
            q.dirty = !reuse_dirty;
            q.bhist = -1;   // the devices appended the dropped step's tokens to the lookup history: sent again
            q.lk_stale = true; q.ck = -1;
            // the rows saved before the launch back (the drafts the dropped step verified), nothing pending to commit
            job = [&](int r) { W[r]->slot_spec_restore(s); };
            run("drain");
        }
    }
    bool batch_api = true;   // FLASH_BATCH: the server sees every slot and steps several together (qe_step_batch)
    // drop a step launched ahead (any call that changes the sequence or reads the device). Its rows are never
    // committed; the slot's end state is not reused afterwards (dirty), its KV and checkpoints are.
    void drain() {
        ppb_settle();
        if (bin) bdrop();
        if (!inflight) return;
        job = [this](int r) { W[r]->spec_discard(); };
        run("drain");
        inflight = false;
        if (take_nf()) fault(cs, "dropped step", (int)S().hist.size());
        Slot& q = S();
        q.rb_pos = -1;  // the dropped step committed the rows of the step before it: no undo
        // the end state stays reusable: the next turn after a dropped step is bit-identical to one after a reply that
        // never launched ahead; FLASH_REUSE_DIRTY=0: not reused, as before
        static const bool reuse_dirty = env_int("FLASH_REUSE_DIRTY", 1);
        q.dirty = !reuse_dirty;
        // the dropped step advanced the speculative state on the devices: back to the host's (its own rows are not
        // committed, the ones before it are; drafts are guesses, the pending token repeated)
        if (k > 0 && q.pending >= 0 && q.hist.size() >= 1) {
            const int hn = q.hist.size();
            std::vector<int> d(k, q.pending);
            for (int r = 0; r < ng; r++) {
                W[r]->spec_init(q.pending, d.data(), k, hn, 0, q.hist[hn - 1], hn >= 2 ? q.hist[hn - 2] : EOS);
                W[r]->sv_set_live();
            }
            q.lk_stale = true; q.ck = -1;
        }
        q.dr_h = -1;  // [q4-stop-ahead] (the next step verifies the reset drafts: qe_drafts reads them)
    }
    // mode B persistent decode (PpEngine::bg_*): the groups stop and every slot's buffered steps become its history (the
    // tokens wait in ppb_out for the slot's next step call). Called before anything else uses the stages (on_touch) or
    // reads a slot's history (drain).
    struct PpbLk { unsigned long long steps = 0, lookup = 0, offered = 0, accepted = 0, rows = 0, match = 0, match_max = 0; } ppb_lk;
    int ppb_kb = 0;
    bool ppb_settling = false;
    long long ppb_settles = 0;
    void ppb_apply(int s, PpEngine::BgTake& t, int* out, int* cnt) {
        Slot& q = sl[s];
        size_t at = 0;
        for (size_t i = 0; i < t.steps.size(); i++) {
            const int m = t.steps[i];
            if (m <= 0) continue;
            q.rb_pos = (int)q.hist.size();
            q.rb_rows = m;
            q.hist.push_back(q.pending);
            for (int x = 0; x + 1 < m; x++) q.hist.push_back(t.toks[at + x]);
            q.pending = t.toks[at + m - 1];
            const bool lks = ppb_kb > 0 && t.lims[i] > ppb_kb;
            q.count_step(lks, t.lims[i], m);
            ppb_lk.steps++;
            ppb_lk.rows += (unsigned long long)(t.lims[i] + 1);
            if (i < t.blks.size()) {
                const unsigned long long l = (unsigned long long)std::max(0, t.blks[i]);
                ppb_lk.match += l;
                if (l > ppb_lk.match_max) ppb_lk.match_max = l;
            }
            if (lks) {
                ppb_lk.lookup++;
                ppb_lk.offered += (unsigned long long)t.lims[i];
                ppb_lk.accepted += (unsigned long long)std::max(0, std::min(t.lims[i], m - 1));
            }
            if (q.remain >= 0) q.remain = std::max(0, q.remain - m);
            at += m;
        }
        if (!t.steps.empty()) {
            q.synced = false;
            q.lk_stale = true; q.ck = -1;
            q.bhist = q.bhist >= 0 ? q.bhist + (int)t.toks.size() : -1;
            q.blk = t.blks.empty() ? 0 : t.blks.back();
        }
        if (out) {
            for (size_t i = 0; i < t.toks.size(); i++) out[i] = t.toks[i];
            *cnt = (int)t.toks.size();
        } else {
            q.ppb_out.insert(q.ppb_out.end(), t.toks.begin(), t.toks.end());
        }
        if (t.bad) fault(s, "batch step (pipeline)", (int)q.hist.size());
    }
    void ppb_settle() {
        if (!ppb || ppb_settling) return;
        ppb_settling = true;
        bool any = false;
        {
            WaitMon wm(this, "mode B decode settle (bg_stop)");
            ppb->bg_stop([&](int s, PpEngine::BgTake& t) { any = true; ppb_apply(s, t, nullptr, nullptr); });
        }
        if (any) ppb_settles++;
        ppb_settling = false;
    }
    int last_reused = 0, last_copied = 0;
    bool last_from_archive = false;
    double last_idle_s = -1;      // idle seconds of the conversation the last start bound (its restore line)
    // activation steering (QE_STEER / QE_STEER_DIR): vectors loaded at startup; the next start's (vector, mode, layers,
    // scale) (qe_set_steering_ex, sticky; default: the server default vector with its defaults at scale 1) keys the
    // prefix match, the checkpoints and the archive: different keys never share KV
    std::vector<SteerSpec> steer;
    int steer_def = -1, steer_vec = -1, steer_mode = 0, steer_lo = 0, steer_hi = -1;
    std::vector<uint64_t> steer_hash;  // --disk-cache: what each vector applies (kvd::steer_id), only when the tier is asked for
    float steer_scale = 1.f;
    std::string steer_json = "{\"default\": null, \"vectors\": []}";
    // key = vector | mode | lo | hi | scale bits (-1: off); steer_unkey decodes it
    long long steer_key() const {
        if (steer_vec < 0) return -1;
        uint32_t b;
        memcpy(&b, &steer_scale, 4);
        return ((((((long long)steer_vec * 2 + steer_mode) * 64 + steer_lo) * 64 + steer_hi)) << 32) | b;
    }
    static void steer_unkey(long long k, int& vec, int& mode, int& lo, int& hi, float& scale) {
        if (k < 0) { vec = -1; mode = 0; lo = 0; hi = -1; scale = 0.f; return; }
        const uint32_t b = (uint32_t)(k & 0xffffffffu);
        memcpy(&scale, &b, 4);
        long long h = k >> 32;
        hi = (int)(h % 64); h /= 64;
        lo = (int)(h % 64); h /= 64;
        mode = (int)(h % 2);
        vec = (int)(h / 2);
    }
    std::vector<bf16> ple;
    std::vector<int> outs;

    // ---- conversations: resident in slots and/or archived in host memory
    std::list<Conv> convs;
    HostPool hpool;
    size_t budget = 0;            // FLASH_KV_ARCHIVE_GB (host bytes of all archives)
    std::list<Pin> pins;          // pinned system-end prefixes (FLASH_PREFIX_GB; needs the archive)
    size_t pin_budget = 0, pin_used = 0;
    long long n_pin = 0, n_pin_hit = 0, n_pin_drop = 0;
    // archive bytes in use: the host pool minus the pinned prefixes (their own budget)
    size_t aused() const { const size_t u = hpool.used(); return u > pin_used ? u - pin_used : 0; }
    // ckpt_keep: states per conversation, 6 -> 3 with the prompt-end state ([qfn-ttft-pe]): the system end, the
    // latest prompt end (kind 7, one per conversation) and the newest other one (periodic / divergence / turn end / n - 1,
    // dropped in that order). 64 agent sessions of ~11K tokens on the 48 GB archive: with 6, 0.6-1 GB per conversation,
    // live sessions dropped (287-561 old rows per turn recomputed); with 3 none. FLASH_CKPT_KEEP=6: as before
    int next_id = 1, ckpt_every = 8192, ckpt_min = 512, ckpt_keep = 3, end_cut = 4096;
    // [ckpt-tail] issue #48: states at the starts of the last ckpt_tail messages of a prompt (the role marker token
    // ckpt_mark, <|im_start|>; not within tail_skip rows of the prompt end: the generation prompt), kind 8, the newest
    // ckpt_tail of them kept per conversation on top of ckpt_keep. A client that changes or drops the prompt's last
    // message(s) (a trailing runtime-context message, reasoning stripped from the reply) resumes at that message's start
    // instead of the system end (125K: 15.5 s -> 0.5 s per turn). Default 2 (the append-only agent loop and
    // 1-64 agents plan none, no measured loss; +0.12 GB host per planned state). FLASH_CKPT_TAIL=0: off
    int ckpt_tail = 2, ckpt_mark = 248045, tail_skip = 16;
    bool tail_snap = false;  // FLASH_CKPT_TAIL_SNAP=1: also on cards with > 10 GB of host-backed experts (review M3)
    int tail_state = -1;     // whether the last start could plan them (logged when it changes)
    bool tail_cheap() const {  // every card <= 10 GB of host-backed experts: a prefill stop costs no expert restage
        for (Worker* w : W) if (w->cold_bytes() > 10e9) return false;
        return true;
    }
    unsigned long long tick = 0;
    const Conv* hold = nullptr;   // the conversation a start is restoring from (never evicted meanwhile)
    const Pin* hold_pin = nullptr;  // the pinned prefix a start is restoring from (drop_pin skips it meanwhile)
    long long n_evict = 0, n_restore = 0, n_sync = 0, n_move = 0, n_grow = 0, n_slot_evict = 0, n_pause = 0, n_resume = 0;
    unsigned long long admit_tick = 0, pause_tick = 0;
    bool log = false;             // FLASH_SLOT_LOG=1: archive / restore / pool events on stderr
    // prompt being prefilled (qe_start_begin .. qe_start_finish)
    struct Pf {
        bool on = false;
        int slot = 0;
        std::vector<int> ids;
        int n = 0, i = 0, hint = 0, nxt = 0, reused = 0, copied = 0;
        bool from_archive = false;  // (qe_last_* after its finish: another start may have run in between)
        double idle_s = -1;         // its conversation's idle time before this start (the restore line)
        std::vector<int> cks;     // checkpoint positions still ahead (ascending)
        std::vector<int> marks;   // [ckpt-tail] the message-start ones among them (kind 8)
        std::vector<int> drafts;
        // image prompt: device-side ids (image rows -> kImgToken + their row of the image table), the (t, h, w) RoPE
        // positions of every row, its rows [img0, img0 + img_n) of the image table
        std::vector<int> dev, r3;
        int img0 = 0, img_n = 0;
        double t_begin = 0, ms_sync = 0, ms_restore = 0, ms_pool = 0;
        bool multi_end = false;   // its last rows ran in a batch with other prompts (qe_prefill_multi): MTP chain row per slot
        int n_multi = 0;          // batches it shared with other prompts (log)
        // FLASH_PAR=pp: the prompt's micro-batches in the stage queues (PpEngine::srv_submit) and its checkpoint states,
        // filled stage by stage as the micro-batches pass (registered when the job is done)
        std::shared_ptr<PpEngine::SrvJob> job;
        std::vector<std::shared_ptr<State>> ckst;
        std::vector<int> ckpos;
        std::vector<int> ckk;     // [q35-d3-ckpt] their kinds (D3: periodic ones moved to a batch end stay periodic)
        bool pp_nf = false;       // its last row had non-finite values (the pipeline's guard of the prompt)
        // [q4-archive-nan] where the start resumed: the state and archived / pinned KV segments it read, the source
        // conversation (-1: none) and kind (slow-start names); a prefill fault drops them (FE::drop_source)
        std::shared_ptr<State> src_st;
        std::vector<std::shared_ptr<Seg>> src_segs;
        int src_conv = -1;
        const char* src_kind = "new";
        bool pack_tried = false;  // [q4-d3-nan-rev M1] pack_for_big ran for this prompt
    };
    // prompts in flight (FLASH_MAX_PREFILLS, default 2): each on its own slot, prefilled chunk by chunk in any order
    // (a short prompt may run between the chunks of a long one); the slot's committed state lives in its storage
    // between chunks (bind switches the workspace)
    std::list<Pf> pfs;
    int max_pf = 2, last_pf_slot = 0;
    // [qfn-ttft-park] replies parked after their first token (qe_park): the slot is released with its conversation (the
    // rows stay in the slot as an idle conversation until a start needs it, then go to the archive like any idle one; a
    // parked conversation's copy is never evicted), the host fields and each card's speculative / sampling / penalty rows
    // kept here; qe_unpark resumes through start_begin's restore without a prefill (resume_mode)
    struct ParkRec {
        int conv = 0;              // Conv::id
        std::vector<int> hist;
        int pending = -1, remain = -1, ck = -1;
        bool pen = false, nolk = false, want_drafts = false, noahead = false;
        long long steer = -1;
        unsigned long long affinity = 0;
        size_t bytes = 0;          // host bytes its archive copy takes at most (the half-budget cap)
        std::vector<std::vector<char>> dev;  // per card: Worker::park_save
        int pf_slot = -1;          // the held copy did not serve: the slot whose rest is prefilled piece by piece (qe_unpark -4)
    };
    std::map<int, ParkRec> parked;
    int park_next = 1;
    long long n_park = 0, n_unpark = 0, n_unpark_pf = 0;
    long long n_force = 0, n_force_drop = 0;  // [forced-batch] qe_force sequences / of them dropped a step launched ahead
    bool resume_mode = false;     // qe_unpark's start_begin: no live-end checkpoint (the reply goes on, it is no turn end)
    Conv* conv_by_id(int id) {
        for (auto& c : convs)
            if (c.id == id) return &c;
        return nullptr;
    }
    bf16* img = nullptr;          // image embedding table (pinned, mapped on every card): rows of the image prompts in flight
    size_t img_cap = 0;           // rows
    Pf* pf_of(int slot) {  // the prompt in flight on slot (slot < 0 or one exposed slot: the newest)
        if (pfs.empty()) return nullptr;
        if (slot < 0 || !batch_api) return &pfs.back();
        for (auto& x : pfs)
            if (x.slot == slot) return &x;
        return nullptr;
    }

    static long long now_ns() {
        return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
    }
    // mode B: the server thread also waits outside run() for the persistent decode (bg_take, bg_stop); the run() monitor
    // covers these waits too (review pp L3). Prompt waits are left to the server's QE_HANG_S (a long prompt can
    // legitimately take longer than FLASH_RUN_TIMEOUT_S).
    struct WaitMon {
        FE* e;
        bool armed;
        WaitMon(FE* fe, const char* tag) : e(fe), armed(fe->run_t0.load() == 0) {
            if (!armed) return;
            e->run_tag.store(tag);
            e->run_t0.store(now_ns());
        }
        ~WaitMon() {
            if (armed) e->run_t0.store(0);
        }
    };
    void run(const char* tag = "job") {
        flash::tl_serving = true;
        run_tag.store(tag);
        qe_diag::job_tag().store(tag);
        if (ppb) {  // the stage threads (one per card); the bound slot first (the prefill flow re-binds between micro-batches)
            const unsigned g = bump_go();
            run_t0.store(now_ns());
            const int cslot = cs, cbase = cs < (int)sl.size() ? sl[cs].base : 0;
            const bool rb = !sl.empty();
            ppb->all([&](int r, Worker* w) {
                if (rb) w->use_slot(cslot, cbase);
                job(r);
                rank_gen[r].store(g);
            });
            run_t0.store(0);
            qe_diag::job_tag().store(nullptr);
            return;
        }
        {
            run_t0.store(now_ns());  // (before the gate: a registration that never returns is a hang the monitor ends, re-review 3 L1)
            qe_drv::Step gate;  // (no host-memory registration while the ranks launch: drv_gate.h, issue #32)
            done.store(0);
            const unsigned g = bump_go();
            job(0);
            rank_gen[0].store(g);
            while (done.load(std::memory_order_acquire) != ng - 1) std::this_thread::yield();
            run_t0.store(0);
        }
        qe_diag::job_tag().store(nullptr);
        // KV in RAM (lazy pinning): a release a launch found due, now that no rank is in a step (the workers are idle)
        for (int r = 0; r < ng; r++)
            if (W[r]->kvh_release_due()) {
                WaitMon mon(this, "kv_host_release");  // (the run() monitor covers the gate wait and the unregister)
                qe_drv::Reg g;
                W[r]->kv_host_release();
            }
    }
    // the run() monitor (see run_t0): prints the job, the elapsed time and the ranks that have not finished, then ends
    // the process through the watchdog's host timeout (exit code 75). No CUDA call here: the driver may be the stuck part.
    // Off by default under a profiler or sanitizer (CUDA injection: ncu, nsys, compute-sanitizer), where one batch
    // can take minutes; FLASH_RUN_TIMEOUT_S set explicitly wins. A debugger attached (TracerPid) holds it back too.
    static bool traced() {
        FILE* f = fopen("/proc/self/status", "r");
        if (!f) return false;
        char line[256];
        long tp = 0;
        while (fgets(line, sizeof line, f))
            if (!strncmp(line, "TracerPid:", 10)) { tp = atol(line + 10); break; }
        fclose(f);
        return tp != 0;
    }
    void start_monitor() {
        for (auto& x : rank_gen) x.store(0);
        double tmo = env_double("FLASH_RUN_TIMEOUT_S", 120.0);
        if (!env_set("FLASH_RUN_TIMEOUT_S") && (env_str("CUDA_INJECTION64_PATH") || env_str("NV_COMPUTE_PROFILER_PERFWORKS_DIR"))) {
            fprintf(stderr, "[qflash] a CUDA profiler / sanitizer is attached: the run() monitor is off (FLASH_RUN_TIMEOUT_S "
                    "turns it on)\n");
            tmo = 0;
        }
        if (!(tmo > 0) || ng > 16) return;
        mon = std::thread([this, tmo] {
            while (!quit.load()) {
                std::this_thread::sleep_for(std::chrono::milliseconds(250));
                const long long t0 = run_t0.load();
                if (!t0 || (now_ns() - t0) / 1e9 < tmo) continue;
                if (traced()) continue;  // a debugger holds the process (breakpoint): no stall
                const unsigned g = go.load();
                std::string late;
                for (int r = 0; r < ng; r++)
                    if (rank_gen[r].load() != g) late += " " + std::to_string(r) + " (GPU" + std::to_string(devs[r]) + ")";
                if (run_t0.load() != t0) continue;  // it finished meanwhile
                char what[512];
                snprintf(what, sizeof what, "engine job '%s' not finished after %.0f s (FLASH_RUN_TIMEOUT_S); ranks still in it:%s. "
                         "A rank stuck in a CUDA call means the driver or a GPU stalled: check `dmesg` for Xid lines",
                         run_tag.load(), (now_ns() - t0) / 1e9, late.empty() ? " none (rank 0's own wait)" : late.c_str());
                fflush(stdout);
                qe_wd_host_timeout(what);
            }
        });
    }
    // the single-sequence path works on slot s from now on
    void bind(int s) {
        drain();
        const int b = sl[s].base;
        job = [&](int r) { W[r]->use_slot(s, b); };
        run("bind");
        if (s != cs) {  // the lookup history on the devices belonged to the previous slot
            sl[s].lk_stale = true; sl[s].ck = -1;  // (qfn_confk L3 kept as is: keeping ck would change the server's text vs 1.3.5.9, qfn_fix136 review M2)
            lk_next = 0;
            prev_lk = false;
        }
        cs = s;
    }
    // trunk forward of toks at pos (n-gram rows from hist + toks; toks are appended to hist)
    int forward(const std::vector<int>& toks, int pos) {
        const int m = toks.size();
        auto& hist = S().hist;
        for (int i = 0; i < m; i++) {
            hist.push_back(toks[i]);
            ngram_row(ht, hist, (int)hist.size() - 1, ple.data() + (size_t)i * H);
        }
        if (ppb) {  // through the stages in order (the bound slot bound in each stage's task)
            std::vector<int> o(MAXM);
            ppb->forward(toks.data(), pos, m, ple.data(), o.data(), -1, 0, cs, sl[cs].base);
            outs = o;
            return outs[m - 1];
        }
        job = [&, m, pos](int r) {
            std::vector<int> o(MAXM);
            W[r]->forward(toks.data(), pos, m, ple.data(), o.data(), nullptr, -1);
            if (r == 0) outs = o;
        };
        run("forward");
        return outs[m - 1];
    }
    int mtp(const std::vector<int>& toks, int pos, bool chain) {
        const int m = toks.size();
        if (ppb) return ppb->mtp(toks.data(), pos, m, chain, cs, sl[cs].base);
        job = [&, m, pos, chain](int r) {
            std::vector<int> o(MAXM);
            W[r]->forward_mtp(toks.data(), pos, m, chain, o.data());
            if (r == 0) outs = o;
        };
        run("mtp");
        return outs[m - 1];
    }

    static double now_ms() {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
    }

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
    // (guard_rule.h).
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
            if (write && budget && !q.synced) sync(s);
            Conv* c = q.conv;
            c->slot = -1;
            const bool part = budget && !q.synced && !q.fault;
            // states past the archived rows serve no restore once it left the slot (ck_usable / end_usable need the rows):
            // KV in RAM, its rows may have been dropped while resident (drop_rows) and the write just failed
            if (part) kve::cut(*c, c->kv_n);
            const bool keep_it = budget && kve::reachable(*c);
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
                char it[24] = "n/a";
                if (idle >= 0) snprintf(it, sizeof it, "%.1f s", idle);
                fprintf(stderr, "[qflash] slot %d released: conversation %d, %zu tokens, idle %s -> %s (%s)\n", s, id,
                        q.hist.size(), it, !keep_it ? "lost" : part ? "archive, earlier state only" : "archive", why);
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
            if (ram) {  // [dyn-slots-r2fix] (review M2 / M1) checked before the write: the copy survives (room for one more of its
                // size), and a write above the request-path cap is left to pre_archive's chunks (it leaves on a later pass, synced)
                size_t need = 0, need_card = 0;
                write_need(i, need, need_card);
                const bool fits = slotp::copy_fits(aused(), copy_have(*q.conv), q.synced ? 0 : need, 0, eff_budget());
                if (!slotp::ram_reclaim_may(by_ss, n_ss, host_press, fits, q.synced, (long long)need_card, write_cap())) continue;
            }
            bool written = q.synced || sync(i, 1 << 30, true, pressure ? ROOM_OLDER : ROOM_NONE);
            if (!q.conv) continue;
            if (!written && now1[i]) continue;  // taken before its wait: it leaves only with its archive copy (review M1)
            if (!written && q.conv->parked > 0) continue;  // a parked reply leaves only with its copy (qfn_park_review M1)
            if (!written) {  // it does not fit: it stays in VRAM, or it is the first refused one and leaves anyway (any conversation)
                if (!refused.leaves(pressure)) continue;
            } else if (!q.synced || !q.conv->end || q.conv->toks.size() != q.hist.size()) {
                continue;  // (no end state)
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
            CHECK(off == b.n[r], "flash archive: blob size mismatch (%zu vs %zu)", off, b.n[r]);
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
    // the archive's byte limit now: the budget, capped by what the host can give (host_mem.h: the archive's free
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
    // are not listed yet: their slab is skipped, never released), and every piece must fit (host_slabs.h plan) before anything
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
    // ---- runtime host-memory pressure (host_pressure.h): the staged response, stepped by qe_mem_guard and qe_archive_more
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
    std::shared_ptr<State> save_state(int s, bool pend, int kind, Room mode = ROOM_REQUIRED) {
        auto pc = [&](int r, std::vector<Worker::Piece>& ps) { W[r]->state_pieces_of(s, pend, ps); };
        auto pcs = [&](int r, std::vector<Worker::Piece>& ps) { W[r]->state_sizes_of(s, pend, ps); };  // ([scale-s16] review M1: no side effect)
        auto st = new_blob<State>(sizes_of(pcs), sl[s].conv, mode);
        if (!st) return nullptr;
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
            if (t1 == hn && end && !q.dirty) add(sizes_of([&](int r, std::vector<Worker::Piece>& ps) { W[r]->state_sizes_of(s, true, ps); }));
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
        c->toks = q.hist;
        c->end = nullptr;
        if (!q.dirty) {
            c->end = save_state(s, true, 0, mode);
            if (!c->end) return false;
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
        for (auto& x : dk_idx) files += x.bytes;
        if (disk_short(files)) return false;
        while (dk_used + need > dk_budget || disk_short(0)) {
            auto lru = dk_idx.end();
            for (auto it = dk_idx.begin(); it != dk_idx.end(); ++it)
                if (lru == dk_idx.end() || it->last_s < lru->last_s) lru = it;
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
            add(c.end, kvd::END_STATE, c.end->pos, c.end->prev_m, c.end->pend, c.end->kind);
            states++;
        }
        for (auto& x : c.ck)
            if (x != c.end && x->pos > 0 && x->pos <= kv) {
                add(x, kvd::CK_STATE, x->pos, x->prev_m, x->pend, x->kind);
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
        char name[64];
        // (the fingerprint in the name: the same text under another configuration is another file, never replaced by this one)
        snprintf(name, sizeof name, "/%016llx_%d.qfk", (unsigned long long)(kvd::hash_bytes(c.toks.data(), (size_t)n * 4) ^ kvd::hash_bytes(dk_fp.data(), dk_fp.size()) ^
                                                                (j.m.steer.empty() ? 0 : kvd::hash_bytes(j.m.steer.data(), j.m.steer.size()))), n);
        j.path = dk_dir + name;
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
                fprintf(stderr, "[qflash] disk cache: saved %zu tokens, %.2f GB in %.1f s (%s)\n", dk_idx.back().m.toks.size(),
                        dk_idx.back().bytes / 1e9, d.ms / 1000.0, d.path.c_str());
            } else if (!d.cancelled) {
                if (c) c->dk_sig = 0;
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
                if (x) { x->pos = b.a; x->prev_m = b.b; x->pend = b.pend; x->kind = b.st_kind; }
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
    // Everything that shapes a file's bytes: format, build (kernels and layouts change between builds), weights (path, every
    // safetensors file's size and date), card count and layout (TP / pipeline stages, bytes of a period and of a state per card),
    // KV in RAM or VRAM, YaRN, the n-gram table and the router. Files with anything else are refused.
    std::string dk_fingerprint(const std::string& model) {
        std::ostringstream fp;
        char rp[PATH_MAX];
        fp << "qfk2|build " << qe_internal_build_id() << "|" << (realpath(model.c_str(), rp) ? rp : model.c_str());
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
        for (int r = 0; r < ng; r++) {
            std::vector<Worker::Piece> a, b, c;
            W[r]->kv_pieces_at(0, 0, period, a);
            W[r]->state_sizes_of(0, false, b);  // (sizes only: slot 0's block stays lent, review L1)
            W[r]->state_sizes_of(0, true, c);
            fp << "|" << bytes_of(a) << "," << bytes_of(b) << "," << bytes_of(c);
        }
        return fp.str();
    }
    // a file passed its header: are its pieces exactly what this engine would copy? (xfer stops the process on a mismatch)
    bool dk_fits(const kvd::Meta& m) {
        if (m.ng != ng) return false;
        for (auto& b : m.blobs)
            for (int r = 0; r < ng; r++) {
                std::vector<Worker::Piece> ps;
                if (b.kind == kvd::KV_SEG) W[r]->kv_pieces_at(0, b.a, b.b, ps);
                else W[r]->state_sizes_of(0, b.pend != 0, ps);
                if (bytes_of(ps) != b.size[r]) return false;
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
    // ---- preemption: active sequences that do not all fit the pool
    bool prefilling(int s) const {
        for (auto& x : pfs)
            if (x.slot == s) return true;
        return false;
    }
    // region periods a running slot needs for its next step (+ the reserve: its floor)
    int floor_of(const Slot& q) const { return std::min(np, periods_for((int)q.hist.size() + MAXP + 2 + reserve)); }
    // slot v leaves the pool: its KV rows -> its conversation's archive (synced up to its tokens), region freed
    bool pause_slot(int v) {
        Slot& q = sl[v];
        if (q.paused || !q.active || !q.conv || !q.cap || q.pending < 0 || prefilling(v) || !budget) return false;
        // mode B: a member of the persistent decode runs up to FLASH_PPB_AHEAD steps past hist; settle them into hist
        // before hn is read, so the archive covers every row the device wrote (review pp H1)
        const int hn0 = q.hist.size();
        ppb_settle();
        if (v == cs) drain();
        if (bin) bdrop();  // [qfn-bdec4-ahead] a batched step launched ahead may write this slot's region (review H1)
        const int hn = q.hist.size();
        if (!sync(v, hn, false) || q.conv->kv_n < hn) {
            if (log) fprintf(stderr, "[qflash] pool: slot %d (%d tokens) cannot be paused: no archive room\n", v, hn);
            return false;
        }
        if (log)
            fprintf(stderr, "[qflash] pool: slot %d paused at %d tokens (prio %d; %d of them from steps run ahead), region [%d, %d) freed\n",
                    v, hn, prio_of(v), hn - hn0, q.base, q.base + q.cap);
        q.cap = 0;
        q.paused = true;
        q.pause_t = ++pause_tick;
        q.bhist = -1;
        n_pause++;
        update_top();
        rebind();
        return true;
    }
    // a paused slot comes back (same rows, same state): only when the room left keeps every running sequence's floor
    bool unpause_slot(int v, const std::vector<int>& protect) {
        Slot& q = sl[v];
        if (!q.paused) return true;
        const int hn = q.hist.size();
        int held = 0, deficit = 0;
        for (int j = 0; j < (int)sl.size(); j++) {
            const Slot& x = sl[j];
            if (!x.active || x.paused) continue;
            held += x.cap;
            if (!prefilling(j)) deficit += std::max(0, floor_of(x) - x.cap);
        }
        if (held + deficit + floor_of(q) > np) return false;
        std::vector<int> pr = protect;
        pr.push_back(v);
        if (!ensure_region(v, hn + MAXP + 2, pr)) return false;
        const int b = q.base;
        Conv* c = q.conv;
        if (c->kv_n < hn)  // every row up to hn must come back from the archive (review pp H1: steps run ahead of a pause)
            fprintf(stderr, "[qflash] BUG: slot %d resumes at %d tokens but its archive holds %d: the rows past it are lost\n", v, hn,
                    c->kv_n);
        job = [&](int r) { W[r]->kv_claim(hn); };
        run("unpause_slot");
        for (auto& g : c->segs) xfer_part(*g, b, g->t0, g->t1, hn);
        q.paused = false;
        n_resume++;
        if (log) fprintf(stderr, "[qflash] pool: slot %d resumed at %d tokens in [%d, %d)\n", v, hn, q.base, q.base + q.cap);
        return true;
    }
    // a slot paused with a context too long for the whole pool never resumes: it ends like a sequence that has no room alone,
    // instead of waiting with no deadline (review Low 8)
    bool paused_forever(const Slot& q) const { return q.paused && (long long)q.hist.size() + MAXP + 2 > (long long)np * period; }
    // room for slot s's next step (tokens positions); when the active sequences do not all fit, the most recently admitted
    // one pauses, every conversation alike (user decision 2026-11-12: no prio order; never a prompt being prefilled). False: s has no
    // room (paused itself: q.paused, else it is alone and does not fit the pool)
    bool room_or_pause(int s, int tokens, const std::vector<int>& protect) {
        if (ensure_region(s, tokens, protect)) return true;
        while (true) {
            int v = -1, others = 0;
            for (int j = 0; j < (int)sl.size(); j++) {
                const Slot& x = sl[j];
                if (!x.active || x.paused || !x.cap || x.pending < 0 || prefilling(j)) continue;
                if (j != s) others++;
                if (v < 0 || qe_pool::pauses_first(x.admit, sl[v].admit)) v = j;
            }
            if (others == 0 || v < 0 || !pause_slot(v)) return false;
            if (v == s) return false;
            if (ensure_region(s, tokens, protect)) return true;
        }
    }
    // paused slots of `slots` back in pause order (first paused first, no prio order), strictly head-of-line
    void resume_paused(const int* slots, int n) {
        std::vector<int> pz;
        for (int i = 0; i < n; i++)
            if (sl.at(slots[i]).paused) pz.push_back(slots[i]);
        std::stable_sort(pz.begin(), pz.end(), [&](int a, int b) {
            return qe_pool::resumes_first(sl[a].pause_t, sl[b].pause_t);
        });
        for (int v : pz)
            if (!unpause_slot(v, std::vector<int>(slots, slots + n))) break;
    }
    int free_slot() const {
        for (int i = 0; i < (int)sl.size(); i++)
            if (!sl[i].conv && !sl[i].active) return i;
        return -1;
    }
    // ---- [dyn-slots-r0/r1] dynamic slots (src/slot_policy.h): the user's max is sl.size; a slot
    // is claimed while its state block is not lent to the expert cache ([qfn-bdec-lend]); lending off (PP, 1 slot,
    // FLASH_SS_LEND=0, no expert cache): every slot counts as claimed, so the pick is 2.0's
    // [dyn-slots-r1fix] (review L1) the bound slot is claimed too: ss_release sets its bit, but ec_tick never lends it while bound
    bool slot_claimed(int i) const { return W.empty() || i == cs || !W[0]->ss_lent(i); }
    int claimed_n() const {
        int a = 0;
        for (int i = 0; i < (int)sl.size(); i++) a += slot_claimed(i);
        return a;
    }
    // a claim costs the expert cache nothing on every rank (published every 64 launches by each worker: a heuristic)
    bool grow_free() const {
        const int a = claimed_n();
        for (Worker* w : W)
            if (w->ec_enabled() && w->ss_lending() && !slotp::grow_free_rank(w->ec_spare_pub_.load(), w->ec_ss_per_pub_.load(), a))
                return false;
        return true;
    }
    long long n_dgrow = 0, n_dreuse = 0, n_dqueue = 0, n_dfree = 0;  // slot picks by kind (qe_slot_counters)
    long long n_dwrite_us = 0, n_dwrite_max_us = 0;  // [dyn-slots-r2fix] (review L3) reuse archive writes on a request's path
    long long n_map_refused = 0;  // [dyn-slots-r3] lazy blocks no card could back (the start reused an idle slot or queued)
    // [dyn-slots-r3] slot y's lazy state block backed on every rank, or on none. true: backed (or not lazy)
    // [dyn-slots-r3fix] (review M2) two phases: every rank first says whether it could back the block (ss_can_back: free +
    // movable resident groups >= block + low mark, no side effects); only when all say yes do the ranks move groups and map. A
    // map that still fails (the estimate was off) is undone on every rank (slotp::back_all_or_none). (review L6) the refusal
    // line: the first one, then at most one per minute with the count since
    std::vector<double> map_refused_t;  // per slot: when its block was last refused (a retry waits FLASH_SLOT_MAP_RETRY_S, 2 s)
    double map_refused_log_t = -1e18;
    long long map_refused_logged = 0;
    bool back_slot(int y) {
        bool all = true;
        for (Worker* w : W) all = all && w->ss_backed(y);
        if (all) return true;
        static const double retry_ms = env_double("FLASH_SLOT_MAP_RETRY_S", 2.0) * 1e3;
        if ((int)map_refused_t.size() < (int)sl.size()) map_refused_t.assign(sl.size(), -1e18);
        if (now_ms() - map_refused_t[y] < retry_ms) return false;  // (refused a moment ago: no new check per start)
        const double t0 = now_ms();
        const long long mv0 = W[0]->ss_map_moved_.load();
        int phase = 0;
        const int bad = slotp::back_all_or_none(
            ng,
            [&](std::vector<char>& ok) { job = [&](int r) { ok[r] = W[r]->ss_can_back(y); }; run("back_slot"); },
            [&](std::vector<char>& ok) { job = [&](int r) { ok[r] = W[r]->ss_map(y); }; run("back_slot"); },
            [&] { job = [&](int r) { W[r]->ss_unmap(y); }; run("back_slot"); }, &phase);
        if (bad < 0) {  // (one line per block, at most once per slot and process)
            fprintf(stderr, "[qflash] slots: slot %d's state block backed on %d card%s (%.1f ms, %.0f MB of expert groups moved to host on GPU%d)\n", y,
                    ng, ng > 1 ? "s" : "", now_ms() - t0, (W[0]->ss_map_moved_.load() - mv0) / 1048576.0, W[0]->device());
            return true;
        }
        n_map_refused++;
        map_refused_t[y] = now_ms();
        if (map_refused_logged == 0 || now_ms() - map_refused_log_t >= 60e3) {
            char since[96] = "";
            if (map_refused_logged > 0) snprintf(since, sizeof since, "; %lld refusals since the last line", n_map_refused - map_refused_logged);
            fprintf(stderr, "[qflash] slots: grow refused on GPU%d (%s for slot %d's state block): an idle slot is reused, else the request "
                            "waits%s\n", W[bad]->device(), phase == 1 ? "no movable VRAM" : "the map failed after the moves, undone on every card", y, since);
            map_refused_log_t = now_ms();
            map_refused_logged = n_map_refused;
        }
        return false;
    }
    int a_peak = 1;
    bool dyn_serving = false;  // the load is done: the start-up calibration's starts are neither logged nor counted
    bool pick_scratch = false;  // [dyn-slots-r1fix] (review L2) acquire_slot for a steering capture's scratch run: not counted
    // [dyn-slots-r1fix] (review L2) requests refused NO_ROOM (the server queues and retries them): counted once per request
    std::unordered_set<uint64_t> q_keys;
    // acquire_slot's view of the slots (slot_policy.h scan): conversation, taken, claimed, protected, parked, idle, turns,
    // tokens, LRU tick, resident cache groups in a lent block
    std::vector<slotp::SlotView> slot_views(const std::vector<int>& protect, double now_s) const {
        std::vector<slotp::SlotView> v(sl.size());
        for (int i = 0; i < (int)sl.size(); i++) {
            const Slot& q = sl[i];
            slotp::SlotView& x = v[i];
            x.conv = q.conv != nullptr;
            x.active = q.active;
            x.claimed = slot_claimed(i);
            x.protect = std::find(protect.begin(), protect.end(), i) != protect.end();
            if (!x.claimed)
                for (Worker* w : W) x.res += i < 64 ? w->ss_res_pub_[i].load(std::memory_order_relaxed) : 0;
            for (Worker* w : W) x.backed = x.backed && w->ss_backed(i);  // [dyn-slots-r3]
            if (!q.conv) continue;
            x.parked = q.conv->parked;
            x.idle_s = q.idle_ms > 0 ? now_s - q.idle_ms / 1e3 : now_s - q.conv->t_used;
            x.turns = q.conv->turns;
            x.tokens = (long long)q.hist.size();
            x.used = rank_of(*q.conv).used;
        }
        return v;
    }
    // [dyn-slots-r2fix] (review M2) the bytes slot s's archive write still needs: rows [kv_n, hist) and its end state, page-
    // rounded as new_blob rounds them; in all and on the busiest card (the cards write in parallel)
    void write_need(int s, size_t& all, size_t& card) {
        all = card = 0;
        const Slot& q = sl[s];
        if (!q.conv) return;
        const int hn = (int)q.hist.size(), t0 = std::min(q.conv->kv_n, hn), b = q.base;
        std::vector<size_t> per(ng, 0);
        auto add = [&](const std::vector<size_t>& v) { for (int r = 0; r < ng; r++) per[r] += (v[r] + 4095) / 4096 * 4096; };
        if (hn > t0) add(sizes_of([&](int r, std::vector<Worker::Piece>& ps) { W[r]->kv_pieces_at(b, t0, hn, ps); }));
        if (!q.dirty) add(sizes_of([&](int r, std::vector<Worker::Piece>& ps) { W[r]->state_sizes_of(s, true, ps); }));
        for (size_t x : per) { all += x; card = std::max(card, x); }
    }
    // the bytes c's archive copy holds now (rows, end state, checkpoints: copy_bytes without the KV-in-RAM spare rule)
    static size_t copy_have(const Conv& c) {
        size_t n = 0;
        for (auto& g : c.segs) n += blob_bytes(*g);
        if (c.end) n += blob_bytes(*c.end);
        for (auto& x : c.ck) n += blob_bytes(*x);
        return n;
    }
    // (review M3) what a new prompt of n tokens writes into the archive with ROOM_REQUIRED soon after its start: its checkpoint
    // states (slotp::incoming_states) and, with KV in VRAM, its rows
    size_t incoming_bytes(int n) {
        size_t st = 0, rows = 0;
        for (size_t x : sizes_of([&](int r, std::vector<Worker::Piece>& ps) { W[r]->state_sizes_of(0, true, ps); })) st += (x + 4095) / 4096 * 4096;
        if (!W[0]->kv_stream() && n > 0)
            for (size_t x : sizes_of([&](int r, std::vector<Worker::Piece>& ps) { W[r]->kv_pieces_at(0, 0, n, ps); })) rows += (x + 4095) / 4096 * 4096;
        return (size_t)slotp::incoming_states(n, ckpt_every, ckpt_keep, end_cut, ckpt_tail) * st + rows;
    }
    // (review M1) the largest archive write a new request's path takes for a reuse, per card: FLASH_DYN_WRITE_MB (default 256,
    // ~20K tokens with KV in RAM on Qwen4; < 0: no cap); a larger one grows instead and leaves later through pre_archive's chunks
    static long long write_cap() {
        static const long long c = env_int("FLASH_DYN_WRITE_MB", 256) < 0 ? -1 : (long long)env_int("FLASH_DYN_WRITE_MB", 256) << 20;
        return c;
    }
    // [dyn-slots-r1fix] (review M3) the idle-time archive of the idle conversation the next new one would reuse: while the
    // expert cache is short (a grow is not free), the LRU candidate without a whole archive copy is written (ROOM_NONE: nothing
    // else is evicted, a refused write leaves it as it is) and stays resident; acquire_slot / the reclaim then find it synced
    // and skip the write. The server's idle archiver (qe_archive_more) covers a fully idle server; this covers the gaps while
    // other sequences decode. FLASH_DYN_PREARCHIVE=0: off
    // [dyn-slots-r2fix] (review M1 / M2) in chunks, as qe_archive_more: FLASH_DYN_PREARCHIVE_MB per card (default 32) at most
    // every FLASH_DYN_PREARCHIVE_MS (default 30 ms), so a decode step or a request arriving meanwhile waits for one chunk (a few
    // ms), not the whole write (161 ms at 60K before). Candidates (slotp::prearch_pick): cold ones, and long ones (>= the warm
    // tokens) from half the warm time on, so a long conversation is synced before it turns cold. A new candidate is picked at
    // most once a second, and only when its copy survives (slotp::copy_fits: room for one more of its size, checked before)
    double pre_last = 0, pre_chunk_t = 0;
    int pre_slot = -1, pre_conv = -1;
    long long n_prearch = 0;
    void pre_archive() {
        static const bool dyn = env_int("FLASH_DYN_SLOTS", 1) != 0, on = env_int("FLASH_DYN_PREARCHIVE", 1) != 0;
        static const bool kvram = env_int("FLASH_DYN_KVRAM", 1) != 0;  // [dyn-slots-r2]
        static const double chunk_ms = env_double("FLASH_DYN_PREARCHIVE_MS", 30.0);
        static const long long chunk_b = (long long)std::max(1, env_int("FLASH_DYN_PREARCHIVE_MB", 32)) << 20;
        if (!dyn || !on || !dyn_serving || !budget || ppb || !pfs.empty() || W.empty() || (W[0]->kv_stream() && !kvram) || !W[0]->ec_enabled() ||
            !W[0]->ss_lending())
            return;
        const double t = now_ms();
        int s = pre_slot;
        if (s >= 0 && (s >= (int)sl.size() || !sl[s].conv || sl[s].conv->id != pre_conv || sl[s].synced || sl[s].active || sl[s].paused ||
                       sl[s].idle_ms <= 0))
            s = pre_slot = -1;  // (taken, finished or gone meanwhile)
        if (s >= 0 && t - pre_chunk_t < chunk_ms) return;
        if (s < 0 && t - pre_last < 1000.0) return;
        if (qe_hostmem::deficit() || qe_memp::holding()) return;  // (as qe_archive_more: no optional copies under host pressure)
        if (s < 0) {
            pre_last = t;
            int lent = 0;
            for (int i = 0; i < (int)sl.size(); i++) lent += !slot_claimed(i) && !sl[i].conv && !sl[i].active;
            if (!lent || grow_free()) return;  // a new conversation would grow: nothing to prepare
            static const double t_warm = env_double("FLASH_DYN_WARM_S", env_double("FLASH_EC_RECLAIM_SS_S", 10.0));
            static const long long warm_tok = env_int("FLASH_DYN_WARM_TOKENS", 4096);
            std::vector<slotp::SlotView> v = slot_views({}, t / 1e3);
            for (int i = 0; i < (int)sl.size(); i++)  // (whole copies and paused / un-released slots are not candidates)
                if (sl[i].synced || sl[i].paused || sl[i].idle_ms <= 0) v[i].active = true;
            s = slotp::prearch_pick(v, t_warm, warm_tok);
            if (s < 0) return;
            size_t need = 0, need_card = 0;
            write_need(s, need, need_card);
            if (!slotp::copy_fits(aused(), copy_have(*sl[s].conv), need, 0, eff_budget())) return;  // (it would not survive: no write)
            pre_slot = s;
            pre_conv = sl[s].conv->id;
        }
        pre_chunk_t = t;
        Slot& q = sl[s];
        if (s == cs) drain();
        const int hn = (int)q.hist.size(), id = q.conv->id;
        bool ok = true, done = false;
        if (q.conv->kv_n < hn) {  // rows: one chunk of whole periods (as qe_archive_more)
            size_t per = 0;
            for (int r = 0; r < ng; r++) {
                std::vector<Worker::Piece> ps;
                W[r]->kv_pieces_at(0, 0, period, ps);
                per = std::max(per, bytes_of(ps));
            }
            const long long np2 = std::max<long long>(1, chunk_b / (long long)std::max<size_t>(per, 1));
            const int upto = (int)std::min<long long>(hn, ((long long)q.conv->kv_n / period + np2) * period);
            ok = sync(s, upto, false, ROOM_NONE);
        } else {  // the end state: the copy is whole
            ok = sync(s, 1 << 30, true, ROOM_NONE);
            done = ok;
        }
        if (!ok) pre_slot = -1;
        if (done) {
            pre_slot = -1;
            n_prearch++;
        }
        if ((log && done) || !ok)
            fprintf(stderr, "[qflash] slots: idle conversation %d (slot %d, %d tokens) %s in idle time\n", id, s, hn,
                    ok ? "archived" : "not archived (the archive cannot take it without evicting)");
    }
};
// [q4-d3-nan] the prefill batch every TP rank can take: the ranks' KV pools differ by a few periods ([q35-kvauto]), so
// their big-batch tails start at different rows and al_room() may say yes on one rank and no on another; batches are
// sized once for all ranks, so the smallest limit (pf_batch() of rank 0 alone let the other rank's CHECK abort)
// ctx_end ([q4-d3-nan-rev L4]): the absolute end of the coming batches when known (the prompt's region offset + its
// length, as prefill_batch's CHECK counts it); 0: the pool top (kv_top_), which bounds every region (ensure_region ->
// update_top runs before a prompt's first batch, and nothing in the prefill loops raises it)
static int pf_batch_all(const std::vector<Worker*>& W, long long ctx_end = 0) {
    int b = INT_MAX;
    for (Worker* w : W) b = std::min(b, w->pf_batch(ctx_end));
    return b;
}


// [qfn-pf-bgap] the engine's n-gram rows helper (next batch's rows during the current batch)
static void ra_make(FE* e) {
    if (e->ra) return;
    const HostTables* ht = &e->ht;
    e->ra.reset(new flash_ng::RowsAhead((size_t)H * 2, [ht](const std::vector<int>& w, int t, int mm, unsigned short* o,
                                                            const std::atomic<bool>* cancel) { ngram_rows(*ht, w, t, mm, (bf16*)o, cancel); }));
}
}  // namespace

extern "C" {

// [q4cp-tp] FLASH_PP_CP: the pp_prefill flavour on 2 cards: 1 = D3 (two full-layer C workers, context-parallel), 0 = mode A
// (layer pipeline). Qwen4 default 1 (user 12-04), QFN default 0
// [q4int2-review H1] D3's C workers push into the peer card's memory directly (no staged fallback): only with peer access
// both ways and the engine's P2P mode on (QE_P2P=0: off). Set once in qe_create before any use
static bool g_cp_peer = false;
// [cp-host] D3 without peer access: the C workers' pushes go through pinned host memory (Worker::cph_). On by default on
// Windows (WDDM has no P2P on GeForce), opt-in elsewhere (FLASH_CP_HOST=1); g_cp_ok: D3 possible at all
static bool g_cp_host = false, g_cp_ok = false;
// [win-d3-excl] D3 over host memory beside TP2 work (Windows / WDDM): the TP ranks' collectives spin in kernels on host
// flags; next to a running C-worker prefill the two cards deadlocked (a long prompt while two conversations decode, 1st
// run every time, any context): under WDDM a copy whose stream still waits (behind a spinning kernel, an event or a
// stream wait value) holds up every later copy of the context on any stream (kernels on other streams are not held up;
// scripts/two_stream_probe.py). A C worker's expert-staging copies wait behind its k_cp_wait (batch j waits for the
// peer's push of batch j - 1), the TP step's uploads / downloads queue behind them, the other card's TP collective
// spins for that step, and the other C worker's copies queue behind its TP step: a cycle. The engine's watchdog traps
// after QE_COLL_TIMEOUT_MS (20 s); that trap is what logs nvlddmkm event 153, not the OS GPU timeout (TDR): a longer
// TdrDelay does not help. With peer access unchanged. Host mode: TP steps and other TP
// prefills wait while the C workers run (decoders pause for the D3 prefill; it is ~2x faster than TP2 here), and a step
// launched ahead finishes before they start. FLASH_CP_HOST_EXCL=0: off (as before)
static bool cp_host_excl_on() {
    static const bool on = env_int("FLASH_CP_HOST_EXCL", 1) != 0;
    return g_cp_host && on && !flash::g_cp_pace.load(std::memory_order_relaxed);  // ([cp-pace] no gate beside paced batches)
}
// [q4-d3poll] the D3 driver runs slot's prompt (st 1): the TP ranks have no work for it until the hand-over, so a poll
// of it needs no bind (h.st under its lock: the driver thread writes it)
static bool pp_running(FE* e, int slot) {
    if (!e->pph || e->pph->slot != slot) return false;
    std::lock_guard<std::mutex> lk(e->pph->mu);
    return e->pph->st == 1 && e->pph->slot == slot;
}
// [q4-d3poll] steps may be launched ahead while prompts are in flight: only when the one prompt in flight is a D3
// prompt whose driver still runs (not over host memory: there the TP ranks are quiesced between C batches). The
// prompt's start and hand-over drain first (qe_prefill_more_slot). FLASH_D3_AHEAD=0: off (no launch-ahead during a
// prefill, as before)
static bool d3_ahead_beside(FE* e, int slot) {
    static const bool on = env_int("FLASH_D3_AHEAD", 1) != 0;
    return on && e->pph && e->pph->cp && !g_cp_host && pp_running(e, slot);
}
static bool pf_ahead_ok(FE* e) {
    return e->pfs.empty() || (e->pfs.size() == 1 && d3_ahead_beside(e, e->pfs.front().slot));
}
// [cp-pace] D3 over host memory beside decoders without the gate (the copy-queue cycle above). Host-paced batches (Worker::cp_pace_wait) enqueue a layer only once the peer's push of it has landed,
// so no queue ever waits on the other card. FLASH_CP_PACE: 0 off (gate / interleave), 1 prompts that start while
// another conversation decodes (others: graphs + the gate), 2 every D3 prompt
static bool cp_others_decode(FE* e, int slot) {
    for (int s = 0; s < (int)e->sl.size(); s++) {
        const Slot& q = e->sl[s];
        if (s != slot && q.active && !q.paused) return true;
    }
    return false;
}
static bool cp_pace_for(FE* e, int slot) {
    static const int mode = env_int("FLASH_CP_PACE", 0);
    if (!g_cp_host || mode <= 0) return false;
    return mode >= 2 || cp_others_decode(e, slot);
}
// TP work for another slot than the D3 prompt's (slot -1: any) while the C workers run, for the holder's scope:
// [win-d3-yield] FLASH_CP_YIELD_BATCHES=n (default 1): between their batches, after n more batches of the prompt (the C
// workers stop at a batch start, both cards idle; the decoders' gap ~ one D3 batch); 0: until the prompt's end. The
// holder's TP work finishes on the devices (a step launched ahead too) before the C workers go on
struct CpHostHold {
    FE* e;
    bool held = false;
    static int& depth() { static thread_local int d = 0; return d; }  // (nested entry points: the outer one holds)
    CpHostHold(FE* fe, int slot, const char* what) : e(fe) {
        if (depth() > 0 || !e->pph || !e->pph->cp || !cp_host_excl_on()) return;
        PpHy& h = *e->pph;
        if (h.st != 1 || h.slot == slot) return;
        static const int yb = env_int("FLASH_CP_YIELD_BATCHES", 1);
        const double t0 = FE::now_ms();
        if (yb > 0) {
            flash::cp_gate_acquire(yb);
            held = true;
            depth()++;
        } else {
            std::unique_lock<std::mutex> lk(h.mu);
            h.cv.wait(lk, [&] { return h.st != 1; });
        }
        static int said = 0;
        if (said < 4 || e->log) {
            said++;
            fprintf(stderr, "[qflash] D3 over host memory: %s waited %.0f ms for the context-parallel prefill (%s)\n", what,
                    FE::now_ms() - t0, yb > 0 ? "FLASH_CP_YIELD_BATCHES" : "FLASH_CP_HOST_EXCL");
        }
    }
    ~CpHostHold() {
        if (!held) return;
        depth()--;
        for (int r = 0; r < e->ng; r++) { cudaSetDevice(e->devs[r]); cudaDeviceSynchronize(); }
        flash::cp_gate_release();
    }
};
static bool cp_peer_ok(const std::vector<std::string>& devs) {
    if (devs.size() != 2 || !env_int("QE_P2P", 1)) return false;
    int a = 0, b = 0;
    const int d0 = std::stoi(devs[0]), d1 = std::stoi(devs[1]);
    if (d0 == d1) return false;
    if (cudaDeviceCanAccessPeer(&a, d0, d1) != cudaSuccess || cudaDeviceCanAccessPeer(&b, d1, d0) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    return a && b;
}
static bool pp_cp_on() {
#ifdef QE_Q35
    static const int dflt = 1;
#else
    static const int dflt = 0;
#endif
    // (pf2c review L4, pf2c2 review M2: the C workers run the one-rank trunk only; a switch that keeps it off turns D3 off
    // here, in both builds: TP2 prefill instead of the trunk CHECK in a C worker at the first D3 prompt)
    static const bool on = env_int("FLASH_PP_CP", dflt) != 0 && [] {
        const char* off = Worker::pf1r_env_off();
        if (!off) return true;
        fprintf(stderr, "[qflash] context-parallel prefill (D3) off: %s disables the one-rank prefill trunk the C workers run\n", off);
        return false;
    }();
    return on && g_cp_ok;
}
// [q4-i59] what each card's D3 C worker needs beside its TP rank, the one set of numbers every D3 memory decision and log
// line uses: the part kept free while the TP rank loads (FLASH_CP_HOLD_GB) and its band (K / V, batch rows, ring), which
// lives in the TP rank's KV pool when the pool has room to lend it and is the worker's own memory otherwise
static double cp_hold_bytes() { return env_double("FLASH_CP_HOLD_GB", 4.5) * 1e9; }
static double cp_band_bytes(long long cp_ctx, int ng) {
    return (double)Worker::stage_arena_bytes(0, LAYERS, true, true, (int)cp_ctx, ng, env_int("FLASH_CP_BAND_ROWS", 4096));
}
// ---------------------------------------------------------------- FLASH_PAR=pp_prefill: per-request hybrid (PpHy)
// copy rate into card `dst` from pinned host memory (src < 0) or from card src (peer copy), bytes / s; 0 on failure
static double pp_probe_gbs(int dst, int src) {
    const size_t n = (size_t)64 << 20;
    void *d = nullptr, *h = nullptr;
    CUDA_CHECK(cudaSetDevice(dst));
    if (cudaMalloc(&d, n) != cudaSuccess) { (void)cudaGetLastError(); return 0; }
    bool ok = true;
    if (src < 0) ok = cudaHostAlloc(&h, n, cudaHostAllocPortable) == cudaSuccess;
    else { CUDA_CHECK(cudaSetDevice(src)); ok = cudaMalloc(&h, n) == cudaSuccess; CUDA_CHECK(cudaSetDevice(dst)); }
    double gbs = 0;
    if (ok) {
        cudaEvent_t a, b;
        CUDA_CHECK(cudaEventCreate(&a));
        CUDA_CHECK(cudaEventCreate(&b));
        CUDA_CHECK(cudaMemcpy(d, h, n, cudaMemcpyDefault));  // (warm-up)
        CUDA_CHECK(cudaEventRecord(a, 0));
        for (int i = 0; i < 4; i++) CUDA_CHECK(cudaMemcpyAsync(d, h, n, cudaMemcpyDefault, 0));
        CUDA_CHECK(cudaEventRecord(b, 0));
        CUDA_CHECK(cudaEventSynchronize(b));
        float ms = 0;
        CUDA_CHECK(cudaEventElapsedTime(&ms, a, b));
        gbs = ms > 0 ? 4.0 * n / (ms * 1e-3) : 0;
        CUDA_CHECK(cudaEventDestroy(a));
        CUDA_CHECK(cudaEventDestroy(b));
    }
    (void)cudaGetLastError();
    if (h) { if (src < 0) cudaFreeHost(h); else { cudaSetDevice(src); cudaFree(h); cudaSetDevice(dst); } }
    cudaFree(d);
    return gbs;
}

// false: the D3 C workers ran out of device memory while loading ([q4-hogfix]); the caller serves plain TP2
static bool pp_hybrid_init(FE* e, const std::string& model, const std::vector<int>& bounds, const std::vector<std::vector<int>>& cold,
                           const std::vector<float>& prior, const std::vector<int>& draft_ids) {
    (void)model;
    PpHy* h = new PpHy;
    h->bounds = bounds;
    if (e->ng == 2 && pp_cp_on()) {  // [q4cp-tp] two full-layer C workers with views of the TP ranks
        h->cp = true;
        std::vector<const Worker*> vw(e->W.begin(), e->W.end());
        Plan pl = make_plan(1, std::vector<double>(1, 1.0))[0];
        pl.max_seqs = 1;
        struct CpResGuard { CpResGuard() { Worker::set_cp_reserve(cp_smres()); } ~CpResGuard() { Worker::set_cp_reserve(0); } };
        std::optional<CpResGuard> cp_res_guard;  // [q4cp-smres] (review L5: reset on any exit)
        cp_res_guard.emplace();
        // [q4-hogfix] a load-time out-of-memory in a C worker (VRAM taken by other processes after the fit check, or
        // FLASH_CP_FIT=0 on cards too small for D3) throws here instead of ending the process: the TP ranks are loaded, so
        // the engine serves plain TP2. [q4-i59] the half-loaded C workers free everything they allocated
        // (release_failed_load); qe_create then gives the free VRAM to the TP ranks' expert caches (ec_add_free)
        struct OomThrow { OomThrow() { Worker::set_load_oom_throw(true); } ~OomThrow() { Worker::set_load_oom_throw(false); } };
        try {
            OomThrow ot;
            for (int r = 0; r < 2; r++) {
                CUDA_CHECK(cudaSetDevice(e->devs[r]));
                Comm c1 = comm_create(1, ARU_MAX * H, H);
                c1.dev[0] = e->devs[r];
                Worker* c = new Worker(pl, e->devs[r], c1, (int)e->cp_ctx);
                h->S.push_back(c);
                c->set_cold(cold);
                c->set_expert_prior(prior);
                c->set_draft_vocab(draft_ids);
                c->set_views(vw, r);
                c->set_arena(e->W[r]);
                c->load(e->st, e->ht, &e->mst);
                c->alloc_state();
                c->set_ngram(e->ngd);
                c->use_slot(0, 0);
                c->reset();
            }
        } catch (const std::bad_alloc&) {
            (void)cudaGetLastError();
            const int dv = h->S.empty() ? e->devs[0] : h->S.back()->device();
            size_t freed = 0;
            for (Worker* c : h->S) freed += c->release_failed_load();  // [q4-i59] (the objects stay: no destructor, nothing points at them)
            for (int r = 0; r < 2; r++) freed += qe_ws_release_more(e->devs[r]);  // (review L3: their workspace reservations)
            g_cp_part_live.store(false, std::memory_order_relaxed);  // (review L7c: no C worker holds a partition)
            fprintf(stderr, "[qflash] D3 off: the context-parallel workers ran out of device memory while loading (GPU%d); their "
                    "%.2f GB freed, every prompt prefills in plain TP2\n", dv, freed / 1e9);
            delete h;
            return false;
        }
        cp_res_guard.reset();
        h->S[0]->cp_link(h->S[1]);
        h->S[1]->cp_link(h->S[0]);
        for (int r = 0; r < 2; r++) h->S[r]->cp_band_init(e->W[r]);
        // [q35-dfl-ctx] the prompt's last block-input rows from the context-parallel workers into both TP ranks' drafters
        Worker::dfl_cp_setup(e->W.data(), h->S.data());
        // [q35-d3-ckpt] checkpoints inside a D3 prefill: each C worker keeps a device copy of its recurrent state
        // (taken at the batch ends that are checkpoints). FLASH_CP_CKPT=0: none (such prompts keep only the prompt end)
        if (env_int("FLASH_CP_CKPT", 1)) {
            bool ok = true;
            for (int r = 0; r < 2; r++) ok = h->S[r]->cp_snap_init() && ok;
            if (!ok) for (int r = 0; r < 2; r++) h->S[r]->cp_snap_free();
            fprintf(stderr, "[qflash] CP hybrid: D3 checkpoints %s (FLASH_CP_CKPT; state copy %.0f MB per card, in the C worker's memory)\n",
                    ok ? "on" : "off: no room for the state copy", h->S[0]->cp_snap_bytes() / 1048576.0);
        }
        static const long long thr = std::max<long long>(env_ll("FLASH_CP_MIN_TOKENS", 6144), 2 * PFM + 1);  // (review M5; [q35-pf2c2-xo] 1.7.2 server, empty: TP2 / D3 5.6K 423-436 / 456, 6.1K 433-516 / 459, 6.7K 471-512 / 465 ms)
        h->thr = thr;
        // [q35-pf2c2-xo] another slot decoding: D3 from the floor (2 PFM + 1). Plain TP2 interleaves the prompt's chunks with
        // the others' steps (they keep ~6.7 ms gaps) and gets a much longer TTFT; D3 runs beside them (1.7.2 server, 2 decoders:
        // 5K 757 -> 498 ms, 7K 1137 -> 526 ms; the decoders' gaps ~16.5 ms during the prefill). Empty server: thr.
        // FLASH_CP_MIN_TOKENS_BUSY=n another threshold under load (also above thr: fewer D3 prompts beside decoders);
        // 0: off (thr in both cases)
        {
            static const long long tb = env_ll("FLASH_CP_MIN_TOKENS_BUSY", 2 * PFM + 1);
            h->thr_busy = tb > 0 ? std::max<long long>(tb, 2 * PFM + 1) : -1;
        }
        h->cp_ctx = e->cp_ctx;
        fprintf(stderr, "[qflash] CP hybrid: context-parallel prefill on GPU%d + GPU%d (C workers %.2f / %.2f GB), prompts with >= %lld "
                "uncached tokens (FLASH_CP_MIN_TOKENS), >= %lld while another conversation decodes (FLASH_CP_MIN_TOKENS_BUSY)\n",
                e->devs[0], e->devs[1], h->S[0]->weight_gb(), h->S[1]->weight_gb(), h->thr, h->thr_busy >= 0 ? h->thr_busy : h->thr);
        {  // (pf2c2 review L2: both thresholds)
            const long long tb = h->thr_busy >= 0 ? h->thr_busy : h->thr;
            if (h->cp_ctx <= std::min(h->thr, tb))
                fprintf(stderr, "[qflash] CP hybrid: FLASH_CP_MAX_CTX %lld <= the D3 thresholds (%lld idle, %lld busy): no prompt takes D3\n",
                        h->cp_ctx, h->thr, tb);
            else if (h->cp_ctx <= std::max(h->thr, tb))
                fprintf(stderr, "[qflash] CP hybrid: FLASH_CP_MAX_CTX %lld <= FLASH_CP_MIN_TOKENS%s %lld: D3 only %s\n", h->cp_ctx,
                        tb > h->thr ? "_BUSY" : "", std::max(h->thr, tb),
                        tb > h->thr ? "on an otherwise idle server" : "while another conversation decodes");
        }
        if (h->cp_ctx < e->ctx)
            fprintf(stderr, "[qflash] CP hybrid: prompts of up to %lld tokens (FLASH_CP_MAX_CTX); longer ones prefill TP2 (context %d)\n",
                    h->cp_ctx, e->ctx);
        e->pph = h;
        return true;
    }
    // the stages hold one sequence (slot 0); FLASH_MAX_SEQS sizes the TP ranks' slots
    std::vector<const Worker*> views(e->W.begin(), e->W.end());
    h->S = pp_make_stages(e->devs, bounds, e->ctx, e->st, e->ht, &e->mst, cold, prior, draft_ids, e->ngd, views, 1);
    int maxb = 0;
    for (Worker* w : h->S) maxb = std::max(maxb, w->pf_batch());
    h->pp = new PpEngine(h->S, std::max(maxb, MAXP));
    h->pp->all([](int, Worker* w) { w->use_slot(0, 0); w->reset(); });
    // link rates for the pick (the startup probe; FLASH_TEST_LINK_GBPS emulation: its rate)
    double h2d = 1e30, peer = 1e30;
    for (int r = 0; r < e->ng; r++) {
        h2d = std::min(h2d, pp_probe_gbs(e->devs[r], -1));
        if (r) peer = std::min(peer, pp_probe_gbs(e->devs[r], e->devs[r - 1]));
    }
    const double emu = env_double("FLASH_TEST_LINK_GBPS", 0.0) * 1e9;
    if (emu > 0 && env_int("FLASH_TEST_LINK_HOST", 0)) h2d = std::min(h2d, emu);
    double xlink = e->comm.p2p ? peer : h2d / 2;  // host-staged exchanges: D2H then H2D
    if (emu > 0) xlink = std::min(xlink, emu);
    pp_set_h2d_probe(h2d / 1e9);
    flash_pp::TpModel tm;
    tm.h2d = h2d;
    tm.xlink = xlink;
    tm.host = 0;
    for (Worker* w : e->W) tm.host = std::max(tm.host, (double)w->cold_bytes());
    tm.B = pf_batch_all(e->W) - PFM;
    tm.u = env_double("FLASH_PP_TP_U", e->ng == 2 ? 0.157 : 0.145);  // ms per row and pass (fit: 90K, real link)
    tm.xb = e->ng == 2 ? 555e3 : 555e3 * 2.0 / 3.0;
    const double cx = env_double("FLASH_PP_COST_X", 0.68);  // planner -> measured (mode B 3 cards 90K: 9.3 s vs 13.8 s model)
    auto tp_ms = [&](long long p) { return flash_pp::tp_prefill_ms(tm, p); };
    auto pp_ms = [&](long long p) { double w = 0; pp_microbatch(h->S, bounds, p, &w); return cx * w + 30.0; };  // + the state hand-over
    if (env_set("FLASH_PP_MIN_TOKENS")) h->thr = env_ll("FLASH_PP_MIN_TOKENS", -1);
    else h->thr = flash_pp::pp_threshold(tp_ms, pp_ms, std::max(8192, e->ctx), env_double("FLASH_PP_MARGIN", 0.10));
    fprintf(stderr, "[qflash] PP hybrid: %d prefill stages (layers", e->ng);
    for (int s2 = 0; s2 < e->ng; s2++) fprintf(stderr, " %d-%d", bounds[s2], bounds[s2 + 1] - 1);
    fprintf(stderr, "), shared expert views; links: host -> card %.1f GB/s, card -> card %.1f GB/s, TP exchanges %.1f GB/s%s\n", h2d / 1e9,
            peer / 1e9, xlink / 1e9, emu > 0 ? " (emulated)" : "");
    for (long long p : {8192LL, 32768LL, 90000LL})
        fprintf(stderr, "[qflash] PP hybrid model: %lldK tokens TP %.1f s (staging floor %.1f s, exchange floor %.1f s), pipelined %.1f s\n",
                p / 1024, tp_ms(p) / 1e3, flash_pp::tp_staging_floor_ms(tm, p) / 1e3, flash_pp::tp_exchange_floor_ms(tm, p) / 1e3, pp_ms(p) / 1e3);
    if (h->thr >= 0)
        fprintf(stderr, "[qflash] PP hybrid: prompts with >= %lld uncached tokens prefill in the pipeline (FLASH_PP_MIN_TOKENS overrides)\n", h->thr);
    else
        fprintf(stderr, "[qflash] PP hybrid: the model never picks the pipeline on this machine (FLASH_PP_MIN_TOKENS=n forces it)\n");
    for (size_t s2 = 0; s2 < h->S.size(); s2++)
        fprintf(stderr, "[qflash] PP stage %zu GPU%d: %.2f GB, %.2f GiB free\n", s2, e->devs[s2], h->S[s2]->weight_gb(), h->S[s2]->free_bytes() / 1073741824.0);
    e->pph = h;
    return true;
}

static void take_ck(FE* e, const FE::Pf& pf, int pos);
// 7: the prompt end ([qfn-ttft-pe]), 1: system end, 8: a message start ([ckpt-tail]), 2: prompt end - 1, 3: periodic,
// 5: divergence point
static int ck_kind(const FE* e, const FE::Pf& pf, int pos) {
    if (pos == pf.n) return 7;
    if (pos == pf.hint) return 1;
    if (std::find(pf.marks.begin(), pf.marks.end(), pos) != pf.marks.end()) return 8;
    return pos == pf.n - 1 ? 2 : e->ckpt_every > 0 && pos % e->ckpt_every == 0 ? 3 : 5;  // (#41: FLASH_CKPT=0)
}
// [q35-d3-ckpt] the checkpoints of a D3 prefill of [t0, t1): `inner` = the planned positions inside (qe_start_begin: every
// ckpt_every, the system end, the divergence point, the last message starts). The system end, the divergence point and
// the message starts cut the batches there (cp_cuts; one that would leave <= PFM rows on a side is not a cut); the
// periodic ones move back to the batch end at or before them (as mode B's snap, ppb_submit), and only the last ckpt_keep
// of them (add_ck keeps no more: the older periodic states go first). The state at a checkpoint batch end is copied by
// the C worker that ran the batch (cp_snap) into a host blob in the TP ranks' layout (cp_ck_out), so a later prompt
// restores it as any TP checkpoint, whichever path then prefills its rest. FLASH_CP_CK_CHECK=1 (test): the last batch
// too, compared byte for byte with the TP slot's state after the hand-over (cp_ck_finish)
static void cp_ck_plan(FE* e, FE::Pf& pf, const std::vector<int>& inner, int t0, int t1) {
    PpHy& h = *e->pph;
    h.ck = CpCk{};
    h.ck_check.reset();
    pf.ckst.clear();
    pf.ckpos.clear();
    pf.ckk.clear();
    static const bool chk = env_int("FLASH_CP_CK_CHECK", 0) != 0;
    Conv* conv = e->sl[pf.slot].conv;
    if (!h.S[0]->cp_snap_on() || !h.S[1]->cp_snap_on() || !e->budget || !conv || (inner.empty() && !chk)) return;
    // (review M1 / M3) priority of a kind: the system end, then a message start, then the divergence point, periodic last
    auto pr = [](int k) { return k == 1 ? 0 : k == 8 ? 1 : k == 5 ? 2 : 3; };
    std::vector<int> stops;
    {  // the cuts by priority: a stop keeps > PFM rows to the range ends and to every stop taken before it
        std::vector<std::pair<int, int>> cand;  // (priority, position)
        for (int c : inner) if (ck_kind(e, pf, c) != 3) cand.push_back({pr(ck_kind(e, pf, c)), c});
        std::sort(cand.begin(), cand.end());
        for (auto& [q, c] : cand) {
            bool ok = c - t0 > PFM && t1 - c > PFM;
            for (int a : stops) ok = ok && std::abs(c - a) > PFM;
            if (ok) stops.push_back(c);
        }
        std::sort(stops.begin(), stops.end());
    }
    bool cuts_ok = true;
    std::vector<int> cuts = cp_cuts(h.S[0], h.S[1], t0, t1, h.mtp, (long long)pf.n + 8, stops, &cuts_ok);
    if (!cuts_ok) {  // (review N6) a range the batch rules cannot cut: no stops (the cuts as without checkpoints), moved states only
        stops.clear();
        cuts = cp_cuts(h.S[0], h.S[1], t0, t1, h.mtp, (long long)pf.n + 8, stops);
    }
    struct Want { int pos, kind; bool moved; };
    std::vector<Want> want;
    int moved_ex = 0;  // system ends / message starts / divergence points not cut exactly (review L3: logged)
    for (int c : inner) {
        const int k = ck_kind(e, pf, c);
        if (std::find(cuts.begin(), cuts.end(), c) != cuts.end()) { want.push_back({c, k, false}); continue; }
        moved_ex += k != 3;
        int best = -1;
        for (int x : cuts) if (x <= c && x > t0 && x < t1) best = x;
        // moved: a system end is no longer one (5, not pinned); a message start stays in its own quota (8)
        if (best >= e->ckpt_min) want.push_back({best, k == 1 ? 5 : k, true});
    }
    // one state per position: an exact one before a moved one, then by priority; at most ckpt_keep periodic ones (the last)
    std::sort(want.begin(), want.end(), [&](const Want& a, const Want& b) {
        return a.pos != b.pos ? a.pos < b.pos : a.moved != b.moved ? !a.moved : pr(a.kind) < pr(b.kind);
    });
    {
        std::vector<Want> w2;
        for (auto& x : want)
            if (w2.empty() || w2.back().pos != x.pos) w2.push_back(x);
        int np3 = 0;
        for (auto& x : w2) np3 += x.kind == 3;
        want.clear();
        for (auto& x : w2) {
            if (x.kind == 3 && np3-- > e->ckpt_keep) continue;
            want.push_back(x);
        }
    }
    if (moved_ex) {
        static int said = 0;
        if (said++ < 16)
            fprintf(stderr, "[qflash] CP: slot %d: %d system-end / message-start / divergence checkpoints moved to a batch end "
                    "(within %d rows of another or of the range end)\n", pf.slot, moved_ex, PFM);
    }
    std::vector<size_t> sizes(e->ng);
    e->job = [&](int r) {
        std::vector<Worker::Piece> ps;
        e->W[r]->state_sizes_of(pf.slot, false, ps);
        sizes[r] = FE::bytes_of(ps);
    };
    e->run("cp_ck_sizes");
    const int nb = (int)cuts.size() - 1;
    std::vector<int> idx(nb, -1);
    for (auto& x : want) {
        const int j = (int)(std::find(cuts.begin(), cuts.end(), x.pos) - cuts.begin()) - 1;  // the batch that ends there
        if (j < 0 || j >= nb - 1) continue;
        if (auto st = e->new_blob<State>(sizes, conv)) {
            idx[j] = (int)pf.ckst.size();
            pf.ckst.push_back(st);
            pf.ckpos.push_back(x.pos);
            pf.ckk.push_back(x.kind);
        }
    }
    // (review N5) the test blob goes last in `blobs` below, at index pf.ckst.size()
    if (chk)
        if (auto st = e->new_blob<State>(sizes, nullptr)) { idx[nb - 1] = (int)pf.ckst.size(); h.ck_check = st; }
    h.ck.cuts = cuts;
    h.ck.snap.assign(nb, 0);
    for (int j = 0; j < nb; j++) h.ck.snap[j] = idx[j] >= 0;
    std::vector<std::shared_ptr<State>> blobs = pf.ckst;
    if (h.ck_check) blobs.push_back(h.ck_check);
    std::vector<Worker*> W = e->W;
    h.ck.out = [blobs, idx, W](int j, Worker* w) {
        State& st = *blobs[idx[j]];
        for (size_t r = 0; r < W.size(); r++) {
            const size_t o = w->cp_ck_out(W[r], st.p[r], st.n[r]);
            CHECK(o == st.n[r], "flash: D3 checkpoint of rank %zu: %zu of %zu bytes (layout)", r, o, st.n[r]);
        }
    };
}
// after the hand-over (the slot's hist covers [0, t1)): the D3 checkpoints into the conversation (as ppb_finish)
static void cp_ck_finish(FE* e, FE::Pf& pf) {
    PpHy& h = *e->pph;
    {  // ([ckpt-tail] review L1 / this branch's review L4: the oldest message starts go for the new ones, once these exist)
        int m = 0;
        for (int k : pf.ckk) m += k == 8;
        if (m && e->sl[pf.slot].conv) kve::drop_oldest_kind(*e->sl[pf.slot].conv, 8, e->ckpt_tail - m);
    }
    for (size_t k = 0; k < pf.ckpos.size(); k++) {
        auto& st = pf.ckst[k];
        st->pos = pf.ckpos[k];
        st->pend = false;
        st->prev_m = 0;
        st->kind = pf.ckk[k];
        if (arch_check_on()) { st->sum = arch_sum(*st); st->sealed = true; e->arch_verify(*st, "async checkpoint", -1); }
        e->add_ck(e->sl[pf.slot].conv, st);
        if (st->kind == 1) e->pin_prefix(pf.slot, st->pos, st);
    }
    if (h.ck_check) {
        auto tp = e->save_state(pf.slot, false, 2, FE::ROOM_NONE);
        size_t diff = 0, tot = 0;
        if (tp)
            for (int r = 0; r < e->ng; r++) {
                CHECK(tp->n[r] == h.ck_check->n[r], "flash: FLASH_CP_CK_CHECK sizes");
                for (size_t b = 0; b < tp->n[r]; b++) diff += tp->p[r][b] != h.ck_check->p[r][b];
                tot += tp->n[r];
            }
        fprintf(stderr, "[qflash] D3 checkpoint check at %d: %s (%zu of %zu bytes differ)\n", h.t1, !tp ? "no room" : diff ? "MISMATCH" : "equal", diff, tot);
        h.ck_check.reset();
    }
    if (e->log && !pf.ckpos.empty()) {
        fprintf(stderr, "[qflash] CP: slot %d checkpoints at", pf.slot);
        for (size_t k = 0; k < pf.ckpos.size(); k++) fprintf(stderr, " %d (kind %d)", pf.ckpos[k], pf.ckk[k]);
        fprintf(stderr, "\n");
    }
    pf.ckst.clear();
    pf.ckpos.clear();
    pf.ckk.clear();
    h.ck = CpCk{};
}
// the driver: the prompt's rows [t0, t1) through the stages; each stage's KV rows leave for the TP slot batch by batch
// [q35-pf2c2-xo] the pipeline / D3 threshold for a prompt on `slot`: D3's lower one while another slot decodes (active, not
// paused, no prompt in flight). One host thread decides for all ranks
static long long pp_thr(FE* e, int slot) {
    const PpHy& h = *e->pph;
    if (!h.cp || h.thr < 0 || h.thr_busy < 0 || h.thr_busy == h.thr) return h.thr;  // (pf2c2 review L1: a higher one counts too)
    for (int s = 0; s < (int)e->sl.size(); s++) {
        const Slot& q = e->sl[s];
        if (s == slot || !q.active || q.paused) continue;
        bool pf = false;
        for (const FE::Pf& x : e->pfs) pf |= x.slot == s;
        if (!pf) return h.thr_busy;
    }
    return h.thr;
}

static void pp_start(FE* e, FE::Pf& pf) {
    PpHy& h = *e->pph;
    Worker::pp_hold_begin();  // (no expert-group chunk moves while the stages run: they read the TP ranks' groups)
    const int n = pf.n, i = pf.i;
    int t1 = n - 1;
    h.mtp = e->k > 0;
    // [q35-d3-ckpt] D3: a system end / message start / divergence point within PFM rows of the prompt end cannot be a
    // batch cut (a batch keeps > PFM rows); the context-parallel range ends there instead and the TP path, which runs
    // the rest, saves it exactly as on TP (an agent's long system prompt + a short question: the system end)
    // (review L1 / L2: only where the D3 checkpoints are saved, and never leaving D3 fewer than FLASH_CP_MIN_TOKENS rows)
    if (h.cp && h.S[0]->cp_snap_on() && e->budget && e->sl[pf.slot].conv)
        for (int c : pf.cks)
            if (c > i + 2 * PFM && c - i >= h.thr_now && c < t1 && t1 - c <= PFM && ck_kind(e, pf, c) != 3) { t1 = c; break; }
    // checkpoints inside the pipelined range are not taken (the TP slot has no state there); the prompt end - 1 is
    // ([q35-d3-ckpt] D3: the C workers save them, see cp_ck_plan)
    std::vector<int> inner;
    while (!pf.cks.empty() && pf.cks.front() < t1) {
        if (pf.cks.front() > i) inner.push_back(pf.cks.front());
        pf.cks.erase(pf.cks.begin());
    }
    if (h.cp) {  // [q4cp-tp] the reused prefix [0, i) from the TP slot into both C workers, then the driver
        const int base = e->sl[pf.slot].base;
        for (Worker* w : h.S) { w->use_slot(0, 0); w->reset(); w->kv_claim(n); }
        e->job = [&](int r) { e->W[r]->kv_claim(n); };  // the TP slot's rows [0, n) out of the expert cache
        e->run("cp_start");
        for (Worker* t : e->W) t->sync();  // (review M3: the slot's workspace copies landed before the gather reads them)
        if (i > 0) for (Worker* w : h.S) w->cp_gather(e->W, i, base);
        h.toks = pf.ids;
        cp_ck_plan(e, pf, inner, i, t1);
        h.slot = pf.slot;
        h.t0 = i;
        h.t1 = t1;
        h.mb = 0;
        h.t_start = FE::now_ms();
        h.st = 1;
        e->pp_idle_polls = 0;
        if (h.drv.joinable()) h.drv.join();
        h.drv = std::thread([e, &h] {
            const CpOut co = cp_prefill(h.S[0], h.S[1], h.toks.data(), (int)h.toks.size(), h.t0, h.t1, h.mtp, false,
                                        [e, &h](int t0, int m, bf16* o) { ngram_rows(e->ht, h.toks, t0, m, o); }, (long long)h.toks.size() + 8,
                                        h.ck.cuts.empty() ? nullptr : &h.ck);
            h.res.batches = co.batches;
            h.res.part = co.part_batches;
            {
                std::lock_guard<std::mutex> lk(h.mu);
                h.st = 2;
            }
            h.cv.notify_all();
        });
        if (e->log) fprintf(stderr, "[qflash] CP: slot %d prompt rows [%d, %d) context-parallel (%d reused), %zu batches, %zu checkpoints\n",
                            pf.slot, i, t1, i, h.ck.cuts.empty() ? (size_t)0 : h.ck.cuts.size() - 1, pf.ckpos.size());
        return;
    }
    h.pp->all([&](int, Worker* w) { w->use_slot(0, 0); w->reset(); w->kv_claim(n); });
    pp_xfer_prepare(h.S, e->W, n);  // the TP slot's rows [0, n) out of the expert cache, states in the workspaces
    h.xf = new PpXfer(h.S, e->W);
    if (i > 0) {  // the reused prefix [0, i) of the TP slot (KV + state at i) onto the stages first
        h.xf->kv(0, i, h.mtp, 1);
        h.xf->state(h.mtp, 1);
        h.xf->wait();
    }
    h.toks = pf.ids;
    h.slot = pf.slot;
    h.t0 = i;
    h.t1 = t1;
    h.mb = pp_microbatch(h.S, h.bounds, t1 - i);
    h.t_start = FE::now_ms();
    h.st = 1;
    e->pp_idle_polls = 0;
    if (h.drv.joinable()) h.drv.join();
    h.drv = std::thread([e, &h] {
        std::vector<PpEngine::PfJob> jobs(1);
        PpEngine::PfJob& jb = jobs[0];
        jb.slot = 0;
        jb.base = 0;
        jb.prompt = h.toks.data();
        jb.np = h.t1;
        jb.nknown = (int)h.toks.size();
        jb.start = h.t0;
        jb.mtp = h.mtp;
        jb.xf = h.xf;
        jb.ngram = [e, &h](int t0, int m, bf16* o) { ngram_rows(e->ht, h.toks, t0, m, o); };
        h.res = h.pp->prefill_many(jobs, h.mb)[0];
        {
            std::lock_guard<std::mutex> lk(h.mu);
            h.st = 2;
        }
        h.cv.notify_all();
    });
    if (e->log)
        fprintf(stderr, "[qflash] PP: slot %d prompt rows [%d, %d) in the pipeline (%d reused), micro-batch %d\n", pf.slot, i, t1, i, h.mb);
}
// after the driver (the TP ranks bound to the slot): the recurrent state at t1 to the TP slot; the TP path then runs
// the prompt's last row
static void pp_finish(FE* e, FE::Pf& pf) {
    PpHy& h = *e->pph;
    e->pp_quiesce();
    for (Worker* w : h.S) w->sync();
    for (Worker* t : e->W) t->sync();
    size_t mv = 0;
    if (h.cp) {  // [q4cp-tp] the slot's rows [t0, t1) + the state at t1 into the TP ranks (S[0] ran the last batch)
        const int base = e->sl[pf.slot].base;
        for (int r = 0; r < e->ng; r++) e->W[r]->cp_handover(h.S[0], h.t1, base, h.t0);
        for (int r = 0; r < e->ng; r++) h.S[r]->cp_release(e->W[r]);
        for (int r = 0; r < e->ng; r++) e->W[r]->dfl_ext_end(h.t0, h.t1, true);  // [q35-dfl-ctx] the drafter's context
    } else {
    h.xf->state(h.mtp, 0);
    h.xf->wait();
    mv = h.xf->moved();
    delete h.xf;
    h.xf = nullptr;
    for (int r = 0; r < e->ng; r++) e->W[r]->dfl_ext_end(h.t0, h.t1, false);  // [q35-dfl-rev L6] (no rows: holes, the slot bound)
    }
    for (int r = 0; r < e->ng; r++) e->W[r]->set_slot_prev_m(pf.slot, 0);
    auto& hist = e->sl[pf.slot].hist;
    for (int j = h.t0; j < h.t1; j++) hist.push_back(pf.ids[j]);
    pf.i = h.t1;
    if (h.cp) cp_ck_finish(e, pf);  // [q35-d3-ckpt] the C workers' checkpoints into the conversation
    const double ms = FE::now_ms() - h.t_start;
    h.n_pp++;
    h.tok_pp += h.t1 - h.t0;
    h.ms_pp += ms;
    if (h.cp)  // (pf2c review L7: D3 has no micro-batch size / pipeline fill: its batch count and the threshold it was judged by)
        fprintf(stderr, "[qflash] PP: slot %d %d prompt tokens context-parallel (D3): %.0f ms (%.0f tok/s; %d batches, threshold %lld)%s\n",
                pf.slot, h.t1 - h.t0, ms, (h.t1 - h.t0) / std::max(ms, 1.0) * 1e3, h.res.batches, h.thr_now,  // (pf2c2 review L5: no hand-over size, it is counted on the mode-A path only)
                cp_smres() > 0 && h.res.part >= 0 ? (" (" + std::to_string(h.res.part) + " C batch-halves with SMs kept for decode)").c_str() : "");
    else
    fprintf(stderr, "[qflash] PP: slot %d %d prompt tokens in the pipeline: %.0f ms (%.0f tok/s; %d batches of <= %d rows, fill %.0f ms), "
            "%.0f MB handed over%s\n", pf.slot, h.t1 - h.t0, ms, (h.t1 - h.t0) / std::max(ms, 1.0) * 1e3, h.res.batches, h.mb, h.res.fill_ms, mv / 1e6,
            h.cp && cp_smres() > 0 && h.res.part >= 0 ? (" (" + std::to_string(h.res.part) + " C batch-halves with SMs kept for decode)").c_str() : "");
    h.res.part = -1;  // [q4cp-smres] (review L7: printed only for the D3 run that set it)
    h.st = 0;
    Worker::pp_hold_end();
    h.slot = -1;
    e->np_cap = 0;  // [q4pp-lend] the bands back to the pool
    e->refresh_np();
    if (!pf.cks.empty() && pf.cks.front() == pf.i) {
        take_ck(e, pf, pf.i);
        pf.cks.erase(pf.cks.begin());
    }
}
// (pf2c2 review M1 / L3 / L4) whether the pipeline / D3 would take pf now, by the checks without side effects (all but the
// band take); *thr: the threshold it was judged by. pp_step and qe_prefill_multi_caps decide with it
static bool pp_may_take(FE* e, const FE::Pf& pf, long long* thr_out) {
    const PpHy& h = *e->pph;
    if (h.st != 0 || h.thr < 0) return false;
    const int n = pf.n, i = pf.i;
    const long long thr = pp_thr(e, pf.slot);
    if (n - 1 - i < thr || n - 1 - i < PFM) return false;
    if (h.cp && n > h.cp_ctx) return false;  // [q35-ctx-1m] beyond the C workers' context: TP
    const Slot& q = e->sl[pf.slot];
    if (!pf.dev.empty() || pf.img_n || q.con || (q.conv && q.conv->steer >= 0) || e->W[0]->rope_shift(pf.slot)) return false;
    if (e->W[0]->slot_prev_m(pf.slot) != 0) return false;  // pending rows of a step: the TP path commits them first
    // the system-end checkpoint (pinned prefixes) a short way ahead: TP gets there first; (L4) without the D3 checkpoints
    // (FLASH_CP_CKPT=0 / no room for the state copy) D3 cannot save it at all: TP up to it wherever it lies
    const bool ck_lost = h.cp && !h.S[0]->cp_snap_on();
    for (int c : pf.cks)
        if (c == pf.hint && c > i && c < n - 1 && (c - i < thr || ck_lost)) return false;
    *thr_out = thr;
    return true;
}
// qe_prefill_more_slot's pipeline part: 0 (the pipeline has the prompt, not done), or -1 (the TP path runs this call)
static int pp_step(FE* e, FE::Pf& pf) {
    PpHy& h = *e->pph;
    if (h.st != 0 && h.slot == pf.slot) {
        if (h.st == 1) {
            std::unique_lock<std::mutex> lk(h.mu);
            // nothing decoded since the last poll: wait a little instead of spinning the scheduler
            if (e->pp_idle_polls++ > 0) h.cv.wait_for(lk, std::chrono::milliseconds(20), [&] { return h.st != 1; });
            if (h.st == 1) return 0;
        }
        pp_finish(e, pf);
        return -1;
    }
    long long thr = -1;
    if (!pp_may_take(e, pf, &thr)) return -1;  // (pf2c2 review M1: every -1 check before the band take below)
    const int n = pf.n;
    const Slot& q = e->sl[pf.slot];
    {  // [q4pp-lend] the stages' bands: every TP rank's rows in use (all regions, this prompt's included) below them, else TP
        for (int r = 0; r < e->ng; r++)
            if (!(h.cp ? h.S[r]->cp_take(e->W[r], n, (long long)q.base * e->period + n)
                       : h.S[r]->stage_take(e->W[r], (long long)q.base * e->period + n))) {
                if (h.cp) for (int r2 = 0; r2 < r; r2++) h.S[r2]->cp_release(e->W[r2]);
                static int said = 0;
                if (said++ < 8) fprintf(stderr, "[qflash] PP: slot %d prefills TP-wise: the KV pool's rows in use reach into GPU%d's stage band\n", pf.slot, e->devs[r]);
                return -1;
            }
        long long line = 1LL << 60;
        for (int r = 0; r < e->ng; r++) line = std::min(line, e->W[r]->lend_line_pos());
        if (line < (1LL << 60)) {
            e->np_cap = (int)(line / e->period);
            e->refresh_np();
        }
    }
    h.thr_now = thr;
    flash::g_cp_pace.store(h.cp && cp_pace_for(e, pf.slot), std::memory_order_relaxed);
    if (h.cp && cp_host_excl_on())  // [win-d3-excl] a TP step launched ahead finishes before the C workers start
        for (int r = 0; r < e->ng; r++) { CUDA_CHECK(cudaSetDevice(e->devs[r])); CUDA_CHECK(cudaDeviceSynchronize()); }
    pp_start(e, pf);
    return 0;
}

// ---------------------------------------------------------------- FLASH_PAR=pp (mode B): prompts in the stage queues
// A prompt's rows [i, n) go into the stage queues as micro-batches (PpEngine::srv_submit) at its first prefill call; the
// call returns at once and the scheduler keeps stepping the decoding slots: their batched steps queue behind at most the
// micro-batch each stage is running. Checkpoint positions are micro-batch ends; each stage copies its part of the
// committed state there into the checkpoint's host blob right after it ran that micro-batch, so the pipeline never
// drains for a checkpoint. Micro-batch rows: the planner's for the prompt (FLASH_PPB_MB overrides), at most
// FLASH_PPB_MB_BUSY (default 2048) while other slots decode (a decode step waits for at most that per stage).
static void ppb_submit(FE* e, FE::Pf& pf) {
    PpEngine& pp = *e->ppb;
    auto j = std::make_shared<PpEngine::SrvJob>();
    j->slot = pf.slot;
    j->base = e->sl[pf.slot].base;
    j->ids = pf.ids;
    j->dev = pf.dev;
    j->r3 = pf.r3;
    j->i0 = pf.i;
    j->n = pf.n;
    j->mtp = e->k > 0;
    if (e->sl[pf.slot].con) j->mask0 = e->mh(pf.slot);  // structured output: the first token under mask row 0
    bool busy = false;
    for (int i = 0; i < (int)e->sl.size(); i++)
        if (i != pf.slot && e->sl[i].active && e->sl[i].pending >= 0 && !e->sl[i].paused) busy = true;
    // the cost model is TP's per-layer time x cards (exchanges included as a margin); a stage running its layers alone
    // measured ~0.65x of it (2 cards, 32K: 9 batches of <= 4096 rows in 6.2 s vs the model's 8.7 s; FLASH_PPB_U_X)
    static const double ux = env_double("FLASH_PPB_U_X", 0.65);
    // and at least 4096 rows (the cap allowing): the model misses a per-batch cost that grows with the context (10K after
    // 32K cached, 3 cards: 4 x 4096 rows 1.67 s vs 7 x 2048 2.56 s; a 32K prompt 3.77 vs 3.66 s; FLASH_PPB_MB_MIN)
    static const int mbmin = env_int("FLASH_PPB_MB_MIN", 4096);
    int b = env_set("FLASH_PPB_MB") ? env_int("FLASH_PPB_MB", 4096) : pp_microbatch(e->W, e->ppb_bounds, pf.n - pf.i, nullptr, pf.i, ux, mbmin);
    if (busy) b = std::min(b, env_int("FLASH_PPB_MB_BUSY", 2048));
    const int cap = pp.srv_cap(j->base, pf.n);
    b = std::max(PFM, std::min(b, cap - PFM) / PFM * PFM);
    // cuts: the checkpoints, then between two of them as few batches as b allows, of equal rows (multiples of PFM; a
    // checkpoint inside the prompt no longer leaves a short batch behind it: on 2 cards every batch restages the
    // host-backed experts, so a batch costs about the same whatever its rows)
    std::vector<int> stops;
    while (!pf.cks.empty() && pf.cks.front() <= pf.i) pf.cks.erase(pf.cks.begin());
    // stages that restage host-backed experts every batch (2 cards: ~0.55 s per batch whatever its rows; > 10 GB cold): only the
    // system end (pinned prefixes) cuts the prompt; the other checkpoints (every FLASH_CKPT, the divergence point, the
    // prompt end - 1) move back to the nearest batch end (FLASH_PPB_CK_SNAP=0: every checkpoint cuts, as before)
    static const int snap_env = env_int("FLASH_PPB_CK_SNAP", -1);
    bool snap = snap_env > 0;
    if (snap_env < 0)
        for (Worker* w : e->W) snap |= w->cold_bytes() > 10e9;  // (2 cards: 14-16 GB cold per card; 3 cards 3-6 GB keep
                                                               // exact checkpoints: a retry resumes at n - 1)
    // [ckpt-tail] review M3: a message start (planned on such cards only with FLASH_CKPT_TAIL_SNAP=1, see qe_start_begin) cuts like
    // the system end: snapped back to a batch end it would miss the turn it is for and count as another kind
    for (int c : pf.cks)
        if (c < pf.n && (!snap || c == pf.hint || std::find(pf.marks.begin(), pf.marks.end(), c) != pf.marks.end())) stops.push_back(c);
    stops.push_back(pf.n);
    int at = pf.i;
    for (int st : stops) {
        const int r = st - at;
        if (r <= 0) continue;
        int nb = r <= b + PFM && r <= cap ? 1 : (r + b - 1) / b;
        const int m = std::min((r + nb - 1) / nb, cap);
        while (at < st) {
            const int x = std::min(m, st - at);
            at += x;
            j->cuts.push_back(at);
        }
    }
    if (snap) {  // the checkpoints at batch ends (the largest end at or before each, before the prompt end)
        std::vector<int> c2;
        for (int c : pf.cks) {
            if (c >= pf.n) continue;
            int best = -1;
            for (int x : j->cuts) if (x <= c && x < pf.n) best = x;
            if (best > pf.i && best >= e->ckpt_min) c2.push_back(best);
        }
        std::sort(c2.begin(), c2.end());
        c2.erase(std::unique(c2.begin(), c2.end()), c2.end());
        pf.cks = c2;
    }
    // checkpoint states: host blobs now (the stages fill their parts as they pass); a full archive: no checkpoint there
    std::vector<size_t> sizes(e->ng);
    {
        std::mutex mm;
        e->each([&](Worker* w) {
            std::vector<Worker::Piece> ps;
            w->state_sizes_of(pf.slot, false, ps);  // ([scale-s16] review M1)
            const size_t b2 = FE::bytes_of(ps);
            std::lock_guard<std::mutex> l(mm);
            for (int r = 0; r < e->ng; r++) if (e->W[r] == w) sizes[r] = b2;
        }, "ppb_sizes");
    }
    pf.ckst.clear();
    pf.ckpos.clear();
    if (e->budget && e->sl[pf.slot].conv) {  // ([ckpt-tail] review L1: the oldest message starts go before the new ones are allocated)
        int m = 0;
        for (int c : pf.cks) m += c < pf.n && ck_kind(e, pf, c) == 8;
        if (m) kve::drop_oldest_kind(*e->sl[pf.slot].conv, 8, e->ckpt_tail - m);  // (review2 Low 1: room for all m new ones)
    }
    if (e->budget)
        for (int c : pf.cks)
            if (c < pf.n)
                if (auto st = e->new_blob<State>(sizes, e->sl[pf.slot].conv)) {
                    pf.ckst.push_back(st);
                    pf.ckpos.push_back(c);
                }
    j->ck = pf.ckpos;
    std::vector<std::shared_ptr<State>> cks = pf.ckst;
    const int slot = pf.slot;
    std::vector<Worker*> W = e->W;
    j->ck_fn = [cks, slot, W](int k, int s, Worker* w) {
        std::vector<Worker::Piece> ps;
        w->state_pieces_of(slot, false, ps);
        State& st = *cks[k];
        size_t off = 0;
        const cudaStream_t str = w->stream();
        for (auto& q : ps) {
            CUDA_CHECK(cudaMemcpyAsync(st.p[s] + off, q.p, q.n, cudaMemcpyDefault, str));
            off += q.n;
        }
        CHECK(off == st.n[s], "flash pipeline checkpoint: %zu vs %zu bytes", off, st.n[s]);
        CUDA_CHECK(cudaStreamSynchronize(str));
    };
    const HostTables* ht = &e->ht;
    std::shared_ptr<std::vector<int>> ids = std::make_shared<std::vector<int>>(pf.ids);
    j->ngram = [ht, ids](int t0, int m, bf16* o) { ngram_rows(*ht, *ids, t0, m, o); };
    pf.job = j;
    pp.srv_submit(j.get());
    if (e->log)
        fprintf(stderr, "[qflash] PP: slot %d prompt rows [%d, %d) in the stage queues: %zu micro-batches of <= %d rows%s, %zu checkpoints\n",
                pf.slot, pf.i, pf.n, j->cuts.size(), b, busy ? " (others decode)" : "", pf.ckpos.size());
}
// the prompt's job is done: its tokens, first token, MTP draft (chain row saved per slot), checkpoints
static void ppb_finish(FE* e, FE::Pf& pf) {
    PpEngine::SrvJob& j = *pf.job;
    auto& hist = e->sl[pf.slot].hist;
    for (int t = pf.i; t < pf.n; t++) hist.push_back(pf.ids[t]);
    e->ppb_jobs++;
    e->ppb_tok += pf.n - pf.i;
    e->ppb_ms += j.t_done - j.t_submit;
    if (e->log)
        fprintf(stderr, "[qflash] PP: slot %d %d prompt tokens through the pipeline in %.0f ms\n", pf.slot, pf.n - pf.i, j.t_done - j.t_submit);
    pf.i = pf.n;
    pf.pp_nf = j.nf.load();
    pf.nxt = j.next;
    if (e->k > 0) pf.drafts = {j.draft};
    pf.multi_end = e->k > 0;  // (the MTP chain row was saved per slot: qe_start_finish_slot loads it)
    for (size_t k = 0; k < pf.ckpos.size(); k++) {
        const int pos = pf.ckpos[k];
        auto& st = pf.ckst[k];
        st->pos = pos;
        st->pend = false;
        st->prev_m = 0;
        st->kind = ck_kind(e, pf, pos);
        if (arch_check_on()) { st->sum = arch_sum(*st); st->sealed = true; e->arch_verify(*st, "async checkpoint", -1); }
        e->add_ck(e->sl[pf.slot].conv, st);
        if (st->kind == 1) e->pin_prefix(pf.slot, pos, st);
    }
    pf.cks.clear();
    pf.ckst.clear();
    pf.ckpos.clear();
    pf.job.reset();
}
// qe_prefill_more_slot / qe_prefill_multi in mode B: every prompt in flight goes into the queues (in admission order);
// 1 when pf is done. Waits: block (the caller needs the prompt: qe_start_finish), else up to 20 ms when nothing decoded
// since the last poll (the scheduler would spin otherwise)
static int ppb_more(FE* e, FE::Pf& pf, bool block) {
    for (auto& x : e->pfs)
        if (!x.job && x.i < x.n) ppb_submit(e, x);
    if (!pf.job) return pf.i >= pf.n ? 1 : 0;
    double wait = block ? 1e12 : (e->pp_idle_polls++ > 0 ? 20.0 : 0.0);
    if (!e->ppb->srv_wait(pf.job.get(), wait)) return 0;
    ppb_finish(e, pf);
    return 1;
}

int qe_set_steering_ex(void* p, int vec, float scale, int mode, int lo, int hi);

static void decode_calibrate(FE* e, const char* model_dir, const std::string& extra);
// the confidence draft-count settings in the decode calibration key: empty at the defaults (cached picks stay valid),
// " conf 0" when off, else the non-default kmin / kmax / tau
static std::string conf_key(const Worker* w) {
    if (!w->conf_on()) return " conf 0";
    if (w->conf_kmin() == 3 && w->conf_kmax() == 5 && std::fabs(w->conf_tau() - 0.60f) < 1e-6f) return "";
    char b[64];
    snprintf(b, sizeof b, " conf %d-%d-%.3f", w->conf_kmin(), w->conf_kmax(), w->conf_tau());
    return b;
}  // (below: it drives the engine through the C API)
// Peer access as far as the driver says, every ordered pair (no data check): the modes that build no card-wide comm, and
// FLASH_KV=ram on 4 cards before anything is loaded. QE_P2P=0 means none, as in comm_enable_p2p.
static bool driver_peer_all(const std::vector<int>& d) {
    if (!env_int("QE_P2P", 1)) return false;
    bool all = true;
    for (size_t a = 0; a < d.size() && all; a++)
        for (size_t b = 0; b < d.size(); b++) {
            int ok = 0;
            if (a != b && (cudaDeviceCanAccessPeer(&ok, d[a], d[b]) != cudaSuccess || !ok)) all = false;
        }
    (void)cudaGetLastError();
    return all;
}
// FLASH_PAR=auto picked tp on 4 cards and the load ran out of device memory (#9: GBs free, no large block; the free VRAM
// cannot tell beforehand, and a half-loaded engine cannot be torn down in place, review pp M1): the same command again in
// pp, a fresh process with the GPU memory and the pins gone. A box that starts in pp keeps starting. Exec ends the other
// threads; fds of the GPU guard and the driver are close-on-exec. On failure it returns and the caller stops as before.
// [q4-d3off-kvgrow] the D3 decision before the TP ranks' KV pools exist (Worker::set_d3_gate): every rank reports whether
// its band fits its pool; when one does not (or a hold failed at start), each rank frees its card's hold and sizes its
// pool again with that memory, instead of the fit check after the load turning D3 off with the hold's VRAM idle
struct D3PreGate {
    std::mutex m;
    std::condition_variable cv;
    int n = 0, arrived = 0;
    bool off = false, done = false;
    std::vector<int> devs, unfit;
    std::vector<void*>* holds = nullptr;
};
static bool d3_pregate(void* c, int dev, bool fit) {
    D3PreGate* g = (D3PreGate*)c;
    std::unique_lock<std::mutex> lk(g->m);
    if (!fit) { g->off = true; g->unfit.push_back(dev); }
    if (++g->arrived >= g->n) { g->done = true; g->cv.notify_all(); }
    else g->cv.wait(lk, [g] { return g->done; });
    if (!g->off) return false;
    for (size_t r = 0; r < g->devs.size(); r++)
        if (g->devs[r] == dev && (*g->holds)[r]) {
            CUDA_CHECK(cudaSetDevice(dev));
            CUDA_CHECK(cudaFree((*g->holds)[r]));
            (*g->holds)[r] = nullptr;
        }
    return true;
}
static void restart_self(const char* par, const char* tag, const char* msg);
static void restart_in_pp() {
    restart_self("pp", "1", "FLASH_PAR=auto: tp could not start on these cards, restarting in pp (FLASH_PAR=tp keeps the stop)");
}
// the process again (same command line and environment, FLASH_PAR=<par>, FLASH_PAR_FALLBACK=<tag>); returns only when the
// exec failed (logged)
static void restart_self(const char* par, const char* tag, const char* msg) {
    static std::atomic_flag once = ATOMIC_FLAG_INIT;
    if (once.test_and_set()) for (;;) pause();  // (another load thread is on it)
    fprintf(stderr, "[qflash] %s\n", msg);
    fflush(stderr);
    std::string cmd;
    if (FILE* f = fopen("/proc/self/cmdline", "r")) {
        char b[4096];
        for (size_t n; (n = fread(b, 1, sizeof b, f)) > 0;) cmd.append(b, n);
        fclose(f);
    }
    std::vector<std::string> as = flash_pp::split_cmdline(cmd), es;
    for (char** v = environ; v && *v; v++) es.push_back(*v);
    es = flash_pp::restart_env(es, par, tag);
    std::vector<char*> av, ev;
    for (std::string& x : as) av.push_back(x.data());
    av.push_back(nullptr);
    for (std::string& x : es) ev.push_back(x.data());
    ev.push_back(nullptr);
    qe_log::drain();  // (the buffered lines before the new image replaces this one)
    if (av.size() > 1) execve("/proc/self/exe", av.data(), ev.data());
    const int err = errno;
    qe_log::resume();  // (still this image: the buffered streams again, re-review 3 N7)
    fprintf(stderr, "[qflash] the restart in %s failed: %s\n", par, strerror(err));
}
// [small-fix] a load-time out of memory in small mode (qe_create's load thread caught it): the half-loaded worker frees
// what it holds (VRAM, VMM chunks, streams, pinned host buffers: release_failed_load(true)), and the fit goes one step
// lower: the context by 1/8 (at least 8,192 tokens, down to 8,192), from the second retry fewer slots (one card: 1; two
// cards: half, [q4-two-small-r1fix]; not when FLASH_MAX_SEQS is set); KV in host RAM: the pool to the slots' contexts. At
// most 8 retries; with no lower step left: the clean exit 3 of a refused start. The caller loads new workers.
// [q4-two-small-r1fix] (review H1) two cards: every rank releases its worker (small_release, the one that loaded too) and
// one of them takes the step (small_step) while the others wait (qe_create's SmallTpGate), so both reload at one e->ctx
static size_t small_release(FE* e, int r) {
    (void)cudaGetLastError();
    const size_t freed = e->W[r] ? e->W[r]->release_failed_load(true) : 0;
    (void)qe_ws_release_dev(e->devs[r]);  // ((review L5) the card's workspace reservations too: the next load reserves anew)
    e->W[r] = nullptr;  // (the object stays: no destructor; nothing points at it, its card entries are gone)
    return freed;
}
static void small_step(FE* e, bool drop_on, size_t freed) {
    const long long c0 = e->ctx;
    const int s0 = std::clamp(max_seqs_env(), 1, kMaxSlots);
    const bool slots_fixed = env_set("FLASH_MAX_SEQS");
    // [q4-two-small-r2] the bytes the load was short when its expert budget stopped it (g_small_short): the context goes lower by
    // at least that much at once, and the slots stay (the step is sized from the measured shortfall); else one step of 1/8 and
    // from the second retry fewer slots, as before
    // ([q4-two-small-r2fix] review L3 / L7: flash_pp::small_retry_step, the shortfall + 256 MB of room for resident groups and the
    // staging ring, at the fit's own need per card: KV in host RAM its pool's keys follow the context)
    const long long short_b = g_small_short().exchange(0);
    g_small_abort().store(false);  // ((review L1) both ranks are at the gate: the next attempt starts clean)
    Worker::dt_meets_reset();      // ([q4-two-small-r3fix] review L3: and so do the disk tier's meetings, a timed-out one too)
    const bool kvr = kv_ram_mode() && e->small_pool > 0;
    const int lazy1 = flash::slot_lazy_flag().load() ? 1 : s0;
    auto need = [&](long long c) {
        return flash_pp::small_need(lazy1, c, kvr ? flash_pp::small_kv_pool(s0, c, e->small_pool) : 0, e->ng);
    };
    const flash_pp::SmallRetry st = flash_pp::small_retry_step(c0, s0, e->small_retry, (double)short_b, slots_fixed, e->ng, need);
    const long long c1 = st.ctx;
    const int s1 = st.slots;
    const char* who = e->ng == 2 ? "on two cards" : "";
    if (st.stop) {
        // ([disk-tier-r5bfix] review M2: set prefill batch sizes are not lowered by the retry: named. FLASH_DISK_PFB is not among them:
        // its big batch is backed after the expert budget, capped to what fits)
        const bool pfb_set = env_set("FLASH_PFB") || env_set("FLASH_PFB_BIG");
        fprintf(stderr, "[qflash] small-VRAM mode: out of device memory at load%s%s with context %lld and %d sequence slot%s, %s: the "
                "start is refused (lower --max-ctx or FLASH_MAX_SEQS%s, or free memory on the cards)\n", *who ? " " : "", who, c0, s0,
                s0 > 1 ? "s" : "", e->small_retry >= 8 ? "8 retries done" : "no lower step left",
                pfb_set ? ", or the set FLASH_PFB / FLASH_PFB_BIG (the prefill batch buffers)" : "");
        fflush(stderr);
        qe_load_oom_exit("out of device memory at load");
    }
    // [q4-two-small-r2fix] (review L5) the decisions made from the free memory at start, again from what the cards have now (both
    // ranks gave their worker back): the drafter (DFlash2 only while the smaller free memory keeps its line; FLASH_DFLASH set: as
    // set; never switched on here, the host plan charged it only when on) and a split by room (no --split, FLASH_SMALL_SPLIT on)
    {
        std::vector<double> frs;
        int cur = 0;
        if (cudaGetDevice(&cur) == cudaSuccess) {
            for (int d : e->devs) {
                size_t f = 0, t = 0;
                if (cudaSetDevice(d) != cudaSuccess || cudaMemGetInfo(&f, &t) != cudaSuccess) { frs.clear(); break; }
                frs.push_back((double)f);
            }
            (void)cudaSetDevice(cur);
        }
        (void)cudaGetLastError();
        if ((int)frs.size() == e->ng && (int)e->small_tots.size() == e->ng) {
            const double fmin = *std::min_element(frs.begin(), frs.end());
            const double tot = e->small_tots[flash_pp::smaller_card(e->small_tots)];
            if (g_small_dfl() && !env_set("FLASH_DFLASH") && !flash_pp::small_dfl(e->ng, tot, fmin)) {
                g_small_dfl() = false;
                fprintf(stderr, "[qflash] small-VRAM mode: %.1f GiB free on the smaller card now (below the %.1f GiB line): MTP drafts instead "
                        "of DFlash2 from this retry on\n", fmin / 1073741824.0, flash_pp::small_dfl_line(e->ng) / 1073741824.0);
            }
            if (e->small_auto_split) {
                const double fixed = flash_pp::small_need(s1, std::min<long long>(c1, 32768), 0, e->ng);
                std::vector<double> w = flash_pp::small_split(e->small_tots, frs, fixed);
                if (w.empty()) w = default_group_weights(e->ng);
                const std::vector<Plan> np = make_plan(e->ng, w);
                bool same = np.size() == e->plans.size();
                for (size_t r = 0; same && r < np.size(); r++) same = np[r].gcard == e->plans[r].gcard;
                if (!same) {
                    e->plans = np;
                    fprintf(stderr, "[qflash] small-VRAM mode: expert groups %.0f %% on GPU%d / %.0f %% on GPU%d from this retry on (room after "
                            "the %.1f GB part without experts: %.1f / %.1f GB)\n", w[0] / (w[0] + w[1]) * 100, e->devs[0],
                            w[1] / (w[0] + w[1]) * 100, e->devs[1], fixed / 1e9, std::max(0.0, frs[0] - fixed) / 1e9,
                            std::max(0.0, frs[1] - fixed) / 1e9);
                }
            }
        }
    }
    e->small_retry++;
    e->ctx = (int)c1;
    g_slots_pick() = s1;
    if (kv_ram_mode() && e->small_pool > 0) {  // (KV in host RAM: the pool's VRAM keys follow the slots' contexts)
        e->small_pool = std::min(e->small_pool, flash_pp::small_kv_pool(s1, c1, e->small_pool));
        set_kv_ram_plan(e->small_pool);
    }
    g_load_drop.begin(e->ng, drop_on, {"ple_embedding"});  // (the layer files are read again)
    fprintf(stderr, "[qflash] small-VRAM mode: out of device memory at load%s%s (%.2f GB of VRAM given back%s); loading again in this "
            "process with the fit %s (retry %d of at most 8): context %lld -> %lld, %d -> %d sequence slot%s%s\n",
            *who ? " " : "", who, freed / 1e9, e->ng == 2 ? " by both ranks" : "",
            short_b > 0 ? ("lower by the " + std::to_string((long long)(short_b / 1048576)) + " MB per card the load was short + " +
                           std::to_string((long long)(flash_pp::kSmallRetryRoomB / 1048576)) + " MB of room").c_str() : "one step lower",
            e->small_retry, c0, c1, s0, s1, s1 > 1 ? "s" : "",
            kv_ram_mode() && e->small_pool > 0 ? (", KV pool in host RAM " + std::to_string(e->small_pool) + " tokens").c_str() : "");
    fflush(stderr);
}
static void small_load_retry(FE* e, int r, bool drop_on) { small_step(e, drop_on, small_release(e, r)); }
// The free VRAM of the smallest card, after waiting for a previous server still exiting (it holds VRAM: up to 10 s while the
// free memory rises and `need` is short, L8; a holder alive on our cards, >= 1 GB, keeps it waiting, review N-L2).
static double wait_free_vram(const std::vector<int>& devs, double need, int* dmin) {
    double fmin = 1e30;
    *dmin = devs[0];
    int cur = 0;
    CUDA_CHECK(cudaGetDevice(&cur));
    for (int d : devs) {
        size_t f = 0, t = 0;
        CUDA_CHECK(cudaSetDevice(d));
        CUDA_CHECK(cudaMemGetInfo(&f, &t));
        if ((double)f < fmin) { fmin = (double)f; *dmin = d; }
    }
    CUDA_CHECK(cudaSetDevice(cur));
    int flat = 0;
    for (int t = 0; t < 10 && need > fmin; t++) {
        std::this_thread::sleep_for(std::chrono::seconds(1));
        double f2 = 1e30;
        for (int d : devs) {
            size_t f = 0, tt = 0;
            CUDA_CHECK(cudaSetDevice(d));
            CUDA_CHECK(cudaMemGetInfo(&f, &tt));
            f2 = std::min(f2, (double)f);
        }
        CUDA_CHECK(cudaSetDevice(cur));
        const bool rising = f2 > fmin + 256e6;
        fmin = f2;
        flat = rising || qe_gpu_others::big_holder(devs.data(), (int)devs.size()) ? 0 : flat + 1;
        if (flat >= 3) break;  // (three flat seconds with no such holder: nothing is exiting)
    }
    return fmin;
}
// the buffered engine log lines, written now (the server calls it before os._exit, which skips atexit; qe_log.h)
void qe_log_drain() { qe_log::drain(); }
// [qfn-stress2-lazy] the vision encoder's launches between engine jobs (1: take the driver gate, waits for the running
// job; 0: give it back; drv_gate.h qe_drv::hold): its lazy module loads never meet a step's spinning collectives
// [q35-vision] room for the vision encoder on CUDA device dev (an ordinal of this process): when less than `bytes` is
// free there, the coldest resident expert groups of that card's worker(s) move to host memory until it is (bounded by
// what is movable); they come back by themselves once the encoder has given its memory back (vram_tick's regrow). Call
// with the driver gate held (qe_drv_gate(1)): no engine job runs meanwhile. Returns the bytes free afterwards.
long long qe_vram_lend(void* p, int dev, long long bytes) {
    FE* e = (FE*)p;
    int cur = 0;
    CUDA_CHECK(cudaGetDevice(&cur));
    CUDA_CHECK(cudaSetDevice(dev));
    size_t fr = 0, tot = 0;
    CUDA_CHECK(cudaMemGetInfo(&fr, &tot));
    const size_t low = (size_t)env_int("FLASH_VRAM_LOW_MB", 128) << 20;  // (the engine's own low mark stays free too)
    // [q4int2-review M1] one move is capped (FLASH_VRAM_STEP_MB): passes until the room is there or a pass moves nothing.
    // [q4int2-review M2] mode B (FLASH_PAR=pp): the stage threads move groups on their own: no lend (the caller sees the
    // free bytes and degrades)
    for (int pass = 0; !e->ppb && bytes > 0 && fr < (size_t)bytes + low && pass < 256; pass++) {
        size_t want = (size_t)bytes + low - fr, moved = 0;
        for (Worker* w : e->W)
            if (w && w->device() == dev && want > 0) {
                const size_t m = w->vram_lend(want, "vision encoder");
                moved += m;
                want = m >= want ? 0 : want - m;
            }
        CUDA_CHECK(cudaSetDevice(dev));
        CUDA_CHECK(cudaMemGetInfo(&fr, &tot));
        if (!moved) break;
    }
    CUDA_CHECK(cudaSetDevice(cur));
    return (long long)fr;
}
int qe_drv_gate(int on) {
    qe_drv::hold(on != 0);
    return 1;
}
static int brows_max(int n);  // [scale-m64] (defined with qe_step_batch)
static void* qe_create_body(const char* model_dir, const char* devices, int max_t, const char* split_s) {
    // [qfn2-pf-p1] measurement: the routing trace from the C API (FLASH_RTRACE=<file> FLASH_RTRACE_CAPI=1, written at qe_destroy)
    if (env_str("FLASH_RTRACE") && env_int("FLASH_RTRACE_CAPI", 0)) rtrace_owner() = 1;
    qe_log::install();  // no blocking log write inside a step (issue #32; QE_LOG_ASYNC=0: off)
    (void)kv4_mode();  // the KV format (FLASH_KV_BITS) before any plan sizes the pool
    flash_pp::Par par = flash_pp::Par::AUTO;
    bool pptp = false;
    std::string par_note;  // why the mode differs from the request (refusals)
    flash_pp::Par par_req = flash_pp::Par::AUTO;  // [q4-two-small-r1fix] (review L2) what FLASH_PAR asked for
    bool d3_default = false;  // [q4-two-small-r1fix] (review L2) the 2-card D3 default was taken (its line comes after the card check)
    {  // FLASH_PAR (pp_plan.h): auto (default: TP or mode B picked from the link probes below), tp, pp (mode B: prefill and
       // decode layer-pipelined over the cards) or pp_prefill (per-request hybrid: long prompts prefill layer-pipelined,
       // decode TP; refused below FLASH_PP_A_MIN_GB per card)
        std::string err;
        if (!flash_pp::parse_par(env_str("FLASH_PAR"), &par, &err, true)) { fprintf(stderr, "qflash: %s\n", err.c_str()); return nullptr; }
        par_req = par;
        g_cp_peer = cp_peer_ok(split(devices && *devices ? devices : "0,1,2", ','));  // [q4int2-review H1]
#ifdef _WIN32
        static const int cp_host_def = 1;
#else
        static const int cp_host_def = 0;
#endif
        g_cp_host = !g_cp_peer && split(devices && *devices ? devices : "0,1,2", ',').size() == 2 && env_int("FLASH_CP_HOST", cp_host_def) != 0;
        g_cp_ok = g_cp_peer || g_cp_host;
        if (g_cp_host)
            fprintf(stderr, "[qflash] 2 cards without peer access: D3 exchanges through pinned host memory (FLASH_CP_HOST=0: plain TP2)\n");
#ifdef QE_Q35
        // [q4cp-tp] Qwen4-35B-A3B on 2 cards: D3 is the default (user 12-04): TP2 decode, prompts with >= FLASH_CP_MIN_TOKENS
        // (6144) uncached tokens prefill context-parallel in two C workers and hand over into the TP2 slot; shorter prompts
        // and anything D3 cannot take run TP2. Off: FLASH_PAR=tp (plain TP2); FLASH_PP_CP=0 (mode A pipeline instead of D3)
        if (par == flash_pp::Par::AUTO && !kv_ram_mode() && split(devices && *devices ? devices : "0,1,2", ',').size() == 2 && !g_cp_ok)
            fprintf(stderr, "[qflash] 2 cards without peer access (or QE_P2P=0): plain TP2 (D3 needs P2P)\n");
        // [q35-ctx-1m] long contexts on 2 cards: plain TP2 when the context (after the clamp to the model's positions;
        // review L4: the memory fit comes later) is above FLASH_CP_AUTO_CTX (786,432; D3's C workers take ~4.5 GB per card of
        // the KV pool: 24 GB cards 1.63M -> 0.89M tokens, which cannot hold one 1M conversation), or above 262,144 with
        // FLASH_PP_CP=0 (review M2: mode A's stages hold K / V of the whole context; above 262K that overflows the band).
        // FLASH_PAR=pp_prefill forces the pipeline anyway
        const bool ndev2 = split(devices && *devices ? devices : "0,1,2", ',').size() == 2;
        const long long cp_auto = env_ll("FLASH_CP_AUTO_CTX", 786432), ctx_c = std::min<long long>(max_t, MODEL_CTX);
        const bool mode_a = env_int("FLASH_PP_CP", 1) == 0;
        if (par == flash_pp::Par::AUTO && !kv_ram_mode() && ndev2 && g_cp_ok && (ctx_c > cp_auto || (mode_a && ctx_c > NATIVE_CTX))) {
            par = flash_pp::Par::TP;
            par_note = "2-card default above a " + std::to_string(mode_a ? (long long)NATIVE_CTX : cp_auto) + "-token context: plain TP2";
            if (mode_a)
                fprintf(stderr, "[qflash] 2 cards, context %lld > 262144 with FLASH_PP_CP=0: plain TP2 (the pipeline stages "
                        "would hold K / V of the whole context; FLASH_PAR=pp_prefill forces them)\n", ctx_c);
            else
                fprintf(stderr, "[qflash] 2 cards, context %lld > %lld (FLASH_CP_AUTO_CTX): plain TP2 (D3 would cost the KV pool "
                        "~4.5 GB per card; FLASH_PAR=pp_prefill forces D3)\n", ctx_c, cp_auto);
        }
        // [q35-int6] INT6 experts (A-INT6, 12.4 GB per card on 2 cards): the C worker's hold (4.5 GB) + its band do not fit
        // next to them (measured: 5.7 GB free after the TP load, 8.8 GB needed), so D3 would end off after the load with its
        // hold's VRAM idle; plain TP2 from the start gives that VRAM to the KV pool. FLASH_PAR=pp_prefill forces D3
        if (par == flash_pp::Par::AUTO && !kv_ram_mode() && ndev2 && g_cp_ok && model_dir) {
            SafeTensors pst;
            // ([q35-int6-rev L6] layer 0's experts file holds the tag: only its header; other layouts: every file as the
            // main listing below)
            const std::string e0 = std::string(model_dir) + "/experts-00.safetensors";
            if (access(e0.c_str(), R_OK) == 0) pst.open(e0);
            else if (DIR* d = opendir(model_dir)) {
                for (dirent* de; (de = readdir(d));) {
                    const std::string n = de->d_name;
                    if (n.size() > 12 && n.substr(n.size() - 12) == ".safetensors" && n.rfind("mtp", 0) != 0) pst.open_scanned(std::string(model_dir) + "/" + n, "qflash: ");
                }
                closedir(d);
            }
            if (ckpt_int6(pst)) {
                par = flash_pp::Par::TP;
                par_note = "2-card default with INT6 experts: plain TP2";
                fprintf(stderr, "[qflash] 2 cards with INT6 experts: plain TP2 (D3's context-parallel workers do not fit next "
                        "to the INT6 experts; their VRAM goes to the KV pool; FLASH_PAR=pp_prefill forces D3)\n");
            }
        }
        if (par == flash_pp::Par::AUTO && !kv_ram_mode() && split(devices && *devices ? devices : "0,1,2", ',').size() == 2 && g_cp_ok) {
            par = flash_pp::Par::PP_PREFILL;
            par_note = "2-card default: D3 (FLASH_PAR=tp: plain TP2)";
            d3_default = true;  // ([q4-two-small-r1fix] review L2: announced after the card-size check below, not before it)
        }
#endif
        // more than 3 cards: TP (TP4) only when FLASH_PAR=tp asks for it; a fallback that would land there refuses the
        // start instead (review pp M1: TP4 is opt-in and unverified)
        const int ndev = (int)split(devices && *devices ? devices : "0,1,2", ',').size();
        auto refuse4 = [&](const char* what) {
            fprintf(stderr, "qflash: %s; on %d cards the parallel mode is pp (pipeline stages): not started\n", what, ndev);
        };
        // PP x TP (FLASH_PAR=pptp, opt-in): mode B whose stages are TP groups; from here on it runs mode B's paths
        if (par == flash_pp::Par::PPTP) { pptp = true; par = flash_pp::Par::PP; }
        if (par == flash_pp::Par::AUTO && kv_ram_mode() && ndev > kMaxTp) {  // (auto is pp on 5+ cards; checked here, before
            // anything is built: a late refusal tears down a half-built engine)
            fprintf(stderr, "qflash: FLASH_KV=ram is not supported by the pipeline stages, and on %d cards the parallel mode is "
                    "pp (pipeline stages): not started (use FLASH_KV=vram)\n", ndev);
            return nullptr;
        }
        if (par == flash_pp::Par::PP && kv_ram_mode() && ndev > 3) {
            if (!env_int("FLASH_KV_PP", 0)) {  // FLASH_KV_PP=1: opt-in for FLASH_KV=ram under FORCED mode B (pp / pptp);
                // auto and pp_prefill keep their refusals above and below this block untouched
                refuse4(pptp ? "FLASH_PAR=pptp needs the KV in VRAM (FLASH_KV=ram is not supported by the pipeline stages)"
                             : "FLASH_PAR=pp needs the KV in VRAM (FLASH_KV=ram is not supported by the pipeline stages)");
                return nullptr;
            }
            fprintf(stderr, "qflash: FLASH_KV_PP=1: KV in RAM under the pipeline stages is opt-in (forced mode B on 4+ "
                    "cards; pp / pptp on 2-3 cards keeps its old fallback to TP): the pool is sized per stage (stage_nq: "
                    "the stage's QSA layers + MTP on the last, 4|4|5 on TP2xPP3; the per-position bytes clamp to the "
                    "worst stage so all ranks keep identical pool rows), the machine total stays the 13-layer one the "
                    "host RAM plan budgets; keep the context at 262144 or below and watch the host RAM plan; auto and "
                    "pp_prefill keep refusing it\n");
        }
        if (par == flash_pp::Par::PP && kv_ram_mode() && ndev <= 3) {  // (the ndev > 3 case above either refused or took
            // the opt-in; ≤3 keeps its old silent fallback to TP)
            fprintf(stderr, "qflash: FLASH_PAR=pp needs the KV in VRAM (FLASH_KV=ram is not supported by the pipeline stages): tp used\n");
            par = flash_pp::Par::TP;
            pptp = false;  // (review M1: the TP fallback must not keep the PP x TP set-up)
            par_note = "pp refused: FLASH_KV=ram";
        }
        if (par == flash_pp::Par::PP_PREFILL && !env_int("FLASH_PP_A_FORCE", 0)) {
            // the stages share the cards with the TP ranks: on cards below FLASH_PP_A_MIN_GB (58) their memory comes out of
            // the TP ranks' resident experts and every stage moves the rest of its layers' experts per pass (3 x 3090:
            // 90K prefill 18-37 s vs TP 13 s, decode step ~15.6 vs ~11 ms)
#ifdef QE_Q35
            // [q4pp] Qwen4-35B-A3B: a stage's layers (8.3 GB of experts, half of them the TP rank's own) fit next to TP2 on
            // 24 GB cards (the other half resident: FLASH_PP_VIEW_RES)
            const double min_gb = env_double("FLASH_PP_A_MIN_GB", 20.0);
#else
            const double min_gb = env_double("FLASH_PP_A_MIN_GB", 58.0);
#endif
            // [q4-i59] D3 (2 cards, Qwen4): the card-size check is the fast path of the D3 fit check after the load, in its
            // terms: D3 needs the TP rank with every expert resident (~12 GB and up per card) + the C worker's hold + its band
            // (4.5 + ~4.1 GB at 262K), so a card below 20 GB never passes that check either (no contradiction); the line
            // says what D3 would need
#ifdef QE_Q35
            const bool d3 = ndev == 2 && pp_cp_on();
#else
            const bool d3 = false;
#endif
            int xi = -1;
            for (auto& x : split(devices && *devices ? devices : "0,1,2", ',')) {
                xi++;
                cudaDeviceProp pr;
                if (cudaGetDeviceProperties(&pr, std::stoi(x)) != cudaSuccess) { (void)cudaGetLastError(); continue; }
                // [q4-two-small-r1] FLASH_TEST_VRAM_GB (test only) reaches this check too: an emulated small card takes the
                // path of a real one (no D3 hold during the load). ((review N4) Flash-Next's 58 GB pp_prefill check reads it
                // too: test-only, the same emulation)
                pr.totalGlobalMem = (size_t)vram_total_for_mode((double)pr.totalGlobalMem, xi);
                if (pr.totalGlobalMem / 1e9 < min_gb && d3) {
                    // (review L7a: the context as qe_create resolves it, max_t <= 0 = the native one)
                    const long long cc = cp_ctx_of(std::min<long long>(max_t > 0 ? max_t : NATIVE_CTX, MODEL_CTX));
                    fprintf(stderr, "[qflash] D3 off: GPU%s has %.1f GB, below the %.0f GB per card D3 needs (FLASH_PP_A_MIN_GB): next to "
                            "the TP rank with every expert resident, each card's context-parallel worker needs %.2f GB + a %.2f GB band "
                            "(in the KV pool when the pool can lend it, else its own). "
                            "Plain TP2 (FLASH_PP_A_FORCE=1 skips this check; the fit check after the load still applies)\n",
                            x.c_str(), pr.totalGlobalMem / 1e9, min_gb, cp_hold_bytes() / 1e9, cp_band_bytes(cc, ndev) / 1e9);
                    par = flash_pp::Par::TP;
                    par_note = "D3 off: cards below FLASH_PP_A_MIN_GB";
                    break;
                }
                if (pr.totalGlobalMem / 1e9 < min_gb) {
                    if (ndev > 3) {
                        refuse4("FLASH_PAR=pp_prefill needs more memory per card (FLASH_PP_A_MIN_GB)");
                        return nullptr;
                    }
                    fprintf(stderr, "qflash: FLASH_PAR=pp_prefill needs >= %.0f GB per card (GPU%s has %.1f GB; on smaller cards it is "
                            "slower than tp in prefill and decode): tp used (FLASH_PP_A_FORCE=1 overrides)\n", min_gb, x.c_str(),
                            pr.totalGlobalMem / 1e9);
                    par = flash_pp::Par::TP;
                    break;
                }
            }
        }
        if (d3_default && par == flash_pp::Par::PP_PREFILL)  // ([q4-two-small-r1fix] review L2: only when the cards keep it)
            fprintf(stderr, "[qflash] 2 cards: TP2 decode + context-parallel prefill of long prompts (D3; FLASH_PAR=tp: plain TP2)\n");
        if (par == flash_pp::Par::PP_PREFILL && kv_ram_mode() && ndev > 3) {
            refuse4("FLASH_PAR=pp_prefill needs the KV in VRAM (FLASH_KV=ram is not supported by the stages)");
            return nullptr;
        }
        if (par == flash_pp::Par::PP_PREFILL && kv_ram_mode()) {
            fprintf(stderr, "qflash: FLASH_PAR=pp_prefill needs the KV in VRAM (FLASH_KV=ram is not supported by the stages): tp used\n");
            par = flash_pp::Par::TP;
        }
    }
    FE* e = new FE();
    const std::string model = model_dir;
    for (auto& x : split(devices && *devices ? devices : "0,1,2", ',')) e->devs.push_back(std::stoi(x));
    e->ng = e->devs.size();
    std::vector<std::vector<int>> groups;  // PP x TP: the stages' cards
    if (pptp) {
        std::string err;
        groups = pptp_groups(e->devs, &err);
        for (auto& g : groups)
            for (int d : g)
                if (std::find(e->devs.begin(), e->devs.end(), d) == e->devs.end()) err = "FLASH_PP_MAP names GPU" + std::to_string(d) + ", not in the devices";
        if (groups.empty() || !err.empty()) { fprintf(stderr, "qflash: %s\n", err.c_str()); delete e; return nullptr; }
    }
    const bool forced = par != flash_pp::Par::AUTO;
    const bool user_par = par_req != flash_pp::Par::AUTO;  // ([q4-two-small-r1fix] review L2) FLASH_PAR itself, not a 2-card default
    const bool box = box_report_wanted(e->devs, pptp);  // (remote diagnosis: 4+ cards, PP x TP, FLASH_BOX_REPORT=1)
    // TP runs on 2 to 4 cards (4 under auto: only with verified peer access, pick_par #12); mode A's TP decode on 2 or 3
    if (!forced && e->ng > kMaxTp) par = flash_pp::Par::PP;
    const int tp_max = par == flash_pp::Par::PP_PREFILL ? 3 : kMaxTp;
#ifdef QE_Q35
    const int tp_min = par == flash_pp::Par::TP || !forced ? 1 : 2;  // [qwen4-35b] the model fits one card: a 1-rank TP plan
#else
    const int tp_min = 2;
#endif
    if ((par == flash_pp::Par::PP && (e->ng < 2 || e->ng > 16)) || (par != flash_pp::Par::PP && (e->ng < tp_min || e->ng > tp_max))) {
        fprintf(stderr, "qflash: %s GPUs required (%d given)\n",
                (par == flash_pp::Par::PP ? std::string("2 to 16") : tp_max == 3 ? std::string(tp_min == 1 ? "1 to 3" : "2 or 3")
                 : std::string(tp_min == 1 ? "1 to " : "2 to ") + std::to_string(tp_max)).c_str(), e->ng);
        delete e;
        return nullptr;
    }
    qe_diag::install_fatal_handler();  // a native backtrace on SIGSEGV & co. (issue #3), then Python's faulthandler
    {  // the first CUDA call: a clear message when CUDA cannot be used (an old process on the GPUs, a driver error)
        int nd = 0;
        const cudaError_t ce = cudaGetDeviceCount(&nd);
        if (ce != cudaSuccess) { qe_diag::explain_start_failure("cudaGetDeviceCount", ce); delete e; return nullptr; }
    }
    {  // one QEngine process per GPU (gpu_guard.h)
        const std::string busy = qe_gpu_guard::acquire(e->devs);
        if (!busy.empty()) { fprintf(stderr, "qflash: %s\n", busy.c_str()); delete e; return nullptr; }
    }
    // (FLASH_KV=ram needs TP. 4 cards under auto: refused here, before anything is built, when the driver already rules out
    // peer access; the data check can still end it at the pick)
    if (!forced && e->ng == kMaxTp && kv_ram_mode() && !driver_peer_all(e->devs)) {
        fprintf(stderr, "qflash: FLASH_KV=ram is not supported by the pipeline stages, and on 4 cards without peer access between "
                "all of them the parallel mode is pp (pipeline stages): not started (use FLASH_KV=vram, or FLASH_PAR=tp)\n");
        delete e;
        return nullptr;
    }
    if (box) fputs(box_report(e->devs).c_str(), stderr);
    fputs(cuda_code_summary(e->devs).c_str(), stderr);
    {  // LAZY module loading (CUDA started by another library first, e.g. torch for --vision): load our kernels now
        double ps = 0;
        const int np = preload_kernels(e->devs, &ps);
        if (np >= 0 && np < 200)  // (a stripped library: only the exported kernels were found)
            fprintf(stderr, "[qflash] warning: CUDA module loading is LAZY and only %d engine kernels could be listed (a stripped "
                    "library?): the others load at their first launch; set CUDA_MODULE_LOADING=EAGER to avoid it\n", np);
        if (np >= 0)
            fprintf(stderr, "[qflash] CUDA module loading is LAZY (CUDA was started before the engine, e.g. by the vision "
                    "encoder): %d engine kernels loaded on every card now (%.1f s), not at their first launch while serving "
                    "(FLASH_PRELOAD=0: off)\n", np, ps);
        else if (np == -2)
            fprintf(stderr, "[qflash] warning: CUDA module loading is LAZY and the engine's kernels could not be listed "
                    "(no symbol table): they load at their first launch; set CUDA_MODULE_LOADING=EAGER to avoid it\n");
    }
    // Flash-Next: above the native 262,144 only as the YaRN opt-in with the KV pool in host RAM (FLASH_KV=ram): up to
    // 262,144 x the YaRN factor (FLASH_YARN, else context / 262,144), at most 4M
    if (MODEL_CTX > NATIVE_CTX && env_set("FLASH_YARN") && yarn_factor() > 0)  // [q35-ctx-1m] review L2
        fprintf(stderr, "qflash: FLASH_YARN=%g: YaRN on top of the native 1,048,576 positions (original context 1,048,576); "
                "none is needed up to 1M\n", yarn_factor());
    if (MODEL_CTX > NATIVE_CTX && max_t > MODEL_CTX) {  // [q35-ctx-1m] Qwen4: native up to 1M, KV in VRAM; no YaRN above it
        fprintf(stderr, "qflash: context %d > %d (the model's positions): context %d used\n", max_t, MODEL_CTX, MODEL_CTX);
        max_t = MODEL_CTX;
    }
    if (max_t > MODEL_CTX) {  // (Flash-Next only: the Qwen4 build is clamped just above)
        if (!kv_ram_mode()) {
            // (issue #89: with the room it saw: the smallest card's free VRAM and the fit's per-card estimate, tp_fixed_need)
            int dm = e->devs[0];
            const double fr = wait_free_vram(e->devs, 0.0, &dm);  // (need 0: no wait)
            const int n = std::max(1, e->ng), S = std::clamp(max_seqs_env(), 1, kMaxSlots);
            fprintf(stderr, "qflash: context %d > %d (YaRN) needs FLASH_KV=ram (the KV pool in host RAM): context %d used. "
                    "Smallest card GPU%d: %.1f GB free; with the KV in VRAM on %d card%s with %d sequence slots the %d-token "
                    "context needs about %.1f GB per card (dense weights, slot state, KV, buffers; experts can stay in host RAM); "
                    "the context fit (FLASH_CTX_FIT, on by default) lowers it further when that does not fit\n",
                    max_t, NATIVE_CTX, NATIVE_CTX, dm, fr / 1e9, n, n > 1 ? "s" : "", S, NATIVE_CTX,
                    flash_pp::tp_fixed_need(n, S, NATIVE_CTX) / 1e9);
            max_t = NATIVE_CTX;
        } else {
            max_t = std::min(max_t, 4 * 1024 * 1024);
            if (!env_set("FLASH_YARN")) set_yarn_factor((double)max_t / NATIVE_CTX);
            if (yarn_factor() > 0) max_t = std::min<long long>(max_t, (long long)(yarn_factor() * NATIVE_CTX));
            else fprintf(stderr, "qflash: context %d with FLASH_YARN off: positions above %d are outside the trained range\n", max_t, NATIVE_CTX);
        }
    }
    e->ctx = max_t > 0 ? max_t : NATIVE_CTX;
    e->kmax = env_int("FLASH_MTP_K", 3);
    // [small-vram] one card below 18 GiB (8 / 12 / 16 GB, flash_pp::small_vram_pick): the slot
    // count first (the most of 4 / 2 / 1 whose part without experts fits at min(context, 32K); KV in host RAM: without the
    // KV term), the context after it (the fit below plans that part with the calibrated tp_fixed_real). FLASH_MAX_SEQS
    // set: that slot count. FLASH_SMALL_VRAM=0: off (the 24 GB rules). (review L2) per engine: reset first
    g_small_card() = false;
    g_small_dfl() = false;
    g_slots_pick() = 0;
    g_small_short().store(0);  // ([q4-two-small-r2fix] review N5: no shortfall or abort left from an engine made before)
    g_small_abort().store(false);
    Worker::dt_meets_reset();  // ([q4-two-small-r3fix] review L3)
    std::vector<double> small_wts;  // [q4-two-small-r1fix] (review M2) the mixed pair's expert-group weights (empty: default)
    {
#ifdef QE_Q35
        const bool q4 = true;
#else
        const bool q4 = false;
#endif
        test_vram_log("[qflash] ", stderr);  // ([q4-two-small-r2fix] review L6: every card's size, ignored entries named)
        // ([q4-two-small-r1] two cards: the smaller card decides; its size, free memory and index. [q4-two-small-r1fix]
        // (review L6) the reduction is flash_pp::smaller_card)
        std::vector<double> tots;
        for (int i = 0; i < e->ng; i++) {
            cudaDeviceProp pr{};
            const bool okp = cudaGetDeviceProperties(&pr, e->devs[i]) == cudaSuccess;
            (void)cudaGetLastError();
            tots.push_back(vram_total_for_mode(okp ? (double)pr.totalGlobalMem : 0.0, i));
        }
        const int ism = flash_pp::smaller_card(tots);
        const double tot = tots[ism];
        const int dsm = e->devs[ism];
        e->small_retry = 0;
        double fr = 0;
        // (two cards: plain TP2, or auto, which the pick keeps on TP2 in small mode: PP2 has no Qwen4 decode path)
        const bool plain_tp = flash_pp::small_plain_tp(par, pptp);
        if (q4 && e->ng <= 2 && (e->ng == 1 || plain_tp) && flash_pp::small_card(e->ng, tot)) {
            int dm = e->devs[0];
            fr = wait_free_vram(e->devs, flash_pp::small_fixed(1, std::min<long long>(e->ctx, 32768), e->ng), &dm);
        }
        const flash_pp::SmallPick sp = flash_pp::small_vram_pick(q4, env_int("FLASH_SMALL_VRAM", 1) != 0, e->ng, kv_ram_mode(), tot, fr,
                                                                 e->ctx, env_set("FLASH_MAX_SEQS") ? env_int("FLASH_MAX_SEQS", 16) : 0,
                                                                 plain_tp);
        if (sp.on) {
            e->small = true;
            g_small_card() = true;
            g_small_dfl() = sp.dflash;
            g_slots_pick() = sp.slots;
            const int S = std::clamp(max_seqs_env(), 1, kMaxSlots);
            // ([q4-two-small-r1fix] review L5: every card with its own size and free memory; the fit plans against the
            // smallest free value, which may be the bigger card's)
            std::string who;
            std::vector<double> frs;
            {
                int cur = 0;
                CUDA_CHECK(cudaGetDevice(&cur));
                for (int i = 0; i < e->ng; i++) {
                    size_t f = 0, t = 0;
                    CUDA_CHECK(cudaSetDevice(e->devs[i]));
                    CUDA_CHECK(cudaMemGetInfo(&f, &t));
                    frs.push_back((double)f);
                    char b[96];
                    snprintf(b, sizeof b, "%sGPU%d %.1f GiB (%.1f GiB free)", i ? ", " : "", e->devs[i], tots[i] / 1073741824.0, f / 1073741824.0);
                    who += b;
                }
                CUDA_CHECK(cudaSetDevice(cur));
            }
            if (e->ng == 2) {
                const int fi = frs[1] < frs[0] ? 1 : 0;
                char b[160];
                snprintf(b, sizeof b, "; the fit plans each card against GPU%d's free memory (the smaller)", e->devs[fi]);
                who = "two cards in TP2: " + who + b;
            }
            fprintf(stderr, "[qflash] small-VRAM mode: %s: routed experts in pinned host RAM, the hot "
                    "ones cached on the card (slower decode than a 24 GB card); %d sequence slot%s%s, %s, %s, expert cache decay %g / "
                    "%d copies per launch (FLASH_SMALL_VRAM=0: off)\n", who.c_str(), S,
                    S > 1 ? "s" : "", env_set("FLASH_MAX_SEQS") ? " (FLASH_MAX_SEQS)" : "",
                    kv_ram_mode() ? "KV in host RAM (FLASH_KV=ram), the context and the pool's VRAM keys fitted next" : "the context fitted next",
                    // ([q4-small-drafter] issue #121: on a 16 GB-class card the line names where FLASH_DFLASH=1 pays)
                    !env_int("FLASH_DFLASH", dfl_default()) ? (env_set("FLASH_DFLASH") ? "MTP drafts (FLASH_DFLASH=0)"
                                                               : flash_pp::small_dfl_code_hint(e->ng, fr)
                                                                   ? "MTP drafts (DFlash2 off: faster on prose here; FLASH_DFLASH=1 is faster on English code and math)"
                                                                   : "MTP drafts (DFlash2 off)")
                    : sp.dflash ? (env_set("FLASH_DFLASH") ? "DFlash2 drafter (FLASH_DFLASH=1)" : "DFlash2 drafter (FLASH_DFLASH=0: MTP)")
                    : "DFlash2 drafter on (FLASH_DFLASH=1)",
                    env_double("FLASH_EC_DECAY", 0.99), env_int("FLASH_EC_COPIES", 64));
            // [q4-two-small-r1fix] (review M2) a mixed pair without a user split: the expert groups by each card's room after
            // the part without experts (flash_pp::small_split; FLASH_SMALL_SPLIT=0: even)
            e->small_tots = tots;
            e->small_auto_split = e->ng == 2 && !(split_s && *split_s) && env_int("FLASH_SMALL_SPLIT", 1) != 0;
            if (e->small_auto_split) {
                const double fixed = flash_pp::small_need(S, std::min<long long>(e->ctx, 32768), 0, e->ng);
                small_wts = flash_pp::small_split(tots, frs, fixed);
                if (!small_wts.empty())
                    fprintf(stderr, "[qflash] small-VRAM mode, mixed pair: expert groups %.0f %% on GPU%d / %.0f %% on GPU%d (room after the "
                            "%.1f GB part without experts: %.1f / %.1f GB; FLASH_SMALL_SPLIT=0: even, --split sets it)\n",
                            small_wts[0] * 100, e->devs[0], small_wts[1] * 100, e->devs[1], fixed / 1e9,
                            std::max(0.0, frs[0] - fixed) / 1e9, std::max(0.0, frs[1] - fixed) / 1e9);
            }
        } else if (env_set("FLASH_SMALL_VRAM") || test_vram_any()) {  // (review L4) the flags have no effect here: say why
            fprintf(stderr, "[qflash] small-VRAM mode off: %s; FLASH_SMALL_VRAM / FLASH_TEST_VRAM_GB have no effect\n", sp.why);
        }
        // [scale-wide] Qwen4 on 1 or 2 cards of >= 22 GiB (TP decode): 32 sequence slots on 2 cards (the routed experts stay
        // resident), 24 on 1 card ([scale-c1-24]: more state there costs expert groups; 32 with fp16 slot state, [scale-c1f16]). Above 16 decoding sequences one launch of up to
        // brows_max rows ([scale-m64]: 64, one draft per sequence; qe_step_batch). FLASH_MAX_SEQS sets the count
        if (const int ws = sp.on ? 0 : flash_pp::wide_slots(q4, e->ng, tot / 1073741824.0, par != flash_pp::Par::PP && !pptp, env_set("FLASH_MAX_SEQS"), env_set("QE_REPLICA_ID"), e->ctx, state16_env()); ws > 0) {
            g_slots_pick() = ws;
            fprintf(stderr, "[qflash] %d sequence slots (%d card%s; above 16 decoding sequences one batched launch of up to %d rows, "
                    "FLASH_BATCH_ROWS; FLASH_MAX_SEQS sets the count)\n", ws, e->ng, e->ng > 1 ? "s" : "", brows_max(ws));
        }
    }
    // QE_STEER / QE_STEER_DIR (flash_steer.h): checked first, a refused vector stops the start
    try {
        e->steer = steer_load_env(H, LAYERS, model, &e->steer_def);
    } catch (std::exception& ex) {
        fprintf(stderr, "qflash: %s\n", ex.what());
        delete e;
        return nullptr;
    }
    if (e->steer.size() > 4096) { fprintf(stderr, "qflash: steering: more than 4096 vectors\n"); delete e; return nullptr; }
    static_assert(LAYERS <= 64, "steer_key: 6 bits per layer index");
    qe_set_steering_ex(e, -2, 1.f, -1, -1, -1);
    // expert groups per card: the split (one weight per GPU), else the default for the GPU count (3: 176,160,176)
    std::vector<double> wts = default_group_weights(e->ng);  // (one weight per GPU: 4 cards equal)
    if (!small_wts.empty()) wts = small_wts;  // [q4-two-small-r1fix] (review M2) a mixed pair in small mode
    if (split_s && *split_s) {
        std::vector<double> v;
        for (auto& x : split(split_s, ',')) v.push_back(std::stod(x));
        if ((int)v.size() == e->ng) wts = v;
        else fprintf(stderr, "qflash: split %s has %zu weights for %d GPUs: default split used\n", split_s, v.size(), e->ng);
    }
    auto t0 = std::chrono::steady_clock::now();
    auto secs = [&]() { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); };
    {
        DIR* d = opendir(model.c_str());
        if (!d) { fprintf(stderr, "qflash: cannot open %s\n", model_dir); delete e; return nullptr; }
        for (dirent* de; (de = readdir(d));) {
            std::string n = de->d_name;
            if (n.size() > 12 && n.substr(n.size() - 12) == ".safetensors" && n.rfind("mtp", 0) != 0) e->st.open_scanned(model + "/" + n, "qflash: ");
        }
        closedir(d);
    }
    if (const std::string bad = ckpt_dims_mismatch(e->st); !bad.empty()) {
        fprintf(stderr, "qflash: %s\n", bad.c_str());
        delete e;
        return nullptr;
    }
    ckpt_format_init(e->st);  // [q35-int6] the group size (INT6 checkpoint) before anything is sized
    flash_pp::ckpt_nf4() = flash_pp::ckpt_nf4_of(e->st) || (ckpt_int6(e->st) && e->st.has("model.language_model.layers.0.mlp.shared_expert.gate_proj.weight"));  // [q35-nf4 L3] plan bytes (NF4 / kf tag on any layer, INT6)
#ifdef QE_Q35
    flash_pp::ckpt_grp_bytes() = (double)g_grp_bytes;  // [q35-int6-rev L5] one source (flash.h GRP_BYTES4 / GRP_BYTES6)
#endif
#ifdef QE_Q35
    disk_tier_config() = DiskTierCfg{};  // [disk-tier-r3] (this engine's: no plan yet)
    disk_tier_config().model_dir = model;
#endif
    // FLASH_MTP_FILE: the QFN-named override (QE_MTP_FILE belongs to the QEngine 27B engine): a byte-compatible
    // replacement opened instead of the recorded pair (checkpoint.h's mtp_override semantics). Docker mounts
    // only the model dir, so an override that points at a DIRECTORY is the FLASH_DFLASH_MODEL mistake (a
    // mounted dir passed as a file): warn and keep the recorded pair instead of dying inside the safetensors open.
    std::string mtpf = env_str("FLASH_MTP_FILE") ? env_str("FLASH_MTP_FILE") : "";
    {
        struct stat mtp_sb;
        if (!mtpf.empty() && stat(mtpf.c_str(), &mtp_sb) == 0 && S_ISDIR(mtp_sb.st_mode)) {
            fprintf(stderr, "qflash: WARNING: FLASH_MTP_FILE=%s is a directory: the override is ignored, the recorded "
                    "MTP pair is opened (point it at the .safetensors file)\n", mtpf.c_str());
            mtpf.clear();
        }
    }
    // Our INT8 additive route (the served lineage 5f053bdf: e->checkpoint.open(model,true,override) before main's
    // pair ever saw this file): a model directory that carries qfn-int8-manifest.json opens the MTP block through
    // the manifest loader — the 11 native INT8 matrices opened strict-validated and cross-checked against the
    // manifest headers ([flash] validated manifest: ...), recorded names sandboxed, FLASH_MTP_FILE kept as the
    // byte-compatible relocation (Checkpoint::open resolves it, relative names joined to the model dir). The probe
    // is Checkpoint::open's own: symlink_status, never exists() — a dangling symlink is the manifest route (the
    // open refuses it cleanly), not an absence. Without a manifest: exactly main's route below, the recorded pair.
    std::error_code mpec;
    const auto mptype = std::filesystem::symlink_status(model + "/qfn-int8-manifest.json", mpec).type();
    if (!mpec && mptype != std::filesystem::file_type::not_found) {
        try {
            e->checkpoint.open(model, true, mtpf);
        } catch (const std::exception& ex) {  // (no threads stand up yet: release here, as the checkpoint open did in 5f053bdf)
            fprintf(stderr, "qflash: %s\n", ex.what());
            delete e;
            return nullptr;
        }
    } else if (!mtpf.empty()) {
        if (mtpf[0] != '/') mtpf = model + "/" + mtpf;  // (relative to the model dir, as checkpoint.h's resolve_path)
        fprintf(stderr, "qflash: FLASH_MTP_FILE: MTP opened from %s (replaces the recorded pair)\n", mtpf.c_str());
        e->mst.open(mtpf);
    } else {
        fprintf(stderr, "[flash] MTP: no qfn-int8-manifest.json: the recorded pair is opened (mtp.safetensors + mtp-int4.safetensors)\n");
        e->mst.open(model + "/mtp.safetensors");
        e->mst.open(model + "/mtp-int4.safetensors");
    }
    open_mtp_ft(e->mst, model);
    // the INT8 n-gram table (ngram_int8.safetensors, tools/convert_ngram_int8.py) is pinned instead of the BF16 one when
    // the model directory has it (51.8 instead of 102.4 GB of host memory; KL vs BF16 below the run-to-run noise,
    //); FLASH_NGRAM=bf16 keeps the BF16 table, FLASH_NGRAM=int8 requires the INT8 one, and
    // FLASH_NGRAM=q6 a 6-bit copy (tools/convert_ngram_lowbit.py; ngram_fmt.h)
    const char* ngv = env_str("FLASH_NGRAM");
    // (unset: the INT8 table when present, else a low-bit copy when that is the only one, else BF16)
    const int ngf = ngram_fmt_env(ngv, [&](int f) {
        return e->st.has("model.language_model.layers.1.ple.ple_embedding." + ngram_tensor(f, 0));
    });
    CHECK(ngf >= 0, "FLASH_NGRAM=%s: use bf16, int8, q6, q5 or q4g32", ngv ? ngv : "");
    CHECK(e->st.has("model.language_model.layers.1.ple.ple_embedding." + ngram_tensor(ngf, 0)), "%s",
          ngram_missing_msg(ngv, ngf).c_str());
    const bool ng8 = ngf != NG_BF16;  // (a quantized table: byte rows)
    e->ht.ngfmt = ngf;
    e->ht.ngrb = ngram_row_bytes(ngf);
    {
        const TensorInfo& emb = e->st.get("model.language_model.embed_tokens.weight");
        e->ht.embed = (const bf16*)pin_host(emb.data, emb.nbytes);
        const std::string pe = "model.language_model.layers.1.ple.ple_embedding.";
        for (int i = 0; i < 128; i++) {
            const TensorInfo& t = e->st.get(pe + ngram_tensor(ngf, i));
            const std::string se = ngram_shape_err(ngf, t.dtype, t.shape, NGRAM_ROWS);
            CHECK(se.empty(), "%s: %s", (pe + ngram_tensor(ngf, i)).c_str(), se.c_str());
            if (ng8) e->ht.ngram8.push_back((const uint8_t*)t.data);
            else e->ht.ngram.push_back((const bf16*)t.data);
        }
        if (ng8) e->ht.ngram8_file(e->st);  // [disk-tier-r4] (the mapping's file and offsets, for the disk tier's row reads)
        memcpy(e->ht.mult, e->st.get(pe + "layer_multipliers").data, 24);
        memcpy(e->ht.vsz, e->st.get(pe + "ngram_heads_vocab_sizes").data, 8 * PLE_HEADS);
        memcpy(e->ht.voff, e->st.get(pe + "ngram_heads_offsets").data, 8 * PLE_HEADS);
    }
    fprintf(stderr, "[qflash %.0fs] tensors mapped, embed pinned\n", secs());
    {  // host-RAM plan (host_budget.h): host-backed experts (estimate), then the n-gram table, then the archive + prefixes
        namespace hb = qe_hostbudget;
        hb::In& in = e->hb_in;
        in.tag = "[qflash] ";
        in.qfn = true;
        in.total = (double)qe_hostmem::total();
        in.avail = (double)qe_hostmem::available(true);
        {
            const qe_hostmem::CgroupMem cg = qe_hostmem::cgroup_mem();
            in.cg_limit = cg.limit;
            in.cg_anon = cg.anon;
        }
        in.margin_now = (double)qe_hostmem::margin();
        if (env_double("QE_HOST_RESERVE_GB", -1.0) >= 0) in.reserve = env_double("QE_HOST_RESERVE_GB", -1.0) * 1e9;
        in.base = std::max(0.0, env_double("QE_HOST_BASE_GB", 6.0)) * 1e9;
        in.fixed = (double)e->st.get("model.language_model.embed_tokens.weight").nbytes;
#ifdef QE_Q35
        // [q35-rev-m4] the two-stage head's pinned bf16 rows (one copy of the vocabulary rows per engine, ~1 GB)
        if (env_int("FLASH_HEAD4R", 16) > 0) in.fixed += (double)VOCAB * H * 2;
        // [q35-dfl-rev L3] the DFlash2 drafter's pinned codebooks and per-slot ring stores (every TP rank)
        // [q35-dfl-rev2 L5] only when it can load: the layout has no pipeline stages (dfl_load refuses those); given
        // back after the load when the drafter did not load (no file, soft failure, rank disagreement)
        if (env_int("FLASH_DFLASH", dfl_default()) && !pptp && par != flash_pp::Par::PP) {  // ([small-vram] off on a small card)
            e->hb_dfl = Worker::dfl_host_bytes(env_int("FLASH_DFLASH_STORE", 1) ? std::clamp(max_seqs_env(), 1, kMaxSlots) : 0,
                                               (int)e->devs.size());
            in.fixed += e->hb_dfl;
        }
#endif
        std::vector<int> ud;
        for (int d : e->devs) if (std::find(ud.begin(), ud.end(), d) == ud.end()) ud.push_back(d);
        std::vector<double> fr;
        int cur = 0;
        CUDA_CHECK(cudaGetDevice(&cur));
        for (int d : ud) {
            size_t f = 0, t = 0;
            CUDA_CHECK(cudaSetDevice(d));
            CUDA_CHECK(cudaMemGetInfo(&f, &t));
            fr.push_back((double)f);
        }
        CUDA_CHECK(cudaSetDevice(cur));  // (the current device as before)
        in.cards = (int)ud.size();
        in.experts = hb::qfn_expert_host_est(in.cards, fr, (double)GRP_BYTES);  // [q35-int6-rev L1] the checkpoint's group size
#ifdef _WIN32
        {  // [win-pin-cap] WDDM: what the cards may map of host memory, together about the adapters' non-local budget (DXGI);
           // every portable buffer is mapped into each card, so per card 90 % of the smallest budget / cards
           // (QE_WIN_PIN_CAP_GB: per card, 0 = no cap)
            double bmin = 0;
            for (int d : ud) {
                cudaDeviceProp pr;
                if (cudaGetDeviceProperties(&pr, d) != cudaSuccess) { cudaGetLastError(); continue; }
                const double b = qe_win_gpu_sysmem_budget(pr.luid);
                if (b > 0 && (bmin == 0 || b < bmin)) bmin = b;
            }
            const double user = env_set("QE_WIN_PIN_CAP_GB") ? std::max(0.0, env_double("QE_WIN_PIN_CAP_GB", 0.0)) * 1e9 : -1;
            in.pin_cap = user >= 0 ? user : 0.9 * bmin / std::max(1, in.cards);
            fprintf(stderr, "[qflash] WDDM: host memory the cards may map: %.1f GB per card (%s; non-local budget %.1f GB, %d cards)\n",
                    in.pin_cap / 1e9, user >= 0 ? "QE_WIN_PIN_CAP_GB" : "90 % of the budget / cards", bmin / 1e9, in.cards);
        }
#endif
        uintptr_t lo = ~(uintptr_t)0, hi = 0;
        const std::string pe = "model.language_model.layers.1.ple.ple_embedding.";
        for (int i = 0; i < 128; i++) {
            const TensorInfo& t = e->st.get(pe + ngram_tensor(ngf, i));
            lo = std::min(lo, (uintptr_t)t.data);
            hi = std::max(hi, (uintptr_t)t.data + t.nbytes);
        }
        in.ngram = (double)(hi - lo);
        in.ngram_user = env_set("FLASH_NGRAM_PIN") ? (env_int("FLASH_NGRAM_PIN", 1) ? 1 : 0) : -1;
        in.ngram_can_map = ng8 || env_int("FLASH_NGRAM_HMM", 0);  // (staged rows need a quantized table; BF16 only through HMM)
        in.arch_def = 48e9;
        in.pref_def = 8e9;
        if (env_set("FLASH_KV_ARCHIVE_GB")) in.arch_user = std::max(0.0, env_double("FLASH_KV_ARCHIVE_GB", 48.0)) * 1e9;
        if (env_set("FLASH_PREFIX_GB")) in.pref_user = std::max(0.0, env_double("FLASH_PREFIX_GB", 8.0)) * 1e9;
        in.arch_env = "FLASH_KV_ARCHIVE_GB";
        in.pref_env = "FLASH_PREFIX_GB";
        // [qwen4-replica] QE_REPLICA_SHARE=N (set by the router for each of its N workers): this engine plans 1/N of the
        // machine (the reserve and the shared n-gram table counted once) and 1/N of the DEFAULT archive / prefix budgets
        // (review M14: N full plans over-committed); a user's FLASH_KV_ARCHIVE_GB / FLASH_PREFIX_GB is per replica (issue #72)
        if (const int share = env_int("QE_REPLICA_SHARE", 1); share > 1) {
            const double tot = hb::eff_total(in), res = in.reserve >= 0 ? in.reserve : hb::default_reserve(tot);
            const double shared = env_int("FLASH_NGRAM_FD", -1) >= 0 ? in.ngram : 0.0;
            in.reserve = res;
            in.total = res + shared + std::max(0.0, tot - res - shared) / share;
            in.avail = shared + std::max(0.0, hb::eff_avail(in) - shared) / share;  // (the cgroup's room folded in first)
            in.cg_limit = 0;
            in.arch_def /= share;
            in.pref_def /= share;
            fprintf(stderr, "[qflash] replica r%d of %d: host RAM plan over %.1f GB of %.1f GB (reserve%s once), default archive / "
                    "prefix budgets / %d (FLASH_KV_ARCHIVE_GB / FLASH_PREFIX_GB: per replica)\n", env_int("QE_REPLICA_ID", 0), share,
                    in.total / 1e9, tot / 1e9, shared > 0 ? " and the shared n-gram table" : "", share);
        }
        set_kv_ram_plan(-1);  // (a second engine in the process starts from the request again, review L6)
        set_kv_worst_nq(0);   // (same for the pipeline pool clamp)
        if (kv_ram_mode()) {  // the KV pool in host RAM, pinned at start (club-3090 #1966: it was not in the plan)
            const double w = (double)e->ctx, seats = (double)std::clamp(max_seqs_env(), 1, kMaxSlots);
            in.kv_tok = kv_ram_tok_bytes();
            in.kv_want = std::max(w, (double)kv_ram_tokens()) * kv_ram_tok_bytes();
            in.kv_seats = seats * w * kv_ram_tok_bytes();
            in.kv_one = w * kv_ram_tok_bytes();
        }
        double waited = 0;
        static std::vector<int> hb_devs;  // (busy(): a previous server alive on our cards, review N-L2)
        hb_devs = e->devs;
        e->hb = hb::plan_wait(in, [] { return (double)qe_hostmem::available(true); }, env_double("QE_RAM_WAIT_S", 20.0), &waited,
                              [] { return qe_gpu_others::big_holder(hb_devs.data(), (int)hb_devs.size()); });
        if (waited > 0)
            fprintf(stderr, "[qflash] host RAM plan: MemAvailable was short at start; waited %.0f s for it (QE_RAM_WAIT_S), now "
                    "%.1f GB\n", waited, in.avail / 1e9);
        e->ng_pinned = e->hb.ngram_pinned;
        if (in.kv_want > 0) set_kv_ram_plan((long long)(e->hb.kv / kv_ram_tok_bytes() + 0.5));
        for (auto& w : e->hb.warn) fprintf(stderr, "[qflash] host RAM plan: warning: %s\n", w.c_str());
#ifdef QE_Q35
        {  // [disk-tier-r0] expert tiers: the RAM tier the host can pin for the cold experts (disk_tier.h), before the load
            qe_disktier::In& t = e->dt_in;
            t.total = in.total;
            t.avail = in.avail;
            t.cg_limit = in.cg_limit;
            t.cg_anon = in.cg_anon;
            // [disk-tier-r01fix] (review L2) the reserve host_budget.h used (the whole host's, also after the replica step)
            // and the base sized from the real host's total, not a replica's share
            if (env_set("QE_HOST_RESERVE_GB") || env_int("QE_REPLICA_SHARE", 1) > 1) t.reserve = in.reserve;
            if (env_set("QE_HOST_BASE_GB")) t.base = in.base;
            else if (env_int("QE_REPLICA_SHARE", 1) > 1) t.base = qe_disktier::scaled_base((double)qe_hostmem::total());
            t.pin_cap = in.pin_cap;
            t.fixed = in.fixed;
            t.pinned_other = e->hb.kv;  // (review M3: the FLASH_KV=ram pool pinned at start)
            t.ngram = in.ngram;
            t.ngram_pinned = e->hb.ngram_pinned;
            // [disk-tier-r45fix] (review M2) the disk tier's n-gram row cache (table not pinned), before the RAM tier is sized
            if (env_int("FLASH_NGRAM_ROWCACHE", 1) != 0)
                t.ngram_rowcache = qe_disktier::ngram_rowcache_bytes((size_t)std::max(0, env_int("FLASH_NGRAM_ROWCACHE_MB", 512)) << 20, e->ht.ngrb);
            t.unit = (double)NGRP * (double)GRP_BYTES;
            // (review L1) the MTP block's experts stay on the device and push as many trunk experts to the host
            const bool mtp_e = e->mst.has("mtp.layers.0.mlp.experts.gate_up_proj.weight_packed");
            t.cold = std::min(40.0 * NE * t.unit, in.experts + (mtp_e ? (double)NE * t.unit : 0.0));
            // the floor (review M1): disk_tier.h floor_experts, rows = every slot's verify rows (MTP k = 2: 3 rows)
            t.floor = (double)qe_disktier::floor_experts(NE, TOPK, 3LL * std::clamp(max_seqs_env(), 1, kMaxSlots)) * t.unit;
            if (env_set("FLASH_DISK_RAM_GB")) t.ram_cap = std::max(0.0, env_double("FLASH_DISK_RAM_GB", 0.0)) * 1e9;
            const qe_disktier::Out o = qe_disktier::plan(t);
            fprintf(stderr, "[qflash] expert tiers (plan before the load): ~%lld routed experts host-backed (estimate, 40 trunk layers%s); "
                    "%s -> %lld in RAM, %lld on disk\n", o.n_cold, mtp_e ? " + the MTP block's VRAM" : "", qe_disktier::probe(t, o).c_str(),
                    o.n_ram, o.n_disk);
            qe_disktier::In tu = t;  // ([disk-tier-r3] the engine sizes its RAM tier from this plan, the cold experts unbounded:
            tu.cold = 1e15;          // the real count is known only after the expert budget)
            disk_tier_config().plan_tier = qe_disktier::plan(tu).tier;
            disk_tier_config().plan_floor = t.floor;
        }
#endif
    }
    // n-gram table pinned + mapped (device-side gather in the speculative step; host gathers of prompt rows read the
    // pinned copy too: the file pages may be evicted): copied in the background while the workers load the weights.
    // Not pinned (host-RAM plan or FLASH_NGRAM_PIN=0): read from the file mapping, rows staged by a host thread
    std::vector<const char*> ng_host(128);
    // NUMA (several nodes): the n-gram table interleaved over the GPUs' nodes, cold experts on each GPU's node
    std::vector<int> ng_nodes;
    if (numa_nodes() > 1) {
        std::string nl;
        for (int d : e->devs) {
            const int nd = gpu_numa_node(d);
            nl += (nl.empty() ? "" : ", ") + std::string("GPU") + std::to_string(d) + " node " + std::to_string(nd);
            if (nd >= 0 && std::find(ng_nodes.begin(), ng_nodes.end(), nd) == ng_nodes.end()) ng_nodes.push_back(nd);
        }
        if (ng_nodes.empty()) ng_nodes = {-1};  // no GPU's node known: numa_place interleaves over all nodes
        fprintf(stderr, "[qflash] NUMA: %s; cold experts on each GPU's node, n-gram table %s\n", nl.c_str(),
                ng_nodes[0] < 0 ? "interleaved over all nodes (GPU nodes unknown)"
                : ng_nodes.size() > 1 ? "interleaved over the GPUs' nodes" : "on the GPUs' node");
    }
    double ng_secs = 0;
    size_t ng_bytes = 0;
    std::promise<void> ng_prom;
    std::shared_future<void> ng_done = ng_prom.get_future().share();
    std::string ng_err;  // (the pinning thread's own failure: recorded, never rethrown across the thread; it surfaces after the join)
    std::thread ng_th([&] {
        try {
        const double a = secs();
        uintptr_t lo = ~(uintptr_t)0, hi = 0;
        auto tens = [&](int i) -> const TensorInfo& {
            const std::string pe = "model.language_model.layers.1.ple.ple_embedding.";
            return e->st.get(pe + ngram_tensor(ngf, i));
        };
        for (int i = 0; i < 128; i++) {
            const TensorInfo& t = tens(i);
            lo = std::min(lo, (uintptr_t)t.data);
            hi = std::max(hi, (uintptr_t)t.data + t.nbytes);
        }
        size_t foff = 0;
        const std::string fpath = e->st.file_of((const void*)lo, &foff);
        // FLASH_NGRAM_PIN=0: the table stays in the file mapping (pageable, read from the page cache / disk on demand):
        // the GPU gathers read it through HMM (pageable memory access, open kernel modules), no host RAM is pinned
        // (the plan decided on the machine's size; at pinning time the host must really have the room, next to the larger of
        // the margin and the experts still to pin: else the mapped mode, instead of the OOM killer or the pins' guard stopping
        // a load that can run)
        bool pinned = e->ng_pinned;
        // [qwen4-replica] FLASH_NGRAM_FD=<fd> (set by the replica router): the pinned table is the router's memfd, one copy
        // for every replica process; it needs no new host RAM here
        int ng_fd = (ng8 && !fpath.empty()) ? env_int("FLASH_NGRAM_FD", -1) : -1;
        if (ng_fd >= 0 && !pinned) {  // (the host plan chose the page cache: the replicas read the same file pages anyway)
            fprintf(stderr, "[qflash] FLASH_NGRAM_FD: the host RAM plan keeps the n-gram table in the page cache; not shared\n");
            ng_fd = -1;
        }
        const bool shm_have = ng_fd >= 0;
        // (FLASH_KV=ram: + the pool's floor, one window; it is pinned after the table, and shrinks before the table goes)
        const size_t ng_next = std::max<size_t>(qe_hostmem::margin(), (size_t)e->hb_in.experts) + (size_t)std::max(0.0, e->hb_in.kv_one);
        if (pinned && !shm_have && qe_hostmem::available(true) < (hi - lo) + ng_next + ((size_t)2 << 30) && e->hb_in.ngram_can_map) {
            fprintf(stderr, "[qflash] host RAM: MemAvailable %.1f GB at pinning time is short for the %.1f GB n-gram table "
                    "(+ %.1f GB for the experts or the margin, and a KV pool in RAM of one window): read from the page cache instead\n", qe_hostmem::available() / 1e9,
                    (hi - lo) / 1e9, ng_next / 1e9);
            pinned = false;
            e->ng_pinned = false;
        }
        if (!pinned) {
            // (the staged rows need no HMM: only FLASH_NGRAM_HMM=1, where the GPU reads the mapping itself)
            int pma = 0;
            CUDA_CHECK(cudaDeviceGetAttribute(&pma, cudaDevAttrPageableMemoryAccess, e->devs[0]));
            CHECK(pma || !env_int("FLASH_NGRAM_HMM", 0),
                  "FLASH_NGRAM_HMM=1 needs GPU access to pageable host memory (HMM, NVIDIA open kernel modules)");
            // row reads are random: no read-around on faults (with part of the file cached the kernel keeps
            // read-around on and each 162-byte row miss reads 128 KB: 48 GB read in a 4-minute run)
            if (env_int("FLASH_NGRAM_RANDOM", 1))
                madvise((void*)(lo & ~(uintptr_t)4095), hi - (lo & ~(uintptr_t)4095), MADV_RANDOM);
        }
        if (!pinned) ng_fd = -1;
        char* pin = (pinned && ng_fd >= 0) ? pin_host_memfd(ng_fd, fpath, foff, hi - lo) : nullptr;
        const bool ng_shared = pin != nullptr;
        if (!pin)
            pin = !pinned ? (char*)lo
                  : fpath.empty() ? pin_host((const void*)lo, hi - lo, 32, true, ng_nodes)
                                  : pin_host_file(fpath, foff, hi - lo, (const void*)lo, 32, ng_nodes);
        e->ng_map.assign(128, nullptr);
        for (int i = 0; i < 128; i++) e->ng_map[i] = (const char*)tens(i).data;  // (the file mapping: stage 5's page-cache path)
        if (pinned && ng8 && !ng_shared) {  // (a shared table is never given back: the other replicas read it)
            e->ng_pin = pin;
            e->ng_pin_bytes = hi - lo;
        }
        for (int i = 0; i < 128; i++) {
            const char* h = pin + ((uintptr_t)tens(i).data - lo);
            void* dp = (void*)h;
            if (pinned) CUDA_CHECK(cudaHostGetDevicePointer(&dp, (void*)h, 0));
            if (ng8) e->ngd.q8[i] = (const uint8_t*)dp;
            else e->ngd.shard[i] = (const bf16*)dp;
            ng_host[i] = h;
        }
        e->ngd.is8 = ng8;
        e->ngd.fmt = ngf;
        ng_bytes = hi - lo;
        ng_secs = secs() - a;
        ng_prom.set_value();
        } catch (const std::exception& ex) { ng_err = ex.what(); ng_prom.set_exception(std::current_exception()); }  // (no rethrow:
        catch (...) { ng_err = "unknown error"; ng_prom.set_exception(std::current_exception()); }  // in a std::thread it would terminate
    });
    // From here until the successful return the engine is being built and every leave path must not strand
    // the threads it already started: the n-gram table thread fills e->ngd, the rank pool runs jobs, the
    // monitor watches the jobs. A thread-creation failure (EAGAIN on emplace_back) throws through
    // qe_create_body in the middle of that, so the teardown runs from a guard, not from each catch.
    struct StartGuard {
        FE* e; std::thread* ng; bool ok = false;
        ~StartGuard() {
            if (ok) return;
            e->quit.store(true);
            e->bump_go();  // wakes the sleeping rank workers (they see quit before they take a job)
            for (auto& t : e->pool) if (t.joinable()) t.join();
            if (e->mon.joinable()) e->mon.join();
            if (ng->joinable()) ng->join();  // (the n-gram pinning thread is a std::thread on this base: join it, the future alone would leave it joinable; the body already joined it once its tables were filled, a second join would throw from here and strand the engine)
            for (Worker* w : e->W) if (w) w->dt_stop();  // (main's normal stop, the one qe_destroy uses: drains the streams, stops the n-gram staging thread, frees the disk tier; idempotent)
            if (e->pph)
                for (Worker* w : e->pph->S) if (w) w->dt_stop();
            delete e;
        }
    } ng_guard{e, &ng_th};
    // (4 cards: for TP4 asked for, and for auto where the driver reports peer access: the pick reads the data check. Without
    // that, forced mode B on 4 and mode B on more cards: the stages make their own 1-card comms; PP x TP: the groups theirs)
    const bool comm_built = flash_pp::comm_wanted(e->ng, par, pptp, e->ng == 4 && !forced && driver_peer_all(e->devs));
    // (FLASH_TEST_TP4_WINDOW=err|stall, test only: the same on fewer cards, with a CUDA error or a stall in the window)
    const char* t4w = env_str("FLASH_TEST_TP4_WINDOW");
    // the new data check on 4 cards must not stop a box that runs in pp: a CUDA error here restarts in pp, and so does a stall,
    // after the engine's job timeout (FLASH_RUN_TIMEOUT_S; 0 turns that off). KV in RAM has no pp to go to.
    const bool p4window = comm_built && !forced && !kv_ram_mode() && (e->ng == 4 || t4w);
    std::shared_ptr<std::atomic<bool>> p4done = std::make_shared<std::atomic<bool>>(false);
    if (p4window) {
        qe_set_load_oom_fallback(restart_in_pp, true);
        const double tmo = env_double("FLASH_RUN_TIMEOUT_S", 120.0);
        if (tmo > 0)
            std::thread([p4done, tmo, t4w] {
                const double lim = t4w && !strcmp(t4w, "stall") ? 5.0 : tmo;
                for (double t = 0; t < lim && !p4done->load(); t += 0.25) std::this_thread::sleep_for(std::chrono::milliseconds(250));
                if (p4done->load()) return;
                fprintf(stderr, "[qflash] FLASH_PAR=auto: the peer access check did not finish in %.0f s\n", lim);
                restart_in_pp();
            }).detach();
    }
    if (comm_built) {
        e->comm = comm_create(e->ng, ARU_MAX * H, H);
        comm_enable_p2p(e->comm, e->devs.data());
        e->comm.dcal_want = true;  // decode collectives: timed on real decode steps at the end of qe_create (decode_calibrate)
        e->comm.pp_stages = par == flash_pp::Par::PP;  // (log text; auto picks below and says so there)
        if (p4window && t4w && !strcmp(t4w, "err")) CUDA_CHECK(cudaErrorUnknown);
        if (p4window && t4w && !strcmp(t4w, "stall")) for (;;) sleep(1);
        comm_select_path(e->comm, e->devs.data(), "FLASH_COMM", true);  // probe + prefill transfer path (before the workers)
    }
    if (p4window) {
        p4done->store(true);
        qe_set_load_oom_fallback(nullptr);
    }
    {  // the host -> card link (expert staging): sizes the prefill batches on slow links (flash.h probe_host_link)
        const double g = probe_host_link(e->devs);
        set_host_link_gbps(g);
        fprintf(stderr, "[flash] host -> card link: %.1f GB/s (slowest card%s)\n", g, env_int("FLASH_TEST_LINK_HOST", 0) ? ", emulated" : "");
    }
    // per-card calibration (heterogeneous cards: the pipeline split and the pick; FLASH_TEST_SLOW_CARD slows a card first)
    std::string cal_line;
    if (env_int("FLASH_CARD_CAL", 1)) {
        cal_line = pp_calibrate(e->devs);
        fprintf(stderr, "[qflash] cards: %s\n", cal_line.c_str());
    }
    {  // FLASH_PAR=auto: TP or mode B for this run (pp_plan.h pick_par: probes + per-request cost model at c = 4 and 8)
        flash_pp::PickIn in;
        in.cards = pp_cards();
        in.n = e->ng;
        // (without peer access every TP exchange goes through pinned host memory, whatever comm.xfer says: QE_P2P=0
        // or no P2P leaves xfer at its P2P default)
        in.tp_path = e->ng <= kMaxTp ? (e->comm.p2p ? e->comm.xfer : 2) : 0;
        bool p2p = e->ng <= kMaxTp && e->comm.p2p;
        for (int a = 0; a < e->ng && p2p; a++)
            for (int b = 0; b < e->ng; b++) {
                int ok = 0;
                if (a != b && (cudaDeviceCanAccessPeer(&ok, e->devs[a], e->devs[b]) != cudaSuccess || !ok)) p2p = false;
            }
        (void)cudaGetLastError();
        // (no card-wide comm in this run, forced mode B on 4+ cards: what the driver says, not "no"; #12)
        if (!comm_built && !pptp) p2p = driver_peer_all(e->devs);
        in.p2p = p2p;
        in.h2d = host_link_gbps() > 0 ? host_link_gbps() * 1e9 : 24.8e9;
        double vram = 1e30;
        for (int i = 0; i < e->ng; i++) {  // ([q4-two-small-r1fix] review N1: FLASH_TEST_VRAM_GB as in the small-mode rule)
            cudaDeviceProp pr;
            if (cudaGetDeviceProperties(&pr, e->devs[i]) == cudaSuccess) vram = std::min(vram, vram_total_for_mode((double)pr.totalGlobalMem, i));
        }
        (void)cudaGetLastError();
        in.vram = vram < 1e30 ? vram : 24e9;
        in.tp_x_ms_tok = env_double("FLASH_PAR_TP_XMS", -1.0);
        in.tp_x_ms_step = env_double("FLASH_PAR_TP_XSTEP", -1.0);
        in.P = env_ll("FLASH_PAR_AUTO_P", 8192);
        in.D = env_int("FLASH_PAR_AUTO_D", 512);
        in.margin = env_double("FLASH_PAR_MARGIN", 0.10);
        in.rounds = std::max(1, env_int("FLASH_PPB_ROUNDS", 4));
        in.persist = env_int("FLASH_PPB_PERSIST", 1) != 0;
        {  // the mix's concurrencies: 1, 4, 8 capped at the sequences this server runs at once (FLASH_PAR_AUTO_C=a,b,..)
            std::vector<int> cs;
            if (const char* v = env_str("FLASH_PAR_AUTO_C"))
                for (const char* q = v; *q;) { const int c = atoi(q); if (c > 0) cs.push_back(c); while (*q && *q != ',') q++; if (*q) q++; }
            if (cs.empty()) cs = {1, 4, 8};
            const int ms = std::clamp(max_seqs_env(), 1, kMaxSlots);  // (the slots: Worker::num_slots, created later, at most kMaxSlots)
            for (int& c : cs) c = std::min(c, ms);
            std::sort(cs.begin(), cs.end());
            cs.erase(std::unique(cs.begin(), cs.end()), cs.end());
            in.cs = cs;
        }
        if (!forced && e->ng == kMaxTp) {
            in.verified = !comm_built || e->comm.p2p_verified;  // (no comm: no peer access, pick_par says that first)
            if (!kv_ram_mode() && comm_built) {  // (the requested context: the fit below would shrink it, mode B keeps it)
                const double need = flash_pp::tp_fixed_need(e->ng, std::clamp(max_seqs_env(), 1, kMaxSlots), e->ctx);
                int dm = 0;
                in.tp_fits = need <= wait_free_vram(e->devs, need, &dm);
            }
        }
        const flash_pp::PickOut po = flash_pp::pick_par(in);
        // ([q4-d3off-kvgrow] FLASH_PAR_FALLBACK=d3off: the first start ended with D3 off and its VRAM idle, restart_self)
        const char* fb = env_str("FLASH_PAR_FALLBACK");
        const bool fb_d3 = fb && !strcmp(fb, "d3off");
        std::string why = fb_d3 ? "D3 ended off at the first start with its VRAM idle: restarted in plain TP2, the KV pool takes that memory"
                          : fb && *fb ? "auto: tp could not start on these cards, restarted in pp"
                          : forced && user_par ? std::string("forced by FLASH_PAR=") + (pptp ? "pptp" : flash_pp::par_name(par))
                          // ([q4-two-small-r1fix] review L2: a mode the 2-card defaults set (D3 off by the card size, INT6, long
                          // context) is not the user's FLASH_PAR; the reason follows from par_note)
                          : forced ? std::string("auto")
                          : "auto: " + po.why;
        if (!forced) {
            par = po.par;
            // (more than 3 cards: no fallback to TP without peer access, review pp M1. KV in RAM refused the start above unless
            // the driver reported peer access; steering vectors are dropped below, as with FLASH_PAR=pp)
            if (par == flash_pp::Par::PP && kv_ram_mode()) {
                if (e->ng > 3 && !(in.p2p && in.verified)) {  // (the data check took peer access away, or did not run; the load threads run: a plain stop)
                    fprintf(stderr, "qflash: FLASH_KV=ram is not supported by the pipeline stages, and on 4 cards without verified peer "
                            "access the parallel mode is pp (pipeline stages): not started (use FLASH_KV=vram, or FLASH_PAR=tp)\n");
                    fflush(stderr);
                    qe_log::drain();
                    _exit(3);
                }
                par = flash_pp::Par::TP;
                why = "auto: FLASH_KV=ram needs TP";
            }
            if (par == flash_pp::Par::PP && !e->steer.empty() && e->ng <= 3) { par = flash_pp::Par::TP; why = "auto: steering vectors need TP"; }
            if (flash_pp::small_par_override(par, e->small) != par) { par = flash_pp::Par::TP; why = "auto: two small cards run TP2 in small-VRAM mode"; }  // [q4-two-small-r1]
            if (par == flash_pp::Par::TP && e->ng > kMaxTp) {
                fprintf(stderr, "qflash: TP runs on 2 to %d GPUs (%d given)\n", kMaxTp, e->ng);
                return nullptr;  // (the start guard joins the threads and releases the engine)
            }
            // (test only: the same on fewer cards, with one of the test hooks of these stops)
            const bool t_arm = !kv_ram_mode() && par == flash_pp::Par::TP && (env_int("FLASH_TEST_TP_LOAD_OOM", 0) || env_int("FLASH_TEST_TP_RAM_STOP", 0) || env_int("FLASH_TEST_TP_CTX_STOP", 0));
            if (flash_pp::restart_armed(e->ng, forced, kv_ram_mode(), par) || t_arm) qe_set_load_oom_fallback(restart_in_pp);
            // (FLASH_TEST_PICK_PP=1, test only: the next lines on fewer cards; the pick lands on pp after the comm was built)
            const bool t_pp = env_int("FLASH_TEST_PICK_PP", 0) != 0;
            if (t_pp) par = flash_pp::Par::PP;
            // (mode B on 4 cards after all: as on a box that never opened them. The stages have their own comms, so this one's
            // peer buffers leave the VRAM, and peer access closes: the stages open their neighbours and check them)
            if (par == flash_pp::Par::PP && (e->ng > 3 || t_pp) && comm_built) {
                comm_free_p2p(e->comm, e->devs.data());
                for (int a : e->devs) {
                    (void)cudaSetDevice(a);
                    for (int b : e->devs)
                        if (a != b) (void)cudaDeviceDisablePeerAccess(b);
                }
                (void)cudaGetLastError();
                (void)cudaSetDevice(e->devs[0]);
                fprintf(stderr, "[comm] decode collectives: none across cards, no calibration (pipeline mode B: its stages do not use the TP collectives)\n");
            }
        }
        if (!par_note.empty()) why += "; " + par_note;
        if (po.uneven && !forced && !cal_line.empty())  // (review pp M2: a pick decided by the calibration shows its numbers)
            fprintf(stderr, "[qflash] the cards count as uneven for the mode pick: %s\n", cal_line.c_str());
        char est[640] = "";
        if (!po.tp_req.empty()) {
            int k = snprintf(est, sizeof est, "; model per request (%lldK-token prompt, %d-token reply): prefill TP %.2f s / B %.2f s", in.P / 1024,
                             in.D, po.tp_pf_s, po.pp_pf_s);
            for (size_t i = 0; i < in.cs.size() && k > 0 && k < (int)sizeof est; i++)
                k += snprintf(est + k, sizeof est - k, ", c=%d TP %.2f s (%.0f tok/s) / B %.2f s (%.0f tok/s)", in.cs[i], po.tp_req[i], po.tp_agg[i],
                              po.pp_req[i], po.pp_agg[i]);
        }
        static const char* const kPath[3] = {"P2P", "copy engine", "host-staged"};
        // (what is known here. The prefill path: comm.xfer. Decode's: timed at the end of qe_create, printed there as well)
        std::string paths;
        const bool stages = par == flash_pp::Par::PP;
        if (pptp) paths = "TP exchanges per group";
        else if (!comm_built) paths = "TP exchanges not probed in this mode, decode collectives none across cards";
        else {
            paths = std::string(stages ? "TP prefill exchanges (not used in this mode) would be " : "TP prefill exchanges ") + kPath[std::clamp(in.tp_path, 0, 2)] + ", decode collectives ";
            paths += stages ? "none across cards" : !e->comm.p2p ? "pinned host memory" : e->comm.dcal ? "timed at the end of the start-up"
                     : e->comm.dxfer == kXferHost ? "pinned host memory" : "P2P SM stores";
        }
        char xm[80] = "";  // (the TP exchange model's inputs: from the probed path, so none without a probe)
        // (decode timed at the end of the start-up: no model figure here, the measured line comes then; issue #22)
        const bool dtimed = !pptp && comm_built && !stages && e->comm.p2p && e->comm.dcal;
        if ((comm_built || pptp) && !dtimed) snprintf(xm, sizeof xm, " (model: +%.3f ms/token, +%.1f ms/step)", po.x_ms_tok, po.x_ms_step);
        fprintf(stderr, "[qflash] parallel mode: %s (%s); probe: %d cards, peer access %s, %s%s, "
                "host link %.1f GB/s%s\n", flash_pp::par_name(par), why.c_str(), e->ng,
                pptp ? "per group" : !in.p2p ? "no" : !comm_built ? "yes (driver; the stage hops check their pairs)" : !in.verified ? "yes (not verified)" : "yes",  // (PP x TP: no card-wide probe, the stage lines below say)
                paths.c_str(), xm, in.h2d / 1e9, est);
        if (par == flash_pp::Par::PP && !forced && comm_built)  // (auto: the [comm] lines above were printed before this pick)
            fprintf(stderr, "[comm] the prefill transfers above are the TP path: the pipeline stages have no per-layer exchanges\n");
        for (char& ch : why) if (ch == '"' || ch == '\\' || (unsigned char)ch < 0x20) ch = '\'';  // (JSON below: review server F9)
        char js[1400];
        snprintf(js, sizeof js, "{\"mode\": \"%s\", \"forced\": %s, \"why\": \"%s\", \"cards\": %d, \"peer_access\": %s, \"tp_exchange_path\": \"%s\", "
                 "\"host_link_gbps\": %.1f, \"model\": {\"prompt\": %lld, \"reply\": %d, \"tp_prefill_s\": %.3f, \"pp_prefill_s\": %.3f}}",
                 flash_pp::par_name(par), forced ? "true" : "false", why.c_str(), e->ng, in.p2p ? "true" : "false",
                 !comm_built && !pptp ? "not probed" : kPath[std::clamp(in.tp_path, 0, 2)],
                 in.h2d / 1e9, in.P, in.D, po.tp_pf_s, po.pp_pf_s);
        e->par_json = js;
        if (!cal_line.empty()) {  // (the per-card speeds; the split is added when the stages exist)
            std::string q = cal_line;
            for (char& ch : q) if (ch == '"') ch = '\'';
            e->par_json = e->par_json.substr(0, e->par_json.size() - 1) + ", \"cards\": \"" + q + "\", \"uneven\": " +
                          (po.uneven ? "true" : "false") + "}";
        }
        if (par == flash_pp::Par::PP && !e->steer.empty()) {
            fprintf(stderr, "qflash: FLASH_PAR=pp: steering vectors are not supported by the pipeline stages: not loaded (requests "
                    "asking for steering are refused)\n");
            for (auto& x : e->steer) steer_drop(x.file, "FLASH_PAR=pp: steering vectors are not supported by the pipeline stages");
            e->steer.clear();
            e->steer_def = -1;
            e->steer_json = steer_info_json(e->steer, e->steer_def);
            qe_set_steering_ex(e, -1, 1.f, -1, -1, -1);
        }
        // (variables, not setenv: the n-gram thread is running, issue #11)
        if (par == flash_pp::Par::PP && env_set("QE_P2P") && !env_int("QE_P2P", 1))
            pp_set_no_p2p();  // (QE_P2P=0: the stages' hop through pinned host memory too)
        if (par == flash_pp::Par::PP)  // (the micro-batch planner's host link)
            pp_set_h2d_probe(in.h2d / 1e9);
        if (par == flash_pp::Par::PP && !env_int("FLASH_PP_LOOKUP", 0) && env_int("FLASH_LOOKUP", 1) && !g_lookup_off.load()) {
            g_lookup_off.store(true);  // (device lookup drafts: not on the stages)
            fprintf(stderr, "[qflash] FLASH_PAR=pp: lookup drafts off (not supported by the pipeline stages)\n");
        }
    }
    if (e->ng <= kMaxTp && par != flash_pp::Par::PP) e->plans = make_plan(e->ng, wts);
    std::vector<int> draft_ids;
    if (FILE* f = fopen((model + "/token_rank.bin").c_str(), "rb")) {
        draft_ids.resize(65536);
        draft_ids.resize(fread(draft_ids.data(), 4, 65536, f));
        fclose(f);
    }
    std::vector<std::vector<int>> cold;
    const std::string cf = env_str("FLASH_COLD") ? env_str("FLASH_COLD") : model + "/cold_experts.json";
    if (FILE* f = fopen(cf.c_str(), "r")) {
        std::string js;
        char buf[65536];
        size_t n;
        while ((n = fread(buf, 1, sizeof(buf), f)) > 0) js.append(buf, n);
        fclose(f);
        Json j = Json::parse(js);
        for (auto& l : j["layers"].arr) {
            std::vector<int> v;
            for (auto& x : l.arr) v.push_back((int)x.i());
            cold.push_back(v);
        }
    }
    std::vector<float> prior;  // expert-cache seed: per-token routing probabilities [48][512] (tools/flash_expert_prior.py)
    {
        const std::string pf = env_str("FLASH_EC_PRIOR") ? env_str("FLASH_EC_PRIOR") : model + "/expert_prior.bin";
        if (FILE* f = fopen(pf.c_str(), "rb")) {
            prior.resize((size_t)LAYERS * NE);
            // [q35-rev-l3] the file must hold exactly LAYERS x NE floats (another model's prior: refused, with a note)
            if (fread(prior.data(), 4, prior.size(), f) != prior.size() || fgetc(f) != EOF) {
                fprintf(stderr, "[flash] %s: not %d x %d floats (another model's file?): no expert prior\n", pf.c_str(), LAYERS, NE);
                prior.clear();
            }
            fclose(f);
        }
    }
    {  // the archive's and pinned prefixes' host registrations after load: charged to the expert budget (issue #3)
        const double agb = e->arch_gb(), pgb = e->pref_gb();  // (host-RAM plan; the defaults: 48 + 8)
        double plan = agb > 0 && env_int("FLASH_ARCHIVE_PINNED", 1) ? (agb + std::max(0.0, pgb)) * 1e9 : 0.0;
        // at most what the host can pin now (MemAvailable above the host margin)
        plan = std::min(plan, std::max(0.0, (double)qe_hostmem::available(true) - (double)qe_hostmem::margin()));
        flash::set_host_reg_plan(plan);
#ifdef _WIN32
        if (plan > 0 && archive_early()) {  // [win-arch-early] the archive pinned before the load (sized by the plan before
                                            // the load; what the plan after it does not keep is given back there)
            const double t0 = secs();
            const size_t got = e->hpool.preload((size_t)plan, (size_t)std::max(16, env_int("FLASH_ARCHIVE_SLAB_MB", 128)) << 20);
            fprintf(stderr, "[qflash] archive pool (early, FLASH_ARCHIVE_EARLY): %.1f of %.1f GB pinned before the load (%.1f s)\n",
                    got / 1e9, plan / 1e9, secs() - t0);
        }
#endif
    }
    // the context the cards hold (TP, KV in VRAM): the fixed part per card (dense weights, recurrent state of the slots,
    // the KV pool for the context, buffers; experts can all be host-backed) grows with the context, so a card that is
    // too small for the requested one gets the largest that fits instead of a load abort; below the smallest: a clear
    // refusal (flash_pp::tp_fixed_need). FLASH_CTX_FIT=0: off (the request as given)
    // (mode A too: its TP ranks hold the same fixed part; mode B's stages are planned by pp_plan.h)
    bool ctx_fit = env_int("FLASH_CTX_FIT", 1) != 0;
#ifdef QE_Q35
    // [q4-i59] FLASH_CTX_FIT=0 keeps the request only when its part without experts fits (tp_fixed_real, Qwen4-calibrated):
    // else that load would end in an out-of-memory exit, so the fit runs anyway (less VRAM degrades, never crashes).
    // (QFN: its fit tp_fixed_need is that estimate already, so FLASH_CTX_FIT=0 stays a plain off-switch there)
    if (!ctx_fit && par != flash_pp::Par::PP && !kv_ram_mode()) {
        const int n = std::max(1, e->ng), S = std::clamp(max_seqs_env(), 1, kMaxSlots);
        const double real = flash_pp::tp_fixed_real(n, S, e->ctx);
        int dm = e->devs[0];
        const double fr = wait_free_vram(e->devs, real, &dm);
        if (real > fr) {
            fprintf(stderr, "[qflash] FLASH_CTX_FIT=0 ignored: the whole %d-token context needs about %.1f GB per card even with every "
                    "expert group in host RAM (KV, slot state, dense weights), GPU%d has %.1f GB free: the context is fitted instead "
                    "(next line)\n", e->ctx, real / 1e9, dm, fr / 1e9);
            ctx_fit = true;
        }
    }
#endif
    // ([small-fix] KV in host RAM on a small card: fitted too; the device K / V arrays of one context are its VRAM part as
    // in VRAM mode, plus the pool's indexer keys past it, flash_pp::small_need; the pool is capped to what fits, below)
    // ([q4-two-small-r1fix] review L1: two small cards too; the pool's VRAM keys are charged whole per card, an upper bound,
    // small_need. Before, two small cards with KV in RAM skipped the fit and loaded the requested context with every slot)
    const bool small_kvr = e->small && kv_ram_mode();
    flash::slot_lazy_flag().store(false);  // ([dyn-slots-r3fix] review L2: set only by the fit below; pp / pptp / KV in RAM: never)
    if (small_kvr) {
        const long long asked = std::max<long long>(e->ctx, kv_ram_tokens()), plan = kv_ram_plan();
        e->small_pool = plan >= 0 ? std::max<long long>(e->ctx, std::min(asked, plan)) : asked;
    }
    if (par != flash_pp::Par::PP && (!kv_ram_mode() || small_kvr) && ctx_fit) {
        const int n = std::max(1, e->ng), S = std::clamp(max_seqs_env(), 1, kMaxSlots);
        // [dyn-slots-r3] lazy slot memory: slots 2..S get their state block only on first use, from resident expert chunks, and
        // the fit charges one slot's block. Only where that buys context (the fit with every block falls short of what one block
        // allows: small cards): elsewhere every block is allocated at load as before, since lent blocks are expert-cache slots
        // that adapt, and the same bytes as static resident groups decode slower (12 GB, 16 slots: 2nd / 3rd request 163 / 155
        // vs 179 / 175 tok/s). FLASH_SLOT_LAZY=0: never, 2: always (where VMM allows)
        // ([dyn-slots-r3fix] review L2: the pipeline modes never go lazy, pptp included: it runs as pp from the parse on, and the
        // workers check their stage count too)
        const bool lazy_ok = flash::slot_lazy_planned(e->devs, par == flash_pp::Par::PP || pptp, S);
#ifdef _WIN32
        // ([dyn-slots-r3fix] Windows: lazy needs host-NUMA VMM chunks, a Linux driver feature: every block at load, as 2.0)
        if (S > 1 && env_int("FLASH_SLOT_LAZY", 1) != 0 && (e->small || env_int("FLASH_SLOT_LAZY", 1) == 2))
            fprintf(stderr, "[qflash] dynamic slots: lazy slot memory is off on Windows (it needs host-NUMA VMM memory, Linux only): every "
                            "slot's state block is allocated at load\n");
#endif
        // ([dyn-slots-r3fix] review M1: the start-up wait is against the full plan, every slot's block; both fits below use that
        // one free value)
        int Sf = S;
        // ([small-vram] one small card: the calibrated part without experts, tp_fixed_real)
        // ((review M2) + the platform margin, flash_pp::small_os_margin; FLASH_TEST_SMALL_UNDER_GB, test only: plans that much
        // less, to exercise the load-time retry)
        const double under = e->small ? std::max(0.0, env_double("FLASH_TEST_SMALL_UNDER_GB", 0.0)) * 1e9 : 0.0;
        if (under > 0) fprintf(stderr, "[qflash] FLASH_TEST_SMALL_UNDER_GB: the small-VRAM fit plans %.1f GB less (test only)\n", under / 1e9);
        // [q4-two-small-r2fix] (review M2) the load's margin (Worker::load_margin: FLASH_EC_MARGIN_MB of each rank, the host
        // registration of the archive plan, the graph room) above the one the calibration holds: planned here, so the load finds
        // its margin at the expert budget and a normal start never stops there for a retry (the largest over the ranks)
        e->small_extra = 0;
        if (e->small) {
            double mmax = 0;
            for (int r = 0; r < n; r++) mmax = std::max(mmax, flash::load_margin_total_mb(r));
            e->small_extra = flash_pp::small_margin_extra(mmax);
            if (e->small_extra > 0)
                fprintf(stderr, "[qflash] small-VRAM mode: the load keeps %.0f MB free per card (FLASH_EC_MARGIN_MB, the GPU mappings of "
                        "the host memory registered after load, graph room), %.0f MB more than the fit's calibrated margin: planned "
                        "before the load\n", mmax, e->small_extra / 1048576.0);
        }
        auto need = [&](long long c) {
            return e->small ? flash_pp::small_need(Sf, c, small_kvr ? flash_pp::small_kv_pool(S, c, e->small_pool) : 0, n) - under + e->small_extra
                            : flash_pp::tp_fixed_need(n, Sf, c, state16_env());
        };
        int dmin = e->devs[0];
        // (FLASH_TEST_TP_CTX_STOP=1, test only: the refusal below with the auto fallback armed)
        const double fmin = env_int("FLASH_TEST_TP_CTX_STOP", 0) && qe_load_oom_fallback_armed() ? 1e6 : wait_free_vram(e->devs, need(e->ctx), &dmin);
        const long long cmin = std::min<long long>(8192, e->ctx);
        // ((review M2) the planned margin never refuses a start that loads without it: at most what the lowest plan leaves; the
        // load's budget check then keeps what it can, as before)
        if (e->small_extra > 0) {
            const double x0 = e->small_extra;
            e->small_extra = 0;
            Sf = lazy_ok && S > 1 ? 1 : S;  // (the lowest plan: lazy slots charge one block; re-checked below when they are not picked)
            const double room = fmin - need(cmin);
            Sf = S;
            e->small_extra = std::clamp(room, 0.0, x0);
            if (e->small_extra < x0)
                fprintf(stderr, "[qflash] small-VRAM mode: only %.0f of the %.0f MB of extra margin fit even at %lld tokens: planned that much\n",
                        e->small_extra / 1048576.0, x0 / 1048576.0, cmin);
        }
        // (steps of 1/8: a small shortfall costs a little context, not half, L8)
        auto fit = [&](int sl) {
            Sf = sl;
            return flash_pp::ctx_fit(e->ctx, fmin, need);
        };
        long long c_full = fit(S);
        const long long c_lazy = lazy_ok && S > 1 ? fit(1) : c_full;
        // (small mode only: on a 16 GB card in normal mode it also bought context, 196,608 -> 262,144, but the blocks' bytes then
        // went to context instead of lent cache slots: #86 live cache slots 11,327 -> 8,690, decode -2.4 %, agent p90 0.86 -> 1.0 s;
        // small mode reaches 262,144 with every block on 12 / 16 GB, so only the 8 GB class changes there)
        const bool lazy = flash_pp::slot_lazy_pick(lazy_ok, S, c_full, c_lazy, e->small, env_int("FLASH_SLOT_LAZY", 1));  // (2: always, where it can)
        Sf = lazy ? 1 : S;
        flash::slot_lazy_flag().store(lazy);
        long long c = lazy ? c_lazy : c_full;
        if (!lazy && e->small_extra > 0 && need(c) > fmin) {  // ((review M2) every block at load: the extra margin only as far as it fits)
            e->small_extra = std::max(0.0, e->small_extra - (need(cmin) - fmin));
            c = c_full = fit(S);
            fprintf(stderr, "[qflash] small-VRAM mode: every slot's block at load: %.0f MB of extra margin planned\n", e->small_extra / 1048576.0);
        }
        if (lazy)
            fprintf(stderr, "[qflash] dynamic slots: lazy slot memory: context %lld instead of %lld (the fit charges 1 of %d slots' state; the "
                            "others are backed on first use; FLASH_SLOT_LAZY=0: all at load)\n", c_lazy, c_full, S);
        if (need(c) > fmin) {
            char adv[128] = "";  // ((review L7) the slot advice only when there is more than one slot)
            if (S > 1 && !lazy)  // ([dyn-slots-r3] lazy: the fit charges one slot already)
                snprintf(adv, sizeof adv, ", fewer slots (FLASH_MAX_SEQS=1 needs about %.1f GB)",
                         (e->small ? flash_pp::small_fixed(1, cmin, n) : 1.58e9 + 5.46e9 / n + flash_pp::tp_ctx_tok_bytes() * (double)cmin / n + 0.9e9) / 1e9);
            fprintf(stderr, "qflash: not enough GPU memory: GPU%d has %.1f GB free; %s on %d card%s with %d sequence slots needs "
                    "about %.1f GB per card even at a %lld-token context (dense weights, slot state, KV, buffers; the experts can all stay "
                    "in host memory). Use more cards%s, or cards with more memory\n",
                    dmin, fmin / 1e9, "the model", n, n > 1 ? "s" : "", S, need(c) / 1e9, cmin,
                    adv);
            fflush(stderr);
            qe_load_oom_fallback();  // (FLASH_PAR=auto on 4 cards picked tp: restart in pp)
            return nullptr;  // (the start guard joins the n-gram thread, stops what started and releases the engine)
        }
        if (c < e->ctx) {
            // [q4-i59] issue #59: the levers in the order to try them: fewer slots first (same speed, more context), then
            // FLASH_CTX_FIT=0 (the whole request; the expert groups that no longer fit are read from host RAM: slower decode).
            // [q4-i59 M1] the second lever from what that load really needs (tp_fixed_real: the fit's tp_fixed_need is
            // QFN's and already counts every expert as host-backed): the expert bytes that would be read from host RAM, or,
            // when even the part without experts does not fit, no such advice (that load would fail)
            std::string lev;
            char t[400];
            if (S > 1 && !lazy) {  // ([dyn-slots-r3] lazy: fewer slots buy no context)
                auto need1 = [&](long long x) {
                    return e->small ? flash_pp::small_need(1, x, small_kvr ? flash_pp::small_kv_pool(1, x, e->small_pool) : 0, n) - under +
                                          e->small_extra
                                    : flash_pp::tp_fixed_need(n, 1, x);
                };
                long long c1 = e->ctx;
                while (c1 > cmin && need1(c1) > fmin) c1 = std::max<long long>(cmin, (c1 - std::max<long long>(c1 / 8, 8192)) / 8192 * 8192);
                if (c1 >= e->ctx) snprintf(t, sizeof t, "1) FLASH_MAX_SEQS=1 (one conversation at a time) fits the whole %lld; ", (long long)e->ctx);
                else snprintf(t, sizeof t, "1) fewer slots: FLASH_MAX_SEQS=1 (one conversation at a time) fits %lld; ", c1);
                lev = t;
            }
            const double real = flash_pp::tp_fixed_real(n, S, e->ctx), ex = flash_pp::tp_routed_expert_bytes(n);
            if (real < fmin) {
                const double host = std::clamp(ex - (fmin - real), 0.0, ex);
                snprintf(t, sizeof t, "%sFLASH_CTX_FIT=0 serves the whole %lld with about %.1f of the %.1f GB of expert groups per card "
                         "read from host RAM instead (estimate; slower decode, more host RAM)", S > 1 ? "2) " : "", (long long)e->ctx,
                         host / 1e9, ex / 1e9);
            } else {
                snprintf(t, sizeof t, "%sFLASH_CTX_FIT=0 does not help here: the whole %lld needs about %.1f GB per card even with every "
                         "expert group in host RAM (KV, slot state, dense weights), more than the %.1f GB free: that load would run out "
                         "of memory", S > 1 ? "(" : "", (long long)e->ctx, real / 1e9, fmin / 1e9);
                if (S > 1) strncat(t, ")", sizeof t - strlen(t) - 1);
            }
            lev += t;
            fprintf(stderr, "[qflash] context %lld -> %lld tokens to fit the cards' memory (GPU%d %.1f GB free; the fit plans about %.1f GB "
                    "per card at %lld with %d slots, %.1f GB at %lld). For more context: %s; --max-ctx sets a context directly\n",
                    (long long)e->ctx, c, dmin, fmin / 1e9, need(e->ctx) / 1e9, (long long)e->ctx, S, need(c) / 1e9, c, lev.c_str());
            e->ctx = (int)c;
        }
        if (small_kvr) {  // [small-fix] the pool: what the VRAM left at this context holds of its keys, at most the pool asked for
            const double left = std::max(0.0, fmin - need(e->ctx));
            const long long p0 = flash_pp::small_kv_pool(S, e->ctx, e->small_pool);
            // ([q4-two-small-r2] each card holds 1 / n of the pool's keys, flash_pp::small_need)
            const long long p = flash_pp::small_kv_pool_cap(e->small_pool, p0, left, n);
            if (p < e->small_pool) {
                fprintf(stderr, "[qflash] small-VRAM mode, KV in host RAM: pool %lld -> %lld tokens (all conversations together; its "
                        "indexer keys stay in VRAM, %.0f B per token: %.2f GB%s)\n", e->small_pool, p, flash_pp::kv_ram_idx_tok(),
                        p * flash_pp::kv_ram_idx_tok() / n / 1e9, n > 1 ? " per card" : "");
                e->small_pool = p;
                set_kv_ram_plan(p);
            }
        }
    }
#ifdef QE_Q35
    // [small-fix] (was a re-exec of the process, Linux only) a load-time out of memory in small mode: the load thread's
    // allocations throw (Worker::set_load_oom_throw, below) and the worker loads again one fit step lower in this process;
    // an out-of-memory CUDA_CHECK on that thread throws the same way (this fallback); on any other thread it is the clean
    // exit 3 of a refused start (no abort)
    // ([q4-two-small-r1fix] review H1: two cards too; the ranks agree on the retry in the load threads, SmallTpGate)
    if (e->small && !qe_load_oom_fallback_armed())
        qe_set_load_oom_fallback([] {
            // ((review L6) an out-of-memory CUDA_CHECK does not say whether it was a device or a pinned-host allocation: under
            // 1 GiB of the card free it is the card's (a lower fit helps); with more free, host memory (reloading would not))
            size_t f = 0, t = 0;
            const bool dev = cudaMemGetInfo(&f, &t) != cudaSuccess || f < ((size_t)1 << 30);
            (void)cudaGetLastError();
            if (Worker::load_oom_throw_on() && dev) throw QeDevOom();
            if (!dev) fprintf(stderr, "[qflash] out of pinned host memory at load (%.1f GB of the card free): the start is refused\n", f / 1e9);
            qe_load_oom_exit(dev ? "out of device memory at load" : "out of pinned host memory at load");
        });
#endif
    e->W.resize(e->ng);
    e->layout = 1;
    // FLASH_PAR=pp_prefill: the stages' memory (dense part, KV for the context, staging ring, batch buffers; the last
    // stage also the MTP experts and lm_head) is kept free while the TP ranks take their expert budget
    std::vector<int> pp_bounds_v;
    std::vector<void*> pp_holds;
    D3PreGate d3g;  // [q4-d3off-kvgrow]
    const bool cp_mode = par == flash_pp::Par::PP_PREFILL && e->ng == 2 && pp_cp_on();  // [q4cp-tp]
    {  // [q4cp-prio] D3: the TP ranks' main streams (decode graphs) at the highest priority, the C workers' at the default
       // (lowest): free SMs go to decode blocks first while a C prefill fills the rest (scheduling only, exact).
       // FLASH_CP_PRIO=0: all main streams at the default priority (off-switch)
        static const int on = env_int("FLASH_CP_PRIO", 1);  // (default on: user 12-04, the ~5 % TTFT cost accepted)
        int lo = 0, hi = 0;
        if (cp_mode && on && cudaDeviceGetStreamPriorityRange(&lo, &hi) == cudaSuccess) Worker::set_tp_stream_prio(hi);
        else (void)cudaGetLastError();
    }
    if (cp_mode) {  // the C workers: their band (K / V, batch rows, ring) in the TP KV arrays, their own part held
        for (int r = 0; r < e->ng; r++) {
            if (r == 0) e->cp_ctx = cp_ctx_of(e->ctx);
            Worker::set_pp_lend(e->devs[r], (size_t)cp_band_bytes(e->cp_ctx, e->ng));
            const double want = cp_hold_bytes();
            void* h = nullptr;
            CUDA_CHECK(cudaSetDevice(e->devs[r]));
            if (cudaMalloc(&h, (size_t)want) != cudaSuccess) { (void)cudaGetLastError(); h = nullptr; }
            fprintf(stderr, "[qflash] CP hybrid: GPU%d keeps %.2f GB for its context-parallel worker while the TP rank loads%s\n",
                    e->devs[r], want / 1e9, h ? "" : " (failed: no room)");
            pp_holds.push_back(h);
        }
        pp_bounds_v = {0, LAYERS, LAYERS};
        gemm_reserve_multi(true);
        // [q4-d3off-kvgrow] (one rank per card: the gate is a barrier of the load threads; a failed hold decides it at once)
        if (env_int("FLASH_CP_FIT", 1) && e->devs.size() == 2 && e->devs[0] != e->devs[1]) {
            d3g.n = e->ng;
            d3g.devs = e->devs;
            d3g.holds = &pp_holds;
            for (int r = 0; r < e->ng; r++)
                if (!pp_holds[r]) { d3g.off = true; d3g.unfit.push_back(e->devs[r]); }
            Worker::set_d3_gate(d3_pregate, &d3g);
        }
    } else
    if (par == flash_pp::Par::PP_PREFILL) {
        std::string err;
        // our INT8 additive pricing (4cec1f8/075c99f, lost in the rebase): the plan prices the host-backed experts
        // at the OPENED checkpoint's group size. The value comes from main's own global (ckpt_format_init ran on
        // the body above: GRP_BYTES = 998,400 INT8 / 506,880 INT4 in this build), the served line's per-checkpoint
        // WeightFormat design is main-replaced; the Q35 ModelBytes ignores the argument, as its plan sizes experts
        // from ckpt_grp_bytes. Without it an INT8 PP boot prices every stage's experts ~2x under (PP2xTP3 today).
        pp_bounds_v = pp_bounds(e->ng, 65536, false, &err, (double)GRP_BYTES);
        if (pp_bounds_v.empty()) { fprintf(stderr, "qflash: %s\n", err.c_str()); return nullptr; }
        const flash_pp::ModelBytes mb((double)GRP_BYTES);
        const double xmb = env_double("FLASH_PF_STAGE_XMB", 2048) * 1048576.0;
        for (int r = 0; r < e->ng; r++) {
            const bool last = r == e->ng - 1;
            // [q4pp-res] resident copies of the other ranks' groups instead of the staging ring (FLASH_PP_VIEW_RES)
            const bool res = env_int("FLASH_PP_VIEW_RES", 1) != 0;
            const flash_pp::StageMem m = flash_pp::stage_mem(mb, flash_pp::Card{}, pp_bounds_v[r], pp_bounds_v[r + 1], last, true, 8704, 0, res ? 0.0 : 1.04e9);
            double want = env_set("FLASH_PP_STAGE_MB") ? env_double("FLASH_PP_STAGE_MB", 0) * 1048576.0
                                : m.fixed + (double)e->ctx * m.kv_tok + (last ? mb.mtp_experts : 0.0) +
                                  (res ? flash_pp::view_res_bytes(mb, pp_bounds_v[r], pp_bounds_v[r + 1], e->ng) + 0.5e9
                                       : std::max(0.0, xmb - 1.04e9) + 0.75e9);
            // [q4pp-lend] the stage's big buffers in the TP rank's band (FLASH_PP_LEND, default on): only the rest kept here
            if (res && env_int("FLASH_PP_LEND", 1)) {
                Worker::set_pp_lend(e->devs[r], Worker::stage_arena_bytes(pp_bounds_v[r], pp_bounds_v[r + 1], last, true, e->ctx, e->ng));
                const flash_pp::StageMem m0 = flash_pp::stage_mem(mb, flash_pp::Card{}, pp_bounds_v[r], pp_bounds_v[r + 1], last, true, 0, 0, 0.0);
                if (!env_set("FLASH_PP_STAGE_MB")) want = m0.fixed - mb.ctx_overhead + (last ? mb.mtp_experts : 0.0) + 0.6e9;
            }
            void* h = nullptr;
            CUDA_CHECK(cudaSetDevice(e->devs[r]));
            if (cudaMalloc(&h, (size_t)want) != cudaSuccess) { (void)cudaGetLastError(); h = nullptr; }
            fprintf(stderr, "[qflash] PP hybrid: GPU%d keeps %.2f GB for its prefill stage (layers %d-%d) while the TP rank loads%s\n",
                    e->devs[r], want / 1e9, pp_bounds_v[r], pp_bounds_v[r + 1] - 1, h ? "" : " (failed: no room)");
            pp_holds.push_back(h);
        }
        gemm_reserve_multi(true);  // a TP rank and a stage per card, each with its own serving thread
    }
    if (par == flash_pp::Par::PP) {  // mode B: one stage worker per card (whole layers), the planner's split
        std::string err;
        const int nst = pptp ? (int)groups.size() : e->ng;
        e->ppb_bounds = pptp ? pptp_bounds(groups, env_ll("FLASH_PPB_SPLIT_CTX", 32768), &err, (double)GRP_BYTES)
                             : pp_bounds(e->ng, env_ll("FLASH_PPB_SPLIT_CTX", 32768), true, &err, (double)GRP_BYTES);
        if (e->ppb_bounds.empty()) { fprintf(stderr, "qflash: %s\n", err.c_str()); return nullptr; }
        if (kv_ram_mode() && env_int("FLASH_KV_PP", 0)) {  // the pool rows are a cross-rank invariant (Worker::
            int worst = 0;                                 // alloc_state, flash.cu): bill every rank the heaviest
            for (int s = 0; s + 1 < (int)e->ppb_bounds.size(); s++)  // stage's KV layers, so one cap_tok and one
                worst = std::max(worst, flash_pp::stage_nq(s, (int)e->ppb_bounds.size() - 1,  // rows_ serve all the
                                                           e->ppb_bounds[s], e->ppb_bounds[s + 1]));           // ranks alike
            set_kv_worst_nq(worst);                        // (0 without the opt-in: ranks size on their own nq)
        }
        ng_done.wait();  // (the stages size their expert budgets at load: after the host registrations)
        std::vector<int> tps;
        if (pptp) {  // PP x TP: every rank of every stage (the server's workers W, ng = all of them)
            for (auto& g : groups) tps.push_back((int)g.size());
            e->W = pp_make_groups(groups, e->ppb_bounds, e->ctx, e->st, e->ht, &e->mst, cold, prior, draft_ids, e->ngd);
            e->ng = (int)e->W.size();
            e->devs.clear();
            for (Worker* w : e->W) e->devs.push_back(w->device());
        } else {
            e->W = pp_make_stages(e->devs, e->ppb_bounds, e->ctx, e->st, e->ht, &e->mst, cold, prior, draft_ids, e->ngd);
        }
        e->plans = make_stage_plans(e->ppb_bounds, tps);
        int maxb = 0;
        for (Worker* w : e->W) maxb = std::max(maxb, w->pf_batch());
        e->ppb = new PpEngine(e->W, std::max(maxb, MAXP));
        qe_drv::async_steps().fetch_add(1);  // (stage threads step on their own: drv_gate.h)
        e->ppb->on_touch = [e] { e->ppb_settle(); };
        unsigned long long hsh = 1469598103934665603ull;
        for (int b : e->ppb_bounds) hsh = (hsh ^ (unsigned)b) * 1099511628211ull;
        for (int t : tps) hsh = (hsh ^ (unsigned)(1000 + t)) * 1099511628211ull;  // (PP x TP: another layout per group sizes)
        e->layout = 2 + (int)(hsh % 1000000007ull);
        std::string ls;
        for (int s2 = 0; s2 < nst; s2++) {
            std::string cards;
            for (Worker* w : e->W)
                if (w->plan().stage == s2) cards += (cards.empty() ? "GPU" : "+GPU") + std::to_string(w->device());
            ls += (s2 ? ", " : "") + cards + " " + std::to_string(e->ppb_bounds[s2]) + "-" + std::to_string(e->ppb_bounds[s2 + 1] - 1);
        }
        fprintf(stderr, "[qflash %.0fs] pipeline (%s): %d stages, layers %s\n", secs(), pptp ? "PP x TP, FLASH_PAR=pptp" : "mode B", nst, ls.c_str());
        e->par_json = e->par_json.substr(0, e->par_json.size() - 1) + ", \"layers\": \"" + ls + "\"" +
                      (pptp ? ", \"pptp\": \"" + flash_pp::stage_map_str(groups) + "\"" : std::string()) + "}";
    } else {
        set_card_ranks(e->devs);  // (a card listed twice: SM partitions)
        // load-time page cache (QE_LOAD_DROP=0 off; also off with FLASH_WEIGHTS_COLD=0, which keeps the files' cache): a
        // layer file's pages go once every rank has loaded that layer's expert groups (Worker::load_deferred_groups),
        // instead of the whole files filling the page cache next to the pins until the page-out after the load
        // (the n-gram table's tensors, under layer 1's prefix, keep their pages: the table is pinned from the file in
        // parallel, or read from the mapping while serving in disk mode; the page-out after the load decides for it)
        const bool drop_on = env_int("QE_LOAD_DROP", 1) != 0 && env_int("FLASH_WEIGHTS_COLD", 1) != 0;
        g_load_drop.begin(e->ng, drop_on, {"ple_embedding"});
        // one thread per card; ranks sharing a card (a TP4 test on 3 cards: devices 0,1,2,2) load one after the other,
        // each sizing its expert cache to its share of what is free then
        std::vector<std::thread> th;
        std::vector<int> udev;
        for (int r = 0; r < e->ng; r++) if (std::find(udev.begin(), udev.end(), e->devs[r]) == udev.end()) udev.push_back(e->devs[r]);
        // [q4-two-small-r1fix] (review H1) two small cards (one rank per card): a load-time out of memory on either card
        // retries in this process with both ranks: each load thread arrives at the gate after its attempt; if any rank ran
        // out, every rank gives its worker back (the one that loaded too), the last to arrive takes the one fit step
        // (small_step: e->ctx, slots, pool) while the other waits, and both load again (never two ranks at two contexts).
        // A card listed twice (one thread, two ranks): no gate, an out of memory is the clean exit 3 (the fallback above)
        flash_pp::RankGate tpg;  // ([q4-two-small-r2fix] review L7: pp_plan.h, unit-tested)
        tpg.n = e->ng;
        const bool tp_gate = e->small && e->ng == 2 && (int)udev.size() == e->ng;
        const bool oom_throw = e->small && (e->ng == 1 || tp_gate);
        for (int d : udev)
            th.emplace_back([&, d] {
                std::vector<int> mine;
                for (int r = 0; r < e->ng; r++) if (e->devs[r] == d) mine.push_back(r);
                for (size_t j = 0; j < mine.size(); j++) {
                    const int r = mine[j];
                    // [small-fix] small mode (one card, one rank; [q4-two-small-r1fix] two cards: SmallTpGate above): a load-time out of memory throws on this thread (dalloc, load
                    // scratch, workspace reservations, an out-of-memory CUDA_CHECK through the fallback armed above); the
                    // half-loaded worker gives back its VRAM, host pins and streams, and the worker loads again with the fit
                    // one step lower, in this process (the same code on Linux and Windows; was a Linux-only re-exec)
                    struct SmallThrow {
                        bool on;
                        explicit SmallThrow(bool o) : on(o) { if (on) Worker::set_load_oom_throw(true); }
                        ~SmallThrow() { if (on) Worker::set_load_oom_throw(false); }
                    };
                    for (;;) {
                        CUDA_CHECK(cudaSetDevice(d));
                        // (made outside the throwing part: its few KB of counters cannot fail where the weights fit, and a
                        // constructor that threw would leave no object to release)
                        e->W[r] = new Worker(e->plans[r], e->devs[r], e->comm, e->ctx);
                        bool oom = false, aborted = false;
                        try {
                            SmallThrow guard(oom_throw);
                            e->W[r]->set_cold(cold);
                            e->W[r]->set_expert_prior(prior);
                            e->W[r]->set_draft_vocab(draft_ids);
                            if (mine.size() > 1) { e->W[r]->set_card_share(1.0 / (double)(mine.size() - j)); e->W[r]->set_card_workers((int)mine.size()); }
                            const double a = secs();
                            e->W[r]->load(e->st, e->ht, &e->mst);
                            const double b = secs();
                            // the expert budget (alloc_state) reads the free device memory: after the host registrations
                            ng_done.wait();
                            const double c = secs();
                            e->W[r]->alloc_state();
                            fprintf(stderr, "[qflash %.0fs] GPU%d: weights %.1f s, wait for the n-gram table %.1f s, state + expert groups %.1f s\n",
                                    secs(), e->devs[r], b - a, c - b, secs() - c);
                        } catch (const QeLoadAbort&) {  // ([q4-two-small-r2fix] review L1: the other rank ran out, this one stopped early)
                            if (!oom_throw) throw;
                            oom = aborted = true;
                        } catch (const QeDevOom&) {
                            if (!oom_throw) throw;  // (only small mode throws here)
                            oom = true;
                            if (tp_gate) g_small_abort().store(true);  // ((review L1) the other rank stops at its next check point)
                        } catch (const std::bad_alloc&) {  // ((review L6) host heap: a lower VRAM fit does not help)
                            if (!oom_throw) throw;
                            fprintf(stderr, "[qflash] out of host memory at load: the start is refused\n");
                            qe_load_oom_exit("out of host memory at load");
                        }
                        if (!tp_gate) {
                            if (!oom) break;
                            small_load_retry(e, r, drop_on);  // (returns only when a lower step is left)
                            continue;
                        }
                        // (two cards: the rank that ran out gives its memory back before it waits for the other)
                        const size_t fr = oom ? small_release(e, r) : 0;
                        if (aborted) fprintf(stderr, "[qflash] GPU%d: load stopped early: the other card ran out of device memory\n", d);
                        else if (oom) fprintf(stderr, "[qflash] GPU%d: out of device memory at load: its rank waits for the other card's load\n", d);
                        if (!tpg.sync(oom, fr, [](bool, size_t) {})) break;  // (no rank ran out: loaded)
                        const size_t fr2 = oom ? 0 : small_release(e, r);
                        // (one step, or exit 3; this round has no out-of-memory flag, so the gate's byte count resets after it)
                        tpg.sync(false, fr2, [&](bool, size_t all) { small_step(e, drop_on, all); });
                    }
                }
            });
        for (auto& t : th) t.join();
        Worker::set_d3_gate(nullptr, nullptr);  // (the C workers' own alloc_state: no gate)
        // [q35-dflash-build] / [q35-dfl-rev H1] the drafter and its D3 tap buffer on every rank or on none; QE_Q35: big
        // prefill batches on every rank or on none
        Worker::dfl_agree(e->W.data(), e->ng);
        if (g_load_drop.on())
            fprintf(stderr, "[qflash %.0fs] model files: page cache of each layer dropped once loaded (%.1f GB of file ranges; QE_LOAD_DROP=0 keeps it)\n",
                    secs(), g_load_drop.dropped() / 1e9);
        g_load_drop.begin(0, false);  // (workers made later, e.g. pipeline stages, keep the plain load)
    }
    fprintf(stderr, "[qflash %.0fs] weights loaded\n", secs());
    if (box) fputs(layout_report(e->W).c_str(), stderr);
    if (!e->steer.empty()) {  // activation steering vectors (validated before the load)
        const int nv = e->steer.size();
        std::vector<int> lo(nv), hi(nv);
        std::vector<float> w;
        for (int v = 0; v < nv; v++) {
            lo[v] = e->steer[v].flo; hi[v] = e->steer[v].fhi;
            w.insert(w.end(), e->steer[v].w.begin(), e->steer[v].w.end());
            fprintf(stderr, "%s\n", e->steer[v].log_line().c_str());
        }
        for (int r = 0; r < e->ng; r++) e->W[r]->set_steer(nv, lo.data(), hi.data(), w.data());
        e->steer_json = steer_info_json(e->steer, e->steer_def);
        if (const char* dc = env_str("FLASH_DISK_CACHE"); dc && *dc)  // (before the weights go: the disk cache's identity of a vector)
            for (auto& x : e->steer) e->steer_hash.push_back(kvd::hash_bytes(x.w.data(), x.w.size() * sizeof(float)));
        for (auto& x : e->steer) x.w.clear();
        fprintf(stderr, "steering: %d vector(s), default %s\n", nv, e->steer_def >= 0 ? e->steer[e->steer_def].name.c_str() : "off");
    } else {
        e->steer_json = steer_info_json(e->steer, e->steer_def);  // no vector: still lists the dropped ones
    }
    ng_th.join();
    if (!ng_err.empty()) {  // (the pinning thread failed: its own message, then the guard's clean refusal; ng_host is only valid after it)
        fprintf(stderr, "qflash: n-gram table load failed: %s\n", ng_err.c_str());
        return nullptr;  // (the start guard releases the engine)
    }
    for (int i = 0; i < 128; i++) {
        if (ng8) e->ht.ngram8[i] = (const uint8_t*)ng_host[i];
        else e->ht.ngram[i] = (const bf16*)ng_host[i];
    }
    memcpy(e->ngd.mult, e->ht.mult, sizeof(e->ngd.mult));
    memcpy(e->ngd.vsz, e->ht.vsz, sizeof(e->ngd.vsz));
    memcpy(e->ngd.voff, e->ht.voff, sizeof(e->ngd.voff));
    fprintf(stderr, "[qflash %.0fs] n-gram table %s %s (%.1f GB, %.1f s, overlapped with the weight load)\n", secs(),
            ngf == NG_Q8 ? "INT8" : ngf == NG_BF16 ? "BF16" : ngram_fmt_name(ngf), !e->ng_pinned ? "mapped, not pinned (page cache)" : "pinned",
            ng_bytes / 1e9, ng_secs);
    for (int r = 0; r < e->ng; r++) {
        for (int g = 0; g < e->ng && !e->ppb; g++) {
            e->W[r]->set_peer(g, e->W[g]->xrecv(), e->W[g]->xflags());
            e->W[r]->set_qpeer(g, e->W[g]->xqrecv(), e->W[g]->xqflags());
            e->W[r]->set_ipeer(g, e->W[g]->xirecv(), e->W[g]->xiflags());
            e->W[r]->set_agpeer(g, e->W[g]);
        }
        e->W[r]->set_ngram(e->ngd);
        if (!e->ng_pinned && !(env_int("FLASH_NGRAM_HMM", 0)))
            e->W[r]->start_ngram_stage(&e->ht);  // rows staged by a host thread (FLASH_NGRAM_HMM=1: the GPU reads the mapping)
        fprintf(stderr, "[qflash] GPU%d: %.2f GB weights+state, %.2f GB cold experts in host memory, %.2f GiB free\n", e->devs[r],
                e->W[r]->weight_gb(), e->W[r]->host_gb(), e->W[r]->free_bytes() / 1073741824.0);
    }
    if (env_set("FLASH_TEST_VRAM_HOG_MB"))
        for (int r = 0; r < e->ng; r++) e->W[r]->test_hog(env_ll("FLASH_TEST_VRAM_HOG_MB", 0));
    for (int r = 1; r < e->ng && !e->ppb; r++)  // (mode B: the pipeline's stage threads run the jobs)
        e->pool.emplace_back([e, r] {
            flash::tl_serving = true;
            unsigned seen = 0;
            // test hook (FLASH_TEST_RUN_STALL=S): the last rank stalls in its first job S seconds after start-up, as a
            // worker stuck in the driver would (checks the run() monitor)
            static const double stall = env_double("FLASH_TEST_RUN_STALL", -1.0);
            const auto t_ready = std::chrono::steady_clock::now();
            // the spin before a worker sleeps (see go_sleepers); -1: never sleeps (the old busy wait)
            static const int spin_us = env_int("FLASH_TP_SPIN_US", 5000);
            while (true) {
                unsigned g = e->go.load(std::memory_order_acquire);
                if (g == seen) {
                    const auto t0 = std::chrono::steady_clock::now();
                    while ((g = e->go.load(std::memory_order_acquire)) == seen &&
                           (spin_us < 0 || std::chrono::steady_clock::now() - t0 < std::chrono::microseconds(spin_us)))
                        std::this_thread::yield();
                    while (g == seen) {  // idle: sleep until bump_go() (qe_destroy bumps it too)
                        e->go_sleepers.fetch_add(1, std::memory_order_seq_cst);
                        e->go.wait(seen, std::memory_order_seq_cst);
                        e->go_sleepers.fetch_sub(1, std::memory_order_seq_cst);
                        g = e->go.load(std::memory_order_acquire);
                    }
                }
                if (e->quit.load()) return;
                seen = g;
                if (stall >= 0 && r == e->ng - 1 &&
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - t_ready).count() >= stall) {
                    fprintf(stderr, "[test] rank %d stalls in job '%s' (FLASH_TEST_RUN_STALL)\n", r, e->run_tag.load());
                    while (!e->quit.load()) std::this_thread::sleep_for(std::chrono::seconds(1));
                    return;
                }
                e->job(r);
                e->rank_gen[r].store(g);
                e->done.fetch_add(1, std::memory_order_acq_rel);
            }
        });
    e->start_monitor();
    e->ple.resize((size_t)MAXM * H);
    e->outs.resize(MAXM);
    for (int r = 0; r < e->ng; r++) e->W[r]->reset();
    {  // host-RAM archive of the conversations (0: off, only the live sequence is reused)
        {  // host-RAM plan with the real host-backed experts (the plan before the load used an estimate): the archive and
            // prefixes never grow past it; then the one start-up line
            namespace hb = qe_hostbudget;
            double xb = 0;
            for (Worker* w : e->W) xb += w->host_gb() * 1e9;
            if (e->hb_dfl > 0 && !e->W[0]->dfl_on()) {  // [q35-dfl-rev2 L5] the drafter did not load: its pinned bytes back
                e->hb_in.fixed -= e->hb_dfl;
                e->hb_dfl = 0;
            }
            hb::In in = e->hb_in;
            in.experts = xb;
            in.ngram_user = e->ng_pinned ? 1 : 0;  // (decided before the load)
            if (in.kv_want > 0) {  // the pool as the cards pinned it (fixed now)
                const double kb = (double)e->W[0]->kv_pool_positions() * kv_ram_tok_bytes();
                in.kv_want = in.kv_seats = in.kv_one = kb;
            }
            hb::Out o = hb::plan(in);
            e->hb.kv = o.kv;  // (the start-up line and /api/stats: the real experts, table and pool; review L1)
            e->hb.pinned = o.pinned;
            if (!e->ng_pinned && e->hb.ngram_pinned) {  // (the table went to the page cache when it was read: the line and /api/stats say so)
                e->hb.ngram_pinned = false;
                e->hb.ngram_cache = o.ngram_cache;
                e->hb.reduced = true;
                e->hb.why.push_back("n-gram table not pinned: MemAvailable short when it was read; read from the page cache instead");
            }
            // the smaller archive of the two plans (the one before the load also sized the GPU mappings of the host
            // registrations), with its reasons
            if (o.archive + o.prefix < e->hb.archive + e->hb.prefix) {
                auto is_cut = [](const std::string& w) { return !w.rfind("archive", 0) || !w.rfind("pinned prefixes", 0); };
                e->hb.why.erase(std::remove_if(e->hb.why.begin(), e->hb.why.end(), is_cut), e->hb.why.end());
                for (auto& w : o.why) if (is_cut(w)) e->hb.why.push_back(w);
                e->hb.archive = o.archive;
                e->hb.prefix = o.prefix;
                e->hb.reduced = true;
            }
            // warnings with the real expert bytes (the estimate before the load ignores the context, the slots, KV in RAM,
            // the pipeline modes): a pinned table that no longer fits says so
            for (std::string w : o.warn) {
                if (in.ngram_user != e->hb_in.ngram_user && !w.rfind("FLASH_NGRAM_PIN=1: ", 0))
                    w = "with the real host-backed experts (" + std::to_string((int)(xb / 1e9 + 0.5)) + " GB, estimate " +
                        std::to_string((int)(e->hb_in.experts / 1e9 + 0.5)) + " GB): " + w.substr(19);
                if (std::find(e->hb.warn.begin(), e->hb.warn.end(), w) != e->hb.warn.end()) continue;
                fprintf(stderr, "[qflash] host RAM plan: warning: %s\n", w.c_str());
                e->hb.warn.push_back(w);
            }
            hb::In shown = e->hb_in;  // (the line shows the real expert bytes; the estimate goes to the JSON)
            shown.experts = xb;
            std::string ln = hb::line(shown, e->hb);
            const std::string est = "(estimate)";
            const size_t at = ln.find(est);
            if (at != std::string::npos) {
                char b[64];
                snprintf(b, sizeof b, "(estimate %.1f GB)", e->hb_in.experts / 1e9);
                ln.replace(at, est.size(), b);
            }
            fprintf(stderr, "%s\n", ln.c_str());
            e->hb_json = hb::json(e->hb_in, e->hb, xb);
#ifdef QE_Q35
            {  // [disk-tier-r0] the expert tiers with the real counts (groups / NGRP: experts on one card; TP: expert equivalents,
               // each term rounded on its own: review N6); [disk-tier-r3] with the disk tier: RAM = the tier's experts now
                long long gv = 0, gh = 0, gd = 0;
                bool dt = false;
                for (Worker* w : e->W) { w->expert_tiers(gv, gh, &gd); dt = dt || w->dt_on(); }
                if (gv + gh + gd > 0) {
                    qe_disktier::In t = e->dt_in;
                    t.cold = (double)(gh + gd) * (double)GRP_BYTES;
                    t.ngram_pinned = e->ng_pinned;
                    const qe_disktier::Out o = qe_disktier::plan(t);
                    const long long nv = std::llround((double)gv / NGRP), nh = std::llround((double)gh / NGRP);
                    const long long nt = std::llround((double)(gv + gh + gd) / NGRP), nd = std::max(0LL, nt - nv - nh);
                    fprintf(stderr, "[qflash] experts: %lld routed: %lld in VRAM, %lld in host RAM (pinned, %.1f GB), %lld on disk%s; %s%s\n", nt, nv, nh,
                            gh * (double)GRP_BYTES / 1e9, nd, dt ? " (disk tier: expert group file, O_DIRECT reads)" : "", qe_disktier::probe(t, o).c_str(),
                            !dt && o.needed ? qe_hostbudget::fmt(": %.0f of them would belong on disk (FLASH_DISK_TIER=0 or no disk tier: pinned)",
                                                                 (double)o.n_disk).c_str() : "");
                }
            }
#endif
        }
        const double gb = e->arch_gb();  // (host-RAM plan; default 48, FLASH_KV_ARCHIVE_GB wins)
        e->budget = gb > 0 ? (size_t)(gb * 1e9) : 0;
        e->ckpt_every = std::max(0, env_int("FLASH_CKPT", e->ckpt_every));  // 0 (or below): no periodic checkpoints
        e->ckpt_min = env_int("FLASH_CKPT_MIN", e->ckpt_min);
        e->end_cut = env_int("FLASH_END_CUT", e->end_cut);
        e->reserve = env_int("FLASH_SLOT_RESERVE", e->reserve);
        e->sl.assign(e->W[0]->num_slots(), Slot{});
        e->np = e->W[0]->periods();
        for (Worker* w : e->W) e->np = std::min(e->np, w->periods());
        e->period = e->W[0]->period();
        for (Worker* w : e->W) e->period = std::min(e->period, w->period());  // (PP x TP: stages of different ranks)
        {  // the window one conversation is served (qe_max_context, the start checks) fits the pool it lives in: never more
           // positions than np periods hold (club-3090 #1966). The normal case (pool >= window) is unchanged
            const long long pool = (long long)e->np * e->period;
            if (pool < e->ctx) {
                fprintf(stderr, "[qflash] context: requested %d tokens, KV pool %lld tokens: serving a %lld-token context per "
                        "conversation (longer requests are refused; FLASH_KV_RAM_TOKENS / more GPU memory give a larger pool)\n",
                        e->ctx, pool, pool);
                e->ctx = (int)pool;
            }
        }
        if (env_set("FLASH_CKPT_KEEP")) e->ckpt_keep = std::max(1, env_int("FLASH_CKPT_KEEP", e->ckpt_keep));
        e->ckpt_tail = std::max(0, std::min(8, env_int("FLASH_CKPT_TAIL", e->ckpt_tail)));
        e->ckpt_mark = env_int("FLASH_CKPT_MARK", e->ckpt_mark);
        e->tail_skip = std::max(0, env_int("FLASH_CKPT_TAIL_SKIP", e->tail_skip));
        e->tail_snap = env_int("FLASH_CKPT_TAIL_SNAP", 0) != 0;
        if (e->ckpt_tail) {
            const bool on = e->tail_snap || e->tail_cheap();
            e->tail_state = on;
            if (on)
                fprintf(stderr, "[qflash] checkpoints at the last %d message starts: on (token %d, not within %d rows of the prompt end%s)\n",
                        e->ckpt_tail, e->ckpt_mark, e->tail_skip, e->tail_snap ? "; FLASH_CKPT_TAIL_SNAP=1" : "");
            else
                fprintf(stderr, "[qflash] checkpoints at the last %d message starts: off on this machine (> 10 GB of host-backed experts per card: "
                        "each prefill stop restages them); FLASH_CKPT_TAIL_SNAP=1 turns them on\n", e->ckpt_tail);
        }
        e->log = env_int("FLASH_SLOT_LOG", 0);
        e->batch_api = env_int("FLASH_BATCH", 1);
        e->max_pf = e->batch_api ? std::max(1, std::min(Worker::PFSEG_MAX, env_int("FLASH_MAX_PREFILLS", 8))) : 1;
        const bool pin = env_int("FLASH_ARCHIVE_PINNED", 1);
        // pinned system prefixes: their own host budget next to the archive's (0: off)
        const double pgb = e->pref_gb();  // (host-RAM plan; default 8, FLASH_PREFIX_GB wins)
        e->pin_budget = e->budget && pgb > 0 ? (size_t)(pgb * 1e9) : 0;
        // the whole budget pinned ahead from the start (issue #25 data: pinned right after the load, before the traffic,
        // a registration takes 0.2-0.3 s/GB; pinned while serving under memory pressure, 6-16 s per GB). The pinner still
        // waits for idle gaps and for host headroom (HostPool::start); FLASH_ARCHIVE_HEADROOM_GB=n: only n GB ahead of use
        const double head = env_double("FLASH_ARCHIVE_HEADROOM_GB", (e->budget + e->pin_budget) / 1e9);
        // [q35-pinstall] slabs of FLASH_ARCHIVE_SLAB_MB (default 128, was 1024): an engine job that arrives while a
        // background registration runs waits for it (drv_gate.h); a 1 GB slab took 1.9 s under host memory pressure and
        // held a live-slot copy that long. Archive pieces are per layer (tens of MB), so 128 MB slabs carve them
#ifdef _WIN32
        // [win-arch-early] slabs pinned before the load: what the plan after the load does not keep goes back now, and
        // no background pinning follows (its registrations are what failed; a short early pool stays short)
        const bool early = archive_early() && e->hpool.pinned() > 0;
        if (early) {
            const size_t want = e->budget && pin ? e->budget + e->pin_budget : 0, have = e->hpool.pinned();
            if (have > want) e->hpool.release(have - want);
            fprintf(stderr, "[qflash] archive pool (early): %.1f GB pinned before the load, %.1f GB kept (the plan after the load)\n",
                    have / 1e9, e->hpool.pinned() / 1e9);
        }
        if (e->budget && pin && !early)
#else
        if (e->budget && pin)
#endif
            e->hpool.start(e->budget + e->pin_budget, (size_t)std::max(16, env_int("FLASH_ARCHIVE_SLAB_MB", 128)) << 20, (size_t)(head * 1e9));
        fprintf(stderr, "[qflash] %zu sequence slots over a pool of %d periods; archive: %.1f GB host budget%s, checkpoints every %d tokens, "
                "pinned system prefixes %.1f GB\n", e->sl.size(), e->np, e->budget / 1e9, pin ? " (pinning in the background)" : " (pageable)",
                e->ckpt_every, e->pin_budget / 1e9);
        if (e->batch_api && e->sl.size() > 1)  // [dyn-slots-r1]
            fprintf(stderr, "[qflash] dynamic slots: max %zu, %d claimed at start%s\n", e->sl.size(), e->claimed_n(),
                    env_int("FLASH_DYN_SLOTS", 1) == 0 ? " (FLASH_DYN_SLOTS=0: a new conversation takes a fresh slot first, as 2.0)"
                    : !e->W[0]->ss_lending() ? " (no state-block lending here: every slot stays claimed, as 2.0)"
                    : "; a new conversation grows into a lent slot only while the expert cache is not short, every resident one is "
                      "busy or the idle ones are warm, else it reuses an idle one's slot");
    }
    bool d3_off = false;  // [q4-i59] D3 ended off after the TP load: its memory becomes expert-cache slots below
    bool d3_oom = false;  // D3 ended off because a C worker's load ran out of memory (the only case for the restart below)
    if (par == flash_pp::Par::PP_PREFILL) {
        int nohold = -1;
        for (size_t r = 0; r < pp_holds.size(); r++) {
            if (pp_holds[r]) { CUDA_CHECK(cudaSetDevice(e->devs[r])); CUDA_CHECK(cudaFree(pp_holds[r])); }
            else if (nohold < 0) nohold = e->devs[r];
        }
        // [q4-hogfix] D3 is part of the fit: after the TP load each card must have the C worker's hold free, plus its band
        // when the TP rank's KV pool could not lend it (a pool shrunk to the context by VRAM other processes hold: the C
        // worker then allocates its K / V and batch rows itself and its load ran out of memory, 1.7.1 gate). Else plain
        // TP2, like a hold that failed. FLASH_CP_FIT=0: no check (the load's own fallback still applies)
        int nofit = -1;
        const bool pre_off = cp_mode && d3g.off;  // [q4-d3off-kvgrow] decided before the KV pools were sized
        if (pre_off) {
            std::string ds;
            for (int d : d3g.unfit) ds += (ds.empty() ? "GPU" : ", GPU") + std::to_string(d);
            fprintf(stderr, "[qflash] D3 off: %s could not keep its context-parallel worker (%.2f GB + its %.2f GB band: the band does "
                    "not fit the KV pool sized from the VRAM left, or the %.2f GB could not be kept free at start). Decided before "
                    "the KV pools were sized: their memory went to the KV pool and the expert cache. Plain TP2 (FLASH_CP_FIT=0 "
                    "tries anyway)\n", ds.c_str(), cp_hold_bytes() / 1e9, cp_band_bytes(e->cp_ctx, e->ng) / 1e9, cp_hold_bytes() / 1e9);
            nohold = -1;
        }
        if (!pre_off && nohold < 0 && cp_mode && env_int("FLASH_CP_FIT", 1)) {
            for (int r = 0; r < e->ng && nofit < 0; r++) {
                size_t fr = 0, tot = 0;
                CUDA_CHECK(cudaSetDevice(e->devs[r]));
                if (cudaMemGetInfo(&fr, &tot) != cudaSuccess) { (void)cudaGetLastError(); continue; }
                const bool band = e->W[r]->lend_line_frac() < 1.0;
                const double bb = cp_band_bytes(e->cp_ctx, e->ng), need = cp_hold_bytes() + (band ? 0.0 : bb);
                if ((double)fr < need) {
                    nofit = e->devs[r];
                    char why[160];
                    if (band) snprintf(why, sizeof why, "%.2f GB; its band is in the KV pool", cp_hold_bytes() / 1e9);
                    else snprintf(why, sizeof why, "%.2f GB + its %.2f GB band: the KV pool is too small to lend it", cp_hold_bytes() / 1e9, bb / 1e9);
                    fprintf(stderr, "[qflash] D3 off: GPU%d has %.2f GB free after the TP rank's load, its context-parallel worker needs "
                            "%.2f GB (%s). Plain TP2 (FLASH_CP_FIT=0 tries anyway)\n", nofit, fr / 1e9, need / 1e9, why);
                } else {
                    fprintf(stderr, "[qflash] CP hybrid: GPU%d fit: %.2f GB free after the TP rank's load, %.2f GB needed (band %s)\n",
                            e->devs[r], fr / 1e9, need / 1e9, band ? "in the KV pool" : "own");
                }
            }
        }
        // (review M1: the restart below is only for a C-worker load that ran out of memory: pp_hybrid_init's only false
        // return on the D3 layout. The pre-pool gate (pre_off) already sized the pool with the hold, and nohold / nofit
        // never loaded the C workers: a plain TP2 restart would get the same pool)
        bool cw_oom = false;
        if (pre_off || nohold >= 0 || nofit >= 0 || (cw_oom = !pp_hybrid_init(e, model, pp_bounds_v, cold, prior, draft_ids))) {
            // the stage would not fit next to the TP rank (its load would abort): degrade to tp, never abort
            if (nohold >= 0 && cp_mode)
                fprintf(stderr, "[qflash] D3 off: GPU%d could not keep the context-parallel worker's %.2f GB free while the TP rank "
                        "loaded. Plain TP2\n", nohold, cp_hold_bytes() / 1e9);
            else if (nohold >= 0)
                fprintf(stderr, "[qflash] PP hybrid: no room for the prefill stage on GPU%d (its memory could not be kept free while "
                        "the TP rank loaded): the pipeline is off, every prompt prefills in tp\n", nohold);
            // [q4-i59] issue #59: the TP ranks took their expert budget with the C-worker memory held; that memory (and
            // whatever a failed C-worker load freed) is free now: it becomes expert-cache slots instead of idle VRAM, after
            // the DFlash2 D3 tap buffers are freed too (below; review L7b). D3 only (review L5: QFN's mode-A fallback unchanged)
            d3_off = cp_mode;
            d3_oom = cp_mode && cw_oom;
            const std::string k = "\"mode\": \"pp_prefill\"";
            if (const size_t at = e->par_json.find(k); at != std::string::npos)
                e->par_json.replace(at, k.size(), "\"mode\": \"tp\", \"pp_prefill\": \"off: no room for the stages\"");
        }
    }
    // [q35-dfl-rev2 L4] the DFlash2 D3 tap buffers only while D3 captures into them (none: no C workers on this layout, D3
    // off, or no capture): else their VRAM goes back
    for (Worker* w : e->W) w->dfl_d3_unused();
    if (d3_off) {
        for (Worker* w : e->W) w->ec_add_free("D3 off");
        // [q4-d3off-kvgrow] what the expert cache could not take (every expert resident, 2 x 24 GB: all of it, ~4.5 GB per
        // card) would sit idle: the KV pool was sized at load with the C workers' hold taken (alloc_state, [q35-kvauto]) and
        // cannot grow in place now (its K / V arrays carry the big-batch alias tails and the band at their ends, the scale
        // and indexer arrays are plain allocations, the slots and period counts are set). So the process starts again in
        // plain TP2 (FLASH_PAR=tp, as restart_in_pp), whose load sizes the pool with that memory: the pool of a clean
        // FLASH_PAR=tp start. Only when every card would keep >= FLASH_D3_OFF_RESTART_GB (default 1) idle and the pool is
        // VRAM-sized ([q35-kvauto]) or cold groups still read from host memory (the TP load makes more of them resident);
        // FLASH_D3_OFF_RESTART_GB=0: off (the memory stays as above). Only after a C-worker load OOM (review M1: d3_oom)
        const double rgb = env_double("FLASH_D3_OFF_RESTART_GB", 1.0);
        double idle = 1e30;
        bool gain = false;
        // (review L5: ec_uncached reads the expert-cache tables without a lock. Safe here: they are owned by the worker's
        // serving thread, which has not started yet; the only writer so far is ec_add_free just above, on this thread)
        bool vram_pool = false;
        for (Worker* w : e->W) {
            idle = std::min(idle, (double)w->idle_bytes());
            vram_pool = vram_pool || w->kv_auto();
            gain = gain || w->kv_auto() || w->ec_uncached() > 0;
        }
        if (d3_oom && rgb > 0 && gain && idle >= rgb * 1e9) {
            char m[320];
            snprintf(m, sizeof m, "D3 off (a context-parallel worker's load ran out of memory) with %.2f GB per card idle: restarting "
                     "in plain TP2 (FLASH_PAR=tp), whose load gives that memory to %s (FLASH_D3_OFF_RESTART_GB=0 keeps this start)",
                     idle / 1e9, vram_pool ? "the KV pool" : "resident expert groups");
            qe_set_load_oom_fallback(nullptr);
            restart_self("tp", "d3off", m);
        }
    }
    // [q4-vram-cw] the pipeline / context-parallel workers on a TP rank's card are this process's memory there (vram_tick)
    if (e->pph)
        for (Worker* s : e->pph->S)
            for (Worker* w : e->W)
                if (w->device() == s->device()) { w->card_peer_add(s); s->card_peer_add(w); }
    {  // issue #6: after the load nothing reads the model files' mappings except the n-gram table in disk mode (host-
        // backed expert groups, the embedding and MTP are pinned copies), yet their page cache is the newest, so the
        // kernel would evict the table's pages first (disk mode: FLASH_NGRAM_PIN=0 or the host-RAM plan). Page the
        // files out, except a file whose mapping the engine still reads (the table in disk mode / FLASH_NGRAM_HMM=1,
        // decided by address). FLASH_WEIGHTS_COLD=0 keeps the page cache.
        if (env_int("FLASH_WEIGHTS_COLD", 1)) {
            auto in_use = [e](const void* base, size_t n) {
                const char *b = (const char*)base, *x = b + n;
                for (const uint8_t* q : e->ht.ngram8) if ((const char*)q >= b && (const char*)q < x) return true;
                for (const bf16* q : e->ht.ngram) if ((const char*)q >= b && (const char*)q < x) return true;
                return false;
            };
            const double t0 = secs();
            const long long c0 = meminfo_cached();
            PageOut o = e->st.page_out(in_use);
            const PageOut om = e->mst.page_out(in_use);
            o.dropped += om.dropped;
            o.requested += om.requested;
            o.measured = o.measured && om.measured;
            if (o.measured)
                fprintf(stderr, "[qflash %.0fs] model files: %.1f GB of page cache paged out in %.1f s (FLASH_WEIGHTS_COLD=0 keeps it)\n",
                        secs(), o.dropped / 1e9, secs() - t0);
            else  // (files of another user: the kernel reports their cache state only to the owner)
                fprintf(stderr, "[qflash %.0fs] model files: page-out of %.1f GB requested in %.1f s, host page cache %.1f GB smaller "
                        "(FLASH_WEIGHTS_COLD=0 keeps it)\n",
                        secs(), o.requested / 1e9, secs() - t0, (c0 - meminfo_cached()) / 1e9);
        }
    }
    if (e->comm.dcal && (e->ppb || !e->comm.p2p)) {  // mode B: the stages have their own 1-card comms (review L4)
        if (e->ppb) fprintf(stderr, "[comm] decode collectives: none across cards, no calibration (pipeline mode B: its stages do not use the TP collectives)\n");
        else fprintf(stderr, "[comm] decode collectives: no calibration (no peer access), pinned host memory\n");
        comm_free_decode_host(e->comm);
        e->comm.dcal = false;
    }
    if (e->comm.dcal)  // (expert split, context and slots in the cache key: they change the decode step)
        decode_calibrate(e, model_dir, std::string("split ") + (split_s ? split_s : "") + " ctx " + std::to_string(e->ctx) +
                                           " slots " + std::to_string(e->sl.size()) +
                                           conf_key(e->W[0]));  // (qfn_confk review R4, rel136_fixes L4: the verify widths differ)
    qe_set_load_oom_fallback(nullptr);  // (the load is over: from here a stop stays a stop)
    if (!e->ppb) {  // #19: the decode path, known now, next to the mode line's other paths
        auto nm = [&](int x) { return !e->comm.p2p || x == kXferHost ? "pinned host memory" : "P2P SM stores"; };
        const int d0 = e->dc_path[0] >= 0 ? e->dc_path[0] : e->comm.dxfer, d1 = e->dc_path[1] >= 0 ? e->dc_path[1] : d0;
        fprintf(stderr, "[qflash] parallel mode %s, decode collectives: single sequence %s, batched %s\n", e->pph ? "pp_prefill" : "tp", nm(d0), nm(d1));
        if (e->par_json.size() > 1)
            e->par_json = e->par_json.substr(0, e->par_json.size() - 1) + ", \"decode_collectives\": {\"single\": \"" + nm(d0) + "\", \"batched\": \"" + nm(d1) + "\"}}";
    }
    e->dk_init(model);
    if (!e->ppb && flash_ng::RowsAhead::enabled() && env_int("FLASH_PFB", 1) != 0) {  // (pinned rows for base batches now)
        ra_make(e);
        e->ra->reserve(e->W[0]->pf_batch_base());
    }
    qe_memp::Monitor::get().start();  // (runtime host-memory pressure: sampled from now on, host_pressure.h)
    // (issue #90: the seats and the KV placement too, as /v1/models max_num_seqs / kv_cache (qe_num_slots, qe_kv_in_ram); with
    // dynamic slots the seat count is the most that run at once. Scripts match the "ready, context N" prefix: keep it first)
    fprintf(stderr, "[qflash %.0fs] ready, context %d, max seats %d, kv %s\n", secs(), e->ctx,
            e->batch_api ? (int)e->sl.size() : 1, e->W[0]->kv_stream() ? "ram" : "vram");
    e->n_dgrow = e->n_dreuse = e->n_dqueue = e->n_dfree = 0;  // [dyn-slots-r1] (the decode calibration's starts are not counted)
    for (Worker* w : e->W) w->ss_claim_n_ = 0, w->ss_claim_us_ = 0, w->ss_claim_max_us_ = 0, w->ss_claim_drop_ = 0;  // ([dyn-slots-r1fix] review L2: nor its claims)
    e->a_peak = e->claimed_n();
    e->dyn_serving = true;
    for (Worker* w : e->W) w->set_serving();  // (the whole load done: the VRAM-pressure check and serving-time reclaims start)
    if (e->pph)
        for (Worker* w : e->pph->S) w->set_serving();
    ng_guard.ok = true;  // the engine is live: the guard stands down
    return e;
}
// the C boundary: qe_create never throws (the server calls it through ctypes). The loader-thread and n-gram
// failures carry their own message where they join; the catches here are the net for everything else.
void* qe_create(const char* model_dir, const char* devices, int max_t, const char* split_s) {
    try {
        return qe_create_body(model_dir, devices, max_t, split_s);
    } catch (const std::exception& ex) {
        fprintf(stderr, "qflash: engine start failed: %s\n", ex.what());
        fflush(stderr);
        return nullptr;
    } catch (...) {
        fprintf(stderr, "qflash: engine start failed: unknown error\n");
        fflush(stderr);
        return nullptr;
    }
}

void qe_destroy(void* p) {
    FE* e = (FE*)p;
    if (!e) return;
    if (e->bin) e->bdrop();  // [qfn-bdec4-ahead] (a batched step launched ahead: waited for, kept nothing)
    for (Worker* w : e->W) if (w) { w->epf_report(); w->epf_free(); }  // [qfn2-pf-p1]
    if (env_str("FLASH_RTRACE") && env_int("FLASH_RTRACE_CAPI", 0))  // [qfn2-pf-p1]
        for (Worker* w : e->W) if (w) w->rtrace_dump(env_str("FLASH_RTRACE"));
    e->hpool.stop();  // [q35-exit-race] the archive pool's pinning thread ends before anything is torn down
    if (e->dk_load) {  // (its blobs and fd belong to the read thread until it ends)
        e->dk_load->th.join();
        e->dk_load.reset();
    }
    e->dk.reset();  // the queued files are written first
    e->ng_unpin_stop = true;
    if (e->ng_unpin_th.joinable()) e->ng_unpin_th.join();
    e->drain();
    e->pp_drop();
    for (auto& x : e->pfs) e->ppb_quiesce(x.slot, true);
    if (e->ra) e->ra->stop();
    e->quit.store(true);
    e->bump_go();  // wakes the sleeping rank workers (they see quit before they take a job)
    for (auto& t : e->pool) t.join();
    if (e->mon.joinable()) e->mon.join();
    if (e->ppb) qe_drv::async_steps().fetch_sub(1);  // (review N2: a later TP engine in this process is gated again)
    for (Worker* w : e->W) if (w) w->dt_stop();  // [disk-tier-r23fix] (review M6) its threads, pinned slabs and descriptors
    for (Worker* w : e->W) if (w) w->free_head_host();  // [q35-rev-m4] the two-stage head's pinned rows (~1 GB)
    // GPU memory is released at process exit
}

int qe_max_context(void* p) { return ((FE*)p)->ctx; }
int qe_vocab(void*) { return VOCAB; }

// activation steering of the next start (QE_STEER / QE_STEER_DIR): vector, scale, mode and layers. Sticky until the
// next call; the server calls it before every start. A conversation keeps the key it started with (prefix reuse,
// checkpoints and the archive never mix KV of different (vector, mode, layers, scale): a changed request starts a
// fresh KV). vec: index in qe_steer_info's list, -1 off, -2 the server default (its defaults, scale 1); scale
// multiplies the mode's sidecar scale; mode -1 / 0 add / 1 project and lo, hi (-1, -1: the mode's default range;
// else inside the vector's file layers). Returns 0, or -1 for a bad value (nothing changed).
int qe_set_steering_ex(void* p, int vec, float scale, int mode, int lo, int hi) {
    FE* e = (FE*)p;
    if (vec == -2) { vec = e->steer_def; scale = 1.f; mode = -1; lo = hi = -1; }
    if (vec < -1 || vec >= (int)e->steer.size() || !std::isfinite(scale)) return -1;
    if (vec < 0) {
        e->steer_vec = -1; e->steer_mode = 0; e->steer_lo = 0; e->steer_hi = -1; e->steer_scale = 1.f;
        return 0;
    }
    if (!steer_resolve(e->steer[vec], mode, lo, hi).empty()) return -1;
    e->steer_vec = vec;
    e->steer_mode = mode;
    e->steer_lo = lo;
    e->steer_hi = hi;
    e->steer_scale = scale;
    return 0;
}
int qe_set_steering(void* p, int vec, float scale) { return qe_set_steering_ex(p, vec, scale, -1, -1, -1); }
const char* qe_steer_info(void* p) { return ((FE*)p)->steer_json.c_str(); }

void qe_set_sampling(void* p, float temperature, float top_p, int top_k, float min_p, unsigned long long seed) {
    FE* e = (FE*)p;
    e->drain();
    // the bound slot's parameters (the server calls this right after start_begin, which binds the request's slot);
    // every slot keeps its own (per-slot sampling in batched steps, reloaded when a slot is bound)
    e->each([&](Worker* w) { w->set_sampling(temperature, top_p, top_k, min_p, seed); }, "qe_set_sampling");
    if (e->cs >= 0) e->S().pen = false;
}

// presence / frequency penalty of the bound slot (call after qe_set_sampling, which turns it off): the counts
// restart with the distinct seed tokens (the server's loop guard: the repeated reply), then follow the reply
void qe_set_penalty(void* p, float presence, float frequency, const int* seed, int n) {
    FE* e = (FE*)p;
    e->drain();
    e->each([&](Worker* w) { w->set_penalty(presence, frequency, seed, n); }, "qe_set_penalty");
    if (e->cs >= 0) e->S().pen = presence != 0.f || frequency != 0.f;
}

// lookup drafts off / on for the slot's reply (reset by the next start of the slot)
void qe_set_no_lookup(void* p, int slot, int off) {
    FE* e = (FE*)p;
    e->drain();
    if (slot < 0 || slot >= (int)e->sl.size()) return;
    e->sl[slot].nolk = off != 0;
    e->each([&](Worker* w) { w->set_no_lookup(slot, off != 0); }, "qe_set_no_lookup");
}

// qe_start_begin refusals (the server requeues NO_ROOM / BUSY while sequences run, fails the others at once)
enum { QE_START_NO_ROOM = -1, QE_START_BAD_INPUT = -2, QE_START_TOO_LONG = -3, QE_START_BUSY = -4, QE_START_DISK = -5 };
// the first id that would read past the embedding table (outside [0, VOCAB); image rows >= kImgToken allowed when
// img), else -1
static int check_ids(const int* ids, int n, bool img = true) {
    for (int i = 0; i < n; i++)
        if (ids[i] < 0 || (ids[i] >= VOCAB && (!img || ids[i] < kImgToken))) return i;
    return -1;
}
// a slot for a new sequence of n tokens (free, or the least valuable idle one evicted to the archive), with its region
static int acquire_slot(FE* e, int n, const std::vector<int>& protect) {
    // the region can fit at all (next to the active and protected slots, which are never evicted)? Else refuse before
    // evicting anything: a refused start that waits for a running sequence must not push the idle ones out on every try
    e->refresh_np();
    if (n > e->np * e->period) return -1;
    {
        long long fixed = 0;
        for (int i = 0; i < (int)e->sl.size(); i++)
            if (e->sl[i].cap && (e->sl[i].active || std::find(protect.begin(), protect.end(), i) != protect.end()))
                fixed += e->sl[i].cap;
        if (fixed + std::min(e->np, e->periods_for(n + e->reserve)) > e->np) return -1;
    }
    int y = -1;
    static const bool dyn = env_int("FLASH_DYN_SLOTS", 1) != 0;
    // [dyn-slots-r1fix] (review L2) counters and the grow line only for a conversation pick while serving (not the start-up
    // calibration, not a steering capture's scratch run), and only once ensure_region succeeded; queued requests are counted
    // once per request by qe_start_begin
    const bool count = e->dyn_serving && !e->pick_scratch;
    long long* ctr = nullptr;
    char gline[320] = "";
    if (!dyn) {  // 2.0: the lowest slot without a conversation (lent or not), else the LRU idle one
        y = e->free_slot();
        if (y < 0) {
            y = e->idle_victim(-1, protect, true);
            if (y < 0) return -1;
            e->evict_slot(y, true, "a new conversation needed the slot");
            ctr = &e->n_dreuse;
        } else {
            ctr = e->slot_claimed(y) ? &e->n_dfree : &e->n_dgrow;
        }
    } else {
        // [dyn-slots-r1] grow / reuse / queue (slot_policy.h): a claimed free slot, else grow while the cache is not short or
        // no idle conversation is cold, else reuse the LRU cold idle one (no claim: the cache keeps its blocks)
        // FLASH_DYN_WARM_S: how long a returning or long idle conversation is warm (default: the state-block reclaim's wait,
        // FLASH_EC_RECLAIM_SS_S 10 s, so a grow for it lasts no longer than that); FLASH_DYN_WARM_TOKENS: long from (4096)
        static const double t_warm = env_double("FLASH_DYN_WARM_S", env_double("FLASH_EC_RECLAIM_SS_S", 10.0));
        static const long long warm_tok = env_int("FLASH_DYN_WARM_TOKENS", 4096);
        const int M = (int)e->sl.size();
        const double now_s = FE::now_ms() / 1e3;
        const std::vector<slotp::SlotView> sv = e->slot_views(protect, now_s);
        const slotp::Scan c = slotp::scan(sv, t_warm, warm_tok);
        slotp::In in;
        in.claimed = e->claimed_n();
        in.max = M;
        in.claimed_free = c.cfree >= 0;
        in.lent_free = c.lfree >= 0;
        in.idle_any = c.v_any >= 0;
        in.idle_cold = c.v_cold >= 0;
        in.grow_free = c.lfree >= 0 && in.claimed < M && e->grow_free();
        // [dyn-slots-r1fix] (review H1 / L4 / L2) below the max a cold idle conversation leaves only whole: archive on, KV in
        // VRAM, not for a scratch run, and its archive write evicts nothing (below)
        // [dyn-slots-r2] KV in RAM reuses too (measured: #86 burst 5.4 ms writes, live cache slots 10,650 -> 15,040); FLASH_DYN_KVRAM=0:
        // 2.0's keep-below-the-max there
        static const bool kvram = env_int("FLASH_DYN_KVRAM", 1) != 0;
        in.no_reuse = slotp::no_reuse_for(e->budget != 0, e->W[0]->kv_stream(), kvram, e->pick_scratch);
        slotp::Out o = slotp::decide(in);
        double ms_write = -1;  // the reuse's archive write on this request's path (-1: none, the copy was made in idle time)
        if (o.pick == slotp::Pick::REUSE && o.reuse_cold_only) {
            Slot& q = e->sl[c.v_cold];
            auto whole = [&] { return q.synced && q.conv && q.conv->end && q.conv->toks.size() == q.hist.size(); };
            // ... and the copy must not be the archive's next victim: below the max 2.0 kept the conversation in VRAM, so the
            // archive keeps room for one more copy of its size after it (a tiny archive: the next conversation's own
            // checkpoints pushed every copy out, 14 of 14 lost at FLASH_KV_ARCHIVE_GB=0.25)
            // [dyn-slots-r2fix] (review M2 / M3 / M1) all of it checked BEFORE the write: the write it still needs (estimated as
            // sync writes it), room for one more copy of its size or for the incoming prompt's own checkpoints (and rows with KV
            // in VRAM), whichever is larger, and a write above FLASH_DYN_WRITE_MB per card is not taken on this request's path:
            // the new conversation grows, the idle one leaves later through pre_archive's chunks / the reclaim
            size_t need = 0, need_card = 0;
            if (!whole()) e->write_need(c.v_cold, need, need_card);
            const bool fits = slotp::copy_fits(e->aused(), q.conv ? FE::copy_have(*q.conv) : 0, need, e->incoming_bytes(n), e->eff_budget());
            const slotp::Why pre = slotp::reuse_precheck(fits, whole() ? 0 : (long long)need_card, e->write_cap());
            if (pre != slotp::Why::NONE) {
                in.no_reuse = pre;
                o = slotp::decide(in);
            } else if (!whole()) {
                const double t0 = FE::now_ms();
                if (c.v_cold == e->cs) e->drain();
                e->sync(c.v_cold, 1 << 30, true, FE::ROOM_NONE);  // (rows written before a refused state stay archived)
                ms_write = FE::now_ms() - t0;
                if (!whole()) {
                    in.no_reuse = slotp::Why::WRITE_REFUSED;
                    o = slotp::decide(in);
                }
            }
            if (ms_write >= 0 && count) {  // (review L3) the on-path write time
                const long long us = (long long)(ms_write * 1e3);
                e->n_dwrite_us += us;
                e->n_dwrite_max_us = std::max(e->n_dwrite_max_us, us);
            }
        }
        switch (o.pick) {
            case slotp::Pick::TAKE_FREE: y = c.cfree; ctr = &e->n_dfree; break;
            case slotp::Pick::GROW: {
                y = c.lfree;
                ctr = &e->n_dgrow;
                char wb[96] = "";
                const int v = o.why == slotp::Why::WARM ? c.v_any : o.why == slotp::Why::WRITE_REFUSED || o.why == slotp::Why::ARCHIVE_OFF || o.why == slotp::Why::ARCHIVE_TIGHT ||
                              o.why == slotp::Why::KV_RAM || o.why == slotp::Why::WRITE_ON_PATH ? c.v_cold : -1;
                if (v >= 0) {
                    const Slot& q = e->sl[v];
                    snprintf(wb, sizeof wb, ": conversation %d idle %.1f s, %d turns, %zu tokens", q.conv->id, sv[v].idle_s, q.conv->turns,
                             q.hist.size());
                }
                if (count)
                    snprintf(gline, sizeof gline, "[qflash] slots: grow to %d of %d (slot %d, %d cache groups in its block; %s%s)\n", in.claimed + 1, M, y,
                             c.lres, slotp::why_text(o.why), wb);
                break;
            }
            case slotp::Pick::REUSE: {
                y = o.reuse_cold_only ? c.v_cold : c.v_any;
                char why[160] = "a new conversation needed the slot";
                if (o.reuse_cold_only) {
                    if (ms_write >= 0) snprintf(why, sizeof why, "dynamic slots: a new conversation reuses the slot, the expert cache is short; archive write %.1f ms on its path", ms_write);
                    else snprintf(why, sizeof why, "dynamic slots: a new conversation reuses the slot, the expert cache is short; archived in idle time");
                }
                e->evict_slot(y, true, why);
                ctr = &e->n_dreuse;
                break;
            }
            case slotp::Pick::QUEUE: return -1;
        }
    }
    // [dyn-slots-r3] a lazy block is backed now on every card or on none; none: the least recently used idle conversation's
    // slot (backed: it held one) is taken as at the max, else the request queues (refused like a full engine). Never an abort
    // [dyn-slots-r3fix] (review L5) the R2 safeguards hold here too: a whole (archived) idle conversation first, then one whose reuse
    // passes reuse_precheck (copy_fits + the request-path write cap), least recently used first; with the archive off the LRU one
    // as at the max; else the request queues (slotp::lazy_fallback_pick)
    if (!e->back_slot(y)) {
        std::vector<int> cand;  // (idle_victim also returns slots without a conversation: here only idle conversations' backed slots)
        for (int i = 0; i < (int)e->sl.size(); i++) {
            const Slot& q = e->sl[i];
            if (i == y || !q.conv || q.active || q.paused || std::find(protect.begin(), protect.end(), i) != protect.end()) continue;
            bool backed = true;
            for (Worker* w : e->W) backed = backed && w->ss_backed(i);
            if (backed) cand.push_back(i);
        }
        std::stable_sort(cand.begin(), cand.end(), [&](int a, int b) { return kve::goes_first(FE::rank_of(*e->sl[a].conv), FE::rank_of(*e->sl[b].conv)); });
        std::vector<slotp::FbCand> fc;
        for (int i : cand) {
            const Slot& q = e->sl[i];
            slotp::FbCand f;
            f.slot = i;
            f.whole = e->budget != 0 && q.synced && q.conv->end && q.conv->toks.size() == q.hist.size();
            if (e->budget != 0 && !f.whole) {
                size_t need = 0, need_card = 0;
                e->write_need(i, need, need_card);
                const bool fits = slotp::copy_fits(e->aused(), FE::copy_have(*q.conv), need, e->incoming_bytes(n), e->eff_budget());
                f.precheck = slotp::reuse_precheck(fits, (long long)need_card, e->write_cap()) == slotp::Why::NONE;
            }
            fc.push_back(f);
        }
        const int v = slotp::lazy_fallback_pick(fc, e->budget != 0);
        if (v < 0) return -1;
        if (v == e->cs) e->drain();
        e->evict_slot(v, true, "a lazy slot could not be backed (no VRAM): a new conversation needed the slot");
        y = v;
        ctr = &e->n_dreuse;
        gline[0] = 0;
    }
    const bool grow = !e->slot_claimed(y);
    std::vector<int> pr = protect;
    pr.push_back(y);
    if (!e->ensure_region(y, n, pr)) return -1;
    if (count) {
        if (ctr) (*ctr)++;
        if (gline[0]) fputs(gline, stderr);
        e->a_peak = std::max(e->a_peak, e->claimed_n() + (grow ? 1 : 0));
    }
    return y;
}

// Prompt start, phase 1: pick the cached start (the live end of a resident sequence, a checkpoint of any
// conversation, an archived end state), get a slot + KV region for it, copy / restore what is not in place, plan
// the prefill of the rest. Returns the slot (0 with one exposed slot) or a refusal code (QE_START_*: no room, bad
// input, too long, prompts in flight; the server requeues only no room / in flight). The refusals before drain() leave
// the engine exactly as it was.
static int start_begin(void* p, const int* ids, int n, int k, unsigned long long affinity, int hint, const void* img,
                       int img_rows, const int* rope3, int delta);
// [dyn-slots-r1fix] (review L2) a request refused NO_ROOM is queued by the server and retried until room appears: the
// queued counter counts it once (keyed by its tokens' hash, its length and its affinity), whatever refused it
int qe_start_begin(void* p, const int* ids, int n, int k, unsigned long long affinity, int hint, const void* img,
                   int img_rows, const int* rope3, int delta) {
    FE* e = (FE*)p;
    const int y = start_begin(p, ids, n, k, affinity, hint, img, img_rows, rope3, delta);
    // [dyn-slots-r2fix] (review L3) distinct prompts (same tokens, length and affinity count once: two clients sending one
    // prompt at once are one entry); a parked reply's resume (qe_unpark) is not a queued request
    if (!e->dyn_serving || e->resume_mode || (y != QE_START_NO_ROOM && y < 0)) return y;
    uint64_t key = 1469598103934665603ull ^ (uint64_t)n * 0x9E3779B97F4A7C15ull ^ affinity;
    for (int i = 0; i < n && i < 4096; i++) key = (key ^ (uint32_t)ids[i]) * 1099511628211ull;
    if (y >= 0) {
        e->q_keys.erase(key);
    } else if (e->q_keys.insert(key).second) {
        e->n_dqueue++;
        if (e->q_keys.size() > 4096) e->q_keys.clear();  // (keys of requests that were cancelled while queued)
    }
    return y;
}
static int start_begin(void* p, const int* ids, int n, int k, unsigned long long affinity, int hint, const void* img,
                       int img_rows, const int* rope3, int delta) {
    FE* e = (FE*)p;
    if ((int)e->pfs.size() >= e->max_pf) return QE_START_BUSY;  // prompts in flight
    if (n <= 0) return QE_START_BAD_INPUT;
    if (n + 2 > qe_max_context(p)) return QE_START_TOO_LONG;
    if (int b = check_ids(ids, n); b >= 0) {  // would read past the embedding table
        fprintf(stderr, "[qflash] start: prompt token %d is %d, outside the vocabulary [0, %d)\n", b, ids[b], VOCAB);
        return QE_START_BAD_INPUT;
    }
    int img_cnt = 0;
    for (int i = 0; i < n; i++) img_cnt += ids[i] >= kImgToken;
    static const bool pptp_img = env_int("QE_PPTP_IMG", 0) != 0;  // (pairs with the vision caps of server/engine.py: both flip together)
    if (flash_pp::pptp_image_refused(img_cnt, e->ppb != nullptr, e->ppb ? e->ppb->nstage() : 0, e->ng, pptp_img)) {
        fprintf(stderr, "[qflash] start: image prompts are not supported with FLASH_PAR=pptp; run with FLASH_PAR=tp or pp (or QE_PPTP_IMG=1)\n");
        return QE_START_BAD_INPUT;
    }
    if (img_cnt != img_rows || (img_cnt && (!img || !rope3))) {
        fprintf(stderr, "[qflash] start: %d image rows in the prompt, %d embeddings%s\n", img_cnt, img_rows,
                img_cnt && !rope3 ? ", no positions" : "");
        return QE_START_BAD_INPUT;
    }
    const double ts0 = FE::now_ms();  // phases of a slow start (log line below)
    if (e->dk && e->dk_prepare(ids, n)) return QE_START_DISK;  // (a conversation being read back: nothing changed here)
    e->drain();
    const double ts_drain = FE::now_ms();
    e->no_ahead = false;
    const long long sk = e->steer_key();  // qe_set_steering before the start (the server sets it for every request)
    e->k = std::max(0, std::min(k, std::min(e->kmax, MAXP - 1)));  // (a verify step holds <= MAXP rows: re-review R3)
    if (e->k > 0) for (int r = 0; r < e->ng; r++) e->W[r]->dfl_set_mtp_k(e->k);  // [q35-dflash-build] (host-side value)
    FE::Pf pf;
    pf.t_begin = FE::now_ms();
    FE::Src s = e->best(ids, n, false);
    if (!e->budget && s.c && !s.live) s = FE::Src{};  // archive off: only a live sequence is reused
    const double ts_best = FE::now_ms();
    const char* src = "new";  // where the start resumed (slow-start log)
    bool l_ck = false;         // the resume point L is a checkpoint the conversation keeps ([qfn-ck-near])
    double ms_save = 0, ms_pin = 0;

    if (img_cnt && s.L > 0) {
        // (QE_PPTP_IMG) resuming an image prompt from a cached prefix whose resume point is at or before the
        // prompt's last image row embeds image rows from i0 > 0: a shape no RESUMED image start ever ran (a
        // fresh start ran the identical (6259, 1933) micro-batch and survived; the fatal configuration is the
        // intersection with the just-restored prefix — 2026-11-20 stage-0 async launch failure, mechanism
        // unpinned; see flash_pp::pptp_img_reuse_refused). Prefill from 0 instead: the shape of every healthy
        // image prompt.
        int last_img = -1;
        for (int i = n - 1; i >= 0; i--)
            if (ids[i] >= kImgToken) { last_img = i; break; }
        if (flash_pp::pptp_img_reuse_refused(img_cnt, e->ppb != nullptr, e->ppb ? e->ppb->nstage() : 0, e->ng, pptp_img, s.L, last_img))
            s = FE::Src{};
    }
    e->hold = s.c;
    int L = 0, y = -1;
    e->last_copied = 0;
    e->last_from_archive = false;
    auto new_conv = [&](const FE::Src* from) -> Conv* {
        Conv d;
        d.id = e->next_id++;
        d.steer = sk;
        if (from) {
            kve::fork_from(d, *from->c, ids, from->L);
            // [dyn-slots-r1fix] (review M2) the turn count follows the lineage (a client that edits history forks every turn);
            // [dyn-slots-r2fix] (review M4) only its own lineage: a fork past the system end (hint) that keeps at least half of
            // the source's conversation part. A one-shot sharing another conversation's system prompt starts at 0 (else a burst
            // of them all looked warm and grew); the affinity cannot tell them apart (it is the system prompt's hash)
            const Conv& fc = *from->c;
            const long long src_tok = fc.slot >= 0 ? (long long)e->sl[fc.slot].hist.size() : (long long)fc.toks.size();
            d.turns = slotp::inherit_turns(from->L, hint, src_tok, fc.turns);
        }
        e->convs.push_back(std::move(d));
        return &e->convs.back();
    };
    Conv* target = nullptr;
    if (s.c && s.live) {  // the live end of a resident sequence: in place
        y = s.c->slot;
        L = s.L;
        target = s.c;
        src = "live end";
        {
            const double tp = FE::now_ms();
            if (!e->ensure_region(y, n, {y})) return e->hold = nullptr, -1;
            pf.ms_pool = FE::now_ms() - tp;
        }
        e->bind(y);
        // the live end before the turn extends it stays a checkpoint (a later fork of the same history, e.g. Claude
        // Code's progress summary, or the conversation's own next turn after such a fork, resumes from it): the end
        // state archived in idle time when there is one, else saved now (~70 MB per card); not for a parked reply's resume
        if (e->budget && !e->resume_mode) {
            Slot& q0 = e->sl[y];
            std::shared_ptr<State> st;
            const double tv = FE::now_ms();
            if (q0.synced && s.c->end && s.c->end->pos == (int)q0.hist.size()) st = s.c->end;
            else st = e->save_state(y, true, 4);
            ms_save = FE::now_ms() - tv;
            if (st) {
                st->kind = 4;
                e->add_ck(s.c, st);
                l_ck = true;
            }
        }
    } else if (s.c && s.c->slot >= 0) {  // a checkpoint of a resident sequence: its KV rows copied D2D into a new slot
        const int x = s.c->slot;
        const double t0 = FE::now_ms();
        y = acquire_slot(e, n, {x});
        pf.ms_pool = FE::now_ms() - t0;  // (may evict + archive another slot)
        L = s.L;
        src = y < 0 ? "same slot" : "other slot";
        l_ck = true;  // (s.st: a checkpoint of s.c, forked into the new conversation)
        if (y < 0) {  // no other slot (e.g. FLASH_MAX_SEQS=1): in place, the slot's conversation stays archived only
            if (e->sl[x].active) return e->hold = nullptr, -1;
            if (e->budget && !e->sl[x].synced) e->sync(x);
            y = x;
            if (!e->ensure_region(y, n, {y})) return e->hold = nullptr, -1;
            e->bind(y);
        } else {
            const int fb = e->sl[x].base, tb = e->sl[y].base;
            e->bind(y);
            e->job = [&](int r) { e->W[r]->kv_claim(L); e->W[r]->kv_move(fb, tb, L); e->W[r]->dfl_copy(x, y); };  // ([q35-dfl-ctx] + the drafter ring)
            e->run("acquire_slot");
        }
        const bool pend = s.st->pend;
        e->xfer(*s.st, [&](int r, std::vector<Worker::Piece>& ps) { e->W[r]->state_pieces_of(y, pend, ps, true); }, false);
        e->each([&](Worker* w) { w->set_slot_prev_m(y, pend ? s.st->prev_m : 0); }, "set_prev_m");
        if (y == x) e->sl[y].hist.resize(L);
        else e->sl[y].hist.assign(e->sl[x].hist.begin(), e->sl[x].hist.begin() + L);
        target = new_conv(&s);
        if (y == x) {  // the old conversation left the slot
            Conv* old = s.c;
            old->slot = -1;
            // (states past its archived rows serve no restore now, as in evict_slot; KV in RAM after drop_rows: none at all)
            if (!e->sl[x].synced) kve::cut(*old, old->kv_n);
            if (!kve::reachable(*old) || !e->budget) e->forget(old);
            e->sl[y].conv = nullptr;
        }
        e->last_copied = L;
        e->n_restore++;
        pf.ms_restore = FE::now_ms() - t0 - pf.ms_pool;
    } else if (s.c) {  // archived: KV segments + state from host memory
        const double t0 = FE::now_ms();
        y = acquire_slot(e, n, {});
        if (y < 0) return e->hold = nullptr, -1;
        pf.ms_pool = FE::now_ms() - t0;
        L = s.L;
        e->bind(y);
        std::vector<Seg*> use;
        for (auto& g : s.c->segs)
            if (g->t0 < L) use.push_back(g.get());
        e->job = [&](int r) { e->W[r]->kv_claim(L); e->W[r]->dfl_forget(y); };  // ([q35-dfl-ctx] no drafter rows from the archive)
        e->run("acquire_slot");
        const int b = e->sl[y].base;
        // only the positions < L: a segment can reach far past them (a conversation archived at 138K, a 25K prompt
        // resuming at its system-end checkpoint) and the new region is sized for this prompt only; the whole segment
        // wrote past the region's end into the next slot's KV / live expert-cache slots (or past the pool)
        for (Seg* g : use) e->xfer_part(*g, b, g->t0, g->t1, L);
        const bool pend = s.st->pend;
        e->xfer(*s.st, [&](int r, std::vector<Worker::Piece>& ps) { e->W[r]->state_pieces_of(y, pend, ps, true); }, false);
        e->each([&](Worker* w) { w->set_slot_prev_m(y, pend ? s.st->prev_m : 0); }, "set_prev_m");
        e->sl[y].hist.assign(s.c->toks.begin(), s.c->toks.begin() + L);
        if (s.st == s.c->end) {  // the whole conversation continues
            target = s.c;
            // (a refused write leaves states and rows past its last end: they belong to the old branch, this turn may differ)
            kve::cut(*s.c, L);
            // as on the live path: the end before this turn extends it stays a checkpoint (a reply cut by the caller
            // before the engine's last step leaves an end state that is not a prefix of the next turn; the next turn
            // then resumes here instead of from scratch)
            if (s.st->kind != 4 && s.st->kind != 6 && !e->resume_mode) {  // (a parked reply's resume: no turn end)
                s.st->kind = 4;
                e->add_ck(s.c, s.st);
            }
            // (a kind 4 / 6 end read back from disk is not in the checkpoint list: keep the old stops then, review L1)
            l_ck = std::find(s.c->ck.begin(), s.c->ck.end(), s.st) != s.c->ck.end();
        } else {
            target = new_conv(&s);
            l_ck = true;
        }
        src = "archive";
        e->last_copied = L;
        e->last_from_archive = true;
        e->n_restore++;
        pf.ms_restore = FE::now_ms() - t0 - pf.ms_pool;
    } else if (s.pin) {  // a pinned system prefix: its KV rows + state from host memory, a new conversation shares them
        const double t0 = FE::now_ms();
        // acquire_slot may evict a slot -> sync -> new_blob -> mem_guard -> drop_pin under host-memory pressure: the
        // pin is held until the start has copied it (issue #3 D1: s.pin was read after it could have been erased)
        e->hold_pin = s.pin;
        struct Unhold { FE* e; ~Unhold() { e->hold_pin = nullptr; } } unhold{e};
        y = acquire_slot(e, n, {});
        if (y < 0) return e->hold = nullptr, -1;
        pf.ms_pool = FE::now_ms() - t0;
        Pin& pn = *s.pin;
        L = s.L;
        src = "pinned prefix";
        l_ck = true;
        e->bind(y);
        e->job = [&](int r) { e->W[r]->kv_claim(L); e->W[r]->dfl_forget(y); };  // ([q35-dfl-ctx])
        e->run("acquire_slot");
        e->xfer_part(*pn.kv, e->sl[y].base, 0, L, L);
        e->xfer(*pn.st, [&](int r, std::vector<Worker::Piece>& ps) { e->W[r]->state_pieces_of(y, false, ps, true); }, false);
        e->each([&](Worker* w) { w->set_slot_prev_m(y, 0); }, "set_prev_m");
        e->sl[y].hist.assign(pn.toks.begin(), pn.toks.end());
        target = new_conv(nullptr);
        target->segs.push_back(pn.kv);
        target->kv_n = L;
        target->ck.push_back(pn.st);
        pn.used = ++e->tick;
        e->n_pin_hit++;
        e->last_copied = L;
        e->last_from_archive = true;
        e->n_restore++;
        pf.ms_restore = FE::now_ms() - t0 - pf.ms_pool;
        if (e->log) fprintf(stderr, "[qflash] archive: slot %d starts from the pinned system prefix (%d tokens, %.1f ms)\n", y, L,
                            pf.ms_restore);
    } else {
        y = acquire_slot(e, n, {});
        if (y < 0) return e->hold = nullptr, -1;
        e->bind(y);
        e->job = [&](int r) { e->W[r]->reset_slot(y); e->W[r]->dfl_forget(y); };  // ([q35-dfl-ctx])
        e->run("acquire_slot");
        e->sl[y].hist.clear();
        target = new_conv(nullptr);
    }
    e->hold = nullptr;
    // [q35-dfl-rev M4] the drafter choice (DFlash2 / MTP picker) belongs to the conversation: kept only for the live end of
    // the slot's own conversation, reset for every other start (a new conversation from a pinned prefix / checkpoint /
    // another slot's rows, or a conversation read back into a slot another one held); every rank at the same point
    if (!(s.c && s.live) && e->W[0]->dfl_on()) e->each([&](Worker* w) { w->dfl_new_conv(y); }, "dfl_new_conv");
    const double ts_src = FE::now_ms();
    Slot& q = e->sl[y];
    if (q.conv != target) q.synced = false;
    q.conv = target;
    target->slot = y;
    q.dirty = false;
    q.bhist = -1;
    q.synced = false;
    q.used = target->used = ++e->tick;
    e->last_idle_s = target->t_used > 0 ? FE::now_ms() / 1e3 - target->t_used : -1;
    target->t_used = FE::now_ms() / 1e3;
    if (!e->resume_mode) target->turns++;  // [dyn-slots-r1]
    target->affinity = affinity;
    if (!e->budget) {  // archive off: forget the conversations without a slot
        for (auto it = e->convs.begin(); it != e->convs.end();)
            it = it->slot < 0 ? e->convs.erase(it) : std::next(it);
        target->ck.clear();
    }
    // a start resumed exactly at its system end from a conversation's checkpoint: that prefix is pinned if it is not yet
    // (the pin was dropped, or the checkpoint predates it)
    if (e->pin_budget && hint == L && L > 0 && !s.pin && !s.live && s.st && !s.st->pend) {
        const double tq = FE::now_ms();
        e->pin_prefix(y, L, s.st);
        ms_pin = FE::now_ms() - tq;
    }
    e->last_reused = L;
    pf.src_kind = src;
    pf.src_conv = s.c ? s.c->id : -1;
    pf.src_st = s.live ? nullptr : s.st;
    if (!strcmp(src, "archive")) {  // (the archived segments it read; target may be s.c itself: its own copy)
        for (auto& g : s.c->segs) if (g->t0 < L) pf.src_segs.push_back(g);
    } else if (s.pin) {
        pf.src_segs.push_back(s.pin->kv);
    }
    pf.reused = L;
    pf.copied = e->last_copied;
    pf.from_archive = e->last_from_archive;
    pf.idle_s = e->last_idle_s;
    pf.on = true;
    pf.slot = y;
    q.rb_pos = -1;
    q.want_drafts = false;
    // a new request starts unconstrained, also on the devices (evict_slot / qe_reset clear only the host flag)
    q.con = false;
    q.fz.clear(), q.fi = 0;  // [forced-batch]
    q.ppb_out.clear();
    q.pen = false;  // set_sampling (next) turns the penalty off; qe_set_penalty after it
    q.ban = false;  // a new request starts without a token ban (qe_ban_tokens after start_begin sets it again)
    q.cut = -1;     // [q4-tc-batch] (qe_cut_after after start_begin sets it again)
    q.lp = false;
    q.lpb = q.lp_bstep = false;  // [q4-logprobs-batch]
    q.dr_h = -1;                 // [q4-stop-ahead]
    if (q.nolk) {
        q.nolk = false;
        e->each([&](Worker* w) { w->set_no_lookup(y, false); }, "set_no_lookup");
    }
    // the slot's steering flag follows its conversation's key (device flag at a fixed address: no graph changes)
    int sv, smd, slo, shi;  // the slot's steering follows its conversation's key
    float ssc;
    FE::steer_unkey(target->steer, sv, smd, slo, shi, ssc);
    // (the device ban row is cleared here whatever the host flag says: evict_slot / qe_reset / a faulted or paused
    // release reset only the host flag, review tool_choice_ban H1; a no-op until the first ban of the process)
    e->job = [&](int r) {
        e->W[r]->set_constrained(y, false);
        e->W[r]->set_steer_slot(y, sv, smd, slo, shi, ssc);
        e->W[r]->set_ban(y, nullptr, 0);
    };
    e->run("acquire_slot");
    q.active = true;  // taken (not evicted by another start) until released
    q.paused = false;
    if (e->W[0]->kv_stream()) e->update_top();  // KV in RAM: block-cache entries sized to the active regions
    q.admit = ++e->admit_tick;
    pf.ids.assign(ids, ids + n);
    pf.n = n;
    pf.i = L;
    pf.hint = hint;
    // multimodal prompt: image rows into the image table (after the rows of other image prompts in flight), device
    // ids, positions; the slot's RoPE shift (0: text) and no chunk table of an earlier prompt
    if (img_cnt) {
        int base = 0;
        for (auto& x : e->pfs)
            if (x.img_n) base = std::max(base, x.img0 + x.img_n);
        if ((size_t)(base + img_cnt) > e->img_cap) {
            // (mode B: the micro-batches of other prompts in the stage queues read the old table until it is replaced)
            if (e->ppb)
                for (auto& x : e->pfs) e->ppb_quiesce(x.slot, false);
            const size_t cap = std::max<size_t>(base + img_cnt, 2 * e->img_cap);
            bf16* t = nullptr;
            CUDA_CHECK(cudaSetDevice(e->devs[0]));
            CUDA_CHECK(cudaHostAlloc((void**)&t, cap * H * sizeof(bf16), cudaHostAllocMapped | cudaHostAllocPortable));
            if (base) memcpy(t, e->img, (size_t)base * H * sizeof(bf16));
            e->job = [&](int r) { e->W[r]->set_image_table(t); };
            e->run("acquire_slot");
            if (e->img) CUDA_CHECK(cudaFreeHost(e->img));
            e->img = t;
            e->img_cap = cap;
        }
        memcpy(e->img + (size_t)base * H, img, (size_t)img_cnt * H * sizeof(bf16));
        pf.dev.assign(ids, ids + n);
        for (int i = 0, j = 0; i < n; i++)
            if (ids[i] >= kImgToken) pf.dev[i] = kImgToken + base + j++;
        pf.r3.assign(rope3, rope3 + 3 * (size_t)n);
        pf.img0 = base;
        pf.img_n = img_cnt;
    } else {
        delta = 0;
    }
    e->job = [&](int r) { e->W[r]->set_rope_slot(y, delta); e->W[r]->set_rope_chunk(y, 0, 0, nullptr); };
    e->run("acquire_slot");
    if (e->budget) {  // checkpoints of the committed state: the system end (hint), every ckpt_every, the prompt end - 1
        std::vector<int> c;
        if (hint > L && hint < n && hint >= e->ckpt_min) c.push_back(hint);
        // the divergence point from a known sequence (a third prompt sharing it resumes there)
        if (s.maxm > L + e->ckpt_min && s.maxm < n - 1) c.push_back(s.maxm);
        // ([qfn-ck-near]) not one within ckpt_min rows past a resumed start L > 0: L is a checkpoint already (the live end
        // kept above, the archived end, the copied checkpoint or the pinned prefix), and such a stop would cut a short
        // append into a few-row batch (a whole weight read) + the rest (90K + 1,024: 13 + 1,012 rows, TTFT 180 -> 211 ms).
        // A later prompt that diverges there resumes at most ckpt_min rows earlier. FLASH_CKPT_NEAR=1: the old stops
        static const bool near_ok = env_int("FLASH_CKPT_NEAR", 0);
        if (e->ckpt_every > 0)
            for (int q2 = (L / e->ckpt_every + 1) * e->ckpt_every; q2 < n - 1; q2 += e->ckpt_every)
                if (near_ok || !l_ck || L == 0 || q2 >= L + e->ckpt_min) c.push_back(q2);
        if (n - 1 - L >= e->end_cut) c.push_back(n - 1);  // a shorter rest is cheaper to redo than to split off
        // [qfn-ttft-pe] the prompt end itself: the state after all n rows is the slot's state when the prefill ends (no
        // batch cut), saved as a checkpoint. The next turn of a client that sends another assistant text than the reply
        // (or drops its reasoning) resumes here; before, a turn of fewer than end_cut new rows left no state past its
        // start and the next turn recomputed it (agent replay: 283 old rows per turn at 1 in flight, 335 at 16).
        // A conversation keeps only its latest such state (kind 7; kve::add_ck). FLASH_CKPT_PE=0: off
        static const bool pe = env_int("FLASH_CKPT_PE", 1) != 0;
        if (pe && n > L) c.push_back(n);
        // [ckpt-tail] the last ckpt_tail message starts past L + ckpt_min ([qfn-ck-near]: no short split of an append; a
        // later prompt that changes such a message resumes at most ckpt_min rows earlier, at L)
        pf.marks.clear();
        // (review M3: where every prefill batch restages the host-backed experts, > 10 GB of them on a card (2 cards), a stop
        // costs a batch: 2 cards TP, cold 67K multi-message prompt 10.9 -> 11.6 s (a tail turn 10.3 -> 0.95 s); there the
        // states are planned only with FLASH_CKPT_TAIL_SNAP=1; 3 cards (3-6 GB) +50-80 ms per stop: on)
        bool tail_on = e->ckpt_tail > 0 && (e->tail_snap || e->tail_cheap());
        if (e->ckpt_tail > 0 && (int)tail_on != e->tail_state) {  // (review2 Low 3: the 10 GB rule switched at runtime, e.g. VRAM pressure)
            fprintf(stderr, "[qflash] message-start checkpoints %s (host-backed experts per card %s 10 GB)\n", tail_on ? "on again" : "off",
                    tail_on ? "<=" : ">");
            e->tail_state = tail_on;
        }
        for (int i = n - 1 - e->tail_skip; tail_on && i > L + e->ckpt_min && (int)pf.marks.size() < e->ckpt_tail; i--)
            if (ids[i] == e->ckpt_mark && i != hint) { pf.marks.push_back(i); c.push_back(i); }
        std::sort(c.begin(), c.end());
        c.erase(std::unique(c.begin(), c.end()), c.end());
        pf.cks = c;
    }
    {  // expert cache: per-request summary of the previous generation (server log), then fresh counters (here, on a
       // start that goes ahead: a refused start retried while others decode neither prints nor resets them)
        static const bool lg = env_int("FLASH_EC_LOG", 1);
        if (!e->ppb) {
            if (lg && e->W[0]->ec_stats().dec_steps > 0) fprintf(stderr, "[qflash] %s\n", ec_summary(e->W).c_str());
        } else if (lg) {  // (stats read on the stage threads: prompts in flight use the workers)
            long long ds = 0;
            e->each([&](Worker* w) { if (w == e->W[0]) ds = w->ec_stats().dec_steps; }, "ec_stats");
            if (ds > 0) {
                std::string sm;
                e->each([&](Worker* w) { if (w == e->W[0]) sm = ec_summary(e->W); }, "ec_stats");
                fprintf(stderr, "[qflash] %s\n", sm.c_str());
            }
        }
        e->each([](Worker* w) { w->ec_reset_stats(); }, "ec_reset");
    }
    {  // a start that held the caller (the server's scheduler loop) long: where the time went
        static const double slow = env_double("FLASH_START_SLOW_MS", 200.0);
        const double t1 = FE::now_ms();
        if (slow > 0 && t1 - ts0 >= slow)
            fprintf(stderr, "[qflash] slow start: slot %d, %d tokens, %d reused (%s): %.0f ms = disk check + drain %.0f, lookup %.0f, "
                    "slot + copy %.0f (pool %.0f, restore %.0f, live-end save %.0f), setup %.0f (prefix pin %.0f)\n", y, n, L, src,
                    t1 - ts0, ts_drain - ts0, ts_best - ts_drain, ts_src - ts_best, pf.ms_pool, pf.ms_restore, ms_save, t1 - ts_src,
                    ms_pin);
    }
    e->pfs.push_back(std::move(pf));
    e->last_pf_slot = y;
    return e->batch_api ? y : 0;
}

static void take_ck(FE* e, const FE::Pf& pf, int pos) {
    const int kind = ck_kind(e, pf, pos);
    // a conversation keeps one prompt-end state, its latest: the older one goes before the new one is written (with a
    // full archive the write would otherwise evict another conversation for a state that is dropped right after)
    if (kind == 7 && e->sl[pf.slot].conv) kve::drop_kind(*e->sl[pf.slot].conv, 7);
    // [ckpt-tail] review L1: likewise the oldest message start beyond ckpt_tail - 1 goes before the new one is written
    if (kind == 8 && e->sl[pf.slot].conv) kve::drop_oldest_kind(*e->sl[pf.slot].conv, 8, e->ckpt_tail - 1);
    auto st = e->save_state(pf.slot, false, kind);
    e->add_ck(e->sl[pf.slot].conv, st);  // (the prompt's slot: qe_prefill_multi)
    if (kind == 1) e->pin_prefix(pf.slot, pos, st);  // the system end of an agent kind: pinned outside the LRU
}

// debug, off by default: FLASH_PF_PASS_LOG=1 prints every prefill pass (rows, prompts, wall ms); FLASH_PROF_PF=a,b:
// cudaProfilerStart before pass a, Stop after pass b (1-based, nsys --capture-range=cudaProfilerApi)
struct PfPassMark {
    static long long& count() { static long long c = 0; return c; }
    static const std::pair<long long, long long>& range() {  // FLASH_PROF_PF=a,b (parsed once)
        static const std::pair<long long, long long> r = [] {
            long long a = -1, b = -1;
            if (const char* v = env_str("FLASH_PROF_PF")) sscanf(v, "%lld,%lld", &a, &b);
            return std::make_pair(a, b);
        }();
        return r;
    }
    double t0 = 0;
    const FE* e;
    int rows, nprompts;
    PfPassMark(const FE* fe, int r, int np) : e(fe), rows(r), nprompts(np) {
        ++count();
        if (count() == range().first) { sync_all(); cudaProfilerStart(); }
        if (log_on()) t0 = now_s();
    }
    ~PfPassMark() {
        if (log_on()) fprintf(stderr, "[pfpass] %lld: %d rows, %d prompts, %.1f ms\n", count(), rows, nprompts, (now_s() - t0) * 1e3);
        if (count() == range().second) { sync_all(); cudaProfilerStop(); }
    }
    // issue #79: a pass's work is still queued when its job returns; Start / Stop after every card finished (as
    // flash_main.cpp FLASH_PROF_BATCHES), else the capture ends at the launch frontier (a fixed head of the pass)
    void sync_all() const {
        int cur = -1;
        cudaGetDevice(&cur);
        for (int d : e->devs) { cudaSetDevice(d); cudaDeviceSynchronize(); }
        if (cur >= 0) cudaSetDevice(cur);
    }
    static bool log_on() { static const bool l = env_int("FLASH_PF_PASS_LOG", 0) != 0; return l; }
    static double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
};

// Prompt start, phase 2: prefill up to `budget` more tokens (batches); 1 when the prompt is done
int qe_prefill_more_slot(void* p, int slot, int budget) {
    FE* e = (FE*)p;
    FE::Pf* pp = e->pf_of(slot);
    if (!pp) return 1;
    auto& pf = *pp;
    if (e->ppb) return ppb_more(e, pf, budget >= (1 << 30));
    if (e->pph) {
        // [q4-d3poll] the pipeline / D3 driver still runs this prompt: answered without a bind (the decode slot stays
        // bound, a step launched ahead stays in flight); as pp_step: nothing decoded since the last poll -> wait a little
        if (pp_running(e, pf.slot)) {
            PpHy& h = *e->pph;
            std::unique_lock<std::mutex> lk(h.mu);
            if (e->pp_idle_polls++ > 0) h.cv.wait_for(lk, std::chrono::milliseconds(20), [&] { return h.st != 1; });
            if (h.st == 1) return 0;
        }
        e->drain();  // the start / hand-over / TP rows below: nothing launched ahead in flight (pf_ahead_ok)
    }
    CpHostHold cp_hold(e, pf.slot, "another prompt's TP prefill");  // [win-d3-excl]
    if (e->cs != pf.slot) e->bind(pf.slot);
    {
        const unsigned* mh = e->S().con ? e->mh(e->cs) : nullptr;  // constrained: mask 0 serves the prompt's last chunk
        e->job = [&](int r) { e->W[r]->ws_ensure(); if (mh) e->W[r]->upload_mask(mh, 1); };  // after batched steps the slot's state is in its storage
        e->run("qe_prefill_more_slot");
    }
    if (e->pph) {  // FLASH_PAR=pp_prefill: a long prompt prefills in the pipeline
        const int r = pp_step(e, pf);
        if (r >= 0) return r;
    }
    const int n = pf.n;
    const int* ids = pf.ids.data();
    const int* dids = pf.dev.empty() ? ids : pf.dev.data();  // what the devices embed (image rows: table rows)
    const int* r3 = pf.r3.empty() ? nullptr : pf.r3.data();
    const int pslot = pf.slot;
    auto& hist = e->S().hist;
    static const bool pfb = !(env_int("FLASH_PFB", 1) == 0);
    // big batches (past pf_batch_base(), buffers borrowed from the expert cache) only when the chunk budget asks for
    // them: the server's 2048-token chunks keep the base batch
    const bool big = pfb && budget > e->W[0]->pf_batch_base() - PFM;
    if (big && !pf.pack_tried) {  // [q4-d3-nan-rev M1] once per prompt: pack the regions down if that frees the KV tails
        pf.pack_tried = true;
        if (e->pack_for_big(pslot) && e->cs != pslot) e->bind(pslot);
    }
    // [q4-d3-nan-rev L4] bounded by the prompt's own end too (prefill_batch's CHECK counts the same position)
    const int B = pfb ? (big ? pf_batch_all(e->W, (long long)e->sl[pslot].base * e->period + n) : e->W[0]->pf_batch_base()) : 0;
    int done_tok = 0;
    while (pf.i < n && done_tok < budget) {
        const int i = pf.i;
        int m;
        if (pfb) m = e->W[0]->pf_batch_rows(n - i, B);  // nominal batch B - PFM; a tail of <= PFM rows joins the last one
        else m = std::min(PFM, n - i);
        while (!pf.cks.empty() && pf.cks.front() <= i) pf.cks.erase(pf.cks.begin());
        if (!pf.cks.empty() && pf.cks.front() < i + m) m = pf.cks.front() - i;  // a batch ends at the next checkpoint
        for (int j = 0; j < m; j++) hist.push_back(ids[i + j]);
        const bool lastb = i + m >= n;
        int o = 0, d = 0;
        if (pfb && flash_ng::RowsAhead::enabled()) ra_make(e);
        // [qfn-pf-bgap] rows from the helper (built during the previous batch from the same token window, else now),
        // then the next batch's rows start on the helper while this one runs; pinned: the ranks copy them directly
        const bf16* rws = pfb && e->ra && flash_ng::RowsAhead::enabled() ? (const bf16*)e->ra->take((int)hist.size() - m, m, hist) : nullptr;
        if (rws) {
            const bool pin = e->ra->host_pinned(rws);
            if (!lastb) {  // the next batch as this loop would cut it (same budget; another one is checked by take)
                const int i2 = i + m;
                int m2 = e->W[0]->pf_batch_rows(n - i2, B);
                for (int c : pf.cks) if (c > i2) { if (c < i2 + m2) m2 = c - i2; break; }
                const int h2 = (int)hist.size(), s0 = std::max(0, h2 - 2);  // (window: hist's last 2 + the next batch's prompt tokens)
                std::vector<int> win(hist.begin() + s0, hist.end());
                win.insert(win.end(), ids + i2, ids + i2 + m2);
                e->ra->ahead_win(h2, m2, std::move(win));
            }
            std::vector<int> mt;
            if (e->k > 0)
                for (int j = 0; j < m; j++) mt.push_back(i + j + 1 < n ? dids[i + j + 1] : -1);  // last: the sampled token (device)
            e->job = [&](int r) {
                int oo, dd = -2;
                if (r3) e->W[r]->set_rope_chunk(pslot, i, m, r3);
                e->W[r]->prefill_batch(dids + i, i, m, rws, &oo, e->k > 0 ? mt.data() : nullptr, lastb, &dd, pin);
                if (r == 0) { o = oo; d = dd; }
            };
            {
                PfPassMark pm(e, m, 1);
                e->run("qe_prefill_more_slot");
            }
            if (e->k > 0) {
                if (d == -2) {  // MTP fill not in the batch (one chunk): separate pass
                    if (lastb) mt[m - 1] = o;
                    e->job = [&](int r) { int dd; e->W[r]->prefill_batch_mtp(mt.data(), i, m, &dd); if (r == 0) d = dd; };
                    e->run("qe_prefill_more_slot");
                }
                if (lastb) pf.drafts = {d};
            }
            pf.nxt = o;
            pf.i = i + m;
            done_tok += m;
            if (!pf.cks.empty() && pf.cks.front() == pf.i) {
                take_ck(e, pf, pf.i);
                pf.cks.erase(pf.cks.begin());
            }
            continue;
        }
        std::vector<bf16> rows((size_t)m * H);
        ngram_rows(e->ht, hist, (int)hist.size() - m, m, rows.data());
        if (pfb) {  // batched prefill (MoE half over the whole batch), then the MTP fill
            std::vector<int> mt;
            if (e->k > 0)
                for (int j = 0; j < m; j++) mt.push_back(i + j + 1 < n ? dids[i + j + 1] : -1);  // last: the sampled token (device)
            e->job = [&](int r) {
                int oo, dd = -2;
                if (r3) e->W[r]->set_rope_chunk(pslot, i, m, r3);
                e->W[r]->prefill_batch(dids + i, i, m, rows.data(), &oo, e->k > 0 ? mt.data() : nullptr, lastb, &dd);
                if (r == 0) { o = oo; d = dd; }
            };
            {
                PfPassMark pm(e, m, 1);
                e->run("qe_prefill_more_slot");
            }
            if (e->k > 0) {
                if (d == -2) {  // MTP fill not in the batch (one chunk): separate pass
                    if (lastb) mt[m - 1] = o;
                    e->job = [&](int r) { int dd; e->W[r]->prefill_batch_mtp(mt.data(), i, m, &dd); if (r == 0) d = dd; };
                    e->run("qe_prefill_more_slot");
                }
                if (lastb) pf.drafts = {d};
            }
        } else {  // prefill chunks (rows committed at once), MTP KV in the same pass
            std::vector<int> ch(dids + i, dids + i + m);
            std::vector<int> mt;
            for (int j = 0; j < m; j++) mt.push_back(i + j + 1 < n ? dids[i + j + 1] : -1);
            if (e->k > 0 && !lastb) {
                e->job = [&](int r) { if (r3) e->W[r]->set_rope_chunk(pslot, i, m, r3); int oo, dd; e->W[r]->prefill(ch.data(), i, m, rows.data(), &oo, mt.data(), &dd); if (r == 0) { o = oo; d = dd; } };
                e->run("qe_prefill_more_slot");
            } else {
                e->job = [&](int r) { if (r3) e->W[r]->set_rope_chunk(pslot, i, m, r3); int oo; e->W[r]->prefill(ch.data(), i, m, rows.data(), &oo, nullptr, nullptr); if (r == 0) o = oo; };
                e->run("qe_prefill_more_slot");
                if (e->k > 0) {  // the last row's MTP token is the first generated one
                    mt[m - 1] = o;
                    e->job = [&](int r) { int dd; e->W[r]->prefill_mtp(mt.data(), i, m, &dd); if (r == 0) d = dd; };
                    e->run("qe_prefill_more_slot");
                }
            }
            if (lastb && e->k > 0) pf.drafts = {d};
        }
        pf.nxt = o;
        pf.i = i + m;
        done_tok += m;
        if (!pf.cks.empty() && pf.cks.front() == pf.i) {
            take_ck(e, pf, pf.i);
            pf.cks.erase(pf.cks.begin());
        }
    }
    return pf.i >= n ? 1 : 0;
}
int qe_prefill_more(void* p, int budget) { return qe_prefill_more_slot(p, -1, budget); }  // the newest prompt

// Several prompts in flight, one batch (batched-prefill): rows of the prompts on `slots` (in that order: the first get their
// rows first) up to `budget` rows (big batches as qe_prefill_more_slot when the budget asks for them). Each prompt's rows
// end at its next checkpoint, as on its own; a long prompt takes whole PFM chunks of what is left. The mixer runs per
// prompt, the MoE half once for all (each expert group read once per batch instead of once per prompt). Text prompts
// only (image rows / a RoPE shift, constrained requests: their own batches). done[i] = 1: prompt i is complete
// (qe_start_finish_slot next). Returns how many prompts got rows; 0 = no shared batch (fewer than 2 prompts fit, or
// FLASH_PF_MULTI=0): the caller prefills them one by one.
// 1: prefill passes are bound by copying the host-backed experts (the copies of one pass take longer than a base batch
// computes: > ~8 GB per card at ~25 GB/s, 2 cards; 3 cards hold <= ~5 GB host-backed): the server then runs the large
// batch whenever nothing decodes, also while requests wait (2 GPUs, 8 x 16K burst: +45 %; 3 GPUs: -2 % on average)
int qe_prefill_pass_bound(void* p) {
    FE* e = (FE*)p;
    if (e->ppb) return 0;  // (mode B: the pipeline sizes its own micro-batches)
    long long mx = 0;
    for (int r = 0; r < e->ng; r++) mx = std::max(mx, e->W[r]->cold_bytes());
    return mx > (8LL << 30) ? 1 : 0;
}

int qe_prefill_multi_caps(void* p, const int* slots, int nslots, int budget, int* done, const int* caps);
int qe_prefill_multi(void* p, const int* slots, int nslots, int budget, int* done) {
    return qe_prefill_multi_caps(p, slots, nslots, budget, done, nullptr);
}

// caps (may be null): caps[i] > 0 bounds the rows prompt i takes in this batch (whole PFM chunks, >= PFM; the server's
// row share of a long prompt that leads a shared batch, the rest of the batch goes to the prompts after it)
int qe_prefill_multi_caps(void* p, const int* slots, int nslots, int budget, int* done, const int* caps) {
    FE* e = (FE*)p;
    for (int i = 0; i < nslots; i++) done[i] = 0;
    if (e->ppb) {  // mode B: the prompts flow through the stage queues together (cross-request pipelining)
        int any = 0;
        for (int i = 0; i < nslots; i++) {
            FE::Pf* pf = e->pf_of(slots[i]);
            if (!pf) continue;
            any++;
            if (pf->job && pf->job->done.load()) { ppb_finish(e, *pf); done[i] = 1; }
            else if (!pf->job && pf->i >= pf->n) done[i] = 1;
        }
        if (!any) return 0;
        bool fin = false;
        for (int i = 0; i < nslots; i++) fin |= done[i] != 0;
        if (!fin) {  // nothing done yet: submit, wait a little for the first one
            FE::Pf* pf = e->pf_of(slots[0]);
            if (pf && ppb_more(e, *pf, false)) done[0] = 1;
            for (int i = 1; i < nslots; i++)
                if (FE::Pf* x = e->pf_of(slots[i]); x && x->job && x->job->done.load()) { ppb_finish(e, *x); done[i] = 1; }
        }
        return any;
    }
    static const bool on = env_int("FLASH_PF_MULTI", 1) != 0;
    static const bool pfb = !(env_int("FLASH_PFB", 1) == 0);
    if (!on || !pfb || !e->batch_api || nslots < 2) return 0;
    if (e->pph)  // a prompt the pipeline has or would take: one by one (qe_prefill_more_slot picks)
        for (int i = 0; i < nslots; i++)  // (pf2c2 review L3: "would take" by pp_step's own checks, the band take aside)
            if (FE::Pf* pf = e->pf_of(slots[i])) {
                long long thr;
                if ((e->pph->st && e->pph->slot == pf->slot) || pp_may_take(e, *pf, &thr)) return 0;
            }
    CpHostHold cp_hold(e, -1, "a shared TP prefill pass");  // [win-d3-excl]
    Worker& w0 = *e->W[0];
    const int B = budget > w0.pf_batch_base() - PFM ? pf_batch_all(e->W) : w0.pf_batch_base();
    const int T = std::min(budget, B - PFM);  // nominal rows; a prompt that ends within B may take its tail too
    static const bool bound = qe_prefill_pass_bound(p) != 0;
    struct Pick { FE::Pf* pf; int idx, m; };
    std::vector<Pick> pk;
    int used = 0;
    // FLASH_PF_MULTI_MIN: a piece of fewer rows is prefilled on its own, now, not in the shared batch. Alone a piece
    // below FLASH_PF_SP_MIN rows takes the plain trunk, inside a shared batch the sequence-parallel one, so it is computed
    // differently with and without company ([qfn-boot-det] M1). Default 0 (every piece may share a batch: a burst of 8
    // short prompts TTFT about 183 vs 310 ms); with FLASH_ATTN_CHUNK=1 (full batch invariance) it defaults to FLASH_PF_SP_MIN
    static const int mmin = env_int("FLASH_PF_MULTI_MIN", env_int("FLASH_ATTN_CHUNK", 0) ? w0.pf_sp_min() : 0);
    std::vector<char> solo(nslots, 0);
    int nsolo = 0, solo_rows = 0;
    for (int i = 0; i < nslots && mmin > 0 && solo_rows < budget; i++) {  // (within the row budget: decoders wait)
        FE::Pf* pf = e->pf_of(slots[i]);
        if (!pf || pf->i >= pf->n) continue;
        while (!pf->cks.empty() && pf->cks.front() <= pf->i) pf->cks.erase(pf->cks.begin());
        int want = pf->n - pf->i;
        if (!pf->cks.empty() && pf->cks.front() < pf->i + want) want = pf->cks.front() - pf->i;
        if (want >= mmin) continue;
        done[i] = qe_prefill_more_slot(p, slots[i], want) ? 1 : 0;
        solo[i] = 1;
        nsolo++;
        solo_rows += want;
    }
    for (int i = 0; i < nslots && (int)pk.size() < Worker::PFSEG_MAX; i++) {
        FE::Pf* pf = e->pf_of(slots[i]);
        if (solo[i]) continue;
        if (!pf || pf->i >= pf->n || !pf->r3.empty() || pf->img_n || w0.rope_shift(pf->slot) || e->sl[pf->slot].con) continue;
        while (!pf->cks.empty() && pf->cks.front() <= pf->i) pf->cks.erase(pf->cks.begin());
        int want = pf->n - pf->i;
        if (!pf->cks.empty() && pf->cks.front() < pf->i + want) want = pf->cks.front() - pf->i;  // ends at the checkpoint
        if (caps && caps[i] > 0) want = std::min(want, std::max(PFM, caps[i] / PFM * PFM));
        const bool ends = pf->i + want >= pf->n;
        int m;
        if (used + want <= T || (ends && used + want <= B && want <= PFM + std::max(0, T - used))) m = want;
        else m = std::min(want, (T - used) / PFM * PFM);  // a part of a long prompt: whole chunks
        // a long prompt cut by the batch budget joins others only where passes are copy-bound (2 cards: packing saves
        // a whole pass); elsewhere it runs alone on its graph-cached batch (a shared batch with a cut part has a new
        // layout almost every time and runs eagerly: 3 GPUs 8 x 4K bursts -5..-9 %)
        if (m < want && !pk.empty() && !bound) continue;
        if (m <= 0) continue;
        pk.push_back({pf, i, m});
        used += m;
        if (used >= T) break;
    }
    // the layout must suit the collectives (units of >= 3 x cards rows ...): drop prompts from the end until it does
    while (pk.size() >= 2) {
        std::vector<int> sn;
        for (auto& x : pk) sn.push_back(x.m);
        if (w0.pf_multi_ok(sn.data(), (int)sn.size())) break;
        if (env_int("FLASH_PF_MULTI_LOG", 0)) {
            std::string d;
            for (int x : sn) d += " " + std::to_string(x);
            fprintf(stderr, "[qflash] prefill batch layout refused:%s\n", d.c_str());
        }
        pk.pop_back();
    }
    static const bool lg = env_int("FLASH_PF_MULTI_LOG", 0) != 0;
    if (pk.size() < 2) {
        if (lg) fprintf(stderr, "[qflash] prefill batch: %zu of %d prompts fit (budget %d, B %d)\n", pk.size(), nslots, budget, B);
        if (nsolo > 0 && pk.size() == 1 && solo_rows < budget) {
            // short pieces ran alone above: the one prompt left goes on alone too, in this call (else a long prompt
            // could wait as long as short pieces keep arriving: the caller prefills order[0] only on a 0 return)
            done[pk[0].idx] = qe_prefill_more_slot(p, slots[pk[0].idx], budget - solo_rows) ? 1 : 0;
            return nsolo + 1;
        }
        return nsolo;  // (the short pieces run alone above count as progress)
    }
    e->drain();
    e->no_ahead = false;
    const int ns = (int)pk.size();
    int n = 0;
    for (auto& x : pk) n += x.m;
    std::vector<Worker::PfSeg> sg(ns);
    std::vector<int> toks(n), mt;
    if (e->ra) e->ra->drop();  // ([qfn-pf-bgap] a single prompt's prefetch would hold the row workers: cancelled)
    std::vector<bf16> rows((size_t)n * H);
    if (e->k > 0) mt.resize(n);
    int r0 = 0;
    for (int j = 0; j < ns; j++) {
        FE::Pf& pf = *pk[j].pf;
        const int i = pf.i, m = pk[j].m;
        auto& hist = e->sl[pf.slot].hist;
        for (int t = 0; t < m; t++) hist.push_back(pf.ids[i + t]);
        ngram_rows(e->ht, hist, (int)hist.size() - m, m, rows.data() + (size_t)r0 * H);
        for (int t = 0; t < m; t++) {
            toks[r0 + t] = pf.ids[i + t];
            if (e->k > 0) mt[r0 + t] = i + t + 1 < pf.n ? pf.ids[i + t + 1] : -1;  // last: the sampled token (device)
        }
        sg[j] = {pf.slot, e->sl[pf.slot].base, i, m, e->W[0]->slot_prev_m(pf.slot), i + m >= pf.n};
        r0 += m;
    }
    std::vector<int> outs(ns, -1), drs(ns, -1);
    e->job = [&](int r) {
        std::vector<int> o(ns), d(ns);
        e->W[r]->prefill_multi(sg.data(), ns, toks.data(), rows.data(), e->k > 0 ? mt.data() : nullptr, o.data(), d.data());
        if (r == 0) { outs = o; drs = d; }
    };
    {
        PfPassMark pm(e, n, ns);
        e->run("qe_prefill_multi");
    }
    int k = 0;
    for (int j = 0; j < ns; j++) {
        FE::Pf& pf = *pk[j].pf;
        pf.i += pk[j].m;
        pf.n_multi++;
        if (sg[j].end) {
            pf.nxt = outs[k];
            if (e->k > 0) pf.drafts = {drs[k]};
            pf.multi_end = true;
            k++;
            done[pk[j].idx] = 1;
        }
        if (!pf.cks.empty() && pf.cks.front() == pf.i) {
            take_ck(e, pf, pf.i);
            pf.cks.erase(pf.cks.begin());
        }
    }
    if (lg) {
        std::string d;
        for (auto& x : pk) d += " " + std::to_string(x.pf->slot) + ":" + std::to_string(x.m);
        fprintf(stderr, "[qflash] prefill batch of %d prompts, %d rows (slot:rows%s)\n", ns, n, d.c_str());
    }
    return ns + nsolo;
}

// device speculative state of the bound slot from its host state (after a prefill: nothing pending)
static void spec_start(FE* e, int nxt, const std::vector<int>& first_drafts, const int* ids, int n) {
    e->sl[e->cs].ck = -1;  // [qfn-mtp-conf] the prompt end's chain: e->k drafts
    if (e->k > 0) {
        std::vector<int> drafts = first_drafts;
        if (e->ppb) drafts = e->ppb->mtp_chain(e->cs, e->sl[e->cs].base, first_drafts.at(0), n, e->k);  // (one task: chain row + chain)
        else
            for (int j = 1; j < e->k; j++) drafts.push_back(e->mtp({drafts.back()}, n + j - 1, true));
        e->each([&](Worker* w) {  // prefill committed its rows: nothing pending
            w->spec_init(nxt, drafts.data(), e->k, n, 0, ids[n - 1], n >= 2 ? ids[n - 2] : EOS);
            w->sv_set_live();
        }, "spec_start");
        if (e->ppb) e->ppb->relay_drop(e->cs);  // every stage holds this state now
        e->lk_next = 0;
        e->prev_lk = false;
        if (e->W[0]->lookup_on()) {  // history = prompt + the pending token
            std::vector<int> h(ids, ids + n);
            h.push_back(nxt);
            e->job = [&](int r) { e->W[r]->set_history(h.data(), (int)h.size(), e->k); };
            e->run("spec_start");
            e->lk_next = e->W[0]->lookup_drafts();
        }
    }
}

// Prompt start, phase 3: the first token (and the drafts of the first step)
int qe_start_finish_slot(void* p, int slot) {
    FE* e = (FE*)p;
    FE::Pf* pp = e->pf_of(slot);
    if (!pp) return -1;
    auto& pf = *pp;
    if (pf.i < pf.n) qe_prefill_more_slot(p, slot, 1 << 30);
    if (e->cs != pf.slot) e->bind(pf.slot);
    const int n = pf.n;
    bool nf;
    if (e->ppb) {
        nf = pf.pp_nf;  // (the stages' last launches belong to other slots by now)
    } else {
        e->each([&](Worker* w) { w->nf_check("prefill", n); }, "nf_check");
        nf = e->take_nf() != 0;
    }
    {  // [q4-archive-nan] test only, off: FLASH_ARCHIVE_FAULT_TEST=n fails the n-th prompt resumed from the archive as if
       // its forward were non-finite (the fault path and the source drop without a real NaN)
        static const int inj = env_int("FLASH_ARCHIVE_FAULT_TEST", 0);
        static int seen = 0;
        if (inj > 0 && !strcmp(pf.src_kind, "archive") && ++seen == inj) {
            fprintf(stderr, "[qflash] FLASH_ARCHIVE_FAULT_TEST: prompt %d of the archive-resumed ones fails as non-finite\n", inj);
            nf = true;
        }
    }
    if (nf) {  // the prompt's forward is garbage: this request fails (qe_slot_fault), the slot is freed on release
        fprintf(stderr, "[qflash] FAULT source: the prompt resumed at %d of %d tokens (%s, conversation %d, state %s pos %d kind %d%s, "
                "%zu segments)\n", pf.reused, n, pf.src_kind, pf.src_conv, pf.src_st ? "at" : "none", pf.src_st ? pf.src_st->pos : -1,
                pf.src_st ? pf.src_st->kind : -1, pf.src_st && pf.src_st->pend ? " pend" : "", pf.src_segs.size());
        if (arch_check_on()) {
            if (pf.src_st) e->arch_verify(*pf.src_st, "fault source state", -1);
            for (auto& g : pf.src_segs) e->arch_verify(*g, "fault source segment", g->t0, g->t1);
        }
        e->fault(pf.slot, "prefill", n);
        e->sl[pf.slot].f_st = pf.src_st;
        e->sl[pf.slot].f_segs = pf.src_segs;
        e->last_pf_slot = pf.slot;
        for (auto it = e->pfs.begin(); it != e->pfs.end(); ++it)
            if (&*it == pp) { e->pfs.erase(it); break; }
        return -2;
    }
    if (pf.multi_end && e->k > 0) {  // the MTP chain continues from its prompt end (kept per slot by the shared batch)
        e->job = [&](int r) { e->W[r]->rmin_load(pf.slot); };
        e->run("qe_start_finish_slot");
    }
    spec_start(e, pf.nxt, pf.drafts, pf.ids.data(), n);
    Slot& q = e->S();
    q.pending = pf.nxt;
    if (q.pen) {  // the first token (sampled at the prompt end) sits at position n
        const int t = pf.nxt;
        e->job = [&](int r) { e->W[r]->pen_host(&t, 1, n); };
        e->run("qe_start_finish_slot");
    }
    q.active = true;
    q.remain = -1;
    if (q.con) {  // the drafts made at the prompt end, for the caller to check
        int* io = e->sio(e->cs);
        io[16] = 0;
        io[0] = std::min<int>(pf.drafts.size(), 15);
        for (int i = 0; i < io[0]; i++) io[1 + i] = pf.drafts[i];
    }
    q.lk_stale = false;
    q.synced = false;
    if (pf.from_archive) {  // (default) one line per conversation restored from the host archive
        char it[24] = "n/a";
        if (pf.idle_s >= 0) snprintf(it, sizeof it, "%.1f s", pf.idle_s);
        fprintf(stderr, "[qflash] slot %d restored from archive: conversation %d, %d tokens (%d of them reused), idle %s\n", e->cs,
                q.conv ? q.conv->id : -1, n, pf.reused, it);
    }
    static const bool pft = env_str("FLASH_PFT") || (env_int("FLASH_SLOT_LOG", 0));
    if (pft)
        fprintf(stderr, "[qflash] start: %d tokens (reused %d, %s) in %.1f ms (pool %.1f, restore %.1f), slot %d [%d, %d), conversation %d, %zu known, %.2f GB host\n",
                n, pf.reused, pf.from_archive ? "archive" : pf.copied ? "checkpoint" : pf.reused ? "live" : "none",
                FE::now_ms() - pf.t_begin, pf.ms_pool, pf.ms_restore, e->cs, q.base, q.base + q.cap, q.conv->id, e->convs.size(),
                e->hpool.used() / 1e9);
    const int nxt = pf.nxt;
    e->last_pf_slot = pf.slot;  // qe_last_slot / qe_last_reused / source after a finish: that prompt's
    e->last_reused = pf.reused;
    e->last_copied = pf.copied;
    e->last_from_archive = pf.from_archive;
    for (auto it = e->pfs.begin(); it != e->pfs.end(); ++it)
        if (&*it == pp) { e->pfs.erase(it); break; }
    // an idle conversation that must leave VRAM for this reply leaves here, before its first token: at the first decode
    // step the move would stall the reply (20-26 ms after a 90K prompt)
    if (!e->ppb) e->reclaim_idle();
    return nxt;
}
int qe_start_finish(void* p) { return qe_start_finish_slot(p, -1); }
int qe_num_prefills(void* p) { return (int)((FE*)p)->pfs.size(); }
int qe_prefill_pos(void* p, int slot) { FE* e = (FE*)p; const FE::Pf* x = e->pf_of(slot); return x ? x->i : -1; }
// [q4-d3poll] 1: the slot's prompt is in the D3 driver's hands (no TP work for it until the hand-over): steps may be
// queued ahead beside it (qe_set_lookahead), its polls bind nothing
int qe_prefill_piped(void* p, int slot) { return d3_ahead_beside((FE*)p, slot) ? 1 : 0; }

// a prompt with image rows (qe_start_begin + qe_start_finish): ids >= kImgToken are image rows (content-derived ids:
// the prefix cache / archive tell images apart), img their embeddings [img_rows][2560] bf16 in prompt order, rope3 the
// (t, h, w) M-RoPE position of every prompt row, delta the position shift of the text after the prompt
int qe_start_mm(void* p, const int* ids, int n, int k, unsigned long long affinity, int hint, const void* img, int img_rows,
                const int* rope3, int delta) {
    const int y = qe_start_begin(p, ids, n, k, affinity, hint, img, img_rows, rope3, delta);
    if (y < 0) return y;  // the refusal code
    return qe_start_finish_slot(p, y);
}
int qe_start3(void* p, const int* ids, int n, int k, unsigned long long affinity, int hint) {
    const int y = qe_start_begin(p, ids, n, k, affinity, hint, nullptr, 0, nullptr, 0);
    if (y < 0) return y;  // the refusal code
    return qe_start_finish_slot(p, y);  // the slot this start took (with several slots exposed: not always 0)
}

// the next step's shape: lookup drafts (found on the device by the last step) or an MTP step; false: no room
static bool next_step(FE* e, int& ks, bool& lk, bool ahead = false) {
    lk = e->k > 0 && e->lk_next > 0 && !e->S().nolk;
    // after a lookup step the chain ran on the device when needed; [qfn-mtp-conf] after an MTP step: the drafts its
    // confidence-limited chain kept
    const Worker* wd = e->W[0];
    // [q35-dflash-build] DFlash2: the drafts the worker holds (block or MTP chain), capped below like the MTP count
    const int kd = wd->dfl_on() ? std::max(1, wd->dfl_kv()) : e->S().ck > 0 ? e->S().ck : e->k;
    ks = lk ? e->lk_next : kd;
    const int hn = e->S().hist.size();
    if (lk && hn + ks + 2 > e->ctx) { lk = false; ks = kd; }
    // the reply's limit (qe_set_limit): a step emits at most its drafts + 1 tokens, so it verifies at most remain - 1
    // drafts (an MTP step: fewer drafts than the chain made are verified, the rest never counts). Before, a step near
    // the limit could emit up to k tokens past it (QFN TP: max_tokens N gave N + 1)
    if (const int rem = e->S().remain; rem > 0 && ks > rem - 1) { lk = false; ks = std::min(kd, rem - 1); }  // (review L4: the kept count)
    // rows a step writes: an MTP step's chain writes the draft layer's K/V up to hn + ks + kc - 1, kc = max(ks, kmax) on
    // a confidence step (spec_launch's rule), ks otherwise (qfn_confk review M1 / re-review R1); a lookup step as before
    const Worker* w0 = e->W[0];
    auto need = [&](int s) {
        if (lk) return hn + s + 2;
        const bool cf = w0->conf_on() && s >= w0->conf_kmin();
        if (w0->dfl_on()) return hn + s + std::max({2, s, e->k});  // (an MTP-picked step's chain: e->k rows past them)
        return hn + s + std::max(2, cf ? std::max(s, w0->conf_kmax()) : s);
    };
    // near the context limit an MTP step that does not fit verifies fewer drafts (below kmin: no confidence chain)
    // instead of ending the reply up to kmax - ks tokens early (qfn_confk review L1)
    if (!lk) while (ks > 1 && need(ks) > e->ctx) ks--;
    const int nr = need(ks);
    if (nr > e->ctx) return false;
    // the step's rows must lie in the slot's region (grows / moves / evicts idle slots; nothing is in flight here);
    // a step launched ahead never pauses another sequence
    return ahead ? e->ensure_region(e->cs, nr, {e->cs}) : e->room_or_pause(e->cs, nr, {e->cs});
}

static int spec_step_impl(void* p, int* out);
int qe_trim(void* p, int slot, int pos);
static bool cut_tail(FE* e, int slot, const int* out, int& cnt);  // [q4-tc-batch]
void qe_step_batch(void* p, const int* slots, int n, int* out, int* cnt);
static void force_took(FE* e, Slot& q, int slot, const int* t, int n);  // [forced-batch]
// mode B, a grammar-constrained slot (structured output, the thinking budget's forced close): one step alone through the
// stages, the caller's drafts (spec_io[16..]) verified with its mask rows (qe_mask_buffer) on the last stage, accept limit
// = those drafts (the drafts never cross the forced boundary), no rounds ahead; the model's next drafts to spec_io[0..]
static int ppb_con_step(FE* e, int slot, int* out) {
    Slot& q = e->sl.at(slot);
    if (q.pending < 0 || q.fault) return 0;
    if (q.paused && !e->unpause_slot(slot, {slot})) {
        if (!e->paused_forever(q)) return 0;
        out[0] = EOS;
        return 1;
    }
    if (e->cs != slot) e->bind(slot);
    int* io = e->sio(slot);
    const unsigned* mhb = e->mh(slot);
    const int W = Worker::MASK_WORDS;
    if (e->k == 0) {  // plain decoding: the host-driven forward, mask row 0 on the last stage (the bound slot's head)
        const int hn = q.hist.size();
        if (hn + 2 > e->ctx || !e->room_or_pause(slot, hn + 2, {slot})) return 0;
        e->job = [&](int r) { if (e->W[r]->plan().last()) e->W[r]->upload_mask(mhb, 1); };  // (every head rank masks its slice)
        e->run("ppb_con_step");
        const int t = e->forward({q.pending}, hn);  // (pushes the pending token to the history)
        if (e->take_nf()) { e->fault(slot, "constrained step (pipeline)", hn); return 0; }
        if (q.pen) {
            e->job = [&](int r) { e->W[r]->pen_host(&t, 1, hn + 1); };
            e->run("ppb_con_step");
        }
        q.pending = t;
        q.synced = false;
        q.rb_pos = -1;
        if (q.remain >= 0) q.remain = std::max(0, q.remain - 1);
        out[0] = t;
        q.count_step(false, 0, 1);
        return 1;
    }
    const int kb = std::max(1, std::min({e->k, (int)Worker::MASK_ROWS - 1, MAXM - 1}));
    const int kv = std::max(0, std::min({io[16], kb, 15}));
    const int hn = q.hist.size();
    if (hn + kb + 2 > e->ctx || !e->room_or_pause(slot, hn + kb + 2, {slot})) return 0;
    // mask rows of every row of the step (kb + 1): the caller's kv + 1, the rows past the accept limit repeat row kv
    // (never emitted; a valid token keeps the MTP rows of the step in range)
    e->conmask.resize((size_t)(kb + 1) * W);
    for (int r = 0; r <= kb; r++) memcpy(e->conmask.data() + (size_t)r * W, mhb + (size_t)std::min(r, kv) * W, (size_t)W * 4);
    std::vector<int> bases(e->sl.size());
    for (size_t s = 0; s < e->sl.size(); s++) bases[s] = e->sl[s].base;
    std::vector<int> em;
    auto cont = [&](int, const int* t, int c, int*) { em.assign(t, t + c); return false; };
    PpEngine::SrvCon con;
    con.drafts = io + 17;
    con.nd = kv;
    con.mask = e->conmask.data();
    con.mrows = kb + 1;
    std::vector<char> bad(1, 0);
    e->ppb->srv_decode({slot}, bases, {kv}, kb, 1, cont, &con, &bad);
    if (bad[0]) { e->fault(slot, "constrained step (pipeline)", hn); return 0; }
    const int cnt = (int)em.size();
    if (cnt == 0) return 0;
    q.lk_stale = true; q.ck = -1;
    q.rb_pos = hn;
    q.rb_rows = cnt;
    q.hist.push_back(q.pending);
    for (int i = 0; i + 1 < cnt; i++) q.hist.push_back(em[i]);
    q.pending = em[cnt - 1];
    q.synced = false;
    q.bhist = -1;
    for (int i = 0; i < cnt; i++) out[i] = em[i];
    if (q.remain >= 0) q.remain = std::max(0, q.remain - cnt);
    q.count_step(false, kv, cnt);
    std::vector<int> row;  // the model's drafts for the next step (the last stage's row after this step)
    io[0] = 0;
    if (e->ppb->relay_row(slot, row)) {
        io[0] = std::min(e->k, 15);
        for (int i = 0; i < io[0]; i++) io[1 + i] = row[1 + i];
    }
    return cnt;
}
int qe_spec_step(void* p, int* out) {
    FE* e = (FE*)p;
    CpHostHold cp_hold(e, -1, "a step");  // [win-d3-excl]
    e->pp_idle_polls = 0;
    if (e->bin) e->drain();  // [qfn-bdec4-ahead] a batched step launched ahead: dropped before a single step
    if (e->S().fault) return 0;
    // idle conversations out of VRAM for the expert cache on the single-sequence path too (club-3090 #1928: after a
    // soak, c=1 decode at 8 slots ran with 2,158 of 9,022 cache slots, -21 %; only the batched step reclaimed)
    if (!e->ppb && !e->prefilling(e->cs)) e->reclaim_idle();
    if (!e->ppb && !e->prefilling(e->cs)) e->pre_archive();  // [dyn-slots-r1fix] (review M3)
    // the bound slot must belong to a running reply: not released, its prompt not still being prefilled (a step there
    // would continue another conversation and hand its tokens to the caller's request)
    if (e->prefilling(e->cs) || !e->S().active) {
        static long long n_bug = 0;
        static double t_bug = 0;
        n_bug++;
        if (FE::now_ms() - t_bug > 1000) {  // at most one line per second, with the count
            t_bug = FE::now_ms();
            fprintf(stderr, "[qflash] BUG: single step on slot %d (%s): no tokens; the caller must qe_resume its running "
                            "sequence first (%lld refused steps)\n", e->cs, e->prefilling(e->cs) ? "its prompt is being prefilled" : "not active", n_bug);
            fflush(stderr);
        }
        return 0;
    }
    if (e->ppb) {  // mode B: the bound slot as a batch of one (batched steps through the stages)
        const int s = e->cs;  // (a constrained slot: qe_step_batch steps it alone, after any tokens filed for it)
        int c = 0;
        qe_step_batch(p, &s, 1, out, &c);
        return c;
    }
    Slot& qf = e->S();
    const bool forced = !qf.fz.empty() && !qf.con && e->k > 0;
    if (forced) {
        // [forced-batch] a forced slot stepped alone: the constrained step the server used to plan (one-token mask rows,
        // the forced tokens as drafts, kv = min(forced left - 1, k, 7, reply limit - 1)), so its tokens and rows are the same
        const int s = e->cs, W = Worker::MASK_WORDS;
        int kv = std::max(0, std::min({(int)qf.fz.size() - qf.fi - 1, e->k, 7}));
        if (qf.remain >= 0) kv = std::max(0, std::min(kv, qf.remain - 1));
        unsigned* M = e->mh(s);
        for (int r = 0; r <= kv; r++) {
            const int t = qf.fz[qf.fi + r];
            memset(M + (size_t)r * W, 0, (size_t)W * 4);
            M[(size_t)r * W + (t >> 5)] = 1u << (t & 31);
        }
        int* io = e->sio(s);
        io[16] = kv;
        for (int i = 0; i < kv; i++) io[17 + i] = qf.fz[qf.fi + i];
        qf.con = true;
        e->job = [&](int r) { e->W[r]->set_constrained(s, true); };
        e->run("qe_spec_step");
    }
    const int n = spec_step_impl(p, out);
    if (forced) {
        Slot& q2 = e->sl[e->cs];
        q2.con = false;
        const int s = e->cs;
        e->job = [&](int r) { e->W[r]->set_constrained(s, false); };
        e->run("qe_spec_step");
    }
    if (e->take_nf()) {  // the step's rows (the bound slot's) had non-finite values: no tokens, the request fails
        e->fault(e->cs, "decode step", (int)e->S().hist.size());
        return 0;
    }
    if (forced) {
        Slot& q3 = e->S();
        // (review L2) a slot paused for good / without room ends with EOS alone: the reply ends, no forced-token mismatch
        if (n == 1 && out[0] == EOS && !q3.fz.empty() && q3.fz[q3.fi] != EOS) q3.fz.clear(), q3.fi = 0;
        else force_took(e, q3, e->cs, out, n);
    }
    return n;
}
// [q4-stop-ahead] FLASH_STOP_AHEAD=0 (review L3): a slot with stop strings is never launched ahead and a launched step is
// dropped once a stop risk is found (the take test), no drafts are taken at a step's finish, qe_set_limit drops nothing for
// such a slot (master behaviour)
static bool stop_ahead() {
    static const bool on = env_int("FLASH_STOP_AHEAD", 1) != 0;
    return on;
}
static int spec_step_impl(void* p, int* out) {
    FE* e = (FE*)p;
    Slot& q = e->S();
    if (q.pending < 0) return 0;
    q.lp_bstep = false;  // [q4-logprobs-batch] (a single step: its logits, if any, are the per-slot rows of qe_logits_read)
    if (q.paused && !e->unpause_slot(e->cs, {e->cs})) {  // stepped alone: resumes as soon as its region fits
        if (!e->paused_forever(q)) return 0;
        out[0] = EOS;
        return 1;
    }
    q.synced = false;
    if (e->k == 0) {
        if ((int)q.hist.size() + 2 > qe_max_context(p) || !e->room_or_pause(e->cs, (int)q.hist.size() + 2, {e->cs})) return 0;
        // constrained (structured output without MTP): this step's mask row 0, which the caller rewrites every step
        const unsigned* mh0 = q.con ? e->mh(e->cs) : nullptr;
        e->job = [&](int r) { e->W[r]->ws_ensure(); if (mh0) e->W[r]->upload_mask(mh0, 1); };
        e->run("spec_step_impl");
        const int pos = q.hist.size();
        const int t = e->forward({q.pending}, pos);
        if (q.pen) {
            e->job = [&](int r) { e->W[r]->pen_host(&t, 1, pos + 1); };
            e->run("spec_step_impl");
        }
        q.pending = t;
        out[0] = t;
        q.count_step(false, 0, 1);
        return 1;
    }
    if (q.con) {  // grammar-constrained: the caller's drafts (spec_io[16..]) verified with its masks, no lookahead / lookup
        e->drain();
        int* io = e->sio(e->cs);
        const unsigned* mhb = e->mh(e->cs);
        const int kv = std::max(0, std::min({io[16], e->k, 15}));
        const int hn = q.hist.size(), kk = std::max(kv, e->k);
        if (hn + kk + 2 > e->ctx || !e->room_or_pause(e->cs, hn + kk + 2, {e->cs})) return 0;
        e->job = [&](int r) {
            e->W[r]->sv_load();
            e->W[r]->upload_mask(mhb, kv + 1);
            e->W[r]->upload_drafts(io + 17, kv);
            e->W[r]->spec_launch_con(kv, e->k);
        };
        e->run("spec_step_impl");
        std::vector<int> em(MAXM + 1);
        int cnt = 0;
        e->job = [&](int r) {
            std::vector<int> v(MAXM + 1);
            const int c = e->W[r]->spec_finish(v.data());
            if (r == 0) { em = v; cnt = c; io[0] = e->W[0]->next_drafts(e->cs, e->k, io + 1); }
        };
        e->run("spec_step_impl");
        e->prev_lk = false;
        e->lk_next = 0;
        q.lk_stale = true; q.ck = -1;
        q.rb_pos = (int)q.hist.size();
        q.rb_rows = cnt;
        q.hist.push_back(q.pending);
        for (int i = 0; i + 1 < cnt; i++) q.hist.push_back(em[i]);
        q.pending = em[cnt - 1];
        for (int r = 0; r < e->ng; r++) e->W[r]->set_prev_m(cnt);
        for (int i = 0; i < cnt; i++) out[i] = em[i];
        if (q.remain >= 0) q.remain = std::max(0, q.remain - cnt);
        q.count_step(false, kv, cnt);
        return cnt;
    }
    if (!e->inflight) {  // the slot's speculative state may be in its stash (batched steps / a switch)
        e->job = [&](int r) { e->W[r]->sv_load(); };
        e->run("spec_step_impl");
        if (q.lk_stale) {
            q.lk_stale = false;
            e->lk_next = 0;
            e->prev_lk = false;
            if (e->W[0]->lookup_on()) {
                std::vector<int> h = q.hist;
                h.push_back(q.pending);
                e->job = [&](int r) { e->W[r]->set_history(h.data(), (int)h.size(), e->k); };
                e->run("spec_step_impl");
                e->lk_next = e->W[0]->lookup_drafts();
            }
        }
    }
    int ks;
    bool lk;
    if (e->inflight) {  // launched ahead by the previous call
        ks = e->ahead_ks;
        lk = e->ahead_lk;
    } else {
        if (!next_step(e, ks, lk)) return 0;
        e->job = [&](int r) { e->W[r]->spec_launch(ks, lk); };
        e->run("spec_step_impl");
    }
    e->inflight = false;
    std::vector<int> em(MAXM + 1);
    int cnt = 0;
    // [q4-stop-ahead] stop strings: the next step's drafts read with the finish (the stream is idle then), so qe_drafts
    // answers for a step launched ahead without waiting for it (and with its drafts, not those of the step after it)
    const bool wd = q.want_drafts && stop_ahead();
    const int hw = e->hw();
    std::vector<int> drb(MAXM - 1);  // (vtok_ holds MAXM ints: the pending token + MAXM - 1 drafts)
    e->job = [&](int r) {
        std::vector<int> v(MAXM + 1);
        const int c = e->W[r]->spec_finish(v.data());
        if (r == 0) { em = v; cnt = c; }
        if (wd && r == hw) e->W[r]->next_drafts(e->cs, MAXM - 1, drb.data());
    };
    e->run("spec_step_impl");
    q.ck = e->W[0]->conf_next(-1);  // [qfn-mtp-conf] (-1: not a confidence step)
    e->prev_lk = lk;
    e->lk_next = e->W[0]->lookup_drafts();
    // processed now: the previous pending token + the accepted drafts (all emitted tokens but the last)
    q.rb_pos = (int)q.hist.size();
    q.rb_rows = cnt;
    q.hist.push_back(q.pending);
    for (int i = 0; i + 1 < cnt; i++) q.hist.push_back(em[i]);
    q.pending = em[cnt - 1];
    for (int r = 0; r < e->ng; r++) e->W[r]->set_prev_m(cnt);
    for (int i = 0; i < cnt; i++) out[i] = em[i];
    if (q.remain >= 0) q.remain = std::max(0, q.remain - cnt);  // 0: exhausted (-1: no limit)
    // [q4-tc-batch] the slot's cut token (qe_cut_after): the step's tokens end there; the caller changes the slot's
    // decoding next (nothing launched ahead)
    const int cnt0 = cnt;
    const bool cut = q.cut >= 0 && q.fz.empty() && cut_tail(e, e->cs, out, cnt);
    // (review L5: after the cut; [q4-dfl-adapt] review L1: a DFlash2-managed step's verified count, which can be 0 while ks is 1)
    q.count_step(lk, e->W[0]->dfl_on() && !lk ? e->W[0]->dfl_lkv() : ks, cnt);
    if (wd && cnt == cnt0) {  // [q4-stop-ahead] (review M1: as many as the next step may verify: lookup, DFlash, MTP chain)
        q.dr = drb, q.dr_h = (int)q.hist.size(), q.dr_p = q.pending;
        const Worker* w0 = e->W[0];
        q.dr_n = std::min(MAXM - 1, std::max({e->k, e->lk_next, w0->dfl_on() ? w0->dfl_kv() : 0, q.ck}));
    }
    // lookahead: queue the next step now, so the GPU runs it while the caller handles these tokens. Not after an
    // end token, past the reply's limit, near a stop string (qe_set_no_ahead) or while a prefill waits.
    bool eos = cut;
    for (int i = 0; i < cnt; i++) eos |= out[i] == EOS || out[i] == EOS + 2;
    static const bool la_env = env_int("FLASH_LOOKAHEAD", 1);
    if (la_env && e->lookahead && !e->no_ahead && !eos && q.remain != 0 && pf_ahead_ok(e)) {
        int ks2;
        bool lk2;
        if (next_step(e, ks2, lk2, true)) {
            e->job = [&](int r) { e->W[r]->spec_launch(ks2, lk2); };
            e->run("spec_step_impl");
            e->inflight = true;
            e->ahead_ks = ks2;
            e->ahead_lk = lk2;
        }
    }
    return cnt;
}

// ---- batch tier: several slots in one step
// mode B: the slots in groups through the stages (PpEngine::srv_decode), up to FLASH_PPB_ROUNDS (default 4; one slot:
// FLASH_PPB_ROUNDS1, default 2) steps per call while no prompt is being prefilled, so the pipeline fills and drains once
// per call instead of once per step. A slot stops early at an end token, its limit (qe_set_limit), a stop risk
// (qe_set_no_ahead: one step, the last is undoable as in TP), 64 tokens, or when its region has no room for more rows.
static int brows(FE* e, const Slot& q, int kb, int& lim, int nrun);
static void brows_fit(std::vector<int>& rows, std::vector<int>& lims, int kb, int n);

namespace {
struct LkStats {
    unsigned long long steps = 0, lookup_steps = 0, drafts_offered = 0, drafts_accepted = 0;
    unsigned long long rows = 0, match_sum = 0, match_max = 0, uploads = 0, upload_bytes = 0;
};
LkStats g_lkst;
void lkstats_maybe_log(FE* e) {
    static const int every = env_int("FLASH_LK_STATS_EVERY", 256);
    static const bool on = env_int("FLASH_LK_STATS", 0) != 0;
    static unsigned long long last_print = 0;
    if (!on || every <= 0 || g_lkst.steps < last_print + (unsigned long long)every) return;
    last_print = g_lkst.steps;
    static LkStats prev;
    LkStats w;
    w.steps = g_lkst.steps - prev.steps;
    w.lookup_steps = g_lkst.lookup_steps - prev.lookup_steps;
    w.drafts_offered = g_lkst.drafts_offered - prev.drafts_offered;
    w.drafts_accepted = g_lkst.drafts_accepted - prev.drafts_accepted;
    w.rows = g_lkst.rows - prev.rows;
    w.match_sum = g_lkst.match_sum - prev.match_sum;
    w.uploads = g_lkst.uploads - prev.uploads;
    w.upload_bytes = g_lkst.upload_bytes - prev.upload_bytes;
    prev = g_lkst;
    const double share = w.steps ? (double)w.lookup_steps / w.steps : 0.0;
    const double acc = w.drafts_offered ? (double)w.drafts_accepted / w.drafts_offered : 0.0;
    const double rows_per_step = w.steps ? (double)w.rows / w.steps : 0.0;
    const double match_mean = w.lookup_steps ? (double)w.match_sum / w.lookup_steps : 0.0;
    const int ch = e ? e->W[0]->corpus_head() : 0;
    unsigned long long cpk = 0;
    long long pk = 0;
    int chh = 0;
    if (e)
        for (int r = 0; r < e->ng; r++) {
            cpk += e->W[r]->batch_corpus_picks();
            pk += e->W[r]->batch_picks();
            if (r + 1 == e->ng) chh = e->W[r]->corpus_head();
        }
    static unsigned long long last_cpk = 0;
    const unsigned long long wcpk = cpk - last_cpk;
    last_cpk = cpk;
    fprintf(stderr, "[lkstats] corpus=%d corpusf=%d picks=%lld corpus_picks=%llu steps=%llu lookup_share=%.3f offered=%llu accepted=%llu accept_rate=%.3f "
                    "rows/step=%.2f match_mean=%.1f match_max=%llu uploads=%llu upload_mb=%.1f\n",
            ch, chh, pk, wcpk, w.steps, share, w.drafts_offered, w.drafts_accepted, acc,
            rows_per_step, match_mean, g_lkst.match_max, w.uploads, w.upload_bytes / 1048576.0);
}
}
static void ppb_step(FE* e, const std::vector<int>& run, std::vector<int> lims, const std::vector<int>& idx, int kb, const int* slots, int n,
                     int* out, int* cnt) {
    const int nr = run.size();
    static const bool pplk = env_int("FLASH_PP_LOOKUP", 0) != 0;
    e->ppb_kb = kb;
    if (kb == 0) {  // no drafts (k = 0): host-driven forwards through the stages, one slot at a time
        for (int j = 0; j < nr; j++) {
            Slot& q = e->sl[run[j]];
            if (e->cs != run[j]) e->bind(run[j]);
            if ((int)q.hist.size() + 2 > e->ctx) { out[idx[j] * 64] = EOS; cnt[idx[j]] = 1; continue; }
            const int pos = q.hist.size();
            const int t = e->forward({q.pending}, pos);
            if (q.pen) {
                e->job = [&](int r) { e->W[r]->pen_host(&t, 1, pos + 1); };
                e->run("ppb_step");
            }
            q.pending = t;
            q.synced = false;
            q.rb_pos = -1;
            if (q.remain >= 0) q.remain = std::max(0, q.remain - 1);
            out[idx[j] * 64] = t;
            cnt[idx[j]] = 1;
            q.count_step(false, 0, 1);
        }
        return;
    }
    // persistent pipeline (no prompt in flight; FLASH_PPB_PERSIST=0: rounds per call as before)
    static const bool persist = env_int("FLASH_PPB_PERSIST", 1) != 0;
    if (persist && e->pfs.empty()) {
        // the slots' region room first (a move settles the pipeline: its steps go to ppb_out, returned below)
        static const int AH = std::max(1, env_int("FLASH_PPB_AHEAD", 4));
        const int ahmax = std::max(1, std::min(AH, 64 / (kb + 1) - 1));
        const std::vector<int> prot(slots, slots + n);
        std::vector<PpEngine::BgReq> req(nr);
        std::vector<char> hold(nr);
        for (int j = 0; j < nr; j++) {
            Slot& q = e->sl[run[j]];
            hold[j] = q.noahead || q.want_drafts;  // stop strings: one step per call (the server checks the drafts first)
            const int ah = hold[j] ? 1 : ahmax;
            const int dp = std::max((int)q.hist.size(), e->ppb->bg_pos(run[j]));
            const int rw = pplk ? std::max(kb + 1, e->W[0]->blk_lmax() + 1) : kb + 1;
            const int need = std::min(e->ctx, dp + (ah + 1) * rw + 2);
            e->ensure_region(run[j], need, prot);
        }
        std::vector<int> bases(e->sl.size());
        for (size_t s = 0; s < e->sl.size(); s++) bases[s] = e->sl[s].base;
        std::vector<int> rows(nr, kb + 1);
        if (pplk && kb > 0 && e->W[0]->batch_lookup()) {
            static const int lkctx0 = env_int("FLASH_PP_LK_CTX", 0);
            for (int j = 0; j < nr; j++) {
                const int s = run[j];
                Slot& q = e->sl[s];
                if (q.bhist == (int)q.hist.size() + 1 || !e->ppb->bg_at_host(s)) continue;
                std::vector<int> h = q.hist;
                h.push_back(q.pending);
                if (lkctx0 > 0 && (int)h.size() > lkctx0) h.erase(h.begin(), h.end() - lkctx0);
                e->job = [&](int r) { e->W[r]->set_bhist(s, h.data(), (int)h.size()); };
                e->run("ppb_step");
                q.bhist = (int)q.hist.size() + 1;
                q.blk = 0;
                g_lkst.uploads++;
                g_lkst.upload_bytes += (unsigned long long)h.size() * sizeof(int) * (unsigned long long)e->ng;
            }
            for (int j = 0; j < nr; j++) rows[j] = brows(e, e->sl[run[j]], kb, lims[j], nr);
            brows_fit(rows, lims, kb, 0);  // (mode B: DECM rows)
        }
        for (int j = 0; j < nr; j++) {
            Slot& q = e->sl[run[j]];
            PpEngine::BgReq& r = req[j];
            r.slot = run[j];
            r.rem = q.remain;
            r.lim = lims[j];
            r.rows = rows[j];
            r.ahead = hold[j] ? 1 : ahmax;
            r.pos = (int)q.hist.size();
            r.room = std::min(e->ctx, q.cap * e->period - e->reserve);
        }
        if (!e->ppb->bg_run(req, kb, bases)) {  // k or a base changed under running members: settle, start again
            e->ppb_settle();
            for (int j = 0; j < nr; j++) req[j].pos = (int)e->sl[run[j]].hist.size(), req[j].rem = e->sl[run[j]].remain;
            CHECK(e->ppb->bg_run(req, kb, bases), "flash pipeline: persistent decode refused after a settle");
        }
        std::vector<int> em(nr, 0);
        for (int j = 0; j < nr; j++) {
            Slot& q = e->sl[run[j]];
            const int i = idx[j];
            if (!q.ppb_out.empty()) {  // filed at a settle: these first (the slot already runs again)
                cnt[i] = std::min<int>(64, q.ppb_out.size());
                std::copy(q.ppb_out.begin(), q.ppb_out.begin() + cnt[i], out + i * 64);
                q.ppb_out.erase(q.ppb_out.begin(), q.ppb_out.begin() + cnt[i]);
                continue;
            }
            PpEngine::BgTake t;
            {
                FE::WaitMon wm(e, "mode B decode wait (bg_take)");
                t = e->ppb->bg_take(run[j], hold[j]);
            }
            e->ppb_apply(run[j], t, out + i * 64, &cnt[i]);
            if (q.fault) cnt[i] = 0;
            em[j] = cnt[i];
        }
        if (pplk) {
            g_lkst.steps += e->ppb_lk.steps;
            g_lkst.lookup_steps += e->ppb_lk.lookup;
            g_lkst.drafts_offered += e->ppb_lk.offered;
            g_lkst.drafts_accepted += e->ppb_lk.accepted;
            g_lkst.rows += e->ppb_lk.rows;
            g_lkst.match_sum += e->ppb_lk.match;
            if (e->ppb_lk.match_max > g_lkst.match_max) g_lkst.match_max = e->ppb_lk.match_max;
            e->ppb_lk = FE::PpbLk();
            lkstats_maybe_log(e);
        }
        return;
    }
    static const int R0 = std::max(1, env_int("FLASH_PPB_ROUNDS", 4)), R1 = std::max(1, env_int("FLASH_PPB_ROUNDS1", 2));
    const int R = e->pfs.empty() ? (nr == 1 ? R1 : R0) : 1;
    std::vector<int> rmax(nr, 1);
    const std::vector<int> prot(slots, slots + n);
    for (int j = 0; j < nr && R > 1; j++) {
        Slot& q = e->sl[run[j]];
        const int need = (int)q.hist.size() + R * (kb + 1) + 2;
        if (!q.noahead && need <= e->ctx && e->ensure_region(run[j], need, prot)) rmax[j] = std::min(R, 64 / (kb + 1));
    }
    std::vector<int> bases(e->sl.size());
    for (size_t s = 0; s < e->sl.size(); s++) bases[s] = e->sl[s].base;
    std::vector<std::vector<int>> toks(nr), steps(nr);
    std::vector<int> rem(nr);
    for (int j = 0; j < nr; j++) rem[j] = e->sl[run[j]].remain;
    auto cont = [&](int j, const int* t, int c, int* lim) {  // (the last stage's thread)
        for (int i = 0; i < c; i++) toks[j].push_back(t[i]);
        steps[j].push_back(c);
        bool eos = false;
        for (int i = 0; i < c; i++) eos |= t[i] == EOS || t[i] == EOS + 2;
        if (rem[j] >= 0) rem[j] = std::max(0, rem[j] - c);
        *lim = rem[j] > 0 ? std::min(kb, rem[j] - 1) : kb;
        return !eos && rem[j] != 0 && (int)steps[j].size() < rmax[j] && (int)toks[j].size() + kb + 1 <= 64;
    };
    std::vector<char> bad(nr, 0);
    std::vector<int> rows(nr, kb + 1), lkm(nr, 0);
    static const int lkctx = env_int("FLASH_PP_LK_CTX", 0);
    if (pplk && kb > 0 && e->W[0]->batch_lookup()) {
        for (int s : run) {
            Slot& q = e->sl[s];
            const int want = (int)q.hist.size() + 1;
            if (q.bhist == want) continue;
            std::vector<int> h = q.hist;
            h.push_back(q.pending);
            if (lkctx > 0 && (int)h.size() > lkctx) h.erase(h.begin(), h.end() - lkctx);
            e->job = [&](int r) { e->W[r]->set_bhist(s, h.data(), (int)h.size()); };
            e->run("ppb_step");
            q.bhist = want;
            q.blk = 0;
            g_lkst.uploads++;
            g_lkst.upload_bytes += (unsigned long long)h.size() * sizeof(int) * (unsigned long long)e->ng;
        }
        for (int j = 0; j < nr; j++) rows[j] = brows(e, e->sl[run[j]], kb, lims[j], nr);
        brows_fit(rows, lims, kb, 0);  // (mode B: DECM rows)
    }
    e->ppb->srv_decode(run, bases, lims, kb, R, cont, nullptr, &bad, pplk ? &rows : nullptr, pplk ? &lkm : nullptr);
    for (int j = 0; j < nr; j++)  // non-finite rows: only their slots fail
        if (bad[j]) e->fault(run[j], "batch step (pipeline)", (int)e->sl[run[j]].hist.size());
    if (pplk) lkstats_maybe_log(e);
    for (int j = 0; j < nr; j++) {
        Slot& q = e->sl[run[j]];
        const int i = idx[j];
        if (q.fault) { cnt[i] = 0; continue; }
        const bool lkrows = pplk && kb > 0 && lkm[j] > kb;
        size_t at = 0;
        for (int m : steps[j]) {
            q.rb_pos = (int)q.hist.size();
            q.rb_rows = m;
            q.hist.push_back(q.pending);
            for (int t = 0; t + 1 < m; t++) q.hist.push_back(toks[j][at + t]);
            q.pending = toks[j][at + m - 1];
            q.count_step(lkrows, lims[j], m);
            if (lkrows) {
                q.blk_last = lims[j];
                q.blk_full = m - 1 >= lims[j];
            }
            at += m;
        }
        q.synced = false;
        q.lk_stale = true; q.ck = -1;
        q.bhist = (pplk && kb > 0 && e->W[0]->batch_lookup() && q.bhist >= 0) ? q.bhist + (int)toks[j].size() : -1;
        q.blk = pplk ? lkm[j] : 0;
        q.remain = rem[j];
        if (pplk) {
            g_lkst.steps++;
            g_lkst.rows += (unsigned long long)rows[j];
            g_lkst.match_sum += (unsigned long long)lkm[j];
            if ((unsigned long long)lkm[j] > g_lkst.match_max) g_lkst.match_max = (unsigned long long)lkm[j];
            if (lkrows) {
                g_lkst.lookup_steps++;
                g_lkst.drafts_offered += (unsigned long long)(rows[j] - 1);
                {
                    const unsigned long long off = (unsigned long long)(rows[j] - 1);
                    const unsigned long long em  = (unsigned long long)(toks[j].size() - 1);
                    g_lkst.drafts_accepted += em < off ? em : off;
                }
            }
        }
        for (size_t t = 0; t < toks[j].size(); t++) out[i * 64 + t] = toks[j][t];
        cnt[i] = (int)toks[j].size();
    }
}
void qe_set_concurrent(void*, int) {}
void qe_resume(void* p, int slot) {
    FE* e = (FE*)p;
    if (e->cs != slot) e->bind(slot);
}
// one speculative step of n active slots together: out[i * 64 ..] gets cnt[i] tokens of slots[i]
// FLASH_PROF_STEPS=a,b: cudaProfilerStart before batched step a, Stop before step b (nsys capture range); every batched
// launch counts, also one launched ahead ([qfn-bdec4-ahead] review L4)
static void prof_steps_tick() {
    static long long bstep = 0, pa = -1, pb = -1;
    static bool init = false;
    if (!init) { init = true; if (const char* v = env_str("FLASH_PROF_STEPS")) sscanf(v, "%lld,%lld", &pa, &pb); }
    if (bstep == pa || bstep == pb) {
        if (bstep == pa) cudaProfilerStart(); else cudaProfilerStop();
    }
    bstep++;
}
// the tokens of one finished batched launch (nr segments) into the slots' histories and the caller's arrays
// [forced-batch] a forced segment's accept limit: never past its forced tokens (nor the reply's limit)
static void fcap(FE*, const Slot& q, int& lim) {
    if (q.fz.empty()) return;
    lim = std::max(0, std::min(lim, (int)q.fz.size() - q.fi - 1));
    if (q.remain > 0) lim = std::min(lim, q.remain - 1);
}
// [forced-batch] per row of a launch: the forced output token (-1: none); rows past a segment's accept limit repeat its
// last forced token (never emitted; valid ids). Returns false when no segment is forced (fo unused)
static bool bfo(FE* e, const int* sl, int n, const int* rows, const int* lims, std::vector<int>& fo) {
    fo.clear();
    bool any = false;
    for (int j = 0; j < n; j++) {
        const Slot& q = e->sl[sl[j]];
        for (int i = 0; i < rows[j]; i++) fo.push_back(q.fz.empty() ? -1 : q.fz[q.fi + std::min(i, lims[j])]);
        any |= !q.fz.empty();
    }
    return any;
}
// [forced-batch] a step's tokens of a forced slot: they must be its next forced tokens; the sequence ends when all came
static void force_took(FE* e, Slot& q, int slot, const int* t, int n) {
    if (q.fz.empty()) return;
    for (int i = 0; i < n; i++) {
        if (q.fi < (int)q.fz.size() && t[i] == q.fz[q.fi]) { q.fi++; continue; }
        fprintf(stderr, "[qflash] BUG: forced tokens of slot %d: token %d where %d was forced (%d of %zu); forcing ends\n", slot,
                t[i], q.fi < (int)q.fz.size() ? q.fz[q.fi] : -1, q.fi, q.fz.size());
        q.fz.clear(), q.fi = 0;
        return;
    }
    if (q.fi >= (int)q.fz.size()) q.fz.clear(), q.fi = 0;
    (void)e;
}
// returns true when a slot's cut token ended its tokens ([q4-tc-batch]: no step launched ahead then)
static bool bapply(FE* e, const int* grun, const int* glim, const int* gidx, int nr, const std::vector<int>& o,
                   const std::vector<int>& c, int* out, int* cnt) {
    if (const unsigned long long bad = e->take_nf()) {  // rows with non-finite values: their sequences fail, the others go on
        for (int j = 0; j < nr; j++) {
            const int r0 = e->W[0]->batch_row0(j);
            const unsigned long long rows = guard_rows(r0, glim[j]);  // ([scale-m64] 64-bit: up to 64 rows)
            if (bad & rows) e->fault(grun[j], "batch step", (int)e->sl[grun[j]].hist.size());
        }
    }
    const int kb = e->W[0]->batch_rps() - 1;
    bool cut = false;
    for (int j = 0; j < nr; j++) {
        Slot& q = e->sl[grun[j]];
        const int i = gidx[j], m = c[j];
        if (q.fault) { cnt[i] = 0; continue; }
        const bool forced = !q.fz.empty();
        q.rb_pos = (int)q.hist.size();
        q.rb_rows = m;
        q.hist.push_back(q.pending);
        for (int t = 0; t + 1 < m; t++) q.hist.push_back(o[(size_t)j * 64 + t]);
        q.pending = o[(size_t)j * 64 + m - 1];
        q.synced = false;
        q.lk_stale = true; q.ck = -1;
        // the devices appended the emitted tokens (lookup on and k > 0); [q4int2-review M6] at k = 0 they do not (F3):
        // the next k > 0 step uploads the history again
        q.bhist = (kb > 0 && e->W[0]->batch_lookup() && q.bhist >= 0) ? q.bhist + m : -1;
        if (q.remain >= 0) q.remain = std::max(0, q.remain - m);
        for (int t = 0; t < m; t++) out[i * 64 + t] = o[(size_t)j * 64 + t];
        cnt[i] = m;
        // [q35-lookup] a segment with more rows than k + 1 verified long lookup drafts (counted as lookup)
        const bool lkrows = q.fz.empty() && e->W[0]->batch_row0(j + 1) - e->W[0]->batch_row0(j) > kb + 1;
        force_took(e, q, grun[j], out + i * 64, m);
        q.blk = e->W[0]->batch_lk(j);
        q.blk_last = lkrows ? glim[j] : 0;
        q.blk_full = lkrows && m - 1 >= glim[j];
        if (!forced && q.cut >= 0) cut |= cut_tail(e, grun[j], out + i * 64, cnt[i]);  // [q4-tc-batch]
        q.count_step(lkrows, glim[j], cnt[i]);  // (review L5: after the cut, the undone rows are not counted)
        q.lp_bstep = q.lpb && !q.con;  // [q4-logprobs-batch] (its rows: Worker::lp_top)
        // [q4-stop-ahead] the next step's drafts (this step's copy of the speculative row; not after a cut undid rows)
        if (q.want_drafts && cnt[i] == m && e->W[0]->fin_rows()) {
            const int* row = e->W[0]->fin_row(grun[j]);
            q.dr.assign(row + 1, row + MAXM);  // (as the single path: MAXM - 1 drafts)
            q.dr_h = (int)q.hist.size(), q.dr_p = q.pending;
            // (review M1) the next segment verifies up to its long lookup drafts (brows: q.blk, never more), else kb
            q.dr_n = std::min(MAXM - 1, std::max({e->k, kb, q.blk}));
        }
        if (q.con) {  // [q4-grammar-batch] a constrained segment: the model's next drafts for the caller's plan (spec_io[0..])
            int* io = e->sio(grun[j]);
            // (review L4) a cut that undid rows: the device's drafts follow the dropped tokens (qe_trim reset the state)
            io[0] = kb > 0 && cnt[i] == m ? e->W[0]->next_drafts(grun[j], std::min(kb, 15), io + 1) : 0;
            io[16] = 0;  // (the caller plans the next step's drafts)
        }
    }
    return cut;
}
// [q35-lookup] rows of a slot's next batched segment: 1 + kb, or 1 + its long lookup drafts (FLASH_BLK_HI > 0) while the
// devices' batched history is current; lim: its accept limit
static void fcap(FE* e, const Slot& q, int& lim);
static int brows(FE* e, const Slot& q, int kb, int& lim, int nrun) {
    lim = q.remain > 0 ? std::min(kb, q.remain - 1) : kb;
    if (!q.fz.empty()) {  // [forced-batch] a forced segment: as many forced tokens as a constrained step verifies (k + 1, at most 8)
        // (review L3: 7 rows whatever k is tried; QFN k = 3, club N=8: round 3 TTFT 533 -> 806..839 ms, agg 870 -> 674..681
        // tok/s, likely the extra batch graph shapes (forced 8 rows next to 4-row segments); Qwen4 TP2 N=8 only +0.6 %)
        const int full = std::max(kb, std::min(e->k, 7));
        lim = full;
        fcap(e, q, lim);
        // (review L4) the last chunk keeps the full row count (rows past lim repeat the last forced token, never
        // accepted): no extra batch graph shapes; fewer only at the context end
        return 1 + std::max(lim, std::min(full, e->ctx - (int)q.hist.size() - 2));
    }
    if (e->W[0]->blk_hi() <= 0 || q.blk <= kb || q.nolk || q.bhist != (int)q.hist.size() + 1) return kb + 1;
    // FLASH_BLK_L0 > 0: the first long-lookup step of a run verifies L0 drafts, each fully accepted one doubles it (up
    // to what the match found): a copy that breaks off early costs few rows (every row pulls experts for the batch)
    static const int l0 = env_int("FLASH_BLK_L0", 0);
    int L = q.blk;
    if (e->ppb) {
        const int cap = lkb::cap(DECM, nrun, kb);
        if (L > cap) L = cap;
    }
    if (l0 > 0) L = std::min(L, q.blk_full ? std::max(l0, 2 * q.blk_last) : l0);
    if (q.remain > 0) L = std::min(L, q.remain - 1);
    L = std::min(L, e->ctx - (int)q.hist.size() - 2);  // (near the context end: fewer drafts, never an early end)
    // (review M1) draft counts in steps of 4: few total-row shapes, so few cached batch graphs (the copy continues
    // past the cut almost always; the next step takes the rest)
    static const int lq = std::max(1, env_int("FLASH_BLK_Q", 4));  // (1: any count)
    L = L / lq * lq;
    if (L <= kb) return kb + 1;
    lim = L;
    return 1 + std::max(kb, L);
}
// [scale-m64] rows of one batched launch of n sequences: DECM (the decode kernels) up to DECM / 2 sequences, so steps of
// <= 16 sequences keep their shapes (lookup drafts included); more sequences: FLASH_BATCH_ROWS (Qwen4 default MAXM: the
// rows past DECM run on the row-generic kernels; Flash-Next default DECM, not measured there)
static int brows_max(int n) {
    // (review M2) the batch-invariant mode (FLASH_MOE_DN_FX / FLASH_ATTN_CHUNK: a row's result must not depend on the
    // step's row count) keeps DECM rows: the wide path's gathered MoE and pf2 HC are not batch-invariant
    static const bool binv = env_int("FLASH_MOE_DN_FX", env_int("FLASH_ATTN_CHUNK", 0)) != 0;
#ifdef QE_Q35
    static const int br = binv ? DECM : std::clamp(env_int("FLASH_BATCH_ROWS", MAXM), DECM, MAXM);
#else
    static const int br = binv ? DECM : std::clamp(env_int("FLASH_BATCH_ROWS", DECM), DECM, MAXM);
#endif
    return n > DECM / 2 ? br : DECM;
}
// the rows of all segments within the launch's budget: the longest lookup segments shrink first (down to kb + 1)
static void brows_fit(std::vector<int>& rows, std::vector<int>& lims, int kb, int n) { lkb::fit(rows, lims, kb, brows_max(n)); }
// [qfn-bdec4-ahead] after a batched step of every listed slot in one launch: queue the next one now, so the GPU runs it
// while the caller handles these tokens (the c=1 lookahead of spec_step_impl for batched steps). Not after an end token,
// at a reply's limit, when a stop string may begin in this step (qe_set_no_ahead; [q4-stop-ahead]: a slot with stop
// strings goes ahead otherwise, its next drafts already on the host for qe_drafts), with a prompt being prefilled, without
// room for the next rows, or after a fault. The next qe_step_batch with the same slot list takes it; anything else drops it
// (drain). FLASH_BLOOKAHEAD=0: off
static void bahead(FE* e, const int* slots, int n, int kb, const int* out, const int* cnt) {
    static const bool on = env_int("FLASH_BLOOKAHEAD", 1) != 0;
    // (the per-slot stop-string flag only: the engine-wide no_ahead belongs to the single-sequence path, review L3)
    if (!on || !e->lookahead || e->ppb || kb <= 0 || !pf_ahead_ok(e) || n > brows_max(n) / (kb + 1)) return;
    // every decoding slot is in this list: another slot's single step would drop the launched batch each round (review M2)
    for (size_t s = 0; s < e->sl.size(); s++) {
        const Slot& q = e->sl[s];
        if (q.active && q.pending >= 0 && !q.paused && !e->prefilling((int)s) && std::find(slots, slots + n, (int)s) == slots + n) return;
    }
    std::vector<int> lims(n), rows(n);
    for (int i = 0; i < n; i++) {
        const Slot& q = e->sl.at(slots[i]);
        if (cnt[i] <= 0 || q.fault || q.con || q.paused || q.noahead || q.pending < 0 || q.remain == 0) return;
        if (q.want_drafts && !stop_ahead()) return;  // (FLASH_STOP_AHEAD=0: as before the branch)
        // [q4-stop-ahead] stop strings: the drafts the launched step verifies must be the ones qe_drafts returns (taken at
        // this step's finish: the speculative row; not forced tokens)
        if (q.want_drafts && (q.dr_h != (int)q.hist.size() || q.dr_p != q.pending || !q.fz.empty())) return;
        for (int t = 0; t < cnt[i]; t++) if (out[i * 64 + t] == EOS || out[i * 64 + t] == EOS + 2) return;
        if (e->W[0]->batch_lookup() && q.bhist != (int)q.hist.size() + 1) return;
        rows[i] = brows(e, q, kb, lims[i], n);
        if (rows[i] > kb + 1 && !e->fits_now(slots[i], (int)q.hist.size() + rows[i] + 1)) {  // (review L2: k + 1 rows instead)
            rows[i] = kb + 1;
            lims[i] = q.remain > 0 ? std::min(kb, q.remain - 1) : kb;
            fcap(e, q, lims[i]);
        }
    }
    brows_fit(rows, lims, kb, n);
    // [q4-stop-ahead] a slot with stop strings: its next drafts to the host with the step. (review M1 / L4) long lookup
    // rows go ahead too: qe_drafts returns all the drafts its next step may verify (dr_n)
    bool bw = false;
    for (int i = 0; i < n; i++) bw |= e->sl[slots[i]].want_drafts;
    std::vector<int> fo;
    const bool forced = bfo(e, slots, n, rows.data(), lims.data(), fo);
    e->reclaim_idle();  // (as the next call would, before its launch)
    const std::vector<int> all(slots, slots + n);
    for (int i = 0; i < n; i++) {
        const Slot& q = e->sl[slots[i]];
        const int hn = q.hist.size();
        if (hn + rows[i] + 1 > e->ctx || !e->ensure_region(slots[i], hn + rows[i] + 1, all)) return;
    }
    std::vector<int> bases(e->sl.size());
    for (size_t s = 0; s < e->sl.size(); s++) bases[s] = e->sl[s].base;
    e->job = [&](int r) {
        if (bw) e->W[r]->set_bwatch(true);
        e->W[r]->batch_launch_ahead(slots, bases.data(), lims.data(), n, kb, rows.data(), forced ? fo.data() : nullptr);
    };
    e->run("qe_step_batch");
    e->bin = true;
    e->bin_kb = kb;
    e->bin_slots = all;
    e->bin_lims = lims;
    e->bin_rows = rows;
}

// [scale-wide] default of FLASH_BATCH_WIDE (qe_step_batch)
#ifdef QE_Q35
constexpr int kBatchWideDefault = 1;
#else
constexpr int kBatchWideDefault = 0;
#endif
void qe_step_batch(void* p, const int* slots, int n, int* out, int* cnt) {
    FE* e = (FE*)p;
    CpHostHold cp_hold(e, -1, "a batched step");  // [win-d3-excl]
    e->pp_idle_polls = 0;
    bool take = e->bin && !e->ppb && n == (int)e->bin_slots.size() && std::equal(slots, slots + n, e->bin_slots.begin());
    for (int i = 0; take && i < n; i++) {  // (a slot constrained, paused or faulted since the launch: dropped, review M1)
        const Slot& q = e->sl.at(slots[i]);
        // [q4-stop-ahead] a stop risk found since the launch concerns the launched step itself: it is taken (it stays
        // undoable: nothing is launched after it); a limit lowered since the launch dropped it (qe_set_limit)
        take = !q.con && !q.paused && !q.fault && (stop_ahead() || (!q.noahead && !q.want_drafts));
    }
    if (take) {
        prof_steps_tick();
        // [qfn-bdec4-ahead] the step launched ahead for this slot list: its tokens, then maybe the next one ahead
        e->bin = false;
        const int nr = n, kb = e->bin_kb;
        const std::vector<int> lims = e->bin_lims;
        std::vector<int> o((size_t)nr * 64), c(nr), idx(nr);
        for (int i = 0; i < nr; i++) idx[i] = i;
        e->job = [&](int r) {
            std::vector<int> oo((size_t)nr * 64), cc(nr);
            e->W[r]->batch_finish(oo.data(), cc.data());
            if (r == 0) { o = oo; c = cc; }
        };
        e->run("qe_step_batch");
        if (!bapply(e, slots, lims.data(), idx.data(), nr, o, c, out, cnt)) bahead(e, slots, n, kb, out, cnt);
        return;
    }
    if (!e->ppb) e->drain();  // (mode B: the persistent pipeline goes on; whatever needs the stages settles it)
    CHECK(n >= 1 && n <= kMaxSlots, "flash step_batch: %d slots", n);  // ([scale-m64] review L4: segments, not rows)
    {  // a slot listed twice: it steps once (its tokens at its first entry, the repeats get none) instead of reaching
       // batch_launch's one-segment-per-slot CHECK (rel136_fixes review L1: refuse at the API, keep the CHECK as a backstop)
        bool dup = false;
        for (int i = 0; i < n && !dup; i++)
            for (int j = i + 1; j < n; j++) if (slots[i] == slots[j]) { dup = true; break; }
        if (dup) {
            static std::atomic<bool> said{false};
            if (!said.exchange(true)) fprintf(stderr, "[qflash] step_batch: a slot listed twice: it steps once\n");
            std::vector<int> u, at;
            for (int i = 0; i < n; i++) {
                cnt[i] = 0;
                if (std::find(u.begin(), u.end(), slots[i]) == u.end()) { u.push_back(slots[i]); at.push_back(i); }
            }
            std::vector<int> o(u.size() * 64), c(u.size());
            qe_step_batch(p, u.data(), (int)u.size(), o.data(), c.data());
            for (size_t k = 0; k < u.size(); k++) {
                cnt[at[k]] = c[k];
                std::copy(o.begin() + k * 64, o.begin() + k * 64 + std::min(64, std::max(0, c[k])), out + (size_t)at[k] * 64);
            }
            return;
        }
    }
    // drafts per sequence: as the single path, at most rmax rows in all ([scale-m64] brows_max) (FLASH_BATCH_K caps them). [qfn-ttft-seats32] more
    // than rmax / 2 sequences (TP): groups of <= rmax / 2 sequences, one batched launch each, so that every sequence keeps
    // a draft row (one launch of n > rmax / 2 sequences would have none)
    static const int kcap = env_int("FLASH_BATCH_K", 64);
    // [scale-wide] more than rmax / 2 sequences (only with FLASH_BATCH_ROWS=32 on Qwen4: 32 slots, 64 rows by default): one
    // launch of n <= rmax rows without drafts instead of groups of rmax / 2 sequences with one draft each. FLASH_BATCH_WIDE=0:
    // the groups as before
    static const bool wide = env_int("FLASH_BATCH_WIDE", kBatchWideDefault) != 0;
    const int rmax = e->ppb ? DECM : brows_max(n);  // [scale-m64] rows of one launch
    const bool wide1 = wide && e->k > 0 && !e->ppb && n > rmax / 2;
    const int ngrp = !wide1 && e->k > 0 && !e->ppb && n > rmax / 2 ? (n + rmax / 2 - 1) / (rmax / 2) : 1;
    const int gmax = (n + ngrp - 1) / ngrp;
#ifdef QE_Q35
    // [q35-bk1] Qwen4-35B on 1 card: one draft per sequence from 4 decoding sequences (n=4 k=1 +3.2 %, n=8 +1.6 %,
    // n=2 k=2 better; the step's expert bytes grow with the rows). FLASH_BATCH_K1_N=0: off
    static const int k1n = env_int("FLASH_BATCH_K1_N", 4);
#else
    static const int k1n = env_int("FLASH_BATCH_K1_N", 0);
#endif
    const int kc1 = k1n > 0 && n >= k1n ? 1 : kcap;
    const int kb = e->k > 0 ? std::max(0, std::min({e->k, rmax / gmax - 1, kc1})) : 0;
    std::vector<int> run, lims, idx;
    // [q4-grammar-batch] grammar-constrained slots step in the batched launch: their segment verifies the caller's planned
    // drafts (spec_io[16..]) with its mask rows (mask_buffer) applied per row in the batch head; the slot is never launched
    // ahead (bahead), so the caller's buffers are read by this step only. Alone as before: mode B, no drafts in this
    // batch (kb = 0), logprobs (per-slot logits copy), FLASH_CON_BATCH=0
    static const bool conb_on = env_int("FLASH_CON_BATCH", 1) != 0;
    auto conb = [&](const Slot& q) { return q.con && conb_on && !e->ppb && kb > 0 && !q.lp && q.fz.empty(); };
    auto conlim = [&](int s) {
        const Slot& q = e->sl[s];
        int l = std::max(0, std::min({e->sio(s)[16], kb, (int)Worker::MASK_ROWS - 1}));
        if (q.remain > 0) l = std::min(l, q.remain - 1);
        return l;
    };
    for (int i = 0; i < n; i++)  // grammar-constrained slots step alone (their masks / drafts are per step)
        if (e->sl.at(slots[i]).con && e->sl[slots[i]].pending >= 0 && !conb(e->sl[slots[i]])) {
            if (e->sl[slots[i]].paused) { cnt[i] = 0; continue; }  // waits like any paused slot (resume_paused below)
            if (e->cs != slots[i]) e->bind(slots[i]);
            Slot& qc = e->sl[slots[i]];
            if (e->ppb && !qc.ppb_out.empty()) {  // (steps filed at a settle before it was constrained: those first)
                cnt[i] = std::min<int>(64, qc.ppb_out.size());
                std::copy(qc.ppb_out.begin(), qc.ppb_out.begin() + cnt[i], out + i * 64);
                qc.ppb_out.erase(qc.ppb_out.begin(), qc.ppb_out.begin() + cnt[i]);
                continue;
            }
            cnt[i] = e->ppb ? ppb_con_step(e, slots[i], out + i * 64) : qe_spec_step(p, out + i * 64);
            if (cnt[i] == 0 && !e->sl[slots[i]].fault) {
                // no tokens: paused itself for room (room_or_pause picked it), or the room is held by prompts being
                // prefilled: it waits, no tokens (review server F2: an EOS here ended a forced close as "reasoning
                // only"). Only a sequence that does not fit even alone ends.
                const Slot& qc2 = e->sl[slots[i]];
                const int need = (int)qc2.hist.size() + e->k + 2;
                if (qc2.paused || (!e->pfs.empty() && need <= e->ctx && need <= e->np * e->period)) continue;
                out[i * 64] = EOS;
                cnt[i] = 1;
            }
        }
    e->resume_paused(slots, n);
    e->reclaim_idle();  // idle conversations out of VRAM for the expert cache (KV in VRAM, archive on)
    e->pre_archive();  // [dyn-slots-r1fix] (review M3) the next reuse's archive write in idle time
    for (int i = 0; i < n; i++) {
        Slot& q = e->sl.at(slots[i]);
        if (q.con && !conb(q)) continue;
        cnt[i] = 0;
        if (q.pending >= 0 && e->paused_forever(q)) {
            out[i * 64] = EOS;
            cnt[i] = 1;
            continue;
        }
        if (q.pending < 0 || q.paused) continue;
        const int hn = q.hist.size();
        // [q35-lookup] a long lookup segment's rows only where its region already holds them (nothing grows, moves or
        // is evicted for drafts; else k + 1 rows)
        int lim0;
        const int r0 = brows(e, q, kb, lim0, n);
        if (r0 > kb + 1 && !e->fits_now(slots[i], hn + r0 + 1)) q.blk = 0;
        const int need = hn + (q.blk || !q.fz.empty() ? r0 : kb + 1) + 1;
        if (need > e->ctx || !e->room_or_pause(slots[i], need, std::vector<int>(slots, slots + n))) {
            if (q.paused) continue;  // paused for a sequence worth more: no tokens until it resumes
            // the room is held by prompts being prefilled (never paused): wait for them (no tokens yet)
            if (!e->pfs.empty() && hn + kb + 2 <= e->ctx && hn + kb + 2 <= e->np * e->period) continue;  // fits the pool alone (ensure_region caps the reserve)
            out[i * 64] = EOS;  // no room even alone (longer than the pool / the context): the sequence ends
            cnt[i] = 1;
            continue;
        }
    }
    std::vector<int> rows;
    for (int i = 0; i < n; i++) {  // (a later slot may have paused an earlier one)
        Slot& q = e->sl.at(slots[i]);
        if ((q.con && !conb(q)) || q.pending < 0 || q.paused || cnt[i]) continue;
        run.push_back(slots[i]);
        int lim;
        rows.push_back(brows(e, q, kb, lim, n));
        lims.push_back(lim);
        idx.push_back(i);
    }
    if (run.empty()) return;
    // [q35-lookup] uneven rows only in one launch (several groups: every segment k + 1 rows, as before)
    if ((int)run.size() > std::max(1, rmax / (kb + 1)) || e->ppb)
        for (size_t j = 0; j < run.size(); j++) {
            rows[j] = kb + 1;
            const Slot& q = e->sl[run[j]];
            lims[j] = q.remain > 0 ? std::min(kb, q.remain - 1) : kb;
            fcap(e, q, lims[j]);
        }
    else brows_fit(rows, lims, kb, n);
    for (size_t j = 0; j < run.size(); j++)  // [q4-grammar-batch] a constrained segment: k + 1 rows, its planned drafts
        if (e->sl[run[j]].con) { rows[j] = kb + 1; lims[j] = conlim(run[j]); }
    if (kb > 0 && e->W[0]->batch_lookup())  // batched lookup: the histories of slots whose tokens changed outside batched steps ([k0-batch-bug] F3: not at k = 0)
        for (int s : run) {
            Slot& q = e->sl[s];
            const int want = (int)q.hist.size() + 1;
            if (q.bhist == want) continue;
            std::vector<int> h = q.hist;
            h.push_back(q.pending);
            e->job = [&](int r) { e->W[r]->set_bhist(s, h.data(), (int)h.size()); };
            e->run("qe_step_batch");
            q.bhist = want;
            q.blk = 0;
        }
    // [k0-batch-bug] no drafts (--mtp-k 0): the single path is host-driven (forward), so nothing kept the slots' stash rows
    // (token, position, commit rows, n-gram pair) current and the batched k = 0 step started from stale / zero rows
    // (eb357d34b worked around it with one plain step per slot). Every k = 0 batched step now starts from the host's view.
    // FLASH_K0_SINGLE=1: the old per-slot path (temporary, for the A/B)
    static const bool k0_single = env_int("FLASH_K0_SINGLE", 0) != 0;
    if (!e->ppb && kb == 0 && k0_single) {
        // no drafts (--mtp-k 0): one plain step per slot on the single-sequence path. The batched step with k = 0 lost
        // replies next to another sequence (master: a 300-token greedy reply alone vs 131 tokens next to another)
        for (size_t j = 0; j < run.size(); j++) {
            if (e->cs != run[j]) e->bind(run[j]);
            if (!e->sl[run[j]].fz.empty()) { cnt[idx[j]] = qe_spec_step(p, out + idx[j] * 64); continue; }  // (review L1: forced tokens)
            const int c = spec_step_impl(p, out + idx[j] * 64);
            if (e->take_nf()) { e->fault(run[j], "decode step", (int)e->sl[run[j]].hist.size()); cnt[idx[j]] = 0; continue; }
            cnt[idx[j]] = c;
        }
        return;
    }
    if (!e->ppb && kb == 0 && e->k == 0) {  // (FLASH_BATCH_K=0 with MTP on: the spec single path keeps the rows current)
        // [q4int2-review M7] one upload + one scatter kernel per card for all slots (no sync per slot)
        std::vector<int> rr;
        for (int s : run) {
            const Slot& q = e->sl[s];
            const int hn = (int)q.hist.size();
            rr.insert(rr.end(), {s, q.pending, hn, hn >= 1 ? q.hist[hn - 1] : EOS, hn >= 2 ? q.hist[hn - 2] : EOS});
        }
        e->job = [&](int r) { e->W[r]->slots_spec_reset_k0(rr.data(), (int)run.size()); };
        e->run("qe_step_batch");
    }
    if (e->ppb) {
        // tokens a settle filed for a slot (steps the persistent pipeline made before something else used the stages)
        // go out first, whatever path steps the others now (with a prompt in flight the rounds path does not see them)
        std::vector<int> run2, lims2, idx2;
        for (size_t j = 0; j < run.size(); j++) {
            Slot& q = e->sl[run[j]];
            if (q.ppb_out.empty()) { run2.push_back(run[j]); lims2.push_back(lims[j]); idx2.push_back(idx[j]); continue; }
            const int i = idx[j];
            cnt[i] = std::min<int>(64, q.ppb_out.size());
            std::copy(q.ppb_out.begin(), q.ppb_out.begin() + cnt[i], out + i * 64);
            q.ppb_out.erase(q.ppb_out.begin(), q.ppb_out.begin() + cnt[i]);
        }
        if (!run2.empty()) ppb_step(e, run2, lims2, idx2, kb, slots, n, out, cnt);
        return;
    }
    std::vector<int> bases(e->sl.size());
    for (size_t s = 0; s < e->sl.size(); s++) bases[s] = e->sl[s].base;
    prof_steps_tick();
    // one launch of at most MAXM / (kb + 1) sequences ([qfn-ttft-seats32]: more run as groups of near-equal size, in order)
    const int per = std::max(1, rmax / (kb + 1));
    const int nall = run.size(), ng2 = (nall + per - 1) / per;
    bool cut = false;  // [q4-tc-batch] a slot's tokens ended at its cut token: nothing launched ahead
    for (int g = 0, j0 = 0; g < ng2; g++) {
        const int nr = (nall - j0 + (ng2 - g) - 1) / (ng2 - g);
        const int* grun = run.data() + j0;
        const int* glim = lims.data() + j0;
        std::vector<int> o((size_t)nr * 64), c(nr);
        std::vector<int> fo;
        const bool forced = bfo(e, grun, nr, rows.data() + j0, glim, fo);
        std::vector<Worker::BCon> bc;  // [q4-grammar-batch] its constrained segments
        for (int j = 0, r0 = 0; j < nr; r0 += rows[j0 + j], j++)
            if (e->sl[grun[j]].con) bc.push_back({grun[j], r0, glim[j] + 1, glim[j], e->mh(grun[j]), e->sio(grun[j]) + 17});
        bool bw = false;  // [q4-stop-ahead] a slot with stop strings: its next drafts to the host with the step
        for (int j = 0; j < nr && stop_ahead(); j++) bw |= e->sl[grun[j]].want_drafts;
        e->job = [&](int r) {
            std::vector<int> oo((size_t)nr * 64), cc(nr);
            if (!bc.empty()) e->W[r]->set_bcon(bc.data(), (int)bc.size());
            if (bw) e->W[r]->set_bwatch(true);
            e->W[r]->batch_launch(grun, bases.data(), glim, nr, kb, rows.data() + j0, forced ? fo.data() : nullptr);
            e->W[r]->batch_finish(oo.data(), cc.data());
            if (r == 0) { o = oo; c = cc; }
        };
        e->run("qe_step_batch");
        cut |= bapply(e, grun, glim, idx.data() + j0, nr, o, c, out, cnt);
        j0 += nr;
    }
    if (ng2 == 1 && nall == n && !cut) bahead(e, slots, n, kb, out, cnt);  // (every listed slot stepped in this one launch)
}

// draft statistics of a slot since it was created: {steps, MTP drafted, MTP accepted, lookup drafted, lookup accepted}
// (the server takes the difference over a request)
void qe_draft_stats(void* p, int slot, long long* out) {
    FE* e = (FE*)p;
    const Slot& q = e->batch_api ? e->sl.at(slot) : e->S();
    for (int i = 0; i < 5; i++) out[i] = q.ds[i];
}

// expert cache counters since the last start (all cards): {decode steps, cold reads, of them misses (host), copies,
// resident groups, cold groups, live slots, slots, prefill cold reads, prefill misses, p90 misses/step}
void qe_expert_cache_stats(void* p, long long* out) {
    FE* e = (FE*)p;
    e->drain();
    long long v[11] = {};
    std::vector<int> per;
    for (int r = 0; r < e->ng; r++) {
        const Worker::EcStats& s = e->W[r]->ec_stats();
        v[0] = std::max(v[0], s.dec_steps); v[1] += s.dec_touch; v[2] += s.dec_miss; v[3] += s.copies; v[4] += s.resident;
        v[5] += s.ncold; v[6] += s.live_slots; v[7] += s.slots; v[8] += s.pf_touch; v[9] += s.pf_miss;
        if (per.size() < s.step_miss.size()) per.resize(s.step_miss.size(), 0);
        for (size_t i = 0; i < s.step_miss.size(); i++) per[i] += s.step_miss[i];
    }
    std::sort(per.begin(), per.end());
    v[10] = per.empty() ? 0 : per[per.size() * 9 / 10];
    memcpy(out, v, sizeof v);
}

int qe_last_reused(void* p) { return ((FE*)p)->last_reused; }
int qe_last_slot(void* p) { FE* e = (FE*)p; return e->batch_api ? e->last_pf_slot : 0; }
void qe_release(void* p, int slot) {
    FE* e = (FE*)p;
    e->drain();
    // FLASH_EC_VERIFY=2 (debug): every live expert-cache slot (the lent slot-state blocks too) against its host group at
    // every reply end
    static const int ecv2 = env_int("FLASH_EC_VERIFY", 0);
    if (ecv2 >= 2 && !e->ppb) e->each([&](Worker* w) { w->ec_verify("reply end"); }, "ec_verify");
    Slot& q = e->sl.at(e->batch_api ? slot : e->cs);
    const int sid = e->batch_api ? slot : e->cs;
    if (e->pph && e->pph->st && e->pph->slot == sid) e->pp_drop();  // its pipelined prefill (waits for the driver)
    // [srv-disconnect] review M2: mode B, a prompt still in the stage queues (its client left): cut consistently (the
    // micro-batches stage 0 took run through every stage, the rest are skipped by all), then its rows done become the
    // slot's history: the slot's live end is the restored part + those rows (as TP's per-chunk history), so a retry of
    // the prompt resumes there. (Cancelling per stage left the stages at different rows: no valid live end)
    int ppb_row = -1, ppb_i0 = -1;
    if (e->ppb)
        for (auto& x : e->pfs)
            if (x.slot == sid && x.job) {
                ppb_i0 = x.i;
                int row = x.n;  // (a job done in the stage threads, not filed yet: all its rows ran; review2 H1)
                if (!x.job->done.load()) {
                    row = e->ppb->srv_cancel(x.job.get());
                    e->ppb_quiesce(sid, false);  // (waits for the taken micro-batches)
                }
                if (row >= x.n && x.job->nf.load()) {  // its last row had non-finite values: no live end (review2 L1)
                    ppb_row = -2;
                } else if (row >= x.n) {
                    ppb_finish(e, x);  // the whole prompt: rows into hist, its checkpoints registered
                    ppb_row = x.n;
                } else if ((int)q.hist.size() == x.i && row <= (int)x.ids.size()) {
                    for (int t = x.i; t < row; t++) q.hist.push_back(x.ids[t]);
                    ppb_row = row;
                } else {
                    ppb_row = -2;  // (never expected: its history is not at the job's start)
                }
                break;
            }
    e->ppb_quiesce(sid, true);  // mode B: its prompt's micro-batches still queued are skipped, the running ones finish
    e->pfs.remove_if([&](const FE::Pf& x) { return x.slot == sid; });  // a prompt abandoned in flight
    if (ppb_row == -2 && !q.fault) {  // no consistent live end: the slot goes without an archive write (the archive keeps its earlier state)
        q.active = false;
        if (q.con) {
            q.con = false;
            e->job = [&](int r) { e->W[r]->set_constrained(sid, false); };
            e->run("qe_release");
        }
        if (q.ban) {
            q.ban = false;
            e->each([&](Worker* w) { w->set_ban(sid, nullptr, 0); }, "qe_release");
        }
        e->evict_slot(sid, false, "its prompt was cancelled in the pipeline");
        e->update_top();
        e->rebind();
        return;
    }
    if (ppb_row >= 0 && e->log)
        fprintf(stderr, "[qflash] PP: slot %d prompt cancelled in the pipeline at row %d (from %d)\n", sid, ppb_row, ppb_i0);
    if (q.fault) {  // failed by the NaN guard: its conversation is gone, the slot and its region are freed
        q.active = false;
        if (q.con) {
            e->job = [&](int r) { e->W[r]->set_constrained(sid, false); };
            e->run("qe_release");
        }
        if (q.conv) e->forget(q.conv);  // never a source again (the next turn recomputes it)
        {
            auto st = std::move(q.f_st);
            auto segs = std::move(q.f_segs);
            e->drop_source(st, segs);  // [q4-archive-nan] nor what it resumed from
        }
        e->evict_slot(sid, true, "fault (NaN guard)");
        e->update_top();
        e->rebind();
        return;
    }
    if (q.conv) {  // last use: the one order is least recently used, not least recently started
        q.used = q.conv->used = ++e->tick;
        q.conv->t_used = FE::now_ms() / 1e3;
    }
    if (q.paused) {  // released while paused (finished / cancelled): its rows are archived already, its end state now;
        // the conversation stays archive-only (a next turn resumes it from there)
        q.paused = false;
        q.active = false;
        e->evict_slot(sid, true, "released while paused");
        e->update_top();
        e->rebind();
        return;
    }
    q.active = false;
    q.idle_ms = FE::now_ms();
    if (e->W[0]->kv_stream()) e->update_top();  // KV in RAM: its block-cache entries back to the expert cache
    q.remain = -1;
    q.want_drafts = false;
    q.ppb_out.clear();
    q.fz.clear(), q.fi = 0;  // [forced-batch]
    q.cut = -1, q.lp = false;  // [q4-tc-batch]
    q.lpb = q.lp_bstep = false, q.dr_h = -1;  // [q4-logprobs-batch] [q4-stop-ahead]
    if (q.con) {
        q.con = false;
        const int s = e->batch_api ? slot : e->cs;
        e->job = [&](int r) { e->W[r]->set_constrained(s, false); };
        e->run("qe_release");
    }
    if (q.ban) {
        q.ban = false;
        const int s = e->batch_api ? slot : e->cs;
        e->each([&](Worker* w) { w->set_ban(s, nullptr, 0); }, "qe_release");
    }
}
// ---- [qfn-ttft-park] park / unpark (the 27B's [q27-park-c] design): a reply beyond the decode seats gets its first token
// from a prompt seat and is parked: its host fields and each card's per-slot rows (speculative state with the drafts,
// sampling parameters with their counter, penalty counts) go to a record, its conversation is held (archive copy never
// evicted) and the slot is released (the rows stay there as an idle conversation; a start that needs the slot writes
// them to the archive with the end state incl. the pending rows, as any idle one). qe_unpark resumes through
// start_begin's restore (the live end in place when the slot still holds it, else the archived end state into any free
// slot), drops the prefill and restores the rows: the next step starts from the same state, position, pending token
// and drafts as if it never left. Refused: grammar, token ban, images, faults, prompts in flight, mode B / hybrid pp,
// archive off; the server refuses logprobs. Handle >= 1, or -1.
int qe_can_admit(void* p, int n);
int qe_park(void* p, int slot) {
    FE* e = (FE*)p;
    if (!e->batch_api || e->ppb || e->pph || !e->budget || slot < 0 || slot >= (int)e->sl.size()) return -1;
    Slot& q = e->sl[slot];
    if (!q.active || q.paused || q.con || !q.fz.empty() || q.ban || q.fault || q.pending < 0 || !q.conv || q.hist.empty() ||
        e->prefilling(slot) || q.pending >= VOCAB || (int)q.hist.size() + MAXP + 3 > e->ctx)
        return -1;  // (at the context edge its resume would be refused for good: qfn_park_review L3)

    for (int t : q.hist)
        if (t >= kImgToken) return -1;
    for (int r = 0; r < e->ng; r++)
        if (e->W[r]->lp_slot_on(slot)) return -1;  // (logprobs capture: per-slot host buffer)
    // parked copies cannot be evicted: at most kParkFrac of the archive budget (27B review M5). Counted is what the held
    // copy pins (qfn_park_review M3): its archived blobs now (rows, end state, checkpoints) plus the rows and the end state
    // the eviction of its slot still writes. 64 agents on the 48 GB archive: half of it held ~10 parked replies of ~1 GB
    // as first counted (TTFT p50 4.4 s), 3/4 with the blobs counted holds the ~45 needed
    constexpr double kParkFrac = 0.75;
    size_t sb = 0;
    for (int r = 0; r < e->ng; r++) {
        std::vector<Worker::Piece> ps;
        e->W[r]->state_sizes_of(slot, true, ps);
        for (auto& x : ps) sb += x.n;
    }
    const Conv& cv = *q.conv;
    const bool end_now = q.synced && cv.end && cv.end->pos == (int)q.hist.size();
    const size_t need = e->copy_bytes(cv) + (end_now ? 0 : sb) +
                        (size_t)(std::max(0, (int)q.hist.size() - cv.kv_n) * kv_ram_tok_bytes() * 1.1);
    size_t held = 0;
    for (auto& kv : e->parked) held += kv.second.bytes;
    if (held + need > e->eff_budget() * kParkFrac) {
        if (e->log) fprintf(stderr, "[qflash] park: slot %d refused, parked copies %.2f + %.2f GB over %.0f %% of the archive\n",
                            slot, held / 1e9, need / 1e9, kParkFrac * 100);
        return -1;
    }
    e->drain();
    FE::ParkRec r;
    r.conv = q.conv->id;
    r.hist = q.hist;
    r.pending = q.pending, r.remain = q.remain, r.ck = q.ck;
    r.pen = q.pen, r.nolk = q.nolk, r.want_drafts = q.want_drafts, r.noahead = q.noahead;
    r.steer = q.conv->steer;
    r.affinity = q.conv->affinity;
    r.bytes = need;
    r.dev.resize(e->ng);
    e->job = [&](int rr) { e->W[rr]->park_save(slot, r.pen, r.dev[rr]); };
    e->run("qe_park");
    q.conv->parked++;
    qe_release(p, slot);
    const int h = e->park_next++;
    if (e->log) fprintf(stderr, "[qflash] park: slot %d at %zu tokens (handle %d)\n", slot, r.hist.size(), h);
    e->parked[h] = std::move(r);
    e->n_park++;
    return h;
}

// resume a parked reply: its slot (>= 0, *extra = -1, or the next token when the held state did not serve and the
// pending token was prefilled), -1 when no slot / room is free now (nothing changed), -2 for an unknown handle, -3 when
// the prefilled resume faulted (the record is gone, the slot freed). The fallback prefills in one call (rare: the held
// copy is never evicted; qfn_park_review M2, stated)
// -4: a resume whose held copy did not serve is prefilled in pieces of FLASH_UNPARK_CHUNK rows (4096), one per call, so
// the other requests run between them (qfn_park_review M2); the caller calls again with the same handle until it returns
// the slot (or drops the handle: qe_park_drop frees the slot)
int qe_unpark(void* p, int h, int k, int* extra) {
    FE* e = (FE*)p;
    *extra = -1;
    auto it = e->parked.find(h);
    if (it == e->parked.end()) return -2;
    FE::ParkRec& r = it->second;
    const int L = (int)r.hist.size();
    auto finish = [&](int slot, bool exact) {  // the reply goes on in `slot`
        Slot& q = e->sl[slot];
        q.active = true;
        q.remain = r.remain >= 0 && !exact ? std::max(0, r.remain - 1) : r.remain;
        q.pen = r.pen, q.nolk = r.nolk, q.want_drafts = r.want_drafts, q.noahead = r.noahead;
        if (e->log) fprintf(stderr, "[qflash] unpark: handle %d in slot %d at %d tokens%s\n", h, slot, L, exact ? "" : " (prefilled)");
        e->parked.erase(it);
        e->n_unpark++;
        return slot;
    };
    auto prefill_rest = [&](int slot) {  // one piece; then the first token (start_finish)
        FE::Pf* pf = e->pf_of(slot);
        static const int chunk = std::max(256, env_int("FLASH_UNPARK_CHUNK", 4096));
        if (pf && pf->i < pf->n && !qe_prefill_more_slot(p, slot, chunk)) return -4;
        r.pf_slot = -1;
        *extra = qe_start_finish_slot(p, slot);
        e->n_unpark_pf++;
        if (*extra < 0) {  // a fault: the slot is freed, the caller fails this reply (review L1)
            e->parked.erase(it);
            qe_release(p, slot);
            *extra = -1;
            return -3;
        }
        return finish(slot, false);
    };
    if (r.pf_slot >= 0) return prefill_rest(r.pf_slot);  // the next piece of a resume in progress
    if (!qe_can_admit(p, L + 1)) return -1;  // (no start_begin and its side effects on every retry: 27B review M3)
    if (env_int("FLASH_TEST_UNPARK_MISS", 0)) {  // test: the held copy is lost (idle slot rows and archive copy dropped)
        for (int s2 = 0; s2 < (int)e->sl.size(); s2++) {
            Slot& y = e->sl[s2];
            if (y.active || e->pf_of(s2) || y.hist.size() < 2 || y.hist.size() > (size_t)L ||
                !std::equal(y.hist.begin(), y.hist.end(), r.hist.begin()))
                continue;
            e->drain();
            e->job = [&](int rr) { e->W[rr]->reset_slot(s2); };
            e->run("test_unpark_miss");
            y = Slot{};
        }
        if (Conv* c = e->conv_by_id(r.conv)) {
            c->parked = 0;
            e->evict_copy(c, "test: FLASH_TEST_UNPARK_MISS");
        }
        e->update_top();
        e->rebind();
    }
    std::vector<int> ids = r.hist;
    ids.push_back(r.pending);
    // the conversation's steering key, as it was parked; the caller's next selection is kept
    const int sv = e->steer_vec, sm = e->steer_mode, slo = e->steer_lo, shi = e->steer_hi;
    const float ss = e->steer_scale;
    FE::steer_unkey(r.steer, e->steer_vec, e->steer_mode, e->steer_lo, e->steer_hi, e->steer_scale);
    e->resume_mode = true;
    const int slot = qe_start_begin(p, ids.data(), L + 1, k, r.affinity, 0, nullptr, 0, nullptr, 0);
    e->resume_mode = false;
    e->steer_vec = sv, e->steer_mode = sm, e->steer_lo = slo, e->steer_hi = shi, e->steer_scale = ss;
    if (slot < 0) return -1;
    if (Conv* c = e->conv_by_id(r.conv)) c->parked = std::max(0, c->parked - 1);
    FE::Pf* pf = e->pf_of(slot);
    Slot& q = e->sl[slot];
    if (e->cs != slot) e->bind(slot);
    // the restored state's rows pending commit must be the parked ones (the end state incl. its pending rows, or the
    // slot itself); a committed state at L (a prompt-end checkpoint) after a park with pending rows is no exact resume:
    // the pending token is prefilled on it (review L5)
    std::vector<int> pm_src(e->ng);
    for (int rr = 0; rr < e->ng; rr++) pm_src[rr] = e->W[rr]->slot_prev_m(slot);
    int pm_rec;
    memcpy(&pm_rec, r.dev[0].data() + (size_t)(Worker::SPEC_ROW - 1) * 4, 4);
    const bool exact = pf && pf->i == L && q.hist.size() == (size_t)L && pm_src[0] == pm_rec;
    // (also before a prefilled resume: its first token samples with the reply's parameters and counter, its penalty counts)
    e->job = [&](int rr) { e->W[rr]->park_restore(slot, r.pen, r.dev[rr]); };
    e->run("qe_unpark");
    if (r.nolk) e->each([&](Worker* w) { w->set_no_lookup(slot, true); }, "qe_unpark");
    if (exact) {
        for (auto pit = e->pfs.begin(); pit != e->pfs.end(); ++pit)
            if (&*pit == pf) { e->pfs.erase(pit); break; }
        q.pending = r.pending;
        q.ck = r.ck;
        q.lk_stale = true;
        q.bhist = -1;
        q.synced = false;
        e->lk_next = 0;
        e->prev_lk = false;
        return finish(slot, true);
    }
    // the held state did not serve (its archive write failed): the rest is prefilled, the pending token's row last,
    // piece by piece (-4 until the last piece)
    fprintf(stderr, "[qflash] unpark: slot %d resumed from %d of %d rows: the rest is prefilled\n", slot, pf ? pf->i : -1, L);
    q.pen = r.pen;  // (start_finish adds the first token to the restored counts)
    for (int rr = 0; rr < e->ng; rr++) e->W[rr]->set_slot_prev_m(slot, pm_src[rr]);  // (the restored state's, not the parked)
    r.pf_slot = slot;
    return prefill_rest(slot);
}

void qe_park_drop(void* p, int h) {
    FE* e = (FE*)p;
    auto it = e->parked.find(h);
    if (it == e->parked.end()) return;
    if (it->second.pf_slot >= 0) {  // a resume in progress (qe_unpark -4): its slot goes, the conversation was counted already
        const int s = it->second.pf_slot;
        e->parked.erase(it);
        qe_release(p, s);
        return;
    }
    if (Conv* c = e->conv_by_id(it->second.conv)) c->parked = std::max(0, c->parked - 1);
    e->parked.erase(it);
}

// the reply may emit at most `tokens` more tokens: no step is launched ahead past it
void qe_set_limit(void* p, int slot, int tokens) {
    FE* e = (FE*)p;
    const int s = e->batch_api ? slot : e->cs;
    Slot& q = e->sl.at(s);
    // [q4-stop-ahead] a step of this slot launched ahead under another limit (the thinking budget's cap, the answer's
    // max_tokens after </think>) is dropped when it may emit more tokens than the new limit allows: the next step runs
    // with this one (the take test no longer drops it for a stop / close risk found after the launch). (review L2) a
    // raised limit, or one the launched step stays within, keeps it. FLASH_STOP_AHEAD=0: only for a logprobs slot in the
    // batched launch (launched ahead since [q4-logprobs-batch])
    if (tokens >= 0 && tokens != q.remain && (stop_ahead() || q.lpb)) {
        int emit = -1;  // most tokens the launched step of the slot emits (-1: none launched)
        if (s == e->cs && e->inflight) emit = e->ahead_ks + 1;
        else if (e->bin) {
            const auto it = std::find(e->bin_slots.begin(), e->bin_slots.end(), s);
            if (it != e->bin_slots.end()) emit = e->bin_lims[it - e->bin_slots.begin()] + 1;
        }
        if (emit > tokens) e->drain();
    }
    q.remain = tokens;
}
void qe_set_lookahead(void* p, int on) { ((FE*)p)->lookahead = on != 0; }
// a finished answer (token ids) into the global lookup corpus of every card (FLASH_CORPUS; drafts across requests)
void qe_lookup_corpus(void* p, const int* ids, int n) {
    FE* e = (FE*)p;
    e->drain();
    e->each([&](Worker* w) { w->corpus_add(ids, n); }, "corpus");
}
void qe_set_no_ahead(void* p, int slot, int on) {
    FE* e = (FE*)p;
    e->no_ahead = on != 0;
    if (slot >= 0 && slot < (int)e->sl.size()) e->sl[slot].noahead = on != 0;  // (mode B: rounds per slot)
}
// ---- grammar tier: structured output. qe_mask_buffer(slot): pinned [8][(vocab + 31) / 32] uint32 (bit t = token t allowed;
// row j: after the pending token and drafts 1..j, row 0 also for the prompt's last chunk); qe_spec_io(slot): pinned
// int[32]: [0] = the model's drafts for the next step, [1..] those drafts (written by start_finish / every step);
// [16] = drafts to verify next step, [17..] those tokens (written by the caller before every step). qe_constrain(slot,
// 1) after start_begin turns it on (a new start / qe_release ends it); constrained slots are never queued ahead; they step
// inside the batched launch with their mask rows ([q4-grammar-batch]; alone in mode B, with logprobs, FLASH_CON_BATCH=0).
unsigned* qe_mask_buffer(void* p, int slot) { FE* e = (FE*)p; e->sl.at(slot); return e->mh(slot); }
int* qe_spec_io(void* p, int slot) { FE* e = (FE*)p; e->sl.at(slot); return e->sio(slot); }
void qe_constrain(void* p, int slot, int on) {
    FE* e = (FE*)p;
    // mode B: the constrained slot steps alone as a batch of one through the stages, its mask rows applied by the last
    // stage's head and its planned drafts in its speculative row on every stage (ppb_con_step)
    if (slot == e->cs || e->ppb || e->bin) e->drain();  // nothing of this slot may be queued ahead (batched too: review M1)
    Slot& q = e->sl.at(slot);
    q.con = on != 0;
    if (q.con) {
        int* io = qe_spec_io(p, slot);
        io[0] = io[16] = 0;
        qe_mask_buffer(p, slot);
    }
    const unsigned* mh = q.con && slot == e->cs ? e->mh(slot) : nullptr;
    e->job = [&](int r) {
        e->W[r]->set_constrained(slot, on != 0);
        if (mh) e->W[r]->upload_mask(mh, 1);
    };
    e->run("qe_constrain");
}
int qe_constrained(void* p, int slot) { return ((FE*)p)->sl.at(slot).con ? 1 : 0; }
// ---- [forced-batch] qe_force(slot, ids, n): the slot's next n tokens are ids, whatever the model says (the thinking
// budget's forced close: a fixed token sequence). Batched steps verify them as drafts that are all accepted (their rows
// emit the forced tokens: the slot stays in the batch, its steps keep their graphs and run ahead); a single step of the
// slot is the constrained step the server would have planned with one-token masks. The sequence ends by itself after
// its last token; n = 0 drops the rest. Returns 1, or 0 when refused (mode B, no MTP, a constrained slot, FLASH_FORCE_BATCH=0):
// the caller then constrains the slot itself (qe_constrain + masks).
int qe_force(void* p, int slot, const int* ids, int n) {
    FE* e = (FE*)p;
    if (slot < 0 || slot >= (int)e->sl.size()) return 0;
    Slot& q = e->sl[slot];
    const bool queued = (slot == e->cs && e->inflight) ||
                        (e->bin && std::find(e->bin_slots.begin(), e->bin_slots.end(), slot) != e->bin_slots.end());
    if (n <= 0) {
        if (!q.fz.empty() && queued) e->drain();  // (a step launched ahead holds forced rows of it)
        q.fz.clear(), q.fi = 0;
        return 1;
    }
    static const bool on = env_int("FLASH_FORCE_BATCH", 1) != 0;
    if (!on || e->ppb || e->k <= 0 || q.con || !q.active || q.pending < 0 || q.fault) return 0;
    for (int i = 0; i < n; i++) if (ids[i] < 0 || ids[i] >= VOCAB) return 0;
    if (queued) {  // a step of this slot launched ahead decoded past the point the sequence starts at: dropped
        e->n_force_drop++;
        e->drain();
    }
    q.fz.assign(ids, ids + n);
    q.fi = 0;
    e->n_force++;
    // (a budget / max_tokens close: no drop, the server holds the reply's limit at the due point, so no step runs ahead
    // past it. A loop-guard close (think_budget.py CycleGuard) is not due at a known count: a step that brings the
    // cycle's last copy can have the next one launched ahead, and that step is dropped here: expected, outputs exact,
    // one wasted step; the line below reports it as information, not an error)
    if ((e->log && (e->n_force <= 2 || e->n_force % 50 == 0)) || (queued && e->n_force_drop <= 20))
        fprintf(stderr, "[qflash] forced tokens: %lld sequences (%d tokens, slot %d), %lld dropped a step launched ahead\n",
                e->n_force, n, slot, e->n_force_drop);
    return 1;
}
// ---- [tool-choice-ban] static token ban (server/qe_capi.h): ids[0, n) never chosen for slot's reply (target heads of
// its single, batched, run-ahead and prefill steps: greedy, sampled, draft acceptance); it keeps batching and drafts.
// n = 0 clears it; the next start_begin and qe_release clear it too.
void qe_ban_tokens(void* p, int slot, const int* ids, int n) {
    FE* e = (FE*)p;
    if (slot < 0 || slot >= (int)e->sl.size()) return;
    Slot& q = e->sl[slot];
    if (n <= 0 && !q.ban) return;
    if (n > flash::Worker::BAN_W - 1) {  // (review L1: never a silent partial ban)
        fprintf(stderr, "[flash] qe_ban_tokens: %d ids, at most %d: refused\n", n, flash::Worker::BAN_W - 1);
        return;
    }
    e->drain();  // nothing queued ahead under the old setting (the first ban also drops the cached graphs)
    q.ban = n > 0;
    e->each([&](Worker* w) { w->set_ban(slot, ids, n); }, "qe_ban_tokens");
}
// ---- [q4-tc-batch] qe_cut_after(slot, tok): a decode step of the slot ends its tokens at tok (tool_choice required /
// named: the model's own `</think>`, after which the call header is forced): rows the step verified past it are undone
// as qe_trim does (the slot's state then matches the cut reply) and no step is launched ahead after such a step. Forced
// tokens (qe_force) are never cut. tok < 0 turns it off; start_begin and qe_release clear it. Returns 1, or 0 when refused
// (mode B, no drafts): the caller then keeps the constrained path.
int qe_cut_after(void* p, int slot, int tok) {
    FE* e = (FE*)p;
    if (slot < 0 || slot >= (int)e->sl.size()) return 0;
    Slot& q = e->sl[slot];
    if (tok < 0) { q.cut = -1; return 1; }
    static const bool on = env_int("FLASH_CUT_AFTER", 1) != 0;
    if (!on || e->ppb || e->k <= 0 || tok >= VOCAB || !q.active) return 0;
    // (a step launched ahead was launched without the cut: dropped, the next step decodes with it)
    if ((slot == e->cs && e->inflight) ||
        (e->bin && std::find(e->bin_slots.begin(), e->bin_slots.end(), slot) != e->bin_slots.end())) e->drain();
    q.cut = tok;
    return 1;
}
// the step just applied to slot emitted cnt tokens (out); its cut token before the last one: the tokens after it are
// undone (qe_trim) and dropped from out. Returns true when the step emitted the cut token at all (no launch-ahead then:
// the caller changes the slot's decoding before its next step). Never for forced tokens (the caller skips forced steps).
static bool cut_tail(FE* e, int slot, const int* out, int& cnt) {
    Slot& q = e->sl[slot];
    if (q.cut < 0 || cnt <= 0 || q.fault) return false;
    int i = 0;
    while (i < cnt && out[i] != q.cut) i++;
    if (i >= cnt) return false;
    if (i + 1 < cnt) {
        const int drop = cnt - (i + 1);
        // the cut token's position (out[t] sits at rb_pos + 1 + t, hist.size() = rb_pos + cnt): it becomes the pending token
        const int pos = (int)q.hist.size() - drop;
        if (qe_trim(e, slot, pos)) {
            if (q.remain >= 0) q.remain += drop;
            cnt = i + 1;
            static const bool clog = env_int("FLASH_CUT_LOG", 0) != 0;  // (checks: which cuts undid rows)
            if (clog) fprintf(stderr, "[qflash] cut after token %d of slot %d: %d verified rows undone\n", q.cut, slot, drop);
        } else {
            static std::atomic<int> said{0};
            if (said++ < 5) fprintf(stderr, "[qflash] BUG: cut after token %d of slot %d refused (step not undoable)\n", q.cut, slot);
        }
    }
    return true;
}
// ---- logprobs tier: a constrained slot (qe_constrain first; ends with it) keeps the target head's raw logits of its steps
// and of its prompt end, before the mask: qe_logits_read gives row `row` of the last step (row i: the distribution emitted
// token i was chosen from; prompt end: row 0) in token order; returns the vocabulary size, 0: bad row
void qe_logits_capture(void* p, int slot, int on) {
    FE* e = (FE*)p;
    if (slot == e->cs || e->ppb || e->bin) e->drain();  // ([qfn-bdec4-ahead] review M1)
    if (slot >= 0 && slot < (int)e->sl.size()) e->sl[slot].lp = on != 0;  // ([q4-grammar-batch] such a slot steps alone)
    e->job = [&](int r) { e->W[r]->set_lp(slot, on != 0); };
    e->run("qe_logits_capture");
}
int qe_logits_read(void* p, int slot, int row, float* out) {
    FE* e = (FE*)p;
    if (row < 0 || row >= (int)Worker::MASK_ROWS) return 0;
    for (int t = 0; t < VOCAB; t++) out[t] = -INFINITY;
    for (int r = e->hw(); r < e->ng; r++) e->W[r]->lp_read(slot, row, out);
    return VOCAB;
}
// ---- [q4-logprobs-batch] qe_logits_batched(slot): a captured logprobs slot (qe_constrain + qe_logits_capture, every token
// allowed) leaves the constrained single path: it steps unconstrained in the batched launch (drafts, graphs, launch-ahead),
// and each batched step reduces its rows' raw target logits on the device (before masks / bans / the exact rescore: the
// values qe_logits_read gives) to the top 64 (value, token) per card and the log-sum-exp parts. A later qe_constrain(slot,
// 1) puts it back on the constrained path (full rows again) until the next qe_logits_batched. Returns 1, or 0 when refused
// (mode B, not captured, FLASH_LP_BATCH=0): the caller keeps the constrained path.
int qe_logits_batched(void* p, int slot) {
    FE* e = (FE*)p;
    if (slot < 0 || slot >= (int)e->sl.size()) return 0;
    static const bool on = env_int("FLASH_LP_BATCH", 1) != 0;
    Slot& q = e->sl[slot];
    if (!on || e->ppb || !q.lp || !q.con || !q.active || !e->batch_api) return 0;
    if (slot == e->cs || e->bin) e->drain();  // (nothing of it queued ahead under the constrained setting)
    q.con = false;
    q.lpb = true;
    q.lp_bstep = false;
    e->job = [&](int r) { e->W[r]->set_lp_batched(slot); };
    e->run("qe_logits_batched");
    return 1;
}
// row `row` of the slot's last step: n candidates (ids / vals, at most 64, sorted by value, descending) of the merged per-card
// top lists and *lse = log(sum over the vocabulary of exp(logit)) (fp64 over the cards' parts): logprob(t) = vals[t] - lse.
// 0: the last step was not a batched step of a qe_logits_batched slot (read the row with qe_logits_read); -1: no such row
int qe_logits_top(void* p, int slot, int row, int* ids, float* vals, double* lse) {
    FE* e = (FE*)p;
    if (slot < 0 || slot >= (int)e->sl.size()) return -1;
    const Slot& q = e->sl[slot];
    if (!q.lpb || q.con) return 0;
    if (!q.lp_bstep) return -1;
    constexpr int K = Worker::LP_K, NP = Worker::LP_PARTS;
    std::vector<std::pair<float, int>> all;
    double mx = -INFINITY;
    std::vector<double> parts;
    std::vector<std::pair<float, float>> fix;  // (review L1) (screen value, exact value) of the rescored candidates
    float c[K * 2], x[K];
    double pt[NP * 2];
    for (int r = e->hw(); r < e->ng; r++) {
        if (!e->W[r]->lp_top(slot, row, c, pt, x)) return -1;
        for (int i = 0; i < K; i++) {
            const float v = c[2 * i];
            int t;
            memcpy(&t, &c[2 * i + 1], 4);
            if (!(v > -FLT_MAX && std::isfinite(v) && t >= 0 && t < VOCAB)) continue;
            if (std::isfinite(x[i])) {  // the INT4 screen rescored it: its exact value (the greedy pick's), in the sum too
                all.push_back({x[i], t});
                fix.push_back({v, x[i]});
                mx = std::max(mx, (double)x[i]);
            } else
                all.push_back({v, t});
        }
        for (int i = 0; i < NP; i++)
            if (std::isfinite(pt[2 * i])) {
                parts.push_back(pt[2 * i]);
                parts.push_back(pt[2 * i + 1]);
                mx = std::max(mx, pt[2 * i]);
            }
    }
    double sum = 0.0;
    for (size_t i = 0; i < parts.size(); i += 2) sum += parts[i + 1] * std::exp(parts[i] - mx);
    if (!fix.empty() && std::isfinite(mx)) {  // the screen values of the rescored candidates out, their exact values in
        for (const auto& f : fix) sum -= std::exp((double)f.first - mx);
        sum = std::max(sum, 0.0);
        for (const auto& f : fix) sum += std::exp((double)f.second - mx);
    }
    *lse = std::isfinite(mx) && sum > 0.0 ? mx + std::log(sum) : INFINITY;
    std::stable_sort(all.begin(), all.end(), [](const std::pair<float, int>& a, const std::pair<float, int>& b) { return a.first > b.first; });
    const int n = std::min<int>(K, all.size());
    for (int i = 0; i < n; i++) ids[i] = all[i].second, vals[i] = all[i].first;
    return n;
}

// ---- stops tier: the drafts of a slot's next step (for the caller's stop check) and the undo of the last step's rows
// past a stop (the reply then ends where its stop starts, and the slot's cached state matches the trimmed reply)
void qe_watch_stops(void* p, int slot, int on) { ((FE*)p)->sl.at(slot).want_drafts = on != 0; }
int qe_drafts(void* p, int slot, int* out) {
    FE* e = (FE*)p;
    Slot& q = e->sl.at(slot);
    if (e->k <= 0 || q.pending < 0) return 0;
    // [q4-stop-ahead] taken when the slot's last step finished: the drafts its next step verifies (also the step launched
    // ahead now), without a sync; the same rows the read below gives when nothing is in flight
    // (review M1: all the drafts the next step may verify, long lookup drafts included)
    if (!e->ppb && q.dr_h == (int)q.hist.size() && q.dr_p == q.pending && (int)q.dr.size() == MAXM - 1) {
        const int k = std::clamp(q.dr_n, 0, MAXM - 1);
        for (int i = 0; i < k; i++) out[i] = q.dr[i];
        return k;
    }
    if (e->ppb && q.ppb_out.empty()) {  // mode B: the last stage's row after the slot's last step (held: nothing in flight)
        std::vector<int> row;
        if (e->ppb->relay_row(slot, row)) {
            const int k = std::min(e->k, MAXM);
            for (int i = 0; i < k; i++) out[i] = row[1 + i];
            return k;
        }
    }
    int n = 0;
    const int hw = e->hw();
    e->job = [&](int r) { if (r == hw) n = e->W[hw]->next_drafts(slot, e->k, out); };
    e->run("qe_drafts");
    return n;
}
int qe_trim(void* p, int slot, int pos) {
    FE* e = (FE*)p;
    Slot& q = e->sl.at(slot);
    e->ppb_settle();  // mode B: buffered steps join hist / rb_pos before they are read (review pp L1)
    const int hn = q.hist.size();
    if (pos >= hn) return 1;  // nothing processed past pos (the last token is pending)
    if (q.rb_pos < 0 || pos < q.rb_pos || pos >= q.rb_pos + q.rb_rows) return 0;
    if (slot == e->cs && e->inflight) return 0;  // a step launched after it committed its rows
    if (e->bin && std::find(e->bin_slots.begin(), e->bin_slots.end(), slot) != e->bin_slots.end()) return 0;  // (batched, as above)
    if (e->cs != slot) e->bind(slot);
    const int r = pos - q.rb_pos;  // rows of the last step that stay (their commit is still deferred)
    q.pending = q.hist[pos];
    q.hist.resize(pos);
    q.ppb_out.clear();  // undelivered tokens of settled steps lie past pos: dropped with them
    const int h1 = pos >= 1 ? q.hist[pos - 1] : EOS, h0 = pos >= 2 ? q.hist[pos - 2] : EOS;
    std::vector<int> d(std::max(1, e->k), q.pending);
    e->job = [&](int w) {
        e->W[w]->sv_load();
        e->W[w]->spec_init(q.pending, d.data(), e->k, pos, r, h1, h0);
        e->W[w]->sv_set_live();
        e->W[w]->set_prev_m(r);
    };
    e->run("qe_trim");
    if (e->ppb) e->ppb->relay_drop(slot);
    q.rb_pos = -1;
    q.synced = false;
    q.lk_stale = true; q.ck = -1;
    q.bhist = -1;
    e->lk_next = 0;
    e->prev_lk = false;
    // (rows a pause archived past pos are not this sequence's any more: the sync of a later turn must write from pos)
    if (q.conv) kve::cut(*q.conv, pos);
    return 1;
}
// debug: the full-vocabulary logits of the last head row (after a plain-decoding start,
// k = 0: the prompt's last position) in token order (rows outside the head: -inf); returns the vocabulary size
int qe_debug_logits(void* p, float* out) {
    FE* e = (FE*)p;
    e->drain();
    for (int t = 0; t < VOCAB; t++) out[t] = -INFINITY;
    for (int r = e->hw(); r < e->ng; r++) {  // (pipeline: the last stage holds the head; PP x TP: its ranks' slices)
        const int nv = e->W[r]->vslice();
        std::vector<float> l(nv);
        std::vector<int> m(nv);
        e->W[r]->copy_logits(l.data(), 1);
        e->W[r]->copy_lmap(m.data());
        for (int i = 0; i < nv; i++)
            if (m[i] >= 0 && m[i] < VOCAB) out[m[i]] = l[i];
    }
    return VOCAB;
}
// debug: slot s (idle) leaves the GPUs: its conversation goes to the host archive as on a pool eviction
int qe_debug_evict(void* p, int s) {
    FE* e = (FE*)p;
    e->drain();
    if (s < 0 || s >= (int)e->sl.size() || e->sl[s].active || !e->pfs.empty()) return -1;
    e->evict_slot(s, true, "debug evict");
    e->update_top();
    e->rebind();
    return 0;
}
// debug: rank r's pooled indexer keys (first nb blocks per QSA layer) -> path
void qe_debug_ikb(void* p, int r, const char* path, int nb) {
    FE* e = (FE*)p;
    e->drain();
    e->W[r]->dump_ikb(path, nb);
}
// Activation capture (steering/make_vector.py): prefill ids[0, n) unsteered in a scratch slot (no prefix reuse, the
// conversations stay as they are) and write out[LAYERS][H] = the mean over the positions [r0, n) of each layer
// output's residual (mean of the 4 HC streams), the point the steering vectors act on. Eager (no graphs). Returns 0,
// or -1 (prompts in flight / no slot).
int qe_capture(void* p, const int* ids, int n, int r0, float* out) {
    FE* e = (FE*)p;
    if (e->ppb) {
        fprintf(stderr, "[qflash] capture: not supported with FLASH_PAR=pp (pipeline stages); run with FLASH_PAR=tp\n");
        return -1;
    }
    if (!e->pfs.empty() || n <= 0 || r0 < 0 || r0 >= n || n + 2 > e->ctx) return -1;
    if (int b = check_ids(ids, n, false); b >= 0) {
        fprintf(stderr, "[qflash] capture: token %d is %d, outside the vocabulary [0, %d)\n", b, ids[b], VOCAB);
        return -1;
    }
    e->drain();
    e->pick_scratch = true;  // ([dyn-slots-r1fix] review L2: a scratch run, not a conversation pick)
    const int y = acquire_slot(e, n, {});
    e->pick_scratch = false;
    if (y < 0) return -1;
    e->bind(y);
    e->job = [&](int r) { e->W[r]->reset_slot(y); e->W[r]->set_steer_slot(y, -1, 0, 0, -1, 1.f); e->W[r]->cap_begin(); };
    e->run("qe_capture");
    std::vector<int> hist;
    for (int i = 0; i < n; i += PFM) {
        const int m = std::min(PFM, n - i);
        std::vector<bf16> rows((size_t)m * H);
        for (int j = 0; j < m; j++) {
            hist.push_back(ids[i + j]);
            ngram_row(e->ht, hist, (int)hist.size() - 1, rows.data() + (size_t)j * H);
        }
        const int skip = std::max(0, std::min(m, r0 - i));
        e->job = [&](int r) { int o; e->W[r]->cap_skip(skip); e->W[r]->prefill(ids + i, i, m, rows.data(), &o, nullptr, nullptr); };
        e->run("qe_capture");
    }
    e->job = [&](int r) { e->W[r]->cap_end(r == 0 ? out : nullptr); };
    e->run("qe_capture");
    for (int k = 0; k < LAYERS * H; k++) out[k] /= (float)(n - r0);
    e->evict_slot(y, true, nullptr);  // scratch: nothing to keep
    e->update_top();
    e->rebind();
    return 0;
}

void qe_reset(void* p) {
    FE* e = (FE*)p;
    e->drain();
    e->pp_drop();
    for (auto& x : e->pfs) e->ppb_quiesce(x.slot, true);
    for (int s = 0; s < (int)e->sl.size(); s++) {
        e->job = [&](int r) { e->W[r]->reset_slot(s, true); };  // ([dyn-slots-r3fix] review L7: a lent block keeps its groups)
        e->run("qe_reset");
        e->sl[s] = Slot{};
        for (Worker* w : e->W) w->ss_release(s);  // [qfn-bdec-lend] (free again: e.g. after the decode calibration)
    }
    e->convs.clear();
    e->pins.clear();
    e->pin_used = 0;
    e->update_top();
    e->rebind();
    e->pfs.clear();
    e->parked.clear();  // ([qfn-ttft-park] their conversations are gone)
}

// ---- slots: FLASH_MAX_SEQS resident sequences share the KV pool; the server sees one (no batched steps yet)
int qe_num_slots(void* p) { FE* e = (FE*)p; return e->batch_api ? (int)e->sl.size() : 1; }
// KV pool of all slots together in positions (VRAM: max_context rounded up to a period; KV in RAM: the RAM pool,
// FLASH_KV_RAM_TOKENS as far as the host could pin it)
long long qe_pool_tokens(void* p) {
    FE* e = (FE*)p;
    // the pool that can hold conversations now: the reserved pool, or with FLASH_KV_RAM_LAZY=1 what is pinned plus
    // what the host can still pin (as refresh_np, without writing np; never below one window: one max_ctx sequence
    // stays pinned from the start)
    int v = e->W[0]->periods();
    for (int r = 0; r < e->ng; r++) v = std::min(v, e->W[r]->kv_ram_periods());
    return std::max<long long>(e->ctx, (long long)v * e->period);
}
int qe_kv_in_ram(void* p) { return ((FE*)p)->W[0]->kv_stream() ? 1 : 0; }  // FLASH_KV=ram
int qe_can_admit(void* p, int n) {
    FE* e = (FE*)p;
    e->refresh_np();
    if ((int)e->pfs.size() >= e->max_pf || n > e->ctx) return 0;
    int act = 0, used = 0;
    for (auto& q : e->sl)
        if (q.active) { act++; used += q.paused ? e->floor_of(q) : q.cap; }
    if (!e->batch_api) return act == 0;
    // a slot that is not generating, and room next to the generating ones (idle ones can be evicted)
    // the region a start gets (ensure_region): n + reserve, at most the whole pool. Uncapped, a prompt within
    // max_prompt_tokens but within `reserve` of the pool size (2 GPUs, KV in VRAM: pool = context = 262144) never fit
    // and waited in the queue forever
    return act < (int)e->sl.size() && used + std::min(e->np, e->periods_for(n + e->reserve)) <= e->np;
}
// room for a new n-token sequence: pause decoding sequences in the pool's own order (the most recently admitted first, as
// room_or_pause; never a prompt being prefilled), only as many as needed and only when that makes it fit (paused ones count
// as out: they resume when room frees). 1: fits now. `prio` is ignored (user decision 2026-11-12; the C API keeps it)
int qe_pause_for(void* p, int n, int /*prio*/) {
    FE* e = (FE*)p;
    e->refresh_np();
    if (!e->batch_api || !e->budget || (int)e->pfs.size() >= e->max_pf || n > e->ctx) return 0;
    int act = 0, used = 0;
    std::vector<int> vs;
    for (int i = 0; i < (int)e->sl.size(); i++) {
        const Slot& q = e->sl[i];
        if (!q.active) continue;
        act++;
        if (q.paused) continue;
        used += q.cap;
        if (q.conv && q.cap && q.pending >= 0 && !e->prefilling(i)) vs.push_back(i);
    }
    if (act >= (int)e->sl.size()) return 0;  // every slot is taken: pausing frees no slot
    const int need = std::min(e->np, e->periods_for(n + e->reserve));  // as qe_can_admit / ensure_region
    if (used + need <= e->np) return 1;
    std::stable_sort(vs.begin(), vs.end(), [&](int a, int b) { return qe_pool::pauses_first(e->sl[a].admit, e->sl[b].admit); });
    size_t k = 0;
    int left = used;
    while (k < vs.size() && left + need > e->np) left -= e->sl[vs[k++]].cap;
    if (left + need > e->np) return 0;  // pausing all of them would not make it fit: pause none
    for (size_t i = 0; i < k; i++) {
        fprintf(stderr, "[qflash] pool: pausing slot %d for a %d-token start\n", vs[i], n);
        if (!e->pause_slot(vs[i])) return 0;
    }
    return 1;
}

// ---- cache tier: prompt-cache bookkeeping
int qe_probe_cached(void* p, const int* ids, int n) {
    FE* e = (FE*)p;
    FE::Src s = e->best(ids, n, false);
    if (!e->budget && s.c && !s.live) return 0;
    return s.L;
}
void qe_set_prio(void* p, int slot, int prio) {
    FE* e = (FE*)p;
    Slot& q = e->sl.at(e->batch_api ? slot : e->cs);
    if (q.conv) q.conv->prio = prio;  // (logs and qe_slot_info; no order reads it)
}
int qe_num_pinned(void* p) { return (int)((FE*)p)->pins.size(); }
int qe_last_copied(void* p) { return ((FE*)p)->last_copied; }
int qe_last_from_archive(void* p) { return ((FE*)p)->last_from_archive ? 1 : 0; }

// ---- archive tier: idle resident sequences -> host memory piece by piece (~budget bytes per GPU per call)
// NaN guard faults so far, and the slot's fault message (1, cleared on read; 0: the slot has none)
long long qe_fault_count(void* p) { return ((FE*)p)->n_fault; }
int qe_slot_fault(void* p, int slot, char* buf, int n) {
    FE* e = (FE*)p;
    if (slot < 0 || slot >= (int)e->fault_msg.size() || e->fault_msg[slot].empty()) return 0;
    if (buf && n > 0) snprintf(buf, n, "%s", e->fault_msg[slot].c_str());
    e->fault_msg[slot].clear();
    return 1;
}
// host memory pressure check (host_mem.h): the server calls it about once a second, also while idle
void qe_mem_guard(void* p) {  // (also the idle reclaim: the next request decodes with the whole expert cache, #1928)
    FE* e = (FE*)p;
    e->mem_guard();
    e->mem_pressure();
    if (!e->ppb) e->reclaim_idle();
    if (!e->ppb) e->pre_archive();  // [dyn-slots-r1fix] (review M3)
    if (e->dk) e->dk_reap();
}
// [disk-eager review M2] the host-memory part of qe_mem_guard alone: no idle reclaim (idle conversations stay in VRAM until
// --persist-idle, as before), no disk index work unless --disk-eager (its finished writes: the superseded file goes)
void qe_mem_pressure(void* p) {
    FE* e = (FE*)p;
    e->mem_guard();
    e->mem_pressure();
    if (e->dk && e->dk_eager) e->dk_reap();
}
int qe_archive_more(void* p, long long budget) {
    FE* e = (FE*)p;
    if (!e->budget || !e->pfs.empty()) return 1;
    e->mem_guard();
    // the host below its margin: no optional copies (they would fill the free ranges the guard is freeing; KV in RAM: the rows
    // it just dropped from a resident conversation, again and again). 2: not now (the server asks again once a second)
    e->mem_pressure();  // (the policy is stepped here too: the server archives while idle without calling qe_mem_guard; review M3)
    if (qe_hostmem::deficit() || qe_memp::holding()) return 2;  // (or host memory pressure: host_pressure.h stage >= 1)
    for (int s = 0; s < (int)e->sl.size(); s++) {
        Slot& q = e->sl[s];
        if (!q.conv || q.synced || q.active) continue;
        if (s == e->cs) e->drain();
        const int hn = q.hist.size();
        if (q.conv->kv_n < hn) {
            // positions per call from the KV bytes per position of the busiest card (a full period)
            size_t per = 0;
            for (int r = 0; r < e->ng; r++) {
                std::vector<Worker::Piece> ps;
                e->W[r]->kv_pieces_at(0, 0, e->period, ps);
                per = std::max(per, FE::bytes_of(ps));
            }
            const long long np = std::max<long long>(1, budget / std::max<size_t>(per, 1));
            const int upto = (int)std::min<long long>(hn, ((long long)q.conv->kv_n / e->period + np) * e->period);
            if (!e->sync(s, upto, false, FE::ROOM_NONE)) continue;  // optional: it does not fit, it stays in VRAM
            if (upto < hn) return 0;
        }
        if (!e->sync(s, 1 << 30, true, FE::ROOM_NONE)) continue;
        // [disk-eager] its copy is whole now: the file goes to the writer (off this thread; the slot keeps serving)
        if (e->dk && e->dk_eager && q.synced && !q.fault && q.conv) e->dk_enqueue(*q.conv, false, true);
        return 0;
    }
    return 1;
}
// archive the idle resident sequences; with the disk cache queue their files, without waiting for the disk: a request arriving
// during an idle save starts at once. qe_disk_flush waits (shutdown)
void qe_persist(void* p) {
    while (!qe_archive_more(p, 1LL << 40)) {}
    FE* e = (FE*)p;
    if (e->dk) e->dk_persist();
}
// until the queued files are written, at most `seconds`; 1: all done (or no disk cache), 0: the time ran out. Any thread
int qe_disk_flush(void* p, double seconds) {
    FE* e = (FE*)p;
    return !e->dk || e->dk->wait(seconds) ? 1 : 0;
}
int qe_num_archives(void* p) {
    FE* e = (FE*)p;
    int c = 0;
    for (auto& v : e->convs) c += v.end || !v.ck.empty();
    return c;
}
int qe_num_disk_archives(void* p) { return ((FE*)p)->dk_n.load(); }

// ---- monitor tier
void qe_slot_info(void* p, int i, long long* out) {
    FE* e = (FE*)p;
    Slot& q = e->batch_api ? e->sl.at(i) : e->S();
    out[0] = (long long)q.base * e->period;
    out[1] = (long long)q.cap * e->period;
    out[2] = q.hist.size();
    out[3] = q.active;
    out[4] = (long long)q.used;
    out[5] = q.conv ? q.conv->prio : 1;
    out[6] = q.paused;
}
// the known conversations, least recently used first (the order eviction and archive drops take them; /api/stats
// "conversations"): per row id, tokens, slot (-1: archive only), seconds since the last use x 1000, LRU tick, generating
// now. Returns the rows written (at most max). Engine thread
int qe_conv_list(void* p, long long* out, int max) {
    FE* e = (FE*)p;
    std::vector<const Conv*> v;
    for (const Conv& c : e->convs) v.push_back(&c);
    std::stable_sort(v.begin(), v.end(), [](const Conv* a, const Conv* b) { return a->used < b->used; });
    const double now = FE::now_ms() / 1e3;
    int n = 0;
    for (const Conv* c : v) {
        if (n >= max) break;
        long long* o = out + (size_t)n * 6;
        const bool res = c->slot >= 0 && c->slot < (int)e->sl.size();
        o[0] = c->id;
        o[1] = res ? (long long)e->sl[c->slot].hist.size() : (long long)c->toks.size();
        o[2] = res ? c->slot : -1;
        o[3] = c->t_used > 0 ? (long long)((now - c->t_used) * 1000.0) : -1;
        o[4] = (long long)c->used;
        o[5] = res && e->sl[c->slot].active ? 1 : 0;
        n++;
    }
    return n;
}
void qe_archive_info(void* p, double* out) {
    FE* e = (FE*)p;
    out[0] = qe_num_archives(p);
    out[1] = (double)e->hpool.used();
    out[2] = e->dk_n.load();
    out[3] = (double)e->dk_b.load();
    out[4] = (double)e->hpool.pinned();
    out[5] = (double)std::min(e->hpool.used(), e->hpool.pinned());
}
// [dyn-slots-r0] dynamic slots, up to n values: [0] max slots M, [1] claimed now A, [2] A peak,
// [3] grows (a lent block claimed for a new conversation), [4] reuses (an idle conversation archived for it), [5] free
// claimed slots taken, [6] refused (queued) picks, [7] idle reclaims (conversations that left VRAM for the cache), [8] dynamic
// rule on, [9] block claims (rank 0), [10] claim us sum, [11] claim us max, [12] cache groups the claims dropped (rank 0),
// [13] idle conversations archived in idle time for the next reuse (pre_archive), [14] reuse archive writes on a new
// request's path: us sum, [15] us max ([dyn-slots-r2fix] review L3). [6] counts distinct prompts refused NO_ROOM (a parked
// reply's resume is not counted); [7] counts both the KV-in-VRAM reclaims and the KV-in-RAM state-block reclaims.
// [dyn-slots-r3] [16] lazy blocks backed (rank 0), [17] their map us sum, [18] maps refused (no card could back one), [19] MB of
// expert groups moved to host for them (rank 0).
// Engine thread (engine.py pool_info runs there): the plain counters are written by the engine thread, the worker ones are atomics
int qe_slot_counters(void* p, long long* out, int n) {
    FE* e = (FE*)p;
    static const bool dyn = env_int("FLASH_DYN_SLOTS", 1) != 0;
    const Worker* w = e->W.empty() ? nullptr : e->W[0];
    const long long v[] = {(long long)e->sl.size(), e->claimed_n(), std::max(e->a_peak, e->claimed_n()), e->n_dgrow, e->n_dreuse,
                           e->n_dfree, e->n_dqueue, e->n_reclaim, dyn ? 1 : 0, w ? w->ss_claim_n_.load() : 0,
                           w ? w->ss_claim_us_.load() : 0, w ? w->ss_claim_max_us_.load() : 0, w ? w->ss_claim_drop_.load() : 0, e->n_prearch,
                           e->n_dwrite_us, e->n_dwrite_max_us, w ? w->ss_map_n_.load() : 0, w ? w->ss_map_us_.load() : 0, e->n_map_refused,
                           w ? w->ss_map_moved_.load() >> 20 : 0};
    const int k = std::min<int>(n, (int)(sizeof v / sizeof v[0]));
    for (int i = 0; i < k; i++) out[i] = v[i];
    return k;
}
void qe_pool_counters(void* p, long long* out) {
    FE* e = (FE*)p;
    out[0] = e->n_grow;
    out[1] = e->n_move;
    out[2] = e->n_slot_evict;
    out[3] = e->n_pause;
    out[4] = e->n_resume;
    long long np2 = 0;
    for (auto& q : e->sl) np2 += q.paused;
    out[5] = np2;
}

// the host-RAM plan of this run (host_budget.h) as JSON: MemTotal / MemAvailable at boot, reserve, each consumer's
// planned size, what was reduced and why, warnings; the bytes written (without the 0), -1: buffer too small
// cached CUDA graphs per card as JSON (graph budget FLASH_GRAPH_MB, /api/stats "graphs"): estimated MB now and at
// the peak, the budget, graphs destroyed to stay in it (the budget) / for any reason, graphs larger than the budget,
// instantiate out-of-memory events, steps run eagerly after a failed retry. Lock-free (atomic counters): safe while
// the engine runs. Returns the length, -1 if buf is too small.
int qe_graph_info(void* p, char* buf, int n) {
    FE* e = (FE*)p;
    struct C { long long est = 0, peak = 0, bud = 0, fit = 0, ev = 0, big = 0, oom = 0, eager = 0, pfe = 0, pfn = 0; };
    std::map<int, C> card;
    for (const Worker* w : e->W) {
        if (!w) continue;
        C& c = card[w->device()];
        c.est += (long long)w->gbytes_.load(std::memory_order_relaxed);
        c.peak += (long long)w->gpeak_.load(std::memory_order_relaxed);
        c.bud += (long long)w->gbudget_;
        c.fit += w->gfit_.load(std::memory_order_relaxed);
        c.ev += w->graphs_evicted_.load(std::memory_order_relaxed);
        c.big += w->gbig_.load(std::memory_order_relaxed);
        c.oom += w->graph_oom_.load(std::memory_order_relaxed);
        c.eager += w->graph_eager_.load(std::memory_order_relaxed);
        c.pfe += w->pf_eager_.load(std::memory_order_relaxed);
        c.pfn += w->pf_noroom_.load(std::memory_order_relaxed);
    }
    std::string j = "{\"cards\":[";
    char b[384];
    bool first = true;
    for (auto& [d, c] : card) {
        snprintf(b, sizeof b, "%s{\"gpu\":%d,\"est_mb\":%.1f,\"peak_mb\":%.1f,\"budget_mb\":%.1f,\"budget_evictions\":%lld,"
                 "\"evicted\":%lld,\"too_big\":%lld,\"oom\":%lld,\"eager\":%lld,\"pf_eager\":%lld,\"pf_noroom\":%lld}", first ? "" : ",",
                 d, c.est / 1048576.0, c.peak / 1048576.0, c.bud / 1048576.0, c.fit, c.ev, c.big, c.oom, c.eager, c.pfe, c.pfn);
        j += b;
        first = false;
    }
    j += "]}";
    if (!buf || n <= (int)j.size()) return -1;
    memcpy(buf, j.c_str(), j.size() + 1);
    return (int)j.size();
}

int qe_host_mem_info(void* p, char* buf, int n) {
    // the boot plan + "pressure": the runtime state (host_pressure.h) and whether the n-gram table is pinned now
    FE* e = (FE*)p;
    std::string j = e->hb_json;
    if (j.size() >= 2 && j.back() == '}') {
        j.pop_back();
        std::lock_guard<std::mutex> l(e->press_mu);
        if (e->press_json.size() > 2) j += std::string(j.size() > 1 ? ", " : "") + "\"pressure\": " + e->press_json;
        j += "}";
    }
    if (!buf || n <= (int)j.size()) return -1;
    memcpy(buf, j.c_str(), j.size() + 1);
    return (int)j.size();
}

// the parallel mode of this run (FLASH_PAR / the boot-time pick) as JSON: mode, forced, why, probe numbers, model
// estimates; with mode B also the prompt counters. 0: mode tp, 1 pp_prefill, 2 pp
int qe_par_info(void* p, char* buf, int n) {
    FE* e = (FE*)p;
    std::string j = e->par_json;
    if (e->ppb && j.size() > 1) {
        char x[512];
        const PpEngine::BgStats b = e->ppb->bg_stats();
        snprintf(x, sizeof x, ", \"pipeline_prompts\": %lld, \"pipeline_tokens\": %lld, \"pipeline_ms\": %.0f, \"region_waits\": %lld, "
                 "\"decode_calls\": %lld, \"decode_group_steps\": %lld, \"decode_parks\": %lld, \"decode_stops\": %lld, \"decode_joins\": %lld, "
                 "\"decode_leaves\": %lld, \"decode_settles\": %lld}", e->ppb_jobs, e->ppb_tok, e->ppb_ms, e->ppb_waits, b.calls, b.steps, b.parks,
                 b.stops, b.joins, b.leaves, e->ppb_settles);
        j = j.substr(0, j.size() - 1) + x;
    }
    if (buf && n > 0) snprintf(buf, n, "%s", j.c_str());
    return e->ppb ? 2 : e->pph ? 1 : 0;
}

// QE_DECODE_COMM=auto (club-3090 #1926): the decode collectives' path is picked by timing real decode steps of this
// model on this box, P2P SM stores into the peers vs pinned host memory, for single-sequence steps (c=1) and for
// batched steps (4 sequences) separately. The co-run tax that makes peer stores slow on some boards shows only next to
// the real kernels (our 3x3090: idle all-reduce host 2.1-2.8x P2P, end to end -9 to -30 %), so neither the tax probe
// nor an idle collective benchmark decides. A dummy prompt (fixed token ids), greedy, lookup off, MTP as configured;
// the two paths give bit-identical tokens, so both time the same work. Interleaved rounds (P2P leg, host leg) x
// QE_DECODE_CAL_ROUNDS (4), the median per path; host only when faster by the margin (5 %) and in 3 of 4 rounds.
// qe_reset afterwards; when P2P wins every mode the host candidates are freed.
static void decode_calibrate(FE* e, const char* model_dir, const std::string& extra) {
    const auto t0 = std::chrono::steady_clock::now();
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
    const int nbw = std::max(0, env_int("QE_DECODE_CAL_NB", 4));  // batched leg: 4 sequences (0: none)
    const int nb = e->batch_api && nbw >= 2 && (int)e->sl.size() >= nbw && !e->ppb ? nbw : 0;
    const std::string dkey = comm_decode_key(e->devs.data(), e->ng, e->comm.p2p, "QFN", model_dir, e->kmax, nb, steps, warm, margin, extra);
    {  // the start-up cache (comm_cache.h): the same cards, links, driver, build and model measured before
        DecodeCal dc;
        if (!e->comm.dcal_fresh && comm_decode_cache_get(dkey, dc)) {
            e->each([&](Worker* w) { w->set_dpath(dc.x[0], dc.x[1]); }, "decode path");
            if (dc.x[0] == kXferP2P && dc.x[1] == kXferP2P) {
                e->each([&](Worker* w) { w->free_dhost(); }, "decode path");
                comm_free_decode_host(e->comm);
            }
            e->comm.dxfer = dc.x[0];
            e->dc_path[0] = dc.x[0], e->dc_path[1] = dc.x[1];
            comm_decode_cache_log(dc);
            return;
        }
    }
    std::vector<int> ids(96);
    for (int i = 0; i < (int)ids.size(); i++) ids[i] = 1000 + (int)((i * 7919u + 13u) % 60000u);
    std::vector<int> out(64 * std::max(nb, 1)), cnt(std::max(nb, 1));
    const unsigned long long t0us = comm_now_us();  // (the busy check: GPU use by other processes since here)
    bool noisy = false;  // not cached: the pinning wait timed out (27B) or an extra leg failed
    CommBusyWatch bwatch(e->devs.data(), e->ng);  // (other processes' GPU use, polled after every leg: comm_cache.h)
    bwatch.start(comm_now_us());
    bool ok = true;
    // [dyn-slots-r3fix] (review L7) the lazy blocks backed before the legs: those the batched legs back are given back after them
    std::vector<unsigned long long> lazy_pre(e->ng);
    for (int r = 0; r < e->ng; r++) lazy_pre[r] = e->W[r]->ss_mapped_mask();
    // the dummy steps leave no trace in the expert cache (which groups are resident changes later outputs)
    e->each([&](Worker* w) { w->ec_freeze(true); }, "decode calibration");
    // ms per step of one leg on path x (0 single, 1 batched); < 0: the leg could not run
    auto leg = [&](int x, bool batched, int xh = -1) -> double {  // xh: attention exchanges (-1: with x)
        const unsigned long long ls = comm_now_us();
        struct Poll { CommBusyWatch& w; unsigned long long t; ~Poll() { w.poll(t); } } poll{bwatch, ls};
        e->each([&](Worker* w) { w->set_dpath(x, x, xh); }, "decode path");
        std::vector<int> slots;
        // lookup back on for every started slot on every exit (a worker-side flag qe_reset keeps; review round 2 N4:
        // a failed second start returned before the clear and left lookup off on the first slot for the run)
        struct Lk {
            FE* e;
            std::vector<int>& s;
            ~Lk() {
                for (int sl : s) qe_set_no_lookup(e, sl, 0);
                e->each([](Worker* w) { w->lk_forget_k(); }, "lookup k reset");  // [q35-lkcal]
            }
        } lk{e, slots};
        for (int i = 0; i < (batched ? nb : 1); i++) {
            std::vector<int> q = ids;
            q[0] += i;  // distinct prompts (no prefix reuse between the slots)
            if (qe_start3(e, q.data(), (int)q.size(), e->kmax, 0, 0) < 0) return -1.0;  // (returns the first token)
            const int sl = qe_last_slot(e);
            slots.push_back(sl);
            qe_set_no_lookup(e, sl, 1);
        }
        auto one = [&] {
            if (batched) qe_step_batch(e, slots.data(), (int)slots.size(), out.data(), cnt.data());
            else qe_spec_step(e, out.data());
        };
        for (int i = 0; i < warm; i++) one();
        e->drain();
        const auto a = std::chrono::steady_clock::now();
        for (int i = 0; i < steps; i++) one();
        e->drain();
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count() / steps;
        for (int sl : slots) qe_set_no_lookup(e, sl, 0);  // (before the reset; the guard repeats it harmlessly)
        qe_reset(e);
        return ms;
    };
    double tp[2] = {-1, -1}, th[2] = {-1, -1};
    int pick[2] = {kXferP2P, kXferP2P};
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
    e->drain();
    e->each([&](Worker* w) { w->ec_freeze(false); }, "decode calibration");
    // FLASH_EC_VERIFY (debug): the expert-cache slots right after the calibration (ec_freeze review 2: the frozen steps
    // must leave every live slot as it was)
    if (env_int("FLASH_EC_VERIFY", 0)) e->each([&](Worker* w) { w->ec_verify("after calibration"); }, "ec_verify");
    e->each([&](Worker* w) { w->set_dpath(pick[0], pick[1]); }, "decode path");  // (exchanges on host: both modes host)
    if (pick[0] == kXferP2P && pick[1] == kXferP2P) {  // the host candidates are not needed
        e->each([&](Worker* w) { w->free_dhost(); }, "decode path");
        comm_free_decode_host(e->comm);
    }
    e->comm.dxfer = pick[0];
    e->dc_path[0] = pick[0], e->dc_path[1] = pick[1];
    qe_reset(e);
    // ([dyn-slots-r3fix] review L7: no slot holds a conversation now; a block backed only for the legs goes back to reserved
    // address space, its moved expert groups come back through vram_tick. A leg refused for lack of VRAM made ok false or noisy:
    // never cached, below)
    bool cs_added = false;  // (the bound slot's block among them: slot 0, always backed, is bound first)
    for (int r = 0; r < e->ng && e->cs < 64; r++) cs_added |= ((e->W[r]->ss_mapped_mask() & ~lazy_pre[r]) >> e->cs) & 1ull;
    if (cs_added) e->bind(0);
    e->job = [&](int r) {
        const unsigned long long add = e->W[r]->ss_mapped_mask() & ~lazy_pre[r];
        for (int s2 = 0; s2 < 64; s2++)
            if ((add >> s2) & 1ull) e->W[r]->ss_unmap(s2);
    };
    e->run("decode calibration: lazy blocks back");
    if (ok) {
        // not cached (measured again at the next start): rounds that disagree, or another compute process on the cards
        // (review M2)
        // review round 2 (N3): only a host pick that was not unanimous is refused (the risky direction); a P2P pick
        // (host median not faster by the margin) is cached whatever the round count
        bool split = false;
        for (int b = 0; b < (nb ? 2 : 1); b++) split |= pick[b] == kXferHost && hwins[b] != rounds;
        std::string why;
        if (split || noisy || comm_cache_busy(e->devs.data(), e->ng, why, t0us, &bwatch)) {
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
                        "sequence: %s (P2P %.2f, host memory %.2f ms/step, host faster in %d/%d)%s; calibration %.0f ms\n", rounds,
                steps, nm(pick[0]), tp[0], th[0], hwins[0], rounds, bl, ms);
    else
        fprintf(stderr, "[comm] decode collectives (QE_DECODE_COMM=auto): calibration could not run a decode step, P2P SM stores "
                        "(%.0f ms)\n", ms);
}
}  // extern "C"
