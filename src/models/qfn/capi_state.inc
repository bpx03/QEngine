// Flash-Next / Qwen4 C API: archive memory, engine state. Lines 114-1136 of flash_capi.cpp before the R5 split.
// Holds: HostPool, HBlob / Seg / State, Conv, Pin, Slot, PpHy; struct FE opens: fields, rank pool, conversations.
// Piece of capi.cpp, included inside the anonymous namespace after the n-gram row helpers.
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
    // keeps its margin (memory_host.h: MemAvailable - margin >= two slabs; else it waits and retries)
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
                // (host memory pressure, memory_pressure.h stage >= 1: no growth either; the stage line says why)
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
                // fails, engine.h), under the driver gate (drv_gate.h, issue #32): between engine jobs, never while a step's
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
                // (memory_pressure.h slow_pin_is_pressure): pause pinning, 30 s doubling to 8 min. On a host with room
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
    // size; where its pieces would go (memory_slabs.h plan); a planned range carved (claim: counted like an alloc, the source is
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
    size_t tail = 0;          // [park-lossless] the last bytes of card 0's buffer: the drafter's rows (State::dctx)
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
    for (size_t i = 0, n = (b.n[r] - (r ? 0 : b.tail)) / 4; i < n; i++) c += (w[i] & 0x7f800000u) == 0x7f800000u;
    return c;
}
struct State : HBlob {                               // recurrent state after the positions [0, pos)
    int pos = 0, prev_m = 0;
    int dctx = 0;                                    // [park-lossless] the drafter's rows below this position follow (0: none)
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
    int turns = 0;                            // [dyn-slots-r1] starts of it (requests; a fork starts at 0): a warm idle one (kv_slots.h)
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
    std::shared_ptr<const Worker::BiasMap> bias;  // [logit-bias] the reply's logit_bias (qe_logit_bias), null: none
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
    bool fault_keep = false;  // [pause-room] the request failed for no room (FE::fail_slot's keep): the rows that ran are not the conversation's end, so its archive keeps its earlier state and qe_release evicts the slot without a write (the client's retry resumes from it) instead of forgetting the conversation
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
    SafeTensors st, mst;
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
    // host-RAM plan at boot (memory_budget.h; qe_host_mem_info, /api/stats): the n-gram table pinned or read from the page
    // cache, the archive and pinned-prefix budgets
    qe_hostbudget::In hb_in;
    double hb_dfl = 0;  // [q35-dfl-rev2 L5] the DFlash2 drafter's pinned bytes counted in hb_in.fixed (0: none)
    qe_hostbudget::Out hb;
    qe_disktier::In dt_in;  // [disk-tier-r0] the expert-tier probe (tier_disk.h; Qwen4)
    bool ng_pinned = true;
    std::string hb_json = "{}";
    // runtime host-memory pressure (memory_pressure.h): the policy (stepped by qe_mem_guard), the archive's cap while it holds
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
    bool mtp_k_logged = false;  // the cap line: printed once, on the first request the cap shortens
    int lk_next = 0;         // device lookup drafts for the next step (FLASH_LOOKUP=1; 0: MTP step)
    bool prev_lk = false;    // the last step was a lookup step (only the fill's MTP draft exists)
    // lookahead (qe_set_lookahead): a step launched ahead, not yet returned
    bool lookahead = true, no_ahead = false, inflight = false, ahead_lk = false;
    int ahead_ks = 0;
    int ahead_ck = -1;  // [park-lossless] Slot::ck the launched step used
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
        // the dropped step advanced the speculative state on the devices: back to what it was before the launch (its own
        // rows are not committed, the ones before it are). [park-lossless] with the drafts it verified and the sampling
        // counter: the step that runs instead gives the tokens the dropped one would have given
        if (k > 0 && q.pending >= 0 && q.hist.size() >= 1) {
            for (int r = 0; r < ng; r++) W[r]->ahead_restore();
            q.lk_stale = true; q.ck = ahead_ck;  // (q.dr, [q4-stop-ahead]: taken before the launch, the restored drafts)
        } else q.dr_h = -1;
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
    int archive_min = 0;          // FLASH_ARCHIVE_MIN_TOKENS (0: archive all; > 0: skip shorter tails past pinned prefix)
    std::list<Pin> pins;          // pinned system-end prefixes (FLASH_PREFIX_GB; needs the archive)
    size_t pin_budget = 0, pin_used = 0;
    long long n_pin = 0, n_pin_hit = 0, n_pin_drop = 0;
    int pinned_prefix_len(const Slot& q) const {
        if (!q.conv || pins.empty()) return 0;
        int best = 0;
        for (const auto& x : pins) {
            const int P = (int)x.toks.size();
            if (kve::pin_counts(x.toks, x.steer, q.hist, q.conv->steer) && P > best) best = P;
        }
        return best;
    }
    bool arch_skip(const Slot& q) const {
        return archive_min > 0 && q.conv && kve::skip_archive(archive_min, (int)q.hist.size(), pinned_prefix_len(q), q.paused, q.conv->parked > 0);
    }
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
        bool pp_no_room = false;  // [pause-room] a micro-batch had no room next to the KV rows in use (SrvJob::no_room)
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
        std::shared_ptr<const Worker::BiasMap> bias;  // [logit-bias]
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
        if (s != cs) keep_wide();  // [park-lossless]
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

