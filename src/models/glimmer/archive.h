#pragma once
// Tier 5 Host-RAM + Disk KV Archive & Warm System-Prefix Snapshot Cache for Muse Glimmer 1.5.
//
// Design:
// - Stores exact per-GPU KV state for a sequence of length L:
//     * 39 SWA-2048 layers: [n_swa][2 (K,V)][min(L, swa_cap)][nkv_l][128] BF16 (<= 41.2 MB/GPU)
//     * 13 Global NoPE layers: [n_glb][ceil(L/64) pages] packed BF16 or Q4-g32
// - Short vs. long conversation policy:
//     * `archive_min_tokens` (GLIMMER_ARCHIVE_MIN_TOKENS / QE_ARCHIVE_MIN_TOKENS / FLASH_ARCHIVE_MIN_TOKENS):
//       conversations shorter than this skip RAM archiving so short one-shot bursts never evict long sessions.
//     * `prefix_snaps` (GLIMMER_PREFIX_SNAP=1): small protected RAM cache for shared system prompts
//       (`256 <= hint <= sliding_window`) so new short/long sessions keep instant prefix hits even after
//       long conversations' SWA rings wrap past position 0.
//     * `disk_min_tokens` (GLIMMER_DISK_MIN_TOKENS / QE_DISK_MIN_TOKENS / FLASH_DISK_MIN_TOKENS):
//       controls which archived conversations persist to cold disk storage (--disk-cache DIR).
// - Host memory safety:
//     * Uses src/common/memory_host.h (qe_hostmem::headroom / deficit / charged) + malloc_trim(0) on Linux
//       so the RAM archive yields cleanly under host memory pressure (qe_mem_guard / qe_mem_pressure).
// - Cold disk persistence:
//     * Atomic write (<file>.tmp -> rename) on a dedicated background writer thread (never stalls decode),
//       model+KV-format fingerprinting, CRC64 payload verification on load, startup index scan, LRU eviction.

#include "config.h"
#include "../../common/env.h"
#include "../../common/memory_host.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <dirent.h>
#include <memory>
#include <mutex>
#include <string>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>

#ifdef __linux__
#include <malloc.h>
#endif

namespace glimmer {

constexpr int kArchKvPageSize = 64;
constexpr int kArchDflMaxBlock = 16;

inline uint64_t fnv64_update(uint64_t h, const void* data, size_t n) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < n; i++) {
        h ^= p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

inline uint64_t fnv64_bytes(const void* data, size_t n) {
    return fnv64_update(14695981039346656037ULL, data, n);
}

inline uint64_t hash_token_ids(const int* ids, size_t n) {
    return fnv64_bytes(ids, n * sizeof(int));
}

inline uint64_t compute_model_fingerprint(const Config& cfg, int ngpu, bool use_kv4) {
    uint64_t h = 14695981039346656037ULL;
    int vals[10] = {
        cfg.layers, cfg.hidden, cfg.n_q, cfg.n_kv, cfg.head_dim,
        cfg.vocab, cfg.sliding_window, ngpu, use_kv4 ? 1 : 0, kArchKvPageSize
    };
    h = fnv64_update(h, vals, sizeof(vals));
    for (bool b : cfg.is_swa) {
        uint8_t v = b ? 1 : 0;
        h = fnv64_update(h, &v, 1);
    }
    return h;
}

// SWA-2048-safe prefix match (matches Engine::Impl::safe_lcp exactly)
inline int arch_safe_lcp(const std::vector<int>& cached, const int* ids, int n, int swa_win) {
    const int clen = (int)cached.size();
    if (clen == 0 || n <= 1) return 0;
    int match = 0;
    const int lim = std::min(clen, n);
    while (match < lim && cached[match] == ids[match]) match++;
    if (match == n && match > 0) match--;  // always run at least 1 token for fresh logits
    if (match == 0) return 0;
    const int kv_cap = swa_win + kArchDflMaxBlock;
    const int ring_lo = std::max(0, clen - kv_cap);
    const int need_lo = std::max(0, match - swa_win);
    if (ring_lo > need_lo) return 0;
    return match;
}

// Reference-counted host buffer for an SWA-only ring checkpoint (~40 MB/GPU).
// Automatically tracks total live checkpoint bytes and qe_hostmem::charged() without double-counting
// when shared across live slots, donor copies, and Tier 5 RAM archive entries.
inline std::atomic<size_t>& swa_ckpt_live_bytes() {
    static std::atomic<size_t> bytes{0};
    return bytes;
}

struct SwaCkptBuf {
    std::vector<uint8_t> data;
    explicit SwaCkptBuf(size_t n) : data(n) {
        swa_ckpt_live_bytes().fetch_add(n);
        qe_hostmem::charged().fetch_add((long long)n);
    }
    ~SwaCkptBuf() {
        const size_t n = data.size();
        swa_ckpt_live_bytes().fetch_sub(n);
        qe_hostmem::charged().fetch_sub((long long)n);
    }
    SwaCkptBuf(const SwaCkptBuf&) = delete;
    SwaCkptBuf& operator=(const SwaCkptBuf&) = delete;
};

struct SwaCkpt {
    int pos = 0;          // exact token count when the 39 SWA rings were captured
    int swa_rows = 0;     // min(pos, swa_cap)
    size_t total_bytes = 0;
    bool pinned = false;  // system prompt / message boundary (kept ahead of periodic checkpoints)
    std::shared_ptr<SwaCkptBuf> shards[2];
};

struct LcpMatch {
    int lcp = 0;        // usable prefix length (<= n - 1)
    int ckpt_idx = -1;  // -1: live/end SWA ring directly usable; >=0: restore ckpts[ckpt_idx]
};

// SWA-2048-safe prefix match with fallback to saved SWA-only ring checkpoints when the end ring wrapped.
inline LcpMatch safe_lcp_ckpts(const std::vector<int>& cached,
                               const std::vector<SwaCkpt>& ckpts,
                               const int* ids, int n, int swa_win) {
    const int clen = (int)cached.size();
    if (clen == 0 || n <= 1) return {0, -1};
    int match = 0;
    const int lim = std::min(clen, n);
    while (match < lim && cached[match] == ids[match]) match++;
    if (match == n && match > 0) match--;  // always run at least 1 token for fresh logits
    if (match == 0) return {0, -1};

    const int kv_cap = swa_win + kArchDflMaxBlock;
    const int ring_lo = std::max(0, clen - kv_cap);
    const int need_lo = std::max(0, match - swa_win);
    if (ring_lo <= need_lo) return {match, -1};

    LcpMatch best{0, -1};
    int best_ck_pos = 0;
    for (int i = 0; i < (int)ckpts.size(); i++) {
        const auto& ck = ckpts[i];
        if (ck.pos <= 0 || ck.pos > clen || !ck.shards[0]) continue;
        const int p = std::min(match, ck.pos);
        if (p <= 0) continue;
        const int ck_ring_lo = std::max(0, ck.pos - kv_cap);
        const int p_need_lo = std::max(0, p - swa_win);
        if (ck_ring_lo > p_need_lo) continue;
        if (p > best.lcp || (p == best.lcp && ck.pos < best_ck_pos)) {
            best = {p, i};
            best_ck_pos = ck.pos;
        }
    }
    return best;
}

struct DiskHeader {
    char magic[8];            // "GLKV0002"
    uint64_t fingerprint;
    uint32_t ngpu;
    uint32_t use_kv4;
    uint32_t n_swa;
    uint32_t n_glb;
    uint32_t n_tokens;
    uint32_t swa_rows;
    uint32_t n_pages;
    int32_t prio;
    uint64_t affinity;
    uint64_t content_hash;
    uint64_t shard_bytes;
    uint64_t payload_hash;
    uint64_t steer_key;
};

struct ArchiveEntry {
    uint64_t conv_id = 0;
    uint64_t affinity = 0;
    uint64_t last_use = 0;
    std::chrono::steady_clock::time_point last_tp = std::chrono::steady_clock::now();
    int prio = 1;
    std::vector<int> ids;
    int swa_rows = 0;
    int n_pages = 0;
    uint64_t content_hash = 0;
    uint64_t steer_key = 0;
    size_t total_bytes = 0;
    bool on_disk = false;
    bool is_prefix_snap = false;
    std::shared_ptr<std::vector<uint8_t>> shards[2];
    std::vector<SwaCkpt> swa_ckpts;
};

struct DiskEntry {
    uint64_t conv_id = 0;
    uint64_t affinity = 0;
    uint64_t last_use = 0;
    std::chrono::steady_clock::time_point last_tp = std::chrono::steady_clock::now();
    int prio = 1;
    std::vector<int> ids;
    int swa_rows = 0;
    int n_pages = 0;
    uint64_t content_hash = 0;
    uint64_t steer_key = 0;
    size_t shard_bytes = 0;
    size_t file_bytes = 0;
    std::string path;
};

struct ArchiveMatch {
    enum Kind { NONE = 0, RAM = 1, PREFIX = 2, DISK = 3 };
    Kind kind = NONE;
    int lcp = 0;
    uint64_t content_hash = 0;
    size_t idx = 0;
    int ckpt_idx = -1;
};

class ArchiveManager {
public:
    void init(const Config& cfg, int ngpu, int nkv_l, bool use_kv4) {
        ngpu_ = ngpu;
        nkv_l_ = nkv_l;
        use_kv4_ = use_kv4;
        swa_win_ = cfg.sliding_window;
        swa_cap_ = cfg.sliding_window + kArchDflMaxBlock;
        n_swa_ = 0;
        n_glb_ = 0;
        for (bool b : cfg.is_swa) {
            if (b) n_swa_++; else n_glb_++;
        }
        fingerprint_ = compute_model_fingerprint(cfg, ngpu, use_kv4);

        // RAM archive budget (GiB): GLIMMER_KV_ARCHIVE_GB > QE_KV_ARCHIVE_GB > default 16 GiB (capped by host RAM)
        double ram_gb = env_double("GLIMMER_KV_ARCHIVE_GB", -1.0);
        if (ram_gb < 0.0) ram_gb = env_double("QE_KV_ARCHIVE_GB", -1.0);
        if (ram_gb < 0.0) {
            const size_t avail = qe_hostmem::available(true);
            const size_t marg = qe_hostmem::margin();
            const size_t safe = (avail > marg) ? ((avail - marg) / 2) : 0;
            ram_budget_ = std::min<size_t>((size_t)16ULL << 30, safe);
        } else {
            ram_budget_ = (size_t)(std::max(0.0, ram_gb) * (double)(1ULL << 30));
        }

        // Short-conversation filter (tokens): prevents short one-shots from evicting long sessions
        archive_min_tokens_ = env_int("GLIMMER_ARCHIVE_MIN_TOKENS", -1);
        if (archive_min_tokens_ < 0) archive_min_tokens_ = env_int("QE_ARCHIVE_MIN_TOKENS", -1);
        if (archive_min_tokens_ < 0) archive_min_tokens_ = env_int("FLASH_ARCHIVE_MIN_TOKENS", 0);
        if (archive_min_tokens_ < 0) archive_min_tokens_ = 0;

        // Warm system-prompt prefix snapshot cache (protects shared system prompts past SWA wrap)
        prefix_snap_enabled_ = (env_int("GLIMMER_PREFIX_SNAP", 1) != 0);
        prefix_budget_ = (size_t)std::max(0, env_int("GLIMMER_PREFIX_MB", 1024)) * (1ULL << 20);

        // SWA-only ring prefix checkpoints (host RAM; resumes past SWA-2048 wrap when prompt tail changes)
        ckpt_enabled_ = (env_int("GLIMMER_CKPT", 1) != 0);
        double ck_gb = env_double("GLIMMER_CKPT_GB", -1.0);
        if (ck_gb < 0.0) {
            const size_t avail = qe_hostmem::available(true);
            const size_t marg = qe_hostmem::margin();
            const size_t safe = (avail > marg) ? ((avail - marg) / 4) : 0;
            const size_t base = (ram_budget_ > 0) ? (ram_budget_ / 2) : (2ULL << 30);
            ckpt_budget_ = std::min({(size_t)8ULL << 30, base, safe});
        } else {
            ckpt_budget_ = (size_t)(std::max(0.0, ck_gb) * (double)(1ULL << 30));
        }
        if (ckpt_budget_ == 0) ckpt_enabled_ = false;
        ckpt_keep_ = std::clamp(env_int("GLIMMER_CKPT_KEEP", 10), 1, 64);
        arch_ckpts_ = std::clamp(env_int("GLIMMER_ARCH_CKPTS", 4), 0, 16);
        ckpt_every_ = std::max(2048, env_int("GLIMMER_CKPT_EVERY", 8192));
        tail_ckpt_ = std::max(0, env_int("GLIMMER_TAIL_CKPT", 16384));
        tail_step_ = std::clamp(env_int("GLIMMER_TAIL_STEP", 1024), 256, 4096);

        // Disk cache settings (--disk-cache sets QE_DISK_CACHE / QE_DISK_CACHE_GB / QE_DISK_EAGER)
        const char* ddir = env_str("GLIMMER_DISK_CACHE");
        if (!ddir || !*ddir) ddir = env_str("QE_DISK_CACHE");
        if (ddir && *ddir) {
            disk_dir_ = ddir;
            double dgb = env_double("GLIMMER_DISK_CACHE_GB", -1.0);
            if (dgb < 0.0) dgb = env_double("QE_DISK_CACHE_GB", 120.0);
            disk_budget_ = (size_t)(std::max(0.0, dgb) * (double)(1ULL << 30));
            disk_eager_ = (env_int("GLIMMER_DISK_EAGER", -1) > 0) || (env_int("QE_DISK_EAGER", 0) != 0);
            disk_min_tokens_ = env_int("GLIMMER_DISK_MIN_TOKENS", -1);
            if (disk_min_tokens_ < 0) disk_min_tokens_ = env_int("QE_DISK_MIN_TOKENS", -1);
            if (disk_min_tokens_ < 0) disk_min_tokens_ = env_int("FLASH_DISK_MIN_TOKENS", 0);
            if (disk_min_tokens_ < 0) disk_min_tokens_ = 0;

            if (disk_budget_ > 0 && ensure_dir(disk_dir_)) {
                disk_enabled_ = true;
                scan_disk_dir();
                start_writer();
            }
        }

        fprintf(stderr,
                "[glimmer] Tier 5 archive: ram_budget=%.2f GiB (min_tok=%d, prefix_snap=%s, swa_ckpt=%s/%.2f GiB), "
                "disk=%s (budget=%.1f GiB, min_tok=%d, eager=%s, loaded=%zu files / %.2f GiB)\n",
                ram_budget_ / (double)(1ULL << 30), archive_min_tokens_,
                prefix_snap_enabled_ ? "on" : "off",
                ckpt_enabled_ ? "on" : "off", ckpt_budget_ / (double)(1ULL << 30),
                disk_enabled_ ? disk_dir_.c_str() : "off",
                disk_budget_ / (double)(1ULL << 30), disk_min_tokens_,
                disk_eager_ ? "yes" : "no",
                disk_entries_.size(), disk_bytes_ / (double)(1ULL << 30));
    }

    ~ArchiveManager() {
        stop_writer();
        clear_ram_unlocked();
    }

    size_t swa_layer_side_bytes(int swa_rows) const {
        return (size_t)swa_rows * nkv_l_ * 128 * sizeof(uint16_t);
    }

    size_t swa_shard_bytes(int swa_rows) const {
        return (size_t)n_swa_ * 2 * swa_layer_side_bytes(swa_rows);
    }

    size_t glb_page_bytes() const {
        // K+V packed for 1 global layer, 1 page (64 rows)
        return use_kv4_ ? ((size_t)kArchKvPageSize * nkv_l_ * 160)
                        : ((size_t)kArchKvPageSize * nkv_l_ * 512);
    }

    size_t shard_bytes_for(int n_tokens) const {
        const int swa_rows = std::min(n_tokens, swa_cap_);
        const int n_pages = (n_tokens + kArchKvPageSize - 1) / kArchKvPageSize;
        return swa_shard_bytes(swa_rows) +
               (size_t)n_glb_ * (size_t)n_pages * glb_page_bytes();
    }

    size_t total_bytes_for(int n_tokens) const {
        return (size_t)ngpu_ * shard_bytes_for(n_tokens);
    }

    bool ram_enabled() const { return ram_budget_ > 0; }
    bool disk_enabled() const { return disk_enabled_; }
    bool disk_eager() const { return disk_enabled_ && disk_eager_; }
    bool prefix_snap_enabled() const { return prefix_snap_enabled_ && prefix_budget_ > 0; }
    bool ckpt_enabled() const { return ckpt_enabled_ && ckpt_budget_ > 0; }
    size_t ckpt_budget() const { return ckpt_budget_; }
    int ckpt_keep() const { return ckpt_keep_; }
    int arch_ckpts() const { return arch_ckpts_; }
    int ckpt_every() const { return ckpt_every_; }
    int tail_ckpt() const { return tail_ckpt_; }
    int tail_step() const { return tail_step_; }
    int archive_min_tokens() const { return archive_min_tokens_; }
    int disk_min_tokens() const { return disk_min_tokens_; }
    size_t ram_budget() const { return ram_budget_; }

    int num_ram() const { return (int)ram_entries_.size(); }
    int num_disk() const {
        std::lock_guard<std::mutex> lk(disk_mu_);
        return (int)disk_entries_.size();
    }
    size_t ram_bytes() const { return ram_bytes_ + prefix_bytes_ + swa_ckpt_live_bytes().load(); }
    size_t disk_bytes() const {
        std::lock_guard<std::mutex> lk(disk_mu_);
        return disk_bytes_;
    }

    bool has_ram_exact(uint64_t content_hash, size_t n_tokens) const {
        for (const auto& e : ram_entries_) {
            if (e.content_hash == content_hash && e.ids.size() == n_tokens) return true;
        }
        return false;
    }

    bool has_prefix_snap(const int* ids, int n, uint64_t steer_key = 0) const {
        if (!prefix_snap_enabled() || n <= 0) return false;
        uint64_t h = hash_token_ids(ids, (size_t)n);
        if (steer_key != 0) h = fnv64_update(h, &steer_key, sizeof(steer_key));
        for (const auto& e : prefix_snaps_) {
            if (e.steer_key == steer_key && e.content_hash == h && (int)e.ids.size() == n &&
                std::memcmp(e.ids.data(), ids, (size_t)n * sizeof(int)) == 0) {
                return true;
            }
        }
        return false;
    }

    // Check whether host memory headroom allows storing `need_bytes` (returns false if host is below margin)
    bool has_host_room_for(size_t need_bytes) {
        if (ram_budget_ == 0 || need_bytes > ram_budget_) return false;
        // First see if evicting within ram_budget_ is needed
        const size_t hr = qe_hostmem::headroom(true);
        if (hr >= need_bytes) return true;
        // Can we free enough from existing RAM entries to fit?
        return (hr + ram_bytes_) >= need_bytes;
    }

    // Store or update a RAM archive entry (returns false if refused by budget / host pressure)
    bool put_ram(ArchiveEntry entry, bool allow_evict_ram = true, uint64_t protect_hash = 0) {
        if (entry.is_prefix_snap) {
            return put_prefix_snap(std::move(entry));
        }
        if (ram_budget_ == 0 || entry.total_bytes == 0 || entry.total_bytes > ram_budget_) return false;

        // Replace existing entry with same content_hash OR same conv_id (newer turn supersedes older turn!)
        for (size_t i = 0; i < ram_entries_.size(); ) {
            const auto& ex = ram_entries_[i];
            bool same_exact = (ex.content_hash == entry.content_hash && ex.ids.size() == entry.ids.size());
            bool older_turn = (entry.conv_id != 0 && ex.conv_id == entry.conv_id && ex.ids.size() <= entry.ids.size());
            if ((same_exact || older_turn) && ex.content_hash != protect_hash) {
                erase_ram_at(i, /*spill_disk=*/false);
            } else {
                i++;
            }
        }

        // Enforce both configured ram_budget_ AND live host MemAvailable headroom
        while ((ram_bytes_ + entry.total_bytes > ram_budget_) ||
               (qe_hostmem::headroom(false) < entry.total_bytes)) {
            if (!allow_evict_ram || ram_entries_.empty()) return false;
            if (!evict_one_ram(/*spill_disk=*/true, protect_hash)) return false;
        }
        // Final fresh check against MemAvailable
        if (qe_hostmem::headroom(true) < entry.total_bytes) {
            while (!ram_entries_.empty() && qe_hostmem::headroom(true) < entry.total_bytes) {
                if (!allow_evict_ram || !evict_one_ram(/*spill_disk=*/true, protect_hash)) break;
            }
            if (qe_hostmem::headroom(true) < entry.total_bytes) return false;
        }

        ram_bytes_ += entry.total_bytes;
        qe_hostmem::charged().fetch_add((long long)entry.total_bytes);
        ram_entries_.push_back(std::move(entry));

        if (disk_eager() && (int)ram_entries_.back().ids.size() >= disk_min_tokens_) {
            enqueue_disk_write(ram_entries_.back());
        }
        return true;
    }

    // Store a protected warm system-prompt prefix snapshot (<= 8 entries, <= prefix_budget_)
    bool put_prefix_snap(ArchiveEntry entry) {
        if (!prefix_snap_enabled() || entry.total_bytes == 0 || entry.total_bytes > prefix_budget_) return false;
        if (qe_hostmem::headroom(true) < entry.total_bytes) return false;
        for (size_t i = 0; i < prefix_snaps_.size(); i++) {
            if (prefix_snaps_[i].content_hash == entry.content_hash &&
                prefix_snaps_[i].ids.size() == entry.ids.size()) {
                prefix_snaps_[i].last_use = entry.last_use;
                prefix_snaps_[i].last_tp = entry.last_tp;
                return true;
            }
        }
        while (!prefix_snaps_.empty() &&
               (prefix_snaps_.size() >= 8 || prefix_bytes_ + entry.total_bytes > prefix_budget_)) {
            size_t vic = 0;
            for (size_t i = 1; i < prefix_snaps_.size(); i++) {
                if (prefix_snaps_[i].last_use < prefix_snaps_[vic].last_use) vic = i;
            }
            prefix_bytes_ -= prefix_snaps_[vic].total_bytes;
            qe_hostmem::charged().fetch_sub((long long)prefix_snaps_[vic].total_bytes);
            prefix_snaps_.erase(prefix_snaps_.begin() + vic);
        }
        prefix_bytes_ += entry.total_bytes;
        qe_hostmem::charged().fetch_add((long long)entry.total_bytes);
        prefix_snaps_.push_back(std::move(entry));
        return true;
    }

    // Host memory pressure guard (called ~1/s by server): sheds oldest/lowest-prio RAM entries below margin
    void mem_guard() {
        size_t def = qe_hostmem::deficit(true);
        if (def == 0) return;
        size_t freed = 0;
        while (def > 0 && !ram_entries_.empty()) {
            const size_t b = ram_bytes_;
            if (!evict_one_ram(/*spill_disk=*/true)) break;
            freed += (b - ram_bytes_);
            def = qe_hostmem::deficit(true);
        }
        // If still under pressure, shed prefix snapshots too
        while (def > 0 && !prefix_snaps_.empty()) {
            size_t vic = 0;
            for (size_t i = 1; i < prefix_snaps_.size(); i++) {
                if (prefix_snaps_[i].last_use < prefix_snaps_[vic].last_use) vic = i;
            }
            const size_t b = prefix_snaps_[vic].total_bytes;
            prefix_bytes_ -= b;
            qe_hostmem::charged().fetch_sub((long long)b);
            prefix_snaps_.erase(prefix_snaps_.begin() + vic);
            freed += b;
            def = qe_hostmem::deficit(true);
        }
        if (freed > 0) {
#ifdef __linux__
            malloc_trim(0);
#endif
            fprintf(stderr, "[glimmer] mem_guard: shed %.1f MB from RAM archive (remaining=%.1f MB, avail=%.1f GB)\n",
                    freed / 1e6, ram_bytes() / 1e6, qe_hostmem::available(true) / 1e9);
        }
    }

    // Drop oldest checkpoint from RAM archives to free checkpoint budget (returns true if one dropped)
    bool evict_one_ram_ckpt() {
        int best_e = -1, best_c = -1;
        uint64_t oldest_use = UINT64_MAX;
        for (int pass = 0; pass < 2 && best_e < 0; pass++) {
            for (int i = 0; i < (int)ram_entries_.size(); i++) {
                const auto& e = ram_entries_[i];
                for (int c = 0; c < (int)e.swa_ckpts.size(); c++) {
                    if (pass == 0 && e.swa_ckpts[c].pinned) continue;
                    if (e.last_use < oldest_use) {
                        oldest_use = e.last_use;
                        best_e = i;
                        best_c = c;
                    }
                }
            }
        }
        if (best_e < 0) return false;
        auto& vec = ram_entries_[best_e].swa_ckpts;
        vec.erase(vec.begin() + best_c);
        return true;
    }

    // Find best SWA-safe prefix match across RAM archive (with checkpoints), warm prefix snapshots, and disk index
    ArchiveMatch find_best_match(const int* ids, int n, uint64_t steer_key = 0) const {
        ArchiveMatch best;
        for (size_t i = 0; i < ram_entries_.size(); i++) {
            const auto& e = ram_entries_[i];
            if (e.steer_key != steer_key) continue;
            LcpMatch lm = safe_lcp_ckpts(e.ids, e.swa_ckpts, ids, n, swa_win_);
            if (lm.lcp > best.lcp) {
                best = {ArchiveMatch::RAM, lm.lcp, e.content_hash, i, lm.ckpt_idx};
            }
        }
        for (size_t i = 0; i < prefix_snaps_.size(); i++) {
            const auto& e = prefix_snaps_[i];
            if (e.steer_key != steer_key) continue;
            int lcp = arch_safe_lcp(e.ids, ids, n, swa_win_);
            if (lcp > best.lcp) {
                best = {ArchiveMatch::PREFIX, lcp, e.content_hash, i, -1};
            }
        }
        if (disk_enabled_) {
            std::lock_guard<std::mutex> lk(disk_mu_);
            for (size_t i = 0; i < disk_entries_.size(); i++) {
                const auto& d = disk_entries_[i];
                if (d.steer_key != steer_key) continue;
                int lcp = arch_safe_lcp(d.ids, ids, n, swa_win_);
                if (lcp > best.lcp) {
                    best = {ArchiveMatch::DISK, lcp, d.content_hash, i, -1};
                }
            }
        }
        return best;
    }

    // Access RAM or Prefix entry by content_hash (safe even if vector shifted) and touch LRU
    ArchiveEntry* get_ram_or_prefix(const ArchiveMatch& m, uint64_t tick) {
        if (m.kind == ArchiveMatch::RAM) {
            for (auto& e : ram_entries_) {
                if (e.content_hash == m.content_hash) {
                    e.last_use = tick;
                    e.last_tp = std::chrono::steady_clock::now();
                    return &e;
                }
            }
        }
        if (m.kind == ArchiveMatch::PREFIX) {
            for (auto& e : prefix_snaps_) {
                if (e.content_hash == m.content_hash) {
                    e.last_use = tick;
                    e.last_tp = std::chrono::steady_clock::now();
                    return &e;
                }
            }
        }
        return nullptr;
    }

    // Load a matched disk entry from disk, verify CRC64, and optionally promote to RAM
    bool load_disk_match(const ArchiveMatch& m, uint64_t tick, ArchiveEntry& out_entry) {
        if (!disk_enabled_ || m.kind != ArchiveMatch::DISK) return false;
        std::string path;
        uint64_t expected_hash = m.content_hash;
        {
            std::lock_guard<std::mutex> lk(disk_mu_);
            int found = -1;
            for (size_t i = 0; i < disk_entries_.size(); i++) {
                if (disk_entries_[i].content_hash == expected_hash) {
                    found = (int)i;
                    disk_entries_[i].last_use = tick;
                    disk_entries_[i].last_tp = std::chrono::steady_clock::now();
                    path = disk_entries_[i].path;
                    out_entry.conv_id = disk_entries_[i].conv_id;
                    break;
                }
            }
            if (found < 0) return false;
        }

        FILE* f = fopen(path.c_str(), "rb");
        if (!f) {
            remove_disk_index(expected_hash);
            return false;
        }
        DiskHeader hdr{};
        bool ok = (fread(&hdr, sizeof(hdr), 1, f) == 1) &&
                  (std::memcmp(hdr.magic, "GLKV0002", 8) == 0) &&
                  (hdr.fingerprint == fingerprint_) &&
                  ((int)hdr.ngpu == ngpu_) &&
                  (hdr.n_tokens > 0) &&
                  (hdr.shard_bytes == shard_bytes_for((int)hdr.n_tokens));
        if (ok) {
            out_entry.ids.resize(hdr.n_tokens);
            ok = (fread(out_entry.ids.data(), sizeof(int), hdr.n_tokens, f) == hdr.n_tokens);
        }
        uint64_t calc_hash = 14695981039346656037ULL;
        if (ok) {
            for (int r = 0; r < ngpu_; r++) {
                auto vec = std::make_shared<std::vector<uint8_t>>(hdr.shard_bytes);
                if (fread(vec->data(), 1, hdr.shard_bytes, f) != hdr.shard_bytes) {
                    ok = false;
                    break;
                }
                calc_hash = fnv64_update(calc_hash, vec->data(), hdr.shard_bytes);
                out_entry.shards[r] = std::move(vec);
            }
        }
        fclose(f);

        if (!ok || calc_hash != hdr.payload_hash) {
            fprintf(stderr, "[glimmer] disk archive corrupt/stale (%s), removing\n", path.c_str());
            unlink(path.c_str());
            remove_disk_index(expected_hash);
            return false;
        }

        out_entry.affinity = hdr.affinity;
        out_entry.prio = hdr.prio;
        out_entry.last_use = tick;
        out_entry.last_tp = std::chrono::steady_clock::now();
        out_entry.swa_rows = (int)hdr.swa_rows;
        out_entry.n_pages = (int)hdr.n_pages;
        out_entry.content_hash = hdr.content_hash;
        out_entry.steer_key = hdr.steer_key;
        out_entry.total_bytes = (size_t)ngpu_ * (size_t)hdr.shard_bytes;
        out_entry.on_disk = true;
        out_entry.is_prefix_snap = false;
        return true;
    }

    // Queue all unpersisted RAM entries >= disk_min_tokens to disk
    void persist_all_ram() {
        if (!disk_enabled_) return;
        for (auto& e : ram_entries_) {
            if (!e.on_disk && (int)e.ids.size() >= disk_min_tokens_) {
                enqueue_disk_write(e);
            }
        }
    }

    bool disk_flush(double seconds) {
        if (!disk_enabled_) return true;
        std::unique_lock<std::mutex> lk(wq_mu_);
        if (seconds <= 0.0) return write_queue_.empty() && !writing_now_;
        auto dur = std::chrono::duration<double>(seconds);
        return wq_done_cv_.wait_for(lk, dur, [&] {
            return write_queue_.empty() && !writing_now_;
        });
    }

    // Export archived conversations (RAM + disk-only) for qe_conv_list
    struct ConvSummary {
        uint64_t conv_id;
        int tokens;
        int slot;       // -1 for archive
        long long idle_ms;
        uint64_t last_use;
        int generating;
        uint64_t content_hash;
    };

    void append_conv_summaries(std::vector<ConvSummary>& out,
                               const std::vector<uint64_t>& live_hashes) const {
        const auto now = std::chrono::steady_clock::now();
        std::vector<uint64_t> seen = live_hashes;
        auto has_hash = [&](uint64_t h) {
            return std::find(seen.begin(), seen.end(), h) != seen.end();
        };
        for (const auto& e : ram_entries_) {
            if (has_hash(e.content_hash)) continue;
            seen.push_back(e.content_hash);
            long long idle_ms = std::chrono::duration_cast<std::chrono::milliseconds>(now - e.last_tp).count();
            out.push_back({e.conv_id, (int)e.ids.size(), -1, std::max(0LL, idle_ms), e.last_use, 0, e.content_hash});
        }
        if (disk_enabled_) {
            std::lock_guard<std::mutex> lk(disk_mu_);
            for (const auto& d : disk_entries_) {
                if (has_hash(d.content_hash)) continue;
                seen.push_back(d.content_hash);
                long long idle_ms = std::chrono::duration_cast<std::chrono::milliseconds>(now - d.last_tp).count();
                out.push_back({d.conv_id, (int)d.ids.size(), -1, std::max(0LL, idle_ms), d.last_use, 0, d.content_hash});
            }
        }
    }

    // Forget all RAM entries (called by qe_reset); leaves disk cache intact unless clear_disk=true
    void clear_ram(bool clear_disk = false) {
        clear_ram_unlocked();
        if (clear_disk && disk_enabled_) {
            disk_flush(30.0);
            std::lock_guard<std::mutex> lk(disk_mu_);
            for (const auto& d : disk_entries_) unlink(d.path.c_str());
            disk_entries_.clear();
            disk_bytes_ = 0;
        }
    }

private:
    struct DiskWriteJob {
        uint64_t conv_id;
        uint64_t affinity;
        uint64_t last_use;
        std::chrono::steady_clock::time_point last_tp;
        int prio;
        std::vector<int> ids;
        int swa_rows;
        int n_pages;
        uint64_t content_hash;
        uint64_t steer_key;
        size_t shard_bytes;
        std::shared_ptr<std::vector<uint8_t>> shards[2];
    };

    int ngpu_ = 1;
    int nkv_l_ = 1;
    bool use_kv4_ = false;
    int swa_win_ = 2048;
    int swa_cap_ = 2064;
    int n_swa_ = 39;
    int n_glb_ = 13;
    uint64_t fingerprint_ = 0;

    size_t ram_budget_ = 0;
    size_t ram_bytes_ = 0;
    int archive_min_tokens_ = 0;
    std::vector<ArchiveEntry> ram_entries_;

    bool prefix_snap_enabled_ = true;
    size_t prefix_budget_ = 0;
    size_t prefix_bytes_ = 0;
    std::vector<ArchiveEntry> prefix_snaps_;

    bool ckpt_enabled_ = true;
    size_t ckpt_budget_ = 0;
    int ckpt_keep_ = 10;
    int arch_ckpts_ = 4;
    int ckpt_every_ = 8192;
    int tail_ckpt_ = 16384;
    int tail_step_ = 1024;

    bool disk_enabled_ = false;
    bool disk_eager_ = false;
    std::string disk_dir_;
    size_t disk_budget_ = 0;
    int disk_min_tokens_ = 0;
    mutable std::mutex disk_mu_;
    std::vector<DiskEntry> disk_entries_;
    size_t disk_bytes_ = 0;

    std::mutex wq_mu_;
    std::condition_variable wq_cv_;
    std::condition_variable wq_done_cv_;
    std::deque<DiskWriteJob> write_queue_;
    bool writing_now_ = false;
    bool writer_stop_ = false;
    std::thread writer_thread_;

    void clear_ram_unlocked() {
        const size_t tot = ram_bytes_ + prefix_bytes_;
        ram_entries_.clear();
        prefix_snaps_.clear();
        ram_bytes_ = 0;
        prefix_bytes_ = 0;
        if (tot > 0) {
            qe_hostmem::charged().fetch_sub((long long)tot);
#ifdef __linux__
            malloc_trim(0);
#endif
        }
    }

    void erase_ram_at(size_t idx, bool spill_disk) {
        if (idx >= ram_entries_.size()) return;
        ArchiveEntry& e = ram_entries_[idx];
        if (spill_disk && disk_enabled_ && !e.on_disk && (int)e.ids.size() >= disk_min_tokens_) {
            enqueue_disk_write(e);
        }
        const size_t b = e.total_bytes;
        ram_bytes_ -= b;
        qe_hostmem::charged().fetch_sub((long long)b);
        ram_entries_.erase(ram_entries_.begin() + idx);
    }

    bool evict_one_ram(bool spill_disk, uint64_t protect_hash = 0) {
        if (ram_entries_.empty()) return false;
        int vic = -1;
        for (size_t i = 0; i < ram_entries_.size(); i++) {
            if (protect_hash != 0 && ram_entries_[i].content_hash == protect_hash) continue;
            if (vic < 0) {
                vic = (int)i;
            } else {
                const auto& a = ram_entries_[i];
                const auto& b = ram_entries_[vic];
                if (a.prio < b.prio || (a.prio == b.prio && a.last_use < b.last_use)) {
                    vic = (int)i;
                }
            }
        }
        if (vic < 0) return false;
        erase_ram_at((size_t)vic, spill_disk);
        return true;
    }

    static bool ensure_dir(const std::string& dir) {
        struct stat st{};
        if (stat(dir.c_str(), &st) == 0 && S_ISDIR(st.st_mode)) return true;
        if (mkdir(dir.c_str(), 0755) == 0) return true;
        return (stat(dir.c_str(), &st) == 0 && S_ISDIR(st.st_mode));
    }

    std::string file_path_for(uint64_t content_hash) const {
        char name[64];
        snprintf(name, sizeof(name), "glimmer_%016llx.kv", (unsigned long long)content_hash);
        return disk_dir_ + "/" + name;
    }

    void remove_disk_index(uint64_t content_hash) {
        std::lock_guard<std::mutex> lk(disk_mu_);
        for (size_t i = 0; i < disk_entries_.size(); i++) {
            if (disk_entries_[i].content_hash == content_hash) {
                disk_bytes_ -= disk_entries_[i].file_bytes;
                disk_entries_.erase(disk_entries_.begin() + i);
                return;
            }
        }
    }

    void scan_disk_dir() {
        DIR* d = opendir(disk_dir_.c_str());
        if (!d) return;
        std::lock_guard<std::mutex> lk(disk_mu_);
        disk_entries_.clear();
        disk_bytes_ = 0;
        uint64_t next_id = (1ULL << 62);
        while (dirent* ent = readdir(d)) {
            const char* nm = ent->d_name;
            size_t len = strlen(nm);
            if (len < 12 || std::strncmp(nm, "glimmer_", 8) != 0) continue;
            std::string full = disk_dir_ + "/" + nm;
            if (len > 4 && std::strcmp(nm + len - 4, ".tmp") == 0) {
                unlink(full.c_str());  // clean up interrupted writes
                continue;
            }
            if (std::strcmp(nm + len - 3, ".kv") != 0) continue;

            struct stat st{};
            if (stat(full.c_str(), &st) != 0 || !S_ISREG(st.st_mode)) continue;
            FILE* f = fopen(full.c_str(), "rb");
            if (!f) continue;
            DiskHeader hdr{};
            bool ok = (fread(&hdr, sizeof(hdr), 1, f) == 1) &&
                      (std::memcmp(hdr.magic, "GLKV0002", 8) == 0) &&
                      (hdr.fingerprint == fingerprint_) &&
                      ((int)hdr.ngpu == ngpu_) &&
                      (hdr.n_tokens > 0) &&
                      (hdr.shard_bytes == shard_bytes_for((int)hdr.n_tokens));
            size_t expect_sz = sizeof(DiskHeader) + (size_t)hdr.n_tokens * sizeof(int) +
                               (size_t)ngpu_ * (size_t)hdr.shard_bytes;
            if (ok && (size_t)st.st_size == expect_sz) {
                DiskEntry de;
                de.conv_id = next_id++;
                de.affinity = hdr.affinity;
                de.last_use = (uint64_t)st.st_mtime;
                de.last_tp = std::chrono::steady_clock::now();
                de.prio = hdr.prio;
                de.ids.resize(hdr.n_tokens);
                if (fread(de.ids.data(), sizeof(int), hdr.n_tokens, f) == hdr.n_tokens) {
                    de.swa_rows = (int)hdr.swa_rows;
                    de.n_pages = (int)hdr.n_pages;
                    de.content_hash = hdr.content_hash;
                    de.steer_key = hdr.steer_key;
                    de.shard_bytes = (size_t)hdr.shard_bytes;
                    de.file_bytes = (size_t)st.st_size;
                    de.path = full;
                    disk_bytes_ += de.file_bytes;
                    disk_entries_.push_back(std::move(de));
                }
            }
            fclose(f);
        }
        closedir(d);
        enforce_disk_budget_locked();
    }

    void enforce_disk_budget_locked() {
        while (disk_bytes_ > disk_budget_ && !disk_entries_.empty()) {
            size_t vic = 0;
            for (size_t i = 1; i < disk_entries_.size(); i++) {
                const auto& a = disk_entries_[i];
                const auto& b = disk_entries_[vic];
                if (a.prio < b.prio || (a.prio == b.prio && a.last_use < b.last_use)) vic = i;
            }
            unlink(disk_entries_[vic].path.c_str());
            disk_bytes_ -= disk_entries_[vic].file_bytes;
            disk_entries_.erase(disk_entries_.begin() + vic);
        }
    }

    void enqueue_disk_write(ArchiveEntry& e) {
        if (!disk_enabled_ || e.on_disk || e.ids.empty()) return;
        e.on_disk = true;
        DiskWriteJob job;
        job.conv_id = e.conv_id;
        job.affinity = e.affinity;
        job.last_use = e.last_use;
        job.last_tp = e.last_tp;
        job.prio = e.prio;
        job.ids = e.ids;
        job.swa_rows = e.swa_rows;
        job.n_pages = e.n_pages;
        job.content_hash = e.content_hash;
        job.steer_key = e.steer_key;
        job.shard_bytes = e.total_bytes / (size_t)ngpu_;
        for (int r = 0; r < ngpu_; r++) job.shards[r] = e.shards[r];

        {
            std::lock_guard<std::mutex> lk(wq_mu_);
            write_queue_.push_back(std::move(job));
        }
        wq_cv_.notify_one();
    }

    void start_writer() {
        writer_stop_ = false;
        writer_thread_ = std::thread([this] { writer_loop(); });
    }

    void stop_writer() {
        if (!writer_thread_.joinable()) return;
        {
            std::lock_guard<std::mutex> lk(wq_mu_);
            writer_stop_ = true;
        }
        wq_cv_.notify_all();
        writer_thread_.join();
    }

    void writer_loop() {
        while (true) {
            DiskWriteJob job;
            {
                std::unique_lock<std::mutex> lk(wq_mu_);
                wq_cv_.wait(lk, [&] { return writer_stop_ || !write_queue_.empty(); });
                if (write_queue_.empty()) {
                    if (writer_stop_) return;
                    continue;
                }
                job = std::move(write_queue_.front());
                write_queue_.pop_front();
                writing_now_ = true;
            }

            write_one_disk_job(job);

            {
                std::lock_guard<std::mutex> lk(wq_mu_);
                writing_now_ = false;
                if (write_queue_.empty()) wq_done_cv_.notify_all();
            }
        }
    }

    void write_one_disk_job(const DiskWriteJob& job) {
        // Compute CRC64 over shards
        uint64_t ph = 14695981039346656037ULL;
        for (int r = 0; r < ngpu_; r++) {
            if (!job.shards[r] || job.shards[r]->size() != job.shard_bytes) return;
            ph = fnv64_update(ph, job.shards[r]->data(), job.shard_bytes);
        }

        DiskHeader hdr{};
        std::memcpy(hdr.magic, "GLKV0002", 8);
        hdr.fingerprint = fingerprint_;
        hdr.ngpu = (uint32_t)ngpu_;
        hdr.use_kv4 = use_kv4_ ? 1u : 0u;
        hdr.n_swa = (uint32_t)n_swa_;
        hdr.n_glb = (uint32_t)n_glb_;
        hdr.n_tokens = (uint32_t)job.ids.size();
        hdr.swa_rows = (uint32_t)job.swa_rows;
        hdr.n_pages = (uint32_t)job.n_pages;
        hdr.prio = job.prio;
        hdr.affinity = job.affinity;
        hdr.content_hash = job.content_hash;
        hdr.shard_bytes = (uint64_t)job.shard_bytes;
        hdr.payload_hash = ph;
        hdr.steer_key = job.steer_key;

        const std::string final_path = file_path_for(job.content_hash);
        const std::string tmp_path = final_path + ".tmp";
        FILE* f = fopen(tmp_path.c_str(), "wb");
        if (!f) return;
        bool ok = (fwrite(&hdr, sizeof(hdr), 1, f) == 1) &&
                  (fwrite(job.ids.data(), sizeof(int), job.ids.size(), f) == job.ids.size());
        for (int r = 0; r < ngpu_ && ok; r++) {
            ok = (fwrite(job.shards[r]->data(), 1, job.shard_bytes, f) == job.shard_bytes);
        }
        ok = ok && (fflush(f) == 0);
        fclose(f);
        if (!ok || rename(tmp_path.c_str(), final_path.c_str()) != 0) {
            unlink(tmp_path.c_str());
            return;
        }

        const size_t fbytes = sizeof(DiskHeader) + job.ids.size() * sizeof(int) +
                              (size_t)ngpu_ * job.shard_bytes;

        std::lock_guard<std::mutex> lk(disk_mu_);
        // Supersede older disk file with same content_hash or same conv_id (shorter turn)
        for (size_t i = 0; i < disk_entries_.size(); ) {
            const auto& ex = disk_entries_[i];
            bool same = (ex.content_hash == job.content_hash);
            bool older = (job.conv_id != 0 && ex.conv_id == job.conv_id && ex.ids.size() <= job.ids.size());
            if (same || older) {
                if (!same) unlink(ex.path.c_str());
                disk_bytes_ -= ex.file_bytes;
                disk_entries_.erase(disk_entries_.begin() + i);
            } else {
                i++;
            }
        }
        DiskEntry de;
        de.conv_id = job.conv_id;
        de.affinity = job.affinity;
        de.last_use = job.last_use;
        de.last_tp = job.last_tp;
        de.prio = job.prio;
        de.ids = job.ids;
        de.swa_rows = job.swa_rows;
        de.n_pages = job.n_pages;
        de.content_hash = job.content_hash;
        de.steer_key = job.steer_key;
        de.shard_bytes = job.shard_bytes;
        de.file_bytes = fbytes;
        de.path = final_path;
        disk_bytes_ += fbytes;
        disk_entries_.push_back(std::move(de));
        enforce_disk_budget_locked();
    }
};

}  // namespace glimmer
