#pragma once
// Hy4-flash persistent disk KV cache (--disk-cache / --disk-cache-gb / --persist-idle):
// Modeled directly on QEngine Flash-Next's kv_disk.h + flash_capi.cpp disk tier.
//
// One self-contained `.hy4k` file per conversation (wrapping hy4::seq_save's TP-independent blob):
//   - Survives server restarts AND topology changes (e.g. TP=3 -> TP=4) because Hy4's seq_save blob
//     stores full unsharded DSA KV, compressed indexer state, SWA rings, and optional DFly2 state.
//   - Atomic writes: <path>.part -> fsync -> rename; stale .part files removed at startup.
//   - Exclusive flock on `.hy4k.lock` so two servers never race on the same directory.
//   - 4-lane 64-bit checksum on header AND data; damaged files are refused & removed, never restored.
//   - Files of another model/build fingerprint are untouched unless LRU eviction needs space.
//   - Coexists cleanly in the same cache directory as Flash-Next `.qfk` files (uses `.hy4k` suffix).
//   - Header-only with zero GPU types so unit tests run directly on CPU.

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <csignal>
#include <deque>
#include <list>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace hy4_disk {

constexpr char kMagic[8] = {'H', 'Y', '4', 'K', '0', '0', '0', '1'};
constexpr uint32_t kMaxHeader = 1u << 27;  // 128 MiB header cap (covers 16M+ tokens)
constexpr size_t kChunk = (size_t)64 << 20;

// Fast 4-lane 64-bit hash (same construction as src/flash/kv_disk.h: several GB/s per core).
inline uint64_t hash_bytes(const void* data, size_t n) {
    constexpr uint64_t P1 = 0x9E3779B185EBCA87ull, P2 = 0xC2B2AE3D27D4EB4Full;
    auto rot = [](uint64_t x, int r) { return (x << r) | (x >> (64 - r)); };
    uint64_t h[4] = {P1 + P2, P2, 0, 0 - P1};
    const char* p = (const char*)data;
    size_t i = 0;
    for (; i + 32 <= n; i += 32) {
        for (int k = 0; k < 4; k++) {
            uint64_t w;
            memcpy(&w, p + i + 8 * k, 8);
            h[k] = rot(h[k] + w * P2, 31) * P1;
        }
    }
    uint64_t t = (uint64_t)n;
    for (int k = 0; k < 4; k++) t = rot(t ^ h[k], 27) * P1 + P2;
    for (; i < n; i++) t = rot(t ^ (uint64_t)(uint8_t)p[i] * P1, 11) * P2;
    t ^= t >> 29;
    t *= P2;
    return t ^ (t >> 32);
}

inline double wall_s() {
    return std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count();
}
inline double mono_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

inline bool read_all(int fd, void* dst, size_t n, uint64_t off) {
    char* d = (char*)dst;
    while (n) {
        const ssize_t r = pread(fd, d, std::min(n, kChunk), (off_t)off);
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) return false;
        d += r;
        off += (uint64_t)r;
        n -= (size_t)r;
    }
    return true;
}

inline bool write_all(int fd, const void* src, size_t n, const std::atomic<bool>* cancel = nullptr) {
    const char* s = (const char*)src;
    while (n) {
        if (cancel && cancel->load(std::memory_order_relaxed)) return false;
        const ssize_t w = write(fd, s, std::min(n, kChunk));
        if (w < 0 && errno == EINTR) continue;
        if (w <= 0) {
            if (w == 0) errno = ENOSPC;
            return false;
        }
        s += w;
        n -= (size_t)w;
    }
    return true;
}

template <class T>
inline void put_val(std::vector<char>& v, const T& x) {
    const char* p = (const char*)&x;
    v.insert(v.end(), p, p + sizeof(T));
}

struct Meta {
    std::string fp;
    std::vector<int> toks;
    std::vector<int> snap;
    int next = -1;
    int snap_ok = 0;
    int pfx = 0;
    int cp_step = 0;
    uint64_t blob_size = 0;
    uint64_t blob_hash = 0;
    uint64_t data_off = 0;
};

inline uint64_t entry_sig(const std::vector<int>& toks, int next, int snap_ok, size_t snap_len, int pfx,
                          uint64_t blob_size, int cp_step = 0) {
    uint64_t h = hash_bytes(toks.data(), toks.size() * 4);
    uint64_t extra[6] = {(uint64_t)(int64_t)next, (uint64_t)snap_ok, (uint64_t)snap_len,
                         (uint64_t)pfx, blob_size, (uint64_t)cp_step};
    return (h ^ hash_bytes(extra, sizeof extra)) | 1ull;
}

inline std::vector<char> encode_header(Meta& m) {
    std::vector<char> body;
    body.reserve(64 + m.fp.size() + (m.toks.size() + m.snap.size()) * 4);
    put_val(body, (uint32_t)m.fp.size());
    body.insert(body.end(), m.fp.begin(), m.fp.end());
    put_val(body, (int32_t)m.toks.size());
    put_val(body, (int32_t)m.next);
    put_val(body, (int32_t)m.snap.size());
    put_val(body, (uint8_t)(m.snap_ok ? 1 : 0));
    put_val(body, (uint8_t)(m.pfx ? 1 : 0));
    const uint16_t cp_step_k = (m.cp_step > 0 && (m.cp_step % 1024) == 0 && (m.cp_step / 1024) <= 65535)
                                   ? (uint16_t)(m.cp_step / 1024)
                                   : (uint16_t)0;
    put_val(body, cp_step_k);
    put_val(body, (uint64_t)m.blob_size);
    put_val(body, (uint64_t)m.blob_hash);
    if (!m.toks.empty()) {
        const char* t = (const char*)m.toks.data();
        body.insert(body.end(), t, t + m.toks.size() * 4);
    }
    if (!m.snap.empty()) {
        const char* s = (const char*)m.snap.data();
        body.insert(body.end(), s, s + m.snap.size() * 4);
    }
    std::vector<char> out(kMagic, kMagic + 8);
    put_val(out, (uint32_t)body.size());
    out.insert(out.end(), body.begin(), body.end());
    put_val(out, hash_bytes(body.data(), body.size()));
    m.data_off = out.size();
    return out;
}

enum ReadStatus { RD_OK, RD_NOT_OURS, RD_OTHER, RD_BAD };

inline ReadStatus read_header(const std::string& path, const std::string& fp, Meta& m, const char** why = nullptr) {
    auto bad = [&](const char* w) {
        if (why) *why = w;
        return RD_BAD;
    };
    const int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) return bad("cannot open");
    struct Close {
        int fd;
        ~Close() { close(fd); }
    } cl{fd};
    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) return bad("not a regular file");
    if ((uint64_t)st.st_size < 8) return RD_NOT_OURS;
    char mg[8];
    if (!read_all(fd, mg, 8, 0)) return bad("cannot read magic");
    if (memcmp(mg, kMagic, 8) != 0) return RD_NOT_OURS;
    uint32_t len = 0;
    if ((uint64_t)st.st_size < 12 || !read_all(fd, &len, 4, 8)) return bad("truncated header");
    if (len > kMaxHeader || (uint64_t)st.st_size < 12ull + len + 8) return bad("truncated header");
    std::vector<char> body(len);
    uint64_t h = 0;
    if (!read_all(fd, body.data(), len, 12) || !read_all(fd, &h, 8, 12ull + len)) return bad("cannot read header");
    if (h != hash_bytes(body.data(), len)) return bad("header checksum mismatch");

    size_t off = 0;
    auto get = [&](void* d, size_t n) {
        if (off + n > len) return false;
        memcpy(d, body.data() + off, n);
        off += n;
        return true;
    };
    uint32_t fl = 0;
    if (!get(&fl, 4) || fl > len - off) return bad("header fp");
    m.fp.assign(body.data() + off, fl);
    off += fl;
    if (m.fp != fp) return RD_OTHER;

    int32_t nt = 0, nxt = -1, ns = 0;
    uint8_t sok = 0, pfx = 0;
    uint16_t pad = 0;
    if (!get(&nt, 4) || !get(&nxt, 4) || !get(&ns, 4) || !get(&sok, 1) || !get(&pfx, 1) || !get(&pad, 2) ||
        !get(&m.blob_size, 8) || !get(&m.blob_hash, 8))
        return bad("header fields");
    if (nt <= 0 || ns < 0 || ns > nt || m.blob_size == 0) return bad("header bounds");
    const uint64_t tok_bytes = (uint64_t)nt * 4 + (uint64_t)ns * 4;
    if (off + tok_bytes != len) return bad("header token length");
    m.toks.resize((size_t)nt);
    if (!get(m.toks.data(), (size_t)nt * 4)) return bad("header toks");
    m.snap.resize((size_t)ns);
    if (ns > 0 && !get(m.snap.data(), (size_t)ns * 4)) return bad("header snap");
    m.next = nxt;
    m.snap_ok = sok ? 1 : 0;
    m.pfx = pfx ? 1 : 0;
    m.cp_step = (int)pad * 1024;
    m.data_off = 12ull + len + 8;
    if ((uint64_t)st.st_size != m.data_off + m.blob_size) return bad("truncated data");
    return RD_OK;
}

inline bool read_blob_verified(const std::string& path, const Meta& m, std::vector<uint8_t>& out, const char** why = nullptr) {
    auto bad = [&](const char* w) {
        if (why) *why = w;
        return false;
    };
    const int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) return bad("cannot open");
    struct Close {
        int fd;
        ~Close() { close(fd); }
    } cl{fd};
    try {
        out.resize((size_t)m.blob_size);
    } catch (const std::bad_alloc&) {
        return bad("out of host memory");
    }
    if (!read_all(fd, out.data(), (size_t)m.blob_size, m.data_off)) return bad("read failed");
    if (hash_bytes(out.data(), out.size()) != m.blob_hash) return bad("data checksum mismatch");
    return true;
}

// Compute a TP-topology-independent fingerprint for a Hy4 checkpoint directory.
inline std::string checkpoint_fingerprint(const std::string& ckpt_dir, int vocab, int kvw, int nl) {
    const std::string idx_path = ckpt_dir + "/model.safetensors.index.json";
    uint64_t idx_hash = 0;
    uint64_t idx_size = 0;
    const int fd = open(idx_path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd >= 0) {
        struct stat st;
        if (fstat(fd, &st) == 0 && st.st_size > 0 && st.st_size < (64ll << 20)) {
            std::vector<char> buf((size_t)st.st_size);
            if (read_all(fd, buf.data(), buf.size(), 0)) {
                idx_size = (uint64_t)st.st_size;
                idx_hash = hash_bytes(buf.data(), buf.size());
            }
        }
        close(fd);
    }
    if (idx_hash == 0) idx_hash = hash_bytes(ckpt_dir.data(), ckpt_dir.size());
    char buf[160];
    snprintf(buf, sizeof buf, "hy4seq1:v%d:kvw%d:nl%d:idx%llu:%016llx",
             vocab, kvw, nl, (unsigned long long)idx_size, (unsigned long long)idx_hash);
    return std::string(buf);
}

class DiskCache {
public:
    struct Entry {
        std::string path;
        Meta m;
        uint64_t sig = 0;
        uint64_t bytes = 0;
        double last_s = 0;
        double fail_ms = -1e18;
        bool own = false;
    };

    int min_tokens = 2048;

    ~DiskCache() { stop(false); }

    bool open_dir(const std::string& dir, const std::string& fp, double budget_gb, double reserve_gb,
                  int min_toks, int max_ctx) {
        dir_ = dir;
        fp_ = fp;
        budget_ = (uint64_t)(std::max(0.0, budget_gb) * (double)(1ull << 30));
        reserve_ = (uint64_t)(std::max(0.0, reserve_gb) * (double)(1ull << 30));
        min_tokens = std::max(0, min_toks);
        max_ctx_ = max_ctx;

        if (dir_.empty() || budget_ == 0) return false;
        for (size_t i = 1; i <= dir_.size(); i++) {
            if (i == dir_.size() || dir_[i] == '/') mkdir(dir_.substr(0, i).c_str(), 0755);
        }
        lock_fd_ = open((dir_ + "/.hy4k.lock").c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0644);
        if (lock_fd_ < 0) {
            fprintf(stderr, "[hy4] WARNING: disk cache off: %s is not writable (%s)\n", dir_.c_str(), strerror(errno));
            return false;
        }
        if (flock(lock_fd_, LOCK_EX | LOCK_NB) != 0) {
            fprintf(stderr, "[hy4] WARNING: disk cache off: %s is in use by another server\n", dir_.c_str());
            close(lock_fd_);
            lock_fd_ = -1;
            return false;
        }

        int other = 0, bad = 0, unfit = 0;
        if (DIR* d = opendir(dir_.c_str())) {
            while (dirent* de = readdir(d)) {
                const std::string nm = de->d_name;
                const std::string path = dir_ + "/" + nm;
                auto ends = [&](const char* suf) {
                    const size_t k = strlen(suf);
                    return nm.size() > k && nm.compare(nm.size() - k, k, suf) == 0;
                };
                if (ends(".hy4k.part")) {
                    unlink(path.c_str());
                    continue;
                }
                if (!ends(".hy4k")) continue;
                Entry en;
                en.path = path;
                const char* why = "";
                const ReadStatus st_rd = read_header(path, fp_, en.m, &why);
                if (st_rd == RD_NOT_OURS) continue;
                if (st_rd == RD_BAD) {
                    fprintf(stderr, "[hy4] disk cache: removed damaged file %s (%s)\n", path.c_str(), why);
                    unlink(path.c_str());
                    bad++;
                    continue;
                }
                struct stat st;
                if (stat(path.c_str(), &st) != 0) continue;
                en.bytes = (uint64_t)st.st_size;
                en.last_s = (double)st.st_mtime;
                en.own = (st_rd == RD_OK && (int)en.m.toks.size() <= max_ctx_);
                if (en.own) {
                    en.sig = entry_sig(en.m.toks, en.m.next, en.m.snap_ok, en.m.snap.size(), en.m.pfx, en.m.blob_size,
                                       en.m.cp_step);
                } else {
                    if (st_rd == RD_OTHER) other++;
                    else unfit++;
                    en.m = Meta{};
                }
                used_ += en.bytes;
                idx_.push_back(std::move(en));
            }
            closedir(d);
        }
        make_room(0);
        recount();
        std::signal(SIGXFSZ, SIG_IGN);
        writer_th_ = std::thread([this] { writer_loop(); });
        active_ = true;
        fprintf(stderr,
                "[hy4] disk cache %s: %d conversations, %.2f GB (budget %.0f GB, min %d tokens); "
                "other %d, oversized %d, damaged removed %d\n",
                dir_.c_str(), n_own_.load(), b_own_.load() / 1e9, budget_ / (double)(1ull << 30), min_tokens,
                other, unfit, bad);
        return true;
    }

    bool active() const { return active_; }
    int num_archives() const { return n_own_.load(std::memory_order_relaxed); }
    double bytes() const { return (double)b_own_.load(std::memory_order_relaxed); }

    bool has_sig(uint64_t sig) const {
        for (const auto& x : idx_)
            if (x.own && x.sig == sig) return true;
        for (const auto& s : pending_sigs_)
            if (s == sig) return true;
        return false;
    }

    // Queue a conversation blob (zero-copy via shared_ptr) to the background writer thread.
    bool enqueue(const std::vector<int>& toks, int next, const std::vector<int>& snap, int snap_ok, int pfx,
                 std::shared_ptr<const std::vector<uint8_t>> blob, bool force, int cp_step = 0) {
        if (!active_ || !blob || blob->empty()) return false;
        reap();
        const int n = (int)toks.size();
        if (n < min_tokens || n > max_ctx_) return false;
        const double now = mono_ms();
        if (now < retry_at_ms_) return false;
        const uint64_t sig = entry_sig(toks, next, snap_ok, snap_ok ? snap.size() : 0, pfx, blob->size(), cp_step);
        if (has_sig(sig)) return false;

        {
            std::lock_guard<std::mutex> lk(mu_);
            if (!force && q_.size() >= 8) return false;
        }

        const size_t ns = snap_ok ? snap.size() : 0;
        const uint64_t need = (uint64_t)blob->size() + (uint64_t)(n + ns) * 4 + fp_.size() + 64;
        if (!make_room(need)) {
            if (now - room_log_ms_ > 60000.0) {
                room_log_ms_ = now;
                fprintf(stderr,
                        "[hy4] disk cache: no room for %d tokens (%.2f GB; budget %.0f GB, used %.2f GB): staying in RAM\n",
                        n, need / 1e9, budget_ / (double)(1ull << 30), used_ / 1e9);
            }
            return false;
        }

        Job j;
        j.sig = sig;
        j.reserved = need;
        j.m.fp = fp_;
        j.m.toks = toks;
        if (snap_ok) j.m.snap = snap;
        j.m.next = next;
        j.m.snap_ok = snap_ok ? 1 : 0;
        j.m.pfx = pfx ? 1 : 0;
        j.m.cp_step = cp_step;
        j.m.blob_size = blob->size();
        j.blob = std::move(blob);

        const uint64_t nh = hash_bytes(toks.data(), toks.size() * 4) ^ hash_bytes(fp_.data(), fp_.size()) ^
                            (uint64_t)(pfx ? 0x504658ull : 0ull);
        char name[80];
        snprintf(name, sizeof name, "/%016llx_%d.hy4k", (unsigned long long)nh, n);
        j.path = dir_ + name;

        used_ += need;
        inflight_ += need;
        pending_sigs_.push_back(sig);
        {
            std::lock_guard<std::mutex> lk(mu_);
            q_.push_back(std::move(j));
        }
        cv_.notify_one();
        return true;
    }

    // Reap completed background writes, update LRU index, and delete superseded prefix files.
    void reap() {
        if (!active_) return;
        std::deque<Done> fin;
        {
            std::lock_guard<std::mutex> lk(mu_);
            fin.swap(done_);
        }
        if (fin.empty()) return;
        for (auto& d : fin) {
            used_ -= std::min(used_, d.reserved);
            inflight_ -= std::min(inflight_, d.reserved);
            auto ps = std::find(pending_sigs_.begin(), pending_sigs_.end(), d.sig);
            if (ps != pending_sigs_.end()) pending_sigs_.erase(ps);

            if (d.ok) {
                drop_index_only(d.path);
                // Remove superseded shorter prefix conversations (not shared prefixes)
                if (!d.m.pfx) {
                    for (auto it = idx_.begin(); it != idx_.end();) {
                        if (it->own && !it->m.pfx && it->path != d.path &&
                            it->m.toks.size() <= d.m.toks.size() &&
                            std::equal(it->m.toks.begin(), it->m.toks.end(), d.m.toks.begin()) &&
                            (it->m.next < 0 || it->m.toks.size() == d.m.toks.size() ||
                             d.m.toks[it->m.toks.size()] == it->m.next)) {
                            const std::string old_p = it->path;
                            used_ -= std::min(used_, it->bytes);
                            it = idx_.erase(it);
                            unlink(old_p.c_str());
                        } else {
                            ++it;
                        }
                    }
                }
                Entry en;
                en.path = d.path;
                en.bytes = d.m.data_off + d.m.blob_size;
                en.last_s = wall_s();
                en.own = true;
                en.sig = d.sig;
                en.m = std::move(d.m);
                used_ += en.bytes;
                idx_.push_back(std::move(en));
                backoff_ms_ = 60000.0;
            } else if (!d.cancelled) {
                retry_at_ms_ = mono_ms() + backoff_ms_;
                backoff_ms_ = std::min(backoff_ms_ * 2.0, 600000.0);
                fprintf(stderr, "[hy4] disk cache: write %s failed (%s); pausing writes for %.0f s\n",
                        d.path.c_str(), strerror(d.err), (retry_at_ms_ - mono_ms()) / 1000.0);
            }
        }
        recount();
    }

    // Wait up to `seconds` for all queued writes to finish, then reap them.
    bool flush(double seconds) {
        if (!active_) return true;
        std::unique_lock<std::mutex> lk(mu_);
        const auto deadline = std::chrono::steady_clock::now() +
                              std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                                  std::chrono::duration<double>(std::max(0.0, seconds)));
        const bool drained = cv_done_.wait_until(lk, deadline, [&] { return q_.empty() && !busy_; });
        lk.unlock();
        reap();
        return drained;
    }

    // Find best matching on-disk conversation via caller's reusable() predicate.
    template <class ReusableFn>
    std::pair<Entry*, int> best_match(const int* ids, int n, ReusableFn&& reuse_fn) {
        if (!active_) return {nullptr, 0};
        reap();
        const double now = mono_ms();
        Entry* best = nullptr;
        int kb = 0;
        for (auto& en : idx_) {
            if (!en.own || now - en.fail_ms < 60000.0) continue;
            int mode = 0;
            const int k = reuse_fn(en.m.toks, en.m.next, en.m.snap, en.m.snap_ok != 0, en.m.cp_step, ids, n, &mode);
            if (k > kb) {
                kb = k;
                best = &en;
            }
        }
        return {best, kb};
    }

    // Read and checksum-verify a matched disk entry; updates LRU mtime on success or drops damaged file.
    bool load_entry(Entry* en, std::vector<uint8_t>& out_blob) {
        if (!active_ || !en) return false;
        const double t0 = mono_ms();
        const char* why = "";
        if (!read_blob_verified(en->path, en->m, out_blob, &why)) {
            fprintf(stderr, "[hy4] disk cache: read %s failed (%s); removing damaged entry\n", en->path.c_str(), why);
            en->fail_ms = mono_ms();
            const std::string p = en->path;
            drop_entry_and_unlink(p);
            recount();
            return false;
        }
        en->last_s = wall_s();
        (void)utimensat(AT_FDCWD, en->path.c_str(), nullptr, 0);
        fprintf(stderr, "[hy4] disk cache: restored %zu tokens (%.2f GB in %.2f s)\n",
                en->m.toks.size(), out_blob.size() / 1e9, (mono_ms() - t0) / 1000.0);
        return true;
    }

    void stop(bool cancel_inflight = true) {
        if (!active_) {
            if (lock_fd_ >= 0) {
                close(lock_fd_);
                lock_fd_ = -1;
            }
            return;
        }
        if (cancel_inflight) cancel_.store(true, std::memory_order_relaxed);
        {
            std::lock_guard<std::mutex> lk(mu_);
            stopping_ = true;
            if (cancel_inflight) q_.clear();
        }
        cv_.notify_all();
        if (writer_th_.joinable()) writer_th_.join();
        reap();
        active_ = false;
        if (lock_fd_ >= 0) {
            close(lock_fd_);
            lock_fd_ = -1;
        }
    }

private:
    struct Job {
        uint64_t sig = 0;
        uint64_t reserved = 0;
        std::string path;
        Meta m;
        std::shared_ptr<const std::vector<uint8_t>> blob;
    };
    struct Done {
        uint64_t sig = 0;
        uint64_t reserved = 0;
        std::string path;
        Meta m;
        bool ok = false;
        bool cancelled = false;
        int err = 0;
    };

    void recount() {
        int n = 0;
        long long b = 0;
        for (const auto& x : idx_) {
            if (x.own) {
                n++;
                b += (long long)x.bytes;
            }
        }
        n_own_.store(n, std::memory_order_relaxed);
        b_own_.store(b, std::memory_order_relaxed);
    }

    void drop_index_only(const std::string& path) {
        for (auto it = idx_.begin(); it != idx_.end(); ++it) {
            if (it->path == path) {
                used_ -= std::min(used_, it->bytes);
                idx_.erase(it);
                return;
            }
        }
    }

    void drop_entry_and_unlink(const std::string& path) {
        drop_index_only(path);
        unlink(path.c_str());
    }

    bool make_room(uint64_t need) {
        if (need > budget_) return false;
        auto disk_short = [&](uint64_t extra) {
            struct statvfs v;
            if (statvfs(dir_.c_str(), &v) != 0) return false;
            return (uint64_t)v.f_bavail * (uint64_t)v.f_frsize + extra < need + inflight_ + reserve_;
        };
        uint64_t evictable = 0;
        for (const auto& x : idx_) evictable += x.bytes;
        if (disk_short(evictable)) return false;
        while (used_ + need > budget_ || disk_short(0)) {
            auto lru = idx_.end();
            for (auto it = idx_.begin(); it != idx_.end(); ++it) {
                if (lru == idx_.end() || it->last_s < lru->last_s) lru = it;
            }
            if (lru == idx_.end()) return false;
            fprintf(stderr, "[hy4] disk cache: evicted %s (%.2f GB, LRU)\n", lru->path.c_str(), lru->bytes / 1e9);
            const std::string p = lru->path;
            drop_entry_and_unlink(p);
        }
        recount();
        return true;
    }

    void writer_loop() {
        while (true) {
            Job j;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&] { return stopping_ || !q_.empty(); });
                if (q_.empty()) {
                    cv_done_.notify_all();
                    if (stopping_) return;
                    continue;
                }
                j = std::move(q_.front());
                q_.pop_front();
                busy_ = true;
            }

            Done d;
            d.sig = j.sig;
            d.reserved = j.reserved;
            d.path = j.path;
            d.m = std::move(j.m);

            if (cancel_.load(std::memory_order_relaxed)) {
                d.cancelled = true;
            } else {
                d.m.blob_hash = hash_bytes(j.blob->data(), j.blob->size());
                const std::vector<char> hdr = encode_header(d.m);
                const std::string tmp = d.path + ".part";
                const int fd = open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
                if (fd < 0) {
                    d.err = errno;
                } else {
                    const bool ok = write_all(fd, hdr.data(), hdr.size(), &cancel_) &&
                                    write_all(fd, j.blob->data(), j.blob->size(), &cancel_) &&
                                    fsync(fd) == 0;
                    const int werr = ok ? 0 : errno;
                    close(fd);
                    if (!ok) {
                        unlink(tmp.c_str());
                        if (cancel_.load(std::memory_order_relaxed)) d.cancelled = true;
                        else d.err = werr ? werr : EIO;
                    } else if (rename(tmp.c_str(), d.path.c_str()) != 0) {
                        d.err = errno;
                        unlink(tmp.c_str());
                    } else {
                        d.ok = true;
                    }
                }
            }

            {
                std::lock_guard<std::mutex> lk(mu_);
                done_.push_back(std::move(d));
                busy_ = false;
            }
            cv_done_.notify_all();
        }
    }

    bool active_ = false;
    std::string dir_, fp_;
    int lock_fd_ = -1;
    int max_ctx_ = 0;
    uint64_t budget_ = 0, reserve_ = 0, used_ = 0, inflight_ = 0;
    double retry_at_ms_ = 0, backoff_ms_ = 60000.0, room_log_ms_ = -1e18;
    std::list<Entry> idx_;
    std::vector<uint64_t> pending_sigs_;
    std::atomic<int> n_own_{0};
    std::atomic<long long> b_own_{0};

    std::mutex mu_;
    std::condition_variable cv_, cv_done_;
    std::deque<Job> q_;
    std::deque<Done> done_;
    bool busy_ = false;
    bool stopping_ = false;
    std::atomic<bool> cancel_{false};
    std::thread writer_th_;
};

}  // namespace hy4_disk
