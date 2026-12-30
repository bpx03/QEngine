#pragma once
// [disk-tier-r4] n-gram rows for the disk tier: when the n-gram table is not pinned, a step's
// rows (16 per token row, 130 B each, hashed: one row per 4 KB page) used to be copied one after another by the staging thread
// from the file mapping, so every row not in the page cache was a page fault at queue depth 1 (159.5 us measured, ngram.md).
// Here the staging thread asks a RowReader instead:
//   - RowCache: the engine's own cache of rows (set-associative, 8 ways, clock per set), bytes fixed at start. A page cache of
//     the same size holds ~31x fewer useful rows (a page carries 31 unrelated rows);
//   - the rows not in the cache: their pages (4 KB, 8 KB where a row crosses a page) read in parallel through a DtPool
//     (O_DIRECT where the descriptor has it, the buffered descriptor as the retry), deduplicated per request;
//   - a row whose read fails (after the buffered retry) comes back as the poison row: the requests that use it fail through the
//     NaN guard, the process lives ([disk-tier-r45fix] review M3: the old fallback copied it from the file mapping, which raises
//     SIGBUS on a real media error); the row is not read again for 10 s. Pages that reach past the end of the file end there
//     (the aligned read is short; the bytes up to the row's end count).
// No CUDA: tests/ngram_rowcache_unit.cpp drives it with a file.
#include "tier_disk_io.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace qe_ngram {

inline uint64_t rc_mix(uint64_t x) {
    x += 0x9e3779b97f4a7c15ull;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return x ^ (x >> 31);
}

// which path serves the rows of a table that is not pinned. mode = FLASH_NGRAM_ROWCACHE: 0 = the staging thread copies them
// from the file mapping; 1 (default) = the row reader below when the disk tier is on (a host short of RAM); 2 = the row reader
// whenever the table is not pinned (cards that hold every expert, FLASH_NGRAM_PIN=0 to give the table's RAM to something
// else). soft = the switch to the page cache under host-memory pressure: 2 behaves as 1 there, so the reader's cache is not
// allocated at that moment. tests/ngram_rowcache_unit.cpp checks the table
inline bool row_reader_on(int mode, bool disk_tier, bool soft = false) {
    return (mode == 2 && !soft) || (mode != 0 && disk_tier);
}

// (its bytes: qe_disktier::ngram_rowcache_bytes in tier_disk.h, which the host plan counts: [disk-tier-r45fix] review M2)
class RowCache {
public:
    static constexpr int kWays = 8;
    RowCache(size_t bytes, int row_bytes) : rb_(row_bytes) {
        const size_t per = (size_t)row_bytes + 8, rows = bytes / per;
        nsets_ = 1;
        while (nsets_ * 2 * kWays <= rows) nsets_ *= 2;
        if (rows < (size_t)kWays) nsets_ = 0;
        keys_.assign(nsets_ * kWays, -1);
        data_.resize(nsets_ * kWays * (size_t)rb_);
        hand_.assign(nsets_, 0);
    }
    size_t rows() const { return nsets_ * kWays; }
    size_t bytes() const { return keys_.size() * 8 + data_.size(); }
    const uint8_t* find(long long r) const {
        if (!nsets_) return nullptr;
        const size_t s = set_of(r) * kWays;
        for (int w = 0; w < kWays; w++)
            if (keys_[s + w] == r) return &data_[(s + w) * rb_];
        return nullptr;
    }
    void put(long long r, const uint8_t* src) {
        if (!nsets_) return;
        const size_t set = set_of(r), s = set * kWays;
        int at = -1;
        for (int w = 0; w < kWays && at < 0; w++)
            if (keys_[s + w] == r || keys_[s + w] < 0) at = w;
        if (at < 0) at = hand_[set]++ % kWays;  // (a full set: round robin)
        keys_[s + at] = r;
        memcpy(&data_[(s + at) * rb_], src, rb_);
    }

private:
    size_t set_of(long long r) const { return (size_t)(rc_mix((uint64_t)r) & (nsets_ - 1)); }
    int rb_;
    size_t nsets_ = 0;
    std::vector<long long> keys_;
    std::vector<uint8_t> data_;
    std::vector<unsigned> hand_;
};

class RowReader {
public:
    // fd / fd_buf: O_DIRECT (or buffered) and buffered descriptors of the table's file, owned from here on (closed by the
    // destructor; fd_buf may be -1); file_bytes: its size. shard_off[i]: the file offset of shard i's first row; rows_per_shard rows
    // of row_bytes each; max_rows: the most rows one request holds
    RowReader(int fd, int fd_buf, const std::string& path, std::vector<uint64_t> shard_off, long long rows_per_shard, int row_bytes,
              size_t cache_bytes, int threads, int max_rows, uint64_t file_bytes)
        : off_(std::move(shard_off)), rps_(rows_per_shard), rb_(row_bytes), fsz_(file_bytes), cache_(cache_bytes, row_bytes),
          max_(max_rows), fd_(fd), fdb_(fd_buf), pool_(new qe_disktier::DtPool(std::max(1, threads - 1), fd, fd_buf, path)) {
        // [disk-tier-r45fix] (review M3) two tries (the first descriptor, then the buffered one), no backoff: the GPU waits
        pool_->set_retry(2, 0);
        if (posix_memalign((void**)&buf_, 4096, (size_t)max_rows * 8192) != 0) buf_ = nullptr;
    }
    ~RowReader() {
        pool_.reset();  // (its threads joined before the descriptors go: review L3)
        free(buf_);
        if (fd_ >= 0) ::close(fd_);
        if (fdb_ >= 0 && fdb_ != fd_) ::close(fdb_);
    }
    RowReader(const RowReader&) = delete;
    RowReader& operator=(const RowReader&) = delete;
    bool ok() const { return buf_ != nullptr; }
    const RowCache& cache() const { return cache_; }
    qe_disktier::DtPool& pool() { return *pool_; }
    // test hook: the pool's syscalls (no backoff)
    void set_io(qe_disktier::DtPool::PreadFn r, qe_disktier::DtPool::PwriteFn w) { pool_->set_io(r, w, 0); }
    // a row that failed is not read again for this long (its requests fail at once); then it is tried again
    void set_retry_after(double s) { retry_s_ = s; }
    // the rows req[0..n) into out (n x row_bytes). bad[i] = 1 where row i could not be read: its bytes are the poison row (all
    // 0xFF: a NaN scale, so the NaN guard fails exactly the requests that use it; review M3: the file mapping is never read
    // after an I/O error, its page would raise SIGBUS). Returns the rows read from the file
    int fetch(const long long* req, int n, uint8_t* out, char* bad) {
        n = std::min(n, max_);
        struct Need { int i; size_t op; size_t in; };
        std::vector<Need> need;
        ops_.clear();
        pages_.clear();
        const auto now = std::chrono::steady_clock::now();
        for (int i = 0; i < n; i++) {
            bad[i] = 0;
            const long long r = req[i];
            // (review N6) a row id outside the table, or a row past the file's end: poison, no read (checked first: -1 is the
            // cache's empty-way key)
            const bool in_range = r >= 0 && rps_ > 0 && (size_t)(r / rps_) < off_.size() &&
                                  off_[(size_t)(r / rps_)] + (uint64_t)(r % rps_ + 1) * (uint64_t)rb_ <= fsz_;
            if (const uint8_t* c = in_range ? cache_.find(r) : nullptr) {
                memcpy(out + (size_t)i * rb_, c, rb_);
                hits++;
                continue;
            }
            misses++;
            auto f = in_range ? bad_.find(r) : bad_.end();
            if (!in_range || (f != bad_.end() && std::chrono::duration<double>(now - f->second).count() < retry_s_)) {
                memset(out + (size_t)i * rb_, 0xFF, rb_);
                bad[i] = 1;
                failed++;
                continue;
            }
            const uint64_t at = off_[(size_t)(r / rps_)] + (uint64_t)(r % rps_) * (uint64_t)rb_;
            const uint64_t p0 = at & ~(uint64_t)4095, len = ((at + rb_ - p0) + 4095) & ~(uint64_t)4095;
            const size_t nd = (size_t)(at + rb_ - p0);  // (review M3: the bytes up to the row's end; the page may end past the file)
            size_t k = 0;
            for (; k < pages_.size() && !(pages_[k] == p0 && ops_[k].len >= len); k++) {}
            if (k == pages_.size()) {
                pages_.push_back(p0);
                ops_.push_back({buf_ + k * 8192, p0, (size_t)len, false});
                ops_.back().need = nd;
            } else {
                ops_[k].need = std::max(ops_[k].need, nd);
            }
            need.push_back({i, k, (size_t)(at - p0)});
        }
        if (ops_.empty()) return 0;
        pool_->run(ops_);
        int got = 0;
        for (const Need& d : need) {
            const long long r = req[d.i];
            if (ops_[d.op].res) {
                memset(out + (size_t)d.i * rb_, 0xFF, rb_);
                bad[d.i] = 1;
                failed++;
                bad_[r] = now;
                continue;
            }
            const uint8_t* src = (const uint8_t*)ops_[d.op].buf + d.in;
            memcpy(out + (size_t)d.i * rb_, src, rb_);
            cache_.put(r, src);
            if (!bad_.empty()) bad_.erase(r);
            got++;
        }
        pages += (long long)ops_.size();
        return got;
    }
    size_t failed_rows() const { return bad_.size(); }
    long long hits = 0, misses = 0, pages = 0, failed = 0;

private:
    std::vector<uint64_t> off_;
    long long rps_;
    int rb_;
    uint64_t fsz_;
    RowCache cache_;
    int max_;
    int fd_, fdb_;
    std::unique_ptr<qe_disktier::DtPool> pool_;
    char* buf_ = nullptr;
    std::vector<qe_disktier::DtPool::Op> ops_;
    std::vector<uint64_t> pages_;
    std::unordered_map<long long, std::chrono::steady_clock::time_point> bad_;  // rows whose read failed, when
    double retry_s_ = 10.0;
};

}  // namespace qe_ngram
