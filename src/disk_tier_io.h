#pragma once
// [disk-tier-r3 / r23fix] the group file's reader / writer pool: run hands one batch of
// reads (or the first start's writes) to a few threads and waits for it; the caller reads too.
//   - short reads, EINTR and EAGAIN are continued; a failed read is tried again through the buffered descriptor, up to
//     kReadTries times with a short backoff ([disk-tier-r23fix] review M3: one transient EIO / NVMe reset no longer ends the
//     process; the caller decides what a read that still fails means);
//   - an op with `sums` set is checked against the file's group checksums after its read (review M2: every expert's first
//     read after start, every read with FLASH_DISK_VERIFY=1); a mismatch is read again (buffered), then reported (res 2);
//   - each op reports its own result (res: 0 ok, 1 I/O error, 2 checksum), so one bad expert fails only itself;
//   - run() is serialized (review L2: two callers never share one op list), err() is a copy taken under the lock (N9).
// [disk-tier-r45fix] (review M3) an op may end at the end of the file once `need` bytes are in (the n-gram rows' page reads:
// the aligned length may reach past the file's end); the tries and the backoff are per pool (set_retry: the row reader uses
// two tries and no backoff, the GPU waits on it). (N1) read_one() keeps its own last error (err_one()), so a gate's failure
// log never quotes a read ahead's error.
// No CUDA: tests/disk_tier_ram_unit.cpp drives it with a file and fake pread / pwrite (short reads, EINTR, errors).
#include "disk_tier_file.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <vector>
#include <unistd.h>

namespace qe_disktier {

class DtPool {
public:
    struct Op {
        char* buf;
        uint64_t off;
        size_t len;
        bool write;
        const uint64_t* sums = nullptr;  // reads: the checksums of the len / gb groups read (nullptr: not checked)
        size_t gb = 0;                   // group bytes (with sums)
        int res = 0;                     // out: 0 ok, 1 I/O error, 2 checksum mismatch after the re-read
        size_t need = 0;                 // reads: > 0: done once this many bytes are in (the rest may lie past the end of file)
    };
    using PreadFn = ssize_t (*)(int, void*, size_t, off_t);
    using PwriteFn = ssize_t (*)(int, const void*, size_t, off_t);
    static constexpr int kReadTries = 4;  // the first descriptor once, then the buffered one (backoff 0 / 20 / 200 ms)

    DtPool(int n, int fd, int fd_buf, std::string path) : fd_(fd), fdb_(fd_buf), path_(std::move(path)) {
        for (int i = 0; i < n; i++) th_.emplace_back([this] { loop(); });
    }
    ~DtPool() {
        {
            std::lock_guard<std::mutex> l(mu_);
            stop_ = true;
        }
        cv_.notify_all();
        for (auto& t : th_) t.join();
    }
    void set_fds(int fd, int fd_buf) {
        std::lock_guard<std::mutex> r(run_mu_);
        fd_ = fd;
        fdb_ = fd_buf;
    }
    void set_path(const std::string& p) {
        std::lock_guard<std::mutex> l(mu_);
        path_ = p;
    }
    // test hooks: the syscalls and the backoff
    void set_io(PreadFn r, PwriteFn w, int backoff_scale_ms = -1) {
        rd_ = r;
        wr_ = w;
        if (backoff_scale_ms >= 0) bscale_ = backoff_scale_ms;
    }
    // [disk-tier-r45fix] tries per read (1..kReadTries) and the backoff scale (0: none); before any read
    void set_retry(int tries, int backoff_scale_ms) {
        tries_ = std::max(1, std::min(tries, kReadTries));
        bscale_ = std::max(0, backoff_scale_ms);
    }
    // false: an op failed (its res, the last error in err())
    bool run(std::vector<Op>& ops) {
        if (ops.empty()) return true;
        std::lock_guard<std::mutex> r(run_mu_);
        std::unique_lock<std::mutex> l(mu_);
        ops_ = &ops;
        next_ = 0;
        left_ = (int)ops.size();
        bad_ = false;
        gen_++;
        cv_.notify_all();
        l.unlock();
        work();  // (the caller reads too)
        l.lock();
        done_cv_.wait(l, [&] { return left_ == 0; });
        ops_ = nullptr;
        return !bad_;
    }
    // [disk-tier-r4] one read on the calling thread (the lookahead's reader threads, next to run() batches): the same retries,
    // checksum check and counters; returns and sets o.res
    int read_one(Op& o) {
        o.res = one(o, &err_one_);
        return o.res;
    }
    std::string err() const {
        std::lock_guard<std::mutex> l(mu_);
        return err_;
    }
    std::string err_one() const {
        std::lock_guard<std::mutex> l(mu_);
        return err_one_;
    }
    std::atomic<long long> bytes{0}, retried{0}, failed{0}, bad_sums{0};

private:
    void loop() {
        unsigned seen = 0;
        while (true) {
            {
                std::unique_lock<std::mutex> l(mu_);
                cv_.wait(l, [&] { return stop_ || gen_ != seen; });
                if (stop_) return;
                seen = gen_;
            }
            work();
        }
    }
    void work() {
        while (true) {
            std::vector<Op>* v;
            int i;
            {
                std::lock_guard<std::mutex> l(mu_);
                v = ops_;
                if (!v || next_ >= (int)v->size()) return;
                i = next_++;
            }
            Op& o = (*v)[i];
            o.res = one(o, &err_);
            std::lock_guard<std::mutex> l(mu_);
            if (o.res) bad_ = true;
            if (--left_ == 0) done_cv_.notify_all();
        }
    }
    void note(const Op& o, uint64_t at, size_t left, const char* why, std::string* dst) {
        std::lock_guard<std::mutex> l(mu_);
        char b[400];
        snprintf(b, sizeof b, "%s of %s at %llu (%zu bytes) failed: %s", o.write ? "write" : "read", path_.c_str(),
                 (unsigned long long)at, left, why);
        *dst = b;
    }
    // one transfer through fd: short transfers / EINTR / EAGAIN continued; false on an error or the end of the file (before
    // o.need bytes, for a read with need set)
    bool xfer(const Op& o, int fd, std::string* dst) {
        size_t done = 0;
        const size_t want = !o.write && o.need ? std::min(o.need, o.len) : o.len;
        while (done < want) {
            const ssize_t r = o.write ? wr_(fd, o.buf + done, o.len - done, (off_t)(o.off + done))
                                      : rd_(fd, o.buf + done, o.len - done, (off_t)(o.off + done));
            if (r < 0 && (errno == EINTR || errno == EAGAIN)) continue;
            if (r <= 0) {
                note(o, o.off + done, o.len - done, r == 0 ? "end of file" : strerror(errno), dst);
                return false;
            }
            done += (size_t)r;
        }
        return true;
    }
    bool sums_ok(const Op& o) const {
        if (!o.sums || !o.gb) return true;
        for (size_t g = 0; g * o.gb < o.len; g++)
            if (grp_sum(o.buf + g * o.gb, o.gb) != o.sums[g]) return false;
        return true;
    }
    int one(Op& o, std::string* dst) {
        if (o.write) return xfer(o, fd_, dst) ? 0 : 1;  // (writes: the one descriptor; ENOSPC is not transient)
        int res = 1;
        for (int t = 0; t < tries_; t++) {
            const int fd = t == 0 || fdb_ < 0 ? fd_ : fdb_;
            if (t >= 2 && res == 1 && bscale_ > 0)  // (backoff after I/O errors only: a checksum mismatch is read again at once)
                std::this_thread::sleep_for(std::chrono::milliseconds(t == 2 ? 2 * bscale_ : 20 * bscale_));
            if (!xfer(o, fd, dst)) { res = 1; continue; }
            if (!sums_ok(o)) {
                res = 2;
                bad_sums++;
                note(o, o.off, o.len, "the bytes do not match the file's group checksums", dst);
                continue;
            }
            bytes += (long long)o.len;
            if (t) retried++;
            return 0;
        }
        failed++;
        return res;
    }
    static ssize_t sys_pread(int fd, void* b, size_t n, off_t o) { return ::pread(fd, b, n, o); }
    static ssize_t sys_pwrite(int fd, const void* b, size_t n, off_t o) { return ::pwrite(fd, b, n, o); }
    int fd_, fdb_;
    std::string path_, err_, err_one_;
    std::vector<std::thread> th_;
    mutable std::mutex mu_;
    std::mutex run_mu_;
    std::condition_variable cv_, done_cv_;
    std::vector<Op>* ops_ = nullptr;
    int next_ = 0, left_ = 0;
    unsigned gen_ = 0;
    bool stop_ = false, bad_ = false;
    PreadFn rd_ = &sys_pread;
    PwriteFn wr_ = &sys_pwrite;
    int bscale_ = 10;  // backoff: 20 ms before the third try, 200 ms before the fourth
    int tries_ = kReadTries;
};

// [q4-two-small-r3fix] (review N2) one helper thread for one caller: run2(a, b) runs b on the helper while the caller runs a, and
// returns when both are done. A TP rank's reader of the reads ahead has two reads per expert (its groups are every other one in the
// file): both at once instead of one after the other (half the readers, so the same reads in flight)
class PairRunner {
public:
    PairRunner() : t_([this] { loop(); }) {}
    ~PairRunner() {
        {
            std::lock_guard<std::mutex> l(mu_);
            stop_ = true;
        }
        cv_.notify_all();
        t_.join();
    }
    PairRunner(const PairRunner&) = delete;
    PairRunner& operator=(const PairRunner&) = delete;
    template <class A, class B>
    void run2(A&& a, B&& b) {
        {
            std::lock_guard<std::mutex> l(mu_);
            job_ = std::function<void()>(std::forward<B>(b));
            has_ = true;
        }
        cv_.notify_all();
        a();
        std::unique_lock<std::mutex> l(mu_);
        done_cv_.wait(l, [&] { return !has_; });
    }

private:
    void loop() {
        std::unique_lock<std::mutex> l(mu_);
        while (true) {
            cv_.wait(l, [&] { return stop_ || has_; });
            if (has_) {
                std::function<void()> j = std::move(job_);
                l.unlock();
                j();
                l.lock();
                has_ = false;
                done_cv_.notify_all();
                continue;
            }
            if (stop_) return;
        }
    }
    std::mutex mu_;
    std::condition_variable cv_, done_cv_;
    std::function<void()> job_;
    bool has_ = false, stop_ = false;
    std::thread t_;  // (last: the members above exist before it runs)
};

}  // namespace qe_disktier
