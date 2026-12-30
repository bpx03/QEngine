// CPU-only unit test of the disk tier's n-gram rows (src/models/qfn/tier_disk_ngram.h, [disk-tier-r4]): the row cache (hits, replacement in a
// full set, a cache too small to hold anything), the reader (rows from shards at arbitrary offsets, rows crossing a page, pages
// shared by rows of one request, cached rows not read again, a failed read reported per row, nothing else lost).
// [disk-tier-r45fix] (disk_tier_r45_review M3 / M2 / N6) a row in the file's last partial page (O_DIRECT short read, then EINVAL
// at the unaligned offset): read, cached, no retry; a failing row: the poison row (0xFF), not cached, not read again within the
// retry window, read again after it; row ids outside the table: poison, no read; the reader owns its descriptors; the plan's
// row-cache bytes equal the cache's.
#include "models/qfn/tier_disk_ngram.h"
#include "models/qfn/tier_disk.h"

#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
#include <string>
#include <unistd.h>
#include <vector>

static int fails = 0;
#define EXPECT(c)                                                                         \
    do {                                                                                  \
        if (!(c)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); fails++; } \
    } while (0)

using namespace qe_ngram;

static long long g_fail_off = -1;  // reads at this offset fail (every try)
static int g_direct_fd = -1, g_calls = 0;  // g_direct_fd: emulates O_DIRECT (unaligned offsets: EINVAL)
static ssize_t fake_pread(int fd, void* b, size_t n, off_t o) {
    g_calls++;
    if ((long long)o == g_fail_off) { errno = EIO; return -1; }
    if (fd == g_direct_fd && (o % 4096 || n % 4096)) { errno = EINVAL; return -1; }
    return ::pread(fd, b, n, o);
}
static ssize_t fake_pwrite(int fd, const void* b, size_t n, off_t o) { return ::pwrite(fd, b, n, o); }

int main() {
    const int rb = 130;
    {  // which path serves an unpinned table's rows (FLASH_NGRAM_ROWCACHE: 0 mapping, 1 with the disk tier, 2 always)
        EXPECT(!row_reader_on(0, true) && !row_reader_on(0, false));
        EXPECT(row_reader_on(1, true) && !row_reader_on(1, false));
        EXPECT(row_reader_on(2, true) && row_reader_on(2, false));
        EXPECT(row_reader_on(3, true) && !row_reader_on(3, false));  // any other value: as 1
        // the soft path (switch to the page cache under memory pressure): 2 behaves as 1, 0 and 1 as before
        EXPECT(!row_reader_on(2, false, true) && row_reader_on(2, true, true));
        EXPECT(row_reader_on(1, true, true) && !row_reader_on(1, false, true) && !row_reader_on(0, true, true));
    }
    {  // the cache
        RowCache c(64 * (rb + 8), rb);
        EXPECT(c.rows() == 64);
        std::vector<uint8_t> a(rb, 1), b(rb, 2), o(rb);
        EXPECT(!c.find(5));
        c.put(5, a.data());
        EXPECT(c.find(5) && c.find(5)[0] == 1);
        c.put(5, b.data());
        EXPECT(c.find(5)[0] == 2);
        for (long long r = 0; r < 100000; r++) c.put(r, a.data());  // (every set full: replacement, never more rows than slots)
        int n = 0;
        for (long long r = 0; r < 100000; r++) n += c.find(r) != nullptr;
        EXPECT(n == 64);
        RowCache z(10, rb);  // (too small: holds nothing, never fails)
        z.put(1, a.data());
        EXPECT(z.rows() == 0 && !z.find(1));
    }
    // a file: 3 shards at odd offsets, rows of 130 B with known bytes
    char tmpl[] = "/tmp/ng_unit_XXXXXX";
    const int tfd = mkstemp(tmpl);
    EXPECT(tfd >= 0);
    const long long rps = 1000;
    const std::vector<uint64_t> off = {777, 777 + (uint64_t)rps * rb + 4093, 777 + 2 * (uint64_t)rps * rb + 9000};
    std::vector<uint8_t> file(off[2] + (size_t)rps * rb + 5000, 0xEE);
    auto row_byte = [](long long r, int i) { return (uint8_t)(r * 13 + i * 7 + 1); };
    for (int s = 0; s < 3; s++)
        for (long long r = 0; r < rps; r++)
            for (int i = 0; i < rb; i++) file[off[s] + (size_t)r * rb + i] = row_byte(s * rps + r, i);
    EXPECT(write(tfd, file.data(), file.size()) == (ssize_t)file.size());
    const int fd = open(tmpl, O_RDONLY);
    {
        RowReader rr(dup(fd), -1, tmpl, off, rps, rb, 1 << 20, 4, 64, file.size());
        rr.set_io(&fake_pread, &fake_pwrite);
        EXPECT(rr.ok());
        // rows across shards, one crossing a page boundary (31 * 130 = 4030 .. 4160 in shard 0 from 777: crosses 4096 + ...),
        // neighbours sharing a page, a duplicate
        std::vector<long long> req = {0, 1, 2, 25, 26, 999, 1000, 1500, 2999, 2000, 1, 26};
        std::vector<uint8_t> out(req.size() * rb);
        std::vector<char> bad(req.size(), 9);
        const int got = rr.fetch(req.data(), (int)req.size(), out.data(), bad.data());
        bool same = true;
        for (size_t k = 0; k < req.size(); k++)
            for (int i = 0; i < rb; i++) same &= out[k * rb + i] == row_byte(req[k], i) && !bad[k];
        EXPECT(same);
        EXPECT(got == (int)req.size() && rr.misses == (long long)req.size() && rr.hits == 0);
        EXPECT(rr.pages < (long long)req.size());  // (rows 0 / 1 / 2 and 25 / 26 share pages)
        // again: every row from the cache, no read
        const long long pg = rr.pages;
        std::fill(out.begin(), out.end(), 0);
        EXPECT(rr.fetch(req.data(), (int)req.size(), out.data(), bad.data()) == 0 && rr.pages == pg && rr.hits == (long long)req.size());
        same = true;
        for (size_t k = 0; k < req.size(); k++)
            for (int i = 0; i < rb; i++) same &= out[k * rb + i] == row_byte(req[k], i);
        EXPECT(same);
        // a read that fails every try: that row is reported bad, the others are right
        std::vector<long long> r2 = {500, 2500};
        std::vector<uint8_t> o2(2 * rb);
        std::vector<char> b2(2);
        g_fail_off = (long long)((off[0] + 500 * rb) & ~4095ull);  // (row 500's page)
        rr.fetch(r2.data(), 2, o2.data(), b2.data());
        g_fail_off = -1;
        EXPECT(b2[0] == 1 && b2[1] == 0 && rr.failed == 1);
        bool ok = true, pois = true;
        for (int i = 0; i < rb; i++) ok &= o2[rb + i] == row_byte(r2[1], i), pois &= o2[i] == 0xFF;
        EXPECT(ok && pois);  // (the failed row is the poison row: NaN scale, its requests fail; the mapping is never read)
        EXPECT(!rr.cache().find(500) && rr.cache().find(2500));  // (a failed row is not cached)
        // within the retry window: poison at once, no read (the page would fail again: no stall per step)
        g_calls = 0;
        rr.fetch(r2.data(), 1, o2.data(), b2.data());
        EXPECT(b2[0] == 1 && g_calls == 0 && rr.failed_rows() == 1);
        // after it: read again, now fine, cached
        rr.set_retry_after(0);
        rr.fetch(r2.data(), 1, o2.data(), b2.data());
        EXPECT(b2[0] == 0 && o2[0] == row_byte(500, 0) && rr.cache().find(500) && rr.failed_rows() == 0);
        // row ids outside the table (review N6): poison, no read
        std::vector<long long> r3 = {-1, 3 * rps, 1LL << 40};
        std::vector<uint8_t> o3(3 * rb);
        std::vector<char> b3(3);
        g_calls = 0;
        rr.fetch(r3.data(), 3, o3.data(), b3.data());
        EXPECT(b3[0] == 1 && b3[1] == 1 && b3[2] == 1 && g_calls == 0 && o3[0] == 0xFF);
    }
    {  // the file's last partial page: shard 2's last row ends 5000 B before the end of the original file; cut the file there + 7
        const uint64_t end = off[2] + (uint64_t)rps * rb + 7;
        EXPECT(ftruncate(tfd, (off_t)end) == 0);
        EXPECT(end % 4096 != 0);
        const int dfd = open(tmpl, O_RDONLY);
        g_direct_fd = dfd;
        RowReader rr(dfd, open(tmpl, O_RDONLY), tmpl, off, rps, rb, 1 << 20, 2, 64, end);
        rr.set_io(&fake_pread, &fake_pwrite);
        std::vector<long long> req = {3 * rps - 1, 3 * rps - 2};
        std::vector<uint8_t> out(2 * rb);
        std::vector<char> bad(2, 9);
        g_calls = 0;
        const auto t0 = std::chrono::steady_clock::now();
        EXPECT(rr.fetch(req.data(), 2, out.data(), bad.data()) == 2);
        const double ms = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() * 1e3;
        bool same = true;
        for (int k = 0; k < 2; k++)
            for (int i = 0; i < rb; i++) same &= out[(size_t)k * rb + i] == row_byte(req[k], i) && !bad[k];
        EXPECT(same && rr.failed == 0 && rr.cache().find(3 * rps - 1));
        EXPECT(ms < 50);  // (no backoff: M3's 220 ms per row per step is gone)
        // a row past the file's end (the table says it is there, the file is shorter): poison, no read
        EXPECT(ftruncate(tfd, (off_t)(end - 200)) == 0);
        RowReader rs(open(tmpl, O_RDONLY), -1, tmpl, off, rps, rb, 1 << 20, 2, 64, end - 200);
        g_calls = 0;
        rs.set_io(&fake_pread, &fake_pwrite);
        rs.fetch(req.data(), 1, out.data(), bad.data());
        EXPECT(bad[0] == 1 && g_calls == 0);
        g_direct_fd = -1;
    }
    // the host plan's row-cache bytes (tier_disk.h) equal the cache's own
    for (size_t mb : {0, 1, 7, 64, 65})
        for (int b : {130, 162}) {
            RowCache c(mb << 20, b);
            EXPECT((size_t)qe_disktier::ngram_rowcache_bytes(mb << 20, b) == c.bytes());
        }
    close(fd);
    close(tfd);
    unlink(tmpl);
    if (fails) {
        fprintf(stderr, "ngram_rowcache_unit: %d failures\n", fails);
        return 1;
    }
    printf("ngram_rowcache_unit: all passed\n");
    return 0;
}
