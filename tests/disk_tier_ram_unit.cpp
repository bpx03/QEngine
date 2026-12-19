// CPU-only unit test of the disk tier's group file format (src/models/qfn/tier_disk_file.h, [disk-tier-r2]) and the RAM tier's bookkeeping
// (src/models/qfn/tier_disk_ram.h, [disk-tier-r3]): header round trip and every mismatch reason, offsets, checksums, the fingerprint; LRU
// order, protection by the gate's stamp, pins, loads, prefill inserts at the cold end, retiring and releasing slabs.
// [disk-tier-r23fix] (review L9) + the content fingerprint, symlinked expert files, the checksum table, a torn header; retire
// then add_slab, retire_to rounding, pinned slots; the reader pool (src/models/qfn/tier_disk_io.h: short reads, EINTR, the buffered retry,
// persistent errors, checksum re-reads, writes); the gate's host side (src/models/qfn/tier_disk_gate.h: evictions and their patches,
// retiring with pins, the patch budget, a failed read answered with the poison group, no slot left).
// [disk-tier-r4] take_free / free_slots / evict_lru, the hint queue (src/models/qfn/tier_disk_hint.h: order, steal, failed reads kept for the
// gate, drops past the gate), read_one.
// [disk-tier-r45fix] (disk_tier_r45_review) the free-slot set against a brute-force count over random operations (M4); the
// gate's use of the hint queue with the tier (ahead_*: steal, wait then fail and take over, drops free slots, reserve and
// next-layer evictions with their patches); the staging state machine (src/models/qfn/tier_disk_stage.h: no slot = not staged (M1), per-op
// retries then poison (L9), reads only by reader threads (H1: without one the request never completes)); the cold-list fix
// (src/models/qfn/tier_disk_groups.h: an INT8 shared expert with no resident routed group); pool reads that end at the end of the file,
// set_retry, err_one apart from err (M3, N1).
#include "models/qfn/tier_disk_groups.h"
#include "models/qfn/tier_disk_file.h"
#include "models/qfn/tier_disk_gate.h"
#include "models/qfn/tier_disk_hint.h"
#include "models/qfn/tier_disk_io.h"
#include "models/qfn/tier_disk_ram.h"
#include "models/qfn/tier_disk_stage.h"

#include <atomic>
#include <cerrno>
#include <random>
#include <cstdio>
#include <cstdlib>
#include <cstddef>
#include <fcntl.h>
#include <string>
#include <sys/stat.h>
#include <unistd.h>

static int fails = 0;
#define EXPECT(c)                                                                         \
    do {                                                                                  \
        if (!(c)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); fails++; } \
    } while (0)

using namespace qe_disktier;

static void file_tests() {
    const std::vector<int> wf(40, 5);
    std::vector<FileId> f = {{"experts-01.safetensors", 400, 7}, {"experts-00.safetensors", 400, 7}};
    const uint64_t fp = fingerprint(f, 405504, 40, 257, 4, wf);
    std::vector<FileId> g = {f[1], f[0]};
    EXPECT(fingerprint(g, 405504, 40, 257, 4, wf) == fp);  // (order of the directory listing does not matter)
    g[0].mtime = 8;
    EXPECT(fingerprint(g, 405504, 40, 257, 4, wf) != fp);
    EXPECT(fingerprint(f, 602112, 40, 257, 4, wf) != fp);
    std::vector<int> wf2 = wf;
    wf2[3] = 1;
    EXPECT(fingerprint(f, 405504, 40, 257, 4, wf2) != fp);

    const GrpHeader h = make_header(40, 257, 4, 405504, fp, wf);
    EXPECT(h.sum_off == 4096 && h.data_off % 4096 == 0 && h.data_off >= h.sum_off + 40ull * 257 * 4 * 8);
    EXPECT(h.file_bytes == h.data_off + 40ull * 257 * 4 * 405504);
    EXPECT(h.file_bytes > 16.6e9 && h.file_bytes < 16.8e9);
    EXPECT(grp_offset(h, 0, 0, 0) == h.data_off);
    EXPECT(grp_offset(h, 0, 0, 1) == h.data_off + 405504);
    EXPECT(grp_offset(h, 1, 0, 0) == h.data_off + 257ull * 4 * 405504);
    EXPECT(grp_offset(h, 39, 256, 3) + 405504 == h.file_bytes);
    EXPECT(grp_offset(h, 7, 100, 2) % 4096 == 0);  // (every record O_DIRECT aligned)
    EXPECT(header_mismatch(h, h, h.file_bytes).empty());
    EXPECT(header_mismatch(h, h, h.file_bytes - 4096) == "file size");
    GrpHeader x = h;
    x.fingerprint ^= 1;
    EXPECT(header_mismatch(x, h, h.file_bytes) == "header checksum");  // (a changed field without a new checksum)
    x.hdr_sum = grp_sum(&x, offsetof(GrpHeader, hdr_sum));
    EXPECT(header_mismatch(x, h, h.file_bytes).find("fingerprint") != std::string::npos);
    GrpHeader w = make_header(40, 257, 4, 405504, fp, wf2);
    EXPECT(header_mismatch(w, h, h.file_bytes) == "layer formats");
    GrpHeader i6 = make_header(40, 257, 4, 602112, fp, wf);
    EXPECT(header_mismatch(i6, h, i6.file_bytes) == "model shape / group size");
    GrpHeader z;
    z.magic = 0;
    EXPECT(header_mismatch(z, h, h.file_bytes) == "not a group file");

    // checksums: sensitive to one bit anywhere, the length, deterministic
    std::vector<unsigned char> a(405504);
    for (size_t i = 0; i < a.size(); i++) a[i] = (unsigned char)(i * 131 + 7);
    const uint64_t s0 = grp_sum(a.data(), a.size());
    EXPECT(grp_sum(a.data(), a.size()) == s0);
    for (size_t pos : {(size_t)0, (size_t)17, (size_t)200000, a.size() - 1}) {
        a[pos] ^= 4;
        EXPECT(grp_sum(a.data(), a.size()) != s0);
        a[pos] ^= 4;
    }
    EXPECT(grp_sum(a.data(), a.size() - 8) != s0);
}

static void ram_tests() {
    RamTier t(4);  // 4 slots per slab
    t.set_keys(100);
    EXPECT(t.add_slab() == 0 && t.add_slab() == 4 && t.slots() == 8 && t.capacity() == 8);
    int ev = 0;
    // fill 8 experts (keys 10..17) as decode reads: LRU order = most recent first
    for (int k = 10; k < 18; k++) {
        const int s = t.take(1, &ev);
        EXPECT(s == k - 10 && ev == -1);
        t.load(s, k);
        t.loaded(s, true);
    }
    EXPECT(t.used() == 8 && t.slot_of(10) == 0 && t.slot_of(17) == 7);
    EXPECT(t.order().front() == 7 && t.order().back() == 0);
    // full: the least recently used goes (key 10, slot 0)
    int s = t.take(2, &ev);
    EXPECT(s == 0 && ev == 10 && t.slot_of(10) == -1);
    t.load(s, 20);
    t.loaded(s, true);
    // a touch moves key 11 (slot 1) to the front: key 12 is the next victim
    t.touch(1);
    s = t.take(3, &ev);
    EXPECT(s == 2 && ev == 12);
    t.load(s, 21);
    t.loaded(s, true);
    // protection: the gate's stamp keeps the current layer's experts (slots 3, 4 = keys 13, 14), pins keep copy sources (slot 5)
    t.protect(3, 7);
    t.protect(4, 7);
    t.pin(5);
    s = t.take(7, &ev);
    EXPECT(s == 6 && ev == 16);  // (13, 14 protected, 15 pinned: 16 is the oldest that may go)
    t.load(s, 22);
    // an old stamp does not protect
    s = t.take(8, &ev);
    EXPECT(s == 3 && ev == 13);
    t.load(s, 25);
    t.unload(s);  // (a failed read: free again)
    EXPECT(t.state(3) == RamTier::kFree && t.slot_of(13) == -1 && t.slot_of(25) == -1 && t.used() == 7);
    t.unpin(5);
    // loading slots are never victims; prefill inserts at the cold end leave first
    t.loaded(6, false);  // key 22 at the LRU end
    s = t.take(9, &ev);
    EXPECT(s == 3 && ev == -1);  // (the free slot first)
    t.load(s, 23);
    t.loaded(s, true);
    s = t.take(9, &ev);
    EXPECT(s == 6 && ev == 22);  // (the prefill read went first)
    t.load(s, 24);
    t.loaded(s, true);
    EXPECT(t.used() == 8);
    // nothing evictable: every slot protected
    for (int i = 0; i < 8; i++) t.protect(i, 11);
    EXPECT(t.take(11, &ev) == -1 && ev == -1);

    // shrink: keep 5 slots rounds UP to two slabs (review M5: never below what is kept): nothing retires; keep 4 -> the second
    // slab (slots 4..7) retires; its residents go when they may, then it is released
    EXPECT(t.retire_to(5) == 0 && t.capacity() == 8);
    EXPECT(t.retire_to(4) == 4 && t.capacity() == 4);
    EXPECT(t.add_slab() == -1 && t.slots() == 8);  // (review M4: no slab behind retiring ones)
    t.pin(7);
    std::vector<int> v = t.evictable_retiring(12);
    EXPECT(v.size() == 3);  // (slot 7 pinned)
    for (int x : v) t.evict(x);
    EXPECT(t.releasable_slabs() == 0);
    EXPECT(t.pinned_slots() == 1);
    t.unpin(7);
    EXPECT(t.pinned_slots() == 0);
    for (int x : t.evictable_retiring(12)) t.evict(x);
    EXPECT(t.releasable_slabs() == 1);
    // a retiring slot never takes a new expert
    s = t.take(12, &ev);
    EXPECT(s >= 0 && s < 4);
    t.load(s, 30);
    t.loaded(s, true);
    t.release_slabs(1);
    EXPECT(t.slots() == 4 && t.slabs() == 1 && t.used() == 4);
    for (int i = 0; i < 4; i++) EXPECT(t.key_of(i) >= 0 && t.slot_of(t.key_of(i)) == i);
    // the LRU list holds only the remaining slots
    for (int x : t.order()) EXPECT(x < 4);
    EXPECT(t.order().size() == 4);
    // growth again
    EXPECT(t.add_slab() == 4 && t.capacity() == 8);
    s = t.take(13, &ev);
    EXPECT(s == 4 && ev == -1);
    // retire then come back before release
    t.retire_to(4);
    EXPECT(t.capacity() == 4);
    t.unretire_all();
    EXPECT(t.capacity() == 8);
}

static std::string tmpdir() {
    const char* b = getenv("TMPDIR");
    std::string t = std::string(b && *b ? b : "/tmp") + "/dt_unit_XXXXXX";
    std::vector<char> v(t.begin(), t.end());
    v.push_back(0);
    if (!mkdtemp(v.data())) { perror("mkdtemp"); exit(2); }
    return v.data();
}
static void put(const std::string& p, const std::vector<char>& b) {
    FILE* f = fopen(p.c_str(), "wb");
    fwrite(b.data(), 1, b.size(), f);
    fclose(f);
}

// [disk-tier-r23fix] the content fingerprint, symlinks, the checksum table, a torn header, the name rule
static void file_tests2() {
    const std::string d = tmpdir();
    std::vector<char> a(3 << 20), b(3 << 20);
    for (size_t i = 0; i < a.size(); i++) a[i] = (char)(i * 7 + 1), b[i] = (char)(i * 7 + 1);
    put(d + "/experts-00.safetensors", a);
    put(d + "/blob-01", b);
    EXPECT(symlink((d + "/blob-01").c_str(), (d + "/experts-01.safetensors").c_str()) == 0);  // (a Hugging Face snapshot links to blobs)
    put(d + "/model.safetensors", a);  // (not an experts file: left out when experts files exist)
    std::vector<FileId> f = expert_files(d);
    EXPECT(f.size() == 2);
    for (const FileId& x : f) EXPECT(x.size == a.size() && x.content != 0);
    const std::vector<int> wf(40, 5);
    const uint64_t fp = fingerprint(f, 405504, 40, 257, 4, wf);
    // same names / sizes / mtimes, other bytes (a re-quantized checkpoint copied with preserved mtimes): another fingerprint
    struct stat st0;
    EXPECT(stat((d + "/blob-01").c_str(), &st0) == 0);
    b[(3 << 20) / 2 + 10] ^= 1;  // (inside the middle sample)
    put(d + "/blob-01", b);
    struct timespec ts[2] = {st0.st_atim, st0.st_mtim};
    EXPECT(utimensat(AT_FDCWD, (d + "/blob-01").c_str(), ts, 0) == 0);
    std::vector<FileId> g = expert_files(d);
    EXPECT(g.size() == 2);
    for (size_t i = 0; i < g.size(); i++)
        for (size_t j = 0; j < f.size(); j++)
            if (g[i].name == f[j].name) EXPECT(g[i].size == f[j].size && g[i].mtime == f[j].mtime);
    EXPECT(fingerprint(g, 405504, 40, 257, 4, wf) != fp);
    EXPECT(content_sample(d + "/missing", 100) == 0);
    // the checksum table: sealed into the header, a damaged table is seen
    GrpHeader h = make_header(40, 257, 4, 405504, fp, wf);
    std::vector<char> tb(sums_bytes(h), 0);
    for (size_t i = 0; i < 40 * 257 * 4 * 8; i++) tb[i] = (char)(i * 13);
    seal_header(h, tb.data());
    EXPECT(header_mismatch(h, make_header(40, 257, 4, 405504, fp, wf), h.file_bytes).empty());
    EXPECT(sums_mismatch(h, tb.data()).empty());
    tb[12345] ^= 2;
    EXPECT(sums_mismatch(h, tb.data()) == "checksum table damaged");
    // a torn header (its second half zero): refused
    GrpHeader torn = h;
    memset(reinterpret_cast<char*>(&torn) + sizeof torn / 2, 0, sizeof torn - sizeof torn / 2);
    EXPECT(!header_mismatch(torn, h, h.file_bytes).empty());
    EXPECT(file_name(0x1234, false) == "experts.qgrp" && file_name(0x1234, true) == "experts-0000000000001234.qgrp");
    for (const char* n : {"experts-00.safetensors", "experts-01.safetensors", "blob-01", "model.safetensors"}) unlink((d + "/" + n).c_str());
    rmdir(d.c_str());
}

// ---- the reader pool with fake syscalls
// (issue #155) the hooks run on the pool's threads: the fault budgets are atomics, taken one at a time by take() (a
// plain int lost decrements across the 3 threads: retried != 3 now and then, TSan: data race in fake_pread)
static std::atomic<int> g_short{0}, g_eintr{0}, g_fail_fd{-1}, g_fail_left{0}, g_corrupt_left{0};
// one unit of a budget: the value before (> 0: taken), 0 when spent
static int take(std::atomic<int>& b) {
    int v = b.load(std::memory_order_relaxed);
    while (v > 0 && !b.compare_exchange_weak(v, v - 1, std::memory_order_relaxed)) {}
    return v > 0 ? v : 0;
}
static ssize_t fake_pread(int fd, void* buf, size_t n, off_t off) {
    if (fd == g_fail_fd.load() && take(g_fail_left)) { errno = EIO; return -1; }
    if (take(g_eintr) % 2) { errno = EINTR; return -1; }
    size_t m = n;
    if (n > 4096 && take(g_short)) m = 4096;  // (short read)
    const ssize_t r = pread(fd, buf, m, off);
    if (r > 0 && take(g_corrupt_left)) static_cast<char*>(buf)[0] ^= 1;
    return r;
}
static ssize_t fake_pwrite(int fd, const void* buf, size_t n, off_t off) {
    if (n > 4096 && take(g_short)) n = 4096;
    return pwrite(fd, buf, n, off);
}
static void pool_tests() {
    const std::string d = tmpdir(), p = d + "/f.bin";
    const size_t gb = 8192, ng = 16;
    std::vector<char> data(gb * ng);
    for (size_t i = 0; i < data.size(); i++) data[i] = (char)(i * 31 + 3);
    put(p, data);
    std::vector<uint64_t> sums(ng);
    for (size_t g = 0; g < ng; g++) sums[g] = grp_sum(data.data() + g * gb, gb);
    const int fd = open(p.c_str(), O_RDWR), fdb = open(p.c_str(), O_RDONLY);
    {
        DtPool pool(3, fd, fdb, p);
        pool.set_io(&fake_pread, &fake_pwrite, 0);
        std::vector<std::vector<char>> bufs(ng, std::vector<char>(gb));
        auto ops_all = [&](bool chk) {
            std::vector<DtPool::Op> ops;
            for (size_t g = 0; g < ng; g++) {
                DtPool::Op o{bufs[g].data(), g * gb, gb, false};
                if (chk) o.sums = &sums[g], o.gb = gb;
                ops.push_back(o);
            }
            return ops;
        };
        // short reads and EINTR: every byte right, no retry counted
        g_short = 40;
        g_eintr = 30;
        std::vector<DtPool::Op> ops = ops_all(true);
        EXPECT(pool.run(ops));
        for (size_t g = 0; g < ng; g++) EXPECT(ops[g].res == 0 && memcmp(bufs[g].data(), data.data() + g * gb, gb) == 0);
        EXPECT(pool.retried.load() == 0 && pool.bytes.load() == (long long)(gb * ng));
        // the first descriptor fails a few times: the buffered one serves (retried)
        g_short = g_eintr = 0;
        g_fail_fd = fd;
        g_fail_left = 3;
        ops = ops_all(false);
        EXPECT(pool.run(ops));
        EXPECT(pool.retried.load() == 3 && pool.failed.load() == 0);
        // every descriptor fails for one op: that op alone reports an I/O error, the others are read
        g_fail_fd = -1;
        const int bad = open(p.c_str(), O_RDONLY);
        close(bad);
        ops = ops_all(false);
        ops[5].off = (uint64_t)1 << 40;  // (past the end of the file: every try ends at end of file)
        EXPECT(!pool.run(ops));
        for (size_t g = 0; g < ng; g++) EXPECT(ops[g].res == (g == 5 ? 1 : 0));
        EXPECT(pool.failed.load() == 1 && pool.err().find("end of file") != std::string::npos);
        // a checksum mismatch on the first read: read again, then right
        g_corrupt_left = 1;
        ops = ops_all(true);
        EXPECT(pool.run(ops));
        EXPECT(pool.bad_sums.load() == 1);
        for (size_t g = 0; g < ng; g++) EXPECT(ops[g].res == 0 && memcmp(bufs[g].data(), data.data() + g * gb, gb) == 0);
        // a mismatch on every try: res 2 for that op (the stored checksum is wrong here)
        std::vector<uint64_t> wrong = sums;
        wrong[3] ^= 1;
        ops = ops_all(true);
        ops[3].sums = &wrong[3];
        EXPECT(!pool.run(ops));
        EXPECT(ops[3].res == 2 && ops[2].res == 0 && ops[4].res == 0);
        // writes (short writes continued); a read of what was written
        std::vector<char> w(gb * 2, 'x');
        g_short = 5;
        std::vector<DtPool::Op> wo = {{w.data(), gb * 2, gb * 2, true}};
        EXPECT(pool.run(wo) && wo[0].res == 0);
        std::vector<char> r(gb * 2);
        EXPECT(pread(fdb, r.data(), r.size(), gb * 2) == (ssize_t)r.size() && r == w);
        // an empty batch
        std::vector<DtPool::Op> none;
        EXPECT(pool.run(none));
    }
    close(fd);
    close(fdb);
    unlink(p.c_str());
    rmdir(d.c_str());
}

// ---- the gate's host side: 2 layers x 3 experts (ne1) x 2 groups, every group cold; slots of 2 per slab
static void gate_tests() {
    ColdMap m;
    m.ne1 = 3;
    m.ngrp = 2;
    const int nk = 6, nci = 12;
    for (int ci = 0; ci < nci; ci++) {
        m.ci_key.push_back(ci / 2);
        m.ci_g.push_back(ci % 2);
        m.ci_j.push_back(ci % 6);
    }
    for (int k = 0; k < nk; k++) m.key_ci0.push_back(2 * k), m.key_nci.push_back(2);
    m.lay_coff = {0, 6};
    m.lay_nc = {6, 6};
    EXPECT(m.layer_of(0) == 0 && m.layer_of(5) == 0 && m.layer_of(6) == 1 && m.layer_of(11) == 1);
    auto addr = [](int ci, int s) { return (uint64_t)0x100000 * (s + 1) + (uint64_t)(ci % 2) * 0x1000; };  // (slot s, group g)
    auto poison = [](int ci) { return (uint64_t)0xDEAD0000 + (uint64_t)(ci % 2) * 0x1000; };
    std::vector<uint64_t> mirror(nci);
    std::vector<unsigned long long> pbuf(3 * 64), ans(16);
    for (int ci = 0; ci < nci; ci++) mirror[ci] = absent_of(m.ci_j[ci]);
    RamTier t(2);
    t.set_keys(nk);
    t.add_slab();
    t.add_slab();  // 4 slots
    unsigned stamp = 0;
    // gate of layer 0: misses on ci 0, 1 (key 0), 3 (key 1), 4 (key 2): three reads (one per expert), no eviction
    {
        Patches p{pbuf.data(), 64};
        GateWork w;
        const int miss[] = {0, 1, 3, 4};
        EXPECT(gate_begin(t, m, ++stamp, 0, miss, 4, mirror.data(), p, addr, w));
        EXPECT(w.need.size() == 3);
        EXPECT(gate_place(t, m, stamp, mirror.data(), p, addr, w));
        EXPECT(w.need.empty() && w.rd.size() == 3 && w.evicted == 0);
        std::vector<char> ok(3, 1);
        std::vector<int> failed;
        const bool left = gate_end(t, m, w, ok, true, miss, mirror.data(), p, addr, poison, ans.data(), &failed);
        EXPECT(!left && failed.empty());
        for (int i = 0; i < 4; i++) {
            const int s = t.slot_of(m.ci_key[miss[i]]);
            EXPECT(s >= 0 && ans[i] == addr(miss[i], s) && mirror[miss[i]] == (addr(miss[i], s) | 1));
        }
        // ci 5 (expert 2's group 1) was read with its expert: the mirror points to the slot too, a patch for it went out
        EXPECT(mirror[5] == (addr(5, t.slot_of(2)) | 1));
        EXPECT(p.n == 6);  // (one absent -> slot patch per group of the three experts)
        for (int i = 0; i < p.n; i++) EXPECT(is_absent(pbuf[3 * i + 1]) && !is_absent(pbuf[3 * i + 2]));
    }
    // gate of layer 1, all 3 experts missed with 1 free slot: layer 0's LRU experts go (layer 1 has none in RAM); a pinned one stays
    {
        t.pin(t.slot_of(0));  // (an expert-cache copy out of key 0's slot is in flight)
        Patches p{pbuf.data(), 64};
        GateWork w;
        const int miss[] = {6, 8, 10};
        EXPECT(gate_begin(t, m, ++stamp, 1, miss, 3, mirror.data(), p, addr, w));
        EXPECT(gate_place(t, m, stamp, mirror.data(), p, addr, w));
        EXPECT(w.rd.size() == 3 && w.need.empty() && w.evicted == 2);
        EXPECT(t.slot_of(0) >= 0 && t.slot_of(1) < 0 && t.slot_of(2) < 0);  // (key 0 pinned: kept; 1 and 2 evicted)
        for (int ci : {2, 3, 4, 5}) EXPECT(is_absent(mirror[ci]));         // (their entries absent again)
        int ev_patches = 0;
        for (int i = 0; i < p.n; i++) ev_patches += is_absent(pbuf[3 * i + 2]);
        EXPECT(ev_patches == 4);
        // one read fails: its slot is free again, its miss gets the poison group, the entry stays absent
        std::vector<char> ok = {1, 0, 1};
        std::vector<int> failed;
        gate_end(t, m, w, ok, true, miss, mirror.data(), p, addr, poison, ans.data(), &failed);
        EXPECT(failed.size() == 1 && failed[0] == w.rd[1].first);
        const int fk = w.rd[1].first;
        EXPECT(t.slot_of(fk) < 0 && t.state(w.rd[1].second) == RamTier::kFree);
        for (int i = 0; i < 3; i++)
            if (m.ci_key[miss[i]] == fk) EXPECT(ans[i] == poison(miss[i]) && is_absent(mirror[miss[i]]));
            else EXPECT(ans[i] == addr(miss[i], t.slot_of(m.ci_key[miss[i]])));
        t.unpin(t.slot_of(0));
    }
    // no slot at all: every slot protected or pinned -> the misses wait in need, then the poison (nothing aborts)
    {
        for (int s = 0; s < t.slots(); s++)
            if (t.state(s) == RamTier::kRes) t.pin(s);
        Patches p{pbuf.data(), 64};
        GateWork w;
        const int miss[] = {2};
        int free_slots = 0;
        for (int s = 0; s < t.slots(); s++) free_slots += t.state(s) == RamTier::kFree;
        EXPECT(gate_begin(t, m, ++stamp, 0, miss, 1, mirror.data(), p, addr, w));
        EXPECT(gate_place(t, m, stamp, mirror.data(), p, addr, w));
        EXPECT((int)w.rd.size() == std::min(1, free_slots));
        if (free_slots == 0) {
            std::vector<char> ok;
            gate_end(t, m, w, ok, true, miss, mirror.data(), p, addr, poison, ans.data(), nullptr);
            EXPECT(ans[0] == poison(2));
        }
        for (int s = 0; s < t.slots(); s++)
            while (t.pins(s)) t.unpin(s);
        EXPECT(t.pinned_slots() == 0);
    }
    // retiring: a pending shrink evicts the retiring residents at the next gate, except pinned and this layer's; the patch
    // budget keeps room for the misses (5 patches: an eviction (2) + the room kept for one more miss (2 x 2 x 1) does not fit)
    {
        RamTier r(2);
        r.set_keys(nk);
        r.add_slab();
        r.add_slab();
        for (int ci = 0; ci < nci; ci++) mirror[ci] = absent_of(m.ci_j[ci]);
        for (int k : {0, 1, 3, 4}) {  // layer 0 experts 0, 1 in slab 0; layer 1 experts 0, 1 in slab 1
            int ev;
            const int s = r.take(++stamp, &ev);
            r.load(s, k);
            r.loaded(s, true);
            for (int ci = m.key_ci0[k]; ci < m.key_ci0[k] + 2; ci++) mirror[ci] = addr(ci, s) | 1;
        }
        EXPECT(r.retire_to(2) == 2);  // (slab 1 = keys 3, 4 = layer 1)
        Patches small{pbuf.data(), 5};
        GateWork w;
        EXPECT(gate_begin(r, m, ++stamp, 0, nullptr, 0, mirror.data(), small, addr, w));
        EXPECT(w.evicted == 0 && small.n == 0);  // (no room: next gate)
        Patches p{pbuf.data(), 64};
        r.pin(r.slot_of(4));
        EXPECT(gate_begin(r, m, ++stamp, 1, nullptr, 0, mirror.data(), p, addr, w));  // (layer 1's own: protected)
        EXPECT(w.evicted == 0);
        EXPECT(gate_begin(r, m, ++stamp, 0, nullptr, 0, mirror.data(), p, addr, w));
        EXPECT(w.evicted == 1 && r.slot_of(3) < 0 && r.slot_of(4) >= 0);  // (key 4 pinned)
        std::vector<char> ok;
        EXPECT(gate_end(r, m, w, ok, true, nullptr, mirror.data(), p, addr, poison, ans.data(), nullptr));  // (still one to go)
        EXPECT(r.releasable_slabs() == 0);
        r.unpin(r.slot_of(4));
        // the idle path: no gate, everything that is not pinned leaves; then the slab is released
        Patches ip{pbuf.data(), 64};
        bool iok = false;
        EXPECT(idle_evict(r, m, ++stamp, mirror.data(), ip, addr, &iok) == 1 && iok && ip.n == 2);
        EXPECT(is_absent(mirror[8]) && is_absent(mirror[9]) && r.releasable_slabs() == 1);
        // the patch buffer full for an eviction: reported, never dropped (review L3)
        RamTier q(2);
        q.set_keys(nk);
        q.add_slab();
        int ev;
        const int s = q.take(1, &ev);
        q.load(s, 5);
        q.loaded(s, true);
        q.retire_to(0);
        Patches one{pbuf.data(), 1};
        EXPECT(!evict_key(m, 5, s, mirror.data(), one, addr));
    }
}

// [disk-tier-r4] the reads ahead: free-only slots, LRU eviction into the reserve, the hint queue's rules, one read on the caller
static void hint_tests() {
    {
        RamTier r(4);
        r.set_keys(64);
        r.add_slab();
        r.add_slab();
        EXPECT(r.free_slots() == 8 && r.take_free() == 0);
        for (int k = 0; k < 8; k++) {
            const int s = r.take_free();
            EXPECT(s == k);
            r.load(s, k);
            r.loaded(s, k != 7);  // (key 7 enters at the cold end: an ahead read)
        }
        EXPECT(r.take_free() == -1 && r.free_slots() == 0);
        int ev = -1;
        // the LRU end: key 7 (cold end), then 0 (the first MRU insert); protected / pinned / retiring ones stay
        r.protect(r.slot_of(7), 5);
        r.pin(r.slot_of(0));
        int s = r.evict_lru(5, &ev);
        EXPECT(ev == 1 && s == 1 && r.slot_of(1) == -1 && r.free_slots() == 1 && r.take_free() == 1);
        r.retire_to(4);  // (slots 4..7 retire)
        EXPECT(r.free_slots() == 1);
        s = r.evict_lru(5, &ev);
        EXPECT(ev == 2 && s == 2);
        r.unpin(r.slot_of(0));
        s = r.evict_lru(5, &ev);
        EXPECT(ev == 0 && s == 0 && r.free_slots() == 3);
        // nothing left that may go: slot 3 holds key 3, slots 4..7 retire (7 protected)
        s = r.evict_lru(5, &ev);
        EXPECT(ev == 3 && s == 3);
        s = r.evict_lru(5, &ev);
        EXPECT(s == -1 && ev == -1);
        // a retiring slot is never handed out free
        r.evict(4);
        EXPECT(r.free_slots() == 4 && r.take_free() == 0);
    }
    {
        HintQueue q;
        q.set_slots(8);
        q.push(10, 0, 3, 0);
        q.push(11, 1, 3, 0);
        q.push(12, 2, 4, 1);
        EXPECT(q.has_poppable() && q.state(0) == HintQueue::kQueued && q.queued() == 3);
        HintQueue::Op o{};
        EXPECT(q.pop(&o) && o.key == 10 && o.slot == 0 && q.state(0) == HintQueue::kReading && q.reading() == 1);
        // a gate takes slot 1 over before a reader starts it
        HintQueue::Op so{};
        EXPECT(q.steal(1, &so) && so.key == 11 && q.state(1) == HintQueue::kNone && !q.steal(1));
        EXPECT(!q.steal(0));  // (being read: the gate waits for it)
        // a failed read is kept for the gate, not popped again
        q.done(o, false);
        EXPECT(q.state(0) == HintQueue::kFailed && q.reading() == 0);
        EXPECT(q.pop(&o) && o.key == 12 && q.state(2) == HintQueue::kReading);
        EXPECT(!q.has_poppable() && !q.pop(&o));
        q.done(o, true);
        EXPECT(q.state(2) == HintQueue::kNone);
        EXPECT(q.steal(0, &so) && so.key == 10 && q.queued() == 0);
        // drops: layers <= the gate's leave, later ones stay
        q.push(20, 3, 5, 0);
        q.push(21, 4, 6, 0);
        q.push(22, 5, 7, 1);
        const std::vector<HintQueue::Op> dr = q.drop_upto(6);
        EXPECT(dr.size() == 2 && dr[0].key == 20 && dr[1].key == 21 && q.state(3) == HintQueue::kNone && q.state(5) == HintQueue::kQueued);
        EXPECT(q.drop_all().size() == 1 && q.queued() == 0);
    }
    {  // read_one: the pool's read on the calling thread, checksums checked
        const std::string d = tmpdir(), p = d + "/h.bin";
        const size_t gb = 8192;
        std::vector<char> data(gb * 2);
        for (size_t i = 0; i < data.size(); i++) data[i] = (char)(i * 7 + 1);
        put(p, data);
        const uint64_t sums[2] = {grp_sum(data.data(), gb), grp_sum(data.data() + gb, gb)};
        const int fd = open(p.c_str(), O_RDONLY);
        DtPool pool(1, fd, -1, p);
        std::vector<char> buf(gb * 2);
        DtPool::Op op{buf.data(), 0, gb * 2, false};
        op.sums = sums;
        op.gb = gb;
        EXPECT(pool.read_one(op) == 0 && op.res == 0 && memcmp(buf.data(), data.data(), gb * 2) == 0);
        const uint64_t bad[2] = {sums[0], sums[1] ^ 1};
        op.sums = bad;
        EXPECT(pool.read_one(op) == 2 && pool.failed.load() == 1);
        close(fd);
        unlink(p.c_str());
        rmdir(d.c_str());
    }
}

// [disk-tier-r45fix] (review M4) the free-slot set and the retiring count against a brute-force scan
static void freeset_tests() {
    RamTier t(4);
    t.set_keys(400);
    std::mt19937 rng(7);
    unsigned stamp = 1;
    std::vector<int> held;  // resident slots
    auto brute_free = [&] {
        int n = 0, lo = -1;
        for (int s = 0; s < t.slots(); s++)
            if (t.state(s) == RamTier::kFree && !t.retiring(s)) { n++; if (lo < 0) lo = s; }
        return std::make_pair(n, lo);
    };
    auto brute_ret = [&] { int n = 0; for (int s = 0; s < t.slots(); s++) n += t.retiring(s); return n; };
    bool same = true;
    int key = 0;
    for (int it = 0; it < 4000; it++) {
        const int op = (int)(rng() % 9);
        if (op == 0 && t.slabs() < 12) t.add_slab();
        else if (op <= 3 && key < 400) {  // load + loaded (take: free first, else LRU)
            int ev = -1;
            const int s = t.take(++stamp, &ev);
            if (s >= 0 && t.slot_of(key) < 0) { t.load(s, key++); t.loaded(s, rng() & 1); }
        } else if (op == 4) {  // evict one LRU
            int ev = -1;
            t.evict_lru(++stamp, &ev);
        } else if (op == 5) {  // a read fails: unload
            const int s = t.take_free();
            if (s >= 0 && key < 400) { t.load(s, key++); t.unload(s); }
        } else if (op == 6 && t.slabs() > 2) {
            t.retire_to(t.slots() - 4 * (1 + (int)(rng() % 2)));
        } else if (op == 7) {
            for (int s : t.evictable_retiring(++stamp)) t.evict(s);
            const int r = t.releasable_slabs();
            if (r > 0 && (rng() & 1)) t.release_slabs(r);
        } else if (op == 8 && (rng() % 4) == 0) {
            t.unretire_all();
        }
        const auto bf = brute_free();
        same &= t.free_slots() == bf.first && t.take_free() == bf.second && t.retiring_slots() == brute_ret() &&
                t.capacity() == t.slots() - brute_ret();
    }
    EXPECT(same);
}

// the gate's use of the hint queue with the tier (src/models/qfn/tier_disk_hint.h ahead_*)
static void ahead_tests() {
    ColdMap m;
    m.ne1 = 4;  // 3 routed experts + the shared one, 2 layers, 1 group each
    m.ngrp = 1;
    for (int ci = 0; ci < 8; ci++) m.ci_key.push_back(ci), m.ci_g.push_back(0), m.ci_j.push_back(ci % 4);
    for (int k = 0; k < 8; k++) m.key_ci0.push_back(k), m.key_nci.push_back(1);
    m.lay_coff = {0, 4};
    m.lay_nc = {4, 4};
    auto addr = [](int ci, int s) { return (uint64_t)0x100000 * (s + 1) + (uint64_t)ci * 0; };
    std::vector<uint64_t> mirror(8);
    for (int ci = 0; ci < 8; ci++) mirror[ci] = absent_of(m.ci_j[ci]);
    std::vector<unsigned long long> pbuf(3 * 64);
    RamTier t(2);
    t.set_keys(8);
    t.add_slab();
    t.add_slab();  // 4 slots
    HintQueue q;
    q.set_slots(4);
    std::vector<char> ahead_of(8, 0);
    AheadCount c[2];
    // prefill ahead of layer 1 from a gate of layer 0: its 4 experts queued (4 free slots), file order, kind 1
    {
        Patches p{pbuf.data(), 64};
        int ev = 0, nq = 0;
        EXPECT(ahead_queue_layer(t, q, m, 1, mirror.data(), p, addr, 1, c[1], &ev, &nq));
        EXPECT(nq == 4 && ev == 0 && c[1].named == 4 && c[1].queued == 4 && q.queued() == 4 && t.free_slots() == 0);
        // again: everything already has a slot: nothing named
        int nq2 = 0;
        EXPECT(ahead_queue_layer(t, q, m, 1, mirror.data(), p, addr, 1, c[1], &ev, &nq2) && nq2 == 0 && c[1].named == 4);
    }
    // a reader takes key 4 (reading), finishes key 5 (resident, ahead_of = 2), key 6 fails; key 7 stays queued
    HintQueue::Op o4, o5, o6;
    EXPECT(q.pop(&o4) && o4.key == 4 && q.pop(&o5) && o5.key == 5 && q.pop(&o6) && o6.key == 6);
    t.loaded(o5.slot, false);
    ahead_of[5] = 2;
    q.done(o5, true);
    q.done(o6, false);
    // the gate of layer 1 misses all 4: 5 used (hit), 4 waited for, 6 (failed) and 7 (queued) taken over by the gate
    {
        GateWork w;
        w.mk = {4, 5, 6, 7, 5};
        std::vector<int> waits;
        AheadCount g[2];
        ahead_misses(t, q, w, ahead_of, 1, g, &waits);
        EXPECT(g[1].hit == 1 && ahead_of[5] == 0 && g[1].stolen == 2 && w.rd.size() == 2);
        EXPECT(waits.size() == 1 && waits[0] == o4.slot);
        EXPECT(q.state(t.slot_of(6)) == HintQueue::kNone && q.state(t.slot_of(7)) == HintQueue::kNone);
        // the read of 4 fails while the gate waits: taken over after the wait
        q.done(o4, false);
        ahead_after_wait(t, q, w, waits, ahead_of, 1, g);
        EXPECT(g[1].stolen == 3 && w.rd.size() == 3 && w.rd.back().first == 4 && q.queued() == 0);
        // a read that finished during the wait counts as waited for
        GateWork w2;
        t.loaded(t.slot_of(4), false);
        ahead_of[4] = 2;
        ahead_after_wait(t, q, w2, waits, ahead_of, 0, g);
        EXPECT(g[1].wait == 1 && ahead_of[4] == 0 && w2.rd.empty());
    }
    // drops: queued reads of layers <= the gate's free their slots; later layers stay
    {
        RamTier r(4);
        r.set_keys(8);
        r.add_slab();
        HintQueue h;
        h.set_slots(4);
        r.load(0, 1), h.push(1, 0, 0, 0);
        r.load(1, 5), h.push(5, 1, 1, 1);
        AheadCount d[2];
        ahead_drop(r, h, 0, d);
        EXPECT(d[0].drop == 1 && d[1].drop == 0 && r.state(0) == RamTier::kFree && r.slot_of(1) < 0 && r.slot_of(5) == 1 && h.queued() == 1);
    }
    // the lookahead reserve: LRU experts evicted (patches out) until `reserve` slots are free; this stamp's stay
    {
        RamTier r(4);
        r.set_keys(8);
        r.add_slab();
        for (int k = 0; k < 4; k++) { r.load(k, k); r.loaded(k, true); mirror[k] = addr(k, k) | 1; }
        r.protect(r.slot_of(0), 9);
        Patches p{pbuf.data(), 64};
        int ev = 0;
        EXPECT(ahead_reserve(r, m, 9, mirror.data(), p, addr, 2, &ev));
        EXPECT(ev == 2 && r.free_slots() == 2 && r.slot_of(0) >= 0 && r.slot_of(1) < 0 && r.slot_of(2) < 0 && p.n == 2);
        EXPECT(is_absent(mirror[1]) && is_absent(mirror[2]) && !is_absent(mirror[3]));
        // the patch budget near its end: no eviction
        Patches tiny{pbuf.data(), 1};
        int ev2 = 0;
        EXPECT(ahead_reserve(r, m, 9, mirror.data(), tiny, addr, 4, &ev2) && ev2 == 0);
        // next-layer queue with no free slot: LRU evicted for it, a group in the VRAM cache (mirror not absent) needs no read
        for (int ci = 0; ci < 8; ci++) mirror[ci] = r.slot_of(ci) >= 0 ? addr(ci, r.slot_of(ci)) | 1 : absent_of(m.ci_j[ci]);
        r.load(r.take_free(), 6), r.loaded(r.slot_of(6), true), mirror[6] = addr(6, r.slot_of(6)) | 1;
        r.load(r.take_free(), 7), r.loaded(r.slot_of(7), true), mirror[7] = addr(7, r.slot_of(7)) | 1;
        mirror[1] = 0x7000;  // (key 1: its group in the VRAM cache)
        HintQueue h;
        h.set_slots(4);
        AheadCount a;
        int nq = 0, ev3 = 0;
        Patches p2{pbuf.data(), 64};
        EXPECT(ahead_queue_layer(r, h, m, 2, mirror.data(), p2, addr, 0, a, &ev3, &nq));
        // (key 2 named and read into the slot of the LRU expert, key 0, evicted for it: stamp 2 does not protect it)
        EXPECT(a.named == 1 && nq == 1 && ev3 == 1 && r.slot_of(2) >= 0 && r.state(r.slot_of(2)) == RamTier::kLoad && r.slot_of(1) < 0);
        EXPECT(r.slot_of(0) < 0 && is_absent(mirror[0]) && h.queued() == 1 && p2.n == 1);
    }
}

// the staging state machine (src/models/qfn/tier_disk_stage.h)
static void stage_tests() {
    ColdMap m;
    m.ne1 = 5;
    m.ngrp = 1;
    for (int ci = 0; ci < 5; ci++) m.ci_key.push_back(ci), m.ci_g.push_back(0), m.ci_j.push_back(ci);
    for (int k = 0; k < 5; k++) m.key_ci0.push_back(k), m.key_nci.push_back(1);
    m.lay_coff = {0};
    m.lay_nc = {5};
    auto addr = [](int ci, int s) { return (uint64_t)0x100000 * (s + 1) + (uint64_t)ci * 0; };
    auto poison = [](int) { return (uint64_t)0xDEAD0000; };
    const std::vector<int> plan = {0, 1, 2, 3, 4};
    // keys 0 resident, 1 queued ahead (kind 1, layer 7), 2 / 3 need a slot, only one free slot: 3 is not staged (M1);
    // 4 not predicted
    RamTier t(4);
    t.set_keys(5);
    t.add_slab();
    HintQueue q;
    q.set_slots(4);
    t.load(0, 0), t.loaded(0, true);
    t.load(1, 1), q.push(1, 1, 7, 1);
    std::vector<char> pred = {1, 1, 1, 1, 0};
    StageReq r;
    r.begin(0);
    long long skipped = 0, nostage = 0;
    r.choose(m, 0, plan, pred, &skipped);
    EXPECT(skipped == 1 && r.keys.size() == 4);
    int given = 0;
    const int nq = r.start(t, q, [&] { return given++ == 0 ? t.take_free() : -1; }, &nostage);
    EXPECT(nq == 2 && nostage == 1 && r.keys.size() == 3 && r.slots.size() == 3 && r.state == 2);
    EXPECT(t.pins(0) == 1 && t.pins(1) == 1 && q.queued() == 2);
    // the queued ahead read became this request's (layer 0 now: a gate of layer 0 drops it, not one of layer 6)
    HintQueue::Op o;
    std::vector<int> failed;
    bool rq = false;
    EXPECT(!r.poll(t, q, &failed, &rq));  // (reads queued: no reader yet: H1, the request cannot complete without one)
    EXPECT(q.pop(&o) && o.key == 1 && o.layer == 0);
    t.loaded(o.slot, false);
    q.done(o, true);
    EXPECT(!r.poll(t, q, &failed, &rq));
    // key 2's read fails kTries + 1 times: re-queued kTries times (per op), then its slot is freed and it is reported
    for (int i = 0; i <= StageReq::kTries; i++) {
        EXPECT(q.pop(&o) && o.key == 2);
        q.done(o, false);
        const bool fin = r.poll(t, q, &failed, &rq);
        EXPECT(fin == (i == StageReq::kTries) && rq == (i < StageReq::kTries));
    }
    EXPECT(failed.size() == 1 && failed[0] == 2 && t.slot_of(2) < 0 && r.slots.size() == 2);
    // the answers: 0 resident, 1 read, 2 failed -> poison, 3 no slot -> not staged (0), 4 not predicted -> 0
    std::vector<unsigned long long> ans(5);
    EXPECT(r.answer(t, m, 0, plan, addr, poison, ans.data()) == 5);
    EXPECT((ans[0] & 0xFFFFFFFFFFFFull) == addr(0, t.slot_of(0)) && (ans[1] & 0xFFFFFFFFFFFFull) == addr(1, t.slot_of(1)));
    EXPECT((ans[2] & 0xFFFFFFFFFFFFull) == 0xDEAD0000 && (ans[3] & 0xFFFFFFFFFFFFull) == 0 && (ans[4] & 0xFFFFFFFFFFFFull) == 0);
    for (int j = 0; j < 5; j++) EXPECT((int)(ans[j] >> 48) == j);
    // a transient failure: the second try succeeds, nothing reported
    StageReq r2;
    r2.begin(0);
    RamTier t2(4);
    t2.set_keys(5);
    t2.add_slab();
    HintQueue q2;
    q2.set_slots(4);
    std::vector<char> all(5, 1);
    r2.choose(m, 0, {3}, all, &skipped);
    r2.start(t2, q2, [&] { return t2.take_free(); }, &nostage);
    EXPECT(q2.pop(&o));
    q2.done(o, false);
    std::vector<int> f2;
    EXPECT(!r2.poll(t2, q2, &f2, &rq) && rq);
    EXPECT(q2.pop(&o));
    t2.loaded(o.slot, false);
    q2.done(o, true);
    EXPECT(r2.poll(t2, q2, &f2, &rq) && f2.empty());
}

// the cold-list fix (src/models/qfn/tier_disk_groups.h): an INT8 shared expert's records never enter the cold list, also with no resident group
static void cold_tests() {
    const int ne = 3, ng = 2;
    // every routed group cold (nl = 0), shared expert INT8: its marker 0 is >= nl but it is not a cold group
    qe_cold::Lists a = qe_cold::build(ne, ng, true, [](int) { return true; }, [&](int k) { return k < ne * ng; });
    EXPECT(a.nl == 0 && a.nh == 6 && a.cgk.size() == 6);
    for (int k : a.cgk) EXPECT(k < ne * ng);
    EXPECT(a.gm[ne * ng] == 0 && a.gm[ne * ng + 1] == 0);
    for (int k = 0; k < ne * ng; k++) EXPECT(a.gm[k] == k);  // (nl + index)
    // some resident: cold indexes follow them
    qe_cold::Lists b = qe_cold::build(ne, ng, true, [](int) { return true; }, [&](int k) { return k >= 2 && k < ne * ng; });
    EXPECT(b.nl == 2 && b.nh == 4 && b.cgk == std::vector<int>({2, 3, 4, 5}) && b.cexp == std::vector<int>({1, 1, 2, 2}));
    // no INT8 shared expert: its groups are ordinary (resident here)
    qe_cold::Lists c = qe_cold::build(ne, ng, false, [](int) { return true; }, [&](int k) { return k < ne * ng; });
    EXPECT(c.nl == 2 && c.nh == 6 && c.gm[ne * ng] == 0 && c.gm[ne * ng + 1] == 1 && c.cgk.size() == 6);
    // groups on another card: -1, not listed
    qe_cold::Lists d = qe_cold::build(ne, ng, true, [](int k) { return k % 2 == 0; }, [](int) { return true; });
    EXPECT(d.gm[1] == -1 && d.nh == 3 && d.cgk == std::vector<int>({0, 2, 4}));
}

// pool: reads that end at the end of the file (need), set_retry, err_one apart from err
static int g_eof_calls = 0;
static ssize_t eof_pread(int fd, void* b, size_t n, off_t o) {
    g_eof_calls++;
    if (o % 4096) { errno = EINVAL; return -1; }  // (an O_DIRECT descriptor at an unaligned offset)
    return ::pread(fd, b, n, o);
}
static void pool_eof_tests() {
    const std::string d = tmpdir(), p = d + "/e.bin";
    std::vector<char> data(4096 + 1000);
    for (size_t i = 0; i < data.size(); i++) data[i] = (char)(i * 3 + 5);
    put(p, data);
    const int fd = open(p.c_str(), O_RDONLY);
    DtPool pool(1, fd, -1, p);
    pool.set_io(&eof_pread, &fake_pwrite, 0);
    std::vector<char> buf(8192);
    DtPool::Op op{buf.data(), 4096, 4096, false};
    op.need = 900;  // (the last page: 1000 bytes in the file)
    EXPECT(pool.read_one(op) == 0 && memcmp(buf.data(), data.data() + 4096, 1000) == 0);
    op.need = 1001;  // (past the end of the file: fails, each try once, no backoff)
    pool.set_retry(2, 0);
    g_eof_calls = 0;
    EXPECT(pool.read_one(op) == 1 && g_eof_calls <= 4 && !pool.err_one().empty());
    EXPECT(pool.err().empty());  // (N1: a read_one error is not the batch error)
    std::vector<DtPool::Op> ops = {{buf.data(), 0, 4096, false}};
    EXPECT(pool.run(ops) && ops[0].res == 0);
    close(fd);
    unlink(p.c_str());
    rmdir(d.c_str());
}

int main() {
    file_tests();
    ram_tests();
    file_tests2();
    pool_tests();
    gate_tests();
    hint_tests();
    freeset_tests();
    ahead_tests();
    stage_tests();
    cold_tests();
    pool_eof_tests();
    if (fails) {
        fprintf(stderr, "disk_tier_ram_unit: %d failures\n", fails);
        return 1;
    }
    printf("disk_tier_ram_unit: all passed\n");
    return 0;
}
