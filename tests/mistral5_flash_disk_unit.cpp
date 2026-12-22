// CPU unit tests for m5_disk::DiskCache (.m5k atomic persistence, checksum validation,
// prefix matching, superseded prefix cleanup, LRU eviction, and .hy4k coexistence).
#undef NDEBUG
#include "kv_disk.h"
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>

namespace fs = std::filesystem;

static std::shared_ptr<const std::vector<uint8_t>> make_blob(size_t n, uint8_t seed) {
    auto v = std::make_shared<std::vector<uint8_t>>(n);
    for (size_t i = 0; i < n; i++) (*v)[i] = (uint8_t)((i * 131 + seed) & 0xff);
    return v;
}

int main() {
    const std::string dir = "/tmp/m5_disk_ut_" + std::to_string(getpid());
    fs::remove_all(dir);
    fs::create_directories(dir);

    // Plant an unrelated .hy4k file to verify coexistence
    {
        std::ofstream f(dir + "/other_model.hy4k", std::ios::binary);
        f << "HY4K0001dummy";
    }
    // Plant a stale .m5k.part file to verify startup cleanup
    {
        std::ofstream f(dir + "/stale.m5k.part", std::ios::binary);
        f << "partial";
    }

    const std::string fp = "m5seq1:g40:a13:m1:p1234:deadbeef00001111";

    // 1. Write two conversations, supersede prefix of conv A, flush, and reopen across "restart"
    {
        m5_disk::DiskCache dc;
        assert(dc.open_dir(dir, fp, /*budget_gb=*/0.05, /*reserve_gb=*/0.0, /*min_toks=*/4, /*max_ctx=*/1048576));
        assert(!fs::exists(dir + "/stale.m5k.part"));
        assert(fs::exists(dir + "/other_model.hy4k"));

        std::vector<int> a1 = {1, 2, 3, 4, 5};
        std::vector<int> a2 = {1, 2, 3, 4, 5, 6, 7, 8};
        std::vector<int> b1 = {10, 20, 30, 40, 50};
        auto ba1 = make_blob(64 * 1024, 1);
        auto ba2 = make_blob(96 * 1024, 2);
        auto bb1 = make_blob(80 * 1024, 3);

        assert(dc.enqueue(a1, ba1, true));
        assert(dc.flush(10.0));
        assert(dc.num_archives() == 1);

        // Superseding a1 with longer a2 should delete a1 on reap
        assert(dc.enqueue(a2, ba2, true));
        assert(dc.enqueue(b1, bb1, true));
        assert(dc.flush(10.0));
        assert(dc.num_archives() == 2);

        // Exclusive lock check: second DiskCache on same dir must refuse
        m5_disk::DiskCache dc2;
        assert(!dc2.open_dir(dir, fp, 0.05, 0.0, 4, 1048576));
        dc.stop(false);
    }

    // 2. Reopen (simulates container restart) and verify prefix match + bit-exact blob load
    {
        m5_disk::DiskCache dc;
        assert(dc.open_dir(dir, fp, 0.05, 0.0, 4, 1048576));
        assert(dc.num_archives() == 2);

        std::vector<int> q_a = {1, 2, 3, 4, 5, 6, 7, 8, 99, 100};
        auto [en, k] = dc.best_prefix(q_a.data(), (int)q_a.size());
        assert(en != nullptr && k == 8);
        std::vector<uint8_t> loaded;
        assert(dc.load_entry(en, loaded));
        auto expected = make_blob(96 * 1024, 2);
        assert(loaded == *expected);

        // Exact-length query: strict prefix (default) returns 0; allow_exact=true returns 8
        auto [en_eq, k_eq] = dc.best_prefix(q_a.data(), 8);
        assert(en_eq == nullptr && k_eq == 0);
        auto [en_ex, k_ex] = dc.best_prefix(q_a.data(), 8, true);
        assert(en_ex != nullptr && k_ex == 8);

        // Corrupt the b1 file on disk and verify load_entry rejects & deletes it
        std::vector<int> q_b = {10, 20, 30, 40, 50, 60};
        auto [enb, kb] = dc.best_prefix(q_b.data(), (int)q_b.size());
        assert(enb != nullptr && kb == 5);
        {
            std::fstream f(enb->path, std::ios::in | std::ios::out | std::ios::binary);
            f.seekp(-16, std::ios::end);
            char c = 0;
            f.read(&c, 1);
            c ^= 0x5A;
            f.seekp(-16, std::ios::end);
            f.write(&c, 1);
        }
        std::vector<uint8_t> bad_blob;
        assert(!dc.load_entry(enb, bad_blob));
        assert(dc.num_archives() == 1);
        dc.stop(false);
    }

    // 3. Verify LRU eviction when budget only fits 1 large entry (~300 KB)
    {
        m5_disk::DiskCache dc;
        assert(dc.open_dir(dir, fp, /*budget_gb=*/0.0003, /*reserve_gb=*/0.0, 4, 1048576));
        std::vector<int> c1 = {100, 101, 102, 103};
        std::vector<int> c2 = {200, 201, 202, 203};
        assert(dc.enqueue(c1, make_blob(180 * 1024, 7), true));
        assert(dc.flush(10.0));
        assert(dc.enqueue(c2, make_blob(180 * 1024, 8), true));
        assert(dc.flush(10.0));
        assert(dc.num_archives() == 1);
        std::vector<int> qc2 = {200, 201, 202, 203, 204};
        auto [en, k] = dc.best_prefix(qc2.data(), (int)qc2.size());
        assert(en != nullptr && k == 4);
        dc.stop(false);
    }

    assert(fs::exists(dir + "/other_model.hy4k"));
    fs::remove_all(dir);
    printf("ALL M5 DISK CACHE UNIT TESTS PASSED\n");
    return 0;
}
