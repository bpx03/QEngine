// Disk cache of the Glimmer engine (Sessions::disk_write / disk_restore in src/models/glimmer/capi_srv.cpp) over the mock
// engine, no GPU: write a complete host copy to QE_DISK_CACHE, read it back in a fresh Sessions, refuse it under another
// K/V window size, and keep the budget by dropping the oldest file.
#include "glimmer_store_mock.h"
#include <filesystem>
#include <unistd.h>

using namespace gl;
static int failed = 0;
static void res(const std::string& what, bool ok, const std::string& more = "") { printf("%-70s %s  %s\n", what.c_str(), ok ? "OK    " : "FAILED", more.c_str()), failed += !ok; }
static std::vector<int> text(int seed, int n) { std::mt19937 r(seed); std::vector<int> v(n); for (int& x : v) x = 10 + r() % 5000; return v; }
static std::vector<int> cat(std::vector<int> a, const std::vector<int>& b) { a.insert(a.end(), b.begin(), b.end()); return a; }
static Config config(int slots, int pages) { Config c; c.max_rows = 2048; c.slots = slots, c.pool_gb = pages; return c; }

struct Env {
    Engine e;
    Sessions s;
    Env(int slots, int pages, double host_gb) : e(config(slots, pages)), s(e, slots, (size_t)(host_gb * 1e9)) {
        M.bad = 0, M.dstale = M.dpos = M.rows = M.saves = 0, M.rnd.seed(5), JOBS.clear(), BLOCK_PAGES = 0;
        M.ids_of = [this](int slot) { for (auto& c : s.all()) if (c->slot == slot) return c->ids; throw std::runtime_error("ids_of"); };
    }
    int begin(const std::vector<int>& p, int sys) { return s.begin(p.data(), (int)p.size(), sys, {}, {}, 0); }
    int start(const std::vector<int>& p, int sys) { const int i = begin(p, sys); if (i < 0 || s.prefill(i, 1 << 30) != 1) return -1; s.first(i); return i; }
    std::vector<int> reply(int i, int n) { std::vector<int> t{s.running(i)->first}; while ((int)t.size() < n) { std::vector<std::vector<int>> o; s.step({i}, o); if (o[0].empty()) break; t.insert(t.end(), o[0].begin(), o[0].end()); } return t; }
    bool talk(const std::vector<int>& p, int sys, int n) { const int i = start(p, sys); if (i < 0) return false; reply(i, n), s.release(i); return true; }
    void archive_all() { while (s.save_some(64)) {} }   // qe_persist's loop
};

int main() {
    const std::filesystem::path dir = std::filesystem::temp_directory_path() / ("glimmer_disk_unit_" + std::to_string(getpid()));
    std::error_code ec; std::filesystem::remove_all(dir, ec);
    setenv("QE_DISK_CACHE", dir.c_str(), 1), setenv("QE_DISK_CACHE_GB", "200", 1);
    auto prompt = cat(text(1, 3000), text(2, 300));
    auto sys = 3000;
    std::vector<int> want_ids; int want_done = 0; size_t want_pages = 0, want_kept = 0;
    {
        Env v(4, 6000, 8);
        if (!v.talk(prompt, sys, 20)) res("talk", false);
        v.archive_all();
        const Conv& c = *v.s.all()[0];
        want_ids = c.ids, want_done = c.done, want_pages = c.pages.size(), want_kept = c.kept.size();
        const int written = v.s.spill();
        size_t n = 0, bytes = 0; v.s.disk_info(n, bytes);
        res("spill writes one complete host copy", written == 1 && n == 1 && bytes > 0, std::to_string(n) + " files, " + std::to_string(bytes) + " bytes");
        v.s.forget();   // drop: write-on-evict, same file
        v.s.disk_info(n, bytes);
        res("forget after spill keeps one file", n == 1, std::to_string(n) + " files");
    }
    {
        Env v(4, 6000, 8);
        const bool one = v.s.conversations() == 1;
        const Conv* c = one ? v.s.all()[0].get() : nullptr;
        res("restored conversation matches", one && c->ids == want_ids && c->done == want_done && c->pages.size() == want_pages && c->kept.size() == want_kept && c->slot < 0,
            one ? std::to_string(c->done) + " done, " + std::to_string(c->pages.size()) + " pages, " + std::to_string(c->kept.size()) + " kept" : "none");
        res("restored prompt reuses from the system point", one && v.s.probe(prompt.data(), (int)prompt.size(), {}) >= sys, std::to_string(v.s.probe(prompt.data(), (int)prompt.size(), {})) + " reused");
    }
    {
        WINDOW_UNITS = 192;   // another window size: the fingerprint differs, the file must be refused
        Env v(4, 6000, 8);
        res("stale file refused under another window size", v.s.conversations() == 0, std::to_string(v.s.conversations()) + " restored");
        WINDOW_UNITS = Engine::SLAB_UNITS;
    }
    {   // budget: 10 MB, each file is far larger, so the first file goes when the second lands
        std::filesystem::remove_all(dir, ec);
        setenv("QE_DISK_CACHE_GB", "0.01", 1);
        Env v(4, 6000, 8);
        v.talk(cat(text(3, 3000), text(4, 300)), 3000, 10), v.archive_all(), v.s.forget();
        v.talk(cat(text(5, 3000), text(6, 300)), 3000, 10), v.archive_all(), v.s.forget();
        size_t n = 0, bytes = 0; v.s.disk_info(n, bytes);
        res("budget keeps only the newest file", n == 1, std::to_string(n) + " files");
    }
    unsetenv("QE_DISK_CACHE"), unsetenv("QE_DISK_CACHE_GB");
    std::filesystem::remove_all(dir, ec);
    printf(failed ? "%d failed\n" : "all passed\n", failed);
    return failed != 0;
}
