// Disk cache of the Glimmer engine (Sessions::disk_write / disk_restore in src/models/glimmer/capi_srv.cpp) over the mock
// engine, no GPU: write a complete host copy to QE_DISK_CACHE, read it back in a fresh Sessions, refuse it under another
// K/V window size, and keep the budget by dropping the oldest file.
#include "glimmer_store_mock.h"
#include <chrono>
#include <fstream>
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
    Env(int slots, int pages, double host_gb, const char* model_dir = nullptr) : e(config(slots, pages)), s(e, slots, (size_t)(host_gb * 1e9), false, model_dir) {
        M.bad = 0, M.dstale = M.dpos = M.rows = M.saves = 0, M.rnd.seed(5), JOBS.clear(), BLOCK_PAGES = 0;
        M.ids_of = [this](int slot) { for (auto& c : s.all()) if (c->slot == slot) return c->ids; throw std::runtime_error("ids_of"); };
    }
    int begin(const std::vector<int>& p, int sys) { return s.begin(p.data(), (int)p.size(), sys, {}, {}, 0); }
    int start(const std::vector<int>& p, int sys) { const int i = begin(p, sys); if (i < 0 || s.prefill(i, 1 << 30) != 1) return -1; s.first(i); return i; }
    std::vector<int> reply(int i, int n) { std::vector<int> t{s.running(i)->first}; while ((int)t.size() < n) { std::vector<std::vector<int>> o; s.step({i}, o); if (o[0].empty()) break; t.insert(t.end(), o[0].begin(), o[0].end()); } return t; }
    bool talk(const std::vector<int>& p, int sys, int n) { const int i = start(p, sys); if (i < 0) return false; reply(i, n), s.release(i); return true; }
    void archive_all() { while (s.save_some(64)) {} }   // qe_persist's loop
};
static std::vector<std::filesystem::path> bin_files(const std::filesystem::path& dir) {
    std::vector<std::filesystem::path> out; std::error_code ec;
    for (const auto& e : std::filesystem::directory_iterator(dir, ec)) if (e.is_regular_file(ec) && e.path().extension() == ".bin") out.push_back(e.path());
    std::sort(out.begin(), out.end()); return out;
}
static void make_model(const std::filesystem::path& dir, size_t weight_bytes) {
    std::error_code ec; std::filesystem::remove_all(dir, ec); std::filesystem::create_directories(dir);
    std::ofstream w(dir / "model-00001-of-00004.safetensors", std::ios::binary);
    w << std::string(weight_bytes, 'x');
    std::ofstream c(dir / "config.json"); c << "{}";
}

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
    {   // fractional budgets are not truncated to whole GB before scaling
        setenv("QE_DISK_CACHE_GB", "0.01", 1);
        Env v(4, 6000, 8);
        res("fractional budget 0.01 GB is 10737418 bytes", v.s.disk_budget() == 10737418, std::to_string(v.s.disk_budget()) + " bytes");
        setenv("QE_DISK_CACHE_GB", "0.5", 1);
        Env w(4, 6000, 8);
        res("fractional budget 0.5 GB is 536870912 bytes", w.s.disk_budget() == 536870912, std::to_string(w.s.disk_budget()) + " bytes");
        setenv("QE_DISK_CACHE_GB", "200", 1);
    }
    {   // budget 0.5 GB fits two ~216 MB files but not three: only the oldest goes
        std::filesystem::remove_all(dir, ec);
        setenv("QE_DISK_CACHE_GB", "0.5", 1);
        std::vector<std::filesystem::path> written;
        for (int seed : {51, 52, 53}) {
            Env v(4, 6000, 8);
            v.talk(cat(text(seed, 3000), text(seed + 100, 300)), 3000, 10), v.archive_all(), v.s.forget();
            for (const auto& f : bin_files(dir)) if (std::find(written.begin(), written.end(), f) == written.end()) written.push_back(f);
        }
        const auto files = bin_files(dir);
        res("eviction keeps non-evicted files", files.size() == 2 && written.size() == 3 && std::find(files.begin(), files.end(), written[0]) == files.end() && std::find(files.begin(), files.end(), written[1]) != files.end() && std::find(files.begin(), files.end(), written[2]) != files.end(), std::to_string(files.size()) + " files");
        setenv("QE_DISK_CACHE_GB", "200", 1);
    }
    {   // branched/shared-page round trip: B shares its first 3000 tokens with A, full pages 0-5
        std::filesystem::remove_all(dir, ec);
        std::vector<int> snap_ids; std::vector<std::pair<int, int>> snap_pages; size_t snap_kept = 0;
        {
            Env v(4, 6000, 8);
            v.talk(cat(text(21, 3000), text(22, 300)), 3000, 20), v.archive_all();
            v.talk(cat(text(21, 3000), text(23, 300)), 3000, 10), v.archive_all();
            const Conv* b = nullptr; for (const auto& c : v.s.all()) if (c->ids.size() > 3000 && c->ids[3000] == text(23, 300)[0]) b = c.get();
            if (b) { snap_ids = b->ids; for (const auto& [i, p] : b->pages) snap_pages.push_back({i, p.n}); snap_kept = b->kept.size(); }
            v.s.spill();
        }
        {
            Env v(4, 6000, 8);
            const Conv* b = nullptr; for (const auto& c : v.s.all()) if (c->ids == snap_ids) b = c.get();
            bool pages_ok = b && b->pages.size() == snap_pages.size();
            if (pages_ok) for (const auto& [i, n] : snap_pages) { const auto q = b->pages.find(i); if (q == b->pages.end() || q->second.n != n) pages_ok = false; }
            bool full = pages_ok; for (int i = 0; i < 6 && full; i++) { const auto q = b->pages.find(i); full = q != b->pages.end() && q->second.n == 512; }
            res("branched/shared-page round trip", full && b->kept.size() == snap_kept, std::to_string(b ? b->pages.size() : 0) + " pages, " + std::to_string(b ? b->kept.size() : 0) + " kept");
        }
    }
    {   // multiple generations of one ids hash: restore loads one, a later drop prunes the other
        std::filesystem::remove_all(dir, ec);
        std::filesystem::path orig; int done = 0;
        {
            Env v(4, 6000, 8);
            v.talk(cat(text(31, 3000), text(32, 300)), 3000, 10), v.archive_all();
            done = v.s.all()[0]->done; v.s.forget();
            orig = bin_files(dir)[0];
        }
        const std::string stem = orig.stem().string(); const size_t cut = stem.rfind('_');
        const auto dup = dir / (stem.substr(0, cut) + "_" + std::to_string(done + 1000) + ".bin");
        std::filesystem::copy_file(orig, dup);
        {
            Env v(4, 6000, 8);
            res("multiple generations deduped on restore", v.s.conversations() == 1, std::to_string(v.s.conversations()) + " restored");
            res("restore pruned the superseded generation", bin_files(dir).size() == 1 && bin_files(dir)[0] == dup, std::to_string(bin_files(dir).size()) + " files: " + (bin_files(dir).empty() ? "none" : bin_files(dir)[0].filename().string()) + " want " + dup.filename().string());
            v.s.forget();
            res("drop never deletes the restore-loaded file", bin_files(dir).size() == 1 && bin_files(dir)[0] == dup, std::to_string(bin_files(dir).size()) + " files");
        }
        {   // invalid newest must not win the generation contest (T008C): valid older loads, corrupt kept aside
            std::filesystem::remove_all(dir, ec);
            { Env v(4, 6000, 8); v.talk(cat(text(31, 3000), text(32, 300)), 3000, 10); v.archive_all(); v.s.forget(); }
            const auto orig2 = bin_files(dir)[0];
            const std::string stem2 = orig2.stem().string(); const size_t cut2 = stem2.rfind('_');
            const auto bad = dir / (stem2.substr(0, cut2) + "_999999.bin");
            std::ofstream bf(bad, std::ios::binary); bf << "GARBAGE-not-a-glimmer-file"; bf.close();
            Env v(4, 6000, 8);
            res("invalid newest does not lose the valid older", v.s.conversations() == 1, std::to_string(v.s.conversations()) + " restored");
            res("invalid file kept aside, valid file kept", bin_files(dir).size() == 2, std::to_string(bin_files(dir).size()) + " files");
        }
    }
    {   // a torn/interrupted write is not restored, and no .tmp is left by a good write
        std::filesystem::remove_all(dir, ec);
        std::filesystem::path file;
        {
            Env v(4, 6000, 8);
            v.talk(cat(text(61, 3000), text(62, 300)), 3000, 10), v.archive_all(), v.s.forget();
            file = bin_files(dir)[0];
            bool tmp = false; for (const auto& e : std::filesystem::directory_iterator(dir, ec)) if (e.path().extension() == ".tmp") tmp = true;
            res("good write leaves no .tmp", !tmp, "");
            std::filesystem::copy_file(file, file.string() + ".tmp", std::filesystem::copy_options::overwrite_existing);
            std::filesystem::resize_file(file, std::filesystem::file_size(file) / 2);
        }
        Env v(4, 6000, 8);
        res("torn write is not restored", v.s.conversations() == 0, std::to_string(v.s.conversations()) + " restored");
    }
    {   // a different build/quant (weight size) with the same geometry is refused
        const auto model_a = dir.parent_path() / "glimmer_disk_model_a"; const auto model_b = dir.parent_path() / "glimmer_disk_model_b";
        make_model(model_a, 1000); make_model(model_b, 2000);
        std::filesystem::remove_all(dir, ec);
        {
            Env v(4, 6000, 8, model_a.c_str());
            v.talk(cat(text(71, 3000), text(72, 300)), 3000, 10), v.archive_all(), v.s.forget();
        }
        { Env v(4, 6000, 8, model_b.c_str()); res("different build/quant refused", v.s.conversations() == 0, std::to_string(v.s.conversations()) + " restored"); }
        { Env v(4, 6000, 8, model_a.c_str()); res("same build restores", v.s.conversations() == 1, std::to_string(v.s.conversations()) + " restored"); }
        std::filesystem::remove_all(model_a, ec); std::filesystem::remove_all(model_b, ec);
    }
    {   // LRU: restore touches the file, so an untouched refused file is evicted before a restored one
        std::filesystem::remove_all(dir, ec);
        std::filesystem::path first, refused;
        {
            Env v(4, 6000, 8);
            v.talk(cat(text(81, 3000), text(82, 300)), 3000, 10), v.archive_all(), v.s.forget();
            first = bin_files(dir)[0];
        }
        WINDOW_UNITS = 192;
        {
            Env v(4, 6000, 8);
            v.talk(cat(text(83, 3000), text(84, 300)), 3000, 10), v.archive_all(), v.s.forget();
            for (const auto& f : bin_files(dir)) if (f != first) refused = f;
        }
        WINDOW_UNITS = Engine::SLAB_UNITS;
        std::filesystem::last_write_time(first, std::filesystem::last_write_time(first) - std::chrono::hours(2));
        std::filesystem::last_write_time(refused, std::filesystem::last_write_time(refused) - std::chrono::hours(1));
        const auto before = std::filesystem::last_write_time(first);
        {
            Env v(4, 6000, 8);
            res("restore touches file mtime", v.s.conversations() == 1 && std::filesystem::last_write_time(first) > before && std::filesystem::last_write_time(first) > std::filesystem::last_write_time(refused), std::to_string(v.s.conversations()) + " restored");
        }
        setenv("QE_DISK_CACHE_GB", "0.45", 1);
        {
            Env v(4, 6000, 8);
            v.talk(cat(text(85, 3000), text(86, 300)), 3000, 10), v.archive_all(), v.s.forget();
            res("LRU evicts untouched file, keeps restored", bin_files(dir).size() == 2 && std::filesystem::exists(first) && !std::filesystem::exists(refused), std::to_string(bin_files(dir).size()) + " files");
        }
        setenv("QE_DISK_CACHE_GB", "200", 1);
    }
    {   // ADVANCE-AFTER-RESTORE probe (T008D, not in shipped test): a restored conversation that
        // grows must write a NEW generation on drop, not be swallowed by the disk_loaded_ early-return
        std::filesystem::remove_all(dir, ec);
        std::filesystem::path orig_adv;
        {
            Env v(4, 6000, 8);
            v.talk(cat(text(91, 3000), text(92, 300)), 3000, 10), v.archive_all(), v.s.forget();
            orig_adv = bin_files(dir)[0];
        }
        {
            Env v(4, 6000, 8);
            res("advance probe: restored first", v.s.conversations() == 1, std::to_string(v.s.conversations()) + " restored");
            v.talk(cat(cat(text(91, 3000), text(92, 300)), text(93, 300)), 3000, 10);
            v.archive_all(), v.s.forget();
            const auto fs = bin_files(dir);
            res("advance-after-restore writes a new generation", fs.size() == 2 && std::find(fs.begin(), fs.end(), orig_adv) != fs.end(),
                std::to_string(fs.size()) + " files, orig kept=" + std::to_string(std::find(fs.begin(), fs.end(), orig_adv) != fs.end()));
        }
        {
            Env v(4, 6000, 8);
            res("advance probe: both generations restore", v.s.conversations() == 2, std::to_string(v.s.conversations()) + " restored");
        }
    }
    unsetenv("QE_DISK_CACHE"), unsetenv("QE_DISK_CACHE_GB");
    std::filesystem::remove_all(dir, ec);
    printf(failed ? "%d failed\n" : "all passed\n", failed);
    return failed != 0;
}
