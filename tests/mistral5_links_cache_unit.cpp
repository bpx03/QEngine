// Mistral 5 Nano: the file of the start-up cache with the rates of the prompt exchanges (exchange_rule.h, src/common/kernels/comm_cache.h), beside the files of 2.6.2. Needs the CUDA headers and runtime
// library, no card: no key is read from a card here.
#include "common/kernels/comm_cache.h"
#include "models/mistral5/exchange_rule.h"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>

extern "C" const char* qe_internal_build_id() { return "mistral5"; }

static int fails = 0, runs = 0;
static void expect(bool ok, const char* what) { runs++, fails += !ok; printf("%s: %s\n", ok ? "ok" : "FAIL", what); }
static std::string text(const std::string& p) { std::ifstream f(p); return {std::istreambuf_iterator<char>(f), {}}; }
static void put(const std::string& p, const std::string& s) { std::ofstream(p) << s; }

int main() {
    char dir[] = "/tmp/m5_links_cache_XXXXXX";
    if (!mkdtemp(dir)) { printf("no temporary directory\n"); return 1; }
    setenv("QE_DISK_CACHE", dir, 1), unsetenv("QE_COMM_CACHE"), unsetenv("QE_COMM_CACHE_DAYS");
    const std::string hw = "v1|build mistral5|cuda rt 13030 drv 13030|driver 595.84|ngpu 4 p2p 1|gpu 0 GPU-a 0000:01:00.0", key = m5::links_key(hw, {6488064, 6291456}, 2 << 20, 4);
    std::map<std::string, std::string> kv;
    m5::LinkRate r;
    auto have = [&](const std::string& k) { kv.clear(); return comm_cache_read("prompt", k, kv) && m5::links_parse(kv, r); };
    expect(!have(key), "nothing there: measured");
    // a machine that ran 2.6.2: the file of the common probe, same cards, still valid for the probe
    comm_cache_write("probe", hw + "|probe staged 0", {{"bw0_1", "13.1 4.2 13.1 6.5 24 2.8 1 24 24 2 3 1 1"}, {"tax_runs", "4"}});
    const std::string probe = comm_cache_path("probe", hw + "|probe staged 0"), before = text(probe);
    expect(!before.empty() && !have(key), "only a probe file of 2.6.2: measured");
    comm_cache_write("prompt", key, m5::links_record({3.4, 12.1}));
    expect(have(key) && r.p2p > 3.39 && r.p2p < 3.41 && r.host > 12.09 && r.host < 12.11, "written and read");
    expect(!m5::prompts_by_p2p(r), "and the choice is the same from the file");
    expect(text(probe) == before && comm_cache_read("probe", hw + "|probe staged 0", kv), "the probe file is untouched and still read");
    expect(!have(m5::links_key(hw + " other card", {6488064, 6291456}, 2 << 20, 4)) && !have(m5::links_key(hw, {8650752}, 2 << 20, 4)), "other cards or other sizes: measured");
    // the same file name with another key, an old format, a cut file, an old measurement
    const std::string path = comm_cache_path("prompt", key), good = text(path);
    put(path, "qe-comm-cache 1 prompt\nkey another\ngbs=3.4 12.1\nend\n");
    expect(!have(key), "another key in the file: measured");
    put(path, "qe-comm-cache 0 prompt" + good.substr(good.find('\n')));
    expect(!have(key), "an older format: measured");
    put(path, good.substr(0, good.size() - 4));
    expect(!have(key), "a cut file: measured");
    std::string old = good;
    const size_t e = old.find("epoch=");
    old.replace(e, old.find('\n', e) - e, "epoch=1000000000");
    put(path, old);
    expect(!have(key), "older than 30 days: measured");
    put(path, good);
    expect(have(key), "the good file again: read");
    std::filesystem::remove_all(dir);
    printf("mistral5_links_cache_unit: %d of %d ok\n", runs - fails, runs);
    return fails != 0;
}
