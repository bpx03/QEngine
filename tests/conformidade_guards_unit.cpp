// CPU-only contract test for the guards that the 8de6d46 conformidade reset dropped along with main's text (the
// kvpp hunks of flash_capi.cpp have their own test, kvpp_gate_contract_unit). Same incident, same failure mode:
// a conformidade reset re-adopts main's file text and silently deletes OUR additive hunks, and the CPU suite,
// ctest and the python lane stay green because none of them passes through the startup paths (they need CUDA and
// a model). These guards refuse a start or release the engine on one - none is reachable without a GPU - so the
// check here is against the final tree's CONTENT (Cristian's criterion: never patch-ids), one section per
// restored loss:
//   - FLASH_MTP_FILE (lost with flash_main.cpp's reset and flash_capi.cpp's re-adoption): the override must be
//     read in BOTH entry points, with the file-vs-directory validation (a directory is the FLASH_DFLASH_MODEL
//     mistake: Docker mounts only the model dir; it must fall back to the recorded MTP pair with a WARNING).
//   - the PP loaders' per-card load guards (load_err + LoaderJoiner in flash_pp.cpp, both stage and group
//     loaders): a loader thread that throws would call std::terminate - today's ":8000 stays bound while the
//     start died" symptom - instead of recording per card and refusing the start at the join.
//   - StartGuard / qe_create_body (release the engine and its threads when a start fails): qe_create is C
//     (ctypes) and must never throw; every leave path after the threads start runs through the guard.
//   g++ -std=c++20 -O2 -DQE_SRC_DIR='"src"' tests/conformidade_guards_unit.cpp -o /tmp/cg && /tmp/cg
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>

static int fails = 0;

static std::string slurp(const std::string& path) {
    std::ifstream in(path);
    if (!in) { fprintf(stderr, "FAIL cannot read %s (built without QE_SRC_DIR? run from the repo root)\n", path.c_str()); fails++; return ""; }
    std::stringstream ss;
    ss << in.rdbuf();
    return ss.str();
}
static void must(const std::string& src, const std::string& marker, const char* why) {
    if (src.find(marker) == std::string::npos) {
        fprintf(stderr, "FAIL marker \"%s\" is gone: %s (incident 8de6d46: a conformidade reset to main's text must keep "
                "our additive hunks)\n", marker.c_str(), why);
        fails++;
    }
}
static void must_count(const std::string& src, const std::string& marker, int at_least, const char* why) {
    int n = 0;
    for (size_t p = 0; (p = src.find(marker, p)) != std::string::npos; p += marker.size()) n++;
    if (n < at_least) {
        fprintf(stderr, "FAIL marker \"%s\" appears %d time(s), expected >= %d: %s\n", marker.c_str(), n, at_least, why);
        fails++;
    }
}

int main() {
#ifdef QE_SRC_DIR
    const std::string root = QE_SRC_DIR;
#else
    const std::string root = "src";
#endif
    const std::string capi = slurp(root + "/flash/flash_capi.cpp");
    const std::string mainf = slurp(root + "/flash/flash_main.cpp");
    const std::string pp = slurp(root + "/flash/flash_pp.cpp");

    // 1. FLASH_MTP_FILE: the QFN-named MTP override, read in both entry points, with the directory fallback
    must(capi, "env_str(\"FLASH_MTP_FILE\")", "flash_capi stopped honoring the MTP override: qe_create always opens "
         "the recorded pair, a relocated MTP file refuses the start (and 27B's QE_MTP_FILE is not this engine's)");
    must(mainf, "env_str(\"FLASH_MTP_FILE\")", "flash_run stopped honoring the MTP override");
    must(capi, "is a directory", "flash_capi lost the file-vs-directory validation: a directory passed as the override "
         "dies inside the safetensors open instead of falling back to the recorded pair with a WARNING");
    must(mainf, "is a directory", "flash_run lost the file-vs-directory validation of the override");

    // 2. PP loader guards: both loaders (pp_make_stages, pp_make_groups) keep per-card error capture and the joiner
    must_count(pp, "std::vector<std::string> load_err(udev.size());", 2,
               "the per-card load error capture: a loader thread that throws must record its message, not run");
    must_count(pp, "LoaderJoiner", 2,
               "the loader threads must be joined before the vectors unwind (a joinable std::thread left behind is "
               "std::terminate: the :8000-stays-bound symptom of a start that died)");
    must_count(pp, "if (load_err[ti].empty()) load_err[ti] = ex.what();", 2, "the loader threads lost their catch");
    must_count(pp, "weight load failed", 2,
               "the joins lost their report: a failed weight load must print the card's message and refuse the start "
               "(throw), never continue on a half-loaded engine and never silence the error");

    // 3. StartGuard: the C boundary never throws; a failed start releases the engine and its threads
    must(capi, "static void* qe_create_body(", "qe_create lost its body/wrapper split: an escaping throw crosses the "
         "C boundary (the server calls it through ctypes) and takes the process down with it");
    must(capi, "struct StartGuard", "a failed start strands the n-gram / pool / monitor threads and leaks the engine "
         "again (the port of 4357c67 is gone: the :8000-stays-bound start that died)");
    must(capi, "ng_guard.ok = true;", "the live engine never stands the guard down: at return the guard would tear "
         "the serving engine down");
    must(capi, "engine start failed", "the wrapper's net is gone: qe_create can no longer refuse cleanly");
    must(capi, "ng_err = ex.what();", "the n-gram pinning thread's catch is gone: a throw there is std::terminate "
         "again, and the failure is silent until the process is gone");

    if (fails) { fprintf(stderr, "CONFORMIDADE-GUARDS: FAIL (%d checks failed)\n", fails); return 1; }
    fprintf(stderr, "CONFORMIDADE-GUARDS: ok\n");
    return 0;
}
