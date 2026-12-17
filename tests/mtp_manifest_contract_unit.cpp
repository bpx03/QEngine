// CPU-only contract test for the INT8 MTP route through the manifest loader (incident 2026-12-17: the 2.4.0 tip
// opened main's recorded pair for EVERY checkpoint, so the INT8 model directory - whose MTP is model_mtp.safetensors,
// 11 native INT8 matrices validated by qfn-int8-manifest.json - died without the flag (cannot open mtp.safetensors)
// and SIGSEGVed inside Worker::load with it; the served lineage 5f053bdf opened the MTP through Checkpoint::open).
// Same failure family as kvpp_gate_contract_unit and conformidade_guards_unit: the startup path needs CUDA and a
// model, so the CPU suite cannot exercise it - the check here is against the final tree's CONTENT (Cristian's
// criterion), pinning the three things the window depends on:
//   - the manifest branch: qe_create_body probes qfn-int8-manifest.json with symlink_status (never exists(), which
//     follows links) and opens the MTP through e->checkpoint.open(model, true, override);
//   - the wiring: FE holds the Checkpoint and mst is the alias into checkpoint.mtp, so every consumer that takes
//     &e->mst (Worker::load, the pipeline builders) reads the block the manifest loader validated;
//   - main's route untouched for manifest-less checkpoints: the recorded pair opens exactly as before, with the
//     FLASH_MTP_FILE override and the directory fallback in front of both branches.
// It also pins the two log lines the window's checklist greps: "[flash] validated manifest" (checkpoint.h, INT8
// route) and "[flash] MTP: no qfn-int8-manifest.json" (pair route).
//   g++ -std=c++20 -O2 -DQE_SRC_DIR='"src"' tests/mtp_manifest_contract_unit.cpp -o /tmp/mm && /tmp/mm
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
        fprintf(stderr, "FAIL marker \"%s\" is gone: %s (incident 2026-12-17: the INT8 MTP must load through the manifest "
                "loader, the pair through main's route)\n", marker.c_str(), why);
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
    const std::string ckpt = slurp(root + "/flash/checkpoint.h");

    // 1. the manifest branch in qe_create_body: probe + Checkpoint::open
    must(capi, "e->checkpoint.open(model, true, mtpf)", "qe_create_body stopped opening the MTP through the manifest "
         "loader: an INT8 checkpoint is back to main's pair (no flag: cannot open mtp.safetensors; with the flag: "
         "the SIGSEGV inside Worker::load on unvalidated headers)");
    must(capi, "symlink_status(model + \"/qfn-int8-manifest.json\"", "the manifest probe is gone or was swapped for "
         "exists(): exists() FOLLOWS symlinks, a dangling qfn-int8-manifest.json would read as \"no manifest\" and "
         "drop the INT8 directory onto the pair route (checkpoint.h documents exactly this)");

    // 2. the wiring: FE owns the Checkpoint, mst aliases the block the loader filled
    must(capi, "Checkpoint checkpoint;", "FE lost its Checkpoint member: nothing holds the manifest loader's maps "
         "(the SafeTensors the workers read would die with qe_create_body)");
    must(capi, "SafeTensors& mst = checkpoint.mtp;", "e->mst is a plain member again: the manifest route would fill "
         "checkpoint.mtp while Worker::load and the pipeline builders keep reading an empty e->mst");

    // 3. main's route for manifest-less checkpoints: the recorded pair, untouched
    must(capi, "e->mst.open(model + \"/mtp.safetensors\");", "the pair route lost mtp.safetensors: the INT4 text "
         "checkpoints (no manifest) load their MTP exactly through main's recorded pair");
    must(capi, "e->mst.open(model + \"/mtp-int4.safetensors\");", "the pair route lost mtp-int4.safetensors (the pair "
         "cross-checks duplicate tensors between the two files; one file alone is a manifest-route allowance)");

    // 4. the window's two log lines
    must(capi, "[flash] MTP: no qfn-int8-manifest.json", "the pair route lost its log line: the window cannot tell "
         "an INT4 pair start from a silent manifest loss");
    must(ckpt, "[flash] validated manifest: %d body + %d MTP native INT8 matrices", "checkpoint.h's validation line "
         "changed: the startup checklist greps exactly this line to prove the INT8 MTP opened through the manifest");

    if (fails) { fprintf(stderr, "MTP-MANIFEST: FAIL (%d checks failed)\n", fails); return 1; }
    fprintf(stderr, "MTP-MANIFEST: ok\n");
    return 0;
}
