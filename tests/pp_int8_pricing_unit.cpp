// CPU-only contract test for the INT8 pricing of the PP / PPxTP planner (incident REBASE-240-LOST-AND-FOUND,
// riesgo ALTO: the planner plumbing for the expert group size is ALIVE in pp_plan.h - ModelBytes(group_bytes),
// partition_cards(..., group_bytes), the header even says "the loaders construct the plan with the opened
// checkpoint's group size (INT8: 998,400 B)" - but after the rebase no production caller fed it: pp_bounds /
// pptp_bounds lost the parameter and the loaders construct ModelBytes with the INT4 default. The served PP2xTP3
// build priced host INT8 experts at 506,880 B instead of 998,400: the stage split and the lend run ~2x under,
// so the candidate would have measured a different plan than the one production serves. Same signature as
// g_kv_worst_nq: live plumbing, dead argument. The value comes from main's global (GRP_BYTES, set by
// ckpt_format_init); the served line's per-Worker WeightFormat design was replaced by main, the PRICING is ours.
// The check is against the final tree's CONTENT (Cristian's criterion), one section per production caller:
//   - the two signatures carry the parameter with the INT4 default (INT4 checkpoints keep main's plan),
//   - pp_bounds / pptp_bounds thread it into partition_cards (the only split paths that price host experts),
//   - the server's pp_prefill hold, its mode-B split and flash_run's split + hold pass the checkpoint's size.
//   g++ -std=c++20 -O2 -DQE_SRC_DIR='"src"' tests/pp_int8_pricing_unit.cpp -o /tmp/p8 && /tmp/p8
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
        fprintf(stderr, "FAIL marker \"%s\" is gone: %s (incident REBASE-240-LOST-AND-FOUND: the planner plumbing "
                "is alive; a caller back to the default prices INT8 experts ~2x under)\n", marker.c_str(), why);
        fails++;
    }
}

int main() {
#ifdef QE_SRC_DIR
    const std::string root = QE_SRC_DIR;
#else
    const std::string root = "src";
#endif
    const std::string pp_h = slurp(root + "/flash/flash_pp.h");
    const std::string pp = slurp(root + "/flash/flash_pp.cpp");
    const std::string capi = slurp(root + "/flash/flash_capi.cpp");
    const std::string mainf = slurp(root + "/flash/flash_main.cpp");

    // 1. the two planner entry points take the group size (the INT4 default keeps main's plan for main's checkpoints)
    must(pp_h, "pp_bounds(int n, long long np, bool decode, std::string* err, double group_bytes = flash_pp::ModelBytes::kInt4GroupBytes)",
         "pp_bounds lost the group size: an INT8 server prices its pp_prefill hold and mode-B split at INT4");
    must(pp_h, "pptp_bounds(const std::vector<std::vector<int>>& groups, long long np, std::string* err, double group_bytes = flash_pp::ModelBytes::kInt4GroupBytes)",
         "pptp_bounds lost the group size: PPxTP (the served PP2xTP3) splits stages by an INT4-sized model");

    // 2. the definitions thread it to the split (partition_cards is what prices the host-backed experts)
    must(pp, "flash_pp::partition_cards(n, cm, np / 2.0, flash_pp::DecodeCost{}, w, g_cards, h2d, group_bytes)",
         "pp_bounds stopped passing the group size to the uneven-card split");
    must(pp, "flash_pp::partition_cards(n, cm, np / 2.0, flash_pp::DecodeCost{}, w, gs, h2d, group_bytes)",
         "pptp_bounds stopped passing the group size to the stage split");

    // 3. the production callers feed it (from main's global: ckpt_format_init set GRP_BYTES from the opened body;
    //    the Q35 ModelBytes ignores the argument, its plan sizes experts from ckpt_grp_bytes)
    must(capi, "pp_bounds_v = pp_bounds(e->ng, 65536, false, &err, (double)GRP_BYTES)",
         "the pp_prefill hold went back to the default: the stage holds are computed against a ~2x smaller model");
    must(capi, "const flash_pp::ModelBytes mb((double)GRP_BYTES);",
         "the pp_prefill stage-memory plan went back to the default ModelBytes");
    must(capi, "pptp_bounds(groups, env_ll(\"FLASH_PPB_SPLIT_CTX\", 32768), &err, (double)GRP_BYTES)",
         "the mode-B pptp split went back to the default: PP2xTP3 stage bounds and the lend are underestimated");
    must(mainf, "pptp_bounds(pps.groups, (long long)prompt.size(), &err, (double)GRP_BYTES)",
         "flash_run's pptp split went back to the default");
    must(mainf, "const flash_pp::ModelBytes mb((double)GRP_BYTES);",
         "flash_run's pp_prefill hold went back to the default ModelBytes");

    if (fails) { fprintf(stderr, "PP-INT8-PRICING: FAIL (%d checks failed)\n", fails); return 1; }
    fprintf(stderr, "PP-INT8-PRICING: ok\n");
    return 0;
}
