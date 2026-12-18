// CPU-only contract test for the INT8 staged-batch borrow policy, prefill_borrow_tails (incident
// REBASE-240-LOST-AND-FOUND: the served line borrowed the expert cache's lent tails when an INT8 batch staged
// by the copy engine and the ring extension lives in cache slots, so the staging ran on the whole ring
// (pfs_full_ -> pfs_capn() = pfs_cap_); the tip kept the MECHANISM (pfs_ext_lent_ probe, the pfs_full_ =
// pfs_ext_ ? (!pfs_ext_lent_ || bt_taken_) : true assignments, every pfs_capn() consumer) but reverted the
// three bt_want_ formulas to main's n > pfbn_base_ || lend_take(n) - which covers pfm-lend, not our case - so
// bt_taken_ never turned true in that config and staging stayed capped at pfs_cap0_).
// The policy needs CUDA and a model to run (prefill staging), so the check is against the final tree's CONTENT
// (Cristian's criterion): the helper with our INT8 clause, the three batch entry points calling it with the
// staged predicate and pfs_ext_lent_ (main's lend_take term kept additive), no bare main formula left at
// those sites, and the pfs_full_ consumer assignments that turn bt_taken_ into the full ring still present.
//   g++ -std=c++20 -O2 -DQE_SRC_DIR='"src"' tests/borrow_tails_unit.cpp -o /tmp/bt && /tmp/bt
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
        fprintf(stderr, "FAIL marker \"%s\" is gone: %s (incident REBASE-240-LOST-AND-FOUND: the borrow policy for "
                "INT8 staged batches with the ring extension in cache slots)\n", marker.c_str(), why);
        fails++;
    }
}
static void must_not(const std::string& src, const std::string& marker, const char* why) {
    if (src.find(marker) != std::string::npos) {
        fprintf(stderr, "FAIL marker \"%s\" is back: %s\n", marker.c_str(), why);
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
    const std::string h = slurp(root + "/flash/flash.h");
    const std::string cu = slurp(root + "/flash/flash.cu");

    // 1. the policy helper, INT8 clause included
    must(h, "static bool prefill_borrow_tails(int n, int base, bool staged, bool extension_lent)",
         "the helper is gone: the batch sites are back to main's formula and the INT8 staged case never borrows");
    must(h, "g_int8() && staged && extension_lent",
         "the INT8 clause is gone: staged batches with the extension in cache slots run capped through pfs_cap0_");

    // 2. the three batch entry points run the policy (prefill_batch, prefill_multi, prefill_batch_mtp)
    must_count(cu, "bt_want_ = prefill_borrow_tails(", 3,
               "a batch entry point stopped borrowing through the policy: its staged INT8 batches stage a capped ring");
    must_not(cu, "bt_want_ = n > pfbn_base_ || lend_take(n);",
             "a batch site kept main's bare formula: n > pfbn_base_ || lend_take(n) covers pfm-lend but not the "
             "INT8 staged case, so pfs_full_ stays false and the staging runs capped (bt_taken_ never turns true)");

    // 3. the consumer: bt_taken_ (the ticks' borrow) decides the ring this batch stages
    must_count(cu, "pfs_full_ = pfs_ext_ ? (!pfs_ext_lent_ || bt_taken_) : true;", 2,
               "the ring-size assignments are gone: pfs_capn() consumers run the whole batch on pfs_cap0_");

    if (fails) { fprintf(stderr, "BORROW-TAILS: FAIL (%d checks failed)\n", fails); return 1; }
    fprintf(stderr, "BORROW-TAILS: ok\n");
    return 0;
}
