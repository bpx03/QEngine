// CPU-only contract test for the INT8 slot/win MoE down dispatch (incident window-240-20261217T104155Z: the first
// INT8 prefill on the 2.4.0 base, QFN INT8 PP2xTP3, flash.cu:12292; see UPSTREAM-DN-Q35-ISSUE.md and
// REBASE-240-REPORT.md §5c). The conformidade extended the gate-up and the non-slot down record routes to the
// QE_FLASH_WF (Flash-Next) build - `#if defined(QE_Q35) || defined(QE_FLASH_WF)` at the gu dispatch, the dn_pf
// else-branch and the decode variants - but left the slot/win down dispatch behind a bare `#ifdef QE_Q35`. The
// served INT8 checkpoints take slot mode on every small batch and win mode on big ones (boot evidence: "[flash]
// MoE down in slot windows"), so a QE_FLASH_WF build falls to the k_moe_dn_q chain, whose dn_q_job dequantizes the
// W8 records through the NF4 nibbles (never reads job_s8): the down is wrong for every token while the CPU suite,
// ctest and the python lane stay green (the route needs CUDA and a model). The contract: inside the slot/win
// branch of Worker::moe(), the L.wf != 0 record dispatch (k_moe_dn_q2) must be gated for BOTH builds, the same
// way the three other WF dispatches are, and the label of the ignored-knobs warning must name INT8 when wf == 1.
//   g++ -std=c++20 -O2 -DQE_SRC_DIR='"src"' tests/qfn_int8_slot_down_unit.cpp -o /tmp/isd && /tmp/isd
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
        fprintf(stderr, "FAIL marker \"%s\" is gone: %s\n", marker.c_str(), why);
        fails++;
    }
}

int main() {
#ifdef QE_SRC_DIR
    const std::string root = QE_SRC_DIR;
#else
    const std::string root = "src";
#endif
    const std::string cu = slurp(root + "/flash/flash.cu");

    // The down dispatch region: everything between the gate-up check and the down check inside Worker::moe().
    const size_t gu = cu.find("KCHK(\"k_moe_gu_pf\");");
    const size_t dn = cu.find("KCHK(\"k_moe_dn_pf\");");
    if (gu == std::string::npos || dn == std::string::npos || dn <= gu) {
        fprintf(stderr, "FAIL the moe() down region is not delimited by KCHK(\"k_moe_gu_pf\")/KCHK(\"k_moe_dn_pf\")\n");
        return 1;
    }
    const std::string region = cu.substr(gu, dn - gu + 20);

    // 1. the slot/win record route exists (k_moe_dn_q2 is the only slot down with a W8 record path)
    must(region, "if (slot || win) {", "the slot/win branch is gone: the contract no longer covers a dispatch");
    must(region, "if (L.wf != 0) {", "the L.wf != 0 record dispatch is gone: INT8 slot/win batches run the dn_q chain");
    must(region, "k_moe_dn_q2<2, 1>", "the W8 record route is gone from the slot/win dispatch");

    // 2. its gate must name QE_FLASH_WF too: the nearest preceding preprocessor condition (the one opening the
    // block that holds the dispatch) must be the both-builds form, not the bare QE_Q35-only #ifdef. A bare
    // "#ifdef QE_Q35" here is exactly the window-240 defect: the served qflash build compiles the block out and
    // the W8 records dequantize through the NF4 nibbles of k_moe_dn_q<2,true,3>.
    const size_t wf = region.find("if (L.wf != 0) {");
    const size_t g_ifdef = region.rfind("#ifdef", wf);
    const size_t g_defined = region.rfind("#if defined", wf);
    const size_t gate = (g_defined == std::string::npos) ? g_ifdef : (g_ifdef == std::string::npos ? g_defined : (g_defined > g_ifdef ? g_defined : g_ifdef));
    if (gate == std::string::npos) {
        fprintf(stderr, "FAIL no preprocessor gate found before the record dispatch\n");
        fails++;
    } else {
        const size_t eol = region.find('\n', gate);
        const std::string line = region.substr(gate, eol - gate);
        if (line.find("QE_FLASH_WF") == std::string::npos) {
            fprintf(stderr, "FAIL the slot/win record route is gated \"%s\" (QE_Q35 only): the served QE_FLASH_WF "
                    "build loses the W8 record route on slot and win mode and dequantizes the W8 records as NF4 "
                    "(UPSTREAM-DN-Q35-ISSUE.md); gate it as defined(QE_Q35) || defined(QE_FLASH_WF) like the gu, "
                    "the dn_pf else-branch and the decode dispatches\n", line.c_str());
            fails++;
        }
    }

    // 3. the non-slot record route (already both-builds since the conformidade) and the label honesty of the
    // ignored-knobs warning: wf == 1 is an INT8 checkpoint, not NF4.
    must(region, "if (L.wf == 1) k_moe_dn_pf<2, 1>", "the non-slot W8 record route is gone");
    must(region, "L.wf == 1 ? \"INT8\"", "the slot/win warning calls an INT8 checkpoint NF4 (the wf == 1 label)");

    if (fails) { fprintf(stderr, "QFN-INT8-SLOT-DOWN: FAIL (%d checks failed)\n", fails); return 1; }
    fprintf(stderr, "QFN-INT8-SLOT-DOWN: ok\n");
    return 0;
}
