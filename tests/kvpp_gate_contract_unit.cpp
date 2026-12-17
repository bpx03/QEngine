// CPU-only contract test for the FLASH_KV_PP opt-in (fork#6 kvpp lineage, TP2xPP3 KV-in-RAM). The gate that lets a
// forced mode-B start (FLASH_PAR=pp/pptp) keep FLASH_KV=ram on 4+ cards lives in src/flash/flash_capi.cpp, NOT in
// pp_plan.h: qfn_pp_plan_unit exercises stage_nq and the plan itself and stays green even when the capi gate is gone.
// The 2.4.0 conformidade reset (8de6d46, "snapshot of conformidade to main 2.4.0") re-adopted main's flash_capi.cpp
// and silently deleted the gate, the opt-in banner and the set_kv_worst_nq wiring: the shipped 0ab2b050 image then
// refused the exact env production serves (refusal at flash_capi.cpp; qengine-qfn-int8-pp2tp3-vision-240 exit 3)
// while the CPU suite, ctest and the python lane all stayed green. This test fails on that textual regression:
// main-gana resets of flash_capi.cpp must keep the additive kvpp hunks (additive is kept; only implementations
// in disparity defer to main).
//   g++ -std=c++20 -O2 -DQE_FLASH_CAPI_SRC='"src/flash/flash_capi.cpp"' tests/kvpp_gate_contract_unit.cpp -o /tmp/kvpp && /tmp/kvpp
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>

static int fails = 0;
static void must(const std::string& src, const std::string& marker, const char* why) {
    if (src.find(marker) == std::string::npos) {
        fprintf(stderr, "FAIL flash_capi.cpp lost the kvpp opt-in marker \"%s\": %s (incident 8de6d46: the conformidade "
                "reset to main's text must keep these additive hunks)\n", marker.c_str(), why);
        fails++;
    }
}
#define EXPECT(c)                                                                                       \
    do {                                                                                                \
        if (!(c)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); fails++; }             \
    } while (0)

int main() {
    const char* def =
#ifdef QE_FLASH_CAPI_SRC
        QE_FLASH_CAPI_SRC;
#else
        "src/flash/flash_capi.cpp";
#endif
    const char* env = getenv("QE_FLASH_CAPI_SRC");
    std::ifstream in(env && *env ? env : def);
    if (!in) { fprintf(stderr, "FAIL cannot read %s (run from the repo root or set QE_FLASH_CAPI_SRC)\n", def); return 1; }
    std::stringstream ss;
    ss << in.rdbuf();
    const std::string src = ss.str();

    // 1. the refusal gate consults FLASH_KV_PP before refusing FLASH_KV=ram under forced mode B
    must(src, "env_int(\"FLASH_KV_PP\", 0)", "the >3-card refusal is unconditional again: pptp+ram dies at start "
         "with 'needs the KV in VRAM' while production opts in with FLASH_KV_PP=1");
    // 2. the opt-in announces itself (the banner is also the strings-level fingerprint used to audit images)
    must(src, "KV in RAM under the pipeline stages is opt-in", "the opt-in banner is gone");
    // 3. the pool-rows clamp has its caller: without it g_kv_worst_nq stays 0 and every rank sizes on its own nq,
    //    breaking the cross-rank pool-rows invariant Worker::alloc_state asserts
    must(src, "set_kv_worst_nq(worst)", "the worst-stage clamp wiring is gone (set_kv_worst_nq is dead code again)");
    must(src, "set_kv_worst_nq(0)", "the multi-engine reset of the clamp is gone");
    // 4. the 2-3-card TP fallback must not claim the >3-card case back: with the guard dropped, an opted-in
    //    pp/pptp+ram start silently degrades to TP instead of running mode B
    must(src, "kv_ram_mode() && ndev <= 3", "the TP fallback lost its ndev<=3 guard");
    // 5. the clamp block keys off the same opt-in (it must not bill ranks when FLASH_KV_PP is off)
    must(src, "if (kv_ram_mode() && env_int(\"FLASH_KV_PP\", 0))", "the clamp block lost its opt-in key");

    if (fails) { fprintf(stderr, "KVPP-GATE-CONTRACT: FAIL (%d checks failed)\n", fails); return 1; }
    fprintf(stderr, "KVPP-GATE-CONTRACT: ok\n");
    return 0;
}
