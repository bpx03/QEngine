// CPU check of m5_run --jobs' summary line (src/models/mistral5/main_summary.h): with --no-plain no "plain -nan tok/s" and no
// text comparison; with plain runs the line as before. Build: g++ -std=c++20 -I src tests/mistral5_jobs_summary_unit.cpp (or ctest)
#include "models/mistral5/main_summary.h"
#include <cstdio>
static int fails = 0;
static void check(const char* what, bool ok, const std::string& s) { printf("%s %s: %s\n", ok ? "ok  " : "FAIL", what, s.c_str()); fails += !ok; }
int main() {
    using m5::jobs_summary;
    const std::string a = jobs_summary(4, true, false, 0, 0, true, 2000, 4, 4);   // --no-plain --mtp 5
    check("--no-plain: no plain rate", a.find("plain") == std::string::npos && a.find("nan") == std::string::npos, a);
    check("--no-plain: the drafts' rate", a == "4 prompts, GDP int8: with drafts 500.0 tok/s", a);
    const std::string b = jobs_summary(4, true, true, 1000, 4, true, 2000, 4, 3);    // plain and drafts
    check("plain and drafts: as before", b == "4 prompts, GDP int8: plain 250.0 tok/s by tokens, with drafts 500.0 tok/s; same text in 3 of 4", b);
    const std::string c = jobs_summary(2, false, true, 600, 3, false, 0, 0, 0);       // plain only
    check("plain only", c == "2 prompts, GDP bf16: plain 200.0 tok/s by tokens", c);
    printf("mistral5_jobs_summary_unit: %d failures\n", fails);
    return fails != 0;
}
