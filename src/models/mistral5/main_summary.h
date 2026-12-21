// The head of m5_run --jobs' summary line (main.cpp run_jobs). Host only. With --no-plain no plain runs happen: no plain rate
// and no text comparison (there is nothing to compare with); before, the line said "plain -nan tok/s" and "same text in n of n".
#pragma once
#include <cstdio>
#include <string>

namespace m5 {
inline std::string jobs_summary(int n, bool gdp8, bool plain, double np, double tp, bool mtp, double nd, double td, int same) {
    char b[256];
    std::string s;
    snprintf(b, sizeof b, "%d prompts, GDP %s", n, gdp8 ? "int8" : "bf16"), s += b;
    if (plain && tp > 0) snprintf(b, sizeof b, ": plain %.1f tok/s by tokens", np / tp), s += b;
    if (mtp && td > 0) snprintf(b, sizeof b, "%s %.1f tok/s", plain && tp > 0 ? ", with drafts" : ": with drafts", nd / td), s += b;
    if (mtp && plain) snprintf(b, sizeof b, "; same text in %d of %d", same, n), s += b;
    return s;
}
}  // namespace m5
