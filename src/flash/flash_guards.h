#pragma once
#include <algorithm>
#include <cstdio>
#include <functional>
#include <map>
#include <mutex>

#include "../env.h"

struct FgWarm {
    long long steps = 0;
    long long offered = 0;
    long long acc = 0;
};
struct FgKey {
    const void* worker;
    int slot;
    int drafter = 0;
    bool operator<(const FgKey& o) const {
        if (worker != o.worker) return std::less<const void*>()(worker, o.worker);
        if (slot != o.slot) return slot < o.slot;
        return drafter < o.drafter;
    }
};
inline std::map<FgKey, FgWarm>& fg_warm_table() {
    static std::map<FgKey, FgWarm> t;
    return t;
}
inline std::mutex& fg_warm_mu() {
    static std::mutex m;
    return m;
}

struct FgStep {
    const void* worker;
    int slot;
    int drafter;
    int rank;
    int cards;
    int stage;
    int stages;
    int c;
};
inline const char* fg_drafter_name(int md) {
    return md == 1 ? "dflash2" : md == 0 ? "mtp" : "mtp/dflash2";
}

inline bool fg_strict() {
    static const bool v = [] { const char* e = getenv("FLASH_DRF_WARM_STRICT"); return e && atoi(e) != 0; }();
    return v;
}
inline void fg_warm_fail(const FgStep& s, long long steps, long long offered, const char* file, int line) {
    fprintf(stderr,
            "check failed (flash_guards drf-warm) at %s:%d: FLASH_DRF_WARM: the %s drafter ran %lld steps with %lld drafts "
            "offered and none accepted (mode: pp %d stage(s) at stage %d, %d card(s), c %d, rank %d). a drafter under PP "
            "starts silently with accept 0 - check the embedding owner and the state bank\n",
            file, line, fg_drafter_name(s.drafter), steps, offered, s.stages, s.stage, s.cards, s.c, s.rank);
    if (fg_strict()) ::qe_fatal_check();
}

inline void fg_warm_note(const FgStep& s, int offered, int emitted, const char* file, int line) {
    static const int kSteps = env_int("FLASH_DRF_WARM", 0);
    if (kSteps <= 0) return;
    std::lock_guard<std::mutex> lk(fg_warm_mu());
    FgWarm& w = fg_warm_table()[FgKey{s.worker, s.slot, s.drafter == 2 ? 0 : s.drafter}];
    w.steps++;
    w.offered += std::max(0, offered);
    w.acc += std::max(0, emitted - 1);
    if (w.steps < kSteps) return;
    const long long steps = w.steps, offered_ = w.offered, acc = w.acc;
    w = FgWarm{};
    if (offered_ > 0 && acc == 0) fg_warm_fail(s, steps, offered_, file, line);
}

#define FG_WARM_NOTE(...) fg_warm_note(__VA_ARGS__, __FILE__, __LINE__)
