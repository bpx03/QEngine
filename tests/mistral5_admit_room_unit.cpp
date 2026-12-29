// Review 7 M1, M2 (host, no cards): the pieces Handle::prompt_multi admits for a joint prefill chunk must pass the engine's
// checks of Prefill::setup() and run_chunk, else Engine::prefill_multi throws and every admitted request fails.
// Run by tests/mistral5_admit_room.sh [rev|tree] (it writes room_lines.h: the lines `wide`, `ring` and `room` of that rev's
// prefill.cuh, verbatim). The admission is the real JointRoom of kv_pool.h; at a rev without it (-DM5_OLD_ADMIT) the
// rule of capi_cache.cpp at 765befc5b, copied. The engine's checks below are prefill.cuh setup() (kv / ix sums) and
// run_chunk (several conversations never wide), copied; the fix did not change them.
#include "kv_pool.h"
#ifdef M5_SHAPE                                          // the number of cards is a value of the engine
#include "mistral5_cards.h"
#define M5_KWIN TS.KWIN
#else
namespace m5 { constexpr int MAXCARDS = NG; }
#endif
#include <algorithm>
#include <cstdio>
#include <vector>
using namespace m5;
#ifndef M5_KWIN
#define M5_KWIN (129 * KVPG)                               // prefill.cuh: the default window
#endif
constexpr int KWIN = M5_KWIN;
struct { int KWIN = M5_KWIN; } const sh;
struct Pf {                                             // the members of Prefill that the extracted lines read
#ifdef M5_MAP
    struct { struct { int ctx; bool kv_split; } cfg; KvMap km = kv_even(); } e;
#else
    struct { struct { int ctx; bool kv_split; } cfg; } e;
#endif
#include "room_lines.h"
};
struct Seg { int pos, T; };
static bool engine_ok(const Pf& p, const std::vector<Seg>& sg, const char** why) {
    int cend = 0;
#ifdef M5_MAP
    unsigned long long at[NG] = {};
    for (const Seg& s : sg) {
        cend = std::max(cend, s.pos + s.T);
        for (int t = 0; t < NG; t++) at[t] += (p.e.km.held(p.e.km.even ? 0 : t, s.pos + s.T) + 63) / 32 * 32;
    }
    for (int t = 0; t < NG; t++) if (sg.size() > 1 && at[t] > (unsigned long long)p.ring(t)) { *why = "setup: conversations do not fit together"; return false; }
#else
    unsigned long long kv = 0, ix = 0;
    for (const Seg& s : sg) {
        cend = std::max(cend, s.pos + s.T);
        kv += (kv_held(0, s.pos + s.T) + 63) / 32 * 32, ix += (kv_held(0, s.pos + s.T) + 63) / 32 * 32;
    }
    if (!(sg.size() == 1 || (kv <= (unsigned long long)p.ring() && ix <= (unsigned long long)kv_held(0, p.e.cfg.ctx)))) { *why = "setup: conversations do not fit together"; return false; }
#endif
    if (!(sg.size() == 1 || !p.wide(cend))) { *why = "run_chunk: a chunk above KWIN positions holds one conversation"; return false; }
    return true;
}
static std::vector<Seg> admit(const Pf& p, const std::vector<Seg>& want, int B) {   // prompt_multi's loop for whole pieces
    std::vector<Seg> pk; int rows = 0;
#ifdef M5_OLD_ADMIT
    const int room = p.room(); int held = 0;
#else
    JointRoom jr(p.room(), kv_even());
#endif
    for (const Seg& w : want) {
        const int at = w.pos, m = rows + w.T <= B ? w.T : (B - rows) / 32 * 32;
#ifdef M5_OLD_ADMIT
        if (m <= 0 || (m < 32 && m < w.T) || (!pk.empty() && held + at + m + 96 > room)) continue;
        pk.push_back({at, m}); rows += m, held += at + m + 96;
#else
        if (m <= 0 || (m < 32 && m < w.T) || !jr.fits(at, m)) continue;
        pk.push_back({at, m}); rows += m, jr.add(at, m);
#endif
        if (rows >= B) break;
    }
    return pk;
}
static int fails = 0;
static void scenario(const char* name, int ctx, bool split, std::vector<Seg> want, size_t expect_min) {
    Pf p{}; p.e.cfg.ctx = ctx, p.e.cfg.kv_split = split;
    const auto pk = admit(p, want, 8192);
    const char* why = "";
    const bool ok = pk.size() < 2 || engine_ok(p, pk, &why);
    printf("%s: ctx %d, %s; admitted:", name, ctx, split ? "split" : "copy");
    for (auto& s : pk) printf(" [pos %d, %d rows]", s.pos, s.T);
    printf(" -> engine %s %s\n", ok ? "accepts" : "REFUSES:", why);
    if (!ok) { fails++; printf("FAIL %s\n", name); }
    if (pk.size() < expect_min) { fails++; printf("FAIL %s: %zu pieces admitted, expected at least %zu\n", name, pk.size(), expect_min); }
}
int main() {
    scenario("copy-mode (M1)", 348160, false, {{140000 / 32 * 32, 4000}, {130016, 4000}}, 1);
    scenario("split-rounding (M2)", 1044480, true, {{92160, 3841}, {167968, 31}}, 1);
    scenario("two short prompts still go together", 1044480, true, {{0, 4000}, {0, 3000}}, 2);
    scenario("two short prompts, copy mode", 348160, false, {{0, 4000}, {4096, 3000}}, 2);
    for (bool split : {true, false}) {                  // search at the room edge: 2-piece lists, the second the largest the old rule admits
        Pf p{}; p.e.cfg.ctx = split ? 1044480 : 348160, p.e.cfg.kv_split = split;
        long long bad = 0, tot = 0, joint = 0;
        for (int a = 255 * 1024; a <= KWIN; a += 32) for (int t = 25; t <= 4096; t += 13) {
            const int na = a + t; if (na > KWIN) break;
            const int nb_max = std::min(p.e.cfg.ctx, KWIN) - 96 - (na + 96);
            if (nb_max < 32) continue;
            const int pb = (nb_max - 40) / 32 * 32, tb = nb_max - pb;
            const auto pk = admit(p, {{a, t}, {pb, tb}}, 8192);
            tot++;
            if (pk.size() < 2) continue;
            joint++;
            const char* why; if (!engine_ok(p, pk, &why)) bad++;
        }
        printf("%s search: %lld lists, %lld admitted together, %lld of them refused by the engine\n", split ? "split" : "copy", tot, joint, bad);
        if (bad) { fails++; printf("FAIL %s search\n", split ? "split" : "copy"); }
    }
    printf("%s (%d failing)\n", fails ? "FAIL" : "PASS", fails);
    return fails ? 1 : 0;
}
