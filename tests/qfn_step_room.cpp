// tests/qfn_step_room_test.py compiles this with pieces of the engine: structs.inc (capi_state.inc), fe.inc (capi_kv.inc, capi_kv_preempt.inc), step.inc and alone.inc (capi_step.inc), info.inc and admit.inc (capi_control.inc)
#include <algorithm>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <functional>
#include <list>
#include <map>
#include <memory>
#include <string>
#include <vector>
#include "common/env.h"
#include "common/kv_order.h"
#include "models/qfn/kv_evict.h"

static int fails = 0;
#define EXPECT(c) do { if (!(c)) { printf("FAIL line %d: %s\n", __LINE__, #c); fails++; } } while (0)
#define CHECK(c, ...) do { if (!(c)) { printf(__VA_ARGS__), printf("\n"), abort(); } } while (0)
constexpr int MAXP = 17, MAXM = 8, EOS = 2, PERIOD = 64;
static int KB = 3;  // drafts of a step
struct Seg { int t0 = 0, t1 = 0; std::vector<int> v; };
struct State { int pos = 0, kind = 0; };
struct Worker {  // the pool: one number per position
    using BiasMap = int;
    std::vector<int> row;
    int periods() const { return row.size() / PERIOD; }
    int kv_ram_periods() const { return periods(); }
    bool kv_stream() const { return true; }
    void kv_move(int from, int to, int n) { memmove(&row[to * PERIOD], &row[from * PERIOD], n * sizeof(int)); }
    void set_kv_active(long long) {}
    void set_kv_top(int) {}
    void kv_claim(int) {}
    void use_slot(int, int) {}
};
#include "structs.inc"
struct FE {
    int ng = 1, k = KB, ctx = 1 << 20, period = PERIOD, reserve = PERIOD, np = 0, np_cap = 0, cs = 0, max_pf = 8, pp_idle_polls = 0;
    unsigned long long pause_tick = 0;
    long long n_move = 0, n_grow = 0, n_pause = 0, n_resume = 0, n_slot_evict = 0;
    size_t budget = 1;
    int archive = 1 << 30;  // the longest conversation it has room for
    bool log = false, batch_api = true;
    std::vector<Worker*> W;
    std::vector<Slot> sl;
    std::list<Conv> convs;
    struct Pf { int slot, n = 0; bool job = false; };
    std::list<Pf> pfs;
    struct Pph { void* st = nullptr; int slot = -1, t1 = 0; } *pph = nullptr;
    void *ppb = nullptr, *bin = nullptr;
    std::function<void(int)> job;
    void run(const char*) { job(0); }
    static double now_ms() { return 0; }
    Slot& S() { return sl[cs]; }
    void bind(int s) { cs = s; }
    void drain() {}
    void bdrop() {}
    void ppb_settle() {}
    void ppb_quiesce(int, bool) {}
    void pp_quiesce() {}
    void reclaim_idle() {}
    void pre_archive() {}
    void admit_place(int, int, int, const std::vector<int>&) {}
    void evict_slot(int s, bool, const char*) { sl[s] = Slot{}; }
    bool sync(int s, int upto, bool) {  // rows into the archive
        Slot& q = sl[s];
        if (upto > archive) return false;
        auto g = std::make_shared<Seg>();
        g->t1 = upto, g->v.assign(&W[0]->row[q.base * PERIOD], &W[0]->row[q.base * PERIOD] + upto);
        q.conv->segs = {g}, q.conv->kv_n = upto;
        return true;
    }
    void xfer_part(const Seg& g, int base, int, int, int n) { std::copy(g.v.begin(), g.v.begin() + n, &W[0]->row[base * PERIOD]); }
#include "fe.inc"
};
#include "info.inc"
#include "admit.inc"
struct CpHostHold { CpHostHold(FE*, int, const char*) {} };
static int brows(FE*, const Slot&, int kb, int& lim, int) { return lim = kb, kb + 1; }
static int ppb_con_step(FE*, int, int*) { return 0; }
#include "alone.inc"  // qe_spec_step's first lines, for a slot that steps alone; then 0 tokens without room, as spec_step_impl
    const int need = (int)e->S().hist.size() + KB + 2;
    return need <= e->ctx && e->room_or_pause(e->cs, need, {e->cs}) ? out[0] = 7, 1 : 0;
}
static void who_steps(void* p, const int* slots, int n, int* out, int* cnt, std::vector<int>& run) {
    FE* e = (FE*)p;
    const int kb = KB;
    std::vector<int> lims, idx;
    const auto conb = [](const Slot&) { return false; };
#include "step.inc"
}

struct Pool {
    Worker w;
    FE e;
    int ended = 0, over = 0, asleep = 0, mute = 0;
    std::map<int, int> got;
    ~Pool() { EXPECT(!mute || !printf("%d times without a token and not reported as paused\n", mute)); }
    explicit Pool(int periods, int slots) { w.row.assign(periods * PERIOD, -1), e.W = {&w}, e.sl.resize(slots), e.refresh_np(); }
    static int val(int s, int pos) { return (s + 1) * 1000000 + pos; }
    void put(int s, int base, int cap, int n, bool prompt = false) {  // a reply of n tokens, or a prompt that is being prefilled, in its region
        Slot& q = e.sl[s];
        e.convs.push_back({});
        q.conv = &e.convs.back(), q.conv->id = s, q.conv->slot = s, q.base = base, q.cap = cap, q.active = true, q.admit = s + 1, q.pending = prompt ? -1 : 5, q.hist.assign(n, 7);
        for (int i = 0; i < n; i++) w.row[base * PERIOD + i] = val(s, i);
        if (prompt) e.pfs.push_back({s});
    }
    bool whole(int s) const {  // its rows are its own
        const Slot& q = e.sl[s];
        for (int i = 0; !q.paused && i < (int)q.hist.size(); i++) if (w.row[q.base * PERIOD + i] != val(s, i)) return false;
        return true;
    }
    bool paused(int s) {  // as the server sees it
        long long o[7];
        return qe_slot_info(&e, s, o), o[6];
    }
    void step(std::vector<int> slots, int times) {  // as the server: all running replies in one batched step
        for (int t = 0; t < times; t++) {
            std::vector<int> out(64 * slots.size()), cnt(slots.size()), run;
            who_steps(&e, slots.data(), slots.size(), out.data(), cnt.data(), run);
            for (size_t i = 0; i < slots.size(); i++) if (cnt[i] == 1 && out[64 * i] == 7) run.push_back(slots[i]);
            for (int s : run) {  // the launch writes the rows of the step behind the slot's own, in the pool, and those of the draft layer's chain (k_bmeta_chain: 2 KB rows)
                Slot& q = e.sl[s];
                const int n = q.hist.size();
                over += n + 2 * KB > q.cap * PERIOD;
                for (int i = n; i < n + 2 * KB; i++) if (q.base * PERIOD + i < (int)w.row.size()) w.row[q.base * PERIOD + i] = val(s, i);
                q.hist.push_back(5), q.hist.push_back(5), got[s] += 2;
            }
            for (size_t i = 0; i < slots.size(); i++) {
                ended += cnt[i] == 1 && out[64 * i] == EOS;
                const bool on = std::count(run.begin(), run.end(), slots[i]);
                asleep += !on && !cnt[i];
                mute += !on && !cnt[i] && !paused(slots[i]);  // (without a token it is reported as paused, else the server ends it after 10 s)
            }
        }
    }
};

int main() {
    {   // two replies and a prompt fill the pool. Reply 0 stands before the prompt's region; reply 1 is the one to pause, and the archive has no room for it
        Pool p(100, 3);
        p.put(0, 0, 11, 641), p.put(2, 11, 49, 3000, true), p.put(1, 60, 40, 2400), p.e.archive = 1000;
        p.step({0, 1}, 200);
        const bool prompt = p.whole(2), other = p.whole(1);
        printf("nobody can be paused: reply 0 has %zu tokens in a region of %d, %d steps launched without room; the prompt's rows are %s\n", p.e.sl[0].hist.size(), p.e.sl[0].cap * PERIOD, p.over, prompt ? "its own" : "OVERWRITTEN");
        EXPECT(prompt && other && p.whole(0) && !p.over && !p.ended);
        EXPECT(p.got[0] >= 64 - MAXP - KB - 2 && p.asleep > 0);  // (what the region holds, its reserve, is used first)
        // the prompt is through, and its conversation rests: it makes room and the reply goes on where it was
        p.e.pfs.clear(), p.e.sl[2].active = false;
        const int had = p.got[0];
        p.step({0, 1}, 50);
        EXPECT(p.got[0] == had + 100 && p.whole(0) && p.whole(1) && !p.ended && !p.over);
    }
    {   // the archive has room for reply 1: it pauses, reply 0 takes what it held, and then nobody is left to pause: the same
        Pool p(100, 3);
        p.put(0, 0, 11, 641), p.put(2, 11, 49, 3000, true), p.put(1, 60, 40, 2400);
        p.step({0, 1}, 1600);
        printf("the other one is paused: reply 0 has %zu tokens in a region of %d, %d steps launched without room; the prompt's rows are %s\n", p.e.sl[0].hist.size(), p.e.sl[0].cap * PERIOD, p.over, p.whole(2) ? "its own" : "OVERWRITTEN");
        EXPECT(p.e.sl[1].paused && p.whole(2) && p.whole(0) && !p.over && !p.ended && p.asleep > 1600);
        p.e.pfs.clear(), p.e.sl[2].active = false;
        const int had = p.got[0];
        p.step({0, 1}, 50);
        EXPECT(p.got[0] == had + 100 && p.whole(0) && p.whole(1) && !p.ended && !p.over && !p.e.sl[1].paused);
    }
    for (const bool two : {false, true}) {  // a reply that steps alone, the only one or beside another (constrained): the same, it does not end after 10 s without a token
        Pool p(100, 3);
        p.put(0, 0, 11, 641), p.put(2, 11, 49, 3000, true), p.put(1, 60, 40, 2400, !two), p.e.archive = 1000, p.e.sl[0].con = true;
        p.step(two ? std::vector<int>{0, 1} : std::vector<int>{0}, 200);
        EXPECT((p.got[0] >= 64 - MAXP - KB - 2 && p.asleep > 0 && p.whole(2) && p.whole(0) && !p.over && !p.ended) || !printf("alone (%d others): %d tokens, %d ended\n", two, p.got[0], p.ended));
        p.e.pfs.clear(), p.e.sl[2].active = false;
        const int had = p.got[0];
        p.step({0}, 50);
        EXPECT(p.got[0] == had + 100 && p.whole(0) && !p.ended && !p.over);
    }
    {   // no prompt in flight: nothing will come free, the reply ends, as ever
        Pool p(51, 2);
        p.put(0, 0, 11, 640), p.put(1, 11, 40, 2400), p.e.archive = 1000;
        p.step({0, 1}, 1);
        EXPECT(p.ended > 0 && !p.over && p.whole(1));
    }
    for (const bool alone : {false, true}) {  // a reply waits close to the context's end; then the others are through and a step has more drafts, which the context does not hold: it waits no longer
        KB = 0;
        Pool p(100, 3);
        p.put(0, 0, 11, 641), p.put(2, 11, 49, 3000, true), p.put(1, 60, 40, 2400), p.e.archive = 1000, p.e.ctx = 690;
        p.step({0, 1}, 60);
        EXPECT(p.paused(0) && p.asleep > 0 && p.e.sl[0].hist.size() + 2 <= 690);
        KB = 3, p.e.pfs.clear(), p.e.sl[1].active = p.e.sl[2].active = false;
        const int ended = p.ended;
        int out[64];
        if (alone) p.e.bind(0), p.got[0] += qe_spec_step(&p.e, out);
        else p.step({0}, 1);
        EXPECT((!p.paused(0) && p.ended == ended + !alone) || !printf("the context's end, %s: %d ended, still waits\n", alone ? "alone" : "batched", p.ended - ended));
    }
    KB = 3;
    for (const int archive : {1000, 0}) {  // nobody can be paused, and prompts of 1400 tokens keep coming, two at a time, each read in 20 steps, then its reply of 10: one is always being read. Reply 0 gets its room all the same
        Pool p(57, 3);
        p.e.archive = archive, p.e.budget = archive > 0;
        p.put(0, 0, 11, 641);
        int left[3] = {}, run[3] = {}, prompts = 0, wait = 0, longest = 0;
        for (int t = 0; t < 4000 && p.e.sl[0].hist.size() < 2000; t++) {
            for (const int s : {1, 2}) {  // the server: qe_can_admit, and if nobody is paused qe_pause_for (each has waited longer than --pause-wait)
                if (left[s] || run[s]) continue;
                long long c[6];
                qe_pool_counters(&p.e, c);
                if (!qe_can_admit(&p.e, 1400) && (c[5] || !qe_pause_for(&p.e, 1400, 1))) continue;
                p.e.sl[s] = Slot{};
                if (!p.e.ensure_region(s, 1400, {s})) continue;
                p.put(s, p.e.sl[s].base, p.e.sl[s].cap, 1400, true), p.e.sl[s].admit = 10 + prompts, left[s] = prompts++ ? 20 : 10;
            }
            std::vector<int> on{0};
            for (const int s : {1, 2}) {
                if (left[s] && !--left[s]) run[s] = 10, p.e.sl[s].pending = 5, p.e.pfs.remove_if([&](auto& x) { return x.slot == s; });
                if (run[s]) on.push_back(s);
            }
            const int got = p.got[0];
            p.step(on, 1);
            wait = p.got[0] > got ? 0 : wait + 1, longest = std::max(longest, wait);
            for (const int s : {1, 2}) if (run[s] && !p.e.sl[s].paused && !--run[s]) p.e.sl[s].active = false;
        }
        printf("prompts keep coming, the archive %s: reply 0 has %zu tokens after %d prompts, its longest wait is %d steps\n", archive ? "is too small" : "is off", p.e.sl[0].hist.size(), prompts, longest);
        EXPECT(p.e.sl[0].hist.size() >= 2000 && longest <= 40 && p.whole(0) && !p.over && !p.ended);
    }
    printf("qfn_step_room: %s\n", fails ? "FAILED" : "ok");
    return fails != 0;
}
