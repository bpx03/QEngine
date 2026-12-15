// [dyn-slots-r0] The dynamic-slot decision (src/slot_policy.h) on a model of the slots: no GPU. The engine call site is
// acquire_slot (src/flash/flash_capi.cpp), Qwen4 and Flash-Next.
#include "slot_policy.h"
#include <cstdio>
#include <vector>

#define EXPECT(c) do { if (!(c)) { printf("FAIL line %d: %s\n", __LINE__, #c); fails++; } } while (0)
static int fails = 0;
using slotp::Pick;
using slotp::Why;

static slotp::In in(int A, int M, bool cfree, bool lfree, bool gfree, bool idle, bool cold, Why no_reuse = Why::NONE) {
    slotp::In x;
    x.claimed = A; x.max = M; x.claimed_free = cfree; x.lent_free = lfree; x.grow_free = gfree;
    x.idle_any = idle; x.idle_cold = cold; x.no_reuse = no_reuse;
    return x;
}
// [dyn-slots-r1fix] (review L5) slot views for the scan, as FE::slot_views fills them
static slotp::SlotView fr(bool claimed, int res = 0) { slotp::SlotView v; v.claimed = claimed; v.res = res; return v; }
static slotp::SlotView cv(unsigned long long used, double idle_s, int turns, long long tokens, int parked = 0, bool active = false,
                          bool protect = false) {
    slotp::SlotView v;
    v.conv = true; v.used = used; v.idle_s = idle_s; v.turns = turns; v.tokens = tokens; v.parked = parked; v.active = active;
    v.protect = protect;
    return v;
}
// the engine's glue (acquire_slot) on top of the scan: In from the views, the claimed count, the cache state, no_reuse
static slotp::Out pick(const std::vector<slotp::SlotView>& v, bool gfree, Why no_reuse, slotp::Scan* sc = nullptr) {
    const slotp::Scan c = slotp::scan(v, 10.0, 4096);
    if (sc) *sc = c;
    int A = 0;
    for (auto& x : v) A += x.claimed;
    return slotp::decide(in(A, (int)v.size(), c.cfree >= 0, c.lfree >= 0, c.lfree >= 0 && A < (int)v.size() && gfree, c.v_any >= 0,
                            c.v_cold >= 0, no_reuse));
}

int main() {
    {
        std::vector<slotp::SlotView> v(3);
        for (int i = 0; i < 3; i++) v[i].conv = true, v[i].idle_s = 60, v[i].turns = 3, v[i].tokens = 50000, v[i].used = (unsigned long long)(i + 1);
        v[0].back = 100, v[1].back = 900, v[2].back = 300;
        const auto s = slotp::scan(v, 10.0, 4096);
        EXPECT(s.v_any == 1 && s.v_cold == 1);
        for (auto& x : v) x.back = 0;
        const auto l = slotp::scan(v, 10.0, 4096);
        EXPECT(l.v_any == 0 && l.v_cold == 0);
    }
    // 1. a claimed slot without a conversation goes first (the bound slot at start, or after a reclaim)
    auto o = slotp::decide(in(1, 16, true, true, false, true, true));
    EXPECT(o.pick == Pick::TAKE_FREE && o.why == Why::FREE);
    // 2. not short: grow even with idle conversations around (the block is surplus)
    o = slotp::decide(in(3, 16, false, true, true, true, true));
    EXPECT(o.pick == Pick::GROW && o.why == Why::NOT_SHORT);
    // 3. short, nothing idle: grow (c4 / c8 all generating)
    o = slotp::decide(in(3, 16, false, true, false, false, false));
    EXPECT(o.pick == Pick::GROW && o.why == Why::ALL_BUSY);
    // 4. short, idle ones all warm (agents in a tool pause): grow
    o = slotp::decide(in(3, 16, false, true, false, true, false));
    EXPECT(o.pick == Pick::GROW && o.why == Why::WARM);
    // 5. short, a cold idle one (issue #86: the last one-shot request): reuse it, among the cold ones
    o = slotp::decide(in(1, 16, false, true, false, true, true));
    EXPECT(o.pick == Pick::REUSE && o.why == Why::COLD_IDLE && o.reuse_cold_only);
    // 5. at the max: reuse the LRU idle one, warm or not (2.0's eviction)
    o = slotp::decide(in(16, 16, false, false, false, true, false));
    EXPECT(o.pick == Pick::REUSE && o.why == Why::AT_MAX && !o.reuse_cold_only);
    o = slotp::decide(in(16, 16, false, false, true, true, true));  // (grow_free does not matter at the max)
    EXPECT(o.pick == Pick::REUSE && o.why == Why::AT_MAX);
    // 6. at the max, nothing idle: queue
    o = slotp::decide(in(16, 16, false, false, true, false, false));
    EXPECT(o.pick == Pick::QUEUE && o.why == Why::NONE);
    // lending off (PP stages, 1 slot, FLASH_SS_LEND=0): every slot is claimed, so A == M and no lent slot: 2.0's order
    // (FLASH_DYN_SLOTS=0 does not call decide: acquire_slot runs 2.0's own code)
    o = slotp::decide(in(4, 4, true, false, true, true, true));
    EXPECT(o.pick == Pick::TAKE_FREE);
    o = slotp::decide(in(4, 4, false, false, true, true, true));
    EXPECT(o.pick == Pick::REUSE);
    // A < M but no lent slot left (should not happen; defensive): never a grow
    o = slotp::decide(in(3, 4, false, false, true, false, false));
    EXPECT(o.pick == Pick::QUEUE);
    // M = 1: the one slot
    o = slotp::decide(in(1, 1, false, false, false, true, true));
    EXPECT(o.pick == Pick::REUSE && o.why == Why::AT_MAX);
    o = slotp::decide(in(1, 1, true, false, false, false, false));
    EXPECT(o.pick == Pick::TAKE_FREE);
    // [dyn-slots-r1fix] (review H1 / L4 / L2) a cold idle one that would not survive whole stays: grow instead
    o = slotp::decide(in(1, 16, false, true, false, true, true, Why::ARCHIVE_OFF));
    EXPECT(o.pick == Pick::GROW && o.why == Why::ARCHIVE_OFF);
    o = slotp::decide(in(1, 16, false, true, false, true, true, Why::KV_RAM));
    EXPECT(o.pick == Pick::GROW && o.why == Why::KV_RAM);
    o = slotp::decide(in(1, 16, false, true, false, true, true, Why::WRITE_REFUSED));  // cold idle, not archivable -> grow
    EXPECT(o.pick == Pick::GROW && o.why == Why::WRITE_REFUSED);
    o = slotp::decide(in(1, 16, false, true, false, true, true, Why::ARCHIVE_TIGHT));  // archive full / tiny
    EXPECT(o.pick == Pick::GROW && o.why == Why::ARCHIVE_TIGHT);
    o = slotp::decide(in(1, 16, false, true, false, true, true, Why::SCRATCH));
    EXPECT(o.pick == Pick::GROW && o.why == Why::SCRATCH);
    // ... but a claimed free slot, a free grow, all busy and all warm come first, and at the max 2.0's eviction stays
    o = slotp::decide(in(2, 16, true, true, false, true, true, Why::ARCHIVE_OFF));
    EXPECT(o.pick == Pick::TAKE_FREE);
    o = slotp::decide(in(2, 16, false, true, true, true, true, Why::ARCHIVE_OFF));
    EXPECT(o.pick == Pick::GROW && o.why == Why::NOT_SHORT);
    o = slotp::decide(in(16, 16, false, false, false, true, true, Why::ARCHIVE_OFF));
    EXPECT(o.pick == Pick::REUSE && o.why == Why::AT_MAX && !o.reuse_cold_only);
    o = slotp::decide(in(16, 16, false, false, false, false, false, Why::WRITE_REFUSED));
    EXPECT(o.pick == Pick::QUEUE);
    // A == M with a lent slot reported (inconsistent input): never a grow past the max
    o = slotp::decide(in(16, 16, false, true, true, true, true));
    EXPECT(o.pick == Pick::REUSE && o.why == Why::AT_MAX);
    o = slotp::decide(in(16, 16, false, true, true, false, false));
    EXPECT(o.pick == Pick::QUEUE);

    // warm: idle < t_warm and (came back before or long); one-shot short never; t_warm 0: never
    EXPECT(!slotp::warm(0.1, 1, 600, 10.0, 4096));     // issue #86: one-shot narrative request
    EXPECT(slotp::warm(4.9, 2, 6000, 10.0, 4096));     // agent in a 5 s tool pause
    EXPECT(slotp::warm(1.0, 1, 6056, 10.0, 4096));     // agent after its first turn (long system prompt)
    EXPECT(slotp::warm(1.0, 3, 300, 10.0, 4096));      // short chat that came back
    EXPECT(!slotp::warm(10.0, 3, 300, 10.0, 4096));    // idle as long as the state-block reclaim waits
    EXPECT(!slotp::warm(1.0, 3, 300, 0.0, 4096));      // off
    EXPECT(!slotp::warm(1.0, 3, 300, -1.0, 4096));     // negative: off
    EXPECT(slotp::warm(1.0, 1, 4096, 10.0, 4096));     // exactly warm_tokens: long
    EXPECT(!slotp::warm(1.0, 1, 4095, 10.0, 4096));
    EXPECT(slotp::warm(9.999, 2, 10, 10.0, 4096));     // 2 turns, idle just below t_warm
    EXPECT(!slotp::warm(9.999, 1, 10, 10.0, 4096));    // 1 turn: one-shot

    // [dyn-slots-r1fix] (review L5) the slot scan and the whole pick on slot models
    {
        slotp::Scan c;
        // free slots: the lowest claimed one; among lent ones the fewest resident groups, ties to the lowest
        c = slotp::scan({fr(false, 30), fr(true), fr(false, 10), fr(true), fr(false, 10)}, 10.0, 4096);
        EXPECT(c.cfree == 1 && c.lfree == 2 && c.lres == 10 && c.v_any < 0 && c.v_cold < 0);
        // cold / warm: LRU among all idle (v_any) and among the cold ones (v_cold)
        c = slotp::scan({cv(5, 2.0, 3, 300), cv(7, 0.5, 1, 600), cv(9, 0.2, 1, 500)}, 10.0, 4096);
        EXPECT(c.v_any == 0 && c.v_cold == 1);
        // generating and protected slots are never victims; a parked reply is warm (review M1) but stays evictable at the max
        c = slotp::scan({cv(1, 0, 1, 100, 0, true), cv(2, 5.0, 1, 100, 0, false, true), cv(3, 5.0, 1, 100, 1), cv(4, 5.0, 1, 100)}, 10.0, 4096);
        EXPECT(c.v_any == 2 && c.v_cold == 3);
        c = slotp::scan({cv(3, 5.0, 1, 100, 1)}, 10.0, 4096);
        EXPECT(c.v_any == 0 && c.v_cold < 0);
        // a warm conversation turns cold after t_warm
        c = slotp::scan({cv(3, 12.0, 4, 300)}, 10.0, 4096);
        EXPECT(c.v_cold == 0);
        // a taken slot without a conversation yet (active, conv null) is neither free nor a victim
        slotp::SlotView t = fr(true); t.active = true;
        c = slotp::scan({t}, 10.0, 4096);
        EXPECT(c.cfree < 0 && c.lfree < 0 && c.v_any < 0);

        // whole picks. issue #86 burst: slot 0 holds the last one-shot (cold), 15 lent, short -> reuse slot 0
        std::vector<slotp::SlotView> v(16, fr(false));
        v[0] = cv(9, 0.1, 1, 571);
        auto o = pick(v, false, Why::NONE, &c);
        EXPECT(o.pick == Pick::REUSE && o.why == Why::COLD_IDLE && c.v_cold == 0);
        // the same with the archive off, KV in RAM, or a refused write: grow into the lent block with the fewest groups
        v[3].res = 0; for (int i = 1; i < 16; i++) v[i].res = i == 3 ? 0 : 50;
        o = pick(v, false, Why::ARCHIVE_OFF, &c);
        EXPECT(o.pick == Pick::GROW && o.why == Why::ARCHIVE_OFF && c.lfree == 3);
        o = pick(v, false, Why::KV_RAM);
        EXPECT(o.pick == Pick::GROW && o.why == Why::KV_RAM);
        // not short: grow even with the cold idle one there
        o = pick(v, true, Why::NONE);
        EXPECT(o.pick == Pick::GROW && o.why == Why::NOT_SHORT);
        // a parked reply in slot 0: warm -> grow (review M1)
        v[0].parked = 1;
        o = pick(v, false, Why::NONE);
        EXPECT(o.pick == Pick::GROW && o.why == Why::WARM);
        // an agent in a tool pause (3 turns, 5 s idle): warm -> grow
        v[0] = cv(9, 5.0, 3, 6000);
        o = pick(v, false, Why::NONE);
        EXPECT(o.pick == Pick::GROW && o.why == Why::WARM);
        // protected source (fork from a resident checkpoint) generating nothing: not a victim -> grow (all busy)
        v[0] = cv(9, 0.1, 1, 571, 0, false, true);
        o = pick(v, false, Why::NONE);
        EXPECT(o.pick == Pick::GROW && o.why == Why::ALL_BUSY);
        // at the max (every slot claimed, 2 idle: warm LRU first): 2.0's LRU eviction, archive off or not
        std::vector<slotp::SlotView> m = {cv(4, 3.0, 5, 9000), cv(6, 0.2, 1, 100), cv(1, 0, 1, 100, 0, true)};
        o = pick(m, false, Why::ARCHIVE_OFF, &c);
        EXPECT(o.pick == Pick::REUSE && o.why == Why::AT_MAX && c.v_any == 0);
        // at the max, all generating: queue
        m = {cv(4, 0, 5, 9000, 0, true), cv(6, 0, 1, 100, 0, true)};
        o = pick(m, false, Why::NONE);
        EXPECT(o.pick == Pick::QUEUE);
        // lending off (every slot claimed): a free slot first, then 2.0's LRU
        m = {cv(4, 3.0, 1, 100), fr(true)};
        o = pick(m, false, Why::NONE, &c);
        EXPECT(o.pick == Pick::TAKE_FREE && c.cfree == 1);
    }
    // grow costs nothing: spare >= (claimed + 1) * per on the rank
    EXPECT(slotp::grow_free_rank(1000, 0, 5));         // nothing lendable
    EXPECT(slotp::grow_free_rank(710, 355, 1));        // 2 blocks fit in the spare
    EXPECT(!slotp::grow_free_rank(709, 355, 1));
    EXPECT(!slotp::grow_free_rank(-50, 355, 1));       // short
    EXPECT(slotp::why_text(Why::WARM)[0] != '?');
    EXPECT(slotp::why_text(Why::WRITE_ON_PATH)[0] != '?');

    // ---- [dyn-slots-r2fix] (review L4) the decision edges of acquire_slot / reclaim_idle / pre_archive
    // no_reuse before any write: archive off, KV in RAM with FLASH_DYN_KVRAM on / off, scratch
    EXPECT(slotp::no_reuse_for(false, false, true, false) == Why::ARCHIVE_OFF);
    EXPECT(slotp::no_reuse_for(false, true, true, true) == Why::ARCHIVE_OFF);
    EXPECT(slotp::no_reuse_for(true, true, true, false) == Why::NONE);      // KV in RAM, KVRAM on (R2 default): may reuse
    EXPECT(slotp::no_reuse_for(true, true, false, false) == Why::KV_RAM);   // KV in RAM, FLASH_DYN_KVRAM=0: 2.0 keeps it
    EXPECT(slotp::no_reuse_for(true, false, false, false) == Why::NONE);    // KV in VRAM: KVRAM does not matter
    EXPECT(slotp::no_reuse_for(true, false, true, true) == Why::SCRATCH);
    {   // the copy survives: aused + need + max(have + need, incoming) <= eff
        const size_t MB = 1 << 20;
        EXPECT(slotp::copy_fits(100 * MB, 0, 120 * MB, 0, 1000 * MB));               // 100 + 120 + 120 <= 1000
        EXPECT(!slotp::copy_fits(800 * MB, 0, 120 * MB, 0, 1000 * MB));              // 800 + 120 + 120 > 1000: tight before the write -> no write
        EXPECT(!slotp::copy_fits(900 * MB, 0, 120 * MB, 0, 1000 * MB));              // the write alone does not fit
        EXPECT(slotp::copy_fits(500 * MB, 125 * MB, 0, 0, 1000 * MB));               // whole copy already: room for one more of it
        // (M3) a short chat (125 MB copy) and a 100K RAG prompt whose checkpoints take ~600 MB: 2.0 kept the chat resident
        EXPECT(!slotp::copy_fits(500 * MB, 125 * MB, 0, 600 * MB, 1000 * MB));
        EXPECT(slotp::copy_fits(300 * MB, 125 * MB, 0, 600 * MB, 1000 * MB));
        EXPECT(!slotp::copy_fits(0, 0, 10, 0, 0));                                   // archive at 0 bytes
        // reuse precheck: tight first, then the request-path cap (per card), no cap < 0
        EXPECT(slotp::reuse_precheck(false, 0, 256 * MB) == Why::ARCHIVE_TIGHT);
        EXPECT(slotp::reuse_precheck(true, 300 * MB, 256 * MB) == Why::WRITE_ON_PATH);   // ~25K+ tokens unsynced: grow
        EXPECT(slotp::reuse_precheck(true, 120 * MB, 256 * MB) == Why::NONE);            // a one-shot's state: write it
        EXPECT(slotp::reuse_precheck(true, 0, 256 * MB) == Why::NONE);                   // whole copy (made in idle time)
        EXPECT(slotp::reuse_precheck(true, 5000 * MB, -1) == Why::NONE);                 // FLASH_DYN_WRITE_MB < 0: no cap
        // the KV-in-RAM reclaim: state-block rule only, one per pass, not under host pressure, copy survives, cap
        EXPECT(slotp::ram_reclaim_may(true, 0, false, true, false, 120 * MB, 256 * MB));
        EXPECT(!slotp::ram_reclaim_may(false, 0, false, true, false, 120 * MB, 256 * MB));   // not the state-block rule
        EXPECT(!slotp::ram_reclaim_may(true, 1, false, true, false, 120 * MB, 256 * MB));    // one per pass
        EXPECT(!slotp::ram_reclaim_may(true, 0, true, true, false, 120 * MB, 256 * MB));     // host pressure (L2)
        EXPECT(!slotp::ram_reclaim_may(true, 0, false, false, false, 120 * MB, 256 * MB));   // tight: no write, it stays (M2)
        EXPECT(!slotp::ram_reclaim_may(true, 0, false, true, false, 700 * MB, 256 * MB));    // large unsynced: pre_archive's chunks first
        EXPECT(slotp::ram_reclaim_may(true, 0, false, true, true, 700 * MB, 256 * MB));      // ... then it leaves synced
    }
    // fork turns (M4): a fork past the system end that keeps at least half of the source's conversation part
    EXPECT(slotp::inherit_turns(1500, 1500, 1700, 4) == 0);        // the #86 shared-system-prompt burst: fork at the system end
    EXPECT(slotp::inherit_turns(1503, 1500, 1700, 4) == 0);        // a few tokens past it (the user header): still unrelated
    EXPECT(slotp::inherit_turns(9000, 1500, 9400, 4) == 4);        // a client edits its own last message: keeps most
    EXPECT(slotp::inherit_turns(5250, 1500, 9000, 3) == 3);        // exactly half of the conversation part: kept
    EXPECT(slotp::inherit_turns(1500, 0, 30000, 4) == 0);          // no system end known: half of the whole source
    EXPECT(slotp::inherit_turns(1500, 0, 1600, 4) == 4);
    EXPECT(slotp::inherit_turns(0, 0, 0, 3) == 0);
    {   // pre_archive candidates: cold ones, long ones from half the warm time on, LRU first; parked / protected / active never
        std::vector<slotp::SlotView> v = {cv(5, 6.0, 1, 60000), cv(3, 2.0, 1, 60000), cv(9, 12.0, 3, 900)};
        EXPECT(slotp::prearch_pick(v, 10.0, 4096) == 0);   // slot 1 is long but idle < 5 s; slot 0 long, idle 6 s (early), LRU vs slot 2
        v[0].used = 10;
        EXPECT(slotp::prearch_pick(v, 10.0, 4096) == 2);   // slot 2 (cold: 12 s) is older now
        v = {cv(5, 6.0, 3, 3000)};
        EXPECT(slotp::prearch_pick(v, 10.0, 4096) == -1);  // a short agent in a tool pause: warm, not long -> not touched
        v = {cv(5, 11.0, 1, 600, 1)};
        EXPECT(slotp::prearch_pick(v, 10.0, 4096) == -1);  // parked
        v = {cv(5, 11.0, 1, 600, 0, true)};
        EXPECT(slotp::prearch_pick(v, 10.0, 4096) == -1);  // generating (or synced / paused: the caller marks them active)
        v = {cv(5, 11.0, 1, 600, 0, false, true)};
        EXPECT(slotp::prearch_pick(v, 10.0, 4096) == -1);  // protected
    }
    {   // [dyn-slots-r3] the grow pick: a backed lent block before an unbacked lazy one, fewest resident groups among equals
        slotp::SlotView a = fr(false, 40), b = fr(false, 0), c2 = fr(false, 10);
        b.backed = false;
        std::vector<slotp::SlotView> v = {cv(1, 3.0, 1, 100), a, b, c2};
        slotp::Scan sc = slotp::scan(v, 10.0, 4096);
        EXPECT(sc.lfree == 3 && sc.lres == 10);       // slot 2 holds no groups but has no memory: slot 3 (backed, 10)
        v[3].backed = false;
        sc = slotp::scan(v, 10.0, 4096);
        EXPECT(sc.lfree == 1);                        // the only backed lent block
        v[1].backed = false;
        sc = slotp::scan(v, 10.0, 4096);
        EXPECT(sc.lfree == 2 && sc.lres == 0);        // all unbacked: fewest groups (0), the lowest
    }
    {   // [dyn-slots-r3fix] (review M2 / L9) all-or-none back over N mock ranks
        struct Rank { bool can, map_ok, mapped = false; int moves = 0, unmaps = 0; };
        auto go = [](std::vector<Rank>& rk, int* phase) {
            return slotp::back_all_or_none(
                (int)rk.size(), [&](std::vector<char>& ok) { for (size_t r = 0; r < rk.size(); r++) ok[r] = rk[r].can; },
                [&](std::vector<char>& ok) {
                    for (size_t r = 0; r < rk.size(); r++) { rk[r].moves++; rk[r].mapped = rk[r].map_ok; ok[r] = rk[r].map_ok; }
                },
                [&] { for (auto& x : rk) { x.unmaps++; x.mapped = false; } }, phase);
        };
        int ph = -1;
        std::vector<Rank> rk = {{true, true}, {true, true}, {true, true}};
        EXPECT(go(rk, &ph) == -1 && ph == 0 && rk[0].mapped && rk[1].mapped && rk[2].mapped && rk[0].unmaps == 0);  // all yes: backed
        rk = {{true, true}, {false, true}};
        EXPECT(go(rk, &ph) == 1 && ph == 1);
        EXPECT(rk[0].moves == 0 && rk[1].moves == 0 && !rk[0].mapped);  // one rank says no: nobody moves or maps (the M2 thrash)
        rk = {{true, true}, {true, false}, {true, true}};
        EXPECT(go(rk, &ph) == 1 && ph == 2);                          // a map fails after the question: undone everywhere
        EXPECT(!rk[0].mapped && !rk[2].mapped && rk[0].unmaps == 1 && rk[1].unmaps == 1 && rk[2].unmaps == 1);
        rk = {{false, true}, {false, true}};
        EXPECT(go(rk, &ph) == 0 && ph == 1);                          // the first refusing rank is reported
        EXPECT(slotp::first_refusal({1, 1, 0, 0}) == 2 && slotp::first_refusal({1}) == -1 && slotp::first_refusal({}) == -1);
    }
    {   // (review L5) the fallback when a lazy block cannot be backed: whole first, then R2-checked, LRU order given
        using F = slotp::FbCand;
        auto f = [](int s, bool w, bool p) { F x; x.slot = s; x.whole = w; x.precheck = p; return x; };
        EXPECT(slotp::lazy_fallback_pick({f(3, false, true), f(5, true, false), f(1, true, true)}, true) == 5);  // the LRU whole one
        EXPECT(slotp::lazy_fallback_pick({f(3, false, false), f(4, false, true)}, true) == 4);   // passes the write cap / copy_fits
        EXPECT(slotp::lazy_fallback_pick({f(3, false, false), f(4, false, false)}, true) == -1); // none: queue (no on-path loss)
        EXPECT(slotp::lazy_fallback_pick({f(3, false, false), f(4, false, false)}, false) == 3); // archive off: LRU as at the max
        EXPECT(slotp::lazy_fallback_pick({}, false) == -1 && slotp::lazy_fallback_pick({}, true) == -1);
    }
    {   // (review L9) the load-time seed: lent0 and the seedable cache slots
        EXPECT(slotp::seed_lent0(true, true, 0b1110, 0b1011, 0) == 0b1010);   // released & backed, never the bound slot (0)
        EXPECT(slotp::seed_lent0(true, true, 0b1111, 0b1111, 2) == 0b1011);   // bound slot 2 excluded
        EXPECT(slotp::seed_lent0(true, false, 0b1111, 0b1111, 0) == 0);       // FLASH_SS_SEED=0
        EXPECT(slotp::seed_lent0(false, true, 0b1111, 0b1111, 0) == 0);       // lending off
        // cache slots: 2 plain, then 2 in block 1 (live), 2 in block 2 (unbacked: not live), 1 in block 0 (bound: not live)
        const std::vector<int> ss = {-1, -1, 1, 1, 2, 2, 0};
        const std::vector<char> live = {0, 0, 1, 1, 0, 0, 0};
        EXPECT((slotp::seedable_slots(ss, live) == std::vector<int>{0, 1, 2, 3}));
        EXPECT(slotp::seedable_slots({}, {}).empty());
    }
    {   // [dyn-slots-r4] Inkling: one budget for ring sets and pool rows (256 MB steps of 8,192 rows, 320 MB ring sets)
        const size_t MB = 1ull << 20, ring = 320 * MB, step = 256 * MB;
        const size_t budget = ring + 15 * step;   // one ring set + 15 steps (122,880 rows) mapped at load
        EXPECT(slotp::pool_rows_at(budget, 1, ring, step, 8192, 122880) == 122880);
        EXPECT(slotp::pool_rows_at(budget, 2, ring, step, 8192, 122880) == 106496);   // 4,160 - 640 = 3,520 MB: 13 whole steps
        EXPECT(slotp::pool_rows_at(budget, 8, ring, step, 8192, 122880) == 49152);    // 4,160 - 2,560 = 1,600 MB: 6 whole steps
        EXPECT(slotp::pool_rows_at(budget, 0, ring, step, 8192, 122880) == 122880);   // capped at the reserve
        EXPECT(slotp::pool_rows_at(ring, 2, ring, step, 8192, 122880) == 0);          // nothing left
        EXPECT(slotp::pool_rows_at(budget, 1, ring, 0, 8192, 122880) == 0);           // (degenerate step)
        EXPECT(slotp::lazy_fit(53248, 8 * 262144LL, false) && !slotp::lazy_fit(65536, 65536, false) && slotp::lazy_fit(65536, 65536, true));
        EXPECT(slotp::pool_for_busy(57344, 122880) == 122880 && slotp::pool_for_busy(57344, 49152) == 57344);
    }
    {   // [dyn-slots-r5] 27B: the pool ceiling on a card with nb slots backed (64 MB chunks, 17 KB per token, 110 MB slots)
        const size_t MB = 1ull << 20, ch = 64 * MB, tb = 17408, sb = 110 * MB, end = 64 * ch;   // 4 GB mapped at start
        EXPECT(slotp::pool_ceiling_card(end, 1, sb, ch, tb) == end / tb);                    // one slot: the start's pool
        EXPECT(slotp::pool_ceiling_card(end, 2, sb, ch, tb) == 62 * ch / tb);                // 4,096 - 110 MB: 62 whole chunks
        EXPECT(slotp::pool_ceiling_card(end, 3, sb, ch, tb) == 60 * ch / tb);                // - 220 MB: 60 chunks
        EXPECT(slotp::pool_ceiling_card(sb, 3, sb, ch, tb) == 0);                            // nothing left
        EXPECT(slotp::pool_ceiling_card(end, 2, sb, 0, tb) == 0 && slotp::pool_ceiling_card(end, 2, sb, ch, 0) == 0);
    }
    {   // [dyn-slots-r45fix] (review H1) 27B can_admit: the pool with only the active slots + the new one backed
        // one card (r5_dyn_s1): 204,800 with 1 backed, ~136K with 8 idle conversations backed
        EXPECT(slotp::admit_pool(136192, 136192, 204800) == 204800);   // nothing active: the one-slot pool (was 136,192: refused)
        EXPECT(slotp::admit_pool(136192, 136192, 194560) == 194560);   // one active + the new one
        EXPECT(slotp::admit_pool(120000, 136192, 204800) == 188608);   // 16,192 taken by VRAM pressure stay subtracted
        EXPECT(slotp::admit_pool(136192, 136192, 136192) == 136192);   // every backed slot runs: no more room
        EXPECT(slotp::admit_pool(136192, 136192, 100000) == 136192);   // (never below the pool now)
        // (review M3) every grow reason needs held + new <= the ceiling with one more slot backed
        EXPECT(slotp::grow_keeps_all(140000, 8192, 150000) && !slotp::grow_keeps_all(145000, 8192, 150000));
        EXPECT(slotp::grow_keeps_all(0, 150000, 150000) && !slotp::grow_keeps_all(1, 150000, 150000));
        // (review H1 / L7) give_back's skip rule: keep, selected, not backed, allocated at load, busy or holding: never
        EXPECT(slotp::give_back_may(false, false, true, true, false));                  // an empty lazy slot, slot 0 included
        EXPECT(!slotp::give_back_may(true, false, true, true, false));                  // the caller's slot
        EXPECT(!slotp::give_back_may(false, true, true, true, false));                  // the selected slot
        EXPECT(!slotp::give_back_may(false, false, false, true, false));                // already given back
        EXPECT(!slotp::give_back_may(false, false, true, false, false));                // allocated at load (no range)
        EXPECT(!slotp::give_back_may(false, false, true, true, true));                  // holds / runs / archives something
        // (review M1) the slot a failed start selects again
        EXPECT(slotp::restore_pick(3, 5, true, true) == 3);     // its previous slot, still backed (a caller steps it)
        EXPECT(slotp::restore_pick(3, 5, false, true) == 0);    // given back while empty: slot 0
        EXPECT(slotp::restore_pick(3, 5, false, false) == 5);   // slot 0 given back too: the start's own slot stays
        EXPECT(slotp::restore_pick(-1, 5, false, true) == 5 && slotp::restore_pick(5, 5, true, true) == 5);
    }
    {   // [dyn-slots-r45fix] Inkling: the refused-grow pick (review L5), the lazy fit's conv states (L2), the 2.0 fit start (L4)
        using F = slotp::FbCand;
        auto f = [](int s, bool w, bool p) { F x; x.slot = s; x.whole = w; x.precheck = p; return x; };
        EXPECT(slotp::ink_refused_pick({f(3, false, false), f(4, false, false)}, true, true) == -1);   // busy: wait (no loss)
        EXPECT(slotp::ink_refused_pick({f(3, false, false), f(4, false, false)}, true, false) == 3);   // nothing runs: LRU, as 2.0
        EXPECT(slotp::ink_refused_pick({f(3, false, false), f(4, true, false)}, true, true) == 4);     // a whole one first
        EXPECT(slotp::ink_refused_pick({f(3, false, false)}, false, true) == 3);                        // archive off: LRU
        EXPECT(slotp::ink_refused_pick({}, true, false) == -1);
        const size_t cb = 3811840;   // 62 applications x 6 x (KVD + H) x 4 bytes (~3.8 MB)
        EXPECT(slotp::ink_unringed_conv(8, 0, cb) == 7 * cb);   // one ring set at load: 7 slots' conv states
        EXPECT(slotp::ink_unringed_conv(8, 7, cb) == 0);        // every ring set charged (they include the conv states)
        EXPECT(slotp::ink_unringed_conv(1, 0, cb) == 0);
        EXPECT(slotp::ink_fit_start(8, true, false, false, false) == 2);    // one card, not lazy, short pool: 2.0's 2
        EXPECT(slotp::ink_fit_start(8, true, false, false, true) == 8);     // all 8 fit with the whole context
        EXPECT(slotp::ink_fit_start(8, true, true, false, false) == 8);     // INK_SLOTS set
        EXPECT(slotp::ink_fit_start(8, true, false, true, false) == 8);     // lazy
        EXPECT(slotp::ink_fit_start(8, false, false, false, false) == 8);   // tensor parallel
        EXPECT(slotp::ink_fit_start(2, true, false, false, false) == 2);
        // (review L11) the head-region chunk of a pool row: POOL = 4 chunks of 8,192 rows per head region
        EXPECT(slotp::head_chunk(0, 4, 0, 8192) == 0 && slotp::head_chunk(0, 4, 8191, 8192) == 0 && slotp::head_chunk(0, 4, 8192, 8192) == 1);
        EXPECT(slotp::head_chunk(1, 4, 0, 8192) == 4 && slotp::head_chunk(2, 4, 3 * 8192, 8192) == 11);
        // release above rows r (pool_unmap_above): chunks [h*cpr + r/pg, h*cpr + live/pg) of each region, none of the next
        EXPECT(slotp::head_chunk(1, 4, 2 * 8192, 8192) == 6 && slotp::head_chunk(1, 4, 4 * 8192, 8192) == 8);
        // (Inkling pick) one card, 8 slots, 3 backed and idle one-shots (cold), the pool short for a grow: reuse the LRU cold one
        std::vector<slotp::SlotView> v(8);
        for (int i = 0; i < 8; i++) {
            v[i].claimed = v[i].backed = i < 3;
            v[i].conv = i < 3;
            v[i].turns = 1, v[i].tokens = 300, v[i].idle_s = 1.0, v[i].used = 10 - i;
        }
        const slotp::Scan sc = slotp::scan(v, 10.0, 4096);
        EXPECT(sc.cfree < 0 && sc.lfree == 3 && sc.v_cold == 2 && sc.v_any == 2);
        slotp::In x;
        x.claimed = 3, x.max = 8, x.lent_free = true, x.grow_free = false, x.idle_any = true, x.idle_cold = true;
        slotp::Out d = slotp::decide(x);
        EXPECT(d.pick == slotp::Pick::REUSE && d.reuse_cold_only);
        x.grow_free = true;   // the pool keeps every resident row and the new one: grow
        d = slotp::decide(x);
        EXPECT(d.pick == slotp::Pick::GROW && d.why == slotp::Why::NOT_SHORT);
    }
    // incoming states (M3): system end + periodic (<= keep) + prompt end - 1 (>= end_cut) + prompt end + message starts
    EXPECT(slotp::incoming_states(600, 8192, 3, 4096, 2) == 4);
    EXPECT(slotp::incoming_states(100000, 8192, 3, 4096, 2) == 8);   // 1 + 3 + 1 + 1 + 2
    EXPECT(slotp::incoming_states(20000, 8192, 3, 4096, 0) == 5);    // 1 + 2 + 1 + 1
    EXPECT(slotp::incoming_states(20000, 0, 3, 4096, 0) == 3);       // FLASH_CKPT=0

    if (fails) { printf("slot_policy_unit: %d FAILED\n", fails); return 1; }
    printf("slot_policy_unit: all passed\n");
    return 0;
}
