// CPU-only unit test of the Qwen4 expert-tier plan (src/models/qfn/tier_disk.h, [disk-tier-r0]): 16 / 24 / 32 / 64 GiB hosts and our
// 251 GiB host, 8 / 12 / 24 GB cards, Linux, a cgroup limit and a WDDM pin cap. QE_DISK_TIER_TABLE=1 prints the table.
// Rules checked: the plan never refuses (the tier is at least its floor, the rest is counted on disk); from 48 GB up the
// plan is host_budget.h's decision (no disk unless host_budget.h itself warns that the experts do not fit); hosts that fit
// today need no disk; small hosts get a tier that a desktop can still live with. [disk-tier-r01fix] the production floor
// (floor_experts, the formula flash_capi.cpp uses), 48-63 GB and 125 GB plans against host_budget.h, the FLASH_KV=ram pool,
// cgroup levels, pin cap below the engine buffers, FLASH_DISK_RAM_GB=0, an 8 GB host, INT6 units.
#include "models/qfn/tier_disk.h"
#include "models/qfn/tier_disk_io.h"  // ([q4-two-small-r3fix] PairRunner)

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <thread>

static int fails = 0;
#define EXPECT(c)                                                                         \
    do {                                                                                  \
        if (!(c)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); fails++; } \
    } while (0)

using namespace qe_disktier;
using qe_hostbudget::GB;

static const double GiB = 1073741824.0;
static const double kUnit = 4 * 405504.0;            // one Qwen4 routed expert (INT4 A-KF: 4 groups)
static const double kUnit6 = 4 * 602112.0;           // [q35-int6] one INT6 routed expert
static const double kRouted = 41.0 * 256 * kUnit;    // 40 layers + MTP
static const double kNgram = 20.8e9;                 // INT8 n-gram table
static const double kFixed = 1.02e9 + 1.02e9;        // embeddings + the two-stage head's rows

// cold bytes measured on the emulated cards (8 GB card ~0.2 GB resident, 12 GB ~1.9 GB, 24 GB: all resident)
static double cold_of(int card) { return card <= 8 ? kRouted - 0.2e9 : card <= 12 ? 14.7e9 : 0.0; }

static In host(double total_gib, int card, bool ngram_pinned = false) {
    In in;
    in.total = total_gib * GiB;
    in.avail = in.total * 0.8;  // a desktop at start: 20 % in use
    in.fixed = kFixed;
    in.ngram = kNgram;
    in.ngram_pinned = ngram_pinned;
    in.cold = cold_of(card);
    in.unit = kUnit;
    in.floor = (double)floor_experts(256, 8, 16 * 3) * kUnit;  // the production floor: 16 slots x 3 verify rows (MTP k = 2)
    return in;
}

// host_budget.h's own expert decision for the same inputs (the >= 48 GB rule): experts do not fit its room or the pin cap
static bool hb_short(const In& in) {
    qe_hostbudget::In h;
    h.total = in.total;
    h.avail = in.avail;
    h.cg_limit = in.cg_limit;
    h.cg_anon = in.cg_anon;
    h.reserve = in.reserve;
    h.base = in.base >= 0 ? in.base : 6 * GB;
    h.fixed = in.fixed;
    h.experts = in.cold;
    h.pin_cap = in.pin_cap;
    h.qfn = true;
    const qe_hostbudget::Out o = qe_hostbudget::plan(h);
    return o.room - in.cold < 0 || (in.pin_cap > 0 && in.pin_cap - in.fixed - in.cold < 0);
}

static void row(const char* name, const In& in, const Out& o) {
    if (!getenv("QE_DISK_TIER_TABLE")) return;
    qe_hostbudget::In h;
    h.total = in.total;
    h.cg_limit = in.cg_limit;
    const double tot = qe_hostbudget::eff_total(h);  // (review N2: the effective MemTotal, cgroup included)
    printf("| %-28s | %5.1f | %5.1f | %5.1f | %5.1f | %6.1f | %5.1f | %5lld | %5lld | %5lld | %-17s |\n", name, tot / GB, o.reserve / GB,
           o.base / GB, o.margin / GB, o.room / GB, o.tier / GB, o.n_cold, o.n_ram, o.n_disk, o.bound.c_str());
}

int main() {
    if (getenv("QE_DISK_TIER_TABLE"))
        printf("| host / card | MemTotal GB | reserve | base | margin | room | tier GB | cold | RAM | disk | bound |\n|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|\n");
    // the scaled reserve / base: today's values from 48 GB up, lower and continuous below
    EXPECT(scaled_reserve(48 * GB) == qe_hostbudget::default_reserve(48 * GB));
    EXPECT(scaled_reserve(64 * GiB) == qe_hostbudget::default_reserve(64 * GiB));
    EXPECT(scaled_reserve(251 * GiB) == qe_hostbudget::default_reserve(251 * GiB));
    EXPECT(scaled_base(64 * GiB) == 6 * GB && scaled_base(48 * GB) == 6 * GB);
    EXPECT(std::fabs(scaled_reserve(48 * GB - 1) - 8 * GB) < 1e3 && std::fabs(scaled_base(48 * GB - 1) - 6 * GB) < 1e3);
    EXPECT(scaled_reserve(8 * GB) == 5 * GB && scaled_base(8 * GB) == 3.5 * GB);
    EXPECT(tier_margin(16 * GiB) == 1.5 * GB && tier_margin(64 * GiB) == 0.08 * 64 * GiB);

    for (int card : {8, 12, 24})
        for (double t : {16.0, 24.0, 32.0, 64.0, 251.0}) {
            const bool ngp = t >= 64;  // host_budget.h pins the table from 64 GiB up (room after the experts holds it + 8 GB)
            In in = host(t, card, ngp);
            Out o = plan(in);
            char nm[64];
            snprintf(nm, sizeof nm, "Linux %3.0f GiB, %2d GB card", t, card);
            row(nm, in, o);
            // never refused: a tier of at least the floor (or all cold experts), the rest counted on disk
            EXPECT(o.tier >= std::min(in.cold, in.floor) - 1);
            EXPECT(o.n_ram + o.n_disk == o.n_cold);
            EXPECT(o.needed == (o.n_disk > 0));  // (review L3 / N3: counted in whole experts)
            if (card == 24) EXPECT(o.n_cold == 0 && !o.needed);
            if (t >= 64) EXPECT(!o.needed && o.n_disk == 0 && o.bound == "fits");  // fits today: no disk
            if (t == 16 && card <= 12) EXPECT(o.needed && o.n_disk > 0 && o.tier > 2 * GB && o.tier < 6 * GB);
            if (t == 24 && card == 8) EXPECT(o.needed && o.tier > 8 * GB && o.tier < 14 * GB);
            if (t == 24 && card == 12) EXPECT(o.tier > 8 * GB);
        }

    {  // a 16 GB cgroup on a big host (the gate's emulation): the cgroup decides, as on a real 16 GB box
        In in = host(251, 8);
        in.cg_limit = 16 * GiB;
        in.cg_anon = 0.5e9;
        Out o = plan(in);
        row("cgroup 16 GiB, 8 GB card", in, o);
        const Out r = plan(host(16, 8));
        EXPECT(o.needed && std::fabs(o.room - r.room) < 1e6 && o.n_disk > 0);
    }
    {  // MemAvailable short at start (a browser holds 10 GB of a 32 GiB host): the tier follows what is free now
        In in = host(32, 8);
        in.avail = 12 * GiB;
        Out o = plan(in);
        row("Linux 32 GiB, 12 GiB free", in, o);
        EXPECT(o.needed && o.bound == "free now");
    }
    {  // nothing free at all: never refused, the floor
        In in = host(16, 8);
        in.avail = 1 * GiB;
        Out o = plan(in);
        row("Linux 16 GiB, 1 GiB free", in, o);
        EXPECT(o.bound == "floor" && o.tier == in.floor && o.n_ram == 512 && o.n_disk == o.n_cold - 512);
    }
    {  // Windows 32 GiB: WDDM lets each card map ~90 % of half of RAM
        In in = host(32, 8);
        in.pin_cap = 0.9 * 16 * GiB;
        Out o = plan(in);
        row("Windows 32 GiB (pin cap)", in, o);
        EXPECT(o.needed && o.bound == "pin cap" && std::fabs(o.tier - (in.pin_cap - kFixed)) < 1);
        In l = host(32, 8);
        EXPECT(plan(l).tier >= o.tier);
    }
    {  // FLASH_DISK_RAM_GB caps the tier; explicit reserve / base win
        In in = host(64, 8, true);
        in.ram_cap = 4e9;
        Out o = plan(in);
        row("64 GiB, FLASH_DISK_RAM_GB=4", in, o);
        EXPECT(o.needed && o.bound == "FLASH_DISK_RAM_GB" && o.n_ram == (long long)(4e9 / kUnit));
        In u = host(16, 8);
        u.reserve = 2 * GB;
        u.base = 2 * GB;
        EXPECT(plan(u).reserve == 2 * GB && plan(u).base == 2 * GB && plan(u).tier > plan(host(16, 8)).tier);
    }
    {  // monotone: more host RAM never gives a smaller tier
        double prev = -1;
        for (double t = 8; t <= 96; t += 0.5) {
            const double v = plan(host(t, 8)).tier;
            EXPECT(v >= prev - 1);
            prev = v;
        }
    }
    {  // [review M1] the production floor: one layer + 64 at least (a prefill batch reads a whole layer through the gate, next to
       // the expert cache's copies in flight), two layers at most
        EXPECT(floor_experts(256, 8, 1 * 3) == 320);   // 1 slot: 2 x 8 x 3 = 48 -> one layer + 64
        EXPECT(floor_experts(256, 8, 7 * 3) == 336);   // 7 slots: 336
        EXPECT(floor_experts(256, 8, 11 * 3) == 512);  // 11 slots: 528 -> capped at 2 x NE
        EXPECT(floor_experts(256, 8, 16 * 3) == 512);  // the default 16 slots: 768 -> 512 (was 768 = 1.25 GB)
        EXPECT(floor_experts(256, 8, 32 * 3) == 512);  // 32 slots: 1536 -> 512 (was 2.5 GB)
        EXPECT(floor_experts(256, 8, 0) == 320);
        In in = host(16, 8);
        in.avail = 1 * GiB;  // a 16 GB host with 1 GB free: the floor, 0.83 GB pinned (was 1.25 GB, 32 slots 2.49 GB)
        in.floor = (double)floor_experts(256, 8, 32 * 3) * kUnit;
        const Out o = plan(in);
        EXPECT(o.bound == "floor" && o.n_ram == 512 && o.tier < 0.9e9);
        In z = host(16, 8);
        z.ram_cap = 0;  // FLASH_DISK_RAM_GB=0: the floor, never less
        EXPECT(plan(z).bound == "floor" && plan(z).n_ram == 512);
    }
    {  // [review M2 / M6] 48-63 GB and 125 GB: exactly host_budget.h's decision, whatever MemAvailable says at start
        int n = 0;
        for (double t : {48e9, 50e9, 52e9, 56e9, 60e9, 63.9e9, 64 * GiB, 125e9})
            for (double a : {0.3, 0.4, 0.5, 0.6, 0.7, 0.8})
                for (int card : {8, 12})
                    for (bool ngp : {false, true})
                        for (double kv : {0.0, 13.5e9}) {
                            In in;
                            in.total = t;
                            in.avail = a * t;
                            in.fixed = kFixed;
                            in.ngram = kNgram;
                            in.ngram_pinned = ngp;
                            in.pinned_other = kv;
                            in.cold = cold_of(card);
                            in.unit = kUnit;
                            in.floor = (double)floor_experts(256, 8, 48) * kUnit;
                            const Out o = plan(in);
                            EXPECT(o.hb_rule);
                            EXPECT(o.needed == hb_short(in));
                            EXPECT(!o.needed && o.n_disk == 0 && o.bound == "fits");  // a desktop's 16.4 GB of cold experts fit from 48 GB up
                            n++;
                        }
        EXPECT(n == 8 * 6 * 2 * 2 * 2);
        // host_budget.h itself short (a 48 GB host with a huge reserve): the tier follows its room, not MemAvailable
        In in = host(0, 8);
        in.total = 48e9;
        in.avail = 0.8 * 48e9;
        in.reserve = 33e9;
        const Out o = plan(in);
        EXPECT(hb_short(in) && o.needed && o.bound == "room" && std::fabs(o.tier - (48e9 - 33e9 - 6e9 - kFixed)) < 1e3);
        in.avail = 0.3 * 48e9;  // (free now only warns there)
        EXPECT(std::fabs(plan(in).tier - o.tier) < 1);
        // the pin cap below the experts at 64 GiB: host_budget.h warns, the tier takes what the cards may map
        In w = host(64, 8, true);
        w.pin_cap = 12e9;
        const Out ow = plan(w);
        EXPECT(hb_short(w) && ow.needed && ow.bound == "pin cap" && std::fabs(ow.tier - (12e9 - kFixed)) < 1);
    }
    {  // [review M3] the FLASH_KV=ram pool pinned at start comes off room, room now and the pin cap
        In a = host(24, 8), b = host(24, 8);
        b.pinned_other = 4e9;
        const Out oa = plan(a), ob = plan(b);
        EXPECT(std::fabs((oa.room - ob.room) - 4e9) < 1 && std::fabs((oa.room_now - ob.room_now) - 4e9) < 1 && ob.tier < oa.tier);
        In c = host(32, 8);
        c.pin_cap = 0.9 * 16 * GiB;
        In d = c;
        d.pinned_other = 3e9;
        EXPECT(std::fabs((plan(c).cap_left - plan(d).cap_left) - 3e9) < 1);
    }
    {  // [review M6] cgroups: the anonymous bytes decide "free now" (eff_avail), and of two levels the one with the least room
        // (host_mem.h cgroup_mem: that level's limit and anonymous bytes; here a 24 GiB own limit with 18 GiB in use vs a
        // 32 GiB parent with 10 GiB in use: the own level)
        In in = host(251, 8);
        in.cg_limit = 24 * GiB;
        in.cg_anon = 18 * GiB;
        const Out o = plan(in);
        EXPECT(o.bound == "free now" && std::fabs(o.room_now - (6 * GiB - o.margin - 1.5 * GB)) < 1e3);
        In p = host(251, 8);
        p.cg_limit = 32 * GiB;
        p.cg_anon = 10 * GiB;
        EXPECT(plan(p).tier > o.tier);
        row("cgroup 24 GiB, 18 GiB anon", in, o);
    }
    {  // [review M6] pin cap below the engine buffers: the floor, never a negative tier; the probe prints the signed value
        In in = host(32, 8);
        in.pin_cap = 1e9;
        const Out o = plan(in);
        EXPECT(o.cap_left < 0 && o.bound == "floor" && o.tier == std::min(in.cold, in.floor));
        EXPECT(probe(in, o).find("pin cap left -") != std::string::npos);
    }
    {  // [review M6 / N1] an 8 GB host: room negative, the floor; the probe's room is the signed sum of its terms
        In in = host(8, 8);
        const Out o = plan(in);
        EXPECT(o.room < 0 && o.bound == "floor" && o.needed);
        EXPECT(probe(in, o).find("room -") != std::string::npos);
    }
    {  // [review M6] INT6 units (602,112 B groups): counts follow the unit
        In in = host(16, 8);
        in.unit = kUnit6;
        in.cold = 40.0 * 256 * kUnit6;
        in.floor = (double)floor_experts(256, 8, 48) * kUnit6;
        const Out o = plan(in);
        EXPECT(o.n_cold == 10240 && o.n_ram + o.n_disk == 10240 && o.n_ram == (long long)std::floor(o.tier / kUnit6 + 1e-9));
    }
    {  // [review M6 / L2] replica inputs: the whole host's reserve passed in is kept (flash_capi.cpp passes it after the replica step)
        In in = host(64, 8, true);
        in.total = 40.5e9;  // a 64 GB host's share of 3 replicas
        in.avail = 30e9;
        in.reserve = 8e9;
        in.base = 6e9;
        const Out o = plan(in);
        EXPECT(o.reserve == 8e9 && o.base == 6e9);
    }
    {  // the line's probe part has no inf / nan
        In in = host(16, 8);
        const std::string s = probe(in, plan(in));
        EXPECT(s.find("inf") == std::string::npos && s.find("nan") == std::string::npos);
        if (getenv("QE_DISK_TIER_TABLE")) printf("\n%s\n", s.c_str());
    }
    {  // [disk-tier-r5b] one disk pass per prompt: big prefill batches only where the RAM tier cannot hold every routed expert
        const double routed = 40.0 * 256 * kUnit;
        for (int gb : {16, 24, 32}) {  // R0's tiers 3.4 / 10.0 / 16.4 GB: all below 16.6 GB of routed experts
            In in = host(gb, 8);
            in.cold = 1e15;  // (as flash_capi: the engine's plan_tier is sized with the cold experts unbounded)
            EXPECT(one_pass_likely(plan(in).tier, routed, kUnit, -1));
        }
        {  // a 64 GB host: the tier holds everything, no big batches
            In in = host(64, 8);
            in.cold = 1e15;
            EXPECT(!one_pass_likely(plan(in).tier, routed, kUnit, -1));
        }
        EXPECT(!one_pass_likely(-1.0, routed, kUnit, -1));             // no host plan
        EXPECT(!one_pass_likely(routed - 0.5 * kUnit, routed, kUnit, -1));  // short by less than one expert
        EXPECT(one_pass_likely(routed - 2.0 * kUnit, routed, kUnit, -1));
        EXPECT(!one_pass_likely(1e9, routed, kUnit, 0));               // FLASH_DISK_TIER=0
        EXPECT(one_pass_likely(1e15, routed, kUnit, 1));               // FLASH_DISK_TIER=1
    }
    {  // [disk-tier-r5bfix] (review L5) the one-pass rule's edges, its superset property, INT6, the engine conditions, the big batch
        const double routed = 40.0 * 256 * kUnit;
        // the exact boundary: tier + unit == routed is not likely (strict <), one byte less is
        EXPECT(!one_pass_likely(routed - kUnit, routed, kUnit, -1));
        EXPECT(one_pass_likely(routed - kUnit - 1.0, routed, kUnit, -1));
        // modes other than 0 / 1 are auto, in both rules (dt_decide reads FLASH_DISK_TIER the same way)
        EXPECT(one_pass_likely(1e9, routed, kUnit, 2) == one_pass_likely(1e9, routed, kUnit, -1));
        EXPECT(one_card_on(2, 5e9, 1e9, kUnit) == one_card_on(-1, 5e9, 1e9, kUnit));
        // dt_decide's one-card rule
        EXPECT(!one_card_on(-1, 0.0, 1e9, kUnit));                   // nothing host-backed
        EXPECT(!one_card_on(0, 20e9, 1e9, kUnit));                   // FLASH_DISK_TIER=0
        EXPECT(one_card_on(1, 1.0, 1e15, kUnit));                    // FLASH_DISK_TIER=1
        EXPECT(!one_card_on(-1, 20e9, -1.0, kUnit));                 // no host plan
        EXPECT(!one_card_on(-1, 1e9 + kUnit, 1e9, kUnit) && one_card_on(-1, 1e9 + kUnit + 1.0, 1e9, kUnit));
        // superset: whenever the tier turns on (one card, or two cards' process total) for some cold <= routed, the prediction made
        // before the budget was "likely", for INT4 and INT6 units (the engine passes the runtime group size)
        for (double unit : {kUnit, kUnit6}) {
            const double rt = 40.0 * 256 * unit;
            for (int mode : {-1, 0, 1, 2})
                for (double tier = -1.0; tier < rt * 1.2; tier += rt / 97.0)
                    for (double cold = 0.0; cold <= rt; cold += rt / 89.0) {
                        if (one_card_on(mode, cold, tier, unit)) EXPECT(one_pass_likely(tier, rt, unit, mode));
                        if (tp_decision(mode, cold, cold / 2, tier, unit) >= 1) EXPECT(one_pass_likely(tier, rt, unit, mode));
                        if (tp_decision(mode, cold, 0.0, tier, unit) >= 1) EXPECT(one_pass_likely(tier, rt, unit, mode));
                    }
        }
        // INT6: the same tier is likely against INT6's larger routed bytes where INT4's are held
        EXPECT(!one_pass_likely(17e9, routed, kUnit, -1) && one_pass_likely(17e9, 40.0 * 256 * kUnit6, kUnit6, -1));
        // H1: a 16 GB card with a 32 GB host is "likely" (tier 16.4 < 16.6 GB routed) while its real cold set (most experts resident:
        // e.g. 6 GB host-backed) leaves the tier off. The fix decides the big batch after the budget, so this miss costs nothing
        {
            In in = host(32, 16);
            in.cold = 1e15;
            const double tier = plan(in).tier;
            EXPECT(one_pass_likely(tier, routed, kUnit, -1));
            EXPECT(!one_card_on(-1, 6e9, tier, kUnit));
        }
        // the engine conditions (the shape is dt_decide's: tier_shape)
        EXPECT(tier_shape(1, false, false, 1, false, true) == 1);
        EXPECT(tier_shape(1, false, false, 1, false, false) == 1);   // (one card: a band arena does not matter to dt_decide)
        EXPECT(tier_shape(2, false, false, 1, false, true) == 2);
        EXPECT(tier_shape(2, false, false, 1, false, false) == 0);   // two cards with a band arena
        EXPECT(tier_shape(3, false, false, 1, false, true) == 0);
        EXPECT(tier_shape(1, true, false, 1, false, true) == 0);     // pipeline stage
        EXPECT(tier_shape(1, false, true, 1, false, true) == 0);     // shared expert views
        EXPECT(tier_shape(1, false, false, 2, false, true) == 0);    // two workers on the card
        EXPECT(tier_shape(1, false, false, 1, true, true) == 0);     // context-parallel worker (cp_on)
        EXPECT(pf_candidate_ok(1, true, true, true, 8192));
        EXPECT(!pf_candidate_ok(1, false, true, true, 8192));        // band arena
        EXPECT(!pf_candidate_ok(1, true, false, true, 8192));        // not a small card
        EXPECT(!pf_candidate_ok(1, true, true, false, 8192));        // FLASH_EC=0 / FLASH_EC_BUDGET=0: no budget, no dt_decide (L3)
        EXPECT(!pf_candidate_ok(1, true, true, true, 0));            // FLASH_DISK_PFB=0
        EXPECT(!pf_candidate_ok(0, true, true, true, 8192));
        // the big batch after the budget (M2): whole 2,048-row steps from the usual 6,144 rows while their bytes fit the room
        {
            const double per_row = 79.0 * 1024 + 9 * 4096;  // (buffers + the one-rank slot extension, per batch row)
            auto cost = [&](int r) { return (r - 6144) * per_row; };
            EXPECT(big_rows(6144, 10240, 2048, 1.1e9, cost) == 10240);    // the default 8192 fits a 1.1 GB room
            EXPECT(big_rows(6144, 18432, 2048, 1.1e9, cost) == 14336);    // FLASH_DISK_PFB=16384: capped, not a failed load
            EXPECT(big_rows(6144, 18432, 2048, 0.0, cost) == 6144);       // no room: the usual batch (the restore)
            EXPECT(big_rows(6144, 6144, 2048, 1e12, cost) == 6144);
            EXPECT(big_rows(6144, 10240, 2048, cost(8192), cost) == 8192);  // exactly fits
            EXPECT(big_rows(6144, 10240, 2048, cost(8192) - 1.0, cost) == 6144);
            EXPECT(big_rows(6144, 10240, 0, 1e12, cost) == 6144);
        }
    }
    {  // [q4-two-small-r3] two small cards: slots hold a rank's groups, reads per file run, the process tier split, the decision
        // make_plan's interleave on 2 cards with even weights: group k on card k % 2 (rank 0 groups 0 / 2, rank 1 groups 1 / 3)
        const int ne1 = 257, ng = 4;
        std::vector<int> gc(ne1 * ng);
        for (int k = 0; k < ne1 * ng; k++) gc[k] = k % 2;
        std::vector<int> pos;
        EXPECT(slot_layout(gc, 0, ne1, ng, pos) == 2);
        EXPECT(pos[0] == 0 && pos[1] == -1 && pos[2] == 1 && pos[3] == -1);
        EXPECT(slot_layout(gc, 1, ne1, ng, pos) == 2);
        EXPECT(pos[0] == -1 && pos[1] == 0 && pos[2] == -1 && pos[3] == 1);
        // one card (all groups rank 0, or no map): position = group, 4 per slot: the one-card layout, unchanged
        std::vector<int> one(ne1 * ng, 0);
        EXPECT(slot_layout(one, 0, ne1, ng, pos) == 4);
        for (int g = 0; g < 4; g++) EXPECT(pos[4 * 7 + g] == g);
        EXPECT(slot_layout({}, 0, ne1, ng, pos) == 4 && pos[5] == 1);
        // a 30 / 70 split (mixed pair): the slot is the largest local count
        std::vector<int> mix(ne1 * ng);
        for (int k = 0; k < ne1 * ng; k++) mix[k] = (k % 10) < 3 ? 0 : 1;
        EXPECT(slot_layout(mix, 0, ne1, ng, pos) == 3);  // (k % 10 < 3: groups 0..2 of expert 0)
        EXPECT(slot_layout(mix, 1, ne1, ng, pos) == 4);
        // read runs: one card, cold groups 0..3 (file = slot): one run of 4; a prefix 0..1: one run of 2
        {
            const int f[4] = {0, 1, 2, 3}, g[4] = {0, 1, 2, 3};
            auto r = read_runs(f, g, 0, 4);
            EXPECT(r.size() == 1 && r[0].c == 0 && r[0].n == 4);
            r = read_runs(f, g, 0, 2);
            EXPECT(r.size() == 1 && r[0].n == 2);
        }
        {  // a TP rank: file groups 0 / 2 at slot 0 / 1: two runs of one group (no read of the other rank's group 1)
            const int f[2] = {0, 2}, g[2] = {0, 1};
            auto r = read_runs(f, g, 0, 2);
            EXPECT(r.size() == 2 && r[0].c == 0 && r[0].n == 1 && r[1].c == 1 && r[1].n == 1);
        }
        {  // a 70 % rank holding groups 1, 2, 3 of an expert: one run of 3 (adjacent in both)
            const int f[3] = {1, 2, 3}, g[3] = {0, 1, 2};
            auto r = read_runs(f, g, 0, 3);
            EXPECT(r.size() == 1 && r[0].n == 3);
        }
        EXPECT(read_runs(nullptr, nullptr, 5, 0).empty());
        // the split: by host-backed bytes; nothing posted: 0
        EXPECT(rank_share(7.5e9, 15e9) == 0.5);
        EXPECT(rank_share(1e9, 4e9) == 0.25);
        EXPECT(rank_share(1e9, 0) == 0.0);
        // the decision: 2 x 8 GB in a 16 GB host (tier 3.4 GB, 15.2 GB host-backed): on; a 64 GB host's tier holds it: off;
        // forced on; off by FLASH_DISK_TIER=0; a card with no host-backed group: off (2); no plan: off
        EXPECT(tp_decision(-1, 15.2e9, 7.5e9, 3.4e9, kUnit) == 1);
        EXPECT(tp_decision(-1, 15.2e9, 7.5e9, 16.0e9, kUnit) == 0);
        EXPECT(tp_decision(-1, 15.2e9, 7.5e9, 15.2e9 - 0.5 * kUnit, kUnit) == 0);  // (short by less than an expert)
        EXPECT(tp_decision(1, 15.2e9, 7.5e9, 16.0e9, kUnit) == 1);
        EXPECT(tp_decision(0, 15.2e9, 7.5e9, 3.4e9, kUnit) == 0);
        EXPECT(tp_decision(-1, 2.8e9, 0.0, 1.0e9, kUnit) == 2);  // ([q4-two-small-r3fix] M4: on, that card writes / checks its part only)
        EXPECT(tp_decision(-1, 0.9e9, 0.0, 1.0e9, kUnit) == 0);  // (a card holds all, the other's host-backed bytes fit: off)
        EXPECT(tp_decision(-1, 15.2e9, 7.5e9, -1.0, kUnit) == 0);
        EXPECT(tp_decision(-1, 0.0, 0.0, 1.0e9, kUnit) == 0);
        // the rendezvous: two threads meet (same sum / min / meeting number), twice in a row (the retry's second start)
        {
            RankMeet m;
            for (int round = 0; round < 2; round++) {
                RankMeet::R a, b;
                std::thread t([&] { b = m.meet(2, 1, 3e9, [] { return false; }, 10.0); });
                a = m.meet(2, 0, 5e9, [] { return false; }, 10.0);
                t.join();
                EXPECT(a.ok && b.ok && a.sum == 8e9 && b.sum == 8e9 && a.min == 3e9 && b.min == 3e9 && a.gen == b.gen && a.gen == (unsigned)round + 1);
            }
            // the other rank never comes, the load stopped: an aborted result at once; then the timeout; then a clean meeting
            std::atomic<bool> stop{true};
            RankMeet::R r = m.meet(2, 0, 1e9, [&] { return stop.load(); }, 10.0);
            EXPECT(!r.ok && r.aborted);
            r = m.meet(2, 0, 1e9, [] { return false; }, 0.05);
            EXPECT(!r.ok && !r.aborted && r.timed_out);
            // ([q4-two-small-r3fix] L3) the late rank of the timed-out meeting: the same answer at once, not another full timeout
            {
                const auto t0 = std::chrono::steady_clock::now();
                r = m.meet(2, 1, 1e9, [] { return false; }, 30.0);
                EXPECT(!r.ok && r.timed_out && std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() < 1.0);
            }
            RankMeet::R a, b;
            std::thread t([&] { b = m.meet(2, 1, 2e9, [] { return false; }, 10.0); });
            a = m.meet(2, 0, 4e9, [] { return false; }, 10.0);
            t.join();
            EXPECT(a.ok && b.ok && a.sum == 6e9 && a.min == 2e9);
            EXPECT(!m.meet(3, 5, 1.0, [] { return false; }, 1.0).ok);  // (a rank outside the group)
            // (L3) a timed-out meeting whose late rank never comes (its attempt failed): the retry gate's reset() starts it clean
            r = m.meet(2, 0, 1e9, [] { return false; }, 0.05);
            EXPECT(r.timed_out);
            m.reset();
            std::thread t2([&] { b = m.meet(2, 1, 2e9, [] { return false; }, 10.0, 7.0); });
            a = m.meet(2, 0, 4e9, [] { return false; }, 10.0, 3.0);
            t2.join();
            EXPECT(a.ok && b.ok && a.sum == 6e9 && a.sum2 == 10.0 && b.sum2 == 10.0 && a.gen == b.gen);  // (L5: the second values)
        }
        // [q4-two-small-r3fix] L2: the ranks meet only when a tier is planned or forced
        EXPECT(!tp_meet_needed(-1, -1.0) && tp_meet_needed(-1, 3.4e9) && tp_meet_needed(1, -1.0) && !tp_meet_needed(0, 3.4e9));
        EXPECT(tp_decision(-1, 15.2e9, 7.5e9, -1.0, kUnit) == 0);  // (consistent: without a meeting the decision is off)
        // L5: the split by slot bytes: a 30 / 70 pair (slots of 3 and 4 groups) covers the same share of its host-backed experts
        {
            const double k0 = 2000, k1 = 2400, s0 = k0 * 3 * 405504.0, s1 = k1 * 4 * 405504.0, tier = 3e9;
            const double t0 = tier * rank_share(s0, s0 + s1), t1 = tier * rank_share(s1, s0 + s1);
            EXPECT(std::fabs(t0 / s0 - t1 / s1) < 1e-12 && std::fabs(t0 + t1 - tier) < 1.0);
        }
        // M2: the probe verdicts: kept only when no rank found a difference; a failed meeting counts as different
        {
            RankMeet pm;
            for (int bad1 : {0, 1}) {
                RankMeet::R a, b;
                std::thread t([&] { b = pm.meet(2, 1, (double)bad1, [] { return false; }, 10.0); });
                a = pm.meet(2, 0, 0.0, [] { return false; }, 10.0);
                t.join();
                // rank 0's own groups are equal in both rounds; it keeps the file only when rank 1's are too
                EXPECT(probe_keep(a, false) == (bad1 == 0) && probe_keep(b, bad1 != 0) == (bad1 == 0));
            }
            RankMeet::R to;
            to.timed_out = true;
            EXPECT(!probe_keep(to, false));
            RankMeet::R ok;
            ok.ok = true;
            EXPECT(probe_keep(ok, false) && !probe_keep(ok, true));
        }
        // L6: the shared file's lifecycle (SessState): two writers, the last one seals; an early release is not the last one out
        {
            SessState st;
            st.members = 2;
            st.users = 2;
            st.state = 2;
            EXPECT(!st.finish());  // (rank A done: not last)
            EXPECT(!st.leave());   // (rank A releases early, e.g. a card holding all its groups: B still holds it)
            EXPECT(st.finish());   // (rank B seals)
            st.state = 3;
            EXPECT(st.leave());    // (B out last: the lock and the descriptor go)
            // an early release of one writer while the other still writes, then the other's release: last, temp file removed
            SessState w;
            w.members = w.users = 2;
            w.state = 2;
            EXPECT(!w.leave() && w.leave());
            // L1: a read that fails before the seal marks the file for the sealing rank; after it, the rename is immediate
            SessState r;
            r.members = r.users = 2;
            r.state = 2;
            EXPECT(!r.read_failed() && r.bad);
            r.state = 3;
            EXPECT(r.read_failed());
            SessState u;
            u.state = 1;
            EXPECT(u.read_failed() && !u.bad);
            SessState f;
            f.state = -1;
            EXPECT(!f.read_failed());
            // a finish on a session that is not writing (reused / failed) never seals
            SessState q;
            q.members = 2;
            q.state = 1;
            EXPECT(!q.finish() && !q.finish());
        }
        // M1: one rank joins (reads the session under its lock, inside the global one) while the other rewrites it (under its lock):
        // every read sees a consistent (state, descriptor, table) triple
        {
            struct S {
                std::mutex mu;
                int state = 1, fd = 10;
                std::vector<uint64_t> sums = std::vector<uint64_t>(4096, 10);
            } ss;
            std::mutex gmu;
            std::atomic<bool> stop{false};
            std::atomic<int> bad{0}, seen{0};
            std::thread rw([&] {
                for (int i = 0; i < 20000; i++) {
                    std::lock_guard<std::mutex> l(ss.mu);
                    const int v = 11 + i;
                    ss.fd = -1;
                    ss.sums.assign(4096 + (i % 7), (uint64_t)v);
                    ss.fd = v;
                    ss.state = 2;
                }
                stop = true;
            });
            while (!stop.load()) {
                std::lock_guard<std::mutex> g(gmu);
                std::lock_guard<std::mutex> l(ss.mu);
                const int fd = ss.fd;
                const std::vector<uint64_t> c = ss.sums;
                if (fd < 0 || c.empty() || c.front() != (uint64_t)fd || c.back() != (uint64_t)fd) bad++;
                seen++;
            }
            rw.join();
            EXPECT(bad.load() == 0 && seen.load() > 0);
        }
        // L4: the pressure give-back: shares of the deficit; a rank at its floor hands its part to the other (no feedback: each
        // publishes only its own part's shortfall)
        {
            const double def = 1e9;
            EXPECT(pressure_give(def, 0.3, 0.0, 0.0) == 0.3e9);
            const double a_short = pressure_short(def * 0.3, 0.0);  // (rank A at its floor: gives nothing of its 0.3)
            EXPECT(a_short == 0.3e9);
            EXPECT(std::fabs(pressure_give(def, 0.7, a_short, 0.0) - 1e9) < 1.0);  // (B covers the whole deficit in one round)
            EXPECT(pressure_short(0.3e9, 0.5e9) == 0.0 && pressure_short(0.3e9, 0.1e9) == 0.2e9 && pressure_short(-1.0, 0.0) == 0.0);
            EXPECT(pressure_give(def, 0.7, 0.0, 0.7e9) == 0.0);  // (already on its way out)
        }
        // M3: the ranks' batch rows: own-memory 8,192 next to a tails rank dropped to 4,096: both 4,096; equal: no change
        {
            std::vector<std::pair<int, int>> r = {{8192, 8192}, {4096, 4096}};
            EXPECT(agree_rows(r) && r[0] == std::make_pair(4096, 4096) && r[1] == std::make_pair(4096, 4096));
            r = {{8192, 4096}, {8192, 4096}};
            EXPECT(!agree_rows(r) && r[0].first == 8192 && r[0].second == 4096);
            r = {{6144, 6144}, {8192, 4096}};
            EXPECT(agree_rows(r) && r[1] == std::make_pair(6144, 4096));
        }
        // N2: the paired reads run at once and both finish before run2 returns
        {
            PairRunner p;
            for (int i = 0; i < 100; i++) {
                std::atomic<int> n{0};
                std::atomic<bool> b_in{false}, both{false};
                p.run2([&] { for (int k = 0; k < 2000 && !b_in.load(); k++) std::this_thread::sleep_for(std::chrono::microseconds(50));
                             both = b_in.load(); n++; },
                       [&] { b_in = true; n++; });
                EXPECT(n.load() == 2 && both.load());
            }
        }
    }
    if (fails) {
        fprintf(stderr, "disk_tier_plan_unit: %d failures\n", fails);
        return 1;
    }
    printf("disk_tier_plan_unit: all passed\n");
    return 0;
}
