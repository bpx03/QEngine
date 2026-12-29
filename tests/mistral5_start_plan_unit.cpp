// The start on four cards of 16 to 32 GB (src/models/mistral5/memory_start.h): what gives way and in which order. No cards. The engine's bytes are those of memory_need.cuh (`m5_run --need GIB` prints
// them); here they are numbers, so that this test says what the plan does with them.
// Build: g++ -std=c++20 -I src tests/mistral5_start_plan_unit.cpp -o /tmp/sp && /tmp/sp
#include <cstring>

#include "models/mistral5/memory_start.h"
#include "models/mistral5/exchange_comm.h"

using namespace m5;
static int bad = 0, seen = 0;
static void chk(bool ok, const std::string& what) { seen++; if (!ok && bad++ < 20) printf("FAILED %s\n", what.c_str()); }
static double grows(int rows) { return rows * 4. / 4 + 3. * 132 / 4 + 66; }
static double pool(bool ram) { return 9. * (ram ? 136 : 660) / 4; }
// `m5_run --need` for four cards, GiB: 32 rows 14.268 (original mode 14.632), 8 rows 14.186 (14.550), with the K/V rows in host RAM 0.049 more
static StartNeed card(double free, bool original = false) { return {4, free, original ? 14.632 : 14.268, 0.082 / 24, 28 * 835584 / 1073741824., 18.25e6 / 1073741824., 9, 512, grows, pool, 0.049, 0.2}; }
// Conversations at once of 2.7.2 by the free memory (its start_plan with its numbers): 8 below the first value, 16 below the second, else 32. By mode and context: 65,536, 262,144, 1,048,576
static int talks272(double free, bool original, int want) {
    static const double from[2][3][2] = {{{14.62, 14.86}, {14.65, 14.89}, {14.80, 15.05}}, {{14.93, 15.17}, {14.96, 15.20}, {15.11, 15.36}}};
    const double* f = from[original][want > 262144 ? 2 : want > 65536];
    return free < f[0] ? 8 : free < f[1] ? 16 : 32;
}

int main() {
    // #191, 4 x RTX 3080 20 GB: all experts fit, and memory that three peers map ran out at 10 GB a card
    chk(experts_own_memory(4, true, true, 512, 512), "4 cards with peer access, whichever way the prompts go: experts that all fit are in memory of their card alone");
    chk(experts_own_memory(4, true, true, 480, 512) && experts_own_memory(2, false, true, 480, 512), "with experts in host RAM always");
    chk(!experts_own_memory(4, false, true, 512, 512) && !experts_own_memory(4, true, false, 512, 512), "without peer access, or without VMM, as before");
    chk(!experts_own_memory(3, true, true, 512, 512) && !experts_own_memory(2, true, true, 512, 512), "2 and 3 cards as before");
    const StartPlan def;
    const StartSet none;
    auto plan = [&](double free, int want, StartPlan p = StartPlan{}, StartSet s = StartSet{}, bool original = false) {
        const StartNeed n = card(free, original);
        const StartPlan q = start_plan(n, p, s, want);
        printf("%s\n", start_line(n, q, p, want).c_str());
        chk(!q.ok || start_gib(n, q) <= free + n.doubt + 7 * n.state + 1e-9, "the plan fits the card");
        chk(!q.ok || start_gib(n, q) <= free + 1e-9 || !start_fit(n, p, s, want).ok, "the margin is used only where nothing fits beside it");
        chk(q.ctx <= std::max((want + 4095) / 4096 * 4096, 8192) && q.ctx % 4096 == 0 && q.pool >= q.ctx, "context and pool");
        return q;
    };
    printf("-- 24 and 32 GB: nothing gives way\n");
    for (double f : {22.8, 23.1, 30.7}) for (int want : {262144, 1048576}) { const StartPlan p = plan(f, want); chk(p.ok && !p.small && !p.ram && p.rows == 32 && !p.cold && p.ctx == want, "a large card keeps the defaults"); }
    printf("-- 16 GB (15.08 usable, 0.75 reserve)\n");
    {
        const StartPlan p = plan(14.33, 262144);
        chk(p.ok && p.ram && p.rows == 32 && p.cache == 16384 && p.cold > 0 && p.cold <= COLD_MOST && p.ctx == 262144 && p.pool == PLAN_POOL, "16 GB: 262,144 tokens and a pool of a million");
        const StartPlan big = plan(14.33, 1048576);
        chk(big.ok && big.ctx == 1048576 && big.cold > p.cold && big.cold <= COLD_ASKED, "16 GB: a million tokens when asked for");
        const StartPlan o = plan(14.33, 262144, def, none, true);
        chk(o.ok && o.cold > p.cold && o.cold <= COLD_MOST && o.ctx >= 65536, "16 GB, original mode");
        const StartPlan res = plan(14.53, 262144);           // QE_RESERVE_GB=0.55
        chk(res.ok && res.cold < p.cold, "a smaller reserve, fewer cold experts");
    }
    printf("-- never fewer conversations at once than 2.7.2\n");
    for (bool original : {false, true}) for (int want : {65536, 262144, 1048576}) {
        int most = 0;
        for (int i = 1400; i <= 1600; i++) {
            const StartNeed n = card(i / 100., original);
            const StartPlan p = start_plan(n, def, none, want);
            chk(p.ok && p.rows >= talks272(i / 100., original, want), "conversations at " + std::to_string(i / 100.) + " GiB: " + std::to_string(p.rows));
            if (p.rows == 32) most = std::max(most, p.cold);
        }
        printf("  %s, %d tokens: 32 conversations with at most %d experts a layer in host RAM\n", original ? "original" : "fast", want, most);
    }
    {
        const StartPlan p = plan(14.8, 262144);              // 2.7.2: 16 conversations, no expert in host RAM
        chk(p.rows == 32 && p.cold <= 4, "14.8 GiB: 32 conversations and a few experts in host RAM");
    }
    printf("-- in between: each step only when the one before is not enough\n");
    int last = -1;
    int ctx = 1 << 30;
    for (double f = 30; f > 10; f -= 0.01) {
        const StartNeed n = card(f);
        const StartPlan p = start_plan(n, def, none, 262144);
        chk(p.ok && p.ctx == 262144, "a card that can hold the engine with experts in host RAM is not refused, and the context stays: " + std::to_string(f));
        chk(p.ctx <= ctx, "less memory, never a longer context: " + std::to_string(f)), ctx = p.ctx;
        const int level = p.cold > COLD_MOST ? 1000 + p.cold : p.pool < PLAN_POOL ? 400 : p.rows == 8 ? 300 : p.rows == 16 ? 200 : p.cold ? 100 + p.cold : p.cache < 32768 ? 2 : p.ram;
        chk(level >= last, "less memory never gives more: " + std::to_string(f));
        chk(p.cold == 0 || (p.ram && p.cache == std::max(8192, 512 * p.rows)), "cold experts come after the K/V rows and the row cache");
        chk(p.rows == 32 || p.cold > COLD_MOST - 8, "conversations give way last, when the experts are at their bound");
        chk(p.cold <= COLD_MOST || p.pool == p.ctx, "many cold experts only where the pool has given way");
        last = std::max(last, level);
    }
    printf("-- a guess that was too low: planned again with less, the context stays\n");
    for (double off : {0.1, 0.25, 0.5}) for (double f : {14.1, 14.33, 14.6}) {   // off: GiB that the card lacks against the guess; the second plan has 0.3 less a try (capi.cpp)
        double lack = 0;
        StartPlan p = plan(f, 262144);
        while (start_gib(card(f), p) + off > f && lack < 0.8) p = plan(f - (lack += 0.3), 262144);
        chk(start_gib(card(f), p) + off <= f && p.ctx == 262144, "0.1 to 0.5 GiB too low: still 262,144 tokens");
    }
    { StartPlan c; c.cold = 700; StartSet z; z.cold = true; chk(plan(14.33, 20000, c, z).cold == 512, "M5_COLD=700 is 512"); }
    printf("-- what is set stays\n");
    {
        StartPlan h; h.cold = 256; StartSet hc; hc.cold = true;
        chk(start_line(card(22.8), plan(22.8, 262144, h, hc), h, 262144).find("everything stays in VRAM") == std::string::npos, "M5_COLD=256: the line does not say that all of it is in VRAM");
        chk(start_line(card(22.8), plan(22.8, 262144), def, 262144).find("everything stays in VRAM") != std::string::npos, "a large card, nothing set: everything in VRAM");
        StartPlan s; s.rows = 32; StartSet t; t.rows = true;
        const StartPlan p = plan(14.33, 262144, s, t);
        chk(p.rows == 32 && p.ok, "M5_SLOTS / M5_ROWS");
        StartSet k; k.kv = true;
        const StartPlan q = plan(14.33, 262144, def, k);
        chk(!q.ram && q.ok && q.pool < PLAN_POOL && q.cold <= COLD_MOST, "M5_KV=split on a small card: a smaller pool");
        StartSet l; l.least = 12;                            // M5_SLOTS=12: steps of 8 rows would leave four conversations without one
        const StartPlan w = plan(14.33, 262144, def, l);
        chk(w.ok && w.rows >= 16, "M5_SLOTS=12: not less than 16 rows");
        for (int least : {6, 12}) {                          // where the rows do give way: no expert may lie in host RAM
            StartNeed n = card(14.45);
            n.most = 0, l.least = least;
            const StartPlan r = start_plan(n, def, l, 262144);
            chk(r.ok && r.rows == (least > 8 ? 16 : 8), "M5_SLOTS=" + std::to_string(least) + ": down to " + std::to_string(r.rows) + " rows");
        }
        StartPlan c; c.cold = 0; StartSet z; z.cold = true;
        const StartPlan r = plan(14.33, 262144, c, z);
        chk(r.cold == 0 && r.ok && r.pool >= r.ctx, "M5_COLD=0");
    }
    printf("-- nearly full cards: a slow start with a warning (a desktop on one card, other programs)\n");
    for (double f : {13.4, 13.0, 12.0}) for (int want : {262144, 524288}) {
        const StartPlan p = plan(f, want);
        chk(p.ok && p.ctx == (p.cold > COLD_ASKED ? std::min(want, PLAN_CTX) : want), "starts, with the context that was asked for up to 262,144 tokens");
        if (p.cold > COLD_MOST && p.ctx <= PLAN_CTX) chk(strstr(start_line(card(f), p, def, want).c_str(), "WARNING this is slow"), "says that it is slow");
    }
    printf("-- a longer request never gets a context that a shorter one is refused\n");
    {
        const StartPlan a = plan(13.9, 131072), b = plan(13.9, 524288);   // 4 x 16 GB with a desktop, 2.7.2: 65,536 for the first, 524,288 for the second
        chk(a.ctx == 131072 && b.ctx == 524288 && a.cold <= b.cold, "131,072 asked beside 524,288");
        int plans = 0;
        for (bool original : {false, true}) for (int most : {512, 60, 20, 5, 0}) for (int set = 0; set < 4; set++) for (double f = 11.; f < 17.; f += 0.02) {
            StartNeed n = card(f, original);
            n.most = most;
            StartSet s;
            s.cold = set == 1, s.kv = set == 2, s.rows = set == 3;
            std::vector<std::pair<int, int>> got;            // asked, served; 0: refused
            for (int want : {8192, 12288, 16384, 32768, 65536, 100000, 131072, 200704, 262144, 300000, 524288, 1048576}) {
                const StartPlan p = start_plan(n, def, s, want);
                const int w = (want + 4095) / 4096 * 4096, c = p.ok ? p.ctx : 0;
                for (const auto& [x, y] : got) chk(y == x || y >= c, "at " + std::to_string(f) + " GiB " + std::to_string(x) + " tokens asked give " + std::to_string(y) + ", " + std::to_string(w) + " give " + std::to_string(c));
                chk(c == std::min(w, PLAN_CTX) || c > PLAN_CTX || p.cold == 0 || p.cold + 6 >= most || !p.ok, "a shorter context only where experts in host RAM cannot make the room");
                got.push_back({w, c}), plans++;
            }
        }
        printf("  %d plans\n", plans);
    }
    printf("-- machines that cannot hold experts in host RAM, or few\n");
    auto with = [&](double free, int most, StartPlan p = StartPlan{}, StartSet s = StartSet{}) {
        StartNeed n = card(free);
        n.most = most;
        const StartPlan q = start_plan(n, p, s, 262144);
        printf("%s\n", start_line(n, q, p, 262144).c_str());
        chk(s.cold || q.cold <= most, "no more experts in host RAM than the machine can hold");
        return std::pair<StartPlan, std::string>{q, start_line(n, q, p, 262144)};
    };
    {
        const auto a = with(14.33, 0).first;
        chk(a.ok && !a.cold && a.ctx == 262144 && a.pool == 262144, "16 GB without them: the whole context, a pool of one conversation");
        chk(with(14.33, 5).first.ok, "room for five");
        const auto b = with(14.15, 0).first;           // (8,192 tokens need 14.1)
        chk(b.ok && !b.cold && b.ctx < 262144, "less memory without them: a smaller context");
        for (int most : {0, 20}) {
            const auto r = with(12.0, most);
            chk(!r.first.ok, "12 GB without enough of them are refused");
            for (const char* w : {"M5_KV=ram", "M5_ROWS=8", "QE_RESERVE_GB", most ? "host RAM has room for 20" : "cannot map host memory"}) chk(strstr(r.second.c_str(), w), std::string("the refusal names ") + w);
        }
        StartPlan c; c.cold = 0; StartSet z; z.cold = true;
        const auto r = with(12.0, 512, c, z);
        chk(!r.first.ok && strstr(r.second.c_str(), "M5_COLD="), "M5_COLD=0 as set: refused, and the setting is named");
    }
    printf("%s: %d of %d checks failed\n", bad ? "FAILED" : "ok", bad, seen);
    return bad != 0;
}
