// CPU-only unit test of the pipeline-parallel planner (src/flash/pp_plan.h): FLASH_PAR parsing, the N-stage layer
// partition, FLASH_PP_LAYERS, the micro-batch choice, the decode groups. With --table it prints the per-card memory
// budgets and the partitions of (TP, mode A, mode B for 2..8 cards).
//   g++ -std=c++20 -O2 -Isrc tests/qfn_pp_plan_unit.cpp -o /tmp/pp_unit && /tmp/pp_unit [--table]
#include "flash/pp_plan.h"

#include <cstdio>
#include <cstring>
#include <string>

using namespace flash_pp;

static int fails = 0;
#define EXPECT(c)                                                                         \
    do {                                                                                  \
        if (!(c)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); fails++; } \
    } while (0)

static std::vector<int> balanced(int n, double ctx, const CostModel& cm, bool head_cost = true) {
    return partition(n, kLayers, [&](int s, int l0, int l1) {
        double t = 0;
        for (int li = l0; li < l1; li++) t += cm.layer(li, ctx);
        if (head_cost && s == n - 1) t += cm.head_last;
        return t;
    });
}

static void table() {
    const ModelBytes mb;
    const CostModel cm;
    struct Setup { const char* name; int n; double vram, h2d, link; };
    const Setup setups[] = {
        {"2x 3090 24 GB", 2, 24e9, 24e9, 26e9},       {"3x 3090 24 GB", 3, 24e9, 24e9, 26e9},
        {"3x 3090 Gen3 x16", 3, 24e9, 12e9, 13e9},    {"4x 3090 24 GB", 4, 24e9, 24e9, 26e9},
        {"8x 3090 24 GB", 8, 24e9, 24e9, 26e9},       {"2x 32 GB", 2, 32e9, 24e9, 26e9},
        {"2x CMP 64 GB", 2, 64e9, 3.3e9, 3.3e9},      {"4x CMP 64 GB", 4, 64e9, 3.3e9, 3.3e9},
    };
    const int rows_tp = 8704, rows_pp = 8704;    // prefill batch buffers (FLASH_PFB_BIG 8192 + one chunk)
    const double ring = 1.04e9;                  // staging ring: 2 halves of one layer's host-backed groups (cap)
    const double ctx = 262144;                   // KV reserve: one full-context sequence
    printf("\n### Partitions (balanced by the cost model, 10K / 90K context; layers per stage)\n\n");
    printf("| cards | 10K | 90K | slowest / mean stage (90K) |\n|---|---|---|---|\n");
    for (int n : {2, 3, 4, 5, 6, 8}) {
        auto b1 = balanced(n, 10000, cm), b9 = balanced(n, 90000, cm);
        std::string s1, s9;
        double mx = 0, tot = 0;
        for (int s = 0; s < n; s++) {
            s1 += (s ? "/" : "") + std::to_string(b1[s + 1] - b1[s]);
            s9 += (s ? "/" : "") + std::to_string(b9[s + 1] - b9[s]);
            double t = 0;
            for (int li = b9[s]; li < b9[s + 1]; li++) t += cm.layer(li, 90000);
            if (s == n - 1) t += cm.head_last;
            mx = std::max(mx, t);
            tot += t;
        }
        printf("| %d | %s | %s | %.3f |\n", n, s1.c_str(), s9.c_str(), mx / (tot / n));
    }
    printf("\n### Per-card VRAM budget (GB): fixed = dense + HC + router + head/MTP + buffers + context; experts needed / "
           "resident / host-backed; KV pool tokens next to them (one 262K sequence reserved)\n\n");
    printf("| setup | mode | card | layers | fixed | experts | resident | host-backed | KV pool (K tokens) |\n|---|---|---|---|---:|---:|---:|---:|---:|\n");
    for (const Setup& su : setups) {
        Card c{su.vram, su.h2d};
        if (su.n <= 3) {  // TP (make_plan: 2 or 3 ranks)
            StageMem m0 = tp_mem(mb, c, su.n, true, rows_tp, 0, ring);
            StageMem m = tp_mem(mb, c, su.n, true, rows_tp, ctx * m0.kv_tok, ring);
            printf("| %s | TP | each | all (1/%d) | %.1f | %.1f | %.1f | %.1f | %.0f |\n", su.name, su.n, m.fixed / 1e9,
                   m.experts / 1e9, m.resident / 1e9, m.host / 1e9, m.kv_tokens / 1e3);
        } else {
            printf("| %s | TP | - | refused: make_plan supports 2 or 3 ranks | | | | | |\n", su.name);
        }
        // mode B: the partition balances compute + the per-batch staging of host-backed experts
        auto bt = partition(su.n, kLayers, [&](int s, int l0, int l1) {
            const bool last = s == su.n - 1;
            StageMem m0 = stage_mem(mb, c, l0, l1, last, true, rows_pp, 0, ring);
            StageMem m = stage_mem(mb, c, l0, l1, last, true, rows_pp, ctx * m0.kv_tok, ring);
            double u = 0;
            for (int li = l0; li < l1; li++) u += cm.layer(li, 90000);
            if (last) u += cm.head_last;
            return std::max(8192 * u / 1000.0, m.host / c.h2d * 1e3);
        });
        for (int s = 0; s < su.n; s++) {
            const bool last = s == su.n - 1;
            StageMem m0 = stage_mem(mb, c, bt[s], bt[s + 1], last, true, rows_pp, 0, ring);
            StageMem m = stage_mem(mb, c, bt[s], bt[s + 1], last, true, rows_pp, ctx * m0.kv_tok, ring);
            printf("| %s | B (pp) | %d | %d-%d%s | %.1f | %.1f | %.1f | %.1f | %.0f |\n", su.name, s, bt[s], bt[s + 1] - 1,
                   last ? " +head+MTP" : "", m.fixed / 1e9, m.experts / 1e9, m.resident / 1e9, m.host / 1e9, m.kv_tokens / 1e3);
        }
        // mode A (as built: separate stage workers next to the TP workers on the first T cards; TP T = min(n, 3))
        const int T = std::min(su.n, 3);
        StageMem t0 = tp_mem(mb, c, T, true, 2560, 0, 0);
        for (int s = 0; s < su.n; s++) {
            const bool last = s == su.n - 1, tp_here = s < T;
            StageMem p = stage_mem(mb, c, bt[s], bt[s + 1], last, true, rows_pp, 0, ring);
            const double fixed = p.fixed + (tp_here ? t0.fixed - mb.ctx_overhead : 0.0);
            const double need = p.experts + (tp_here ? t0.experts : 0.0);
            const double kv = ctx * (p.kv_tok + (tp_here ? t0.kv_tok : 0.0));
            const double room = std::max(0.0, c.vram - fixed - kv);
            const double res = std::min(need, room);
            const std::string lab = tp_here ? " + TP 1/" + std::to_string(T) : "";
            printf("| %s | A (pp_prefill) | %d | %d-%d%s | %.1f | %.1f | %.1f | %.1f | - |\n", su.name, s, bt[s], bt[s + 1] - 1,
                   lab.c_str(), fixed / 1e9, need / 1e9, res / 1e9, (need - res) / 1e9);
        }
    }
    printf("\n### Micro-batch choice (mode B prefill, 90K prompt, slowest stage of the partition above)\n\n");
    printf("| setup | stage compute ms/1K | host-backed GB/stage | best rows | wall s | tok/s |\n|---|---:|---:|---:|---:|---:|\n");
    for (const Setup& su : setups) {
        Card c{su.vram, su.h2d};
        auto bt = balanced(su.n, 90000, cm);
        std::vector<PfStage> st;
        for (int s = 0; s < su.n; s++) {
            const bool last = s == su.n - 1;
            StageMem m0 = stage_mem(mb, c, bt[s], bt[s + 1], last, true, rows_pp, 0, ring);
            StageMem m = stage_mem(mb, c, bt[s], bt[s + 1], last, true, rows_pp, ctx * m0.kv_tok, ring);
            PfStage p;
            for (int li = bt[s]; li < bt[s + 1]; li++) p.u += cm.layer(li, 90000);
            if (last) p.u += cm.head_last;
            p.host = m.host;
            p.h2d = c.h2d;
            p.fixed = pf_fixed_ms(m.resident);
            st.push_back(p);
        }
        const long long P = 90000;
        const HopModel hm{su.link, 2, false, 2048};  // through pinned host, not overlapped (worst case of the transports)
        const int b = pick_microbatch(st, P, 1024, 8192, hm);
        const double w = pf_wall_ms(st, P, b, hm) / 1e3;
        double umax = 0, hmax = 0;
        for (auto& p : st) { umax = std::max(umax, p.u); hmax = std::max(hmax, p.host); }
        printf("| %s | %.0f | %.1f | %d | %.1f | %.0f |\n", su.name, umax, hmax / 1e9, b, w, P / w);
    }
}

int main(int argc, char** argv) {
    // FLASH_PAR
    Par p;
    std::string err;
    EXPECT(parse_par(nullptr, &p) && p == Par::TP);
    EXPECT(parse_par("", &p) && p == Par::TP);
    EXPECT(parse_par("tp", &p) && p == Par::TP);
    EXPECT(parse_par("pp_prefill", &p) && p == Par::PP_PREFILL);
    EXPECT(parse_par("pp", &p) && p == Par::PP);
    EXPECT(!parse_par("ep", &p, &err) && !err.empty());
    EXPECT(parse_par(nullptr, &p, nullptr, true) && p == Par::AUTO);
    EXPECT(parse_par("auto", &p) && p == Par::AUTO);
    EXPECT(parse_par("tp", &p, nullptr, true) && p == Par::TP);
    {  // boot-time pick (FLASH_PAR=auto)
        auto show = [](const char* name, const PickIn& in) {
            const PickOut o = pick_par(in);
            printf("pick %-28s -> %-2s  prefill %lldK TP %.2f s / B %.2f s", name, par_name(o.par), in.P / 1024, o.tp_pf_s, o.pp_pf_s);
            for (size_t i = 0; i < in.cs.size(); i++)
                printf("; c=%d TP %.0f / B %.0f tok/s, %.2f / %.2f s per request", in.cs[i], o.tp_agg[i], o.pp_agg[i], o.tp_req[i], o.pp_req[i]);
            printf("\n");
            return o;
        };
        PickIn in;
        in.n = 3;
        in.tp_path = 0;
        EXPECT(show("3 cards P2P", in).par == Par::TP);              // measured: TP wins decode and short prompts
        in.tp_path = 2;
        in.p2p = false;
        // after the no-P2P TP rework (153cd8f0, server 2026-11-01): 3 cards TP c1 / c4 / c8 225 / 482 / 646 vs B 129 /
        // 413 / 611 tok/s, 32K 6.53 vs 3.97 s; 2 cards TP 117 / 182 / 212 vs B 105 / 165-174 / 211-217, 32K 8.21 vs
        // 5.55 s: B wins the long prompts only, TP the mix (8K prompt, c = 1 / 4 / 8)
        EXPECT(show("3 cards no P2P (host)", in).par == Par::TP);
        in.P = 32768;
        EXPECT(show("3 cards no P2P, 32K prompts", in).par == Par::PP);
        in.P = 8192;
        in.n = 2;
        EXPECT(show("2 cards no P2P (host)", in).par == Par::TP);
        in.tp_path = 0;
        in.p2p = true;
        EXPECT(show("2 cards P2P", in).par == Par::TP);
        in.n = 3;
        in.tp_path = 1;
        EXPECT(show("3 cards CE", in).par == Par::TP);
        in.tp_path = 2;
        in.tp_x_ms_tok = 0.01;  // a fixed host-staged path (override): TP again
        in.tp_x_ms_step = 0.3;
        EXPECT(show("3 cards host path fixed", in).par == Par::TP);
        in = PickIn{};
        in.n = 4;
        {  // 4 cards (#12): tp with verified peer access between all of them, if it fits; the model says TP4 decodes faster at c = 1
            const PickOut o4 = show("4 cards P2P", in);
            EXPECT(o4.par == Par::TP);
            EXPECT(o4.tp_agg.size() == 3 && o4.tp_agg[0] > 1.5 * o4.pp_agg[0]);
            EXPECT(o4.pp_pf_s > 0 && o4.tp_pf_s > 0);
        }
        in.n = 5;
        EXPECT(pick_par(in).par == Par::PP);  // TP runs on 2 to 4 cards
        {  // the rule by cards, peer access, even or uneven, fit (fresh inputs per case; the reporter's 4 x 16 GB link numbers)
            struct Case { int n; bool p2p; int path; bool uneven; bool fits; Par want; const char* name; };
            const Case cases[] = {
                {2, true, 0, false, true, Par::TP, "2 P2P"},
                {3, true, 0, false, true, Par::TP, "3 P2P"},
                {3, true, 1, false, true, Par::TP, "3 P2P + CE"},
                {4, true, 0, false, true, Par::TP, "4 P2P"},
                {4, true, 1, false, true, Par::TP, "4 P2P + CE"},
                {4, true, 2, false, true, Par::TP, "4 peer access, prefill host-staged"},
                {5, true, 0, false, true, Par::PP, "5 P2P"},
                {8, true, 0, false, true, Par::PP, "8 P2P"},
                {16, true, 0, false, true, Par::PP, "16 P2P"},
                // peer access missing, or taken away by the data check
                {4, false, 2, false, true, Par::PP, "4 no peer access"},
                {5, false, 0, false, true, Par::PP, "5 no peer access"},
                // uneven cards: 4 keeps mode B; 5 stays mode B
                {4, true, 0, true, true, Par::PP, "4 P2P uneven"},
                {4, false, 2, true, true, Par::PP, "4 no peer access uneven"},
                {5, true, 0, true, true, Par::PP, "5 P2P uneven"},
                // tp does not hold the context
                {4, true, 0, false, false, Par::PP, "4 P2P, tp does not fit"},
                {4, false, 2, false, false, Par::PP, "4 no peer access, tp does not fit"},
                // the fit input means nothing below 4 cards and above: the same picks as before it existed
                {2, true, 0, false, false, Par::TP, "2 P2P, fit false"},
                {3, true, 0, false, false, Par::TP, "3 P2P, fit false"},
                {5, true, 0, false, false, Par::PP, "5 P2P, fit false"},
            };
            for (const Case& c : cases) {
                PickIn q;
                q.n = c.n;
                q.p2p = c.p2p;
                q.tp_path = c.path;
                q.tp_fits = c.fits;
                q.h2d = 24.8e9;
                q.vram = 17.1e9;
                if (c.uneven) {
                    q.cards.assign(c.n, CardSpeed{1.0, 1.0});
                    q.cards[0] = CardSpeed{0.5, 0.5};
                }
                const PickOut o = pick_par(q);
                printf("rule %-36s -> %-2s (%s)\n", c.name, par_name(o.par), o.why.c_str());
                EXPECT(o.par == c.want);
            }
            {  // not verified (QE_COMM_CHECK=0, a forced FLASH_COMM on a failing transport): keep pp, only on 4 cards
                PickIn q;
                q.n = 4;
                q.verified = false;
                EXPECT(pick_par(q).par == Par::PP);
                EXPECT(pick_par(q).why.find("verified") != std::string::npos);
                q.n = 3;
                EXPECT(pick_par(q).par == Par::TP);
                q.n = 2;
                EXPECT(pick_par(q).par == Par::TP);
                q.n = 5;
                EXPECT(pick_par(q).par == Par::PP);
            }
            {  // the wiring: the card-wide comm
                for (int n : {2, 3}) {
                    EXPECT(comm_wanted(n, Par::AUTO, false, false));
                    EXPECT(comm_wanted(n, Par::PP, false, false));
                    EXPECT(comm_wanted(n, Par::TP, false, false));
                    EXPECT(!comm_wanted(n, Par::PP, true, false));  // PP x TP: the groups have theirs
                }
                EXPECT(comm_wanted(4, Par::AUTO, false, true));
                EXPECT(!comm_wanted(4, Par::AUTO, false, false));  // the driver says no: no comm, as before the rule
                EXPECT(comm_wanted(4, Par::TP, false, false));
                EXPECT(!comm_wanted(4, Par::PP, false, true));
                EXPECT(!comm_wanted(4, Par::PP, true, true));
                EXPECT(!comm_wanted(5, Par::PP, false, true));
                // the restart: only auto, exactly 4 cards, tp, KV in VRAM
                EXPECT(restart_armed(4, false, false, Par::TP));
                EXPECT(!restart_armed(4, true, false, Par::TP));
                EXPECT(!restart_armed(4, false, true, Par::TP));
                EXPECT(!restart_armed(4, false, false, Par::PP));
                for (int n : {2, 3, 5}) EXPECT(!restart_armed(n, false, false, Par::TP));
                const std::vector<std::string> ev = restart_env({"A=1", "FLASH_PAR=auto", "FLASH_PARX=2", "FLASH_PAR_AUTO_P=8", "FLASH_PAR_FALLBACK=0"});
                EXPECT((ev == std::vector<std::string>{"A=1", "FLASH_PARX=2", "FLASH_PAR_AUTO_P=8", "FLASH_PAR=pp", "FLASH_PAR_FALLBACK=1"}));
                EXPECT((split_cmdline(std::string("python3\0server/app.py\0--a\0\0x\0", 29)) == std::vector<std::string>{"python3", "server/app.py", "--a", "", "x"}));
                EXPECT(split_cmdline("").empty());
            }
            // 2 and 3 cards without peer access and uneven with peer access stay decided by the model, with or without the fit
            // input: pinned against the mix above
            PickIn q;
            q.n = 3;
            q.p2p = false;
            q.tp_path = 2;
            const Par base = pick_par(q).par;
            q.tp_fits = false;
            EXPECT(pick_par(q).par == base);
            // the fit: identical to the formula of the context fit, and what it means on known boxes
            EXPECT(std::abs(tp_fixed_need(3, 16, 262144) - (1.58e9 + 5.46e9 / 3 + 15 * 0.206e9 / 3 + 24.8e3 * 262144 / 3 + 0.9e9)) < 1.0);
            EXPECT(tp_fixed_need(4, 6, 262144) < 16e9);   // #12: 4 x 16 GB at the reporter's shape, which loads
            EXPECT(tp_fixed_need(4, 16, 262144) < 8e9);   // the formula alone cannot tell #9: 20 GB cards fit it, yet refused a block
            EXPECT(tp_fixed_need(4, 16, 262144) > 4e9);   // cards this small keep mode B
        }
        in = PickIn{};
        in.n = 3;
        in.tp_path = 2;
        in.p2p = false;
        in.h2d = 6e9;  // Gen3 x8: both slower
        EXPECT(show("3 cards no P2P 6 GB/s", in).par == Par::TP);
        in.P = 1024;  // short uncached prompts (reuse-heavy agents)
        show("3 cards no P2P, 1K prompts", in);
        // measured slow links (3 cards): R730-like (no P2P, every transfer 5.5 GB/s) TP 4.09 / 12.94 /
        // 36.03 s vs B 3.02 / 6.50 / 14.05 (10K / 32K / 90K): pp; P2P + CE at 3.3 GB/s TP 4.99 / 13.58 / 36.79 vs B 7.81 /
        // 19.16 / 31.90: tp
        in = PickIn{};
        in.n = 3;
        in.tp_path = 2;
        in.p2p = false;
        in.h2d = 5.5e9;
        EXPECT(show("3 cards R730-like 5.5 GB/s", in).par == Par::TP);  // (TP 10K 2.27 s after 153cd8f0 vs B 3.02)
        in.tp_path = 1;
        in.p2p = true;
        in.h2d = 3.3e9;
        EXPECT(show("3 cards P2P + CE, 3.3 GB/s", in).par == Par::TP);
        // heterogeneous cards (boot calibration, speeds relative to the median card)
        auto split = [](const std::vector<int>& b) {
            std::string r;
            for (size_t i = 0; i + 1 < b.size(); i++) r += (i ? "/" : "") + std::to_string(b[i + 1] - b[i]);
            return r;
        };
        const CostModel cm;
        const std::vector<CardSpeed> eq(3);
        EXPECT(!cards_uneven(eq));
        const std::vector<CardSpeed> fast3 = {{1, 1, 22e9}, {1, 1, 22e9}, {2.5, 1.9, 30e9}};   // 2 x 3090 + 5090
        const std::vector<CardSpeed> slow0 = {{0.5, 0.6, 22e9}, {1, 1, 22e9}, {1, 1, 22e9}};   // card 0 at half speed
        const std::vector<int> b_eq = partition_mixed(3, cm, 32768, DecodeCost{}, 0.5);
        const std::vector<int> b_fast = partition_cards(3, cm, 32768, DecodeCost{}, 0.5, fast3, 24.8e9);
        const std::vector<int> b_slow = partition_cards(3, cm, 32768, DecodeCost{}, 0.5, slow0, 24.8e9);
        printf("split equal cards %s, 2 x 3090 + 5090 %s, card 0 at half speed %s\n", split(b_eq).c_str(), split(b_fast).c_str(),
               split(b_slow).c_str());
        EXPECT(b_fast[3] - b_fast[2] > b_eq[3] - b_eq[2]);  // the fast card takes more layers
        EXPECT(b_slow[1] - b_slow[0] < b_eq[1] - b_eq[0]);  // the slow card fewer
        in = PickIn{};
        in.n = 3;
        in.tp_path = 0;
        in.cards = fast3;
        show("2 x 3090 + 5090, P2P", in);  // B ahead at c = 4 / 8, behind at c = 1: the mix decides (model only)
        in.cs = {4, 8};
        EXPECT(show("2 x 3090 + 5090, P2P, c 4 / 8", in).par == Par::PP);
        in.cs = {1, 4, 8};
        in.cards = {{0.95, 0.97, 20e9}, {1, 1, 22e9}, {1, 1, 22e9}};  // a desktop card a little slower: still even
        EXPECT(show("3 x 3090, GPU1 desktop (-5 %)", in).par == Par::TP);
    }
    EXPECT(!strcmp(par_name(Par::PP_PREFILL), "pp_prefill"));
    // layer types: 12 QSA layers at 3, 7, ..., 47
    int nq = 0;
    for (int li = 0; li < kLayers; li++) nq += is_qsa(li);
    EXPECT(nq == 12 && is_qsa(3) && is_qsa(47) && !is_qsa(0) && !is_qsa(46));
    // partition: uniform cost -> equal ranges for every divisor, any N in [2, 48] covers all layers once
    for (int n = 1; n <= kLayers; n++) {
        auto b = partition(n, kLayers, [](int, int l0, int l1) { return (double)(l1 - l0); });
        EXPECT((int)b.size() == n + 1 && b.front() == 0 && b.back() == kLayers);
        int mx = 0, mn = 1 << 30;
        for (int s = 0; s < n; s++) { EXPECT(b[s + 1] > b[s]); mx = std::max(mx, b[s + 1] - b[s]); mn = std::min(mn, b[s + 1] - b[s]); }
        EXPECT(mx == (kLayers + n - 1) / n);  // optimal max for unit costs
        (void)mn;
    }
    EXPECT(partition(0, kLayers, [](int, int, int) { return 1.0; }).empty());
    EXPECT(partition(kLayers + 1, kLayers, [](int, int, int) { return 1.0; }).empty());
    // the last stage carries the head: with a heavy head it gets fewer layers
    {
        auto b = partition(2, kLayers, [](int s, int l0, int l1) { return (double)(l1 - l0) + (s == 1 ? 4.0 : 0.0); });
        EXPECT(b[1] == 26);  // 26 vs 22 + 4
    }
    // balanced by the cost model: 2 / 4 / 8 stages; the slowest stage within 1 layer's cost of the mean
    const CostModel cm;
    for (int n : {2, 3, 4, 5, 8}) {
        auto b = balanced(n, 90000, cm);
        double mx = 0, tot = 0, lmax = 0;
        for (int li = 0; li < kLayers; li++) lmax = std::max(lmax, cm.layer(li, 90000));
        for (int s = 0; s < n; s++) {
            double t = 0;
            for (int li = b[s]; li < b[s + 1]; li++) t += cm.layer(li, 90000);
            if (s == n - 1) t += cm.head_last;
            mx = std::max(mx, t);
            tot += t;
        }
        EXPECT(mx <= tot / n + lmax);
    }
    // decode-aware partition: with the decode weight the last stage (head + MTP) gets fewer layers
    {
        const DecodeCost dc;
        auto b0 = partition_mixed(2, cm, 50000, dc, 0.0), b1 = partition_mixed(2, cm, 50000, dc, 1.0), bh = partition_mixed(2, cm, 50000, dc, 0.5);
        EXPECT(b0[1] == 24);                        // prefill only: head_last is small
        EXPECT(b1[1] >= 26 && b1[1] <= 28);         // decode only: ~5 layer-equivalents off the last stage
        EXPECT(bh[1] >= b0[1] && bh[1] <= b1[1]);   // the blend in between
        auto b4 = partition_mixed(4, cm, 50000, dc, 1.0);
        EXPECT(b4[4] - b4[3] < b4[1] - b4[0]);      // 4 stages: the last one is the shortest
    }
    // FLASH_PP_LAYERS
    {
        std::string e;
        auto b = parse_layers("25,23", 2, &e);
        EXPECT(e.empty() && b.size() == 3 && b[1] == 25 && b[2] == 48);
        b = parse_layers("12,12,12,12", 4, &e);
        EXPECT(e.empty() && b.size() == 5 && b[3] == 36);
        e.clear();
        EXPECT(parse_layers("24,23", 2, &e).empty() && !e.empty());  // sum 47
        e.clear();
        EXPECT(parse_layers("24,24", 3, &e).empty() && !e.empty());  // wrong count
        e.clear();
        EXPECT(parse_layers("24,x", 2, &e).empty() && !e.empty());
        e.clear();
        EXPECT(parse_layers("0,48", 2, &e).empty() && !e.empty());
        e.clear();
        EXPECT(parse_layers("", 2, &e).empty() && e.empty());
    }
    // memory: a PP stage of half the layers needs the experts of a TP card (same bytes), the last stage the head
    {
        const ModelBytes mb;
        const Card c{64e9, 3.3e9};
        StageMem s0 = stage_mem(mb, c, 0, 24, false, true, 4096, 0, 0);
        StageMem s1 = stage_mem(mb, c, 24, 48, true, true, 4096, 0, 0);
        StageMem t = tp_mem(mb, c, 2, true, 4096, 0, 0);
        EXPECT(std::fabs(s0.experts - 24 * mb.expert_layer) < 1);
        EXPECT(std::fabs(s0.experts + s1.experts - 2 * t.experts) < 1e6);
        EXPECT(s1.fixed > s0.fixed);
        EXPECT(std::fabs(s0.kv_tok * 2 + mb.kv_tok_layer - 2 * t.kv_tok) < 1);  // same KV bytes overall (MTP on the last stage)
        EXPECT(s0.resident == s0.experts && s0.host == 0);  // 64 GB: everything resident
        const Card g{24e9, 24e9};
        StageMem g0 = stage_mem(mb, g, 0, 24, false, true, 8704, 0, 1.04e9);
        EXPECT(g0.host > 10e9);  // 24 GB: a large host-backed share, as in TP
    }
    // micro-batch and pipeline wall (exact simulation under the model)
    {
        const HopModel fast{26e9, 2, true, 2048}, slow{3.3e9, 2, true, 2048};
        // the cuts follow the driver: b rows, a <= 512-row tail joins the last batch
        auto c = pf_cuts(10000, 4096);
        EXPECT(c.size() == 3 && c[0] == 4096 && c[2] == 10000 - 8192);
        c = pf_cuts(8500, 8192);
        EXPECT(c.size() == 1 && c[0] == 8500);
        // balanced stages, no hop cost: wall = (N - 1) t(first batch) + sum of t(batches)
        {
            std::vector<PfStage> st(3, PfStage{100.0, 0, 24e9});
            const HopModel none{1e30, 1, false, 0};
            const double w = pf_wall_ms(st, 10240, 2048, none);  // 5 batches of 2048 rows, 204.8 ms each
            EXPECT(std::fabs(w - (2 * 204.8 + 5 * 204.8)) < 1e-6);
        }
        // the review's case (a): 2 stages, 10K, 200 ms/1K, 10 GB staged per batch at 22 GB/s:
        // b = 8192 costs 1.64 + 1.64 + 0.45 s; the planner must pick a smaller batch and be >= 20 % faster
        {
            std::vector<PfStage> st(2, PfStage{200.0, 10e9, 22e9});
            const HopModel h{22e9, 2, true, 2048};
            const double w8 = pf_wall_ms(st, 10000, 8192, h);
            EXPECT(w8 > 3600 && w8 < 4200);  // (the 1808-row tail is read zero-copy: compute + staging time)
            const int b = pick_microbatch(st, 10000, 1024, 8192, h);
            EXPECT(b < 8192 && pf_wall_ms(st, 10000, b, h) < 0.8 * w8);
        }
        // below the staging threshold the batch pays compute + zero-copy, so 1024-row batches lose to 2048 here
        {
            std::vector<PfStage> st(2, PfStage{200.0, 10e9, 22e9});
            EXPECT(pf_batch_ms(st[0], 1024) > pf_batch_ms(st[0], 2048));
        }
        // staging-bound long prompt: big batches; all-resident: a smaller batch (less bubble) wins
        std::vector<PfStage> stg(2, PfStage{100.0, 15e9, 24e9});
        EXPECT(pick_microbatch(stg, 90000, 1024, 8192, fast) >= 6144);
        std::vector<PfStage> cmp(4, PfStage{100.0, 0, 3.3e9, pf_fixed_ms(15.6e9)});
        const int b = pick_microbatch(cmp, 90000, 1024, 8192, slow);
        EXPECT(b > 1024);  // the per-batch expert read keeps it off the smallest batch
        EXPECT(b < 8192 && pf_wall_ms(cmp, 90000, b, slow) <= pf_wall_ms(cmp, 90000, 8192, slow));
        // 2 hop legs cost more than 1, an overlapped hop less than a serial one
        EXPECT(pf_wall_ms(cmp, 90000, 4096, HopModel{3.3e9, 2, false, 2048}) > pf_wall_ms(cmp, 90000, 4096, HopModel{3.3e9, 1, false, 2048}));
        EXPECT(pf_wall_ms(cmp, 90000, 4096, HopModel{3.3e9, 2, true, 2048}) < pf_wall_ms(cmp, 90000, 4096, HopModel{3.3e9, 2, false, 2048}));
        // 4 stages of quarter work beat 2 of half
        std::vector<PfStage> two(2, PfStage{200.0, 0, 24e9}), four(4, PfStage{100.0, 0, 24e9});
        EXPECT(pf_wall_ms(four, 90000, 2048, fast) < pf_wall_ms(two, 90000, 2048, fast));
    }
    // decode groups: c sequences on n stages, round robin, sizes differ by <= 1, g = min(c, n)
    for (int n : {2, 3, 4, 8})
        for (int c = 1; c <= 20; c++) {
            auto g = decode_groups(c, n);
            std::vector<int> cnt(decode_ngroups(c, n), 0);
            for (int x : g) { EXPECT(x >= 0 && x < decode_ngroups(c, n)); cnt[x]++; }
            int mx = 0, mn = 1 << 30;
            for (int k : cnt) { mx = std::max(mx, k); mn = std::min(mn, k); }
            EXPECT(mx - mn <= 1);
        }
    // interleave: with a host turn-around per step, g = n groups leave the pipe short by that turn-around; g = n + 1
    // keeps every stage busy (rate = 1 / stage time); g = 1 pays the whole round
    {
        const double full = decode_group_steps_per_s(5, 4, 5.0, 0.2, 0.3);
        const double gn = decode_group_steps_per_s(4, 4, 5.0, 0.2, 0.3);
        const double one = decode_group_steps_per_s(1, 4, 5.0, 0.2, 0.3);
        EXPECT(std::fabs(full - 1e3 / 5.2) < 1e-6);
        EXPECT(gn < full && gn > 0.95 * full);
        EXPECT(one < full / 3.5);
    }
    {  // TP prefill model + per-request pick (step 13)
        TpModel fast;  // 2 x 3090, real link: the fit point
        const double t90 = tp_prefill_ms(fast, 89997);
        EXPECT(t90 > 13500 && t90 < 16500);  // measured 15.06 s
        EXPECT(tp_passes(89997, 8192) == 11);
        TpModel slow = fast;
        slow.h2d = 3.3e9;
        slow.xlink = 3.3e9;
        EXPECT(tp_prefill_ms(slow, 10297) > 8000);  // staging-bound: 2 passes x 4.4 s (measured 10.0 s)
        EXPECT(tp_staging_floor_ms(slow, 10297) > 8500 && tp_staging_floor_ms(slow, 10297) < 9000);
        // a PP model that is always 20 % faster wins from the first point; one that never is: -1
        auto tpf = [&](long long p) { return tp_prefill_ms(fast, p); };
        EXPECT(pp_threshold(tpf, [&](long long p) { return 0.8 * tp_prefill_ms(fast, p); }) == 1024);
        EXPECT(pp_threshold(tpf, [&](long long p) { return 1.1 * tp_prefill_ms(fast, p); }) == -1);
        // a crossover: PP pays a fixed fill of 2 s, then runs 30 % faster
        const long long th = pp_threshold(tpf, [&](long long p) { return 2000 + 0.7 * tp_prefill_ms(fast, p); });
        EXPECT(th > 20000 && th < 80000);
    }
    {  // PP x TP: FLASH_PAR=pptp, the stage map, the group speeds and the split
        Par p;
        EXPECT(parse_par("pptp", &p) && p == Par::PPTP);
        EXPECT(!strcmp(par_name(Par::PPTP), "pptp"));
        std::string err;
        auto g = parse_stage_map("0,1|2,3", {0, 1, 2, 3}, 2, &err);
        EXPECT(err.empty() && g.size() == 2 && g[0] == std::vector<int>({0, 1}) && g[1] == std::vector<int>({2, 3}));
        EXPECT(stage_map_str(g) == "0,1|2,3");
        g = parse_stage_map("0,1|2", {0, 1, 2}, 2, &err);
        EXPECT(err.empty() && g.size() == 2 && g[1].size() == 1);
        g = parse_stage_map("0,1|2,0", {0, 1, 2}, 2, &err);  // a card in two stages (test layout)
        EXPECT(err.empty() && g.size() == 2 && g[1] == std::vector<int>({2, 0}));
        g = parse_stage_map(nullptr, {0, 1, 2, 3}, 2, &err);  // FLASH_PP_TP=2 over 4 cards
        EXPECT(err.empty() && stage_map_str(g) == "0,1|2,3");
        g = parse_stage_map(nullptr, {0, 1, 2, 3, 4}, 2, &err);  // the remainder is its own stage
        EXPECT(err.empty() && stage_map_str(g) == "0,1|2,3|4");
        g = parse_stage_map(nullptr, {0, 1, 2}, 3, &err);  // one group: no pipeline
        EXPECT(g.empty() && !err.empty());
        err.clear();
        EXPECT(parse_stage_map("0,0|1", {0, 1}, 2, &err).empty() && !err.empty());  // a card twice in one group
        err.clear();
        EXPECT(parse_stage_map("0,1,2,3,4|5", {0, 1, 2, 3, 4, 5}, 2, &err).empty() && !err.empty());  // > kMaxGroupTp
        err.clear();
        EXPECT(parse_stage_map("0,1;2", {0, 1, 2}, 2, &err).empty() && !err.empty());
        err.clear();
        EXPECT(parse_stage_map("0,|1", {0, 1}, 2, &err).empty() && !err.empty());
        err.clear();
        EXPECT(parse_stage_map("0,1|2,3,4", {0, 1, 2, 3, 4}, 2, &err).empty() && !err.empty());  // groups of 2 and 3
        err.clear();
        EXPECT(!parse_stage_map("0,1,2|3", {0, 1, 2, 3}, 2, &err).empty() && err.empty());       // 3 + a single card
        // group speeds: a TP2 group is faster than one card, slower than 2x; without P2P a little slower
        EXPECT(group_speed_decode(2) > 1.3 && group_speed_decode(2) < 2.0 && group_speed_decode(3) > group_speed_decode(2));
        EXPECT(group_speed_prefill(2, false) < group_speed_prefill(2, true) && group_speed_decode(1, false) == 1.0);
        // the split: a TP2 stage next to a 1-card stage gets more layers; two equal groups split about evenly
        const CostModel cm;
        auto gs = group_speeds({{0, 1}, {2}}, {}, true);
        EXPECT(gs.size() == 2 && gs[0].free > gs[1].free);
        auto b21 = partition_cards(2, cm, 16384, DecodeCost{}, 0.5, gs, 22e9);
        EXPECT(b21.size() == 3 && b21[1] > 26);
        auto b22 = partition_cards(2, cm, 16384, DecodeCost{}, 0.5, group_speeds({{0, 1}, {2, 3}}, {}, true), 22e9);
        EXPECT(b22[1] >= 22 && b22[1] <= 26);
        printf("pptp split: 0,1|2 -> layers 0-%d | %d-47; 0,1|2,3 -> 0-%d | %d-47\n", b21[1] - 1, b21[1], b22[1] - 1, b22[1]);
    }
    if (argc > 1 && !strcmp(argv[1], "--table")) table();
    {  // [small-vram] one small card (Qwen4 build only): the rule and the slot pick
        const double GiB = 1073741824.0;
#ifdef QE_Q35
        EXPECT(small_card(1, 8 * GiB) && small_card(1, 12 * GiB) && small_card(1, 16 * GiB));
        EXPECT(!small_card(1, 24 * GiB) && !small_card(1, 32 * GiB) && !small_card(2, 16 * GiB) && !small_card(1, 0));
        EXPECT(!small_card(1, 19.6 * GiB));  // a 20 GB-class card keeps the 24 GB rules (review L5)
        {  // the one decision of qe_create / flash_run (review L6, M1, M2); ([small-fix] review L11) the free memory of each
           // case from small_need, so the rows hold with the platform margin (small_os_margin, 0.4 GB under _WIN32) too
            const double f4 = small_need(4, 32768) + 0.01e9, f4k = small_need(4, 32768, 4 * 32768) + 0.01e9;
            SmallPick p = small_vram_pick(true, true, 1, false, 8 * GiB, f4, 262144, 0);
            EXPECT(p.on && p.slots == 4);
            p = small_vram_pick(true, true, 1, true, 8 * GiB, f4k, 262144, 0);  // KV in host RAM: the KV term + the slots' keys
            EXPECT(p.on && p.slots == 4);
            p = small_vram_pick(true, true, 1, true, 8 * GiB, f4k - 0.05e9, 262144, 0);  // ([small-fix] 4 slots short by their keys)
            EXPECT(p.on && p.slots == 2);
            p = small_vram_pick(true, true, 1, false, 8 * GiB, f4, 262144, 3);  // FLASH_MAX_SEQS decides
            EXPECT(p.on && p.slots == 0);
            EXPECT(!small_vram_pick(true, false, 1, false, 8 * GiB, f4, 262144, 0).on);
            EXPECT(!small_vram_pick(true, true, 2, false, 8 * GiB, f4, 262144, 0).on);
            EXPECT(!small_vram_pick(false, true, 1, false, 8 * GiB, f4, 262144, 0).on);
            EXPECT(!small_vram_pick(true, true, 1, false, 24 * GiB, 23e9, 262144, 0).on);
        }
        // part without experts at 32K (+ the platform margin): 4 / 2 / 1 slots by what is free
        const double f2 = small_need(2, 32768) + 0.01e9, f1 = small_need(2, 32768) - 0.01e9;
        EXPECT(small_card_slots(f2 + 0.3e9, 262144) == 4);
        EXPECT(small_card_slots(f2, 262144) == 2);
        EXPECT(small_card_slots(f1, 262144) == 1);
        EXPECT(small_card_slots(small_need(4, 8192) + 0.01e9, 8192) == 4);  // a small context leaves room for slots
        // [small-fix] KV in host RAM: the pool's indexer keys past the context (704 B per token in Qwen4)
        EXPECT(kv_ram_idx_tok() == 704.0);
        EXPECT(small_need(1, 65536, 1000448) > small_need(1, 65536) + 0.65e9 && small_need(1, 65536, 1000448) < small_need(1, 65536) + 0.66e9);
        EXPECT(small_kv_pool(4, 40960, 1000448) == 163840 && small_kv_pool(1, 65536, 1000448) == 65536 && small_kv_pool(4, 40960, 100000) == 100000);
#else
        EXPECT(!small_card(1, 8 * GiB));  // Flash-Next: no small-card mode
#endif
    }
    {  // [dyn-slots-r3fix] (dyn_slots_r3_review M1 / L9) the context fit and the lazy decision of qe_create
        const double GB = 1e9;
        auto need = [&](int S) { return [S, GB](long long c) { return 2.0 * GB + S * 0.12 * GB + c * 20000.0; }; };
        // 1 slot: 2.12 GB + 20 KB / token; 4 slots: 2.48 GB + 20 KB / token
        EXPECT(ctx_fit(262144, 1e12, need(4)) == 262144);                     // plenty
        EXPECT(ctx_fit(262144, 0.0, need(4)) == 8192);                        // nothing fits: the floor
        EXPECT(ctx_fit(4096, 0.0, need(4)) == 4096);                          // ctx below the floor
        const long long c4 = ctx_fit(262144, 3.5 * GB, need(4)), c1 = ctx_fit(262144, 3.5 * GB, need(1));
        EXPECT(c1 > c4 && need(4)(c4) <= 3.5 * GB && need(1)(c1) <= 3.5 * GB);
        EXPECT(c4 % 8192 == 0 && c1 % 8192 == 0);
        // M1: a llama-swap start whose free VRAM is still rising. Waiting on the full plan's need (4 slots at 262,144 tokens,
        // 7.72 GB) waits past the one-slot need (7.36 GB): with the free value at the full need both fits reach 262,144
        EXPECT(ctx_fit(262144, need(4)(262144), need(4)) == 262144);
        EXPECT(ctx_fit(262144, need(1)(262144), need(4)) < 262144);          // (on the one-slot value the full plan fell short)
        // the lazy decision: mode 0 never; 1 only in small mode where one block buys context; 2 always where ok
        EXPECT(!slot_lazy_pick(true, 4, 40960, 57344, true, 0));
        EXPECT(slot_lazy_pick(true, 4, 40960, 57344, true, 1));
        EXPECT(!slot_lazy_pick(true, 4, 40960, 57344, false, 1));            // normal mode (16 GB: lent cache wins)
        EXPECT(!slot_lazy_pick(true, 4, 262144, 262144, true, 1));           // no context gained (12 / 16 GB small)
        EXPECT(slot_lazy_pick(true, 4, 262144, 262144, false, 2));
        EXPECT(!slot_lazy_pick(false, 4, 40960, 57344, true, 2));            // no VMM host chunks / Windows / pp
        EXPECT(!slot_lazy_pick(true, 1, 40960, 57344, true, 2));             // one slot: nothing to defer
    }
    if (fails) { fprintf(stderr, "%d failures\n", fails); return 1; }
    printf("qfn_pp_plan_unit: all passed\n");
    return 0;
}
