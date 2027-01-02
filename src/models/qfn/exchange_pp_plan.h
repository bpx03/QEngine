#pragma once
// Pipeline-parallel (PP) planning for the Flash-Next engine: pure host logic, no CUDA, so tests/qfn_pp_plan_unit.cpp
// checks it with a plain C++ compiler.
//
// FLASH_PAR selects how the cards split the model:
//   tp          tensor-parallel (today's default): every card holds a slice of every layer, all cards work on every
//               token (2 or 3 cards: make_plan).
//   pp_prefill  mode A: prompts run layer-pipelined over N >= 2 stages (each card holds whole layers), decode stays TP
//               on the first T in {2, 3} cards; the prompt's KV and recurrent state move to the TP layout at its end.
//   pp          mode B: prompts and decode steps both run layer-pipelined over N >= 2 stages; several sequences are
//               interleaved across the stages so every card works (c >= N).
//   pptp        PP x TP: mode B whose stages are tensor-parallel groups of t <= 3 cards (FLASH_PP_MAP=0,1|2,3 or
//               FLASH_PP_TP=t): each stage's layers are split TP-wise over its cards (all-reduces inside the group), the
//               residual rows hop from every rank of a stage to the ranks of the next.
// Nothing here assumes 2 or 3 cards: partitions, schedules and budgets take any N in [2, kLayers].
#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <mutex>
#include <string>
#include <vector>

namespace flash_pp {

enum class Par { TP = 0, PP_PREFILL = 1, PP = 2, AUTO = 3, PPTP = 4 };

inline const char* par_name(Par p) {
    return p == Par::TP ? "tp" : p == Par::PP_PREFILL ? "pp_prefill" : p == Par::PP ? "pp" : p == Par::PPTP ? "pptp" : "auto";
}

// FLASH_PAR value -> mode; null / empty: TP (flash_run; the server passes auto_default = true: null / empty = AUTO, the
// boot-time pick below). false (and *err) on an unknown value.
inline bool parse_par(const char* s, Par* out, std::string* err = nullptr, bool auto_default = false) {
    if (!s || !*s) { *out = auto_default ? Par::AUTO : Par::TP; return true; }
    if (!strcmp(s, "tp")) { *out = Par::TP; return true; }
    if (!strcmp(s, "auto")) { *out = Par::AUTO; return true; }
    if (!strcmp(s, "pp_prefill") || !strcmp(s, "a")) { *out = Par::PP_PREFILL; return true; }
    if (!strcmp(s, "pp") || !strcmp(s, "b")) { *out = Par::PP; return true; }
    if (!strcmp(s, "pptp")) { *out = Par::PPTP; return true; }
    if (err) *err = std::string("FLASH_PAR=") + s + ": expected auto, tp, pp_prefill, pp or pptp";
    return false;
}

// ---------------------------------------------------------------- model shape (mirrors engine.h; static_asserts there)
#ifdef QE_Q35
constexpr int kLayers = 40;    // [qwen4-35b] (the cost model's per-layer numbers stay QFN's: planning only)
#else
constexpr int kLayers = 48;
#endif
constexpr int kQsaEvery = 4;   // layers 3, 7, ..., 47 are QSA (full attention), the others DeltaNet
constexpr int kPleLayer = 1;   // the n-gram embedding (PLE) block sits in layer 1
// the hyper-connection residual row (4 streams x hidden) crossing a stage boundary
#ifdef QE_Q35
constexpr int kRW = 4 * 2048;
#else
constexpr int kRW = 4 * 2560;
#endif
constexpr double kHopBytesPerRow = (double)kRW * 4;  // fp32: 40,960 B per token per boundary
inline bool is_qsa(int li) { return li % kQsaEvery == kQsaEvery - 1; }

// Bytes of the INT4 checkpoint as the engine lays it out (sizes from the loader: Flash-Next GRP_BYTES = 506,880 per
// 128-wide expert group, 513 experts x 5 groups per layer (QE_Q35: ckpt_grp_bytes below); dense parts from the per-card numbers of the PP=2 gate,
// scaled to the whole layer).
// bytes of one QSA layer's K / V + scales per token: 1,040 (FP8) or 576 (4-bit, FLASH_KV_BITS=4); the engine sets it
// when it resolves the KV format (engine.cu kv4_mode), before any plan (the unit tests keep FP8)
inline double& kv_layer_bytes() { static double b = 1040.0; return b; }
// bytes of one QSA layer's pooled indexer key per token: 64 (bf16, 256 B per block of 4) or 36 (FLASH_IDX_BITS=8: INT8
// records of 144 B); the engine sets it with the key format (load_weights.cuh idx_key_setup), before any plan
inline double& idx_key_bytes() { static double b = 64.0; return b; }
// [q35-nf4 L3] the checkpoint is A-NF4 (layer 0 carries mlp.experts.nf4_levels; [q35-kf] or kf_levels, same bytes): the shared expert as 4 INT8 records of
// 798,720 B per layer instead of 4 INT4 groups, PLE key / value INT8; set by the callers once the files are open
// ([q35-nf4-lite]: NF4 shared expert in slots + INT4 PLE = A's bytes, false)
inline bool& ckpt_nf4() { static bool b = false; return b; }
// [q35-kf-rev L3] any layer (not only layer 0) with an NF4 / kf tag and the BF16 shared expert plans A-NF4 bytes (a mixed
// checkpoint over-plans its INT4 layers instead of under-planning the INT8 ones)
template <class ST> bool ckpt_nf4_of(const ST& st) {
    for (int l = 0; l < 256; l++) {
        const std::string p = "model.language_model.layers." + std::to_string(l) + ".mlp.";
        if ((st.has(p + "experts.nf4_levels") || st.has(p + "experts.kf_levels")) && st.has(p + "shared_expert.gate_proj.weight")) return true;
    }
    return false;
}
// [q35-int6] bytes of one expert group (QE_Q35: INT4 / NF4 405,504, INT6 602,112 = engine.h GRP_BYTES6); A-INT6 also has
// the INT8 shared-expert records and PLE (ckpt_nf4 true); set by the callers with ckpt_nf4
inline double& ckpt_grp_bytes() { static double b = 405504.0; return b; }
struct ModelBytes {
#ifdef QE_Q35
    // [q4pp] Qwen4-35B-A3B (config dims; stage memory measured on GPU0 + GPU2)
    double expert_layer = ckpt_nf4() ? 1024.0 * ckpt_grp_bytes() + 4.0 * 798720.0  // A-NF4: 0.418 GB (A-INT6 0.620 GB)
                                     : 1028.0 * ckpt_grp_bytes();  // 0.417 GB: 256 x 4 routed + 4 shared groups
    double gdn_dense = 34.0e6;                // INT8 in (12,288 x 2048) / out (2048 x 4096), a / b, conv, norms
    double qsa_dense = 29.0e6;                // q + gate, k / v, o, indexer
    double hc_layer = 9.0e6;
    double router_layer = 0.6e6;
    double ple = ckpt_nf4() ? 5.0e6 + 10.6e6 : 5.0e6;  // (A-NF4: key 8192 x 2048 / value 2048 x 2048 INT8 instead of INT4)
    double lm_head = 0.26e9;                  // INT4 screen of the two-stage head (one rank: the whole vocabulary)
    double draft_head = 0.134e9;
    double mtp_dense = 0.05e9;
    double mtp_experts = 1028.0 * ckpt_grp_bytes();  // ([q35-int6] stored as INT6 codes in an INT6 checkpoint)
    double kv_tok_layer = kv_layer_bytes() + idx_key_bytes();
    double dn_state_layer = 32.0 * 128 * 128 * 4 + 3.0 * (2 * 16 * 128 + 32 * 128) * 4;
    double row_buf = 72.0 * 1024 * 2048 / 2560;
    double ctx_overhead = 0.9e9;
#else
    double expert_layer = 2565.0 * 506880.0;  // 1.300 GB: all expert groups of one layer (routed + shared)
    double gdn_dense = 30.5e6;                // DeltaNet in / out projections, a / b, conv, norms (one whole layer)
    double qsa_dense = 38.3e6;                // QSA q / k / v / gate / o, indexer projection, norms
    double hc_layer = 15.2e6;                 // the two hyper-connection reads of a layer (INT8, replicated in TP)
    double router_layer = 1.4e6;              // INT8 router (528 x 2560)
    double ple = 16.5e6;                      // layer 1: PLE key / value projections + norms + conv
    double lm_head = 0.636e9;                 // INT8 lm_head (248,320 x 2560)
    double draft_head = 0.168e9;              // balanced draft head (65,536 rows)
    double mtp_dense = 0.07e9;                // MTP block: its QSA layer, fc_embedding / fc_hidden, HC, router
    double mtp_experts = 1.300e9;             // its expert groups
    double kv_tok_layer = kv_layer_bytes() + idx_key_bytes();  // one QSA layer, one token: K / V + scales (1,040 B fp8, 576 B 4-bit) + pooled indexer key
    double dn_state_layer = 48.0 * 128 * 128 * 4 + 3.0 * (2 * 16 * 128 + 48 * 128) * 4;  // DeltaNet S + conv history, one sequence
    double row_buf = 72.0 * 1024;             // prefill batch buffers per row (R, HC sums, x / xh, part, y, router, n-gram rows, MoE slots)
    double ctx_overhead = 0.9e9;              // CUDA context, cuBLAS / graph workspaces, small tables per card
#endif
};

// Prefill cost per layer, ms per 1K prompt tokens of ONE card doing the whole layer (TP measurements x 2 cards:
// 2-GPU nsys 10K / 90K, per card: MoE 92.8 / 88.8 ms/1K over 48 + MTP
// layers, QSA attention + indexer + exchanges 47 / 70 over 12 layers, GDN GEMM + chunk kernels 42 / 37 over 36 layers,
// HC 19 over 48). The exchanges inside a TP layer vanish in PP; they stay in the numbers as a margin.
struct CostModel {
    double moe = 2 * 92.8 / 49;       // 3.79 ms/1K per layer (whole layer on one card)
    double gdn = 2 * 42.3 / 36;       // 2.35
    double qsa_10k = 2 * 47.0 / 12;   // 7.83 at a 10K context
    double qsa_90k = 2 * 70.4 / 12;   // 11.7 at 90K (block selection + attention grow with the context)
    double hc = 2 * 19.6 / 48;        // 0.82
    double head_last = 2.0;           // final mixer + lm_head of the batch's last row + MTP fill (approx. one QSA mixer)
    double mtp_layer = 0.0;           // MTP block over the prompt rows (set from moe + qsa when the MTP fill runs)
    double ple_first = 1.0;           // PLE block (n-gram rows) on the stage that holds layer 1
    // ms per 1K tokens of layer li at a mean context ctx (tokens)
    double layer(int li, double ctx) const {
        double mix = gdn;
        if (is_qsa(li)) {
            const double f = std::clamp((ctx - 10000.0) / 80000.0, 0.0, 1.5);
            mix = qsa_10k + f * (qsa_90k - qsa_10k);
        }
        return moe + mix + hc + (li == kPleLayer ? ple_first : 0.0);
    }
};

// Decode cost per layer in layer-equivalents of a verify step (m = 4 rows): every trunk layer reads its dense weights and
// the touched experts about alike (QSA ~1.1x a DeltaNet layer). The last stage also runs the final mixer + full lm_head
// (636 MB INT8), the draft head per MTP draft (168 MB) and the MTP block per draft: ~1.7-2.0 ms on a ~5-7 ms stage step
// of 24 layers, i.e. ~5 layer-equivalents at k = 3.
struct DecodeCost {
    double gdn = 1.0, qsa = 1.1;
    double head = 5.0;     // last stage, k = 3 MTP drafts
    double layer(int li) const { return is_qsa(li) ? qsa : gdn; }
};

// ---------------------------------------------------------------- stage partition
// Contiguous layer ranges for n stages: bounds[s] .. bounds[s + 1]. stage_time(s, l0, l1) is the time of stage s
// running layers [l0, l1) (it may include memory-bound terms, the head on the last stage, ...); the partition minimizes
// the slowest stage (the pipeline's throughput) by dynamic programming over all contiguous splits (n x L^2), ties to
// the earlier cut. Every stage gets at least one layer.
inline std::vector<int> partition(int n, int L, const std::function<double(int, int, int)>& stage_time) {
    if (n < 1 || n > L) return {};
    const double INF = std::numeric_limits<double>::infinity();
    // f[s][j]: best max stage time of stages 0..s-1 covering layers [0, j); arg[s][j]: start of stage s - 1
    std::vector<std::vector<double>> f(n + 1, std::vector<double>(L + 1, INF));
    std::vector<std::vector<int>> arg(n + 1, std::vector<int>(L + 1, -1));
    f[0][0] = 0.0;
    for (int s = 1; s <= n; s++)
        for (int j = s; j <= L - (n - s); j++)
            for (int i = s - 1; i < j; i++) {
                if (f[s - 1][i] == INF) continue;
                const double v = std::max(f[s - 1][i], stage_time(s - 1, i, j));
                if (v < f[s][j] - 1e-12) { f[s][j] = v; arg[s][j] = i; }
            }
    std::vector<int> b(n + 1);
    b[n] = L;
    for (int s = n; s >= 1; s--) b[s - 1] = arg[s][b[s]];
    return b;
}

// Partition for prefill and decode at once: stage cost = (1 - w) x its share of the prefill time + w x its share of the
// decode time (each normalized by its mean per stage), the max over stages minimized. w = 0: prefill only (mode A, whose
// decode is TP); mode B: w = FLASH_PP_DECODE_W (default 0.5).
inline std::vector<int> partition_mixed(int n, const CostModel& cm, double ctx, const DecodeCost& dc, double w) {
    double pf_tot = cm.head_last, dc_tot = dc.head;
    for (int li = 0; li < kLayers; li++) { pf_tot += cm.layer(li, ctx); dc_tot += dc.layer(li); }
    return partition(n, kLayers, [&](int s, int l0, int l1) {
        double pf = 0, de = 0;
        for (int li = l0; li < l1; li++) { pf += cm.layer(li, ctx); de += dc.layer(li); }
        if (s == n - 1) { pf += cm.head_last; de += dc.head; }
        return (1 - w) * pf / (pf_tot / n) + w * de / (dc_tot / n);
    });
}

// Heterogeneous cards: the same blend with each stage's time divided by its card's speed (relative to the reference
// card the cost model was fit on: pf = prefill compute, dc = decode memory bandwidth, from the boot calibration) plus
// the prefill staging of the experts that do not fit its card's free VRAM (per 4096-row micro-batch at h2d).
struct CardSpeed { double pf = 1.0, dc = 1.0, free = 22e9; };
inline bool cards_uneven(const std::vector<CardSpeed>& c, double tol = 0.10, double mem_tol = 2e9) {
    for (const CardSpeed& x : c)
        for (const CardSpeed& y : c)
            if (x.pf > y.pf * (1 + tol) || x.dc > y.dc * (1 + tol) || x.free > y.free + mem_tol) return true;
    return false;
}
struct ModelBytes;
inline double stage_host_bytes(int l0, int l1, bool last, double free_bytes);
inline std::vector<int> partition_cards(int n, const CostModel& cm, double ctx, const DecodeCost& dc, double w,
                                        const std::vector<CardSpeed>& cs, double h2d) {
    double pf_tot = cm.head_last, dc_tot = dc.head;
    for (int li = 0; li < kLayers; li++) { pf_tot += cm.layer(li, ctx); dc_tot += dc.layer(li); }
    return partition(n, kLayers, [&](int s, int l0, int l1) {
        double pf = 0, de = 0;
        for (int li = l0; li < l1; li++) { pf += cm.layer(li, ctx); de += dc.layer(li); }
        if (s == n - 1) { pf += cm.head_last; de += dc.head; }
        const CardSpeed& c = cs[s];
        pf /= std::max(0.05, c.pf);
        de /= std::max(0.05, c.dc);
        pf += stage_host_bytes(l0, l1, s == n - 1, c.free) / h2d * 1e3 / 4.096;  // ms per 1K prompt tokens
        return (1 - w) * pf / (pf_tot / n) + w * de / (dc_tot / n);
    });
}

// FLASH_PP_LAYERS=a,b,c,...: layers per stage (as many numbers as stages, each >= 1, summing to kLayers) -> bounds;
// empty: none given. *err on a malformed value.
inline std::vector<int> parse_layers(const char* s, int n, std::string* err) {
    std::vector<int> b;
    if (!s || !*s) return b;
    b.push_back(0);
    const char* p = s;
    while (*p) {
        char* e = nullptr;
        const long v = strtol(p, &e, 10);
        if (e == p || v < 1) { *err = std::string("FLASH_PP_LAYERS=") + s + ": positive layer counts expected"; return {}; }
        b.push_back(b.back() + (int)v);
        p = e;
        if (*p == ',') p++;
        else if (*p) { *err = std::string("FLASH_PP_LAYERS=") + s + ": comma-separated counts expected"; return {}; }
    }
    if ((int)b.size() != n + 1 || b.back() != kLayers) {
        char m[160];
        snprintf(m, sizeof m, "FLASH_PP_LAYERS=%s: %d stages need %d counts summing to %d", s, n, n, kLayers);
        *err = m;
        return {};
    }
    return b;
}

// ---------------------------------------------------------------- PP x TP stage groups (FLASH_PAR=pptp)
// A stage is a TP group of t cards (1 <= t <= kMaxGroupTp). The groups come from FLASH_PP_MAP ("0,1|2,3": device
// indices, '|' between stages, ',' inside one; a device may appear in two stages, a test of the split on fewer cards,
// but not twice in one group) or from FLASH_PP_TP=t over the device list (consecutive groups of t, the last one takes
// the rest). Returns the groups (empty + *err on a malformed map).
constexpr int kMaxGroupTp = 3;   // make_plan: 2 or 3 TP ranks (TP4 is a separate item)
constexpr int kMaxWorkers = 16;  // the server's per-rank tables (run() monitor)
inline std::vector<std::vector<int>> parse_stage_map(const char* map, const std::vector<int>& devs, int tp, std::string* err) {
    std::vector<std::vector<int>> g;
    auto fail = [&](const std::string& m) { *err = m; return std::vector<std::vector<int>>{}; };
    if (map && *map) {
        std::vector<int> cur;
        const char* p = map;
        while (true) {
            char* e = nullptr;
            const long v = strtol(p, &e, 10);
            if (e == p || v < 0) return fail(std::string("FLASH_PP_MAP=") + map + ": device indices expected (e.g. 0,1|2,3)");
            for (int x : cur)
                if (x == (int)v) return fail(std::string("FLASH_PP_MAP=") + map + ": a device twice in one stage");
            cur.push_back((int)v);
            p = e;
            if (*p == ',') { p++; continue; }
            g.push_back(cur);
            cur.clear();
            if (*p == '|') { p++; continue; }
            if (*p) return fail(std::string("FLASH_PP_MAP=") + map + ": ',' inside a stage, '|' between stages");
            break;
        }
    } else {
        if (tp < 1) return fail("FLASH_PP_TP: a group size >= 1 expected");
        for (size_t i = 0; i < devs.size(); i += tp) {
            std::vector<int> cur;
            for (size_t j = i; j < std::min(devs.size(), i + (size_t)tp); j++) cur.push_back(devs[j]);
            g.push_back(cur);
        }
        // a 1-card remainder after bigger groups stays its own stage (e.g. 5 cards, t = 2: 2 | 2 | 1)
    }
    if (g.size() < 2) return fail("FLASH_PAR=pptp: at least 2 stages expected (FLASH_PP_MAP / FLASH_PP_TP)");
    int nw = 0;
    for (auto& x : g) {
        if ((int)x.size() > kMaxGroupTp) {
            char m[160];
            snprintf(m, sizeof m, "FLASH_PAR=pptp: a stage of %zu cards (TP groups hold 1 to %d cards)", x.size(), kMaxGroupTp);
            return fail(m);
        }
        nw += (int)x.size();
    }
    if (nw > kMaxWorkers) return fail("FLASH_PAR=pptp: more than 16 ranks");
    // one KV period for every stage (make_stage_plans): TP groups of one size, plus single cards
    int T = 1;
    for (auto& x : g) T = std::max(T, (int)x.size());
    for (auto& x : g)
        if (x.size() != 1 && (int)x.size() != T) return fail("FLASH_PAR=pptp: TP groups of one size expected (single cards may mix in)");
    return g;
}
inline std::string stage_map_str(const std::vector<std::vector<int>>& g) {
    std::string o;
    for (size_t s = 0; s < g.size(); s++) {
        if (s) o += "|";
        for (size_t r = 0; r < g[s].size(); r++) o += (r ? "," : "") + std::to_string(g[s][r]);
    }
    return o;
}
// Relative speed of a TP group of t cards vs one card running the same layers (fits on 3 x 3090, P2P):
//   decode (c = 1 verify step of 4 rows): one card's step = replicated R 5.2 ms + split S 9.8 ms; a TP-t step =
//   R + S / t + all-reduces 0.38 / 0.45 / 0.54 ms (t = 2 / 3 / 4) -> 1.43 / 1.68 / 1.83;
//   prefill: TP prefill fit A + B / t (10K / 90K) against mode B's 0.290 card-ms per token -> 1.78 / 2.1 / 2.3.
// Without peer access the TP group's collectives are host-staged: decode +0.4 ms of the 15 ms (x 0.97), prefill
// +0.047 ms per token (x 0.78 at t = 2..3).
inline double group_speed_decode(int t, bool p2p = true) {
    static const double v[5] = {1.0, 1.0, 1.43, 1.68, 1.83};
    const double x = v[std::clamp(t, 1, 4)];
    return t > 1 && !p2p ? x * 0.97 : x;
}
inline double group_speed_prefill(int t, bool p2p = true) {
    static const double v[5] = {1.0, 1.0, 1.78, 2.1, 2.3};
    const double x = v[std::clamp(t, 1, 4)];
    return t > 1 && !p2p ? x * 0.78 : x;
}
// The cards of the groups as CardSpeed entries for partition_cards: a group's speed = the TP speed-up x its slowest
// card (TP waits on it every layer), its free memory = the sum of its cards' (the stage's expert groups spread over
// them). cards: per device of the group (empty: equal 3090s).
inline std::vector<CardSpeed> group_speeds(const std::vector<std::vector<int>>& g, const std::vector<CardSpeed>& per_group_min,
                                           bool p2p = true) {
    std::vector<CardSpeed> v;
    for (size_t s = 0; s < g.size(); s++) {
        const int t = (int)g[s].size();
        CardSpeed c = s < per_group_min.size() ? per_group_min[s] : CardSpeed{};
        c.pf *= group_speed_prefill(t, p2p);
        c.dc *= group_speed_decode(t, p2p);
        c.free *= t;
        v.push_back(c);
    }
    return v;
}

// ---------------------------------------------------------------- per-stage memory
struct Card {
    double vram = 24e9;      // bytes
    double h2d = 24e9;       // host -> device bytes/s (expert staging, KV in RAM)
};
struct StageMem {
    double fixed = 0;        // dense weights, HC, router, head / MTP dense, buffers, context
    double experts = 0;      // expert bytes the stage's layers need
    double resident = 0;     // of them in VRAM
    double host = 0;         // host-backed (staged per prefill batch, zero-copy / cached in decode)
    double kv_tok = 0;       // VRAM bytes per context token of this stage (its QSA layers, all positions)
    double kv_tokens = 0;    // tokens of KV that fit next to the minimum resident experts (the pool)
};
// Stage s of n holding layers [l0, l1): rows = prefill batch rows (its buffers), kv_reserve = VRAM kept for the KV
// pool, ring = staging ring bytes. The last stage holds lm_head, the draft head and (mtp) the MTP block.
inline StageMem stage_mem(const ModelBytes& mb, const Card& c, int l0, int l1, bool last, bool mtp, int rows,
                          double kv_reserve, double ring) {
    StageMem m;
    int nq = 0;
    for (int li = l0; li < l1; li++) {
        nq += is_qsa(li);
        m.fixed += (is_qsa(li) ? mb.qsa_dense : mb.gdn_dense) + mb.hc_layer + mb.router_layer + (li == kPleLayer ? mb.ple : 0.0);
        m.experts += mb.expert_layer;
    }
    if (last) {
        m.fixed += mb.lm_head + mb.draft_head + 2 * mb.hc_layer;  // + the final mixer
        if (mtp) { m.fixed += mb.mtp_dense; m.experts += mb.mtp_experts; nq++; }
    }
    m.fixed += mb.ctx_overhead + rows * mb.row_buf + ring;
    m.kv_tok = nq * mb.kv_tok_layer;
    const double room = std::max(0.0, c.vram - m.fixed - kv_reserve);
    m.resident = std::min(m.experts, room);
    m.host = m.experts - m.resident;
    m.kv_tokens = m.kv_tok > 0 ? (kv_reserve + std::max(0.0, room - m.experts)) / m.kv_tok : 0;
    return m;
}

// [q4pp-res] mode A stage with shared expert views and resident copies (FLASH_PP_VIEW_RES): the expert groups of its
// layers that its card's TP rank does not hold (the other ng - 1 ranks' share), copied once into the stage's VRAM
inline double view_res_bytes(const ModelBytes& mb, int l0, int l1, int ng) {
    return ng > 1 ? (double)(l1 - l0) * mb.expert_layer * (ng - 1) / ng : 0.0;
}

// expert bytes of a stage that do not fit next to its fixed part in free_bytes (host-backed, staged per micro-batch)
inline double stage_host_bytes(int l0, int l1, bool last, double free_bytes) {
    const ModelBytes mb;
    return stage_mem(mb, Card{free_bytes, 24e9}, l0, l1, last, true, 8704, 0.0, 2.0e9).host;
}

// A TP card of t ranks (today's layout: 1/t of every layer's expert groups and dense heads, HC / router replicated,
// lm_head split, MTP split): the same fields.
inline StageMem tp_mem(const ModelBytes& mb, const Card& c, int t, bool mtp, int rows, double kv_reserve, double ring) {
    StageMem m;
    for (int li = 0; li < kLayers; li++) {
        m.fixed += (is_qsa(li) ? mb.qsa_dense : mb.gdn_dense) / t + mb.hc_layer + mb.router_layer + (li == kPleLayer ? mb.ple : 0.0);
        m.experts += mb.expert_layer / t;
    }
    m.fixed += (mb.lm_head) / t + mb.draft_head / t + 2 * mb.hc_layer;
    if (mtp) { m.fixed += mb.mtp_dense; m.experts += mb.mtp_experts / t; }
    m.fixed += mb.ctx_overhead + rows * mb.row_buf + ring;
    m.kv_tok = (kLayers / kQsaEvery + (mtp ? 1 : 0)) * mb.kv_tok_layer / t;
    const double room = std::max(0.0, c.vram - m.fixed - kv_reserve);
    m.resident = std::min(m.experts, room);
    m.host = m.experts - m.resident;
    m.kv_tokens = m.kv_tok > 0 ? (kv_reserve + std::max(0.0, room - m.experts)) / m.kv_tok : 0;
    return m;
}

// ---------------------------------------------------------------- prefill schedule
// The pipeline runs a prompt of P tokens as micro-batches (b rows each; a tail of <= 512 rows joins the last batch, as
// PpEngine::prefill cuts): stage s runs batch j after stage s - 1 handed it over and after its own batch j - 1. The wall
// is simulated exactly under the model (uneven stages included), not a closed formula: the fill is the first FULL batch
// through stages 0..N-2, and every batch boundary costs the hop.
//   batch time on a stage: compute b x u / 1000 ms, or the staging of its host-backed experts (host / h2d) when that is
//   longer (the ring copies overlap compute); below stage_min rows the engine reads them zero-copy instead (no staging,
//   FLASH_PF_STAGE_MIN): compute + host / h2d, not overlapped (pessimistic)
//   hop: legs x rows x 40,960 B / link (2 legs through pinned host: D2H then H2D; 1 leg peer-to-peer); with overlap
//   (copy stream, per-512-row chunk events) only one chunk's copy is exposed per leg
struct PfStage {
    double u = 0;          // compute ms per 1K rows
    double host = 0;       // host-backed expert bytes staged per batch
    double h2d = 24e9;
    double fixed = 0;      // ms per batch whatever its rows: every resident expert group read once (bytes / HBM), the
                           // launches of the batch graph (pf_fixed_ms); it is what keeps all-resident stages off tiny batches
};
inline double pf_fixed_ms(double resident_bytes, double hbm = 900e9, double launch_ms = 3.0) {
    return resident_bytes / hbm * 1e3 + launch_ms;
}
struct HopModel {
    double link = 22e9;    // bytes / s of one leg
    int legs = 2;          // 2: through pinned host, 1: peer-to-peer
    bool overlap = false;  // copy stream with chunk events
    int stage_min = 2048;  // rows from which the ring stages (FLASH_PF_STAGE_MIN)
};
inline double pf_batch_ms(const PfStage& s, int b, int stage_min = 2048) {
    const double c = b * s.u / 1000.0 + s.fixed, h = s.h2d > 0 ? s.host / s.h2d * 1e3 : 0.0;
    return b < stage_min ? c + h : std::max(c, h);
}
inline double pf_hop_ms(int b, const HopModel& hm) {
    const int rows = hm.overlap ? std::min(b, 512) : b;
    return hm.legs * rows * kHopBytesPerRow / hm.link * 1e3;
}
inline std::vector<int> pf_cuts(long long P, int b) {  // the driver's cuts (PpEngine::prefill): b rows, a <= 512-row tail joins
    std::vector<int> c;
    for (long long i = 0; i < P;) {
        const long long r = P - i;
        const int m = (int)(r <= b + 512 ? r : b);
        c.push_back(m);
        i += m;
    }
    return c;
}
inline double pf_wall_ms(const std::vector<PfStage>& st, long long P, int b, const HopModel& hm) {
    if (st.empty() || b <= 0 || P <= 0) return 0;
    const std::vector<int> cut = pf_cuts(P, b);
    const int n = (int)st.size(), nb = (int)cut.size();
    std::vector<double> fin(n, 0.0);  // finish time of each stage's latest batch
    for (int j = 0; j < nb; j++)
        for (int s = 0; s < n; s++) {
            const double ready = s ? fin[s - 1] + pf_hop_ms(cut[j], hm) : 0.0;  // fin[s - 1] is batch j there already
            fin[s] = std::max(ready, fin[s]) + pf_batch_ms(st[s], cut[j], hm.stage_min);
        }
    return fin[n - 1];
}
// The best micro-batch rows among multiples of 512 in [lo, hi] (the engine's batch buffers bound hi).
inline int pick_microbatch(const std::vector<PfStage>& st, long long P, int lo, int hi, const HopModel& hm) {
    int best = lo;
    double bt = std::numeric_limits<double>::infinity();
    for (int b = lo; b <= hi; b += 512) {
        const double t = pf_wall_ms(st, P, b, hm);
        if (t < bt - 1e-9) { bt = t; best = b; }
        if (b >= P) break;
    }
    return best;
}
// [pp-pieces] The pieces a stage runs a queued micro-batch of m rows in: their ends, ascending, the last one m.
// A prompt's micro-batches are cut once, when it is queued. Rows past `mid` live in the tails of the K / V arrays, which are
// free only while the K / V rows in use end below them, and those can rise until the batch runs (a paused reply comes back).
// Up to `mid` rows live in memory of their own: such a piece runs at any fill of the pool, so the cut never comes out empty.
// One RankRoom per rank of the stage: every rank must run the same pieces. All have room: one piece, the batch as it was cut.
struct RankRoom { bool fits; int mid; };
inline std::vector<int> batch_pieces(int m, const std::vector<RankRoom>& ranks, int unit) {
    int most = m;
    for (const RankRoom& r : ranks)
        if (!r.fits) most = std::min(most, std::max(1, r.mid));
    const int np = (m + most - 1) / most;                                  // as few pieces as fit,
    const int len = std::min(most, ((m + np - 1) / np + unit - 1) / unit * unit);  // of equal rows (no short one at the end)
    std::vector<int> ends;
    for (int at = 0; at < m;) ends.push_back(at = np == 1 ? m : std::min(m, at + len));
    return ends;
}


// ---------------------------------------------------------------- per-request pick: TP prefill vs pipelined prefill
// TP prefill of P tokens in passes (batches) of up to B rows on t cards (all cards in parallel, so one card's time):
//   per pass of b rows: max(compute b x u + fixed, restaging the card's host-backed experts host / h2d) + the exposed part
//   of its exchanges (b x xb bytes per token per card over the link at xlink) - the exchanges overlap compute except
//   `expose` of them.
// The floors of a run (bench tables): staging = passes x host / h2d, exchange = P x xb / xlink.
struct TpModel {
    double u = 0.157;      // ms per row per pass of compute (2 x 3090 fit: 90K 15.06 s in 11 passes at a 24.8 GB/s host link)
    double fixed = 3.0;    // ms per pass (launches)
    double host = 14.4e9;  // host-backed expert bytes per card, restaged every pass
    double h2d = 24e9;     // host -> card bytes / s (probe)
    double xb = 555e3;     // exchange bytes per token per card (2 cards, QX_LOCAL + MOE_AGQ; pp2_gate step 2)
    double xlink = 26e9;   // per-card bytes / s of the exchange path (P2P / CE / host-staged, probe)
    double expose = 0.3;   // fraction of the exchange time not hidden behind compute
    int B = 8192;          // rows per pass (big batches)
};
inline int tp_passes(long long P, int B) { return (int)pf_cuts(P, B).size(); }
inline double tp_prefill_ms(const TpModel& m, long long P) {
    double t = 0;
    for (int b : pf_cuts(P, m.B)) {
        const double comp = b * m.u + m.fixed, stg = m.h2d > 0 ? m.host / m.h2d * 1e3 : 0.0;
        t += std::max(comp, stg) + m.expose * b * m.xb / m.xlink * 1e3;
    }
    return t;
}
inline double tp_staging_floor_ms(const TpModel& m, long long P) { return tp_passes(P, m.B) * (m.h2d > 0 ? m.host / m.h2d * 1e3 : 0.0); }
inline double tp_exchange_floor_ms(const TpModel& m, long long P) { return P * m.xb / m.xlink * 1e3; }
// Pipelined prefill time from the stages' model (pf_wall_ms) and the TP time: the pick is PP when it is faster by more
// than `margin` (the hand-over and a cold start are not in the model). Returns the smallest prompt (tokens, step 1024)
// from which PP wins and keeps winning up to max_p, or -1 when it never does.
inline long long pp_threshold(const std::function<double(long long)>& tp_ms, const std::function<double(long long)>& pp_ms,
                              long long max_p = 262144, double margin = 0.05) {
    long long th = -1;
    for (long long p = 1024; p <= max_p; p += 1024) {
        const bool win = pp_ms(p) * (1.0 + margin) < tp_ms(p);
        if (win && th < 0) th = p;
        if (!win) th = -1;
    }
    return th;
}

// ---------------------------------------------------------------- decode interleave (mode B)
// c running sequences on n stages: g = min(c, n + 1) groups in flight, sequences dealt round robin (sizes differ by at
// most one). At any moment stage s works on one group; n + 1 groups keep every stage busy across the host turn-around
// between a group's last stage and its next first stage (tokens back, drafts, the next step's inputs). Returns the
// group of every sequence.
inline int decode_ngroups(int c, int n) { return std::max(1, std::min(c, n + 1)); }
inline std::vector<int> decode_groups(int c, int n) {
    std::vector<int> g(std::max(c, 0));
    const int ng = decode_ngroups(c, n);
    for (int i = 0; i < c; i++) g[i] = i % ng;
    return g;
}
// Steady-state group steps per second of the interleaved pipeline: g groups circulate over n stages, a group's step
// takes n stage times + n hops + the host turn-around (round); the rate is g per round, at most one group step per
// slowest-stage time (+ hop) once the stages never idle.
inline double decode_group_steps_per_s(int g, int n, double stage_ms, double hop_ms, double host_ms) {
    const double round = n * (stage_ms + hop_ms) + host_ms;
    const double bound = (double)g / round;                               // groups per ms limited by the round trip
    const double pipe = 1.0 / (stage_ms + hop_ms);                        // one group per stage time at best
    return 1e3 * std::min(bound, pipe);
}

// ---------------------------------------------------------------- boot-time pick (server FLASH_PAR=auto)
// TP or mode B for the whole run, from the startup probes (peer access, the host link, the path the TP exchanges take)
// and a cost model of a typical agent request at concurrency c (default 4 and 8): its uncached prompt (P tokens) and its
// reply (D tokens). Per request the machine spends prefill(P) + D / aggregate(c) seconds; mode B is picked only when the
// mean over the mix's concurrencies (1, 4, 8; capped at the server's sequences) is lower by more than `margin`.
// Calibration (3 x 3090, PCIe 4.0 x16, 2026-11-01):
//   TP prefill with P2P: 2 cards 10K 1.65 s / 90K 15.06 s, 3 cards 1.36 / 13.08 s; without P2P (host-staged exchanges)
//   3 cards 3.75 / 12.55 (32K) / 34.95 s: +0.244 ms per prompt token; TP decode c=1 step 9.63 ms (P2P) vs 12.72 ms
//   (host-staged), +3.1 ms per step. Mode B prefill 2 cards 2.33 / 13.80 s, 3 cards 1.57 / 9.30 s (with or without
//   P2P: 1.51 / 9.62 s, the hop is hidden). Decode aggregates (tok/s, p2k prompt, k = 3) below.
// The TP exchange inputs come from the probed path: P2P none, copy engine small, host staging a per-token and a per-step
// cost scaled by the probed host rate (the TP no-P2P path is being reworked: FLASH_PAR_TP_XMS / FLASH_PAR_TP_XSTEP override
// both until the model is re-fit).
struct PickIn {
    int n = 3;                    // cards
    int tp_path = 0;              // the TP exchanges' path (comm.cuh kXferP2P 0, kXferCE 1, kXferHost 2)
    bool p2p = true;              // peer access between the cards (mode B's hop goes peer-to-peer)
    double h2d = 24.8e9;          // host -> card bytes / s (probe_host_link, the slowest card)
    double vram = 24e9;           // bytes per card (smallest)
    double tp_x_ms_tok = -1;      // exposed TP exchange cost per prompt token (ms); < 0: from the path and h2d
    double tp_x_ms_step = -1;     // the same per decode step (ms); < 0: from the path
    long long P = 8192;           // uncached prompt tokens of a typical request
    int D = 512;                  // reply tokens
    std::vector<int> cs = {1, 4, 8};  // concurrencies of the mix (the server caps them at its sequences)
    std::vector<CardSpeed> cards; // boot calibration, relative to the median card (empty: equal cards)
    double uneven_tol = 0.25;     // max / min speed above 1 + this: the cards count as uneven (TP waits on the slowest)
    double margin = 0.10;
    int rounds = 4;               // mode B decode rounds per server call (pipeline fill / drain once per call) when
    bool persist = true;          // the server's decode pipeline is not persistent (FLASH_PPB_PERSIST=0)
    bool tp_fits = true;          // 4 cards: tp holds the requested context in the free VRAM (tp_fixed_need)
    bool verified = true;         // 4 cards: the data check ran and left nothing corrupt in use (comm p2p_verified)
};
struct PickOut {
    Par par = Par::TP;
    double tp_pf_s = 0, pp_pf_s = 0;                  // prefill of P tokens
    std::vector<double> tp_agg, pp_agg, tp_req, pp_req;  // per c: decode tok/s aggregate, seconds per request
    double x_ms_tok = 0, x_ms_step = 0;               // TP exchange costs used
    bool uneven = false;                              // the cards differ (calibration)
    std::string why;
};
// decode aggregate tok/s by concurrency (measured points, linear in between, flat past the last); TP: same prompt as
// mode B for c = 1, the server agent bench for c = 8 (867-939 on 3 cards, 446 on 2); c = 2 / 4 interpolated
struct DecTab { std::vector<double> c, tok; };
inline double dec_at(const DecTab& t, double c) {
    if (c <= t.c.front()) return t.tok.front() * c / t.c.front();
    for (size_t i = 1; i < t.c.size(); i++)
        if (c <= t.c[i]) return t.tok[i - 1] + (t.tok[i] - t.tok[i - 1]) * (c - t.c[i - 1]) / (t.c[i] - t.c[i - 1]);
    return t.tok.back();
}
inline DecTab tp_dec_tab(int n) {
    if (n == 2) return {{1, 8}, {205, 446}};
    if (n >= 4) return {{1, 8}, {420, 1020}};  // TP4: model, not measured
    return {{1, 8}, {400, 900}};
}
// mode B in flash_run (continuous pipeline); the server runs `rounds` steps per call, so each call fills and drains the
// pipeline once: efficiency rounds g / (rounds g + n - 1) with g = min(c, n + 1) groups
inline DecTab pp_dec_tab(int n) {
    if (n == 2) return {{1, 2, 4, 8, 16}, {120, 243, 291, 330, 324}};
    if (n >= 4) return {{1, 2, 4, 8, 16}, {220, 450, 610, 975, 1180}};  // B4: model
    return {{1, 2, 4, 8, 16}, {218, 450, 513, 800, 954}};
}
// The fixed part a TP rank needs per card, bytes: n cards, S slots, C tokens of context, KV in VRAM (dense weights, the
// slots' recurrent state, the KV pool, buffers; the experts can all be host-backed). Fitted to 2- / 3-card loads,
// 2026-11-03: 1.58 GB + 5.46 GB / n + (S - 1) x 206 MB / n + 24.8 KB x C / n + 0.9 GB (context,
// workspaces, margin).
// (24.8 KB per token was fitted with the FP8 cache: 13 KV layers x 1,040 B of it; the 4-bit cache takes 13 x 576 B)
inline double tp_ctx_tok_bytes() { return 24.8e3 - 13.0 * (1040.0 - kv_layer_bytes()); }
// [scale-s16] (review r2 L2) s16: the slots' recurrent state S is fp16 (Qwen4: 31.5 MB less per slot over the cards)
inline double tp_fixed_need(int n, int S, long long c, bool s16 = false) {
    return 1.58e9 + 5.46e9 / n + (S - 1) * (0.206e9 - (s16 ? 0.0315e9 : 0.0)) / n + tp_ctx_tok_bytes() * (double)c / n + 0.9e9;
}
// [q4-i59 M1] for the context-fit line's FLASH_CTX_FIT=0 lever only (the fit itself stays tp_fixed_need, user 12-06):
// what a load of the whole context really needs per card besides the routed experts, margins included, and the routed
// expert bytes per card. Qwen4: fitted to the measured loads of 2026-12-06 (1 card 262K,
// 2 cards 696K / 1M with 1 and 16 slots on 16 GB-emulated cards; the margins the expert budget keeps free, ~0.5 GB,
// included); QFN: tp_fixed_need itself (it is QFN's fit).
inline double tp_fixed_real(int n, int S, long long c) {
#ifdef QE_Q35
    return 3.9e9 + 2.2e9 / n + (S - 1) * 0.117e9 / n + 1.1 * (kLayers / kQsaEvery) * (kv_layer_bytes() + idx_key_bytes()) * (double)c / n + 0.5e9;
#else
    return tp_fixed_need(n, S, c);
#endif
}
// [small-vram] one small card: Qwen4 in plain TP on ONE card whose memory is below
// kSmallVramBytes (8 / 12 / 16 GB). The routed experts live in pinned host RAM, the hot ones in VRAM (resident groups,
// the expert cache in the KV-pool tail and in idle slots), so the start plans only the part without experts, with the
// calibrated tp_fixed_real (the QFN fit tp_fixed_need over-plans Qwen4 by ~1.3 GB plus 89 MB per slot and refused an
// 8 GB card that fits). The slots come before the context: the most of 4 / 2 / 1 whose part without experts fits at
// min(request, 32K) (KV in host RAM: no KV term); then the largest context that fits. 24 GB cards and several cards:
// unchanged (user 12-06). (review L5) 18 GiB, not 20: 20 GB-class cards (RTX 4000 Ada, A4500, 3080 20 GB) keep the
// 24 GB rules; they hold the dense part with room and nothing measured covers them in this mode.
// [q4-two-small-r1] two cards (plain TP2): the same mode per rank when the smaller card is below 14 GiB (2 x 8 / 2 x 12 GB;
// question 1): the calibrated fit with n = 2, lazy slots, the small cache policy, D3 off. 2 x 16 GB
// keeps the 24 GB TP2 rules (every expert resident at 262K, 16 slots, DFlash2; user 12-06). vram_total: the smaller card's
// total memory (small_card's argument; the reduction over the cards is smaller_card below)
constexpr double kSmallVramBytes = 18.0 * 1073741824.0;
constexpr double kSmallVram2Bytes = 14.0 * 1073741824.0;
// [q4-two-small-r1fix] (review L3) the drafter from the memory the cards have, not their size: DFlash2 while the smaller
// free memory is >= 9.4 GiB. Measured A-KF c=1, time for the code + narrative replies, DFlash2 vs MTP: 11.0 GiB free (2 x 12)
// -5.3 %, 10.3 GiB free (11.6 GiB cards with a desktop) -4.5 %, 9.5 GiB free (9.8 GiB cards) -1.6 %; 7.0 GiB free (2 x 8)
// MTP (R1: +13 % over master's DFlash2 with 16 slots). So a 12 GB card with a desktop keeps DFlash2, a 10 GB pair about
// at the line, 8 GB pairs MTP ( "R1 review fixes")
constexpr double kSmallDflFree = 9.4 * 1073741824.0;
// [q4-small-drafter] one card: the same rule with its own line. One card holds every routed group (a TP rank half), so the
// same free memory caches a smaller share and DFlash2's 6-row verify blocks miss more. Measured A-KF c=1 (code EN / PL,
// math, 2 narratives, time-weighted, DFlash2 vs MTP): 7.0 GiB free (8 GB) -8.4 %, 11.0 GiB free
// (12 GB) -6.6 %, 15.0 GiB free (16 GB) -0.8 % (code + math +2.4 %, prose -5.0 %). No one-card size wins, so the line
// sits above the measured break-even: 16 GiB free, which no 16 GB card reaches (MTP on every small card, as before; cards
// of 18 GiB or more leave the mode and keep DFlash2)
constexpr double kSmallDflFree1 = 16.0 * 1073741824.0;
inline double small_dfl_line(int ng) { return ng == 1 ? kSmallDflFree1 : kSmallDflFree; }
inline bool small_dfl(int ng, double total, double free) {
    return (ng == 1 || ng == 2) && std::min(total, free) >= small_dfl_line(ng);
}
// [q4-small-drafter] (issue #121) the start line's hint where FLASH_DFLASH=1 can pay on code: one card with 14 GiB free or
// more (16 GB class: English code +11.7 %, math +7.9 %; Polish code -11.3 %, prose -4 to -6 %)
inline bool small_dfl_code_hint(int ng, double free) { return ng == 1 && free >= 14.0 * 1073741824.0 && free < kSmallDflFree1; }
// [q4-two-small-r1fix] (review L6) the card whose total decides small mode: the index of the smallest total (the first of
// equal ones); a mixed pair gives the small card in either order
inline int smaller_card(const std::vector<double>& totals) {
    int k = 0;
    for (int i = 1; i < (int)totals.size(); i++)
        if (totals[i] < totals[k]) k = i;
    return k;
}
// (review L6) the parallel modes that two small cards can run in small mode: plain TP2, or auto (the pick then stays on TP2,
// small_par_override: PP2 has no Qwen4 decode path); PP x TP, pp and D3 (pp_prefill) do not
inline bool small_plain_tp(Par par, bool pptp) { return (par == Par::TP || par == Par::AUTO) && !pptp; }
// [scale-wide] the wider slot default: Qwen4 on 1 or 2 cards whose smallest is >= 22 GiB, TP decode (not the pipeline
// mode), no FLASH_MAX_SEQS (qe_create; unit-tested in qfn_pp_plan_unit). Not for a worker of the mixed replicas
// (QE_REPLICA_ID: not measured) nor Qwen4 on 3 cards; Flash-Next: 3 cards 32 ([qfn-hiconc-def]). Returns the slot
// count, 0: the usual default. 2 cards 32 (every expert stays resident); 1 card 24 ([scale-c1-24]: 32 slots won more at c32 (+13 %) but their state pushed expert groups to the host:
// 24K-prompt TTFT +6 %; 24 slots: c32 +6.9 %, c=1 and TTFT level)
// (review M1) 1 card: only up to the 262,144-token default context; a longer --max-ctx keeps 16 slots (each slot's ~117 MB, ~86 MB with fp16 state
// would come out of its context)
inline int wide_slots(bool q4, int ng, double smallest_gib, bool tp_decode, bool seqs_set, bool replica = false,
                      long long ctx = 262144, bool s16 = false) {
    // [qfn-hiconc-def] Flash-Next on 3 cards of >= 22 GiB (TP decode): 32 slots (3-card server c=32 +24.3 %, c=1 / c=16 /
    // 32K prompt level, context 262,144 either way: idle slots are lent to the expert cache)
    if (!q4 && ng == 3 && smallest_gib >= 22.0 && tp_decode && !seqs_set && !replica) return 32;
    if (!(q4 && (ng == 1 || ng == 2) && smallest_gib >= 22.0 && tp_decode && !seqs_set && !replica)) return 0;
    if (ng == 1 && ctx > 262144) return 0;
    return ng == 2 || s16 ? 32 : 24;  // ([scale-c1f16] fp16 slot state: half the per-slot bytes, 1 card holds 32 without the TTFT cost)
}
// [det-2card] Qwen4 on 2 cards where D3 is possible (d3_comm: peer access or FLASH_CP_HOST; KV in VRAM): does this start take
// plain TP2 because D3 is off? d3_wanted: FLASH_PP_CP (default 1); trunk_off: the switch that keeps the C workers' prefill trunk
// off (Worker::pf1r_env_off, e.g. FLASH_DETERMINISTIC=1), null: none. The 2-card default (auto): either one; FLASH_PAR=pp_prefill:
// the second only (with FLASH_PP_CP=0 it asks for the layer pipeline, mode A). Before, the default fell into mode A, whose
// stages did not fit next to the TP ranks on 2 x 24 GB
inline bool d3_off_tp2(Par par, int ncards, bool kv_ram, bool d3_comm, bool d3_wanted, const char* trunk_off) {
    if (ncards != 2 || kv_ram || !d3_comm) return false;
    return par == Par::AUTO ? !d3_wanted || trunk_off : par == Par::PP_PREFILL && d3_wanted && trunk_off;
}
// rows of the batch buffers for prefill batches of r rows in chunks of pfm: whole chunks, at most 31, + one (a short tail joins
// the last batch; the per-chunk masks are 32-bit)
inline int batch_buf_rows(int r, int pfm) { return std::max(pfm, std::min(31 * pfm, (r + pfm - 1) / pfm * pfm)) + pfm; }
inline Par small_par_override(Par picked, bool small) { return picked == Par::PP && small ? Par::TP : picked; }
// (review L6) the drafter default: small mode takes MTP unless the pair keeps DFlash2 (small_dfl); else DFlash2
inline int dfl_default_of(bool small, bool small_dfl_on) { return small && !small_dfl_on ? 0 : 1; }
// [q4-two-small-r1fix] (review M2) a mixed pair (totals more than 1 GiB apart) in small mode without a user split: the expert
// groups go to the cards in proportion to the room each has after the part without experts (free - fixed), clamped to
// 30-70 % and rounded to 5 %, so both ranks hold about the same share of their groups (the TP step waits for the slower
// rank; an even split left the small card's rank miss-bound and the big card's VRAM mostly idle). Equal cards: even (as
// before; also the reduction order of the reference outputs). Returns the weights, empty = the default split
// [q4-two-small-r2fix] (review L4) cards of one size (totals within 1 GiB) keep the even split even when their free memory
// differs (a desktop on one card): measured with 1 GiB more free on GPU0, a split by room (65 / 35) lost on 2 x 8 GB (code /
// narrative 193.7 / 174.0 vs 254.9 / 210.9 tok/s even) and was mixed on 2 x 12 GB (642.1 / 407.1 vs 657.3 / 379.9)
// ( "R2 review fixes"); only mixed pairs split by room
inline bool small_split_mixed(const std::vector<double>& totals) {
    return totals.size() == 2 && std::fabs(totals[0] - totals[1]) > 1073741824.0;
}
inline std::vector<double> small_split(const std::vector<double>& totals, const std::vector<double>& free, double fixed) {
    if (totals.size() != 2 || free.size() != 2) return {};
    if (!small_split_mixed(totals)) return {};
    const double r0 = std::max(0.0, free[0] - fixed), r1 = std::max(0.0, free[1] - fixed);
    if (r0 + r1 <= 0) return {};
    const double w0 = std::clamp(std::round(r0 / (r0 + r1) * 20.0) / 20.0, 0.3, 0.7);
    if (std::fabs(w0 - 0.5) < 1e-9) return {};
    return {w0, 1.0 - w0};
}
// [q4-two-small-r2fix] (review L6) FLASH_TEST_VRAM_GB (test only): card sizes in GiB, comma-separated, one per card in the
// engine's device order (the last one for the cards past the list). An entry must be a finite number > 0 and nothing else
// (spaces around it allowed); any other entry ("x", "8;16", "8 16", "0", "-1") is ignored (that card keeps its own size: 0
// here) and listed in bad (1-based) for the start's log line. Was: a malformed entry silently took the one before it, and a
// first entry of 0 hid the emulation of the cards after it from the log
struct VramList {
    std::vector<double> gb;
    std::vector<int> bad;
};
inline VramList parse_vram_list(const char* s) {
    VramList r;
    if (!s || !*s) return r;
    const std::string str(s);
    size_t i = 0;
    for (int k = 1;; k++) {
        const size_t j = str.find(',', i);
        std::string t = str.substr(i, j == std::string::npos ? std::string::npos : j - i);
        while (!t.empty() && (t.back() == ' ' || t.back() == '\t')) t.pop_back();
        size_t a = 0;
        while (a < t.size() && (t[a] == ' ' || t[a] == '\t')) a++;
        t = t.substr(a);
        char* end = nullptr;
        const double v = t.empty() ? 0.0 : strtod(t.c_str(), &end);
        const bool ok = !t.empty() && end && *end == 0 && std::isfinite(v) && v > 0;
        r.gb.push_back(ok ? v : 0.0);
        if (!ok) r.bad.push_back(k);
        if (j == std::string::npos) break;
        i = j + 1;
    }
    return r;
}
inline double vram_list_at(const VramList& l, int idx) {
    return l.gb.empty() ? 0.0 : l.gb[(size_t)std::clamp(idx, 0, (int)l.gb.size() - 1)];
}
inline bool vram_list_any(const VramList& l) {
    for (double g : l.gb)
        if (g > 0) return true;
    return false;
}
inline bool small_card(int n, double vram_total) {
#ifdef QE_Q35
    return vram_total > 0 && ((n == 1 && vram_total < kSmallVramBytes) || (n == 2 && vram_total < kSmallVram2Bytes));
#else
    (void)n, (void)vram_total;
    return false;
#endif
}
// (review M2) what the small-mode plan keeps free on top of tp_fixed_real: WDDM (allocation granularity, the desktop's
// usage moving between the free-memory read and the load) 0.4 GB; Linux 0 (the calibration's own 0.5 GB margin)
inline double small_os_margin() {
#ifdef _WIN32
    return 0.4e9;
#else
    return 0.0;
#endif
}
// (n: the TP ranks, one per card; [q4-two-small-r1] n = 2 plans each card's share, tp_fixed_real's 2-card calibration)
inline double small_fixed(int S, long long c, int n = 1) { return tp_fixed_real(n, S, c) + small_os_margin(); }
// [small-fix] FLASH_KV=ram: the KV pool's indexer keys stay in VRAM, 64 B per token and KV layer (IDX_HD 128 x 2 B / IDX_R
// 4; KV layers = the QSA layers + MTP: Qwen4 11 -> 704 B; FLASH_IDX_BITS=8: 36 B, 396 B, idx_key_bytes). The device K / V arrays of one conversation's context (block
// cache + expert-cache tail) are the KV term of tp_fixed_real, as in VRAM mode; the pool's keys past that context are extra
inline double kv_ram_idx_tok() { return (kLayers / kQsaEvery + 1) * idx_key_bytes(); }
// the small-mode plan of S slots at context c; kv_pool > 0 (KV in host RAM): that pool's keys beyond c on top
// ([q4-two-small-r2] n cards: each card's share, 1 / n: a TP rank owns `own` = period / n rows of every period, so its
// pool rows and their indexer keys are the pool's 1 / n (Worker::alloc_state: rows_ = ceil(pool / period) x own); the
// rounding to whole periods is at most one period's keys, 0.36 MB per card. Was: the keys whole per card, an upper bound)
// ([q4-two-small-r2fix] review N4: that rounding is charged too: a rank's 512 rows of one more period, kKvRamOwnRows)
constexpr double kKvRamOwnRows = 512.0;
inline double small_need(int S, long long c, long long kv_pool = 0, int n = 1) {
    return small_fixed(S, c, n) + (kv_pool > c ? kv_ram_idx_tok() * ((double)(kv_pool - c) / std::max(1, n) + kKvRamOwnRows) : 0.0);
}
// [q4-two-small-r2] the retry's context after a load-time out of memory in small mode (qe_create small_step): one step of 1/8
// (at least 8,192 tokens, multiples of 8,192, down to min(8192, c0)) as before, or, when the load told how many bytes per card it
// was short (g_small_short: the expert budget found less than its margin free), at least that much less context at the fit's
// per-token bytes per card (tok_b, the KV slope of tp_fixed_real; the real slope is larger, ~7.0 vs 6.1 KB per token per card on
// two cards, so the step lands a little lower than needed rather than one try short)
inline double small_tok_bytes(int n) { return tp_fixed_real(std::max(1, n), 1, 1LL << 20) / (double)(1LL << 20) - tp_fixed_real(std::max(1, n), 1, 0) / (double)(1LL << 20); }
// [q4-two-small-r2fix] (review L3) the same with the fit's own need(c) per card (bytes): the largest context (a multiple of
// 8,192, at least min(8192, c0)) whose need is at least short_b below need(c0). KV in host RAM the VRAM freed per token is not
// the KV slope of VRAM mode (the pool's indexer keys follow the slots' contexts), so the step uses that mode's need
template <class Need>
inline long long small_retry_ctx_need(long long c0, double short_b, Need need) {
    const long long cmin = std::min<long long>(8192, c0);
    long long c1 = c0 > cmin ? std::max<long long>(cmin, (c0 - std::max<long long>(c0 / 8, 8192)) / 8192 * 8192) : c0;
    if (short_b > 0 && c0 > cmin) {
        const double n0 = need(c0);
        long long c = (c0 - 1) / 8192 * 8192;
        while (c > cmin && n0 - need(c) < short_b) c -= 8192;
        c1 = std::min(c1, std::max(c, cmin));
    }
    return c1;
}
inline long long small_retry_ctx(long long c0, double short_b, double tok_b) {
    if (!(tok_b > 0)) short_b = 0;
    return small_retry_ctx_need(c0, short_b, [tok_b](long long c) { return tok_b * (double)c; });
}
// [q4-two-small-r2fix] (review L3) a retry after a measured shortfall aims this much above it (per card), so the next load keeps
// some room for resident groups and the prefill staging ring instead of landing at zero groups and no ring
constexpr double kSmallRetryRoomB = 256.0 * 1048576.0;
// [q4-two-small-r2fix] (review L7) qe_create's retry step (small_step), pure: the next context and slot count after a load-time
// out of memory in small mode, or stop (the clean exit 3). c0 / s0: this attempt's; retry: the retries done before this one;
// short_b: the bytes per card the load was short (0: unknown, an out of memory somewhere in the load); need(c): the fit's bytes
// per card at context c with s0 slots. A measured shortfall lowers the context by it + kSmallRetryRoomB and keeps the slots;
// with no lower context (the floor) the slots go down (one card: 1; two cards: half); an unknown shortfall takes 1/8 and from the
// second retry fewer slots. FLASH_MAX_SEQS (slots_fixed): the slots never change
struct SmallRetry { long long ctx; int slots; bool stop; };
template <class Need>
inline SmallRetry small_retry_step(long long c0, int s0, int retry, double short_b, bool slots_fixed, int ng, Need need) {
    const long long c1 = small_retry_ctx_need(c0, short_b > 0 ? short_b + kSmallRetryRoomB : 0.0, need);
    const int s_low = ng == 2 ? std::max(1, s0 / 2) : 1;
    const int s1 = !slots_fixed && (c1 == c0 || (short_b <= 0 && retry + 1 >= 2)) ? s_low : s0;
    return {c1, s1, retry >= 8 || (c1 == c0 && s1 == s0)};
}
// [q4-two-small-r1fix] (review H1) the two-rank load gate of qe_create (two small cards, one load thread per card): every rank
// arrives once per attempt; the last to arrive runs f(any rank ran out, bytes freed so far) while the others wait, then all go
// on with that answer. A generation counter guards against spurious wake-ups. ([q4-two-small-r2fix] review L7: moved here from
// qe_create, unit-tested with threads)
struct RankGate {
    std::mutex m;
    std::condition_variable cv;
    int n = 0, arrived = 0;
    unsigned gen = 0;
    bool any = false, res = false;
    size_t freed = 0;
    template <class F>
    bool sync(bool oom, size_t fr, F&& f) {
        std::unique_lock<std::mutex> lk(m);
        any = any || oom;
        freed += fr;
        const unsigned g = gen;
        if (++arrived == n) {
            res = any;
            f(res, freed);
            arrived = 0;
            any = false;
            if (!res) freed = 0;
            gen++;
            cv.notify_all();
            return res;
        }
        cv.wait(lk, [&] { return gen != g; });
        return res;
    }
};
// [q4-two-small-r2fix] (review L2 / L7 / N1) the expert budget's decision in small mode with the retry armed
// (Worker::load_deferred_groups): avail_b = the free memory at the budget minus the margin and the per-layer tables (bytes;
// below 0: not even zero resident groups keep the margin free). Short: stop the load with the bytes short (the retry goes
// lower); Floor: go on below the margin (nothing lower to try). At the lowest context (max_ctx <= 8,192) fewer slots are the
// lower step while the slots are more than one, not FLASH_MAX_SEQS and not lazy (lazy blocks cost no VRAM at load)
enum class SmallBudget { Ok, Short, Floor };
inline SmallBudget small_budget_check(double avail_b, long long max_ctx, int slots, bool slots_fixed, bool lazy) {
    if (avail_b >= 0) return SmallBudget::Ok;
    if (max_ctx > 8192) return SmallBudget::Short;
    if (slots > 1 && !slots_fixed && !lazy) return SmallBudget::Short;
    return SmallBudget::Floor;
}
// [q4-two-small-r2fix] (review M3) the bytes the prefill staging ring leaves free (it takes only what is free above them) in small
// mode where the budget could not hold the ring's bytes (fewer resident groups than the ring): the whole margin where the memory
// was short (squeezed: the check above found less than the margin + tables) and in the disk tier (R5b's ring, measured with R2's
// rule); else only what FLASH_EC_MARGIN_MB asks above its default 256 (user_extra_b: room for a desktop), so a normal start
// takes the ring as before R2 (R2's full margin cut one 8 GB card's ring 2 x 1,024 -> 2 x 869 groups: 32K first token 5.0 -> 6.9 s)
inline long long small_ring_keep(bool small, bool ring_on, bool disk, bool squeezed, long long nres0, long long ring, long long margin_b,
                                 long long user_extra_b) {
    if (!small || !ring_on || nres0 >= ring) return 0;
    return disk || squeezed ? margin_b : std::max(0LL, user_extra_b);
}
// [q4-two-small-r2fix] (review M2) the load margin the small-mode fit holds without planning it: the calibrated part without
// experts (tp_fixed_real) leaves more free at the expert budget than the load's default margin (496 MB: FLASH_EC_MARGIN_MB 256 +
// 112 MB for the GPU mappings of a 56 GB archive plan + 128 MB of graph room) needs. Measured on the tightest start, one 8 GB card
// fitted to 57,344 tokens: 757 resident groups + a 2 x 1,024-group staging ring (1,085 MiB) above that margin; and
// FLASH_EC_MARGIN_MB=1024 (1,264 MB in all) there loads without a retry (0 resident groups, the ring cut to keep the margin).
// A margin up to 1,264 MB therefore comes out of the resident groups and the ring, as before; above it the fit plans the
// difference before the load, so the load does not stop at its budget for a retry (FLASH_EC_MARGIN_MB=2048 for a desktop card).
// (Charging every MB above 496 cost 2 x 8 GB 90,112 tokens of context at FLASH_EC_MARGIN_MB=256,1024 and refused one 8 GB card)
constexpr double kSmallFitMarginMb = 1264.0;
inline double small_margin_extra(double margin_mb) { return std::max(0.0, margin_mb - kSmallFitMarginMb) * 1048576.0; }
// KV in host RAM, small mode: the pool the fit plans at context c with S slots: at least the slots' contexts (S x c, so
// the keys of every slot's context are planned), at most the pool asked for
inline long long small_kv_pool(int S, long long c, long long asked) { return std::max<long long>(c, std::min<long long>(asked, (long long)S * c)); }
// [q4-two-small-r2fix] (review L7) the KV=ram pool after the fit: what the VRAM left at the context holds of its keys (left
// bytes per card; each of n cards holds 1 / n of the keys), at most the pool asked for
inline long long small_kv_pool_cap(long long asked, long long p0, double left, int n) {
    return std::min<long long>(asked, p0 + (long long)(std::max(0.0, left) * std::max(1, n) / kv_ram_idx_tok()));
}
// [q4-two-small-r1fix] (review M1) two cards, KV in VRAM: 16 / 8 slots when every slot's block fits at the whole requested
// context with 2 GB left for the expert cache (2 x 12 GB: 16 at 262,144, as the TP2 rules gave it), so a server with more
// than 4 conversations does not queue; else (2 x 8 GB: 8 slots would leave nothing) the one-card rule. The idle slots'
// blocks are lent to the expert cache (measured in "R1 review fixes")
constexpr double kSmall2SlotRoom = 2e9;
inline int small_card_slots(double free, long long ctx, bool kv_ram = false, int n = 1) {
    if (n == 2 && !kv_ram)
        for (int s : {16, 8})
            if (small_need(s, ctx, 0, n) + kSmall2SlotRoom <= free) return s;
    const long long c = std::min<long long>(ctx, 32768);
    for (int s : {4, 2})
        if (small_need(s, c, kv_ram ? (long long)s * c : 0, n) <= free) return s;
    return 1;
}
// (review L6) the one decision of qe_create and flash_run: on (and the slot pick, 0 = FLASH_MAX_SEQS decides) or off
// with the reason for the log. kv_ram: the KV pool in host RAM (slot pick without the KV term, review M1); slots_env:
// FLASH_MAX_SEQS when set (else 0). ([small-fix] review L11: the retry steps live in qe_create's small_load_retry)
// ([q4-two-small-r1] ng: the TP ranks (cards); total / free: the smaller card's; plain_tp: the parallel mode is plain TP
// (two cards: not D3 / pp / pptp))
struct SmallPick {
    bool on = false;
    int slots = 0;
    bool dflash = false;  // [q4-two-small-r1] the DFlash2 drafter stays the default (two cards, small_dfl)
    const char* why = "";
};
inline SmallPick small_vram_pick(bool qwen4, bool env_on, int ng, bool kv_ram, double total, double free, long long ctx,
                                 int slots_env, bool plain_tp = true) {
    SmallPick p;
    if (!qwen4) { p.why = "Flash-Next build (the mode is Qwen4-only)"; return p; }
    if (!env_on) { p.why = "FLASH_SMALL_VRAM=0"; return p; }
    if (ng > 2) { p.why = "more than two cards"; return p; }
    if (ng == 2 && !plain_tp) { p.why = "two cards not in plain TP2"; return p; }
    if (!small_card(ng, total)) { p.why = ng == 2 ? "the smaller card has 14 GiB or more" : "the card has 18 GiB or more"; return p; }
    p.on = true;
    p.dflash = small_dfl(ng, total, free);
    // ([small-fix] KV in host RAM: the same fit as KV in VRAM plus the pool's indexer keys, small_need)
    if (slots_env <= 0) p.slots = small_card_slots(free, ctx, kv_ram, ng);
    return p;
}
// [q4-pool-1card] (PR #146) FLASH_KV_AUTO_1CARD=1 (opt-in): one card with more than 24 GiB sizes its K / V pool from the VRAM left after
// every routed expert is resident, as 2 and more cards do (Worker::alloc_state, [q35-kvauto]), so several long conversations stay in
// VRAM; every request is still limited to the context. A card of 24 GiB has nothing to spare: its experts leave one context's pool.
// alone: the only worker of its card, with own weights (not a context-parallel worker or a stage)
constexpr double kPool1CardMinBytes = 24.0 * 1073741824.0;
inline bool pool_from_vram(int ng, bool one_card, bool alone, double vram_total) {
    return ng >= 2 || (ng == 1 && one_card && alone && vram_total > kPool1CardMinBytes);
}
// MB kept free for what the load allocates after the pool (FLASH_KV_AUTO_RESERVE_MB sets it). One card holds the whole slot state and
// every buffer; measured by the PR's author on an RTX 4090D with 48 GiB, context 1M: 4,096 left 0.43 GiB and 0.8 GB of the experts in
// host memory, 8,192 keeps them all on the card with 3.8 GiB free
inline double pool_reserve_mb(int ng) { return ng >= 2 ? 4096.0 : 8192.0; }
// [dyn-slots-r3fix] (dyn_slots_r3_review M1 / L9) the context fit of qe_create, pure: the largest context <= ctx (steps of 1/8,
// at least 8,192 tokens, down to min(8192, ctx)) whose need(c) fits fmin. qe_create waits for the free VRAM against the FULL
// plan (every slot's block) first, then fits both plans on that one free value (M1: waiting on the one-block need ended a
// llama-swap start early while the old process was still giving memory back)
template <class Need>
inline long long ctx_fit(long long ctx, double fmin, Need need) {
    const long long cmin = std::min<long long>(8192, ctx);
    long long x = ctx;
    while (x > cmin && need(x) > fmin) x = std::max<long long>(cmin, (x - std::max<long long>(x / 8, 8192)) / 8192 * 8192);
    return x;
}
// lazy slot memory at load: ok = slot_lazy_planned (VMM with host chunks, 2..64 slots, not pp / pptp, Linux); mode =
// FLASH_SLOT_LAZY (0 never, 1 only where one charged block buys context and only in small mode, 2 always where ok)
inline bool slot_lazy_pick(bool ok, int slots, long long c_full, long long c_lazy, bool small, int mode) {
    if (!ok || slots < 2 || mode == 0) return false;
    return mode == 2 || (small && c_lazy > c_full);
}
inline double tp_routed_expert_bytes(int n) {
#ifdef QE_Q35
    return (double)kLayers * 1024.0 * ckpt_grp_bytes() / n;
#else
    return (double)kLayers * 2560.0 * 506880.0 / n;
#endif
}
// The wiring around the pick (capi.cpp), as pure functions for the unit test.
// The card-wide comm: up to 3 cards as ever; 4 for tp asked for, and for auto where the driver reports peer access on all
// pairs, so the data check can decide. Forced mode B on 4+ cards and PP x TP build none.
inline bool comm_wanted(int n, Par par, bool pptp, bool driver_all) {
    return !pptp && (n <= 3 || par == Par::TP || (n == 4 && par == Par::AUTO && driver_all));
}
// A pick mode B can replace: auto, exactly 4 cards, tp, KV in VRAM (FLASH_KV=ram has no mode B to go to).
inline bool restart_armed(int n, bool forced, bool kv_ram, Par picked) {
    return !forced && n == 4 && !kv_ram && picked == Par::TP;
}
// The same command in pp: the environment without FLASH_PAR, then FLASH_PAR=pp and the note for the log.
// the environment of a restart in another parallel mode: FLASH_PAR=<par>, FLASH_PAR_FALLBACK=<tag> (the server reattaches
// its log when set; qe_create names the reason: 1 = tp could not start, restarted in pp; d3off = [q4-d3off-kvgrow]; stages = [det-2card])
inline std::vector<std::string> restart_env(const std::vector<std::string>& env, const char* par = "pp", const char* tag = "1") {
    std::vector<std::string> out;
    for (const std::string& v : env)
        if (v.rfind("FLASH_PAR=", 0) != 0 && v.rfind("FLASH_PAR_FALLBACK=", 0) != 0) out.push_back(v);
    out.push_back(std::string("FLASH_PAR=") + par);
    out.push_back(std::string("FLASH_PAR_FALLBACK=") + tag);
    return out;
}
// /proc/self/cmdline: NUL-terminated arguments
inline std::vector<std::string> split_cmdline(const std::string& c) {
    std::vector<std::string> out;
    for (size_t i = 0; i < c.size(); i += out.back().size() + 1) out.push_back(c.c_str() + i);
    return out;
}
inline PickOut pick_par(const PickIn& in) {
    PickOut o;
    const int n = in.n;
    if (n > 4) { o.par = Par::PP; o.why = "TP runs on 2 to 4 cards only"; return o; }
    if (n < 2) { o.par = Par::TP; o.why = "one card"; return o; }
    // TP exchange costs of the probed path: host staging is latency-bound (3 cards: +0.244 ms per prompt token on the
    // real x16 link and about the same at 5.5 GB/s), the copy engine / P2P pay bytes beyond the fit's link speed
    const double xb = n == 2 ? 555e3 : n == 3 ? 370e3 : 320e3;  // exchange bytes per token per card (4: model)
    // host-staged refit after the no-P2P TP rework (master 153cd8f0): 3 cards 10K / 32K / 90K 1.85 / 6.06 / 17.03 s vs
    // P2P 1.35 / 4.54 / 13.06 s = +0.044-0.050 ms per prompt token; decode step 9.9 vs 9.5 ms (+0.4 ms)
    o.x_ms_tok = in.tp_x_ms_tok >= 0 ? in.tp_x_ms_tok : in.tp_path == 2 ? 0.05 * xb / 370e3 : in.tp_path == 1 ? 0.004 : 0.0;
    o.x_ms_step = in.tp_x_ms_step >= 0 ? in.tp_x_ms_step : in.tp_path == 2 ? 0.5 * xb / 370e3 : 0.0;
    // prefill = per-token compute + what a slower host link adds (both modes restage their host-backed experts every
    // TP pass / micro-batch). Effective host-backed bytes per card, fitted on the slow-link matrix (3 cards: TP 5.0 GB
    // per 8192-row pass, mode B 3.9 GB per 4096-row micro-batch; 2 cards 14.4 / 13.6 GB per 8192 rows), less the VRAM a
    // card has above 24 GB. 3 cards measured vs model: no P2P 5.5 GB/s TP 4.09 / 36.03 s (10K / 90K) vs 3.9 / 35,
    // B 3.02 / 14.05 vs 2.7 / 15.6; P2P + CE 3.3 GB/s TP 4.99 / 36.79 vs 5.0 / 36.4, B 7.81 / 31.9 vs 4.1 / 27.
    const double extra = std::max(0.0, in.vram - 24e9);
    // (4 cards: every expert resident in both modes, nothing restaged)
    const double tp_host = std::max(0.0, (n == 2 ? 14.4e9 : n == 3 ? 5.0e9 : 0.0) - extra);
    const double pp_host = std::max(0.0, (n == 2 ? 13.6e9 : n == 3 ? 3.9e9 : 0.0) - extra);
    const double slow = std::max(0.0, 1.0 / in.h2d - 1.0 / 24.8e9);   // s per byte beyond the fit's link
    const double P = (double)in.P;
    // 4 cards (model): TP4 ~0.133 ms per token, B4 ~0.070 + a ~590 ms fill
    const double tp_u = n == 2 ? 0.1648 : n == 3 ? 0.1440 : 0.1335, pp_u = n == 2 ? 0.1434 : n == 3 ? 0.0966 : 0.070;
    const double pp_fill = n == 2 ? 900.0 : n == 3 ? 600.0 : 590.0;
    const double stg = tp_passes((long long)P, 8192) * tp_host * slow * 1e3;  // ms
    if (in.tp_path == 2)
        o.tp_pf_s = (P * tp_u + std::max(stg, P * o.x_ms_tok)) / 1e3;
    else
        o.tp_pf_s = (P * (tp_u + o.x_ms_tok) + stg + P * xb * slow * 1e3) / 1e3;
    const double mbr = n == 2 ? 8192.0 : 4096.0, nmb = std::ceil(P / mbr);
    const double mb_ms = std::max(mbr * pp_u, pp_host / in.h2d * 1e3);       // a micro-batch: compute or its staging
    o.pp_pf_s = (pp_fill + std::max(P * pp_u, nmb * mb_ms)) / 1e3;
    // uneven cards: TP runs at the slowest card's speed (relative to the median, which the fit stands for), mode B with
    // the per-card split at about the mean speed
    double pf_min = 1, pf_mean = 1, dc_min = 1, dc_mean = 1;
    if (!in.cards.empty()) {
        pf_min = dc_min = 1e30;
        pf_mean = dc_mean = 0;
        for (const CardSpeed& c : in.cards) {
            pf_min = std::min(pf_min, c.pf);
            dc_min = std::min(dc_min, c.dc);
            pf_mean += c.pf / in.cards.size();
            dc_mean += c.dc / in.cards.size();
        }
        o.tp_pf_s /= std::max(0.05, pf_min);
        o.pp_pf_s /= std::max(0.05, pf_mean);
    }
    o.uneven = pf_mean > pf_min * (1 + in.uneven_tol) || dc_mean > dc_min * (1 + in.uneven_tol);
    double mt = 0, mp = 0;
    for (int c : in.cs) {
        const double tagg0 = dec_at(tp_dec_tab(n), c);
        // TP step without P2P: + x_ms_step per step; the step of the table point: c x 3.2 tokens / aggregate
        const double tstep = c * 3.2 / tagg0 * 1e3;
        const double tagg = tagg0 * tstep / (tstep + o.x_ms_step) * dc_min;
        const int g = std::max(1, std::min(c, n + 1));
        const double eff_r = in.persist ? 1.0 : (double)in.rounds * g / (in.rounds * g + n - 1);
        const double pagg = dec_at(pp_dec_tab(n), c) * (c > 1 ? eff_r : 1.0) * dc_mean;
        const double tr = o.tp_pf_s + in.D / tagg, pr = o.pp_pf_s + in.D / pagg;
        o.tp_agg.push_back(tagg);
        o.pp_agg.push_back(pagg);
        o.tp_req.push_back(tr);
        o.pp_req.push_back(pr);
        mt += tr / in.cs.size();
        mp += pr / in.cs.size();
    }
    // the mix: mode B only when the mean request time over the concurrencies is lower by the margin (a big c = 1 loss
    // is not outweighed by small wins at c = 4 / 8)
    const bool all = !in.cs.empty() && mp * (1.0 + in.margin) < mt;
    // coordinator's rule (2026-11-01): with peer access TP always (also on slow links: its exchanges keep P2P); without
    // it mode B where the model says it wins
    if (n == 4) {  // (#12, 4 x RTX 5080: tp 310 vs pp 145 tok/s at c = 1; the model's 4-card numbers stay unfitted, so
        // the rule does not use them.) Uneven cards keep mode B, whose split follows the card speeds: no 4-card run
        // says otherwise. Not decided here: a tp load that fails anyway (#9): the engine restarts in pp (capi.cpp)
        o.par = in.p2p && in.verified && !o.uneven && in.tp_fits ? Par::TP : Par::PP;
        o.why = !in.p2p     ? "4 cards, no peer access between all of them: mode B"
                : !in.verified ? "4 cards, peer access not verified (QE_COMM_CHECK=0, or a forced FLASH_COMM on a transport that failed the check): mode B"
                : o.uneven  ? "4 cards, uneven: mode B"
                : !in.tp_fits ? "4 cards, TP does not hold the context in the free VRAM: mode B"
                              : "4 cards, verified peer access between all of them: TP";
    } else if (in.p2p && !o.uneven) {
        o.par = Par::TP;
        o.why = "peer access between the cards: TP";
    } else if (in.p2p) {
        o.par = all ? Par::PP : Par::TP;
        o.why = all ? "uneven cards (TP waits on the slowest every layer): mode B cheaper per request over the mix"
                    : "uneven cards, but TP not beaten by the margin over the mix";
    } else {
        o.par = all ? Par::PP : Par::TP;
        o.why = all ? "no peer access: mode B cheaper per request over the mix"
                    : "no peer access, but TP not beaten by the margin over the mix";
    }
    return o;
}

}  // namespace flash_pp
