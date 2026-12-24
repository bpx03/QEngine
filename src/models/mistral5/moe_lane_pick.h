// Prompts on one card: which routed experts of a block the CPU lane (moe_lane.h) takes, and where its results go. No CUDA here: tests/mistral5_lane_pick_unit.cpp compiles it.
// A block's routing is known on the host behind k_pf_plan: per entry (a token's k-th expert) the expert's id. The lane takes an expert of the block when
//   - both of its halves lie at their homes only (the table says so: XMap::slot < 0), and
//   - the block uses it for at most `rows` rows (M5_LANE_ROWS): beyond that the copy engine or the kernels' own read is cheaper (bench/results/mistral5/one_stage_runs.md).
// The choice reads counters and the table alone, never a time: a text cannot depend on how fast anything ran.
// The card must then leave these experts' units out (their table words say "not here" for the block), and every entry of a taken expert gets its 768 values from the lane, for both shares.
// An entry that the lane cannot compute (moe_lane.h: CARD_TANH, CARD_WIDE) gives its whole expert back to the card: back() takes it out before the experts' launches are issued.
#pragma once
#include <cstdint>
#include <vector>
#include "moe_place.h"

namespace m5 {
constexpr int LANE_ROWS = 32;                             // rows of an expert in a block up to which the lane takes it (M5_LANE_ROWS): 604 tokens 534 / 367 / 313 / 396 ms with 8 / 16 / 32 / 64 on 20 workers
struct LanePick {
    struct Take { int expert, first, n; };               // an expert of the lane: its entries are rows[first .. first + n)
    std::vector<Take> take;                               // in the order of the experts' ids
    std::vector<int> rows;                                // entry numbers (token x K + k), by expert, in the order of the entries
    std::vector<unsigned char> skip;                      // [expert] 1: the card leaves it out in this block
    long long entries = 0, taken = 0;                     // of the block; of them the lane's
    // ids: [entries] the expert of each entry (-1: none); layer: the block's MoE layer in the table
    void pick(const XMap& m, int layer, int nexp, const int* ids, int n, int most) {
        std::vector<int> cnt(nexp, 0), at(nexp, 0);
        take.clear(), rows.clear(), skip.assign(nexp, 0), entries = n, taken = 0;
        for (int i = 0; i < n; i++) if (ids[i] >= 0 && ids[i] < nexp) cnt[ids[i]]++;
        for (int e = 0; e < nexp; e++) {
            const int x = xhalf(layer, e, 0, nexp);
            if (!cnt[e] || cnt[e] > most || m.slot[x] >= 0 || m.slot[x + 1] >= 0 || m.home[x] < 0 || m.home[x + 1] < 0) continue;
            at[e] = (int)rows.size(), skip[e] = 1, take.push_back({e, at[e], cnt[e]}), rows.resize(rows.size() + cnt[e]), taken += cnt[e];
        }
        std::vector<int> fill(at);
        for (int i = 0; i < n; i++) if (ids[i] >= 0 && ids[i] < nexp && skip[ids[i]]) rows[fill[ids[i]]++] = i;
    }
    // flags: [rows.size()] the lane's flag of each of its entries (0: computed). Experts with a flagged entry go back to the card; returns how many
    int back(const unsigned char* flags) {
        int n = 0;
        std::vector<Take> keep;
        for (const Take& t : take) {
            bool bad = false;
            for (int i = 0; i < t.n; i++) bad |= flags[t.first + i] != 0;
            if (bad) skip[t.expert] = 0, taken -= t.n, n++; else keep.push_back(t);
        }
        take.swap(keep);
        return n;
    }
};
}  // namespace m5
