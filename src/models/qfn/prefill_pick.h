#pragma once
// Which prompts in flight get rows of a shared prefill batch (capi_prefill.inc qe_prefill_multi_caps). Pure host rules, no CUDA,
// no engine state: tests/prefill_pick_unit.cpp.
#include <algorithm>
#include <vector>

namespace pfpick {

struct In {
    int i = 0, n = 0;    // rows done, rows of the prompt (i >= n: nothing to do)
    int ck = 0;          // its next checkpoint past i, 0: none (its rows of a batch end there)
    int cap = 0;         // at most that many rows (whole chunks, at least one), 0: no bound
    bool alone = false;  // image rows, three-part positions, a RoPE shift or a mask from the first token on: a shared batch has no place for them
    bool skip = false;   // had its rows in this call already
};
struct Out { int idx, m; };

// [img-cutin] the prompt whose turn it is (the caller's order) has no place in a shared batch: none now, the caller runs it in a pass
// of its own. Without this it was passed over for as long as two other prompts could share a batch
inline bool own_pass(const std::vector<In>& in) { return !in.empty() && in[0].i < in[0].n && in[0].alone; }

// the prompts of one shared batch and their rows, in the caller's order. T: nominal rows, B: the most (a prompt that ends within B may
// take its tail too), chunk: PFM, most: prompts of a batch, bound: passes are bound by the copies of host-backed experts
inline std::vector<Out> pick(const std::vector<In>& in, int T, int B, int chunk, int most, bool bound) {
    std::vector<Out> pk;
    int used = 0;
    for (int i = 0; i < (int)in.size() && (int)pk.size() < most; i++) {
        const In& p = in[i];
        if (p.skip || p.alone || p.i >= p.n) continue;
        int want = p.n - p.i;
        if (p.ck > p.i && p.ck < p.i + want) want = p.ck - p.i;  // ends at the checkpoint
        if (p.cap > 0) want = std::min(want, std::max(chunk, p.cap / chunk * chunk));
        const bool ends = p.i + want >= p.n;
        int m;
        if (used + want <= T || (ends && used + want <= B && want <= chunk + std::max(0, T - used))) m = want;
        else m = std::min(want, (T - used) / chunk * chunk);  // a part of a long prompt: whole chunks
        // a long prompt cut by the batch budget joins others only where passes are copy-bound (2 cards: packing saves
        // a whole pass); elsewhere it runs alone on its graph-cached batch (a shared batch with a cut part has a new
        // layout almost every time and runs eagerly: 3 GPUs 8 x 4K bursts -5..-9 %)
        if (m < want && !pk.empty() && !bound) continue;
        if (m <= 0) continue;
        pk.push_back({i, m});
        used += m;
        if (used >= T) break;
    }
    return pk;
}

}  // namespace pfpick
