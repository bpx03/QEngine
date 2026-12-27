// Pure-host helpers for online dynamic hot-expert promotion (promote.cuh). No CUDA here: tests/mistral5_promote_unit.cpp compiles it directly.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

// Byte offset of router row (owner_g, local_row) inside card_r's rd.p buffer.
// Matches Prefill::load_owner() (prefill.cuh): card_r holds its own rd slice at offset 0, followed (when pf->owns is true)
// by every peer card g = (card_r + j) % ng in order j = 1..ng-1, each of size rd_bytes[g].
inline uint64_t promote_rd_offset(int card_r, int owner_g, int ng, const uint64_t* rd_bytes, int local_row, int hidden, size_t elem_bytes) {
    uint64_t off = 0;
    for (int j = 0; j < ng; j++) {
        const int g = (card_r + j) % ng;
        if (g == owner_g) return off + (uint64_t)local_row * (uint64_t)hidden * (uint64_t)elem_bytes;
        off += rd_bytes[g];
    }
    return off;
}

// Select disjoint (hot_slot, cold_slot) swap pairs for one MoE layer where hits[cold] > hits[hot] + margin.
// Hot slots are in [0, hot_vram), cold slots in [hot_vram, nexp). Returns pairs sorted by highest gain first, up to max_swaps.
inline void promote_pick(const unsigned* hits, int nexp, int hot_vram, int max_swaps, int margin, std::vector<std::pair<int, int>>& out) {
    out.clear();
    if (hot_vram <= 0 || hot_vram >= nexp || max_swaps <= 0) return;
    std::vector<int> cold_e, hot_e;
    cold_e.reserve(nexp - hot_vram);
    hot_e.reserve(hot_vram);
    for (int e = 0; e < hot_vram; e++) hot_e.push_back(e);
    for (int e = hot_vram; e < nexp; e++) if (hits[e] > 0) cold_e.push_back(e);
    if (cold_e.empty()) return;
    std::sort(cold_e.begin(), cold_e.end(), [&](int a, int b) { return hits[a] != hits[b] ? hits[a] > hits[b] : a < b; });
    std::sort(hot_e.begin(), hot_e.end(), [&](int a, int b) { return hits[a] != hits[b] ? hits[a] < hits[b] : a < b; });
    const int lim = std::min({(int)cold_e.size(), (int)hot_e.size(), max_swaps});
    for (int k = 0; k < lim; k++) {
        const int ec = cold_e[k], eh = hot_e[k];
        if ((uint64_t)hits[ec] <= (uint64_t)hits[eh] + (uint64_t)std::max(0, margin)) break;
        out.emplace_back(eh, ec);
    }
}
