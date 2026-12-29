// Routed experts in host RAM and the prompt chunks (which ones they are: moe_heat.h, load.cuh). No CUDA here: tests/mistral5_cold_unit.cpp compiles it too.
// A chunk of 8,192 tokens uses about 140 of the 171 experts a layer that two cards of 24 GB have in host RAM: 235 MB a layer and card over PCIe. Two things keep the products from waiting for them:
// 1. unit_place(): the units of these experts are spread over a launch. A card starts the blocks of a launch in the order of their numbers, and the experts lie in the order of their use, so
//    these units were the last ones: the link stood still during the products of the others, then every SM waited for it.
// 2. Prefill::bring(): the copy engine brings the likeliest of the next layer's into a place in VRAM, before the routing of that layer is known; the kernels read them there, the others where they lie.
// Neither changes a bit: a token's sums run over its ten experts in the order of its top 10, wherever and whenever the products were made.
#pragma once
#include "kv_split.h"
#include <algorithm>

namespace m5 {
// Place in the launch of unit u of n in the order of the experts; from unit `near` on their weights lie in host RAM. Unit c of those stands at ceil((c + 1) n / far) - 1, the others keep their order in between
M5_KVHD int unit_place(int u, int near, int n) {
    const int far = n - near;
    if (far <= 0 || near <= 0) return u;
    return u < near ? u + u * far / near : ((u - near + 1) * n + far - 1) / far - 1;
}
constexpr int AHEAD_MOST = 80, AHEAD_LEAST = 32;           // experts that the place holds; with fewer than this in host RAM the products of the others hide the link by themselves (four cards of 16 GB: 9 to 16)
// Experts a layer that there is a place for: cold: in host RAM; want: M5_COLD_AHEAD, -1 unset. Two cards only: the kernels of the other builds do not know the place (expert_off)
// Without P2P only if it is asked for: the exchanges between the cards then come out of host memory too, and where the driver serves these copies in the order of issue the partials wait for all 134 MB. A
// model gives -18 % or +3 % for a chunk, by that order, which nobody has measured (review of c27cc4cb7, M1)
constexpr bool cold_by_room(int ng) { return ng == 2; }   // Config::cold -1: two cards cannot hold all experts, so as many lie in host RAM as everything else needs room; three and four can, and one card has a rule of its own (memory_one.h)
inline int ahead_most(int ng, int cold, int want, bool p2p) { return !cold_by_room(ng) || !want || (want < 0 && !p2p) || cold < AHEAD_LEAST ? 0 : std::min(cold, want > 0 ? want : AHEAD_MOST); }
// How many of them a chunk of T tokens brings ahead: what the link carries while the card computes everything but the experts. One for 45 tokens at 25.5 GB/s on a 3090, from a model of the chunk
// (bench/results/mistral5/cold_runs.md); fewer: the kernels wait for the rest, more: they wait for copies that they may not need. gbs: rate of the copies, speed: of the card, a 3090 is 1
inline int ahead_count(int T, int most, double gbs, double speed) {
    const int n = (int)(T / 45. * gbs / 25.5 / speed) / 4 * 4;
    return n < 8 ? 0 : std::min(n, most);
}
}  // namespace m5
