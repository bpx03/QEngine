// What goes around the attention of Muse Glimmer 1.5: gates for other cards, the private copies of trees. Kernels of engine.cu (kernels/attention.cuh: of attention.cu).
#pragma once
#include "attention.cuh"
#include "step_clocks.cuh"

namespace gl {

// Gates of both K/V heads, x [row][2 x GATE_H], to the cards that need them, in the order in which stage 2 reads them (nh = 16: a row tile is a token). out[h]: where
// the card of head h reads, null: another card sends them; old: host memory, this card's words of the layer before (exchange_link.cuh). 512 threads
__global__ void __launch_bounds__(512) k_send_gates(const bf16* __restrict__ x, char* const o0, char* const o1, char* old, int T, const __grid_constant__ Warm warm) {
    __shared__ uint32_t sm;
    if (blockIdx.x >= T) { warm_up(warm, blockIdx.x - T, gridDim.x - T, &sm); return; }
    clock_start();
    const int h = threadIdx.x >> 8, u = threadIdx.x & 255, w = u >> 5, g = (u & 31) >> 2, t = u & 3;
    char* const to = h ? o1 : o0;
    if (!to) return;
    const uint32_t* p = reinterpret_cast<const uint32_t*>(x + (size_t)blockIdx.x * 4096 + h * 2048 + g * HD + 16 * w + 2 * t);
    const uint4 v = make_uint4(filled(p[0]), filled(p[4]), filled(p[8 * HD / 2]), filled(p[8 * HD / 2 + 4]));
    const size_t at = ((size_t)blockIdx.x * 2 + h) * (HD * 32) + u * 16;
    st4v(to + at, v);
    if (old) st4v(old + at, make_uint4(EMPTY16, EMPTY16, EMPTY16, EMPTY16));
    if (threadIdx.x == 0) clock_event(2, T);
}

// Whole tiles between conversations and private copies, all layers: before a step with trees the tile of the first position, which holds older keys,
// goes into every copy (back = 0); an accepted branch's tiles go back into its conversation (back = 1)
struct TailJob { uint64_t win, pt; int copy, tile, n, back; };
constexpr int TAIL_COPIES = 24;                              // private copies of a step
struct TailJobs { int n; TailJob j[TAIL_COPIES]; };
template <int FW = KV_I8, int FG = KV_K4> __global__ void __launch_bounds__(256) k_tails(const __grid_constant__ AttP a, const __grid_constant__ TailJobs q) {
    const int layers = WINDOW_LAYERS + GLOBAL_LAYERS, per = layers * a.d.nk;
    for (int u = blockIdx.x; u < q.n * TAIL_TILES * per; u += gridDim.x) {
        const TailJob& j = q.j[u / (TAIL_TILES * per)];
        const int i = u / per % TAIL_TILES, x = u % per, kv = x % a.d.nk, l = x / a.d.nk, tile = j.tile + i;
        if (i >= j.n) continue;
        const bool glob = l >= WINDOW_LAYERS;
        const int layer = glob ? l - WINDOW_LAYERS : l;
        constexpr KvForm W = KV_FORM[FW], G = KV_FORM[FG];
        const int r = layer * a.nkv + a.kv0 + kv;
        const uint32_t* const win = reinterpret_cast<const uint32_t*>(j.win);
        char* own = glob ? a.pool + reinterpret_cast<const uint32_t*>(j.pt)[(a.kv0 + kv) * PT_N + tile / PAGE_TILES] * PAGE_B + ((size_t)layer * PAGE_TILES + (tile & (PAGE_TILES - 1))) * G.tile_b
                         : FW == KV_I8 ? a.pool + win[r] * PAGE_B + (size_t)(tile & (RING_TILES - 1)) * T8_B : a.pool + win[ring_page(W, r, tile)] * PAGE_B + ring_byte(W, r, tile);
        char* copy = glob ? tail_at<true, FG>(a, layer, j.copy, kv, i) : tail_at<false, FW>(a, layer, j.copy, kv, i);
        const uint4* from = reinterpret_cast<const uint4*>(j.back ? copy : own);
        uint4* to = reinterpret_cast<uint4*>(j.back ? own : copy);
        for (int k = threadIdx.x; k < (glob ? G.tile_b : W.tile_b) / 16; k += blockDim.x) to[k] = from[k];
    }
}

}  // namespace gl
