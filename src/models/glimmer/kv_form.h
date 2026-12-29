// The formats of the K/V cache. A layer's keys and values lie in tiles of 64 keys, and nothing but this table and the pack / unpack functions of
// kernels/kv_rows.cuh knows what a tile looks like: another format is an entry here and a pair of functions there. Which one the global and which one the window
// layers have is chosen at the start (GLIMMER_KV, kv_switches). Host code, no CUDA; test: tests/glimmer_kv_unit.cpp.
//
//   GLIMMER_KV=8 (default)   window layers INT8, one scale a row; global layers 4 bits, as Meta trained them
//   GLIMMER_KV=16            Meta's scheme to the letter: window layers BF16, global layers 4 bits with the published fp16 scale and offset, attention
//                            without rounding to 8 bits (kernels/attention_wide.cuh). Slower
//   GLIMMER_KV=4             window layers on 4 bits as well: more conversations and positions in the same memory
// So the number is the bits of the window layers, the larger one of the two. The drafter's rings are INT8 in any case: they never change a text.
#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include "config.h"
#include "format.h"

namespace gl {

constexpr int T8_B = 17024, T4_B = 10240, T16_B = 32768, RING_TILES = 64, PAGE_TILES = 8, GLOBAL_LAYERS = 13, WINDOW_LAYERS = 39;
constexpr size_t PAGE_B = (size_t)RING_TILES * T8_B;         // of every page of the pool, in every format

enum KvFormat { KV_I8, KV_BF16, KV_K4, KV_K4P, KV_FORMATS };
struct KvForm {
    const char* name;                                        // in the start line
    int bits, tile_b;                                        // of a value; bytes of a tile: K and V of 64 keys with their scales
    int layers, tiles;                                       // a page holds so many layers (or rings) and of each so many tiles
    bool wide;                                               // attention with its values in fp16; else in INT8, one scale a row
};
constexpr KvForm KV_FORM[KV_FORMATS] = {
    {"INT8", 8, T8_B, 1, RING_TILES, false},
    {"BF16", 16, T16_B, 1, RING_TILES / 2, true},
    {"4 bits", 4, T4_B, GLOBAL_LAYERS, PAGE_TILES, false},
    {"4 bits", 4, T4_B, GLOBAL_LAYERS, PAGE_TILES, true},    // the same codes, scales as published
};
constexpr bool kv_forms_fit() {
    for (const KvForm& f : KV_FORM) if ((size_t)f.layers * f.tiles * f.tile_b > PAGE_B || RING_TILES % f.tiles || f.tile_b % 16) return false;
    return true;
}
static_assert(kv_forms_fit(), "a page holds its tiles, a ring is whole pages");

// Rings of 64 tiles over pages. Ring r of a conversation: window layer x K/V heads + head. Page number `ring_page` of the conversation's list, there from byte `ring_byte` on
GL_HD constexpr int ring_page(const KvForm& f, int r, int tile) { return r / f.layers * (RING_TILES / f.tiles) + (tile & (RING_TILES - 1)) / f.tiles; }
GL_HD constexpr size_t ring_byte(const KvForm& f, int r, int tile) { return ((size_t)(r % f.layers) * f.tiles + (tile & (f.tiles - 1))) * f.tile_b; }
constexpr int ring_pages(const KvForm& f, int rings) { return (rings + f.layers - 1) / f.layers * (RING_TILES / f.tiles); }
// the tiles t0 .. t0 + n - 1 of a ring (n <= 64) in stretches that lie side by side: go(first tile, tiles)
template <class Go> inline void ring_stretches(const KvForm& f, int t0, int n, Go go) {
    for (int t = t0; t < t0 + n;) {
        const int m = std::min(t0 + n - t, f.tiles - (t & (f.tiles - 1)));
        go(t, m), t += m;
    }
}
// Windows in host memory (Engine::save_window): the tiles that the last 2,048 positions touch, ring behind ring, whole tiles in units of HOST_UNIT_B bytes
constexpr int WIN_TILES = 2048 / 64 + 1;
constexpr size_t HOST_UNIT_B = (size_t)WIN_TILES * T8_B;     // an INT8 ring's
constexpr int host_units(const KvForm& f, int rings) { const int per = (int)(HOST_UNIT_B / f.tile_b); return (rings * WIN_TILES + per - 1) / per; }
// ring r's tiles t0 .. t0 + n - 1 (n <= WIN_TILES) in pieces that cross neither a page nor a unit: go(ring page, byte in it, unit, byte in it, tiles, is it the last piece)
template <class Go> inline void host_pieces(const KvForm& f, int r, int t0, int n, Go go) {
    const int per = (int)(HOST_UNIT_B / f.tile_b);
    ring_stretches(f, t0, n, [&](int t, int m) {
        for (int k; m > 0; t += k, m -= k) {
            const int i = r * WIN_TILES + t - t0;
            k = std::min(m, per - i % per);
            go(ring_page(f, r, t), ring_byte(f, r, t), i / per, (size_t)(i % per) * f.tile_b, k, t + k == t0 + n);
        }
    });
}

struct KvSet {
    int bits = 8;
    KvFormat window = KV_I8, global = KV_K4;
    const KvForm& of(bool g) const { return KV_FORM[g ? global : window]; }
    const KvForm& win() const { return KV_FORM[window]; }
    const KvForm& glob() const { return KV_FORM[global]; }
    int rings() const { return ring_pages(win(), WINDOW_LAYERS * KV_HEADS); }   // pages of a conversation's window rings, both K/V heads
    size_t page_bytes() const { return (size_t)GLOBAL_LAYERS * PAGE_TILES * glob().tile_b; }   // what a global page holds
    std::string text() const {                               // for the start line
        return std::string("K/V cache: window layers ") + win().name + ", global layers " + glob().name + " (GLIMMER_KV=" + std::to_string(bits) + (bits == 8 ? ", the default)" : bits == 16 ? ", Meta's scheme: attention without 8-bit rounding)" : ")");
    }
};
inline KvSet kv_set;                                         // the same for all cards of a run

// GLIMMER_KV: 16, 8, 4. false: it says something else
inline bool kv_choose(const char* e, KvSet& s) {
    if (!e || !*e || !strcmp(e, "8")) s = {};
    else if (!strcmp(e, "16")) s = {16, KV_BF16, KV_K4P};
    else if (!strcmp(e, "4")) s = {4, KV_K4, KV_K4};
    else return false;
    return true;
}
// Read at the start, before the cards are chosen: what a conversation takes depends on it. Empty, or what is wrong with it
inline std::string kv_switches() {
    const char* e = getenv("GLIMMER_KV");                    // format of the K/V cache: 8, 16 (Meta's scheme, slower) or 4 (more room)
    return kv_choose(e, kv_set) ? "" : std::string("GLIMMER_KV=") + e + ": 16, 8 or 4";
}

}  // namespace gl
