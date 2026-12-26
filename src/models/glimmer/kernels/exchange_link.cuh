// Rows whose columns are computed on several cards, gathered inside the kernel that needs them. Every card stores its own columns into the
// others' receive rows and polls its own ones; nothing is added across cards, so the bits do not depend on the number of cards or on the shares.
//
// A word that has not arrived is EMPTY, a value the sender never writes: no flags, no fences, no counters. With peer access (P2P) the reader sets
// a word back to EMPTY behind itself. Without it the words lie in pinned host memory, written once for all cards; there the writer clears them, at
// its next use of the other instance (`old`).
// Why no word of an earlier use can be taken for a new one: between two uses of the same rows lies an exchange in which every card hears from every
// other card (the largest values of `k_quant8`, once per layer), sent by a kernel that started after the earlier use was read and cleared.
#pragma once
#include "../config.h"
#include "format.cuh"

namespace gl {

constexpr int X_ROWS = 256;                                   // rows of a gathered step
constexpr uint32_t EMPTY8 = 0x80808080u, EMPTY16 = 0xffffffffu;   // INT8 rows hold -127 .. 127; bf16 rows no pair of this NaN (`filled`)
constexpr uint32_t EMPTYS = 0x80808080u;                      // no sum of a product's part: terms are below 2^22, groups fewer than 2^7
struct Link {
    int ng, rank;                                             // ng 1: no other card
    bool host;
    char* out[NG_MAX];                                        // where card g reads (host memory: out[rank] only)
    char* in;                                                 // where this card reads
    char* old;                                                // host memory: this card's words of the use before the last one, to be cleared
    int at[NG_MAX + 1];                                       // card g has the units at[g] .. at[g + 1] - 1 of 16 columns
    int from; char* pass;                                     // P2P: words of card `from` go on to there, by whoever takes them here (Impl::via); null: none. out[g] is null at `from` then
};
// Gates of the attention as the tiles of the product send them: bytes from the start of the words to 16 columns (tile: K/V head, query head, 16 dims) of a row of the step
GL_HD constexpr size_t gate_at(int tile, int row) { return ((size_t)tile * X_ROWS + row) * 32; }
DI bool mine(const Link& l, int unit) { return unit >= l.at[l.rank] && unit < l.at[l.rank + 1]; }
DI bool passed(const Link& l, int unit) { return l.pass && unit >= l.at[l.from] && unit < l.at[l.from + 1]; }
#ifndef GL_ON_HOST
DI void st4v(char* p, const uint4& v) { asm volatile("st.volatile.global.v4.u32 [%0], {%1, %2, %3, %4};" ::"l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory"); }
DI void st4e(uint4* p, uint32_t v) { st4v(reinterpret_cast<char*>(p), make_uint4(v, v, v, v)); }
DI uint4 ld4v(const char* p) {
    uint4 v;
    asm volatile("ld.volatile.global.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
    return v;
}
DI void st2v(char* p, uint2 v) { asm volatile("st.volatile.global.v2.u32 [%0], {%1, %2};" ::"l"(p), "r"(v.x), "r"(v.y) : "memory"); }
DI uint2 ld2v(const char* p) { uint2 v; asm volatile("ld.volatile.global.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p) : "memory"); return v; }
DI void st1v(char* p, uint32_t v) { asm volatile("st.volatile.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory"); }
DI uint32_t ld1v(const char* p) { uint32_t v; asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v; }
#endif
struct Patience {                                             // about 10 s without the word: a fault, not a wait
    long long c0 = 0;
    unsigned n = 0;
    DI void operator()() { if ((++n & 1023u) == 0) { if (!c0) c0 = clock64(); else if (clock64() - c0 > (1ll << 34)) __trap(); } }
};
DI bool arrived(const uint4& v, uint32_t empty) { return v.x != empty && v.y != empty && v.z != empty && v.w != empty; }
DI uint32_t filled(uint32_t w) { return w == EMPTY16 ? 0x7fff7fffu : w; }   // NaN stays NaN

DI void send4(const Link& l, size_t at, const uint4& v) {    // to all other cards
    if (l.host) { st4v(l.out[l.rank] + at, v); return; }
#pragma unroll
    for (int g = 0; g < NG_MAX; g++) if (g < l.ng && g != l.rank && l.out[g]) st4v(l.out[g] + at, v);
}
DI void clear4(const Link& l, size_t at, uint32_t empty) { if (l.host) st4v(l.old + at, make_uint4(empty, empty, empty, empty)); }   // by the sender, of a word it sent two uses ago
// two words of a thread at once: two polls one after the other would be two trips
DI void take4x2(const Link& l, size_t a, size_t b, uint4& x, uint4& y, uint32_t empty) {
    x = ld4v(l.in + a), y = ld4v(l.in + b);
    for (Patience wait;; wait()) {
        const bool p = arrived(x, empty), q = arrived(y, empty);
        if (p && q) break;
        if (!p) x = ld4v(l.in + a);
        if (!q) y = ld4v(l.in + b);
    }
    if (!l.host) { const uint4 e = make_uint4(empty, empty, empty, empty); st4v(l.in + a, e), st4v(l.in + b, e); }
}

// A thread's 16 columns (unit u of U) of bf16 row `row`: from y [row][ldy] if they are this card's, which also sends them, else from their card
DI void bf_unit(const Link& l, const bf16* y, int ldy, int row, int U, int u, uint4& a, uint4& b) {
    const size_t p = ((size_t)row * 2 * U + u) * 16, q = p + (size_t)U * 16;   // [row][first, second 8 columns][unit]: a warp's stores are whole lines
    if (mine(l, u)) {
        const uint4* s = reinterpret_cast<const uint4*>(y + (size_t)row * ldy) + 2 * u;
        a = s[0], b = s[1];
        a = make_uint4(filled(a.x), filled(a.y), filled(a.z), filled(a.w)), b = make_uint4(filled(b.x), filled(b.y), filled(b.z), filled(b.w));
        send4(l, p, a), send4(l, q, b);
        clear4(l, p, EMPTY16), clear4(l, q, EMPTY16);
    } else {
        take4x2(l, p, q, a, b, EMPTY16);
        if (passed(l, u)) st4v(l.pass + p, a), st4v(l.pass + q, b);
    }
}
}  // namespace gl
