// How the product of a job is cut over the blocks of a card (kernels/step_stream.cuh), one long-lived block to an SM. No CUDA needed: tests/glimmer_stream_unit.cpp.
//   unit    some tiles of 16 rows of the matrix; its columns are G groups of 256
//   wave    a stretch of tiles; the waves of a job (one or two) are read one behind the other
//   stretch the stream (unit, group) of a wave in equal parts, one to a block. So a unit may be in pieces on several blocks; or a block has whole rows of the matrix, then nothing is cut
#pragma once
#include <cstddef>
#include "format.h"

namespace gl {

constexpr int SR_TH = 512, SR_ROW = 416, SR_WAVES = 2;       // threads of a block; those that work on a row
struct Wave { int tile0, tiles, out; };                      // tiles of 16 rows of the matrix; the first one's place in the output

constexpr int stream_groups(int rows) { const int n = (rows + 7) / 8; return n <= 4 ? n : n <= 6 ? 6 : 8; }   // of 8 rows: the kernels there are
// The matrix as a stream of (unit of n tiles, group of 256 columns), for one long-lived block on every SM; every multiplying warp has a tile of the unit
constexpr int UN_W = 13, UN_L = 3, UN_A = 9, UN_RING = 2048 + 64, UN_SMEM = 101376 - 512;   // warps that multiply, that bring activations; groups of activations at most; bytes of a tile's group: weights, scales
constexpr int UN_COLS = 96, UN_FIX = 16 + 128 + UN_A * 16 + 256 + UN_COLS + 128;   // flags, a place that nobody reads, barriers, a scale a row, the order of the groups of columns, 32 floats for the row's work
constexpr int UN_REST = 4, UN_SEND = 3, UN_IDLE = UN_W - UN_REST - UN_SEND;   // of the warps without a tile: one for each part of the columns that come last (late_when); those that send this card's; warps left for tiles
struct UnitShape {
    int unit = 0, n = 0, c = 0, D = 0, A = 0, act = 0, sums = 0, need = 0;   // tiles of a unit (0: a block has rows of its own), tiles of a block, teams, groups of weights ahead, groups in the ring of activations, bytes of one, bytes where teams add up
    GL_HD UnitShape() {}
    GL_HD UnitShape(int unit_, int n_, int c_, int D_, int A_, int nt) : unit(unit_), n(n_), c(c_), D(D_), A(A_) {
        act = nt * (2048 + 32), sums = c > 1 ? n * nt * 512 : 0;
        need = UN_FIX + sums + A * act + n * c * D * UN_RING;
    }
    // A barrier in shared memory knows only even and odd rounds: so a slot of the ring has always one loader (A a multiple of 3), and one team, or teams that share the loader (c = 3) and so get
    // their groups in the order in which they are filled
    GL_HD bool fits() const { return D >= 1 && n * c <= UN_W && A % 3 == 0 && A <= UN_A && A > c && (c == 1 || c == 3 || (c == 2 && A == 6)) && need <= UN_SMEM; }
};
// The stretch of block b in wave v: positions [s, e) of (unit, group); with own rows: its first tile and its columns once
struct Stretch {
    int s, e, tile, turn;
    GL_HD static int cut(int total, int b, int B, int v) { return b >= B ? total : (int)((2u * total * b + (v ? B : 0)) / (2u * B)); }
    GL_HD Stretch(const Wave& w, int v, int unit, int G, int b, int B) {
        const int units = unit ? (w.tiles + unit - 1) / unit : 0;
        if (unit) s = cut(units * G, b, B, v), e = cut(units * G, b + 1, B, v), tile = 0, turn = 0;
        else tile = cut(w.tiles, b, B, v), s = 0, e = cut(w.tiles, b + 1, B, v) > tile ? G : 0, turn = b * G / B;   // every SM begins at another group: the activations of a group have one home in L2
    }
};
// When a group of 256 columns is there: 0: with the largest value of its row (this card's own columns, those of the others' first wave), 1 + c: with part c of UN_REST of what still travels then.
// They are multiplied in this order; sums are integers, so the order does not change them. (Blocks with whole rows of the matrix.)
// The order as a list for all blocks: the groups by the time when they are there, from[c] the first one of part c; block b turns every part by its number
struct Late {
    uint8_t list[UN_COLS] = {};
    int from[UN_REST + 2] = {};
    unsigned* rest = nullptr;                                // [UN_REST] rows whose part c is there; null: no columns come late
};
inline void late_list(const uint8_t* when, int G, Late& l) {
    int n = 0;
    for (int c = 0; c <= UN_REST; c++) { l.from[c] = n; for (int g = 0; g < G; g++) if (when[g] == c) l.list[n++] = (uint8_t)g; }
    l.from[UN_REST + 1] = n;
}
GL_HD int late_group(const Late& l, int place, int c /* its part */, int b, int B) { const int n = l.from[c + 1] - l.from[c]; return l.list[l.from[c] + (place - l.from[c] + b * n / B) % n]; }
// Card g sends the groups [first, end) of its columns in this order: part c of them
GL_HD constexpr int part_at(int first, int end, int c) { return first + (end - first) * c / UN_REST; }
// Card `rank` of ng, card g has the groups [at[g], at[g + 1]) of columns, those before split[g] are there with the first gate: when every group is there (Late); how many come late.
// The same cuts as travel_rest and travel_send (kernels/step_travel.cuh)
inline int late_when(uint8_t* when, int G, int ng, int rank, const int* at, const int* split) {
    int late = 0;
    for (int g = 0; g < G; g++) {
        int of = 0;
        while (of + 1 < ng && g >= at[of + 1]) of++;
        when[g] = 0;
        if (of == rank || g < split[of]) continue;
        for (int c = 0; c < UN_REST; c++) if (g >= part_at(split[of], at[of + 1], c)) when[g] = (uint8_t)(1 + c);
        late++;
    }
    return late;
}
constexpr size_t unit_sums_bytes(int B, int nt) { return (size_t)SR_WAVES * B * UN_W * nt * 512; }
// Measured on thirds of the matrices (U3): where an SM has more than 4 tiles of a wave, rows of its own; small products: own rows up to 24 rows of the step, or units of 4 tiles for
// long rows and many of them, so that the activations pass an SM less often
inline UnitShape unit_shape(const Wave* w, int waves, int K, int T, int B, int ahead = 6 /* groups at most */, int kind = 0 /* tries: fewer teams (1: 2, 2: 1); 3: small products in rows of their own; 4 to 8: units of 4 tiles x 3 teams, 4 x 1, 8 x 1, 13 x 1, 12 x 1; 9: rows of its own, one team */) {
    const int nt = T <= 24 ? 3 : 4;                          // of the kernels there are (17 to 32 rows)
    int n = 1;
    for (int v = 0; v < waves; v++) n = n > (w[v].tiles + B - 1) / B ? n : (w[v].tiles + B - 1) / B;
    auto deep = [&](int unit, int tiles, int c, int most) { const int A = c == 1 ? 3 : 6; for (int D = most < ahead ? most : ahead; D; D--) { const UnitShape o(unit, tiles, c, D, A, nt); if (o.fits()) return o; } return UnitShape(); };
    UnitShape o;
    if (kind == 9 && n <= UN_W) { o = deep(0, n, 1, 6); if (o.D) return o; }
    if (kind >= 4 && kind < 9) {
        o = kind == 4 ? deep(4, 4, 3, 6) : deep(kind == 5 ? 4 : kind == 6 ? 8 : kind == 7 ? 13 : 12, kind == 5 ? 4 : kind == 6 ? 8 : kind == 7 ? 13 : 12, 1, 6);
        if (o.D) return o;
    }
    if (n > 4) { o = n > UN_W ? deep(12, 12, 1, 4) : deep(0, n, n <= 6 ? 2 : 1, 4); if (!o.D) o = deep(n > UN_W ? 12 : 0, n > UN_W ? 12 : n, 1, 4); }
    else {
        const int free = UN_IDLE / n, teams = kind == 1 ? 2 : kind == 2 ? 1 : kind == 3 ? (free < 3 ? (free ? free : 1) : 3) : T <= 24 || n == 1 ? 3 : 2;   // (3: beside the warps that bring late columns)
        o = K > 8192 && kind != 3 && n > 1 ? deep(4, 4, teams, 6) : deep(0, n, teams, 6);
    }
    if (!o.D) o = deep(4, 4, 1, 6);
    return o;
}

}  // namespace gl
