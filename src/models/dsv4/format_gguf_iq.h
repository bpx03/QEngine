#pragma once
// R16 [dsv4-gguf-iq]: GGUF i-quant expert formats (Maya-S's exact expert bytes) in the engine's per-matrix layout.
//
// Formats (ggml block definitions, QK_K = 256 weights per super-block, fp16 d first in every block):
//   IQ2_XXS  66 B: d | 8 x (4 grid indices u8 into a 256 x 8 grid, u32: 4 x 7 sign bits + 4-bit scale s)
//                  w = d * (0.5 + s) / 4 * grid * sign
//   IQ3_XXS  98 B: d | 64 grid indices u8 into a 256 x 4 grid | 8 x u32 (4 x 7 sign bits + 4-bit scale s)
//                  w = d * (0.5 + s) / 2 * grid * sign
//   IQ2_S    82 B: d | 32 low index bytes | 32 sign bytes | 8 qh (2 high index bits per entry) | 8 scales (2 nibbles)
//                  10-bit index into a 1024 x 8 grid; w = d * (0.5 + nibble) / 4 * grid * sign (nibble per 16 weights)
//   IQ3_S   110 B: d | 64 low index bytes | 8 qh (1 high bit per entry) | 32 sign bytes | 4 scales (2 nibbles)
//                  9-bit index into a 512 x 4 grid; w = d * (1 + 2 nibble) * grid * sign (nibble per 32 weights)
// [d14-200-ud-types]:
//   IQ1_S    50 B: d | 32 low index bytes | 8 x u16 qh (3 high index bits per entry x 4, 3-bit scale s at 12, delta
//                  sign at 15); 11-bit index into a 2048 x 8 grid of -1 / 0 / 1; w = d * (2 s + 1) * (grid + delta),
//                  delta = +1/8 (bit 15 clear) or -1/8
//   IQ2_XS   74 B: d | 32 x u16 (9-bit index into a 512 x 8 grid + 7 sign bits) | 8 scales (2 nibbles, one per 16)
//                  w = d * (0.5 + nibble) / 4 * grid * sign
//   Q2_K     84 B: 16 scale bytes (low nibble sc, high nibble m, per 16 weights) | 64 qs bytes (2 bits per weight) |
//                  fp16 d | fp16 dmin (scales LAST); weight 128 h + 32 j + i (h 0..1, j 0..3, i 0..31) = (qs[32 h + i]
//                  >> 2 j) & 3 = q, in group 16 = (128 h + 32 j + i) / 16; w = d * sc * q - dmin * m
// 7-bit sign fields expand to 8 sign bits with even parity (bit 7 = popcount(bits 0..6) & 1).
// All products are exact in fp32 (d has 11 significant bits, the rest <= 11 more).
//
// Engine layout of one matrix [N][K] (lossless re-pack of the GGUF bytes, same byte count): the blocks without
// their d (codes, row-major, K / 256 per row, cbytes each) then all d as fp16 [N][K / 256] - the engine.h
// "codes then scales" convention, and the code bytes of a block start 16-byte aligned for IQ2_XXS / IQ3_XXS /
// IQ2_S (64 / 96 / 80 B) and 4-byte aligned for IQ3_S (108 B). New types: IQ1_S codes 48 B (16-byte aligned), IQ2_XS
// 72 B (8-byte aligned), Q2_K 80 B = scales[16] | qs[64] (16-byte aligned) and its scale area holds (d, dmin) pairs,
// fp16 [N][K / 256][2] (gg_sbytes 4).
#include <cstdint>
#include <cstring>

#include "engine.h"
#include "../../common/qtypes_gguf.h"   // [r5-qtypes] ggml type table (qtypes.h), grids, scalar decoders

namespace dsv4 {

// [r5-qtypes] the ggml type table (ids, names, block sizes), the i-quant grids and the scalar helpers live in
// src/common/qtypes.h + qtypes_gguf.h (namespace qtypes); this engine names them as before
using qtypes::GgType;
using qtypes::GG_F32;
using qtypes::GG_F16;
using qtypes::GG_Q8_0;
using qtypes::GG_Q2_K;
using qtypes::GG_Q6_K;
using qtypes::GG_IQ2_XXS;
using qtypes::GG_IQ2_XS;
using qtypes::GG_IQ3_XXS;
using qtypes::GG_IQ1_S;
using qtypes::GG_IQ3_S;
using qtypes::GG_IQ2_S;
using qtypes::GG_BF16;
using qtypes::gg_type_name;
using qtypes::gg_type_block;
using qtypes::gg_iq2xxs_grid;
using qtypes::gg_iq2s_grid;
using qtypes::gg_iq3xxs_grid;
using qtypes::gg_iq3s_grid;
using qtypes::gg_iq2xs_grid;
using qtypes::gg_iq1s_grid;
using qtypes::gg_h2f;
using qtypes::gg_ksign;

// matrix format (XFmt 4..7, engine.h) <-> ggml type
inline XFmt gg_mat_fmt(uint32_t t) {
    return t == GG_IQ2_XXS ? XF_IQ2XXS : t == GG_IQ3_XXS ? XF_IQ3XXS : t == GG_IQ2_S ? XF_IQ2S : t == GG_IQ3_S ? XF_IQ3S
         : t == GG_IQ1_S ? XF_IQ1S : t == GG_IQ2_XS ? XF_IQ2XS : t == GG_Q2_K ? XF_Q2K : (XFmt)255;
}
inline uint32_t gg_type_of(XFmt mf) {
    assert(is_iq(mf));   // review types L6: a GGUF matrix format
    return mf == XF_IQ2XXS ? GG_IQ2_XXS : mf == XF_IQ3XXS ? GG_IQ3_XXS : mf == XF_IQ2S ? GG_IQ2_S : mf == XF_IQ3S ? GG_IQ3_S
         : mf == XF_IQ1S ? GG_IQ1_S : mf == XF_IQ2XS ? GG_IQ2_XS : GG_Q2_K;
}
// [d14-200-ud-types] the IQ1_S grid with 1 added to every byte (0 / 1 / 2: an unsigned u8 operand for the CPU lane's
// u8 x s8 dot; the lane subtracts the activation sum once per 16 weights)
struct GgIq1sU1 {
    uint64_t v[2048];
};
inline constexpr GgIq1sU1 gg_iq1s_u1_make() {
    GgIq1sU1 t{};
    for (int i = 0; i < 2048; i++) {
        uint64_t x = 0;
        for (int j = 0; j < 8; j++) x |= (uint64_t)((uint8_t)((gg_iq1s_grid[i] >> (8 * j)) + 1)) << (8 * j);
        t.v[i] = x;
    }
    return t;
}
alignas(64) inline constexpr GgIq1sU1 gg_iq1s_u1 = gg_iq1s_u1_make();

// byte offset of the scale bytes inside a raw GGUF block (d first, except Q2_K: d, dmin after the 80 code bytes) and
// of the code bytes
inline int gg_raw_soff(int mf) { return mf == XF_Q2K ? 80 : 0; }
inline int gg_raw_coff(int mf) { return mf == XF_Q2K ? 0 : 2; }

// ---------------------------------------------------------------- scalar dequant (reference; host)

// one super-block (code bytes c, d; Q2_K also dmin) -> 256 floats: qtypes::gg_deq_codes (bit-identical to gguf-py /
// ggml, tier-1 refs; tests/test_qtypes.py). XF_IQ3S and any other value decode as IQ3_S (as before the move)
inline void gg_deq_block(XFmt mf, const uint8_t* c, float d, float* y, float dmin = 0.f) {
    const uint32_t t = mf == XF_IQ1S ? GG_IQ1_S : mf == XF_IQ2XS ? GG_IQ2_XS : mf == XF_Q2K ? GG_Q2_K
                     : mf == XF_IQ2XXS ? GG_IQ2_XXS : mf == XF_IQ3XXS ? GG_IQ3_XXS : mf == XF_IQ2S ? GG_IQ2_S : GG_IQ3_S;
    qtypes::gg_deq_codes(t, c, d, y, dmin);
}

// raw GGUF rows (blocks with d) [N][K] -> engine layout (codes then d); gg_unrepack: back (tests, the nat layout)
inline void gg_repack(XFmt mf, const uint8_t* raw, int N, int K, uint8_t* out) {
    const int nb = K / 256, cb = gg_cbytes(mf), sb = gg_sbytes(mf), bb = cb + sb;
    const int so = gg_raw_soff(mf), co = gg_raw_coff(mf);
    uint8_t* codes = out;
    uint8_t* ds = out + (size_t)N * nb * cb;
    for (size_t b = 0; b < (size_t)N * nb; b++) {
        memcpy(ds + sb * b, raw + b * bb + so, sb);
        memcpy(codes + b * cb, raw + b * bb + co, cb);
    }
}
inline void gg_unrepack(XFmt mf, const uint8_t* q, const void* s, int N, int K, uint8_t* raw) {
    const int nb = K / 256, cb = gg_cbytes(mf), sb = gg_sbytes(mf), bb = cb + sb;
    const int so = gg_raw_soff(mf), co = gg_raw_coff(mf);
    for (size_t b = 0; b < (size_t)N * nb; b++) {
        memcpy(raw + b * bb + so, (const uint8_t*)s + sb * b, sb);
        memcpy(raw + b * bb + co, q + b * cb, cb);
    }
}
// one raw GGUF block (any of the seven formats) -> 256 floats
inline void gg_deq_raw_block(XFmt mf, const uint8_t* blk, float* y) {
    uint16_t h[2];
    memcpy(h, blk + gg_raw_soff(mf), gg_sbytes(mf));
    gg_deq_block(mf, blk + gg_raw_coff(mf), gg_h2f(h[0]), y, mf == XF_Q2K ? gg_h2f(h[1]) : 0.f);
}
// matrix in engine layout -> fp32 rows [N][K]
inline void gg_deq_mat(XFmt mf, const uint8_t* q, const void* s, int N, int K, float* y) {
    const int nb = K / 256, cb = gg_cbytes(mf), sh = gg_sbytes(mf) / 2;
    const uint16_t* ds = (const uint16_t*)s;
    for (size_t b = 0; b < (size_t)N * nb; b++)
        gg_deq_block(mf, q + b * cb, gg_h2f(ds[sh * b]), y + b * 256, sh == 2 ? gg_h2f(ds[sh * b + 1]) : 0.f);
}

}  // namespace dsv4
