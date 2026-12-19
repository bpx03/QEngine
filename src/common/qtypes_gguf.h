#pragma once
// GGUF part of the weight-format table (src/common/qtypes.h): the i-quant grids (qtypes_gguf_grids.h, 92 KB,
// generated) and the GGUF scalar decoders, split out in R5.3 so that only code that decodes GGUF blocks parses
// them (DSV4 format / lane code, tests/qtypes_unit.cpp); the table, sizes and the other host decoders stay in
// qtypes.h. Host only, plain C++17.
#include <cstdint>
#include <cstring>

#include "qtypes.h"
#include "qtypes_gguf_grids.h"

namespace qtypes {

// ---------------------------------------------------------------- GGUF scalar dequant (moved from dsv4 gg_deq_block)
// one super-block of ggml type t: code bytes c (the block without its fp16 d / dmin), d (Q2_K also dmin) -> 256 floats.
// Every value is formed with gguf-py's / ggml's operations in fp32 (bit-identical to their dequant; tier-1 refs).
// Types: IQ1_S, IQ2_XS, Q2_K, IQ2_XXS, IQ3_XXS, IQ2_S; any other t decodes as IQ3_S (callers pass one of the seven).
inline void gg_deq_codes(uint32_t t, const uint8_t* c, float d, float* y, float dmin = 0.f) {
    if (t == GG_IQ1_S) {   // [d14-200-ud-types]
        for (int k = 0; k < 8; k++) {
            uint16_t qh;
            memcpy(&qh, c + 32 + 2 * k, 2);
            const float dl = d * (float)(2 * ((qh >> 12) & 7) + 1);
            const float delta = (qh & 0x8000) ? -0.125f : 0.125f;
            for (int l = 0; l < 4; l++) {
                const uint64_t g = gg_iq1s_grid[c[4 * k + l] | (((qh >> (3 * l)) & 7) << 8)];
                for (int j = 0; j < 8; j++) y[32 * k + 8 * l + j] = dl * ((float)(int8_t)(g >> (8 * j)) + delta);
            }
        }
    } else if (t == GG_IQ2_XS) {
        const uint8_t* sc = c + 64;
        for (int i = 0; i < 32; i++) {   // entry i: 8 weights, scale nibble of group i / 2
            uint16_t q;
            memcpy(&q, c + 2 * i, 2);
            const float db = d * (0.5f + (float)((sc[i / 4] >> (4 * ((i / 2) & 1))) & 15)) * 0.25f;
            const uint64_t g = gg_iq2xs_grid[q & 511];
            const uint8_t sg = gg_ksign(q >> 9);
            for (int j = 0; j < 8; j++) y[8 * i + j] = db * (float)((g >> (8 * j)) & 255) * ((sg >> j) & 1 ? -1.f : 1.f);
        }
    } else if (t == GG_Q2_K) {
        const uint8_t *sc = c, *qs = c + 16;
        for (int g = 0; g < 16; g++) {
            const float dl = d * (float)(sc[g] & 15), ml = dmin * (float)(sc[g] >> 4);
            const int h = g / 8, j = (g % 8) / 2, i0 = 16 * (g & 1);
            for (int i = 0; i < 16; i++) y[16 * g + i] = dl * (float)((qs[32 * h + i0 + i] >> (2 * j)) & 3) - ml;
        }
    } else if (t == GG_IQ2_XXS) {
        for (int k = 0; k < 8; k++) {
            uint32_t aux;
            memcpy(&aux, c + 8 * k + 4, 4);
            const float db = d * (0.5f + (float)(aux >> 28)) * 0.25f;
            for (int l = 0; l < 4; l++) {
                const uint64_t g = gg_iq2xxs_grid[c[8 * k + l]];
                const uint8_t sg = gg_ksign((aux >> (7 * l)) & 127);
                for (int j = 0; j < 8; j++)
                    y[32 * k + 8 * l + j] = db * (float)((g >> (8 * j)) & 255) * ((sg >> j) & 1 ? -1.f : 1.f);
            }
        }
    } else if (t == GG_IQ3_XXS) {
        for (int k = 0; k < 8; k++) {
            uint32_t aux;
            memcpy(&aux, c + 64 + 4 * k, 4);
            const float db = d * (0.5f + (float)(aux >> 28)) * 0.5f;
            for (int l = 0; l < 4; l++) {
                const uint8_t sg = gg_ksign((aux >> (7 * l)) & 127);
                const uint32_t g1 = gg_iq3xxs_grid[c[8 * k + 2 * l]], g2 = gg_iq3xxs_grid[c[8 * k + 2 * l + 1]];
                for (int j = 0; j < 4; j++) {
                    y[32 * k + 8 * l + j] = db * (float)((g1 >> (8 * j)) & 255) * ((sg >> j) & 1 ? -1.f : 1.f);
                    y[32 * k + 8 * l + 4 + j] = db * (float)((g2 >> (8 * j)) & 255) * ((sg >> (j + 4)) & 1 ? -1.f : 1.f);
                }
            }
        }
    } else if (t == GG_IQ2_S) {
        const uint8_t *qs = c, *sg = c + 32, *qh = c + 64, *sc = c + 72;
        for (int k = 0; k < 8; k++) {
            const float db0 = d * (0.5f + (float)(sc[k] & 15)) * 0.25f, db1 = d * (0.5f + (float)(sc[k] >> 4)) * 0.25f;
            for (int l = 0; l < 4; l++) {
                const uint64_t g = gg_iq2s_grid[qs[4 * k + l] | (((qh[k] >> (2 * l)) & 3) << 8)];
                const uint8_t s = sg[4 * k + l];
                const float db = l < 2 ? db0 : db1;
                for (int j = 0; j < 8; j++)
                    y[32 * k + 8 * l + j] = db * (float)((g >> (8 * j)) & 255) * ((s >> j) & 1 ? -1.f : 1.f);
            }
        }
    } else {   // GG_IQ3_S
        const uint8_t *qs = c, *qh = c + 64, *sg = c + 72, *sc = c + 104;
        for (int k = 0; k < 8; k++) {
            const float db = d * (float)(1 + 2 * ((sc[k / 2] >> (4 * (k & 1))) & 15));
            for (int i = 0; i < 8; i++) {   // entry i of the 32: 4 weights
                const uint32_t g = gg_iq3s_grid[qs[8 * k + i] | (((qh[k] >> i) & 1) << 8)];
                const uint8_t s = sg[4 * k + i / 2];
                for (int j = 0; j < 4; j++)
                    y[32 * k + 4 * i + j] = db * (float)((g >> (8 * j)) & 255) * ((s >> (4 * (i & 1) + j)) & 1 ? -1.f : 1.f);
            }
        }
    }
}
// byte offset of the fp16 d (Q2_K: d, dmin) and of the code bytes inside a raw block of the seven engine types
inline int gg_raw_soff(uint32_t t) { return t == GG_Q2_K ? 80 : 0; }
inline int gg_raw_coff(uint32_t t) { return t == GG_Q2_K ? 0 : 2; }

// host dequant reference of the seven GGUF expert types (one raw ggml block -> 256 floats; the old default branch of
// deq()); false for any other entry (those: deq() in qtypes.h, Q8_0 included)
inline bool deq_gguf(int id, const uint8_t* blk, float* y) {
    const QType& q = TABLE[id];
    if (!q.deq || q.kind != K_GGUF || id == QT_Q8_0) return false;
    uint16_t h[2] = {0, 0};
    memcpy(h, blk + gg_raw_soff(q.ggml), q.ggml == GG_Q2_K ? 4 : 2);
    gg_deq_codes(q.ggml, blk + gg_raw_coff(q.ggml), gg_h2f(h[0]), y, q.ggml == GG_Q2_K ? gg_h2f(h[1]) : 0.f);
    return true;
}

}  // namespace qtypes
