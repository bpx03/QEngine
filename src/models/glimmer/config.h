// Muse Glimmer 1.5 30B: the text model's constants (config.json of the INT4 checkpoint; the loader compares them with the file).
#pragma once

namespace gl {

constexpr int HID = 6656, FFN = 19968, VOCAB = 202048, LAYERS = 52, HEADS = 32, KV_HEADS = 2;
constexpr float QK_SCALE = 3.87f, OUT_MULT = 0.19611613513818404f, SOFTCAP = 20.f, ROPE_THETA = 500000.f;
constexpr int END_OF_TEXT = 200001, END_OF_TURN = 200008;     // both end a reply; 200007 <|eom|> does not
constexpr int IMG_SLAB = 8192;                                // rows per slab of that cache
constexpr int IMG_TOKEN = 1 << 30;                            // ids from here on: rows of the image cache (vision.h)

constexpr bool is_global(int l) { return l % 4 == 3; }        // 3, 7, .. 51: all keys, no position encoding; the others: 2,048 keys, RoPE
constexpr int kind_index(int l) { return is_global(l) ? l / 4 : l - l / 4; }   // number among the layers of its kind

// rows of a layer's first product, in pieces of 128: gate and q of the first 16 query heads, k v of K/V head 0, k v of head 1, q and gate of the
// others. So the part of one K/V head (RAW_H rows from h * RAW_H), the same without its gate (RAW_Q rows) and k, v of both (KV_ROWS rows from KV_AT) are one range each
constexpr int RAW = (2 * HEADS + 2 * KV_HEADS) * 128, RAW_H = RAW / 2, KV_AT = HEADS * 128, KV_ROWS = 2 * KV_HEADS * 128, GATE_H = HEADS / KV_HEADS * 128, RAW_Q = RAW_H - GATE_H;
static_assert(RAW_Q >= 0 && RAW % 16 == 0 && GATE_H % 16 == 0, "tiles of the first product");
constexpr int NG_MAX = 3;                                     // cards

// the drafter (DFlash-2, checkpoint "-assistant"): reads the residual behind these layers
constexpr int TAPS = 5, TAP_LAYER[TAPS] = {1, 13, 25, 37, 49};
constexpr int MASK_TOKEN = 201818;                            // the block's rows behind the last token
constexpr int tap_of(int l) { for (int i = 0; i < TAPS; i++) if (TAP_LAYER[i] == l) return i; return -1; }

}  // namespace gl
