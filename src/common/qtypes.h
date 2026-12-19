#pragma once
// Weight-format table shared by the engines, the converter and the tests ( addendum "format table",
// [r5-qtypes]). One entry per format: id, name, ggml type id (GGUF formats), weights per block, bytes per block (with
// its scales), code bits / scale layout (g128 and row formats), bits per weight, and a host dequant reference.
// Python twin: tools/qformats/qtypes.py (same entries; tests/test_qtypes.py checks both tables, the DSV4 GGUF tables
// in tools/dsv4/ and every host dequant bitwise against the converter / llama.cpp references).
//
// Host only, plain C++17 (also built by MSVC for the Windows qflash): the QEngine g128 / n-gram row decoders; the GGUF
// scalar decoders and the i-quant grids are in qtypes_gguf.h (only GGUF code includes it: the grids are 92 KB).
// each engine's format.* file holds the engine's format branches and reads sizes from here.
//
// Block meaning by kind:
//   GGUF   a raw ggml block (d / dmin inside it); deq_gguf(blk = the block) in qtypes_gguf.h (Q8_0: deq())
//   G128   128 weights of one row: code bytes in the checkpoint's byte order (I32 words, LSB first = byte stream;
//          INT6: the 64 low-nibble bytes, then the 32 high-plane bytes), one scale (fp16 / bf16, given as float)
//   ROW    one n-gram (PLE) row of D values with its scale(s) inside (bytes: row_bytes(id, D))
//   PLAIN  F32 / F16 / BF16 values, n of them
#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(__CUDACC__)
#define QT_HD __host__ __device__
#else
#define QT_HD
#endif

namespace qtypes {

// ---------------------------------------------------------------- ggml type ids (gguf file format; was dsv4::GgType)
enum GgType : uint32_t {
    GG_F32 = 0, GG_F16 = 1, GG_Q8_0 = 8, GG_Q2_K = 10, GG_Q6_K = 14, GG_IQ2_XXS = 16, GG_IQ2_XS = 17, GG_IQ3_XXS = 18,
    GG_IQ1_S = 19, GG_IQ3_S = 21, GG_IQ2_S = 22, GG_BF16 = 30
};
constexpr uint32_t GG_NONE = 0xFFFFFFFFu;   // a QEngine format with no ggml id

// ---------------------------------------------------------------- the table
enum Id : int {
    QT_F32, QT_F16, QT_BF16,
    QT_INT4_G128, QT_NF4_G128, QT_KF_G128, QT_INT6_G128, QT_INT8_G128,
    QT_NG_Q8, QT_NG_Q6, QT_NG_Q5, QT_NG_Q4G32,
    QT_Q4_0, QT_Q4_1, QT_Q5_0, QT_Q5_1, QT_Q8_0, QT_Q2_K, QT_Q3_K, QT_Q4_K, QT_Q5_K, QT_Q6_K, QT_Q8_K,
    QT_IQ2_XXS, QT_IQ2_XS, QT_IQ3_XXS, QT_IQ1_S, QT_IQ4_NL, QT_IQ3_S, QT_IQ2_S, QT_IQ4_XS, QT_I8, QT_I16, QT_I32,
    QT_I64, QT_F64, QT_IQ1_M, QT_MXFP4,
    QT_COUNT
};
enum Kind : int { K_PLAIN, K_G128, K_ROW, K_GGUF };

struct QType {
    int id;
    const char* name;
    int kind;
    uint32_t ggml;      // ggml type id, GG_NONE for a QEngine-only format
    int block;          // weights per block; 0 = unsized here (a ggml type no engine path reads) or a ROW format
    int block_bytes;    // bytes per block including its scales; 0 as above
    int code_bits;      // G128 / ROW / PLAIN: bits of one code (value)
    int scale_group;    // G128 / ROW: weights per scale (0 = one scale per row)
    int scale_bytes;    // bytes of one scale (fp16 / bf16: 2; none: 0)
    bool deq;           // a host dequant reference exists (deq() below; GGUF i-quants / Q2_K: deq_gguf())
    const char* note;
};

// clang-format off
inline constexpr QType TABLE[QT_COUNT] = {
    {QT_F32,       "F32",      K_PLAIN, 0,       1,   4,   32, 0,   0, true,  "fp32"},
    {QT_F16,       "F16",      K_PLAIN, 1,       1,   2,   16, 0,   0, true,  "fp16"},
    {QT_BF16,      "BF16",     K_PLAIN, 30,      1,   2,   16, 0,   0, true,  "bf16"},
    {QT_INT4_G128, "INT4_G128", K_G128, GG_NONE, 128, 66,  4,  128, 2, true,  "I32 [N, K/8] u = q + 8 LSB first, fp16 (experts) or bf16 (dense) scale [N, K/128]; w = (u - 8) s"},
    {QT_NF4_G128,  "NF4_G128", K_G128,  GG_NONE, 128, 66,  4,  128, 2, true,  "codes 0..15 into NF4_TAG (fp16 8 x level), fp16 scale = group scale / 8; w = fp16(tag[c] s)"},
    {QT_KF_G128,   "KF_G128",  K_G128,  GG_NONE, 128, 66,  4,  128, 2, true,  "codes 0..15 into KF_TAG ([q35-kf]), fp16 scale = group scale / 8; w = fp16(tag[c] s)"},
    {QT_INT6_G128, "INT6_G128", K_G128, GG_NONE, 128, 98,  6,  128, 2, true,  "low nibbles I32 [N, K/8] + high 2 bits I32 [N, K/16], fp16 scale; w = ((lo | hi << 4) - 32) s"},
    {QT_INT8_G128, "INT8_G128", K_G128, GG_NONE, 128, 130, 8,  128, 2, true,  "I8 [N, K] -127..127, bf16 scale (GDN INT8, the at-load W8 records); w = q s"},
    {QT_NG_Q8,     "NG_Q8",    K_ROW,   GG_NONE, 0,   0,   8,  0,   2, true,  "n-gram row: D int8, fp16 scale; x = q s"},
    {QT_NG_Q6,     "NG_Q6",    K_ROW,   GG_NONE, 0,   0,   6,  0,   2, true,  "n-gram row: D/2 low nibbles, D/4 2-bit plane, fp16 scale; x = (u - 32) s"},
    {QT_NG_Q5,     "NG_Q5",    K_ROW,   GG_NONE, 0,   0,   5,  0,   2, true,  "n-gram row: D/2 low nibbles, D/8 1-bit plane, fp16 scale; x = (u - 16) s"},
    {QT_NG_Q4G32,  "NG_Q4G32", K_ROW,   GG_NONE, 0,   0,   4,  32,  2, true,  "n-gram row: D/2 nibbles, D/32 fp16 scales; x = (u - 8) s[i / 32]"},
    {QT_Q4_0,      "Q4_0",     K_GGUF,  2,       32,  18,  0,  0,   0, false, "ggml"},
    {QT_Q4_1,      "Q4_1",     K_GGUF,  3,       32,  20,  0,  0,   0, false, "ggml"},
    {QT_Q5_0,      "Q5_0",     K_GGUF,  6,       32,  22,  0,  0,   0, false, "ggml"},
    {QT_Q5_1,      "Q5_1",     K_GGUF,  7,       32,  24,  0,  0,   0, false, "ggml"},
    {QT_Q8_0,      "Q8_0",     K_GGUF,  8,       32,  34,  0,  0,   0, true,  "ggml: fp16 d, 32 int8; w = q d"},
    {QT_Q2_K,      "Q2_K",     K_GGUF,  10,      256, 84,  0,  0,   0, true,  "ggml: 16 scale bytes, 64 qs, fp16 d, fp16 dmin (DSV4 experts)"},
    {QT_Q3_K,      "Q3_K",     K_GGUF,  11,      256, 110, 0,  0,   0, false, "ggml"},
    {QT_Q4_K,      "Q4_K",     K_GGUF,  12,      256, 144, 0,  0,   0, false, "ggml"},
    {QT_Q5_K,      "Q5_K",     K_GGUF,  13,      256, 176, 0,  0,   0, false, "ggml"},
    {QT_Q6_K,      "Q6_K",     K_GGUF,  14,      256, 210, 0,  0,   0, false, "ggml"},
    {QT_Q8_K,      "Q8_K",     K_GGUF,  15,      0,   0,   0,  0,   0, false, "ggml, unsized here"},
    {QT_IQ2_XXS,   "IQ2_XXS",  K_GGUF,  16,      256, 66,  0,  0,   0, true,  "ggml i-quant (DSV4 experts)"},
    {QT_IQ2_XS,    "IQ2_XS",   K_GGUF,  17,      256, 74,  0,  0,   0, true,  "ggml i-quant (DSV4 experts)"},
    {QT_IQ3_XXS,   "IQ3_XXS",  K_GGUF,  18,      256, 98,  0,  0,   0, true,  "ggml i-quant (DSV4 experts)"},
    {QT_IQ1_S,     "IQ1_S",    K_GGUF,  19,      256, 50,  0,  0,   0, true,  "ggml i-quant (DSV4 experts)"},
    {QT_IQ4_NL,    "IQ4_NL",   K_GGUF,  20,      32,  18,  0,  0,   0, false, "ggml"},
    {QT_IQ3_S,     "IQ3_S",    K_GGUF,  21,      256, 110, 0,  0,   0, true,  "ggml i-quant (DSV4 experts)"},
    {QT_IQ2_S,     "IQ2_S",    K_GGUF,  22,      256, 82,  0,  0,   0, true,  "ggml i-quant (DSV4 experts)"},
    {QT_IQ4_XS,    "IQ4_XS",   K_GGUF,  23,      256, 136, 0,  0,   0, false, "ggml"},
    {QT_I8,        "I8",       K_GGUF,  24,      0,   0,   0,  0,   0, false, "ggml, unsized here"},
    {QT_I16,       "I16",      K_GGUF,  25,      0,   0,   0,  0,   0, false, "ggml, unsized here"},
    {QT_I32,       "I32",      K_GGUF,  26,      0,   0,   0,  0,   0, false, "ggml, unsized here"},
    {QT_I64,       "I64",      K_GGUF,  27,      0,   0,   0,  0,   0, false, "ggml, unsized here"},
    {QT_F64,       "F64",      K_GGUF,  28,      0,   0,   0,  0,   0, false, "ggml, unsized here"},
    {QT_IQ1_M,     "IQ1_M",    K_GGUF,  29,      256, 56,  0,  0,   0, false, "ggml"},
    {QT_MXFP4,     "MXFP4",    K_GGUF,  39,      0,   0,   0,  0,   0, false, "ggml, unsized here"},
};
// clang-format on

constexpr bool table_in_id_order() {
    for (int i = 0; i < QT_COUNT; i++)
        if (TABLE[i].id != i) return false;
    return true;
}
static_assert(table_in_id_order(), "qtypes::TABLE: entry i must have id i");

constexpr const QType& of(int id) { return TABLE[id]; }
// the entry of a ggml type id; nullptr when the table has none
inline const QType* by_ggml(uint32_t t) {
    for (const QType& q : TABLE)
        if (q.ggml == t) return &q;
    return nullptr;
}

// code bytes / scale bytes / all bytes of n weights (G128 / ROW / PLAIN; n a multiple of the scale group)
constexpr size_t code_bytes(int id, size_t n) { return n * (size_t)TABLE[id].code_bits / 8; }
constexpr size_t scale_bytes(int id, size_t n) {
    return (size_t)TABLE[id].scale_bytes * (TABLE[id].scale_group ? n / (size_t)TABLE[id].scale_group : (n ? 1 : 0));
}
constexpr size_t bytes(int id, size_t n) {
    return TABLE[id].kind == K_GGUF ? (TABLE[id].block ? n / (size_t)TABLE[id].block * (size_t)TABLE[id].block_bytes : 0)
                                    : code_bytes(id, n) + scale_bytes(id, n);
}
// bytes of one n-gram row of D values (ROW formats; BF16 rows: D x 2)
constexpr int row_bytes(int id, int D) { return (int)bytes(id, (size_t)D); }
// bits per weight of a block (ROW formats: at D values per row)
constexpr double bits(int id, int D = 128) {
    return TABLE[id].kind == K_ROW ? 8.0 * row_bytes(id, D) / D
         : TABLE[id].block ? 8.0 * TABLE[id].block_bytes / TABLE[id].block : 0.0;
}

// ---------------------------------------------------------------- legacy DSV4 GGUF type queries (were dsv4::gg_type_*)
inline const char* gg_type_name(uint32_t t) {
    const QType* q = by_ggml(t);
    return q ? q->name : "?";
}
// (block weights, block bytes) of a ggml type; 0, 0 when unknown here
inline void gg_type_block(uint32_t t, int& bw, int& bb) {
    const QType* q = by_ggml(t);
    bw = q ? q->block : 0;
    bb = q ? q->block_bytes : 0;
}

// ---------------------------------------------------------------- scalar helpers (host and device)
QT_HD inline float gg_h2f(uint16_t h) {
    const uint32_t s = (uint32_t)(h & 0x8000u) << 16, e = (h >> 10) & 31, m = h & 0x3ffu;
    uint32_t x;
    if (e == 0) {
        if (!m) x = s;
        else {   // subnormal: m * 2^-24
            float f = (float)m * 5.9604644775390625e-8f;
            return s ? -f : f;
        }
    } else if (e == 31) x = s | 0x7f800000u | (m << 13);
    else x = s | ((e + 112) << 23) | (m << 13);
    float f;
    memcpy(&f, &x, 4);
    return f;
}
QT_HD inline uint8_t gg_ksign(uint32_t v7) {   // 7 sign bits -> 8 with even parity
#ifdef __CUDA_ARCH__
    return (uint8_t)(v7 | ((__popc(v7) & 1) << 7));
#else
    uint32_t p = v7 ^ (v7 >> 16);   // parity of all 32 bits, as popcount & 1 (portable: MSVC has no __builtin_popcount)
    p ^= p >> 8;
    p ^= p >> 4;
    p ^= p >> 2;
    p ^= p >> 1;
    return (uint8_t)(v7 | ((p & 1) << 7));
#endif
}
inline float bf2f(uint16_t b) {
    const uint32_t x = (uint32_t)b << 16;
    float f;
    memcpy(&f, &x, 4);
    return f;
}
// fp32 -> fp16 bits, round to nearest even (IEEE; overflow -> inf)
inline uint16_t f2h_rn(float f) {
    uint32_t x;
    memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u, ax = x & 0x7fffffffu;
    if (ax >= 0x7f800000u) return (uint16_t)(sign | 0x7c00u | (ax > 0x7f800000u ? 0x200u : 0u));
    if (ax >= 0x477ff000u) return (uint16_t)(sign | 0x7c00u);
    if (ax < 0x38800000u) {   // fp16 subnormal or zero: round(|f| / 2^-24)
        const int e = (int)(ax >> 23), s = 126 - e;
        if (s >= 25) return (uint16_t)sign;
        const uint32_t m = (ax & 0x7fffffu) | 0x800000u, half = 1u << (s - 1), rem = m & ((1u << s) - 1);
        uint32_t r = m >> s;
        if (rem > half || (rem == half && (r & 1))) r++;
        return (uint16_t)(sign | r);
    }
    uint32_t h = ((ax >> 13) - (112u << 10));
    const uint32_t rem = ax & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1))) h++;
    return (uint16_t)(sign | h);
}

// NF4 / kf tag tables: fp16(8 x level), ascending = code order (the checkpoint's mlp.experts.nf4_levels / kf_levels
// tensors must equal them bit for bit; tools/qformats/spec.py NF4_TAG_BITS / kf_tag())
inline constexpr uint16_t NF4_TAG[16] = {0xc800, 0xc592, 0xc433, 0xc252, 0xc08d, 0xbdea, 0xb9d4, 0x0000,
                                         0x3918, 0x3d26, 0x3fe0, 0x4168, 0x430d, 0x4480, 0x45c9, 0x4800};
inline constexpr uint16_t KF_TAG[16] = {0xc800, 0xc610, 0xc4bb, 0xc354, 0xc17a, 0xbf99, 0xbc78, 0xb5e3,
                                        0x35e3, 0x3c78, 0x3f99, 0x417a, 0x4354, 0x44bb, 0x4610, 0x4800};

// ---------------------------------------------------------------- host dequant reference of every entry with deq
// Returns false when the entry has no host reference here (GGUF entries: deq_gguf() in qtypes_gguf.h). See the block
// meaning at the top for blk / sc / n.
inline bool deq(int id, const uint8_t* blk, const float* sc, int n, float* y) {
    const QType& q = TABLE[id];
    if (!q.deq) return false;
    switch (id) {
    case QT_F32:
        memcpy(y, blk, (size_t)n * 4);
        return true;
    case QT_F16:
    case QT_BF16:
        for (int i = 0; i < n; i++) {
            const uint16_t h = (uint16_t)(blk[2 * i] | (blk[2 * i + 1] << 8));
            y[i] = id == QT_F16 ? gg_h2f(h) : bf2f(h);
        }
        return true;
    case QT_INT4_G128:
        for (int i = 0; i < n; i++) y[i] = ((float)((blk[i >> 1] >> (4 * (i & 1))) & 15) - 8.f) * sc[0];
        return true;
    case QT_NF4_G128:
    case QT_KF_G128: {
        const uint16_t* tag = id == QT_NF4_G128 ? NF4_TAG : KF_TAG;
        for (int i = 0; i < n; i++) y[i] = gg_h2f(f2h_rn(gg_h2f(tag[(blk[i >> 1] >> (4 * (i & 1))) & 15]) * sc[0]));
        return true;
    }
    case QT_INT6_G128:
        for (int i = 0; i < n; i++) {
            const int u = ((blk[i >> 1] >> (4 * (i & 1))) & 15) | (((blk[n / 2 + (i >> 2)] >> (2 * (i & 3))) & 3) << 4);
            y[i] = (float)(u - 32) * sc[0];
        }
        return true;
    case QT_INT8_G128:
        for (int i = 0; i < n; i++) y[i] = (float)(int8_t)blk[i] * sc[0];
        return true;
    case QT_NG_Q8: {
        const float s = gg_h2f((uint16_t)(blk[n] | (blk[n + 1] << 8)));
        for (int i = 0; i < n; i++) y[i] = (float)(int8_t)blk[i] * s;
        return true;
    }
    case QT_NG_Q6: {
        const int nib = n / 2, o = nib + n / 4;
        const float s = gg_h2f((uint16_t)(blk[o] | (blk[o + 1] << 8)));
        for (int i = 0; i < n; i++) {
            const int u = ((blk[i >> 1] >> ((i & 1) * 4)) & 15) | (((blk[nib + (i >> 2)] >> ((i & 3) * 2)) & 3) << 4);
            y[i] = (float)(u - 32) * s;
        }
        return true;
    }
    case QT_NG_Q5: {
        const int nib = n / 2, o = nib + n / 8;
        const float s = gg_h2f((uint16_t)(blk[o] | (blk[o + 1] << 8)));
        for (int i = 0; i < n; i++) {
            const int u = ((blk[i >> 1] >> ((i & 1) * 4)) & 15) | (((blk[nib + (i >> 3)] >> (i & 7)) & 1) << 4);
            y[i] = (float)(u - 16) * s;
        }
        return true;
    }
    case QT_NG_Q4G32: {
        const int nib = n / 2;
        for (int g = 0; g < n / 32; g++) {
            const float s = gg_h2f((uint16_t)(blk[nib + 2 * g] | (blk[nib + 2 * g + 1] << 8)));
            for (int i = 32 * g; i < 32 * g + 32; i++) y[i] = (float)(((blk[i >> 1] >> ((i & 1) * 4)) & 15) - 8) * s;
        }
        return true;
    }
    case QT_Q8_0: {
        const float d = gg_h2f((uint16_t)(blk[0] | (blk[1] << 8)));
        for (int i = 0; i < 32; i++) y[i] = (float)(int8_t)blk[2 + i] * d;
        return true;
    }
    default:   // the GGUF entries: deq_gguf() in qtypes_gguf.h (it needs the 92 KB i-quant grids)
        return false;
    }
}

}  // namespace qtypes

#undef QT_HD
