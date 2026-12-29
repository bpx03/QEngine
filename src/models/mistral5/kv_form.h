// The forms of a K/V row (one token of an attention layer: 256 values of K, 256 of V): what a row takes, how values become codes and back. Everything that writes, reads, sizes or names a row goes through this
// file; the start chooses the form (Config::kv_form: M5_KV_BITS, --kv-bits), the kernels take its number as a template argument (kernels/step_params.cuh KvF). A further form: a line in KV_FORMS, its
// pack and unpack here, its branches where the kernels ask for F.
// No CUDA calls here: tests/mistral5_kv_form_unit.cpp and tools/mistral5/m5_kv_forms.py compile it too.
//   KV_FP8   as Mistral publishes the model, the default: 256 + 256 E4M3 codes, then two words {K scale, V scale} of the two 128-value halves
//   KV_BF16  512 values in BF16, not rounded to 8 bits. That is farther from the published model, not nearer: it rounds K and V itself
//   KV_K4    4 bits: 128 bytes of K codes, 128 of V codes, 16 scale bytes. Value = (code - 7.5) x scale of its 32 values
// The index keys are FP8 with every form (IXB8 bytes a row): they lie on the cards also with the rows in host RAM, but they only select, and one byte a value is what their scan is made for.
#pragma once
#include <cmath>
#include <cstdlib>
#include <cstring>

#ifdef __CUDACC__
#define M5_KFHD __host__ __device__ __forceinline__
#define M5_KFC __host__ __device__ constexpr
#else
#define M5_KFHD inline
#define M5_KFC constexpr
#endif

namespace m5 {
enum : int { KV_FP8 = 0, KV_BF16 = 1, KV_K4 = 2, KV_NFORMS = 3 };
struct KvForm { int id, bits, kvb; const char *name, *text; };   // kvb: bytes of a K/V row, whole pieces of 16
constexpr int KVB8 = 528, IXB8 = 132;                     // bytes of an FP8 row, of an index row
constexpr KvForm KV_FORMS[KV_NFORMS] = {
    {KV_FP8, 8, KVB8, "fp8", "8 bits (FP8, as published)"},
    {KV_BF16, 16, 1024, "bf16", "16 bits (BF16)"},
    {KV_K4, 4, 272, "k4", "4 bits (a scale per 32 values)"},
};
constexpr bool kv_forms_ok() { for (int i = 0; i < KV_NFORMS; i++) if (KV_FORMS[i].id != i || KV_FORMS[i].kvb % 16) return false; return true; }
static_assert(kv_forms_ok(), "a form lies at its number; prompts count addresses in pieces of 16 bytes (PfHistRows)");
constexpr int kv_row_bytes(int form) { return KV_FORMS[form].kvb; }
// M5_KV_BITS, --kv-bits: the bits or the name of a form; null: not known
inline const KvForm* kv_form_find(const char* v) {
    char* e = nullptr;
    const long b = v ? std::strtol(v, &e, 10) : 0;
    for (const KvForm& f : KV_FORMS) if (v && (!std::strcmp(v, f.name) || (*v && !*e && b == f.bits))) return &f;
    return nullptr;
}
// Bytes of a page with `rows` K/V and index rows (all layers together): a whole number of K/V rows and of index rows, so that a row anywhere in the pool has a number (kv_split.h Pages). FP8: nothing is added.
// state: bytes of a page of a recurrent state, which lies in the same pages. Where it would miss one page by a few percent (one card, 4 bits: 3,725,040 of 3,735,552), all pages are made that much larger: else
// a state takes two of them, 119 instead of 60 MB a conversation. Further away (several cards; no MTP layer) it stays at two: every page of rows would pay for it
constexpr int STATE_NEAR = 20;                            // a page grows by at most this part of it
constexpr long long kv_page_bytes(long long rows, int kvb, int ixb, long long state = 0) {
    long long a = kvb, b = ixb;
    while (b) { const long long t = a % b; a = b, b = t; }
    const long long unit = (long long)kvb / a * ixb;
    const long long page = (rows * (kvb + ixb) + unit - 1) / unit * unit;
    return state > page && state - page <= page / STATE_NEAR ? (state + unit - 1) / unit * unit : page;
}

// ---- 4 bits. 16 levels at half offsets, -7.5 .. 7.5 steps: no level is lost to a second zero, and the largest value of a group lies on the last one.
// A scale is a byte: the upper bits of the fp16 value without its sign (5 bits of exponent, 3 of mantissa), so 2^-17 to 61,440: << 7 gives the fp16 value, << 20 the fp32 value times 2^-112.
// Layout, the same for K and V, made for the tensor cores of a prompt: value d of the 256 lies in group d / 32, piece g = d % 32 / 4 of 16 bytes, there in word group / 2, and in the word in half d % 2
// at nibble (group % 2) x 2 + d % 4 / 2. So a 32-bit word holds four pairs of values whose codes lie 16 bits apart, a pair always of one group, and all pieces have the same groups at the same places.
// Scale bytes: K of the groups 0 .. 3, V of 0 .. 3, K of 4 .. 7, V of 4 .. 7
constexpr int K4_GRP = 32, K4_SC = 256;                   // values of a scale; where the scale bytes start
constexpr float K4_TOP = 7.5f;
constexpr int K4_CLIPS = 4;                               // scales tried a group: 1, 0.9, 0.8, 0.7 of what the largest value asks for; the least squared error wins (3 to 4 % less error for a little work at the write)
M5_KFC int k4_word(int d) { return (d % K4_GRP / 4) * 4 + d / (2 * K4_GRP); }   // 32-bit word of the 128 code bytes
M5_KFC int k4_bit(int d) { return (d & 1) * 16 + ((d / K4_GRP & 1) * 2 + (d % 4 >> 1)) * 4; }
M5_KFC int k4_scale_at(bool v, int group) { return K4_SC + (group >> 2) * 8 + v * 4 + (group & 3); }
M5_KFHD float k4_bits(unsigned u) { float f; memcpy(&f, &u, 4); return f; }
M5_KFHD float k4_value(unsigned byte) { return k4_bits((byte & 255u) << 20) * 0x1p112f; }
M5_KFHD unsigned k4_scale(float s) {                      // the nearest scale byte; s >= 0, also Inf (it becomes the largest)
    const float x = fminf(s, 61440.f) * 0x1p-112f;
    unsigned u;
    memcpy(&u, &x, 4);
    return (u + 0x80000u) >> 20;
}
M5_KFHD int k4_code(float v, float inv) {                 // inv: 1 / scale, 0 for a scale of 0
    const float c = floorf(v * inv);
    return (int)fminf(fmaxf(c, -8.f), 7.f) + 8;
}

// ---- on the host, for tests, checks and tools: the kernels' arithmetic (the clip choice there adds the squares in another order)
inline void k4_pack_host(const float* x, bool v, unsigned char* row) {   // 256 values
    for (int g = 0; g < 8; g++) {
        const float* y = x + g * K4_GRP;
        float am = 0.f, best = 3e38f;
        unsigned sb = 0;
        for (int i = 0; i < K4_GRP; i++) am = std::fmax(am, std::fabs(y[i]));
        for (int c = 0; c < K4_CLIPS; c++) {
            const unsigned b = k4_scale(am * ((1.f - 0.1f * c) / K4_TOP));
            const float s = k4_value(b), inv = s > 0.f ? 1.f / s : 0.f;
            float er = 0.f;
            for (int i = 0; i < K4_GRP; i++) { const float z = ((float)k4_code(y[i], inv) - 7.5f) * s - y[i]; er += z * z; }
            if (er < best) best = er, sb = b;
        }
        const float s = k4_value(sb), inv = s > 0.f ? 1.f / s : 0.f;
        row[k4_scale_at(v, g)] = (unsigned char)sb;
        for (int i = 0; i < K4_GRP; i++) {
            const int d = g * K4_GRP + i;
            unsigned w;
            unsigned char* p = row + v * 128 + k4_word(d) * 4;
            memcpy(&w, p, 4);
            w = (w & ~(15u << k4_bit(d))) | (unsigned)k4_code(y[i], inv) << k4_bit(d);
            memcpy(p, &w, 4);
        }
    }
}
// value j of a row: K 0 .. 255, V 256 .. 511
inline float kv_row_value(int form, const char* row, int j) {
    const unsigned char* u = (const unsigned char*)row;
    const int v = j >> 8, d = j & 255;
    if (form == KV_BF16) { unsigned short b; memcpy(&b, row + 2 * j, 2); return k4_bits((unsigned)b << 16); }
    if (form == KV_K4) {
        unsigned w;
        memcpy(&w, row + v * 128 + k4_word(d) * 4, 4);
        return ((float)(w >> k4_bit(d) & 15u) - 7.5f) * k4_value(u[k4_scale_at(v, d / K4_GRP)]);
    }
    const int c = u[j], e = c >> 3 & 15, m = c & 7;
    const float x = e ? std::ldexp(1 + m / 8.f, e - 7) : std::ldexp(m / 8.f, -6);
    return (c & 128 ? -x : x) * std::ldexp(1.f, u[512 + d / 128 * 4 + v] - 127);
}
inline float kv_key_value(const char* tile, int row, int j) {   // value j of row 0 .. 3 of a tile of index rows
    const unsigned char* u = (const unsigned char*)tile;
    const int c = u[row * 128 + j], e = c >> 3 & 15, m = c & 7;
    const float x = e ? std::ldexp(1 + m / 8.f, e - 7) : std::ldexp(m / 8.f, -6);
    return (c & 128 ? -x : x) * std::ldexp(1.f, u[512 + row * 4] - 127);
}
}  // namespace m5
