#pragma once
// GLM: the row forms of the K/V cache [glm-kv-bits]. A form says how one latent row (KVLR = 512 values) and one pooled
// index key (ID = 128 values) lie in memory: size, pack, unpack, name. The engine takes one form at the start
// (GLM_KV=bf16|fp8|k4) and every address, copy and kernel goes through it. A further form = a struct here + its place in
// KvForms at the end.
//
//   name   latent row                                        index key            bytes of a position and layer
//   bf16   512 x bf16                             1,024 B    128 x fp32  512 B   1,152   (default)
//   fp8    512 x E3M4                               512 B    128 x E3M4  128 B     544
//   k4     512 x 4 bits + 16 scales (E3M4)          272 B    128 x E3M4  128 B     304
//
// E3M4: sign, 3 bits of exponent, 4 of mantissa, no zero and no subnormals, so that two values become bf16 by a shift and
// an add. The range is fixed, no scale is stored: a latent row leaves an RMS norm with weights of 0.44 to 1.05 (largest
// value about 5 times that), a key a layer norm. Values beyond the range are cut off at its end.
// 4 bits: the 16 levels that are best for normally distributed values, times the largest magnitude of 32 values.
// Every value of fp8 and k4 is a bf16 value: a kernel gives the same bits on packed rows as on their bf16 copy.
// Host and device: tests/glm_kvform_unit.cpp runs these functions on the CPU.
#include <cuda_bf16.h>
#include <vector_functions.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>

namespace glm {
constexpr int KV_LAT = 512, KV_KEY = 128;   // values of a latent row / of an index key (KVLR, ID)
enum KvId { KV_BF16 = 0, KV_FP8 = 1, KV_K4 = 2, KV_IDS };

#define GLM_HDI __host__ __device__ __forceinline__
GLM_HDI float kv_f32(uint32_t u) {
    float f;
    memcpy(&f, &u, 4);
    return f;
}
GLM_HDI uint32_t kv_u32(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    return u;
}
GLM_HDI uint32_t kv_perm(uint32_t x, uint32_t y, uint32_t s) {   // 4 bytes picked from {y, x} (PRMT)
#ifdef __CUDA_ARCH__
    return __byte_perm(x, y, s);
#else
    const uint64_t v = (uint64_t)y << 32 | x;
    uint32_t r = 0;
    for (int i = 0; i < 4; i++) r |= (uint32_t)(v >> (s >> 4 * i & 7) * 8 & 255) << 8 * i;
    return r;
#endif
}

// ---- E3M4 with its top binade at [2^T, 2^(T+1)): magnitudes 2^(T-7) .. 1.9375 x 2^T
constexpr int LAT_T = 2, KEY_T = 3;   // latents up to 7.75, index keys up to 15.5
GLM_HDI uint32_t e3m4_code(float v, int T) {
    const float a = (v < 0.f ? -v : v) * kv_f32((uint32_t)(127 - T) << 23);
    if (!(a > 0.0078125f)) return v < 0.f ? 128u : 0u;          // (NaN too: the smallest value)
    if (a >= 1.9375f) return v < 0.f ? 255u : 127u;
    const uint32_t m = ((kv_u32(a) + (1u << 18)) >> 19) - (120u << 4);
    return (m > 127u ? 127u : m) | (v < 0.f ? 128u : 0u);
}
GLM_HDI float e3m4_f32(uint32_t b, int T) {   // the code in the low 8 bits
    return kv_f32((((b & 127u) << 19) + ((uint32_t)(120 + T) << 23)) | (b & 128u) << 24);
}
GLM_HDI uint32_t e3m4_bf16x2(uint32_t s, int T) {   // codes in the bytes 0 and 2 -> two bf16
    return (((s & 0x007f007fu) << 3) + (uint32_t)(120 + T) * 0x00800080u) | (s & 0x00800080u) << 8;
}
GLM_HDI void e3m4_bf16x16(const uint4& c, int T, uint4* o) {   // 16 codes -> 16 bf16
    o[0] = make_uint4(e3m4_bf16x2(kv_perm(c.x, 0u, 0x4140u), T), e3m4_bf16x2(kv_perm(c.x, 0u, 0x4342u), T),
                      e3m4_bf16x2(kv_perm(c.y, 0u, 0x4140u), T), e3m4_bf16x2(kv_perm(c.y, 0u, 0x4342u), T));
    o[1] = make_uint4(e3m4_bf16x2(kv_perm(c.z, 0u, 0x4140u), T), e3m4_bf16x2(kv_perm(c.z, 0u, 0x4342u), T),
                      e3m4_bf16x2(kv_perm(c.w, 0u, 0x4140u), T), e3m4_bf16x2(kv_perm(c.w, 0u, 0x4342u), T));
}

// ---- 4 bits: magnitude index 0..7, bit 3 the sign; the levels as bf16, largest = 1
constexpr uint32_t K4_LO0 = 0xb1761140u, K4_LO1 = 0x804218ebu, K4_HI0 = 0x3e3e3e3du, K4_HI1 = 0x3f3f3f3eu;
GLM_HDI float k4_level(int i) {
    const uint32_t lo = (i < 4 ? K4_LO0 : K4_LO1) >> 8 * (i & 3) & 255u, hi = (i < 4 ? K4_HI0 : K4_HI1) >> 8 * (i & 3) & 255u;
    return kv_f32(hi << 24 | lo << 16);
}
GLM_HDI uint32_t k4_code(float v, float s) {   // the nearest level of |v| / s
    const float a = v < 0.f ? -v : v;
    uint32_t i = 0;
#ifdef __CUDA_ARCH__
#pragma unroll
#endif
    for (int k = 0; k < 7; k++) i += a > 0.5f * (k4_level(k) + k4_level(k + 1)) * s;
    return i | (v < 0.f ? 8u : 0u);
}
GLM_HDI uint2 k4_bf16x4(uint32_t c, float s) {   // the codes in the low 16 bits x s -> 4 bf16 (the high half of the product)
    const uint32_t i = c & 0x7777u;
    const uint32_t lo = kv_perm(K4_LO0, K4_LO1, i), hi = kv_perm(K4_HI0, K4_HI1, i);
    const uint32_t a = kv_perm(lo, hi, 0x5140u), b = kv_perm(lo, hi, 0x7362u);
    const float f0 = kv_f32(a << 16 | (c & 0x0008u) << 28) * s, f1 = kv_f32((a & 0xffff0000u) | (c & 0x0080u) << 24) * s;
    const float f2 = kv_f32(b << 16 | (c & 0x0800u) << 20) * s, f3 = kv_f32((b & 0xffff0000u) | (c & 0x8000u) << 16) * s;
    return make_uint2(kv_perm(kv_u32(f0), kv_u32(f1), 0x7632u), kv_perm(kv_u32(f2), kv_u32(f3), 0x7632u));
}

// ---- index keys as E3M4 (fp8 and k4)
struct KeyE3m4 {
    using key_t = uint8_t;
    static constexpr int KEY = KV_KEY;   // units of key_t in a key
    GLM_HDI static void put_key(key_t* row, int i, float v) { row[i] = (uint8_t)e3m4_code(v, KEY_T); }
    GLM_HDI static float4 key4(const key_t* row, int i4) {   // values [4 i4, + 4)
        const uint32_t c = reinterpret_cast<const uint32_t*>(row)[i4];
        return make_float4(e3m4_f32(c, KEY_T), e3m4_f32(c >> 8, KEY_T), e3m4_f32(c >> 16, KEY_T), e3m4_f32(c >> 24, KEY_T));
    }
};

// ---------------------------------------------------------------- the forms
// lat_t / LAT, key_t / KEY: unit of memory and units per row (the strides c_kst / c_pst count units)
// put_lat(row, i, v)     device: value i of a row; called by whole warps, lane = i % 32 (k4 needs the 32 values together)
// Raw, load16, bf16x16   values [16 q, + 16) of a row in two steps, so that loads can run ahead of their use
struct RowBf16 {
    static constexpr KvId ID_ = KV_BF16;
    static constexpr int BITS = 16;
    static constexpr const char* NAME = "bf16";
    using lat_t = __nv_bfloat16;
    using key_t = float;
    static constexpr int LAT = KV_LAT, KEY = KV_KEY;
    GLM_HDI static void put_key(key_t* row, int i, float v) { row[i] = v; }
    GLM_HDI static float4 key4(const key_t* row, int i4) { return reinterpret_cast<const float4*>(row)[i4]; }
    using Raw = uint4[2];   // (a plain array: the split attention keeps its machine code of before the forms)
    GLM_HDI static void load16(const lat_t* row, int q, Raw& r) {
        const uint4* c4 = reinterpret_cast<const uint4*>(row + q * 16);
        r[0] = c4[0];
        r[1] = c4[1];
    }
    GLM_HDI static void bf16x16(const Raw& r, uint4* o) { o[0] = r[0], o[1] = r[1]; }
    static void pack_row(const float* v, void* row) {
        lat_t* o = static_cast<lat_t*>(row);
        for (int i = 0; i < KV_LAT; i++) o[i] = __float2bfloat16(v[i]);
    }
#ifdef __CUDACC__
    __device__ __forceinline__ static void put_lat(lat_t* row, int i, float v) { row[i] = __float2bfloat16(v); }
#endif
};
struct RowFp8 : KeyE3m4 {
    static constexpr KvId ID_ = KV_FP8;
    static constexpr int BITS = 8;
    static constexpr const char* NAME = "fp8";
    using lat_t = uint8_t;
    static constexpr int LAT = KV_LAT;
    struct Raw { uint4 v; };
    GLM_HDI static void load16(const lat_t* row, int q, Raw& r) { r.v = reinterpret_cast<const uint4*>(row)[q]; }
    GLM_HDI static void bf16x16(const Raw& r, uint4* o) { e3m4_bf16x16(r.v, LAT_T, o); }
    static void pack_row(const float* v, void* row) {
        for (int i = 0; i < KV_LAT; i++) static_cast<uint8_t*>(row)[i] = (uint8_t)e3m4_code(v[i], LAT_T);
    }
#ifdef __CUDACC__
    __device__ __forceinline__ static void put_lat(lat_t* row, int i, float v) { row[i] = (uint8_t)e3m4_code(v, LAT_T); }
#endif
};
struct RowK4 : KeyE3m4 {
    static constexpr KvId ID_ = KV_K4;
    static constexpr int BITS = 4;
    static constexpr const char* NAME = "k4";
    using lat_t = uint8_t;
    static constexpr int GRP = 32, CODES = KV_LAT / 2, LAT = CODES + KV_LAT / GRP;   // the even value in the low nibble
    struct Raw { uint2 v; uint32_t s; };
    GLM_HDI static void load16(const lat_t* row, int q, Raw& r) {
        r.v = reinterpret_cast<const uint2*>(row)[q];
        r.s = reinterpret_cast<const uint32_t*>(row + CODES)[q >> 3] >> (q >> 1 & 3) * 8;   // four scales a word
    }
    GLM_HDI static void bf16x16(const Raw& r, uint4* o) {
        const float s = e3m4_f32(r.s, LAT_T);
        const uint2 a = k4_bf16x4(r.v.x, s), b = k4_bf16x4(r.v.x >> 16, s), c = k4_bf16x4(r.v.y, s), d = k4_bf16x4(r.v.y >> 16, s);
        o[0] = make_uint4(a.x, a.y, b.x, b.y);
        o[1] = make_uint4(c.x, c.y, d.x, d.y);
    }
    static void pack_row(const float* v, void* row_) {
        uint8_t* row = static_cast<uint8_t*>(row_);
        for (int g = 0; g < KV_LAT / GRP; g++) {
            float m = 0.f;
            for (int i = 0; i < GRP; i++) {
                const float a = v[g * GRP + i] < 0.f ? -v[g * GRP + i] : v[g * GRP + i];
                m = a > m ? a : m;
            }
            const uint32_t sc = e3m4_code(m, LAT_T);
            const float s = e3m4_f32(sc, LAT_T);
            for (int i = 0; i < GRP; i += 2)
                row[(g * GRP + i) / 2] = (uint8_t)(k4_code(v[g * GRP + i], s) | k4_code(v[g * GRP + i + 1], s) << 4);
            row[CODES + g] = (uint8_t)sc;
        }
    }
#ifdef __CUDACC__
    __device__ __forceinline__ static void put_lat(lat_t* row, int i, float v) {
        float m = fabsf(v);
        for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        const uint32_t sc = e3m4_code(m, LAT_T), c = k4_code(v, e3m4_f32(sc, LAT_T));
        const uint32_t c1 = __shfl_xor_sync(0xffffffffu, c, 1);
        if (!(i & 1)) row[i >> 1] = (uint8_t)(c | c1 << 4);
        if (!(i & 31)) row[CODES + (i >> 5)] = (uint8_t)sc;
    }
#endif
};
#undef GLM_HDI

// ---------------------------------------------------------------- the list, and a form as data for the host code
template <class... F> struct KvList {};
using KvForms = KvList<RowBf16, RowFp8, RowK4>;

struct KvForm {
    KvId id = KV_BF16;
    const char* name = "";
    int bits = 0;
    int lat_u = 0, key_u = 0;         // units per row (strides of the kernels)
    size_t lat_b = 0, key_b = 0;      // bytes per latent row, per index key (one key per `pool` positions)
    void (*pack_row)(const float*, void*) = nullptr;   // a latent row on the CPU (tests)
    size_t pos_b(int pool) const { return lat_b + key_b / pool; }   // bytes of a position in one layer
};
template <class F> KvForm kv_form() {
    return KvForm{F::ID_, F::NAME, F::BITS, F::LAT, F::KEY, F::LAT * sizeof(typename F::lat_t), F::KEY * sizeof(typename F::key_t),
                  F::pack_row};
}
template <class Fn, class... F> void kv_each(Fn&& f, KvList<F...>) { (f(F{}), ...); }
template <class Fn> void kv_dispatch(KvId id, Fn&& f) {   // f(form) for the form `id`
    kv_each([&](auto x) { if (decltype(x)::ID_ == id) f(x); }, KvForms{});
}
inline bool kv_parse(const char* s, KvForm* out) {   // GLM_KV: a form's name or its bits; unset or empty = bf16; false = not known
    bool ok = false;
    const char* want = s && *s ? s : RowBf16::NAME;
    kv_each([&](auto x) {
        char bits[12];
        snprintf(bits, sizeof bits, "%d", decltype(x)::BITS);
        if (!strcmp(decltype(x)::NAME, want) || !strcmp(bits, want)) *out = kv_form<decltype(x)>(), ok = true;
    }, KvForms{});
    return ok;
}
inline void kv_names(char* buf, size_t n) {   // "bf16 (16), fp8 (8), k4 (4)"
    size_t k = 0;
    if (n) buf[0] = 0;
    kv_each([&](auto x) {
        if (k < n) k += (size_t)snprintf(buf + k, n - k, "%s%s (%d)", k ? ", " : "", decltype(x)::NAME, decltype(x)::BITS);
    }, KvForms{});
}
// bytes of the cache region of a card: `rows` positions of `layers` layers, latents and then keys, each rounded to 256
inline size_t kv_lat_region(const KvForm& f, size_t rows, int layers) { return (rows * layers * f.lat_b + 255) & ~(size_t)255; }
inline size_t kv_key_region(const KvForm& f, size_t rows, int layers, int pool) {
    return ((rows / pool + 1) * layers * f.key_b + 255) & ~(size_t)255;
}
}  // namespace glm
