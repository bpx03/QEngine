// Inkling engine: the forms of a K / V cache row ([ink-kv-bits]). Everything that writes, reads, sizes or names a row goes
// through a form type here; a further form is one more struct plus its line in KV_FORMS and kv_dispatch.
// Compiles as plain C++ (tests/inkling_kv_form.cpp) and as device code. Self-contained: includes only engine.h.
//
// A row = one token, one KV head, HD = 128 values of K or of V. A pool is three planes, each [KV head][row]:
//   K codes (CB bytes a row), V codes (CB bytes a row), scales (SCB bytes a row: fp16 [K | V][GROUPS]).
// Values of the packed forms are in a rotated basis: x' = (x o sign) H / sqrt(HD), H the Hadamard matrix (kv_rot_*). It
// spreads a row's large values over all dims before the rounding. The query is rotated the same way (q' . k' = q . k) and
// the attention output of rotated V is turned back once per output row.
//
// One layout for K and V in every form. A half-step hs = d / 8 is 8 dims; PW = 16 / BITS half-steps share a 16 B unit:
//   value d: unit u = hs / PW, 16-bit element d % 8 of the unit, bits [k BITS, (k + 1) BITS) of it, k = hs % PW.
// So 32-bit word x of a unit holds PW pairs, pair k = dims (8 (u PW + k) + 2x, + 1): exactly one B register of an
// m16n8k16 product. For K that is the fragment (k = dims) as loaded, for V the fragment ldmatrix.trans returns (k = keys).
#pragma once
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "engine.h"

#ifdef __CUDACC__
#include <cuda_fp16.h>
#define KV_HD __host__ __device__ __forceinline__
#else
#define KV_HD inline
#endif

namespace ink {

struct KvBf16 {   // BF16 values as computed, no scale, not rotated
    static constexpr int ID = 0, BITS = 16, PW = 1, CB = HD * 2, GROUPS = 0, SCB = 0;
    static constexpr bool PACKED = false;
};
struct KvInt8 {   // int8 codes, value = code x scale, one fp16 scale a row (max |x| / 127)
    static constexpr int ID = 1, BITS = 8, PW = 16 / BITS, CB = HD * BITS / 8, GROUPS = 1, SCB = 2 * GROUPS * 2;
    static constexpr bool PACKED = true;
    static constexpr float TOP = 127.f;   // scale = max |x| / TOP
    static constexpr int CLIPS = 1;       // scales tried a group (the least squared error wins)
    static KV_HD int code(float x, float s) {   // stored byte = code + 128
        const float c = s > 0.f ? rintf(x / s) : 0.f;
        return (int)fminf(fmaxf(c, -127.f), 127.f) + 128;
    }
    static KV_HD float level(int c) { return (float)(c - 128); }
#ifdef __CUDACC__
    // pair k of word w as fp16 levels: byte b under the high byte 0x64 is the fp16 value 1024 + b
    static __device__ __forceinline__ uint32_t pair(uint32_t w, int k) {
        const uint32_t x = __byte_perm(w, 0x64646464u, k ? 0x4341 : 0x4240);
        const __half2 h = __hsub2(*(const __half2*)&x, __float2half2_rn(1152.f));
        return *(const uint32_t*)&h;
    }
#endif
};
struct KvK4 {   // 16 levels at half offsets, value = (code - 7.5) x scale, an fp16 scale per 32 values, best of 4 clips
    static constexpr int ID = 2, BITS = 4, PW = 16 / BITS, CB = HD * BITS / 8, GROUPS = 4, SCB = 2 * GROUPS * 2;
    static constexpr bool PACKED = true;
    static constexpr float TOP = 7.5f;
    static constexpr int CLIPS = 4;
    static KV_HD int code(float x, float s) {
        const float c = s > 0.f ? floorf(x / s) : 0.f;
        return (int)fminf(fmaxf(c, -8.f), 7.f) + 8;
    }
    static KV_HD float level(int c) { return (float)c - 7.5f; }
#ifdef __CUDACC__
    // the nibble one bit up under 0x6000 is the fp16 value 512 + code (steps of 0.5: 519.5 is exact)
    static __device__ __forceinline__ uint32_t pair(uint32_t w, int k) {
        const uint32_t x = ((k ? w >> (4 * k - 1) : w << 1) & 0x001e001eu) | 0x60006000u;
        const __half2 h = __hsub2(*(const __half2*)&x, __float2half2_rn(519.5f));
        return *(const uint32_t*)&h;
    }
#endif
};

// ---- the forms at run time: chosen once at the start (INK_KV), used for sizes, texts and to pick the kernels
struct KvForm {
    int id, bits;
    const char* name;    // INK_KV value
    const char* text;    // start line
    int cb, scb;         // bytes of a K (or V) row and of its scales (K and V together)
    size_t row() const { return 2 * (size_t)cb + scb; }   // K + V of one (token, KV head)
    bool packed() const { return scb > 0; }
};
template <class F>
constexpr KvForm kv_form_of(const char* name, const char* text) { return KvForm{F::ID, F::BITS, name, text, F::CB, F::SCB}; }
inline constexpr KvForm KV_FORMS[] = {
    kv_form_of<KvBf16>("bf16", "BF16, as the model computes it"),
    kv_form_of<KvInt8>("int8", "8 bits, a scale a row, rotated"),
    kv_form_of<KvK4>("k4", "4 bits, a scale per 32 values, rotated"),
};
// the form of a start without INK_KV: the one place of the engine that says so. The setup and the docs take theirs from "d" of kv_format in
// tools/setup/capabilities.json; tests/test_capabilities.py compares the two
inline constexpr const KvForm& KV_DEFAULT = KV_FORMS[KvInt8::ID];   // 8 bits since 2.7.3 (user 2026-12-29): KL 0.0042 where two exact runs differ by 0.0045, twice the room
// calls f(form type) of a form: the one place that turns the run-time choice into a kernel's template argument
template <class G>
inline void kv_dispatch(const KvForm& f, G&& g) {
    if (f.id == KvInt8::ID) g(KvInt8{});
    else if (f.id == KvK4::ID) g(KvK4{});
    else g(KvBf16{});
}
// INK_KV: a form's name or its bits ("fp8" is taken for 8 bits as on gpt-oss); null: not known
inline const KvForm* kv_form_find(const char* v) {
    if (!v || !*v) return &KV_DEFAULT;
    if (!strcmp(v, "fp8")) v = "8";
    char* e = nullptr;
    const long b = strtol(v, &e, 10);
    for (const KvForm& f : KV_FORMS)
        if (!strcmp(v, f.name) || (*e == 0 && b == f.bits)) return &f;
    return nullptr;
}

// bytes of a token of the pool on a card with `heads` of the NKV K/V heads (exchange_plan.h tp_kv_heads: the most of any card): the 8 full-attention applications in the form, and the drafter's global layer (E4M3, fp32 scale; every card has all of it)
inline size_t kv_token_bytes(const KvForm& f, int heads) { return (size_t)8 * heads * f.row() + 2 * (size_t)NKV * (HD + 4); }
// INK_POOL: rows of the pool ("65536"), or what it may take of every card in GiB ("5.5G"), which counts with the bytes of the form; 0: what fits
inline int kv_pool_rows(const char* v, const KvForm& f, int heads) {
    if (!v || !*v) return 0;
    char* e = nullptr;
    const double x = strtod(v, &e);
    const bool gib = *e == 'G' || *e == 'g';
    const double rows = gib ? floor(x * 1073741824. / (double)kv_token_bytes(f, heads) / 1024.) * 1024. : x;
    return x > 0 ? (int)fmin(fmax(rows, gib ? 1024. : 0.), 2147482624.) : 0;
}
// what a start gets: the form that runs (`no`: why the asked one cannot, then BF16) and the rows of INK_POOL. One function, because an amount in GiB counts with the bytes
// of the form that runs, not with those of the asked one
struct KvStart {
    KvForm form;
    int rows;
};
inline KvStart kv_start(const KvForm& asked, const char* no, const char* pool, int heads) {
    const KvForm& f = no ? KV_FORMS[KvBf16::ID] : asked;
    return KvStart{f, kv_pool_rows(pool, f, heads)};
}

// ---- layout and rotation
template <class F>
struct KvPos {   // where value d of a row lies
    static KV_HD constexpr int unit(int d) { return d / (8 * F::PW); }
    static KV_HD constexpr int elem(int d) { return unit(d) * 8 + d % 8; }   // 16-bit element of the row
    static KV_HD constexpr int shift(int d) { return (d / 8 % F::PW) * F::BITS; }
    static KV_HD constexpr int group(int d) { return d / (HD / F::GROUPS); }
};
constexpr float KV_ROT = 0.08838834764831845f;   // 1 / sqrt(HD)
KV_HD float kv_sign(int d) { return ((unsigned)(d + 1) * 2654435761u) >> 31 ? -1.f : 1.f; }

// ---- host reference of the packed forms (unit tests, tools): the kernels' arithmetic, value for value but for the
// order of the sums in the rotation and in the clip choice
inline float kv_half_round(float x) {   // nearest fp16 (ties to even), saturating
    if (!(x > 0.f)) return 0.f;
    if (x >= 65504.f) return 65504.f;
    int e = 0;
    frexpf(x, &e);
    const float u = ldexpf(1.f, (e < -13 ? -13 : e) - 11);
    return rintf(x / u) * u;
}
inline uint16_t kv_half_bits(float x) {   // of a value kv_half_round returned
    if (x <= 0.f) return 0;
    int e = 0;
    frexpf(x, &e);
    if (e < -13) return (uint16_t)rintf(ldexpf(x, 24));
    return (uint16_t)(((e + 14) << 10) + (int)rintf(ldexpf(x, 11 - e)) - 1024);
}
inline float kv_half_value(uint16_t h) {
    const int e = h >> 10 & 31, m = h & 1023;
    return e ? ldexpf((float)(1024 + m), e - 25) : ldexpf((float)m, -24);
}
inline void kv_rotate_host(float* x, bool back) {
    if (!back)
        for (int d = 0; d < HD; d++) x[d] *= kv_sign(d);
    for (int b = 1; b < HD; b <<= 1)
        for (int d = 0; d < HD; d++)
            if (!(d & b)) {
                const float a = x[d], c = x[d | b];
                x[d] = a + c;
                x[d | b] = a - c;
            }
    for (int d = 0; d < HD; d++) x[d] *= KV_ROT * (back ? kv_sign(d) : 1.f);
}
template <class F>
inline void kv_pack_host(const float* x, uint8_t* codes, uint8_t* scales, int isV) {
    float y[HD];
    memcpy(y, x, sizeof y);
    kv_rotate_host(y, false);
    uint16_t e16[F::CB / 2] = {};
    constexpr int GD = HD / F::GROUPS;
    for (int g = 0; g < F::GROUPS; g++) {
        float am = 0.f, best = INFINITY, s = 0.f;
        for (int d = g * GD; d < (g + 1) * GD; d++) am = fmaxf(am, fabsf(y[d]));
        for (int c = 0; c < F::CLIPS; c++) {
            const float t = kv_half_round(am * (1.f - 0.1f * c) / F::TOP);
            float er = 0.f;
            for (int d = g * GD; d < (g + 1) * GD; d++) {
                const float v = F::level(F::code(y[d], t)) * t - y[d];
                er += v * v;
            }
            if (er < best) best = er, s = t;
        }
        for (int d = g * GD; d < (g + 1) * GD; d++) e16[KvPos<F>::elem(d)] |= (uint16_t)(F::code(y[d], s) << KvPos<F>::shift(d));
        const uint16_t h = kv_half_bits(s);
        memcpy(scales + 2 * (isV * F::GROUPS + g), &h, 2);
    }
    memcpy(codes, e16, F::CB);
}
template <class F>
inline void kv_unpack_host(const uint8_t* codes, const uint8_t* scales, int isV, float* x) {
    for (int d = 0; d < HD; d++) {
        uint16_t e, h;
        memcpy(&e, codes + 2 * KvPos<F>::elem(d), 2);
        memcpy(&h, scales + 2 * (isV * F::GROUPS + KvPos<F>::group(d)), 2);
        x[d] = F::level(e >> KvPos<F>::shift(d) & ((1 << F::BITS) - 1)) * kv_half_value(h);
    }
    kv_rotate_host(x, true);
}

#ifdef __CUDACC__
// ---- device: a block of HD threads owns a row, thread d has value d; every call is block-uniform
template <int N>
__device__ __forceinline__ void kv_fwht(float (&v)[N], int d, float (*xs)[HD]) {   // N rows at once; xs [N][HD] shared
#pragma unroll
    for (int b = 1; b < 32; b <<= 1)
#pragma unroll
        for (int i = 0; i < N; i++) {
            const float o = __shfl_xor_sync(0xffffffffu, v[i], b);
            v[i] = (d & b) ? o - v[i] : v[i] + o;
        }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < N; i++) xs[i][d] = v[i];
    __syncthreads();
    const int l = d & 31;
    const bool h0 = d & 32, h1 = d & 64;
#pragma unroll
    for (int i = 0; i < N; i++) {   // warps 0..3: the last two stages at once
        const float a = xs[i][l], b = xs[i][l + 32], c = xs[i][l + 64], e = xs[i][l + 96];
        const float p = h0 ? a - b : a + b, q = h0 ? c - e : c + e;
        v[i] = (h1 ? p - q : p + q) * KV_ROT;
    }
}
__device__ __forceinline__ float kv_rotate(float x, int d, float (*xs)[HD]) {
    float v[1] = {x * kv_sign(d)};
    kv_fwht<1>(v, d, xs);
    return v[0];
}
template <int N>
__device__ __forceinline__ void kv_unrotate(float (&v)[N], int d, float (*xs)[HD]) {
    kv_fwht<N>(v, d, xs);
#pragma unroll
    for (int i = 0; i < N; i++) v[i] *= kv_sign(d);
}
// writes value x of thread d as part of cache row `row` (counted in rows of the plane): codes, and the group's scale
template <class F>
__device__ __forceinline__ void kv_put(float x, int d, void* codes, void* scales, size_t row, int isV, float (*xs)[HD]) {
    static_assert(F::PACKED && (F::GROUPS == 1 || F::GROUPS == 4), "a group is the block or a warp");
    static_assert(F::CLIPS == 1 || F::GROUPS == 4, "the clip choice sums over a warp");
    if (!isfinite(x)) x = 0.f;   // (through the rotation one such value would reach the whole row)
    x = kv_rotate(x, d, xs);
    float am = fabsf(x);
#pragma unroll
    for (int o = 16; o; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
    if (F::GROUPS == 1) {
        __syncthreads();
        if ((d & 31) == 0) xs[0][d >> 5] = am;
        __syncthreads();
        am = fmaxf(fmaxf(xs[0][0], xs[0][1]), fmaxf(xs[0][2], xs[0][3]));
    }
    __half sh = __float2half(0.f);
    float best = INFINITY;
    int code = 0;
#pragma unroll
    for (int c = 0; c < F::CLIPS; c++) {
        const __half hc = __float2half_rn(fminf(am * (1.f - 0.1f * c) / F::TOP, 65504.f));
        const float s = __half2float(hc);
        const int n = F::code(x, s);
        float er = 0.f;
        if (F::CLIPS > 1) {
            er = F::level(n) * s - x;
            er = er * er;
#pragma unroll
            for (int o = 16; o; o >>= 1) er += __shfl_xor_sync(0xffffffffu, er, o);
        }
        if (er < best) best = er, sh = hc, code = n;
    }
    uint32_t w = (uint32_t)code << KvPos<F>::shift(d);
#pragma unroll
    for (int o = 8; o < 8 * F::PW; o <<= 1) w |= __shfl_xor_sync(0xffffffffu, w, o);   // the half-steps of a unit
    if (d % (8 * F::PW) < 8) ((uint16_t*)((uint8_t*)codes + row * F::CB))[KvPos<F>::elem(d)] = (uint16_t)w;
    if (d % (HD / F::GROUPS) == 0) ((__half*)((uint8_t*)scales + row * F::SCB))[isV * F::GROUPS + KvPos<F>::group(d)] = sh;
}
#endif

}  // namespace ink
