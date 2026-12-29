// The K/V rows of Muse Glimmer 1.5 in every format of ../kv_form.h: how a row is written into its tile (kv_pack), and how a tile is read, as INT8 with one scale a row (T8 as
// it lies in memory, t4_load_* / t4_store_* for 4 bits) or as fp16 (wide_load). A new format: its entry in kv_form.h and its branches here.
#pragma once
#include "../attention_plan.h"
#include "format.cuh"

namespace gl {

// pairs of fp16 values in a register
DI uint32_t hu(__half2 v) { return *reinterpret_cast<const uint32_t*>(&v); }
DI __half2 uh(uint32_t v) { return *reinterpret_cast<const __half2*>(&v); }
template <int N> DI float shmax(float v, int from = 1) { for (int o = from; o < N; o <<= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o)); return v; }
template <int N> DI float shadd(float v) { for (int o = 1; o < N; o <<= 1) v += __shfl_xor_sync(0xffffffffu, v, o); return v; }
DI float up5(float m) {                                      // rounded up to 5 significant bits: a product with MAGIC is exact
    return __uint_as_float((__float_as_uint(fmaxf(m, 1e-30f)) + 0x0007ffffu) & 0xfff80000u);
}
DI float half_r(float x) { return __half2float(__float2half_rn(x)); }
constexpr int T8_K = 16384, T8_V = 16896;                 // the scales in a tile T8
DI __half v_scale(float s) { return __float2half_rn(s * 256.f); }

// ---- write: a row's 128 values, lane i has dims 2 i, 2 i + 1, 64 + 2 i, 65 + 2 i; am: the largest absolute value of the row. tile(): the
// row's tile. (Called where the compiler had the address before this was a function of its own: the default's kernels are the same instructions as then)
struct LaneAt { int lane, d0, G, b, t, e; };                  // d0 = 2 lane = 32 G + 16 b + 4 t + e
template <int F, class Tile> DI void kv_pack(Tile tile, bool isv, int key, const float (&f)[4], float am, const LaneAt& at) {
    const auto& [lane, d0, G, b, t, e] = at;
    if (F == KV_BF16) {
        char* const o = tile();
        const __nv_bfloat162 x = __floats2bfloat162_rn(f[0], f[1]), y = __floats2bfloat162_rn(f[2], f[3]);
        const uint32_t u = *reinterpret_cast<const uint32_t*>(&x), v = *reinterpret_cast<const uint32_t*>(&y);
        if (!isv) *reinterpret_cast<uint32_t*>(o + k16_at(key, d0)) = u, *reinterpret_cast<uint32_t*>(o + k16_at(key, d0 + 64)) = v;
        else {
            uint16_t* const w = reinterpret_cast<uint16_t*>(o + T16_B / 2 + v16_at(key, d0));
            constexpr int NEXT = (v16_at(0, 1) - v16_at(0, 0)) / 2, FAR = (v16_at(0, 64) - v16_at(0, 0)) / 2;
            w[0] = (uint16_t)u, w[NEXT] = (uint16_t)(u >> 16), w[FAR] = (uint16_t)v, w[FAR + NEXT] = (uint16_t)(v >> 16);
        }
        return;
    }
    if (F == KV_I8) {
        const float s = up5(fmaxf(am * (1.f / 127.f), isv ? 0x1p-14f : 0.f)), inv = 1.f / s;
        char* o = tile();
        const int c0 = a8(f[0], inv), c1 = a8(f[1], inv), c2 = a8(f[2], inv), c3 = a8(f[3], inv);
        if (!isv) {
            char* w = o + key * HD + t * 16 + (G & 1) * 8 + b * 4 + e;   // G = 0, 1; the second pair of values: G + 2
            *reinterpret_cast<uint16_t*>(w + (key & 1) * 64) = (uint16_t)bytes4(c0, c1, 0, 0);
            *reinterpret_cast<uint16_t*>(w + (~key & 1) * 64) = (uint16_t)bytes4(c2, c3, 0, 0);
        } else {
            char* w = o + 8192 + (d0 * 4 + ((key >> 1) & 3)) * 16 + (key >> 4) * 4 + ((key >> 3) & 1) * 2 + (key & 1);
            w[0] = (char)c0, w[64] = (char)c1, w[4096] = (char)c2, w[4096 + 64] = (char)c3;
        }
        if (lane == 0) {
            if (isv) reinterpret_cast<__half*>(o + T8_V)[rec_at(key)] = v_scale(s);
            else reinterpret_cast<float2*>(o + T8_K)[key] = make_float2(s, -MAGIC * s);
        }
        return;
    }
    // the published 4-bit format: groups of 32 dims = lanes 0..15 / 16..31, two groups per lane
    float s[2], of[2], big = 0.f;
    uint32_t w[2];
#pragma unroll
    for (int i = 0; i < 2; i++) {
        const float u = f[2 * i], v = f[2 * i + 1], hi = shmax<16>(fmaxf(u, v)), lo = -shmax<16>(-fminf(u, v));
        const float span = hi - lo > 0.f ? hi - lo : fabsf(hi);
        s[i] = half_r(fmaxf(__fdiv_rn(span, 15.f), 0x1p-24f)), of[i] = half_r(__fdiv_rn(lo, s[i]));
        const int cu = max(0, min(15, __float2int_rn(__fdiv_rn(u, s[i]) - of[i]))), cv = max(0, min(15, __float2int_rn(__fdiv_rn(v, s[i]) - of[i])));
        w[i] = cu | cv << 8;
        big = fmaxf(big, fmaxf(fabsf(of[i] * s[i]), fabsf((of[i] + 15.f) * s[i])));
    }
    const float S = up5(fmaxf(shmax<32>(big, 16) * (1.f / 127.f), isv ? 0x1p-14f : 0.f));
    char* o = tile();
#pragma unroll
    for (int i = 0; i < 2; i++) {
        const uint32_t both = w[i] | __shfl_xor_sync(0xffffffffu, w[i], 8) << 4;
        const int grp = G + 2 * i;
        if (!b) *reinterpret_cast<uint16_t*>(o + isv * 4096 + key * 64 + t * 16 + grp * 4 + e) = (uint16_t)both;
        if ((lane & 15) == 0) {
            if (F == KV_K4P) { reinterpret_cast<uint32_t*>(o + 8192 + isv * 1024)[key * 4 + grp] = hu(__floats2half2_rn(s[i], of[i])); continue; }   // scale, offset << 16: both are fp16 already
            const float z = 256.f / S;
            const uint32_t m = __float2int_rn(s[i] * z), c = __float2int_rn(of[i] * s[i] * z) + 128, sb = (__float_as_uint(S) >> 19) >> (3 * grp) & 7;
            reinterpret_cast<uint32_t*>(o + 8192 + isv * 1024)[key * 4 + grp] = m | sb << 13 | c << 16;
        }
    }
}

// ---- read as INT8. 4-bit to INT8, 16 shares of 32 lanes per tile. Shares 0..7 (u < 256): K of key u >> 2, word t; 8..15: V of 4 keys x 8 dims
struct Raw { uint4 a, b, c; };
// V of a widened tile lies as in T8, but the 16-byte places of a line of 128 bytes are swapped, by dims that differ between the lanes of a store: a lane
// stores one word of a place, so the 32 lanes of a store met in 2 of the 32 banks. Now each has a bank of its own, and a fragment still is four whole lines.
// quad: d * 4 + t of the keys, or fragment * 32 + lane
GL_HD constexpr int v_place(int quad) { return quad ^ ((quad >> 4 & 1) | (quad >> 7 & 3) << 1); }
// The same for a V fragment n of a lane, in bytes: one of four bases, then a constant step. (v_place at every fragment is four dependent instructions in front of its load)
GL_HD constexpr int v_base(int n, int lane) { return (lane ^ (lane >> 4 & 1)) * 16 ^ (n >> 2) << 5; }
constexpr bool v_bases_right() { for (int n = 0; n < 16; n++) for (int l = 0; l < 32; l++) if (v_place(n * 32 + l) * 16 != v_base(n, l) + n * 512) return false; return true; }
static_assert(v_bases_right(), "v_base");
struct VShare { int q, tk, t, G; };                           // word of a place, t of the keys, t and group of the dims
GL_HD constexpr VShare v_share(int u) { return {u & 3, u >> 5 & 3, (u >> 2 & 1) | (u >> 7 & 1) << 1, u >> 3 & 3}; }
DI Raw t4_load_k(const char* g, int u) {
    return {ld_stream(reinterpret_cast<const uint4*>(g) + u), ld_stream(reinterpret_cast<const uint4*>(g + 8192) + (u >> 2)), ld_stream(reinterpret_cast<const uint4*>(g + 9216) + (u >> 2))};
}
DI Raw t4_load_v(const char* g, int u) {
    const VShare s = v_share(u);
    const int k0 = s.q * 16 + s.tk * 2, c = s.t * 4 + s.G;    // keys k0 + {0, 1, 8, 9}
    const uint32_t *w = reinterpret_cast<const uint32_t*>(g + 4096) + k0 * 16 + c, *r = reinterpret_cast<const uint32_t*>(g + 9216) + k0 * 4 + (c & 3);
    return {make_uint4(w[0], w[16], w[128], w[144]), make_uint4(r[0], r[4], r[32], r[36]), make_uint4(0, 0, 0, 0)};
}
DI void widen(uint32_t w, uint32_t r, uint32_t (&o)[4]) {    // 8 codes -> INT8 in the high bytes of 16-bit halves: (e0, e2), (e1, e3) of the low nibbles, then of the high ones
    const uint32_t m = r & 0x1fffu, c = (uint32_t)((int)r >> 16) * 0x10001u;
    o[0] = (w & 0x000f000fu) * m + c, o[1] = (w >> 8 & 0x000f000fu) * m + c, o[2] = (w >> 4 & 0x000f000fu) * m + c, o[3] = (w >> 12 & 0x000f000fu) * m + c;
}
DI float rec_scale(uint4 r) {
    const uint32_t s = (r.x >> 13 & 7) | (r.y >> 13 & 7) << 3 | (r.z >> 13 & 7) << 6 | (r.w >> 13 & 7) << 9;
    return __uint_as_float(s << 19);
}
DI void t4_store_k(const Raw& v, char* sm, char* sk, char* sv, int u) {   // to K, its scales, the V scales of a tile
    const int key = u >> 2, t = u & 3;
    const uint32_t w[4] = {v.a.x, v.a.y, v.a.z, v.a.w}, r[4] = {v.b.x, v.b.y, v.b.z, v.b.w};
#pragma unroll
    for (int h = 0; h < 2; h++) {
        uint32_t p[4], q[4];
        widen(w[2 * h], r[2 * h], p), widen(w[2 * h + 1], r[2 * h + 1], q);
        *reinterpret_cast<uint4*>(sm + key * HD + (h ^ (key & 1)) * 64 + t * 16) =
            make_uint4(__byte_perm(p[0], p[1], 0x7351), __byte_perm(p[2], p[3], 0x7351), __byte_perm(q[0], q[1], 0x7351), __byte_perm(q[2], q[3], 0x7351));
    }
    if (t == 0) { const float s = rec_scale(v.b); reinterpret_cast<float2*>(sk)[key] = make_float2(s, -MAGIC * s); }
    if (t == 1) reinterpret_cast<__half*>(sv)[rec_at(key)] = v_scale(rec_scale(v.c));
}
DI void t4_store_v(const Raw& v, char* sm, int u) {           // to V of a tile
    const auto [q, tk, t, G] = v_share(u);
    uint32_t p[4][4];
    widen(v.a.x, v.b.x, p[0]), widen(v.a.y, v.b.y, p[1]), widen(v.a.z, v.b.z, p[2]), widen(v.a.w, v.b.w, p[3]);
#pragma unroll
    for (int i = 0; i < 4; i++) {                            // i & 1: dims e, e + 2 for e = i & 1; i >> 1: + 16
        const uint32_t lo = __byte_perm(p[0][i], p[1][i], 0x7351), hi = __byte_perm(p[2][i], p[3][i], 0x7351);   // dim e of two keys, dim e + 2 of both
        const int d = 32 * G + 16 * (i >> 1) + 4 * t + (i & 1);
        uint32_t* o = reinterpret_cast<uint32_t*>(sm + v_place(d * 4 + tk) * 16 + q * 4);   // (dim d + 2: the next line, the same place)
        o[0] = __byte_perm(lo, hi, 0x5410), o[32] = __byte_perm(lo, hi, 0x7632);
    }
}

// ---- read as fp16: thread tid of n brings its shares of a tile to d (shared memory), K then V, as in T16. Values of keys that are not there yet may be anything, also no
// number: they become finite ones, as their weight 0 x infinity would not be 0
DI __half2 fp16_pair(float a, float b) { return __floats2half2_rn(fmaxf(-65504.f, fminf(65504.f, a)), fmaxf(-65504.f, fminf(65504.f, b))); }
template <int F> DI void wide_load(const char* g, char* d, int tid, int n) {
    if (F == KV_BF16) {
#pragma unroll 1
        for (int i = tid; i < T16_B / 16; i += n) {
            const uint4 v = ld_stream(reinterpret_cast<const uint4*>(g) + i);
            const float2 a = b2(v.x), b = b2(v.y), c = b2(v.z), e = b2(v.w);
            reinterpret_cast<uint4*>(d)[i] = make_uint4(hu(fp16_pair(a.x, a.y)), hu(fp16_pair(b.x, b.y)), hu(fp16_pair(c.x, c.y)), hu(fp16_pair(e.x, e.y)));
        }
        return;
    }
    static_assert(F == KV_BF16 || F == KV_K4P, "a format that the wide attention reads");
#pragma unroll 1
    for (int i = tid; i < 512; i += n) {                     // 32 dims (four of every half group) of a key's K or V
        const int isv = i >> 8, key = i >> 2 & 63, t = i & 3;
        const uint4 w4 = ld_stream(reinterpret_cast<const uint4*>(g + isv * 4096) + key * 4 + t), r4 = ld_stream(reinterpret_cast<const uint4*>(g + 8192 + isv * 1024) + key);
        const uint32_t w[4] = {w4.x, w4.y, w4.z, w4.w}, r[4] = {r4.x, r4.y, r4.z, r4.w};
#pragma unroll
        for (int k = 0; k < 8; k++) {                        // group, half of it
            const uint32_t c = w[k >> 1] >> (k & 1) * 4;
            const float2 so = __half22float2(uh(r[k >> 1]));
            const int dim = k * 16 + t * 4;
            float x[4];
#pragma unroll
            for (int e = 0; e < 4; e++) x[e] = ((float)(c >> 8 * e & 15) + so.y) * so.x;
            const uint32_t a = hu(fp16_pair(x[0], x[1])), b = hu(fp16_pair(x[2], x[3]));
            if (!isv) { *reinterpret_cast<uint2*>(d + k16_at(key, dim)) = make_uint2(a, b); continue; }
            uint16_t* const o = reinterpret_cast<uint16_t*>(d + T16_B / 2 + v16_at(key, dim));
            constexpr int NEXT = (v16_at(0, 1) - v16_at(0, 0)) / 2;
#pragma unroll
            for (int e = 0; e < 4; e++) {                    // lanes of t = 2, 3 in another order than those of 0, 1: else they meet in a bank
                const int j = e ^ t >> 1;
                o[j * NEXT] = (uint16_t)((j & 2 ? b : a) >> (j & 1) * 16);
            }
        }
    }
}

}  // namespace gl
