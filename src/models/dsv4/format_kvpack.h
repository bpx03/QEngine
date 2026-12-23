#pragma once
// DSV4: the packed 4-bit rows of the compressed K/V pool (DSV4_KV_PACKED=1, opt-in). k_q_fp4 already rounds a row to
// e2m1 x scale and stores the product as bf16; a packed row holds code and scale and gives back the same bf16 bits.
//   K/V row    512 codes (256 B) + 32 E4M3 scales, one per 16 dims                       = KVPK_RB 288 B (bf16: 1,024)
//   index key  128 codes  (64 B) +  4 power-of-two scales (exponent + 127), one per 32   = IKP_RB   68 B (bf16:   256)
// A code is the index into {0, .5, 1, 1.5, 2, 3, 4, 6}, bit 3 the sign; the even dim sits in the low nibble. Loads are
// whole words: a K/V row starts at a multiple of 32 B, an index key at a multiple of 4 B.
// Host and device: tests/dsv4_kvpack_unit.cpp runs these functions on the CPU.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <vector_functions.h>

#include <cmath>
#include <cstdint>
#include <cstring>

#include "engine.h"

namespace dsv4 {
static_assert(KVPK_RB == HD / 2 + HD / 16 && IKP_RB == IDIM / 2 + IDIM / 32, "packed row sizes");

#define QE_HDI __host__ __device__ __forceinline__
QE_HDI float kvpk_f32(uint32_t u) {
    float f;
    memcpy(&f, &u, 4);
    return f;
}
QE_HDI uint32_t kvpk_u32(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    return u;
}
QE_HDI uint32_t kvpk_perm(uint32_t x, uint32_t y, uint32_t s) {   // 4 bytes picked from {y, x} (PRMT)
#ifdef __CUDA_ARCH__
    return __byte_perm(x, y, s);
#else
    const uint64_t v = (uint64_t)y << 32 | x;
    uint32_t r = 0;
    for (int i = 0; i < 4; i++) r |= (uint32_t)(v >> (s >> 4 * i & 7) * 8 & 255) << 8 * i;
    return r;
#endif
}
// ---- write: the code of q = v / scale in [-6, 6] whose magnitude rounds to m (rne_fp4_mag). The sign is q's, also when
// m is 0: the bf16 row holds -0 there
QE_HDI int e2m1_code(float q, float m) {
    const int i = m < 2.f ? (int)(m * 2.f) : m < 4.f ? 2 + (int)m : m < 6.f ? 6 : 7;
    return i | (q < 0.f ? 8 : 0);
}
QE_HDI uint8_t ikpk_scale(float s) {   // a normal power of two -> exponent + 127
    const uint32_t e = kvpk_u32(s) >> 23;
    return (uint8_t)(e < 1 ? 1 : e > 254 ? 254 : e);
}
// ---- read
QE_HDI float kvpk_e4m3(uint32_t b) {   // a stored scale: 1 (2^-9) .. 126 (448), never negative; below 8 subnormal
    return b >= 8u ? kvpk_f32((b << 20) + 0x3C000000u) : (float)(int)b * 0.001953125f;
}
QE_HDI float ikpk_e8m0(uint32_t b) { return kvpk_f32((b & 255u) << 23); }
// the codes in the low 16 bits of c x sc, exact: the two bytes of each bf16 magnitude come from 8-entry tables
QE_HDI void e2m1_x4(uint32_t c, float sc, float* o) {
    const uint32_t i = c & 0x7777u;
    const uint32_t lo = kvpk_perm(0xC0800000u, 0xC0804000u, i), hi = kvpk_perm(0x3F3F3F00u, 0x40404040u, i);
    const uint32_t a = kvpk_perm(lo, hi, 0x5140u), b = kvpk_perm(lo, hi, 0x7362u);
    o[0] = kvpk_f32((a << 16) | ((c & 0x0008u) << 28)) * sc;
    o[1] = kvpk_f32((a & 0xffff0000u) | ((c & 0x0080u) << 24)) * sc;
    o[2] = kvpk_f32((b << 16) | ((c & 0x0800u) << 20)) * sc;
    o[3] = kvpk_f32((b & 0xffff0000u) | ((c & 0x8000u) << 16)) * sc;
}
QE_HDI uint4 e2m1_bf16x8(uint32_t c, float sc) {   // 8 dims as bf16 (the product has at most 6 significant bits: its high half)
    float f[8];
    e2m1_x4(c, sc, f);
    e2m1_x4(c >> 16, sc, f + 4);
    return make_uint4(kvpk_perm(kvpk_u32(f[0]), kvpk_u32(f[1]), 0x7632u), kvpk_perm(kvpk_u32(f[2]), kvpk_u32(f[3]), 0x7632u),
                      kvpk_perm(kvpk_u32(f[4]), kvpk_u32(f[5]), 0x7632u), kvpk_perm(kvpk_u32(f[6]), kvpk_u32(f[7]), 0x7632u));
}
QE_HDI uint4 e2m1_fp16x8(uint32_t c, float sc) {   // 8 dims as fp16, rounded as the prefill kernels round a bf16 row
    float f[8];
    e2m1_x4(c, sc, f);
    e2m1_x4(c >> 16, sc, f + 4);
    __half2 h[4] = {__floats2half2_rn(f[0], f[1]), __floats2half2_rn(f[2], f[3]), __floats2half2_rn(f[4], f[5]),
                    __floats2half2_rn(f[6], f[7])};
    uint4 o;
    memcpy(&o, h, 16);
    return o;
}
// dims [64 part, + 64) of a packed K/V row as bf16 (one decode thread's share of a key)
QE_HDI void kvpk_load64(const uint8_t* row, int part, uint4* o) {
    const uint4* c = (const uint4*)(row + part * 32);
    const uint4 c0 = c[0], c1 = c[1];
    const uint32_t sb = *(const uint32_t*)(row + HD / 2 + part * 4);
    const float s0 = kvpk_e4m3(sb & 255u), s1 = kvpk_e4m3(sb >> 8 & 255u), s2 = kvpk_e4m3(sb >> 16 & 255u), s3 = kvpk_e4m3(sb >> 24);
    o[0] = e2m1_bf16x8(c0.x, s0), o[1] = e2m1_bf16x8(c0.y, s0), o[2] = e2m1_bf16x8(c0.z, s1), o[3] = e2m1_bf16x8(c0.w, s1);
    o[4] = e2m1_bf16x8(c1.x, s2), o[5] = e2m1_bf16x8(c1.y, s2), o[6] = e2m1_bf16x8(c1.z, s3), o[7] = e2m1_bf16x8(c1.w, s3);
}
// prefill: 32 dims of a packed K/V row in two steps, so that the load of the next tile's keys can run while this tile
// computes: raw bytes first (r[u] = {codes, scale byte} of dims [8 p[u], + 8)), values later
QE_HDI void kvpk_raw8(const uint8_t* row, int p, uint4* r) {
    r->x = *(const uint32_t*)(row + p * 4);
    r->y = row[HD / 2 + (p >> 1)];
}
QE_HDI uint4 kvpk_fp16x8(const uint4& r) { return e2m1_fp16x8(r.x, kvpk_e4m3(r.y)); }
QE_HDI void kvpk_load32_fp16(const uint8_t* row, int part, uint4* o) {   // dims [32 part, + 32), both steps at once
    const uint4 c = *(const uint4*)(row + part * 16);
    const uint32_t sb = *(const uint16_t*)(row + HD / 2 + part * 2);
    const float s0 = kvpk_e4m3(sb & 255u), s1 = kvpk_e4m3(sb >> 8);
    o[0] = e2m1_fp16x8(c.x, s0), o[1] = e2m1_fp16x8(c.y, s0), o[2] = e2m1_fp16x8(c.z, s1), o[3] = e2m1_fp16x8(c.w, s1);
}
// index keys
QE_HDI void ikpk_load4(const uint8_t* row, int p, float* o) {   // dims [4 p, + 4)
    e2m1_x4(*(const uint16_t*)(row + p * 2), ikpk_e8m0(row[IDIM / 2 + (p >> 3)]), o);
}
QE_HDI void ikpk_load128(const uint8_t* row, float* o) {   // the whole key
    const uint32_t *c = (const uint32_t*)row, sb = c[IDIM / 8];
#ifdef __CUDA_ARCH__
#pragma unroll
#endif
    for (int w = 0; w < IDIM / 8; w++) {
        const uint32_t v = c[w];
        const float sc = ikpk_e8m0(sb >> (w >> 2) * 8);
        e2m1_x4(v, sc, o + w * 8);
        e2m1_x4(v >> 16, sc, o + w * 8 + 4);
    }
}
#undef QE_HDI
}  // namespace dsv4
