// Number formats of the weights and activations, in registers. Piece of kernels.cuh.
DI float lo(unsigned p) { return __uint_as_float(p << 16); }
DI float hi(unsigned p) { return __uint_as_float(p & 0xffff0000u); }
DI bf16 f2b(float v) { return (bf16)((__float_as_uint(v) + 0x8000u) >> 16); }
DI uint4 ldcs(const void* p) { return __ldcs((const uint4*)p); }
DI float wsum(float v, int g = 32) {
#pragma unroll
    for (int o = 16; o; o >>= 1)
        if (o < g) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
DI float wmax(float v, int g = 32) {
#pragma unroll
    for (int o = 16; o; o >>= 1)
        if (o < g) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

// ---- weights. The decoded value is the real one times a constant that the block scale takes back:
// E4M3 as fp32 bits = value * 2^-120 (subnormals exact: fp32 denormals are kept), INT8 as the mantissa of
// 1.m = 1.5 + b / 256 (the 1.5 * sum(x) is subtracted per block).
DI float dec8(unsigned w, int k) { return __int_as_float(((int)(w << (24 - 8 * k)) >> 4) & 0x87f00000); }
DI float deci(unsigned u, int k) {
    const unsigned s = k == 0 ? u << 15 : k == 1 ? u << 7 : k == 2 ? u >> 1 : u >> 9;
    return __uint_as_float((s & 0x007f8000u) | 0x3f800000u);
}
DI float e8(unsigned s, int add) { return __uint_as_float((s + add) << 23); }   // E8M0 byte s: 2^(s - 127 + add)

// ---- dynamic block FP8 of activations: one power-of-two scale per block, the smallest with max|x| / scale <= 448.
// An E4M3 value is x rounded to 4 significant bits, or to the grid scale * 2^-9 where that is coarser (subnormals, below
// scale * 2^-6). fpe does both in a row: exact for normals, but a subnormal is rounded twice and can land one grid step off
// (0.9 % of random values, at most 8.7e-6 of the block maximum). Kept: an exact one costs a compare and a select per value in every
// FP8 GEMV. enc8 (K, V, index keys) is exact in both ranges.
DI float r4(float v) {   // 4 significant bits, ties to even
    unsigned u = __float_as_uint(v);
    u += 0x7ffffu + ((u >> 20) & 1u);
    return __uint_as_float(u & 0xfff00000u);
}
DI float fp8_scale(float m) {   // 448 = 1.75 * 2^8: exact on the bits
    return m < 1e-30f ? 0.f : __uint_as_float(((__float_as_uint(m) + 0x1fffffu) & 0x7f800000u) - (8u << 23));
}
DI float fp8_grid(float m) { return fp8_scale(m) * 24576.f; }   // adding and subtracting 1.5 * 2^14 * scale rounds to the grid
DI float fpe(float v, float grid) { return (r4(v) + grid) - grid; }
DI unsigned enc8(float t) {   // |t| <= 448, already divided by the scale -> E4M3 code, ties to even
    const unsigned u = __float_as_uint(t), s = (u >> 24) & 0x80u;
    const float a = fabsf(t);
    if (a < 0.015625f) return s | (unsigned)__float2int_rn(a * 512.f);
    return s | (((__float_as_uint(r4(a)) >> 20) - (120u << 3)) & 0x7fu);
}

// ---- tensor-core fragments. Values are stored in mma fragment order with their bits placed so that one fp16 pair
// costs 1-4 integer ops; the loader's permutation is lossless and the bytes are the same.
// fp16 pair values: E4M3 = value * 2^-8, E2M1 = value * 2^-14 (subnormals exact), INT8 = 1.5 + b / 256.
DI void mma(float (&c)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
DI void mma_bf(float (&c)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
DI void pair8(unsigned w, unsigned& a, unsigned& b) {   // half: v0 at bits 15, 13..7; v1 at 14, 6..0
    a = w & 0xBF80BF80u;
    b = ((w << 1) & 0x80008000u) | ((w << 7) & 0x3F803F80u);
}
DI void pairi(unsigned w, unsigned& a, unsigned& b) {   // offset-binary bytes: even, odd
    a = ((w << 2) & 0x03FC03FCu) | 0x3C003C00u;
    b = ((w >> 6) & 0x03FC03FCu) | 0x3C003C00u;
}
DI void pair4(unsigned w, unsigned (&a)[4]) {   // half: c0 at 15, 11..9; c1 at 12, 8..6; c2 at 14, 5..3; c3 at 13, 2..0
    a[0] = w & 0x8E008E00u;
    a[1] = (w << 3) & 0x8E008E00u;
    a[2] = ((w << 1) & 0x80008000u) | ((w << 6) & 0x0E000E00u);
    a[3] = ((w << 2) & 0x80008000u) | ((w << 9) & 0x0E000E00u);
}
// Layouts. Fragment order: tiles of 16 rows; a chunk is 8 blocks of 32 values, its scales follow it. Row order
// (INT8): tiles of 4 rows, then 4 bf16 steps per group; bf16 rows are plain row-major.
HD constexpr int tc_blk(int f) { return f == F4 ? 256 : f == BF ? 1024 : 512; }
HD constexpr int tc_sc(int f) { return f == I8 ? 64 : f == BF ? 0 : 128; }
HD constexpr int tc_tile(int fmt, int nb) { return nb * tc_blk(fmt) + (nb + 7) / 8 * tc_sc(fmt); }
HD constexpr int row_tile(int fmt, int nb) { return 4 * nb * (fmt == BF ? 64 : 32) + (fmt == I8 ? nb / 4 * 8 : 0); }
