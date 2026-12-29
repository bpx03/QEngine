// K/V rows of 4 bits in registers (kv_form.h: layout, levels, scales): unpack for the scalar and for the tensor-core attention, pack for whoever writes a row. Piece of kernels_base.cuh.
// 4 bits in registers. Pair k (0 .. 3) of a word as two fp16 levels -7.5 .. 7.5: the code one bit up under 0x6000 is the fp16 value 512 + code, in steps of 0.5, so 519.5 is exact
DI unsigned k4_two(unsigned w, int k) {
    const unsigned x = ((k ? w >> (4 * k - 1) : w << 1) & 0x001e001eu) | 0x60006000u;
    const __half2 h = __hsub2(*(const __half2*)&x, __float2half2_rn(519.5f));
    return *(const unsigned*)&h;
}
DI float k4_16(unsigned w, int bit) { return __uint_as_float(((bit < 19 ? w << (19 - bit) : w >> (bit - 19)) & 0x00780000u) | 0x41800000u); }   // the code at `bit` as 16 + code
DI float k4_tiny(unsigned bytes, int i) { return __uint_as_float((i < 3 ? bytes << (20 - 8 * i) : bytes >> 4) & 0x0ff00000u); }   // scale byte i of a word, times 2^-112
// A warp writes half h of the K (v 0) or V (1) values of a row: lane l has the values 4 l .. 4 l + 3, eight lanes a group
DI void k4_put(const float (&x)[4], int lane, int h, int v, char* row) {
    float am = 0.f, best = 3e38f;
#pragma unroll
    for (int i = 0; i < 4; i++) am = fmaxf(am, fabsf(x[i]));
    am = wmax(am, 8);
    unsigned code = 0u, sb = 0u;
#pragma unroll
    for (int c = 0; c < K4_CLIPS; c++) {
        const unsigned b = k4_scale(am * ((1.f - 0.1f * c) / K4_TOP));
        const float s = k4_value(b), inv = s > 0.f ? 1.f / s : 0.f;
        float er = 0.f;
        unsigned w = 0u;
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const int n = k4_code(x[i], inv);
            const float z = ((float)n - 7.5f) * s - x[i];
            er += z * z, w |= (unsigned)n << k4_bit(i);
        }
        er = wsum(er, 8);
        if (er < best) best = er, code = w, sb = b;
    }
    code <<= lane & 8, code |= __shfl_xor_sync(0xffffffffu, code, 8);       // a word holds two groups
    if (!(lane & 8)) ((unsigned*)(row + v * 128))[(lane & 7) * 4 + h * 2 + (lane >> 4)] = code;
    sb <<= (lane >> 3) * 8, sb |= __shfl_xor_sync(0xffffffffu, sb, 8), sb |= __shfl_xor_sync(0xffffffffu, sb, 16);
    if (lane == 0) ((unsigned*)(row + K4_SC))[h * 2 + v] = sb;
}
static_assert(k4_word(32 * 3 + 4 * 5) == 5 * 4 + 1 && k4_bit(32 * 3 + 2) == 12 && k4_bit(1) == 16, "k4_put: the places of a lane's values");
