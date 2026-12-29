// Loader kernels: checkpoint rows as uploaded -> the engine's weight layouts (kernels/format.cuh). Piece of kernels_base.cuh.
// Sources: MXFP4 codes (low nibble = even column) with E8M0 bytes; bf16 rows, for FP8 with the float scales of the
// checkpoint (powers of two): the vendor rounds w / scale to E4M3 at load, ties to even, clamped to 448. INT8 g128 is
// ours: step = max|w| / 127 rounded up to bf16.
struct PackP {
    const unsigned char *src, *sc; char* dst; bf16* gs;   // gs: INT8 steps [rows][nb / 4]
    int fmt, tc, rows, nb;         // rows per copy, blocks of 32 columns
    u64 rstr, sstr, cstr, scstr, dstr;   // bytes: source row, scale row, source copy, scale copy, destination copy
};
// Bytes in front of row `row` of a matrix (by rows, tc 0, or in fragment tiles, tc 1), and of its first `row` rows. bf16 rows lie one behind the other, so a piece of them may begin and end anywhere; the
// other layouts are cut at whole tiles only (row_whole). On 4 cards the decays of a card are 6 rows and the betas behind them begin at row 6: counted in tiles of 4 they went to row 4
constexpr bool row_whole(int fmt, int tc, int row) { return tc ? row % 16 == 0 : fmt == BF || row % 4 == 0; }
constexpr u64 row_at(int fmt, int tc, int nb, int row) { return tc ? (u64)(row / 16) * tc_tile(fmt, nb) : fmt == BF ? (u64)row * nb * 64 : (u64)(row / 4) * row_tile(fmt, nb); }
template <int = 0> __global__ void k_pack_steps(const PackP p) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x, ng = p.nb / 4;
    if (i >= p.rows * ng) return;
    const bf16* w = (const bf16*)(p.src + (size_t)(i / ng) * p.rstr) + i % ng * 128;
    float m = 0.f;
    for (int k = 0; k < 128; k++) m = fmaxf(m, fabsf(lo(w[k])));
    unsigned u = __float_as_uint(fmaxf(m, 1e-30f) / 127.f);
    p.gs[i] = (bf16)((u + 0xffffu) >> 16);
}
// The 4-bit head screen (tile: HT4, step_gemv.cuh) from bf16 rows. A block packs one tile, a thread one group of 128 values of one row:
// 16 levels at odd multiples of half a step, the step with the smallest squared error of 13 candidates. The row's number B makes
// B * |x| a bound of |exact - screened logit| for every x, both as computed in fp32 (u = 2^-24, |x|_1 <= sqrt(3072) |x|):
//   |error row| for the weights; 130 u * sqrt(3072) * largest scale for the screen's sums (terms up to 2 |x|, chains of 32 + 10);
//   24 u * |row| for the exact sum; 1e-4 relative for B itself, |x| and their product.
template <int = 0> __global__ void k_pack_head4(const bf16* src, char* dst, int rows) {
    __shared__ float er[4][24], ww[4][24], sm[4][24];
    const int u = threadIdx.x / 24, g = threadIdx.x % 24, r = blockIdx.x * 4 + u;
    if (threadIdx.x >= 96 || blockIdx.x * 4 >= rows) return;
    const bf16* w = src + (size_t)r * H + g * 128;
    float m = 0.f, best = 0.f, s = 0.f, n2 = 0.f;
    for (int i = 0; i < 128; i++) m = fmaxf(m, fabsf(lo(w[i]))), n2 += lo(w[i]) * lo(w[i]);
    m = fmaxf(m, 1e-20f);
    auto code = [&](float v, float st) { return (int)fminf(fmaxf(floorf(v / st) + 8.f, 0.f), 15.f); };
    for (int c = 0; c < 13; c++) {
        const float t = lo(f2b(m * (2.f - 0.1f * c))), st = t * 0.0625f;   // scale = 16 steps
        float e = 0.f;
        for (int i = 0; i < 128; i++) { const float v = lo(w[i]), d = v - (code(v, st) - 7.5f) * st; e += d * d; }
        if (c == 0 || e < best) best = e, s = t;
    }
    char* tp = dst + (size_t)blockIdx.x * HT4;
    for (int i = 0; i < 16; i++) {
        unsigned v = 0;
        for (int j = 0; j < 8; j++) v |= (unsigned)code(lo(w[8 * i + j]), s * 0.0625f) << (4 * j);
        ((unsigned*)(tp + u * (H / 2)))[g * 16 + i] = v;
    }
    ((bf16*)(tp + 2 * H))[g * 4 + u] = f2b(s);
    er[u][g] = best, ww[u][g] = n2, sm[u][g] = s;
    __syncthreads();
    if (g == 0) {
        float a = 0.f, b = 0.f, c = 0.f;
        for (int i = 0; i < 24; i++) a += er[u][i], b += ww[u][i], c = fmaxf(c, sm[u][i]);
        ((float*)(tp + 2 * H + 192))[u] = (sqrtf(a) + 130.f * 0x1p-24f * 55.43f * c + 24.f * 0x1p-24f * sqrtf(b)) * 1.0001f;
        ((float*)(tp + 2 * H + 208))[u] = 0.f;
    }
}
DI unsigned pack_val(const PackP& p, size_t c, int r, int col) {   // the stored code of one weight
    const unsigned char* s = p.src + c * p.cstr + (size_t)r * p.rstr;
    if (p.fmt == F4) return (s[col >> 1] >> (4 * (col & 1))) & 15u;
    const unsigned w = ((const bf16*)s)[col];
    if (p.fmt == BF) return w;
    if (p.fmt == F8) {
        const float sc = ((const float*)(p.sc + c * p.scstr + (size_t)r * p.sstr))[col >> 5];
        return enc8(fminf(fmaxf(lo(w) / sc, -448.f), 448.f));
    }
    const int q = __float2int_rn(lo(w) / lo(p.gs[r * (p.nb / 4) + (col >> 7)]));
    return (unsigned)(max(-127, min(127, q)) & 255);
}
DI unsigned pack_sc(const PackP& p, size_t c, int r, int b) {      // E8M0 byte
    if (b >= p.nb) return 0u;
    const unsigned char* s = p.sc + c * p.scstr + (size_t)r * p.sstr;
    return p.fmt == F4 ? s[b] : (__float_as_uint(((const float*)s)[b]) >> 23) & 255u;
}
template <int = 0> __global__ void k_pack(const PackP p, u64 words, int copies) {   // words of 4 bytes per copy
    const int nb = p.nb, tb = p.tc ? tc_tile(p.fmt, nb) : row_tile(p.fmt, nb), TR = p.tc ? 16 : 4;
    const u64 i0 = (u64)blockIdx.x * blockDim.x + threadIdx.x, c = i0 / words, i = i0 % words;
    if (c >= (u64)copies) return;
    if (p.tc == 2) {                                             // MXFP4 by column (step_gemv_col.cuh)
        const int pw = cpiece(F4) / 4, pc = (int)(i / pw), z = (int)(i % pw), r0 = pc / nb * 128, b = pc % nb;
        unsigned v = 0;
        if (z < 32) for (int j = 0; j < 4; j++) v |= pack_sc(p, c, r0 + crow(F4, 4 * z + j), b) << (8 * j);
        else {
            const int o = (z - 32) % 16, col = b * 32 + (z - 32) / 16;
            for (int j = 0; j < 8; j++) v |= pack_val(p, c, r0 + crow(F4, 8 * o + j), col) << (4 * j);
        }
        ((unsigned*)(p.dst + c * p.dstr))[i] = v;
        return;
    }
    const int tile = (int)(i / (tb / 4)), o = (int)(i % (tb / 4)), row0 = tile * TR;
    unsigned v = 0;
    if (!p.tc) {
        const int rw = nb * (p.fmt == BF ? 16 : 8);              // words per row
        if (o < 4 * rw) {
            const int r = row0 + o / rw, k = o % rw;
            if (p.fmt == BF) v = pack_val(p, c, r, 2 * k) | pack_val(p, c, r, 2 * k + 1) << 16;
            else for (int j = 0; j < 4; j++) v |= pack_val(p, c, r, 4 * k + j) << (8 * j);
        } else {                                                 // group: 4 steps, one per row
            const int z = o - 4 * rw;
            for (int j = 0; j < 2; j++) v |= (unsigned)p.gs[(row0 + (z & 1) * 2 + j) * (nb / 4) + (z >> 1)] << (16 * j);
        }
    } else {
        const int bw = tc_blk(p.fmt) / 4, cw = 8 * bw + tc_sc(p.fmt) / 4, ch = o / cw, z = o - ch * cw, left = min(nb - ch * 8, 8);
        if (z < left * bw) {
            const int bb = z / bw, y = z % bw, lw = bw / 32, lane = y / lw, wd = y % lw, col0 = (ch * 8 + bb) * 32;
            auto at = [&](int pr, int hf) { return pack_val(p, c, row0 + lane / 4 + 8 * (pr & 1), col0 + (pr >> 2) * 16 + 2 * (lane & 3) + hf + 8 * ((pr >> 1) & 1)); };
            if (p.fmt == F4) for (int j = 0; j < 8; j++) v |= at(wd | (j & 3) << 1, j >> 2) << (4 * j);   // format.cuh, tile4
            else for (int hf = 0; hf < 2; hf++) {
                unsigned h = 0;
                if (p.fmt == BF) h = at(wd, hf);
                else {
                    const unsigned a = at(wd * 2, hf), b = at(wd * 2 + 1, hf);
                    h = p.fmt == F8 ? (a >> 7) << 15 | (a & 127u) << 7 | (b >> 7) << 14 | (b & 127u) : (a ^ 128u) | (b ^ 128u) << 8;
                }
                v |= h << (16 * hf);
            }
        } else {
            const int y = z - left * bw;
            if (y >= tc_sc(p.fmt) / 4) return;
            if (p.fmt == I8) {
                const int g = ch * 2 + (y & 1);
                if (g < nb / 4) for (int j = 0; j < 2; j++) v |= (unsigned)p.gs[(row0 + (y >> 1) + 8 * j) * (nb / 4) + g] << (16 * j);
            } else for (int j = 0; j < 4; j++) v |= pack_sc(p, c, row0 + (y >> 2) + 8 * (j >> 1), ch * 8 + 2 * (y & 3) + (j & 1)) << (8 * j);
        }
    }
    ((unsigned*)(p.dst + c * p.dstr))[i] = v;
}
// FP8 fragment tiles -> by column (step_gemv_col.cuh); `halves` column halves of nb blocks, one below the other in the tiles. A thread per
// pair of rows r, r + 8
template <int = 0> __global__ void k_colpack8(const char* tiles, int rows, int nb, int halves, char* dst) {
    const u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x, one = cpiece(F8) / 2;
    const int NB = nb * halves;
    if (i >= one * NB * (rows / 128)) return;
    const int t = (int)(i / one), z = (int)(i % one), rg = t / NB, kb = t % NB, b = kb % nb, pc = z / 64, at = z % 64;   // pc 0: scales, then the columns
    const int g = at >> 3, r = rg * 128 + (at & 7) * 16 + g;
    const char* ch = tiles + ((u64)(kb / nb * rows + r) >> 4) * tc_tile(F8, nb) + (u64)(b >> 3) * (8 * 512 + 128);
    unsigned v;
    if (!pc) {
        const unsigned char* s = (const unsigned char*)ch + min(8, nb - (b & ~7)) * 512 + (g * 4 + ((b & 7) >> 1)) * 4 + (b & 1);
        v = s[0] | (unsigned)s[2] << 8;
    } else {
        const int c = pc - 1;
        v = ((const unsigned*)(ch + (b & 7) * 512))[(g * 4 + ((c & 7) >> 1)) * 4 + (c >> 3)] >> (16 * (c & 1));
    }
    ((unsigned short*)dst)[i] = (unsigned short)v;
}
