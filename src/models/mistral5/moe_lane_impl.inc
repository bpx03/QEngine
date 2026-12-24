// The vector forms of the CPU lane: piece of moe_lane.cpp, included twice inside a target pragma and a namespace: with M5_LANE_512 for AVX-512 (VNNI: products of bytes summed in
// int32; VBMI: tables of 64 and 128 bytes), without it for AVX2 with FMA. Same bits as the scalar form there (rule of moe_lane.h). No std:: templates in here: an inline function
// compiled for these instructions could be the copy that the rest of the program gets.
// w1: a lane of a tile's layout holds the codes of two rows side by side, 4 bytes a row and group of columns: the sums come out four (AVX2: two) rows at a time, in the order of
// Maps::s1row. AVX-512: two blocks of a tile are unpacked into registers (the block's shift goes into the table: code | shift << 4) and every token's products follow at once.
// AVX2: a tile is unpacked once (12 + the code's integer, unsigned), the 12 is taken off per token and the block's shift is applied to the sums of 8 products.
// w2: only columns with an input that is not zero, by slab; sixteen (AVX2: two) columns are woven so that one instruction multiplies a row's four (two) codes with a token's inputs.
// What costs here (Zen 4): about one 64-byte instruction a cycle, a store of 64 B more than two: sums stay in registers for one row, and are loaded and stored once per 16 products
// for more rows. From DRAM the lines decide: w1 is one stream, w2 six streams with gaps (a column's 768 codes lie in six pieces).
#ifdef M5_LANE_512
struct Tabs {
    alignas(64) u8 ix[4][64];                              // 64 latents of two blocks (order xl8) -> beside the low and the high nibbles of a lane's 16 code words, first block, second block
    alignas(64) u8 ish[8][64];                             // a chunk's 32 scale differences of four rows -> the code bytes of block b
    alignas(64) u8 tab1[64];                               // w1: code | shift << 4 -> 96 + its integer (unsigned for vpdpbusd; the 96 is taken off per token)
    alignas(64) int8_t tab2[128];                          // w2: code | d << 4 -> its integer
    alignas(64) u8 ide[64], ido[64];                       // even and odd bytes of 128
    alignas(32) u8 pat[32];
    uint16_t row2[LATS];                                   // row of w2 of a place in acc
    constexpr Tabs() : ix(), ish(), tab1(), tab2(), ide(), ido(), pat(), row2() {
        for (int j = 0; j < 64; j++) {
            const int d = j >> 2, t = (d >> 1) & 3, k = j & 3;
            ix[0][j] = (u8)((k >> 1) * 16 + t * 4 + (k & 1) * 2), ix[1][j] = (u8)(ix[0][j] + 1), ix[2][j] = (u8)(ix[0][j] + 32), ix[3][j] = (u8)(ix[0][j] + 33);
            for (int b = 0; b < 8; b++) ish[b][j] = (u8)((d >> 3) * 16 + (b >> 1) * 4 + (d & 1) * 2 + (b & 1));
            const int mg = M2[j & 7] << (j >> 4);
            tab1[j] = (u8)(96 + (j & 8 ? -mg : mg));
            ide[j] = (u8)(2 * j), ido[j] = (u8)(2 * j + 1);
        }
        for (int i = 0; i < 128; i++) { const int mg = (M2[i & 7] << 3) >> (i >> 4); tab2[i] = (int8_t)(i & 8 ? -mg : mg); }
        for (int i = 0; i < 32; i++) pat[i] = (u8)((i >> 4) * 2 + ((i >> 1) & 1));
        for (int s = 0; s < LATS; s++) {
            const int qi = s >> 4, jd = s & 15, b = (jd >> 2) * 16 + (qi & 3) * 4 + (jd & 3);
            row2[s] = (uint16_t)((qi >> 3) * 128 + MAPS.cpinv[2 * b + ((qi >> 2) & 1)]);
        }
    }
};
static constexpr Tabs TB;
// What the lane asks for ahead (measured on a Zen 4 with all 512 experts of a layer in DRAM; the machine was shared, the numbers are coarse). w1's codes are read in the order they lie in: a line
// PF1 bytes on for every line read, next to the CPU's own prefetch, which stops at every 4 KB page (asking for whole tiles at once was slower than nothing). The scale lines of a tile are read first
// and lie behind their codes: those of the tile PFS tiles on. w2: the lines of the column PF2 columns on in the list of columns with an input
constexpr int PF1 = 4096, PFS = 2, PF2 = 32;
static inline void move_row(int32_t* c, unsigned n) {      // a row's 768 sums to the next slab's unit
    n &= 63;
    if (n == 32) return;
    const __m128i k = _mm_cvtsi32_si128(n > 32 ? (int)n - 32 : 32 - (int)n);
    if (n > 32) for (int i = 0; i < LATS / 16; i++) _mm512_store_si512(c + 16 * i, _mm512_sra_epi32(_mm512_load_si512(c + 16 * i), k));
    else for (int i = 0; i < LATS / 16; i++) _mm512_store_si512(c + 16 * i, _mm512_sll_epi32(_mm512_load_si512(c + 16 * i), k));
}
static inline void move4(__m512i* a, unsigned n) {         // 64 rows' sums in registers to the next slab's unit
    n &= 63;
    if (n == 32) return;
    const __m128i k = _mm_cvtsi32_si128(n > 32 ? (int)n - 32 : 32 - (int)n);
    if (n > 32) for (int i = 0; i < 4; i++) a[i] = _mm512_sra_epi32(a[i], k);
    else for (int i = 0; i < 4; i++) a[i] = _mm512_sll_epi32(a[i], k);
}
static void p1(St& j, int s0, int s1, Scratch& sc) {
    const Job& job = *j.job;
    const int n = j.n;
    __m512i* X = (__m512i*)sc.need(0, (size_t)n * (NB1 / 2) * 64);   // the latents of two blocks, [pair of blocks][token]: a tile reads them in this order
    int32_t* S = (int32_t*)sc.need(1, (size_t)n * SLAB * sizeof(int32_t));
    __m512i* A = (__m512i*)sc.need(2, (size_t)n * 4 * 64);    // a tile's sums in the making: [token][rows g, g + 8, g + 1, g + 9 of g = 0, 2, 4, 6]
    __m512i* NEG = (__m512i*)sc.need(3, (size_t)n * 64);      // -96 x the sum of a lane's inputs
    const __m512i IX0 = _mm512_load_si512(TB.ix[0]), IX1 = _mm512_load_si512(TB.ix[1]), IX2 = _mm512_load_si512(TB.ix[2]), IX3 = _mm512_load_si512(TB.ix[3]);
    const __m512i TAB = _mm512_load_si512(TB.tab1), m4 = _mm512_set1_epi8(15), zero = _mm512_setzero_si512(), c96 = _mm512_set1_epi8(96);
    for (int t = 0; t < n; t++) {
        __m512i c = zero;
        for (int bp = 0; bp < NB1 / 2; bp++) {
            const __m512i v = _mm512_loadu_si512(job.rows[t].x8 + bp * 64);
            X[(size_t)bp * n + t] = v;
            c = _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(c, c96, _mm512_permutexvar_epi8(IX0, v)), c96, _mm512_permutexvar_epi8(IX1, v));
            c = _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(c, c96, _mm512_permutexvar_epi8(IX2, v)), c96, _mm512_permutexvar_epi8(IX3, v));
        }
        NEG[t] = _mm512_sub_epi32(zero, c);
    }
    const __m512 c06 = _mm512_set1_ps(0.6f), one = _mm512_set1_ps(1.f), C0 = _mm512_set1_ps(bfloat(0x3c80f082u)), C1 = _mm512_set1_ps(-0.052303962409496307373f),
                 C2 = _mm512_set1_ps(0.1331529766321182251f), C3 = _mm512_set1_ps(-0.33332768082618713379f), magic = _mm512_set1_ps(12582912.f);
    for (int p = s0; p < s1; p++) {
        unsigned wide = 0;
        for (int tile = 0; tile < SLAB / 16; tile++) {
            const u8* tp = job.w1 + (size_t)(p * (SLAB / 16) + tile) * W1_TILE;
            // the codes are read in the order they lie in: left to the CPU's own prefetch (a prefetch of whole tiles from here was slower). The scales lie behind their chunk's codes and are read first
            for (int ch = 0; ch < NB1 / 8; ch++) _mm_prefetch((const char*)tp + PFS * W1_TILE + ch * W1_CHUNK + 2048, _MM_HINT_T0), _mm_prefetch((const char*)tp + PFS * W1_TILE + ch * W1_CHUNK + 2048 + 64, _MM_HINT_T0);
            const int row = p * SLAB + tile * 16;
            __m512i ds[NB1 / 8][4];                        // block scale - row scale, << 4: a chunk's 32 bytes of four rows
            for (int g2 = 0; g2 < 4; g2++) {
                const int g = 2 * g2;
                const unsigned lo4 = job.lo1[row + g] | (unsigned)job.lo1[row + g + 8] << 8 | (unsigned)job.lo1[row + g + 1] << 16 | (unsigned)job.lo1[row + g + 9] << 24;
                const __m256i lv = _mm256_shuffle_epi8(_mm256_set1_epi32((int)lo4), _mm256_load_si256((const __m256i*)TB.pat));
                for (int ch = 0; ch < NB1 / 8; ch++) {
                    const __m256i d = _mm256_sub_epi8(_mm256_loadu_si256((const __m256i*)(tp + ch * W1_CHUNK + 2048 + g2 * 32)), lv);
                    wide |= _mm256_cmpgt_epu8_mask(d, _mm256_set1_epi8(3));
                    ds[ch][g2] = _mm512_zextsi256_si512(_mm256_and_si256(_mm256_slli_epi16(d, 4), _mm256_set1_epi8(0x30)));
                }
            }
            __m512i a1[4], b1[4];                          // one token: its sums stay in registers
            for (int g2 = 0; g2 < 4; g2++) a1[g2] = NEG[0], b1[g2] = zero;
            if (n > 1) for (int t = 0; t < n; t++) { const __m512i c = NEG[t]; __m512i* a = A + (size_t)t * 4; a[0] = c, a[1] = c, a[2] = c, a[3] = c; }
            // two blocks of the tile at a time: their integers stay in registers for every token
            for (int b = 0; b < NB1; b += 2) {
                const u8* cp = tp + (b >> 3) * W1_CHUNK + (b & 7) * 256;
                const __m512i I0 = _mm512_load_si512(TB.ish[b & 7]), I1 = _mm512_load_si512(TB.ish[(b & 7) + 1]);
                __m512i wl0[4], wh0[4], wl1[4], wh1[4];
                __m512i cd[8];                             // the codes in the order they lie in
                for (int i = 0; i < 8; i++) { cd[i] = _mm512_loadu_si512(cp + i * 64); _mm_prefetch((const char*)cp + i * 64 + PF1, _MM_HINT_T0); }
                if (j.fault == 1 && !(p | tile | b)) cd[0] = _mm512_xor_si512(cd[0], _mm512_maskz_set1_epi8(1, 1));
                for (int g2 = 0; g2 < 4; g2++) {
                    const __m512i c0 = cd[g2], c1 = cd[4 + g2];
                    const __m512i h0 = _mm512_permutexvar_epi8(I0, ds[b >> 3][g2]), h1 = _mm512_permutexvar_epi8(I1, ds[b >> 3][g2]);
                    wl0[g2] = _mm512_permutexvar_epi8(_mm512_ternarylogic_epi64(c0, m4, h0, 0xEA), TAB);      // code & 15 | shift << 4
                    wh0[g2] = _mm512_permutexvar_epi8(_mm512_ternarylogic_epi64(_mm512_srli_epi16(c0, 4), m4, h0, 0xEA), TAB);
                    wl1[g2] = _mm512_permutexvar_epi8(_mm512_ternarylogic_epi64(c1, m4, h1, 0xEA), TAB);
                    wh1[g2] = _mm512_permutexvar_epi8(_mm512_ternarylogic_epi64(_mm512_srli_epi16(c1, 4), m4, h1, 0xEA), TAB);
                }
                const __m512i* x = X + (size_t)(b >> 1) * n;
                if (n == 1) {
                    const __m512i xe0 = _mm512_permutexvar_epi8(IX0, x[0]), xo0 = _mm512_permutexvar_epi8(IX1, x[0]), xe1 = _mm512_permutexvar_epi8(IX2, x[0]), xo1 = _mm512_permutexvar_epi8(IX3, x[0]);
                    for (int g2 = 0; g2 < 4; g2++)
                        a1[g2] = _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(a1[g2], wl0[g2], xe0), wh0[g2], xo0), b1[g2] = _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(b1[g2], wl1[g2], xe1), wh1[g2], xo1);
                    continue;
                }
                for (int t = 0; t < n; t++) {
                    const __m512i v = x[t], xe0 = _mm512_permutexvar_epi8(IX0, v), xo0 = _mm512_permutexvar_epi8(IX1, v), xe1 = _mm512_permutexvar_epi8(IX2, v), xo1 = _mm512_permutexvar_epi8(IX3, v);
                    __m512i* a = A + (size_t)t * 4;
                    for (int g2 = 0; g2 < 4; g2++)
                        a[g2] = _mm512_add_epi32(_mm512_dpbusd_epi32(_mm512_dpbusd_epi32(a[g2], wl0[g2], xe0), wh0[g2], xo0), _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(zero, wl1[g2], xe1), wh1[g2], xo1));
                }
            }
            if (n == 1) for (int g2 = 0; g2 < 4; g2++) A[g2] = _mm512_add_epi32(a1[g2], b1[g2]);
            for (int t = 0; t < n; t++)
                for (int g2 = 0; g2 < 4; g2++) {
                    __m512i a = A[(size_t)t * 4 + g2];     // lanes: [row pair][group of columns][row]
                    a = _mm512_add_epi32(a, _mm512_shuffle_epi32(a, _MM_PERM_BADC));
                    const __m256i l = _mm512_castsi512_si256(a), h = _mm512_extracti64x4_epi64(a, 1);
                    _mm_storeu_si128((__m128i*)(S + (size_t)t * SLAB + (tile * 4 + g2) * 4),
                                     _mm_unpacklo_epi64(_mm_add_epi32(_mm256_castsi256_si128(l), _mm256_extracti128_si256(l, 1)), _mm_add_epi32(_mm256_castsi256_si128(h), _mm256_extracti128_si256(h, 1))));
                }
        }
        j.wide[p] = wide != 0;
        // the ending: fp32, the kernel's order of operations
        alignas(16) u8 lob[SLAB];
        for (int i = 0; i < SLAB; i++) lob[i] = job.lo1[p * SLAB + MAPS.s1row[i]];
        __m512 lof[SLAB / 16];
        for (int i = 0; i < SLAB / 16; i++) lof[i] = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_sub_epi32(_mm512_cvtepu8_epi32(_mm_load_si128((const __m128i*)(lob + 16 * i))), _mm512_set1_epi32(1)), 23));
        for (int t = 0; t < n; t++) {
            const Row& rw = job.rows[t];
            const int32_t* s = S + (size_t)t * SLAB;
            const __m512 fv = _mm512_set1_ps(rw.f);
            __m512 y[SLAB / 16], m = _mm512_setzero_ps();
            unsigned hi = 0;
            for (int i = 0; i < SLAB / 16; i++) {
                const __m512 v = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_loadu_si512(s + 16 * i)), _mm512_mul_ps(lof[i], fv));
                hi |= _mm512_cmp_ps_mask(v, c06, _CMP_GE_OQ);
                const __m512 x = _mm512_min_ps(_mm512_max_ps(v, _mm512_setzero_ps()), one), z = _mm512_mul_ps(x, x);
                const __m512 q = _mm512_fmadd_ps(_mm512_fmadd_ps(_mm512_fmadd_ps(z, C0, C1), z, C2), z, C3), th = _mm512_fmadd_ps(x, _mm512_mul_ps(q, z), x);
                y[i] = _mm512_mul_ps(th, th), m = _mm512_max_ps(m, y[i]);
            }
            const float wq = rw.ew * 256.f;
            const unsigned e = slab_e(_mm512_reduce_max_ps(m), wq);
            j.hi[t * NSLAB + p] = hi != 0, j.e[t * NSLAB + p] = (u8)e;
            const __m512 st = _mm512_set1_ps(e8(254u - e, 0)), wv = _mm512_set1_ps(wq);
            u8* a = j.a8 + (size_t)t * ROWS + p * SLAB;
            for (int i = 0; i < SLAB / 16; i++) _mm_storeu_si128((__m128i*)(a + 16 * i), _mm512_cvtepi32_epi8(_mm512_castps_si512(_mm512_fmadd_ps(_mm512_mul_ps(y[i], wv), st, magic))));
            if (job.tap && job.tap->s1) for (int i = 0; i < SLAB; i++) job.tap->s1[(size_t)t * ROWS + p * SLAB + MAPS.s1row[i]] = s[i];
        }
    }
}
// w2, 64 rows at a time: 128 rows' pieces lie side by side, one stream of memory, read once for the low and once for the high nibbles. In them slab by slab of columns, sixteen columns
// with an input at a time: a row's sums are loaded and stored once for sixteen products (a store of 64 B costs more than two products)
static void p3(St& j, int s0, int s1, Scratch& sc) {
    const Job& job = *j.job;
    const int n = j.n, nl = j.nlive, fb = fault_border(j), NS = s1 - s0, CW = SLAB + 16, GW = SLAB / 4 + 4;
    int* col = (int*)sc.need(0, (size_t)NS * CW * sizeof(int));              // [slab]: its columns with an input, in the lane's order (their blocks of 32 stay together); behind them -1
    uint32_t* aw = (uint32_t*)sc.need(1, (size_t)NS * GW * nl * sizeof(uint32_t));   // [slab][group of four columns][computed row]: the row's four inputs
    int* flat = (int*)sc.need(2, (size_t)NS * SLAB * sizeof(int));           // the same columns one after the other: what to ask for ahead
    int ng[NSLAB], fs[NSLAB], tot = 0;                     // groups of a slab, a multiple of 4; its first place in flat
    const __m512i T0 = _mm512_load_si512(TB.tab2), T1 = _mm512_load_si512(TB.tab2 + 64), m4 = _mm512_set1_epi8(15), zero = _mm512_setzero_si512(), three = _mm512_set1_epi8(3), seven = _mm512_set1_epi8(7);
    for (int p = s0; p < s1; p++) {
        __m512i o0 = zero, o1 = zero;
        for (int li = 0; li < nl; li++) {
            const u8* a = j.a8 + (size_t)j.live[li] * ROWS + p * SLAB;
            o0 = _mm512_or_si512(o0, _mm512_loadu_si512(a)), o1 = _mm512_or_si512(o1, _mm512_loadu_si512(a + 64));
        }
        int pos[SLAB + 16], np = 0;
        for (uint64_t mk = _mm512_test_epi8_mask(o0, o0); mk; mk &= mk - 1) pos[np++] = __builtin_ctzll(mk);
        for (uint64_t mk = _mm512_test_epi8_mask(o1, o1); mk; mk &= mk - 1) pos[np++] = 64 + __builtin_ctzll(mk);
        const int G = ((np + 15) / 16) * 4;
        int* c = col + (size_t)(p - s0) * CW;
        uint32_t* w = aw + (size_t)(p - s0) * GW * nl;
        ng[p - s0] = G, fs[p - s0] = tot;
        for (int i = 0; i < CW; i++) c[i] = i < np ? p * SLAB + MAPS.s1row[pos[i]] : -1;
        for (int i = 0; i < np; i++) flat[tot++] = c[i];
        for (int g = 0; g < G; g++)
            for (int li = 0; li < nl; li++) {
                const u8* a = j.a8 + (size_t)j.live[li] * ROWS + p * SLAB;
                uint32_t v = 0;
                for (int i = 0; i < 4 && 4 * g + i < np; i++) v |= (uint32_t)a[pos[4 * g + i]] << (8 * i);
                w[(size_t)g * nl + li] = v;
            }
    }
    for (int v = 0; v < 2 * (LATS / 128); v++) {
        const int rs = v >> 1, half = v & 1;
        const u8* wr = job.w2 + (size_t)rs * job.w2_step;
        const __m512i lr = _mm512_loadu_si512(half ? j.lo2o[rs] : j.lo2e[rs]), ID = _mm512_load_si512(half ? TB.ido : TB.ide);
        __m512i a1[4] = {zero, zero, zero, zero};          // one computed row: its sums stay in registers
        int pfb = -1;
        for (int p = s0; p < s1; p++) {
            int32_t* acc = j.acc + (j.chained ? 0 : (size_t)p * n * LATS) + v * 64;   // a row's 64 sums of this part of w2
            const bool fresh = !j.chained || p == 0;
            if (nl == 1) {
                if (fresh) a1[0] = a1[1] = a1[2] = a1[3] = zero;
                else if (p != fb) move4(a1, j.mv[j.live[0] * NSLAB + p]);
            } else
                for (int li = 0; li < nl; li++) {
                    __m512i* y = (__m512i*)(acc + (size_t)j.live[li] * LATS);
                    if (fresh) { y[0] = y[1] = y[2] = y[3] = zero; continue; }
                    const unsigned mv = j.mv[j.live[li] * NSLAB + p] & 63u;
                    if (mv == 32 || (p == fb && li == 0)) continue;
                    __m512i a[4] = {y[0], y[1], y[2], y[3]};
                    move4(a, mv);
                    y[0] = a[0], y[1] = a[1], y[2] = a[2], y[3] = a[3];
                }
            const int* c = col + (size_t)(p - s0) * CW;
            const uint32_t* w = aw + (size_t)(p - s0) * GW * nl;
            const int G = ng[p - s0];
            __m512i Dv = zero;                             // of a block of columns: d << 4 beside the nibbles, d = row scale + 3 - block scale, 0..7
            int dblk = -1;
            for (int g = 0; g < G; g += 4) {
                __m512i u[16];
                for (int i = 0; i < 16; i++) {
                    const int cc = c[4 * g + i];
                    if (cc < 0) { u[i] = zero; continue; }
                    const u8* base = wr + (size_t)(cc >> 5) * W2_PIECE;
                    if ((cc >> 5) != dblk) {
                        dblk = cc >> 5;
                        const __m512i se = _mm512_permutex2var_epi8(_mm512_loadu_si512(base), ID, _mm512_loadu_si512(base + 64));
                        Dv = _mm512_slli_epi16(_mm512_min_epu8(_mm512_subs_epu8(_mm512_adds_epu8(_mm512_subs_epu8(lr, se), three), _mm512_subs_epu8(se, lr)), seven), 4);
                    }
                    __m512i cd = _mm512_loadu_si512(base + 128 + (cc & 31) * 64);
                    if (j.fault == 2 && !(p | g | i | v)) cd = _mm512_xor_si512(cd, _mm512_maskz_set1_epi8(1, 1));
                    if (half) cd = _mm512_srli_epi16(cd, 4);
                    u[i] = _mm512_permutex2var_epi8(T0, _mm512_ternarylogic_epi64(cd, m4, Dv, 0xEA), T1);   // code & 15 | d << 4 -> the integer
                    // some columns on: the low nibbles' pass asks for the lines of its 128 rows, the high nibbles' pass, at its end, for the first ones of the next 128 rows
                    int ix = fs[p - s0] + 4 * g + i + PF2;
                    const u8* wa = wr;
                    if (ix >= tot) ix -= tot, wa = half && rs + 1 < LATS / 128 ? wr + job.w2_step : nullptr;
                    else if (half) wa = nullptr;
                    if (wa && ix < tot) {
                        const int ca = flat[ix];
                        _mm_prefetch((const char*)wa + (size_t)(ca >> 5) * W2_PIECE + 128 + (ca & 31) * 64, _MM_HINT_T0);
                        if ((ca >> 5) != pfb) pfb = ca >> 5, _mm_prefetch((const char*)wa + (size_t)(ca >> 5) * W2_PIECE, _MM_HINT_T0), _mm_prefetch((const char*)wa + (size_t)(ca >> 5) * W2_PIECE + 64, _MM_HINT_T0);
                    }
                }
                __m512i q[16];                             // a row's four codes into one word: [four columns][4]
                for (int h = 0; h < 4; h++) {
                    const __m512i ab0 = _mm512_unpacklo_epi8(u[4 * h], u[4 * h + 1]), ab1 = _mm512_unpackhi_epi8(u[4 * h], u[4 * h + 1]), cd0 = _mm512_unpacklo_epi8(u[4 * h + 2], u[4 * h + 3]), cd1 = _mm512_unpackhi_epi8(u[4 * h + 2], u[4 * h + 3]);
                    q[4 * h] = _mm512_unpacklo_epi16(ab0, cd0), q[4 * h + 1] = _mm512_unpackhi_epi16(ab0, cd0), q[4 * h + 2] = _mm512_unpacklo_epi16(ab1, cd1), q[4 * h + 3] = _mm512_unpackhi_epi16(ab1, cd1);
                }
                const uint32_t* in = w + (size_t)g * nl;   // [group g .. g + 3][computed row]
                if (nl == 1) {
                    const __m512i v0 = _mm512_set1_epi32((int)in[0]), v1 = _mm512_set1_epi32((int)in[1]), v2 = _mm512_set1_epi32((int)in[2]), v3 = _mm512_set1_epi32((int)in[3]);
                    for (int i = 0; i < 4; i++)
                        a1[i] = _mm512_add_epi32(_mm512_dpbusd_epi32(_mm512_dpbusd_epi32(a1[i], v0, q[i]), v1, q[4 + i]), _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(zero, v2, q[8 + i]), v3, q[12 + i]));
                    continue;
                }
                for (int li = 0; li < nl; li++) {
                    if (!(in[li] | in[nl + li] | in[2 * nl + li] | in[3 * nl + li])) continue;
                    __m512i* y = (__m512i*)(acc + (size_t)j.live[li] * LATS);
                    const __m512i v0 = _mm512_set1_epi32((int)in[li]), v1 = _mm512_set1_epi32((int)in[nl + li]), v2 = _mm512_set1_epi32((int)in[2 * nl + li]), v3 = _mm512_set1_epi32((int)in[3 * nl + li]);
                    for (int i = 0; i < 4; i++)
                        y[i] = _mm512_add_epi32(_mm512_dpbusd_epi32(_mm512_dpbusd_epi32(y[i], v0, q[i]), v1, q[4 + i]), _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(zero, v2, q[8 + i]), v3, q[12 + i]));
                }
            }
            if (nl == 1 && (!j.chained || p == s1 - 1)) { __m512i* y = (__m512i*)(acc + (size_t)j.live[0] * LATS); y[0] = a1[0], y[1] = a1[1], y[2] = a1[2], y[3] = a1[3]; }
        }
    }
}
static void fin(St& j, Scratch&) {
    const Job& job = *j.job;
    const int fb = fault_border(j);
    alignas(16) u8 los[LATS];
    for (int s = 0; s < LATS; s++) los[s] = job.lo2[TB.row2[s]];
    __m512 lof[LATS / 16];
    for (int i = 0; i < LATS / 16; i++) lof[i] = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_sub_epi32(_mm512_cvtepu8_epi32(_mm_load_si128((const __m128i*)(los + 16 * i))), _mm512_set1_epi32(1)), 23));
    for (int li = 0; li < j.nlive; li++) {
        const int t = j.live[li];
        alignas(64) int32_t c[LATS];
        alignas(64) uint32_t o[LATS];
        memcpy(c, j.acc + (size_t)t * LATS, sizeof c);
        if (!j.chained)
            for (int p = 1; p < NSLAB; p++) {
                const int32_t* s = j.acc + ((size_t)p * j.n + t) * LATS;
                if (!(p == fb && li == 0)) move_row(c, j.mv[t * NSLAB + p]);
                for (int i = 0; i < LATS / 16; i++) _mm512_store_si512(c + 16 * i, _mm512_add_epi32(_mm512_load_si512(c + 16 * i), _mm512_load_si512(s + 16 * i)));
            }
        const __m512 st = _mm512_set1_ps(e8(j.e[t * NSLAB + NSLAB - 1], 0));
        for (int i = 0; i < LATS / 16; i++) {
            const __m512 v = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_load_si512(c + 16 * i)), _mm512_mul_ps(lof[i], st));
            _mm512_store_si512(o + 16 * i, _mm512_srli_epi32(_mm512_add_epi32(_mm512_castps_si512(v), _mm512_set1_epi32(0x8000)), 16));
        }
        uint16_t* out = job.rows[t].out;
        for (int s = 0; s < LATS; s++) out[TB.row2[s]] = (uint16_t)o[s];
        if (job.tap && job.tap->s2) for (int s = 0; s < LATS; s++) job.tap->s2[(size_t)t * LATS + TB.row2[s]] = c[s];
    }
}
#else
struct Tabs {
    alignas(32) u8 iae[32], ibe[32], iao[32], ibo[32];     // a block's 32 latents (order xl8) as two halves -> beside the low and the high nibbles of a lane's 8 code words
    alignas(32) u8 lut[32], mag8[32];                      // w1: code -> 12 + its integer (magnitude x 2, signed); w2: magnitudes x 2 << 3
    alignas(32) int8_t sgn[32];
    uint16_t row2[LATS];                                   // row of w2 of a place in acc
    constexpr Tabs() : iae(), ibe(), iao(), ibo(), lut(), mag8(), sgn(), row2() {
        for (int j = 0; j < 32; j++) {
            const int k = j & 3, off = (j >> 3) * 4 + (k & 1) * 2;
            iae[j] = (u8)(k >> 1 ? 0x80 : off), ibe[j] = (u8)(k >> 1 ? off : 0x80), iao[j] = (u8)(k >> 1 ? 0x80 : off + 1), ibo[j] = (u8)(k >> 1 ? off + 1 : 0x80);
            lut[j] = (u8)(12 + (j & 8 ? -M2[j & 7] : M2[j & 7])), mag8[j] = (u8)(M2[j & 7] << 3), sgn[j] = (int8_t)(j & 8 ? -1 : 1);
        }
        for (int s = 0; s < LATS; s++) {
            const int qi = s >> 3, nn = s & 7, v = qi >> 2, b = (v & 1) * 32 + ((qi >> 1) & 1) * 16 + (nn >> 2) * 8 + (qi & 1) * 4 + (nn & 3);
            row2[s] = (uint16_t)((v >> 2) * 128 + MAPS.cpinv[2 * b + ((v >> 1) & 1)]);
        }
    }
};
static constexpr Tabs TB;
constexpr int PF1 = 4096, PFS = 2, PF2 = 16;               // as in the AVX-512 form; w2 here goes column by column
static inline void move_row(int32_t* c, unsigned n) {      // a row's 768 sums to the next slab's unit
    n &= 63;
    if (n == 32) return;
    const __m128i k = _mm_cvtsi32_si128(n > 32 ? (int)n - 32 : 32 - (int)n);
    if (n > 32) for (int i = 0; i < LATS / 8; i++) _mm256_store_si256((__m256i*)(c + 8 * i), _mm256_sra_epi32(_mm256_load_si256((const __m256i*)(c + 8 * i)), k));
    else for (int i = 0; i < LATS / 8; i++) _mm256_store_si256((__m256i*)(c + 8 * i), _mm256_sll_epi32(_mm256_load_si256((const __m256i*)(c + 8 * i)), k));
}
static void p1(St& j, int s0, int s1, Scratch& sc) {
    const Job& job = *j.job;
    const int n = j.n;
    __m256i* X = (__m256i*)sc.need(0, (size_t)n * 3 * NB1 * 32);   // a token and block: inputs beside the low nibbles, beside the high ones, 12 x the sum of a lane's eight inputs
    int32_t* S = (int32_t*)sc.need(1, (size_t)n * SLAB * sizeof(int32_t));
    __m256i* W = (__m256i*)sc.need(2, (size_t)8 * 2 * NB1 * 32);   // a tile: [rows g, g + 8][block][low, high nibbles]: 12 + the code's integer
    uint64_t* SH = (uint64_t*)sc.need(3, (size_t)8 * NB1 * sizeof(uint64_t));   // [rows g, g + 8][block]: block scale - row scale of the lane's two rows, a word each
    const __m256i IAE = _mm256_load_si256((const __m256i*)TB.iae), IBE = _mm256_load_si256((const __m256i*)TB.ibe), IAO = _mm256_load_si256((const __m256i*)TB.iao), IBO = _mm256_load_si256((const __m256i*)TB.ibo);
    const __m256i LUT = _mm256_load_si256((const __m256i*)TB.lut), m4 = _mm256_set1_epi8(15), ones = _mm256_set1_epi16(1), twelve = _mm256_set1_epi8(12);
    for (int t = 0; t < n; t++)
        for (int b = 0; b < NB1; b++) {
            const __m256i xa = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)(job.rows[t].x8 + b * 32))), xb = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)(job.rows[t].x8 + b * 32 + 16)));
            const __m256i xe = _mm256_or_si256(_mm256_shuffle_epi8(xa, IAE), _mm256_shuffle_epi8(xb, IBE)), xo = _mm256_or_si256(_mm256_shuffle_epi8(xa, IAO), _mm256_shuffle_epi8(xb, IBO));
            __m256i* x = X + ((size_t)t * NB1 + b) * 3;
            x[0] = xe, x[1] = xo, x[2] = _mm256_add_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(twelve, xe), ones), _mm256_madd_epi16(_mm256_maddubs_epi16(twelve, xo), ones));
        }
    const __m256 c06 = _mm256_set1_ps(0.6f), one = _mm256_set1_ps(1.f), C0 = _mm256_set1_ps(bfloat(0x3c80f082u)), C1 = _mm256_set1_ps(-0.052303962409496307373f),
                 C2 = _mm256_set1_ps(0.1331529766321182251f), C3 = _mm256_set1_ps(-0.33332768082618713379f), magic = _mm256_set1_ps(12582912.f);
    for (int p = s0; p < s1; p++) {
        bool wide = false;
        for (int tile = 0; tile < SLAB / 16; tile++) {
            const u8* tp = job.w1 + (size_t)(p * (SLAB / 16) + tile) * W1_TILE;
            for (int ch = 0; ch < NB1 / 8; ch++) _mm_prefetch((const char*)tp + PFS * W1_TILE + ch * W1_CHUNK + 2048, _MM_HINT_T0), _mm_prefetch((const char*)tp + PFS * W1_TILE + ch * W1_CHUNK + 2048 + 64, _MM_HINT_T0);
            const int row = p * SLAB + tile * 16;
            for (int ch = 0; ch < NB1 / 8; ch++) {
                const u8* cp = tp + ch * W1_CHUNK;
                for (int bb = 0; bb < 8; bb++)
                    for (int g = 0; g < 8; g++) {
                        const u8* sb = cp + 2048 + (g * 4 + (bb >> 1)) * 4 + (bb & 1);
                        const unsigned d0 = (unsigned)(sb[0] - job.lo1[row + g]), d1 = (unsigned)(sb[2] - job.lo1[row + g + 8]);
                        wide |= d0 > 3 || d1 > 3;
                        SH[g * NB1 + ch * 8 + bb] = (uint64_t)(d0 & 3) | (uint64_t)(d1 & 3) << 32;
                        __m256i c = _mm256_loadu_si256((const __m256i*)(cp + bb * 256 + g * 32));
                        if (!(g & 1)) _mm_prefetch((const char*)cp + bb * 256 + g * 32 + PF1, _MM_HINT_T0);
                        if (j.fault == 1 && !(p | tile | ch | bb | g)) c = _mm256_xor_si256(c, _mm256_setr_epi32(1, 0, 0, 0, 0, 0, 0, 0));
                        W[(g * NB1 + ch * 8 + bb) * 2] = _mm256_shuffle_epi8(LUT, _mm256_and_si256(c, m4));
                        W[(g * NB1 + ch * 8 + bb) * 2 + 1] = _mm256_shuffle_epi8(LUT, _mm256_and_si256(_mm256_srli_epi16(c, 4), m4));
                    }
            }
            for (int g = 0; g < 8; g++) {
                const __m256i* w = W + (size_t)g * NB1 * 2;
                const uint64_t* sh = SH + (size_t)g * NB1;
                for (int t = 0; t < n; t++) {
                    const __m256i* x = X + (size_t)t * NB1 * 3;
                    __m256i a0 = _mm256_setzero_si256(), a1 = a0;
                    for (int b = 0; b < NB1; b += 2) {     // (12 + integer) x input, 8 products a lane; less 12 x the inputs; times the block's 2^shift
                        const __m256i q0 = _mm256_add_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(w[2 * b], x[3 * b]), ones), _mm256_madd_epi16(_mm256_maddubs_epi16(w[2 * b + 1], x[3 * b + 1]), ones));
                        const __m256i q1 = _mm256_add_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(w[2 * b + 2], x[3 * b + 3]), ones), _mm256_madd_epi16(_mm256_maddubs_epi16(w[2 * b + 3], x[3 * b + 4]), ones));
                        a0 = _mm256_add_epi32(a0, _mm256_sllv_epi32(_mm256_sub_epi32(q0, x[3 * b + 2]), _mm256_set1_epi64x((long long)sh[b])));
                        a1 = _mm256_add_epi32(a1, _mm256_sllv_epi32(_mm256_sub_epi32(q1, x[3 * b + 5]), _mm256_set1_epi64x((long long)sh[b + 1])));
                    }
                    const __m256i a = _mm256_add_epi32(a0, a1);    // lanes: [group of columns][row]
                    const __m128i s = _mm_add_epi32(_mm256_castsi256_si128(a), _mm256_extracti128_si256(a, 1));
                    _mm_storel_epi64((__m128i*)(S + (size_t)t * SLAB + (tile * 4 + (g >> 1)) * 4 + (g & 1) * 2), _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4E)));
                }
            }
        }
        j.wide[p] = wide;
        // the ending: fp32, the kernel's order of operations
        alignas(16) u8 lob[SLAB];
        for (int i = 0; i < SLAB; i++) lob[i] = job.lo1[p * SLAB + MAPS.s1row[i]];
        __m256 lof[SLAB / 8];
        for (int i = 0; i < SLAB / 8; i++) lof[i] = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_sub_epi32(_mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)(lob + 8 * i))), _mm256_set1_epi32(1)), 23));
        for (int t = 0; t < n; t++) {
            const Row& rw = job.rows[t];
            const int32_t* s = S + (size_t)t * SLAB;
            const __m256 fv = _mm256_set1_ps(rw.f);
            __m256 y[SLAB / 8], m = _mm256_setzero_ps();
            int hi = 0;
            for (int i = 0; i < SLAB / 8; i++) {
                const __m256 v = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_loadu_si256((const __m256i*)(s + 8 * i))), _mm256_mul_ps(lof[i], fv));
                hi |= _mm256_movemask_ps(_mm256_cmp_ps(v, c06, _CMP_GE_OQ));
                const __m256 x = _mm256_min_ps(_mm256_max_ps(v, _mm256_setzero_ps()), one), z = _mm256_mul_ps(x, x);
                const __m256 q = _mm256_fmadd_ps(_mm256_fmadd_ps(_mm256_fmadd_ps(z, C0, C1), z, C2), z, C3), th = _mm256_fmadd_ps(x, _mm256_mul_ps(q, z), x);
                y[i] = _mm256_mul_ps(th, th), m = _mm256_max_ps(m, y[i]);
            }
            alignas(32) float mf[8];
            _mm256_store_ps(mf, m);
            float mx = 0.f;
            for (int i = 0; i < 8; i++) mx = mf[i] > mx ? mf[i] : mx;
            const float wq = rw.ew * 256.f;
            const unsigned e = slab_e(mx, wq);
            j.hi[t * NSLAB + p] = hi != 0, j.e[t * NSLAB + p] = (u8)e;
            const __m256 st = _mm256_set1_ps(e8(254u - e, 0)), wv = _mm256_set1_ps(wq);
            u8* a = j.a8 + (size_t)t * ROWS + p * SLAB;
            for (int i = 0; i < SLAB / 8; i++) {
                const __m256i b = _mm256_shuffle_epi8(_mm256_castps_si256(_mm256_fmadd_ps(_mm256_mul_ps(y[i], wv), st, magic)), _mm256_setr_epi8(0, 4, 8, 12, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 0, 4, 8, 12, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1));
                const uint32_t l = (uint32_t)_mm_cvtsi128_si32(_mm256_castsi256_si128(b)), h = (uint32_t)_mm_cvtsi128_si32(_mm256_extracti128_si256(b, 1));
                memcpy(a + 8 * i, &l, 4), memcpy(a + 8 * i + 4, &h, 4);
            }
            if (job.tap && job.tap->s1) for (int i = 0; i < SLAB; i++) job.tap->s1[(size_t)t * ROWS + p * SLAB + MAPS.s1row[i]] = s[i];
        }
    }
}
static void p3(St& j, int s0, int s1, Scratch&) {
    const Job& job = *j.job;
    const int n = j.n, fb = fault_border(j), NV = 4 * (LATS / 128);   // vectors of 32 code bytes of a column: [128 rows][low, high nibbles][half]
    const __m256i MAG8 = _mm256_load_si256((const __m256i*)TB.mag8), SGN = _mm256_load_si256((const __m256i*)TB.sgn), m4 = _mm256_set1_epi8(15), zero = _mm256_setzero_si256(), lowb = _mm256_set1_epi16(0x00ff);
    for (int p = s0; p < s1; p++) {
        int32_t* acc = j.acc + (j.chained ? 0 : (size_t)p * n * LATS);
        __m256i o[4] = {zero, zero, zero, zero};
        for (int li = 0; li < j.nlive; li++) {
            const int t = j.live[li];
            int32_t* y = acc + (size_t)t * LATS;
            if (!j.chained || p == 0) memset(y, 0, sizeof(int32_t) * LATS);
            else if (!(p == fb && li == 0)) move_row(y, j.mv[t * NSLAB + p]);
            const u8* a = j.a8 + (size_t)t * ROWS + p * SLAB;
            for (int i = 0; i < 4; i++) o[i] = _mm256_or_si256(o[i], _mm256_loadu_si256((const __m256i*)(a + 32 * i)));
        }
        int pos[SLAB + 2], np = 0;                         // the slab's columns with an input, in the lane's order: their blocks of 32 stay together
        for (int i = 0; i < 4; i++)
            for (unsigned mk = ~(unsigned)_mm256_movemask_epi8(_mm256_cmpeq_epi8(o[i], zero)); mk; mk &= mk - 1) pos[np++] = 32 * i + __builtin_ctz(mk);
        __m256i M[4 * (LATS / 128)][3];                    // of a block of columns: bits 0, 1, 2 of d = row scale + 3 - block scale, 0..7, as masks
        int dblk = -1;
        for (int k = 0; k < np; k += 2) {
            __m256i w[2][4 * (LATS / 128)], q[4 * 4 * (LATS / 128)];
            for (int i = 0; i < 2; i++) {
                if (k + i >= np) { for (int v = 0; v < NV; v++) w[i][v] = zero; continue; }
                const int col = p * SLAB + MAPS.s1row[pos[k + i]], cb = col >> 5;
                if (cb != dblk) {
                    dblk = cb;
                    for (int rs = 0; rs < LATS / 128; rs++)
                        for (int hv = 0; hv < 2; hv++) {
                            const u8* base = job.w2 + (size_t)rs * job.w2_step + (size_t)cb * W2_PIECE + hv * 64;
                            const __m256i a = _mm256_loadu_si256((const __m256i*)base), b = _mm256_loadu_si256((const __m256i*)(base + 32)), three = _mm256_set1_epi8(3), seven = _mm256_set1_epi8(7);
                            for (int half = 0; half < 2; half++) {
                                const __m256i s = _mm256_permute4x64_epi64(half ? _mm256_packus_epi16(_mm256_srli_epi16(a, 8), _mm256_srli_epi16(b, 8)) : _mm256_packus_epi16(_mm256_and_si256(a, lowb), _mm256_and_si256(b, lowb)), 0xD8);
                                const __m256i l = _mm256_loadu_si256((const __m256i*)((half ? j.lo2o[rs] : j.lo2e[rs]) + hv * 32));
                                const __m256i d = _mm256_min_epu8(_mm256_subs_epu8(_mm256_adds_epu8(_mm256_subs_epu8(l, s), three), _mm256_subs_epu8(s, l)), seven);
                                __m256i* mk = M[(rs * 2 + half) * 2 + hv];
                                mk[0] = _mm256_slli_epi16(d, 7), mk[1] = _mm256_slli_epi16(d, 6), mk[2] = _mm256_slli_epi16(d, 5);
                            }
                        }
                }
                for (int rs = 0; rs < LATS / 128; rs++)
                    for (int hv = 0; hv < 2; hv++) {
                        __m256i c = _mm256_loadu_si256((const __m256i*)(job.w2 + (size_t)rs * job.w2_step + (size_t)cb * W2_PIECE + 128 + (col & 31) * 64 + hv * 32));
                        if (j.fault == 2 && !(p | k | i | rs | hv)) c = _mm256_xor_si256(c, _mm256_setr_epi32(1, 0, 0, 0, 0, 0, 0, 0));
                        for (int half = 0; half < 2; half++) {
                            const __m256i v = _mm256_and_si256(half ? _mm256_srli_epi16(c, 4) : c, m4);
                            const __m256i* mk = M[(rs * 2 + half) * 2 + hv];
                            __m256i mg = _mm256_shuffle_epi8(MAG8, v);
                            mg = _mm256_blendv_epi8(mg, _mm256_and_si256(_mm256_srli_epi16(mg, 1), _mm256_set1_epi8(0x7f)), mk[0]);
                            mg = _mm256_blendv_epi8(mg, _mm256_and_si256(_mm256_srli_epi16(mg, 2), _mm256_set1_epi8(0x3f)), mk[1]);
                            mg = _mm256_blendv_epi8(mg, _mm256_and_si256(_mm256_srli_epi16(mg, 4), _mm256_set1_epi8(0x0f)), mk[2]);
                            w[i][(rs * 2 + half) * 2 + hv] = _mm256_sign_epi8(mg, _mm256_shuffle_epi8(SGN, v));
                        }
                    }
            }
            for (int i = PF2; i < PF2 + 2 && k + i < np; i++) {
                const int col = p * SLAB + MAPS.s1row[pos[k + i]];
                for (int rs = 0; rs < LATS / 128; rs++) _mm_prefetch((const char*)job.w2 + (size_t)rs * job.w2_step + (size_t)(col >> 5) * W2_PIECE + 128 + (col & 31) * 64, _MM_HINT_T0);
            }
            for (int v = 0; v < NV; v++)                    // a row's two codes as int16 side by side
                for (int g = 0; g < 2; g++) {
                    const __m256i a = _mm256_cvtepi8_epi16(g ? _mm256_extracti128_si256(w[0][v], 1) : _mm256_castsi256_si128(w[0][v])), b = _mm256_cvtepi8_epi16(g ? _mm256_extracti128_si256(w[1][v], 1) : _mm256_castsi256_si128(w[1][v]));
                    q[(v * 2 + g) * 2] = _mm256_unpacklo_epi16(a, b), q[(v * 2 + g) * 2 + 1] = _mm256_unpackhi_epi16(a, b);
                }
            for (int li = 0; li < j.nlive; li++) {
                const int t = j.live[li];
                const u8* a = j.a8 + (size_t)t * ROWS + p * SLAB;
                const unsigned A = a[pos[k]] | (k + 1 < np ? (unsigned)a[pos[k + 1]] << 16 : 0u);
                if (!A) continue;
                const __m256i av = _mm256_set1_epi32((int)A);
                int32_t* y = acc + (size_t)t * LATS;
                for (int i = 0; i < LATS / 8; i++) _mm256_store_si256((__m256i*)(y + 8 * i), _mm256_add_epi32(_mm256_load_si256((const __m256i*)(y + 8 * i)), _mm256_madd_epi16(q[i], av)));
            }
        }
    }
}
static void fin(St& j, Scratch&) {
    const Job& job = *j.job;
    const int fb = fault_border(j);
    alignas(16) u8 los[LATS];
    for (int s = 0; s < LATS; s++) los[s] = job.lo2[TB.row2[s]];
    for (int li = 0; li < j.nlive; li++) {
        const int t = j.live[li];
        alignas(32) int32_t c[LATS];
        alignas(32) uint32_t o[LATS];
        memcpy(c, j.acc + (size_t)t * LATS, sizeof c);
        if (!j.chained)
            for (int p = 1; p < NSLAB; p++) {
                const int32_t* s = j.acc + ((size_t)p * j.n + t) * LATS;
                if (!(p == fb && li == 0)) move_row(c, j.mv[t * NSLAB + p]);
                for (int i = 0; i < LATS / 8; i++) _mm256_store_si256((__m256i*)(c + 8 * i), _mm256_add_epi32(_mm256_load_si256((const __m256i*)(c + 8 * i)), _mm256_load_si256((const __m256i*)(s + 8 * i))));
            }
        const __m256 st = _mm256_set1_ps(e8(j.e[t * NSLAB + NSLAB - 1], 0));
        for (int i = 0; i < LATS / 8; i++) {
            const __m256 lof = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_sub_epi32(_mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)(los + 8 * i))), _mm256_set1_epi32(1)), 23));
            const __m256 v = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_load_si256((const __m256i*)(c + 8 * i))), _mm256_mul_ps(lof, st));
            _mm256_store_si256((__m256i*)(o + 8 * i), _mm256_srli_epi32(_mm256_add_epi32(_mm256_castps_si256(v), _mm256_set1_epi32(0x8000)), 16));
        }
        uint16_t* out = job.rows[t].out;
        for (int s = 0; s < LATS; s++) out[TB.row2[s]] = (uint16_t)o[s];
        if (job.tap && job.tap->s2) for (int s = 0; s < LATS; s++) job.tap->s2[(size_t)t * LATS + TB.row2[s]] = c[s];
    }
}
#endif
