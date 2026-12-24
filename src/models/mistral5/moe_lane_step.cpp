// The CPU lane of a step: its forms (moe_lane_step.h has the rules and the reference). No CUDA. The scalar form and the AVX2 form read the homes' layout byte by byte the same way
// (a row's 16 code bytes of a block; a column's 64 code bytes of a piece) and must give the reference's bits: tests/mistral5_lane_step_unit.cpp.
#if defined(__GNUC__) && !defined(__clang__) && !defined(M5_LSTEP_PLAIN)
#pragma GCC optimize("fp-contract=off")                    // (a fused product by a power of two gives the same bits but near the smallest floats: not even there)
#endif
#if defined(__GNUC__) && !defined(M5_LSTEP_PLAIN)
#pragma GCC diagnostic ignored "-Wpsabi"                 // (vectors are passed between functions that are always inlined)
#endif
#include "moe_lane_step.h"

#if defined(__x86_64__) && defined(M5_LSTEP_GNU)
#include <immintrin.h>
#define M5_LSTEP_VEC 1
#endif

#if defined(M5_LSTEP_GNU)
#define M5_LSTEP_FETCH(p) __builtin_prefetch(p)
#elif defined(_M_X64) || defined(__x86_64__)
#define M5_LSTEP_FETCH(p) _mm_prefetch((const char*)(p), _MM_HINT_T0)
#else
#define M5_LSTEP_FETCH(p) ((void)(p))
#endif

namespace m5 {
namespace lstep {
namespace {
struct Tabs {
    int8_t m2[16];                                         // a code's integer
    uint8_t xcol[2][16];                                   // byte i of a row's 16 code bytes of a block holds the columns xcol[0][i] (low nibble) and xcol[1][i] (high nibble) of the block
    uint8_t pos[128];                                      // w2, AVX2: the place (of 128) of sum i of the 8 x 2 x 8 the form keeps
    constexpr Tabs() : m2(), xcol(), pos() {
        for (int c = 0; c < 16; c++) m2[c] = (int8_t)m2s(c);
        for (int i = 0; i < 16; i++) for (int h = 0; h < 2; h++) { const int t = i >> 2, j = 2 * (i & 3) + h; xcol[h][i] = (uint8_t)(2 * t + 16 * ((j >> 1) & 1) + 8 * (j & 1) + (j >> 2)); }
        // chunk ch = (half of the column's 64 bytes x 2 + 128-bit half) x 2 + nibble; inside: unpacklo / unpackhi of 16 values in two lanes of 8
        for (int ch = 0; ch < 8; ch++) for (int hh = 0; hh < 2; hh++) for (int l = 0; l < 8; l++) {
            const int j16 = (l >> 2) * 8 + hh * 4 + (l & 3), byte = (ch >> 1) * 16 + j16;
            pos[ch * 16 + hh * 8 + l] = (uint8_t)(2 * byte + (ch & 1));
        }
    }
};
constexpr Tabs TB;
static_assert(w1_code(8 + 3, 32 * 5 + TB.xcol[1][6]) == ((size_t)(5 * 256 + 3 * 32 + 1 * 8 + 4 + 2)) * 2 + 1, "a row's code bytes: g x 32 + t x 8 + wd x 4 + k");

// the bytes of block b of the 16-row tile `tile`, and the tile's scale bytes of chunk b >> 3
inline const uint8_t* w1_block(const uint8_t* w1, int tile, int b) { return w1 + (size_t)tile * W1_TILE + (b >> 3) * W1_CHUNK + (b & 7) * 256; }
inline uint8_t w1_sc(const uint8_t* w1, int tile, int row, int b) { return w1[(size_t)tile * W1_TILE + (b >> 3) * W1_CHUNK + 2048 + ((row & 7) * 4 + ((b & 7) >> 1)) * 4 + 2 * (row >> 3) + (b & 1)]; }

// a piece's lines that its sums will read: the scale bytes and the columns whose input is not zero. Without it every column is a miss that waits for memory (the columns are few and apart)
// a row of w1 whose tanh input is 0.6 or more: its sum is kept for the card's own activation
static inline void pend(Work& w, int row, float s) { const int i = w.np.fetch_add(1); if (i < Work::PEND) w.prow[i] = row, w.psum[i] = s; }
static inline void fetch2(const Work& w, int k, int p) {
    if (p >= NB2) return;
    const char* b = (const char*)w.u.w2 + (size_t)(k * NB2 + p) * W2_PIECE;
    M5_LSTEP_FETCH(b), M5_LSTEP_FETCH(b + 64);
    for (int n = 0; n < w.ncol[p]; n++) M5_LSTEP_FETCH(b + 128 + w.col[p][n] * 64);
}
// ---- w1: the 16 x 24 exact block sums of a tile, S[row of the tile][block], in units of the block's step / 2
void sums1_scalar(const Work& w, int tile, int32_t (&S)[16][NB1]) {
    for (int b = 0; b < NB1; b++) {
        const uint8_t* p = w1_block(w.u.w1, tile, b);
        for (int row = 0; row < 16; row++) {
            const int g = row & 7, wd = row >> 3;
            int32_t s = 0;
            for (int i = 0; i < 16; i++) { const uint8_t by = p[g * 32 + (i >> 2) * 8 + wd * 4 + (i & 3)]; s += TB.m2[by & 15] * w.xl[b][i] + TB.m2[by >> 4] * w.xh[b][i]; }
            S[row][b] = s;
        }
    }
}
// ---- w2: the exact sums of piece p for the 128 rows of tile k, acc[place]
void sums2_scalar(const Work& w, int k, int p, int32_t* acc) {
    const uint8_t* base = w.u.w2 + (size_t)(k * NB2 + p) * W2_PIECE + 128;
    for (int i = 0; i < 128; i++) acc[i] = 0;
    for (int n = 0; n < w.ncol[p]; n++) {
        const int c = w.col[p][n], q = w.aq[32 * p + c];
        const uint8_t* cp = base + c * 64;
        for (int i = 0; i < 64; i++) acc[2 * i] += TB.m2[cp[i] & 15] * q, acc[2 * i + 1] += TB.m2[cp[i] >> 4] * q;
    }
}
#ifdef M5_LSTEP_VEC
__attribute__((target("avx2"))) inline int32_t hsum(__m256i v) {
    __m128i s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4e));
    return _mm_cvtsi128_si32(_mm_add_epi32(s, _mm_shuffle_epi32(s, 0xb1)));
}
__attribute__((target("avx2"))) void sums1_avx2(const Work& w, int tile, int32_t (&S)[16][NB1]) {
    const __m256i lut = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)TB.m2)), m4 = _mm256_set1_epi8(15), split = _mm256_setr_epi32(0, 2, 4, 6, 1, 3, 5, 7);
    for (int b = 0; b < NB1; b++) {
        const uint8_t* p = w1_block(w.u.w1, tile, b);
        const __m256i xl = _mm256_load_si256((const __m256i*)w.xl[b]), xh = _mm256_load_si256((const __m256i*)w.xh[b]);
        for (int g = 0; g < 8; g++) {
            // 32 bytes: the rows g and g + 8, four bytes each in turn; behind the permute the row g lies in the low half
            const __m256i v = _mm256_permutevar8x32_epi32(_mm256_loadu_si256((const __m256i*)(p + g * 32)), split);
            const __m256i vl = _mm256_shuffle_epi8(lut, _mm256_and_si256(v, m4)), vh = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(v, 4), m4));
            const __m256i p0 = _mm256_add_epi32(_mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm256_castsi256_si128(vl)), xl), _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm256_castsi256_si128(vh)), xh));
            const __m256i p1 = _mm256_add_epi32(_mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm256_extracti128_si256(vl, 1)), xl), _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm256_extracti128_si256(vh, 1)), xh));
            S[g][b] = hsum(p0), S[g + 8][b] = hsum(p1);
        }
    }
}
__attribute__((target("avx2"))) void sums2_avx2(const Work& w, int k, int p, int32_t* acc) {
    const uint8_t* base = w.u.w2 + (size_t)(k * NB2 + p) * W2_PIECE + 128;
    const __m256i lut = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)TB.m2)), m4 = _mm256_set1_epi8(15);
    __m256i a[16];                                         // two columns at a time: a[chunk x 2 + half], places by TB.pos
    for (int i = 0; i < 16; i++) a[i] = _mm256_setzero_si256();
    for (int n = 0; n < w.ncol[p]; n += 2) {
        const int c0 = w.col[p][n], q0 = w.aq[32 * p + c0];
        const bool two = n + 1 < w.ncol[p];
        const int c1 = two ? w.col[p][n + 1] : c0, q1 = two ? w.aq[32 * p + c1] : 0;
        const __m256i q = _mm256_set1_epi32((int)((uint32_t)(uint16_t)q0 | (uint32_t)(uint16_t)q1 << 16));
        const uint8_t *pa = base + c0 * 64, *pb = base + c1 * 64;
        for (int h = 0; h < 2; h++) {
            const __m256i va = _mm256_loadu_si256((const __m256i*)(pa + 32 * h)), vb = _mm256_loadu_si256((const __m256i*)(pb + 32 * h));
            const __m256i al = _mm256_shuffle_epi8(lut, _mm256_and_si256(va, m4)), ah = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(va, 4), m4));
            const __m256i bl = _mm256_shuffle_epi8(lut, _mm256_and_si256(vb, m4)), bh = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(vb, 4), m4));
            for (int half = 0; half < 2; half++) for (int nb = 0; nb < 2; nb++) {
                const __m256i sa = nb ? ah : al, sb = nb ? bh : bl;
                const __m256i wa = _mm256_cvtepi8_epi16(half ? _mm256_extracti128_si256(sa, 1) : _mm256_castsi256_si128(sa)), wb = _mm256_cvtepi8_epi16(half ? _mm256_extracti128_si256(sb, 1) : _mm256_castsi256_si128(sb));
                const int ch = (h * 2 + half) * 2 + nb;
                a[ch * 2] = _mm256_add_epi32(a[ch * 2], _mm256_madd_epi16(_mm256_unpacklo_epi16(wa, wb), q));
                a[ch * 2 + 1] = _mm256_add_epi32(a[ch * 2 + 1], _mm256_madd_epi16(_mm256_unpackhi_epi16(wa, wb), q));
            }
        }
    }
    alignas(32) int32_t t[128];
    for (int i = 0; i < 16; i++) _mm256_store_si256((__m256i*)(t + 8 * i), a[i]);
    for (int i = 0; i < 128; i++) acc[TB.pos[i]] = t[i];
}

// ---- AVX-512: the sums four rows of a block at a time, and everything behind them sixteen rows at a time (the same products and sums in every row: w1_order, w2_order on vectors)
#define T512 __attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,avx2,fma")))
T512 inline __m512 e8v(__m512i bytes) { return _mm512_castsi512_ps(_mm512_slli_epi32(bytes, 23)); }
// act() on sixteen rows; bad: rows whose tanh input is 0.6 or more
T512 inline __m256i act512(__m512 s, float ew, __mmask16& bad) {
    const __m512 x = _mm512_mul_ps(s, _mm512_set1_ps(0.0625f));
    const __mmask16 pos = _mm512_cmp_ps_mask(x, _mm512_setzero_ps(), _CMP_GT_OQ), low = _mm512_cmp_ps_mask(x, _mm512_set1_ps(TANH_LOW), _CMP_LT_OQ);
    bad = pos & ~low;
    const __m512 z = _mm512_mul_ps(x, x);
    __m512 q = _mm512_fmadd_ps(z, _mm512_set1_ps(bfloat(0x3c80f082u)), _mm512_set1_ps(-0.052303962409496307373f));
    q = _mm512_fmadd_ps(q, z, _mm512_set1_ps(0.1331529766321182251f));
    q = _mm512_fmadd_ps(q, z, _mm512_set1_ps(-0.33332768082618713379f));
    const __m512 t = _mm512_fmadd_ps(x, _mm512_mul_ps(q, z), x), a = _mm512_mul_ps(_mm512_set1_ps(16.f), t);
    const __m512 r = _mm512_mask_blend_ps(pos, _mm512_set1_ps(0.f * ew), _mm512_mul_ps(_mm512_mul_ps(a, a), _mm512_set1_ps(ew)));
    return _mm512_cvtepi32_epi16(_mm512_srli_epi32(_mm512_add_epi32(_mm512_castps_si512(r), _mm512_set1_epi32(0x8000)), 16));
}
T512 bool w1_tiles_512(Work& w, int t0, int t1) {
    const __m512i lut = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i*)TB.m2)), m4 = _mm512_set1_epi8(15);
    alignas(64) int16_t xl[NB1][32], xh[NB1][32];          // a block's inputs beside the code bytes of a half register: every row's four bytes of a column group in turn
    for (int b = 0; b < NB1; b++) for (int i = 0; i < 32; i++) { const int j = (i >> 3) * 4 + (i & 3); xl[b][i] = w.xl[b][j], xh[b][i] = w.xh[b][j]; }
    const __m512i ff = _mm512_set1_epi32(255), sh = _mm512_setr_epi32(0, 0, 0, 0, 0, 0, 0, 0, 16, 16, 16, 16, 16, 16, 16, 16);
    __mmask16 anybad = 0;
    for (int tile = t0; tile < t1; tile++) {
        __m512i S[NB1];                                    // [block]: the 16 rows of the tile
        __m512 v[NB1];
        for (int ch = 0; ch < 3; ch++) {
            const uint8_t* cp = w.u.w1 + (size_t)tile * W1_TILE + ch * W1_CHUNK;
            for (int bb = 0; bb < 8; bb++) {
                const int b = ch * 8 + bb;
                const __m512i XL = _mm512_load_si512(xl[b]), XH = _mm512_load_si512(xh[b]);
                __m128i sg[8];                             // by g = row & 7: dword 0 the row g, dword 1 the row g + 8
                for (int g2 = 0; g2 < 4; g2++) {           // 64 bytes: the rows 2 g2, 2 g2 + 8 (low half), 2 g2 + 1, 2 g2 + 9; a row's four bytes of column group t at dword t x 2 + wd of its half
                    const __m512i c = _mm512_loadu_si512(cp + bb * 256 + g2 * 64);
                    const __m512i vl = _mm512_shuffle_epi8(lut, _mm512_and_si512(c, m4)), vh = _mm512_shuffle_epi8(lut, _mm512_and_si512(_mm512_srli_epi16(c, 4), m4));
                    for (int hf = 0; hf < 2; hf++) {
                        const __m512i wl = _mm512_cvtepi8_epi16(hf ? _mm512_extracti64x4_epi64(vl, 1) : _mm512_castsi512_si256(vl)), wh = _mm512_cvtepi8_epi16(hf ? _mm512_extracti64x4_epi64(vh, 1) : _mm512_castsi512_si256(vh));
                        __m512i pr = _mm512_add_epi32(_mm512_madd_epi16(wl, XL), _mm512_madd_epi16(wh, XH));   // lane (t x 2 + wd) x 2 + pair of bytes
                        pr = _mm512_add_epi32(pr, _mm512_srli_epi64(pr, 32));
                        const __m256i s4 = _mm256_add_epi32(_mm512_castsi512_si256(pr), _mm512_extracti64x4_epi64(pr, 1));
                        const __m128i s2 = _mm_add_epi32(_mm256_castsi256_si128(s4), _mm256_extracti128_si256(s4, 1));   // dword 0: wd 0, dword 2: wd 1
                        sg[2 * g2 + hf] = _mm_shuffle_epi32(s2, 0x08);
                    }
                }
                const __m128i a01 = _mm_unpacklo_epi32(sg[0], sg[1]), a23 = _mm_unpacklo_epi32(sg[2], sg[3]), a45 = _mm_unpacklo_epi32(sg[4], sg[5]), a67 = _mm_unpacklo_epi32(sg[6], sg[7]);   // [g, g + 1 | g + 8, g + 9]
                const __m256i lo8 = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_unpacklo_epi64(a01, a23)), _mm_unpacklo_epi64(a45, a67), 1);
                const __m256i hi8 = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_unpackhi_epi64(a01, a23)), _mm_unpackhi_epi64(a45, a67), 1);
                S[b] = _mm512_inserti64x4(_mm512_castsi256_si512(lo8), hi8, 1);
            }
            // the chunk's 128 scale bytes: dword g x 4 + (block >> 1), byte wd x 2 + (block & 1)
            const __m512i z0 = _mm512_loadu_si512(cp + 2048), z1 = _mm512_loadu_si512(cp + 2048 + 64);
            for (int bp = 0; bp < 4; bp++) {
                const __m512i d = _mm512_permutex2var_epi32(z0, _mm512_setr_epi32(bp, 4 + bp, 8 + bp, 12 + bp, 16 + bp, 20 + bp, 24 + bp, 28 + bp, bp, 4 + bp, 8 + bp, 12 + bp, 16 + bp, 20 + bp, 24 + bp, 28 + bp), z1);   // g = 0..7, twice
                for (int o = 0; o < 2; o++) {
                    const int b = ch * 8 + bp * 2 + o;
                    const __m512i e = _mm512_and_si512(_mm512_srlv_epi32(d, _mm512_add_epi32(sh, _mm512_set1_epi32(8 * o))), ff);   // rows 0..7: wd 0, rows 8..15: wd 1
                    v[b] = _mm512_mul_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(S[b]), _mm512_set1_ps(w.xs[b])), e8v(e));
                }
            }
        }
        __mmask16 bad;
        const __m512 rs = w1_order(v, w.u.arm);
        _mm256_storeu_si256((__m256i*)(w.a16 + tile * 16), act512(rs, w.u.ew, bad));
        if (bad) { alignas(64) float t[16]; _mm512_store_ps(t, rs); for (int r = 0; r < 16; r++) if (bad >> r & 1) w.a16[tile * 16 + r] = 0, pend(w, tile * 16 + r, t[r]); }
        anybad |= bad;
    }
    return !anybad;
}
T512 void w2_tile_512(Work& w, int k) {
    static thread_local float V[NB2 + 8][128] = {};        // [piece][place of the row in the tile]; the 8 behind stay zero
    const __m512i lut = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i*)TB.m2)), m4 = _mm512_set1_epi8(15);
    fetch2(w, k, 0), fetch2(w, k, 1), fetch2(w, k, 2);
    for (int p = 0; p < NB2; p++) {
        fetch2(w, k, p + 3);
        const uint8_t* sc = w.u.w2 + (size_t)(k * NB2 + p) * W2_PIECE;
        __m512i a[8];
        for (int g = 0; g < 8; g++) a[g] = _mm512_setzero_si512();
        for (int n = 0; n < w.ncol[p]; n++) {
            const int c = w.col[p][n];
            const __m512i q = _mm512_set1_epi32(w.aq[32 * p + c]), cv = _mm512_loadu_si512(sc + 128 + c * 64);
            const __m512i vl = _mm512_shuffle_epi8(lut, _mm512_and_si512(cv, m4)), vh = _mm512_shuffle_epi8(lut, _mm512_and_si512(_mm512_srli_epi16(cv, 4), m4));
            const __m512i lo = _mm512_unpacklo_epi8(vl, vh), hi = _mm512_unpackhi_epi8(vl, vh);   // quarter L: the places 32 L .. 32 L + 15, and 32 L + 16 .. 32 L + 31
#define M5_Q(L) a[2 * L] = _mm512_add_epi32(a[2 * L], _mm512_mullo_epi32(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(lo, L)), q)), a[2 * L + 1] = _mm512_add_epi32(a[2 * L + 1], _mm512_mullo_epi32(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(hi, L)), q))
            M5_Q(0); M5_Q(1); M5_Q(2); M5_Q(3);
#undef M5_Q
        }
        const __m512 as = _mm512_set1_ps(w.as[p]);
        for (int g = 0; g < 8; g++)
            _mm512_storeu_ps(V[p] + 16 * g, _mm512_mul_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(a[g]), as), e8v(_mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)(sc + 16 * g))))));
    }
    for (int g = 0; g < 8; g++) {
        __m512 v[NB2 + 8];
        for (int p = 0; p < NB2 + 8; p++) v[p] = _mm512_loadu_ps(V[p] + 16 * g);
        alignas(64) float t[16];
        _mm512_store_ps(t, w2_order(v, NB2, w.u.arm));
        for (int i = 0; i < 16; i++) w.u.part[k * 128 + crow4(16 * g + i)] = t[i];
    }
}
#endif
}  // namespace

bool form_has(Form f) {
#ifdef M5_LSTEP_VEC
    if (f == AVX2) return __builtin_cpu_supports("avx2");
    if (f == AVX512) return __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") && __builtin_cpu_supports("avx512dq") && __builtin_cpu_supports("avx512vl") && __builtin_cpu_supports("fma");
#endif
    return f == SCALAR;
}
Form form_best() { return form_has(AVX512) ? AVX512 : form_has(AVX2) ? AVX2 : SCALAR; }   // (the caller may take another one that form_has allows: the pool's own switch)
const char* form_name(Form f) { return f == AVX512 ? "AVX-512" : f == AVX2 ? "AVX2" : "scalar"; }

static bool grid2(Work& w);
void begin(Work& w, const Use& u, int n) {
    w.u = u, w.bad.store(0), w.left1.store(n), w.live = false, w.need_act = false, w.np.store(0);
    float v[LATS]; int32_t q[32]; float step;
    for (int c = 0; c < LATS; c++) v[c] = b2f(u.lat[c]);
    bool ok = true;
    for (int b = 0; b < NB1; b++) {
        ok &= grid_block(v + 32 * b, 32, step, q);
        w.xs[b] = step * 0x1p-15f;
        for (int i = 0; i < 16; i++) w.xl[b][i] = (int16_t)q[TB.xcol[0][i]], w.xh[b][i] = (int16_t)q[TB.xcol[1][i]];
    }
    if (!ok) w.bad.store(CARD_RANGE);
}
static void w1_rows(Work& w, int k, int n, Form f) {
    if (w.bad.load(std::memory_order_relaxed) & CARD_RANGE) return;
    const int t0 = ROWS / 16 * k / n, t1 = ROWS / 16 * (k + 1) / n;
    bool fine = true;
#ifdef M5_LSTEP_VEC
    if (f == AVX512) { if (!w1_tiles_512(w, t0, t1)) w.bad.fetch_or(CARD_TANH); return; }   // (it has noted the rows: pend)
#endif
    for (int tile = t0; tile < t1; tile++) {
        int32_t S[16][NB1];
#ifdef M5_LSTEP_VEC
        if (f == AVX2) sums1_avx2(w, tile, S); else
#endif
        sums1_scalar(w, tile, S);
        for (int row = 0; row < 16; row++) {
            float v[NB1];
            for (int b = 0; b < NB1; b++) v[b] = ((float)S[row][b] * w.xs[b]) * e8(w1_sc(w.u.w1, tile, row, b));
            const float s = w1_order(v, w.u.arm);
            bool f1 = true;
            w.a16[tile * 16 + row] = act(s, w.u.ew, f1);
            if (!f1) pend(w, tile * 16 + row, s), fine = false;
        }
    }
    if (!fine) w.bad.fetch_or(CARD_TANH);
}
void fail(Work& w, uint8_t why) {
    const float nan = bfloat(0x7fc00000u);
    for (int r = 0; r < LATS; r++) w.u.part[r] = nan;
    w.live = false, w.need_act = false;
    *w.u.flag = why;
}
// the activations onto their grid; false: the use has ended
static bool grid2(Work& w) {
    float v[32]; int32_t q[32]; bool ok = true;
    for (int p = 0; p < NB2; p++) {
        for (int i = 0; i < 32; i++) v[i] = b2f(w.a16[32 * p + i]);
        float step;
        ok &= grid_block(v, 32, step, q);
        w.as[p] = step * 0x1p-15f;
        int n = 0;
        for (int i = 0; i < 32; i++) { w.aq[32 * p + i] = (int16_t)q[i]; if (q[i]) w.col[p][n++] = (uint8_t)i; }
        w.ncol[p] = (uint8_t)n;
    }
    if (!ok) fail(w, CARD_RANGE);
    return ok;
}
void w1_part(Work& w, int k, int n, Form f) {
    w1_rows(w, k, n, f);
    if (w.left1.fetch_sub(1) != 1) return;                // (the caller reads the use's state only when the whole list of parts has returned: its ready word orders that)
    const uint8_t bad = w.bad.load();
    if (!bad) w.live = grid2(w);
    else if (bad == CARD_TANH && w.np.load() <= Work::PEND) w.need_act = true;
    else fail(w, bad & CARD_RANGE ? CARD_RANGE : CARD_TANH);
}
void resolve(Work& w, const float* act2) {
    const int n = w.np.load();
    for (int i = 0; i < n; i++) w.a16[w.prow[i]] = f2b(act2[i] * w.u.ew);   // act_out: the expert's weight, then bf16
    w.need_act = false;
    w.live = grid2(w);
}
void w2_part(Work& w, int k, Form f) {
#ifdef M5_LSTEP_VEC
    if (f == AVX512) { w2_tile_512(w, k); return; }
#endif
    static thread_local float V[128][NB2 + 8];            // [row of the tile][piece]: the piece's exact sum times its scale; zero behind the last piece
    for (int r = 0; r < 128; r++) for (int p = NB2; p < NB2 + 8; p++) V[r][p] = 0.f;
    fetch2(w, k, 0), fetch2(w, k, 1), fetch2(w, k, 2);
    for (int p = 0; p < NB2; p++) {
        fetch2(w, k, p + 3);
        int32_t acc[128];
#ifdef M5_LSTEP_VEC
        if (f == AVX2) sums2_avx2(w, k, p, acc); else
#endif
        sums2_scalar(w, k, p, acc);
        const uint8_t* sc = w.u.w2 + (size_t)(k * NB2 + p) * W2_PIECE;
        for (int i = 0; i < 128; i++) V[crow4(i)][p] = ((float)acc[i] * w.as[p]) * e8(sc[i]);
    }
    for (int r = 0; r < 128; r++) w.u.part[k * 128 + r] = w2_order(V[r], NB2, w.u.arm);
}
}  // namespace lstep
}  // namespace m5
