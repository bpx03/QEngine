// The CPU lane of a STEP (one card): a routed expert that lies in no slot is computed on the host, where its weights lie, and its result goes to the card in place of what the card's own
// jobs would have stored. No CUDA here: tests/mistral5_lane_step_unit.cpp compiles it. (Prompt chunks have a lane of their own with other arithmetic: moe_lane.h; both run on its workers.)
// A use = one expert for one row of the step. Its result is `part`: the 768 fp32 values that the w2 job (Col<F4>, or ExS / ColL in a step of several rows) stores for that expert and row,
// and that the sum of the ten experts (LatAr, kernels/moe.cuh) reads. The lane gives those values bit for bit. Why it can:
//   - only in builds with the fine grid (M5_GRID14, form 3): the experts' inputs, the row's latents for w1 and the activations for w2, are rounded per block of 32 to 2^max(e - 14, -24),
//     e the exponent of the block's largest magnitude. Then every partial sum of a block's 32 products fits 24 bits, so the tensor cores' fp32 sum of a block is the exact sum in any
//     order (0 of 271,319,040 blocks differed), and the host may take any order too (here: int32);
//   - behind the block sums the kernels' fp32 order is repeated as written: block scales (powers of two), pairs of blocks, lanes, chunks, warps (w1_order, w2_order). It differs between
//     the kernels of a block with a GDP mixer (Tc<F4, 1, 3>, Col<F4, 8, 6>) and of one with an attention mixer or the draft passes' layer (Tc<F4, 3, 1>, Col<F4, 4, 4>): `arm`;
//   - the activation is 16 tanh(s / 16), squared, times the expert's weight of the row, as bf16. CUDA's tanhf is a polynomial below 0.6 that a host repeats (tanh_low: every float from
//     0.25 to 0.6 and a sample below gave the card's bits); from 0.6 on it takes approximate instructions. A use with such a row of w1 is NOT computed: the lane sees the input exactly,
//     flags the use (CARD_TANH), and the caller lets the card compute it. Real uses stay below 0.44.
// Measured against a card (the stored values of the grid build, 1,380 uses x three shares, both arms): the reference below gives w1's row sums in 11,304,960 of 11,304,960, the activations
// in as many, w2's output in 6,359,040 of 6,359,040.
// Rules: a result depends on the use's bytes alone, not on the form (scalar, AVX2), the workers or the cuts; the forms change together; after a change run the unit test. All sums behind
// the block sums are plain fp32 products and sums, never fused: every product there is by a power of two, so a fused one gives the same bits (but for sums near the smallest floats).
// Lane or copy is the caller's choice by counters (moe_swap.h); nothing here decides by time.
#pragma once
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#if defined(__x86_64__) || defined(_M_X64)
#include <xmmintrin.h>
#endif

namespace m5 {
namespace lstep {
constexpr int ROWS = 4096, LATS = 768, NB1 = LATS / 32, NB2 = ROWS / 32;   // rows of w1 = columns of w2; blocks of 32 inputs of w1, pieces of 32 columns of w2
constexpr int W1_CHUNK = 8 * 256 + 128, W1_TILE = NB1 / 8 * W1_CHUNK, W2_PIECE = 128 + 32 * 64;
constexpr size_t HALF = (size_t)ROWS / 16 * W1_TILE;       // bytes of w1 and of w2 at their homes, the step kernels' packed layout (kernels/format.cuh, step_gemv_col.cuh)
static_assert(HALF == 1671168 && HALF == (size_t)(LATS / 128) * NB2 * W2_PIECE);
enum Arm { GDP = 0, MQA = 1 };                             // which pair of kernels the card would run for the layer: GDP block; attention block and the draft passes' layer
enum : uint8_t { DONE = 0, CARD_TANH = 1, CARD_RANGE = 2 };   // a use's flag; not 0: not computed, the card has to. RANGE: an input that fp16 or the grid's int16 does not hold (never seen)
enum Form { SCALAR = 0, AVX2 = 1, AVX512 = 2 };                // AVX512: F, BW, DQ, VL

inline uint32_t fbits(float v) { uint32_t u; memcpy(&u, &v, 4); return u; }
inline float bfloat(uint32_t u) { float v; memcpy(&v, &u, 4); return v; }
inline float e8(unsigned s) { return bfloat(s << 23); }    // E8M0 byte: 2^(s - 127); 0 gives 0, as on the card
inline uint16_t f2b(float v) { return (uint16_t)((fbits(v) + 0x8000u) >> 16); }   // the engine's bf16 (kernels/format.cuh)
inline float b2f(uint16_t b) { return bfloat((uint32_t)b << 16); }
constexpr int M2[8] = {0, 1, 2, 3, 4, 6, 8, 12};           // an E2M1 magnitude times 2
constexpr int m2s(int code) { return code & 8 ? -M2[code & 7] : M2[code & 7]; }

// ---- the homes' layout. w1: tiles of 16 rows, a tile = 3 chunks of (8 blocks x 256 B, 128 B of scales); w2: pieces of 128 rows x 32 columns: 128 scale bytes, then 64 B a column
constexpr int cpos4(int r) { const int t = (r >> 4) & 7, i = r & 7, h = (r >> 3) & 1; return (2 * (t >> 1) + (i >> 2)) * 16 + (i & 3) * 4 + 2 * (t & 1) + h; }   // place of row r in its 128
constexpr int crow4(int p) { const int g = p >> 4, k = p & 15; return ((g & ~1) + ((k >> 1) & 1)) * 16 + (k & 1) * 8 + 4 * (g & 1) + (k >> 2); }                  // and back
constexpr size_t w1_code(int r, int c) {                   // nibble number of row r, column c
    const int g = r & 7, wd = (r >> 3) & 1, b = c >> 5, cc = c & 31, t = (cc >> 1) & 3, j = (cc & 1) << 2 | ((cc >> 4) & 1) << 1 | ((cc >> 3) & 1);
    return ((size_t)(r >> 4) * W1_TILE + (b >> 3) * W1_CHUNK + (b & 7) * 256 + (g * 4 + t) * 8 + wd * 4) * 2 + j;
}
constexpr size_t w1_scale(int r, int b) { return (size_t)(r >> 4) * W1_TILE + (b >> 3) * W1_CHUNK + 2048 + ((r & 7) * 4 + ((b & 7) >> 1)) * 4 + 2 * ((r >> 3) & 1) + (b & 1); }
constexpr size_t w2_piece(int r, int p) { return (size_t)((r >> 7) * NB2 + p) * W2_PIECE; }   // the piece of row r of 768 and piece p of 128
constexpr size_t w2_code(int r, int c) { return (w2_piece(r, c >> 5) + 128 + (c & 31) * 64) * 2 + cpos4(r & 127); }   // nibble number
constexpr size_t w2_scale(int r, int p) { return w2_piece(r, p) + cpos4(r & 127); }
inline int nib(const uint8_t* p, size_t n) { return (p[n >> 1] >> (4 * (n & 1))) & 15; }

// Compilers. GNU: GCC and clang (the vector forms, the builtins). Everything else (MSVC), or M5_LSTEP_PLAIN (the dry compile of the unit test's script): the scalar form only,
// nothing but standard C++ and <xmmintrin.h>. The results are the same bits.
#if defined(__GNUC__) && !defined(M5_LSTEP_PLAIN)
#define M5_LSTEP_GNU 1
#endif
// The value a float has after a round to a 16-bit float (to nearest even, as __float2half_rn on the card) and back: by bits, for every compiler (tested against _Float16 over every
// float where GCC has it: the unit test's --fp16)
inline float fp16_round(float v) {
    const uint32_t u = fbits(v), sg = u & 0x80000000u, a = u & 0x7fffffffu;
    if (a >= 0x7f800000u) return v;                        // an infinity, a NaN
    if (a >= 0x477ff000u) return bfloat(sg | 0x7f800000u); // from 65,520 on: the infinity
    if (a < 0x00800000u) return bfloat(sg);                // (a float below 2^-126: zero)
    const int e = (int)(a >> 23) - 127;                    // the value is m x 2^(e - 23), m of 24 bits
    const int drop = e >= -14 ? 13 : 13 + (-14 - e);       // bits below the 16-bit float's last one (11 bits from 2^-14 on; steps of 2^-24 below)
    if (drop > 24) return bfloat(sg);
    const uint32_t m = (a & 0x7fffffu) | 0x800000u, half = 1u << (drop - 1), rem = m & ((1u << drop) - 1u);
    uint32_t q = drop == 24 ? 0u : m >> drop;
    if (rem > half || (rem == half && (q & 1u))) q++;
    const float r = ldexpf((float)q, e - 23 + drop);       // exact: q has at most 12 bits
    return sg ? -r : r;
}
#if defined(__x86_64__) || defined(_M_X64)
inline int32_t rint32(float v) { return _mm_cvtss_si32(_mm_set_ss(v)); }   // one instruction; to nearest even
#else
inline int32_t rint32(float v) { return (int32_t)lrintf(v); }
#endif
// ---- the fine grid of a block of 32 inputs (kernels/step_gemv.cuh: grid14, on14)
// step: the block's step; q[i]: v[i] / step as an integer. Returns false if a value does not fit (fp16 ends at 65,520: the card computes with an infinity there; int16 for the products)
inline bool grid_block(const float* v, int n, float& step, int32_t* q) {
    float m = 0.f;
    for (int i = 0; i < n; i++) m = fmaxf(m, fabsf(v[i]));
    const int e = (int)((fbits(m) >> 23) & 255u);
    const uint32_t gb = (uint32_t)(e - 14 > 103 ? e - 14 : 103) << 23;
    step = bfloat(gb);
    const float inv = bfloat((254u << 23) - gb);
    bool ok = m < 65520.f;
    for (int i = 0; i < n; i++) {
        if (v[i] == 0.f) { q[i] = 0; continue; }           // (most activations)
        int32_t k = rint32(v[i] * inv);                    // the default rounding (to nearest even), as rintf on the card
        // the fp16 the mma gets (__floats2half2_rn behind the grid): a bf16 value has 8 significant bits and the grid only cuts bits below the block's step, so fp16 (11 bits, steps down
        // to 2^-24) holds every grid value as it is. Not assumed: a value with more than 11 bits takes the slow way through fp16
        const uint32_t a = (uint32_t)(k < 0 ? -k : k);
        if (a >> 11) {                                     // (never for inputs with 8 significant bits)
            uint32_t t = a;
            while (!(t & 1u)) t >>= 1;
            if (t >> 11) k = rint32(fp16_round((float)k * step) * inv);
        }
        q[i] = k;
        ok &= k >= -32767 && k <= 32767;
    }
    return ok;
}
// CUDA's tanhf below 0.6: the caller checks the range
constexpr float TANH_LOW = 0.6f;
inline float tanh_low(float x) {
    const float z = x * x, s = fmaf(fmaf(fmaf(z, bfloat(0x3c80f082u), -0.052303962409496307373f), z, 0.1331529766321182251f), z, -0.33332768082618713379f);
    return fmaf(x, s * z, x);
}
// act_out (kernels/step_gemv.cuh) of a w1 row sum s with the expert's weight; fine: set false if the card's tanhf leaves the polynomial for it
inline uint16_t act(float s, float ew, bool& fine) {
    const float x = s * 0.0625f;
    if (!(x > 0.f)) return f2b(0.f * ew);                  // fmaxf(0, 16 tanh) = 0 whatever branch (a NaN too: fmaxf drops it)
    if (!(x < TANH_LOW)) { fine = false; return 0; }
    const float a = 16.f * tanh_low(x);
    return f2b(a * a * ew);
}

#if defined(M5_LSTEP_GNU)
#define M5_LSTEP_INLINE inline __attribute__((always_inline))   // (the vector forms compile these for their own instructions: never a shared copy)
#elif defined(_MSC_VER)
#define M5_LSTEP_INLINE __forceinline
#else
#define M5_LSTEP_INLINE inline
#endif
// ---- the kernels' fp32 order behind the block sums. v[b] = the block's exact sum times its scale (2^(byte - 127)). F: float, or a vector of rows (the same operations on every row)
// w1: the row sum in front of the activation
template <class F> M5_LSTEP_INLINE F w1_order(const F* v, int arm) {
    if (arm == GDP) {                                      // Tc<F4, 1, 3>: a warp a chunk of 8 blocks, its lanes q = 0..3 hold pairs of blocks; then the three warps
        F s = v[0] - v[0];
        for (int w = 0; w < 3; w++) s = s + (((v[8 * w] + v[8 * w + 1]) + (v[8 * w + 2] + v[8 * w + 3])) + ((v[8 * w + 4] + v[8 * w + 5]) + (v[8 * w + 6] + v[8 * w + 7]))) * 16384.f;
        return s;
    }
    F rq[4];                                               // Tc<F4, 3, 1>: one warp, the three chunks one after the other in every lane, then the lanes
    for (int q = 0; q < 4; q++) { rq[q] = v[0] - v[0]; for (int c = 0; c < 3; c++) rq[q] = rq[q] + (v[8 * c + 2 * q] + v[8 * c + 2 * q + 1]); }
    return ((rq[0] + rq[1]) + (rq[2] + rq[3])) * 16384.f;
}
// w2: a row's part. nb pieces (128 on one card; a card of three has 43 or 42). v [nb rounded up to 8], zero behind nb
template <class F> M5_LSTEP_INLINE F w2_order(const F* v, int nb, int arm) {
    const int K = arm == GDP ? 8 : 4, NW = arm == GDP ? 6 : 4, nu = (nb + K - 1) / K;   // Col<F4, 8, 6> / Col<F4, 4, 4>: a unit = K pieces, warp w takes the units w, w + NW, ..
    const F zero = v[0] - v[0];
    F t = zero;
    for (int w = 0; w < NW; w++) {
        F s = zero;
        for (int u = w; u < nu; u += NW) {
            const F* z = v + K * u;
            if (arm == GDP) s = s + (((z[0] + z[1]) + (z[2] + z[3])) + ((z[4] + z[5]) + (z[6] + z[7]))) * 16384.f;
            else s = s + (((z[0] + z[1]) + (z[2] + z[3])) + (zero + zero)) * 16384.f;
        }
        t = t + s;
    }
    return t;
}
// (v[0] - v[0] is the zero the kernels start from, also for a v[0] of -0. An infinity or a NaN in v[0] makes it a NaN: the card's result is one too then.)

// ---- the reference: scalar, straight from the definitions, for any share of rows (r0, er: a card of three or four holds a share; one card: 0, 4096). W gives the weights:
//   int W::c1(int r, int c), W::c2(int r, int c): the 4-bit codes of w1 [4096][768] and w2 [768][4096]; int W::s1(int r, int b), W::s2(int r, int p): scale bytes of w1 [4096][24], w2 [768][128]
// lat: the row's 768 latents (bf16 values). Out, any may be null: rs [er] row sums of w1, a1 [er] activations, part [768]. Returns the flag
// card_act2: the card's own act2 (16 tanh(s / 16), squared, 0 below 0) for a row sum whose tanh input is 0.6 or more, as the lane asks the card for it; null: such a use is flagged
template <class W> uint8_t ref_use(const W& w, int r0, int er, const float* lat, float ew, int arm, float* rs, uint16_t* a1, float* part, float (*card_act2)(float) = nullptr) {
    int32_t xq[LATS]; float xs[NB1];
    bool inr = true;
    for (int b = 0; b < NB1; b++) inr &= grid_block(lat + 32 * b, 32, xs[b], xq + 32 * b);
    bool ok = true;
    static thread_local float A[ROWS];
    static thread_local uint16_t a16[ROWS];
    for (int r = 0; r < er; r++) {
        float v[NB1];
        for (int b = 0; b < NB1; b++) {
            int32_t s = 0;
            for (int c = 32 * b; c < 32 * b + 32; c++) s += xq[c] * m2s(w.c1(r0 + r, c));
            v[b] = ((float)s * (xs[b] * 0x1p-15f)) * e8((unsigned)w.s1(r0 + r, b));
        }
        const float s = w1_order(v, arm);
        if (rs) rs[r] = s;
        bool fine = true;
        a16[r] = act(s, ew, fine);
        if (!fine && card_act2) a16[r] = f2b(card_act2(s) * ew), fine = true;
        ok &= fine;
        A[r] = b2f(a16[r]);
    }
    if (a1) memcpy(a1, a16, sizeof(uint16_t) * er);
    if (!inr) return CARD_RANGE;
    if (!ok) return CARD_TANH;
    if (!part) return DONE;
    const int nb = (er + 31) / 32;
    static thread_local int32_t aq[ROWS]; float as[NB2];
    for (int p = 0; p < nb; p++) inr &= grid_block(A + 32 * p, er - 32 * p < 32 ? er - 32 * p : 32, as[p], aq + 32 * p);
    if (!inr) return CARD_RANGE;
    for (int r = 0; r < LATS; r++) {
        float v[NB2 + 8];
        for (int p = nb; p < NB2 + 8; p++) v[p] = 0.f;
        for (int p = 0; p < nb; p++) {
            int32_t s = 0;
            for (int c = 32 * p; c < 32 * p + 32 && c < er; c++) if (aq[c]) s += aq[c] * m2s(w.c2(r, r0 + c));
            v[p] = ((float)s * (as[p] * 0x1p-15f)) * e8((unsigned)w.s2(r, r0 / 32 + p));
        }
        part[r] = w2_order(v, nb, arm);
    }
    return DONE;
}
// the weights of an expert at its homes, for ref_use
struct HomeW {
    const uint8_t *w1, *w2;
    int c1(int r, int c) const { return nib(w1, w1_code(r, c)); }
    int s1(int r, int b) const { return w1[w1_scale(r, b)]; }
    int c2(int r, int c) const { return nib(w2, w2_code(r, c)); }
    int s2(int r, int p) const { return w2[w2_scale(r, p)]; }
};

// ---- the lane's forms (moe_lane_step.cpp): one use in parts that any thread may run
struct Use {
    const uint8_t *w1 = nullptr, *w2 = nullptr;           // the expert's halves at their homes, HALF bytes each
    const uint16_t* lat = nullptr;                        // the row's 768 latents as the router's job leaves them (bf16)
    float ew = 0.f;                                       // the expert's weight of the row
    int arm = GDP;
    float* part = nullptr;                                // out: 768 values; NaN if the use ends with another flag than DONE
    uint8_t* flag = nullptr;                              // out: DONE, or why the use could not be computed (then the reply must end with an error: nothing else computes it)
};
constexpr int W1_PARTS = 16, W2_PARTS = LATS / 128;       // w1 is cut into at most 16 runs of whole 16-row tiles; w2 into its 6 tiles of 128 rows
struct Work {                                             // a use in flight; begin .. mid .. w2 parts. About 60 KB
    Use u;
    alignas(32) int16_t xl[NB1][16], xh[NB1][16];         // the latents on the grid, block by block, in the order in which a row's 16 code bytes hold their columns (low nibbles, high nibbles)
    float xs[NB1];                                        // a block's step x 2^-15
    uint16_t a16[ROWS];                                   // the activations
    std::atomic<uint8_t> bad{0};                          // flags of the w1 parts
    std::atomic<int> left1{0};                            // w1 parts that have not returned
    bool live = false;                                    // behind the last w1 part: the use is not flagged, its w2 parts may run
    // rows of w1 whose tanh input is 0.6 or more (about one use in 6,700 has one): the card's own activation of their sums is asked for between the two lists (resolve)
    static constexpr int PEND = ROWS;                     // every row may be one (made-up inputs; real uses have one or two)
    std::atomic<int> np{0}; int prow[PEND]; float psum[PEND];
    bool need_act = false;                                // behind the last w1 part: the use waits for resolve()
    alignas(32) int16_t aq[ROWS];                         // the activations on their grid
    float as[NB2];
    uint8_t ncol[NB2], col[NB2][32];                      // the columns of a piece whose input is not zero
};
// begin(n): the latents onto the grid (cheap; the submitter's thread); w1 will run in n parts, 1 <= n <= W1_PARTS. w1_part(k, n): part k of n, on any thread; the part that returns
// last also puts the activations onto their grid and sets `live`; or `need_act` (rows with a tanh input from 0.6 on: the caller gets the card's act2 of psum[0 .. np) and calls
// resolve(), which sets `live`); or it ends the use (an input beyond fp16: fail(): part NaN, its flag written, no w2 part may run). So when all w1 parts of
// a list have returned, every use is live, waits for resolve, or has ended. w2_part(k): tile k of W2_PARTS; when all returned the result stands in u.part and the caller writes DONE.
// A use NEVER stays without a flag: the card's sum waits for the host's word, and the host writes it when every use has one.
void begin(Work& w, const Use& u, int n);
void w1_part(Work& w, int k, int n, Form f);
void w2_part(Work& w, int k, Form f);
void resolve(Work& w, const float* act2);                 // act2[i]: the card's act2(psum[i]), i < np
void fail(Work& w, uint8_t why);                          // the use ends: part NaN, flag = why (not DONE)
inline void done(Work& w) { *w.u.flag = DONE; }
// The uses of one layer of a step in flight, for a pool that calls fn(ctx, part) (lane::Lane::submit_calls): two lists of parts, the second when the first is ready
struct Batch {
    static constexpr int MAXU = 80;                       // ten experts x eight rows
    Work* w = nullptr;                                    // MAXU of them (about 5 MB), the owner's
    int n = 0, n1 = 1, nlive = 0, live[MAXU] = {};
    int errors = 0, asked = 0;                            // of the last mid(): uses that ended without a result; uses whose activations the card gave
    Form f = SCALAR;
    // threads: of the pool; w1 of a use is cut so that all uses together make about twice as many parts
    int begin(const Use* u, int n_, int threads, Form f_) {
        n = n_ < MAXU ? n_ : MAXU, f = f_, nlive = 0;
        n1 = n ? 2 * threads / n : 1, n1 = n1 < 1 ? 1 : n1 > W1_PARTS ? W1_PARTS : n1;
        for (int i = 0; i < n; i++) lstep::begin(w[i], u[i], n1);
        return n * n1;                                    // parts of the first list
    }
    static void call1(void* c, int p) { Batch& b = *(Batch*)c; w1_part(b.w[p / b.n1], p % b.n1, b.n1, b.f); }
    // behind the first list's ready word: parts of the second. act(ctx, s, a, n): the card's own act2 of n row sums (Engine::Impl::lane_act; blocking); without it such a use ends
    int mid(void (*act)(void*, const float*, float*, int) = nullptr, void* actx = nullptr) {
        nlive = errors = asked = 0;
        for (int i = 0; i < n; i++) {
            if (w[i].need_act) {
                if (!act) fail(w[i], CARD_TANH);
                else { float a[Work::PEND]; act(actx, w[i].psum, a, w[i].np.load()); resolve(w[i], a); asked++; }
            }
            if (w[i].live) live[nlive++] = i; else errors++;
        }
        return nlive * W2_PARTS;
    }
    static void call2(void* c, int p) { Batch& b = *(Batch*)c; w2_part(b.w[b.live[p / W2_PARTS]], p % W2_PARTS, b.f); }
    void end() { for (int i = 0; i < nlive; i++) done(b_w(live[i])); }   // behind the second list's ready word: the flags DONE; the flagged uses have theirs already
    Work& b_w(int i) { return w[i]; }
};
bool form_has(Form f);
Form form_best();                                         // the widest that runs here
const char* form_name(Form f);
}  // namespace lstep
}  // namespace m5
