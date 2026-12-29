// GEMM of a prefill chunk: many token rows times a weight matrix as the decode step stores it. Piece of kernels_base.cuh.
// Block = WB warps x 16 weight rows x up to 128 tokens; m16n8k16, m = weight rows, n = tokens. 64 columns at a time go
// through shared memory, weights and activations ahead of the products (cp.async, one barrier per tile). FP8 weights: the
// woven loop pf_weave_f8; the other formats unpack a tile and then multiply it.
// Weights become bf16 fragments without loss: E4M3 and E2M1 with their E8M0 scale folded in, INT8 as the bare integer;
// its group scale (one per 128 columns) is applied by rescaling the accumulators from one group to the next.
// Activations are bf16 rows in fragment layout (xperm): per 32 columns, 16-byte slot t holds the pairs at 2t, 8 + 2t,
// 16 + 2t, 24 + 2t, so one slot feeds two MMAs.
// How a format is stored is known only to PfW: the copy of a tile into its stage and the fragments of a block of 32
// columns. The routed w2 is stored by column and has a PfW of its own (F4C).
constexpr int PF_N = 16, PF_TOK = PF_N * 8;              // 8-token groups and tokens of a unit
constexpr int BR = 4;                                    // weight format: bf16 in row order (router, latent, indexer rows)
enum { P_RAW = 0, P_ADD = 1, P_EXP = 2, P_FP8 = 3, P_RD = 4, P_RAW16 = 5, P_ADD16 = 6, P_MAP = 7 };   // epilogues, see PfG
HD constexpr int xperm(int c) { return (c & ~31) | (((c >> 1) & 3) << 3) | (((c >> 3) & 3) << 1) | (c & 1); }
HD constexpr int xcol(int p) { return (p & ~31) | (((p >> 1) & 3) << 3) | (((p >> 3) & 3) << 1) | (p & 1); }
DI void cp16(void* s, const void* g) { asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"((unsigned)__cvta_generic_to_shared(s)), "l"(g) : "memory"); }
DI void cp8(void* s, const void* g) { asm volatile("cp.async.ca.shared.global [%0], [%1], 8;" ::"r"((unsigned)__cvta_generic_to_shared(s)), "l"(g) : "memory"); }
DI void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
DI void cp_wait() { asm volatile("cp.async.wait_all;" ::: "memory"); }
DI void bar_team(int team, int warps) { asm volatile("bar.sync %0, %1;" ::"r"(team), "r"(warps * 32) : "memory"); }   // (warps of a block that work together)
template <int N> DI void cp_wait_grp() { asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory"); }   // all groups but the last N
DI void ldm4(unsigned (&r)[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"((unsigned)__cvta_generic_to_shared(p)) : "memory");
}
DI void ldm4t(unsigned (&r)[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"((unsigned)__cvta_generic_to_shared(p)) : "memory");
}
DI unsigned bpair(float l, float h) { return (__float_as_uint(l) >> 16) | (__float_as_uint(h) & 0xffff0000u); }   // both exact in bf16

// ---- weight formats. TB: bytes of 16 rows x 32 columns; fin: what the folded constants leave for the end
template <int F> struct PfW {
    static constexpr int TB = tc_blk(F), WW = TB / 8;    // WW: 16-byte words per warp and tile of 64 columns
    static constexpr float fin = F == F8 ? 0x1p60f : F == F4 ? 0x1p63f : F == I8 ? 256.f : 1.f;
    DI static u64 chunk(int nb, int c) { return (u64)c * (8 * TB + tc_sc(F)); }
    DI static void issue(char* s, const char* w, int nb, int rows, int row0, int ks, int warp, int lane) {
        const char* g = w + (u64)(row0 / 16 + warp) * tc_tile(F, nb) + chunk(nb, ks >> 2) + (ks & 3) * 2 * TB;
        const int n = min(2, nb - 2 * ks) * (TB / 16);
        for (int i = lane; i < n; i += 32) cp16(s + warp * 2 * TB + i * 16, g + i * 16);
    }
    DI static uint4 scales(const char* w, int nb, int row0, int c, int warp, int lane) {   // of chunk c (256 columns), rows g and g + 8
        if (F == BF || c * 8 >= nb) return make_uint4(0, 0, 0, 0);
        const char* p = w + (u64)(row0 / 16 + warp) * tc_tile(F, nb) + chunk(nb, c) + min(8, nb - c * 8) * TB;
        if (F == I8) { const uint2 z = __ldcs((const uint2*)p + (lane >> 2)); return make_uint4(z.x, z.y, 0, 0); }
        return ldcs(p + (lane >> 2) * 16);
    }
    DI static float f8a(unsigned w) { return __int_as_float(((int)w >> 3) & 0x87f00000); }                          // sign 31, code 29..23
    DI static float f8b(unsigned w) { return __uint_as_float(((w << 1) & 0x80000000u) | ((w << 4) & 0x07f00000u)); }   // sign 30, code 22..16
    DI static float f4c(unsigned w) { return __int_as_float(((int)w >> 3) & 0x81c00000); }   // the fp16 value of format.cuh, pair4, in the high half
    // fragments of block b (0, 1) of the tile in stage s: a[0..3] for the first 16 columns, a[4..7] for the others
    DI static void frag(unsigned (&a)[8], const char* s, int b, int kb, const uint4& sc, int warp, int lane) {
        const char* p = s + (warp * 2 + b) * TB;
        const unsigned sw = (kb & 7) < 4 ? ((kb & 2) ? sc.y : sc.x) : ((kb & 2) ? sc.w : sc.z);
        const unsigned s0 = (sw >> (8 * (kb & 1))) & 255u, s1 = (sw >> (16 + 8 * (kb & 1))) & 255u;
        if (F == BF) {
            const uint4 x = ((const uint4*)p)[2 * lane], y = ((const uint4*)p)[2 * lane + 1];
            a[0] = x.x, a[1] = x.y, a[2] = x.z, a[3] = x.w, a[4] = y.x, a[5] = y.y, a[6] = y.z, a[7] = y.w;
        } else if (F == F4) {
            const uint2 x = ((const uint2*)p)[lane];
            const float e0 = e8(s0, 63), e1 = e8(s1, 63);
            unsigned w[2][4];
            tile4(x.x, x.y, w[0], w[1]);
#pragma unroll
            for (int j = 0; j < 8; j++) { const float e = (j & 1) ? e1 : e0; const unsigned z = w[j >> 2][j & 3]; a[j] = bpair(f4c(z << 16) * e, f4c(z) * e); }
        } else {
            const uint4 x = ((const uint4*)p)[lane];
            const unsigned w[4] = {x.x, x.y, x.z, x.w};
            const float e0 = F == F8 ? e8(s0, 60) : 0.f, e1 = F == F8 ? e8(s1, 60) : 0.f;
#pragma unroll
            for (int k = 0; k < 4; k++) {
                if (F == F8) a[2 * k] = bpair(f8a(w[k] << 16) * e0, f8a(w[k]) * e0), a[2 * k + 1] = bpair(f8b(w[k] << 16) * e1, f8b(w[k]) * e1);
                else a[2 * k] = bpair(deci(w[k], 0) - 1.5f, deci(w[k], 2) - 1.5f), a[2 * k + 1] = bpair(deci(w[k], 1) - 1.5f, deci(w[k], 3) - 1.5f);
            }
        }
    }
    DI static void step(const uint4& sc, int kb, float& a, float& b) {   // INT8: steps of rows g and g + 8
        const unsigned z = (kb & 4) ? sc.y : sc.x;
        a = fmaxf(lo(z), 1e-12f), b = fmaxf(hi(z), 1e-12f);   // a group of zeros has a step of about 1e-32
    }
};
template <> struct PfW<BR> {                             // rows in order: fragments through ldmatrix
    static constexpr int TB = 1024, WW = 128;
    static constexpr float fin = 1.f;
    DI static void issue(char* s, const char* w, int nb, int rows, int row0, int ks, int warp, int lane) {
        for (int i = lane; i < 128; i += 32) {
            const int r = i >> 3, c = i & 7, row = min(row0 + warp * 16 + r, rows - 1);
            if (c < (nb - 2 * ks) * 4) cp16(s + (warp * 128 + r * 8 + (c ^ (r & 7))) * 16, w + (u64)row * nb * 64 + (ks * 8 + c) * 16);
        }
    }
    DI static uint4 scales(const char*, int, int, int, int, int) { return make_uint4(0, 0, 0, 0); }
    DI static void frag(unsigned (&a)[8], const char* s, int b, int, const uint4&, int warp, int lane) {
        const int m = lane >> 3, r = (lane & 7) + 8 * (m & 1);
        unsigned z[4];
#pragma unroll
        for (int k = 0; k < 2; k++) {
            ldm4(z, s + (warp * 128 + r * 8 + ((b * 4 + 2 * k + (m >> 1)) ^ (r & 7))) * 16);
#pragma unroll
            for (int j = 0; j < 4; j++) a[4 * k + j] = z[j];
        }
    }
    DI static void step(const uint4&, int, float& a, float& b) { a = b = 1.f; }
};

// Expert w2 by column (step_gemv_col.cuh): the same bytes go through the same stage, [64 columns][2 tiles of 128 rows][4 x 16 B for two 16-row
// tiles each, slots staggered over the banks]; the transposing load gives a lane the halves of its column pairs, as a word of the tile form.
constexpr int F4C = 5;
template <> struct PfW<F4C> {
    static constexpr int TB = 256, WW = 32;
    static constexpr float fin = 0x1p63f;
    DI static void issue(char* s, const char* w, int nb, int rows, int row0, int ks, int warp, int lane) {
        const int i = warp * 32 + lane, c = i >> 3, rt = (i >> 2) & 1;
        if (c < (nb - 2 * ks) * 32) cp16(s + (i ^ (c & 7)) * 16, w + (u64)((row0 / 128 + rt) * nb + 2 * ks + (c >> 5)) * cpiece(F4) + 128 + (c & 31) * 64 + (i & 3) * 16);
    }
    DI static uint4 scales(const char* w, int nb, int row0, int c, int warp, int lane) {
        unsigned v[4] = {0u, 0u, 0u, 0u};
        const int r = row0 + warp * 16 + (lane >> 2);
#pragma unroll
        for (int b = 0; b < 8; b++) if (c * 8 + b < nb) {    // rows r and r + 8 are neighbours
            const unsigned z = *(const unsigned short*)(w + (u64)((r >> 7) * nb + c * 8 + b) * cpiece(F4) + cpos(F4, r & 127));
            v[b >> 1] |= ((z & 255u) | (z >> 8) << 16) << (8 * (b & 1));
        }
        return make_uint4(v[0], v[1], v[2], v[3]);
    }
    DI static void frag(unsigned (&a)[8], const char* s, int b, int kb, const uint4& sc, int warp, int lane) {
        const int j = warp & 1;
        const unsigned sw = (kb & 7) < 4 ? ((kb & 2) ? sc.y : sc.x) : ((kb & 2) ? sc.w : sc.z);
        const float e0 = e8((sw >> (8 * (kb & 1))) & 255u, 63), e1 = e8((sw >> (16 + 8 * (kb & 1))) & 255u, 63);
        unsigned x[4];
        ldm4t(x, s + ((b * 32 + lane) * 8 + ((warp >> 1) ^ (lane & 7))) * 16);
#pragma unroll
        for (int k = 0; k < 4; k++) {                    // column pairs 2t + 8k: rows g and g + 8
            unsigned w[4];
            pair4(x[k], w);                              // both rows of the first tile, then of the second
            const unsigned u = w[2 * j], v = w[2 * j + 1];
            a[2 * k] = bpair(f4(u << 16) * e0, f4(u) * e0), a[2 * k + 1] = bpair(f4(v << 16) * e1, f4(v) * e1);
        }
    }
    DI static float f4(unsigned w) { return PfW<F4>::f4c(w); }
    DI static void step(const uint4&, int, float& a, float& b) { a = b = 1.f; }
};

// The output projection of a GDP mixer over the heads of all cards (Layer::fwo: every card's Layer::wo, one behind the other in card order): the owner of a token computes it whole (Prefill::coll).
// Its inputs come in pieces too, PfG::xg. scales(): of a group of 128 columns, not of a chunk, as a piece of 4 cards ends in the middle of a chunk
constexpr int I8S = 6;
template <int C> struct PfWS {                             // C: cards
    static constexpr int NB = SHAPE<C>.GOR / 32, HP = NB / 2, TB = tc_blk(I8), WW = TB / 8;   // of a piece: blocks of 32 columns, tiles of 64
    static constexpr float fin = PfW<I8>::fin;
    static constexpr u64 PB = (u64)H / 16 * tc_tile(I8, NB);   // bytes of a piece
    static_assert(NB % 4 == 0, "whole groups of 128 columns per card");
    DI static void issue(char* s, const char* w, int, int rows, int row0, int ks, int warp, int lane) { PfW<I8>::issue(s, w + ks / HP * PB, NB, rows, row0, ks % HP, warp, lane); }
    DI static uint4 scales(const char* w, int, int row0, int u, int warp, int lane) {
        const int g = u / (HP / 2), v = u % (HP / 2);
        if (g >= C) return make_uint4(0, 0, 0, 0);
        const uint4 z = PfW<I8>::scales(w + g * PB, NB, row0, v >> 1, warp, lane);
        return make_uint4(v & 1 ? z.y : z.x, 0, 0, 0);
    }
    DI static void frag(unsigned (&a)[8], const char* s, int b, int kb, const uint4& sc, int warp, int lane) { PfW<I8>::frag(a, s, b, kb, sc, warp, lane); }
    DI static void step(const uint4& sc, int, float& a, float& b) { PfW<I8>::step(sc, 0, a, b); }
};

// The cards' sums of squares of a row (PfG::ts), in card order; ts[1] = 0: ts[0] has the whole sum (Prefill::s3_own)
template <int C, class P> DI float ts_sum(const P& p, int i) {
    if constexpr (C == 1) return p.ts[0][i];
    else if constexpr (C == 2) return p.ts[1] ? p.ts[0][i] + p.ts[1][i] : p.ts[0][i];
    else if constexpr (C == 3) return p.ts[1] ? p.ts[0][i] + p.ts[1][i] + p.ts[2][i] : p.ts[0][i];
    else { static_assert(C == 4); return p.ts[1] ? p.ts[0][i] + p.ts[1][i] + p.ts[2][i] + p.ts[3][i] : p.ts[0][i]; }
}
struct PfG {
    const char* w; u64 estride; int rows, nb;            // weights; bytes per expert
    const bf16* x; int ldx; const int* xi;               // activations, elements per row; xi: row of x of a sorted row (or 0)
    int T, units, slabs;                                 // dense: token rows; grid = units x slabs
    const int *ul, *nu; int utok = PF_TOK;               // experts: unit list {expert, first sorted row, rows}, its length, most rows of a unit
    void* y; int ldy, c0;                                // output rows; first column
    const float* ew;                                     // P_EXP: weight of a sorted row
    float tn;                                            // P_ADD, ts != 0: row factor 1 / sqrt(sum ts / tn + 1e-5)
    bf16* y2; int nr;                                    // P_RD: rows from nr on go to y2 in bf16 fragment layout
    const unsigned* map;                                 // P_MAP: where every row goes, in bytes from the token's place y + ldy bytes x token; 0x80000000: as bf16, else fp32
    int fq;
    // INT8 form (prefill_gemm8.cuh): inputs in bytes and their row stride, factors of w1's rows by unit (then xi is by unit too: k_pf_plan), exponents of w2's [row][16]; outputs of
    // w1 and their exponents; row scales of the weights
    const float* add;
    const char* w2; const bf16* x2; int nb2;             // JOIN: a second matrix (bf16 rows in order, LATR columns of it after LATR columns) and its inputs [T][32 nb2]; its sums get the row factor of ts
    const char* x8; int ldx8; const float2* fu; const unsigned char* xe; char* y8; unsigned char* ye; const unsigned char* lo;
    const char* am; int a0, an;                          // experts a0 .. a0 + an - 1 lie at `am`: copied there ahead of their layer (Prefill::bring). XTAB (moe_tab.cuh): am is the layer's table, a0 the half (0: w1, 1: w2), an 0; one card: an is the piece of EXH of w2's columns (k_pf_exp2)
    // by card, at the end: the places of all others are the same for any number of them
    const float* ts[MAXCARDS];                           // sums of squares of the rows, see tn
    const bf16* xg[MAXCARDS];                            // I8S: inputs of the columns of every card, rows of GOR values
};
constexpr unsigned PF_LANE = 0xfffe;                     // XTAB, a table word during one block of a prompt: this expert's units are not the card's in this block (the processor lane, prefill_lane.cuh)
// From p.w to the weights of an expert. places: the experts lie by a table (moe_tab.cuh). ahead: a run of them may have been copied to p.am in front of their layer (two cards: ahead_most, moe_cold.h)
template <int C> constexpr bool PF_PLACES = by_place(SHAPE<C>);
template <int C> DI u64 expert_off(const PfG& p, unsigned e) {
    if constexpr (PF_PLACES<C>) return (u64)((const unsigned short*)p.am)[2 * e + p.a0] * p.estride;   // by place: read when the block starts; the host changes the table only between the blocks of a chunk
    if constexpr (SHAPE<C>.swaps) { const unsigned i = e - (unsigned)p.a0; if (i < (unsigned)p.an) return (u64)(p.am - p.w) + (u64)i * p.estride; }
    return (u64)e * p.estride;
}
// The token groups of a tile, four behind one test: the loads of a run first, then its products, first half of a slot before the second. A test, a branch and an address per
// group were half of the instructions, and the kernels are bound by those. Groups past the last token are zeros in the stage and nobody reads their sums
template <int STR, int N = PF_N, class A, class B> DI void pf_run4(const uint4* xq, int nt, A&& first, B&& second) {
#pragma unroll
    for (int q = 0; q < N; q += 4) {
        if (q >= nt) break;
        uint4 v[4];
#pragma unroll
        for (int i = 0; i < 4; i++) v[i] = xq[(q + i) * STR];
#pragma unroll
        for (int i = 0; i < 4; i++) first(q + i, v[i]);
#pragma unroll
        for (int i = 0; i < 4; i++) second(q + i, v[i]);
    }
}
HD constexpr int pf_smem(int F, int WB, int TOK = PF_TOK) { return 2 * (TOK * 128 + WB * 2 * (F == BR ? 1024 : F == F4C ? 256 : tc_blk(F))) + TOK * 4; }
// P_RAW: y = fp32 sums. P_ADD: y += sums (times the row factor). P_EXP: bf16 squared ReLU times the expert weight, P_FP8: the
// same rounded to block FP8 over 32 rows (the input of w2), both in fragment layout. P_RD: router rows fp32, latents bf16.
// P_MAP: fp32 or bf16 values to the places of a table: what the owner of a token makes for all cards (Prefill::packet).
// JOIN: latent up in the same launch as the shared w2, in the same accumulators: they are divided by the row factor between the two.
// P_RAW16, P_ADD16: the finished partials of a token as they travel, int16 with a step per 32 columns (error about 3e-5 of the block): rows of LK16 bytes,
// H values, then H / 32 steps in bf16. The maximum is taken on the bits, so NaN or Inf makes the step Inf and the owner of the row sees it (also for a value of 0). P_ADD16 adds
// to the fp32 rows in `add`.
constexpr int LK16 = H * 2 + H / 32 * 2, LT16 = LAT * 2 + LAT / 32 * 2;   // LT16: the experts' sums of a token, the same way (k_pf_sum10q)
static_assert(LK16 % 16 == 0 && LT16 % 16 == 0);
// Also run by tests/mistral5_layout_unit.cpp. The larger magnitude of two values as bits; the step of a block from the bits of its largest one; a value at the owner
DI unsigned lk_mag(float u, float v) { return min(max(__float_as_uint(u) & 0x7fffffffu, __float_as_uint(v) & 0x7fffffffu), 0x7f800000u); }   // NaN travels as Inf: 0x7fffffff would round up to -0
DI bf16 lk_step(unsigned bits) { const float m = __uint_as_float(bits); return (bf16)((__float_as_uint((m < 1e-30f ? 1e-30f : m) / 32767.f) + 0xffffu) >> 16); }   // rounded up; Inf stays
DI float lk_val(unsigned z, float s) { return (float)(short)z * s; }
// ---- woven loops: a step of 32 columns unpacks the weights of the NEXT 32 between the products of its own, so that tensor cores and integer pipe work at the same time. Unpacking
// first and products after it made the two add up, because the warps of a block do the same thing at the same time. ptxas does the weaving; it stays within 128 registers (two
// blocks per SM) because `after` holds the loads of a run of token groups back until an earlier product is done, else it loads all runs first
DI unsigned opaque(unsigned x) { unsigned y; asm volatile("mov.b32 %0, %1;" : "=r"(y) : "r"(x)); return y; }
DI unsigned after(unsigned x, int c, unsigned zero) { unsigned r; asm("lop3.b32 %0, %1, %2, %3, 0x78;" : "=r"(r) : "r"(x), "r"(c), "r"(zero)); return r; }   // x ^ (c & zero)
DI unsigned sm32(const void* p) { return (unsigned)__cvta_generic_to_shared(p); }
template <int O> DI unsigned lds1(unsigned a) { unsigned r; asm volatile("ld.shared.b32 %0, [%1 + %2];" : "=r"(r) : "r"(a), "n"(O)); return r; }
template <int O> DI uint2 lds2(unsigned a) { uint2 r; asm volatile("ld.shared.v2.b32 {%0, %1}, [%2 + %3];" : "=r"(r.x), "=r"(r.y) : "r"(a), "n"(O)); return r; }
template <int O> DI uint4 lds4(unsigned a) { uint4 r; asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4 + %5];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "r"(a), "n"(O)); return r; }
DI void cp16s(unsigned s, const void* g) { asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(s), "l"(g) : "memory"); }
DI uint4 ldg4(const char* p) { uint4 r; asm volatile("ld.global.nc.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p)); return r; }
// FP8 fragments of 32 columns: a lane's word w makes the bf16 pairs a (row g) and b (row g + 8). A pair of codes is a pair of fp16 values * 2^8 (subnormals too), which the float
// pipe widens and scales: 7 integer instructions a word instead of 15. e0, e1: scales of the two rows; the sums come out 2^8 too small
DI unsigned f8_scaled(unsigned h, float e) {             // two fp16 -> bf16 pair, times e
    float l, u;
    asm("{ .reg .f16 l, h; mov.b32 {l, h}, %2; cvt.f32.f16 %0, l; cvt.f32.f16 %1, h; }" : "=f"(l), "=f"(u) : "r"(h));
    return __byte_perm(__float_as_uint(l * e), __float_as_uint(u * e), 0x7632u);
}
DI void f8_piece(unsigned& a, unsigned& b, unsigned w, float e0, float e1) {
    a = f8_scaled(w & 0xBF80BF80u, e0), b = f8_scaled(((w << 1) & 0x80008000u) | ((w << 7) & 0x3F803F80u), e1);   // pair8 (format.cuh)
}
constexpr float F8_FIN = 256.f;
// The products of FP8 weights in fragment order with the bf16 rows p.x: adds to c. A turn is 4 blocks of 32 columns, two passes; nb: 4 n + 2, + 3 or + 4 blocks.
// xs: two stages of activations (64 columns), behind them four of weights (a block each, block b in stage b mod 4, copied by its own warp two to three blocks ahead)
template <int WB, int N> DI void pf_weave_f8(const PfG& p, int o, int cnt, int row0, bool live, float (&c)[N][4], char* xs) {
    constexpr int TOK = N * 8, T = WB * 32, XB = TOK * 128, PS = TOK * 8 / T, SW = WB * 512;   // PS: 16-byte slots of a tile that a thread copies
    static_assert(PS * T == TOK * 8 && T % 16 == 0);
    const int q0 = threadIdx.x, lane = q0 & 31, warp = q0 >> 5, g = lane >> 2, t = lane & 3, nb = p.nb, k0 = q0 >> 3, j0 = q0 & 7;
    const bf16* x0 = p.x + (size_t)(o + k0) * p.ldx + j0 * 8;
    const size_t dx = (size_t)(T / 8) * p.ldx;
    const unsigned s0 = sm32(xs), xo = s0 + (q0 ^ ((k0 & 1) << 2)) * 16, zero = opaque(0), wo = s0 + 2 * XB + q0 * 16;   // wo: a lane's 16 bytes of the warp's block, written and read by it
    unsigned xr = s0 + (g * 8 + (t ^ ((g & 1) << 2))) * 16;   // a lane's slot of the block at hand
    bool h[PS];
#pragma unroll
    for (int i = 0; i < PS; i++) h[i] = k0 + i * (T / 8) < cnt;
    auto tile = [&](int st, const bf16* s, bool two) {
        if (two || j0 < 4)
#pragma unroll
            for (int i = 0; i < PS; i++) if (h[i]) cp16s(xo + st * XB + i * T * 16, s + i * dx);
    };
    const char* pl = p.w + (u64)(row0 / 16 + warp) * tc_tile(F8, nb) + lane * 16;   // the turn's first block
    // scale word of a pair of blocks, q: the first block of its turn, tt: the turn, h: which pair of it
    auto scale = [&](const char* q, int tt, int h) { return *(const unsigned*)(q - lane * 16 + (min(8, nb - (tt >> 1) * 8) - (tt & 1) * 4) * 512 + g * 16 + (tt & 1) * 8 + h * 4); };
    unsigned A[2][8], sa = 0, sb = 0;                    // sa, sb: scale words of the first and second pair of a turn
    tile(0, x0, true);
    if (live) {
        cp16s(wo + SW, pl + 512);
        if (nb > 2) cp16s(wo + 2 * SW, pl + 1024);
    }
    cp_commit();
    if (live) {
        const uint4 v = ldg4(pl);
        sa = scale(pl, 0, 0), sb = scale(pl, 0, 1);
        const float e0 = e8(sa & 255u, 0), e1 = e8((sa >> 16) & 255u, 0);
        f8_piece(A[0][0], A[0][1], v.x, e0, e1), f8_piece(A[0][2], A[0][3], v.y, e0, e1), f8_piece(A[0][4], A[0][5], v.z, e0, e1), f8_piece(A[0][6], A[0][7], v.w, e0, e1);
    }
    auto run = [&]<int R>() {
        // block B of the turn: its products, the fragments of block B + 1 (s: its scale word)
        auto step = [&]<int B, int... Q>(unsigned s, std::integer_sequence<int, Q...>) {
            constexpr int NB = (B & 1) ^ 1;
            const float e0 = e8((s >> (8 * NB)) & 255u, 0), e1 = e8((s >> (16 + 8 * NB)) & 255u, 0);
            ([&] {
                const int dep = Q ? (int)__float_as_uint(c[Q * 4 - 2][0]) : 0;
                const unsigned xq = Q ? after(xr, dep, zero) : xr, wq = Q ? after(wo, dep, zero) : wo;
                const uint4 v[4] = {lds4<(B >> 1) * XB + Q * 4096>(xq), lds4<(B >> 1) * XB + Q * 4096 + 1024>(xq), lds4<(B >> 1) * XB + Q * 4096 + 2048>(xq), lds4<(B >> 1) * XB + Q * 4096 + 3072>(xq)};
                unsigned(&n)[8] = A[NB];
                if constexpr (0 * R / 4 == Q) f8_piece(n[0], n[1], lds1<((B + 1) & 3) * SW + 0>(wq), e0, e1);
                if constexpr (1 * R / 4 == Q) f8_piece(n[2], n[3], lds1<((B + 1) & 3) * SW + 4>(wq), e0, e1);
                if constexpr (2 * R / 4 == Q) f8_piece(n[4], n[5], lds1<((B + 1) & 3) * SW + 8>(wq), e0, e1);
                if constexpr (3 * R / 4 == Q) f8_piece(n[6], n[7], lds1<((B + 1) & 3) * SW + 12>(wq), e0, e1);
                const unsigned(&a)[8] = A[B & 1];
                const unsigned a0[4] = {a[0], a[1], a[2], a[3]}, a1[4] = {a[4], a[5], a[6], a[7]};
#pragma unroll
                for (int i = 0; i < 4; i++) mma_bf(c[Q * 4 + i], a0, v[i].x, v[i].y);
#pragma unroll
                for (int i = 0; i < 4; i++) mma_bf(c[Q * 4 + i], a1, v[i].z, v[i].w);
            }(), ...);
            xr ^= 64;
        };
        using Rs = std::make_integer_sequence<int, R>;
        x0 += 64;
        for (int kb = 0; kb < nb; kb += 4) {
            const bool next = kb + 4 < nb;
            const char* pn = pl + ((kb & 4) ? 2048 + 128 : 2048);   // the scales of 256 columns follow their codes
            if (kb) { cp_wait(); __syncthreads(); }      // the tile is in its stage and every warp has left the one before
            if (kb + 2 < nb) tile(1, x0, kb + 3 < nb);
            if (live) {
                if (kb + 3 < nb) cp16s(wo + 3 * SW, pl + 1536);
                if (next) cp16s(wo, pn);
            }
            cp_commit();
            if (live) {
                step.template operator()<0>(sa, Rs());
                if (next) sa = scale(pn, (kb >> 2) + 1, 0);
                step.template operator()<1>(sb, Rs());
            }
            if (kb + 2 >= nb) break;
            cp_wait();
            __syncthreads();
            if (next) tile(0, x0 + 64, kb + 5 < nb);
            if (live) {
                if (next) cp16s(wo + SW, pn + 512);
                if (kb + 6 < nb) cp16s(wo + 2 * SW, pn + 1024);
            }
            cp_commit();
            if (live) {
                step.template operator()<2>(sb, Rs());
                if (kb + 6 < nb) sb = scale(pn, (kb >> 2) + 1, 1);
                if (kb + 3 < nb) step.template operator()<3>(sa, Rs());
            }
            x0 += 128, pl = pn;
        }
    };
    cp_wait();
    __syncthreads();
    if (N > 12 && cnt > 96) run.template operator()<N / 4>(); else if (N > 8 && cnt > 64) run.template operator()<3>(); else if (N > 4 && cnt > 32) run.template operator()<2>(); else run.template operator()<1>();
}
// WB, N: warps of 16 rows and groups of 8 tokens of a block, chosen per launch (Prefill::shaped_as): large blocks for full lanes, small ones for a short lane that would not fill the card
// A token's row of router values: NEXP fp32 values in the order of the experts, then its latents in bf16 and fragment layout. Places for P_MAP
constexpr int RTB = NEXP * 4 + LAT * 2;
HD constexpr unsigned rt_expert(int e) { return e * 4; }
HD constexpr unsigned rt_latent(int c) { return 0x80000000u | (NEXP * 4 + xperm(c) * 2); }
DI void map_put(char* y, unsigned m, float v) { if (m >> 31) *(bf16*)(y + (m & 0x7fffffffu)) = f2b(v); else *(float*)(y + m) = v; }
// Blocks an SM shall hold, a bound on the registers: the woven loops lose more with one block than they win with free registers
HD constexpr int pf_per(int F, int WB, bool JOIN, int N) { return F != F8 || N * 256 % (WB * 128) ? 1 : N == 4 ? 24 / WB : 16 / WB; }
// C: the number of cards; 0: this form does not depend on it (pf_free), it is compiled once, with the host code
HD constexpr bool pf_free(int F, int EP, bool JOIN) { return !JOIN && F != I8S && F != F4 && F != F4C && (EP == P_RAW || EP == P_FP8 || EP == P_RAW16 || EP == P_MAP); }
template <int C, int F, int WB, int EP, bool JOIN, int N = PF_N> __global__ void __launch_bounds__(WB * 32, pf_per(F, WB, JOIN, N)) k_pf_gemm(const __grid_constant__ PfG p) {
    extern __shared__ __align__(16) char sm[];
    static_assert(!C == pf_free(F, EP, JOIN));
    using W = std::conditional_t<F == I8S, PfWS<C ? C : 1>, PfW<F == I8S ? I8 : F>>;
    constexpr int GOR = C ? SHAPE<C ? C : 1>.GOR : 0, LATR_C = C ? SHAPE<C ? C : 1>.LATR : 32;
    constexpr int TOK = N * 8, T = WB * 32, XB = TOK * 128, SB = WB * 2 * W::TB;
    const int bi = blockIdx.x, lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3, nb = p.nb;
    const int unit = p.ul ? bi / p.slabs : bi % p.units, slab = p.ul ? bi % p.slabs : bi / p.units;
    int o = unit * p.utok, cnt = min(p.utok, p.T - o);
    const char* w = p.w;
    if (p.ul) {
        if (unit >= *p.nu) return;
        if constexpr ((PF_PLACES<C> || SHAPE<C>.swaps) && (F == F4 || F == F4C)) w += expert_off<C>(p, p.ul[3 * unit]); else w += (u64)p.ul[3 * unit] * p.estride;
        o = p.ul[3 * unit + 1], cnt = p.ul[3 * unit + 2];
    }
    const int row0 = slab * WB * 16, nt = (cnt + 7) >> 3, NK = (nb + 1) >> 1;
    const bool live = row0 + warp * 16 < p.rows;
    char *xs = sm, *ws = sm + 2 * XB;
    int* xr = (int*)(ws + 2 * SB);
    float* mx = (float*)xs;                              // P_FP8: maxima [warp][token], in the stages once every warp is through
    if (p.xi) {
        if (threadIdx.x < TOK) xr[threadIdx.x] = threadIdx.x < cnt ? p.xi[o + threadIdx.x] : 0;
        __syncthreads();
    }
    for (int q = threadIdx.x; q < 2 * TOK * 8; q += T) if ((q >> 3) % TOK >= cnt) ((uint4*)xs)[q] = make_uint4(0, 0, 0, 0);
    auto issue = [&](int ks) {
        const int st = ks & 1, nc = min(8, (nb - 2 * ks) * 4);
        for (int q = threadIdx.x; q < cnt * 8; q += T) {
            const int k = q >> 3, j = q & 7;
            char* d = xs + st * XB + (k * 8 + (j ^ ((k & 1) << 2))) * 16;
            if constexpr (F == I8S) cp16(d, p.xg[ks / W::HP] + (size_t)(o + k) * GOR + (ks % W::HP * 8 + j) * 8);
            else if (j < nc) cp16(d, p.x + (size_t)(p.xi ? xr[k] : o + k) * p.ldx + (ks * 8 + j) * 8);
        }
        if (live) W::issue(ws + st * SB, w, nb, p.rows, row0, ks, warp, lane);
        cp_commit();
    };
    float c[N][4];
#pragma unroll
    for (int i = 0; i < N; i++)
#pragma unroll
        for (int j = 0; j < 4; j++) c[i][j] = 0.f;
    float qa = 1.f, qb = 1.f;
    constexpr bool WOVEN = F == F8 && TOK * 8 % T == 0;
    if constexpr (WOVEN) pf_weave_f8<WB, N>(p, o, cnt, row0, live, c, xs);
    else issue(0);
    uint4 sc = make_uint4(0, 0, 0, 0), sn = sc;
    if (!WOVEN && live) sn = W::scales(w, nb, row0, 0, warp, lane);
    for (int ks = WOVEN ? NK : 0; ks < NK; ks++) {
        cp_wait();
        __syncthreads();   // tile ks is in its stage and every warp has left the other one
        if (ks + 1 < NK) issue(ks + 1);
        if (!live) continue;
        if constexpr (F == I8S) { if (!(ks & 1)) sc = sn, sn = W::scales(w, nb, row0, (ks >> 1) + 1, warp, lane); }
        else if ((ks & 3) == 0) sc = sn, sn = W::scales(w, nb, row0, (ks >> 2) + 1, warp, lane);
        if ((F == I8 || F == I8S) && (ks & 1) == 0) {
            float a, b;
            W::step(sc, 2 * ks, a, b);
            const float ra = qa / a, rb = qb / b;
#pragma unroll
            for (int i = 0; i < N; i++) c[i][0] *= ra, c[i][1] *= ra, c[i][2] *= rb, c[i][3] *= rb;
            qa = a, qb = b;
        }
        const char *xt = xs + (ks & 1) * XB, *wt = ws + (ks & 1) * SB;
#pragma unroll
        for (int b = 0; b < 2; b++) {
            if (2 * ks + b >= nb) break;
            unsigned a[8];
            W::frag(a, wt, b, 2 * ks + b, sc, warp, lane);
            const unsigned a0[4] = {a[0], a[1], a[2], a[3]}, a1[4] = {a[4], a[5], a[6], a[7]};
            const uint4* xq = (const uint4*)xt + g * 8 + ((b * 4 + t) ^ ((g & 1) << 2));
            pf_run4<64, N>(xq, nt, [&](int i, const uint4& v) { mma_bf(c[i], a0, v.x, v.y); }, [&](int i, const uint4& v) { mma_bf(c[i], a1, v.z, v.w); });
        }
    }
    float fa = (WOVEN ? F8_FIN : W::fin) * qa, fb = (WOVEN ? F8_FIN : W::fin) * qb;
    if constexpr (JOIN) {
        // bf16 rows in order, 32 columns per step: the stages are then no larger than those of the FP8 matrix, and two blocks fit on an SM
        constexpr int XH = TOK * 64, UH = WB * 1024;
        static_assert(UH <= SB);
        float2* rf = (float2*)(xs + 2 * XH);             // per token: the row factor's inverse, the row factor
        auto more = [&](int kb) {
            char *d = xs + (kb & 1) * XH, *u = ws + (kb & 1) * UH;
            for (int q = threadIdx.x; q < cnt * 4; q += T) cp16(d + q * 16, p.x2 + (size_t)(o + (q >> 2)) * p.nb2 * 32 + (kb * 4 + (q & 3)) * 8);
            for (int i = lane; i < 64; i += 32) {        // [warp][row][slot of 8 columns, staggered over the banks]
                const int z = i >> 2, h = i & 3, row = min(row0 + warp * 16 + z, p.rows - 1);
                constexpr int UB = LATR_C / 32;          // latent up: a card's columns, then the next card's (Layer::fup), H rows each
                cp16(u + (warp * 64 + z * 4 + (h ^ ((z >> 1) & 3))) * 16, p.w2 + (u64)(kb / UB * H + row) * UB * 64 + (kb % UB * 4 + h) * 16);
            }
            cp_commit();
        };
        __syncthreads();                                 // the stages are free
        for (int k = threadIdx.x; k < TOK; k += T) { const float q = ts_sum<C>(p, o + min(k, cnt - 1)) / p.tn + 1e-5f, f = rsqrtf(q); rf[k] = make_float2(q * f, f); }
        more(0);
        for (int kb = 0; kb < p.nb2; kb++) {
            cp_wait();
            __syncthreads();
            if (kb == 0)
#pragma unroll
                for (int i = 0; i < N; i++)
#pragma unroll
                    for (int j = 0; j < 2; j++) { const float f = rf[i * 8 + 2 * t + j].x; c[i][j] *= fa * f, c[i][2 + j] *= fb * f; }
            if (kb + 1 < p.nb2) more(kb + 1);
            const char* u = ws + (kb & 1) * UH;
            const int z = (lane & 7) + (lane & 8);       // a lane's row of its tile; tiles: rows 0-7 / 8-15, slots h / h + 2
            unsigned a0[4], a1[4];
            ldm4(a0, u + (warp * 64 + z * 4 + ((lane >> 4) ^ ((z >> 1) & 3))) * 16);
            ldm4(a1, u + (warp * 64 + z * 4 + ((2 + (lane >> 4)) ^ ((z >> 1) & 3))) * 16);
            const uint4* xq = (const uint4*)(xs + (kb & 1) * XH) + lane;
            pf_run4<32, N>(xq, nt, [&](int i, const uint4& v) { mma_bf(c[i], a0, v.x, v.y); }, [&](int i, const uint4& v) { mma_bf(c[i], a1, v.z, v.w); });
        }
#pragma unroll
        for (int i = 0; i < N; i++)
#pragma unroll
            for (int j = 0; j < 2; j++) { const float f = rf[i * 8 + 2 * t + j].y; c[i][j] *= f, c[i][2 + j] *= f; }
        fa = fb = 1.f;
    }
    const int r = row0 + warp * 16 + g;                  // rows r and r + 8, tokens 8 i + 2 t + j
    if (EP == P_EXP || EP == P_FP8) {
#pragma unroll
        for (int i = 0; i < N; i++)
#pragma unroll
            for (int j = 0; j < 4; j++) c[i][j] = act2(c[i][j] * (j < 2 ? fa : fb));
    }
    if (EP == P_FP8) {                                   // a block of 32 rows = two warps
        __syncthreads();
#pragma unroll
        for (int q = 0; q < N; q += 4) {
            if (q >= nt) break;
            float m[8];
#pragma unroll
            for (int i = 0; i < 8; i++) { const float* z = c[q + (i >> 1)] + (i & 1); m[i] = live ? fmaxf(z[0], z[2]) : 0.f; }
#pragma unroll
            for (int s = 4; s < 32; s <<= 1)
#pragma unroll
                for (int i = 0; i < 8; i++) m[i] = fmaxf(m[i], __shfl_xor_sync(0xffffffffu, m[i], s));
            if (g == 0)
#pragma unroll
                for (int i = 0; i < 8; i++) mx[warp * TOK + (q + (i >> 1)) * 8 + 2 * t + (i & 1)] = m[i];
        }
        __syncthreads();
    }
    if (EP == P_RAW16 || EP == P_ADD16) {
        unsigned* mu = (unsigned*)xs;                    // [warp][token]: the stages are free once every warp is through
        __syncthreads();
        // four token groups at a time, their loads first: one token after the other waited for up to five words of global memory each
#pragma unroll
        for (int q = 0; q < N; q += 4) {
            if (q >= nt) break;
            float f[8], y0[8], y8[8];
            unsigned m[8];
            const int rl = live ? r : 0;                 // a dead warp reads some row and counts as 0
#pragma unroll
            for (int i = 0; i < 8; i++) {
                f[i] = 1.f, y0[i] = y8[i] = 0.f;
                if (EP == P_ADD16) {
                    const int k = o + min((q + (i >> 1)) * 8 + 2 * t + (i & 1), cnt - 1);
                    const float* y = p.add + (size_t)k * H + rl;
                    y0[i] = y[0], y8[i] = y[8];
                }
            }
            if constexpr (EP == P_ADD16) if (p.ts[0]) {
#pragma unroll
                for (int i = 0; i < 8; i++) f[i] = ts_sum<C>(p, o + min((q + (i >> 1)) * 8 + 2 * t + (i & 1), cnt - 1));
#pragma unroll
                for (int i = 0; i < 8; i++) f[i] = rsqrtf(f[i] / p.tn + 1e-5f);
            }
#pragma unroll
            for (int i = 0; i < 8; i++) {
                float* z = c[q + (i >> 1)] + (i & 1);
                float u = z[0] * fa, v = z[2] * fb;
                if (EP == P_ADD16) {
                    if (p.ts[0]) u *= f[i], v *= f[i];
                    u += y0[i], v += y8[i];
                }
                z[0] = u, z[2] = v;
                m[i] = live ? lk_mag(u, v) : 0u;
            }
#pragma unroll
            for (int s = 4; s < 32; s <<= 1)
#pragma unroll
                for (int i = 0; i < 8; i++) m[i] = max(m[i], __shfl_xor_sync(0xffffffffu, m[i], s));
            if (g == 0)
#pragma unroll
                for (int i = 0; i < 8; i++) mu[warp * TOK + (q + (i >> 1)) * 8 + 2 * t + (i & 1)] = m[i];
        }
        __syncthreads();
        if (!live) return;
#pragma unroll
        for (int q = 0; q < N; q += 4) {
            if (q >= nt) break;
            bf16 sb[8];
#pragma unroll
            for (int i = 0; i < 8; i++) { const int k = (q + (i >> 1)) * 8 + 2 * t + (i & 1); sb[i] = lk_step(max(mu[(warp & ~1) * TOK + k], mu[(warp | 1) * TOK + k])); }
#pragma unroll
            for (int i = 0; i < 8; i++) {
                const int k = (q + (i >> 1)) * 8 + 2 * t + (i & 1);
                const float* z = c[q + (i >> 1)] + (i & 1);
                const float s = 1.f / lo(sb[i]);
                if (k >= cnt) continue;
                short* y = (short*)((char*)p.y + (size_t)(o + k) * LK16);
                y[r] = (short)__float_as_uint(fmaf(z[0], s, 12582912.f)), y[r + 8] = (short)__float_as_uint(fmaf(z[2], s, 12582912.f));
                if (!(warp & 1) && g == 0) ((bf16*)y)[H + (r >> 5)] = sb[i];
            }
        }
        return;
    }
    if (!live) return;
    unsigned m0 = 0, m8 = 0;
    if (EP == P_MAP) m0 = r < p.rows ? p.map[r] : 0, m8 = r + 8 < p.rows ? p.map[r + 8] : 0;
#pragma unroll
    for (int i = 0; i < N; i++)
#pragma unroll
        for (int j = 0; j < 2; j++) {
            const int k = i * 8 + 2 * t + j;
            if (k >= cnt) continue;
            float u = c[i][j], v = c[i][2 + j];
            if (EP == P_EXP || EP == P_FP8) {
                if (EP == P_EXP) { const float e = p.ew[o + k]; u *= e, v *= e; }
                else if (p.fq) { const float gr = fp8_grid(fmaxf(mx[(warp & ~1) * TOK + k], mx[(warp | 1) * TOK + k])); u = fpe(u, gr), v = fpe(v, gr); }
                bf16* y = (bf16*)p.y + (size_t)(o + k) * p.ldy;
                y[xperm(r)] = f2b(u);
                y[xperm(r + 8)] = f2b(v);
                continue;
            }
            u *= fa, v *= fb;
            if (EP == P_RD) {
                float* y = (float*)p.y + (size_t)(o + k) * p.ldy;
                bf16* z = p.y2 + (size_t)(o + k) * LATR_C;
                if (r < p.nr) y[r] = u; else if (r < p.rows) z[xperm(r - p.nr)] = f2b(u);
                if (r + 8 < p.nr) y[r + 8] = v; else if (r + 8 < p.rows) z[xperm(r + 8 - p.nr)] = f2b(v);
                continue;
            }
            if (EP == P_MAP) {
                char* y = (char*)p.y + (size_t)(o + k) * p.ldy;
                if (r < p.rows) map_put(y, m0, u);
                if (r + 8 < p.rows) map_put(y, m8, v);
                continue;
            }
            float* y = (float*)p.y + (size_t)(o + k) * p.ldy + p.c0 + r;
            if constexpr (EP == P_ADD) {
                if (p.ts[0]) { const float f = rsqrtf(ts_sum<C>(p, o + k) / p.tn + 1e-5f); u *= f, v *= f; }
                u += y[0];
                if (r + 8 < p.rows) v += y[8];
            }
            if (r < p.rows) y[0] = u;
            if (r + 8 < p.rows) y[8] = v;
        }
}
