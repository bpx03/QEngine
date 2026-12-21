// GEMM of a prefill chunk: many token rows times a weight matrix as the decode step stores it. Piece of kernels.cuh.
// Block = WB warps x 16 weight rows x up to 128 tokens; m16n8k16, m = weight rows, n = tokens. 64 columns at a time go
// through shared memory, weights and activations one tile ahead (cp.async, two stages, one barrier per tile).
// Weights become bf16 fragments without loss: E4M3 and E2M1 with their E8M0 scale folded in, INT8 as the bare integer;
// its group scale (one per 128 columns) is applied by rescaling the accumulators from one group to the next.
// Activations are bf16 rows in fragment layout (xperm): per 32 columns, 16-byte slot t holds the pairs at 2t, 8 + 2t,
// 16 + 2t, 24 + 2t, so one slot feeds two MMAs.
// How a format is stored is known only to PfW: the copy of a tile into its stage and the fragments of a block of 32
// columns. The routed w2 is stored by column and has a PfW of its own (F4C).
constexpr int PF_N = 16, PF_TOK = PF_N * 8;              // 8-token groups and tokens of a unit
constexpr int BR = 4;                                    // weight format: bf16 in row order (router, latent, indexer rows)
enum { P_RAW = 0, P_ADD = 1, P_EXP = 2, P_FP8 = 3, P_RD = 4, P_RAW16 = 5, P_ADD16 = 6 };   // epilogues, see PfG
HD constexpr int xperm(int c) { return (c & ~31) | (((c >> 1) & 3) << 3) | (((c >> 3) & 3) << 1) | (c & 1); }
HD constexpr int xcol(int p) { return (p & ~31) | (((p >> 1) & 3) << 3) | (((p >> 3) & 3) << 1) | (p & 1); }
DI void cp16(void* s, const void* g) { asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"((unsigned)__cvta_generic_to_shared(s)), "l"(g) : "memory"); }
DI void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
DI void cp_wait() { asm volatile("cp.async.wait_all;" ::: "memory"); }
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
    DI static float f4c(unsigned w, int j) {             // codes of a half in its top position (format.cuh, pair4)
        return j == 0 ? __int_as_float(((int)w >> 3) & 0x81c00000) : j == 1 ? __uint_as_float(((w << 3) & 0x80000000u) | (w & 0x01c00000u))
             : j == 2 ? __uint_as_float(((w << 1) & 0x80000000u) | ((w << 3) & 0x01c00000u)) : __uint_as_float(((w << 2) & 0x80000000u) | ((w << 6) & 0x01c00000u));
    }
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
#pragma unroll
            for (int k = 0; k < 2; k++) {
                const unsigned w = k ? x.y : x.x;
#pragma unroll
                for (int j = 0; j < 4; j++) { const float e = (j & 1) ? e1 : e0; a[4 * k + j] = bpair(f4c(w << 16, j) * e, f4c(w, j) * e); }
            }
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
            const unsigned z = j ? x[k] : 0u;            // the second tile's codes to the places of the first
            const unsigned w = j ? ((z << 1) & 0x80008000u) | ((z << 6) & 0x0e000e00u) | ((z >> 1) & 0x10001000u) | ((z << 6) & 0x01c001c0u) : x[k];
            a[2 * k] = bpair(f4(w << 16, 0) * e0, f4(w, 0) * e0), a[2 * k + 1] = bpair(f4(w << 16, 1) * e1, f4(w, 1) * e1);
        }
    }
    DI static float f4(unsigned w, int j) { return PfW<F4>::f4c(w, j); }
    DI static void step(const uint4&, int, float& a, float& b) { a = b = 1.f; }
};

#if M5_NG == 3                                           // the cards' sums of squares of a row (PfG::ts), in card order
#define M5_TSUM(p, i) (p.ts[0][i] + p.ts[1][i] + p.ts[2][i])
#else
#define M5_TSUM(p, i) (p.ts[0][i] + p.ts[1][i])
#endif
struct PfG {
    const char* w; u64 estride; int rows, nb;            // weights; bytes per expert
    const bf16* x; int ldx; const int* xi;               // activations, elements per row; xi: row of x of a sorted row (or 0)
    int T, units, slabs;                                 // dense: token rows; grid = units x slabs
    const int *ul, *nu;                                  // experts: unit list {expert, first sorted row, rows} and its length
    void* y; int ldy, c0;                                // output rows; first column
    const float* ew;                                     // P_EXP: weight of a sorted row
    const float* ts[NG]; float tn;                        // P_ADD, ts != 0: row factor 1 / sqrt(sum ts / tn + 1e-5)
    bf16* y2; int nr;                                    // P_RD: rows from nr on go to y2 in bf16 fragment layout
    int fq;
    // INT8 form (prefill_gemm8.cuh): inputs in bytes and their row stride, steps of w1's input per row of x, exponents of w2's [row][16]; outputs of
    // w1 and their exponents; row scales of the weights
    const float* add;
    const char* w2; const bf16* x2; int nb2;             // JOIN: a second matrix (bf16 rows in order) and its inputs [T][32 nb2]; its sums get the row factor of ts
    const char* x8; int ldx8, xcols; const float* xm; const unsigned char* xe; char* y8; unsigned char* ye; const unsigned char* lo;
};
HD constexpr int pf_smem(int F, int WB) { return 2 * (PF_TOK * 128 + WB * 2 * (F == BR ? 1024 : F == F4C ? 256 : tc_blk(F))) + PF_TOK * 4 + WB * PF_TOK * 4; }
// P_RAW: y = fp32 sums. P_ADD: y += sums (times the row factor). P_EXP: bf16 squared ReLU times the expert weight, P_FP8: the
// same rounded to block FP8 over 32 rows (the input of w2), both in fragment layout. P_RD: router rows fp32, latents bf16.
// JOIN: latent up in the same launch as the shared w2, in the same accumulators: they are divided by the row factor between the two.
// P_RAW16, P_ADD16: the finished partials of a token as they travel, int16 with a step per 32 columns (error about 3e-5 of the block): rows of LK16 bytes,
// H values, then H / 32 steps in bf16. The maximum is taken on the bits, so NaN or Inf makes the step Inf and the owner of the row sees it (also for a value of 0). P_ADD16 adds
// to the fp32 rows in `add`.
constexpr int LK16 = H * 2 + H / 32 * 2;
// Also run by tests/mistral5_layout_unit.cpp. The larger magnitude of two values as bits; the step of a block from the bits of its largest one; a value at the owner
DI unsigned lk_mag(float u, float v) { return min(max(__float_as_uint(u) & 0x7fffffffu, __float_as_uint(v) & 0x7fffffffu), 0x7f800000u); }   // NaN travels as Inf: 0x7fffffff would round up to -0
DI bf16 lk_step(unsigned bits) { const float m = __uint_as_float(bits); return (bf16)((__float_as_uint((m < 1e-30f ? 1e-30f : m) / 32767.f) + 0xffffu) >> 16); }   // rounded up; Inf stays
DI float lk_val(unsigned z, float s) { return (float)(short)z * s; }
template <int F, int WB, int EP, bool JOIN> __global__ void __launch_bounds__(WB * 32) k_pf_gemm(const __grid_constant__ PfG p) {
    extern __shared__ __align__(16) char sm[];
    using W = PfW<F>;
    constexpr int T = WB * 32, XB = PF_TOK * 128, SB = WB * 2 * W::TB;
    const int bi = blockIdx.x, lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3, nb = p.nb;
    const int unit = p.ul ? bi / p.slabs : bi % p.units, slab = p.ul ? bi % p.slabs : bi / p.units;
    int o = unit * PF_TOK, cnt = min(PF_TOK, p.T - o);
    const char* w = p.w;
    if (p.ul) {
        if (unit >= *p.nu) return;
        w += (u64)p.ul[3 * unit] * p.estride, o = p.ul[3 * unit + 1], cnt = p.ul[3 * unit + 2];
    }
    const int row0 = slab * WB * 16, nt = (cnt + 7) >> 3, NK = (nb + 1) >> 1;
    const bool live = row0 + warp * 16 < p.rows;
    char *xs = sm, *ws = sm + 2 * XB;
    int* xr = (int*)(ws + 2 * SB);
    float* mx = (float*)(xr + PF_TOK);
    if (p.xi) {
        if (threadIdx.x < PF_TOK) xr[threadIdx.x] = threadIdx.x < cnt ? p.xi[o + threadIdx.x] : 0;
        __syncthreads();
    }
    for (int q = threadIdx.x; q < 2 * PF_TOK * 8; q += T) if ((q >> 3) % PF_TOK >= cnt) ((uint4*)xs)[q] = make_uint4(0, 0, 0, 0);
    auto issue = [&](int ks) {
        const int st = ks & 1, nc = min(8, (nb - 2 * ks) * 4);
        for (int q = threadIdx.x; q < cnt * 8; q += T) {
            const int k = q >> 3, j = q & 7;
            if (j < nc) cp16(xs + st * XB + (k * 8 + (j ^ ((k & 1) << 2))) * 16, p.x + (size_t)(p.xi ? xr[k] : o + k) * p.ldx + (ks * 8 + j) * 8);
        }
        if (live) W::issue(ws + st * SB, w, nb, p.rows, row0, ks, warp, lane);
        cp_commit();
    };
    issue(0);
    uint4 sc = make_uint4(0, 0, 0, 0), sn = sc;
    if (live) sn = W::scales(w, nb, row0, 0, warp, lane);
    float c[PF_N][4];
#pragma unroll
    for (int i = 0; i < PF_N; i++)
#pragma unroll
        for (int j = 0; j < 4; j++) c[i][j] = 0.f;
    float qa = 1.f, qb = 1.f;
    for (int ks = 0; ks < NK; ks++) {
        cp_wait();
        __syncthreads();   // tile ks is in its stage and every warp has left the other one
        if (ks + 1 < NK) issue(ks + 1);
        if (!live) continue;
        if ((ks & 3) == 0) sc = sn, sn = W::scales(w, nb, row0, (ks >> 2) + 1, warp, lane);
        if (F == I8 && (ks & 1) == 0) {
            float a, b;
            W::step(sc, 2 * ks, a, b);
            const float ra = qa / a, rb = qb / b;
#pragma unroll
            for (int i = 0; i < PF_N; i++) c[i][0] *= ra, c[i][1] *= ra, c[i][2] *= rb, c[i][3] *= rb;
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
#pragma unroll
            for (int i = 0; i < PF_N; i++) {
                if (i >= nt) break;
                const uint4 v = xq[i * 64];
                mma_bf(c[i], a0, v.x, v.y);
                mma_bf(c[i], a1, v.z, v.w);
            }
        }
    }
    float fa = W::fin * qa, fb = W::fin * qb;
    if (JOIN) {
        using U = PfW<BR>;
        constexpr int UB = WB * 2 * U::TB;
        float rf[PF_N][2];
#pragma unroll
        for (int i = 0; i < PF_N; i++)
#pragma unroll
            for (int j = 0; j < 2; j++) {
                const int k = o + min(i * 8 + 2 * t + j, cnt - 1);
                const float q = M5_TSUM(p, k) / p.tn + 1e-5f;
                rf[i][j] = rsqrtf(q);
                c[i][j] *= fa * (q * rf[i][j]), c[i][2 + j] *= fb * (q * rf[i][j]);
            }
        auto more = [&](int ks) {
            const int st = ks & 1, nc = min(8, (p.nb2 - 2 * ks) * 4);
            for (int q = threadIdx.x; q < cnt * 8; q += T) {
                const int k = q >> 3, j = q & 7;
                if (j < nc) cp16(xs + st * XB + (k * 8 + (j ^ ((k & 1) << 2))) * 16, p.x2 + (size_t)(o + k) * p.nb2 * 32 + (ks * 8 + j) * 8);
            }
            U::issue(ws + st * UB, p.w2, p.nb2, p.rows, row0, ks, warp, lane);
            cp_commit();
        };
        __syncthreads();                                 // the stages are free
        more(0);
        for (int ks = 0; ks < p.nb2 / 2; ks++) {
            cp_wait();
            __syncthreads();
            if (ks + 1 < p.nb2 / 2) more(ks + 1);
#pragma unroll
            for (int b = 0; b < 2; b++) {
                unsigned a[8];
                U::frag(a, ws + (ks & 1) * UB, b, 2 * ks + b, sc, warp, lane);
                const unsigned a0[4] = {a[0], a[1], a[2], a[3]}, a1[4] = {a[4], a[5], a[6], a[7]};
                const uint4* xq = (const uint4*)(xs + (ks & 1) * XB) + g * 8 + ((b * 4 + t) ^ ((g & 1) << 2));
#pragma unroll
                for (int i = 0; i < PF_N; i++) {
                    if (i >= nt) break;
                    const uint4 v = xq[i * 64];
                    mma_bf(c[i], a0, v.x, v.y);
                    mma_bf(c[i], a1, v.z, v.w);
                }
            }
        }
#pragma unroll
        for (int i = 0; i < PF_N; i++)
#pragma unroll
            for (int j = 0; j < 2; j++) c[i][j] *= rf[i][j], c[i][2 + j] *= rf[i][j];
        fa = fb = 1.f;
    }
    const int r = row0 + warp * 16 + g;                  // rows r and r + 8, tokens 8 i + 2 t + j
    if (EP == P_EXP || EP == P_FP8) {
#pragma unroll
        for (int i = 0; i < PF_N; i++)
#pragma unroll
            for (int j = 0; j < 4; j++) c[i][j] = act2(c[i][j] * (j < 2 ? fa : fb));
    }
    if (EP == P_FP8) {                                   // a block of 32 rows = two warps
#pragma unroll
        for (int i = 0; i < PF_N; i++)
#pragma unroll
            for (int j = 0; j < 2; j++) {
                float m = live ? fmaxf(c[i][j], c[i][2 + j]) : 0.f;
#pragma unroll
                for (int s = 4; s < 32; s <<= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, s));
                if (g == 0) mx[warp * PF_TOK + i * 8 + 2 * t + j] = m;
            }
        __syncthreads();
    }
    if (EP == P_RAW16 || EP == P_ADD16) {
        unsigned* mu = (unsigned*)xs;                    // [warp][token]: the stages are free once every warp is through
        __syncthreads();
#pragma unroll
        for (int i = 0; i < PF_N; i++)
#pragma unroll
            for (int j = 0; j < 2; j++) {
                const int k = i * 8 + 2 * t + j;
                unsigned m = 0u;
                if (live && k < cnt) {
                    float u = c[i][j] * fa, v = c[i][2 + j] * fb;
                    if (EP == P_ADD16) {
                        if (p.ts[0]) { const float f = rsqrtf(M5_TSUM(p, o + k) / p.tn + 1e-5f); u *= f, v *= f; }
                        const float* y = p.add + (size_t)(o + k) * H + r;
                        u += y[0], v += y[8];
                    }
                    c[i][j] = u, c[i][2 + j] = v;
                    m = lk_mag(u, v);
                }
#pragma unroll
                for (int s = 4; s < 32; s <<= 1) m = max(m, __shfl_xor_sync(0xffffffffu, m, s));
                if (g == 0) mu[warp * PF_TOK + k] = m;
            }
        __syncthreads();
        if (!live) return;
#pragma unroll
        for (int i = 0; i < PF_N; i++)
#pragma unroll
            for (int j = 0; j < 2; j++) {
                const int k = i * 8 + 2 * t + j;
                if (k >= cnt) continue;
                const bf16 sb = lk_step(max(mu[(warp & ~1) * PF_TOK + k], mu[(warp | 1) * PF_TOK + k]));
                const float f = 1.f / lo(sb);
                short* y = (short*)((char*)p.y + (size_t)(o + k) * LK16);
                y[r] = (short)__float_as_uint(fmaf(c[i][j], f, 12582912.f)), y[r + 8] = (short)__float_as_uint(fmaf(c[i][2 + j], f, 12582912.f));
                if (!(warp & 1) && g == 0) ((bf16*)y)[H + (r >> 5)] = sb;
            }
        return;
    }
    if (!live) return;
#pragma unroll
    for (int i = 0; i < PF_N; i++)
#pragma unroll
        for (int j = 0; j < 2; j++) {
            const int k = i * 8 + 2 * t + j;
            if (k >= cnt) continue;
            float u = c[i][j], v = c[i][2 + j];
            if (EP == P_EXP || EP == P_FP8) {
                if (EP == P_EXP) { const float e = p.ew[o + k]; u *= e, v *= e; }
                else if (p.fq) { const float gr = fp8_grid(fmaxf(mx[(warp & ~1) * PF_TOK + k], mx[(warp | 1) * PF_TOK + k])); u = fpe(u, gr), v = fpe(v, gr); }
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
            float* y = (float*)p.y + (size_t)(o + k) * p.ldy + p.c0 + r;
            if (EP == P_ADD) {
                if (p.ts[0]) { const float f = rsqrtf(M5_TSUM(p, o + k) / p.tn + 1e-5f); u *= f, v *= f; }
                u += y[0];
                if (r + 8 < p.rows) v += y[8];
            }
            if (r < p.rows) y[0] = u;
            if (r + 8 < p.rows) y[8] = v;
        }
}
