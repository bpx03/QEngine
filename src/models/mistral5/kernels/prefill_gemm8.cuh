// The GEMMs of a prefill chunk on INT8 tensor cores (m16n8k32): lossy, the activations are rounded to 8 bits. Piece of kernels.cuh.
// Grid and block as in k_pf_gemm (prefill_gemm.cuh). What differs:
// - MXFP4 codes times 2 are integers 0..12. The power-of-two scales of a row's blocks of 32 differ by at most 3 bits, so they go
//   into the integer as a shift and one scale per row is left (lo: the smallest scale byte of every row, k_pf_low). The sums stay int32 over
//   the whole row and become fp32 once. Exact, but for blocks more than 3 bits above the smallest: the row's scale is then 3 bits below
//   the largest one and the smallest blocks lose their last bit (a few of a million blocks of w2, none of w1).
// - Input of w1: int8, one step per token (max / 127). Input of w2: uint8 with a power-of-two step per token and slab of XS8 columns; k_pf_level
//   keeps the steps of a token within 5 bits, so int32 sums can move from one slab's unit to the next by a shift and cannot overflow.
// Layout of 8-bit activations (xp8): 64 columns are four 16-byte slots, slot t: 8 bytes of block 0, 8 of block 1, each the columns
// 8 + 2t, 2t, 9 + 2t, 1 + 2t and the same + 16; the 8 bytes are one token's share of an MMA.
constexpr int XS8 = 128;                                 // = the rows of a block of w1
HD constexpr int xp8(int c) { return (c & ~63) | ((c >> 1) & 3) << 4 | ((c >> 5) & 1) << 3 | ((c >> 4) & 1) << 2 | (c & 1) << 1 | (((c >> 3) & 1) ^ 1); }
DI uint2 x8_pack(const uint4& v, float f) {              // bf16 values of a slot in fragment layout (xperm), times f, to bytes in that order
    const unsigned z[4] = {v.x, v.y, v.z, v.w};          // pairs at 2t, 8 + 2t, 16 + 2t, 24 + 2t
    unsigned y[4];
#pragma unroll
    for (int h = 0; h < 4; h++) y[h] = __byte_perm(__float_as_uint(fmaf(lo(z[h]), f, 12582912.f)), __float_as_uint(fmaf(hi(z[h]), f, 12582912.f)), 0x5410u);
    return make_uint2(__byte_perm(y[1], y[0], 0x6240u), __byte_perm(y[3], y[2], 0x6240u));
}
DI void mma8(int (&c)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.u8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
DI void mma8s(int (&c)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
DI unsigned msb_mask(unsigned z) { unsigned n; asm("prmt.b32 %0, %1, %1, 0xba98;" : "=r"(n) : "r"(z)); return n; }   // 0xff in the bytes whose top bit is set
// MXFP4 codes of two halves of a word each -> 4 signed bytes. u, v: words with a code at bits cb, cb + 16 and its sign at bits sb, sb + 16;
// bytes of the result: u low, v low, u high, v high. t0, t1: magnitudes of the codes 0-3 and 4-7, shifted
DI unsigned mx_bytes(unsigned u, unsigned v, int cb, int sb, unsigned t0, unsigned t1) {
    unsigned s = ((u >> cb) & 0x00070007u) | (((v >> cb) << 4) & 0x00700070u);
    s |= s >> 8;
    const unsigned m = __byte_perm(t0, t1, s), z = ((v << (15 - sb)) & 0x80008000u) | ((u >> (sb - 7)) & 0x00800080u), n = msb_mask(z);
    return ((m & ~n) | 0x80808080u) - (m & n) ^ 0x80808080u;
}
template <bool NEG> DI void mx_tab(unsigned (&t)[2], unsigned s, unsigned a) {   // block scale s, row scale a: shift s - a, in -2..3 (NEG = false: never below 0)
    const int d = (int)s - (int)a;
    if (!NEG) { t[0] = 0x03020100u << d, t[1] = 0x0c080604u << d; return; }
    const unsigned k = (0xffu >> max(-d, 0)) * 0x01010101u;
    t[0] = d >= 0 ? 0x03020100u << d : (0x03020100u >> -d) & k, t[1] = d >= 0 ? 0x0c080604u << d : (0x0c080604u >> -d) & k;
}
// the same from one word that holds both columns: codes at bits c0 (byte 0) and c1 + 4 (byte 1), signs at 7 + s0 and 15 - s1
DI unsigned mx_bytes1(unsigned v, int c0, int c1, int s0, int s1, const unsigned (&t)[2]) {
    unsigned s = ((v >> c0) & 0x00070007u) | ((v >> c1) & 0x00700070u);
    s |= s >> 8;
    const unsigned m = __byte_perm(t[0], t[1], s), n = msb_mask(((v << s1) & 0x80008000u) | ((v >> s0) & 0x00800080u));
    return (((m & ~n) | 0x80808080u) - (m & n)) ^ 0x80808080u;
}
// F4C tiles for blocks of WB warps: column c of 64 in WB / 2 slots, staggered over the banks (PfW<F4C> is the form for 16 warps)
template <int WB> DI void f4c_issue(char* s, const char* w, int nb, int row0, int ks, int warp, int lane) {
    constexpr int C = WB / 2;                            // slots of a column: 4 per tile of 128 rows
    const int i = warp * 32 + lane, c = i / C, z = i % C;
    if (c < (nb - 2 * ks) * 32) cp16(s + (i ^ (c & (C - 1))) * 16, w + (u64)((row0 / 128 + z / 4) * nb + 2 * ks + (c >> 5)) * cpiece(F4) + 128 + (c & 31) * 64 + (z & 3) * 16);
}
// P_EXP: w1, P_RAW: w2. WB warps of 16 rows, S stages of 64 columns
DI void cp_wait_but(int n) {                             // all groups but the last n are there
    if (n == 2) asm volatile("cp.async.wait_group 2;" ::: "memory"); else if (n == 1) asm volatile("cp.async.wait_group 1;" ::: "memory"); else cp_wait();
}
template <int F, int WB, int S, int EP> __global__ void __launch_bounds__(WB * 32) k_pf_gemm8(const __grid_constant__ PfG p) {
    extern __shared__ __align__(16) char sm[];
    using W = PfW<F>;
    constexpr int T = WB * 32, XB = PF_TOK * 64, SB = WB * 2 * W::TB;
    static_assert(EP != P_EXP || WB * 16 == XS8);       // two blocks fit on an SM: 8 warps, up to 128 registers, 50 KB
    const int bi = blockIdx.x, lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3, nb = p.nb;
    const int unit = bi / p.slabs, part = bi % p.slabs;
    if (unit >= *p.nu) return;
    const char* w = p.w + (u64)p.ul[3 * unit] * p.estride;
    const int o = p.ul[3 * unit + 1], cnt = p.ul[3 * unit + 2];
    const int row0 = part * WB * 16, nt = (cnt + 7) >> 3, NK = (nb + 1) >> 1;
    const bool live = row0 + warp * 16 < p.rows;
    char *xs = sm, *ws = sm + S * XB;
    int* xr = (int*)(ws + S * SB);                       // row of x of a token
    unsigned char* ex = (unsigned char*)(xr + PF_TOK);   // w2: step exponents [token][16]
    float* mx = (float*)(xr + PF_TOK);                  // w1: maxima [warp][token]
    for (int k = threadIdx.x; k < PF_TOK; k += T) {
        xr[k] = k < cnt ? (p.xi ? p.xi[o + k] : o + k) : 0;
        if (EP != P_EXP) ((uint4*)ex)[k] = k < cnt ? ((const uint4*)p.xe)[o + k] : make_uint4(0u, 0u, 0u, 0u);
    }
    for (int q = threadIdx.x; q < S * PF_TOK * 4; q += T) if ((q >> 2) % PF_TOK >= cnt) ((uint4*)xs)[q] = make_uint4(0, 0, 0, 0);
    __syncthreads();
    auto issue = [&](int ks) {
        char* d = xs + ks % S * XB;
        for (int q = threadIdx.x; q < cnt * 4; q += T) cp16(d + q * 16, p.x8 + (size_t)xr[q >> 2] * p.ldx8 + ks * 64 + (q & 3) * 16);
        if (F == F4C) f4c_issue<WB>(ws + ks % S * SB, w, nb, row0, ks, warp, lane);
        else if (live) W::issue(ws + ks % S * SB, w, nb, p.rows, row0, ks, warp, lane);
        cp_commit();
    };
#pragma unroll
    for (int i = 0; i < S - 1; i++) if (i < NK) issue(i);
    uint4 sc = make_uint4(0, 0, 0, 0), sn = sc;
    unsigned la = 0, lb = 0;                             // scale bytes of rows g and g + 8
    if (live) {
        sn = W::scales(w, nb, row0, 0, warp, lane);
        const unsigned char* l = p.lo + (size_t)p.ul[3 * unit] * p.rows + row0 + warp * 16 + g;
        la = l[0], lb = l[8];
    }
    int c[PF_N][4];
#pragma unroll
    for (int i = 0; i < PF_N; i++)
#pragma unroll
        for (int j = 0; j < 4; j++) c[i][j] = 0;
    for (int ks = 0; ks < NK; ks++) {
        cp_wait_but(min(S - 2, NK - 1 - ks));
        __syncthreads();                                 // tile ks is in its stage and every warp has left tile ks - 1
        if (ks + S - 1 < NK) issue(ks + S - 1);
        if (!live) continue;
        if ((ks & 3) == 0) sc = sn, sn = W::scales(w, nb, row0, (ks >> 2) + 1, warp, lane);
        if (EP != P_EXP && ks && ks % (XS8 / 64) == 0)   // the sums move to the next slab's unit
#pragma unroll
            for (int i = 0; i < PF_N; i++) {
                if (i >= nt) break;
#pragma unroll
                for (int j = 0; j < 2; j++) {
                    const unsigned char* e = ex + (i * 8 + 2 * t + j) * 16 + ks / (XS8 / 64);
                    const int d = (int)e[-1] - (int)e[0], l = max(d, 0), r = max(-d, 0);
                    c[i][j] = c[i][j] << l >> r, c[i][2 + j] = c[i][2 + j] << l >> r;
                }
            }
        const char *xt = xs + ks % S * XB, *wt = ws + ks % S * SB;
#pragma unroll
        for (int b = 0; b < 2; b++) {
            const int kb = 2 * ks + b;
            if (kb >= nb) break;
            const unsigned sw = (kb & 7) < 4 ? ((kb & 2) ? sc.y : sc.x) : ((kb & 2) ? sc.w : sc.z);
            unsigned ta[2], tb[2], a[4];
            mx_tab<F == F4C>(ta, (sw >> (8 * (kb & 1))) & 255u, la), mx_tab<F == F4C>(tb, (sw >> (16 + 8 * (kb & 1))) & 255u, lb);
            if (F == F4) {
                const uint2 x = ((const uint2*)(wt + (warp * 2 + b) * W::TB))[lane];
#pragma unroll
                for (int k = 0; k < 2; k++) {            // columns 2t: codes at bits 9 (row g) and 6 (g + 8); 8 + 2t: 3 and 0
                    const unsigned v = k ? x.y : x.x;
                    a[2 * k] = mx_bytes1(v, 3, 5, 7, 0, ta), a[2 * k + 1] = mx_bytes1(v, 0, 2, 6, 3, tb);
                }
            } else {
                unsigned x[4];
                const int od = warp & 1;                 // codes: rows g, g + 8 at 9, 6 (signs 15, 12), of the odd tiles at 3, 0 (14, 13)
                ldm4t(x, wt + ((b * 32 + lane) * (WB / 2) + ((warp >> 1) ^ (lane & (WB / 2 - 1)))) * 16);
#pragma unroll
                for (int k = 0; k < 2; k++) {
                    a[2 * k] = mx_bytes(x[2 * k + 1], x[2 * k], od ? 3 : 9, od ? 14 : 15, ta[0], ta[1]);
                    a[2 * k + 1] = mx_bytes(x[2 * k + 1], x[2 * k], od ? 0 : 6, od ? 13 : 12, tb[0], tb[1]);
                }
            }
            const uint2* xq = (const uint2*)xt + lane * 2 + b;
#pragma unroll
            for (int i = 0; i < PF_N; i++) {
                if (i >= nt) break;
                const uint2 v = xq[i * 64];
                if (EP == P_EXP) mma8s(c[i], a, v.x, v.y); else mma8(c[i], a, v.x, v.y);
            }
        }
    }
    const float fa = e8(la, -1), fb = e8(lb, -1);
    const int r = row0 + warp * 16 + g;                  // rows r and r + 8, tokens 8 i + 2 t + j
    if (EP == P_EXP) {                                   // squared ReLU times the expert weight, one step 2^k per token and slab
        float u[PF_N][4];
#pragma unroll
        for (int i = 0; i < PF_N; i++) {
            if (i >= nt) break;
#pragma unroll
            for (int j = 0; j < 2; j++) {
                const int k = i * 8 + 2 * t + j;
                float m = 0.f, *z = &u[i][j];
                z[0] = z[2] = 0.f;
                if (live && k < cnt) {
                    const float e = p.ew[o + k], s = p.xm[xr[k]];
                    z[0] = act2((float)c[i][j] * (fa * s)) * e, z[2] = act2((float)c[i][2 + j] * (fb * s)) * e;
                    m = fmaxf(z[0], z[2]);
                }
#pragma unroll
                for (int s = 4; s < 32; s <<= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, s));
                if (g == 0) mx[warp * PF_TOK + k] = m;
            }
        }
        __syncthreads();
        float* f8 = (float*)xs;
        for (int k = threadIdx.x; k < cnt; k += T) {
            float m = 0.f;
#pragma unroll
            for (int i = 0; i < WB; i++) m = fmaxf(m, mx[i * PF_TOK + k]);
            const unsigned e = m > 1e-30f ? (__float_as_uint(m * (256.f / 255.f)) >> 23) - 7u : 1u;   // m <= 255 * 2^(e - 127)
            p.ye[(size_t)(o + k) * 16 + part] = (unsigned char)e;
            f8[k] = e8(254u - e, 0);
        }
        __syncthreads();
        if (!live) return;
#pragma unroll
        for (int i = 0; i < PF_N; i++)
#pragma unroll
            for (int j = 0; j < 2; j++) {
                const int k = i * 8 + 2 * t + j;
                if (k >= cnt) continue;
                const float f = f8[k];                   // rows r + 8 and r are neighbours in xp8
                const unsigned a = __float_as_uint(fmaf(u[i][j], f, 12582912.f)), b = __float_as_uint(fmaf(u[i][2 + j], f, 12582912.f));
                *(unsigned short*)(p.y8 + (size_t)(o + k) * p.ldy + xp8(r + 8)) = (unsigned short)__byte_perm(b, a, 0x0040u);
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
            const float s = e8(ex[k * 16 + (nb * 32 - 1) / XS8], 0);
            bf16* y = (bf16*)p.y + (size_t)(o + k) * p.ldy + r;
            y[0] = f2b((float)c[i][j] * (fa * s)), y[8] = f2b((float)c[i][2 + j] * (fb * s));
        }
}
HD constexpr int pf_smem8(int F, int WB, int S, int EP) { return S * (PF_TOK * 64 + WB * 2 * (F == F4C ? 256 : tc_blk(F))) + PF_TOK * 4 + (EP == P_EXP ? WB * 4 : 16) * PF_TOK; }
// Between w1 and w2: steps more than 5 bits below the largest one of a token are raised to that, their values shifted. A warp per row
__global__ void k_pf_level(char* y, int ld, unsigned char* ye, int n, int cols) {
    const int r = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31, ns = (cols + XS8 - 1) / XS8;
    if (r >= n) return;
    unsigned char* e = ye + (size_t)r * 16;
    const uint4 z = *(const uint4*)e;
    const unsigned u[4] = {z.x, z.y, z.z, z.w};
    auto at = [&](int s) { return (int)((u[s >> 2] >> (8 * (s & 3))) & 255u); };
    int m = 0;
#pragma unroll
    for (int s = 0; s < 16; s++) if (s < ns) m = max(m, at(s));
    for (int s = 0; s < ns; s++) {
        const int d = m - 5 - at(s);
        if (d <= 0) continue;
#pragma unroll
        for (int i = 0; i < XS8 / 128; i++) {
            if (s * XS8 + i * 128 >= ld) break;
            unsigned* v = (unsigned*)(y + (size_t)r * ld + s * XS8 + i * 128) + lane;
            const unsigned q = (*v >> min(d - 1, 8)) & (0xffu >> min(d - 1, 8)) * 0x01010101u;
            *v = d > 8 ? 0u : ((q & 0xfefefefeu) >> 1) + (q & 0x01010101u);
        }
        if (lane == 0) e[s] = (unsigned char)(m - 5);
    }
}
// Dense INT8 g128 weights (GDP) times int8 activations with one step per token and 128 columns. A row of x8: H bytes (xp8), then the last group's step
// and the ratios of the steps of neighbouring groups (g - 1 over g). The int32 sums move from one group's unit to the next through fp32: rounded to a
// multiple of 64 of the new unit (the 8-bit inputs leave an error above 100), up to 2^28
constexpr int XD8 = H + 128;                             // bytes of a row of x8
constexpr int XG = H / 128;
DI int rescale(int c, float r) { return (int)((__float_as_uint(fmaf((float)c, r, 805306368.f)) - 0x4e400000u) << 6); }   // 1.5 * 2^29: one ulp is 64
template <int WB, int S> __global__ void __launch_bounds__(WB * 32) k_pf_dense8(const __grid_constant__ PfG p) {
    extern __shared__ __align__(16) char sm[];
    using W = PfW<I8>;
    constexpr int T = WB * 32, XB = PF_TOK * 64, SB = WB * 2 * W::TB;
    const int bi = blockIdx.x, lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3, nb = p.nb;
    const int unit = bi % p.units, o = unit * PF_TOK, cnt = min(PF_TOK, p.T - o), row0 = bi / p.units * WB * 16, nt = (cnt + 7) >> 3, NK = nb >> 1;
    const bool live = row0 + warp * 16 < p.rows;
    char *xs = sm, *ws = sm + S * XB;
    float* q8 = (float*)(ws + S * SB);                   // [token][XG]: last step, ratios
    const char* x = p.x8 + (size_t)o * p.ldx8;
    for (int q = threadIdx.x; q < PF_TOK * XG / 4; q += T) { const int k = q / (XG / 4); if (k < cnt) cp16(q8 + q * 4, x + (size_t)k * p.ldx8 + p.xcols + q % (XG / 4) * 16); }
    for (int q = threadIdx.x; q < S * PF_TOK * 4; q += T) if ((q >> 2) % PF_TOK >= cnt) ((uint4*)xs)[q] = make_uint4(0, 0, 0, 0);
    auto issue = [&](int ks) {
        char* d = xs + ks % S * XB;
        for (int q = threadIdx.x; q < cnt * 4; q += T) cp16(d + q * 16, x + (size_t)(q >> 2) * p.ldx8 + ks * 64 + (q & 3) * 16);
        if (live) W::issue(ws + ks % S * SB, p.w, nb, p.rows, row0, ks, warp, lane);
        cp_commit();
    };
#pragma unroll
    for (int i = 0; i < S - 1; i++) if (i < NK) issue(i);
    uint4 sc = make_uint4(0, 0, 0, 0), sn = sc;
    if (live) sn = W::scales(p.w, nb, row0, 0, warp, lane);
    int c[PF_N][4];
#pragma unroll
    for (int i = 0; i < PF_N; i++)
#pragma unroll
        for (int j = 0; j < 4; j++) c[i][j] = 0;
    float qa = 1.f, qb = 1.f;
    for (int ks = 0; ks < NK; ks++) {
        cp_wait_but(min(S - 2, NK - 1 - ks));
        __syncthreads();                                 // tile ks is in its stage and every warp has left tile ks - 1
        if (ks + S - 1 < NK) issue(ks + S - 1);
        if (!live) continue;
        if ((ks & 3) == 0) sc = sn, sn = W::scales(p.w, nb, row0, (ks >> 2) + 1, warp, lane);
        if ((ks & 1) == 0) {
            float a, b;
            W::step(sc, 2 * ks, a, b);
            const float ra = qa / a, rb = qb / b;
            qa = a, qb = b;
            if (ks)
#pragma unroll
                for (int i = 0; i < PF_N; i++) {
                    if (i >= nt) break;
                    const float *r0 = q8 + (i * 8 + 2 * t) * XG + (ks >> 1), x0 = r0[0], x1 = r0[XG];
                    c[i][0] = rescale(c[i][0], ra * x0), c[i][1] = rescale(c[i][1], ra * x1), c[i][2] = rescale(c[i][2], rb * x0), c[i][3] = rescale(c[i][3], rb * x1);
                }
        }
        const char *xt = xs + ks % S * XB, *wt = ws + ks % S * SB;
#pragma unroll
        for (int b = 0; b < 2; b++) {
            const uint4 v = ((const uint4*)(wt + (warp * 2 + b) * W::TB))[lane];   // a word: rows g, g + 8 of column 2t (8 + 2t), then of the next one
            const unsigned a[4] = {__byte_perm(v.y, v.x, 0x6240u) ^ 0x80808080u, __byte_perm(v.y, v.x, 0x7351u) ^ 0x80808080u,
                                   __byte_perm(v.w, v.z, 0x6240u) ^ 0x80808080u, __byte_perm(v.w, v.z, 0x7351u) ^ 0x80808080u};
            const uint2* xq = (const uint2*)xt + lane * 2 + b;
#pragma unroll
            for (int i = 0; i < PF_N; i++) {
                if (i >= nt) break;
                const uint2 z = xq[i * 64];
                mma8s(c[i], a, z.x, z.y);
            }
        }
    }
    if (!live) return;
    const int r = row0 + warp * 16 + g;                  // rows r and r + 8, tokens 8 i + 2 t + j
#pragma unroll
    for (int i = 0; i < PF_N; i++)
#pragma unroll
        for (int j = 0; j < 2; j++) {
            const int k = i * 8 + 2 * t + j;
            if (k >= cnt) continue;
            const float s = q8[k * XG];
            float* y = (float*)p.y + (size_t)(o + k) * p.ldy + r;
            y[0] = (float)c[i][j] * (qa * s), y[8] = (float)c[i][2 + j] * (qb * s);
        }
}
HD constexpr int pf_smemd(int WB, int S) { return S * (PF_TOK * 64 + WB * 1024) + PF_TOK * XG * 4; }
// bf16 rows in fragment layout (xperm) -> rows of x8, or back (bf16 out, for the few bf16 weights that read the same input). A block of 384 threads per row
DI void x8_row(const float (&v)[8], char* y, float* s) {     // v: the 8 columns of a thread, in order; s: shared memory of 2 * XG floats
    const int t = threadIdx.x, c0 = t * 8, gr = c0 >> 7;
    float m = 0.f;
#pragma unroll
    for (int i = 0; i < 8; i++) m = fmaxf(m, fabsf(v[i]));
    m = wmax(m, 16);
    if ((t & 15) == 0) s[gr] = m;
    __syncthreads();
    float a = 1e-30f;
#pragma unroll
    for (int i = 0; i < XG; i++) a = fmaxf(a, s[i]);
    const float st = fmaxf(m, a * 0.00390625f) / 127.f, f = 1.f / st;
    if ((t & 15) == 0) s[XG + gr] = st;
#pragma unroll
    for (int i = 0; i < 8; i++) y[xp8(c0 + i)] = (char)__float_as_uint(fmaf(v[i], f, 12582912.f));
    __syncthreads();
    if (t < XG) ((float*)(y + H))[t] = t ? s[XG + t - 1] / s[XG + t] : s[XG + XG - 1];
}
__global__ void k_pf_x8(const bf16* x, char* y) {        // bf16 -> x8 (bench, checks)
    __shared__ float s[2 * XG];
    const size_t n = blockIdx.x;
    float v[8];
#pragma unroll
    for (int i = 0; i < 8; i++) v[i] = lo(x[n * H + xperm(threadIdx.x * 8 + i)]);
    x8_row(v, y + n * XD8, s);
}
__global__ void k_pf_unx8(const char* x, bf16* y) {      // x8 -> bf16
    __shared__ float s[XG];
    const size_t n = blockIdx.x;
    const int t = threadIdx.x;
    const float* r = (const float*)(x + n * XD8 + H);
    if (t == 0) { float a = r[0]; s[XG - 1] = a; for (int g = XG - 1; g > 0; g--) a *= r[g], s[g - 1] = a; }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 8; i++) { const int c = t * 8 + i; y[n * H + xperm(c)] = f2b((float)(signed char)x[n * XD8 + xp8(c)] * s[c >> 7]); }
}
// row scales of the experts: the smallest scale byte of a row, but at most 3 below the largest. A thread per row
__global__ void k_pf_low(const char* w, u64 estride, int fmt, int rows, int nb, unsigned char* lo) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)NEXP * rows) return;
    const char* e = w + i / rows * estride;
    const int r = (int)(i % rows);
    unsigned a = 255u, m = 0u;
    for (int b = 0; b < nb; b++) {
        unsigned s;
        if (fmt == F4C) s = ((const unsigned char*)e)[(u64)((r >> 7) * nb + b) * cpiece(F4) + cpos(F4, r & 127)];
        else {
            const int ch = b >> 3, g = r & 7;
            s = ((const unsigned char*)e)[(u64)(r >> 4) * tc_tile(F4, nb) + (u64)ch * (8 * tc_blk(F4) + tc_sc(F4)) + min(8, nb - ch * 8) * tc_blk(F4) + (g * 4 + ((b & 7) >> 1)) * 4 + 2 * ((r >> 3) & 1) + (b & 1)];
        }
        a = min(a, s), m = max(m, s);
    }
    lo[i] = (unsigned char)max((int)a, (int)m - 3);
}
