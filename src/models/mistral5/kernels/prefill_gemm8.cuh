// The GEMMs of a prefill chunk on INT8 tensor cores (m16n8k32): lossy, the activations are rounded to 8 bits. Piece of kernels_base.cuh.
// Three kernels of one form (described at k_pf_exp1): routed experts w1 (k_pf_exp1) and w2 (k_pf_exp2), GDP projections (k_pf_dense8). Block: 8 warps x 16 rows x 8 N tokens.
// - MXFP4 codes times 2 are integers 0..12. The power-of-two scales of a row's blocks of 32 differ by at most 3 bits, so they go
//   into the integer as a shift and one scale per row is left (lo: the smallest scale byte of every row, k_pf_low). The sums stay int32 over
//   the whole row and become fp32 once. Exact, but for blocks more than 3 bits above the smallest: the row's scale is then 3 bits below
//   the largest one and the smallest blocks lose their last bit (a few of a million blocks of w2, none of w1).
// - Input of w1: int8, one step per token (max / 127). Input of w2: uint8 with a power-of-two step per token and slab of XS8 columns; k_pf_level
//   keeps the steps of a token within 5 bits, so int32 sums can move from one slab's unit to the next by a shift and cannot overflow.
// The tokens are the operand of 16 rows, the weights the one of 8: a ldmatrix of 512 bytes (16 tokens x 32 columns) serves two products, and a lane ends with four rows of each of its
// tokens, two neighbours each: half the factors to load and whole words to store of what 16 weight rows x 8 tokens need.
// Layout of 8-bit activations (xp8): 32 columns are two slots of 16 bytes (column bit 4), four bytes a lane t (bits 1, 2) in each, in them bit 0, then bit 3: the order of the codes.
// In shared memory the slots of a token are turned by its number (x8_at): eight neighbouring tokens, one slot each, then lie on different banks
constexpr int XS8 = 128;                                 // = the rows of a block of w1
// Two limits of these kernels that hold up to 2,048 rows of an expert (two cards' share): a token has 16 exponent records between w1 and w2, one per slab of XS8 rows; and w2's int32 sums
// cannot overflow: columns x 255 (input) x 96 (code magnitude, shifted) x 32 (moves of the unit) < 2^31. One card has 4,096 rows: it runs an expert's rows in EXH halves, as two cards
// run their shares, and adds the halves as they add them (Prefill, one card). Shape::EXH, EXR, EXPC: pieces, rows of one at most, its pieces of 32 rows
constexpr bool exp8_holds() {
    for (int n = 1; n <= MAXCARDS; n++) { const Shape s = shape_of(n); if ((s.EXR + XS8 - 1) / XS8 > 16 || (long long)s.EXR * 255 * 96 * 32 >= (1ll << 31)) return false; }
    return true;
}
static_assert(exp8_holds(), "16 exponent records a token: at most 16 slabs of an expert's rows in a launch; w2's int32 sums: the bound that excludes an overflow");
HD constexpr int xp8(int c) { return (c & ~15) | ((c >> 1) & 3) << 2 | (c & 1) << 1 | ((c >> 3) & 1); }
// The latents, w1's inputs, have an order of their own: the slot is bit 0, in a lane's bytes bits 3 and 4. It is the order of w1's codes, in which decode takes both halves of a word alike
HD constexpr int xl8(int c) { return (c & ~31) | (c & 1) << 4 | ((c >> 1) & 3) << 2 | ((c >> 3) & 3); }
HD constexpr int x8_at(int q) { return (q ^ (q >> 3 & 3)) * 16; }   // place in its stage of the 16-byte slot q = 4 token + slot
DI uint2 x8_pack(const uint4& v, float f) {              // bf16 values of a slot in fragment layout (xperm: pairs at 2t, 8 + 2t, 16 + 2t, 24 + 2t), times f, to a lane's bytes of both slots
    auto four = [&](float a, float b, float c, float d) {
        return __byte_perm(__byte_perm(__float_as_uint(fmaf(a, f, 12582912.f)), __float_as_uint(fmaf(b, f, 12582912.f)), 0x0040u), __byte_perm(__float_as_uint(fmaf(c, f, 12582912.f)), __float_as_uint(fmaf(d, f, 12582912.f)), 0x0040u), 0x5410u);
    };
    return make_uint2(four(lo(v.x), lo(v.y), lo(v.z), lo(v.w)), four(hi(v.x), hi(v.y), hi(v.z), hi(v.w)));
}
DI void x8_put(char* y, int s, const uint2& u) { unsigned* q = (unsigned*)(y + (s >> 2) * 32 + (s & 3) * 4); q[0] = u.x, q[4] = u.y; }   // u of slot s = 4 block + t into the row y
DI void mma8(int (&c)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
DI void mma8s(int (&c)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
DI float rcpa(float x) { float y; asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
DI float ex2a(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
// tanh for inputs from 0 up to 0.6, where tanhf takes this branch. Real inputs stay below it (the largest of 19.8 million in front of the routed experts: 0.49)
DI float tanh_low(float x) {
    const float z = x * x, s = fmaf(fmaf(fmaf(z, __uint_as_float(0x3c80f082u), -0.052303962409496307373f), z, 0.1331529766321182251f), z, -0.33332768082618713379f);
    return fmaf(x, s * z, x);
}
// tanh(x)^2 for x > 0, else 0: the bits of act2(16 x) / 256, without what tanhf does for signs and infinities
DI float act2x(float x) {
    x = fmaxf(x, 0.f);
    const float y = x < 0.6f ? tanh_low(x) : fmaf(rcpa(ex2a(x * 2.88539004f) + 1.f), -2.f, 1.f);
    return y * y;
}
DI void cp_wait_but(int n) {                             // all groups but the last n are there (attention_history.cuh)
    if (n == 2) asm volatile("cp.async.wait_group 2;" ::: "memory"); else if (n == 1) asm volatile("cp.async.wait_group 1;" ::: "memory"); else cp_wait();
}
template <int D, int S> DI void cp16o(unsigned d, const char* s) { asm volatile("cp.async.cg.shared.global [%0 + %1], [%2 + %3], 16;" ::"r"(d), "n"(D), "l"(s), "n"(S) : "memory"); }
template <int O> DI void ldm8(unsigned (&r)[4], unsigned a) {   // 16 tokens x 32 columns: a lane & 15 names a token, lane >> 4 a slot
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4 + %5];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a), "n"(O));
}
DI unsigned ldgv(const void* p) { unsigned r; asm volatile("ld.global.b32 %0, [%1];" : "=r"(r) : "l"(p)); return r; }   // stays where it is written: in front of a test that decides whether it is needed
// values of their own: what follows from them is computed again behind a loop and not kept in registers through it
DI unsigned tid_now() { unsigned r; asm volatile("mov.u32 %0, %%tid.x;" : "=r"(r)); return r; }
DI unsigned cta_now() { unsigned r; asm volatile("mov.u32 %0, %%ctaid.x;" : "=r"(r)); return r; }
// ---- MXFP4 codes, four at a time. A code is a selector of prmt: bits 0-2 the magnitude, bit 3 the sign. For the instruction bit 3 means "the chosen byte's sign", 0 for every magnitude: one
// prmt gives the magnitudes of the positive codes, one with the signs turned over those of the negative ones, and P - M needs no borrow between the bytes when 128 is added to each
DI unsigned pick(unsigned a, unsigned b, unsigned m) { unsigned r; asm("lop3.b32 %0, %1, %2, %3, 0xe4;" : "=r"(r) : "r"(a), "r"(b), "r"(m)); return r; }   // m ? a : b, bit by bit
template <unsigned M> DI unsigned pick(unsigned a, unsigned b) { unsigned r; asm("lop3.b32 %0, %1, %2, %3, 0xe4;" : "=r"(r) : "r"(a), "r"(b), "n"(M)); return r; }
DI unsigned prmt(unsigned a, unsigned b, unsigned s) { unsigned r; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(s)); return r; }   // __byte_perm takes bit 3 of the selectors away
DI unsigned shlw(unsigned v, unsigned n) { unsigned r; asm("shf.l.wrap.b32 %0, 0, %1, %2;" : "=r"(r) : "r"(v), "r"(n)); return r; }   // by n mod 32
struct Mag { unsigned x, y; };                           // magnitudes times 2 of the codes 0-3 and 4-7, shifted
DI Mag mags(unsigned d) { return {shlw(0x03020100u, d), shlw(0x0c080604u, d)}; }
DI unsigned mx4(unsigned s, unsigned n, const Mag& t) { return (0x80808080u + prmt(t.x, t.y, s) - prmt(t.x, t.y, n)) ^ 0x80808080u; }   // the codes in the low half of s; n: s with its signs turned over
// ---- routed experts, w1: a woven loop (prefill_gemm.cuh: opaque, after). The fragments of a warp's 16 rows and 32 columns from a lane's two words, a row's eight codes each: six pieces of
// about five instructions. D: shift of row g in its low bits, of row g + 8 at bit 16
struct Codes { uint2 w; Mag t; };
template <int J> DI void mx_piece(Codes& u, unsigned D, unsigned (&b)[2][2]) {
    constexpr int R = J / 3;
    const unsigned s = R ? u.w.y : u.w.x;
    if (J % 3 == 0) u.t = mags(R ? D >> 16 : D);
    if (J % 3 == 1) b[R][0] = mx4(s, s ^ 0x88888888u, u.t);
    if (J % 3 == 2) b[R][1] = mx4(s >> 16, (s ^ 0x88888888u) >> 16, u.t);
}
// Blocks of 8 warps x 16 rows, units of 8 N tokens; NB blocks of 32 columns, LDY bytes per output row. A pass is a tile of 64 columns, three passes a turn. Activations and codes (a warp's own)
// lie in three stages each and are asked for two passes ahead; a barrier per pass. Squared ReLU times the expert weight, one step 2^k per token and slab of XS8 rows.
// Lists by unit (k_pf_plan): p.xi the rows of x, p.fu {step / 16, expert weight}, so that the unit's record, its rows and factors are asked for at once
template <int N, int NB> struct Exp1S {                  // shared memory: codes, activations, block scales [warp][8][NC + 1 words], maxima [warp][token], factors
    static constexpr int WB = 8, NC = NB / 8, X = 3 * WB * 512, D = X + 3 * N * 8 * 64, M = D + WB * 8 * (NC + 1) * 16, F = M + WB * N * 8 * 4, END = F + N * 8 * 8;
};
template <int C, int N, int NB, int LDY, int PER> __global__ void __launch_bounds__(256, PER) k_pf_exp1(const __grid_constant__ PfG p) {
    extern __shared__ __align__(16) char sm[];
    using M = Exp1S<N, NB>;
    constexpr int WB = M::WB, TOK = N * 8, T = WB * 32, XB = TOK * 64, SB = WB * 512, NK = NB / 2, NC = M::NC;
    static_assert(M::END * PER <= 102400);               // PER blocks fit in the shared memory of an SM
    static_assert(NB % 8 == 0 && NC <= 3 && NK % 3 == 0 && WB * 16 == XS8 && N % 4 == 0);
    for (bool low = true;; low = false) {                // once; from the start again for a block with an input of tanh of 0.6 or more
        int c[N / 2][2][4];                              // [16 tokens][8 rows]{token g: rows 2t, 2t + 1; token g + 8: the same}
        unsigned lr = 0;                                 // scale bytes of a lane's output rows 2t, 2t + 1, 8 + 2t, 9 + 2t
        int cnt;
        {
            const int q0 = threadIdx.x, lane = q0 & 31, warp = q0 >> 5, g = lane >> 2, t = lane & 3, unit = blockIdx.x / p.slabs, part = blockIdx.x % p.slabs;
            const int k0 = q0 >> 2, k1 = (q0 + T) >> 2;  // a thread copies the slots q0 and q0 + T of a tile
            const unsigned un = ldgv(p.nu), ex = ldgv(p.ul + 3 * unit);
            cnt = ldgv(p.ul + 3 * unit + 2);
            const int* xi = p.xi + (size_t)unit * TOK;
            const unsigned r0 = ldgv(xi + k0), r1 = k1 < TOK ? ldgv(xi + k1) : 0u;
            if (unit >= (int)un) return;
            if constexpr (PF_PLACES<C>) if (((const unsigned short*)p.am)[2 * ex + p.a0] == PF_LANE) return;   // the processor lane has this expert in this block
            const unsigned s0 = sm32(sm), wo = s0 + q0 * 16, xo = s0 + M::X + x8_at(q0), wr = s0 + warp * 512 + lane * 8, zero = opaque(0);
            const int row = part * XS8 + warp * 16;
            const bool live = row < p.rows, h0 = k0 < cnt, h1 = k1 < cnt;
            const char *wt = p.w + expert_off<C>(p, ex) + (u64)(part * WB + warp) * tc_tile(F4, NB), *pc = wt + lane * 16;
            const char *x0 = p.x8 + (size_t)r0 * p.ldx8 + (q0 & 3) * 16, *x1 = p.x8 + (size_t)r1 * p.ldx8 + (q0 & 3) * 16;
            // slots behind the last token stay as they are: nobody stores their sums
            if (live) cp16o<0, 0>(wo, pc), cp16o<SB, 512>(wo, pc), cp16o<2 * SB, 1024>(wo, pc);
            if (h0) cp16o<0, 0>(xo, x0);
            if (h1) cp16o<T * 16, 0>(xo, x1);
            if (q0 < TOK) asm volatile("cp.async.ca.shared.global [%0], [%1], 8;" ::"r"(s0 + M::F + q0 * 8), "l"(p.fu + (size_t)unit * TOK + q0) : "memory");
            cp_commit();
            if (h0) cp16o<XB, 64>(xo, x0);
            if (h1) cp16o<XB + T * 16, 64>(xo, x1);
            cp_commit();
            cp_commit();                                 // the place of codes in the order of the groups
            uint4* ds = (uint4*)(sm + M::D) + (warp * 8 + g) * (NC + 1);   // block scale - row scale of rows g and g + 8, a word per tile
            if (live) {
                const uint4 u = ldg4((const char*)p.lo + (size_t)ex * p.rows + row), z = t < NC ? ldcs(wt + t * (8 * 256 + 128) + 2048 + g * 16) : make_uint4(0, 0, 0, 0);
                const unsigned q = __byte_perm(g & 4 ? u.y : u.x, g & 4 ? u.w : u.z, (g & 3) * 0x1111u + 0x4400u);
                lr = __byte_perm(t & 2 ? u.y : u.x, t & 2 ? u.w : u.z, (t & 1) * 0x2222u + 0x5410u);
                ds[t] = make_uint4(z.x - q, z.y - q, z.z - q, z.w - q);
            }
#pragma unroll
            for (int i = 0; i < N / 2; i++)
#pragma unroll
                for (int j = 0; j < 4; j++) c[i][0][j] = c[i][1][j] = 0;
            unsigned A[2][2][2], D = 0, dr = sm32(ds), xr = s0 + M::X + x8_at(4 * (lane & 15) + (lane >> 4));   // xr: a lane's row and slot of the block at hand
            cp_wait_but(2);
            __syncthreads();
            if (live) {
                D = lds1<0>(dr);
                Codes u{lds2<0>(wr), {}};
                mx_piece<0>(u, D, A[0]), mx_piece<1>(u, D, A[0]), mx_piece<2>(u, D, A[0]), mx_piece<3>(u, D, A[0]), mx_piece<4>(u, D, A[0]), mx_piece<5>(u, D, A[0]);
            }
            pc += 1536;
            // R runs of 32 tokens
            auto run = [&]<int R>() {
                // pass S of a turn (its tile lies in stage S), block B of the tile: products of block B, unpacking of the block after it
                auto step = [&]<int S, int B, int... Q>(std::integer_sequence<int, Q...>) {
                    if (B == 1) D = lds1<4 + 4 * S>(dr);
                    const unsigned E = B ? D : D >> 8;
                    Codes u{lds2<B ? (S + 1) % 3 * SB : S * SB + 256>(wr), {}};
                    ([&] {
                        const unsigned xq = Q ? after(xr, c[Q * 2 - 2][0][0], zero) : xr;
                        unsigned v[2][4];
                        ldm8<S * XB + Q * 2048>(v[0], xq), ldm8<S * XB + Q * 2048 + 1024>(v[1], xq);
                        if constexpr (0 * R / 6 == Q) mx_piece<0>(u, E, A[B ^ 1]);
                        if constexpr (1 * R / 6 == Q) mx_piece<1>(u, E, A[B ^ 1]);
                        if constexpr (2 * R / 6 == Q) mx_piece<2>(u, E, A[B ^ 1]);
                        if constexpr (3 * R / 6 == Q) mx_piece<3>(u, E, A[B ^ 1]);
                        if constexpr (4 * R / 6 == Q) mx_piece<4>(u, E, A[B ^ 1]);
                        if constexpr (5 * R / 6 == Q) mx_piece<5>(u, E, A[B ^ 1]);
#pragma unroll
                        for (int i = 0; i < 4; i++) mma8s(c[Q * 2 + (i >> 1)][i & 1], v[i >> 1], A[B][i & 1][0], A[B][i & 1][1]);
                    }(), ...);
                    xr ^= 32;
                };
                using Rs = std::make_integer_sequence<int, R>;
                constexpr int LAST = NK / 3 - 1;
                // tile b = 3 i + S. On the way when it starts: activations of b + 1, codes of b + 2. It asks for the activations of b + 2 (stage of b - 1, which every warp has left) and, behind its
                // first block, for the codes of b + 3 (its own stage)
                auto pass = [&]<int S>(int i) {
                    if (i || S) { cp_wait_but(2); __syncthreads(); }
                    if (S == 0 || i < LAST) {
                        if (h0) cp16o<(S + 2) % 3 * XB, (S + 2) * 64>(xo, x0);
                        if (h1) cp16o<(S + 2) % 3 * XB + T * 16, (S + 2) * 64>(xo, x1);
                    }
                    cp_commit();
                    if (live) step.template operator()<S, 0>(Rs());
                    if (i < LAST) {
                        if (live) cp16o<S * SB, 0>(wo, pc);
                        pc += ((3 * i + S) & 3) == 0 ? 512 + 128 : 512;   // the scales of 256 columns follow their codes
                    }
                    cp_commit();
                    if (live) step.template operator()<S, 1>(Rs());
                };
                for (int i = 0; i <= LAST; i++) {
                    pass.template operator()<0>(i), pass.template operator()<1>(i), pass.template operator()<2>(i);
                    x0 += 192, x1 += 192, dr += 12;
                }
            };
            if (N > 12 && cnt > 96) run.template operator()<N / 4>(); else if (N > 8 && cnt > 64) run.template operator()<3>(); else if (cnt > 32) run.template operator()<2>(); else run.template operator()<1>();
        }
        // The ending. tanh^2 of 32 tokens at a time in the registers of the sums, their maxima over the warp's rows into shared memory; then a token's step from the maxima, then the bytes
        const int q0 = tid_now(), lane = q0 & 31, warp = q0 >> 5, g = lane >> 2, t = lane & 3, bi = cta_now(), unit = bi / p.slabs, part = bi - unit * p.slabs, o = ldgv(p.ul + 3 * unit + 1);
        const bool live = part * XS8 + warp * 16 < p.rows;   // a dead warp has sums of 0
        float* mx = (float*)(sm + M::M);
        float2* fs = (float2*)(sm + M::F);               // {step / 16, expert weight}, later {unit step of the output, weight x 256}
        float fr[4];
#pragma unroll
        for (int i = 0; i < 4; i++) fr[i] = e8(lr >> (8 * i) & 255u, -1);
        auto values = [&]<bool LOW>(int q) {
            float f[4], m[4];
#pragma unroll
            for (int k = 0; k < 4; k++) f[k] = fs[q * 16 + g + 8 * k].x;
#pragma unroll
            for (int k = 0; k < 4; k++) {
                int(&d)[2][4] = c[q + (k >> 1)];
                float y[4];
#pragma unroll
                for (int i = 0; i < 4; i++) {
                    const float s = (float)d[i >> 1][(i & 1) + 2 * (k & 1)] * (fr[i] * f[k]);
                    if (LOW) { const float z = tanh_low(__saturatef(s)); y[i] = z * z; } else y[i] = act2x(s);
                    d[i >> 1][(i & 1) + 2 * (k & 1)] = (int)__float_as_uint(y[i]);
                }
                m[k] = fmaxf(fmaxf(y[0], y[1]), fmaxf(y[2], y[3]));
            }
#pragma unroll
            for (int s = 1; s < 4; s <<= 1)
#pragma unroll
                for (int k = 0; k < 4; k++) m[k] = fmaxf(m[k], __shfl_xor_sync(0xffffffffu, m[k], s));
            if (t == 0)
#pragma unroll
                for (int k = 0; k < 4; k++) mx[warp * TOK + q * 16 + g + 8 * k] = m[k];
        };
#pragma unroll
        for (int q = 0; q < N / 2; q += 2) { if (q * 16 >= cnt || !low) break; values.template operator()<true>(q); }
        if (!low)
#pragma unroll                                           // a variable index would put the sums into local memory
            for (int q = 0; q < N / 2; q += 2) { if (q * 16 >= cnt) break; values.template operator()<false>(q); }
        __syncthreads();
        int high = 0;
        for (int k = q0; k < cnt; k += T) {
            float m = 0.f;
#pragma unroll
            for (int i = 0; i < WB; i++) m = fmaxf(m, mx[i * TOK + k]);
            high |= m > 0.28f;                           // tanh(0.6)^2 = 0.2884
            const float w = fs[k].y * 256.f;
            m *= w;                                      // the largest product: rounding keeps the order
            const unsigned e = m > 1e-30f ? (__float_as_uint(m * (256.f / 255.f)) >> 23) - 7u : 1u;   // m <= 255 * 2^(e - 127)
            p.ye[(size_t)(o + k) * 16 + part] = (unsigned char)e;
            fs[k] = make_float2(e8(254u - e, 0), w);
        }
        if (__syncthreads_or(high) && low) continue;
        if (!live) return;
        char* y = p.y8 + (size_t)(o + g) * LDY + part * XS8 + warp * 16 + 4 * t;   // a word: rows 2t, 8 + 2t, 2t + 1, 9 + 2t (xp8)
#pragma unroll
        for (int q = 0; q < N / 2; q += 2) {
            if (q * 16 >= cnt) break;
            float2 f[4];
#pragma unroll
            for (int k = 0; k < 4; k++) f[k] = fs[q * 16 + g + 8 * k];
#pragma unroll
            for (int k = 0; k < 4; k++) {
                const int n = q * 16 + 8 * k;
                unsigned a[4];
#pragma unroll
                for (int i = 0; i < 4; i++) a[i] = __float_as_uint(fmaf(__int_as_float(c[q + (k >> 1)][i & 1][(i >> 1) + 2 * (k & 1)]) * f[k].y, f[k].x, 12582912.f));
                if (n + g < cnt) *(unsigned*)(y + (size_t)n * LDY) = __byte_perm(__byte_perm(a[0], a[1], 0x0040u), __byte_perm(a[2], a[3], 0x0040u), 0x5410u);
            }
        }
        return;
    }
}
// ---- routed experts, w2: k_pf_exp1's form for weights by column (F4C) and uint8 inputs with a step per token and slab of XS8 columns, which is a turn of the loop. The sums move to
// the next slab's unit by a shift: c * 2^d rounded down is the low half of (c : 0) >> (32 - d), one instruction for both directions
DI int moved(int c, unsigned n) { return (int)((long long)((u64)(unsigned)c << 32) >> n); }
template <int O> DI unsigned ldsb(unsigned a) { unsigned r; asm volatile("ld.shared.u8 %0, [%1 + %2];" : "=r"(r) : "r"(a), "n"(O)); return r; }
template <int O> DI unsigned ldsh(unsigned a) { unsigned r; asm volatile("ld.shared.u16 %0, [%1 + %2];" : "=r"(r) : "r"(a), "n"(O)); return r; }
template <int O> DI void ldmt(unsigned (&r)[4], unsigned a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4 + %5];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a), "n"(O));
}
// Magnitudes of the eight codes times 2^(3 - d), rounded down: a block whose scale lies d - 3 bits below its row's (k_pf_low; seldom more than 0) loses its low bits. By d, any byte
HD constexpr unsigned mag_word(int d, int hi) {
    unsigned r = 0;
    for (int i = 0; i < 4; i++) { const unsigned m = i + 4 * hi, v = m < 4 ? m : (m & 1 ? 6u : 4u) << (m > 5); r |= (v << 3 >> (d < 31 ? d : 31)) << (8 * i); }
    return r;
}
struct alignas(8) MagTab { unsigned v[256][2]; };
HD constexpr MagTab mag_tab_of() { MagTab t{}; for (int d = 0; d < 256; d++) t.v[d][0] = mag_word(d, 0), t.v[d][1] = mag_word(d, 1); return t; }
__constant__ MagTab mag_tab = mag_tab_of();
// x: halves of the column pairs 2t + 8k, each with the codes of the rows g, g + 8 of two 16-row tiles, a byte a tile; sel: bytes of the warp's tile. Six pieces: the codes side by side as in w1's
// words, then the same. D: d of row g in byte 2 B, of row g + 8 in byte 2 B + 1
struct CodesC { unsigned x[4], u, v; uint2 w; Mag t; };
template <int J, int B> DI void mxc_piece(CodesC& u, unsigned D, unsigned sel, unsigned (&b)[2][2]) {
    constexpr int R = J / 3, sh = 16 * B + 8 * R - 3;
    if (J == 0) u.u = prmt(u.x[0], u.x[2], sel), u.v = prmt(u.x[1], u.x[3], sel), u.w.x = pick<0x0f0f0f0fu>(u.u, u.v << 4);
    if (J == 3) u.w.y = pick<0x0f0f0f0fu>(u.u >> 4, u.v);
    if (J % 3 == 0) { const uint2 t = *(const uint2*)((const char*)mag_tab.v + ((sh < 0 ? D << (-sh & 31) : D >> (sh & 31)) & 0x7f8u)); u.t = {t.x, t.y}; }
    const unsigned s = R ? u.w.y : u.w.x;
    if (J % 3 == 1) b[R][0] = mx4(s, s ^ 0x88888888u, u.t);
    if (J % 3 == 2) b[R][1] = mx4(s >> 16, (s ^ 0x88888888u) >> 16, u.t);
}
template <int N, int NB> struct Exp2S {                  // NB: most blocks of 32 columns a card has. Shared memory: activations in 3 stages; 4 stages of two pieces (codes [64 columns][4 slots of 32 rows], block scales [2][128 rows]); moves [slab][token]
    static constexpr int WB = 8, XB = N * 8 * 64, SB = 4096 + 256, NS = (NB * 32 + XS8 - 1) / XS8, W = 3 * XB, E = W + 4 * SB, END = E + (NS + 1) * N * 8;
};
template <int C, int N, int NB, int LDX, int PER> __global__ void __launch_bounds__(256, PER) k_pf_exp2(const __grid_constant__ PfG p) {
    extern __shared__ __align__(16) char sm[];
    using M = Exp2S<N, NB>;
    constexpr int WB = M::WB, TOK = N * 8, T = WB * 32, XB = M::XB, SB = M::SB, NS = M::NS, PB = 2 * cpiece(F4);
    static_assert(M::END * PER <= 102400);               // PER blocks fit in the shared memory of an SM
    static_assert(NS <= 16 && NB % 4 != 1 && N % 4 == 0);
    static_assert((long long)NB * 32 * 255 * 96 * 32 < (1ll << 31), "w2's int32 sums cannot overflow");
    const int q0 = threadIdx.x, lane = q0 & 31, warp = q0 >> 5, g = lane >> 2, t = lane & 3, unit = blockIdx.x / p.slabs, part = blockIdx.x % p.slabs, nb = p.nb;   // nb: 4 n + 2, + 3 or + 4
    const unsigned un = ldgv(p.nu), ex = ldgv(p.ul + 3 * unit), o = ldgv(p.ul + 3 * unit + 1);
    const int cnt = ldgv(p.ul + 3 * unit + 2);
    if (unit >= (int)un) return;
    if constexpr (PF_PLACES<C>) if (((const unsigned short*)p.am)[2 * ex + p.a0] == PF_LANE) return;   // the processor lane has this expert in this block
    const int k0 = q0 >> 2;                              // a thread copies the slots q0 and q0 + T of the activations and 32 rows of column k0 of the weights
    const bool h0 = k0 < cnt, h1 = k0 + T / 4 < cnt;
    const char* x0 = p.x8 + (size_t)(o + k0) * LDX + (q0 & 3) * 16;
    // a piece of EXH: w2 lies by column over all blocks of the matrix, the piece is p.an (PfG)
    const int cb = SHAPE<C>.EXH > 1 ? part * (nb * SHAPE<C>.EXH) + p.an * nb : part * nb;
    const char* pc = p.w + expert_off<C>(p, ex) + (u64)(cb + (k0 >> 5)) * cpiece(F4) + 128 + (k0 & 31) * 64 + (q0 & 3) * 16;
    const unsigned s0 = sm32(sm), wo = s0 + M::W + (q0 ^ (k0 & 3)) * 16, so = s0 + M::W + 4096 + q0 * 16, xo = s0 + x8_at(q0), zero = opaque(0);
    const unsigned wr = s0 + M::W + (lane * 4 + ((warp >> 1) ^ (lane & 3))) * 16, sr = s0 + M::W + 4096 + cpos(F4, warp * 16 + g), sel = warp & 1 ? 0x7531u : 0x6420u;
    auto weights = [&]<int S>(unsigned at, bool two) {   // the pieces of the tile S behind pc into the stage at `at`
        if (two || k0 < 32) cp16o<0, S * PB>(wo + at, pc);
        if (q0 < 8) { cp16o<0, S * PB - 128>(so + at, pc); if (two) cp16o<128, S * PB - 128 + cpiece(F4)>(so + at, pc); }
    };
    if (h0) cp16o<0, 0>(xo, x0);
    if (h1) cp16o<T * 16, T / 4 * LDX>(xo, x0);
    weights.template operator()<0>(0u, true), weights.template operator()<1>(SB, true);
    cp_commit();
    if (h0) cp16o<XB, 64>(xo, x0);
    if (h1) cp16o<XB + T * 16, 64 + T / 4 * LDX>(xo, x0);
    weights.template operator()<2>(2 * SB, true);
    cp_commit();
    const uint4 u = ldg4((const char*)p.lo + (size_t)ex * p.rows + part * XS8 + warp * 16);   // scale bytes of the warp's rows
    const unsigned r3 = __byte_perm(g & 4 ? u.y : u.x, g & 4 ? u.w : u.z, (g & 3) * 0x1111u + 0x4040u) + 0x03030303u;   // rows g and g + 8, twice, + 3
    const unsigned lr = __byte_perm(t & 2 ? u.y : u.x, t & 2 ? u.w : u.z, (t & 1) * 0x2222u + 0x5410u);   // of a lane's output rows 2t, 2t + 1, 8 + 2t, 9 + 2t
    if (q0 < TOK) {                                      // [slab][token]: 32 - (exponent of the slab before - this one's); behind the last slab its exponent
        const uint4 z = q0 < cnt ? ((const uint4*)p.xe)[o + q0] : make_uint4(0, 0, 0, 0);
        const unsigned v[4] = {z.x, z.y, z.z, z.w};
        unsigned char* e = (unsigned char*)sm + M::E + q0;
        int b = v[0] & 255u;
#pragma unroll
        for (int s = 0; s < NS; s++) { const int a = v[s >> 2] >> (8 * (s & 3)) & 255u; e[s * TOK] = (unsigned char)(32 + a - b), b = a; }
        e[NS * TOK] = (unsigned char)b;
    }
    int c[N / 2][2][4];                                  // [16 tokens][8 rows]{token g: rows 2t, 2t + 1; token g + 8: the same}
#pragma unroll
    for (int i = 0; i < N / 2; i++)
#pragma unroll
        for (int j = 0; j < 4; j++) c[i][0][j] = c[i][1][j] = 0;
    {
        unsigned A[2][2][2], D = 0, er = s0 + M::E + g, xr = s0 + x8_at(4 * (lane & 15) + (lane >> 4));   // xr: a lane's row and slot of the block at hand
        cp_wait_but(1);
        __syncthreads();
        // d of the blocks 0 and 1 of the tile at wa: bytes (row g, g + 8) of block 0, then of block 1. Never negative: a row scale is at least the largest block scale - 3
        auto below = [&](unsigned wa) { return r3 - (ldsh<0>(sr + wa) | ldsh<128>(sr + wa) << 16); };
        {
            D = below(0u);
            CodesC u;
            ldmt<0>(u.x, wr);
            mxc_piece<0, 0>(u, D, sel, A[0]), mxc_piece<1, 0>(u, D, sel, A[0]), mxc_piece<2, 0>(u, D, sel, A[0]), mxc_piece<3, 0>(u, D, sel, A[0]), mxc_piece<4, 0>(u, D, sel, A[0]), mxc_piece<5, 0>(u, D, sel, A[0]);
        }
        pc += 3 * PB;
        // R runs of 32 tokens
        auto run = [&]<int R>() {
            unsigned wb = 0, xa = 0, xb = XB, xc = 2 * XB;   // stages: codes of the turn's tiles at wb and wb + SB; activations of this pass, of the next one, of the one behind it
            // pass H of the turn, block B of its tile: products of block B, unpacking of the block after it (tile at wa)
            auto step = [&]<int H, int B, int... Q>(unsigned wa, std::integer_sequence<int, Q...>) {
                if (B == 1) D = below(wa);
                const unsigned xs = xr + xa;
                CodesC u;
                ldmt<(B ^ 1) * 2048>(u.x, wr + wa);
                ([&] {
                    const unsigned xq = Q ? after(xs, c[Q * 2 - 2][0][0], zero) : xs;
                    unsigned v[2][4];
                    ldm8<Q * 2048>(v[0], xq), ldm8<Q * 2048 + 1024>(v[1], xq);
                    if constexpr (H == 0 && B == 0) {    // on to this slab's unit
                        const unsigned eq = Q ? after(er, c[Q * 2 - 2][0][1], zero) : er;
                        const unsigned m[4] = {ldsb<Q * 32>(eq), ldsb<Q * 32 + 8>(eq), ldsb<Q * 32 + 16>(eq), ldsb<Q * 32 + 24>(eq)};
#pragma unroll
                        for (int i = 0; i < 16; i++) { int& z = c[Q * 2 + (i >> 3)][i >> 2 & 1][i & 3]; z = moved(z, m[2 * (i >> 3) + (i >> 1 & 1)]); }
                    }
                    if constexpr (0 * R / 6 == Q) mxc_piece<0, B ^ 1>(u, D, sel, A[B ^ 1]);
                    if constexpr (1 * R / 6 == Q) mxc_piece<1, B ^ 1>(u, D, sel, A[B ^ 1]);
                    if constexpr (2 * R / 6 == Q) mxc_piece<2, B ^ 1>(u, D, sel, A[B ^ 1]);
                    if constexpr (3 * R / 6 == Q) mxc_piece<3, B ^ 1>(u, D, sel, A[B ^ 1]);
                    if constexpr (4 * R / 6 == Q) mxc_piece<4, B ^ 1>(u, D, sel, A[B ^ 1]);
                    if constexpr (5 * R / 6 == Q) mxc_piece<5, B ^ 1>(u, D, sel, A[B ^ 1]);
#pragma unroll
                    for (int i = 0; i < 4; i++) mma8(c[Q * 2 + (i >> 1)][i & 1], v[i >> 1], A[B][i & 1][0], A[B][i & 1][1]);
                }(), ...);
                xr ^= 32;
            };
            using Rs = std::make_integer_sequence<int, R>;
            // the tile of the blocks kb, kb + 1; the last turn may lack one or both of its second tile. On the way when it starts: activations of the next tile, codes of the one behind that. It asks
            // for the activations of the tile after next and the codes of the third one from here, in the stages of the tile before, which every warp has left
            auto pass = [&]<int H>(int kb) {
                const unsigned ow = wb ^ (2 * SB);
                if (kb) { cp_wait_but(1); __syncthreads(); }
                if (kb + 4 < nb) {
                    if (h0) cp16o<0, 128>(xo + xc, x0);
                    if (h1) cp16o<T * 16, 128 + T / 4 * LDX>(xo + xc, x0);
                }
                if (kb + 6 < nb) weights.template operator()<0>(H ? wb : ow + SB, kb + 7 < nb), pc += PB;
                cp_commit();
                step.template operator()<H, 0>(wb + H * SB, Rs());
                if (kb + 1 < nb) step.template operator()<H, 1>(H ? ow : wb + SB, Rs());
                const unsigned y = xa;
                xa = xb, xb = xc, xc = y, x0 += 64;
            };
            for (int kb = 0; kb < nb; kb += 4) {
                pass.template operator()<0>(kb);
                if (kb + 2 < nb) pass.template operator()<1>(kb + 2);
                wb ^= 2 * SB, er += TOK;
            }
        };
        if (N > 12 && cnt > 96) run.template operator()<N / 4>(); else if (N > 8 && cnt > 64) run.template operator()<3>(); else if (cnt > 32) run.template operator()<2>(); else run.template operator()<1>();
    }
    const unsigned char* e = (const unsigned char*)sm + M::E + NS * TOK + g;
    unsigned* y = (unsigned*)((bf16*)p.y + (size_t)(o + g) * LAT + part * XS8 + warp * 16 + 2 * t);
    float fr[4];
#pragma unroll
    for (int i = 0; i < 4; i++) fr[i] = e8(lr >> (8 * i) & 255u, -1);
#pragma unroll
    for (int q = 0; q < N / 2; q++) {
        if (q * 16 >= cnt) break;
#pragma unroll
        for (int k = 0; k < 2; k++) {                    // token 16 q + 8 k + g
            const int n = q * 16 + 8 * k;
            const float s = e8(e[n], 0);
            float v[4];
#pragma unroll
            for (int i = 0; i < 4; i++) v[i] = (float)c[q][i >> 1][(i & 1) + 2 * k] * (fr[i] * s);
            if (n + g < cnt)
#pragma unroll
                for (int i = 0; i < 2; i++) y[(size_t)n * (LAT / 2) + 4 * i] = __byte_perm(__float_as_uint(v[2 * i]) + 0x8000u, __float_as_uint(v[2 * i + 1]) + 0x8000u, 0x7632u);
        }
    }
}
// Between w1 and w2: steps more than 5 bits below the largest one of a token are raised to that, their values shifted. A warp per row
template <int = 0> __global__ void k_pf_level(char* y, int ld, unsigned char* ye, int n, int cols) {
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
// ---- GDP projections: dense INT8 g128 weights times int8 activations with one step per token and 128 columns. A row of x8: H bytes (xp8), then the last group's step and the ratios of
// the steps of neighbouring groups (g - 1 over g). The int32 sums move from one group's unit to the next through fp32: rounded to a multiple of 64 of the new unit (the 8-bit
// inputs leave an error above 100), up to 2^28
// Form of k_pf_exp1: a turn is a group of 128 columns; sums of a run of tokens change their unit just before its products. The second warp of every scheduler runs a pass behind the first, so
// that the two do not change units at the same time. Weights straight into registers, two blocks of 32 columns ahead: only their own lane reads them
constexpr int XD8 = H + 128;                             // bytes of a row of x8
constexpr int XG = H / 128;
DI int rescale(int c, float r) { return (int)((__float_as_uint(fmaf((float)c, r, 805306368.f)) << 6) - (0x4e400000u << 6)); }   // 1.5 * 2^29: one ulp is 64
DI void i8_frag(unsigned (&a)[2][2], const uint4& v, int k) {   // half k (columns 16 k ..) of a lane's fragments, rows g and g + 8 of the columns 2t, 8 + 2t, 2t + 1, 9 + 2t. A word: both rows of column 2t (8 + 2t), then of the next one
    const unsigned p = k ? v.z : v.x, q = k ? v.w : v.y;
    a[0][k] = __byte_perm(p, q, 0x6240u) ^ 0x80808080u, a[1][k] = __byte_perm(p, q, 0x7351u) ^ 0x80808080u;
}
template <int N> struct Dense8S {                        // shared memory: activations in 3 stages, steps [token][XG], ratios of the weight steps [warp][XG][16 rows], behind them the last steps of the weights
    static constexpr int WB = 8, XB = N * 8 * 64, Q = 3 * XB, R = Q + N * 8 * XG * 4, END = R + WB * (XG + 1) * 64;
};
constexpr int PF8_UNITS = 12;                            // units that run together: their activations stay in L2 for all slabs (DRAM reads a third; 4, 8: the same time, all units: 6 % more)
template <int N, int PER> __global__ void __launch_bounds__(256, PER) k_pf_dense8(const __grid_constant__ PfG p) {
    extern __shared__ __align__(16) char sm[];
    using W = PfW<I8>;
    using M = Dense8S<N>;
    constexpr int WB = M::WB, TOK = N * 8, T = WB * 32, XB = M::XB, NB = H / 32, RT = tc_tile(I8, NB);
    const int q0 = threadIdx.x, lane = q0 & 31, warp = q0 >> 5, g = lane >> 2, t = lane & 3;
    // blocks in groups of PF8_UNITS units: the same activations stay in L2 for all slabs
    const int gu = blockIdx.x / (PF8_UNITS * p.slabs), rem = blockIdx.x - gu * PF8_UNITS * p.slabs, wd = min(PF8_UNITS, p.units - gu * PF8_UNITS), slab = rem / wd, unit = gu * PF8_UNITS + rem % wd;
    const int o = unit * TOK, cnt = min(TOK, p.T - o), row = slab * WB * 16 + warp * 16;
    if (row >= p.rows) return;                           // whole slabs only
    const int k0 = q0 >> 2;                              // a thread copies the slots q0 and q0 + T of a tile
    const bool h0 = k0 < cnt, h1 = k0 + T / 4 < cnt, lag = warp & 4;
    const char *x0 = p.x8 + (size_t)(o + k0) * XD8 + (q0 & 3) * 16, *wt = p.w + (u64)(row >> 4) * RT;
    const unsigned s0 = sm32(sm), xo = s0 + x8_at(q0), zero = opaque(0);
    if (h0) cp16o<0, 0>(xo, x0);
    if (h1) cp16o<T * 16, T / 4 * XD8>(xo, x0);
    for (int q = q0; q < TOK * XG / 4; q += T) { const int k = q / (XG / 4); if (k < cnt) cp16s(s0 + M::Q + q * 16, p.x8 + (size_t)(o + k) * XD8 + H + q % (XG / 4) * 16); }
    cp_commit();
    x0 += lag ? 128 : 64;                                // the tile that a pass asks for: one or two behind its own
    const char* pw = wt + lane * 16;                     // block 0 of the turn
    const uint4 first = ldg4(pw);
    uint4 raw[2];
    raw[1] = ldg4(pw + 512), raw[0] = ldg4(pw + 1024);
    float* rt = (float*)(sm + M::R) + warp * (XG + 1) * 16;   // per group the ratio of the weight steps (group before over this one) of the warp's rows; then the last steps
    {
        static_assert(XG == 24);
        constexpr int C = XG / 8;                        // chunks of 256 columns per lane
        unsigned z[2 * C + 1];
        z[0] = t ? __ldcs((const uint2*)(wt + (t * C - 1) * (8 * 512 + 64) + 8 * 512) + g).y : 0u;
#pragma unroll
        for (int i = 0; i < C; i++) { const uint2 v = __ldcs((const uint2*)(wt + (t * C + i) * (8 * 512 + 64) + 8 * 512) + g); z[2 * i + 1] = v.x, z[2 * i + 2] = v.y; }
        float a0 = fmaxf(lo(z[0]), 1e-12f), b0 = fmaxf(hi(z[0]), 1e-12f);
        if (!t) a0 = 1.f, b0 = 1.f;
#pragma unroll
        for (int i = 0; i < 2 * C; i++) {
            const float a = fmaxf(lo(z[i + 1]), 1e-12f), b = fmaxf(hi(z[i + 1]), 1e-12f);
            rt[(t * 2 * C + i) * 16 + g] = a0 / a, rt[(t * 2 * C + i) * 16 + g + 8] = b0 / b, a0 = a, b0 = b;
        }
        if (t == 3) rt[XG * 16 + g] = a0, rt[XG * 16 + g + 8] = b0;
    }
    int c[N / 2][2][4];                                  // [16 tokens][8 rows]{token g: rows 2t, 2t + 1; token g + 8: the same}
#pragma unroll
    for (int i = 0; i < N / 2; i++)
#pragma unroll
        for (int j = 0; j < 4; j++) c[i][0][j] = c[i][1][j] = 0;
    {
        unsigned A[2][2][2], sr = s0 + M::Q + g * XG * 4, wr = sm32(rt) + 8 * t, xr = s0 + x8_at(4 * (lane & 15) + (lane >> 4));   // xr: a lane's row and slot of the block at hand
        i8_frag(A[0], first, 0), i8_frag(A[0], first, 1);
        auto run = [&]<int R>() {
            int left = XG - 1;                           // turns after this one
            unsigned xa = 0, xb = XB, xc = 2 * XB;       // stages of the tiles b, b + 1, b + 2 of pass b
            // block B of the turn: products, fragments of block B + 1, request for block B + 3
            auto step = [&]<int B, int... Q>(std::integer_sequence<int, Q...>) {
                uint2 f0{}, f1{};
                if (B == 0) f0 = lds2<0>(wr), f1 = lds2<32>(wr);
                const unsigned xs = xr + xa;
                ([&] {
                    const unsigned xq = Q ? after(xs, c[Q * 2 - 2][0][0], zero) : xs;
                    unsigned v[2][4];
                    ldm8<Q * 2048>(v[0], xq), ldm8<Q * 2048 + 1024>(v[1], xq);
                    if constexpr (B == 0) {
                        const unsigned sq = Q ? after(sr, c[Q * 2 - 2][0][1], zero) : sr;
                        const float e[4] = {__uint_as_float(lds1<(Q * 32) * XG * 4>(sq)), __uint_as_float(lds1<(Q * 32 + 8) * XG * 4>(sq)), __uint_as_float(lds1<(Q * 32 + 16) * XG * 4>(sq)), __uint_as_float(lds1<(Q * 32 + 24) * XG * 4>(sq))};
                        const float f[2][2] = {{__uint_as_float(f0.x), __uint_as_float(f0.y)}, {__uint_as_float(f1.x), __uint_as_float(f1.y)}};
#pragma unroll
                        for (int i = 0; i < 16; i++) { int& z = c[Q * 2 + (i >> 3)][i >> 2 & 1][i & 3]; z = rescale(z, f[i >> 2 & 1][i & 1] * e[2 * (i >> 3) + (i >> 1 & 1)]); }
                    }
                    if constexpr (Q == 0) i8_frag(A[B & 1 ^ 1], raw[B & 1 ^ 1], 0);
                    if constexpr (Q == R - 1) i8_frag(A[B & 1 ^ 1], raw[B & 1 ^ 1], 1);
#pragma unroll
                    for (int i = 0; i < 4; i++) mma8s(c[Q * 2 + (i >> 1)][i & 1], v[i >> 1], A[B & 1][i & 1][0], A[B & 1][i & 1][1]);
                }(), ...);
                xr ^= 32;
            };
            using Rs = std::make_integer_sequence<int, R>;
            auto start = [&](bool wait, bool more) {     // of a pass: its tile is there and every warp has left the one before the last; the next tile (of the warps in front) is asked for
                if (wait) { cp_wait(); __syncthreads(); }
                const unsigned at = xo + (lag ? xc : xb);
                if (more) { if (h0) cp16o<0, 0>(at, x0); if (h1) cp16o<T * 16, T / 4 * XD8>(at, x0); }
                cp_commit();
            };
            auto turn = [&] { const unsigned y = xa; xa = xb, xb = xc, xc = y, x0 += 64; };
            for (;; left--) {
                start(left != XG - 1, left > 0 || !lag);
                step.template operator()<0>(Rs());
                raw[1] = ldg4(pw + 1536);
                pw += left & 1 ? 2048 : 2048 + 64;       // the scales of 256 columns follow their codes
                step.template operator()<1>(Rs());
                if (left) raw[0] = ldg4(pw);
                turn();
                start(true, left > 0);
                step.template operator()<2>(Rs());
                if (left) raw[1] = ldg4(pw + 512);
                step.template operator()<3>(Rs());
                if (!left) break;
                raw[0] = ldg4(pw + 1024);
                turn();
                sr += 4, wr += 64;
            }
        };
        cp_wait();
        __syncthreads();
        if (lag) {                                       // the first pass belongs to the warps in front alone
            if (h0) cp16o<XB, -64>(xo, x0);
            if (h1) cp16o<XB + T * 16, -64 + T / 4 * XD8>(xo, x0);
            cp_commit(), cp_wait();
            __syncthreads();
        }
        if (N > 12 && cnt > 96) run.template operator()<N / 4>(); else if (N > 8 && cnt > 64) run.template operator()<3>(); else if (cnt > 32) run.template operator()<2>(); else run.template operator()<1>();
        if (!lag) __syncthreads();                       // the barrier in front of the others' last pass
    }
    const float qa[4] = {rt[XG * 16 + 2 * t], rt[XG * 16 + 2 * t + 1], rt[XG * 16 + 8 + 2 * t], rt[XG * 16 + 9 + 2 * t]};
    const float* s = (const float*)(sm + M::Q) + g * XG;
    float* y = (float*)p.y + (size_t)(o + g) * p.ldy + row + 2 * t;
#pragma unroll
    for (int q = 0; q < N / 2; q++) {
        if (q * 16 >= cnt) break;
#pragma unroll
        for (int k = 0; k < 2; k++) {                    // token 16 q + 8 k + g
            const int n = q * 16 + 8 * k;
            if (n + g >= cnt) continue;
            const float e = s[n * XG];
#pragma unroll
            for (int j = 0; j < 2; j++) *(float2*)(y + (size_t)n * p.ldy + 8 * j) = make_float2((float)c[q][j][2 * k] * (qa[2 * j] * e), (float)c[q][j][2 * k + 1] * (qa[2 * j + 1] * e));
        }
    }
}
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
    // the threads t and t ^ 1 hold the 16 columns of a slot (xp8): each takes over half of the other's bytes and stores 8 side by side
    unsigned q[8];
#pragma unroll
    for (int i = 0; i < 8; i++) q[i] = __float_as_uint(fmaf(v[i], f, 12582912.f));
    const unsigned a0 = __byte_perm(__byte_perm(q[0], q[1], 0x0040u), __byte_perm(q[2], q[3], 0x0040u), 0x5410u), a1 = __byte_perm(__byte_perm(q[4], q[5], 0x0040u), __byte_perm(q[6], q[7], 0x0040u), 0x5410u);
    const bool odd = t & 1;
    const unsigned in = __shfl_xor_sync(0xffffffffu, odd ? a0 : a1, 1), l = odd ? in : a0, h = odd ? a1 : in;   // columns c0 .. c0 + 3 or + 4 .. + 7 of the even and of the odd thread
    *(uint2*)(y + (t >> 1) * 16 + odd * 8) = make_uint2(__byte_perm(l, h, 0x5140u), __byte_perm(l, h, 0x7362u));
    __syncthreads();
    if (t < XG) ((float*)(y + H))[t] = t ? s[XG + t - 1] / s[XG + t] : s[XG + XG - 1];
}
template <int = 0> __global__ void k_pf_x8(const bf16* x, char* y) {        // bf16 -> x8 (bench, checks)
    __shared__ float s[2 * XG];
    const size_t n = blockIdx.x;
    float v[8];
#pragma unroll
    for (int i = 0; i < 8; i++) v[i] = lo(x[n * H + xperm(threadIdx.x * 8 + i)]);
    x8_row(v, y + n * XD8, s);
}
template <int = 0> __global__ void k_pf_unx8(const char* x, bf16* y) {      // x8 -> bf16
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
// w1 has room for 3 bits between the blocks of a row: rows with more are counted behind lo[NEXP * rows], the load refuses them (load_experts)
template <int = 0> __global__ void k_pf_low(const char* w, u64 estride, int fmt, int rows, int nb, unsigned char* lo) {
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
    if (fmt != F4C && m > a + 3) atomicAdd((unsigned*)(lo + (size_t)NEXP * rows), 1u);
}
// The same for one expert that lies alone at `e` (the experts by place, moe_tab.cuh): its rows of the layer's scales at lo, the count of too wide rows at `wide`
// nbs, b0 (w2, by column): blocks of columns of the whole matrix, the first of the nb that count (a piece of EXH)
template <int = 0> __global__ void k_pf_low1(const char* e, int fmt, int rows, int nb, int nbs, int b0, unsigned char* lo, unsigned* wide) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    unsigned a = 255u, m = 0u;
    for (int b = 0; b < nb; b++) {
        unsigned s;
        if (fmt == F4C) s = ((const unsigned char*)e)[(u64)((r >> 7) * nbs + b0 + b) * cpiece(F4) + cpos(F4, r & 127)];
        else {
            const int ch = b >> 3, g = r & 7;
            s = ((const unsigned char*)e)[(u64)(r >> 4) * tc_tile(F4, nb) + (u64)ch * (8 * tc_blk(F4) + tc_sc(F4)) + min(8, nb - ch * 8) * tc_blk(F4) + (g * 4 + ((b & 7) >> 1)) * 4 + 2 * ((r >> 3) & 1) + (b & 1)];
        }
        a = min(a, s), m = max(m, s);
    }
    lo[r] = (unsigned char)max((int)a, (int)m - 3);
    if (fmt != F4C && m > a + 3) atomicAdd(wide, 1u);
}
