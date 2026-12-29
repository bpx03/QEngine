// GDP over a chunk of tokens on tensor cores. Piece of kernels_base.cuh.
// A token makes three updates (decay before the first), so 32 tokens are 96 updates j = 3 i + h with decay a_j (1 for h > 0),
// unit key k_j, value v_j, beta b_j and g_j = a_0 .. a_j. Expanding S_j = a_j S_{j-1} + u_j k_j^T from the state S0 before the
// 32 tokens gives
//   (I + L) U = diag(b) V - diag(b g) K S0^T,   L_jl = b_j (g_j / g_l) k_j.k_l  (l < j)
//   o_i = g_i S0 q_i + sum_{l <= 3i+2} (g_i / g_l) (q_i.k_l) u_l,   S = g_C S0 + sum_l (g_C / g_l) u_l k_l^T
// With W = (I + L)^-1 diag(b g) K, U~ = (I + L)^-1 diag(b) V, A the matrix in o_i and K' = diag(g_C / g) K, S0 comes out:
//   O = O~ + P S0^T,       P = diag(g) Q - A W,   O~ = A U~
//   S^T = g_C S0^T + M S0^T + N,   M = -K'^T W,   N = K'^T U~
// k_pf_prep computes P, O~, M, N, g_C for all (head, 32 tokens) at once. k_pf_scan walks a head's chunks in order; the
// matrices arrive as the fragments its tensor-core operands need. The state stays fp32, operands are fp16.
constexpr int GC = 32, GU = 3 * GC;                      // tokens and updates of a chunk
constexpr int PS_M = 32 * 64 * 4, PS_N = 32 * 64 * 4, PS_P = 32 * 16 * 4, PS_O = 32 * 16 * 4;   // words: 64 tiles of 4 words per lane ...
constexpr int PSW = PS_M + PS_N + PS_P + PS_O + 32;      // ... per (head, chunk), the last 32 hold g_C
struct PfGdpP {
    const float *y, *db;                                 // raw projections [T][YS], decay + beta [T][32]
    const float4* cw; const float *hist, *ea, *dt;       // taps, ring of raw projections
    unsigned* z; float *S, *o;                           // scratch; state; output [T][512] before the gate
    int T, pos;
};
// Groups of 32 tokens end at multiples of 32 of the conversation, not of the piece, so the state behind a prompt does not depend on where the prompt was cut (at such multiples). The first
// group of a piece that starts elsewhere, behind a reply, has 32 - pos % 32 tokens; like a short last one it is filled up with tokens that change nothing. Test: tests/mistral5_gdp_groups.sh
HD constexpr int pf_groups(int pos, int T) { return (pos % GC + T + GC - 1) / GC; }
struct PfGroup { int t0, n; };                           // its first token in the piece, its tokens
DI PfGroup pf_group(const PfGdpP& p, int c) { const int e = c * GC - (p.pos & (GC - 1)), t0 = max(e, 0); return {t0, min(e + GC, p.T) - t0}; }
DI unsigned hp(float a, float b) { const __half2 h = __floats2half2_rn(a, b); return *(const unsigned*)&h; }
// x / (1 + exp(-x)), the bits of the plain division for every x: the divisor is >= 1, so its exact form (Newton step and two corrections) needs no test for special cases and no
// branch, which would keep the compiler from interleaving the values of a loop. Below -87 (a result under 1.5e-36) the divisor stays that of -87: its reciprocal is no denormal.
// +inf gives NaN: not finite either
DI float silu(float x) {
    const float d = 1.f + expf(fminf(-x, 87.f));
    float r; asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(d));
    r = fmaf(r, fmaf(-d, r, 1.f), r);
    float q = x * r;
    q = fmaf(fmaf(-d, q, x), r, q);
    return fmaf(fmaf(-d, q, x), r, q);
}
// fp16 matrices in shared memory, row stride R, 16-byte pieces swizzled by the row against bank conflicts
template <int R> DI int hat(int r, int c) { return r * R + (c ^ ((r & (R % 64 ? 3 : 7)) << 3)); }
// A fragment (16 x 16) of X at (r0, c0); B fragments of X^T for two n8 tiles (rows r0 .. r0 + 15 of X); of X for n8 tiles c0, c0 + 8
template <int R> DI void fr_a(unsigned (&a)[4], const __half* X, int r0, int c0, int lane) { const int m = lane >> 3; ldm4(a, X + hat<R>(r0 + (lane & 7) + 8 * (m & 1), c0 + 8 * (m >> 1))); }
template <int R> DI void fr_at(unsigned (&a)[4], const __half* X, int r0, int c0, int lane) {   // A fragment of X^T: its row r0 + i = column of X
    const int m = lane >> 3; ldm4t(a, X + hat<R>(c0 + (lane & 7) + 8 * (m >> 1), r0 + 8 * (m & 1)));
}
template <int R> DI void fr_b(unsigned (&b)[4], const __half* X, int n0, int k0, int lane) {    // B = X [n][k]: b[0..1] tile n0, b[2..3] tile n0 + 8
    const int m = lane >> 3; ldm4(b, X + hat<R>(n0 + (lane & 7) + 8 * (m >> 1), k0 + 8 * (m & 1)));
}
template <int R> DI void fr_bt(unsigned (&b)[4], const __half* X, int n0, int k0, int lane) {   // B from X [k][n]
    const int m = lane >> 3; ldm4t(b, X + hat<R>(k0 + (lane & 7) + 8 * (m & 1), n0 + 8 * (m >> 1)));
}
// k_pf_prep: a block per SM (or per item, if those are fewer); an item is a head x 32 tokens, taken by ticket. Two crews of warps work on two items at a time: PREP_A warps read
// 100 KB of raw projections and form keys, queries and values in registers, PREP_B warps solve the item before in shared memory. The reading and the many scalar instructions of
// the one hide behind the tensor-core chains of the other. Rows are not prefetched into L2: DRAM is nearly the bound (352 MB per 8,192 tokens), and an item ahead for every SM is
// more than L2 holds, so rows would be read twice.
constexpr int PREP_A = 12, PREP_B = 8, PREP_T = (PREP_A + PREP_B) * 32;
constexpr int PREP_C = 4 * GU + GC;                      // factors of an item: b, b g, g_C / g, log g per update; g per token
constexpr int PF_PREP_SMEM = (GU * 128 + GU * 192 + GC * 128 + GU * 96 + 6 * 256 + GC * 96) * 2 + 2 * PREP_C * 4 + 16;
__device__ u64 g_prep_tk;                                // ticket counter of the card's current launch, whose number is in the bits above: launches of a card run one after another
constexpr int TK_BITS = 24;                              // for the tickets of a launch (an 8K chunk: 3,084 items and one more per block). 40 bits are left for the launches: 34 years at 1,000 a second
DI void bar_a() { asm volatile("bar.sync 1, %0;" ::"n"(PREP_A * 32) : "memory"); }
DI void bar_b() { asm volatile("bar.sync 2, %0;" ::"n"(PREP_B * 32) : "memory"); }
DI float sigm(float x) { return 1.f / (1.f + expf(-x)); }
template <int C> __global__ void __launch_bounds__(PREP_T) k_pf_prep(const __grid_constant__ PfGdpP p, u64 tag) {
    constexpr int GHC = SHAPE<C>.GHC, NCONV = SHAPE<C>.NCONV, GQR = SHAPE<C>.GQR, YS = SHAPE<C>.YS;
    extern __shared__ __align__(16) char sm[];
    __half *K = (__half*)sm, *X = K + GU * 128, *Q = X + GU * 192, *L = Q + GC * 128, *Th = L + GU * 96, *A = Th + 6 * 256;   // X = [W | U~]
    float* fac = (float*)(A + GC * 96);                  // factors of two items, by turn
    int* tkt = (int*)(fac + 2 * PREP_C);
    const int t = threadIdx.x, lane = t & 31, items = pf_groups(p.pos, p.T) * GHC;
    if (t < PREP_A * 32) {
        // Warps 0-9: 128 columns (q; three of k; v of two updates) of 16 tokens each, a lane 4 columns; warp 10: v of the third update, 64 columns of 32 tokens; warp 11: the factors
        const int warp = t >> 5, grp = warp >> 1, half = warp < 10 ? warp & 1 : lane >> 4, vl = lane & 15;
        const int cl = grp == 0 ? lane * 4 : grp < 4 ? GQR + (grp - 1) * 128 + lane * 4 : 4 * GQR + (grp - 4) * 128 + (grp == 4 ? lane : vl) * 4, cs = grp == 0 ? 128 : grp < 4 ? 384 : 192;
        const int ur = grp < 4 ? grp - 1 : grp == 4 ? lane >> 4 : 2;                                  // which of a token's three updates
        auto take = [&](int k) { tkt[k & 3] = (int)min(atomicAdd(&g_prep_tk, 1ull) & ((1ull << TK_BITS) - 1), (u64)items); };
        if (t == 0) atomicMax(&g_prep_tk, tag << TK_BITS), take(0);
#pragma unroll 1
        for (int turn = 0;; turn++) {
            bar_a();
            const int item = tkt[turn & 3], h = item % GHC;
            const PfGroup gr = pf_group(p, item / GHC);
            const int t0 = gr.t0, n = gr.n;
            float *be = fac + (turn & 1) * PREP_C, *bg = be + GU, *kf = bg + GU, *gl = kf + GU, *qf = gl + GU;
            uint2 o[16];
            if (item < items && warp == 11) {            // betas and log decays, padded tokens change nothing
                const bool on = lane < n;
                const float* q = p.db + (size_t)(t0 + (on ? lane : 0)) * (4 * GHC);
                const float q0 = q[h], q1 = q[GHC + h * 3], q2 = q[GHC + h * 3 + 1], q3 = q[GHC + h * 3 + 2], x = q0 + p.dt[h];
                const float d = -p.ea[h] * (fmaxf(x, 0.f) + log1pf(expf(-fabsf(x))));
                qf[lane] = on ? d : 0.f;
                const float b[3] = {on ? sigm(q1) : 0.f, on ? sigm(q2) : 0.f, on ? sigm(q3) : 0.f};
                __syncwarp();
                float g = 0.f, gC = 0.f;                 // log g of a token: the sum up to it, in order
#pragma unroll
                for (int i = 0; i < GC; i += 4) {
                    const float4 v = *(const float4*)(qf + i);
                    const float e[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
                    for (int j = 0; j < 4; j++) { gC += e[j]; if (i + j <= lane) g = gC; }
                }
                __syncwarp();
                const float e = expf(g), f = expf(gC - g);
                qf[lane] = e;
#pragma unroll
                for (int j = 0; j < 3; j++) be[lane * 3 + j] = b[j], bg[lane * 3 + j] = b[j] * e, kf[lane * 3 + j] = f, gl[lane * 3 + j] = g;
                if (lane == 0) take(turn + 1);           // the next ticket: an atomic waits long behind the maps the other crew writes
            } else if (item < items) {
                const int col = cl + h * cs;
                const float* y0 = p.y + ((size_t)t0 + half * 16) * YS + col;
                float4 w[4];
#pragma unroll
                for (int j = 0; j < 4; j++) w[j] = p.cw[col + j];
                auto row = [&](int i) -> float4 {        // raw projections of token i of the warp's 16, from -3 on
                    const int r = t0 + half * 16 + i, q = p.pos + r;
                    const float* y = r >= 0 ? y0 + (ptrdiff_t)i * YS : p.hist + (size_t)(q & (HRING - 1)) * NCONV + col;
                    return r < t0 + n && (r >= 0 || q >= 0) ? *(const float4*)y : make_float4(0.f, 0.f, 0.f, 0.f);
                };
                // conv and SiLU; keys and queries to unit length; the right-hand side diag(b) V. Four tokens at a time, no branch between them: the compiler interleaves their values
                float4 f[7];
#pragma unroll
                for (int i = 0; i < 3; i++) f[4 + i] = row(i - 3);
#pragma unroll
                for (int i0 = 0; i0 < 16; i0 += 4) {
#pragma unroll
                    for (int i = 0; i < 3; i++) f[i] = f[4 + i];
#pragma unroll
                    for (int i = 0; i < 4; i++) f[3 + i] = row(i0 + i);
                    float v[4][4], s[4], bv[4] = {1.f, 1.f, 1.f, 1.f};
                    if (grp >= 4)
#pragma unroll
                        for (int i = 0; i < 4; i++) { const int tk = half * 16 + i0 + i; bv[i] = p.db[(size_t)(t0 + (tk < n ? tk : 0)) * (4 * GHC) + GHC + h * 3 + ur]; }
#pragma unroll
                    for (int i = 0; i < 4; i++) {
                        const float4 f0 = f[i], f1 = f[i + 1], f2 = f[i + 2], f3 = f[i + 3];
                        const float x[4][4] = {{f0.x, f1.x, f2.x, f3.x}, {f0.y, f1.y, f2.y, f3.y}, {f0.z, f1.z, f2.z, f3.z}, {f0.w, f1.w, f2.w, f3.w}};
#pragma unroll
                        for (int j = 0; j < 4; j++) v[i][j] = silu((w[j].x * x[j][3] + w[j].z * x[j][1]) + (w[j].y * x[j][2] + w[j].w * x[j][0]));
                    }
#pragma unroll
                    for (int i = 0; i < 4; i++) {
                        const bool on = half * 16 + i0 + i < n;
                        s[i] = 0.f;
#pragma unroll
                        for (int j = 0; j < 4; j++) v[i][j] = on ? v[i][j] : 0.f, s[i] += v[i][j] * v[i][j];
                    }
#pragma unroll
                    for (int d = 16; d; d >>= 1)
#pragma unroll
                        for (int i = 0; i < 4; i++) s[i] += __shfl_xor_sync(0xffffffffu, s[i], d);
#pragma unroll
                    for (int i = 0; i < 4; i++) {
                        const float m = grp < 4 ? rsqrtf(s[i] + 1e-6f) * (grp == 0 ? 0.08838834764831845f : 1.f) : sigm(bv[i]);
                        uint2 e = make_uint2(hp(v[i][0] * m, v[i][1] * m), hp(v[i][2] * m, v[i][3] * m));
                        asm volatile("" : "+r"(e.x), "+r"(e.y));   // formed here: the compiler would move this work behind the barrier below, where the other crew waits for it
                        o[i0 + i] = e;
                    }
                }
            }
            __syncthreads();                             // the other crew has finished its item
            if (item < items && warp < 11) {
                int r0 = grp ? half * 48 + ur : half * 16, rs = grp ? 3 : 1, cx = grp < 4 ? lane * 4 : 128 + vl * 4;
                asm volatile("" : "+r"(r0), "+r"(rs), "+r"(cx));   // kept in registers, not derived again for each of the rows
                __half* D = grp ? K : Q;
                if (grp < 4)
#pragma unroll
                    for (int i = 0; i < 16; i++) *(uint2*)(D + hat<128>(r0 + i * rs, lane * 4)) = o[i];
                if (grp > 0 && grp < 4) {                // diag(b g) K
                    const float* fr = bg + r0;
#pragma unroll
                    for (int i = 0; i < 16; i++) {
                        const float f = fr[i * 3];
                        const __half2 a = *(const __half2*)&o[i].x, b = *(const __half2*)&o[i].y;
                        o[i] = make_uint2(hp(__half2float(a.x) * f, __half2float(a.y) * f), hp(__half2float(b.x) * f, __half2float(b.y) * f));
                    }
                }
                if (grp > 0)
#pragma unroll
                    for (int i = 0; i < 16; i++) *(uint2*)(X + hat<192>(r0 + i * rs, cx)) = o[i];
            }
            __syncthreads();                             // the item is in place
            if (item >= items) return;
        }
    }
    const int warp = (t >> 5) - PREP_A, gq = lane >> 2, tq = lane & 3;
#pragma unroll 1
    for (int turn = 0;; turn++) {
    __syncthreads();
    __syncthreads();
    const int item = tkt[turn & 3];
    if (item >= items) return;
    const float *be = fac + (turn & 1) * PREP_C, *kf = be + 2 * GU, *gl = kf + GU, *qf = gl + GU;
    unsigned* z = p.z + (size_t)item * PSW;
    // L (lower tiles; nobody reads the others) and A: products of unit vectors, then the factors
#pragma unroll 1
    for (int i = warp; i < 21 + 12; i += PREP_B) {            // tiles (row of 16, pair of 8 columns); rows 6, 7: the queries
        const bool isL = i < 21;
        const int mt = isL ? (i >= 1) + (i >= 3) + (i >= 6) + (i >= 10) + (i >= 15) : (i - 21) / 6, nt = isL ? i - mt * (mt + 1) / 2 : (i - 21) % 6;
        float s[2][4] = {};
        const __half* R = isL ? K : Q;
#pragma unroll
        for (int k = 0; k < 8; k++) {
            unsigned a[4], b[4];
            fr_a<128>(a, R, mt * 16, k * 16, lane);
            fr_b<128>(b, K, nt * 16, k * 16, lane);
            mma(s[0], a, b[0], b[1]), mma(s[1], a, b[2], b[3]);
        }
        const int r = mt * 16 + gq, q = nt * 16 + 2 * tq, es = isL ? 1 : 3, e = r * es + (isL ? 0 : 2);   // the update a row stands for: e, e + 8 es
        const float ge[2] = {gl[e], gl[e + 8 * es]}, be2[2] = {isL ? be[r] : 1.f, isL ? be[r + 8] : 1.f};
        const float2 gq2[2] = {*(const float2*)(gl + q), *(const float2*)(gl + q + 8)};
        __half* D = isL ? L : A;
#pragma unroll
        for (int v = 0; v < 2; v++)
#pragma unroll
            for (int a = 0; a < 2; a++) {
                const int ea = e + 8 * es * a - (isL ? 1 : 0), qv = q + 8 * v;   // the last update that counts
                const float x = s[v][2 * a] * expf(ge[a] - gq2[v].x) * be2[a], y = s[v][2 * a + 1] * expf(ge[a] - gq2[v].y) * be2[a];
                *(unsigned*)(D + hat<96>(r + 8 * a, qv)) = hp(qv <= ea ? x : 0.f, qv + 1 <= ea ? y : 0.f);
            }
    }
    bar_b();
    // inverses of the six 16 x 16 diagonal blocks of I + L, a lane per column; a solved row leaves all rows below it at once
    if (warp < 6) {
        __half* D = Th + warp * 256;
        float x[16];
#pragma unroll
        for (int r = 0; r < 16; r++) x[r] = r == lane ? 1.f : 0.f;
#pragma unroll
        for (int l = 0; l < 15; l++)
#pragma unroll
            for (int r = l + 1; r < 16; r++) x[r] -= __half2float(L[hat<96>(warp * 16 + r, warp * 16 + l)]) * x[l];
        if (lane < 16)
#pragma unroll
            for (int r = 0; r < 16; r++) D[r * 16 + lane] = __float2half_rn(r < lane ? 0.f : x[r]);
    }
    bar_b();
    // blocked forward substitution on the 192 columns of X: a warp has 3 of its 24 column tiles
    auto fr_x = [&](unsigned (&x)[2], int v, int k0) {   // B fragment of X^T for the warp's tile v, rows k0 .. k0 + 15: two 8 x 8 pieces
        const __half* q = X + hat<192>(k0 + (lane & 15), (warp * 3 + v) * 8);
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];" : "=r"(x[0]), "=r"(x[1]) : "r"((unsigned)__cvta_generic_to_shared(q)) : "memory");
    };
    auto xst = [&](int r0, int v, const float (&s)[4]) {
#pragma unroll
        for (int a = 0; a < 2; a++) *(unsigned*)(X + hat<192>(r0 + gq + 8 * a, (warp * 3 + v) * 8 + 2 * tq)) = hp(s[2 * a], s[2 * a + 1]);
    };
    static_assert(PREP_B == 8);
#pragma unroll
    for (int b = 0; b < 6; b++) {
        float s[3][4];
        unsigned a[4], x[2];
        if (b) {
#pragma unroll
            for (int v = 0; v < 3; v++)
#pragma unroll
                for (int e = 0; e < 2; e++) {
                    const __half2 w = *(const __half2*)(X + hat<192>(b * 16 + gq + 8 * e, (warp * 3 + v) * 8 + 2 * tq));
                    s[v][2 * e] = -__half2float(w.x), s[v][2 * e + 1] = -__half2float(w.y);
                }
#pragma unroll
            for (int k = 0; k < b; k++) {
                fr_a<96>(a, L, b * 16, k * 16, lane);
#pragma unroll
                for (int v = 0; v < 3; v++) fr_x(x, v, k * 16), mma(s[v], a, x[0], x[1]);
            }
#pragma unroll
            for (int v = 0; v < 3; v++) { const float m[4] = {-s[v][0], -s[v][1], -s[v][2], -s[v][3]}; xst(b * 16, v, m); }
            __syncwarp();
        }
        const __half* D = Th + b * 256;
        const int m = lane >> 3;
        ldm4(a, D + ((lane & 7) + 8 * (m & 1)) * 16 + 8 * (m >> 1));
#pragma unroll
        for (int v = 0; v < 3; v++) { s[v][0] = s[v][1] = s[v][2] = s[v][3] = 0.f; fr_x(x, v, b * 16), mma(s[v], a, x[0], x[1]); }
        __syncwarp();
#pragma unroll
        for (int v = 0; v < 3; v++) xst(b * 16, v, s[v]);
        __syncwarp();
    }
    bar_b();
    // K' = diag(g_C / g) K in place, g q in place
#pragma unroll
    for (int i = 0; i < 16; i++) {
        const int w = i * PREP_B + warp, r = w < GU ? w : w - GU;   // a warp per row, 4 values per lane
        uint2* q = (uint2*)((w < GU ? K : Q) + hat<128>(r, lane * 4));
        const float f = w < GU ? kf[r] : qf[r];
        const uint2 v = *q;
        const __half2 a = *(const __half2*)&v.x, b = *(const __half2*)&v.y;
        *q = make_uint2(hp(__half2float(a.x) * f, __half2float(a.y) * f), hp(__half2float(b.x) * f, __half2float(b.y) * f));
    }
    bar_b();
    // M and N: 8 row tiles (a warp each) x (8 + 4) pairs of column tiles
    for (int i = warp; i < 8 * 12; i += PREP_B) {
        const int q = i % 12, mt = i / 12;
        float s0[4] = {0.f, 0.f, 0.f, 0.f}, s1[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int k = 0; k < 6; k++) {
            unsigned a[4], x[4];
            fr_at<128>(a, K, mt * 16, k * 16, lane);
            fr_bt<192>(x, X, q * 16, k * 16, lane);
            mma(s0, a, x[0], x[1]), mma(s1, a, x[2], x[3]);
        }
        if (q < 8) ((uint4*)z)[(mt * 8 + q) * 32 + lane] = make_uint4(hp(-s0[0], -s0[1]), hp(-s0[2], -s0[3]), hp(-s1[0], -s1[1]), hp(-s1[2], -s1[3]));
        else {
            float4* d = (float4*)(z + PS_M) + (mt * 8 + (q - 8) * 2) * 32 + lane;
            d[0] = make_float4(s0[0], s0[1], s0[2], s0[3]), d[32] = make_float4(s1[0], s1[1], s1[2], s1[3]);
        }
    }
    // P and O~: 2 row tiles x 12 pairs
    for (int i = warp; i < 24; i += PREP_B) {
        const int mt = i / 12, q = i % 12;
        float s0[4] = {0.f, 0.f, 0.f, 0.f}, s1[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int k = 0; k < 6; k++) {
            unsigned a[4], x[4];
            fr_a<96>(a, A, mt * 16, k * 16, lane);
            fr_bt<192>(x, X, q * 16, k * 16, lane);
            mma(s0, a, x[0], x[1]), mma(s1, a, x[2], x[3]);
        }
        if (q < 8) {
#pragma unroll
            for (int a = 0; a < 2; a++) {
                const __half2 u = *(const __half2*)(Q + hat<128>(mt * 16 + gq + 8 * a, q * 16 + 2 * tq)), v = *(const __half2*)(Q + hat<128>(mt * 16 + gq + 8 * a, q * 16 + 8 + 2 * tq));
                s0[2 * a] = __half2float(u.x) - s0[2 * a], s0[2 * a + 1] = __half2float(u.y) - s0[2 * a + 1];
                s1[2 * a] = __half2float(v.x) - s1[2 * a], s1[2 * a + 1] = __half2float(v.y) - s1[2 * a + 1];
            }
            ((uint4*)(z + PS_M + PS_N))[(mt * 8 + q) * 32 + lane] = make_uint4(hp(s0[0], s0[1]), hp(s0[2], s0[3]), hp(s1[0], s1[1]), hp(s1[2], s1[3]));
        } else {
            float4* d = (float4*)(z + PS_M + PS_N + PS_P) + (mt * 8 + (q - 8) * 2) * 32 + lane;
            d[0] = make_float4(s0[0], s0[1], s0[2], s0[3]), d[32] = make_float4(s1[0], s1[1], s1[2], s1[3]);
        }
    }
    if (t == PREP_A * 32) z[PSW - 32] = __float_as_uint(expf(gl[GU - 1]));
    }
}
// The scan: block = a head x VS of its 64 value rows; warps 0-7 own 16 key columns of S^T each, warps 8, 9 the outputs. The operand has to lie swizzled (hat) and is read
// by ldmatrix: with plain rows of 256 B the lanes of a read hit 4 of the 32 banks of shared memory, and those conflicts were 60 % of the kernel. VS 16: fewer blocks
// share the MMAs worse, more blocks read the same maps more often than L2 delivers
template <int C, int VS> __global__ void __launch_bounds__(320) k_pf_scan(const __grid_constant__ PfGdpP p) {
    constexpr int GHC = SHAPE<C>.GHC;
    __shared__ __align__(16) __half B[2][VS * 128];      // S as fp16 operand, [value][key]
    constexpr int NV = VS / 8;
    static_assert(NV % 2 == 0);                          // an ldmatrix feeds two value tiles
    const int h = blockIdx.x / (64 / VS), vs = blockIdx.x % (64 / VS), lane = threadIdx.x & 31, warp = threadIdx.x >> 5, gq = lane >> 2, tq = lane & 3;
    const int nc = pf_groups(p.pos, p.T), mt = warp < 8 ? warp : warp - 8;
    const bool out = warp >= 8;
    float* S = p.S + (size_t)h * GV * GK + vs * VS * GK;
    float s[NV][4];
    auto put = [&](int b) {
#pragma unroll
        for (int v = 0; v < NV; v++)
#pragma unroll
            for (int j = 0; j < 4; j++) B[b][hat<128>(v * 8 + 2 * tq + (j & 1), mt * 16 + gq + 8 * (j >> 1))] = __float2half_rn(s[v][j]);
    };
    if (!out) {
#pragma unroll
        for (int v = 0; v < NV; v++)
#pragma unroll
            for (int j = 0; j < 4; j++) s[v][j] = S[(v * 8 + 2 * tq + (j & 1)) * GK + mt * 16 + gq + 8 * (j >> 1)];
        put(0);
    }
    struct Ck { uint4 m[8]; float4 n[NV]; float g; };
    auto load = [&](Ck& k, int c) {
        const unsigned* z = p.z + ((size_t)c * GHC + h) * PSW;
        const uint4* m = (const uint4*)(out ? z + PS_M + PS_N : z) + mt * 8 * 32 + lane;
        const float4* q = (const float4*)(out ? z + PS_M + PS_N + PS_P : z + PS_M) + (mt * 8 + vs * NV) * 32 + lane;
#pragma unroll
        for (int i = 0; i < 8; i++) k.m[i] = m[i * 32];
#pragma unroll
        for (int v = 0; v < NV; v++) k.n[v] = q[v * 32];
        k.g = __uint_as_float(z[PSW - 32]);
    };
    Ck cur, nxt;
    load(nxt, 0);
    for (int c = 0; c < nc; c++) {
        cur = nxt;
        if (c + 1 < nc) load(nxt, c + 1);
        __syncthreads();                                 // the state before chunk c is in B[c & 1]
        const __half* b = B[c & 1];
        float r[NV][4];
#pragma unroll
        for (int v = 0; v < NV; v++) {
            const float4 n = cur.n[v];
            const float g = out ? 0.f : cur.g;
            r[v][0] = n.x, r[v][1] = n.y, r[v][2] = n.z, r[v][3] = n.w;
            if (!out)
#pragma unroll
                for (int j = 0; j < 4; j++) r[v][j] += g * s[v][j];
        }
#pragma unroll
        for (int k = 0; k < 8; k++) {
            const unsigned a[4] = {cur.m[k].x, cur.m[k].y, cur.m[k].z, cur.m[k].w};
#pragma unroll
            for (int v = 0; v < NV; v += 2) {
                unsigned x[4];
                fr_b<128>(x, b, v * 8, k * 16, lane);
                mma(r[v], a, x[0], x[1]), mma(r[v + 1], a, x[2], x[3]);
            }
        }
        if (out) {
            const PfGroup w = pf_group(p, c);
            const int i = w.t0 + mt * 16 + gq, end = w.t0 + w.n;
#pragma unroll
            for (int v = 0; v < NV; v++) {
                float* o = p.o + (size_t)i * (GHC * GV) + h * GV + vs * VS + v * 8 + 2 * tq;
                if (i < end) *(float2*)o = make_float2(r[v][0], r[v][1]);
                if (i + 8 < end) *(float2*)(o + 8 * GHC * GV) = make_float2(r[v][2], r[v][3]);
            }
        } else {
#pragma unroll
            for (int v = 0; v < NV; v++)
#pragma unroll
                for (int j = 0; j < 4; j++) s[v][j] = r[v][j];
            put((c + 1) & 1);
        }
    }
    if (!out)
#pragma unroll
        for (int v = 0; v < NV; v++)
#pragma unroll
            for (int j = 0; j < 4; j++) S[(v * 8 + 2 * tq + (j & 1)) * GK + mt * 16 + gq + 8 * (j >> 1)] = s[v][j];
}
// gate, RMS norm per head, norm weight: the input of wo in bf16 fragment layout. A warp per two heads, GHC / 2 warps per token
template <int C> __global__ void k_pf_gate(const float* o, const float* y, const bf16* onw, int T, bf16* x, unsigned* bad, unsigned where) {
    constexpr int GHC = SHAPE<C>.GHC, NCONV = SHAPE<C>.NCONV, GOR = SHAPE<C>.GOR, YS = SHAPE<C>.YS;
    const size_t i = (size_t)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31, n = (int)(i / (GHC / 2)), b = (int)(i % (GHC / 2)) * 128;
    if (n >= T) return;
    const int half = lane >> 4, c = b + half * 64 + (lane & 15) * 4;
    float v[4], s = 0.f;
#pragma unroll
    for (int j = 0; j < 4; j++) v[j] = o[(size_t)n * GOR + c + j] * silu(y[(size_t)n * YS + NCONV + c + j]), s += v[j] * v[j];
    s = wsum(s, 16);
    if ((lane & 15) == 0 && !finite_(s)) mark_bad(bad, where);
    s = rsqrtf(s * (1.f / GV) + 1e-5f);
#pragma unroll
    for (int j = 0; j < 4; j++) x[(size_t)n * GOR + xperm(c + j)] = f2b(v[j] * s * lo(onw[c + j]));
}
// the last three raw projections into the decode step's ring
template <int C> __global__ void k_pf_hist(const float* y, int T, int pos, float* hist) {
    constexpr int NCONV = SHAPE<C>.NCONV, YS = SHAPE<C>.YS;
    const int i = blockIdx.x * blockDim.x + threadIdx.x, k = i / NCONV, r = T - 1 - k;
    if (k < 3 && r >= 0) hist[(size_t)((pos + r) & (HRING - 1)) * NCONV + i % NCONV] = y[(size_t)r * YS + i % NCONV];
}
