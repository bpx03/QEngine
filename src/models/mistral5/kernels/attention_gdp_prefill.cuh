// GDP over a chunk of tokens on tensor cores. Piece of kernels.cuh.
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
    const float *y, *db;                                 // raw projections [T][6144], decay + beta [T][32]
    const float4* cw; const float *hist, *ea, *dt;       // taps, ring of raw projections
    unsigned* z; float *S, *o;                           // scratch; state; output [T][512] before the gate
    int T, pos;
};
DI unsigned hp(float a, float b) { const __half2 h = __floats2half2_rn(a, b); return *(const unsigned*)&h; }
DI float silu(float x) { return x / (1.f + expf(-x)); }
// fp16 matrices in shared memory, row stride R, 16-byte pieces swizzled by the row against bank conflicts
template <int R> DI int hat(int r, int c) { return r * R + ((((c >> 3) ^ (r & (R % 64 ? 3 : 7))) << 3) | (c & 7)); }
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
constexpr int PF_PREP_SMEM = (GU * 128 + GU * 192 + GC * 128 + GU * 96 + 6 * 256 + GC * 96) * 2 + GU * 3 * 4;
constexpr int PREP_W = 12;                               // warps: shared memory allows one block per SM
__global__ void __launch_bounds__(PREP_W * 32) k_pf_prep(const __grid_constant__ PfGdpP p) {   // grid: 8 heads x chunks
    extern __shared__ __align__(16) char sm[];
    __half *K = (__half*)sm, *X = K + GU * 128, *Q = X + GU * 192, *L = Q + GC * 128, *Th = L + GU * 96, *A = Th + 6 * 256;   // X = [W | U~]
    float *gl = (float*)(A + GC * 96), *be = gl + GU, *gk = be + GU;
    const int h = blockIdx.x, c = blockIdx.y, t = threadIdx.x, lane = t & 31, warp = t >> 5, gq = lane >> 2, tq = lane & 3;
    const int t0 = c * GC, n = min(GC, p.T - t0);
    unsigned* z = p.z + ((size_t)c * GHC + h) * PSW;
    if (t < GU) {                                        // betas and log decays, padded tokens change nothing
        const int i = t / 3, a = t % 3;
        float b = 0.f, d = 0.f;
        if (i < n) {
            const float* q = p.db + (size_t)(t0 + i) * (4 * GHC);
            b = 1.f / (1.f + expf(-q[GHC + h * 3 + a]));
            if (a == 0) { const float x = q[h] + p.dt[h]; d = -p.ea[h] * (fmaxf(x, 0.f) + log1pf(expf(-fabsf(x)))); }
        }
        be[t] = b, gk[t] = d;
    }
    __syncthreads();
    if (t < GU) { float s = 0.f; for (int i = 0; i <= t; i += 1) s += gk[i]; gl[t] = s; }
    // conv and SiLU; keys and queries to unit length. A warp takes the 7 vectors (q, 3 k, 3 v) of 4 tokens, one after another
    auto raw = [&](int r, int ch) -> float {
        if (r >= 0) return p.y[(size_t)r * YS + ch];
        const int q = p.pos + r;
        return q < 0 ? 0.f : p.hist[(size_t)(q & (HRING - 1)) * NCONV + ch];
    };
#pragma unroll 1
    for (int jb = warp; jb < 7 * 8; jb += PREP_W) {
        const int u = jb >> 3, tg = jb & 7;
        const int nv = u < 4 ? 4 : 2, base = u == 0 ? h * 128 : u < 4 ? GQR + (h * 3 + u - 1) * 128 : 4 * GQR + (h * 3 + u - 4) * 64;
        float f[7][4];
        float4 w[4];
#pragma unroll
        for (int j = 0; j < 4; j++) if (j < nv) {
            w[j] = p.cw[base + lane * nv + j];
#pragma unroll
            for (int i = 0; i < 7; i++) { const int r = t0 + tg * 4 + i - 3; f[i][j] = r < t0 + n ? raw(r, base + lane * nv + j) : 0.f; }
        }
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const int tk = tg * 4 + i;
            float v[4] = {0.f, 0.f, 0.f, 0.f}, s = 0.f;
#pragma unroll
            for (int j = 0; j < 4; j++) if (j < nv && tk < n) v[j] = silu((w[j].x * f[i + 3][j] + w[j].z * f[i + 1][j]) + (w[j].y * f[i + 2][j] + w[j].w * f[i][j])), s += v[j] * v[j];
            if (u < 4) {
                s = rsqrtf(wsum(s) + 1e-6f) * (u == 0 ? 0.08838834764831845f : 1.f);
                __half* d = u == 0 ? Q : K;
                const int r = u == 0 ? tk : tk * 3 + u - 1;
#pragma unroll
                for (int j = 0; j < 4; j += 2) *(unsigned*)(d + hat<128>(r, lane * 4 + j)) = hp(v[j] * s, v[j + 1] * s);
            } else {                                     // right-hand side diag(b) V, the rows [128, 192) of X's columns
                const int r = tk * 3 + u - 4;
                const float b = be[r];
                *(unsigned*)(X + hat<192>(r, 128 + lane * 2)) = hp(v[0] * b, v[1] * b);
            }
        }
    }
    __syncthreads();
    const float gC = gl[GU - 1];
    // the rest of the right-hand side: diag(b g) K
    for (int i = t; i < GU * 64; i += PREP_W * 32) {
        const int r = i >> 6, q = (i & 63) * 2;
        const __half2 v = *(const __half2*)(K + hat<128>(r, q));
        const float f = be[r] * expf(gl[r]);
        *(unsigned*)(X + hat<192>(r, q)) = hp(__half2float(v.x) * f, __half2float(v.y) * f);
    }
    // L (lower tiles) and A: products of unit vectors, then the factors
    auto store = [&](__half* D, int r0, int c0, const float (&s)[4], bool isL) {
#pragma unroll
        for (int a = 0; a < 2; a++) {
            const int r = r0 + gq + 8 * a, q = c0 + 2 * tq, e = isL ? r : 3 * r + 2;
            float v[2];
#pragma unroll
            for (int j = 0; j < 2; j++) v[j] = (isL ? q + j < e : q + j <= e) ? s[2 * a + j] * expf(gl[e] - gl[q + j]) * (isL ? be[r] : 1.f) : 0.f;
            *(unsigned*)(D + hat<96>(r, q)) = hp(v[0], v[1]);
        }
    };
    for (int i = warp; i < 8 * 6; i += PREP_W) {              // tiles (row of 16, pair of 8 columns); rows 6, 7: the queries
        const int mt = i / 6, nt = i % 6;
        if (mt < 6 && nt > mt) { for (int j = 0; j < 2; j++) { const float zz[4] = {0.f, 0.f, 0.f, 0.f}; store(L, mt * 16, nt * 16 + 8 * j, zz, true); } continue; }
        float s0[4] = {0.f, 0.f, 0.f, 0.f}, s1[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int k = 0; k < 8; k++) {
            unsigned a[4], b[4];
            if (mt < 6) fr_a<128>(a, K, mt * 16, k * 16, lane);
            else fr_a<128>(a, Q, (mt - 6) * 16, k * 16, lane);
            fr_b<128>(b, K, nt * 16, k * 16, lane);
            mma(s0, a, b[0], b[1]), mma(s1, a, b[2], b[3]);
        }
        if (mt < 6) store(L, mt * 16, nt * 16, s0, true), store(L, mt * 16, nt * 16 + 8, s1, true);
        else store(A, (mt - 6) * 16, nt * 16, s0, false), store(A, (mt - 6) * 16, nt * 16 + 8, s1, false);
    }
    __syncthreads();
    // inverses of the six 16 x 16 diagonal blocks of I + L, a lane per column
    if (warp < 6 && lane < 16) {
        __half* D = Th + warp * 256;
        float x[16];
#pragma unroll 1
        for (int r = 0; r < 16; r++) {
            float s = r == lane ? 1.f : 0.f;
            for (int l = lane; l < r; l++) s -= __half2float(L[hat<96>(warp * 16 + r, warp * 16 + l)]) * x[l];
            x[r] = r < lane ? 0.f : s;
            D[r * 16 + lane] = __float2half_rn(x[r]);
        }
    }
    __syncthreads();
    // blocked forward substitution on the 192 columns of X: 12 column pairs of 8, 8 warps
    auto xst = [&](int r0, int c0, const float (&s)[4]) {
#pragma unroll
        for (int a = 0; a < 2; a++) *(unsigned*)(X + hat<192>(r0 + gq + 8 * a, c0 + 2 * tq)) = hp(s[2 * a], s[2 * a + 1]);
    };
#pragma unroll 1
    for (int b = 0; b < 6; b++) {
        float s[2][2][4];
        __syncwarp();
#pragma unroll
        for (int v = 0; v < (PREP_W < 12 ? 2 : 1); v++) {
            const int q = warp + PREP_W * v;                  // 12 pairs of column tiles
            if (q >= 12) break;
#pragma unroll
            for (int j = 0; j < 2; j++)
#pragma unroll
                for (int a = 0; a < 2; a++) {
                    const __half2 w = *(const __half2*)(X + hat<192>(b * 16 + gq + 8 * a, q * 16 + 8 * j + 2 * tq));
                    s[v][j][2 * a] = -__half2float(w.x), s[v][j][2 * a + 1] = -__half2float(w.y);
                }
            for (int k = 0; k < b; k++) {
                unsigned a[4], x[4];
                fr_a<96>(a, L, b * 16, k * 16, lane);
                fr_bt<192>(x, X, q * 16, k * 16, lane);
                mma(s[v][0], a, x[0], x[1]), mma(s[v][1], a, x[2], x[3]);
            }
        }
        __syncwarp();
#pragma unroll
        for (int v = 0; v < (PREP_W < 12 ? 2 : 1); v++) {
            const int q = warp + PREP_W * v;
            if (q >= 12) break;
#pragma unroll
            for (int j = 0; j < 2; j++) {
                const float m[4] = {-s[v][j][0], -s[v][j][1], -s[v][j][2], -s[v][j][3]};
                xst(b * 16, q * 16 + 8 * j, m);
            }
        }
        __syncwarp();
#pragma unroll
        for (int v = 0; v < (PREP_W < 12 ? 2 : 1); v++) {
            const int q = warp + PREP_W * v;
            if (q >= 12) break;
            unsigned a[4], x[4];
            const __half* D = Th + b * 256;
            const int m = lane >> 3;
            ldm4(a, D + ((lane & 7) + 8 * (m & 1)) * 16 + 8 * (m >> 1));
            fr_bt<192>(x, X, q * 16, b * 16, lane);
            float u[2][4] = {};
            mma(u[0], a, x[0], x[1]), mma(u[1], a, x[2], x[3]);
#pragma unroll
            for (int j = 0; j < 2; j++)
#pragma unroll
                for (int e = 0; e < 4; e++) s[v][j][e] = u[j][e];
        }
        __syncwarp();
#pragma unroll
        for (int v = 0; v < (PREP_W < 12 ? 2 : 1); v++) {
            const int q = warp + PREP_W * v;
            if (q >= 12) break;
            xst(b * 16, q * 16, s[v][0]), xst(b * 16, q * 16 + 8, s[v][1]);
        }
    }
    __syncthreads();
    // K' = diag(g_C / g) K in place, g q in place
    for (int i = t; i < (GU + GC) * 64; i += PREP_W * 32) {
        const int r = i >> 6, q = (i & 63) * 2;
        __half2* w = (__half2*)((r < GU ? K : Q) + hat<128>(r < GU ? r : r - GU, q));
        const float f = r < GU ? expf(gC - gl[r]) : expf(gl[3 * (r - GU) + 2]);
        const __half2 v = *w;
        *(unsigned*)w = hp(__half2float(v.x) * f, __half2float(v.y) * f);
    }
    __syncthreads();
    // M and N: 8 row tiles (a warp each) x (8 + 4) pairs of column tiles
    for (int i = warp; i < 8 * 12; i += PREP_W) {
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
    for (int i = warp; i < 24; i += PREP_W) {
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
    if (t == 0) z[PSW - 32] = __float_as_uint(expf(gC));
}
// The scan: block = a head x VS of its 64 value rows; warps 0-7 own 16 key columns of S^T each, warps 8, 9 the outputs
template <int VS> __global__ void __launch_bounds__(320) k_pf_scan(const __grid_constant__ PfGdpP p) {
    __shared__ __align__(16) __half B[2][VS * 128];      // S as fp16 operand, [value][key]
    constexpr int NV = VS / 8;
    const int h = blockIdx.x / (64 / VS), vs = blockIdx.x % (64 / VS), lane = threadIdx.x & 31, warp = threadIdx.x >> 5, gq = lane >> 2, tq = lane & 3;
    const int nc = (p.T + GC - 1) / GC, mt = warp < 8 ? warp : warp - 8;
    const bool out = warp >= 8;
    float* S = p.S + (size_t)h * GV * GK + vs * VS * GK;
    float s[NV][4];
    auto put = [&](int b) {
#pragma unroll
        for (int v = 0; v < NV; v++)
#pragma unroll
            for (int j = 0; j < 4; j++) B[b][(v * 8 + 2 * tq + (j & 1)) * 128 + mt * 16 + gq + 8 * (j >> 1)] = __float2half_rn(s[v][j]);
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
#pragma unroll
            for (int k = 0; k < 8; k++) {
                const unsigned a[4] = {cur.m[k].x, cur.m[k].y, cur.m[k].z, cur.m[k].w};
                const unsigned* q = (const unsigned*)(b + (v * 8 + gq) * 128 + k * 16 + 2 * tq);
                mma(r[v], a, q[0], q[4]);
            }
        }
        if (out) {
            const int i = c * GC + mt * 16 + gq;
#pragma unroll
            for (int v = 0; v < NV; v++) {
                float* o = p.o + (size_t)i * (GHC * GV) + h * GV + vs * VS + v * 8 + 2 * tq;
                if (i < p.T) *(float2*)o = make_float2(r[v][0], r[v][1]);
                if (i + 8 < p.T) *(float2*)(o + 8 * GHC * GV) = make_float2(r[v][2], r[v][3]);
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
__global__ void k_pf_gate(const float* o, const float* y, const bf16* onw, int T, bf16* x, unsigned* bad, unsigned where) {
    const size_t i = (size_t)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
#if M5_NG == 3
    const int lane = threadIdx.x & 31, n = (int)(i >> 2), b = (int)(i & 3) * 128;
#else
    const int lane = threadIdx.x & 31, n = (int)(i / (GHC / 2)), b = (int)(i % (GHC / 2)) * 128;
#endif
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
__global__ void k_pf_hist(const float* y, int T, int pos, float* hist) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x, k = i / NCONV, r = T - 1 - k;
    if (k < 3 && r >= 0) hist[(size_t)((pos + r) & (HRING - 1)) * NCONV + i % NCONV] = y[(size_t)r * YS + i % NCONV];
}
