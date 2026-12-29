// Attention of a prefill chunk over a long history, split over the cards by rows. Piece of kernels_base.cuh. Every card holds the K/V rows of its positions (kv_split.h) and attends over them for all heads;
// the partial sums go to the card that owns the head. So only a card's own rows come from host memory, a third of the history, and no card needs the others' rows.
//   k_pf_qpack   the queries of this card's heads in fp16, for all cards
//   k_pf_lists   per pair of tokens the selected rows of this card in ascending order, as addresses, with a bit per token (from masks; k_pf_merge: from packed selections)
//   k_pf_attn_h  the attention: partial sums of all heads
//   k_pf_attn_s  the partial sums of all cards for this card's heads -> their outputs
// Two tokens share about half of their rows, 16 only a sixth: a product over the union of 16 tokens is mostly masked away. So the 16 rows of an MMA are two tokens x eight heads,
// not 16 tokens of one head: 2.7 times fewer products for more bytes, which the L2 has, as neighbours ask for the same rows at the same time.
// A pair is an even position and the next one, wherever a lane or a prompt starts or ends (`odd`: the first pair of the launch lacks its first token): partners share products, so the state would
// depend on the cuts otherwise. The sums of a card go over its rows in order, the cards' sums are added up in the order of the turns: nothing depends on the lane or on who does the work.
// A warp works alone: it takes the next pair and half of the heads from a counter until none is left. Its shared memory is a ring of three pieces, K of a tile of 16 rows, V of the tile, K of the
// next ..; a piece is asked for two pieces ahead, when the one before the last has been used. K and V go from codes to fp16 by bit moves in the registers; the scales (one per row and 128 values)
// go to logits and weights. The columns of q and K, and those of V, are dealt out so that a lane reads its values in one piece: a sum does not depend on the names of the columns.
constexpr int PG = 2;                                    // tokens of a group
constexpr int NHA = 16, PSB = 512 + 32;                  // heads of the layer; bytes of a partial sum of a token and head: weighted V relative to the maximum, int16 with a step per 32 columns (lk_step, prefill_gemm.cuh); the 8 steps in bf16; maximum, normaliser; whole 16 bytes
// Where this card's rows of a conversation lie. An address: 16-byte units from `copy`; with the top bit from `kv`, the card's cache in pages
struct PfHistRows {
    const char *copy, *kv; unsigned c0; int own, seq; Pages pg;   // copy: 0: the rows lie in kv; c0: place 0 in the copy; own: this card's turn
    template <int C, int SP> DI bool mine(int pos) const { return !SP || at_turn<C, SP>(pos) == own; }
    template <int C, int F, int SP> DI unsigned at(int pos) const {
        const int pl = SP ? at_place<C, SP>(pos) : pos;
        return copy ? c0 + (unsigned)pl * (KvF<F>::kvb / 16) : 0x80000000u | (unsigned)at_row<C, SP>(pg, seq, pl, pg.kv) * (KvF<F>::kvb / 16);
    }
    DI const char* ptr(unsigned a) const { return (a >> 31 ? kv : copy) + (size_t)(a & 0x7fffffffu) * 16; }
};
template <int = 0> __global__ void k_pf_qpack(const float* y, int ldy, int nh, __half* q) {   // a block per token, a warp per head; y [T][ldy], q [T][nh][256]
    const int h = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const float* s = y + (size_t)blockIdx.x * ldy + h * 256 + lane * 8;
    unsigned* d = (unsigned*)(q + ((size_t)blockIdx.x * nh + h) * 256 + lane * 8);
#pragma unroll
    for (int i = 0; i < 4; i++) { const float2 z = ((const float2*)s)[i]; d[i] = hp(z.x, z.y); }
}
// Selections: a mask per token [T][words], or, mask 0, lists as k_pf_selpack writes them [token][SPK]: `mine` holds those of the tokens m0 .. m1 - 1 (counted from the first token of `sel`), `sel` the others.
// T tokens from t0 on. odd: the first group starts at token -1. ad, tm [group][cap]; nt: tiles and first token (row: of the first group); job: a counter to zero for the attention, or 0
struct PfListP { const unsigned* mask; int words; const char *sel, *mine; int m0, m1, t0, T, cap, odd, row; unsigned* ad; unsigned char* tm; int2* nt; int* job; PfHistRows rows; };
DI void h_list_end(const PfListP& p, int q, int t, int at, unsigned tail) {   // up to a whole tile: the last row again, for nobody
    if (t < 16 && at + t < ((at + 15) & ~15)) p.ad[(size_t)q * p.cap + at + t] = tail, p.tm[(size_t)q * p.cap + at + t] = 0;
    if (t == 0) { p.nt[q] = make_int2((at + 15) >> 4, p.row + q * PG); if (!q && p.job) *p.job = 0; }
}
template <int C, int F, int SP> __global__ void __launch_bounds__(256) k_pf_lists(const __grid_constant__ PfListP p) {   // a block per group, from masks
    __shared__ int ws[8];
    __shared__ unsigned tail;
    const int q = blockIdx.x, t = threadIdx.x, lane = t & 31, warp = t >> 5;
    unsigned* ad = p.ad + (size_t)q * p.cap;
    unsigned char* tm = p.tm + (size_t)q * p.cap;
    int at = 0;
    for (int w0 = 0; w0 < p.words; w0 += 256) {
        unsigned m[PG], u = 0u;
        const bool in = w0 + t < p.words && p.rows.template mine<C, SP>((w0 + t) * 32);   // 32 positions lie side by side on one card
#pragma unroll
        for (int i = 0; i < PG; i++) { const int k = q * PG + i - p.odd; m[i] = in && k >= 0 && k < p.T ? p.mask[(size_t)k * p.words + w0 + t] : 0u; u |= m[i]; }
        const int c = __popc(u);
        int s = c;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) { const int z = __shfl_up_sync(0xffffffffu, s, o); if (lane >= o) s += z; }
        if (lane == 31) ws[warp] = s;
        __syncthreads();
        int k = at + s - c, all = 0;
#pragma unroll
        for (int i = 0; i < 8; i++) { if (i < warp) k += ws[i]; all += ws[i]; }
        if (u) {
            const unsigned a0 = p.rows.template at<C, F, SP>((w0 + t) * 32);
            if (k + c == at + all) tail = a0 + (31 - __clz(u)) * (KvF<F>::kvb / 16);
            for (; u; u &= u - 1u, k++) {
                const int b = __ffs(u) - 1;
                unsigned v = 0u;
#pragma unroll
                for (int i = 0; i < PG; i++) v |= ((m[i] >> b) & 1u) << i;
                ad[k] = a0 + b * (KvF<F>::kvb / 16), tm[k] = (unsigned char)v;
            }
        }
        at += all;
        __syncthreads();
    }
    h_list_end(p, q, t, at, tail);
}
struct HlSm { int A[2][KSEL], B[2][KSEL], end[2][SPN], ws[8]; unsigned short dup[KSEL + 1]; };   // shared memory of k_pf_merge: the two lists, this card's rows of them, rows of the second one before an entry that the first one has too
template <int C, int F, int SP> __global__ void __launch_bounds__(256) k_pf_merge(const __grid_constant__ PfListP p) {   // the same from two sorted lists
    __shared__ HlSm m;
    const int q = blockIdx.x, t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const unsigned short* y[2];
#pragma unroll
    for (int x = 0; x < 2; x++) {
        const int j = q * PG + x - p.odd, k = p.t0 + j;
        y[x] = (const unsigned short*)(k >= p.m0 && k < p.m1 ? p.mine + (size_t)(k - p.m0) * SPK : p.sel + (size_t)k * SPK);
        if (t < SPN) m.end[x][t] = j >= 0 && j < p.T ? y[x][t] : 0;
    }
    __syncthreads();
    if (t < 2) for (int i = 1; i < SPN; i++) m.end[t][i] += m.end[t][i - 1];
    __syncthreads();
#pragma unroll
    for (int x = 0; x < 2; x++) for (int i = t, b = 0; i < m.end[x][SPN - 1]; i += 256) { while (i >= m.end[x][b]) b++; m.A[x][i] = b << 16 | y[x][SPN + i]; }
    auto scan = [&](int c, int& all) {                   // over the threads: the sum before this one
        int s = c;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) { const int z = __shfl_up_sync(0xffffffffu, s, o); if (lane >= o) s += z; }
        if (lane == 31) m.ws[warp] = s;
        __syncthreads();
        s -= c, all = 0;
#pragma unroll
        for (int i = 0; i < 8; i++) { if (i < warp) s += m.ws[i]; all += m.ws[i]; }
        __syncthreads();
        return s;
    };
    __syncthreads();
    int n[2];
#pragma unroll
    for (int x = 0; x < 2; x++) {                        // this card's rows, side by side
        int c = 0;
        unsigned own = 0u;
#pragma unroll
        for (int i = 0; i < 8; i++) { const int j = t * 8 + i; if (j < m.end[x][SPN - 1] && p.rows.template mine<C, SP>(m.A[x][j])) own |= 1u << i, c++; }
        int o = scan(c, n[x]);
#pragma unroll
        for (int i = 0; i < 8; i++) if (own >> i & 1u) m.B[x][o++] = m.A[x][t * 8 + i];
    }
    __syncthreads();
    const int *a = m.B[0], *b = m.B[1], na = n[0], nb = n[1];
    auto below = [](const int* v, int n, int r) { int o = 0; for (int s = KSEL; s; s >>= 1) if (o + s <= n && v[o + s - 1] < r) o += s; return o; };   // entries under r
    int at[8], c = 0, all;
#pragma unroll
    for (int i = 0; i < 8; i++) {
        const int j = t * 8 + i;
        at[i] = -1;
        if (j >= nb) continue;
        const int k = below(a, na, b[j]);
        if (k < na && a[k] == b[j]) c++; else at[i] = k;
    }
    int d = scan(c, all);
    unsigned* ad = p.ad + (size_t)q * p.cap;
    unsigned char* tm = p.tm + (size_t)q * p.cap;
#pragma unroll
    for (int i = 0; i < 8; i++) {
        const int j = t * 8 + i;
        if (j >= nb) break;
        m.dup[j] = (unsigned short)d;
        if (at[i] < 0) { d++; continue; }
        const int k = at[i] + j - d;
        ad[k] = p.rows.template at<C, F, SP>(b[j]), tm[k] = 2;
    }
    if (t == 0) m.dup[nb] = (unsigned short)all;
    __syncthreads();
    for (int i = t; i < na; i += 256) {
        const int j = below(b, nb, a[i]), k = i + j - m.dup[j];
        ad[k] = p.rows.template at<C, F, SP>(a[i]), tm[k] = j < nb && b[j] == a[i] ? 3 : 1;
    }
    const int u = na + nb - all;
    h_list_end(p, q, t, u, t < 16 && u ? p.rows.template at<C, F, SP>(max(na ? a[na - 1] : 0, nb ? b[nb - 1] : 0)) : 0u);
}
struct PfAttnH {
    const __half* q[NHA]; char* out[NHA]; int qs[NHA], os[NHA], nh;   // of every head: queries [T][256] and partial sums [T], tokens qs values and os bytes apart; nh: heads
    int T, cap, jobs; int* job;                          // T tokens; cap: of the lists; jobs: (pair, half of the heads)
    const unsigned* ad; const unsigned char* tm; const int2* nt; PfHistRows rows;
};
template <int F> struct HSm {                            // shared memory of a warp: three pieces (K or V of 16 rows), the scales of two tiles
    static constexpr int SB = KvF<F>::K4 ? 16 : 8;       // bytes of a row's scales
    static constexpr int VB = (KvF<F>::kvb - (KvF<F>::RAW ? 0 : 16)) / 2, PC = 16 * VB, SC = 3 * PC, WB = SC + 32 * SB, W = KvF<F>::RAW ? 4 : 8;   // bytes of a row of a piece, of a piece, of a warp; warps of a block
};
static_assert(HSm<KV_FP8>::VB == 256 && HSm<KV_BF16>::VB == 512 && HSm<KV_K4>::VB == 128);
// two E4M3 codes (sign, 7 bits), one in the low byte of each half, as fp16 values * 2^-8. (code + its sign bit) * 128: the carry moves the sign one place further up than the rest. Multiplications,
// as they leave the integer units free
DI unsigned h_two(unsigned p) { return (p & 0x00800080u) * 128u + p * 128u; }
// ---- 4 bits (kv_form.h). A lane {g, t} has of the K rows g and g + 8 the pieces t and t + 4, of the V rows 2 t, 2 t + 1, 8 + 2 t, 9 + 2 t the piece g. All pieces have the same groups at the same places, so a
// product is always inside one group of 32 columns, and the group's scales go to its partial logits and to the weights
DI unsigned word_of(const uint4& v, int w) { return w == 0 ? v.x : w == 1 ? v.y : w == 2 ? v.z : v.w; }
HD constexpr int k4_qcol(int k, int t) { return (k >> 1) * 32 + ((k & 1) * 4 + t) * 4; }   // of product k (0 .. 15: group, half of its pieces): the lane's first column; + 0, 1 and + 2, 3
// Logits of the groups 4 half .. 4 half + 3 for the 8 columns of a token pair: l [rows n][4] += products x scales, times 2^-112. z [n][piece t, t + 4]; q: products 0 .. 7 of the half; sc [n][row 2 t + i]
DI void k4_logits(float (&l)[2][4], const uint4 (&z)[2][2], const unsigned (*q)[4], const uint4 (&sc)[2][2], int half) {
#pragma unroll
    for (int j = 0; j < 2; j++) {                        // a word: two groups
        float c[2][2][4];
#pragma unroll
        for (int i = 0; i < 16; i++) c[i >> 3][i >> 2 & 1][i & 3] = 0.f;
#pragma unroll
        for (int h = 0; h < 2; h++)
#pragma unroll
            for (int x = 0; x < 4; x++) {                // the four sums take turns
                const int e = x >> 1, n = x & 1;
                const unsigned w = word_of(z[n][h], half * 2 + j);
                mma(c[e][n], q[(j * 2 + e) * 2 + h], k4_two(w, e * 2), k4_two(w, e * 2 + 1));
            }
#pragma unroll
        for (int e = 0; e < 2; e++)
#pragma unroll
            for (int n = 0; n < 2; n++)
#pragma unroll
                for (int i = 0; i < 4; i++) l[n][i] += c[e][n][i] * k4_tiny(half ? sc[n][i & 1].z : sc[n][i & 1].x, j * 2 + e);
    }
}
// The weighted V of the same groups: o [16 products of the half][4] += weights x V. w [n][token]: the weights of rows 2 t, 2 t + 1 as fp16 pairs; z: the rows' pieces
DI void k4_values(float (*o)[4], const uint4 (&z)[4], const unsigned (&w)[2][2], const uint4 (&sc)[2][2], int half) {
#pragma unroll
    for (int j = 0; j < 2; j++) {
        unsigned pf[2][4];                               // [group of the word]: the weights times its scales, whose bytes are the upper bits of fp16 values
#pragma unroll
        for (int e = 0; e < 2; e++)
#pragma unroll
            for (int n = 0; n < 2; n++) {
                const unsigned a = half ? sc[n][0].w : sc[n][0].y, b = half ? sc[n][1].w : sc[n][1].y, s = (__byte_perm(a, b, 0x4400u + 0x1111u * (j * 2 + e)) & 0x00ff00ffu) << 7;
#pragma unroll
                for (int k = 0; k < 2; k++) { const __half2 y = __hmul2(*(const __half2*)&w[n][k], *(const __half2*)&s); pf[e][2 * n + k] = *(const unsigned*)&y; }
            }
#pragma unroll
        for (int f = 0; f < 2; f++) {
            const unsigned sel = f ? 0x7632u : 0x5410u;
            const unsigned u = __byte_perm(word_of(z[0], half * 2 + j), word_of(z[1], half * 2 + j), sel), v = __byte_perm(word_of(z[2], half * 2 + j), word_of(z[3], half * 2 + j), sel);
#pragma unroll
            for (int k = 0; k < 4; k++) mma(o[j * 8 + f * 4 + k], pf[k >> 1], k4_two(u, k), k4_two(v, k));
        }
    }
}
// The end of a job: groups 4 half .. 4 half + 3 of a token's partial sum, o [16][2 r + i], as int16 by columns with a step per group, as the other forms write them
DI void k4_partial(char* d, const float (*o)[4], int r, int half, int t) {
#pragma unroll
    for (int e = 0; e < 4; e++) {
        const int n0 = (e >> 1) * 8 + (e & 1) * 2;       // products n0, n0 + 1 (columns 0, 2), n0 + 4, n0 + 5 (columns 1, 3)
        unsigned m = 0u;
#pragma unroll
        for (int k = 0; k < 4; k++) { const int n = n0 + (k >> 1) * 4 + (k & 1); m = max(m, lk_mag(o[n][2 * r], o[n][2 * r + 1])); }
        m = max(m, __shfl_xor_sync(0xffffffffu, m, 1)), m = max(m, __shfl_xor_sync(0xffffffffu, m, 2));
        const bf16 step = lk_step(m);
        const float is = 1.f / lo(step);
        if (t == 0) ((bf16*)(d + 512))[half * 4 + e] = step;
        auto i16 = [&](int n, int i) { return __float_as_uint(fmaf(o[n][2 * r + i], is, 12582912.f)); };
#pragma unroll
        for (int i = 0; i < 2; i++)
#pragma unroll
            for (int k = 0; k < 2; k++) *(unsigned*)(d + ((half * 4 + e) * 32 + (2 * t + i) * 4 + 2 * k) * 2) = (i16(n0 + k, i) & 0xffffu) | i16(n0 + 4 + k, i) << 16;
    }
}
template <int F> __global__ void __launch_bounds__(HSm<F>::W * 32) k_pf_attn_h(const __grid_constant__ PfAttnH p) {   // a block per SM
    constexpr bool RAW = KvF<F>::RAW, K4 = KvF<F>::K4;
    using S = HSm<F>;
    extern __shared__ __align__(16) char smem[];
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;   // g: the head
    char* sm = smem + (threadIdx.x >> 5) * S::WB;
    for (;;) {
        int j = lane ? 0 : atomicAdd(p.job, 1);
        j = __shfl_sync(0xffffffffu, j, 0);
        if (j >= p.jobs) return;
        const int HV = (p.nh + 7) >> 3, grp = j / HV, h = j % HV * 8 + g, nt = p.nt[grp].x, rA = p.nt[grp].y, rB = rA + 1;   // h: the lane group's head
        const unsigned* ad = p.ad + (size_t)grp * p.cap;
        const unsigned char* tm = p.tm + (size_t)grp * p.cap;
        const __half* hq = h < p.nh ? p.q[h] : nullptr;
        const int hs = h < p.nh ? p.qs[h] : 0;
        unsigned qf[16][4];                              // q by columns [half][lane t][8 x 4]
#pragma unroll
        for (int k = 0; k < 16; k++)
#pragma unroll
            for (int r = 0; r < 4; r++) {
                const int row = (r & 1) ? rB : rA;
                qf[k][r] = row >= 0 && row < p.T && hq ? *(const unsigned*)(hq + (size_t)row * hs + (K4 ? k4_qcol(k, t) : (k >> 3) * 128 + t * 32 + (k & 7) * 4) + (r >> 1) * 2) : 0u;
            }
        struct { float o[32][4], xA, xB, zA, zB; } s;    // weighted V for the head of both tokens (A, B), their maxima and normalisers
        unsigned na[8], nm[2] = {0u, 0u};                // of the next tile to ask for: addresses of the rows that this lane copies, token bits of two neighbouring rows each
        auto look = [&](int k) {
            if (k >= nt) return;
            if constexpr (K4) {                          // four rows a lane, a piece of 8 lanes
                const uint4 a = *(const uint4*)(ad + k * 16 + (lane >> 3) * 4);
                na[0] = a.x, na[1] = a.y, na[2] = a.z, na[3] = a.w;
#pragma unroll
                for (int n = 0; n < 2; n++) nm[n] = *(const unsigned short*)(tm + k * 16 + n * 8 + 2 * t);
                return;
            }
            const uint4 a = *(const uint4*)(ad + k * 16 + (lane >> 4) * 8), b = *(const uint4*)(ad + k * 16 + (lane >> 4) * 8 + 4);
            na[0] = a.x, na[1] = a.y, na[2] = a.z, na[3] = a.w, na[4] = b.x, na[5] = b.y, na[6] = b.z, na[7] = b.w;
#pragma unroll
            for (int n = 0; n < 2; n++) nm[n] = *(const unsigned short*)(tm + k * 16 + n * 8 + 2 * t);
        };
        auto issue = [&](int f) {                        // piece f of the job: K of tile f / 2 with its scales, V
            char* d = sm + f % 3 * S::PC;
            if constexpr (K4) {
#pragma unroll
                for (int i = 0; i < 4; i++) cp16(d + ((lane >> 3) * 4 + i) * S::VB + (lane & 7) * 16, p.rows.ptr(na[i]) + (f & 1) * S::VB + (lane & 7) * 16);
                if (!(f & 1) && (lane & 4) == 0) cp16(sm + S::SC + (f >> 1 & 1) * 256 + ((lane >> 3) * 4 + (lane & 3)) * 16, p.rows.ptr(lane & 2 ? lane & 1 ? na[3] : na[2] : lane & 1 ? na[1] : na[0]) + K4_SC);   // (a variable index would put na on the stack)
                cp_commit();
                return;
            }
#pragma unroll
            for (int i = 0; i < 8; i++) {
                const int row = (lane >> 4) * 8 + i;
                const char* a = p.rows.ptr(na[i]) + (f & 1) * S::VB;
#pragma unroll
                for (int x = 0; x < S::VB / 256; x++) cp16(d + row * S::VB + x * 256 + (lane & 15) * 16, a + x * 256 + (lane & 15) * 16);
            }
            if (!RAW && !(f & 1)) {
                const int i = lane & 7;
                if ((lane & 8) == 0) cp8(sm + S::SC + (f >> 1 & 1) * 128 + ((lane >> 4) * 8 + i) * 8, p.rows.ptr(na[i]) + 512);
            }
            cp_commit();
        };
        const int NF = nt * 2;                           // pieces
        look(0);
        unsigned m0[2] = {nm[0], nm[1]}, m1[2] = {0u, 0u};   // token bits of the tile at work, of the next
        if (NF) { issue(0), issue(1), look(1); m1[0] = nm[0], m1[1] = nm[1]; }
#pragma unroll
        for (int n = 0; n < 32; n++)
#pragma unroll
            for (int i = 0; i < 4; i++) s.o[n][i] = 0.f;
        s.xA = s.xB = -1e30f, s.zA = s.zB = 0.f;
        for (int k = 0; k < nt; k++) {
            const int f = k * 2;
            cp_wait_but(1);
            __syncwarp();
            if (f + 2 < NF) issue(f + 2);
            const char *kp = sm + f % 3 * S::PC, *vp = sm + (f + 1) % 3 * S::PC;
            float l[2][2][4], L[2][4], fV[2][2][2];  // logits [n][half]; scales of V [half][n][row]
#pragma unroll
            for (int i = 0; i < 16; i++) l[i >> 3][i >> 2 & 1][i & 3] = 0.f;
            uint4 s4[2][2];                          // 4 bits: the scale bytes of rows n * 8 + 2 t + i
            if constexpr (K4) {
                uint4 z[2][2];
#pragma unroll
                for (int i = 0; i < 4; i++) z[i >> 1][i & 1] = *(const uint4*)(kp + ((i >> 1) * 8 + g) * S::VB + ((i & 1) * 4 + t) * 16), s4[i >> 1][i & 1] = *(const uint4*)(sm + S::SC + (k & 1) * 256 + ((i >> 1) * 8 + 2 * t + (i & 1)) * 16);
#pragma unroll
                for (int h2 = 0; h2 < 2; h2++) {
                    float x[2][4] = {};
                    k4_logits(x, z, qf + h2 * 8, s4, h2);
#pragma unroll
                    for (int i = 0; i < 8; i++) l[i >> 2][h2][i & 3] = x[i >> 2][i & 3];
                }
            } else
#pragma unroll
            for (int y = 0; y < (RAW ? 4 : 2); y++) {
                uint4 z[2][2];
#pragma unroll
                for (int i = 0; i < 4; i++) z[i >> 1][i & 1] = *(const uint4*)(kp + ((i >> 1) * 8 + g) * S::VB + ((i & 1) * 128 + t * 32) * (S::VB / 256) + y * 16);
#pragma unroll
                for (int i = 0; i < (RAW ? 2 : 4); i++)   // the four sums take turns: a product waits for the one before it in its sum
#pragma unroll
                    for (int x = 0; x < 4; x++) {
                        const int n = x >> 1, c = x & 1;
                        const unsigned w[4] = {z[n][c].x, z[n][c].y, z[n][c].z, z[n][c].w};
                        if (RAW) mma(l[n][c], qf[c * 8 + y * 2 + i], hp(lo(w[2 * i]), hi(w[2 * i])), hp(lo(w[2 * i + 1]), hi(w[2 * i + 1])));
                        else mma(l[n][c], qf[c * 8 + y * 4 + i], h_two(__byte_perm(w[i], 0u, 0x4140u)), h_two(__byte_perm(w[i], 0u, 0x4342u)));
                    }
            }
            float yA = s.xA, yB = s.xB;
#pragma unroll
            for (int n = 0; n < 2; n++)
#pragma unroll
                for (int i = 0; i < 2; i++) {
                    float f0 = 1.f, f1 = 1.f;
                    fV[0][n][i] = fV[1][n][i] = 1.f;
                    if (K4) f0 = f1 = 0x1p112f;
                    else if (!RAW) {
                        const uint2 sc = *(const uint2*)(sm + S::SC + (k & 1) * 128 + (n * 8 + 2 * t + i) * 8);
                        f0 = e8(sc.x & 255u, 8), f1 = e8(sc.y & 255u, 8), fV[0][n][i] = e8(sc.x >> 8 & 255u, 8), fV[1][n][i] = e8(sc.y >> 8 & 255u, 8);
                    }
                    const unsigned m = m0[n] >> (8 * i);
                    L[n][i] = m & 1u ? (l[n][0][i] * f0 + l[n][1][i] * f1) * 0.0625f : -1e30f, L[n][2 + i] = m & 2u ? (l[n][0][2 + i] * f0 + l[n][1][2 + i] * f1) * 0.0625f : -1e30f;
                    yA = fmaxf(yA, L[n][i]), yB = fmaxf(yB, L[n][2 + i]);
                }
#pragma unroll
            for (int d = 1; d < 4; d <<= 1) yA = fmaxf(yA, __shfl_xor_sync(0xffffffffu, yA, d)), yB = fmaxf(yB, __shfl_xor_sync(0xffffffffu, yB, d));
            if (__ballot_sync(0xffffffffu, yA != s.xA || yB != s.xB)) {   // a new maximum: the sums so far relative to it
                const float fA = expf(fmaxf(s.xA - yA, -200.f)), fB = expf(fmaxf(s.xB - yB, -200.f));
#pragma unroll
                for (int n = 0; n < 32; n++) s.o[n][0] *= fA, s.o[n][1] *= fA, s.o[n][2] *= fB, s.o[n][3] *= fB;
                s.zA *= fA, s.zB *= fB, s.xA = yA, s.xB = yB;
            }
            float eA = 0.f, eB = 0.f;
            unsigned pf[2][4];
#pragma unroll
            for (int n = 0; n < 2; n++) {
                const __half2 a = __floats2half2_rn(expf(fmaxf(L[n][0] - yA, -200.f)), expf(fmaxf(L[n][1] - yA, -200.f))), b = __floats2half2_rn(expf(fmaxf(L[n][2] - yB, -200.f)), expf(fmaxf(L[n][3] - yB, -200.f)));
                const float a0 = __half2float(a.x), a1 = __half2float(a.y), b0 = __half2float(b.x), b1 = __half2float(b.y);
                eA += a0 + a1, eB += b0 + b1;         // what the product below uses
#pragma unroll
                for (int c = 0; c < 2; c++) pf[c][2 * n] = hp(a0 * fV[c][n][0], a1 * fV[c][n][1]), pf[c][2 * n + 1] = hp(b0 * fV[c][n][0], b1 * fV[c][n][1]);
            }
#pragma unroll
            for (int d = 1; d < 4; d <<= 1) eA += __shfl_xor_sync(0xffffffffu, eA, d), eB += __shfl_xor_sync(0xffffffffu, eB, d);
            s.zA += eA, s.zB += eB;
            cp_wait_but(f + 2 < NF);                  // V of this tile; the place of its K is free
            __syncwarp();
            if (f + 3 < NF) issue(f + 3), look(k + 2);
            m0[0] = m1[0], m0[1] = m1[1], m1[0] = nm[0], m1[1] = nm[1];
            if constexpr (K4) {
                uint4 z[4];
#pragma unroll
                for (int i = 0; i < 4; i++) z[i] = *(const uint4*)(vp + ((i >> 1) * 8 + 2 * t + (i & 1)) * S::VB + g * 16);
                const unsigned w[2][2] = {{pf[0][0], pf[0][1]}, {pf[0][2], pf[0][3]}};   // (fV is 1: the weights alone)
#pragma unroll
                for (int h2 = 0; h2 < 2; h2++) k4_values(s.o + h2 * 16, z, w, s4, h2);
                continue;
            }
#pragma unroll
            for (int c = 0; c < 2; c++)
#pragma unroll
                for (int y = 0; y < S::VB / 256; y++) {   // a lane's 16 columns [half][lane g], rows 2 t, 2 t + 1, 8 + 2 t, 9 + 2 t
                    uint4 z[4];
#pragma unroll
                    for (int i = 0; i < 4; i++) z[i] = *(const uint4*)(vp + ((i >> 1) * 8 + 2 * t + (i & 1)) * S::VB + (c * 128 + g * 16) * (S::VB / 256) + y * 16);
#pragma unroll
                    for (int n = 0; n < (RAW ? 8 : 16); n++) {
                        const int w = n / (RAW ? 2 : 4), b = n % (RAW ? 2 : 4);
                        auto word = [&](const uint4& v) { return w == 0 ? v.x : w == 1 ? v.y : w == 2 ? v.z : v.w; };
                        const unsigned v0 = word(z[0]), v1 = word(z[1]), v2 = word(z[2]), v3 = word(z[3]), sel = 0x4400u + 0x1111u * b;
                        if (RAW) mma(s.o[c * 16 + y * 8 + n], pf[c], b ? hp(hi(v0), hi(v1)) : hp(lo(v0), lo(v1)), b ? hp(hi(v2), hi(v3)) : hp(lo(v2), lo(v3)));
                        else mma(s.o[c * 16 + n], pf[c], h_two(__byte_perm(v0, v1, sel) & 0x00FF00FFu), h_two(__byte_perm(v2, v3, sel) & 0x00FF00FFu));
                    }
                }
        }
        if (h >= p.nh) continue;
#pragma unroll
        for (int r = 0; r < 2; r++) {                    // the lane's 32 columns side by side [half][lane t], both tokens
            if (rA + r < 0 || rA + r >= p.T) continue;
            char* d = p.out[h] + (size_t)(rA + r) * p.os[h];
            if constexpr (K4) k4_partial(d, s.o, r, 0, t), k4_partial(d, s.o + 16, r, 1, t);
            else
#pragma unroll
            for (int c = 0; c < 2; c++) {                // in bf16 the three roundings showed in the KL behind 166K tokens
                unsigned m = 0u;
#pragma unroll
                for (int n = 0; n < 16; n++) m = max(m, lk_mag(s.o[c * 16 + n][2 * r], s.o[c * 16 + n][2 * r + 1]));
                const bf16 step = lk_step(m);
                const float is = 1.f / lo(step);
                auto i16 = [&](int n, int i) { return __float_as_uint(fmaf(s.o[c * 16 + n][2 * r + i], is, 12582912.f)); };
                ((bf16*)(d + 512))[c * 4 + t] = step;
#pragma unroll
                for (int i = 0; i < 2; i++)
#pragma unroll
                    for (int n = 0; n < 16; n += 2) *(unsigned*)(d + (c * 128 + t * 32 + i * 16 + n) * 2) = (i16(n, i) & 0xffffu) | i16(n + 1, i) << 16;
            }
            if (t == 0) *(float2*)(d + 528) = r ? make_float2(s.xB, s.zB) : make_float2(s.xA, s.zA);
        }
    }
}
// The partial sums of the turns in order, over the normaliser, rounded. Block = a token, a warp per head; in: by turn, tokens nh * PSB bytes apart; out [T][nh * 256], fragment layout
struct PfAttnS { const char* in[MAXCARDS]; int np, nh, fq; bf16* out; unsigned *bad, where; };
template <int C> __global__ void k_pf_attn_s(const __grid_constant__ PfAttnS p) {
    const int h = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const size_t at = ((size_t)blockIdx.x * p.nh + h) * PSB;
    float2 e[C];
    float y = -1e30f, z = 0.f, o[8], m = 0.f, nf = 0.f;  // nf: turns NaN if an output is not finite
#pragma unroll
    for (int i = 0; i < C; i++) if (i < p.np) e[i] = *(const float2*)(p.in[i] + at + 528), y = fmaxf(y, e[i].x);
#pragma unroll
    for (int i = 0; i < 8; i++) o[i] = 0.f;
#pragma unroll
    for (int i = 0; i < C; i++) if (i < p.np) {
        const float f = expf(fmaxf(e[i].x - y, -200.f)), step = lo(((const bf16*)(p.in[i] + at + 512))[lane >> 2]);
        const uint4 v = *(const uint4*)(p.in[i] + at + lane * 16);
        const unsigned w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int k = 0; k < 8; k++) o[k] = fmaf(lk_val(w[k >> 1] >> (16 * (k & 1)), step), f, o[k]);
        z = fmaf(e[i].y, f, z);
    }
    const float iz = 1.f / z;
#pragma unroll
    for (int k = 0; k < 8; k++) o[k] *= iz, nf = fmaf(o[k], 0.f, nf), m = fmaxf(m, fabsf(o[k]));
    const float gr = fp8_grid(wmax(m, 4));
#pragma unroll
    for (int k = 0; k < 8; k += 2)
        *(unsigned*)(p.out + (size_t)blockIdx.x * p.nh * 256 + xperm(h * 256 + lane * 8 + k)) = (unsigned)f2b(p.fq ? fpe(o[k], gr) : o[k]) | (unsigned)f2b(p.fq ? fpe(o[k + 1], gr) : o[k + 1]) << 16;
    if (nf != 0.f) mark_bad(p.bad, p.where);
}
