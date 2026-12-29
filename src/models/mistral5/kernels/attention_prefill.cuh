// Sparse MQA over a chunk as dense masked attention. Piece of kernels_base.cuh.
// The selected rows of a token are a bit mask over all cached rows (attention_select.cuh); the attention goes over every row with the mask applied
// to the logits. All 16 heads share K and V (one KV head), so a block streams them once for eight (16 tokens, head) items.
// K, V and index keys are expanded from the cache to fp16 operand layout once per layer and lane (exact for FP8 values). Tokens of long histories: attention_history.cuh.

// inputs of the MQA GEMMs from the bf16 read: block FP8 of x, and LayerNorm(x) for the index query, both in fragment layout
template <int = 0> __global__ void k_pf_mqa_in(const bf16* x, const bf16* w, const bf16* b, int fq, bf16* xq, bf16* xi) {   // 384 threads, a block per row
    __shared__ float2 q[12];
    const size_t n = blockIdx.x;
    const int t = threadIdx.x;
    float v[8], m = 0.f, a = 0.f, c = 0.f;
#pragma unroll
    for (int i = 0; i < 8; i++) v[i] = lo(x[n * H + xperm(t * 8 + i)]), m = fmaxf(m, fabsf(v[i])), a += v[i], c += v[i] * v[i];
    const float gr = fp8_grid(wmax(m, 4));
#pragma unroll
    for (int i = 0; i < 8; i++) xq[n * H + xperm(t * 8 + i)] = f2b(fq ? fpe(v[i], gr) : v[i]);
    a = wsum(a), c = wsum(c);
    if ((t & 31) == 0) q[t >> 5] = make_float2(a, c);
    __syncthreads();
    a = c = 0.f;
#pragma unroll
    for (int i = 0; i < 12; i++) a += q[i].x, c += q[i].y;
    a /= H;
    const float r = rsqrtf(c / H - a * a + 1e-6f);
    m = 0.f;
#pragma unroll
    for (int i = 0; i < 8; i++) v[i] = fmaf((v[i] - a) * r, lo(w[t * 8 + i]), lo(b[t * 8 + i])), m = fmaxf(m, fabsf(v[i]));
    const float gs = fp8_grid(wmax(m, 4));
#pragma unroll
    for (int i = 0; i < 8; i++) xi[n * H + xperm(t * 8 + i)] = f2b(fq ? fpe(v[i], gs) : v[i]);
}
// split cache: the rows of every card, by turn (kv_split.h): this card's cache, and copies of the peers' ones. A row goes to its place in both; 0: nobody here reads it
// its own cache lies in pages, the copies in one piece each. own: the turn of this card (a copied cache: 0)
// K/V in host memory: ko: this card's rows too have a copy, in one piece, for whoever reads them during the chunk, and new rows go only there; inv: the map of the layer's row cache (KvC): rows written leave it
template <int N> struct PfPiecesOf { char *kv[N], *ik[N]; Pages pg; int seq, own; char* ko = nullptr; int* inv = nullptr; };
struct PfPieces : PfPiecesOf<MAXCARDS> {
    template <int N> PfPiecesOf<N> of() const {           // for the kernels of N cards
        PfPiecesOf<N> q;
        for (int t = 0; t < N; t++) q.kv[t] = kv[t], q.ik[t] = ik[t];
        q.pg = pg, q.seq = seq, q.own = own, q.ko = ko, q.inv = inv;
        return q;
    }
};
struct PfKvP { const float *y, *db; const bf16 *iw, *ib; int nh, ldy, pos, part; };   // part: 1 index key, 2 K and V; y: rows q, k, v
template <int C, int F, int SP> __global__ void k_pf_kv(const PfKvP p, const PfPiecesOf<C> s_) {   // KvPut for a block per token, 160 threads: K halves, V halves, index key
    const int n = blockIdx.x, lane = threadIdx.x & 31, u = threadIdx.x >> 5, at = p.pos + n, pos = SP ? at_place<C, SP>(at) : at;
    const int turn = SP ? at_turn<C, SP>(at) : 0;
    constexpr bool RAW = KvF<F>::RAW, K4 = KvF<F>::K4;
    char *kv = s_.kv[turn], *ix = s_.ik[turn];
    float v[4], s;
    if (u < 4 ? !(p.part & 2) : !(p.part & 1)) return;
    if (SP && !(u < 4 ? kv : ix)) return;
    const bool mine = turn == s_.own;
    const bool out = mine && s_.ko;                      // the row goes to its copy in VRAM, a copy engine takes it to host memory (Prefill::kv_out): written from here, over a link full of exchanges, a lane took 0.7 ms
    kv = out ? s_.ko + (size_t)pos * KvF<F>::kvb : kv + (size_t)(mine ? at_row<C, SP>(s_.pg, s_.seq, pos, s_.pg.kv) : pos) * KvF<F>::kvb, ix +=(size_t)(mine ? at_row<C, SP>(s_.pg, s_.seq, pos & ~3, s_.pg.ix) : pos & ~3) * KvI::ixb;
    if (mine && s_.inv && u == 0 && lane == 0) s_.inv[at_row<C, SP>(s_.pg, s_.seq, pos, s_.pg.kv)] = -1;
    if (u < 4) {
        float m = 0.f;
#pragma unroll
        for (int i = 0; i < 4; i++) v[i] = p.y[(size_t)n * p.ldy + p.nh * 256 + u * 128 + lane * 4 + i], m = fmaxf(m, fabsf(v[i]));
        if constexpr (K4) { k4_put(v, lane, u & 1, u >> 1, kv); return; }
        if constexpr (RAW) {
            bf16* o = (bf16*)kv + u * 128 + lane * 4;
#pragma unroll
            for (int i = 0; i < 4; i++) o[i] = f2b(v[i]);
            return;
        }
        s = fp8_scale(wmax(m));
    } else s = index_key<32, 4>(p.db + (size_t)n * 132, p.iw, p.ib, lane * 4, 1, v);
    const float is = s > 0.f ? 1.f / s : 0.f;
    const unsigned w = enc8(v[0] * is) | enc8(v[1] * is) << 8 | enc8(v[2] * is) << 16 | enc8(v[3] * is) << 24;
    *(unsigned*)((u < 4 ? kv + u * 128 : ix + (pos & 3) * 128) + lane * 4) = w;
    if (lane) return;
    const unsigned char sb = (unsigned char)(__float_as_uint(s) >> 23);
    if (u == 4) { ((unsigned*)(ix + 512))[pos & 3] = sb; return; }
    ((unsigned short*)(kv + 512 + (u & 1) * 4))[1] = 0, ((unsigned char*)(kv + 512))[(u & 1) * 4 + (u >> 1)] = sb;
    if (out && u == 0) *(uint2*)(kv + 520) = make_uint2(0u, 0u);   // the end of the row, which travels too
}
// cache rows [n0, n), n0 a multiple of 32, -> fp16: K [n - n0][256] and index keys [n - n0][128] with the columns in fragment layout, V by columns:
// [n / 32][256][32] with the rows in fragment layout. The last tile is filled up with zeros: its masked rows still enter the
// products with weight 0, and 0 times a leftover infinity would be a NaN that the FP8 rounding turns into 0
// A few long-lived blocks (KVXB) instead of one per 2 rows: the launches were the bound, 8 times over the time of the bytes. A warp takes 4 rows at a time (a tile of index rows, inside one block of
// the split), then the 4 rows gridDim.x * 8 warps further on: a warp reads a K/V row or an index tile with one load per lane, 16 values each
constexpr int KVXB = 82 * 6;
DI void kvx_perm(unsigned* o, int at, const unsigned (&h)[8]) {   // 16 values from column `at` of a row, in pairs, to fragment layout (xperm)
    o += (at & ~31) / 2 + (at >> 4 & 1) * 2;
#pragma unroll
    for (int i = 0; i < 4; i++) *(uint2*)(o + i * 4) = make_uint2(h[i], h[i + 4]);
}
// step > 1 (index keys): row r of the output is row pf_nth(r, step) of the cache, a sample in runs of 16
HD constexpr int pf_nth(int r, int step) { return ((r >> 4) * step + (r >> 4) * 5 % step) * 16 + (r & 15); }
template <int C, int F, int SP> __global__ void k_pf_kvx(int n0, int n, __half* K, __half* V, __half* I, int part, const PfPiecesOf<C> s_, int step) {   // part: 1 index keys, 2 K and V; 256 threads
    constexpr bool RAW = KvF<F>::RAW, K4 = KvF<F>::K4;
    const int lane = threadIdx.x & 31, wn = gridDim.x * 8, end = part == 1 ? n : (n + 31) & ~31;
    for (int a = n0 + (blockIdx.x * 8 + (threadIdx.x >> 5)) * 4; a < end; a += wn * 4) {
        const int ps = step > 1 ? pf_nth(a, step) : a, turn = SP ? at_turn<C, SP>(ps) : 0, ra = SP ? at_place<C, SP>(ps) : ps;
        const bool mine = turn == s_.own;
        const char* base = part == 1 ? s_.ik[turn] + (size_t)(mine ? at_row<C, SP>(s_.pg, s_.seq, ra, s_.pg.ix) : ra) * KvI::ixb
                         : mine && s_.ko ? s_.ko + (size_t)ra * KvF<F>::kvb : s_.kv[turn] + (size_t)(mine ? at_row<C, SP>(s_.pg, s_.seq, ra, s_.pg.kv) : ra) * KvF<F>::kvb;
        for (int j = 0; j < (part == 1 ? 1 : 4); j++) {
            const int r = part == 1 ? a + lane / 8 : a + j, q = r - n0, at = (part == 1 ? lane % 8 : lane % 16) * 16, w = part == 1 ? 2 : lane / 16;   // w 0: K, 1: V, 2: index key
            unsigned h[8];
            if (r >= n) {
                if (part == 1) continue;
#pragma unroll
                for (int k = 0; k < 8; k++) h[k] = 0u;
            } else {
                const char* rp = base + j * KvF<F>::kvb;
                float v[16];
                if (K4 && w < 2) {                       // the 16 values lie in one group and in four neighbouring pieces
                    const int g = at >> 5, sh = (g & 1) * 8;
                    const float f = k4_value(((const unsigned*)(rp + K4_SC))[(g >> 2) * 2 + w] >> (g & 3) * 8);
#pragma unroll
                    for (int q4 = 0; q4 < 4; q4++) {
                        const unsigned c = ((const unsigned*)(rp + w * 128))[k4_word(at + q4 * 4)] >> sh;
#pragma unroll
                        for (int k = 0; k < 4; k++) v[q4 * 4 + k] = (k4_16(c, k4_bit(k)) - 23.5f) * f;
                    }
                } else if (RAW && w < 2) {
#pragma unroll
                    for (int m = 0; m < 2; m++) {
                        const uint4 z = ((const uint4*)rp)[lane * 2 + m];
                        v[m * 8] = lo(z.x), v[m * 8 + 1] = hi(z.x), v[m * 8 + 2] = lo(z.y), v[m * 8 + 3] = hi(z.y), v[m * 8 + 4] = lo(z.z), v[m * 8 + 5] = hi(z.z), v[m * 8 + 6] = lo(z.w), v[m * 8 + 7] = hi(z.w);
                    }
                } else {
                    const uint4 z = ((const uint4*)rp)[lane];
                    const unsigned sc = w < 2 ? ((const unsigned*)(rp + 512))[at >> 7] >> (8 * w) : ((const unsigned*)(rp + 512))[lane / 8];
                    const float f = e8(sc & 255u, 60) * 0x1p60f;
#pragma unroll
                    for (int k = 0; k < 4; k++) v[k] = dec8(z.x, k) * f, v[4 + k] = dec8(z.y, k) * f, v[8 + k] = dec8(z.z, k) * f, v[12 + k] = dec8(z.w, k) * f;
                }
#pragma unroll
                for (int k = 0; k < 8; k++) h[k] = hp(v[2 * k], v[2 * k + 1]);
            }
            if (w == 1) {
                unsigned short* o = (unsigned short*)V + (size_t)(q >> 5) * 8192 + xperm(r & 31) + at * 32;
#pragma unroll
                for (int k = 0; k < 8; k++) o[k * 64] = (unsigned short)h[k], o[k * 64 + 32] = (unsigned short)(h[k] >> 16);
            } else kvx_perm((unsigned*)(w ? I + (size_t)q * 128 : K + (size_t)q * 256), at, h);
        }
    }
}
// softmax(q . k / 16) over the rows of the mask. Block = 8 items of (16 tokens, head), last tokens first; 32 rows per tile.
// Logits leave the MMA in the layout of the next one's operand, so P needs no shared memory
struct PfAttnP { const float* q; int ldq, nh, T, pos, words, fq; const unsigned* mask; const __half *K, *V; bf16* out; unsigned *bad, where; };   // out [T][nh * 256], fragment layout
// end of an item: o over its normaliser, rounded, into the rows rA, rB of the token tile (lane group g: rows g and g + 8)
DI void attn_out(const PfAttnP& p, float (&o)[32][4], float zA, float zB, int rA, int rB, int h, int lane) {
    const int t = lane & 3;
    const float iA = 1.f / zA, iB = 1.f / zB;
    float nf = 0.f;                                      // turns NaN if an output is not finite
#pragma unroll
    for (int b = 0; b < 8; b++) {                        // blocks of 32 values: 4 column tiles x the 4 lanes of a row
        float m[2] = {0.f, 0.f};
#pragma unroll
        for (int n = 4 * b; n < 4 * b + 4; n++) {
            o[n][0] *= iA, o[n][1] *= iA, o[n][2] *= iB, o[n][3] *= iB;
            nf = fmaf(o[n][0], 0.f, nf), nf = fmaf(o[n][1], 0.f, nf);
            if (rB < p.T) nf = fmaf(o[n][2], 0.f, nf), nf = fmaf(o[n][3], 0.f, nf);
            m[0] = fmaxf(m[0], fmaxf(fabsf(o[n][0]), fabsf(o[n][1]))), m[1] = fmaxf(m[1], fmaxf(fabsf(o[n][2]), fabsf(o[n][3])));
        }
#pragma unroll
        for (int r = 0; r < 2; r++) {
            m[r] = fmaxf(m[r], __shfl_xor_sync(0xffffffffu, m[r], 1)), m[r] = fmaxf(m[r], __shfl_xor_sync(0xffffffffu, m[r], 2));
            const float gr = fp8_grid(m[r]);
            const int row = r ? rB : rA;
            if (row >= p.T) continue;
#pragma unroll
            for (int n = 4 * b; n < 4 * b + 4; n++) {
                const float v0 = o[n][2 * r], v1 = o[n][2 * r + 1];
                *(unsigned*)(p.out + (size_t)row * p.nh * 256 + xperm(h * 256 + n * 8 + 2 * t)) = (unsigned)f2b(p.fq ? fpe(v0, gr) : v0) | (unsigned)f2b(p.fq ? fpe(v1, gr) : v1) << 16;
            }
        }
    }
    if (nf != 0.f && rA < p.T) mark_bad(p.bad, p.where);
}
template <int = 0> __global__ void __launch_bounds__(256) k_pf_attn(const __grid_constant__ PfAttnP p) {
    extern __shared__ __align__(16) char sm[];           // 64 KB: two stages of K [32][256] and V [256][32]
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
    const int ng = (p.T + 15) / 16, item = blockIdx.x * 8 + warp, grp = ng - 1 - item / p.nh, h = item % p.nh, top = ng - 1 - (int)(blockIdx.x * 8) / p.nh;
    const bool live = grp >= 0;
    const int rA = max(grp, 0) * 16 + g, rB = rA + 8, NT = (p.pos + min(p.T, top * 16 + 16) + 31) / 32;
    unsigned qf[16][4];
#pragma unroll
    for (int k = 0; k < 16; k++)
#pragma unroll
        for (int r = 0; r < 4; r++) {
            const int row = (r & 1) ? rB : rA;
            const float2 z = row < p.T && live ? *(const float2*)(p.q + (size_t)row * p.ldq + h * 256 + k * 16 + 8 * (r >> 1) + 2 * t) : make_float2(0.f, 0.f);
            qf[k][r] = hp(z.x, z.y);
        }
    const unsigned *mA = p.mask + (size_t)min(rA, p.T - 1) * p.words, *mB = p.mask + (size_t)min(rB, p.T - 1) * p.words;
    float o[32][4];
#pragma unroll
    for (int n = 0; n < 32; n++)
#pragma unroll
        for (int j = 0; j < 4; j++) o[n][j] = 0.f;
    float xA = -1e30f, xB = -1e30f, zA = 0.f, zB = 0.f;
    auto issue = [&](int k) {
        char* d = sm + (k & 1) * 32768;
        for (int i = threadIdx.x; i < 1024; i += 256) cp16(d + (i ^ (((i >> 5) & 1) << 2)) * 16, p.K + (size_t)k * 8192 + i * 8), cp16(d + 16384 + i * 16, p.V + (size_t)k * 8192 + i * 8);
        cp_commit();
    };
    issue(0);
    unsigned na = mA[0], nb = mB[0];
    for (int k = 0; k < NT; k++) {
        const unsigned ma = rA < p.T ? na : 0u, mb = rB < p.T ? nb : 0u;
        if (k + 1 < NT) na = mA[k + 1], nb = mB[k + 1];
        cp_wait();
        __syncthreads();
        if (k + 1 < NT) issue(k + 1);
        if (!live || !__ballot_sync(0xffffffffu, (ma | mb) != 0u)) continue;
        const uint4 *ks = (const uint4*)(sm + (k & 1) * 32768), *vs = ks + 1024;
        float s[4][4], yA = -1e30f, yB = -1e30f;
#pragma unroll
        for (int n = 0; n < 4; n++) {
#pragma unroll
            for (int j = 0; j < 4; j++) s[n][j] = 0.f;
#pragma unroll
            for (int b = 0; b < 8; b++) {
                const uint4 x = ks[(n * 8 + g) * 32 + ((b * 4 + t) ^ ((g & 1) << 2))];
                mma(s[n], qf[2 * b], x.x, x.y), mma(s[n], qf[2 * b + 1], x.z, x.w);
            }
#pragma unroll
            for (int j = 0; j < 2; j++) {
                const int c = n * 8 + 2 * t + j;
                s[n][j] = (ma >> c) & 1u ? s[n][j] * 0.0625f : -1e30f, s[n][2 + j] = (mb >> c) & 1u ? s[n][2 + j] * 0.0625f : -1e30f;
                yA = fmaxf(yA, s[n][j]), yB = fmaxf(yB, s[n][2 + j]);
            }
        }
#pragma unroll
        for (int d = 1; d < 4; d <<= 1) yA = fmaxf(yA, __shfl_xor_sync(0xffffffffu, yA, d)), yB = fmaxf(yB, __shfl_xor_sync(0xffffffffu, yB, d));
        yA = fmaxf(yA, xA), yB = fmaxf(yB, xB);
        const float fA = expf(fmaxf(xA - yA, -200.f)), fB = expf(fmaxf(xB - yB, -200.f));   // the sums so far, relative to the new maximum
        xA = yA, xB = yB;
        float eA = 0.f, eB = 0.f;
        unsigned pf[4][2];
#pragma unroll
        for (int n = 0; n < 4; n++) {
            const __half2 a = __floats2half2_rn(expf(fmaxf(s[n][0] - xA, -200.f)), expf(fmaxf(s[n][1] - xA, -200.f))), b = __floats2half2_rn(expf(fmaxf(s[n][2] - xB, -200.f)), expf(fmaxf(s[n][3] - xB, -200.f)));
            eA += __half2float(a.x) + __half2float(a.y), eB += __half2float(b.x) + __half2float(b.y);   // what the product below uses
            pf[n][0] = *(const unsigned*)&a, pf[n][1] = *(const unsigned*)&b;
        }
#pragma unroll
        for (int d = 1; d < 4; d <<= 1) eA += __shfl_xor_sync(0xffffffffu, eA, d), eB += __shfl_xor_sync(0xffffffffu, eB, d);
        zA = zA * fA + eA, zB = zB * fB + eB;
        const unsigned a0[4] = {pf[0][0], pf[0][1], pf[1][0], pf[1][1]}, a1[4] = {pf[2][0], pf[2][1], pf[3][0], pf[3][1]};
#pragma unroll
        for (int n = 0; n < 32; n++) {
            o[n][0] *= fA, o[n][1] *= fA, o[n][2] *= fB, o[n][3] *= fB;
            const uint4 x = vs[(n * 8 + g) * 4 + t];
            mma(o[n], a0, x.x, x.y), mma(o[n], a1, x.z, x.w);
        }
    }
    if (live) attn_out(p, o, zA, zB, rA, rB, h, lane);
}
