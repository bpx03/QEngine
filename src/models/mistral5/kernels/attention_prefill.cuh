// Sparse MQA over a chunk as dense masked attention. Piece of kernels.cuh.
// The selected rows of a token are a bit mask over all cached rows: indexer scores on tensor cores, the exact top rows per
// token (the decode step's keys and tie rule, attention_indexer.cuh), then attention over every row with the mask applied
// to the logits. All 16 heads share K and V (one KV head), so a block streams them once for eight (16 tokens, head) items.
// K, V and index keys are expanded from the cache to fp16 operand layout once per layer and lane (exact for FP8 values).

// inputs of the MQA GEMMs from the bf16 read: block FP8 of x, and LayerNorm(x) for the index query, both in fragment layout
__global__ void k_pf_mqa_in(const bf16* x, const bf16* w, const bf16* b, int fq, bf16* xq, bf16* xi) {   // 384 threads, a block per row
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
struct PfPieces { char *kv[NG], *ik[NG]; Pages pg; int seq, own; int* inv = nullptr; };   // inv: K/V in host memory, the map of the layer's row cache (KvC): rows written leave it
struct PfKvP { const float *y, *db; const bf16 *iw, *ib; int nh, ldy, pos, part; };   // part: 1 index key, 2 K and V; y: rows q, k, v
template <bool RAW, int SP = 0> __global__ void k_pf_kv(const PfKvP p, const PfPieces s_) {   // KvPut for a block per token, 160 threads: K halves, V halves, index key
    const int n = blockIdx.x, lane = threadIdx.x & 31, u = threadIdx.x >> 5, at = p.pos + n, pos = SP ? at_place<SP>(at) : at;
    const int turn = SP ? at_turn<SP>(at) : 0;
    char *kv = s_.kv[turn], *ix = s_.ik[turn];
    float v[4], s;
    if (u < 4 ? !(p.part & 2) : !(p.part & 1)) return;
    if (SP && !(u < 4 ? kv : ix)) return;
    const bool mine = turn == s_.own;
    kv += (size_t)(mine ? at_row<SP>(s_.pg, s_.seq, pos, s_.pg.kv) : pos) * KvF<RAW>::kvb, ix += (size_t)(mine ? at_row<SP>(s_.pg, s_.seq, pos & ~3, s_.pg.ix) : pos & ~3) * KvF<RAW>::ixb;
    if (mine && s_.inv && u == 0 && lane == 0) s_.inv[at_row<SP>(s_.pg, s_.seq, pos, s_.pg.kv)] = -1;
    if (u < 4) {
        float m = 0.f;
#pragma unroll
        for (int i = 0; i < 4; i++) v[i] = p.y[(size_t)n * p.ldy + p.nh * 256 + u * 128 + lane * 4 + i], m = fmaxf(m, fabsf(v[i]));
        s = RAW ? 1.f : fp8_scale(wmax(m));
    } else s = index_key<32, 4>(p.db + (size_t)n * 132, p.iw, p.ib, lane * 4, !RAW, v);
    if (RAW) {
        bf16* o = (u < 4 ? (bf16*)kv + u * 128 : (bf16*)ix + (pos & 3) * 128) + lane * 4;
#pragma unroll
        for (int i = 0; i < 4; i++) o[i] = f2b(v[i]);
        return;
    }
    const float is = s > 0.f ? 1.f / s : 0.f;
    *(unsigned*)((u < 4 ? kv + u * 128 : ix + (pos & 3) * 128) + lane * 4) = enc8(v[0] * is) | enc8(v[1] * is) << 8 | enc8(v[2] * is) << 16 | enc8(v[3] * is) << 24;
    if (lane) return;
    const unsigned char sb = (unsigned char)(__float_as_uint(s) >> 23);
    if (u == 4) ((unsigned*)(ix + 512))[pos & 3] = sb;
    else ((unsigned short*)(kv + 512 + (u & 1) * 4))[1] = 0, ((unsigned char*)(kv + 512))[(u & 1) * 4 + (u >> 1)] = sb;
}
// cache rows [n0, n), n0 a multiple of 32, -> fp16: K [n - n0][256] and index keys [n][128] with the columns in fragment layout, V by columns:
// [n / 32][256][32] with the rows in fragment layout; R (if not 0): V by rows [n - n0][256], for the gathered form; V 0: only R. The last tile is filled up with zeros: its masked rows still enter the
// products with weight 0, and 0 times a leftover infinity would be a NaN that the FP8 rounding turns into 0
template <bool RAW, int SP = 0> __global__ void k_pf_kvx(int n0, int n, __half* K, __half* V, __half* I, __half* R, int part, const PfPieces s_) {   // part as in k_pf_kv: 32 or 128 threads per row
    const int cw = part == 1 ? 32 : 128, q = (int)(((u64)blockIdx.x * blockDim.x + threadIdx.x) / cw), r = n0 + q, c = (int)(((u64)blockIdx.x * blockDim.x + threadIdx.x) % cw) + (part == 1 ? 128 : 0);   // 4 values each
    if (r >= ((n + 31) & ~31)) return;
    if (r >= n) {
        if (c < 64) ((uint2*)(K + (size_t)q * 256))[c] = make_uint2(0u, 0u);
        else if (c < 128 && V)
#pragma unroll
            for (int k = 0; k < 4; k++) V[(size_t)(q >> 5) * 8192 + ((c - 64) * 4 + k) * 32 + xperm(r & 31)] = __float2half_rn(0.f);
        return;
    }
    const int turn = SP ? at_turn<SP>(r) : 0, rq = SP ? at_place<SP>(r) : r;
    const bool mine = turn == s_.own;
    const char *rp = s_.kv[turn] + (size_t)(mine ? at_row<SP>(s_.pg, s_.seq, rq, s_.pg.kv) : rq) * KvF<RAW>::kvb, *ix = s_.ik[turn] + (size_t)(mine ? at_row<SP>(s_.pg, s_.seq, rq & ~3, s_.pg.ix) : rq & ~3) * KvF<RAW>::ixb;
    const int at = (c % 64) * 4, w = c / 64;             // 0: K, 1: V, 2: index key
    const char* s = w < 2 ? rp + w * (RAW ? 512 : 256) : ix + (r & 3) * (RAW ? 256 : 128);
    float v[4];
    if (RAW) { const uint2 z = ((const uint2*)s)[at >> 2]; v[0] = lo(z.x), v[1] = hi(z.x), v[2] = lo(z.y), v[3] = hi(z.y); }
    else {
        const unsigned z = ((const unsigned*)s)[at >> 2], sc = w < 2 ? ((const unsigned*)(rp + 512))[at >> 7] >> (8 * w) : ((const unsigned*)(ix + 512))[r & 3];
        const float f = e8(sc & 255u, 60) * 0x1p60f;
#pragma unroll
        for (int k = 0; k < 4; k++) v[k] = dec8(z, k) * f;
    }
    if (w == 1) {
        __half* o = V + (size_t)(q >> 5) * 8192 + xperm(r & 31);
#pragma unroll
        for (int k = 0; k < 4 && V; k++) o[(at + k) * 32] = __float2half_rn(v[k]);
        if (R) *(uint2*)(R + (size_t)q * 256 + at) = make_uint2(hp(v[0], v[1]), hp(v[2], v[3]));
        return;
    }
    unsigned* o = (unsigned*)(w ? I + (size_t)r * 128 : K + (size_t)q * 256);
    o[xperm(at) >> 1] = hp(v[0], v[1]), o[xperm(at + 2) >> 1] = hp(v[2], v[3]);
}
// indexer scores of tokens [t0, t0 + T) for the rows they see. Block = 64 tokens (a warp has 16) x 1,024 rows
struct PfScoreP { const float *y, *db; const __half* I; float* sc; int T, pos, fq, cap; };   // y [T][512], db [T][132]: rows of the first token; pos: its position
__global__ void __launch_bounds__(128) k_pf_score(const __grid_constant__ PfScoreP p) {
    __shared__ __align__(16) char sm[2 * 64 * 256];      // 64 keys per stage
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
    const int q0 = blockIdx.x * 64 + warp * 16, kb = blockIdx.y * 1024, last = p.pos + min(p.T, (int)blockIdx.x * 64 + 64);   // rows below `last`
    if (kb >= last) return;
    unsigned qa[4][8][4];
    float hw[2][4];
#pragma unroll
    for (int h = 0; h < 4; h++) {
        float v[2][16], m[2] = {0.f, 0.f};
#pragma unroll
        for (int r = 0; r < 2; r++) {
            const int q = q0 + g + 8 * r;
#pragma unroll
            for (int k = 0; k < 16; k++)
#pragma unroll
                for (int j = 0; j < 2; j++) {
                    const float z = q < p.T ? p.y[(size_t)q * 512 + h * 128 + k * 8 + 2 * t + j] : 0.f;
                    m[r] = fmaxf(m[r], fabsf(z));
                    if (j == 0) v[r][k] = z; else qa[h][k >> 1][r + 2 * (k & 1)] = __float_as_uint(z);
                }
            m[r] = fmaxf(m[r], __shfl_xor_sync(0xffffffffu, m[r], 1)), m[r] = fmaxf(m[r], __shfl_xor_sync(0xffffffffu, m[r], 2));
            const float gr = fp8_grid(m[r]);
#pragma unroll
            for (int k = 0; k < 16; k++) {
                unsigned& a = qa[h][k >> 1][r + 2 * (k & 1)];
                const float z0 = v[r][k], z1 = __uint_as_float(a);
                a = p.fq ? hp(fpe(z0, gr), fpe(z1, gr)) : hp(z0, z1);
            }
            hw[r][h] = q < p.T ? p.db[(size_t)q * 132 + 128 + h] * 0.04419417382415922f : 0.f;
        }
    }
    const int nt = min(16, (last - kb + 63) / 64);
    auto issue = [&](int k) {
        for (int i = threadIdx.x; i < 64 * 16; i += 128) {
            const int r = kb + k * 64 + (i >> 4), j = i & 15;
            if (r < last) cp16(sm + (k & 1) * 16384 + ((i & ~15) + (j ^ (((i >> 4) & 1) << 2))) * 16, p.I + (size_t)r * 128 + j * 8);
        }
        cp_commit();
    };
    issue(0);
    for (int k = 0; k < nt; k++) {
        cp_wait();
        __syncthreads();
        if (k + 1 < nt) issue(k + 1);
        const uint4* xs = (const uint4*)(sm + (k & 1) * 16384);
        float s[8][4];
#pragma unroll
        for (int n = 0; n < 8; n++)
#pragma unroll
            for (int j = 0; j < 4; j++) s[n][j] = 0.f;
#pragma unroll
        for (int h = 0; h < 4; h++)
#pragma unroll
            for (int n = 0; n < 8; n++) {
                float c[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
                for (int b = 0; b < 4; b++) {
                    const uint4 x = xs[(n * 8 + g) * 16 + ((b * 4 + t) ^ ((g & 1) << 2))];
                    mma(c, qa[h][2 * b], x.x, x.y), mma(c, qa[h][2 * b + 1], x.z, x.w);
                }
#pragma unroll
                for (int j = 0; j < 4; j++) s[n][j] += hw[j >> 1][h] * fmaxf(0.f, c[j]);
            }
#pragma unroll
        for (int n = 0; n < 8; n++)
#pragma unroll
            for (int r = 0; r < 2; r++) {
                const int q = q0 + g + 8 * r, y = kb + k * 64 + n * 8 + 2 * t;
                if (q < p.T && y < p.cap) *(float2*)(p.sc + (size_t)q * p.cap + y) = make_float2(s[n][2 * r], s[n][2 * r + 1]);
            }
    }
}
// rows a token attends to as bits: all it sees, or the top `topk` of their scores. A block per token. The keys are computed
// again from the scores in every pass (nothing grows with the context in shared memory): range, three rounds of 256 bins,
// bits. Split by position, the cards would add up the range, the bins and the count of equal keys between the passes
struct PfSelP { const float* sc; unsigned* mask; int pos, cap, topk, words; };   // sc [T][cap]; mask [T][words]
__global__ void __launch_bounds__(256) k_pf_select(const PfSelP p) {
    constexpr int U = 4;                                 // words (32 rows) a warp has in flight
    __shared__ unsigned hist[256];
    __shared__ float mx[8], mn[8];
    __shared__ int found[2];
    const int q = blockIdx.x, t = threadIdx.x, lane = t & 31, warp = t >> 5, n = p.pos + q + 1;
    unsigned* mask = p.mask + (size_t)q * p.words;
    if (n <= p.topk) {
        for (int i = t; i < p.words; i += 256) mask[i] = n >= (i + 1) * 32 ? ~0u : n > i * 32 ? (1u << (n - i * 32)) - 1u : 0u;
        return;
    }
    const float* s = p.sc + (size_t)q * p.cap;
    const int c0 = warp * U * 32 + lane;                 // rows of a round: c0 + 32 u
    auto load = [&](float (&v)[U], int i0) {
#pragma unroll
        for (int u = 0; u < U; u++) v[u] = i0 + u * 32 < n ? s[i0 + u * 32] : 0.f;
    };
    float a = -1e30f, b = 1e30f, v[U];
    for (int i = c0; i < n; i += U * 256) {
        load(v, i);
#pragma unroll
        for (int u = 0; u < U; u++) if (i + u * 32 < n) a = fmaxf(a, v[u]), b = fminf(b, v[u]);
    }
    a = wmax(a), b = -wmax(-b);
    if (lane == 0) mx[warp] = a, mn[warp] = b;
    __syncthreads();
#pragma unroll
    for (int k = 0; k < 8; k++) a = fmaxf(a, mx[k]), b = fminf(b, mn[k]);
    const float f = a > b ? 16777215.f / (a - b) : 0.f;
    auto key = [&](float x) { return min((unsigned)((x - b) * f), 0xffffffu); };
    unsigned pre = 0;
    int need = p.topk;
    for (int sh = 16; sh >= 0; sh -= 8) {
        hist[t] = 0;
        __syncthreads();
        for (int i = c0; i < n; i += U * 256) {
            load(v, i);
#pragma unroll
            for (int u = 0; u < U; u++) { const unsigned k = key(v[u]); if (i + u * 32 < n && k >> (sh + 8) == pre) atomicAdd(&hist[(k >> sh) & 255u], 1u); }
        }
        __syncthreads();
        if (warp == 0) {                                 // from the top bin down, as Select
            int h[8], c = 0;
#pragma unroll
            for (int k = 0; k < 8; k++) h[k] = (int)hist[255 - 8 * lane - k], c += h[k];
            int ex = c;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) { const int z = __shfl_up_sync(0xffffffffu, ex, o); if (lane >= o) ex += z; }
            ex -= c;
#pragma unroll
            for (int k = 0; k < 8; k++) { if (ex < need && ex + h[k] >= need) found[0] = 255 - 8 * lane - k, found[1] = need - ex; ex += h[k]; }
        }
        __syncthreads();
        pre = pre << 8 | (unsigned)found[0], need = found[1];
        __syncthreads();
    }
    // keys above `pre` are taken, equal ones in order of position until `need` are: count the equal ones per word first
    unsigned* eq = hist;
    const int W = (n + 31) >> 5;
    int seen = 0;
    load(v, c0);
    for (int w0 = warp * U; w0 - warp * U < p.words; w0 += U * 8) {
        unsigned hiw[U], eqw[U];
        const int i0 = w0 * 32 + lane;
#pragma unroll
        for (int u = 0; u < U; u++) {
            const bool in = i0 + u * 32 < n;
            const unsigned k = key(v[u]);
            hiw[u] = __ballot_sync(0xffffffffu, in && k > pre), eqw[u] = __ballot_sync(0xffffffffu, in && k == pre);
            if (lane == 0) eq[warp * U + u] = eqw[u];
        }
        load(v, i0 + U * 256);                           // of the next round, on its way during the barriers
        __syncthreads();                                 // the words of this round, then each word's share of `need`
        int c = seen, all = 0;                           // equal keys before this warp's words
#pragma unroll
        for (int k = 0; k < 8 * U; k++) { const int z = __popc(eq[k]); if (k < warp * U) c += z; all += z; }
        seen += all;
#pragma unroll
        for (int u = 0; u < U; u++) {
            const int room = need - c;
            unsigned e = eqw[u];
            c += __popc(e);
            if (__popc(e) > max(room, 0)) { unsigned o = 0; for (int k = 0; k < room; k++) { o |= e & -e; e &= e - 1u; } e = o; }
            if (lane == 0 && w0 + u < p.words) mask[w0 + u] = w0 + u < W ? hiw[u] | e : 0u;
        }
        __syncthreads();
    }
}
// The cards share the selection by tokens. A selection travels as its mask, or, where that is longer, as the low 16 bits of the rows in ascending
// order behind the number of rows in every 65,536
constexpr int SPN = 32, SPK = (KSEL + SPN) * 2;          // counts; bytes of a row
__global__ void __launch_bounds__(256) k_pf_selpack(const unsigned* mask, int words, char* out) {   // a block per token
    __shared__ int ws[8], cnt[SPN];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const unsigned* m = mask + (size_t)blockIdx.x * words;
    unsigned short* y = (unsigned short*)(out + (size_t)blockIdx.x * SPK);
    if (t < SPN) cnt[t] = 0;
    __syncthreads();
    int at = 0;
    for (int w0 = 0; w0 < words; w0 += 256) {
        unsigned u = w0 + t < words ? m[w0 + t] : 0u;
        const int c = __popc(u);
        int s = c;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) { const int z = __shfl_up_sync(0xffffffffu, s, o); if (lane >= o) s += z; }
        if (lane == 31) ws[warp] = s;
        if (c) atomicAdd(&cnt[(w0 + t) >> 11], c);
        __syncthreads();
        int k = at + s - c, all = 0;
#pragma unroll
        for (int i = 0; i < 8; i++) { if (i < warp) k += ws[i]; all += ws[i]; }
        for (; u; u &= u - 1u, k++) y[SPN + k] = (unsigned short)((w0 + t) * 32 + __ffs(u) - 1);
        at += all;
        __syncthreads();
    }
    if (t < SPN) y[t] = (unsigned short)cnt[t];
}
__global__ void __launch_bounds__(256) k_pf_selunpack(const char* in, int r0, int words, unsigned* mask) {   // the bits of rows [r0, r0 + 32 words)
    __shared__ int end[SPN];
    const int t = threadIdx.x;
    unsigned* m = mask + (size_t)blockIdx.x * words;
    const unsigned short* y = (const unsigned short*)(in + (size_t)blockIdx.x * SPK);
    for (int i = t; i < words; i += 256) m[i] = 0u;
    if (t == 0) for (int i = 0, s = 0; i < SPN; i++) end[i] = s += y[i];
    __syncthreads();
    const int b0 = r0 >> 16, b1 = min((r0 + words * 32 - 1) >> 16, SPN - 1);
    for (int i = (b0 ? end[b0 - 1] : 0) + t, b = b0; i < end[b1]; i += 256) {
        while (i >= end[b]) b++;
        const unsigned r = ((unsigned)b << 16 | y[SPN + i]) - (unsigned)r0;
        if (r < (unsigned)words * 32u) atomicOr(m + (r >> 5), 1u << (r & 31));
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
__global__ void __launch_bounds__(256) k_pf_attn(const __grid_constant__ PfAttnP p) {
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
// The same for long contexts, over the rows that at least one of 16 neighbouring tokens selected. Lists per group of 16 tokens: rows in ascending order and, per
// row, a bit for every token that selected it; filled up to whole tiles of 32 with a row nobody selected. A block per group
constexpr int PG = 16;
struct PfListP { const unsigned* mask; int* idx; unsigned short* tm; int* nt; int T, words, cap; };   // idx, tm [group][cap]; nt: tiles
__global__ void __launch_bounds__(256) k_pf_lists(const PfListP p) {
    __shared__ int ws[8];
    const int q = blockIdx.x, t = threadIdx.x, lane = t & 31, warp = t >> 5;
    int* idx = p.idx + (size_t)q * p.cap;
    unsigned short* tm = p.tm + (size_t)q * p.cap;
    int at = 0;
    for (int w0 = 0; w0 < p.words; w0 += 256) {
        unsigned m[PG], u = 0u;
#pragma unroll
        for (int i = 0; i < PG; i++) { m[i] = w0 + t < p.words && q * PG + i < p.T ? p.mask[(size_t)(q * PG + i) * p.words + w0 + t] : 0u; u |= m[i]; }
        const int c = __popc(u);
        int s = c;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) { const int z = __shfl_up_sync(0xffffffffu, s, o); if (lane >= o) s += z; }
        if (lane == 31) ws[warp] = s;
        __syncthreads();
        int k = at + s - c, all = 0;
#pragma unroll
        for (int i = 0; i < 8; i++) { if (i < warp) k += ws[i]; all += ws[i]; }
        for (; u; u &= u - 1u, k++) {
            const int b = __ffs(u) - 1;
            unsigned v = 0u;
#pragma unroll
            for (int i = 0; i < PG; i++) v |= ((m[i] >> b) & 1u) << i;
            idx[k] = (w0 + t) * 32 + b, tm[k] = (unsigned short)v;
        }
        at += all;
        __syncthreads();
    }
    if (t < 32 && at + t < ((at + 31) & ~31)) idx[at + t] = 0, tm[at + t] = 0;
    if (t == 0) p.nt[q] = (at + 31) >> 5;
}
struct PfAttnG { PfAttnP a; const __half* V; const int* idx; const unsigned short* tm; const int* nt; int cap; float* st; bool first, last; };   // a.T, a.q, a.out: from the first token of the groups on; V by rows
// CARRY: a context in several windows, a launch each: the sums so far wait in st [group][thread][132] for the next window
template <bool CARRY> __global__ void __launch_bounds__(256) k_pf_attn_g(const __grid_constant__ PfAttnG s_) {   // a block per group, a warp per head
    extern __shared__ __align__(16) char sm[];           // 64 KB: two stages of K [32][256] and V [32][256]
    const PfAttnP& p = s_.a;
    const int lane = threadIdx.x & 31, h = threadIdx.x >> 5, g = lane >> 2, t = lane & 3, T = blockDim.x;
    const int rA = blockIdx.x * PG + g, rB = rA + 8, NT = s_.nt[blockIdx.x];
    const int* idx = s_.idx + (size_t)blockIdx.x * s_.cap;
    const unsigned short* tm = s_.tm + (size_t)blockIdx.x * s_.cap;
    unsigned qf[16][4];
#pragma unroll
    for (int k = 0; k < 16; k++)
#pragma unroll
        for (int r = 0; r < 4; r++) {
            const int row = (r & 1) ? rB : rA;
            const float2 z = row < p.T ? *(const float2*)(p.q + (size_t)row * p.ldq + h * 256 + k * 16 + 8 * (r >> 1) + 2 * t) : make_float2(0.f, 0.f);
            qf[k][r] = hp(z.x, z.y);
        }
    float o[32][4];
#pragma unroll
    for (int n = 0; n < 32; n++)
#pragma unroll
        for (int j = 0; j < 4; j++) o[n][j] = 0.f;
    float xA = -1e30f, xB = -1e30f, zA = 0.f, zB = 0.f;
    float* st = CARRY ? s_.st + ((size_t)blockIdx.x * T + threadIdx.x) * 132 : nullptr;
    if (CARRY && !s_.first) {
#pragma unroll
        for (int n = 0; n < 32; n++) { const float4 z = ((const float4*)st)[n]; o[n][0] = z.x, o[n][1] = z.y, o[n][2] = z.z, o[n][3] = z.w; }
        xA = st[128], xB = st[129], zA = st[130], zB = st[131];
    }
    unsigned nm[4], cm[4];                               // token bits of two neighbouring rows each
    auto issue = [&](int k) {
        char* d = sm + (k & 1) * 32768;
        for (int i = threadIdx.x; i < 1024; i += T) {
            const int r = i >> 5, c = i & 31, row = idx[k * 32 + r];
            cp16(d + (r * 32 + (c ^ ((r & 1) << 2))) * 16, p.K + (size_t)row * 256 + c * 8);
            cp16(d + 16384 + (r * 32 + (c ^ (r & 7))) * 16, s_.V + (size_t)row * 256 + c * 8);
        }
        cp_commit();
#pragma unroll
        for (int n = 0; n < 4; n++) nm[n] = *(const unsigned*)(tm + k * 32 + n * 8 + 2 * t);
    };
    if (NT) issue(0);
    for (int k = 0; k < NT; k++) {
        cp_wait();
        __syncthreads();
#pragma unroll
        for (int n = 0; n < 4; n++) cm[n] = nm[n];
        if (k + 1 < NT) issue(k + 1);
        const uint4* ks = (const uint4*)(sm + (k & 1) * 32768);
        const __half* vs = (const __half*)(ks + 1024);
        float s[4][4], yA = xA, yB = xB;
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
                const unsigned m = cm[n] >> (16 * j + g);
                s[n][j] = m & 1u ? s[n][j] * 0.0625f : -1e30f, s[n][2 + j] = (m >> 8) & 1u ? s[n][2 + j] * 0.0625f : -1e30f;
                yA = fmaxf(yA, s[n][j]), yB = fmaxf(yB, s[n][2 + j]);
            }
        }
#pragma unroll
        for (int d = 1; d < 4; d <<= 1) yA = fmaxf(yA, __shfl_xor_sync(0xffffffffu, yA, d)), yB = fmaxf(yB, __shfl_xor_sync(0xffffffffu, yB, d));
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
        for (int n = 0; n < 32; n += 2) {
            unsigned x[4], y[4];
            fr_bt<256>(x, vs, n * 8, 0, lane), fr_bt<256>(y, vs, n * 8, 16, lane);
#pragma unroll
            for (int i = 0; i < 2; i++) {
                o[n + i][0] *= fA, o[n + i][1] *= fA, o[n + i][2] *= fB, o[n + i][3] *= fB;
                mma(o[n + i], a0, x[2 * i], x[2 * i + 1]), mma(o[n + i], a1, y[2 * i], y[2 * i + 1]);
            }
        }
    }
    if (CARRY && !s_.last) {
#pragma unroll
        for (int n = 0; n < 32; n++) ((float4*)st)[n] = make_float4(o[n][0], o[n][1], o[n][2], o[n][3]);
        st[128] = xA, st[129] = xB, st[130] = zA, st[131] = zB;
        return;
    }
    attn_out(p, o, zA, zB, rA, rB, h, lane);
}
