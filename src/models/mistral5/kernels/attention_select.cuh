// Scores and selection of a prefill chunk: which rows every token attends to. Piece of kernels_base.cuh. The scores are products on tensor cores, the exact top rows have the decode step's keys and tie
// rule (attention_indexer.cuh). Two ways, the same rows:
// - Masks, for the first positions: k_pf_score<0> writes all scores, k_pf_select a bit mask per token.
// - Lists, for a long history, where a score matrix was most of the time and of the scratch memory:
//     k_pf_kvx      a sample of the index rows, runs of 16, to fp16 (attention_prefill.cuh)
//     k_pf_score<1> its scores in bf16
//     k_pf_cut      per token a cutoff with about SF_AIM rows above it, fewer by an eighth of the lane's rows that it sees: the sample is from before the lane, and a quarter to a half of the own rows are
//                   above the cutoff, too. Without that 0.2 to 2 % of the tokens had longer lists than SF_CAP, nearly all late in a lane of 4,096 [m5-pf-aim]
//     k_pf_score<2> over all rows, a window of index rows after the other: rows above the cutoff go to the token's list, the smallest score to a counter
//     k_pf_pick     the top rows out of the list, packed
//     k_pf_rest     the tokens whose list did not hold them for sure, out of all their scores
//   Exact: the keys need the largest score (it is in the list), the smallest one, and every row with a key above the cutoff's; where fewer than `topk` rows are above it, or a list is too
//   short, k_pf_rest does it
constexpr int SPN = 32, SPK = (KSEL + SPN) * 2;          // a packed selection: rows in every 65,536 as counts, then the rows' low 16 bits in ascending order; bytes of it
constexpr int SF_CAP = 6016, SF_AIM = 3400, SF_EQ = 256, SF_RUNS = 512, SF_RUNMAX = 1504;   // rows of a list; rows from the cutoff on; equal keys at the edge; runs of the sample, up to and from 200K rows on: a 25th of the rows, at most RUNMAX
constexpr int SF_IW = 1 << 17;                           // index rows that are in fp16 at once
struct PfCand { float* cut; int* cnt; unsigned* mn; float2* c; int *fl, *nf; };   // per token: cutoff, length of its list, smallest score (sf_ord), list [SF_CAP] of {score, row as bits}; tokens for k_pf_rest, their number
DI unsigned sf_ord(float x) { const unsigned u = __float_as_uint(x); return u ^ ((unsigned)((int)u >> 31) | 0x80000000u); }   // unsigned order = order of the floats
DI float sf_val(unsigned u) { return __uint_as_float(u ^ ((unsigned)((int)~u >> 31) | 0x80000000u)); }
// The lists' end of k_pf_score<2>, for a lane group and its tokens qA, qB; nA, nB: the rows these see
struct SfKeep {
    PfCand c; int qA, qB, nA, nB, lane;
    float cA, cB, lA = 1e30f, lB = 1e30f;                // cutoffs, smallest scores so far
    DI void put(const float (&s)[8][4], int side, int q, int y0, unsigned m, int at) const {
        for (; m && at < SF_CAP; at++) { const int j = __clz(m) - 16; m &= ~(0x8000u >> j); c.c[(size_t)q * SF_CAP + at] = make_float2(s[j >> 1][side + (j & 1)], __int_as_float(y0 + (j >> 1) * 8 + (j & 1))); }
    }
    DI void stage(const float (&s)[8][4], int y0) {      // 64 rows; y0: index row of n = 0 for this lane. s [n][token A: 2 rows of the index | token B: 2]
        unsigned mA = 0u, mB = 0u;                       // rows above the cutoff, the first one in bit 15: the sign of cutoff - score, shifted in
#pragma unroll
        for (int j = 0; j < 16; j++) {
            const float a = s[j >> 1][j & 1], b = s[j >> 1][2 + (j & 1)];
            mA = __funnelshift_l(__float_as_uint(cA - a), mA, 1), mB = __funnelshift_l(__float_as_uint(cB - b), mB, 1);
        }
        if (y0 + 64 <= min(nA, nB)) {                    // the same for a whole warp but at the end of the rows and behind the last token, which sees none
#pragma unroll
            for (int j = 0; j < 16; j++) lA = fminf(lA, s[j >> 1][j & 1]), lB = fminf(lB, s[j >> 1][2 + (j & 1)]);
        } else
#pragma unroll
            for (int j = 0; j < 16; j++) {
                const int r = y0 + (j >> 1) * 8 + (j & 1);
                if (r < nA) lA = fminf(lA, s[j >> 1][j & 1]); else mA &= ~(0x8000u >> j);
                if (r < nB) lB = fminf(lB, s[j >> 1][2 + (j & 1)]); else mB &= ~(0x8000u >> j);
            }
        const int k = __popc(mA) | __popc(mB) << 16;
        if (!__ballot_sync(0xffffffffu, k != 0)) return;
        const int x = __shfl_xor_sync(0xffffffffu, k, 1), z = __shfl_xor_sync(0xffffffffu, k + x, 2), all = k + x + z, o = (lane & 1 ? x : 0) + (lane & 2 ? z : 0);   // the four lanes of a group one after the other
        int a = 0, b = 0;
        if ((lane & 3) == 0) { if (all & 0xffff) a = atomicAdd(c.cnt + qA, all & 0xffff); if (all >> 16) b = atomicAdd(c.cnt + qB, all >> 16); }
        a = __shfl_sync(0xffffffffu, a, lane & ~3), b = __shfl_sync(0xffffffffu, b, lane & ~3);
        put(s, 0, qA, y0, mA, a + (o & 0xffff)), put(s, 2, qB, y0, mB, b + (o >> 16));
    }
    DI void end() {
#pragma unroll
        for (int d = 1; d < 4; d <<= 1) lA = fminf(lA, __shfl_xor_sync(0xffffffffu, lA, d)), lB = fminf(lB, __shfl_xor_sync(0xffffffffu, lB, d));
        if ((lane & 3) == 0 && lA < 1e30f) atomicMin(c.mn + qA, sf_ord(lA));
        if ((lane & 3) == 0 && lB < 1e30f) atomicMin(c.mn + qB, sf_ord(lB));
    }
};
// indexer scores of tokens [t0, t0 + T) for the rows they see. Block = 64 tokens (a warp has 16) x 1,024 rows. OUT 0: all of them into sc; 1: the rows of a sample, in bf16; 2: the best rows
// into the tokens' lists
struct PfScoreP { const float *y, *db; const __half* I; void* sc; int T, pos, fq, cap, i0, r0; PfCand c; };   // y [T][512], db [T][132]: rows of the first token; pos: its position; I: index rows from i0 on; r0: first row of the launch
// index queries of two tokens (-1: none) for a lane group: A fragments [head][16 values], rounded, and the heads' weights
DI void sf_query(const float* y, const float* db, int fq, int qA, int qB, int t, unsigned (&qa)[4][8][4], float (&hw)[2][4]) {
#pragma unroll
    for (int h = 0; h < 4; h++) {
        float v[2][16], m[2] = {0.f, 0.f};
#pragma unroll
        for (int r = 0; r < 2; r++) {
            const int q = r ? qB : qA;
#pragma unroll
            for (int k = 0; k < 16; k++)
#pragma unroll
                for (int j = 0; j < 2; j++) {
                    const float z = q >= 0 ? y[(size_t)q * 512 + h * 128 + k * 8 + 2 * t + j] : 0.f;
                    m[r] = fmaxf(m[r], fabsf(z));
                    if (j == 0) v[r][k] = z; else qa[h][k >> 1][r + 2 * (k & 1)] = __float_as_uint(z);
                }
            m[r] = fmaxf(m[r], __shfl_xor_sync(0xffffffffu, m[r], 1)), m[r] = fmaxf(m[r], __shfl_xor_sync(0xffffffffu, m[r], 2));
            const float gr = fp8_grid(m[r]);
#pragma unroll
            for (int k = 0; k < 16; k++) {
                unsigned& a = qa[h][k >> 1][r + 2 * (k & 1)];
                const float z0 = v[r][k], z1 = __uint_as_float(a);
                a = fq ? hp(fpe(z0, gr), fpe(z1, gr)) : hp(z0, z1);
            }
            hw[r][h] = q >= 0 ? db[(size_t)q * 132 + 128 + h] * 0.04419417382415922f : 0.f;
        }
    }
}
template <int OUT> __global__ void __launch_bounds__(128) k_pf_score(const __grid_constant__ PfScoreP p) {
    __shared__ __align__(16) char sm[2 * 64 * 256];      // 64 keys per stage
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
    const int q0 = blockIdx.x * 64 + warp * 16, kb = p.r0 + blockIdx.y * 1024, last = OUT == 1 ? p.cap : p.pos + min(p.T, (int)blockIdx.x * 64 + 64);   // rows below `last`
    if (kb >= last) return;
    const int qA = q0 + g, qB = qA + 8, nA = qA < p.T ? p.pos + qA + 1 : 0, nB = qB < p.T ? p.pos + qB + 1 : 0;
    unsigned qa[4][8][4];
    float hw[2][4];
    sf_query(p.y, p.db, p.fq, qA < p.T ? qA : -1, qB < p.T ? qB : -1, t, qa, hw);
    const int nt = min(16, (last - kb + 63) / 64);
    auto issue = [&](int k) {
        for (int i = threadIdx.x; i < 64 * 16; i += 128) {
            const int r = kb + k * 64 + (i >> 4), j = i & 15;
            if (r < last) cp16(sm + (k & 1) * 16384 + ((i & ~15) + (j ^ (((i >> 4) & 1) << 2))) * 16, p.I + (size_t)(r - p.i0) * 128 + j * 8);
        }
        cp_commit();
    };
    SfKeep keep{p.c, qA, qB, nA, nB, lane};
    if (OUT == 2) keep.cA = p.c.cut[min(qA, p.T - 1)], keep.cB = p.c.cut[min(qB, p.T - 1)];
    issue(0);
    for (int k = 0; k < nt; k++) {
        cp_wait();
        __syncthreads();
        if (k + 1 < nt) issue(k + 1);
        if (q0 >= p.T) continue;                         // a warp behind the last token only copies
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
        if (OUT == 2) { keep.stage(s, kb + k * 64 + 2 * t); continue; }
#pragma unroll
        for (int n = 0; n < 8; n++)
#pragma unroll
            for (int r = 0; r < 2; r++) {
                const int q = q0 + g + 8 * r, y = kb + k * 64 + n * 8 + 2 * t;
                if (q >= p.T || y >= p.cap) continue;
                if (OUT) *(unsigned*)((bf16*)p.sc + (size_t)q * p.cap + y) = (unsigned)f2b(s[n][2 * r]) | (unsigned)f2b(s[n][2 * r + 1]) << 16;
                else *(float2*)((float*)p.sc + (size_t)q * p.cap + y) = make_float2(s[n][2 * r], s[n][2 * r + 1]);
            }
    }
    if (OUT == 2) keep.end();
}
// rows a token attends to as bits: all it sees, or the top `topk` of their scores. A block per token. The keys are computed
// again from the scores in every pass (nothing grows with the context in shared memory): range, three rounds of 256 bins,
// bits. Split by position, the cards would add up the range, the bins and the count of equal keys between the passes
struct PfSelP { const float* sc; unsigned* mask; int pos, cap, topk, words; };   // sc [T][cap]; mask [T][words]
template <class S> DI void pf_select(S s, unsigned* mask, int n, int topk, int words) {   // 256 threads; s: the scores of its n rows
    constexpr int U = 4;                                 // words (32 rows) a warp has in flight
    __shared__ unsigned hist[256];
    __shared__ float mx[8], mn[8];
    __shared__ int found[2];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    if (n <= topk) {
        for (int i = t; i < words; i += 256) mask[i] = n >= (i + 1) * 32 ? ~0u : n > i * 32 ? (1u << (n - i * 32)) - 1u : 0u;
        return;
    }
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
    int need = topk;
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
    for (int w0 = warp * U; w0 - warp * U < words; w0 += U * 8) {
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
            if (lane == 0 && w0 + u < words) mask[w0 + u] = w0 + u < W ? hiw[u] | e : 0u;
        }
        __syncthreads();
    }
}
template <int = 0> __global__ void __launch_bounds__(256) k_pf_select(const PfSelP p) { const int q = blockIdx.x; pf_select(p.sc + (size_t)q * p.cap, p.mask + (size_t)q * p.words, p.pos + q + 1, p.topk, p.words); }
// The cards share the selection by tokens. A selection travels as its mask, or packed (SPK)
template <class M> DI void pf_pack(M m, int words, unsigned short* y) {   // 256 threads
    __shared__ int ws[8], cnt[SPN];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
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
template <int = 0> __global__ void __launch_bounds__(256) k_pf_selpack(const unsigned* mask, int words, char* out) { const size_t q = blockIdx.x; pf_pack(mask + q * words, words, (unsigned short*)(out + q * SPK)); }   // a block per token
template <int = 0> __global__ void __launch_bounds__(256) k_pf_selunpack(const char* in, int r0, int words, unsigned* mask) {   // the bits of rows [r0, r0 + 32 words)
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
template <int = 0> __global__ void __launch_bounds__(256) k_pf_cut(const bf16* sc, int ns, float aim0, float less, int nc, const PfCand c) {   // a block per token; sc [token][ns]; token q: aim0 - less q rows of the sample; nc: counters at c.nf
    __shared__ unsigned hist[256];
    __shared__ float mx[8], mn[8];
    const int q = blockIdx.x, t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const unsigned* s = (const unsigned*)(sc + (size_t)q * ns);
    float a = -1e30f, b = 1e30f;
    for (int i = t; i < ns / 2; i += 256) { const unsigned u = s[i]; a = fmaxf(a, fmaxf(lo(u), hi(u))), b = fminf(b, fminf(lo(u), hi(u))); }
    a = wmax(a), b = -wmax(-b);
    if (lane == 0) mx[warp] = a, mn[warp] = b;
    hist[t] = 0;
    __syncthreads();
#pragma unroll
    for (int k = 0; k < 8; k++) a = fmaxf(a, mx[k]), b = fminf(b, mn[k]);
    const float f = a > b ? 255.99f / (a - b) : 0.f;
    for (int i = t; i < ns / 2; i += 256) { const unsigned u = s[i]; atomicAdd(&hist[min((int)((lo(u) - b) * f), 255)], 1u), atomicAdd(&hist[min((int)((hi(u) - b) * f), 255)], 1u); }
    if (!q) for (int i = t; i < nc; i += 256) c.nf[i] = 0;
    __syncthreads();
    if (t) return;
    int k = 255;
    const int aim = (int)(aim0 - less * q);
    for (int n = hist[255]; n < aim && k > 0; n += hist[--k]) {}
    c.cut[q] = f > 0.f ? b + k / f : -1e30f, c.cnt[q] = 0, c.mn[q] = ~0u;   // any value is right, a good one is fast
}
struct SfSm { float cs[SF_CAP], mx[8]; int cr[SF_CAP], er[SF_EQ], above, ne, found[2], ws[8], cnt[SPN]; unsigned hist[256]; };   // shared memory of k_pf_pick
static_assert(2 * sizeof(SfSm) <= 101376);               // two blocks on an SM
template <int = 0> __global__ void __launch_bounds__(256) k_pf_pick(const PfCand c, int topk, char* out) {   // a block per token; out [token][SPK]
    extern __shared__ __align__(16) char sm[];
    SfSm& S = *(SfSm*)sm;
    float *cs = S.cs, *mx = S.mx;
    int *cr = S.cr, *er = S.er, *found = S.found, *ws = S.ws, *cnt = S.cnt, &above = S.above, &ne = S.ne;
    unsigned *hist = S.hist, *bits = (unsigned*)cs;     // bits: 131,072 rows a time, when the scores are not needed any more
    constexpr int BW = 4096;
    static_assert(BW <= SF_CAP);
    const int q = blockIdx.x, t = threadIdx.x, lane = t & 31, warp = t >> 5, C = c.cnt[q];
    const float cut = c.cut[q], b = sf_val(c.mn[q]);
    auto rest = [&] { if (t == 0) c.fl[atomicAdd(c.nf, 1)] = q; };
    if (C < topk || C > SF_CAP) { rest(); return; }
    float a = -1e30f;
    for (int i = t; i < C; i += 256) { const float2 z = c.c[(size_t)q * SF_CAP + i]; cs[i] = z.x, cr[i] = __float_as_int(z.y), a = fmaxf(a, z.x); }
    a = wmax(a);
    if (lane == 0) mx[warp] = a;
    if (t == 0) above = 0, ne = 0;
    if (t < SPN) cnt[t] = 0;
    __syncthreads();
#pragma unroll
    for (int k = 0; k < 8; k++) a = fmaxf(a, mx[k]);
    const float f = a > b ? 16777215.f / (a - b) : 0.f;
    auto key = [&](float x) { return min((unsigned)((x - b) * f), 0xffffffu); };
    const unsigned kc = cut > b ? key(cut) : 0u;         // rows that are not in the list have at most this key
    int more = 0;
    for (int i = t; i < C; i += 256) more += key(cs[i]) > kc;
    atomicAdd(&above, more);
    __syncthreads();
    const bool good = above >= topk;
    __syncthreads();
    if (!good) { rest(); return; }
    unsigned pre = 0;
    int need = topk;
    for (int sh = 16; sh >= 0; sh -= 8) {                // from the top bin down, as k_pf_select
        hist[t] = 0;
        __syncthreads();
        for (int i = t; i < C; i += 256) { const unsigned k = key(cs[i]); if (k >> (sh + 8) == pre) atomicAdd(&hist[(k >> sh) & 255u], 1u); }
        __syncthreads();
        if (warp == 0) {
            int h[8], n = 0;
#pragma unroll
            for (int k = 0; k < 8; k++) h[k] = (int)hist[255 - 8 * lane - k], n += h[k];
            int ex = n;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) { const int z = __shfl_up_sync(0xffffffffu, ex, o); if (lane >= o) ex += z; }
            ex -= n;
#pragma unroll
            for (int k = 0; k < 8; k++) { if (ex < need && ex + h[k] >= need) found[0] = 255 - 8 * lane - k, found[1] = need - ex; ex += h[k]; }
        }
        __syncthreads();
        pre = pre << 8 | (unsigned)found[0], need = found[1];
        __syncthreads();
    }
    for (int i = t; i < C; i += 256) if (key(cs[i]) == pre) { const int o = atomicAdd(&ne, 1); if (o < SF_EQ) er[o] = i; }
    __syncthreads();
    const int E = ne;
    if (E > SF_EQ) { rest(); return; }
    if (t < E) {                                         // equal keys in order of position until `need` are taken: the others leave the list
        int before = 0;
        for (int i = 0; i < E; i++) before += cr[er[i]] < cr[er[t]];
        hist[t] = before < need;
    }
    __syncthreads();
    if (t < E && !hist[t]) cs[er[t]] = -INFINITY;
    __syncthreads();
    for (int i = t; i < C; i += 256) if (cs[i] == -INFINITY || key(cs[i]) < pre) cr[i] = -1;
    unsigned short* y = (unsigned short*)(out + (size_t)q * SPK);
    int at = 0;
    __syncthreads();
    for (int r0 = 0; at < topk && r0 < 1 << 21; r0 += BW * 32) {         // in ascending order: a bit map, then its bits
        for (int i = t; i < BW; i += 256) bits[i] = 0u;
        __syncthreads();
        for (int i = t; i < C; i += 256) { const unsigned r = (unsigned)(cr[i] - r0); if (cr[i] >= 0 && r < BW * 32u) atomicOr(&bits[r >> 5], 1u << (r & 31)); }
        __syncthreads();
        constexpr int U = BW / 256;                      // words of a thread, side by side
        int n = 0;
#pragma unroll
        for (int i = 0; i < U; i++) n += __popc(bits[t * U + i]);
        int s = n;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) { const int z = __shfl_up_sync(0xffffffffu, s, o); if (lane >= o) s += z; }
        if (lane == 31) ws[warp] = s;
        if (n) atomicAdd(&cnt[(r0 + t * U * 32) >> 16], n);
        __syncthreads();
        int k = at + s - n, all = 0;
#pragma unroll
        for (int i = 0; i < 8; i++) { if (i < warp) k += ws[i]; all += ws[i]; }
        for (int i = 0; i < U; i++) for (unsigned u = bits[t * U + i]; u; u &= u - 1u, k++) y[SPN + k] = (unsigned short)((t * U + i) * 32 + __ffs(u) - 1);
        at += all;
        __syncthreads();
    }
    if (t < SPN) y[t] = (unsigned short)cnt[t];
}
// The tokens that k_pf_pick left, 16 at a time: all their scores (the bits of k_pf_score), then the selection out of a matrix as k_pf_select. The blocks of the launch share the work by counters:
// c.nf + 1 + 4 round: {next 1,024 rows, those done, next token, those done}. Seldom work, so the keys come straight from the cache. The matrix is written again in every round and a wait does not
// empty the L1: whoever reads it reads past the L1 (volatile)
struct PfRestP { PfScoreP s; PfPieces ix; int topk, words; unsigned* mask; char* out; };   // s.sc [16][s.cap], mask [16][words]; out [token][SPK]
DI void sf_wait(int* c, int n) {
    if (threadIdx.x == 0) while (atomicAdd(c, 0) < n) {}
    __syncthreads();
}
template <int C, int SP> __global__ void __launch_bounds__(256) k_pf_rest(const __grid_constant__ PfRestP p) {
    __shared__ int next;
    const int tid = threadIdx.x, lane = tid & 31, g = lane >> 2, t = lane & 3, nf = *p.s.c.nf, lim = p.s.pos + p.s.T, R = (lim + 1023) / 1024;
    float* sc = (float*)p.s.sc;
    for (int i = 0; i * 16 < nf; i++) {
        int* ct = p.s.c.nf + 1 + i * 4;
        const int* fl = p.s.c.fl + i * 16;
        const int m = min(16, nf - i * 16), qA = g < m ? fl[g] : -1, qB = g + 8 < m ? fl[g + 8] : -1;
        unsigned qa[4][8][4];
        float hw[2][4];
        sf_query(p.s.y, p.s.db, p.s.fq, qA, qB, t, qa, hw);
        for (;;) {
            int j = lane ? 0 : atomicAdd(ct, 1);
            j = __shfl_sync(0xffffffffu, j, 0);
            if (j >= R) break;
            for (int y = j * 1024; y < j * 1024 + 1024; y += 8) {
                const int r = y + g, a = r & ~3, turn = SP ? at_turn<C, SP>(a) : 0, ra = SP ? at_place<C, SP>(a) : a;
                float s[4] = {0.f, 0.f, 0.f, 0.f};
                unsigned x[8][2];
                const char* kp = p.ix.ik[turn] + (size_t)(turn == p.ix.own ? at_row<C, SP>(p.ix.pg, p.ix.seq, ra, p.ix.pg.ix) : ra) * KvI::ixb;
                const float f = r >= lim ? 1.f : e8(((const unsigned*)(kp + 512))[r & 3] & 255u, 60) * 0x1p60f;
#pragma unroll
                for (int b = 0; b < 16; b++) {
                    const int at = (r & 3) * 128 + b * 8 + 2 * t;
                    unsigned w = 0u;
                    if (r < lim) w = ((const unsigned short*)kp)[at / 2];
                    x[b >> 1][b & 1] = hp(dec8(w, 0) * f, dec8(w, 1) * f);
                }
#pragma unroll
                for (int h = 0; h < 4; h++) {
                    float c[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
                    for (int b = 0; b < 8; b++) mma(c, qa[h][b], x[b][0], x[b][1]);
#pragma unroll
                    for (int k = 0; k < 4; k++) s[k] += hw[k >> 1][h] * fmaxf(0.f, c[k]);
                }
                if (y + 2 * t >= p.s.cap) continue;
                if (qA >= 0) *(float2*)(sc + (size_t)g * p.s.cap + y + 2 * t) = make_float2(s[0], s[1]);
                if (qB >= 0) *(float2*)(sc + (size_t)(g + 8) * p.s.cap + y + 2 * t) = make_float2(s[2], s[3]);
            }
            __threadfence();
            __syncwarp();
            if (lane == 0) atomicAdd(ct + 1, 1);
        }
        __syncthreads();
        sf_wait(ct + 1, R);
        for (;;) {
            if (tid == 0) next = atomicAdd(ct + 2, 1);
            __syncthreads();
            const int k = next;
            __syncthreads();
            if (k >= m) break;
            const int q = fl[k];
            unsigned* mask = p.mask + (size_t)k * p.words;
            pf_select((const volatile float*)sc + (size_t)k * p.s.cap, mask, p.s.pos + q + 1, p.topk, p.words);
            __threadfence();
            __syncthreads();
            pf_pack((const volatile unsigned*)mask, p.words, (unsigned short*)(p.out + (size_t)q * SPK));
            __threadfence();
            __syncthreads();
            if (tid == 0) atomicAdd(ct + 3, 1);
        }
        __syncthreads();
        if ((i + 1) * 16 < nf) sf_wait(ct + 3, m);       // the next round takes the matrix
    }
}
