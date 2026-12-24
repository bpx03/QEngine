// Sparse MQA with the K/V and index rows split over the cards (kv_split.h). Piece of kernels.cuh.
// All query heads share one K/V head, so a card attends with all 16 heads over the rows it holds. A step of a layer:
//   Scan (attention_indexer.cuh) scores the rows of the card and sends the scores, ScIn takes in the peers' ones: every card has all scores and finds the same 2,048 rows as with a copy.
//   QAll: the queries of all heads on every card. Own: the selected rows that the card holds. AttnW: softmax sums over them, a partial per 32 rows and group of heads.
//   MergeS: a block per head joins the partials of the card and sends {sums, normaliser, largest logit} to the card that owns the head; that one joins the three and rounds.
// The sums depend on the selection alone: not on drafts, the rows of the step or the context bucket.
// Exchanges: heads travel in HXW words of five 24-bit values with an 8-bit tag, as in exchange_ar.cuh; all words of a slot are sent every time, so one slot per kind is enough: before
// a card sends the next one it has waited for the all-reduce behind this attention, which its peers reach only after reading the slot. A slot of scores is written only
// up to the row's position, so its words carry a 32-bit tag that never comes back.
constexpr int HXW = 52, HXH = HEADM;                     // words of a head: 256 values, normaliser, largest logit in two halves; heads of a card at most
static_assert(HXW * 5 >= 256 + 3);
constexpr u64 HXB = 2 * (NG - 1) * HXH * HXW * 16;              // receive bytes per row of the step: [queries, sums][sender][head][word]
constexpr int QAS = 16 * 256;                            // queries of all heads
#if M5_NG == 3
DI int nhq(int g) { return g ? 5 : 6; }                  // NHQ, NHQ0 on the card
DI int nhq0(int g) { return g ? 5 * g + 1 : 0; }
#elif M5_NG == 1 || M5_NG == 2 || M5_NG == 4
static_assert(sp_equal(NHQ));
DI int nhq(int) { return HEADM; }
DI int nhq0(int g) { return HEADM * g; }
#endif

HD constexpr int from_of(int sender, int at) { return (sender - at + NG) % NG - 1; }      // the place of a sender among the two peers of card `at`
struct HxP { char* wr[NG]; const char* rd; const unsigned* cnt; int rank, idx; };         // wr: the peers' buffers, at this card's place in them
DI size_t hx_at(int row, int kind, int from, int head, int w) { return row * HXB + (size_t)(((kind * (NG - 1) + from) * HXH + head) * HXW + w) * 16; }
DI void put5(void* q, const unsigned (&a)[5], unsigned tag) { stw(q, a[0] | (a[1] << 24), (a[1] >> 8) | (a[2] << 16), (a[2] >> 16) | (a[3] << 8), a[4] | (tag << 24)); }
DI void get5(const uint4& x, unsigned (&b)[5]) { b[0] = x.x & 0xffffffu, b[1] = (x.x >> 24) | ((x.y & 0xffffu) << 8), b[2] = (x.y >> 16) | ((x.z & 0xffu) << 16), b[3] = x.z >> 8, b[4] = x.w & 0xffffffu; }

struct QAll {                                            // queries [row][YS] of the own heads -> [row][QAS] of all
    HxP e; const float* y; float* qa;
    static int blocks(int T) { return (HXH * HXW + T - 1) / T; }
    DI void run(int blk, int row, u64*) const {
        const int i = blk * blockDim.x + threadIdx.x, h = i / HXW, w = i % HXW, r = e.rank;
        if (i >= HXH * HXW) return;
        const unsigned tag = ar_tag(e.cnt[row], e.idx);
        unsigned a[5];
#pragma unroll
        for (int j = 0; j < 5; j++) a[j] = h < nhq(r) && w * 5 + j < 256 ? f24(y[row * YS + h * 256 + w * 5 + j]) : 0u;
#pragma unroll
        for (int g = 0; g < NG; g++) if (g != r) put5(e.wr[g] + hx_at(row, 0, 0, h, w), a, tag);
#if M5_NG == 3
        uint4 x[2];
        poll2(x[0], x[1], e.rd + hx_at(row, 0, 0, h, w), e.rd + hx_at(row, 0, 1, h, w), [&](const uint4& z) { return (z.w >> 24) == tag; });
#elif M5_NG == 4
        uint4 x[3];
        polln<3>(x, {e.rd + hx_at(row, 0, 0, h, w), e.rd + hx_at(row, 0, 1, h, w), e.rd + hx_at(row, 0, 2, h, w)}, [&](const uint4& z) { return (z.w >> 24) == tag; });
#elif M5_NG == 2
        uint4 x[1];
        poll1(x[0], e.rd + hx_at(row, 0, 0, h, w), [&](const uint4& z) { return (z.w >> 24) == tag; });
#elif M5_NG == 1                                         // no peer: the card's own 16 heads, rounded as the words that travel on more cards
        uint4 x[1] = {};
#endif
#pragma unroll
        for (int k = 0; k < NG; k++) {
            const int g = (r + k) % NG;
            if (k) get5(x[k - 1], a);
            if (h < nhq(g))
#pragma unroll
                for (int j = 0; j < 5; j++) if (w * 5 + j < 256) qa[row * QAS + (nhq0(g) + h) * 256 + w * 5 + j] = u24(a[j]);
        }
    }
};
// the peers' scores into the row's list: a thread per word of three, dealt out over the rows that need a selection
template <int SP = 1> struct ScIn {
    const char* rd[NPY]; int turn[NPY]; float* sc; const Ctl* ctl; const unsigned* cnt; u64 rstr; int cap, topk, idx, r0, nr, nblk;   // rows r0 .. r0 + nr - 1
    static constexpr int RU = MAXR;
    static int blocks(int rows, int words, int T) { return min((int)(((long long)rows * words + T - 1) / T), 164); }   // words: of a row at most (split_words)
    DI int words(int row, int k) const { const int n = (int)ctl->pos[row] + 1; return n > topk ? (at_held<SP>(turn[k], n) + 7) / 8 * 3 : 0; }
    DI void run(int blk, int, u64*) const {
#if M5_NG == 3
        int at = 0, row = r0, a = words(r0, 0), n = a + words(r0, 1);
        for (int i = blk * blockDim.x + threadIdx.x;; i += nblk * blockDim.x) {
            while (row < r0 + nr && i >= at + n) { at += n, row++; if (row < r0 + nr) a = words(row, 0), n = a + words(row, 1); }
#elif M5_NG == 4                                         // a, b: where the words of the second and of the third peer begin
        int at = 0, row = r0, a = words(r0, 0), b = a + words(r0, 1), n = b + words(r0, 2);
        for (int i = blk * blockDim.x + threadIdx.x;; i += nblk * blockDim.x) {
            while (row < r0 + nr && i >= at + n) { at += n, row++; if (row < r0 + nr) a = words(row, 0), b = a + words(row, 1), n = b + words(row, 2); }
#elif M5_NG == 2
        int at = 0, row = r0, a = words(r0, 0), n = a;
        for (int i = blk * blockDim.x + threadIdx.x;; i += nblk * blockDim.x) {
            while (row < r0 + nr && i >= at + n) { at += n, row++; if (row < r0 + nr) a = words(row, 0), n = a; }
#elif M5_NG == 1                                         // no peer sends scores: the job is never launched, and would return at once
        int at = 0, row = r0 + nr, a = 0;
        for (int i = blk * blockDim.x + threadIdx.x;; i += nblk * blockDim.x) {
#endif
            if (row >= r0 + nr) return;
#if M5_NG == 4
            const int k = (i - at >= a) + (i - at >= b), j = i - at - (k == 2 ? b : k ? a : 0), w = j % 3, pos = at_pos<SP>(turn[k], j / 3 * 8) + 3 * w;
#elif M5_NG == 1 || M5_NG == 2 || M5_NG == 3
            const int k = i - at >= a, j = i - at - (k ? a : 0), w = j % 3, pos = at_pos<SP>(turn[k], j / 3 * 8) + 3 * w;
#endif
            const unsigned tag = cnt[row] * 256u + (unsigned)idx + 1u;
            const char* p = rd[k] + row * rstr + (size_t)j * 16;
            const u64 t0 = gtimer();
            unsigned it = 0;
            uint4 x;
            for (;;) {
                x = ldw(p);
                if (x.w == tag) break;
                if ((++it & 4095u) == 0 && gtimer() - t0 > WAIT_NS) __trap();
            }
            unsigned* o = (unsigned*)sc + (size_t)row * cap + pos;
            o[0] = x.x, o[1] = x.y;
            if (w < 2) o[2] = x.z;
        }
    }
};
// Long conversations: not all scores travel (5.3 B per position, row and layer), only each card's best `topk`. The best of all cards are among them: a row that `topk` rows of its own
// card beat is not selected. SelectT<1> finds them, CandSend / CandRecv exchange {score, position}, CandMerge puts the lists of the cards together in the order of the positions,
// SelectT<2> selects from that, CandMap turns its places into positions. The lowest score of each card travels with them, so the keys and the selected rows are those from all scores
constexpr int PRUNE_CAP = 49152;                         // from this context bucket on
struct CandP { char* wr[NPY]; const char* rd[NPY]; int turn, pt[NPY]; const float* sc; const int* own; const Ctl* ctl; const unsigned* cnt; u64 rstr; int cap, topk, idx; float* cs; int *cp, *sel; unsigned* g; };   // g: SelP::g
template <int SP> struct CandSend {
    CandP p;
    static constexpr int NB = 2;
    DI void run(int blk, int row, u64*) const {
        const int m = cand_n<SP>(p.turn, (int)p.ctl->pos[row] + 1, p.topk);
        const unsigned tag = p.cnt[row] * 256u + (unsigned)p.idx + 1u;
        for (int i = blk * blockDim.x + threadIdx.x; i < m; i += NB * blockDim.x) {
            const int id = p.own[row * KSEL + i];
            const unsigned s = __float_as_uint(p.sc[(size_t)row * p.cap + id]), at = (unsigned)at_pos<SP>(p.turn, id);
#pragma unroll
            for (int k = 0; k < NG - 1; k++) stw(p.wr[k] + row * p.rstr + (size_t)i * 16, s, at, p.g[row * SEL_G + SEL_LO], tag);
        }
    }
};
template <int SP> struct CandRecv {
    CandP p;
    static constexpr int NB = 2;
    DI void run(int blk, int row, u64*) const {
        const unsigned tag = p.cnt[row] * 256u + (unsigned)p.idx + 1u;
        const u64 t0 = gtimer();
        unsigned it = 0;
        for (int k = 0; k < NG - 1; k++) {
            const int m = cand_n<SP>(p.pt[k], (int)p.ctl->pos[row] + 1, p.topk);
            for (int i = blk * blockDim.x + threadIdx.x; i < m; i += NB * blockDim.x)
                while (ldw(p.rd[k] + row * p.rstr + (size_t)i * 16).w != tag)
                    if ((++it & 4095u) == 0 && gtimer() - t0 > WAIT_NS) __trap();
        }
    }
};
template <int SP> struct CandMerge {
    CandP p;
    static constexpr int NB = 6;
    DI int at(int l, int row, int i) const { return l ? (int)((const unsigned*)(p.rd[l - 1] + row * p.rstr + (size_t)i * 16))[1] : at_pos<SP>(p.turn, p.own[row * KSEL + i]); }
    DI void run(int blk, int row, u64*) const {
        const int n = (int)p.ctl->pos[row] + 1;
        int m[NG];
#pragma unroll
        for (int l = 0; l < NG; l++) m[l] = cand_n<SP>(l ? p.pt[l - 1] : p.turn, n, p.topk);
        if (blk == 0 && threadIdx.x == 0) {
            float lo = __uint_as_float(p.g[row * SEL_G + SEL_LO]);
            for (int k = 0; k < NG - 1; k++) if (m[k + 1]) lo = fminf(lo, __uint_as_float(((const unsigned*)(p.rd[k] + row * p.rstr))[2]));
            p.g[row * SEL_G + SEL_LO + 1] = __float_as_uint(lo);
        }
        int l = 0, b = 0;                                // list l starts at item b
        for (int i = blk * blockDim.x + threadIdx.x;; i += NB * blockDim.x) {
            while (l < NG && i >= b + m[l]) b += m[l], l++;
            if (l >= NG) return;
            const int j = i - b, q = at(l, row, j);
            int r = j;
            for (int o = 0; o < NG; o++) if (o != l) {   // the items of the other lists before it
                int lo = 0, hi = m[o];
                while (lo < hi) { const int z = (lo + hi) >> 1; if (at(o, row, z) < q) lo = z + 1; else hi = z; }
                r += lo;
            }
            p.cs[row * CANDS + r] = l ? *(const float*)(p.rd[l - 1] + row * p.rstr + (size_t)j * 16) : p.sc[(size_t)row * p.cap + p.own[row * KSEL + j]];
            p.cp[row * CANDS + r] = q;
        }
    }
};
struct CandMap {
    CandP p;
    DI void run(int, int row, u64*) const {
        if ((int)p.ctl->pos[row] + 1 <= p.topk) return;
        for (int i = threadIdx.x; i < p.topk; i += blockDim.x) p.sel[row * KSEL + i] = p.cp[row * CANDS + p.sel[row * KSEL + i]];
    }
};
#ifdef M5_SELCHK
struct SelCmp {                                          // [count, rows compared, first: layer, row, n, place, new, old, scores]
    const int *a, *b; const float* sc; const Ctl* ctl; int topk, cap, layer; int* out;
    DI void run(int, int row, u64*) const {
        const int n = min((int)ctl->pos[row] + 1, topk);
        if (threadIdx.x == 0) atomicAdd(out + 1, 1);
        for (int i = threadIdx.x; i < n; i += blockDim.x) {
            const int x = a[row * KSEL + i], y = b[row * KSEL + i];
            if (x != y && atomicAdd(out, 1) == 0) { out[2] = layer, out[3] = row, out[4] = (int)ctl->pos[row] + 1, out[5] = i, out[6] = x, out[7] = y; *(float*)(out + 8) = sc[(size_t)row * cap + x]; *(float*)(out + 9) = sc[(size_t)row * cap + y]; }
        }
    }
};
#endif
template <int SP = 1> struct Own {                                             // the selected rows that this card holds, as rows of its pool. One block of 128 threads
    const int* ids; int *own, *n; const Ctl* ctl; int topk, turn; Pages pg; int all = 0;   // all: no selection, 1: every row of the card up to the position (K/V in host memory), 2: of the last `topk` positions (the MTP layer, Card::lastk)
    DI void run(int, int row, u64*) const {
        __shared__ int ws[4];
        const int t = threadIdx.x, lane = t & 31, warp = t >> 5, N = min((int)ctl->pos[row] + 1, topk), first = all == 2 ? (int)ctl->pos[row] + 1 - N : 0;
        if (t >= 128) return;
        int v[16], c = 0;
#pragma unroll
        for (int i = 0; i < 16; i++) v[i] = t * 16 + i < N ? (all ? first + t * 16 + i : ids[row * KSEL + t * 16 + i]) : -1;
#pragma unroll
        for (int i = 0; i < 16; i++) { if (v[i] >= 0 && at_turn<SP>(v[i]) != turn) v[i] = -1; c += v[i] >= 0; }
        int x = c;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) { const int z = __shfl_up_sync(0xffffffffu, x, o); if (lane >= o) x += z; }
        if (lane == 31) ws[warp] = x;
        __syncthreads();
        x -= c;
        for (int k = 0; k < warp; k++) x += ws[k];
#pragma unroll
        for (int i = 0; i < 16; i++) if (v[i] >= 0) own[row * KSEL + x++] = at_row<SP>(pg, (int)ctl->seq[row], at_place<SP>(v[i]), pg.kv);
        if (t == 0) n[row] = ws[0] + ws[1] + ws[2] + ws[3];
    }
};
// K/V in host memory: the card's rows of each row's list into the layer's cache (kv_take); the list then holds cache rows, or ~row for a read from host memory.
// In a launch of its own between Own and the attention, or behind the selection and KvPut (which writes the new row and takes its old copy out of the cache) in theirs. The call is the step tag: the same in every block of the launch.
struct Need {
    static constexpr int NB = 4;                         // blocks per row
    KvC k_; int* own; const int* n; const Ctl* ctl; int nb = NB;
    DI void run(int blk, int row, u64*) const {
        const unsigned E = ldv(&ctl->step);
        const int N = n[row], lane = threadIdx.x & 31, nw = blockDim.x >> 5, W = nb * nw;
        // 32 entries per warp, a lane each, W apart: rows that are not in the cache lie next to each other in the list (a passage read again), and a warp fetches its own one batch after the other
        for (int b = blk * nw + (threadIdx.x >> 5); b < N; b += W * 32) {
            const int i = b + lane * W, id = i < N ? own[row * KSEL + i] : 0;
            int claim = -2;
            const int r = i < N ? kv_find(k_, id, E, claim) : 0;
            const bool fill = i < N && claim > -2;
            // the rows that missed, each by the whole warp, a uint4 a lane, G rows on their way over the link at a time
            constexpr int G = 6;
            for (unsigned m = __ballot_sync(~0u, fill); m;) {
                const uint4* a[G]; uint4* d[G]; uint4 x[G];
                int c = 0;
#pragma unroll
                for (int k = 0; k < G; k++) {
                    const int j = m ? __ffs(m) - 1 : 0, src = __shfl_sync(~0u, id, j), dst = __shfl_sync(~0u, r, j);
                    a[k] = (const uint4*)(k_.host + (size_t)src * k_.kvb), d[k] = (uint4*)(k_.d + (size_t)dst * k_.kvb);
                    if (m) c++, m &= m - 1;
                }
                const int nq = k_.kvb / 16;                // 33 (unrounded 64): the last one of row k by lane k
                uint4 y = make_uint4(0, 0, 0, 0);
#pragma unroll
                for (int k = 0; k < G; k++) if (k < c) { x[k] = a[k][lane]; if (nq == 33 && lane == k) y = a[k][32]; }
#pragma unroll
                for (int k = 0; k < G; k++) if (k < c) { d[k][lane] = x[k]; if (nq == 33 && lane == k) d[k][32] = y; }
                if (nq > 33)
                    for (int k = 0; k < c; k++) for (int q = lane + 32; q < nq; q += 32) d[k][q] = a[k][q];
            }
            __threadfence();
            __syncwarp();
            if (fill) {
                if (claim >= 0 && claim != id) atomicCAS(k_.map + claim, r, -1);
                atomicExch(k_.map + id, r);
                atomicAdd(k_.c + 1, 1u);
            }
            if (i < N) own[row * KSEL + i] = r;
        }
    }
};
// blocks of Attn (32 rows, a group of heads) over the rows that each conversation really has here, dealt out to nblk blocks
template <bool RAW, int SP = 1> struct AttnW {
    AttnSPT<SP> p; int r0, nr, nblk;
    static constexpr int RU = MAXR;
    DI void run(int blk, int, u64*) const {
        int at = 0, row = r0, n = (p.rows(r0) + 31) / 32;
        for (int i = blk;; i += nblk) {
            while (row < r0 + nr && i >= at + NGRP * n) { at += NGRP * n, row++; if (row < r0 + nr) n = (p.rows(row) + 31) / 32; }
            if (row >= r0 + nr) return;
            if (i != blk) __syncthreads();
            Attn<RAW, SP>{p}.run((i - at) / NGRP, row * NGRP + (i - at) % NGRP, nullptr);
        }
    }
};
// AttnW whose blocks take the next piece from a counter (zero at the start of the step). Beside the routed w2 some of them find a place late, and with fixed shares the launch waits for theirs [m5-many-attn]
template <bool RAW, int SP = 1> struct AttnC {
    AttnW<RAW, SP> w; unsigned* ctr;
    static constexpr int RU = MAXR;
    DI void run(int, int, u64*) const {
        __shared__ int piece;
        const bool t0 = threadIdx.x == 0;
        int c = t0 ? (int)atomicAdd(ctr, 1u) : 0, at = 0, row = w.r0, n = (w.p.rows(w.r0) + 31) / 32;
        for (;;) {
            if (t0) piece = c;
            __syncthreads();                              // (also: the piece before is done, its shared sums can be written again)
            const int i = piece;
            while (row < w.r0 + w.nr && i >= at + NGRP * n) { at += NGRP * n, row++; if (row < w.r0 + w.nr) n = (w.p.rows(row) + 31) / 32; }
            if (row >= w.r0 + w.nr) return;
            __syncthreads();
            if (t0) c = (int)atomicAdd(ctr, 1u);          // a piece ahead: the answer has the time of a piece
            Attn<RAW, SP>{w.p}.run((i - at) / NGRP, row * NGRP + (i - at) % NGRP, nullptr);
        }
    }
};
template <int SP = 1> struct MergeS {                                          // a block of 128 threads per head, those of the other cards first: they wait for no card
    AttnSPT<SP> p; HxP e;
    static constexpr int blocks = 16;
    DI void run(int blk, int row, u64* pr) const {
        struct Sm { float4 sm[2][64]; float f[64], z[64], zs; unsigned in[NPY][HXW * 5]; };
        static_assert(sizeof(Sm) <= ATTN_POOL);
        Sm& S = *(Sm*)shared_pool<ATTN_POOL>();
        float4 (&sm)[2][64] = S.sm;
        float (&f)[64] = S.f, (&z)[64] = S.z, &zs = S.zs;
        unsigned (&in)[NPY][HXW * 5] = S.in;
#if M5_NG == 3
        const int t = threadIdx.x, r = e.rank, h = (nhq0(r) + nhq(r) + blk) & 15, hg = h < 6 ? 0 : h < 11 ? 1 : 2, j = h - nhq0(hg), K = (p.rows(row) + 31) / 32, i = t & 63, half = t >> 6;
        if (t >= 128) return;
        const float4* pt = (const float4*)(p.part + ((size_t)row * 3 + hg) * PTS * 4);
        const int jg = j;
#elif M5_NG == 4                                         // a group of heads per card
        static_assert(NGRP == NG && HEADM == 4 && blocks == SP_HEADS);
        const int t = threadIdx.x, r = e.rank, h = (nhq0(r) + nhq(r) + blk) & 15, hg = h >> 2, j = h & 3, jg = j, K = (p.rows(row) + 31) / 32, i = t & 63, half = t >> 6;
        if (t >= 128) return;
        const float4* pt = (const float4*)(p.part + ((size_t)row * NGRP + hg) * PTS * 4);
#elif M5_NG == 2
        // hg: the card that owns head h, j: its place there; the partials of group h / 4, place jg
        const int t = threadIdx.x, r = e.rank, h = (nhq0(r) + nhq(r) + blk) & 15, hg = h >> 3, j = h & 7, jg = h & 3, K = (p.rows(row) + 31) / 32, i = t & 63, half = t >> 6;
        if (t >= 128) return;
        const float4* pt = (const float4*)(p.part + ((size_t)row * NGRP + (h >> 2)) * PTS * 4);
#elif M5_NG == 1                                         // every head is the card's own: head h, the partials of group h / 4, place jg
        static_assert(NGRP * 4 == SP_HEADS && HEADM == SP_HEADS && blocks == SP_HEADS);
        const int t = threadIdx.x, r = e.rank, h = blk, hg = 0, j = h, jg = h & 3, K = (p.rows(row) + 31) / 32, i = t & 63, half = t >> 6;
        if (t >= 128) return;
        const float4* pt = (const float4*)(p.part + ((size_t)row * NGRP + (h >> 2)) * PTS * 4);
#endif
        auto load = [&](float4 (&a)[8], int k0) {
#pragma unroll
            for (int k = 0; k < 8; k++) a[k] = k0 + 2 * k < K ? pt[(size_t)(k0 + 2 * k) * 392 + jg * 64 + i] : make_float4(0.f, 0.f, 0.f, 0.f);
        };
        float4 a[8];
        load(a, half);
        if (t < 64) z[t] = t < K ? ((const float*)(pt + (size_t)t * 392 + 384))[jg] : 0.f, f[t] = t < K ? ((const float*)(pt + (size_t)t * 392 + 386))[jg] : -1e30f;
        __syncthreads();
        const int l = t & 31;
        const float m = wmax(fmaxf(f[l], f[l + 32]));    // the largest logit of the card
        __syncthreads();
        if (t < 64) f[t] = expf(fmaxf(f[t] - m, -200.f));
        __syncthreads();
        float4 s = make_float4(0.f, 0.f, 0.f, 0.f);
        for (int k0 = half; k0 < K; k0 += 16) {
            if (k0 != half) load(a, k0);
#pragma unroll
            for (int k = 0; k < 8; k++) { const float q = k0 + 2 * k < K ? f[k0 + 2 * k] : 0.f; s.x += a[k].x * q, s.y += a[k].y * q, s.z += a[k].z * q, s.w += a[k].w * q; }
        }
        sm[half][i] = s;
        const float zz = wsum(f[l] * z[l] + f[l + 32] * z[l + 32]);
        if (t == 0) zs = zz;
        __syncthreads();
        if (half == 0) { const float4 b = sm[1][i]; s.x += b.x, s.y += b.y, s.z += b.z, s.w += b.w; if (!finite_(s.x + s.y + s.z + s.w)) mark_bad((unsigned*)&p.ctl->bad[row], p.where); sm[0][i] = s; }
        __syncthreads();
        const unsigned tag = ar_tag(e.cnt[row], e.idx);
        if (hg != r) {
            if (t < HXW) {
                unsigned b[5];
#pragma unroll
                for (int k = 0; k < 5; k++) { const int q = t * 5 + k; b[k] = q < 256 ? f24(((const float*)sm[0])[q]) : q == 256 ? f24(zs) : q == 257 ? __float_as_uint(m) >> 16 : q == 258 ? __float_as_uint(m) & 0xffffu : 0u; }
                put5(e.wr[hg] + hx_at(row, 1, 0, j, t), b, tag);
            }
            return;
        }
        if (t < HXW) {
#if M5_NG == 3
            uint4 x[2];
            poll2(x[0], x[1], e.rd + hx_at(row, 1, 0, j, t), e.rd + hx_at(row, 1, 1, j, t), [&](const uint4& q) { return (q.w >> 24) == tag; });
#elif M5_NG == 4
            uint4 x[3];
            polln<3>(x, {e.rd + hx_at(row, 1, 0, j, t), e.rd + hx_at(row, 1, 1, j, t), e.rd + hx_at(row, 1, 2, j, t)}, [&](const uint4& q) { return (q.w >> 24) == tag; });
#elif M5_NG == 2
            uint4 x[1];
            poll1(x[0], e.rd + hx_at(row, 1, 0, j, t), [&](const uint4& q) { return (q.w >> 24) == tag; });
#elif M5_NG == 1                                         // nothing comes in
            uint4 x[1] = {};
#endif
#pragma unroll
            for (int k = 0; k < NG - 1; k++) {
                unsigned b[5];
                get5(x[k], b);
#pragma unroll
                for (int q = 0; q < 5; q++) in[k][t * 5 + q] = b[q];
            }
        }
        __syncthreads();
        if (t >= 64) return;
#if M5_NG == 3
        const float m1 = __uint_as_float(in[0][257] << 16 | in[0][258]), m2 = __uint_as_float(in[1][257] << 16 | in[1][258]), M = fmaxf(m, fmaxf(m1, m2));
        const float c0 = expf(fmaxf(m - M, -200.f)), c1 = expf(fmaxf(m1 - M, -200.f)), c2 = expf(fmaxf(m2 - M, -200.f)), nn = 1.f / (zs * c0 + u24(in[0][256]) * c1 + u24(in[1][256]) * c2);
        const float own[4] = {s.x, s.y, s.z, s.w};
        float o[4], mx = 0.f;
#pragma unroll
        for (int k = 0; k < 4; k++) o[k] = (own[k] * c0 + u24(in[0][i * 4 + k]) * c1 + u24(in[1][i * 4 + k]) * c2) * nn, mx = fmaxf(mx, fabsf(o[k]));
#elif M5_NG == 4                                         // the head's owner first, then its peers in their order: one card finishes a head, so no other has to find the same bits
        float mp[3], cp[3], M = m;
#pragma unroll
        for (int k = 0; k < 3; k++) mp[k] = __uint_as_float(in[k][257] << 16 | in[k][258]), M = fmaxf(M, mp[k]);
        const float c0 = expf(fmaxf(m - M, -200.f));
#pragma unroll
        for (int k = 0; k < 3; k++) cp[k] = expf(fmaxf(mp[k] - M, -200.f));
        const float nn = 1.f / (zs * c0 + u24(in[0][256]) * cp[0] + u24(in[1][256]) * cp[1] + u24(in[2][256]) * cp[2]);
        const float own[4] = {s.x, s.y, s.z, s.w};
        float o[4], mx = 0.f;
#pragma unroll
        for (int k = 0; k < 4; k++) o[k] = (own[k] * c0 + u24(in[0][i * 4 + k]) * cp[0] + u24(in[1][i * 4 + k]) * cp[1] + u24(in[2][i * 4 + k]) * cp[2]) * nn, mx = fmaxf(mx, fabsf(o[k]));
#elif M5_NG == 2
        const float m1 = __uint_as_float(in[0][257] << 16 | in[0][258]), M = fmaxf(m, m1);
        const float c0 = expf(fmaxf(m - M, -200.f)), c1 = expf(fmaxf(m1 - M, -200.f)), nn = 1.f / (zs * c0 + u24(in[0][256]) * c1);
        const float own[4] = {s.x, s.y, s.z, s.w};
        float o[4], mx = 0.f;
#pragma unroll
        for (int k = 0; k < 4; k++) o[k] = (own[k] * c0 + u24(in[0][i * 4 + k]) * c1) * nn, mx = fmaxf(mx, fabsf(o[k]));
#elif M5_NG == 1                                         // the card's sums are the whole ones: its own largest logit is the reference (factor 1)
        const float nn = 1.f / zs;
        const float own[4] = {s.x, s.y, s.z, s.w};
        float o[4], mx = 0.f;
#pragma unroll
        for (int k = 0; k < 4; k++) o[k] = own[k] * nn, mx = fmaxf(mx, fabsf(o[k]));
        (void)tag, (void)m;
#endif
        if (!finite_(o[0] + o[1] + o[2] + o[3])) mark_bad((unsigned*)&p.ctl->bad[row], p.where);
        const float gr = fp8_grid(wmax(mx, 8));          // block FP8 over 32 values = 8 lanes
#pragma unroll
        for (int k = 0; k < 4; k++) p.out[row * XOS + j * 256 + i * 4 + k] = f2b(p.fq ? fpe(o[k], gr) : o[k]);
    }
};
