// Indexer of the sparse MQA: score of every cached row, then the top rows. Piece of kernels.cuh.
//   score = sum_h w_h relu(q_h . k), w = weights_proj(x) / sqrt(512) (signed), q = wq_b(LayerNorm x) as block FP8
struct ScanP { const char* k; const float *q, *db; const bf16 *iw, *ib; const Ctl* ctl; float* sc; int fq; Pages pg; int cap; };
struct ScanSP : ScanP { char* wr[NG - 1]; const unsigned* cnt; u64 rstr; int turn, topk, idx; };   // split cache: the peers' buffers for the scores of this card [row][unit of 8 rows][3 words]
template <bool RAW, bool MR = false, int SP = 0, bool LOC = false> struct Scan {   // LOC: the scores stay on this card, by place (Cand, attention_split.cuh)
      // 8 rows per warp (2 tiles); the current token's key comes from registers, MR: those of its sequence in this step before it too. SP: units of the rows that this card holds; their scores go to the peers as well
    std::conditional_t<SP != 0, ScanSP, ScanP> p;
    static constexpr int rpw = 8;
    DI void run(int blk, int row, u64*) const { one(blk * (blockDim.x >> 5) + (threadIdx.x >> 5), row); }
    DI int units(int row) const { const int n = (int)p.ctl->pos[row] + 1; if constexpr (SP) return n > p.topk ? (at_held<SP>(p.turn, n) + rpw - 1) / rpw : 0; else return (n + rpw - 1) / rpw; }   // SP: none where every row is selected
    struct Qry { float q[4][16], hw[4]; };
    DI void query(int row, Qry& z) const {            // the row's query as this lane needs it: the same for every tile
        const int pos = threadIdx.x & 7;
        auto &q = z.q; auto &hw = z.hw;
#pragma unroll
        for (int h = 0; h < 4; h++) {
            float m = 0.f;
#pragma unroll
            for (int i = 0; i < 4; i++) {
                const float4 y = ((const float4*)(p.q + row * YS + h * 128))[pos * 4 + i];
                q[h][4 * i] = y.x, q[h][4 * i + 1] = y.y, q[h][4 * i + 2] = y.z, q[h][4 * i + 3] = y.w;
            }
            if (p.fq) {
#pragma unroll
                for (int i = 0; i < 16; i++) m = fmaxf(m, fabsf(q[h][i]));
                const float g = fp8_grid(wmax(m, 8));
#pragma unroll
                for (int i = 0; i < 16; i++) q[h][i] = fpe(q[h][i], g);
            }
#pragma unroll
            for (int i = 0; i < 16; i++) q[h][i] *= KvF<RAW>::qf;
            hw[h] = p.db[row * DBS + 128 + h] * 0.04419417382415922f;
        }
    }
    DI bool there(int wi, int row) const { const int cur = (int)p.ctl->pos[row]; int g = wi * rpw; if constexpr (SP) { if (cur < p.topk) return false; g = at_pos<SP>(p.turn, g) / 4 * 4; } return g <= cur; }
    DI void one(int wi, int row) const { if (!there(wi, row)) return; Qry z; query(row, z); tiles(wi, row, z); }   // rows 8 wi .. 8 wi + 7 of the index; called by a warp
    DI void tiles(int wi, int row, const Qry& z) const {
        const auto &q = z.q; const auto &hw = z.hw;
        const int lane = threadIdx.x & 31, pos = lane & 7, rg = lane >> 3;
        const int cur = (int)p.ctl->pos[row];
        int t0 = wi * rpw / 4, off = 0;                  // off: tiles of other cards before this one
        if constexpr (SP) { if (cur < p.topk) return; const int g = at_pos<SP>(p.turn, wi * rpw) / 4; off = g - t0, t0 = g; }
        float out[2] = {0.f, 0.f};
        if (t0 * 4 > cur) return;
#pragma unroll
        for (int tt = 0; tt < rpw / 4; tt++) {
            const int t = t0 + tt;
            if (t * 4 > cur) break;
            const char* tp = p.k + (size_t)at_row<SP>(p.pg, (int)p.ctl->seq[row], (t - off) * 4, p.pg.ix) * KvF<RAW>::ixb;
            float v[16], sc;
            if (RAW) {
                const uint4 a = ldcs(tp + rg * 256 + pos * 32), b = ldcs(tp + rg * 256 + pos * 32 + 16);
                const unsigned w[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
                for (int i = 0; i < 16; i++) v[i] = (i & 1) ? hi(w[i >> 1]) : lo(w[i >> 1]);
                sc = 1.f;
            } else {
                const uint4 a = ldcs(tp + rg * 128 + pos * 16);
                const unsigned w[4] = {a.x, a.y, a.z, a.w};
#pragma unroll
                for (int i = 0; i < 16; i++) v[i] = dec8(w[i >> 2], i & 3);
                sc = KvF<RAW>::sc(__ldcs((const unsigned*)(tp + 512) + rg));
            }
            const int s0 = MR ? (int)p.ctl->seg[row] : row, old = cur - (row - s0);   // the first position that is not in memory yet
            if (MR && t >= old >> 2) {
                const int z = t * 4 + rg, j = z < old || z > cur ? row : s0 + z - old;
                float k[16];
                const float s = index_key<8, 16>(p.db + j * DBS, p.iw, p.ib, pos * 16, !RAW, k);
                if (z >= old && z <= cur) {           // its own key is rounded as alone, the others as they go to memory
                    const float g = s * 24576.f, is = s > 0.f ? 1.f / s : 0.f;
#pragma unroll
                    for (int i = 0; i < 16; i++) v[i] = RAW ? (j == row ? k[i] : lo(f2b(k[i]))) : j == row ? fpe(k[i], g) : dec8(enc8(k[i] * is), 0);
                    sc = RAW ? 1.f : j == row ? 0x1p-60f : KvF<RAW>::sc(__float_as_uint(s) >> 23);
                }
            } else if (t == cur >> 2) {   // the row being added in the next launch
                float k[16];
                const float s = index_key<8, 16>(p.db + row * DBS, p.iw, p.ib, pos * 16, !RAW, k);
                if (rg == (cur & 3)) {
                    const float g = s * 24576.f;
#pragma unroll
                    for (int i = 0; i < 16; i++) v[i] = RAW ? k[i] : fpe(k[i], g);
                    sc = RAW ? 1.f : 0x1p-60f;
                }
            }
            float s = 0.f;
#pragma unroll
            for (int h = 0; h < 4; h++) {
                float d[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
                for (int i = 0; i < 16; i++) d[i & 3] = fmaf(v[i], q[h][i], d[i & 3]);
                s += hw[h] * fmaxf(0.f, wsum((d[0] + d[1]) + (d[2] + d[3]), 8) * sc);
            }
            if (pos == 0 && t * 4 + rg <= cur) p.sc[row * p.cap + (LOC ? t - off : t) * 4 + rg] = s;
            out[tt] = s;
        }
        if constexpr (SP && !LOC) {                              // 8 scores in three words, by lanes 0 .. 2
            unsigned a[3];
#pragma unroll
            for (int j = 0; j < 3; j++) { const int i = min(lane * 3 + j, 7); const float x = __shfl_sync(0xffffffffu, out[0], (i & 3) * 8), y = __shfl_sync(0xffffffffu, out[1], (i & 3) * 8); a[j] = __float_as_uint(i < 4 ? x : y); }
            if (lane < 3)
#pragma unroll
                for (int k = 0; k < NG - 1; k++) stw(p.wr[k] + row * p.rstr + (size_t)(wi * 3 + lane) * 16, a[0], a[1], a[2], p.cnt[row] * 256u + (unsigned)p.idx + 1u);
        }
    }
};
// Scan for all rows of a step: the warps of nblk blocks deal out the positions that each row really has, so a long conversation costs the short ones nothing
template <bool RAW, int SP = 0, bool LOC = false> struct ScanW {
    std::conditional_t<SP != 0, ScanSP, ScanP> p; int nr, nblk, ch = 1;   // ch: units that a warp takes at a time
    static constexpr int RU = MAXR;
    DI void run(int blk, int, u64*) const {
        auto units = [&](int r) { return Scan<RAW, true, SP, LOC>{p}.units(r); };
        const Scan<RAW, true, SP, LOC> s{p};
        int at = 0, row = 0, n = units(0), had = -1;   // the row of piece i, its first piece and its units; the row whose query is here
        typename Scan<RAW, true, SP, LOC>::Qry z;
        for (int i = blk * (blockDim.x >> 5) + (threadIdx.x >> 5);; i += nblk * (blockDim.x >> 5)) {
            while (row < nr && i >= at + (n + ch - 1) / ch) { at += (n + ch - 1) / ch, row++; if (row < nr) n = units(row); }
            if (row >= nr) return;
            for (int u = (i - at) * ch, e = min(u + ch, n); u < e; u++) {
                if (!s.there(u, row)) break;
                if (had != row) s.query(row, z), had = row;   // rounding the query costs more than the 8 products behind it
                s.tiles(u, row, z);
            }
        }
    }
};
// Top `topk` rows of the index, ties to the lowest position, in position order. Keys are the scores as 24-bit fixed point
// over their range; three rounds of 256 bins find the last key taken and how many rows with that key fit. A block covers
// 4,096 positions; several blocks merge their ranges, histograms and counts in global memory.
// M = 1: of the rows that this card holds, by place (scores of Scan with LOC); M = 2: of the candidates of all cards (Cand), with words of the scratch of its own
struct SelP { const float* sc; int* ids; unsigned* g; const Ctl* ctl; int cap, nb, topk, layer; const unsigned* cnt; int turn = 0; };
constexpr int SEL_NB = 256;        // blocks at most: 1M positions
constexpr int SEL_G = 8192;        // words of scratch per row, two uses. SelectG: SG_OWN .. SG_REC (attention_topk.cuh). Select: [0, 1024) round totals, then per-block records; from 3072 on the same for M = 2: 768 and two records
#ifdef M5_SELCHK
#define M5_CHK 1
#else
#define M5_CHK 0
#endif
constexpr int SEL_LO = 4000;       // words of that scratch: the lowest score of this card's rows, of all cards
constexpr int CANDS = 8192;        // places for the candidates of a row: two blocks of the selection
static_assert(NG * KSEL <= CANDS && CANDS % 4096 == 0, "the best rows of every card");
template <int SP> DI int cand_n(int turn, int n, int topk) { return n > topk ? min(at_held<SP>(turn, n), topk) : 0; }   // candidates of a card for a row of n positions
template <int M = 0, int SP = 1> struct SelectT {
    SelP p;
    // all nb blocks of the row have stored a word with the step's tag in column c of their record (record: 8 words); wa, wb: words 1
    // and 2 of every record. A thread per block, so the round trips run side by side
    DI void meet(int nb, unsigned* rec, int blk, int c, unsigned tag, unsigned* wa = nullptr, unsigned* wb = nullptr) const {
        __threadfence();
        __syncthreads();
        if (threadIdx.x == 0) *(volatile unsigned*)(rec + blk * 8 + c) = tag;
        const u64 t0 = gtimer();
        unsigned it = 0;
        for (int b = threadIdx.x; b < nb; b += blockDim.x) {
            while (ldv(rec + b * 8 + c) != tag)
                if ((++it & 4095u) == 0 && gtimer() - t0 > WAIT_NS) __trap();
            if (wa) wa[b] = ldv(rec + b * 8 + 1), wb[b] = ldv(rec + b * 8 + 2);
        }
        __syncthreads();
        asm volatile("" ::: "memory");
    }
    DI void run(int blk, int row, u64*) const {
        __shared__ int hist[256];
        __shared__ float mx[16], mn[16];
        __shared__ int cnt[20];
        __shared__ unsigned wa[SEL_NB], wb[SEL_NB];
        const int t = threadIdx.x, T = blockDim.x, nw = T >> 5, per = 4096 / T, lane = t & 31, warp = t >> 5;
        int n = (int)p.ctl->pos[row] + 1;
        const int base = blk * 4096;
        int* ids = p.ids + row * KSEL;
        if constexpr (M == 1) { if (n <= p.topk) return; n = at_held<SP>(p.turn, n); }
        if constexpr (M == 2) if (n > p.topk) { int s = 0; for (int g = 0; g < NG; g++) s += cand_n<SP>(g, n, p.topk); n = s; }
        if (M == 1 && n <= p.topk && t == 0 && blk == 0) p.g[row * SEL_G + SEL_LO] = __float_as_uint(1e30f);
        if (n <= p.topk) {   // everything is selected
            for (int i = t; i < n && blk == 0; i += T) ids[i] = i;
            return;
        }
        const float* sc = p.sc + row * p.cap;
        unsigned *tot = p.g + row * SEL_G + (M == 2 ? 3072 : 0), *rec = tot + (M == 2 ? 768 : 1024);
        const unsigned tag = p.cnt[row] * 64u + (unsigned)p.layer;   // the layers of a step share the scratch
        const int nb = min(p.nb, (n + 4095) / 4096);   // the blocks that this row has positions for
        if (blk >= nb) return;
        const bool multi = nb > 1;
        float v[32];
        float hi_ = -1e30f, lo_ = 1e30f;
#pragma unroll
        for (int i = 0; i < 32; i += 4) {
            const float4 a = i < per ? *(const float4*)(sc + base + t * per + i) : make_float4(0.f, 0.f, 0.f, 0.f);
            v[i] = a.x, v[i + 1] = a.y, v[i + 2] = a.z, v[i + 3] = a.w;
        }
        const int mine = min(per, max(0, n - base - t * per));   // valid rows of this thread
#pragma unroll
        for (int i = 0; i < 32; i++) if (i < mine) hi_ = fmaxf(hi_, v[i]), lo_ = fminf(lo_, v[i]);
        hi_ = wmax(hi_), lo_ = -wmax(-lo_);
        if (lane == 0) mx[warp] = hi_, mn[warp] = lo_;
        __syncthreads();
        for (int k = 0; k < nw; k++) hi_ = fmaxf(hi_, mx[k]), lo_ = fminf(lo_, mn[k]);
        if (multi) {
            if (t == 0) rec[blk * 8 + 1] = __float_as_uint(hi_), rec[blk * 8 + 2] = __float_as_uint(lo_);
            meet(nb, rec, blk, 0, tag, wa, wb);
            for (int b = 0; b < nb; b++) hi_ = fmaxf(hi_, __uint_as_float(wa[b])), lo_ = fminf(lo_, __uint_as_float(wb[b]));
        }
        if constexpr (M == 1) if (t == 0 && blk == 0) p.g[row * SEL_G + SEL_LO] = __float_as_uint(lo_);   // the lowest score of all travels too: the keys are the same as from all scores
        if constexpr (M == 2) lo_ = fminf(lo_, __uint_as_float(p.g[row * SEL_G + SEL_LO + 1]));
        const float f = hi_ > lo_ ? 16777215.f / (hi_ - lo_) : 0.f;
        unsigned key[32];
#pragma unroll
        for (int i = 0; i < 32; i++) key[i] = i < mine ? min((unsigned)((v[i] - lo_) * f), 0xffffffu) : 0xffffffffu;
        unsigned pre = 0;            // digits found so far
        int need = p.topk;           // rows still to take among the keys that share them
        for (int rd = 0; rd < 3; rd++) {
            const int sh = 16 - 8 * rd;
            for (int k = t; k < 256; k += T) hist[k] = 0;
            __syncthreads();
#pragma unroll
            for (int i = 0; i < 32; i++)
                if ((key[i] >> (sh + 8)) == pre) atomicAdd(&hist[(key[i] >> sh) & 255u], 1);
            __syncthreads();
            if (multi) {             // the totals start at zero: block 0 cleared them at the end of the MQA layer before this one
                unsigned* g = tot + rd * 256;
                for (int k = t; k < 256; k += T) if (hist[k]) atomicAdd(g + k, (unsigned)hist[k]);
                meet(nb, rec, blk, 3 + rd, tag);
                for (int k = t; k < 256; k += T) hist[k] = (int)ldv(g + k);
                __syncthreads();
            }
            if (warp == 0) {   // from the top bin down: lane l covers bins 255 - 8l - k
                int c = 0, fb = -1, left = 0;
                int h[8];
#pragma unroll
                for (int k = 0; k < 8; k++) h[k] = hist[255 - 8 * lane - k], c += h[k];
                int ex = c;
#pragma unroll
                for (int o = 1; o < 32; o <<= 1) { const int z = __shfl_up_sync(0xffffffffu, ex, o); if (lane >= o) ex += z; }
                ex -= c;
#pragma unroll
                for (int k = 0; k < 8; k++) { if (ex < need && ex + h[k] >= need) fb = 255 - 8 * lane - k, left = need - ex; ex += h[k]; }
                if (fb >= 0) cnt[16] = fb, cnt[17] = left;
            }
            __syncthreads();
            pre = pre << 8 | (unsigned)cnt[16], need = cnt[17];
            __syncthreads();
        }
        // keys above `pre` are all taken, keys equal to it by position until `need` are
        int c = 0, e = 0;
#pragma unroll
        for (int i = 0; i < 32; i++) if (i < mine) c += key[i] > pre, e += key[i] == pre;
        int xc = c, xe = e;   // prefix inside the warp
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int z = __shfl_up_sync(0xffffffffu, xc, o), y = __shfl_up_sync(0xffffffffu, xe, o);
            if (lane >= o) xc += z, xe += y;
        }
        if (lane == 31) cnt[warp] = xc, hist[warp] = xe;
        __syncthreads();
        xc -= c, xe -= e;
        int ac = 0, ae = 0;
        for (int k = 0; k < nw; k++) { if (k < warp) xc += cnt[k], xe += hist[k]; ac += cnt[k], ae += hist[k]; }
        if (multi) {
            if (t == 0) rec[blk * 8 + 1] = (unsigned)ac, rec[blk * 8 + 2] = (unsigned)ae;
            meet(nb, rec, blk, 6, tag, wa, wb);
            for (int b = 0; b < blk; b++) xc += (int)wa[b], xe += (int)wb[b];
            // every block has read the totals: clear them for the next MQA layer, which shares them in this very step
            if (blk == 0) for (int k = t; k < 768; k += T) tot[k] = 0;
        }
#pragma unroll 4
        for (int i = 0; i < 32; i++)
            if (i < mine) {
                const bool eq = key[i] == pre, in = key[i] > pre || (eq && xe < need);
                if (in) ids[xc + min(xe, need)] = base + t * per + i;
                xc += key[i] > pre, xe += eq;
            }
    }
};
using Select = SelectT<>;
