// Sparse MQA, split K/V cache: the scan of the index on tensor cores and the selection by a cutoff that the cards agree on. Piece of kernels.cuh.
//   IndexPut: the index keys of the step's rows into memory, before the scan: it reads every key from there. ScanT: one walk over a conversation's keys for all its rows in the step.
//   SelectG: histograms of the cards' scores are added up over the cards, round by round, until the last row taken is known; every card then lists its own rows of the selection. The scan
//   counts and sends the first round, in bins around the cutoff of the conversation's last step (SgP::hint): that only makes rounds fewer, never another selection.
// - A score is sc(key) * sum over 4 heads of w_h relu(q_h . k): the products of FP8 keys and FP8 queries on fp16 tensor cores, sums in fp32 in the order of the mma. It depends on nothing but
//   the key and the row's own query: not on the other rows of the step, not on their number, and one-row steps run the same kernel.
// - The selection takes the 2,048 best scores of all cards, ties to the lowest position. Same rows for any split of the positions.
struct IndexPutP { char* ik; const float* db; const bf16 *iw, *ib; const Ctl* ctl; Pages pg; int turn; };
template <int SP> struct IndexPut {                        // one block, its first warp
    IndexPutP p;
    DI void run(int, int row, u64*) const {
        const int t = threadIdx.x, pos = (int)p.ctl->pos[row];
        if (t >= 32 || at_turn<SP>(pos) != p.turn) return;
        const int pl = at_place<SP>(pos);
        char* ix = p.ik + (size_t)at_row<SP>(p.pg, (int)p.ctl->seq[row], pl & ~3, p.pg.ix) * KvF<false>::ixb;
        float v[4];
        const float s = index_key<32, 4>(p.db + row * DBS, p.iw, p.ib, t * 4, 1, v), is = s > 0.f ? 1.f / s : 0.f;
        *(unsigned*)(ix + (pl & 3) * 128 + t * 4) = enc8(v[0] * is) | enc8(v[1] * is) << 8 | enc8(v[2] * is) << 16 | enc8(v[3] * is) << 24;
        if (t == 0) ((unsigned*)(ix + 512))[pl & 3] = __float_as_uint(s) >> 23;
    }
};
constexpr int SG_RD = 8, SG_W = 128;                       // rounds at most: keys 16, 24, 16, 8, 0; positions 12, 4, 0. Words of a round, two counts each
constexpr int SG_OWN = 0, SG_SUM = SG_RD * SG_W * 4, SG_LO = SG_SUM + SG_RD * SG_W * 2, SG_REC = SG_LO + 32;   // words of the row's scratch (SEL_G): the card's words for its own blocks, sums by round (64 bits), first bin, {tag, rows} by block
struct SgP { const Ctl* ctl; const unsigned* cnt; unsigned *g, *hint; char* wr[NG - 1]; const char* rd[NG - 1]; u64 rstr; int topk, turn, idx; };   // hint: [sequence][64] key of the last cutoff by block; the same on every card
DI unsigned sg_key(float v) { const unsigned b = __float_as_uint(v + 0.f); return b ^ ((unsigned)((int)b >> 31) | 0x80000000u); }   // the bits of a score in an order that unsigned numbers have; + 0: -0 is 0
DI unsigned sg_tag(const SgP& p, int row) { return p.cnt[row] * 256u + (unsigned)p.idx + 1u; }
// Two counts of a block into the card's, for word w of a round. A sum carries the number of blocks that have added to it (bits 48 up), so the last of nb has the card's counts in hand and sends
// them to every card: no fence, no counter of arrivals, no read of the sums. Every block adds to every word of a round, zero or not. The sums of a round are used again in a later launch only
DI void sg_add(const SgP& p, int row, int rd, int w, int c0, int c1, int nb, unsigned tag) {
    unsigned* const g = p.g + row * SEL_G;
    u64* const s = (u64*)(g + SG_SUM) + rd * SG_W + w;
    const u64 a = (u64)(unsigned)c0 | (u64)(unsigned)c1 << 24 | 1ull << 48, v = atomicAdd(s, a) + a;
    if ((int)(v >> 48) != nb) return;
    *(volatile u64*)s = 0;
    const unsigned x = (unsigned)v, y = (unsigned)(v >> 32) & 0xffffu;
#pragma unroll
    for (int k = 0; k < NG - 1; k++) stw(p.wr[k] + row * p.rstr + (size_t)(rd * SG_W + w) * 16, x, y, 0u, tag);
    stw(g + SG_OWN + (rd * SG_W + w) * 4, x, y, 0u, tag);
}
struct ScanTP { const char* k; const float *q, *db; const Ctl* ctl; float* sc; Pages pg; int cap, topk, turn, nr, nblk; SgP g; };
// RM: rows that the shared memory has room for. A warp takes 16 keys (4 tiles) at a time. Fragments: lane = 4 g + t holds of key g and key g + 8 the values 32 t .. 32 t + 31, of query column g the
// same values, so that a lane loads whole 16-byte words; two rows of the conversation are the 8 columns of an mma
template <int SP, int RM> struct ScanT {
    ScanTP p;
    static constexpr int RU = MAXR;
    static constexpr bool COUNT = RM <= 8;                 // round 0 of the selection is counted here; for more rows a block has not the shared memory (48 KB at most)
    DI void run(int blk, int, u64*) const {
        __shared__ unsigned qf[RM][16][16];                // [row][word][head * 4 + t]
        __shared__ float wh[RM][4];
        __shared__ int hist[COUNT ? RM : 1][256];
        __shared__ unsigned from[RM];                      // its first bin; keys below are not counted
        __shared__ int in[RM];                             // rows of the card up to the row's position, 0: no selection
        __shared__ unsigned tg[RM];
        const int W = blockDim.x >> 5, warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
        for (int r = 2 * warp; r < p.nr; r += 2 * W) {
            const int row = r + (g >> 2), h = g & 3, from = min(row, p.nr - 1);
            float v[32], m = 0.f;
#pragma unroll
            for (int i = 0; i < 8; i++) { const float4 y = ((const float4*)(p.q + from * YS + h * 128))[t * 8 + i]; v[4 * i] = y.x, v[4 * i + 1] = y.y, v[4 * i + 2] = y.z, v[4 * i + 3] = y.w; }
#pragma unroll
            for (int i = 0; i < 32; i++) m = fmaxf(m, fabsf(v[i]));
            const float s = fp8_scale(wmax(m, 4)), gr = s * 24576.f, is = s > 0.f ? 1.f / s : 0.f;
            if (row >= p.nr) continue;
#pragma unroll
            for (int j = 0; j < 16; j++) {                 // word j: values 4 (j / 2) + j % 2 and the one two behind it
                const int i = j / 2 * 4 + j % 2;
                const __half2 z = __floats2half2_rn(fpe(v[i], gr) * is, fpe(v[i + 2], gr) * is);
                qf[row][j][lane & 15] = *(const unsigned*)&z;
            }
            if (t == 0) wh[row][h] = p.db[row * DBS + 128 + h] * 0.04419417382415922f * s * 256.f;   // 256: keys as fp16 are the values times 2^-8
        }
        if (COUNT) for (int i = threadIdx.x; i < p.nr * 256; i += blockDim.x) hist[i >> 8][i & 255] = 0;
        for (int r = threadIdx.x; r < p.nr; r += blockDim.x) {
            const int n = (int)p.ctl->pos[r] + 1;
            const unsigned h = p.g.hint[p.ctl->seq[r] * 64 + (p.g.idx & 63)];
            const unsigned lo = (min(max(h, 96u << 16), 0xff000000u) - (96u << 16)) >> 16 << 16;   // 96 bins of 1/128 octave below the last cutoff, 160 above
            from[r] = lo, in[r] = n > p.topk ? at_held<SP>(p.turn, n) : 0, tg[r] = sg_tag(p.g, r);
            if (blk == 0) p.g.g[r * SEL_G + SG_LO] = lo;
        }
        __syncthreads();
        auto rows = [&](int r0) { int m = 1; while (r0 + m < p.nr && p.ctl->seg[r0 + m] == (unsigned)r0) m++; return m; };
        auto units = [&](int r0, int m) { const int n = (int)p.ctl->pos[r0 + m - 1] + 1; return n > p.topk ? (at_held<SP>(p.turn, n) + 15) / 16 : 0; };
        int at = 0, r0 = 0, m = rows(0), n = units(0, m), seq = (int)p.ctl->seq[0];
        for (int i = blk * W + warp;; i += p.nblk * W) {
            while (r0 < p.nr && i >= at + n) { at += n, r0 += m; if (r0 < p.nr) m = rows(r0), n = units(r0, m), seq = (int)p.ctl->seq[r0]; }
            if (r0 >= p.nr) break;
            const int pl = (i - at) * 16;
            const char* tp = p.k + (size_t)at_row<SP>(p.pg, seq, pl, p.pg.ix) * KvF<false>::ixb;
            unsigned a[16][2];
            float sc[2];
#pragma unroll
            for (int e = 0; e < 2; e++) {
                const int z = g + 8 * e;
                const char* kp = tp + (z >> 2) * 528 + (z & 3) * 128 + t * 32;
                const uint4 x = ldcs(kp), y = ldcs(kp + 16);
                const unsigned c[8] = {x.x, x.y, x.z, x.w, y.x, y.y, y.z, y.w};
#pragma unroll
                for (int j = 0; j < 8; j++) a[2 * j][e] = ((c[j] << 8) & 0x80008000u) | ((c[j] << 7) & 0x3f803f80u), a[2 * j + 1][e] = (c[j] & 0x80008000u) | ((c[j] >> 1) & 0x3f803f80u);
                sc[e] = e8(__ldcs((const unsigned*)(tp + (z >> 2) * 528 + 512) + (z & 3)) & 255u, 0);
            }
            for (int r = r0; r < r0 + m; r += 2) {
                const int row = min(r + (g >> 2), r0 + m - 1), mine = r + (t >> 1);
                float c[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
                for (int j = 0; j < 8; j++) mma(c, {a[2 * j][0], a[2 * j][1], a[2 * j + 1][0], a[2 * j + 1][1]}, qf[row][2 * j][lane & 15], qf[row][2 * j + 1][lane & 15]);
                const float *w = wh[min(mine, r0 + m - 1)] + (t & 1) * 2, w0 = w[0], w1 = w[1];
                float x = fmaxf(c[0], 0.f) * w0 + fmaxf(c[1], 0.f) * w1, y = fmaxf(c[2], 0.f) * w0 + fmaxf(c[3], 0.f) * w1;
                x = (x + __shfl_xor_sync(0xffffffffu, x, 1)) * sc[0], y = (y + __shfl_xor_sync(0xffffffffu, y, 1)) * sc[1];
                if (!(t & 1) && mine < r0 + m) {
                    float* o = p.sc + (size_t)mine * p.cap + pl + g;
                    o[0] = x, o[8] = y;
                    if (!COUNT) continue;
                    const unsigned ux = sg_key(x), uy = sg_key(y), lo = from[mine];
                    if (ux >= lo && pl + g < in[mine]) atomicAdd(&hist[mine][min((ux - lo) >> 16, 255u)], 1);
                    if (uy >= lo && pl + g + 8 < in[mine]) atomicAdd(&hist[mine][min((uy - lo) >> 16, 255u)], 1);
                }
            }
        }
        if (!COUNT) return;
        __syncthreads();
        for (int i = threadIdx.x; i < p.nr * SG_W; i += blockDim.x) sg_add(p.g, i / SG_W, 0, i % SG_W, hist[i / SG_W][i % SG_W * 2], hist[i / SG_W][i % SG_W * 2 + 1], p.nblk, tg[i / SG_W]);
    }
};
// The cutoff. A round splits the keys in question into 256 bins; who completes a count of the card sends it to all cards; every block adds up the three and finds the bin with the
// last row taken. It ends when that bin is taken whole; rows of one key are told apart by position. All blocks of a row (4,096 of the card's rows each) have to be on the card at once
struct SelectGP { SgP g; const float* sc; int *own, *nown, *sel; Pages pg; int cap; bool counted; };   // counted: ScanT has sent round 0
template <int SP> struct SelectG {
    SelectGP p;
    static constexpr u64 bytes = SG_RD * SG_W * 16;          // of the receive buffer, per row and peer
    static int blocks(int held) { return (held + 4095) / 4096; }
    DI void run(int blk, int row, u64* pr) const {
        __shared__ int hist[256], in[NG][256];
        __shared__ int dec[3], ws[4];
        const Ctl* ctl = p.g.ctl;
        const int t = threadIdx.x, lane = t & 31, warp = t >> 5, base = blk * 4096 + t * 32, topk = p.g.topk;
        if (t >= 128) return;
        unsigned* const g = p.g.g + row * SEL_G;
        // everything it needs first in one trip, asked for before anything is known about it: beside the experts' w1 a trip takes 2 us and more
        const int n = (int)ldv(ctl->pos + row) + 1, seq = (int)ldv(ctl->seq + row);
        const unsigned cn = ldv(p.g.cnt + row), lo0 = ldv(g + SG_LO);
        uint4 sc_[8], wd[NG];
#pragma unroll
        for (int i = 0; i < 8; i++) sc_[i] = ldw(p.sc + (size_t)row * p.cap + base + 4 * i);
        auto at = [&](int c, int rd) { return c ? p.g.rd[c - 1] + row * p.g.rstr + (size_t)(rd * SG_W + t) * 16 : (const char*)(g + SG_OWN + (rd * SG_W + t) * 4); };
#pragma unroll
        for (int c = 0; c < NG; c++) wd[c] = ldw(at(c, 0));
        const int held = at_held<SP>(p.g.turn, n);
        int *own = p.own + row * KSEL, *sel = p.sel + row * KSEL;
        if (n <= topk) {                                   // everything is selected
            if (blk) return;
            for (int i = t; i < held; i += 128) own[i] = at_row<SP>(p.pg, seq, i, p.pg.kv), sel[i] = at_pos<SP>(p.g.turn, i);
            if (t == 0) p.nown[row] = held;
            return;
        }
        const int nb = (held + 4095) / 4096, mine = min(32, max(0, held - base));
        if (blk >= nb) return;
        const unsigned tag = cn * 256u + (unsigned)p.g.idx + 1u;   // sg_tag
        const int first = min(base, (held - 1) & ~31), pos0 = at_pos<SP>(p.g.turn, first);   // 32 places lie side by side: a block of the split
        const int r0 = at_row<SP>(p.pg, seq, first, p.pg.kv);   // for the lists at the end
        unsigned u[32];
#pragma unroll
        for (int i = 0; i < 8; i++) {                      // places at and above `mine` are never looked at
            const uint4 a = sc_[i];
            u[4 * i] = sg_key(__uint_as_float(a.x)), u[4 * i + 1] = sg_key(__uint_as_float(a.y)), u[4 * i + 2] = sg_key(__uint_as_float(a.z)), u[4 * i + 3] = sg_key(__uint_as_float(a.w));
        }
        // keys a .. b are in question, bins of 1 << sh from lo on; what lies outside the first round's bins is in its end bins, the lowest of them without its count
        unsigned lo = lo0, a = 0, b = 0xffffffffu;
        int sh = 16, need = topk, cut = -1;                // taken: keys above a, or a itself up to position cut
        bool ties = false;
        for (int rd = 0;; rd++) {
            if (rd || !p.counted) {
                for (int k = t; k < 256; k += 128) hist[k] = 0;
                __syncthreads();
#pragma unroll
                for (int i = 0; i < 32; i++) {
                    if (i >= mine) continue;
                    if (ties) { const int d = (pos0 + i - cut) >> sh; if (u[i] == a && pos0 + i >= cut && d < 256) atomicAdd(&hist[255 - d], 1); }
                    else if (!rd) { if (u[i] >= lo) atomicAdd(&hist[min((u[i] - lo) >> sh, 255u)], 1); }
                    else if (u[i] >= a && u[i] <= b) atomicAdd(&hist[(u[i] - lo) >> sh], 1);
                }
                __syncthreads();
                sg_add(p.g, row, rd, t, hist[2 * t], hist[2 * t + 1], nb, tag);
#pragma unroll
                for (int c = 0; c < NG; c++) wd[c] = ldw(at(c, rd));
            }
            {                                              // the words of all cards, all on their way at once
                const u64 t0 = gtimer();
                for (unsigned it = 1;; it++) {
                    bool ok = true;
#pragma unroll
                    for (int c = 0; c < NG; c++) if (wd[c].w != tag) ok = false, wd[c] = ldw(at(c, rd));
                    if (ok) break;
                    if ((it & 4095u) == 0 && gtimer() - t0 > WAIT_NS) __trap();
                }
#pragma unroll
                for (int c = 0; c < NG; c++) in[c][2 * t] = wd[c].x & 0xffffffu, in[c][2 * t + 1] = wd[c].x >> 24 | (wd[c].y & 0xffffu) << 8;
            }
            __syncthreads();
            if (warp == 0) {                               // from the top bin down: lane l covers bins 255 - 8l - k
                int h[8], c = 0;
#pragma unroll
                for (int k = 0; k < 8; k++) {
                    h[k] = 0;
#pragma unroll
                    for (int e = 0; e < NG; e++) h[k] += in[e][255 - 8 * lane - k];
                    c += h[k];
                }
                int ex = c;
#pragma unroll
                for (int o = 1; o < 32; o <<= 1) { const int z = __shfl_up_sync(0xffffffffu, ex, o); if (lane >= o) ex += z; }
                ex -= c;
#pragma unroll
                for (int k = 0; k < 8; k++) {
                    if (rd == 0 && lane == 31 && k == 7) h[k] = n - ex;
                    if (ex < need && ex + h[k] >= need) dec[0] = 255 - 8 * lane - k, dec[1] = need - ex, dec[2] = h[k];
                    ex += h[k];
                }
            }
            __syncthreads();
            if (!rd) PMARK(pr, 2);
            const int bin = dec[0];
            const bool all = dec[1] == dec[2];             // the bin is taken whole
            need = dec[1];
            __syncthreads();
            if (ties) {
                cut += (255 - bin) << sh;
                if (all) { cut += (1 << sh) - 1; break; }
                sh = sh == 12 ? 4 : 0;
                continue;
            }
            const unsigned from = lo + ((unsigned)bin << sh), to = from + ((1u << sh) - 1u);
            const bool low = rd == 0 && bin == 0, high = rd == 0 && bin == 255;
            if (!low) a = max(a, from);
            if (!high) b = min(b, to);
            if (all) { a--; break; }
            if (a == b) { ties = true, sh = 12, cut = 0; continue; }
            if (low || high) lo = 0, sh = 24;
            else lo = from, sh = max(sh - 8, 0);
        }
        PMARK(pr, 4);
        if (blk == 0 && t == 0 && ctl->seg[row] == (unsigned)row) p.g.hint[seq * 64 + (p.g.idx & 63)] = a;   // one row of a conversation: the same on every card
        unsigned in_ = 0;
#pragma unroll
        for (int i = 0; i < 32; i++) if (i < mine && (u[i] > a || (u[i] == a && pos0 + i <= cut))) in_ |= 1u << i;
        const int c = __popc(in_);
        int x = c;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) { const int z = __shfl_up_sync(0xffffffffu, x, o); if (lane >= o) x += z; }
        if (lane == 31) ws[warp] = x;
        __syncthreads();
        x -= c;
        for (int k = 0; k < warp; k++) x += ws[k];
        u64* rec = (u64*)(g + SG_REC);
        const int sum = ws[0] + ws[1] + ws[2] + ws[3];
        if (t == 0) *(volatile u64*)(rec + blk) = (u64)tag << 32 | (unsigned)sum;
        int before = 0;
        const u64 t0 = gtimer();
        unsigned it = 0;
        for (int k = t; k < blk; k += 128) {
            u64 w;
            while ((unsigned)((w = *(volatile u64*)(rec + k)) >> 32) != tag) if ((++it & 4095u) == 0 && gtimer() - t0 > WAIT_NS) __trap();
            before += (int)(unsigned)w;
        }
        before = wsum_i(before);
        if (t == 0) dec[0] = 0;
        __syncthreads();
        if (lane == 0) atomicAdd(&dec[0], before);
        __syncthreads();
        x += dec[0];
        if (blk == nb - 1 && t == 0) p.nown[row] = dec[0] + sum;
        for (unsigned m = in_; m; m &= m - 1, x++) { const int i = __ffs(m) - 1; own[x] = r0 + i, sel[x] = pos0 + i; }
    }
    DI static int wsum_i(int v) {
#pragma unroll
        for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        return v;
    }
};
