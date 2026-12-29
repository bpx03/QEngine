// Jobs that only a step with several rows has. Piece of engine_cards.cuh.
// The first launch of a step that takes its rows from a table in host memory (a ring of 8 by step tag): rows and step tag, and all dependency counters back to
// zero, so that graphs for different numbers of rows can follow each other
struct RowsIn {
    Ctl* ctl; const RowTab* tab; unsigned* sig; int nsig, nr; bool smp = false;   // words, a multiple of 4; rows of the step; the rows have sampling parameters
    static constexpr int RU = MAXR;
    static int blocks(int words, int T) { return 1 + (words / 4 + 4 * T - 1) / (4 * T); }
    DI void run(int blk, int, u64*) const {
        if (blk == 0) {
            const int i = threadIdx.x;
            const unsigned step = ctl->step + 1;
            const RowTab& t = tab[step & 7u];
            __syncthreads();
            if (i == 0) ctl->step = step, ctl->base = step - 1;
            if (i < nr) ctl->cnt[i] += 1u;
            if (i < MAXR && t.n) ctl->pos[i] = t.pos[i], ctl->tok[i] = t.tok[i], ctl->seq[i] = t.seq[i], ctl->seg[i] = t.seg[i], ctl->keep[i] = t.keep[i], ctl->nforce[i] = 0, ctl->bad[i] = 0;
            if (i < MAXR) for (int g = 0; g < SPG; g++) ctl->rst[g][i] = ctl->st[g][t.n ? t.seq[i] : ctl->seq[i]];
            if (smp && i < nr) ctl->smp[i] = t.smp[i];
            return;
        }
#pragma unroll
        for (int k = 0; k < 4; k++) {
            const int i = (((blk - 1) * 4 + k) * blockDim.x + threadIdx.x) * 4;
            if (i < nsig) *(uint4*)(sig + i) = make_uint4(0, 0, 0, 0);
        }
    }
};
// The experts of all rows as one list in the order of their ids, after the Gathers: UnionL. One block
template <int POOL = 4096> struct UnionJ {   // POOL: shared_pool
    const int* ids; UnionL* un; int nr;
    KeepOf kp{};                                         // moe_keep.cuh: UnionL::id holds the numbers for w1, ord the experts
    M5_TAB_MEMBER                                        // tb (moe_tab.cuh): UnionL::id holds the places of w1, ord those of w2
    static constexpr int RU = MAXR;
    DI void run(int, int, u64*) const {
        constexpr int N = (TOPK * MAXR + 15) / 16 * 16;
        struct Sm { uint4 key[N / 4], srt[N / 4]; int at[N + 1], hs, od[KEEP ? 2 * KEEPS : 1]; };   // at: the place where entry u starts
        static_assert(sizeof(Sm) <= POOL);
        Sm& sm = *(Sm*)shared_pool<POOL>();
        uint4 *key_ = sm.key, *srt_ = sm.srt;
        int *at = sm.at, &hs = sm.hs;
        unsigned *key = (unsigned*)key_, *srt = (unsigned*)srt_;
        const int n = nr * TOPK, t = threadIdx.x, T = blockDim.x, n4 = (n + 3) / 4;
#ifdef M5_XTAB_ON
        if (tb.rec) for (int i = t; i < nr * (TOPK + 1); i += T) { unsigned tag; int* q = tab_rec(tb, i / (TOPK + 1), tag); const int k = i % (TOPK + 1); q[k] = k < TOPK ? ids[i / (TOPK + 1) * ISS + k] : (int)tag; }   // (word 11 of a row: at the job's end)
#endif
        for (int i = t; i < N; i += T) key[i] = i < n ? (unsigned)ids[i / TOPK * ISS + i % TOPK] << 16 | (unsigned)(i / TOPK) << 4 | (unsigned)(i % TOPK) : 0xffffffffu;
        __syncthreads();
        for (int i = t; i < n; i += T) {
            const unsigned k = key[i];
            int r = 0;
#pragma unroll 8
            for (int j = 0; j < n4; j++) { const uint4 z = key_[j]; r += (z.x < k) + (z.y < k) + (z.z < k) + (z.w < k); }
            srt[r] = k;
        }
        for (int i = t; i < N; i += T) if (i >= n) srt[i] = 0xffffffffu;
        __syncthreads();
        // an entry starts at every 8th user of an expert; lanes of 10 places each count the starts before them
        const int lane = t & 31;
        if (t < 32) {
            int on[N / 32], c = 0;
#pragma unroll
            for (int q = 0; q < N / 32; q++) {
                const int i = lane * (N / 32) + q;
                const unsigned e = srt[i] >> 16;
                int s = 0;
                while (i < n && s < i && (srt[i - s - 1] >> 16) == e) s++;   // users of the same expert before this one: few
                on[q] = i < n && (s & 7) == 0, c += on[q];
            }
            int x = c;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) { const int z = __shfl_up_sync(0xffffffffu, x, o); if (lane >= o) x += z; }
            if (lane == 31) hs = x;
            x -= c;
#pragma unroll
            for (int q = 0; q < N / 32; q++) if (on[q]) at[x++] = lane * (N / 32) + q;
        }
        __syncthreads();
        const int all = hs;
        if (t == 0) at[all] = n;
        __syncthreads();
        bool keep = false;
        if constexpr (KEEP) if ((keep = kp.k != nullptr)) {                  // key is free: the experts, then their numbers
            for (int u = t; u < all; u += T) key[u] = srt[at[u]] >> 16;
            __syncthreads();
            keep_pick(kp, (int*)key, sm.od, sm.od + KEEPS, all);
        }
        for (int u = t; u < n; u += T) {
            if (u >= all) { un->id[u] = -1; continue; }
            const int f = at[u], e = at[u + 1];
            unsigned both = 0u, mark = 0u;                // XTAB: the entry's places; a lane use (moe_tab.cuh): w1 from place 0, a slot, and nothing stored by the w2 job
#ifdef M5_XTAB_ON
            both = tab_both(tb.t, (int)(srt[f] >> 16));
            if (tb.lane && tb.xw && ((int)(both & 0xffffu) >= tb.h0 || (int)(both >> 16) >= tb.h0)) both = 0u, mark = (unsigned)XL_ORD;
#endif
            un->id[u] = XTAB ? (int)(both & 0xffffu) : keep ? (int)key[u] : (int)(srt[f] >> 16);
#pragma unroll
            for (int k = 0; k < 8; k++) un->user[u][k] = f + k < e ? (int)(srt[f + k] & 0xffffu) : -1;
#pragma unroll
            for (int k = 0; k < 8; k++) if (f + k < e) un->ord[f + k] = XTAB ? (int)((srt[f + k] & 0xffffu) | (both & 0xffff0000u) | mark) : (int)srt[f + k];   // row << 4 | slot, expert << 16
        }
#ifdef M5_XTAB_ON
        if (tb.xun && tb.xw) {                           // the exchange, steps of several rows (moe_tab.cuh XUN): the list's experts for the host, the count of entries with a half in no slot, the wait word
            int ms = 0;
            for (int u = t; u < all; u += T) {
                const int ex = (int)(srt[at[u]] >> 16);
                const unsigned both = tab_both(tb.t, ex);
                tb.xun[XUN0 + u] = ex, ms += (int)(both & 0xffffu) >= tb.h0 || (int)(both >> 16) >= tb.h0;
            }
            __syncthreads();
            if (t == 0) hs = 0;
            __syncthreads();
            if (ms) atomicAdd(&hs, ms);
            __threadfence_system();
            __syncthreads();
            if (t == 0) {
                const unsigned tag = *tb.step;
                tb.xw[9] = hs && tb.lane ? tag : 0u;      // the lane of a step: the sum of the ten waits for the second ready word; the w1 job for nothing
                *(volatile unsigned*)tb.xw = hs && !tb.lane ? tag : 0u;
                tb.xun[1] = all, tb.xun[2] = hs;
                __threadfence_system();
                tb.xun[0] = (int)tag;
                __threadfence_system();
            }
        }
        // Word 11 of every row's record (moe_lane_words.h): halves in no slot | the row's lane uses << 6 | the tag's low half << 16. LAST, behind the list's tag: the host takes a step for one
        // of several rows by that tag, and must not find a whole row's record before it
        if (tb.rec && tb.xw) {                        // (without the exchange for steps of several rows the host does not take such a step at all: no word 11)
            __syncthreads();
            for (int rw = t; rw < nr; rw += T) {
                unsigned tag; int* q = tab_rec(tb, rw, tag);
                unsigned cnt = 0u, mk = 0u;
                if (tb.xw) for (int j = 0; j < TOPK; j++) {
                    const unsigned both = tab_both(tb.t, ids[rw * ISS + j]);
                    const bool a = (int)(both & 0xffffu) >= tb.h0, b = (int)(both >> 16) >= tb.h0;
                    cnt += a + b, mk |= (unsigned)(tb.lane && (a || b)) << j;   // (steps of several rows: every use with a half at a home is the lane's; the count rule is for one row)
                }
                q[TOPK + 1] = (int)(cnt | mk << 6 | (tag & 0xffffu) << 16);
            }
        }
#endif
    }
};
