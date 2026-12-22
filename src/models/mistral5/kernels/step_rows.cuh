// Jobs that only a step with several rows has. Piece of kernels.cuh.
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
    static constexpr int RU = MAXR;
    DI void run(int, int, u64*) const {
        constexpr int N = (TOPK * MAXR + 15) / 16 * 16;
        struct Sm { uint4 key[N / 4], srt[N / 4]; int at[N + 1], hs; };   // at: the place where entry u starts
        static_assert(sizeof(Sm) <= POOL);
        Sm& sm = *(Sm*)shared_pool<POOL>();
        uint4 *key_ = sm.key, *srt_ = sm.srt;
        int *at = sm.at, &hs = sm.hs;
        unsigned *key = (unsigned*)key_, *srt = (unsigned*)srt_;
        const int n = nr * TOPK, t = threadIdx.x, T = blockDim.x, n4 = (n + 3) / 4;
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
        for (int u = t; u < n; u += T) {
            if (u >= all) { un->id[u] = -1; continue; }
            const int f = at[u], e = at[u + 1];
            un->id[u] = (int)(srt[f] >> 16);
#pragma unroll
            for (int k = 0; k < 8; k++) un->user[u][k] = f + k < e ? (int)(srt[f + k] & 0xffffu) : -1;
#pragma unroll
            for (int k = 0; k < 8; k++) if (f + k < e) un->ord[f + k] = (int)srt[f + k];   // row << 4 | slot, expert << 16
        }
    }
};
