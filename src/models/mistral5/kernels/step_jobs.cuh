// Jobs of a launch: control block, dependencies inside a launch, profile marks, L2 prefetch. Piece of engine_cards.cuh.
// A job has run(blk, row, pr). Blocks are dispatched in index order and wait only on lower indices, so every block that
// is waited for is resident or done.
// - A trip to memory beside a job that reads weights takes 1 to 3 us: a job asks for what it needs from Ctl in one trip (ldv: the compiler does not move it), for its weights before it waits
//   (GemvP::wc, BfGR::wc), and for the page of a row's state through Ctl::rst.
// - A launch finds its code gone from the SMs (they keep about 64 KB, a launch has 60 to 190): a chain of jobs pays for it at every link [m5-cold-code].
struct Ctl : CtlHead {              // one per card, device memory
    int st[SPG][MAXR + 1];         // pages of a sequence's recurrent state, from the host (Impl::pages)
    int rst[SPG][MAXR];            // the same by row of the step, written by its first launch: a job gets to a row's state in two trips to memory instead of three
    unsigned cnt[MAXR];            // multi-row steps: the steps that a row took part in, for tags (exchange_ar.cuh)
    SmpRow smp[MAXR];              // steps with sampled rows: how each row gets its token
};
#ifdef M5_PROF
#define PMARK(pr, k) do { if ((pr) && threadIdx.x == 0) (pr)[k] = gtimer(); } while (0)
#else
#define PMARK(pr, k) do { } while (0)
#endif

// The counter c has reached `n` blocks per step (block-wide barrier; counters accumulate over the steps since base).
DI void wait_count(const unsigned* c, const Ctl* ctl, int n) {
    if (threadIdx.x == 0) {
        const unsigned want = (ctl->step - ctl->base) * (unsigned)n;
        const u64 t0 = gtimer();
        unsigned it = 0;
        while ((int)(ldv(c) - want) < 0)
            if ((++it & 4095u) == 0 && gtimer() - t0 > WAIT_NS) __trap();
    }
    __syncthreads();
    asm volatile("" ::: "memory");
}
// blocks of a job for R rows: n per row, or per RU rows for a job that works on several (its `row` is then the group)
template <class J> HD constexpr int row_unit() { if constexpr (requires { J::RU; }) return J::RU; else return 1; }
template <class J> HD constexpr int units(int rows) { return (rows + row_unit<J>() - 1) / row_unit<J>(); }
struct Nop { DI void run(int, int, u64*) const {} };
// Wait for wn blocks of wc, run, add inc to dc. Counters accumulate, so every captured graph must add the same number
// per step to a counter: a graph that leaves jobs out adds their share with a Nop.
template <class J> struct Dep {
    static constexpr int RU = row_unit<J>();
    J j; unsigned *wc, *dc; const Ctl* ctl; int wn; unsigned inc = 1;
    DI void run(int b, int row, u64* pr) const {
        if (wc) wait_count(wc, ctl, wn);
        PMARK(pr, 6);
        j.run(b, row, pr);
        if (dc) {
            __threadfence();
            __syncthreads();
            if (threadIdx.x == 0) atomicAdd(dc, inc);
        }
    }
};
// Finer than Dep: block b adds to counter b / per when done, and a warp waits for one counter (wait_piece).
template <class J> struct DepBy {
    static constexpr int RU = row_unit<J>();
    J j; unsigned* dc; int per;
    DI void run(int b, int row, u64* pr) const {
        j.run(b, row, pr);
        __threadfence();
        __syncthreads();
        if (threadIdx.x == 0) atomicAdd(dc + b / per, 1u);
    }
};
DI void wait_piece(const unsigned* c, const Ctl* ctl, int n) {   // called by whole warps
    if ((threadIdx.x & 31) == 0) {
        const unsigned want = (ctl->step - ctl->base) * (unsigned)n;
        const u64 t0 = gtimer();
        unsigned it = 0;
        while ((int)(ldv(c) - want) < 0)
            if ((++it & 4095u) == 0 && gtimer() - t0 > WAIT_NS) __trap();
    }
    __syncwarp();
    asm volatile("" ::: "memory");
}
// n blocks of work on nb blocks of the grid, each taking every nb-th: bounds the bytes in flight
template <class J> struct Lp {
    static constexpr int RU = row_unit<J>();
    J j; int n, nb;
    DI void run(int b, int row, u64* pr) const {
#pragma unroll 1
        for (int i = b; i < n; i += nb) {
            if (i != b) __syncthreads();
            j.run(i, row, pr);
        }
    }
};
// The first bytes of a later launch into L2, as blocks of their own beside a latency-bound job. Real loads, one word per sector of
// 32 B: `prefetch.global.L2` silently drops requests once about 2 MB are outstanding.
struct Pf {
    const char* w; u64 bytes; int nblk;
    DI void run(int blk, int row, u64*) const {
        if (row) return;
        constexpr int F = 1;                             // loads in flight per thread (0.5 MB in all): more of them delay the exchange beside
        const u64 n = (u64)nblk * blockDim.x;
        unsigned a = 0;
        for (u64 o = ((u64)blk * blockDim.x + threadIdx.x) * 32; o < bytes; o += F * n * 32) {
            unsigned v[F];
#pragma unroll
            for (int k = 0; k < F; k++) v[k] = o + k * n * 32 < bytes ? *(const unsigned*)(w + o + k * n * 32) : 0u;
#pragma unroll
            for (int k = 0; k < F; k++) a |= v[k];
        }
        if (!nblk) *(volatile unsigned*)w = a;           // never: keeps the loads alive (an empty asm does not)
    }
};
struct PfSeq {                                           // Pf over the states of the step's sequences, a job per row: w + page * ss floats
    Pf p; const Ctl* ctl; int g; u64 ss;
    DI void run(int blk, int row, u64* pr) const { if (ctl->seg[row] != (unsigned)row) return; Pf q = p; q.w += (u64)ctl->rst[g][row] * ss * 4; q.run(blk, 0, pr); }
};

template <class... J> struct Js;
template <> struct Js<> {
    static constexpr int N = 0;
    template <bool MR> DI void run(int, int, u64*) const {}
};
template <class A, class... R> struct Js<A, R...> {
    A a; int n; Js<R...> r;        // n: blocks per row unit
    template <bool MR> DI void run(int b, int rows, u64* pr) const {
        const int nn = MR ? n * units<A>(rows) : n;
        if (b < nn) a.run(MR ? b % n : b, MR ? b / n : 0, pr);
        else r.template run<MR>(b - nn, rows, pr);
    }
};
struct Prof { u64* log; const Ctl* ctl; int id, rows; };
template <class P> struct Pack { P j; Prof pr; };
template <class P, bool MR> DI void stage(const Pack<P>& p) {
    const int b = blockIdx.x;
    u64* pr = nullptr;
#ifdef M5_PROF
    if (b < PROF_B && p.pr.log) {
        pr = p.pr.log + (((size_t)(p.pr.ctl->step % PROF_S) * PROF_L + p.pr.id) * PROF_B + b) * PROF_E;
        if (threadIdx.x == 0) pr[0] = gtimer();
    }
#endif
    p.j.template run<MR>(b, p.pr.rows, pr);
#ifdef M5_PROF
    __syncthreads();
    if (pr && threadIdx.x == 0) pr[1] = gtimer();
#endif
}
template <class P, bool MR> __global__ void k_stage(const __grid_constant__ Pack<P> p) { stage<P, MR>(p); }
// the same with a register limit that keeps BL blocks of T threads on an SM (3 x 192: 112 registers)
template <class P, bool MR, int T, int BL> __global__ void __launch_bounds__(T, BL) k_stageb(const __grid_constant__ Pack<P> p) { stage<P, MR>(p); }
