// Exchanges between the cards: tagged words stored straight into every peer's receive buffer, the receiver polls its own
// memory. Main all-reduce with the stream write and reads in its tail; step begin. Piece of engine_cards.cuh.
constexpr int GW = (RTRM + LATR_C + 2) / 3;   // words of the router gather (NSL, LW: state_split.h)
static_assert(GW * 3 <= RDS + 4 && LW * 3 == LAT, "the gather reads a row of yrd in words of three");
static_assert(RB2 - RB1 == (u64)NSL * NG * GW * 16);      // the places of the exchanges in a row's RBT bytes: shape_of
DI void stw(void* p, unsigned a, unsigned b, unsigned c, unsigned d) {
    asm volatile("st.volatile.global.v4.u32 [%0], {%1, %2, %3, %4};" ::"l"(p), "r"(a), "r"(b), "r"(c), "r"(d) : "memory");
}
DI uint4 ldw(const void* p) {
    uint4 x;
    asm volatile("ld.volatile.global.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(x.x), "=r"(x.y), "=r"(x.z), "=r"(x.w) : "l"(p) : "memory");
    return x;
}
// Tags. A slot holds the word of its last use until the new one lands, so the tag of the last use must differ from the one that is waited for. A row does not take part in every
// step, so the number of steps since then can be anything: tags count the steps that the row took part in (cnt[row]). Every such step runs all exchanges, so the last use is
// always in this step or in the one before, by that count: tests/mistral5_layout_unit.cpp goes through all slots. The same holds for the lists (ListP) and Select::meet.
struct Ex { char* wr[NG]; const char* rd; const Ctl* ctl; const unsigned* cnt; int rank, idx, slot; };   // RBT bytes per row of the step
DI unsigned ex_tag(const Ex& e, int row) { return e.cnt[row] * 256u + (unsigned)e.idx + 1u; }
DI void ex_send(const Ex& e, int row, int words, int w, unsigned tag, float a, float b, float c) {   // {3 fp32, tag}
#pragma unroll
    for (int g = 0; g < NG; g++)
        if (g != e.rank) stw(e.wr[g] + row * RBT + (size_t)(e.slot * NG + e.rank) * words * 16 + w * 16, __float_as_uint(a), __float_as_uint(b), __float_as_uint(c), tag);
}
DI float3 ex_recv(const Ex& e, int slot, int row, int words, int w, unsigned tag, int g) {
    const char* p = e.rd + row * RBT + (size_t)(slot * NG + g) * words * 16 + w * 16;
    const u64 t0 = gtimer();
    unsigned it = 0;
    uint4 x;
    for (;;) {
        x = ldw(p);
        if (x.w == tag) break;
        if ((++it & 4095u) == 0 && gtimer() - t0 > WAIT_NS) __trap();
    }
    return make_float3(__uint_as_float(x.x), __uint_as_float(x.y), __uint_as_float(x.z));
}

// the words of both peers in one go: two polls one after the other are two trips to L2. ok(x): the word is the new one
template <class F> DI void poll2(uint4& a, uint4& b, const void* pa, const void* pb, const F& ok) {
    const u64 t0 = gtimer();
    unsigned it = 0;
    a = ldw(pa), b = ldw(pb);
    for (;;) {
        const bool x = ok(a), y = ok(b);
        if (x && y) break;
        if (!x) a = ldw(pa);
        if (!y) b = ldw(pb);
        if ((++it & 4095u) == 0 && gtimer() - t0 > WAIT_NS) __trap();
    }
}
DI int peer(int rank, int i) { return i + (i >= rank); }  // the cards but rank
constexpr int NPY = max_c(NG - 1, 1);                    // places for the peers' words in a job: NG - 1 (one card: one place that nobody uses, an array needs one)
template <class F> DI void poll1(uint4& a, const void* pa, const F& ok) {   // 2 cards: the one peer's word
    const u64 t0 = gtimer();
    unsigned it = 0;
    for (a = ldw(pa); !ok(a); a = ldw(pa)) if ((++it & 4095u) == 0 && gtimer() - t0 > WAIT_NS) __trap();
}
// The words of all peers in one go, for any number of them (4 cards: three). a: may hold loads that are under way already (asked: true), as poll2's callers do
template <int N, class F> DI void polln(uint4 (&a)[N], const char* const (&p)[N], const F& ok, bool asked = false) {
    const u64 t0 = gtimer();
    unsigned it = 0;
    if (!asked)
#pragma unroll
        for (int i = 0; i < N; i++) a[i] = ldw(p[i]);
    for (;;) {
        bool all = true;
#pragma unroll
        for (int i = 0; i < N; i++) if (!ok(a[i])) all = false, a[i] = ldw(p[i]);
        if (all) break;
        if ((++it & 4095u) == 0 && gtimer() - t0 > WAIT_NS) __trap();
    }
}
// The word of card g among those of the peers (y[i]: of peer(rank, i)), for a g that the compiler knows: a choice between two of them. An index that depends on the card would put y on the stack
template <int N> DI uint4 of_card(const uint4 (&y)[N], int g, int rank) {
    const uint4 a = y[g ? g - 1 : 0], b = y[g < N ? g : N - 1];
    return rank < g ? a : b;
}
// The peers' words, at(i): address of that of peer i, in the form that is fastest for so many of them; none: nothing is waited for. y may have a place more than there are peers
template <int N, class A, class F> DI void poll_peers(uint4 (&y)[N], const A& at, const F& ok) {
    if constexpr (NG == 4) polln<3>(y, {at(0), at(1), at(2)}, ok);
    else if constexpr (NG == 3) poll2(y[0], y[1], at(0), at(1), ok);
    else if constexpr (NG == 2) poll1(y[0], at(0), ok);
}
// the word of card g != rank among them
template <int N> DI uint4 from_card(const uint4 (&y)[N], int g, int rank) { if constexpr (N > 2) return of_card(y, g, rank); else return g == peer(rank, 0) ? y[0] : y[N - 1]; }
// The peers' words {3 fp32, tag} of one exchange: ex_take before the loop over the cards, ex_of in it, for g != rank. Three peers are polled together: one after the other they are three trips to L2,
// without P2P three over PCIe. One or two are waited for in turn, by ex_of
struct ExAll { uint4 y[NPY]; };
struct ExEach { const Ex& e; int slot, row, words, w; unsigned tag; };
using ExIn = std::conditional_t<NG == 4, ExAll, ExEach>;
template <class X = ExIn> DI X ex_take(const Ex& e, int row, int words, int w, unsigned tag) {
    if constexpr (std::is_same_v<X, ExAll>) {
        X x;
        const char* p = e.rd + row * RBT + (size_t)(e.slot * NG) * words * 16 + w * 16;
        polln<NPY>(x.y, {p + (size_t)peer(e.rank, 0) * words * 16, p + (size_t)peer(e.rank, 1) * words * 16, p + (size_t)peer(e.rank, 2) * words * 16}, [&](const uint4& z) { return z.w == tag; });
        return x;
    } else return X{e, e.slot, row, words, w, tag};
}
DI float3 ex_of(const ExAll& x, int g, int rank) { const uint4 z = of_card(x.y, g, rank); return make_float3(__uint_as_float(z.x), __uint_as_float(z.y), __uint_as_float(z.z)); }
DI float3 ex_of(const ExEach& x, int g, int) { return ex_recv(x.e, x.slot, x.row, x.words, x.w, x.tag, g); }
// All-reduce of 3,072 partials (np sums at p0, RS apart, and p1; ps: from row to row of the step) + write into the 3 streams + up to two reads. A 16-byte word carries 5 values
// of 24 bits (fp32 rounded to a 15-bit mantissa) and an 8-bit tag (ar_tag). A receive slot is rewritten every NSL-th exchange. Every card sums the same rounded values in card
// order: the streams stay bitwise equal on the cards.
struct ArP { Ex e; const float *p0, *p1; int np, ps; float* R; ReadP r1, r2; float ret[3], wc[3]; int flags; unsigned where, next; };   // where, next: bad_at of the partials, of the reads
DI unsigned f24(float v) { return (__float_as_uint(v) + 0x80u) >> 8; }
DI float u24(unsigned b) { return __uint_as_float(b << 8); }
struct Ar {
    ArP p;
    static constexpr int WPB = 2;   // working warps per block
    static constexpr int blocks = ARW / 32 / WPB;
    DI void run(int blk, int row, u64* pr) const {
        const int w = blk * WPB * 32 + threadIdx.x;
        if (threadIdx.x >= WPB * 32 || w >= ARW) return;
        body<true>(w, row, pr);
    }
    template <bool BOTH = false> DI void body(int w, int row, u64* pr) const {     // record w of a row; called by whole warps
        const bool in = w < Hc::NW;
        float s[ARV] = {}, r[3][ARV] = {};
        float* R = p.R + row * RREC;
        if (p.flags & AR_X) {
            const unsigned tag = ar_tag(p.e.cnt[row], p.e.idx);
            const size_t base = row * RBT;
            unsigned a[ARV] = {};
            if (in) {
                float z = 0.f;
#pragma unroll
                for (int j = 0; j < ARV; j++) { float v = p.p0[row * p.ps + ARV * w + j];
#pragma unroll
                    for (int i = 1; i < NPS; i++) if (i < p.np) v += p.p0[row * p.ps + i * RS + ARV * w + j];
                    if (p.p1) v += p.p1[row * RS + ARV * w + j]; a[j] = f24(v), z = fmaf(v, 0.f, z); }
                if (z != 0.f) mark_bad((unsigned*)&p.e.ctl->bad[row], p.where);   // NaN compares unequal
                const unsigned w0 = a[0] | (a[1] << 24), w1 = (a[1] >> 8) | (a[2] << 16), w2 = (a[2] >> 16) | (a[3] << 8), w3 = a[4] | (tag << 24);
#pragma unroll
                for (int g = 0; g < NG; g++)
                    if (g != p.e.rank) stw(p.e.wr[g] + base + ((size_t)(p.e.slot * NG + p.e.rank) * ARW + w) * 16, w0, w1, w2, w3);
            }
            PMARK(pr, 2);
            if (in) Hc::get(R, r, w);   // in flight while the peers' words travel
            uint4 y[NG == 2 ? 2 : NPY] = {};              // the peers' words (2 cards: one of the two places is not used)
            if (BOTH && in) {
                const char* q = p.e.rd + base + ((size_t)p.e.slot * NG * ARW + w) * 16;
                if constexpr (NG > 1) poll_peers(y, [&](int i) { return q + peer(p.e.rank, i) * ARW * 16; }, [&](const uint4& z) { return (z.w >> 24) == tag; });   // one card: the sum below is its own rounded partials
            }
#pragma unroll
            for (int g = 0; g < NG; g++) {
                unsigned b[ARV];
#pragma unroll
                for (int j = 0; j < ARV; j++) b[j] = a[j];
                if (g != p.e.rank && in) {
                    const char* q = p.e.rd + base + ((size_t)(p.e.slot * NG + g) * ARW + w) * 16;
                    const u64 t0 = gtimer();
                    unsigned it = 0;
                    uint4 x;
                    if (BOTH) x = from_card(y, g, p.e.rank);
                    else for (;;) {
                        x = ldw(q);
                        if ((x.w >> 24) == tag) break;
                        if ((++it & 4095u) == 0 && gtimer() - t0 > WAIT_NS) __trap();
                    }
                    b[0] = x.x & 0xffffffu, b[1] = (x.x >> 24) | ((x.y & 0xffffu) << 8), b[2] = (x.y >> 16) | ((x.z & 0xffu) << 16), b[3] = x.z >> 8, b[4] = x.w & 0xffffffu;
                }
                PMARK(pr, 3 + g);
#pragma unroll
                for (int j = 0; j < ARV; j++) s[j] += u24(b[j]);
            }
        } else if (in) Hc::get(R, r, w);
        if ((p.flags & AR_W) && in) {
#pragma unroll
            for (int k = 0; k < 15; k++) r[k / 5][k % 5] = fmaf(r[k / 5][k % 5], p.ret[k / 5], p.wc[k / 5] * s[k % 5]);
            Hc::put(R, r, w);
        }
        if (p.flags & AR_R1) Hc::read(p.r1, r, w, row, p.flags & AR_LN, p.e.ctl, p.next);
        if (p.flags & AR_R2) Hc::read(p.r2, r, w, row, false, p.e.ctl, p.next);
    }
};
// the same for all rows on all warps of its blocks
struct ArR {
    ArP p; int nr; const unsigned* rc; int rn;        // rc: a counter per 128 values that reaches rn when they are complete: a warp sends as soon as its own are
    static constexpr int RU = MAXR;
    static int blocks(int rows, int T) { return (rows * (ARW / 32) + T / 32 - 1) / (T / 32); }
    DI void run(int blk, int, u64* pr) const {
        const int i = blk * (blockDim.x >> 5) + (threadIdx.x >> 5), row = i / (ARW / 32);
        if (row >= nr) return;
        const int v0 = i % (ARW / 32) * 32 * ARV;
#pragma unroll 1
        for (int k = v0 / 128; k <= min(v0 + 32 * ARV - 1, H - 1) / 128; k++) wait_piece(rc + k, p.e.ctl, rn);
        PMARK(pr, 6);
        Ar{p}.template body<true>(i % (ARW / 32) * 32 + (threadIdx.x & 31), row, pr);
    }
};
// step begin: step tag, embedding row from host memory into the 3 streams, the first block's reads
struct Begin {
    Ctl* ctl; const bf16* emb; ArP a; bool tag = true;   // tag: this launch starts the step (no RowsIn before it)
    static constexpr int blocks = Ar::blocks;
    DI void run(int blk, int row, u64*) const {
        const int w = blk * Ar::WPB * 32 + threadIdx.x;
        if (threadIdx.x >= Ar::WPB * 32 || w >= ARW) return;
        if (tag && w == 0 && row == 0) ctl->step += 1u;       // nothing in this launch reads the tag
        if (tag && w < SPG) ctl->rst[w][row] = ctl->st[w][ctl->seq[row]];
        float r[3][ARV] = {};
        if (w < Hc::NW) {
            const bf16* e = emb_row(emb, (int)ctl->tok[row]) + ARV * w;
#pragma unroll
            for (int j = 0; j < ARV; j++) {
                const float v = ARV * w + j < H ? lo(e[j]) : 0.f;
#pragma unroll
                for (int k = 0; k < 3; k++) r[k][j] = v;
            }
            Hc::put(a.R + row * RREC, r, w);
        }
        Hc::read(a.r1, r, w, row, a.flags & AR_LN, ctl, a.next);
        if (a.flags & AR_R2) Hc::read(a.r2, r, w, row, false, ctl, a.next);
    }
};
