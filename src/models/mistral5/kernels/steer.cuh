// Activation steering ([m5-steer], vectors: src/common/steer.h). Piece of kernels.cuh.
// project: every write of a block into the streams loses scale (s . w) w, s: the sum over the cards. add: the last write of a block gets scale w. The embedding stays as it is.
// - Decode: the all-reduce sends its words as without a vector, each as soon as its piece of the partial is there. Its warps also send their piece's part of s . w, one word each, and every warp adds
//   up the parts of all warps and cards in one order. So the streams stay bitwise equal on the cards, no write waits for the whole partial, and a row does not depend on the rows beside it.
// - Prefill: the owner of a token has the whole write (k_pf_own_st).
// - The passes of the drafter are not steered: with the vector they gave 1 % more tokens per step and cost 2 % (bench/results/mistral5/steer_runs.md).
// - Steps and chunks without a steered sequence run the kernels without all this (StOf in step_launch.cuh picks them): they do not even test for it.
struct StrP { const Steer* st; const float* w; int nb, blk, last; uint4* own; };   // own: [row][NSL][DOTW + 1] in the card's memory where the exchange goes through host memory, else 0; st: of every sequence; w [vector][2 modes][nb blocks][H]; the block of this write, whether it is the block's last write
DI bool st_on(const StrP& s, const Steer& q) { return q.vec >= 0 && s.blk >= q.lo && s.blk <= q.hi && (q.mode || s.last); }
DI const float* st_vec(const StrP& s, const Steer& q) { return s.w + ((size_t)(q.vec * 2 + q.mode) * s.nb + s.blk) * H; }

constexpr int DOTW = ARW / 32, DOT0 = ARW - DOTW;       // words of an exchange that hold no values: a warp's part of the dot product each
static_assert(DOT0 >= Hc::NW);
// Through host memory (StrP::own) one warp of a card reads the parts and hands the sum to the others in the card's memory; the parts of the card itself stay there too. Else every warp asks for the
// NG * DOTW words of all cards over PCIe, again and again until they are there: a third of the speed of a reply and more (issue #193). The sum is the same one in the same order: the same bits
constexpr int DOTL = ng_pick(1, 2, 2, 3);                   // parts that a lane takes in: those of all cards by one warp
static_assert(NG * DOTW <= DOTL * 32, "every part of the dot product has a lane that waits for it");
struct ArS {                                             // Ar for a step with a steered row
    ArP p; StrP s;
    static constexpr int WPB = Ar::WPB, blocks = Ar::blocks;
    struct Pre { float v[ARV], sc; bool on, dot; };      // this lane's values of the direction; dot: they are multiplied with s . w
    DI Pre pre_w(int w, int row) const {
        Pre x{};
        if (w >= ARW) return x;
        const Steer q = s.st[p.e.ctl->seq[row]];
        if (!st_on(s, q)) return x;
        x.on = true, x.dot = q.mode, x.sc = q.scale;
        const float* v = st_vec(s, q) + ARV * w;
#pragma unroll
        for (int j = 0; j < ARV; j++) if (ARV * w + j < H) x.v[j] = v[j];
        return x;
    }
    DI Pre pre(int blk, int row) const { return pre_w(threadIdx.x < WPB * 32 ? blk * WPB * 32 + threadIdx.x : ARW, row); }   // before the wait for the partial: the loads are over when it ends
    DI void run(int blk, int row, u64* pr, const Pre& x) const {
        const int w = blk * WPB * 32 + threadIdx.x;
        if (threadIdx.x >= WPB * 32 || w >= ARW) return;
        body(w, row, pr, x);
    }
    DI void run(int blk, int row, u64* pr) const { run(blk, row, pr, pre(blk, row)); }
    DI void body(int w, int row, u64* pr, const Pre& x) const {   // Ar::body with the peers' words and the parts of the dot product in one loop of polls
        const bool in = w < Hc::NW;
        const int lane = w & 31, me = p.e.rank;
        float r[3][ARV] = {};
        float* R = p.R + row * RREC;
        const unsigned tag = ar_tag(p.e.cnt[row], p.e.idx), t32 = ex_tag(p.e, row);   // of the parts: 32 bits, as they are sent in steered steps only, any number of steps apart
        const size_t base = row * RBT, slot = (size_t)p.e.slot * NG * ARW;
        uint4* const own = x.dot && s.own ? s.own + ((size_t)row * NSL + p.e.slot) * (DOTW + 1) : nullptr;
        const bool reads = !own || w < 32;               // this warp reads the parts; the others wait for their sum
        unsigned a[ARV] = {};
        if (in) {
            float z = 0.f;
#pragma unroll
            for (int j = 0; j < ARV; j++) { float v = p.p0[row * p.ps + ARV * w + j];
#pragma unroll
                for (int i = 1; i < NPS; i++) if (i < p.np) v += p.p0[row * p.ps + i * RS + ARV * w + j];
                if (p.p1) v += p.p1[row * RS + ARV * w + j]; a[j] = f24(v), z = fmaf(v, 0.f, z); }
            if (z != 0.f) mark_bad((unsigned*)&p.e.ctl->bad[row], p.where);
            const unsigned w0 = a[0] | (a[1] << 24), w1 = (a[1] >> 8) | (a[2] << 16), w2 = (a[2] >> 16) | (a[3] << 8), w3 = a[4] | (tag << 24);
#pragma unroll
            for (int g = 0; g < NG; g++)
                if (g != me) stw(p.e.wr[g] + base + (slot + me * ARW + w) * 16, w0, w1, w2, w3);
        }
        if (x.dot) {                                     // of the rounded values, which are the ones that all cards add up
            float d = 0.f;
#pragma unroll
            for (int j = 0; j < ARV; j++) d = fmaf(u24(a[j]), x.v[j], d);
            d = wsum(d);
            if (lane == 0)
#pragma unroll
                for (int g = 0; g < NG; g++) stw(own && g == me ? (char*)(own + (w >> 5)) : p.e.wr[g] + base + (slot + me * ARW + DOT0 + (w >> 5)) * 16, __float_as_uint(d), 0u, 0u, t32);   // to this card too
        }
        PMARK(pr, 2);
        if (in) Hc::get(R, r, w);
        const char* q = p.e.rd + base + slot * 16;
        auto part = [&](int i) { return own && i / DOTW == me ? (const char*)(own + i % DOTW) : q + (i / DOTW * ARW + DOT0 + i % DOTW) * 16; };
        const char* p0 = reads ? part(lane) : (const char*)(own + DOTW);
        uint4 y[NPY] = {}, z0 = {}, z1 = {};
        bool k[NPY], k0 = !x.dot || (reads && lane >= NG * DOTW), k1 = !x.dot || !reads || lane + 32 >= NG * DOTW;   // (one card has 20 parts: a lane without one waits for none; 2 to 4 cards: every lane has one)
        const bool n1 = !k1;
#if M5_NG == 4
        uint4 z2 = {};
        bool k2 = !x.dot || !reads || lane + 64 >= NG * DOTW;
        const bool n2 = !k2;
#endif
#pragma unroll
        for (int i = 0; i < NG - 1; i++) k[i] = !in;
        const u64 t0 = gtimer();
        for (unsigned it = 1;; it++) {
#pragma unroll
            for (int i = 0; i < NG - 1; i++) if (!k[i]) y[i] = ldw(q + (peer(me, i) * ARW + w) * 16);
            if (!k0) z0 = ldw(p0);
            if (!k1) z1 = ldw(part(lane + 32));
#if M5_NG == 4
            if (!k2) z2 = ldw(part(lane + 64));
#endif
            bool all = true;
#pragma unroll
            for (int i = 0; i < NG - 1; i++) k[i] = k[i] || (y[i].w >> 24) == tag, all &= k[i];
            k0 = k0 || z0.w == t32, k1 = k1 || z1.w == t32;
#if M5_NG == 4
            k2 = k2 || z2.w == t32, all &= k2;
#endif
            if (all && k0 && k1) break;
            if ((it & 4095u) == 0 && gtimer() - t0 > WAIT_NS) __trap();
        }
        float dot = 0.f;
        if (x.dot) {
            dot = __uint_as_float(z0.x);
            if (reads) {
#if M5_NG == 4
                dot = wsum((dot + (n1 ? __uint_as_float(z1.x) : 0.f)) + (n2 ? __uint_as_float(z2.x) : 0.f));
#elif M5_NG == 1 || M5_NG == 2 || M5_NG == 3            // (one card: its own 20 parts, stored into its own receive buffer above; z1 has none)
                dot = wsum(dot + (n1 ? __uint_as_float(z1.x) : 0.f));
#endif
                if (own && lane == 0) stw(own + DOTW, __float_as_uint(dot), 0u, 0u, t32);
            }
        }
        PMARK(pr, 3);
        float s_[ARV] = {};
#pragma unroll
        for (int g = 0; g < NG; g++) {                   // in card order, as Ar
            unsigned b[ARV];
#pragma unroll
            for (int j = 0; j < ARV; j++) b[j] = a[j];
            if (g != me && in) {
#if M5_NG == 4
                const uint4 v = of_card(y, g, me);
#elif M5_NG == 2 || M5_NG == 3
                const uint4 v = g == peer(me, 0) ? y[0] : y[NG - 2];   // no index that depends on the card: it would put y on the stack
#elif M5_NG == 1                                         // (never reached: there is no g but the card's own)
                const uint4 v = y[0];
#endif
                b[0] = v.x & 0xffffffu, b[1] = (v.x >> 24) | ((v.y & 0xffffu) << 8), b[2] = (v.y >> 16) | ((v.z & 0xffu) << 16), b[3] = v.z >> 8, b[4] = v.w & 0xffffffu;
            }
#pragma unroll
            for (int j = 0; j < ARV; j++) s_[j] += u24(b[j]);
        }
        if (x.on) {
            const float c = x.dot ? -x.sc * dot : x.sc;
#pragma unroll
            for (int j = 0; j < ARV; j++) s_[j] = fmaf(c, x.v[j], s_[j]);
        }
        if ((p.flags & AR_W) && in) {
#pragma unroll
            for (int i = 0; i < 15; i++) r[i / 5][i % 5] = fmaf(r[i / 5][i % 5], p.ret[i / 5], p.wc[i / 5] * s_[i % 5]);
            Hc::put(R, r, w);
        }
        if (p.flags & AR_R1) Hc::read(p.r1, r, w, row, p.flags & AR_LN, p.e.ctl, p.next);
        if (p.flags & AR_R2) Hc::read(p.r2, r, w, row, false, p.e.ctl, p.next);
    }
};
struct ArRS {                                            // ArR
    ArP p; StrP s; int nr; const unsigned* rc; int rn;
    static constexpr int RU = ArR::RU;
    DI int at() const { return blockDim.x >> 5; }
    DI ArS::Pre pre(int blk, int) const {
        const int i = blk * at() + (threadIdx.x >> 5), row = i / (ARW / 32);
        return ArS{p, s}.pre_w(row < nr ? i % (ARW / 32) * 32 + (threadIdx.x & 31) : ARW, min(row, nr - 1));
    }
    DI void run(int blk, int, u64* pr, const ArS::Pre& x) const {
        const int i = blk * at() + (threadIdx.x >> 5), row = i / (ARW / 32);
        if (row >= nr) return;
        const int v0 = i % (ARW / 32) * 32 * ARV;
#pragma unroll 1
        for (int k = v0 / 128; k <= min(v0 + 32 * ARV - 1, H - 1) / 128; k++) wait_piece(rc + k, p.e.ctl, rn);
        PMARK(pr, 6);
        ArS{p, s}.body(i % (ARW / 32) * 32 + (threadIdx.x & 31), row, pr, x);
    }
    DI void run(int blk, int row, u64* pr) const { run(blk, row, pr, pre(blk, row)); }
};
template <class J> struct DepS {                         // Dep, with what does not depend on the wait loaded before it
    static constexpr int RU = row_unit<J>();
    J j; unsigned *wc, *dc; const Ctl* ctl; int wn; unsigned inc = 1;
    DI void run(int b, int row, u64* pr) const {
        const auto x = j.pre(b, row);
        if (wc) wait_count(wc, ctl, wn);
        PMARK(pr, 6);
        j.run(b, row, pr, x);
        if (dc) {
            __threadfence();
            __syncthreads();
            if (threadIdx.x == 0) atomicAdd(dc, inc);
        }
    }
};
