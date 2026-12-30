// One step: rows of several conversations through all layers. Prompt chunks and decode rows are the same thing here; only the choice
// of the kernels follows the number of rows, and every choice gives the same bits. Included by engine.cu.
//
// Several cards, a gathered step: every matrix is split by its output rows (Impl::shares), the attention by K/V head. The outputs travel as they are
// or as INT8 (kernels/exchange_link.cuh) and every card has the whole rows of the residual. No sum crosses a card.
#pragma once
#include "step_round.h"

namespace gl {

template <int EPI> static void run_tiles(const Card& c, const Mat& m, const Act& x, void* y, int ldy, float* amax, int warps = 4) {   // up to 32 rows
    const int nt = (x.T + 7) / 8;
    auto go = [&](auto* k) { k<<<m.N / 16, warps * 32, 0, c.s>>>(m, x, y, ldy, amax); };
    if (nt == 1) go(k_verify_t<1, EPI>); else if (nt == 2) go(k_verify_t<2, EPI>); else if (nt == 3) go(k_verify_t<3, EPI>); else go(k_verify_t<4, EPI>);
}
template <int MR, int NT, int RW, int TW, int EPI> static void run_chunk(const Card& c, const Mat& m, const Act& x, void* y, int ldy, float* amax) {
    using P = PfShape<MR, NT, RW, TW>;
    auto* k = k_prefill<MR, NT, RW, TW, EPI>;
    static bool set[16] = {};
    if (!set[c.dev & 15]) { GL_CK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, P::SMEM)); set[c.dev & 15] = true; }
    const PfPlan pl = pf_plan<MR, NT, RW, TW>(m.N, m.K, x.T, c.sms, std::max(1, (int)(3 << 20) / (P::ROWS * m.K / 2)));   // 3 MB of weights per group of units
    if ((size_t)(pl.total - pl.full) * P::PART * 16 > WS_BYTES) throw std::runtime_error("chunk product: buffer of partial units too small");
    k<<<c.sms, P::TH, P::SMEM, c.s>>>(m, x, y, ldy, pl, c.ctr, c.ws, amax);
}
// The fastest kernel by matrix and rows, measured. A chunk kernel's unit is 16 MR RW weight rows x 8 NT TW
// rows of the step: for a small matrix as many units as SMs, so that none is cut into pieces whose sums have to meet
template <int EPI> static void run_product(const Card& c, const Mat& m, const Act& x, void* y, int ldy, float* amax, bool chunk) {
    const int T = x.T;
    if (chunk) {                                             // Tune::chunk
        cudaError_t e = cudaSuccess;
        const bool taken = launch_chunk<EPI>({m, x, y, ldy, c.sms, c.dev, c.ctr, c.ws, WS_BYTES, amax, c.s}, e);
        GL_CK(e);
        if (taken) return;
    }
#define CHUNK(MR, NT, RW, TW) run_chunk<MR, NT, RW, TW, EPI>(c, m, x, y, ldy, amax)
    if (T > 64) {                                            // rows in tiles of 128, or narrower ones if fewer are then computed in vain; a tile costs 24 rows more than it has (measured)
        auto cost = [&](int w) { return (T + w - 1) / w * (w + 24); };
        int w = 128;
        for (int t : {112, 96, 80}) if (cost(t) < cost(w)) w = t;
        if (m.K == 4096) CHUNK(2, 8, 8, 1);
        else if (w == 80) CHUNK(2, 5, 4, 2);
        else if (w == 96) CHUNK(2, 6, 4, 2);
        else if (w == 112) CHUNK(2, 7, 4, 2);
        else CHUNK(2, 8, 4, 2);
        return;
    }
    // a card's part of a matrix in a gathered step: a half, a third. The head's parts are large enough for the rules of the whole
    if (EPI == E_GLU && c.several && m.N < 2 * FFN * 3 / 4) {
        const bool half = m.N > 2 * FFN * 5 / 12;
        if (T <= 16) run_tiles<EPI>(c, m, x, y, ldy, amax);
        else if (T <= 24) CHUNK(2, 3, 8, 1);
        else if (T <= 32) CHUNK(2, 4, 8, 1);
        else if (T <= 48) { if (half) CHUNK(2, 3, 8, 2); else CHUNK(2, 6, 8, 1); }
        else if (half) CHUNK(2, 4, 8, 2);
        else CHUNK(2, 8, 8, 1);
        return;
    }
    if (EPI == E_BF && c.several && 4 * m.N < 3 * (m.K == HID ? RAW : HID)) {
        if (m.K == 4096) {                                    // o
            if (T <= 32) run_tiles<EPI>(c, m, x, y, ldy, amax);
            else if (T <= 48) CHUNK(1, 3, 6, 2);
            else CHUNK(1, 4, 6, 2);
        } else if (T <= (m.N > 3000 ? 24 : 16)) run_tiles<EPI>(c, m, x, y, ldy, amax);
        else if (T <= 24) CHUNK(1, 3, 8, 1);
        else if (T <= 32) CHUNK(1, 4, 8, 1);
        else if (T <= 48) CHUNK(1, 6, 8, 1);
        else CHUNK(2, 4, 4, 2);
        return;
    }
    if constexpr (EPI == E_GLU || EPI == E_RAW) {             // gate and up, the head: many units
        if (T <= 8) run_tiles<EPI>(c, m, x, y, ldy, amax);
        else if (T <= 16) CHUNK(2, 2, 8, 1);
        else if (T <= 24) CHUNK(2, 3, 8, 1);
        else if (T <= 32) CHUNK(2, 2, 8, 2);
        else if (T <= 48) CHUNK(2, 3, 8, 2);
        else CHUNK(2, 8, 8, 1);
    } else if (m.K == FFN) {                                 // down
        if (T <= 16) run_tiles<EPI>(c, m, x, y, ldy, amax);
        else if (T <= 24) CHUNK(2, 3, 8, 1);
        else if (T <= 32) CHUNK(2, 2, 8, 2);
        else if (T <= 48) CHUNK(2, 3, 8, 2);
        else CHUNK(2, 8, 8, 1);
    } else if (m.N > 8000) {                                 // q k v gate
        if (T <= 8) run_tiles<EPI>(c, m, x, y, ldy, amax, 2);
        else if (T <= 16) CHUNK(1, 2, 8, 1);
        else if (T <= 24) run_tiles<EPI>(c, m, x, y, ldy, amax);
        else if (T <= 32) CHUNK(1, 4, 8, 1);
        else if (T <= 48) CHUNK(1, 6, 8, 1);
        else CHUNK(2, 4, 4, 2);
    } else if (T <= 32) run_tiles<EPI>(c, m, x, y, ldy, amax);   // o, the drafter's, parts of matrices
    else if (m.N > 4096) { if (T <= 48) CHUNK(1, 3, 6, 2); else CHUNK(1, 4, 6, 2); }
    else { if (T <= 48) CHUNK(1, 3, 8, 2); else CHUNK(2, 4, 4, 2); }
#undef CHUNK
}
static Order::Use rect(const void* p, size_t bytes, size_t stride, size_t rows, bool write) { return {p, bytes, write, stride, (int)rows}; }
static void maybe_late(Card& c, cudaStream_t s = nullptr) {                          // tests: every sixth launch or so waits up to 0.3 ms
    if (!c.stall) return;
    c.stall ^= c.stall << 13, c.stall ^= c.stall >> 17, c.stall ^= c.stall << 5;
    if (c.stall % 6 == 0) k_stall<<<1, 32, 0, s ? s : c.s>>>(c.stall / 6 % 500000);
}
// rows [r0, r0 + n) of a matrix, whole tiles
static Mat rows_of(const Mat& m, int r0, int n) { return {m.w + (size_t)(r0 / 16) * (m.K / 64) * 32, m.sc + (size_t)(r0 / 16) * (m.K / GRP) * 8, m.grid + r0, n, m.K}; }
void Engine::Impl::note_product(const Card& c, const Mat& m, const Act& x, int epi, const void* y, int ldy, const float* amax) {
    if (!order) return;
    const size_t T = x.T, v = epi == E_RAW ? 4 : 2, n = (epi == E_GLU || epi == E_SUM ? m.N / 2 : m.N) * v;
    order->launch(c.s, "product", {rect(x.q, m.K, m.K, T, false), rect(x.xs, T * 4, (size_t)x.ldt * 4, m.K / GRP, false), rect(x.amax, T * 4, 0, 1, false), rect(y, n, ldy * v, T, true), rect(amax, T * 4, 0, 1, true)});
}
void Engine::Impl::product(Card& c, const Mat& m, const Act& x, int epi, void* y, int ldy, float* amax) {
    if (!m.N) return;
    maybe_late(c);
    note_product(c, m, x, epi, y, ldy, amax);
    if (!c.several && round_product(c.s, c.dev, c.sms, m, x, epi, y, ldy, amax)) return;   // one card, 17 to 32 rows: step_round.cu (GLIMMER_ROUND)
    if (epi == E_GLU) run_product<E_GLU>(c, m, x, y, ldy, amax, now.chunk);
    else if (epi == E_BF) run_product<E_BF>(c, m, x, y, ldy, amax, now.chunk);
    else if (epi == E_SUM) run_product<E_SUM>(c, m, x, y, ldy, amax, now.chunk);
    else run_product<E_RAW>(c, m, x, y, ldy, amax, now.chunk);
}

__global__ void k_rope(const AttTok* __restrict__ tok, const float* __restrict__ inv, float4* __restrict__ rope, int T) {
    const int i = threadIdx.x;
    for (int t = blockIdx.x; t < T; t += gridDim.x) {
        float a, b, c, d;
        const float p = (float)tok[t].pos;
        sincosf(p * inv[2 * i], &a, &b), sincosf(p * inv[2 * i + 1], &c, &d);
        rope[(size_t)t * 32 + i] = make_float4(b, a, d, c);
    }
}

void Engine::Impl::attention_launch(Card& c, bool global, bool dec, const AttP& a, int format, int keys) {
    if (a.d.nq && a.d.nk * a.qcap > c.qtiles) throw std::runtime_error("attention: query rows for more K/V heads than the buffers hold");
    att_launch(c.s, c.dev, c.sms, a, global, dec, keys, format);
}

// The launches of a pass that repeats with the same shapes, as a CUDA graph: captured at its first use
void Engine::Impl::replay(Card& c, int key, const std::function<void()>& launch) {
    if (c.stall || order) { launch(); return; }
    auto it = c.graphs.find(key);
    if (it == c.graphs.end()) {
        cudaGraph_t g;
        cudaGraphExec_t e;
        GL_CK(cudaStreamBeginCapture(c.s, cudaStreamCaptureModeThreadLocal));
        launch();
        GL_CK(cudaStreamEndCapture(c.s, &g));
        const cudaError_t made = cudaGraphInstantiate(&e, g, 0);
        GL_CK(cudaGraphDestroy(g));
        if (made == cudaErrorMemoryAllocation) { launch(); return; }   // no memory for it now: kernel by kernel, and another try next time
        GL_CK(made);
        it = c.graphs.emplace(key, e).first;
    }
    GL_CK(cudaGraphLaunch(it->second, c.s));
}
char* Engine::Impl::next_tables(Card& c) {                   // a host block no copy still reads
    GL_CK(cudaEventSynchronize(c.tables_ev[c.tables_at]));
    return c.tables_h[c.tables_at];
}
void Engine::Impl::upload(Card& c, char* h, char* d, size_t bytes) {
    GL_CK(cudaMemcpyAsync(d, h, bytes, cudaMemcpyHostToDevice, c.s));
    GL_CK(cudaEventRecord(c.tables_ev[c.tables_at], c.s));
    c.tables_at = (c.tables_at + 1) % PLAN_SLOTS;
}

// Tables for up to `rows` rows and `segs` pieces of attention work (segs_of). The layout depends on these only and is the same on all cards, also on unequal ones: graphs of steps with the
// same bound find them in place
StepTables Engine::Impl::tables(char* b, int rows, int segs) const {
    StepTables t;
    size_t at = 0;
    auto put = [&](auto*& p, size_t n) { p = reinterpret_cast<std::remove_reference_t<decltype(p)>>(b + at); at = (at + n * sizeof(*p) + 63) / 64 * 64; };
    put(t.ids, rows), put(t.sel, rows), put(t.before, 1), put(t.off0, most_sms + OFF_X), put(t.tok, rows), put(t.tok_sel, rows), put(t.steer, rows), put(t.steer_sel, rows), put(t.twice, MAX_TWICE);
    for (int i = 0; i < 3; i++) put(t.off[i], most_sms + OFF_X), put(t.split[i], segs ? 2 * rows : 0), put(t.seg[i], segs);
    put(t.wz, segs ? 1 : 0);
    t.plain = at, put(t.copies, segs ? COPY_PLACES : 0);
    t.bytes = at, t.segs = segs;
    return t;
}
static int slot_of(const std::vector<Run>& runs, int row) {   // the slot of a row of the step
    for (const Run& r : runs) { if (row < r.n) return r.slot; row -= r.n; }
    throw std::runtime_error("row outside the step");
}

// the pieces of the raw rows (config.h, RAW): of both K/V heads, of one (its RAW_H rows), only k and v (KV_ROWS rows): of head 0, 1, both
static constexpr AttAt RAW_KV[3] = {{{}, {}, {0}, {1}}, {{}, {}, {2}, {3}}, {{}, {}, {0, 2}, {1, 3}}};

// x: raw rows of stride ldx, pieces at `at`; bf16 rows to y + the columns of the first K/V head (not in decode form)
struct Engine::Impl::AttRows { const bf16* x; int ldx; AttAt at; AttDims d; int kv0; const int* off; const AttSeg* seg; const AttSplit* split; const AttTok* tok; const float4* rope; bf16* y; int ldy; float* amax;
    int rows = 0; std::vector<Order::Use> kv = {};           // only for the check of the order: tokens, the K/V memory read and written
    const int2* twice = nullptr; char* gate_in = nullptr; bool gate_tiles = false;   // AttP
    int keys = KEYS_ALL; char *front_in = nullptr, *front_send = nullptr; size_t front_half = 0; const WzP* zero = nullptr; };
void Engine::Impl::attend(Card& c, int l, const AttRows& r, bool dec) {
    AttP a = c.att;
    a.x = r.x, a.ldx = r.ldx, a.at = r.at, a.d = r.d, a.kv0 = r.kv0, a.off = r.off, a.seg = r.seg, a.split = r.split, a.tok = r.tok, a.rope = r.rope;
    a.y = r.y, a.ldy = r.ldy, a.amax = r.amax, a.layer = kind_index(l), a.twice = r.twice, a.gate_in = r.gate_in, a.gate_clear = p2p, a.gate_tiles = r.gate_tiles;
    a.zero = a.layer >= zero_lo && a.layer < zero_hi ? r.zero : nullptr;
    a.front_in = r.front_in, a.front_send = r.front_send, a.front_half = r.front_half, a.front_clear = r.front_send != nullptr;   // (words, or copies behind an event)
    maybe_late(c);
    if (order) {
        std::vector<Order::Use> u = r.kv;
        const size_t n = r.rows;
        u.push_back(rect(r.x, ((r.gate_in ? 1 : 2) * r.d.nq + 2 * r.d.nk) * HD * 2, r.ldx * 2, n, false)), u.push_back(rect(r.amax, n * 4, 0, 1, true));
        if (r.d.nq) u.push_back(rect(r.y, r.d.nq * HD * 2, r.ldy * 2, n, true));
        if (!is_global(l)) u.push_back(rect(r.rope, n * 32 * 16, 0, 1, false));
        if (r.keys == KEYS_REST && !r.front_send) u.push_back({r.front_in, n * FRONT_B, false}), u.push_back({r.front_in + r.front_half, n * FRONT_B, false});
        order->launch(c.s, r.d.nq ? "attention" : "K/V rows of others", u);
    }
    attention_launch(c, is_global(l), dec, a, is_global(l) ? kv_set.global : kv_set.window, r.keys);
}
static Act act_of(const Int8Rows& r, int rows) { return {r.q, r.xs, r.lds, nullptr, r.amax, rows}; }

// several cards: KB of the next product's weights loaded into L2 (6 MB) beside a kernel that waits for the others. One card gains nothing beyond 2 MB
// A thread has one load in flight: more than WARM_BLOCK_KB for an idle block, and the launch ends with them instead of with the exchange
constexpr int WARM_KB = 4500, WARM_BLOCK_KB = 68;
// A gathered layer: `rows` rows of the residual h through attention, FFN and the norms. src: h row of row i, null: i. next: 1 + weight of the norm behind the layer
// gated: a step in which card 1 computes the gates. started: the launch before the layer had its first product; into: its last launch has the next layer's
struct Engine::Impl::Rows { int rows; float* h; const int* src; AttRows att; bool dec; const SteerRow* steer; bool gated, half = false, started = false, into = false, stream = false; const PlanAt* front = nullptr; const std::vector<FrontRun>* fr = nullptr; };   // half: the layer runs in halves; stream: as streams. front: a global layer with fronts (kv_fronts.cuh), card 1's tables
template <bool FF, bool STEER, int NEXT> static void run_half(const Card& c, const Half& p) {
    const int n = 2 * p.T + p.t.blocks + (NEXT ? p.n.blocks : 0);
    auto go = [&](auto* k) { k<<<n, EARLY_TH, 0, c.s>>>(p); };
    if (p.late.rest) { if (p.T <= 8) go(k_half<1, FF, STEER, NEXT, true>); else go(k_half<2, FF, STEER, NEXT, true>); }
    else if (p.T <= 8) go(k_half<1, FF, STEER, NEXT, false>); else go(k_half<2, FF, STEER, NEXT, false>);
}
// The products behind the attention as streams. which: 0 o, 1 gate_up, 2 down, 3 the first product of the next layer; its waves in card c's part of the matrix, 0: it has none
// Every set of the switches of one launch has recorded graphs of its own
static int variant(const Tune& t) {
    static std::mutex m;
    static std::vector<std::array<int, 15>> all;
    const std::array<int, 15> a{t.help, t.one, t.gates, t.apart, t.from, t.waves, t.pace, t.ahead, t.far, t.hold, t.shape, t.near, t.wo, t.wd, t.space};
    std::lock_guard<std::mutex> lock(m);
    for (size_t i = 0; i < all.size(); i++) if (all[i] == a) return (int)i;
    all.push_back(a);
    return (int)all.size() - 1;
}
int Engine::Impl::stream_waves(const Card& c, int which, int rows, Wave* w) const {
    const int r = c.rank;
    if (which == 3) {
        if (!c.nkv) {                                         // card 1: the gates of both heads, two stretches of the matrix; of four cards a card without K/V: of one
            if (!gated(rows)) return 0;
            if (c.gn == 1) { w[0] = {c.g0 ? (RAW - GATE_H) / 16 : 0, GATE_H / 16, c.g0 * GATE_H / 16}; return 1; }   // (its place in the rows as with both)
            w[0] = {0, GATE_H / 16, 0}, w[1] = {(RAW - GATE_H) / 16, GATE_H / 16, GATE_H / 16};
            return 2;
        }
        const RawForm raw = raw_form(c, gated(rows));
        w[0] = {raw.row0 / 16, raw.n / 16, 0};
        return 1;
    }
    const int n = which == 0 ? shares.o[r + 1] - shares.o[r] : which == 1 ? (shares.glu[r + 1] - shares.glu[r]) * 2 : shares.down[r + 1] - shares.down[r];
    // o and down: a tile for every SM first, whose columns travel while the others are multiplied (3: halves)
    const int waves = which == 1 ? now.waves : which == 0 ? now.wo : now.wd, first = which == 1 ? (n / 16 + 1) / 2 * 16 : waves == 3 || n > 2 * c.sms ? (n + 1) / 2 : c.sms;
    if (waves < 2 || first >= n) { w[0] = {0, n, 0}; return 1; }
    w[0] = {0, first, 0}, w[1] = {first, n - first, first};
    return 2;
}
template <int JOBS, bool STEER> static void run_stream(const Card& c, const Stream& p) {
    int smem = UN_FIX;
    for (int i = 0; i < 4; i++) if (JOBS >> i & 1) {
        smem = std::max(smem, p.job[i].shape.need);
        if (p.job[i].late && p.job[i].shape.unit) throw std::runtime_error("one launch: columns that come late need whole tiles");   // (else wrong numbers)
    }
    static bool set[2][16] = {};
    auto go = [&](auto* k, int i) {
        if (!set[i][c.dev & 15]) { GL_CK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, UN_SMEM)); set[i][c.dev & 15] = true; }
        k<<<c.sms, SR_TH, smem, c.s>>>(p);
    };
    if (p.T <= 24) go(k_layer<3, STEER, JOBS>, 0); else go(k_layer<4, STEER, JOBS>, 1);   // (17 to 32 rows: streamed)
}
static int m_groups(const Mat& m) { return m.K / GRP; }
void Engine::Impl::stream_layer(Card& c, int l, const Rows& r, const float* next) {
    const Layer& y = c.layers[l];
    const Shares& sh = shares;
    const int k = c.rank, rows = r.rows;
    const Mat po = rows_of(y.o, sh.o[k] * 16, (sh.o[k + 1] - sh.o[k]) * 16), pg = rows_of(y.glu, sh.glu[k] * 32, (sh.glu[k + 1] - sh.glu[k]) * 32), pd = rows_of(y.down, sh.down[k] * 16, (sh.down[k + 1] - sh.down[k]) * 16);
    const Int8Rows ao{c.ao8, c.ao_s, c.amax_o, c.R}, ffn{c.ffn8, c.ffn_s, c.amax_f, c.R};
    const Link lo = link(c, X_O, l, sh.o), ld = link(c, X_DOWN, l, sh.down);
    char *const own_o = lo.in, *const own_d = ld.in;        // (P2P: a card's own columns lie among the others')
    Stream p{};
    p.T = rows, p.flight = now.pace, p.far = now.far, p.hold = now.hold, p.space = now.space, p.scratch = c.scratch;
    auto job = [&](int i, const Mat& m, const Int8Rows& x, int before, int to) -> StreamJob& {
        StreamJob& j = p.job[i];
        j.m = m, j.x = x, j.before = before, j.to = to, j.sync = c.sync + (i & 1), j.last = c.sync + (~i & 1), j.sums = c.sums[i & 1];
        j.waves = m.N ? stream_waves(c, i, rows, j.w) : 0;
        if (j.waves) {
            j.shape = unit_shape(j.w, j.waves, m.K, rows, c.sms, now.ahead, now.shape / (i == 0 ? 1 : i == 1 ? 10 : i == 2 ? 100 : 1000) % 10);
            if (!j.shape.D) throw std::runtime_error("one launch: a product that no shape fits");
        }
        return j;
    };
    {
        StreamJob& j = job(0, po, ao, ROWS_GATHER, TO_WORDS);
        j.ao = c.ao, j.in = link(c, X_ATT, l, att_at), j.out = lo, j.own_out = own_o, j.at = sh.o[k];
    }
    {
        StreamJob& j = job(1, pg, c.x, ROWS_NORM, TO_H);
        j.in = lo, j.own = own_o, j.h = r.h, j.sel = r.src, j.wpost = y.post_att, j.wpre = y.pre_ffn, j.layer = l;
        j.out.ng = ng, j.out.rank = k, j.own_out = c.hwords, j.at = sh.glu[k] * 2;
        if (p2p) for (int g = 0; g < ng; g++) j.out.out[g] = this->cards[g].hwords;
    }
    {
        StreamJob& j = job(2, pd, ffn, ROWS_H, TO_WORDS);
        j.h8 = link(c, X_FFN, l, sh.glu), j.top = link(c, X_TOP, l, nullptr), j.own = c.hwords, j.out = ld, j.own_out = own_d, j.at = sh.down[k];
        for (int g = 0; g < ng; g++) { Wave w[SR_WAVES]; j.split[g] = sh.glu[g] + (stream_waves(this->cards[g], 1, rows, w) == 2 ? w[0].tiles / 2 : 0); }
        // groups of 256 columns that are on the card with the largest value of their row, if there are warps to bring the others
        const int G = m_groups(pd), W = GRP / 16;
        int at[NG_MAX + 1], split[NG_MAX];
        bool whole = true;                                   // no group is partly here
        for (int g = 0; g <= ng; g++) at[g] = sh.glu[g] / W, whole &= sh.glu[g] % W == 0;
        for (int g = 0; g < ng; g++) split[g] = j.split[g] / W, whole &= j.split[g] % W == 0;
        uint8_t when[UN_COLS];
        const int late = late_when(when, G, ng, k, at, split);
        late_list(when, G, p.order);
        for (int c = 0; c <= UN_REST; c++) j.upto[c] = p.order.from[c + 1];
        j.late = now.near && whole && late && late < G && !j.shape.unit && j.shape.n * j.shape.c <= UN_IDLE ? late : 0;
        if (!j.late && now.near && now.shape / 100 % 10 == 3) j.shape = unit_shape(j.w, j.waves, pd.K, rows, c.sms, now.ahead);   // whole tiles only for that (two cards: more tiles than fit beside those who fetch)
    }
    const RawForm raw = c.nkv ? raw_form(c, r.gated) : RawForm{};
    const Mat after = r.into && (c.nkv || r.gated) ? c.layers[l + 1].qkvg : Mat{};   // (its waves name the rows)
    {
        StreamJob& j = job(3, after, c.x, ROWS_NORM, TO_ROWS);
        j.in = ld, j.own = own_d, j.h = r.h, j.sel = r.src, j.wpost = y.post_ffn, j.wpre = next, j.layer = l;
        if (r.steer) j.st = Steer{r.steer, c.vectors, LAYERS};
        j.y = c.raw, j.ldy = c.nkv ? raw.n : 2 * GATE_H;
    }
    const size_t n = rows, R = c.R;
    auto res = [&] { if (order) note(c.s, "gathered residual", {rect(r.h, HID * 4, HID * 4, n, true), rect(c.x.q, HID, HID, n, true), rect(c.x.xs, n * 4, R * 4, HID / GRP, true), rect(c.x.amax, n * 4, 0, 1, true)}); };
    if (order) note(c.s, "gathered o input", {rect(c.ao, 4096 * 2, 4096 * 2, n, false), rect(c.ao8, 4096, 4096, n, true), rect(c.ao_s, n * 4, R * 4, 16, true), rect(c.amax_o, n * 4, 0, 1, true)});
    maybe_late(c);
    p.stall = c.stall;
    run_stream<1, false>(c, p), maybe_late(c), run_stream<2, false>(c, p), maybe_late(c), run_stream<4, false>(c, p), maybe_late(c);
    if (r.steer) run_stream<8, true>(c, p); else run_stream<8, false>(c, p);
    note_product(c, po, act_of(ao, rows), E_BF, c.y + sh.o[k] * 16, HID, nullptr), res(), note_product(c, pg, act_of(c.x, rows), E_GLU, c.ffn + sh.glu[k] * 16, FFN, c.amax_f);
    if (order) note(c.s, "gathered down input", {rect(c.ffn8, FFN, FFN, n, true), rect(c.ffn_s, n * 4, R * 4, FFN / GRP, true), rect(c.amax_f, n * 4, 0, 1, true)});
    note_product(c, pd, act_of(ffn, rows), E_BF, c.y + sh.down[k] * 16, HID, nullptr), res();
    if (after.N && c.nkv) note_product(c, rows_of(after, raw.row0, raw.n), act_of(c.x, rows), E_BF, c.raw, raw.n, nullptr);
    if (after.N && !c.nkv) for (int h = c.g0; h < c.g0 + c.gn; h++) note_product(c, rows_of(after, h ? RAW - GATE_H : 0, GATE_H), act_of(c.x, rows), E_BF, c.raw + h * GATE_H, 2 * GATE_H, nullptr);
}
void Engine::Impl::block(Card& c, int l, const Rows& r, const float* next) {
    const Layer& y = c.layers[l];
    const bool cards = ng > 1;
    const int R = c.R, rows = r.rows, g = cards ? waiting_blocks(rows, c.sms) : std::min(rows, 2 * c.sms);
    const Shares& sh = shares;
    // one card, few rows: SMs without a row load weights of the next product (Warm): what the blocks of its kernel ask for first
    const bool few = r.dec && rows <= 16;
    const int p1 = rows > 8 ? 1 : 4;                         // shares of the columns that k_verify_t's blocks start with; 1: the chunk kernel's units
    const int more = few ? c.sms - rows : 0;
    auto warm = [&](const Mat* m, int parts) { return few ? Warm{m->w, std::min(m->N / 16, 1024 / parts), parts, m->K / GRP} : Warm{}; };   // 2 MB: 1 and 3 gain as much, 4.5 less
    // several cards: every kernel that waits for the others has such blocks. A part of a matrix takes tiles by its rows (run_product), their warps begin at quarters of the
    // columns; other units at the first
    const int idle = cards ? std::max(0, c.sms - rows) : 0;
    auto part_warm = [&](const Mat& m, int most) {
        const int parts = rows <= most ? 4 : 1, kb = std::min(WARM_KB, idle * WARM_BLOCK_KB);
        const int tiles = std::min(m.N / 16, kb / (2 * parts)), G = m.K / GRP;
        return tiles ? Warm{m.w, tiles, parts, G, std::clamp(kb / (2 * parts * tiles), 1, G / parts)} : Warm{};
    };
    auto act8 = [&](const int8_t* q, const float* s, const float* am) { return Act{q, s, R, nullptr, am, rows}; };
    auto part = [&](const Mat& m, const int* a, int per) { return cards ? rows_of(m, a[c.rank] * per, (a[c.rank + 1] - a[c.rank]) * per) : m; };   // per: matrix rows of 16 columns
    const int oc = cards ? sh.o[c.rank] * 16 : 0, gc = cards ? sh.glu[c.rank] * 16 : 0, dc = cards ? sh.down[c.rank] * 16 : 0;   // the first column of this card's part
    // the gates of this layer, of the next one, by tiles of card 1 in the launch of down in front of the layer: the same answer on all cards
    const bool by_tiles = r.half && !r.stream && r.gated && now.gates && p2p && !r.steer, tiles_now = by_tiles && r.started, tiles_next = by_tiles && r.into;
    if (c.nkv) {
        const RawForm raw = raw_form(c, r.gated);
        if (!r.started) product(c, rows_of(y.qkvg, raw.row0, raw.n), act_of(c.x, rows), E_BF, c.raw, raw.n, nullptr);
        AttRows a = r.att;
        if (r.gated) a.gate_in = gate_words(c, l), a.gate_tiles = tiles_now;
        if (r.front) a.keys = KEYS_REST, a.front_in = front.in[c.kv0], a.front_send = front.words, a.front_half = (size_t)GRAPH_ROWS * FRONT_B;
        attend(c, l, a, r.dec);
    } else if (r.gated && !tiles_now) {
        if (!r.stream || !r.started) for (int h = c.g0; h < c.g0 + c.gn; h++) product(c, rows_of(y.qkvg, h ? RAW - GATE_H : 0, GATE_H), act_of(c.x, rows), E_BF, c.raw + h * GATE_H, 2 * GATE_H, nullptr);
        maybe_late(c);
        if (order) note(c.s, "gates", {rect(c.raw + c.g0 * GATE_H, c.gn * GATE_H * 2, GATE_H * 4, rows, false)});
        auto to = [&](int h) { return h >= c.g0 && h < c.g0 + c.gn ? gate_words(key_card(h), l) : nullptr; };
        k_send_gates<<<rows, 512, 0, c.s>>>(c.raw, to(0), to(1), p2p ? nullptr : gate_words(c, l, true), rows, Warm{});
    }
    if (c.rank == 1 && r.front) front_launch(c, l, *r.front, nullptr, front.words, front.in, (size_t)GRAPH_ROWS * FRONT_B, rows, *r.fr);
    const Mat gate_rows = r.gated && c.gn ? rows_of(l + 1 < LAYERS ? c.layers[l + 1].qkvg : y.qkvg, c.g0 ? RAW - GATE_H : 0, GATE_H) : Mat{};   // of the next layer, the first ones this card needs
    if (r.stream) { stream_layer(c, l, r, next); return; }
    maybe_late(c);
    const size_t n = rows;
    const bool half = r.half;
    constexpr int late = 0, deep = 8, warm_o = WARM_KB, warm_d = WARM_KB;   // cycles; groups of columns; KB
    auto tiles = [&](const Mat& m) { const int n = early_tiles_of((rows + 7) / 8); return Tiles{m, (m.N / 16 + n - 1) / n, deep, late, now.help}; };
    auto behind = [&](const Mat& m, int kb, int most, int blocks) {   // the first weights of the kernel after the launch
        const int parts = rows <= most ? 4 : 1, k = std::min(kb, blocks * WARM_BLOCK_KB), n = std::min(m.N / 16, k / (2 * parts)), G = m.K / GRP;
        return n ? Warm{m.w, n, parts, G, std::clamp(k / (2 * parts * n), 1, G / parts)} : Warm{};
    };
    if (cards && order) note(c.s, "gathered o input", {rect(c.ao, 4096 * 2, 4096 * 2, n, false), rect(c.ao8, 4096, 4096, n, true), rect(c.ao_s, n * 4, (size_t)R * 4, 16, true), rect(c.amax_o, n * 4, 0, 1, true)});
    const Mat po = part(y.o, sh.o, 16), pg = part(y.glu, sh.glu, 32), pd = part(y.down, sh.down, 16);
    auto res = [&] { if (order) note(c.s, "gathered residual", {rect(c.y, HID * 2, HID * 2, n, false), rect(r.h, HID * 4, HID * 4, n, true), rect(c.x.q, HID, HID, n, true), rect(c.x.xs, n * 4, (size_t)R * 4, HID / GRP, true), rect(c.x.amax, n * 4, 0, 1, true)}); };
    Late apart;                                              // h: which groups of columns are here, and in which part the others come. Only if every card has whole groups
    if (half && now.apart) {
        uint8_t when[UN_COLS];
        const int G = FFN / GRP, W = GRP / 16;
        int at[NG_MAX + 1];
        bool whole = true;
        for (int g = 0; g <= ng; g++) at[g] = sh.glu[g] / W, whole &= sh.glu[g] % W == 0;
        late_when(when, G, ng, c.rank, at, at);
        if (whole) late_list(when, G, apart), apart.rest = c.ready + 4;
    }
    if (half) {                                              // the gathering, o and the residual behind it in one launch
        const Link lr = link(c, X_O, l, sh.o);
        const Tiles to = tiles(po);
        run_half<false, false, false>(c, Half{rows, l, c.ao, link(c, X_ATT, l, att_at), Link{}, c.ao8, c.ao_s, c.amax_o, R, to, lr, lr.in, r.h, r.src, y.post_att, y.pre_ffn, c.x, Steer{}, c.amax_f, Tiles{}, nullptr, c.scratch, Gate{c.ready, (unsigned)rows}, Gate{c.ready + 1, (unsigned)rows}, c.ready + 2, behind(pg, warm_o, 16, to.blocks), {}, apart});
        note_product(c, po, act8(c.ao8, c.ao_s, c.amax_o), E_BF, c.y + oc, HID, nullptr), res();
    } else {
    if (cards) k_quant_rows<<<rows + idle, 256, 0, c.s>>>(c.ao, 4096, link(c, X_ATT, l, att_at), c.ao8, c.ao_s, R, c.amax_o, rows, part_warm(po, 32));
    else if (!r.dec) k_quant<true><<<rows, 416, 0, c.s>>>(c.ao, 4096, c.ao8, c.ao_s, R, c.amax_o, nullptr);
    product(c, po, act8(c.ao8, c.ao_s, c.amax_o), E_BF, c.y + oc, HID, nullptr);
    maybe_late(c);
    res();
    if (cards) k_residual<true, false, true><<<g + idle, N_TH, 0, c.s>>>(c.y, r.h, r.src, rows, y.post_att, y.pre_ffn, c.x, Steer{}, l, link(c, X_O, l, sh.o), part_warm(pg, 16), c.amax_f);
    else k_residual<true, false><<<g + more, N_TH, 0, c.s>>>(c.y, r.h, r.src, rows, y.post_att, y.pre_ffn, c.x, Steer{}, l, Link{}, warm(&y.glu, p1), c.amax_f);
    }
    product(c, pg, act_of(c.x, rows), E_GLU, c.ffn + gc, FFN, c.amax_f);
    maybe_late(c);
    if (cards && order) note(c.s, "gathered down input", {rect(c.ffn, FFN * 2, FFN * 2, n, false), rect(c.ffn8, FFN, FFN, n, true), rect(c.ffn_s, n * 4, (size_t)R * 4, FFN / GRP, true), rect(c.amax_f, n * 4, 0, 1, true)});
    const Steer sr = r.steer ? Steer{r.steer, c.vectors, LAYERS} : Steer{};
    if (half) {                                              // the gathering, down, the residual behind it, and the next layer's first product
        const Link lr = link(c, X_DOWN, l, sh.down);
        const RawForm raw = raw_form(c, r.gated);
        const Mat after = r.into && c.nkv ? rows_of(c.layers[l + 1].qkvg, raw.row0, raw.n) : Mat{};
        const bool gates = tiles_next && !c.nkv;             // here: a card without K/V, whose next launch is o's and waits for the attention anyway
        const Mat then = l + 1 == LAYERS || after.N || gates ? Mat{} : c.nkv ? rows_of(c.layers[l + 1].qkvg, raw.row0, raw.n) : r.gated ? gate_rows : part(c.layers[l + 1].o, sh.o, 16);   // without a next product here
        const int per = early_tiles_of((rows + 7) / 8);
        const Tiles td = tiles(pd), tn = gates ? Tiles{c.layers[l + 1].qkvg, (GATE_TILES / KV_HEADS * c.gn + per - 1) / per, 2, late, now.help, GATE_TILES / KV_HEADS * c.g0, GATE_TILES / KV_HEADS * (c.g0 + c.gn)} : after.N ? tiles(after) : Tiles{};   // (2: L2 does not hold all of the gates' weights)
        const Half p{rows, l, c.ffn, link(c, X_FFN, l, sh.glu), link(c, X_TOP, l, nullptr), c.ffn8, c.ffn_s, c.amax_f, R, td, lr, lr.in, r.h, r.src, y.post_ffn, next, c.x, sr, nullptr, tn, c.raw, c.scratch, Gate{c.ready + 2, (unsigned)rows}, Gate{c.ready + 3, (unsigned)rows}, c.ready, then.N ? behind(then, warm_d, c.nkv || r.gated ? 24 : 32, td.blocks) : Warm{}, {gates ? gate_words(key_card(0), l + 1) : nullptr, gates ? gate_words(key_card(1), l + 1) : nullptr}, apart, now.space};
        if (gates && order) note(c.s, "gates of the next layer", {rect(c.x.q, HID, HID, n, false), rect(c.x.xs, n * 4, (size_t)R * 4, HID / GRP, false), rect(c.x.amax, n * 4, 0, 1, false)});
        if (r.steer) { if (after.N) run_half<true, true, true>(c, p); else run_half<true, true, false>(c, p); }
        else if (gates) run_half<true, false, 2>(c, p);
        else if (after.N) run_half<true, false, true>(c, p); else run_half<true, false, false>(c, p);
        note_product(c, pd, act8(c.ffn8, c.ffn_s, c.amax_f), E_BF, c.y + dc, HID, nullptr), res();
        if (after.N) note_product(c, after, act_of(c.x, rows), E_BF, c.raw, after.N, nullptr);
        return;
    }
    if (cards) k_quant8<<<rows + idle, 416, 0, c.s>>>(c.ffn, FFN, link(c, X_FFN, l, sh.glu), link(c, X_TOP, l, nullptr), c.ffn8, c.ffn_s, R, c.amax_f, rows, part_warm(pd, ng == 2 ? 24 : 16));
    else if (rows <= rows_cols) k_quant_cols<1><<<rows * (FFN / 512), 32, 0, c.s>>>(c.ffn, FFN, c.ffn8, c.ffn_s, R, c.amax_f, rows);   // by columns on all SMs: 2 us shorter; warming blocks beside it bring nothing
    else k_quant<true><<<rows + more, 416, 0, c.s>>>(c.ffn, FFN, c.ffn8, c.ffn_s, R, c.amax_f, nullptr, rows, warm(&y.down, 4));
    product(c, pd, act8(c.ffn8, c.ffn_s, c.amax_f), E_BF, c.y + dc, HID, nullptr);
    maybe_late(c);
    res();
    if (cards) {
        const Link lk = link(c, X_DOWN, l, sh.down);
        // what this card reads next: its part of qkvg; without a K/V head its part of o
        const Mat after = l + 1 == LAYERS ? Mat{} : c.nkv ? rows_of(c.layers[l + 1].qkvg, raw_form(c, r.gated).row0, raw_form(c, r.gated).n) : r.gated ? gate_rows : part(c.layers[l + 1].o, sh.o, 16);
        const Warm wm = part_warm(after, c.nkv || r.gated ? 24 : 32);
        if (r.steer) k_residual<true, true, true><<<g + idle, N_TH, 0, c.s>>>(c.y, r.h, r.src, rows, y.post_ffn, next, c.x, sr, l, lk, wm);
        else k_residual<true, false, true><<<g + idle, N_TH, 0, c.s>>>(c.y, r.h, r.src, rows, y.post_ffn, next, c.x, sr, l, lk, wm);
    } else if (r.steer) k_residual<true, true><<<g, N_TH, 0, c.s>>>(c.y, r.h, r.src, rows, y.post_ffn, next, c.x, sr, l, Link{});
    else k_residual<true, false><<<g + more, N_TH, 0, c.s>>>(c.y, r.h, r.src, rows, y.post_ffn, next, c.x, sr, l, Link{}, l + 1 < LAYERS ? warm(&c.layers[l + 1].qkvg, rows > 8 ? 1 : 2) : warm(&c.head, p1));
}
// The head over INT8 rows x: logits on card 0, from its row `first` on. Several cards: each computes its slice, card 0 gets the best tokens of the others
// (kernels/sample_cards.cuh)
void Engine::Impl::head_rows(Card& c, const Int8Rows& x, int rows, int first) {
    float* z = c.logits + (size_t)first * VOCAB;
    if (ng == 1) { product(c, c.head, act_of(x, rows), E_RAW, z, VOCAB, nullptr); return; }
    const int a = shares.head[c.rank], n = shares.head[c.rank + 1] - a;
    product(c, rows_of(c.head, a, n), act_of(x, rows), E_RAW, z + a, VOCAB, nullptr);
    maybe_late(c);
    const size_t T = rows, all = (size_t)VOCAB * 4;
    if (order && c.rank) note(c.s, "best tokens of a slice", {rect(z + a, (size_t)n * 4, all, T, false)});
    if (order && !c.rank) note(c.s, "best tokens into the rows", {rect(z + n, all - (size_t)n * 4, all, T, true)});
    if (c.rank) k_head_send<false><<<rows, S_TH, 0, c.s>>>(z, a, n, head_words.in[c.rank]);
    else k_head_fill<<<rows, S_TH, 0, c.s>>>(z, n, head_words, ng);
}
// The other cards' slices of the rows [first, first + n) of the last forward to card 0, for whoever needs every logit
void Engine::Impl::whole_rows(int first, int n) {
    std::vector<cudaEvent_t> came;
    on(c);
    const cudaEvent_t filled = mark(c, c.s);                 // k_head_fill writes the same columns
    for (int r = 1; r < ng; r++) {
        Card& k = cards[r];
        wait(k, k.xs, filled);
        const cudaEvent_t ready = mark(k, k.s);
        const int a = shares.head[r], m = shares.head[r + 1] - a;
        if (!m) continue;
        for (int i = first; i < first + n; i++) came.push_back(send(k, k.logits + (size_t)i * VOCAB + a, c, c.logits + (size_t)i * VOCAB + a, (size_t)m * 4, ready));
        wait(k, k.s, came.back());                           // its next step writes these rows
    }
    for (cudaEvent_t e : came) wait(c, c.s, e);
    on(c), submit_all();
}
// The head over the rows that `block` left in c.x: row want0 of the forward's wanted rows and those behind it
void Engine::Impl::head_of(Card& c, int rows, int want0) {
    head_rows(c, c.x, rows, want0);
    if (c.rank) return;
    if (c.zmax != c.x.amax) GL_CK(cudaMemcpyAsync(c.zmax + want0, c.x.amax, rows * sizeof(float), cudaMemcpyDeviceToDevice, c.s));
}

struct Engine::Impl::Step {
    std::vector<Run> runs;
    std::vector<int> sel;                                    // the wanted rows
    int T = 0, bound = 0;                                    // rows; of the tables
    int row0 = 0, want0 = 0;                                 // the first row and the first wanted one among those of the whole forward
    bool steered = false;                                    // a row has a vector: the residual kernel that looks at them
    bool fronted = false;                                    // card 1 computes the beginning of the global layers' sums
    std::vector<FrontRun> fr;                                // by run
    // trees of drafts (attention_plan.h): by run its rows' positions, branches and first copy; copies so far, the new branches that need the keys before
    // their first position; rows stored into one more copy
    struct Tree { std::vector<int> at; std::vector<AttBranch> br; int ver = 0; };
    std::vector<Tree> trees;
    int copies = 0;
    std::vector<RowPlace> forks;
    std::vector<int2> twice;
    // takes a run apart; returns the end of its positions. places: of the step's rows so far
    int add_tree(const Run& r, std::vector<RowPlace>& places) {
        Tree t;
        const int row0 = (int)places.size(), tile = r.pos / KT;
        t.ver = copies + 1;
        int end = r.pos + 1;
        for (int i = 0; i < r.n; i++) {
            const int q = r.parent ? r.parent[i] : i - 1;
            if (i ? q < 0 || q >= i : q != -1) throw std::runtime_error("forward: a tree's row must follow an earlier one");
            t.at.push_back(i ? t.at[q] + 1 : r.pos), end = std::max(end, t.at[i] + 1);
            if (!i) t.br.push_back({0, 0});
            else if (q != i - 1) {
                if (++copies > TREE_BRANCHES) throw std::runtime_error("forward: too many branches");
                t.br.push_back({i, 0});
                for (int k = q; k >= 0; k = r.parent[k]) twice.push_back({row0 + k, tail_word(copies, tile)});
                if (r.pos % KT) forks.push_back({r.slot, r.pos, r.pos, copies});
            }
            t.br.back().n++;
            places.push_back({r.slot, r.pos, t.at[i], t.br.size() > 1 ? copies : 0});
        }
        const bool forked = t.br.size() > 1;
        if (forked && (end - r.pos > KT || twice.size() > (size_t)MAX_TWICE || r.want != r.n || seg_tiles(true, r.pos) != seg_tiles(true, end - 1))) throw std::runtime_error("forward: a tree that is too deep, not wanted as a whole, or across a change of the segment length");
        trees.push_back(forked ? std::move(t) : Tree{});
        return end;
    }
};

// The tiles of private copies: before a step from the conversations (back = false), then an accepted branch into its own (true)
void Engine::Impl::tails(Card& c, const std::vector<RowPlace>& w, bool back) {
    if (w.empty() || !c.nkv) return;
    TailJobs q{};
    for (const RowPlace& x : w) {
        const Slot& s = c.slots.at(x.slot);
        q.j[q.n++] = {(uint64_t)s.rt, (uint64_t)s.pt, x.copy, x.first / KT, x.pos / KT - x.first / KT + 1, back};
    }
    maybe_late(c);
    if (order) {
        std::vector<Order::Use> u;
        for (const RowPlace& x : w) {
            const Slot& s = c.slots.at(x.slot);
            const size_t tb = c.nkv * tail_bytes(kv_set.win().wide);
            const KvForm &fw = kv_set.win(), &fg = kv_set.glob();
            u.push_back({c.att.tail + (size_t)(x.copy - 1) * tb, tb, !back});
            for (int t = x.first / KT; t <= x.pos / KT; t++) for (int h = c.kv0; h < c.kv0 + c.nkv; h++) {
                for (int l = 0; l < WINDOW_LAYERS; l++) u.push_back({c.att.pool + s.ring[ring_page(fw, l * KV_HEADS + h, t)] * PAGE_B + ring_byte(fw, l * KV_HEADS + h, t), (size_t)fw.tile_b, back});
                for (int l = 0; l < GLOBAL_LAYERS; l++) u.push_back({c.att.pool + s.pages[h][t / PAGE_TILES] * PAGE_B + ((size_t)l * PAGE_TILES + t % PAGE_TILES) * fg.tile_b, (size_t)fg.tile_b, back});
            }
        }
        order->launch(c.s, back ? "accepted branch into its conversation" : "private copies of branches", u);
    }
    const int grid = std::min(8 * c.sms, q.n * TAIL_TILES * LAYERS * c.nkv);
    if (kv_set.window == KV_BF16) k_tails<KV_BF16, KV_K4P><<<grid, 256, 0, c.s>>>(c.att, q);
    else if (kv_set.window == KV_K4) k_tails<KV_K4, KV_K4><<<grid, 256, 0, c.s>>>(c.att, q);
    else k_tails<><<<grid, 256, 0, c.s>>>(c.att, q);
}

// Every card's part of a step. All cards launch the same exchanges in the same order
void Engine::Impl::compute(Card& c, const Step& st) {
    const std::vector<Run>& runs = st.runs;
    const int T = st.T, nw = (int)st.sel.size();
    const bool cards = ng > 1, steered = st.steered;
    std::vector<AttRun> ar, as;
    char* th = next_tables(c);
    const StepTables H = tables(th, st.bound, segs_of(st.bound, most_sms)), D = tables(c.tables, st.bound, segs_of(st.bound, most_sms));
    int at = 0, ws = 0;
    const bool tree = !st.trees.empty();
    for (const Run& r : runs) {
        const Slot& s = c.slots.at(r.slot);
        if (tree) { const Step::Tree& t = st.trees[ar.size()]; ar.push_back({(uint64_t)s.rt, (uint64_t)s.pt, r.pos, r.n, false, t.at, t.br, t.ver}); }
        else ar.push_back({(uint64_t)s.rt, (uint64_t)s.pt, r.pos, r.n});
        for (int i = 0; i < r.n; i++) H.steer[at + i] = r.steer;
        for (int i = r.n - r.want; i < r.n; i++) H.steer_sel[ws++] = r.steer, as.push_back({(uint64_t)s.rt, (uint64_t)s.pt, r.pos + i, 1});
        memcpy(H.ids + at, r.ids, r.n * sizeof(int));
        at += r.n;
    }
    const bool gated = this->gated(T);
    const bool cut = nw < T;                                 // layer 51: rows without a wanted result only leave their K and V
    bool zero = false;
    if (!cut) as = ar;
    if (st.fronted) for (size_t i = 0; i < ar.size(); i++) ar[i].front = st.fr[i].halves, ar[i].front_most = st.fr[i].most;
    size_t bytes = H.plain;
    if (st.fronted && c.rank == 1) {
        const AttDims both{HEADS, KV_HEADS, HEADS / KV_HEADS};
        std::vector<AttRun> v = ar;
        for (size_t i = 0, k = 0; i < v.size(); k += st.fr[i++].at.size()) v[i].pt = (uint64_t)(D.copies + k), memcpy(H.copies + k, st.fr[i].at.data(), st.fr[i].at.size() * sizeof(uint32_t));
        const AttPlan p = att_plan(v, both, c.sms, true, true, MAX_PARTS, KEYS_FRONT);
        if (p.seg.size() > (size_t)H.segs || p.split.size() > (size_t)2 * st.bound || p.parts > MAX_PARTS) throw std::runtime_error("attention plan larger than its table");
        const auto t = att_tokens(v, both, [](int, int, int) { return 0u; });
        memcpy(H.off[1], p.off.data(), p.off.size() * sizeof(int)), memcpy(H.seg[1], p.seg.data(), p.seg.size() * sizeof(AttSeg)), memcpy(H.split[1], p.split.data(), p.split.size() * sizeof(AttSplit)), memcpy(H.tok, t.data(), t.size() * sizeof(AttTok));
        bytes = H.bytes;
    }
    const AttDims d{HEADS / KV_HEADS * c.nkv, c.nkv, HEADS / KV_HEADS};
    // decode form of the attention (writes the INT8 rows itself): every row tile must fit its last stage
    const bool dec = !cards && T * KV_HEADS <= 4 * c.sms, dec_sel = !cards && nw * KV_HEADS <= 4 * c.sms;
    if (c.nkv) {
        auto plan = [&](int i, const std::vector<AttRun>& rs, bool global, bool dc) {
            const AttPlan p = att_plan(rs, d, c.sms, global, dc || tree || gated, MAX_PARTS, i == 1 && st.fronted ? KEYS_REST : KEYS_ALL);   // a tree's rows are in two units each: their parts are always folded behind them. So are those whose gate is still on its way
            if (p.seg.size() > (size_t)H.segs || p.split.size() > (size_t)2 * st.bound || p.parts > MAX_PARTS) throw std::runtime_error("attention plan larger than its table");
            memcpy(H.off[i], p.off.data(), p.off.size() * sizeof(int));
            if (i < 2) H.off[i][c.sms + 3] = (int)st.twice.size();
            memcpy(H.seg[i], p.seg.data(), p.seg.size() * sizeof(AttSeg));
            memcpy(H.split[i], p.split.data(), p.split.size() * sizeof(AttSplit));
        };
        auto toks = [&](AttTok* o, const std::vector<AttRun>& rs, bool one) {
            const auto t = att_tokens(rs, d, [&](int r, int kv, int p) {
                if (kv >= c.nkv) return 0u;
                const Slot& s = c.slots[one ? slot_of(runs, st.sel[r]) : runs[r].slot];
                return s.pages[c.kv0 + kv][p / PAGE_POS];
            });
            memcpy(o, t.data(), t.size() * sizeof(AttTok));
        };
        // a round of one run: its window layers by k_winzero's plan (the table is the same for all of them). Several cards: those with one K/V head, bf16 rows, the gates from x or as
        // words of card 1 in either order. Fronts are the global layers' affair
        if (now.zero && !cut && (cards ? c.nkv == 1 && !st.fronted : dec) && runs.size() == 1 && T <= now.zero && H.wz) {
            AttRun w = ar[0];
            w.front = 0;
            zero = wz_plan(w, runs[0].parent, (int)st.twice.size(), c.slots.at(runs[0].slot).ring.data(), KV_HEADS, c.kv0, c.nkv, HEADS / KV_HEADS, c.sms, zero_rt, zero_ga, *H.wz);
        }
        if (!zero || zero_lo > 0 || zero_hi < WINDOW_LAYERS) plan(0, ar, false, dec);
        plan(1, ar, true, dec), toks(H.tok, ar, false);
        if (zero && !zero_told) zero_told = true, fprintf(stderr, "[glimmer] window attention of a round of one run: k_winzero (GLIMMER_ZERO=%d; first at %d rows, %d pieces a K/V head)\n", now.zero, T, H.wz->np / c.nkv);
        if (cut && nw) plan(2, as, true, dec_sel), toks(H.tok_sel, as, true);
    }
    memcpy(H.sel, st.sel.data(), nw * sizeof(int));
    memset(H.off0, 0, (c.sms + OFF_X) * sizeof(int)), H.off0[c.sms + 2] = T;
    memcpy(H.twice, st.twice.data(), st.twice.size() * sizeof(int2));
    *H.before = c.rows_before, c.rows_before = T;
    upload(c, th, c.tables, bytes);
    const PlanAt fp{D.off[1], D.seg[1], D.split[1], D.tok};
    tails(c, st.forks, false);

    const int blocks = std::min(T, 2 * c.sms);
    auto rows_in = [&](int i, int rows, const AttTok* tk, const int* src, bool dc) {
        const RawForm raw = raw_form(c, gated);
        const AttRows a{c.raw, raw.n, raw.at, d, c.kv0, D.off[i], D.seg[i], D.split[i], tk, c.rope, c.ao + c.kv0 * (HEADS / KV_HEADS * HD), 4096, c.amax_o};
        Rows r{rows, c.h, src, a, dc, !steered ? nullptr : src ? D.steer_sel : D.steer, gated};
        r.att.twice = D.twice;
        if (i == 1 && st.fronted) r.front = &fp, r.fr = &st.fr;
        if (i == 0 && zero) r.att.zero = D.wz;
        if (order) r.att.rows = rows, r.att.kv = kv_uses(c, i ? 3 : 0, st, 0, T, true);   // what a layer of this kind reads and writes: its tiles are checked as one
        return r;
    };
    auto launch = [&] {
        const size_t t = T;
        if (order) note(c.s, "embedding", {{c.h, t * HID * 4, true}, {c.x.q, t * HID, true}, rect(c.x.xs, t * 4, (size_t)c.x.lds * 4, HID / GRP, true), {c.x.amax, t * 4, true}, {c.rope, c.nkv ? t * 32 * 16 : 0, true}});
        k_embed<<<blocks, N_TH, 0, c.s>>>(c.emb, D.ids, T, c.layers[0].in, c.h, c.x);
        if (c.nkv) k_rope<<<std::min(T, 8 * c.sms), 32, 0, c.s>>>(D.tok, c.inv, c.rope, T);
        const bool stream = streamed(T), chain = stream || halved(T);   // as one launch or in halves: a layer's last launch has the next one's first product
        for (int l = 0; l + 1 < LAYERS; l++) {
            Rows r = rows_in(is_global(l), T, D.tok, nullptr, dec);
            r.half = chain, r.stream = stream, r.started = chain && l, r.into = chain && (l + 2 < LAYERS || !cut);
            block(c, l, r, c.layers[l + 1].in);
            if (cards && !p2p && l == 0) k_clear<<<16, 256, 0, c.s>>>(own_words(c, -1), T, D.before, 0);   // rows of a larger step before; every card has read them
            if (tap_of(l) >= 0 && c.d.on && order) note(c.s, "drafter's input", {{c.h, t * HID * 4, false}, rect(c.tap + ((size_t)st.row0 * TAPS + tap_of(l)) * HID, HID * 2, TAPS * HID * 2, t, true)});
            if (tap_of(l) >= 0 && c.d.on) k_tap<<<blocks, N_TH, 0, c.s>>>(c.h, T, tap_of(l), c.tap + (size_t)st.row0 * TAPS * HID);
        }
        const int L = LAYERS - 1;
        if (!cut) {
            Rows r = rows_in(1, T, D.tok, nullptr, dec);
            r.half = r.started = chain, r.stream = stream;
            block(c, L, r, c.final_norm);
        } else {
            if (c.nkv) {
                const int own = KV_ROWS / KV_HEADS * c.nkv;  // k and v of its own heads
                product(c, rows_of(c.layers[L].qkvg, KV_AT + c.kv0 * KV_ROWS / KV_HEADS, own), act_of(c.x, T), E_BF, c.raw, own, nullptr);
                attend(c, L, {c.raw, own, RAW_KV[c.nkv == 2 ? 2 : 0], {0, c.nkv, HEADS / KV_HEADS}, c.kv0, D.off0, D.seg[1], D.split[1], D.tok, c.rope, c.ao, 4096, c.amax_o}, false);
            }
            if (nw) {
                if (order) note(c.s, "wanted rows' input", {{c.h, t * HID * 4, false}, {c.x.q, (size_t)nw * HID, true}, {c.x.amax, (size_t)nw * 4, true}});
                k_residual<false, false><<<std::min(nw, 2 * c.sms), N_TH, 0, c.s>>>(nullptr, c.h, D.sel, nw, nullptr, c.layers[L].in, c.x, Steer{}, L, Link{});
                // The words of the rows for which this layer has no exchange, of the layer before the last. Those that a layer reads before its largest values are cleared in front of this
                // one: the next step may read them on another card before it hears from this card again. Everybody has read them
                auto clear = [&](Part p) { if (cards && !p2p) { maybe_late(c); k_clear<<<16, 256, 0, c.s>>>(own_words(c, L, TARGET, p), nw, nullptr, T); } };
                clear(EARLY);
                Rows r = rows_in(2, nw, D.tok_sel, D.sel, dec_sel);
                r.stream = stream && streamed(nw), r.half = chain && (r.stream || halved(nw));   // (its own rows decide)
                block(c, L, r, c.final_norm);
                clear(LATE);
            }
        }
        if (nw) head_of(c, nw, st.want0);
    };
    if (T <= GRAPH_ROWS && !cut && !st.row0) replay(c, T + 1000 * steered + 2000 * st.fronted + (streamed(T) || (halved(T) && (now.apart || now.gates || now.help)) ? 4000 * (1 + variant(now)) : 0) + (zero ? 1 << 24 : 0), launch); else launch();
    GL_CK(cudaGetLastError());
}

void Engine::Impl::forward(const std::vector<Run>& runs) {
    Step st;
    int rows = 0;
    nwant = 0;
    const bool tree = std::any_of(runs.begin(), runs.end(), [](const Run& r) { return r.parent; });
    places.clear();
    for (const Run& r : runs) {
        const int end = tree && r.n > 0 ? st.add_tree(r, places) : r.pos + r.n;
        if (r.n <= 0 || r.pos < 0 || end > c.slots.at(r.slot).n || r.want > r.n || rows + r.n > cfg.max_rows) throw std::runtime_error("forward: run outside its slot or the step");
        if (r.steer.vec >= 0 && !c.vectors) throw std::runtime_error("forward: no steering vectors are loaded");
        rows += r.n, nwant += r.want;
        if (front.can) for (int h = 0; h < KV_HEADS; h++) for (int i = r.pos / PAGE_POS; i <= (end - 1) / PAGE_POS; i++) { Card& k = key_card(h); k.pool.written(k.slots[r.slot].pages[h][i]); }   // copies of these pages are outdated
        if (!*slabs && tower.v) for (int i = 0; i < r.n; i++) if (r.ids[i] >= IMG_TOKEN) *slabs = tower.v->slabs();   // never moves again
    }
    if (nwant > logit_rows) throw std::runtime_error("forward: more wanted rows than the logits buffer holds");
    if (!st.copies) st.trees.clear();
    else if (rows > GRAPH_ROWS || nwant < rows) throw std::runtime_error("forward: a tree in a step that is too large, or with rows that nobody wants");
    step_rows = rows;
    if (!rows) return;
    last_ranges.clear();
    // one card: everything at once; several: gathered steps of up to X_ROWS rows
    const bool ranges = ng > 1 && rows >= now.ranges && whole_cards();
    const int most = ng > 1 && !ranges ? X_ROWS : cfg.max_rows;
    auto flush = [&] {
        st.bound = st.T <= 64 ? 64 : st.T <= 256 ? 256 : cfg.max_rows;
        if (ranges) { forward_ranges(st); return; }
        st.fronted = step_fronts(st, st.fr);
        if (ng > 1 && st.sel.empty()) st.runs.back().want = 1, st.sel.push_back(st.T - 1);   // the last layer's exchanges keep their turns (Link::old); its result is overwritten
        each([&](Card& k) { compute(k, st); });
        st.row0 += st.T, st.runs.clear(), st.sel.clear(), st.T = 0, st.steered = false;
    };
    for (const Run& r : runs)
        for (int i = 0; i < r.n;) {
            const int n = std::min(r.n - i, most - st.T), want = std::max(0, i + n - (r.n - r.want));
            Run p = r;
            p.pos += i, p.ids += i, p.n = n, p.want = std::min(want, n);
            for (int k = n - p.want; k < n; k++) st.sel.push_back(st.T + k);
            st.runs.push_back(p), st.steered |= r.steer.vec >= 0;
            if (ng > 1 && !ranges) synced[r.slot] = std::min(synced[r.slot], p.pos);   // a card has the window rows of its own K/V head only
            st.T += n, i += n;
            if (st.T == most && !ranges) { const int w = (int)st.sel.size(); flush(), st.want0 += w; }
        }
    if (st.T) flush();
}

}  // namespace gl
