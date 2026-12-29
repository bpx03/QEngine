// The attention kernel of Muse Glimmer 1.5 (src/models/glimmer/kernels/attention.cuh), its own source, on the CPU (tests/cuda_host). No GPU:
//   F="-std=c++20 -O2 -g -w -no-pie -mf16c -mfma -ffp-contract=off -fsanitize=kernel-address --param asan-instrumentation-with-call-threshold=0 --param asan-stack=0 --param asan-globals=0"
//   g++ $F -Itests/cuda_host -o /tmp/gatt tests/glimmer_att_host.cpp && /tmp/gatt
// 1. The same tokens in steps of different make-up, with both K/V heads or one, gates of this card or another (its words in the order of threads and of tiles), the first key segments on another
//    card: equal bits. And the values against the same attention in fp64 over K and V as the format holds them.
// 2. No two warps use the same bytes of shared memory without a barrier between them.
// 3. No instruction in the loops over the tiles takes more cycles of shared memory than its bytes need (banks).
#include <cuda_runtime.h>
#include <numeric>
#include "../src/models/glimmer/kernels/attention_moves.cuh"
#include "../src/models/glimmer/kernels/attention_wide.cuh"

using namespace gl;
#ifndef KV_BITS                                               // GLIMMER_KV: 8, 16, 4. Three programs: g++ .. -DKV_BITS=16
#define KV_BITS 8
#endif
constexpr int FW = KV_BITS == 16 ? KV_BF16 : KV_BITS == 4 ? KV_K4 : KV_I8, FG = KV_BITS == 16 ? KV_K4P : KV_K4;
constexpr KvForm WIN_FORM = KV_FORM[FW], GLOB_FORM = KV_FORM[FG];
constexpr bool WIDE = WIN_FORM.wide;
template <bool GLOB> constexpr int TH = F_TH<GLOB ? FG : FW>;
template <bool GLOB, bool DEC, int GIN = 0, int KEYS = KEYS_ALL> void k_att(const AttP a) { k_attention<GLOB, DEC, GIN, KEYS, GLOB ? FG : FW>(a); }
constexpr int NQ = 32, LDX = 8704, COPIES = 6, MAXPART = 2048, QCAP = 512;
static int SM = 6, bad = 0;                                   // blocks: OS threads. A decode step's last stage has room for 4 row tiles a block: 12 tokens
#define CHECK(ok, ...) do { if (!(ok)) { if (++bad < 200) printf(__VA_ARGS__); } } while (0)

template <class T> struct Mem : std::vector<T> { using std::vector<T>::vector; };
struct World {                                               // one conversation, one layer of each kind
    Mem<uint16_t> x; Mem<char> pool, q8, part, fold, tail, gates, front[2], words; Mem<float> qs, amax, ys; Mem<uint16_t> y; Mem<int8_t> yq; Mem<uint32_t> pt, ring, copies;
    AttP a{};
    explicit World(int tokens) {
        const int np = tokens / PAGE_POS + 1;
        x.resize((size_t)QCAP * LDX), pool.resize((size_t)(2 * np + ring_pages(WIN_FORM, 2)) * PAGE_B), q8.resize((size_t)2 * QCAP * W_QB), qs.resize((size_t)2 * QCAP * 16), part.resize((size_t)MAXPART * PART_B), fold.resize(fold_bytes(SM));
        tail.resize((size_t)COPIES * 2 * tail_bytes(WIDE)), amax.resize(QCAP), ys.resize((size_t)16 * QCAP), y.resize((size_t)QCAP * 4096), yq.resize((size_t)QCAP * 4096), gates.resize((size_t)QCAP * 2 * 4096);
        for (auto& f : front) f.resize((size_t)QCAP * FRONT_B * 2, (char)0xff);
        words.resize((size_t)QCAP * 32 * 256, (char)0xff);
        pt.resize(2 * PT_N);
        for (int i = 0; i < ring_pages(WIN_FORM, 2); i++) ring.push_back(2 * np + i);
        for (int i = 0; i < np; i++) pt[i] = 2 * i, pt[PT_N + i] = 2 * i + 1, copies.push_back(2 * i), copies.push_back(2 * i + 1);
        std::mt19937_64 r(3);
        for (size_t i = 0; i + 8 <= pool.size(); i += 8) { const uint64_t v = r(); memcpy(&pool[i], &v, 8); }   // pages hold old data of any kind
        a.x = (const bf16*)x.data(), a.ldx = LDX, a.at = {{0, 16}, {36, 52}, {32, 33}, {34, 35}}, a.d = {NQ, 2, 16}, a.kv0 = 0, a.nkv = 2, a.layer = 0, a.pool = pool.data();
        a.q8 = q8.data(), a.qs = qs.data(), a.qcap = QCAP, a.part = part.data(), a.fold = fold.data(), a.y = (bf16*)y.data(), a.ldy = 4096, a.amax = amax.data(), a.yq = yq.data(), a.ys = ys.data(), a.lds = QCAP;
        a.qscale = 3.87f * A_LOG, a.gate = true, a.gate_in = nullptr, a.gate_clear = true, a.qn = a.kn = nullptr, a.tail = tail.data();
    }
};
// the raw rows of a token: 68 pieces of 128 values. Keys and queries share a part, so that weights differ
static void row(int kind, int pos, unsigned text, uint16_t* o) {
    std::mt19937 r(pos * 7919u + kind * 104729u + text * 1299709u);
    auto u = [&] { return (int)(r() >> 8) * (1.f / (1 << 23)) - 1.f; };
    for (int p = 0; p < 68; p++) for (int d = 0; d < HD; d++) o[p * HD + d] = __float2bfloat16_rn((u() + u()) * (p == 32 || p == 33 ? 1.5f : 1.f) + (p < 34 ? 0.35f * sinf(d * (1.f + (pos >> 5) % 5)) : 0.f)).x;
}
struct Step { std::vector<AttRun> runs; std::vector<unsigned> text; std::vector<int2> twice; };   // text: by row, which token (a tree has wrong ones)
struct Form { bool dec = false, gin = false; int kv0 = 0, nk = 2, front = 0; bool apart = false; };   // front: so many halves of key segments as another card computes them; apart: tiles and folds in two launches, as in prompt chunks. Else q and fronts travel as words
struct Out { std::vector<uint16_t> y; std::vector<int8_t> q; std::vector<float> am; AttPlan p; };
static onhost::Report* watch = nullptr;
static unsigned seed = 1;
static long arms = 0, by_tiles = 0;                           // by_tiles: steps with gates in the order of tiles

static Out run(World& w, int kind, Step s, const Form& f, bool store = false) {
    for (AttRun& r : s.runs) r.front = f.front;
    AttP a = w.a;
    Out o;
    a.d = {16 * f.nk, f.nk, 16}, a.kv0 = f.kv0;
    if (f.nk == 1) a.at = f.kv0 ? AttAt{{16}, {52}, {33}, {35}} : AttAt{{0}, {36}, {32}, {34}};
    if (store) a.d.nq = 0;
    const bool tree = std::any_of(s.runs.begin(), s.runs.end(), [](const AttRun& r) { return !r.br.empty(); });
    o.p = att_plan(s.runs, {16 * f.nk, f.nk, 16}, SM, kind, f.dec || tree || f.gin, MAXPART, f.front ? KEYS_REST : KEYS_ALL);
    std::vector<int> off = o.p.off;
    if (store) std::fill(off.begin(), off.begin() + SM + 2, 0);
    off[SM + 3] = (int)s.twice.size();
    const auto tok = att_tokens(s.runs, a.d, [&](int, int kv, int p) { return w.pt[(size_t)(f.kv0 + (f.nk == 1 ? 0 : kv)) * PT_N + p / PAGE_POS]; });
    const int T = (int)tok.size();
    std::vector<float4> rope;
    for (int t = 0; t < T; t++) {
        row(kind, tok[t].pos, s.text.empty() ? 0 : s.text[t], &w.x[(size_t)t * LDX]);
        for (int i = 0; i < 32; i++) { const float p = tok[t].pos * powf(500000.f, -4.f * i / HD), q = tok[t].pos * powf(500000.f, -(4.f * i + 2) / HD); rope.push_back({cosf(p), sinf(p), cosf(q), sinf(q)}); }
    }
    a.off = off.data(), a.seg = o.p.seg.data(), a.split = o.p.split.data(), a.tok = tok.data(), a.rope = rope.data(), a.twice = s.twice.data();
    onhost::Report quiet, &rep = watch ? *watch : quiet;
    if (f.gin) {
        a.gate_in = w.gates.data();
        std::fill(w.gates.begin(), w.gates.end(), (char)0xff);
        std::vector<uint16_t> g((size_t)T * 4096);
        for (int t = 0; t < T; t++) memcpy(&g[(size_t)t * 4096], &w.x[(size_t)t * LDX + 36 * HD], 8192);
        onhost::Report none;
        onhost::launch(SM, 512, [&] { for (int t = blockIdx.x; t < T; t += SM) { const onhost::Dim b = blockIdx; blockIdx.x = t; k_send_gates((const bf16*)g.data(), w.gates.data(), w.gates.data(), nullptr, T, Warm{}); blockIdx = b; __syncthreads(); } }, none);
    }
    std::fill(w.y.begin(), w.y.begin() + (size_t)T * 4096, 0x7fc0), std::fill(w.yq.begin(), w.yq.begin() + (size_t)T * 4096, -128);
    auto go = [&](int th, auto kernel) { const bool ok = onhost::launch(SM, th, [&] { kernel(a); }, rep, watch != nullptr, seed++); CHECK(ok, "the launch did not end: %s\n", rep.fault.c_str()); };
    if (f.front) {
        AttP b = a;                                           // the other card: both K/V heads, rows of q only
        std::vector<AttRun> v = s.runs;
        for (AttRun& r : v) r.pt = (uint64_t)w.copies.data();
        const AttPlan p = att_plan(v, {32, 2, 16}, SM, true, true, MAXPART, KEYS_FRONT);
        a.front_half = b.front_half = (size_t)QCAP * FRONT_B, a.front_send = nullptr, b.front_words = nullptr;
        if (!f.apart) {                                       // what the cards with the K/V heads send
            b.front_words = w.words.data();
            for (int t = 0; t < T; t++) for (int h = 0; h < 32; h++) for (int l = 0; l < 32; l++) {
                const uint32_t* x = reinterpret_cast<const uint32_t*>(&w.x[(size_t)t * LDX + h * HD]);
                reinterpret_cast<uint2*>(w.words.data())[((size_t)t * 32 + h) * 32 + l] = make_uint2(filled(x[l]), filled(x[l + 32]));
            }
        }
        b.d = {32, 2, 16}, b.at = {{0, 16}, {}, {}, {}}, b.kv0 = 0, b.x = nullptr, b.y = nullptr, b.amax = nullptr, b.gate = false;
        b.off = p.off.data(), b.seg = p.seg.data(), b.split = p.split.data(), b.front_q[0] = b.front_q[1] = a.x, b.front_out[0] = w.front[0].data(), b.front_out[1] = w.front[1].data();
        CHECK(!p.split.empty(), "a front without a segment\n");
        CHECK(onhost::launch(SM, TH<true>, [&] { k_att<true, false, false, KEYS_FRONT>(b); }, rep, watch != nullptr, seed++), "the front's launch did not end: %s\n", rep.fault.c_str());
        a.front_in = w.front[f.kv0].data(), a.front_clear = !f.apart;
        std::vector<int> tiles = off, folds(off.size(), 0);
        if (f.apart) {
            tiles[SM + 1] = 0, folds[SM + 1] = off[SM + 1];
            a.off = tiles.data(), go(TH<true>, k_att<true, false>), a.off = folds.data();
        }
        if (!f.apart) {
            long left = 0; for (size_t i = 0; i < w.words.size(); i++) left += w.words[i] != (char)0xff;
            CHECK(!left, "%ld bytes of the q rows are still there for the next launch\n", left);
            a.front_send = w.words.data();
        }
        if (f.gin) go(TH<true>, k_att<true, false, true, KEYS_REST>); else go(TH<true>, k_att<true, false, false, KEYS_REST>);
        if (!f.apart) { long left = 0; const uint32_t* q = reinterpret_cast<const uint32_t*>(a.front_in); for (size_t i = 0; i < w.front[0].size() / 4; i++) left += q[i] != EMPTY16; CHECK(!left, "%ld words of the fronts are still there for the next launch\n", left); }
        if (!f.apart) {                                       // the q rows it has sent on its way are those of its K/V head
            long d = 0;
            for (int t = 0; t < T; t++) for (int h = 0; h < 32; h++) for (int l = 0; l < 32; l++) {
                const uint32_t* x = reinterpret_cast<const uint32_t*>(&w.x[(size_t)t * LDX + h * HD]);
                const uint2 q = reinterpret_cast<uint2*>(w.words.data())[((size_t)t * 32 + h) * 32 + l];
                const bool own = h / 16 == f.kv0;
                d += own ? q.x != filled(x[l]) || q.y != filled(x[l + 32]) : q.x != EMPTY16 || q.y != EMPTY16;
            }
            CHECK(!d, "%ld words of q sent wrong\n", d);
            std::fill(w.words.begin(), w.words.end(), (char)0xff);
        }
        for (auto& q : w.front) std::fill(q.begin(), q.end(), (char)0xff);
    } else if (!kind) { if (f.dec) go(TH<false>, k_att<false, true>); else if (f.gin) go(TH<false>, k_att<false, false, true>); else go(TH<false>, k_att<false, false>); }
    else { if (f.dec) go(TH<true>, k_att<true, true>); else if (f.gin) go(TH<true>, k_att<true, false, true>); else go(TH<true>, k_att<true, false>); }
    if (f.gin && !f.front && T <= X_ROWS) {                  // once more with the gates in the order in which tiles send them (step_half.cuh, gate_tile)
        const std::vector<uint16_t> y(w.y.begin(), w.y.begin() + (size_t)T * 4096);
        const std::vector<float> am(w.amax.begin(), w.amax.begin() + T);
        long left = 0; const uint32_t* q = reinterpret_cast<const uint32_t*>(w.gates.data());
        for (size_t i = 0; i < w.gates.size() / 4; i++) left += q[i] != EMPTY16;
        for (int tk = 0; tk < T; tk++) for (int tile = 0; tile < 256; tile++) memcpy(&w.gates[gate_at(tile, tk)], &w.x[(size_t)tk * LDX + 36 * HD + tile * 16], 32);
        std::fill(w.y.begin(), w.y.begin() + (size_t)T * 4096, 0x7fc0);
        a.gate_tiles = true;
        if (kind) go(TH<true>, k_att<true, false, 2>); else go(TH<false>, k_att<false, false, 2>);
        CHECK(std::equal(y.begin(), y.end(), w.y.begin()) && std::equal(am.begin(), am.end(), w.amax.begin()), "%s, %d K/V heads from %d: other bits with the gates in the order of tiles\n", kind ? "global" : "window", f.nk, f.kv0);
        long rest = 0;
        for (int tk = 0; tk < T; tk++) for (int tile = 0; tile < 256; tile++) if (f.nk == 2 || tile / 128 == f.kv0) for (int i = 0; i < 8; i++) rest += q[gate_at(tile, tk) / 4 + i] != EMPTY16;
        CHECK(!rest, "%ld gate words of tiles are still there for the next launch\n", rest);
        CHECK(left == (f.nk == 2 ? 0 : (long)T * 1024), "%ld gate words in the order of threads are still there for the next layer\n", left);   // (one head reads only its own)
        by_tiles++;
    }
    if (store) return o;
    o.am.assign(w.amax.begin(), w.amax.begin() + T);
    o.y.assign(w.y.begin(), w.y.begin() + (size_t)T * 4096);
    o.q.assign(w.yq.begin(), w.yq.begin() + (size_t)T * 4096);
    if (!f.dec) for (int t = 0; t < T; t++) {                 // as k_quant8 makes them
        const float inv = 1.f / a8_scale(o.am[t]);
        for (int k = 0; k < 4096; k++) o.q[(size_t)t * 4096 + x_pos(k)] = (int8_t)a8(__uint_as_float((uint32_t)o.y[(size_t)t * 4096 + k] << 16), inv);
    }
    return o;
}
static AttRun chain(World& w, int kind, int pos, int n) { return {(uint64_t)w.ring.data(), (uint64_t)w.pt.data(), pos, n}; }
static void history(World& w, int kind, int from, int to) { for (int p = from; p < to; p += 256) run(w, kind, {{chain(w, kind, p, std::min(256, to - p))}}, {}, true); }
// k_tails, layer 0: the tiles from position pos on into private copies, of a card with both K/V heads or only `head`
static void tails(World& w, int kind, int pos, int copies, int head = -1) {
    for (int c = 0; c < copies; c++) for (int kv = std::max(head, 0); kv < (head < 0 ? 2 : head + 1); kv++) for (int i = 0; i < TAIL_TILES; i++) {
        const int tile = pos / KT + i;
        char* to = w.tail.data() + (size_t)(head < 0 ? c * 2 + kv : c) * tail_bytes(WIDE) + (kind ? (size_t)TAIL_TILES * WINDOW_LAYERS * tail_place(WIDE) + (size_t)i * T4_B : (size_t)i * tail_place(WIDE));
        memcpy(to, kind ? &w.pool[w.pt[(size_t)kv * PT_N + tile / PAGE_TILES] * PAGE_B + (size_t)(tile % PAGE_TILES) * T4_B] : &w.pool[w.ring[ring_page(WIN_FORM, kv, tile)] * PAGE_B + ring_byte(WIN_FORM, kv, tile)], (kind ? GLOB_FORM : WIN_FORM).tile_b);
    }
}
// a tree of 12 rows with the text's rows 0 .. 3 in its first chain, 4 .. 7 in a branch behind row 3, and wrong tokens elsewhere, as Step::add_tree makes one
static Step tree(World& w, int kind, int pos, std::vector<int>& path) {
    const std::vector<std::pair<int, int>> br = {{3, 4}, {0, 1}, {2, 1}};
    Step s;
    AttRun r = chain(w, kind, pos, 6);
    r.ver = 1;
    for (int i = 0; i < 6; i++) r.at.push_back(pos + i), s.text.push_back(i < 4 ? 0 : 1);
    r.br.push_back({0, 6});
    int copy = 0;
    for (const auto& [at, n] : br) {
        r.br.push_back({r.n, n}), copy++;
        for (int i = 0; i < n; i++) r.at.push_back(pos + at + 1 + i), s.text.push_back(copy == 1 ? 0 : 1 + copy);
        for (int k = at; k >= 0; k--) s.twice.push_back({k, tail_word(copy, pos / KT)});
        r.n += n;
    }
    tails(w, kind, pos, copy);
    path = {0, 1, 2, 3, 6, 7, 8, 9};
    s.runs = {r};
    return s;
}
static void same(const char* what, int kind, int pos, const Out& ref, const std::vector<int>& rows, const Out& o, const Form& f, int first = 0) {   // rows: of o; row i is the text's row first + i
    long d = 0;
    for (size_t i = 0; i < rows.size(); i++) {
        const size_t p = (size_t)(first + i) * 4096, q = (size_t)rows[i] * 4096;
        if (f.nk == 1) { for (int k = 0; k < 2048; k++) d += o.y[q + k] != ref.y[p + f.kv0 * 2048 + k]; continue; }   // (its columns begin at y)
        for (int k = 0; k < 4096; k++) d += o.q[q + k] != ref.q[p + k];
        if (!f.dec) for (int k = 0; k < 4096; k++) d += o.y[q + k] != ref.y[p + k];
        d += o.am[rows[i]] != ref.am[first + i];
    }
    arms++;
    CHECK(!d, "%s at %d, %s: %ld values differ\n", kind ? "global" : "window", pos, what, d);
}
static std::vector<int> count(int from, int n) { std::vector<int> v(n); std::iota(v.begin(), v.end(), from); return v; }

// random steps: conversations, chains and trees at random positions, against the same rows with the work cut for another number of blocks
static void random_steps(World& w, int top, int steps) {
    std::mt19937 rnd(17);
    auto R = [&](int a, int b) { return a + (int)(rnd() % (unsigned)(b - a + 1)); };
    for (int i = 0; i < steps; i++) {
        Step s;
        int left = 6 * SM, ver = 1;
        while (left > 0 && (int)s.runs.size() < 5) {
            const int n = std::min(left, R(0, 3) ? R(1, 6) : R(7, 40)), at = (int)s.text.size();
            AttRun a = chain(w, 1, R(0, 3) ? R(0, top - 40) : R(0, 200), n);
            if (std::any_of(s.runs.begin(), s.runs.end(), [&](const AttRun& o) { return abs(o.pos - a.pos) < 64; })) continue;   // (all share their pages: no position is written twice)
            std::vector<int> up;                             // the row before, by row
            if (n <= 20 && R(0, 2) && seg_tiles(true, a.pos) == seg_tiles(true, a.pos + n)) {   // a tree; what its private copies hold is old data, the same for both runs
                a.ver = ver;
                for (int k = 0; k < n; k++) {
                    const int q = !k ? -1 : R(0, 2) || ver > COPIES ? k - 1 : R(0, k - 1);
                    a.at.push_back(k ? a.at[q] + 1 : a.pos), up.push_back(q);
                    if (!k || q != k - 1) { a.br.push_back({k, 0}); if (k) { for (int u = q; u >= 0; u = up[u]) s.twice.push_back({at + u, tail_word(ver, a.pos / KT)}); ver++; } }
                    a.br.back().n++;
                }
            }
            for (int k = 0; k < n; k++) s.text.push_back(R(0, 1));
            s.runs.push_back(a), left -= n + R(0, 20);
        }
        const int nk = R(1, 2), h = nk == 1 ? R(0, 1) : 0;
        const Out a = run(w, 1, s, {false, false, h, nk});
        SM = 3;
        att_set.shared = R(0, 1);
        const Out b = run(w, 1, s, {false, false, h, nk});
        SM = 6, att_set.shared = true;
        arms++;
        CHECK(a.y == b.y && a.am == b.am, "random step %d of %zu conversations, %d K/V heads: other bits on another number of blocks\n", i, s.runs.size(), nk);
    }
}
static void bits(World& w, int kind, int pos, bool few = false) {
    const int N = 10;                                        // rows of the text
    const Form chunk{}, dec{true};
    const Out ref = run(w, kind, {{chain(w, kind, pos, N)}}, chunk);
    long finite = 0; for (uint16_t v : ref.y) finite += (v & 0x7f80) != 0x7f80;
    CHECK(finite == (long)ref.y.size(), "%ld of %zu values are finite\n", finite, ref.y.size());
    auto others = [&](bool front) { Step s; if (front) s.runs = {chain(w, kind, pos / 2, 2), chain(w, kind, pos, N)}; else s.runs = {chain(w, kind, pos, N), chain(w, kind, pos / 3, 2)}; return s; };
    {
        auto arm = [&](const std::string& n, const Step& s, const Form& f, const std::vector<int>& rows, int first = 0) { same(n.c_str(), kind, pos, ref, rows, run(w, kind, s, f), f, first); };
        const Step self{{chain(w, kind, pos, N)}};
        arm("decode step", self, dec, count(0, N));
        arm("decode step, another conversation in front", others(true), dec, count(2, N));
        arm("decode step, another one behind", others(false), dec, count(0, N));
        if (!few) arm("prompt chunk of 90", {{chain(w, kind, pos, 90)}}, chunk, count(0, N));
        if (!few) arm("prompt chunk, 3 tokens in front", {{chain(w, kind, pos - 3, N + 3)}}, chunk, count(3, N));
        arm("one row", {{chain(w, kind, pos + 7, 1)}}, dec, {0}, 7);
        std::vector<int> path;
        const Step t = tree(w, kind, pos, path);
        if (seg_tiles(kind, pos) == seg_tiles(kind, pos + 15)) arm("path through a tree", t, dec, path), run(w, kind, self, chunk, true);   // (the first chain wrote wrong rows: the right ones again)
        for (int h = few; h < 2; h++) {
            arm("K/V head " + std::to_string(h), self, {false, false, h, 1}, count(0, N));
            arm("K/V head " + std::to_string(h) + ", gates of another card", self, {false, true, h, 1}, count(0, N));
        }
        arm("gates of another card", self, {false, true}, count(0, N));
        for (int k : {2, 13, 14}) for (int h = few; kind && pos >= 2 * KT * SEG_MIN && h < 2; h++) {
            const std::string n = "K/V head " + std::to_string(h) + " behind " + std::to_string(k) + " halves of another card";
            arm(n, self, {false, false, h, 1, k}, count(0, N));
            arm(n + ", gates too", self, {false, true, h, 1, k}, count(0, N));
            arm(n + ", in two launches", self, {false, false, h, 1, k, true}, count(0, N));
            if (!few) arm(n + ", chunk of 90 in two launches", {{chain(w, kind, pos, 90)}}, {false, false, h, 1, k, true}, count(0, N));
            if (seg_tiles(kind, pos) == seg_tiles(kind, pos + 15)) tails(w, kind, pos, 3, h), arm(n + ", path through a tree", t, {false, false, h, 1, k}, path), run(w, kind, self, chunk, true);
        }
    }
}

// The attention in fp64 over K and V as the format holds them (exact: as they are), of rows pos .. of the text: relative error of the kernel's gated rows
static double against_fp64(int kind, int pos, int n, const Out& o, bool exact) {
    const int first = kind ? 0 : std::max(0, pos - WINDOW + 1), end = pos + n;
    std::vector<std::vector<float>> K[2], V[2];
    auto normed = [](const uint16_t* x, double f) { std::vector<double> v(HD); double q = 0; for (int i = 0; i < HD; i++) v[i] = __uint_as_float((uint32_t)x[i] << 16), q += v[i] * v[i]; q = f / sqrt(q / HD + 1e-5); for (double& y : v) y *= q; return v; };
    auto turned = [&](std::vector<double> v, int p) { if (!kind) for (int i = 0; i < HD / 2; i++) { const double a = p * pow(500000., -2. * i / HD), x = v[i], y = v[i + 64]; v[i] = x * cos(a) - y * sin(a), v[i + 64] = y * cos(a) + x * sin(a); } return v; };
    auto held = [&](const std::vector<double>& v, bool isv) {
        std::vector<float> r(v.begin(), v.end());
        if (exact) return r;
        const int f = kind ? FG : FW;
        if (f == KV_BF16) for (float& x : r) x = __uint_as_float((uint32_t)__float2bfloat16_rn(x).x << 16);
        else if (f == KV_I8) { float m = 0; for (float x : r) m = fmaxf(m, fabsf(x)); const float s = up5(fmaxf(m / 127.f, isv ? 0x1p-14f : 0.f)); for (float& x : r) x = nearbyintf(x / s) * s; }
        else for (int g = 0; g < 4; g++) {
            const auto [a, b] = std::minmax_element(r.begin() + 32 * g, r.begin() + 32 * g + 32);
            const float lo = *a, s = half_r(fmaxf((*b - lo) / 15.f, 0x1p-24f)), z = half_r(lo / s);
            for (int i = 32 * g; i < 32 * g + 32; i++) r[i] = (std::clamp(nearbyintf(r[i] / s - z), 0.f, 15.f) + z) * s;
        }
        return r;
    };
    std::vector<uint16_t> x(LDX);
    for (int h = 0; h < 2; h++) K[h].resize(end), V[h].resize(end);
    for (int p = first; p < end; p++) {
        row(kind, p, 0, x.data());
        for (int h = 0; h < 2; h++) K[h][p] = held(turned(normed(&x[(32 + h) * HD], 1.), p), false), V[h][p] = held([&] { std::vector<double> v(HD); for (int i = 0; i < HD; i++) v[i] = __uint_as_float((uint32_t)x[(34 + h) * HD + i] << 16); return v; }(), true);
    }
    double e = 0, all = 0;
    for (int i = 0; i < n; i++) {
        const int p = pos + i;
        row(kind, p, 0, x.data());
        for (int h = 0; h < 32; h++) {
            const std::vector<double> q = turned(normed(&x[h * HD], 3.87), p);
            std::vector<double> s(p + 1), y(HD);
            double top = -1e30, sum = 0;
            for (int k = kind ? 0 : std::max(0, p - WINDOW + 1); k <= p; k++) { double z = 0; for (int d = 0; d < HD; d++) z += q[d] * K[h / 16][k][d]; s[k] = z / sqrt(HD), top = std::max(top, s[k]); }
            for (int k = kind ? 0 : std::max(0, p - WINDOW + 1); k <= p; k++) { const double w = exp(s[k] - top); sum += w; for (int d = 0; d < HD; d++) y[d] += w * V[h / 16][k][d]; }
            for (int d = 0; d < HD; d++) {
                const double r = y[d] / sum / (1 + exp(-(double)__uint_as_float((uint32_t)x[(36 + h) * HD + d] << 16))), z = __uint_as_float((uint32_t)o.y[(size_t)i * 4096 + h * HD + d] << 16) - r;
                e += z * z, all += r * r;
            }
        }
    }
    return sqrt(e / all);
}
static void values(World& w, int kind, int pos) {
    const Out o = run(w, kind, {{chain(w, kind, pos, 10)}}, {});
    const double a = against_fp64(kind, pos, 10, o, false), b = against_fp64(kind, pos, 10, o, true);
    // the wide formats: rounding of Q and P to fp16 and of the result to bf16 (0.0017 alone). INT8: Q and P on 8 bits, 4-bit rows read on a grid of 1/16 INT8 step
    printf("%s %s at %5d: %.5f from fp64 over the rows as the format holds them, %.5f over exact rows\n", kind ? "global" : "window", (kind ? GLOB_FORM : WIN_FORM).name, pos, a, b);
    CHECK(a < (WIDE ? 0.0025 : 0.04), "too far\n");
}

static void memory(World& w, int kind, int pos, const char* what, const Step& s, const Form& f, bool all) {
    onhost::Report rep;
    watch = &rep, run(w, kind, s, f), watch = nullptr;
    long cycles = 0, least = 0, n = 0;
    for (auto& [pc, c] : rep.cost) cycles += c.cycles, least += c.least, n += c.n;
    printf("shared memory, %-52s %8ld instructions, %8ld cycles, least %8ld\n", what, n, cycles, least);
    std::map<std::string, std::pair<onhost::Cost, int>> line;
    for (auto& [pc, c] : rep.cost) if (all || c.cycles > c.least) { auto& [x, k] = line[onhost::where(pc) + (c.write ? " store" : " load")]; x.n += c.n, x.cycles += c.cycles, x.least += c.least, k++; if (c.worst - c.worst_least >= x.worst - x.worst_least) x.worst = c.worst, x.worst_least = c.worst_least; }
    for (auto& [l, c] : line) if (all || c.first.cycles > c.first.least) {
        printf("    %-42s %7ld times, %7ld cycles, least %7ld; one: %d in place of %d\n", l.c_str(), c.first.n, c.first.cycles, c.first.least, c.first.worst, c.first.worst_least);
        CHECK(c.first.cycles - c.first.least < 0.01 * least, "%s: %s has bank conflicts\n", what, l.c_str());
    }
    for (auto& [p, k] : rep.races) CHECK(false, "%s: %s and %s use the same bytes without a barrier between them, %ld times\n", what, onhost::where(p.first).c_str(), onhost::where(p.second).c_str(), k);
}

// k_tails itself: the tiles of all layers into a private copy and back, of a card with both K/V heads and of one with the second head only
static void whole_tiles() {
    for (int nk = 2; nk; nk--) {
        const int kv0 = 2 - nk, pages = ring_pages(WIN_FORM, WINDOW_LAYERS * 2), pos = 5 * 4096 - 20, tile = pos / KT, copies = 3;   // two tiles, across the end of the rings
        std::vector<char> pool((size_t)(pages + 4) * PAGE_B), tail((size_t)copies * nk * tail_bytes(WIDE), 0x33);
        std::mt19937_64 r(9);
        for (size_t i = 0; i + 8 <= pool.size(); i += 8) { const uint64_t v = r(); memcpy(&pool[i], &v, 8); }
        std::vector<uint32_t> rt(pages), pt(2 * PT_N, 0);
        for (int i = 0; i < pages; i++) rt[i] = (i * 7 + 3) % pages;                     // (7 and the numbers of pages have no common divisor)
        for (int h = 0; h < 2; h++) for (int i = 0; i < 2; i++) pt[h * PT_N + tile / PAGE_TILES + i] = pages + 2 * h + i;
        AttP a{};
        a.pool = pool.data(), a.tail = tail.data(), a.nkv = 2, a.kv0 = kv0, a.d = {16 * nk, nk, 16};
        TailJobs q{1, {{(uint64_t)rt.data(), (uint64_t)pt.data(), 2, tile, 2, 0}}};
        auto own = [&](int l, int kv, int i) { return l < WINDOW_LAYERS ? pool.data() + rt[ring_page(WIN_FORM, l * 2 + kv, tile + i)] * PAGE_B + ring_byte(WIN_FORM, l * 2 + kv, tile + i)
                                                                         : pool.data() + pt[kv * PT_N + (tile + i) / PAGE_TILES] * PAGE_B + ((size_t)(l - WINDOW_LAYERS) * PAGE_TILES + (tile + i) % PAGE_TILES) * T4_B; };
        auto copy = [&](int l, int kv, int i) { return l < WINDOW_LAYERS ? tail_at<false, FW>(a, l, 2, kv - kv0, i) : tail_at<true, FG>(a, l - WINDOW_LAYERS, 2, kv - kv0, i); };
        onhost::Report rep;
        long bad_bytes = 0;
        for (int back = 0; back < 2; back++) {
            q.j[0].back = back;
            if (back) for (size_t i = 0; i < tail.size(); i++) tail[i] ^= 0x5a;
            const std::vector<char> was = pool;
            CHECK(onhost::launch(8, 256, [&] { k_tails<FW, FG>(a, q); }, rep), "k_tails did not end\n");
            long moved = 0;
            for (int l = 0; l < LAYERS; l++) for (int kv = kv0; kv < kv0 + nk; kv++) for (int i = 0; i < 2; i++) { const int b = l < WINDOW_LAYERS ? WIN_FORM.tile_b : T4_B; for (int k = 0; k < b; k++) bad_bytes += own(l, kv, i)[k] != copy(l, kv, i)[k]; moved += b; }
            long other = 0;
            for (size_t i = 0; i < pool.size(); i++) other += pool[i] != was[i];
            bad_bytes += back ? other > moved || other < moved / 2 : other;              // nothing beside those tiles was written
        }
        arms++;
        CHECK(!bad_bytes, "tiles into a private copy and back, %d K/V heads: %ld bytes wrong\n", nk, bad_bytes);
    }
}

int main(int argc, char** argv) {
    bool all = false;
    int deep = 20400;                                        // halves of long key segments from 19,200 positions on
    for (int i = 1; i < argc; i++) { if (!strcmp(argv[i], "--all")) all = true; else deep = atoi(argv[i]); }
    setvbuf(stdout, nullptr, _IOLBF, 0);
    printf("GLIMMER_KV=%d: window layers %s, global layers %s\n", KV_BITS, WIN_FORM.name, GLOB_FORM.name);
    World w(deep + 1024);
    history(w, 0, 0, 2400);
    history(w, 1, 0, deep + 100);
    printf("history of %d tokens stored\n", deep + 100);
    // window layers, global ones; the drafts cross into the next tile
    const Step c16{{chain(w, 0, 2280, 12)}}, g16{{chain(w, 1, 1130, 12)}}, g90{{chain(w, 1, 1130, 90)}}, w90{{chain(w, 0, 2280, 90)}};
    memory(w, 0, 0, "window, decode step of 12", c16, {true}, all);
    memory(w, 0, 0, "window, prompt chunk of 90", w90, {}, all);
    memory(w, 1, 0, "global, decode step of 12", g16, {true}, all);
    memory(w, 1, 0, "global, prompt chunk of 90", g90, {}, all);
    memory(w, 1, 0, "global, one K/V head, gates of another card", g16, {false, true, 1, 1}, all);
    memory(w, 1, 0, "global, one K/V head behind a front, prompt chunk of 90", g90, {false, false, 0, 1, 2, true}, all);
    { std::vector<int> path; const Step t = tree(w, 1, 1130, path); memory(w, 1, 0, "global, tree", t, {true}, all); run(w, 1, {{chain(w, 1, 1130, 16)}}, {}, true); }
    if (bad && !all) printf("(bits follow)\n");
    whole_tiles();
    values(w, 0, 100), values(w, 0, 2280), values(w, 1, 50), values(w, 1, 1140);
    bits(w, 0, 100), bits(w, 0, 2280);
    bits(w, 1, 50), bits(w, 1, 1140);
    bits(w, 0, 2300), bits(w, 1, 1148);                       // four keys before the end of a tile: a tree's branches go on in the second tile of their private copies
    random_steps(w, 1500, 80);
    if (deep >= 19200) random_steps(w, deep, 12);
    if (deep >= 19200) bits(w, 1, deep, true);
    history(w, 0, 2304, 4200);                                // the ring of the window layers starts again at position 4,096
    bits(w, 0, 4092), bits(w, 0, 4096);                       // rows, chunks and trees over that place, and right behind it
    printf("%ld arms compared: %s\n", arms, bad ? "FAILED" : "all right");
    printf("%ld steps with gates in the order of tiles\n", by_tiles);
    return bad != 0;
}
