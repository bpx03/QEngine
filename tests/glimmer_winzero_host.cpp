// The window attention of a round of one conversation, k_winzero (src/models/glimmer/kernels/attention_zero.cuh) with its plan wz_plan (attention_plan.h), against k_attention, both from
// their own source, on the CPU (tests/cuda_host). No GPU:
//   F="-std=c++20 -O2 -g -w -no-pie -mf16c -mfma -ffp-contract=off -fsanitize=kernel-address --param asan-instrumentation-with-call-threshold=0 --param asan-stack=0 --param asan-globals=0"
//   g++ $F -Itests/cuda_host -o /tmp/gwz tests/glimmer_winzero_host.cpp -lpthread && /tmp/gwz [first seed, last seed[, 1: with the race check[, blocks]]]
// 1. Random rounds (chains, trees; any position, also where the window, the ring or a tile ends; one and two K/V heads; 3 to 82 blocks; gates from x and as words in both orders; old memory
//    is NaN): INT8 and bf16 rows, sums, largest values, ring tiles, private copies and gate words byte for byte.
// 2. No two warps use the same bytes of shared memory without a barrier between them.
// 3. Planted faults, which the comparison has to find: a key of the round that the plan leaves out, a tile of the window that it takes from the wrong place.
// It cannot see: what the compiler makes of the source (on a card: glimmer_run --twin), the order of memory between blocks, time.
#include <cuda_runtime.h>
#include "../src/models/glimmer/kernels/attention_zero.cuh"

using namespace gl;
constexpr int LDX = 8704, COPIES = 24, QCAP = 64, LDS = 40;   // raw values of a token; private copies; row tiles a K/V head; stride of the sums
static std::mt19937 rnd;
static int any(int a, int b) { return a + (int)(rnd() % (unsigned)(b - a + 1)); }   // a .. b
struct Seen { long rounds = 0, trees = 0, chained = 0, refused = 0, gates[3] = {}, dec[2] = {}, heads[2] = {}, wrapped = 0; };   // chained: more pieces than blocks
static Seen seen;
static onhost::Report rz, ra;                                // of k_winzero, of k_attention
enum { NONE, KEY, TILE };                                     // planted faults

struct Out {
    std::vector<float> am, ys; std::vector<uint16_t> y; std::vector<int8_t> yq; std::vector<char> pool, tail, gates;
    std::string other(const Out& o) const {                  // what differs from o
        std::string s;
        auto same = [&](const char* n, bool ok) { if (!ok) s += std::string(s.empty() ? "" : ", ") + n; };
        same("largest values", am == o.am), same("sums", ys == o.ys), same("bf16 rows", y == o.y), same("INT8 rows", yq == o.yq), same("ring", pool == o.pool), same("private copies", tail == o.tail), same("gate words", gates == o.gates);
        return s;
    }
};

// one round by both kernels; returns what differs ("" nothing, "-" the plan refused it). blocks: 0: at random; plant: a fault for k_winzero's plan
static std::string round_of(int seed, bool watch, int blocks, int plant, bool print) {
    static std::vector<uint16_t> x((size_t)WZ_TOK * LDX);
    static std::vector<char> pool(3 * PAGE_B + 64), tail((size_t)COPIES * 2 * TAIL_KV_B), q8((size_t)2 * QCAP * 2048), part((size_t)MAX_PARTS * PART_B), fold(fold_bytes(96)), gates((size_t)KV_HEADS * 128 * X_ROWS * 32);
    static std::vector<float> qs((size_t)2 * QCAP * 16), qn(HD), kn(HD);
    for (int i = 0; i < HD; i++) qn[i] = 0.6f + 0.007f * ((i * 37) % 101), kn[i] = 1.3f - 0.006f * ((i * 53) % 97);
    rnd.seed(seed);
    const int nk = any(1, 2), kv0 = nk == 1 ? any(0, 1) : 0, layer = any(0, WINDOW_LAYERS - 1), T = plant ? 12 : any(0, 2) ? any(1, 16) : any(17, WZ_TOK), kind = any(0, 5);
    int pos = plant ? 2500 : kind == 0 ? any(0, 130) : kind == 1 ? any(1980, 2200) : kind == 2 ? any(4040, 4200) : any(0, 9000);   // short; the window's length; the ring's end; anywhere
    if (any(0, 4) == 0) pos = pos / KT * KT;
    else if (any(0, 3) == 0) pos = pos / KT * KT + any(49, 63);
    const int least = std::max((T * nk * 8 + WZ_FOLDS - 1) / WZ_FOLDS, (T * nk + 3) / 4), some = any(0, 2) ? any(3, 24) : any(24, 44), SM = blocks ? blocks : std::max(least, some);

    // ---- the round: a chain, or a tree as the drafts make one, no deeper than 16
    std::vector<int> parent{-1}, depth{0};
    AttRun r{0, 0, pos, T};
    r.ver = 1, r.br.push_back({0, 1}), r.at.push_back(pos);
    std::vector<int2> twice;
    const bool chain = T == 1 || (T <= 16 && any(0, 3) == 0);
    const int most = any(0, 5) ? 8 : 20;
    int copy = 0;
    for (int i = 1; i < T; i++) {
        const bool room = depth[i - 1] + 1 < 16;
        int q = i - 1;
        if (!chain && (!room || (copy < most && any(0, 3) == 0))) { do q = any(0, i - 1); while (depth[q] + 1 >= 16); }
        parent.push_back(q), depth.push_back(depth[q] + 1), r.at.push_back(pos + depth[i]);
        if (q != i - 1) {
            copy++, r.br.push_back({i, 0});
            for (int k = q; k >= 0; k = parent[k]) twice.push_back({k, tail_word(copy, pos / KT)});
        }
        r.br.back().n++;
    }
    if (copy > COPIES) return "-";
    const bool tree = r.br.size() > 1;
    if (!tree) r.br.clear(), r.at.clear(), r.ver = 0;
    const int gin = nk == 1 ? any(0, 2) : 0;                 // gates 0 from x, 1 words by thread, 2 by tile
    const bool dec = nk == 2 || (!gin && any(0, 1) && SM * 4 >= T * 2), gate = gin || any(0, 9), norm = any(0, 1);

    // ---- memory: keys only where the window of the round reaches; everything else NaN
    std::fill(pool.begin(), pool.end(), (char)0xff), std::fill(tail.begin(), tail.end(), (char)0xff);
    char* const pl = reinterpret_cast<char*>(((uintptr_t)pool.data() + 63) & ~(uintptr_t)63);
    std::vector<uint32_t> ring(WINDOW_LAYERS * KV_HEADS, 0x00ffffff);
    ring[layer * KV_HEADS] = seed & 1, ring[layer * KV_HEADS + 1] = 2;
    for (int kv = 0; kv < KV_HEADS; kv++) for (int p = std::max(0, pos - WINDOW + 1); p < pos; p++) {
        char* o = pl + (size_t)ring[layer * KV_HEADS + kv] * PAGE_B + (size_t)(p / KT % RING_TILES) * T8_B;
        const int key = p % KT;
        for (int d = 0; d < HD; d++) {
            const int G = d >> 5, b = d >> 4 & 1, t = d >> 2 & 3, e = d & 3;
            o[key * HD + ((G >> 1) ^ (key & 1)) * 64 + t * 16 + (G & 1) * 8 + b * 4 + e] = (char)any(-127, 127);
            o[8192 + (d * 4 + (key >> 1 & 3)) * 16 + (key >> 4) * 4 + (key >> 3 & 1) * 2 + (key & 1)] = (char)any(-127, 127);
        }
        const float sk = up5(0.005f + 0.0001f * any(0, 100)), sv = up5(0.004f + 0.0002f * any(0, 100));
        reinterpret_cast<float2*>(o + T8_K)[key] = make_float2(sk, -MAGIC * sk);
        reinterpret_cast<__half*>(o + T8_V)[rec_at(key)] = v_scale(sv);
    }
    for (uint16_t& v : x) v = __float2bfloat16_rn((any(-10000, 10000) + any(-10000, 10000)) * 1e-4f).x;
    std::vector<float4> rope;
    for (int t = 0; t < T; t++) for (int i = 0; i < 32; i++) {
        const float p = (pos + depth[t]) * powf(500000.f, -4.f * i / HD), q = (pos + depth[t]) * powf(500000.f, -(4.f * i + 2) / HD);
        rope.push_back({cosf(p), sinf(p), cosf(q), sinf(q)});
    }
    if (pos % KT)                                            // private copies hold the tail's first tile, as k_tails makes them when the round does not begin on a tile
        for (int c = 0; c < copy; c++) for (int kv = 0; kv < nk; kv++)
            memcpy(tail.data() + (size_t)(c * nk + kv) * TAIL_KV_B + (size_t)layer * TAIL_TILES * T8_B, pl + (size_t)ring[layer * KV_HEADS + kv0 + kv] * PAGE_B + (size_t)(pos / KT % RING_TILES) * T8_B, T8_B);
    const std::vector<char> pool0 = pool, tail0 = tail;

    AttP a{};
    std::vector<float> amax(WZ_TOK + 8), ys((size_t)16 * LDS);
    std::vector<uint16_t> y((size_t)WZ_TOK * 4096);
    std::vector<int8_t> yq((size_t)WZ_TOK * 4096);
    a.x = (const bf16*)x.data(), a.ldx = LDX, a.d = {16 * nk, nk, 16}, a.kv0 = kv0, a.nkv = KV_HEADS, a.layer = layer, a.pool = pl;
    a.at = nk == 2 ? AttAt{{16, 36}, {0, 52}, {32, 34}, {33, 35}} : kv0 ? AttAt{{2}, {18}, {0}, {1}} : AttAt{{16}, {0}, {32}, {33}};
    a.rope = rope.data(), a.q8 = q8.data(), a.qs = qs.data(), a.qcap = QCAP, a.part = part.data(), a.fold = fold.data(), a.y = (bf16*)y.data(), a.ldy = 4096, a.amax = amax.data(), a.yq = yq.data(), a.ys = ys.data(), a.lds = LDS;
    a.qscale = 3.87f * A_LOG, a.gate = gate, a.gate_clear = true, a.gate_tiles = gin == 2, a.tail = tail.data(), a.qn = norm ? qn.data() : nullptr, a.kn = norm ? kn.data() : nullptr;
    twice.push_back({0, 0}), a.twice = twice.data();
    const int ntw = (int)twice.size() - 1;
    if (gin) a.gate_in = gates.data();
    auto fresh = [&] {                                       // what both kernels find
        pool = pool0, tail = tail0, std::fill(gates.begin(), gates.end(), (char)0xff), std::fill(part.begin(), part.begin() + 40 * PART_B, (char)0xff);
        std::fill(amax.begin(), amax.end(), 7e7f), std::fill(ys.begin(), ys.end(), 5e5f), std::fill(y.begin(), y.end(), 0x7fc0), std::fill(yq.begin(), yq.end(), -128);
        if (gin) for (int t = 0; t < T; t++) for (int h = 0; h < 16; h++) for (int d = 0; d < HD; d += 2) {   // of this head only: the other head's words stay
            const uint16_t* v = &x[(size_t)t * LDX + (size_t)(40 + h) * HD + d];
            const uint32_t w = v[0] | (uint32_t)v[1] << 16;
            if (gin == 2) memcpy(&gates[gate_at((kv0 * 16 + h) * 8 + d / 16, t) + d % 16 * 2], &w, 4);
            else memcpy(&gates[((size_t)t * KV_HEADS + kv0) * 4096 + (d / 16 * 32 + (h & 7) * 4 + d % 8 / 2) * 16 + ((h >> 3) * 2 + d % 16 / 8) * 4], &w, 4);
        }
    };
    auto take = [&] { return Out{amax, dec ? ys : std::vector<float>{}, dec ? std::vector<uint16_t>{} : y, dec ? yq : std::vector<int8_t>{}, pool, tail, gates}; };

    // ---- k_attention
    const AttPlan p = att_plan({r}, a.d, SM, false, dec || tree || gin, MAX_PARTS);
    std::vector<int> off = p.off;
    off[SM + 3] = ntw;
    const auto tok = att_tokens({(r.win = (uint64_t)ring.data(), r)}, a.d, [](int, int, int) { return 0u; });
    auto seg = p.seg;
    for (AttSeg& s : seg) s.win = (uint64_t)ring.data();
    a.off = off.data(), a.seg = seg.data(), a.split = p.split.data(), a.tok = tok.data();
    fresh();
    if (!onhost::launch(SM, A_TH<false>, [&] { if (dec) k_attention<false, true>(a); else if (gin == 2) k_attention<false, false, 2>(a); else if (gin) k_attention<false, false, 1>(a); else k_attention<false, false>(a); }, ra, false, seed)) return "k_attention: " + ra.fault;
    const Out ref = take();
    for (int t = 0; t < T && !dec; t++) for (int k = 0; k < 2048 * nk; k++) if ((y[(size_t)t * 4096 + k] & 0x7f80) == 0x7f80) return "k_attention's rows are not finite: the test itself is wrong";

    // ---- k_winzero
    static WzP plan;
    static const int sizes[] = {0, 0, 0, 0, 0, 1, 2, 3, 4, WZ_SPLIT};   // row tiles a piece: mostly as the engine asks, the plan's choice
    const int rt = sizes[any(0, 9)];
    if (!wz_plan(r, tree || any(0, 1) ? parent.data() : nullptr, ntw, ring.data(), KV_HEADS, kv0, nk, 16, SM, rt, WZ_GA, plan)) { seen.refused++; return "-"; }
    int hit = 0;
    for (int i = 0; i < plan.pieces && plant; i++) {
        WzPiece& c = plan.piece[i];
        if (plant == KEY && c.var > 1) c.path[0] = c.path[1], hit++;   // the first token's keys are left out
        if (plant == TILE && !c.var && !hit) c.ta++, hit++;            // one segment is taken a tile too late
    }
    if (plant && !hit) return "nothing to plant the fault in: the test itself is wrong";
    a.off = nullptr, a.seg = nullptr, a.split = nullptr, a.tok = nullptr;   // k_winzero has no use for them
    fresh();
    if (!onhost::launch(SM, WZ_TH, [&] { if (dec) k_winzero<true>(a, &plan); else k_winzero<false>(a, &plan); }, rz, watch, seed + 100000)) return "k_winzero: " + rz.fault;
    const std::string what = take().other(ref);
    if (!plant) seen.rounds++, seen.trees += tree, seen.chained += plan.pieces > plan.np, seen.gates[gin]++, seen.dec[dec]++, seen.heads[nk - 1]++, seen.wrapped += std::max(0, pos - WINDOW + 1) / KT / RING_TILES != (pos + 15) / KT / RING_TILES;
    if (print || !what.empty())
        printf("seed %d: %2d rows at %d, %zu branches, %d K/V heads from %d, layer %d, %d blocks, %d pieces on %d (row tiles %d), %s, gates %s%s: %s\n", seed, T, pos, std::max<size_t>(1, r.br.size()), nk, kv0, layer, SM, plan.pieces, plan.np, rt,
               dec ? "INT8 rows" : "bf16 rows", gate ? gin == 2 ? "by tiles" : gin ? "by threads" : "from x" : "none", plant ? ", PLANTED FAULT" : "", what.empty() ? "same" : ("OTHER " + what).c_str());
    return what;
}

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    int bad = 0;
    auto rounds = [&](int from, int to, bool watch, int blocks, bool print) { for (int s = from; s <= to && bad < 10; s++) { const std::string w = round_of(s, watch, blocks, NONE, print); bad += !w.empty() && w != "-"; } };
    if (argc > 2) rounds(atoi(argv[1]), atoi(argv[2]), argc > 3 && atoi(argv[3]), argc > 4 ? atoi(argv[4]) : 0, true);
    else {
        rounds(1, 48, false, 0, false), rounds(49, 56, true, 0, false);
        const long c[] = {seen.trees, seen.rounds - seen.trees, seen.chained, seen.gates[0], seen.gates[1], seen.gates[2], seen.dec[0], seen.dec[1], seen.heads[0], seen.heads[1], seen.wrapped};
        if (*std::min_element(std::begin(c), std::end(c)) < 1) bad++, printf("a kind of round never came: the seeds no longer cover what they should\n");
        for (int f : {KEY, TILE}) if (const std::string w = round_of(1000 + f, false, 0, f, false); w.find("rows") == std::string::npos) bad++, printf("planted fault %d was NOT found: \"%s\"\n", f, w.c_str());
    }
    for (auto& [k, v] : rz.races) bad++, printf("race: %s with %s: %ld times\n", onhost::where(k.first).c_str(), onhost::where(k.second).c_str(), v);
    printf("%ld rounds compared: %ld trees, %ld with more pieces than blocks, %ld across the ring's end, gates from x / by threads / by tiles %ld / %ld / %ld, INT8 / bf16 rows %ld / %ld, 1 / 2 K/V heads %ld / %ld; %ld refused by the plan: %s\n", seen.rounds, seen.trees,
           seen.chained, seen.wrapped, seen.gates[0], seen.gates[1], seen.gates[2], seen.dec[1], seen.dec[0], seen.heads[0], seen.heads[1], seen.refused, bad ? "FAILED" : "all the same");
    return bad != 0;
}
