// Muse Glimmer 1.5 30B engine, one translation unit for the cards. Layout of the files: AGENTS.md.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include "exchange_cards.h"
#include "memory_slab.h"
#include "state.cuh"
#include "load.cuh"
#include "step.cuh"
#include "prefill_ranges.cuh"
#include "drafter.cuh"

// The checks of the common headers, which the image tower uses: an exception, that every call of the C API turns into a fault
[[noreturn]] __attribute__((visibility("hidden"))) void qe_fatal_cuda(int err, const char* file, int line) {
    throw std::runtime_error(std::string(file) + ":" + std::to_string(line) + " " + cudaGetErrorString((cudaError_t)err));
}
[[noreturn]] __attribute__((visibility("hidden"))) void qe_fatal_check() { throw std::runtime_error("a check of a common header failed (the line before)"); }

namespace gl {

// Who holds what. One card: everything. Several: every card has all weights; K/V head h of the global layers lies on one card (two cards: card h; three: cards
// 0 and 2, card 1 computes only; four: cards 0 and 3), so a conversation's pages never move. The window rings of both K/V heads have a place on every card, but a gathered step
// writes a card's own head only: `synced` says up to where all of them are filled
static_assert(DRAFT_RINGS == D_LAYERS * D_KV);
Engine::Impl::Impl(const Config& g) : cfg(g) {
    memory() = &mem;
    try { start(); } catch (...) { for (Card& k : cards) if (!k.vm.empty()) cudaSetDevice(k.dev), k.vm.free_all(); front.vm.free_all(), mem.free_all(), memory() = nullptr; throw; }
}
void Engine::Impl::start() {
    if (const std::string e = kv_switches(); !e.empty()) throw std::runtime_error(e);
    ng = (int)cfg.devices.size();
    if (ng < 1 || ng > NG_MAX) throw std::runtime_error("this engine runs on 1 to 4 cards");
    for (int r = 0; r < ng; r++) {
        Card& k = cards[r];
        k.rank = r, k.dev = cfg.devices[r], k.several = ng > 1;
        k.keep = keep_of(keep_list(), cfg.named.empty() ? cfg.devices : cfg.named, k.dev);
        if (ng == 2) k.kv0 = r, k.nkv = 1;
        if (ng > 2) k.kv0 = r == ng - 1, k.nkv = holds_kv(ng, r);
        if (!k.nkv) k.g0 = r - 1, k.gn = ng == 3 ? KV_HEADS : 1;
    }
    if (getenv("GLIMMER_ORDER")) order = std::make_unique<Order>();
    team.start(ng, [this](int r) { on(cards[r]); });
    on(c);
    if (ng > 1) open_links(), choose_parts();                // the shares first: the drafter and cards without all weights are loaded by them
    gates = ng > 2;
    for (int r = 0; r < ng; r++) gates &= cards[r].nkv || cards[r].whole;
    if (const char* e = getenv("GLIMMER_HALVES")) halves = std::min(atoi(e), HALF_ROWS);
    if (const char* e = getenv("GLIMMER_ROWS")) rows_cols = std::min(atoi(e), ROWS_COLS);
    was.zero = ng == 1 || (gates && p2p) ? WZ_TOK : 0;       // two cards, three without P2P or with a card 1 that has not all weights: not measured
#ifdef _WIN32
    // without P2P (Windows has none): two cards, and three whose card 1 has all weights. RTX 3090, greedy, one reply, same bits: 2 cards +2.4 % text / +1.9 % code,
    // 3 cards +0.8 to 1.3 % / +0.6 %. Linux without P2P: the same case, not measured there. With P2P nothing changes
    if (!p2p && (ng == 2 || gates)) was.zero = WZ_TOK;
#endif
    if (const char* e = getenv("GLIMMER_ZERO")) {            // rows[,row tiles a piece[,form in hex]]: the last two for measurements
        was.zero = std::clamp(atoi(e), 0, WZ_TOK);
        if (const char* q = strchr(e, ',')) { zero_rt = (atoi(q + 1) & WZ_SPLIT) | std::min(atoi(q + 1) & (WZ_SPLIT - 1), 4); if ((q = strchr(q + 1, ','))) { zero_ga = (int)strtol(q + 1, nullptr, 16); if ((q = strchr(q + 1, ','))) { zero_lo = atoi(q + 1); if ((q = strchr(q + 1, ','))) zero_hi = atoi(q + 1); } } }
    }
    if (kv_set.window != KV_I8) was.zero = 0;                 // k_winzero reads and builds INT8 tiles only: these rounds go to k_attention
    const char* k4 = getenv("GLIMMER_KP4");
    was.kp4 = !(k4 && !strcmp(k4, "0")), was.pick = pick_of(ng);
    auto num = [](const char* e, int v) { return e ? atoi(e) : v; };
    was.dpick = num(getenv("GLIMMER_DRAFT_PICK"), 5), was.dexact = num(getenv("GLIMMER_DRAFT_EXACT"), 0);
    was.one = ng < 3 || !p2p ? 0 : num(getenv("GLIMMER_ONE"), 32), was.from = 17, was.waves = 1, was.pace = 2, was.ahead = 6, was.far = 0, was.hold = 0, was.shape = 300, was.near = 1, was.wo = 1, was.wd = 1, was.space = 95, was.apart = num(getenv("GLIMMER_APART"), 1), was.gates = num(getenv("GLIMMER_GATES"), 1), was.help = num(getenv("GLIMMER_HELP"), 1);
    now = was;
    if (ng < 3 || !p2p) halves = 0;                         // two cards: 208 tiles of a product instead of 139, more than fit beside the rows (measured: 2 % slower)
    if (ng > 1 && p2p) streams = cfg.arms || was.one > 0;   // two cards: 5 to 6 % slower at 18 to 24 rows (down has more tiles than fit beside the warps that fetch h): only to measure (--arms, --by)
    each([&](Card& k) {
        cudaDeviceProp pr;
        GL_CK(cudaGetDeviceProperties(&pr, k.dev));
        k.sms = pr.multiProcessorCount;
        if (const char* e = getenv("GLIMMER_TEST_SMS")) { int v[NG_MAX] = {}; sscanf(e, "%d,%d,%d,%d", v, v + 1, v + 2, v + 3); if (v[k.rank] > 0) k.sms = std::min(k.sms, v[k.rank]); }   // tests: smaller cards, unequal ones
        GL_CK(cudaStreamCreate(&k.s)), GL_CK(cudaStreamCreate(&k.copies));
        GL_CK(cudaEventCreateWithFlags(&k.step_ev, cudaEventDisableTiming)), GL_CK(cudaEventCreateWithFlags(&k.copy_ev, cudaEventDisableTiming));
        load(k);
    });
    for (int r = 0; r < ng; r++) least_sms = std::min(least_sms, cards[r].sms), most_sms = std::max(most_sms, cards[r].sms), cards[r].emb = embed_on_cards(ng) ? EmbedTable{cards[r].emb.q, cards[r].emb.s, cards[r].emb.o, c.emb.slabs, true} : c.emb;
    if (draft_pack && ng == 1 && 2 * PACK_TO * D_KV > A_KEEP * c.sms) {   // the attention's last stage has no room for twelve blocks of two row tiles
        draft_pack = 0;
        if (getenv("GLIMMER_DRAFT_PACK")) fprintf(stderr, "[glimmer] GLIMMER_DRAFT_PACK: not on a card of %d SMs (48 at least), off\n", c.sms);
    }
#ifdef GL_CLOCKS
    each([&](Card& k) {
        const char* e = getenv("GLIMMER_CLOCKS");
        std::vector<char> zero(sizeof(Clocks));
        reinterpret_cast<Clocks*>(zero.data())->rows = e ? atoi(e) : -1;
        GL_CK(cudaMemcpyToSymbol(g_clocks, zero.data(), sizeof(Clocks)));
        if (e) {
            const unsigned cap = 1u << 20, none = 0;
            ClockEvent* d = dev_alloc<ClockEvent>(cap);
            GL_CK(cudaMemcpyToSymbol(g_events_cap, &cap, 4)), GL_CK(cudaMemcpyToSymbol(g_events_n, &none, 4)), GL_CK(cudaMemcpyToSymbol(g_events, &d, sizeof d));
        }
    });
#endif
    int sms = 1 << 20;
    for (int r = 0; r < ng; r++) if (cards[r].nkv) sms = std::min(sms, cards[r].sms);
    att_switches(sms);
    if (att_set.segs != SEG_N || !att_set.shared) fprintf(stderr, "[glimmer] attention: %d key segments, branches %s\n", att_set.segs, att_set.shared ? "share their keys" : "apart");
    was.screen = c.d.screened, was.segs = att_set.segs, was.shared = att_set.shared, was.chunk = 1, was.ranges = RANGE_MIN, now = was;
    each([&](Card& k) { alloc(k); });
#ifdef _WIN32
    {   // the pools of the cards with K/V share what commit is left, beside the window rings of a card without K/V
        int kv = 0;
        double rings = 0;
        for (int r = 0; r < ng; r++) {
            const Card& k = cards[r];
            if (k.nkv) kv++;
            else rings += (double)cfg.slots * ((k.rings() ? kv_set.rings() : 0) + (k.d.on ? D_LAYERS * k.d.nkv : 0)) * PAGE_B;
        }
        unsigned long long grows = 0;
        commit_seen = (double)qe_win_commit_free(&grows);
        fprintf(stderr, "[glimmer] RAM + pagefile: %.1f GB can still be used, %.1f GB of that by a pagefile that Windows makes larger\n", commit_seen / 1e9, grows / 1e9);
        const double left = commit_seen - commit_margin(ng) - rings;
        if (kv && left < 1e29) commit_cap = std::max((double)PAGE_B, left / kv);
    }
#endif
    each([&](Card& k) { alloc_pool(k); });
    open_routes();
    if (ng > 1 && p2p && (streams || halves)) was.space = now.space = link_pace();
    open_fronts();
    synced.assign(cfg.slots, 0);
}

// How fast the cards store into those of `to`, all at once: bytes a tick. The places written to are set to EMPTY again
void Engine::Impl::store_rates(bool first, const bool (&to)[NG_MAX][NG_MAX], double* rate) {
    int n[NG_MAX] = {};
    for (int r = 0; r < ng; r++) {                           // (launched by one thread, one behind the other: they overlap, for each first does nothing for some ms)
        Card& k = cards[r];
        on(k);
        char* at[NG_MAX - 1] = {};
        for (int g = 0; g < ng; g++) if (g != r && to[r][g]) at[n[r]++] = cards[g].words[X_FFN];
        GL_CK(cudaMemset(k.ctr, 0, 8));
        k_link_rate<<<PACE_BLOCKS, 416, 0, k.s>>>(at[0], at[1], at[2], first ? 12000000ll : 3000000ll, reinterpret_cast<long long*>(k.ctr));
    }
    for (int r = 0; r < ng; r++) {
        Card& k = cards[r];
        on(k);
        long long t = 0;
        GL_CK(cudaStreamSynchronize(k.s)), GL_CK(cudaMemcpy(&t, k.ctr, 8, cudaMemcpyDeviceToHost)), GL_CK(cudaMemset(k.ctr, 0, 8));
        rate[r] = (double)PACE_BLOCKS * PACE_ROUNDS * 416 * 16 * n[r] / (double)std::max(1ll, t);
    }
    for (int r = 0; r < ng; r++) on(cards[r]), GL_CK(cudaMemset(cards[r].words[X_FFN], 0x80, (size_t)PACE_BLOCKS * 416 * 16));
}
// Three cards with P2P: no card stores into two others if that is much slower than into one (choose_routes). GLIMMER_ROUTE=0: every card stores into both; 2: a ring in any case.
// No word waits for one that is passed on already, so nothing waits in a circle; and a word still comes only after its reader has told its sender that the one before is read
void Engine::Impl::open_routes() {
    const char* e = getenv("GLIMMER_ROUTE");
    const int set = e && *e ? atoi(e) : 1;
    if (ng != 3 || !p2p || set < 1) return;
    double both[NG_MAX] = {}, one[NG_MAX] = {}, v[NG_MAX];
    bool all[NG_MAX][NG_MAX] = {}, next[NG_MAX][NG_MAX] = {};
    for (int r = 0; r < ng; r++) for (int g = 0; g < ng; g++) all[r][g] = g != r, next[r][g] = g == (r + 1) % ng;
    for (int i = 0; i < 3; i++) {                            // the best of three: a disturbance only slows
        store_rates(!i, all, v);
        for (int r = 0; r < ng; r++) both[r] = std::max(both[r], v[r]);
        store_rates(false, next, v);
        for (int r = 0; r < ng; r++) one[r] = std::max(one[r], v[r]);
    }
    via = choose_routes(ng, both, one, set > 1);
    for (int r = 0; r < ng; r++) {
        fprintf(stderr, "[glimmer] card %d stores %.1f bytes a tick into two cards at once, %.1f into one: ", cards[r].dev, both[r], one[r]);
        if (via[r] < 0) fprintf(stderr, "into both\n");
        else fprintf(stderr, "into card %d, which passes them on to card %d\n", cards[via[r]].dev, cards[third_card(r, via[r])].dev);
    }
    on(c);
}
// Cycles between two stores of an SM for each row of a step (stream_h_send), so that all rows together keep to seven eighths of what the links take: at the full rate everything else that the card
// loads stands still, at three quarters the columns come later than the product wants them. All cards send at once, as in a step; the slowest one counts. 512 bytes go to
// every other card at a time. The places written to are set to EMPTY again
int Engine::Impl::link_pace() {
    bool to[NG_MAX][NG_MAX] = {};
    int leave[NG_MAX] = {};                                  // stores that leave a card for each of its own words: to the others, and those it passes on
    for (int r = 0; r < ng; r++) for (int g = 0; g < ng; g++) if (g != r) {
        to[r][g] = via[r] < 0 || via[r] == g;
        leave[r] += to[r][g] + (via[g] == r);
    }
    const LinkRate link = link_rate([&](int sample) {         // of every sample the slowest card's; which samples count: exchange_cards.h
        double rate[NG_MAX], least = 1e30;
        store_rates(!sample, to, rate);
        for (int r = 0; r < ng; r++) least = std::min(least, rate[r] * (ng - 1) / leave[r]);
        return least;
    });
    on(c);
    const double least = link.rate;
    const int space = (int)std::lround(512. * (ng - 1) / (0.875 * least));
    fprintf(stderr, "[glimmer] stores to the other cards: %.1f bytes a tick (about %.0f GB/s at 1.9 GHz; %.1f to %.1f in %d samples), pace %d\n", least, least * 1.9, link.low, link.high, link.samples, space);
    if (!link.quiet) fprintf(stderr, "[glimmer] the samples lie far apart: another program uses the cards or the links; steps of up to 32 rows may be slower until the next start\n");
    if (space < 20 || space > 1000) fprintf(stderr, "[glimmer] pace limited to %d\n", std::clamp(space, 20, 1000));
    if (space > 1000) fprintf(stderr, "[glimmer] the links between the cards are slow: steps of up to 16 rows will be\n");
    return std::clamp(space, 20, 1000);
}

// Several cards: which of them hold all weights. A card with too little free memory (a desktop, a small card) gets only its rows of the matrices, 5 to 7 GB instead
// of 14. It then takes part in gathered steps only; prompts are cut over the others, or run as gathered steps if there is none. GLIMMER_PART=0,1,..: these cards
void Engine::Impl::choose_parts() {
    const char* e = getenv("GLIMMER_PART");
    for (int r = 0; r < ng; r++) {
        Card& k = cards[r];
        on(k);
        size_t fr, tot;
        GL_CK(qe_mem_info(&fr, &tot));
        const double room = plan_free((double)fr, k.keep, embed_on_cards(ng));
        k.whole = e ? !strchr(e, '0' + r) : fits_whole(ng, r, room, cfg.slots);
        if (!k.whole) fprintf(stderr, "[glimmer] card %d: %.1f GB free, %.1f needed for all weights: only its rows of the matrices\n", k.dev, fr / 1e9, (card_need(ng, r, true, cfg.slots) + (k.nkv ? PAGES_LEAST : 0.) + fr - room) / 1e9);
    }
    if (!whole_cards()) cfg.max_rows = X_ROWS;               // prompts in gathered steps
    on(c);
}

// A step in halves (kernels/step_half.cuh) pays only if its rows and tiles find an SM each on every card
bool Engine::Impl::halved(int T) const {
    if (T > halves) return false;
    const int n = early_tiles_of((T + 7) / 8);
    int most = 0;
    for (int r = 0; r < ng; r++) most = std::max({most, shares.o[r + 1] - shares.o[r], shares.down[r + 1] - shares.down[r]});
    return T + (most + n - 1) / n <= least_sms;
}
// How the cards reach each other, and the equal shares of a gathered step
void Engine::Impl::open_links() {
    const char* e = getenv("QE_P2P");
    p2p = !(e && !strcmp(e, "0"));
    for (int i = 0; i < ng; i++) for (int j = 0; j < ng; j++) if (i != j) { int ok = 0; p2p &= cudaDeviceCanAccessPeer(&ok, cards[i].dev, cards[j].dev) == cudaSuccess && ok; }
    if (p2p) for (int i = 0; i < ng; i++) { on(cards[i]); for (int j = 0; j < ng; j++) if (i != j) { const cudaError_t x = cudaDeviceEnablePeerAccess(cards[j].dev, 0); if (x != cudaErrorPeerAccessAlreadyEnabled) GL_CK(x); } }
    on(c);
    if (!p2p) for (int k = 0; k < X_KINDS; k++) { const size_t b = X_INST[1][k] * X_ROWS * X_ROW_B[k]; host_words[k] = pin_alloc<char>(b), memset(host_words[k], k == X_FFN ? 0x80 : 0xff, b); }
    if (!p2p) for (int k = 0; k < X_CTX; k++) { const size_t b = X_INST[2][k] * D_ROWS * X_ROW_B[k]; draft_words[k] = pin_alloc<char>(b), memset(draft_words[k], k == X_FFN ? 0x80 : 0xff, b); }
    // whole tiles of the streaming product kernel (256 rows) where the matrix has enough of them
    auto cut = [&](int* at, int units, int whole, const double* w) {
        double sum = 0, a = 0;
        for (int r = 0; r < ng; r++) sum += w[r];
        for (int r = 0; r < ng; r++) at[r] = (int)lrint(units / whole * a / sum) * whole, a += w[r];
        at[ng] = units;
    };
    double w[NG_MAX] = {1, 1, 1, 1};
    if (ng == 4) w[1] = w[2] = 1.05;                         // 1 to 2 % shorter steps up to 12 rows: these two have no attention, only half of the gates each
    if (const char* s = getenv("GLIMMER_SHARES")) sscanf(s, "%lf,%lf,%lf,%lf", w, w + 1, w + 2, w + 3);   // measurements
    for (int r = 0; r < ng; r++) if (!(w[r] > 0.)) throw std::runtime_error("GLIMMER_SHARES: every card needs a share above 0");   // a product without rows is no launch
    cut(shares.o, HID / 16, 1, w), cut(shares.glu, FFN / 16, ng == 4 ? GRP / 16 : 8, w), cut(shares.down, HID / 16, 1, w);
    // (four: whole groups of 256 columns, without which h cannot come in parts: late_when)
    cut(shares.head, VOCAB / S_GRP, 4, w);                   // whole groups of 64 tokens
    for (int r = 0; r <= ng; r++) shares.head[r] *= S_GRP;
    const int half = HEADS * HD / 32;                        // units of a K/V head's output
    for (int r = 0; r < ng; r++) att_at[r + 1] = att_at[r] + cards[r].nkv * half;
    fprintf(stderr, "[glimmer] %d cards, exchange %s; FFN rows by card:", ng, p2p ? "from card to card (P2P)" : "through host memory");
    for (int r = 0; r < ng; r++) fprintf(stderr, " %d", (shares.glu[r + 1] - shares.glu[r]) * 16);
    fprintf(stderr, "\n");
}
Link Engine::Impl::link(const Card& k, int kind, int layer, const int* at, bool drafter) const {
    Link l{};
    l.ng = ng, l.rank = k.rank, l.host = !p2p;
    const int n = X_INST[p2p ? 0 : drafter ? 2 : 1][kind], i = layer % n;
    const size_t one = (drafter && !p2p ? D_ROWS : X_ROWS) * X_ROW_B[kind];
    char* const host = drafter ? draft_words[kind] : host_words[kind];
    if (p2p) {
        for (int g = 0; g < ng; g++) l.out[g] = cards[g].words[kind] + i * one;
        l.in = k.words[kind] + i * one;
        for (int s = 0; s < ng; s++) if (via[s] == k.rank) l.from = s, l.pass = l.out[third_card(s, k.rank)];
        if (via[k.rank] >= 0) l.out[third_card(k.rank, via[k.rank])] = nullptr;
    }
    else l.in = host + i * one, l.out[k.rank] = l.in, l.old = host + (i + n / 2) % n * one;
    if (at) for (int g = 0; g <= ng; g++) l.at[g] = at[g];
    return l;
}
// The rows of the packed first product that a card computes in a gathered step
Engine::Impl::RawForm Engine::Impl::raw_form(const Card& c, bool gated) const {
    if (c.nkv == KV_HEADS) return {0, RAW, RAW_ALL};
    if (!gated) return {c.kv0 * RAW_H, RAW_H, RAW_HEAD[c.kv0]};
    if (!c.kv0) return {GATE_H, RAW_Q, {{0}, {}, {16}, {17}}};
    return {RAW_H, RAW_Q, {{2}, {}, {0}, {1}}};
}
char* Engine::Impl::gate_words(const Card& at, int layer, bool old) const {
    const int n = X_INST[p2p ? 0 : 1][X_GATE], i = (layer + (old ? n / 2 : 0)) % n;
    // a card 1 that stores into one card only keeps the other's words, which are not the same, in its own memory; they are read and set back there
    const Card& m = p2p && via[1] >= 0 && at.rank == third_card(1, via[1]) ? cards[1] : at;
    return (p2p ? m.words[X_GATE] : host_words[X_GATE]) + i * X_ROWS * X_ROW_B[X_GATE];
}
Clear Engine::Impl::own_words(const Card& k, int layer, Whose w, Part part) const {
    Clear c{};
    int heads[NG_MAX + 1] = {};
    for (int r = 0; r < ng; r++) heads[r + 1] = heads[r] + cards[r].d.nkv * (HEADS / D_KV) * HD / 16;
    const int* at[X_KINDS] = {w == DRAFTER ? heads : att_at, shares.o, nullptr, shares.glu, shares.down, shares.o, nullptr};
    if (w == TARGET && part != LATE && gates && k.gn) for (int i = 0; i < X_INST[1][X_GATE]; i++)
        if (layer < 0 || i == (layer + X_INST[1][X_GATE] / 2) % X_INST[1][X_GATE]) c.r[c.n++] = {host_words[X_GATE] + i * X_ROWS * X_ROW_B[X_GATE] + k.g0 * (X_ROW_B[X_GATE] / KV_HEADS), X_ROW_B[X_GATE], (int)(X_ROW_B[X_GATE] / KV_HEADS * k.gn), EMPTY16};
    for (int kind = w == CONTEXT ? X_CTX : 0; kind < (w == CONTEXT ? X_CTX + 1 : X_CTX); kind++) {
        if (part != ALL && (kind == X_ATT || kind == X_O) != (part == EARLY)) continue;
        const int n = X_INST[w == DRAFTER ? 2 : 1][kind];
        const size_t one = (w == DRAFTER ? D_ROWS : X_ROWS) * X_ROW_B[kind];
        for (int i = 0; i < n; i++) {
            if (layer >= 0 && i != (layer + n / 2) % n) continue;
            char* b = (w == DRAFTER ? draft_words : host_words)[kind] + i * one;
            if (kind == X_TOP) { c.r[c.n++] = {b + k.rank * 4, X_ROW_B[kind], 4, EMPTY16}; continue; }
            const int a = at[kind][k.rank] * 16, bytes = at[kind][k.rank + 1] * 16 - a;
            if (!bytes) continue;
            for (int h = 0; h < (kind == X_FFN ? 1 : 2); h++) c.r[c.n++] = {b + h * (X_ROW_B[kind] / 2) + a, X_ROW_B[kind], bytes, kind == X_FFN ? EMPTY8 : EMPTY16};
        }
    }
    return c;
}

void Engine::Impl::alloc(Card& c) {
    const size_t R = c.R = whole_cards() && c.rings() ? cfg.max_rows : std::max(X_ROWS, 2 * D_CTX);   // (the drafter's context works on 5 x D_CTX rows in the FFN's buffer)
    const bool first = !c.rank;                              // logits, sampling and the drafter live on card 0
    c.h = dev_alloc<float>(R * HID);
    c.x = {dev_alloc<int8_t>(R * HID), dev_alloc<float>(R * HID / GRP + CHUNK_PAD), dev_alloc<float>(R), (int)R};
    c.raw = dev_alloc<bf16>(R * RAW), c.ao = dev_alloc<bf16>(R * 4096), c.y = dev_alloc<bf16>(R * HID);
    if (cards[0].d.on) c.tap = dev_alloc<bf16>(R * TAPS * HID);
    c.ao8 = dev_alloc<int8_t>(R * 4096), c.ffn8 = dev_alloc<int8_t>(R * FFN);
    c.ao_s = dev_alloc<float>(R * 4096 / GRP + CHUNK_PAD), c.ffn_s = dev_alloc<float>(R * FFN / GRP + CHUNK_PAD);
    c.amax_o = dev_alloc<float>(R), c.amax_f = dev_alloc<float>(R), c.ready = dev_alloc<unsigned>(4 + UN_REST), c.scratch = halves || streams ? dev_alloc<char>((size_t)512 << 16) : nullptr;
    // sums of rows that a step does not have are read and thrown away (row groups of 8): from then on they are those of some row, and no partial sum looks like EMPTYS
    GL_CK(cudaMemset(c.x.xs, 0, (R * HID / GRP + CHUNK_PAD) * 4)), GL_CK(cudaMemset(c.ao_s, 0, (R * 4096 / GRP + CHUNK_PAD) * 4)), GL_CK(cudaMemset(c.ffn_s, 0, (R * FFN / GRP + CHUNK_PAD) * 4));
    if (streams) {
        c.sync = dev_alloc<SyncSet>(2), c.hwords = dev_alloc<char>((size_t)FFN / 8 * H_ROWS * 16);
        GL_CK(cudaMemset(c.sync, 0, 2 * sizeof(SyncSet))), GL_CK(cudaMemset(c.hwords, 0xff, (size_t)FFN / 8 * H_ROWS * 16));
        const size_t b = unit_sums_bytes(c.sms, 4);
        for (uint4*& s : c.sums) s = reinterpret_cast<uint4*>(dev_alloc<char>(b)), GL_CK(cudaMemset(s, 0x80, b));
    }
    GL_CK(cudaMemset(c.ready, 0, 4 * (4 + UN_REST)));
    c.ws = reinterpret_cast<uint4*>(dev_alloc<char>(WS_BYTES)), c.ctr = dev_alloc<unsigned>(CHUNK_CTR(c.sms));
    GL_CK(cudaMemset(c.ctr, 0, CHUNK_CTR(c.sms) * 4));
    c.rope = dev_alloc<float4>(R * 32), c.inv = dev_alloc<float>(64);
    float inv[64];
    for (int i = 0; i < 64; i++) inv[i] = 1.f / powf(ROPE_THETA, 2.f * i / HD);
    GL_CK(cudaMemcpy(c.inv, inv, sizeof inv, cudaMemcpyHostToDevice));
    const size_t tb = tables(nullptr, cfg.max_rows, segs_of(cfg.max_rows, most_sms)).bytes;
    c.tables = dev_alloc<char>(tb), c.block_tables = dev_alloc<char>(tables(nullptr, pass_table(blocks), segs_of(64, most_sms)).bytes);
    for (int i = 0; i < PLAN_SLOTS; i++) { c.tables_h[i] = pin_alloc<char>(tb); GL_CK(cudaEventCreateWithFlags(&c.tables_ev[i], cudaEventDisableTiming)); }
    c.logits = dev_alloc<float>((size_t)(GRAPH_ROWS + 1) * VOCAB);
    if (first) {
        logit_rows = GRAPH_ROWS;
        logits_h = pin_alloc<float>((size_t)logit_rows * VOCAB);
        c.zmax = ng > 1 ? dev_alloc<float>(logit_rows + 1) : c.x.amax;
        c.smp = dev_alloc<SampleRow>(logit_rows), c.smp_h = pin_alloc<SampleRow>(logit_rows), c.chosen = pin_alloc<int>(logit_rows);
        c.held = dev_alloc<float>((size_t)cfg.slots * VOCAB), c.held_max = dev_alloc<float>(cfg.slots), c.one = dev_alloc<float>(VOCAB);
        c.masks = pin_alloc<uint32_t>((size_t)cfg.slots * 8 * (VOCAB / 32));
    }
    if (ng > 1) alloc_ranges(c);
    if (first) for (int r = 1; r < ng; r++) {                // the best tokens of the other slices arrive here
        const size_t b = (size_t)(GRAPH_ROWS + 1) * (H_MOST + 1) * sizeof(uint2);
        char* p = p2p ? dev_alloc<char>(b) : pin_alloc<char>(b);
        if (p2p) GL_CK(cudaMemset(p, 0xff, b)); else memset(p, 0xff, b);
        head_words.in[r] = reinterpret_cast<uint2*>(p);
    }
    if (p2p) for (int k = 0; k < X_KINDS; k++) { const size_t b = X_INST[0][k] * X_ROWS * X_ROW_B[k]; c.words[k] = dev_alloc<char>(b); GL_CK(cudaMemset(c.words[k], k == X_FFN ? 0x80 : 0xff, b)); }
    if (const char* s = getenv("GLIMMER_STALL")) c.stall = (unsigned)atoi(s) * 7919u + c.rank * 104729u + 1u;
    AttP& a = c.att;
    a.d = {HEADS / KV_HEADS * c.nkv, c.nkv, HEADS / KV_HEADS}, a.kv0 = c.kv0, a.nkv = KV_HEADS, a.q8 = dev_alloc<char>(2 * R * (kv_set.win().wide ? W_QB : 2048)), a.qs = dev_alloc<float>(2 * R * 16), a.qcap = (int)R, c.qtiles = 2 * (int)R;
    a.part = dev_alloc<char>((size_t)MAX_PARTS * PART_B + R * FFN * sizeof(bf16)), c.ffn = reinterpret_cast<bf16*>(a.part + (size_t)MAX_PARTS * PART_B);   // side by side: front_parts
    a.fold = dev_alloc<char>(fold_bytes(c.sms)), a.sync = dev_alloc<unsigned>(1);
    GL_CK(cudaMemset(a.sync, 0, 4));
    a.y = c.ao, a.ldy = 4096, a.amax = c.amax_o, a.yq = c.ao8, a.ys = c.ao_s, a.lds = (int)R;
    a.qscale = QK_SCALE * A_LOG, a.gate = true, a.qn = a.kn = nullptr;
    a.tail = dev_alloc<char>((size_t)TREE_BRANCHES * c.nkv * tail_bytes(kv_set.win().wide)), a.twice = nullptr;
    c.slots.resize(cfg.slots);
    for (Slot& s : c.slots) s.pt = dev_alloc<uint32_t>((size_t)KV_HEADS * PT_N), s.rt = dev_alloc<uint32_t>(kv_set.rings()), s.drt = dev_alloc<uint32_t>(D_LAYERS * D_KV);
}
void Engine::Impl::alloc_pool(Card& c) {
    size_t fr, tot;
    GL_CK(qe_mem_info(&fr, &tot));
    const int rings = (c.rings() ? kv_set.rings() : 0) + (c.d.on ? D_LAYERS * c.d.nkv : 0);
    double want = cfg.pool_gb > 0 ? cfg.pool_gb * 1e9 : (double)fr - c.keep;   // (0.6 GB, or GLIMMER_KEEP_GB)
    if (!c.nkv) want = (double)cfg.slots * rings * PAGE_B;   // window rings only, of every slot
    else if (commit_cap > 0 && commit_cap < std::min(want, (double)fr - 3e8)) {
        fprintf(stderr, "[glimmer] card %d: the K/V pool is cut to %.2f GB of %.2f by the Windows commit limit (%.1f GB of RAM + pagefile left, %.1f GB of it kept for the server): "
                        "a system-managed pagefile on a disk with free space, or a larger one, gives more context (docs/windows.md)\n", c.dev, commit_cap / 1e9, std::min(want, (double)fr - 3e8) / 1e9,
                commit_seen / 1e9, commit_margin(ng) / 1e9);
        want = commit_cap;
    }
    const uint32_t pages = map_pool(c, (size_t)std::max((double)PAGE_B, std::min(want, (double)fr - 3e8)));
    c.pool.resize(pages);
    if (!c.nkv) fprintf(stderr, "[glimmer] card %d: %.2f GB, %u pages for %d window rings of %d pages\n", c.dev, pages * (double)PAGE_B / 1e9, pages, cfg.slots, rings);
    else fprintf(stderr, "[glimmer] card %d: K/V pool %.2f GB, %u pages: %lld positions beside the window rings of %d conversations, %.0f MB each\n", c.dev, pages * (double)PAGE_B / 1e9, pages,
            std::max(0ll, (long long)pages - (long long)cfg.slots * rings) / c.nkv * PAGE_POS, cfg.slots, rings * (double)PAGE_B / 1e6);
}

std::vector<Gpu> gpus(const std::vector<int>& asked, int& present) {
    present = 0;
    if (cudaGetDeviceCount(&present) != cudaSuccess) present = 0;
    std::vector<Gpu> v;
    for (int d : asked) {
        Gpu g{d, false, 0, 0, 0., keep_of(keep_list(), asked, d)};
        cudaDeviceProp pr;
        size_t fr = 0, tot = 0;
        if (d >= 0 && d < present && cudaGetDeviceProperties(&pr, d) == cudaSuccess) {
            g.arch = pr.major * 10 + pr.minor, g.sms = pr.multiProcessorCount;
            g.ok = g.arch < 86 || (cudaSetDevice(d) == cudaSuccess && qe_mem_info(&fr, &tot) == cudaSuccess);   // (the figure that the pools go by)
            g.free = (double)fr;
            cudaFuncAttributes fa;
            g.code = g.arch < 86 || !g.ok || cudaFuncGetAttributes(&fa, k_embed) == cudaSuccess;   // else the start would seem to work and every request fail
            if (!g.code) cudaGetLastError();   // (the error stays set and would stop the first launch on another card)
        }
        v.push_back(g);
    }
    return v;
}
bool embedding_on_cards(int cards) { return embed_on_cards(cards); }
void leave(const std::vector<int>& cards) { for (int d : cards) if (cudaSetDevice(d) == cudaSuccess) cudaDeviceReset(); }

#ifdef GL_CLOCKS
// Where a layer in halves spends its time: all blocks of its first launch (the attention's half) start together, so on every SM's own clock that start is the layer's zero, until the next one
static void print_events(Engine::Impl& e, Card& k, int T) {
    unsigned n = 0;
    ClockEvent* d = nullptr;
    e.on(k), GL_CK(cudaMemcpyFromSymbol(&n, g_events_n, 4)), GL_CK(cudaMemcpyFromSymbol(&d, g_events, sizeof d));
    n = std::min(n, 1u << 20);
    std::vector<ClockEvent> v(n);
    if (!n) return;
    GL_CK(cudaMemcpy(v.data(), d, n * sizeof(ClockEvent), cudaMemcpyDeviceToHost));
    std::map<int, std::vector<const ClockEvent*>> by;
    for (const ClockEvent& x : v) by[x.sm].push_back(&x);
    const int tl_o = 0, blocks_o = (e.shares.o[k.rank + 1] - e.shares.o[k.rank] + 2) / early_tiles_of((T + 7) / 8), blocks_d = (e.shares.down[k.rank + 1] - e.shares.down[k.rank] + 2) / early_tiles_of((T + 7) / 8);
    (void)tl_o;
    // what: (launch, part of its blocks, place): us from the layer's zero, by layer
    std::map<std::string, std::map<int, std::vector<double>>> at;
    std::map<int, int> layer_of;
    for (auto& [sm, q] : by) {
        std::sort(q.begin(), q.end(), [](const ClockEvent* a, const ClockEvent* b) { return a->start < b->start; });
        long long zero = 0;
        int layer = -1;
        bool behind = false;                                 // down's launch has begun: products of gate_up's kind are card 1's gates
        for (size_t i = 0; i < q.size(); i++) {
            const ClockEvent& x = *q[i];
            const int tb = x.kind == 4 ? blocks_o : blocks_d;
            const bool opens = x.kind == 4 && x.block < T + tb + T && (i == 0 || q[i - 1]->kind != 4);
            if (opens) { if (zero && x.start - zero < 240 * 1800 /* else: from step to step */) at["next layer's zero"][layer].push_back((x.start - zero) / 1800.); zero = x.start, layer++, behind = false; }
            if (!zero || layer < 0 || x.start - zero > 260 * 1800) continue;   // (no block of the first launch on this SM: the zero is an older layer's)
            const double s0 = (x.start - zero) / 1800.;
            auto put = [&](const char* what, int place) { if (x.t[place]) at[what][layer].push_back(s0 + x.t[place] / 1800.); };
            auto end = [&](const char* what) { at[what][layer].push_back(s0 + x.end / 1800.); };
            if (x.kind == 4) {
                if (x.block < T) put("a1 o: rows ready", 1);
                else if (x.block < T + tb) put("a2 o: tiles see the gate", 2), put("a3 o: tiles multiplied", 3), put("a4 o: columns sent", 5);
                else put("a5 o: last word of a row", 0), put("a6 o: row ready, INT8", 1);
                end("a7 o: blocks end");
            } else if (x.kind == 0) at[behind ? "e0 card 1's gates: blocks start" : "b1 gate_up: blocks start"][layer].push_back(s0), end(behind ? "e1 card 1's gates: blocks end" : "b2 gate_up: blocks end");
            else if (x.kind == 2) at["e2 gates on their way: blocks start"][layer].push_back(s0), end("e3 gates on their way: blocks end");
            else if (x.kind == 5) {
                behind = true;
                if (x.block < T + tb + T) at["c0 down: blocks start"][layer].push_back(s0);
                if (x.block < T) put("c1 down: largest value known", 0), put("c2 down: rows ready (first gate)", 1), end("c3 down: rows' blocks end");
                else if (x.block < T + tb) put("c4 down: tiles see the gate", 2), put("c5 down: first late part there", 6), put("c6 down: last late part there", 4), put("c7 down: tiles multiplied", 3), put("c8 down: columns sent", 5);
                else if (x.block < T + tb + T) put("d1 residual: last word of a row", 0), put("d2 residual: row ready, INT8", 1);
                else put("d3 next product: gate seen", 2), put("d4 next product: multiplied", 3), end("d5 next product: blocks end");
            }
        }
    }
    printf("ACCOUNT card %d, %d rows, %u blocks: us from the start of the layer's first launch (1,800 ticks a us), mean over the layers of the first, middle and last block\n", k.rank, T, n);
    for (auto& [what, layers] : at) {
        double a = 0, b = 0, c = 0; int m = 0; size_t blocks = 0;
        for (auto& [l, w] : layers) { std::sort(w.begin(), w.end()); a += w[0], b += w[w.size() / 2], c += w.back(), m++, blocks += w.size(); }
        printf("ACCOUNT %-36s %7.1f %7.1f %7.1f   (%d layers, %.0f blocks each)\n", what.c_str(), a / m, b / m, c / m, m, (double)blocks / m);
    }
}
static void print_clocks(Engine::Impl& e, Card& k, int T) {
    std::vector<char> b(sizeof(Clocks));
    e.on(k), GL_CK(cudaMemcpyFromSymbol(b.data(), g_clocks, sizeof(Clocks)));
    const Clocks& c = *reinterpret_cast<const Clocks*>(b.data());
    const double mhz = 1800.;                                // about; clocks and times are compared within a run
    printf("CLOCKS card %d, %d rows, us from a block's start at %.0f MHz: first..middle..last block\n", k.rank, T, mhz);
    const char* n[4] = {"o", "gate_up", "down", "next first product"};
    for (int j = 0; j < 4; j++) clock_print(c, j, 0, T, n[j], {"last word", "row ready"}, mhz), clock_print(c, j, 0, k.sms, "", {"", "", "gate seen", "read", "last late columns there, or read of the second wave", "columns sent", "", "first late columns there"}, mhz);
}
#endif
Engine::Engine(const Config& c) : p(new Impl(c)) {}
Engine::~Engine() {
    if (p->front.can) fprintf(stderr, "[glimmer] old keys on card 1: %ld prompt chunks and %ld steps had them, %ld pages were copied (%.2f GB held)\n", p->front.chunks, p->front.steps, p->front.shifts, p->front.vm.mapped_bytes() / 1e9);
    if (p->order) printf("ORDER: %lld launches, %d uses of the same memory without an order  %s\n", p->order->launches(), p->order->bad(), p->order->bad() ? "FAILED" : "OK");
    if (alive()) {
        for (int r = 0; r < p->ng; r++) { Card& k = p->cards[r]; cudaSetDevice(k.dev), cudaStreamSynchronize(k.s), cudaStreamSynchronize(k.copies); if (k.xs) cudaStreamSynchronize(k.xs); }
#ifdef GL_CLOCKS
        if (getenv("GLIMMER_CLOCKS")) for (int r = 0; r < p->ng; r++) { const int T = atoi(getenv("GLIMMER_CLOCKS")); if (T > HALF_ROWS) print_clocks(*p, p->cards[r], T); else print_events(*p, p->cards[r], T); }
#endif
        p->tower.v.reset();                                   // it works in our memory
        for (int r = 0; r < p->ng; r++) { Card& k = p->cards[r]; cudaSetDevice(k.dev); for (auto& g : k.graphs) cudaGraphExecDestroy(g.second); k.vm.free_all(); }
        p->front.vm.free_all();
        p->mem.free_all();
        for (int r = 0; r < p->ng; r++) { Card& k = p->cards[r]; cudaSetDevice(k.dev), cudaStreamDestroy(k.s), cudaStreamDestroy(k.copies); if (k.xs) cudaStreamDestroy(k.xs); }
    }
    if (memory() == &p->mem) memory() = nullptr;
}
void Engine::record(const SteerRow& steer) {
    std::vector<int> ids(GRAPH_ROWS, 1);
    if (const int z = p->now.zero) {                         // rounds of several conversations have as few rows too, and a graph of their own
        sync(), p->now.zero = 0;
        for (int n = 1; n <= std::min(z, 16); n++) forward({{0, 0, ids.data(), n, n, steer}});
        sync(), p->now.zero = z;
        std::vector<int> parent(WZ_TOK);                     // longer chains are not its rounds, trees are
        for (int i = 0; i < WZ_TOK; i++) parent[i] = i % 11 ? i - 1 : i ? 0 : -1;
        for (int n = 17; n <= z; n++) forward({{0, 0, ids.data(), n, n, steer, parent.data()}});
    }
    for (int n = 1; n <= GRAPH_ROWS; n++) forward({{0, 0, ids.data(), n, n, steer}});   // the last of all: the drafter's warm-up takes the rows of the step before it
}
double Engine::warmup() {
    const auto t0 = std::chrono::steady_clock::now();
    if (!grow(0, GRAPH_ROWS + D_B)) return 0.;
    auto free_now = [&] {                                    // bytes, of each card
        std::vector<double> v;
        for (int r = 0; r < p->ng; r++) { size_t f = 0, t = 0; p->on(p->cards[r]), v.push_back(qe_mem_info(&f, &t) == cudaSuccess ? (double)f : 1e18); }
        p->on(p->c);
        return v;
    };
    const std::vector<double> before = free_now();
    record({});
    const std::vector<double> behind = free_now();
    if (can_draft()) for (int n = 1; n <= GRAPH_ROWS; n++) for (int i = 0; i < (p->ng > 1 && p->p2p ? X_INST[0][X_CTX] : 1); i++) context({{0, GRAPH_ROWS, -1, 0, n}});
    if (can_draft()) for (int n = 1; n <= (draft_pack ? std::clamp(p->cfg.slots, 8, p->blocks) : 8); n++) draft(std::vector<Block>(n, Block{0, GRAPH_ROWS, 1, 0, 0}));   // the same place several times: only the graph matters
    sync(), truncate(0, 0);
    const char* e = getenv("GLIMMER_STEER_GRAPHS");          // 0: graphs of steps with a steering vector are recorded at first use, not at the start
    if (p->c.vectors && !(e && !strcmp(e, "0"))) {           // those with a vector last: where the pool cannot give way for them, only they go short
        const auto t1 = std::chrono::steady_clock::now();
        p->pool_leaves(true);                                // (slot 0 has no page then: those that go are the last ones, which are taken first)
        const std::vector<double> now = free_now();
        bool fit = true;                                     // they are as large as those without
        for (int r = 0; r < p->ng; r++) fit = fit && now[r] >= before[r] - behind[r] + 64e6;
        if (fit && grow(0, GRAPH_ROWS + D_B)) {
            record({0, 0, 0, LAYERS - 1, 1.f}), sync(), truncate(0, 0);
            fprintf(stderr, "[glimmer] steering: the graphs of steps with a vector are recorded, %.1f s\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count());
        } else fprintf(stderr, "[glimmer] steering: no memory now for the graphs of steps with a vector, they are recorded at first use as far as there is room; without a graph such a step is a little slower\n");
    }
    p->pool_leaves(false);
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}
// f on every card in turn, with that card as the current one
template <class F> static void in_turn(Engine::Impl& e, F f) {
    for (int r = 0; r < e.ng; r++) { if (e.ng > 1) e.on(e.cards[r]); f(e.cards[r]); }
    if (e.ng > 1) e.on(e.c);
}
}  // namespace gl
#include "memory_guard.cuh"
#include "kv_fronts.cuh"
#include "vision_work.cuh"
namespace gl {
void Engine::sync() { in_turn(*p, [&](Card& c) { GL_CK(cudaStreamSynchronize(c.s)); p->joined(c.s); }); p->team.rouse(); }
int Engine::cards() const { return p->ng; }
long long Engine::pool_positions() const {
    long long n = 1ll << 60;
    for (const Card& c : p->cards) if (c.rank < p->ng && c.nkv && c.pool.size()) n = std::min(n, (long long)c.pool.size() / c.nkv * PAGE_POS);
    return n == 1ll << 60 ? 0 : n;
}

bool Engine::grow(int slot, int n) {
    if (n > PT_N * PAGE_POS) return false;
    const int need = (n + PAGE_POS - 1) / PAGE_POS;
    auto have = [&](const Card& c) { return (int)c.slots.at(slot).pages[c.kv0].size(); };
    auto ring = [&](const Card& c) { return c.rings() && c.slots[slot].ring.empty() ? kv_set.rings() : 0; };
    auto dring = [&](const Card& c) { return c.d.on && c.slots[slot].dring.empty() ? D_LAYERS * c.d.nkv : 0; };
    for (int r = 0; r < p->ng; r++) {
        const Card& c = p->cards[r];
        if (c.pool.free_pages() < (uint32_t)(ring(c) + dring(c) + std::max(0, need - have(c)) * c.nkv)) return false;
    }
    in_turn(*p, [&](Card& c) {
        Slot& s = c.slots[slot];
        auto rings = [&](std::vector<uint32_t>& v, int k, uint32_t* table) {
            if (!k) return;
            for (int i = 0; i < k; i++) v.push_back(c.pool.take());
            GL_CK(cudaMemcpy(table, v.data(), k * 4, cudaMemcpyHostToDevice));
        };
        const int old = have(c);
        rings(s.ring, ring(c), s.rt), rings(s.dring, dring(c), s.drt);
        for (int k = c.kv0; k < c.kv0 + c.nkv; k++) {
            while ((int)s.pages[k].size() < need) s.pages[k].push_back(c.pool.take());
            if (need > old) GL_CK(cudaMemcpy(s.pt + (size_t)k * PT_N + old, s.pages[k].data() + old, (need - old) * 4, cudaMemcpyHostToDevice));
        }
        s.n = std::max(s.n, n);
    });
    return true;
}
void Engine::truncate(int slot, int n) {
    const size_t keep = (n + PAGE_POS - 1) / PAGE_POS;
    p->synced[slot] = std::min(p->synced.at(slot), n);
    if (n && p->c.slots.at(slot).pages[0].size() <= keep) { for (int r = 0; r < p->ng; r++) { Slot& s = p->cards[r].slots[slot]; s.n = std::min(s.n, n); } return; }
    in_turn(*p, [&](Card& c) {
        Slot& s = c.slots[slot];
        GL_CK(cudaStreamSynchronize(c.s)), GL_CK(cudaStreamSynchronize(c.copies));   // nothing reads the pages any more
        p->joined(c.s), p->joined(c.copies);
        if (c.xs) GL_CK(cudaStreamSynchronize(c.xs)), p->joined(c.xs);   // copies of old pages for card 1 that a step sent beside itself (kv_fronts.cuh, GLIMMER_FRONT=1)
        for (auto& v : s.pages) while (v.size() > keep) c.pool.drop(v.back()), v.pop_back();
        if (!n) for (auto* v : {&s.ring, &s.dring}) { for (uint32_t q : *v) c.pool.drop(q); v->clear(); }
        s.n = std::min(s.n, n);
    });
}
static void copy_page(Card& c, uint32_t from, uint32_t to) { GL_CK(cudaMemcpyAsync(c.att.pool + to * PAGE_B, c.att.pool + from * PAGE_B, kv_set.page_bytes(), cudaMemcpyDeviceToDevice, c.s)); }
bool Engine::fork(int from, int to, int n) {
    if (n > p->c.slots.at(from).n || !p->c.slots.at(to).pages[0].empty()) throw std::runtime_error("fork: positions without pages, or a slot in use");
    const int full = n / PAGE_POS, part = n % PAGE_POS != 0;
    if (part) for (int r = 0; r < p->ng; r++) if (p->cards[r].pool.free_pages() < (uint32_t)p->cards[r].nkv) return false;
    in_turn(*p, [&](Card& c) {
        const Slot& a = c.slots[from];
        Slot& b = c.slots[to];
        for (int k = c.kv0; k < c.kv0 + c.nkv; k++) {
            for (int i = 0; i < full; i++) c.pool.share(a.pages[k][i]), b.pages[k].push_back(a.pages[k][i]);
            if (part) b.pages[k].push_back(c.pool.take()), copy_page(c, a.pages[k][full], b.pages[k][full]);
            if (full + part) GL_CK(cudaMemcpy(b.pt + (size_t)k * PT_N, b.pages[k].data(), (size_t)(full + part) * 4, cudaMemcpyHostToDevice));
        }
        b.n = n;
    });
    p->synced[to] = 0;                                       // the rings come later: copy_window, load_window
    return true;
}
bool Engine::own(int slot, int n) {
    const size_t i = n / PAGE_POS;
    bool ok = true;
    in_turn(*p, [&](Card& c) {
        Slot& s = c.slots.at(slot);
        for (int k = c.kv0; ok && k < c.kv0 + c.nkv; k++) {
            if (i >= s.pages[k].size() || c.pool.owners(s.pages[k][i]) == 1) continue;
            const uint32_t q = c.pool.take(), old = s.pages[k][i];
            if (q == KvPool::NONE) { ok = false; break; }
            copy_page(c, old, q);
            GL_CK(cudaStreamSynchronize(c.s));               // no step reads the old number, the copy is made
            s.pages[k][i] = q, c.pool.drop(old);
            GL_CK(cudaMemcpy(s.pt + (size_t)k * PT_N + i, &s.pages[k][i], 4, cudaMemcpyHostToDevice));
        }
    });
    return ok;
}
int Engine::pages_free() const {                             // of the fuller card. The one without global pages has rings for every slot
    int n = 1 << 30;
    for (int r = 0; r < p->ng; r++) if (p->cards[r].nkv) n = std::min(n, (int)p->cards[r].pool.free_pages() / p->cards[r].nkv);
    return n;
}
int Engine::pages_of_rings() const {
    int n = 0;
    for (int r = 0; r < p->ng; r++) if (const Card& c = p->cards[r]; c.nkv) n = std::max(n, (kv_set.rings() + (c.d.on ? D_LAYERS * c.d.nkv : 0)) / c.nkv);
    return n;
}
static_assert(WIN_TILES == WINDOW / KT + 1 && Engine::UNIT_B == HOST_UNIT_B && Engine::SLAB_UNITS == WINDOW_LAYERS * KV_HEADS + D_LAYERS * D_KV, "a unit holds the tiles of one INT8 ring's window, a slab those of a conversation");
static_assert(Engine::PAGE_UNITS / KV_HEADS * Engine::UNIT_B >= (size_t)GLOBAL_LAYERS * PAGE_TILES * T4_B, "two units hold a page");
int Engine::win_units() { return host_units(kv_set.win(), WINDOW_LAYERS * KV_HEADS) + D_LAYERS * D_KV; }

void Engine::Impl::after(Card& c, cudaStream_t s, cudaEvent_t e, cudaStream_t first) {
    GL_CK(cudaEventRecord(e, first));
    if (order) order->record(e, first);
    wait(c, s, e);
}
// Saved from the card whose steps write a ring, loaded into every card that has it
void Engine::Impl::window(int slot, int pos, const std::vector<char*>& units, bool save) {
    if ((int)units.size() < Engine::win_units()) throw std::runtime_error("window: too few units");
    const int t0 = std::max(0, pos - WINDOW) / KT, t1 = (pos + KT - 1) / KT, n = t1 - t0;
    if (!save) synced[slot] = pos;
    if (n <= 0) return;
    in_turn(*this, [&](Card& c) {
        const Slot& s = c.slots.at(slot);
        after(c, c.copies, c.step_ev, c.s);   // behind the steps; loads too: the tower may have had these pages
        auto go = [&](char* d, char* h, size_t b, size_t seen) {   // seen: without a tile that is not full yet: the steps behind write other keys of it than those the copy is for
            if (order && seen) note(c.copies, save ? "window to host memory" : "window from host memory", {{d, seen, !save}});
            GL_CK(save ? cudaMemcpyAsync(h, d, b, cudaMemcpyDeviceToHost, c.copies) : cudaMemcpyAsync(d, h, b, cudaMemcpyHostToDevice, c.copies));
        };
        const bool half = save && pos % KT;                  // the last tile is not full
        const KvForm &f = kv_set.win(), &fd = KV_FORM[KV_I8];
        for (int r = 0; !s.ring.empty() && r < WINDOW_LAYERS * KV_HEADS; r++) {
            const int kv = r % KV_HEADS;
            if (save && (kv < c.kv0 || kv >= c.kv0 + c.nkv)) continue;
            host_pieces(f, r, t0, n, [&](int p, size_t at, int u, size_t in, int m, bool end) { go(c.att.pool + s.ring[p] * PAGE_B + at, units[u] + in, (size_t)m * f.tile_b, (size_t)(m - (half && end)) * f.tile_b); });
        }
        for (int j = 0; j < (int)s.dring.size(); j++) {      // the drafter's: INT8, a unit each. The place in the copy does not depend on the cards
            char* const h = units[host_units(f, WINDOW_LAYERS * KV_HEADS) + j / c.d.nkv * D_KV + c.d.kv0 + j % c.d.nkv];
            ring_stretches(fd, t0, n, [&](int t, int m) { go(c.att.pool + s.dring[j] * PAGE_B + ring_byte(fd, 0, t), h + (size_t)(t - t0) * fd.tile_b, (size_t)m * fd.tile_b, (size_t)(m - (half && t + m == t1)) * fd.tile_b); });
        }
        if (!save) { after(c, c.s, c.copy_ev, c.copies); }   // the next step reads them
    });
}
void Engine::Impl::page(int slot, int page, char* const* units, bool save) {
    const size_t b = kv_set.page_bytes();
    in_turn(*this, [&](Card& c) {
        if (!c.nkv) return;
        const Slot& s = c.slots.at(slot);
        after(c, c.copies, c.step_ev, c.s);   // behind the steps; loads too: the tower may have had these pages
        for (int k = c.kv0; k < c.kv0 + c.nkv; k++)
            for (size_t at = 0, u = k * PAGE_UNITS / KV_HEADS; at < b; at += UNIT_B, u++) {
                char* d = c.att.pool + s.pages[k].at(page) * PAGE_B + at;
                const size_t n = std::min(UNIT_B, b - at);
                if (order) note(c.copies, save ? "page to host memory" : "page from host memory", {{d, n, !save}});
                GL_CK(save ? cudaMemcpyAsync(units[u], d, n, cudaMemcpyDeviceToHost, c.copies) : cudaMemcpyAsync(d, units[u], n, cudaMemcpyHostToDevice, c.copies));
            }
        if (!save) for (int k = c.kv0; k < c.kv0 + c.nkv; k++) c.pool.written(s.pages[k].at(page));
        if (!save) { after(c, c.s, c.copy_ev, c.copies); }
    });
}
void Engine::copy_window(int from, int to, int pos) {
    const int t0 = std::max(0, pos - WINDOW) / KT, t1 = (pos + KT - 1) / KT;
    in_turn(*p, [&](Card& c) {
        const Slot &a = c.slots.at(from), &b = c.slots.at(to);
        if (a.ring.size() != b.ring.size() || a.dring.size() != b.dring.size()) throw std::runtime_error("copy_window: a slot without rings");
        auto go = [&](const KvForm& f, const std::vector<uint32_t>& x, const std::vector<uint32_t>& y, int rings) {
            for (int r = 0; r < rings; r++) ring_stretches(f, t0, t1 - t0, [&](int t, int m) {
                const int p = ring_page(f, r, t);
                const size_t at = ring_byte(f, r, t);
                GL_CK(cudaMemcpyAsync(c.att.pool + y[p] * PAGE_B + at, c.att.pool + x[p] * PAGE_B + at, (size_t)m * f.tile_b, cudaMemcpyDeviceToDevice, c.s));
            });
        };
        go(kv_set.win(), a.ring, b.ring, a.ring.empty() ? 0 : WINDOW_LAYERS * KV_HEADS), go(KV_FORM[KV_I8], a.dring, b.dring, (int)a.dring.size());
    });
    p->synced[to] = std::min(p->synced[from], pos);
}
void Engine::save_window(int slot, int pos, const std::vector<char*>& u) { p->window(slot, pos, u, true); }
void Engine::load_window(int slot, int pos, const std::vector<char*>& u) { p->window(slot, pos, u, false); }
void Engine::save_page(int slot, int page, char* const* u) { p->page(slot, page, u, true); }
void Engine::load_page(int slot, int page, char* const* u) { p->page(slot, page, u, false); }
void Engine::copies_done() { in_turn(*p, [&](Card& c) { GL_CK(cudaStreamSynchronize(c.copies)); p->joined(c.copies); }); }
constexpr size_t HOST_SLAB = Engine::SLAB_UNITS * Engine::UNIT_AT, HOST_PIECE = 3 * Engine::UNIT_AT;   // no copy crosses a unit
char* Engine::host_slab(bool aside) { return commit_short((double)HOST_SLAB) ? nullptr : slab_alloc(HOST_SLAB, HOST_PIECE, aside); }   // (Windows: none while RAM + pagefile are short)
double Engine::host_most() const {
    double most = 1e18;
#ifdef _WIN32
    // WDDM: pinned memory is mapped into every card, and all of these together end at about the adapters' budget of system memory (half of the RAM). Beyond it the next call to the driver
    // fails, whatever it is. 85 % of it, as the 27B plans
    if (const char* e = getenv("QE_WIN_PIN_CAP_GB")) return atof(e) > 0. ? atof(e) * 1e9 : most;   // host memory that a card may map, GB; 0: no limit
    for (int r = 0; r < p->ng; r++) {
        cudaDeviceProp pr;
        if (cudaGetDeviceProperties(&pr, p->cards[r].dev) != cudaSuccess) continue;
        if (const double b = qe_win_gpu_sysmem_budget(pr.luid); b > 0.) most = std::min(most, 0.85 * b / p->ng);
    }
#endif
    return most;
}
void Engine::set_vectors(const std::vector<float>& w, int n) {
    if (w.size() != (size_t)n * 2 * LAYERS * HID) throw std::runtime_error("steering vectors: unexpected size");
    in_turn(*p, [&](Card& c) { c.vectors = dev_alloc<float>(w.size()); GL_CK(cudaMemcpy(c.vectors, w.data(), w.size() * 4, cudaMemcpyHostToDevice)); });
}
void Engine::poison() { sync(); in_turn(*p, [](Card& c) { for (uint32_t i = 0; i < c.pool.size(); i++) c.pool.written(i); GL_CK(cudaMemset(c.att.pool, 0xff, (size_t)c.pool.size() * PAGE_B)); }); }
void Engine::repeat(int slot, int have, int n) {
    sync();
    in_turn(*p, [&](Card& c) {
        Slot& s = c.slots.at(slot);
        for (int k = c.kv0; k < c.kv0 + c.nkv; k++) {
            while ((int)s.pages[k].size() > have / PAGE_POS) c.pool.drop(s.pages[k].back()), s.pages[k].pop_back();
            for (int i = have / PAGE_POS; i < n / PAGE_POS; i++) { const uint32_t q = s.pages[k][i % (have / PAGE_POS)]; c.pool.share(q), s.pages[k].push_back(q); }
            GL_CK(cudaMemcpy(s.pt + (size_t)k * PT_N, s.pages[k].data(), s.pages[k].size() * 4, cudaMemcpyHostToDevice));
        }
        s.n = n;
    });
}
void Engine::use() const { int d = -1; if (cudaGetDevice(&d) != cudaSuccess || d != p->c.dev) GL_CK(cudaSetDevice(p->c.dev)); }   // asked every time: other libraries (the image tower) move it
bool Engine::alive() const {
    cudaGetLastError();
    size_t a, b;
    bool ok = true;
    for (int r = p->ng - 1; r >= 0; r--) { const Card& c = p->cards[r]; ok &= cudaSetDevice(c.dev) == cudaSuccess && (!c.s || cudaStreamQuery(c.s) != cudaErrorLaunchFailure) && cudaMemGetInfo(&a, &b) == cudaSuccess; }
    return ok;
}
void Engine::host_free(char* s) { slab_free(s, HOST_SLAB, HOST_PIECE); }
int Engine::max_rows() const { return p->cfg.max_rows; }
void Engine::forward(const std::vector<Run>& runs) { p->forward(runs); }
const float* Engine::logits(int first, int n) {
    if (first < 0 || n < 1 || first + n > p->nwant) throw std::runtime_error("logits: no such rows");
    if (p->ng > 1) p->whole_rows(first, n);
    p->note(p->c.s, "logits to the host", {{p->c.logits + (size_t)first * VOCAB, (size_t)n * VOCAB * 4, false}});
    GL_CK(cudaMemcpyAsync(p->logits_h, p->c.logits + (size_t)first * VOCAB, (size_t)n * VOCAB * 4, cudaMemcpyDeviceToHost, p->c.s));
    GL_CK(cudaStreamSynchronize(p->c.s));
    p->joined(p->c.s);
    return p->logits_h;
}
std::vector<int8_t> Engine::draft_rows() {
    const int B = p->c.d.out[0].places;
    std::vector<int8_t> x((size_t)B * HID), v(x.size());
    GL_CK(cudaStreamSynchronize(p->c.s));
    GL_CK(cudaMemcpy(x.data(), p->c.d.q8.q + HID, x.size(), cudaMemcpyDeviceToHost));
    for (int r = 0; r < B; r++) for (int k = 0; k < HID; k++) v[(size_t)r * HID + k] = x[(size_t)r * HID + x_pos(k)];
    return v;
}
std::vector<uint16_t> Engine::taps(int rows) {
    std::vector<uint16_t> v((size_t)rows * TAPS * HID);
    GL_CK(cudaStreamSynchronize(p->c.s));
    GL_CK(cudaMemcpy(v.data(), p->c.tap, v.size() * 2, cudaMemcpyDeviceToHost));
    return v;
}
// The rule on the host, for a row whose kept set ends among more tokens than the kernel sorts. v: the row after the kernel (cap, bias, penalties,
// masks are in it)
static int rule_on_host(const float* v, const SampleRow& r) {
    std::vector<int> id(VOCAB);
    for (int i = 0; i < VOCAB; i++) id[i] = i;
    std::sort(id.begin(), id.end(), [&](int a, int b) { return v[a] > v[b] || (v[a] == v[b] && a < b); });
    const float m = v[id[0]];
    size_t n = r.top_k > 0 ? std::min<size_t>(r.top_k, VOCAB) : VOCAB;
    auto mass = [&](int i) { const float d = (m - v[i]) * r.it; return d < 32.f ? (unsigned long long)(expf(-d) * 4294967296.f) : 0ull; };
    unsigned long long total = 0, a = 0;
    for (size_t k = 0; k < n; k++) total += mass(id[k]);
    if (r.top_p < 1.f) { const auto want = std::max(1ull, (unsigned long long)((double)total * r.top_p)); size_t k = 0; while (k < n && a < want) a += mass(id[k++]); n = k; }
    const float low = r.min_p > 0.f ? m * r.it + ln_pos(std::min(r.min_p, 1.f)) : -1e38f;
    float b = -1e38f;
    int best = id[0];
    for (size_t k = 0; k < n; k++) {
        const int i = id[k];
        const float y = v[i] * r.it;
        if (v[i] <= S_OUT || y < low) continue;
        const float g = y + gumbel(r.key, i);
        if (g > b || (g == b && i < best)) b = g, best = i;
    }
    return best;
}
void Engine::Impl::sample(float* z, const float* amax, std::vector<SampleRow>& rows, std::vector<int>& out) {
    const int k = (int)rows.size();
    memcpy(c.smp_h, rows.data(), k * sizeof(SampleRow));
    GL_CK(cudaMemcpyAsync(c.smp, c.smp_h, k * sizeof(SampleRow), cudaMemcpyHostToDevice, c.s));
    note(c.s, "sampler", {{z, (size_t)k * VOCAB * 4, true}});
    k_sample<false><<<k, S_TH, 0, c.s>>>(z, amax, c.smp, reinterpret_cast<const int*>(c.tables), c.masks, c.chosen);   // the tables of a step begin with its token ids
    GL_CK(cudaStreamSynchronize(c.s));
    team.rouse();
    out.assign(c.chosen, c.chosen + k);
    for (int i = 0; i < k; i++) {
        if (out[i] >= VOCAB) out[i] = -1;
        else if (out[i] < 0) {
            GL_CK(cudaMemcpy(logits_h, z + (size_t)i * VOCAB, (size_t)VOCAB * 4, cudaMemcpyDeviceToHost));
            out[i] = rule_on_host(logits_h, rows[i]);
        }
    }
}
std::vector<int> Engine::choose(std::vector<SampleRow> rows) {
    if ((int)rows.size() > p->nwant) throw std::runtime_error("choose: more rows than the last step has");
    std::vector<int> out;
    if (p->ng > 1) for (size_t i = 0; i < rows.size(); i++) {   // rows whose rule needs more than the best tokens of each slice
        const SampleRow& r = rows[i];
        if (r.bias || r.count || r.mask >= 0 || r.bans || (r.it > 0.f && (r.top_k <= 0 || r.top_k > H_TOP))) p->whole_rows((int)i, 1);
    }
    if (!rows.empty()) p->sample(p->c.logits, p->c.zmax, rows, out);
    return out;
}
void Engine::hold(int slot, int i) {
    if (p->ng > 1) p->whole_rows(i, 1);
    p->note(p->c.s, "logits set aside", {{p->c.logits + (size_t)i * VOCAB, (size_t)VOCAB * 4, false}, {p->c.held + (size_t)slot * VOCAB, (size_t)VOCAB * 4, true}});
    GL_CK(cudaMemcpyAsync(p->c.held + (size_t)slot * VOCAB, p->c.logits + (size_t)i * VOCAB, (size_t)VOCAB * 4, cudaMemcpyDeviceToDevice, p->c.s)), GL_CK(cudaMemcpyAsync(p->c.held_max + slot, p->c.zmax + i, 4, cudaMemcpyDeviceToDevice, p->c.s));
}
int Engine::choose_held(int slot, SampleRow row) {
    std::vector<int> out;
    std::vector<SampleRow> r{row};
    r[0].before = 0;
    GL_CK(cudaMemcpyAsync(p->c.one, p->c.held + (size_t)slot * VOCAB, (size_t)VOCAB * 4, cudaMemcpyDeviceToDevice, p->c.s));   // the kernel works in place
    p->sample(p->c.one, p->c.held_max + slot, r, out);
    return out[0];
}
void Engine::held_logits(int slot, float* out) { GL_CK(cudaStreamSynchronize(p->c.s)); GL_CK(cudaMemcpy(out, p->c.held + (size_t)slot * VOCAB, (size_t)VOCAB * 4, cudaMemcpyDeviceToHost)); }
uint32_t* Engine::masks(int slot) { return p->c.masks + (size_t)slot * 8 * (VOCAB / 32); }
float* Engine::bias_table(int slot) {
    Slot& s = p->c.slots.at(slot);
    if (!s.bias) s.bias_h = pin_alloc<float>(VOCAB), s.bias = dev_alloc<float>(VOCAB), memset(s.bias_h, 0, (size_t)VOCAB * 4), GL_CK(cudaMemset(s.bias, 0, (size_t)VOCAB * 4));
    return s.bias;
}
uint16_t* Engine::count_table(int slot) {
    Slot& s = p->c.slots.at(slot);
    if (!s.count) s.count_h = pin_alloc<uint16_t>(VOCAB), s.count = dev_alloc<uint16_t>(VOCAB), memset(s.count_h, 0, (size_t)VOCAB * 2), GL_CK(cudaMemset(s.count, 0, (size_t)VOCAB * 2));
    return s.count;
}
void Engine::set_bias(int slot, const std::vector<std::pair<int, float>>& v) {
    bias_table(slot);
    Slot& s = p->c.slots.at(slot);
    GL_CK(cudaStreamSynchronize(p->c.s));
    memset(s.bias_h, 0, (size_t)VOCAB * 4);
    for (const auto& e : v) s.bias_h[e.first] = e.second <= -100.f ? -1e6f : e.second;   // a ban, but above a mask's
    GL_CK(cudaMemcpy(s.bias, s.bias_h, (size_t)VOCAB * 4, cudaMemcpyHostToDevice));
}
void Engine::add_count(int slot, const int* ids, int n, bool fresh) {
    count_table(slot);
    Slot& s = p->c.slots.at(slot);
    if (fresh) { GL_CK(cudaStreamSynchronize(p->c.s)); memset(s.count_h, 0, (size_t)VOCAB * 2); }
    for (int i = 0; i < n; i++) if (ids[i] >= 0 && ids[i] < VOCAB && s.count_h[ids[i]] < 65535) s.count_h[ids[i]]++;
    if (fresh || n > 32) { GL_CK(cudaStreamSynchronize(p->c.s)); GL_CK(cudaMemcpy(s.count, s.count_h, (size_t)VOCAB * 2, cudaMemcpyHostToDevice)); return; }
    for (int i = 0; i < n; i++) if (ids[i] >= 0 && ids[i] < VOCAB) GL_CK(cudaMemcpyAsync(s.count + ids[i], s.count_h + ids[i], 2, cudaMemcpyHostToDevice, p->c.s));
}
bool Engine::can_draft() const { return p->c.d.on; }
void Engine::context(const std::vector<Block>& b) { std::vector<Block> v = b; for (Block& x : v) x.token = -1; p->draft(v, 0, D_B); }
void Engine::draft(const std::vector<Block>& b) {
    const int n = (int)std::count_if(b.begin(), b.end(), [](const Block& x) { return x.token >= 0; }), B = p->cfg.block ? p->cfg.block : block_rows(n);
    const size_t most = D_ROWS / B;
    for (size_t i = 0; i < b.size(); i += most) p->draft({b.begin() + i, b.begin() + std::min(b.size(), i + most)}, (int)i, B);
}
const Choices* Engine::draft_wait() { sync(); return p->c.d.out; }
void Engine::accept(const std::vector<int>& rows) {
    std::vector<RowPlace> w;
    for (int r : rows) if (p->places.at(r).copy) w.push_back(p->places[r]);   // the first chain lies where it belongs
    if (w.empty()) return;
    if (p->ng > 1) for (const RowPlace& x : w) p->synced[x.slot] = std::min(p->synced[x.slot], x.first);
    p->each([&](Card& k) { p->tails(k, w, true); });
}

}  // namespace gl
