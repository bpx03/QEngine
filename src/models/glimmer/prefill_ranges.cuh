// Prompt chunks on several cards: each card takes ranges of the chunk's tokens through all layers, with its own copy of the weights. Included by engine.cu.
//
//   window layers   a card has the rings of both K/V heads. The k and v rows of a range go to all other cards while its q and gate are computed; before its
//                   attention a card stores those of the ranges before its own, at the chunk's end those behind them
//   global layers   a K/V head lies on one card. The q, gate, k, v rows of that head go there, its attention covers the rows of all cards, and the
//                   gated output rows come back
//                   long histories on three cards: card 1 gets the q rows too and computes the beginning of every row's sums (kv_fronts.cuh); all ranges at once then
//   last layer      k and v only; the few rows with a wanted result go through it as a gathered step (step.cuh)
// Every value is computed as on one card, so the bits are the same for any cut. Every buffer is indexed by the row of the chunk.
//
// Order. One host thread launches everything, layer by layer; a stream waits only for work that is launched already. Copies run on a stream of the sending
// card (`xs`). The rule for a receive buffer: nobody writes a row of it before its reader of the use before is done. Within a chunk this follows from the data
// (a card sends the rows of layer l + 4 behind work that needed the results of layer l); between chunks from `begin`. tests: GLIMMER_STALL.
#pragma once

namespace gl {

constexpr int OUT_H = HEADS / KV_HEADS * HD;                  // output columns of a K/V head

struct Blob {                                                 // tables of a chunk: written to host memory, copied to the card at the same offsets
    char *h, *d;
    size_t room, at = 0;
    template <class T> const T* put(const T* p, size_t n) {
        if (at + n * sizeof(T) + 64 > room) throw std::runtime_error("prompt chunk: tables larger than their buffer");
        memcpy(h + at, p, n * sizeof(T));
        const T* q = reinterpret_cast<const T*>(d + at);
        at = (at + n * sizeof(T) + 63) / 64 * 64;
        return q;
    }
    template <class T> const T* put(const std::vector<T>& v) { return put(v.data(), v.size()); }
};

void Engine::Impl::alloc_ranges(Card& c) {
    const size_t R = c.R;
    GL_CK(cudaStreamCreate(&c.xs));
    for (cudaEvent_t& e : c.marks) GL_CK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
    for (cudaEvent_t& e : c.clock) GL_CK(cudaEventCreate(&e));
    c.hw = dev_alloc<float>((size_t)(GRAPH_ROWS + 1) * HID);
    if (!whole_cards() || !c.rings()) return;
    c.kvw = dev_alloc<bf16>((WINDOW_LAYERS + 1) * R * KV_ROWS);
    if (c.nkv) c.gq = dev_alloc<bf16>(R * RAW_H), c.ga = dev_alloc<bf16>(R * OUT_H);
    for (bf16*& p : c.gr) p = dev_alloc<bf16>(R * OUT_H);
}

// The K/V memory that the rows [from, to) of a chunk write, and with `read` the keys they see. By tile
std::vector<Order::Use> Engine::Impl::kv_uses(const Card& c, int l, const Step& st, int from, int to, bool read) const {
    std::vector<Order::Use> u;
    if (!c.rings()) return u;
    int at = 0;
    for (size_t i = 0; i < st.runs.size(); i++) {
        const Run& r = st.runs[i];
        const bool tree = i < st.trees.size() && !st.trees[i].at.empty();   // several rows at a position: always a whole step
        const int lo = std::max(from, at), hi = std::min(to, at + r.n), a = r.pos + lo - at, b = tree ? *std::max_element(st.trees[i].at.begin(), st.trees[i].at.end()) + 1 : r.pos + hi - at;
        at += r.n;
        if (lo >= hi || a >= b) continue;
        const Slot& s = c.slots[r.slot];
        for (int w = 1; w >= (read ? 0 : 1); w--) {
            const int t0 = (w ? a : is_global(l) ? 0 : std::max(0, a - WINDOW + 1)) / KT, t1 = (b - 1) / KT + 1;
            for (int t = t0; t < t1; t++) {
                if (!is_global(l)) for (int h = 0; h < KV_HEADS; h++) { const KvForm& f = kv_set.win(); const int r = kind_index(l) * KV_HEADS + h; u.push_back({c.att.pool + s.ring[ring_page(f, r, t)] * PAGE_B + ring_byte(f, r, t), (size_t)f.tile_b, w == 1}); }
                else for (int h = c.kv0; h < c.kv0 + c.nkv; h++) u.push_back({c.att.pool + s.pages[h][t / PAGE_TILES] * PAGE_B + ((size_t)kind_index(l) * PAGE_TILES + t % PAGE_TILES) * kv_set.glob().tile_b, (size_t)kv_set.glob().tile_b, w == 1});
            }
        }
    }
    return u;
}

// An event behind everything launched on a stream so far
cudaEvent_t Engine::Impl::mark(Card& c, cudaStream_t s) {
    cudaEvent_t e = c.marks[c.mark_at++ % MARKS];            // used again at once: a wait refers to the record made before it was launched
    GL_CK(cudaEventRecord(e, s));
    if (order) order->record(e, s);
    return e;
}
void Engine::Impl::wait(Card& c, cudaStream_t s, cudaEvent_t e) { on(c); GL_CK(cudaStreamWaitEvent(s, e, 0)); if (order) order->wait(s, e); }
// Rows from card a to card b, behind `ready`; returns the event of their arrival. Without P2P the driver takes them through host memory
cudaEvent_t Engine::Impl::send(Card& a, const void* src, Card& b, void* dst, size_t bytes, cudaEvent_t ready) {
    wait(a, a.xs, ready);
    maybe_late(a, a.xs);
    note(a.xs, "copy to another card", {{src, bytes, false}, {dst, bytes, true}});
    GL_CK(cudaMemcpyPeerAsync(dst, b.dev, src, a.dev, bytes, a.xs));
    return mark(a, a.xs);
}

// ms for n rows through all layers on one card with a short history, measured. chunk: Tune::chunk; its kernel works in tiles of 64 rows, the others in tiles of 64 to 128
inline double rows_ms(int n, bool chunk) {
    if (chunk && chunk_pays(n)) return 6.6 + 15.87 * ((n + 63) / 64);   // within 6 % from 128 to 1,024 rows
    static constexpr struct { int n; double ms; } at[] = {{0, 0}, {64, 24.2}, {80, 30.4}, {96, 35.}, {112, 38.7}, {128, 41.5}, {160, 54.4}, {192, 60.3}, {224, 69.9}, {256, 75.9}, {288, 87.}, {320, 96.9}, {352, 105.3}, {384, 107.1}, {448, 131.2}, {512, 142.7}, {576, 166.}, {640, 176.7}};
    for (const auto& p : at) if (n <= p.n) return p.ms;
    int cost = 1 << 30;                                      // tiles as run_product takes them
    for (int w : {128, 112, 96, 80}) cost = std::min(cost, (n + w - 1) / w * (w + 24));
    return 9.4 + 0.2202 * cost;
}
// Equal cards are not equally fast: under a long load one lowers its clock more than the other (6 to 8 % in the products). The FFN and o of one layer are timed in
// every chunk, `pace` is a card's time over the fastest card's. The bits do not depend on the cut
constexpr int PACE_LAYER = 24, PACE_ROWS = 128;
void Engine::Impl::read_pace() {
    double best = 1e30;
    for (int r = 0; r < ng; r++) {
        Card& c = cards[r];
        float ms = 0.f;
        if (c.clock_rows && cudaEventQuery(c.clock[1]) == cudaSuccess && cudaEventElapsedTime(&ms, c.clock[0], c.clock[1]) == cudaSuccess) {
            const double t = ms / rows_ms(c.clock_rows, now.chunk);
            c.took = c.took > 0. ? 0.7 * c.took + 0.3 * t : t, c.clock_rows = 0;
        }
        if (c.took > 0.) best = std::min(best, c.took);
    }
    for (int r = 0; r < ng; r++) { const double p = cards[r].took > 0. ? std::min(cards[r].took / best, 1.25) : 1.; if (fabs(p - cards[r].pace) > 0.015) cards[r].pace = p; }
}
// The rows of the chunk by card, in the order of their positions: the cut whose slowest card is done first. Ranges begin at multiples of 16 (the
// kernels load sums of 4 rows at once), so only the last one may be uneven. Three cards: the card without global pages has
// the first rows, so they never wait for window rows of the others; it does nothing while the other two attend for them. Four: the two cards without them share those rows
// With fronts card 1 works beside the others and has the last rows, so that nobody waits for it in the window layers. In a global layer all meet once, before the folds
// (the cards count as equal there: `pace` takes in the errors of rows_ms, because their rows differ, and then the shares of the keys swing from chunk to chunk)
std::vector<Range> Engine::Impl::cut_ranges(const Step& st, const std::vector<int>* front, double* ms, bool even) const {
    const int T = st.T;
    double pace[NG_MAX];
    for (int r = 0; r < NG_MAX; r++) pace[r] = even || front ? 1. : cards[r].pace;
    double keys = 0, old = 0, best = 1e30;
    for (size_t i = 0; i < st.runs.size(); i++) { const Run& r = st.runs[i]; keys += (double)r.n * (r.pos + r.n / 2) / T; if (front) old += (double)r.n * (*front)[i] * KT / T; }
    const double per = 0.69e-3 / 1024, att = per * (keys - old);   // ms per row and key for one K/V head in the 13 global layers: 20.3 ms a layer for 2,048 rows at 190K
    const int step = T <= 1024 ? 16 : 64;
    std::vector<double> head(T / step + 2), tail(T / step + 2);   // rows_ms of so many steps, of what they leave
    for (size_t i = 0; i < head.size(); i++) head[i] = rows_ms((int)i * step, now.chunk), tail[i] = rows_ms(std::max(0, T - (int)i * step), now.chunk);
    std::vector<Range> v;
    std::vector<int> help;                                   // the cards without global pages that can take rows
    for (int r = 1; r + 1 < ng; r++) if (cards[r].whole) help.push_back(r);
    auto part = [&](int f, int i) { const int n = (int)help.size(); return i == n ? f : f / step * i / n * step; };   // of the first f rows help[i] has [part(i), part(i + 1))
    auto helpers = [&](int f) { for (int i = 0; i < (int)help.size(); i++) if (part(f, i + 1) > part(f, i)) v.push_back({help[i], part(f, i), part(f, i + 1) - part(f, i)}); };
    auto two = [&](int first, int n, int c0, int c1, double before) {   // n rows behind `first` over the cards c0 and c1
        for (int a = 0; a <= n; a += step) {
            const double m = std::max(before, std::max((T * att + head[a / step]) * pace[c0], (T * att + tail[(first + a) / step]) * pace[c1]) + 1e-3 * abs(n - 2 * a));
            if (m >= best) continue;
            best = m, v.clear();
            helpers(first);
            if (a) v.push_back({c0, first, a});
            if (n - a) v.push_back({c1, first + a, n - a});
        }
    };
    const int a = 0, b = ng - 1;                             // the K/V cards; those between them have no global pages
    const bool wa = cards[a].whole, wb = cards[b].whole, free1 = !help.empty();
    if (front) {
        const int extra = ng == 4;                           // card 2 has rows in front of card 1's
        const double fa = 2 * T * per * old, ka = T * att;   // the fronts; the rest of one head
        for (int s = 0; s <= T; s += step) for (int e = 0; e <= (extra ? s : 0); e += step) for (int n = extra ? (s - e) / step / 2 * step : 0; n <= (extra ? (s - e) / step / 2 * step : s); n += step) {   // rows of the two others together, of the first one; card 1 has the uneven end
            const double p1 = tail[s / step], pa = head[n / step], pb = std::max(head[(s - e - n) / step], head[e / step]), x = (double)s / T;
            // the fronts begin when the others' q rows are there; a key card attends for the rows [0, s), then for card 1's, which are there when its products are done
            const double rest = std::max(std::max(pa, pb) + ka * x, p1) + ka * (1. - x), m = std::max(std::max({p1, pa, pb}) + fa, rest) + 1e-3 * abs(s - e - 2 * n);
            if (m >= best) continue;
            best = m, v.clear();
            if (n) v.push_back({a, 0, n});
            if (s - e - n) v.push_back({b, n, s - e - n});
            if (e) v.push_back({2, s - e, e});
            if (T - s) v.push_back({1, s, T - s});
        }
    } else if (wa && wb && free1) for (int f = 0; f <= T; f += step) {
        double before = 0.;
        for (int i = 0; i < (int)help.size(); i++) before = std::max(before, rows_ms(part(f, i + 1) - part(f, i), now.chunk) * pace[help[i]]);
        two(f, T - f, a, b, before + f * att);
    }
    else if (wa && wb) two(0, T, a, b, 0.);
    else if ((wa || wb) && free1) { const int n = (int)help.size(), f = std::min(T, (int)lrint(T * n / (n + 1.) / step) * step); helpers(f); if (T > f) v.push_back({wa ? a : b, f, T - f}); }
    else v.push_back({wa ? a : wb ? b : help.at(0), 0, T});
    if (ms) *ms = best;
    return v;
}

// The window rows that gathered steps left on one card only, for the 2,047 positions before `pos`: whole tiles, to all cards
void Engine::Impl::sync_window(int slot, int pos, std::vector<cudaEvent_t>& arrived) {
    const int from = std::max(synced[slot], pos - WINDOW + 1);
    if (from >= pos) return;
    const int t0 = from / KT, n = (pos + KT - 1) / KT - t0;
    const KvForm& f = kv_set.win();
    for (int r = 0; r < ng; r++) {
        Card& k = cards[r];
        if (!k.nkv) continue;
        on(k);
        for (int g = 0; g < ng; g++) {
            Card& b = cards[g];
            if (g == r || !b.rings()) continue;
            for (int l = 0; l < WINDOW_LAYERS; l++) {
                const int r = l * KV_HEADS + k.kv0;
                ring_stretches(f, t0, n, [&](int t, int m) {
                    const int i = ring_page(f, r, t);
                    char *const from = k.att.pool + k.slots[slot].ring[i] * PAGE_B + ring_byte(f, r, t), *const to = b.att.pool + b.slots[slot].ring[i] * PAGE_B + ring_byte(f, r, t);
                    if (order) note(k.xs, "window tiles to another card", {{from, (size_t)m * f.tile_b, false}, {to, (size_t)m * f.tile_b, true}});
                    GL_CK(cudaMemcpyPeerAsync(to, b.dev, from, k.dev, (size_t)m * f.tile_b, k.xs));
                });
            }
        }
        arrived.push_back(mark(k, k.xs));
    }
}

void Engine::Impl::forward_ranges(const Step& st) {
    const int T = st.T, nw = (int)st.sel.size(), R = cfg.max_rows, L = LAYERS - 1;
    read_pace();
    auto kv_card = [&](int h) -> Card& { return key_card(h); };

    // ---- begin: what the others read here last time is done, so is what was sent from here
    std::vector<cudaEvent_t> start, sent, windows;
    for (int r = 0; r < ng; r++) { on(cards[r]); start.push_back(mark(cards[r], cards[r].s)), sent.push_back(mark(cards[r], cards[r].xs)); }
    for (int r = 0; r < ng; r++) {
        wait(cards[r], cards[r].s, sent[r]);
        for (int g = 0; g < ng; g++) wait(cards[r], cards[r].xs, start[g]);
    }
    for (const Run& r : st.runs) sync_window(r.slot, r.pos, windows), synced[r.slot] = r.pos + r.n;
    for (int r = 0; r < ng; r++) for (cudaEvent_t e : windows) wait(cards[r], cards[r].s, e);
    std::vector<FrontRun> fr;                                // by run; empty: no fronts
    const std::vector<Range> ranges = choose_fronts(st, fr);
    const bool fronts = !fr.empty(), halves = std::any_of(fr.begin(), fr.end(), [](const FrontRun& f) { return f.halves % 2; });
    int lead = 0;                                            // ranges of cards without global pages, in front
    while (!fronts && lead < (int)ranges.size() && !cards[ranges[lead].card].nkv) lead++;
    const int groups = lead && lead < (int)ranges.size() ? 2 : 1;   // launches of a global layer: those ranges alone (their cards wait for them), then the others
    const int own = fronts && ranges.back().card == 1 && ranges.size() > 1 ? ranges.back().t0 : T;   // with fronts: rows for which the key cards attend first
    auto group_of = [&](int i) { return groups == 2 && i >= lead ? 1 : 0; };
    int gt[3] = {0, T, T};                                   // rows of group i: gt[i] .. gt[i + 1]
    if (groups == 2) gt[1] = ranges[lead].t0;

    // ---- tables
    struct Tables { const int* ids; const AttTok* tok; const SteerRow *steer, *steer_sel; std::vector<PlanAt> window; PlanAt global[2], sel, front, folds; std::map<int, const int*> none; };   // window: by range; none: by row count, rows are only stored
    std::vector<Tables> tb(ng);
    std::vector<int> ids;
    std::vector<SteerRow> steer, steer_sel;
    for (const Run& r : st.runs) { ids.insert(ids.end(), r.ids, r.ids + r.n), steer.insert(steer.end(), r.n, r.steer), steer_sel.insert(steer_sel.end(), r.want, r.steer); }
    for (int r = 0; r < ng; r++) {
        Card& c = cards[r];
        Tables& t = tb[r];
        on(c);
        Blob b{next_tables(c), c.tables, tables(nullptr, R, segs_of(R, most_sms)).bytes};
        if (!c.rings()) {                                    // only the last layer's gathered step
            t.steer_sel = st.steered && nw ? b.put(steer_sel) : nullptr;
            upload(c, b.h, c.tables, b.at);
            continue;
        }
        // the pieces of the runs in rows [a, e), their tokens and plan
        auto piece = [&](int a, int e, std::vector<int>& slot) {
            std::vector<AttRun> v;
            int at = 0;
            for (const Run& u : st.runs) {
                const int lo = std::max(a, at), hi = std::min(e, at + u.n);
                const Slot& s = c.slots[u.slot];
                if (lo < hi) v.push_back({(uint64_t)s.rt, (uint64_t)s.pt, u.pos + lo - at, hi - lo}), slot.push_back(u.slot);
                at += u.n;
            }
            return v;
        };
        auto toks = [&](const std::vector<AttRun>& v, const std::vector<int>& slot, const AttDims& d) {
            return b.put(att_tokens(v, d, [&](int i, int kv, int p) { return kv < c.nkv ? c.slots[slot[i]].pages[c.kv0 + kv][p / PAGE_POS] : 0u; }));
        };
        auto plan = [&](const std::vector<AttRun>& v, const std::vector<int>& slot, const AttDims& d, bool global, bool split = false) {
            const AttPlan p = att_plan(v, d, c.sms, global, split, MAX_PARTS);
            if (p.parts > MAX_PARTS) throw std::runtime_error("attention plan with too many parts");
            return PlanAt{b.put(p.off), b.put(p.seg), b.put(p.split), toks(v, slot, d)};
        };
        t.ids = b.put(ids), t.steer = st.steered ? b.put(steer) : nullptr, t.steer_sel = st.steered && nw ? b.put(steer_sel) : nullptr;
        const AttDims both{HEADS, KV_HEADS, HEADS / KV_HEADS}, one{HEADS / KV_HEADS, 1, HEADS / KV_HEADS};
        std::vector<int> all;
        const auto whole = piece(0, T, all);
        t.tok = toks(whole, all, one);
        auto none = [&](int n) { if (n > 0 && !t.none.count(n)) { std::vector<int> v(c.sms + OFF_X, 0); v[c.sms + 2] = n; t.none[n] = b.put(v); } };
        none(T);
        int done = 0;                                        // rows whose k and v this card has: its own and those stored before them
        for (const Range& g : ranges) {
            std::vector<int> slot;
            t.window.push_back({});
            if (g.card != r) continue;
            const auto v = piece(g.t0, g.t0 + g.n, slot);
            t.window.back() = plan(v, slot, both, false);
            none(g.t0 - done), done = g.t0 + g.n;
        }
        none(T - done);
        if (fronts && r == 1) {                              // card 1: the fronts of all rows
            std::vector<AttRun> v = whole;
            for (size_t i = 0; i < v.size(); i++) v[i].front = fr[i].halves, v[i].front_most = fr[i].most, v[i].pt = fr[i].at.empty() ? 0 : (uint64_t)b.put(fr[i].at);
            const AttPlan p = att_plan(v, both, c.sms, true, false, MAX_PARTS, KEYS_FRONT);
            if (p.parts > MAX_PARTS) throw std::runtime_error("attention plan with too many parts");
            t.front = PlanAt{b.put(p.off), b.put(p.seg), b.put(p.split), t.tok};
        }
        if (fronts && c.nkv) {                               // the others: the tiles behind them, of rows [0, own) and [own, T) in a launch each, then all folds onto the fronts in one
            std::vector<int> folds(c.sms + OFF_X, 0);
            std::vector<AttSplit> all_splits;
            const int launches = own < T ? 2 : 1;
            std::vector<AttRun> of[2];
            std::vector<int> slots[2];
            int parts = 0, later = 0;                         // later: what the second launch may need, whatever the first one could use
            for (int q = 0; q < launches; q++) {
                of[q] = piece(q ? own : 0, q ? T : own, slots[q]);
                for (size_t i = 0, u = 0; i < of[q].size(); i++) {   // the run it is a piece of
                    AttRun& x = of[q][i];
                    while (st.runs[u].slot != slots[q][i] || x.pos < st.runs[u].pos || x.pos >= st.runs[u].pos + st.runs[u].n) u++;
                    x.front = fr[u].halves, x.front_most = fr[u].most, x.front_pos = st.runs[u].pos;
                    if (q) later += parts_behind(x, 1);
                }
            }
            for (int q = 0; q < launches; q++) {
                const int from = q ? own : 0;
                const std::vector<AttRun>& v = of[q];
                AttPlan p = att_plan(v, one, c.sms, true, false, front_parts() - parts - (q ? 0 : later), KEYS_REST);
                for (AttSeg& s : p.seg) if (s.part >= 0) s.part += parts;
                for (AttSplit& s : p.split) s.part += parts, s.part2 += parts, s.tok += from, all_splits.push_back(s);
                parts += p.parts, p.off[c.sms + 1] = 0;
                if (parts > front_parts()) throw std::runtime_error("attention plan with too many parts");
                t.global[q] = PlanAt{b.put(p.off), b.put(p.seg), nullptr, q ? toks(v, slots[q], one) : t.tok};
            }
            folds[c.sms + 1] = (int)all_splits.size();
            t.folds = PlanAt{b.put(folds), t.global[0].seg, b.put(all_splits), t.tok};
        }
        if (c.nkv) {
            for (int i = 0; !fronts && i < groups; i++) { std::vector<int> slot; const auto v = piece(gt[i], gt[i + 1], slot); t.global[i] = plan(v, slot, one, true); }
            if (nw) {
                std::vector<AttRun> as;
                std::vector<int> slot;
                for (const Run& u : st.runs) for (int i = u.n - u.want; i < u.n; i++) { const Slot& s = c.slots[u.slot]; as.push_back({(uint64_t)s.rt, (uint64_t)s.pt, u.pos + i, 1}), slot.push_back(u.slot); }
                t.sel = plan(as, slot, one, true, gated(nw));
            }
        }
        upload(c, b.h, c.tables, b.at);
    }

    // ---- pieces of a layer
    auto x_at = [&](const Card& c, int t) { return Int8Rows{c.x.q + (size_t)t * HID, c.x.xs + t, c.x.amax + t, c.x.lds}; };
    auto grid = [&](const Card& c, int n) { return std::min(n, 2 * c.sms); };
    auto kv_rows = [&](Card& c, int l) { return c.kvw + (size_t)(l == L ? WINDOW_LAYERS : kind_index(l)) * R * KV_ROWS; };
    auto uses = [&](const Card& c, int l, int from, int to, bool read) { return order ? kv_uses(c, l, st, from, to, read) : std::vector<Order::Use>{}; };
    // k and v of rows [from, to), which came from other cards
    auto store = [&](int r, int l, int from, int to) {
        if (from >= to) return;
        Card& c = cards[r];
        const PlanAt p{tb[r].none.at(to - from), nullptr, nullptr, tb[r].tok + from};
        const bool glob = is_global(l);
        attend(c, l, {kv_rows(c, l) + (size_t)from * KV_ROWS, KV_ROWS, RAW_KV[glob ? c.kv0 : 2], {0, glob ? 1 : KV_HEADS, HEADS / KV_HEADS}, glob ? c.kv0 : 0, p.off, p.seg, p.split, p.tok, c.rope + (size_t)from * 32, c.ao, 4096, c.amax_o + from, to - from, uses(c, l, from, to, false)}, false);
    };
    // o's input -> the residual behind the layer. a, b: the output columns of the two K/V heads (rows of the chunk, stride `ld`)
    auto dense = [&](Card& c, int l, const Range& g, const bf16* a, const bf16* b, int ld) {
        const Layer& y = c.layers[l];
        const size_t t = g.t0;
        const int n = g.n;
        const Int8Rows x = x_at(c, g.t0);
        const size_t m = n;
        if (order) note(c.s, "o's input", {rect(a + t * ld, OUT_H * 2, ld * 2, m, false), rect(b + t * ld, OUT_H * 2, ld * 2, m, false), rect(c.ao8 + t * 4096, 4096, 4096, m, true), rect(c.ao_s + t, m * 4, (size_t)R * 4, 16, true), rect(c.amax_o + t, m * 4, 0, 1, true)});
        auto res = [&] { if (order) note(c.s, "residual", {rect(c.y + t * HID, HID * 2, HID * 2, m, false), rect(c.h + t * HID, HID * 4, HID * 4, m, true), rect(x.q, HID, HID, m, true), rect(x.xs, m * 4, (size_t)x.lds * 4, HID / GRP, true), rect(x.amax, m * 4, 0, 1, true)}); };
        k_quant_halves<<<n, 256, 0, c.s>>>(a + t * ld, b + t * ld, ld, c.ao8 + t * 4096, c.ao_s + t, R, c.amax_o + t);
        product(c, y.o, {c.ao8 + t * 4096, c.ao_s + t, R, nullptr, c.amax_o + t, n}, E_BF, c.y + t * HID, HID, nullptr);
        res();
        k_residual<true, false><<<grid(c, n), N_TH, 0, c.s>>>(c.y + t * HID, c.h + t * HID, nullptr, n, y.post_att, y.pre_ffn, x, Steer{}, l, Link{});
        GL_CK(cudaMemsetAsync(c.amax_f + t, 0, n * sizeof(float), c.s));
        product(c, y.glu, act_of(x, n), E_GLU, c.ffn + t * FFN, FFN, c.amax_f + t);
        if (order) note(c.s, "down's input", {rect(c.ffn + t * FFN, FFN * 2, FFN * 2, m, false), rect(c.ffn8 + t * FFN, FFN, FFN, m, true), rect(c.ffn_s + t, m * 4, (size_t)R * 4, FFN / GRP, true), rect(c.amax_f + t, m * 4, 0, 1, true)});
        k_quant<true><<<n, 416, 0, c.s>>>(c.ffn + t * FFN, FFN, c.ffn8 + t * FFN, c.ffn_s + t, R, c.amax_f + t, nullptr);
        product(c, y.down, {c.ffn8 + t * FFN, c.ffn_s + t, R, nullptr, c.amax_f + t, n}, E_BF, c.y + t * HID, HID, nullptr);
        const float* next = c.layers[l + 1].in;
        res();
        if (st.steered) k_residual<true, true><<<grid(c, n), N_TH, 0, c.s>>>(c.y + t * HID, c.h + t * HID, nullptr, n, y.post_ffn, next, x, Steer{tb[c.rank].steer + t, c.vectors, LAYERS}, l, Link{});
        else k_residual<true, false><<<grid(c, n), N_TH, 0, c.s>>>(c.y + t * HID, c.h + t * HID, nullptr, n, y.post_ffn, next, x, Steer{}, l, Link{});
        if (tap_of(l) >= 0 && this->c.d.on) note(c.s, "drafter's input", {rect(c.h + t * HID, m * HID * 4, 0, 1, false), rect(c.tap + (t * TAPS + tap_of(l)) * HID, HID * 2, TAPS * HID * 2, m, true)});
        if (tap_of(l) >= 0 && this->c.d.on) k_tap<<<grid(c, n), N_TH, 0, c.s>>>(c.h + t * HID, n, tap_of(l), c.tap + t * TAPS * HID);
    };

    // ---- the layers
    for (int r = 0; r < ng; r++) if (cards[r].rings()) { on(cards[r]); note(cards[r].s, "rope", {{cards[r].rope, (size_t)T * 32 * 16, true}}); k_rope<<<std::min(T, 8 * cards[r].sms), 32, 0, cards[r].s>>>(tb[r].tok, cards[r].inv, cards[r].rope, T); }
    for (const Range& g : ranges) {
        Card& c = cards[g.card];
        on(c);
        if (order) { const Int8Rows x = x_at(c, g.t0); const size_t m = g.n; note(c.s, "embedding", {rect(c.h + (size_t)g.t0 * HID, m * HID * 4, 0, 1, true), rect(x.q, m * HID, 0, 1, true), rect(x.xs, m * 4, (size_t)x.lds * 4, HID / GRP, true), rect(x.amax, m * 4, 0, 1, true)}); }
        k_embed<<<grid(c, g.n), N_TH, 0, c.s>>>(c.emb, tb[g.card].ids + g.t0, g.n, c.layers[0].in, c.h + (size_t)g.t0 * HID, x_at(c, g.t0));
    }
    const int N = (int)ranges.size();
    std::vector<std::array<cudaEvent_t, NG_MAX>> came(N);    // [range][card]: its rows are there
    std::vector<std::vector<std::pair<int, cudaEvent_t>>> late(ng);   // by card: (first row behind its own, arrival) of k and v rows stored at the end
    auto kv_out = [&](int l, bool kv_cards) {                // k and v of all ranges, to the other cards
        for (int i = 0; i < N; i++) {
            const Range& g = ranges[i];
            Card& c = cards[g.card];
            on(c);
            bf16* p = kv_rows(c, l) + (size_t)g.t0 * KV_ROWS;
            product(c, rows_of(c.layers[l].qkvg, KV_AT, KV_ROWS), act_of(x_at(c, g.t0), g.n), E_BF, p, KV_ROWS, nullptr);
            const cudaEvent_t ready = mark(c, c.s);
            for (int r = 0; r < ng; r++) if (r != g.card && cards[r].rings() && (!kv_cards || cards[r].nkv)) came[i][r] = send(c, p, cards[r], kv_rows(cards[r], l) + (size_t)g.t0 * KV_ROWS, (size_t)g.n * KV_ROWS * 2, ready);
        }
    };
    for (int l = 0; l < L; l++) {
        if (!is_global(l)) {
            kv_out(l, false);
            std::vector<int> done(ng, 0);
            for (int i = 0; i < N; i++) {
                const Range& g = ranges[i];
                Card& c = cards[g.card];
                on(c);
                product(c, c.layers[l].qkvg, act_of(x_at(c, g.t0), g.n), E_BF, c.raw + (size_t)g.t0 * RAW, RAW, nullptr);
                for (int j = 0; j < i; j++) if (ranges[j].card != g.card && ranges[j].t0 >= done[g.card]) wait(c, c.s, came[j][g.card]);
                store(g.card, l, done[g.card], g.t0);
                done[g.card] = g.t0 + g.n;
                const PlanAt& p = tb[g.card].window[i];
                attend(c, l, {c.raw + (size_t)g.t0 * RAW, RAW, RAW_ALL, {HEADS, KV_HEADS, HEADS / KV_HEADS}, 0, p.off, p.seg, p.split, p.tok, c.rope + (size_t)g.t0 * 32, c.ao + (size_t)g.t0 * 4096, 4096, c.amax_o + g.t0, g.n, uses(c, l, g.t0, g.t0 + g.n, true)}, false);
                const bool timed = l == PACE_LAYER && g.n >= PACE_ROWS && !c.clock_rows;
                if (timed) GL_CK(cudaEventRecord(c.clock[0], c.s));
                dense(c, l, g, c.ao, c.ao + OUT_H, 4096);
                if (timed) GL_CK(cudaEventRecord(c.clock[1], c.s)), c.clock_rows = g.n;
            }
            for (int i = 0; i < N; i++) for (int r = 0; r < ng; r++) if (ranges[i].card != r && cards[r].rings() && ranges[i].t0 >= done[r]) late[r].push_back({done[r], came[i][r]});
            continue;
        }
        for (int q = 0; q < groups; q++) {
            std::vector<cudaEvent_t> asked;                   // the q rows of the others on card 1
            for (int i = 0; i < N; i++) {
                if (group_of(i) != q) continue;
                const Range& g = ranges[i];
                Card& c = cards[g.card];
                on(c);
                for (int h = 0; h < KV_HEADS; h++) {
                    Card& k = kv_card(h);
                    bf16* p = &k == &c ? c.gq + (size_t)g.t0 * RAW_H : (fronts && c.rank == 1 ? front.q : c.raw) + (size_t)(h * R + g.t0) * RAW_H;
                    product(c, rows_of(c.layers[l].qkvg, h * RAW_H, RAW_H), act_of(x_at(c, g.t0), g.n), E_BF, p, RAW_H, nullptr);
                    if (&k == &c && !fronts) continue;
                    const cudaEvent_t ready = mark(c, c.s);
                    if (&k != &c) came[i][k.rank] = send(c, p, k, k.gq + (size_t)g.t0 * RAW_H, (size_t)g.n * RAW_H * 2, ready);
                    if (!fronts || c.rank == 1) continue;
                    bf16* const to = front.q + (size_t)(h * R + g.t0) * RAW_H;
                    if (!p2p) { asked.push_back(send(c, p, cards[1], to, (size_t)g.n * RAW_H * 2, ready)); continue; }
                    const size_t at = RAW_HEAD[h].q[0] * HD;  // its GATE_H columns of q
                    wait(c, c.xs, ready), maybe_late(c, c.xs);
                    if (order) note(c.xs, "q rows to card 1", {rect(p + at, GATE_H * 2, RAW_H * 2, g.n, false), rect(to + at, GATE_H * 2, RAW_H * 2, g.n, true)});
                    cudaMemcpy3DPeerParms m = {};
                    m.srcDevice = c.dev, m.dstDevice = cards[1].dev, m.extent = make_cudaExtent(GATE_H * 2, g.n, 1);
                    m.srcPtr = make_cudaPitchedPtr(p + at, RAW_H * 2, RAW_H * 2, g.n), m.dstPtr = make_cudaPitchedPtr(to + at, RAW_H * 2, RAW_H * 2, g.n);
                    GL_CK(cudaMemcpy3DPeerAsync(&m, c.xs));
                    asked.push_back(mark(c, c.xs));
                }
            }
            cudaEvent_t begun[KV_HEADS] = {};                 // the fronts are there, on the card of the head: in its `y`, which is free between two layers
            const size_t slot_b = (size_t)R * FRONT_B;
            if (fronts) {
                Card& f = cards[1];
                for (cudaEvent_t e : asked) wait(f, f.s, e);
                on(f);
                char* const out[KV_HEADS] = {front.out, front.out + 2 * slot_b};
                front_launch(f, l, tb[1].front, front.q, nullptr, out, slot_b, T, fr);
                const cudaEvent_t ready = mark(f, f.s);
                for (int h = 0; h < KV_HEADS; h++) for (int s = 0; s < 1 + halves; s++) begun[h] = send(f, out[h] + s * slot_b, kv_card(h), reinterpret_cast<char*>(kv_card(h).y) + s * slot_b, (size_t)T * FRONT_B, ready);
            }
            std::vector<std::array<cudaEvent_t, KV_HEADS>> back(N);
            for (int h = 0; h < KV_HEADS; h++) {
                Card& k = kv_card(h);
                if (fronts) {
                    for (int e = 0; e < (own < T ? 2 : 1); e++) {
                        const int from = e ? own : 0, to = e ? T : own;
                        for (int i = 0; i < N; i++) if (ranges[i].t0 >= from && ranges[i].t0 < to && ranges[i].card != k.rank) wait(k, k.s, came[i][k.rank]);
                        on(k);
                        const PlanAt& p = tb[k.rank].global[e];
                        attend(k, l, {k.gq + (size_t)from * RAW_H, RAW_H, RAW_HEAD[h], {HEADS / KV_HEADS, 1, HEADS / KV_HEADS}, h, p.off, p.seg, p.split, p.tok, k.rope + (size_t)from * 32, k.ga + (size_t)from * OUT_H, OUT_H, k.amax_o + from, to - from, uses(k, l, from, to, true)}, false);
                    }
                    wait(k, k.s, begun[h]);
                    on(k);
                    const PlanAt& p = tb[k.rank].folds;
                    AttRows rows{k.gq, RAW_H, RAW_HEAD[h], {HEADS / KV_HEADS, 1, HEADS / KV_HEADS}, h, p.off, p.seg, p.split, p.tok, k.rope, k.ga, OUT_H, k.amax_o, T};
                    rows.keys = KEYS_REST, rows.front_in = reinterpret_cast<char*>(k.y), rows.front_half = slot_b;
                    attend(k, l, rows, false);
                } else {
                for (int i = 0; i < N; i++) if (group_of(i) == q && ranges[i].card != k.rank) wait(k, k.s, came[i][k.rank]);
                on(k);
                const PlanAt& p = tb[k.rank].global[q];
                attend(k, l, {k.gq + (size_t)gt[q] * RAW_H, RAW_H, RAW_HEAD[h], {HEADS / KV_HEADS, 1, HEADS / KV_HEADS}, h, p.off, p.seg, p.split, p.tok, k.rope + (size_t)gt[q] * 32, k.ga + (size_t)gt[q] * OUT_H, OUT_H, k.amax_o + gt[q], gt[q + 1] - gt[q], uses(k, l, gt[q], gt[q + 1], true)}, false);
                }
                const cudaEvent_t ready = mark(k, k.s);
                for (int i = 0; i < N; i++) {
                    const Range& g = ranges[i];
                    if (group_of(i) == q && g.card != k.rank) back[i][h] = send(k, k.ga + (size_t)g.t0 * OUT_H, cards[g.card], cards[g.card].gr[h] + (size_t)g.t0 * OUT_H, (size_t)g.n * OUT_H * 2, ready);
                }
            }
            for (int i = 0; i < N; i++) {
                if (group_of(i) != q) continue;
                const Range& g = ranges[i];
                Card& c = cards[g.card];
                const bf16* half[KV_HEADS];
                for (int h = 0; h < KV_HEADS; h++) {
                    if (&kv_card(h) == &c) { half[h] = c.ga; continue; }
                    half[h] = c.gr[h];
                    wait(c, c.s, back[i][h]);
                }
                on(c);
                dense(c, l, g, half[0], half[1], OUT_H);
            }
        }
    }
    // ---- the last layer: k and v of all rows, the rest for the wanted ones
    kv_out(L, true);
    for (int r = 0; r < ng; r++) {
        if (!cards[r].nkv) continue;
        for (int i = 0; i < N; i++) if (ranges[i].card != r) wait(cards[r], cards[r].s, came[i][r]);
        on(cards[r]);
        store(r, L, 0, T);
    }
    if (nw) {
        std::vector<cudaEvent_t> rows;
        for (int i = 0; i < nw;) {                           // rows next to each other on one card together
            int g = 0, n = 1;
            while (st.sel[i] >= ranges[g].t0 + ranges[g].n) g++;
            while (i + n < nw && st.sel[i + n] == st.sel[i] + n && st.sel[i + n] < ranges[g].t0 + ranges[g].n) n++;
            Card& c = cards[ranges[g].card];
            on(c);
            const float* p = c.h + (size_t)st.sel[i] * HID;
            const size_t bytes = (size_t)n * HID * 4;
            note(c.s, "wanted rows", {{p, bytes, false}, {c.hw + (size_t)i * HID, bytes, true}});
            GL_CK(cudaMemcpyAsync(c.hw + (size_t)i * HID, p, bytes, cudaMemcpyDeviceToDevice, c.s));
            const cudaEvent_t ready = mark(c, c.s);
            for (int r = 0; r < ng; r++) if (r != c.rank) rows.push_back(send(c, p, cards[r], cards[r].hw + (size_t)i * HID, bytes, ready));
            i += n;
        }
        for (int r = 0; r < ng; r++) for (cudaEvent_t e : rows) wait(cards[r], cards[r].s, e);
        if (!p2p) {                                          // the layer's exchange takes its turn out of order: its words are cleared for it first
            std::vector<cudaEvent_t> clear;
            for (int r = 0; r < ng; r++) { Card& c = cards[r]; on(c); k_clear<<<16, 256, 0, c.s>>>(own_words(c, -1), 0, nullptr, nw); clear.push_back(mark(c, c.s)); c.rows_before = std::max(c.rows_before, nw); }
            for (int r = 0; r < ng; r++) for (cudaEvent_t e : clear) wait(cards[r], cards[r].s, e);
        }
        on(c);
        each([&](Card& k) {
            if (order) { const size_t m = nw; note(k.s, "wanted rows' input", {{k.hw, m * HID * 4, false}, {k.x.q, m * HID, true}, rect(k.x.xs, m * 4, (size_t)k.R * 4, HID / GRP, true), {k.x.amax, m * 4, true}}); }
            k_residual<false, false><<<grid(k, nw), N_TH, 0, k.s>>>(nullptr, k.hw, nullptr, nw, nullptr, k.layers[L].in, k.x, Steer{}, L, Link{});
            const PlanAt& p = tb[k.rank].sel;
            const RawForm raw = raw_form(k, gated(nw));
            const AttRows a{k.raw, raw.n, raw.at, {HEADS / KV_HEADS, 1, HEADS / KV_HEADS}, k.kv0, p.off, p.seg, p.split, p.tok, k.rope, k.ao + k.kv0 * OUT_H, 4096, k.amax_o, nw, uses(k, L, 0, T, true)};
            block(k, L, Rows{nw, k.hw, nullptr, a, false, tb[k.rank].steer_sel, gated(nw)}, k.final_norm);
            head_of(k, nw, st.want0);
        });
    }
    // ---- end: the window rows behind a card's own, for the next chunk and for replies
    for (int r = 0; r < ng; r++) {
        Card& c = cards[r];
        for (const auto& e : late[r]) wait(c, c.s, e.second);
        on(c);
        if (!late[r].empty()) for (int l = 0; l < L; l++) if (!is_global(l)) store(r, l, late[r][0].first, T);
    }
    last_ranges = ranges;
    on(c), submit_all();
    GL_CK(cudaGetLastError());
}

}  // namespace gl
