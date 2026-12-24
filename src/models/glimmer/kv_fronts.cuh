// Three cards: card 1 has no K/V of the global layers. It keeps copies of the oldest pages of long conversations (kv_copies.h) and computes the beginning of
// every row's sums from them, its front (attention_plan.h), while the cards with the conversations compute the rest. Same bits. Included by engine.cu.
//
//   chunks   by token ranges (prefill_ranges.cuh): the q rows of all ranges go to card 1, its fronts to the cards of the K/V heads, as copies behind events
//   steps    of 17 to 64 rows, with P2P: the same as words inside the kernels (exchange_link.cuh). Fewer rows gain nothing: a key card then has one half of a
//            segment for every SM, and there is no smaller piece with the same bits
// The conversations never depend on the copies: a copy that is missing or outdated is sent again or done without, and all of them can go at any time.
#pragma once

namespace gl {

constexpr double FRONT_MARGIN = 600e6;                        // free bytes of card 1 that the copies leave to other programs
constexpr size_t COPY_B = (size_t)GLOBAL_LAYERS * PAGE_TILES * T4_B;   // what a global page holds

// GLIMMER_FRONT: not set: prompt chunks; 0: off; 1: steps of 17 to 64 rows too, which costs every step of so many rows another form of its launches and pays only for many long conversations at once;
// or name=number,.. in place of the usual values of 1
static FrontSet front_switch() {
    FrontSet s;
    const char* e = getenv("GLIMMER_FRONT");
    s.chunks = !e || !*e;
    if (s.chunks || !strcmp(e, "0")) return s;
    s.chunks = s.steps = true;
    const std::pair<const char*, int*> names[] = {{"chunks", &s.chunks}, {"steps", &s.steps}, {"least", &s.least}, {"least_step", &s.least_step}, {"step_work", &s.step_work}, {"halves", &s.halves}, {"idle", &s.idle}, {"shake", &s.shake}};
    for (const char* p = e; p && *p; p = strchr(p, ','), p = p ? p + 1 : nullptr)
        for (const auto& [n, v] : names) if (const size_t k = strlen(n); !strncmp(p, n, k) && p[k] == '=') *v = atoi(p + k + 1);
    return s;
}

void Engine::Impl::open_fronts() {
    front.set = front_switch();
    if (!(front.set.chunks || front.set.steps) || ng != 3 || whole_cards() != 3) return;
    Card& k = cards[1];
    on(k);
    size_t fr = 0, tot = 0;
    GL_CK(cudaMemGetInfo(&fr, &tot));
    const size_t R = cfg.max_rows, rows = KV_HEADS * R * RAW_H, out = KV_HEADS * 2 * R * FRONT_B;
    if ((double)fr < rows * sizeof(bf16) + out + FRONT_MARGIN + POOL_CHUNK || !qe_vmm::supported(k.dev) || !front.vm.reserve(k.dev, fr, POOL_CHUNK, "copies of old pages")) {
        fprintf(stderr, "[glimmer] card %d: %.2f GB free, no copies of old keys there\n", k.dev, fr / 1e9);
        on(c);
        return;
    }
    front.q = dev_alloc<bf16>(rows), front.out = dev_alloc<char>(out);
    if (p2p) {
        const size_t q = (size_t)GRAPH_ROWS * HEADS * 256, f = (size_t)GRAPH_ROWS * 2 * FRONT_B;
        front.words = dev_alloc<char>(q);
        GL_CK(cudaMemset(front.words, 0xff, q));
        for (int h = 0; h < KV_HEADS; h++) { on(key_card(h)), front.in[h] = dev_alloc<char>(f); GL_CK(cudaMemset(front.in[h], 0xff, f)); }
    }
    for (int h = 0; h < KV_HEADS; h++) { on(key_card(h)); GL_CK(cudaEventCreateWithFlags(&front.sent[h], cudaEventDisableTiming)); }
    front.can = true;
    on(c);
    fprintf(stderr, "[glimmer] card %d: copies of the oldest keys of long conversations, up to %.2f GB of what is free\n", k.dev, std::max(0., fr - rows * sizeof(bf16) - out - FRONT_MARGIN) / 1e9);
}

// ---- memory of the copies: grows by chunks when copies need places, as long as card 1 has free memory
bool Engine::Impl::more_copies() {
    Card& k = cards[1];
    const size_t had = front.vm.mapped_bytes();
    if (front.pause || tower.copies_bytes || had >= front.vm.total) return false;   // (the image tower has the end of it: vision_work.cuh)
    on(k);
    size_t f = 0, t = 0, added = 0;
    if (cudaMemGetInfo(&f, &t) != cudaSuccess || (double)f < FRONT_MARGIN + front.vm.chunk) return false;
    front.vm.map_upto(had + front.vm.chunk, k.copies, &added, p2p);
    if (!added) return false;
    front.copies.resize((uint32_t)(front.vm.mapped_bytes() / PAGE_B));
    return true;
}
void Engine::Impl::sync_copies() { for (cudaStream_t s : {cards[0].xs, cards[2].xs, cards[1].s}) { GL_CK(cudaStreamSynchronize(s)); joined(s); } }   // who writes them, who reads them
// Asked about once a second: another program wants memory of card 1, or nobody has used the copies for a while (a program that asks for much in one piece is refused and
// never shows here). The copies go, nothing else changes
void Engine::Impl::give_copies() {
    if (!front.can) return;
    Card& k = cards[1];
    on(k);
    size_t f = 0, t = 0;
    if (cudaMemGetInfo(&f, &t) != cudaSuccess) return;
    if (tower.copies_bytes) {                                // the image tower works there and gives its part back by itself: soon, if the memory is wanted
        if (f >= VRAM_LOW) return;
        for (int i = 0; i < tower.n; i++) if (tower.rank[i] == 1) tower_back(i);
        if (tower.copies_bytes) { tower.rest(); return; }    // (no start ends that rest)
        on(k);
        if (cudaMemGetInfo(&f, &t) != cudaSuccess) return;
    }
    const double had = (double)front.vm.mapped_bytes();
    const long uses = front.chunks + front.steps;
    front.idle = uses == front.seen && had > 0. ? front.idle + 1 : 0, front.seen = uses;
    if (front.idle >= front.set.idle) {
        sync_copies(), front.copies.resize(0), front.vm.release_above(0), front.idle = 0;
        return;
    }
    if (f >= VRAM_LOW || had <= 0.) { if (front.pause) front.pause--; return; }
    sync_copies();
    const size_t keep = pool_stays(0., had, FRONT_MARGIN - f, front.vm.chunk);
    front.copies.resize((uint32_t)(keep / PAGE_B));
    front.vm.release_above(keep);
    front.pause = VRAM_CALM;
    fprintf(stderr, "[glimmer] card %d: another program took memory (%.2f GB free): copies of old keys give %.2f GB back, %.2f GB stay\n", k.dev, f / 1e9, (had - keep) / 1e9, keep / 1e9);
}

// ---- copies of a run's pages [0, n), both K/V heads: places at [page * 2 + head]. Returns how many pages from the first on are there
int Engine::Impl::copies_of(const Run& r, int n, std::vector<uint32_t>& at, bool use) {
    at.assign((size_t)n * KV_HEADS, KvCopies::NONE);
    int there = n;
    for (int h = 0; h < KV_HEADS; h++) {
        const Card& k = key_card(h);
        const std::vector<uint32_t>& pages = k.slots.at(r.slot).pages[h];
        for (int i = 0; i < n; i++) if ((at[(size_t)i * KV_HEADS + h] = front.copies.find(h, pages[i], k.pool.version(pages[i]), use)) == KvCopies::NONE) there = std::min(there, i);
    }
    return there;
}
// Sends what is missing of them, on the streams of the cards that have the pages: full ones that no work launched so far writes. How many are there or on their way.
// evict: other copies may go for them
int Engine::Impl::send_copies(const Run& r, int n, std::vector<uint32_t>& at, bool evict) {
    Card& b = cards[1];
    bool any[KV_HEADS] = {}, full = false;                    // full: neither a sweep nor card 1 has a place. Asked once a call: 260 pages asked 260 times
    int there = n;
    for (int i = 0; i < n && there == n; i++) for (int h = 0; h < KV_HEADS; h++) {
        uint32_t& to = at[(size_t)i * KV_HEADS + h];
        if (to != KvCopies::NONE) continue;
        Card& k = key_card(h);
        if (!front.copies.unused() && !full) front.copies.sweep(key_card(0).pool, key_card(1).pool), full = !front.copies.unused() && !more_copies();
        if (!front.copies.unused() && !evict) { there = i; break; }   // no more memory: the one that was not used for the longest time goes
        const uint32_t page = k.slots[r.slot].pages[h][i];
        if ((to = front.copies.place(h, page, k.pool.version(page))) == KvCopies::NONE) { there = i; break; }
        char *const src = k.att.pool + page * PAGE_B, *const dst = front.vm.base + to * PAGE_B;
        on(k), note(k.xs, "copy of an old page", {{src, COPY_B, false}, {dst, COPY_B, true}});
        if (const cudaError_t e = cudaMemcpyPeerAsync(dst, b.dev, src, k.dev, COPY_B, k.xs); e != cudaSuccess) {   // place() counts it as made: nobody may find it
            const uint32_t m = front.copies.size();
            front.copies.resize(0), front.copies.resize(m);
            GL_CK(e);
        }
        any[h] = true, front.bytes += COPY_B, front.shifts++;
    }
    for (int h = 0; h < KV_HEADS; h++) if (any[h]) {
        on(key_card(h));
        GL_CK(cudaEventRecord(front.sent[h], key_card(h).xs));
        if (order) order->record(front.sent[h], key_card(h).xs);
        front.any[h] = true;
    }
    return there;
}
void Engine::Impl::after_copies(Card& c, cudaStream_t s) { for (int h = 0; h < KV_HEADS; h++) if (front.any[h]) wait(c, s, front.sent[h]); }

// Tests: nothing that this changes may change a bit
void Engine::Impl::shake_fronts() {
    FrontSet& s = front.set;
    if (!s.shake || !front.can || tower.copies_bytes) return;
    unsigned& d = front.dice;
    if (!d) d = (unsigned)s.shake * 2654435761u | 1u;
    auto R = [&](unsigned n) { d ^= d << 13, d ^= d >> 17, d ^= d << 5; return d / 7 % n; };
    s.halves = R(5) ? 2 + (int)R(19) : 0;
    if (R(6)) return;
    sync_copies();
    const uint32_t n = (uint32_t)(front.vm.mapped_bytes() / PAGE_B);
    front.copies.resize(R(2) ? 0 : R(n + 1));                 // all are lost, or an area too small for some conversations
    if (R(3)) front.copies.resize(n);
}

static AttRun run_of(const Run& r, int halves, int most = 1 << 30) { AttRun a{0, 0, r.pos, r.n}; a.front = halves, a.front_most = most; return a; }
static int pages_of(int tiles) { return (tiles + PAGE_TILES - 1) / PAGE_TILES; }

// What the steps behind this chunk will need beyond the copies of now goes beside it. Pages that are full already
void Engine::Impl::keep_copies(const Step& st) {
    for (const Run& r : st.runs) if (front.set.steps && p2p && r.pos + r.n >= front.set.least_step) {
        Run q = r;
        q.pos += r.n;
        const int want = std::min(pages_of(front_tiles(run_of(q, step_halves()))), r.pos / PAGE_POS);
        std::vector<uint32_t> a;
        if (copies_of(q, want, a, true) < want) send_copies(q, want, a);
    }
}

// A chunk: how much of the keys card 1 takes and how the rows are cut, by the cut model of prefill_ranges.cuh. Sends the copies that are missing. fr: by run; empty: no fronts
std::vector<Range> Engine::Impl::choose_fronts(const Step& st, std::vector<FrontRun>& fr) {
    const FrontSet& set = front.set;
    double now = 0;
    const std::vector<Range> today = cut_ranges(st);
    fr.clear(), front.bytes = 0, front.halves = 0;
    const size_t n = st.runs.size();
    if (!front.can || !(set.chunks || set.steps)) return today;
    shake_fronts();
    front.copies.next_step();
    for (int h = 0; h < KV_HEADS; h++) after_copies(key_card(h), key_card(h).xs);   // a place may change from a page of one head to one of the other
    if (!set.chunks || std::none_of(st.runs.begin(), st.runs.end(), [&](const Run& r) { return r.pos >= set.least; })) { keep_copies(st); return today; }
    // copies that are there, by run
    const int most = std::max(2, set.halves ? set.halves : att_set.segs);   // halves: up to half of the keys
    std::vector<std::vector<uint32_t>> at(n);
    for (size_t i = 0; i < n; i++) if (st.runs[i].pos >= set.least) copies_of(st.runs[i], pages_of(front_tiles(run_of(st.runs[i], most))), at[i], false);
    auto tiles_of = [&](int halves) { std::vector<int> t; for (const Run& r : st.runs) t.push_back(r.pos >= set.least ? front_tiles(run_of(r, halves)) : 0); return t; };
    auto rest_fits = [&](int halves) {                       // the parts behind the fronts, as short as the copies make them (fr)
        std::vector<AttRun> v;
        for (size_t i = 0; i < n; i++) v.push_back(run_of(st.runs[i], st.runs[i].pos >= set.least ? halves : 0, fr.empty() ? 1 << 30 : fr[i].most));
        return fronts_fit(v, front_parts());
    };
    int best = 0;
    (void)cut_ranges(st, nullptr, &now, true);
    double ms = set.halves ? 1e30 : 0.97 * now;              // (asked for: whatever the model says)
    std::vector<Range> cut;
    for (int k = set.halves ? set.halves : 2; k <= most; k += 2) {   // whole segments: a half costs a chunk more than its finer share brings (measured)
        const std::vector<int> t = tiles_of(k);
        if (std::none_of(t.begin(), t.end(), [](int x) { return x > 0; }) || !rest_fits(k)) continue;
        double m = 0, miss = 0;
        for (size_t i = 0; i < n; i++) for (int p = 0; p < pages_of(t[i]) * KV_HEADS; p++) miss += at[i][p] == KvCopies::NONE;
        std::vector<Range> v = cut_ranges(st, &t, &m);
        m += miss * COPY_B / (p2p ? 48e6 : 24e6);   // over card 1's link, in part beside the first layers; without P2P two trips
        if (m < ms) ms = m, best = k, cut = std::move(v);
    }
    if (!best) { keep_copies(st); return today; }
    std::vector<int> t = tiles_of(best);
    bool less = false;
    fr.resize(n);
    for (size_t i = 0; i < n; i++) if (t[i]) {
        const Run& r = st.runs[i];
        const int want = pages_of(t[i]);
        int there = copies_of(r, want, fr[i].at, true);
        if (there < want) there = send_copies(r, want, fr[i].at);   // the chunk waits for them: sent beside it for the next one they cost it as much and bring nothing yet (measured)
        fr[i].halves = best;
        if (there < want) fr[i].most = there * PAGE_TILES, fr[i].at.resize((size_t)there * KV_HEADS), t[i] = front_tiles(run_of(r, best, fr[i].most)), less = true;
    }
    after_copies(cards[1], cards[1].s);
    keep_copies(st);
    if (std::none_of(t.begin(), t.end(), [](int x) { return x > 0; }) || (less && !rest_fits(best))) { fr.clear(); return today; }
    front.halves = best, front.chunks++;
    if (less) cut = cut_ranges(st, &t);
    return cut;
}

// A step: fronts only from copies that are there; what is missing goes beside it, for the steps behind. All steps of so many rows have the form with fronts, also
// if none has one: a second graph for each number of rows would take card memory from the conversations (with 48 more the pool gave 0.27 GB back). false: the form without
bool Engine::Impl::step_fronts(const Step& st, std::vector<FrontRun>& fr) {
    fr.clear();
    if (!front.can || !front.set.steps || !p2p || st.T <= 16 || st.T > GRAPH_ROWS) return false;
    auto none = [&] { fr.assign(st.runs.size(), {}); return true; };
    shake_fronts(), on(c);
    double all = 0, with = 0;                                // rows x positions
    for (const Run& r : st.runs) all += (double)r.n * r.pos, with += r.pos >= front.set.least_step ? (double)r.n * r.pos : 0.;
    if (with < 0.7 * all || !with || with < 1e3 * front.set.step_work) return none();   // what the other rows need sets the time, or it is too little work
    front.copies.next_step();
    const int halves = step_halves();
    bool ready = true;
    for (int h = 0; h < KV_HEADS; h++) if (front.any[h] && cudaEventQuery(front.sent[h]) == cudaErrorNotReady) ready = false;
    fr.resize(st.runs.size());
    size_t places = 0;
    bool any = false;
    for (size_t i = 0; i < fr.size(); i++) {
        const Run& r = st.runs[i];
        if (r.pos < front.set.least_step) continue;
        const int want = pages_of(front_tiles(run_of(r, halves)));
        if (!want || places + want * KV_HEADS > COPY_PLACES) return none();
        if (copies_of(r, want, fr[i].at, true) < want) {
            if (ready) {                                      // behind the steps that wrote the pages and those that read what was in the places
                const cudaEvent_t read = mark(cards[1], cards[1].s);
                for (int h = 0; h < KV_HEADS; h++) { Card& k = key_card(h); const cudaEvent_t written = mark(k, k.s); wait(k, k.xs, written), wait(k, k.xs, read), after_copies(k, k.xs); }
                send_copies(r, want, fr[i].at, false);
            }
            ready = false;
        }
        fr[i].halves = halves, places += fr[i].at.size(), any = true;
    }
    if (any && ready) after_copies(cards[1], cards[1].s);
    on(c);                                                    // this thread computes card 0's part
    if (!any || !ready) return none();
    front.steps++;
    return true;
}

// Card 1's launch of a global layer. q: rows [K/V head][card's R][RAW_H], or words; out: where the cards of the heads, or their copies, read
void Engine::Impl::front_launch(Card& k, int l, const PlanAt& p, const bf16* q, char* words, char* const out[KV_HEADS], size_t half, int T, const std::vector<FrontRun>& fr) {
    AttP a = k.att;
    a.x = nullptr, a.ldx = RAW_H, a.at = {{RAW_HEAD[0].q[0], RAW_HEAD[1].q[0]}, {}, {}, {}}, a.d = {HEADS, KV_HEADS, HEADS / KV_HEADS}, a.kv0 = 0, a.gate = false;
    a.off = p.off, a.seg = p.seg, a.split = p.split, a.tok = p.tok, a.rope = nullptr, a.y = nullptr, a.amax = nullptr, a.twice = nullptr, a.layer = kind_index(l), a.pool = front.vm.base;
    for (int h = 0; h < KV_HEADS; h++) a.front_q[h] = q ? q + (size_t)h * cfg.max_rows * RAW_H : nullptr, a.front_out[h] = out[h];
    a.front_in = a.front_send = nullptr, a.front_words = words, a.front_half = half;
    maybe_late(k);
    if (order) {
        std::vector<Order::Use> u;
        if (q) for (int h = 0; h < KV_HEADS; h++) u.push_back(rect(a.front_q[h] + a.at.q[h] * HD, GATE_H * 2, RAW_H * 2, T, false)), u.push_back({out[h], (size_t)T * FRONT_B, true}), u.push_back({out[h] + half, (size_t)T * FRONT_B, true});
        for (const FrontRun& r : fr) for (uint32_t i : r.at) u.push_back({a.pool + i * PAGE_B + (size_t)a.layer * PAGE_TILES * T4_B, PAGE_TILES * T4_B, false});
        order->launch(k.s, "fronts", u);
    }
    attention_launch(k, true, false, a, KEYS_FRONT);
}

// ---- for measurements and tests
void Engine::set_front(const FrontSet& s) { sync(), p->front.set = s; }
FrontSet Engine::front_set() const { return p->front.set; }
bool Engine::can_front() const { return p->front.can; }
void Engine::forget_copies() { sync(); const uint32_t n = p->front.copies.size(); p->front.copies.resize(0), p->front.copies.resize(n); }
std::string Engine::front_text() const {                     // of the last chunk
    char s[160];
    int n = snprintf(s, sizeof s, "rows");
    for (int r = 0; r < p->ng; r++) { int k = 0; for (const Range& g : p->last_ranges) if (g.card == r) k += g.n; n += snprintf(s + n, sizeof s - n, "%s%d", r ? "/" : " ", k); }
    snprintf(s + n, sizeof s - n, ", %.1f of %d segments, %.1f MB sent", p->front.halves / 2., att_set.segs, p->front.bytes / 1e6);
    return s;
}
double Engine::copies_bytes() const { return (double)p->front.vm.mapped_bytes(); }

}  // namespace gl
