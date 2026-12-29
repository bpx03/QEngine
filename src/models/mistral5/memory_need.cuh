// What a start needs of a card, for the first guess of the context and the plans of the start (capi.cpp), before anything is on a card. Piece of engine.cu.
// Three parts, none typed in from a measurement:
// - the tensors, counted as load_card allocates them (step_vram.cuh);
// - the buffers of the steps, of the drafter and of a prompt chunk: the very functions that allocate them later run on a card on paper (Card::dry), so a buffer that is new or larger is in the sum;
// - the pool's pages, as pool_init lays them out.
// What cannot be computed is card_own(): the driver's own memory. The estimate is an upper bound: buffers for P2P (their receive buffers lie on the cards), the prompt's buffers without the owner's whole matrices
// (own_plan takes those from what is left), windows of the longest context.
// GiB of a card that no tensor and no buffer explains: CUDA's context (a page table for the memory of all cards), the rounding of its allocations. They depend on the driver and the card, so they are measured, not
// counted. Several cards: three RTX 3090 with P2P held 18.73 GiB in front of the pool (fast mode, 32 rows) and 19.20 (original); that is 0.16 and 0.12 more than the sum here, which counts every receive buffer
// whether the start uses it or not. Rounded up. One card has no such buffers: memory_one.h
constexpr double CARD_OWN = 0.20;
constexpr double card_own(int cards) { return shape_of(cards).places ? ONE_OWN : CARD_OWN; }

struct CardNeed { double tensors = 0, steps = 0, later = 0, own = 0; double all() const { return tensors + steps + later + own; } };   // GiB: tensors with every routed expert; what is allocated in front of them; what comes behind them
static CardNeed card_need(const Config& x, int r, int ctx) {   // x.cards set
    Config q = x;
    q.ctx = std::max(ctx, 4096), q.rows = rows_alloc(x);
    const std::unique_ptr<Engine::Impl> e = cards_new(q);
    e->dead = true;                                        // (nothing of it is on a card: its end frees nothing)
    e->link = {true, false, true};
    Card& k = e->c[r];
    k.dry = true;
    e->card_set(r);
    e->step_buffers(k);
    if (q.mtp) e->mtp_buffers(r);
    CardNeed n;
    n.own = card_own(x.cards);
    n.steps = k.used / GIB + (q.rows > 1 ? (double)GDP_LAYERS * q.rows * (e->sh.YS + DBS) * 4 / GIB : 0.) + q.steer.size() * 4 / GIB;   // (Layer::y, ydb: load_card allocates them)
    n.tensors = tensor_bytes(e->sh, r, q.gdp8, q.mtp) / GIB;
    k.used = 0;
    if (q.mtp) e->batch_buffers(r);
    if (q.chunk) {
        e->own = e->own_can() ? std::max(own_set(), 0) : 0;   // the owner's whole matrices count only if they are set (M5_OWN_FFN): by themselves they take what the pool can spare (own_plan)
        Engine::Impl::Prefill p(*e, q.chunk, nullptr);
        p.sizes(), p.buffers(k, p.c[r]), p.own_buffers(k, p.c[r]);
        k.used += p.asz + (e->own ? e->own_bytes(r, e->own) : 0);
        if (e->sh.places) k.used += (u64)q.chunk * LAT + (u64)std::min(q.chunk * TOPK, NEXP * LANE_ROWS) * e->sh.EXH * 2 * LAT;   // the processor lane's: Prefill::lane_rows() asks for it once the homes are there
    }
    n.later = k.used / GIB;
    return n;
}
static double later_need(const Config& c, int r) { return card_need(c, r, c.ctx).later; }   // GiB of the buffers that come behind the experts
constexpr int LONGEST = SEL_NB * 4096;                     // positions of the longest context
// The same without what grows with the context (grows_bytes), with the windows of the longest one: an upper bound for all
static CardNeed fixed_need(const Config& c, int r) {
    CardNeed n = card_need(c, r, LONGEST);
    n.steps -= (grows_bytes(c.cards, rows_alloc(c)) - grows_bytes(c.cards, 0)) * LONGEST / GIB;   // (the scores)
    n.later -= grows_bytes(c.cards, 0) * LONGEST / GIB;
    return n;
}
// GiB of the pool that holds one conversation of ctx tokens on a card: its pages and its state, the spare sequence's, the map and the row cache with the K/V rows in host RAM (pool_init)
static double pool_need(const Config& c, const Shape& sh, int ctx) {
    const int kvb = kv_row_bytes(c.kv_form);
    const double pr = kv_pr(c.kv_split, c.cards), page = c.kv_ram ? pr * 9 * IXB8 : (double)kv_page_bytes((long long)pr * 9, kvb, IXB8, sh.state_page()), map = c.kv_ram ? pr * 9 * 4 : 0.;
    const int sr = (int)std::ceil(sh.state_page() / page), fixed = sr > 1 ? 2 * sr : POOL_FIXED;
    return (kv_pages(ctx, sh.KVPG) + sh.SPG * sr + fixed) * (page + map) / GIB + cache_gib(c.kv_ram, c.kv_cache, kvb);
}
static double free_gib(int r) { size_t f = 0, t = 0; CU(use_rank(r)); CU(qe_mem_info(&f, &t)); return f / GIB; }   // (as pool_init)

// A first guess of the context, for one conversation. The context has to fit the pool once; the rest stays free
static int context_for(const Config& c, const double (&free)[MAXCARDS]) {   // free: GiB on a card, less what stays free (pool_spare)
    const Shape sh = shape_of(c.cards);
    // Routed experts that take what everything else leaves (load.cuh): they keep cold_keep_gb free beside pool_spare, whatever the card has. The real memory of the cards does not count then: larger cards lose
    // nothing by it, what is free beyond that goes to the pool (pool_init)
    const bool by_room = !sh.places && (c.cold == -2 || (c.cold < 0 && cold_by_room(c.cards)));
    const double keep = by_room ? cold_keep_gb(c) : 0.;
    const int ahead = by_room || c.cold <= 0 ? 0 : ahead_most(c.cards, c.cold, ahead_want(), true);   // (whether the cards reach each other is not known yet)
    auto fits = [&](int ctx) {
        for (int r = 0; r < c.cards; r++) {
            const CardNeed n = card_need(c, r, ctx);
            const double pool = pool_need(c, sh, ctx);
            if (by_room) { if (n.later + ctx * (grows_bytes(c.cards, rows_alloc(c)) - grows_bytes(c.cards, 0)) / GIB + pool > keep) return false; continue; }
            // one card: the slots of the routed experts take what is left (memory_one.h), so with none of them; else less those that lie in host RAM, with the place for the ones that are copied ahead
            const double less = sh.places ? tensor_bytes(sh, r, c.gdp8, c.mtp) / GIB - other_bytes(sh, r, c.gdp8, c.mtp) / GIB : std::clamp(c.cold, 0, NEXP) * layer_expert_gib(sh.ER[r]) - ahead * expert_bytes(sh.ER[r]) / GIB;
            if (n.all() - less + pool > free[r]) return false;
        }
        return true;
    };
    int lo = 0, hi = LONGEST / 4096;                       // contexts of lo x 4,096 fit
    while (lo < hi) { const int m = (lo + hi + 1) / 2; if (fits(m * 4096)) lo = m; else hi = m - 1; }
    return lo * 4096;
}
int context_that_fits(const Config& x) {
    const Config c = with_cards(x);
    double free[MAXCARDS] = {};
    for (int r = 0; r < c.cards; r++) free[r] = free_gib(r) - pool_spare(r, c.cards);
    return context_for(c, free);
}
// GiB of the buffers behind the experts with the K/V rows in host RAM and this context, without what grows_bytes counts by the position: of the card with the most
static double later_ram(Config c, int ctx) {
    c.kv_ram = true;
    double n = 0;
    for (int r = 0; r < c.cards; r++) n = std::max(n, card_need(c, r, ctx).later - ctx * grows_bytes(c.cards, 0) / GIB);
    return n;
}
bool rows_to_host(Config& x, int ctx, double image) {
    const Config c = with_cards(x);
    const double later = later_ram(c, ctx);
    bool all = true;                                       // the cards have room for all experts and COLD_KEEP_GB beside them: then the rows stay there
    for (int r = 0; r < c.cards; r++) all &= free_gib(r) - pool_spare(r, c.cards) >= fixed_need(c, r).all() + COLD_KEEP_GB;
    if (all) return false;
    const double tok = c.ram_tokens > 0 ? (double)c.ram_tokens : c.ram_gib * GIB / (9. * kv_row_bytes(c.kv_form));   // (bytes of the K/V rows of a position)
    x.kv_ram = true;
    const int rows = rows_alloc(c);
    x.cold_keep = keep2_ram(later, ctx, rows, c.kv_cache, tok, image, kv_row_bytes(c.kv_form));
    x.ram_most = (long long)(1.25 * pool2_ram(later, x.cold_keep, ctx, rows, c.kv_cache, kv_row_bytes(c.kv_form)));   // what lies free beside all experts does not become a pool of many millions, whose rows the host would have to hold
    return true;
}
// the parts of StartNeed that hang on the engine alone: of the card with the most
static void start_parts(StartNeed& n, Config c) {
    const Shape sh = shape_of(c.cards);
    c.rows = c.seqs = MAXR, c.cold = 0;
    n.fixed = n.row = n.cold = 0;
    for (int r = 0; r < c.cards; r++) {
        Config few = c;
        few.rows = few.seqs = 8;
        const double all = fixed_need(c, r).all(), less = fixed_need(few, r).all();
        n.fixed = std::max(n.fixed, all), n.row = r ? std::min(n.row, (all - less) / (MAXR - 8)) : (all - less) / (MAXR - 8);
        n.cold = r ? std::min(n.cold, layer_expert_gib(sh.ER[r])) : layer_expert_gib(sh.ER[r]);
    }
    n.doubt = card_own(c.cards);
    n.ram = std::max(later_ram(c, PLAN_CTX) - fixed_need(c, 0).later, 0.);
    const int kvb = kv_row_bytes(c.kv_form);
    const double page = pool_bytes(c.cards, false, kvb) * sh.KVPG;
    n.kvb = kvb, n.state = sh.SPG * page * std::ceil(sh.state_page() / page) / GIB;   // whole pages, two each with 4 bits; with K/V in host RAM five pages of index rows each, about the same bytes
    n.grows = [ng = c.cards](int rows) { return grows_bytes(ng, rows); }, n.pool = [ng = c.cards, kvb](bool ram) { return pool_bytes(ng, ram, kvb); };
}
// Cards of different sizes: all get the same share, so the smallest one sets rows, pool and context (said in the log)
StartNeed start_need(const Config& x) {
    const Config c = with_cards(x);
    const Shape sh = shape_of(c.cards);
    StartNeed n;
    double least = 1e9, most = 0;
    std::string all;
    n.cards = c.cards, n.free = 1e9;
    for (int g = 0; g < c.cards; g++) {
        size_t f = 0, t = 0;
        CU(use_rank(g));
        CU(cudaMemGetInfo(&f, &t));
        n.free = std::min(n.free, f / GIB - pool_spare(g, c.cards));
        least = std::min(least, t / GIB), most = std::max(most, t / GIB);
        char b[24];
        snprintf(b, sizeof b, "%s%.1f", g ? " / " : "", t / GIB);
        all += b;
    }
    if (most > least + 1.) fprintf(stderr, "mistral5: the cards differ in size (%s GiB): every card holds the same share, so the smallest sets the context, the pool and the rows of a step\n", all.c_str());
    start_parts(n, c);
    // cold experts need cards that map host memory (load.cuh), and host RAM for the shares of all cards beside the embeddings, the K/V rows of the target's pool and the 4 GB that the load leaves free
    const double room = (double)qe_hostmem::headroom(true) - 4e9 - (double)VOCAB * H * 2 - (double)PLAN_POOL * 9 * kv_row_bytes(c.kv_form);
    n.most = (int)std::clamp(room / (n.cold * GIB * c.cards), 0., (double)NEXP);
    for (int g = 0; g < c.cards; g++) if (!qe_vmm::supported_host(dev_of(g))) n.most = 0;
    return n;
}
// `m5_run --need GIB`: what a start with the server's settings (and --kv-bits) reckons with on 1 to 4 cards that each have so many GiB free. No card is touched: tests/mistral5_need_test.py holds it against what was measured
std::string need_table(double free, int form) {
    std::string s;
    char b[320];
    for (int ng = 1; ng <= MAXCARDS; ng++) for (bool gdp8 : {true, false}) for (int rows : {32, 8}) for (bool ram : {false, true}) {
        Config c;
        c.cards = ng, c.gdp8 = gdp8, c.rows = c.seqs = rows, c.mtp = 5, c.pool = -1, c.kv_ram = ram, c.kv_form = form;
        c = c.resolved();
        double f[MAXCARDS];
        for (double& x : f) x = free - 0.75;               // (pool_spare without a desktop)
        const char* mode = gdp8 ? "fast" : "original";
        for (int r = 0; r < ng; r++) {
            const CardNeed n = fixed_need(c, r);
            snprintf(b, sizeof b, "need cards %d card %d mode %s rows %d kv %s tensors %.3f steps %.3f later %.3f all %.3f other %.3f grows %.1f pool %.1f\n", ng, r, mode, rows, ram ? "ram" : "split", n.tensors, n.steps, n.later, n.all(),
                     other_bytes(shape_of(ng), r, gdp8, true) / GIB, grows_bytes(ng, rows), pool_bytes(ng, ram, kv_row_bytes(form)));
            s += b;
        }
        for (int cold : {-1, 300, 480, 512}) {             // experts a layer in host RAM; -1: by itself
            c.cold = cold;
            snprintf(b, sizeof b, "context cards %d mode %s rows %d kv %s cold %d free %.2f tokens %d\n", ng, mode, rows, ram ? "ram" : "split", cold, free, context_for(c, f));
            s += b;
        }
        if (shape_of(ng).places) for (int ctx : {65536, 262144}) {   // the slots for halves of routed experts (load_place.cuh)
            c.ctx = ctx;
            const CardNeed n = card_need(c, 0, ctx);
            OneAsk a;
            a.tensors = other_bytes(shape_of(ng), 0, gdp8, true) / GIB + n.steps, a.later = n.later, a.ctx = ctx, a.seqs = c.seqs, a.rows = rows, a.ram = ram, a.gdp8 = gdp8, a.shared = true, a.kvb = kv_row_bytes(form);
            snprintf(b, sizeof b, "slots mode %s rows %d kv %s ctx %d free %.2f front %.3f later %.3f behind %.3f slots %d\n", mode, rows, ram ? "ram" : "split", ctx, free, a.tensors, a.later, one_after(a), one_plan(free, a).slots);
            s += b;
        }
        if (shape_of(ng).swaps && ram && c.pool) {         // what the experts leave free by themselves (rows_to_host)
            const double later = later_ram(c, 262144);
            const double k = keep2_ram(later, 262144, rows, c.kv_cache, 0, 0, kv_row_bytes(form));
            snprintf(b, sizeof b, "keep mode %s rows %d later %.3f keep %.3f pool %.0f\n", mode, rows, later, k, pool2_ram(later, k, 262144, rows, c.kv_cache, kv_row_bytes(form)));
            s += b;
        }
    }
    return s;
}
