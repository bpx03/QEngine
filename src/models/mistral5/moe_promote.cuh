// Two cards: routed experts in host RAM that the router picks often change places with experts in VRAM that it picks rarely, between two steps (M5_PROMOTE). PR #216 by auggiesoft; the swap as a
// kernel, the bounded pass and the order of the counts are ours. Piece of engine.cu.
// - A pass costs the steps only its own time on the cards: the counts of the pass before have arrived in host memory by now, the pairs go out, one launch a card moves everything
//   (kernels/moe_promote.cuh), the counts are copied again behind it. Nobody waits. The launch stands in the stream of the steps: what was launched before it reads the old places, what comes after it
//   the new ones, on both cards alike. Prompt calls begin with idle cards.
// - Both cards get the same pairs. If one launch fails, the cards no longer agree on the places: the engine is dead (Impl::dead), as after a stopped card.
// - Text and states are the same bit for bit with and without it.
struct Engine::Impl::Promo {
    Impl& e;
    PromoCfg cfg;
    bool log = false;
    std::vector<int> block;                                // of a layer with experts
    std::vector<unsigned short> first;                     // [layer][place]: the first number of the expert there (Layer::tie)
    std::vector<double> byrank = std::vector<double>(16);  // the log's: picks by first number, in sixteenths
    int hot = 0, at = 0, toks = 0;
    bool on = false, asked = false;                        // asked: the counts are on their way
    long long passes = 0, swaps = 0;
    PromoL* tab[NG] = {};
    PromoPair* pairs = nullptr; bf16* rows = nullptr;      // pinned: a ring of lists; the router's rows by first number
    unsigned *hits = nullptr, *seen = nullptr;             // card 0; pinned
    cudaEvent_t ev0[NG] = {}, ev[NG] = {};                 // around the last pass
    int moved = 0; double pair_ms = 0;                     // pairs of the last pass; how long one took, on the slower card
    static constexpr double PAUSE_MS = 4;                  // a pass moves no more pairs than fit into this: 60 on a PCIe 4.0 x16 slot, 15 on x4
    static constexpr int RING = 4;
    explicit Promo(Impl& e_) : e(e_) {}
    ~Promo() {
        if (e.dead) return;
        for (int r = 0; r < NG; r++) for (cudaEvent_t v : {ev0[r], ev[r]}) if (v) use_rank(r), cudaEventDestroy(v);
        for (void* p : {(void*)pairs, (void*)rows, (void*)seen}) if (p) cudaFreeHost(p);
    }
#if M5_NG == 2
    void init() {
        for (size_t b = 0; b < e.blocks.size(); b++) if (e.blocks[b].ffn == 'E') block.push_back((int)b);
        const int n = (int)block.size();
        auto host = [&](auto*& p, u64 bytes) { CU(cudaHostAlloc((void**)&p, bytes, cudaHostAllocPortable | cudaHostAllocMapped)); };
        host(pairs, RING * cfg.most * sizeof(PromoPair)), host(rows, (u64)n * NEXP * H * 2), host(seen, (u64)n * NEXP * 4);
        first.resize((size_t)n * NEXP);
        for (size_t i = 0; i < first.size(); i++) first[i] = (unsigned short)(i % NEXP);
        const std::vector<unsigned short>& id = first;
        for (int r = 0; r < NG; r++) {
            Card& k = e.c[r];
            k.use();
            unsigned short *tie = k.mal<unsigned short>(id.size()), *inv = k.mal<unsigned short>(id.size());
            for (unsigned short* p : {tie, inv}) CU(cudaMemcpy(p, id.data(), id.size() * 2, cudaMemcpyHostToDevice));
            if (!r) hits = k.mal<unsigned>(id.size(), true);
            std::vector<PromoL> v(n);
            for (int i = 0; i < n; i++) {
                Layer& l = k.L[block[i]];
                CU(cudaMemcpy(rows + ((u64)i * NEXP + RTR0[r]) * H, l.rd.p, (u64)RTR[r] * H * 2, cudaMemcpyDeviceToHost));
                l.tie = tie + i * NEXP, l.inv = inv + i * NEXP, l.hits = r ? nullptr : hits + i * NEXP;
                v[i] = {l.ew1.p, l.ew2.p, l.lo1, l.lo2, (bf16*)l.rd.p, rows + (u64)i * NEXP * H, l.bias, l.tie, l.inv, l.hits, l.keep.k};
            }
            tab[r] = k.mal<PromoL>(n);
            CU(cudaMemcpy(tab[r], v.data(), n * sizeof(PromoL), cudaMemcpyHostToDevice));
            for (cudaEvent_t* x : {&ev0[r], &ev[r]}) CU(cudaEventCreate(x));
        }
        on = true;
    }
    // Behind a round that gave n tokens
    void pass(int n) {
        if (!on || e.dead || e.last.open || (toks += n) < cfg.every) return;
        if (asked) for (int r = 0; r < NG; r++) { e.c[r].use(); const cudaError_t x = cudaEventQuery(ev[r]); if (x == cudaErrorNotReady) return; CU(x); }
        toks = 0;
        if (moved) {
            float ms = 0, x = 0;
            for (int r = 0; r < NG; r++) { e.c[r].use(); CU(cudaEventElapsedTime(&x, ev0[r], ev[r])); ms = std::max(ms, x); }
            pair_ms = ms / moved;
        }
        const int nl = (int)block.size();
        std::vector<PromoSwap> v;
        int shift = 0;
        if (asked) {
            PromoCfg q = cfg;
            if (pair_ms > 0) q.most = std::clamp((int)(PAUSE_MS / pair_ms), 1, cfg.most);
            v = promo_pick(seen, first.data(), nl, NEXP, hot, q);
            u64 sum = 0, far = 0, all = 0;
            for (int i = 0; i < NEXP; i++) sum += seen[i];
            shift = promo_shift(sum, TOPK, cfg);
            if (log) {
                for (int l = 0; l < nl; l++) for (int i = 0; i < NEXP; i++) (i < hot ? all : far) += seen[l * NEXP + i], byrank[first[l * NEXP + i] / 32] += seen[l * NEXP + i];
                if (passes % 100 == 99) {
                    double t = 0; for (double x : byrank) t += x;
                    fprintf(stderr, "mistral5: promote: share of the picks by rank in moe_heat.h, in sixteenths:");
                    for (double x : byrank) fprintf(stderr, " %.2f", 100 * x / t);
                    fprintf(stderr, " %%\n");
                }
                fprintf(stderr, "mistral5: promote: pass %lld, %zu pairs (gain %.0f to %.0f), %lld so far; %.1f %% of the counted picks lie in VRAM; %.3f ms a pair\n", passes, v.size(), v.empty() ? 0.f : v.front().gain,
                        v.empty() ? 0.f : v.back().gain, swaps + (long long)v.size(), 100. * all / std::max<u64>(all + far, 1), pair_ms);
            }
        }
        PromoPair* q = pairs + (size_t)(at++ % RING) * cfg.most;
        for (size_t i = 0; i < v.size(); i++) q[i] = {(short)v[i].layer, (short)v[i].hot, (short)v[i].cold, 0};
        try {
            for (int r = 0; r < NG; r++) {
                Card& k = e.c[r];
                k.use();
                const Layer& l = k.L[block[0]];
                CU(cudaEventRecord(ev0[r], k.s));
                if (!v.empty() || shift) {
                    const PromoP p{tab[r], q, (int)v.size(), nl, shift, l.ew1.bytes(), l.ew2.bytes(), ER[r], r, e.pf && e.pf_owner()};
                    k_promote<<<(unsigned)v.size() * (PROMO_B + 1) + nl, PROMO_T, 0, k.s>>>(p);
                    CU(cudaGetLastError());
                }
                if (!r) CU(cudaMemcpyAsync(seen, hits, (u64)nl * NEXP * 4, cudaMemcpyDeviceToHost, k.s));
                CU(cudaEventRecord(ev[r], k.s));
            }
        } catch (...) { e.dead = true; throw; }
        for (const PromoSwap& x : v) {
            std::swap(e.ckid[block[x.layer]][x.hot], e.ckid[block[x.layer]][x.cold]);
            std::swap(first[(size_t)x.layer * NEXP + x.hot], first[(size_t)x.layer * NEXP + x.cold]);
        }
        asked = true, moved = (int)v.size(), passes++, swaps += (long long)v.size();
    }
#elif M5_NG == 1 || M5_NG == 3 || M5_NG == 4
    void init() {}
    void pass(int) {}
#endif
};
void Engine::Impl::promo_init() {
    const bool want = env_int("M5_PROMOTE", cfg.promote);   // two cards: experts in host RAM that the router picks often change places with rarely picked ones in VRAM, between two steps (same text); 0: the places stay as loaded
    if (!PROMO || !want || cfg.taps) return;               // (the taps name the experts of a step by their places)
    int hot = NEXP;
    for (int n : ncold) hot = std::min(hot, NEXP - n);
    if (hot <= 0 || hot >= NEXP || (cfg.gdp8 && !pf)) return;   // (all of them on one side)
    promo.reset(new Promo(*this));
    Promo& p = *promo;
    p.hot = hot, p.cfg = cfg.promo;
    p.cfg.every = std::max(1, env_int("M5_PROMOTE_EVERY", p.cfg.every));          // tokens between two passes
    p.cfg.most = std::clamp(env_int("M5_PROMOTE_MAX", p.cfg.most), 1, 4096);      // pairs of a pass, all layers together
    p.cfg.margin = std::max(0, env_int("M5_PROMOTE_MARGIN", p.cfg.margin));       // picks more than the expert that goes
    p.cfg.prior = std::max(0, env_int("M5_PROMOTE_PRIOR", p.cfg.prior));          // percent of the picks that an expert's rank in moe_heat.h lets expect, added to its own
    p.cfg.window = std::max(16, env_int("M5_PROMOTE_WINDOW", p.cfg.window));      // rows whose picks count
    p.log = env_int("M5_PROMOTE_LOG", 0);                                         // 1: a line for every pass
    try { p.init(); }
    catch (const std::exception& x) {                      // no start fails for it: the places stay as loaded
        cudaGetLastError();
        for (Card& k : c) for (Layer& l : k.L) l.hits = nullptr, l.tie = l.inv = nullptr;
        promo.reset();
        fprintf(stderr, "mistral5: the experts keep their places, no memory for the tables (%s)\n", x.what());
        return;
    }
    fprintf(stderr, "mistral5: experts in host RAM that the router picks often change places with rarely picked ones in VRAM (%d of %d a layer there), at most %d every %d tokens (M5_PROMOTE)\n", hot, NEXP, p.cfg.most, p.cfg.every);
}
void Engine::Impl::promo_pass(int n) { if (promo) promo->pass(n); }
