// The uneven split of the positions over the cards (Config::kv_uneven, M5_KV_SPLIT; K/V rows in host memory, 3 cards): when, which, and the buffers that depend on it. Piece of engine.cu, called by
// pool_init before anything is captured. The arithmetic: kv_split.h KvMap; the choice: kv_plan.h; the pool's two ends: kv_pool.h KvEnds. The kernels are those with SP 2 (kernels/kv_place.cuh).

// What the cards have for the pool with a split still to be chosen: the buffers whose sizes follow the split are given back. keep: state pages kept free of pages; prompts: the prefill's rows are there (they
// are before `pf` is: own_plan)
static u64 kv_rows_of(const Card& k, const KvMap& m) { return (u64)kv_rows_bytes(m, k.r, k.ctx, k.shape->KWIN, (int)k.kvb(), (int)k.ixb(), true); }
KvRoom Engine::Impl::kv_room(int nl, int keep, bool prompts) {
    KvRoom q;
    q.ng = ng, q.nl = nl, q.kvb = (int)c[0].kvb(), q.ixb = (int)c[0].ixb(), q.ctx = c[0].ctx, q.win = sh.KWIN, q.rows = c[0].rows, q.cache = cfg.kv_cache, q.rsc = !link.host, q.pf = prompts, q.counts = c[0].counts;
    q.sb = sh.SLY * (sh.SBYTES + sh.RBYTES), q.keep = keep, q.most = sel_most;
    for (int r = 0; r < ng; r++)
        q.free[r] = uneven_free(r) + (q.rsc ? kv_rsc_bytes(km, q.rows, q.ctx, q.counts) : 0) + (q.counts ? kv_isc_bytes(km, r, q.rows, q.ctx) : 0) + (prompts ? (long long)kv_rows_of(c[r], km) : 0);
    return q;
}
long long Engine::Impl::uneven_free(int r) const {         // 0.2 GiB more than the reserve stay free: here every card is filled up, not only one
    size_t f = 0, t = 0;
    c[r].use();
    CU(cudaMemGetInfo(&f, &t));
    return (long long)f - (long long)((pool_spare(r, ng) + UNEVEN_SPARE) * 1073741824.);
}

// S sequences, nl layers with K/V, the pages of the equal split (0: Config::pool gives them) and the tokens those are for one conversation; vram: only the cards bound them; tok: host bytes per
// position. true: km, ends, npages and cache_rows are those of an uneven split, and the buffers have its sizes
bool Engine::Impl::pool_uneven(int S, int nl, long long even, bool vram, double tok, std::string& bound) {
    const bool set = cfg.kv_uneven == 1;
    KvMap m = set ? kv_map(cfg.kv_blocks, ng) : kv_even(ng);
    if (!cfg.kv_uneven || (set && m.even)) return false;
    const char* const no = !uneven_can(ng) ? ng > 3 ? "is not there on 4 cards yet" : "needs 3 cards" : !cfg.kv_ram ? "needs the K/V rows in host RAM (M5_KV=ram, --kv ram)" : !kv_uneven_can(cfg.kv_form) ? "is not there for 16-bit K/V rows (M5_KV_BITS)" :
#ifdef _WIN32
        "is not there on Windows";
#else
        nullptr;
#endif
    if (no) {
        if (set) fprintf(stderr, "mistral5: WARNING M5_KV_SPLIT (--kv-split) %s: the cards hold equal shares\n", no);
        return false;
    }
    if (!set && (cfg.pool >= 0 || !vram)) return false;    // the equal split gives what was asked for
    sync_all();
    const int ctx = c[0].ctx, R = c[0].rows, keep = (cfg.pool ? std::min(S, KV_KEEP_SEQS) : S) * sh.SPG + 1;
    const KvMap was = km;
    const KvRoom q = kv_room(nl, keep, pf != nullptr);
    int np = kv_pages(cfg.ctx, sh.KVPG), n = cfg.pool > 0 ? cfg.pool : S * np + 1, card = -1;
    if (cfg.pool < 0) {
        const long long ask = cfg.ram_tokens > 0 ? cfg.ram_tokens : cfg.ram_gib > 0 ? (long long)(cfg.ram_gib * 1073741824. / tok) : 0;
        n = q.pages(set ? m : q.choose(1 << 24));          // the most that the cards allow
        const int most = n;
        if (ask > 0) n = std::min<long long>(n, (ask + sh.KVPG - 1) / sh.KVPG + 1);
        const double one = std::min((double)np * sh.KVPG, 65536.) * tok;
        const qe_hostbudget::Out o = host_plan(ng, (double)(n - 1) * sh.KVPG * tok, one, (double)S * np * sh.KVPG * tok, tok);
        const int host = (int)std::min<double>(o.kv / tok / sh.KVPG, 1 << 24) + 1;
        const bool by_host = host < n;
        n = std::min(n, host);
        if (!set) {
            if (ask <= 0 && even >= 2ll * cfg.ctx) return false;   // nobody asked for more than two whole contexts: the equal split scans fastest
            const long long got = (n - 1ll) * sh.KVPG;
            if (n < 2 || !kv_uneven_pays(even, got, cfg.ctx, ask, (long long)sh.SPG * sr * sh.KVPG)) return false;
            m = q.choose(n);
        }
        n = std::min(n, q.pages(m, &card));
        bound = by_host ? "the host RAM (memory_budget.h plan: room and MemAvailable - margin)" : n < most && ask > 0 ? "the setting (M5_KV_RAM_TOKENS)" : "the VRAM for index rows on card " + std::to_string(card);
        for (const std::string& w : o.warn) fprintf(stderr, "mistral5: WARNING %s\n", w.c_str());
    }
    // the buffers whose sizes follow the split, before a graph holds their addresses
    km = m;
    for (int r = 0; r < ng; r++) {
        Card& k = c[r];
        k.use();
        k.drop_rx(k.rsc, kv_rsc_bytes(was, R, ctx, k.counts));
        if (k.counts) k.drop(k.isc, kv_isc_bytes(was, r, R, ctx));
        if (pf) k.drop(pf->c[r].rows, kv_rows_of(k, was));
        cache_rows[r] = kv_cache_rows(km, r, cfg.kv_cache);
        k.rsc = k.rx(kv_rsc_bytes(km, R, ctx, k.counts), true);
        if (k.counts) k.isc = (float*)k.lone<char>(kv_isc_bytes(km, r, R, ctx), true);
        if (pf) pf->c[r].rows = k.lone<char>(kv_rows_of(k, km), false, Prefill::hist_seen());
        if (cfg.mtp) mt[r].rsc = mb[r].rsc = k.rsc;
        if (cfg.mtp && k.counts) mt[r].isc = mb[r].isc = k.isc;
        KvMap g = km;
        g.own = k.pr();
        symbols(nullptr, &g);
        if (cfg.pool < 0) {                                // what is really free now: the driver may not have got all of it back
            KvRoom z = q;
            z.rsc = z.pf = z.counts = false, z.free[r] = uneven_free(r);
            if (const int x = z.pages(km, r); x < n) n = x, bound = "the VRAM for index rows on card " + std::to_string(r);
        }
    }
    if (cfg.pool) {                                        // the context gets what is there, as with the equal split
        if (const int fit = (n - 1) * sh.KVPG / 4096 * 4096; cfg.pool < 0 && n < np + 1 && fit >= 4096) {
            cfg.ctx = fit, np = kv_pages(fit, sh.KVPG);
            while (!buckets.empty() && buckets.back() >= fit) buckets.pop_back();
            buckets.push_back(fit);
        }
        MCHECK(n >= np + 1, "cannot allocate the K/V pool: %d pages fit (%s), a context of %d tokens needs %d", n, bound.c_str(), cfg.ctx, np + 1);
    }
    long long pb[MAXCARDS];
    for (int r = 0; r < ng; r++) pb[r] = q.page(km, r);
    npages = n, sr = 1, ends = kv_ends(n, keep, q.sb, pb, ng, cfg.pool != 0);
    const int *h = km.h;
    fprintf(stderr, "mistral5: positions split %d / %d / %d of %d over cards 0 / 1 / 2 (M5_KV_SPLIT%s), the pool is bound by %s; index rows on the cards %.2f / %.2f / %.2f GB, states of %d conversations %.2f GB%s\n",
            h[kv_turn(0, ng)], h[kv_turn(1, ng)], h[kv_turn(ng - 1, ng)], km.blocks(), set ? " set" : "=auto", bound.c_str(), n * pb[0] / 1e9, n * pb[1] / 1e9, n * pb[ng - 1] / 1e9, (keep - 1) / sh.SPG, keep * q.sb / 1e9,
            set ? "" : (", equal shares would hold " + std::to_string(even) + " tokens").c_str());
    return true;
}
