// The pool of a card: K/V rows and recurrent states of all conversations in pages of one size. Piece of engine.cu. Who has which page: kv_pool.h (the caller's), what a page holds: kv_split.h.
// Rules
// - Captured graphs hold addresses inside page 0 (Layer::kv, ik, S, hist) and the tables, never a sequence's pages: a conversation that joins needs no new graph.
// - The tables change on the cards' main stream, in order with the steps: pages can be added while a pass is still running.
// - Page 0 holds the K/V rows of the spare sequence and is always valid: places of an attention that select nothing read row 0 of the pool. Page 1 is the spare's state.
// A page holds SLY layers of a recurrent state in every form (shape_of): with 8 layers of K/V (without the MTP layer, the smallest page). 2 / 3 / 4 cards: 4.67, 4.98, 5.14 of 5.41 MB. The original mode has
// the same state and K/V rows, unrounded K/V rows (test) are larger; with K/V in host memory a state page takes `sr` pages of index rows (pool_init)

constexpr int RAM_SLAB = 16;          // Config::kv_ram: pages of host rows registered at a time (0.23 GB on all cards)
constexpr int RAM_START = 64;          // so many are pinned from the start on, also while the server is idle (0.93 GB, 190K positions)
constexpr int RAM_FAULT = 6;           // threads that fault its memory in when a request waits for it
constexpr size_t RAM_PIECE = 1 << 20;  // of that memory, at a time

// The host-RAM plan of memory_budget.h (Flash-Next's rules) for the K/V pool in host memory, as for Flash-Next's KV pool in RAM; the archive's budget stays capi.cpp's.
// kv_one: one conversation's context; tok: host bytes per position
static qe_hostbudget::Out host_plan(int ng, double kv_want, double kv_one, double kv_seats, double tok) {
    qe_hostbudget::In in;
    in.tag = "mistral5: ", in.qfn = kv_want > 0, in.cards = ng;   // (qfn: only the plan's KV-pool step; no experts, no n-gram table)
    in.total = (double)qe_hostmem::total(), in.avail = (double)qe_hostmem::available(true);
    const qe_hostmem::CgroupMem cg = qe_hostmem::cgroup_mem();
    in.cg_limit = cg.limit, in.cg_anon = cg.anon;
    in.kv_want = kv_want, in.kv_one = std::min(kv_one, kv_want), in.kv_seats = kv_seats, in.kv_tok = tok > 0 ? tok : 1;
    in.arch_def = 0, in.prefix_needs_archive = false;   // (the archive is not planned here)
    return qe_hostbudget::plan(in);
}

void Engine::Impl::pool_init() {
    const int S = cfg.seqs, pr = kv_pr(cfg.kv_split, ng);      // (rows of a page with the equal split)
    const bool ram = cfg.kv_ram;
    MCHECK(!ram || cfg.kv_split, "K/V rows in host memory need the split cache (--kv ram, M5_KV=ram)");
    int nl = cfg.mtp ? 1 : 0, np = kv_pages(cfg.ctx, sh.KVPG);
    for (const Block& b : blocks) nl += b.mqa;
    const u64 kb = c[0].kvb(), ib = c[0].ixb(), rb = kb + ib, ST = sh.state_page(), pbf = ram ? (u64)pr * nl * rb : (u64)kv_page_bytes((long long)pr * nl, (int)kb, (int)ib, ST);
    const u64 pb = ram ? (u64)pr * nl * ib : pbf, kpb = ram ? (u64)pr * nl * kb : pbf;   // VRAM of a page; its K/V rows (host memory with ram)
    sr = (int)((ST + pb - 1) / pb);                        // FP8 and BF16 rows on the cards: 1; 4 bits: 2, on one card 1 (kv_page_bytes)
    const u64 sb = (u64)sr * pb, mapb = ram ? (u64)pr * nl * 4 : 0, cacheb = ram ? (u64)nl * cfg.kv_cache * (kb + 8) : 0;
    const double tok = (double)ng * kpb / sh.KVPG;          // host bytes per position with ram, all cards
    long long even = 0;                                    // positions that the equal split has for one conversation
    bool vram = false, un = false;                         // only the cards bound them; an uneven split
    MCHECK(kpb % kb == 0 && pb % ib == 0 && sb >= ST && (!ram || cfg.kv_cache >= 256), "a page of %llu bytes, a cache of %d rows", pb, cfg.kv_cache);
    const int fixed = sr > 1 ? 2 * sr : POOL_FIXED;        // page 0: the spare's K/V rows; state page 1 (where a state takes several pages: sr .. 2 sr - 1): its state
    npages = cfg.pool > 0 ? cfg.pool : S * seat_pages(sh, cfg.ctx, sr) + fixed;
    std::string bound = cfg.pool > 0 ? "M5_TEST_POOL" : "every conversation's whole context";
    if (cfg.pool < 0) {
        npages = 1 << 30;
        for (Card& k : c) {
            size_t f = 0, t = 0;
            k.use();
            CU(qe_mem_info(&f, &t));
            npages = std::min(npages, (int)std::max(0., (f - pool_spare(k.r, ng) * 1073741824. - cacheb) / (pb + mapb)));
        }
        bound = ram ? "the VRAM for index rows" : "the VRAM";
        if (const int x = kv_pages_listed((long long)pbf); !ram && npages > x) npages = x, bound = "32 GiB on a card, as far as a prompt can read";
        if (ram && cfg.ram_most > 0) npages = std::min<long long>(npages, cfg.ram_most / sh.KVPG + fixed);
        const int most = npages;
        const double one = (double)np * sh.KVPG * tok, seats = (double)S * one;
        if (ram) {                                         // the host's share: the setting, else the plan with as much as the VRAM allows
            const long long set = cfg.ram_tokens > 0 ? cfg.ram_tokens : cfg.ram_gib > 0 ? (long long)(cfg.ram_gib * 1073741824. / tok) : 0;
            const double want = (double)(set > 0 ? std::min<long long>(set, (long long)(npages - fixed) * sh.KVPG) : (long long)(npages - fixed) * sh.KVPG) * tok;
            const qe_hostbudget::Out o = host_plan(ng, want, std::min(one, 65536. * tok), seats, tok);   // below one context's pool the context shrinks (below)
            const int hp = (int)std::min<double>(o.kv / tok / sh.KVPG + fixed, 1 << 30);
            if (set > 0 && set < (long long)(npages - fixed) * sh.KVPG) bound = "the setting (M5_KV_RAM_TOKENS)";
            if (hp < npages) npages = hp;
            if (o.kv < want - tok * sh.KVPG) bound = "the host RAM (memory_budget.h plan: room and MemAvailable - margin)";
            for (const std::string& w : o.warn) fprintf(stderr, "mistral5: WARNING %s\n", w.c_str());
        }
        even = std::max(npages - sh.SPG * sr - fixed, 0) * (long long)sh.KVPG, vram = npages == most;
        un = pool_uneven(S, nl, even, vram, tok, bound), np = kv_pages(cfg.ctx, sh.KVPG);
        MCHECK(!cfg.whole || un || !vram || npages >= np + sh.SPG * sr + fixed, "cannot allocate the whole K/V pool: %d pages fit (%s), a context of %d tokens needs %d", npages, bound.c_str(), cfg.ctx,
               np + sh.SPG * sr + fixed);
        MCHECK(!cfg.ram_must || un || vram || npages >= np + sh.SPG * sr + fixed, "the K/V rows of a context of %d tokens do not fit: %d pages (%s), %d needed", cfg.ctx, npages, bound.c_str(), np + sh.SPG * sr + fixed);
        if (un) {}
        else if (const int fit = (npages - sh.SPG * sr - fixed) * sh.KVPG / 4096 * 4096; fit >= 4096 && npages < np + sh.SPG * sr + fixed) {   // the context gets what is there; the buffers made for a longer one stay
            cfg.ctx = fit, np = kv_pages(fit, sh.KVPG);
            while (!buckets.empty() && buckets.back() >= fit) buckets.pop_back();
            buckets.push_back(fit);
        }
        MCHECK(un || npages >= np + sh.SPG * sr + fixed, "cannot allocate the K/V pool: %d pages fit (%s), a context of %d tokens needs %d", npages, bound.c_str(), cfg.ctx, np + sh.SPG * sr + fixed);
    }
    else un = pool_uneven(S, nl, 0, false, tok, bound);
    MCHECK(ram || npages <= kv_pages_listed((long long)pbf), "a K/V pool of %.1f GiB on a card: a prompt can read 32 GiB of it; fewer sequences or a shorter context", npages * (double)pbf / 1073741824.);
    pages.assign(S + 1, {}), spages.assign(S + 1, spare());
    if (cfg.pool == 0 && un) for (int s = 0; s < S; s++) {
        for (int i = 0; i < np; i++) pages[s].push_back(1 + s * np + i);
        for (int g = 0; g < sh.SPG; g++) spages[s][g] = s * sh.SPG + g;
    } else if (cfg.pool == 0) for (int s = 0, at = fixed; s < S; s++) {   // every sequence has its whole context from the start
        for (int i = 0; i < np; i++) pages[s].push_back(at++);
        for (int& x : spages[s]) { const int q = (at + sr - 1) / sr; x = q, at = (q + 1) * sr; }
    }
    if (ram) {
#ifndef _WIN32                                            // (WDDM cannot: there the rows are cudaHostAlloc memory, below)
        int ok = 0;
        CU(cudaDeviceGetAttribute(&ok, cudaDevAttrCanUseHostPointerForRegisteredMem, 0));
        MCHECK(ok, "K/V rows in host memory: the cards cannot use host pointers of registered memory");
#endif
    }
    double vb[MAXCARDS] = {}, cb[MAXCARDS] = {};                       // for the start line: index rows and map, row cache
    for (int r = 0, before = 0; r < ng; before += c[r++].pr()) {
        Card& k = c[r];
        k.use();
        const u64 pr = k.pr(), pbf = ram ? pr * nl * rb : (u64)kv_page_bytes((long long)pr * nl, (int)kb, (int)ib, ST), pb = ram ? pr * nl * ib : pbf, kpb = ram ? pr * nl * kb : pbf, sb = un ? (u64)ends.sb : sr * pb, pool = un ? (u64)ends.bytes(r) : npages * pb;
        const int P = un ? cache_rows[r] : cfg.kv_cache;
        MCHECK(!ram || RAM_SLAB * kpb % 4096 == 0, "card %d: a slab of %d pages of %llu bytes does not end where a page of the host ends", r, RAM_SLAB, kpb);
        hlen[r] = ram ? npages * kpb : 0, vb[r] = npages * (double)(pb + pr * nl * 4), cb[r] = (double)nl * P * (kb + 8);
        // the pool: an address range of the card mapped in chunks of 2 MB (qe_vmm::Range, as the 27B pool), zeroed; with P2P the other cards read it too.
        // Same bytes as one cudaMalloc; chunks of pages lent to the vision encoder go to the driver and come back (unmap_pages, remap_pages)
        MCHECK(vr[r].reserve(dev_of(r), pool, (size_t)2 << 20, "mistral5 pool"), "card %d: cannot reserve %.2f GiB of addresses for the pool (VMM)", r, pool / 1073741824.);
        MCHECK(vr[r].map_upto(pool, k.s, nullptr, link.p2p), "card %d: cannot allocate the pool, %.2f GiB%s", r, pool / 1073741824., k.peer_room(pool - std::min<u64>(pool, vr[r].mapped_bytes())).c_str());
        k.used += vr[r].total;
        k.pool = vr[r].base, k.pgt = k.mal<int>((u64)(S + 1) * np, true), k.pb = pb, k.np = np;
        k.kpb = kpb, k.sb = sb, k.pbf = pbf, k.pbo = ram ? before * (u64)nl * rb : r * pbf, k.spool = un ? k.pool + ends.top[r] : k.pool, k.ram = ram;
        int* map = nullptr;
        if (ram) {
#ifdef _WIN32
            // [win] WDDM: registered memory has another address on the card and two registrations are not neighbours there, so the slabs of ram_pin would not be one array for the kernels.
            // The whole array in one piece, at the same address on the host and the cards; it stays pinned (M5_KV_RAM_TOKENS makes it smaller)
            void* h = nullptr;
            const cudaError_t he = cudaHostAlloc(&h, hlen[r], cudaHostAllocPortable | cudaHostAllocMapped);
            MCHECK(he == cudaSuccess, "card %d: cannot allocate %.1f GB of pinned host RAM for K/V rows (%s); M5_KV_RAM_TOKENS sets a smaller pool", r, hlen[r] / 1e9, cudaGetErrorString(he));
            zero_host((char*)h, hlen[r]);
#else
            void* h = mmap(nullptr, hlen[r], PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
            MCHECK(h != MAP_FAILED, "card %d: cannot reserve %.1f GB of address space for K/V rows", r, hlen[r] / 1e9);
#endif
            hkv[r] = (char*)h;
            kmap[r] = map = k.mal<int>((u64)npages * pr * nl);
            CU(cudaMemset(map, 0xff, (u64)npages * pr * nl * 4));
        }
        int m = 0, g = 0;
        auto kv = [&](Layer& l) {
            if (!ram) { l.kv = k.pool + m++ * (u64)pr * rb, l.ik = l.kv + (u64)pr * k.kvb(); return; }
            l.kv = hkv[r] + m * (u64)pr * kb, l.ik = k.pool + m * (u64)pr * ib;
            KvC& x = l.kc;
            x.d = k.mal<char>((u64)P * kb), x.w = k.mal<unsigned long long>(P), x.map = map + m * pr, x.c = k.mal<unsigned>(4, true), x.host = l.kv, x.P = P, x.kvb = (int)kb;
            CU(cudaMemset(x.w, 0xff, (u64)P * 8));
#ifdef M5_TEST_DIRTY
            CU(cudaMemset(x.d, 195, (u64)P * kb));       // (kv_pool.h, fault_in)
#endif
            m++;
        };
        for (size_t b = 0; b < blocks.size(); b++) {
            Layer& l = k.L[b];
            if (blocks[b].mqa) kv(l);
            else l.S = (float*)(k.spool + g % sh.SLY * (sh.SBYTES + sh.RBYTES)), l.hist = l.S + sh.SBYTES / 4, l.g = g++ / sh.SLY;
        }
        MCHECK(g <= sh.SPG * sh.SLY, "%d recurrent layers", g);
        if (cfg.mtp) {
            kv(mt[r].L[0]);
            mb[r].L[0].kv = mt[r].L[0].kv, mb[r].L[0].ik = mt[r].L[0].ik, mb[r].L[0].kc = mt[r].L[0].kc;
            for (Card* d : {&mt[r], &mb[r]}) d->pool = k.pool, d->pgt = k.pgt, d->pb = pb, d->np = np, d->kpb = kpb, d->sb = sb, d->pbf = pbf, d->pbo = k.pbo, d->spool = k.spool, d->ram = ram;
        }
    }
#ifdef _WIN32
    pinned = npages;                                       // all of it from the start: ram_pin has nothing to do, ram_unpin gives nothing back
#endif
    if (ram) {
        MCHECK(ram_pin(cfg.pool == 0 ? npages - 1 : std::min(npages, RAM_START) - 1), "cannot pin host memory for the K/V rows");
        const long long pos = (long long)(npages - (un ? 1 : fixed)) * sh.KVPG;
        char b[512];
#ifdef _WIN32
        const char* const when = "from the start";
#else
        const char* const when = "as it fills";
#endif
        snprintf(b, sizeof b, "mistral5: K/V in host RAM: a pool of %lld positions for all conversations together (bound by %s), %.1f GB of host RAM pinned %s (%.0f B per position); "
                 "VRAM per card %.2f GB of index rows + %.0f MB row cache (%d rows per layer)", pos, bound.c_str(), pos * tok / 1e9, when, tok, npages * (double)(pb + mapb) / 1e9, cacheb / 1e6, cfg.kv_cache);
        if (un) snprintf(b, sizeof b, "mistral5: K/V in host RAM: a pool of %lld positions for all conversations together (bound by %s), %.1f GB of host RAM pinned %s (%.0f B per position); "
                         "VRAM on cards 0 / 1 / 2: %.2f / %.2f / %.2f GB of index rows + %.0f / %.0f / %.0f MB row cache", pos, bound.c_str(), pos * tok / 1e9, when, tok, vb[0] / 1e9, vb[1] / 1e9, vb[ng - 1] / 1e9,
                         cb[0] / 1e6, cb[1] / 1e6, cb[ng - 1] / 1e6);
        ram_line = b;
        fprintf(stderr, "%s\n", b);
    }
    for (int s = 0; s <= S; s++) set_pages(s);
    sync_all();
}
// Pinning. A slab (RAM_SLAB pages of a card) is registered in one piece, so that ram_unpin can give back any top part. Of the time, 270 ms for 0.93 GB, four fifths are the page faults of fresh memory. So the
// server's copier prepares the next slabs while nobody waits (ram_ahead): it faults the memory in, a MB at a time and without the driver, then registers it, 2 to 7 ms a slab and card. A request that needs more
// than that (a prompt of a million tokens) gets it here, with RAM_FAULT threads for the page faults.
bool Engine::Impl::slab_reg(int r) {      // the card's next slab, under pin_mu; false: the host cannot pin it
    const int a = (int)regs[r].size() * RAM_SLAB, n = std::min(npages, a + RAM_SLAB) - a;
    char* p = hkv[r] + (u64)a * c[r].kpb;
    if (const cudaError_t e = cudaHostRegister(p, ((u64)n * c[r].kpb + 4095) / 4096 * 4096, cudaHostRegisterMapped | cudaHostRegisterPortable); e != cudaSuccess) {
        cudaGetLastError();
        fprintf(stderr, "mistral5: K/V in host RAM: cannot pin %.2f GB more (%s, MemAvailable %.1f GB): no room for more rows now\n", n * host_page() / 1e9, cudaGetErrorString(e), qe_hostmem::available(true) / 1e9);
        return false;
    }
    void* d = nullptr;
    CU(cudaHostGetDevicePointer(&d, p, 0));
    MCHECK(d == p, "card %d: registered host memory has another address on the card", r);
    regs[r].push_back(p), slab_in[r] = 0;
    return true;
}
void Engine::Impl::slabs_done(const char* how, double ms) {   // pages below `pinned`: registered on every card
    size_t n = regs[0].size();
    for (int r = 0; r < ng; r++) n = std::min(n, regs[r].size());
    const int now = std::min(npages, (int)n * RAM_SLAB);
    if (now != pinned) fprintf(stderr, "mistral5: K/V in host RAM: pages %d -> %d pinned (%.2f GB)%s, %.0f ms\n", pinned, now, (double)now * host_page() / 1e9, how, ms);
    pinned = now;
}
bool Engine::Impl::ram_pin(int top) {   // false: the host has no memory to pin (nothing changes; the caller treats it as a full pool)
    if (!cfg.kv_ram) return true;
    std::lock_guard<std::mutex> l(pin_mu);
    const int want = std::min(npages, (top + RAM_SLAB) / RAM_SLAB * RAM_SLAB);
    if (want <= pinned) return true;
    const auto t0 = std::chrono::steady_clock::now();
    const size_t had = (pinned + RAM_SLAB - 1) / RAM_SLAB, slabs = (want + RAM_SLAB - 1) / RAM_SLAB;
    std::vector<std::pair<char*, size_t>> v;               // fresh memory, in pieces
    for (int r = 0; r < ng; r++) {
        const u64 to = (u64)want * c[r].kpb;
        for (u64 a = ((u64)regs[r].size() * RAM_SLAB * c[r].kpb + slab_in[r]) / 4096 * 4096; a < to; a += RAM_PIECE) v.push_back({hkv[r] + a, (size_t)((std::min<u64>(RAM_PIECE, to - a) + 4095) / 4096 * 4096)});
    }
    std::atomic<size_t> at{0};
    if (!v.empty()) par(std::min<int>(RAM_FAULT, (int)v.size()), [&](int) { for (size_t i; (i = at++) < v.size();) fault_in(v[i].first, v[i].second); });
    for (int r = 0; r < ng; r++) while (regs[r].size() < slabs) if (!slab_reg(r)) {
        for (auto& g : regs) while (g.size() > had) cudaHostUnregister(g.back()), g.pop_back();
        for (int g = 0; g < ng; g++) slab_in[g] = 0;
        ram_drop(pinned, want);
        return false;
    }
    slabs_done(pinned ? ", a request waited" : "", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    return true;
}
void Engine::Impl::ram_drop(int from, int to) {            // the memory of pages [from, to) back to the system
    for (int r = 0; r < ng; r++) {
        const u64 a = ((u64)from * c[r].kpb + 4095) / 4096 * 4096, b = ((u64)to * c[r].kpb) / 4096 * 4096;
        if (b > a) madvise(hkv[r] + a, b - a, MADV_DONTNEED);
    }
}
// A piece of the work for the slabs up to that of page `top`, on the copier's thread. 0: nothing to do, or the host is short of memory; 1: a piece is done; 2: a slab is ready to be registered: again with
// `pin`, behind the driver gate (drv_gate.h: a step whose launches wait for a registration keeps the other cards waiting)
int Engine::Impl::ram_ahead(int top, bool pin) {
    if (!cfg.kv_ram || top < 0) return 0;
    std::lock_guard<std::mutex> l(pin_mu);
    const int want = std::min(npages, (top + RAM_SLAB) / RAM_SLAB * RAM_SLAB);
    if (want <= pinned) return 0;
    int r = 0;
    for (int g = 1; g < ng; g++) if (regs[g].size() < regs[r].size()) r = g;
    const int a = (int)regs[r].size() * RAM_SLAB;
    const u64 len = (u64)(std::min(npages, a + RAM_SLAB) - a) * c[r].kpb;
    const auto now = std::chrono::steady_clock::now();
    if (now < ahead_at) return 0;
    if (qe_hostmem::headroom() < 4 * (size_t)(RAM_SLAB * host_page())) return 0;
    if (slab_in[r] < len) {
        const size_t n = (size_t)std::min<u64>(RAM_PIECE, len - slab_in[r]);
        fault_in(hkv[r] + (u64)a * c[r].kpb + slab_in[r], (n + 4095) / 4096 * 4096), slab_in[r] += n;
        return 1;
    }
    if (!pin) return 2;
    if (!slab_reg(r)) { ahead_at = now + std::chrono::seconds(60); return 0; }   // (a request tries for itself)
    slabs_done(" ahead", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - now).count());
    return 1;
}
// The host rows above the slab of page `top` back to the system: unregistered, their memory dropped (MADV_DONTNEED; zeros when touched again). Only for pages that no
// conversation and no copy holds, with no pass in flight (the caller: an idle server, Handle::idle_unpin on the worker). ram_pin pins them again as the pool fills.
int Engine::Impl::ram_unpin(int top) {
#ifdef _WIN32
    return 0;                                              // (one cudaHostAlloc piece per card, pool_init)
#endif
    if (!cfg.kv_ram) return 0;
    std::lock_guard<std::mutex> l(pin_mu);
    const int keep = std::min(npages, (top + RAM_SLAB) / RAM_SLAB * RAM_SLAB);
    size_t most = 0;
    for (const auto& v : regs) most = std::max(most, v.size());
    if (keep >= pinned && (int)most * RAM_SLAB <= keep) return 0;
    sync_all();
    const size_t slabs = (keep + RAM_SLAB - 1) / RAM_SLAB;
    for (int r = 0; r < ng; r++) {
        while (regs[r].size() > slabs) cudaHostUnregister(regs[r].back()), regs[r].pop_back();
        slab_in[r] = 0;
    }
    ram_drop(keep, std::min(npages, (int)(most + 1) * RAM_SLAB));   // with the slabs that were only prepared
    fprintf(stderr, "mistral5: K/V in host RAM: idle, pages %d -> %d pinned (%.2f GB given back)\n", pinned, keep, (double)(pinned - keep) * host_page() / 1e9);
    const int n = pinned - keep;
    pinned = keep;
    return n;
}
void Engine::Impl::set_pages(int s) {
    std::vector<int> t(pages[s]);
    MCHECK((int)t.size() <= c[0].np, "%zu pages for a context of %d tokens", t.size(), cfg.ctx);
    t.resize(c[0].np, 0);
    for (Card& k : c) {
        k.use();
        CU(cudaMemcpyAsync(k.pgt + (size_t)s * k.np, t.data(), t.size() * 4, cudaMemcpyHostToDevice, k.s));
        for (int g = 0; g < sh.SPG; g++) CU(cudaMemcpyAsync((char*)k.ctl + ctl_st(g, s), &spages[s][g], 4, cudaMemcpyHostToDevice, k.s));
    }
}
std::vector<char> Engine::Impl::rows(const Card& k, const Layer& l, int seq, int n, bool index) {
    const u64 b = index ? k.ixb() : k.kvb(), pr = k.pr();
    if (index) n = (n + 3) / 4 * 4;
    std::vector<char> x(n * b);
    c[k.r].use();
    for (u64 i = 0; i * pr < (u64)n; i++) CU(cudaMemcpy(x.data() + i * pr * b, index ? l.ik + pages[seq][i] * k.pb : l.kv + pages[seq][i] * k.kpb, std::min((u64)n - i * pr, pr) * b, cudaMemcpyDefault));
    return x;
}

// ---- pages lent to the vision encoder (capi.cpp qe_vram_lend): the chunks of a card's pool that lie wholly in lent pages go back to the driver, so that another allocator of the
// process (PyTorch) finds the memory; nothing on the cards reads a page that is not in a sequence's table. Called between two jobs of the worker.
size_t Engine::page_bytes(int card) const { return m->c[card].pb; }
size_t Engine::pool_chunk() const { return m->vr[0].chunk; }
size_t Engine::unmap_pages(int card, const std::vector<int>& lent) {
    const int ng = m->ng;
    Impl& e = *m;
    e.alive();
    MCHECK(card >= 0 && card < ng, "card %d", card);
    qe_vmm::Range& v = e.vr[card];
    const u64 pb = e.c[card].pb, C = v.chunk;
    std::vector<int> p(lent);
    std::sort(p.begin(), p.end());
    e.c[card].use();
    CU(cudaStreamSynchronize(e.c[card].s));               // (free pages: no step reads them; a copy back that gave a page may still have been in flight)
    size_t freed = 0;
    for (size_t i = 0; i < p.size();) {
        size_t j = i + 1;
        while (j < p.size() && p[j] == p[j - 1] + 1) j++;
        for (size_t q = i; q < j; q++) MCHECK(e.page_ok(p[q]), "lent page %d of %d", p[q], e.npages);   // (with sr > 1 pages 1 .. sr - 1 are free pages too)
        const u64 a = ((u64)p[i] * pb + C - 1) / C, b = (u64)(p[j - 1] + 1) * pb / C;   // chunks wholly inside the run
        if (b > a) freed += v.release_chunks(a, b);
        i = j;
    }
    return freed;
}
bool Engine::remap_pages(int card) {
    const int ng = m->ng;
    Impl& e = *m;
    e.alive();
    MCHECK(card >= 0 && card < ng, "card %d", card);
    e.c[card].use();
    return e.vr[card].map_chunks(0, e.vr[card].ch.size(), e.c[card].s, nullptr, e.link.p2p);   // (the released ones only, zeroed; false: the driver has not got the memory now)
}
long long Engine::free_bytes(int card) const {
    size_t f = 0, t = 0;
    m->c[card].use();
    CU(qe_mem_info(&f, &t));
    return (long long)f;
}
// ---- image rows (kernels/img_rows.cuh): rows [base, base + n) of the table, bf16 [n][H] from host memory; the table grows by doubling (the cards finish their work with the old one first)
void Engine::image_rows(int base, const void* rows, int n) {
    Impl& e = *m;
    e.alive();
    MCHECK(base >= 0 && n >= 0 && rows, "image rows %d..%d", base, base + n);
    if ((size_t)(base + n) > e.img_cap) {
        e.sync_all();
        qe_img::grow(e.img, e.img_cap, base + n, base, H, 0, [&](::bf16* t) {
            const bf16* d = (const bf16*)t;
            for (Card& k : e.c) { k.use(); e.symbols(d, nullptr); }
        });
    }
    memcpy(e.img + (size_t)base * H, rows, (size_t)n * H * 2);
}
bool Engine::Impl::tok_ok(int t) const { return (t >= 0 && t < VOCAB) || (t >= kImgToken && (size_t)(t - kImgToken) < img_cap); }

int Engine::pool_pages() const { return m->npages; }
int Engine::state_span() const { return m->sr; }
const KvEnds& Engine::pool_ends() const { return m->ends; }
const KvMap& Engine::split_map() const { return m->km; }
bool Engine::host_room(const PageSet& p) { int t = 0; for (int x : p.kv) t = std::max(t, x); return m->ram_pin(t); }
int Engine::host_unpin(int top) { return m->ram_unpin(std::max(top, RAM_START - 1)); }
int Engine::host_ahead(int top, bool pin) { return m->ram_ahead(top, pin); }
const std::string& Engine::ram_line() const { return m->ram_line; }
void Engine::give(int seq, const PageSet& p) {
    Impl& e = *m;
    e.alive();
    MCHECK(seq >= 0 && seq < e.cfg.seqs && e.cfg.pool, "pages for sequence %d of %d, Config::pool %d", seq, e.cfg.seqs, e.cfg.pool);
    int top = 0;
    for (int x : p.kv) { MCHECK(e.page_ok(x), "page %d of %d", x, e.npages); top = std::max(top, x); }
    if (p.on && e.ends) for (int q : p.st) MCHECK(q >= 0 && q < e.ends.nst - 1 && top < e.ends.below(q), "state page %d of %d beside page %d", q, e.ends.nst, top);
    else if (p.on) for (int q : p.st) MCHECK(q > 1 && (q + 1) * e.sr <= e.npages, "state page %d of %d", q, e.npages / e.sr);
    // Host rows are registered before a step reads them. Pages new to the sequence leave the row caches; those that it kept between two turns (PageSet::same) stay there [m5-warm-cache]. A cached row is
    // right as long as its host row is: whoever writes that takes the row out of the map (KvPut, k_pf_kv, move() back), a page has its host rows for good, and only pages that nobody holds lose theirs (ram_unpin)
    if (e.cfg.kv_ram) {
        MCHECK(e.ram_pin(top), "pages %d and below: no host memory pinned for their K/V rows (host_room() first)", top);
        const std::set<int> had(e.pages[seq].begin(), e.pages[seq].end());
        for (size_t i = 0; i < p.kv.size(); i++) if (const int x = p.kv[i]; (int)i >= p.same && !had.count(x)) for (Card& k : e.c) { const u64 n = k.kpb / k.kvb(); k.use(); CU(cudaMemsetAsync(e.kmap[k.r] + (u64)x * n, 0xff, n * 4, k.s)); }
    }
    static const bool check = getenv("M5_TEST_CACHED");    // test only: 1: every cached row of the pages that stayed is compared with its host row
    if (check && e.cfg.kv_ram && p.same) e.check_cached(p);
    e.pages[seq] = p.kv;
    if (p.on) e.spages[seq] = p.st; else e.spages[seq] = e.spare();
    e.set_pages(seq);
}

// ---- copies between pages and host memory
// In host memory a page of K/V looks as on the cards, card after card. A page of a state is the states of its layers, then of the ring only the three rows that the next token's conv reads.
struct Engine::Mark {
    cudaEvent_t ev[MAXCARDS] = {};
    ~Mark() { for (int r = 0; r < MAXCARDS; r++) if (ev[r]) use_rank(r), cudaEventDestroy(ev[r]); }
};
constexpr int RKEEP = 3;
constexpr u64 rrow(const Shape& s) { return s.NCONV * 4; }   // bytes of a row of the ring
constexpr u64 spiece(const Shape& s) { return s.SLY * (s.SBYTES + RKEEP * rrow(s)); }   // of a page of a state in host memory, of a card
std::shared_ptr<Engine::Mark> Engine::mark() {
    auto k = std::make_shared<Mark>();
    for (Card& c : m->c) { c.use(); CU(cudaEventCreateWithFlags(&k->ev[c.r], cudaEventDisableTiming)); CU(cudaEventRecord(k->ev[c.r], c.s)); }
    return k;
}
size_t Engine::kv_bytes() const { const Card& k = m->c[m->ng - 1]; return k.pbo + k.pbf; }
size_t Engine::cold_bytes() const { size_t b = 0; for (u64 x : m->coldb) b += x; return b; }
size_t Engine::state_bytes() const { return m->ng * m->sh.SPG * spiece(m->sh); }
void Engine::snapshot(int seq, const StPages& to) {
    const Shape& sh = m->sh;
    Impl& e = *m;
    for (Card& k : e.c) {
        k.use();
        for (int g = 0; g < sh.SPG; g++) CU(cudaMemcpyAsync(k.spool + to[g] * k.sb, k.spool + e.spages[seq][g] * k.sb, sh.SLY * (sh.SBYTES + sh.RBYTES), cudaMemcpyDeviceToDevice, k.s));
    }
}
// Big host copies past the caches: a plain copy reads every line of the target before it writes it, and the memory is the bound (332K tokens back on 3 cards: 51 ms, so 33 ms, with a second thread per
// card 27 ms, more threads add nothing)
static void copy_past(char* d, const char* s, size_t n) {
#if defined(__SSE2__) || defined(_M_X64)
    const size_t h = std::min(n, (size_t)(-(intptr_t)d & 15));
    memcpy(d, s, h), d += h, s += h, n -= h;
    for (; n >= 64; n -= 64, d += 64, s += 64) {
        const __m128i a = _mm_loadu_si128((const __m128i*)s), b = _mm_loadu_si128((const __m128i*)(s + 16)), c = _mm_loadu_si128((const __m128i*)(s + 32)), e = _mm_loadu_si128((const __m128i*)(s + 48));
        _mm_stream_si128((__m128i*)d, a), _mm_stream_si128((__m128i*)(d + 16), b), _mm_stream_si128((__m128i*)(d + 32), c), _mm_stream_si128((__m128i*)(d + 48), e);
    }
    _mm_sfence();
#endif
    memcpy(d, s, n);
}
void Engine::move(const std::vector<Move>& v, bool out, const Mark* after) {
    const Shape& sh = m->sh; const int ng = m->ng;
    Impl& e = *m;
    par(ng, [&](int r) {
        Card& k = e.c[r];
        k.use();
        if (!e.xs[r]) {
            CU(cudaStreamCreate(&e.xs[r]));
            for (char*& p : e.stage[r]) CU(cudaHostAlloc((void**)&p, std::max(k.pbf, spiece(sh)), cudaHostAllocDefault));
        }
        cudaStream_t s = e.xs[r];
        struct Ev {
            cudaEvent_t v;
            Ev() { CU(cudaEventCreateWithFlags(&v, cudaEventDisableTiming)); }
            ~Ev() { cudaEventDestroy(v); }
        } ev[2];
        auto wait = [&](cudaEvent_t x) {
            for (cudaError_t q; (q = cudaEventQuery(x)) != cudaSuccess;) { CU(q == cudaErrorNotReady ? cudaSuccess : q); std::this_thread::sleep_for(std::chrono::microseconds(20)); }
        };
        if (after) wait(after->ev[r]);
        const u64 pr = k.pr(), kb = k.kvb(), ib = k.ixb(), rb = kb + ib, nl = k.pbf / (pr * rb);
        // the pieces of a move: {offset on the card, in host memory, width, rows of it, pitch on the card, in host memory}. Host copies keep today's page form in both modes; with
        // K/V in host memory only the index rows are on the card, the K/V rows go between the host arrays and the copy by memcpy (kvh)
        auto pieces = [&](const Move& x, const auto& f) {
            if (x.rows) {
                const u64 h = k.held(x.rows);
                if (k.ram) { if (h) f(0, pr * kb, (h + 3) / 4 * 4 * ib, nl, pr * ib, pr * rb); }
                else if (h == pr) f(0, 0, k.pb, 1, k.pb, k.pb);
                else if (h) f(0, 0, h * kb, nl, pr * rb, pr * rb), f(pr * kb, pr * kb, (h + 3) / 4 * 4 * k.ixb(), nl, pr * rb, pr * rb);
            } else {
                f(0, 0, sh.SBYTES, sh.SLY, sh.SBYTES + sh.RBYTES, sh.SBYTES);
                for (int i = 0; i < RKEEP; i++) f(sh.SBYTES + ((x.pos - 1 - i) & (HRING - 1)) * rrow(sh), sh.SLY * sh.SBYTES + i * sh.SLY * rrow(sh), rrow(sh), sh.SLY, sh.SBYTES + sh.RBYTES, rrow(sh));
            }
        };
        auto host = [&](const Move& x) { return x.host + (x.rows ? k.pbo : r * spiece(sh)); };
        auto kvh = [&](const Move& x) {
            if (!k.ram || !x.rows) return;
            const u64 h = k.held(x.rows);
            char *a = host(x), *b = e.hkv[r] + (u64)x.page * k.kpb;
            for (u64 i = 0; i < nl; i++) if (out) copy_past(a + i * pr * rb, b + i * pr * kb, h * kb); else copy_past(b + i * pr * kb, a + i * pr * rb, h * kb);
        };
        auto cpu = [&](const Move& x, char* st) { char* h = host(x); pieces(x, [&](u64, u64 o, u64 w, u64 n, u64, u64 p) { for (u64 i = 0; i < n; i++) if (out) memcpy(h + o + i * p, st + o + i * p, w); else memcpy(st + o + i * p, h + o + i * p, w); }); };
        auto gpu = [&](const Move& x, char* st) {
            pieces(x, [&](u64 c, u64 o, u64 w, u64 n, u64 q, u64 p) {
                char* d = (x.rows ? k.pool + x.page * k.pb : k.spool + x.page * k.sb) + c;
                if (out) CU(cudaMemcpy2DAsync(st + o, p, d, q, w, n, cudaMemcpyDeviceToHost, s)); else CU(cudaMemcpy2DAsync(d, q, st + o, p, w, n, cudaMemcpyHostToDevice, s));
            });
            if (!out && k.ram && x.rows) CU(cudaMemsetAsync(e.kmap[r] + (u64)x.page * pr * nl, 0xff, pr * nl * 4, s));   // the rows that came in leave the row caches
        };
        const int n = (int)v.size();
        std::atomic<int> nkv{0};                         // K/V rows in host memory: this thread after its index rows, and one more beside it
        auto kvs = [&] { for (int i; (i = nkv++) < n;) kvh(v[i]); };
        std::thread mate;
        struct Join { std::thread& t; ~Join() { if (t.joinable()) t.join(); } } join{mate};
        if (k.ram && n > 1) mate = std::thread(kvs);
        for (int i = 0; i < n + (out ? 1 : 0); i++) {        // two pieces of pinned memory in turn: the card works on one, this thread on the other
            if (out) {
                if (i < n) { gpu(v[i], e.stage[r][i & 1]); CU(cudaEventRecord(ev[i & 1].v, s)); }
                if (i) wait(ev[(i - 1) & 1].v), cpu(v[i - 1], e.stage[r][(i - 1) & 1]);
            } else {
                if (i > 1) wait(ev[i & 1].v);
                cpu(v[i], e.stage[r][i & 1]), gpu(v[i], e.stage[r][i & 1]);
                CU(cudaEventRecord(ev[i & 1].v, s));
            }
        }
        kvs();
        if (!out && n) wait(ev[(n - 1) & 1].v);
    });
}
