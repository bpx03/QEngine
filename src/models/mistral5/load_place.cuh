// The routed experts by place: the loader's part (moe_place.h, kernels/moe_tab.cuh). Piece of engine.cu, behind load.cuh. Only builds with XTAB get here.
// A card has one address range of places of xpb bytes: slots (VRAM) first, homes (pinned host memory that the card reads where it lies) behind them from a chunk boundary on.
// Every half is packed once (64 experts of a layer side by side in a scratch on the card, as load_experts packs them) and copied from there to its place, or to its slot and its home.
// How many slots, and which halves get them: one card: what the card has free after everything else, less M5_COLD_KEEP_GB and the kept reserve, filled by the heat list of
// moe_heat.h (whole experts, the most routed of every layer first; the MTP layer's in the order of their ids); the last M5_XCOPY slots keep their home (they can be given back at
// once). Test builds (-DM5_XTAB): all halves in slots but M5_XTAB_HOME of them, in a shuffled order (M5_XTAB_SEED, 0: in order), so that a place tells nothing.
constexpr double GIBF = 1073741824.;
constexpr int XCOPY_DEF = 960, XSPARE_DEF = 128;          // slots that keep a home (1.5 GiB: the largest image and a usual program); spare homes
// the order in which the halves get slots. nl layers, the last one the MTP layer's if mtp
static std::vector<int> xtab_order(int nl, bool mtp, unsigned seed, bool shuffle) {
    std::vector<int> o;
    for (int rank = 0; rank < NEXP; rank++) for (int i = 0; i < nl; i++) {
        const bool heat = !(mtp && i == nl - 1) && i < HEAT_LAYERS;
        for (int h = 0; h < 2; h++) o.push_back(xhalf(i, heat ? HEAT[i][rank] : rank, h, NEXP));
    }
    if (shuffle) {
        std::mt19937 g(seed);
        for (int i = (int)o.size() - 1; i > 0; i--) std::swap(o[i], o[g() % (unsigned)(i + 1)]);
    }
    return o;
}
// the map for nl layers and `slots` slots, the same on every card. The homes begin at a chunk boundary of every card's range (2 MiB chunks)
void Engine::Impl::xtab_init(int nl, bool mtp, int slots, int copies, int spare, bool shuffle, unsigned seed) {
    const int n = nl * NEXP * 2;
    slots = std::min(slots, n), copies = std::min(copies, slots);
    int gap = 0;
    for (int r = 0; r < ng; r++) {
        const u64 pb = xplace_bytes(r), ch = 2ull << 20, top = ((u64)slots * pb + ch - 1) / ch * ch;
        gap = std::max(gap, (int)((top + pb - 1) / pb) - slots);
    }
    if (slots == n && !copies && !spare) gap = 0;          // no home at all
    MCHECK(xm.init(n, slots, copies, spare, xtab_order(nl, mtp, seed, shuffle), gap), "the places of the routed experts: %d halves, %d slots, %d copies, %d spare homes do not fit 16-bit numbers", n, slots, copies, spare);
    xlayers = nl;
    // M5_XFREE: so many slots stay free at the start (the coldest of those that keep a home): transit slots for a policy that brings halves in for a while
    int nfree = std::min(env_int("M5_XFREE", 0), xm.count(XS_COPY));   // (the prompts' staging borrows its slots from the exchange when a long chunk begins: Impl::placer_lend)
    const std::vector<int> ord = xtab_order(nl, mtp, seed, shuffle);
    for (int i = n - 1; i >= 0 && nfree > 0; i--) if (xm.slot[ord[i]] >= 0 && xm.drop(ord[i])) nfree--;
    xm.take_changed();
}
static double later_need(const Config& c, int r);           // memory_need.cuh
void Engine::Impl::xtab_load(Stager& sg, const Ckpt& ck, int r, const std::vector<XLater>& v) {
    Card& k = c[r];
    const int Er = sh.ER[r], Eb = Er / 32, nl = (int)v.size(), n = nl * NEXP * 2;
    const u64 PB = xplace_bytes(r);
    const bool mtp = nl && v.back().li < 0;
    int XPACK = 64;                                        // experts packed at once, as load_experts; as many as the staging buffer holds (one card: 32)
    while ((u64)XPACK * (PB + 512) > Stager::CAP) XPACK /= 2;
    bool low = false;
    for (const XLater& x : v) low |= x.low;
#ifdef M5_XTAB
    MCHECK(xm.halves == n, "card %d: %d MoE layers, the map has %d halves", r, nl, xm.halves);
#else
    {   // one card: the slots are what is free now, less what comes later (buffers, graphs, the K/V pool: M5_COLD_KEEP_GB as on two cards, and the kept reserve)
        size_t fr = 0, tot = 0;
        CU(cudaMemGetInfo(&fr, &tot));
        // what comes behind the experts on the card (memory_one.h: buffers of the rows and of a prompt chunk, the pool for the context that was asked for, states, the reserve): the slots are the rest.
        // M5_COLD_KEEP_GB set: that many GiB and the reserve instead, as two cards keep them
        OneAsk ask;
        ask.ctx = cfg.ctx, ask.seqs = cfg.seqs, ask.rows = cfg.rows, ask.chunk = cfg.chunk, ask.cache = cfg.kv_cache, ask.ram = cfg.kv_ram, ask.kvb = kv_row_bytes(cfg.kv_form), ask.gdp8 = cfg.gdp8, ask.mtp = mtp, ask.spare = pool_spare(r, ng), ask.shared = cfg.pool, ask.later = later_need(cfg, r);
        const char* kg = env_str("M5_COLD_KEEP_GB");           // GiB a card keeps free after the experts; unset: one card what the context needs, two cards what context and pool need (about 2), or 4 with M5_KV or M5_COLD set
        double keep = kg && *kg ? atof(kg) * GIBF + pool_spare(r, ng) * GIBF : one_after(ask) * GIBF;
        const double fixed = (low ? (double)nl * NEXP * (Er + LAT) : 0.) + (double)own_room(r) + 2. * XPACK * PB + (4 << 20);
        int slots = (int)std::clamp(((double)fr - keep - fixed) / (double)PB, 0., (double)n) & ~1;   // pairs: an expert's w1 and w2 side by side
        const long long asked = cfg.pool >= 0 || (kg && *kg) ? 0 : cfg.ram_tokens > 0 ? cfg.ram_tokens : cfg.ram_gib > 0 ? (long long)(cfg.ram_gib * GIBF / one_host_row(ask.kvb)) : 0;   // M5_KV_RAM_TOKENS: the pool's room comes first
        if (ask.tokens = asked; asked > 0 && one_more(ask, asked) > 0) {
            const int all = slots;
            const double host = pins.room - pins.taken - (double)(n - all + XSPARE_DEF) * PB - (double)VOCAB * H * 2 - (cfg.kv_ram ? (double)cfg.ctx * one_host_row(ask.kvb) : 0.) - (ONE_HOST_FREE + 0.0625) * GIBF;
            ask.tokens = one_grant(ask, all, host / GIBF), keep = one_after(ask) * GIBF;
            slots = std::min(all, (int)std::clamp(((double)fr - keep - fixed) / (double)PB, 0., (double)n) & ~1);
            fprintf(stderr, "mistral5: one card: a K/V pool of %lld tokens was asked for (M5_KV_RAM_TOKENS)%s: %.2f GiB of the card more for its rows, %d slots for halves of routed experts fewer (%d instead of %d, about %.0f %% of the experts instead of %.0f %%)\n", asked,
                    ask.tokens < asked ? (", " + std::to_string(ask.tokens) + " are kept room for, as the experts need the rest of the card and of the host RAM").c_str() : "", one_more(ask, ask.tokens), all - slots, slots, all, 100. * slots / n, 100. * all / n);
        }
        fprintf(stderr, "mistral5: one card: %.2f GiB free behind the other tensors; %.2f GiB are kept for what follows (context %d, %d conversations%s, K/V rows %s, steps of %d rows, prompt chunks of %d, %.2f GiB reserve): %d slots for halves of routed experts\n",
                fr / GIBF, keep / GIBF, cfg.ctx, cfg.seqs, cfg.pool ? " on one pool" : " with a context each", cfg.kv_ram ? "in host RAM" : "on the card", cfg.rows, cfg.chunk, pool_spare(r, ng), slots);
        if (const int s = env_int("M5_XSLOTS", -1); s >= 0) slots = std::min(s, n) & ~1;   // test: so many slots (in pairs: an odd number would split an expert)
        // Slots that keep a home (M5_XCOPY): the exchange takes its victims among them and the staging its free slots, and they can be given back at once. As many as the host has room
        // for behind what a start pins anyway (the homes of every half in no slot, the embeddings, the K/V rows of the context, 4 GiB that stay free); at least XCOPY_DEF
        int copies = env_int("M5_XCOPY", -1);
        if (copies < 0 && !env_int("M5_SWAP", SWAP_DEF)) copies = std::min(XCOPY_DEF, slots);   // (without the exchange: the slots that can be given back at once, as before)
        int spare = env_int("M5_XSPARE", XSPARE_DEF);
        if (copies < 0) {
            const double must = (double)(n - slots + XSPARE_DEF) * PB + (double)VOCAB * H * 2 + (cfg.kv_ram ? std::max((double)cfg.ctx * (cfg.pool ? 1 : cfg.seqs), (double)ask.tokens) * one_host_row(ask.kvb) : 0.) + (ONE_HOST_FREE + 0.0625) * GIBF;
            const double room = (pins.room - pins.taken - must) / (double)PB;   // places that the host has room for beyond what must be pinned
            // (review M4) a host with little memory keeps no home that it does not need (and no spare ones): what loads may run
            copies = (int)std::clamp(room, room < XCOPY_DEF ? 0. : (double)std::min(XCOPY_DEF, slots), (double)slots);
            if (room < 0 && !env_str("M5_XSPARE")) spare = 0;
            fprintf(stderr, "mistral5: one card: %d of the %d slots keep a home in host RAM (the exchange of experts takes its victims among them; %.1f GiB more pinned; the host had room for %.1f GiB at the start; M5_XCOPY)\n",
                    copies & ~1, slots, (copies & ~1) * (double)PB / GIBF, pins.room / GIBF);
        }
        xtab_init(nl, mtp, slots, std::min(copies, slots) & ~1, spare, false, 0);
    }
#endif
    // the range: slots in VRAM, homes in host memory
    const int P = xm.places();
    int s1 = 0, h0 = P;                                    // slots end, homes begin
    for (int p = 0; p < P; p++) { if (xm.kind[p] == XK_SLOT) s1 = p + 1; if (xm.kind[p] == XK_HOME) h0 = std::min(h0, p); }
    qe_vmm::Range& g = xpr[r];
    MCHECK(qe_vmm::supported(dev_of(r)) && g.reserve(dev_of(r), (u64)P * PB, 2u << 20, "mistral5 expert places"), "card %d: cannot reserve the address range of the routed experts (%d places)", r, P);
    const u64 ch = g.chunk, nc = ((u64)P * PB + ch - 1) / ch, cs = ((u64)s1 * PB + ch - 1) / ch, chh = (u64)h0 * PB / ch;
    MCHECK(h0 == P || chh >= cs, "card %d: the homes begin inside a chunk of the slots", r);
    MCHECK(g.map_chunks(0, cs, k.s, nullptr, false), "card %d: no VRAM for %d slots of the routed experts (%.2f GiB)", r, s1, cs * ch / GIBF);
    k.used += cs * ch;
    if (h0 < P) {
        CUdevice cd; int numa = 0;
        if (cuDeviceGet(&cd, dev_of(r)) != CUDA_SUCCESS || cuDeviceGetAttribute(&numa, CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID, cd) != CUDA_SUCCESS || numa < 0) numa = 0;
        MCHECK(qe_vmm::supported_host(dev_of(r)), "card %d: experts in host memory need host-located VMM (CU_DEVICE_ATTRIBUTE_HOST_NUMA_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED)", r);
        const double hb = (double)(nc - chh) * ch;
        // (review M4) too little host memory by the count is a warning, not a refusal: what loads may run. If the memory is really not there the mapping below fails and says so
        if (!pins.take(hb, ONE_HOST_FREE * GIBF)) {
            fprintf(stderr, "mistral5: WARNING card %d: %d homes of routed experts need %.1f GiB of pinned host memory and %.0f GiB should stay free behind them; the host has room for %.1f GiB "
                    "(MemAvailable %.1f GiB now): starting all the same; the system may swap or end the process. One card of 24 GB wants a machine with about 64 GB of RAM, a smaller card more\n",
                    r, P - h0, hb / GIBF, ONE_HOST_FREE, pins.room / GIBF, qe_hostmem::available() / GIBF);
            pins.take(hb, -1e18);
        }
        MCHECK(g.map_chunks(chh, nc, k.s, nullptr, false, numa), "card %d: no host memory (NUMA node %d) for %d homes of routed experts", r, numa, P - h0);
        // the processor lane reads the homes where they lie. Asked for only where its vector forms run (M5_LANE=2: with the scalar form too, for tests); then every chunk is probed through the
        // kernel (home_readable: a page the host cannot read comes back as an error, not as a fault), and two homes are compared with a copy at the load's end
        if (lane_wanted() || lane_step_wanted()) {
            if (lane::form_best() == lane::SCALAR && env_int("M5_LANE", LANE_DEF) < 2) fprintf(stderr, "mistral5: card %d: M5_LANE: only the scalar form of the processor lane runs here (no AVX2 with FMA, or not built with GCC): the lane stays off\n", r);
            else {
                xhost[r] = g.host_access(chh, nc, numa);
                for (u64 i = chh; i < nc && xhost[r]; i++) xhost[r] = home_readable(g.base + i * ch);
            }
        }
        coldb[r] = (u64)hb;
    }
    xpb[r] = PB;
    if (r == 0 && !xrec) {
        const size_t b = (size_t)XREC * nl * cfg.rows * ISS * 4;
        CU(cudaHostAlloc((void**)&xrec, b, cudaHostAllocPortable | cudaHostAllocMapped));
        memset(xrec, 0, b);
        CU(cudaHostAlloc((void**)&xun, (size_t)nl * XUN * 4, cudaHostAllocPortable | cudaHostAllocMapped));
        memset(xun, 0, (size_t)nl * XUN * 4);
        if (lane_step_wanted()) {                          // the lane of a step: the rows' latents and expert weights for the host (state.cuh)
            CU(cudaHostAlloc((void**)&xlatr, (size_t)nl * cfg.rows * LAT * 2, cudaHostAllocPortable | cudaHostAllocMapped));
            CU(cudaHostAlloc((void**)&xew, (size_t)nl * cfg.rows * TOPK * 4, cudaHostAllocPortable | cudaHostAllocMapped));
            memset(xlatr, 0, (size_t)nl * cfg.rows * LAT * 2), memset(xew, 0, (size_t)nl * cfg.rows * TOPK * 4);
        }
    }
    // the table, [layer][expert][w1, w2]
    xtab[r] = k.mal<unsigned short>((u64)n);
    std::vector<uint16_t> tv = xm.at;
    if (env_int("M5_XALIAS", 0)) {                         // test only, WRONG TEXT: a half at home is read from a slot of another expert of its layer: the time of a step that misses nothing
        for (int i = 0; i < nl; i++) for (int h = 0; h < 2; h++) {
            std::vector<uint16_t> on;
            for (int e = 0; e < NEXP; e++) if (const int x = xhalf(i, e, h, NEXP); xm.slot[x] >= 0) on.push_back((uint16_t)xm.slot[x]);
            for (int e = 0; e < NEXP && !on.empty(); e++) if (const int x = xhalf(i, e, h, NEXP); xm.slot[x] < 0) tv[x] = on[(size_t)(e * 7 + 3) % on.size()];
        }
        fprintf(stderr, "mistral5: M5_XALIAS: halves in host RAM are read from other experts' slots: a timing test, the text is wrong\n");
    }
    CU(cudaMemcpy(xtab[r], tv.data(), (size_t)n * 2, cudaMemcpyHostToDevice));
    char* tmp[2];
    for (char*& t : tmp) CU(cudaMalloc((void**)&t, XPACK * PB));
    unsigned* wide = k.mal<unsigned>(1, true);
    for (int i = 0; i < nl; i++) {
        Layer& l = v[i].li < 0 ? mt[r].L[0] : k.L[v[i].li];
        const std::string& f = v[i].f;
        l.xt = xtab[r] + (size_t)i * NEXP * 2;
        l.ew1.rows = Er, l.ew1.nb = LAT / 32, l.ew2.rows = LAT, l.ew2.nb = Eb;
        for (Mat* m : {&l.ew1, &l.ew2}) m->fmt = F4, m->tc = m == &l.ew2 ? 2 : 1, m->p = g.base;   // for the products an expert is a number: its place
        MCHECK(l.ew1.bytes() == PB && l.ew2.bytes() == PB, "a half of an expert has %llu and %llu bytes, a place %llu", (unsigned long long)l.ew1.bytes(), (unsigned long long)l.ew2.bytes(), (unsigned long long)PB);
        // the INT8 row scales of the prompt's products, per piece of EXH (prefill_gemm8.cuh): lo1 [piece][expert][rows of the piece], lo2 [piece][expert][LAT] over the piece's columns
        if (v[i].low) l.lo1 = k.mal<unsigned char>((u64)NEXP * Er + 4), l.lo2 = k.mal<unsigned char>((u64)sh.EXH * NEXP * LAT);
        for (int e0 = 0; e0 < NEXP; e0 += XPACK) {
            auto T = [&](int e, const char* w, const char* what, long long a, long long b) { return ck.get(f + "experts." + std::to_string(e0 + e) + "." + w + "." + what, "U8", {a, b}).data; };
            std::vector<std::array<const char*, 4>> t(XPACK);
            for (int e = 0; e < XPACK; e++) t[e] = {T(e, "w1", "weight", 4096, 384), T(e, "w1", "weight_scale", 4096, 24), T(e, "w2", "weight", 768, 2048), T(e, "w2", "weight_scale", 768, 128)};
            sg.pack(F4, 1, LAT / 32, Er, XPACK, tmp[0], PB, [&](int e) { return Stager::Src{t[e][0] + (size_t)sh.ER0[r] * 384, 384, 384}; }, [&](int e) { return Stager::Src{t[e][1] + (size_t)sh.ER0[r] * 24, 24, 24}; });
            sg.pack(F4, 2, Eb, LAT, XPACK, tmp[1], PB, [&](int e) { return Stager::Src{t[e][2] + sh.ER0[r] / 2, 2048, (u64)Er / 2}; }, [&](int e) { return Stager::Src{t[e][3] + sh.ER0[r] / 32, 128, (u64)Eb}; });
            for (int e = 0; e < XPACK; e++) for (int h = 0; h < 2; h++) {
                const int x = xhalf(i, e0 + e, h, NEXP);
                const char* src = tmp[h] + (u64)e * PB;
                for (int p : {xm.slot[x], xm.home[x]}) if (p >= 0) CU(cudaMemcpyAsync(g.base + (u64)p * PB, src, PB, cudaMemcpyDeviceToDevice, k.s));
                if (v[i].low) for (int q = 0; q < sh.EXH; q++) {
                    if (h) k_pf_low1<<<(LAT + 255) / 256, 256, 0, k.s>>>(src, F4C, LAT, Eb / sh.EXH, Eb, q * (Eb / sh.EXH), l.lo2 + ((u64)q * NEXP + e0 + e) * LAT, wide);
                    else k_pf_low1<<<(Er / sh.EXH + 255) / 256, 256, 0, k.s>>>(src + (u64)q * (PB / sh.EXH), F4, Er / sh.EXH, LAT / 32, 0, 0, l.lo1 + ((u64)q * NEXP + e0 + e) * (Er / sh.EXH), wide);
                }
            }
            CU(cudaGetLastError());
        }
        if (v[i].low) {
            unsigned w = 0;
            CU(cudaMemsetAsync(l.lo1 + (u64)NEXP * Er, 0, 4, k.s));
            CU(cudaMemcpyAsync(&w, wide, 4, cudaMemcpyDeviceToHost, k.s));
            CU(cudaStreamSynchronize(k.s));
            MCHECK(!w, "%s: %u rows of the experts' w1 have block scales more than 3 bits apart, too far for the fast mode's INT8 products: start this checkpoint in the original mode (M5_GDP=bf16)", f.c_str(), w);
        }
    }
    CU(cudaStreamSynchronize(k.s));
    for (char* t : tmp) CU(cudaFree(t));
    ncold[r] = 0, cold0[r] = NEXP;                         // (the order of the experts means nothing here: nothing of the two-card forms applies)
    if (lane_wanted() || lane_step_wanted()) {             // the first and the last home as the host reads them against what a copy from the card's side brings
        std::vector<char> v(PB);
        for (int p : {h0, P - 1}) if (xhost[r] && p >= h0 && p < P) {
            CU(cudaMemcpy(v.data(), g.base + (u64)p * PB, PB, cudaMemcpyDeviceToHost));
            if (memcmp(v.data(), g.base + (u64)p * PB, PB)) xhost[r] = false;
        }
        if (!xhost[r]) fprintf(stderr, "mistral5: card %d: M5_LANE: the host cannot read the homes of the routed experts where they lie (host access to host-located VMM memory refused or wrong): the processor lane stays off\n", r);
    }
    fprintf(stderr, "mistral5: card %d: routed experts by place: %d halves of %.2f MB in %d layers, %d slots on the card (%.2f GiB; %d sole, %d with a home), %d homes in host RAM (%.2f GiB pinned, %d spare; host RAM still available: %.1f GiB)\n", r, n,
            PB / 1e6, nl, s1, cs * ch / GIBF, xm.count(XS_SOLE), xm.count(XS_COPY), P - h0, coldb[r] / GIBF, (int)xm.spare_home.size(), qe_hostmem::available() / GIBF);
}
// 64 bytes at p can be read by this process, asked of the kernel (a write into a pipe): memory that the driver mapped without access for the host gives EFAULT there, where a load would end the process
bool Engine::Impl::home_readable(const char* p) {
#ifdef _WIN32
    (void)p;
    return false;                                          // (not measured on Windows: the lane stays off there)
#else
    int fd[2];
    if (pipe(fd)) return false;
    char b[64];
    const bool ok = write(fd[1], p, 64) == 64 && read(fd[0], b, 64) == 64;
    close(fd[0]), close(fd[1]);
    return ok;
#endif
}
// The table words of the halves that changed since the last call, to every card, on stream s of each (nullptr: the card's own): the caller has put that stream behind the copies
// that made the new places complete, and puts the writes of the old places behind it
void Engine::Impl::tab_send(cudaStream_t* s) {
    for (int x : xm.take_changed()) for (int r = 0; r < ng; r++) {
        if (!xtab[r]) continue;
        c[r].use();
        CU(cudaMemcpyAsync(xtab[r] + x, &xm.at[x], 2, cudaMemcpyHostToDevice, s ? s[r] : c[r].s));   // (2 bytes of pageable memory: the driver copies them before it returns)
    }
}
