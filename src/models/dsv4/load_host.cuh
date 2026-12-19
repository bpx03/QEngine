// DSV4 engine: create(), part: host tiers (Engram tables, pinned host experts), lanes, graphs, the end of the load. Lines 1549-2411 of load.cuh before the split.
// A piece of the body of create() in load.cuh, included inside the function in a fixed order; not a standalone
// header: it uses create()'s locals (E, o, st, pk, NC, XB, lb, t0, ldtl, can_peer, p2p_fail, hot_conv, ...).
    // ---- host tiers: Engram tables first (pageable), then the pinned experts
    {
        auto t1 = clk::now();
        load_hash(E);
        const Json& ej = pk["engram"];
        E->eg_nvme = ej.has("source") && ej["source"].str == "checkpoint";
        if (E->eg_nvme && E->gm) {   // [dsv4-rel-q6k]: the GGUF's Q6_K tables (load_gguf_model.h opened them)
            for (int li = 0; li < 2; li++) {
                E->egr.fdw[li] = E->gm->eg_fd[li];
                E->egr.offw[li] = E->gm->eg_off[li];
                E->eg[li].nrows = E->gm->eg_rows[li];
            }
            E->egr.q6k = E->eg_q6k = true;
            eg_mirror_open(E);
            E->egr.start(eg_threads());
            DCK(cudaHostAlloc(&E->h_egraw, (size_t)o.chunk * 48 * 264, cudaHostAllocPortable));
            if (E->egr.uring) logf_("engram: Q6_K rows read from the GGUF with O_DIRECT (io_uring: %d threads x %d in flight)\n", E->egr.nur, eg_uqd());
            else logf_("engram: Q6_K rows read from the GGUF with O_DIRECT (%d I/O threads)\n", eg_threads());
        } else if (E->eg_nvme) {
            for (int li = 0; li < 2; li++) {
                int l = li == 0 ? 1 : 14;
                for (int k2 = 0; k2 < 2; k2++) {
                    std::string nm = "layers." + std::to_string(l) + ".engram.embed." + (k2 ? "scale" : "weight");
                    size_t off = 0;
                    std::string path = st.file_of(st.get(nm).data, &off);
                    int fd = open(path.c_str(), O_RDONLY | O_DIRECT);
                    if (fd < 0) {   // review r7 M6: no O_DIRECT here (tmpfs, FUSE): buffered reads (page cache)
                        logf_("warning: O_DIRECT open %s: %s; buffered Engram reads\n", path.c_str(), strerror(errno));
                        fd = open(path.c_str(), O_RDONLY);
                    }
                    DCHECK(fd >= 0, "open %s: %s (the checkpoint is mapped, so this should not happen)", path.c_str(), strerror(errno));
                    (k2 ? E->egr.fds[li] : E->egr.fdw[li]) = fd;
                    (k2 ? E->egr.offs[li] : E->egr.offw[li]) = off;
                }
                E->eg[li].nrows = (size_t)ej["rows"][li].i();
            }
            E->egr.start(eg_threads());
            DCK(cudaHostAlloc(&E->h_egraw, (size_t)o.chunk * 48 * 264, cudaHostAllocPortable));
            if (E->egr.uring)   // (review pf10 L6)
                logf_("engram: lossless FP8 rows read from the checkpoint with O_DIRECT (io_uring: %d threads x %d in flight)\n", E->egr.nur, eg_uqd());
            else logf_("engram: lossless FP8 rows read from the checkpoint with O_DIRECT (%d I/O threads)\n", eg_threads());
        }
        size_t etot = 0;
        for (int li = 0; li < 2 && !E->eg_nvme; li++) {
            EgTable& T = E->eg[li];
            T.bits = (int)ej["bits"].i();
            T.rowbytes = 8 + 32 * T.bits;
            T.nrows = (size_t)ej["rows"][li].i();
            size_t b = T.nrows * T.rowbytes;
            T.base = (uint8_t*)mmap(nullptr, b, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            DCHECK(T.base != MAP_FAILED, "engram alloc %zu", b);
            // no MADV_HUGEPAGE: with most of the RAM pinned, THP compaction made this read 6x slower (965 s)
            read_into(o.packed + "/engram_" + std::to_string(li) + ".bin", T.base, b);
            etot += b;
            T.hot_bits = (int)ej["hot_bits"].i();
            if (T.hot_bits) {
                T.hot_rowbytes = 8 + 32 * T.hot_bits;
                std::string ids = rd_file(o.packed + "/engram_hot_" + std::to_string(li) + ".ids");
                T.hot_ids.resize(ids.size() / 8);
                memcpy(T.hot_ids.data(), ids.data(), ids.size());
                size_t hb = T.hot_ids.size() * T.hot_rowbytes;
                T.hot = (uint8_t*)malloc(hb);
                read_into(o.packed + "/engram_hot_" + std::to_string(li) + ".bin", T.hot, hb);
                etot += hb + ids.size();
            }
        }
        logf_("engram tables: %.2f GiB in %.1f s\n", etot / 1073741824.0, ms_since(t1) / 1e3);
        t1 = clk::now();
        size_t tot = 0;
        // RAM plan (review r4 M5): needed = host experts not resident + checkpoint copies (demoted / degraded);
        // optional = the pack copies of resident pool experts. Over the budget: the best-ranked pool residents lose
        // their copy and stay static.
        auto isck = [](const Layer& W, int e) { return !W.ck.empty() && W.ck[e]; };
        // review r16 M1: in an M23 pack the experts the pool will start with (top ranks per layer) get their own host
        // copies, which the RAM plan may leave out up front (the expert then stays static in its slot) and the memory guard
        // can drop later; the other host experts live in per-layer arenas
        const bool m23pool = E->pfmt == XF_M23 && !E->dyn_fp4 && o.dyn;
        if (m23pool)
            for (int l = 0; l < NL; l++) {
                Layer& W = E->L[l];
                W.inpool.assign(NE, 0);
                W.own.assign(NE, 0);
                std::vector<int> ord;
                for (int e = 0; e < NE; e++)
                    if (W.hfmt[e] >= 0 && W.h_slot[e] < 0 && W.h_dslot[e] < 0) ord.push_back(e);
                std::sort(ord.begin(), ord.end(), [&](int a, int b) { return W.rank[a] < W.rank[b]; });
                for (size_t i = 0; i < ord.size() && i < W.dpool.size(); i++) W.inpool[ord[i]] = 1;
            }
        auto pooled = [&](const Layer& W, int e) { return (E->dyn_fp4 || m23pool) && !W.inpool.empty() && W.inpool[e]; };
        {
            // review r6 M5: the budget was taken before the Engram tables were read into RAM, and the admission
            // bounce buffers are pinned beside the experts: both come off it here
            const double fixed = (double)etot + (E->dyn_fp4 ? (double)NC * XJ_PER_CARD * XJ_BYTES : 0.0) +   // r7 L11
                                 (E->m23conv ? m23_conv_bytes() : 0.0) +   // review r16 L6
                                 // no P2P with more than 3 cards: the prefill result rows of every card (moe_prefill hrows)
                                 (E->hostx && NC > 3 ? (double)NC * 2 * std::max(o.chunk, MAXR) * D * 4 : 0.0);
            double budget = E->hbudget - fixed;
            double need = 0, opt = 0;
            std::vector<std::pair<int, int>> optl;   // (rank, l * NE + e)
            for (int l = 0; l < NL; l++) {
                Layer& W = E->L[l];
                for (int e = 0; e < NE; e++) {
                    if (W.h_dslot[e] >= 0) continue;   // R8: cb3 band resident, no host copy needed
                    if (m23pool && pooled(W, e)) {   // review r16 M1
                        opt += expert_bytes((XFmt)W.hfmt[e]);
                        optl.push_back({W.rank[e], l * NE + e});
                        continue;
                    }
                    if (isck(W, e) || (W.hfmt[e] < 0 && W.h_slot[e] < 0)) need += XB;
                    else if (W.hfmt[e] >= 0 && W.h_slot[e] < 0) need += expert_bytes((XFmt)W.hfmt[e]);
                    else if (W.hfmt[e] >= 0 && pooled(W, e)) {
                        opt += expert_bytes((XFmt)W.hfmt[e]);
                        optl.push_back({W.rank[e], l * NE + e});
                    }
                }
            }
            int ndrop = 0;
            E->nocopy.assign((size_t)NL * NE, 0);
            if (E->gm && need + opt > budget) {   // [dsv4-rel-ram]: GGUF: experts without a host copy run from the file
                // first the hottest part of the pool's seed set (top ranks per layer: they start in VRAM and stay
                // there, static), then the rarest by rank; an expert without a copy is read from the GGUF mapping by
                // the lane and re-packed for admissions. [dsv4-rel-rampin] ❌ (DSV4_RAMPIN < 1: only that top fraction
                // of each layer's seeds goes first): at 0.5 the hit came back (0.74 / 0.77 / 0.72) but ~3,600 experts
                // ran from the mapping in 4 KB faults (33-50K major faults per pass, lane 7-13 GB/s: 18 / 19 / 8 tok/s
                // vs 84 / 66 / 43 at 1). Default 1 (every seed pinned) until the cold tail leaves the fault path
                static const double pinf = std::clamp(getenv("DSV4_RAMPIN") ? atof(getenv("DSV4_RAMPIN")) : 1.0, 0.0, 1.0);   // ram3 ❌ at 0.5: default 1 (ram2)
                std::vector<std::tuple<int, int, int>> cand;   // (class 0 pinned seed / 1 other, -rank, l * NE + e)
                for (int l = 0; l < NL; l++) {
                    Layer& W = E->L[l];
                    std::vector<int> ord;
                    for (int e = 0; e < NE; e++)
                        if (W.hfmt[e] >= 0 && W.h_slot[e] < 0 && W.h_dslot[e] < 0) ord.push_back(e);
                    std::sort(ord.begin(), ord.end(), [&](int x, int y) { return W.rank[x] < W.rank[y]; });
                    const size_t npin = (size_t)(pinf * (double)W.dpool.size() + 0.5);
                    for (size_t i = 0; i < ord.size(); i++)
                        cand.push_back({i < npin ? 0 : 1, i < npin ? 0 : -W.rank[ord[i]], l * NE + ord[i]});
                }
                std::sort(cand.begin(), cand.end());
                // review rel2 M1: the exclusive swap's home ring is reserved before the copies are dropped (it was added
                // after, so the plan ended over budget)
                const bool gsw = E->o.swap && E->psplit && o.dyn && getenv("DSV4_GSWAP") && atoi(getenv("DSV4_GSWAP")) != 0;
                const int NH = std::max(8, atoi(getenv("DSV4_GSWAP_HOMES") ? getenv("DSV4_GSWAP_HOMES") : "48"));
                std::map<size_t, int> nsz;
                for (int l = 0; l < NL; l++) nsz[expert_bytes(pool_fmt(E, l))]++;
                if (gsw)
                    for (auto& [sz, nl] : nsz) need += (double)NH * (double)sz;
                double nat = 0;
                int nseed = 0;
                for (auto& t : cand) {
                    if (need + opt <= budget) break;
                    const int le = std::get<2>(t);
                    const double xb = (double)expert_bytes((XFmt)E->L[le / NE].hfmt[le % NE]);
                    E->nocopy[le] = 1;
                    need -= xb;
                    nat += xb;
                    nseed += std::get<0>(t) == 0;
                    ndrop++;
                }
                // [dsv4-rel-xswap]: exclusive swap: the seeds without a copy stay dynamic (an evicted one goes D2H into a
                // free home), so the RAM saved is the resident set's. 🟡 xs1 (122 GiB hog): 79.61 / 67.55 / 42.45 vs ram2
                // 83.69 / 65.92 / 43.28 tok/s: narrative hit 0.45 -> 0.61 but the lane slower per byte (69 vs 93 GB/s:
                // the rare copy-less tail on the fault path, swap D2H); the home ring ran dry (1,846 swaps, 1,750 back).
                // Opt-in DSV4_GSWAP=1 until the cold tail leaves the fault path
                E->gswap = gsw;
                logf_("host RAM: %d experts (%.2f GiB) without a host copy (%d of them start in VRAM%s): the "
                      "others are read from the GGUF files (page cache) when routed to the CPU lane, re-packed for admissions\n",
                      ndrop, nat / 1073741824.0, nseed, E->gswap ? ", dynamic: exclusive swap" : " and stay there");
                if (E->gswap) {   // a ring of free homes per expert size; each swap takes one, each admitted copy gives one
                    double hb = 0;
                    for (auto& [sz, nl] : nsz)
                        for (int i = 0; i < NH; i++) {
                            int npg = 0;
                            uint8_t* b = host_alloc(sz, &npg);
                            if (npg) { host_free(b); break; }
                            E->ghome[sz].push_back(b);
                            hb += (double)sz;
                        }
                    logf_("exclusive swap: %d free homes per expert size (%zu sizes, %.2f GiB)\n", NH, nsz.size(), hb / 1073741824.0);
                }
            }
            if (need + opt > budget) {
                std::sort(optl.begin(), optl.end());
                int nnt = 0;   // review r13 L1: only non-tail copies can become homes
                for (auto& pr : optl) nnt += !in_tail(E, E->L[pr.second / NE].h_slot[pr.second % NE]);
                // review r20 M1: a static M23 / GGUF pool expert must get a slot outside the borrowable tail (the
                // seeding puts static experts there first): per layer at most as many drops as such slots
                std::vector<int> nsa(NL, 0), ndl(NL, 0);
                if (m23pool)
                    for (int l = 0; l < NL; l++)
                        for (int g : E->L[l].dpool) nsa[l] += !in_gtail(E, g);
                for (auto& pr : optl) {
                    if (need + opt <= budget) break;
                    Layer& W = E->L[pr.second / NE];
                    int e = pr.second % NE;
                    if (in_tail(E, W.h_slot[e])) continue;   // review r9 H1
                    if (E->swap && nnt - ndrop <= 64) break;   // R13: keep >= 64 non-tail copies as the first homes
                    if (m23pool) {   // review r16 M1: seeded from the checkpoint, static in its slot, no host copy
                        if (ndl[pr.second / NE] >= nsa[pr.second / NE]) continue;   // review r20 M1
                        ndl[pr.second / NE]++;
                        E->nocopy[pr.second] = 1;
                        opt -= expert_bytes((XFmt)W.hfmt[e]);
                        ndrop++;
                        continue;
                    }
                    if (E->swap) {   // R13: stays in the pool without a host copy (the swap tier evicts it via D2H)
                        E->nocopy[pr.second] = 1;
                        opt -= expert_bytes((XFmt)W.hfmt[e]);
                        ndrop++;
                        continue;
                    }
                    for (size_t j = 0; j < W.dyn_e.size(); j++)
                        if (W.dyn_e[j] == e) {   // nothing pending at load time: drop the pool entry
                            W.dpool.erase(W.dpool.begin() + j);
                            W.dyn_e.erase(W.dyn_e.begin() + j);
                            W.pend_e.erase(W.pend_e.begin() + j);
                            W.pend_job.erase(W.pend_job.begin() + j);
                            W.pend_t.erase(W.pend_t.begin() + j);
                            if (!W.pend_m.empty()) { W.pend_m.erase(W.pend_m.begin() + j); W.pend_h.erase(W.pend_h.begin() + j); }
                            DCK(cudaEventDestroy(W.pend_ev[j]));
                            W.pend_ev.erase(W.pend_ev.begin() + j);
                            break;
                        }
                    W.inpool[e] = 0;
                    opt -= expert_bytes((XFmt)W.hfmt[e]);
                    ndrop++;
                }
            }
            logf_("host RAM plan: needed %.2f GiB + pool copies %.2f GiB, budget %.2f GiB (after %.2f GiB Engram + bounce)"
                  " (%d pool slots made static)\n", need / 1073741824.0, opt / 1073741824.0, budget / 1073741824.0,
                  fixed / 1073741824.0, ndrop);
            if (need + opt > budget)   // review r6 M6: say how much is missing; the memory guard frees pool copies later
                logf_("warning: host RAM plan is %.2f GiB OVER the budget (pageable fallback; the memory guard drops "
                      "resident pool copies if MemAvailable falls below 8 GiB). Use a smaller pack or free RAM.\n",
                      (need + opt - budget) / 1073741824.0);
            // R13 (OOM incident R13-7: an over-budget DSpark load ran into the kernel OOM killer, which also took the
            // desktop): what is still to be allocated must fit in MemAvailable - DSV4_HOSTGUARD_GIB (default 4) now,
            // else stop the load with the reason instead of allocating pageable memory past it
            double done = 0;   // checkpoint copies already allocated at the slot phase (counted in need)
            for (int l = 0; l < NL; l++)
                for (int e = 0; e < NE; e++)
                    if (isck(E->L[l], e) && E->L[l].hx[e]) done += XB;
            static const double hg = getenv("DSV4_HOSTGUARD_GIB") ? atof(getenv("DSV4_HOSTGUARD_GIB")) : 4.0;
            // DSV4_RAM_RESERVE_GIB: test hook, pretends that much less is available (checks the refusal paths)
            const double rsv = !o.ram_reserve_off && getenv("DSV4_RAM_RESERVE_GIB") ? atof(getenv("DSV4_RAM_RESERVE_GIB")) : 0.0;
            const double G = 1073741824.0, ma = mem_avail_gib();
            // review r13 L2: the up to 32 own swap homes allocated after this check count too
            // R16 [dsv4-gguf-iq] review L4: the GGUF loader's per-thread read buffers (freed after the load) count too
            const double av = ma * G - rsv * G,
                         left = need + opt - done + (E->swap ? 32.0 * XB : 0.0) + (E->gg ? (double)gg_load_scratch(E) : 0.0);
            const bool known = ma >= 0;   // review r13 L3: a reserve above MemAvailable is "negative", not "unknown"
            // an opt-in feature that leaves < 8 GiB free is refused (one line, the load restarts without it), before
            // the bulk of the host experts is allocated
            if (known && o.dspark && left > av - 8.0 * G && o.reload_without_dspark) {
                logf_("DSpark refused: with its drafter the load still needs %.2f GiB of host RAM, MemAvailable is %.2f GiB "
                      "(< 8 GiB would be left): loading again without DSpark\n", left / G, av / G);
                o.reload_without_dspark();
            }
            if (known && left > av - 8.0 * G && left <= av - hg * G)
                logf_("WARNING host RAM: %.2f GiB to load, MemAvailable %.2f GiB: only %.2f GiB will be left (< 8)\n",
                      left / G, av / G, (av - left) / G);
            if (known && left > av - hg * G) {
                fprintf(stderr, "error: host RAM: the load still needs %.2f GiB but MemAvailable is %.2f GiB (guard %.1f GiB)%s. "
                        "Free host RAM or use a smaller pack; stopping before the OOM killer would.\n",
                        left / 1073741824.0, av / 1073741824.0, hg,
                        o.dspark ? " - DSpark's drafter moved experts to host RAM: run without --dspark" : "");
                exit(3);
            }
        }
        // R24 [dsv4-r24-load]: GGUF host copies: the read of a layer overlaps the next layer's pinning (one read in
        // flight; the same bytes to the same places). DSV4_LDSYNC=1: one after the other (as before)
        const bool ld_async = E->gg && !E->m23conv && !(getenv("DSV4_LDSYNC") && atoi(getenv("DSV4_LDSYNC")) != 0);
        std::thread ld_th;
        for (int l = 0; l < NL; l++) {
            Layer& W = E->L[l];
            size_t b = 0;
            // only the experts that are not resident in VRAM (file offsets: all host experts in id order)
            std::vector<std::pair<size_t, size_t>> runs;   // (file offset, bytes) of the needed experts
            size_t foff = 0;
            std::vector<std::pair<int, uint8_t*>> own_todo;   // R16 M23: own copies converted with the layer
            for (int e = 0; e < NE; e++)
                if (W.hfmt[e] >= 0 && !isck(W, e)) {
                    size_t xb = expert_bytes((XFmt)W.hfmt[e]);
                    if (m23pool && pooled(W, e)) {   // review r16 M1: own allocation, or none (static, seeded from the checkpoint)
                        if (!E->nocopy[(size_t)l * NE + e]) {
                            uint8_t* d1 = host_alloc(xb, &E->n_pageable);
                            if (E->m23conv) own_todo.push_back({e, d1});
                            else read_runs(o.packed + "/experts_l" + std::to_string(l) + ".bin", d1, {{foff, xb}});
                            W.hx[e] = d1;
                            W.own[e] = 1;
                            tot += xb;
                        }
                    } else if (W.h_slot[e] < 0 && W.h_dslot[e] < 0 && !(E->gm && E->nocopy[(size_t)l * NE + e])) {
                        b += xb;
                        runs.push_back({foff, xb});
                    } else if (pooled(W, e) && E->nocopy[(size_t)l * NE + e]) {   // R13: no copy (swap tier)
                        W.hfmt[e] = -1;   // (foff below still advances by this expert's bytes: xb taken above)
                    } else if (pooled(W, e)) {   // resident pool expert: own allocation (the memory guard can drop it)
                        uint8_t* d1 = host_alloc(xb, &E->n_pageable);
                        read_runs(o.packed + "/experts_l" + std::to_string(l) + ".bin", d1, {{foff, xb}});
                        W.hx[e] = d1;
                        if (W.own.empty()) W.own.assign(NE, 0);
                        W.own[e] = 1;
                        tot += xb;
                    }
                    foff += xb;
                }
            if (!b) {
                if (!own_todo.empty()) m23_convert_list(E, l, own_todo);
                continue;
            }
            const auto ta0 = clk::now();
            uint8_t* ar = nullptr;
            if (numa_shard_enabled()) {
                XFmt xf_arena = XF_FP4;
                bool xf_set = false, xf_uni = true;
                for (int e = 0; e < NE; e++) {
                    if (W.hfmt[e] >= 0 && !isck(W, e) && W.h_slot[e] < 0 && W.h_dslot[e] < 0 && !(m23pool && pooled(W, e)) &&
                        !(E->gm && E->nocopy[(size_t)l * NE + e])) {
                        if (!xf_set) { xf_arena = (XFmt)W.hfmt[e]; xf_set = true; }
                        else if ((XFmt)W.hfmt[e] != xf_arena) { xf_uni = false; break; }
                    }
                }
                ar = (xf_set && xf_uni) ? host_alloc_expert_arena(b, xf_arena, o.cpu_threads, &E->n_pageable)
                                        : host_alloc(b, &E->n_pageable);
            } else {
                ar = host_alloc(b, &E->n_pageable);
            }
            g_ld_alloc_ms += ms_since(ta0);   // [dsv4-rel-load128]: pinning (cudaHostAlloc) of the layer's arena
            const auto tc0 = clk::now();
            auto ggwant = [](Engine* E2, int l2, int e) {
                const Layer& W2 = E2->L[l2];
                return W2.hfmt[e] >= 0 && !(!W2.ck.empty() && W2.ck[e]) && W2.h_slot[e] < 0 && W2.h_dslot[e] < 0 &&
                       !(E2->gm && E2->nocopy[(size_t)l2 * NE + e]);
            };
            if (E->gg && ld_async) {   // R24 [dsv4-r24-load]: layer l's read runs while layer l + 1's arena is pinned
                if (ld_th.joinable()) ld_th.join();   // (the wait counts as read time below)
                ld_th = std::thread([E, l, ar, ggwant] {
                    const auto tq = clk::now();
                    gg_copy_layer(E, l, ar, ggwant);
                    g_ld_copy_bg_ms += ms_since(tq);
                });
            } else if (E->gg)   // R16 [dsv4-gguf-iq]: from the GGUF (same experts as the read below)
                gg_copy_layer(E, l, ar, ggwant);
            else if (!E->m23conv) read_runs(o.packed + "/experts_l" + std::to_string(l) + ".bin", ar, runs);
            g_ld_copy_ms += ms_since(tc0);
            E->host_arenas.push_back(ar);
            size_t off = 0;
            for (int e = 0; e < NE; e++)
                if (W.hfmt[e] >= 0 && !isck(W, e) && W.h_slot[e] < 0 && W.h_dslot[e] < 0 && !(m23pool && pooled(W, e)) &&
                    !(E->gm && E->nocopy[(size_t)l * NE + e])) {
                    W.hx[e] = ar + off;
                    if (E->m23conv) own_todo.push_back({e, ar + off});   // R16: from the checkpoint, no pack file
                    off += expert_bytes((XFmt)W.hfmt[e]);
                }
            if (E->m23conv) m23_convert_list(E, l, own_todo);
            tot += b;
        }
        if (ld_th.joinable()) {   // R24: the last layer's read (the seeding below copies from the host copies)
            const auto tj = clk::now();
            ld_th.join();
            g_ld_copy_ms += ms_since(tj);
        }
        if (numa_shard_enabled()) {
            const NumaLanePlan& P = numa_lane_plan(o.cpu_threads, 0);
            size_t tot_n = 0;
            for (int u = 0; u < P.n_nodes; u++) tot_n += g_numa_bytes[u].load();
            if (tot_n > 0) {
                std::string dist;
                for (int u = 0; u < P.n_nodes; u++) {
                    char buf[64];
                    snprintf(buf, sizeof buf, "%snode%d %.2f GiB", u ? ", " : "", P.node_id[u],
                             g_numa_bytes[u].load() / 1073741824.0);
                    dist += buf;
                }
                const long ok = g_numa_chk_ok.load(), tot_p = g_numa_chk_tot.load();
                logf_("expert arenas sharded (DSV4_NUMA_SHARD): %s (move_pages local %ld/%ld = %.1f%%)\n",
                      dist.c_str(), ok, tot_p, tot_p > 0 ? 100.0 * ok / tot_p : 0.0);
            }
        }
        if (E->gg && !E->dyn_fp4 && o.dyn) {   // R16 [dsv4-gguf-iq]: fill the GGUF pool by usage rank (every expert has a host copy)
            int nseed = 0;
            uint8_t* stg = nullptr;   // [dsv4-rel-load128]: pinned staging of the copy-less seeds (freed after seeding)
            // R24 [dsv4-r24-seed2]: two stagings in turn: chunk k is read while chunk k - 1's copies run; a staging is
            // reused only after the events recorded behind its copies (one per card)
            uint8_t* stg2 = nullptr;
            std::vector<cudaEvent_t> sev(2 * E->cards.size(), nullptr);
            bool sev_used[2] = {false, false};
            int sbuf = 0;
            double seed_rd_ms = 0;   // R24: time in the seed reads (the rest: slot copies, waits, tables)
            size_t stgb = 0;
            const long long sb0 = g_ld_bytes.load();   // review rel2 L3: the seeding's reads, logged apart
            const auto tsd = clk::now();
            for (int l = 0; l < NL; l++) {
                Layer& W = E->L[l];
                if (W.dpool.empty()) continue;
                Card& c = E->cards[W.card];
                std::vector<int> ord;
                for (int e = 0; e < NE; e++)   // [dsv4-rel-ram]: GGUF experts without a copy seed from the file
                    if ((W.hx[e] || (E->gm && W.hfmt[e] >= 0)) && W.h_slot[e] < 0 && W.h_dslot[e] < 0) ord.push_back(e);
                std::sort(ord.begin(), ord.end(), [&](int a, int b) { return W.rank[a] < W.rank[b]; });
                // review rel L5 (as the M23 seeding, review r19 H1): experts without a host copy (pinned) take slots
                // outside the borrowable tail, the others the tail slots first; no pinned expert: slot order as before
                std::vector<size_t> sa, sb;
                for (size_t q = 0; q < W.dpool.size(); q++) (in_gtail(E, W.dpool[q]) ? sb : sa).push_back(q);
                bool anyst = false;
                for (size_t i = 0; i < ord.size() && i < W.dpool.size(); i++) anyst |= !W.hx[ord[i]];
                size_t ia = 0, ib = 0;
                std::vector<std::pair<int, size_t>> ncs;   // [dsv4-rel-load128]: copy-less seeds (e, dpool index)
                for (size_t i = 0; i < ord.size() && i < W.dpool.size(); i++) {
                    const int e = ord[i];
                    size_t j;
                    if (sb.empty() || !anyst) j = i;
                    else if (!W.hx[e]) j = ia < sa.size() ? sa[ia++] : sb[ib++];
                    else j = ib < sb.size() ? sb[ib++] : sa[ia++];
                    Card& sc = pool_card(E, c, W.dpool[j]);
                    DevGuard dg(sc.dev);
                    if (W.hx[e]) {
                        DCK(cudaMemcpy(pool_slot_ptr(E, c, l, W.dpool[j]), W.hx[e], expert_bytes(pool_fmt(E, l)), cudaMemcpyHostToDevice));
                        gq8_in_sync(E, l, sc, pool_slot_ptr(E, c, l, W.dpool[j]), "W1 seed", W.hx[e]);   // [d14-200-i2a-wire]
                    } else {   // [dsv4-rel-ram]
                        if (W.pin.empty()) W.pin.assign(NE, 0);
                        W.pin[e] = !E->gswap;   // [dsv4-rel-xswap]: with the exclusive swap no seed is static
                        ncs.push_back({e, j});   // re-packed below, all of the layer at once (threads, pread)
                    }
                    W.dyn_e[j] = e;
                    W.h_dslot[e] = W.dpool[j];
                    W.score[e] = 3.f;
                    nseed++;
                }
                if (!ncs.empty()) {   // [dsv4-rel-load128]: ld1 spent ~350 s re-packing these one by one through the
                    // mapping (4 KB faults under the hog): now the layer's copy-less seeds are read with pread by the
                    // loader's threads into one pinned staging (gg_copy_layer, expert id order), then copied to their slots
                    // review rel2 M2: chunks of at most 32 experts (<= ~0.4 GB, inside the plan's margin), pinned when the
                    // host allows it, else pageable (host_alloc never aborts first; the copies are then synchronous)
                    const size_t XB1 = expert_bytes(pool_fmt(E, l));
                    const size_t CH = 32;
                    if (stgb < CH * XB1) {
                        for (int b2 = 0; b2 < 2; b2++)   // (the old stagings' copies must be done before the free)
                            if (sev_used[b2])
                                for (size_t k = 0; k < E->cards.size(); k++) DCK(cudaEventSynchronize(sev[b2 * E->cards.size() + k]));
                        sev_used[0] = sev_used[1] = false;
                        sbuf = 0;   // re-review H1: a new pair starts at staging 0 (stg2 may be null: pageable fallback)
                        if (stg) host_free(stg);
                        if (stg2) host_free(stg2);
                        stgb = CH * XB1;
                        int npg = 0;
                        stg = host_alloc(stgb, &npg);
                        stg2 = npg ? nullptr : host_alloc(stgb, &npg);   // pageable: one staging, synchronous as before
                        if (stg2 && npg) { host_free(stg2); stg2 = nullptr; }
                    }
                    static std::vector<uint8_t> want;
                    for (size_t c0 = 0; c0 < ncs.size(); c0 += CH) {
                        const size_t c1 = std::min(ncs.size(), c0 + CH);
                        want.assign(NE, 0);
                        for (size_t q = c0; q < c1; q++) want[ncs[q].first] = 1;
                        if (stg2) sbuf ^= 1;
                        uint8_t* sbp = sbuf && stg2 ? stg2 : stg;
                        if (sev_used[sbuf])
                            for (size_t k = 0; k < E->cards.size(); k++) DCK(cudaEventSynchronize(sev[sbuf * E->cards.size() + k]));
                        const auto tq0 = clk::now();
                        gg_copy_layer(E, l, sbp, [](Engine*, int, int e) { return want[e] != 0; });
                        seed_rd_ms += ms_since(tq0);
                        std::vector<size_t> off(NE, 0);
                        size_t o2 = 0;
                        for (int e = 0; e < NE; e++)
                            if (want[e]) { off[e] = o2; o2 += XB1; }
                        for (size_t q = c0; q < c1; q++) {
                            const auto [e, j] = ncs[q];
                            Card& sc = pool_card(E, c, W.dpool[j]);
                            DevGuard dg(sc.dev);
                            DCK(cudaMemcpyAsync(pool_slot_ptr(E, c, l, W.dpool[j]), sbp + off[e], XB1, cudaMemcpyHostToDevice, sc.cp));
                            gq8_in(E, l, sc, pool_slot_ptr(E, c, l, W.dpool[j]), sc.cp, "W2 copy-less seed", sbp + off[e]);   // [d14-200-i2a-wire]
                        }
                        if (!stg2)
                            for (auto& k : E->cards) {
                                DevGuard dg(k.dev);
                                DCK(cudaStreamSynchronize(k.cp));   // the staging is reused by the next chunk
                            }
                        else {
                            for (size_t k = 0; k < E->cards.size(); k++) {
                                DevGuard dg(E->cards[k].dev);
                                cudaEvent_t& ev = sev[sbuf * E->cards.size() + k];
                                if (!ev) DCK(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming));
                                DCK(cudaEventRecord(ev, E->cards[k].cp));
                            }
                            sev_used[sbuf] = true;
                        }
                    }
                }
                {
                    DevGuard dg(c.dev);
                    DCK(cudaMemcpy(W.d_dslot, W.h_dslot.data(), NE * 4, cudaMemcpyHostToDevice));
                }
                if (E->psplit)
                    for (int k = 0; k < NC; k++) {
                        std::vector<int> t(NE, -1);
                        for (int e = 0; e < NE; e++)
                            if (W.h_dslot[e] >= 0 && gs_card(W.h_dslot[e]) == k) t[e] = pool_lidx(E, l, W.h_dslot[e]);
                        DevGuard dg(E->cards[k].dev);
                        DCK(cudaMemcpy(W.d_dls[k], t.data(), NE * 4, cudaMemcpyHostToDevice));
                    }
            }
            for (auto& k : E->cards) {   // R24: the last chunks' copies before the stagings go
                DevGuard dg(k.dev);
                DCK(cudaStreamSynchronize(k.cp));
            }
            for (size_t i = 0; i < sev.size(); i++)
                if (sev[i]) {
                    DevGuard dg(E->cards[i % E->cards.size()].dev);
                    cudaEventDestroy(sev[i]);
                }
            if (stg) host_free(stg);
            if (stg2) host_free(stg2);
            g_ld_seed_bytes = g_ld_bytes.load() - sb0;
            // re-review L2: one whole-file DONTNEED at the end of the seeding (btrfs compressed extents go through the
            // page cache even with O_DIRECT; also drops the non-expert read-ahead pages as the per-call DONTNEED did)
            for (auto& F : E->gg->m.files()) posix_fadvise(F.fd, 0, 0, POSIX_FADV_DONTNEED);
            if (g_ld_seed_bytes)
                logf_("copy-less seeds re-packed from the GGUF: %.2f GB in %.1f s (reads + re-pack %.1f s)\n", g_ld_seed_bytes / 1e9,
                      ms_since(tsd) / 1e3, seed_rd_ms / 1e3);
            logf_("GGUF pool seeded with %d experts by usage rank%s\n", nseed, E->psplit ? " (split over the cards)" : "");
        }
        if (m23pool) {   // R16: fill the M23 pool with its seed set (top ranks per layer, R16 M1: chosen before the RAM plan)
            const size_t PB = expert_bytes(XF_M23);
            int nseed = 0, nstat = 0, nstat_tail = 0;
            uint8_t* tmp = nullptr;   // an expert without a host copy: converted here, then copied to its slot
            for (int l = 0; l < NL; l++) {
                Layer& W = E->L[l];
                if (W.dpool.empty()) continue;
                Card& c = E->cards[W.card];
                std::vector<int> ord;
                for (int e = 0; e < NE; e++)
                    if (W.inpool[e]) ord.push_back(e);
                std::sort(ord.begin(), ord.end(), [&](int a, int b) { return W.rank[a] < W.rank[b]; });
                std::vector<size_t> stat;   // dpool indices of experts without a host copy: static after seeding
                // review r19 H1: a static expert takes a slot outside the borrowable tail (in_gtail), experts with a
                // host copy take the tail slots first; with no borrowing: slot order as before
                std::vector<size_t> sa, sb;   // slots outside / inside the tail
                for (size_t q = 0; q < W.dpool.size(); q++) (in_gtail(E, W.dpool[q]) ? sb : sa).push_back(q);
                size_t ia = 0, ib = 0;
                bool anyst = false;   // (only a layer with static experts changes its slot order)
                for (size_t i = 0; i < ord.size() && i < W.dpool.size(); i++) anyst |= !W.hx[ord[i]];
                for (size_t i = 0; i < ord.size() && i < W.dpool.size(); i++) {
                    const int e = ord[i];
                    const uint8_t* src = W.hx[e];
                    const bool st0 = !src;
                    size_t j;
                    if (sb.empty() || !anyst) j = i;
                    else if (st0) j = ia < sa.size() ? sa[ia++] : sb[ib++];
                    else j = ib < sb.size() ? sb[ib++] : sa[ia++];
                    if (st0 && in_gtail(E, W.dpool[j])) nstat_tail++;
                    if (!src) {
                        if (!tmp) tmp = host_alloc(PB, &E->n_pageable);
                        m23_convert_list(E, l, {{e, tmp}});
                        src = tmp;
                        stat.push_back(j);
                    }
                    Card& sc = pool_card(E, c, W.dpool[j]);
                    DevGuard dg(sc.dev);
                    DCK(cudaMemcpy(pool_slot_ptr(E, c, l, W.dpool[j]), src, PB, cudaMemcpyHostToDevice));
                    W.dyn_e[j] = e;
                    W.h_dslot[e] = W.dpool[j];
                    W.score[e] = 3.f;   // as the FP4 plan's seed (review r4 M3)
                    nseed++;
                }
                std::sort(stat.begin(), stat.end());   // (review r19 H1: slots no longer in seeding order)
                for (size_t k = stat.size(); k-- > 0;) {   // no host copy: the expert keeps its slot for good
                    const size_t q = stat[k];
                    W.dpool.erase(W.dpool.begin() + q);
                    W.dyn_e.erase(W.dyn_e.begin() + q);
                    W.pend_e.erase(W.pend_e.begin() + q);
                    W.pend_job.erase(W.pend_job.begin() + q);
                    W.pend_t.erase(W.pend_t.begin() + q);
                    DCK(cudaEventDestroy(W.pend_ev[q]));
                    W.pend_ev.erase(W.pend_ev.begin() + q);
                    nstat++;
                }
                {
                    DevGuard dg(c.dev);
                    DCK(cudaMemcpy(W.d_dslot, W.h_dslot.data(), NE * 4, cudaMemcpyHostToDevice));
                }
                if (E->psplit)
                    for (int k = 0; k < NC; k++) {   // local tables
                        std::vector<int> t(NE, -1);
                        for (int e = 0; e < NE; e++)
                            if (W.h_dslot[e] >= 0 && gs_card(W.h_dslot[e]) == k) t[e] = pool_lidx(E, l, W.h_dslot[e]);
                        DevGuard dg(E->cards[k].dev);
                        DCK(cudaMemcpy(W.d_dls[k], t.data(), NE * 4, cudaMemcpyHostToDevice));
                    }
            }
            if (tmp) host_free(tmp);
            logf_("M23 pool seeded with %d experts by usage rank%s; %d of them without a host copy (host RAM plan): static\n",
                  nseed, E->psplit ? " (split over the cards)" : "", nstat);
            if (nstat_tail)   // review r19 H1: more static experts than slots outside the borrowable tail in some layer
                logf_("WARNING %d static pool experts in the borrowable tail: long prefills run in rows of %d while they stay\n",
                      nstat_tail, MAXR);
        }
        // must-resident experts that found no VRAM slot: FP4 bytes from the checkpoint into host RAM (degrade)
        int nck = 0;
        for (int l = 0; l < NL; l++)
            for (int e = 0; e < NE; e++) {
                Layer& W = E->L[l];
                if (W.h_slot[e] >= 0 || W.h_dslot[e] >= 0 || W.hfmt[e] >= 0) continue;
                const size_t XB = expert_bytes(XF_FP4);
                uint8_t* dst = host_alloc(XB, &E->n_pageable);
                std::string px = "layers." + std::to_string(l) + ".ffn.experts." + std::to_string(e) + ".";
                size_t off = 0;
                for (const char* wn : {"w1", "w3", "w2"}) {
                    const TensorInfo& q = st.get(px + wn + ".weight");
                    const TensorInfo& sc = st.get(px + wn + ".scale");
                    memcpy(dst + off, q.data, q.nbytes);
                    memcpy(dst + off + q.nbytes, sc.data, sc.nbytes);
                    off += q.nbytes + sc.nbytes;
                }
                W.hx[e] = dst;
                W.hfmt[e] = XF_FP4;
                tot += XB;
                nck++;
            }
        if (nck) logf_("WARNING: %d must-resident experts run from host RAM (FP4, CPU lane)\n", nck);
        if (E->swap) {   // R13: the FP4 copies of resident pool experts become the free homes (no RAM change)
            int nh = 0, npool = 0;
            for (int l = 0; l < NL; l++) {
                Layer& W = E->L[l];
                for (size_t j = 0; j < W.dpool.size(); j++) {
                    const int e = W.dyn_e[j];
                    if (e < 0) continue;
                    npool++;
                    if (!W.hx[e] || W.hfmt[e] != XF_FP4 || in_tail(E, W.dpool[j]) || !is_pinned(W.hx[e])) continue;
                    E->hfree.push_back({(uint8_t*)W.hx[e], !W.own.empty() && W.own[e]});
                    W.hx[e] = nullptr;
                    W.hfmt[e] = -1;
                    if (!W.own.empty()) W.own[e] = 0;
                    nh++;
                }
            }
            // a few homes of their own when none came free (the RAM plan kept no non-tail copy): each swap takes one,
            // each admitted FP4-host expert gives one back, so a small ring keeps the tier moving
            for (int i = nh; i < 32; i++) {
                int npg = 0;
                uint8_t* hb = host_alloc(XB, &npg);
                if (npg) { host_free(hb); break; }
                E->hfree.push_back({hb, true});
                nh++;
            }
            logf_("swap tier: %d pool slots (every slot outside the borrowable tail), %d free host homes (%.2f GiB)\n",
                  npool, nh, nh * (double)XB / 1073741824.0);
        }
        if (E->n_pageable) logf_("WARNING: %d host expert arenas are pageable (pinning failed: low RAM)\n", E->n_pageable);
        logf_("host experts: %.2f GiB in %.1f s\n", tot / 1073741824.0, ms_since(t1) / 1e3);
        if (E->gg)   // [dsv4-rel-load128]
            logf_("host experts load: arena pinning %.1f s, read + re-pack %.1f s wall (%d threads: pread %.1f s, re-pack %.1f s "
                  "summed over threads; %.2f GB read = %.2f GB/s wall)\n", g_ld_alloc_ms / 1e3, g_ld_copy_ms / 1e3,
                  gg_load_threads(), g_ld_read_ns / 1e9, g_ld_pack_ns / 1e9, (g_ld_bytes - g_ld_seed_bytes) / 1e9,
                  g_ld_copy_ms > 0 ? (g_ld_bytes - g_ld_seed_bytes) / 1e6 / g_ld_copy_ms : 0.0);
        if (E->gg && g_ld_copy_bg_ms > 0)   // R24 [dsv4-r24-load]
            logf_("host experts load overlapped: reads %.1f s in the background = %.2f GB/s (wall read waits %.1f s above; the "
                  "GB/s above divides by the waits only)\n", g_ld_copy_bg_ms / 1e3,
                  (g_ld_bytes - g_ld_seed_bytes) / 1e6 / g_ld_copy_bg_ms, g_ld_copy_ms / 1e3);
        DCK(cudaHostAlloc(&E->h_egrows, (size_t)1024 * EG_ROWS * 264, cudaHostAllocPortable));
        DCK(cudaHostAlloc(&E->h_egdz, (size_t)2 * MAXR * 24 * 264, cudaHostAllocPortable | cudaHostAllocMapped));
        DCK(cudaHostAlloc(&E->h_egoff, (size_t)1024 * EG_ROWS * 4, cudaHostAllocPortable));
        DCK(cudaHostAlloc(&E->h_egbits, (size_t)1024 * EG_ROWS, cudaHostAllocPortable));
        DCK(cudaHostAlloc(&E->h_rows, (size_t)o.chunk * TOPK * 4, cudaHostAllocPortable));
        DCK(cudaHostAlloc(&E->h_rw, (size_t)o.chunk * TOPK * 4, cudaHostAllocPortable));
        DCK(cudaHostAlloc(&E->h_pids, (size_t)o.chunk * TOPK * 4, cudaHostAllocPortable));
    }
    {
        for (int l = 0; l < NL; l++)
            for (int e = 0; e < NE; e++)
                DCHECK(E->L[l].h_slot[e] >= 0 || E->L[l].h_dslot[e] >= 0 || E->L[l].hx[e] || E->gm, "layer %d expert %d has neither a slot nor a host copy",
                       l, e);
        if (!o.placement_out.empty()) {
            FILE* f = fopen(o.placement_out.c_str(), "w");
            fprintf(f, "{\"split\": [");   // the first layer of every card but the first
            for (int k = 1; k < NC; k++) fprintf(f, "%s%d", k > 1 ? ", " : "", E->cards[k].l0);
            fprintf(f, "], \"resident\": [");
            for (int l = 0; l < NL; l++) {
                fprintf(f, "%s[", l ? ", " : "");
                bool first = true;
                for (int e = 0; e < NE; e++)
                    if (E->L[l].h_slot[e] >= 0) {
                        fprintf(f, "%s%d", first ? "" : ", ", e);
                        first = false;
                    }
                fprintf(f, "]");
            }
            fprintf(f, "], \"card\": [");   // R11: card of each resident expert (same order)
            for (int l = 0; l < NL; l++) {
                fprintf(f, "%s[", l ? ", " : "");
                bool first = true;
                for (int e = 0; e < NE; e++)
                    if (E->L[l].h_slot[e] >= 0) {
                        fprintf(f, "%s%d", first ? "" : ", ", gs_card(E->L[l].h_slot[e]));
                        first = false;
                    }
                fprintf(f, "]");
            }
            fprintf(f, "]}\n");
            fclose(f);
        }
    }
    {   // run-ahead decode buffers
        size_t rb = (size_t)MAXR * TOPK * 8 + (size_t)MAXR * D * 4;
        void* p = nullptr;
        DCK(cudaHostAlloc(&p, NL * 64, cudaHostAllocPortable | cudaHostAllocMapped));
        E->rflag = (volatile int*)p;
        DCK(cudaHostGetDevicePointer((void**)&E->d_rflag, p, 0));
        DCK(cudaHostAlloc(&p, NL * 64, cudaHostAllocPortable | cudaHostAllocMapped));
        E->yflag = (volatile int*)p;
        DCK(cudaHostGetDevicePointer((void**)&E->d_yflag, p, 0));
        for (int l = 0; l < NL; l++) {
            E->rflag[l * 16] = -1;
            E->yflag[l * 16] = -1;
            DCK(cudaHostAlloc((void**)&E->h_rp[l], rb, cudaHostAllocPortable | cudaHostAllocMapped));   // R10: written by the GPU
            DCK(cudaHostGetDevicePointer((void**)&E->d_rp[l], E->h_rp[l], 0));
            DCK(cudaHostAlloc((void**)&E->hy[l], (size_t)MAXR * D * 4, cudaHostAllocPortable | cudaHostAllocMapped));
            DCK(cudaHostGetDevicePointer((void**)&E->d_hy[l], E->hy[l], 0));
        }
        DCK(cudaHostAlloc(&p, NL * 64, cudaHostAllocPortable | cudaHostAllocMapped));
        E->pflag = (volatile int*)p;
        DCK(cudaHostGetDevicePointer((void**)&E->d_pflag, p, 0));
        DCK(cudaHostAlloc(&p, NL * PRED_STRIDE * 4, cudaHostAllocPortable | cudaHostAllocMapped));
        E->hpred = (volatile int*)p;
        if (g_rec) {
            DCK(cudaHostAlloc((void**)&g_rec_x, (size_t)REC_T * NL * 2 * D * 2, cudaHostAllocPortable | cudaHostAllocMapped));
            DCK(cudaHostGetDevicePointer((void**)&g_rec_dx, g_rec_x, 0));
            g_rec_rows.assign((size_t)REC_T * NL, RecRow{});
            logf_("predictor records on (%s_<k>.bin, %.2f GiB pinned)\n", g_rec, (double)REC_T * NL * 2 * D * 2 / 1073741824.0);
        }
        DCK(cudaHostGetDevicePointer((void**)&E->d_hpred, p, 0));
        for (int l = 0; l < NL; l++) E->pflag[l * 16] = -1;
        DCK(cudaHostAlloc(&p, NL * 64, cudaHostAllocPortable | cudaHostAllocMapped));
        E->pflag2 = (volatile int*)p;
        DCK(cudaHostGetDevicePointer((void**)&E->d_pflag2, p, 0));
        for (int l = 0; l < NL; l++) E->pflag2[l * 16] = -1;
        DCK(cudaHostAlloc(&p, NL * PRED_STRIDE * 4, cudaHostAllocPortable | cudaHostAllocMapped));
        E->hpred2 = (volatile int*)p;
        DCK(cudaHostGetDevicePointer((void**)&E->d_hpred2, p, 0));
        E->prev_ids.assign(NL * TOPK, -1);
        E->runahead = false;   // run-ahead decode comes with the enqueue thread (alone ~1 % slower than the synchronous path, R3-3)
        E->enq_thread = getenv("DSV4_NOENQT") == nullptr;   // R9 default (R9-5); DSV4_NOENQT=1: one host thread
        if (E->enq_thread) {
            E->runahead = true;
            E->enq_th = std::thread([E] {
                cpu_set_t cs;   // the SMT sibling of the last lane core; R13: a core of its own when the lane leaves one
                CPU_ZERO(&cs);  // (the capture of the next step ran beside lane worker 23, the barrier waits for it)
                // review r14 L6: cores from the CPU count and the SMT state instead of a fixed 24 (lane = CPUs 0 .. t-1);
                // a free core of its own if t < cores, else the last CPU (the SMT sibling of the last core) if outside
                // the lane; review r13 L9 / re-review N3: no free CPU outside the lane -> unpinned
                const int t = E->o.cpu_threads, nproc = (int)sysconf(_SC_NPROCESSORS_ONLN);
                int smt = 0;
                if (FILE* fs = fopen("/sys/devices/system/cpu/smt/active", "r")) {
                    if (fscanf(fs, "%d", &smt) != 1) smt = 0;
                    fclose(fs);
                }
                const int ncore = smt == 1 ? std::max(1, nproc / 2) : nproc;
                int ecpu = t < ncore ? t : (nproc - 1 >= t ? nproc - 1 : -1);
                if (numa_shard_enabled() && numa_lane_plan(t, 0).active) ecpu = lane_cpu_for_enqueue(t);
                if (ecpu < 0) logf_("warning: no CPU outside the lane's %d for the enqueue thread: it runs unpinned\n", t);
                else {
                    CPU_SET(ecpu, &cs);   // (review r14 S3: the mask only when pinning)
                    if (pthread_setaffinity_np(pthread_self(), sizeof(cs), &cs) != 0)   // review r9 L2
                        logf_("warning: enqueue thread pinning to CPU %d failed (runs unpinned)\n", ecpu);
                }
                int seen = 0;
                while (true) {
                    E->enq_go.wait(seen, std::memory_order_acquire);
                    seen = E->enq_go.load(std::memory_order_acquire);
                    if (E->enq_quit) return;
                    const auto tq = clk::now();
                    E->enq_job();
                    E->enq_ms = ms_since(tq);   // R20: enqueue time of the job (read after enq_done)
                    E->enq_done.store(1, std::memory_order_release);
                }
            });
        }
        E->ra_multi = getenv("DSV4_NORAM") == nullptr;
        // R10 whole-step decode graph: needs the enqueue thread (capture one step ahead), NVMe Engram rows, no DSpark
        // review r10 H2: the graph's hand-off and head are LL12 words, allocated only with the attention split
        // R17: DSV4_DSGRAPH=1: DSpark keeps the graph for its one-row steps (verify passes stay eager); opt-in: R17-3
        // measured the mix slower (verify passes' lane +12-30 %, unexplained)
        E->graph = getenv("DSV4_NOGRAPH") == nullptr && E->enq_thread && E->eg_nvme &&
                   (!E->dspark || getenv("DSV4_DSGRAPH") != nullptr) && o.dump.empty() &&
                   E->asplit && E->cards.size() >= 3;
        if (getenv("DSV4_NOGRAPH") == nullptr && !E->graph)
            logf_("step graph off (needs the enqueue thread, NVMe Engram rows, the attention split over the cards)\n");
        if (E->graph) logf_("decode step as one CUDA graph over the cards (captured one step ahead)\n");
        E->graph_cfg = E->graph;
        DCK(cudaHostAlloc((void**)&E->h_tok, 64, cudaHostAllocPortable));
        void* pe = nullptr;
        DCK(cudaHostAlloc(&pe, 2 * 64, cudaHostAllocPortable | cudaHostAllocMapped));
        E->egflag = (volatile int*)pe;
        DCK(cudaHostGetDevicePointer((void**)&E->d_egflag, pe, 0));
        E->egflag[0] = E->egflag[16] = -1;
    }
    if (E->dyn_fp4) {
        E->xr.th.emplace_back([E] { E->xr.worker(); });
        E->xr.th.emplace_back([E] { E->xr.worker(); });
    }
    if (E->gm) {   // [dsv4-rel-ram]: admissions of experts without a host copy: re-packed from the GGUF by 4 readers
        for (auto& c : E->cards)
            if (!c.xj) {
                c.xj = new XJob[XJ_PER_CARD];
                for (int j = 0; j < XJ_PER_CARD; j++) DCK(cudaHostAlloc((void**)&c.xj[j].buf, XJ_BYTES, cudaHostAllocPortable));
            }
        for (int i = 0; i < 4; i++) E->xr.th.emplace_back([E] { E->xr.worker(); });
    }
    if (E->gg && !E_fx_off) {   // [dsv4-pf2-fx]: the fused kernels loaded now, not inside the first prefill
        // review pf11 L7: a card that refuses one (opt-in shared memory) turns that path off instead of failing the load
        bool fx_ok_all = true, fxm_ok_all = true;
        for (auto& c : E->cards) {
            DevGuard dg(c.dev);
            fx_ok_all = fx_ok_all && fx_warm();
            fxm_ok_all = fxm_ok_all && fxm_warm();
        }
        if (!fx_ok_all) {
            E_fx_off = true;
            logf_("WARNING: fused IQ expert kernels (k_fx) not usable on this device: prefill experts take dequant + cuBLAS\n");
        } else if (!fxm_ok_all) {
            g_fxm_off = true;
            E_fx_max = std::min(E_fx_max, 128);
            logf_("WARNING: tiled fused IQ expert kernel (k_fxm) not usable on this device: k_fx up to 128 rows, cuBLAS above\n");
        }
        if (!E_fx_off && fxl_min() < E_fx_max)
            logf_("prefill fused experts: k_fx up to %d rows, k_fxm %d .. %d rows\n", fxl_min(), fxl_min() + 1, E_fx_max);
        else if (!E_fx_off) logf_("prefill fused experts: k_fx up to %d rows (k_fxm off)\n", E_fx_max);
    }
    // [dsv4-rel3-isa] the lane's kernels: AVX-512 where the CPU has the Zen 4 set, else AVX2 (DSV4_CPU_ISA=avx2 forces it)
    DCHECK(o.cpu_threads <= 0 || cpu_isa() >= 0, "the DSV4 CPU lane needs an x86-64-v3 CPU (AVX2, FMA, F16C, BMI2)");
    E->lane.start(o.cpu_threads, 0);
    logf_("CPU lane: %d threads, %s kernels%s\n", o.cpu_threads, cpu_isa_name(E->lane.isa()),
          getenv("DSV4_CPU_ISA") ? " (DSV4_CPU_ISA)" : "");
    // [dsv4-pf2-cpu]: workers on the lane's CPUs 1 .. t - 1 (idle during a prefill; they block between runs: review cpu
    // H1), DSV4_CPUPF_SMT=1: + their siblings; only where moe_prefill can use them (distributed prefill)
    if (pfcpu_on(E) && o.pdist && E->asplit && E->cards.size() >= 3 && o.chunk > MAXR) {
        const int t = o.cpu_threads, np = (int)sysconf(_SC_NPROCESSORS_ONLN);
        std::vector<int> cpus;
        if (numa_shard_enabled() && numa_lane_plan(t, 0).active) {
            const NumaLanePlan& P = numa_lane_plan(t, 0);
            for (int k = 1; k < t; k++) {
                const int c = lane_cpu_for_worker(k, t, 0);
                if (c < np) cpus.push_back(c);
            }
            if (getenv("DSV4_CPUPF_SMT"))
                for (int c : P.pf_smt_cpus)
                    if (c < np) cpus.push_back(c);
        } else {
            for (int k = 1; k < t && k < np; k++) cpus.push_back(k);
            if (getenv("DSV4_CPUPF_SMT"))
                for (int k = 1; k < t && k + np / 2 < np - 4; k++) cpus.push_back(k + np / 2);   // (top 4: helpers / enqueue)
        }
        // review cpu L6: no pinned buffers -> no CPU path (a warning, not an abort)
        if (cudaHostAlloc((void**)&E->h_cxq, (size_t)o.chunk * D * 2, cudaHostAllocPortable) == cudaSuccess &&
            cudaHostAlloc((void**)&E->h_cy, (size_t)NE * E_cpu_max * D * 4, cudaHostAllocPortable | cudaHostAllocMapped) == cudaSuccess) {
            E->pfcpu.start(cpus);
            logf_("prefill CPU experts: <= %d rows on %d CPU threads (%.0f GB/s modelled)\n", E_cpu_max, (int)cpus.size(), E_cpu_bw);
        } else {
            cudaGetLastError();
            if (E->h_cxq) { cudaFreeHost(E->h_cxq); E->h_cxq = nullptr; }
            logf_("WARNING: prefill CPU experts off (no pinned buffers)\n");
        }
    }
    E->lane.set_codebooks(E->cb[0], E->cb[1]);
    E->jobs.reserve(MAXR * TOPK);
    lk_init(E);         // [d14-200-i1-link] ring slots stolen before the snapshot (a tier reset leaves them alone)
    sp_setup(E);   // [d14-200-s1t7-wire]
    tier_snapshot(E);   // [dsv4-rel-tierreset]
    tail_readahead(E);  // [dsv4-rel-load128]
    // [dsv4-pf10-embra] the Q8_0 embedding's rows are read on use from the file mapping: a prompt's first touch of its
    // tokens' rows faulted them from the disk on the prefill's critical path (cold page cache: 2.5K embed 171 vs 26 ms
    // warm, 10K 363 ms). Kernel readahead of the whole table (703 MB), asynchronous (no wait, no copy, page cache only:
    // same bytes, outputs unchanged). Review pf17b M1: issued here, after every whole-file POSIX_FADV_DONTNEED of the
    // load (GGUF seeding, copy-less seeds), which dropped it when issued at the head step. DSV4_NOEMBRA=1 off
    // gate rerun: one MADV_WILLNEED over the table read only ~4 MB (mincore 0.6 % at the first prefill): the kernel caps
    // a WILLNEED readahead at max(ra_pages, io_pages) per call, so the table is advised in 128 KB steps (each submits
    // its reads and returns; ~5,500 calls)
    if (E->embed_q && !env_on("DSV4_NOEMBRA")) {
        const uintptr_t pg = 4096, a0 = (uintptr_t)E->embed_q & ~(pg - 1), a1 = (uintptr_t)E->embed_q + (size_t)V * (D / 32) * 34;
        for (uintptr_t a = a0; a < a1; a += 128 << 10) madvise((void*)a, std::min<uintptr_t>(128 << 10, a1 - a), MADV_WILLNEED);
    }
    if (getenv("DSV4_EGMIRROR") && *getenv("DSV4_EGMIRROR") && !g_egm_seen)   // review pf17b L5
        logf_("warning: DSV4_EGMIRROR ignored: no GGUF Engram tables read from the disk in this configuration\n");
    if (E->ctx_cap > 0 && E->ctx_cap < E->o.maxctx) {   // [dsv4-rel8-ctxcap] (lz_cap_ctx)
        logf_("WARNING: max context %d -> %d positions: the context buffers could not be mapped in full (see above)\n",
              E->o.maxctx, E->ctx_cap);
        E->o.maxctx = E->ctx_cap;
    }
    logf_("engine ready in %.1f s\n", ms_since(t0) / 1e3);
    log_mem("at ready");
    mem_guard(E, true);
    {   // [dsv4-vram-headroom] test hook DSV4_TEST_VRAM_LEAVE_MB=MB@card: after the load another "process" (this one)
        // takes that card's VRAM down to MB free, as a desktop that grows after the load (the VRAM guard's regression test)
        const char* tv = getenv("DSV4_TEST_VRAM_LEAVE_MB");   // test: after the load, leave only MB free on @card
        const char* at = tv ? strchr(tv, '@') : nullptr;
        const int tk = at ? atoi(at + 1) : -1;
        if (tv && tk >= 0 && tk < NC) {
            DevGuard dg(E->cards[tk].dev);
            const size_t keep = (size_t)(atof(tv) * 1048576.0);
            size_t took = 0, fr = 0, to = 0;
            for (size_t ch = (size_t)256 << 20; ch >= ((size_t)1 << 20);) {
                DCK(cudaMemGetInfo(&fr, &to));
                void* p = nullptr;
                if (fr > keep + ch && cudaMalloc(&p, ch) == cudaSuccess) took += ch;
                else { cudaGetLastError(); ch /= 2; }
            }
            DCK(cudaMemGetInfo(&fr, &to));
            logf_("test hook: %.0f MB taken on card %d after the load, %.0f MB free\n", took / 1048576.0, tk, fr / 1048576.0);
        }
    }
    return E;
