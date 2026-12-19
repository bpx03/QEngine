// DSV4 engine: create(), part: expert slots and pools on each card, hot set, dynamic tier. Lines 886-1548 of load.cuh before the split.
// A piece of the body of create() in load.cuh, included inside the function in a fixed order; not a standalone
// header: it uses create()'s locals (E, o, st, pk, NC, XB, lb, t0, ldtl, can_peer, p2p_fail, hot_conv, ...).
    // ---- expert slots: what is left on each card; hot set = best ranks of the card's layers. Every expert without
    // a host copy must be resident.
    {
        auto t1 = clk::now();
        std::vector<int> order;
        E->hbudget = host_budget(o);   // once, before anything is pinned
        double dem_left = E->hbudget - 1073741824.0;   // RAM left for demotions: budget - pack copies - 1 GiB
        {   // review r7 L8: minus the Engram tables in RAM and the bounce buffers (taken off the budget later too)
            const Json& ej = pk["engram"];
            if (!(ej.has("source") && ej["source"].str == "checkpoint"))
                for (int li = 0; li < 2; li++) dem_left -= (double)ej["rows"][li].i() * (8 + 32 * (double)ej["bits"].i());
            if (E->dyn_fp4) dem_left -= (double)NC * XJ_PER_CARD * XJ_BYTES;
        }
        for (int l = 0; l < NL; l++)
            for (int e = 0; e < NE; e++)
                if (E->L[l].hfmt[e] >= 0) dem_left -= expert_bytes((XFmt)E->L[l].hfmt[e]);
        if (o.band_cb3 && !E->dyn_fp4 && o.dyn) {   // review r8 H1: both would use c.dpool / c.ndyn
            logf_("warning: --band-cb3 with the cb3 dynamic tier (pack without FP4 host copies) is not supported: band off\n");
            E->o.band_cb3 = 0;
        }
        std::vector<std::pair<int, int>> band;   // R8 mixed VRAM tier: (layer, expert) in band_cb3.bin order
        if (o.band_cb3) {
            Json bj = Json::parse(rd_file(o.packed + "/band_cb3.json"));
            for (auto& v : bj["experts"].arr) band.push_back({(int)v[0].i(), (int)v[1].i()});
            struct stat sb;
            DCHECK(stat((o.packed + "/band_cb3.bin").c_str(), &sb) == 0 &&
                   (size_t)sb.st_size == band.size() * expert_bytes(XF_CB3), "band_cb3.bin size");
        }
        // R9 expert split: one ranked candidate list over all layers, every expert of it to the card with the least
        // traffic share of its layer so far (G2' usage shares, PACK/usage.json; the owner starts with its shared
        // expert's ~1.9 expert loads); slot counts from each card's free VRAM
        std::vector<std::vector<std::pair<int, int>>> assigned(NC);
        if (E->xsplit) {
            std::vector<std::vector<float>> share(NL, std::vector<float>(NE, 0.f));
            bool have_share = false;
            {
                struct stat sb;
                if (stat((o.packed + "/usage.json").c_str(), &sb) == 0) {
                    Json uj = Json::parse(rd_file(o.packed + "/usage.json"));
                    for (int l = 0; l < NL; l++)
                        for (int e = 0; e < NE; e++) share[l][e] = (float)uj["share"][l][e].num;
                    have_share = true;
                }
            }
            if (!have_share) {
                logf_("warning: no %s/usage.json: expert placement balanced by rank (tools/dsv4/dsv4_usage.py writes it)\n", o.packed.c_str());
                for (int l = 0; l < NL; l++)
                    for (int e = 0; e < NE; e++) share[l][e] = 1.f / (50.f + (float)E->L[l].rank[e]);
            }
            std::vector<int> cap(NC);
            for (int k = 0; k < NC; k++) {
                const size_t keep = (size_t)(o.reserve_gb * 1e9) + E->cards[k].keep_extra;   // [dsv4-vram-headroom]
                DCK(cudaSetDevice(E->cards[k].dev));
                size_t fr, tot;
                DCK(cudaMemGetInfo(&fr, &tot));
                cap[k] = fr > keep ? (int)((fr - keep) / XB) : 0;
                E->cards[k].nslots = cap[k];
            }
            std::vector<std::pair<int, int>> cand;
            int must = 0;
            for (int l = 0; l < NL; l++)
                for (int e = 0; e < NE; e++) {
                    cand.push_back({E->L[l].rank[e], l * NE + e});
                    must += E->L[l].hfmt[e] < 0;
                }
            std::sort(cand.begin(), cand.end());
            int nsum = std::accumulate(cap.begin(), cap.end(), 0);
            int ns = std::min<int>(nsum, (int)cand.size());
            std::vector<int> pin_card(NL * NE, -1);   // R11: card of each resident expert from --placement-in
            if (!o.placement_in.empty()) {   // review M3: the exact resident set of an earlier run
                Json pj = Json::parse(rd_file(o.placement_in));
                std::vector<std::pair<int, int>> fixed;
                const bool hc = pj.has("card");
                for (int l = 0; l < NL; l++) {
                    const auto& rl = pj["resident"][l].arr;
                    // review r11 L4: a "card" list of another length (edited / truncated file) is ignored for the layer
                    const bool hcl = hc && (int)pj["card"].arr.size() > l && pj["card"][l].arr.size() == rl.size();
                    if (hc && !hcl)
                        logf_("warning: %s layer %d: card list does not match the resident list: cards from this run\n",
                              o.placement_in.c_str(), l);
                    std::vector<char> seen(NE, 0);   // review r12 L1: ids out of range / twice in a layer are skipped
                    for (size_t j = 0; j < rl.size(); j++) {
                        const int e = (int)rl[j].i();
                        if (e < 0 || e >= NE || seen[e]) {
                            logf_("warning: %s layer %d: expert id %d out of range or repeated: skipped\n",
                                  o.placement_in.c_str(), l, e);
                            continue;
                        }
                        seen[e] = 1;
                        fixed.push_back({E->L[l].rank[e], l * NE + e});
                        if (hcl) pin_card[l * NE + e] = (int)pj["card"][l][j].i();
                    }
                }
                std::sort(fixed.begin(), fixed.end());
                if ((int)fixed.size() > nsum) {   // R11: degrade (the coldest ranks of the file run on the lane)
                    logf_("WARNING placement needs %zu slots, %d fit: the %zu coldest of the file stay in host RAM\n",
                          fixed.size(), nsum, fixed.size() - nsum);
                    fixed.resize(nsum);
                }
                cand = fixed;
                ns = (int)fixed.size();
                if (!hc) logf_("warning: %s has no per-expert cards: expert split from this run's free VRAM\n", o.placement_in.c_str());
            }
            if (nsum < must)
                logf_("WARNING: only %d slots for %d experts without a host copy: %d of them will run from host RAM\n", nsum,
                      must, must - nsum);
            std::vector<std::vector<float>> load(NL, std::vector<float>(NC, 0.f));
            for (int l = 0; l < NL; l++) load[l][E->L[l].card] = 1.88f / TOPK;   // shared expert (35 MB FP8) on the owner
            std::vector<int> used(NC, 0);
            int nmoved = 0, nbad = 0, mv_l = -1, mv_e = -1, mv_k = -1;
            for (int i = 0; i < ns; i++) {
                int l = cand[i].second / NE, e = cand[i].second % NE;
                int b = -1;
                const int pk2 = pin_card[l * NE + e];
                if (pk2 >= 0 && pk2 < NC && used[pk2] < cap[pk2]) b = pk2;   // R11: as the file says
                else {   // review r11 M1: pinned card full (or no pin): balance over the cards with free slots
                    if (pk2 >= NC) nbad++;   // review r12 L2: a card id of another card count, counted apart
                    else if (pk2 >= 0 && nmoved++ == 0) { mv_l = l; mv_e = e; mv_k = pk2; }
                    for (int k = 0; k < NC; k++) {
                        if (used[k] >= cap[k]) continue;
                        if (b < 0 || load[l][k] < load[l][b] - 1e-9f ||
                            (fabsf(load[l][k] - load[l][b]) <= 1e-9f && cap[k] - used[k] > cap[b] - used[b]))
                            b = k;
                    }
                }
                if (b < 0) break;
                assigned[b].push_back(cand[i]);
                used[b]++;
                load[l][b] += share[l][e];
            }
            if (nmoved)   // review r11 M1: one summary line instead of one per expert
                logf_("warning: %d experts of %s found their card full (first: layer %d expert %d card %d): balanced instead\n",
                      nmoved, o.placement_in.c_str(), mv_l, mv_e, mv_k);
            if (nbad)
                logf_("warning: %d experts of %s name a card >= %d (file from another card count): balanced instead\n",
                      nbad, o.placement_in.c_str(), NC);
            double imb = 0, tl = 0;   // traffic-weighted: the busiest card's share over the mean, per layer
            for (int l = 0; l < NL; l++) {
                float mx = 0, sm = 0;
                for (int k = 0; k < NC; k++) { mx = std::max(mx, load[l][k]); sm += load[l][k]; }
                imb += mx;
                tl += sm / NC;
            }
            const int C0 = E->o.chunk;
            if (E->borrow) {   // R9: the tail slots (borrowed by long prefills) hold only experts with a host copy
                // (rank order: the tail is the coldest; must-resident ones there get FP4 host copies below)
                // review r9 M3: a card with too few slots degrades (smaller prefill chunk, else no borrowing and
                // prefill in rows of MAXR) instead of aborting the load
                auto fits = [&] {
                    for (int k = 0; k < NC; k++)
                        if ((int)((borrow_need(E->o.chunk, o.maxctx) + XB - 1) / XB) >= (int)assigned[k].size()) return false;
                    return true;
                };
                while (!fits() && E->o.chunk > 256) E->o.chunk /= 2;
                if (!fits()) {
                    E->borrow = false;
                    E->o.chunk = MAXR;
                    logf_("WARNING borrowing off: too few expert slots for the prefill workspace; prefill runs in rows of %d\n", MAXR);
                } else {
                    if (E->o.chunk != C0) logf_("WARNING prefill chunk %d -> %d (expert slots too few to borrow the workspace)\n", C0, E->o.chunk);
                    E->borrow_bytes = borrow_need(E->o.chunk, o.maxctx);
                }
                for (int k = 0; k < NC && E->borrow; k++) {
                    E->cards[k].nborrow = (int)((E->borrow_bytes + XB - 1) / XB);
                    // review r9 M1: no cb3 / cb2-host expert in the tail (a borrowed one would run lossy in prefill), and
                    // (R10-10) no expert without a host copy either: swap them with the coldest FP4-host experts before
                    // the tail. Same resident set per card, so residency no longer depends on the host RAM budget at load
                    // (it decided how many tail experts got checkpoint copies: run-to-run md5 changes)
                    tail_swap(E, assigned[k], E->cards[k].nborrow);
                }
            }
            std::string us, cp;
            for (int k = 0; k < NC; k++) us += (k ? " / " : "") + std::to_string(used[k]), cp += (k ? " / " : "") + std::to_string(cap[k]);
            logf_("expert split: slots %s of %s, busiest card per layer %.2f x the mean (traffic shares)\n", us.c_str(), cp.c_str(),
                  imb / std::max(1e-9, tl));
        }
        for (int k = 0; k < NC; k++) {
            Card& c = E->cards[k];
            DCK(cudaSetDevice(c.dev));
            if (!band.empty()) {   // the card's band experts first (cb3 pool = c.dpool, table d_dslot), then FP4 slots
                const size_t XB3 = expert_bytes(XF_CB3);
                std::vector<int> mine;
                for (size_t i = 0; i < band.size(); i++)
                    if (band[i].first >= c.l0 && band[i].first < c.l1) mine.push_back((int)i);
                c.ndyn = (int)mine.size();
                c.dpool = (uint8_t*)dmalloc((size_t)std::max(1, c.ndyn) * XB3);
                std::vector<uint8_t> buf(XB3);
                int fd = open((o.packed + "/band_cb3.bin").c_str(), O_RDONLY);
                DCHECK(fd >= 0, "open band_cb3.bin");
                for (int j = 0; j < c.ndyn; j++) {
                    auto [l, e] = band[mine[j]];
                    DCHECK(pread(fd, buf.data(), XB3, (off_t)mine[j] * XB3) == (ssize_t)XB3, "read band_cb3.bin");
                    DCK(cudaMemcpy(c.dpool + (size_t)j * XB3, buf.data(), XB3, cudaMemcpyHostToDevice));
                    E->L[l].h_dslot[e] = j;
                }
                close(fd);
                for (int l = c.l0; l < c.l1; l++)
                    DCK(cudaMemcpy(E->L[l].d_dslot, E->L[l].h_dslot.data(), NE * 4, cudaMemcpyHostToDevice));
                logf_("card %d: %d band experts resident as cb3 (%.2f GB)\n", k, c.ndyn, c.ndyn * XB3 / 1e9);
            }
            size_t fr, tot;
            DCK(cudaMemGetInfo(&fr, &tot));
            size_t keep = (size_t)(o.reserve_gb * 1e9) + c.keep_extra;   // [dsv4-vram-headroom]
            if (!E->xsplit) c.nslots = fr > keep ? (int)((fr - keep) / XB) : 0;
            std::vector<std::pair<int, int>> cand;   // (rank, l * NE + e)
            int must = 0;
            if (!E->xsplit)
            for (int l = c.l0; l < c.l1; l++)
                for (int e = 0; e < NE; e++) {
                    if (E->L[l].h_dslot[e] >= 0) continue;   // R8: in the cb3 band
                    cand.push_back({E->L[l].rank[e], l * NE + e});
                    must += E->L[l].hfmt[e] < 0;
                }
            if (!E->xsplit && c.nslots < must)   // degrade (review M4): the rest of the must set runs from host RAM (FP4 from the checkpoint)
                logf_("WARNING card %d: only %d slots for %d experts without a host copy (free %.2f GB): %d of them will be "
                      "loaded into host RAM from the checkpoint and run on the CPU lane (slower decode)\n", k, c.nslots,
                      must, fr / 1e9, must - c.nslots);
            std::sort(cand.begin(), cand.end());
            int ns = std::min<int>(c.nslots, (int)cand.size());
            if (o.dyn && !E->dyn_fp4) ns = std::min(must, c.nslots);   // cb3 tier: static FP4 = the experts without a host copy
            if (E->xsplit) {
                cand = assigned[k];
                ns = (int)cand.size();
            } else if (!o.placement_in.empty()) {   // review M3: the exact resident set of an earlier run
                Json pj = Json::parse(rd_file(o.placement_in));
                std::vector<std::pair<int, int>> fixed;
                for (int l = c.l0; l < c.l1; l++) {
                    std::vector<char> seen(NE, 0);   // review r13 L6: the r12 L1 range / repeat check here too
                    for (auto& v : pj["resident"][l].arr) {
                        const int e = (int)v.i();
                        if (e < 0 || e >= NE || seen[e]) {
                            logf_("warning: %s layer %d: expert id %d out of range or repeated: skipped\n", o.placement_in.c_str(), l, e);
                            continue;
                        }
                        seen[e] = 1;
                        fixed.push_back({E->L[l].rank[e], l * NE + e});
                    }
                }
                std::sort(fixed.begin(), fixed.end());
                DCHECK((int)fixed.size() <= c.nslots, "card %d: placement needs %zu slots, %d fit", k, fixed.size(), c.nslots);
                cand = fixed;
                ns = (int)fixed.size();
            }
            {   // R14: VRAM can shrink between the plan and this allocation (a browser / desktop app on the card): measure
                // again, keep the reserve, drop the coldest planned experts (they get host copies below), retry smaller
                vram_steal_hook(k, false);
                size_t fr2, tot2;
                DCK(cudaMemGetInfo(&fr2, &tot2));
                const int ns0 = ns;
                const size_t slack = keep / 2;
                // review r15 M1: the borrowable tail + 1 must fit beside half the reserve; if not, degrade as fits() does
                // at the plan: a smaller prefill chunk (smaller tail on every card), else borrowing off (prefill in rows
                // of MAXR; the tails of cards already allocated become plain slots). Never an abort here
                auto set_tails = [&] {
                    E->borrow_bytes = borrow_need(E->o.chunk, o.maxctx);
                    for (auto& cc : E->cards) cc.nborrow = (int)((E->borrow_bytes + XB - 1) / XB);
                };
                auto tail_step = [&] {   // one degrade step: halve the chunk, or borrowing off below 256
                    if (E->o.chunk > 256) {
                        E->o.chunk /= 2;
                        set_tails();
                        return;
                    }
                    E->borrow = false;
                    E->o.chunk = MAXR;
                    for (auto& cc : E->cards) cc.nborrow = 0;
                };
                auto tail_fits = [&] { return (size_t)std::min(ns, c.nborrow + 1) * XB + slack <= fr2; };
                auto tail_log = [&](int C1) {
                    if (!E->borrow)
                        logf_("WARNING card %d: %.2f GB free now: borrowing off (the borrowable tail does not fit); prefill "
                              "runs in rows of %d\n", k, fr2 / 1e9, MAXR);
                    else
                        logf_("WARNING card %d: %.2f GB free now: prefill chunk %d -> %d (borrowable tail %d slots)\n", k,
                              fr2 / 1e9, C1, E->o.chunk, c.nborrow);
                    for (int j = 0; j < k; j++) {   // review r15 N2: the earlier cards' tails as they are now
                        const Card& cj = E->cards[j];
                        int occ = 0;
                        for (int l = 0; l < NL; l++)
                            for (int e = 0; e < NE; e++) occ += E->L[l].h_slot[e] >= 0 && gs_card(E->L[l].h_slot[e]) == j;
                        if (E->borrow)
                            logf_("  card %d: borrowable tail now slots %d..%d; %d of its %d slots empty\n", j,
                                  cj.used_slots - cj.nborrow, cj.used_slots - 1, cj.used_slots - occ, cj.used_slots);
                        else
                            logf_("  card %d: no borrowable tail now; %d of its %d slots empty\n", j, cj.used_slots - occ,
                                  cj.used_slots);
                    }
                };
                if (E->borrow && c.nborrow > 0 && !tail_fits()) {
                    const int C1 = E->o.chunk;
                    while (E->borrow && !tail_fits()) tail_step();
                    tail_log(C1);
                }
                int nmin = E->borrow ? std::min(ns, c.nborrow + 1) : 0;
                // review r14 M2: shrink only when the slots would take more than half of the reserve; ordinary desktop
                // jitter (tens to a few hundred MB) stays inside the reserve, so the resident set (and a --placement-in
                // check) stays as planned
                if (fr2 + slack < (size_t)ns * XB + keep) ns = std::max(nmin, (int)((fr2 > keep ? fr2 - keep : 0) / XB));
                vram_steal_hook(k, true);
                void* sp = nullptr;
                while (cudaMalloc(&sp, std::max<size_t>((size_t)ns * XB, 16)) != cudaSuccess) {
                    cudaGetLastError();
                    DCK(cudaMemGetInfo(&fr2, &tot2));   // review r14 L3: the messages show the value after the retry
                    if (ns <= nmin && E->borrow) {   // review r15 N1: VRAM taken after the measure: degrade the tail too
                        const int C1 = E->o.chunk;
                        tail_step();
                        tail_log(C1);
                        nmin = E->borrow ? std::min(ns, c.nborrow + 1) : 0;
                        continue;   // the same ns once more, then smaller down to the new nmin
                    }
                    DCHECK(ns > nmin, "card %d: cannot allocate even %d expert slots (%.2f GB free)", k, ns, fr2 / 1e9);
                    // first try: what fits beside the full reserve now; then 16 smaller per failure
                    const int fit = (int)((fr2 > keep ? fr2 - keep : 0) / XB);
                    ns = std::max(nmin, fit < ns ? fit : ns - 16);
                }
                c.slots = (uint8_t*)sp;
                g_mb[k][g_mtag] += (double)ns * XB;
                if (ns < ns0) {
                    // review r14 M1 / r15 L1: cut the coldest of the plan (rank order), but keep the nborrow coldest
                    // FP4-host experts as the new borrowable tail (they cost no host RAM there); review r15 M2: only the
                    // planned experts [0, ns0) are candidates for the cut
                    std::sort(cand.begin(), cand.end());
                    cand.resize(std::min(cand.size(), (size_t)ns0));
                    const int need = E->borrow ? c.nborrow : 0;
                    std::vector<std::pair<int, int>> tailv, rest;
                    for (int i = (int)cand.size() - 1; i >= 0; i--) {
                        const int l = cand[i].second / NE, e = cand[i].second % NE;
                        if ((int)tailv.size() < need && E->L[l].hfmt[e] == XF_FP4) tailv.push_back(cand[i]);
                        else rest.push_back(cand[i]);
                    }
                    std::reverse(tailv.begin(), tailv.end());
                    std::reverse(rest.begin(), rest.end());
                    const int keepn = std::max(0, ns - (int)tailv.size());
                    int ndrop_must = 0;
                    for (int i = keepn; i < (int)rest.size(); i++) {
                        const int l = rest[i].second / NE, e = rest[i].second % NE;
                        if (E->L[l].hfmt[e] < 0) {
                            ndrop_must++;
                            dem_left -= XB;   // review r14 L2: its checkpoint copy (degrade loop below) comes out of the budget
                        }
                    }
                    rest.resize(keepn);
                    cand = rest;
                    cand.insert(cand.end(), tailv.begin(), tailv.end());
                    int tail_must = 0;
                    if ((int)tailv.size() < need) {   // too few FP4-host experts left: the swap fills what it can
                        tail_swap(E, cand, need);
                        for (int i = ns - need; i < ns; i++)
                            tail_must += i >= 0 && E->L[cand[i].second / NE].hfmt[cand[i].second % NE] != XF_FP4;
                    }
                    logf_("WARNING card %d: %.2f GB free now (less than planned): %d instead of %d expert slots, the %d coldest "
                          "planned experts of the card (outside the borrowable tail) run from host RAM (%d of them get "
                          "checkpoint copies)%s\n", k, fr2 / 1e9, ns, ns0, ns0 - ns, ndrop_must,
                          o.placement_in.empty() ? "" : ": residency differs from the --placement-in file");
                    if (tail_must)
                        logf_("WARNING card %d: %d experts without an FP4 host copy in the borrowable tail (too few FP4-host "
                              "experts left after the cut)\n", k, tail_must);
                }
                cand.resize(std::min(cand.size(), (size_t)ns));
            }
            c.used_slots = ns;
            for (int i = 0; i < ns; i++) {
                int l = cand[i].second / NE, e = cand[i].second % NE;
                Layer& W = E->L[l];
                W.h_slot[e] = k * GS + i;   // R9: global slot id
                std::string px = "layers." + std::to_string(l) + ".ffn.experts." + std::to_string(e) + ".";
                uint8_t* dst = c.slots + (size_t)i * XB;
                size_t off = 0;
                for (const char* w : {"w1", "w3", "w2"}) {
                    const TensorInfo& q = st.get(px + w + ".weight");
                    const TensorInfo& s = st.get(px + w + ".scale");
                    DCK(cudaMemcpy(dst + off, q.data, q.nbytes, cudaMemcpyHostToDevice));
                    DCK(cudaMemcpy(dst + off + q.nbytes, s.data, s.nbytes, cudaMemcpyHostToDevice));
                    off += q.nbytes + s.nbytes;
                }
                DCHECK(off == XB, "expert bytes %zu", off);
            }
            logf_("card %d: %d expert slots (%.2f GB), free before %.2f GB\n", k, ns, ns * XB / 1e9, fr / 1e9);
            if (E->dyn_fp4 && (o.pool_min > 0 || E->borrow)) {   // demote must-resident experts of the lowest ranks into the pool
                int elig = 0, ndem = 0;
                for (int i = 0; i < ns; i++) elig += E->L[cand[i].second / NE].hfmt[cand[i].second % NE] >= 0;
                // R9: every borrowable tail slot must hold an expert with a host copy (evicted / restored per prefill)
                // R11: with --placement-in the borrowable tail always gets its copies (a check's residency must not
                // depend on the host RAM budget at load; ~92 experts = 1.6 GiB per card beyond the budget at most)
                const bool tail_all = E->borrow && !o.placement_in.empty();
                int nover = 0;
                for (int i = ns - 1; i >= 0 && (elig + ndem < o.pool_min || (E->borrow && i >= ns - c.nborrow)) &&
                                     (dem_left >= (double)XB || (tail_all && i >= ns - c.nborrow)); i--) {
                    int l = cand[i].second / NE, e = cand[i].second % NE;
                    Layer& W = E->L[l];
                    if (W.hfmt[e] >= 0) continue;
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
                    if (W.ck.empty()) W.ck.assign(NE, 0);
                    W.ck[e] = 1;
                    if (W.own.empty()) W.own.assign(NE, 0);
                    W.own[e] = 1;
                    ndem++;
                    nover += dem_left < (double)XB;
                    dem_left -= XB;
                }
                if (nover) logf_("card %d: %d tail experts demoted beyond the host RAM budget (--placement-in: fixed residency)\n", k, nover);
                logf_("card %d: %d must-resident experts demoted into the dynamic pool (FP4 host copies from the "
                      "checkpoint, %.2f GiB)\n", k, ndem, ndem * XB / 1073741824.0);
                if (E->borrow) {
                    // review r9 M3: a tail expert still without a host copy (host RAM budget short) leaves its slot (the
                    // slot stays empty, the expert runs from host RAM via the must-resident degrade path below)
                    int nfree = 0;
                    for (int i = ns - c.nborrow; i < ns; i++) {
                        int l = cand[i].second / NE, e = cand[i].second % NE;
                        if (E->L[l].hfmt[e] >= 0) continue;
                        E->L[l].h_slot[e] = -1;
                        nfree++;
                    }
                    if (nfree) logf_("WARNING card %d: %d tail experts without a host copy (host RAM budget) leave VRAM for "
                                     "the borrowable region (they run on the CPU lane)\n", k, nfree);
                    logf_("card %d: slots %d..%d borrowed by long prefills (%.2f GB)\n", k, ns - c.nborrow, ns - 1,
                          E->borrow_bytes / 1e9);
                }
            }
            if (E->dyn_fp4) {   // pools: after all cards (R9: a layer's pool slots sit on every card)
                DCK(cudaHostAlloc(&c.h_upd, 4096 * 4, cudaHostAllocPortable));
                c.xj = new XJob[XJ_PER_CARD];
                for (int j = 0; j < XJ_PER_CARD; j++) DCK(cudaHostAlloc((void**)&c.xj[j].buf, XJ_BYTES, cudaHostAllocPortable));
            } else if (o.dyn && E->gg && !E->psplit) {   // R16 [dsv4-gguf-iq]: one region per layer (its own expert size)
                size_t fr2, tot2;
                DCK(cudaMemGetInfo(&fr2, &tot2));
                gg_pool_alloc(E, c, fr2 > keep ? fr2 - keep : 0);
                DCK(cudaHostAlloc(&c.h_upd, 4096 * 4, cudaHostAllocPortable));
            } else if (o.dyn) {
                size_t fr2, tot2;
                DCK(cudaMemGetInfo(&fr2, &tot2));
                const size_t XB3 = expert_bytes(E->pfmt);
                int nl = E->psplit ? NL : c.l1 - c.l0;   // R16 pool split: this card holds a share of every layer
                int per = fr2 > keep ? (int)((fr2 - keep) / XB3) / nl : 0;
                c.ndyn = per * nl;
                if (E->psplit) {   // equal bytes per layer, slots by the layer's expert size
                    // review r19 M1: one sizing for any card (a card sized before may be sized again, below)
                    auto psize = [&](Card& c, int k) {
                        DevGuard dgp(c.dev);
                        size_t kp = (size_t)(o.reserve_gb * 1e9) + c.keep_extra;   // (review L7: the re-sizing margin stays with this card; [dsv4-vram-headroom] its own extra)
                        int tries = 0;
                    for (int lzt = 0; lzt < 2; lzt++) {   // [dsv4-ctx-lazy]: a second sizing after mapping the context in full
                        size_t fr2, tot2;
                        DCK(cudaMemGetInfo(&fr2, &tot2));
                    size_t bpl = fr2 > kp ? (fr2 - kp) / NL : 0;
                    // R19 test knob DSV4_POOL_BPL_MB=a,b,c: cap each card's pool bytes per layer (an exactness check across
                    // days needs the same pool when the desktop's VRAM use moved; residency changes the numerics)
                    if (const char* v = getenv("DSV4_POOL_BPL_MB")) {
                        int ki = 0;
                        for (const char* q = v; *q; ki++) {
                            if (ki == k) bpl = std::min(bpl, (size_t)(atof(q) * 1e6));
                            const char* cm = strchr(q, ',');
                            if (!cm) break;
                            q = cm + 1;
                        }
                    }
                    // test hook DSV4_TEST_POOL_SLOTS=n: n slots per layer over all cards together, so runs with another card
                    // count hold the same experts (the text depends on which experts are resident)
                    static const int tsl = getenv("DSV4_TEST_POOL_SLOTS") ? atoi(getenv("DSV4_TEST_POOL_SLOTS")) : 0;   // test: pool slots per layer over all cards
                    DCHECK(tsl % NC == 0, "DSV4_TEST_POOL_SLOTS=%d: a multiple of %d cards", tsl, NC);
                    size_t off = 0;
                    int sidx = 0;
                    for (int l = 0; l < NL; l++) {
                        const size_t xb = expert_bytes(pool_fmt(E, l));
                        c.ploff[l] = off;
                        c.ps0[l] = sidx;
                        c.pnl[l] = (int)(bpl / xb);
                        if (tsl > 0) {
                            DCHECK(c.pnl[l] >= tsl / NC, "card %d: %d of %d test slots fit in layer %d", c.dev, c.pnl[l], tsl / NC, l);
                            c.pnl[l] = tsl / NC;
                        }
                        off += (size_t)c.pnl[l] * xb;
                        sidx += c.pnl[l];
                    }
                    c.ndyn = sidx;
                    if (E->lz && lzt == 0 && !lz_zones(E, c, off)) {   // [dsv4-ctx-lazy] no room to lend: this card maps it all now
                        bool ok = true;
                        size_t base0[12];
                        for (int j = 0; j < 12; j++) base0[j] = c.lzb[j].base;
                        for (auto& b : c.lzb) ok = ok && lz_buf_full(c, b);
                        if (!ok) lz_cap_ctx(E, c, base0, kp);   // [dsv4-rel8-ctxcap] cap the context, never abort (rel7 L6)
                        for (int t = 8; t < 12; t++)
                            DCK(cudaMemcpy((void*)(uintptr_t)c.lzb[t].va, E->lz_rope[t - 8].data(), std::min(c.lzb[t].cap, (size_t)o.maxctx * 32 * 4),
                                           cudaMemcpyHostToDevice));
                        logf_("card %d: pool too small for loan zones: the context buffers are mapped in full (%d positions)\n", c.dev,
                              E->ctx_cap ? E->ctx_cap : o.maxctx);   // review rel8 L5
                        lz_sync_base(E);   // review rel7 M2
                        continue;
                    }
                    bool zn = false;
                    if (!E->lz) zn = vg_zones(E, c, off);   // [dsv4-vram-headroom] the VRAM guard's zones (no peer access)
                    for (int l = 0; l < NL; l++) zn |= c.lz_nmax[l] > 0;
                    bool got = false;
                    if (zn) {   // (the lazy context's loan zones, or the guard's)
                        got = lz_pool_alloc(E, c, off);
                    } else {
                        static std::atomic<int> test_fail{getenv("DSV4_TEST_POOLFAIL") ? atoi(getenv("DSV4_TEST_POOLFAIL")) : 0};
                        void* pp = nullptr;
                        got = test_fail.fetch_sub(1) <= 0 && cudaMalloc(&pp, std::max<size_t>(off, 1)) == cudaSuccess;
                        cudaGetLastError();
                        if (got) {
                            c.dpool = (uint8_t*)pp;
                            if (c.dev >= 0 && c.dev < MAXCARDS) g_mb[c.dev][g_mtag] += (double)std::max<size_t>(off, 1);
                        }
                    }
                    if (!got) {   // [kb-dsv4-load] the VRAM went to another process since the sizing: size again, smaller
                        DCHECK(++tries <= 8, "card %d: the expert pool could not be mapped after 8 sizings (VRAM taken by "
                               "another process while loading)", c.dev);
                        kp += (size_t)512 << 20;   // (a margin more each time)
                        logf_("WARNING card %d: the expert pool (%.2f GB) could not be mapped: VRAM was taken meanwhile; "
                              "sizing it again from the free VRAM now\n", c.dev, off / 1e9);
                        lzt--;
                        continue;
                    }
                    c.dpool_bytes = off;
                    break;
                    }
                    };
                    psize(c, k);
                    per = c.pnl[NL / 2];
                    // R19: the borrowed tail must hold the prefill buffers of a full chunk. Review r19 M1: if this card's
                    // pool cannot, borrowing goes off for the engine (degrade, never abort): every card gets its chunk
                    // buffers, the cards sized so far give the room back from their pools and are sized again
                    // [dsv4-pf12-pfxb]: the prefetch arena goes first (the borrow itself stays)
                    if (E->gborrow && g_pfxa_bytes && c.dpool_bytes < E->borrow_bytes + 256 &&
                        c.dpool_bytes >= borrow_need(E->o.chunk, o.maxctx, false) + 256) {
                        logf_("WARNING card %d: pool %.2f GB too small for the prefill prefetch arena: arena off\n", k,
                              c.dpool_bytes / 1e9);
                        g_pfxa_bytes = 0;
                        E->borrow_bytes = borrow_need(E->o.chunk, o.maxctx);
                    }
                    if (E->gborrow && c.dpool_bytes < E->borrow_bytes + 256) {
                        logf_("WARNING card %d: pool %.2f GB < prefill buffers %.2f GB: workspace borrowing off\n", k,
                              c.dpool_bytes / 1e9, E->borrow_bytes / 1e9);
                        E->gborrow = false;
                        for (int j = 0; j <= k; j++) {
                            Card& cj = E->cards[j];
                            DevGuard dgj(cj.dev);
                            pool_free(cj);   // [dsv4-ctx-lazy] (a VMM pool too)
                        }
                        ws_alloc_big_all(E);   // review r20 L2: every card or none (no stranded buffers)
                        for (int j = 0; j <= k; j++) {
                            Card& cj = E->cards[j];
                            DevGuard dgj(cj.dev);
                            {
                                psize(cj, j);
                                if (j < k) logf_("card %d: pool sized again without borrowing: %d slots, %.2f GB\n", j,
                                                 cj.ndyn, cj.dpool_bytes / 1e9);
                            }
                        }
                        per = c.pnl[NL / 2];
                    }
                } else
                c.dpool = (uint8_t*)dmalloc((size_t)std::max(c.ndyn, 1) * XB3);
                if (!E->psplit)
                for (int l = c.l0; l < c.l1; l++) {
                    Layer& W = E->L[l];
                    for (int i = 0; i < per; i++) W.dpool.push_back((l - c.l0) * per + i);
                    W.dyn_e.assign(per, -1);
                    W.pend_e.assign(per, -1);
                    W.pend_job.assign(per, -1);   // review r7 H1: dyn_apply reads these in both tiers
                    W.pend_t.assign(per, 0);
                    W.pend_ev.resize(per);
                    for (auto& ev : W.pend_ev) DCK(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming));
                }
                DCK(cudaHostAlloc(&c.h_upd, 4096 * 4, cudaHostAllocPortable));
                double pgb = c.ndyn * (double)XB3;   // review re-r N1: per-layer expert sizes in the split layout (GGUF)
                if (E->psplit) {
                    pgb = 0;
                    for (int l = 0; l < NL; l++) pgb += (double)c.pnl[l] * expert_bytes(pool_fmt(E, l));
                }
                logf_("card %d: dynamic tier %d %s slots (%d per layer%s, %.2f GB)\n", k, c.ndyn,
                      E->gg ? "GGUF" : E->pfmt == XF_M23 ? "M23" : "cb3", per, E->psplit ? (E->gg ? " of all 40 at the mid layers" : " of all 40") : "",
                      pgb / 1e9);
            }
        }
        blas_warm(E);   // [dsv4-pf3-lazy]: on the empty pools (scratch), before they are seeded
        ovl_init(E);    // [dsv4-pf8-ovl]
        g_mtag = 10;
        // device slot tables: the owner's routing table (global ids) and every card's local table (R9)
        for (int l = 0; l < NL; l++) {
            Layer& W = E->L[l];
            {
                DevGuard dg(E->cards[W.card].dev);
                DCK(cudaMemcpy(W.d_slot, W.h_slot.data(), NE * 4, cudaMemcpyHostToDevice));
            }
            for (int k = 0; k < NC; k++) {
                if (!W.d_ls[k]) continue;
                std::vector<int> t(NE, -1);
                for (int e = 0; e < NE; e++)
                    if (W.h_slot[e] >= 0 && gs_card(W.h_slot[e]) == k) t[e] = gs_idx(W.h_slot[e]);
                DevGuard dg(E->cards[k].dev);
                DCK(cudaMemcpy(W.d_ls[k], t.data(), NE * 4, cudaMemcpyHostToDevice));
            }
        }
        if (E->psplit) {   // review r16 L5: no pool slot on any card: no split (no empty exchanges every layer)
            int tot = 0;
            for (int k = 0; k < NC; k++) tot += E->cards[k].ndyn;
            if (!tot) {
                // the engine cannot back out of a partially initialized six-rank model: fail as for a load-time OOM
                if (NC == 6)
                    throw CardsRefused("DSV4_NC=6: no expert pool slots on any GPU after sizing (check free VRAM, --reserve and DSV4_POOL_BPL_MB)");
                if (E->gborrow) {   // review r19 M1: degrade (chunk buffers allocated, borrowing off), never abort
                    E->gborrow = false;
                    logf_("WARNING no pool slots on any card: workspace borrowing off\n");
                    ws_alloc_big_all(E);
                }
                E->psplit = false;
                logf_("pool split off: no pool slots on any card\n");
            }
        }
        if (E->psplit) {   // R16: layer l's pool = slots on every card, interleaved card by card (seeding spreads the load)
            for (int l = 0; l < NL; l++) {
                Layer& W = E->L[l];
                int mx = 0;
                for (int k = 0; k < NC; k++) mx = std::max(mx, E->cards[k].pnl[l]);
                for (int i = 0; i < mx; i++)
                    for (int k = 0; k < NC; k++)
                        if (i < E->cards[k].pnl[l]) W.dpool.push_back(k * GS + E->cards[k].ps0[l] + i);
                const size_t n = W.dpool.size();
                W.dyn_e.assign(n, -1);
                W.pend_e.assign(n, -1);
                W.pend_job.assign(n, -1);
                W.pend_t.assign(n, 0);
                W.pend_m.assign(n, -1);       // [dsv4-rel-xswap]
                W.pend_h.assign(n, nullptr);
                W.pend_ev.resize(n);
                for (size_t i = 0; i < n; i++) {   // on the slot's card (its copy stream records it)
                    DevGuard dg(E->cards[gs_card(W.dpool[i])].dev);
                    DCK(cudaEventCreateWithFlags(&W.pend_ev[i], cudaEventDisableTiming));
                }
            }
        }
        E->swap = E->o.swap && E->dyn_fp4;
        if (!E->swap && !E->gg && E->o.dyn && E->o.dyn_margin_set)   // re-review N5 (R20: the GGUF pool takes it)
            logf_("warning: --dyn-margin applies to the swap tier only (swap off here): ignored\n");
        if (E->dyn_fp4) {   // pool of each layer = its slots holding an expert with an FP4 host copy
            std::vector<int> np(NC, 0);
            for (int l = 0; l < NL; l++) {
                Layer& W = E->L[l];
                W.inpool.assign(NE, 0);
                for (int e = 0; e < NE; e++)   // R13 swap tier: the experts without a host copy too (never in the tail)
                    if (W.h_slot[e] >= 0 && (W.hfmt[e] >= 0 || (E->swap && !in_tail(E, W.h_slot[e])))) {   // pack D: cb3-host experts too (FP4 from NVMe)
                        W.dpool.push_back(W.h_slot[e]);
                        W.dyn_e.push_back(e);
                        W.inpool[e] = 1;
                        W.score[e] = 3.f;   // review r4 M3: the converter's hot set is not churned at the start
                        np[gs_card(W.h_slot[e])]++;
                    }
                W.pend_e.assign(W.dpool.size(), -1);
                W.pend_job.assign(W.dpool.size(), -1);
                W.pend_t.assign(W.dpool.size(), 0);
                W.pend_m.assign(W.dpool.size(), -1);
                W.pend_h.assign(W.dpool.size(), nullptr);
                W.pend_ev.resize(W.dpool.size());
                for (size_t i = 0; i < W.dpool.size(); i++) {   // on the slot's card (its copy stream records it)
                    DevGuard dg(E->cards[gs_card(W.dpool[i])].dev);
                    DCK(cudaEventCreateWithFlags(&W.pend_ev[i], cudaEventDisableTiming));
                }
            }
            for (int k = 0; k < NC; k++)
                logf_("card %d: dynamic FP4 tier: %d of the %d slots reassignable\n", k, np[k], E->cards[k].used_slots);
        }
        logf_("hot experts loaded in %.1f s\n", ms_since(t1) / 1e3);
    }
