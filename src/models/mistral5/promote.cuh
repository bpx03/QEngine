// Online dynamic hot-expert promotion for multi-card runs with cold experts in host RAM (M5_PROMOTE=1, default off):
// Tracks live GPU routing frequency per MoE layer (`Layer::hits`) in Gather (decode) and k_pf_plan (prefill),
// then periodically swaps hot cold-RAM experts (`>= hot_vram`) with cool VRAM experts (`< hot_vram`) between decode steps
// symmetrically across `ew1`, `ew2`, `lo1`, `lo2`, router gate rows (`rd`, on every card including replicated prefill copies),
// router biases, `M5_COLD_FOLLOW` keep tables (`KeepL`), hit counters, and `perm_ids`.
// Zero kernel indirection, zero CUDA graph invalidation, zero TTFT impact, and mathematically identical MoE output. Piece of engine.cu.

void Engine::Impl::promo_init() {
    if constexpr (XTAB) return;
    hot_vram = NEXP;
    for (int r = 0; r < NG; r++) hot_vram = std::min(hot_vram, NEXP - ncold[r]);
    if (!cfg.promote || hot_vram <= 0 || hot_vram >= NEXP) return;

    // Allocate per-MoE-layer hit counters on card 0, tie-break tables on every card, and reusable expert swap scratch on every card
    u64 max_eb = 0;
    for (int r = 0; r < NG; r++) {
        for (size_t bi = 0; bi < blocks.size(); bi++) {
            if (blocks[bi].ffn != 'E') continue;
            max_eb = std::max(max_eb, std::max(c[r].L[bi].ew1.bytes(), c[r].L[bi].ew2.bytes()));
        }
    }
    if (!max_eb) return;

    std::array<unsigned short, NEXP> id_init;
    for (int e = 0; e < NEXP; e++) id_init[e] = (unsigned short)e;

    par(NG, [&](int r) {
        Card& k = c[r];
        k.use();
        promo_tmp[r] = k.mal<char>(max_eb);
        for (size_t bi = 0; bi < blocks.size(); bi++) {
            if (blocks[bi].ffn != 'E') continue;
            if (r == 0) k.L[bi].hits = k.mal<unsigned>(NEXP, true);
            k.L[bi].tie = k.mal<unsigned short>(NEXP);
            k.L[bi].inv_tie = k.mal<unsigned short>(NEXP);
            CU(cudaMemcpy(k.L[bi].tie, id_init.data(), NEXP * sizeof(unsigned short), cudaMemcpyHostToDevice));
            CU(cudaMemcpy(k.L[bi].inv_tie, id_init.data(), NEXP * sizeof(unsigned short), cudaMemcpyHostToDevice));
        }
    });

    // Populate host mirrors of router rows (`rd_host`), biases (`bias_host`), and tie-break maps
    bool has_keep = false;
    for (size_t bi = 0; bi < blocks.size(); bi++) {
        if (blocks[bi].ffn != 'E') continue;
        rd_host[bi].resize((size_t)NEXP * H);
        for (int g = 0; g < NG; g++) {
            c[g].use();
            CU(cudaMemcpy(rd_host[bi].data() + (size_t)RTR0[g] * H, c[g].L[bi].rd.p,
                          (size_t)RTR[g] * H * sizeof(bf16), cudaMemcpyDeviceToHost));
            if (c[g].L[bi].keep.k) has_keep = true;
        }
        c[0].use();
        CU(cudaMemcpy(bias_host[bi].data(), c[0].L[bi].bias, NEXP * sizeof(float), cudaMemcpyDeviceToHost));
        tie_host[bi] = id_init;
        inv_tie_host[bi] = id_init;
        hits_host[bi].fill(0);
    }
    const bool rd_all = pf && pf->owns;
    fprintf(stderr, "mistral5: online hot-expert promotion enabled (hot=%d/%d VRAM, every=%d tok, max=%d/layer, margin=%d, router=%s, follow_clear=%s; M5_PROMOTE=1)\n",
            hot_vram, NEXP, cfg.promote_every, cfg.promote_max, cfg.promote_margin,
            rd_all ? "all-cards" : "owner", has_keep ? "on" : "off");
}

int Engine::Impl::promote_hot_experts(bool force) {
    if constexpr (XTAB) return 0;
    if (!cfg.promote || promo_blocked || hot_vram <= 0 || hot_vram >= NEXP || dead || last.open) return 0;
    if (!force && promo_toks < cfg.promote_every) return 0;
    promo_toks = 0;

    const double t0 = now_s();
    sync_all();

    auto owner_of = [](int e, int& local_r) -> int {
        for (int g = 0; g < NG; g++) {
            if (e >= RTR0[g] && e < RTR0[g] + RTR[g]) {
                local_r = e - RTR0[g];
                return g;
            }
        }
        local_r = 0;
        return 0;
    };

    const bool rd_all = pf && pf->owns;
    int total_swaps = 0;
    uint64_t sum_hot = 0, sum_cold = 0;
    std::vector<std::pair<int, int>> pairs;
    pairs.reserve(cfg.promote_max);

    // Read all hit counters from card 0 first
    c[0].use();
    for (size_t bi = 0; bi < blocks.size(); bi++) {
        if (blocks[bi].ffn != 'E' || !c[0].L[bi].hits) continue;
        CU(cudaMemcpyAsync(hits_host[bi].data(), c[0].L[bi].hits, NEXP * sizeof(unsigned), cudaMemcpyDeviceToHost, c[0].s));
    }
    CU(cudaStreamSynchronize(c[0].s));

    for (size_t bi = 0; bi < blocks.size(); bi++) {
        if (blocks[bi].ffn != 'E' || !c[0].L[bi].hits) continue;
        auto& h = hits_host[bi];
        unsigned max_h = 0;
        for (int e = 0; e < hot_vram; e++) { sum_hot += h[e]; if (h[e] > max_h) max_h = h[e]; }
        for (int e = hot_vram; e < NEXP; e++) { sum_cold += h[e]; if (h[e] > max_h) max_h = h[e]; }

        promote_pick(h.data(), NEXP, hot_vram, cfg.promote_max, cfg.promote_margin, pairs);
        int swaps = 0;
        uint64_t rd_bytes[NG];
        for (int g = 0; g < NG; g++) rd_bytes[g] = c[g].L[bi].rd.bytes();

        for (const auto& [eh, ec] : pairs) {
            // 1. Swap expert weights (ew1, ew2, and INT8 prefill scales lo1/lo2) on every card
            for (int r = 0; r < NG; r++) {
                Card& cd = c[r];
                Layer& l = cd.L[bi];
                cd.use();
                const u64 b1 = l.ew1.bytes(), b2 = l.ew2.bytes();
                CU(cudaMemcpyAsync(promo_tmp[r], l.ew1.p + eh * b1, b1, cudaMemcpyDeviceToDevice, cd.s));
                CU(cudaMemcpyAsync(l.ew1.p + eh * b1, l.ew1.p + ec * b1, b1, cudaMemcpyDeviceToDevice, cd.s));
                CU(cudaMemcpyAsync(l.ew1.p + ec * b1, promo_tmp[r], b1, cudaMemcpyDeviceToDevice, cd.s));
                CU(cudaMemcpyAsync(promo_tmp[r], l.ew2.p + eh * b2, b2, cudaMemcpyDeviceToDevice, cd.s));
                CU(cudaMemcpyAsync(l.ew2.p + eh * b2, l.ew2.p + ec * b2, b2, cudaMemcpyDeviceToDevice, cd.s));
                CU(cudaMemcpyAsync(l.ew2.p + ec * b2, promo_tmp[r], b2, cudaMemcpyDeviceToDevice, cd.s));
                if (l.lo1) {
                    const u64 l1 = ER[r], l2 = LAT;
                    CU(cudaMemcpyAsync(promo_tmp[r], l.lo1 + eh * l1, l1, cudaMemcpyDeviceToDevice, cd.s));
                    CU(cudaMemcpyAsync(l.lo1 + eh * l1, l.lo1 + ec * l1, l1, cudaMemcpyDeviceToDevice, cd.s));
                    CU(cudaMemcpyAsync(l.lo1 + ec * l1, promo_tmp[r], l1, cudaMemcpyDeviceToDevice, cd.s));
                    CU(cudaMemcpyAsync(promo_tmp[r], l.lo2 + eh * l2, l2, cudaMemcpyDeviceToDevice, cd.s));
                    CU(cudaMemcpyAsync(l.lo2 + eh * l2, l.lo2 + ec * l2, l2, cudaMemcpyDeviceToDevice, cd.s));
                    CU(cudaMemcpyAsync(l.lo2 + ec * l2, promo_tmp[r], l2, cudaMemcpyDeviceToDevice, cd.s));
                }
            }

            // 2. Swap bias on host mirror and push async H2D to every card
            std::swap(bias_host[bi][eh], bias_host[bi][ec]);
            for (int r = 0; r < NG; r++) {
                c[r].use();
                CU(cudaMemcpyAsync(c[r].L[bi].bias + eh, &bias_host[bi][eh], sizeof(float), cudaMemcpyHostToDevice, c[r].s));
                CU(cudaMemcpyAsync(c[r].L[bi].bias + ec, &bias_host[bi][ec], sizeof(float), cudaMemcpyHostToDevice, c[r].s));
            }

            // 3. Swap plain row-major BF16 router rows in rd_host and push async H2D to owner (or every card when prefill replicates rd via load_owner)
            bf16* row_h = rd_host[bi].data() + (size_t)eh * H;
            bf16* row_c = rd_host[bi].data() + (size_t)ec * H;
            for (int j = 0; j < H; j++) std::swap(row_h[j], row_c[j]);
            int rh = 0, rc = 0;
            const int gh = owner_of(eh, rh), gc = owner_of(ec, rc);
            if (rd_all) {
                for (int r = 0; r < NG; r++) {
                    c[r].use();
                    const u64 oh = promote_rd_offset(r, gh, NG, rd_bytes, rh, H, sizeof(bf16));
                    const u64 oc = promote_rd_offset(r, gc, NG, rd_bytes, rc, H, sizeof(bf16));
                    CU(cudaMemcpyAsync(c[r].L[bi].rd.p + oh, row_h, (size_t)H * sizeof(bf16), cudaMemcpyHostToDevice, c[r].s));
                    CU(cudaMemcpyAsync(c[r].L[bi].rd.p + oc, row_c, (size_t)H * sizeof(bf16), cudaMemcpyHostToDevice, c[r].s));
                }
            } else {
                c[gh].use();
                CU(cudaMemcpyAsync(c[gh].L[bi].rd.p + (size_t)rh * H * sizeof(bf16), row_h, (size_t)H * sizeof(bf16), cudaMemcpyHostToDevice, c[gh].s));
                c[gc].use();
                CU(cudaMemcpyAsync(c[gc].L[bi].rd.p + (size_t)rc * H * sizeof(bf16), row_c, (size_t)H * sizeof(bf16), cudaMemcpyHostToDevice, c[gc].s));
            }

            // 4. Swap hit counts, tie-break permutation tables, and checkpoint-ID permutation table
            std::swap(h[eh], h[ec]);
            std::swap(tie_host[bi][eh], tie_host[bi][ec]);
            inv_tie_host[bi][tie_host[bi][eh]] = (unsigned short)eh;
            inv_tie_host[bi][tie_host[bi][ec]] = (unsigned short)ec;
            if (has_perm[bi]) std::swap(perm_ids[bi][eh], perm_ids[bi][ec]);
            swaps++;
        }

        // 5. Push updated tie-break tables and invalidate M5_COLD_FOLLOW's kept-expert cache table for any swapped layer
        if (swaps > 0) {
            for (int r = 0; r < NG; r++) {
                c[r].use();
                CU(cudaMemcpyAsync(c[r].L[bi].tie, tie_host[bi].data(), NEXP * sizeof(unsigned short), cudaMemcpyHostToDevice, c[r].s));
                CU(cudaMemcpyAsync(c[r].L[bi].inv_tie, inv_tie_host[bi].data(), NEXP * sizeof(unsigned short), cudaMemcpyHostToDevice, c[r].s));
                if (c[r].L[bi].keep.k) CU(cudaMemsetAsync(c[r].L[bi].keep.k, 255, sizeof(KeepL), c[r].s));
            }
        }

        // Gentle exponential decay so the cache adapts cleanly across topic/language shifts
        bool decayed = false;
        if (max_h > 4096u) {
            for (unsigned& x : h) x >>= 1;
            decayed = true;
        }
        if (swaps > 0 || decayed) {
            c[0].use();
            CU(cudaMemcpyAsync(c[0].L[bi].hits, h.data(), NEXP * sizeof(unsigned), cudaMemcpyHostToDevice, c[0].s));
        }
        total_swaps += swaps;
    }

    sync_all();
    promo_passes++;
    promo_swaps += total_swaps;
    if (cfg.promote_log) {
        const uint64_t tot = sum_hot + sum_cold;
        fprintf(stderr, "mistral5: promote pass %lld: swapped %d experts in %.1f ms (VRAM hit rate %.1f%%, hot=%llu cold=%llu)\n",
                promo_passes, total_swaps, (now_s() - t0) * 1e3,
                tot ? 100.0 * (double)sum_hot / (double)tot : 100.0,
                (unsigned long long)sum_hot, (unsigned long long)sum_cold);
    }
    return total_swaps;
}

void Engine::Impl::maybe_promote(int n_toks, bool force) {
    if constexpr (XTAB) return;
    if (!cfg.promote || promo_blocked || hot_vram <= 0 || hot_vram >= NEXP || dead) return;
    promo_toks += std::max(0, n_toks);
    if (force || promo_toks >= cfg.promote_every) promote_hot_experts(force);
}

int Engine::promote_hot_experts(bool force) { return m->promote_hot_experts(force); }
void Engine::maybe_promote(int n_toks, bool force) { m->maybe_promote(n_toks, force); }
