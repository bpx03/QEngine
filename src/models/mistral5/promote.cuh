// Online dynamic hot-expert promotion for 2-card (or cold-expert) runs:
// Tracks live GPU routing frequency per MoE layer (`Layer::hits`) in Gather (decode) and k_pf_plan (prefill),
// then periodically swaps hot cold-RAM experts (`>= hot_vram`) with cool VRAM experts (`< hot_vram`)
// symmetrically across `ew1`, `ew2`, `lo1`, `lo2`, `rd` (router gate row), `bias`, `hits`, and `perm_ids`.
// Zero kernel indirection, zero CUDA graph invalidation, and mathematically identical MoE output. Piece of engine.cu.

void Engine::Impl::promo_init() {
    hot_vram = NEXP;
    for (int r = 0; r < NG; r++) hot_vram = std::min(hot_vram, NEXP - ncold[r]);
    if (!cfg.promote || hot_vram <= 0 || hot_vram >= NEXP) return;

    // Allocate per-MoE-layer hit counters on card 0 and reusable expert swap scratch on every card
    u64 max_eb = 0;
    for (size_t bi = 0; bi < blocks.size(); bi++) {
        if (blocks[bi].ffn != 'E') continue;
        max_eb = std::max(max_eb, std::max(c[0].L[bi].ew1.bytes(), c[0].L[bi].ew2.bytes()));
    }
    if (!max_eb) return;

    par(NG, [&](int r) {
        Card& k = c[r];
        k.use();
        promo_tmp[r] = k.mal<char>(max_eb);
        if (r == 0) {
            for (size_t bi = 0; bi < blocks.size(); bi++) {
                if (blocks[bi].ffn == 'E') k.L[bi].hits = k.mal<unsigned>(NEXP, true);
            }
        }
    });

    // Populate host mirrors of router rows (`rd_host`) and biases (`bias_host`) for async H2D swaps
    for (size_t bi = 0; bi < blocks.size(); bi++) {
        if (blocks[bi].ffn != 'E') continue;
        rd_host[bi].resize((size_t)NEXP * H);
        for (int g = 0; g < NG; g++) {
            c[g].use();
            CU(cudaMemcpy(rd_host[bi].data() + (size_t)RTR0[g] * H, c[g].L[bi].rd.p,
                          (size_t)RTR[g] * H * sizeof(bf16), cudaMemcpyDeviceToHost));
        }
        c[0].use();
        CU(cudaMemcpy(bias_host[bi].data(), c[0].L[bi].bias, NEXP * sizeof(float), cudaMemcpyDeviceToHost));
        hits_host[bi].fill(0);
    }
    fprintf(stderr, "mistral5: online hot-expert promotion enabled (hot=%d/%d VRAM, every=%d tok, max=%d/layer, margin=%d; M5_PROMOTE=1)\n",
            hot_vram, NEXP, cfg.promote_every, cfg.promote_max, cfg.promote_margin);
}

int Engine::Impl::promote_hot_experts(bool force) {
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

    int total_swaps = 0;
    uint64_t sum_hot = 0, sum_cold = 0;
    std::vector<int> cold_e, hot_e;
    cold_e.reserve(NEXP);
    hot_e.reserve(NEXP);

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
        cold_e.clear();
        hot_e.clear();
        for (int e = 0; e < hot_vram; e++) {
            sum_hot += h[e];
            if (h[e] > max_h) max_h = h[e];
            hot_e.push_back(e);
        }
        for (int e = hot_vram; e < NEXP; e++) {
            sum_cold += h[e];
            if (h[e] > max_h) max_h = h[e];
            if (h[e] > 0) cold_e.push_back(e);
        }

        int swaps = 0;
        if (!cold_e.empty()) {
            std::sort(cold_e.begin(), cold_e.end(), [&](int a, int b) { return h[a] > h[b]; });
            std::sort(hot_e.begin(), hot_e.end(), [&](int a, int b) { return h[a] < h[b]; });
            const int lim = std::min({(int)cold_e.size(), (int)hot_e.size(), cfg.promote_max});
            for (int k = 0; k < lim; k++) {
                const int ec = cold_e[k], eh = hot_e[k];
                if (h[ec] <= h[eh] + (unsigned)cfg.promote_margin) break;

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

                // 3. Swap plain row-major BF16 router rows in rd_host and push async H2D to owner cards
                bf16* row_h = rd_host[bi].data() + (size_t)eh * H;
                bf16* row_c = rd_host[bi].data() + (size_t)ec * H;
                for (int j = 0; j < H; j++) std::swap(row_h[j], row_c[j]);
                int rh = 0, rc = 0;
                const int gh = owner_of(eh, rh), gc = owner_of(ec, rc);
                c[gh].use();
                CU(cudaMemcpyAsync(c[gh].L[bi].rd.p + (size_t)rh * H * sizeof(bf16), row_h,
                                   (size_t)H * sizeof(bf16), cudaMemcpyHostToDevice, c[gh].s));
                c[gc].use();
                CU(cudaMemcpyAsync(c[gc].L[bi].rd.p + (size_t)rc * H * sizeof(bf16), row_c,
                                   (size_t)H * sizeof(bf16), cudaMemcpyHostToDevice, c[gc].s));

                // 4. Swap hit counts and checkpoint-ID permutation table
                std::swap(h[eh], h[ec]);
                if (has_perm[bi]) std::swap(perm_ids[bi][eh], perm_ids[bi][ec]);
                swaps++;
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
    if (!cfg.promote || promo_blocked || hot_vram <= 0 || hot_vram >= NEXP || dead) return;
    promo_toks += std::max(0, n_toks);
    if (force || promo_toks >= cfg.promote_every) promote_hot_experts(force);
}

int Engine::promote_hot_experts(bool force) { return m->promote_hot_experts(force); }
void Engine::maybe_promote(int n_toks, bool force) { m->maybe_promote(n_toks, force); }
