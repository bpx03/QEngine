// DSV4 engine: tier reports and reset. Lines 5741-5947 of src/dsv4/dsv4.cu before the R5 split.
// Holds: print_memory, rec_dump, tail_readahead, tier_snapshot, lane_prof, tier_reset, seq_stats_flush.
// A piece of engine.cu, included there inside namespace dsv4 after load.cuh; not a standalone header.
void print_memory(Engine* E) {
    for (auto& c : E->cards) {
        DCK(cudaSetDevice(c.dev));
        size_t fr, tot;
        DCK(cudaMemGetInfo(&fr, &tot));
        int nh = 0;
        for (int l = c.l0; l < c.l1; l++)
            for (int e = 0; e < NE; e++) nh += E->L[l].h_slot[e] >= 0;
        logf_("card %d: used %.2f GB of %.2f, free %.2f; layers %d..%d; resident experts %d\n", c.dev,
              (tot - fr) / 1e9, tot / 1e9, fr / 1e9, c.l0, c.l1 - 1, nh);
        double sum = 0;   // R9 VRAM audit
        for (int t = 1; t < NMTAG; t++) sum += g_mb[c.dev][t];
        std::string line;
        char b[96];
        snprintf(b, sizeof b, "  %s %.3f", MTAG[0], ((double)(tot - fr) - sum) / 1e9);
        line += b;
        for (int t = 1; t < NMTAG; t++) {
            snprintf(b, sizeof b, " | %s %.3f", MTAG[t], g_mb[c.dev][t] / 1e9);
            line += b;
        }
        logf_("card %d VRAM GB:%s\n", c.dev, line.c_str());
    }
}

static void fut_dump();
static void rec_dump() {
    if (!g_rec_x || g_rec_hi < g_rec_lo) return;
    const int n = std::min(REC_T, g_rec_hi - g_rec_lo + 1), s0 = g_rec_hi - n + 1;
    char nm[512];
    snprintf(nm, sizeof nm, "%s_%d.bin", g_rec, g_rec_k++);
    FILE* f = fopen(nm, "wb");
    if (f) {
        int hd[4] = {n, s0, (int)sizeof(RecRow), REC_T};
        fwrite(hd, 4, 4, f);
        for (int i = 0; i < n; i++) fwrite(&g_rec_rows[(size_t)((s0 + i) % REC_T) * NL], sizeof(RecRow), NL, f);
        for (int i = 0; i < n; i++) fwrite(g_rec_x + (size_t)((s0 + i) % REC_T) * NL * 2 * D, 2, (size_t)NL * 2 * D, f);
        fclose(f);
        logf_("predictor records: %d positions (from %d) -> %s\n", n, s0, nm);
    }
    g_rec_lo = 1 << 30;
    g_rec_hi = -1;
}
static void dacc_score(Engine* E);
// [dsv4-rel-tierreset] (coordinator 11-14): greedy text must not depend on earlier requests of the same process; the
// dynamic tier's residency is history, and the GPU pool and the CPU lane are not bit-identical per expert. Snapshot
// the GGUF pool's state after the load; tier_reset() puts it back (changed slots re-copied from their host copies,
// the LFU scores / miss times / clock restored). Synchronous; GGUF split pool only (else a no-op)
// [dsv4-rel-load128] (coordinator 11-14: ld2's prefill 26.8 -> 39.8 s): the experts with neither a host copy nor a
// VRAM slot are read through the GGUF mapping (the lane, the prefill's re-pack); the loader dropped the files' pages.
// Ask the kernel to read them ahead (MADV_WILLNEED: the syscall runs inside create, the reads mostly after) right after the load, hottest first, within
// MemAvailable - 8 GiB - 2 GiB (page cache stays reclaimable). DSV4_NOTAILRA=1: off
static void tail_readahead(Engine* E) {
    if (!E->gm || getenv("DSV4_NOTAILRA")) return;
    std::vector<std::tuple<int, int, int>> tl;   // (rank, l, e)
    for (int l = 0; l < NL; l++) {
        const Layer& W = E->L[l];
        for (int e = 0; e < NE; e++)
            if (W.hfmt[e] >= 0 && !W.hx[e] && W.h_dslot[e] < 0 && W.h_slot[e] < 0) tl.push_back({W.rank[e], l, e});
    }
    if (tl.empty()) return;
    std::sort(tl.begin(), tl.end());
    const double av = mem_avail_gib();
    double budget = (av - 10.0) * 1073741824.0, done = 0;
    const long pg = sysconf(_SC_PAGESIZE);
    int n = 0;
    for (auto& [rk, l, e] : tl) {
        size_t tot = 0;
        for (int m = 0; m < 3; m++) {
            size_t nb;
            const uint8_t* p = E->gg->m.expert_slice(*E->gg->m.expert_tensor(l, m), e, &nb);
            if (!p) continue;
            tot += nb;
        }
        if (done + (double)tot > budget) break;
        for (int m = 0; m < 3; m++) {
            size_t nb;
            const uint8_t* p = E->gg->m.expert_slice(*E->gg->m.expert_tensor(l, m), e, &nb);
            if (!p) continue;
            uint8_t* a = (uint8_t*)((uintptr_t)p & ~(uintptr_t)(pg - 1));
            madvise(a, (size_t)(p + nb - a), MADV_WILLNEED);
        }
        done += (double)tot;
        n++;
    }
    logf_("copy-less cold tail: %d of %zu experts (%.2f GiB) read ahead into the page cache (MemAvailable %.1f GiB)\n", n,
          tl.size(), done / 1073741824.0, av);
}
static void tier_snapshot(Engine* E) {
    if (!E->gg || !E->psplit || !E->o.dyn) return;
    for (auto& W : E->L) {
        W.seed_e = W.dyn_e;
        W.seed_score.assign(W.score.begin(), W.score.end());
        W.seed_score_t = W.score_t;
        W.seed_miss_t = W.miss_t;
    }
    E->seed_dc = E->dyn_clock;
    E->seed_swap_credit = E->swap_credit;
    E->seed_swap_t = E->swap_t;
    E->seed_nv_credit = E->nv_credit;
    E->seed_nv_t = E->nv_t;
    E->seed_card_nv.clear();
    for (auto& c : E->cards) E->seed_card_nv.push_back({c.nv_credit, c.nv_t});
}
std::string lane_prof(Engine* E, bool reset) { return E->lane.prof_report(reset); }

double tier_reset(Engine* E) {
    // review rel3 M1 / L1: not with the swap tier; said once
    if (!E->gg || !E->psplit || !E->o.dyn || E->gswap || E->seed_card_nv.empty()) {
        static bool said = false;
        if (!said) logf_("tier reset: not available in this configuration (GGUF split pool, no swap)\n");
        said = true;
        return -1;
    }
    auto t0 = clk::now();
    cap_wait(E);
    lz_shrink(E, true);   // [dsv4-ctx-lazy] the seeds' slots back first (lent ones are skipped below otherwise)
    for (auto& c : E->cards) {
        DevGuard dg(c.dev);
        DCK(cudaDeviceSynchronize());
    }
    int nch = 0;
    for (auto& W : E->L) {   // pending admissions dropped (their copies are done after the sync)
        Card& c = E->cards[W.card];
        for (size_t i = 0; i < W.dpool.size(); i++) {
            if (W.pend_job[i] >= 0) {
                XJob& J = c.xj[W.pend_job[i]];
                while (J.state.load(std::memory_order_acquire) == 1) std::this_thread::sleep_for(std::chrono::microseconds(50));
                J.state.store(0, std::memory_order_release);
                W.pend_job[i] = -1;
            }
            if (W.pend_e[i] >= 0) W.pend_e[i] = -1;
            if (W.dyn_e[i] != W.seed_e[i] && W.dyn_e[i] >= 0) {   // pass 1: the changed slots' experts out
                set_pslot(E, W, W.dyn_e[i], -1);
                W.dyn_e[i] = -1;
            }
        }
    }
    for (auto& c : E->cards) {
        DevGuard dg(c.dev);
        DCK(cudaDeviceSynchronize());   // table updates before the slots are overwritten
    }
    std::vector<uint8_t> tmp;
    for (auto& W : E->L) {   // pass 2: the seeds' bytes back into their slots
        Card& c = E->cards[W.card];
        const size_t XB1 = expert_bytes(pool_fmt(E, W.lid));
        for (size_t i = 0; i < W.dpool.size(); i++) {
            const int e = W.seed_e[i];
            if (W.dyn_e[i] == e || e < 0 || W.pend_e[i] == -4) continue;   // [dsv4-ctx-lazy]: a lent slot stays lent
            Card& sc = pool_card(E, c, W.dpool[i]);
            DevGuard dg(sc.dev);
            if (W.hx[e]) {
                DCK(cudaMemcpyAsync(pool_slot_ptr(E, c, W.lid, W.dpool[i]), W.hx[e], XB1, cudaMemcpyHostToDevice, sc.cp));
                gq8_in(E, W.lid, sc, pool_slot_ptr(E, c, W.lid, W.dpool[i]), sc.cp, "W4 tier reset", W.hx[e]);   // [d14-200-i2a-wire]
            } else {   // a copy-less seed (static, so normally never moved)
                tmp.resize(XB1);
                gg_repack_expert(E, W.lid, e, tmp.data());
                DCK(cudaMemcpy(pool_slot_ptr(E, c, W.lid, W.dpool[i]), tmp.data(), XB1, cudaMemcpyHostToDevice));
                gq8_in_sync(E, W.lid, sc, pool_slot_ptr(E, c, W.lid, W.dpool[i]), "W4 tier reset (re-pack)", tmp.data());
            }
            nch++;
        }
    }
    for (auto& c : E->cards) {
        DevGuard dg(c.dev);
        DCK(cudaDeviceSynchronize());
    }
    for (auto& W : E->L) {   // pass 3: tables, scores, miss times
        for (size_t i = 0; i < W.dpool.size(); i++) {
            const int e = W.seed_e[i];
            if (W.dyn_e[i] == e || e < 0 || W.pend_e[i] == -4) continue;   // [dsv4-ctx-lazy]: a lent slot stays lent
            set_pslot(E, W, e, W.dpool[i]);
            W.dyn_e[i] = e;
        }
        std::copy(W.seed_score.begin(), W.seed_score.end(), W.score.begin());
        W.score_t = W.seed_score_t;
        W.miss_t = W.seed_miss_t;
    }
    E->dyn_clock = E->seed_dc;
    E->swap_credit = E->seed_swap_credit;
    E->swap_t = E->seed_swap_t;
    E->nv_credit = E->seed_nv_credit;
    E->nv_t = E->seed_nv_t;
    for (size_t k = 0; k < E->cards.size(); k++) {
        E->cards[k].nv_credit = E->seed_card_nv[k].first;
        E->cards[k].nv_t = E->seed_card_nv[k].second;
    }
    for (auto& c : E->cards) {
        DevGuard dg(c.dev);
        DCK(cudaDeviceSynchronize());
    }
    const double ms = ms_since(t0);
    logf_("tier reset: %d slots restored in %.1f ms\n", nch, ms);
    return ms;
}
// per-sequence diagnostic reports (opt-in recorders), also when a sequence moves back to its snapshot (review dec4 L6)
static void seq_stats_flush(Engine* E) {
    lk_report(E, "prompt");   // [d14-200-i1-link]
    rec_dump();
    fut_dump();
    dacc_score(E);
}
