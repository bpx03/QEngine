// DSV4 engine: workspace borrowing. Lines 11875-12367 of src/dsv4/dsv4.cu before the R5 split.
// Holds: ck_copy, borrow_ws, ws_carve, ws_alloc_big_all, gborrow_ws, xcone_flush, seed-tier call end (st_end).
// A piece of engine.cu, included there inside namespace dsv4 after head.cuh; not a standalone header.
// R9 workspace borrowing: on = evict the experts of every card's tail slots and carve the chunk-sized prefill buffers
// from them; off = MAXR-row buffers back, the evicted experts copied back from their host copies (FP4)
static void ck_copy(Engine* E, int l, int e, uint8_t* dst, cudaStream_t s) {
    std::string px = "layers." + std::to_string(E->L[l].lid) + ".ffn.experts." + std::to_string(e) + ".";
    size_t off = 0;
    for (const char* wn : {"w1", "w3", "w2"})
        for (const char* kn : {".weight", ".scale"}) {
            const TensorInfo& t = E->stf.get(px + wn + kn);
            DCK(cudaMemcpyAsync(dst + off, t.data, t.nbytes, cudaMemcpyHostToDevice, s));
            off += t.nbytes;
        }
    DCHECK(off == expert_bytes(XF_FP4), "expert bytes %zu", off);
}
// R9 workspace borrowing: on = evict the experts of every card's last slots and carve the prefill buffers for C rows
// from them; off = MAXR-row buffers back, the evicted experts copied back (FP4 host copy, else the checkpoint's FP4
// bytes: review r9 M1). Review r9 M2: the carve is sized by the prompt (C = min(chunk, prompt)), so a short prompt
// evicts / restores a few slots instead of the whole tail. Returns false (nothing changed) if a slot of the region
// holds an expert that cannot be evicted (review r9 H1: walks h_slot, not the pool lists)
static bool gborrow_ws(Engine* E, bool on, int C);
static bool borrow_ws(Engine* E, bool on, int C = 0) {
    if (E->gborrow) return gborrow_ws(E, on, C);
    if (!E->borrow) return false;
    const size_t XB = expert_bytes(XF_FP4);
    if (on) {
        C = std::max(MAXR + 1, std::min(C > 0 ? C : E->o.chunk, E->o.chunk));
        const int nb = (int)((borrow_need(C, E->o.maxctx) + XB - 1) / XB);
        for (auto& c : E->cards) DCHECK(nb <= c.nborrow, "borrow %d > tail %d", nb, c.nborrow);
        auto in_reg = [&](int g) {
            const Card& k = E->cards[gs_card(g)];
            return g >= 0 && gs_idx(g) >= k.used_slots - nb;
        };
        // pre-scan: every expert in the region must sit in a pool slot of its layer and have a host or checkpoint copy
        for (int l = 0; l < NL; l++) {
            Layer& W = E->L[l];
            for (int e = 0; e < NE; e++) {
                if (!in_reg(W.h_slot[e])) continue;
                bool pooled = false;
                for (size_t i = 0; i < W.dpool.size(); i++) pooled |= W.dpool[i] == W.h_slot[e] && W.dyn_e[i] == e;
                if (!pooled || !W.hx[e]) {
                    static bool said = false;
                    if (!said) logf_("WARNING borrowing: layer %d expert %d in the borrowable region is not evictable: prefill "
                                     "runs in rows of %d (slow) this time\n", l, e, MAXR);
                    said = true;
                    return false;
                }
            }
        }
        for (auto& c : E->cards) {
            DevGuard dg(c.dev);
            DCK(cudaDeviceSynchronize());
        }
        E->borrowed.clear();
        for (int l = 0; l < NL; l++) {
            Layer& W = E->L[l];
            for (size_t i = 0; i < W.dpool.size(); i++) {
                const int g = W.dpool[i];
                if (!in_reg(g)) continue;
                if (W.pend_job[i] >= 0) {   // an NVMe read in flight: let the reader finish, drop it
                    XJob& J = E->cards[W.card].xj[W.pend_job[i]];
                    int js;
                    for (auto tw = clk::now(); (js = J.state.load(std::memory_order_acquire)) == 1;) {
                        std::this_thread::sleep_for(std::chrono::microseconds(50));
                        DCHECK(ms_since(tw) < 120000, "NVMe expert read (borrow): no answer for 120 s");   // review r10 L4
                    }
                    J.state.store(0, std::memory_order_release);
                    W.pend_job[i] = -1;
                }
                const int e = W.dyn_e[i];
                if (e >= 0) {
                    set_slot(E, W, e, -1);
                    W.inpool[e] = 0;
                    if (W.bor.empty()) W.bor.assign(NE, 0);
                    W.bor[e] = 1;   // keeps its place in the prefill's accumulation order
                    E->borrowed.push_back({l, (int)i, e});
                }
                W.dyn_e[i] = -1;
                W.pend_e[i] = -2;   // borrowed: neither free nor a victim
            }
        }
        for (int l = 0; l < NL; l++)   // review r9 H1: nothing may point into the region now
            for (int e = 0; e < NE; e++) DCHECK(!in_reg(E->L[l].h_slot[e]), "borrow: layer %d expert %d still in the region", l, e);
        for (auto& c : E->cards) {
            DevGuard dg(c.dev);
            DCK(cudaDeviceSynchronize());   // the table updates ran before the region is overwritten
            uint8_t* p = c.slots + (size_t)(c.used_slots - nb) * XB;
            auto take = [&](size_t b) {
                uint8_t* q = p;
                p += (b + 255) & ~(size_t)255;
                return q;
            };
            const size_t Cs = (size_t)C;
            c.h = (float*)take(Cs * HC * D * 4);
            c.x = (float*)take(Cs * D * 4);
            c.ao = (float*)take(Cs * D * 4);
            c.qr = (float*)take(Cs * QLR * 4);
            c.xb = (bf16*)take(std::max({Cs * 8192, std::min<size_t>(Cs, 512) * 32768, (size_t)MAXR * (32768 + D)}) * 2);
            c.xb_n = std::max({Cs * 8192, std::min<size_t>(Cs, 512) * 32768, (size_t)MAXR * (32768 + D)});
            c.sel = (int*)take(Cs * ITOPK * 4);
            c.cand = take(Cs * (size_t)(E->o.maxctx / CAND_BS + 1));
            c.deq = (bf16*)take((size_t)4096 * 8192 * 2);
            c.w13 = (bf16*)take((size_t)2 * INTER * D * 2);
            c.w2 = (bf16*)take((size_t)D * INTER * 2);
            for (int i = 0; i < NST; i++) c.stage[i] = take(XB);
            DCHECK(p <= c.slots + (size_t)c.used_slots * XB, "borrowed region overflow");
            c.big = true;
        }
        E->borrow_rows = C;
        return true;
    }
    for (auto& c : E->cards) {
        DevGuard dg(c.dev);
        DCK(cudaDeviceSynchronize());
    }
    for (auto& c : E->cards) {
        c.h = c.dws.h; c.x = c.dws.x; c.ao = c.dws.ao; c.qr = c.dws.qr; c.xb = c.dws.xb; c.xb_n = c.dws.xb_n; c.sel = c.dws.sel;
        c.cand = c.dws.cand; c.deq = c.dws.deq; c.w13 = c.dws.w13; c.w2 = c.dws.w2;
        for (int i = 0; i < NST; i++) c.stage[i] = c.dws.stage[i];
        c.big = false;
        c.pfa = nullptr;   // [dsv4-pf12-pfxb]
        c.pfa_bytes = 0;
    }
    E->borrow_rows = 0;
    for (auto [l, i, e] : E->borrowed) {   // copy back: FP4 host copy, else the checkpoint's FP4 bytes (review r9 M1)
        Layer& W = E->L[l];
        Card& k = E->cards[gs_card(W.dpool[i])];
        DevGuard dg(k.dev);
        if (W.hx[e] && W.hfmt[e] == XF_FP4) DCK(cudaMemcpyAsync(slot_ptr(E, W.dpool[i]), W.hx[e], XB, cudaMemcpyHostToDevice, k.cp));
        else ck_copy(E, l, e, slot_ptr(E, W.dpool[i]), k.cp);
    }
    for (auto& c : E->cards) {
        DevGuard dg(c.dev);
        DCK(cudaStreamSynchronize(c.cp));
    }
    for (int l = 0; l < NL; l++) {
        for (auto& pe : E->L[l].pend_e)
            if (pe == -2) pe = -1;
        if (!E->L[l].bor.empty()) std::fill(E->L[l].bor.begin(), E->L[l].bor.end(), 0);
    }
    for (auto [l, i, e] : E->borrowed) {
        Layer& W = E->L[l];
        if (W.h_slot[e] >= 0) continue;   // admitted elsewhere meanwhile
        bool pend = false;   // review r13 H1: an admission of e still pending elsewhere: that one wins
        for (int pe : W.pend_e) pend |= pe == e;
        if (pend) continue;
        set_slot(E, W, e, W.dpool[i]);
        W.inpool[e] = 1;
        W.dyn_e[i] = e;
    }
    E->borrowed.clear();
    return true;
}
// R19 [dsv4-r19-pool] borrowing from the split M23 / GGUF pool: on = evict the experts whose slots overlap the last
// borrow_need(C) bytes of every card's pool (the last layers' regions) and carve the prefill buffers there; off = buffers
// back, the evicted experts copied back from their host copies (= the slot bytes) into the same slots. During the prefill
// an evicted expert keeps its place in the accumulation order (bor) and is staged from its host copy: same bytes, same
// products and order, so the prefill is bit-identical to one without borrowing
static void ws_carve(Card& c, uint8_t* p, size_t C, int maxctx, size_t arena) {
    auto take = [&](size_t b) {
        uint8_t* q = p;
        p += (b + 255) & ~(size_t)255;
        return q;
    };
    c.h = (float*)take(C * HC * D * 4);
    c.x = (float*)take(C * D * 4);
    c.ao = (float*)take(C * D * 4);
    c.qr = (float*)take(C * QLR * 4);
    c.xb = (bf16*)take(std::max({C * 8192, std::min<size_t>(C, 512) * 32768, (size_t)MAXR * (32768 + D)}) * 2);
    c.xb_n = std::max({C * 8192, std::min<size_t>(C, 512) * 32768, (size_t)MAXR * (32768 + D)});
    c.sel = (int*)take(C * ITOPK * 4);
    c.cand = take(C * (size_t)(maxctx / CAND_BS + 1));
    c.deq = (bf16*)take((size_t)4096 * 8192 * 2);
    c.w13 = (bf16*)take((size_t)2 * INTER * D * 2);
    c.w2 = (bf16*)take((size_t)D * INTER * 2);
    for (int i = 0; i < NST; i++) c.stage[i] = take(expert_bytes(XF_FP4));
    c.pfa = arena ? take(arena) : nullptr;   // [dsv4-pf12-pfxb] (borrowed carves only)
    c.pfa_bytes = arena;
}
// review r19 M1: borrowing turned off at load (pool too small): the chunk-sized prefill buffers get their own
// allocation (the borrow layout, one cudaMalloc); without VRAM for them the card keeps its MAXR-row buffers and
// prefill runs in rows of MAXR (degrade, never abort)
// review r20 L2: all cards or none. Every card runs every chunk, so one card without the buffers means rows of MAXR for
// all: the cards that got them give them back (their pools are sized after this), and the failures are counted
static bool ws_alloc_big_all(Engine* E) {
    const size_t nb = borrow_need(E->o.chunk, E->o.maxctx, false);
    std::vector<void*> bp(E->cards.size(), nullptr);
    int nfail = 0;
    for (size_t j = 0; j < E->cards.size(); j++) {
        Card& c = E->cards[j];
        if (c.big) continue;
        DevGuard dg(c.dev);
        if (cudaMalloc(&bp[j], nb) != cudaSuccess) {
            (void)cudaGetLastError();
            bp[j] = nullptr;
            nfail++;
            logf_("WARNING device %d: no VRAM for the prefill chunk buffers (%.2f GB)\n", c.dev, nb / 1e9);
        }
    }
    if (nfail) {
        for (size_t j = 0; j < E->cards.size(); j++)
            if (bp[j]) {
                DevGuard dg(E->cards[j].dev);
                DCK(cudaFree(bp[j]));
            }
        logf_("WARNING prefill chunk buffers missing on %d card(s): given back on the others, prefill runs in rows of %d\n",
              nfail, MAXR);
        return false;
    }
    for (size_t j = 0; j < E->cards.size(); j++) {
        Card& c = E->cards[j];
        if (c.big) continue;
        DevGuard dg(c.dev);
        if (c.dev >= 0 && c.dev < MAXCARDS) g_mb[c.dev][1] += (double)nb;   // VRAM audit: workspaces
        ws_big_carve(E, c, bp[j]);
    }
    return true;
}
static void ws_big_carve(Engine* E, Card& c, void* p) {
    for (void* q : {(void*)c.h, (void*)c.x, (void*)c.ao, (void*)c.qr, (void*)c.xb, (void*)c.sel, (void*)c.cand}) DCK(cudaFree(q));
    ws_carve(c, (uint8_t*)p, (size_t)E->o.chunk, E->o.maxctx);
    c.dws.h = c.h; c.dws.x = c.x; c.dws.ao = c.ao; c.dws.qr = c.qr; c.dws.xb = c.xb; c.dws.xb_n = c.xb_n; c.dws.sel = c.sel; c.dws.cand = c.cand;
    c.dws.deq = c.deq; c.dws.w13 = c.w13; c.dws.w2 = c.w2;
    for (int i = 0; i < NST; i++) c.dws.stage[i] = c.stage[i];
    c.big = true;
}
static bool gborrow_ws(Engine* E, bool on, int C) {
    if (on) {
        C = std::max(MAXR + 1, std::min(C > 0 ? C : E->o.chunk, E->o.chunk));
        // review pf12 M2: a region that only fails because of the prefetch arena is borrowed without it this time
        bool arena = pfxa_need((size_t)C) > 0;
        size_t need = borrow_need(C, E->o.maxctx, arena) + 256;
        for (auto& c : E->cards) DCHECK(need <= c.dpool_bytes, "borrow %zu > pool %zu", need, c.dpool_bytes);
        auto in_reg = [&](int g) {   // the slot's bytes overlap [dpool_bytes - need, dpool_bytes) of its card
            if (g < 0) return false;
            const Card& k = E->cards[gs_card(g)];
            const int idx = gs_idx(g);
            for (int l = NL - 1; l >= 0; l--)
                if (idx >= k.ps0[l] && idx < k.ps0[l] + k.pnl[l])
                    return k.ploff[l] + (size_t)(idx - k.ps0[l] + 1) * expert_bytes(pool_fmt(E, l)) > k.dpool_bytes - need;
            return false;
        };
        // every expert in the region needs its exact host copy. Review r19 H1: walk h_dslot, not the pool lists (a
        // static expert, one without a host copy, is in no list); the seeding and the memory guard keep them out
        // (in_gtail), so this is the last guard only
        for (bool retry = true; retry;) {
            retry = false;
            for (int l = 0; l < NL && !retry; l++) {
                Layer& W = E->L[l];
                for (int e = 0; e < NE; e++)
                    if (in_reg(W.h_dslot[e]) && ((!W.hx[e] && !E->gm) || W.hfmt[e] != pool_fmt(E, l))) {   // [dsv4-rel-ram]: GGUF: the file
                        if (arena) {   // review pf12 M2
                            arena = false;
                            need = borrow_need(C, E->o.maxctx, false) + 256;
                            retry = true;
                            break;
                        }
                        static long nfb = 0;   // review r19 L5: counted, rate-limited
                        if (nfb++ < 3 || nfb % 100 == 0)
                            logf_("WARNING borrowing (%ld times): layer %d expert %d in the borrowed region has no exact host "
                                  "copy: prefill runs in rows of %d this time\n", nfb, l, e, MAXR);
                        return false;
                    }
            }
        }
        lk_borrow(E, true);   // [d14-200-i1-link] review H2: no pull in flight, the ring (it may lie in the region) forgotten
        for (auto& c : E->cards) {
            DevGuard dg(c.dev);
            DCK(cudaDeviceSynchronize());   // pending admission copies into the region are done
        }
        E->borrowed.clear();
        for (int l = 0; l < NL; l++) {
            Layer& W = E->L[l];
            for (size_t i = 0; i < W.dpool.size(); i++) {
                if (!in_reg(W.dpool[i])) continue;
                if (E->lk && W.pend_e[i] == -3) continue;   // [d14-200-i1-link] review H2: a ring slot stays the ring's
                if (W.pend_job[i] >= 0) {   // review rel H1: a GGUF re-pack admission in flight: let the reader finish, drop it
                    XJob& J = E->cards[W.card].xj[W.pend_job[i]];
                    int js;
                    for (auto tw = clk::now(); (js = J.state.load(std::memory_order_acquire)) == 1;) {
                        std::this_thread::sleep_for(std::chrono::microseconds(50));
                        DCHECK(ms_since(tw) < 120000, "GGUF expert re-pack (borrow): no answer for 120 s");
                    }
                    J.state.store(0, std::memory_order_release);   // (a state-3 copy is done: cudaDeviceSynchronize above)
                    W.pend_job[i] = -1;
                }
                if (!W.pend_m.empty() && W.pend_m[i] >= 0) {   // [dsv4-rel-xswap]: a swap's victim D2H is done (synced
                    // above): the victim keeps those bytes as its host copy; the candidate is dropped below
                    W.hx[W.pend_m[i]] = W.pend_h[i];
                    W.pend_m[i] = -1;
                    W.pend_h[i] = nullptr;
                }
                const int e = W.dyn_e[i];
                if (e >= 0) {
                    set_pslot(E, W, e, -1);
                    if (!W.inpool.empty()) W.inpool[e] = 0;
                    if (W.bor.empty()) W.bor.assign(NE, 0);
                    W.bor[e] = 1;
                    E->borrowed.push_back({l, (int)i, e});
                }
                W.dyn_e[i] = -1;
                W.pend_e[i] = -2;   // borrowed (a pending admission into it is dropped): neither free nor a victim
            }
        }
        for (int l = 0; l < NL; l++)
            for (int e = 0; e < NE; e++) DCHECK(!in_reg(E->L[l].h_dslot[e]), "borrow: layer %d expert %d still in the region", l, e);
        for (auto& c : E->cards) {
            DevGuard dg(c.dev);
            DCK(cudaDeviceSynchronize());   // the table updates ran before the region is overwritten
            uint8_t* p = c.dpool + ((c.dpool_bytes - need + 255) & ~(size_t)255);
            ws_carve(c, p, (size_t)C, E->o.maxctx, arena ? pfxa_need((size_t)C) : 0);
            DCHECK(c.stage[NST - 1] + expert_bytes(XF_FP4) <= c.dpool + c.dpool_bytes, "borrowed region overflow");
            DCHECK(!c.pfa || c.pfa + c.pfa_bytes <= c.dpool + c.dpool_bytes, "borrowed prefetch arena overflow");
            c.big = true;
        }
        E->borrow_rows = C;
        return true;
    }
    for (auto& c : E->cards) {
        DevGuard dg(c.dev);
        DCK(cudaDeviceSynchronize());
        c.h = c.dws.h; c.x = c.dws.x; c.ao = c.dws.ao; c.qr = c.dws.qr; c.xb = c.dws.xb; c.xb_n = c.dws.xb_n; c.sel = c.dws.sel;
        c.cand = c.dws.cand; c.deq = c.dws.deq; c.w13 = c.dws.w13; c.w2 = c.dws.w2;
        for (int i = 0; i < NST; i++) c.stage[i] = c.dws.stage[i];
        c.big = false;
        c.pfa = nullptr;   // [dsv4-pf12-pfxb]
        c.pfa_bytes = 0;
    }
    E->borrow_rows = 0;
    for (auto [l, i, e] : E->borrowed) {   // the host copy is the slot's bytes
        Layer& W = E->L[l];
        Card& k = E->cards[gs_card(W.dpool[i])];
        DevGuard dg(k.dev);
        if (!W.hx[e]) {   // [dsv4-rel-ram]: no host copy: re-packed from the GGUF (synchronous, after the prefill)
            static uint8_t* tmp = nullptr;
            if (!tmp) {
                size_t mx = 0;
                for (int l2 = 0; l2 < NL; l2++) mx = std::max(mx, expert_bytes(E->gg->fmt[l2]));
                DCK(cudaHostAlloc((void**)&tmp, mx, cudaHostAllocPortable));
            }
            DCK(cudaStreamSynchronize(k.cp));
            gg_repack_expert(E, l, e, tmp);
            DCK(cudaMemcpyAsync(pool_slot_ptr(E, k, l, W.dpool[i]), tmp, expert_bytes(pool_fmt(E, l)), cudaMemcpyHostToDevice, k.cp));
            gq8_in(E, l, k, pool_slot_ptr(E, k, l, W.dpool[i]), k.cp, "W12 borrow restore (re-pack)", tmp);   // [d14-200-i2a-wire]
            DCK(cudaStreamSynchronize(k.cp));
        } else {
            DCK(cudaMemcpyAsync(pool_slot_ptr(E, k, l, W.dpool[i]), W.hx[e], expert_bytes(pool_fmt(E, l)), cudaMemcpyHostToDevice, k.cp));
            gq8_in(E, l, k, pool_slot_ptr(E, k, l, W.dpool[i]), k.cp, "W12 borrow restore", W.hx[e]);   // [d14-200-i2a-wire]
        }
    }
    // no host wait: every card's eager stream waits for all copy-backs before the table updates below (set_pslot runs
    // its k_set_int on est), so a kernel reads a restored slot only after its bytes landed; the lane's host mirror
    // may say "resident" earlier, which only moves work to the GPU in stream order
    for (auto& k : E->cards) {
        DevGuard dg(k.dev);
        DCK(cudaEventRecord(k.ev_brw, k.cp));
    }
    for (auto& c : E->cards) {
        DevGuard dg(c.dev);
        for (auto& k : E->cards) DCK(cudaStreamWaitEvent(c.est, k.ev_brw, 0));
    }
    for (int l = 0; l < NL; l++) {
        for (auto& pe : E->L[l].pend_e)
            if (pe == -2) pe = -1;
        if (!E->L[l].bor.empty()) std::fill(E->L[l].bor.begin(), E->L[l].bor.end(), 0);
    }
    for (auto [l, i, e] : E->borrowed) {
        Layer& W = E->L[l];
        if (W.h_dslot[e] >= 0) continue;   // seeded elsewhere meanwhile
        bool pend = false;
        for (int pe : W.pend_e) pend |= pe == e;
        if (pend) continue;
        set_pslot(E, W, e, W.dpool[i]);
        if (!W.inpool.empty()) W.inpool[e] = 1;
        W.dyn_e[i] = e;
    }
    E->borrowed.clear();
    lk_borrow(E, false);   // [d14-200-i1-link] pulls again from the next pass
    return true;
}

// [dsv4-vision] kVisTail: lend the vision card's expert-pool tail to a picture's room (the QEngine analogue of Maya's
// lend_tail).  Evicts the pool slots overlapping the vision card's region [dpool_bytes - need_region, dpool_bytes) --
// their experts keep an exact host copy (in_gtail guarantees that for the prefill borrow region, and the guard below
// re-checks it) -- and returns the 256-aligned region start as the room.  vis_tail_give reads the experts back.  The
// prefill workspace pointers are NOT touched (this is not ws_carve): add_image runs while the engine is idle (server
// start_begin, before dsv4_start, QE_MAX_ACTIVE=1), so nothing reads those experts between take and give.
// Returns nullptr (err filled) when borrowing is unavailable; the caller then falls back to cudaMalloc (kVisFree).
static uint8_t* vis_tail_take(Engine* E, size_t need, std::string& err) {
    const int vcard = (int) E->cards.size() - 1;   // the vision card (cards.back(), where the tower loads)
    if (!E->gborrow) { err = "pool-tail borrowing off (needs the expert split / --borrow)"; return nullptr; }
    Card& vc = E->cards[vcard];
    if (vc.dpool == nullptr || vc.dpool_bytes == 0) { err = "the vision card has no expert pool"; return nullptr; }
    const size_t need_region = need + 256;   // +256 so the 256-aligned start still leaves `need` bytes inside the pool
    if (need_region > E->borrow_bytes + 256) {
        err = "room " + std::to_string(need >> 20) + " MiB exceeds the borrowable tail (" + std::to_string(E->borrow_bytes >> 20) + " MiB)";
        return nullptr;
    }
    const size_t region_off = (vc.dpool_bytes - need_region + 255) & ~(size_t) 255;
    auto in_reg = [&](int g) {   // the slot's bytes overlap the vision card's region [region_off, dpool_bytes)
        if (g < 0 || gs_card(g) != vcard) return false;
        const Card& k = E->cards[gs_card(g)];
        const int idx = gs_idx(g);
        for (int l = NL - 1; l >= 0; l--)
            if (idx >= k.ps0[l] && idx < k.ps0[l] + k.pnl[l])
                return k.ploff[l] + (size_t) (idx - k.ps0[l] + 1) * expert_bytes(pool_fmt(E, l)) > region_off;
        return false;
    };
    // every expert in the region needs its exact host copy (the same guard gborrow_ws applies); else fall back
    for (int l = 0; l < NL; l++) {
        Layer& W = E->L[l];
        for (int e = 0; e < NE; e++)
            if (in_reg(W.h_dslot[e]) && ((!W.hx[e] && !E->gm) || W.hfmt[e] != pool_fmt(E, l))) {
                err = "layer " + std::to_string(l) + " expert " + std::to_string(e) + " in the tail has no exact host copy";
                return nullptr;
            }
    }
    lk_borrow(E, true);   // [d14-200-i1-link] review H2 (as gborrow_ws): no pull in flight, the ring (it may lie in the region) forgotten
    for (auto& c : E->cards) { DevGuard dg(c.dev); DCK(cudaDeviceSynchronize()); }   // pending copies into the region done
    E->vis_borrowed.clear();
    for (int l = 0; l < NL; l++) {
        Layer& W = E->L[l];
        for (size_t i = 0; i < W.dpool.size(); i++) {
            if (!in_reg(W.dpool[i])) continue;
            if (E->lk && W.pend_e[i] == -3) continue;   // [d14-200-i1-link] review H2: a ring slot stays the ring's
            if (W.pend_job[i] >= 0) {   // a GGUF re-pack admission in flight: let the reader finish, drop it (as gborrow_ws)
                XJob& J = E->cards[W.card].xj[W.pend_job[i]];
                int js;
                for (auto tw = clk::now(); (js = J.state.load(std::memory_order_acquire)) == 1;) {
                    std::this_thread::sleep_for(std::chrono::microseconds(50));
                    DCHECK(ms_since(tw) < 120000, "GGUF expert re-pack (vision room): no answer for 120 s");
                }
                J.state.store(0, std::memory_order_release);
                W.pend_job[i] = -1;
            }
            if (!W.pend_m.empty() && W.pend_m[i] >= 0) {   // a swap's victim D2H is done: it keeps those bytes as its host copy
                W.hx[W.pend_m[i]] = W.pend_h[i];
                W.pend_m[i] = -1;
                W.pend_h[i] = nullptr;
            }
            const int e = W.dyn_e[i];
            if (e >= 0) {
                set_pslot(E, W, e, -1);
                if (!W.inpool.empty()) W.inpool[e] = 0;
                if (W.bor.empty()) W.bor.assign(NE, 0);
                W.bor[e] = 1;
                E->vis_borrowed.push_back({l, (int) i, e});
            }
            W.dyn_e[i] = -1;
            W.pend_e[i] = -2;   // lent to the vision room: neither free nor a victim
        }
    }
    logf_("[dsv4-vision] room kVisTail: CUDA%d pool tail, %zu MiB at offset %zu, %zu experts lent\n", vcard,
          need_region >> 20, region_off, E->vis_borrowed.size());
    return vc.dpool + region_off;
}

// [dsv4-vision] hand the lent pool tail back: copy the evicted experts' host bytes into their slots and restore the
// pool tables (the restore half of gborrow_ws, minus the workspace-pointer part, which vis_tail_take never touched).
static bool vis_tail_give(Engine* E) {
    if (E->vis_borrowed.empty()) return true;
    for (auto& c : E->cards) { DevGuard dg(c.dev); DCK(cudaDeviceSynchronize()); }
    static uint8_t* vtmp = nullptr;
    for (auto [l, i, e] : E->vis_borrowed) {   // the host copy is the slot's bytes
        Layer& W = E->L[l];
        Card& k = E->cards[gs_card(W.dpool[i])];
        DevGuard dg(k.dev);
        if (!W.hx[e]) {   // no host copy: re-packed from the GGUF (synchronous, after the encode)
            if (!vtmp) {
                size_t mx = 0;
                for (int l2 = 0; l2 < NL; l2++) mx = std::max(mx, expert_bytes(E->gg->fmt[l2]));
                DCK(cudaHostAlloc((void**) &vtmp, mx, cudaHostAllocPortable));
            }
            DCK(cudaStreamSynchronize(k.cp));
            gg_repack_expert(E, l, e, vtmp);
            DCK(cudaMemcpyAsync(pool_slot_ptr(E, k, l, W.dpool[i]), vtmp, expert_bytes(pool_fmt(E, l)), cudaMemcpyHostToDevice, k.cp));
            gq8_in(E, l, k, pool_slot_ptr(E, k, l, W.dpool[i]), k.cp, "W12 vision room restore (re-pack)", vtmp);   // [d14-200-i2a-wire]
            DCK(cudaStreamSynchronize(k.cp));
        } else {
            DCK(cudaMemcpyAsync(pool_slot_ptr(E, k, l, W.dpool[i]), W.hx[e], expert_bytes(pool_fmt(E, l)), cudaMemcpyHostToDevice, k.cp));
            gq8_in(E, l, k, pool_slot_ptr(E, k, l, W.dpool[i]), k.cp, "W12 vision room restore", W.hx[e]);   // [d14-200-i2a-wire]
        }
    }
    // no host wait: each card's eager stream waits for the copy-backs before the table updates (as gborrow_ws)
    for (auto& k : E->cards) { DevGuard dg(k.dev); DCK(cudaEventRecord(k.ev_brw, k.cp)); }
    for (auto& c : E->cards) { DevGuard dg(c.dev); for (auto& k : E->cards) DCK(cudaStreamWaitEvent(c.est, k.ev_brw, 0)); }
    for (int l = 0; l < NL; l++) {
        for (auto& pe : E->L[l].pend_e)
            if (pe == -2) pe = -1;
        if (!E->L[l].bor.empty()) std::fill(E->L[l].bor.begin(), E->L[l].bor.end(), 0);
    }
    for (auto [l, i, e] : E->vis_borrowed) {
        Layer& W = E->L[l];
        if (W.h_dslot[e] >= 0) continue;   // seeded elsewhere meanwhile
        bool pend = false;
        for (int pe : W.pend_e) pend |= pe == e;
        if (pend) continue;
        set_pslot(E, W, e, W.dpool[i]);
        if (!W.inpool.empty()) W.inpool[e] = 1;
        W.dyn_e[i] = e;
    }
    logf_("[dsv4-vision] room kVisTail: %zu experts read back into the pool tail\n", E->vis_borrowed.size());
    E->vis_borrowed.clear();
    lk_borrow(E, false);   // [d14-200-i1-link] pulls again from the next pass (as gborrow_ws)
    return true;
}
static double g_instr_ms = 0;   // [dsv4-pf6-net]
static void snap_finish(Engine* E);
// [dsv4-xcall] the held state is pending (pos < xpend_until: a chunk that skipped layers 21-39 ended less than xcone_need()
// rows ago) and the next use is not a long enough prefill: the held tokens are prefilled again from the start (complete state; rare: a
// cancelled chunked prompt continued otherwise, a decode / teacher-forced run right after a part)
static void xcone_flush(Engine* E, const char* why) {
    if (E->pos >= E->xpend_until) return;
    std::vector<int> t = E->toks;
    logf_("[dsv4] xcall: held prompt part of %zu tokens completed by a re-prefill (%s)\n", t.size(), why);
    const int sr = E->snap_req;   // review L1: a prompt-end snapshot requested for the call that flushes stays requested
    // review L3: the sequence's DSpark bookkeeping survives the flush (as across seq_save / seq_load), and the re-prefill's
    // head row (never used: the caller holds the pending token) takes no draw of the seeded sampler
    const bool d_plain = E->ds_plain, d_probe = E->ds_probe, so = E->samp_on;
    const int d_cnt = E->ds_cnt, d_lk = E->lk_hold;
    const double d_spec = E->ds_ms_spec, d_pl = E->ds_ms_plain, d_wms = E->ds_wms, d_wtok = E->ds_wtok;
    reset(E);
    E->samp_on = false;
    if (!t.empty()) (void)prefill(E, t);
    E->samp_on = so;
    E->ds_plain = d_plain;
    E->ds_probe = d_probe;
    E->ds_cnt = d_cnt;
    E->lk_hold = d_lk;
    E->ds_ms_spec = d_spec;
    E->ds_ms_plain = d_pl;
    E->ds_wms = d_wms;
    E->ds_wtok = d_wtok;
    if (sr >= 0) snap_mark(E, sr);
}
// [d14-200-seedtier] end of a prefill call: the final plan of every layer on the whole histogram (nothing busy now):
// the seeds it still wants are counted by why this call did not copy them; DSV4_SEEDTIER_HOST=n admits the n best of
// them per layer from their host copies (W14: as a W10 admission, async on the slot card's cp, visible 2 passes later);
// DSV4_SEEDTIER_CHK=1 reads back every slot seeded by this call; one log line
// the per-call counters into the totals, reasons and the check list cleared (also after an aborted prefill: review L3)
static void st_call_end(Engine* E) {
    for (int i = 0; i < 10; i++) {
        E->st_tot[i] += E->st_n[i];
        E->st_n[i] = 0;
    }
    for (int i = 0; i < 2; i++) {
        E->st_btot[i] += E->st_b[i];
        E->st_b[i] = 0;
    }
    std::fill(E->st_why.begin(), E->st_why.end(), 0);
    E->st_done.clear();
}
static void st_end(Engine* E, int nids) {
    if (E->st_hist.size() == (size_t)NL * NE) {
        // (a histogram restored by seq_load / snap_restore before any chunk of this engine ran: no reasons yet)
        if (E->st_why.size() != (size_t)NL * NE) E->st_why.assign((size_t)NL * NE, 0);
        for (int l = 0; l < NL; l++) {
            Layer& W = E->L[l];
            if (!st_on(E, W)) continue;
            const int* h = E->st_hist.data() + (size_t)l * NE;
            const uint8_t* why = E->st_why.data() + (size_t)l * NE;
            std::vector<uint8_t> cand(NE, 0);
            std::vector<char> pend(NE, 0);
            for (int pe : W.pend_e)
                if (pe >= 0) pend[pe] = 1;
            for (int e = 0; e < NE; e++) {
                cand[e] = h[e] > 0 && W.h_slot[e] < 0 && W.h_dslot[e] < 0 && !pend[e] && (W.bor.empty() || !W.bor[e]) &&
                          W.hfmt[e] == pool_fmt(E, W.lid) && W.hx[e];
            }
            const std::vector<float> sc = st_scores(E, W);
            const auto pairs = seedtier::plan(NE, h, sc.data(), cand.data(), nullptr, st_slots(E, W, nullptr), false, g_st_min);
            E->st_n[ST_LEFT] += (long)pairs.size();
            W.st_q.clear();   // (a new prompt's queue replaces the old one)
            int ih = 0;
            for (const auto& p : pairs) {
                const int w = why[p.e];
                E->st_n[w == 1 ? ST_LCPU : w == 4 ? ST_LLATE : (w == 3 || w == 5) ? ST_LCHURN : ST_LNOST]++;
                if (ih >= g_st_host) continue;
                ih++;
                E->st_n[ST_HOST]++;
                W.st_q.push_back(p.e);   // review L4: issued one per decode pass (st_host_one, W14)
            }
        }
        if (g_st_chk && !E->st_done.empty()) {   // debug: the seeded slots (W13) vs the host copies, synchronous
            for (auto& k : E->cards) {   // review N5: every W13 copy (joined into the owners' st) done, explicitly
                DevGuard dg(k.dev);
                DCK(cudaDeviceSynchronize());
            }
            std::vector<uint8_t> buf;
            long nchk = 0;
            for (auto [l, e] : E->st_done) {
                Layer& W = E->L[l];
                if (W.h_dslot[e] < 0 || !W.hx[e]) continue;   // evicted again in this call
                Card& oc = E->cards[W.card];
                Card& k = pool_card(E, oc, W.h_dslot[e]);
                const XFmt f = pool_fmt(E, W.lid);
                buf.resize(expert_bytes(f));
                DevGuard dg(k.dev);
                DCK(cudaMemcpyAsync(buf.data(), pool_slot_ptr(E, oc, W.lid, W.h_dslot[e]), buf.size(), cudaMemcpyDeviceToHost, k.cp));
                DCK(cudaStreamSynchronize(k.cp));
                if (gq8_on(E)) gq8_unpack_expert_host(f, buf.data());
                long off = -1;
                for (size_t i = 0; i < buf.size(); i++)
                    if (buf[i] != W.hx[e][i]) { off = (long)i; break; }
                DCHECK(off < 0, "DSV4_SEEDTIER_CHK: layer %d expert %d slot %d: the seeded slot differs from the host copy at byte %ld",
                       l, e, W.h_dslot[e], off);
                nchk++;
            }
            logf_("seedtier check: %ld seeded slots equal to their host copies\n", nchk);
        }
    }
    const long* n = E->st_n;
    // review dsv4_defaults L3: on by default, so a call where the seed tier did nothing (no layer can seed: FP4 pack,
    // frozen tier; or a short prompt) logs only with DSV4_SEEDTIER_LOG=1
    bool any = g_st_log;
    for (int i = 0; i < 10 && !any; i++) any = n[i] != 0;
    if (any)
    logf_("seedtier: prefill of %d tokens: %ld seeds copied from VRAM staging (owner stage %ld, helper stage %ld, prefetch "
          "slot %ld; %.2f GB), %ld residents evicted; the end plan still wants %ld (CPU class %ld, not staged in this "
          "call %ld, staged but not chosen in their chunk %ld, seeded then evicted %ld); host copies queued %ld (issued in "
          "decode, 1 per layer and pass)\n",
          nids, n[ST_OWN] + n[ST_HELP] + n[ST_PFX], n[ST_OWN], n[ST_HELP], n[ST_PFX], E->st_b[0] / 1e9, n[ST_EVICT],
          n[ST_LEFT], n[ST_LCPU], n[ST_LNOST], n[ST_LLATE], n[ST_LCHURN], n[ST_HOST]);
    st_call_end(E);
}
