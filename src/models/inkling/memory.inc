// Inkling engine: memory fit and state allocation. Lines 6266-6749 of src/inkling/ink.cu before the split.
// Holds: ctx_tok_bytes, pf2_bytes, fixed_bytes, tp_fit, fit_memory, alloc_state.
// A piece of engine.cu, included there inside struct Engine::Impl (namespace ink) after load.inc; not a standalone header.
    // Memory fit (rule: the engine never fails on memory; it shrinks what it must, warns and keeps serving). Called
    // after the target weights are on the card, before the drafter weights and the state. Estimates of what is still to
    // come: per-token K / V of the full-attention applications (the form's bytes, kv_form.h) and of the drafter's global layer (E4M3 + fp32
    // scale), plus fixed state (measured 11-23: rings, chunk buffers, verify scratch ~0.97 GB at any max_ctx; drafter
    // weights 0.61 GB + fixed drafter state 0.08 GB) and a margin for graphs / allocator rounding. Policy: keep the
    // requested context if possible (drafter off when only that fits), else the largest context that fits.
    size_t ctx_tok_bytes(bool dr) const {
        int nfull = 0;
        for (int a = 0; a < NAPP; a++) nfull += L[a < NL ? a : LOOP0 + (a - NL) % (LOOP1 - LOOP0)].full ? 1 : 0;
        size_t b = (size_t)nfull * nkvA() * kf.row();
        if (dr) b += 2 * (size_t)NKV * (HD + 4) + (getenv("INK_DR_TEST") ? (size_t)H * 2 + 4 * (size_t)NKV * (HD + 4) : 0);
        return b;
    }
    size_t pf2_bytes() const {   // review tp2 M3: sub-chunks 1..K-1 (decode buffer, cuBLAS workspace, z partials, routing)
        return pf2 ? (size_t)(pfk - 1) * ((size_t)(KVD + NKV * 4) * 2 * H * 2 + (size_t)OFF_END * H * 2 + ((size_t)32 << 20) + ((size_t)16 << 20)) : 0;
    }
    size_t fixed_bytes(bool dr) const {
        size_t b = (size_t)(0.97e9) + (size_t)(0.06e9) + pf2_bytes();   // state + margin (180,224 without the drafter ran with ~70 MB left, 11-22)
        // drafter: weights + fixed state + runtime room for the verify / drafter graphs (149,504 at a 0.06 GB margin: OOM in a spec run)
        if (dr) b += (size_t)(0.61e9 + 0.08e9 + 0.30e9) + (getenv("INK_DR_EXACT") && atoi(getenv("INK_DR_EXACT")) ? (size_t)V * 256 * 2 : 0);
        if (dr && tps) {   // review tp M3: a TP rank's 8-bit screen copy for the drafter (tp_dr_screen); review6 L7: its chunks when split
            const bool sp = sh.N > 1 && drs_on && !(getenv("INK_DR_EXACT") && atoi(getenv("INK_DR_EXACT"))) && ab != 52 && ab != 70;
            b += sp ? (size_t)(std::min(drc1() * MKC_CH, V) - drc0() * MKC_CH) * (H + 1) : (size_t)V * H + V;
        }
        return b;
    }
    // [ink-tp-dec1] memory fit of a rank, then the smallest pool / context of all ranks for every rank; ranks sharing a
    // device (virtual TP) keep the requested context (the caller sizes it)
    int tp_pool = 0, tp_ctx = 0, tp_S = 1;
    int tp_ch[2] = {0, 0};   // [ink-tp-pf] this rank's chunk ladder choice (capacity, split)
    bool tp_dr = false;
    void tp_fit() {
        if (tpc->per_dev[dev] > 1) {
            POOL = o.pool > 0 ? o.pool : S * o.max_ctx;
            fprintf(stderr, "[ink] TP rank %d shares GPU %d with %d ranks: no memory fit (pool %d rows)\n", sh.rank, dev, tpc->per_dev[dev], POOL);
        } else
            fit_memory();
        tpc->bar.wait();
        if (sh.rank == 0) {
            int pm = POOL, cm = o.max_ctx, sm = S;
            bool dr = dr_on;
            for (auto* r : tpc->R) {
                pm = std::min(pm, r->POOL);
                cm = std::min(cm, r->o.max_ctx);
                sm = std::min(sm, r->S);   // review tp M3: one slot count (fewer slots than a rank's fit: less memory)
                dr = dr && r->dr_on;
            }
            tp_pool = pm;
            tp_ctx = cm;
            tp_S = sm;
            tp_dr = dr;
        }
        tpc->bar.wait();
        POOL = tpc->R[0]->tp_pool;
        o.max_ctx = tpc->R[0]->tp_ctx;
        S = tpc->R[0]->tp_S;
        dr_on = tpc->R[0]->tp_dr;   // every rank runs the same drafter or none
        if (dr_on && tps) tp_dr_screen();
    }
    // [ink-kv-bits] the most pool rows the fit takes: the kernels index (KV head x rows + key) x HD in int (checked in alloc_state).
    // BF16 rows never came near it; 4-bit rows on several cards can
    static constexpr int POOL_MAX = INT_MAX / (NKV * HD) / 1024 * 1024 - 1024;
    void fit_memory() {
        size_t fr = 0, tot = 0;
        CU(cudaMemGetInfo(&fr, &tot));
        // slots: every slot has its rings + conv states (fixed) and max_ctx global K / V rows
        const size_t ring_b = (size_t)(NAPP - 8) * 2 * NKV * RING * HD * 2 + (size_t)NAPP * 6 * (KVD + H) * 4;
        // [ink-srv-merge] the batch build's MROW-row buffers, row-step graph room (S > 1), per-slot drafter rings and the
        // block buffers for min(S, 8) sequences, and the prefill reserve: a chunk of >= PF_MIN_ROWS rows. The 0.97 GB
        // of fixed_bytes already leaves ~0.72 GB for the chunk (M4 11-23: 141,312 + drafter ran with a 2,688-row chunk
        // at 277 KB/row and 555 MiB free at peak); only a larger minimum chunk adds to it.
        auto extra = [&](bool dr) {
            size_t b = batch_row_bytes() + srv_graph_room();
            if (dr) b += (size_t)(S - 1) * 2 * RING * NKV * (2 * HD + 8) + dr_blk_bytes(std::min(S, 8)) - dr_blk_bytes(1);
            const size_t pfmin = (size_t)PF_MIN_ROWS * pf_row_bytes(dr), covered = (size_t)(0.72e9);
            if (pfx && pfat && pfmin > covered) b += pfmin - covered;
            return b;
        };
        // [ink-srv-capi] server mode (Opts::pool_auto > 0, the C API): the pool is every row that fits with the drafter
        // kept (at most slots x max_ctx); while that pool is below pool_auto rows the slots are halved (each slot costs
        // its rings: ~0.34 GB). No fit with the drafter at all (< 1,024 rows): the policy below.
        if (o.pool_auto > 0 && o.pool <= 0) {
            // [ink-srv-hog] no fit with the drafter even at 1 slot: the same without the drafter (warned)
            const int S0 = S;
            // [dyn-slots-r4] lazy ring sets: when every slot's ring set at load would cost rows (the pool below
            // slots x max_ctx), the fit charges one ring set and keeps every slot (no halving); the others are backed on
            // use from the pool's top rows (back_slot). INK_SLOT_LAZY=2: always; 0 / INK_DYN_SLOTS=0: 2.0's fit below
            if (lazy_possible()) {
                const int want = (int)std::min<long long>((long long)S0 * o.max_ctx, POOL_MAX);
                // [dyn-slots-r45fix] (review L2) the conv states of the slots without a ring set are allocated at load too
                const size_t conv_b = (size_t)NAPP * 6 * (KVD + H) * 4;
                auto rows = [&](bool dr, int nring) -> long long {
                    const size_t fx = fixed_bytes(dr) + extra(dr) + (size_t)nring * ring_b + slotp::ink_unringed_conv(S0, nring, conv_b);
                    return fr > fx ? (long long)((fr - fx) / ctx_tok_bytes(dr)) : 0;
                };
                static const int dmin_l = [] {
                    const char* v = getenv("INK_DRAFT_MIN_CTX");
                    return std::max(1024, v && *v ? atoi(v) : 16384);
                }();
                if (slotp::lazy_fit(rows(dr_on, S0 - 1), want, lazy_forced())) {
                    bool floor_hit = false;
                    for (int pass = dr_on ? 0 : 1; pass < 2; pass++) {
                        const bool dr = pass == 0;
                        const long long c0 = std::min<long long>(rows(dr, 0), want), c = c0 / lz_pg * lz_pg;
                        // [ink-kv-bits] a pool chunk of packed rows is 16K or 32K rows: a pool that is large enough but smaller than
                        // one chunk goes to the ordinary fit below (steps of 1,024 rows) instead of giving up the drafter
                        if (kf.packed() && dr && c < lz_pg && c0 >= std::min(dmin_l, want)) break;
                        if (dr && c >= 1024 && c < std::min(dmin_l, want)) {
                            fprintf(stderr, "[ink] WARNING: %.2f GB free after the weights: with the drafter the pool would be %lld rows (< %d): "
                                            "drafter OFF (plain decoding) to keep the context\n", fr / 1e9, c, std::min(dmin_l, want));
                            floor_hit = true;
                            continue;
                        }
                        if (c >= std::max(1024, lz_pg)) {
                            if (dr_on && !dr && !floor_hit)
                                fprintf(stderr, "[ink] WARNING: %.2f GB free after the weights: no room for the drafter, drafter OFF (plain decoding)\n", fr / 1e9);
                            lazy = true;
                            lz_fit_rows = c0;
                            dr_on = dr;
                            POOL = (int)c;
                            o.max_ctx = std::min(o.max_ctx, POOL);
                            const long long r20 = rows(dr, S0 - 1);
                            fprintf(stderr, "[ink] server pool: %d slots (dynamic: one ring set at load, the others backed on use from the pool's "
                                            "top rows, %.2f GB each), %d rows (%.2f GB free after the weights; drafter %s; every ring set at load: "
                                            "%lld rows)\n", S, ring_b / 1e9, POOL, fr / 1e9, dr ? "on" : "off", r20);
                            return;
                        }
                    }
                }
            }
            // [dyn-slots-r45fix] (review L4) one card, no lazy ring sets, no INK_SLOTS: 2.0's one-card default (2 slots) unless every
            // slot fits at load with the whole context (dynamic slots' 8 would otherwise stop the halving with a smaller pool)
            int S1 = S0;
            {
                const char* ev = getenv("INK_SLOTS");
                const size_t fx = fixed_bytes(dr_on) + extra(dr_on) + (size_t)(S0 - 1) * ring_b;
                const long long m = fr > fx ? (long long)((fr - fx) / ctx_tok_bytes(dr_on)) : 0;
                S1 = slotp::ink_fit_start(S0, !tps, ev && *ev, lazy, m >= (long long)S0 * o.max_ctx);
                if (S1 != S0) fprintf(stderr, "[ink] server pool: no lazy ring sets on this card: the fit starts at %d slots (2.0's one-card "
                                              "default; INK_SLOTS sets it)\n", S1);
            }
            bool floor_hit = false;
            for (int pass = dr_on ? 0 : 1; pass < 2; pass++) {
                const bool dr = pass == 0;
                int c = 0;
                for (S = S1;;) {
                    const int want = (int)std::min<long long>((long long)S * o.max_ctx, POOL_MAX);
                    const size_t fx = fixed_bytes(dr) + extra(dr) + (size_t)(S - 1) * ring_b;
                    const size_t m = fr > fx ? (fr - fx) / ctx_tok_bytes(dr) : 0;
                    c = m >= (size_t)want ? want : (int)(m / 1024 * 1024);
                    if (c >= std::min(o.pool_auto, want) || S == 1) break;
                    S = std::max(1, S / 2);
                }
                // [ink-srv-review-fix] M1: the drafter stays only while its pool reaches a floor (INK_DRAFT_MIN_CTX,
                // default 16,384 rows, at most what was asked): its ~1 GB fixed cost buys ~30K rows at 1 slot, so a
                // drafter kept at a 1-4K context refused every longer prompt the card could serve without it
                static const int dmin = [] {
                    const char* v = getenv("INK_DRAFT_MIN_CTX");
                    return std::max(1024, v && *v ? atoi(v) : 16384);
                }();
                const int floor_dr = std::min(dmin, (int)std::min<long long>((long long)S0 * o.max_ctx, POOL_MAX));
                if (dr && c >= 1024 && c < floor_dr) {
                    fprintf(stderr, "[ink] WARNING: %.2f GB free after the weights: with the drafter the pool would be %d rows (< %d): drafter OFF "
                                    "(plain decoding) to keep the context\n", fr / 1e9, c, floor_dr);
                    floor_hit = true;
                    continue;
                }
                if (c >= 1024) {
                    if (dr_on && !dr && !floor_hit)
                        fprintf(stderr, "[ink] WARNING: %.2f GB free after the weights: no room for the drafter, drafter OFF (plain decoding)\n", fr / 1e9);
                    dr_on = dr;
                    POOL = c;
                    o.max_ctx = std::min(o.max_ctx, c);
                    fprintf(stderr, "[ink] server pool: %d slots, %d rows (%.2f GB free after the weights; drafter %s)\n", S, POOL, fr / 1e9, dr ? "on" : "off");
                    return;
                }
            }
            S = 1;   // nothing fits: the policy below says why
        }
        // [ink-srv-pool] c = rows of the pool (all slots); one slot's context max_ctx <= the pool
        const long long ask = o.pool > 0 ? o.pool : (long long)S * o.max_ctx;
        if (ask > POOL_MAX) fprintf(stderr, "[ink] WARNING: a pool of %lld rows was asked for, the most is %d\n", ask, POOL_MAX);
        const int reqp = POOL = (int)std::min<long long>(ask, POOL_MAX);
        auto need = [&](int c, bool dr) { return fixed_bytes(dr) + extra(dr) + (size_t)(S - 1) * ring_b + (size_t)c * ctx_tok_bytes(dr); };
        auto fit = [&](bool dr) -> int {
            const size_t fx = fixed_bytes(dr) + extra(dr) + (size_t)(S - 1) * ring_b;
            if (fr <= fx) return 0;
            const size_t c = (fr - fx) / ctx_tok_bytes(dr);
            return c >= (size_t)reqp ? reqp : (int)(c / 1024 * 1024);   // review r4 L: cap before rounding
        };
        const int req = reqp;
        if (need(req, dr_on) <= fr) return;
        const int cd = dr_on ? fit(true) : 0, cp = fit(false);
        if (dr_on && cp >= req) {
            fprintf(stderr, "[ink] WARNING: max_ctx %d with the drafter needs ~%.2f GB, %.2f GB free: drafter OFF (plain decoding) to keep "
                            "the context\n", req, need(req, true) / 1e9, fr / 1e9);
            if (cd >= 1024) fprintf(stderr, "[ink] with the drafter the largest context is %d (--max-ctx %d)\n", cd, cd);
            dr_on = false;
            return;
        }
        const bool dr = dr_on && cd >= cp;   // the drafter stays only if it costs no context
        const int c = dr ? cd : cp;
        ICHECK(c >= 1024, "not enough device memory for any context (%.2f GB free after the weights)", fr / 1e9);
        fprintf(stderr, "[ink] WARNING: max_ctx %d needs ~%.2f GB%s, %.2f GB free: max_ctx -> %d%s\n", req,
                need(req, dr_on) / 1e9, dr_on ? " with the drafter" : "", fr / 1e9, c,
                dr_on && !dr ? ", drafter OFF (plain decoding; with the drafter it would be smaller)" : "");
        if (dr_on && !dr && cd >= 1024) fprintf(stderr, "[ink] with the drafter the largest context is %d (--max-ctx %d)\n", cd, cd);
        dr_on = dr;
        POOL = c;
        o.max_ctx = std::min(o.max_ctx, c);
    }
    // application index of layer l in pass p (1-based): the HF cache layer index
    static int app(int l, int p) { return (l >= LOOP0 && l < LOOP1 && p > 1) ? NL + (p - 2) * (LOOP1 - LOOP0) + (l - LOOP0) : l; }
    void alloc_state() {
        // [dyn-slots-r4] INK_SLOT_LAZY=2 outside the server's fit (ink_run tests): the same VMM ranges, every slot backed
        // (the reserve rounded up to whole chunks per KV-head region)
        if (!lazy && o.pool_auto <= 0 && lazy_forced() && lazy_possible()) {
            lazy = true;
            POOL = std::min((POOL + lz_pg - 1) / lz_pg, POOL_MAX / lz_pg) * lz_pg;
        }
        // review2 L6: k_pattn<false> forms the global K / V element index (kv head x cap + key) x HD in int
        ICHECK((size_t)NKV * POOL * HD < (size_t)INT_MAX, "pool %d too large for the int K / V index", POOL);
        sbase.resize(S);
        slim.assign(S, o.max_ctx);
        for (int i = 0; i < S; i++) {   // default intervals (bind moves them): equal shares of the pool
            slim[i] = std::min(o.max_ctx, POOL / S);
            sbase[i] = i * slim[i];
        }
        SKO_R = (int*)dmalloc(S * 4, &dev_bytes);
        SKO_G = (int*)dmalloc(S * 4, &dev_bytes);
        SKO_DR = (int*)dmalloc(S * 4, &dev_bytes);
        sT.assign(S, 0.f);
        sS.assign(S, 0u);
        sK.assign(S, 0);
        fb_ema.assign(S, 0.f);
        sTP.assign(S, 1.f);
        sMP.assign(S, 0.f);
        DSAMP = (float*)dmalloc(SAMP_N * 4, &dev_bytes);
        CU(cudaMemset(DSAMP, 0, SAMP_N * 4));
        CU(cudaHostAlloc((void**)&HSAMP, SAMP_N * 4, 0));
        memset(HSAMP, 0, SAMP_N * 4);
        if (head2 && !(getenv("INK_SAMP_DEV") && atoi(getenv("INK_SAMP_DEV")) == 0)) {   // [ink-samp-dev] (INK_SAMP_DEV=0: off)
            loR = (float*)dmalloc((size_t)MROW * (tps ? sh.v1 - sh.v0 : V) * 4, &dev_bytes);   // review L4: the rank's rows
            fcR = (unsigned*)dmalloc(MROW * 16 * 4, &dev_bytes);
            CU(cudaMemset(fcR, 0, MROW * 16 * 4));
            fhist = (unsigned*)dmalloc((size_t)MROW * FHB * 4, &dev_bytes);
            CU(cudaMemset(fhist, 0, (size_t)MROW * FHB * 4));
            flist = (unsigned long long*)dmalloc((size_t)MROW * FCAP * 8, &dev_bytes);
            FLOC = (unsigned long long*)dmalloc((size_t)MROW * FLOC_W * 8, &dev_bytes);
            CU(cudaMemset(FLOC, 0, (size_t)MROW * FLOC_W * 8));
            ftail = (double*)dmalloc(MROW * 8, &dev_bytes);
            CU(cudaMemset(ftail, 0, MROW * 8));
            CU(cudaEventCreateWithFlags(&fev, cudaEventDisableTiming));
        }
        for (int a = 0; a < NAPP; a++) {
            const int l = a < NL ? a : LOOP0 + (a - NL) % (LOOP1 - LOOP0);
            AppState& s = A[a];
            s.ring = !L[l].full;
            s.cap = s.ring ? RING : POOL;
            // rings [slot][KV head][RING][HD]; full layers one pool [KV head][POOL][HD] ([ink-srv-pool])
            if (!s.ring) s.cb = kf.cb, s.scb = kf.scb;
            const size_t kvb = std::max<size_t>((s.ring ? (size_t)S : 1) * nkvA() * s.cap * s.cb, 256);
            if (lazy) {   // [dyn-slots-r4] reserved only; mapped below (chunks are zeroed when mapped)
                for (int kv = 0; kv < 2; kv++) {
                    qe_vmm::Range R;
                    ICHECK(R.reserve(dev, kvb, lz_gran, s.ring ? "inkling ring buffer" : "inkling pool"), "VMM reserve of %zu bytes failed", kvb);
                    (kv ? s.V0 : s.K0) = (bf16*)R.base;
                    (s.ring ? lzR : lzP).push_back(std::move(R));
                }
            } else {
                s.K0 = (bf16*)dmalloc(kvb, &dev_bytes);
                s.V0 = (bf16*)dmalloc(kvb, &dev_bytes);
                CU(cudaMemset(s.K0, 0, kvb));   // defined contents (bench fake depth reads them)
                CU(cudaMemset(s.V0, 0, kvb));
            }
            s.kvb = kvb;
            // [ink-tp-dec1] a rank holds KV heads [kv0, kv0 + nkv): the kernels index head h at row h x cap + key
            s.K = s.K0;
            s.V = s.V0;
            if (s.scb) {   // [ink-kv-bits] zeroed: a scale of 0 reads as a row of zeros
                s.Sc = s.Sc0 = (uint8_t*)dmalloc(std::max<size_t>((size_t)nkvA() * s.cap * s.scb, 256), &dev_bytes);
                CU(cudaMemset(s.Sc0, 0, std::max<size_t>((size_t)nkvA() * s.cap * s.scb, 256)));
            }
            s.shift(-(ptrdiff_t)kv0A() * s.cap);
            s.kst = (float*)dmalloc((size_t)S * 3 * KVD * 4, &dev_bytes);
            s.vst = (float*)dmalloc((size_t)S * 3 * KVD * 4, &dev_bytes);
            s.ast = (float*)dmalloc((size_t)S * 3 * H * 4, &dev_bytes);
            s.mst = (float*)dmalloc((size_t)S * 3 * H * 4, &dev_bytes);
            s.kh = (float*)dmalloc((size_t)MROW * KVD * 4, &dev_bytes);
            s.vh = (float*)dmalloc((size_t)MROW * KVD * 4, &dev_bytes);
            s.ah = (float*)dmalloc((size_t)MROW * H * 4, &dev_bytes);
            s.mh = (float*)dmalloc((size_t)MROW * H * 4, &dev_bytes);
            A0[a] = s;
            if (lazy && a == NAPP - 1) {   // [dyn-slots-r4] slot 0's ring set (every slot outside the server's fit), then every pool row
                lz_back.assign(S, 0);
                for (int sl = 0; sl < (o.pool_auto > 0 ? 1 : S); sl++) {
                    ICHECK(ring_map(sl), "not enough device memory for slot %d's ring set", sl);
                    lz_back[sl] = 1;
                }
                pool_map_to(POOL);
                ICHECK(lz_live >= lz_pg, "not enough device memory for the K / V pool");
                // (the rows the fit charged when the whole reserve mapped: the < one chunk of rows below them is room for later trades)
                const long long br = lz_live == POOL ? std::max<long long>(lz_live, lz_fit_rows) : lz_live;
                lz_budget = (size_t)lz_nback() * lz_ringb + (size_t)br * (lz_stepb / lz_pg);
                fprintf(stderr, "[ink] dynamic slots: ring sets of %d slot%s mapped at load (%.2f GB each), pool %d of %d rows mapped; "
                                "%d slots: pool %d rows with every ring set backed\n", lz_nback(), lz_nback() > 1 ? "s" : "", lz_ringb / 1e9,
                        lz_live, POOL, S, rows_at(S));
            }
            for (int sl = 0; sl < S; sl++) {   // every slot starts empty
                const AppState v = view(a, sl);
                CU(cudaMemset(v.kst, 0, 3 * KVD * 4));
                CU(cudaMemset(v.vst, 0, 3 * KVD * 4));
                CU(cudaMemset(v.ast, 0, 3 * H * 4));
                CU(cudaMemset(v.mst, 0, 3 * H * 4));
            }
        }
        // prefill chunk ladder ([ink-pf-chunk]); [ink-tp-pf] TP ranks: the same ladder (collective buffers in pf_row_bytes);
        // ranks sharing a device (virtual TP, tests) 512 rows; decode-row fallback 64
        ch = tps && !pfx ? 64 : tps && tpc->per_dev[dev] > 1 ? (chs = std::min(512, (int)CH)) : pf_choose_chunk();
        if (tps && pfx) {   // [ink-tp-pf] one chunk plan for every rank (the collectives pair chunk by chunk): the smallest
            tp_ch[0] = ch;
            tp_ch[1] = chs;
            tpc->bar.wait();
            for (auto* r : tpc->R) {
                ch = std::min(ch, r->tp_ch[0]);
                chs = std::min(chs, r->tp_ch[1]);
            }
            tpc->bar.wait();
        }
        spos.assign(S, 0);
        shist.assign(S, {});
        DRT = (int*)dmalloc(RT_N * 4, &dev_bytes);
        CU(cudaMemset(DRT, 0, RT_N * 4));
        CU(cudaHostAlloc((void**)&HRT, RT_N * 4, 0));
        memset(HRT, 0, RT_N * 4);
        {   // conv-state commit table (verify)
            std::vector<CommitEnt> ce;
            for (int a = 0; a < NAPP; a++) {
                ce.push_back({A0[a].kst, A0[a].kh, KVD});
                ce.push_back({A0[a].vst, A0[a].vh, KVD});
                ce.push_back({A0[a].ast, A0[a].ah, H});
                ce.push_back({A0[a].mst, A0[a].mh, H});
            }
            commit_ents = (CommitEnt*)dmalloc(ce.size() * sizeof(CommitEnt), &dev_bytes);
            CU(cudaMemcpy(commit_ents, ce.data(), ce.size() * sizeof(CommitEnt), cudaMemcpyHostToDevice));
            ACC = (int*)dmalloc(MROW * 4, &dev_bytes);   // per segment
            hiR = (float*)dmalloc((size_t)MROW * V * 4, &dev_bytes);
            hcR = (unsigned*)dmalloc(MROW * 64, &dev_bytes);
            CU(cudaMemset(hcR, 0, MROW * 64));
            VTOK = (int*)dmalloc(MROW * 4, &dev_bytes);   // row-step tokens (k_accept of batched rows)
            CU(cudaHostAlloc((void**)&HTOK, MROW * 4, 0));
            std::vector<int> io(ch);
            for (int i = 0; i < ch; i++) io[i] = i;
            IOTA = (int*)dmalloc(ch * 4, &dev_bytes);
            CU(cudaMemcpy(IOTA, io.data(), ch * 4, cudaMemcpyHostToDevice));
        }
        if (dr_on) dr_alloc();
        const size_t C = ch;
        auto F = [&](size_t n) { return (float*)dmalloc(n * 4, &dev_bytes); };
        E = F(C * H); X6 = F(C * H); X12[0] = F(C * H); X12[1] = F(C * H); H17[0] = F(C * H); H17[1] = F(C * H);
        X18 = F(C * H); HA = F(C * H); HB = F(C * H);
        int npmax = 0;
        for (int l = 0; l < NL; l++) npmax = std::max(npmax, L[l].NP);
        pf_npmax = npmax;
        if (pfx && pf2) {   // [ink-tp-pf2] two halves run different phases at once: no phase aliases inside pBig (P, messages,
                            // attention inputs on their own; pBig holds the MoE slots only)
            pf_big(C, npmax);
            for (int i = 0; i < 3; i++) { XA[i] = F(C * H); XG[i] = F(C * H); XB[i] = (bf16*)dmalloc(C * H * 2, &dev_bytes); }
            for (int i = 0; i < 4; i++) M[i] = F(C * H);
        } else if (pfx) {   // [ink-pf-chunk] the message / attention-input rows live inside the MoE slot region (pf_big: 10 row
                     // blocks; dead while the expert GEMMs run); P (qkv out) at its front, dead after attention
            float* R = pf_big(C, npmax);
            for (int i = 0; i < 3; i++) { XA[i] = R + (size_t)i * C * H; XG[i] = R + (size_t)(3 + i) * C * H; }
            for (int i = 0; i < 4; i++) M[i] = R + (size_t)(6 + i) * C * H;
            for (int i = 0; i < 3; i++) XB[i] = (bf16*)dmalloc(C * H * 2, &dev_bytes);
        } else {
            for (int i = 0; i < 3; i++) { XA[i] = F(C * H); XG[i] = F(C * H); XB[i] = (bf16*)dmalloc(C * H * 2, &dev_bytes); }
            for (int i = 0; i < 4; i++) M[i] = F(C * H);
        }
        Rr = F(C * H);
        if (pfx) {   // phase-disjoint aliases ([ink-pf-chunk]): wo out / MLP msg input+output / MoE input / final hidden
            ATT = XG[0]; MI = XA[1]; MIG = XA[2]; XMF = XG[1]; MO = F(C * H); FIN = XA[0];
        } else {
            ATT = F(C * H); MI = F(C * H); MIG = F(C * H); XMF = F(C * H); MO = F(C * H); FIN = F(C * H);
        }
        P = pfx && !pf2 ? pBig : F(C * npmax); Qf = F(C * QD); Rf = F(C * NQ * DREL); Sf = F(C * NQ);
        if (!tps || pfx) WS = (bf16*)dmalloc((size_t)(KVD + NKV * 4) * 2 * H * 2 + (size_t)OFF_END * H * 2 + 4096, &dev_bytes);   // [ink-tp-dec1] prefill only
        if (pf2)   // [ink-tp-pf2] sub-chunks 1..K-1: stream, cuBLAS handle + workspace, position, decode buffer, events
            for (int j = 0; j < pfk; j++) {
                for (auto& e : pfEv[j]) CU(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
                CU(cudaEventCreateWithFlags(&pfJ[j], cudaEventDisableTiming));
                if (!j) continue;
                WS2[j] = (bf16*)dmalloc((size_t)(KVD + NKV * 4) * 2 * H * 2 + (size_t)OFF_END * H * 2 + 4096, &dev_bytes);
                CU(cudaStreamCreateWithFlags(&st2[j], cudaStreamNonBlocking));
                CU(cudaStreamCreateWithFlags(&cps2[j], cudaStreamNonBlocking));
                CB(cublasCreate(&blas2[j]));
                CB(cublasSetStream(blas2[j], st2[j]));
                CB(cublasSetMathMode(blas2[j], CUBLAS_DEFAULT_MATH));
                CB(cublasSetWorkspace(blas2[j], dmalloc(32 << 20, &dev_bytes), 32 << 20));
                dpos2[j] = (int*)dmalloc(RT_N * 4, &dev_bytes);
                CU(cudaMemset(dpos2[j], 0, RT_N * 4));
                CU(cudaHostAlloc((void**)&hpos2[j], 64, 0));
            }
        ACT = F((pfx ? MROW : C) * TOPK * I); WTS = F(C * TOPK); LOG = F(V);   // ACT: row steps hold MROW rows
        AO = (bf16*)dmalloc(C * QD * 2, &dev_bytes); XMB = (bf16*)dmalloc(C * H * 2, &dev_bytes);
        FINB = (bf16*)dmalloc(C * H * 2, &dev_bytes);
        IDS = (int*)dmalloc(C * TOPK * 4, &dev_bytes); ARG = (int*)dmalloc(MROW * 4, &dev_bytes);   // per row
        ORD = (OrdBuf*)dmalloc(sizeof(OrdBuf), &dev_bytes);
        DPART = F((size_t)MROW * TOPK * H);
        if (tcx_min > 0) {   // [ink-tp-tcx]
            TXH = (__half*)dmalloc((size_t)MROW * H * 2, &dev_bytes);
            TXL = (__half*)dmalloc((size_t)MROW * H * 2, &dev_bytes);
            TAH = (__half*)dmalloc((size_t)MROW * TOPK * I * 2, &dev_bytes);
            TAL = (__half*)dmalloc((size_t)MROW * TOPK * I * 2, &dev_bytes);
            TPX = (int*)dmalloc(MROW * 4, &dev_bytes);
            ORD8 = (OrdBuf*)dmalloc(sizeof(OrdBuf), &dev_bytes);
            fprintf(stderr, "[ink] tensor-core experts from %d rows (parts %d, NVFP4 form %d): NOT bitwise == alone above it\n", tcx_min, tcx_parts, tcx_v);
        }
        dpos = (int*)dmalloc(RT_N * 4, &dev_bytes);   // plain / prefill: position at [0]; the slot entries stay 0 (a row table of slot 0)
        CU(cudaMemset(dpos, 0, RT_N * 4));
        ACNT = (int*)dmalloc((NQ + MROW * NKV) * 4, &dev_bytes);
        RCNT = (int*)dmalloc(MROW * 4, &dev_bytes);   // router last-block counters per row
        CU(cudaMemset(RCNT, 0, MROW * 4));
        MN = (float*)dmalloc(12 * MROW * 4 * 4, &dev_bytes);
        if (getenv("INK_BRES_CHK")) {
            BCHK = (unsigned*)dmalloc(67 * 4, &dev_bytes);
            CU(cudaMemset(BCHK, 0, 67 * 4));
            const unsigned big = 0x7f7fffffu;
            CU(cudaMemcpy(BCHK + 1, &big, 4, cudaMemcpyHostToDevice));
        }
        CU(cudaMemset(ACNT, 0, (NQ + MROW * NKV) * 4));
        CU(cudaHostAlloc((void**)&hpos, 64, 0));
        XZ = F((size_t)3 * MROW * 2 * H);
        CU(cudaFuncSetAttribute(k_bresZ4<4>, cudaFuncAttributeMaxDynamicSharedMemorySize, 4 * 2 * H * 4));
        ZB = F(3 * C * GR); SC = F(C * NE); RFP = F((size_t)MROW * RF_NB * NE); RFS = F(MROW * RF_NB); M48 = F((size_t)MROW * 4 * (LOOP1 - LOOP0) * H); BMAX = F(2 * (V / 16 + 16));
        {   // split partials: row steps need MROW x TB_NSX slots per head; the CUDA-core prefill path PSPLIT
            const size_t ps = pf_psplit() && !tps ? (size_t)PSPLIT : (size_t)MROW * TB_NSX;   // [ink-tp-dec1] TP ranks: decode rows only
              // row steps: the tb partial slots of MROW rows (>= 128 splits per row)
            PM = F(ps * NQ); PL = F(ps * NQ); PA = F(ps * NQ * HD);
        }
        if (pfx) pf_alloc(ch);
        if (tps && pfx) {   // [ink-tp-sp] gathered buffers' bases + events
            for (int i = 0; i < 3; i++) spb[SPB_XB + i] = XB[i];
            spb[SPB_X16] = pX16;
            spb[SPB_IDS] = IDS;
            spb[SPB_WTS] = WTS;
            spb[SPB_FIN] = FIN;
            spb[SPB_FINB] = FINB;
            if (dr_on)
                for (int i = 0; i < 3; i++) spb[SPB_TAP + i] = TAP[i];
            for (int i = 0; i < 2; i++) {
                for (int j = 0; j < PS_MAX; j++) {
                    CU(cudaEventCreateWithFlags(&agF[j][i], cudaEventDisableTiming));
                    CU(cudaEventCreateWithFlags(&agS[j][i], cudaEventDisableTiming));
                    CU(cudaEventCreateWithFlags(&rsR[j][i], cudaEventDisableTiming));
                }
            }
            CU(cudaStreamCreateWithFlags(&cps, cudaStreamNonBlocking));
        }
        if (dr_on && pfx) {   // [ink-pf-dralias] drafter features / K-V rows of a chunk live only inside dr_ctx (after the
                              // last layer, before the next forward): the MoE slot region holds them (row blocks 1-3 of 10)
            bf16* b = (bf16*)(pBig + (size_t)ch * H);   // behind FIN (= XA[0], row block 0: read by dr_ctx and after it)
            for (int i = 0; i < 4; i++) DF[i] = b + (size_t)i * ch * H;
            DKVb = (float*)(b + (size_t)4 * ch * H);
        }
        CU(cudaHostAlloc((void**)&emb_rows_h, C * H * 2, 0));
        emb_rows_d = (bf16*)dmalloc(C * H * 2, &dev_bytes);
        if (tpc) {   // [ink-tp-dec1] collective buffers
            WOP = F((size_t)MROW * H);
            MOP = F((size_t)MROW * H);
            CU(cudaMemset(WOP, 0, (size_t)MROW * H * 4));   // a rank without heads / experts adds zeros
            CU(cudaMemset(MOP, 0, (size_t)MROW * H * 4));
            BKEY = (unsigned long long*)dmalloc(MROW * 8, &dev_bytes);
            CU(cudaMemset(BKEY, 0, MROW * 8));
            tstep = (unsigned*)dmalloc(64, &dev_bytes);
            CU(cudaMemset(tstep, 0, 64));
            if (tchk_every > 0) {
                tchk = (unsigned*)dmalloc(1024, &dev_bytes);
                CU(cudaMemset(tchk, 0, 1024));
            }
            for (auto& e : tev) CU(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
            GATH = (float*)dmalloc(H * 4, &dev_bytes);   // [ink-tp-drv2] drafter gather rows (allocated outside any capture)
            GATO = (float*)dmalloc(H * 4, &dev_bytes);
            if (tpc->push) {
                const size_t nb = (size_t)TP_SLOTS_ALL * sh.N * MROW * TPW * 16;
                trw = (uint4*)dmalloc(nb, &dev_bytes);
                CU(cudaMemset(trw, 0, nb));
                trw8 = (uint2*)dmalloc((size_t)TP8_SLOTS * sh.N * H * 8, &dev_bytes);   // [ink-tpf-ppush]
                CU(cudaMemset(trw8, 0, (size_t)TP8_SLOTS * sh.N * H * 8));
                if (tpcw > 0) {   // [ink-vp-cpush]
                    trwC = (uint4*)dmalloc((size_t)TPC_SLOTS * sh.N * TPC_RW * H * 16, &dev_bytes);
                    CU(cudaMemset(trwC, 0, (size_t)TPC_SLOTS * sh.N * TPC_RW * H * 16));
                }
            }
        }
        sko_upload();
        fprintf(stderr, "[ink] device total %.2f GB (max_ctx %d, pool %d rows, %d slots)\n", dev_bytes / 1e9, o.max_ctx, POOL, S);
        if (kf.packed() && sh.rank == 0)
            fprintf(stderr, "[ink] K/V cache %s: %s; %zu bytes a token on this card (BF16 %zu), the pool holds %d tokens. Sliding layers BF16\n", kf.name, kf.text,
                    ctx_tok_bytes(dr_on), ctx_tok_bytes(dr_on) + (size_t)8 * nkvA() * (KV_FORMS[KvBf16::ID].row() - kf.row()), POOL);
    }
