// Inkling engine: plain decode step. Lines 8871-9116 of src/inkling/ink.cu before the split.
// Holds: prep, body, head, tp_head_begin, argmax_last, step.
// A piece of engine.cu, included there inside struct Engine::Impl (namespace ink) after step_verify.inc; not a standalone header.
    void prep(const int* ids, int T) {
        ICHECK(T >= 1 && T <= ch, "chunk %d", T);
        // review H1: the previous chunk's async copies from the pinned staging buffers must be done before they
        // are overwritten (eager prefill without a blocking hidden-state copy)
        if (stage_pending) {
            CU(cudaEventSynchronize(ev_stage));
            stage_pending = false;
        }
        ICHECK(pos + T <= slim[cur], "context full (%d + %d > %d)", pos, T, slim[cur]);
        for (int t = 0; t < T; t++) {
            ICHECK(ids[t] >= 0 && ids[t] < VPAD, "token id %d", ids[t]);
            memcpy(emb_rows_h + (size_t)t * H, emb_host + (size_t)ids[t] * H, H * 2);
        }
        *hpos = pos;
    }
    // everything on the device for T tokens (graph-capturable for T = 1: no host reads, position from dpos)
    // [ink-tp-pf2] dq non-null: the work is not launched but appended as one step per application (+ a first and a last
    // step), with the buffer pointers of the current view bound at build time; the caller interleaves two halves' steps
    void body(int T, std::vector<std::function<void()>>* dq = nullptr) {
        stv = steer_now(T);   // [ink-steer] (the deferred closures of this body read it; the next body sets it again)
        auto R = [&](auto&& f) {
            if (dq) dq->emplace_back(f);
            else f();
        };
        R([=, this] {
            // [ink-tp-dec1] collective tags of this step; [ink-tp-pf2] once per chunk (sub-chunk 0 only: the sub-chunks'
            // streams run at once, and a racing increment on one rank desynchronises the next head's tags)
            if (tps && tpc->push && pf_half <= 0) k_tpbegin<<<1, 1, 0, st>>>(tstep);
            CU(cudaMemcpyAsync(dpos, hpos, 4, cudaMemcpyHostToDevice, st));
            if (vR) CU(cudaMemcpyAsync(DRT, HRT, RT_N * 4, cudaMemcpyHostToDevice, st));
            if (pf_half <= 0) samp_up();   // [ink-srv-samp] the rows' sampling (filled with the row table / by step()); review tp2 L4
            if (vR && rows_batch) CU(cudaMemcpyAsync(VTOK, HTOK, MROW * 4, cudaMemcpyHostToDevice, st));
            CU(cudaMemcpyAsync(emb_rows_d, emb_rows_h, (size_t)T * H * 2, cudaMemcpyHostToDevice, st));
            if (!capturing) {
                CU(cudaEventRecord(ev_stage, st));
                stage_pending = true;
            }
            go(k_embnorm, 0, dim3(T), 256, A_embnorm{emb_rows_d, embn, E});
        });
        // pre-loop layers 0-5: layer 0 is a block boundary (input E)
        {
            float* e = E;
            float* ha = HA;
            R([=, this] { layer(0, 1, T, e, {}, nullptr, ha); });
        }
        float* h = HA;
        float* other = HB;
        for (int l = 1; l < LOOP0; l++) {   // layer 5 writes the block state X6 directly
            float* out = l == LOOP0 - 1 ? X6 : other;
            float* e = E;
            float* tap = dr_on && l == 4 ? TAP[0] : nullptr;
            R([=, this] {
                layer(l, 1, T, h, {e}, nullptr, out);
                if (tap) {   // [ink-tp-sp] sequence-parallel rows: this rank's rows (gathered at the end)
                    const size_t so = sp_ok(T) ? (size_t)sp_a(T, sh.rank) * H : 0, sn = sp_ok(T) ? (size_t)sp_a(T, sh.rank + 1) * H - so : (size_t)T * H;
                    copy_go(tap + so, other + so, sn);
                }
            });
            if (l < LOOP0 - 1) std::swap(h, other);
        }
        int cur = 0;
        for (int p = 1; p <= NPASS; p++) {
            if (p > 1) cur ^= 1;
            const int pr = cur ^ 1;   // previous pass (messages), p > 1
            const float* hin = X6;
            const bool dec = T == 1 || vR;
            if (p > 1 && dec) {   // all 12 layers' messages in one launch
                BresArgs a{};
                a.s[0] = X12[pr];
                a.s[1] = H17[pr];
                a.ns = 2;
                a.nq = 4;
                a.q[0] = msgq;
                a.q[1] = msgkv;
                a.q[2] = msgkv + H;
                a.q[3] = msgq + H;
                for (int k = 0; k < 4; k++) a.out[k] = M48 + (size_t)k * T * H;
                a.qls = 2 * H;
                a.ols = (size_t)4 * T * H;
                a.mno = MN;
                R([=, this] { bres_go(dim3(T, LOOP1 - LOOP0), a); });
            }
            for (int l = LOOP0; l < LOOP1; l++) {
                float* msg[4] = {M[0], M[1], M[2], M[3]};
                if (p > 1 && dec)
                    for (int k = 0; k < 4; k++) msg[k] = M48 + ((size_t)(l - LOOP0) * 4 + k) * T * H;
                const bool mb = p > 1 && !dec;
                const float *x12 = X12[pr], *h17 = H17[pr];
                // layer 11 writes the block state X12 directly, layer 17 H17 (the last pass: X18)
                float* out = (l == LOOP1 - 1) ? (p == NPASS ? X18 : H17[cur]) : l == 11 ? X12[cur] : (hin == HA ? HB : HA);
                std::vector<const float*> bs = {E};
                if (l > LOOP0) bs.push_back(X6);
                if (l > 12) bs.push_back(X12[cur]);
                float* tap = dr_on && ((p == 2 && l == 10) || (p == 3 && l == 16)) ? TAP[p - 1] : nullptr;
                R([=, this] {
                    const bool spr = sp_ok(T);   // [ink-tp-sp] row-local work on this rank's rows
                    const int sa = spr ? sp_a(T, sh.rank) : 0, sn = spr ? sp_a(T, sh.rank + 1) - sa : T;
                    const size_t so = (size_t)sa * H;
                    if (mb) {
                        const int i = l - LOOP0;
                        bres(sn, {x12 + so, h17 + so}, {msgq + (2 * i) * H, msgkv + (2 * i) * H, msgkv + (2 * i + 1) * H, msgq + (2 * i + 1) * H},
                             {msg[0] + so, msg[1] + so, msg[2] + so, msg[3] + so});
                    }
                    float* const mp[4] = {msg[0], msg[1], msg[2], msg[3]};
                    layer(l, p, T, hin, bs, p > 1 ? mp : nullptr, out);
                    if (tap) copy_go(tap + so, out + so, (size_t)sn * H);
                });
                hin = out;
            }
        }
        // post-loop 18-23: 18 is a boundary
        const float* hin = X18;
        for (int l = LOOP1; l < NL; l++) {
            float* out = (hin == HA) ? HB : HA;
            std::vector<const float*> bs = {E, X6, X12[cur]};
            if (l > LOOP1) bs.push_back(X18);
            const bool lc = l == NL - 1 && T > 1 && !vR && (cut == 1 || (cut == 2 && T > cut_s + CUT_S));
            R([=, this] {
                if (lc) layer_cut(l, T, hin, bs, out);   // [ink-pf-cut]
                else layer(l, 1, T, hin, bs, nullptr, out);
            });
            hin = out;
        }
        {
            const float *e = E, *x6 = X6, *x12 = X12[cur], *x18 = X18;
            float* fin = FIN;
            bf16* finb = FINB;
            R([=, this] {
                const bool spr = sp_ok(T);   // [ink-tp-sp] this rank's rows, then every row on every rank (head, dr_ctx, hidden)
                const int sa = spr ? sp_a(T, sh.rank) : 0, sn = spr ? sp_a(T, sh.rank + 1) - sa : T;
                const size_t so = (size_t)sa * H;
                bres(sn, {e + so, x6 + so, x12 + so, x18 + so, hin + so}, {outq}, {fin + so});
                go(k_rmsnorm, 0, dim3(sn), 256, A_rmsnorm{fin + so, fnorm, finb + so, fin + so});
                if (spr) {
                    if (dr_on)
                        tp_agP(T, {{SPB_FIN, fin, (size_t)H * 4}, {SPB_FINB, finb, (size_t)H * 2}, {SPB_TAP, TAP[0], (size_t)H * 4},
                                   {SPB_TAP + 1, TAP[1], (size_t)H * 4}, {SPB_TAP + 2, TAP[2], (size_t)H * 4}});
                    else tp_agP(T, {{SPB_FIN, fin, (size_t)H * 4}, {SPB_FINB, finb, (size_t)H * 2}});
                }
                CU(cudaGetLastError());
            });
        }
    }
    // greedy head; slot for the exact two-stage head ([ink-exp12] step 2): replace the body, keep ARG / hpos[1]
    void head(int T, const int* rp = nullptr) {
        ICHECK(!tps || (head2 && ab != 2), "TP: the two-stage head only");
        if (head2 && ab != 2) {   // A/B variant 2: the full head
            HeadArgs h = h2;
            h.x = FINB + (size_t)(T - 1) * H;
            h.arg = ARG;
            h.step = dpos;
            samp_args(h, rp ? rp : dpos);   // [ink-srv-samp] row 0 = the plain step's row (position dpos[0])
            if (tps) h.bkey = BKEY;   // [ink-tp-dec1] the rank's best key; the token = argmax over ranks
            const bool fl = filt_rows(1);   // [ink-samp-dev] (host-known: part of the plain step graph's key)
            k_head_screen<false><<<(h.N / 2 + 7) / 8, 256, 0, st>>>(h);
            if (fl) {
                filt_thr(h, 1);
                HeadArgs a = h;
                a.fmode = 1;
                k_head_rescore<false><<<164, 256, 0, st>>>(a);
                filt_tight(h, 1);
            }
            k_head_rescore<false><<<164, 256, 0, st>>>(h);
            if (tps) tp_max(2 * NAPP, BKEY, ARG);
            if (fl) filt_pick(h, 1);
            CU(cudaMemcpyAsync(hpos + 1, ARG, 4, cudaMemcpyDeviceToHost, st));
            return;
        }
        G12Args ga = head12;
        GemvArgs& g = ga.a;
        g.W = unemb;
        g.x0 = g.x1 = g.x2 = FINB + (size_t)(T - 1) * H;
        g.N = V;
        g.r1 = g.r2 = V;
        g.y = LOG;
        g.bmax = BMAX;
        const int nb = (V + 15) / 16;
        if (ab && unemb) k_gemv<H, 2><<<nb, 256, 0, st>>>(g);
        else go(k_gemv12<H, true>, 0, dim3(nb), 256, A_gemv12{ga});
        go(k_argmax2, 0, dim3(1), 1024, A_argmax2{BMAX, nb, ARG});
        CU(cudaMemcpyAsync(hpos + 1, ARG, 4, cudaMemcpyDeviceToHost, st));
    }
    // review tp H2: every head outside body() takes its own step value (tag + parity slot of k_tpmax)
    void tp_head_begin() {
        tp_tick();
        if (tps && tpc->push) k_tpbegin<<<1, 1, 0, st>>>(tstep);
    }
    int argmax_last(int T) {
        tp_head_begin();   // [ink-tp-dec1] a head outside a step: its own tag
        head(T);
        CU(cudaStreamSynchronize(st));
        return hpos[1];
    }
    // one decode step through a CUDA graph (captured once: every buffer is fixed, the position is read on the device)
    int step(int id) {
        tp_tick();
        samp_row(0, cur);   // [ink-srv-samp]
        prep(&id, 1);
        hist.push_back(id);
        if (dumping || getenv("INK_NOGRAPH") || (tpc && !tpc->push)) {   // [ink-tp-dec1] direct collectives: host-ordered (eager)
            body(1);
            if (dr_on) dr_ctx(1, IOTA);
            pos += 1;
            return argmax_last(1);
        }
        if (gstep && (cap_ns[0] != attn_splits(1, true) || cap_ns[1] != attn_splits(1, false) || cap_C[0] != tbK(pos, true) ||
                      cap_C[1] != tbK(pos, false) || cap_filt != filt_rows(1) || cap_stv != steer_now(1))) {   // [ink-steer] steered variant
            CU(cudaGraphExecDestroy(gstep));   // a depth bucket changed: recapture
            gstep = nullptr;
        }
        if (!gstep) {
            cap_ns[0] = attn_splits(1, true);
            cap_ns[1] = attn_splits(1, false);
            cap_C[0] = tbK(pos, true);
            cap_C[1] = tbK(pos, false);
            cap_filt = filt_rows(1);
            cap_stv = steer_now(1);
            cudaGraph_t g;
            capturing = true;
            CU(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
            body(1);
            head(1);
            if (dr_on) dr_ctx(1, IOTA);
            CU(cudaStreamEndCapture(st, &g));
            capturing = false;
            ginst(&gstep, g);
        }
        if (gstep) CU(cudaGraphLaunch(gstep, st));
        else {
            body(1);
            head(1);
            if (dr_on) dr_ctx(1, IOTA);
        }
        CU(cudaStreamSynchronize(st));
        pos += 1;
        return hpos[1];
    }
