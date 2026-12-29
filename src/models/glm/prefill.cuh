// GLM engine: prompt forward. Lines 2946-3251 of src/glm/glm.cu before the split.
// Holds: Engine::pf_gate, Worker::pf_abort, Engine::forward, Worker::mtp_prefill, mla_cache, dump, Engine::reset.
// A piece of engine.cu, included there inside namespace glm after load.cuh; not a standalone header.
// [glm-rel-pfgate] worker `rank` before a layer of a gated prefill (win_start: layer 0 of a window). true: stop here.
// [glm-rel3-cancel] stop_win is set only while every card waits at the same gate (job_cancel), so every card stops at
// that gate: at a window start, or (pf_cancel_mid) before any layer inside the window
bool Engine::pf_gate(int rank, bool win_start, int prog) {
    std::unique_lock<std::mutex> lk(pfg.mu);
    const bool here = win_start || (pf_cancel_mid && pf_mid_ok);
    if (here && pfg.stop_win) return true;
    if (rank == 0) pfg.prog = prog;
    while (!pfg.free && pfg.used[rank] >= pfg.credit) {
        pfg.waiting++;
        pfg.cv.notify_all();
        pfg.cv.wait(lk);
        pfg.waiting--;
        if (here && pfg.stop_win) return true;
    }
    pfg.used[rank]++;
    return false;
}

// [glm-rel3-cancel] a window stopped before layer l (every card at the same gate, so every card has queued exactly the
// layers < l, collectives included): its queued work runs to its end on every stream of this card (the copy-engine
// thread has issued this card's copies of every all-reduce queued so far: ar_ce takes their events before it returns),
// then the per-window state that the next layer or window would consume goes. The rows the window wrote stay dead
// (the caller rolls back to the window start).
void Worker::pf_abort() {
    CUDA_CHECK(cudaSetDevice(dev));
    for (cudaStream_t s_ : {st, krst, gst, cms, pst, ags, ost, cst, dmst, lst, bst, ce_st[0], ce_st[1], ce_st[2]})
        if (s_) CUDA_CHECK(cudaStreamSynchronize(s_));
    pn_pend = ov_pend = ov_mixA = pf_lmix = false;
    own = own_routed = false;
    sr_l = -1;
    lane_e.clear(); lane_rows.clear(); lane_w.clear();
}

// one forward of T tokens on every card; argmax per row (am) and full logits of the rows in lrows (lout [n][VOCAB])
void Engine::forward(const int* tok, int T, float* lout, std::vector<int>* am, const std::vector<int>* lrows) {
    CHECK(pos + T <= ctx, "context full (%d + %d > %d)", pos, T, ctx);
    CHECK(!ver_pending, "prefill after an uncommitted verify (KDA pointer mode)");  // r12 (review C4)
    bg_flush();
    det_wait();  // round 17: an asynchronous cache restore has landed
    kda_mat();  // round 11: the prefill reads S
    if (bg_bound) run_all([&](Worker& w) { CUDA_CHECK(cudaStreamSynchronize(w.bst)); });  // boundary copies landed
    const int n0 = pos;
    mla_need(pos + T);  // round 26: the MLA pages under the new rows are taken before the prefill set is lent
    // windows of equal size (round 10: one window as wide as the prompt where VRAM allows)
    lend(pf_window(T));
    std::vector<std::vector<float>> mxv(ngpu), parts(ngpu);
    std::vector<std::vector<int>> mxi(ngpu);
    std::vector<float> lastv(ngpu, -1e30f);
    std::vector<int> lasti(ngpu, 0);
    const bool gated = pfg.on;  // [glm-rel-pfgate]
    std::vector<int> stop_at(ngpu, -1);
    // [glm-rel3-cancel] a gated live continuation (ck_prefill: from the live end, no MTP row rewritten) saves its start
    const bool keep = gated && pf_keep && n0 > 0 && !mtp_prev && pf_ws_ready();
    pf_live_kept = false;
    {
        std::lock_guard<std::mutex> lk(pfg.mu);
        pf_mid_ok = !(gated && pf_keep && !keep);  // review R3-M1: an unsaved live continuation stops at window starts only
    }
    run_all([&](Worker& w) {
        const int r = w.p.rank;
        const int nv = w.p.v1 - w.p.v0;
        w.stv = steer_on();  // [glm-steer] this sequence's selection (prefill passes run eagerly)
        // round 18: a forward resuming at a cut / restored snapshot also writes the MTP cache row n0 - 1 (its hidden in
        // mh, the next token tok[0]): a split prefill never writes that row otherwise
        if (mtp && !mtp_off && mtp_prev && n0 > 0) w.mtp_prev_row(tok[0], n0 - 1);
        if (keep) {  // [glm-rel3-cancel] the state a stop in window 0 goes back to
            const auto ts = std::chrono::steady_clock::now();
            w.ck_io(pf_ws[r], n0, true, false);
            if (ck_log && r == 0)
                fprintf(stderr, "[glm] cancel save at %d: %.1f ms\n", n0,
                        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts).count());
        }
        for (int c0 = 0; c0 < T; c0 += w.mx) {
            const int nt = std::min(w.mx, T - c0);
            if (gated && pf_gate(r, true, n0 + c0)) {  // (a cancel: the window is not started)
                w.pf_abort();  // [glm-rel3-cancel] (also the next window's early expert staging done)
                stop_at[r] = c0;
                break;
            }
            CUDA_CHECK(cudaMemcpyAsync(w.d_tok, tok + c0, nt * 4, cudaMemcpyHostToDevice, w.st));
            embed(w.d_tok, emb, w.R, nt, w.st);
            if (!dump_dir.empty() && r == 0) w.dump("R_in", -1, w.R, (size_t)nt * RW);
            const bool pn = w.mxa < w.mx || (pf_pn && pf_w8 && ngpu > 1 && nt >= 4096 && dump_dir.empty());
            CHECK(!pn || dump_dir.empty(), "dumps need GLM_PF_PN=0");
            const bool ov = !pn && pf_ov && ngpu > 1 && nt >= 4096 && dump_dir.empty();
            if (pn) w.pn_split(nt);
            // round 20: row-owner merge / mHC / router (opt-in GLM_PF_OWN=1); P2P parts windows only
            w.own = pn && pf_own && ngpu > 1 && dump_dir.empty() && pf_mm && pf_mhc2 && w.own_ok(nt);
            if (pfstat && r == 0) fprintf(stderr, "[glm] window %d rows: %d parts, owner %s\n", nt, pn ? w.pn_n : 1, w.own ? "on" : "off");
            // ring DMA next to the attention below 12K rows (DMA-bound MoE: 4K +15 %, 8K +8 %), with the MoE above
            // (the DMA next to the attention all-reduces costs 1-3 % at 16-32K)
            w.sr_early = pf_ring_early >= 0 ? pf_ring_early != 0 : nt < 20480;  // 16K: 3,029 -> 3,159 with the grouped gate/up
            bool stop = false;
            for (int l = 0; l < nl; l++) {
                if (gated && l > 0 && pf_gate(r, false, n0 + c0 + (int)((long long)nt * l / nl))) { stop = true; break; }
                if (pn) w.layer_pn(l, nt, n0 + c0);
                else if (ov) w.layer_ov(l, nt, n0 + c0);
                else w.layer(l, nt, n0 + c0);
                if (!dump_dir.empty() && r == 0) w.dump("R", l, w.R, (size_t)nt * RW);
            }
            if (stop) {  // [glm-rel3-cancel] a cancel inside the window: back to its start
                w.pf_abort();
                stop_at[r] = c0;
                break;
            }
            const bool owned = pn && w.own;
            if (pn) w.pn_finish();
            w.own = false;
            if (ov) w.ov_finish();
            if (!owned) final_norm(w.R, w.final_norm, w.xb, w.sum, nt, w.st);  // (owner mode: done by pn_finish)
            int cke = -1;  // round 18: snapshot due at this window end
            for (auto& pe : ck_plan) if (pe.first == n0 + c0 + nt) cke = pe.second;
            if (cke >= 0)
                CUDA_CHECK(cudaMemcpyAsync(w.ck_h, w.sum + (size_t)(nt - 1) * H, H * 4, cudaMemcpyDeviceToDevice, w.st));
            if (hid_dump && r == 0)
                CUDA_CHECK(cudaMemcpyAsync(hid_dump + (size_t)c0 * H, w.sum, (size_t)nt * H * 4, cudaMemcpyDeviceToHost, w.st));
            // round 17 (advisor P1, GLM_PF_LAST1=0 off): only the prompt's last row is read (no argmax list, no selected
            // rows) -> one row through the lm_head instead of its 256-row block, ~200 KB to the host instead of ~53 MB
            const bool last1 = pf_last1 && !am && !lrows && c0 + nt == T;
            if (last1) {
                w.lin(w.lm, nullptr, w.xb + (size_t)(nt - 1) * H, w.logits, 1);
                std::vector<float> hl((size_t)nv);
                CUDA_CHECK(cudaMemcpyAsync(hl.data(), w.logits, hl.size() * 4, cudaMemcpyDeviceToHost, w.st));
                CUDA_CHECK(cudaStreamSynchronize(w.st));
                int bi = 0;
                for (int j = 1; j < nv; j++) if (hl[j] > hl[bi]) bi = j;
                lastv[r] = hl[bi];
                lasti[r] = w.p.v0 + bi;
                if (lout) memcpy(lout + w.p.v0, hl.data(), (size_t)nv * 4);
            }
            // logits in blocks of 256 rows: local argmax (+ selected full rows)
            for (int b0 = 0; b0 < nt && !last1; b0 += 256) {
                const int nb = std::min(256, nt - b0);
                const bool need = am || (lrows && std::any_of(lrows->begin(), lrows->end(), [&](int x) {
                    return x >= c0 + b0 && x < c0 + b0 + nb; })) || c0 + b0 + nb == T;
                if (!need) continue;
                w.lin(w.lm, nullptr, w.xb + (size_t)b0 * H, w.logits, nb);
                std::vector<float> hl((size_t)nb * nv);
                CUDA_CHECK(cudaMemcpyAsync(hl.data(), w.logits, hl.size() * 4, cudaMemcpyDeviceToHost, w.st));
                CUDA_CHECK(cudaStreamSynchronize(w.st));
                for (int i = 0; i < nb; i++) {
                    const int row = c0 + b0 + i;
                    const float* x = hl.data() + (size_t)i * nv;
                    if (am) {
                        int bi = 0;
                        for (int j = 1; j < nv; j++) if (x[j] > x[bi]) bi = j;
                        mxv[r].push_back(x[bi]);
                        mxi[r].push_back(w.p.v0 + bi);
                    }
                    if (row == T - 1) {
                        int bi = 0;
                        for (int j = 1; j < nv; j++) if (x[j] > x[bi]) bi = j;
                        lastv[r] = x[bi];
                        lasti[r] = w.p.v0 + bi;
                    }
                    int li = -1;
                    if (lrows) { auto it = std::find(lrows->begin(), lrows->end(), row); if (it != lrows->end()) li = (int)(it - lrows->begin()); }
                    else if (lout && row == T - 1) li = 0;
                    if (li >= 0 && lout) memcpy(lout + (size_t)li * VOCAB + w.p.v0, x, (size_t)nv * 4);
                }
            }
            if (mtp) w.mtp_prefill(tok, T, c0, nt, n0);  // after the logits: it reuses xb / R
            if (cke >= 0) w.ck_io(ck[cke].buf[r], n0 + c0 + nt, true);
        }
        CUDA_CHECK(cudaStreamSynchronize(w.st));
        w.stv = false;  // [glm-steer] (review L7)
    });
    pf_stop_rows = stop_at[0];
    for (int r = 1; r < ngpu; r++) CHECK(stop_at[r] == stop_at[0], "gated prefill: cards stopped at different windows");
    if (pf_stop_rows >= 0) {  // [glm-rel-pfgate] a cancel: the rows of the whole windows stay (a consistent state)
        if (pf_stop_rows == 0 && keep) {  // [glm-rel3-cancel] stopped in window 0: the KDA / conv / ring state of n0 back
            run_all([&](Worker& w) { w.ck_io(pf_ws[w.p.rank], n0, false, false); });
            pf_live_kept = true;
        }
        pos += pf_stop_rows;
        mtp_prev = false;
        ck_plan.clear();
        run_all([&](Worker& w) {
            CUDA_CHECK(cudaMemcpyAsync(w.d_pos, &pos, 4, cudaMemcpyHostToDevice, w.st));
            CUDA_CHECK(cudaStreamSynchronize(w.st));
        });
        unlend();
        return;
    }
    if (am) {
        am->assign(T, 0);
        for (int t = 0; t < T; t++) {
            int best = 0;
            for (int r = 1; r < ngpu; r++) if (mxv[r][t] > mxv[best][t]) best = r;
            (*am)[t] = mxi[best][t];
        }
    }
    {
        int best = 0;
        for (int r = 1; r < ngpu; r++) if (lastv[r] > lastv[best]) best = r;
        last_tok = lasti[best];
    }
    pos += T;
    mtp_prev = false;
    ck_plan.clear();
    run_all([&](Worker& w) {
        CUDA_CHECK(cudaMemcpyAsync(w.d_pos, &pos, 4, cudaMemcpyHostToDevice, w.st));
        CUDA_CHECK(cudaStreamSynchronize(w.st));
    });
    {
        const auto tu = std::chrono::steady_clock::now();
        unlend();
        if (pfstat && st_pflane_e)
            fprintf(stderr, "[glm] prefill %d rows: CPU lane %lld experts, %lld rows, %.1f ms\n", T, st_pflane_e, st_pflane_rows,
                    st_pflane_us / 1e3);
        st_pflane_us = 0; st_pflane_e = st_pflane_rows = 0;
        if (pfstat)
            for (auto& wp : W) {
                Worker& w = *wp;
                fprintf(stderr, "[glm] prefill %d rows: card %d host waits: peer events %.1f ms, MLA union %.1f, MoE routing %.1f, lane %.1f\n",
                        T, w.p.rank, w.hw_ce_us / 1e3, w.hw_mla_us / 1e3, w.hw_moe_us / 1e3, w.hw_lane_us / 1e3);
                w.hw_ce_us = w.hw_mla_us = w.hw_moe_us = w.hw_lane_us = 0;
            }
        if (pfstat) fprintf(stderr, "[glm] prefill %d rows: unlend (re-seed) %.1f ms\n", T,
                            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tu).count());
    }
}

// MTP rows of a prefill chunk: positions n0 + c0 + i with the hidden of row i (in sum) and token c0 + i + 1; the last
// prompt row (no next token yet) only keeps its hidden for the first decode catch-up (mh row 0)
void Worker::mtp_prefill(const int* tok, int T, int c0, int nt, int n0) {
    Layer& Y = L[MTP_L];
    if (c0 + nt == T) CUDA_CHECK(cudaMemcpyAsync(mh, sum + (size_t)(nt - 1) * H, H * 4, cudaMemcpyDeviceToDevice, st));
    const int nr = c0 + nt == T ? nt - 1 : nt;
    if (nr <= 0) return;
    // GLM_MTP=0: only a draft pass reads these rows, and no reply of this process can have one (spec_start: k = 0; a parked reply keeps its k). Snapshots, the archive and parking copy what lies there
    if (E->mtp_off) {
        CUDA_CHECK(cudaStreamSynchronize(st));  // (as below: the window's work is done)
        return;
    }
    CUDA_CHECK(cudaMemcpyAsync(d_tok, tok + c0 + 1, (size_t)nr * 4, cudaMemcpyHostToDevice, st));
    bf16* xc = (bf16*)R;
    float* xr = R + (size_t)nr * H;
    mtp_in(d_tok, E->emb, sum, mw.enorm, mw.hnorm, xc, nr, st);
    // keep the eh input rows: R is free after the final norm
    lin(mw.eh, nullptr, xc, xr, nr);
    add_rms(xr, nullptr, Y.in_ln, xf, xb, nr, st);
    // r12 (prefill review F5): decode recomputes the MTP pass from mh, so the prefill only has to fill the MTP layer's
    // cache (latents, index keys, pool keys); its attention, MoE and both all-reduces over every prompt row were dead
    // work. GLM_PF_MTPFULL=1: the old full pass (same cache rows)
    const bool full = E->pf_mtpfull;
    {   // in parts of <= mxa rows (scratch and index-key ring of one part)
        const Acts base = *this;
        for (int r0 = 0; r0 < nr; r0 += mxa) {
            const int m = std::min(mxa, nr - r0);
            view_from(*this, base, r0);
            if (full) {
                mla(MTP_L, m, n0 + c0 + r0);
                allreduce(m);
            } else mla_cache(MTP_L, m, n0 + c0 + r0);
        }
        static_cast<Acts&>(*this) = base;
    }
    if (full) {
        add_rms(xr, sum, Y.post_ln, xf, xb, nr, st);
        moe(MTP_L, nr);
        allreduce(nr);
    }
    CUDA_CHECK(cudaStreamSynchronize(st));
}
// cache rows of an MLA layer only (what decode reads): projections, latents / index keys, pool keys
void Worker::mla_cache(int l, int T, int n0) {
    Layer& Y = L[l];
    float* proj = big;
    float* wi = proj + (size_t)T * MLA_IN;
    bf16* qr = bigb;
    lin(Y.mw_in, xf, xb, proj, T);
    mla_prep(proj, Y.q_a_ln, Y.kv_a_ln, Y.ik_w, Y.ik_b, qr, Y.kc, Y.ki, Y.gsc, wi, n0, T, st, nullptr, E->kring);
    pool_keys(Y.ki, Y.gsc, Y.ape, Y.pk, n0 / POOL, (n0 + T) / POOL, st, E->kring);
}

void Worker::dump(const char* name, int l, const float* d, size_t n) {
    std::vector<float> h(n);
    CUDA_CHECK(cudaMemcpyAsync(h.data(), d, n * 4, cudaMemcpyDeviceToHost, st));
    CUDA_CHECK(cudaStreamSynchronize(st));
    char fn[512];
    snprintf(fn, sizeof fn, "%s/%s_%d_p%d.f32", E->dump_dir.c_str(), name, l, E->pos);
    FILE* f = fopen(fn, "wb");
    CHECK(f, "dump %s", fn);
    fwrite(h.data(), 4, n, f);
    fclose(f);
}

void Engine::reset(bool keep_ck) {
    pos = 0;
    if (keep_ck) lv.clear();  // [glm-conv-arc]: the archive keeps what snapshots need (ck_prefill saved it first)
    else ck_forget();         // round 18: no cache rows behind any prefix snapshot any more
    ver_pending = false;  // the state is zeroed below
    bg_flush();
    run_all([&](Worker& w) { CUDA_CHECK(cudaMemsetAsync(w.d_pos, 0, 4, w.st)); });
    run_all([&](Worker& w) {
        for (auto& Y : w.L) {
            if (Y.S) CUDA_CHECK(cudaMemsetAsync(Y.S, 0, (size_t)w.p.nh() * KD * KD * 4, w.st));
            if (w.d_acc) CUDA_CHECK(cudaMemsetAsync(w.d_acc, 0, 8, w.st));
            if (Y.conv_hist) CUDA_CHECK(cudaMemsetAsync(Y.conv_hist, 0, (size_t)9 * w.p.nh() * KD * 4, w.st));
        }
        CUDA_CHECK(cudaStreamSynchronize(w.st));
    });
    det_restore();  // round 17: a new sequence starts from the seeded cache state (GLM_DET=0 off)
    // round 26: only the first MLA page stays held (no row is live after a reset); ck_prefill's fresh start (keep_ck)
    // sets the pages of its first prefill instead (review r26 M1: no seed refill of slots the prefill takes again)
    if (!keep_ck) mla_set(0);
}

