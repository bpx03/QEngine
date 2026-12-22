
static int decode_impl(Engine* E, int t, StepTimes* tm, float* logits_out, bool allow_sample) {
    ensure_dec_thread_pinned(E);
    static const bool prof_env = getenv("HY4_TP_PROF") && atoi(getenv("HY4_TP_PROF")) != 0;
    if (prof_env) {
        g_prof.on = true;
        g_prof.ensure(E->plan);
    }
    auto t0 = clk::now();
    DCHECK(E->pos + 1 <= E->o.maxctx, "decode: pos %d exceeds maxctx %d", E->pos, E->o.maxctx);
    dyn_apply_all(E, false);

    const int s = E->pos;
    E->toks.push_back(t);
    E->pos++;
    E->lk_pre_ready = false;

    E->step_wait_route_ms = 0.0;
    E->step_cpu_ms = 0.0;
    E->step_lane_bytes = 0;
    E->step_nucold = 0;
    ensure_x_ik_capacity(E, E->pos);
    run_forward_block(E, s, 1, true);
    int next_tok = 0;
    head_eval(E, 0, 1, &next_tok, nullptr, nullptr, logits_out, allow_sample);
    dfly_save_target_h(E, 0, 0);
    maybe_capture_cp_decode(E, s, E->pos);

    auto td0 = clk::now();
    record_decode_routes(E, 1);
    if (E->o.dyn && !E->all_vram) dyn_update_decode(E, 1, tm);
    const double dyn_ms = ms_since(td0);
    double head_ms = 0.0;
    if (g_prof.on) g_prof.finish(dyn_ms, &head_ms);

    if (tm) {
        tm->total += ms_since(t0);
        tm->wait_route += E->step_wait_route_ms;
        tm->cpu += E->step_cpu_ms;
        tm->lane_bytes += (double)E->step_lane_bytes;
        tm->host_bytes += (double)E->step_lane_bytes;
        tm->nucold += E->step_nucold;
        tm->head += head_ms;
        tm->rows += 1;
        tm->plain += 1;
    }
    return next_tok;
}

int decode(Engine* E, int t, StepTimes* tm) { return decode_impl(E, t, tm, nullptr, true); }
int decode_logits(Engine* E, int t, float* out) { return decode_impl(E, t, nullptr, out, false); }
int decode_logits_plain(Engine* E, int t, float* out) {
    E->dfly_have_draft = false;
    return decode_impl(E, t, nullptr, out, false);
}

// Wave 4C: Prompt Lookup n-gram suffix matcher (longest recent match >= lk_min in last 256K tokens).
static int lookup_find(const Engine* E, int t, int* out, int maxd) {
    const int Lmin = E->lk_min;
    if (Lmin <= 0 || maxd <= 0) return 0;
    const std::vector<int>& h = E->toks;
    const int H = (int)h.size();
    if (H < Lmin + 1) return 0;
    const int t_prev = h[H - 1];
    const int jlo = std::max(Lmin - 1, H - 1 - 262144);
    int bj = -1, bl = 0;
    for (int j = H - 2; j >= jlo; j--) {
        if (h[j] != t) continue;
        if (Lmin >= 2 && h[j - 1] != t_prev) continue;
        int L = (Lmin >= 2) ? 2 : 1;
        while (L < 32 && j - L >= 0 && h[j - L] == h[H - L]) L++;
        if (L > bl) {
            bl = L;
            bj = j;
            if (L >= 32) break;
        }
    }
    if (bl < Lmin) return 0;
    const int nd = std::min(maxd, std::max(2, bl));
    int k = 0;
    for (int i = bj + 1; i < H && k < nd; i++) {
        if (h[i] < 0 || h[i] >= V) break;
        out[k++] = h[i];
        if (h[i] == EOS) break;
    }
    return k;
}

static int decode_spec_tp(Engine* E, int t, std::vector<int>& out, StepTimes* tm, int cap) {
    ensure_dec_thread_pinned(E);
    DCHECK(t >= 0 && t < V, "decode_spec: token id %d", t);
    if (cap == 1 || E->pos + 2 > E->o.maxctx) {
        out.push_back(decode_impl(E, t, tm, nullptr, true));
        if (tm) tm->npass += 1;
        return 1;
    }

    int max_lk = std::min(MAXR - 1, E->o.maxctx - E->pos - 1);
    if (cap > 0) max_lk = std::min(max_lk, cap - 1);

    int lk[MAXR] = {};
    int nlk = 0;
    bool lk_from_pre = false;
    if (E->lk_min > 0 && max_lk > 0) {
        if (E->lk_pre_ready && E->lk_pre_pos == E->pos && E->lk_pre_anchor == t) {
            nlk = std::min(E->lk_pre_nd, max_lk);
            for (int j = 0; j < nlk; j++) lk[j] = E->lk_pre_drafts[j];
            lk_from_pre = true;
        } else if (E->lk_hold > 0) {
            E->lk_hold--;
        } else {
            nlk = lookup_find(E, t, lk, max_lk);
        }
    }
    E->lk_pre_ready = false;

    bool dfly_can = E->dfly_on && E->dfly_have_h && E->pos >= 1 && E->pos + DFLY_QW <= E->o.maxctx;
    if (dfly_can && E->dfly_adapt && E->dfly_skip_cd > 0) {
        E->dfly_skip_cd--;
        // Lift EMA above the 1.45 cooldown floor once cooldown ends so the recovery probe gets a fair shot
        // (stays < 1.95 so the probe still uses conservative n<=2 / tau+0.20).
        if (E->dfly_skip_cd == 0 && E->dfly_acc_ema < 1.55f) E->dfly_acc_ema = 1.55f;
        dfly_can = false;
    }
    const bool dfly_ready = dfly_can && E->dfly_have_draft && E->dfly_draft_pos == E->pos && E->dfly_draft_anchor == t;
    const bool lk_direct = (nlk > 0) && (!dfly_can || (!dfly_ready && (lk_from_pre || nlk >= 3)));

    const int eff_dspark_n = (E->dfly_adapt && E->dfly_acc_ema < 1.95f) ? std::min(E->o.dspark_n, 2) : E->o.dspark_n;
    const float eff_dspark_tau =
        (E->dfly_adapt && E->dfly_acc_ema < 1.95f && E->o.dspark_tau > 0.f)
            ? std::min(0.85f, E->o.dspark_tau + 0.20f)
            : E->o.dspark_tau;

    auto t0 = clk::now();
    double draft_ms = 0.0;
    bool use_lk = false;
    int nd = 0;
    const int* dd = E->drafts;

    if (lk_direct) {
        use_lk = true;
        dd = lk;
        nd = nlk;
    } else if (dfly_can) {
        if (!dfly_ready) {
            auto td0 = clk::now();
            dfly_draft_tp(E, E->pos, t, E->dfly_src_row, eff_dspark_n, eff_dspark_tau);
            draft_ms += ms_since(td0);
        }
        int nd_dfly = std::clamp(eff_dspark_n, 1, DFLY_N);
        nd_dfly = std::min(nd_dfly, E->dfly_draft_nd);
        if (!E->df_opt && eff_dspark_tau > 0.f) {
            float cp = 1.f;
            int k = 0;
            while (k < nd_dfly && (cp *= (1.f / (1.f + expf(-E->dconf[k])))) >= eff_dspark_tau) k++;
            nd_dfly = k;
        }
        if (cap > 0) nd_dfly = std::min(nd_dfly, cap - 1);
        if (nlk > nd_dfly && (nd_dfly == 0 || lk[0] == E->drafts[0])) {
            use_lk = true;
            dd = lk;
            nd = nlk;
        } else {
            use_lk = false;
            dd = E->drafts;
            nd = nd_dfly;
        }
    } else if (nlk > 0) {
        use_lk = true;
        dd = lk;
        nd = nlk;
    } else {
        out.push_back(decode_impl(E, t, tm, nullptr, true));
        if (tm) tm->npass += 1;
        return 1;
    }

    if (cap > 0) nd = std::min(nd, cap - 1);
    nd = std::min(nd, std::min(MAXR - 1, E->o.maxctx - E->pos - 1));
    const int R = nd + 1;
    const int s = E->pos;
    DCHECK(s + R <= E->o.maxctx, "decode_spec: pos %d + %d > maxctx %d", s, R, E->o.maxctx);

    dyn_apply_all(E, false);
    E->toks.push_back(t);
    for (int j = 0; j < nd; j++) E->toks.push_back(dd[j]);
    E->pos = s + R;

    E->step_wait_route_ms = 0.0;
    E->step_cpu_ms = 0.0;
    E->step_lane_bytes = 0;
    E->step_nucold = 0;
    ensure_x_ik_capacity(E, s + R);
    auto tv0 = clk::now();
    run_forward_block(E, s, R, true);
    const double ver_ms = ms_since(tv0);
    if (ver_ms > 4.0 && ver_ms < 250.0) {
        if (R == 1) {
            E->df_t_base_ms = 0.90f * E->df_t_base_ms + 0.10f * (float)ver_ms;
        } else {
            const float est_row = ((float)ver_ms - E->df_t_base_ms) / (float)(R - 1);
            if (est_row > 1.5f && est_row < 60.f) E->df_t_row_ms = 0.90f * E->df_t_row_ms + 0.10f * est_row;
        }
    }

    auto th0 = clk::now();
    int g[MAXR] = {};
    int a = 0;
    if (E->samp_on) {
        // Compute vocab-parallel logits + local top-64 pairs on all ranks, then exact speculative acceptance on Rank 0
        E->pool.run([&](int rank) {
            RankState& c = E->R[rank];
            cudaStream_t st = c.st;
            k_sumsq<<<R, 256, 0, st>>>(c.h, HC * D, c.ss);
            sgemm(c.blas, c.h, HC * D, c.hc_head_fn, HC * D, c.mix, HC, R, HC, HC * D);
            k_hc_head_pre<<<cdiv((size_t)R * HC, 256), 256, 0, st>>>(
                c.mix, c.ss, c.hc_head_scale, c.hc_head_base, R, c.hpre);
            k_hc_pre<<<cdiv((size_t)R * D, 256), 256, 0, st>>>(c.h, c.hpre, R, c.head_x);
            rms(st, c.head_x, D, c.fnorm, c.head_x, D, R, D);
            head_rows_gemv_local(R, c.head, c.rp.vr, c.head_x, c.d_logits, st);
            samp_topk_local(c.d_logits, c.rp.vr, R, c.rp.v0, c.d_spairs, st);
            DCK(cudaMemcpyAsync(c.h_spairs, c.d_spairs, (size_t)R * SAMP_TOPK * 2 * 4,
                                cudaMemcpyDeviceToHost, st));
            DCK(cudaStreamSynchronize(st));
        });
        RankState& c0 = E->R[0];
        const int eff_ng = upload_spairs_to_rank0(E, R);
        int in_toks[MAXR + 1];
        in_toks[0] = t;
        for (int j = 0; j < nd; j++) in_toks[j + 1] = dd[j];
        samp_merge_accept(E->samp, c0.d_spairs_all, eff_ng, in_toks, nd, s, EOS, -1, E->h_emit, c0.st);
        DCK(cudaStreamSynchronize(c0.st));
        a = E->h_emit[0] - 1;
        DCHECK(a >= 0 && a <= nd, "decode_spec: sampled acceptance %d of %d", a, nd);
        for (int j = 0; j <= a; j++) g[j] = E->h_emit[1 + j];
    } else {
        head_eval(E, 0, R, g, nullptr, nullptr, nullptr, false);
        while (a < nd && dd[a] == g[a]) a++;
    }
    const double head_ms = ms_since(th0);

    if (use_lk) {
        E->lk_passes++;
        E->lk_verified += nd;
        E->lk_accepted += a;
        if (a == 0) E->lk_hold = 8;
    } else if (E->dfly_adapt && nd > 0) {
        E->dfly_acc_ema = 0.80f * E->dfly_acc_ema + 0.20f * (float)(a + 1);
        if (E->dfly_acc_ema < 1.45f) E->dfly_skip_cd = 12;
    }

    for (int j = 0; j < a; j++)
        if (g[j] == EOS) { a = j; break; }
    for (int j = 0; j <= a; j++) out.push_back(g[j]);

    // Update dynamic LFU ONLY on the (a + 1) accepted rows (deferred after DFly2 when HY4_BG_BOUND=1 to avoid PCIe clash!)
    auto tc0 = clk::now();
    record_decode_routes(E, a + 1);
    if (!E->bg_bound && E->o.dyn && !E->all_vram) dyn_update_decode(E, a + 1, tm);
    double commit_ms = ms_since(tc0);

    // Zero-copy exact rollback to s + a + 1 (linear DSA KV/x_ik + 16-slot x_tail + 1024-slot SWA ring)
    E->toks.resize((size_t)(s + a + 1));
    E->pos = s + a + 1;
    maybe_capture_cp_decode(E, s, E->pos);

    // Save post-final_norm hidden state of last accepted row `a` on all ranks, then pre-draft next step
    dfly_save_target_h(E, a, a);
    auto td1 = clk::now();
    if (g[a] != EOS && (cap <= 0 || a + 1 < cap)) {
        int next_nlk = 0;
        if (E->lk_min > 0 && E->lk_hold == 0) {
            const int next_max = std::min(MAXR - 1, E->o.maxctx - E->pos - 1);
            if (next_max > 0) next_nlk = lookup_find(E, g[a], E->lk_pre_drafts, next_max);
        }
        if (next_nlk >= 3 || (!E->dfly_on && next_nlk >= 1)) {
            E->lk_pre_ready = true;
            E->lk_pre_pos = E->pos;
            E->lk_pre_anchor = g[a];
            E->lk_pre_nd = next_nlk;
            if (E->dfly_on) E->lk_dfly_skipped++;
        } else if (E->dfly_on && !(E->dfly_adapt && E->dfly_skip_cd > 0) && E->pos + DFLY_QW <= E->o.maxctx) {
            const int next_n = (E->dfly_adapt && E->dfly_acc_ema < 1.95f) ? std::min(E->o.dspark_n, 2) : E->o.dspark_n;
            const float next_tau =
                (E->dfly_adapt && E->dfly_acc_ema < 1.95f && E->o.dspark_tau > 0.f)
                    ? std::min(0.85f, E->o.dspark_tau + 0.20f)
                    : E->o.dspark_tau;
            dfly_draft_tp(E, E->pos, g[a], a, next_n, next_tau);
        }
    }
    draft_ms += ms_since(td1);
    if (E->bg_bound && E->o.dyn && !E->all_vram) {
        auto tc1 = clk::now();
        dyn_update_decode(E, a + 1, tm);
        commit_ms += ms_since(tc1);
    }

    if (tm) {
        tm->wait_route += E->step_wait_route_ms;
        tm->cpu += E->step_cpu_ms;
        tm->lane_bytes += (double)E->step_lane_bytes;
        tm->host_bytes += (double)E->step_lane_bytes;
        tm->nucold += E->step_nucold;
        tm->head += head_ms;
        tm->draft += draft_ms;
        tm->commit += commit_ms;
        tm->total += ms_since(t0);
        tm->npass += 1;
        tm->nacc += a;
        tm->rows = R;
        tm->plain = (nd == 0) ? 1 : 0;
    }
    return a + 1;
}

int decode_spec(Engine* E, int t, std::vector<int>& out, StepTimes* tm, int cap) {
    if (E->dfly_on || E->lk_min > 0) return decode_spec_tp(E, t, out, tm, cap);
    const int nxt = decode_impl(E, t, tm, nullptr, true);
    out.push_back(nxt);
    if (tm) tm->npass++;
    return 1;
}

void forward_rows(Engine* E, const int* t, int n, float* out) {
    ensure_dec_thread_pinned(E);
    DCHECK(n >= 1 && n <= MAXR, "forward_rows: n=%d out of [1..%d]", n, MAXR);
    DCHECK(E->pos + n <= E->o.maxctx, "forward_rows: pos %d + %d > maxctx %d", E->pos, n, E->o.maxctx);
    dyn_apply_all(E, false);

    const int s = E->pos;
    for (int i = 0; i < n; i++) E->toks.push_back(t[i]);
    E->pos += n;

    ensure_x_ik_capacity(E, E->pos);
    run_forward_block(E, s, n, true);
    head_eval(E, 0, n, nullptr, nullptr, nullptr, out, false);
    dfly_save_target_h(E, n - 1, n - 1);
    maybe_capture_cp_decode(E, s, E->pos);
    if (E->o.dyn && !E->all_vram) dyn_update_decode(E, n, nullptr);
}

void reset(Engine* E) {
    E->eg_async.wait_all();
    pf_ws_release(E);
    dyn_apply_all(E, true);
    shrink_x_ik_to_base(E);
    verify_pool_integrity(E, "post_reset");
    if (!E->route_dump_path.empty() && E->route_toks >= 512) dump_route_counts(E, true);
    E->pos = 0;
    E->toks.clear();
    E->rope_delta = 0;
    E->mm_active = false;
    E->mm_emb = nullptr;
    E->mm_count = 0;
    E->mm_cursor = 0;
    E->mm_rope3 = nullptr;
    E->mm_rope_n = 0;
    E->mm_rope_delta = 0;
    E->snap_mark_pos = -1;
    E->snap_saved_pos = -1;
    E->cps.clear();
    E->dfly_have_h = false;
    E->dfly_have_draft = false;
    E->dfly_draft_pos = -1;
    E->dfly_draft_anchor = -1;
    E->dfly_draft_nd = 0;
    E->dfly_acc_ema = 2.5f;
    E->dfly_skip_cd = 0;
    E->lk_hold = 0;
    E->lk_pre_ready = false;
    E->lk_pre_pos = -1;
    E->lk_pre_anchor = -1;
    E->lk_pre_nd = 0;
}

void set_sampling(Engine* E, float temperature, float top_p, int top_k, float min_p, unsigned long long seed) {
    E->samp_on = (temperature > 0.f);
    if (E->samp_on && E->samp) {
        RankState& c0 = E->R[0];
        DCK(cudaSetDevice(c0.dev));
        samp_set(E->samp, temperature, top_p, top_k, min_p, seed, c0.st);
        DCK(cudaStreamSynchronize(c0.st));
    }
}

double tier_reset(Engine* E) {
    if (E->total_pool_slots <= 0 || E->all_vram) return -1.0;
    auto t0 = clk::now();
    dyn_apply_all(E, true);
    for (int l = 1; l < NL; l++) {
        DynLayer& D_ = E->dyn[l];
        // Preserve static prior-pinned slots [0 .. n_static-1] (they are not in W.h_arena); reset dynamic slots only.
        for (int j = D_.n_static; j < D_.nslots; j++) {
            const int ve = D_.dyn_e[j];
            if (ve >= 0 && D_.h_dslot[ve] == D_.slot_ids[j]) D_.h_dslot[ve] = -1;
            D_.dyn_e[j] = -1;
            D_.pend_e[j] = -1;
        }
        D_.score.assign(NE, 0.f);
        D_.score_fast.assign(NE, 0.f);
        D_.score_slow.assign(NE, 0.f);
        D_.score_t.assign(NE, 0);
        D_.miss_t.assign(NE, -1000000);
        D_.pend_ops.clear();
    }
    E->pool.run([&](int rank) {
        RankState& c = E->R[rank];
        for (int l = 1; l < NL; l++) {
            DCK(cudaMemcpyAsync(c.L[l].d_dslot, E->dyn[l].h_dslot.data(), NE * 4, cudaMemcpyHostToDevice, c.st));
        }
        DCK(cudaStreamSynchronize(c.st));
    });
    E->dyn_clock = 0;
    return ms_since(t0);
}

