// ---------------------------------------------------------------- public engine API (hy4.h)

void set_mm(Engine* E, const uint16_t* emb, int n_emb, const int* rope3, int n_rope, int rope_delta) {
    if (!E) return;
    E->mm_emb = reinterpret_cast<const bf16*>(emb);
    E->mm_count = std::max(0, n_emb);
    E->mm_cursor = 0;
    E->mm_rope3 = rope3;
    E->mm_rope_n = std::max(0, n_rope);
    E->mm_rope_delta = rope_delta;
    E->mm_active = (emb != nullptr || rope3 != nullptr);
}

int prefill(Engine* E, const std::vector<int>& ids, std::vector<float>* nll, std::vector<int>* argmax, int follow) {
    (void)follow;
    if (g_prof.on) g_prof.flush();
    DCHECK(!ids.empty(), "prefill: empty prompt");
    const int n_tot = (int)ids.size();
    DCHECK(E->pos + n_tot <= E->o.maxctx, "prefill: %d + %d exceeds maxctx %d", E->pos, n_tot, E->o.maxctx);

    const bool mm_active = E->mm_active;
    const int* mm_rope3 = mm_active ? E->mm_rope3 : nullptr;
    const int mm_rope_n = mm_active ? E->mm_rope_n : 0;
    const int mm_rope_delta = mm_active ? E->mm_rope_delta : 0;
    struct MmGuard {
        Engine* E;
        ~MmGuard() {
            E->mm_active = false;
            E->mm_emb = nullptr;
            E->mm_count = 0;
            E->mm_cursor = 0;
            E->mm_rope3 = nullptr;
            E->mm_rope_n = 0;
            E->mm_rope_delta = 0;
            for (auto& r : E->R) r.d_rope3_cur = nullptr;
        }
    } mm_guard{E};

    dyn_apply_all(E, true);
    memset(E->pf_prompt_cnt, 0, sizeof(E->pf_prompt_cnt));
    E->pf_used_pfs_any = false;
    E->pf_used_ws_any = false;

    const int s0 = E->pos;
    if (E->snap_mark_pos == s0 && s0 > 0) capture_snap_tp(E, s0);

    E->toks.insert(E->toks.end(), ids.begin(), ids.end());
    E->pos += n_tot;
    E->dfly_have_draft = false;
    E->dfly_acc_ema = 2.5f;
    E->dfly_skip_cd = 0;
    E->lk_pre_ready = false;
    E->lk_hold = 0;

    if (nll) nll->assign(std::max(0, n_tot - 1), 0.f);
    if (argmax) argmax->assign(std::max(0, n_tot - 1), 0);

    int last_tok = 0;
    const int C = E->o.chunk;
    {
        PrefillWsGuard ws_guard(E);
        for (int c0 = 0; c0 < n_tot;) {
            if (E->pf_abort && *E->pf_abort) {
                if (mm_active && c0 > 0) {
                    if (mm_rope3 && c0 <= mm_rope_n)
                        E->rope_delta = mm_rope3[(size_t)(c0 - 1) * 3] - (s0 + c0 - 1);
                    else
                        E->rope_delta = mm_rope_delta;
                }
                E->pos = s0 + c0;
                E->toks.resize((size_t)E->pos);
                while (!E->cps.empty() && E->cps.back().pos > E->pos) E->cps.pop_back();
                E->dfly_have_h = false;
                E->dfly_have_draft = false;
                E->lk_pre_ready = false;
                throw PrefillAborted("prefill aborted by client disconnect");
            }
            const int s = s0 + c0;
            int m = std::min(C, n_tot - c0);
            // Split cleanly at snap_mark_pos so the prompt-end snapshot captures exact state at P
            if (E->snap_mark_pos > s && E->snap_mark_pos < s + m) m = E->snap_mark_pos - s;
            // Split cleanly at periodic checkpoint multiples (HY4_CP_STEP) for bit-exact partial-prefix reuse
            if (E->cp_step > 0) {
                const int next_cp = ((s / E->cp_step) + 1) * E->cp_step;
                if (next_cp > s && next_cp < s + m) m = next_cp - s;
            }
            // Split cleanly at mm_rope_n so a chunk never straddles 3D M-RoPE and post-image scalar delta
            if (mm_rope3 && c0 < mm_rope_n && c0 + m > mm_rope_n) m = mm_rope_n - c0;

            const int* chunk_rope3 = (mm_rope3 && c0 < mm_rope_n) ? (mm_rope3 + (size_t)c0 * 3) : nullptr;
            if (mm_active && !chunk_rope3) E->rope_delta = mm_rope_delta;

            ensure_x_ik_capacity(E, s + m);
            if (m > MAXR) pf_ws_borrow(E);
            else pf_ws_release(E);

            run_forward_block(E, s, m, m <= MAXR, chunk_rope3);

            if (E->snap_mark_pos == s + m) capture_snap_tp(E, s + m);
            if (E->cp_step > 0 && ((s + m) % E->cp_step) == 0 && (s + m) >= E->cp_step) {
                capture_cp_tp(E, s + m);
            }

            if (nll || argmax) {
                const int eval_n = std::min(m, (n_tot - 1) - c0);
                if (eval_n > 0) {
                    head_eval(E, 0, eval_n, argmax ? (argmax->data() + c0) : nullptr,
                              nll ? (ids.data() + c0 + 1) : nullptr, nll ? (nll->data() + c0) : nullptr, nullptr, false);
                }
            }
            if (c0 + m == n_tot) {
                head_eval(E, m - 1, 1, &last_tok, nullptr, nullptr, nullptr, true);
                dfly_save_target_h(E, 0, m <= MAXR ? m - 1 : 0);
            }
            c0 += m;
        }
    }
    if (mm_active) {
        if (mm_rope3 && mm_rope_n > 0 && n_tot < mm_rope_n - 1)
            E->rope_delta = mm_rope3[(size_t)(n_tot - 1) * 3] - (s0 + n_tot - 1);
        else
            E->rope_delta = mm_rope_delta;
    }
    pf_warm_cache_tp(E, n_tot);
    verify_pool_integrity(E, "post_prefill");
    return last_tok;
}
