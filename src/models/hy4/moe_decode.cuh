
static void ensure_dec_thread_pinned(Engine* E) {
    if (!E->cpu_lane_on || E->cpu_map.tp_cpus.empty()) return;
    const pthread_t self = pthread_self();
    if (!E->dec_tid_pinned || !pthread_equal(E->pinned_dec_tid, self)) {
        pin_current_thread(E->cpu_map.tp_cpus[0]);
        E->pinned_dec_tid = self;
        E->dec_tid_pinned = true;
    }
}

static bool use_cpu_lane_for(const Engine* E, int l, int R_rows) {
    if (!E->cpu_lane_on || is_dense(l) || R_rows <= 0 || R_rows > MAXR) return false;
    return (R_rows > 1) ? (E->cpu_pct_batch > 0 && E->cpu_max_cnt_batch > 0)
                        : (E->cpu_pct_r1 > 0 && E->cpu_max_cnt_r1 > 0);
}

static void moe_decode_stage_a(Engine* E, int rank, int l, int R_rows) {
    RankState& c = E->R[rank];
    const RankLayer& W = c.L[l];
    cudaStream_t st = c.st;
    Q8DecScratch& q = c.q8;
    const int* dslot = (E->total_pool_slots > 0) ? W.d_dslot : nullptr;

    lin32(c, W.m_gate, NE, D, c.x, D, R_rows, q.logits, NE);
    k_route<<<cdiv((size_t)R_rows * 32, 256), 256, 0, st>>>(
        q.logits, W.m_gate_b, R_rows, q.rids, q.rw, nullptr, E->o.car_margin, dslot, E->o.drop_w);
    lin32(c, W.m_xl_down, ELAT, D, c.x, D, R_rows, q.lat32, ELAT, st);
    k_to_bf16s<<<cdiv((size_t)R_rows * ELAT, 256), 256, 0, st>>>(q.lat32, ELAT, R_rows, ELAT, q.xl, ELAT);
    if (rank == 0) {
        DCK(cudaMemcpyAsync(E->h_dec_rids[l], q.rids, (size_t)R_rows * TOPK * 4, cudaMemcpyDeviceToHost, st));
        DCK(cudaMemcpyAsync(E->h_dec_rw[l], q.rw, (size_t)R_rows * TOPK * 4, cudaMemcpyDeviceToHost, st));
        DCK(cudaMemcpyAsync(E->h_cpu_xl, q.xl, (size_t)R_rows * ELAT * 2, cudaMemcpyDeviceToHost, st));
    }
}

static void moe_decode_stage_b(Engine* E, int rank, int l, int R_rows) {
    RankState& c = E->R[rank];
    const RankLayer& W = c.L[l];
    cudaStream_t st = c.st;
    Q8DecScratch& q = c.q8;
    const int e_inter = c.rp.e_inter;
    const int sh_inter = c.rp.sh_inter;
    const int* dslot = (E->total_pool_slots > 0) ? W.d_dslot : nullptr;
    const char* pbase = (E->total_pool_slots > 0) ? (const char*)c.dpool : nullptr;

    // Shared expert on side stream c.st2 (overlaps GPU MoE + CPU cold-expert lane!)
    DCK(cudaEventRecord(c.ev_s0, st));
    DCK(cudaStreamWaitEvent(c.st2, c.ev_s0, 0));
    lin32(c, W.m_sh_gate, sh_inter, D, c.x, D, R_rows, q.d_shg, 2 * sh_inter, c.st2);
    lin32(c, W.m_sh_up, sh_inter, D, c.x, D, R_rows, q.d_shg + sh_inter, 2 * sh_inter, c.st2);
    k_glu_rows<<<cdiv((size_t)R_rows * sh_inter, 256), 256, 0, c.st2>>>(
        q.d_shg, c.ones, R_rows, q.d_shg + (size_t)R_rows * 2 * sh_inter, NO_CLAMP, sh_inter);
    lin32(c, W.m_sh_down, D, sh_inter, q.d_shg + (size_t)R_rows * 2 * sh_inter, sh_inter, R_rows, q.d_shy, D, c.st2);
    DCK(cudaEventRecord(c.ev_s1, c.st2));

    // GPU-side MoE: computes all hot experts + GPU share of cold experts (skips CPU-assigned cold experts)
    if (R_rows > 1) {
        k_hy4_moe_group_q8<<<1, 128, 0, st>>>(
            q.rids, q.rw, R_rows * TOPK, q.d_nuniq, q.d_uexp, q.d_ucnt, q.d_uchoice,
            dslot, E->cpu_max_cnt_batch, E->cpu_pct_batch, q.d_ucpu);
        k_hy4_moe_gu_q8_b_tp<<<dim3(2 * e_inter / 16, R_rows * TOPK), 128, 0, st>>>(
            q.d_nuniq, q.d_uexp, q.d_ucnt, q.d_uchoice, q.rw, dslot, pbase, W.d_arena,
            e_inter, c.rp.sl_bytes, c.rp.sl_gu_s, q.xl, q.act, q.d_ucpu, W.d_cold_idx);
        launch_hy4_moe_dn_q8_b_tp(c.rp.e_ng, R_rows, q.d_nuniq, q.d_uexp, q.d_ucnt, q.d_uchoice,
                                  dslot, pbase, W.d_arena, c.rp.sl_bytes, c.rp.sl_dn_q, c.rp.sl_dn_s,
                                  q.act, q.ychoice, st, q.d_ucpu, W.d_cold_idx);
        k_hy4_moe_sum<<<cdiv((size_t)R_rows * ELAT, 256), 256, 0, st>>>(q.ychoice, R_rows, q.aol, q.rw);
    } else {
        k_hy4_moe_gu_q8_tp<<<dim3(2 * e_inter / 16, R_rows * TOPK), 128, 0, st>>>(
            q.rids, q.rw, dslot, pbase, W.d_arena, e_inter, c.rp.sl_bytes, c.rp.sl_gu_s, q.xl, q.act,
            E->cpu_pct_r1, W.d_cold_idx);
        launch_hy4_moe_dn_q8_tp(c.rp.e_ng, R_rows, q.rids, q.rw, dslot, pbase, W.d_arena,
                                c.rp.sl_bytes, c.rp.sl_dn_q, c.rp.sl_dn_s, q.act, q.ychoice, st,
                                E->cpu_pct_r1, W.d_cold_idx);
        k_hy4_moe_sum<<<cdiv((size_t)R_rows * ELAT, 256), 256, 0, st>>>(q.ychoice, R_rows, q.aol);
    }
    // Rejoin c.st2 inside the same graph capture
    DCK(cudaStreamWaitEvent(st, c.ev_s1, 0));
    // [hy4-ar-early] Overlap m_xl_up(gpu_aol) + d_shy + AllReduce(c.ao) with CPU lane!
    // Mathematically identical since W.m_xl_up is linear & replicated across all N ranks.
    if (E->ar_early) {
        lin32(c, W.m_xl_up, D, ELAT, q.aol, ELAT, R_rows, q.up, D, st);
        k_add_pair4<<<cdiv((size_t)R_rows * D / 4, 256), 256, 0, st>>>(
            (float4*)c.ao, (const float4*)q.d_shy, (const float4*)q.up, (size_t)R_rows * D / 4);
        E->comm.allreduce_f32(rank, c.ao, c.ao, R_rows * D, st);
    }
}

static void moe_decode_cpu_rank0(Engine* E, int l, int R_rows) {
    RankState& c = E->R[0];
    Q8DecScratch& q = c.q8;
    const int* h_dslot = (E->total_pool_slots > 0) ? E->dyn[l].h_dslot.data() : nullptr;
    const int max_cnt = (R_rows > 1) ? E->cpu_max_cnt_batch : E->cpu_max_cnt_r1;
    const int cpu_pct = (R_rows > 1) ? E->cpu_pct_batch : E->cpu_pct_r1;

    auto tw0 = clk::now();
    DCK(cudaEventSynchronize(c.ev_xl_ready));
    E->step_wait_route_ms += ms_since(tw0);

    uint64_t lbytes = 0;
    auto tc0 = clk::now();
    const int nc = E->cpu_lane.run_layer(
        R_rows, E->h_dec_rids[l], E->h_dec_rw[l], h_dslot, max_cnt, cpu_pct,
        E->h_cpu_xl, E->cpu_slices[l], E->plan.ngpu, E->h_cpu_aol, &lbytes);
    E->step_cpu_ms += ms_since(tc0);
    E->step_lane_bytes += lbytes;
    E->step_nucold += nc;

    if (!E->ar_early) {
        DCK(cudaMemcpyAsync(q.d_cpu_aol, E->h_cpu_aol, (size_t)R_rows * ELAT * 4, cudaMemcpyHostToDevice, c.st));
    }
}

static void moe_decode_stage_c(Engine* E, int rank, int l, int R_rows) {
    RankState& c = E->R[rank];
    const RankLayer& W = c.L[l];
    cudaStream_t st = c.st;
    Q8DecScratch& q = c.q8;

    if (E->ar_early) {
        // Every rank already holds AllReduced GPU MoE + shared expert in c.ao; add replicated m_xl_up(cpu_aol) locally!
        lin32(c, W.m_xl_up, D, ELAT, q.d_cpu_aol, ELAT, R_rows, q.up, D, st);
        k_add_pair4<<<cdiv((size_t)R_rows * D / 4, 256), 256, 0, st>>>(
            (float4*)c.ao, (const float4*)c.ao, (const float4*)q.up, (size_t)R_rows * D / 4);
        if (R_rows == 1 && g_prof.on) {
            if (rank == 0) g_prof.rec(l, 4, st);
            g_prof.rec_moe(rank, l, 1, st);
        }
        rms(st, c.ao, D, W.m_cnorm, c.ao, D, R_rows, D);
        return;
    }

    if (rank == 0) {
        k_add_pair4<<<cdiv((size_t)R_rows * ELAT / 4, 256), 256, 0, st>>>(
            (float4*)q.aol, (const float4*)q.aol, (const float4*)q.d_cpu_aol, (size_t)R_rows * ELAT / 4);
    }
    lin32(c, W.m_xl_up, D, ELAT, q.aol, ELAT, R_rows, q.up, D, st);
    k_add_pair4<<<cdiv((size_t)R_rows * D / 4, 256), 256, 0, st>>>(
        (float4*)c.ao, (const float4*)q.d_shy, (const float4*)q.up, (size_t)R_rows * D / 4);
    if (R_rows == 1 && g_prof.on) {
        if (rank == 0) g_prof.rec(l, 4, st);
        g_prof.rec_moe(rank, l, 1, st);
    }
    E->comm.allreduce_f32(rank, c.ao, c.ao, R_rows * D, st);
    rms(st, c.ao, D, W.m_cnorm, c.ao, D, R_rows, D);
}

static void verify_cpu_layer_diag(Engine* E, int rank, int l, int R_rows) {
    static const bool v_on = getenv("HY4_CPU_VERIFY") && atoi(getenv("HY4_CPU_VERIFY")) != 0;
    if (!v_on || R_rows != 1 || l < 1 || l >= NL) return;
    static std::atomic<int> v_step_r[HY4_MAX_GPUS]{};
    const int call_idx = v_step_r[rank].fetch_add(1, std::memory_order_relaxed);
    const int step = call_idx / (NL - 1);
    if (step >= 3) return;

    RankState& c = E->R[rank];
    const RankLayer& W = c.L[l];
    Q8DecScratch& q = c.q8;
    cudaStream_t st = c.st;
    DCK(cudaStreamSynchronize(st));

    static float h_got[HY4_MAX_GPUS][ELAT];
    static float h_ref[HY4_MAX_GPUS][ELAT];
    static float h_chk[HY4_MAX_GPUS][HC * D];
    static int dslot_diff[HY4_MAX_GPUS];
    static float h2d_err = 0.f;
    static int dev_rids[HY4_MAX_GPUS][TOPK];
    static float dev_rw[HY4_MAX_GPUS][TOPK];
    static float step_max_rel = 0.f;
    static float step_max_hdiff = 0.f;
    static int step_worst_l = 0;

    DCK(cudaMemcpy(h_got[rank], q.aol, ELAT * sizeof(float), cudaMemcpyDeviceToHost));
    if (E->ar_early && rank == 0) {
        for (int i = 0; i < ELAT; i++) h_got[0][i] += E->h_cpu_aol[i];
    }
    DCK(cudaMemcpy(h_chk[rank], c.h, HC * D * sizeof(float), cudaMemcpyDeviceToHost));
    DCK(cudaMemcpy(dev_rids[rank], q.rids, TOPK * sizeof(int), cudaMemcpyDeviceToHost));
    DCK(cudaMemcpy(dev_rw[rank], q.rw, TOPK * sizeof(float), cudaMemcpyDeviceToHost));
    if (rank == 0) {
        float dca[ELAT];
        DCK(cudaMemcpy(dca, q.d_cpu_aol, ELAT * sizeof(float), cudaMemcpyDeviceToHost));
        float e2 = 0.f;
        for (int i = 0; i < ELAT; i++) e2 = std::max(e2, fabsf(dca[i] - E->h_cpu_aol[i]));
        h2d_err = e2;
    }
    int dd = 0;
    if (E->total_pool_slots > 0) {
        int ds[NE];
        DCK(cudaMemcpy(ds, W.d_dslot, NE * sizeof(int), cudaMemcpyDeviceToHost));
        for (int e = 0; e < NE; e++)
            if (ds[e] != E->dyn[l].h_dslot[e]) dd++;
    }
    dslot_diff[rank] = dd;

    // Recompute exact GPU-only full MoE (cpu_pct = 0) into q.aol (dead scratch after m_xl_up)
    const int* dslot = (E->total_pool_slots > 0) ? W.d_dslot : nullptr;
    const char* pbase = (E->total_pool_slots > 0) ? (const char*)c.dpool : nullptr;
    k_hy4_moe_gu_q8_tp<<<dim3(2 * c.rp.e_inter / 16, TOPK), 128, 0, st>>>(
        q.rids, q.rw, dslot, pbase, W.d_arena, c.rp.e_inter, c.rp.sl_bytes, c.rp.sl_gu_s, q.xl, q.act, 0, W.d_cold_idx);
    launch_hy4_moe_dn_q8_tp(c.rp.e_ng, 1, q.rids, q.rw, dslot, pbase, W.d_arena,
                            c.rp.sl_bytes, c.rp.sl_dn_q, c.rp.sl_dn_s, q.act, q.ychoice, st, 0, W.d_cold_idx);
    k_hy4_moe_sum<<<cdiv((size_t)ELAT, 256), 256, 0, st>>>(q.ychoice, 1, q.aol);
    DCK(cudaMemcpyAsync(h_ref[rank], q.aol, ELAT * sizeof(float), cudaMemcpyDeviceToHost, st));
    DCK(cudaStreamSynchronize(st));

    E->comm.bar.wait(rank);
    if (rank == 0) {
        if (l == 1) { step_max_rel = 0.f; step_max_hdiff = 0.f; step_worst_l = 1; }
        const int ngpu = E->plan.ngpu;
        int rids_diff_host = 0, rids_diff_ranks = 0;
        for (int k = 0; k < TOPK; k++) {
            if (dev_rids[0][k] != E->h_dec_rids[l][k] || fabsf(dev_rw[0][k] - E->h_dec_rw[l][k]) > 1e-6f)
                rids_diff_host++;
            for (int r = 1; r < ngpu; r++)
                if (dev_rids[r][k] != dev_rids[0][k]) rids_diff_ranks++;
        }
        float h_diff = 0.f;
        for (int r = 1; r < ngpu; r++)
            for (int i = 0; i < HC * D; i++)
                h_diff = std::max(h_diff, fabsf(h_chk[r][i] - h_chk[0][i]));
        float max_abs = 0.f, max_ref = 0.f;
        int worst_d = 0;
        for (int d = 0; d < ELAT; d++) {
            float gs = 0.f, rs = 0.f;
            for (int r = 0; r < ngpu; r++) { gs += h_got[r][d]; rs += h_ref[r][d]; }
            const float err = fabsf(gs - rs);
            if (err > max_abs) { max_abs = err; worst_d = d; }
            max_ref = std::max(max_ref, fabsf(rs));
        }
        const float rel = max_abs / std::max(1e-6f, max_ref);
        if (rel > step_max_rel) { step_max_rel = rel; step_worst_l = l; }
        if (h_diff > step_max_hdiff) step_max_hdiff = h_diff;
        int tot_dd = 0;
        for (int r = 0; r < ngpu; r++) tot_dd += dslot_diff[r];
        if (rel > 5e-4f || tot_dd > 0 || rids_diff_host > 0 || rids_diff_ranks > 0 || h2d_err > 0.f || h_diff > 1e-5f) {
            float got_w = 0.f, ref_w = 0.f;
            for (int r = 0; r < ngpu; r++) { got_w += h_got[r][worst_d]; ref_w += h_ref[r][worst_d]; }
            logf_("CPU_VERIFY ALERT step=%d l=%d gstate=%d: dd=%d rh=%d rr=%d h2d=%.2e hdiff=%.2e | "
                  "aol_diff=%.3e (ref=%.3f rel=%.3e d=%d got=%.4f ref=%.4f cpu=%.4f)\n",
                  step, l, (int)c.g_layer_hot[l][0].state, tot_dd, rids_diff_host, rids_diff_ranks,
                  h2d_err, h_diff, max_abs, max_ref, rel, worst_d, got_w, ref_w, E->h_cpu_aol[worst_d]);
        }
        if (l == NL - 1) {
            logf_("CPU_VERIFY STEP=%d SUMMARY (all 41 layers): worst_rel=%.3e (l=%d) max_hdiff=%.3e\n",
                  step, step_max_rel, step_worst_l, step_max_hdiff);
        }
    }
    E->comm.bar.wait(rank);
}

static void moe_decode_rank(Engine* E, int rank, int l, int R_rows) {
    if (use_cpu_lane_for(E, l, R_rows)) {
        RankState& c = E->R[rank];
        moe_decode_stage_a(E, rank, l, R_rows);
        if (rank == 0) DCK(cudaEventRecord(c.ev_xl_ready, c.st));
        moe_decode_stage_b(E, rank, l, R_rows);
        if (rank == 0) moe_decode_cpu_rank0(E, l, R_rows);
        if (E->ar_early) {
            E->comm.bar.wait(rank);
            DCK(cudaMemcpyAsync(c.q8.d_cpu_aol, E->h_cpu_aol, (size_t)R_rows * ELAT * 4, cudaMemcpyHostToDevice, c.st));
        }
        moe_decode_stage_c(E, rank, l, R_rows);
        verify_cpu_layer_diag(E, rank, l, R_rows);
        return;
    }
    RankState& c = E->R[rank];
    const RankLayer& W = c.L[l];
    cudaStream_t st = c.st;
    Q8DecScratch& q = c.q8;
    const int e_inter = c.rp.e_inter;
    const int sh_inter = c.rp.sh_inter;
    const int* dslot = (E->total_pool_slots > 0) ? W.d_dslot : nullptr;
    const char* pbase = (E->total_pool_slots > 0) ? (const char*)c.dpool : nullptr;

    // 1. Router (replicated FP32 GEMV + deterministic k_route)
    lin32(c, W.m_gate, NE, D, c.x, D, R_rows, q.logits, NE);
    k_route<<<cdiv((size_t)R_rows * 32, 256), 256, 0, st>>>(
        q.logits, W.m_gate_b, R_rows, q.rids, q.rw, nullptr, E->o.car_margin, dslot, E->o.drop_w);
    if (rank == 0 && ((E->o.dyn && !E->all_vram) || !E->route_dump_path.empty())) {
        DCK(cudaMemcpyAsync(E->h_dec_rids[l], q.rids, (size_t)R_rows * TOPK * 4, cudaMemcpyDeviceToHost, st));
        DCK(cudaMemcpyAsync(E->h_dec_rw[l], q.rw, (size_t)R_rows * TOPK * 4, cudaMemcpyDeviceToHost, st));
    }

    // 2. Sharded shared expert on side stream c.st2 (overlaps routed experts!)
    DCK(cudaEventRecord(c.ev_s0, st));
    DCK(cudaStreamWaitEvent(c.st2, c.ev_s0, 0));
    lin32(c, W.m_sh_gate, sh_inter, D, c.x, D, R_rows, q.d_shg, 2 * sh_inter, c.st2);
    lin32(c, W.m_sh_up, sh_inter, D, c.x, D, R_rows, q.d_shg + sh_inter, 2 * sh_inter, c.st2);
    k_glu_rows<<<cdiv((size_t)R_rows * sh_inter, 256), 256, 0, c.st2>>>(
        q.d_shg, c.ones, R_rows, q.d_shg + (size_t)R_rows * 2 * sh_inter, NO_CLAMP, sh_inter);
    lin32(c, W.m_sh_down, D, sh_inter, q.d_shg + (size_t)R_rows * 2 * sh_inter, sh_inter, R_rows, q.d_shy, D, c.st2);
    DCK(cudaEventRecord(c.ev_s1, c.st2));

    // 3. Fused W8A16 TP-sliced routed experts (ZERO host sync!)
    lin32(c, W.m_xl_down, ELAT, D, c.x, D, R_rows, q.lat32, ELAT, st);
    k_to_bf16s<<<cdiv((size_t)R_rows * ELAT, 256), 256, 0, st>>>(q.lat32, ELAT, R_rows, ELAT, q.xl, ELAT);
    if (R_rows > 1) {
        k_hy4_moe_group_q8<<<1, 128, 0, st>>>(q.rids, q.rw, R_rows * TOPK, q.d_nuniq, q.d_uexp, q.d_ucnt, q.d_uchoice);
        k_hy4_moe_gu_q8_b_tp<<<dim3(2 * e_inter / 16, R_rows * TOPK), 128, 0, st>>>(
            q.d_nuniq, q.d_uexp, q.d_ucnt, q.d_uchoice, q.rw, dslot, pbase, W.d_arena,
            e_inter, c.rp.sl_bytes, c.rp.sl_gu_s, q.xl, q.act, nullptr, W.d_cold_idx);
        launch_hy4_moe_dn_q8_b_tp(c.rp.e_ng, R_rows, q.d_nuniq, q.d_uexp, q.d_ucnt, q.d_uchoice,
                                  dslot, pbase, W.d_arena, c.rp.sl_bytes, c.rp.sl_dn_q, c.rp.sl_dn_s,
                                  q.act, q.ychoice, st, nullptr, W.d_cold_idx);
        k_hy4_moe_sum<<<cdiv((size_t)R_rows * ELAT, 256), 256, 0, st>>>(q.ychoice, R_rows, q.aol, q.rw);
    } else {
        k_hy4_moe_gu_q8_tp<<<dim3(2 * e_inter / 16, R_rows * TOPK), 128, 0, st>>>(
            q.rids, q.rw, dslot, pbase, W.d_arena, e_inter, c.rp.sl_bytes, c.rp.sl_gu_s, q.xl, q.act, 0, W.d_cold_idx);
        launch_hy4_moe_dn_q8_tp(c.rp.e_ng, R_rows, q.rids, q.rw, dslot, pbase, W.d_arena,
                                c.rp.sl_bytes, c.rp.sl_dn_q, c.rp.sl_dn_s, q.act, q.ychoice, st, 0, W.d_cold_idx);
        k_hy4_moe_sum<<<cdiv((size_t)R_rows * ELAT, 256), 256, 0, st>>>(q.ychoice, R_rows, q.aol);
    }

    // 4. Latent up projection + join shared expert -> 1 SINGLE GPU-side AllReduce!
    lin32(c, W.m_xl_up, D, ELAT, q.aol, ELAT, R_rows, q.up, D, st);
    DCK(cudaStreamWaitEvent(st, c.ev_s1, 0));
    k_add_pair4<<<cdiv((size_t)R_rows * D / 4, 256), 256, 0, st>>>(
        (float4*)c.ao, (const float4*)q.d_shy, (const float4*)q.up, (size_t)R_rows * D / 4);
    if (R_rows == 1 && g_prof.on) {
        if (rank == 0) g_prof.rec(l, 4, st);
        g_prof.rec_moe(rank, l, 1, st);
    }
    E->comm.allreduce_f32(rank, c.ao, c.ao, R_rows * D, st);
    rms(st, c.ao, D, W.m_cnorm, c.ao, D, R_rows, D);
}

