// ---------------------------------------------------------------- forward sub-blocks (per rank)

// Opt-in per-stage decode profiler (HY4_TP_PROF=1, zero overhead when unset)
struct TpProf {
    bool on = false;
    bool init_done = false;
    int ngpu = 1;
    int devs[HY4_MAX_GPUS] = {};
    cudaEvent_t ev[NL][6] = {};
    cudaEvent_t ev_moe[HY4_MAX_GPUS][NL][2] = {};
    cudaEvent_t ev_head = nullptr;
    double wsum[7] = {};  // 0:engram, 1:attn, 2:ar_attn, 3:moe, 4:ar_moe, 5:head, 6:dyn_host
    double wmoe[HY4_MAX_GPUS] = {};
    long wsteps = 0;
    long total_steps = 0;

    void ensure(const Hy4Plan& plan) {
        if (init_done) return;
        ngpu = plan.ngpu;
        for (int r = 0; r < ngpu; r++) {
            devs[r] = plan.r[r].dev;
            DCK(cudaSetDevice(devs[r]));
            if (r == 0) {
                for (int l = 0; l < NL; l++)
                    for (int k = 0; k < 6; k++) DCK(cudaEventCreate(&ev[l][k]));
                DCK(cudaEventCreate(&ev_head));
            }
            for (int l = 0; l < NL; l++) {
                DCK(cudaEventCreate(&ev_moe[r][l][0]));
                DCK(cudaEventCreate(&ev_moe[r][l][1]));
            }
        }
        DCK(cudaSetDevice(devs[0]));
        init_done = true;
    }
    void rec(int l, int k, cudaStream_t st) {
        if (on && init_done) DCK(cudaEventRecord(ev[l][k], st));
    }
    void rec_moe(int rank, int l, int k, cudaStream_t st) {
        if (on && init_done) DCK(cudaEventRecord(ev_moe[rank][l][k], st));
    }
    void rec_head(cudaStream_t st) {
        if (on && init_done) DCK(cudaEventRecord(ev_head, st));
    }
    void flush() {
        if (!on || !init_done || wsteps == 0) return;
        const double inv = 1.0 / (double)wsteps;
        std::string rstr;
        for (int r = 0; r < ngpu; r++) {
            char buf[32];
            snprintf(buf, sizeof(buf), "%sr%d=%.2f", r ? " " : "", r, wmoe[r] * inv);
            rstr += buf;
        }
        logf_("HY4_TP_PROF (steps %ld..%ld, %ld avg ms): engram %.2f | attn %.2f | ar_attn %.2f | moe %.2f | ar_moe %.2f | head %.2f | dyn %.2f | sum %.2f | moe_ranks[%s]\n",
              total_steps - wsteps + 1, total_steps, wsteps,
              wsum[0] * inv, wsum[1] * inv, wsum[2] * inv, wsum[3] * inv, wsum[4] * inv,
              wsum[5] * inv, wsum[6] * inv,
              (wsum[0] + wsum[1] + wsum[2] + wsum[3] + wsum[4] + wsum[5] + wsum[6]) * inv,
              rstr.c_str());
        for (int k = 0; k < 7; k++) wsum[k] = 0.0;
        for (int r = 0; r < ngpu; r++) wmoe[r] = 0.0;
        wsteps = 0;
    }
    void finish(double dyn_ms, double* head_out = nullptr) {
        if (!on || !init_done) return;
        DCK(cudaSetDevice(devs[0]));
        double e = 0, a = 0, aa = 0, m = 0, am = 0;
        for (int l = 0; l < NL; l++) {
            float dt = 0;
            cudaEventElapsedTime(&dt, ev[l][0], ev[l][1]); e += dt;
            cudaEventElapsedTime(&dt, ev[l][1], ev[l][2]); a += dt;
            cudaEventElapsedTime(&dt, ev[l][2], ev[l][3]); aa += dt;
            cudaEventElapsedTime(&dt, ev[l][3], ev[l][4]); m += dt;
            cudaEventElapsedTime(&dt, ev[l][4], ev[l][5]); am += dt;
        }
        float hd = 0;
        cudaEventElapsedTime(&hd, ev[NL - 1][5], ev_head);
        if (head_out) *head_out = hd;
        for (int r = 0; r < ngpu; r++) {
            DCK(cudaSetDevice(devs[r]));
            double mr = 0;
            for (int l = 0; l < NL; l++) {
                float dt = 0;
                cudaEventElapsedTime(&dt, ev_moe[r][l][0], ev_moe[r][l][1]);
                mr += dt;
            }
            wmoe[r] += mr;
        }
        DCK(cudaSetDevice(devs[0]));
        wsum[0] += e; wsum[1] += a; wsum[2] += aa; wsum[3] += m; wsum[4] += am;
        wsum[5] += hd; wsum[6] += dyn_ms;
        wsteps++;
        total_steps++;
        if (wsteps == 64) flush();
    }
    ~TpProf() { flush(); }
};
static TpProf g_prof;

// Opt-in per-chunk prefill stage profiler (HY4_PF_PROF=1, zero overhead when unset)
struct PfProf {
    bool on = false;
    double eg_ms = 0, idx_ms = 0, kv_ms = 0, attn_ms = 0, moe_ms = 0;
    long kv_batches = 0, kv_retries = 0, kv_fallbacks = 0, kv_uniq_tot = 0;
    clk::time_point t_start{};

    PfProf() {
        const char* s = getenv("HY4_PF_PROF");
        on = s && atoi(s) != 0;
    }
    void begin() {
        eg_ms = idx_ms = kv_ms = attn_ms = moe_ms = 0.0;
        kv_batches = kv_retries = kv_fallbacks = kv_uniq_tot = 0;
        t_start = clk::now();
    }
    void finish(int s, int n) {
        const double tot_ms = ms_since(t_start);
        const double attn_net = std::max(0.0, attn_ms - idx_ms - kv_ms);
        const double kv_gb = (double)kv_uniq_tot * KVW * 2.0 / 1e9;
        const double avg_u = kv_batches > 0 ? (double)kv_uniq_tot / (double)kv_batches : 0.0;
        logf_("HY4_PF_PROF pos=%d+%d: %.2f s (%.0f tok/s) [idx=%.2f kv_stage=%.2f attn=%.2f moe=%.2f eg=%.2f s] | "
              "kv: batches=%ld retries=%ld fallbacks=%ld avg_uniq=%.0f (%.2f GB)\n",
              s, n, tot_ms / 1e3, n / std::max(1e-6, tot_ms / 1e3),
              idx_ms / 1e3, kv_ms / 1e3, attn_net / 1e3, moe_ms / 1e3, eg_ms / 1e3,
              kv_batches, kv_retries, kv_fallbacks, avg_u, kv_gb);
    }
};
static PfProf g_pf_prof;

template <typename Fn>
static void run_dec_graph(Engine* E, int rank, RankState::DecGraphSlot& g, cudaStream_t st, Fn&& fn) {
    if (!E->graphs_on || g_prof.on || g.state == 3) {
        fn();
        return;
    }
    if (g.state == 2) {
        if (g.n_ar > 0) E->comm.graph_replay_prepare(rank, g.n_ar, st);
        DCK(cudaGraphLaunch(g.exec, st));
        return;
    }
    if (g.state == 0) {
        g.state = 1;
        fn();
        return;
    }
    cudaError_t ce = cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal);
    if (ce != cudaSuccess) {
        g.state = 3;
        fn();
        return;
    }
    E->comm.graph_capture_begin(rank);
    fn();
    const int n_ar = E->comm.graph_capture_end(rank);
    cudaGraph_t gr = nullptr;
    ce = cudaStreamEndCapture(st, &gr);
    if (ce != cudaSuccess || !gr) {
        if (gr) cudaGraphDestroy(gr);
        g.state = 3;
        fn();
        return;
    }
    cudaGraphExec_t ex = nullptr;
    ce = cudaGraphInstantiate(&ex, gr, 0);
    cudaGraphDestroy(gr);
    if (ce != cudaSuccess || !ex) {
        g.state = 3;
        fn();
        return;
    }
    g.exec = ex;
    g.n_ar = n_ar;
    g.state = 2;
    if (g.n_ar > 0) E->comm.graph_replay_prepare(rank, g.n_ar, st);
    DCK(cudaGraphLaunch(g.exec, st));
}

static void hc_mixes_rank(RankState& c, const RankLayer& W, int which, const float* h, int n,
                          float* pre, float* post, float* comb) {
    if (n <= MAXR) {
        k_hc_dot<<<dim3(NMIX + 1, n), 256, 0, c.st>>>(h, W.hc_fn[which], c.mix, c.ss);
    } else {
        sgemm(c.blas, h, HC * D, W.hc_fn[which], HC * D, c.mix, NMIX, n, NMIX, HC * D);
        k_sumsq<<<n, 256, 0, c.st>>>(h, HC * D, c.ss);
    }
    k_hc_finish<<<cdiv((size_t)n * 32, 256), 256, 0, c.st>>>(c.mix, c.ss, W.hc_scale[which], W.hc_base[which],
                                                             n, pre, post, comb);
}

static void engram_rank(Engine* E, int rank, int l, int s, int n) {
    const int li = eg_slot(l);
    DCHECK(li >= 0, "engram_rank: layer %d not Engram", l);
    RankState& c = E->R[rank];
    const RankLayer& W = c.L[l];
    const EgShared& EG = E->eg[li];
    constexpr int COLS = EG_NS * EG_ROWS;
    const int eg_stride = (n <= MAXR) ? MAXR : EG_SUB;
    float* emb = (float*)c.phase;
    float* kv = emb + (size_t)eg_stride * EG_DIM;
    const bool prefetched = (n <= EG_SUB) && E->eg_async.matches(E, s, n);

    for (int i0 = 0; i0 < n; i0 += EG_SUB) {
        const int m = std::min(EG_SUB, n - i0);
        if (!prefetched) {
            DCK(cudaEventSynchronize(c.ev_eg[li]));
            E->comm.bar.wait(rank);
            if (rank == 0) gather_engram_block(E, li, s + i0, m);
        } else if (rank == 0) {
            E->eg_async.wait_layer(li);
        }
        E->comm.bar.wait(rank);

        DCK(cudaMemcpyAsync(W.e_dstage, EG.h_stage, (size_t)m * COLS * EG_HD * (EG.is_i8 ? 1 : 2),
                            cudaMemcpyHostToDevice, c.st));
        if (EG.is_i8 && EG.use_scale && W.e_dsstage && EG.h_sstage)
            DCK(cudaMemcpyAsync(W.e_dsstage, EG.h_sstage, (size_t)m * COLS * 2, cudaMemcpyHostToDevice, c.st));
        DCK(cudaMemcpyAsync(W.e_dlive, EG.h_live, (size_t)m, cudaMemcpyHostToDevice, c.st));
        DCK(cudaEventRecord(c.ev_eg[li], c.st));

        if (EG.is_i8)
            k_eg_rows_i8<<<m * COLS, 128, 0, c.st>>>((const int8_t*)W.e_dstage,
                                                     EG.use_scale ? W.e_dsstage : nullptr, W.e_hnorm, m, emb);
        else
            k_eg_rows<<<m * COLS, 128, 0, c.st>>>((const bf16*)W.e_dstage, W.e_hnorm, m, emb);
        lin32(c, W.e_kv, (HC + 1) * D, EG_DIM, emb, EG_DIM, m, kv, (HC + 1) * D);
        k_eg_gate<<<dim3(m, HC), 256, 0, c.st>>>(kv, W.e_kvb, W.e_qk, W.e_sc, W.e_gamma,
                                                 W.e_dlive, c.h + (size_t)i0 * HC * D);
    }
}

static void hy4_indexer_rank(Engine* E, int rank, int l, int s, int n, int* selk) {
    static const bool g_noidx = getenv("HY4_NOIDX") && atoi(getenv("HY4_NOIDX")) != 0;
    if (g_noidx) {
        *selk = 0;
        return;
    }
    DCHECK(s + n <= E->o.maxctx, "hy4_indexer: pos %d > maxctx %d (layer %d)", s + n, E->o.maxctx, l);
    RankState& c = E->R[rank];
    const RankLayer& W = c.L[l];
    cudaStream_t st = c.st;
    const int owner = E->plan.idx_owner[l];

    if (rank == owner) {
        if (E->xik_vmm_on) {
            DCHECK((size_t)((s + n) / ICR) * IDIM * 2 <= W.x_ik_vmm.mapped,
                   "hy4_indexer: x_ik VMM under-mapped at pos %d (mapped %zu B, layer %d)",
                   s + n, W.x_ik_vmm.mapped, l);
        }
        // Step 1: token keys -> gated 4-to-1 group pooling -> RMSNorm -> DSA RoPE -> W.x_ik + W.x_tail
        const int KB = (n <= MAXR) ? MAXR : 2048;
        float* ktok = (float*)c.phase;
        float* raw = ktok + (size_t)KB * IDIM;
        float* vals = raw + (size_t)(KB + ICR) * IDIM;
        float* gates = vals + (size_t)(KB + ICR) * IDIM;
        for (int t0 = 0; t0 < n; t0 += KB) {
            const int m = std::min(KB, n - t0);
            const int sp = s + t0;
            lin32(c, W.x_wk_tok, IDIM, D, c.x + (size_t)t0 * D, D, m, ktok, IDIM);
            rms(st, ktok, IDIM, W.x_knorm_tok, ktok, IDIM, m, IDIM);
            const int g0 = sp / ICR;
            const int g1 = (sp + m) / ICR;
            const int ng = g1 - g0;
            if (ng > 0) {
                k_hy4_idx_gather<<<ng, IDIM, 0, st>>>(ktok, W.x_tail, sp, g0, raw);
                sgemm(c.blas, raw, IDIM, W.x_kv, IDIM, vals, IDIM, ng * ICR, IDIM, IDIM);
                sgemm(c.blas, raw, IDIM, W.x_kgate, IDIM, gates, IDIM, ng * ICR, IDIM, IDIM);
                k_hy4_idx_pool_otf<<<ng, IDIM, 0, st>>>(vals, gates, W.x_ape, W.x_knorm, c.rope_inv[1], g0, W.x_ik,
                                                        E->rope_delta, c.d_rope3_cur, s, n);
                if (E->h_x_ik[l]) {
                    DCK(cudaMemcpyAsync(E->h_x_ik[l] + (size_t)g0 * IDIM, W.x_ik + (size_t)g0 * IDIM,
                                        (size_t)ng * IDIM * 2, cudaMemcpyDeviceToHost, st));
                }
            }
            const int nt = std::min(m, XTAIL_RING);
            k_hy4_idx_write_tail<<<nt, IDIM, 0, st>>>(ktok, sp, m, W.x_tail);
        }
    }

    // Step 2: <= ITOPK context needs no pruning and no broadcast
    if (s + n <= ITOPK) {
        *selk = 0;
        return;
    }

    // Step 3: score & select top 511 history groups + causal tail -> c.sel[n][ITOPK].
    // For prefill (n >= ngpu * 16) with idx_shard ON, all GPUs score disjoint query slices in parallel
    // (using owner's W.x_ik or peer's c.ik_buf staged from E->h_x_ik[l]) and exchange via allgather_i32_slices.
    // 2D split-key launch on k_hy4_idx_pf saturates all SMs with zero reductions or FP reordering (bit-exact).
    static const bool g_idx_split = !(getenv("HY4_IDX_SPLIT") && atoi(getenv("HY4_IDX_SPLIT")) == 0);
    const int ngpu = E->plan.ngpu;
    const bool shard = E->idx_shard && ngpu > 1 && n >= ngpu * 16;
    const int T = (s + n) / ICR;

    if (shard) {
        if (rank == owner) DCK(cudaStreamSynchronize(st));
        E->comm.bar.wait(rank);
    }

    if (shard || rank == owner) {
        const int q0 = shard ? (n * rank) / ngpu : 0;
        const int q1 = shard ? (n * (rank + 1)) / ngpu : n;
        const int qn = q1 - q0;
        if (qn > 0) {
            const bf16* ik_ptr = W.x_ik;
            if (rank != owner) {
                DCK(cudaMemcpyAsync(c.ik_buf, E->h_x_ik[l], (size_t)T * IDIM * 2, cudaMemcpyHostToDevice, st));
                ik_ptr = c.ik_buf;
            }
            const size_t row_bytes = (size_t)IH * IDIM * 6 + (size_t)IH * 4 + (size_t)IGTOPK * 4 + (size_t)T * 4 + 2048;
            const int QB = std::max(1, std::min({qn, 64, (int)(c.phase_bytes / std::max<size_t>(row_bytes, 1))}));
            char* ptr = c.phase;
            auto take = [&](size_t bytes) -> void* {
                void* r = ptr;
                ptr += (bytes + 255) & ~(size_t)255;
                return r;
            };
            float* qi = (float*)take((size_t)QB * IH * IDIM * 4);
            bf16* qib = (bf16*)take((size_t)QB * IH * IDIM * 2);
            float* wi = (float*)take((size_t)QB * IH * 4);
            int* grp_ids = (int*)take((size_t)QB * IGTOPK * 4);
            float* sc = (float*)take((size_t)QB * T * 4);
            DCHECK(ptr <= c.phase + c.phase_bytes, "hy4_indexer phase overflow (layer %d T=%d QB=%d)", l, T, QB);
            const int ntile_max = (T + IPF_TK - 1) / IPF_TK;
            for (int b0 = q0; b0 < q1; b0 += QB) {
                const int nb = std::min(QB, q1 - b0);
                const int pos0 = s + b0;
                if (pos0 + nb <= ITOPK) {
                    k_hy4_idx_expand<<<nb, 256, 0, st>>>(grp_ids, pos0, c.sel + (size_t)b0 * ITOPK);
                    continue;
                }
                lin32(c, W.x_wq, IH * IDIM, QLR, c.qr + (size_t)b0 * QLR, QLR, nb, qi, IH * IDIM);
                rope(st, qi, IH * IDIM, nb, IH, IDIM, c.rope_inv[1], pos0 + E->rope_delta, 1, 0,
                     c.d_rope3_cur ? (c.d_rope3_cur + (size_t)b0 * 3) : nullptr);
                k_to_bf16s<<<cdiv((size_t)nb * IH * IDIM, 256), 256, 0, st>>>(qi, IH * IDIM, nb, IH * IDIM, qib, IH * IDIM);
                lin32(c, W.x_wproj, IH, D, c.x + (size_t)b0 * D, D, nb, wi, IH);
                if (n <= MAXR) {
                    k_hy4_idx_sr<<<cdiv(T, IDXSR_NT), IDXSR_NT, 0, st>>>(qib, wi, nb, ik_ptr, T, pos0, sc, T);
                } else {
                    const int bx = (int)cdiv((size_t)nb, HY4_IPF_R);
                    const int ns = g_idx_split ? std::max(1, std::min({std::max(1, ntile_max / 2), (int)cdiv(328, bx), 32})) : 1;
                    k_hy4_idx_pf<<<dim3(bx, ns), 256, 0, st>>>(qib, wi, nb, ik_ptr, T, pos0, sc, T);
                }
                k_topk<<<nb, 1024, 0, st>>>(sc, T, T, IGTOPK - 1, grp_ids, IGTOPK, nullptr, 0);
                k_hy4_idx_expand<<<nb, 256, 0, st>>>(grp_ids, pos0, c.sel + (size_t)b0 * ITOPK);
            }
        }
    }

    // Exchange c.sel[n][ITOPK] across all peers, then save last pass's rows for DFly2 target layers
    if (shard) {
        int off_e[HY4_MAX_GPUS] = {};
        int cnt_e[HY4_MAX_GPUS] = {};
        for (int g = 0; g < ngpu; g++) {
            const int g0 = (n * g) / ngpu;
            const int g1 = (n * (g + 1)) / ngpu;
            off_e[g] = g0 * ITOPK;
            cnt_e[g] = (g1 - g0) * ITOPK;
        }
        E->comm.allgather_i32_slices(rank, c.sel, off_e, cnt_e, st);
    } else {
        E->comm.bcast_i32(rank, owner, c.sel, c.sel, n * ITOPK, st);
    }
    if (W.x_ver_sel) {
        const int nrows = n <= MAXR ? n : 1;
        const int* src_sel = n <= MAXR ? c.sel : (c.sel + (size_t)(n - 1) * ITOPK);
        DCK(cudaMemcpyAsync(W.x_ver_sel, src_sel, (size_t)nrows * ITOPK * 4, cudaMemcpyDeviceToDevice, st));
    }
    *selk = ITOPK;
}

static void attention_rank(Engine* E, int rank, int l, int s, int n, bool skip_pre = false, bool skip_post = false) {
    RankState& c = E->R[rank];
    const RankLayer& W = c.L[l];
    cudaStream_t st = c.st;
    const bool dsa = is_dsa(l);
    const int anh = W.anh;
    const int kind = dsa ? 1 : 0;

    // 1. Replicated q_a + kv_a projections, norms, and k_rope
    if (!skip_pre) {
        lin32(c, W.a_wq_a, QLR, D, c.x, D, n, c.qr, QLR);
        rms(st, c.qr, QLR, W.a_qnorm, c.qr, QLR, n, QLR);
    }

    const bool host_kv = dsa && E->kv_in_ram;
    const bool stage_direct = host_kv && (s + n <= KV_STAGE_ROWS) && (n > MAXR || s + n <= ITOPK);
    bf16* kvb = nullptr;
    int kvm = -1;
    int att_pos0 = s;

    {
        float* kv = c.ao;  // temporary [n][KVW]
        if (!skip_pre) {
            lin32(c, W.a_wkv_a, KVW, D, c.x, D, n, kv, KVW);
            rms(st, kv, KVW, W.a_kvnorm, kv, KVW, n, HD);
        }
        rope(st, kv, KVW, n, 1, KVW, c.rope_inv[kind], s + E->rope_delta, 1, 0, c.d_rope3_cur);

        if (!dsa) {
            if (n > MAXR) {
                // SWA prefill: copy live [s - prev .. s) out of W.kvw BEFORE touching W.kvw, write all n
                // new rows to linear scratch c.kvs, then persist only the last min(n, ARING) rows into W.kvw
                // so prev is never clobbered and no two threads race on the same ring slot when n > ARING.
                const int prev = std::min(s, WIN);
                if (prev > 0) k_swa_ring_in<<<prev, 128, 0, st>>>(W.kvw, s, prev, W.kmask, c.kvs);
                k_kv_store<<<cdiv((size_t)n * KVW, 256), 256, 0, st>>>(kv, KVW, n, KVW, c.kvs, KVW, prev, -1);
                const int keep = std::min(n, ARING);
                const int off = n - keep;
                k_kv_store<<<cdiv((size_t)keep * KVW, 256), 256, 0, st>>>(
                    kv + (size_t)off * KVW, KVW, keep, KVW, W.kvw, KVW, s + off, W.kmask);
                kvb = c.kvs;
                kvm = -1;
                att_pos0 = prev;
            } else {
                // SWA decode / verify (n <= MAXR << ARING - WIN): safe direct ring update
                k_kv_store<<<cdiv((size_t)n * KVW, 256), 256, 0, st>>>(kv, KVW, n, KVW, W.kvw, KVW, s, W.kmask);
                kvb = W.kvw;
                kvm = W.kmask;
                att_pos0 = s;
            }
        } else if (stage_direct) {
            if (s > 0) {
                if (n <= MAXR) {
                    // SM coalesced copy from mapped host KV avoids H2D copy-engine blocking behind c.cp admissions
                    const size_t n_u4 = (size_t)s * (KVW / 8);
                    k_kv_copy_bf16<<<(unsigned)std::min<size_t>(256, cdiv(n_u4, 256)), 256, 0, st>>>(
                        W.d_kvw_host, c.kv_stage, n_u4);
                } else {
                    DCK(cudaMemcpyAsync(c.kv_stage, E->h_kvw[l], (size_t)s * KVW * 2, cudaMemcpyHostToDevice, st));
                }
            }
            k_kv_store<<<cdiv((size_t)n * KVW, 256), 256, 0, st>>>(kv, KVW, n, KVW, c.kv_stage, KVW, s, -1);
            if (rank == 0)
                DCK(cudaMemcpyAsync(E->h_kvw[l] + (size_t)s * KVW, c.kv_stage + (size_t)s * KVW,
                                    (size_t)n * KVW * 2, cudaMemcpyDeviceToHost, st));
            kvb = c.kv_stage;
            kvm = -1;
            att_pos0 = s;
        } else if (host_kv) {
            // Race-free host KV: every rank keeps current [s..s+n) in local VRAM c.kv_cur;
            // rank 0 commits c.kv_cur -> E->h_kvw[l] D2H (strictly visible after this layer's AllReduce).
            k_kv_store<<<cdiv((size_t)n * KVW, 256), 256, 0, st>>>(kv, KVW, n, KVW, c.kv_cur, KVW, 0, -1);
            if (rank == 0)
                DCK(cudaMemcpyAsync(E->h_kvw[l] + (size_t)s * KVW, c.kv_cur,
                                    (size_t)n * KVW * 2, cudaMemcpyDeviceToHost, st));
            kvb = W.d_kvw_host;
            kvm = -1;
            att_pos0 = s;
        } else {
            k_kv_store<<<cdiv((size_t)n * KVW, 256), 256, 0, st>>>(kv, KVW, n, KVW, W.kvw, KVW, s, -1);
            kvb = W.kvw;
            kvm = -1;
            att_pos0 = s;
        }
    }

    // 2. DSA FlashCompressedIndexer (owned by idx_owner[l], broadcast c.sel when s + n > ITOPK)
    const bool pfp = g_pf_prof.on && rank == 0 && n > MAXR;
    int hy4_nsel = 0;
    if (dsa) {
        clk::time_point ti0{};
        if (pfp) {
            DCK(cudaStreamSynchronize(st));
            ti0 = clk::now();
        }
        hy4_indexer_rank(E, rank, l, s, n, &hy4_nsel);
        if (pfp) {
            DCK(cudaStreamSynchronize(st));
            g_pf_prof.idx_ms += ms_since(ti0);
        }
    }
    const bool use_sel = hy4_nsel > 0;
    const int wlen_eff = use_sel ? 0 : (dsa ? std::min(ITOPK, s + n) : WIN);
    if (host_kv && !stage_direct && !use_sel) {
        // Only reachable with HY4_NOIDX=1 past 16K context: ensure rank 0's D2H landed before peer reads
        if (rank == 0) DCK(cudaStreamSynchronize(st));
        E->comm.bar.wait(rank);
    }

    // 3. Local-head attention sub-blocks
    const int SQ = (n <= MAXR) ? MAXR : std::min(ATT_SQ, E->o.chunk);
    float* q = (float*)c.phase;
    float* o = q + (size_t)SQ * anh * KVW;
    float* v = o + (size_t)SQ * anh * HD;

    // [hy4-kv-big] Zero-extra-VRAM chunk-level KV staging into the unused tail [pfs_used[buf]..pfs_cap) of
    // pfs_ring[l & 1] (~250-320 MB = 218K-280K KV rows!), using c.kv_stage (18 MiB) as a 1M-slot dedup hash table
    // and remapping c.sel in-place. Eliminates mini-batch halving, PCIe KV thrashing, and fragmented attn grids!
    const bool g_kv_big = E->kv_big_stage;
    const int pfs_buf_id = l & 1;
    const int pfs_used_slots = (E->pf_use_pfs && E->pf_use_lookahead) ? c.pfs_used[pfs_buf_id] : 0;
    const int pfs_free_slots = (E->pf_use_pfs && !E->all_vram && E->pfs_cap > pfs_used_slots)
                                   ? (E->pfs_cap - pfs_used_slots) : 0;
    const int big_cap = (g_kv_big && pfs_free_slots > 0)
                            ? std::min(KV_BIG_MAX_UNIQ, (int)(((size_t)pfs_free_slots * c.rp.sl_bytes) / ((size_t)KVW * 2)))
                            : 0;
    const bool use_big_stage = (n > MAXR && E->o.attn_tc && host_kv && !stage_direct && use_sel && big_cap >= 32768);
    bf16* const big_stage_buf = use_big_stage
                                    ? reinterpret_cast<bf16*>(
                                          c.pfs_buf(pfs_buf_id, E->base_slots_total, E->pfs_cap) +
                                          (size_t)pfs_used_slots * c.rp.sl_bytes)
                                    : nullptr;
    int* const big_ht_k = reinterpret_cast<int*>(c.kv_stage);
    int* const big_ht_v = big_ht_k + KV_BIG_HT_SIZE;
    int* const big_uniq = big_ht_v + KV_BIG_HT_SIZE;
    int big_staged_end = 0;
    int big_cur_span = n;
    bool big_used_ring = false;

    // [hy4-kv-adapt] Fallback adaptive host-RAM KV staging into c.deq (32 MB = 29,127 KV rows) when big_stage off.
    static const bool g_kv_adapt = !(getenv("HY4_KV_STAGE_ADAPT") && atoi(getenv("HY4_KV_STAGE_ADAPT")) == 0);
    const int deq_cap = (int)(c.deq_elems / KVW);
    const bool use_deq_stage = g_kv_adapt && (deq_cap > KV_STAGE_ROWS) &&
                               ((size_t)deq_cap * 4 <= (size_t)KV_STAGE_ROWS * KVW * 2);
    const int stage_cap = use_deq_stage ? std::min(deq_cap, KV_HT_SIZE / 2) : KV_STAGE_ROWS;
    bf16* const stage_buf = use_deq_stage ? c.deq : c.kv_stage;
    int* const uniq_buf = use_deq_stage ? reinterpret_cast<int*>(c.kv_stage) : c.kv_uniq;
    int cur_ms = KV_STAGE_MS;

    for (int b0 = 0; b0 < n; b0 += SQ) {
        const int m = std::min(SQ, n - b0);
        // Chunk-level big KV staging before lin32(a_wq_abs) when advancing past previous staged span
        bool b0_in_big = false;
        if (use_big_stage) {
            if (b0 < big_staged_end) {
                b0_in_big = true;
            } else {
                clk::time_point tk0{};
                if (pfp) {
                    DCK(cudaStreamSynchronize(st));
                    tk0 = clk::now();
                }
                int span = std::min(big_cur_span, n - b0);
                // Keep span a multiple of SQ whenever span >= SQ so every inner b0 block aligns cleanly
                if (span > SQ) span = (span / SQ) * SQ;
                int* const sel_span = c.sel + (size_t)b0 * ITOPK;
                bool ok = false;
                for (;;) {
                    const int total = span * ITOPK;
                    k_kv_dedup_clear_big<<<cdiv(KV_BIG_HT_SIZE, 256), 256, 0, st>>>(big_ht_k, c.kv_stat);
                    k_kv_dedup_insert_big<<<cdiv(total, 256), 256, 0, st>>>(
                        sel_span, total, big_ht_k, big_ht_v, big_uniq, c.kv_stat, big_cap);
                    DCK(cudaMemcpyAsync(c.h_kv_stat, c.kv_stat, 8, cudaMemcpyDeviceToHost, st));
                    DCK(cudaStreamSynchronize(st));
                    if (c.h_kv_stat[1] == 0 && c.h_kv_stat[0] <= big_cap) {
                        ok = true;
                        break;
                    }
                    if (span <= SQ) break;
                    span = std::max(SQ, (span >> 1) / SQ * SQ);
                    big_cur_span = span;
                    if (pfp) g_pf_prof.kv_retries++;
                }
                if (ok) {
                    const int total = span * ITOPK;
                    k_kv_dedup_remap_big_inplace<<<cdiv(total, 256), 256, 0, st>>>(sel_span, total, big_ht_k, big_ht_v);
                    if (c.h_kv_stat[0] > 0) {
                        k_kv_gather_uniq_tp<<<c.h_kv_stat[0], 96, 0, st>>>(
                            W.d_kvw_host, c.kv_cur, s, n, big_uniq, c.kv_stat, big_stage_buf, big_cap);
                    }
                    big_staged_end = b0 + span;
                    b0_in_big = true;
                    big_used_ring = true;
                    if (pfp) {
                        DCK(cudaStreamSynchronize(st));
                        g_pf_prof.kv_ms += ms_since(tk0);
                        g_pf_prof.kv_batches++;
                        g_pf_prof.kv_uniq_tot += c.h_kv_stat[0];
                    }
                    if (span < n && c.h_kv_stat[0] * 5 <= big_cap * 2) {
                        big_cur_span = std::min(n, span << 1);
                    }
                } else if (pfp) {
                    DCK(cudaStreamSynchronize(st));
                    g_pf_prof.kv_ms += ms_since(tk0);
                }
            }
        }

        lin32(c, W.a_wq_abs, anh * KVW, QLR, c.qr + (size_t)b0 * QLR, QLR, m, q, anh * KVW);
        rope(st, q, anh * KVW, m, anh, KVW, c.rope_inv[kind], s + b0 + E->rope_delta, 1, 0,
             c.d_rope3_cur ? (c.d_rope3_cur + (size_t)b0 * 3) : nullptr);

        const int* sel_eff = use_sel ? (c.sel + (size_t)b0 * ITOPK) : nullptr;
        const bf16* ckv_eff = use_sel ? kvb : nullptr;
        int nsplit = 1, nk_a = 1 << 30;
        if (m <= MAXR) {
            const int nk = use_sel ? hy4_nsel : std::min(wlen_eff, att_pos0 + b0 + m);
            nsplit = std::max(1, std::min(32, (nk + AT_KT - 1) / AT_KT));
            nk_a = nk;
        }

        if (m > MAXR && E->o.attn_tc) {
            const unsigned nht = cdiv((size_t)anh, HY4_TC_NH);
            if (b0_in_big) {
                k_attn_tc2_hy4<<<dim3(m, nht), 256, HY4_TC_SMEM, st>>>(
                    q, att_pos0 + b0, big_stage_buf, big_stage_buf, sel_eff, hy4_nsel, ITOPK, W.a_sink, o, wlen_eff, anh);
            } else if (host_kv && !stage_direct && use_sel) {
                for (int q0 = 0; q0 < m; ) {
                    int mm = std::min(cur_ms, m - q0);
                    const int* sel_q = sel_eff + (size_t)q0 * ITOPK;
                    clk::time_point tk0{};
                    if (pfp) {
                        DCK(cudaStreamSynchronize(st));
                        tk0 = clk::now();
                    }
                    bool staged = false;
                    for (;;) {
                        const int total = mm * ITOPK;
                        k_kv_dedup_clear<<<cdiv(KV_HT_SIZE, 256), 256, 0, st>>>(c.kv_ht_k, c.kv_stat);
                        k_kv_dedup_insert<<<cdiv(total, 256), 256, 0, st>>>(
                            sel_q, total, c.kv_ht_k, c.kv_ht_v, uniq_buf, c.kv_stat, stage_cap);
                        DCK(cudaMemcpyAsync(c.h_kv_stat, c.kv_stat, 8, cudaMemcpyDeviceToHost, st));
                        DCK(cudaStreamSynchronize(st));
                        if (c.h_kv_stat[1] == 0 && c.h_kv_stat[0] <= stage_cap) {
                            staged = true;
                            break;
                        }
                        if (!g_kv_adapt || mm <= 1) break;
                        mm = std::max(1, mm >> 1);
                        cur_ms = mm;
                        if (pfp) g_pf_prof.kv_retries++;
                    }
                    const bf16* kv_q = kvb;
                    const bf16* ckv_q = ckv_eff;
                    const int* sel_use = sel_q;
                    if (staged) {
                        const int total = mm * ITOPK;
                        k_kv_dedup_remap<<<cdiv(total, 256), 256, 0, st>>>(
                            sel_q, total, c.kv_ht_k, c.kv_ht_v, c.kv_sel);
                        if (c.h_kv_stat[0] > 0)
                            k_kv_gather_uniq_tp<<<c.h_kv_stat[0], 96, 0, st>>>(
                                W.d_kvw_host, c.kv_cur, s, n, uniq_buf, c.kv_stat, stage_buf, stage_cap);
                        kv_q = stage_buf;
                        ckv_q = stage_buf;
                        sel_use = c.kv_sel;
                        if (pfp) g_pf_prof.kv_uniq_tot += c.h_kv_stat[0];
                        if (g_kv_adapt && mm == cur_ms && cur_ms < KV_STAGE_MS &&
                            c.h_kv_stat[0] * 5 <= stage_cap * 2) {
                            cur_ms = std::min(KV_STAGE_MS, cur_ms << 1);
                        }
                    } else if (pfp) {
                        g_pf_prof.kv_fallbacks++;
                    }
                    if (pfp) {
                        DCK(cudaStreamSynchronize(st));
                        g_pf_prof.kv_ms += ms_since(tk0);
                        g_pf_prof.kv_batches++;
                    }
                    k_attn_tc2_hy4<<<dim3(mm, nht), 256, HY4_TC_SMEM, st>>>(
                        q + (size_t)q0 * anh * KVW, att_pos0 + b0 + q0, kv_q, ckv_q, sel_use,
                        hy4_nsel, ITOPK, W.a_sink, o + (size_t)q0 * anh * HD, wlen_eff, anh);
                    q0 += mm;
                }
            } else {
                k_attn_tc2_hy4<<<dim3(m, nht), 256, HY4_TC_SMEM, st>>>(
                    q, att_pos0 + b0, kvb, ckv_eff, sel_eff, hy4_nsel, ITOPK, W.a_sink, o, wlen_eff, anh);
            }
        } else {
            const bf16* kvb_run = kvb;
            const bf16* ckv_run = ckv_eff;
            const int* sel_run = sel_eff;
            if (host_kv && !stage_direct && use_sel && m <= MAXR) {
                const int total = m * ITOPK;
                k_kv_dedup_clear<<<cdiv(KV_HT_SIZE, 256), 256, 0, st>>>(c.kv_ht_k, c.kv_stat);
                k_kv_dedup_insert<<<cdiv(total, 256), 256, 0, st>>>(
                    sel_eff, total, c.kv_ht_k, c.kv_ht_v, c.kv_uniq, c.kv_stat, KV_STAGE_ROWS);
                k_kv_dedup_remap<<<cdiv(total, 256), 256, 0, st>>>(
                    sel_eff, total, c.kv_ht_k, c.kv_ht_v, c.kv_sel);
                k_kv_gather_uniq_tp<<<total, 96, 0, st>>>(
                    W.d_kvw_host, c.kv_cur, s, n, c.kv_uniq, c.kv_stat, c.kv_stage);
                kvb_run = c.kv_stage;
                ckv_run = c.kv_stage;
                sel_run = c.kv_sel;
            }
            const unsigned nhg = cdiv((size_t)anh, AT_HG);
            const auto kern = ((long long)nsplit * AT_KT >= nk_a) ? k_attn_s : k_attn;
            kern<<<dim3(m, nhg, nsplit), 256, AT_SMEM, st>>>(
                q, att_pos0 + b0, kvb_run, ckv_run, sel_run, hy4_nsel, ITOPK, W.a_sink, o,
                nsplit, c.part, 0, -1, wlen_eff, 0, kvm, nullptr, nullptr, nullptr, anh);
            if (nsplit > 1)
                k_attn_comb<<<dim3(m, anh), 256, 0, st>>>(c.part, nsplit, W.a_sink, o, 0, 0, nullptr, nullptr, nullptr, anh);
        }

        if (skip_post) continue;

        // Per-head V projection (fused 16B GEMV on decode, strided batched cuBLAS on prefill), gate, local o_proj
        if (m <= MAXR) {
            const unsigned nb_wv = cdiv((size_t)anh * VD, 8);
            switch (m) {
                case 1: k_wv_gemv_bf16<1><<<nb_wv, 256, 0, st>>>(W.a_wv, anh, o, v); break;
                case 2: k_wv_gemv_bf16<2><<<nb_wv, 256, 0, st>>>(W.a_wv, anh, o, v); break;
                case 3: k_wv_gemv_bf16<3><<<nb_wv, 256, 0, st>>>(W.a_wv, anh, o, v); break;
                case 4: k_wv_gemv_bf16<4><<<nb_wv, 256, 0, st>>>(W.a_wv, anh, o, v); break;
                case 5: k_wv_gemv_bf16<5><<<nb_wv, 256, 0, st>>>(W.a_wv, anh, o, v); break;
                case 6: k_wv_gemv_bf16<6><<<nb_wv, 256, 0, st>>>(W.a_wv, anh, o, v); break;
                case 7: k_wv_gemv_bf16<7><<<nb_wv, 256, 0, st>>>(W.a_wv, anh, o, v); break;
                default: k_wv_gemv_bf16<8><<<nb_wv, 256, 0, st>>>(W.a_wv, anh, o, v); break;
            }
        } else {
            bf16* ob = (bf16*)q;
            k_to_bf16s<<<cdiv((size_t)m * anh * HD, 256), 256, 0, st>>>(o, anh * HD, m, anh * HD, ob, anh * HD);
            const float one = 1.f, zero = 0.f;
            DCHECK(cublasGemmStridedBatchedEx(
                       c.blas, CUBLAS_OP_T, CUBLAS_OP_N, VD, m, HD, &one, W.a_wv, CUDA_R_16BF, HD, (long long)VD * HD,
                       ob, CUDA_R_16BF, anh * HD, HD, &zero, v, CUDA_R_32F, anh * VD, VD, anh,
                       CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) == CUBLAS_STATUS_SUCCESS,
                   "hy4-tp kv_b V layer %d rank %d", l, rank);
        }
        float* g = o;
        lin32(c, W.a_wgate, anh * VD, D, c.x + (size_t)b0 * D, D, m, g, anh * VD);
        k_gate_mul<<<cdiv((size_t)m * anh * VD, 256), 256, 0, st>>>(v, g, m, anh * VD, anh * VD);
        lin32(c, W.a_wo, D, anh * VD, v, anh * VD, m, c.ao + (size_t)b0 * D, D);
    }

    if (big_used_ring && !E->pf_use_lookahead) {
        DCK(cudaEventRecord(c.pfs_free[pfs_buf_id], st));
    }

    if (skip_post) return;

    // 4. AllReduce partial o_proj across all ranks, then post_proj_norm
    if (rank == 0 && n == 1 && g_prof.on) g_prof.rec(l, 2, st);
    E->comm.allreduce_f32(rank, c.ao, c.ao, n * D, st);
    rms(st, c.ao, D, W.a_onorm, c.ao, D, n, D);
}

static void dense_mlp_rank(Engine* E, int rank, int l, int n) {
    RankState& c = E->R[rank];
    const RankLayer& W = c.L[l];
    cudaStream_t st = c.st;
    const int d_inter = c.rp.d_inter;
    const int SQ = std::min(ATT_SQ, E->o.chunk);
    for (int b0 = 0; b0 < n; b0 += SQ) {
        const int m = std::min(SQ, n - b0);
        float* H = (float*)c.phase;
        float* h = H + (size_t)m * 2 * d_inter;
        lin32(c, W.m_d_gate, d_inter, D, c.x + (size_t)b0 * D, D, m, H, 2 * d_inter);
        lin32(c, W.m_d_up, d_inter, D, c.x + (size_t)b0 * D, D, m, H + d_inter, 2 * d_inter);
        k_glu_rows<<<cdiv((size_t)m * d_inter, 256), 256, 0, st>>>(H, c.ones, m, h, NO_CLAMP, d_inter);
        lin32(c, W.m_d_down, D, d_inter, h, d_inter, m, c.ao + (size_t)b0 * D, D);
    }
    if (n == 1 && g_prof.on) {
        if (rank == 0) g_prof.rec(l, 4, st);
        g_prof.rec_moe(rank, l, 1, st);
    }
    E->comm.allreduce_f32(rank, c.ao, c.ao, n * D, st);
    rms(st, c.ao, D, W.m_d_norm, c.ao, D, n, D);
}

