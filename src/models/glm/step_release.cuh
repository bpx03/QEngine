// GLM decode step: release track: constrained steps, stop trim, generate. Lines 1714-2004 of src/glm/glm_step.cu before the split.
// Holds: Engine::row_logits, Engine::spec_step_pick, k_hist_io, k_pos_back, Worker::hist_io, Engine::undo_prep, Engine::spec_trim and more (each top-level name is in the piece).
// A piece of step.cu, included there inside namespace glm after step_spec.cuh; not a standalone header.
// ---------------------------------------------------------------- release track: constrained steps, stop trim

// review rel L13: the cards' slices are copied at once on each card's stream (the verify left them idle), then one
// sync per card; was a synchronous legacy-stream copy per card in turn (out is pinned: h_rowlg)
void Engine::row_logits(int j, float* out) {
    for (auto& w : W) {
        CUDA_CHECK(cudaSetDevice(w->dev));
        const size_t nv = (size_t)(w->p.v1 - w->p.v0);
        CUDA_CHECK(cudaMemcpyAsync(out + w->p.v0, w->logits + (size_t)j * nv, nv * 4, cudaMemcpyDeviceToHost, w->st));
    }
    for (auto& w : W) {
        CUDA_CHECK(cudaSetDevice(w->dev));
        CUDA_CHECK(cudaStreamSynchronize(w->st));
    }
    CUDA_CHECK(cudaSetDevice(W[0]->dev));
}

// [glm-rel-mask] a constrained step (grammar, tool_choice, forced think close, logprobs): the server plans the drafts
// (forced tokens, grammar-valid MTP drafts) and a mask per row; each row's full logits come to the host (only while the
// rows before it were accepted) and pick() chooses from them. Exact: a verify row is the model's distribution after its
// prefix, the mask only removes tokens. Cost: VOCAB x 4 bytes per read row and one host pass over them
int Engine::spec_step_pick(int* outv, const int* drafts, int nd, const std::function<int(int, float*)>& pick) {
    StepPin pin_(this);
    int m = 1 + std::max(0, std::min(nd, MR - 1));
    if (sp_cap > 0) m = std::min(m, sp_cap);
    CHECK(pos + m <= ctx, "context full");
    if (!h_rowlg) CUDA_CHECK(cudaHostAlloc(&h_rowlg, (size_t)VOCAB * 4, cudaHostAllocPortable));
    int rows[MR], o[MR];
    rows[0] = sp_t;
    for (int j = 0; j + 1 < m; j++) rows[1 + j] = drafts[j];
    const int pos0 = pos;
    const auto tv = std::chrono::steady_clock::now();
    verify(rows, m, o);
    int a = 0;
    for (int j = 0; j < m; j++) {
        row_logits(j, h_rowlg);
        int t = pick(j, h_rowlg);
        if (t < 0 || t >= VOCAB) {  // nothing allowed (the server's grammar is in its error state): the raw argmax
            t = 0;
            for (int i = 1; i < VOCAB; i++) if (h_rowlg[i] > h_rowlg[t]) t = i;
        }
        o[j] = t;
        a = j + 1;
        if (sp_eos_stop && is_eos(t)) break;
        if (j + 1 < m && t != rows[j + 1]) break;
    }
    st_ver_us += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - tv).count();
    const int a_nat = a;
    if (sp_cap > 0 && a > sp_cap) a = sp_cap;
    if (sp_test_a > 0 && a > sp_test_a) a = sp_test_a;
    sp_test_a = 0;
    sp_last_a = a;
    const bool undo = sp_watch && undo_prep();
    commit(a);
    st_steps++;
    st_rows += m;
    st_acc += a_nat;  // (review rel L8: the natural acceptance, as spec_step)
    for (int j = 0; j + 1 < a_nat; j++) st_dacc[j]++;
    sp_hist.insert(sp_hist.end(), rows, rows + a);
    for (int j = 0; j < a; j++) outv[j] = o[j];
    sp_t = o[a - 1];
    if (pos + 1 + sp_k < ctx) spec_draft(a, o, pos0, 1);  // the MTP cache follows the picked tokens
    else sp_kcur = 0;
    sp_undo = undo;
    return a;
}

__global__ void k_hist_io(float* const* hist, float* bak, int n, bool save, int* pos, int back) {
    float* h = hist[blockIdx.x];
    float* b = bak + (size_t)blockIdx.x * n;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        if (save) b[i] = h[i];
        else h[i] = b[i];
    }
    if (!save && blockIdx.x == 0 && threadIdx.x == 0) *pos -= back;
}
__global__ void k_pos_back(int* pos, int back) { *pos -= back; }
bool Worker::hist_io(bool save, int back) {
    if (!nkda) {  // review rel L7: the device position moves back on a card without KDA layers too
        if (!save && back) {
            k_pos_back<<<1, 1, 0, st>>>(d_pos, back);
            CUDA_CHECK(cudaStreamSynchronize(st));
        }
        return true;
    }
    const int n = 3 * 3 * p.nh() * KD;  // conv_hist: 3 x 3 x HK floats per KDA layer
    if (!khbak) {
        if (!save) return false;
        if (cudaMalloc(&khbak, (size_t)nkda * n * 4) != cudaSuccess) {
            cudaGetLastError();
            khbak = nullptr;
            return false;
        }
    }
    k_hist_io<<<nkda, 256, 0, st>>>(d_khist, khbak, n, save, d_pos, back);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaStreamSynchronize(st));
    return true;
}
bool Engine::undo_prep() {
    if (nseq != 1) return false;
    std::atomic<int> ok{1};
    run_all([&](Worker& w) { if (!w.hist_io(true)) ok = 0; });
    return ok.load() != 0;
}
// [glm-rel-stops] the client's text ends inside the last step: keep c cache rows (pos - a < c <= pos). The verify's
// per-row KDA states are intact until the next verify, the conv history comes back from its pre-commit copy and the
// commit runs again with c - pos0 rows: the state equals a step that accepted those rows (the round-25 cap path).
// MLA / MTP cache rows are position-indexed (rows past c are rewritten before they are read); the drafts of the cut
// step are dropped (the next step verifies its pending token alone)
bool Engine::spec_trim(int c) {
    if (c == pos) return true;
    const int a = sp_last_a, pos0 = pos - a;
    if (!sp_undo || ver_pending || a <= 0 || c <= pos0 || c > pos || (int)sp_hist.size() != pos) return false;
    const int r = c - pos0;
    std::atomic<int> ok{1};
    run_all([&](Worker& w) { if (!w.hist_io(false, a)) ok = 0; });
    CHECK(ok.load(), "trim: conv history copy missing");
    pos = pos0;
    commit(r);
    sp_t = sp_hist[c];
    sp_hist.resize(c);
    sp_last_a = r;
    sp_kcur = 0;
    sp_undo = false;
    if (lv_end() > pos) lv_cut(pos);
    return true;
}

int Engine::generate(const int* prompt, int T, int n, int k, int* outv) {
    sp_hist.clear();
    pos = 0;  // fresh conversation (no prefix reuse in the benchmark path)
    int t = spec_start(prompt, T, k);
    int produced = 0;
    outv[produced++] = t;
    const bool prof = env_int("GLM_PROF_DEC", 0) != 0;
    if (prof) run_all([](Worker&) { cudaProfilerStart(); });
    st_steps0 = st_steps; a_cpu0 = st_cpu; a_bg0 = st_bg; a_adm0 = st_admit; a_skip0 = st_skip;
    a_ins0 = st_ins; a_ins_so0 = st_ins_so; a_bg_so0 = st_bg_so;
    a_defa0 = st_defa; a_defb0 = st_defb; a_defbr0 = st_defb_rows;
    a_pb0 = lane ? lane->pbytes.load() : 0;
    st_pf_cov = st_pf_use = 0;
    for (auto& w : st_pf_why) w = 0;
    st_bound_us = 0;
    for (auto& x : st_tl) x = 0;
    if (lane) for (auto& x : lane->tl_acc) x = 0;
    for (auto& u : st_reuse) u[0] = u[1] = 0;
    const auto td = std::chrono::steady_clock::now();
    int buf[MR];
    // round 14, bench only: fixed output length (same-length speed pairs). generate() only, not generate2() (review r14 L5)
    const bool ign = env_int("GLM_IGNORE_EOS", 0) != 0;
    // round 25 (gate of [glm-p3-ahead]): host time between steps as the server spends it (busy, us; 0 = none)
    const int gap_us = env_int("GLM_STEP_GAP_US", 0);
    while (produced < n && (ign || !is_eos(t))) {
        if (gap_us > 0 && produced > 1) {
            const auto tg = std::chrono::steady_clock::now();
            while (std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - tg).count() < gap_us) {}
        }
        const int a = spec_step(buf);
        for (int j = 0; j < a && produced < n; j++) {
            outv[produced++] = buf[j];
            t = buf[j];
            if (!ign && is_eos(t)) break;
        }
    }
    st_dec_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - td).count();
    if (bg_bound && env_int("GLM_PFSTAT", 0)) fprintf(stderr, "[glm] bg boundary: %llu deferred copies; layer-%d waits that spun / ran, rank 0: %d / %d\n", st_bgq, first_moe, bg_flag[8], bg_flag[12]);
    if (prof) run_all([](Worker&) { cudaProfilerStop(); });
    // round 14 (review r13b M1): in-step / background admissions per step, skip-only ones. Review r14 L6: under EFFI the
    // in-step skip-only count is 0 by construction (it means something only with GLM_ADMIT_EFFI=0); the background
    // skip-only count includes the prefetch-background admissions
    if (env_int("GLM_ADMSTAT", 0)) {
        const double ns = std::max<double>(1, st_steps - st_steps0);
        if (det) fprintf(stderr, "[glm] det restores so far: %llu, %.1f slots copied and %.2f ms per restore (host side; asynchronous ones only enqueue)\n", st_det_n,
                         (double)st_det_slots / std::max(1ull, st_det_n), st_det_us / 1e3 / std::max(1ull, st_det_n));
        fprintf(stderr, "[glm] admissions per step: in-step %.2f (skip-only %.2f), background %.2f (skip-only %.2f)\n",
                (st_ins - a_ins0) / ns, (st_ins_so - a_ins_so0) / ns, (st_bg - a_bg0) / ns, (st_bg_so - a_bg_so0) / ns);
    }
    if (def_split) {
        const double ns = std::max<double>(1, st_steps - st_steps0);
        fprintf(stderr, "[glm] split deferral per step: lane experts exact at l %.1f, deferred to l + 1 %.1f (rows %.1f)\n",
                (st_defa - a_defa0) / ns, (st_defb - a_defb0) / ns, (st_defb_rows - a_defbr0) / ns);
    }
    if (stamps2 && st2_n && stamp_lvl == 5) {
        const char* nm[] = {"", "mw_in GEMV", "prep", "mw_q GEMV", "pool", "idx_score", "select", "uk+attn+uv", "f2b+mo GEMV",
                            "all-reduce"};
        // review r26-7: the real count of main-model MLA layers (mla_nl includes the MTP layer)
        fprintf(stderr, "[glm] MLA layers of a verify (%d layers, mean of ranks), us per step:", mla_nl - 1);
        double t = 0;
        for (int i = 1; i < 10; i++) { fprintf(stderr, " %s %.1f;", nm[i], st2_acc[i] / st2_n); t += st2_acc[i] / st2_n; }
        fprintf(stderr, " total %.1f (%llu steps)\n", t, st2_n);
        st2_acc.assign(16, 0.0);
        st2_n = 0;
    }
    if (stamps2 && st2_n) {
        const char* nm[] = {"", "mhc_mix", "mhc_pre", "KDA in GEMV", "f/g sgemm x2", "prep+conv", "recurrence", "out norm", "ko GEMV",
                            "all-reduce", "merge", "blk1 mix+pre", "AR entry skew"};
        fprintf(stderr, "[glm] KDA layer attention part, us per layer (mean of ranks):");
        for (int i = 1; i <= 12; i++) fprintf(stderr, " %s %.1f;", nm[i], st2_acc[i] / st2_n / 31);
        fprintf(stderr, "\n");
        st2_acc.assign(16, 0.0);
        st2_n = 0;
    }
    if (stamps && st_g_n) {
        fprintf(stderr, "[glm] GPU split per step (rank 0, layers 4..%d): attention part %.2f ms, router+plan %.2f ms, MoE phase "
                "(plan -> lane result added) %.2f ms\n", nl - 1, st_g_attn / st_g_n / 1e3, st_g_plan / st_g_n / 1e3,
                st_g_moe / st_g_n / 1e3);
        if (!st3.empty()) {
            const char* nm[] = {"attn+AR", "bnd0", "router+plan", "shared+hot", "admit wait", "admitted", "lane wait", "MoE AR",
                                "bnd1", "GPU chain", "req->host", "host decide", "host lane", "pub->GPU", "host chain"};
            for (int o = 0; o < 32; o += 16) {
                const double n = st3[o + 15];
                if (n <= 0) continue;
                fprintf(stderr, "[glm] %s layers (%.0f per step), us per layer:", o ? "MLA" : "KDA", n / st_g_n);
                for (int i = 0; i < 15; i++) fprintf(stderr, " %s %.1f;", nm[i], st3[o + i] / n);
                if (lane_defer == 1) fprintf(stderr, " deferred-lane wait at l + 1 %.1f;", st3[32 + (o ? 1 : 0)] / n);
                fprintf(stderr, "\n");
            }
            st3.assign(34, 0.0);
        }
        st_g_attn = st_g_plan = st_g_moe = 0;
        st_g_n = 0;
    }
    if (env_int("GLM_PFSTAT", 0)) {
        fprintf(stderr, "[glm] prefetch: covered %.1f experts, used %.1f (%.3f); by list position:", st_pf_cov, st_pf_use,
                st_pf_use / std::max(1e-9, st_pf_cov));
        for (int i = 0; i < 8; i++) fprintf(stderr, " %.0f/%.0f", st_pf_rank_use[i], st_pf_rank[i]);
        fprintf(stderr, "\n");
        const double ns = std::max<double>(1, st_steps - st_steps0), xg = (double)hxl.stride / 1e9;
        fprintf(stderr, "[glm] DRAM audit per step (GB): lane %.3f (bg-admitted also on the lane %.3f), read-through "
                "admitted %.3f, prefetch touched %.3f = used %.3f + unused %.3f [mispredicted %.3f, admitted %.3f, "
                "skipped by tau %.3f, hot %.3f]; skipped rows %.1f; boundary (last lane -> layer-3 request) %.2f ms; lane experts also on the previous step's lane, layer 3 / 4 / 5 / 6+: %.2f / %.2f / %.2f / %.2f\n",
                (st_cpu - a_cpu0) * xg / ns, (st_bg - a_bg0) * xg / ns, (st_admit - a_adm0 - (st_bg - a_bg0)) * xg / ns,
                (lane->pbytes.load() - a_pb0) / 1e9 / ns, st_pf_use * xg / ns, (st_pf_cov - st_pf_use) * xg / ns,
                st_pf_why[0] * xg / ns, st_pf_why[1] * xg / ns, st_pf_why[2] * xg / ns, st_pf_why[3] * xg / ns,
                (double)(st_skip - a_skip0) / ns, st_bound_us / 1e3 / ns,
                st_reuse[0][0] / std::max(1.0, st_reuse[0][1]), st_reuse[1][0] / std::max(1.0, st_reuse[1][1]),
                st_reuse[2][0] / std::max(1.0, st_reuse[2][1]), st_reuse[3][0] / std::max(1.0, st_reuse[3][1]));
        if (lane && lane->tl_on) {
            const double* A = lane->tl_acc;
            const double k = 1.0 / tsc_mhz / 1e3 / ns;  // ticks -> ms per step
            fprintf(stderr, "[glm] lane timeline per step (ms): %.1f calls; wake %.2f, quantize x + barrier %.2f, gate/up span %.2f (mean "
                    "thread idle %.2f), barriers + quantize h %.2f, down span %.2f (idle %.2f), tail %.2f, run_rows wall %.2f\n",
                    A[0] / ns, A[1] * k, A[2] * k, A[3] * k, A[4] * k, A[5] * k, A[6] * k, A[7] * k, A[8] * k, A[9] * k);
            fprintf(stderr, "[glm] coordinator per step (ms, layers 4..): request -> decisions %.2f, prefetch-stop wait %.2f, GPU windows %.2f "
                    "(lane end -> prefetch start %.2f, no prefetch %.2f), prefetch ran dry before the request %.0f of %.0f windows "
                    "(%.2f ms all threads, mean thread dry %.2f), last prefetch thread stops %.2f after the request\n",
                    st_tl[0] / 1e3 / ns, st_tl[1] / 1e3 / ns, st_tl[6] / 1e3 / ns, st_tl[8] / 1e3 / ns, st_tl[5] / 1e3 / ns,
                    st_tl[3], st_tl[7], st_tl[2] / 1e3 / ns, st_tl[4] / 1e3 / ns, st_tl[9] / 1e3 / ns);
        }
        st_pf_cov = st_pf_use = 0;
        for (int i = 0; i < 8; i++) st_pf_rank[i] = st_pf_rank_use[i] = 0;
        for (auto& w : st_pf_why) w = 0;
    }
    if (env_int("GLM_MEMLOG", 0))
        run_all([&](Worker& w) {
            size_t fr = 0, tot = 0;
            CUDA_CHECK(cudaMemGetInfo(&fr, &tot));
            fprintf(stderr, "[glm] card %d free after generate: %.0f MB\n", w.dev, fr / 1e6);
        });
    seq_end();  // round 17: the cache goes back to the seed in the background (off the next request's TTFT)
    return produced;
}

void Engine::mtp_mask(const std::vector<int>& resident) {
    std::vector<float> b(NE, -1e30f);
    for (int e : resident) b[e] = mtp_rbias[e];
    run_all([&](Worker& w) {
        CUDA_CHECK(cudaMemcpy(w.L[MTP_L].rbias, b.data(), NE * 4, cudaMemcpyHostToDevice));
    });
}

