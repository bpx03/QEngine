// gpt-oss engine: decode and prefill entry points. Lines 2392-2659 of src/gptoss/gptoss.cu before the split.
// Holds: Engine::vram_table, decode, decode_rows, step_rows, set_soft_rows, prefill.
// A piece of engine.cu, included there inside namespace gptoss after capi_hooks.cuh; not a standalone header.

std::string Engine::vram_table() const {
    const Impl& m = *p_;
    std::string s = "card  dev  kv-heads  blocks   experts attention  lm_head   router    small       kv  scratch | free before -> after (MiB)\n";
    char b[512];
    for (const Rank& r : m.R) {
        auto mb = [&](const char* c) {
            auto it = r.bytes.find(c);
            return it == r.bytes.end() ? 0.0 : it->second / 1048576.0;
        };
        snprintf(b, sizeof b, "%4d %4d  %d..%d      %2d..%2d %9.0f %9.0f %8.0f %8.0f %8.0f %8.0f %8.0f | %6.0f -> %6.0f\n", r.rank, r.dev, r.kv0,
                 r.kv0 + r.kvn - 1, r.jb0, r.jb0 + r.KB - 1, mb("experts"), mb("attention"), mb("lm_head"), mb("router"), mb("small"),
                 mb("kv"), mb("scratch"), r.free_before / 1048576.0, r.free_after / 1048576.0);
        s += b;
    }
    return s;
}

int Engine::decode(int token) {
    int out = -1;
    decode_rows(&token, 1, &out);
    return out;
}

void Engine::decode_rows(const int* tokens, int R, int* out) {
    Impl& m = *p_;
    GCHECK(R >= 1 && R <= MAXR, "1..%d rows per decode step", MAXR);
    GCHECK(m.pos + R <= m.lim, "context full (%d)", m.lim);   // [srv-gptoss-capi] the bound slot's rows
    StepRow rows[MAXR];
    for (int i = 0; i < R; i++) rows[i] = StepRow{m.b_slot, m.b_base, m.pos + i, tokens[i]};
    if (m.samp && R == 1) {   // [srv-gptoss-capi] a sampled one-row step (set_sampling)
        GCHECK(!m.spv.pen || m.spv.pen - 1 == m.b_slot, "the penalty row is slot %d's, the bound slot is %d", m.spv.pen - 1, m.b_slot);
        m.srow[0] = m.spv;
        m.srows = true;
    }
    step_rows(rows, R, out);
    m.pos += R;
}

void Engine::step_rows(const StepRow* rows, int R, int* out) {
    Impl& m = *p_;
    const bool want_s = std::exchange(m.srows, false);   // [srv-gptoss-capi] (cleared whatever the checks below say)
    GCHECK(!m.broken.load(), "the engine stopped after an earlier error");
    GCHECK(R >= 1 && R <= MAXR, "1..%d rows per decode step", MAXR);
    for (int i = 0; i < R; i++) {
        const StepRow& q = rows[i];
        GCHECK(q.token >= 0 && q.token < VOCAB, "token id %d outside the vocabulary", q.token);
        GCHECK(q.slot >= 0 && q.slot < m.cfg.slots, "row %d: slot %d of %d", i, q.slot, m.cfg.slots);
        GCHECK(q.base >= 0 && q.pos >= 0 && (long long)q.base + q.pos < m.cfg.max_ctx, "row %d: K/V row %lld outside the context %d", i,
               (long long)q.base + q.pos, m.cfg.max_ctx);
    }
    const bool dumping = m.dump.layers || m.dump.logits;
    const bool sampled = want_s && !dumping;   // [srv-gptoss-capi] the sampled head, own graphs
    GCHECK(!sampled || R == 1 || !m.srow[0].cands, "candidates (filtered sampling) take one row per step");
    // [gptoss-r15-samp2] plain temperature rows take the certified two-stage head (the same tokens as the full head);
    // a step that wants candidates (top_k / top_p / min_p, constraints: one row) keeps the full head
    const int smode = !sampled ? 0 : (m.cfg.samp2 && m.R[0].s8 && !m.srow[0].cands) ? 2 : 1;
    if (sampled)
        for (int g = 0; g < m.ngpu; g++) memcpy(m.R[g].sp_host, m.srow, (size_t)R * sizeof(SampParam));
    {   // bad arguments must not leave the engine broken: checked before anything is launched
        const bool one = R == 1 && rows[0].slot == 0 && rows[0].base == 0;
        GCHECK(one || !(m.cfg.dense12 || m.cfg.attn_win || m.cfg.ar_split || dumping),
               "the opt-in kernels (12-bit dense, window attention, split all-reduce) and the dump path take one row of slot 0 per step");
    }
    struct Guard {   // an exception below leaves the cards mid-step
        Impl& m;
        bool ok = false;
        ~Guard() { if (!ok) m.broken.store(true); }
    } guard{m};
    m.ar_epoch();   // [gptoss-rel2-tagwrap]
    for (int i = 0; i < R; i++) m.embed_row(rows[i].token, m.R[0].h_host + (size_t)i * H);
    for (int g = 0; g < m.ngpu; g++) {
        if (g) memcpy(m.R[g].h_host, m.R[0].h_host, (size_t)R * H * 4);
        int* rt = m.R[g].pos_host;
        for (int i = 0; i < MAXR; i++) {
            const StepRow& q = rows[i < R ? i : 0];
            rt[i] = q.pos;
            rt[MAXR + i] = q.base;
            rt[2 * MAXR + i] = q.slot;
        }
        rt[3 * MAXR] = (int)(m.df_tw % DF_RING);   // [gptoss-r15-dflash]
    }
    m.df_last = m.df_tw;
    m.df_last_n = R;
    for (int i = 0; i < R; i++) m.df_rs[i] = rows[i].slot, m.df_rp[i] = rows[i].pos;   // (review L5: draft_commit checks them)
    m.df_tw += R;
    // Split class of the step (round 9): the full layers launch only as many key splits as the longest row of the
    // step can use (AS_GRID: 8 / 32 / 128 splits = up to 256 / 1,024 / any keys), not 128 mostly empty ones at a
    // short context. A split's sums and the split rule (context length only) do not change; one graph per class.
    int cls = ASC - 1;
    if (m.cfg.attn_grid) {
        int nsmax = 1;
        // the 8-bit store's kernel (k_attn8) splits by 8 tiles of 32 keys: 8 / 32 / 128 splits = up to 2,048 / 8,192 / any keys (review r11 L1)
        const int smin = kvq(m.cfg.kv8) ? 8 * 32 : SPLIT_MIN;
        for (int i = 0; i < R; i++) nsmax = std::max(nsmax, std::min(NSPLIT, (rows[i].pos + 1 + smin - 1) / smin));
        cls = 0;
        while (AS_GRID[cls] < nsmax) cls++;
    }
    const int nsg = AS_GRID[cls], gi = cls * (MAXR + 1) + R;
    bool* const readyv = smode == 2 ? m.graph_g_ready : smode ? m.graph_s_ready : m.graph_ready;
    bool& ready = readyv[gi];
    if (m.cfg.graph && !dumping && !ready && m.graph_retry[smode][R] <= m.steps) {
        // every class of this row count at once (review r9 M2): no capture inside a later step when the context
        // crosses 256 or 1,024 keys
        try {
            m.pool.run([&m, R, smode](int g) {
                Rank& r = m.R[g];
                for (int c = 0; c < ASC; c++) {
                    const int gc = c * (MAXR + 1) + R;
                    cudaGraphExec_t& ge = smode == 2 ? r.gexec_g[gc] : smode ? r.gexec_s[gc] : r.gexec[gc];
                    if (ge) continue;
                    cudaGraph_t gr = nullptr;
                    CU(cudaStreamBeginCapture(r.st, cudaStreamCaptureModeRelaxed));
                    m.launch_step(r, false, R, smode, AS_GRID[c]);
                    CU(cudaStreamEndCapture(r.st, &gr));
                    // (test hook: GPTOSS_TEST_CAPTURE_FAIL=R fails the instantiation of R-row graphs on card 0 once)
                    static std::atomic<int> tfail{test_env("GPTOSS_TEST_CAPTURE_FAIL")};
                    const cudaError_t e = g == 0 && R == tfail.load() && tfail.exchange(0) == R ? cudaErrorMemoryAllocation
                                                                                                : cudaGraphInstantiate(&ge, gr, 0);
                    cudaGraphDestroy(gr);
                    if (e != cudaSuccess) ge = nullptr;
                    CU(e);
                }
            });
            for (int c = 0; c < ASC; c++) readyv[c * (MAXR + 1) + R] = true;
        } catch (const std::exception& ex) {
            // [gptoss-rel1-graph] a capture / instantiate failure (no VRAM for the graph under memory pressure) runs
            // nothing on the cards: undo the capture, run this step without a graph and try again later, instead of
            // the guard marking the engine broken. An error the cards report afterwards is real: it fails as before.
            int dev0 = 0;
            cudaGetDevice(&dev0);
            for (Rank& r : m.R) {
                cudaSetDevice(r.dev);
                cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
                if (cudaStreamIsCapturing(r.st, &cs) == cudaSuccess && cs != cudaStreamCaptureStatusNone) {
                    cudaGraph_t gr = nullptr;
                    cudaStreamEndCapture(r.st, &gr);
                    if (gr) cudaGraphDestroy(gr);
                }
                cudaGetLastError();
                for (int c = 0; c < ASC; c++) {   // (the row count's graphs on every card, or none: one form per step)
                    cudaGraphExec_t& ge = smode == 2 ? r.gexec_g[c * (MAXR + 1) + R] : smode ? r.gexec_s[c * (MAXR + 1) + R]
                                                                                             : r.gexec[c * (MAXR + 1) + R];
                    if (ge) cudaGraphExecDestroy(ge);
                    ge = nullptr;
                }
                const cudaError_t q = cudaStreamQuery(r.st);   // (a sticky error: thrown, the guard marks the engine broken)
                if (q != cudaErrorNotReady) CU(q);
            }
            cudaSetDevice(dev0);
            m.pool.clear_error();
            m.bar.dead.store(false);
            m.graph_fails++;
            m.graph_retry[smode][R] = m.steps + 256;
            fprintf(stderr, "gptoss: WARNING decode graph capture for %d row(s) failed (%s): steps run without a graph, "
                    "next try in 256 steps\n", R, ex.what());
        }
    }
    m.steps++;
    // (test hook: GPTOSS_TEST_FAULT_STEP=N throws inside the N-th decode step, after the guard: the engine is broken,
    // as after a device fault; the C API then ends the process with code 75)
    static const long long tfault = test_env("GPTOSS_TEST_FAULT_STEP");
    GCHECK(tfault <= 0 || m.steps != tfault, "test fault injected in decode step %lld (GPTOSS_TEST_FAULT_STEP)", m.steps);
    const bool use_graph = m.cfg.graph && !dumping && readyv[gi];
    m.pool.run([&m, use_graph, dumping, R, smode, nsg, gi](int g) {
        Rank& r = m.R[g];
        if (use_graph)
            CU(cudaGraphLaunch(smode == 2 ? r.gexec_g[gi] : smode ? r.gexec_s[gi] : r.gexec[gi], r.st));
        else
            m.launch_step(r, dumping, R, smode, nsg);
        CU(cudaStreamSynchronize(r.st));
    });
    guard.ok = true;
    if (!m.soft_rows || R == 1) {
        for (int i = 0; i < R; i++) out[i] = m.merge_res(i);
        return;
    }
    // [gptoss-rel1-rowfault] (soft_rows: the C API's joint step) a row whose logits are not finite gets -1, the other
    // rows their tokens: one bad sequence must not fail every conversation of the step. A failed card still throws.
    std::string first;
    int bad = 0;
    for (int i = 0; i < R; i++) {
        try {
            out[i] = m.merge_res(i);
        } catch (const std::exception& ex) {
            if (m.broken.load()) throw;
            out[i] = -1;
            if (!bad++) first = ex.what();
        }
    }
    GCHECK(bad < R, "%s", first.c_str());
}
void Engine::set_soft_rows(bool on) { p_->soft_rows = on; }

int Engine::prefill(const int* ids, int n) {
    Impl& m = *p_;
    GCHECK(!m.broken.load(), "the engine stopped after an earlier error");
    GCHECK(n >= 1 && m.pos + n <= m.lim, "prefill of %d rows at %d exceeds the context %d", n, m.pos, m.lim);
    // refused here, before any layer runs (review r12 L1): the sgemm prefill attention's scratch holds one conversation
    GCHECK(m.cfg.pf_attn != 0 || m.pos + n <= m.pf_rows, "prefill of %d rows at %d exceeds the %d rows the sgemm prefill attention is sized for", n, m.pos, m.pf_rows);
    for (int i = 0; i < n; i++) GCHECK(ids[i] >= 0 && ids[i] < VOCAB, "token id %d outside the vocabulary (row %d)", ids[i], i);
    struct Guard {
        Impl& m;
        bool ok = false;
        ~Guard() { if (!ok) m.broken.store(true); }
    } guard{m};
    // [srv-gptoss-capi] the prefill kernels address ring set 0 and full-layer row 0: point them at the bound slot's
    // ring set and rows for this call (restored on every exit)
    struct Bound {
        Impl& m;
        std::vector<std::array<bf16*, 4>> keep;
        std::vector<std::tuple<int8_t*, int8_t*, uint32_t*, uint32_t*>> keep8;
        explicit Bound(Impl& mm) : m(mm) {
            for (Rank& r : m.R) {
                keep.push_back({r.Kr, r.Vr, r.Kf, r.Vf});
                keep8.push_back({r.K8, r.V8, r.S8, r.K4});
                const size_t kvrow = (size_t)r.kvn * HD, ro = (size_t)m.b_slot * RING_ROWS * kvrow, fo = (size_t)m.b_base * kvrow;
                r.Kr += ro;
                r.Vr += ro;
                if (kvq(m.cfg.kv8)) {
                    r.K8 += fo;
                    r.V8 += fo;
                    r.S8 += (size_t)m.b_base * r.kvn;
                    if (r.K4) r.K4 += (size_t)m.b_base * r.kvn * 8;
                } else {
                    r.Kf += fo;
                    r.Vf += fo;
                }
            }
        }
        ~Bound() {
            for (size_t g = 0; g < m.R.size(); g++) {
                m.R[g].Kr = keep[g][0];
                m.R[g].Vr = keep[g][1];
                m.R[g].Kf = keep[g][2];
                m.R[g].Vf = keep[g][3];
                std::tie(m.R[g].K8, m.R[g].V8, m.R[g].S8, m.R[g].K4) = keep8[g];
            }
        }
    } bound{m};
    const int call_pos0 = m.pos;
    // chunks of equal size (round 14): the fewest chunks that hold the call, n / nch rows each (+ 1 in the first
    // n % nch): a short last chunk would pay the per-lane costs for few rows
    const int nch = (n + m.cfg.chunk - 1) / m.cfg.chunk;
    for (int o = 0, ci = 0; o < n; ci++) {
        const int T = n / nch + (ci < n % nch ? 1 : 0);
        for (int t = 0; t < T; t++) m.embed_row(ids[o + t], m.sh_h + (size_t)t * H);
        const int pos0 = m.pos;
        const bool last = o + T == n;
        m.pool.run([&m, pos0, T, last, call_pos0](int g) { m.prefill_chunk(m.R[g], pos0, T, last, call_pos0); });
        if (m.cfg.pf_route)   // device routing: every card routed for itself; one routing for all cards is the contract
            for (int g = 1; g < m.ngpu; g++)
                GCHECK(m.R[g].rsig_host[0] == m.R[0].rsig_host[0], "prefill routing differs between cards %d and 0", g);
        if (m.dfh) {   // [gptoss-r15-dflash] the chunk's rows are in the slot's drafter context (or missing: a pass with a dump)
            DfSlot& ds = m.dfh->slot[m.b_slot];
            if (m.df_pf_live()) {
                if (ds.cnt > pos0) m.df_clear(m.b_slot, pos0, ds.cnt);   // (review L5) a longer earlier sequence: its later rows leave the ring
                if (ds.cnt != pos0) ds.pend.clear();   // the context was not in step with the sequence: its rows before this chunk may be missing
                ds.cnt = pos0 + T;
            }
        }
        m.pos += T;
        o += T;
    }
    guard.ok = true;
    return m.merge_res();
}

