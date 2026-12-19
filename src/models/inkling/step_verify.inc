// Inkling engine: prompt lookup, forward, graphs, row steps, verify, draft_run. Lines 8265-8870 of src/inkling/ink.cu before the split.
// Holds: lk_update, lookup, pf_view, forward, vpend_drain, graphs_flush, ginst, tb_prep, rows_one, rows_run, verify, scr_check, verify_body and more (each top-level name is in the piece).
// A piece of engine.cu, included there inside struct Engine::Impl (namespace ink) after step_layer.inc; not a standalone header.
    // forward of T <= CH tokens at positions pos..pos+T-1; leaves the final normed hidden in FIN (fp32) / FINB (bf16)
    // token history (prompt + emitted) for the prompt-lookup drafts: 3-gram -> latest end position
    std::vector<int> hist;
    std::unordered_map<uint64_t, int> lk_map;
    size_t lk_done = 0;
    static uint64_t key3(int a, int b, int c) { return ((uint64_t)(uint32_t)a * 1000003ull + (uint32_t)b) * 1000003ull + (uint32_t)c; }
    void lk_update() {
        for (; lk_done < hist.size(); lk_done++)
            if (lk_done >= 2) lk_map[key3(hist[lk_done - 2], hist[lk_done - 1], hist[lk_done])] = (int)lk_done;
    }
    // drafts copied from the latest earlier occurrence of the context's last 3 tokens (+ anchor); returns the match length
    int lookup(int anchor, int maxd, std::vector<int>& d) {
        d.clear();
        const int n = (int)hist.size();
        if (n < 3) return 0;
        lk_update();
        auto it = lk_map.find(key3(hist[n - 2], hist[n - 1], anchor));
        if (it == lk_map.end()) return 0;
        const int j = it->second;   // hist[j] == anchor, j <= n - 1
        auto at = [&](int i) { return i < n ? hist[i] : anchor; };   // the sequence hist + [anchor]
        int ml = 0;
        while (ml < 64 && j - ml >= 0 && hist[j - ml] == at(n - ml)) ml++;
        for (int i = j + 1; i <= n && (int)d.size() < maxd; i++) d.push_back(at(i));
        return ml;
    }
    long long st_steps = 0, st_lk = 0, st_rows = 0, st_tok = 0, st_kh[VR + 1] = {}, st_ah[VR + 1] = {};
    double st_dms = 0, st_vms = 0;
    long long st_dn = 0;
    // [ink-tp-pf2] half B's view: every row buffer advanced by r rows (P / ZB by r rows of their widest layout), the
    // per-call scratch, stream, cuBLAS handle, position and decode buffer of half B; called again with -r to undo
    void pf_view(int j, int r) {   // sub-chunk j's view (r = its first row), pf_view(j, -r) undoes
        const bool b = r > 0;
        auto adv = [&](auto*& ptr, size_t per_row) { ptr += (ptrdiff_t)r * (ptrdiff_t)per_row; };
        for (float** q : {&E, &X6, &X12[0], &X12[1], &H17[0], &H17[1], &X18, &HA, &HB, &XA[0], &XA[1], &XA[2], &XG[0], &XG[1],
                          &XG[2], &M[0], &M[1], &M[2], &M[3], &Rr, &ATT, &MI, &MIG, &XMF, &MO, &FIN, &tpP})
            adv(*q, H);
        if (dr_on)
            for (int i = 0; i < 3; i++) adv(TAP[i], H);
        for (bf16** q : {&XB[0], &XB[1], &XB[2], &XMB, &FINB, &emb_rows_d, &emb_rows_h}) adv(*q, H);
        adv(AO, QD);
        adv(Qf, QD);
        adv(Rf, (size_t)NQ * DREL);
        adv(Sf, NQ);
        adv(SC, NE);
        adv(IDS, TOPK);
        adv(WTS, TOPK);
        adv(pPENT, TOPK);
        adv(pPW, TOPK);
        adv(pX16, H);
        adv(pY, (size_t)TOPK * H);
        adv(pH16, (size_t)TOPK * I);
        adv(P, pf_npmax);
        adv(ZB, 3 * GR);
        adv(pKs, HD);   // staging [NKV][ch][HD]: rows TA.. of every head
        adv(pVs, HD);
        pf_sub = b ? j : 0;   // review tp2 L6: this view's collective events / receive rows
        pf_r0 = b ? r : 0;
        if (j == 0) {   // sub-chunk 0: the members themselves (its first row is 0)
            pos += r;
            pf_half = -1;
            return;
        }
        std::swap(st, st2[j]);
        std::swap(cps, cps2[j]);
        std::swap(blas, blas2[j]);
        std::swap(dpos, dpos2[j]);
        std::swap(hpos, hpos2[j]);
        std::swap(WS, WS2[j]);
        std::swap(ws_tag, ws_tag2[j]);
        std::swap(pOFF, pOFF2[j]);
        std::swap(pUNITS, pUNITS2[j]);
        std::swap(pNU, pNU2[j]);
        std::swap(pZp, pZp2[j]);
        std::swap(pZs, pZs2[j]);
        pos += r;
        pf_half = b ? j : -1;
    }
    void forward(const int* ids, int T) {
        tp_tick();   // [ink-tp-pf] body() advances the step counter (tag wrap accounting)
        hist.insert(hist.end(), ids, ids + T);
        prep(ids, T);
        // review tp3 M1: prep() proved this rank's GPU finished the previous chunk; the barrier makes it every rank's
        // (the next chunk's sub-chunk row ranges differ, and its first copy must not land in rows a peer still reads)
        if (tps && pfx && T > 1) tpc->bar.wait();
        if (pf2 && T >= 128 * pfk) {   // [ink-tp-pf2] K sub-chunks (rows multiples of 64), j one application behind j - 1
            int r0[PFK_MAX + 1];
            for (int j = 0; j < pfk; j++) r0[j] = (int)((long long)T * j / pfk) & ~63;
            r0[pfk] = T;
            std::vector<std::function<void()>> q[PFK_MAX];
            for (int j = 0; j < pfk; j++) {   // steps bound to sub-chunk j's rows
                pf_view(j, r0[j]);
                struct BGuard {   // review tp3 L2: the view undone if the build throws
                    Impl* p;
                    int j, r;
                    ~BGuard() { p->pf_view(j, -r); }
                } bg{this, j, r0[j]};
                body(r0[j + 1] - r0[j], &q[j]);
            }
            for (int j = 0; j < pfk; j++) ICHECK(q[j].size() == q[0].size(), "pf2 steps");
            CU(cudaEventRecord(pfJ[0], st));
            for (int j = 1; j < pfk; j++) {
                CU(cudaStreamWaitEvent(st2[j], pfJ[0], 0));
                *hpos2[j] = pos + r0[j];
            }
            const int ns = (int)q[0].size();
            try {
                for (int i = 0; i < ns + pfk - 1; i++)   // host order: a wavefront (step i of 0, i - 1 of 1, ...)
                    for (int j = 0; j < pfk; j++) {
                        const int k = i - j;
                        if (k < 0 || k >= ns) continue;
                        pf_view(j, r0[j]);
                        struct VGuard {   // review tp2 H1: the view undone also when the step throws
                            Impl* p;
                            int j, r;
                            ~VGuard() { p->pf_view(j, -r); }
                        } vg{this, j, r0[j]};
                        if (!j) pf_half = 0;
                        q[j][k]();
                    }
            } catch (...) {   // join the sub-chunk streams (their copies may target the peers), then the caller recovers
                pf_half = -1;
                for (int j = 1; j < pfk; j++) cudaStreamSynchronize(st2[j]);
                for (int j = 1; j < pfk; j++) cudaStreamSynchronize(cps2[j]);
                if (cps) cudaStreamSynchronize(cps);
                cudaGetLastError();
                throw;
            }
            for (int j = 1; j < pfk; j++) {
                CU(cudaEventRecord(pfJ[j], st2[j]));
                CU(cudaStreamWaitEvent(st, pfJ[j], 0));
            }
            CU(cudaEventRecord(ev_stage, st));   // every sub-chunk's staging copies are before this point
            stage_pending = true;
        } else
            body(T);
        if (dr_on) dr_ctx(T, IOTA + T - 1);
        pos += T;
    }
    // verify step: rows toks[0..k) at positions pos.. (toks[0] = anchor, then drafts; device copy in DTOK) through the
    // decode-form kernels; per-row exact head; accepted prefix -> conv commit, drafter context; returns acc (0..k-1),
    // the emitted tokens are hres[0..acc]
    int* hres = nullptr;
    std::map<std::vector<int>, cudaGraphExec_t> vgraph;   // verify graphs by (k, per-row split counts)
    std::map<std::vector<int>, int> vseen;                // [ink-tp-vseen] sightings of a key (capture from the second)
    // [ink-vp-vasync] one-segment row steps (c = 1): sighting INK_VASYNC of a key records the graph, runs eagerly and
    // instantiates the graph on a helper thread; the next sighting replays it. INK_VASYNC=0: the vseen rule (capture +
    // instantiate on the critical path) for every step.
    std::map<std::vector<int>, std::future<cudaGraphExec_t>> vpend;
    int vasync = getenv("INK_VASYNC") ? atoi(getenv("INK_VASYNC")) : 2;   // (11-25 TP2 bspec c = 1, 4 rotations: 0 / 2 / 4 = 258.7 / 274.3 / 268.1 tok/s)
    void vpend_drain() {
        for (auto& kv : vpend) {
            cudaGraphExec_t ge = kv.second.get();
            if (ge) cudaGraphExecDestroy(ge);
        }
        vpend.clear();
    }
    bool rr_cold = false;                                 // the last row step captured its graph
    int vseen_min = getenv("INK_VSEEN") ? std::max(1, atoi(getenv("INK_VSEEN"))) : 4;   // (A/B 11-24: 4 >= 2 at c = 1 / 2 / 4)
    // [ink-srv-graph] instantiate a captured graph; on failure (device memory) drop every cached graph and retry once;
    // false: the caller runs the same launches eagerly (degrade, never fail on memory). g is destroyed here.
    long long graph_fallbacks = 0;
    void graphs_flush() {
        vseen.clear();   // review tp3 L8
        vpend_drain();   // [ink-vp-vasync]
        for (auto& kv : segpool)   // review6 L5
            for (auto x : kv.second) cudaGraphExecDestroy(x);
        segpool.clear();
        for (auto& kv : vgraph) cudaGraphExecDestroy(kv.second);
        vgraph.clear();
        for (auto& kv : dgraphR) cudaGraphExecDestroy(kv.second);
        dgraphR.clear();
        if (dgraph) cudaGraphExecDestroy(dgraph);
        dgraph = nullptr;
        if (gstep) cudaGraphExecDestroy(gstep);
        gstep = nullptr;
    }
    bool ginst(cudaGraphExec_t* ge, cudaGraph_t g) {
        cudaError_t e = cudaGraphInstantiate(ge, g, 0);
        if (e != cudaSuccess) {
            cudaGetLastError();
            graphs_flush();
            e = cudaGraphInstantiate(ge, g, 0);
            if (e != cudaSuccess) {
                cudaGetLastError();
                *ge = nullptr;
                if (graph_fallbacks++ % 1000 == 0)
                    fprintf(stderr, "[ink] WARNING: graph instantiate failed (%s) after dropping the graph cache: eager launches\n", cudaGetErrorString(e));
            }
        }
        CU(cudaGraphDestroy(g));
        return *ge != nullptr;
    }
    cudaGraphExec_t dgraph = nullptr;                      // drafter block
    int stop_tok = 200006;                                 // review M5: spec output ends at this token (EOS)
    // [ink-audit-rowgraph] k_attn_tb3 tiles of a row step per layer kind (0 local, 1 global), written into the row
    // table (HRT + RT_TB) before the step; same rules as the per-launch tiling before (a row's arithmetic depends on
    // its chunk keys only, never on its tile). The launch shape (ny, form, tile grid) goes into the graph key.
    struct TbShape {
        int any = 0, all = 1, ny = 1, one = 1, nz = 1;
    };
    TbShape tbs[2];
    void tb_prep(int k) {
        for (int g = 0; g < 2; g++) {
            const bool local = !g;
            int* Tb = HRT + RT_TB + 4 * MROW * g;
            TbShape S;
            int nsx = 1, cm = 1 << 30;
            for (int j = 0; j < MROW; j++) Tb[j] = 0;
            for (int j = 0; j < k; j++) {
                const bool t = tbOn(rpos_h[j], local);
                S.any |= t;
                S.all &= t;
                Tb[j] = t ? tbC(rpos_h[j], local) : 0;
                if (t) {
                    nsx = std::max(nsx, splits1(rpos_h[j], local));
                    cm = std::min(cm, Tb[j]);
                }
            }
            // tile rows cap (launch shape only, a row's arithmetic is the same in any tile): fewer rows per tile while
            // the grid is small (latency-bound: one sequence at short depth), 5 when the grid is large
            // (vbench one sequence, 512 / 4K: k2-k3 best as 1-row tiles, k4-k8 as even tiles of <= 3 rows; 8 x 4 batch:
            // 4-row tiles 6.12 vs 2 + 2 7.68 ms per step)
            int tmax = tbt, smax = 1, t5 = 0;
            for (int j = 0, a = 0; j <= k; j++)   // tiles at 5 rows, largest segment
                if (j == k || (j && HRT[RT_SEG + j] != HRT[RT_SEG + j - 1])) {
                    t5 += (j - a + 4) / 5;
                    smax = std::max(smax, j - a);
                    a = j;
                }
            // [ink-tp-tb1] the ranks' KV heads (ceil(NKV / N): the same on every rank, so every rank picks the same graph key, review7 L2); latency-bound grids take 1-row tiles up to
            // 6 rows of a segment, or at any row count while a row has <= 640 keys (TP2 fixed rows, ms 1-row vs <= 3-row
            // tiles: depth 300 4 / 8 rows 8.60 / 10.99 vs 8.89 / 11.39; depth 1,000 6 / 8 rows 10.25 / 11.69 vs 10.30 / 11.58;
            // 2,000 10.38 / 11.99 vs 10.55 / 11.77). INK_TBS1=3 INK_TBN1=0 INK_TBNKV=0: the old rule
            int nmax = 0;
            for (int j = 0; j < k; j++) nmax = std::max(nmax, local ? std::min(rpos_h[j] + 1, WIN) : rpos_h[j] + 1);
            if ((tb_nkv ? (tps ? std::max(1, (NKV + sh.N - 1) / sh.N) : NKV) : NKV) * tbY(nsx, cm, local) * t5 < tb_minb) tmax = smax <= (tb_s1 ? tb_s1 : tps ? 6 : 3) || nmax <= tb_n1 ? 1 : std::min(tmax, 3);   // latency-bound grid
            int nt = 0, mx = 1;
            for (int j = 0; j < k;) {   // runs of rows of one segment with the same chunk keys, split into even tiles
                if (!Tb[j]) {
                    j++;
                    continue;
                }
                int e = j + 1;
                while (e < k && Tb[e] == Tb[j] && HRT[RT_SEG + e] == HRT[RT_SEG + j]) e++;
                const int n = e - j, kt = (n + tmax - 1) / tmax;
                for (int i = 0, a = j; i < kt; i++) {
                    const int sz = n / kt + (i < n % kt);
                    Tb[MROW + nt] = a;
                    Tb[2 * MROW + nt++] = sz;
                    mx = std::max(mx, sz);
                    a += sz;
                }
                j = e;
            }
            Tb[3 * MROW] = nt;
            S.ny = tbY(nsx, cm, local);
            S.one = mx == 1;
            S.nz = std::max(nt, 1);
            tbs[g] = S;
        }
    }
    // row table of one segment: rows pos..pos + k - 1 of the selected slot
    void rows_one(int k) {
        for (int j = 0; j < k; j++) {
            HRT[j] = rpos_h[j] = pos + j;
            HRT[RT_SLOT + j] = cur;
            samp_row(j, cur);
            HRT[RT_SEG + j] = 0;
        }
        HRT[RT_FIRST] = 0;
        nseg_h = 1;
    }
    // run the row step (rows / table already in HRT, rpos_h, nseg_h, staged tokens): graph keyed by the row count,
    // segments and per-row split / form keys (never by slot: the table is data)
    long long rg_n[3] = {};
    double rg_ms[2] = {};   // [ink-vp-vasync] host ms of captures (record) and instantiates (vseen path)
    bool launch_dbg = getenv("INK_LNDBG") != nullptr;   // row steps: eager / captured / replayed (INK_RGSTAT=1 prints them at exit)
    void rows_run(int k) {
        tp_tick();
        tb_prep(k);
        if (getenv("INK_NOGRAPH") || dumping || (tpc && !tpc->push)) verify_body(k);   // [ink-tp-dec1] direct collectives: eager; review6 L6: dumps eager
        else {
            // [ink-audit-rowgraph] key = row count, segments, launch shapes; the per-row chunk keys / tiles are data. Steps
            // with rows of the k_attn_tc form (or A/B 125) keep the per-row key.
            std::vector<int> key = {k, nseg_h, rows_batch, filt_rows(k)};   // [ink-samp-dev] filter kernels in the head
            key.push_back(steer_rows(k));   // [ink-steer] the steered variant (the steering kernels in the body)
            for (int g = 0; g < 2; g++) {
                key.push_back(tbs[g].ny);
                key.push_back(tbs[g].one);
                key.push_back(tbs[g].nz);
            }
            if (!tbs[0].all || !tbs[1].all || ab == 125)
            for (int j = 0; j < k; j++) {
                key.push_back(HRT[RT_SEG + j]);
                key.push_back(splits1(rpos_h[j], true));
                key.push_back(splits1(rpos_h[j], false));
                key.push_back(tbK(rpos_h[j], true));   // [ink-attn-tb] chunk keys (0: k_attn_tc)
                key.push_back(tbK(rpos_h[j], false));
            }
            auto it = vgraph.find(key);
            // [ink-tp-vseen] a key seen for the first time runs eagerly (same launches); its graph is captured on the
            // second sighting: batched row steps rarely repeat a key (rows per slot, segments, split keys), and a capture +
            // instantiate cost ~10-23 ms per new key (TP2 bspec c = 4: 41 of 44 steps). INK_VSEEN=1: capture at once.
            rr_cold = false;   // set below when this step captures (a capture is not a steady-state time: policy EMAs skip it)
            if (it == vgraph.end() && vasync && nseg_h == 1) {   // [ink-vp-vasync]
                auto pi = vpend.find(key);
                if (pi != vpend.end()) {   // instantiated on the helper thread (waits if it is still running)
                    cudaGraphExec_t ge = pi->second.get();
                    vpend.erase(pi);
                    if (ge) it = vgraph.emplace(key, ge).first;
                    else vseen[key] = std::max(vseen[key], vseen_min - 1);   // failed: the vseen rule captures it now (ginst: flush + retry)
                } else if (++vseen[key] < vasync) {   // eager sightings before the capture (the vseen rule's count)
                    if (vseen.size() > 4096) vseen.clear();
                    rg_n[0]++;
                    verify_body(k);
                    CU(cudaStreamSynchronize(st));
                    CU(cudaGetLastError());
                    return;
                } else {
                    if (vgraph.size() + vpend.size() > 64) {   // depth moved on: drop the old buckets
                        for (auto& kv : vgraph) CU(cudaGraphExecDestroy(kv.second));
                        vgraph.clear();
                        vpend_drain();
                    }
                    rr_cold = true;
                    rg_n[1]++;
                    cudaGraph_t g;
                    const auto ta0 = std::chrono::steady_clock::now();
                    capturing = true;
                    CU(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
                    verify_body(k);
                    CU(cudaStreamEndCapture(st, &g));
                    capturing = false;
                    int dv = 0;
                    CU(cudaGetDevice(&dv));
                    rg_ms[0] += 1e3 * std::chrono::duration<double>(std::chrono::steady_clock::now() - ta0).count();   // review L8
                    try {
                        vpend.emplace(key, std::async(std::launch::async, [g, dv]() {
                            cudaSetDevice(dv);
                            cudaGraphExec_t ge = nullptr;
                            if (cudaGraphInstantiate(&ge, g, 0) != cudaSuccess) {
                                cudaGetLastError();
                                ge = nullptr;
                            }
                            cudaGraphDestroy(g);
                            return ge;
                        }));
                    } catch (const std::system_error&) {   // review L6: no thread: instantiate here (the vseen path's cost)
                        cudaGraphExec_t ge;
                        if (ginst(&ge, g)) {
                            vgraph.emplace(key, ge);
                            it = vgraph.find(key);
                        }
                    }
                    verify_body(k);   // this sighting: the same launches, eagerly
                    CU(cudaStreamSynchronize(st));
                    CU(cudaGetLastError());
                    return;
                }
            }
            if (it == vgraph.end() && ++vseen[key] < vseen_min) {
                if (vseen.size() > 4096) vseen.clear();
                rg_n[0]++;
                if (segcap && nseg_h > 1) verify_seg(k);   // [ink-tp-segcap] batched steps (c = 1 keeps eager first sightings: its policy picked fewer rows)
                else verify_body(k);
                CU(cudaStreamSynchronize(st));
                CU(cudaGetLastError());
                return;
            }
            if (it == vgraph.end()) {
                rr_cold = true;
                rg_n[1]++;
                if (vgraph.size() > 64) {   // depth moved on: drop the old buckets
                    for (auto& kv : vgraph) CU(cudaGraphExecDestroy(kv.second));
                    vgraph.clear();
                    vpend_drain();   // [ink-vp-vasync]
                }
                cudaGraph_t g;
                const auto tc0 = std::chrono::steady_clock::now();
                capturing = true;
                CU(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
                verify_body(k);
                CU(cudaStreamEndCapture(st, &g));
                capturing = false;
                const auto tc1 = std::chrono::steady_clock::now();
                cudaGraphExec_t ge;
                if (ginst(&ge, g)) it = vgraph.emplace(key, ge).first;
                rg_ms[0] += 1e3 * std::chrono::duration<double>(tc1 - tc0).count();
                rg_ms[1] += 1e3 * std::chrono::duration<double>(std::chrono::steady_clock::now() - tc1).count();
            }
            if (it != vgraph.end()) {
                if (!rr_cold) rg_n[2]++;
                const auto tl0 = std::chrono::steady_clock::now();
                CU(cudaGraphLaunch(it->second, st));
                if (launch_dbg && (!tps || sh.rank == 0)) {
                    const auto tl1 = std::chrono::steady_clock::now();
                    CU(cudaStreamSynchronize(st));
                    const auto tl2 = std::chrono::steady_clock::now();
                    fprintf(stderr, "[lndbg] rows %d launch %.0f us, then sync %.0f us\n", k, 1e6 * std::chrono::duration<double>(tl1 - tl0).count(),
                            1e6 * std::chrono::duration<double>(tl2 - tl1).count());
                }
            } else verify_body(k);
        }
        CU(cudaStreamSynchronize(st));
        if (bs_dbg && (!tps || sh.rank == 0)) hts(0);
        CU(cudaGetLastError());
    }
    int verify(const int* toks, int k) {
        ICHECK(k >= 1 && k <= VR, "verify rows %d", k);
        prep(toks, k);
        rows_one(k);
        rows_run(k);
        const int acc = hres[MROW];
        pos += acc + 1;
        hist.insert(hist.end(), toks, toks + acc + 1);
        return acc;
    }
    // [ink-scrtc] bound check (INK_SCR_CHK=1, uncaptured: INK_NOGRAPH=1): exact G15 logits of every vocab row vs the
    // screen's upper ends, and the threshold (largest lower end) vs the exact maximum, per verify row
    bool scr_chk = getenv("INK_SCR_CHK") != nullptr;
    unsigned long long scr_rows = 0, scr_bad = 0, scr_thr_bad = 0;
    double scr_minmargin = 1e30;
    void scr_check(const HeadArgs& h, int k) {
        static float* ex = nullptr;
        if (!ex) CU(cudaMalloc(&ex, (size_t)V * 4));
        std::vector<float> e(V), hv(V);
        std::vector<unsigned> th((size_t)k * 16);
        CU(cudaMemcpyAsync(th.data(), h.thr, th.size() * 4, cudaMemcpyDeviceToHost, st));
        for (int j = 0; j < k; j++) {
            G12Args ga = head12;
            ga.a.x0 = ga.a.x1 = ga.a.x2 = h.x + (size_t)j * H;
            ga.a.N = V;
            ga.a.r1 = ga.a.r2 = V;
            ga.a.y = ex;
            ga.a.cst = nullptr;
            ga.a.bmax = nullptr;
            k_gemv12<H, true><<<(V / 2 + 7) / 8, 256, 0, st>>>(A_gemv12{ga});
            CU(cudaMemcpyAsync(e.data(), ex, (size_t)V * 4, cudaMemcpyDeviceToHost, st));
            CU(cudaMemcpyAsync(hv.data(), h.hi + (size_t)j * V, (size_t)V * 4, cudaMemcpyDeviceToHost, st));
            CU(cudaStreamSynchronize(st));
            float mx = -INFINITY;
            for (int r = 0; r < V; r++) {
                mx = std::max(mx, e[r]);
                scr_bad += e[r] > hv[r];
                scr_minmargin = std::min(scr_minmargin, (double)hv[r] - e[r]);
            }
            if (h.lo && HSAMP[j] > 0.f && (sampK(HSAMP)[j] & 0xff)) {   // [ink-samp-dev] review L5: lower ends of a filtered row
                std::vector<float> lv(V);
                CU(cudaMemcpyAsync(lv.data(), h.lo + (size_t)j * h.N, (size_t)h.N * 4, cudaMemcpyDeviceToHost, st));
                CU(cudaStreamSynchronize(st));
                for (int r = 0; r < h.N; r++) scr_bad += lv[r] > e[r];
            }
            const unsigned o = th[(size_t)j * 16];
            const float thr = (o & 0x80000000u) ? __uint_as_float_h(o & 0x7fffffffu) : __uint_as_float_h(~o);
            scr_thr_bad += o && thr > mx;
            scr_rows += V;
        }
    }
    void verify_body(int k) {
        vR = k;
        body(k);
        verify_tail(k);
    }
    // [ink-tp-segcap] a row step whose key has no graph yet: the body's layer closures each captured as a small graph,
    // the graph of the same topology from a pool updated (cudaGraphExecUpdate) and launched; the host keeps running
    // ahead of the GPU as in an eager step, the GPU runs each layer without per-kernel launch gaps (same launches:
    // bitwise the eager step)
    std::map<size_t, std::vector<cudaGraphExec_t>> segpool;
    long long seg_n[3] = {};   // segments updated / instantiated / failed
    bool segcap = !getenv("INK_SEGCAP") || atoi(getenv("INK_SEGCAP"));   // INK_SEGCAP=0: eager first sightings
    void seg_run(const std::function<void()>& f) {
        cudaGraph_t g;
        capturing = true;
        CU(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
        f();
        CU(cudaStreamEndCapture(st, &g));
        capturing = false;
        size_t nn = 0;
        CU(cudaGraphGetNodes(g, nullptr, &nn));
        auto& pool = segpool[nn];
        cudaGraphExec_t ge = nullptr;
        for (auto x : pool) {
            cudaGraphExecUpdateResultInfo inf;
            if (cudaGraphExecUpdate(x, g, &inf) == cudaSuccess) {
                ge = x;
                break;
            }
            cudaGetLastError();
        }
        if (ge) seg_n[0]++;
        else if (cudaGraphInstantiate(&ge, g, 0) == cudaSuccess) {
            seg_n[1]++;
            pool.push_back(ge);
        } else {
            cudaGetLastError();
            ge = nullptr;
            seg_n[2]++;
        }
        CU(cudaGraphDestroy(g));
        if (ge) CU(cudaGraphLaunch(ge, st));
        else f();
    }
    void verify_seg(int k) {
        std::vector<std::function<void()>> dq;
        vR = k;
        body(k, &dq);
        dq.emplace_back([=, this] { vR = k; verify_tail(k); });   // review6 L4: vR again if the closure is rerun eagerly
        vR = k;
        for (auto& f : dq) seg_run(f);
        vR = 0;
    }
    void verify_tail(int k) {
        {   // screen once for the k rows, rescore per row (own counters and upper ends per row)
            HeadArgs h = h2;
            h.x = FINB;
            h.hi = hiR;
            h.thr = hcR;
            samp_args(h, DRT);
            const bool fl = filt_rows(k);   // [ink-samp-dev] (host-known: part of the row graph's key)
            // [ink-scrtc] tensor-core head screen for k >= 3 rows (a valid bound is all the exact head needs; k4 0.80 -> 0.60
            // ms); k = 2 keeps the CUDA-core form (level there). A/B 71: always the CUDA-core form
            if (k > 24) k_screenTC<true, 4><<<(h.N + 127) / 128, 256, 0, st>>>(h, h.scr, h.seb, h.x, k, nullptr, 0, h.N);   // [ink-b-rows] column tiles
            else if (k > 16) k_screenTC<true, 3><<<(h.N + 127) / 128, 256, 0, st>>>(h, h.scr, h.seb, h.x, k, nullptr, 0, h.N);
            else if (k > 8) k_screenTC<true, 2><<<(h.N + 127) / 128, 256, 0, st>>>(h, h.scr, h.seb, h.x, k, nullptr, 0, h.N);
            else if (k >= 3 && ab != 71) k_screenTC<true><<<(h.N + 127) / 128, 256, 0, st>>>(h, h.scr, h.seb, h.x, k, nullptr, 0, h.N);
            else k_head_screenR<VR><<<(h.N / 2 + 7) / 8, 256, 0, st>>>(h, k);
            if (!capturing && scr_chk) scr_check(h, k);
            if (fl) {
                ICHECK(ab != 131, "A/B 131 with filtered rows");
                filt_thr(h, k);
            }
            if (ab != 131) {   // A/B 131: one launch per row
                HeadArgs r = h2;
                r.x = FINB;
                r.hi = hiR;
                r.step = dpos;
                samp_args(r, DRT);
                if (tps) r.bkey = BKEY;   // [ink-tp-dec1] per row; the tokens = argmax over ranks
                if (fl) {   // [ink-samp-dev] round A (filtered rows only), the tighter threshold
                    HeadArgs a = r;
                    a.fmode = 1;
                    k_head_rescoreR<<<dim3(164, k), 256, 0, st>>>(a, hcR, ARG);
                    filt_tight(r, k);
                }
                k_head_rescoreR<<<dim3(164, k), 256, 0, st>>>(r, hcR, ARG);
                if (tps) tp_max(2 * NAPP, BKEY, ARG, k);
                if (fl) filt_pick(r, k);
            } else
                for (int j = 0; j < k; j++) {
                    ICHECK(!tps, "TP: A/B 131");
                    HeadArgs r = h2;
                    r.x = FINB + (size_t)j * H;
                    r.hi = hiR + (size_t)j * V;
                    r.thr = hcR + j * 16;
                    r.done = r.thr + 1;
                    r.ncand = r.thr + 2;
                    r.best = (unsigned long long*)(r.thr + 4);
                    r.arg = ARG + j;
                    r.step = dpos;
                    k_head_rescore<false><<<164, 256, 0, st>>>(r);
                }
        }
        k_accept<<<1, 32, 0, st>>>(rows_batch ? VTOK : DTOK, ARG, k, ACC, stop_tok, DRT, nseg_h);
        k_commit<<<dim3((H + 255) / 256, NAPP * 4, nseg_h), 256, 0, st>>>(commit_ents, ACC, DRT);
        // [ink-b-draft] per-slot drafter context of a row step; [ink-srv-pool] the single-sequence verify too (its graph
        // is shared by every slot: the slot comes from the row table, never from pointers captured for one slot)
        if (dr_on && (rows_batch || (nseg_h == 1 && !FMH))) dr_ctx_rows(k);
        else if (dr_on && nseg_h == 1) dr_ctx(k, ACC);
        vR = 0;
        CU(cudaMemcpyAsync(hres, ARG, MROW * 4, cudaMemcpyDeviceToHost, st));
        CU(cudaMemcpyAsync(hres + MROW, ACC, MROW * 4, cudaMemcpyDeviceToHost, st));
    }
    // drafter block (graph) -> hdr[0..7] tokens (anchor, 7 drafts), hdp[0..7] probabilities
    int* hdr = nullptr;
    float* hdp = nullptr;
    void draft_run() {
        if (dr_coll()) tp_tick();   // [ink-tp-drv2]
        auto launch = [&] {
            dr_block();
            CU(cudaMemcpyAsync(hdr, DTOK, DB * 4, cudaMemcpyDeviceToHost, st));
            CU(cudaMemcpyAsync(hdp, DPROB, DB * 4, cudaMemcpyDeviceToHost, st));
        };
        if (getenv("INK_NOGRAPH") || (dr_coll() && !tpc->push)) launch();   // [ink-tp-drv2] direct collectives: eager
        else {
            if (dgraph && dns_cap != dns_g(pos)) {   // [ink-dr-nsg] the global-layer split count changed with depth
                CU(cudaGraphExecDestroy(dgraph));
                dgraph = nullptr;
            }
            if (!dgraph) {
                cudaGraph_t g;
                capturing = true;
                dns_cap = dns_g(pos);
                CU(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
                launch();
                CU(cudaStreamEndCapture(st, &g));
                capturing = false;
                ginst(&dgraph, g);
            }
            if (dgraph) CU(cudaGraphLaunch(dgraph, st));
            else launch();
        }
        CU(cudaStreamSynchronize(st));
        CU(cudaGetLastError());
    }
