// Inkling engine: batched row steps and the batched speculative step. Lines 9448-9699 of src/inkling/ink.cu before the split.
// Holds: step_rows_k, step_rows, depth_bucket, drafter_file, drafter_qe, dcal, t_tab, t_rows.
// A piece of engine.cu, included there inside struct Engine::Impl (namespace ink) after kv_slots.inc; not a standalone header.
    // nr[i] rows for slot sl[i]: toks (flattened) = anchor + nr[i] - 1 draft tokens per slot; arg (flattened) = the
    // greedy token after each row; acc[i] = accepted drafts (emitted: arg[f_i .. f_i + acc[i]])
    void step_rows_k(const int* sl, const int* nr, const int* toks, int n, int* arg, int* acc) {
        lz_need(sl, n);   // [dyn-slots-r4]
        ICHECK(n >= 1 && n <= MROW, "step_rows: %d slots", n);
        spos[cur] = pos;
        int R = 0;
        for (int j = 0; j < n; j++) {
            ICHECK(sl[j] >= 0 && sl[j] < S, "slot %d", sl[j]);
            for (int i = 0; i < j; i++) ICHECK(sl[i] != sl[j], "slot %d twice", sl[j]);
            ICHECK(nr[j] >= 1 && spos[sl[j]] + nr[j] <= slim[sl[j]], "slot %d: %d rows, context full", sl[j], nr[j]);
            R += nr[j];
        }
        ICHECK(R <= MROW, "step_rows: %d rows (max %d)", R, MROW);
        if (stage_pending) {
            CU(cudaEventSynchronize(ev_stage));
            stage_pending = false;
        }
        int r = 0;
        for (int j = 0; j < n; j++) {
            HRT[RT_FIRST + j] = r;
            for (int i = 0; i < nr[j]; i++, r++) {
                ICHECK(toks[r] >= 0 && toks[r] < VPAD, "token id %d", toks[r]);
                memcpy(emb_rows_h + (size_t)r * H, emb_host + (size_t)toks[r] * H, H * 2);
                HRT[r] = rpos_h[r] = spos[sl[j]] + i;
                HRT[RT_SLOT + r] = sl[j];
                samp_row(r, sl[j]);
                HRT[RT_SEG + r] = HRT[RT_FIRST + j];
                HTOK[r] = toks[r];
            }
        }
        nseg_h = n;
        *hpos = rpos_h[0];
        rows_batch = true;
        rows_run(R);
        rows_batch = false;
        r = 0;
        for (int j = 0; j < n; j++) {
            const int a = hres[MROW + j];
            acc[j] = a;
            auto& hs = sl[j] == cur ? hist : shist[sl[j]];
            hs.insert(hs.end(), toks + r, toks + r + a + 1);
            spos[sl[j]] += a + 1;
            r += nr[j];
        }
        for (int i = 0; i < R; i++) arg[i] = hres[i];
        pos = spos[cur];
        last_T = 1;   // [ink-srv-capi] FINB rows are this step's now (row_logits(0) must not take a prefill's last row)
        ring_finalize_bg();   // [ink-srv-gap] a snapshot copied beside this step: its host copy goes on a thread
        if (bs_dbg && (!tps || sh.rank == 0)) hts(1);
    }
    void step_rows(const int* sl, const int* toks, int n, int* out) {
        lz_need(sl, n);   // [dyn-slots-r4]
        std::vector<int> one(n, 1), acc(n);
        step_rows_k(sl, one.data(), toks, n, out, acc.data());
    }
    // ---- [ink-b-draft] batched speculative step: one drafter block for the n slots, rows per slot by the policy
    // (INK_BPOL 0 off, 1 per-slot confidence stop, 2 row budget), one row step; emitted tokens == greedy alone
    int bpol = getenv("INK_BPOL") ? atoi(getenv("INK_BPOL")) : 2;
    // [ink-srv-gap] step ms by rows, per depth bucket (the deepest slot of the step: < 4K, 4-8K, 8-16K, .. >= 256K): one
    // table for all depths kept a 120K request's costs (extra rows cheap) for the next short reply, which then drafted
    // 2.2x the rows (prose 111 vs 133 tok/s on a fresh server)
    double e_rows_b[8][MROW + 1] = {}, e_dr[9] = {};
    double* e_rows = e_rows_b[0];
    static int depth_bucket(int p) {
        int b = 0;
        for (long long x = 4096; b < 7 && p >= x; x *= 2) b++;
        return b;
    }
    long long bs_steps = 0, bs_rows = 0, bs_tok = 0, bs_dr = 0;
    bool bs_dbg = getenv("INK_BSDBG") != nullptr;
    std::chrono::steady_clock::time_point bs_te, bs_tv;   // INK_BSDBG: entry / verify start of the last call (rank skew)   // per-call host times of spec_rows (rank 0)
    double bs_dms = 0, bs_vms = 0;
    // drafter confidence -> conditional hit rate by 20 p bins (official drafter: b6_replay.py calibration, 9 full
    // answers); [ink-dr-drop] INK_DCAL = 20 comma-separated values replaces the table
    float dcal_c[20] = {0.03f, 0.06f, 0.10f, 0.10f, 0.11f, 0.14f, 0.19f, 0.24f, 0.24f, 0.26f,
                        0.34f, 0.35f, 0.39f, 0.39f, 0.44f, 0.48f, 0.51f, 0.57f, 0.63f, 0.95f};
    // [ink-dr-drop] our fine-tuned DSpark (same 3-layer shapes, drop-in): less over-confident than the official one,
    // so its own calibration (TP2, all 7 drafts verified: 9 gate items x 1,024 + 100 held-out prompts, 17.5K blocks)
    // and confidence stop (offline re-fit on the same blocks: tau 0.5 best on both sets, tau1 0.6, kmin 2)
    static constexpr float DCAL_QE[20] = {0.00f, 0.05f, 0.09f, 0.11f, 0.15f, 0.18f, 0.20f, 0.25f, 0.29f, 0.31f,
                                          0.37f, 0.37f, 0.43f, 0.49f, 0.53f, 0.54f, 0.60f, 0.66f, 0.74f, 0.95f};
    static constexpr float TAU_QE = 0.5f;
    // drafter weights: INK_DRAFTER_FILE = a path (with '/') or a file name in the model dir; else the trained
    // mtp_qe.safetensors when the model dir has it, else the official mtp.safetensors (INK_DRAFTER_FILE=mtp.safetensors
    // is the off-switch to the official drafter)
    static std::string drafter_file(const std::string& md) {
        if (const char* e = getenv("INK_DRAFTER_FILE"); e && *e) return strchr(e, '/') ? std::string(e) : md + "/" + e;
        const std::string q = md + "/mtp_qe.safetensors";
        if (FILE* f = fopen(q.c_str(), "rb")) {
            fclose(f);
            return q;
        }
        return md + "/mtp.safetensors";
    }
    static bool drafter_qe(const std::string& f) {   // any drafter file but the official one: the trained policy
        const size_t s = f.find_last_of('/');
        return f.substr(s == std::string::npos ? 0 : s + 1) != "mtp.safetensors";
    }
    float dcal(float p) const {
        const int b = std::min(19, std::max(0, (int)(p * 20.f)));
        return dcal_c[b];
    }
    static double t_tab(int r) {   // the one-card engine's ~3K-depth step ms by rows
        static const int R[8] = {1, 2, 3, 4, 6, 8, 16, 32};
        static const double Tm[8] = {8.1, 10.4, 12.1, 13.5, 16.3, 21.3, 32.4, 53.9};
        for (int i = 0; i + 1 < 8; i++)
            if (r <= R[i + 1]) return Tm[i] + (Tm[i + 1] - Tm[i]) * (r - R[i]) / (R[i + 1] - R[i]);
        return Tm[7];
    }
    // step ms by rows: the measured EMA; [ink-pol-fit] an unmeasured row count from the nearest measured counts of
    // this depth bucket (linear between two, the table's shape scaled to one), the table only when none is measured
    // (the one-card table priced unmeasured counts 1.6x too high on TP2: the budget kept to the first counts it measured)
    bool pol_fit = !getenv("INK_POLFIT") || atoi(getenv("INK_POLFIT"));
    double t_rows(int r) {
        if (e_rows[r] > 0) return e_rows[r];
        if (!pol_fit) return t_tab(r);
        int lo = 0, hi = 0;
        for (int q = r - 1; q >= 1 && !lo; q--)
            if (e_rows[q] > 0) lo = q;
        for (int q = r + 1; q <= MROW && !hi; q++)
            if (e_rows[q] > 0) hi = q;
        if (lo && hi) return e_rows[lo] + (e_rows[hi] - e_rows[lo]) * (r - lo) / (hi - lo);
        if (lo || hi) {
            const int m = lo ? lo : hi;
            return t_tab(r) * e_rows[m] / t_tab(m);
        }
        return t_tab(r);
    }
    long long filt_fb = 0, filt_tok = 0;   // [ink-samp-dev] filtered rows picked on the host (Engine::filt_host), filtered tokens
    // review M2: per-slot rate of host picks (EMA over the slot's filtered tokens); above FB_NODRAFT the slot steps one row
    // without drafts (a host pick ends the slot's drafted rows anyway), so a fallback costs no more than master's host path
    std::vector<float> fb_ema;
    static constexpr float FB_NODRAFT = 0.15f;
    std::vector<int> last_k;   // [ink-srv-capi] drafts per slot of the last spec_rows call (rows = 1 + k)
    void spec_rows(const int* sl, const int* anch, int n, int* out, int* nout, const unsigned char* nodraft = nullptr) {
        lz_need(sl, n);   // [dyn-slots-r4]
        const auto tq0 = std::chrono::steady_clock::now();
        bs_te = tq0;
        if (bs_dbg && (!tps || sh.rank == 0)) {
            auto us = [](auto a, auto b) { return 1e6 * std::chrono::duration<double>(b - a).count(); };
            fprintf(stderr, "[htsdbg] sync->rows_end %.0f ->spec_end %.0f ->outer_ret %.0f ->outer_entry %.0f ->rank_entry %.0f ->dlaunch(prev) %.0f\n", us(g_hts[0], g_hts[1]),
                    us(g_hts[1], g_hts[2]), us(g_hts[2], g_hts[3]), us(g_hts[3], g_hts[4]), us(g_hts[4], tq0), us(g_hts[6], g_hts[5]));
        }
        if (tps) tp_pol_sync();   // [ink-tp-dec1] the row-budget policy of rank 0
        const auto tq1 = std::chrono::steady_clock::now();
        ICHECK(n >= 1 && n <= std::min(NDS, MROW), "spec_rows: %d slots", n);
        last_k.assign(n, 0);
        if (!dr_on || bpol == 0) {
            std::vector<int> o1(n);
            step_rows(sl, anch, n, o1.data());
            for (int z = 0; z < n; z++) {
                out[z * VR] = o1[z];
                nout[z] = 1;
            }
            return;
        }
        spos[cur] = pos;
        int maxpos = 0;
        for (int z = 0; z < n; z++) {
            const int ap = spos[sl[z]];
            hbd[z] = ap;
            hbd[16 + z] = sl[z];
            hbd[32 + z] = anch[z];
            memcpy(demb_h + (size_t)z * H, emb_host + (size_t)anch[z] * H, H * 2);
            maxpos = std::max(maxpos, ap);
        }
        set_stop(0.f, 0);
        const auto td = std::chrono::steady_clock::now();
        e_rows = e_rows_b[depth_bucket(maxpos)];
        draft_rows_run(n, maxpos);
        double dms = 1e3 * std::chrono::duration<double>(std::chrono::steady_clock::now() - td).count();
        if (tps) tp_bcast_draft(&dms, false, n);   // the rows' tokens come from hdr (VTOK)
        const auto tq2 = std::chrono::steady_clock::now();
        // [ink-n4-hosthop] no hand-off of rank 0's drafter time: the budget prices the drafter by its EMA before this
        // block (the same on every rank: copied state); 1 ms before the first measurement
        const double dpol = tp_hh() ? (e_dr[n] > 0 ? e_dr[n] : 1.0) : dms;
        Impl::ema(e_dr[n], dms, 0.2);
        bs_dms += dms;
        bs_dr++;
        std::vector<int> k(n, 0);   // drafts per slot
        // nodraft[z]: one row, no drafts (a slot whose token the caller picks from row_logits)
        // (review M2: a filtered slot whose rows often go to the host pick steps one row, no drafts)
        auto room = [&](int z) {
            if ((nodraft && nodraft[z]) || (sl[z] < (int)fb_ema.size() && fb_ema[sl[z]] > FB_NODRAFT)) return 0;
            return std::max(0, std::min(VR - 1, slim[sl[z]] - spos[sl[z]] - 1));
        };
        if (bpol == 1) {
            for (int z = 0; z < n; z++) {
                int m = 0;
                float pr = 1.f;
                while (m < VR - 1) {
                    pr *= hdp[z * 16 + 1 + m];
                    if (pr < tau) break;
                    m++;
                }
                k[z] = std::min(std::max(std::min(kmin, VR) - 1, m), room(z));
            }
            for (int R = n + std::accumulate(k.begin(), k.end(), 0); R > MROW; R--) (*std::max_element(k.begin(), k.end()))--;
        } else {
            std::vector<std::tuple<float, int, int>> cand;
            for (int z = 0; z < n; z++) {
                float c = 1.f;
                for (int j = 0; j < room(z); j++) {
                    c *= dcal(hdp[z * 16 + 1 + j]);
                    cand.emplace_back(c, z, j);
                }
            }
            std::sort(cand.begin(), cand.end(), [](auto& a, auto& b) { return std::get<0>(a) > std::get<0>(b); });
            double e = n, best = n / (t_rows(n) + dpol);
            int bk = 0;
            for (int i = 0; i < (int)cand.size() && n + i + 1 <= MROW; i++) {
                e += std::get<0>(cand[i]);
                const double r = e / (t_rows(n + i + 1) + dpol);
                if (r > best) {
                    best = r;
                    bk = i + 1;
                }
            }
            for (int i = 0; i < bk; i++) k[std::get<1>(cand[i])] = std::max(k[std::get<1>(cand[i])], std::get<2>(cand[i]) + 1);
        }
        std::vector<int> nr(n), toks, arg(MROW), acc(n);
        last_k = k;
        for (int z = 0; z < n; z++) {
            nr[z] = 1 + k[z];
            toks.push_back(anch[z]);
            for (int j = 0; j < k[z]; j++) toks.push_back(hdr[z * DB + 1 + j]);
        }
        const int R = (int)toks.size();
        const auto tv = std::chrono::steady_clock::now();
        bs_tv = tv;
        step_rows_k(sl, nr.data(), toks.data(), n, arg.data(), acc.data());
        const double vms = 1e3 * std::chrono::duration<double>(std::chrono::steady_clock::now() - tv).count();
        if (!rr_cold) Impl::ema(e_rows[R], vms, 0.2);   // [ink-tp-vseen] steady-state times only
        if (bs_dbg && (!tps || sh.rank == 0)) {
            auto us = [](auto a, auto b) { return 1e6 * std::chrono::duration<double>(b - a).count(); };
            fprintf(stderr, "[bsdbg] R %d pol %.0f draft %.0f bcast+pol %.0f verify %.0f us cold %d\n", R, us(tq0, tq1), dms * 1e3,
                    us(tq2, tv) + us(td, tq2) - dms * 1e3, vms * 1e3, (int)rr_cold);
            for (int z = 0; z < n; z++)
                fprintf(stderr, "[bsdbgp] k %d acc %d p %.4f %.4f %.4f %.4f %.4f %.4f %.4f\n", k[z], acc[z], hdp[z * 16 + 1], hdp[z * 16 + 2],
                        hdp[z * 16 + 3], hdp[z * 16 + 4], hdp[z * 16 + 5], hdp[z * 16 + 6], hdp[z * 16 + 7]);
        }
        bs_vms += vms;
        bs_steps++;
        bs_rows += R;
        for (int z = 0, f = 0; z < n; f += nr[z], z++) {
            nout[z] = acc[z] + 1;
            bs_tok += acc[z] + 1;
            for (int q = 0; q <= acc[z]; q++) out[z * VR + q] = arg[f + q];
        }
        if (bs_dbg && (!tps || sh.rank == 0)) hts(2);
    }
