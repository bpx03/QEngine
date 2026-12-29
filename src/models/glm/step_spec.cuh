// GLM decode step: Engine decode, verify and speculative steps. Lines 1129-1713 of src/glm/glm_step.cu before the split.
// Holds: Engine::bind_seq, Engine::verify2, Engine::spec_step2, Engine::generate2, Engine::verify, Engine::bg_prep, Engine::bg_enqueue and more (each top-level name is in the piece).
// A piece of step.cu, included there inside namespace glm after drafter_chain.cuh; not a standalone header.
void Engine::bind_seq(int s) {
    if (s == cur_seq) return;
    EngSeq& o = eseq[cur_seq];
    o.ssel = ssel;  // [glm-steer] (each sequence's device row stays: d_stsel[s] was written while s was bound)
    ssel = eseq[s].ssel;
    o.pos = pos; o.sp_t = sp_t; o.sp_k = sp_k; o.sp_kcur = sp_kcur; o.sp_reused = sp_reused; o.last_tok = last_tok;
    for (int i = 0; i < MR; i++) { o.sp_d[i] = sp_d[i]; o.sp_c[i] = sp_c[i]; }
    o.sp_hist.swap(sp_hist);
    o.sp_lout.swap(sp_lout);
    EngSeq& n = eseq[s];
    pos = n.pos; sp_t = n.sp_t; sp_k = n.sp_k; sp_kcur = n.sp_kcur; sp_reused = n.sp_reused; last_tok = n.last_tok;
    for (int i = 0; i < MR; i++) { sp_d[i] = n.sp_d[i]; sp_c[i] = n.sp_c[i]; }
    sp_hist.swap(n.sp_hist);
    sp_lout.swap(n.sp_lout);
    run_all([&](Worker& w) { w.bind(s); });
    cur_seq = s;
}
// rows of both sequences in one step (greedy): argmax per row -> oa[ma], ob[mb]; nothing committed
void Engine::verify2(const int* ra, int ma, const int* rb, int mb, int* oa, int* ob) {
    CHECK(nseq == 2 && ma >= 1 && mb >= 1 && ma <= MR && mb <= MR, "verify2 %d + %d rows", ma, mb);
    CHECK(eseq[cur_seq == 0 ? 1 : 0].pos + (cur_seq == 0 ? mb : ma) <= ctx && pos + (cur_seq == 0 ? ma : mb) <= ctx,
          "context full");
    if (!coord.joinable()) { coord_start(); policy_init(); }
    if (!h_am2) CUDA_CHECK(cudaHostAlloc(&h_am2, sizeof(int) * 4 * MR * 4, cudaHostAllocPortable));
    for (int i = 0; i < ma; i++) h_tok[i] = ra[i];
    for (int i = 0; i < mb; i++) h_tok[ma + i] = rb[i];
    CHECK(!lent, "verify2 with the prefill set active");
    wave_cur.store(ma, std::memory_order_release);
    det_wait();  // review r27 H1: a background re-seed after a prefill has landed
    steps_issued++;
    coord_gate.set(coord_go, (unsigned)steps_issued);  // [glm-idle] wakes a sleeping coordinator
    run_all([&](Worker& w) { w.pair_step(ma, mb); });
    for (int i = 0; i < ma + mb; i++) {
        int best = 0;
        for (int r = 1; r < ngpu; r++)
            if (((float*)h_am2)[(r * 2 * MR + i) * 2] > ((float*)h_am2)[(best * 2 * MR + i) * 2]) best = r;
        const int t = h_am2[(best * 2 * MR + i) * 2 + 1] + W[best]->p.v0;
        if (i < ma) oa[i] = t; else ob[i - ma] = t;
    }
}
void Engine::spec_step2(int* outa, int* na, int* outb, int* nb) {
    int rows[2][MR], m[2], o[2][MR], pos0[2];
    for (int s = 0; s < 2; s++) {
        bind_seq(s);
        m[s] = 1 + sp_kcur;
        rows[s][0] = sp_t;
        for (int j = 0; j < sp_kcur; j++) rows[s][1 + j] = sp_d[j];
        pos0[s] = pos;
    }
    bind_seq(0);
    const auto tv = std::chrono::steady_clock::now();
    verify2(rows[0], m[0], rows[1], m[1], o[0], o[1]);
    st_ver_us += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - tv).count();
    for (int s = 0; s < 2; s++) {
        bind_seq(s);
        int a = 1;
        while (a < m[s] && o[s][a - 1] == rows[s][a]) a++;
        commit(a);
        st_steps++;
        st_rows += m[s];
        st_acc += a;
        for (int j = 0; j + 1 < a; j++) st_dacc[j]++;
        sp_hist.insert(sp_hist.end(), rows[s], rows[s] + a);
        int* out = s ? outb : outa;
        for (int j = 0; j < a; j++) out[j] = o[s][j];
        *(s ? nb : na) = a;
        sp_t = o[s][a - 1];
        if (pos + 1 + sp_k < ctx) spec_draft(a, o[s], pos0[s], 1);
        else sp_kcur = 0;
    }
    bind_seq(0);
}
// two greedy generations at once (c = 2): n tokens each at most; got[2] = tokens produced
int Engine::generate2(const int* pa, int ta, const int* pb, int tb, int n, int k, int* outa, int* outb, int* got) {
    CHECK(nseq == 2, "generate2 needs GLM_SEQS=2 at load");
    int* outs[2] = {outa, outb};
    const int* pr[2] = {pa, pb};
    const int tl[2] = {ta, tb};
    bool done[2] = {false, false};
    for (int s = 0; s < 2; s++) {
        bind_seq(s);
        sp_hist.clear();
        pos = 0;
        const int t = spec_start(pr[s], tl[s], k);
        got[s] = 0;
        outs[s][got[s]++] = t;
        done[s] = is_eos(t) || got[s] >= n;
    }
    bind_seq(0);
    const auto td = std::chrono::steady_clock::now();
    int ba[MR], bb[MR], na = 0, nb = 0;
    while (!done[0] || !done[1]) {
        if (!done[0] && !done[1]) spec_step2(ba, &na, bb, &nb);
        else {
            const int s = done[0] ? 1 : 0;
            bind_seq(s);
            const int a = spec_step(s ? bb : ba);
            (s ? nb : na) = a;
            (s ? na : nb) = 0;
            bind_seq(0);
        }
        for (int s = 0; s < 2; s++) {
            const int c = s ? nb : na;
            const int* b = s ? bb : ba;
            for (int j = 0; j < c && !done[s]; j++) {
                outs[s][got[s]++] = b[j];
                if (is_eos(b[j]) || got[s] >= n) done[s] = true;
            }
        }
    }
    st_dec_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - td).count();
    return got[0] + got[1];
}

// m rows (tokens at pos .. pos + m - 1) -> greedy argmax of every row (out[m]). Not committed, and with the KDA pointer
// commit (GLM_KDA_PTR, default) not repeatable: the rows overwrite the snapshot bank the next verify starts from, so
// every verify must be followed by commit(a >= 1) (or the fused commit of spec_step) before the next verify / prefill
void Engine::verify(const int* toks, int m, int* outm) {
    CHECK(m >= 1 && m <= MR && pos + m <= ctx, "verify %d rows at %d", m, pos);
    sp_undo = false;  // [glm-rel-stops] the verify overwrites the per-row states a trim needs
    CHECK(!ver_pending, "verify: the previous verify was not committed (KDA pointer mode)");  // r12 (review C4)
    bg_flush();
    if (!coord.joinable()) {
        coord_start();
        policy_init();
    }
    for (int i = 0; i < m; i++) h_tok[i] = toks[i];
    CHECK(W[0]->mx == 2 * MR && !lent, "verify with the prefill set active");
    mla_need(pos + m);  // round 26: a step that reaches the next MLA page takes it first (every 4,096 positions)
    wave_cur.store(wave && m >= 2 ? std::min(wave_a, m - 1) : 0, std::memory_order_release);
    det_wait();
    det_dirty = true;  // round 17: admissions and counts move during the step
    steps_issued++;
    coord_gate.set(coord_go, (unsigned)steps_issued);  // [glm-idle] wakes a sleeping coordinator
    if (bg_bound && bg_sync) run_all([&](Worker& w) { CUDA_CHECK(cudaStreamSynchronize(w.bst)); });  // debug
    if (hts) hts[NL * 8 + 0] = rt_ns();
    run_all([&](Worker& w) { w.step(m); });
    ver_pending = kda_ptr;
    if (dbg_slotchk) {  // debug: GPU slot tables vs the host's slot_of (deferred entries of this step still pending)
        std::vector<int> pend(slot_of.size(), 0);
        for (int j = 0; j < bgq->n; j++) pend[bgq->l[j] * NE + bgq->e[j]] = 1;
        for (auto& wp : W) {
            Worker* w = &*wp;
            std::vector<int> t((size_t)NL * NE);
            CUDA_CHECK(cudaSetDevice(w->dev));
            CUDA_CHECK(cudaMemcpy(t.data(), w->slots_all, t.size() * 4, cudaMemcpyDeviceToHost));
            int bad = 0;
            for (int k = 3 * NE; k < NL * NE; k++) {
                const int want = pend[k] ? -1 : slot_of[k];
                if (t[k] != want) {
                    if (bad < 4) fprintf(stderr, "[glm] slotchk step %llu rank %d: l %d e %d gpu %d host %d (pend %d)\n",
                                         (unsigned long long)st_steps, w->p.rank, k / NE, k % NE, t[k], slot_of[k], pend[k]);
                    bad++;
                }
            }
            if (bad) fprintf(stderr, "[glm] slotchk step %llu rank %d: %d mismatches\n", (unsigned long long)st_steps, w->p.rank, bad);
        }
        CUDA_CHECK(cudaSetDevice(W[0]->dev));
    }
    if (bg_bound) bg_prep();  // r12 (review P1): enqueued after the first MTP graph launch (mtp_pass) or by bg_flush()
    if (dbg_hog[0] > 0 || dbg_hog[2] > 0) bg_due = true;
    for (int s : bg_pl) bg_pend[s] = 0;  // the step's background copies are joined (or queued before the next plans)
    bg_pl.clear();
    if (bg_perl) {  // round 17: queued boundary copies land during the NEXT verify (per-layer waits), so their slots
                    // stay out of the victim sampling until that verify ends; the previous queue's copies have landed
        for (int s : bg_qprev) bg_pend[s] = 0;
        bg_qprev.clear();
        if (bg_due)
            for (int j = 0; j < bg_n; j++) { bg_pend[bg_ql->slot[j]] = 1; bg_qprev.push_back(bg_ql->slot[j]); }
    }
    if (hts) hts[NL * 8 + 1] = rt_ns();
    if (stamps2 && stamp_lvl == 4) {
        if (!stamp_dump) if (const char* sd = getenv("GLM_STAMP_DUMP")) stamp_dump = fopen(sd, "wb");
        if (stamp_dump) {
            fwrite(stamps2, 8, (size_t)4 * (NL + 1) * 16, stamp_dump);
            fflush(stamp_dump);
        }
    } else if (stamps2 && stamp_lvl == 5) {  // round 26: MLA layer phases (all ranks, mean), us summed per step
        if (st2_acc.empty()) st2_acc.assign(16, 0.0);
        static const int seq[] = {2, 3, 4, 5, 6, 7, 8, 12, 13, 9};
        for (int l = 0; l < nl; l++) {
            if (!is_mla(l)) continue;
            for (int i = 1; i < 10; i++) {
                double a = 0;
                for (int r = 0; r < ngpu; r++) {
                    const unsigned long long* q = stamps2 + ((size_t)r * (NL + 1) + l) * 16;
                    a += ((long long)q[seq[i]] - (long long)q[seq[i - 1]]) * 1e-3;
                }
                st2_acc[i] += a / ngpu;
            }
        }
        st2_n++;
    } else if (stamps2) {  // fine split of the KDA attention part (all ranks) and the all-reduce entry skew
        if (st2_acc.empty()) st2_acc.assign(16, 0.0);
        for (int l = 4; l < nl; l++) {
            if (is_mla(l)) continue;
            for (int i = 1; i <= 11; i++) {
                if (i == 9) {  // AR: entry skew = max - min of the ranks' stamp 8; duration on the slowest-entry rank
                    unsigned long long mn = ~0ull, mxv = 0;
                    for (int r = 0; r < ngpu; r++) {
                        const unsigned long long e = stamps2[((size_t)r * (NL + 1) + l) * 16 + 8];
                        mn = std::min(mn, e); mxv = std::max(mxv, e);
                    }
                    st2_acc[12] += (mxv - mn) * 1e-3;
                }
                double a = 0;
                for (int r = 0; r < ngpu; r++) {
                    const unsigned long long* q = stamps2 + ((size_t)r * (NL + 1) + l) * 16;
                    a += (q[i] - q[i - 1]) * 1e-3;
                }
                st2_acc[i] += a / ngpu;
            }
        }
        st2_n++;
    }
    if (stamps) {  // GPU-side split of the step (rank 0): attention part (wait_add(l) -> MoE input of l + 1),
                   // router + plan, MoE phase (plan -> CPU lane result added)
        for (int l = 3; l + 1 < nl; l++) {
            const unsigned long long* a = stamps + l * 16, *b = stamps + (l + 1) * 16;
            st_g_attn += (b[0] - a[2]) * 1e-3;
            st_g_plan += (b[1] - b[0]) * 1e-3;
            st_g_moe += (b[2] - b[1]) * 1e-3;
        }
        if (stamp_dump) {  // raw dump: per step [NL + 1][16] GPU ns, [NL + 1][8] host ns, rows
            fwrite(stamps, 8, (NL + 1) * 16, stamp_dump);
            fwrite(hts, 8, (NL + 1) * 8, stamp_dump);
            long long mm = m;
            fwrite(&mm, 8, 1, stamp_dump);
            fflush(stamp_dump);
        }
        if (stamp_lvl == 3) {  // detailed per-layer timeline, layers 4..nl-2 (MoE), us summed over the layers
            if (st3.empty()) st3.assign(34, 0.0);
            auto d = [](unsigned long long x, unsigned long long y) { return ((double)x - (double)y) * 1e-3; };
            for (int l = 4; l + 1 < nl; l++) {
                const unsigned long long* a = stamps + l * 16, *b = stamps + (l + 1) * 16;
                const long long* h = hts + l * 8, *hn = hts + (l + 1) * 8;
                const int o = is_mla(l) ? 16 : 0;  // KDA / MLA layers apart
                st3[o + 0] += d(a[7], a[6]);   // attention incl. its all-reduce
                st3[o + 1] += d(a[0], a[7]);   // boundary to the MoE block (merge + mHC)
                st3[o + 2] += d(a[1], a[0]);   // router + route + plan (request published)
                st3[o + 3] += d(a[3], a[1]);   // shared + hot experts
                st3[o + 4] += d(a[4], a[3]);   // admission copies wait
                st3[o + 5] += d(a[5], a[4]);   // admitted experts
                st3[o + 6] += d(a[2], a[5]);   // wait for the CPU lane (+ add)
                st3[o + 7] += d(a[8], a[2]);   // MoE all-reduce
                st3[o + 8] += d(b[6], a[8]);   // boundary to the next layer's attention
                st3[o + 9] += d(b[1], a[2]);   // GPU chain: lane added (l) -> request (l + 1)
                st3[o + 10] += d(h[0], a[1]);  // GPU request store -> host sees it (clock offset included)
                st3[o + 11] += (double)(h[1] - h[0]) * 1e-3;  // host: admission decision
                st3[o + 12] += (double)(h[2] - h[1]) * 1e-3;  // host: lane run (incl. prefetch stop)
                st3[o + 13] += d(a[2], h[2]);  // host publish -> GPU added (clock offset included)
                st3[o + 14] += (double)(hn[0] - h[2]) * 1e-3;  // host-measured: lane done (l) -> request (l + 1)
                st3[o + 15] += 1;
                if (lane_defer == 1) st3[32 + (o ? 1 : 0)] += d(b[15], b[14]);  // round 15: GPU wait for layer l's lane rows at l + 1
            }
        }
        st_g_n++;
    }
    if (samp_T > 0) {   // rows' distributions via row_dist (spec_step)
        for (int i = 0; i < m; i++) outm[i] = -1;
        return;
    }
    for (int i = 0; i < m; i++) {
        int best = 0;
        for (int r = 1; r < ngpu; r++)
            if (((float*)h_am)[(r * MR + i) * 2] > ((float*)h_am)[(best * MR + i) * 2]) best = r;
        outm[i] = h_am[(best * MR + i) * 2 + 1] + W[best]->p.v0;
    }
}
// r12 (review P1): the host half of the boundary copies (snapshot of the queue by value, flags) runs right after the
// verify; the per-card enqueue (DMA + untile per entry, ~6 API calls each) runs after the first MTP graph is launched
// (mtp_pass), so the GPU no longer idles while the host issues it. bg_flush() issues it at every other entry point.
void Engine::bg_prep() {
    const int n = bgq->n;
    if (!n) return;
    if (!bg_ql) bg_ql = new BgList;
    int ord[BgQ::CAP];
    for (int j = 0; j < n; j++) ord[j] = j;
    if (bg_perl) std::stable_sort(ord, ord + n, [&](int a, int b) { return bgq->l[a] < bgq->l[b]; });  // round 17
    for (int i = 0; i < n; i++) {
        const int j = ord[i];
        bg_ql->l[i] = (short)bgq->l[j]; bg_ql->e[i] = (short)bgq->e[j]; bg_ql->slot[i] = bgq->slot[j];
    }
    if (bg_perl) {  // plan(l) of the next verify waits for the copies of layers <= l
        bg_cum0 = bg_cum;
        int c = 0;
        for (int l = 0; l <= NL; l++) {
            while (c < n && bg_ql->l[c] <= l) c++;
            bg_need[l] = bg_cum + c;
        }
        bg_cum += n;
    }
    for (int r = 0; r < ngpu; r++) bg_flag[r] = bg_flag[4 + r] = 1;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    bg_n = n;
    bg_due = true;
    st_bgq += n;
    bgq->n = 0;
}
void Engine::bg_enqueue(Worker& w) {
    const int n = bg_n;
    if (n) {
        const BgList& ql = *bg_ql;
        if (bg_dma) {  // copy engine into the landing ring + untile (no long-running SM blocks next to the MTP pass)
            for (int j = 0; j < n; j++) {
                const char* base = hx_layer[ql.l[j]] + (size_t)ql.e[j] * hxl.stride;  // review S2: from the snapshot
                const SliceL& hs = hxl.lay(base, w.p.rank);
                const int k = j % Worker::NLAND;
                CUDA_CHECK(cudaStreamWaitEvent(w.dmst, w.ev_lfree[k], 0));
                CUDA_CHECK(cudaMemcpyAsync(w.land[k], base + hxl.off[w.p.rank], hs.bytes, cudaMemcpyHostToDevice, w.dmst));
                CUDA_CHECK(cudaEventRecord(w.ev_land[k], w.dmst));
                CUDA_CHECK(cudaStreamWaitEvent(w.bst, w.ev_land[k], 0));
                untile(w.land[k], w.slab + (size_t)ql.slot[j] * w.sl.bytes, w.sl, 64, w.bst, &hs);
                CUDA_CHECK(cudaEventRecord(w.ev_lfree[k], w.bst));
                if (bg_perl) k_bgq_one<<<1, 1, 0, w.bst>>>(ql.l[j] * NE + ql.e[j], ql.slot[j], w.slots_all, w.d_bgdone, bg_cum0 + j + 1);
            }
        } else
            k_bgq<<<dim3(n, bg_bound_blk), 256, 0, w.bst>>>(ql, n, d_hxl, hxl.stride, hxl.off[w.p.rank], w.slab, w.sl,
                                                           hxl.sl[w.p.rank], hxl.sl3[w.p.rank], hxl.mixed ? hxl.flag_off : 0);
        if (first_moe <= -2) {  // debug: copies done -> flag[4 + rank], then a 1 ms gap before the slot table update
            k_bgq_fin<<<1, 32, 0, w.bst>>>(ql, 0, w.slots_all, bg_flag + 4 + w.p.rank);
            k_spin<<<1, 32, 0, w.bst>>>(1000000ull);
        }
        // review r17 L1: under GLM_BG_PERL every entry was written by its k_bgq_one; a second write here could restore an
        // entry the next verify already evicted (nothing waits for this kernel any more), so it only clears the flag
        k_bgq_fin<<<1, 32, 0, w.bst>>>(ql, bg_perl ? 0 : n, w.slots_all, bg_flag + w.p.rank);
    }
    if (dbg_hog[0] > 0) k_spin<<<dbg_hog[0], 256, 0, w.bst>>>((unsigned long long)dbg_hog[1] * 1000);
    for (int j = 0; j < dbg_hog[2]; j++) {  // PCIe hog: DMA into the landing ring, nothing consumes it. r12 (review C5):
        const int k = j % Worker::NLAND;    // waits for the ring block's last untile, so no queued slice is overwritten
        CUDA_CHECK(cudaStreamWaitEvent(w.dmst, w.ev_lfree[k], 0));
        CUDA_CHECK(cudaMemcpyAsync(w.land[k], hx_layer[3] + (size_t)j * hxl.stride + hxl.off[w.p.rank],
                                   hxl.sl[w.p.rank].bytes, cudaMemcpyHostToDevice, w.dmst));
    }
}
void Engine::bg_flush() {
    if (!bg_due) return;
    run_all([&](Worker& w) { bg_enqueue(w); });
    bg_due = false;
    bg_n = 0;
}
void Engine::kda_mat() {
    run_all([&](Worker& w) {
        if (w.nkda && w.d_acc) {
            kda_materialize(w.d_kS, w.d_ksnap, w.nkda, w.p.nh() * KD * KD, w.d_acc, w.st);
            CUDA_CHECK(cudaStreamSynchronize(w.st));
        }
    });
}
void Engine::commit(int a) {
    CHECK(a >= 1, "commit(%d): at least the verified row", a);  // r12 (review C4): commit(0) would read a stale state
    bg_flush();
    ver_pending = false;
    h_acc[0] = a;
    run_all([&](Worker& w) { w.commit(); });
    pos += a;
}
int Engine::decode(int tok) {
    int o;
    verify(&tok, 1, &o);
    commit(1);
    return o;
}

// MTP pass over m rows: h rows from src (device, per worker: hfin rows, mhn last row, or mh already set), tokens,
// position of row 0 -> argmax of the last row
static int mtp_pass(Engine* E, int m, const int* toks, int pos0, int src, int srow = 0, float* conf = nullptr) {
    const bool bg = E->bg_due;  // r12: the step's boundary copies are enqueued right after this graph's launch
    for (int i = 0; i < m; i++) E->h_mtok[i] = toks[i];
    E->h_mpos[0] = pos0;
    E->run_all([&](Worker& w) {
        if (src == 1) CUDA_CHECK(cudaMemcpyAsync(w.mh, w.hfin, (size_t)m * H * 4, cudaMemcpyDeviceToDevice, w.st));
        if (src == 2) CUDA_CHECK(cudaMemcpyAsync(w.mh, (E->chain_raw ? w.mx_ : w.mhn) + (size_t)srow * H, (size_t)H * 4,
                                                 cudaMemcpyDeviceToDevice, w.st));
        w.mtp(m, bg);
    });
    E->bg_due = false;
    if (bg) E->bg_n = 0;
    int best = 0;
    const int i = m - 1;  // the last row's results
    for (int r = 1; r < E->ngpu; r++)
        if (((float*)E->h_mam)[(r * MR + i) * 2] > ((float*)E->h_mam)[(best * MR + i) * 2]) best = r;
    if (conf) {  // MTP softmax probability of the drafted token
        const double M = ((float*)E->h_mam)[(best * MR + i) * 2];
        double Z = 0;
        for (int r = 0; r < E->ngpu; r++) Z += E->h_mse[r * MR + i] * std::exp(((float*)E->h_mam)[(r * MR + i) * 2] - M);
        *conf = (float)(1.0 / std::max(Z, 1.0));
    }
    const Worker& wb = *E->W[best];
    const int ix = E->h_mam[(best * MR + i) * 2 + 1];
    return wb.lm_d.N ? wb.h_dmap[ix] : ix + wb.p.v0;
}


// Speculative decoding state machine (greedy, MTP chain drafts): spec_start = prefix reuse + prefill + first drafts,
// spec_step = verify [t, d1..dk] -> accept a, commit, MTP catch-up over the accepted rows (cache rows + draft 1), chain
// drafts 2..k from the MTP's own output. generate() and the server's C API (qe_start3 / qe_spec_step) use it.
static inline float h_i2f(int v) { float f; memcpy(&f, &v, 4); return f; }
static inline int h_f2i(float f) { int v; memcpy(&v, &f, 4); return v; }
// round 19 [glm-mtp-dev]: the chain in one graph per card; same drafts, confidences and gate as the passes below
static void chain_run(Engine* E, int a, const int* toks, int pos0, int src) {
    const int k = E->sp_k;
    const bool bg = E->bg_due;
    for (int i = 0; i < a; i++) E->h_mtok[i] = toks[i];
    E->h_mpos[0] = pos0;
    for (int j = 1; j < k; j++) E->h_mpos[j] = pos0 + a - 1 + j;
    const int cm = E->commit_in_mtp ? 1 : 0;
    E->run_all([&](Worker& w) {
        if (src == 1) CUDA_CHECK(cudaMemcpyAsync(w.mh, w.hfin, (size_t)a * H * 4, cudaMemcpyDeviceToDevice, w.st));
        run_graph(w.gchain[cm][k - 2][a - 1], w.st, [&] { w.chain_body(a, k); }, true, false);
        if (bg) E->bg_enqueue(w);
        CUDA_CHECK(cudaStreamSynchronize(w.st));
    });
    E->bg_due = false;
    if (bg) E->bg_n = 0;
    E->commit_in_mtp = false;
    const int* r = E->h_chres;
    for (int j = 0; j < k; j++) { E->sp_d[j] = r[j]; E->sp_c[j] = h_i2f(r[MR + j]); }
    E->sp_kcur = r[2 * MR];
    if (E->chain_chk) {  // the host pick (mtp_pass / spec_draft) from the exchanged values of each pass that ran
        const int ng = E->ngpu;
        double q = 0;
        int kc = 0;
        for (int j = 0; j < k && (j == 0 || kc == j); j++) {
            const float* g = (const float*)(r + (size_t)ng * 64 + j * 3 * ng);
            int best = 0;
            for (int x = 1; x < ng; x++) if (g[x * 3] > g[best * 3]) best = x;
            const double M = g[best * 3];
            double Z = 0;
            for (int x = 0; x < ng; x++) Z += g[x * 3 + 2] * std::exp(g[x * 3] - M);
            const float c = (float)(1.0 / std::max(Z, 1.0));
            if (j == 0) { q = c; kc = E->conf_tau > 0 && q < E->conf_tau ? 0 : 1; }
            else { q *= c; if (!(E->conf_tau > 0 && q < E->conf_tau)) kc = j + 1; }
            bool ok = (int)g[best * 3 + 1] == E->sp_d[j] && h_f2i(c) == h_f2i(E->sp_c[j]);
            for (int x = 1; x < ng; x++)  // every card picked the same
                ok &= !memcmp(r + (size_t)x * 64, r, (2 * MR + 1) * 4);
            if (!ok && E->st_chain_bad++ < 20)
                fprintf(stderr, "[glm] device chain check: pass %d differs (host %d %.9g, device %d %.9g)\n", j,
                        (int)g[best * 3 + 1], c, E->sp_d[j], E->sp_c[j]);
        }
        if (kc != E->sp_kcur && E->st_chain_bad++ < 20)
            fprintf(stderr, "[glm] device chain check: kc host %d device %d\n", kc, E->sp_kcur);
        E->st_chain_chk++;
    }
}

int Engine::spec_draft(int a, const int* toks, int pos0, int src) {
    sp_kcur = sp_k;
    if (!sp_k) return 0;
    const auto t0 = std::chrono::steady_clock::now();
    if (dev_chain && sp_k >= 2 && src != 2) {
        if (hts) for (int i = 2; i <= 5; i++) hts[NL * 8 + i] = 0;
        chain_run(this, a, toks, pos0, src);
        if (hts) hts[NL * 8 + 2] = hts[NL * 8 + 5] = rt_ns();
        st_mtp_us += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
        return sp_k;
    }
    if (hts) for (int i = 2; i <= 5; i++) hts[NL * 8 + i] = 0;  // round 17 step edge: MTP passes of this step (host ns)
    sp_d[0] = mtp_pass(this, a, toks, pos0, src, 0, sp_c);
    if (hts) hts[NL * 8 + 2] = rt_ns();
    commit_in_mtp = false;  // catch-up: MTP cache rows of the accepted positions + draft 1
    // confidence gate (GLM_CONF_TAU): keep drafting while the product of the drafts' MTP probabilities stays >= tau
    // (each verify row costs ~8 ms of CPU-lane bytes); with tau = 0 the chain is the fixed k
    double q = sp_c[0];
    int kc = conf_tau > 0 && q < conf_tau ? 0 : 1;
    for (int j = 1; j < sp_k && kc == j; j++) {
        const int tk = sp_d[j - 1];
        sp_d[j] = mtp_pass(this, 1, &tk, pos0 + a - 1 + j, 2, j == 1 ? a - 1 : 0, sp_c + j);  // chain from the last row's output
        if (hts) hts[NL * 8 + 2 + j] = rt_ns();
        q *= sp_c[j];
        if (!(conf_tau > 0 && q < conf_tau)) kc = j + 1;
    }
    sp_kcur = kc;
    if (hts) hts[NL * 8 + 5] = rt_ns();
    st_mtp_us += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
    return sp_k;
}

int Engine::spec_start(const int* ids, int n, int k) {
    if (mtp_off) k = 0;
    CHECK(mtp || k == 0, "spec_start: no MTP layer");
    if (!coord.joinable()) {
        coord_start();
        policy_init();
    }
    w8a8 = env_int("GLM_W8A8", 1) != 0;
    pf_max = env_int("GLM_PF_MAX", pf_max);
    prefetch = env_int("GLM_PREFETCH", 1) != 0;
    sp_k = std::min(k, MR - 1);
    // prefix reuse: the cache holds sp_hist (tokens at positions 0..pos-1); a prompt that extends it continues there,
    // else (round 18) from the prefix snapshot with the longest prefix it shares (kv_snap.cu)
    sp_undo = false;
    const bool want_lout = samp_T > 0 || (bool)sp_first;  // [glm-rel-mask] a constrained start reads them too
    if (want_lout) sp_lout.assign(VOCAB, 0.f);
    pf_aborted = false;
    sp_reused = ck_prefill(ids, n, want_lout ? sp_lout.data() : nullptr);
    sp_hint = 0;
    if (pf_aborted) return -1;  // [glm-rel-pfgate] cancelled mid-prompt: cache = the whole windows done (sp_hist)
    sp_t = last_tok;
    if (sp_first) {     // [glm-rel-mask] the server's mask (and the slot's sampling) picks the first token
        const int t = sp_first(sp_lout.data());
        if (t >= 0) sp_t = t;
    } else if (samp_T > 0) {   // first token: exact over the full vocabulary of the last prompt row
        std::vector<int> tk;
        std::vector<double> pp;
        full_dist(sp_lout.data(), tk, pp);
        sp_t = sample_from(tk, pp, -1);
    }
    sp_last_a = 0;  // (the prompt end has its own snapshot)
    spec_draft(1, &sp_t, n - 1, 0);  // mh row 0 = hidden of the last prompt row (set by the prefill)
    return sp_t;
}

int Engine::spec_step(int* outv) {
    StepPin pin_(this);
    // review r25 M1: rows past the reply's limit are not verified at all (fewer CPU-lane rows at the end and while a
    // thinking budget holds the limit at 1)
    const int m = sp_cap > 0 ? std::min(1 + sp_kcur, sp_cap) : 1 + sp_kcur;
    CHECK(pos + m <= ctx, "context full");
    int rows[MR], o[MR];
    rows[0] = sp_t;
    for (int j = 0; j + 1 < m; j++) rows[1 + j] = sp_d[j];
    const int pos0 = pos;
    const auto tv = std::chrono::steady_clock::now();
    verify(rows, m, o);
    const double ver_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - tv).count();
    st_ver_us += ver_us;
    int a = 1;
    if (samp_T > 0) {   // speculative sampling with a point-mass (greedy) drafter
        std::uniform_real_distribution<double> U(0.0, 1.0);
        std::vector<int> tk;
        std::vector<double> pp;
        for (int j = 0; j < m; j++) {
            row_dist(j, tk, pp);
            if (j + 1 < m) {
                const int d = rows[j + 1];
                double pd = 0;
                for (size_t c = 0; c < tk.size(); c++) if (tk[c] == d) pd = pp[c];
                if (U(srng) < pd) { o[j] = d; continue; }
                o[j] = sample_from(tk, pp, d);
                st_samp_rej++;
                a = j + 1;
                break;
            }
            o[j] = sample_from(tk, pp, -1);
            a = m;
        }
    } else {
        while (a < m && o[a - 1] == rows[a]) a++;
    }
    const int a_nat = a;  // review r25 L2: the statistics count the model's acceptance, not the reply-end cut
    // round 25 ([glm-p3-turnend]): the reply ends inside this step (EOS, or the server's limit): rows past it are not
    // accepted, so the cache holds exactly the delivered reply (minus its last token) and the next turn extends it
    if (sp_eos_stop)
        for (int j = 0; j + 1 < a; j++)
            if (is_eos(o[j])) { a = j + 1; break; }
    if (sp_cap > 0 && a > sp_cap) a = sp_cap;
    sp_last_a = a;
    const bool undo = sp_watch && undo_prep();  // [glm-rel-stops] before the commit changes the conv history
    // round 11: the commit runs inside the first MTP pass graph when a draft pass follows (one host round trip less).
    // (review rel L6 tried the fused commit for watched steps too: the stop trim then failed its exactness gate,
    // glm_rel3 merge gate 13:42: reverted; a watched step keeps its own commit)
    if (fuse_commit && !undo && sp_k && pos + a + 1 + sp_k < ctx) {
        h_acc[0] = a;
        pos += a;
        commit_in_mtp = true;
        ver_pending = false;  // committed by the first MTP graph, which spec_draft launches next
    } else commit(a);
    if (conf_log) {
        fprintf(conf_log, "%d %d", m - 1, a_nat - 1);
        for (int j = 0; j < m - 1; j++) fprintf(conf_log, " %.4f", sp_c[j]);
        fprintf(conf_log, " %d %.0f\n", pos0, ver_us);  // round 15: position and verify us of the step
    }
    st_steps++;
    st_rows += m;
    st_acc += a_nat;
    for (int j = 0; j + 1 < a_nat; j++) st_dacc[j]++;
    sp_hist.insert(sp_hist.end(), rows, rows + a);  // the cache now holds these rows
    for (int j = 0; j < a; j++) outv[j] = o[j];
    sp_t = o[a - 1];
    if (pos + 1 + sp_k < ctx) spec_draft(a, o, pos0, 1);
    else sp_kcur = 0;
    sp_undo = undo;
    return a;
}

