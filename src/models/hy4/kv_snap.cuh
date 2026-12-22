// ---------------------------------------------------------------- Hy4-native prompt-end snapshot & archive

static constexpr int N_SWA_LAYERS = 30;
static constexpr int N_DSA_LAYERS = 12;
static constexpr size_t CP_SWA_ELEMS = (size_t)N_SWA_LAYERS * WIN * KVW;
static constexpr size_t CP_TAIL_ELEMS = (size_t)N_DSA_LAYERS * XTAIL_RING * IDIM;
static constexpr size_t CP_RECORD_BYTES = 8 + CP_SWA_ELEMS * 2 + CP_TAIL_ELEMS * 2;

static void capture_cp_tp(Engine* E, int P) {
    if (!E || P < WIN || P > E->pos) return;
    if (!E->cps.empty() && E->cps.back().pos >= P) {
        for (const auto& c : E->cps) if (c.pos == P) return;
        while (!E->cps.empty() && E->cps.back().pos > P) E->cps.pop_back();
    }
    Engine::PrefixCp cp;
    cp.pos = P;
    cp.rope_delta = E->rope_delta;
    try {
        cp.swa.resize(CP_SWA_ELEMS);
        cp.x_tail.resize(CP_TAIL_ELEMS);
    } catch (const std::bad_alloc&) {
        return;
    }
    const int r0 = (P - WIN) & (ARING - 1);
    const int n1 = std::min(WIN, ARING - r0);
    const int n2 = WIN - n1;
    E->pool.run([&](int rank) {
        RankState& c = E->R[rank];
        int swa_idx = 0, dsa_idx = 0;
        for (int l = 0; l < NL; l++) {
            RankLayer& W = c.L[l];
            if (!is_dsa(l)) {
                if (rank == 0) {
                    bf16* dst = cp.swa.data() + (size_t)swa_idx * WIN * KVW;
                    if (n1 > 0) {
                        DCK(cudaMemcpyAsync(dst, W.kvw + (size_t)r0 * KVW,
                                            (size_t)n1 * KVW * 2, cudaMemcpyDeviceToHost, c.st));
                    }
                    if (n2 > 0) {
                        DCK(cudaMemcpyAsync(dst + (size_t)n1 * KVW, W.kvw,
                                            (size_t)n2 * KVW * 2, cudaMemcpyDeviceToHost, c.st));
                    }
                }
                swa_idx++;
            } else {
                if (E->plan.idx_owner[l] == rank && W.x_tail) {
                    DCK(cudaMemcpyAsync(cp.x_tail.data() + (size_t)dsa_idx * XTAIL_RING * IDIM,
                                        W.x_tail, (size_t)XTAIL_RING * IDIM * 2, cudaMemcpyDeviceToHost, c.st));
                }
                dsa_idx++;
            }
        }
        DCK(cudaStreamSynchronize(c.st));
    });
    E->cps.push_back(std::move(cp));
}

static void maybe_capture_cp_decode(Engine* E, int s_before, int pos_after) {
    if (!E || E->cp_step <= 0 || pos_after < E->cp_step) return;
    const int next_cp = ((s_before / E->cp_step) + 1) * E->cp_step;
    if (next_cp <= pos_after && (pos_after - next_cp) <= (ARING - WIN)) {
        capture_cp_tp(E, next_cp);
    }
}

static void pf_warm_cache_tp(Engine* E, int n_tot) {
    if (!E || !E->pf_warm || !E->o.dyn || E->all_vram || E->total_pool_slots <= 0 || E->o.dyn_window < 0) return;
    if (!E->pf_used_pfs_any && !E->pf_used_ws_any && n_tot < 64) return;
    dyn_apply_all(E, true);
    const int ngpu = E->plan.ngpu;
    int r_order[HY4_MAX_GPUS];
    if (ngpu == 4) { r_order[0] = 1; r_order[1] = 3; r_order[2] = 0; r_order[3] = 2; }
    else { for (int r = 0; r < ngpu; r++) r_order[r] = r; }

    const int t = E->dyn_clock;
    const float decay = E->o.dyn_decay;
    int total_warm = 0;
    for (int l = 1; l < NL; l++) {
        DynLayer& D_ = E->dyn[l];
        if (!D_.pend_ops.empty() || D_.n_static >= D_.nslots) continue;
        const uint64_t* pcnt = E->pf_prompt_cnt[l];

        std::vector<int> free_j;
        for (int j = D_.n_static; j < D_.nslots; j++) {
            if (slot_usable_for_cache(E, D_.slot_ids[j]) && D_.dyn_e[j] < 0 && D_.pend_e[j] < 0) free_j.push_back(j);
        }
        std::vector<int> cands;
        cands.reserve(NE);
        for (int e = 0; e < NE; e++) {
            if (D_.h_dslot[e] < 0 && D_.h_cold_idx[e] >= 0 && (pcnt[e] > 0 || D_.score[e] > 0.f))
                cands.push_back(e);
        }
        if (cands.empty()) continue;
        auto sc_e = [&](int e) { return D_.score[e] * powf(decay, (float)(t - D_.score_t[e])); };
        std::sort(cands.begin(), cands.end(), [&](int a, int b) {
            const bool ha = pcnt[a] > 0, hb = pcnt[b] > 0;
            if (ha != hb) return ha > hb;
            if (pcnt[a] != pcnt[b]) return pcnt[a] > pcnt[b];
            const float sa = sc_e(a), sb = sc_e(b);
            return sa != sb ? sa > sb : a < b;
        });

        size_t ci = 0;
        for (int j : free_j) {
            if (ci >= cands.size()) break;
            const int e = cands[ci++];
            D_.pend_e[j] = e;
            D_.pend_ops.push_back({j, D_.slot_ids[j], e, -1});
            total_warm++;
        }
        // Also upgrade up to 8 cold dynamic slots with hot prompt experts (pcnt >= 2) replacing unseen victims
        if (n_tot >= 64 && ci < cands.size()) {
            std::vector<int> victs;
            for (int j = D_.n_static; j < D_.nslots; j++) {
                if (!slot_usable_for_cache(E, D_.slot_ids[j]) || D_.pend_e[j] >= 0) continue;
                const int ve = D_.dyn_e[j];
                if (ve >= 0 && pcnt[ve] == 0) victs.push_back(j);
            }
            std::sort(victs.begin(), victs.end(), [&](int a, int b) {
                const float sa = sc_e(D_.dyn_e[a]), sb = sc_e(D_.dyn_e[b]);
                return sa != sb ? sa < sb : a < b;
            });
            int nsw = 0;
            for (size_t vi = 0; vi < victs.size() && ci < cands.size() && nsw < 8; vi++) {
                const int e = cands[ci++];
                if (pcnt[e] < 2) break;
                const int j = victs[vi];
                const int ve = D_.dyn_e[j];
                D_.pend_e[j] = e;
                D_.pend_ops.push_back({j, D_.slot_ids[j], e, ve});
                nsw++;
                total_warm++;
            }
        }
        if (!D_.pend_ops.empty()) {
            // Evict live victims from h_dslot & d_dslot BEFORE c.cp overwrites their VRAM slots (zero read/write race!)
            bool has_victim = false;
            for (const auto& op : D_.pend_ops) {
                if (op.victim >= 0) {
                    if (D_.h_dslot[op.victim] == op.gslot) D_.h_dslot[op.victim] = -1;
                    D_.dyn_e[op.j] = -1;
                    has_victim = true;
                }
            }
            for (int ri = 0; ri < ngpu; ri++) {
                const int r = r_order[ri];
                RankState& c = E->R[r];
                DCK(cudaSetDevice(c.dev));
                if (has_victim) {
                    int* dslot = c.L[l].d_dslot;
                    for (const auto& op : D_.pend_ops) {
                        if (op.victim >= 0) k_set_i32<<<1, 1, 0, c.st>>>(dslot, op.victim, -1);
                    }
                    DCK(cudaEventRecord(c.ev_adm_cut, c.st));
                    DCK(cudaStreamWaitEvent(c.cp, c.ev_adm_cut, 0));
                }
                uint8_t* pbase = c.dpool;
                const char* hbase = c.L[l].h_arena;
                const size_t slb = c.rp.sl_bytes;
                for (const auto& op : D_.pend_ops) {
                    const int cidx = D_.h_cold_idx[op.e];
                    DCK(cudaMemcpyAsync(pbase + (size_t)op.gslot * slb, hbase + (size_t)cidx * slb, slb,
                                        cudaMemcpyHostToDevice, c.cp));
                }
                DCK(cudaEventRecord(c.ev_adm[l], c.cp));
            }
        }
    }
    DCK(cudaSetDevice(E->R[0].dev));
    // For longer prefills (>= 256 tok), commit immediately (~25-30 ms once) so decode token 1 starts warm!
    if (total_warm > 0 && n_tot >= 256) dyn_apply_all(E, true);
}

static void capture_snap_tp(Engine* E, int P) {
    if (P <= 0 || P > E->pos) return;
    if (E->h_swa_snap.empty()) E->h_swa_snap.resize((size_t)N_SWA_LAYERS * ARING * KVW);
    E->pool.run([&](int rank) {
        RankState& c = E->R[rank];
        int swa_idx = 0;
        for (int l = 0; l < NL; l++) {
            RankLayer& W = c.L[l];
            if (!is_dsa(l)) {
                if (rank == 0) {
                    DCK(cudaMemcpyAsync(E->h_swa_snap.data() + (size_t)swa_idx * ARING * KVW,
                                        W.kvw, (size_t)ARING * KVW * 2, cudaMemcpyDeviceToHost, c.st));
                }
                swa_idx++;
            } else if (E->plan.idx_owner[l] == rank && W.x_tail && W.x_tail_snap) {
                DCK(cudaMemcpyAsync(W.x_tail_snap, W.x_tail, (size_t)XTAIL_RING * IDIM * 2,
                                    cudaMemcpyDeviceToDevice, c.st));
            }
        }
        DCK(cudaStreamSynchronize(c.st));
    });
    E->snap_saved_pos = P;
}

