// ---------------------------------------------------------------- synchronized dynamic LFU + static prior pool

static void record_decode_routes(Engine* E, int R_rows) {
    if (!E || E->route_dump_path.empty() || R_rows <= 0) return;
    const int M = R_rows * TOPK;
    for (int l = 1; l < NL; l++) {
        const int* ids = E->h_dec_rids[l];
        const float* rw = E->h_dec_rw[l];
        for (int i = 0; i < M; i++) {
            if (rw[i] == 0.f) continue;
            const int e = ids[i];
            if (e >= 0 && e < NE) E->route_cnt[l][e]++;
        }
    }
    E->route_toks += (uint64_t)R_rows;
}

static void dyn_apply_all(Engine* E, bool force_sync) {
    if (E->total_pool_slots <= 0 || E->all_vram) return;
    const int ngpu = E->plan.ngpu;
    for (int l = 1; l < NL; l++) {
        DynLayer& D_ = E->dyn[l];
        if (D_.pend_ops.empty()) continue;
        bool ready = true;
        for (int r = 0; r < ngpu; r++) {
            DCK(cudaSetDevice(E->R[r].dev));
            if (force_sync) {
                DCK(cudaEventSynchronize(E->R[r].ev_adm[l]));
            } else {
                cudaError_t q = cudaEventQuery(E->R[r].ev_adm[l]);
                if (q == cudaErrorNotReady) {
                    ready = false;
                    break;
                }
                DCK(q);
            }
        }
        if (!ready) continue;

        for (const auto& op : D_.pend_ops) {
            D_.h_dslot[op.e] = op.gslot;
            D_.dyn_e[op.j] = op.e;
            D_.pend_e[op.j] = -1;
        }
        // Enqueue tiny device slot-table updates on every rank's main stream (victims were already evicted pre-copy)
        for (int r = 0; r < ngpu; r++) {
            RankState& c = E->R[r];
            DCK(cudaSetDevice(c.dev));
            int* dslot = c.L[l].d_dslot;
            for (const auto& op : D_.pend_ops) {
                k_set_i32<<<1, 1, 0, c.st>>>(dslot, op.e, op.gslot);
            }
        }
        D_.pend_ops.clear();
    }
    DCK(cudaSetDevice(E->R[0].dev));
}

static void verify_pool_integrity(Engine* E, const char* tag) {
    static const bool chk_on = getenv("HY4_CHECK_POOL") && atoi(getenv("HY4_CHECK_POOL")) != 0;
    if (!chk_on || !E || E->total_pool_slots <= 0 || E->all_vram) return;
    dyn_apply_all(E, true);
    int errs = 0;
    std::vector<int> gslot_owner(E->max_pool_slots, -1);
    for (int l = 1; l < NL; l++) {
        const DynLayer& D_ = E->dyn[l];
        for (int j = 0; j < D_.nslots; j++) {
            const int gs = D_.slot_ids[j];
            if (gs < 0 || gs >= E->max_pool_slots) {
                logf_("POOL_CHK [%s] l=%d j=%d bad gs=%d\n", tag, l, j, gs);
                errs++;
            } else if (gslot_owner[gs] >= 0) {
                logf_("POOL_CHK [%s] duplicate gs=%d owned by l=%d and l=%d\n", tag, gs, gslot_owner[gs], l);
                errs++;
            } else {
                gslot_owner[gs] = l;
            }
            const int e = D_.dyn_e[j];
            if (e >= 0) {
                if (D_.h_dslot[e] != gs) {
                    logf_("POOL_CHK [%s] l=%d j=%d dyn_e=%d h_dslot=%d != gs=%d\n", tag, l, j, e, D_.h_dslot[e], gs);
                    errs++;
                }
            }
        }
        for (int e = 0; e < NE; e++) {
            const int gs = D_.h_dslot[e];
            if (gs < 0) continue;
            bool found = false;
            for (int j = 0; j < D_.nslots; j++) {
                if (D_.slot_ids[j] == gs && D_.dyn_e[j] == e) { found = true; break; }
            }
            if (!found) {
                logf_("POOL_CHK [%s] l=%d e=%d h_dslot=%d not in dyn_e!\n", tag, l, e, gs);
                errs++;
            }
        }
    }
    int dslot_mis = 0, byte_mis = 0;
    for (int r = 0; r < E->plan.ngpu; r++) {
        RankState& c = E->R[r];
        DCK(cudaSetDevice(c.dev));
        DCK(cudaStreamSynchronize(c.st));
        DCK(cudaStreamSynchronize(c.cp));
        const size_t slb = c.rp.sl_bytes;
        std::vector<uint8_t> tmp(slb);
        int ds[NE];
        for (int l = 1; l < NL; l++) {
            const DynLayer& D_ = E->dyn[l];
            const RankLayer& W = c.L[l];
            DCK(cudaMemcpy(ds, W.d_dslot, NE * 4, cudaMemcpyDeviceToHost));
            for (int e = 0; e < NE; e++) {
                if (ds[e] != D_.h_dslot[e]) {
                    if (dslot_mis < 10)
                        logf_("POOL_CHK [%s] r=%d l=%d e=%d d_dslot=%d != h_dslot=%d\n",
                              tag, r, l, e, ds[e], D_.h_dslot[e]);
                    dslot_mis++;
                }
            }
            for (int j = D_.n_static; j < D_.nslots; j++) {
                const int e = D_.dyn_e[j];
                if (e < 0) continue;
                const int gs = D_.slot_ids[j];
                const int cidx = D_.h_cold_idx[e];
                if (cidx < 0 || cidx >= D_.ncold) {
                    logf_("POOL_CHK [%s] r=%d l=%d j=%d e=%d bad cidx=%d\n", tag, r, l, j, e, cidx);
                    byte_mis++;
                    continue;
                }
                DCK(cudaMemcpy(tmp.data(), c.dpool + (size_t)gs * slb, slb, cudaMemcpyDeviceToHost));
                if (memcmp(tmp.data(), W.h_arena + (size_t)cidx * slb, slb) != 0) {
                    if (byte_mis < 10) {
                        int matched_e = -1;
                        for (int k = 0; k < D_.ncold; k++) {
                            if (memcmp(tmp.data(), W.h_arena + (size_t)k * slb, slb) == 0) { matched_e = D_.cold_e[k]; break; }
                        }
                        logf_("POOL_CHK [%s] BYTE MISMATCH r=%d l=%d j=%d gs=%d expected e=%d (cidx=%d) actual_match=%d\n",
                              tag, r, l, j, gs, e, cidx, matched_e);
                    }
                    byte_mis++;
                }
            }
        }
    }
    DCK(cudaSetDevice(E->R[0].dev));
    logf_("POOL_CHK [%s] summary: struct_errs=%d dslot_mis=%d byte_mis=%d\n", tag, errs, dslot_mis, byte_mis);
}

// Reclaim borrowed slots in global range [lo .. hi) on host (caller updates device d_dslot).
static bool evict_slot_range_host(Engine* E, int lo, int hi, bool evicted_layer[NL]) {
    for (int l = 0; l < NL; l++) evicted_layer[l] = false;
    if (E->total_pool_slots <= 0 || E->all_vram || lo >= hi) return false;
    dyn_apply_all(E, true);
    bool any = false;
    for (int l = 1; l < NL; l++) {
        DynLayer& D_ = E->dyn[l];
        for (int j = D_.base_slots; j < D_.nslots; j++) {
            const int gs = D_.slot_ids[j];
            if (gs < lo || gs >= hi) continue;
            const int ve = D_.dyn_e[j];
            if (ve >= 0) {
                if (D_.h_dslot[ve] == gs) D_.h_dslot[ve] = -1;
                D_.dyn_e[j] = -1;
                evicted_layer[l] = true;
                any = true;
            }
            D_.pend_e[j] = -1;
        }
    }
    return any;
}

static void evict_slot_range(Engine* E, int lo, int hi, bool sync_streams) {
    bool evicted[NL] = {};
    const bool any = evict_slot_range_host(E, lo, hi, evicted);
    if (!any && !sync_streams) return;
    E->pool.run([&](int rank) {
        RankState& c = E->R[rank];
        if (any) {
            for (int l = 1; l < NL; l++) {
                if (evicted[l]) k_evict_range<<<1, NE, 0, c.st>>>(c.L[l].d_dslot, lo, hi);
            }
        }
        if (sync_streams) DCK(cudaStreamSynchronize(c.st));
    });
}

// Borrow prefill workspace slab (either from [pf_ws_slot0..pf_ws_slot1) in c.dpool, or permanent c.pf_ws_perm).
static void pf_ws_borrow(Engine* E) {
    if (E->pf_ws_borrowed) return;
    const bool from_pool = (E->pf_ws_slot1 > E->pf_ws_slot0) && !E->all_vram;
    if (from_pool) {
        evict_slot_range(E, E->pf_ws_slot0, E->pf_ws_slot1, /*sync_streams=*/false);
        E->pf_used_ws_any = true;
    }
    E->pool.run([&](int rank) {
        RankState& c = E->R[rank];
        char* base = from_pool ? reinterpret_cast<char*>(c.dpool + (size_t)E->pf_ws_slot0 * c.rp.sl_bytes)
                               : c.pf_ws_perm;
        DCHECK(base != nullptr, "pf_ws_borrow: null prefill workspace base on rank %d", rank);
        bind_ws_slab(E, c, base, E->o.chunk, /*prefill=*/true);
        k_fill_f32<<<cdiv(E->o.chunk, 256), 256, 0, c.st>>>(c.ones, 1.f, (size_t)E->o.chunk);
        for (int i = 0; i < NST; i++) DCK(cudaEventRecord(c.st_free[i], c.st));
    });
    E->pf_ws_borrowed = true;
}

static void pf_ws_release(Engine* E) {
    if (!E->pf_ws_borrowed) return;
    E->pool.run([&](int rank) {
        RankState& c = E->R[rank];
        DCK(cudaStreamSynchronize(c.st));
        bind_ws_slab(E, c, c.dec_ws_slab, MAXR, /*prefill=*/false);
    });
    E->pf_ws_borrowed = false;
}

struct PrefillWsGuard {
    Engine* E;
    explicit PrefillWsGuard(Engine* e) : E(e) {}
    ~PrefillWsGuard() { pf_ws_release(E); }
};

// Grow lazy CUDA VMM backing for W.x_ik to cover positions [0..need_pos), shrinking c.dpool_vmm tail 1:1 if needed.
static void ensure_x_ik_capacity(Engine* E, int need_pos) {
    if (!E->xik_vmm_on || need_pos <= 0) return;
    const int capped = std::min(need_pos, E->o.maxctx);
    const size_t need_groups = (size_t)(capped + ICR - 1) / ICR;
    const size_t target_b = std::min(E->x_ik_cap_bytes,
                                     std::max(E->x_ik_base_bytes, vmm_up(need_groups * IDIM * 2, E->vmm_gran)));
    if (target_b <= E->x_ik_mapped_bytes) return;

    const size_t delta_b = target_b - E->x_ik_mapped_bytes;
    const int ngpu = E->plan.ngpu;
    if (E->dpool_vmm_on) {
        int new_active = E->active_pool_slots;
        for (int r = 0; r < ngpu; r++) {
            const RankState& cr = E->R[r];
            const size_t shrink_b = (size_t)cr.owned_dsa_n * delta_b;
            const size_t rem_b = (cr.dpool_vmm.mapped > shrink_b) ? (cr.dpool_vmm.mapped - shrink_b) : 0;
            new_active = std::min(new_active, (int)(rem_b / cr.rp.sl_bytes));
        }
        DCHECK(new_active >= E->min_pool_slots_1m,
               "ensure_x_ik_capacity: new_active %d < min_pool_slots_1m %d", new_active, E->min_pool_slots_1m);
        if (new_active < E->active_pool_slots) {
            evict_slot_range(E, new_active, E->active_pool_slots, /*sync_streams=*/true);
            E->active_pool_slots = new_active;
        } else {
            E->pool.run([&](int rank) { DCK(cudaStreamSynchronize(E->R[rank].st)); });
        }
        E->pool.run([&](int rank) {
            RankState& c = E->R[rank];
            size_t rem = (size_t)c.owned_dsa_n * delta_b;
            while (rem > 0) {
                DCHECK(!c.dpool_vmm.hsz.empty() && c.dpool_vmm.hsz.back() <= rem,
                       "ensure_x_ik_capacity: dpool VMM chunk mismatch rank %d rem=%zu", rank, rem);
                rem -= c.dpool_vmm.hsz.back();
                vr_shrink_last(c.dpool_vmm);
            }
        });
    }

    E->pool.run([&](int rank) {
        RankState& c = E->R[rank];
        for (int l = 0; l < NL; l++) {
            if (!is_dsa(l) || E->plan.idx_owner[l] != rank) continue;
            RankLayer& W = c.L[l];
            while (W.x_ik_vmm.mapped < target_b) {
                const size_t step = std::min(E->vmm_gran, target_b - W.x_ik_vmm.mapped);
                vr_grow(W.x_ik_vmm, step, c.st);
            }
        }
        DCK(cudaStreamSynchronize(c.st));
    });
    E->x_ik_mapped_bytes = target_b;
    E->x_ik_mapped_groups = (int)(target_b / ((size_t)IDIM * 2));
    logf_("hy4-tp: x_ik VMM grew -> %dK ctx (%.0f/%.0f MiB/layer, pool %d/%d slots active)\n",
          (E->x_ik_mapped_groups * ICR) / 1024, target_b / 1048576.0, E->x_ik_cap_bytes / 1048576.0,
          E->active_pool_slots, E->max_pool_slots);
}

// Reclaim W.x_ik VMM pages above base on reset() and return the physical VRAM to c.dpool_vmm tail.
static void shrink_x_ik_to_base(Engine* E) {
    if (!E->xik_vmm_on || E->x_ik_mapped_bytes <= E->x_ik_base_bytes) return;
    E->pool.run([&](int rank) {
        RankState& c = E->R[rank];
        DCK(cudaStreamSynchronize(c.st));
        for (int l = 0; l < NL; l++) {
            if (!is_dsa(l) || E->plan.idx_owner[l] != rank) continue;
            RankLayer& W = c.L[l];
            while (W.x_ik_vmm.mapped > E->x_ik_base_bytes) vr_shrink_last(W.x_ik_vmm);
        }
        if (E->dpool_vmm_on) {
            while (c.dpool_vmm.mapped < c.dpool_vmm.reserved) {
                const size_t step = std::min(E->vmm_gran, c.dpool_vmm.reserved - c.dpool_vmm.mapped);
                vr_grow(c.dpool_vmm, step, nullptr);
            }
        }
    });
    E->x_ik_mapped_bytes = E->x_ik_base_bytes;
    E->x_ik_mapped_groups = (int)(E->x_ik_base_bytes / ((size_t)IDIM * 2));
    if (E->dpool_vmm_on) E->active_pool_slots = E->max_pool_slots;
}

// Whole-layer coalesced async H2D of all non-resident cold experts of layer `l` into pfs_ring[l & 1] on `c.cp`.
static void pfs_copy_layer(Engine* E, int rank, int l) {
    if (l < 1 || l >= NL || E->pfs_cap <= 0 || E->all_vram) return;
    RankState& c = E->R[rank];
    const RankLayer& W = c.L[l];
    const DynLayer& D_ro = E->dyn[l];
    const int buf = l & 1;
    int* map = c.pfs_map[buf];
    for (int e = 0; e < NE; e++) map[e] = -1;
    DCK(cudaStreamWaitEvent(c.cp, c.pfs_free[buf], 0));
    if (D_ro.ncold > 0 && W.h_arena) {
        uint8_t* const dst_base = c.pfs_buf(buf, E->base_slots_total, E->pfs_cap);
        const char* const src_base = W.h_arena;
        const size_t slb = c.rp.sl_bytes;
        int dst = 0;
        int run_src = -1, run_dst = -1, run_len = 0;
        auto flush_run = [&]() {
            if (run_len > 0) {
                DCK(cudaMemcpyAsync(dst_base + (size_t)run_dst * slb,
                                    src_base + (size_t)run_src * slb,
                                    (size_t)run_len * slb, cudaMemcpyHostToDevice, c.cp));
                run_len = 0;
            }
        };
        for (int cidx = 0; cidx < D_ro.ncold && dst < E->pfs_cap; cidx++) {
            const int e = D_ro.cold_e[cidx];
            if (D_ro.h_dslot[e] >= 0) {
                flush_run();
                continue;
            }
            map[e] = dst;
            if (run_len == 0) {
                run_src = cidx;
                run_dst = dst;
                run_len = 1;
            } else if (cidx == run_src + run_len && dst == run_dst + run_len) {
                run_len++;
            } else {
                flush_run();
                run_src = cidx;
                run_dst = dst;
                run_len = 1;
            }
            dst++;
        }
        flush_run();
        c.pfs_used[buf] = dst;
    } else {
        c.pfs_used[buf] = 0;
    }
    DCK(cudaEventRecord(c.pfs_rdy[buf], c.cp));
}

// On-demand coalesced async H2D of only the routed cold experts in E->pf_order (used for small prefill chunks MAXR < n < pfs_min_n).
static void pfs_copy_ondemand(Engine* E, int rank, int l) {
    RankState& c = E->R[rank];
    const RankLayer& W = c.L[l];
    const DynLayer& D_ro = E->dyn[l];
    const int buf = l & 1;
    int* map = c.pfs_map[buf];
    for (int e = 0; e < NE; e++) map[e] = -1;
    DCK(cudaStreamWaitEvent(c.cp, c.pfs_free[buf], 0));
    if (D_ro.ncold > 0 && W.h_arena) {
        uint8_t* const dst_base = c.pfs_buf(buf, E->base_slots_total, E->pfs_cap);
        const char* const src_base = W.h_arena;
        const size_t slb = c.rp.sl_bytes;
        int dst = 0;
        int run_src = -1, run_dst = -1, run_len = 0;
        auto flush_run = [&]() {
            if (run_len > 0) {
                DCK(cudaMemcpyAsync(dst_base + (size_t)run_dst * slb,
                                    src_base + (size_t)run_src * slb,
                                    (size_t)run_len * slb, cudaMemcpyHostToDevice, c.cp));
                run_len = 0;
            }
        };
        for (int e : E->pf_order) {
            if (dst >= E->pfs_cap) break;
            if (D_ro.h_dslot[e] >= 0) continue;
            const int cidx = D_ro.h_cold_idx[e];
            if (cidx < 0) continue;
            map[e] = dst;
            if (run_len == 0) {
                run_src = cidx;
                run_dst = dst;
                run_len = 1;
            } else if (cidx == run_src + run_len && dst == run_dst + run_len) {
                run_len++;
            } else {
                flush_run();
                run_src = cidx;
                run_dst = dst;
                run_len = 1;
            }
            dst++;
        }
        flush_run();
        c.pfs_used[buf] = dst;
    } else {
        c.pfs_used[buf] = 0;
    }
    DCK(cudaEventRecord(c.pfs_rdy[buf], c.cp));
}

static void dyn_update_decode(Engine* E, int R_rows, StepTimes* tm) {
    if (E->total_pool_slots <= 0 || E->all_vram || !E->o.dyn) return;
    E->dyn_clock += R_rows;
    const int t = E->dyn_clock;
    const int ngpu = E->plan.ngpu;
    const float decay = E->o.dyn_decay;
    const int win = E->o.dyn_window;
    const float margin = E->o.dyn_margin;
    const int M = R_rows * TOPK;
    const bool dual = E->dual_ema;
    constexpr float DF_FAST = 0.85f, DF_SLOW = 0.96f, WS_SLOW = 0.45f;
    const int step_cap = E->bg_bound ? E->admit_step_cap : (NL * 2);
    int step_admits = 0;

    // Staggered NBIO-2-first rank order for TP=4: start shared-NBIO odd ranks (1, 3) before (0, 2)
    int r_order[HY4_MAX_GPUS];
    if (E->bg_bound && ngpu == 4) {
        r_order[0] = 1; r_order[1] = 3; r_order[2] = 0; r_order[3] = 2;
    } else {
        for (int r = 0; r < ngpu; r++) r_order[r] = r;
    }

    for (int l = 1; l < NL; l++) {
        DynLayer& D_ = E->dyn[l];
        const int* ids = E->h_dec_rids[l];
        const float* rw = E->h_dec_rw[l];

        // Count occurrences per expert in this pass (multi-row reuse weighting for DualEMA!)
        int e_cnt[MAXR * TOPK];
        int e_uniq[MAXR * TOPK];
        int n_u = 0;
        for (int i = 0; i < M; i++) {
            if (rw[i] == 0.f) continue;
            const int e = ids[i];
            if (e < 0 || e >= NE) continue;
            const bool res = D_.h_dslot[e] >= 0;
            if (tm) {
                if (res) { tm->nhot++; tm->ndyn++; }
                else { tm->ncold++; }
            }
            int u = -1;
            for (int j = 0; j < n_u; j++) { if (e_uniq[j] == e) { u = j; break; } }
            if (u < 0) { u = n_u++; e_uniq[u] = e; e_cnt[u] = 0; }
            e_cnt[u]++;
        }

        std::vector<int> cands;
        for (int u = 0; u < n_u; u++) {
            const int e = e_uniq[u];
            const int cnt = e_cnt[u];
            const bool res = D_.h_dslot[e] >= 0;
            const float dt = (float)(t - D_.score_t[e]);
            const float inc = dual ? (1.0f + 0.5f * (float)(cnt - 1)) : (float)cnt;
            D_.score[e] = D_.score[e] * powf(decay, dt) + (float)cnt;
            if (dual && !D_.score_fast.empty()) {
                D_.score_fast[e] = D_.score_fast[e] * powf(DF_FAST, dt) + inc;
                D_.score_slow[e] = D_.score_slow[e] * powf(DF_SLOW, dt) + inc;
            }
            D_.score_t[e] = t;
            if (!res && win >= 0) {
                // Multi-row hit (cnt >= 2 in same verify pass) qualifies immediately as a candidate!
                if (cnt >= 2 || (t - D_.miss_t[e] <= win)) cands.push_back(e);
                D_.miss_t[e] = t;
            }
        }
        if (cands.empty() || !D_.pend_ops.empty() || D_.n_static >= D_.nslots || step_admits >= step_cap) continue;

        auto sc_e = [&](int e) -> float {
            const float dt = (float)(t - D_.score_t[e]);
            if (dual && !D_.score_fast.empty()) {
                return (1.f - WS_SLOW) * (D_.score_fast[e] * powf(DF_FAST, dt)) +
                       WS_SLOW * (D_.score_slow[e] * powf(DF_SLOW, dt));
            }
            return D_.score[e] * powf(decay, dt);
        };
        std::sort(cands.begin(), cands.end(), [&](int a, int b) {
            const float sa = sc_e(a), sb = sc_e(b);
            return sa != sb ? sa > sb : a < b;
        });

        for (int e : cands) {
            if (step_admits >= step_cap) break;
            int best_j = -1, victim = -1;
            float best_vscore = 1e30f;
            for (int j = D_.n_static; j < D_.nslots; j++) {
                if (!slot_usable_for_cache(E, D_.slot_ids[j])) continue;
                if (D_.pend_e[j] >= 0) continue;
                const int ve = D_.dyn_e[j];
                if (ve < 0) {
                    best_j = j;
                    victim = -1;
                    break;
                }
                const float vs = sc_e(ve);
                if (vs < best_vscore) {
                    best_vscore = vs;
                    best_j = j;
                    victim = ve;
                }
            }
            if (best_j < 0) break;
            if (victim >= 0 && sc_e(e) <= best_vscore + margin) continue;
            D_.pend_e[best_j] = e;
            D_.pend_ops.push_back({best_j, D_.slot_ids[best_j], e, victim});
            step_admits++;
            if (tm) tm->nadmit++;
            if (D_.pend_ops.size() >= 2) break;
        }

        if (!D_.pend_ops.empty()) {
            // Evict live victims from h_dslot & d_dslot BEFORE c.cp overwrites their VRAM slots, and order c.cp
            // strictly behind c.st via ev_adm_cut so no kernel ever reads a slot while c.cp is writing it.
            bool has_victim = false;
            for (const auto& op : D_.pend_ops) {
                if (op.victim >= 0) {
                    if (D_.h_dslot[op.victim] == op.gslot) D_.h_dslot[op.victim] = -1;
                    D_.dyn_e[op.j] = -1;
                    has_victim = true;
                }
            }
            // Launch synchronized async H2D on every rank's copy stream c.cp (NBIO-2-first stagger)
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
                    DCHECK(cidx >= 0 && cidx < D_.ncold, "dyn_update_decode: bad cidx=%d for e=%d l=%d", cidx, op.e, l);
                    DCK(cudaMemcpyAsync(pbase + (size_t)op.gslot * slb, hbase + (size_t)cidx * slb, slb,
                                        cudaMemcpyHostToDevice, c.cp));
                }
                DCK(cudaEventRecord(c.ev_adm[l], c.cp));
            }
        }
    }
    DCK(cudaSetDevice(E->R[0].dev));
}

