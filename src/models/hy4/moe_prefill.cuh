// ---------------------------------------------------------------- MoE prefill & decode (per rank)

static void moe_prefill_rank(Engine* E, int rank, int l, int n) {
    RankState& c = E->R[rank];
    const RankLayer& W = c.L[l];
    cudaStream_t st = c.st;
    const int e_inter = c.rp.e_inter;
    const int sh_inter = c.rp.sh_inter;
    const size_t slb = c.rp.sl_bytes;
    const bool use_grouped = !E->pf_legacy && (E->all_vram || E->pf_use_pfs);

    // 1. Rank 0 computes router in FP32 and async-D2Hs ids/weights; all ranks overlap xl_down + shared expert
    if (rank == 0) {
        float* logits = (float*)c.phase;
        lin32(c, W.m_gate, NE, D, c.x, D, n, logits, NE, nullptr, true);
        k_route<<<cdiv((size_t)n * 32, 256), 256, 0, st>>>(logits, W.m_gate_b, n, c.rows, c.rwt);
        DCK(cudaMemcpyAsync(E->h_pids, c.rows, (size_t)n * TOPK * 4, cudaMemcpyDeviceToHost, st));
        DCK(cudaMemcpyAsync(E->h_rw, c.rwt, (size_t)n * TOPK * 4, cudaMemcpyDeviceToHost, st));
        DCK(cudaEventRecord(c.ev_s0, st));
    }

    // Carve phase buffers cleanly after router logits are consumed (stream-ordered behind k_route)
    char* p = c.phase;
    auto align256 = [](char* q) -> char* { return (char*)(((uintptr_t)q + 255) & ~(uintptr_t)255); };
    float* aol = nullptr;
    float* Yq8 = nullptr;
    float* H = nullptr;
    float* hf = nullptr;
    bf16* hq = nullptr;
    bf16* xl = nullptr;
    bf16* pf_act = nullptr;

    if (use_grouped) {
        aol = (float*)p;                                      p = align256(p + (size_t)n * ELAT * 4);
        xl  = (bf16*)p;                                       p = align256(p + (size_t)n * ELAT * 2);
        char* tail_p = p;
        // Phase A scratch (xl_down + shared expert) overlaps Phase B scratch (pf_act) cleanly on stream `st`
        Yq8 = (float*)tail_p;                                 tail_p = align256(tail_p + (size_t)n * ELAT * 4);
        H   = (float*)tail_p;                                 tail_p = align256(tail_p + (size_t)n * 2 * sh_inter * 4);
        hf  = (float*)tail_p;                                 tail_p = align256(tail_p + (size_t)n * sh_inter * 4);
        DCHECK(tail_p <= c.phase + c.phase_bytes, "moe_prefill grp phaseA overflow layer %d n %d", l, n);
        pf_act = (bf16*)p;
        DCHECK(align256((char*)(pf_act + (size_t)n * TOPK * e_inter)) <= c.phase + c.phase_bytes,
               "moe_prefill grp phaseB overflow layer %d n %d", l, n);
    } else {
        aol = (float*)p;                                      p = align256(p + (size_t)n * ELAT * 4);
        Yq8 = (float*)p;                                      p = align256(p + (size_t)n * ELAT * 4);
        H   = (float*)p;                                      p = align256(p + (size_t)n * 2 * e_inter * 4);
        hf  = (float*)p;                                      p = align256(p + (size_t)n * e_inter * 4);
        hq  = (bf16*)p;                                       p = align256(p + (size_t)n * e_inter * 2);
        xl  = (bf16*)p;                                       p = align256(p + (size_t)n * ELAT * 2);
        DCHECK(p <= c.phase + c.phase_bytes, "moe_prefill phase overflow layer %d n %d", l, n);
    }

    // Latent down projection (D -> ELAT bf16) + zero routed accumulator
    lin32(c, W.m_xl_down, ELAT, D, c.x, D, n, Yq8, ELAT);
    k_to_bf16s<<<cdiv((size_t)n * ELAT, 256), 256, 0, st>>>(Yq8, ELAT, n, ELAT, xl, ELAT);
    DCK(cudaMemsetAsync(aol, 0, (size_t)n * ELAT * 4, st));

    // Sharded shared expert partial -> c.ao [n][D]
    lin32(c, W.m_sh_gate, sh_inter, D, c.x, D, n, H, 2 * sh_inter);
    lin32(c, W.m_sh_up, sh_inter, D, c.x, D, n, H + sh_inter, 2 * sh_inter);
    k_glu_rows<<<cdiv((size_t)n * sh_inter, 256), 256, 0, st>>>(H, c.ones, n, hf, NO_CLAMP, sh_inter);
    lin32(c, W.m_sh_down, D, sh_inter, hf, sh_inter, n, c.ao, D);

    // 2. Rank 0 waits only on router D2H event (overlapping CPU histogram/sort with GPU xl_down + shared expert!)
    if (rank == 0) {
        DCK(cudaEventSynchronize(c.ev_s0));
        DynLayer& D_ = E->dyn[l];
        E->pf_cnt.assign(NE, 0);
        for (int i = 0; i < n * TOPK; i++) E->pf_cnt[E->h_pids[i]]++;
        for (int e = 0; e < NE; e++) E->pf_prompt_cnt[l][e] += (uint64_t)E->pf_cnt[e];
        if (!E->route_dump_path.empty()) {
            for (int e = 0; e < NE; e++) E->route_cnt[l][e] += (uint64_t)E->pf_cnt[e];
            if (l == 1) E->route_toks += (uint64_t)n;
        }

        if (E->o.dyn && !E->all_vram && !D_.score.empty()) {
            const int t = E->dyn_clock;
            const float rate = n >= 64 ? 64.f / (float)n : 1.f;
            for (int e = 0; e < NE; e++) {
                if (E->pf_cnt[e]) {
                    const float dt = (float)(t - D_.score_t[e]);
                    const float add = rate * (float)E->pf_cnt[e];
                    D_.score[e] = D_.score[e] * powf(E->o.dyn_decay, dt) + add;
                    if (!D_.score_fast.empty()) {
                        D_.score_fast[e] = D_.score_fast[e] * powf(0.85f, dt) + add;
                        D_.score_slow[e] = D_.score_slow[e] * powf(0.96f, dt) + add;
                    }
                    D_.score_t[e] = t;
                }
            }
        }

        E->pf_order.clear();
        for (int e = 0; e < NE; e++)
            if (E->pf_cnt[e]) E->pf_order.push_back(e);

        // Warm seeding targets permanent dynamic slots ONLY when pfs_ring is active,
        // and always skips borrowed pf_ws slots and unmapped VMM tail slots.
        E->pf_seed_slot.assign(NE, -1);
        const int seed_hi = E->pf_use_pfs ? D_.base_slots : D_.nslots;
        if (E->o.dyn && !E->all_vram && D_.n_static < seed_hi) {
            const int t = E->dyn_clock;
            auto sc_e = [&](int e) { return D_.score[e] * powf(E->o.dyn_decay, (float)(t - D_.score_t[e])); };
            std::vector<int> freev, cs;
            for (int j = D_.n_static; j < seed_hi; j++)
                if (slot_usable_for_cache(E, D_.slot_ids[j]) && D_.dyn_e[j] < 0 && D_.pend_e[j] < 0) freev.push_back(j);
            for (int e = 0; e < NE; e++)
                if (E->pf_cnt[e] && D_.h_dslot[e] < 0) cs.push_back(e);
            std::sort(cs.begin(), cs.end(), [&](int a, int b) {
                return E->pf_cnt[a] != E->pf_cnt[b] ? E->pf_cnt[a] > E->pf_cnt[b] : a < b;
            });
            const size_t nfree = std::min(freev.size(), cs.size());
            for (size_t i = 0; i < nfree; i++) E->pf_seed_slot[cs[i]] = freev[i];

            if (n >= 64 && E->o.dyn_window >= 0 && nfree < cs.size()) {
                std::vector<int> rem(cs.begin() + nfree, cs.end());
                std::sort(rem.begin(), rem.end(), [&](int a, int b) {
                    const float sa = sc_e(a), sb = sc_e(b);
                    return sa != sb ? sa > sb : (E->pf_cnt[a] != E->pf_cnt[b] ? E->pf_cnt[a] > E->pf_cnt[b] : a < b);
                });
                std::vector<int> victs;
                for (int j = D_.n_static; j < seed_hi; j++)
                    if (slot_usable_for_cache(E, D_.slot_ids[j]) && D_.dyn_e[j] >= 0 && D_.pend_e[j] < 0) victs.push_back(j);
                std::sort(victs.begin(), victs.end(), [&](int a, int b) {
                    const float sa = sc_e(D_.dyn_e[a]), sb = sc_e(D_.dyn_e[b]);
                    return sa != sb ? sa < sb : a < b;
                });
                std::vector<char> vused(victs.size(), 0);
                for (int e : rem) {
                    if (E->pf_cnt[e] < 2) continue;
                    const float se = sc_e(e);
                    for (size_t vi = 0; vi < victs.size(); vi++) {
                        if (vused[vi]) continue;
                        const int j = victs[vi];
                        const int ve = D_.dyn_e[j];
                        if (se <= sc_e(ve) + 0.5f) break;
                        if (!use_grouped && E->pf_cnt[ve] > 0 && ve > e) continue;  // legacy ascending-order stream safety
                        E->pf_seed_slot[e] = j;
                        vused[vi] = 1;
                        break;
                    }
                }
            }
        }

        E->pf_base.assign(NE, 0);
        int acc = 0;
        for (int e : E->pf_order) {
            E->pf_base[e] = acc;
            acc += E->pf_cnt[e];
        }
        E->pf_acc = acc;
        std::vector<int> fill(NE, 0);
        for (int i = 0; i < n; i++) {
            for (int k = 0; k < TOPK; k++) {
                const int e = E->h_pids[i * TOPK + k];
                const int p_idx = E->pf_base[e] + fill[e]++;
                E->h_rows[p_idx] = i;
                E->h_wts[p_idx] = E->h_rw[i * TOPK + k];
            }
        }
    }
    E->comm.bar.wait(rank);

    // 3. Every rank executes its 1/N expert slices
    const DynLayer& D_ro = E->dyn[l];
    std::vector<int> seeded_e;
    DCK(cudaMemcpyAsync(c.rows, E->h_rows, (size_t)E->pf_acc * 4, cudaMemcpyHostToDevice, st));
    DCK(cudaMemcpyAsync(c.rwt, E->h_wts, (size_t)E->pf_acc * 4, cudaMemcpyHostToDevice, st));

    if (use_grouped) {
        static const bool pf_grouped_only = getenv("HY4_PF_GROUPED_ONLY") && atoi(getenv("HY4_PF_GROUPED_ONLY")) != 0;
        static const int pf_gemm_min_m = [] {
            const char* s = getenv("HY4_PF_GEMM_MIN_M");
            return (s && *s) ? std::max(1, atoi(s)) : 33;
        }();
        const int buf = l & 1;
        if (!E->all_vram && E->pf_use_pfs) {
            if (!E->pf_use_lookahead) pfs_copy_ondemand(E, rank, l);
            DCK(cudaStreamWaitEvent(st, c.pfs_rdy[buf], 0));
        }

        const uint8_t* const pfs_base =
            (!E->all_vram && E->pf_use_pfs) ? c.pfs_buf(buf, E->base_slots_total, E->pfs_cap) : nullptr;
        auto resolve_slab = [&](int e) -> const char* {
            const int res_gslot = D_ro.h_dslot[e];
            if (res_gslot >= 0) return (const char*)(c.dpool + (size_t)res_gslot * slb);
            const int ps = pfs_base ? c.pfs_map[buf][e] : -1;
            if (ps >= 0) return (const char*)(pfs_base + (size_t)ps * slb);
            return W.d_arena + (size_t)D_ro.h_cold_idx[e] * slb;
        };

        // Hybrid dispatch on pfs_ring[buf]:
        //   - Small experts (m < pf_gemm_min_m, or all if HY4_PF_GROUPED_ONLY=1): 2 fused grouped TC launches
        //   - Large experts (m >= pf_gemm_min_m): high-AI Tensor Core gemm_w4 (1 worker-thread wakeup/layer)
        PfMoeJob* const hj = c.h_pf_jobs + (size_t)(l - 1) * (size_t)c.pf_jobs_cap;
        int n_jobs = 0;
        std::vector<int> big_exps;
        if (!pf_grouped_only) big_exps.reserve(E->pf_order.size());
        for (int e : E->pf_order) {
            const int m = E->pf_cnt[e];
            if (!pf_grouped_only && m >= pf_gemm_min_m) {
                big_exps.push_back(e);
                continue;
            }
            const char* wb = resolve_slab(e);
            const int base = E->pf_base[e];
            for (int off = 0; off < m; off += PF_TILE_ROWS) {
                DCHECK(n_jobs < c.pf_jobs_cap, "moe_prefill: pf_jobs_cap overflow (%d >= %d)", n_jobs, c.pf_jobs_cap);
                hj[n_jobs++] = PfMoeJob{wb, base + off, std::min(PF_TILE_ROWS, m - off)};
            }
        }

        if (n_jobs > 0) {
            DCK(cudaMemcpyAsync(c.d_pf_jobs, hj, (size_t)n_jobs * sizeof(PfMoeJob), cudaMemcpyHostToDevice, st));
            k_hy4_pf_gu_q8_tp<<<dim3(e_inter / 8, n_jobs), 128, 0, st>>>(
                c.d_pf_jobs, n_jobs, c.rows, c.rwt, e_inter, c.rp.sl_gu_s, xl, pf_act);
            launch_hy4_pf_dn_q8_tp(c.rp.e_ng, n_jobs, c.d_pf_jobs, c.rows,
                                   c.rp.sl_dn_q, c.rp.sl_dn_s, pf_act, aol, st);
        }

        if (!big_exps.empty()) {
            // pf_act is now dead on stream `st`; reuse c.phase after xl for high-AI gemm_w4 per-expert scratch
            int max_m = 0;
            for (int e : big_exps) max_m = std::max(max_m, E->pf_cnt[e]);
            char* bp = align256((char*)(xl + (size_t)n * ELAT));
            float* b_Yq8 = (float*)bp; bp = align256(bp + (size_t)max_m * ELAT * 4);
            float* b_H   = (float*)bp; bp = align256(bp + (size_t)max_m * 2 * e_inter * 4);
            float* b_hf  = (float*)bp; bp = align256(bp + (size_t)max_m * e_inter * 4);
            bf16*  b_hq  = (bf16*)bp;  bp = align256(bp + (size_t)max_m * e_inter * 2);
            DCHECK(bp <= c.phase + c.phase_bytes, "moe_prefill big_exps phase overflow layer %d max_m %d", l, max_m);

            xq8_run_on_dev(c.dev, [&] {
                for (int e : big_exps) {
                    const int m = E->pf_cnt[e];
                    const int* rws = c.rows + E->pf_base[e];
                    const float* wt = c.rwt + E->pf_base[e];
                    const char* wb = resolve_slab(e);
                    k_gather_bf16<<<cdiv((size_t)m * ELAT / 8, 256), 256, 0, st>>>(xl, ELAT, rws, m, c.xb);
                    xq8_slice_gemm(wb, e_inter, c.rp.sl_gu_s, c.rp.sl_dn_q, c.rp.sl_dn_s, false,
                                   c.xb, ELAT, b_H, 2 * e_inter, m, st, true, true);
                    k_glu_rows_tiled<<<cdiv((size_t)m * e_inter, 256), 256, 0, st>>>(b_H, wt, m, b_hf, CLAMP, e_inter);
                    k_to_bf16s<<<cdiv((size_t)m * e_inter, 256), 256, 0, st>>>(b_hf, e_inter, m, e_inter, b_hq, e_inter);
                    xq8_slice_gemm(wb, e_inter, c.rp.sl_gu_s, c.rp.sl_dn_q, c.rp.sl_dn_s, true,
                                   b_hq, e_inter, b_Yq8, ELAT, m, st, true, true);
                    k_scatter_add<<<cdiv((size_t)m * ELAT, 256), 256, 0, st>>>(b_Yq8, rws, m, aol, ELAT);
                }
            });
        }

        // Zero-PCIe D2D warm seeding from pfs_ring[buf] into permanent base_dyn slots (all reads of c.dpool done!)
        if (!E->all_vram && pfs_base && E->o.dyn) {
            for (int e : E->pf_order) {
                const int sj = E->pf_seed_slot[e];
                if (sj < 0) continue;
                const int ps = c.pfs_map[buf][e];
                if (ps < 0) continue;
                const int gslot = D_ro.slot_ids[sj];
                const int ve = D_ro.dyn_e[sj];
                DCK(cudaMemcpyAsync(c.dpool + (size_t)gslot * slb, pfs_base + (size_t)ps * slb, slb,
                                    cudaMemcpyDeviceToDevice, st));
                if (ve >= 0) k_set_i32<<<1, 1, 0, st>>>(W.d_dslot, ve, -1);
                k_set_i32<<<1, 1, 0, st>>>(W.d_dslot, e, gslot);
                if (rank == 0) seeded_e.push_back(e);
            }
        }

        if (!E->all_vram && E->pf_use_pfs) {
            DCK(cudaEventRecord(c.pfs_free[buf], st));
            if (E->pf_use_lookahead && l + 2 < NL) pfs_copy_layer(E, rank, l + 2);
        }
    } else {
        // Legacy per-expert 3-slot pipelined H2D staging loop (HY4_PREFILL_LEGACY=1 or pfs_cap == 0)
        std::vector<int> cold_list;
        cold_list.reserve(E->pf_order.size());
        for (int e : E->pf_order)
            if (D_ro.h_dslot[e] < 0) cold_list.push_back(e);
        const int nc = (int)cold_list.size();

        auto enqueue_cold = [&](int ci) {
            const int e = cold_list[ci];
            const int cidx = D_ro.h_cold_idx[e];
            const int slot = ci % NST;
            DCK(cudaStreamWaitEvent(c.cp, c.st_free[slot], 0));
            DCK(cudaMemcpyAsync(c.stage[slot], W.h_arena + (size_t)cidx * slb, slb, cudaMemcpyHostToDevice, c.cp));
            DCK(cudaEventRecord(c.st_rdy[slot], c.cp));
        };
        for (int ci = 0; ci < std::min(NST, nc); ci++) enqueue_cold(ci);

        uint8_t* const pbase = E->total_pool_slots > 0 ? c.dpool : nullptr;
        int cold_cursor = 0;
        for (int e : E->pf_order) {
            const int m = E->pf_cnt[e];
            const int* rws = c.rows + E->pf_base[e];
            const float* wt = c.rwt + E->pf_base[e];
            const int res_gslot = D_ro.h_dslot[e];
            int ci = -1;
            const char* wb = nullptr;

            if (res_gslot >= 0) {
                wb = (const char*)(pbase + (size_t)res_gslot * slb);
            } else {
                ci = cold_cursor++;
                const int slot = ci % NST;
                DCK(cudaStreamWaitEvent(st, c.st_rdy[slot], 0));
                wb = (const char*)c.stage[slot];
                const int sj = E->pf_seed_slot[e];
                if (sj >= 0) {
                    const int gslot = D_ro.slot_ids[sj];
                    const int ve = D_ro.dyn_e[sj];
                    DCK(cudaMemcpyAsync(pbase + (size_t)gslot * slb, wb, slb, cudaMemcpyDeviceToDevice, st));
                    if (ve >= 0) k_set_i32<<<1, 1, 0, st>>>(W.d_dslot, ve, -1);
                    k_set_i32<<<1, 1, 0, st>>>(W.d_dslot, e, gslot);
                    if (rank == 0) seeded_e.push_back(e);
                }
            }

            k_gather_bf16<<<cdiv((size_t)m * ELAT / 8, 256), 256, 0, st>>>(xl, ELAT, rws, m, c.xb);
            xq8_slice_gemm(wb, e_inter, c.rp.sl_gu_s, c.rp.sl_dn_q, c.rp.sl_dn_s, false, c.xb, ELAT, H, 2 * e_inter, m, st);
            k_glu_rows_tiled<<<cdiv((size_t)m * e_inter, 256), 256, 0, st>>>(H, wt, m, hf, CLAMP, e_inter);
            k_to_bf16s<<<cdiv((size_t)m * e_inter, 256), 256, 0, st>>>(hf, e_inter, m, e_inter, hq, e_inter);
            xq8_slice_gemm(wb, e_inter, c.rp.sl_gu_s, c.rp.sl_dn_q, c.rp.sl_dn_s, true, hq, e_inter, Yq8, ELAT, m, st);

            if (ci >= 0) {
                DCK(cudaEventRecord(c.st_free[ci % NST], st));
                if (ci + NST < nc) enqueue_cold(ci + NST);
            }
            k_scatter_add<<<cdiv((size_t)m * ELAT, 256), 256, 0, st>>>(Yq8, rws, m, aol, ELAT);
        }
    }

    // 4. Latent up projection (ELAT -> D) + add to local shared expert partial -> 1 SINGLE AllReduce!
    float* up = (float*)align256((char*)(aol + (size_t)n * ELAT));
    lin32(c, W.m_xl_up, D, ELAT, aol, ELAT, n, up, D);
    k_add4<<<cdiv((size_t)n * D / 4, 256), 256, 0, st>>>((float4*)c.ao, (const float4*)up, (size_t)n * D / 4);
    E->comm.allreduce_f32(rank, c.ao, c.ao, n * D, st);
    rms(st, c.ao, D, W.m_cnorm, c.ao, D, n, D);

    // 5. Commit host-side seeding state on Rank 0 after all ranks finished reading D_ro
    //    Uses `seeded_e` captured before pfs_copy_layer(l + 2) reuses c.pfs_map[buf].
    E->comm.bar.wait(rank);
    if (rank == 0 && !seeded_e.empty()) {
        DynLayer& D_ = E->dyn[l];
        for (int e : seeded_e) {
            const int sj = E->pf_seed_slot[e];
            const int gslot = D_.slot_ids[sj];
            const int ve = D_.dyn_e[sj];
            if (ve >= 0) D_.h_dslot[ve] = -1;
            D_.h_dslot[e] = gslot;
            D_.dyn_e[sj] = e;
        }
    }
}
