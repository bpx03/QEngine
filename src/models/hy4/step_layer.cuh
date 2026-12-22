static void layer_fwd_rank(Engine* E, int rank, int l, int s, int n) {
    RankState& c = E->R[rank];
    const RankLayer& W = c.L[l];
    cudaStream_t st = c.st;
    const bool pr = (rank == 0 && n == 1 && g_prof.on);

    const bool pfp = g_pf_prof.on && rank == 0 && n > MAXR;
    if (pr) g_prof.rec(l, 0, st);
    if (E->eg_on && is_engram(l)) {
        clk::time_point te0{};
        if (pfp) {
            DCK(cudaStreamSynchronize(st));
            te0 = clk::now();
        }
        engram_rank(E, rank, l, s, n);
        if (pfp) {
            DCK(cudaStreamSynchronize(st));
            g_pf_prof.eg_ms += ms_since(te0);
        }
    }
    if (pr) g_prof.rec(l, 1, st);

    if (n <= MAXR && E->graphs_on && !g_prof.on) {
        // [B2] Graph 1: position-independent attention pre-projections (hc_mixes(0) -> q_a/qnorm + kv_a/kvnorm)
        run_dec_graph(E, rank, c.g_layer_pre[l][n - 1], st, [&] {
            hc_mixes_rank(c, W, 0, c.h, n, c.apre, c.apost, c.acomb);
            k_hc_pre_rms<<<n, 1024, 0, st>>>(c.h, c.apre, W.attn_norm, n, c.x);
            lin32(c, W.a_wq_a, QLR, D, c.x, D, n, c.qr, QLR);
            rms(st, c.qr, QLR, W.a_qnorm, c.qr, QLR, n, QLR);
            lin32(c, W.a_wkv_a, KVW, D, c.x, D, n, c.ao, KVW);
            rms(st, c.ao, KVW, W.a_kvnorm, c.ao, KVW, n, HD);
        });
        // Position-dependent attention core (RoPE, KV store, DSA indexer, attention scores -> o)
        attention_rank(E, rank, l, s, n, true, true);
        // [B2/W4B] Post-attention + FFN/MoE tail
        const int anh = W.anh;
        const int SQ = MAXR;
        float* q = (float*)c.phase;
        float* o = q + (size_t)SQ * anh * KVW;
        float* v = o + (size_t)SQ * anh * HD;
        auto emit_attn_out_and_ffn_pre = [&] {
            const unsigned nb_wv = cdiv((size_t)anh * VD, 8);
            switch (n) {
                case 1: k_wv_gemv_bf16<1><<<nb_wv, 256, 0, st>>>(W.a_wv, anh, o, v); break;
                case 2: k_wv_gemv_bf16<2><<<nb_wv, 256, 0, st>>>(W.a_wv, anh, o, v); break;
                case 3: k_wv_gemv_bf16<3><<<nb_wv, 256, 0, st>>>(W.a_wv, anh, o, v); break;
                case 4: k_wv_gemv_bf16<4><<<nb_wv, 256, 0, st>>>(W.a_wv, anh, o, v); break;
                case 5: k_wv_gemv_bf16<5><<<nb_wv, 256, 0, st>>>(W.a_wv, anh, o, v); break;
                case 6: k_wv_gemv_bf16<6><<<nb_wv, 256, 0, st>>>(W.a_wv, anh, o, v); break;
                case 7: k_wv_gemv_bf16<7><<<nb_wv, 256, 0, st>>>(W.a_wv, anh, o, v); break;
                default: k_wv_gemv_bf16<8><<<nb_wv, 256, 0, st>>>(W.a_wv, anh, o, v); break;
            }
            float* g = o;
            lin32(c, W.a_wgate, anh * VD, D, c.x, D, n, g, anh * VD);
            k_gate_mul<<<cdiv((size_t)n * anh * VD, 256), 256, 0, st>>>(v, g, n, anh * VD, anh * VD);
            lin32(c, W.a_wo, D, anh * VD, v, anh * VD, n, c.ao, D);
            E->comm.allreduce_f32(rank, c.ao, c.ao, n * D, st);
            rms(st, c.ao, D, W.a_onorm, c.ao, D, n, D);
            k_hc_post<<<cdiv((size_t)n * D, 256), 256, 0, st>>>(c.h, c.ao, c.apost, c.acomb, n);
            hc_mixes_rank(c, W, 1, c.h, n, c.fpre, c.fpost, c.fcomb);
            k_hc_pre_rms<<<n, 1024, 0, st>>>(c.h, c.fpre, W.ffn_norm, n, c.x);
        };
        if (use_cpu_lane_for(E, l, n)) {
            // [hy4-w4b] Overlapped 3-graph CPU+GPU MoE:
            //   Graph 2a (mid): post-attn -> router -> xl_down -> Rank 0 D2H (rids, rw, xl)
            //   Graph 2b (hot): shared expert || GPU MoE (launched IMMEDIATELY on all ranks!)
            //   Rank 0 host   : AVX2 CPU lane on 11 dedicated cores IN PARALLEL with all GPUs!
            //   Graph 2c (end): add CPU aol on Rank 0 -> xl_up -> AllReduce -> hc_post
            run_dec_graph(E, rank, c.g_layer_mid[l][n - 1], st, [&] {
                emit_attn_out_and_ffn_pre();
                moe_decode_stage_a(E, rank, l, n);
            });
            if (rank == 0) DCK(cudaEventRecord(c.ev_xl_ready, st));
            run_dec_graph(E, rank, c.g_layer_hot[l][n - 1], st, [&] {
                moe_decode_stage_b(E, rank, l, n);
            });
            if (rank == 0) moe_decode_cpu_rank0(E, l, n);
            if (E->ar_early) {
                E->comm.bar.wait(rank);
                DCK(cudaMemcpyAsync(c.q8.d_cpu_aol, E->h_cpu_aol, (size_t)n * ELAT * 4, cudaMemcpyHostToDevice, st));
            }
            run_dec_graph(E, rank, c.g_layer_end[l][n - 1], st, [&] {
                moe_decode_stage_c(E, rank, l, n);
                k_hc_post<<<cdiv((size_t)n * D, 256), 256, 0, st>>>(c.h, c.ao, c.fpost, c.fcomb, n);
            });
            verify_cpu_layer_diag(E, rank, l, n);
        } else {
            run_dec_graph(E, rank, c.g_layer_post[l][n - 1], st, [&] {
                emit_attn_out_and_ffn_pre();
                if (is_dense(l)) dense_mlp_rank(E, rank, l, n);
                else moe_decode_rank(E, rank, l, n);
                k_hc_post<<<cdiv((size_t)n * D, 256), 256, 0, st>>>(c.h, c.ao, c.fpost, c.fcomb, n);
            });
        }
        return;
    }

    // Attention sub-block
    clk::time_point ta0{};
    if (pfp) {
        DCK(cudaStreamSynchronize(st));
        ta0 = clk::now();
    }
    hc_mixes_rank(c, W, 0, c.h, n, c.apre, c.apost, c.acomb);
    k_hc_pre_rms<<<n, 1024, 0, st>>>(c.h, c.apre, W.attn_norm, n, c.x);
    attention_rank(E, rank, l, s, n);
    k_hc_post<<<cdiv((size_t)n * D, 256), 256, 0, st>>>(c.h, c.ao, c.apost, c.acomb, n);
    if (pfp) {
        DCK(cudaStreamSynchronize(st));
        g_pf_prof.attn_ms += ms_since(ta0);
    }
    if (pr) g_prof.rec(l, 3, st);
    if (n == 1 && g_prof.on) g_prof.rec_moe(rank, l, 0, st);

    // FFN sub-block
    clk::time_point tm0{};
    if (pfp) {
        DCK(cudaStreamSynchronize(st));
        tm0 = clk::now();
    }
    hc_mixes_rank(c, W, 1, c.h, n, c.fpre, c.fpost, c.fcomb);
    k_hc_pre_rms<<<n, 1024, 0, st>>>(c.h, c.fpre, W.ffn_norm, n, c.x);
    if (is_dense(l)) dense_mlp_rank(E, rank, l, n);
    else if (n <= MAXR) moe_decode_rank(E, rank, l, n);
    else moe_prefill_rank(E, rank, l, n);
    k_hc_post<<<cdiv((size_t)n * D, 256), 256, 0, st>>>(c.h, c.ao, c.fpost, c.fcomb, n);
    if (pfp) {
        DCK(cudaStreamSynchronize(st));
        g_pf_prof.moe_ms += ms_since(tm0);
    }
    if (pr) g_prof.rec(l, 5, st);
}

// ---------------------------------------------------------------- vocab-parallel output head

static void head_rows_gemv_local(int m, const bf16* W, int vr, const float* x, float* y, cudaStream_t st) {
    if (m == 1) {
        k_gemv_bf16<1><<<cdiv(vr, 8), 256, 0, st>>>(W, vr, D, x, D, y, vr);
        return;
    }
    switch (m) {
        case 2: k_gemv_bf16s<2, 1><<<cdiv(vr, 8), 256, 0, st>>>(W, vr, D, x, D, y, vr); break;
        case 3: k_gemv_bf16s<3, 4><<<cdiv(vr, 32), 256, 0, st>>>(W, vr, D, x, D, y, vr); break;
        case 4: k_gemv_bf16s<4, 4><<<cdiv(vr, 32), 256, 0, st>>>(W, vr, D, x, D, y, vr); break;
        case 5: k_gemv_bf16s<5, 4><<<cdiv(vr, 32), 256, 0, st>>>(W, vr, D, x, D, y, vr); break;
        case 6: k_gemv_bf16s<6, 2><<<cdiv(vr, 16), 256, 0, st>>>(W, vr, D, x, D, y, vr); break;
        case 7: k_gemv_bf16s<7, 4><<<cdiv(vr, 32), 256, 0, st>>>(W, vr, D, x, D, y, vr); break;
        case 8: k_gemv_bf16s<8, 4><<<cdiv(vr, 32), 256, 0, st>>>(W, vr, D, x, D, y, vr); break;
        default: DCHECK(false, "head_rows_gemv_local: bad m=%d", m);
    }
}

// Upload per-rank top-64 sampling pairs to Rank 0's d_spairs_all (supports arbitrary ngpu 1..12;
// folds all ranks into 1 merged top-64 list per row in pinned c0.h_spairs_merged if ngpu > 8 so
// sample.cu's head[8] never overflows and the async H2D source stays live until c0.st syncs).
static int upload_spairs_to_rank0(Engine* E, int m) {
    const int ngpu = E->plan.ngpu;
    RankState& c0 = E->R[0];
    DCK(cudaSetDevice(c0.dev));
    const size_t rb = (size_t)m * SAMP_TOPK * 2 * 4;
    if (ngpu <= 8) {
        for (int r = 0; r < ngpu; r++) {
            DCK(cudaMemcpyAsync((char*)c0.d_spairs_all + (size_t)r * rb, E->R[r].h_spairs, rb,
                                cudaMemcpyHostToDevice, c0.st));
        }
        return ngpu;
    }
    // Fold ngpu > 8 into 1 merged top-64 list per row in pinned host memory (tiny: <= 12 * 8 * 64 pairs)
    float* const merged = c0.h_spairs_merged;
    for (int row = 0; row < m; row++) {
        int hd[HY4_MAX_GPUS] = {};
        for (int k = 0; k < SAMP_TOPK; k++) {
            int best = -1;
            float bv = -FLT_MAX;
            for (int g = 0; g < ngpu; g++) {
                if (hd[g] >= SAMP_TOPK) continue;
                const float v = E->R[g].h_spairs[((size_t)row * SAMP_TOPK + hd[g]) * 2];
                if (best < 0 || v > bv) { best = g; bv = v; }
            }
            float* dst = merged + ((size_t)row * SAMP_TOPK + k) * 2;
            if (best < 0) {
                dst[0] = -FLT_MAX;
                dst[1] = 0.f;
            } else {
                const float* src = E->R[best].h_spairs + ((size_t)row * SAMP_TOPK + hd[best]) * 2;
                memcpy(dst, src, 2 * sizeof(float));
                hd[best]++;
            }
        }
    }
    DCK(cudaMemcpyAsync(c0.d_spairs_all, merged, rb, cudaMemcpyHostToDevice, c0.st));
    return 1;
}

static void head_eval(Engine* E, int row0, int n, int* tok_out, const int* tgt, float* nll_out, float* logits_out,
                      bool allow_sample) {
    const int ngpu = E->plan.ngpu;
    const bool use_samp = allow_sample && tok_out && E->samp_on && !nll_out;

    for (int i0 = 0; i0 < n; i0 += MAXR) {
        const int m = std::min(MAXR, n - i0);
        E->pool.run([&](int rank) {
            RankState& c = E->R[rank];
            cudaStream_t st = c.st;
            const float* hptr = c.h + (size_t)(row0 + i0) * HC * D;

            // HyperCloud head reduction + final RMSNorm + vocab-parallel lm_head shard
            k_sumsq<<<m, 256, 0, st>>>(hptr, HC * D, c.ss);
            sgemm(c.blas, hptr, HC * D, c.hc_head_fn, HC * D, c.mix, HC, m, HC, HC * D);
            k_hc_head_pre<<<cdiv((size_t)m * HC, 256), 256, 0, st>>>(
                c.mix, c.ss, c.hc_head_scale, c.hc_head_base, m, c.hpre);
            k_hc_pre<<<cdiv((size_t)m * D, 256), 256, 0, st>>>(hptr, c.hpre, m, c.head_x);
            rms(st, c.head_x, D, c.fnorm, c.head_x, D, m, D);
            head_rows_gemv_local(m, c.head, c.rp.vr, c.head_x, c.d_logits, st);

            if (logits_out) {
                for (int r = 0; r < m; r++) {
                    DCK(cudaMemcpyAsync(logits_out + (size_t)(i0 + r) * V + c.rp.v0,
                                        c.d_logits + (size_t)r * c.rp.vr,
                                        (size_t)c.rp.vr * 4, cudaMemcpyDeviceToHost, st));
                }
            }
            if (use_samp) {
                samp_topk_local(c.d_logits, c.rp.vr, m, c.rp.v0, c.d_spairs, st);
                DCK(cudaMemcpyAsync(c.h_spairs, c.d_spairs, (size_t)m * SAMP_TOPK * 2 * 4,
                                    cudaMemcpyDeviceToHost, st));
            }
            if ((tok_out && !use_samp) || nll_out) {
                if (nll_out) DCK(cudaMemcpyAsync(c.d_tgt, tgt + i0, (size_t)m * 4, cudaMemcpyHostToDevice, st));
                k_vocab_part<<<m, 1024, 0, st>>>(c.d_logits, c.rp.vr, c.rp.v0, nll_out ? c.d_tgt : nullptr, c.d_vpart);
                DCK(cudaMemcpyAsync(c.h_vpart, c.d_vpart, (size_t)m * sizeof(VocabPart), cudaMemcpyDeviceToHost, st));
            }
            if (rank == 0 && n == 1 && g_prof.on) g_prof.rec_head(st);
            DCK(cudaStreamSynchronize(st));
        });

        // Merge across ranks on host (Rank 0)
        if (use_samp) {
            RankState& c0 = E->R[0];
            const int eff_ng = upload_spairs_to_rank0(E, m);
            samp_merge_rows(E->samp, c0.d_spairs_all, eff_ng, m, c0.d_tok, c0.st);
            DCK(cudaMemcpyAsync(E->h_samp_tok, c0.d_tok, (size_t)m * 4, cudaMemcpyDeviceToHost, c0.st));
            DCK(cudaStreamSynchronize(c0.st));
            for (int r = 0; r < m; r++) tok_out[i0 + r] = E->h_samp_tok[r];
        } else if (tok_out || nll_out) {
            for (int r = 0; r < m; r++) {
                float best_v = -INFINITY;
                int best_id = 0;
                float gmax = -INFINITY;
                float tgt_v = 0.f;
                for (int g = 0; g < ngpu; g++) {
                    const VocabPart& vp = E->R[g].h_vpart[r];
                    if (vp.max_v > best_v || (vp.max_v == best_v && vp.best_id < best_id)) {
                        best_v = vp.max_v;
                        best_id = vp.best_id;
                    }
                    if (vp.max_v > gmax) gmax = vp.max_v;
                    if (vp.has_tgt) tgt_v = vp.tgt_v;
                }
                if (tok_out) tok_out[i0 + r] = best_id;
                if (nll_out) {
                    double se = 0.0;
                    for (int g = 0; g < ngpu; g++) {
                        const VocabPart& vp = E->R[g].h_vpart[r];
                        se += (double)vp.sum_exp * exp((double)vp.max_v - (double)gmax);
                    }
                    nll_out[i0 + r] = (float)(log(se) + (double)gmax - (double)tgt_v);
                }
            }
        }
    }
}

static void run_forward_block(Engine* E, int s, int n, bool async_engram, const int* chunk_rope3 = nullptr) {
    DCHECK((n <= MAXR) ? !E->pf_ws_borrowed : E->pf_ws_borrowed,
           "run_forward_block: workspace slab mismatch (n=%d, pf_ws_borrowed=%d)", n, (int)E->pf_ws_borrowed);
    // Stage token embeddings (and optional 3D M-RoPE positions) on host
    for (int i = 0; i < n; i++) {
        const int tok = E->toks[s + i];
        if (tok >= IMG_TOKEN) {
            DCHECK(E->mm_emb && E->mm_cursor < E->mm_count,
                   "hy4-tp: mm_emb underflow at pos %d (cursor=%d count=%d)", s + i, E->mm_cursor, E->mm_count);
            memcpy(E->h_emb + (size_t)i * D, E->mm_emb + (size_t)E->mm_cursor * D, (size_t)D * 2);
            E->mm_cursor++;
        } else {
            DCHECK(tok >= 0 && tok < V, "token id %d out of [0, %d)", tok, V);
            memcpy(E->h_emb + (size_t)i * D, E->embed + (size_t)tok * D, (size_t)D * 2);
        }
    }
    if (chunk_rope3) memcpy(E->h_rope3, chunk_rope3, (size_t)n * 3 * 4);
    if (async_engram && E->eg_on && n <= EG_SUB) E->eg_async.start(E, s, n);

    // [hy4-v2] Configure double-buffered prefill staging ring (reclaiming borrowed tail slots only for large chunks)
    bool evicted_layer[NL] = {};
    E->pf_use_pfs = (n >= E->pfs_borrow_min_n) && !E->pf_legacy && !E->all_vram && (E->pfs_cap > 0);
    E->pf_use_lookahead = E->pf_use_pfs && (n >= E->pfs_min_n);
    if (E->pf_use_pfs) {
        E->pf_used_pfs_any = true;
        evict_slot_range_host(E, E->base_slots_total, E->pfs_end_slot, evicted_layer);
    }

    if (g_pf_prof.on && n > MAXR) g_pf_prof.begin();
    E->pool.run([&](int rank) {
        RankState& c = E->R[rank];
        if (E->pf_use_pfs) {
            for (int l = 1; l < NL; l++) {
                if (evicted_layer[l])
                    k_evict_range<<<1, NE, 0, c.st>>>(c.L[l].d_dslot, E->base_slots_total, E->pfs_end_slot);
            }
            DCK(cudaEventRecord(c.pfs_free[0], c.st));
            DCK(cudaEventRecord(c.pfs_free[1], c.st));
            c.pfs_used[0] = 0;
            c.pfs_used[1] = 0;
            if (E->pf_use_lookahead) {
                pfs_copy_layer(E, rank, 1);
                if (NL > 2) pfs_copy_layer(E, rank, 2);
            }
        }
        if (chunk_rope3) {
            DCK(cudaMemcpyAsync(c.d_rope3, E->h_rope3, (size_t)n * 3 * 4, cudaMemcpyHostToDevice, c.st));
            c.d_rope3_cur = c.d_rope3;
        } else {
            c.d_rope3_cur = nullptr;
        }
        DCK(cudaMemcpyAsync(c.d_emb, E->h_emb, (size_t)n * D * 2, cudaMemcpyHostToDevice, c.st));
        k_embed<<<cdiv((size_t)n * D, 256), 256, 0, c.st>>>(c.d_emb, n, c.h, c.pre);
        for (int l = 0; l < NL; l++) layer_fwd_rank(E, rank, l, s, n);
        if (E->pf_use_pfs) {
            DCK(cudaStreamWaitEvent(c.st, c.pfs_rdy[0], 0));
            DCK(cudaStreamWaitEvent(c.st, c.pfs_rdy[1], 0));
        }
    });
    E->pf_use_pfs = false;
    E->pf_use_lookahead = false;
    if (E->cpu_lane_on) E->cpu_lane.abort_prefetch();
    if (g_pf_prof.on && n > MAXR) {
        DCK(cudaSetDevice(E->R[0].dev));
        DCK(cudaStreamSynchronize(E->R[0].st));
        g_pf_prof.finish(s, n);
    }
    if (async_engram && E->eg_on && n <= EG_SUB) E->eg_async.wait_all();
}

