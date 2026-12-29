// 27B worker (Worker: one card): batched decoding. Lines 2279-2896 of engine_worker.cpp before the q27 split.
// Holds: forward_batch, mtp_batch, dec_gemm_warm, run_spec_batch, batch_skey, batch_update, head_topk, dec38_max, layer_shape, attend, part_bf16_on, matmul_part, lsa_dump.
// Piece of engine_worker.cpp, included there at file scope in the old order; not a standalone file.
// ---------------------------------------------------------------- batched decoding

void Worker::forward_batch(const std::vector<int>& slots, const std::vector<int>& r0,
                           const std::vector<int>& ms) {
    const int H = c_.hidden, I = p_.inter.size(), ld = proj_ld_;
    const int qw = ow_, qbw = ash_.nq * 256, vw = dsh_.nv * 128, ldab = 2 * dsh_.ab_pad;
    const float eps = c_.eps;
    cudaStream_t st = stream;
    RowsCap cap_guard(rows_cap_, kMaxBatchRows);  // batched step: up to 64 rows on the decode kernels
    int M = 0;
    for (int m : ms) M += m;
    begin_unit(st);  // (LL epoch, ll_idx_, xidx_, the exchange set's epoch)
    for (size_t i = 0; i < slots.size(); i++)
        embed_gather(embed_, slots_[slots[i]].spec.tokens, ms[i], H, resid_ + (size_t)r0[i] * H, st);
    rmsnorm(resid_, layers_[0].in_norm, M, H, eps, xn_, st, xh_xn_);
    {  // RoPE table of all rows (positions / shifts per sequence)
        AttnSegs g{};
        g.n = slots.size();
        for (size_t i = 0; i < slots.size(); i++) {
            SeqSlot& sl = slots_[slots[i]];
            g.c[i].pos = sl.spec.pos;
            g.c[i].rdelta = sl.rdelta;
            g.c[i].m = ms[i];
            g.max_m = std::max(g.max_m, ms[i]);
        }
        if (p_.pos_split) rope_table_seg(g, ash_, inv_freq_, rtab_, st);
    }
    int f = 0, l = 0;
    for (int li = 0; li < c_.layers; li++) {
        Layer& L = layers_[li];
        if (L.full) {
            mm4(L.fa.qkv, xn_, H, proj_, ld, M, st, xh_xn_, H);
            AttnSegs g{};  // all sequences in one launch per kernel
            // (a lookup verification of > 8 rows: two segments, the second at position + 8 - every row's result
            // as in any decode step)
            for (size_t i = 0; i < slots.size(); i++) {
                SeqSlot& sl = slots_[slots[i]];
                for (int h0 = 0; h0 < ms[i]; h0 += kMaxGemvTokens) {
                    const int z = g.n++, rr = r0[i] + h0, mm = std::min(kMaxGemvTokens, ms[i] - h0);
                    CHECK(z < kMaxSegs, "attention segments");
                    g.c[z] = AttnSeg{proj_ + (size_t)rr * ld, qbuf_ + (size_t)rr * qbw, sl.kc[f],
                                     sl.vc[f], h0 ? sl.pos8 : sl.spec.pos, sl.rdelta, mm, sl.max_t,
                                     attn_work_ + attn_work_floats(ash_) * z, act_ + (size_t)rr * qw,
                                     xh_act_ ? xh_act_ + (size_t)rr * qw : nullptr,
                                     sl.split ? sl.kc2[f] : nullptr, sl.split ? sl.vc2[f] : nullptr, sl.split};
                    g.max_m = std::max(g.max_m, mm);
                }
            }
            AttnShape a = layer_shape(&L);
            xchg_fill(a);
            attention_seg(g, a, ld, L.fa.q_norm, L.fa.k_norm, eps, inv_freq_, st);
            f++;
            mm4(L.fa.o, act_, qw, partial_, H, M, st, xh_act_, qw);
        } else {
            {  // the small gate projection beside in_proj (side stream)
                cudaEvent_t fork = ev(), join = ev();
                CUDA_CHECK(cudaEventRecord(fork, st));
                CUDA_CHECK(cudaStreamWaitEvent(pf_stream_, fork, 0));
                if (h16_) gemv_w16h(L.dn.abh, xh_xn_, H, ab_, ldab, M, pf_stream_, kAbSplits, (size_t)kChunk * ldab);
                else gemv_w16(L.dn.ab, xn_, H, ab_, ldab, M, pf_stream_, kAbSplits, (size_t)kChunk * ldab);
                CUDA_CHECK(cudaEventRecord(join, pf_stream_));
                mm4(L.dn.in, xn_, H, proj_, ld, M, st, xh_xn_, H);
                CUDA_CHECK(cudaStreamWaitEvent(st, join, 0));
            }
            DnSegs g{};  // all sequences in one launch per kernel
            g.n = slots.size();
            for (size_t i = 0; i < slots.size(); i++) {
                SeqSlot& sl = slots_[slots[i]];
                g.r0[i] = r0[i];
                g.m[i] = ms[i];
                g.pos[i] = sl.spec.pos;
                g.hist[i] = sl.hist[l];
                g.S[i] = sl.S[l];
                g.cur[i] = sl.dn_cur;
                g.pn[i] = sl.dn_pn;
                g.pend[i] = sl.dn_pend ? sl.dn_pend + l * dn_pend_layer_floats() : nullptr;
                g.fin[i] = sl.dn_pn && ms[i] == 1 && dn_direct_on() && dn_lazy_t(dsh_) == 1;
            }
            if (dn_fuse_on()) {
                dn_convqk_seg(g, proj_, ld, dn_ch_, L.dn.conv_w, spec_cv_[l], dsh_, ab_, L.dn.A,
                              L.dn.dt_bias, spec_qk_[l], spec_gb_[l], st);
            } else {
                dn_conv_seg(g, proj_, ld, dn_ch_, L.dn.conv_w, spec_cv_[l], st);
                dn_qk_rows(spec_cv_[l], dn_ch_, dsh_, ab_, L.dn.A, L.dn.dt_bias, M, spec_qk_[l],
                           spec_gb_[l], st);
            }
            dn_core_seg(g, spec_cv_[l], dn_ch_, dsh_, spec_qk_[l], spec_gb_[l], dn_slot_floats_, dno_,
                        st);
            l++;
            dn_out(dno_, proj_ + dn_ch_, ld, L.dn.norm_w, dsh_.nv, eps, M, act_, st, xh_act_);
            mm4(L.dn.out, act_, vw, partial_, H, M, st, xh_act_, vw);
        }
        allreduce_pf(resid_, M, L.post_norm, xn_, &L.gate_up);
        if (L.gate_up.glu) {
            mm4(L.gate_up, xn_, H, reinterpret_cast<float*>(act_), I, M, st, xh_xn_, H, xh_act_, I);
        } else {
            mm4(L.gate_up, xn_, H, proj_, ld, M, st, xh_xn_, H);
            silu_mul(proj_, ld, I, M, act_, st, xh_act_);
        }
        mm4(L.down, act_, I, partial_, H, M, st, xh_act_, I);
        const bf16* next_norm = li + 1 < c_.layers ? layers_[li + 1].in_norm : final_norm_;
        const W4* nxt = nullptr;
        if (li + 1 < c_.layers)
            nxt = layers_[li + 1].full ? &layers_[li + 1].fa.qkv : &layers_[li + 1].dn.in;
        SteerArg sa = steer_arg(li, 0);  // the layer output; each row its sequence's slot (fixed by the graph key)
        if (sa.li >= 0) {
            sa.nrs = M;
            for (size_t i = 0; i < slots.size(); i++)
                for (int j = 0; j < ms[i]; j++) sa.rs[r0[i] + j] = (unsigned char)slots[i];
        }
        allreduce_pf(resid_, M, next_norm, xn_, nxt, sa.li >= 0 ? &sa : nullptr);
        if (dfl_cap_) dfl_tap_layer(li, M, 0);  // [q27-bdfl] DFlash2 taps of every row (the block sequences' rows are read)
    }
    for (size_t i = 0; i < slots.size(); i++)  // grammar-constrained sequences: a mask per row
        if (slots_[slots[i]].constrained)
            head_masks_.push_back({r0[i], ms[i], slots_[slots[i]].mask, mask_words()});
    for (size_t i = 0; i < slots.size(); i++)  // [tool-choice-ban] banned tokens: the slot's one mask on all its rows
        if (slots_[slots[i]].banned) head_masks_.push_back({r0[i], ms[i], slots_[slots[i]].ban, 0});
    bool any_sampling = false;
    unsigned long long full = 0;  // [q27-head4r] the sampled rows: all 64 candidates rescored; greedy rows only the first h4r_
    for (size_t i = 0; i < slots.size(); i++)
        if (slots_[slots[i]].sampling) {
            any_sampling = true;
            for (int j = 0; j < ms[i]; j++) full |= 1ull << (r0[i] + j);
        }
    h4_full_ = full;
    h4_topk_ = any_sampling;  // (head() writes the sampled rows' candidates from the exact values)
    head(lm_head_, xn_, M, bout_);
    h4_full_ = 0;
    h4_topk_ = false;
    if (any_sampling) {  // candidates for the sampled sequences (same logits)
        if (h4r_ == 0) topk_local(logits_, p_.vocab.size(), M, p_.vocab.b, topk_, st);
        allgather_small(topk_, M * kTopK * 2, topk_all_, comm_, rank, ctr_, st);
    }
}

void Worker::mtp_batch(const std::vector<int>& slots, const std::vector<int>& r0,
                       const std::vector<int>& ms, const std::vector<const bf16*>& hsrc, bool kv_only) {
    const int H = c_.hidden, I = p_.inter.size();
    const float eps = c_.eps;
    cudaStream_t st = stream;
    RowsCap cap_guard(rows_cap_, kMaxBatchRows);  // batched step: up to 64 rows on the decode kernels
    int M = 0;
    for (int m : ms) M += m;
    begin_unit(st);  // (LL epoch, ll_idx_, xidx_, the exchange set's epoch)
    for (size_t i = 0; i < slots.size(); i++) {
        const SpecState& ss = slots_[slots[i]].spec;
        mtp_prep(embed_, ss.mtp_tok, hsrc[i], ss.hrow, mtp_.pre_e, mtp_.pre_h, eps, ms[i], H,
                 mtp_in_ + (size_t)r0[i] * 2 * H, st);
    }
    mm4(mtp_.fc, mtp_in_ + p_.fc_k.b, 2 * H, partial_, H, M, st);
    CUDA_CHECK(cudaMemsetAsync(mtp_resid_, 0, (size_t)M * H * 4, st));
    allreduce_add(mtp_resid_, partial_, M, H, comm_, rank, ctr_, st, mtp_.in_norm, eps,
                  h16_ && !dec_gemm_rows(M) ? nullptr : xn_, next_ll(M), false, xh_xn_);
    mm4(mtp_.qkv, xn_, H, proj_, proj_ld_, M, st, xh_xn_, H);
    const int qw = ow_, qbw = ash_.nq * 256;
    AttnSegs g{};
    for (size_t i = 0; i < slots.size(); i++) {
        SeqSlot& sl = slots_[slots[i]];
        for (int h0 = 0; h0 < ms[i]; h0 += kMaxGemvTokens) {  // > 8 rows: two segments (see forward_batch)
            const int z = g.n++, rr = r0[i] + h0, mm = std::min(kMaxGemvTokens, ms[i] - h0);
            CHECK(z < kMaxSegs, "attention segments");
            g.c[z] = AttnSeg{proj_ + (size_t)rr * proj_ld_, qbuf_ + (size_t)rr * qbw, sl.mkc, sl.mvc,
                             h0 ? sl.mpos8 : sl.spec.mtp_pos, sl.rdelta, mm, sl.max_t,
                             attn_work_ + attn_work_floats(ash_) * z, act_ + (size_t)rr * qw,
                             xh_act_ ? xh_act_ + (size_t)rr * qw : nullptr, sl.mkc2, sl.mvc2, sl.split};
            g.max_m = std::max(g.max_m, mm);
        }
    }
    AttnShape a = layer_shape(nullptr);
    if (p_.pos_split) rope_table_seg(g, a, inv_freq_, rtab_, st);
    xchg_fill(a);
    attention_seg(g, a, proj_ld_, mtp_.q_norm, mtp_.k_norm, eps, inv_freq_, st);
    if (kv_only) return;  // [q27-bdfl] (the K / V rows are in the slots' MTP caches: the rest only feeds MTP drafts)
    mm4(mtp_.o, act_, qw, partial_, H, M, st, xh_act_, qw);
    allreduce_add(mtp_resid_, partial_, M, H, comm_, rank, ctr_, st, mtp_.post_norm, eps,
                  h16_ && !dec_gemm_rows(M) ? nullptr : xn_, next_ll(M), false, xh_xn_);
    mm4(mtp_.gate_up, xn_, H, proj_, proj_ld_, M, st, xh_xn_, H);
    silu_mul(proj_, proj_ld_, I, M, act_, st, xh_act_);
    mm4(mtp_.down, act_, I, partial_, H, M, st, xh_act_, I);
    allreduce_add(mtp_resid_, partial_, M, H, comm_, rank, ctr_, st, mtp_.norm, eps, xn_,
                  next_ll(M));
    CUDA_CHECK(cudaMemcpyAsync(mtp_h_, xn_, (size_t)M * H * 2, cudaMemcpyDeviceToDevice, st));
    head(draft_head_, xn_, M, bmout_, true);
}

// QE_DEC_GEMM: the prefill GEMM sizes its thread-local buffers and tunes a new (shape, token bucket) on first
// use, neither of which may happen inside a graph capture: one eager call of every decode weight at the
// largest batch (garbage in scratch buffers, before the first capture of a batched step with such rows)
void Worker::dec_gemm_warm(int) {
    const int H = c_.hidden, I = p_.inter.size();
    int t = kMaxBatchRows;
    cudaStream_t st = stream;
    if (dec_d8_min() > 0) gemm_d8_prepare();  // [q27-rows] its workspaces (no allocation inside a capture)
    auto run = [&](const W4& w, const bf16* x) {
        if (w.glu) gemm_w4(w, x, w.k, reinterpret_cast<float*>(act_), w.n / 2, t, st);
        else gemm_w4(w, x, w.k, w.k == H ? proj_ : partial_, w.k == H ? proj_ld_ : H, t, st);
    };
    // buffer sizes of a whole prefill chunk (no growth later), then the decode row counts (tuner buckets,
    // stream-K plans of 33..64 rows)
    for (int tt : {kChunk, kMaxBatchRows, kMaxGemvW4Tokens + 1}) {
    t = tt;
    for (auto& L : layers_) {
        if (L.full) { run(L.fa.qkv, xn_); run(L.fa.o, act_); }
        else { run(L.dn.in, xn_); run(L.dn.out, act_); }
        run(L.gate_up, xn_);
        run(L.down, act_);
        break;  // shapes repeat: one layer of each kind is enough
    }
    for (auto& L : layers_)
        if (L.full) { run(L.fa.qkv, xn_); run(L.fa.o, act_); break; }
    if (mtp_.fc.is4) {
        run(mtp_.fc.q, mtp_in_);
        run(mtp_.qkv.q, xn_);
        run(mtp_.o.q, act_);
        run(mtp_.gate_up.q, xn_);
        run(mtp_.down.q, act_);
    }
    }
    CUDA_CHECK(cudaStreamSynchronize(st));
    dec_gemm_warm_ = true;
    (void)I;
}

void Worker::run_spec_batch(const std::vector<int>& slots, const std::vector<int>& kvs, int kd,
                            const std::vector<int>* lkr, const std::vector<int>* kav, const std::vector<int>* dring) {
    snap_join();  // [q27-snapasync]
    dpath_use(1);  // the batched steps' decode path (calibration), kept by the inner calls
    struct InBatch { bool& f; explicit InBatch(bool& x) : f(x) { f = true; } ~InBatch() { f = false; } } in_batch(in_batch_);
    attn_rs_ = false;  // row split only for the single-sequence step (launch_step)
    std::string key = std::to_string(kd);
    for (size_t i = 0; i < slots.size(); i++) {
        const int lr = lkr ? (*lkr)[i] : 0;
        key += "|" + std::to_string(slots[i]) + ":" + std::to_string(kvs[i]) + ":" +
               std::to_string((int)slots_[slots[i]].sampling + 2 * (int)slots_[slots[i]].constrained +
                              4 * (int)slots_[slots[i]].banned) +
               (lr > 0 ? "L" + std::to_string(kav ? std::min((*kav)[i], lr) : 0) : "") +
               (dring && (*dring)[i] >= 0 && dfl_ ? "D" + std::to_string((*dring)[i]) : "");
    }
    cudaGraphExec_t bge = batch_graphs_.get(key);
    if (!bge) {
        const auto tcap0 = std::chrono::steady_clock::now();
        const int n = slots.size(), H = c_.hidden;
        std::vector<int> r0(n), ms(n), r1(n), ones(n, 1);
        int M = 0;
        for (int i = 0; i < n; i++) {
            r0[i] = M;
            ms[i] = kvs[i] + 1;
            M += ms[i];
            r1[i] = i;
        }
        const bool off = kd < 0;  // no drafts
        const bool lkb = lkb_on() && !off;
        CHECK(M <= kMaxBatchRows && kd <= kMaxSpecK && (!off || M == n), "batch rows %d", M);
        for (int i = 0; i < n; i++) CHECK(ms[i] <= kPendRows, "rows %d of sequence %d", ms[i], i);
        cudaStream_t st = stream;
        cudaGraph_t g;
        {
            RowsCap cg(rows_cap_, kMaxBatchRows);
            if (dec_gemm_rows(M) && !dec_gemm_warm_) dec_gemm_warm(M);
        }
        CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
        const bool defer = dn_defer_on();
        if (!defer)
            for (int sidx : slots) copy_int(slots_[sidx].dn_save, slots_[sidx].dn_cur, st);
        LkBatch lb;  // lookup drafts (lkb_on): fill at the start, history + scan at the end
        bool any_lk = false, any8 = false;
        if (lkb) {
            lb.n = n;
            for (int i = 0; i < n; i++) {
                SeqSlot& sl = slots_[slots[i]];
                lb.d[i] = sl.lk;
                lb.tokens[i] = sl.spec.tokens;
                lb.emit[i] = sl.spec.emit;
                lb.rows[i] = lkr ? (*lkr)[i] : 0;
                lb.kav[i] = kav ? (*kav)[i] : 0;
                lb.pos[i] = sl.spec.pos;
                lb.pos8[i] = ms[i] > kMaxGemvTokens ? sl.pos8 : nullptr;
                any_lk |= lb.rows[i] > 0;
                any8 |= ms[i] > kMaxGemvTokens;
            }
            lookup_fill_batch(lb, st);  // (always: the same topology with or without lookup rows - graph updates)
        }
        CHECK(!any8 || lkb, "batch rows > 8 per sequence need QE_LKB");
        // [q27-bdfl] sequences drafting with the DFlash2 block: their verify rows' taps feed their context rings
        std::vector<int> dr(n, -1);
        bool any_blk = false;
        for (int i = 0; i < n && dring && dfl_; i++) any_blk |= (dr[i] = (*dring)[i]) >= 0;
        dfl_cap_ = any_blk;
        forward_batch(slots, r0, ms);
        dfl_cap_ = false;
        std::vector<SpecState> v(n);
        // acceptance of all sequences in one launch, not one per sequence (32 serial single-thread
        // launches cost 0.3 ms per step at n = 32)
        AcceptBatch ab;
        ab.n = n;
        ab.m = M;
        for (int i = 0; i < n; i++) {
            SeqSlot& sl = slots_[slots[i]];
            v[i] = sl.spec;
            v[i].out = bout_ + r0[i];
            ab.s[i] = v[i];
            ab.p[i] = sl.sampling ? sl.sp : nullptr;
            ab.k[i] = kvs[i];
            ab.r0[i] = r0[i];
        }
        spec_accept_batch(topk_all_, ngpu_, ab, st);
        if (defer) {  // accepted rows -> stash, committed by the next step (one launch for all)
            DnStashSegs r{};
            r.n = n;
            int nl = 0;
            for (auto& L : layers_)
                if (!L.full) {
                    r.cv[nl] = spec_cv_[nl];
                    r.qk[nl] = spec_qk_[nl];
                    r.gb[nl] = spec_gb_[nl];
                    nl++;
                }
            for (int i = 0; i < n; i++) {
                SeqSlot& sl = slots_[slots[i]];
                r.r0[i] = r0[i];
                r.cur[i] = sl.dn_cur;
                r.pn[i] = sl.dn_pn;
                r.pend[i] = sl.dn_pend;
                r.acc[i] = sl.spec.acc;
                r.save[i] = sl.dn_save;
                r.fin[i] = ms[i] == 1 && dn_direct_on() && dn_lazy_t(dsh_) == 1;
                r.m[i] = ms[i];
            }
            dn_stash_seg(r, nl, dn_ch_, dsh_, st);
        } else {  // delta-net states after each sequence's accepted rows, one launch for all
            DnReplaySegs rp{};
            rp.n = n;
            int nl = 0;
            for (auto& L : layers_)
                if (!L.full) {
                    rp.cv[nl] = spec_cv_[nl];
                    rp.qk[nl] = spec_qk_[nl];
                    rp.gb[nl] = spec_gb_[nl];
                    for (int i = 0; i < n; i++) rp.S[i][nl] = slots_[slots[i]].S[nl];
                    nl++;
                }
            for (int i = 0; i < n; i++) {
                rp.r0[i] = r0[i];
                rp.cur[i] = slots_[slots[i]].dn_cur;
                rp.acc[i] = slots_[slots[i]].spec.acc;
            }
            dn_replay_seg(rp, nl, dn_ch_, dsh_, dn_slot_floats_, st);
        }
        for (int i = 0; i < n; i++)  // [q27-bdfl] context rows of the verified rows (positions *pos + row, before the advance)
            if (dr[i] >= 0) {
                dfl_ring_select(dr[i]);
                dfl_ctx_rows(0, ms[i], slots_[slots[i]].spec.pos, r0[i]);
            }
        std::vector<const bf16*> hs(n);
        for (int i = 0; i < n; i++) hs[i] = xn_ + (size_t)r0[i] * H;
        if (lkb) {  // the MTP pass's second segments: mtp_pos (set by accept) + 8 (always: same topology)
            LkBatch pb = lb;
            for (int i = 0; i < n; i++) {
                pb.pos[i] = slots_[slots[i]].spec.mtp_pos;
                pb.pos8[i] = ms[i] > kMaxGemvTokens ? slots_[slots[i]].mpos8 : nullptr;
            }
            lookup_pos8_batch(pb, st);
        }
        // [q27-bdfl] every sequence drafts with the block: the MTP pass only keeps their MTP caches (K / V) current
        const bool all_blk = any_blk && std::count(dr.begin(), dr.end(), -1) == 0;
        if (!off) mtp_batch(slots, r0, ms, hs, all_blk);
        // (review L4) with all_blk the MTP head did not run, so bmout_ holds no drafts of this step: no select, and the
        // finish only takes the anchor and advances the position (dfl_block below writes tokens[1..7]; the next accept
        // rewrites the MTP fields that select would set)
        const int kmtp = all_blk || off ? 0 : kd;
        SpecBatch sbt;
        for (int i = 0; i < n && kmtp > 0; i++) {
            v[i].mtp_out = bmout_ + r0[i];
            sbt.s[sbt.n++] = v[i];
        }
        spec_select_batch(sbt, st);
        for (int r = 1; r < kmtp; r++) {
            for (int i = 0; i < n; i++)
                hs[i] = mtp_h_ + (size_t)(r == 1 ? r0[i] : i) * H;
            mtp_batch(slots, r1, ones, hs);
            for (int i = 0; i < n; i++) {
                v[i].mtp_out = bmout_ + i;
                spec_append(v[i], r, st);
            }
        }
        SpecBatch fb;
        for (int i = 0; i < n; i++) fb.s[fb.n++] = v[i];
        spec_finish_batch(fb, kmtp, st);
        for (int i = 0; i < n; i++)  // [q27-bdfl] the block drafter's 7 drafts replace the MTP drafts (tokens[0] = the anchor)
            if (dr[i] >= 0) {
                dfl_ring_select(dr[i]);
                dfl_block(&slots_[slots[i]].spec);
            }
        if (lkb) lookup_step_batch(lb, st);  // drafts for the next step (count at emit[31])
        CUDA_CHECK(cudaStreamEndCapture(st, &g));
        const auto tcap1 = std::chrono::steady_clock::now();
        // (the batched step and the conditional lookup chain of run_spec need their graph: the reserve is what keeps them going)
        if (!batch_update(key, g, &bge)) CHECK(instantiate(&bge, g), "out of VRAM for a batched-step graph");
        static double tcap_tot = 0;
        tcap_tot += std::chrono::duration<double, std::milli>(tcap1 - tcap0).count();
        CUDA_CHECK(cudaGraphDestroy(g));
        batch_graphs_.put(key, bge);
        static const bool stats = env_int("QE_GRAPH_STATS", 0);
        if (stats) {  // capture + instantiate cost of batch graphs (rank 0)
            static int cnt = 0;
            static double tot = 0;
            tot += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tcap0).count();
            if (rank == 0 && ++cnt % 20 == 0)
                fprintf(stderr, "[graphs] %d batch captures, %.1f ms each, capture %.1f (n=%d), updates %lld ok %lld failed\n", cnt,
                        tot / cnt, tcap_tot / cnt, n, bupd_ok_, bupd_fail_);
        }
    }
    CUDA_CHECK(cudaGraphLaunch(bge, stream));
    blaunch_[1] = blaunch_[0];
    blaunch_[0] = bge;
}

// structure of a batched-step key: the sequences and their modes without the row counts
static std::string batch_skey(const std::string& key) {
    std::string r;
    size_t i = key.find('|');
    if (i == std::string::npos) return key;
    r = key.substr(0, i);  // kd
    while (i != std::string::npos) {
        const size_t j = key.find('|', i + 1);
        const std::string t = key.substr(i + 1, j == std::string::npos ? std::string::npos : j - i - 1);
        const size_t a = t.find(':'), b = t.find(':', a + 1);
        std::string mode = t.substr(b + 1);
        const bool blk = mode.find('D') != std::string::npos;  // [q27-bdfl] block drafting (its ring index may differ: review L3)
        const size_t l = mode.find_first_of("LD");
        if (l != std::string::npos) mode = mode.substr(0, l);
        r += "|" + t.substr(0, a) + ":" + mode + (blk ? "D" : "");
        i = j;
    }
    return r;
}

bool Worker::batch_update(const std::string& key, cudaGraph_t g, cudaGraphExec_t* out) {
    const std::string sk = batch_skey(key);
    // the least recently used cached graph of the same structure that is not (maybe) in flight
    auto best = batch_graphs_.m.end();
    for (auto it = batch_graphs_.m.begin(); it != batch_graphs_.m.end(); ++it) {
        if (it->second.g == blaunch_[0] || it->second.g == blaunch_[1]) continue;
        if (batch_skey(it->first) != sk) continue;
        if (best == batch_graphs_.m.end() || it->second.used < best->second.used) best = it;
    }
    if (best == batch_graphs_.m.end()) return false;
    cudaGraphExecUpdateResultInfo info;
    if (cudaGraphExecUpdate(best->second.g, g, &info) != cudaSuccess) {
        cudaGetLastError();
        bupd_fail_++;
        return false;
    }
    *out = best->second.g;
    batch_graphs_.m.erase(best);  // now the new key's graph (put by the caller)
    bupd_ok_++;
    return true;
}

void Worker::head_topk(const Lin& w, const bf16* x, int m) {
    const int V = p_.vocab.size();
    if (h4r_ > 0 && &w == &lm_head_) {  // [q27-head4r] sampling: the exact values of the INT4 top-64 (= kTopK), masks first
        head4(x, m, ~0ull);
        h4_topk(h4ws_, m, h4_R_, ~0ull, h4r_, p_.vocab.b, topk_, stream);
    } else {
        gemv(w, x, c_.hidden, logits_, V, m, stream);
        apply_head_masks();
        topk_local(logits_, V, m, p_.vocab.b, topk_, stream);
    }
    allgather_small(topk_, m * kTopK * 2, topk_all_, comm_, rank, ctr_, stream);
}

int dec38_max() {
    static const int v = env_int("QE_DEC38_MAX", kD8RsMax);
    return v;
}

AttnShape Worker::layer_shape(const Layer* L, int win) const {
    AttnShape a = ash_;
    a.kc2 = L ? L->fa.kc2 : mtp_.kc2;
    a.vc2 = L ? L->fa.vc2 : mtp_.vc2;
    a.fp8 = L ? kv_fp8_ : mtp_fp8();
    a.kv4 = L && kv4_;
    a.k4k = kv4_k_;
    a.k4v = kv4_v_;
    a.k4cap = kv4_cap_;
    a.ks = L ? L->fa.ks : mtp_ks_ * mtp_sc_mul_;
    a.vs = L ? L->fa.vs : mtp_vs_ * mtp_sc_mul_;
    // quality gate only: QE_KVQ_EMU fake-quantises the main layers' K / V at the write (bf16 cache, QE_KV_FP8=0);
    // QE_KVQ_EMU_MTP=1 the MTP layer too
    static const int kvemu = env_int("QE_KVQ_EMU", 0), kvemu_mtp = env_int("QE_KVQ_EMU_MTP", 0);
    a.kvemu = (!a.fp8 && (L || kvemu_mtp)) ? kvemu : 0;
    static const int kvsink = env_int("QE_KVQ_SINK", 0);
    a.kvsink = kvsink;
    // MTP drafts only need recent context: a sliding window bounds their KV reads at long
    // context. win < 0 means the dec8_first default (32K beyond 144K); the recursive draft
    // passes pass a tighter window (see run_spec), the verification pass keeps full attention.
    if (!L && a.fp8) a.win = win;
    // QE_DEC_CHUNK_MIN: fp8 decode split rule (default -1 = ~38 splits up to 52K keys; 0 = old L/82; N > 0 = old
    // rule with >= N keys per split). Length-only, so it never breaks MTP == greedy / batched == alone.
    static const int dcm = env_int("QE_DEC_CHUNK_MIN", -1);
    a.dchunk_min = dcm;
    a.d38max = dec38_max();
    a.d8rs = L && attn_rs_ ? 1 : 0;
    if (!L) a.rpos3 = nullptr;  // MTP drafts: text positions (image rows only matter for drafts)
    return a;
}

void Worker::attend(const AttnShape& a, const bf16* q, const void* kc, const void* vc,
                    const int* pos, int m, const float* proj, bf16* out, __half* xh) {
    if (!proj) proj = proj_;
    if (!out) out = act_;
    if (m <= kMaxGemvTokens) {
        attention(q, kc, vc, a, proj, proj_ld_, pos, m, attn_work_, out, stream, xh);
    } else if (verify_ && m <= kPendRows) {
        // a lookup verification of up to 16 rows: the decode attention in two halves of <= 8 rows (each row's
        // result as in any decode step; the second half's exchange in its own slot)
        const int qbw = ash_.nq * 256;
        attention(q, kc, vc, a, proj, proj_ld_, pos, kMaxGemvTokens, attn_work_, out, stream, xh);
        AttnShape a2 = a;
        xchg_fill(a2);
        spec_add_pos(pos8_, pos, kMaxGemvTokens, stream);
        const size_t r0 = kMaxGemvTokens;
        attention(q + r0 * qbw, kc, vc, a2, proj + r0 * proj_ld_, proj_ld_, pos8_, m - kMaxGemvTokens,
                  attn_work_ + attn_work_floats(ash_), out + r0 * ow_, stream, xh ? xh + r0 * ow_ : nullptr);
    } else
        attention_prefill(q, kc, vc, a, proj, proj_ld_, pos, m, out, stream, pattn_work_,
                          pattn_work_floats_);
}

// bf16 output mode of the W4A8 GEMM (gemm.cu of the prefill-gemm-floor branch): the partial rows
// that only feed the deferred prefill all-reduce are written as bf16 (the AR rounds them to bf16
// anyway: bit-identical sums, half the bytes). Weak: without that GEMM the mode is off.
extern void gemm_set_out_bf16(bool on) __attribute__((weak));
static bool part_bf16_on(bool defer) {
    return defer && &gemm_set_out_bf16 != nullptr;
}
// matmul into the partial rows of a deferred all-reduce, in bf16 when pb
void Worker::matmul_part(const W4& w, const bf16* x, int ldx, int m, size_t row0, bool pb) {
    if (pb) gemm_set_out_bf16(true);
    matmul(w, x, ldx, pb ? reinterpret_cast<float*>(reinterpret_cast<bf16*>(partial_) + row0 * c_.hidden)
                         : partial_ + row0 * c_.hidden, c_.hidden, m, stream);
    if (pb) gemm_set_out_bf16(false);
}

// QE_DBG_SKIP (timing experiments only, the results are wrong): bit 1 = deferred AR tail (one row
// kept, it zeroes the GEMM counter), 2 = DeltaNet between in_proj and out_proj, 4 = MTP pass of
// prefill chunks, 8 = prefill attention core, 16 = the ab projection, 32 = the all-reduce wait,
// 64 = the prefill all-reduce kernels themselves
static int dbg_skip() { return env_int("QE_DBG_SKIP", 0); }

// QE_LSA_DUMP=<dir> (debug): for the prefill micro-batch holding position QE_LSA_DUMP_POS,
// write each full-attention layer's q rows (this card's heads, bf16) and this card's K / V arrays (fp8 bytes, owned
// keys before the batch's end) with their position maps, for the Python reference. QE_LSA_DUMP_LAYERS: comma list of
// full-attention ordinals (default all). Synchronous, eager prefill only.
static void lsa_dump(const Worker& w, int rank, int li, int ord, const AttnShape& a, const CardPlan& p, int p0, int mb,
                     const bf16* q, const void* kc, const void* vc, float ks, float vs, cudaStream_t st) {
    static const char* dir = env_str("QE_LSA_DUMP");
    static const int at = env_int("QE_LSA_DUMP_POS", -1);
    if (!dir || at < p0 || at >= p0 + mb || a.split) return;
    if (const char* ls = env_str("QE_LSA_DUMP_LAYERS")) {
        bool hit = false;
        for (const char* c = ls; *c;) {
            if (atoi(c) == ord) hit = true;
            while (*c && *c != ',') c++;
            if (*c) c++;
        }
        if (!hit) return;
    }
    CUDA_CHECK(cudaStreamSynchronize(st));
    const int end = p0 + mb;
    char fn[512];
    snprintf(fn, sizeof fn, "%s/L%02d_r%d.json", dir, ord, rank);
    FILE* f = fopen(fn, "w");
    CHECK(f, "open %s", fn);
    fprintf(f, "{\"layer\": %d, \"ord\": %d, \"rank\": %d, \"p0\": %d, \"mb\": %d, \"nq\": %d, \"q0\": %d, "
               "\"ks\": %.9g, \"vs\": %.9g, \"fp8\": %d, \"kv\": [", li, ord, rank, p0, mb, a.nq, p.q_heads.b, ks, vs, a.fp8);
    std::vector<char> buf;
    for (int j = 0; j < a.nkv; j++) {
        const PosMap& m = a.kv_pm[j];
        const size_t es = a.fp8 ? 1 : 2, rows = pm_rank(m, end), o = head_rows(a, j, a.max_t) * 256 * es;
        fprintf(f, "%s{\"g\": %d, \"P\": %d, \"A\": %d, \"O\": %d, \"rows\": %zu}", j ? ", " : "", p.kv_heads.b + j, m.P,
                m.A, m.O, rows);
        for (int kv = 0; kv < 2; kv++) {
            buf.resize(rows * 256 * es);
            CUDA_CHECK(cudaMemcpy(buf.data(), (const char*)(kv ? vc : kc) + o, buf.size(), cudaMemcpyDeviceToHost));
            snprintf(fn, sizeof fn, "%s/L%02d_r%d_%c%d.bin", dir, ord, rank, kv ? 'v' : 'k', p.kv_heads.b + j);
            FILE* g = fopen(fn, "wb");
            CHECK(g, "open %s", fn);
            fwrite(buf.data(), 1, buf.size(), g);
            fclose(g);
        }
    }
    fprintf(f, "]}\n");
    fclose(f);
    buf.resize((size_t)mb * a.nq * 256 * 2);
    CUDA_CHECK(cudaMemcpy(buf.data(), q, buf.size(), cudaMemcpyDeviceToHost));
    snprintf(fn, sizeof fn, "%s/L%02d_r%d_q.bin", dir, ord, rank);
    FILE* g = fopen(fn, "wb");
    CHECK(g, "open %s", fn);
    fwrite(buf.data(), 1, buf.size(), g);
    fclose(g);
    (void)w;
}

