// 27B worker (Worker: one card): decode forward and its all-reduces. Lines 2055-2278 of engine_worker.cpp before the q27 split.
// Holds: forward, xn_bf16, early_gemv_mask, allreduce_early, early_join, allreduce_pf.
// Piece of engine_worker.cpp, included there at file scope in the old order; not a standalone file.
void Worker::forward(int m, bool logits, bool spec) {
    snap_join();  // [q27-snapasync]
    // [q27-rows] test only (QE_TEST_D8_PF=1): a 17..48-row prompt chunk runs the batched step's matmul rules (row cap 64:
    // d8 / H16 as mm4 picks them), for a teacher-forced KL of the batched-path numerics
    static const int test_d8_pf = env_int("QE_TEST_D8_PF", 0);
    RowsCap test_cap(rows_cap_, test_d8_pf && !spec && m >= 17 && m <= 48 ? kMaxBatchRows : rows_cap_);
    const int H = c_.hidden, I = p_.inter.size();
    const float eps = c_.eps;
    cudaStream_t st = stream;
    begin_unit(st);  // (LL epoch, ll_idx_, xidx_, the exchange set's epoch)
    if (!spec) dn_flush_cur(st);  // deferred commit of the last verification step
    embed_gather(embed_, tokens_, m, H, resid_, st);
    const int qw = ow_, vw = dsh_.nv * 128;
    __half* xhx = m <= rows_cap_ ? xh_xn_ : nullptr;   // XH copies (null: fallback packing / off)
    __half* xha = m <= rows_cap_ ? xh_act_ : nullptr;
    rmsnorm(resid_, layers_[0].in_norm, m, H, eps, xn_, st, xhx);
    if (p_.pos_split) rope_table(ash_, pos_, m, inv_freq_, rtab_, st);  // (only rdelta / rpos3 of the shape matter)
    int li = 0;  // delta-net layer index
    bool early_in = false;  // this layer's input GEMV already launched by allreduce_early
    for (int i = 0; i < c_.layers; i++) {
        Layer& L = layers_[i];
        // xn_ holds input_layernorm(resid) here (fused into the previous all-reduce)
        if (L.full) {
            if (!early_in) mm4(L.fa.qkv, xn_, H, proj_, proj_ld_, m, st, xhx, H);
            AttnShape a = layer_shape(&L);
            a.pf_p0 = pf_p0_;
            if (sib_cap_ && spec) a.sib = sib_;  // [q27-sib] tree step
            xchg_fill(a);
            attn_prep(proj_, proj_ld_, a, L.fa.q_norm, L.fa.k_norm, eps, inv_freq_, pos_, m,
                      qbuf_, L.fa.kc, L.fa.vc, st);
            verify_ = spec;
            const bool lsa = lsa_use_ && !a.split && a.fp8 && m <= kChunk;
            if (lsa)  // LSA: sizes from the device positions, one graph for every context
                lsa_rows(i / 4, L, a, qbuf_, pos_, m, c_.max_pos / kLsaBlk * LSA_BPB, proj_, act_);
            else
                attend(a, qbuf_, L.fa.kc, L.fa.vc, pos_, m, nullptr, nullptr, xha);
            verify_ = false;
            // prefill attention (m > 8) and LSA do not write XH: fallback packing
            mm4(L.fa.o, act_, qw, partial_, H, m, st, !lsa && (m <= kMaxGemvTokens || (spec && m <= kPendRows)) ? xha : nullptr, qw);
        } else {
            const size_t abs = (size_t)kChunk * 2 * dsh_.ab_pad;
            static const bool ab_par = env_int("QE_AB_PAR", 1);
            if (early_in) {  // dn_in runs on pf_stream_ (allreduce_early): ab here, then join
                gemv_w16h(L.dn.abh, xhx, H, ab_, 2 * dsh_.ab_pad, m, st, kAbSplits, abs);
                early_join();
            } else if (m <= kMaxGemvTokens && ab_par) {  // the small gate projection beside in_proj
                cudaEvent_t fork = ev(), join = ev();
                CUDA_CHECK(cudaEventRecord(fork, st));
                CUDA_CHECK(cudaStreamWaitEvent(pf_stream_, fork, 0));
                if (xhx) gemv_w16h(L.dn.abh, xhx, H, ab_, 2 * dsh_.ab_pad, m, pf_stream_, kAbSplits, abs);
                else gemv_w16(L.dn.ab, xn_, H, ab_, 2 * dsh_.ab_pad, m, pf_stream_, kAbSplits, abs);
                CUDA_CHECK(cudaEventRecord(join, pf_stream_));
                mm4(L.dn.in, xn_, H, proj_, proj_ld_, m, st, xhx, H);
                CUDA_CHECK(cudaStreamWaitEvent(st, join, 0));
            } else {
                mm4(L.dn.in, xn_, H, proj_, proj_ld_, m, st, xhx, H);
                if (xhx)  // XH path (m <= rows_cap_): bf16 xn_ is not written for this norm
                    gemv_w16h(L.dn.abh, xhx, H, ab_, 2 * dsh_.ab_pad, m, st, kAbSplits, abs);
                else if (m <= rows_cap_)
                    // every decode-path row count (a lookup verification of 9..16 rows included) takes the GEMV, as
                    // forward_batch does: gemm_w16 here (it served m > 8 before) sums in another order, so with
                    // QE_GEMV_H16=0 a sequence verifying lookup drafts alone differed from the same sequence in a
                    // batched step (test_pool batch == alone with lookup; the H16 path never had this branch)
                    gemv_w16(L.dn.ab, xn_, H, ab_, 2 * dsh_.ab_pad, m, st, kAbSplits, abs);
                else
                    gemm_w16(L.dn.ab, xn_, H, ab_, 2 * dsh_.ab_pad, m, st, kAbSplits, abs);
            }
            // speculative verification keeps each layer's inputs for dn_replay
            float* cv = spec ? spec_cv_[li] : conv_out_;
            float* qk = spec ? spec_qk_[li] : dn_qk_;
            float* gb = spec ? spec_gb_[li] : dn_gb_;
            const int* pn = spec && dn_defer1_on() ? dn_pn_ : nullptr;  // deferred commit
            const float* pend = pn ? dn_pend_ + li * dn_pend_layer_floats() : nullptr;
            li++;
            const int* sib = sib_cap_ && spec ? sib_ : nullptr;  // [q27-sib] tree step
            if (dn_fuse_on() && m <= 13) {  // dn_convqk: ring slots of the step must not overlap
                dn_convqk(proj_, proj_ld_, dn_ch_, L.dn.conv_w, L.dn.hist, pos_, m, cv, dsh_, ab_,
                          L.dn.A, L.dn.dt_bias, qk, gb, st, sib);
                dn_core_only(cv, dn_ch_, dsh_, L.dn.S, dn_slot_floats_, dn_cur_, m, spec, qk, gb,
                             dno_, st, pn, pend, sib);
            } else {
                CHECK(!sib, "tree steps need the fused DeltaNet front end");
                dn_conv(proj_, proj_ld_, dn_ch_, L.dn.conv_w, L.dn.hist, pos_, m, cv, st);
                dn_core(cv, dn_ch_, dsh_, ab_, L.dn.A, L.dn.dt_bias, L.dn.S, dn_slot_floats_,
                        dn_cur_, m, spec, qk, gb, dno_, st, 0, pn, pend);
            }
            dn_out(dno_, proj_ + dn_ch_, proj_ld_, L.dn.norm_w, dsh_.nv, eps, m, act_, st, xha);
            mm4(L.dn.out, act_, vw, partial_, H, m, st, xha, vw);
        }
        if (L.gate_up.glu && allreduce_early(m, L.post_norm, L.gate_up, reinterpret_cast<float*>(act_), I, xha, I, true, 1)) {
        } else if (allreduce_pf(resid_, m, L.post_norm, xn_, &L.gate_up), L.gate_up.glu) {
            // fused silu(gate) * up epilogue -> bf16 act_ (+ XH copy)
            mm4(L.gate_up, xn_, H, reinterpret_cast<float*>(act_), I, m, st, xhx, H, xha, I);
        } else {
            mm4(L.gate_up, xn_, H, proj_, proj_ld_, m, st, xhx, H);
            silu_mul(proj_, proj_ld_, I, m, act_, st, xha);
        }
        mm4(L.down, act_, I, partial_, H, m, st, xha, I);
        const bf16* next_norm = i + 1 < c_.layers ? layers_[i + 1].in_norm : final_norm_;
        const W4* nxt = nullptr;
        if (i + 1 < c_.layers) nxt = layers_[i + 1].full ? &layers_[i + 1].fa.qkv : &layers_[i + 1].dn.in;
        // the layer output: its steering (fused into the all-reduce; the early-GEMV all-reduce has no hook)
        const SteerArg sa = steer_arg(i, cur_slot_);
        early_in = nxt && !debug_hidden && sa.li < 0 && !cap_ && !(dfl_cap_ && dfl_is_tap(i)) &&
                   allreduce_early(m, next_norm, *nxt, proj_, proj_ld_, nullptr, 0, layers_[i + 1].full,
                                   layers_[i + 1].full ? 2 : 4);
        if (!early_in) allreduce_pf(resid_, m, next_norm, xn_, nxt, sa.li >= 0 ? &sa : nullptr);
        if (dfl_cap_) dfl_tap_layer(i, m, 0);  // DFlash2 drafter taps (residual after layer i, rows of this pass)
        if (cap_) capture_rows(i, m);
        if (debug_hidden) {
            CUDA_CHECK(cudaMemcpyAsync(debug_hidden + (size_t)i * m * H, resid_,
                                       (size_t)m * H * 4, cudaMemcpyDeviceToHost, st));
        }
    }
    if (!spec) dn_commit(dn_cur_, nullptr, m, st);
    if (logits) {
        // prompt chunks only need the last row; spec verification samples in run_spec
        // (a lookup verification of up to 16 rows: every row)
        const bool all = m <= kMaxGemvTokens || (spec && m <= kPendRows);
        const bf16* x = all ? xn_ : xn_ + (size_t)(m - 1) * H;
        const int rows = all ? m : 1;
        int* out = all ? out_tok_ : out_tok_ + m - 1;
        mask_current(rows, spec);
        if (!sampling) {
            head(lm_head_, x, rows, out);
        } else {
            head_topk(lm_head_, x, rows);
            if (!spec) sample_rows(topk_all_, ngpu_, rows, sp_, out, st);
        }
    }
}

// the bf16 copy of a fused norm output is needed unless the H16 kernels consume the XH copy instead:
// `next` is the W4 matrix fed by this norm (the DeltaNet `ab` projection reads XH too); the final norm
// (next == null) feeds lm_head in bf16
bf16* Worker::xn_bf16(bf16* xn, int m, const W4* next) {
    if (!h16_ || m > rows_cap_ || xn != xn_ || !next || dec_gemm_rows(m)) return xn;
    return nullptr;
}

// QE_EARLY_GEMV: bit mask of the consumer sites (1 gate_up, 2 next full-attention qkv, 4 next DeltaNet in);
// 1 alone is read as "all" (7)
static int early_gemv_mask() {
    static const int v = [] {
        const int e = env_int("QE_EARLY_GEMV", 0);
        return e == 1 ? 7 : e;
    }();
    return v;
}

bool Worker::allreduce_early(int m, const bf16* norm, const W4& w, float* y, int ldy, __half* yh, int ldyh,
                             bool join, int site) {
    static const int ll16 = env_int("QE_LL16", 1);
    static const int ranks = env_int("QE_EARLY_RANKS", 7);  // GPUs using it
    if (w.bits != 4 || !(early_gemv_mask() & site) || !((ranks >> rank) & 1) || !h16_ || ngpu_ < 2 || m > 8 || !use_ll_ || ll16 <= 0 || m < ll16 || !xh_xn_)
        return false;
    static const int depth = env_int("QE_EARLY_DEPTH", -1);
    static const bool fused = env_set("QE_EARLY_FUSED") ? env_int("QE_EARLY_FUSED", true) != 0 : true;
    if (fused && (!comm_.p2p || comm_decode_view(comm_).hview)) return false;  // (host decode path: no early AR, as QE_P2P=0)
    const int ll = next_ll(m);
    if (ll < 0) return false;
    if (fused) {  // the all-reduce runs inside the consumer GEMV (blocks 0 .. m-1): one kernel, one stream
        FusedAR fa{};
        fa.resid = resid_;
        fa.partial = partial_;
        fa.h = c_.hidden;
        fa.rank = rank;
        fa.idx = ll;
        fa.m = m;
        fa.c = comm_;  // (P2P only: the host decode path returned above)
        fa.epoch = ctr_.epoch;
        fa.norm_w = norm;
        fa.eps = c_.eps;
        fa.xh = xh_xn_;
        fa.ready = ready_;
        gemv_w4h_early(w, xh_xn_, c_.hidden, y, ldy, m, depth >= 0 ? depth : 2, ready_, 0, stream, ctr_.epoch, ll,
                       yh, ldyh, &fa);
        early_join_ev_ = nullptr;
        return true;
    }
    cudaEvent_t fork = ev();
    CUDA_CHECK(cudaEventRecord(fork, stream));
    CUDA_CHECK(cudaStreamWaitEvent(pf_stream_, fork, 0));
    CUDA_CHECK(cudaStreamWaitEvent(comm_stream_, fork, 0));
    CommCounters c2 = ctr_;
    c2.ready = ready_;
    // the all-reduce on the high-priority stream (its blocks must be resident before the waiting GEMV
    // fills the SMs: block dispatch prefers higher-priority streams), then the waiting GEMV
    allreduce_add(resid_, partial_, m, c_.hidden, comm_, rank, c2, comm_stream_, norm, c_.eps, nullptr, ll, false,
                  xh_xn_);
    cudaEvent_t ar_done = ev();
    CUDA_CHECK(cudaEventRecord(ar_done, comm_stream_));
    gemv_w4h_early(w, xh_xn_, c_.hidden, y, ldy, m, depth >= 0 ? depth : 2, ready_, 0,
                   pf_stream_, ctr_.epoch, ll, yh, ldyh);
    early_join_ev_ = ev();
    CUDA_CHECK(cudaEventRecord(early_join_ev_, pf_stream_));
    CUDA_CHECK(cudaStreamWaitEvent(stream, ar_done, 0));  // resid_ / xh_xn_ for the main stream
    if (join) early_join();
    return true;
}

void Worker::early_join() {
    if (early_join_ev_) CUDA_CHECK(cudaStreamWaitEvent(stream, early_join_ev_, 0));
}

void Worker::allreduce_pf(float* resid, int m, const bf16* norm, bf16* xn, const W4* next, const SteerArg* sa) {
    const int ll = next_ll(m);
    allreduce_add(resid, partial_, m, c_.hidden, comm_, rank, ctr_, stream, norm, c_.eps,
                  xn_bf16(xn, m, next), ll, false, xn == xn_ && m <= rows_cap_ ? xh_xn_ : nullptr, false, 0, false,
                  nullptr, sa);
}

