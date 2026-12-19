// 27B worker (Worker: one card): MTP drafts. Lines 3549-3711 of engine_worker.cpp before the q27 split.
// Holds: mtp_draft_win, mtp_forward, mtp_forward_prefill, overlap_min.
// Piece of engine_worker.cpp, included there at file scope in the old order; not a standalone file.
// recursive MTP draft passes (2..k) may use a tighter sliding window than the verification pass:
// they only affect which tokens are proposed, never the output. QE_MTP_WINDOW sets it (default:
// the dec8_first rule, i.e. 32K beyond 144K); QE_MTP_WINDOW2 overrides it for these passes only.
static int mtp_draft_win() {
    static const int w = env_int("QE_MTP_WINDOW2", env_int("QE_MTP_WINDOW", -1));
    return w;
}

void Worker::mtp_forward(int m, const int* pos, const int* tok, const bf16* hsrc, const int* hrow,
                         bool logits, int win, bool kv_only) {
    const int H = c_.hidden, I = p_.inter.size();
    const float eps = c_.eps;
    cudaStream_t st = stream;
    begin_unit(st);  // (LL epoch, ll_idx_, xidx_, the exchange set's epoch)
    mtp_prep(embed_, tok, hsrc, hrow, mtp_.pre_e, mtp_.pre_h, eps, m, H, mtp_in_, st);
    mm4(mtp_.fc, mtp_in_ + p_.fc_k.b, 2 * H, partial_, H, m, st);
    CUDA_CHECK(cudaMemsetAsync(mtp_resid_, 0, (size_t)m * H * 4, st));
    __half* xhx = m <= rows_cap_ ? xh_xn_ : nullptr;
    __half* xha = m <= rows_cap_ ? xh_act_ : nullptr;
    allreduce_add(mtp_resid_, partial_, m, H, comm_, rank, ctr_, st, mtp_.in_norm, eps,
                  xhx ? nullptr : xn_, next_ll(m), false, xhx);
    mm4(mtp_.qkv, xn_, H, proj_, proj_ld_, m, st, xhx, H);
    AttnShape a = layer_shape(nullptr, win);  // MTP cache stays bf16 (no calibrated scales)
    if (p_.pos_split) rope_table(a, pos, m, inv_freq_, rtab_, st);
    xchg_fill(a);
    attn_prep(proj_, proj_ld_, a, mtp_.q_norm, mtp_.k_norm, eps, inv_freq_, pos, m, qbuf_,
              mtp_.kc, mtp_.vc, st);
    if (kv_only) return;  // (the K / V rows are in the cache: the rest of the layer only feeds logits and the chain)
    verify_ = m <= kPendRows;
    attend(a, qbuf_, mtp_.kc, mtp_.vc, pos, m, nullptr, nullptr, xha);
    verify_ = false;
    mm4(mtp_.o, act_, ow_, partial_, H, m, st, m <= kPendRows ? xha : nullptr, ow_);
    allreduce_add(mtp_resid_, partial_, m, H, comm_, rank, ctr_, st, mtp_.post_norm, eps,
                  xhx ? nullptr : xn_, next_ll(m), false, xhx);
    mm4(mtp_.gate_up, xn_, H, proj_, proj_ld_, m, st, xhx, H);
    silu_mul(proj_, proj_ld_, I, m, act_, st, xha);
    mm4(mtp_.down, act_, I, partial_, H, m, st, xha, I);
    allreduce_add(mtp_resid_, partial_, m, H, comm_, rank, ctr_, st, mtp_.norm, eps, xn_,
                  next_ll(m));
    CUDA_CHECK(cudaMemcpyAsync(mtp_h_, xn_, (size_t)m * H * 2, cudaMemcpyDeviceToDevice, st));
    if (logits) {
        if (m <= kPendRows) head(draft_head_, xn_, m, spec_.mtp_out, true);  // (16: lookup verification rows)
        else head(draft_head_, xn_ + (size_t)(m - 1) * H, 1, spec_.mtp_out + m - 1, true);
    }
}

// MTP layer over a prefill chunk (hidden rows xn_, tokens spec_.mtp_tok, positions pos_) in the two
// micro-batches of forward_prefill: the fc all-reduce runs on the comm stream next to the other
// micro-batch's GEMMs, with the deferred tail (resid + norm + int8 of the qkv GEMM) on this stream;
// then K / V of every row into the cache and, for the last chunk, the last row through the whole layer.
// Same per-row arithmetic as mtp_forward.
void Worker::mtp_forward_prefill(int m, bool logits) {
    const int H = c_.hidden;
    const float eps = c_.eps;
    cudaStream_t st = stream, cs = comm_stream_;
    const int m0 = m < 256 ? m / 2 : std::min(m - 64, std::max(128, (m / 2 + 127) / 128 * 128));
    const int r0s[2] = {0, m0}, mbs[2] = {m0, m - m0};
    add_int(pos_mb_, pos_, m0, st);
    const int* poss[2] = {pos_, pos_mb_};
    begin_unit(st);  // (LL epoch, ll_idx_, xidx_, the exchange set's epoch)
    mtp_prep(embed_, spec_.mtp_tok, xn_, nullptr, mtp_.pre_e, mtp_.pre_h, eps, m, H, mtp_in_, st);
    CUDA_CHECK(cudaMemsetAsync(mtp_resid_, 0, (size_t)m * H * 4, st));
    AttnShape a0 = layer_shape(nullptr);
    for (int b = 0; b < 2; b++) {
        AttnShape a = a0;
        a.xrow0 = r0s[b];
        if (p_.pos_split) rope_table(a, poss[b], mbs[b], inv_freq_, rtab_, st);
    }
    cudaEvent_t ready[2] = {nullptr, nullptr};
    const bf16* pending[2] = {nullptr, nullptr};
    bool pending_glu[2] = {false, false}, pending_i8only[2] = {false, false};
    bool defer_ok[2];
    for (int b = 0; b < 2; b++) defer_ok[b] = allreduce_deferrable(comm_, mbs[b], H, r0s[b]);
    bool pb[2];
    for (int b = 0; b < 2; b++) pb[b] = part_bf16_on(defer_ok[b]) && mtp_.fc.is4 && mtp_.o.is4 && mtp_.down.is4;
    auto reduce = [&](int b, const bf16* norm, bool glu_next, bool i8only) {
        cudaEvent_t e = ev();
        CUDA_CHECK(cudaEventRecord(e, st));
        CUDA_CHECK(cudaStreamWaitEvent(cs, e, 0));
        const size_t o = (size_t)r0s[b] * H;
        const float* part = pb[b] ? reinterpret_cast<const float*>(reinterpret_cast<bf16*>(partial_) + o) : partial_ + o;
        allreduce_add(mtp_resid_ + o, part, mbs[b], H, comm_, rank, ctr_, cs, norm, eps,
                      xn_ + o, -1, true, nullptr, defer_ok[b], r0s[b], pb[b]);
        if (defer_ok[b]) { pending[b] = norm; pending_glu[b] = glu_next; pending_i8only[b] = i8only; }
        ready[b] = ev();
        CUDA_CHECK(cudaEventRecord(ready[b], cs));
    };
    auto wait = [&](int b) {
        if (ready[b]) CUDA_CHECK(cudaStreamWaitEvent(st, ready[b], 0));
        if (pending[b]) {
            const size_t o = (size_t)r0s[b] * H;
            int8_t* xq = nullptr;
            float* xsc = nullptr;
            int G = 0;
            int* ctr = nullptr;
            gemm_i8_prequant(xn_ + o, mbs[b], H, r0s[b], pending_glu[b], &xq, &xsc, &G, &ctr);
            allreduce_finish(mtp_resid_ + o, mbs[b], H, comm_, rank, pending[b], eps, xn_ + o, r0s[b], st, xq,
                             xsc, G, xq ? ctr : nullptr, !(xq && pending_i8only[b]));
            pending[b] = nullptr;
        }
    };
    // Only the MTP KV cache (keys / values of every prompt row) and the drafts after the LAST row
    // are ever used: the attention + MLP output of the other rows feeds nothing (prefill_select
    // takes row m - 1, the recursion hrow = m - 1): rows -> fc, norm, qkv, K/V into the cache;
    // then, for the prompt's last chunk only, the last row once more through the whole layer as a
    // decode-sized pass (mtp_forward(1)), its outputs moved to row m - 1.
    if (logits)  // keep the main model's last hidden row (the passes below overwrite xn_)
        CUDA_CHECK(cudaMemcpyAsync(mtp_h_ + (size_t)(m - 1) * H, xn_ + (size_t)(m - 1) * H, (size_t)H * 2,
                                   cudaMemcpyDeviceToDevice, st));
    for (int b = 0; b < 2; b++) {  // fc: [embedding ; hidden] -> H
        if (pb[b]) matmul_part(mtp_.fc.q, mtp_in_ + (size_t)r0s[b] * 2 * H + p_.fc_k.b, 2 * H, mbs[b], r0s[b], true);
        else mm4(mtp_.fc, mtp_in_ + (size_t)r0s[b] * 2 * H + p_.fc_k.b, 2 * H, partial_ + (size_t)r0s[b] * H, H,
                 mbs[b], st);
        reduce(b, mtp_.in_norm, false, true);  // -> qkv only
    }
    const int qbw = ash_.nq * 256;
    for (int b = 0; b < 2; b++) {
        wait(b);
        const int r0 = r0s[b], mb = mbs[b];
        float* proj = proj_ + (size_t)r0 * proj_ld_;
        mm4(mtp_.qkv, xn_ + (size_t)r0 * H, H, proj, proj_ld_, mb, st);
        AttnShape a = a0;
        a.xrow0 = r0;
        xchg_fill(a);
        attn_prep(proj, proj_ld_, a, mtp_.q_norm, mtp_.k_norm, eps, inv_freq_, poss[b], mb,
                  qbuf_ + (size_t)r0 * qbw, mtp_.kc, mtp_.vc, st);
    }
    if (!logits) return;
    // the prompt's last row as a one-row MTP pass (its K/V are rewritten with the same row)
    add_int(pos_mb_, pos_, m - 1, st);
    mtp_forward(1, pos_mb_, spec_.mtp_tok + m - 1, mtp_h_ + (size_t)(m - 1) * H, nullptr, true);
    CUDA_CHECK(cudaMemcpyAsync(mtp_h_ + (size_t)(m - 1) * H, mtp_h_, (size_t)H * 2, cudaMemcpyDeviceToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(spec_.mtp_out + m - 1, spec_.mtp_out, 4, cudaMemcpyDeviceToDevice, st));
}

static int overlap_min() {
    static const int v = env_int("QE_OVERLAP_MIN", kOverlapMin);
    return v;
}

