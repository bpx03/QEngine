// 27B worker (Worker: one card): LM head. Lines 3486-3548 of engine_worker.cpp before the q27 split.
// Holds: head4, head.
// Piece of engine_worker.cpp, included there at file scope in the old order; not a standalone file.
void Worker::head4(const bf16* x, int m, unsigned long long full) {
    CHECK(m <= kH4MaxRows, "head4r rows %d", m);
    const int V = p_.vocab.size(), H = c_.hidden;
    // the INT4 screen on the GEMV at every row count (review M3: >= 33 rows used to take the prefill GEMM, whose tuner
    // is skipped inside a capture; the rows stay independent of their batch partners)
    // [q27-rows] batched passes of >= QE_DEC_D8 rows: the screen on the W4A8 decode GEMM (one weight read; rows above
    // gemm_d8_max_rows in two halves); a row's screen values depend only on the row (per-token quantization, sum order
    // fixed by the shape)
    const int mh = m > gemm_d8_max_rows() ? m / 2 : m;
    // (gemm_d8_uniform: every row count runs on the same grid, so a row's values do not depend on its batch)
    if (h16_ && rows_cap_ > kMaxGemvW4Tokens && dec_d8_min() > 0 && mh >= dec_d8_min() &&
        (m == mh || m - mh >= dec_d8_min()) && gemm_d8_ok(lm_head4_, mh) && gemm_d8_ok(lm_head4_, m == mh ? mh : m - mh) &&
        gemm_d8_uniform()) {
        gemm_d8_drop();
        gemm_d8(lm_head4_, x, H, logits_, V, mh, stream);
        if (m > mh) gemm_d8(lm_head4_, x + (size_t)mh * H, H, logits_ + (size_t)mh * V, V, m - mh, stream);
    } else if (h16_) {  // (33..64 rows: two 32-row passes)
        xh_pack(x, H, H, m, xh_tmp_, H, stream);
        gemv_w4h(lm_head4_, xh_tmp_, H, logits_, V, m, stream);
    } else {
        gemv_w4(lm_head4_, x, H, logits_, V, m, stream);
    }
    const bool lp = lp_rows_ > 0;
    if (lp) full = ~0ull;
    if (lp && !head_masks_.empty()) {  // logprobs read the raw logits: their exact top-64 before the masks, then INT4 again
        h4_select(logits_, V, m, kH4MaxR, h4ws_, stream);
        h4_rescore_bf16(h4_host_, x, H, m, kH4MaxR, h4ws_, stream);
        h4_scatter(h4ws_, m, kH4MaxR, logits_, V, stream);
        lp_copy();
        h4_scatter(h4ws_, m, kH4MaxR, logits_, V, stream, ~0ull, 0, true);
    }
    masks_apply();  // before the selection (review H1): a constrained row picks among its allowed tokens' exact values
    h4_R_ = full ? kH4MaxR : h4r_;
    h4_select(logits_, V, m, h4_R_, h4ws_, stream);
    h4_rescore_bf16(h4_host_, x, H, m, h4_R_, h4ws_, stream, full, h4r_);
    // the exact values over the INT4 ones at the rescored candidates, so logits_ (logprobs copy, qe_logits, KL tools)
    // holds what the head decides on: exact top-R, the INT4 screen elsewhere (else qe_logits read the plain INT4 screen)
    h4_scatter(h4ws_, m, h4_R_, logits_, V, stream, lp_rows_ > 0 ? ~0ull : full, h4r_);
    lp_copy();  // (no masks: the copy reads the exact top-64; with masks it was taken before them)
}

void Worker::head(const Lin& w0, const bf16* x, int m, int* out, bool draft) {
    int V = draft ? draft_v_ : p_.vocab.size();
    Lin w = w0;  // [q27-vocab-mtp] MTP drafts: the first draft_mtp_n rows of the pruned draft head (16-row tiles)
    if (draft && draft_map_ && w.is4 && draft_mtp_n > 0 && draft_mtp_n < V && &w0 == &draft_head_) {
        w.q.n = draft_mtp_n;
        V = draft_mtp_n;
    }
    if (!draft && h4r_ > 0 && &w0 == &lm_head_) {  // [q27-head4r] every greedy row: argmax of the exact values of its INT4 top-h4r_
        head4(x, m, h4_full_);
        h4_pick(h4ws_, m, h4_R_, h4r_, p_.vocab.b, pairs_, stream);
        if (h4_topk_) h4_topk(h4ws_, m, h4_R_, h4_full_, h4r_, p_.vocab.b, topk_, stream);
        allgather_small(pairs_, 2 * m, pairs_all_, comm_, rank, ctr_, stream);
        argmax_final(pairs_all_, ngpu_, m, out, stream);
        return;
    }
    gemv(w, x, c_.hidden, logits_, V, m, stream);
    if (!draft) apply_head_masks();
    argmax_local(logits_, V, m, p_.vocab.b, pairs_, stream, draft ? draft_map_ : nullptr);
    allgather_small(pairs_, 2 * m, pairs_all_, comm_, rank, ctr_, stream);
    argmax_final(pairs_all_, ngpu_, m, out, stream);
}

