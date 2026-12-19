// 27B worker (Worker: one card): prefill forward. Lines 3215-3485 of engine_worker.cpp before the q27 split.
// Holds: forward_prefill.
// Piece of engine_worker.cpp, included there at file scope in the old order; not a standalone file.
void Worker::forward_prefill(int m, bool logits) {
    snap_join();  // [q27-snapasync]
    struct InPf { bool& f; bool o; explicit InPf(bool& x) : f(x), o(x) { f = true; } ~InPf() { f = o; } } in_pf(in_pf_);  // (nested: restores)
    const int H = c_.hidden, I = p_.inter.size();
    const float eps = c_.eps;
    cudaStream_t st = stream, cs = comm_stream_;
    const int m0 = m < 256 ? m / 2 : std::min(m - 64, std::max(128, (m / 2 + 127) / 128 * 128));
    const int r0s[2] = {0, m0}, mbs[2] = {m0, m - m0};
    dn_flush_cur(st);
    add_int(pos_mb_, pos_, m0, st);
    const int* poss[2] = {pos_, pos_mb_};
    if (p_.pos_split) {  // the stats flags need a fresh epoch per prefill chunk (old layout: as before)
        begin_unit(st);  // (LL epoch, ll_idx_, xidx_, the exchange set's epoch)
    }
    embed_gather(embed_, tokens_, m, H, resid_, st);
    rmsnorm(resid_, layers_[0].in_norm, m, H, eps, xn_, st);
    for (int b = 0; b < 2; b++) {  // RoPE table of both micro-batches (rows r0s[b] + i)
        AttnShape a = ash_;
        a.xrow0 = r0s[b];
        if (p_.pos_split) rope_table(a, poss[b], mbs[b], inv_freq_, rtab_, st);
    }
    cudaEvent_t ready[2] = {nullptr, nullptr};  // xn rows of micro-batch b are valid after this
    // deferred tail of the all-reduce (P2P): the few comm blocks only move the data, the residual
    // update + norm run on this stream with all SMs once the rows are needed
    const bf16* pending[2] = {nullptr, nullptr};
    bool pending_glu[2] = {false, false};  // the rows feed the MLP gate_up next (else the mixer)
    // the rows only feed a W4A8 GEMM (MLP gate_up, full-attention qkv): the deferred tail writes
    // just their int8 copy
    bool pending_i8only[2] = {false, false};
    bool defer_ok[2];
    for (int b = 0; b < 2; b++) defer_ok[b] = allreduce_deferrable(comm_, mbs[b], H, r0s[b]);
    // no peer access (3 cards): the copy-engine all-reduce below is the deferred path (its sums land in the local prs2
    // rows, allreduce_finish reads them); only when both micro-batches take it, else the old host path, not deferred
    if (!comm_.p2p && env_int("QE_AR_CE", 1) && env_int("QE_HOST_CE", 2) && comm_.xfer == kXferHost && ce_host_ngpu_ok(ngpu_) && ce_ar_ok(comm_, mbs[0], H, r0s[0]) &&
        ce_ar_ok(comm_, mbs[1], H, r0s[1]))
        defer_ok[0] = defer_ok[1] = true;
    bool pb[2];  // partial rows of b in bf16 (GEMM output mode, see part_bf16_on)
    for (int b = 0; b < 2; b++) pb[b] = part_bf16_on(defer_ok[b]);
    // owner-finished all-reduce (QE_AR_OWNFIN, comm.cuh OwnFin): the owners of the rows add, norm and
    // quantize them and send the int8 (and, for the DeltaNet ab projection / final norm, bf16) rows
    // to every GPU: no finishing kernel over all rows on this stream; the residual stays valid on
    // the owned rows only (same owner ranges for every collective of a micro-batch)
    const int g_gu = gemm_i8_prequant_group(H, true), g_in = gemm_i8_prequant_group(H, false);
    const bool of_v2 = gemm_i8_variant() >= 2;
    // copy-engine all-reduce (QE_AR_CE): both micro-batches deferred, 3 GPUs (two peers per GPU)
    const bool ce_on = env_int("QE_AR_CE", 1) && comm_.xfer != kXferP2P &&
                       (ngpu_ == 3 || (ngpu_ == 2 && !comm_.p2p && ce_host_ngpu_ok(2))) && ce_ar_ok(comm_, mbs[0], H, r0s[0]) &&
                       ce_ar_ok(comm_, mbs[1], H, r0s[1]) && defer_ok[0] && defer_ok[1];
    // owner finish on the SM all-reduce (QE_AR_OWNFIN, off: slower) or on the copy-engine one (QE_AR_CEOF)
    // (merge prefill-night-combo: the CE finish kernel writes only the gemm_i8t record layout (variant 1); the SM
    // owner finish of prefill-rest-x-gemm writes both, as before)
    // (not with steering vectors loaded: the owner-finished tail has no steering hook)
    const bool of_on = !steer_w_ && (env_int("QE_AR_OWNFIN", 0) || (ce_on && env_int("QE_AR_CEOF", 0))) && defer_ok[0] &&
                       defer_ok[1] && allreduce_ownfin_ok(comm_, H) &&
                       (ce_on ? gemm_i8_variant() == 1 : gemm_i8_variant() >= 1) && g_gu > 0 && g_in > 0 &&
                       !(dbg_skip() & 1);
    int pending_G[2] = {0, 0};
    bool pending_wxn[2] = {false, false};
    SteerArg pending_sa[2];  // the layer-output steering of a deferred all-reduce (applied by its finish)
    xbf_[0] = xbf_[1] = nullptr;
    // all-reduce rows of b on the comm stream; sli: the layer whose output these rows are (steering), else -1
    auto reduce = [&](int b, const bf16* norm, bool glu_next, bool i8only, int sli = -1) {
        const SteerArg sa = steer_arg(sli, cur_slot_);
        // copy-engine AR with fp32 partials: pack them to bf16 on this stream with all SMs (~20 us; on a
        // few comm-stream blocks it took ~230 us and slowed the concurrent kernels)
        const bool ce_pack_main = ce_on && !pb[b] && !(dbg_skip() & 64);
        if (ce_pack_main) {
            const size_t o = (size_t)r0s[b] * H;
            ce_pack(partial_ + o, mbs[b], H, comm_, rank, r0s[b], st, 0);
        }
        cudaEvent_t e = ev();
        CUDA_CHECK(cudaEventRecord(e, st));
        CUDA_CHECK(cudaStreamWaitEvent(cs, e, 0));
        const size_t o = (size_t)r0s[b] * H;
        const float* part = pb[b] ? reinterpret_cast<const float*>(reinterpret_cast<bf16*>(partial_) + o) : partial_ + o;
        OwnFin of;
        if (of_on) {
            of.G = norm == final_norm_ ? 0 : glu_next ? g_gu : g_in;
            of.wxn = of.G == 0 || !i8only;
            of.v2 = of_v2;
        }
        if (dbg_skip() & 64) {  // (timing only: no all-reduce at all)
        } else if (ce_on && of_on) {  // copy-engine, owner-finished: int8 / bf16 normed rows by DMA, no ar_finish
            const unsigned seq = ++ce_seq_;
            const void* rows = part;
            if (!pb[b]) rows = comm_.pstage[rank] + (size_t)r0s[b] * (H / 4);  // packed on the compute stream
            auto cmd = [&](bool rs) {
                CeCmd c;
                CUDA_CHECK(cudaEventCreateWithFlags(&c.ev, cudaEventDisableTiming));
                CUDA_CHECK(cudaEventRecord(c.ev, cs));
                c.seq = seq;
                c.kind = rs ? 0 : 1;
                for (int j = 0, k = 0; j < ngpu_; j++) {
                    if (j == rank) continue;
                    c.peer[k] = j;
                    if (rs) {
                        c.cp[k] = ce_rs_copy(comm_, rank, j, mbs[b], H, r0s[b], rows, seq);
                        c.ncp[k] = 1;
                    } else {
                        CeCopy x[3];
                        c.ncp[k] = ce_of_copies(comm_, rank, j, mbs[b], H, r0s[b], of.G, of.wxn, x);
                        for (int u = 0; u < c.ncp[k]; u++) c.cpx[k][u] = x[u];
                    }
                    k++;
                }
                ce_push(c);
            };
            cmd(true);
            ce_take_wait(seq, 0, cs);
            ce_finish(resid_ + o, part, pb[b], mbs[b], H, comm_, rank, norm, eps, r0s[b], of.G, of.wxn, cs);
            cmd(false);
            ce_take_wait(seq, 1, cs);
        } else if (ce_on && !of_on && comm_.hrs[rank] && comm_.xfer == kXferHost) {
            // no peer access (QE_HOST_CE=2): the copy-engine all-reduce staged through pinned host memory on this
            // stream. RS: D2H of the rows the peers own (each its range of this card's pinned rows), an event per peer
            // through the hub, then H2D of every peer's rows of this card's range into prs1, ce_sum; AG: the own sums
            // D2H once, the peers pull them H2D. Driver-staged peer copies (QE_HOST_CE=1) moved the AG sums once per
            // peer and through bounce buffers. Reuse: a sender rewrites its pinned rows only after the peers' events of
            // the next phase, recorded after their copies out of them (same stream)
            const unsigned seq = ++ce_seq_;
            const int m = mbs[b], ng = ngpu_, h4 = H / 4;
            const size_t row = (size_t)H * 2;
            auto ob = [&](int g) { return (int)((long)m * g / ng); };
            const int o0 = ob(rank), o1 = ob(rank + 1);
            const uint2* rows = reinterpret_cast<const uint2*>(part);
            if (!pb[b]) {
                rows = comm_.pstage[rank] + (size_t)r0s[b] * h4;
            }
            auto publish = [&](int kind) {
                for (int j = 0; j < ng; j++) {
                    if (j == rank) continue;
                    cudaEvent_t e;
                    CUDA_CHECK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
                    CUDA_CHECK(cudaEventRecord(e, cs));
                    g_ce_hub.put(seq, kind, rank, j, e);  // (the receiver destroys it)
                }
            };
            uint2* const hr = comm_.hrs[rank];
            if (o0 > 0) CUDA_CHECK(cudaMemcpyAsync(hr, rows, (size_t)o0 * row, cudaMemcpyDeviceToHost, cs));
            if (m > o1) CUDA_CHECK(cudaMemcpyAsync(hr + (size_t)o1 * h4, rows + (size_t)o1 * h4, (size_t)(m - o1) * row, cudaMemcpyDeviceToHost, cs));
            publish(0);
            ce_take_wait(seq, 0, cs);  // the peers' rows are in their pinned memory
            for (int g = 0; g < ng; g++)
                if (g != rank && o1 > o0)
                    CUDA_CHECK(cudaMemcpyAsync(comm_.prs1[rank] + (size_t)g * comm_.rs_own * h4, comm_.hrs[g] + (size_t)o0 * h4,
                                               (size_t)(o1 - o0) * row, cudaMemcpyHostToDevice, cs));
            ce_sum(part, pb[b], m, H, comm_, rank, r0s[b], seq, cs);
            uint2* const s2 = comm_.prs2[rank] + (size_t)r0s[b] * h4;
            if (o1 > o0) CUDA_CHECK(cudaMemcpyAsync(comm_.hag[rank] + (size_t)o0 * h4, s2 + (size_t)o0 * h4, (size_t)(o1 - o0) * row,
                                                    cudaMemcpyDeviceToHost, cs));
            publish(1);
            ce_take_wait(seq, 1, cs);
            for (int g = 0; g < ng; g++)
                if (g != rank && ob(g + 1) > ob(g))
                    CUDA_CHECK(cudaMemcpyAsync(s2 + (size_t)ob(g) * h4, comm_.hag[g] + (size_t)ob(g) * h4, (size_t)(ob(g + 1) - ob(g)) * row,
                                               cudaMemcpyHostToDevice, cs));
        } else if (ce_on && !of_on) {  // copy-engine all-reduce: only local kernels on this GPU's SMs
            const unsigned seq = ++ce_seq_;
            const void* rows = part;
            if (!pb[b]) {
                rows = comm_.pstage[rank] + (size_t)r0s[b] * (H / 4);
            }
            auto cmd = [&](bool rs) {
                CeCmd c;
                CUDA_CHECK(cudaEventCreateWithFlags(&c.ev, cudaEventDisableTiming));
                CUDA_CHECK(cudaEventRecord(c.ev, cs));
                c.seq = seq;
                c.kind = rs ? 0 : 1;
                for (int j = 0, k = 0; j < ngpu_; j++) {
                    if (j == rank) continue;
                    c.peer[k] = j;
                    c.cp[k++] = rs ? ce_rs_copy(comm_, rank, j, mbs[b], H, r0s[b], rows, seq)
                                   : ce_ag_copy(comm_, rank, j, mbs[b], H, r0s[b], seq);
                }
                ce_push(c);
            };
            cmd(true);
            ce_take_wait(seq, 0, cs);  // the peers' rows of this GPU's owner range landed
            ce_sum(part, pb[b], mbs[b], H, comm_, rank, r0s[b], seq, cs);
            cmd(false);
            ce_take_wait(seq, 1, cs);  // all sums landed
        } else {
            allreduce_add(resid_ + o, part, mbs[b], H, comm_, rank, ctr_, cs, norm, eps,
                          xn_ + o, -1, true, nullptr, defer_ok[b], r0s[b], pb[b], of_on ? &of : nullptr,
                          !defer_ok[b] && sa.li >= 0 ? &sa : nullptr);
        }
        if (of_on) { pending[b] = norm; pending_G[b] = of.G; pending_wxn[b] = of.wxn; }
        else if (defer_ok[b]) { pending[b] = norm; pending_glu[b] = glu_next; pending_i8only[b] = i8only; }
        pending_sa[b] = defer_ok[b] ? sa : SteerArg();
        ready[b] = ev();
        CUDA_CHECK(cudaEventRecord(ready[b], cs));
    };
    auto wait = [&](int b) {
        if (ready[b] && !(dbg_skip() & 32)) CUDA_CHECK(cudaStreamWaitEvent(st, ready[b], 0));
        if (pending[b] && of_on) {  // the owners wrote the rows into this GPU's receive buffers
            const size_t o = (size_t)r0s[b] * H;
            const int G = pending_G[b];
            if (G > 0) {
                const size_t rec_off = of_v2 ? (size_t)(r0s[b] + 15) / 16 * 16 * ((size_t)(H / 128) * (128 / G) * 2 * 2)
                                             : (size_t)r0s[b] * ((size_t)(H / 128) * ((128 / G + 1) / 2) * 4);
                gemm_i8_prequant_ext(xn_ + o, mbs[b], H, G, comm_.pxq[rank] + o, comm_.pxsc[rank] + rec_off);
                zero_int(gemm_i8_sk_ctr(), st);
            }
            xbf_[b] = pending_wxn[b] ? reinterpret_cast<const bf16*>(comm_.pxn[rank]) + o : nullptr;
            pending[b] = nullptr;
        } else if (pending[b]) {
            const size_t o = (size_t)r0s[b] * H;
            int8_t* xq = nullptr;
            float* xsc = nullptr;
            int G = 0;
            int* ctr = nullptr;
            // the W4A8 GEMM consuming these rows takes its int8 input straight from this kernel
            gemm_i8_prequant(xn_ + o, mbs[b], H, r0s[b], pending_glu[b], &xq, &xsc, &G, &ctr);
            allreduce_finish(resid_ + o, (dbg_skip() & 1) ? 1 : mbs[b], H, comm_, rank, pending[b], eps, xn_ + o, r0s[b], st, xq, xsc, G,
                             xq ? ctr : nullptr, !(xq && pending_i8only[b]), pending_sa[b].li >= 0 ? &pending_sa[b] : nullptr);
            pending_sa[b] = SteerArg();
            pending[b] = nullptr;
        }
    };
    // DFlash2 taps: the residual rows of b after layer i - 1 are complete after wait(b) (not with the owner-finished
    // all-reduce, whose residual is valid on the owned rows only: no taps then, the drafter context stays short)
    const bool dtap = dfl_cap_ && !of_on;
    dfl_tapped_ = dtap;  // (prefill_chunk writes the ring only from taps this pass made, review L2)
    for (int i = 0; i < c_.layers; i++) {
        Layer& L = layers_[i];
        for (int b = 0; b < 2; b++) {
            wait(b);
            if (dtap && i > 0) dfl_tap_layer(i - 1, mbs[b], r0s[b]);
            xbf_cur_ = xbf_[b];  // bf16 input rows of the ab projection (owner-finished AR), else xn_
            mixer_rows(i, r0s[b], mbs[b], poss[b], b == 0 ? 0 : m0, pb[b]);
            xbf_cur_ = nullptr;
            reduce(b, L.post_norm, L.gate_up.glu, true);  // MLP input: W4A8 gate_up only
        }
        const bf16* next_norm = i + 1 < c_.layers ? layers_[i + 1].in_norm : final_norm_;
        for (int b = 0; b < 2; b++) {
            wait(b);
            const size_t ox = (size_t)r0s[b] * H;
            float* proj = proj_ + (size_t)r0s[b] * proj_ld_;
            bf16* act = act_ + (size_t)r0s[b] * I;
            if (L.gate_up.glu) {
                matmul(L.gate_up, xn_ + ox, H, reinterpret_cast<float*>(act), I, mbs[b], st);
            } else {
                matmul(L.gate_up, xn_ + ox, H, proj, proj_ld_, mbs[b], st);
                silu_mul(proj, proj_ld_, I, mbs[b], act, st);
            }
            matmul_part(L.down, act, I, mbs[b], r0s[b], pb[b]);
            // next mixer input: full attention reads only the int8 copy (qkv GEMM), DeltaNet also
            // the bf16 rows (ab projection), the final norm feeds lm_head / MTP in bf16
            reduce(b, next_norm, false, i + 1 < c_.layers && layers_[i + 1].full, i);
        }
    }
    wait(0);
    wait(1);
    if (of_on)  // final norm rows (lm_head, MTP input) from the receive buffer
        CUDA_CHECK(cudaMemcpyAsync(xn_, comm_.pxn[rank], (size_t)m * H * 2, cudaMemcpyDeviceToDevice, st));
    dn_commit(dn_cur_, nullptr, m, st);
    if (logits) {
        mask_current(1, false);
        if (!sampling) {
            head(lm_head_, xn_ + (size_t)(m - 1) * H, 1, out_tok_ + m - 1);
        } else {
            head_topk(lm_head_, xn_ + (size_t)(m - 1) * H, 1);
            sample_rows(topk_all_, ngpu_, 1, sp_, out_tok_ + m - 1, st);
        }
    }
}

