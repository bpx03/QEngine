// 27B worker (Worker: one card): prefill chunks, context size. Lines 3795-3927 of engine_worker.cpp before the q27 split.
// Holds: prefill_chunk / prefill_chunk_g_, set_rope, size_ctx, ctx bytes, lsa_unsized.
// Piece of engine_worker.cpp, included there at file scope in the old order; not a standalone file.
void Worker::prefill_chunk(const int* ids, int i0, int m, int n, int k, const int* rope3) {
    // [q27-snapasync] the one-token pass after the n - 1 prompt-end snapshot writes S[cur ^ 1] only (larger chunks may
    // write S[cur]: (cur + m) % 2): it may run beside the copy
    const bool sg = snap_grace_begin(m == 1, true);
    prefill_chunk_g_(ids, i0, m, n, k, rope3);
    snap_grace_end(sg);
}

void Worker::prefill_chunk_g_(const int* ids, int i0, int m, int n, int k, const int* rope3) {
    struct InPf { bool& f; bool o; explicit InPf(bool& x) : f(x), o(x) { f = true; } ~InPf() { f = o; } } in_pf(in_pf_);  // (nested: restores)
    const bool last = i0 + m == n;
    pf_p0_ = i0;
    if (lsa_on_) {  // LSA: this slot's bucket cache up to the chunk (its own blocks: per micro-batch / next chunk);
        // a prompt that stays below QE_LSA_PF_MIN in another slot runs dense and leaves the cache to its owner
        lsa_use_ = false;
        if (cur_slot_ == lsa_slot_ || i0 + m > lsa_pf_min_) {
            lsa_step(cur_slot_, i0, true);
            lsa_use_ = lsa_slot_ == cur_slot_ && i0 >= lsa_pf_min_;
        }
    }
    CUDA_CHECK(cudaMemcpyAsync(tokens_, ids + i0, m * 4, cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(pos_, &i0, 4, cudaMemcpyHostToDevice, stream));
    // multimodal prompt: (t, h, w) RoPE positions of this chunk's rows (header: rows, first index)
    std::vector<int> r3;
    if (rope3) {
        CHECK(m <= kChunk, "chunk %d", m);
        r3.resize(2 + 3 * (size_t)m);
        r3[0] = m;
        r3[1] = i0;
        std::copy(rope3 + 3 * (size_t)i0, rope3 + 3 * (size_t)(i0 + m), r3.begin() + 2);
        CUDA_CHECK(cudaMemcpyAsync(rope3_, r3.data(), r3.size() * 4, cudaMemcpyHostToDevice, stream));
    }
    static const bool overlap = env_int("QE_PREFILL_OVERLAP", 1);
    // a short pass without a cached graph, first use since the slot's graphs were dropped (the
    // prompt-end token of a long prompt: the graphs go whenever the slot's region moves, so nearly
    // every new prompt captured and instantiated a whole-model graph for a single launch): launch
    // it directly; a repeated key is captured as before
    const auto gkey = std::make_tuple(m | (in_pf_ ? 1 << 30 : 0), last, mode(), cur_slot_);  // (run_'s key: S4)
    // DFlash2 drafter (dfl_pf_): the taps of the rows in the window of the prompt's first block (positions >= n - 2048)
    const int dwin = n - kDflWin, dlo = std::max(0, dwin - i0);
    const bool dtap = dfl_pf_ && dfl_ && i0 + m > dwin;
    dfl_cap_ = dtap;
    dfl_tapped_ = dtap;  // (forward taps every row; forward_prefill may not: owner-finished all-reduce)
    if (cap_ || (dtap && m <= kMaxGemvTokens)) forward(m, last);  // activation capture / taps: eager, every layer output seen
    else if (m <= kMaxGemvTokens && !debug_hidden && !graphs_.m.count(gkey) &&
        eager_seen_.insert(gkey).second)
        forward(m, last);
    else if (m <= kMaxGemvTokens) run(m, last);
    else if (overlap && m >= overlap_min() && !debug_hidden) forward_prefill(m, last);
    else forward(m, last);  // big chunks: launch overhead is negligible, no graph
    dfl_cap_ = false;
    if (dtap && dfl_tapped_) dfl_ctx_rows(dlo, m - dlo, pos_);  // positions i0 + row (pos_ = i0 here)
    if (dump_hidden && rank == 0)  // training data for the MTP head (needs k > 0: all rows normed)
        CUDA_CHECK(cudaMemcpyAsync(dump_hidden + (size_t)i0 * c_.hidden, xn_, (size_t)m * c_.hidden * 2,
                                   cudaMemcpyDeviceToHost, stream));
    if (has_mtp && k > 0) {
        // pairs (h_i, x_{i+1}); the token after the prompt comes from the main model's argmax
        const int known = last ? m - 1 : m;
        if (known > 0)
            CUDA_CHECK(cudaMemcpyAsync(spec_.mtp_tok, ids + i0 + 1, known * 4,
                                       cudaMemcpyHostToDevice, stream));
        if (last) spec_copy_last(spec_, m, stream);
        if (dbg_skip() & 4) {
        } else if (overlap && m >= overlap_min() && !debug_hidden && !rope3)
            mtp_forward_prefill(m, last);
        else
            mtp_forward(m, pos_, spec_.mtp_tok, xn_, nullptr, last);
        if (last) {
            spec_prefill_select(spec_, m, n, stream);
            for (int r = 1; r < k && !(dfl_pf_ && dfl_); r++) {  // (block steps: the drafter makes the first drafts)
                mtp_forward(1, spec_.mtp_pos, spec_.mtp_tok, mtp_h_, spec_.hrow, true, mtp_draft_win());
                spec_append(spec_, r, stream);
            }
            spec_finish_prefill(spec_, k, stream);
            CUDA_CHECK(cudaMemcpyAsync(pos_, &n, 4, cudaMemcpyHostToDevice, stream));
            if (dfl_pf_ && dfl_) dfl_block();  // anchor = the first token at n: 7 drafts for the first step
        }
    }
    if (rope3) CUDA_CHECK(cudaMemsetAsync(rope3_, 0, 4, stream));  // later passes: text positions
    CUDA_CHECK(cudaStreamSynchronize(stream));
    static const bool lsa_stats = env_int("QE_LSA_STATS", 0) != 0;
    if (lsa_on_ && lsa_stats && last) {  // since the last report (decode steps and this prompt), reset on every card
        unsigned st2[2];
        CUDA_CHECK(cudaMemcpy(st2, lsa_x_.stats, 8, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemset(lsa_x_.stats, 0, 8));
        if (rank == 0)
            printf("LSA stats since the last report: rows x layers that took the exact fallback: %u in prompt chunks, "
                   "%u in decode-sized steps (<= 16 rows)\n", st2[0], st2[1]);
    }
}

// RoPE table (c_.yarn, c_.native_ctx) to the device: at load and again when the Engine lowers the YaRN factor to the
// context the pool holds (before any request)
void Worker::set_rope() {
    CUDA_CHECK(cudaSetDevice(device));
    std::vector<float> f(33);
    double lo = 0, hi = 0;
    rope_table_host(c_.yarn, c_.rope_theta, c_.rot_dim, c_.native_ctx, f.data(), &lo, &hi);
    CUDA_CHECK(cudaMemcpy(inv_freq_, f.data(), 33 * 4, cudaMemcpyHostToDevice));
    if (c_.yarn > 1 && rank == 0)
        printf("YaRN RoPE: factor %.3f (original %d), correction dims %.0f..%.0f, attention factor %.4f (squared on q)\n",
               c_.yarn, c_.native_ctx, lo, hi, std::sqrt((double)f[32]));
}

// buffers sized by the context above the native one (YaRN): the prefill per-key K-scale scratch
void Worker::size_ctx(int max_pos) {
    lsa_size(max_pos);  // (QE_LSA: its context-sized buffers for the reachable context)
    if (max_pos + 4096 <= ash_.ksc_ld) return;
    CUDA_CHECK(cudaSetDevice(device));
    pattn_ksc_ = (uint2*)dalloc((size_t)ash_.nkv * (max_pos + 4096) * sizeof(uint2), false);
    ash_.ksc = pattn_ksc_;
    ash_.ksc_ld = max_pos + 4096;
}

size_t Worker::ctx_bytes_per_pos(int max_pos) const {
    // (LSA: none above kLsaMaxPos, where lsa_size refuses and the run is dense)
    const bool lsa = lsa_ready_ && !lsa_on_ && max_pos <= kLsaMaxPos;
    // (+ the 4-bit cache's prefill staging, sized to the served context: review M2)
    return (size_t)ash_.nkv * sizeof(uint2) + (lsa ? lsa_bytes_per_pos((int)lsa_.size(), max_pos) : 0) +
           kv4_stage_bytes_per_key();
}

size_t Worker::ctx_fixed_bytes(int max_pos) const {  // the selection scratch's part that does not grow with the context
    return lsa_ready_ && !lsa_on_ && max_pos <= kLsaMaxPos ? lsa_select_scratch_bytes(0, lsa_sel_rows(), kLsaBpbMax) : 0;
}

void Worker::lsa_unsized(size_t reach) {
    if (lsa_ready_ && !lsa_on_ && rank == 0)
        printf("LSA off: one conversation reaches only %zu tokens with its buffers in the KV pool (below the native "
               "context %d); full attention\n", reach, c_.native_ctx);
}

