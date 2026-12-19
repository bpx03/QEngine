// 27B worker (Worker: one card): latent sparse attention. Lines 2897-3214 of engine_worker.cpp before the q27 split.
// Holds: lsa_load, lsa sizes / modes, lsa_disable / detach / reattach, lsa_invalidate(_region), lsa_bind, lsa_catch_up, lsa_rows, lsa_step, lsa_prefill, mixer_rows.
// Piece of engine_worker.cpp, included there at file scope in the old order; not a standalone file.
// ---------------------------------------------------------------- LSA
// QE_LSA=<map.safetensors> (tools/lsa/convert_map.py): D-LSA flat in the 16 full-attention layers (prefill and single-sequence decode).
// QE_LSA_PF_MIN / QE_LSA_DEC_MIN: prefill chunks / decode steps starting below these positions keep the dense kernels.
void Worker::lsa_load(const std::string& path) {
    // refusals: one behaviour (LSA off, the reason on stdout with the start-up lines, the server runs dense)
    const char* why = !lsa_allowed_ ? lsa_refusal_.c_str() : !kv_fp8_ || kv4_ ? "it needs the FP8 KV cache (QE_KV_FP8=1, not QE_KV_BITS=4)" : nullptr;
    if (why) {
        if (rank == 0) printf("LSA off: %s; full attention\n", why);
        return;
    }
    const int nfull = (int)std::count(c_.is_full.begin(), c_.is_full.end(), true);
    lsa_.assign(nfull, LsaLayer{});
    lsa_closed_.assign(nfull, 0);
    try {  // (the Engine validated the map already; a failure here is refused the same way, never std::terminate)
        SafeTensors mp;
        mp.open(path);
        for (int i = 0; i < c_.layers; i++) {
            if (!c_.is_full[i]) continue;
            if (i % 4 != 3) throw std::runtime_error("full-attention layer " + std::to_string(i) + " is not every 4th");
            LsaLayer& L = lsa_[i / 4];
            for (int w = 0; w < 2; w++) {
                const TensorInfo& t = mp.get(std::to_string(i) + (w ? ".W_K_idx" : ".W_Q_idx"));
                if (!(t.dtype == "F32" && t.shape.size() == 2 && t.shape[0] == kLsaIn && t.shape[1] == kLsaDim &&
                      t.nbytes == (size_t)kLsaIn * kLsaDim * 4))
                    throw std::runtime_error("layer " + std::to_string(i) + " needs fp32 [768, 64]");
                std::vector<bf16> h(kLsaIn * kLsaDim);
                const float* f = (const float*)t.data;
                for (size_t e = 0; e < h.size(); e++) h[e] = __float2bfloat16(f[e]);
                bf16* d = (bf16*)dalloc(h.size() * 2, true);
                CUDA_CHECK(cudaMemcpy(d, h.data(), h.size() * 2, cudaMemcpyHostToDevice));
                (w ? L.wk : L.wq) = d;
            }
        }
    } catch (const std::exception& e) {
        if (rank == 0) printf("LSA off: map %s: %s; full attention\n", path.c_str(), e.what());
        return;
    }
    lsa_path_ = path;
    lsa_part_ = (float*)dalloc((size_t)kLsaXRows * kLsaDim * 4, false);
    lsa_iq_ = (bf16*)dalloc((size_t)kChunk * kLsaDim * 2, false);
    lsa_ik_ = (bf16*)dalloc((size_t)kLsaXRows * kLsaDim * 2, false);
    lsa_list_ = (unsigned*)dalloc((size_t)kChunk * kLsaListMax * 4, false);
    lsa_n_ = (int*)dalloc((size_t)kChunk * 4, false);
    lsa_uscr_ = dalloc(lsa_union_bytes(kChunk, ash_.nkv), false);
    lsa_x_.rank = rank;
    lsa_x_.ngpu = ngpu_;
    lsa_x_.rx = (float*)dalloc((size_t)2 * ngpu_ * kLsaXRows * kLsaDim * 4, false);
    lsa_x_.rf = (unsigned*)dalloc((size_t)2 * ngpu_ * 4, false);
    lsa_x_.seq = (unsigned*)dalloc(16, false);
    lsa_x_.done = lsa_x_.seq + 1;
    lsa_x_.stats = lsa_x_.seq + 2;
    CUDA_CHECK(cudaMemset(lsa_x_.rf, 0, (size_t)2 * ngpu_ * 4));
    CUDA_CHECK(cudaMemset(lsa_x_.seq, 0, 16));
    // per-length switches: below these positions the dense kernels are faster (and exact)
    lsa_pf_min_ = env_int("QE_LSA_PF_MIN", 65536);
    lsa_dec_min_ = env_int("QE_LSA_DEC_MIN", 196608);
    lsa_closed_dev_ = (int*)dalloc((size_t)nfull * 4, false);
    CUDA_CHECK(cudaMemset(lsa_closed_dev_, 0, (size_t)nfull * 4));
    lsa_ready_ = true;
    // the context-sized part (bucket cache, score rows): now for the native context, else once the pool planner knows
    // what one conversation reaches (size_ctx; counted per position in ctx_bytes_per_pos)
    if (c_.max_pos <= c_.native_ctx) lsa_size(c_.max_pos);
}

// QE_LSA_MODE: block (training-free block-sparse: every 4-key pool its own bucket, scored by its pooled index key;
// k 2,048, p 512 as the paper's block baseline) or dlsa (Ward buckets of ~8 keys, k 4,096, p 1,024). Default by the
// context one conversation reaches: block below 1M (512K prompt: 9.5 % faster prefill, the same gate answers as dlsa),
// dlsa from 1M on (the one measured there; the paper has D-LSA ahead of block selection past ~1M). Chosen once: the
// bucket structures differ.
static bool lsa_block_mode(int max_pos) {
    const char* mode = env_str("QE_LSA_MODE");
    return mode ? !strcmp(mode, "block") : max_pos < 1048576;
}
static int lsa_sel_rows() { return env_int("QE_LSA_SEL_ROWS", 64); }  // v1 path rows, fallback score rows

// bytes per position of the context-sized LSA buffers of the mode a context max_pos runs (bucket cache: centroids +
// membership per full layer; the selection's score rows)
static size_t lsa_bytes_per_pos(int nfull, int max_pos) {
    const int bpb = lsa_block_mode(max_pos) ? kLsaPools : kLsaBpb;
    return (size_t)nfull * bpb * (kLsaDim * 2 + 4) / kLsaBlk +
           (lsa_select_scratch_bytes(kLsaBlk * 64, lsa_sel_rows(), bpb) - lsa_select_scratch_bytes(0, lsa_sel_rows(), bpb)) / (kLsaBlk * 64);
}

void Worker::lsa_size(int max_pos) {
    if (!lsa_ready_ || lsa_on_) return;
    if (max_pos > kLsaMaxPos) {
        if (rank == 0) printf("LSA off: contexts above %d tokens are not supported; full attention\n", kLsaMaxPos);
        return;
    }
    const bool block = lsa_block_mode(max_pos);
    lsa_config(block ? LsaCfg{kLsaPools, 2048, 512} : LsaCfg{kLsaBpb, kLsaK, kLsaP});
    const size_t nb = (size_t)max_pos / kLsaBlk * LSA_BPB;
    for (auto& L : lsa_) {
        L.cent = (bf16*)dalloc(nb * kLsaDim * 2, false);
        L.mem = (unsigned*)dalloc(nb * 4, false);
    }
    lsa_scr_bytes_ = lsa_select_scratch_bytes(max_pos, lsa_sel_rows(), LSA_BPB);
    lsa_scr_ = dalloc(lsa_scr_bytes_, false);
    lsa_on_ = true;
    if (rank == 0)
        printf("LSA (%s): %s, %zu layers, k %d p %d sink %d window %d, bucket cache %.0f MB per GPU (context %d), "
               "prefill from %d, decode from %d\n", LSA_BPB == kLsaBpb ? "D-LSA" : "block", lsa_path_.c_str(),
               lsa_.size(), LSA_K, LSA_P, kLsaSink, kLsaBlk, lsa_.size() * nb * (kLsaDim * 2 + 4) / 1e6, max_pos,
               lsa_pf_min_, lsa_dec_min_);
}

void Worker::lsa_disable(const std::string& why) {
    if (lsa_on_ && rank == 0) printf("LSA off: %s; full attention\n", why.c_str());
    lsa_on_ = false;
    lsa_use_ = false;
}

void Worker::lsa_detach() {  // the owner's slot gets other content / is evicted: the index waits for its tokens
    if (!lsa_on_ || lsa_slot_ < 0) return;
    lsa_slot_ = -1;
    lsa_detached_ = true;
}

void Worker::lsa_reattach(int slot, int keep, bool log) {  // its tokens came back (up to keep): the index follows, still valid
    if (!lsa_on_ || !lsa_detached_ || lsa_slot_ >= 0) return;
    lsa_slot_ = slot;
    lsa_detached_ = false;
    CUDA_CHECK(cudaSetDevice(device));  // (called inside pool_->run: each card writes its own device counts)
    for (size_t o = 0; o < lsa_closed_.size(); o++) {
        lsa_closed_[o] = std::min(lsa_closed_[o], std::max(0, keep) / kLsaBlk);
        lsa_set_int(lsa_closed_dev_ + o, lsa_closed_[o], stream);
    }
    if (rank == 0 && log) printf("LSA: index of a returning conversation kept up to %d tokens (slot %d)\n", keep, slot);
    static const bool check = env_int("QE_LSA_CHECK", 0) != 0;  // debug: every card's device counts = the host ones
    if (check) {
        std::vector<int> d(lsa_closed_.size());
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CUDA_CHECK(cudaMemcpy(d.data(), lsa_closed_dev_, d.size() * 4, cudaMemcpyDeviceToHost));
        printf("LSA check: card %d device closed %s the host counts (layer 0: %d / %d blocks)\n", rank,
               d == lsa_closed_ ? "equal to" : "DIFFER from", d[0], lsa_closed_[0]);
    }
}

void Worker::lsa_mode(int slot, int pos) {  // the decode graph's LSA bit, from host state only (no worker round trip)
    lsa_use_ = lsa_on_ && slot == lsa_slot_ && !slots_.at(slot).split && pos >= lsa_dec_min_;
}

void Worker::lsa_invalidate(int slot, int from) {
    if (!lsa_on_ || (slot >= 0 && slot != lsa_slot_)) return;
    if (slot < 0) {
        lsa_slot_ = -1;
        lsa_detached_ = false;
        return;
    }
    for (int& c : lsa_closed_) c = std::min(c, std::max(0, from) / kLsaBlk);
    for (size_t o = 0; o < lsa_closed_.size(); o++) lsa_set_int(lsa_closed_dev_ + o, lsa_closed_[o], stream);
}

void Worker::lsa_invalidate_region(size_t off, int from) {  // keys from `from` on written into the region at off
    // (a paused owner's region is released: cap 0; another slot restored at that offset does not touch its index)
    if (lsa_on_ && lsa_slot_ >= 0 && slots_.at(lsa_slot_).max_t > 0 && slots_.at(lsa_slot_).off == off)
        lsa_invalidate(lsa_slot_, from);
}

void Worker::lsa_bind(int slot, int from) {
    const std::vector<int> was = lsa_closed_;
    const bool moved = slot != lsa_slot_;  // a new slot: every count written (not only the changed ones)
    if (moved) {
        lsa_slot_ = slot;
        lsa_detached_ = false;
        std::fill(lsa_closed_.begin(), lsa_closed_.end(), 0);
    }
    for (int& c : lsa_closed_) c = std::min(c, std::max(0, from) / kLsaBlk);  // keys from `from` on (re)written
    for (size_t o = 0; o < lsa_closed_.size(); o++)
        if (lsa_closed_[o] != was[o] || moved) lsa_set_int(lsa_closed_dev_ + o, lsa_closed_[o], stream);
}

void Worker::lsa_catch_up(int ord, const Layer& L, const AttnShape& a, int keys) {
    int& c = lsa_closed_[ord];
    const int target = keys / kLsaBlk;
    if (c >= target) return;
    while (c < target) {
        const int nb = std::min(target - c, kLsaXRows / kLsaBlk);
        const int k0 = c * kLsaBlk, k1 = (c + nb) * kLsaBlk;
        lsa_ik_partial(L.fa.kc, a, L.fa.ks, k0, k1, lsa_roles_, lsa_[ord].wk, lsa_part_, stream);
        lsa_exchange(lsa_x_, lsa_part_, k1 - k0, lsa_ik_, stream);
        lsa_cluster(lsa_ik_, c, c + nb, lsa_[ord], stream);
        c += nb;
    }
    lsa_set_int(lsa_closed_dev_ + ord, c, stream);
}

void Worker::lsa_rows(int ord, const Layer& L, const AttnShape& a, const bf16* q, const int* pos, int m, int vmax,
                      const float* proj, bf16* out) {
    lsa_iq_partial(q, ash_.nq, m, lsa_roles_, lsa_[ord].wq, lsa_part_, stream);
    lsa_exchange(lsa_x_, lsa_part_, m, lsa_iq_, stream);
    lsa_select(lsa_iq_, m, vmax, pos, lsa_closed_dev_ + ord, lsa_[ord], lsa_scr_, lsa_scr_bytes_, lsa_list_, lsa_n_,
               stream, lsa_x_.stats);
    lsa_attend(q, L.fa.kc, L.fa.vc, a, proj, proj_ld_, pos, lsa_closed_dev_ + ord, m, c_.max_pos, lsa_list_, lsa_n_,
               lsa_uscr_, out, pattn_work_, pattn_work_floats_, stream);
}

void Worker::lsa_step(int slot, int pos, bool bind) {
    lsa_use_ = false;
    if (!lsa_on_) return;
    // one bucket cache: a decode step of another slot runs dense and leaves it to its owner (only a long prefill
    // takes it over, prefill_chunk), so alternating conversations never rebuild it
    if (slot != lsa_slot_ && !bind) return;
    if (slots_.at(slot).split) {  // on a shared prefix: dense, and the owner (another slot) keeps its cache
        if (rank == 0 && pos >= std::min(lsa_pf_min_, lsa_dec_min_) && lsa_split_logged_.insert(slot).second)
            printf("LSA: slot %d is attached to a shared prefix: full attention for it (the sparse index stays with "
                   "slot %d)\n", slot, lsa_slot_);
        if (slot == lsa_slot_) lsa_slot_ = -1;
        return;
    }
    CUDA_CHECK(cudaSetDevice(device));
    if (bind && slot != lsa_slot_ && lsa_slot_ >= 0 && rank == 0) {  // M5: the index moves (rebuilt from the cache)
        int c = 0;
        for (int x : lsa_closed_) c = std::max(c, x);
        if (c > 0)
            printf("LSA: index moves from slot %d (%d blocks) to slot %d: rebuilt from its KV cache\n", lsa_slot_, c,
                   slot);
    }
    lsa_bind(slot, pos);  // (positions >= pos are the step's rows: nothing clustered there)
    for (int i = 0; i < c_.layers; i++)
        if (layers_[i].full) lsa_catch_up(i / 4, layers_[i], layer_shape(&layers_[i]), pos);
    lsa_use_ = pos >= lsa_dec_min_;
}

bool Worker::lsa_prefill(int ord, const Layer& L, const AttnShape& a, int r0, int mb, const int* pos, const float* proj) {
    if (cur_slot_ != lsa_slot_) return false;  // another slot's prompt: dense, the cache stays with its owner
    if (a.split) {  // (the owner attached to a shared prefix: set_prefix invalidated it already)
        lsa_slot_ = -1;
        return false;
    }
    const int p0 = pf_p0_ + r0;
    lsa_catch_up(ord, L, a, p0 + mb);
    if (!lsa_use_ || mb > kChunk) return false;
    const int qbw = ash_.nq * 256;
    lsa_rows(ord, L, a, qbuf_ + (size_t)r0 * qbw, pos, mb, (p0 + mb - 1) / kLsaBlk * LSA_BPB, proj,
             act_ + (size_t)r0 * ow_);
    static const char* dir = env_str("QE_LSA_DUMP");
    static const int at = env_int("QE_LSA_DUMP_POS", -1);
    if (dir && at >= p0 && at < p0 + mb) {  // debug (lsa_ref.py --engine): lists, gated outputs, gates of this batch
        CUDA_CHECK(cudaStreamSynchronize(stream));
        auto put = [&](const char* tag, const void* src, size_t bytes, size_t pitch = 0, size_t width = 0, int rows = 0) {
            std::vector<char> b(bytes);
            if (pitch)
                CUDA_CHECK(cudaMemcpy2D(b.data(), width, src, pitch, width, rows, cudaMemcpyDeviceToHost));
            else
                CUDA_CHECK(cudaMemcpy(b.data(), src, bytes, cudaMemcpyDeviceToHost));
            char fn[512];
            snprintf(fn, sizeof fn, "%s/L%02d_r%d_%s.bin", dir, ord, rank, tag);
            FILE* f = fopen(fn, "wb");
            CHECK(f, "open %s", fn);
            fwrite(b.data(), 1, b.size(), f);
            fclose(f);
        };
        put("list", lsa_list_, (size_t)mb * kLsaListMax * 4);
        put("nlist", lsa_n_, (size_t)mb * 4);
        put("out", act_ + (size_t)r0 * ow_, (size_t)mb * ow_ * 2);
        put("proj", proj, (size_t)mb * ash_.nq * 512 * 4, (size_t)proj_ld_ * 4, (size_t)ash_.nq * 512 * 4, mb);
    }
    return true;
}

void Worker::mixer_rows(int i, int r0, int mb, const int* pos, int slot_off, bool pb) {
    Layer& L = layers_[i];
    const int H = c_.hidden;
    const float eps = c_.eps;
    cudaStream_t st = stream;
    const bf16* x = xn_ + (size_t)r0 * H;
    float* proj = proj_ + (size_t)r0 * proj_ld_;
    if (L.full) {
        const int qw = ow_, qbw = ash_.nq * 256;
        matmul(L.fa.qkv, x, H, proj, proj_ld_, mb, st);
        AttnShape a = layer_shape(&L);
        a.xrow0 = r0;
        a.pf_p0 = pf_p0_ >= 0 ? pf_p0_ + r0 : -1;
        xchg_fill(a);
        attn_prep(proj, proj_ld_, a, L.fa.q_norm, L.fa.k_norm, eps, inv_freq_, pos, mb,
                  qbuf_ + (size_t)r0 * qbw, L.fa.kc, L.fa.vc, st);
        if (pf_p0_ >= 0) lsa_dump(*this, rank, i, i / 4, a, p_, pf_p0_ + r0, mb, qbuf_ + (size_t)r0 * qbw, L.fa.kc, L.fa.vc,
                                  L.fa.ks, L.fa.vs, st);
        if (!(dbg_skip() & 8) && !(lsa_on_ && pf_p0_ >= 0 && lsa_prefill(i / 4, L, a, r0, mb, pos, proj)))
            attend(a, qbuf_ + (size_t)r0 * qbw, L.fa.kc, L.fa.vc, pos, mb, proj, act_ + (size_t)r0 * qw);
        matmul_part(L.fa.o, act_ + (size_t)r0 * qw, qw, mb, r0, pb);
    } else {
        const int ldab = 2 * dsh_.ab_pad, vw = dsh_.nv * 128;
        matmul(L.dn.in, x, H, proj, proj_ld_, mb, st);
        const size_t abs = (size_t)kChunk * ldab;
        float* ab = ab_ + (size_t)r0 * ldab;
        DeltaShape ds = dsh_;  // ab_splits = 1 with the single-slice prefill projection
        const bool ab1 = dn_prefill_fused(mb) && env_int("QE_DN_AB", 1) && dn_ab_prefill_ok(L.dn.ab);
        if (ab1) ds.ab_splits = 1;
        if (mb <= kMaxGemvTokens) gemv_w16(L.dn.ab, x, H, ab, ldab, mb, st, kAbSplits, abs);
        else if (dbg_skip() & 16) {
        } else if (ab1) dn_ab_prefill(L.dn.ab, xbf_cur_ ? xbf_cur_ : x, H, ab, ldab, mb, st);
        else gemm_w16(L.dn.ab, xbf_cur_ ? xbf_cur_ : x, H, ab, ldab, mb, st, kAbSplits, abs);
        float* cv = conv_out_ + (size_t)r0 * dn_ch_;
        if (dbg_skip() & 2) {
        } else if (dn_prefill_fused(mb)) {
            dn_prefill(proj, proj_ld_, dn_ch_, L.dn.conv_w, L.dn.hist, pos, ds, ab, L.dn.A, L.dn.dt_bias,
                       L.dn.S, dn_slot_floats_, dn_cur_, mb, cv, dn_qk_ + (size_t)r0 * 2 * dsh_.nk * 128,
                       dn_gb_ + (size_t)r0 * 2 * dsh_.nv, dno_ + (size_t)r0 * vw, st, slot_off);
        } else {
            dn_conv(proj, proj_ld_, dn_ch_, L.dn.conv_w, L.dn.hist, pos, mb, cv, st);
            dn_core(cv, dn_ch_, dsh_, ab, L.dn.A, L.dn.dt_bias, L.dn.S, dn_slot_floats_, dn_cur_, mb,
                    false, dn_qk_ + (size_t)r0 * 2 * dsh_.nk * 128, dn_gb_ + (size_t)r0 * 2 * dsh_.nv,
                    dno_ + (size_t)r0 * vw, st, slot_off);
        }
        {
            int8_t* xq = nullptr;
            float* xsc = nullptr;
            int G = 0;
            gemm_i8_prequant_out(act_ + (size_t)r0 * vw, mb, vw, r0, &xq, &xsc, &G);
            dn_out(dno_ + (size_t)r0 * vw, proj + dn_ch_, proj_ld_, L.dn.norm_w, dsh_.nv, eps, mb,
                   act_ + (size_t)r0 * vw, st, nullptr, xq, xsc, G);
        }
        matmul_part(L.dn.out, act_ + (size_t)r0 * vw, vw, mb, r0, pb);
    }
}

