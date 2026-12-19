// 27B worker (Worker: one card): weight load. Lines 1014-1662 of engine_worker.cpp before the q27 split.
// Holds: kv_scale_file, load_w4, gather_bf16, load_w16, load_lin, load_mtp, load_bf16, load_f32, Worker::load.
// Piece of engine_worker.cpp, included there at file scope in the old order; not a standalone file.
// QE_KV_SCALES: side file of FP8 KV scales (opened once, shared by the GPU threads)
static const SafeTensors* kv_scale_file() {
    static const std::unique_ptr<SafeTensors> f = []() -> std::unique_ptr<SafeTensors> {
        const char* p = env_str("QE_KV_SCALES");
        if (!p) return nullptr;
        std::unique_ptr<SafeTensors> s(new SafeTensors);
        s->open(p);
        printf("KV cache scales from %s\n", p);
        return s;
    }();
    return f.get();
}

W4 Worker::load_w4(const SafeTensors& st, const std::vector<RowSpec>& rows, int c0, int c1,
                   bool glu) {
    // bits per weight from the packed width and the group-128 scales (compressed-tensors pack-quantized: int32 words
    // of 8 nibbles or 4 bytes): 4 = the INT4 layout, 8 = Q8 (an INT8 checkpoint)
    // [gh35-w4-dtype] dtype, shape and size of both tensors of every source before any copy (format_w4.h): an NVFP4
    // pack (U8 / F8_E4M3 under the same names) is refused by tensor name, dtype and shape instead of being misread
    int K = 0, bits = 0;
    {
        const std::string e = w4_layout_error(rows[0].name, st.get(rows[0].name + ".weight_packed"),
                                              st.get(rows[0].name + ".weight_scale"), rows[0].r1, &K, &bits);
        CHECK(e.empty(), "%s", e.c_str());
    }
    const int wpr = K * bits / 32, bpk = bits / 4;  // int32 words per source row, nibble slots per k (bytes = k * bpk / 2)
    if (c0 < 0) { c0 = 0; c1 = K; }
    const int kl = c1 - c0;
    int n = 0;
    for (auto& r : rows) n += r.r1 - r.r0;
    CHECK(n % 16 == 0 && kl > 0 && kl % 128 == 0 && c0 % 128 == 0 && c0 >= 0 && c1 <= K, "w%d %s n=%d k=%d (columns %d..%d of %d)",
          bits, rows[0].name.c_str(), n, kl, c0, c1, K);
    const size_t rowb = (size_t)kl * bpk / 2, srow = (size_t)K * bpk / 2;  // bytes per row: slice / source
    int32_t* tq = (int32_t*)g_scratch_q.get((size_t)n * rowb);
    bf16* ts = (bf16*)g_scratch_s.get((size_t)n * (kl / 128) * 2);
    int off = 0;
    for (auto& r : rows) {
        const TensorInfo& q = st.get(r.name + ".weight_packed");
        const TensorInfo& s = st.get(r.name + ".weight_scale");
        int Kr = 0, br = 0;
        const std::string e = w4_layout_error(r.name, q, s, r.r1, &Kr, &br);
        CHECK(e.empty(), "%s", e.c_str());
        CHECK(r.r0 >= 0 && r.r0 <= r.r1 && q.shape[1] == wpr && Kr == K && br == bits, "K / bits mismatch in %s", r.name.c_str());
        const int h = r.r1 - r.r0;
        // H2D on the stream of the repack (as the Flash-Next loaders, qfn_prefill_r4): a plain cudaMemcpy2D from the
        // pageable (mmapped) file runs on the legacy stream and may return before its DMA lands, and `stream` is
        // non-blocking: the repack could read the reused scratch while it still held the previous tensor
        CUDA_CHECK(cudaMemcpy2DAsync((char*)tq + (size_t)off * rowb, rowb,
                                     q.data + (size_t)r.r0 * srow + (size_t)c0 * bpk / 2, srow, rowb, h,
                                     cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpy2DAsync(ts + (size_t)off * (kl / 128), kl / 128 * 2,
                                     s.data + ((size_t)r.r0 * (K / 128) + c0 / 128) * 2, K / 128 * 2,
                                     kl / 128 * 2, h, cudaMemcpyHostToDevice, stream));
        off += h;
    }
    W4 w;
    w.n = n;
    w.k = kl;
    w.glu = glu;
    w.bits = bits;
    if (bits == 8) has_q8_ = true;
    uint4* dq = (uint4*)dalloc((size_t)n * rowb, true);
    bf16* ds = (bf16*)dalloc(w4_sbytes(n, kl), true);
    auto repack = [&](const int32_t* q, const bf16* sc) {
        if (bits == 8) repack_q8(q, sc, n, kl, dq, ds, stream);
        else repack_w4(q, sc, n, kl, dq, ds, stream);
    };
    if (glu) {  // interleave gate/up rows per 16-row tile, via a temporary copy
        int32_t* gq;
        bf16* gs;
        CUDA_CHECK(cudaMalloc(&gq, (size_t)n * rowb));
        CUDA_CHECK(cudaMalloc(&gs, (size_t)n * (kl / 128) * 2));
        glu_interleave_rows(tq, ts, n, kl, gq, gs, stream, bits);
        repack(gq, gs);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CUDA_CHECK(cudaFree(gq));
        CUDA_CHECK(cudaFree(gs));
    } else {
        repack(tq, ts);
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    w.q = dq;
    w.s = ds;
    return w;
}

bf16* Worker::gather_bf16(const SafeTensors& st, const std::vector<RowSpec>& rows, int pad_to,
                          int c0, int c1, int* n_out, int* k_out) {
    const int K = st.get(rows[0].name).shape[1];
    if (c0 < 0) { c0 = 0; c1 = K; }
    const int kl = c1 - c0;
    int n = 0;
    for (auto& r : rows) n += round_up(r.r1 - r.r0, pad_to);
    CHECK(n % 16 == 0 && kl % 16 == 0, "w16 rows %d k %d", n, kl);
    bf16* tmp = (bf16*)g_scratch_q.get((size_t)n * kl * 2);
    CUDA_CHECK(cudaMemsetAsync(tmp, 0, (size_t)n * kl * 2, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    int off = 0;
    for (auto& r : rows) {
        const TensorInfo& t = st.get(r.name);
        CHECK(t.dtype == "BF16" && t.shape[1] == K, "w16 %s", r.name.c_str());
        CUDA_CHECK(cudaMemcpy2DAsync(tmp + (size_t)off * kl, (size_t)kl * 2,
                                     t.data + ((size_t)r.r0 * K + c0) * 2, (size_t)K * 2,
                                     (size_t)kl * 2, r.r1 - r.r0, cudaMemcpyHostToDevice, stream));  // ordered with the consumer
        off += round_up(r.r1 - r.r0, pad_to);
    }
    *n_out = n;
    *k_out = kl;
    return tmp;
}

W16 Worker::load_w16(const SafeTensors& st, const std::vector<RowSpec>& rows, int pad_to, int c0,
                     int c1) {
    W16 w;
    bf16* tmp = gather_bf16(st, rows, pad_to, c0, c1, &w.n, &w.k);
    uint4* d = (uint4*)dalloc(w16_bytes(w.n, w.k), true);
    repack_w16(tmp, w.n, w.k, d, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    w.w = d;
    return w;
}

Lin Worker::load_lin(const SafeTensors& st, const std::vector<RowSpec>& rows, int pad_to,
                     bool as4, int c0, int c1) {
    Lin l;
    // [dfl-cfg] an already-packed matrix (name.weight_packed + weight_scale, compressed-tensors 4-bit symmetric group 128,
    // e.g. the MTP layer an AutoRound export quantized; issue #36): its codes and scales as they are (load_w4), not
    // dequantized and rounded a second time; used whatever QE_MTP_W4 says (there is no bf16 copy to fall back to).
    // (Also reached by the draft head's lm_head rows: a packed-only lm_head still stops at the verify head's BF16 read.)
    {
        const std::string& n0 = rows[0].name;
        const std::string sfx = ".weight";
        if (n0.size() > sfx.size() && n0.compare(n0.size() - sfx.size(), sfx.size(), sfx) == 0 && !st.has(n0)) {
            std::vector<RowSpec> pr = rows;
            for (auto& r : pr) {
                r.name = r.name.substr(0, r.name.size() - sfx.size());
                CHECK(st.has(r.name + ".weight_packed") && st.has(r.name + ".weight_scale") && !st.has(r.name + ".weight_zero_point") && !st.has(r.name + ".weight_g_idx"),
                      "%s: neither bf16 nor a symmetric packed matrix (weight_packed + weight_scale)", r.name.c_str());
            }
            l.is4 = true;
            l.q = load_w4(st, pr, c0, c1, false);
            CHECK(l.q.bits == 4, "%s: a packed %d-bit matrix where a 4-bit or bf16 one is read", pr[0].name.c_str(), l.q.bits);
            return l;
        }
    }
    l.is4 = as4;
    if (!as4) {
        l.f = load_w16(st, rows, pad_to, c0, c1);
        return l;
    }
    int n, k;
    bf16* tmp = gather_bf16(st, rows, pad_to, c0, c1, &n, &k);
    int32_t* q = (int32_t*)g_scratch_s.get((size_t)n * k / 2 + (size_t)n * (k / 128) * 2);
    bf16* sc = (bf16*)((char*)q + (size_t)n * k / 2);
    quantize_w4_rtn(tmp, n, k, q, sc, stream);
    l.q.n = n;
    l.q.k = k;
    uint4* dq = (uint4*)dalloc(w4_qbytes(n, k), true);
    bf16* ds = (bf16*)dalloc(w4_sbytes(n, k), true);
    repack_w4(q, sc, n, k, dq, ds, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    l.q.q = dq;
    l.q.s = ds;
    return l;
}

void Worker::load_mtp(const SafeTensors& st) {
    const int H = c_.hidden;
    const std::string a = "mtp.layers.0.self_attn.", l = "mtp.layers.0.";
    const bool w4 = env_int("QE_MTP_W4", 1) != 0;
    mtp_.fc = load_lin(st, {{"mtp.fc.weight", 0, H}}, 16, w4, p_.fc_k.b, p_.fc_k.e);
    mtp_.qkv = load_lin(st,
                        {{a + "q_proj.weight", p_.q_heads.b * 512, p_.q_heads.e * 512},
                         {a + "k_proj.weight", p_.kv_heads.b * 256, p_.kv_heads.e * 256},
                         {a + "v_proj.weight", p_.kv_heads.b * 256, p_.kv_heads.e * 256}},
                        16, w4);
    mtp_.o = load_lin(st, {{a + "o_proj.weight", 0, H}}, 16, w4, p_.o_heads.b * 256,
                      p_.o_heads.e * 256);
    mtp_.gate_up = load_lin(st,
                            {{l + "mlp.gate_proj.weight", p_.inter.b, p_.inter.e},
                             {l + "mlp.up_proj.weight", p_.inter.b, p_.inter.e}},
                            16, w4);
    mtp_.down = load_lin(st, {{l + "mlp.down_proj.weight", 0, H}}, 16, w4, p_.inter.b, p_.inter.e);
    mtp_.pre_e = load_bf16(st, "mtp.pre_fc_norm_embedding.weight", -1, -1);
    mtp_.pre_h = load_bf16(st, "mtp.pre_fc_norm_hidden.weight", -1, -1);
    mtp_.in_norm = load_bf16(st, l + "input_layernorm.weight", -1, -1);
    mtp_.post_norm = load_bf16(st, l + "post_attention_layernorm.weight", -1, -1);
    mtp_.q_norm = load_bf16(st, a + "q_norm.weight", -1, -1);
    mtp_.k_norm = load_bf16(st, a + "k_norm.weight", -1, -1);
    mtp_.norm = load_bf16(st, "mtp.norm.weight", -1, -1);
    has_mtp = true;
}

bf16* Worker::load_bf16(const SafeTensors& st, const std::string& name, int b, int e) {
    const TensorInfo& t = st.get(name);
    CHECK(t.dtype == "BF16", "%s dtype %s", name.c_str(), t.dtype.c_str());
    size_t row = t.nbytes / 2 / t.shape[0];  // elements per leading index
    if (e < 0) { b = 0; e = t.shape[0]; }
    bf16* d = (bf16*)dalloc((e - b) * row * 2, true);
    CUDA_CHECK(cudaMemcpy(d, t.data + b * row * 2, (e - b) * row * 2, cudaMemcpyHostToDevice));
    return d;
}

float* Worker::load_f32(const SafeTensors& st, const std::string& name, int b, int e,
                        bool neg_exp) {
    const TensorInfo& t = st.get(name);
    std::vector<float> h(e - b);
    for (int i = b; i < e; i++) {
        float v;
        if (t.dtype == "BF16") {
            uint32_t u = (uint32_t)((const uint16_t*)t.data)[i] << 16;
            memcpy(&v, &u, 4);
        } else {
            v = ((const float*)t.data)[i];
        }
        h[i - b] = neg_exp ? -std::exp(v) : v;
    }
    float* d = (float*)dalloc(h.size() * 4, true);
    CUDA_CHECK(cudaMemcpy(d, h.data(), h.size() * 4, cudaMemcpyHostToDevice));
    return d;
}

void Worker::load(const SafeTensors& st, const SafeTensors* mtp_st, const bf16* embed_mapped) {
    CUDA_CHECK(cudaSetDevice(device));
    gemv_workspace_init();  // wide-GEMV scratch (also counted before slot planning)
    if (dec_d8_min() > 0) gemm_d8_prepare();  // [q27-rows review L1 / L5] d8 workspaces (~10 MB) before the KV pool is sized
    // ~7 MB of VRAM per decode-step graph; GPU headroom after the slots is ~1 GB on a card
    // that also drives a desktop
    spec_graphs_.cap = env_int("QE_GRAPHS_SPEC", 64);
    batch_graphs_.cap = env_int("QE_GRAPHS_BATCH", 24);
    graphs_.cap = 16;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    {
        int lo, hi;  // all-reduces get the higher priority so their blocks start promptly
        CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&lo, &hi));
        CUDA_CHECK(cudaStreamCreateWithPriority(&comm_stream_, cudaStreamNonBlocking, hi));
        CUDA_CHECK(cudaStreamCreateWithFlags(&pf_stream_, cudaStreamNonBlocking));
        evs_.resize(16);
        for (auto& e : evs_) CUDA_CHECK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
    }
    embed_ = embed_mapped;
    if (env_set("QE_KV_FP8")) kv_fp8_ = env_int("QE_KV_FP8", kv_fp8_) != 0;
    {
        const int b = env_int("QE_KV_BITS", 8);
        kv4_ = b == 4;
        if (b != 4 && b != 8 && rank == 0) printf("QE_KV_BITS=%d not supported (4 or 8): FP8 KV cache\n", b);
    }
    if (env_set("QE_GLU")) glu_ = env_int("QE_GLU", glu_) != 0;
    attention_init();
    attention_prefill_init();
    dn_chunk_init();
    qe_wd_init(rank, device);  // collective watchdog: budget, rank and the host record on this device
    const int H = c_.hidden;

    // --- shapes of this card's slice ---
    const int qpk = c_.n_q / c_.n_kv, vpk = c_.lin_nv / c_.lin_nk;
    ash_ = {};
    ash_.nq = p_.q_heads.size();
    ash_.nkv = p_.kv_heads.size();
    ash_.max_t = 0;  // set by select_slot
    CHECK(ash_.nkv <= kMaxLocalKv && ash_.nq <= 32, "attn shape");
    for (int k = 0; k < ash_.nkv; k++) {
        const int gk = p_.kv_heads.b + k;
        ash_.kv_qb[k] = std::max(gk * qpk, p_.q_heads.b) - p_.q_heads.b;
        ash_.kv_qe[k] = std::min((gk + 1) * qpk, p_.q_heads.e) - p_.q_heads.b;
    }
    for (int h = 0; h < ash_.nq; h++) ash_.q2kv[h] = (p_.q_heads.b + h) / qpk - p_.kv_heads.b;
    // o_proj heads (the attention output rows): a subset of the q heads computed here
    CHECK(p_.o_heads.b >= p_.q_heads.b && p_.o_heads.e <= p_.q_heads.e, "o_proj heads outside the q heads");
    ash_.ob = p_.o_heads.b - p_.q_heads.b;
    ash_.no = p_.o_heads.size();
    ow_ = ash_.no * 256;
    ash_.dchunk_min = env_int("QE_DEC_CHUNK_MIN", -1);
    if (env_set("QE_KV_XDIV")) ash_.xdiv = env_int("QE_KV_XDIV", ash_.xdiv);
    if (env_set("QE_KV_XSKIP")) ash_.xskip = env_int("QE_KV_XSKIP", ash_.xskip);
    set_plan(p_);
    dsh_ = {};
    dsh_.nk = p_.k_heads.size();
    dsh_.nv = p_.v_heads.size();
    dsh_.ab_pad = round_up(dsh_.nv, 8);
    dsh_.ab_splits = kAbSplits;
    dsh_.ab_rows = kChunk;
    CHECK(dsh_.nv <= 64, "delta shape");
    for (int v = 0; v < dsh_.nv; v++) dsh_.v2k[v] = (p_.v_heads.b + v) / vpk - p_.k_heads.b;
    dn_ch_ = (2 * dsh_.nk + dsh_.nv) * 128;
    const int I = p_.inter.size();
    const int kd = c_.lin_nk * 128;  // global key dim of in_proj_qkv sections

    layers_.resize(c_.layers);
    if (g_load_drop27.on()) {  // every card reads (a slice of) every layer: its pages go once all cards are past it
        for (int i = 0; i < c_.layers; i++) g_load_drop27.expect(&st, lp(i));
    }
    g_load_drop27.ready();
    for (int i = 0; i < c_.layers; i++) {
        if (i > 0 && g_load_drop27.on()) {  // layer i - 1 read: its copies out of the mapping are done
            CUDA_CHECK(cudaDeviceSynchronize());  // (plain cudaMemcpy from pageable memory too)
            g_load_drop27.done(&st, lp(i - 1));
        }
        Layer& L = layers_[i];
        const std::string pre = lp(i);
        L.full = c_.is_full[i];
        L.in_norm = load_bf16(st, pre + "input_layernorm.weight", -1, -1);
        L.post_norm = load_bf16(st, pre + "post_attention_layernorm.weight", -1, -1);
        if (L.full) {
            const std::string a = pre + "self_attn.";
            L.fa.qkv = load_w4(st,
                               {{a + "q_proj", p_.q_heads.b * 512, p_.q_heads.e * 512},
                                {a + "k_proj", p_.kv_heads.b * 256, p_.kv_heads.e * 256},
                                {a + "v_proj", p_.kv_heads.b * 256, p_.kv_heads.e * 256}},
                               -1, -1);
            L.fa.o = load_w4(st, {{a + "o_proj", 0, H}}, p_.o_heads.b * 256, p_.o_heads.e * 256);
            L.fa.q_norm = load_bf16(st, a + "q_norm.weight", -1, -1);
            L.fa.k_norm = load_bf16(st, a + "k_norm.weight", -1, -1);
            // FP8 KV scales: the checkpoint's, else QE_KV_SCALES (a safetensors file with the same k_scale / v_scale
            // names, e.g. the INT4 checkpoint of the same model: K / V activations are the model's, not the weight
            // format's), else a bf16 cache (half the pool)
            const SafeTensors* kss = st.has(a + "k_scale") && st.has(a + "v_scale") ? &st : nullptr;
            if (!kss && kv_scale_file() && kv_scale_file()->has(a + "k_scale") && kv_scale_file()->has(a + "v_scale"))
                kss = kv_scale_file();
            if (kss) {
                auto scalar = [&](const std::string& n) {
                    const TensorInfo& t = kss->get(n);
                    uint32_t u = (uint32_t)((const uint16_t*)t.data)[0] << 16;
                    float v;
                    memcpy(&v, &u, 4);
                    return t.dtype == "BF16" ? v : ((const float*)t.data)[0];
                };
                L.fa.ks = scalar(a + "k_scale");
                L.fa.vs = scalar(a + "v_scale");
                mtp_ks_ = std::max(mtp_ks_, L.fa.ks);
                mtp_vs_ = std::max(mtp_vs_, L.fa.vs);
            } else {
                kv_fp8_ = false;  // no calibrated scales: keep a bf16 cache
                if (kv4_ && rank == 0 && !kv4_noscale_said_)  // (the 4-bit cache stages fp8 for the prefill: it needs them too)
                    printf("QE_KV_BITS=4: the checkpoint has no FP8 KV scales (QE_KV_SCALES sets a file): bf16 KV cache instead\n");
                kv4_noscale_said_ = true;
                kv4_ = false;
            }
        } else {
            const std::string a = pre + "linear_attn.";
            const int kb = p_.k_heads.b * 128, ke = p_.k_heads.e * 128;
            const int vb = p_.v_heads.b * 128, ve = p_.v_heads.e * 128;
            L.dn.in = load_w4(st,
                              {{a + "in_proj_qkv", kb, ke},
                               {a + "in_proj_qkv", kd + kb, kd + ke},
                               {a + "in_proj_qkv", 2 * kd + vb, 2 * kd + ve},
                               {a + "in_proj_z", vb, ve}},
                              -1, -1);
            L.dn.ab = load_w16(st,
                               {{a + "in_proj_b.weight", p_.v_heads.b, p_.v_heads.e},
                                {a + "in_proj_a.weight", p_.v_heads.b, p_.v_heads.e}},
                               8);
            if (gemv_h16_on()) {  // fp16 copy read from the XH activations by the decode step
                L.dn.abh = L.dn.ab;
                L.dn.abh.w = (uint4*)dalloc(w16_bytes(L.dn.ab.n, L.dn.ab.k), true);
                w16_to_h(L.dn.ab, (uint4*)L.dn.abh.w, stream);
                CUDA_CHECK(cudaStreamSynchronize(stream));
            }
            L.dn.out = load_w4(st, {{a + "out_proj", 0, H}}, vb, ve);
            // conv weight [10240][1][4] -> local channels in the same q|k|v order
            {
                const TensorInfo& t = st.get(a + "conv1d.weight");
                bf16* d = (bf16*)dalloc((size_t)dn_ch_ * 4 * 2, true);
                const int segs[3][2] = {{kb, ke}, {kd + kb, kd + ke}, {2 * kd + vb, 2 * kd + ve}};
                int off = 0;
                for (auto& sg : segs) {
                    const int nrow = sg[1] - sg[0];
                    CUDA_CHECK(cudaMemcpy(d + (size_t)off * 4, t.data + (size_t)sg[0] * 8,
                                          (size_t)nrow * 8, cudaMemcpyHostToDevice));
                    off += nrow;
                }
                L.dn.conv_w = d;
            }
            L.dn.A = load_f32(st, a + "A_log", p_.v_heads.b, p_.v_heads.e, true);
            L.dn.dt_bias = load_f32(st, a + "dt_bias", p_.v_heads.b, p_.v_heads.e, false);
            L.dn.norm_w = load_bf16(st, a + "norm.weight", -1, -1);
            dn_slot_floats_ = (size_t)dsh_.nv * 128 * 128;
            // lazy state writes of single-row steps (dn_lazy_of): state written every T-th step
            dsh_.lazy_t = env_int("QE_DN_LAZY", 3);
        }
        L.gate_up = load_w4(st,
                            {{pre + "mlp.gate_proj", p_.inter.b, p_.inter.e},
                             {pre + "mlp.up_proj", p_.inter.b, p_.inter.e}},
                            -1, -1, glu_);
        L.down = load_w4(st, {{pre + "mlp.down_proj", 0, H}}, p_.inter.b, p_.inter.e);
    }
    if (g_load_drop27.on() && c_.layers > 0) {
        CUDA_CHECK(cudaDeviceSynchronize());
        g_load_drop27.done(&st, lp(c_.layers - 1));
    }
    final_norm_ = load_bf16(st, "model.language_model.norm.weight", -1, -1);
    if (has_q8_) {  // INT8 checkpoint: the producers' W4A8 prequantization is off (gemm.cu gemm_q8_model)
        gemm_q8_model(true);
        if (rank == 0) printf("INT8 layer weights (Q8 layout): decode %s, prefill %s\n",
                              gemv_h16_on() ? "H16 GEMV" : "bf16 GEMV", env_int("QE_PREFILL_INT8", 1) ? "W8A8" : "fp16-acc");
    }
    if (mtp_st) {
        load_mtp(*mtp_st);
        const bool w4 = env_int("QE_DRAFT_HEAD_W4", 1) != 0;
        if (draft_ids.empty()) {
            // (the INT4 verify head is this same RTN g128 matrix: shared below, not a second 0.65 GB copy; review L6)
            if (w4 && h4r_ > 0) draft_head_.is4 = true;
            else draft_head_ = load_lin(st, {{"lm_head.weight", p_.vocab.b, p_.vocab.e}}, 16, w4);
            draft_v_ = p_.vocab.size();
        } else {
            // gather the selected rows on the host, then quantize like any draft weight
            const TensorInfo& t = st.get("lm_head.weight");
            const int K = t.shape[1], n = draft_ids.size();
            CHECK(n % 16 == 0, "draft vocab share %d", n);
            std::vector<bf16> rows((size_t)n * K);
            for (int i = 0; i < n; i++)
                memcpy(&rows[(size_t)i * K], t.data + (size_t)draft_ids[i] * K * 2, (size_t)K * 2);
            bf16* tmp = (bf16*)g_scratch_q.get((size_t)n * K * 2);
            CUDA_CHECK(cudaMemcpyAsync(tmp, rows.data(), rows.size() * 2, cudaMemcpyHostToDevice, stream));  // ordered with the quantize
            draft_head_.is4 = w4;
            if (w4) {
                int32_t* q = (int32_t*)g_scratch_s.get((size_t)n * K / 2 + (size_t)n * (K / 128) * 2);
                bf16* sc = (bf16*)((char*)q + (size_t)n * K / 2);
                quantize_w4_rtn(tmp, n, K, q, sc, stream);
                draft_head_.q.n = n;
                draft_head_.q.k = K;
                uint4* dq = (uint4*)dalloc(w4_qbytes(n, K), true);
                bf16* ds = (bf16*)dalloc(w4_sbytes(n, K), true);
                repack_w4(q, sc, n, K, dq, ds, stream);
                draft_head_.q.q = dq;
                draft_head_.q.s = ds;
            } else {
                draft_head_.f.n = n;
                draft_head_.f.k = K;
                uint4* d = (uint4*)dalloc(w16_bytes(n, K), true);
                repack_w16(tmp, n, K, d, stream);
                draft_head_.f.w = d;
            }
            CUDA_CHECK(cudaStreamSynchronize(stream));
            draft_map_ = (int*)dalloc(n * 4, true);
            CUDA_CHECK(cudaMemcpy(draft_map_, draft_ids.data(), n * 4, cudaMemcpyHostToDevice));
            draft_v_ = n;
        }
    }
    {
        const std::vector<RowSpec> rows = {{"lm_head.weight", p_.vocab.b, p_.vocab.e}};
        // [q27-head4r] QE_HEAD4R=R (default 16, 0 = the INT8 head): INT4 RTN g128 screen + exact bf16 rescore of the top-R from mapped pinned host
        // rows; it replaces the INT8 head (VRAM 1.29 -> 0.65 GB on one card). The engine pinned the rows before the load
        // (h4_pin, every card or none) and set h4r_; no pinned memory: the INT8 head, one line (Engine)
        if (h4r_ > 0) {
            int n, k;
            bf16* tmp = gather_bf16(st, rows, 16, -1, -1, &n, &k);
            int32_t* q = (int32_t*)g_scratch_s.get((size_t)n * k / 2 + (size_t)n * (k / 128) * 2);
            bf16* sc = (bf16*)((char*)q + (size_t)n * k / 2);
            quantize_w4_rtn(tmp, n, k, q, sc, stream);
            lm_head4_.n = n;
            lm_head4_.k = k;
            lm_head4_.bits = 4;
            uint4* dq = (uint4*)dalloc(w4_qbytes(n, k), true);
            bf16* ds = (bf16*)dalloc(w4_sbytes(n, k), true);
            repack_w4(q, sc, n, k, dq, ds, stream);
            CUDA_CHECK(cudaStreamSynchronize(stream));
            lm_head4_.q = dq;
            lm_head4_.s = ds;
            if (draft_head_.is4 && !draft_head_.q.q) draft_head_.q = lm_head4_;  // (full-vocabulary MTP draft head)
            CHECK(h4_host_ && (size_t)n * k * 2 == h4_pin_bytes(), "head4r pinned rows");
            h4_host_bytes_ = (size_t)n * k * 2;
            const TensorInfo& t = st.get("lm_head.weight");
            const int nr = p_.vocab.e - p_.vocab.b;
            memcpy(h4_host_, t.data + (size_t)p_.vocab.b * k * 2, (size_t)nr * k * 2);
            if (n > nr) memset(h4_host_ + (size_t)nr * k, 0, (size_t)(n - nr) * k * 2);
            h4ws_ = h4_ws(dalloc(h4_ws_bytes(kH4MaxRows), false), kH4MaxRows);
            if (rank == 0)
                printf("verify head: INT4 screen (%.2f GB per card) + exact bf16 rescore of the top %d (greedy) / %d (sampling, "
                       "logprobs) from %.2f GB pinned host rows (QE_HEAD4R=0: INT8 head)\n",
                       (w4_qbytes(n, k) + w4_sbytes(n, k)) / 1e9, h4r_, kH4MaxR, (double)n * k * 2 / 1e9);
        } else if (env_int("QE_HEAD_W8", 1) == 0) {  // INT8 (group 128, like GGUF Q8_0) halves the largest per-token read; QE_HEAD_W8=0 keeps bf16
            lm_head_.f = load_w16(st, rows, 16);
        } else {
            int n, k;
            bf16* tmp = gather_bf16(st, rows, 16, -1, -1, &n, &k);
            lm_head_.is8 = true;
            lm_head_.q8.n = n;
            lm_head_.q8.k = k;
            uint4* q = (uint4*)dalloc(w8_qbytes(n, k), true);
            bf16* sc = (bf16*)dalloc(w4_sbytes(n, k), true);
            quantize_w8(tmp, n, k, q, sc, stream);
            CUDA_CHECK(cudaStreamSynchronize(stream));
            lm_head_.q8.q = q;
            lm_head_.q8.s = sc;
        }
    }

    {
        inv_freq_ = (float*)dalloc(33 * 4, true);  // [32] inverse frequencies + [32] the q factor (rope_table_host)
        set_rope();
        rope3_ = (int*)dalloc((2 + 3 * (size_t)kChunk) * 4, true);
        CUDA_CHECK(cudaMemset(rope3_, 0, 8));
        ash_.rpos3 = rope3_;
    }

    // --- activations (sized for a prefill chunk; decode uses the first rows) ---
    const int M = kChunk;
    proj_ld_ = std::max({ash_.nq * 512 + 2 * ash_.nkv * 256, dn_ch_ + dsh_.nv * 128, 2 * I});
    const int act_w = std::max({ow_, dsh_.nv * 128, I});
    resid_ = (float*)dalloc((size_t)M * H * 4, false);
    partial_ = (float*)dalloc((size_t)M * H * 4, false);
    proj_ = (float*)dalloc((size_t)M * proj_ld_ * 4, false);
    ab_ = (float*)dalloc((size_t)kAbSplits * M * 2 * dsh_.ab_pad * 4, false);
    conv_out_ = (float*)dalloc((size_t)M * dn_ch_ * 4, false);
    dno_ = (float*)dalloc((size_t)M * dsh_.nv * 128 * 4, false);
    dn_qk_ = (float*)dalloc((size_t)M * 2 * dsh_.nk * 128 * 4, false);
    dn_gb_ = (float*)dalloc((size_t)M * 2 * dsh_.nv * 4, false);
    attn_work_ = (float*)dalloc(attn_work_floats(ash_) * kMaxSegs * 4, false);  // per batched sequence
    for (auto& L : layers_)
        if (!L.full) {
            spec_cv_.push_back((float*)dalloc((size_t)kMaxBatchRows * dn_ch_ * 4, false));
            spec_qk_.push_back((float*)dalloc((size_t)kMaxBatchRows * 2 * dsh_.nk * 128 * 4, false));
            spec_gb_.push_back((float*)dalloc((size_t)kMaxBatchRows * 2 * dsh_.nv * 4, false));
        }
    CHECK((int)spec_cv_.size() <= kMaxLinLayers, "too many delta-net layers");
    pattn_work_floats_ = attention_prefill_work_floats(5 * 1024, ash_.nq);  // splits * rows <= 5120
    pattn_work_ = (float*)dalloc(pattn_work_floats_ * 4, false);
    if (const char* lp = env_str("QE_LSA")) lsa_load(lp);
    // local key rows: the native context plus the chunk (a YaRN context: size_ctx, once the pool is planned)
    pattn_ksc_ = (uint2*)dalloc((size_t)ash_.nkv * kPattnKscRows * sizeof(uint2), false);
    ash_.ksc = pattn_ksc_;
    ash_.ksc_ld = kPattnKscRows;
    pattn_kmu_ = (float*)dalloc((size_t)ash_.nkv * 256 * sizeof(float), false);
    ash_.kmu = pattn_kmu_;
    {  // windowed precomputed K / V of the prefill attention live in the delta-net buffers, which are idle
       // during a full-attention layer: K int8 [nkv][w][256] in dno_, V fp16 [nkv][w][256] in conv_out_
        const size_t kb = (size_t)M * dsh_.nv * 128 * 4, vb = (size_t)M * dn_ch_ * 4;
        int w = (int)std::min(kb / ((size_t)ash_.nkv * 256), vb / ((size_t)ash_.nkv * 512)) / 64 * 64;
        static const int wmax = env_int("QE_PATTN_KVW", 1 << 30);
        w = std::min(w, wmax);
        if (w >= 4096) {
            ash_.kvq = (uint8_t*)dno_;
            ash_.kvh = (uint4*)conv_out_;
            ash_.kvw = w;
        }
    }
    {  // persistent windowed prefill attention (attn_pkp_kernel): two K / V window buffers per kv head and the
       // Q fragments, packed first-fit-decreasing into the delta-net buffers that are idle during a
       // full-attention layer (conv_out_, dno_, dn_qk_); the largest window (multiple of 1024 rows) that fits
        struct Reg { char* p; size_t cap, used; };
        const int nkv = ash_.nkv, qt_max = kChunk / 128;
        const size_t qf_b = (size_t)qt_max * ash_.nq * 8 * 8 * 32 * 16, qs_b = (size_t)qt_max * ash_.nq * 128 * 4;
        static const int wenv = env_int("QE_PATTN_KVW2", 32768);
        for (int w = wenv / 1024 * 1024; w >= 4096; w -= 1024) {
            std::vector<Reg> regs = {{(char*)conv_out_, (size_t)M * dn_ch_ * 4, 0},
                                     {(char*)dno_, (size_t)M * dsh_.nv * 128 * 4, 0},
                                     {(char*)dn_qk_, (size_t)M * 2 * dsh_.nk * 128 * 4, 0}};
            // pieces: (bytes, kind, buffer, kv): kind 0 = V, 1 = K, 2 = Q fragments, 3 = Q scales
            struct Piece { size_t b; int kind, buf, kv; char* at; };
            std::vector<Piece> pcs;
            for (int b = 0; b < 2; b++)
                for (int j = 0; j < nkv; j++) {
                    pcs.push_back({(size_t)w * 512, 0, b, j, nullptr});
                    pcs.push_back({(size_t)w * 256, 1, b, j, nullptr});
                }
            pcs.push_back({qf_b, 2, 0, 0, nullptr});
            pcs.push_back({qs_b, 3, 0, 0, nullptr});
            std::stable_sort(pcs.begin(), pcs.end(), [](const Piece& x, const Piece& y) { return x.b > y.b; });
            bool ok = true;
            for (Piece& pc : pcs) {
                for (Reg& r : regs) {
                    const size_t off = (r.used + 255) / 256 * 256;
                    if (off + pc.b <= r.cap) { pc.at = r.p + off; r.used = off + pc.b; break; }
                }
                ok &= pc.at != nullptr;
            }
            if (!ok) continue;
            pscr_ = PattnScratch{};
            pscr_.w = w;
            for (const Piece& pc : pcs) {
                if (pc.kind == 0) pscr_.vh[pc.buf][pc.kv] = (uint4*)pc.at;
                else if (pc.kind == 1) pscr_.kq[pc.buf][pc.kv] = (uint8_t*)pc.at;
                else if (pc.kind == 2) pscr_.qf = (uint4*)pc.at;
                else pscr_.qsq = (float*)pc.at;
            }
            pscr_.qt_max = qt_max;
            pscr_.ctr = (int*)dalloc(kPkpCtrInts * sizeof(int), false);
            ash_.pscr = &pscr_;
            if (rank == 0) fprintf(stderr, "[pattn] persistent windows: 2 x %d keys per kv head\n", w);
            break;
        }
    }
    xn_ = (bf16*)dalloc((size_t)M * H * 2, false);
    act_ = (bf16*)dalloc((size_t)M * act_w * 2, false);
    h16_ = gemv_h16_on();
    if (h16_) {
        xh_act_ld_ = act_w;
        xh_xn_ = (__half*)dalloc((size_t)kMaxBatchRows * H * 2, false);
        xh_act_ = (__half*)dalloc((size_t)kMaxBatchRows * act_w * 2, false);
        xh_tmp_ = (__half*)dalloc((size_t)kMaxBatchRows * std::max({H, act_w, 2 * H}) * 2, false);
    }
    qbuf_ = (bf16*)dalloc((size_t)M * ash_.nq * 256 * 2, false);
    if (kv4_ && !kv_fp8_) {  // QE_KV_FP8=0 wins: a bf16 cache (no calibrated scales: cleared, and said, at the load)
        kv4_ = false;
        if (rank == 0) printf("QE_KV_BITS=4 needs the FP8 KV scales and QE_KV_FP8=1: %s KV cache instead\n", "bf16");
    }
    if (kv4_ && !((!env_set("QE_ATTN_DEC8") || env_int("QE_ATTN_DEC8", 1)) && env_int("QE_ATTN_DEC8D", 2) == 2)) {
        kv4_ = false;  // (only attn_dec8d reads the 4-bit rows)
        if (rank == 0) printf("QE_KV_BITS=4 needs the attn_dec8d decode kernel (QE_ATTN_DEC8=1, QE_ATTN_DEC8D=2): FP8 KV cache instead\n");
    }
    if (kv4_ && rank == 0)
        printf("KV cache: 4 bits (QE_KV_BITS=4): K and V rotated, groups of 32 with fp16 scales, %d bytes per row; MTP layer fp8\n",
               kKv4Row);
    plan_bytes();  // kv_fp8_ / has_mtp are known now
    alloc_xchg();
    logits_ = (float*)dalloc((size_t)kMaxBatchRows * p_.vocab.size() * 4, false);
    pairs_ = (float*)dalloc(kMaxBatchRows * 2 * 4, false);
    pos8_ = (int*)dalloc(4, false);
    pairs_all_ = (float*)dalloc(ngpu_ * kMaxBatchRows * 2 * 4, false);
    topk_ = (float*)dalloc(kMaxBatchRows * kTopK * 2 * 4, false);
    topk_all_ = (float*)dalloc(ngpu_ * kMaxBatchRows * kTopK * 2 * 4, false);
    pos_mb_ = (int*)dalloc(4, false);
    bout_ = (int*)dalloc(kMaxBatchRows * 4, false);
    bmout_ = (int*)dalloc(kMaxBatchRows * 4, false);
    mtp_in_ = (bf16*)dalloc((size_t)M * 2 * H * 2, false);
    mtp_h_ = (bf16*)dalloc((size_t)M * H * 2, false);
    mtp_resid_ = (float*)dalloc((size_t)M * H * 4, false);
    ctr_.seq = (unsigned*)dalloc(4, false);
    ctr_.done = (unsigned*)dalloc(8, false);
    ctr_.go = (unsigned*)dalloc(4, false);
    ctr_.bar = (unsigned*)dalloc(8, false);
    ctr_.ss = (float*)dalloc(kCommBlocks * kMaxBatchRows * 4, false);
    ctr_.epoch = (unsigned*)dalloc(4, false);
    CUDA_CHECK(cudaMemset(ctr_.epoch, 0, 4));
    if (ngpu_ == 1) {  // [q27-ar1-split] this Worker's own norm words (the epoch restarts with every Worker: review M1)
        ctr_.ar1 = (unsigned long long*)dalloc(kAr1WsBytes, false);
        CUDA_CHECK(cudaMemset(ctr_.ar1, 0, kAr1WsBytes));
    }
    comm_bind_ll_scrub(ctr_, comm_, rank);
    {  // copy-engine AR: device ring of flag values v[i] = i (16-bit sequence numbers, copied by DMA)
        std::vector<unsigned> v(kCeVals);
        for (unsigned i = 0; i < kCeVals; i++) v[i] = i;
        ce_vals_ = (unsigned*)dalloc(kCeVals * sizeof(unsigned), false);
        CUDA_CHECK(cudaMemcpy(ce_vals_, v.data(), kCeVals * sizeof(unsigned), cudaMemcpyHostToDevice));
    }
    ready_ = (unsigned*)dalloc(4096 * 4, false);
    CUDA_CHECK(cudaMemset(ready_, 0, 4096 * 4));
    if (env_set("QE_LL")) use_ll_ = env_int("QE_LL", use_ll_) != 0;
    CUDA_CHECK(cudaMemset(ctr_.bar, 0, 8));
    CUDA_CHECK(cudaMemset(ctr_.seq, 0, 4));
    CUDA_CHECK(cudaMemset(ctr_.done, 0, 8));
    CUDA_CHECK(cudaMemset(ctr_.go, 0, 4));
    CUDA_CHECK(cudaDeviceSynchronize());
}

