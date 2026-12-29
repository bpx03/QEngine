// GLM engine: per-card load. Lines 211-647 of src/glm/glm.cu before the split.
// Holds: Worker::init (weights, slices, caches, streams, graphs of one card).
// A piece of engine.cu, included there inside namespace glm after load_util.cuh; not a standalone header.
void Worker::init(Engine* e, const Plan& pl, int device) {
    E = e;
    p = pl;
    dev = device;
    CUDA_CHECK(cudaSetDevice(dev));
    // issue #44: the collective watchdog's host record, rank and QE_COLL_TIMEOUT_MS budget on this card (before, GLM's
    // waits ran on the compiled-in 20 s with no record: a hang ended as an unrelated cuBLAS / CUDA error, no report)
    qe_wd_init(p.rank, dev);
    CUDA_CHECK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    CUDA_CHECK(cudaStreamCreateWithFlags(&cst, cudaStreamNonBlocking));
    {
        int lo = 0, hi = 0;
        CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&lo, &hi));
        CUDA_CHECK(cudaStreamCreateWithPriority(&ast, cudaStreamNonBlocking, hi));
        CUDA_CHECK(cudaStreamCreateWithPriority(&cms, cudaStreamNonBlocking, hi));
        CUDA_CHECK(cudaStreamCreateWithPriority(&ags, cudaStreamNonBlocking, hi));
        // review r20-L1: [4] 64-bit flags (call | tag << 32), then the block counter
        CUDA_CHECK(cudaMalloc(&agf, 12 * sizeof(unsigned)));
        CUDA_CHECK(cudaMemset(agf, 0, 12 * sizeof(unsigned)));
        agdone = agf + 8;
        CUDA_CHECK(cudaStreamCreateWithPriority(&bst, cudaStreamNonBlocking, lo));
        CUDA_CHECK(cudaEventCreateWithFlags(&ev_bg, cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&ev_sel, cudaEventDisableTiming));
        for (int j = 0; j < 4; j++) CUDA_CHECK(cudaEventCreateWithFlags(&ev_c[j], cudaEventDisableTiming));
        for (int j = 0; j < PNMAX; j++) {
            CUDA_CHECK(cudaEventCreateWithFlags(&ev_pa[j], cudaEventDisableTiming));
            CUDA_CHECK(cudaEventCreateWithFlags(&ev_pm[j], cudaEventDisableTiming));
            CUDA_CHECK(cudaEventCreateWithFlags(&ev_ps[j], cudaEventDisableTiming));
            CUDA_CHECK(cudaEventCreateWithFlags(&ev_oa[j], cudaEventDisableTiming));
            CUDA_CHECK(cudaEventCreateWithFlags(&ev_om[j], cudaEventDisableTiming));
        }
        for (int g = 0; g < 2; g++) {
            CUDA_CHECK(cudaEventCreateWithFlags(&ev_af[g], cudaEventDisableTiming));
            CUDA_CHECK(cudaEventCreateWithFlags(&ev_aj[g], cudaEventDisableTiming));
            for (int j = 0; j < 4; j++) CUDA_CHECK(cudaEventCreateWithFlags(&ev_side[g][j], cudaEventDisableTiming));
        }
        CUDA_CHECK(cudaStreamCreateWithPriority(&pst, cudaStreamNonBlocking, hi));
    }
    CUBLAS_CHECK(cublasCreate(&cb));
    CUBLAS_CHECK(cublasSetStream(cb, st));
    CUBLAS_CHECK(cublasSetMathMode(cb, CUBLAS_DEFAULT_MATH));  // fp32 SGEMM stays fp32 (no TF32)
    kernels_init();
    ctr.seq = dalloc<unsigned>(1);
    ctr.done = dalloc<unsigned>(2);
    ctr.go = dalloc<unsigned>(1);
    ctr.bar = dalloc<unsigned>(2);
    ctr.ss = dalloc<float>(kCommBlocks * kMaxBatchRows);
    ctr.epoch = dalloc<unsigned>(1);
    ctr.ready = dalloc<unsigned>(4096);

    const int nh = p.nh(), ni = p.ne(), nsh = p.ns(), nd = p.d1 - p.d0;
    g_mem = &mem;
    g_tag = "tables / counters";
    sl.set(ni);
    slots_all = dalloc<int>((size_t)(NL + 1) * NE);
    CUDA_CHECK(cudaMemset(slots_all, 0xff, (size_t)(NL + 1) * NE * 4));
    d_seq = dalloc<unsigned>(1);
    d_wflag = dalloc<unsigned>(2 * (NL + 1));
    CUDA_CHECK(cudaMemset(d_wflag, 0xff, 2 * (NL + 1) * 4));
    d_bgdone = dalloc<int>(1);
    CUDA_CHECK(cudaMemset(d_bgdone, 0, 4));
    d_bgneed = dalloc<int>(NL + 1);
    CUDA_CHECK(cudaMemset(d_bgneed, 0, (NL + 1) * 4));
    d_pos = dalloc<int>(1);
    CUDA_CHECK(cudaMalloc(&cbws, 32 << 20));
    mem["cuBLAS workspace"] += 32 << 20;
    CUBLAS_CHECK(cublasSetWorkspace(cb, cbws, 32 << 20));
    // round 20: owner work of the row-owner prefill on its own stream / cuBLAS handle (next to st's attention); review r21
    // L1: only with the opt-in owner mode (its 32 MB workspace and handle cost expert slots otherwise)
    if (E->pf_own && p.ngpu > 1) {
        int lo_ = 0, hi_ = 0;
        CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&lo_, &hi_));
        CUDA_CHECK(cudaStreamCreateWithPriority(&ost, cudaStreamNonBlocking, hi_));
        CUBLAS_CHECK(cublasCreate(&cbo));
        CUBLAS_CHECK(cublasSetStream(cbo, ost));
        CUBLAS_CHECK(cublasSetMathMode(cbo, CUBLAS_DEFAULT_MATH));
        CUDA_CHECK(cudaMalloc(&cbows, 32 << 20));
        mem["cuBLAS workspace"] += 32 << 20;  // review r20b-L4: the owner handle's workspace in the VRAM report too
        CUBLAS_CHECK(cublasSetWorkspace(cbo, cbows, 32 << 20));
        for (int j = 0; j < PNMAX; j++) CUDA_CHECK(cudaEventCreateWithFlags(&ev_of[j], cudaEventDisableTiming));
    }
    d_nj = dalloc<int>(4);
    d_posb = dalloc<int>(1);
    d_am2 = dalloc<int>(4 * MR);
    d_mse = dalloc<float>(MR);
    bnd_scr = dalloc<float>((size_t)8 * 128 * 36 + 8 * 36 + 64);
    bnd_bar = dalloc<unsigned>(2);
    CUDA_CHECK(cudaMemset(bnd_bar, 0, 8));
    d_am = dalloc<int>(2 * 256);
    d_pids = dalloc<int>(MR * TOPK);
    d_pw = dalloc<float>(MR * TOPK);
    pred_part = dalloc<float>((size_t)8 * MR * NE + 64);  // RKS (kernels.cu) K-slices  // next-layer prediction router on the side stream
    pred_lg = dalloc<float>((size_t)MR * NE + 64);
    // [dead-flags-glm] the late-prediction buffers of GLM_PF_LATE (removed) stay reserved (unused, same sizes and
    // order), so the bump layout and the expert-cache slot count stay as before
    (void)dalloc<float>((size_t)MR * MIXS);
    (void)dalloc<float>((size_t)MR * 4);
    (void)dalloc<float>((size_t)MR * 16);
    (void)dalloc<float>((size_t)MR * H);
    (void)dalloc<bf16>((size_t)MR * H);
    (void)dalloc<float>((size_t)MR * TOPK);
    (void)dalloc<int>((size_t)MR * TOPK);
    {   // [glm-steer] both sequences' selections off; the loaded vectors (qe_create / glm_create read them before the load)
        // (nothing without vectors: the allocations stay those of master; review L5)
        if (!E->sv.empty()) {
            d_stsel = dalloc<int>(16);
            const int off[16] = {-1, 0, 0, -1, 0, 0, 0, 0, -1, 0, 0, -1, 0, 0, 0, 0};
            CUDA_CHECK(cudaMemcpy(d_stsel, off, sizeof off, cudaMemcpyHostToDevice));
            const std::vector<float> w = qsteer::steer_pack(E->sv);
            d_stw = dalloc<float>(w.size());
            CUDA_CHECK(cudaMemcpy(d_stw, w.data(), w.size() * 4, cudaMemcpyHostToDevice));
        }
    }
    mla_scr = dalloc<float>(mla_split_scratch(p.nh(), MR) + 64);
    if (env_int("GLM_MLA_UBF", 1)) wu32 = dalloc<float>((size_t)p.nh() * (DN + DV) * KVLR + 64);  // prefill: fp32 wuk / wuv of one layer
    L.resize(E->mtp ? MTP_L + 1 : E->nl);
    std::vector<int> lays;
    for (int l = 0; l < E->nl; l++) lays.push_back(l);
    if (E->mtp) lays.push_back(MTP_L);
    for (int l : lays) {
        Layer& Y = L[l];
        const std::string b = P + "layers." + std::to_string(l) + ".";
        Y.mla = is_mla(l);
        Y.dense = is_dense(l);
        const char* blk[2] = {"attn", "ffn"};
        g_tag = l == MTP_L ? "MTP layer (non-expert)" : "mHC + norms";
        for (int k = 0; k < 2 && l != MTP_L; k++) {
            Y.hc_fn[k] = up_f32(b + "hc_" + blk[k] + "_fn");
            Y.hc_base[k] = up_f32(b + "hc_" + blk[k] + "_base");
            Y.hc_scale[k] = up_f32(b + "hc_" + blk[k] + "_scale");
        }
        Y.in_ln = up_f32(b + "input_layernorm.weight");
        Y.post_ln = up_f32(b + "post_attention_layernorm.weight");
        const std::string a = b + "self_attn.";
        if (l != MTP_L) g_tag = Y.mla ? "MLA weights" : "KDA weights";
        if (!Y.mla) {
            const int HK = nh * KD;
            const int rows = (3 * HK + 2 * KD + nh + 63) / 64 * 64;  // padded: aligned GEMM output rows
            // round 9: GPTQ INT4 KDA projections when the checkpoint carries the codes (GLM_KDA_INT4=0: INT8 of the BF16)
            const bool k4 = g_st->has(a + "q_proj.qcodes") && env_int("GLM_KDA_INT4", 1) != 0;
            if (k4) {
                Y.kw_in = load4({{a + "q_proj.", p.h0 * KD, p.h1 * KD}, {a + "k_proj.", p.h0 * KD, p.h1 * KD},
                                 {a + "v_proj.", p.h0 * KD, p.h1 * KD}, {a + "f_a_proj.", 0, KD}, {a + "g_a_proj.", 0, KD},
                                 {a + "b_proj.", p.h0, p.h1}}, rows, 0, H);
            } else {
            bf16* kwt = dalloc<bf16>((size_t)rows * H);
            cp_rows(kwt, a + "q_proj.weight", p.h0 * KD, p.h1 * KD);
            cp_rows(kwt + (size_t)HK * H, a + "k_proj.weight", p.h0 * KD, p.h1 * KD);
            cp_rows(kwt + (size_t)2 * HK * H, a + "v_proj.weight", p.h0 * KD, p.h1 * KD);
            cp_rows(kwt + (size_t)3 * HK * H, a + "f_a_proj.weight", 0, KD);
            cp_rows(kwt + (size_t)(3 * HK + KD) * H, a + "g_a_proj.weight", 0, KD);
            cp_rows(kwt + (size_t)(3 * HK + 2 * KD) * H, a + "b_proj.weight", p.h0, p.h1);
            Y.kw_in = to8(kwt, rows, H, env_int("GLM_KDA_W4F", 0) != 0);
            }
            {   // f_b / g_b stored transposed [128][nh 128]: coalesced inline GEMVs at decode, OP_N sgemm in prefill
                float* fb = up_rows_f32(a + "f_b_proj.weight", p.h0 * KD, p.h1 * KD);
                float* gb = up_rows_f32(a + "g_b_proj.weight", p.h0 * KD, p.h1 * KD);
                Y.kf_b = dalloc<float>((size_t)nh * KD * KD);
                Y.kg_b = dalloc<float>((size_t)nh * KD * KD);
                transpose(fb, Y.kf_b, nh * KD, KD, 0);
                transpose(gb, Y.kg_b, nh * KD, KD, 0);
                CUDA_CHECK(cudaDeviceSynchronize());
                CUDA_CHECK(cudaFree(fb));
                CUDA_CHECK(cudaFree(gb));
                mem_add(-2.0 * nh * KD * KD * 4);
            }
            {
                std::vector<float> cw;
                for (const char* x : {"q", "k", "v"}) {
                    std::vector<float> c = host_f32(a + x + "_conv1d.weight");  // [8192][1][4]
                    cw.insert(cw.end(), c.begin() + (size_t)p.h0 * KD * CONV, c.begin() + (size_t)p.h1 * KD * CONV);
                }
                Y.kconv = up_f32(cw);
            }
            Y.kA = up_rows_f32(a + "A_log", p.h0, p.h1);
            Y.kdt = up_rows_f32(a + "dt_bias", p.h0 * KD, p.h1 * KD);
            Y.ko_norm = up_f32(a + "o_norm.weight");
            Y.ko = k4 ? load4({{a + "o_proj.", 0, H}}, H, p.h0 * KD, p.h1 * KD)
                      : to8(up_cols(a + "o_proj.weight", p.h0 * KD, p.h1 * KD), H, HK, env_int("GLM_KDA_W4F", 0) != 0);
            g_tag = "KDA state + verify snapshots";
            Y.S = dalloc<float>((size_t)nh * KD * KD);
            Y.snap = dalloc<float>((size_t)MR * nh * KD * KD);
            Y.conv_rows = dalloc<float>((size_t)MR * 3 * HK);
            Y.conv_hist = dalloc<float>((size_t)3 * 3 * HK);
        } else {
            bf16* mwt = dalloc<bf16>((size_t)MLA_IN * H);
            size_t o = 0;
            cp_rows(mwt, a + "q_a_proj.weight", 0, QLR); o += QLR;
            cp_rows(mwt + o * H, a + "kv_a_proj_with_mqa.weight", 0, KVLR); o += KVLR;
            cp_rows(mwt + o * H, a + "indexer.wk.weight", 0, ID); o += ID;
            cp_rows(mwt + o * H, a + "indexer.weights_proj.weight", 0, IH); o += IH;
            cp_rows(mwt + o * H, a + "indexer.index_kpool_compress_gate", 0, ID);
            Y.mw_in = to8(mwt, MLA_IN, H);
            Y.q_a_ln = up_f32(a + "q_a_layernorm.weight");
            Y.kv_a_ln = up_f32(a + "kv_a_layernorm.weight");
            Y.ik_w = up_f32(a + "indexer.k_norm.weight");
            Y.ik_b = up_f32(a + "indexer.k_norm.bias");
            Y.ape = up_f32(a + "indexer.index_kpool_compress_ape");
            bf16* mqt = dalloc<bf16>((size_t)(nh * DN + IH * ID) * QLR);
            cp_rows(mqt, a + "q_b_proj.weight", p.h0 * DN, p.h1 * DN);
            cp_rows(mqt + (size_t)nh * DN * QLR, a + "indexer.wq_b.weight", 0, IH * ID);
            Y.mw_q = to8(mqt, nh * DN + IH * ID, QLR);
            {
                std::vector<float> kvb = host_f32(a + "kv_b_proj.weight");  // [64 * 512][512]
                std::vector<float> uk((size_t)nh * DN * KVLR), uv((size_t)nh * DV * KVLR);
                for (int hh = 0; hh < nh; hh++) {
                    const float* src = kvb.data() + (size_t)(p.h0 + hh) * (DN + DV) * KVLR;
                    memcpy(uk.data() + (size_t)hh * DN * KVLR, src, (size_t)DN * KVLR * 4);
                    memcpy(uv.data() + (size_t)hh * DV * KVLR, src + (size_t)DN * KVLR, (size_t)DV * KVLR * 4);
                }
                if (!env_int("GLM_MLA_UBF", 1)) {
                    Y.wuk = up_f32(uk);
                    Y.wuv = up_f32(uv);
                } else {  // round 8: bf16 only (exact: kv_b_proj is BF16 in the checkpoint); prefill widens per layer
                    auto upb = [](const std::vector<float>& v) {
                        std::vector<bf16> b(v.size());
                        for (size_t i = 0; i < v.size(); i++) b[i] = __float2bfloat16(v[i]);
                        bf16* d = dalloc<bf16>(b.size());
                        CUDA_CHECK(cudaMemcpy(d, b.data(), b.size() * 2, cudaMemcpyHostToDevice));
                        return d;
                    };
                    Y.wuk_b = upb(uk);
                    Y.wuv_b = upb(uv);
                }
            }
            Y.mo = to8(up_cols(a + "o_proj.weight", p.h0 * DV, p.h1 * DV), H, nh * DV);
            const size_t C = E->ctx;
            g_tag = "MLA cache (latent, ring, pools)";
            if (!E->mla_pos) {  // round 26: else position-major in the slab (Engine::load, after the slot count)
                Y.kc = (bf16*)dalloc<char>(C * E->kvf.lat_b);
                Y.pk = (float*)dalloc<char>((C / POOL + 1) * E->kvf.key_b);
            }
            Y.ki = dalloc<float>((size_t)E->kring * ID);
            Y.gsc = dalloc<float>((size_t)E->kring * ID);
        }
        const std::string m = b + "mlp.";
        if (l != MTP_L) g_tag = Y.dense ? "dense MLP (layers 0-2)" : "router + shared expert";
        if (Y.dense) {
            bf16* dt_ = dalloc<bf16>((size_t)2 * nd * H);
            cp_rows(dt_, m + "gate_proj.weight", p.d0, p.d1);
            cp_rows(dt_ + (size_t)nd * H, m + "up_proj.weight", p.d0, p.d1);
            Y.dw_gu = to8(dt_, 2 * nd, H);
            Y.dw_d = to8(up_cols(m + "down_proj.weight", p.d0, p.d1), H, nd);
        } else {
            Y.router = up_f32(m + "gate.weight");
            Y.rbias = up_f32(m + "gate.e_score_correction_bias");
            bf16* st_ = dalloc<bf16>((size_t)2 * nsh * H);
            cp_rows(st_, m + "shared_experts.gate_proj.weight", p.s0, p.s1);
            cp_rows(st_ + (size_t)nsh * H, m + "shared_experts.up_proj.weight", p.s0, p.s1);
            Y.sw_gu = to8(st_, 2 * nsh, H);
            Y.sw_d = to8(up_cols(m + "shared_experts.down_proj.weight", p.s0, p.s1), H, nsh);
            Y.slot = slots_all + (size_t)l * NE;
        }
    }
    g_tag = "lm_head + final norm";
    final_norm = up_f32(P + "norm.weight");
    {   // commit tables of the KDA layers
        std::vector<float*> a, b, c_, d;
        for (auto& Y : L)
            if (Y.S) { a.push_back(Y.S); b.push_back(Y.snap); c_.push_back(Y.conv_hist); d.push_back(Y.conv_rows); }
        nkda = (int)a.size();
        auto up = [&](std::vector<float*>& v) {
            float** p_ = dalloc<float*>(v.size() + 1);
            CUDA_CHECK(cudaMemcpy(p_, v.data(), v.size() * sizeof(float*), cudaMemcpyHostToDevice));
            return p_;
        };
        d_kS = up(a); d_ksnap = up(b); d_khist = up(c_); d_krows = up(d);
    }
    g_tag = "tables / counters";
    d_acc = dalloc<int>(2);  // [0] accepted rows, [1] pending KDA snapshot (round 11)
    CUDA_CHECK(cudaMemset(d_acc, 0, 8));
    hfin = dalloc<float>((size_t)MR * H);
    g_tag = "MTP layer (non-expert)";
    if (E->mtp) {
        const std::string b = P + "layers." + std::to_string(MTP_L) + ".";
        bf16* t = dalloc<bf16>((size_t)H * 2 * H);
        cp_rows(t, b + "eh_proj.weight", 0, H);
        mw.eh = to8(t, H, 2 * H);
        mw.enorm = up_f32(b + "enorm.weight");
        mw.hnorm = up_f32(b + "hnorm.weight");
        mw.head_norm = up_f32(b + "shared_head.norm.weight");
        CUDA_CHECK(cudaMalloc(&mtp_slab, (size_t)NE * sl.bytes));
        mem["MTP experts (resident)"] += (double)NE * sl.bytes;
        std::vector<int> id(NE);
        for (int e = 0; e < NE; e++) id[e] = e;
        CUDA_CHECK(cudaMemcpy(slots_all + (size_t)MTP_L * NE, id.data(), NE * 4, cudaMemcpyHostToDevice));
        mx_ = dalloc<float>((size_t)MR * H);
        mh = dalloc<float>((size_t)MR * H);
        mhn = dalloc<float>((size_t)MR * H);
        xcat = dalloc<bf16>((size_t)MR * 2 * H);
        d_mtok = dalloc<int>(MR);
        d_mpos = dalloc<int>(1);
        d_mseq = dalloc<unsigned>(1);
        d_chres = dalloc<int>(64);  // round 19 device chain
        CUDA_CHECK(cudaMemset(d_chres, 0, 64 * 4));
        d_chpos = dalloc<int>(MR);
        for (auto& c : chs) CUDA_CHECK(cudaStreamCreateWithFlags(&c, cudaStreamNonBlocking));
        mtp_cnt = dalloc<unsigned long long>(NE);
    }
    {
        // lm_head in row blocks (bf16 temp of one block at a time)
        const int nv = p.v1 - p.v0;
        lm.N = nv; lm.K = H;
        lm.q = dalloc<int8_t>((size_t)nv * H);
        lm.s = dalloc<float>((size_t)nv * (H / 128));
        bf16* t = dalloc<bf16>((size_t)8192 * H);
        for (int r0 = 0; r0 < nv; r0 += 8192) {
            const int r1 = std::min(nv, r0 + 8192);
            cp_rows(t, "lm_head.weight", p.v0 + r0, p.v0 + r1);
            quant8(t, r1 - r0, H, lm.q + (size_t)r0 * H, lm.s + (size_t)r0 * (H / 128), 0);
            CUDA_CHECK(cudaDeviceSynchronize());
        }
        CUDA_CHECK(cudaFree(t));
        mem_add(-(double)((size_t)8192 * H * sizeof(bf16) + 16));  // review r21b-L5: the temp leaves the VRAM report too
    }
    if (env_int("GLM_MTP_Q4", 0) && E->mtp) {
        CHECK(env_int("GLM_W8A8", 1) != 0, "GLM_MTP_Q4=1 needs the W8A8 path (GLM_W8A8=1)");  // r12 (review C7)  // round 11: draft-only INT4 copies (lm_head slice + MTP eh); verify untouched;
        // opt-in (manager decision): MTP -0.2..0.3 ms, acceptance up on 6 of 7 prompts, flashh 2.25 -> 2.07 tok/step
        auto conv = [&](W8& a) {
            W8 b; b.N = a.N; b.K = a.K;
            b.q4 = dalloc<uint8_t>((size_t)a.N * a.K / 2);
            b.s = dalloc<float>((size_t)a.N * (a.K / 128));
            int8_to4(a.q, a.s, a.N, a.K, b.q4, b.s, 0);
            CUDA_CHECK(cudaDeviceSynchronize());
            return b;
        };
        if (draft_vocab_path() == "0") lm4 = conv(lm);  // r12 (review C7): unused when the draft vocabulary head (GLM_DRAFT_VOCAB) is on
        if (mw.eh.q) {  // replaced in place: the INT4 eh also feeds the MTP prefill (MTP KV rows of the prompt; draft-only)
            W8 e4 = conv(mw.eh);
            CUDA_CHECK(cudaFree(mw.eh.q)); CUDA_CHECK(cudaFree(mw.eh.s));
            mem_add(-(double)((size_t)mw.eh.N * mw.eh.K + (size_t)mw.eh.N * (mw.eh.K / 128) * 4));
            mw.eh = e4;
        }
    }
    {   // draft-only vocabulary for the MTP head (GLM_DRAFT_VOCAB = file of sorted int32 token ids, "0" = full vocab):
        // the drafter's argmax over a frequent-token subset reads ~1/3 of the lm_head; verify still uses the full head
        // opt-in: flashh acceptance 2.10 -> 1.90 tok/step with the 49K list (narrative / code unchanged), MTP -0.1..0.2 ms
        const std::string path = E->mtp ? draft_vocab_path() : std::string("0");  // review r21b L3: no MTP, no draft head
        if (E->mtp && path == "0" && !env_str("GLM_DRAFT_VOCAB") && p.rank == 0)
            fprintf(stderr, "[glm] warning: MTP draft vocabulary list not found (%s); the drafts read the full head\n",
                    glm_data_file("draft_vocab_49k.i32").c_str());
        FILE* f = path == "0" ? nullptr : fopen(path.c_str(), "rb");
        if (f) {
            std::vector<int> all, ids;
            int v;
            while (fread(&v, 4, 1, f) == 1)
                if (v >= 0 && v < VOCAB) all.push_back(v);  // review r21b L2: ids inside the vocabulary, each once
            fclose(f);
            std::sort(all.begin(), all.end());
            all.erase(std::unique(all.begin(), all.end()), all.end());
            // round 21 [glm-r21-dvbal] (GLM_DRAFT_BAL, default 1): the list round-robin over the cards (each reads ~1/3 of
            // it; the old split by vocabulary range put 42.9K of 51.6K frequent rows on card 0); rows of other cards'
            // vocabulary ranges come from the checkpoint, quantized as the lm_head (quant8 per row: identical rows)
            const bool bal = env_int("GLM_DRAFT_BAL", 1) != 0;
            for (size_t i = 0; i < all.size(); i++)
                if (bal ? (int)(i % p.ngpu) == p.rank : (all[i] >= p.v0 && all[i] < p.v1)) ids.push_back(all[i]);
            const int nd = (int)ids.size();
            h_dmap = ids;
            d_dmap = dalloc<int>(nd);
            CUDA_CHECK(cudaMemcpy(d_dmap, ids.data(), (size_t)nd * 4, cudaMemcpyHostToDevice));
            lm_d.N = nd; lm_d.K = H;
            lm_d.q = dalloc<int8_t>((size_t)nd * H);
            lm_d.s = dalloc<float>((size_t)nd * (H / 128));
            if (bal) {
                const int B = 2048;
                bf16* t = dalloc<bf16>((size_t)B * H);
                for (int r0 = 0; r0 < nd; r0 += B) {
                    const int r1 = std::min(nd, r0 + B);
                    for (int r = r0; r < r1; r++) cp_rows(t + (size_t)(r - r0) * H, "lm_head.weight", ids[r], ids[r] + 1);
                    quant8(t, r1 - r0, H, lm_d.q + (size_t)r0 * H, lm_d.s + (size_t)r0 * (H / 128), 0);
                    CUDA_CHECK(cudaDeviceSynchronize());
                }
                CUDA_CHECK(cudaFree(t));
                mem_add(-(double)((size_t)B * H * sizeof(bf16) + 16));  // review r21b-L5
            } else {
                std::vector<int> loc(nd);
                for (int i = 0; i < nd; i++) loc[i] = ids[i] - p.v0;
                int* d_loc = dalloc<int>(nd);
                CUDA_CHECK(cudaMemcpy(d_loc, loc.data(), (size_t)nd * 4, cudaMemcpyHostToDevice));
                gather_rows8(lm.q, lm.s, d_loc, nd, H, lm_d.q, lm_d.s);
                CUDA_CHECK(cudaDeviceSynchronize());
                CUDA_CHECK(cudaFree(d_loc));
                mem_add(-(double)((size_t)nd * 4 + 16));
            }
            fprintf(stderr, "[glm] MTP draft vocabulary %s: %d rows on card %d%s\n", path.c_str(), nd, dev, bal ? " (balanced)" : "");
        }
    }
    sl.set(ni);
    // pinned host mirrors (largest chunk), prefill staging and the DMA landing ring (persistent: seeding uses stage[0])
    const int rows = E->chunk;
    CUDA_CHECK(cudaMallocHost(&h_rall, (size_t)rows * TOPK * 4));
    CUDA_CHECK(cudaMallocHost(&h_wall, (size_t)rows * TOPK * 4));
    CUDA_CHECK(cudaMallocHost(&h_ids, (size_t)rows * TOPK * 4));
    CUDA_CHECK(cudaMallocHost(&h_w, (size_t)rows * TOPK * 4));
    CUDA_CHECK(cudaMallocHost(&h_jobs, 2 * JR * TOPK * sizeof(XJob)));
    CUDA_CHECK(cudaMallocHost(&h_gujobs, NE * sizeof(GuJob)));
    g_tag = "prefill staging + dequant";
    for (int b = 0; b < 3; b++) stage[b] = (char*)dalloc<char>(sl.bytes);
    for (int j = 0; j < NLAND; j++) {
        land[j] = (char*)dalloc<char>(sl.bytes);
        CUDA_CHECK(cudaEventCreateWithFlags(&ev_land[j], cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&ev_lfree[j], cudaEventDisableTiming));
    }
    CUDA_CHECK(cudaStreamCreateWithFlags(&dmst, cudaStreamNonBlocking));
    CUDA_CHECK(cudaStreamCreateWithFlags(&gst, cudaStreamNonBlocking));
    {   // r12 (prefill review F11): the KDA recurrence of part i at high priority next to part i + 1's GEMMs (its 88
        // CTAs queued behind GEMM CTAs at default priority); GLM_PF_KRHI=0: on gst as before
        int lo_ = 0, hi_ = 0;
        CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&lo_, &hi_));
        if (env_int("GLM_PF_KRHI", 1)) CUDA_CHECK(cudaStreamCreateWithPriority(&krst, cudaStreamNonBlocking, hi_));
        else krst = gst;
    }
    CUDA_CHECK(cudaEventCreateWithFlags(&ev_ids, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&ev_srs, cudaEventDisableTiming));
    for (int j = 0; j < 2; j++) {
        CUDA_CHECK(cudaEventCreateWithFlags(&ev_ka[j], cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&ev_kb[j], cudaEventDisableTiming));
    }
    for (int j = 0; j < 256; j++) {
        CUDA_CHECK(cudaEventCreateWithFlags(&ev_sr[j], cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&ev_sf[j], cudaEventDisableTiming));
    }
    for (int b = 0; b < 2; b++) {
        CUDA_CHECK(cudaEventCreateWithFlags(&ev_deq[b], cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&ev_use[b], cudaEventDisableTiming));
    }
    CUDA_CHECK(cudaDeviceSynchronize());
}

