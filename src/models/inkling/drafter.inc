// Inkling engine: DSpark drafter (host side). Lines 6750-7371 of src/inkling/ink.cu before the split.
// Holds: gemm_b, dr_load, dr_blk_bytes, batch_row_bytes, dr_alloc, set_stop, dr_ctx, drs_next, gemm_bx, drs_mlp, drs_begin, drs_screen, drs_mkl and more (each top-level name is in the piece).
// A piece of engine.cu, included there inside struct Engine::Impl (namespace ink) after memory.inc; not a standalone header.
    // ---------------------------------------------------------------- DSpark drafter ([ink-dspark-fwd])
    void gemm_b(const bf16* W, int N, int K, const bf16* X, int T, float* Y, int ldy, float beta) {
        const float al = 1.f;
        CB(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, N, T, K, &al, W, CUDA_R_16BF, K, X, CUDA_R_16BF, K, &beta, Y,
                        CUDA_R_32F, ldy, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
    }
    void dr_load() {
        const std::string dfile = drafter_file(o.model_dir);
        fprintf(stderr, "[ink] drafter file %s (%s stop policy)\n", dfile.c_str(), drafter_qe(dfile) ? "trained" : "official");
        df.open(dfile);
        k_rope_init<<<1, 64>>>();   // [ink-dr-rope]
        const size_t b0 = dev_bytes;
        auto R = [&](const std::string& k, std::vector<long long> sh) -> const Tens& { return df.get(k, "BF16", sh); };
        auto cat = [&](std::vector<const Tens*> ts) {
            size_t n = 0;
            for (auto t : ts) n += t->n;
            std::vector<uint8_t> h(n);
            size_t o2 = 0;
            for (auto t : ts) {
                memcpy(h.data() + o2, t->p, t->n);
                o2 += t->n;
            }
            return upraw2<bf16>(h.data(), n);
        };
        for (int i = 0; i < 3; i++) {
            const std::string p = "layers." + std::to_string(i) + ".";
            DLayer& d = DL[i];
            d.dn = upraw<bf16>(R(p + "dflare_norm.weight", {H}));
            d.iln = upraw<bf16>(R(p + "input_layernorm.weight", {H}));
            d.pln = upraw<bf16>(R(p + "post_attention_layernorm.weight", {H}));
            d.qn = upraw<bf16>(R(p + "self_attn.q_norm.weight", {HD}));
            d.kn = upraw<bf16>(R(p + "self_attn.k_norm.weight", {HD}));
            d.knc = upraw<bf16>(R(p + "self_attn.k_norm_ctx.weight", {HD}));
            {   // [ink-dr-g15] q | k | v and gate | up in G15 (same bits, fragment order) for the tensor-core GEMV
                auto host = [&](std::vector<const Tens*> ts) {
                    size_t n = 0;
                    for (auto t : ts) n += t->n;
                    std::vector<uint16_t> h(n / 2);
                    size_t o2 = 0;
                    for (auto t : ts) {
                        memcpy((uint8_t*)h.data() + o2, t->p, t->n);
                        o2 += t->n;
                    }
                    return h;
                };
                const auto hq = host({&R(p + "self_attn.q_proj.weight", {QD, H}), &R(p + "self_attn.k_proj.weight", {KVD, H}),
                                      &R(p + "self_attn.v_proj.weight", {KVD, H})});
                const bool asl = tps && sh.N > 1 && das_on && !getenv("INK_DR_BF16");   // [ink-tp-dra] the rank's heads only
                if (!asl) d.Wqkv12 = up12(hq.data(), DQKV, H, true);
                else {   // q rows of heads [q0, q1), then k rows and v rows of KV heads [kv0, kv1)
                    const int nq = sh.nq(), nk = sh.nkv();
                    std::vector<uint16_t> hr((size_t)(nq + 2 * nk) * HD * H);
                    memcpy(hr.data(), hq.data() + (size_t)sh.q0 * HD * H, (size_t)nq * HD * H * 2);
                    memcpy(hr.data() + (size_t)nq * HD * H, hq.data() + ((size_t)QD + sh.kv0 * HD) * H, (size_t)nk * HD * H * 2);
                    memcpy(hr.data() + (size_t)(nq + nk) * HD * H, hq.data() + ((size_t)QD + KVD + sh.kv0 * HD) * H, (size_t)nk * HD * H * 2);
                    d.Wqkv12r = up12(hr.data(), (nq + 2 * nk) * HD, H, true);
                    const Tens& wo = R(p + "self_attn.o_proj.weight", {H, QD});
                    std::vector<uint16_t> ho((size_t)H * nq * HD);
                    for (int r = 0; r < H; r++) memcpy(ho.data() + (size_t)r * nq * HD, (const uint16_t*)wo.p + (size_t)r * QD + sh.q0 * HD, (size_t)nq * HD * 2);
                    d.Wor = upraw2<bf16>(ho.data(), ho.size() * 2);
                }
                const auto hg = host({&R(p + "mlp.gate_proj.weight", {DFF, H}), &R(p + "mlp.up_proj.weight", {DFF, H})});
                const bool msl = tps && sh.N > 1 && dms_on && !getenv("INK_DR_BF16");   // [ink-tp-drv2b] review5 M3: the slices only
                if (!msl) d.Wgu12 = up12(hg.data(), 2 * DFF, H, true);
                if (msl) {   // [ink-tp-drv2b] the rank's MLP columns (16-aligned ranges)
                    d.f0 = (int)((long long)(DFF / 16) * sh.rank / sh.N) * 16;
                    d.nf = (int)((long long)(DFF / 16) * (sh.rank + 1) / sh.N) * 16 - d.f0;
                    std::vector<uint16_t> hr((size_t)2 * d.nf * H);
                    memcpy(hr.data(), hg.data() + (size_t)d.f0 * H, (size_t)d.nf * H * 2);
                    memcpy(hr.data() + (size_t)d.nf * H, hg.data() + (size_t)(DFF + d.f0) * H, (size_t)d.nf * H * 2);
                    d.Wgu12r = up12(hr.data(), 2 * d.nf, H, true);
                    const Tens& wd = R(p + "mlp.down_proj.weight", {H, DFF});
                    std::vector<uint16_t> hd((size_t)H * d.nf);
                    for (int r = 0; r < H; r++) memcpy(hd.data() + (size_t)r * d.nf, (const uint16_t*)wd.p + (size_t)r * DFF + d.f0, (size_t)d.nf * 2);
                    d.Wdr = upraw2<bf16>(hd.data(), hd.size() * 2);
                }
            }
            const bool keepbf = getenv("INK_DR_BF16") != nullptr;
            d.Wqkv = keepbf ? cat({&R(p + "self_attn.q_proj.weight", {QD, H}), &R(p + "self_attn.k_proj.weight", {KVD, H}),
                                   &R(p + "self_attn.v_proj.weight", {KVD, H})})
                            : nullptr;
            d.Wkvc = cat({&R(p + "self_attn.k_proj_ctx.weight", {KVD, H}), &R(p + "self_attn.v_proj_ctx.weight", {KVD, H})});
            if (!d.Wor) d.Wo = upraw<bf16>(R(p + "self_attn.o_proj.weight", {H, QD}));   // [ink-tp-dra] split ranks: their columns only
            d.Wgu = keepbf ? cat({&R(p + "mlp.gate_proj.weight", {DFF, H}), &R(p + "mlp.up_proj.weight", {DFF, H})}) : nullptr;
            if (!d.Wdr) d.Wd = upraw<bf16>(R(p + "mlp.down_proj.weight", {H, DFF}));   // review5 M3: split ranks hold their columns only
        }
        d_mnorm = upraw<bf16>(R("markov_head.dflare_norm.weight", {H}));
        d_mask = upraw<bf16>(R("mask_embed", {H}));
        d_norm = upraw<bf16>(R("norm.weight", {H}));
        d_W1 = upraw<bf16>(R("markov_head.markov_w1.weight", {VPAD, MR}));
        d_Pb = upraw<bf16>(R("markov_head.rnn_proj.bias", {3 * MR}));
        {   // rnn_proj [768][5120] columns = [s 256 | e 256 | h 2304 | f 2304] -> three matrices
            const Tens& t = R("markov_head.rnn_proj.weight", {3 * MR, 2 * MR + 2 * H});
            const uint16_t* w = (const uint16_t*)t.p;
            const int K = 2 * MR + 2 * H;
            std::vector<uint16_t> a((size_t)3 * MR * 2 * MR), b((size_t)3 * MR * H), c((size_t)3 * MR * H);
            for (int r = 0; r < 3 * MR; r++) {
                memcpy(a.data() + (size_t)r * 2 * MR, w + (size_t)r * K, 2 * MR * 2);
                memcpy(b.data() + (size_t)r * H, w + (size_t)r * K + 2 * MR, H * 2);
                memcpy(c.data() + (size_t)r * H, w + (size_t)r * K + 2 * MR + H, H * 2);
            }
            d_Pse = upraw2<bf16>(a.data(), a.size() * 2);
            d_Ph = upraw2<bf16>(b.data(), b.size() * 2);
            d_Pf = upraw2<bf16>(c.data(), c.size() * 2);
        }
        {   // fuse weights: softmax over the taps per row
            const Tens& t = R("fuse_weight", {4, 4});
            for (int i = 0; i < 4; i++) {
                float v[4], m = -1e30f, sum = 0.f;
                for (int j = 0; j < 4; j++) m = std::max(m, v[j] = bf2f(((const uint16_t*)t.p)[i * 4 + j]));
                for (int j = 0; j < 4; j++) sum += (v[j] = expf(v[j] - m));
                for (int j = 0; j < 4; j++) d_fw[i * 4 + j] = v[j] / sum;
            }
        }
        {   // UO = U W_out [V][MR] (fp16), uOb = U b_out [V]
            const Tens& Ow = R("markov_head.hidden_out.weight", {H, MR});
            const Tens& Ob = R("markov_head.hidden_out.bias", {H});
            bf16* ow = upraw2<bf16>(Ow.p, Ow.n);
            bf16* ob = upraw2<bf16>(Ob.p, Ob.n);
            dr_exact = getenv("INK_DR_EXACT") && atoi(getenv("INK_DR_EXACT"));   // exact U h + fp16 UO (acceptance reference)
            ICHECK(!dr_exact || !tps, "TP: INK_DR_EXACT (the exact drafter head needs the whole vocabulary)");
            if (dr_exact) d_UO = (__half*)dmalloc((size_t)V * MR * 2, &dev_bytes);
            d_UO8 = (int8_t*)dmalloc((size_t)V * MR, &dev_bytes);
            d_us = (float*)dmalloc((size_t)V * 4, &dev_bytes);
            d_uOb = (float*)dmalloc((size_t)V * 4, &dev_bytes);
            const Tens& ue = f.get("model.llm.unembed.weight", "BF16", {VPAD, H});
            const int CK = 16384;
            bf16* uc = nullptr;
            float* yc = nullptr;
            CU(cudaMalloc(&uc, (size_t)CK * H * 2));
            CU(cudaMalloc(&yc, (size_t)CK * MR * 4));
            float mx = 0.f;
            for (int r0 = 0; r0 < V; r0 += CK) {
                const int n = std::min(CK, V - r0);
                CU(cudaMemcpy(uc, ue.p + (size_t)r0 * H * 2, (size_t)n * H * 2, cudaMemcpyHostToDevice));
                const float al = 1.f, be = 0.f;
                CB(cublasGemmEx(blas, CUBLAS_OP_N, CUBLAS_OP_N, MR, n, H, &al, ow, CUDA_R_16BF, MR, uc, CUDA_R_16BF, H, &be, yc,
                                CUDA_R_32F, MR, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
                CB(cublasGemmEx(blas, CUBLAS_OP_N, CUBLAS_OP_N, 1, n, H, &al, ob, CUDA_R_16BF, 1, uc, CUDA_R_16BF, H, &be,
                                d_uOb + r0, CUDA_R_32F, 1, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
                std::vector<float> h((size_t)n * MR);
                CU(cudaMemcpy(h.data(), yc, h.size() * 4, cudaMemcpyDeviceToHost));
                std::vector<__half> hh(h.size());
                std::vector<int8_t> q8(h.size());
                std::vector<float> qs(n);
                for (int r = 0; r < n; r++) {
                    float rm = 0.f;
                    for (int k = 0; k < MR; k++) rm = std::max(rm, fabsf(h[(size_t)r * MR + k]));
                    const float sc = rm > 0.f ? rm / 127.f : 1.f;
                    qs[r] = sc;
                    for (int k = 0; k < MR; k++) {
                        const float x = h[(size_t)r * MR + k];
                        mx = std::max(mx, fabsf(x));
                        hh[(size_t)r * MR + k] = __float2half(x);
                        q8[(size_t)r * MR + k] = (int8_t)lrintf(x / sc);
                    }
                }
                if (dr_exact) CU(cudaMemcpy(d_UO + (size_t)r0 * MR, hh.data(), hh.size() * 2, cudaMemcpyHostToDevice));
                CU(cudaMemcpy(d_UO8 + (size_t)r0 * MR, q8.data(), q8.size(), cudaMemcpyHostToDevice));
                CU(cudaMemcpy(d_us + r0, qs.data(), n * 4, cudaMemcpyHostToDevice));
            }
            ICHECK(mx < 60000.f, "UO out of fp16 range (%g)", mx);
            CU(cudaFree(uc));
            CU(cudaFree(yc));
            fprintf(stderr, "[ink] drafter: UO max |x| %.2f\n", mx);
        }
        fprintf(stderr, "[ink] drafter weights on GPU %.3f GB\n", (dev_bytes - b0) / 1e9);
    }
    // drafter K / V slots of layer i (tests: no ring wrap, anchors out of order); shared with the chunk reserve (review2 L4)
    int dr_cap(int i) const { return getenv("INK_DR_TEST") ? o.max_ctx + DB : i == 1 ? POOL + DB : RING; }   // [ink-srv-pool] global: the pool (+ a block)
    // [ink-srv-merge] device bytes of the drafter block buffers for n sequences (dr_alloc, without the chunk rows and
    // the K / V slots): the chunk reserve and fit_memory count n = min(S, 8) blocks (one block before the batch build)
    static size_t dr_blk_bytes(int n) {
        const size_t nbl = (V + MKL_ROWS - 1) / MKL_ROWS;
        size_t b = (size_t)DB * H * 4 + DB * H * 2 + (size_t)DB * DQKV * 4 + (size_t)DB * QD * 4 + 2 * (size_t)DB * NQ * DNS_GX * 4 +
                   (size_t)DB * NQ * DNS_GX * HD * 4 + (size_t)DB * QD * 2 + (size_t)DB * 2 * DFF * 4 + (size_t)DB * DFF * 2 + (size_t)DB * H * 2 +
                   H * 2 + (size_t)(DB - 1) * V * 4 + (size_t)(DB - 1) * 3 * MR * 4 + 3 * MR * 4 + 2 * (size_t)DB * MR * 4 + 4 * nbl * 4 +
                   (size_t)(DB - 1) * MKC_NC * 4 + 2 * (size_t)(DB - 1) * MKC_NCH * 4 + DB * 4 + 16 * 4 + H * 2 +
                   3 * (size_t)DB * H * 4;   // review5 M3: [ink-tp-drv2b] DPT (2 parities) + DSUM (TP ranks; an upper bound on one card)
        return (size_t)n * b;
    }
    // [ink-srv-merge] row-step buffers the batch build sizes for MROW rows where the prefill branch sized VR rows
    // (allocated after the chunk choice: attention partials of MROW x TB_NSX, head rows, loop messages, phase-A z
    // inputs, down partials, expert activations)
    static constexpr int PF_MIN_ROWS = 2048;   // prefill chunk the memory fit keeps room for
    // graph exec memory of the row-step / batched-drafter graphs (measured 11-23: bspec c = 8, 8 slots, ~0.35 GB above
    // the engine's allocations + context); one slot keeps the measured single-sequence headroom
    size_t srv_graph_room() const { return S > 1 ? (size_t)(0.35e9) : 0; }
    size_t batch_row_bytes() const {
        size_t b = (size_t)(MROW - VR) * V * 4 + (size_t)(MROW - VR) * 64 + (size_t)(MROW - VR) * 4 * (LOOP1 - LOOP0) * H * 4 +
                   (size_t)3 * MROW * 2 * H * 4 + (size_t)MROW * TOPK * H * 4 + ((size_t)1 << 20);
        if (!pf_psplit()) b += (size_t)(MROW * TB_NSX - VR * 128) * NQ * (2 + HD) * 4;
        if (pfx) b += (size_t)(MROW - VR) * TOPK * I * 4;
        return b;
    }
    void dr_alloc() {
        const size_t b0 = dev_bytes;
        NDS = std::min(S, 8);
        for (int i = 0; i < 3; i++) {
            dcap[i] = dr_cap(i);
            dkstr[i] = (size_t)NKV * dcap[i] * HD;
            dsstr[i] = (size_t)NKV * dcap[i];
            const size_t ns = dsko(i) == SKO_G ? 1 : S;   // [ink-srv-pool] the global layer: one pool
            DK[i] = (uint8_t*)dmalloc(ns * dkstr[i], &dev_bytes);
            DV[i] = (uint8_t*)dmalloc(ns * dkstr[i], &dev_bytes);
            DKS[i] = (float*)dmalloc(ns * dsstr[i] * 4, &dev_bytes);
            DVS[i] = (float*)dmalloc(ns * dsstr[i] * 4, &dev_bytes);
        }
        auto F = [&](size_t n) { return (float*)dmalloc(n * 4, &dev_bytes); };
        auto B = [&](size_t n) { return (bf16*)dmalloc(n * 2, &dev_bytes); };
        for (int i = 0; i < 3; i++) TAP[i] = F((size_t)ch * H);
        if (!pfx) {   // [ink-pf-dralias] with the prefill path: aliased into pBig (dead when dr_ctx runs), see alloc_state
            for (int i = 0; i < 4; i++) DF[i] = B((size_t)ch * H);
            DKVb = F((size_t)ch * 2 * KVD);
        }
        const int N = NDS;   // [ink-b-draft] block buffers for N sequences (segment z at z x the one-block size)
        Dh = F(N * DB * H); DX = B(N * DB * H); DQKVb = F((size_t)N * DB * DQKV); DQ = F((size_t)N * DB * QD);
        DPM = F(N * DB * NQ * DNS_GX); DPL = F(N * DB * NQ * DNS_GX); DPA = F((size_t)N * DB * NQ * DNS_GX * HD);
        if (tps) { DPT = F((size_t)2 * N * DB * H); DSUM = F((size_t)N * DB * H); }   // [ink-tp-drv2b] (DPT: 2 parities)
        DAO = B((size_t)N * DB * QD); DGU = F((size_t)N * DB * 2 * DFF); DA = B((size_t)N * DB * DFF); HIN = B(N * DB * H);
        FMS = B((size_t)S * H); FM = FMS; FMB = B(N * H);
        BASE = F((size_t)N * (DB - 1) * V); Zp = F(N * (DB - 1) * 3 * MR); Fz = F(N * 3 * MR); MS = F(N * DB * MR); MRO = F(N * DB * MR);
        nbl = (V + MKL_ROWS - 1) / MKL_ROWS;
        PMX = F(N * nbl); PSX = F(N * nbl); PIX = (int*)dmalloc(N * nbl * 4, &dev_bytes);
        MKCAND = (int*)dmalloc((size_t)N * (DB - 1) * MKC_NC * 4, &dev_bytes);
        MKTM = F(N * (DB - 1) * MKC_NCH); MKTS = F(N * (DB - 1) * MKC_NCH); MKPAX = F(N * nbl);
        MCNT = (unsigned*)dmalloc(64, &dev_bytes);
        CU(cudaMemset(MCNT, 0, 64));
        DTOK = (int*)dmalloc(N * DB * 4 + 64, &dev_bytes); DPROB = F(N * 16); dan = (int*)dmalloc(64, &dev_bytes);
        dsl = (int*)dmalloc(64, &dev_bytes);
        CU(cudaHostAlloc((void**)&hbd, 256, 0));
        DSTOP = F(4);
        set_stop(0.f, 0);
        demb_d = B(N * H);
        CU(cudaHostAlloc((void**)&demb_h, N * H * 2, 0));
        CU(cudaHostAlloc((void**)&han, 64, 0));
        if (getenv("INK_DR_TEST")) FMH = B((size_t)o.max_ctx * H);
        fprintf(stderr, "[ink] drafter state %.3f GB\n", (dev_bytes - b0) / 1e9);
    }
    bf16* FMH = nullptr;   // tests: f_3 of every position
    float* DSTOP = nullptr;   // [tau, kmin] of the Markov early stop (tau 0: all 7 drafts)
    float stop_h[2] = {-1.f, -1.f};
    void set_stop(float t, int km) {
        if (stop_h[0] == t && stop_h[1] == (float)km) return;
        stop_h[0] = t;
        stop_h[1] = (float)km;
        CU(cudaMemcpy(DSTOP, stop_h, 8, cudaMemcpyHostToDevice));
    }
    // context K / V of the T rows of the last forward (positions dpos ..); f_3 row *frow -> FM
    void dr_ctx(int T, const int* frow) {
        A_dfuse fa{};
        fa.tap[0] = TAP[0]; fa.tap[1] = TAP[1]; fa.tap[2] = TAP[2]; fa.tap[3] = FIN;
        memcpy(fa.fw, d_fw, sizeof d_fw);
        for (int i = 0; i < 3; i++) fa.nw[i] = DL[i].dn;
        fa.nw[3] = d_mnorm;
        for (int i = 0; i < 4; i++) fa.F[i] = DF[i];
        k_dfuse<<<dim3(T, 4), 256, 0, st>>>(fa);
        for (int i = 0; i < 3; i++) {
            gemm_b(DL[i].Wkvc, 2 * KVD, H, DF[i], T, DKVb, 2 * KVD, 0.f);
            if (i != 1 && T > dcap[i]) {   // [ink-pf-chunk] review H2: chunk > ring: only its last cap rows (no slot written twice)
                const int n = dcap[i];
                pf::k_addpos<<<1, 1, 0, st>>>(dpos, T - n, pDrPos);
                k_dctx<<<dim3(n, NKV), 128, 0, st>>>(A_dctx{DKVb + (size_t)(T - n) * 2 * KVD, DL[i].knc, dK(i), dV(i), dKS(i), dVS(i), dcap[i], 1, pDrPos});
            } else
                k_dctx<<<dim3(T, NKV), 128, 0, st>>>(A_dctx{DKVb, DL[i].knc, dK(i), dV(i), dKS(i), dVS(i), dcap[i], i != 1, dpos});
        }
        k_rowcopy<<<1, 256, 0, st>>>(DF[3], frow, 0, FM);
        if (FMH && !capturing) CU(cudaMemcpyAsync(FMH + (size_t)pos * H, DF[3], (size_t)T * H * 2, cudaMemcpyDeviceToDevice, st));
    }
    // the drafter block at anchor position *dan (host han[0]), anchor token DTOK[0] (embedding row staged in demb_h):
    // drafts -> DTOK[1..7], probabilities -> DPROB[1..7]
    // [ink-tp-drv2] TP: the drafter's base logits (8-bit screen), the Markov candidates and the per-position softmax over
    // this rank's 64-token chunks [drc0, drc1); per drafted position the ranks' parts are gathered (one row collective)
    // and merged identically on every rank: the same drafts on every rank and in real / virtual TP; equal to the one-card
    // drafter only with INK_DRMLP=0 and up to the stop decision (probabilities up to the rank-order sum; review5 L1).
    // INK_DRSPLIT=0: the replicated screen / Markov term.
    bool drs_on = !getenv("INK_DRSPLIT") || atoi(getenv("INK_DRSPLIT"));
    // [ink-tp-drv2b] the drafter MLP by rank: gate | up rows and down columns of [f0, f0 + nf); the down partial rows
    // summed in rank order (<= MROW rows per collective), then added to the residual. INK_DRMLP=0: replicated MLP.
    bool dms_on = !getenv("INK_DRMLP") || atoi(getenv("INK_DRMLP"));
    float *DPT = nullptr, *DSUM = nullptr;   // [NDS DB][H] partial / summed down rows
    int drs_idx = 1;                         // the drafter block's collective counter (from 1 after its k_tpbegin: review5 L2)
    int dpar = 0;                            // review5 M2: DPT buffer parity
    // review6 L3: drafter collectives skip slot 0 (the next sequence's collective 0 uses it; reuse distance 3 is safe:
    // a rank is at most one collective ahead of its peers)
    int drs_next() {
        if (drs_idx % TP_SLOTS == 0) drs_idx++;
        return drs_idx++;
    }
    bool drm_split() const { return DL[0].Wdr != nullptr; }   // review5 M3: the rank loaded its MLP slices only (fixed at load)
    // [ink-tp-dra] the drafter attention by heads: the rank's q heads [q0, q1) and KV heads [kv0, kv1) (the target's
    // planner shard: N > 8 computes a shared KV head on every rank that holds one of its q heads), q | k | v rows and
    // o_proj columns of those heads; the o_proj partial rows summed in rank order, then added to the residual. The
    // block's K / V are written for the rank's KV heads only (the caches keep the full layout; a rank reads only its
    // heads). INK_DRATT=0 (at start-up): the replicated attention.
    bool das_on = !getenv("INK_DRATT") || atoi(getenv("INK_DRATT"));
    bool dra_split() const { return DL[0].Wor != nullptr; }
    bool dr_coll() const { return dr_split() || drm_split() || dra_split(); }   // the drafter block has collectives
    void gemm_bx(const bf16* W, int N, int K, const bf16* X, int ldx, int T, float* Y, int ldy, float beta) {
        const float al = 1.f;
        CB(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, N, T, K, &al, W, CUDA_R_16BF, K, X, CUDA_R_16BF, ldx, &beta, Y,
                        CUDA_R_32F, ldy, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
    }
    // the rank's part of a drafter layer's attention (R block rows: DX -> residual Dh)
    void dra_attn(int i, const DLayer& d, int R, int ns, const std::function<void(const G12Args&, int, float*)>& g15,
                  const A_dqk& q0, const A_dattn& a0) {
        const int nq = sh.nq(), nk = sh.nkv();
        g15(d.Wqkv12r, (nq + 2 * nk) * HD, DQKVb);
        A_dqk q = q0;
        q.q0 = sh.q0;
        q.nq = nq;
        q.kv0 = sh.kv0;
        q.nkv = nk;
        k_dqk<<<dim3(R, nq + nk), 128, 0, st>>>(q);
        A_dattn da = a0;
        da.kv0 = sh.kv0;
        k_dattnL<<<dim3(nk, ns, R / 4), 128, 0, st>>>(da);
        k_dcomb<<<dim3(nq, R), 128, 0, st>>>(DPM, DPL, DPA, ns, DAO, sh.q0);
        float* dp = DPT + (size_t)(dpar++ & 1) * NDS * DB * H;   // review5 M2 parities (shared with drs_mlp)
        gemm_bx(d.Wor, H, nq * HD, DAO + (size_t)sh.q0 * HD, QD, R, dp, H, 0.f);
        for (int c0 = 0; c0 < R; c0 += MROW) tp_ar(drs_next(), dp + (size_t)c0 * H, std::min(MROW, R - c0), 0, DSUM + (size_t)c0 * H);
        k_addrows<<<(R * H / 4 + 255) / 256, 256, 0, st>>>((float4*)Dh, (const float4*)DSUM, R * H / 4);
        (void)i;
    }
    void drs_mlp(const DLayer& d, int R, const std::function<void(const G12Args&, int, float*)>& g15) {
        g15(d.Wgu12r, 2 * d.nf, DGU);
        k_dswiglu<<<(R * d.nf + 255) / 256, 256, 0, st>>>(DGU, DA, R, d.nf);
        // review5 M2: two partial buffers by layer parity (direct transport: a peer may still read layer L's rows while
        // this rank writes layer L + 1's; L + 2 comes after this rank waited on the peer's layer L + 1 events)
        float* dp = DPT + (size_t)(dpar++ & 1) * NDS * DB * H;
        gemm_b(d.Wdr, H, d.nf, DA, R, dp, H, 0.f);
        for (int c0 = 0; c0 < R; c0 += MROW) tp_ar(drs_next(), dp + (size_t)c0 * H, std::min(MROW, R - c0), 0, DSUM + (size_t)c0 * H);
        k_addrows<<<(R * H / 4 + 255) / 256, 256, 0, st>>>((float4*)Dh, (const float4*)DSUM, R * H / 4);
    }
    bool drs_plane = false;   // review6 M1: the rank loaded only its chunks of the screen plane (the split is then fixed)
    bool dr_split() const { return drs_plane || (tps && sh.N > 1 && drs_on && !dr_exact && ab != 52 && ab != 70); }
    int drc0() const { return (int)((long long)MKC_NCH * sh.rank / sh.N); }
    int drc1() const { return (int)((long long)MKC_NCH * (sh.rank + 1) / sh.N); }
    float *GATH = nullptr, *GATO = nullptr;   // [ink-tp-drv2] gather row (this rank's parts, zero elsewhere) / the sum
    void drs_begin() {   // at the head of a split drafter block: own collective step, gather row zeroed
        if (tpc->push) k_tpbegin<<<1, 1, 0, st>>>(tstep);
        CU(cudaMemsetAsync(GATH, 0, H * 4, st));
        drs_idx = 1;   // review5 L2: the block never ends on slot 0, where the next sequence starts
        dpar = 0;
    }
    void drs_screen(const bf16* x, int nr, float* y) {   // the rank's vocabulary rows of the base logits
        const int r0 = drc0() * MKC_CH, r1 = std::min(drc1() * MKC_CH, V), N = r1 - r0, nt = (nr + 7) / 8;
        const uint8_t *sc = dscr + (size_t)r0 * HEAD_K, *se = dseb + r0;
        float* yo = y + r0;
        const dim3 g((N + 127) / 128);
        if (nt == 1) k_screenTC<false, 1><<<g, 256, 0, st>>>(h2, sc, se, x, nr, yo, V, N);
        else if (nt == 2) k_screenTC<false, 2><<<g, 256, 0, st>>>(h2, sc, se, x, nr, yo, V, N);
        else if (nt == 3) k_screenTC<false, 3><<<g, 256, 0, st>>>(h2, sc, se, x, nr, yo, V, N);
        else if (nt == 4) k_screenTC<false, 4><<<g, 256, 0, st>>>(h2, sc, se, x, nr, yo, V, N);
        else if (nt == 5) k_screenTC<false, 5><<<g, 256, 0, st>>>(h2, sc, se, x, nr, yo, V, N);
        else if (nt == 6) k_screenTC<false, 6><<<g, 256, 0, st>>>(h2, sc, se, x, nr, yo, V, N);
        else if (nt == 7) k_screenTC<false, 7><<<g, 256, 0, st>>>(h2, sc, se, x, nr, yo, V, N);
        else k_screenTC<false, 8><<<g, 256, 0, st>>>(h2, sc, se, x, nr, yo, V, N);
    }
    A_mkl8C drs_mkl(const A_mkl8C& m, int j) const {
        A_mkl8C a = m;
        a.p0 = MKC_K * drc0();
        a.p1 = MKC_K * drc1();
        a.c0 = drc0();
        a.c1 = drc1();
        a.gat = GATH + (size_t)(j & 1) * drs_half();   // review5 M1
        a.gN = sh.N;
        a.grank = sh.rank;
        return a;
    }
    int drs_nblk() const { return (MKC_K * (drc1() - drc0()) + MKC_BL - 1) / MKC_BL; }
    // review5 M1: position j's parts in half (j & 1) of the gather row (direct transport: a peer may still read this
    // rank's position-j slots while its position j + 1 writes; j + 2 comes after this rank waited on the peer's j + 1)
    size_t drs_half() const { return H / 2; }
    void drs_merge(int j, int n) {
        const size_t o = (size_t)(j & 1) * drs_half();
        tp_ar(drs_next(), GATH, 1, 0, GATO);
        k_mkmerge<<<n, 32, 0, st>>>(GATO + o, sh.N, DTOK, DPROB, j, DSTOP);
        if (j == DB - 2) ICHECK((drs_idx - 1) % TP_SLOTS != 0, "drafter block ends on collective slot 0");   // review5 L2
    }
    void dr_block() {
        const bool spl = dr_split(), msp = drm_split(), asp = dra_split();
        if (spl || msp || asp) drs_begin();
        CU(cudaMemcpyAsync(dan, han, 4, cudaMemcpyHostToDevice, st));
        CU(cudaMemcpyAsync(DTOK, han + 1, 4, cudaMemcpyHostToDevice, st));
        CU(cudaMemcpyAsync(demb_d, demb_h, H * 2, cudaMemcpyHostToDevice, st));
        k_embnorm<<<1, 256, 0, st>>>(A_embnorm{demb_d, embn, Dh});
        k_dmask<<<((DB - 1) * H + 255) / 256, 256, 0, st>>>(d_mask, Dh);
        for (int i = 0; i < 3; i++) {
            const DLayer& d = DL[i];
            k_rmsnorm<<<DB, 256, 0, st>>>(A_rmsnorm{Dh, d.iln, DX, nullptr});
            auto g15 = [&](const G12Args& m, int N, float* y) {   // [ink-dr-g15] y[t][N] = W x_t, the 8 block rows
                G12Args g = m;
                g.a.x0 = g.a.x1 = g.a.x2 = DX;
                g.a.N = N;
                g.a.r1 = g.a.r2 = N;
                g.a.y = y;
                g.a.cst = nullptr;
                g.a.bmax = nullptr;
                k_g12tc<H, 0><<<(N / 2 + 7) / 8, 256 * tcr_S<H>, 0, st>>>(A_g12tc{g, DB, H, N, nullptr});
            };
            if (asp) {   // [ink-tp-dra]
                const int ns = i == 1 ? dns_g(pos) : DNS_LL;
                dra_attn(i, d, DB, ns, g15, A_dqk{DQKVb, d.qn, d.kn, DQ, dK(i), dV(i), dKS(i), dVS(i), dcap[i], i != 1, dan},
                         A_dattn{DQ, dK(i), dV(i), dKS(i), dVS(i), dcap[i], i != 1, i != 1, dan, DPM, DPL, DPA});
            } else {
            if (ab == 98 && d.Wqkv) gemm_b(d.Wqkv, DQKV, H, DX, DB, DQKVb, DQKV, 0.f);
            else g15(d.Wqkv12, DQKV, DQKVb);
            k_dqk<<<dim3(DB, NQ + NKV), 128, 0, st>>>(A_dqk{DQKVb, d.qn, d.kn, DQ, dK(i), dV(i), dKS(i), dVS(i), dcap[i], i != 1, dan});
            const int ns = i == 1 ? dns_g(pos) : ab == 63 ? DNS_L : DNS_LL;   // [ink-dr-attn-l]: 32 local splits
            const A_dattn da{DQ, dK(i), dV(i), dKS(i), dVS(i), dcap[i], i != 1, i != 1, dan, DPM, DPL, DPA};
            if (ab == 63) k_dattn<<<dim3(NQ, DB, ns), 128, 0, st>>>(da);   // A/B 63: one block per (head, row, split)
            else k_dattnL<<<dim3(NKV, ns, DB / 4), 128, 0, st>>>(da);   // [ink-dr-attn-l]
            k_dcomb<<<dim3(NQ, DB), 128, 0, st>>>(DPM, DPL, DPA, ns, DAO);
            gemm_b(d.Wo, H, QD, DAO, DB, Dh, H, 1.f);
            }
            k_rmsnorm<<<DB, 256, 0, st>>>(A_rmsnorm{Dh, d.pln, DX, nullptr});
            if (msp) drs_mlp(d, DB, g15);   // [ink-tp-drv2b]
            else {
            if (ab == 98 && d.Wgu) gemm_b(d.Wgu, 2 * DFF, H, DX, DB, DGU, 2 * DFF, 0.f);
            else g15(d.Wgu12, 2 * DFF, DGU);
            k_dswiglu<<<(DB * DFF + 255) / 256, 256, 0, st>>>(DGU, DA);
            gemm_b(d.Wd, H, DFF, DA, DB, Dh, H, 1.f);
            }
        }
        k_rmsnorm<<<DB - 1, 256, 0, st>>>(A_rmsnorm{Dh + H, d_norm, HIN, nullptr});
        if (!dr_exact)   // base logits U h of rows 1..7 from the 8-bit screen plane (drafts need no exact logits)
            // [ink-scrtc] tensor-core screen (drafter: 0.85 -> 0.58 ms per block); A/B 70: the CUDA-core k_screenR
            if (spl) drs_screen(HIN, DB - 1, BASE);
            else if (ab != 70) k_screenTC<false><<<(V + 127) / 128, 256, 0, st>>>(h2, dscr, dseb, HIN, DB - 1, BASE, V, V);
            else if (ab != 35) k_screenR<VR><<<(V / 2 + 7) / 8, 256, 0, st>>>(dscr, dseb, HIN, DB - 1, BASE, V);
            else k_screenS<DB - 1><<<82 * 4, 256, 0, st>>>(dscr, dseb, HIN, DB - 1, BASE, V);
        else {   // exact G15 rows
            G12Args ga = head12;
            ga.a.x0 = ga.a.x1 = ga.a.x2 = HIN;
            ga.a.N = V;
            ga.a.r1 = ga.a.r2 = V;
            ga.a.y = BASE;
            ga.a.cst = nullptr;
            ga.a.bmax = nullptr;
            k_gemv12R<H, VR, true><<<(V / 2 + 7) / 8, 256, 0, st>>>(A_gemv12R{ga, DB - 1, V});
        }
        gemm_b(d_Ph, 3 * MR, H, HIN, DB - 1, Zp, 3 * MR, 0.f);
        gemm_b(d_Pf, 3 * MR, H, FM, 1, Fz, 3 * MR, 0.f);
        k_zpre<<<((DB - 1) * 3 * MR + 255) / 256, 256, 0, st>>>(Zp, Fz, d_Pb);
        CU(cudaMemsetAsync(MS, 0, MR * 4, st));
        const bool topc = !dr_exact && ab != 52;   // [ink-dr-topc]; A/B 52: the full-vocabulary Markov term
        if (spl) k_mksel<<<dim3((drc1() - drc0() + 7) / 8, DB - 1), 256, 0, st>>>(BASE, d_uOb, MKCAND, MKTM, MKTS, drc0(), drc1());
        else if (topc) k_mksel<<<dim3((MKC_NCH + 7) / 8, DB - 1), 256, 0, st>>>(BASE, d_uOb, MKCAND, MKTM, MKTS);
        for (int j = 0; j < DB - 1; j++) {
            k_mkz<<<MR / 8, 256, 0, st>>>(A_mkz{d_Pse, Zp, d_W1, DTOK, MS, MRO, j, DSTOP, DPROB});
            const A_mkl ma{BASE, d_UO, d_uOb, MRO, PMX, PSX, PIX, MCNT, DTOK, DPROB, j, DSTOP};
            if (spl) {   // [ink-tp-drv2]
                k_mkl8C<<<drs_nblk(), 256, 0, st>>>(drs_mkl(A_mkl8C{ma, d_UO8, d_us, MKCAND, MKTM, MKTS, MKPAX}, j));
                drs_merge(j, 1);
            } else if (dr_exact) k_mkl<<<nbl, 256, 0, st>>>(ma);
            else if (topc) k_mkl8C<<<(MKC_NC + MKC_BL - 1) / MKC_BL, 256, 0, st>>>(A_mkl8C{ma, d_UO8, d_us, MKCAND, MKTM, MKTS, MKPAX});
            else k_mkl8<<<nbl, 256, 0, st>>>(A_mkl8{ma, d_UO8, d_us});
        }
        CU(cudaGetLastError());
    }
    size_t dko(int i) const { return dsko(i) == SKO_G ? (size_t)sbase[cur] : (size_t)cur * NKV * dcap[i]; }   // HD-rows
    uint8_t* dK(int i) const { return DK[i] + dko(i) * HD; }   // the selected slot's drafter caches
    uint8_t* dV(int i) const { return DV[i] + dko(i) * HD; }
    float* dKS(int i) const { return DKS[i] + dko(i); }
    float* dVS(int i) const { return DVS[i] + dko(i); }
    // [ink-b-draft] drafter context of a row step: every row's K / V into its slot's caches (positions / slots from
    // the row table), f_3 of each segment's last accepted row -> that slot's FM
    void dr_ctx_rows(int T) {
        A_dfuse fa{};
        fa.tap[0] = TAP[0]; fa.tap[1] = TAP[1]; fa.tap[2] = TAP[2]; fa.tap[3] = FIN;
        memcpy(fa.fw, d_fw, sizeof d_fw);
        for (int i = 0; i < 3; i++) fa.nw[i] = DL[i].dn;
        fa.nw[3] = d_mnorm;
        for (int i = 0; i < 4; i++) fa.F[i] = DF[i];
        k_dfuse<<<dim3(T, 4), 256, 0, st>>>(fa);
        for (int i = 0; i < 3; i++) {
            gemm_b(DL[i].Wkvc, 2 * KVD, H, DF[i], T, DKVb, 2 * KVD, 0.f);
            A_dctx c{DKVb, DL[i].knc, DK[i], DV[i], DKS[i], DVS[i], dcap[i], i != 1, dpos};
            c.rt = DRT;
            c.kstr = dkstr[i];
            c.sstr = dsstr[i];
            c.sko = dsko(i);
            k_dctx<<<dim3(T, NKV), 128, 0, st>>>(c);
        }
        k_fmcommit<<<nseg_h, 256, 0, st>>>(DF[3], DRT, ACC, FMS);
    }
    // one drafter block for n sequences (segment z = rows 8 z .. 8 z + 7; anchors / slots / tokens staged in hbd,
    // embedding rows in demb_h): drafts -> DTOK[8 z + 1 ..], probabilities -> DPROB[16 z + 1 ..]
    int dnr_cap = 0;
    void dr_block_rows(int n, int nsg) {
        const int R = n * DB;
        const bool spl = dr_split(), msp = drm_split(), asp = dra_split();   // [ink-tp-drv2]
        ICHECK(!spl || n * sh.N * 4 <= H / 2, "drafter gather row: %d segments x %d ranks", n, sh.N);
        if (spl || msp || asp) drs_begin();
        CU(cudaMemcpyAsync(dan, hbd, n * 4, cudaMemcpyHostToDevice, st));
        CU(cudaMemcpyAsync(dsl, hbd + 16, n * 4, cudaMemcpyHostToDevice, st));
        for (int z = 0; z < n; z++) CU(cudaMemcpyAsync(DTOK + z * DB, hbd + 32 + z, 4, cudaMemcpyHostToDevice, st));
        CU(cudaMemcpyAsync(demb_d, demb_h, (size_t)n * H * 2, cudaMemcpyHostToDevice, st));
        for (int z = 0; z < n; z++) k_embnorm<<<1, 256, 0, st>>>(A_embnorm{demb_d + (size_t)z * H, embn, Dh + (size_t)z * DB * H});
        k_dmask<<<dim3(((DB - 1) * H + 255) / 256, n), 256, 0, st>>>(d_mask, Dh);
        for (int i = 0; i < 3; i++) {
            const DLayer& d = DL[i];
            k_rmsnorm<<<R, 256, 0, st>>>(A_rmsnorm{Dh, d.iln, DX, nullptr});
            auto g15 = [&](const G12Args& m, int N, float* y) {
                G12Args g = m;
                g.a.x0 = g.a.x1 = g.a.x2 = DX;
                g.a.N = N;
                g.a.r1 = g.a.r2 = N;
                g.a.y = y;
                g.a.cst = nullptr;
                g.a.bmax = nullptr;
                static const int ntg = getenv("INK_NTG") ? atoi(getenv("INK_NTG")) : 4;   // [ink-tcr-dec1]
                if (R > 8 && ntg == 4) k_g12tc<H, 0, false, tcr_S<H>, 4><<<(N / 2 + 7) / 8, 256 * tcr_S<H>, 0, st>>>(A_g12tc{g, R, H, N, nullptr});
                else if (R > 8 && ntg == 2) k_g12tc<H, 0, false, tcr_S<H>, 2><<<(N / 2 + 7) / 8, 256 * tcr_S<H>, 0, st>>>(A_g12tc{g, R, H, N, nullptr});
                else k_g12tc<H, 0><<<(N / 2 + 7) / 8, 256 * tcr_S<H>, 0, st>>>(A_g12tc{g, R, H, N, nullptr});
            };
            A_dqk q{DQKVb, d.qn, d.kn, DQ, DK[i], DV[i], DKS[i], DVS[i], dcap[i], i != 1, dan};
            q.dsl = dsl;
            q.kstr = dkstr[i];
            q.sstr = dsstr[i];
            q.sko = dsko(i);
            const int ns = i == 1 ? nsg : DNS_LL;
            A_dattn da{DQ, DK[i], DV[i], DKS[i], DVS[i], dcap[i], i != 1, i != 1, dan, DPM, DPL, DPA};
            da.dsl = dsl;
            da.kstr = dkstr[i];
            da.sstr = dsstr[i];
            da.sko = dsko(i);
            if (asp) dra_attn(i, d, R, ns, g15, q, da);   // [ink-tp-dra]
            else {
                g15(d.Wqkv12, DQKV, DQKVb);
                k_dqk<<<dim3(R, NQ + NKV), 128, 0, st>>>(q);
                k_dattnL<<<dim3(NKV, ns, R / 4), 128, 0, st>>>(da);
                k_dcomb<<<dim3(NQ, R), 128, 0, st>>>(DPM, DPL, DPA, ns, DAO);
                gemm_b(d.Wo, H, QD, DAO, R, Dh, H, 1.f);
            }
            k_rmsnorm<<<R, 256, 0, st>>>(A_rmsnorm{Dh, d.pln, DX, nullptr});
            if (msp) drs_mlp(d, R, g15);   // [ink-tp-drv2b]
            else {
                g15(d.Wgu12, 2 * DFF, DGU);
                k_dswiglu<<<(R * DFF + 255) / 256, 256, 0, st>>>(DGU, DA, R);
                gemm_b(d.Wd, H, DFF, DA, R, Dh, H, 1.f);
            }
        }
        for (int z = 0; z < n; z++)
            k_rmsnorm<<<DB - 1, 256, 0, st>>>(A_rmsnorm{Dh + (size_t)(z * DB + 1) * H, d_norm, HIN + (size_t)z * (DB - 1) * H, nullptr});
        const int NR = n * (DB - 1);
        if (spl) {   // [ink-tp-drv2] the rank's vocabulary rows, <= 64 rows per launch
            static const int scrm = getenv("INK_SCR8") && !atoi(getenv("INK_SCR8")) ? 32 : 64;   // review5 L4
            for (int c0 = 0; c0 < NR; c0 += scrm) drs_screen(HIN + (size_t)c0 * H, std::min(scrm, NR - c0), BASE + (size_t)c0 * V);
        } else {
        // screen in <= 32-row chunks (NT <= 4 column tiles); [ink-dr-scr8] <= 64 rows (NT <= 8) in one launch: the 8-bit
        // plane read once for c = 5..8 (a column's arithmetic is the same in any tile count). INK_SCR8=0: 32-row chunks
        static const int scrmax = getenv("INK_SCR8") && !atoi(getenv("INK_SCR8")) ? 32 : 64;
        for (int c0 = 0; c0 < NR; c0 += scrmax) {
            const int nr = std::min(scrmax, NR - c0), nt = (nr + 7) / 8;
            const bf16* x = HIN + (size_t)c0 * H;
            float* y = BASE + (size_t)c0 * V;
            if (nt == 1) k_screenTC<false, 1><<<(V + 127) / 128, 256, 0, st>>>(h2, dscr, dseb, x, nr, y, V, V);
            else if (nt == 2) k_screenTC<false, 2><<<(V + 127) / 128, 256, 0, st>>>(h2, dscr, dseb, x, nr, y, V, V);
            else if (nt == 3) k_screenTC<false, 3><<<(V + 127) / 128, 256, 0, st>>>(h2, dscr, dseb, x, nr, y, V, V);
            else if (nt == 4) k_screenTC<false, 4><<<(V + 127) / 128, 256, 0, st>>>(h2, dscr, dseb, x, nr, y, V, V);
            else if (nt == 5) k_screenTC<false, 5><<<(V + 127) / 128, 256, 0, st>>>(h2, dscr, dseb, x, nr, y, V, V);
            else if (nt == 6) k_screenTC<false, 6><<<(V + 127) / 128, 256, 0, st>>>(h2, dscr, dseb, x, nr, y, V, V);
            else if (nt == 7) k_screenTC<false, 7><<<(V + 127) / 128, 256, 0, st>>>(h2, dscr, dseb, x, nr, y, V, V);
            else k_screenTC<false, 8><<<(V + 127) / 128, 256, 0, st>>>(h2, dscr, dseb, x, nr, y, V, V);
        }
        }
        gemm_b(d_Ph, 3 * MR, H, HIN, NR, Zp, 3 * MR, 0.f);
        k_fmgather<<<n, 256, 0, st>>>(FMS, dsl, FMB);
        gemm_b(d_Pf, 3 * MR, H, FMB, n, Fz, 3 * MR, 0.f);
        k_zpre<<<(NR * 3 * MR + 255) / 256, 256, 0, st>>>(Zp, Fz, d_Pb, n);
        CU(cudaMemsetAsync(MS, 0, (size_t)n * DB * MR * 4, st));
        if (spl) k_mksel<<<dim3((drc1() - drc0() + 7) / 8, NR), 256, 0, st>>>(BASE, d_uOb, MKCAND, MKTM, MKTS, drc0(), drc1());
        else k_mksel<<<dim3((MKC_NCH + 7) / 8, NR), 256, 0, st>>>(BASE, d_uOb, MKCAND, MKTM, MKTS);
        for (int j = 0; j < DB - 1; j++) {
            k_mkzZ<<<dim3(MR / 8, 1, n), 256, 0, st>>>(A_mkz{d_Pse, Zp, d_W1, DTOK, MS, MRO, j, DSTOP, DPROB});
            const A_mkl ma{BASE, d_UO, d_uOb, MRO, PMX, PSX, PIX, MCNT, DTOK, DPROB, j, DSTOP};
            if (spl) {   // [ink-tp-drv2]
                k_mkl8CZ<<<dim3(drs_nblk(), 1, n), 256, 0, st>>>(drs_mkl(A_mkl8C{ma, d_UO8, d_us, MKCAND, MKTM, MKTS, MKPAX}, j), nbl);
                drs_merge(j, n);
            } else
                k_mkl8CZ<<<dim3((MKC_NC + MKC_BL - 1) / MKC_BL, 1, n), 256, 0, st>>>(A_mkl8C{ma, d_UO8, d_us, MKCAND, MKTM, MKTS, MKPAX}, nbl);
        }
        CU(cudaGetLastError());
    }
    std::map<std::pair<int, int>, cudaGraphExec_t> dgraphR;   // batched drafter blocks by (n, global splits)
    void draft_rows_run(int n, int maxpos) {
        if (bs_dbg && (!tps || sh.rank == 0)) hts(6);
        const int nsg = dns_g(maxpos);
        if (dr_coll()) tp_tick();   // [ink-tp-drv2] a step-counter increment (tag wrap accounting)
        auto launch = [&] {
            dr_block_rows(n, nsg);
            CU(cudaMemcpyAsync(hdr, DTOK, (size_t)n * DB * 4, cudaMemcpyDeviceToHost, st));
            CU(cudaMemcpyAsync(hdp, DPROB, (size_t)n * 16 * 4, cudaMemcpyDeviceToHost, st));
        };
        if (getenv("INK_NOGRAPH") || (dr_coll() && !tpc->push)) launch();   // direct collectives: eager
        else {
            auto key = std::make_pair(n, nsg);
            auto it = dgraphR.find(key);
            if (it == dgraphR.end()) {
                cudaGraph_t g;
                capturing = true;
                CU(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
                launch();
                CU(cudaStreamEndCapture(st, &g));
                capturing = false;
                cudaGraphExec_t ge;
                if (ginst(&ge, g)) it = dgraphR.emplace(key, ge).first;
            }
            if (bs_dbg && (!tps || sh.rank == 0)) hts(5);
            if (it != dgraphR.end()) CU(cudaGraphLaunch(it->second, st));
            else launch();
        }
        CU(cudaStreamSynchronize(st));
        CU(cudaGetLastError());
    }
    void dr_stage(int ap, int anchor) {
        han[0] = ap;
        han[1] = anchor;
        memcpy(demb_h, emb_host + (size_t)anchor * H, H * 2);
    }
