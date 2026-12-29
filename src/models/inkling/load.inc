// Inkling engine: load(). Lines 5956-6265 of src/inkling/ink.cu before the split.
// Holds: Impl::load (checkpoint, layers, drafter, memory fit).
// A piece of engine.cu, included there inside struct Engine::Impl (namespace ink) after load_tp.inc; not a standalone header.
    void load() {
        kv_form_init();   // [ink-kv-bits] before the weights: a wrong INK_KV ends the start at once
        if (tpc) f = tpc->file;   // [ink-tp-dec1] one mapping for every rank
        else f.open(o.model_dir + "/model-00001-of-00001.safetensors");
        const std::string pf = "model.llm.";
        auto G = [&](const std::string& k) -> const Tens& { return f.get(pf + k); };
        float e2[16] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f, -0.f, -.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f};
        CU(cudaMemcpyToSymbol(c_e2m1, e2, sizeof e2));
        float e4[256];
        for (int i = 0; i < 256; i++) e4[i] = e4m3_to_f((uint8_t)i);
        CU(cudaMemcpyToSymbol(c_e4m3, e4, sizeof e4));
        const std::vector<int> fulls = {5, 11, 17, 23};
        // [ink-int8-margin] INK_DENSE8 with <model>/dense8.safetensors (or INK_DENSE8_FILE): stored codes + scales
        // (error-feedback rounding) instead of RTN at load; INK_DENSE8_RTN=1 forces RTN
        File f8;
        bool st8 = false;
        size_t st8_diff = 0;
        {
            const char* e8 = getenv("INK_DENSE8");
            const bool off8 = e8 && *e8 && !atoi(e8), on8 = e8 && atoi(e8), rtn8 = env_on("INK_DENSE8_RTN");
            const std::string p8 = getenv("INK_DENSE8_FILE") ? std::string(getenv("INK_DENSE8_FILE")) : o.model_dir + "/dense8.safetensors";
            struct stat sb8;
            const bool have8 = ::stat(p8.c_str(), &sb8) == 0;
            if (off8)
                dense8 = false;
            else if (rtn8 || on8)
                dense8 = true;   // explicit: stored codes when present, else RTN at load
            else
                dense8 = have8;   // default ([ink-1c8] one card too: INT8 planes 7.05 vs G15 7.97 ms/step)
            if (dense8 && !rtn8) {
                if (have8) {
                    f8.open(p8);
                    st8 = dense8_st = true;
                } else
                    ICHECK(!getenv("INK_DENSE8_FILE"), "INK_DENSE8_FILE %s not found", p8.c_str());
            }
            if (!off8 && !dense8 && sh.rank == 0)
                fprintf(stderr, "[ink] dense attention weights: %s not found, loading G15 (lossless BF16 path); INT8 dense "
                                "(the faster default) needs that file next to the checkpoint\n", p8.c_str());
        }
        for (int l = 0; l < NL; l++) {
            Layer& y = L[l];
            const std::string p = "layers." + std::to_string(l) + ".";
            y.full = std::find(fulls.begin(), fulls.end(), l) != fulls.end();
            y.loop = l >= LOOP0 && l < LOOP1;
            const int kd = y.full ? KVD + NKV * 4 : KVD;
            y.offK = OFF_END;
            y.offV = y.offK + kd;
            y.NP = y.offV + kd;
            // fused projection
            std::vector<std::pair<std::string, int>> parts = {{"attn.wq_du.weight", QD}, {"attn.wr_du.weight", NQ * DREL},
                                                              {"attn.gate_attn.weight", QD}, {"attn.attn_sink_proj.weight", NQ},
                                                              {"attn.wk_dv.weight", KVD}};
            if (y.full) parts.push_back({"attn.k_sconv.weight_proj", NKV * 4});
            parts.push_back({"attn.wv_dv.weight", KVD});
            if (y.full) parts.push_back({"attn.v_sconv.weight_proj", NKV * 4});
            std::vector<uint16_t> wp((size_t)y.NP * H, 0);
            size_t row = 0;
            for (auto& pr : parts) {
                const Tens& t = G(p + pr.first);
                ICHECK(t.dtype == "BF16" && t.shape.size() == 2 && t.shape[0] == pr.second && t.shape[1] == H, "%s shape",
                       pr.first.c_str());
                memcpy(wp.data() + row * H, t.p, t.n);
                row += pr.second;
            }
            ICHECK((int)row == y.NP, "fused rows");
            const Tens& wo = f.get(pf + p + "attn.wo_ud.weight", "BF16", {H, QD});
            // [ink-n4-int8] quantise the dense rows (not the sink / sconv rows) and wo; wp / wop hold d = bf16(q s)
            const uint16_t* wop = (const uint16_t*)wo.p;
            std::vector<uint16_t> wod;
            Q8 q8p, q8o;
            if (dense8) {
                q8_init(q8p, y.NP, H);
                size_t r0 = 0;
                auto stk = [&](const std::string& c, const char* sfx) {
                    return pf + p + c.substr(0, c.size() - 7) + sfx;   // "attn.wq_du.weight" -> "attn.wq_du.q8"
                };
                for (auto& pr : parts) {
                    static const char* cls[] = {"attn.wq_du.weight", "attn.wr_du.weight", "attn.gate_attn.weight", "attn.wk_dv.weight", "attn.wv_dv.weight"};
                    bool qd = false;
                    for (const char* c : cls) qd = qd || pr.first == c;
                    if (qd && st8)
                        st8_diff += st8_rows(wp.data(), H, (int)r0, (int)(r0 + pr.second), q8p, f8.get(stk(pr.first, ".q8")),
                                             f8.get(stk(pr.first, ".s8")));
                    else if (qd)
                        rtn8_rows(wp.data(), H, (int)r0, (int)(r0 + pr.second), q8p);
                    r0 += pr.second;
                }
                wod.assign(wop, wop + (size_t)H * QD);
                q8_init(q8o, H, QD);
                if (st8)
                    st8_diff += st8_rows(wod.data(), QD, 0, H, q8o, f8.get(stk("attn.wo_ud.weight", ".q8")),
                                         f8.get(stk("attn.wo_ud.weight", ".s8")));
                else
                    rtn8_rows(wod.data(), QD, 0, H, q8o);
                wop = wod.data();
                if (l == NL - 1)
                    fprintf(stderr, "[ink] INK_DENSE8: %s; checkpoint BF16 values != bf16(q s): %zu\n",
                            st8 ? "stored codes + scales (dense8.safetensors)" : "RTN at load", st8_diff);
            }
            if (!tps) {
                y.NPr = y.NP;
                y.qr1 = y.offK;
                y.qr2 = y.offV;
                // [ink-1c8] one card: the decode GEMVs and prefill (k_dec8) read INT8 planes of the full matrices (same
                // bits as the G15 planes of d); the G15 planes of d only for the self-test layers (freed after the
                // self-tests). INK_1C8=0: G15 planes of d for everything (the old INK_DENSE8=1)
                static const bool c8 = !getenv("INK_1C8") || atoi(getenv("INK_1C8"));
                const bool c8on = dense8 && c8, stl = std::find(std::begin(D8ST), std::end(D8ST), l) != std::end(D8ST);   // tcr_selftest's / d8_selftest's layers
                // review L1: with the INT8 planes the qkv decode reads qp8 (one K part), so INK_QSQ=3 does not apply and
                // the G15 qkv copy (self-test reference) is built in the plain order: the
                // qkv self-test always runs
                if (c8on && l == 0 && qsq3_on()) fprintf(stderr, "[ink] INK_QSQ=3 has no effect with INT8 dense weights (qkv reads the INT8 planes)\n");
                if (!c8on || stl) {
                    const size_t b0 = b12, a0 = a12;
                    y.qp12 = up12(wp.data(), y.NP, H, true, 0, !c8on);
                    y.wo12 = up12(wop, H, QD, true);
                    if (c8on) b12st += b12 - b0, d12st += a12 - a0;   // [ink-pf8] review L6: allocated bytes
                }
                if (c8on) {
                    // review L4: k_q8w's fallback-group path is not covered by the self-test: every wo row quantised (as TP)
                    for (int r = 0; r < H; r++) ICHECK(q8o.isq[r], "wo row %d not quantised", r);
                    y.qp8 = up8(q8p.q.data(), q8p.s.data(), q8p.isq.data(), wp.data(), y.NP, H);
                    y.wo8 = up8(q8o.q.data(), q8o.s.data(), q8o.isq.data(), wop, H, QD);
                }
            } else
            {
                const size_t b0 = b12, a0 = a12;
                const bool st = std::find(std::begin(D8ST), std::end(D8ST), l) != std::end(D8ST);
                const bool all12 = !dense8;
                tp_load_attn(y, wp, wop, dense8 ? &q8p : nullptr, dense8 ? &q8o : nullptr, all12 || (st && !qsq3_on()), all12 || st);
                if (!all12 && st) {   // review L6: the allocated bytes (dev_bytes), not the encoded size (b12)
                    b12st += b12 - b0;
                    d12st += a12 - a0;
                }
            }
            if (keep16) {
                y.Wp = (bf16*)dmalloc(wp.size() * 2, &dev_bytes);
                CU(cudaMemcpy(y.Wp, wp.data(), wp.size() * 2, cudaMemcpyHostToDevice));
                y.Wo = dense8 ? upraw2<bf16>((const bf16*)wop, wod.size() * 2) : upraw<bf16>(wo);
            }
            y.qs = upf(G(p + "attn.q_l2_clip.scale"));
            y.rs = upf(G(p + "attn.rel_l2_clip.scale"));
            y.proj = upf(f.get(pf + p + "attn.rel_logits_proj.proj", "BF16", {DREL, REL}));
            y.projT = (float*)dmalloc((size_t)REL * DREL * 4, &dev_bytes);   // review r5 L5: counted
            k_projT<<<(REL * DREL + 255) / 256, 256>>>(y.proj, y.projT);
            CU(cudaGetLastError());   // review r5 L5
            CU(cudaDeviceSynchronize());
            if (y.full) {
                y.kw = upf(f.get(pf + p + "attn.k_sconv.static_w", "BF16", {4, KVD}));
                y.vw = upf(f.get(pf + p + "attn.v_sconv.static_w", "BF16", {4, KVD}));
                y.nq = upraw<bf16>(G(p + "q_input_norm.weight"));
                y.nk = upraw<bf16>(G(p + "k_input_norm.weight"));
                y.nv = upraw<bf16>(G(p + "v_input_norm.weight"));
            } else {
                y.kw = upf(f.get(pf + p + "attn.k_sconv.weight", "BF16", {KVD, 1, 4}));
                y.vw = upf(f.get(pf + p + "attn.v_sconv.weight", "BF16", {KVD, 1, 4}));
                y.nq = upraw<bf16>(G(p + "attn_norm.weight"));
            }
            y.aw = upf(f.get(pf + p + "attn_sconv.weight", "BF16", {H, 1, 4}));
            y.mw = upf(f.get(pf + p + "mlp_sconv.weight", "BF16", {H, 1, 4}));
            y.nm = upraw<bf16>(G(p + "mlp_norm.weight"));
            if (l > 0) {
                const Tens& t = G("attn_res.attn_queries." + std::to_string(l - 1));
                ICHECK((int)t.n == (y.full ? 3 : 1) * H * 4, "attn query %d", l);
                y.aq = upf(t);
            }
            y.mq = upf(f.get(pf + "attn_res.mlp_queries." + std::to_string(l), "F32", {H}));
            y.Wr = upraw<bf16>(f.get(pf + p + "mlp.gate.weight", "BF16", {NE, H}));
            y.rb = upf(f.get(pf + p + "mlp.gate.bias", "F32", {NE}));
            const Tens& w13 = G(p + "mlp.experts.w13_weight");
            y.fmt = w13.dtype == "U8" ? 0 : 1;
            if (tps) tp_load_experts(y, p, w13);
            else if (y.fmt == 0) {
                ICHECK(w13.shape == std::vector<long long>({NE, 2 * I, H / 2}), "w13 shape");
                y.c13 = upraw<uint8_t>(w13);
                y.s13 = upraw<uint8_t>(f.get(pf + p + "mlp.experts.w13_weight_scale", "F8_E4M3", {NE, 2 * I, H / 16}));
                y.c2 = upraw<uint8_t>(f.get(pf + p + "mlp.experts.w2_weight", "U8", {NE, H, I / 2}));
                y.s2 = upraw<uint8_t>(f.get(pf + p + "mlp.experts.w2_weight_scale", "F8_E4M3", {NE, H, I / 16}));
                for (int k = 0; k < 2; k++) {
                    const std::string nm = k ? "w2" : "w13";
                    const Tens& am = f.get(pf + p + "mlp.experts." + nm + "_weight_amax", "F32", {NE});
                    const Tens& dn = f.get(pf + p + "mlp.experts." + nm + "_weight_outer_scale_denominator", "F32", {1});
                    float d;
                    memcpy(&d, dn.p, 4);
                    std::vector<float> fac(NE);
                    for (int e = 0; e < NE; e++) {
                        float a;
                        memcpy(&a, am.p + 4 * e, 4);
                        fac[e] = a / d;
                    }
                    float* dp = (float*)dmalloc(NE * 4, &dev_bytes);
                    CU(cudaMemcpy(dp, fac.data(), NE * 4, cudaMemcpyHostToDevice));
                    (k ? y.f2 : y.f13) = dp;
                }
            } else {
                ICHECK(w13.dtype == "F8_E4M3" && w13.shape == std::vector<long long>({NE, 2 * I, H}), "w13 fp8 shape");
                y.c13 = upraw<uint8_t>(w13);
                y.s13 = upraw<uint8_t>(f.get(pf + p + "mlp.experts.w13_weight_scale", "U8", {NE, 2 * I, H / 32}));
                y.c2 = upraw<uint8_t>(f.get(pf + p + "mlp.experts.w2_weight", "F8_E4M3", {NE, H, I}));
                y.s2 = upraw<uint8_t>(f.get(pf + p + "mlp.experts.w2_weight_scale", "U8", {NE, H, I / 32}));
                if (tcx_min > 0)
                    tcx_rmax_layer(y, f.get(pf + p + "mlp.experts.w13_weight_scale", "U8", {NE, 2 * I, H / 32}),
                                   f.get(pf + p + "mlp.experts.w2_weight_scale", "U8", {NE, H, I / 32}), 0, I);
                std::vector<float> one(NE, 1.f);
                for (int k = 0; k < 2; k++) {
                    float* dp = (float*)dmalloc(NE * 4, &dev_bytes);
                    CU(cudaMemcpy(dp, one.data(), NE * 4, cudaMemcpyHostToDevice));
                    (k ? y.f2 : y.f13) = dp;
                }
            }
            if (y.loop) {
                const char* nm[4] = {"attn", "k", "v", "mlp"};
                for (int g = 0; g < 4; g++) {
                    const std::string c = p + "controllers." + nm[g] + ".";
                    y.gd[g] = upraw<bf16>(f.get(pf + c + "down_weight", "BF16", {GR, 2 * H}));
                    y.gf[g] = upraw<bf16>(f.get(pf + c + "forget_weight", "BF16", {H, GR}));
                    y.gg[g] = upraw<bf16>(f.get(pf + c + "gain_weight", "BF16", {H, GR}));
                }
            }
        }
        if (tcx_min > 0 && tcx_nb) fprintf(stderr, "[ink] tcx MXFP8 fp16 weight form: %lld of %lld scale blocks below row max - 14 (inexact)\n", tcx_bad, tcx_nb);
        const Tens& emb = f.get(pf + "embed.weight", "BF16", {VPAD, H});
        emb_host = (bf16*)emb.p;
        embn = upraw<bf16>(f.get(pf + "embed_norm.weight", "BF16", {H}));
        fnorm = upraw<bf16>(f.get(pf + "norm.weight", "BF16", {H}));
        outq = upf(f.get(pf + "attn_res.output_query", "F32", {H}));
        msgq = upf(f.get(pf + "middle_cycle_cross_pass_queries", "F32", {2 * (LOOP1 - LOOP0), H}));
        msgkv = upf(f.get(pf + "middle_cycle_cross_pass_kv_queries", "F32", {2 * (LOOP1 - LOOP0), H}));
        const Tens& ue = f.get(pf + "unembed.weight", "BF16", {VPAD, H});
        head2 = !(getenv("INK_HEAD2") && atoi(getenv("INK_HEAD2")) == 0);
        // [ink-tp-dec1] the head is replicated for now: one copy per device (planes + screen), work buffers per rank
        std::unique_lock<std::mutex> hl;
        Impl* howner = nullptr;
        if (tpc && !tps) {   // (ranks with a vocab part build their own)
            hl = std::unique_lock<std::mutex>(tpc->rep_mu);
            auto k = std::make_tuple(dev, (const void*)ue.p, (size_t)0, 7);
            if (tpc->rep.count(k)) howner = (Impl*)tpc->rep[k];
            else tpc->rep[k] = this;
        }
        if (howner) {
            head12 = howner->head12;
            h2 = howner->h2;
            h2.hi = (float*)dmalloc((size_t)V * 4, &dev_bytes);
            unsigned* w = (unsigned*)dmalloc(64, &dev_bytes);
            CU(cudaMemset(w, 0, 64));
            h2.thr = w;
            h2.done = w + 1;
            h2.ncand = w + 2;
            h2.best = (unsigned long long*)(w + 4);
        } else if (tps) {   // [ink-tp-dec1] the rank's vocab rows [v0, v1)
            ICHECK(head2, "TP: the two-stage head (INK_HEAD2=0 is not in the TP build)");
            head12 = up12((const uint16_t*)ue.p + (size_t)sh.v0 * H, sh.v1 - sh.v0, H);
        } else
            head12 = up12((const uint16_t*)ue.p, V, H);
        if (head2 && !howner) {
            const int V0 = tps ? sh.v0 : 0, VN = tps ? sh.v1 - sh.v0 : V;   // [ink-tp-dec1] the rank's rows
            std::vector<uint8_t> scr((size_t)VN * H), eb(VN);
            {   // threads over row ranges (review L: the encoder was single-threaded)
                const int nth = (int)std::max(1u, std::min(24u, std::thread::hardware_concurrency()));
                std::vector<std::thread> th;
                for (int i = 0; i < nth; i++) {
                    const size_t r0 = (size_t)VN * i / nth, r1 = (size_t)VN * (i + 1) / nth;
                    th.emplace_back([&, r0, r1] {
                        exp12_encode_screen((const uint16_t*)ue.p + (V0 + r0) * H, r1 - r0, H, scr.data() + r0 * H, eb.data() + r0);
                    });
                }
                for (auto& x : th) x.join();
            }
            h2.scr = upraw2<uint8_t>(scr.data(), scr.size());
            h2.seb = upraw2<uint8_t>(eb.data(), eb.size());
            h2.N = VN;
            h2.r0 = V0;
            h2.hi = (float*)dmalloc((size_t)V * 4, &dev_bytes);
            unsigned* w = (unsigned*)dmalloc(64, &dev_bytes);
            CU(cudaMemset(w, 0, 64));
            h2.thr = w;
            h2.done = w + 1;
            h2.ncand = w + 2;
            h2.best = (unsigned long long*)(w + 4);
            h2.sm = head12.sm;
            h2.idx = head12.idx;
            h2.meta = head12.meta;
            h2.fb = head12.fb;
        }
        if (hl.owns_lock()) hl.unlock();
        if (!tps) {
            dscr = h2.scr;
            dseb = h2.seb;
        }
        if (keep16) unemb = upraw<bf16>(ue, (size_t)V * H * 2);
        fprintf(stderr, "[ink] G15 planes (qkv, wo, unembed) %.2f GB, %d matrices round-trip checked\n", b12 / 1e9, verified12);
        if (!tps) tcr_selftest();
        const bool d8st = dense8 && (tps || L[0].qp8.sm);   // [ink-1c8] one card too (its INT8 planes: INK_1C8)
        if (d8st) d8_selftest();
        if (d8st) {   // [ink-pf8] the G15 copies of the self-test layers
            for (int l : D8ST) {
                free12(L[l].qp12);
                free12(tps ? L[l].woR : L[l].wo12);
            }
            dev_bytes -= d12st;
            b12 -= b12st;
            if (sh.rank == 0)
                fprintf(stderr, "[ink] dense8: %s read the INT8 planes (%d matrices round-trip checked), no G15 copy of qkv / wo; "
                                "G15 planes now %.2f GB\n", tps ? "prefill and decode" : "decode and prefill", verified8, b12 / 1e9);
        }
        if (tpc) tp_fit();
        else fit_memory();   // may turn the drafter off or shrink max_ctx (never fail on memory)
        if (dr_on) dr_load();
        fprintf(stderr, "[ink] weights on GPU %.2f GB\n", dev_bytes / 1e9);
    }
