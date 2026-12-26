// DSV4 engine: create(), part: layer split over the cards, layer weights. Lines 560-885 of load.cuh before the split.
// A piece of the body of create() in load.cuh, included inside the function in a fixed order; not a standalone
// header: it uses create()'s locals (E, o, st, pk, NC, XB, lb, t0, ldtl, can_peer, p2p_fail, hot_conv, ...).
    // ---- layer split (after the split-independent workspaces): maximize the smallest spare over the cards of
    // free - reserve - head (last card) - sum over its layers of (non-expert + must-be-resident experts)
    {
        std::vector<double> cap(NC);
        for (int k = 0; k < NC; k++) {
            DCK(cudaSetDevice(E->cards[k].dev));
            size_t fr, tot;
            DCK(cudaMemGetInfo(&fr, &tot));
            cap[k] = (double)fr - o.reserve_gb * 1e9 - (double)E->cards[k].keep_extra - (k == NC - 1 ? (double)MAXR * V * 4 : 0) -
                     (E->hsplit ? (double)V * D * 2 / NC : k == NC - 1 ? (double)V * D * 2 : 0);
            if (k == NC - 1 && o.dspark) cap[k] -= dspark_bytes(o);
            // R8 shares: the per-layer estimate counts a layer's full wq_b / wo_a / wo_b (117.4 MB) on its owner; with
            // the split the owner keeps 32.7 MB of it, every other card 42.3 MB, + 117 MB staging + rings (review r8 M1:
            // per layer count: share_correction, engine_plan.h)
        }
        std::vector<double> pre(NL + 1, 0);
        for (int l = 0; l < NL; l++) pre[l + 1] = pre[l] + lb[l];
        double best = -1e30;
        std::vector<int> cut;   // card k runs layers [cut[k], cut[k + 1])
        const bool per_layer = pre[NL] - std::accumulate(lb0.begin(), lb0.end(), 0.0) < 1e9;   // must-resident < 1 GB
        // review r8 M1: the attention-split correction of a card holding L layers
        auto acorr = [&](int L) { return E->asplit ? share_correction(NC, L, NL) : 0.0; };
        auto spare = [&](int k, int a, int b) { return cap[k] - acorr(b - a) - (pre[b] - pre[a]); };
        auto search = [&] {   // DSpark: its target layers 37..39 must sit on the last card (it starts at DS_T0 or before)
            // no must-resident set (every expert has a host copy): the pools are per layer, so balance slots per layer (R7-6)
            best = layer_cut(NC, NL, o.dspark ? DS_T0 : NL - 1,
                             [&](int k, int a, int b) { return per_layer ? spare(k, a, b) / (b - a) : spare(k, a, b); }, cut);
        };
        search();
        auto take_placement = [&] {   // the earlier run's split too (review M3: same layout across restarts)
            if (o.placement_in.empty()) return;
            Json pj = Json::parse(rd_file(o.placement_in));
            if (pj.has("split")) {
                if ((int)pj["split"].arr.size() != NC - 1) {
                    logf_("warning: the layer split of %s is for %zu cards, this run has %d: own split\n", o.placement_in.c_str(),
                          pj["split"].arr.size() + 1, NC);
                    return;
                }
                best = 1e300;
                for (int k = 1; k < NC; k++) cut[k] = (int)pj["split"][k - 1].i();
                for (int k = 0; k < NC; k++) best = std::min(best, spare(k, cut[k], cut[k + 1]));
            }
        };
        take_placement();
        double ne_last = 0;
        for (int l = cut[NC - 1]; l < NL; l++) ne_last += lb0[l];
        // review r6 M4 / r7 M5: the drafter leaves the last card less than 1 GB for expert slots beyond its non-expert
        // layers (must-resident experts may degrade to the lane, the drafter may not), or a loaded split puts a DSpark
        // target layer (37..39) off the last card: the model runs, DSpark off
        if (o.dspark && (cap[NC - 1] - acorr(NL - cut[NC - 1]) - ne_last < 1e9 || cut[NC - 1] > DS_T0)) {
            logf_("warning: DSpark needs %.2f GB on card %d that is not there (left for experts %.2f GB, split at %d): DSpark off\n",
                  dspark_bytes(o) / 1e9, NC - 1, (cap[NC - 1] - ne_last) / 1e9, cut[NC - 1]);
            E->o.dspark = 0;
            cap[NC - 1] += dspark_bytes(o);
            search();
            take_placement();
        }
        for (int k = 0; k < NC; k++) {
            Card& c = E->cards[k];
            c.l0 = cut[k];
            c.l1 = cut[k + 1];
            for (int l = c.l0; l < c.l1; l++) E->L[l].card = k;
            const double ld = pre[c.l1] - pre[c.l0];
            logf_("card %d: layers %d..%d, free %.2f GB, planned non-expert + must-resident %.2f GB, spare %.2f GB\n",
                  k, c.l0, c.l1 - 1, cap[k] / 1e9, ld / 1e9, (cap[k] - ld) / 1e9);
        }
        if (best <= 0)   // degrade: the must-resident experts that find no slot run from host RAM (FP4, checkpoint)
            logf_("WARNING: the pack's resident set does not fit (smallest spare %.2f GB): the lowest-ranked must-resident "
                  "experts get FP4 host copies from the checkpoint\n", best / 1e9);
    }
    ldtl("layer split");   // R24 [dsv4-r24-load] load timeline
    lk_load(E);   // [d14-200-i1-link] the ridge maps before the pool takes the free VRAM (off: returns at once)
    // ---- layer weights
    g_mtag = 3;
    for (int l = 0; l < NL; l++) {
        Layer& W = E->L[l];
        DCK(cudaSetDevice(E->cards[W.card].dev));
        std::string p = "layers." + std::to_string(l) + ".";
        std::string a = p + "attn.";
        // R10: [wq_a; wkv] in one allocation (one decode GEMV over both: same input), wq_a / wkv are views
        W.wqkv = up_f8_cat(st, a + "wq_a", a + "wkv");
        W.wq_a = W.wqkv;
        W.wq_a.N = QLR;
        W.wkv = W.wqkv;
        W.wkv.N = HD;
        W.wkv.w = W.wqkv.w + (size_t)QLR * W.wqkv.K;
        if (W.wqkv.sq) W.wkv.sq = W.wqkv.sq + (size_t)QLR * (W.wqkv.K / 32);
        else W.wkv.s = W.wqkv.s + (size_t)(QLR / 32) * (W.wqkv.K / 32);
        if (E->asplit) {   // R8: only the per-card shares are stored (below); prefill stages the full matrices
            auto shape = [&](const std::string& nm) {
                const TensorInfo& w = st.get(nm + ".weight");
                F8 f;
                f.N = (int)w.shape[0];
                f.K = (int)w.shape[1];
                return f;
            };
            W.wq_b = shape(a + "wq_b");
            W.wo_a = shape(a + "wo_a");
            W.wo_b = shape(a + "wo_b");
        } else {
            W.wq_b = up_f8(st, a + "wq_b");
            W.wo_a = up_f8(st, a + "wo_a");
            W.wo_b = up_f8(st, a + "wo_b");
        }
        W.q_norm = up_f32(st.get(a + "q_norm.weight"));
        W.kv_norm = up_f32(st.get(a + "kv_norm.weight"));
        W.sink = up_f32(st.get(a + "attn_sink"));
        W.attn_norm = up_f32(st.get(p + "attn_norm.weight"));
        W.ffn_norm = up_f32(st.get(p + "ffn_norm.weight"));
        const char* hk[2] = {"attn", "ffn"};
        for (int i = 0; i < 2; i++) {
            W.hc_fn[i] = up_f32(st.get(p + "hc_" + hk[i] + "_fn"));
            W.hc_scale[i] = up_f32(st.get(p + "hc_" + hk[i] + "_scale"));
            W.hc_base[i] = up_f32(st.get(p + "hc_" + hk[i] + "_base"));
        }
        if (is_kv_src(l)) {
            if (st.get(a + "compressor.wkv.weight").dtype == "Q8_0") {   // [dsv4-rel-q8]: GGUF compressor linears
                W.cq_wkv = up_q8(st.get(a + "compressor.wkv.weight"));
                if (W.ratio > 1) W.cq_wgate = up_q8(st.get(a + "compressor.wgate.weight"));
            } else {
                W.c_wkv = up_bf16(st.get(a + "compressor.wkv.weight"));
                if (W.ratio > 1) W.c_wgate = up_bf16(st.get(a + "compressor.wgate.weight"));
            }
            W.c_norm = up_f32(st.get(a + "compressor.norm.weight"));
            W.i_wk = up_bf16(st.get(a + "indexer.wk.weight"));
            W.i_knorm = up_f32(st.get(a + "indexer.k_norm.weight"));
        }
        if (is_idx_src(l)) {
            W.i_wq_b = up_f8(st, a + "indexer.wq_b");
            W.i_wproj = up_bf16(st.get(a + "indexer.weights_proj.weight"));
        }
        std::string f = p + "ffn.";
        W.gate_w = up_bf16(st.get(f + "gate.weight"));
        W.gate_b = up_f32(st.get(f + "gate.bias"));
        if (E->img_st) W.gate_bv = img_bias(E, l);   // [dsv4-images]
        W.sh_w1 = up_f8_cat(st, f + "shared_experts.w1", f + "shared_experts.w3");   // R8: [w1; w3] one GEMV
        W.sh_w2 = up_f8(st, f + "shared_experts.w2");
        if (is_engram(l)) {
            W.e_wkv = up_f8(st, p + "engram.wkv");
            if (st.has(p + "engram.qk")) {   // [dsv4-rel-gguf]: the GGUF stores the product q x k (F32, = ours bitwise)
                const TensorInfo& t = st.get(p + "engram.qk");
                DCHECK(t.dtype == "F32" && t.nbytes == (size_t)HC * D * 4, "engram gate %s %zu", t.dtype.c_str(), t.nbytes);
                W.e_qk = up_f32(t);
            } else {
            const TensorInfo& q = st.get(p + "engram.q_weight");
            const TensorInfo& kk = st.get(p + "engram.k_weight");
            std::vector<float> qk((size_t)HC * D);
            for (size_t i = 0; i < qk.size(); i++) {
                uint32_t a1 = (uint32_t)((const uint16_t*)q.data)[i] << 16, b1 = (uint32_t)((const uint16_t*)kk.data)[i] << 16;
                float fa, fb;
                memcpy(&fa, &a1, 4);
                memcpy(&fb, &b1, 4);
                qk[i] = fa * fb;
            }
            W.e_qk = (float*)dmalloc(qk.size() * 4);
            DCK(cudaMemcpy(W.e_qk, qk.data(), qk.size() * 4, cudaMemcpyHostToDevice));
            }
        }
        g_mtag = 5;
        kv_alloc(E, W, true);   // [dsv4-rel2-p1]
        g_mtag = 10;
        W.d_slot = (int*)dmalloc(NE * 4);
        W.h_slot.assign(NE, -1);
        DCK(cudaMemset(W.d_slot, 0xff, NE * 4));
        for (int k = 0; k < NC; k++) {   // R9: local slot tables on every card (the owner's only without the split)
            if (k != W.card && !E->xsplit) continue;
            DevGuard dg(E->cards[k].dev);
            W.d_ls[k] = (int*)dmalloc(NE * 4);
            DCK(cudaMemset(W.d_ls[k], 0xff, NE * 4));
        }
        if (E->psplit)
            for (int k = 0; k < NC; k++) {   // R16: local pool tables on every card
                DevGuard dg(E->cards[k].dev);
                W.d_dls[k] = (int*)dmalloc(NE * 4);
                DCK(cudaMemset(W.d_dls[k], 0xff, NE * 4));
            }
        W.d_dslot = (int*)dmalloc(NE * 4);
        W.h_dslot.assign(NE, -1);
        DCK(cudaMemcpy(W.d_dslot, W.h_dslot.data(), NE * 4, cudaMemcpyHostToDevice));
        W.score.assign(NE, 0.f);
        W.score_t.assign(NE, 0);
        W.miss_t.assign(NE, -1000000);
        W.hx.assign(NE, nullptr);
        g_mtag = 3;
    }
    ldtl("layer weights");   // R24 [dsv4-r24-load] load timeline
    g_mtag = 4;
    if (E->asplit) {   // R8: attention shares (engine_plan.h; 3 cards: owner 2 wo_a groups, the others 3; wo_b rows 1696 / 1728 / 1696)
        auto view = [](const F8& f, int r0, int nr) {
            F8 v = f;
            v.w = f.w + (size_t)r0 * f.K;
            if (f.sq) v.sq = f.sq + (size_t)r0 * (f.K / 32);
            else v.s = f.s + (size_t)(r0 / 32) * (f.K / 32);
            v.N = nr;
            return v;
        };
        auto rows = [&](const std::string& name, int r0, int nr) {   // own copy of rows [r0, r0 + nr) of an FP8 weight
            if (st.get(name + ".weight").dtype == "Q8_0") return up_q8(st.get(name + ".weight"), r0, nr);
            const TensorInfo& w = st.get(name + ".weight");
            const TensorInfo& s = st.get(name + ".scale");
            F8 f;
            f.N = nr;
            f.K = (int)w.shape[1];
            size_t wb = (size_t)nr * f.K, sb = (size_t)(nr / 32) * (f.K / 32);
            uint8_t* dw = (uint8_t*)dmalloc(wb);
            uint8_t* ds = (uint8_t*)dmalloc(sb);
            DCK(cudaMemcpy(dw, (const uint8_t*)w.data + (size_t)r0 * f.K, wb, cudaMemcpyHostToDevice));
            DCK(cudaMemcpy(ds, (const uint8_t*)s.data + (size_t)(r0 / 32) * (f.K / 32), sb, cudaMemcpyHostToDevice));
            f.w = dw;
            f.s = ds;
            return f;
        };
        const AttnShares sh = attn_shares(NC, OG, D);
        for (int l = 0; l < NL; l++) {
            Layer& W = E->L[l];
            int order[MAXCARDS];
            share_order(NC, W.card, order);
            for (int i = 0; i < NC; i++) {
                const int k = order[i];
                Layer::AShare& A = W.ash[k];
                A.g0 = sh.g0[i];
                A.ng = sh.ng[i];
                A.n0 = sh.n0[i];
                A.nn = sh.nn[i];
                DCHECK(A.ng > 0 && A.ng <= woa_max(NC) && A.nn > 0 && A.nn <= wob_max(NC), "attention share of card %d", k);
                std::string a = "layers." + std::to_string(l) + ".attn.";
                DCK(cudaSetDevice(E->cards[k].dev));
                (void)view;
                A.wq_b = rows(a + "wq_b", A.g0 * AT_HG * HD, A.ng * AT_HG * HD);   // each matrix stored once over the cards
                A.wo_a = rows(a + "wo_a", A.g0 * OLR, A.ng * OLR);
                A.wo_b = rows(a + "wo_b", A.n0, A.nn);
                if (i == 0) A.sink = W.sink;
                else {
                    A.sink = up_f32(st.get(a + "attn_sink"));
                    A.ring = (bf16*)dmalloc((size_t)ARING * HD * 2);
                }
            }
            DCHECK(sh.g0[NC - 1] + sh.ng[NC - 1] == OG && sh.n0[NC - 1] + sh.nn[NC - 1] == D, "attention shares");
        }
    }
    ldtl("attention shares");   // R24 [dsv4-r24-load] load timeline
    g_mtag = 6;
    for (int k = 0; k < NC; k++) {   // R17: FP8 GEMV x staging up to 96 KB of shared memory on every card
        DevGuard dg(E->cards[k].dev);
        int optin = 0;   // R18 (review r17 L5): the device must allow it (sm_86: 99 KB; sm_75 / sm_89 differ)
        DCK(cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, E->cards[k].dev));
        DCHECK(optin >= F8_SMEM_MAX, "card %d allows %d B of shared memory per block, the FP8 GEMV staging needs %d: "
               "rebuild with -DF8_SMEM_MAX=%d", k, optin, F8_SMEM_MAX, 48 * 1024);
        f8_smem_init();
        if (E->gm && !E->cards[k].d_di8) {   // [dsv4-rel-q8]: every card runs Q8_0 linears on int8 x (main + side stream halves)
            Card& ck = E->cards[k];
            ck.d_di8 = (int8_t*)dmalloc((size_t)2 * MAXR * NH * HD);
            ck.d_di8s = (float*)dmalloc((size_t)2 * MAXR * NH * HD / 32 * 4);
            i8_smem_init();
        }
        DCK(cudaGetLastError());
    }
    {   // head, final norm on the last card
        Card& c = E->cards[NC - 1];
        DCK(cudaSetDevice(c.dev));
        const TensorInfo& h = st.get("head.weight");
        const bool hq8 = h.dtype == "Q8_0";   // [dsv4-rel-q8]: the GGUF head (half the bytes of BF16)
        if (E->hsplit) {   // R9: equal rows per card (multiples of 8 = the GEMV's rows per block)
            for (int k = 0; k <= NC; k++) E->hr[k] = head_row(NC, k, V);
            for (int k = 0; k < NC; k++) {
                DevGuard dg(E->cards[k].dev);
                if (hq8) E->head_qk[k] = up_q8(h, E->hr[k], E->hr[k + 1] - E->hr[k]);
                else {
                    size_t nb = (size_t)(E->hr[k + 1] - E->hr[k]) * D * 2;
                    E->head_k[k] = (bf16*)dmalloc(nb);
                    DCK(cudaMemcpy(E->head_k[k], (const char*)h.data + (size_t)E->hr[k] * D * 2, nb, cudaMemcpyHostToDevice));
                }
                E->cards[k].d_hx = (float*)dmalloc((size_t)MAXR * D * 4);
                // R10: own vocab slice (graph head); [dsv4-rel-q8] Q8_0: MAXR rows (the slices are computed locally,
                // then copied as whole rows into the last card's logits)
                if (k < NC - 1) E->cards[k].d_logits = (float*)dmalloc((size_t)(hq8 ? MAXR : 1) * V * 4);
                DCK(cudaEventCreateWithFlags(&E->ev_hd[k], cudaEventDisableTiming));
            }
            DCK(cudaEventCreateWithFlags(&E->ev_hx, cudaEventDisableTiming));
            logf_("output head split over the cards: rows");   // (R23, review r23 L8: the cards there are)
            for (int k = 0; k < NC; k++) logf_(" %s%d", k ? "/ " : "", E->hr[k + 1] - E->hr[k]);
            logf_("\n");
        } else if (hq8) E->head_q = up_q8(h);
        else {
            E->head = (bf16*)dmalloc(h.nbytes);
            DCK(cudaMemcpy(E->head, h.data, h.nbytes, cudaMemcpyHostToDevice));
        }
        E->fnorm = up_f32(st.get("norm.weight"));
        for (size_t k = 0; k < E->cards.size(); k++) {
            DevGuard dg(E->cards[k].dev);
            DCK(cudaEventCreateWithFlags(&E->ev_probe[k], cudaEventDisableTiming));
        }
        c.d_logits = (float*)dmalloc((size_t)MAXR * V * 4);
        const TensorInfo& em = st.get("embed.weight");
        if (em.dtype == "Q8_0") {   // [dsv4-rel-q8]
            DCHECK(em.nbytes == (size_t)V * (D / 32) * 34, "embed.weight Q8_0 size");
            E->embed_q = (const uint8_t*)em.data;
            // ([dsv4-pf10-embra]: the table's readahead is issued at the end of create(), after the seeding's DONTNEED)
        } else {
            DCHECK(em.nbytes == (size_t)V * D * 2, "embed.weight size");
            E->embed = (const bf16*)em.data;
        }
        DCK(cudaHostAlloc(&E->h_emb, (size_t)o.chunk * D * 2, cudaHostAllocPortable | cudaHostAllocMapped));   // R17: decode rows read in place
        if (o.dspark) {
            E->h_noise.resize(D);
            emb_row(E, DS_NOISE, E->h_noise.data());
            g_mtag = 7;
            load_dspark(E);
            g_mtag = 6;
        }
    }
    ldtl("head");
    logf_("load timeline (s): %s\n", ldtl_s.c_str());
    logf_("non-expert weights loaded in %.1f s\n", ms_since(t0) / 1e3);
    g_mtag = 8;
