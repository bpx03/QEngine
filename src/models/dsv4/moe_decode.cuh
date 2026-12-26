// DSV4 engine: MoE decode. Lines 10378-10840 of src/dsv4/dsv4.cu before the R5 split.
// Holds: comb_post, moe_decode, moe_process.
// A piece of engine.cu, included there inside namespace dsv4 after tier_slots.cuh; not a standalone header.
// [dsv4-dec7-combh] the combine + FFN post after the lane: 4 columns per thread (16-byte loads of the host-mapped lane
// rows, 4x fewer blocks polling the flag; bit-identical); DSV4_NOCPV=1 = the old one-column kernel
static const bool E_cpv_off = getenv("DSV4_NOCPV") != nullptr;
// [dsv4-200-cp1] one host poller + a device flag (dflag: the card's [NL x 16] ints, nullptr = off); default on since
// [d14-defaults] (bit-identical), DSV4_CP1=0 = the old all-blocks poll
static const bool E_cp1_on = seedtier::env_switch(getenv("DSV4_CP1"), true);
static void comb_post(cudaStream_t st, const float* y, const float* ycold, const int* yflag, int seq, const float* shared,
                      int R, float* out, float* h, const float* post, const float* comb, int* dflag = nullptr) {
    if (E_cp1_on && dflag && !E_cpv_off) {
        k_moe_comb_post_v1<4><<<cdiv((size_t)R * D / 4, 256), 256, 0, st>>>(y, ycold, yflag, seq, shared, R, out, h, post,
                                                                            comb, dflag);
        return;
    }
    if (E_cpv_off) k_moe_comb_post<<<cdiv((size_t)R * D, 256), 256, 0, st>>>(y, ycold, yflag, seq, shared, R, out, h, post, comb);
    else k_moe_comb_post_v<4><<<cdiv((size_t)R * D / 4, 256), 256, 0, st>>>(y, ycold, yflag, seq, shared, R, out, h, post, comb);
}
static void moe_decode(Engine* E, Card& c, Layer& W, int l, int R) {
    cudaStream_t st = c.st;
    auto t0 = clk::now();
    if (E->o.dyn && !tl_cap && !E->dyn_bnd.load(std::memory_order_relaxed)) dyn_apply(E, c, W);   // R10 graph / R11 eager one row: at the step boundary
    float* logits = c.f32tmp2;
    lin32(c, W.gate_w, NE, D, c.x, D, R, logits, NE);
    if (g_rec_dx && R == 1) k_rec<<<D / 256, 256, 0, st>>>(c.x, g_rec_dx + (((size_t)(tl_rec_s % REC_T) * NL + l) * 2) * D);
    int* rids = (int*)c.d_rpack;
    float* rw = (float*)(rids + MAXR * TOPK);
    float* xq = rw + MAXR * TOPK;
    const bool ra = E->ra_on;
    char* hrp = ra ? E->h_rp[l] : c.h_rpack;
    if (ra && !E_rp_off && !E->img_on) {   // ([dsv4-images]: k_route knows the bias of images) R10: routing + q_fp8 + the host pack (mapped writes) + flag in one launch (bit-identical)
        char* drp = E->d_rp[l];
        k_route_pub<<<route_pub_grid(R, true), 384, 0, st>>>(
            logits, W.gate_b, R, c.x, rids, rw, xq, (int*)drp, (float*)(drp + (size_t)MAXR * TOPK * 4),
            (float*)(drp + (size_t)MAXR * TOPK * 8), c.d_cnt, E->d_rflag + l * 16, kseq(E), W.d_slot, E->o.car_margin,
            (c.ndyn || E->psplit) ? W.d_dslot : nullptr, E->o.drop_w, g_xh16, nullptr, nullptr, nullptr);
    } else {
    k_route<<<cdiv((size_t)R * 32, 256), 256, 0, st>>>(logits, W.gate_b, R, rids, rw, W.d_slot, E->o.car_margin,
                                                        (c.ndyn || E->psplit) ? W.d_dslot : nullptr, E->o.drop_w, img_mask(E, c, 0), W.gate_bv);
    q_fp8(st, c.x, D, R, D, xq, D, nullptr, 0);
    DCK(cudaMemcpyAsync(hrp, c.d_rpack, (size_t)MAXR * TOPK * 8 + (size_t)R * D * 4, cudaMemcpyDeviceToHost, st));
    if (ra || pred_on(E, R))   // routing pack landed (run-ahead: host wakes; else the prefetch stops)
        k_flag<<<1, 1, 0, st>>>(E->d_rflag + l * 16, kseq(E));
    }
    const bool early = ra && early_on(E, l + 1, R);
    // [d14-200-i1-link] layer l+1's logits for the link lane's pull thread (ridge map on this card, or the router itself)
    const bool lkp = ra && lk_on_shape(E, l + 1, R);
    if (early || lkp) {   // R11: layer l+1's router on this layer's FFN input, beside the expert phase (the GPU waits for the lane)
        const Layer& W2 = E->L[l + 1];
        cudaStream_t s2 = c.st2;
        const bf16* gw = lkp && E->lk->dW[l + 1] ? E->lk->dW[l + 1] : W2.gate_w;
        DCK(cudaEventRecord(c.ev_e0, st));
        DCK(cudaStreamWaitEvent(s2, c.ev_e0, 0));
        switch (R) {   // ([dsv4-dec1-pfmr]: R rows with DSV4_EARLYMR)
            case 1: k_gemv_f32k<1, 4><<<cdiv(NE, 2), 256, 0, s2>>>(gw, NE, D, c.x, D, c.d_elg, NE); break;
            case 2: k_gemv_f32k<2, 4><<<cdiv(NE, 2), 256, 0, s2>>>(gw, NE, D, c.x, D, c.d_elg, NE); break;
            case 3: k_gemv_f32k<3, 4><<<cdiv(NE, 2), 256, 0, s2>>>(gw, NE, D, c.x, D, c.d_elg, NE); break;
            case 4: k_gemv_f32k<4, 4><<<cdiv(NE, 2), 256, 0, s2>>>(gw, NE, D, c.x, D, c.d_elg, NE); break;
            case 5: k_gemv_f32k<5, 4><<<cdiv(NE, 2), 256, 0, s2>>>(gw, NE, D, c.x, D, c.d_elg, NE); break;
            default: k_gemv_f32k<6, 4><<<cdiv(NE, 2), 256, 0, s2>>>(gw, NE, D, c.x, D, c.d_elg, NE); break;
        }
        if (lkp)   // + the ridge bias (in place: the prefetch's routing below reads the same logits), to the host, flag
            lkdev::k_link_pub<<<1, NE, 0, s2>>>(c.d_elg, E->lk->dW[l + 1] ? E->lk->db[l + 1] : nullptr, R,
                                                E->lk->d_lz + (size_t)(l + 1) * PRED_ROWS * NE, E->lk->d_lzf + (l + 1) * 16, kseq(E));
        if (early)
        k_route_pub<<<route_pub_grid(R, false), 384, 0, s2>>>(c.d_elg, W2.gate_b, R, nullptr, c.d_epid, c.d_epw, nullptr,
                                                              E->d_hpred2 + (l + 1) * PRED_STRIDE, nullptr, nullptr,
                                                              c.d_cnt + 1, E->d_pflag2 + (l + 1) * 16, kseq(E), W2.d_slot,
                                                              E->o.car_margin, (c.ndyn || E->psplit) ? W2.d_dslot : nullptr, E->o.drop_w);
        DCK(cudaEventRecord(c.ev_e1, s2));
    }
    const bool lkl = ra && lk_on_shape(E, l, R);   // [d14-200-i1-link] this layer has pulls: patch / revert the pool tables
    const int* h_ids = (const int*)hrp;
    const float* h_w = (const float*)(h_ids + MAXR * TOPK);
    const float* h_xq = h_w + MAXR * TOPK;
    if (E->tm && !ra) DCK(cudaEventRecord(c.tp1, st));   // before ev_route: complete when the host wakes up
    if (R <= MAXR) PP(l, 8, st);
    if (!tl_cap) DCK(cudaEventRecord(c.ev_route, st));
    // R17: the shared expert on the side stream beside the routed experts (it needs only c.x); joined before the combine.
    // R18 (review r17 L8 / L11): one body for both streams; the fork comes after the X4 push to the other cards
    const bool shs = !E_shs_off;
    auto shared_expert = [&](cudaStream_t ss) {
        linq(c, W.sh_w1, c.x, D, R, c.d_shg, 2 * INTER, 0, R == 1 && !E_hcf_off ? c.d_xqs : nullptr,
             ss == st ? nullptr : ss);   // [w1; w3]: g in columns 0 .. 2303, u in 2304 .. 4607 (R10: x quantized by mHC)
        k_glu_rows<<<cdiv((size_t)R * INTER, 256), 256, 0, ss>>>(c.d_shg, c.ones, R, c.d_shg + (size_t)R * 2 * INTER);
        linq(c, W.sh_w2, c.d_shg + (size_t)R * 2 * INTER, INTER, R, c.d_shy, D, 0, nullptr, ss == st ? nullptr : ss);
    };
    // GPU: hot experts + shared expert (queued now, run while the CPU works)
    const size_t XB = expert_bytes(XF_FP4);
    const int* ls = W.d_ls[W.card];
    const unsigned xtag = (E->xseq * 64u + (unsigned)l) * 8u + 4u;   // X4 (x / ids / w), X5 = + 1 (choice rows)
    const int* dls = E->psplit ? W.d_dls[W.card] : W.d_dslot;   // R16: the owner's pool table (local slot indices)
    if (E->xsplit || E->psplit) {   // R9: x / ids / w to the other cards first (their experts start ~5 us later)
        XSeg g4 = xseg({{xq, D, D, 0, -1}, {rids, TOPK, TOPK, 0, -1}, {rw, TOPK, TOPK, 0, -1}});
        PeerDst dst;
        for (int j = 0; j < (int)E->cards.size(); j++)
            if (j != W.card) dst.add(E->cards[j].rx4);
        xpush_all(c, g4, R, dst, xtag);
    }
    if (shs) {
        DCK(cudaEventRecord(c.ev_s0, st));
        DCK(cudaStreamWaitEvent(c.st2, c.ev_s0, 0));
        shared_expert(c.st2);
        DCK(cudaEventRecord(c.ev_s1, c.st2));
    }
    // advisor H2 / H3: in GGUF mode with no static FP4 slot on this card the FP4 gate / up writes nothing (every choice
    // has no slot) and the FP4 down only zero-fills d_yx: skipped, the zero-fill as one memset (same zero bits)
    const bool nofp4 = E->gg && c.used_slots == 0 && !E->xsplit;
    if (nofp4) {
    } else k_moe_gemv5<8><<<dim3(2 * INTER / 64, TOPK * R), 256, 0, st>>>(xq, 0, rids, ls, c.slots, XB, c.d_gu);   // round 5: coalesced
    if (E->xsplit) {   // R9: the other cards run their slots' experts of this layer on a copy of xq / ids / w
        for (int j = 0; j < (int)E->cards.size(); j++) {
            if (j == W.card) continue;
            Card& k = E->cards[j];
            DevGuard dg(k.dev);
            int* kids = (int*)k.d_rpack;
            float* kw = (float*)(kids + MAXR * TOPK);
            float* kxq = kw + MAXR * TOPK;
            xpull(k, xseg({{kxq, D, D, 0, -1}, {kids, TOPK, TOPK, 0, -1}, {kw, TOPK, TOPK, 0, -1}}), R, k.rx4, xtag);
            const int* kls = W.d_ls[j];
            k_moe_gemv5<8><<<dim3(2 * INTER / 64, TOPK * R), 256, 0, k.st>>>(kxq, 0, kids, kls, k.slots, XB, k.d_gu);
            if (!E_gluq_off)   // R10: GLU + q_fp8 in one launch
                k_moe_glu_q<<<cdiv((size_t)R * TOPK * INTER, 256), 256, 0, k.st>>>(k.d_gu, kw, kids, kls, R, k.d_hh, nullptr);
            else {
            k_moe_glu<<<cdiv((size_t)R * TOPK * INTER, 256), 256, 0, k.st>>>(k.d_gu, kw, kids, kls, R, k.d_hh, nullptr);
            q_fp8(k.st, k.d_hh, INTER, R * TOPK, INTER, k.d_hh, INTER, nullptr, 0);
            }
            k_moe_gemv5<8><<<dim3(D / 64, TOPK * R), 256, 0, k.st>>>(k.d_hh, 1, kids, kls, k.slots, XB, k.d_yx);
            k_ypush<<<R * TOPK, 256, 0, k.st>>>(kids, kls, k.d_yx, c.rx5 + (size_t)j * MAXR * TOPK * YW,
                                                 c.rx5h + (size_t)j * MAXR * TOPK, xtag + 1);
        }
    }
    const size_t XB3 = expert_bytes(pool_fmt(E, l));   // review r16 L1: the layer's slot stride
    if (E->psplit) {   // R16: the other cards run their pool experts of this layer on a copy of xq / ids / w
        for (int j = 0; j < (int)E->cards.size(); j++) {
            if (j == W.card) continue;
            Card& k = E->cards[j];   // (a card without pool slots still answers X5: empty table)
            DevGuard dg(k.dev);
            int* kids = (int*)k.d_rpack;
            float* kw = (float*)(kids + MAXR * TOPK);
            float* kxq = kw + MAXR * TOPK;
            xpull(k, xseg({{kxq, D, D, 0, -1}, {kids, TOPK, TOPK, 0, -1}, {kw, TOPK, TOPK, 0, -1}}), R, k.rx4, xtag);
            const int* kdl = W.d_dls[j];
            const bool lkj = lkl && lk_card_on(E, l, j);   // review H3: only cards with a ring patch
            if (lkj)   // [d14-200-i1-link] this card's pulls into its table; wait for the routed ones to land
                lkdev::k_link_apply<<<1, 32, 0, k.st>>>(W.d_dls[j], E->lk->d_it + l * linklane::IW, kseq(E), j, kids, R * TOPK,
                                                        E->lk->d_land[j], E->lk->d_pat[j] + l * linklane::MAXN);
            if (E->gg) gg_moe(E, j, l, 0, kxq, kids, kdl, k.d_gu, R, k.st);   // R16 [dsv4-gguf-iq]
            else
            k_moe_m23w<2><<<dim3(2 * INTER / M23_RPB, TOPK * R), 256, 0, k.st>>>(kxq, 0, kids, kdl, pool_base(E, k, l), XB3, k.d_cb, k.d_gu);
            if (!E_gluq_off)   // review r16 L3: the same off-switch as the owner and the R9 remote path
                k_moe_glu_q<<<cdiv((size_t)R * TOPK * INTER, 256), 256, 0, k.st>>>(k.d_gu, kw, kids, kdl, R, k.d_hh, nullptr);
            else {
                k_moe_glu<<<cdiv((size_t)R * TOPK * INTER, 256), 256, 0, k.st>>>(k.d_gu, kw, kids, kdl, R, k.d_hh, nullptr);
                q_fp8(k.st, k.d_hh, INTER, R * TOPK, INTER, k.d_hh, INTER, nullptr, 0);
            }
            if (E->gg) gg_moe(E, j, l, 1, k.d_hh, kids, kdl, k.d_yx, R, k.st);
            else
            k_moe_m23w<3><<<dim3(D / M23_RPB, TOPK * R), 256, 0, k.st>>>(k.d_hh, 1, kids, kdl, pool_base(E, k, l), XB3, k.d_cb, k.d_yx);
            k_ypush<<<R * TOPK, 256, 0, k.st>>>(kids, kdl, k.d_yx, c.rx5 + (size_t)j * MAXR * TOPK * YW,
                                                 c.rx5h + (size_t)j * MAXR * TOPK, xtag + 1);
            xgate_push(k, c.rx5h + (size_t)j * MAXR * TOPK, xtag + 1);
            xlog(k, "expert rows push", xtag + 1);
            if (lkj)   // [d14-200-i1-link] after the last reader of the table (k_ypush): pulls out, slots released
                lkdev::k_link_revert<<<1, 32, 0, k.st>>>(W.d_dls[j], E->lk->d_pat[j] + l * linklane::MAXN,
                                                         E->lk->d_rel + (j * NL + l) * 16, kseq(E));
        }
    }
    const bool lko = lkl && E->gg && E->psplit && lk_card_on(E, l, W.card);   // [d14-200-i1-link] the owner's own pulls (review H3)
    if (lko)
        lkdev::k_link_apply<<<1, 32, 0, st>>>(W.d_dls[W.card], E->lk->d_it + l * linklane::IW, kseq(E), W.card, rids, R * TOPK,
                                              E->lk->d_land[W.card], E->lk->d_pat[W.card] + l * linklane::MAXN);
    xlog(c, "own: before the gate GEMV", xtag);
    if (c.ndyn && E->gg)   // R16 [dsv4-gguf-iq]: Maya-S's own bytes (dls: local slot indices of this card)
        gg_moe(E, W.card, l, 0, xq, rids, dls, c.d_gu, R, st);
    else if (c.ndyn && pool_fmt(E, l) == XF_M23)   // R16: Maya-budget pool
        k_moe_m23w<2><<<dim3(2 * INTER / M23_RPB, TOPK * R), 256, 0, st>>>(xq, 0, rids, dls, pool_base(E, c, l), XB3, c.d_cb,
                                                                            c.d_gu);   // R16 v2 (k_moe_m23: v1)
    else if (c.ndyn)
        k_moe_cb3<8><<<dim3(2 * INTER / 32, TOPK * R), 256, 0, st>>>(xq, 0, rids, W.d_dslot, c.dpool, XB3, c.d_cb,
                                                                     c.d_gu);
    xlog(c, "own: gate GEMV", xtag);
    if (!E_gluq_off)
        k_moe_glu_q<<<cdiv((size_t)R * TOPK * INTER, 256), 256, 0, st>>>(c.d_gu, rw, rids, ls, R, c.d_hh,
                                                                          c.ndyn ? dls : nullptr);
    else {
    k_moe_glu<<<cdiv((size_t)R * TOPK * INTER, 256), 256, 0, st>>>(c.d_gu, rw, rids, ls, R, c.d_hh,
                                                                    c.ndyn ? dls : nullptr);
    q_fp8(st, c.d_hh, INTER, R * TOPK, INTER, c.d_hh, INTER, nullptr, 0);
    }
    xlog(c, "own: GLU", xtag);
    if (nofp4) DCK(cudaMemsetAsync(c.d_yx, 0, (size_t)R * TOPK * D * sizeof(float), st));
    else k_moe_gemv5<8><<<dim3(D / 64, TOPK * R), 256, 0, st>>>(c.d_hh, 1, rids, ls, c.slots, XB, c.d_yx);
    xlog(c, "own: zero fill", xtag);
    if (c.ndyn && E->gg)
        gg_moe(E, W.card, l, 1, c.d_hh, rids, dls, c.d_yx, R, st);
    else if (c.ndyn && pool_fmt(E, l) == XF_M23) {
        DCHECK(!E->gg, "moe_decode: the M23 down GEMV on a GGUF pool (layer %d)", l);   // review H1 guard
        k_moe_m23w<3><<<dim3(D / M23_RPB, TOPK * R), 256, 0, st>>>(c.d_hh, 1, rids, dls, pool_base(E, c, l), XB3, c.d_cb, c.d_yx);
    } else if (c.ndyn) {   // after the FP4 down (which zeroes the non-static rows)
        DCHECK(!E->gg, "moe_decode: the cb3 down GEMV on a GGUF pool (layer %d)", l);   // review H1 guard
        k_moe_cb3<2><<<dim3(D / 128, TOPK * R), 256, 0, st>>>(c.d_hh, 1, rids, W.d_dslot, c.dpool, XB3, c.d_cb, c.d_yx);
    }
    // [d14-200-i1-link] review H1: the revert comes after the whole down chain (it had split the gg / M23 / cb3
    // else-chain, so with the flag off the cb3 down also ran on the GGUF pool)
    if (lko)   // after the owner's last reader of its table (the down GEMV)
        lkdev::k_link_revert<<<1, 32, 0, st>>>(W.d_dls[W.card], E->lk->d_pat[W.card] + l * linklane::MAXN,
                                               E->lk->d_rel + (W.card * NL + l) * 16, kseq(E));
    xlog(c, "own: down GEMV", xtag);
    if (shs) DCK(cudaStreamWaitEvent(st, c.ev_s1, 0));
    else shared_expert(st);
    xlog(c, "own: shared expert", xtag);
    if (E->xsplit || E->psplit) {   // R9: the other cards' choice rows into d_yx (their rows here are zero: not in this card's table)
        const int nc = (int)E->cards.size();
        int sd[MAXCARDS] = {-1, -1}, ns = 0;
        for (int j = 0; j < nc; j++)
            if (j != W.card) {
                sd[ns++] = j;
                if (E->psplit) xgate_pull(c, c.rx5h + (size_t)j * MAXR * TOPK, xtag + 1);
            }
        if (ns <= 2) k_ypull<<<R * TOPK, 256, 0, st>>>(c.rx5, c.rx5h, MAXR * TOPK, sd[0], sd[1], xtag + 1, c.d_yx);
        else k_ypull_n<<<R * TOPK, 256, 0, st>>>(c.rx5, c.rx5h, MAXR * TOPK, nc, W.card, xtag + 1, c.d_yx);
        xlog(c, "expert rows pull", xtag + 1);
    }
    if (R <= MAXR) PP(l, 9, st);
    if (early || lkp) DCK(cudaStreamWaitEvent(st, c.ev_e1, 0));   // c.x and the side stream's buffers are reused next layer
    if (ra) {   // the combine waits on the GPU for the CPU lane's result: the host continues enqueueing
        if (!E_hcf_off)   // R10: + the FFN post (h update) in the same launch
            comb_post(st, c.d_yx, E->d_hy[l], E->d_yflag + l * 16, kseq(E), c.d_shy, R, c.ao, c.h, c.fpost, c.fcomb,
                      c.d_cpflag ? c.d_cpflag + l * 16 : nullptr), xlog(c, "combine after the CPU lane", xtag);
        else
        k_moe_comb_wait<<<cdiv((size_t)R * D, 256), 256, 0, st>>>(c.d_yx, E->d_hy[l], E->d_yflag + l * 16, kseq(E),
                                                                   c.d_shy, R, c.ao);
        return;
    }
    // host: wait for the routing, run the cold experts
    std::vector<int> pref;   // prefetched cold experts (statistics)
    NvR* nvw = new NvR("route wait");
    if (pred_on(E, R)) {
        auto tw = clk::now();
        hspin(E, E->pflag + l * 16, E->seq, "predicted ids");
        std::atomic_thread_fence(std::memory_order_acquire);
        if (E->tm) E->tm->pf_wait += ms_since(tw);
        CpuJob xs[TOPK];
        int nx = pred_pick(E, W, l, R, xs, pref);
        if (nx) E->lane.prefetch(nx, xs, E->rflag + l * 16, E->seq);
    }
    DCK(cudaEventSynchronize(c.ev_route));
    delete nvw;
    NvR* nvl = new NvR("lane");
    auto t1 = clk::now();
    if (E->tm) {
        float ms = 0.f;
        DCK(cudaEventElapsedTime(&ms, c.tp0, c.tp1));
        E->tm->gpu_attn += ms;
    }
    E->jobs.clear();
    for (int r = 0; r < R; r++)
        for (int k = 0; k < TOPK; k++) {
            int e = h_ids[r * TOPK + k];
            if (E->o.drop_w > 0 && h_w[r * TOPK + k] == 0.f) continue;   // R8 adaptive top-k: left out
            if (W.h_slot[e] >= 0) {
                if (E->tm && E->dyn_fp4 && W.inpool[e]) E->tm->ndyn++;
                continue;
            }
            if (W.h_dslot[e] >= 0) {
                if (E->tm) E->tm->ndyn++;
                continue;
            }
            bool again = false;   // host bytes: an expert shared by rows of a pass is read once (lane groups by expert)
            const CpuJob J0 = lane_job(E, W, e, r, h_w[r * TOPK + k]);
            for (const CpuJob& J : E->jobs) again |= J.base == J0.base;
            E->jobs.push_back(J0);
            if (E->tm && !again) { const double xb_ = expert_bytes((XFmt)W.hfmt[e]); E->tm->host_bytes += xb_; E->tm->lane_bytes += xb_; E->tm->nucold++; E->tm->nnat += J0.nat[0] != nullptr; }
        }
    if (!E->jobs.empty()) {
        E->lane.run(R, h_xq, (int)E->jobs.size(), E->jobs.data(), c.h_y);
        if (E->tm && E->sp) { E->tm->host_bytes -= E->lane.last_saved; E->tm->lane_bytes -= E->lane.last_saved; }   // [d14-200-s1t7-wire]
    } else {
        E->lane.clear_pf();   // review r11 L5: no run, so drop this layer's prefetch bases here
        memset(c.h_y, 0, (size_t)R * D * 4);
    }
    auto t2 = clk::now();
    if (E->tm && R == 1) {
        for (int e : pref) {
            E->tm->npred++;
            for (int k = 0; k < TOPK; k++) E->tm->npred_hit += h_ids[k] == e;
        }
        for (int k = 0; k < TOPK; k++) {   // cold now (on the lane) and used by the previous token
            int e = h_ids[k];
            if (W.h_slot[e] >= 0 || W.h_dslot[e] >= 0) continue;
            for (int q = 0; q < TOPK; q++) E->tm->nprev_hit += E->prev_ids[l * TOPK + q] == e;
        }
        for (int k = 0; k < TOPK; k++) E->prev_ids[l * TOPK + k] = h_ids[k];
    }
    const float* ycold = c.d_hy_map;   // read over PCIe by the combine (review r4 M4: no H2D behind admissions)
    delete nvl;
    NvR* nvd = new NvR("dyn_route + comb");
    if (E->o.dyn) dyn_route(E, c, W, l, h_ids, R, h_w);
    k_moe_comb<<<cdiv((size_t)R * D, 256), 256, 0, st>>>(c.d_yx, ycold, c.d_shy, R, c.ao);
    delete nvd;
    if (E->tm) {
        E->tm->wait_route += std::chrono::duration<double, std::milli>(t1 - t0).count();
        E->tm->cpu += std::chrono::duration<double, std::milli>(t2 - t1).count();
        E->tm->ncold += (int)E->jobs.size();
        E->tm->nhot += R * TOPK - (int)E->jobs.size();
    }
}

// run-ahead host part of one decode layer: wait for its routing pack, run the cold experts, publish the result
static void moe_process(Engine* E, int l) {
    Layer& W = E->L[l];
    Card& c = E->cards[W.card];
    auto t0 = clk::now();
    g_wl = l;
    std::vector<int> pref, pref_e;
    const int R = E->ra_R;
    const bool erl = early_on(E, l, R);
    clk::time_point te0 = t0, tp0 = t0;   // [dsv4-dec1-pfmr] counters: early ids seen / own ids seen
    if (erl) {   // R11: the early prediction from layer l-1, until this layer's own prediction lands
        hspin(E, E->pflag2 + l * 16, E->seq, "early predicted ids");
        te0 = clk::now();
        std::atomic_thread_fence(std::memory_order_acquire);
        CpuJob xs[TOPK];
        int nx = pred_pick(E, W, l, R, xs, pref_e, E->hpred2, E->o.pf_early);
        if (nx) {
            E->lane.prefetch(nx, xs, E->pflag + l * 16, E->seq);
            if (E->tm) E->tm->pf_mb += E->lane.pf_lines * 64.0 * E->lane.threads() / 1e6;
        }
    }
    if (pred_on(E, R)) {   // predicted experts first (run-ahead + L3 prefetch)
        auto tw = clk::now();   // (R11: after the early prefetch, which ends when this flag lands)
        hspin(E, E->pflag + l * 16, E->seq, "predicted ids");
        std::atomic_thread_fence(std::memory_order_acquire);
        if (E->tm) E->tm->pf_wait += ms_since(tw);
        tp0 = clk::now();
        if (E->tm && erl) E->tm->win_e += std::chrono::duration<double, std::milli>(tp0 - te0).count();
        CpuJob xs[TOPK];
        int nx = pred_pick(E, W, l, R, xs, pref);
        if (nx) {
            E->lane.prefetch(nx, xs, E->rflag + l * 16, E->seq);
            if (E->tm) E->tm->pf_mb += E->lane.pf_lines * 64.0 * E->lane.threads() / 1e6;
        }
    }
    {
        NvR nw("ra route wait");
        hspin(E, E->rflag + l * 16, E->seq, "routing pack");
    }
    NvR nvl("ra lane");
    std::atomic_thread_fence(std::memory_order_acquire);
    int lk_e[linklane::MAXN];   // [d14-200-i1-link] this pass's pulls of the layer: computed by the pool, not the lane
    const int lk_n = lk_list(E, l, R, lk_e);
    unsigned lk_hit = 0;
    auto t1 = clk::now();
    const int* h_ids = (const int*)E->h_rp[l];
    const float* h_w = (const float*)(h_ids + MAXR * TOPK);
    const float* h_xq = h_w + MAXR * TOPK;
    E->jobs.clear();
    for (int rk = 0; rk < R * TOPK; rk++) {
        int e = h_ids[rk];
        if (E->o.drop_w > 0 && h_w[rk] == 0.f) continue;   // R8 adaptive top-k: left out
        if (W.h_slot[e] >= 0) {
            if (E->tm && E->dyn_fp4 && W.inpool[e]) E->tm->ndyn++;
            continue;
        }
        if (W.h_dslot[e] >= 0) {
            if (E->tm) E->tm->ndyn++;
            continue;
        }
        if (lk_n) {
            int hit = -1;
            for (int i = 0; i < lk_n; i++)
                if (lk_e[i] == e) hit = i;
            if (hit >= 0) {   // (review N4: counted as used pulls, not as residents)
                lk_hit |= 1u << hit;
                continue;
            }
        }
        bool again = false;
        const CpuJob J0 = lane_job(E, W, e, rk / TOPK, h_w[rk]);
        for (const CpuJob& J : E->jobs) again |= J.base == J0.base;
        E->jobs.push_back(J0);
        if (E->tm && !again) { const double xb_ = expert_bytes((XFmt)W.hfmt[e]); E->tm->host_bytes += xb_; E->tm->lane_bytes += xb_; E->tm->nucold++; E->tm->nnat += J0.nat[0] != nullptr; }
        if (E->lk && !again) E->lk->s_laneb += expert_bytes((XFmt)W.hfmt[e]);
    }
    if (lk_n) E->lk->s_used += __builtin_popcount(lk_hit);
    if (!E->jobs.empty()) {
        E->lane.set_x16(g_xh16);   // R20 [dsv4-r20-xh16]: the run-ahead pack's xq is bf16
        E->lane.run(R, h_xq, (int)E->jobs.size(), E->jobs.data(), E->hy[l]);
        E->lane.set_x16(false);
        if (E->tm && E->sp) { E->tm->host_bytes -= E->lane.last_saved; E->tm->lane_bytes -= E->lane.last_saved; }   // [d14-200-s1t7-wire]
    } else {
        E->lane.clear_pf();   // review r11 L5: no run, so drop this layer's prefetch bases here
        memset(E->hy[l], 0, (size_t)R * D * 4);
    }
    if (g_rec_x && R == 1) {
        RecRow& rr = g_rec_rows[(size_t)(g_rec_s % REC_T) * NL + l];
        memset(&rr, 0, sizeof rr);
        for (int k = 0; k < TOPK; k++) {
            rr.ids[k] = (short)h_ids[k];
            rr.pred[k] = pred_on(E, 1) ? (short)E->hpred[l * PRED_STRIDE + k] : (short)-1;
            rr.pref[k] = k < (int)pref.size() ? (short)pref[k] : (short)-1;
        }
        rr.npref = (short)pref.size();
        for (int e = 0; e < NE; e++)
            if (W.h_slot[e] >= 0 || W.h_dslot[e] >= 0) rr.res[e >> 3] |= (uint8_t)(1u << (e & 7));
        if (l == NL - 1) { g_rec_lo = std::min(g_rec_lo, g_rec_s); g_rec_hi = std::max(g_rec_hi, g_rec_s); }
    }
    if (g_htrace != -1 && (g_htrace == -2 || E->pos == g_htrace)) {
        g_lx[l] = hhash(h_xq, (size_t)R * D * (g_xh16 ? 2 : 4) / 4);
        g_ly[l] = hhash(E->hy[l], (size_t)R * D);
        for (int k = 0; k < TOPK; k++) g_lid[l][k] = h_ids[k];
    }
    std::atomic_thread_fence(std::memory_order_release);
    E->yflag[l * 16] = E->seq;
    auto t2 = clk::now();
    if (E->tm)
        for (int e : pref_e) {
            E->tm->npred_e++;
            for (int k = 0; k < R * TOPK; k++) E->tm->npred_e_hit += h_ids[k] == e;
        }
    if (E->tm)
        for (int e : pref) {   // used by any row of the pass (review r7 L12)
            E->tm->npred++;
            bool used = false;
            for (int k = 0; k < R * TOPK; k++) used |= h_ids[k] == e;
            E->tm->npred_hit += used;
        }
    if (E->tm && E_pfcov) {   // [dsv4-dec1-pfmr] coverage of the pass's distinct cold experts by the prediction unions
        const bool po = pred_on(E, R);
        if (po) E->tm->win_p += std::chrono::duration<double, std::milli>(t1 - tp0).count();
        for (int rk = 0; rk < R * TOPK; rk++) {
            const int e = h_ids[rk];
            if ((E->o.drop_w > 0 && h_w[rk] == 0.f) || W.h_slot[e] >= 0 || W.h_dslot[e] >= 0) continue;
            bool again = false, ie = false, ip = false;
            for (int q = 0; q < rk; q++) again |= h_ids[q] == e && !(E->o.drop_w > 0 && h_w[q] == 0.f);
            if (again) continue;
            for (int k = 0; k < R * TOPK; k++) {
                ie |= erl && E->hpred2[l * PRED_STRIDE + k] == e;
                ip |= po && E->hpred[l * PRED_STRIDE + k] == e;
            }
            E->tm->cv_cold++;
            E->tm->cv_e += ie;
            E->tm->cv_p += ip;
            E->tm->cv_ep += ie || ip;
        }
    }
    if (E->o.dyn) dyn_route(E, c, W, l, h_ids, R, h_w);
    if (E->tm) {
        E->tm->wait_route += std::chrono::duration<double, std::milli>(t1 - t0).count();
        E->tm->cpu += std::chrono::duration<double, std::milli>(t2 - t1).count();
        E->tm->ncold += (int)E->jobs.size();
        E->tm->nhot += R * TOPK - (int)E->jobs.size();
    }
}

