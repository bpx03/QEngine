// DSV4 engine: layer forward. Lines 10841-11473 of src/dsv4/dsv4.cu before the R5 split.
// Holds: ds_capture, steering hooks, layer_fwd, Engram prefetch, causal cone, layer_kv, forward().
// A piece of engine.cu, included there inside namespace dsv4 after moe_decode.cuh; not a standalone header.
// one layer for tokens s..s+n-1 on its card (streams c.h, pre c.pre)
// DSpark main hidden of layer l (37..39): the mean over the HC streams of the attention input h of the last min(n, WIN)
// rows (all n rows on the GEMV paths); positions recorded for draft_window
static void ds_capture(Engine* E, Card& c, int l, int s, int n) {
    int m = n <= MAXR ? n : std::min(n, WIN), row0 = n - m;
    k_hc_mean<<<cdiv((size_t)m * D, 256), 256, 0, c.st>>>(c.h, row0, m, c.d_mh + (size_t)(l - DS_T0) * D,
                                                          3 * D);
    if (!tl_cap) {   // R17: a step graph captured ahead (enqueue thread) leaves the host fields to the decode thread
        E->mh_pos0 = s + row0;
        E->mh_n = m;
    }
}
// [dsv4-steer] activation steering of the active sequence (set_steer; src/common/steer.h), layers lo..hi (default: all).
// Project mode = directional ablation of every residual WRITE: the attention output and the FFN output (shared +
// routed experts + the CPU lane's rows, summed) become y - s (y . w) w before they enter the 4 mHC streams through the
// post, on every main-model path (decode, verify, prefill chunks, pipelined halves, every card). The attention output
// is projected before its post (the fused post + mixes kernel stays); the FFN output after its post, whichever kernel
// did it (k_hc_post, the fused MoE combine): h_k -= post_k s (y . w) w, = the post of the projected y. The embedding
// and the Engram adds are not writes of a sub-block and stay. Add mode: h += s v on the 4 streams after the FFN post
// (the layer output, as 27B / Flash-Next). The DSpark drafter is not steered (the main layers verify every draft).
// Nothing is launched where the sequence is not steered.
enum SteerAt { ST_AO, ST_FO };
static inline const float* steer_at(const Engine* E, const Card& c, int l, SteerAt at) {
    if (E->st_vec < 0 || !c.d_stw || l < E->st_lo || l > E->st_hi) return nullptr;
    if (E->st_mode == 0 && at != ST_FO) return nullptr;
    return c.d_stw + (((size_t)E->st_vec * 2 + E->st_mode) * NL + l) * D;
}
static inline void steer_ao(const Engine* E, const Card& c, int l, float* ao, int n, cudaStream_t st) {
    const float* w = steer_at(E, c, l, ST_AO);
    if (w && n > 0) k_steer<<<dim3(n, 1), 256, 0, st>>>(ao, 1, w, E->st_sc, 1);
}
static inline void steer_fo(const Engine* E, const Card& c, int l, int n, cudaStream_t st) {
    const float* w = steer_at(E, c, l, ST_FO);
    if (!w || n <= 0) return;
    if (E->st_mode == 1) k_steer_post<<<n, 256, 0, st>>>(c.h, c.ao, c.fpost, w, E->st_sc);
    else k_steer<<<dim3(n, HC), 256, 0, st>>>(c.h, HC, w, E->st_sc, 0);
}
static void layer_fwd(Engine* E, int l, int s, int n, int* selk) {
    tl_rec_s = s;
    Layer& W = E->L[l];   // (mutable: the dynamic tier's state)
    Card& c = E->cards[W.card];
    cudaStream_t st = c.st;
    char nvn[16];
    snprintf(nvn, sizeof nvn, "L%02d", l);
    NvR nv_l(nvn);
    const bool prof = n <= MAXR && E->tm;
    if (prof && !E->ra_on) DCK(cudaEventRecord(c.tp0, st));
    if (n <= MAXR) PP(l, 0, st);
    const bool pf = n > MAXR && pf_on();   // [dsv4-pf-pprof]
    if (pf) {
        pf_cpu();
        g_pf.lh[l].cpu = sched_getcpu();
        pf_rec(E, W.card, 0, st, l, PK_L0, l == c.l0 && W.card > 0 ? PK_HAND : PK_L0);
    }
    if (is_engram(l)) {
        auto t0 = clk::now();
        const double egw0 = g_eg_wait;
        engram(E, c, W, l, s, n);
        if (E->tm && !tl_cap) E->tm->engram += ms_since(t0);
        if (pf) { g_pf.lh[l].egw += g_eg_wait - egw0; pf_rec(E, W.card, 0, st, l, PK_ENGRAM); }
    }
    if (n <= MAXR) PP(l, 1, st);
    if (E->dspark && l >= DS_T0 && l < DS_T0 + 3 && !(l == NL - 1 && E->mh39_done))   // DSpark main hidden: the attention input of layers 37..39
        ds_capture(E, c, l, s, n);   // ([dsv4-pf17-cone39]: layer 39's was taken before its K/V-only pass)
    // attention sub-block
    const bool hcf = n == 1 && !E_hcf_off;   // R10: mixes + Sinkhorn + pre_rms in one launch (bit-identical)
    if (hcf)
        k_hc_fused<false><<<NMIX + 2, 1024, 0, st>>>(c.h, nullptr, nullptr, nullptr, W.hc_fn[0], W.hc_scale[0], W.hc_base[0],
                                                     c.mix, c.ss, c.apre, c.apost, c.acomb, c.pre, W.attn_norm, c.x,
                                                     (unsigned*)c.d_cnt + 4,
                                                     E_qkv1_off ? nullptr : c.xb + (size_t)MAXR * 32768);   // = xq1
    else if (hcfr_on(n))   // R20 [dsv4-r20-hcfr]: the same fused boundary for 2 .. MAXR rows (bit-identical per row)
    {
        if (!E_hcfr4_off)   // [dsv4-dec2-hcfr2]: rows side by side, fn loads batched (bit-identical)
            k_hc_fused_r4<false><<<hcfr4_grid(n), 256, 0, st>>>(c.h, nullptr, nullptr, nullptr, W.hc_fn[0], W.hc_scale[0],
                                                               W.hc_base[0], c.mix, c.ss, c.apre, c.apost, c.acomb, c.pre,
                                                               W.attn_norm, c.x, (unsigned*)c.d_cnt + 4, n,
                                                               E_qkv1_off ? nullptr : c.xb + (size_t)MAXR * 32768);
        else
        k_hc_fused_r<false><<<NMIX + 2, 1024, 0, st>>>(c.h, nullptr, nullptr, nullptr, W.hc_fn[0], W.hc_scale[0], W.hc_base[0],
                                                       c.mix, c.ss, c.apre, c.apost, c.acomb, c.pre, W.attn_norm, c.x,
                                                       (unsigned*)c.d_cnt + 4, n,
                                                       E_qkv1_off ? nullptr : c.xb + (size_t)MAXR * 32768);
    }
    else {
    hc_mixes(c, W, 0, c.h, n, c.apre, c.apost, c.acomb);
    k_hc_pre_rms<<<n, 1024, 0, st>>>(c.h, c.pre, W.attn_norm, n, c.x);
    }
    if (n <= MAXR) PP(l, 2, st);
    if (pf) pf_rec(E, W.card, 0, st, l, PK_HCPRE);
    const bool pfx = pfx_on(E, n) && pfx_slots(E, l, n) > 0;   // [dsv4-pf3-pfx]: predicted routing before the attention, copies during it
    // [dsv4-pf4-pfxd]: with the attention split the predictor runs after the X1 hand-off (the owner waits for the larger
    // shares of the other cards anyway); the predictor only places the prefetch: outputs unchanged
    g_pfx_defer = pfx && !E_pfxd_off && pfas_ok(E, W, n);
    if (pfx && !g_pfx_defer) pfx_predict(E, c, W, n);
    const bool pred = pred_on(E, n);
    const bool plate = pred && g_plate && n <= MAXR;
    if (pred) {
        // predicted routing of this layer's FFN: its router on the pre-attention stream with the FFN's pre weights,
        // on a side stream beside the attention (joined before k_hc_post changes c.h)
        cudaStream_t s2 = c.st2;
        DCK(cudaEventRecord(c.ev_p0, st));
        DCK(cudaStreamWaitEvent(s2, c.ev_p0, 0));
        float* const pb = plate ? c.d_pbuf : c.f32tmp2;
        float* xp = pb;
        float* lg = pb + PRED_ROWS * D;
        int* pid = (int*)(pb + PRED_ROWS * (D + NE));
        float* pw = pb + PRED_ROWS * (D + NE) + PRED_STRIDE;
        k_hc_pre_rms<<<n, 1024, 0, s2>>>(c.h, c.apre, W.ffn_norm, n, xp);
        if (plate) DCK(cudaEventRecord(c.ev_p2, s2));
        if (g_rec_dx && n == 1) k_rec<<<D / 256, 256, 0, s2>>>(xp, g_rec_dx + (((size_t)(s % REC_T) * NL + l) * 2 + 1) * D);
        switch (n) {
            case 1: k_gemv_f32k<1, 4><<<cdiv(NE, 2), 256, 0, s2>>>(W.gate_w, NE, D, xp, D, lg, NE); break;
            case 2: k_gemv_f32k<2, 4><<<cdiv(NE, 2), 256, 0, s2>>>(W.gate_w, NE, D, xp, D, lg, NE); break;
            case 3: k_gemv_f32k<3, 4><<<cdiv(NE, 2), 256, 0, s2>>>(W.gate_w, NE, D, xp, D, lg, NE); break;
            case 4: k_gemv_f32k<4, 4><<<cdiv(NE, 2), 256, 0, s2>>>(W.gate_w, NE, D, xp, D, lg, NE); break;
            case 5: k_gemv_f32k<5, 4><<<cdiv(NE, 2), 256, 0, s2>>>(W.gate_w, NE, D, xp, D, lg, NE); break;
            default: k_gemv_f32k<6, 4><<<cdiv(NE, 2), 256, 0, s2>>>(W.gate_w, NE, D, xp, D, lg, NE); break;
        }
        if (!E_rp_off)   // R10: routing + mapped ids + flag in one launch
            k_route_pub<<<route_pub_grid(n, false), 384, 0, s2>>>(lg, W.gate_b, n, nullptr, pid, pw, nullptr,
                                                                   E->d_hpred + l * PRED_STRIDE, nullptr, nullptr, c.d_cnt + 1,
                                                                   E->d_pflag + l * 16, kseq(E), W.d_slot, E->o.car_margin,
                                                                   (c.ndyn || E->psplit) ? W.d_dslot : nullptr, E->o.drop_w);
        else {
        k_route<<<cdiv((size_t)n * 32, 256), 256, 0, s2>>>(lg, W.gate_b, n, pid, pw, W.d_slot, E->o.car_margin,
                                                            (c.ndyn || E->psplit) ? W.d_dslot : nullptr, E->o.drop_w);
        k_pub_ids<<<1, 1, 0, s2>>>(pid, n, E->d_hpred + l * PRED_STRIDE, E->d_pflag + l * 16, kseq(E));
        }
        DCK(cudaEventRecord(c.ev_p1, s2));
    }
    attention(E, c, W, l, s, n, selk);
    steer_ao(E, c, l, c.ao, n, st);   // [dsv4-steer] the attention output before its post
    if (pfx) pfx_schedule(E, l, n);
    if (pred) DCK(cudaStreamWaitEvent(st, plate ? c.ev_p2 : c.ev_p1, 0));
    if (hcf)   // R10: post + grid barrier + mixes + Sinkhorn + pre_rms in one launch
        k_hc_fused<true><<<NMIX + 2, 1024, 0, st>>>(c.h, c.ao, c.apost, c.acomb, W.hc_fn[1], W.hc_scale[1], W.hc_base[1],
                                                    c.mix, c.ss, c.fpre, c.fpost, c.fcomb, c.apre, W.ffn_norm, c.x,
                                                    (unsigned*)c.d_cnt + 4, c.d_xqs);   // shared expert input
    else if (hcfr_on(n))
    {
        if (!E_hcfr4_off)
            k_hc_fused_r4<true><<<hcfr4_grid(n), 256, 0, st>>>(c.h, c.ao, c.apost, c.acomb, W.hc_fn[1], W.hc_scale[1],
                                                              W.hc_base[1], c.mix, c.ss, c.fpre, c.fpost, c.fcomb, c.apre,
                                                              W.ffn_norm, c.x, (unsigned*)c.d_cnt + 4, n);
        else
        k_hc_fused_r<true><<<NMIX + 2, 1024, 0, st>>>(c.h, c.ao, c.apost, c.acomb, W.hc_fn[1], W.hc_scale[1], W.hc_base[1],
                                                      c.mix, c.ss, c.fpre, c.fpost, c.fcomb, c.apre, W.ffn_norm, c.x,
                                                      (unsigned*)c.d_cnt + 4, n);
    }
    else {
    k_hc_post<<<cdiv((size_t)n * D, 256), 256, 0, st>>>(c.h, c.ao, c.apost, c.acomb, n);
    // FFN sub-block
    hc_mixes(c, W, 1, c.h, n, c.fpre, c.fpost, c.fcomb);
    k_hc_pre_rms<<<n, 1024, 0, st>>>(c.h, c.apre, W.ffn_norm, n, c.x);
    }
    if (n <= MAXR) PP(l, 7, st);
    if (pf) pf_rec(E, W.card, 0, st, l, PK_HCFFN);
    if (g_spin_us > 0 && n > 1 && n <= MAXR) k_spin<<<1, 1, 0, st>>>((long long)g_spin_us * 1000);   // R20 diagnostic
    auto tpl = clk::now();
    double eg0 = g_eg_wait, rs0 = g_route_sync;
    if (n <= MAXR) moe_decode(E, c, W, l, n);
    else moe_prefill(E, c, W, l, n);
    if (E_ptime && n > MAXR) {
        double enq = ms_since(tpl);
        DCK(cudaStreamSynchronize(st));
        logf_("ptime layer %d card %d: route sync %.1f ms (attention etc. before it), MoE enqueue %.1f ms, MoE GPU tail %.1f ms, "
              "engram wait so far %.1f ms\n", l, W.card, g_route_sync - rs0, enq - (g_route_sync - rs0), ms_since(tpl) - enq,
              g_eg_wait);
        (void)eg0;
    }
    if (plate) DCK(cudaStreamWaitEvent(st, c.ev_p1, 0));   // [dsv4-dec1-plate] side stream joined (captures, buffer reuse)
    if (!(E->ra_on && n <= MAXR && !E_hcf_off))   // (R10: fused into the run-ahead combine)
        k_hc_post<<<cdiv((size_t)n * D, 256), 256, 0, st>>>(c.h, c.ao, c.fpost, c.fcomb, n);
    steer_fo(E, c, l, n, st);   // [dsv4-steer] the FFN output, after its post (any path above)
    if (n <= MAXR) PP(l, 10, st);
    if (pf) pf_rec(E, W.card, 0, st, l, PK_POST);
    if (tl_cap && g_htrace != -1) {
        if (!g_hh) {
            DCK(cudaHostAlloc((void**)&g_hh, NL * 8, cudaHostAllocPortable | cudaHostAllocMapped));
        }
        unsigned long long* dh = nullptr;
        DCK(cudaHostGetDevicePointer((void**)&dh, g_hh, 0));
        k_bhash<<<1, 1024, 0, st>>>((const uint32_t*)c.h, HC * D, dh + l);
    }
    std::swap(c.pre, c.fpre);   // next layer's attention uses this FFN's pre
    dump(E, c, l, c.h, n);
}

// whole stack for tokens s..s+n-1 (toks already appended); embedding rows -> card 0 ... last card; returns on the
// last card with c.h / c.pre holding the final streams
// submit the Engram rows of tokens s..s+n-1 (both layers, deduplicated) to the NVMe reader
static const bool eg_rsort_off = getenv("DSV4_EGNORSORT") != nullptr;   // [dsv4-pf17-egrep] off-switch
static void eg_prefetch(Engine* E, int s, int n) {
    std::vector<std::pair<int, int64_t>> rows;
    std::vector<int64_t> keys((size_t)n * 48);
    int64_t r24[24];
    for (int i = 0; i < n; i++)
        for (int li = 0; li < 2; li++) {
            eg_hash(E, E->toks, s + i, li, r24);
            for (int j = 0; j < 24; j++) {
                DCHECK(r24[j] >= 0 && (size_t)r24[j] < E->eg[li].nrows, "engram row %lld", (long long)r24[j]);
                keys[((size_t)i * 2 + li) * 24 + j] = ((int64_t)li << 40) | r24[j];
            }
        }
    E->eg_map.resize(keys.size());
    if (!eg_rsort_off && keys.size() > 4096 && keys.size() < (1u << 20) &&
        std::all_of(keys.begin(), keys.end(), [](int64_t k) { return k >= 0 && k < (1LL << 42); })) {
        // [dsv4-pf17-egrep] prefill-sized batches: one LSD radix sort of (key << 20 | position) on the 42 key bits (3
        // passes of 14 bits), then one scan: the same unique rows in the same ascending order and the same eg_map as
        // sort + unique + lower_bound (10K: submit 66-69 -> 27 ms before the Engram reads start; unit test on 480 K keys
        // 59 -> 11 ms, rows and map identical)
        const size_t nk = keys.size();
        std::vector<uint64_t> a(nk), b(nk);
        for (size_t k = 0; k < nk; k++) a[k] = ((uint64_t)keys[k] << 20) | k;
        std::vector<uint32_t> h(1u << 14);
        for (int pass = 0; pass < 3; pass++) {
            const int sh = 20 + 14 * pass;
            std::fill(h.begin(), h.end(), 0u);
            for (uint64_t v : a) h[(v >> sh) & 16383]++;
            uint32_t acc = 0;
            for (auto& x : h) {
                const uint32_t c = x;
                x = acc;
                acc += c;
            }
            for (uint64_t v : a) b[h[(v >> sh) & 16383]++] = v;
            a.swap(b);
        }
        rows.reserve(nk);
        uint64_t prev = ~0ull;
        for (uint64_t v : a) {
            const uint64_t key = v >> 20;
            if (key != prev) {
                rows.push_back({(int)(key >> 40), (int64_t)(key & ((1ULL << 40) - 1))});
                prev = key;
            }
            E->eg_map[v & 0xfffff] = (int)rows.size() - 1;
        }
    } else {   // decode-sized batches (and DSV4_EGNORSORT=1): sort + unique + lower_bound
        std::vector<int64_t> u(keys);
        std::sort(u.begin(), u.end());
        u.erase(std::unique(u.begin(), u.end()), u.end());
        for (size_t k = 0; k < keys.size(); k++) E->eg_map[k] = (int)(std::lower_bound(u.begin(), u.end(), keys[k]) - u.begin());
        rows.reserve(u.size());
        for (int64_t k : u) rows.push_back({(int)(k >> 40), k & ((1LL << 40) - 1)});
    }
    E->egr.submit(rows, E->h_egraw);
    if (g_egprof && n <= MAXR) g_egp_sub = std::chrono::duration_cast<std::chrono::nanoseconds>(clk::now().time_since_epoch()).count(), g_egp_rows = (int)rows.size();
    E->eg_batch_s = s;
    E->eg_batch_n = n;
}

static void cap_wait(Engine* E);
// [dsv4-pf15-cone] causal cone at prefill: layers > CAND_SRC (20) read far positions only through layer 20's compressed
// KV / index keys and their own K/V inside WIN = 128 rows, so layer l needs its output only on the last
// 128 + 127 x (38 - l) rows and runs on the last min(n, 127 x (40 - l) + 1 + DSV4_CONE_M) rows (its first 127 rows
// are don't-care: their window reaches positions this layer did not write, zeroed first so they stay finite and do
// not depend on history). Layers <= 20 run every row (layer 20: compressor, indexer keys, candidates of all rows).
// The rows are moved to the front of h / pre / sel / cand before the layer (positions s + a ..). After the prefill the
// window K/V of every layer is valid on the last 128 + DSV4_CONE_M positions only: rollback deeper than that, or any
// continuation from inside the sequence, must re-prefill (cone_min guard). Default on; DSV4_NOCONE=1 (or DSV4_CONE=0) off
// (NLL gate: tflp 800 means 1.603 / 1.622 / 1.632 vs band 1.605-1.621; 10K 4.145 -> 2.883 s)
static const bool E_cone = getenv("DSV4_NOCONE") == nullptr && !(getenv("DSV4_CONE") && atoi(getenv("DSV4_CONE")) == 0);
static const int E_cone_m = std::clamp(getenv("DSV4_CONE_M") ? atoi(getenv("DSV4_CONE_M")) : 16, 0, 4096);
static int cone_rows(int l, int n) { return l <= CAND_SRC ? n : std::min(n, 127 * (NL - l) + 1 + E_cone_m); }
// [dsv4-ctx2-xcone] cone across chunks: rows a chunk must be followed by to skip layers 21-39 (layer 21's cone + a full
// zeroed window + the 64-row shift step); DSV4_NOXCONE=1 off
static const bool E_xcone_off = getenv("DSV4_NOXCONE") != nullptr;
static int xcone_need() { return cone_rows(CAND_SRC + 1, 1 << 30) + WIN + 64; }
// rows [d, m) of card c's per-row prefill state to [0, m - d) (stream order, blocks of d rows: no overlap)
static void cone_shift(Engine* E, Card& c, int d, int m) {
    const size_t ldc = E->o.maxctx / CAND_BS + 1;
    for (int r0 = d; r0 < m; r0 += d) {
        const int k = std::min(d, m - r0);
        DCK(cudaMemcpyAsync(c.h + (size_t)(r0 - d) * HC * D, c.h + (size_t)r0 * HC * D, (size_t)k * HC * D * 4, cudaMemcpyDeviceToDevice, c.st));
        DCK(cudaMemcpyAsync(c.pre + (size_t)(r0 - d) * HC, c.pre + (size_t)r0 * HC, (size_t)k * HC * 4, cudaMemcpyDeviceToDevice, c.st));
        DCK(cudaMemcpyAsync(c.sel + (size_t)(r0 - d) * ITOPK, c.sel + (size_t)r0 * ITOPK, (size_t)k * ITOPK * 4, cudaMemcpyDeviceToDevice, c.st));
        DCK(cudaMemcpyAsync(c.cand + (size_t)(r0 - d) * ldc, c.cand + (size_t)r0 * ldc, (size_t)k * ldc, cudaMemcpyDeviceToDevice, c.st));
    }
    for (auto& k : E->cards) k.sel_tag = -1;   // the helpers' copies of sel hold the old row layout
}
// [dsv4-pf16-conekv] the cone's rows whose output no later layer reads (the first rows of layers 20-38 held beyond the next
// layer's cone) need only this layer's window K/V (and layer 20's compressed rows / index keys, written per call): the
// attention input mixes, wkv + its tail and the compressor run on them alone; the layer then runs on the rest (its
// attention core, wo, FFN / MoE). Off DSV4_NOCONEKV=1 (= the round-15 cone)
static const bool E_conekv_off = getenv("DSV4_NOCONEKV") != nullptr;
static const bool E_cone39_off = getenv("DSV4_NOCONE39") != nullptr;   // [dsv4-pf17-cone39]
static void layer_kv(Engine* E, int l, int s, int n) {
    const Layer& W = E->L[l];
    Card& c = E->cards[W.card];
    cudaStream_t st = c.st;
    // (review pf16 L1: no hc_mixes here: the attention input reads c.pre, the previous FFN's mix; layer_fwd's mixes are
    // only read by its own attention / FFN boundary)
    k_hc_pre_rms<<<n, 1024, 0, st>>>(c.h, c.pre, W.attn_norm, n, c.x);
    const int kind = W.ratio ? 1 : 0;
    float* kv = c.ao;   // temporary [n][512], as attention()'s prefill path
    linq(c, W.wkv, c.x, D, n, kv, HD, 0, nullptr);
    rms(st, kv, HD, W.kv_norm, kv, HD, n, HD);
    rope(st, kv, HD, n, 1, HD, c.cosv[kind], c.sinv[kind], s, 1, 0);
    q_fp8(st, kv, HD, n, HD, nullptr, 0, kv_pf(W) + (size_t)s * HD, HD);
    if (W.ratio && is_kv_src(l)) compressor(E, c, W, l, s, n);
}
static void forward(Engine* E, int s, int n) {
    E->cap_cancel.store(true, std::memory_order_release);   // R19: a capture of a step that will not come stops early
    cap_wait(E);   // R10: no capture may run beside an eager forward (it swaps the streams)
    E->nfwd++;
    E->fwd_rows = n;   // [dsv4-pf15-cone] (the prefill path below may hold fewer rows)
    E->mh39_done = false;   // [dsv4-pf17-cone39] (review pf17 L1: also cleared here, not only after the cone loop)
    const bool dyn_was_early = E->dyn_early;
    E->dyn_early = false;   // eager forwards apply the tier themselves   // R10: invalidates a step graph captured ahead
    E->xseq++;
    img_begin(E, s, n);   // [dsv4-images]
    const ImgEnd img_end{E};
    const auto pf_te = clk::now();
    if (E->eg_nvme) eg_prefetch(E, s, n);
    if (pf_on() && n > MAXR) { g_pf.egsub += ms_since(pf_te); g_pf.egrows += (long)E->egr.njobs.load(); }
    // [dsv4-pf10-embra] a prefill chunk's embedding rows (host Q8_0 decode, ~58 ms per 10K rows on one thread) decoded by
    // up to 8 threads after the Engram submit (pf17: started before it, they slowed its hashing 17 -> 66 ms at 10K and so
    // the start of the reads); same rows, same bytes
    // review pf17b M4 / L7: slices 1..nt-1 on threads (a thread that fails to start: its slice on this thread, output
    // unchanged), slice 0 on this thread; nt = 1 (fewer than 512 rows) = the serial loop
    static const bool emb_mt_off = env_on("DSV4_NOEMBMT");
    const int nt = n > MAXR && !emb_mt_off ? std::min(8, std::max(1, n / 256)) : 1;
    auto emb_slice = [E, s, n, nt](int t) {
        for (int i = (int)((long)n * t / nt); i < (int)((long)n * (t + 1) / nt); i++)
            if (E->toks[s + i] >= IMG_TOKEN) memcpy(E->h_emb + (size_t)i * D, E->images.row(E->toks.data(), s + i), (size_t)D * 2);   // [dsv4-images] (prefill() has looked that it is there)
            else emb_row(E, E->toks[s + i], E->h_emb + (size_t)i * D);
    };
    std::vector<std::thread> embt;
    int ns = 1;   // slices handed to threads: 1..ns-1
    try {
        for (; ns < nt; ns++) embt.emplace_back(emb_slice, ns);
    } catch (const std::system_error&) {
    }
    if (pf_on() && n > MAXR && g_embra_chk) {   // [dsv4-pf10-embra] once: is the table in the page cache (mincore)
        g_embra_chk = false;
        const uintptr_t pg = 4096, a0 = (uintptr_t)E->embed_q & ~(pg - 1);
        if (E->embed_q) {
            const size_t len = (uintptr_t)E->embed_q + (size_t)V * (D / 32) * 34 - a0;
            std::vector<unsigned char> mv((len + pg - 1) / pg);
            if (mincore((void*)a0, len, mv.data()) == 0) {
                size_t r = 0;
                for (unsigned char v : mv) r += v & 1;
                logf_("embed table in the page cache at the first prefill: %.1f %% of %zu pages\n", 100.0 * r / mv.size(), mv.size());
            }
        }
    }
    Card& c0 = E->cards[0];
    DCK(cudaSetDevice(c0.dev));
    emb_slice(0);
    for (int t = ns; t < nt; t++) emb_slice(t);   // (threads that did not start)
    for (auto& t : embt) t.join();
    // R17: decode rows read in place from the mapped staging (an H2D copy queues behind the tier's admission copies on
    // the copy engine: up to ~3 ms per pass); prefill chunks keep the copy
    const bool embm = n <= MAXR && !E_embm_off;
    if (!embm) DCK(cudaMemcpyAsync(c0.d_embrow, E->h_emb, (size_t)n * D * 2, cudaMemcpyHostToDevice, c0.st));
    k_embed<<<cdiv((size_t)n * D, 256), 256, 0, c0.st>>>(embm ? E->h_emb : c0.d_embrow, n, c0.h, c0.pre);
    if (n > MAXR) pf_rec(E, 0, 0, c0.st, -1, PK_EMBED);
    DCK(cudaStreamSynchronize(c0.st));   // h_emb reuse
    if (pf_on() && n > MAXR) g_pf.embed += ms_since(pf_te);
    int selk = 0;
    E->ra_on = E->o.dump.empty() && ((n == 1 && E->runahead) || (n > 1 && n <= MAXR && E->ra_multi));
    E->ra_R = n;
    g_rec_s = s;
    if (E->ra_on) {   // enqueue two layers ahead of the host's processing
        E->seq++;
        auto enq = [&](int l) {
            Layer& W = E->L[l];
            Card& c = E->cards[W.card];
            DCK(cudaSetDevice(c.dev));
            if (l == c.l0 && W.card > 0) {
                Card& p = E->cards[W.card - 1];
                DCK(cudaEventRecord(p.ev, p.st));
                DCK(cudaStreamWaitEvent(c.st, p.ev, 0));
                hand_off(E, c, p, n);
                DCK(cudaEventRecord(c.ev, c.st));
                DCK(cudaStreamWaitEvent(p.st, c.ev, 0));
            }
            layer_fwd(E, l, s, n, &selk);
        };
        if (E->enq_thread) {   // R9: the whole forward enqueued by the enqueue thread, the lane here
            // review r10 M1: one-row steps apply the tier at the step boundary on this thread (all layers, before the
            // enqueue), and the next step's apply after the lane loop, exactly as the step graph does: the enqueue
            // thread no longer applies it per layer (it ran beside this thread's admissions: timing-dependent)
            const bool bnd = E->o.dyn && n == 1;   // re-review N1: always (DSV4_NOEAPP only drops the apply ahead)
            // review r13 M1 / M3: multi-row passes apply the tier at their boundary too (on this thread): applied per
            // layer by the enqueue thread it raced this thread's dyn_update on E->hfree and the cards' ev_dyn. Same
            // result: an admission issued in this pass matures two passes later, never inside it
            const bool bndm = E->o.dyn && n > 1;
            if (bnd || bndm) {
                const auto tbd = clk::now();
                if (!dyn_was_early)
                    for (int l = 0; l < NL; l++) {
                        Layer& W = E->L[l];
                        DevGuard dg(E->cards[W.card].dev);
                        dyn_apply(E, E->cards[W.card], W, 0, 2);
                    }
                if (E->tm) E->tm->bnd += ms_since(tbd);
                E->dyn_bnd.store(true, std::memory_order_relaxed);
            }
            E->enq_job = [&] {
                for (int l = 0; l < NL; l++) enq(l);
            };
            lk_pass(E, s, n);   // [d14-200-i1-link] (tier of the pass final: applied above)
            E->enq_done.store(0, std::memory_order_relaxed);
            E->enq_go.fetch_add(1, std::memory_order_release);
            E->enq_go.notify_one();
            for (int l = 0; l < NL; l++) moe_process(E, l);
            hspin(E, (const volatile int*)&E->enq_done, 1, "enqueue thread");
            std::atomic_thread_fence(std::memory_order_acquire);
            if (E->tm) E->tm->enq += E->enq_ms;   // R20: launch-bound check
            if (g_htrace != -1 && n == 1 && (g_htrace == -2 || s == g_htrace))   // R11: same lines as the graph path (h hash 0)
                for (int l = 0; l < NL; l++)
                    logf_("htrace pos %d layer %2d h %016llx lane-in %016llx lane-out %016llx ids %d %d %d %d %d %d\n", s, l, 0ull,
                          g_lx[l], g_ly[l], g_lid[l][0], g_lid[l][1], g_lid[l][2], g_lid[l][3], g_lid[l][4], g_lid[l][5]);
            if (bndm) E->dyn_bnd.store(false, std::memory_order_relaxed);
            if (bnd) E->dyn_bnd.store(false, std::memory_order_relaxed);
            if (bnd && !E_eapp_off) {
                for (int l = 0; l < NL; l++) {
                    Layer& W = E->L[l];
                    DevGuard dg(E->cards[W.card].dev);
                    dyn_apply(E, E->cards[W.card], W, 1);
                }
                E->dyn_early = true;
            }
            DCK(cudaSetDevice(E->cards.back().dev));
            return;
        }
        const int AHEAD = 2;
        for (int l = 0; l < std::min(AHEAD, NL); l++) enq(l);
        for (int l = 0; l < NL; l++) {
            moe_process(E, l);
            if (l + AHEAD < NL) enq(l + AHEAD);
        }
        DCK(cudaSetDevice(E->cards.back().dev));
        return;
    }
    const bool cone = E_cone && E->cone_ok && n > MAXR;
    int a = 0;   // [dsv4-pf15-cone] rows dropped so far (the card holds positions s + a .. s + n - 1)
    const bool lo = cone && E->cone_lo;   // [dsv4-ctx2-xcone]
    for (int k = 0; k < (int)E->cards.size(); k++) {
        Card& c = E->cards[k];
        if (lo && c.l0 > CAND_SRC) break;
        DCK(cudaSetDevice(c.dev));
        const int m = n - a;
        if (k > 0) {   // hand-off from the previous card
            Card& p = E->cards[k - 1];
            DCK(cudaEventRecord(p.ev, p.st));
            DCK(cudaStreamWaitEvent(c.st, p.ev, 0));
            DCK(cudaMemcpyPeerAsync(c.h, c.dev, p.h, p.dev, (size_t)m * HC * D * 4, c.st));
            DCK(cudaMemcpyPeerAsync(c.pre, c.dev, p.pre, p.dev, (size_t)m * HC * 4, c.st));
            DCK(cudaMemcpyPeerAsync(c.sel, c.dev, p.sel, p.dev, (size_t)m * ITOPK * 4, c.st));
            size_t ldc = E->o.maxctx / CAND_BS + 1;
            DCK(cudaMemcpyPeerAsync(c.cand, c.dev, p.cand, p.dev, (size_t)m * ldc, c.st));
            // the previous card's stream must not reuse its buffers before the copies finished
            DCK(cudaEventRecord(c.ev, c.st));
            DCK(cudaStreamWaitEvent(p.st, c.ev, 0));
        }
        for (int l = c.l0; l < c.l1; l++) {
            if (lo && l > CAND_SRC) break;
            if (n > MAXR) kv_in(E, l, s, n);   // [dsv4-rel2-p1]
            if (lo && l == CAND_SRC) {   // [dsv4-ctx2-xcone] later chunks read layer 20's window K/V + compressed rows only
                layer_kv(E, l, s, n);
                kv_out(E, l, s, n);
                continue;
            }
            if (cone) {
                // review pf15c M1: shift only by >= 64 rows (a small first drop joins the next layer's 127; extra front
                // rows are more don't-care rows), so a shift is at most n / 64 blocks
                const int na = n - cone_rows(l, n);
                if (na - a >= 64) {
                    cone_shift(E, c, na - a, n - a);
                    a = na;
                }
                // the window positions this layer reads but does not write (before its first row): zeros (review L1)
                // review ctx1 L1: after a chunk that skipped layers 21-39 ([dsv4-ctx2-xcone]) the window rows before s
                // hold stale ring rows too: zeroed as well
                const bool xprev = E->xcone_prev && l > CAND_SRC;
                const int wlo = std::max(xprev ? std::max(0, s - (WIN - 1)) : s, s + a - (WIN - 1));
                if ((a > 0 || xprev) && wlo < s + a) DCK(cudaMemsetAsync(kv_pf(E->L[l]) + (size_t)wlo * HD, 0, (size_t)(s + a - wlo) * HD * 2, c.st));
                if (!E_conekv_off && l >= CAND_SRC) {   // [dsv4-pf16-conekv] output rows needed: the next layer's cone (>= WIN;
                    // at layer 39 only the head row: see [dsv4-pf17-cone39] below)
                    const int m = n - a;
                    int keep = std::min(m, std::max(WIN, l + 1 < NL ? cone_rows(l + 1, n) : 0));
                    // [dsv4-pf17-cone39] the last layer: only the head row's output is read; the DSpark capture of its
                    // input (last WIN held rows) is taken first, then MAXR + 1 rows stay (the prefill kernels, not the
                    // GEMV paths); the others get their K/V only. DSV4_NOCONE39=1 off (keeps WIN rows)
                    if (l == NL - 1 && !E_cone39_off) {
                        keep = std::min(m, MAXR + 1);
                        if (E->dspark && m - keep >= 64) {
                            ds_capture(E, c, l, s + a, m);
                            E->mh39_done = true;
                        }
                    }
                    const int o = m - keep;
                    if (o >= 64) {
                        layer_kv(E, l, s + a, o);
                        cone_shift(E, c, o, m);
                        a += o;
                    }
                }
            }
            E->img_a = a;   // [dsv4-images] cone_shift moved the rows, the mask stays
            layer_fwd(E, l, s + a, n - a, &selk);
            if (n > MAXR) kv_out(E, l, s, n);   // [dsv4-rel2-p1]
        }
    }
    E->mh39_done = false;
    E->fwd_rows = n - a;
    if (a > 0) E->cone_min = std::max(E->cone_min, s + n - 1 - E_cone_m);
}

