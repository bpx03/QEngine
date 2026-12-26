// DSV4 engine: MoE prefill. Lines 8547-9743 of src/dsv4/dsv4.cu before the R5 split.
// Holds: moe_prefill.
// A piece of engine.cu, included there inside namespace dsv4 after tier_plan.cuh; not a standalone header.
static void moe_prefill(Engine* E, Card& c, Layer& W, int l, int n) {
    cudaStream_t st = c.st;
    const bool pf = pf_on();   // [dsv4-pf-pprof]
    const auto pf_tm = clk::now();
    const int pfo = W.card;
    // routing
    float* logits = (float*)c.phase;
    lin32(c, W.gate_w, NE, D, c.x, D, n, logits, NE);
    k_route<<<cdiv((size_t)n * 32, 256), 256, 0, st>>>(logits, W.gate_b, n, c.ids, c.rw, nullptr, -1.f, nullptr, 0.f, img_mask(E, c, 0), W.gate_bv);
    // xq (bf16, FP8-rounded) of all rows
    bf16* xq = (bf16*)c.phase;   // overwrites logits after the route (stream order)
    // copy ids / weights to the host (route reads logits before q_fp8 writes xq: same stream)
    DCK(cudaMemcpyAsync(E->h_pids, c.ids, (size_t)n * TOPK * 4, cudaMemcpyDeviceToHost, st));
    DCK(cudaMemcpyAsync(E->h_rw, c.rw, (size_t)n * TOPK * 4, cudaMemcpyDeviceToHost, st));
    if (pf) pf_rec(E, pfo, 0, st, l, PK_ROUTE);
    auto trs = clk::now();
    DCK(cudaStreamSynchronize(st));
    g_route_sync += ms_since(trs);
    const double pf_rs = ms_since(trs);
    if (pf) g_pf.lh[l].rsync += pf_rs;
    // [dsv4-pf8-xqh] xq to the helpers (and the CPU workers) at about half the bytes: E4M3 codes + one power-of-2
    // exponent per 32 values (k_q_fp8_pk, written beside the bf16 rows), pushed by the owner's side stream into the
    // tail of each helper's xb (free in the MoE phase: the front holds at most n x 5120 bf16 rows: linq's q_fp8 of
    // the shared expert, gathers) and rebuilt there bit-exactly (k_fp8_unpk); the CPU path's D2H of the packed rows
    // follows the pushes on the same stream. DSV4_NOXQH=1: bf16 rows pulled by the helpers as before
    const size_t pkb = (size_t)n * D + (size_t)n * (D / 32);
    auto xb_tail = [&](Card& k) -> uint8_t* {
        if (k.xb_n * 2 < pkb + (size_t)n * D * 2 + 512) return nullptr;
        return (uint8_t*)(((uintptr_t)k.xb + k.xb_n * 2 - pkb) & ~(uintptr_t)255);
    };
    const bool xqh = E->o.pdist && E->asplit && E->cards.size() >= (E_pd2 ? 2 : 3) && !E->hostx && !E_xqh_off && !getenv("DSV4_PDCHK") &&
                     std::all_of(E->cards.begin(), E->cards.end(), [&](Card& k) { return xb_tail(k) != nullptr; });
    uint8_t* opk = xqh ? xb_tail(c) : nullptr;
    // pushed early from the owner (beside the shared expert) for chunks of >= DSV4_XQH_PUSH_MIN rows (default 4096; 10K
    // 5.895 pulled -> 5.785 s pushed), pulled by the helpers after c.ev below (2.5K: 1.711 pulled vs 1.730 pushed)
    static const int xqh_pmin = getenv("DSV4_XQH_PUSH_MIN") ? atoi(getenv("DSV4_XQH_PUSH_MIN")) : 4096;
    const bool xq_pull = E_xqh_pull || n < xqh_pmin;
    if (xqh)
        k_q_fp8_pk<<<cdiv((size_t)n * D, 256), 256, 0, st>>>(c.x, D, n, D, xq, D, opk, (int8_t*)(opk + (size_t)n * D));
    else
        q_fp8(st, c.x, D, n, D, nullptr, 0, xq, D);
    // (a chunk of < DSV4_CPUPF_MINN rows, default 512, keeps every expert on the GPUs: an 18-token prompt ran +23 ms with
    // the CPU path, each expert being one worker's ~2-3 ms)
    static const int cpu_minn = getenv("DSV4_CPUPF_MINN") ? atoi(getenv("DSV4_CPUPF_MINN")) : 512;
    const bool cpu_l = E->pfcpu.started() && E->o.pdist && E->asplit && E->cards.size() >= (E_pd2 ? 2 : 3) && n <= E->o.chunk && n >= cpu_minn &&
                       !getenv("DSV4_PDCHK");   // [dsv4-pf2-cpu]
    if (cpu_l || xqh) {   // xq to the host beside the shared expert (its own stream: st does not wait for the D2H)
        if (!c.cxs) {
            DCK(cudaStreamCreateWithFlags(&c.cxs, cudaStreamNonBlocking));
            DCK(cudaEventCreateWithFlags(&c.ev_cxq, cudaEventDisableTiming));
            DCK(cudaEventCreateWithFlags(&c.ev_cy, cudaEventDisableTiming));
            DCK(cudaEventCreateWithFlags(&c.ev_q, cudaEventDisableTiming));
        }
        if (!c.ev_xqd) DCK(cudaEventCreateWithFlags(&c.ev_xqd, cudaEventDisableTiming));
        DCK(cudaEventRecord(c.ev_q, st));   // xq written (the D2H is enqueued once the layer has CPU jobs: review cpu L2)
    }
    if (xqh && !xq_pull) {   // [dsv4-pf8-xqh] the pushes (the helper threads wait ev_xqd, then rebuild the bf16 rows)
        DCK(cudaStreamWaitEvent(c.cxs, c.ev_q, 0));
        for (int k = 0; k < (int)E->cards.size(); k++)
            if (k != W.card) DCK(cudaMemcpyAsync(xb_tail(E->cards[k]), opk, pkb, cudaMemcpyDefault, c.cxs));
        DCK(cudaEventRecord(c.ev_xqd, c.cxs));
    }
    // shared expert first (all rows) into c.ao
    float* Y = (float*)(xq + (size_t)n * D);                    // [n][5120]
    float* H = Y + (size_t)n * D;                               // [n][4608]
    float* hf = H + (size_t)n * 2 * INTER;                      // [n][2304]
    bf16* hq = (bf16*)(hf + (size_t)n * INTER);                 // [n][2304]
    bf16* Xe = c.xb;                                            // [n][5120] gathered rows
    {
        // g, u via the shared FP8 weights (input quantization identical to xq)
        linq(c, W.sh_w1, c.x, D, n, H, 2 * INTER);   // [w1; w3]
        k_glu_rows<<<cdiv((size_t)n * INTER, 256), 256, 0, st>>>(H, c.ones, n, hf);
        linq(c, W.sh_w2, hf, INTER, n, c.ao, D);
    }
    if (pf) pf_rec(E, pfo, 0, st, l, PK_SHARED);
    const auto pf_tb = clk::now();
    // per-expert row lists: hot experts first (ascending), then the host ones (ascending)
    std::vector<int> cnt(NE, 0);
    for (int i = 0; i < n * TOPK; i++) cnt[E->h_pids[i]]++;
    // [d14-200-seedtier] the chunk's counts into the sequence's histogram (whatever the layer's pool)
    const bool stt = st_on(E, W);
    int* sth = g_seedtier ? st_hist(E, l) : nullptr;
    if (sth)
        for (int e = 0; e < NE; e++) sth[e] += cnt[e];
    if (g_fut) {
        std::lock_guard<std::mutex> g(g_fut_mu);
        g_fut_buf.insert(g_fut_buf.end(), {3, l, n, E->dyn_clock});
        g_fut_buf.insert(g_fut_buf.end(), cnt.begin(), cnt.end());
    }
    if (E->dyn_fp4) {   // review r4 M3: the prompt's routing feeds the LFU scores (as a rate over 64 tokens), no admission
        const int t = E->dyn_clock;
        for (int e = 0; e < NE; e++)
            if (cnt[e]) {
                W.score[e] = W.score[e] * powf(E->o.dyn_decay, (float)(t - W.score_t[e])) + 64.f * cnt[e] / n;
                W.score_t[e] = t;
            }
    }
    std::vector<int> start(NE + 1, 0), order;
    // R9: the accumulation order (resident experts first, then host ones, ascending) does not depend on where a resident
    // expert sits (another card's slot: staged over P2P) or on borrowing (evicted for this prefill: staged from its host
    // copy), so the prefill sums are bit-identical to the unsplit engine (review pf9 M1: not with [dsv4-pf9-hsum], where
    // the helpers' partial sums follow the expert -> card assignment; DSV4_NOHSUM=1 restores it)
    auto resident = [&](int e) { return W.h_slot[e] >= 0 || W.h_dslot[e] >= 0 || (!W.bor.empty() && W.bor[e]); };
    // R16 pool split: a pool expert is local only on the owner's card; one on another card is computed there (premote)
    auto plocal = [&](int e) { return W.h_dslot[e] >= 0 && (!E->psplit || gs_card(W.h_dslot[e]) == W.card); };
    auto premote = [&](int e) { return E->psplit && W.h_dslot[e] >= 0 && gs_card(W.h_dslot[e]) != W.card; };
    auto local = [&](int e) { return (W.h_slot[e] >= 0 && gs_card(W.h_slot[e]) == W.card) || plocal(e); };
    auto remote = [&](int e) { return W.h_slot[e] >= 0 && gs_card(W.h_slot[e]) != W.card; };
    // borrowed with a lossy host copy (FP4 tier): FP4 bytes from the checkpoint; R19: the split pool's host copies are its
    // exact bytes, so a borrowed M23 / GGUF expert is staged from its host copy
    auto bck = [&](int e) { return !E->gborrow && !W.bor.empty() && W.bor[e] && W.hfmt[e] != XF_FP4; };
    auto mfmt = [&](int e) {   // review pf2 M1: the format an expert is computed in (cost model only)
        if (W.h_slot[e] >= 0 || bck(e)) return XF_FP4;
        if (W.h_dslot[e] >= 0 && (W.bor.empty() || !W.bor[e])) return pool_fmt(E, W.lid);
        return (XFmt)W.hfmt[e];
    };
    for (int e = 0; e < NE; e++)
        if (cnt[e] && resident(e)) order.push_back(e);
    (void)order.size();
    for (int e = 0; e < NE; e++)
        if (cnt[e] && !resident(e)) order.push_back(e);
    static const bool hostlog = getenv("DSV4_PFHOSTLOG") != nullptr;   // [dsv4-pf9-lm] debug: host experts per layer and chunk
    if (hostlog) {
        std::string ids;
        double by = 0;
        int nh = 0;
        for (int e = 0; e < NE; e++)
            if (cnt[e] && !resident(e) && W.hfmt[e] >= 0) {
                ids += std::to_string(e) + ":" + std::to_string(cnt[e]) + ",";
                by += (double)expert_bytes((XFmt)W.hfmt[e]);
                nh++;
            }
        logf_("pfhost layer %d n %d host %d bytes %.0f ids %s\n", l, n, nh, by, ids.c_str());
    }
    // [dsv4-pf15-cone] gate (DSV4_CONELOG=1, diagnostic only): this layer's host experts with all rows vs only the last
    // rows(l) = min(n, 127 x (40 - l) + 1) rows (layers > 20): GPU-staged (> DSV4_CPUPF_MAX rows) and CPU-class counts / bytes
    static const bool conelog = getenv("DSV4_CONELOG") != nullptr;
    if (conelog && l > CAND_SRC) {
        const int rl = std::min(n, 127 * (NL - l) + 1);
        std::vector<int> cc(NE, 0);
        for (int i = n - rl; i < n; i++)
            for (int k = 0; k < TOPK; k++) cc[E->h_pids[i * TOPK + k]]++;
        double bf = 0, bc = 0;
        int gf = 0, gc = 0, pf_ = 0, pc = 0;
        for (int e = 0; e < NE; e++) {
            if (resident(e) || W.hfmt[e] < 0) continue;
            const double b = (double)expert_bytes((XFmt)W.hfmt[e]);
            if (cnt[e] > E_cpu_max) { bf += b; gf++; } else if (cnt[e] > 0) pf_++;   // (review pf15 L5)
            if (cc[e] > E_cpu_max) { bc += b; gc++; } else if (cc[e] > 0) pc++;
        }
        logf_("cone layer %d n %d rows %d: GPU host experts %d -> %d (%.2f -> %.2f GB), CPU-class %d -> %d\n", l, n, rl, gf, gc,
              bf / 1e9, bc / 1e9, pf_, pc);
    }
    // dynamic tier seeding: free pool slots take the prompt's most used streamed experts (copied from the staging
    // buffer while it holds them)
    std::vector<int> seed_slot(NE, -1);
    // [d14-200-seedtier] with the seed tier on: no free-slot seeding here, st_plan below (after the placement) instead;
    // tslot[e] = slot index of a planned seed, tcard[e] = the card that computes it from its staged bytes (copies it)
    std::vector<int> tslot(stt ? NE : 0, -1), tcard(stt ? NE : 0, -1);
    std::vector<char> tcp(stt ? NE : 0, 0);   // review L2: the seed's copy was enqueued (written by the copying card's thread)
    std::vector<seedtier::Pair> tpairs;
    if (!stt && E->o.dyn && !E->dyn_fp4 && !W.dpool.empty()) {
        std::vector<int> freev;
        for (size_t j = 0; j < W.dpool.size(); j++)
            if (W.dyn_e[j] < 0 && W.pend_e[j] == -1) freev.push_back((int)j);   // (R19: -2 = borrowed, not free)
        std::vector<int> cs;
        std::vector<char> pend(NE, 0);   // review r16 L2: never seed an expert whose admission is still in flight
        for (int pe : W.pend_e)
            if (pe >= 0) pend[pe] = 1;
        for (int e = 0; e < NE; e++)
            if (cnt[e] && !resident(e) && !pend[e] && W.hfmt[e] == pool_fmt(E, W.lid)) cs.push_back(e);
        std::sort(cs.begin(), cs.end(), [&](int a, int b) { return cnt[a] != cnt[b] ? cnt[a] > cnt[b] : a < b; });
        for (size_t i = 0; i < std::min(freev.size(), cs.size()); i++) seed_slot[cs[i]] = freev[i];
    }
    std::vector<int> base(NE, 0);
    int acc = 0;
    for (int e : order) {
        base[e] = acc;
        acc += cnt[e];
    }
    std::vector<int> fill(NE, 0);
    std::vector<float> wts((size_t)n * TOPK);
    for (int i = 0; i < n; i++)
        for (int k = 0; k < TOPK; k++) {
            int e = E->h_pids[i * TOPK + k];
            int p = base[e] + fill[e]++;
            E->h_rows[p] = i;
            wts[p] = E->h_rw[i * TOPK + k];
        }
    DCK(cudaMemcpyAsync(c.rows, E->h_rows, (size_t)acc * 4, cudaMemcpyHostToDevice, st));
    DCK(cudaMemcpyAsync(c.rwt, wts.data(), (size_t)acc * 4, cudaMemcpyHostToDevice, st));
    // R11 distributed prefill: every expert of `order` is computed on one card: the owner's own residents (and the cb3
    // band / borrowed / seeded ones) on the owner, another card's residents on that card (no 17.7 MB P2P staging), host
    // experts balanced by staged bytes over the cards (each card stages over its own PCIe link); a remote card writes
    // the expert's rows [m][5120] into its phase region and the owner adds them (k_scatter_add, peer reads) in `order`:
    // same products, same addition order as the one-card path (bit-identical; [dsv4-pf9-hsum] regroups: order-only)
    const int NC = (int)E->cards.size();
    // [dsv4-rel-hostx]: without P2P a remote card's result rows go through a pinned mapped host buffer (D2H by that card,
    // read in place by the owner's scatter-add)
    // [dsv4-pd2] two cards too (engine.h E_pd2); DSV4_PD2=0 keeps the three-card era's NC >= 3
    const bool pd = E->o.pdist && E->asplit && NC >= (E_pd2 ? 2 : 3);
    static const bool pdchk = getenv("DSV4_PDCHK") != nullptr;   // check: the owner computes all, remote results compared
    std::vector<int> asg(order.size(), W.card);
    if (pd && E_lb_off) {
        std::vector<double> ld(NC, 0.0);
        for (size_t oi = 0; oi < order.size(); oi++) {
            const int e = order[oi];
            if (local(e) || bck(e) || seed_slot[e] >= 0 || (!W.bor.empty() && W.bor[e])) continue;
            if (remote(e)) { asg[oi] = gs_card(W.h_slot[e]); continue; }
            if (premote(e)) { asg[oi] = gs_card(W.h_dslot[e]); continue; }   // R16: on the pool slot's card
            int b = 0;
            for (int k = 1; k < NC; k++)
                if (ld[k] < ld[b] - 1.0) b = k;
            asg[oi] = b;
            ld[b] += (double)expert_bytes((XFmt)W.hfmt[e]);
        }
    } else if (pd) {
        // [dsv4-pf-lb]: host experts (and borrowed ones with an exact host copy: R19) go to the card whose modelled
        // finish time max(link, math) grows least; the residents' math (fixed cards) and the owner's adds are counted
        // first. The card that computes an expert never changes a sum (the owner adds every expert's rows in `order`),
        // except with [dsv4-pf9-hsum] (helpers' partial sums: the assignment sets the grouping, review pf9 M1)
        std::vector<double> lk(NC, 0.0), cp(NC, 0.0);
        std::vector<char> mov(order.size(), 0);
        for (size_t oi = 0; oi < order.size(); oi++) {
            const int e = order[oi], m = cnt[e];
            const bool bor = !W.bor.empty() && W.bor[e];
            cp[W.card] += 0.01;   // its add on the owner
            const double ce = IlvModel::cost(m, mfmt(e));
            if (local(e) || bck(e) || seed_slot[e] >= 0 || (bor && !W.hx[e])) { cp[W.card] += ce; continue; }
            if (remote(e)) { asg[oi] = gs_card(W.h_slot[e]); cp[asg[oi]] += ce; continue; }
            if (premote(e)) { asg[oi] = gs_card(W.h_dslot[e]); cp[asg[oi]] += ce; continue; }
            mov[oi] = 1;
        }
        // [dsv4-pf2-cpu] the CPU workers' finish times (ms; start after the xq D2H); one expert per worker (review cpu M1)
        std::vector<double> cpl(cpu_l ? std::max(1, E->pfcpu.threads()) : 0, 1.0);
        for (size_t oi = 0; oi < order.size(); oi++) {
            if (!mov[oi]) continue;
            const int e = order[oi], m = cnt[e];
            const double tl = (double)expert_bytes((XFmt)W.hfmt[e]) / IlvModel::LBW, tc = IlvModel::cost(m, (XFmt)W.hfmt[e]);
            int b = 0;
            double fb = 1e30;
            for (int k = 0; k < NC; k++) {
                const double f = std::max(lk[k] + tl, cp[k] + tc);
                if (f < fb - 1e-9) { fb = f; b = k; }
            }
            if (cpu_l && m <= E_cpu_max && W.hx[e] && PfCpu::fmt_ok(W.hfmt[e])) {
                // per worker: the aggregate rate / threads (microbench: m <= 2 ~95, 4 ~80, 8 ~55-60 GB/s at 23 threads;
                // DSV4_CPUPF_BW absorbs the DRAM shared with the links: review cpu M2)
                const double tcpu = (double)expert_bytes((XFmt)W.hfmt[e]) * (double)cpl.size() /
                                    (E_cpu_bw * 1e6 * (m <= 2 ? 1.0 : m <= 4 ? 0.88 : 0.66));
                auto it = std::min_element(cpl.begin(), cpl.end());
                if (*it + tcpu < fb - 1e-9) {
                    asg[oi] = NC;
                    *it += tcpu;
                    continue;
                }
            }
            asg[oi] = b;
            lk[b] += tl;
            cp[b] += tc;
        }
    }
    // [dsv4-pf3-pfx] the CPU set above is the lb model's as before; the GPU experts are placed again with the prefetched
    // ones on their slot's card (no link time), the others by the same rule (seeded ones stay on the owner)
    const bool pfx = pd && E->pfx_l == l && pfx_on(E, n) &&
                     std::any_of(E->pfx_card.begin(), E->pfx_card.end(), [](int k) { return k >= 0; });
    std::vector<int> pfj(order.size(), -1);   // slot of a prefetched expert computed from it (on card asg)
    if (pfx) {
        std::vector<double> lk(NC, 0.0), cp(NC, 0.0);
        std::vector<int> mv;
        for (size_t oi = 0; oi < order.size(); oi++) {
            const int e = order[oi], m = cnt[e];
            const bool bor = !W.bor.empty() && W.bor[e];
            cp[W.card] += 0.01;
            const double ce = IlvModel::cost(m, mfmt(e));
            if (local(e) || bck(e) || seed_slot[e] >= 0 || (bor && !W.hx[e])) { cp[W.card] += ce; continue; }
            if (remote(e) || premote(e)) { cp[asg[oi]] += ce; continue; }
            if (asg[oi] == NC) continue;
            if (E->pfx_card[e] >= 0) {
                asg[oi] = E->pfx_card[e];
                pfj[oi] = E->pfx_j[e];
                cp[asg[oi]] += IlvModel::cost(m, (XFmt)W.hfmt[e]);
                continue;
            }
            mv.push_back((int)oi);
        }
        for (int oi : mv) {
            const int e = order[oi], m = cnt[e];
            const double tl = (double)expert_bytes((XFmt)W.hfmt[e]) / IlvModel::LBW, tc = IlvModel::cost(m, (XFmt)W.hfmt[e]);
            int b = 0;
            double fb = 1e30;
            for (int k = 0; k < NC; k++) {
                const double f = std::max(lk[k] + tl, cp[k] + tc);
                if (f < fb - 1e-9) { fb = f; b = k; }
            }
            asg[oi] = b;
            lk[b] += tl;
            cp[b] += tc;
        }
        if (E_pfx_log) {
            int np = 0, hit = 0, mgpu = 0;
            double bh = 0, bg = 0;
            for (int e = 0; e < NE; e++) np += E->pfx_card[e] >= 0;
            for (size_t oi = 0; oi < order.size(); oi++) {
                const int e = order[oi];
                if (resident(e) || asg[oi] == NC || seed_slot[e] >= 0) continue;
                mgpu++;
                bg += (double)expert_bytes((XFmt)W.hfmt[e]);
                if (pfj[oi] >= 0) { hit++; bh += (double)expert_bytes((XFmt)W.hfmt[e]); }
            }
            std::string sl;
            for (auto& k : E->cards) sl += (sl.empty() ? "" : " / ") + std::to_string(k.pf_ns);
            logf_("pfx layer %d n %d: %d prefetched (slots %s), %d of %d GPU host experts hit, %.2f of %.2f GB\n", l, n,
                  np, sl.c_str(), hit, mgpu, bh / 1e9, bg / 1e9);
        }
    }
    // [d14-200-seedtier] the plan, once the placement is final (after the helpers' send-backs, before any helper runs):
    // candidates = this chunk's non-resident experts of the pool format with a host copy that a card computes from
    // staged VRAM bytes (stage buffer or prefetch slot; not the CPU class), keyed by the sequence's counts; victims =
    // free slots and residents not read by this chunk. Depends on counts, scores and the tier state only
    auto st_plan = [&]() {
        if (!stt) return;
        std::vector<uint8_t> cand(NE, 0);
        std::vector<int> scard(NE, -1);
        std::vector<char> pend(NE, 0);
        for (int pe : W.pend_e)
            if (pe >= 0) pend[pe] = 1;
        uint8_t* why = E->st_why.data() + (size_t)l * NE;
        for (size_t oi = 0; oi < order.size(); oi++) {
            const int e = order[oi];
            if (resident(e) || pend[e] || W.hfmt[e] != pool_fmt(E, W.lid) || !W.hx[e]) continue;
            if (asg[oi] >= NC) { why[e] = 1; continue; }   // CPU class: no staged bytes
            cand[e] = 1;
            scard[e] = asg[oi];
            why[e] = 4;   // staged, not (yet) chosen
        }
        const std::vector<float> sc = st_scores(E, W);
        tpairs = seedtier::plan(NE, sth, sc.data(), cand.data(), scard.data(), st_slots(E, W, cnt.data()), E->hostx || g_st_local,
                                g_st_min, g_st_max);
        for (const auto& p : tpairs) {
            tslot[p.e] = p.j;
            tcard[p.e] = scard[p.e];
        }
    };
    // [dsv4-pf2-cpu] CPU experts (asg = NC): rows into h_cy in order, started now (the workers wait for the xq D2H
    // and for the previous layer's adds of h_cy); the owner adds each one's rows at its place in `order`
    std::vector<PfCpu::Job> cjobs;
    std::vector<int> cjob(order.size(), -1);
    {
        size_t off = 0;
        for (size_t oi = 0; oi < order.size(); oi++)
            if (asg[oi] == NC) {
                const int e = order[oi];
                cjob[oi] = (int)cjobs.size();
                cjobs.push_back({W.hx[e], (uint8_t)W.hfmt[e], cnt[e], E->h_rows + base[e], wts.data() + base[e], E->h_cy + off * D});
                off += (size_t)cnt[e];
            }
    }
    const auto cpu_t0 = clk::now();
    // review cpu L3: the workers read cjobs / wts / h_rows: every exit from here on waits for them first
    struct CpuJoin { PfCpu* p = nullptr; ~CpuJoin() { if (p) p->wait_all(); } } cpu_join;
    if (!cjobs.empty()) {
        DCK(cudaStreamWaitEvent(c.cxs, c.ev_q, 0));
        if (xqh)   // [dsv4-pf8-xqh] the packed rows (after the pushes: same stream)
            DCK(cudaMemcpyAsync(E->h_cxq, opk, pkb, cudaMemcpyDeviceToHost, c.cxs));
        else
            DCK(cudaMemcpyAsync(E->h_cxq, xq, (size_t)n * D * 2, cudaMemcpyDeviceToHost, c.cxs));
        DCK(cudaEventRecord(c.ev_cxq, c.cxs));
        cpu_join.p = &E->pfcpu;
        cudaEvent_t exq = c.ev_cxq, ely = E->cy_last;
        E->pfcpu.run(E->h_cxq, (int)cjobs.size(), cjobs.data(), [exq, ely] {
            DCK(cudaEventSynchronize(exq));
            if (ely) DCK(cudaEventSynchronize(ely));
        }, xqh ? (const int8_t*)((const uint8_t*)E->h_cxq + (size_t)n * D) : nullptr);
    }
    // remote work first (it runs beside the owner's own loop)
    std::vector<int> yoff(order.size(), -1), pxi(order.size(), -1);
    std::vector<char> rwork(NC, 0);   // R12 (review r11 L1): cards that wrote rows into their phase region
    std::vector<char> stu(NC, 0);     // [d14-200-seedtier] cards whose cpd carries W13 copies of this call (each card's own thread)
    std::unique_ptr<std::atomic<uint8_t>[]> spk(new std::atomic<uint8_t>[NC]);   // cards whose gq8s packs W13 slots (any thread)
    for (int k = 0; k < NC; k++) spk[k].store(0, std::memory_order_relaxed);
    // [dsv4-pf9-hsum] helpers that add their experts' rows into one dense partial sum S_k (their own order); the owner
    // adds its own / CPU rows in `order`, then S_1, S_2 (order-only: the sums are regrouped). DSV4_NOHSUM=1 off
    const bool hsum = pd && !E_hsum_off && !E->hostx && !pdchk;
    std::vector<char> hsk(NC, 0);
    std::vector<int> mmax_k(NC, 0);
    std::unique_ptr<std::atomic<uint8_t>[]> hsr(new std::atomic<uint8_t>[NC]);   // S_k's event recorded
    for (int k = 0; k < NC; k++) hsr[k].store(0, std::memory_order_relaxed);
    std::unique_ptr<std::atomic<uint8_t>[]> pxr(new std::atomic<uint8_t>[order.size() + 1]);   // [dsv4-pf-mtq]
    for (size_t i = 0; i < order.size(); i++) pxr[i].store(0, std::memory_order_relaxed);
    std::vector<std::function<void()>> rfn;
    std::vector<std::thread> rth;
    struct RthJoin { std::vector<std::thread>& t; ~RthJoin() { for (auto& x : t) if (x.joinable()) x.join(); } } rth_join{rth};
    if (pd) {
        // [dsv4-pf8-xqh] the pushes done before c.ev: the helpers keep one cross-card wait (a second one per helper cost
        // ~2 ms of host enqueue lag per layer at 2.5K); DSV4_XQH_EW=1: the helpers wait ev_xqd themselves (earlier unpack)
        if (xqh && !E_xqh_ew && !xq_pull) DCK(cudaStreamWaitEvent(st, c.ev_xqd, 0));
        DCK(cudaEventRecord(c.ev, st));   // xq, rows, weights ready on the owner
        for (int k = 0; k < NC; k++) {
            if (k == W.card) continue;
            Card& r = E->cards[k];
            std::vector<int> mine;
            size_t rows = 0;
            int mmax = 0;
            for (size_t oi = 0; oi < order.size(); oi++)
                if (asg[oi] == k) mmax = std::max(mmax, cnt[order[oi]]);
            // the card's phase region holds xq, the per-expert result rows and one expert's temporaries; experts past
            // its capacity go back to the owner (long chunks)
            const size_t fixed = (size_t)n * D * 2 + (size_t)mmax * (2 * INTER * 4 + INTER * 4 + INTER * 2) + 4096;
            const size_t avail = r.phase_bytes - (pfx ? (size_t)std::min(r.pf_ns, r.pf_np) * E->pfx_xb : 0);   // [dsv4-pf3-pfx] below the slots
            size_t cap_rows = avail > fixed ? (avail - fixed) / ((size_t)D * 4) : 0;
            // [dsv4-pf9-hsum] dense partial sum S [n][D] fp32 of its first experts (one expert's rows [mmax][D] as the
            // temporary), its last experts (up to DSV4_HSUM_TAIL of its rows) as rows; only where S has fewer bytes
            // than the rows it replaces
            size_t trows = 0;
            for (size_t oi = 0; oi < order.size(); oi++)
                if (asg[oi] == k) trows += (size_t)cnt[order[oi]];
            const size_t rbmax = n < E_hsum_tmaxn ? (size_t)(E_hsum_tail * (double)trows) : 0;
            const size_t fixed_hs = fixed + ((size_t)n + mmax + rbmax) * D * 4;
            if (hsum && trows - rbmax >= (size_t)n && avail >= fixed_hs) {
                hsk[k] = 1;
                cap_rows = (size_t)-1 / 2;
            }
            if (E->hostx) {   // [dsv4-rel-hostx]: the host rows buffer (one chunk of rows)
                // (one chunk of rows; two with more than 3 cards, else the owner keeps half of a full chunk's expert rows)
                const size_t hc = (size_t)std::max(E->o.chunk, MAXR) * (NC > 3 ? 2 : 1);
                if (!r.hrows && !r.hrows_off && cudaHostAlloc((void**)&r.hrows, hc * D * 4, cudaHostAllocPortable | cudaHostAllocMapped) != cudaSuccess) {
                    cudaGetLastError();   // no host RAM for it now: this card helps no more, the owner computes its experts
                    r.hrows = nullptr;
                    r.hrows_off = true;
                    logf_("warning: no pinned host RAM for the prefill rows of card %d: long prompts run slower until a restart\n", k);
                }
                cap_rows = r.hrows ? std::min(cap_rows, hc) : 0;
            }
            int nback = 0;
            for (size_t oi = 0; oi < order.size(); oi++)
                if (asg[oi] == k) {
                    if (rows + cnt[order[oi]] > cap_rows) {
                        asg[oi] = W.card;
                        pfj[oi] = -1;   // [dsv4-pf3-pfx] (the owner stages it: the slot is on this card)
                        nback++;
                        continue;
                    }
                    mine.push_back((int)oi);
                    yoff[oi] = hsk[k] ? 0 : (int)rows;
                    rows += cnt[order[oi]];
                }
            if (pf) g_pf.cnt[l][W.card].ex[PC_BACK] += nback;
            mmax_k[k] = mmax;
            if (nback) {
                static int said = 0;
                if (said++ < 3) logf_("prefill layer %d n %d: %d experts of card %d back to the owner (phase region)\n", l, n, nback, k);
            }
            if (mine.empty()) continue;
            rwork[k] = 1;
            if (hsk[k] && !r.ev_hs) {
                DevGuard dg(r.dev);
                DCK(cudaEventCreateWithFlags(&r.ev_hs, cudaEventDisableTiming));
            }
            if ((int)r.ev_px.size() < NE) {   // (created here, before any helper thread reads the vector)
                DevGuard dg(r.dev);
                for (int i = (int)r.ev_px.size(); i < NE; i++) {
                    cudaEvent_t ev;
                    DCK(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming));
                    r.ev_px.push_back(ev);
                }
            }
            // [dsv4-pf-mtq]: this card's expert work is enqueued by a helper thread (beside the owner's enqueue); the
            // owner waits for an expert's event only after the helper recorded it (pxr). Invariants (review pf L3): c.ev
            // is not re-recorded before the helpers are joined (below, before the R12 events); helpers never take
            // seeded experts (seed_slot experts stay on the owner) and touch only their own card's state
            // (r.stage / st_ready / st_free / natbuf / blas / ev_px[j]) plus pxi / pxr entries of their own experts.
            // [d14-200-seedtier] exception: a W13 seed copy writes a pool slot on any card (P2P) from the helper's cpd,
            // with the repack on the slot card's gq8s under gq8_pack_after's mutex; tables change only after the join
            rfn.push_back([&, k, rows, mmax, mine, rbmax]() mutable {
            Card& r = E->cards[k];
            DevGuard dg(r.dev);
            cudaStream_t rs = r.st;
            const bool hs = hsk[k];
            bf16* rxq = (bf16*)r.phase;
            float* rY = (float*)(rxq + (size_t)n * D);   // (hsum: one expert's rows [mmax][D], then S [n][D])
            float* rS = hs ? rY + (size_t)mmax * D : nullptr;   // then the tail experts' rows [rbmax][D]
            float* rH = hs ? rS + ((size_t)n + rbmax) * D : rY + rows * D;
            float* rhf = rH + (size_t)mmax * 2 * INTER;
            bf16* rhq = (bf16*)(rhf + (size_t)mmax * INTER);
            if (xqh) {   // [dsv4-pf8-xqh] the pushed packed rows -> bf16 rows (bit-exact), then the lists
                uint8_t* rpk = xb_tail(r);
                DCK(cudaStreamWaitEvent(rs, E_xqh_ew && !xq_pull ? c.ev_xqd : c.ev, 0));
                if (xq_pull) DCK(cudaMemcpyAsync(rpk, opk, pkb, cudaMemcpyDefault, rs));   // (the helper pulls)
                k_fp8_unpk<<<cdiv((size_t)n * D / 8, 256), 256, 0, rs>>>(rpk, (const int8_t*)(rpk + (size_t)n * D), n, D, rxq);
                if (E_xqh_ew && !xq_pull) DCK(cudaStreamWaitEvent(rs, c.ev, 0));
                if (pf) pf_rec(E, k, 0, rs, l, PK_RWAIT);
            } else {
                DCK(cudaStreamWaitEvent(rs, c.ev, 0));
                if (pf) pf_rec(E, k, 0, rs, l, PK_RWAIT);
                DCK(cudaMemcpyAsync(rxq, xq, (size_t)n * D * 2, cudaMemcpyDefault, rs));
            }
            DCK(cudaMemcpyAsync(r.rows, c.rows, (size_t)acc * 4, cudaMemcpyDefault, rs));
            DCK(cudaMemcpyAsync(r.rwt, c.rwt, (size_t)acc * 4, cudaMemcpyDefault, rs));
            if (hs) DCK(cudaMemsetAsync(rS, 0, (size_t)n * D * 4, rs));   // [dsv4-pf9-hsum]
            if (pf) pf_rec(E, k, 0, rs, l, PK_RXQ);
            if (!E_ilv_off) {   // [dsv4-pf-ilv]: residents while the staged copies are in flight (rows go to yoff: any order)
                std::vector<char> sgf(mine.size());
                std::vector<size_t> by(mine.size());
                std::vector<int> rr(mine.size());
                std::vector<XFmt> fm(mine.size());
                for (size_t i = 0; i < mine.size(); i++) {
                    const int e = order[mine[i]];
                    sgf[i] = !remote(e) && !premote(e) && pfj[mine[i]] < 0;   // [dsv4-pf3-pfx]: prefetched = resident
                    by[i] = sgf[i] ? expert_bytes((XFmt)W.hfmt[e]) : 0;   // (review pf L6: only staged ones are read)
                    rr[i] = cnt[e];
                    fm[i] = remote(e) ? XF_FP4 : premote(e) ? pool_fmt(E, W.lid) : (XFmt)W.hfmt[e];
                }
                const std::vector<int> pl = ilv_plan(sgf, by, rr, fm, 2.0);
                std::vector<int> m2(mine.size());
                for (size_t i = 0; i < pl.size(); i++) m2[i] = mine[pl[i]];
                mine.swap(m2);
            }
            std::vector<int> stg;   // staged ones (host experts) in this card's order
            for (int oi : mine)
                if (!remote(order[oi]) && !premote(order[oi]) && pfj[oi] < 0) stg.push_back(oi);
            int nA = (int)mine.size();   // [dsv4-pf9-hsum] experts mine[0 .. nA) into S, the rest as rows (yoff past S)
            if (hs) {
                size_t rb = 0;
                while (nA > 0 && rb + (size_t)cnt[order[mine[nA - 1]]] <= rbmax) rb += (size_t)cnt[order[mine[--nA]]];
                size_t o2 = (size_t)mmax + n;
                for (int i = nA; i < (int)mine.size(); i++) {
                    yoff[mine[i]] = (int)o2;
                    o2 += (size_t)cnt[order[mine[i]]];
                }
                if (nA == 0) {
                    DCK(cudaEventRecord(r.ev_hs, rs));
                    hsr[k].store(1, std::memory_order_release);
                }
            }
            int pos = 0;
            auto rcopy = [&](int si) {
                const int b = si % NST, e = order[stg[si]];
                DCK(cudaStreamWaitEvent(r.cp, r.st_free[b], 0));
                const uint8_t* src = stage_src(E, r, W, e, b);   // [dsv4-pf6-link]: before the event (copy interval = DMA)
                if (pf) pf_rec(E, k, 1, r.cp, l, PK_CPWAIT);
                DCK(cudaMemcpyAsync(r.stage[b], src, expert_bytes((XFmt)W.hfmt[e]), cudaMemcpyHostToDevice, r.cp));
                if (pf) pf_rec(E, k, 1, r.cp, l, PK_COPY, -1, (double)expert_bytes((XFmt)W.hfmt[e]), -1, 1);
                DCK(cudaEventRecord(r.st_ready[b], r.cp));
            };
            for (int si = 0; si < std::min<int>(NST, (int)stg.size()); si++) rcopy(si);
            int si = 0, j = 0;
            for (int oi : mine) {
                const int e = order[oi], m = cnt[e];
                mhist_add(m, (XFmt)W.hfmt[e]);
                const bool inA = hs && pos < nA;   // [dsv4-pf9-hsum]
                const bool lastA = hs && pos == nA - 1;
                pos++;
                const uint8_t* wb;
                XFmt f;
                bool r4 = false;   // [d14-200-i2a-wire]: wb is a pool slot held in R4s (DSV4_GQ8)
                const bool sg = !remote(e) && !premote(e) && pfj[oi] < 0;
                const bool xs = pf_sample(k);   // [dsv4-pf-pprof] PPROF=2: this expert's sub-stages
                const int xsid = xs ? g_pf_sid.fetch_add(1) : -1, xaux = (sg ? 3 : 2) * 8 + pf_bin(m);
                if (xs) pf_rec(E, k, 0, rs, l, PK_XPRE, PK_REXP, 0, xsid, xaux);
                if (pfj[oi] >= 0) {   // [dsv4-pf3-pfx]: copied into this card's slot during the attention
                    DCK(cudaStreamWaitEvent(rs, r.pf_rdy[pfj[oi]], 0));
                    wb = pfx_slot(r, E->pfx_xb, pfj[oi]);
                    f = (XFmt)W.hfmt[e];
                } else if (remote(e)) {
                    wb = slot_ptr(E, W.h_slot[e]);   // this card's own slot
                    f = XF_FP4;
                } else if (premote(e)) {   // R16: this card's own pool slot
                    wb = pool_slot_ptr(E, c, W.lid, W.h_dslot[e]);
                    f = pool_fmt(E, W.lid);
                    r4 = gq8_on(E) && gq8_fmt_any(f);   // review M2
                } else {
                    DCK(cudaStreamWaitEvent(rs, r.st_ready[si % NST], 0));
                    wb = r.stage[si % NST];
                    f = (XFmt)W.hfmt[e];
                }
                if (xs) pf_rec(E, k, 0, rs, l, PK_XWAIT, PK_REXP, 0, xsid, xaux);
                MatView mv[3];
                expert_views(f, wb, mv);
                if (!E_fx_off && m <= E_fx_max && fx_ok(f) && !r4) {   // [dsv4-pf2-fx] (R4s: dequant + GEMM)
                    float* Yo = rY + (size_t)yoff[oi] * D;
                    if (xs) pf_rec(E, k, 0, rs, l, PK_XDQ, PK_REXP, 0, xsid, xaux);
                    fxd_part(f, 0, mv, rxq, r.rows + base[e], r.rwt + base[e], m, r.d_gg, rhq, Yo, rs);
                    if (xs) pf_rec(E, k, 0, rs, l, PK_XG1, PK_REXP, 0, xsid, xaux);
                    if (xs) pf_rec(E, k, 0, rs, l, PK_XGQ, PK_REXP, 0, xsid, xaux);
                    fxd_part(f, 1, mv, rxq, r.rows + base[e], r.rwt + base[e], m, r.d_gg, rhq, Yo, rs);
                    bool fr = false;   // [d14-200-seedtier] W13: the free events recorded on cpd after the seed copy
                    if (stt && tslot[e] >= 0 && tcard[e] == k && (sg || pfj[oi] >= 0)) {
                        cudaEvent_t fe[2];
                        int nf = 0;
                        if (sg) fe[nf++] = r.st_free[si % NST];
                        if (pfj[oi] >= 0) fe[nf++] = r.pf_fre[pfj[oi]];
                        st_copy(E, W, r, rs, tslot[e], wb, "W13 seed tier (helper)", fe, nf, spk.get());
                        stu[k] = 1;
                        tcp[e] = 1;
                        fr = true;
                    }
                    if (sg) {   // the stage buffer was read by the fused kernels
                        if (!fr) DCK(cudaEventRecord(r.st_free[si % NST], rs));
                        if (si + NST < (int)stg.size()) rcopy(si + NST);
                        si++;
                    }
                    if (pfj[oi] >= 0 && !fr) DCK(cudaEventRecord(r.pf_fre[pfj[oi]], rs));   // [dsv4-pf3-pfx] slot read
                    if (xs) pf_rec(E, k, 0, rs, l, PK_XG2, PK_REXP, 0, xsid, xaux);
                    if (E->hostx)   // [dsv4-rel-hostx]
                        DCK(cudaMemcpyAsync(r.hrows + (size_t)yoff[oi] * D, Yo, (size_t)m * D * 4, cudaMemcpyDeviceToHost, rs));
                    if (inA) k_scatter_add<<<cdiv((size_t)m * D, 256), 256, 0, rs>>>(Yo, r.rows + base[e], m, rS);   // [dsv4-pf9-hsum]
                    if (xs) pf_rec(E, k, 0, rs, l, PK_XSC, PK_REXP, 0, xsid, xaux);
                    pxi[oi] = j;
                    DCK(cudaEventRecord(r.ev_px[j++], rs));
                    if (lastA) {
                        DCK(cudaEventRecord(r.ev_hs, rs));
                        hsr[k].store(1, std::memory_order_release);
                    }
                    pxr[oi].store(inA ? 2 : 1, std::memory_order_release);
                    continue;
                }
                const int Nm[3] = {INTER, INTER, D}, Km[3] = {D, D, INTER};
                bf16* dsts[3] = {r.w13, r.w13 + (size_t)INTER * D, r.w2};
                for (int q = 0; q < 3; q++) {
                    if (f == XF_FP4)
                        k_deq_fp4v<<<cdiv((size_t)Nm[q] * Km[q] / 16, 256), 256, 0, rs>>>(mv[q].q, (const uint8_t*)mv[q].s,
                                                                                         Nm[q], Km[q], dsts[q]);
                    else if (is_iq(mat_fmt(f, q)))   // R16 [dsv4-gguf-iq] ([d14-200-i2a-wire]: R4s-aware on a pool slot)
                        (r4 ? gq8_deq_launch : gg_deq_launch)(mat_fmt(f, q), mv[q].q, mv[q].s, Nm[q], Km[q], r.d_gg, dsts[q], rs);
                    else
                        k_deq_cb8<<<cdiv((size_t)Nm[q] * Km[q] / 8, 256), 256, 0, rs>>>(
                            mv[q].q, (const __half*)mv[q].s, Nm[q], Km[q], cb_bits(mat_fmt(f, q)),
                            r.d_cb + (mat_fmt(f, q) == XF_CB3 ? 0 : 16), dsts[q]);
                }
                if (xs) pf_rec(E, k, 0, rs, l, PK_XDQ, PK_REXP, 0, xsid, xaux);
                bool fr = false;   // [d14-200-seedtier] W13
                if (stt && tslot[e] >= 0 && tcard[e] == k && (sg || pfj[oi] >= 0)) {
                    cudaEvent_t fe[2];
                    int nf = 0;
                    if (sg) fe[nf++] = r.st_free[si % NST];
                    if (pfj[oi] >= 0) fe[nf++] = r.pf_fre[pfj[oi]];
                    st_copy(E, W, r, rs, tslot[e], wb, "W13 seed tier (helper)", fe, nf, spk.get());
                    stu[k] = 1;
                    tcp[e] = 1;
                    fr = true;
                }
                if (sg) {
                    if (!fr) DCK(cudaEventRecord(r.st_free[si % NST], rs));
                    if (si + NST < (int)stg.size()) rcopy(si + NST);
                    si++;
                }
                if (pfj[oi] >= 0 && !fr) DCK(cudaEventRecord(r.pf_fre[pfj[oi]], rs));   // [dsv4-pf3-pfx] dequantized
                const int* rws = r.rows + base[e];
                float* Yo = rY + (size_t)yoff[oi] * D;
                k_gather_bf16<<<cdiv((size_t)m * D / 8, 256), 256, 0, rs>>>(rxq, D, rws, m, r.xb);
                gemm_bf16(r.blas, r.xb, D, r.w13, D, rH, 2 * INTER, m, 2 * INTER, D);
                if (xs) pf_rec(E, k, 0, rs, l, PK_XG1, PK_REXP, 0, xsid, xaux);
                k_glu_rows<<<cdiv((size_t)m * INTER, 256), 256, 0, rs>>>(rH, r.rwt + base[e], m, rhf);
                q_fp8(rs, rhf, INTER, m, INTER, nullptr, 0, rhq, INTER);
                if (xs) pf_rec(E, k, 0, rs, l, PK_XGQ, PK_REXP, 0, xsid, xaux);
                gemm_bf16(r.blas, rhq, INTER, r.w2, INTER, Yo, D, m, D, INTER);
                if (xs) pf_rec(E, k, 0, rs, l, PK_XG2, PK_REXP, 0, xsid, xaux);
                if (E->hostx)   // [dsv4-rel-hostx]
                    DCK(cudaMemcpyAsync(r.hrows + (size_t)yoff[oi] * D, Yo, (size_t)m * D * 4, cudaMemcpyDeviceToHost, rs));
                if (inA) k_scatter_add<<<cdiv((size_t)m * D, 256), 256, 0, rs>>>(Yo, rws, m, rS);   // [dsv4-pf9-hsum]
                if (xs) pf_rec(E, k, 0, rs, l, PK_XSC, PK_REXP, 0, xsid, xaux);
                pxi[oi] = j;
                DCK(cudaEventRecord(r.ev_px[j++], rs));
                if (lastA) {
                    DCK(cudaEventRecord(r.ev_hs, rs));
                    hsr[k].store(1, std::memory_order_release);
                }
                pxr[oi].store(inA ? 2 : 1, std::memory_order_release);
            }
            if (pf) pf_rec(E, k, 0, rs, l, PK_REXP);
            });
        }
        st_plan();   // [d14-200-seedtier] (the helpers read tslot / tcard)
        if (E_mtq_off || rfn.size() < 1)
            for (auto& f : rfn) f();
        else
            for (size_t i = 0; i < rfn.size(); i++)
                try {
                    rth.emplace_back([&, i] {
                        pf_helper_pin(E, (int)i);
                        rfn[i]();
                    });
                } catch (const std::system_error&) {   // review pf L1: no thread: this card's work inline
                    rfn[i]();
                }
        DCK(cudaSetDevice(c.dev));
    } else
        st_plan();   // [d14-200-seedtier]
    std::vector<int> shadow;   // (pdchk) remote assignment kept for the comparison; the owner computes everything
    static unsigned* d_badk[MAXCARDS] = {};
    unsigned* d_bad = nullptr;
    if (pd && pdchk) {
        shadow = asg;
        for (auto& a : asg) a = W.card;
        if (!d_badk[W.card]) d_badk[W.card] = (unsigned*)dmalloc(64);   // (current device = the owner)
        d_bad = d_badk[W.card];
        DCK(cudaMemsetAsync(d_bad, 0, 8, st));
    }
    // staged experts of the owner (host, other card, borrowed): through the copy stream, 3 buffers, in processing order
    std::vector<int> cold, sidx(order.size(), -1);
    for (size_t oi = 0; oi < order.size(); oi++)
        if (!local(order[oi]) && asg[oi] == W.card && pfj[oi] < 0) {   // [dsv4-pf3-pfx] (prefetched: not staged)
            sidx[oi] = (int)cold.size();
            cold.push_back(order[oi]);
        }
    const int nc = (int)cold.size();
    auto enqueue_copy = [&](int ci) {
        int b = ci % NST;
        int e = cold[ci];
        DCK(cudaStreamWaitEvent(c.cp, c.st_free[b], 0));
        // [dsv4-pf6-link] (review pf6 M1): a host copy's source (re-packed when there is no host copy) before the event
        const bool hcp = !remote(e) && !bck(e) && !(!W.hx[e] && premote(e));
        const uint8_t* hsrc = hcp ? stage_src(E, c, W, e, b) : nullptr;
        if (pf) pf_rec(E, pfo, 1, c.cp, l, PK_CPWAIT);
        if (remote(e))
            DCK(cudaMemcpyPeerAsync(c.stage[b], c.dev, slot_ptr(E, W.h_slot[e]), E->cards[gs_card(W.h_slot[e])].dev,
                                    expert_bytes(XF_FP4), c.cp));
        else if (bck(e)) ck_copy(E, l, e, c.stage[b], c.cp);   // review r9 M1: borrowed, lossy host copy: FP4 bytes
        else if (!W.hx[e] && premote(e))   // review r16 M1: a static pool expert (no host copy) back on the owner: its slot
        {
            DCK(cudaMemcpyPeerAsync(c.stage[b], c.dev, pool_slot_ptr(E, c, W.lid, W.h_dslot[e]),
                                    E->cards[gs_card(W.h_dslot[e])].dev, expert_bytes(pool_fmt(E, W.lid)), c.cp));
            gq8_out(E, W.lid, c, c.stage[b], c.cp);   // [d14-200-i2a-wire]: stage buffers hold GGUF order
        }
        else DCK(cudaMemcpyAsync(c.stage[b], hsrc, expert_bytes((XFmt)W.hfmt[e]), cudaMemcpyHostToDevice, c.cp));
        if (pf)   // (bytes: peer / host copy sizes as enqueued above; aux 1 = host -> card copy, review pf6 M2)
            pf_rec(E, pfo, 1, c.cp, l, PK_COPY, -1,
                   (double)(remote(e) ? expert_bytes(XF_FP4) : bck(e) ? expert_bytes(XF_FP4)
                            : (!W.hx[e] && premote(e)) ? expert_bytes(pool_fmt(E, W.lid)) : expert_bytes((XFmt)W.hfmt[e])),
                   -1, hcp ? 1 : 0);
        DCK(cudaEventRecord(c.st_ready[b], c.cp));
    };
    if (pf) {   // [dsv4-pf-pprof] counters per class (card that computes the expert) and the host-expert histogram
        g_pf.lh[l].build += ms_since(pf_tb);
        for (size_t oi = 0; oi < order.size(); oi++) {
            const int e = order[oi], m = cnt[e], k = asg[oi];
            if (k >= NC) continue;   // [dsv4-pf2-cpu] (CPU experts: the pfcpu log line)
            PfCnt& C = g_pf.cnt[l][k];
            auto add = [&](int cl) { C.ex[cl]++; C.rows[cl] += m; };
            bool host = false;
            if (!W.bor.empty() && W.bor[e]) add(PC_BORROW);
            else if (k != W.card) {
                if (remote(e)) add(PC_REMRES);
                else if (premote(e)) add(PC_POOLREM);
                else { add(PC_HOSTREM); host = true; }
            } else if (local(e)) add(PC_LOCAL);
            else if (bck(e)) add(PC_BORROW);
            else if (remote(e) || (!W.hx[e] && premote(e))) add(PC_P2POWN);
            else { add(PC_HOSTOWN); host = true; }
            if (seed_slot[e] >= 0) add(PC_SEED);
            if (host && !W.hx[e]) add(PC_COPYLESS);
            if (host) {
                const int b = pf_bin(m);
                g_pf.hist_ex[b]++;
                g_pf.hist_rows[b] += m;
                g_pf.hist_bytes[b] += (double)expert_bytes((XFmt)W.hfmt[e]);
            }
        }
    }
    for (int ci = 0; ci < std::min(NST, nc); ci++) enqueue_copy(ci);
    bool pf_res = false;
    // [dsv4-pf-ilv] owner: its experts (local and staged) are computed first, in an interleaved order (staged ones in
    // their copy order, locals while a copy is in flight), each into its own rows of the phase region's spare part,
    // then all rows are added in `order` (the same sums in the same order). The owner stream no longer stops at a
    // remote card's rows while it still has work of its own. Experts past the spare rows run in order as before.
    std::vector<float*> eptr(order.size(), nullptr);
    std::vector<std::pair<char, int>> ops;   // (1 = early compute, 0 = in order, oi)
    ops.reserve(order.size() * 2);
    if (!E_ilv_off && shadow.empty()) {
        uint8_t* sp = (uint8_t*)(hq + (size_t)n * INTER);
        sp = (uint8_t*)(((uintptr_t)sp + 255) & ~(uintptr_t)255);
        const size_t used = (size_t)(sp - (uint8_t*)c.phase);
        const size_t avail = c.phase_bytes - (pfx ? (size_t)std::min(c.pf_ns, c.pf_np) * E->pfx_xb : 0);   // [dsv4-pf3-pfx] below the slots
        size_t cap = avail > used ? (avail - used) / ((size_t)D * 4) : 0;
        std::vector<int> own;
        std::vector<char> sgf;
        std::vector<size_t> by;
        std::vector<int> rr;
        std::vector<XFmt> fm;
        for (size_t oi = 0; oi < order.size(); oi++)
            if (asg[oi] == W.card) {
                const int e = order[oi];
                own.push_back((int)oi);
                fm.push_back(sidx[oi] >= 0 ? (remote(e) || bck(e) ? XF_FP4 : (XFmt)W.hfmt[e]) : mfmt(e));
                sgf.push_back(sidx[oi] >= 0);
                by.push_back(remote(e) || bck(e) ? expert_bytes(XF_FP4)
                              : (!W.hx[e] && premote(e)) ? expert_bytes(pool_fmt(E, W.lid)) : expert_bytes((XFmt)W.hfmt[e]));
                rr.push_back(cnt[e]);
            }
        const std::vector<int> pl = ilv_plan(sgf, by, rr, fm, 2.0);
        // arenas: the spare part of the phase region, then the rows of Y above the largest in-order expert
        int mloc = 0;
        for (int r0 : rr) mloc = std::max(mloc, r0);
        size_t top = 0, ytop = (size_t)mloc;
        for (int i : pl) {   // a prefix of the plan (staged ones stay a prefix of the copy order)
            const int oi = own[i], m = cnt[order[oi]];
            if (top + (size_t)m <= cap) {
                eptr[oi] = (float*)sp + top * D;
                top += (size_t)m;
            } else if (ytop + (size_t)m <= (size_t)n) {
                eptr[oi] = Y + ytop * D;
                ytop += (size_t)m;
            } else
                break;
            ops.push_back({1, oi});
        }
    }
    // [dsv4-pf8-ovl] the owner's early experts (own arena rows) run on a second stream (sxc, own cuBLAS handle) while
    // st adds the rows in `order` (remote rows read over the link, CPU rows): compute beside the link-bound adds. Same
    // kernels on the same inputs, same add order (bit-identical). DSV4_NOOVL=1: one stream as before
    static const bool ovl_off = getenv("DSV4_NOOVL") != nullptr || getenv("DSV4_FXCHK") != nullptr;
    std::vector<int> eidx(order.size(), -1);
    int neo = 0;
    for (const auto& op : ops)
        if (op.first == 1) eidx[op.second] = neo++;
    const bool ovl = !ovl_off && neo > 0 && shadow.empty() && pd && c.sxc && c.blas2;   // review pf8 M1: made at load
    bool ojoin = false;
    if (ovl) {
        while ((int)c.ev_oe.size() < neo) {
            cudaEvent_t ev;
            DCK(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming));
            c.ev_oe.push_back(ev);
        }
        DCK(cudaEventRecord(c.ev_ox, st));   // xq, rows, weights, shared expert enqueued before
        DCK(cudaStreamWaitEvent(c.sxc, c.ev_ox, 0));
    }
    for (size_t oi = 0; oi < order.size(); oi++) ops.push_back({0, (int)oi});
    bool oend = false;
    // [dsv4-pf9-hsum] S_1, S_2 added in card order (on st) once each helper recorded its event
    bool sdone = false;
    auto add_s = [&]() {
        sdone = true;
        int hk[MAXCARDS], nh = 0;
        for (int k = 0; k < NC; k++)
            if (hsk[k] && rwork[k]) hk[nh++] = k;
        if (!E_hsred_off && !E->hostx && NC == 3 && nh == 2) {   // [dsv4-pf15-hsred] (two helpers)
            for (int i = 0; i < 2; i++)
                for (int sp = 0; !hsr[hk[i]].load(std::memory_order_acquire); sp++) if (sp < 4096) _mm_pause(); else std::this_thread::yield();
            Card* H2[2] = {&E->cards[hk[0]], &E->cards[hk[1]]};
            float* S2[2];
            for (int i = 0; i < 2; i++) S2[i] = (float*)((bf16*)H2[i]->phase + (size_t)n * D) + (size_t)mmax_k[hk[i]] * D;
            const int hr = n / 2, nch = std::min(E_hsred_nch, std::max(1, hr));
            auto rr = [&](int half, int ci, int& r0, int& r1) {   // rows of chunk ci of half 0 [0, hr) / 1 [hr, n)
                const int a = half ? hr : 0, b = half ? n : hr;
                r0 = a + (int)((long)(b - a) * ci / nch);
                r1 = a + (int)((long)(b - a) * (ci + 1) / nch);
            };
            for (int half = 0; half < 2; half++) {   // half 0 combined on the second helper, half 1 on the first
                const int x = half ? 0 : 1, y = 1 - x;
                Card& X = *H2[x];
                DevGuard dg(X.dev);
                while ((int)X.ev_hr.size() < 64) {
                    cudaEvent_t ev;
                    DCK(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming));
                    X.ev_hr.push_back(ev);
                }
                DCK(cudaStreamWaitEvent(X.ass, X.ev_hs, 0));
                DCK(cudaStreamWaitEvent(X.ass, H2[y]->ev_hs, 0));
                for (int ci = 0; ci < nch; ci++) {
                    int r0, r1;
                    rr(half, ci, r0, r1);
                    if (r1 > r0)
                        k_add4<<<cdiv((size_t)(r1 - r0) * D / 4, 256), 256, 0, X.ass>>>((float4*)(S2[x] + (size_t)r0 * D),
                                                                                       (const float4*)(S2[y] + (size_t)r0 * D),
                                                                                       (size_t)(r1 - r0) * D / 4);
                    DCK(cudaEventRecord(X.ev_hr[ci], X.ass));
                }
            }
            DCK(cudaSetDevice(c.dev));
            if (pf) pf_rec(E, pfo, 0, st, l, PK_XWAIT, pf_res ? PK_MHOST : PK_MRES, 0, -9);
            for (int ci = 0; ci < nch; ci++)
                for (int half = 0; half < 2; half++) {
                    const int x = half ? 0 : 1;
                    int r0, r1;
                    rr(half, ci, r0, r1);
                    DCK(cudaStreamWaitEvent(st, H2[x]->ev_hr[ci], 0));
                    if (r1 > r0)
                        k_add4<<<cdiv((size_t)(r1 - r0) * D / 4, 256), 256, 0, st>>>((float4*)(c.ao + (size_t)r0 * D),
                                                                                    (const float4*)(S2[x] + (size_t)r0 * D),
                                                                                    (size_t)(r1 - r0) * D / 4);
                }
            if (pf) pf_rec(E, pfo, 0, st, l, PK_XSC, pf_res ? PK_MHOST : PK_MRES, 0, -9);
            return;
        }
        for (int k = 0; k < NC; k++) {
            if (!hsk[k] || !rwork[k]) continue;
            Card& r = E->cards[k];
            for (int sp = 0; !hsr[k].load(std::memory_order_acquire); sp++) if (sp < 4096) _mm_pause(); else std::this_thread::yield();
            if (pf) pf_rec(E, pfo, 0, st, l, PK_XWAIT, pf_res ? PK_MHOST : PK_MRES, 0, -9);   // [dsv4-pf15] PFTL: before the S wait
            DCK(cudaStreamWaitEvent(st, r.ev_hs, 0));
            if (pf) pf_rec(E, pfo, 0, st, l, PK_XG2, pf_res ? PK_MHOST : PK_MRES, 0, -9);   // S landed (helper done)
            const float* rS = (const float*)((bf16*)r.phase + (size_t)n * D) + (size_t)mmax_k[k] * D;
            k_add4<<<cdiv((size_t)n * D / 4, 256), 256, 0, st>>>((float4*)c.ao, (const float4*)rS, (size_t)n * D / 4);
            if (pf) pf_rec(E, pfo, 0, st, l, PK_XSC, pf_res ? PK_MHOST : PK_MRES, 0, -9);   // S added (peer read)
        }
    };
    for (const auto& op : ops) {
        const size_t oi = (size_t)op.second;
        const bool early = op.first == 1;
        if (ovl && !early && !oend) {   // all early experts enqueued on sxc
            DCK(cudaEventRecord(c.ev_oxe, c.sxc));
            oend = true;
        }
        int e = order[oi];
        int m = cnt[e];
        if (pf && !early && !pf_res && !resident(e)) { pf_rec(E, pfo, 0, st, l, PK_MRES); pf_res = true; }
        if (asg[oi] == NC) {   // [dsv4-pf2-cpu]: computed on the CPU: add its rows (mapped host memory) here, in order
            const int j = cjob[oi];
            for (int sp = 0; !E->pfcpu.done(j); sp++) if (sp < 4096) _mm_pause(); else std::this_thread::yield();
            k_scatter_add<<<cdiv((size_t)m * D, 256), 256, 0, st>>>(cjobs[j].y, c.rows + base[e], m, c.ao);
            continue;
        }
        if (asg[oi] != W.card) {   // R11: computed on card asg: add its rows here, in order
            Card& r = E->cards[asg[oi]];
            uint8_t pv;
            for (int sp = 0; !(pv = pxr[oi].load(std::memory_order_acquire)); sp++) if (sp < 4096) _mm_pause(); else std::this_thread::yield();   // [dsv4-pf-mtq]: its event is recorded
            if (pv == 2) continue;   // [dsv4-pf9-hsum] in S_k
            if (hsk[asg[oi]] && !sdone) add_s();   // (the S sums before the first tail rows of a helper with S)
            const float* Yr = E->hostx ? r.hrows + (size_t)yoff[oi] * D   // [dsv4-rel-hostx]
                                       : (const float*)((bf16*)r.phase + (size_t)n * D) + (size_t)yoff[oi] * D;
            DCK(cudaStreamWaitEvent(st, r.ev_px[pxi[oi]], 0));
            k_scatter_add<<<cdiv((size_t)m * D, 256), 256, 0, st>>>(Yr, c.rows + base[e], m, c.ao);
            continue;
        }
        if (!early && eptr[oi]) {   // computed early: its rows now, at its place
            if (ovl) DCK(cudaStreamWaitEvent(st, c.ev_oe[eidx[oi]], 0));   // [dsv4-pf8-ovl]
            k_scatter_add<<<cdiv((size_t)m * D, 256), 256, 0, st>>>(eptr[oi], c.rows + base[e], m, c.ao);
            continue;
        }
        float* Yd = early ? eptr[oi] : Y;
        // [dsv4-pf8-ovl] early experts on the owner's compute stream (es); the first in-order compute waits for all of them
        const cudaStream_t es = early && ovl ? c.sxc : st;
        const cublasHandle_t eb = early && ovl ? c.blas2 : c.blas;
        if (ovl && !early && !ojoin) {
            DCK(cudaStreamWaitEvent(st, c.ev_oxe, 0));
            ojoin = true;
        }
        const uint8_t* wb;
        XFmt f;
        bool r4 = false;   // [d14-200-i2a-wire]: wb is a pool slot held in R4s (DSV4_GQ8)
        int ci = sidx[oi];
        const bool xs = pf_sample(pfo);   // [dsv4-pf-pprof] PPROF=2
        const int xsid = xs ? g_pf_sid.fetch_add(1) : -1, xaux = (ci >= 0 ? 1 : 0) * 8 + pf_bin(m);
        const int xfam = pf_res ? PK_MHOST : PK_MRES;
        if (xs) pf_rec(E, pfo, 0, es, l, PK_XPRE, xfam, 0, xsid, xaux);
        if (pfj[oi] >= 0) {   // [dsv4-pf3-pfx]: copied into the owner's slot during the attention
            DCK(cudaStreamWaitEvent(es, c.pf_rdy[pfj[oi]], 0));
            wb = pfx_slot(c, E->pfx_xb, pfj[oi]);
            f = (XFmt)W.hfmt[e];
        } else if (ci < 0 && W.h_slot[e] >= 0) {
            wb = slot_ptr(E, W.h_slot[e]);
            f = XF_FP4;
        } else if (ci < 0) {
            wb = pool_slot_ptr(E, c, W.lid, W.h_dslot[e]);   // owner-local pool slot (review r16: premote experts never get here)
            f = pool_fmt(E, W.lid);
            r4 = gq8_on(E) && gq8_fmt_any(f);   // review M2
        } else {
            DCK(cudaStreamWaitEvent(es, c.st_ready[ci % NST], 0));
            wb = c.stage[ci % NST];
            f = remote(e) || bck(e) ? XF_FP4 : (XFmt)W.hfmt[e];
        }
        if (xs) pf_rec(E, pfo, 0, es, l, PK_XWAIT, xfam, 0, xsid, xaux);
        MatView mv[3];
        expert_views(f, wb, mv);
        const int Nm[3] = {INTER, INTER, D}, Km[3] = {D, D, INTER};
        bf16* dsts[3] = {c.w13, c.w13 + (size_t)INTER * D, c.w2};
        const bool fx = !E_fx_off && m <= E_fx_max && fx_ok(f) && !r4;   // [dsv4-pf2-fx] (R4s: dequant + GEMM)
        mhist_add(m, f);
        for (int j = 0; j < 3 && !fx; j++) {
            if (f == XF_FP4)
                k_deq_fp4v<<<cdiv((size_t)Nm[j] * Km[j] / 16, 256), 256, 0, es>>>(mv[j].q, (const uint8_t*)mv[j].s,
                                                                                  Nm[j], Km[j], dsts[j]);
            else if (is_iq(mat_fmt(f, j)))   // R16 [dsv4-gguf-iq] ([d14-200-i2a-wire]: R4s-aware on a pool slot)
                (r4 ? gq8_deq_launch : gg_deq_launch)(mat_fmt(f, j), mv[j].q, mv[j].s, Nm[j], Km[j], c.d_gg, dsts[j], es);
            else
                k_deq_cb8<<<cdiv((size_t)Nm[j] * Km[j] / 8, 256), 256, 0, es>>>(
                    mv[j].q, (const __half*)mv[j].s, Nm[j], Km[j], cb_bits(mat_fmt(f, j)),
                    c.d_cb + (mat_fmt(f, j) == XF_CB3 ? 0 : 16), dsts[j]);
        }
        if (xs) pf_rec(E, pfo, 0, es, l, PK_XDQ, xfam, 0, xsid, xaux);
        if (ci >= 0 && seed_slot[e] >= 0) {   // seed the dynamic tier from the staged bytes
            int j = seed_slot[e];
            const size_t XB3 = expert_bytes(pool_fmt(E, W.lid));
            if (E->vg_nopeer)   // [dsv4-vram-headroom] the pool is a VMM range then: only a peer copy reaches it
                DCK(cudaMemcpyPeerAsync(pool_slot_ptr(E, c, W.lid, W.dpool[j]), pool_card(E, c, W.dpool[j]).dev, wb, c.dev, XB3, es));
            else
            DCK(cudaMemcpyAsync(pool_slot_ptr(E, c, W.lid, W.dpool[j]), wb, XB3, cudaMemcpyDeviceToDevice, es));   // P2P when split
            gq8_in_peer(E, W.lid, pool_card(E, c, W.dpool[j]), pool_slot_ptr(E, c, W.lid, W.dpool[j]), c, es, "W7 prefill seed", wb);   // [d14-200-i2a-wire]
            W.dyn_e[j] = e;
            set_pslot(E, W, e, W.dpool[j]);
            W.score[e] = 64.f * cnt[e] / n;   // as a rate over 64 tokens
            W.score_t[e] = E->dyn_clock;
        }
        const int* rws = c.rows + base[e];
        if (fx) {   // [dsv4-pf2-fx] (the stage buffer is free after the fused kernels read it)
            fxd_part(f, 0, mv, xq, rws, c.rwt + base[e], m, c.d_gg, hq, Yd, es);
            if (xs) pf_rec(E, pfo, 0, es, l, PK_XG1, xfam, 0, xsid, xaux);
            if (xs) pf_rec(E, pfo, 0, es, l, PK_XGQ, xfam, 0, xsid, xaux);
            fxd_part(f, 1, mv, xq, rws, c.rwt + base[e], m, c.d_gg, hq, Yd, es);
            // [dsv4-pf2-fx] debug DSV4_FXCHK=1: the old path beside the fused one on the owner card, compared (experts
            // computed on the other cards are not checked: DSV4_PDCHK=1 moves all of them to the owner); logs rel L2 > 1e-3
            static const bool fxchk = getenv("DSV4_FXCHK") != nullptr;
            if (fxchk && m <= 512) {
                static float* Yc[8] = {};   // (debug only: kept for the process, 512 x D floats per card)
                if (!Yc[c.dev]) DCK(cudaMalloc(&Yc[c.dev], (size_t)512 * D * 4));
                for (int j = 0; j < 3; j++) gg_deq_launch(mat_fmt(f, j), mv[j].q, mv[j].s, Nm[j], Km[j], c.d_gg, dsts[j], es);
                k_gather_bf16<<<cdiv((size_t)m * D / 8, 256), 256, 0, es>>>(xq, D, rws, m, Xe);
                gemm_bf16(eb, Xe, D, c.w13, D, H, 2 * INTER, m, 2 * INTER, D);
                k_glu_rows<<<cdiv((size_t)m * INTER, 256), 256, 0, es>>>(H, c.rwt + base[e], m, hf);
                q_fp8(es, hf, INTER, m, INTER, nullptr, 0, hq, INTER);
                gemm_bf16(eb, hq, INTER, c.w2, INTER, Yc[c.dev], D, m, D, INTER);
                std::vector<float> a((size_t)m * D), b((size_t)m * D);
                DCK(cudaMemcpyAsync(a.data(), Yc[c.dev], a.size() * 4, cudaMemcpyDeviceToHost, es));
                DCK(cudaMemcpyAsync(b.data(), Yd, b.size() * 4, cudaMemcpyDeviceToHost, es));
                DCK(cudaStreamSynchronize(es));
                double se = 0, sr = 0;
                for (size_t i = 0; i < a.size(); i++) { se += (double)(a[i] - b[i]) * (a[i] - b[i]); sr += (double)a[i] * a[i]; }
                if (se > 1e-6 * sr) logf_("FXCHK layer %d expert %d m %d fmt %d: rel L2 %.3e (staged %d)\n", l, e, m, (int)f, sqrt(se / (sr + 1e-30)), ci >= 0 ? 1 : 0);
            }
        }
        // [d14-200-seedtier] W13: forked here, after every read of src on es (dequant or the fused kernels), so the
        // event that frees src (recorded on cpd after the copy) also follows those reads
        bool fr = false;
        if (stt && tslot[e] >= 0 && tcard[e] == W.card && (ci >= 0 || pfj[oi] >= 0)) {
            cudaEvent_t fe[2];
            int nf = 0;
            if (ci >= 0) fe[nf++] = c.st_free[ci % NST];
            if (pfj[oi] >= 0) fe[nf++] = c.pf_fre[pfj[oi]];
            st_copy(E, W, c, es, tslot[e], wb, "W13 seed tier (owner)", fe, nf, spk.get());
            stu[W.card] = 1;
            tcp[e] = 1;
            fr = true;
        }
        if (ci >= 0) {
            if (!fr) DCK(cudaEventRecord(c.st_free[ci % NST], es));
            if (ci + NST < nc) enqueue_copy(ci + NST);
        }
        if (pfj[oi] >= 0 && !fr) DCK(cudaEventRecord(c.pf_fre[pfj[oi]], es));   // [dsv4-pf3-pfx] slot read
        if (fx) {
            if (xs) pf_rec(E, pfo, 0, es, l, PK_XG2, xfam, 0, xsid, xaux);
        } else {
        k_gather_bf16<<<cdiv((size_t)m * D / 8, 256), 256, 0, es>>>(xq, D, rws, m, Xe);
        gemm_bf16(eb, Xe, D, c.w13, D, H, 2 * INTER, m, 2 * INTER, D);
        if (xs) pf_rec(E, pfo, 0, es, l, PK_XG1, xfam, 0, xsid, xaux);
        k_glu_rows<<<cdiv((size_t)m * INTER, 256), 256, 0, es>>>(H, c.rwt + base[e], m, hf);
        q_fp8(es, hf, INTER, m, INTER, nullptr, 0, hq, INTER);
        if (xs) pf_rec(E, pfo, 0, es, l, PK_XGQ, xfam, 0, xsid, xaux);
        gemm_bf16(eb, hq, INTER, c.w2, INTER, Yd, D, m, D, INTER);
        if (xs) pf_rec(E, pfo, 0, es, l, PK_XG2, xfam, 0, xsid, xaux);
        }
        if (early && ovl) {   // [dsv4-pf8-ovl] its rows written: the in-order add on st waits for this event
            DCK(cudaEventRecord(c.ev_oe[eidx[oi]], c.sxc));
        }
        if (early) continue;   // [dsv4-pf-ilv] (no sampled scatter event: its add comes later)
        if (!shadow.empty() && shadow[oi] != W.card) {
            Card& r = E->cards[shadow[oi]];
            const float* Yr = E->hostx ? r.hrows + (size_t)yoff[oi] * D   // [dsv4-rel-hostx]
                                       : (const float*)((bf16*)r.phase + (size_t)n * D) + (size_t)yoff[oi] * D;
            for (int sp = 0; !pxr[oi].load(std::memory_order_acquire); sp++) if (sp < 4096) _mm_pause(); else std::this_thread::yield();   // [dsv4-pf-mtq]
            DCK(cudaStreamWaitEvent(st, r.ev_px[pxi[oi]], 0));
            k_cmp_bits<<<cdiv((size_t)m * D, 256), 256, 0, st>>>(Y, Yr, (size_t)m * D, d_bad);
        }
        k_scatter_add<<<cdiv((size_t)m * D, 256), 256, 0, st>>>(Y, rws, m, c.ao);
        if (xs) pf_rec(E, pfo, 0, st, l, PK_XSC, xfam, 0, xsid, xaux);
    }
    if (ovl) {   // [dsv4-pf8-ovl] (every early expert was waited by its add; the join keeps sxc ordered before reuse)
        if (!oend) DCK(cudaEventRecord(c.ev_oxe, c.sxc));
        DCK(cudaStreamWaitEvent(st, c.ev_oxe, 0));
    }
    if (!sdone) add_s();   // [dsv4-pf9-hsum] (no tail rows: S last)
    if (pf) {
        if (!pf_res) pf_rec(E, pfo, 0, st, l, PK_MRES);
        pf_rec(E, pfo, 0, st, l, PK_MHOST);
    }
    for (auto& t : rth) t.join();   // [dsv4-pf-mtq]: every remote card's work is enqueued
    rth.clear();
    DCK(cudaSetDevice(c.dev));
    if (stt && !tpairs.empty()) {   // [d14-200-seedtier] the copies joined into st, then the tables (plan order)
        for (int k = 0; k < NC; k++) {
            if (!stu[k]) continue;
            Card& kc = E->cards[k];
            {
                DevGuard dg(kc.dev);
                if (!kc.ev_stt) DCK(cudaEventCreateWithFlags(&kc.ev_stt, cudaEventDisableTiming));
                DCK(cudaEventRecord(kc.ev_stt, kc.cpd));
            }
            DCK(cudaStreamWaitEvent(st, kc.ev_stt, 0));
        }
        for (int k = 0; k < NC; k++) {   // the detached repacks (st_copy) joined too
            if (!spk[k].load(std::memory_order_relaxed)) continue;
            Card& kc = E->cards[k];
            {
                DevGuard dg(kc.dev);
                if (!kc.ev_stq) DCK(cudaEventCreateWithFlags(&kc.ev_stq, cudaEventDisableTiming));
                DCK(cudaEventRecord(kc.ev_stq, kc.gq8s));
            }
            DCK(cudaStreamWaitEvent(st, kc.ev_stq, 0));
        }
        uint8_t* why = E->st_why.data() + (size_t)l * NE;
        std::vector<int> ooi(NE, -1);
        for (size_t oi = 0; oi < order.size(); oi++) ooi[order[oi]] = (int)oi;
        int nev = 0;
        int nmiss = 0;
        for (const auto& p : tpairs) nmiss += !tcp[p.e];
        // review L2: every planned seed is computed from staged bytes, so it was copied; a pair without a copy would
        // point the tables at the victim's bytes: never committed, and a debug abort names it
        DCHECK(nmiss == 0, "seedtier: %d of %zu planned seeds of layer %d were not copied", nmiss, tpairs.size(), l);
        for (const auto& p : tpairs) {
            if (!tcp[p.e]) continue;
            const int e = p.e, j = p.j, ve = W.dyn_e[j];
            if (ve >= 0) {
                set_pslot(E, W, ve, -1);
                W.dyn_e[j] = -1;
                if (why[ve] == 3) why[ve] = 5;   // seeded earlier in this call, evicted again
                nev++;
            }
            W.dyn_e[j] = e;
            set_pslot(E, W, e, W.dpool[j]);
            // review N4: the chunk's rate over 64 tokens (as W7), never below the decayed score
            W.score[e] = std::max(W.score[e] * powf(E->o.dyn_decay, (float)(E->dyn_clock - W.score_t[e])), 64.f * cnt[e] / n);
            W.score_t[e] = E->dyn_clock;
            why[e] = 3;
            const int oi = ooi[e];
            E->st_n[pfj[oi] >= 0 ? ST_PFX : tcard[e] == W.card ? ST_OWN : ST_HELP]++;
            if (g_st_chk) E->st_done.push_back({l, e});
        }
        E->st_n[ST_EVICT] += nev;
        E->st_b[0] += (double)expert_bytes(pool_fmt(E, W.lid)) * (double)(tpairs.size() - nmiss);
        if (g_st_log) logf_("seedtier layer %d n %d: %zu seeds copied (%d evictions)\n", l, n, tpairs.size() - nmiss, nev);
    }
    if (xqh && !xq_pull) DCK(cudaStreamWaitEvent(st, c.ev_xqd, 0));   // [dsv4-pf8-xqh] the pushes read opk before anything reuses it
    if (!cjobs.empty()) {   // [dsv4-pf2-cpu]
        E->pfcpu.wait_all();
        cpu_join.p = nullptr;
        DCK(cudaEventRecord(c.ev_cy, st));
        E->cy_last = c.ev_cy;
        if (pf) {
            size_t rows = 0, by = 0;
            for (const auto& J : cjobs) { rows += J.m; by += expert_bytes((XFmt)J.fmt); }
            logf_("pfcpu layer %d: %zu experts, %zu rows, %.2f GB, CPU busy %.1f ms, done %.1f ms after the start\n", l, cjobs.size(),
                  rows, by / 1e9, E->pfcpu.busy_ms, ms_since(cpu_t0));
        }
    }
    if (E->pfx_l == l) {   // [dsv4-pf3-pfx] unused slots (mispredicted, CPU, seeded, sent back): their copy done before
        // the card's stream reuses the region (and before the next copy into the slot)
        std::vector<char> usd(NE, 0);
        if (pfx)
            for (size_t oi = 0; oi < order.size(); oi++)
                if (pfj[oi] >= 0) usd[order[oi]] = 1;
        for (int e = 0; e < NE; e++)
            if (E->pfx_card[e] >= 0 && !usd[e]) {
                Card& k = E->cards[E->pfx_card[e]];
                DevGuard dg(k.dev);
                DCK(cudaStreamWaitEvent(k.st, k.pf_rdy[E->pfx_j[e]], 0));
                DCK(cudaEventRecord(k.pf_fre[E->pfx_j[e]], k.st));
            }
        E->pfx_l = -1;
        DCK(cudaSetDevice(c.dev));
    }
    // R12 (review r11 L1): a remote card's later work (next layer / next chunk) may overwrite its phase region only after
    // the owner has read its rows; host syncs ordered this before, now an explicit event does
    for (int k = 0; k < NC; k++) {
        if (!rwork[k]) continue;
        {
            DevGuard dg(c.dev);
            if (!c.ev_pdone) DCK(cudaEventCreateWithFlags(&c.ev_pdone, cudaEventDisableTiming));
            DCK(cudaEventRecord(c.ev_pdone, st));
        }
        for (int k2 = k; k2 < NC; k2++)
            if (rwork[k2]) {
                DevGuard dg(E->cards[k2].dev);
                DCK(cudaStreamWaitEvent(E->cards[k2].st, c.ev_pdone, 0));
            }
        break;
    }
    if (!shadow.empty()) {
        unsigned hb[2] = {};
        DCK(cudaMemcpyAsync(hb, d_bad, 8, cudaMemcpyDefault, st));
        DCK(cudaStreamSynchronize(st));
        int nr = 0;
        for (int a : shadow) nr += a != W.card;
        logf_("pdchk layer %d n %d: %d experts computed remotely, %u output values differ from the owner's\n", l, n, nr, hb[0]);
    }
    if (pf) g_pf.lh[l].enq += ms_since(pf_tm) - pf_rs;
    // [dsv4-pf2-klfloor] quality-gate noise band (debug): DSV4_PERT=eps:layer scales the layer's FFN output (shared +
    // routed experts, prefill chunks only) by (1 + eps); layer -1 = every layer; a value without ':' is ignored
    static const char* pe = getenv("DSV4_PERT");
    static const bool pe_ok = pe && strchr(pe, ':');
    if (pe_ok) {
        const float eps = (float)atof(pe);
        const char* cl = strchr(pe, ':');
        if (atoi(cl + 1) == l || atoi(cl + 1) < 0) k_pert_scale<<<cdiv((size_t)n * D, 256), 256, 0, c.st>>>(c.ao, (size_t)n * D, 1.f + eps);
    }
    // [dsv4-pf9-hsum] debug DSV4_AODUMP=PREFIX: the FFN output (shared + routed) of layers 0 / 1 of every chunk to
    // PREFIX_<chunk number>_<n>_<layer>.bin (fp32 [n][D]): per-stage error of an order-only change from two runs
    static const char* aod = getenv("DSV4_AODUMP");
    static int aod_k = 0;   // review pf9 L3: a running chunk number (equal-size chunks do not overwrite each other)
    if (aod && l == 0) aod_k++;
    if (aod && l <= 1) {
        std::vector<float> h((size_t)n * D);
        DCK(cudaMemcpyAsync(h.data(), c.ao, h.size() * 4, cudaMemcpyDeviceToHost, c.st));
        DCK(cudaStreamSynchronize(c.st));
        char fn[512];
        snprintf(fn, sizeof fn, "%s_%d_%d_%d.bin", aod, aod_k, n, l);
        if (FILE* f = fopen(fn, "wb")) { fwrite(h.data(), 4, h.size(), f); fclose(f); }
    }
}

