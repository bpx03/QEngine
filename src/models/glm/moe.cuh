// GLM engine: dense MLP, routed experts (prefill), cold-expert staging, CPU lane. Lines 1226-1777 of src/glm/glm.cu before the split.
// Holds: Worker::mlp, Worker::sr_start, Worker::sr_issue, Worker::moe_body, Worker::router_rows, Worker::moe, k_lane_gather and more (each top-level name is in the piece).
// A piece of engine.cu, included there inside namespace glm after attention_mla.cuh; not a standalone header.
void Worker::mlp(int l, int T) {
    Layer& Y = L[l];
    if (!Y.dense) return moe(l, T);
    const int nd = p.d1 - p.d0;
    float* gub = big;
    lin(Y.dw_gu, xf, xb, gub, T);
    bf16* hb = bigb;
    glu(gub, hb, nd, T, st);
    lin(Y.dw_d, nullptr, hb, part, T);
}

void Worker::sr_start(int l) {
    sr_l = -1;
    if (!sring || l == MTP_L || L[l].dense || E->slot_of.empty()) return;
    sr_l = l;
    sr_list.clear();
    for (int e = 0; e < NE; e++) {
        sr_pos[e] = -1;
        if (E->slot_of[(size_t)l * NE + e] < 0) { sr_pos[e] = (int)sr_list.size(); sr_list.push_back(e); }
    }
    sr_issued = 0;
    // the ring's slots may still be read by the previous layer's expert kernels on st
    CUDA_CHECK(cudaEventRecord(ev_srs, st));
    CUDA_CHECK(cudaStreamWaitEvent(cst, ev_srs, 0));
    sr_issue(std::min((int)sr_list.size(), sr_n));
}
void Worker::sr_issue(int upto) {
    for (; sr_issued < upto; sr_issued++) {
        const int e = sr_list[sr_issued], k = sr_issued % sr_n, j = sr_issued % NLAND;
        const char* src = E->hx_layer[sr_l] + (size_t)e * E->hxl.stride + E->hxl.off[p.rank];
        const SliceL& hs = E->hxl.lay(E->hx_layer[sr_l] + (size_t)e * E->hxl.stride, p.rank);
        CUDA_CHECK(cudaStreamWaitEvent(dmst, ev_lfree[j], 0));
        CUDA_CHECK(cudaMemcpyAsync(land[j], src, hs.bytes, cudaMemcpyHostToDevice, dmst));
        CUDA_CHECK(cudaEventRecord(ev_land[j], dmst));
        CUDA_CHECK(cudaStreamWaitEvent(cst, ev_land[j], 0));
        if (sr_issued >= sr_n) CUDA_CHECK(cudaStreamWaitEvent(cst, ev_sf[k], 0));  // the slot's previous expert is done
        untile(land[j], sring + (size_t)k * sl.bytes, sl, 128, cst, &hs);
        CUDA_CHECK(cudaEventRecord(ev_lfree[j], cst));
        CUDA_CHECK(cudaEventRecord(ev_sr[k], cst));
    }
}

void Worker::moe_body(int l, int T) {
    Layer& Y = L[l];
    const int ni = p.ne();
    // router + shared expert -> part, in parts of <= mxa rows (their scratch is sized for one part)
    {
        const Acts base = *this;
        for (int r0 = 0; r0 < T && !own_routed; r0 += mxa) {  // round 20: owner mode routed every row already
            const int nr = std::min(mxa, T - r0);
            view_from(*this, base, r0);
            float* lg = big;
            if (E->router_rb) router_rows(l, xf, nr, d_ids, d_w);
            else {
                sgemm(Y.router, xf, lg, NE, nr, H);
                route(lg, Y.rbias, d_ids, d_w, nr, st);
            }
        }
        // routing to the host first: the host builds the row lists while the card runs the shared expert
        static_cast<Acts&>(*this) = base;
        CUDA_CHECK(cudaMemcpyAsync(h_ids, d_ids, (size_t)T * TOPK * 4, cudaMemcpyDeviceToHost, st));
        CUDA_CHECK(cudaMemcpyAsync(h_w, d_w, (size_t)T * TOPK * 4, cudaMemcpyDeviceToHost, st));
        CUDA_CHECK(cudaEventRecord(ev_ids, st));
        for (int r0 = 0; r0 < T; r0 += mxa) {
            const int nr = std::min(mxa, T - r0);
            view_from(*this, base, r0);
            float* gub = big;
            lin(Y.sw_gu, xf, xb, gub, nr);
            bf16* hb = bigb;
            glu(gub, hb, p.ns(), nr, st);
            lin(Y.sw_d, nullptr, hb, part, nr);
        }
        static_cast<Acts&>(*this) = base;
    }
    {
        const auto t0 = std::chrono::steady_clock::now();
        CUDA_CHECK(cudaEventSynchronize(ev_ids));
        hw_moe_us += glm_us_since(t0);
    }
    // rows per expert
    std::vector<std::vector<int>> rows(NE);
    std::vector<std::vector<float>> ws(NE);
    // review r13 L2: GLM_SKIP_TAU is the one source of the lossy default; round 17: the prefill has its own threshold
    // (GLM_PF_TAU, default 0 = lossless) since a long prompt's state carries every skipped pick into the whole answer
    const float tau = E->pf_tau;
    for (int t = 0; t < T; t++)
        for (int k = 0; k < TOPK; k++) {
            const int e = h_ids[t * TOPK + k];
            // round 10: the skip rule follows the residency before the prefill set was lent (wider windows lend more
            // slots; their experts are DMA'd, not skipped: same quality at any window; GLM_PF_SKIPLENT=1 old rule)
            const bool cold = l != MTP_L && (E->slot_of.empty() || E->slot_of[(size_t)l * NE + e] < 0) &&
                              (E->pf_skiplent || E->slot_pre.empty() || E->slot_pre[(size_t)l * NE + e] < 0);
            if (tau > 0 && cold && h_w[t * TOPK + k] < tau * RSF) continue;
            rows[e].push_back(t);
            ws[e].push_back(h_w[t * TOPK + k]);
        }
    // round 20 ([glm-arch2-pflane], GLM_PF_LANE_ROWS): cold experts with few rows go to the CPU lane (rank 0 adds their
    // outputs to its partials); every card drops them from its GPU lists (same routing and residency on every card)
    if (E->pf_lane_rows > 0 && E->lane && l != MTP_L && !sring && !own && T >= 8 && T <= E->pf_lane_maxt && !E->slot_of.empty()) {
        lane_e.clear(); lane_rows.clear(); lane_w.clear();
        for (int e = 0; e < NE; e++)
            if (!rows[e].empty() && (int)rows[e].size() <= E->pf_lane_rows && E->slot_of[(size_t)l * NE + e] < 0) {
                lane_e.push_back(e);
                lane_rows.push_back(rows[e]);
                lane_w.push_back(ws[e]);
                rows[e].clear();
                ws[e].clear();
            }
        if (!lane_e.empty() && p.rank == 0) lane_start(l, T);
        else { lane_e.clear(); lane_rows.clear(); lane_w.clear(); }
    }
    auto xptr = [&](int e) {
        XPtr x;
        const int s = l == MTP_L ? e : E->slot_of.empty() ? -1 : E->slot_of[(size_t)l * NE + e];
        if (s >= 0) {
            const char* b = (l == MTP_L ? mtp_slab : slab) + (size_t)s * sl.bytes;
            x.gq = (const int*)(b + sl.gq); x.uq = (const int*)(b + sl.uq); x.dq = (const int*)(b + sl.dq);
            x.gs = (const __half*)(b + sl.gs); x.us = (const __half*)(b + sl.us); x.ds = (const __half*)(b + sl.ds);
            x.ld = ni; x.c0 = 0; x.r0 = 0;
        } else {
            const char* b = E->hx_layer[l] + (size_t)e * E->hxl.stride + E->hxl.off[p.rank];
            x.gq = (const int*)(b + sl.gq); x.uq = (const int*)(b + sl.uq); x.dq = (const int*)(b + sl.dq);
            x.gs = (const __half*)(b + sl.gs); x.us = (const __half*)(b + sl.us); x.ds = (const __half*)(b + sl.ds);
            x.ld = ni; x.c0 = 0; x.r0 = 0;
            x.host = true;
        }
        return x;
    };
    bool anycold = false;
    for (int e = 0; e < NE && !anycold; e++) anycold = !rows[e].empty() && xptr(e).host;
    if (T <= JR && !anycold) {
        int nj = 0;
        for (int e = 0; e < NE; e++) {
            if (rows[e].empty()) continue;
            XJob& J = h_jobs[nj++];
            J.x = xptr(e);
            J.nr = (int)rows[e].size();
            for (int i = 0; i < J.nr; i++) { J.r[i] = rows[e][i]; J.w[i] = ws[e][i]; }
        }
        CUDA_CHECK(cudaMemcpyAsync(d_jobs, h_jobs, nj * sizeof(XJob), cudaMemcpyHostToDevice, st));
        expert_gemv(d_jobs, nj, xf, gu, part, ni, T, st, nullptr, xhb, xyp, d_njt);
        CUDA_CHECK(cudaStreamSynchronize(st));  // h_jobs reuse
        return;
    }
    // GEMM path: per expert, deterministic order; dequantization (PCIe reads for cold experts) double-buffered on the
    // copy stream, overlapped with the previous expert's GEMMs; all row lists uploaded once
    bf16* Wb[2] = {bigb + bigb_n, bigb + bigb_n + (size_t)3 * ni * H};
    bf16* xg = bigb;                         // gathered rows [n][4096]
    bf16* hb = bigb + (size_t)T * H;         // glu [n][ni]
    float* gub = big;                        // [n][2 ni]
    float* y = gub + (size_t)T * 2 * ni;     // [n][4096]
    // W4A8 path with a part-sized scratch (round 10 windows): the row lists only, at the start of big
    int* drows = E->pf_w8 && m8x && mxa < mx ? (int*)big : (int*)(y + (size_t)T * H);  // [T * 8]
    float* dw = (float*)(drows + (size_t)T * TOPK);
    std::vector<int> off(NE + 1, 0);
    for (int e = 0; e < NE; e++) {
        off[e + 1] = off[e] + (int)rows[e].size();
        memcpy(h_rall + off[e], rows[e].data(), rows[e].size() * 4);
        memcpy(h_wall + off[e], ws[e].data(), ws[e].size() * 4);
    }
    if (E->pf_rlk) h2d_words2(drows, h_rall, (int*)dw, (const int*)h_wall, off[NE], st);  // r27: off the H2D engine
    else {
        CUDA_CHECK(cudaMemcpyAsync(drows, h_rall, (size_t)off[NE] * 4, cudaMemcpyHostToDevice, st));
        CUDA_CHECK(cudaMemcpyAsync(dw, h_wall, (size_t)off[NE] * 4, cudaMemcpyHostToDevice, st));
    }
    CUDA_CHECK(cudaEventRecord(ev_use[0], st));
    CUDA_CHECK(cudaEventRecord(ev_use[1], st));
    for (int j = 0; j < NLAND; j++) CUDA_CHECK(cudaEventRecord(ev_lfree[j], cst));
    int ncold = 0;
    int i = 0;
    const bool f16 = E->pf_f16;
    const bool w8 = E->pf_w8 && m8x;
    const bool w16 = !w8 && E->pf_w16 && m16h;
    const bool batched = w16 && E->pf_w16b;
    if (batched) {  // the resident experts' gate/up in one launch (their h rows at the row-list offsets)
        int nj = 0, maxn = 0;
        for (int e = 0; e < NE; e++) {
            const int n = off[e + 1] - off[e];
            if (!n) continue;
            XPtr xp = xptr(e);
            if (xp.host) continue;
            h_gujobs[nj].w = xp; h_gujobs[nj].off = off[e]; h_gujobs[nj].n = n;
            nj++;
            maxn = std::max(maxn, n);
        }
        if (nj) {
            CUDA_CHECK(cudaMemcpyAsync(d_gujobs, h_gujobs, nj * sizeof(GuJob), cudaMemcpyHostToDevice, st));
            moe16_gu_batch(xb, drows, d_gujobs, nj, maxn, ni, m16h, st);
        }
    }
    if (w8) moe8_quant(xb, T, m8x, m8s, st);
    if (w8 && sr_l != l && !sr_early) sr_start(l);
    const bool ring = w8 && sr_l == l;
    if (ring && m8hg && E->pf_gub > 1) {
        // groups of G experts in expert order (gate/up in one launch, downs in order)
        const int G = E->pf_gub;
        for (int g0 = 0; g0 < NE; g0 += G) {
            const int g1 = std::min(NE, g0 + G);
            int maxn = 0, lastq = -1;
            for (int a = g0; a < g1; a++) {
                const int x = a;
                const int nx = off[x + 1] - off[x];
                const int q = sr_pos[x];
                XPtr xp = xptr(x);
                if (q >= 0) {
                    sr_issue(std::min((int)sr_list.size(), q + 1));
                    if (nx) CUDA_CHECK(cudaStreamWaitEvent(st, ev_sr[q % sr_n], 0));
                    const char* d = sring + (size_t)(q % sr_n) * sl.bytes;
                    xp.gq = (const int*)(d + sl.gq); xp.uq = (const int*)(d + sl.uq); xp.dq = (const int*)(d + sl.dq);
                    xp.gs = (const __half*)(d + sl.gs); xp.us = (const __half*)(d + sl.us); xp.ds = (const __half*)(d + sl.ds);
                    xp.host = false;
                    lastq = q;
                }
                h_gujobs[a].w = xp; h_gujobs[a].off = off[x]; h_gujobs[a].n = nx;
                maxn = std::max(maxn, nx);
            }
            CUDA_CHECK(cudaMemcpyAsync(d_gujobs + g0, h_gujobs + g0, (size_t)(g1 - g0) * sizeof(GuJob), cudaMemcpyHostToDevice, st));
            moe8n_gu_batch(m8x, m8s, drows, d_gujobs + g0, g1 - g0, maxn, ni, m8hg, m8hgs, st);  // round 23 (GLM_PF_MOEN=0: old)
            for (int a = g0; a < g1; a++) {
                const int x = a;
                const int nx = off[x + 1] - off[x];
                if (nx) moe8n_dn(m8hg + (size_t)off[x] * ni, m8hgs + (size_t)off[x] * (ni / 64), drows + off[x], dw + off[x], nx,
                                h_gujobs[a].w, ni, part, st);
                const int q = sr_pos[x];
                if (q >= 0) CUDA_CHECK(cudaEventRecord(ev_sf[q % sr_n], st));
            }
            if (lastq >= 0) sr_issue(std::min((int)sr_list.size(), lastq + 1 + sr_n));
        }
        sr_l = -1;
        return;
    }
    for (int e = 0; e < NE; e++) {
        const int n = off[e + 1] - off[e];
        if (ring) {  // cold experts from the staging ring (DMA started with the layer's attention), hot from their slots
            const int q = sr_pos[e];
            if (q >= 0) {
                if (n) {
                    sr_issue(std::min((int)sr_list.size(), q + 1));
                    const int k = q % sr_n;
                    CUDA_CHECK(cudaStreamWaitEvent(st, ev_sr[k], 0));
                    XPtr xp = xptr(e);
                    const char* d = sring + (size_t)k * sl.bytes;
                    xp.gq = (const int*)(d + sl.gq); xp.uq = (const int*)(d + sl.uq); xp.dq = (const int*)(d + sl.dq);
                    xp.gs = (const __half*)(d + sl.gs); xp.us = (const __half*)(d + sl.us); xp.ds = (const __half*)(d + sl.ds);
                    xp.host = false;
                    moe8_expert(m8x, m8s, drows + off[e], dw + off[e], n, xp, ni, m8h, m8hs, part, st);
                }
                CUDA_CHECK(cudaEventRecord(ev_sf[q % sr_n], st));
                sr_issue(std::min((int)sr_list.size(), q + 1 + sr_n));
            } else if (n) {
                moe8_expert(m8x, m8s, drows + off[e], dw + off[e], n, xptr(e), ni, m8h, m8hs, part, st);
            }
            continue;
        }
        if (!n) continue;
        const int b = i++ & 1;
        bf16* Wgu = Wb[b];
        bf16* Wd = Wgu + (size_t)2 * ni * H;
        CUDA_CHECK(cudaStreamWaitEvent(cst, ev_use[b], 0));
        XPtr xp = xptr(e);
        if (xp.host) {  // cold: DMA on its own stream into a ring of landing blocks (runs ahead), untile, dequantize
            char* d = stage[b];
            const int j = ncold++ % NLAND;
            CUDA_CHECK(cudaStreamWaitEvent(dmst, ev_lfree[j], 0));
            const SliceL& hs = E->hxl.lay(E->hx_layer[l] + (size_t)e * E->hxl.stride, p.rank);
            CUDA_CHECK(cudaMemcpyAsync(land[j], xp.gq, hs.bytes, cudaMemcpyHostToDevice, dmst));
            CUDA_CHECK(cudaEventRecord(ev_land[j], dmst));
            CUDA_CHECK(cudaStreamWaitEvent(cst, ev_land[j], 0));
            untile(land[j], d, sl, 128, cst, &hs);
            CUDA_CHECK(cudaEventRecord(ev_lfree[j], cst));
            xp.gq = (const int*)(d + sl.gq); xp.uq = (const int*)(d + sl.uq); xp.dq = (const int*)(d + sl.dq);
            xp.gs = (const __half*)(d + sl.gs); xp.us = (const __half*)(d + sl.us); xp.ds = (const __half*)(d + sl.ds);
        }
        if (w16) {  // fused fp16 tensor-core experts (gather / glu / scatter, fp16 accumulation, no dequantisation pass)
            CUDA_CHECK(cudaEventRecord(ev_deq[b], cst));
            CUDA_CHECK(cudaStreamWaitEvent(st, ev_deq[b], 0));
            if (batched && !xp.host) moe16_dn(m16h + (size_t)off[e] * ni, drows + off[e], dw + off[e], n, xp, ni, part, st);
            else if (batched) {
                moe16_expert(xb, drows + off[e], dw + off[e], n, xp, ni, m16h + (size_t)off[e] * ni, part, st);
            } else moe16_expert(xb, drows + off[e], dw + off[e], n, xp, ni, m16h, part, st);
            CUDA_CHECK(cudaEventRecord(ev_use[b], st));
            continue;
        }
        if (w8) {  // W4A8 tensor-core experts: gather / glu / scatter fused, no dequantisation
            CUDA_CHECK(cudaEventRecord(ev_deq[b], cst));
            CUDA_CHECK(cudaStreamWaitEvent(st, ev_deq[b], 0));
            moe8_expert(m8x, m8s, drows + off[e], dw + off[e], n, xp, ni, m8h, m8hs, part, st);
            CUDA_CHECK(cudaEventRecord(ev_use[b], st));
            continue;
        }
        if (f16) {  // opt-in: fp16 inputs and fp16 accumulation (2x the tensor-core rate of bf16 with fp32 accumulation)
            __half *Wg = (__half*)Wgu, *Wdd = (__half*)Wd, *xg16 = (__half*)xg, *hb16 = (__half*)hb;
            __half *gu16 = (__half*)gub, *y16 = (__half*)y;
            deq_expert16(xp, ni, Wg, Wdd, cst);
            CUDA_CHECK(cudaEventRecord(ev_deq[b], cst));
            CUDA_CHECK(cudaStreamWaitEvent(st, ev_deq[b], 0));
            gather_rows16(xb, drows + off[e], xg16, n, st);
            gemm_f16(Wg, xg16, gu16, 2 * ni, n, H);
            glu16(gu16, hb16, ni, n, st);
            gemm_f16(Wdd, hb16, y16, H, n, ni);
            scatter_add16(part, y16, drows + off[e], dw + off[e], n, st);
            CUDA_CHECK(cudaEventRecord(ev_use[b], st));
            continue;
        }
        deq_expert(xp, ni, Wgu, Wd, cst);
        CUDA_CHECK(cudaEventRecord(ev_deq[b], cst));
        CUDA_CHECK(cudaStreamWaitEvent(st, ev_deq[b], 0));
        gather_rows(xb, drows + off[e], xg, n, st);
        gemm_bf16(Wgu, xg, gub, 2 * ni, n, H);
        glu(gub, hb, ni, n, st);
        gemm_bf16(Wd, hb, y, H, n, ni);
        scatter_add(part, y, drows + off[e], dw + off[e], n, st);
        CUDA_CHECK(cudaEventRecord(ev_use[b], st));
    }
    if (ring) sr_l = -1;
}

// round 20 (review r20 M1, GLM_ROUTER_RB): the prefill router in fixed blocks of RB rows (a short tail is padded into
// rxp), so the SGEMM shape and with it a row's logits never depend on how many rows share the call
void Worker::router_rows(int l, const float* x, int n, int* ids, float* w) {
    const int RB = E->router_rb;
    if (!rlg) {
        CUDA_CHECK(cudaMalloc(&rlg, (size_t)RB * NE * 4));
        CUDA_CHECK(cudaMalloc(&rxp, (size_t)RB * H * 4));
    }
    for (int r0 = 0; r0 < n; r0 += RB) {
        const int nr = std::min(RB, n - r0);
        const float* xs = x + (size_t)r0 * H;
        if (nr < RB) {
            CUDA_CHECK(cudaMemcpyAsync(rxp, xs, (size_t)nr * H * 4, cudaMemcpyDeviceToDevice, st));
            xs = rxp;
        }
        sgemm(L[l].router, xs, rlg, NE, RB, H);
        route(rlg, L[l].rbias, ids + (size_t)r0 * TOPK, w + (size_t)r0 * TOPK, nr, st);
    }
}
void Worker::moe(int l, int T) {
    moe_body(l, T);
    if (!lane_e.empty()) lane_finish(T);
}
// rank 0: the lane experts' rows (xf, fp32) to the host next to the GPU experts; the lane runs after the GPU work of
// the layer is queued (lane_finish), its per-row sums go back into sum and are added to part before the all-reduce
// review r20b M2: only the lane's rows cross PCIe (gathered on the card, scattered back)
__global__ void k_lane_gather(const float* x, const int* idx, int n, float* out) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < (size_t)n * (H / 4); i += (size_t)gridDim.x * blockDim.x)
        reinterpret_cast<float4*>(out)[i] = reinterpret_cast<const float4*>(x + (size_t)idx[i / (H / 4)] * H)[i % (H / 4)];
}
__global__ void k_lane_scatter_add(float* part, const float* y, const int* idx, int n) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < (size_t)n * H; i += (size_t)gridDim.x * blockDim.x)
        part[(size_t)idx[i / H] * H + i % H] += y[i];
}
// review r21 M1: every buffer of the prefill lane at load (rank 0), sized for the largest job (pf_lane_maxt rows,
// NE * pf_lane_rows pairs); a failure returns false and the caller turns the lane off (GPU path), never an abort
bool Worker::lane_alloc() {
    CUDA_CHECK(cudaSetDevice(dev));
    const size_t mt = (size_t)E->pf_lane_maxt, np = (size_t)NE * E->pf_lane_rows;
    bool ok = cudaMallocHost(&lane_xh, mt * H * 4) == cudaSuccess && cudaMallocHost(&lane_yh, mt * H * 4) == cudaSuccess &&
              cudaMallocHost(&lane_ih, mt * 4) == cudaSuccess && cudaMalloc(&lane_id, mt * 4) == cudaSuccess &&
              cudaStreamCreateWithFlags(&lst, cudaStreamNonBlocking) == cudaSuccess &&
              cudaEventCreateWithFlags(&ev_lx, cudaEventDisableTiming) == cudaSuccess &&
              cudaEventCreateWithFlags(&ev_ly, cudaEventDisableTiming) == cudaSuccess;
    if (ok) {
        try { lane_yp.resize(np * H); } catch (const std::bad_alloc&) { ok = false; }
    }
    ok = ok && E->lane->pf_reserve((int)mt, (int)np);
    if (ok) ok = cudaEventRecord(ev_ly, st) == cudaSuccess;
    if (!ok) {
        (void)cudaGetLastError();
        if (lane_xh) cudaFreeHost(lane_xh);
        if (lane_yh) cudaFreeHost(lane_yh);
        if (lane_ih) cudaFreeHost(lane_ih);
        if (lane_id) cudaFree(lane_id);
        lane_xh = lane_yh = nullptr; lane_ih = nullptr; lane_id = nullptr;
        std::vector<float>().swap(lane_yp);
    }
    return ok;
}
void Worker::lane_start(int l, int T) {
    CHECK(T <= E->pf_lane_maxt && lane_xh, "prefill lane rows");
    lane_l = l;
    // the rows the lane experts use, ascending; lane_map[row] = compact index
    lane_map.assign(T, -1);
    for (auto& v : lane_rows) for (int r : v) lane_map[r] = 0;
    lane_n = 0;
    { const auto t0 = std::chrono::steady_clock::now();
      CUDA_CHECK(cudaEventSynchronize(ev_ly));  // the previous layer's copy of lane_ih / lane_yh has finished
      hw_lane_us += glm_us_since(t0); }
    for (int r = 0; r < T; r++) if (lane_map[r] == 0) { lane_map[r] = lane_n; lane_ih[lane_n++] = r; }
    CUDA_CHECK(cudaMemcpyAsync(lane_id, lane_ih, (size_t)lane_n * 4, cudaMemcpyHostToDevice, st));
    k_lane_gather<<<256, 256, 0, st>>>(xf, lane_id, lane_n, sum);  // sum is free during the MoE
    CUDA_CHECK(cudaEventRecord(ev_lx, st));
    CUDA_CHECK(cudaStreamWaitEvent(lst, ev_lx, 0));
    CUDA_CHECK(cudaMemcpyAsync(lane_xh, sum, (size_t)lane_n * H * 4, cudaMemcpyDeviceToHost, lst));
    CUDA_CHECK(cudaEventRecord(ev_lx, lst));
}
void Worker::lane_finish(int T) {
    (void)T;
    const int ne = (int)lane_e.size();
    std::vector<const char*> ex(ne);
    std::vector<int> off(ne + 1, 0), rr;
    std::vector<float> ww;
    for (int i = 0; i < ne; i++) {
        ex[i] = E->hx_layer[lane_l] + (size_t)lane_e[i] * E->hxl.stride;
        off[i + 1] = off[i] + (int)lane_rows[i].size();
        for (int r : lane_rows[i]) rr.push_back(lane_map[r]);
        ww.insert(ww.end(), lane_w[i].begin(), lane_w[i].end());
    }
    CHECK(lane_yp.size() >= (size_t)off[ne] * H, "prefill lane pairs");  // sized at load (lane_alloc)
    { const auto t0 = std::chrono::steady_clock::now();
      CUDA_CHECK(cudaEventSynchronize(ev_lx));
      hw_lane_us += glm_us_since(t0); }
    const auto t0 = std::chrono::steady_clock::now();
    // (per row, the lane sums its pairs in expert order: fixed summation order)
    E->lane->run_pf(lane_xh, lane_n, ne, ex.data(), off.data(), rr.data(), ww.data(), lane_yp.data(), lane_yh);
    const auto t1 = std::chrono::steady_clock::now();
    E->st_pflane_us += std::chrono::duration<double, std::micro>(t1 - t0).count();
    E->st_pflane_e += ne;
    E->st_pflane_rows += off[ne];
    // the gathered x rows in sum were read by the D2H (ev_lx): sum takes the lane's row sums now
    CUDA_CHECK(cudaMemcpyAsync(sum, lane_yh, (size_t)lane_n * H * 4, cudaMemcpyHostToDevice, st));
    k_lane_scatter_add<<<512, 256, 0, st>>>(part, sum, lane_id, lane_n);
    CUDA_CHECK(cudaEventRecord(ev_ly, st));  // review r20b L5: no full sync; the next lane_start waits for this copy
    lane_e.clear(); lane_rows.clear(); lane_w.clear();
}

