// Inkling engine: reset, GEMM wrappers, launch helpers, K/V rows, layer_cut. Lines 7372-7545 of src/inkling/ink.cu before the split.
// Holds: reset, gemm, gemm2, dec16, go, copy_go, bresZ_go, bres_go, kv_rows, layer_cut.
// A piece of engine.cu, included there inside struct Engine::Impl (namespace ink) after drafter.inc; not a standalone header.
    void reset() {
        ring_finalize();
        pos = 0;
        plain_left = n_ds = since_tp = 0;   // [ink-dpol] a new context: costs re-measured from the next step on
        plain_run = 32;
        e_tp = e_rn = e_rt = 0;
        for (double& t : e_tv) t = 0;
        hist.clear();
        lk_map.clear();
        lk_done = 0;
        for (int a = 0; a < NAPP; a++) {
            CU(cudaMemsetAsync(A[a].kst, 0, 3 * KVD * 4, st));
            CU(cudaMemsetAsync(A[a].vst, 0, 3 * KVD * 4, st));
            CU(cudaMemsetAsync(A[a].ast, 0, 3 * H * 4, st));
            CU(cudaMemsetAsync(A[a].mst, 0, 3 * H * 4, st));
        }
    }
    void gemm(const bf16* W, int N, int K, const bf16* X, int T, float* Y, int ldy) {
        const float al = 1.f, be = 0.f;
        CB(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, N, T, K, &al, W, CUDA_R_16BF, K, X, CUDA_R_16BF, K, &be, Y,
                        CUDA_R_32F, ldy, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
    }
    void gemm2(const bf16* W, int N, int K, int ldw, const bf16* X, int ldx, int T, float* Y, int ldy) {   // [ink-tp-pf]
        const float al = 1.f, be = 0.f;
        CB(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, N, T, K, &al, W, CUDA_R_16BF, ldw, X, CUDA_R_16BF, ldx, &be, Y,
                        CUDA_R_32F, ldy, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
    }
    void bres(int T, std::initializer_list<const float*> s, std::initializer_list<const float*> q,
              std::initializer_list<float*> out) {
        BresArgs a{};
        a.ns = 0;
        for (auto p : s) a.s[a.ns++] = p;
        a.nq = 0;
        for (auto p : q) a.q[a.nq++] = p;
        int k = 0;
        for (auto p : out) a.out[k++] = p;
        bres_go(T, a);
    }
    // BF16 rows of a G15 matrix for the prefill GEMMs (the kept BF16 copy when INK_BF16KEEP=1)
    const bf16* dec16(const G12Args& m, int K, const bf16* keep) {
        if (keep) return keep;
        if (ws_tag == (const void*)m.sm) return WS;   // review2 L5: WS still holds this matrix (only dec16 writes WS; one stream)
        G12Args g = m;
        if (m.i8) k_dec8<<<(m.a.N / 2 + 7) / 8, 256, 0, st>>>(g, (uint32_t*)WS, K);   // [ink-pf8]
        else if (!m.idx && K == H && m.ks == 3) k_dec12T2<H, 3><<<(m.a.N / 2 + 7) / 8, 768, 0, st>>>(g, (uint32_t*)WS);   // [ink-vp-qs]
        else if (!m.idx && K == H) k_dec12T2<H><<<(m.a.N / 2 + 7) / 8, 256 * tcr_S<H>, 0, st>>>(g, (uint32_t*)WS);
        else if (!m.idx) k_dec12T2<QD><<<(m.a.N / 2 + 7) / 8, 256 * tcr_S<QD>, 0, st>>>(g, (uint32_t*)WS);
        else if (K == H) k_dec12<H><<<(m.a.N / 2 + 7) / 8, 256, 0, st>>>(g, (uint32_t*)WS);
        else k_dec12<QD><<<(m.a.N / 2 + 7) / 8, 256, 0, st>>>(g, (uint32_t*)WS);
        ws_tag = (const void*)m.sm;   // review3 L1: tag set after the decode launch
        return WS;
    }
    void ws_invalidate() { ws_tag = nullptr; }   // review3 L1: any other writer of WS must call this first
    template <class A>
    void go(void (*k)(A), int, dim3 g, int nt, const A& a) {
        k<<<g, nt, 0, st>>>(a);
    }
    void copy_go(float* dst, const float* src, size_t n) {
        CU(cudaMemcpyAsync(dst, src, n * 4, cudaMemcpyDeviceToDevice, st));
    }
    void bresZ_go(const BresArgs& a, int T, int gy) {   // A/B 134: the per-token loop forms
        if (ab == 134) k_bresZ<<<dim3((T + bres2_tt - 1) / bres2_tt, gy), 256, 0, st>>>(A_bres{a}, T, bres2_tt);
        else if (bres2_tt == 2) k_bresZ4<2><<<dim3((T + 1) / 2, gy), 256, 2 * 2 * H * 4, st>>>(A_bres{a}, T);
        else k_bresZ4<4><<<dim3((T + 3) / 4, gy), 256, 4 * 2 * H * 4, st>>>(A_bres{a}, T);
    }
    int brzl_min = getenv("INK_BRZL") ? atoi(getenv("INK_BRZL")) : 82;   // [ink-vp-brzl] z-form blocks above which the 2-block / SM form runs (9999: off)
    bool bres2(int T) const { return vR && T > 1 && T >= bres2_min && ab != 132; }
    void bres_go(dim3 g, const BresArgs& a0) {
        BresArgs a = a0;
        a.alg = 1;   // [ink-bres-gram] (A/B 47 below: the 768-thread form)
        a.chk = BCHK;
        const int nq = a.ident ? 1 : a.nq;
        ICHECK(a.ident || a.nq != 4 || (a.ns <= 2 && !a.nw[0]), "bres NQ 4 form: ns %d", a.ns);   // review L2
        static const bool nobresp = getenv("INK_NOBRESP") != nullptr;   // review3 L4
        if (ab != 47 && nq <= 3 && g.x > VR && g.y == 1 && !a.zg && !a.Wr && !nobresp) {   // [ink-pf-bresp] prefill rows (decode / verify keep k_bres256)
            if (nq == 1) go(k_bres256p<1>, 0, g, 256, A_bres{a});
            else go(k_bres256p<3>, 0, g, 256, A_bres{a});
            return;
        }
        if (ab != 47 && nq <= 3) {
            if (nq == 1) go(k_bres256<1>, 0, g, 256, A_bres{a});
            else go(k_bres256<3>, 0, g, 256, A_bres{a});
            return;
        }
        if (a.zg) {
            if (nq == 1) go(k_bres256<1>, 0, g, 256, A_bres{a});
            else go(k_bres256<3>, 0, g, 256, A_bres{a});
            return;
        }
        if (nq == 1) k_bres<1><<<g, BT, 0, st>>>({a});
        else if (nq == 3) k_bres<3><<<g, BT, 0, st>>>({a});
        else k_bres<4><<<g, BT, 0, st>>>({a});
    }
    // one layer application. hin: input (partial block sum); bs: block states before this layer (boundary layers
    // append hin for the MLP input); msg: messages (q, k, v, mlp) or null; hout: output.
    // K / V rows of a prefill application from P (conv taps, cache / staging writes, conv states)
    // [ink-kv-bits] k_kv in the form of the application's rows (sg: into the BF16 staging rows of a sliding layer)
    template <class... X>
    void kv_go(const AppState& s, int T, int h0, X... x) {
        const dim3 g(T, nkvA());
        if (s.scb) kv_dispatch(kf, [&](auto F) {
            using FT = decltype(F);
            if constexpr (FT::PACKED) k_kv_f<FT><<<g, 128, 0, st>>>(x..., h0, s.Sc);
        });
        else k_kv<<<g, 128, 0, st>>>(x..., h0);
    }
    void kv_rows(const Layer& y, const AppState& s, int T) {
            const bool sg = pf_stage(s);   // sliding layers: the chunk's K / V go to the staging rows ([ink-pf-chunk])
            if (!nkvA()) return;   // [ink-tp-pf] a TP rank without K / V heads; else the rank's heads (kv0 offset)
            if (pcP(T, y)) {   // [ink-pf3-qkv] compact layout: the rank's K / V blocks (column = block + (h - kv0) x HD)
                const int k0 = kv0A();
                kv_go(s, T, k0, P, y.NPr, y.cK - k0 * HD, y.full ? y.cKt - k0 * 4 : -1, s.kst, y.kw, 1, sg ? pKs : s.K,
                      sg ? ch : s.cap, sg ? 0 : s.ring, sg ? pZero : dpos);
                kv_go(s, T, k0, P, y.NPr, y.cV - k0 * HD, y.full ? y.cVt - k0 * 4 : -1, s.vst, y.vw, 0, sg ? pVs : s.V,
                      sg ? ch : s.cap, sg ? 0 : s.ring, sg ? pZero : dpos);
                const int c0 = k0 * HD, nc = nkvA() * HD;
                k_cstate<<<(nc + 255) / 256, 256, 0, st>>>(P + y.cK, y.NPr, T, nc, s.kst + c0, KVD);
                k_cstate<<<(nc + 255) / 256, 256, 0, st>>>(P + y.cV, y.NPr, T, nc, s.vst + c0, KVD);
                return;
            }
            kv_go(s, T, kv0A(), P, y.NP, y.offK, y.full ? y.offK + KVD : -1, s.kst, y.kw, 1, sg ? pKs : s.K, sg ? ch : s.cap,
                  sg ? 0 : s.ring, sg ? pZero : dpos);
            kv_go(s, T, kv0A(), P, y.NP, y.offV, y.full ? y.offV + KVD : -1, s.vst, y.vw, 0, sg ? pVs : s.V, sg ? ch : s.cap,
                  sg ? 0 : s.ring, sg ? pZero : dpos);
            if (tps) {   // review tp2 L3: the rank's K / V head columns only (the others are not computed here)
                const int c0 = kv0A() * HD, nc = nkvA() * HD;
                k_cstate<<<(nc + 255) / 256, 256, 0, st>>>(P + y.offK + c0, y.NP, T, nc, s.kst + c0, KVD);
                k_cstate<<<(nc + 255) / 256, 256, 0, st>>>(P + y.offV + c0, y.NP, T, nc, s.vst + c0, KVD);
            } else {
                k_cstate<<<(KVD + 255) / 256, 256, 0, st>>>(P + y.offK, y.NP, T, KVD, s.kst);
                k_cstate<<<(KVD + 255) / 256, 256, 0, st>>>(P + y.offV, y.NP, T, KVD, s.vst);
            }
    }
    // [ink-pf-cut] last application when only the last row's output and the end conv states are needed (no drafter,
    // no hidden rows requested): K / V of every row by the full path's kernels; the query side (attention, output
    // projection, convs, MoE) for the last CUT_S rows only (cut 2) or not at all (cut 1: a chunk followed by >= 16
    // rows of the same prefill). The first 3 tail rows see a stale conv history (their outputs are unused); the last
    // row and the 3-row conv states come out right from CUT_S >= 7.
    static constexpr int CUT_S = 8;
    int cut = 0, cut_s = CUT_S;   // tail rows of cut 2 (CUT_S, or W with the drafter: [ink-pf-cutdr])
    bool kv_skip = false;
    int* pCutPos = nullptr;
    void layer_cut(int l, int T, const float* hin, const std::vector<const float*>& bs, float* hout) {
        Layer& y = L[l];
        AppState& s = A[app(l, 1)];
        ICHECK(y.full && l % BLOCK != 0 && l > 0, "layer_cut: layer %d", l);
        {   // attention inputs, as layer() (no messages after the loop)
            BresArgs a{};
            for (auto b : bs) a.s[a.ns++] = b;
            a.s[a.ns++] = hin;
            a.nq = 3;
            const bf16* nw[3] = {y.nq, y.nk, y.nv};
            for (int q = 0; q < 3; q++) {
                a.q[q] = y.aq + q * H;
                a.nw[q] = nw[q];
                a.outb[q] = XB[q];
            }
            bres_go(T, a);
        }
        const bf16* W = dec16(pf_src(y.qp8, y.qp12), H, y.Wp);   // [ink-1c8]
        gemm(W + (size_t)y.offK * H, y.offV - y.offK, H, XB[1], T, P + y.offK, y.NP);
        gemm(W + (size_t)y.offV * H, y.NP - y.offV, H, XB[2], T, P + y.offV, y.NP);
        kv_rows(y, s, T);
        // [ink-pf-cutdr] with the drafter, rows without the query side give dr_ctx the layer-22 residual stream as
        // their layer-23 output (drafter K / V only: acceptance, never the verified tokens)
        const int o = cut == 2 ? T - cut_s : T;
        if (dr_on && o > 0) CU(cudaMemcpyAsync(hout, hin, (size_t)o * H * 4, cudaMemcpyDeviceToDevice, st));
        if (cut != 2) return;
        std::vector<const float*> bo;
        for (auto b : bs) bo.push_back(b + (size_t)o * H);
        if (!pCutPos) pCutPos = (int*)dmalloc(64, &dev_bytes);
        int* dsave = dpos;
        pf::k_addpos<<<1, 1, 0, st>>>(dsave, o, pCutPos);
        dpos = pCutPos;
        pos += o;
        kv_skip = true;
        struct Restore {   // review2 L1
            Impl* p;
            int o;
            int* d;
            ~Restore() { p->kv_skip = false; p->pos -= o; p->dpos = d; }
        } rs{this, o, dsave};
        layer(l, 1, cut_s, hin + (size_t)o * H, bo, nullptr, hout + (size_t)o * H);
    }
