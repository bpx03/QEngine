// Inkling engine: weight uploads (fp32, G15, INT8 rows) and the load self-tests. Lines 5142-5792 of src/inkling/ink.cu before the split.
// Holds: upf, upf_, up12q, qkv_gemv, wo_gemv1, d8_selftest, tcr_selftest, f2bf_rn, bf2f_, rtn8_rows, st8_rows, q8_init, up8, free12, upraw2.
// A piece of engine.cu, included there inside struct Engine::Impl (namespace ink) after drafter_policy.inc; not a standalone header.

    float* upf(const Tens& t) {   // bf16 / f32 tensor -> fp32 device ([ink-tp-dec1] shared by the ranks of a device)
        return (float*)rep_up(t.p, t.n, 1, [&] { return (void*)upf_(t); });
    }
    float* upf_(const Tens& t) {
        std::vector<float> h(t.n / (t.dtype == "F32" ? 4 : 2));
        if (t.dtype == "F32") memcpy(h.data(), t.p, t.n);
        else {
            ICHECK(t.dtype == "BF16", "dtype %s", t.dtype.c_str());
            for (size_t i = 0; i < h.size(); i++) h[i] = bf2f(((const uint16_t*)t.p)[i]);
        }
        float* d = (float*)dmalloc(h.size() * 4, &dev_bytes);
        CU(cudaMemcpy(d, h.data(), h.size() * 4, cudaMemcpyHostToDevice));
        return d;
    }
    // tc: [ink-tcr] fragment-ordered planes for the tensor-core GEMV (idx == nullptr marks them)
    // Sx > 0 ([ink-tp-dec1]): fragment order with Sx K parts (k_g12tcR: Sx = K / 256); no GPU round trip (the decode
    // kernels are compiled for the full widths; the encoder is the same lossless one)
    G12Args up12(const uint16_t* A, int rows, int K, bool tc = false, int Sx = 0, bool qkv = false) {
        // [ink-vp-qs] INK_QSQ=3: the qkv planes in 3 K parts (opt-in: c = 4 / 8 -2 %); review L1: only with tcr_S<H> == 1
        static const bool qsq3 = getenv("INK_QSQ") && atoi(getenv("INK_QSQ")) == 3;
        if (qkv && tc && K == H && tcr_SQ == 3 && tcr_S<H> == 1 && qsq3) return up12q(A, rows);
        Enc12 e;
        encode12(A, rows, K, &e);
        G12Args g{};
        auto up = [&](const void* p, size_t n) {
            void* d = dmalloc(std::max<size_t>(n, 16), &dev_bytes);
            a12 += std::max<size_t>(n, 16);   // [ink-pf8] review L6
            if (n) CU(cudaMemcpy(d, p, n, cudaMemcpyHostToDevice));
            return d;
        };
        if (tc) {
            const std::vector<uint32_t> P = repack12T(e, K, Sx > 0 ? Sx : K == QD ? tcr_S<QD> : tcr_S<H>);
            g.sm = (const uint4*)up(P.data(), P.size() * 4);
            g.idx = nullptr;
        } else {
            g.sm = (const uint4*)up(e.sm.data(), e.sm.size());
            g.idx = (const uint32_t*)up(e.idx.data(), e.idx.size() * 4);
        }
        g.meta = (const uint4*)up(e.meta.data(), e.meta.size());
        g.fb = (const bf16*)up(e.fb.data(), e.fb.size() * 2);
        g.a.N = rows;
        b12 += e.sm.size() + e.idx.size() * 4 + e.meta.size() + e.fb.size() * 2;
        if (!getenv("INK_NO_VERIFY12") && Sx == 0) {   // decode on the GPU and compare with the original bits
            const size_t nb = (size_t)rows * K * 2;
            uint32_t *orig = nullptr, *dec = nullptr;
            unsigned long long* bad = nullptr;
            CU(cudaMalloc(&orig, nb));
            CU(cudaMalloc(&dec, nb));
            CU(cudaMalloc(&bad, 8));
            CU(cudaMemcpy(orig, A, nb, cudaMemcpyHostToDevice));
            CU(cudaMemset(bad, 0, 8));
            if (tc && K == H) k_dec12T2<H><<<(rows / 2 + 7) / 8, (256 * tcr_S<H>)>>>(g, dec);
            else if (tc) k_dec12T2<QD><<<(rows / 2 + 7) / 8, (256 * tcr_S<QD>)>>>(g, dec);
            else if (K == H) k_dec12<H><<<(rows / 2 + 7) / 8, 256>>>(g, dec);
            else k_dec12<QD><<<(rows / 2 + 7) / 8, 256>>>(g, dec);
            k_cmp_u32<<<1024, 256>>>(orig, dec, nb / 4, bad);
            unsigned long long hb = 0;
            CU(cudaMemcpy(&hb, bad, 8, cudaMemcpyDeviceToHost));
            CU(cudaFree(orig));
            CU(cudaFree(dec));
            CU(cudaFree(bad));
            ICHECK(hb == 0, "G15 round trip: %llu words differ (%d x %d)", hb, rows, K);
            verified12++;
        }
        return g;
    }
    // [ink-vp-qs] the qkv planes in the tcr_SQ-part fragment order (decode-verified with the matching decoder)
    G12Args up12q(const uint16_t* A, int rows) {
        Enc12 e;
        encode12(A, rows, H, &e);
        G12Args g{};
        auto up = [&](const void* p, size_t n) {
            void* d = dmalloc(std::max<size_t>(n, 16), &dev_bytes);
            a12 += std::max<size_t>(n, 16);   // [ink-pf8] review L6
            if (n) CU(cudaMemcpy(d, p, n, cudaMemcpyHostToDevice));
            return d;
        };
        const std::vector<uint32_t> P = repack12T(e, H, tcr_SQ);
        g.sm = (const uint4*)up(P.data(), P.size() * 4);
        g.idx = nullptr;
        g.meta = (const uint4*)up(e.meta.data(), e.meta.size());
        g.fb = (const bf16*)up(e.fb.data(), e.fb.size() * 2);
        g.a.N = rows;
        g.ks = tcr_SQ;
        b12 += e.sm.size() + e.idx.size() * 4 + e.meta.size() + e.fb.size() * 2;
        if (!getenv("INK_NO_VERIFY12")) {
            const size_t nb = (size_t)rows * H * 2;
            uint32_t *orig = nullptr, *dec = nullptr;
            unsigned long long* bad = nullptr;
            CU(cudaMalloc(&orig, nb));
            CU(cudaMalloc(&dec, nb));
            CU(cudaMalloc(&bad, 8));
            CU(cudaMemcpy(orig, A, nb, cudaMemcpyHostToDevice));
            CU(cudaMemset(bad, 0, 8));
            k_dec12T2<H, tcr_SQ><<<(rows / 2 + 7) / 8, 256 * tcr_SQ>>>(g, dec);
            k_cmp_u32<<<1024, 256>>>(orig, dec, nb / 4, bad);
            unsigned long long hb = 0;
            CU(cudaMemcpy(&hb, bad, 8, cudaMemcpyDeviceToHost));
            CU(cudaFree(orig));
            CU(cudaFree(dec));
            CU(cudaFree(bad));
            ICHECK(hb == 0, "G15 qkv round trip: %llu words differ (%d x %d)", hb, rows, H);
            verified12++;
        }
        return g;
    }
    // [ink-vp-qs] qkv GEMV (K = H) of nr rows on planes of either fragment order
    void qkv_gemv(const A_g12tc& gt, int Npairs_blocks, cudaStream_t s_) {
        static const int ntg = getenv("INK_NTG") ? atoi(getenv("INK_NTG")) : 4;   // [ink-tcr-dec1] (1: per-tile decode)
        if (gt.ga.i8) {   // [ink-n4-int8]
            static const bool q8tc = !getenv("INK_Q8TC") || atoi(getenv("INK_Q8TC"));   // [ink-f52-q8occ] INK_Q8TC=0: k_g12tc
            if (gt.nr <= 8 && q8tc) {
                k_q8tc<H><<<Npairs_blocks, 256, 0, s_>>>(gt);
                return;
            }
            if (gt.nr > 8 && ntg == 4) k_g12tc<H, 0, false, 1, 4, true><<<Npairs_blocks, 256, 0, s_>>>(gt);
            else if (gt.nr > 8 && ntg == 2) k_g12tc<H, 0, false, 1, 2, true><<<Npairs_blocks, 256, 0, s_>>>(gt);
            else k_g12tc<H, 0, false, 1, 1, true><<<Npairs_blocks, 256, 0, s_>>>(gt);
            return;
        }
        if (gt.ga.ks == 3) {
            if (gt.nr > 8 && ntg == 4) k_g12tcV<H, 3, 4><<<Npairs_blocks, 256, 0, s_>>>(gt);
            else if (gt.nr > 8 && ntg == 2) k_g12tcV<H, 3, 2><<<Npairs_blocks, 256, 0, s_>>>(gt);
            else if (gt.nr > 8) k_g12tcV<H, 3, 1><<<Npairs_blocks, 256, 0, s_>>>(gt);
            else k_g12tc<H, 0, false, 3><<<Npairs_blocks, 768, 0, s_>>>(gt);
            return;
        }
        if (gt.nr > 8 && ntg == 4) k_g12tc<H, 0, false, tcr_S<H>, 4><<<Npairs_blocks, 256 * tcr_S<H>, 0, s_>>>(gt);
        else if (gt.nr > 8 && ntg == 2) k_g12tc<H, 0, false, tcr_S<H>, 2><<<Npairs_blocks, 256 * tcr_S<H>, 0, s_>>>(gt);
        else k_g12tc<H, 0><<<Npairs_blocks, 256 * tcr_S<H>, 0, s_>>>(gt);
    }
    // [ink-1c8] one card: wo GEMV (K = QD) with the conv epilogue, G15 or INT8 planes: nr 0 = the plain step (MODE 1: conv1 +
    // state shift), nr >= 1 = a row step (MODE 2: conv chain from the slot states, raw rows to hist)
    void wo_gemv1(const G12Args& ga, int nr, float* hist, const int* rt, cudaStream_t s_) {
        static const int ntg2 = getenv("INK_NTGW") ? atoi(getenv("INK_NTGW")) : 4;   // [ink-tcr-dec1] review4 M1: NTG 4 spills (512 threads; see k_g12tcR)
        constexpr int S = tcr_S<QD>;
        static const bool q8w = !getenv("INK_Q8W") || atoi(getenv("INK_Q8W"));   // [ink-1c8] INK_Q8W=0: the k_g12tc INT8 forms
        if (ga.i8 && q8w) {
            if (nr == 0) k_q8w<1><<<H / 16, 256, 0, s_>>>(A_g12tc{ga, 1, QD, H, nullptr});
            else if (nr > 8 && ntg2 == 4) k_q8w<2, 4><<<H / 16, 256, 0, s_>>>(A_g12tc{ga, nr, QD, H, hist, rt});
            else if (nr > 8 && ntg2 == 2) k_q8w<2, 2><<<H / 16, 256, 0, s_>>>(A_g12tc{ga, nr, QD, H, hist, rt});
            else k_q8w<2><<<H / 16, 256, 0, s_>>>(A_g12tc{ga, nr, QD, H, hist, rt});
            return;
        }
        if (nr == 0) {
            if (ga.i8) k_g12tc<QD, 1, false, S, 1, true><<<H / 16, 256 * S, 0, s_>>>(A_g12tc{ga, 1, QD, H, nullptr});
            else k_g12tc<QD, 1><<<H / 16, 256 * S, 0, s_>>>(A_g12tc{ga, 1, QD, H, nullptr});
            return;
        }
        auto kw = nr > 8 && ntg2 == 4 ? k_g12tc<QD, 2, false, S, 4> : nr > 8 && ntg2 == 2 ? k_g12tc<QD, 2, false, S, 2> : k_g12tc<QD, 2>;
        auto kw8 = nr > 8 && ntg2 == 4 ? k_g12tc<QD, 2, false, S, 4, true> : nr > 8 && ntg2 == 2 ? k_g12tc<QD, 2, false, S, 2, true> : k_g12tc<QD, 2, false, S, 1, true>;
        (ga.i8 ? kw8 : kw)<<<H / 16, 256 * S, 0, s_>>>(A_g12tc{ga, nr, QD, H, hist, rt});
    }
    // [ink-tcr] load-time self-test (review M4): the tensor-core GEMVs of layer 0 (qkv, full-layer qkv, wo) for 8 random
    // token rows must give, for every row count 1..8, bitwise the one-row result of each token
    // [ink-n4-int8] load-time check: the INT8 decode GEMVs == the G15 GEMVs of the dequantised planes, bit by bit (qkv of a
    // local + a full layer at 1..8 / 16 / 32 rows; wo at 1 / 3 / 8 / 16 rows, plain write form)
    static constexpr int D8ST[2] = {0, 5};   // [ink-pf8] review L1: d8_selftest's layers (their G15 copies are built for it)
    // review L2: INK_QSQ=3 (qkv planes in 3 K parts) skips the qkv part of d8_selftest, so no qkv G15 copy is built for it
    bool qsq3_on() const { return getenv("INK_QSQ") && atoi(getenv("INK_QSQ")) == 3 && tcr_SQ == 3 && tcr_S<H> == 1; }
    void d8_selftest() {
        bf16* x;
        float *ya, *yb;
        CU(cudaMalloc(&x, (size_t)3 * MROW * QD * 2));
        int ldmax = std::max(QD * 3, 3 * 4096);
        for (int l : D8ST) ldmax = std::max(ldmax, L[l].NP);
        const size_t ybytes = (size_t)MROW * ldmax * 4;
        CU(cudaMalloc(&ya, ybytes));
        CU(cudaMalloc(&yb, ybytes));
        std::vector<uint16_t> hx((size_t)3 * MROW * QD);
        uint32_t r = 777u;
        for (auto& v : hx) {
            r = r * 1664525u + 1013904223u;
            v = (uint16_t)(0x3c00u + ((r >> 9) & 0x3ffu) - 0x200u) | ((r >> 31) << 15);
        }
        CU(cudaMemcpy(x, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
        size_t bad = 0, tot = 0;
        auto cmp = [&](size_t n) {
            std::vector<float> a(n), b(n);
            CU(cudaMemcpy(a.data(), ya, n * 4, cudaMemcpyDeviceToHost));
            CU(cudaMemcpy(b.data(), yb, n * 4, cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < n; i++) bad += memcmp(&a[i], &b[i], 4) != 0;
            tot += n;
        };
        for (int l : D8ST) {
            const Layer& y = L[l];
            ICHECK(!y.NPr || !y.qp8.sm || qsq3_on() || y.qp12.sm, "d8_selftest: layer %d has no G15 qkv copy", l);   // review L1
            ICHECK(!y.wo8.sm || (tps ? y.woR : y.wo12).sm, "d8_selftest: layer %d has no G15 wo copy", l);
            if (y.NPr && y.qp8.sm && y.qp12.sm && y.qp12.ks != 3)
                for (int nr : {1, 2, 3, 4, 5, 6, 7, 8, 9, 16, 24, 32}) {   // [ink-1c8] review L6: 9 / 24 = part-filled NTG groups
                    for (int v = 0; v < 2; v++) {
                        G12Args g = v ? y.qp8 : y.qp12;
                        g.a.N = y.NPr;
                        g.a.r1 = y.qr1;
                        g.a.r2 = y.qr2;
                        g.a.x0 = x;
                        g.a.x1 = x + (size_t)MROW * H;
                        g.a.x2 = x + (size_t)2 * MROW * H;
                        g.a.y = v ? yb : ya;
                        g.a.cst = nullptr;
                        qkv_gemv(A_g12tc{g, nr, H, y.NPr, nullptr}, (y.NPr / 2 + 7) / 8, 0);
                    }
                    CU(cudaDeviceSynchronize());
                    cmp((size_t)nr * y.NPr);
                }
            // [f52_review L1] the decode form: the rank's rows scattered through the row map into the full layout of P
            if (y.NPr && y.qp8.sm && y.qp12.sm && y.qp12.ks != 3 && y.qmap)
                for (int nr : {1, 2, 3, 5, 8, 16}) {
                    CU(cudaMemset(ya, 0, ybytes));
                    CU(cudaMemset(yb, 0, ybytes));
                    for (int v = 0; v < 2; v++) {
                        G12Args g = v ? y.qp8 : y.qp12;
                        g.a.N = y.NPr;
                        g.a.r1 = y.qr1;
                        g.a.r2 = y.qr2;
                        g.a.x0 = x;
                        g.a.x1 = x + (size_t)MROW * H;
                        g.a.x2 = x + (size_t)2 * MROW * H;
                        g.a.y = v ? yb : ya;
                        g.a.cst = nullptr;
                        A_g12tc gt{g, nr, H, y.NP, nullptr};
                        gt.rmap = y.qmap;
                        qkv_gemv(gt, (y.NPr / 2 + 7) / 8, 0);
                    }
                    CU(cudaDeviceSynchronize());
                    cmp((size_t)nr * y.NP);
                }
            // [ink-1c8] one card: the conv-epilogue forms of the full wo (plain MODE 1; verify MODE 2 at 1..32 rows: outputs
            // and the raw history rows)
            if (y.wo8.sm && !tps) {
                // [ink-1c8] review L6: two slots' conv states (6 H) for the two-segment row table of pass 2
                std::vector<float> hs(6 * H + 4 * H + (size_t)MROW * H);
                for (auto& v : hs) {
                    r = r * 1664525u + 1013904223u;
                    v = ((r >> 8) * (1.f / 16777216.f) - 0.5f) * 0.25f;
                }
                float *cs[2], *cw, *hi[2], *ad;
                CU(cudaMalloc(&ad, (size_t)MROW * H * 4));
                CU(cudaMemcpy(ad, hs.data() + 10 * H, (size_t)MROW * H * 4, cudaMemcpyHostToDevice));
                int* rt0;
                for (int v = 0; v < 2; v++) {
                    CU(cudaMalloc(&cs[v], 6 * H * 4));
                    CU(cudaMalloc(&hi[v], (size_t)MROW * H * 4));
                }
                CU(cudaMalloc(&cw, 4 * H * 4));
                CU(cudaMalloc(&rt0, RT_N * 4));
                CU(cudaMemset(rt0, 0, RT_N * 4));
                CU(cudaMemcpy(cw, hs.data() + 6 * H, 4 * H * 4, cudaMemcpyHostToDevice));
                std::vector<int> hrt(RT_N, 0);
                for (int pass = 0; pass < 3; pass++)   // without / with the residual input; 2: + rows of two slots
                for (int nr : {0, 1, 2, 3, 5, 8, 9, 16, 24, 32}) {   // 0: the plain form
                    if (pass == 2 && nr < 2) continue;
                    if (pass == 2) {   // rows [0, nr / 2) slot 0, [nr / 2, nr) slot 1 (segment starts 0 / nr / 2)
                        for (int j = 0; j < nr; j++) {
                            hrt[RT_SLOT + j] = j < nr / 2 ? 0 : 1;
                            hrt[RT_SEG + j] = j < nr / 2 ? 0 : nr / 2;
                        }
                        CU(cudaMemcpy(rt0, hrt.data(), RT_N * 4, cudaMemcpyHostToDevice));
                    }
                    for (int v = 0; v < 2; v++) {
                        CU(cudaMemcpy(cs[v], hs.data(), 6 * H * 4, cudaMemcpyHostToDevice));
                        G12Args g = v ? y.wo8 : y.wo12;
                        g.a.x0 = g.a.x1 = g.a.x2 = x;
                        g.a.N = H;
                        g.a.r1 = g.a.r2 = H;
                        g.a.y = v ? yb : ya;
                        g.a.cst = cs[v];
                        g.a.cw = cw;
                        g.a.add = pass ? ad : nullptr;
                        wo_gemv1(g, nr, hi[v], rt0, 0);
                    }
                    CU(cudaDeviceSynchronize());
                    const size_t n = (size_t)std::max(nr, 1) * H;
                    cmp(n);
                    if (nr) {
                        std::vector<float> a(n), b(n);
                        CU(cudaMemcpy(a.data(), hi[0], n * 4, cudaMemcpyDeviceToHost));
                        CU(cudaMemcpy(b.data(), hi[1], n * 4, cudaMemcpyDeviceToHost));
                        for (size_t i = 0; i < n; i++) bad += memcmp(&a[i], &b[i], 4) != 0;
                        tot += n;
                    } else {   // the shifted conv state
                        std::vector<float> a(3 * H), b(3 * H);
                        CU(cudaMemcpy(a.data(), cs[0], 3 * H * 4, cudaMemcpyDeviceToHost));
                        CU(cudaMemcpy(b.data(), cs[1], 3 * H * 4, cudaMemcpyDeviceToHost));
                        for (size_t i = 0; i < a.size(); i++) bad += memcmp(&a[i], &b[i], 4) != 0;
                        tot += a.size();
                    }
                }
                for (int v = 0; v < 2; v++) {
                    CU(cudaFree(cs[v]));
                    CU(cudaFree(hi[v]));
                }
                CU(cudaFree(cw));
                CU(cudaFree(ad));
                CU(cudaFree(rt0));
            }
            if (y.wo8.sm && tps)
                for (int nr : {1, 3, 8, 16}) {
                    for (int v = 0; v < 2; v++) {
                        G12Args g = v ? y.wo8 : y.woR;
                        g.a.x0 = g.a.x1 = g.a.x2 = x;
                        g.a.N = H;
                        g.a.y = v ? yb : ya;
                        const A_g12tcR a{g, nr, QD, H, sh.cb, sh.ce - sh.cb, sh.q0 * HD, sh.q1 * HD};
                        if (nr > 8) (v ? k_g12tcR<4, true> : k_g12tcR<4>)<<<H / 16, 256>>>(a);
                        else (v ? k_g12tcR<1, true> : k_g12tcR<1>)<<<H / 16, 256>>>(a);
                    }
                    CU(cudaDeviceSynchronize());
                    cmp((size_t)nr * H);
                }
        }
        CU(cudaFree(x));
        CU(cudaFree(ya));
        CU(cudaFree(yb));
        fprintf(stderr, "[ink] INK_DENSE8 rank %d: INT8 g128 dense planes %.3f GB; INT8 GEMVs vs G15 of the dequantised planes (own rows + row-map decode form): %zu of %zu values differ\n",
                sh.rank, b8 / 1e9, bad, tot);
        ICHECK(bad == 0, "INK_DENSE8 self-test: %zu values differ", bad);
    }
    void tcr_selftest() {
        const int full = 5;
        bf16* x;
        float *y8, *y1;
        const int NPm = std::max(L[0].NP, L[full].NP);
        CU(cudaMalloc(&x, (size_t)3 * MROW * QD * 2));
        CU(cudaMalloc(&y8, (size_t)MROW * NPm * 4));
        CU(cudaMalloc(&y1, (size_t)NPm * 4));
        std::vector<uint16_t> hx((size_t)3 * MROW * QD);
        uint32_t r = 12345u;
        for (auto& v : hx) {
            r = r * 1664525u + 1013904223u;
            v = (uint16_t)(0x3c00u + ((r >> 9) & 0x3ffu) - 0x200u) | ((r >> 31) << 15);   // |x| ~ 2^-7 .. 2^-6
        }
        CU(cudaMemcpy(x, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
        size_t bad = 0, tot = 0;
        std::vector<float> a8((size_t)MROW * NPm), a1(NPm);
        auto test = [&](const G12Args& m0, int K, int N, int nr) {
            G12Args g = m0;
            g.a.N = N;
            g.a.y = y8;
            g.a.cst = nullptr;
            const size_t seg = (size_t)MROW * K;
            g.a.x0 = x;
            g.a.x1 = g.a.r1 < N ? x + seg : x;
            g.a.x2 = g.a.r2 < N ? x + 2 * seg : x;
            if (K == H) {   // [ink-tcr-dec1] rows > 8: the 4-tile decode form (bitwise == one row each, checked below)
                qkv_gemv(A_g12tc{g, nr, K, N, nullptr}, (N / 2 + 7) / 8, 0);
            } else {
                auto kf = nr > 8 ? k_g12tc<QD, 0, false, tcr_S<QD>, 4> : k_g12tc<QD, 0>;
                kf<<<(N / 2 + 7) / 8, (256 * tcr_S<QD>)>>>(A_g12tc{g, nr, K, N, nullptr});
            }
            CU(cudaMemcpy(a8.data(), y8, (size_t)nr * N * 4, cudaMemcpyDeviceToHost));
            for (int t = 0; t < nr; t++) {
                G12Args g1 = g;
                g1.a.y = y1;
                g1.a.x0 += (size_t)t * K;
                g1.a.x1 += (size_t)t * K;
                g1.a.x2 += (size_t)t * K;
                if (K == H) qkv_gemv(A_g12tc{g1, 1, K, N, nullptr}, (N / 2 + 7) / 8, 0);
                else k_g12tc<QD, 0><<<(N / 2 + 7) / 8, (256 * tcr_S<QD>)>>>(A_g12tc{g1, 1, K, N, nullptr});
                CU(cudaMemcpy(a1.data(), y1, (size_t)N * 4, cudaMemcpyDeviceToHost));
                for (int i = 0; i < N; i++) bad += memcmp(&a1[i], &a8[(size_t)t * N + i], 4) != 0;
                tot += N;
            }
        };
        for (int nr = 1; nr <= MROW; nr++) {   // [ink-b-rows] row steps up to MROW rows (column tiles of 8)
            test(L[0].qp12, H, L[0].NP, nr);
            G12Args gf = L[full].qp12;
            gf.a.r1 = L[full].offK;
            gf.a.r2 = L[full].offV;
            test(gf, H, L[full].NP, nr);
            G12Args gw = L[0].wo12;
            gw.a.r1 = gw.a.r2 = H;
            test(gw, QD, H, nr);
        }
        // review r3 M2: wo epilogues, plain (conv1, state shift) vs verify (conv chain from the state) on one row
        size_t bad2 = 0, bad3 = 0;
        {
            std::vector<float> hs(3 * H + 4 * H + H);
            for (auto& v : hs) {
                r = r * 1664525u + 1013904223u;
                v = ((r >> 8) * (1.f / 16777216.f) - 0.5f) * 0.25f;
            }
            float *st1, *st2, *cw, *add, *ya, *yb, *hist;
            CU(cudaMalloc(&st1, 3 * H * 4));
            CU(cudaMalloc(&st2, 3 * H * 4));
            CU(cudaMalloc(&cw, 4 * H * 4));
            CU(cudaMalloc(&add, H * 4));
            CU(cudaMalloc(&ya, H * 4));
            CU(cudaMalloc(&yb, H * 4));
            CU(cudaMalloc(&hist, H * 4));
            CU(cudaMemcpy(st1, hs.data(), 3 * H * 4, cudaMemcpyHostToDevice));
            CU(cudaMemcpy(st2, hs.data(), 3 * H * 4, cudaMemcpyHostToDevice));
            CU(cudaMemcpy(cw, hs.data() + 3 * H, 4 * H * 4, cudaMemcpyHostToDevice));
            CU(cudaMemcpy(add, hs.data() + 7 * H, H * 4, cudaMemcpyHostToDevice));
            G12Args g = L[0].wo12;
            g.a.x0 = g.a.x1 = g.a.x2 = x;
            g.a.N = H;
            g.a.r1 = g.a.r2 = H;
            g.a.cw = cw;
            g.a.add = add;
            g.a.cst = st1;
            g.a.y = ya;
            k_g12tc<QD, 1><<<H / 16, (256 * tcr_S<QD>)>>>(A_g12tc{g, 1, QD, H, nullptr});
            g.a.cst = st2;
            g.a.y = yb;
            static int* rt0 = nullptr;   // row table of one row, slot 0
            if (!rt0) {
                CU(cudaMalloc(&rt0, RT_N * 4));
                CU(cudaMemset(rt0, 0, RT_N * 4));
            }
            k_g12tc<QD, 2><<<H / 16, (256 * tcr_S<QD>)>>>(A_g12tc{g, 1, QD, H, hist, rt0});
            std::vector<float> a(H), b(H);
            CU(cudaMemcpy(a.data(), ya, H * 4, cudaMemcpyDeviceToHost));
            CU(cudaMemcpy(b.data(), yb, H * 4, cudaMemcpyDeviceToHost));
            for (int i = 0; i < H; i++) bad2 += memcmp(&a[i], &b[i], 4) != 0;
            // review r3 M1 / [ink-b-dnsh]: NVFP4 down, plain form (k_dn4p) vs the row-step form (k_order + k_dn4o +
            // k_dsum) with the token as rows 0 and 4 of a 6-row step whose other rows share its experts (jobs of 1..4
            // users, an expert split over two jobs)
            const Layer& y = L[0];
            if (y.fmt == 0) {
                constexpr int TR = 6;
                float *act, *part, *yo;
                int* ids;
                OrdBuf* ob;
                CU(cudaMalloc(&act, (size_t)TR * TOPK * I * 4));
                CU(cudaMalloc(&part, (size_t)TR * TOPK * H * 4));
                CU(cudaMalloc(&yo, (size_t)TR * H * 4));
                CU(cudaMalloc(&ids, TR * TOPK * 4));
                CU(cudaMalloc(&ob, sizeof(OrdBuf)));
                std::vector<float> ha((size_t)TR * TOPK * I);
                for (auto& v : ha) {
                    r = r * 1664525u + 1013904223u;
                    v = ((r >> 8) * (1.f / 16777216.f) - 0.5f) * 4.f;
                }
                std::copy(ha.begin(), ha.begin() + TOPK * I, ha.begin() + 4 * TOPK * I);   // row 4 = row 0
                const int hid[TR * TOPK] = {3, 17, 29, 41, 64, 77, 101, 126,  17, 3, 5, 41, 90, 77, 8, 9,
                                            3, 18, 29, 40, 64, 70, 101, 127,  3, 11, 12, 13, 14, 15, 16, 17,
                                            3, 17, 29, 41, 64, 77, 101, 126,  126, 101, 3, 2, 1, 0, 41, 64};
                CU(cudaMemcpy(act, ha.data(), ha.size() * 4, cudaMemcpyHostToDevice));
                CU(cudaMemcpy(ids, hid, sizeof hid, cudaMemcpyHostToDevice));
                const A_dn4 d1{y.c2, y.s2, act, ids, ya, nullptr, nullptr, nullptr, 0};
                const A_dn4 d2{y.c2, y.s2, act, ids, yo, nullptr, nullptr, nullptr, 1};
                k_dn4p<2, 2><<<H / 32, 512>>>(d1);
                k_order<<<1, 256>>>(ids, TR * TOPK, 4, ob);
                k_dn4o<4, 2><<<dim3(TR * TOPK, H / 128), 256>>>(d2, ob, part);
                k_dsum<<<dim3(H / 256, TR), 256>>>(part, yo);
                CU(cudaMemcpy(a.data(), ya, H * 4, cudaMemcpyDeviceToHost));
                for (int row : {0, 4}) {
                    CU(cudaMemcpy(b.data(), yo + (size_t)row * H, H * 4, cudaMemcpyDeviceToHost));
                    for (int i = 0; i < H; i++) bad3 += memcmp(&a[i], &b[i], 4) != 0;
                }
                for (void* f : {(void*)act, (void*)part, (void*)yo, (void*)ids, (void*)ob}) CU(cudaFree(f));
            }
            for (float* f : {st1, st2, cw, add, ya, yb, hist}) CU(cudaFree(f));
        }
        CU(cudaFree(x));
        CU(cudaFree(y8));
        CU(cudaFree(y1));
        ICHECK(bad == 0, "[ink-tcr] self-test: %zu of %zu GEMV outputs differ between row counts", bad, tot);
        ICHECK(bad2 == 0, "[ink-tcr] self-test: %zu wo outputs differ between the plain and verify conv epilogues", bad2);
        ICHECK(bad3 == 0, "self-test: %zu NVFP4 down outputs differ between the plain and verify kernels", bad3);
        fprintf(stderr, "[ink] self-test: tensor-core GEMV %zu outputs, row counts 1..%d bitwise equal; wo plain / verify epilogues and NVFP4 down plain / verify kernels bitwise equal\n", tot, MROW);
    }
    size_t b12 = 0;
    // [ink-n4-int8] INK_DENSE8=1 (lossy, opt-in): the dense attention weights (wq / wr / gate_attn / wk / wv / wo of every
    // layer) RTN INT8 with an fp16 scale per 128 inputs, the arithmetic of tools/inkling/fakequant_dense.py int8g128
    // (s = fp16(amax / 127), 0 -> 1; q = clamp(rint(w / s), -127, 127)); every path computes with d = bf16_rn(q s) (the G15
    // planes and the prefill operands hold d), the TP decode GEMVs read the INT8 planes (same bits as d's G15 planes)
    // [ink-dense8-default] default on when <model>/dense8.safetensors (or INK_DENSE8_FILE) is present ([ink-1c8] one card
    // too: its decode GEMVs and prefill read INT8 planes now); INK_DENSE8=0 = off (G15); INK_DENSE8=1 = on (without the
    // file RTN at load)
    bool dense8 = false;
    bool dense8_st = false;   // [ink-pf8] stored codes (dense8.safetensors), else RTN at load
    size_t b8 = 0;
    struct Q8 {
        std::vector<int8_t> q;
        std::vector<uint16_t> s;    // [rows][K / 128] fp16 bits
        std::vector<uint8_t> isq;   // row quantised (else raw BF16: sink / sconv rows)
        int K = 0;
    };
    static uint16_t f2bf_rn(float f) {
        uint32_t u;
        memcpy(&u, &f, 4);
        u += 0x7fffu + ((u >> 16) & 1u);
        return (uint16_t)(u >> 16);
    }
    static float bf2f_(uint16_t b) {
        const uint32_t u = (uint32_t)b << 16;
        float f;
        memcpy(&f, &u, 4);
        return f;
    }
    // rows [r0, r1) of the N x K matrix A: quantise, and A's rows := d
    static void rtn8_rows(uint16_t* A, int K, int r0, int r1, Q8& o) {
        for (int r = r0; r < r1; r++) {
            uint16_t* w = A + (size_t)r * K;
            o.isq[r] = 1;
            for (int g0 = 0; g0 < K; g0 += 128) {
                float am = 0.f;
                for (int j = 0; j < 128; j++) am = std::max(am, fabsf(bf2f_(w[g0 + j])));
                __half hs = __float2half_rn(am / 127.0f);
                float sf = __half2float(hs);
                if (sf == 0.f) {
                    hs = __float2half_rn(1.f);
                    sf = 1.f;
                }
                o.s[(size_t)r * (K / 128) + g0 / 128] = __half_as_ushort(hs);
                for (int j = 0; j < 128; j++) {
                    const float v = std::min(127.f, std::max(-127.f, rintf(bf2f_(w[g0 + j]) / sf)));
                    o.q[(size_t)r * K + g0 + j] = (int8_t)v;
                    w[g0 + j] = f2bf_rn((float)(int)v * sf);
                }
            }
        }
    }
    // [ink-int8-margin] rows [r0, r1) of A from stored codes (int8 [r1 - r0, K]) and scales (fp16 [r1 - r0, K / 128]) of
    // dense8.safetensors (tools/inkling/gptq_dense.py: error-feedback rounding, same grid); A's rows := d = bf16_rn(q s).
    // Returns how many of A's values differed from d numerically (0 when A is the matching dequantised checkpoint).
    static size_t st8_rows(uint16_t* A, int K, int r0, int r1, Q8& o, const Tens& tq, const Tens& ts) {
        ICHECK(tq.dtype == "I8" && ts.dtype == "F16" && tq.shape.size() == 2 && ts.shape.size() == 2 &&
                   tq.shape[0] == r1 - r0 && tq.shape[1] == K && ts.shape[0] == r1 - r0 && ts.shape[1] == K / 128,
               "dense8.safetensors: unexpected code / scale tensors");
        const int8_t* q = (const int8_t*)tq.p;
        const uint16_t* sc = (const uint16_t*)ts.p;
        size_t diff = 0;
        for (int r = r0; r < r1; r++) {
            uint16_t* w = A + (size_t)r * K;
            const size_t rr = (size_t)(r - r0);
            o.isq[r] = 1;
            for (int g = 0; g < K / 128; g++) {
                const uint16_t hb = sc[rr * (K / 128) + g];
                const float sf = __half2float(__ushort_as_half(hb));
                ICHECK(sf > 0.f && std::isfinite(sf), "dense8.safetensors: bad scale");
                o.s[(size_t)r * (K / 128) + g] = hb;
                for (int j = 0; j < 128; j++) {
                    const int v = q[rr * K + g * 128 + j];
                    ICHECK(v >= -127 && v <= 127, "dense8.safetensors: code -128");
                    o.q[(size_t)r * K + g * 128 + j] = (int8_t)v;
                    const uint16_t d = f2bf_rn((float)v * sf);
                    diff += bf2f_(w[g * 128 + j]) != bf2f_(d);   // numeric (the tool writes -0 for negative zero codes)
                    w[g * 128 + j] = d;
                }
            }
        }
        return diff;
    }
    static void q8_init(Q8& o, int N, int K) {
        o.K = K;
        o.q.assign((size_t)N * K, 0);
        o.s.assign((size_t)N * (K / 128), 0);
        o.isq.assign(N, 0);
    }
    // planes of N rows (even) x K: codes q (+128), scales s, D = the BF16 rows (d; raw rows of the fallback groups)
    G12Args up8(const int8_t* q, const uint16_t* sc, const uint8_t* isq, const uint16_t* D, int N, int K) {
        ICHECK(N % 2 == 0 && K % 256 == 0, "up8 %d x %d", N, K);
        const int G = N / 2, NT = (G + 7) / 8, NC = K / 256, NG = K / 128;
        std::vector<uint32_t> P((size_t)NT * NC * 8 * 32 * 4, 0x80808080u), SC((size_t)NT * NC * 2 * 8, 0u);
        std::vector<uint32_t> meta((size_t)G * 4, 0u);
        std::vector<uint16_t> fb;
        for (int g = 0; g < G; g++) {
            const int b = g / 8, n = g % 8;
            if (!isq[2 * g] || !isq[2 * g + 1]) {
                meta[(size_t)g * 4] = 255u << 16;
                meta[(size_t)g * 4 + 1] = (uint32_t)(fb.size() / (2 * (size_t)K));
                fb.insert(fb.end(), D + (size_t)2 * g * K, D + (size_t)(2 * g + 2) * K);
                continue;
            }
            for (int c = 0; c < NC; c++)
                for (int w = 0; w < 8; w++)
                    for (int qq = 0; qq < 4; qq++) {
                        const int l = 4 * w + qq, L = 4 * n + qq, e0 = c * 256 + l * 8;
                        uint32_t* u = P.data() + ((((size_t)b * NC + c) * 8 + w) * 32 + L) * 4;
                        for (int r = 0; r < 2; r++)
                            for (int h = 0; h < 2; h++) {
                                uint32_t v = 0;
                                for (int k = 0; k < 4; k++) v |= (uint32_t)(uint8_t)(q[(size_t)(2 * g + r) * K + e0 + 4 * h + k] + 128) << (8 * k);
                                u[2 * r + h] = v;
                            }
                        if (qq == 0 && (w & 3) == 0)
                            SC[(((size_t)b * NC + c) * 2 + (w >> 2)) * 8 + n] =
                                (uint32_t)sc[(size_t)2 * g * NG + 2 * c + (w >> 2)] | ((uint32_t)sc[(size_t)(2 * g + 1) * NG + 2 * c + (w >> 2)] << 16);
                    }
        }
        auto up = [&](const void* p, size_t n) {
            void* d = dmalloc(std::max<size_t>(n, 16), &dev_bytes);
            if (n) CU(cudaMemcpy(d, p, n, cudaMemcpyHostToDevice));
            return d;
        };
        G12Args g{};
        g.sm = (const uint4*)up(P.data(), P.size() * 4);
        g.idx = (const uint32_t*)up(SC.data(), SC.size() * 4);
        g.meta = (const uint4*)up(meta.data(), meta.size() * 4);
        g.fb = (const bf16*)up(fb.data(), fb.size() * 2);
        g.a.N = N;
        g.i8 = 1;
        b8 += P.size() * 4 + SC.size() * 4 + meta.size() * 4 + fb.size() * 2;
        if (!getenv("INK_NO_VERIFY12")) {   // [ink-pf8] prefill decodes these planes (k_dec8): == D bitwise, every matrix
            const size_t nb = (size_t)N * K * 2;
            uint32_t *orig = nullptr, *dec = nullptr;
            unsigned long long* bad = nullptr;
            CU(cudaMalloc(&orig, nb));
            CU(cudaMalloc(&dec, nb));
            CU(cudaMalloc(&bad, 8));
            CU(cudaMemcpy(orig, D, nb, cudaMemcpyHostToDevice));
            CU(cudaMemset(bad, 0, 8));
            k_dec8<<<NT, 256>>>(g, dec, K);
            k_cmp_u32<<<1024, 256>>>(orig, dec, nb / 4, bad);
            unsigned long long hb = 0;
            CU(cudaMemcpy(&hb, bad, 8, cudaMemcpyDeviceToHost));
            CU(cudaFree(orig));
            CU(cudaFree(dec));
            CU(cudaFree(bad));
            ICHECK(hb == 0, "INT8 planes round trip: %llu words differ (%d x %d)", hb, N, K);
            verified8++;
        }
        return g;
    }
    size_t a12 = 0;   // [ink-pf8] bytes allocated for G15 planes (up12 / up12q)
    int verified12 = 0, verified8 = 0;
    bool keep16 = false;
    // [ink-pf8] dense8 on TP: prefill reads the INT8 planes (k_dec8 -> BF16 for cuBLAS), no G15 copy of qkv / wo except
    // layers 0 and 5 until d8_selftest (freed after it)
    // [ink-1c8] the same on one card (one-card INT8 planes: INK_1C8)
    // [ink-pf8-wob] dense8 on TP (default, user 11-25): no BF16 wo copy (woB); prefill decodes wo8 into WS (k_dec8, same
    // bits: up8 round trip): TP2 context 553,952 -> 565,216 for prefill 2K / 8K / 120K -0.3 / -0.6 / -0.8 %. INK_PF8WOB=0: keep woB
    bool wob8 = (!getenv("INK_PF8WOB") || !*getenv("INK_PF8WOB") || atoi(getenv("INK_PF8WOB")));   // (empty = unset)
    size_t b12st = 0, d12st = 0;   // the self-test layers' G15 planes: encoded / allocated bytes (freed after d8_selftest)
    static void free12(G12Args& g) {
        for (const void* p : {(const void*)g.sm, (const void*)g.idx, (const void*)g.meta, (const void*)g.fb})
            if (p) CU(cudaFree((void*)p));
        g = G12Args{};
    }
    // [ink-1c8] the matrix prefill decodes to BF16 (dec16): the INT8 planes when the layer has them
    const G12Args& pf_src(const G12Args& g8, const G12Args& g12) const { return g8.sm ? g8 : g12; }
    template <class T>
    T* upraw2(const void* p, size_t n) {
        void* d = dmalloc(n, &dev_bytes);
        CU(cudaMemcpy(d, p, n, cudaMemcpyHostToDevice));
        return (T*)d;
    }
    template <class T>
    T* upraw(const Tens& t, size_t n = 0) {
        if (!n) n = t.n;
        return (T*)rep_up(t.p, n, 0, [&] {   // [ink-tp-dec1] shared by the ranks of a device
            void* d = dmalloc(n, &dev_bytes);
            CU(cudaMemcpy(d, t.p, n, cudaMemcpyHostToDevice));
            return d;
        });
    }
