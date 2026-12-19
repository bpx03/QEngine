// Inkling engine: the rank's part of a layer (TP load of attention and experts). Lines 5793-5955 of src/inkling/ink.cu before the split.
// Holds: tcx_rmax, tcx_rmax_layer, tp_load_experts.
// A piece of engine.cu, included there inside struct Engine::Impl (namespace ink) after load_upload.inc; not a standalone header.
    // ---- [ink-tp-dec1] the rank's part of a layer
    // fused projection rows: q side of the rank's q heads (q, r, gate, sink), K rows (+ dynamic taps) and V rows of its
    // K / V heads, gathered in this order; qmap = their rows in the full layout (decode keeps P in the full layout; TP prefill sub-chunks may use the compact gather order, [ink-pf3-qkv]).
    // An odd count repeats the last row (same value written twice). wo: columns [256 cb, 256 ce), one chunk per part.
    void tp_load_attn(Layer& y, const std::vector<uint16_t>& wp, const uint16_t* wo, const Q8* qp = nullptr, const Q8* qo = nullptr, bool g12q = true, bool g12o = true) {
        std::vector<int> rows;
        for (int h = sh.q0; h < sh.q1; h++)
            for (int i = 0; i < HD; i++) rows.push_back(OFF_Q + h * HD + i);
        for (int h = sh.q0; h < sh.q1; h++)
            for (int i = 0; i < DREL; i++) rows.push_back(OFF_R + h * DREL + i);
        for (int h = sh.q0; h < sh.q1; h++)
            for (int i = 0; i < HD; i++) rows.push_back(OFF_G + h * HD + i);
        for (int h = sh.q0; h < sh.q1; h++) rows.push_back(OFF_S + h);
        y.qr1 = (int)rows.size();
        for (int k = 0; k < 2; k++) {
            const int off = k ? y.offV : y.offK;
            for (int h = sh.kv0; h < sh.kv1; h++)
                for (int i = 0; i < HD; i++) rows.push_back(off + h * HD + i);
            if (y.full)
                for (int h = sh.kv0; h < sh.kv1; h++)
                    for (int j = 0; j < 4; j++) rows.push_back(off + KVD + h * 4 + j);
            if (k == 0) y.qr2 = (int)rows.size();
        }
        y.qruns.clear();
        for (int r = 0; r < (int)rows.size(); r++) {   // [ink-tp-pf] (before the odd-count pad row)
            const int seg = r < y.qr1 ? 0 : r < y.qr2 ? 1 : 2;
            auto& q = y.qruns;
            if (!q.empty() && q.back()[3] == seg && q.back()[1] + q.back()[2] == rows[r] && q.back()[0] + q.back()[2] == r) q.back()[2]++;
            else q.push_back({r, rows[r], 1, seg});
        }
        {   // [ink-pf3-qkv] compact layout (the gather order above)
            const int nq = sh.nq(), nkv = sh.nkv();
            y.dq = OFF_Q + sh.q0 * HD;
            y.dr = OFF_R + sh.q0 * DREL - nq * HD;
            y.dg = OFF_G + sh.q0 * HD - nq * (HD + DREL);
            y.ds = OFF_S + sh.q0 - nq * (2 * HD + DREL);
            y.cK = y.qr1;
            y.cKt = y.full ? y.qr1 + nkv * HD : -1;
            y.cV = y.qr2;
            y.cVt = y.full ? y.qr2 + nkv * HD : -1;
        }
        if (rows.size() % 2) rows.push_back(rows.back());
        y.NPr = (int)rows.size();
        // pf3_review M1: k_pattn reads the q heads of its KV heads' groups (partial groups: heads outside the rank's
        // compact columns); M2: segment starts and the row stride 16 B aligned for cuBLAS (TP2: 3,276 / 3,788 / 4,300)
        y.pcok = sh.q0 == GQ * sh.kv0 && sh.q1 == GQ * sh.kv1 && y.qr1 % 4 == 0 && y.qr2 % 4 == 0 && y.NPr % 4 == 0;
        if (y.NPr) {
            std::vector<uint16_t> g((size_t)y.NPr * H);
            for (int r = 0; r < y.NPr; r++) memcpy(g.data() + (size_t)r * H, wp.data() + (size_t)rows[r] * H, H * 2);
            if (!qp || g12q) y.qp12 = up12(g.data(), y.NPr, H, true, 0, true);   // [ink-pf8] dense8: only for the self-test
            if (qp) {   // [ink-n4-int8] the same rows
                std::vector<int8_t> q8((size_t)y.NPr * H);
                std::vector<uint16_t> s8((size_t)y.NPr * (H / 128));
                std::vector<uint8_t> iq(y.NPr);
                for (int r = 0; r < y.NPr; r++) {
                    memcpy(q8.data() + (size_t)r * H, qp->q.data() + (size_t)rows[r] * H, H);
                    memcpy(s8.data() + (size_t)r * (H / 128), qp->s.data() + (size_t)rows[r] * (H / 128), H / 128 * 2);
                    iq[r] = qp->isq[rows[r]];
                }
                y.qp8 = up8(q8.data(), s8.data(), iq.data(), g.data(), y.NPr, H);
            }
            y.qmap = (int*)dmalloc(rows.size() * 4, &dev_bytes);
            CU(cudaMemcpy(y.qmap, rows.data(), rows.size() * 4, cudaMemcpyHostToDevice));
        }
        const int nc = sh.ce - sh.cb;
        if (nc > 0) {
            std::vector<uint16_t> g((size_t)H * 256 * nc);
            for (int r = 0; r < H; r++) memcpy(g.data() + (size_t)r * 256 * nc, wo + (size_t)r * QD + 256 * sh.cb, (size_t)256 * nc * 2);
            if (!qo || g12o) y.woR = up12(g.data(), H, 256 * nc, true, nc);   // [ink-pf8] dense8: only for the self-test
            if (qo) {   // [ink-n4-int8] the rank's column chunks (128-groups inside a chunk)
                const int K = 256 * nc, NGf = QD / 128;
                std::vector<int8_t> q8((size_t)H * K);
                std::vector<uint16_t> s8((size_t)H * (K / 128));
                std::vector<uint8_t> iq(H, 1);
                for (int r = 0; r < H; r++) {
                    memcpy(q8.data() + (size_t)r * K, qo->q.data() + (size_t)r * QD + 256 * sh.cb, K);
                    memcpy(s8.data() + (size_t)r * (K / 128), qo->s.data() + (size_t)r * NGf + 2 * sh.cb, K / 128 * 2);
                    ICHECK(qo->isq[r], "wo row %d not quantised", r);
                }
                y.wo8 = up8(q8.data(), s8.data(), iq.data(), g.data(), H, K);
            }
            // [ink-tp-pf] prefill GEMM operand; [ink-pf8-wob] with the INT8 planes prefill decodes wo8 into WS instead
            if (pfx && !(qo && wob8)) y.woB = upraw2<bf16>((const bf16*)g.data(), g.size() * 2);
        }
    }
    // experts: intermediate columns [32 ua, 32 ub) of every expert (gate / up row pairs, down columns), per-expert factors
    // [ink-tp-tcx] MXFP8: the max E8M0 byte of rows [r0, r0 + nr) of each expert block (rpe rows x rb bytes), bytes
    // [c0, c0 + cn) of every row; blocks below max - 14 are inexact in the fp16 weight form (counted)
    uint8_t* tcx_rmax(const Tens& t, int rpe, size_t rb, int r0, int nr, size_t c0, size_t cn, long long& bad, long long& nb) {
        std::vector<uint8_t> h((size_t)NE * nr);
        for (int e = 0; e < NE; e++)
            for (int r = 0; r < nr; r++) {
                const uint8_t* q = t.p + ((size_t)e * rpe + r0 + r) * rb + c0;
                int m = 0;
                for (size_t j = 0; j < cn; j++) m = std::max(m, (int)q[j]);
                for (size_t j = 0; j < cn; j++) bad += (int)q[j] < m - 14;
                nb += cn;
                h[(size_t)e * nr + r] = (uint8_t)m;
            }
        return upraw2<uint8_t>(h.data(), h.size());
    }
    void tcx_rmax_layer(Layer& y, const Tens& s13, const Tens& s2, int i0, int ni) {
        long long bad = 0, nb = 0;
        y.m13 = tcx_rmax(s13, 2 * I, H / 32, 2 * i0, 2 * ni, 0, H / 32, bad, nb);
        y.m2 = tcx_rmax(s2, H, I / 32, 0, H, i0 / 32, ni / 32, bad, nb);
        tcx_bad += bad;
        tcx_nb += nb;
    }
    long long tcx_bad = 0, tcx_nb = 0;
    void tp_load_experts(Layer& y, const std::string& p, const Tens& w13) {
        const std::string pf = "model.llm.";
        const int nu = sh.nu(), ni = nu * TP_UNIT, i0 = sh.ua * TP_UNIT;
        // rows [r0, r0 + nr) of each of NE blocks of `rpe` rows x rb bytes, bytes [c0, c0 + cn) of every row
        auto cut = [&](const Tens& t, int rpe, size_t rb, int r0, int nr, size_t c0, size_t cn) -> uint8_t* {
            ICHECK(t.n == (size_t)NE * rpe * rb, "expert tensor bytes");
            std::vector<uint8_t> h((size_t)NE * nr * cn);
            for (int e = 0; e < NE; e++)
                for (int r = 0; r < nr; r++)
                    memcpy(h.data() + ((size_t)e * nr + r) * cn, t.p + ((size_t)e * rpe + r0 + r) * rb + c0, cn);
            return upraw2<uint8_t>(h.data(), h.size());
        };
        if (y.fmt == 0) {
            ICHECK(w13.shape == std::vector<long long>({NE, 2 * I, H / 2}), "w13 shape");
            const Tens& s13 = f.get(pf + p + "mlp.experts.w13_weight_scale", "F8_E4M3", {NE, 2 * I, H / 16});
            const Tens& c2 = f.get(pf + p + "mlp.experts.w2_weight", "U8", {NE, H, I / 2});
            const Tens& s2 = f.get(pf + p + "mlp.experts.w2_weight_scale", "F8_E4M3", {NE, H, I / 16});
            if (nu) {
                y.c13 = cut(w13, 2 * I, H / 2, 2 * i0, 2 * ni, 0, H / 2);
                y.s13 = cut(s13, 2 * I, H / 16, 2 * i0, 2 * ni, 0, H / 16);
                y.c2 = cut(c2, H, I / 2, 0, H, i0 / 2, ni / 2);
                y.s2 = cut(s2, H, I / 16, 0, H, i0 / 16, ni / 16);
            }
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
                (k ? y.f2 : y.f13) = upraw2<float>(fac.data(), NE * 4);
            }
        } else {
            ICHECK(w13.dtype == "F8_E4M3" && w13.shape == std::vector<long long>({NE, 2 * I, H}), "w13 fp8 shape");
            const Tens& s13 = f.get(pf + p + "mlp.experts.w13_weight_scale", "U8", {NE, 2 * I, H / 32});
            const Tens& c2 = f.get(pf + p + "mlp.experts.w2_weight", "F8_E4M3", {NE, H, I});
            const Tens& s2 = f.get(pf + p + "mlp.experts.w2_weight_scale", "U8", {NE, H, I / 32});
            if (nu) {
                y.c13 = cut(w13, 2 * I, H, 2 * i0, 2 * ni, 0, H);
                y.s13 = cut(s13, 2 * I, H / 32, 2 * i0, 2 * ni, 0, H / 32);
                y.c2 = cut(c2, H, I, 0, H, i0, ni);
                y.s2 = cut(s2, H, I / 32, 0, H, i0 / 32, ni / 32);
                if (tcx_min > 0) tcx_rmax_layer(y, s13, s2, i0, ni);
            }
            std::vector<float> one(NE, 1.f);
            y.f13 = upraw2<float>(one.data(), NE * 4);
            y.f2 = upraw2<float>(one.data(), NE * 4);
        }
    }
