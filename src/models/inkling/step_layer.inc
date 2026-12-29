// Inkling engine: one layer application (layer / layer_). Lines 7546-8264 of src/inkling/ink.cu before the split.
// Holds: layer, layer_.
// A piece of engine.cu, included there inside struct Engine::Impl (namespace ink) after step_ops.inc; not a standalone header.
    void layer(int l, int p, int T, const float* hin, std::vector<const float*> bs, float* const* msg, float* hout) {
        if (pf_half > 0) CU(cudaStreamWaitEvent(st, pfEv[pf_half - 1][app(l, p)], 0));   // [ink-tp-pf2] after sub-chunk j - 1's application
        if (sp_ok(T)) layer_sp(l, p, T, hin, bs, msg, hout);   // [ink-tp-sp]
        else layer_(l, p, T, hin, std::move(bs), msg, hout);
        if (pf_half >= 0 && pf_half < pfk - 1) CU(cudaEventRecord(pfEv[pf_half][app(l, p)], st));
    }
    // [ink-kv-bits] the decode attention over packed rows (merge lanes by the grid, as the BF16 launches)
    void tb3_packed(const A_attn_tb& at, const AppState& s, dim3 g, bool one) {
        kv_dispatch(kf, [&](auto F) {
            using FT = decltype(F);
            if constexpr (FT::PACKED) {
                if (one) (g.y <= 128 ? k_attn_tb3_f<FT, true, 4> : k_attn_tb3_f<FT, true>)<<<g, 128, 0, st>>>(at, s.Sc);
                else (g.y <= 128 ? k_attn_tb3_f<FT, false, 4> : k_attn_tb3_f<FT, false>)<<<g, 128, 0, st>>>(at, s.Sc);
            }
        });
    }
    void layer_(int l, int p, int T, const float* hin, std::vector<const float*> bs, float* const* msg, float* hout) {
        Layer& y = L[l];
        const bool dec = T == 1 || vR;   // decode form (one step, or the verify rows with the one-step arithmetic)
        const AppState& s = vR ? A0[app(l, p)] : A[app(l, p)];   // row steps: slot 0 base + the row table DRT
        const bool bnd = l % BLOCK == 0;
        const bool shared_in = !y.full && !msg;   // q, k, v from one normed input
        const bf16* nw[3] = {y.nq, y.full ? y.nk : y.nq, y.full ? y.nv : y.nq};
        // attention input(s) -> normed bf16 XB[0..2]
        if (spm & SP_IN) {   // [ink-tp-sp] stage mask (one-card / decode: all stages)
        if (l == 0) go(k_rmsnorm, 0, dim3(T), 256, A_rmsnorm{hin, y.nq, XB[0], nullptr});
        else {
            BresArgs a{};
            for (auto b : bs) a.s[a.ns++] = b;
            a.s[a.ns++] = hin;
            a.nq = y.full ? 3 : 1;
            for (int q = 0; q < a.nq; q++) {
                a.q[q] = y.aq + q * H;
                if (msg) a.out[q] = XA[q];
                else {
                    a.nw[q] = nw[q];
                    a.outb[q] = XB[q];
                }
            }
            const bool zf = msg && dec && ab != 13;   // message-gate z rows inside the residual kernel
            // [ink-audit-nq3split] full layers, decode / short row steps (the k_bres256 launches): one output per block
            static const bool nonq3 = getenv("INK_NONQ3") != nullptr;
            const bool q1 = a.nq == 3 && dec && T <= VR && ab != 47 && !nonq3 && !BCHK;   // review4 L3: the check sums every output
            if (zf) {
                a.zg = 3;
                for (int g = 0; g < 3; g++) {
                    a.mm[g] = msg[g];
                    a.gdn[g] = y.gd[g];
                    a.mgi[g] = g;
                }
                a.mni = MN + (size_t)(l - LOOP0) * T * 4;
                a.z = ZB;
                if (bres2(T)) {
                    a.zx = XZ;
                    bres_go(dim3(T, 1), a);
                    bresZ_go(a, T, 24);
                } else {
                    a.qone = q1;
                    if (T * 24 > brzl_min) {   // [ink-vp-brzl] more blocks than one wave of the early-load form
                        a.alg = 1;
                        a.chk = BCHK;
                        if (a.nq == 1) go(k_bres256z<1>, 0, dim3(T, 24), 256, A_bres{a});
                        else go(k_bres256z<3>, 0, dim3(T, 24), 256, A_bres{a});
                    } else bres_go(dim3(T, 24), a);
                }
            } else if (q1) {
                a.qone = 1;
                bres_go(dim3(T, 3), a);
            } else
                bres_go(T, a);
        }
        if (msg) {
            const bool zf = dec && ab != 13;
            MgArgs a{};
            Norm3 n{};
            for (int g = 0; g < 3; g++) {
                a.h[g] = y.full ? XA[g] : XA[0];
                a.m[g] = msg[g];
                a.down[g] = y.gd[g];
                a.f[g] = y.gf[g];
                a.g[g] = y.gg[g];
                a.out[g] = XG[g];
                n.x[g] = XG[g];
                n.w[g] = nw[g];
                n.o[g] = XB[g];
            }
            if (T > 1 && !vR && pfx && pfmg) pf_mg(a, 3, T);   // prefill: tensor-core message gates ([ink-pf-mg])
            else {
                if (!zf) go(k_mgz, 0, dim3(dim3(GR / 8, T, 3)), 256, A_mgz{a, ZB});
                if (dec && T > 1 && ab != 130) k_mgoT<4><<<dim3(H / 256, (T + 3) / 4, 3), 256, 0, st>>>(A_mgo{a, ZB}, T);   // A/B 130: k_mgo
                else go(k_mgo, 0, dim3(dim3(H / 256, T, 3)), 256, A_mgo{a, ZB});
            }
            go(k_rmsnorm3, 0, dim3(dim3(T, 3)), 256, A_rmsnorm3{n});
        }
        }   // SP_IN
        if (spm & SP_ATT) {
        if (dec) {   // one GEMV launch for all projections of the application
            G12Args ga = y.qp8.sm ? y.qp8 : y.qp12;   // [ink-n4-int8]
            GemvArgs& g = ga.a;
            g.W = y.Wp;
            g.x0 = XB[0];
            g.x1 = shared_in ? XB[0] : XB[1];
            g.x2 = shared_in ? XB[0] : XB[2];
            g.N = y.NPr;   // [ink-tp-dec1] the rank's rows (all: NP, offK, offV)
            g.r1 = y.qr1;
            g.r2 = y.qr2;
            g.y = P;
            // [ink-tcr] one tensor-core kernel for every row count (verify rows == plain bitwise)
            A_g12tc gt{ga, vR ? vR : 1, H, y.NP, nullptr};
            gt.rmap = y.qmap;
            if (y.NPr) qkv_gemv(gt, (y.NPr / 2 + 7) / 8, st);   // [ink-vp-qs] the planes' fragment order
        } else if (tps) {   // [ink-tp-pf] the rank's gathered rows: one GEMM per contiguous run into the full layout of P
            const bf16* W = y.NPr ? dec16(y.qp8.sm ? y.qp8 : y.qp12, H, nullptr) : nullptr;   // [ink-pf8]
            auto qrows = [&](int r0, int r1) {   // rows [r0, r1) of every run
                if (r1 > r0 && W && pcP(T, y)) {   // [ink-pf3-qkv] compact: [0, qr1) XB[0], [qr1, qr2) XB[1], [qr2, NPr) XB[2]
                    float* pc = P + (size_t)r0 * y.NPr;
                    if (shared_in) gemm(W, y.NPr, H, XB[0] + (size_t)r0 * H, r1 - r0, pc, y.NPr);
                    else {
                        const int b[4] = {0, y.qr1, y.qr2, y.NPr};
                        for (int g = 0; g < 3; g++)
                            if (b[g + 1] > b[g]) gemm(W + (size_t)b[g] * H, b[g + 1] - b[g], H, XB[g] + (size_t)r0 * H, r1 - r0, pc + b[g], y.NPr);
                    }
                } else if (r1 > r0 && W)
                    for (const auto& r : y.qruns)
                        gemm(W + (size_t)r[0] * H, r[2], H, XB[shared_in ? 0 : r[3]] + (size_t)r0 * H, r1 - r0, P + (size_t)r0 * y.NP + r[1], y.NP);
            };
            if (sp) {   // [ink-tp-sp] own rows while the peers' rows are in flight
                const int a = sp_a(T, sh.rank), b = sp_a(T, sh.rank + 1);
                qrows(a, b);
                tp_ag_wait();
                qrows(0, a);
                qrows(b, T);
            } else
                qrows(0, T);
        } else {
            const bf16* W = dec16(pf_src(y.qp8, y.qp12), H, y.Wp);   // prefill: BF16 for cuBLAS ([ink-1c8] from the INT8 planes)
            if (shared_in) gemm(W, y.NP, H, XB[0], T, P, y.NP);
            else {
                gemm(W, y.offK, H, XB[0], T, P, y.NP);
                if (!kv_skip) {   // [ink-pf-cut] tail rows: K / V already written by layer_kv
                    gemm(W + (size_t)y.offK * H, y.offV - y.offK, H, XB[1], T, P + y.offK, y.NP);
                    gemm(W + (size_t)y.offV * H, y.NP - y.offV, H, XB[2], T, P + y.offV, y.NP);
                }
            }
        }
        if (vR) {
            A_qkv1R qr{A_qkv1{P, y.NP, y.offK, y.offV, y.full, y.qs, y.rs, y.kw, y.vw, s.kst, s.vst, s.K, s.V, s.cap, s.ring, DRT, Qf, Rf, Sf},
                       s.kh, s.vh, s.ring ? SKO_R : SKO_G};
            if (tps) {   // [ink-tp-dec1] the rank's heads
                qr.a.q0 = sh.q0;
                qr.a.nq = sh.nq();
                qr.a.kv0 = sh.kv0;
                qr.a.nkv = sh.nkv();
            }
            if (qr.a.nq + qr.a.nkv) {
                const dim3 gr(qr.a.nq + 2 * qr.a.nkv, vR);
                if (s.scb) kv_dispatch(kf, [&](auto F) {   // [ink-kv-bits]
                    using FT = decltype(F);
                    if constexpr (FT::PACKED) k_qkv1R_f<FT><<<gr, 128, 0, st>>>(qr, s.Sc);
                });
                else k_qkv1R<<<gr, 128, 0, st>>>(qr);
            }
        }
        else if (T == 1) {
            A_qkv1 q1{P, y.NP, y.offK, y.offV, y.full, y.qs, y.rs, y.kw, y.vw, s.kst, s.vst, s.K, s.V, s.cap, s.ring, dpos, Qf, Rf, Sf};
            if (tps) {   // [ink-tp-dec1] the rank's q heads and K / V heads
                q1.q0 = sh.q0;
                q1.nq = sh.nq();
                q1.kv0 = sh.kv0;
                q1.nkv = sh.nkv();
            }
            if (q1.nq + q1.nkv) {
                if (s.scb) kv_dispatch(kf, [&](auto F) {
                    using FT = decltype(F);
                    if constexpr (FT::PACKED) k_qkv1_f<FT><<<dim3(q1.nq + 2 * q1.nkv), 128, 0, st>>>(q1, s.Sc);
                });
                else go(k_qkv1, 0, dim3(q1.nq + 2 * q1.nkv), 128, q1);
            }
        }
        else {
            if (!pqfuse(y, T) && (tps ? sh.nq() : NQ))   // [ink-pf-qfuse]; [ink-tp-pf] the rank's q heads
                (s.scb ? k_qpost_rot : k_qpost)<<<dim3(T, tps ? sh.nq() : NQ), 128, 0, st>>>(P, pcP(T, y) ? y.NPr : y.NP, y.qs, y.rs, y.full, dpos, Qf, Rf, Sf, tps ? sh.q0 : 0,
                                                                   pcP(T, y) ? y.dq : 0, pcP(T, y) ? y.dr : 0, pcP(T, y) ? y.ds : 0);
            if (!kv_skip) kv_rows(y, s, T);
        }
        if (vR && tps && !sh.nkv()) {   // [ink-tp-dec1] a rank without attention heads
        } else if (vR) {   // per-row split counts = the one-step counts at each row's position; rows of one step may use both
            // forms (one launch each, the other form's rows exit at once): a row's form depends on its position only
            bool anyTb = false, allTb = true;
            for (int j = 0; j < vR; j++) {
                const bool t = tbOn(rpos_h[j], !y.full);
                anyTb |= t;
                allTb &= t;
            }
            if (!allTb) {   // the per-row k_attn_tc form (relative chunks)
                A_attn_tc at{Qf, Rf, y.proj, s.K, s.V, s.cap, s.ring, !y.full, DRT, PM, PL, PA, ACNT + NQ, Sf, P, AO, nullptr, ab != 22};
                at.sko = s.ring ? SKO_R : SKO_G;
                at.ldp = y.NP;
                int nsx = 1;
                for (int j = 0; j < vR; j++) {
                    at.nsv[j] = tbOn(rpos_h[j], !y.full) ? -1 : splits1(rpos_h[j], !y.full);
                    nsx = std::max(nsx, at.nsv[j]);
                }
                at.projT = y.projT;
                at.kv0 = kv0A();   // [ink-tp-dec1]
                ICHECK(!tps || ab != 81, "TP: attention A/B 81");
                go(ab == 81 ? k_attn_tc<true> : k_attn_tc3, 0, dim3(nkvA(), nsx, vR), 128, at);   // [ink-attn-occ3] (A/B 81: old form)
            }
            if (anyTb) {   // [ink-attn-tb] the rows' 3 q heads in shared m16 tiles (one sequence, one chunk grid), else a block row per token
                A_attn_tb at{Qf, Rf, y.proj, s.K, s.V, s.cap, s.ring, !y.full, DRT, PM, PL, PA, ACNT + NQ, Sf, P, AO, y.NP, vR, 5, 0, {}};
                at.sko = s.ring ? SKO_R : SKO_G;
                at.kv0 = kv0A();   // [ink-tp-dec1]
                ICHECK(!tps || ab != 125, "TP: attention A/B 125");
                bool same = true;
                int nsx = 1;
                for (int j = 0; j < vR; j++) {
                    const bool t = tbOn(rpos_h[j], !y.full);
                    at.Cv[j] = t ? tbC(rpos_h[j], !y.full) : 0;
                    same &= at.Cv[j] == at.Cv[0];
                    if (t) nsx = std::max(nsx, splits1(rpos_h[j], !y.full));
                }
                at.C = at.Cv[0];
                if (ab == 125) {   // A/B 125: the old k_attn_tb (shared tile only for one segment)
                    // shared tile from 2 rows of ONE sequence ([ink-attn-tb-r4] runs only at depth: k2 per-token blocks read K / V twice)
                    if (!same || vR == 1 || nseg_h > 1 || !allTb) at.tpt = 1;
                    go(at.tpt == 1 ? k_attn_tb<true> : k_attn_tb<false>, 0, dim3(NKV, 2 * nsx + 3, (vR + at.tpt - 1) / at.tpt), 128, at);
                } else {   // [ink-b-attn-tb] k_attn_tb3: tiles = runs of <= 5 rows of one segment with the same chunk keys
                    // [ink-audit-rowgraph] chunk keys + tiles of this step are data in the row table (tb_prep, copied with
                    // DRT); the launch shape (grid, form) is the graph key's
                    const TbShape& S = tbs[y.full ? 1 : 0];
                    at.projT = y.projT;
                    at.tbo = RT_TB + 4 * MROW * (y.full ? 1 : 0);
                    const int ny = S.ny;
                    if (s.scb) tb3_packed(at, s, dim3(nkvA(), ny, S.one ? vR : S.nz), S.one);   // [ink-kv-bits]
                    else if (S.one) go(ny <= 128 && ab != 129 ? k_attn_tb3<true, 4> : k_attn_tb3<true>, 0, dim3(nkvA(), ny, vR), 128, at);   // A/B 129: 9-lane merge
                    else go(ny <= 128 && ab != 129 ? k_attn_tb3<false, 4> : k_attn_tb3<false>, 0, dim3(nkvA(), ny, S.nz), 128, at);
                }
            }
        } else {
            const int ns = attn_splits(T, !y.full);
            ICHECK(!s.scb || T == 1 || (pfx && pfat), "packed K / V rows need the tensor-core prefill attention");   // [ink-kv-bits] (kv_form_init)
            ICHECK(!tps || ((T == 1 || pfx) && (ab == 0 || ab == 80)), "TP: attention form (T %d, A/B %d)", T, ab);
            if (tps && !sh.nkv()) {   // [ink-tp-dec1] a rank without attention heads
            } else if (T == 1 && ab != 15 && ab != 1 && tbOn(pos, !y.full)) {   // [ink-attn-tb] (A/B 80 / short: k_attn_tc below)
                A_attn_tb at{Qf, Rf, y.proj, s.K, s.V, s.cap, s.ring, !y.full, dpos, PM, PL, PA, ACNT + NQ, Sf, P, AO, y.NP, 1, 1, tbC(pos, !y.full), {}};
                at.Cv[0] = at.C;
                at.projT = y.projT;
                at.kv0 = kv0A();   // [ink-tp-dec1]
                if (ab == 125) go(k_attn_tb<true>, 0, dim3(NKV, 2 * splits1(pos, !y.full) + 3, 1), 128, at);   // A/B 125: old kernel
                else {
                    const int ny = tbY(splits1(pos, !y.full), at.C, !y.full);
                    if (s.scb) tb3_packed(at, s, dim3(nkvA(), ny, 1), true);
                    else go(ny <= 128 && ab != 129 ? k_attn_tb3<true, 4> : k_attn_tb3<true>, 0, dim3(nkvA(), ny, 1), 128, at);
                }
            } else if (T == 1 && ab != 15 && ab != 1) {   // tensor-core decode attention (A/B 15: the CUDA-core kernel)
                A_attn_tc at{Qf, Rf, y.proj, s.K, s.V, s.cap, s.ring, !y.full, dpos, PM, PL, PA, ACNT + NQ, Sf, P, AO, nullptr, ab != 22, 0, {}, y.projT};
                at.kv0 = kv0A();   // [ink-tp-dec1]
                go(ab == 18 ? k_attn_tc<false> : ab == 21 ? k_attn_tc<false, true> : ab == 81 ? k_attn_tc<true> : k_attn_tc3, 0,   // FP16 P (set-2 decode KL 0.00461 vs BF16 0.00497); 18 = BF16 P
                   dim3(nkvA(), ns), 128, at);
            }
            else if (T == 1 && ab != 1)   // merge in the last split block
                go(k_attn_part, 0, dim3(dim3(T, NQ, ns)), 128,
                   A_attn_part{Qf, Rf, y.proj, s.K, s.V, s.cap, s.ring, !y.full, dpos, PM, PL, PA, ACNT, Sf, P, y.NP, AO, ab != 14});
            else if (T > 1 && pfx && pfat) pf_attn(y, s, l, T);   // prefill: tensor-core flash attention ([ink-pf-attn])
            else {
                go(k_attn_part, 0, dim3(dim3(T, NQ, ns)), 128, A_attn_part{Qf, Rf, y.proj, s.K, s.V, s.cap, s.ring, !y.full, dpos, PM, PL, PA});
                go(k_attn_comb, 0, dim3(dim3(T, NQ)), 128, A_attn_comb{PM, PL, PA, ns, Sf, P, y.NP, AO});
            }
            if (T == 1 && cmp_on && !capturing) {   // precision check: each tensor-core form vs the CUDA-core kernel (fp32 Q, P)
                static float* buf = nullptr;
                static bf16* aob = nullptr;
                if (!buf) {
                    CU(cudaMalloc(&buf, 7 * QD * 4));
                    CU(cudaMalloc(&aob, QD * 2));
                }
                go(k_attn_part, 0, dim3(dim3(T, NQ, ns)), 128,
                   A_attn_part{Qf, Rf, y.proj, s.K, s.V, s.cap, s.ring, !y.full, dpos, PM, PL, PA, ACNT, Sf, P, y.NP, aob, 1, buf});
                const A_attn_tc at{Qf, Rf, y.proj, s.K, s.V, s.cap, s.ring, !y.full, dpos, PM, PL, PA, ACNT + NQ, Sf, P, aob, nullptr};
                A_attn_tc a1 = at, a2 = at, a3 = at;
                a1.AOf = buf + QD;
                a2.AOf = buf + 2 * QD;
                a3.AOf = buf + 3 * QD;
                go(k_attn_tc<false>, 0, dim3(NKV, ns), 128, a1);
                go(k_attn_tc<true>, 0, dim3(NKV, ns), 128, a2);
                go(k_attn_tc<false, true>, 0, dim3(NKV, ns), 128, a3);
                {   // [ink-attn-occ3] bitwise: k_attn_tc3 == k_attn_tc<true>
                    A_attn_tc a4 = at;
                    a4.projT = y.projT;
                    a4.AOf = buf + 5 * QD;
                    go(k_attn_tc3, 0, dim3(NKV, ns), 128, a4);
                    std::vector<float> h2(2 * QD);
                    CU(cudaMemcpyAsync(h2.data(), buf + 2 * QD, QD * 4, cudaMemcpyDeviceToHost, st));
                    CU(cudaMemcpyAsync(h2.data() + QD, buf + 5 * QD, QD * 4, cudaMemcpyDeviceToHost, st));
                    CU(cudaStreamSynchronize(st));
                    cmp3_n += QD;
                    for (int i = 0; i < QD; i++) cmp3_bad += memcmp(&h2[i], &h2[QD + i], 4) != 0;
                }
                {   // [ink-attn-tb] the shared-row form at this position (any depth), plain step; local layers too ([ink-b-attn-tb])
                    const bool lo_ = !y.full;
                    A_attn_tb tb{Qf, Rf, y.proj, s.K, s.V, s.cap, s.ring, lo_, dpos, PM, PL, PA, ACNT + NQ, Sf, P, aob, y.NP, 1, 1, tbC(pos, lo_), {}};
                    tb.Cv[0] = tb.C;
                    tb.AOf = buf + 4 * QD;
                    go(k_attn_tb<true>, 0, dim3(NKV, 2 * splits1(pos, lo_) + 3, 1), 128, tb);
                    A_attn_tb t3 = tb;   // [ink-b-attn-tb] bitwise: k_attn_tb3 == k_attn_tb
                    t3.projT = y.projT;
                    t3.AOf = buf + 6 * QD;
                    go(k_attn_tb3<true>, 0, dim3(NKV, 2 * splits1(pos, lo_) + 3, 1), 128, t3);
                    std::vector<float> h3(2 * QD);
                    CU(cudaMemcpyAsync(h3.data(), buf + 4 * QD, QD * 4, cudaMemcpyDeviceToHost, st));
                    CU(cudaMemcpyAsync(h3.data() + QD, buf + 6 * QD, QD * 4, cudaMemcpyDeviceToHost, st));
                    CU(cudaStreamSynchronize(st));
                    cmptb3_n += QD;
                    for (int i = 0; i < QD; i++) cmptb3_bad += memcmp(&h3[i], &h3[QD + i], 4) != 0;
                }
                std::vector<float> hb(5 * QD);
                CU(cudaMemcpyAsync(hb.data(), buf, hb.size() * 4, cudaMemcpyDeviceToHost, st));
                CU(cudaStreamSynchronize(st));
                for (int v = 0; v < 3; v++)
                    for (int i = 0; i < QD; i++) {
                        const double d = hb[(v + 1) * QD + i] - hb[i];
                        cmp_err[v] += d * d;
                        if (v == 0) cmp_ref += (double)hb[i] * hb[i];
                    }
                for (int v = 0; v < 2; v++) {
                        const float* x = hb.data() + (v == 0 ? 2 : 4) * QD;
                        double e2 = 0, r2 = 0, md = 0, mr = 0;
                        for (int i = 0; i < QD; i++) {
                            const double d = (double)x[i] - hb[i];
                            e2 += d * d;
                            r2 += (double)hb[i] * hb[i];
                            md = std::max(md, fabs(d));
                            mr = std::max(mr, (double)fabsf(hb[i]));
                        }
                        cmp_g[v + 2 * !y.full].push_back(sqrt(e2 / std::max(r2, 1e-30)));
                        cmp_gm[v + 2 * !y.full].push_back(md / std::max(mr, 1e-30));
                    }
            }
        }
        }   // SP_ATT (the wo partial of a TP prefill below)
        const int nb = (T * H + 255) / 256;
        // output projection, post-attention conv, residual
        if (vR && tps) {   // [ink-tp-dec1] row partials -> sum -> the verify conv chain (k_g12tc MODE 2 epilogue) after it
            const TpCol pc = tp_col_args(2 * app(l, p), 0, vR, ATT, s.ast, y.aw, bnd ? nullptr : hin, Rr, s.ah);   // [ink-vp-cpush]
            if (sh.ce > sh.cb && pc.np) {
                G12Args ga = y.wo8.sm ? y.wo8 : y.woR;   // [ink-n4-int8]
                ga.a.x0 = ga.a.x1 = ga.a.x2 = AO;
                ga.a.N = H;
                ga.a.y = WOP;
                (ga.i8 ? k_g12tcR<1, true> : k_g12tcR<1>)<<<H / 16, 256, 0, st>>>(A_g12tcR{ga, vR, QD, H, sh.cb, sh.ce - sh.cb, sh.q0 * HD, sh.q1 * HD, {}, pc});
                tpc_check(vR, ATT, s.ast, y.aw, bnd ? nullptr : hin, Rr, s.ah);
            } else if (sh.ce > sh.cb) {
                G12Args ga = y.wo8.sm ? y.wo8 : y.woR;   // [ink-n4-int8]
                ga.a.x0 = ga.a.x1 = ga.a.x2 = AO;
                ga.a.N = H;
                ga.a.y = WOP;
                // [ink-tcr-dec1] review4 M2: NTG 4 spills here (128 regs, stack 24) but measures faster than NTG 2 (TP2 24 rows
                // 25.59 vs 25.80 ms, 3 pairs); INK_NTGW = tiles per decode of the wo forms (1 / 2 / 4)
                static const int ntgR = getenv("INK_NTGW") ? atoi(getenv("INK_NTGW")) : 4;
                if (vR > 8 && ntgR == 2) (ga.i8 ? k_g12tcR<2, true> : k_g12tcR<2>)<<<H / 16, 256, 0, st>>>(A_g12tcR{ga, vR, QD, H, sh.cb, sh.ce - sh.cb, sh.q0 * HD, sh.q1 * HD});
                else if (vR > 8 && ntgR == 4) (ga.i8 ? k_g12tcR<4, true> : k_g12tcR<4>)<<<H / 16, 256, 0, st>>>(A_g12tcR{ga, vR, QD, H, sh.cb, sh.ce - sh.cb, sh.q0 * HD, sh.q1 * HD});
                else (ga.i8 ? k_g12tcR<1, true> : k_g12tcR<1>)<<<H / 16, 256, 0, st>>>(A_g12tcR{ga, vR, QD, H, sh.cb, sh.ce - sh.cb, sh.q0 * HD, sh.q1 * HD});
            }
            if (!pc.np && !tp_arC(2 * app(l, p), WOP, vR, ATT, s.ast, y.aw, bnd ? nullptr : hin, Rr, s.ah)) {
                tp_ar(2 * app(l, p), WOP, vR, 0, ATT);
                k_tpchain<<<dim3((H + 255) / 256, convseg ? nseg_h : 1), 256, 0, st>>>(ATT, vR, s.ast, y.aw, bnd ? nullptr : hin, Rr, s.ah, DRT);
            }
        } else if (vR) {
            G12Args ga = y.wo8.sm ? y.wo8 : y.wo12;   // [ink-1c8]
            GemvArgs& g = ga.a;
            g.x0 = g.x1 = g.x2 = AO;
            g.N = H;
            g.r1 = g.r2 = H;
            g.y = Rr;
            g.cst = s.ast;
            g.cw = y.aw;
            g.add = bnd ? nullptr : hin;
            wo_gemv1(ga, vR, s.ah, DRT, st);
        } else if (T == 1 && tps) {   // [ink-tp-dec1] the rank's columns -> partial rows; the sum, conv and residual after it
            if (sh.ce > sh.cb) {
                G12Args ga = y.wo8.sm ? y.wo8 : y.woR;   // [ink-n4-int8]
                ga.a.x0 = ga.a.x1 = ga.a.x2 = AO;
                ga.a.N = H;
                ga.a.y = WOP;
                (ga.i8 ? k_g12tcR<1, true> : k_g12tcR<1>)<<<H / 16, 256, 0, st>>>(A_g12tcR{ga, 1, QD, H, sh.cb, sh.ce - sh.cb, sh.q0 * HD, sh.q1 * HD, tp_push_args(2 * app(l, p), 0, Rr, s.ast, y.aw, bnd ? nullptr : hin)});
            }
            tp_ar1(2 * app(l, p), 0, WOP, Rr, s.ast, y.aw, bnd ? nullptr : hin);
        } else if (T == 1) {
            G12Args ga = y.wo8.sm ? y.wo8 : y.wo12;   // [ink-1c8]
            GemvArgs& g = ga.a;
            g.W = y.Wo;
            g.x0 = g.x1 = g.x2 = AO;
            g.N = H;
            g.r1 = g.r2 = H;
            g.y = Rr;
            g.cst = s.ast;
            g.cw = y.aw;
            g.add = bnd ? nullptr : hin;
            wo_gemv1(ga, 0, nullptr, nullptr, st);
        } else if (tps) {   // [ink-tp-pf] the rank's wo columns -> partial rows -> sum over the ranks -> conv + residual
            const int c0 = sh.cb * 256, c1 = sh.ce * 256;
            if (spm & SP_ATT) {
                if (c1 > c0 && (c0 < sh.q0 * HD || c1 > sh.q1 * HD)) k_tpzcols<<<T, 256, 0, st>>>(AO, QD, T, c0, c1, sh.q0 * HD, sh.q1 * HD);
                const bf16* WoB = c1 > c0 ? (y.woB ? y.woB : dec16(y.wo8, c1 - c0, nullptr)) : nullptr;   // [ink-pf8-wob]
                auto worows = [&](int r0, int r1) {
                    if (r1 <= r0) return;
                    if (c1 > c0) gemm2(WoB, H, c1 - c0, c1 - c0, AO + (size_t)r0 * QD + c0, QD, r1 - r0, tpP + (size_t)r0 * H, H);
                    else CU(cudaMemsetAsync(tpP + (size_t)r0 * H, 0, (size_t)(r1 - r0) * H * 4, st));
                };
                if (sp) {   // [ink-tp-sp] the rows the peers need, send, then the private rows
                    int p0, p1;
                    sp_priv(T, &p0, &p1);
                    worows(0, p0);
                    worows(p1, T);
                    tp_rs_send(T);
                    worows(p0, p1);
                } else
                    worows(0, T);
            }
            if (!sp) {
                tp_arP(T, ATT);
                k_conv<<<nb, 256, 0, st>>>(ATT, T, H, s.ast, y.aw, bnd ? nullptr : hin, Rr);
                k_cstate<<<(H + 255) / 256, 256, 0, st>>>(ATT, H, T, H, s.ast);
            } else if (spm & SP_C1)   // [ink-tp-sp] the rank's rows; history = the halo rows above them (or the state)
                k_conv<<<nb, 256, 0, st>>>(ATT, T, H, sp_h0 ? s.ast : ATT - 3 * H, y.aw, bnd ? nullptr : hin, Rr);
        } else {
            gemm(dec16(pf_src(y.wo8, y.wo12), QD, y.Wo), H, QD, AO, T, ATT, H);
            k_conv<<<nb, 256, 0, st>>>(ATT, T, H, s.ast, y.aw, bnd ? nullptr : hin, Rr);
            k_cstate<<<(H + 255) / 256, 256, 0, st>>>(ATT, H, T, H, s.ast);
        }
        // [ink-steer] the attention write (Rr = (boundary ? 0 : hin) + o) before the MLP input reads Rr (sequence-parallel
        // stages: where this rank's rows were written, SP_C1)
        if (stv && (!sp || (spm & SP_C1))) steer_go(Rr, bnd ? nullptr : hin, T, visit(l, p), 0);
        // MLP input -> (message gate) -> norm -> fp32 XMF + router scores SC (folded into the residual kernel)
        if (spm & SP_MIN) {
            bool mgor = false;   // [ink-audit-mgor] the router ran in the gate-out kernels
            BresArgs a{};
            for (auto b : bs) a.s[a.ns++] = b;
            if (bnd) a.s[a.ns++] = hin;
            a.s[a.ns++] = Rr;
            a.nq = 1;
            a.q[0] = y.mq;
            if (msg) {
                a.out[0] = MI;
                const bool zf = dec && ab != 13;
                if (zf) {
                    a.zg = 1;
                    a.mni = MN + (size_t)(l - LOOP0) * T * 4;
                    a.mgi[0] = 3;
                    a.mm[0] = msg[3];
                    a.gdn[0] = y.gd[3];
                    a.z = ZB;
                    if (bres2(T)) {
                        a.zx = XZ;
                        bres_go(dim3(T, 1), a);
                        bresZ_go(a, T, 8);
                    } else
                        bres_go(dim3(T, 8), a);
                } else
                    bres_go(T, a);
                MgArgs g{};
                g.h[0] = MI;
                g.m[0] = msg[3];
                g.down[0] = y.gd[3];
                g.f[0] = y.gf[3];
                g.g[0] = y.gg[3];
                g.out[0] = MIG;
                // [ink-audit-mgor] decode / row steps: norm + router + top-8 from the gate-out kernel's blocks
                static const bool nomgor = getenv("INK_NOMGOR") != nullptr;
                RouteF rf{};
                if (zf && dec && ab != 10 && !nomgor) {
                    rf = RouteF{y.Wr, y.nm, y.rb, RFP, RFS, RCNT, MIG, XMF, SC, IDS, WTS};
                    mgor = true;
                }
                if (T > 1 && !vR && pfx && pfmg) pf_mg(g, 1, T);   // prefill: tensor-core message gates ([ink-pf-mg])
                else {
                    if (!zf) go(k_mgz, 0, dim3(dim3(GR / 8, T, 1)), 256, A_mgz{g, ZB});
                    if (dec && T > 1 && ab != 130) {
                        k_mgoT<4><<<dim3(H / 256, (T + 3) / 4, 1), 256, 0, st>>>(A_mgo{g, ZB}, T);
                        if (rf.Wr) k_rpart<<<dim3(RF_NB, T), 256, 0, st>>>(rf);
                    } else go(k_mgo, 0, dim3(dim3(H / 256, T, 1)), 256, A_mgo{g, ZB, rf});
                }
                a = BresArgs{};
                a.s[0] = MIG;
                a.ns = 1;
                a.ident = 1;
            }
            if (!mgor) {
            a.nw[0] = y.nm;
            a.normf = 1;
            a.out[0] = XMF;
            a.Wr = y.Wr;
            a.sc = SC;
            if (dec && ab != 10) {
                a.rids = IDS;
                a.rwts = WTS;
                a.rbias = y.rb;
                a.rcnt = RCNT;
            }
            if (vR && vR >= rpw_min) a.rpw = 2;   // review r5 L6: verify rows only
            if (T > 1 && !vR && pfx) {   // prefill: residual + norm once per row, router scores on tensor cores ([ink-pf-router])
                a.Wr = nullptr;
                bres_go(T, a);
                pf::k_prouter<pf::PR_NEB><<<dim3((T + 16 * pf::PR_W - 1) / (16 * pf::PR_W), NE / pf::PR_NEB), 32 * pf::PR_W, 0, st>>>(XMF, y.Wr, T, SC, (pfuse && !getenv("INK_NOF2H")) ? pX16 : nullptr);
            } else if (bres2(T)) {   // [ink-b-bres2] phase A (norm -> XMF), phase B router dots + top-8 per token tile
                BresArgs b = a;
                b.Wr = nullptr;
                b.rids = nullptr;
                bres_go(dim3(T, 1), b);
                if (ab == 133 || !a.rids)   // A/B 133: top-8 in the last block of a token tile
                    k_bresR<<<dim3((T + bres2_ttr - 1) / bres2_ttr, NE / 8), 256, 0, st>>>(A_bres{a}, XMF, T, bres2_ttr);
                else {
                    BresArgs c = a;
                    c.rids = nullptr;
                    if (ab == 134) k_bresR<<<dim3((T + bres2_ttr - 1) / bres2_ttr, NE / 8), 256, 0, st>>>(A_bres{c}, XMF, T, bres2_ttr);
                    else if (bres2_ttr == 2) k_bresR4<2><<<dim3((T + 1) / 2, NE / 8), 256, 2 * H * 4, st>>>(A_bres{c}, XMF, T);
                    else k_bresR4<4><<<dim3((T + 3) / 4, NE / 8), 256, 4 * H * 4, st>>>(A_bres{c}, XMF, T);
                    k_topkR<<<T, 256, 0, st>>>(a.sc, a.rbias, a.rids, a.rwts);
                }
            } else
                bres_go(dim3(T, NE / RPB / (a.rpw == 2 ? 2 : 1)), a);
            }   // !mgor
        }
        float* cst = (T == 1 && !vR) ? s.mst : nullptr;
        float* mo = (T == 1 && !vR) ? hout : MO;
        // [ink-tp-tcx] row steps from tcx_min rows: 0 = today's kernels, 1 = TC gate / up (fp32 act for today's down),
        // 2 = TC gate / up + TC down (act planes; per-entry partials + k_dsum)
        int tcx = (tcx_min > 0 && vR >= tcx_min && dec && ab != 10 && (tcx_parts & (y.fmt ? 4 : 1))) ? ((tcx_parts & (y.fmt ? 8 : 2)) ? 2 : 1) : 0;
        auto tcx_gu = [&](int ia, int ldi) {
            k_order<<<1, 256, 0, st>>>(IDS, T * TOPK, 8, ORD8);
            k_tcx_xs<<<T, 256, 0, st>>>(XMF, TXH, TXL, TPX);
            const A_tcx a{y.c13, y.s13, y.m13, y.f13, y.f2, IDS, ORD8, WTS, TXH, TXL, TPX, tcx == 2 ? TAH : nullptr,
                          tcx == 2 ? TAL : nullptr, tcx == 2 ? nullptr : ACT, ia, ldi};
            const dim3 gr(T * TOPK, 2 * ldi / 64);
            if (y.fmt) k_tcx<1, 0, 4, 4, 1><<<gr, 128, 0, st>>>(a);
            else if (tcx_v == 1) k_tcx<0, 0, 4, 3, 3><<<gr, 128, 0, st>>>(a);
            else if (tcx_v == 2) k_tcx<0, 0, 4, 3, 2, 3><<<gr, 128, 0, st>>>(a);
            else if (tcx_v == 3) k_tcx<0, 0, 4, 4, 1><<<gr, 128, 0, st>>>(a);
            else if (tcx_v == 4) k_tcx<0, 0, 4, 6, 1><<<gr, 128, 0, st>>>(a);
            else if (tcx_v == 5) k_tcx<0, 0, 8, 4, 1><<<dim3(T * TOPK, 2 * ldi / 128), 256, 0, st>>>(a);
            else k_tcx<0, 0, 4, 4, 2><<<gr, 128, 0, st>>>(a);
        };
        auto tcx_dn = [&](int ia, int ldi, float* out) {
            const A_tcx a{y.c2, y.s2, y.m2, y.f13, y.f2, IDS, ORD8, WTS, TAH, TAL, nullptr, nullptr, nullptr, DPART, ia, ldi};
            const dim3 gr(T * TOPK, H / 64);
            if (y.fmt) k_tcx<1, 1, 4, 4, 1><<<gr, 128, 0, st>>>(a);
            else if (tcx_dv == 1) k_tcx<0, 1, 4, 3, 1><<<gr, 128, 0, st>>>(a);
            else if (tcx_dv == 2) k_tcx<0, 1, 2, 4, 1><<<dim3(T * TOPK, H / 32), 64, 0, st>>>(a);
            else if (tcx_dv == 3) k_tcx<0, 1, 8, 4, 1><<<dim3(T * TOPK, H / 128), 256, 0, st>>>(a);
            else k_tcx<0, 1, 4, 4, 1><<<gr, 128, 0, st>>>(a);
            k_dsum<<<dim3(H / 256, T), 256, 0, st>>>(DPART, out);
        };
        if (tps && T > 1 && !vR && pfx) {   // [ink-tp-pf] grouped expert GEMM on the rank's columns, slots combined, sum over ranks
            if (sp && (spm & SP_MIN)) pf_moe(y, T, 1);   // [ink-tp-sp] top-8 of the rank's rows (gathered after this stage)
            if (spm & SP_MOE) {
                if (sh.nu()) pf_moe(y, T, sp ? 2 : 3);
                auto mrows = [&](int r0, int r1) {
                    if (r1 <= r0) return;
                    if (sh.nu()) pf::k_pcomb<<<((r1 - r0) * (H / 4) + 255) / 256, 256, 0, st>>>(pY + (size_t)r0 * TOPK * H, r1 - r0, tpP + (size_t)r0 * H);
                    else CU(cudaMemsetAsync(tpP + (size_t)r0 * H, 0, (size_t)(r1 - r0) * H * 4, st));
                };
                if (sp) {   // [ink-tp-sp] as the wo partial
                    int p0, p1;
                    sp_priv(T, &p0, &p1);
                    mrows(0, p0);
                    mrows(p1, T);
                    tp_rs_send(T);
                    mrows(p0, p1);
                } else
                    mrows(0, T);
            }
            if (!sp) tp_arP(T, MO);
        } else if (tps) {   // [ink-tp-dec1] the rank's intermediate units -> partial rows (unscaled sums x 16384 / 256: exact)
            ICHECK((T == 1 || vR) && dec && ab != 10 && ab != 34 && ab != 82 && ab != 121 && ab != 91 && ab != 120, "TP: MoE form");
            const int nu = sh.nu(), nch = nu * TP_UNIT / (8 * GP);
            // [ink-tp-tcx] INK_TCX_CHK=1 (with INK_NOGRAPH=1): today's kernels first (reference partial rows), then the TC form
            const bool tchk = tcx && tcx_chk && !capturing && vR;
            bool dnC = false;   // [ink-vp-cpush]
            const int tcx_real = tcx;
            std::vector<float> tref;
            for (int pass = tchk ? 0 : 1; pass < 2; pass++) {
            tcx = pass ? tcx_real : 0;
            if (nu && y.fmt == 0) {
                A_gu4 g{y.c13, y.s13, y.f13, y.f2, XMF, nullptr, y.rb, IDS, WTS, ACT, vR ? 1 : 0};
                g.ia = sh.ua * TP_UNIT;
                g.ldi = nu * TP_UNIT;
                A_dn4 dn{y.c2, y.s2, ACT, IDS, MOP, nullptr, y.mw, Rr, vR ? 1 : 0};
                dn.ua = sh.ua;
                dn.nu = nu;
                if (!vR) {
                    go(k_gu4mb<2>, 0, dim3(nch, TOPK, T), 256, g);
                    dn.pp = tp_push_args(2 * app(l, p) + 1, 1, hout, s.mst, y.mw, Rr);   // [ink-tpf-ppush]
                    if (dn.pp.np) k_dn4p<2, 2, true><<<H / 32, 512, 0, st>>>(dn);
                    else k_dn4p<2, 2><<<H / 32, 512, 0, st>>>(dn);
                } else {   // the one-card row forms (same choices by row count), on the rank's units
                    bool ord_done = false;
                    if (tcx) tcx_gu(g.ia, g.ldi);   // [ink-tp-tcx]
                    else if (vR >= gu4p_min && vR * TOPK <= 64) go(k_gu4p, 0, dim3(T, TOPK, nch), 256, g);
                    else if (vR * TOPK > 64) {
                        k_order<<<1, 256, 0, st>>>(IDS, T * TOPK, 4, ORD);
                        ord_done = true;
                        k_gu4o<<<dim3(T * TOPK, nch), 256, 0, st>>>(g, ORD);
                    } else go(k_gu4mb<2>, 0, dim3(T, TOPK, nch), 256, g);
                    if (tcx == 2) tcx_dn(g.ia, g.ldi, MOP);
                    else {
                        if (!ord_done) k_order<<<1, 256, 0, st>>>(IDS, T * TOPK, 4, ORD);
                        k_dn4o<4, 2><<<dim3(T * TOPK, H / 128), 256, 0, st>>>(dn, ORD, DPART);
                        const TpCol pc = pass && !tchk ? tp_col_args(2 * app(l, p) + 1, 1, vR, MO, s.mst, y.mw, Rr, hout, s.mh) : TpCol{};
                        if (pc.np) {   // [ink-vp-cpush] slot sum + all-reduce + conv chain
                            k_dsumC<<<H / 64, 64, 0, st>>>(DPART, pc);
                            tpc_check(vR, MO, s.mst, y.mw, Rr, hout, s.mh);
                            dnC = true;
                        } else k_dsum<<<dim3(H / 256, T), 256, 0, st>>>(DPART, MOP);
                    }
                }
            } else if (nu) {
                A_gu8 g{y.c13, y.s13, XMF, nullptr, y.rb, IDS, WTS, ACT, vR ? 1 : 0};
                g.ia = sh.ua * TP_UNIT;
                g.ldi = nu * TP_UNIT;
                if (tcx) tcx_gu(g.ia, g.ldi);   // [ink-tp-tcx]
                else if (vR && x8sh_min >= 0 && T * TOPK > x8sh_min) {   // [ink-tp-x8sh] CW columns per warp, decode shared by an expert's users (bitwise)
                    k_order<<<1, 256, 0, st>>>(IDS, T * TOPK, 4, ORD);
                    k_gu8s<X8CW><<<dim3(T * TOPK, nu * TP_UNIT / (8 * X8CW)), 256, 0, st>>>(g, ORD);
                } else go(k_gu8, 0, vR ? dim3(T, TOPK, nu * TP_UNIT / 8) : dim3(nu * TP_UNIT / 8, TOPK, T), 256, g);
                A_dn8 dn{y.c2, y.s2, ACT, IDS, MOP, nullptr, y.mw, Rr, vR ? 1 : 0};
                dn.ua = sh.ua;
                dn.nu = nu;
                if (!vR) dn.pp = tp_push_args(2 * app(l, p) + 1, 1, hout, s.mst, y.mw, Rr);   // [ink-tpf-ppush]
                if (dn.pp.np) go(k_dn8pp, 0, dim3(H / 8, T), 256, dn);
                else if (tcx == 2) tcx_dn(g.ia, g.ldi, MOP);   // [ink-tp-tcx]
                else if (vR && x8sh_min >= 0) k_dn8r<X8RW><<<dim3(T, H / (8 * X8RW)), 256, 0, st>>>(dn);   // [ink-tp-x8sh]
                else go(k_dn8, 0, vR ? dim3(T, H / 8) : dim3(H / 8, T), 256, dn);
            }
            if (tchk && nu) {
                std::vector<float> v((size_t)T * H);
                CU(cudaMemcpyAsync(v.data(), MOP, v.size() * 4, cudaMemcpyDeviceToHost, st));
                CU(cudaStreamSynchronize(st));
                if (!pass) tref = v;
                else {
                    double e2 = 0, r2 = 0, mx = 0, mr = 0;
                    for (size_t i = 0; i < v.size(); i++) {
                        const double d = (double)v[i] - tref[i];
                        e2 += d * d;
                        r2 += (double)tref[i] * tref[i];
                        mx = std::max(mx, fabs(d));
                        mr = std::max(mr, (double)fabs(tref[i]));
                    }
                    auto& c = tcx_cs[y.fmt != 0];
                    c[0] += e2; c[1] += r2; c[2] = std::max(c[2], mx / std::max(mr, 1e-30)); c[3] += 1;
                    if ((long long)c[3] % 100 == 1)
                        fprintf(stderr, "[tcx-chk] %s rank %d rows %d apps %.0f: rel L2 %.3e (this %.3e), max |d| / max |ref| %.3e\n", y.fmt ? "MXFP8" : "NVFP4",
                                sh.rank, T, c[3], sqrt(c[0] / c[1]), sqrt(e2 / std::max(r2, 1e-300)), c[2]);
                }
            }
            }   // pass
            if (dnC) moC = true;   // [ink-vp-cpush] the producer did the sum + chain
            else if (vR) {
                if (tp_arC(2 * app(l, p) + 1, MOP, vR, MO, s.mst, y.mw, Rr, hout, s.mh)) moC = true;   // [ink-tp-tpcc]
                else tp_ar(2 * app(l, p) + 1, MOP, vR, 0, MO);   // then k_convR below (MO -> hout)
            }
            else tp_ar1(2 * app(l, p) + 1, 1, MOP, hout, s.mst, y.mw, Rr);
        } else if (T > 1 && !vR && pfx) pf_moe(y, T);   // prefill: grouped expert GEMM ([ink-pf-xg])
        else if (y.fmt == 0) {
            bool ord_done = false;
            {
                const A_gu4 g{y.c13, y.s13, y.f13, y.f2, XMF, (dec && ab != 10) ? nullptr : SC, y.rb, IDS, WTS, ACT, vR ? 1 : 0};
                if (tcx) tcx_gu(0, I);   // [ink-tp-tcx]
                else if (vR && ab == 34) k_gu4u<GP><<<dim3(T * TOPK, I / (8 * GP)), 256, 0, st>>>(A_gu4u{g, T});   // union (A/B 31: per row); old sum order since [ink-gu4-bal]: not bitwise == plain
                // [ink-mb] __launch_bounds__(256, 2): a different ptxas schedule (A/B -0.83 %; 106 regs since [ink-gu4-bal]); A/B 91: the old bound
                else if (vR && vR >= gu4p_min && vR * TOPK <= 64 && !g.sc && ab != 82) go(k_gu4p, 0, dim3(T, TOPK, I / (8 * GP)), 256, g);   // [ink-gu4-pair] (A/B 82: per row)
                else if (vR && vR * TOPK > 64 && !g.sc && ab != 121) {   // [ink-b-xord] pair jobs in expert-id order (A/B 121: k_gu4mb)
                    k_order<<<1, 256, 0, st>>>(IDS, T * TOPK, 4, ORD);
                    ord_done = true;
                    k_gu4o<<<dim3(T * TOPK, I / (8 * GP)), 256, 0, st>>>(g, ORD);
                } else if (ab != 91) go(k_gu4mb<2>, 0, vR ? dim3(T, TOPK, I / (8 * GP)) : dim3(dim3(I / (8 * GP), TOPK, T)), 256, g);
                else go(k_gu4<>, 0, vR ? dim3(T, TOPK, I / (8 * GP)) : dim3(dim3(I / (8 * GP), TOPK, T)), 256, g);
            }
            const A_dn4 dn{y.c2, y.s2, ACT, IDS, mo, cst, y.mw, Rr, vR ? 1 : 0};
            // [ink-b-dnsh] decode rows (plain and verify): the shared-decode order (per-entry partials, slots added in
            // slot order); T = 1 one fused kernel, T > 1 jobs of <= 4 users of an expert in expert-id order + the slot
            // sum. A/B 120: the old forms (k_dn4s / k_dn4: not bitwise == the new order)
            if (tcx == 2) tcx_dn(0, I, mo);   // [ink-tp-tcx]
            else if (dec && ab != 120) {
                if (T == 1) k_dn4p<2, 2><<<H / 32, 512, 0, st>>>(dn);
                else {
                    if (!ord_done) k_order<<<1, 256, 0, st>>>(IDS, T * TOPK, 4, ORD);
                    k_dn4o<4, 2><<<dim3(T * TOPK, H / 128), 256, 0, st>>>(dn, ORD, DPART);
                    k_dsum<<<dim3(H / 256, T), 256, 0, st>>>(DPART, mo);
                }
            }
            // [ink-dn4-ks] plain step: 16 warps x 2 rows per block (the per-row arithmetic of k_dn4, bitwise); verify
            // rows keep k_dn4 (grid T x 72 already fills the card; the 16-warp form is slower there)
            else if (T == 1 && !vR && ab != 61) go(k_dn4s<2, 16, 1>, 0, dim3(H / 32, T), 512, dn);
            else go(k_dn4<4, true>, 0, vR ? dim3(T, H / 32) : dim3(H / 32, T), 256, dn);   // A/B: smem act -2.5 %
        } else {
            const A_gu8 g8{y.c13, y.s13, XMF, (dec && ab != 10) ? nullptr : SC, y.rb, IDS, WTS, ACT, vR ? 1 : 0};
            if (tcx && !g8.sc) tcx_gu(0, I);   // [ink-tp-tcx]
            else if (vR && x8sh_min >= 0 && T * TOPK > x8sh_min && !g8.sc) {   // [ink-tp-x8sh] CW columns per warp, decode shared by an expert's users (bitwise)
                k_order<<<1, 256, 0, st>>>(IDS, T * TOPK, 4, ORD);
                k_gu8s<X8CW><<<dim3(T * TOPK, I / (8 * X8CW)), 256, 0, st>>>(g8, ORD);
            } else go(k_gu8, 0, vR ? dim3(T, TOPK, I / 8) : dim3(dim3(I / 8, TOPK, T)), 256, g8);
            if (tcx == 2 && !g8.sc) tcx_dn(0, I, mo);   // [ink-tp-tcx]
            else if (vR && x8sh_min >= 0) k_dn8r<X8RW><<<dim3(T, H / (8 * X8RW)), 256, 0, st>>>(A_dn8{y.c2, y.s2, ACT, IDS, mo, cst, y.mw, Rr, 1});   // [ink-tp-x8sh]
            else go(k_dn8, 0, vR ? dim3(T, H / 8) : dim3(dim3(H / 8, T)), 256, A_dn8{y.c2, y.s2, ACT, IDS, mo, cst, y.mw, Rr, vR ? 1 : 0});
        }
        if (vR && ustat && !capturing) {   // INK_USTAT=1 (with INK_NOGRAPH=1): distinct experts per application by k
            std::vector<int> r((size_t)T * TOPK);
            CU(cudaMemcpyAsync(r.data(), IDS, r.size() * 4, cudaMemcpyDeviceToHost, st));
            CU(cudaStreamSynchronize(st));
            std::sort(r.begin(), r.end());
            if (T <= MROW) {
                int pj = 0;
                for (size_t i = 0, j; i < r.size(); i = j) {
                    for (j = i; j < r.size() && r[j] == r[i]; j++) {}
                    pj += (int)(j - i + 1) / 2;
                }
                us_n[y.fmt != 0][T] += 1;
                us_p[y.fmt != 0][T] += pj;
                us_u[y.fmt != 0][T] += std::unique(r.begin(), r.end()) - r.begin();
            }
        }
        if (dumping) {   // routing of every application (debug / gate evidence)
            std::vector<int> r((size_t)T * TOPK);
            CU(cudaMemcpyAsync(r.data(), IDS, r.size() * 4, cudaMemcpyDeviceToHost, st));
            CU(cudaStreamSynchronize(st));
            route.insert(route.end(), r.begin(), r.end());
        }
        if (moC) moC = false;   // [ink-tp-tpcc] the chain ran inside the all-reduce
        else if (vR) k_convR<<<dim3((H + 255) / 256, convseg ? nseg_h : 1), 256, 0, st>>>(MO, vR, s.mst, y.mw, Rr, hout, s.mh, DRT);
        else if (T > 1 && pfx && pfuse && !tps) pf_conv_out(y, s, T, hout);   // prefill: combine + conv fused ([ink-pf-rowfuse]); TP: MO summed above
        else if (sp) {   // [ink-tp-sp] the rank's rows (the state after the reduce-scatter, in layer_sp)
            if (spm & SP_C2) k_conv<<<nb, 256, 0, st>>>(MO, T, H, sp_h0 ? s.mst : MO - 3 * H, y.mw, Rr, hout);
        } else if (T > 1) {
            k_conv<<<nb, 256, 0, st>>>(MO, T, H, s.mst, y.mw, Rr, hout);
            k_cstate<<<(H + 255) / 256, 256, 0, st>>>(MO, H, T, H, s.mst);
        }
        // [ink-steer] the MoE write (hout = Rr + o) before the next application reads hout (sequence-parallel: SP_C2)
        if (stv && (!sp || (spm & SP_C2))) steer_go(hout, Rr, T, visit(l, p), 1);
        CU(cudaGetLastError());
        if (dumping) {
            std::vector<float> h((size_t)T * H);
            CU(cudaMemcpyAsync(h.data(), hout, h.size() * 4, cudaMemcpyDeviceToHost, st));
            CU(cudaStreamSynchronize(st));
            dump.insert(dump.end(), h.begin(), h.end());
        }
    }
