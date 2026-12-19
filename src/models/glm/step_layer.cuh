// GLM decode step: worker side of a step: steering, graphs, MoE decode, step bodies, MLA decode, MTP. Lines 425-984 of src/glm/glm_step.cu before the split.
// Holds: Worker::steer_w, Engine::steer_bind, rt_ns, run_graph, Worker::stamp, Worker::stampl, Worker::moe_dec, Worker::moe_pre, Worker::moe_post and more (each top-level name is in the piece).
// A piece of step.cu, included there inside namespace glm after steer_step.cuh; not a standalone header.
// ---------------------------------------------------------------- worker side
void Worker::steer_w(int l, int blk, int T, int seq) {
    if (!stv || !d_stw || T <= 0 || l < 0 || l >= NL) return;
    k_steer_w<<<T, 256, 0, st>>>(sum, d_stw, d_stsel + 8 * seq, l, blk);
}
void Engine::steer_bind(const qsteer::SteerSel& s) {
    ssel = s;
    if (!st_nvec) return;
    float sc = s.scale;
    int b[8] = {s.on() ? s.vec : -1, s.mode, s.lo, s.hi, 0, 0, 0, 0};
    memcpy(&b[4], &sc, 4);
    run_all([&](Worker& w) {   // (between engine calls: the cards are idle, the copy is ordered before the next pass)
        CUDA_CHECK(cudaMemcpyAsync(w.d_stsel + 8 * cur_seq, b, sizeof b, cudaMemcpyHostToDevice, w.st));
        CUDA_CHECK(cudaStreamSynchronize(w.st));
    });
}

static long long rt_ns() {
    timespec t;
    clock_gettime(CLOCK_REALTIME, &t);
    return (long long)t.tv_sec * 1000000000ll + t.tv_nsec;
}
// morning list 26 (a): a graph whose instantiation finds no VRAM left (the slab takes the free memory at load; GLM_SEQS=2
// adds 25 pair graphs per card) runs eagerly from then on (the same kernels in the same order), with one line; bodies
// that only exist in a graph (the device MTP chain's conditional nodes: eager_ok false) still fail as before
static cudaGraphExec_t const kGraphEager = reinterpret_cast<cudaGraphExec_t>(uintptr_t(1));
static void run_graph(cudaGraphExec_t& g, cudaStream_t st, const std::function<void()>& body, bool use,
                      bool eager_ok = true) {
    if (!use || g == kGraphEager) { body(); return; }
    if (!g) {
        CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
        body();
        cudaGraph_t gr;
        CUDA_CHECK(cudaStreamEndCapture(st, &gr));
        cudaGraphExec_t ge = nullptr;
        const cudaError_t e = cudaGraphInstantiate(&ge, gr, 0);
        CUDA_CHECK(cudaGraphDestroy(gr));
        if (e == cudaErrorMemoryAllocation && eager_ok) {
            cudaGetLastError();
            static std::atomic<int> said{0};
            if (!said.exchange(1))
                fprintf(stderr, "[glm] WARNING: a step graph does not fit in the free VRAM: that step shape runs without "
                        "a graph (slower host launch, same results)\n");
            g = kGraphEager;
            body();
            return;
        }
        CUDA_CHECK(e);
        g = ge;
    }
    CUDA_CHECK(cudaGraphLaunch(g, st));
}


void Worker::stamp(int i) {
    if (stp) k_stamp<<<1, 1, 0, st>>>(stp + i);
}
// GLM_STAMP=1/3: per-layer globaltimer points of rank 0, group 0 (E->stamps[l * 16 + i])
void Worker::stampl(int l, int i) {
    if (E->stamps && p.rank == 0 && grp == 0) k_stamp<<<1, 1, 0, st>>>(E->stamps + l * 16 + i);
    // GLM_STAMP=4: every rank, its own clock (card skew: which card enters the all-reduces last)
    if (E->stamp_lvl == 4 && grp == 0) k_stamp<<<1, 1, 0, st>>>(E->stamps2 + ((size_t)p.rank * (NL + 1) + l) * 16 + i);
}
void Worker::moe_dec(int l, int m) {
    moe_pre(l, m);
    moe_post(l, m);
}
// MoE of group grp at layer l, first half: routing, plan / host request, admission fork, shared + hot experts
void Worker::moe_pre(int l, int m) {
    Layer& Y = L[l];
    const int ni = p.ne(), qi = grp * (NL + 1) + l;
    XJob* J0 = d_jobs + grp * 2 * MXE;
    int* NJ = d_nj + grp * 2;
    stampl(l, 0);
    float* lg = big;
    float* rpart = big + (size_t)4 * MR * NE;  // router partials (past both logit blocks)
    MoeReq* rq = p.rank == 0 ? E->req + qi : nullptr;
    // side stream (GLM_SIDE=1): the x copy to the host request runs next to the router (joined before the plan
    // publishes), the next-layer prediction after the plan (joined before the lane result is added)
    const bool side = E->side && rq;
    if (rq && E->pf_early) k_eflag<<<1, 1, 0, st>>>(rq, d_seq);  // round 13: stop the lane prefetch now (DRAM quiet for xreq / plan)
    if (side) {
        CUDA_CHECK(cudaEventRecord(ev_side[grp][0], st));
        CUDA_CHECK(cudaStreamWaitEvent(pst, ev_side[grp][0], 0));
        k_xreq<<<12, 256, 0, pst>>>(xf, m * H / 4, rq);
        CUDA_CHECK(cudaEventRecord(ev_side[grp][1], pst));
    }
    router_dec(Y.router, xf, m, rpart, lg, st);
    route(lg, Y.rbias, d_ids, d_w, m, st);
    // the other group's admissions (victim slots of any layer) must have landed before this plan reads the slot table
    if (aj_rec[1 - grp]) CUDA_CHECK(cudaStreamWaitEvent(st, ev_aj[1 - grp], 0));
    if (side) CUDA_CHECK(cudaStreamWaitEvent(st, ev_side[grp][1], 0));
    if (E->bg_bound && !E->bg_perl && grp == 0 && (l == E->first_moe || (E->first_moe == -2 && l == 3))) k_bgq_wait<<<1, 1, 0, st>>>(E->bg_flag + p.rank, E->pfstat);  // round 11
    if (!side && rq) k_xreq<<<12, 256, 0, st>>>(xf, m * H / 4, rq);
    const bool bw = E->bg_bound && E->bg_perl && grp == 0;
    k_plan<<<1, 256, 0, st>>>(d_ids, d_w, m, Y.slot, slab, sl, J0, NJ, rq, xf, d_seq, false, bw ? d_bgdone : nullptr,
                              bw ? d_bgneed + l : nullptr);
    stampl(l, 1);
    side_rec[grp] = false;
    if (rq && l + 1 < E->nl && !L[l + 1].dense) {  // next layer's predicted experts (prefetch hint for the CPU lane)
        if (side) {
            CUDA_CHECK(cudaEventRecord(ev_side[grp][2], st));
            CUDA_CHECK(cudaStreamWaitEvent(pst, ev_side[grp][2], 0));
            router_dec(L[l + 1].router, xf, m, pred_part, pred_lg, pst);
            route(pred_lg, L[l + 1].rbias, d_pids, d_pw, m, pst);
            k_pub_pred<<<1, 32, 0, pst>>>(d_pids, d_pw, m, rq, d_seq);
            CUDA_CHECK(cudaEventRecord(ev_side[grp][3], pst));
            side_rec[grp] = true;
        } else {
            float* lg2 = big + (size_t)m * NE;
            router_dec(L[l + 1].router, xf, m, rpart, lg2, st);
            route(lg2, L[l + 1].rbias, d_pids, d_pw, m, st);
            k_pub_pred<<<1, 32, 0, st>>>(d_pids, d_pw, m, rq, d_seq);
        }
    }
    // admission copies (PCIe-bound) on a high-priority stream, concurrent with the shared and hot experts: victims are
    // never experts of this layer's rows (nor the previous request's admissions), and the admitted jobs / count live
    // apart from the hot ones
    cudaStream_t as = E->admit_par ? ast : st;
    if (as != st) {
        CUDA_CHECK(cudaEventRecord(ev_af[grp], st));
        CUDA_CHECK(cudaStreamWaitEvent(as, ev_af[grp], 0));
    }
    k_wait_dec<<<1, 1, 0, as>>>(E->dec + qi, d_seq);
    k_admit<<<dim3(MXE, 48), 256, 0, as>>>(E->dec + qi, E->hx_layer[l], E->hxl.stride, E->hxl.off[p.rank], slab, sl,
                                         E->hxl.sl[p.rank], E->hxl.sl3[p.rank], E->hxl.mixed ? E->hxl.flag_off : 0);
    k_admit_fin<<<1, 32, 0, as>>>(E->dec + qi, slots_all, slab, sl, J0 + MXE, NJ + 1, E->hx_layer[l],
                                  E->hxl.stride, E->hxl.off[p.rank]);
    if (as != st) {
        CUDA_CHECK(cudaEventRecord(ev_aj[grp], as));
        aj_rec[grp] = true;
        if (E->admit_rule == 2) {  // background copies on their own low-priority stream, joined at the end of the step
            CUDA_CHECK(cudaStreamWaitEvent(bst, ev_aj[grp], 0));
            k_admit<<<dim3(MXE, E->bg_blocks), 256, 0, bst>>>(E->dec + qi, E->hx_layer[l], E->hxl.stride, E->hxl.off[p.rank], slab, sl,
                                                  E->hxl.sl[p.rank], E->hxl.sl3[p.rank], E->hxl.mixed ? E->hxl.flag_off : 0, 1);
            k_admit_bgfin<<<1, 32, 0, bst>>>(E->dec + qi, slots_all);
            CUDA_CHECK(cudaEventRecord(ev_bg, bst));
            bg_rec = true;
        }
    }
    {   // shared expert
        float* gub = big;
        lin(Y.sw_gu, xf, xb, gub, m);
        bf16* hb = bigb;
        glu(gub, hb, p.ns(), m, st);
        lin(Y.sw_d, nullptr, hb, part, m);
    }
    expert_gemv(J0, MXE, xf, gu, part, ni, m, st, NJ, xhb, xyp, nullptr);
    stampl(l, 3);
}
// second half: admitted experts, the CPU lane's rows (rank 0)
void Worker::moe_post(int l, int m, bool nolane) {
    const int ni = p.ne(), qi = grp * (NL + 1) + l;
    XJob* J0 = d_jobs + grp * 2 * MXE;
    int* NJ = d_nj + grp * 2;
    if (E->admit_par) CUDA_CHECK(cudaStreamWaitEvent(st, ev_aj[grp], 0));
    stampl(l, 4);
    expert_gemv(J0 + MXE, MXE, xf, gu, part, ni, m, st, NJ + 1, xhb, xyp, nullptr);
    stampl(l, 5);
    if (side_rec[grp]) CUDA_CHECK(cudaStreamWaitEvent(st, ev_side[grp][3], 0));  // xf is rewritten after the MoE
    side_rec[grp] = false;
    if (p.rank == 0 && !nolane)
        k_wait_add<<<16, 256, 0, st>>>(E->out + qi, d_seq, part, m, E->stamps && grp == 0 ? E->stamps + l * 16 + 10 : nullptr,
                                       d_wflag + 2 * qi);
    stampl(l, 2);
}

const float* Worker::wuk32(const Layer& Y, cudaStream_t s) {
    if (Y.wuk) return Y.wuk;
    b2f(Y.wuk_b, wu32, (size_t)p.nh() * DN * KVLR, s);
    return wu32;
}
const float* Worker::wuv32(const Layer& Y, cudaStream_t s) {
    if (Y.wuv) return Y.wuv;
    float* d = wu32 + (size_t)p.nh() * DN * KVLR;
    b2f(Y.wuv_b, d, (size_t)p.nh() * DV * KVLR, s);
    return d;
}
void Worker::join_bg() {
    if (bg_rec) CUDA_CHECK(cudaStreamWaitEvent(st, ev_bg, 0));
    bg_rec = false;
}
static bool is_eos(int t) { return t == EOS0 || t == EOS1 || t == EOS2; }
__global__ void k_set_posb(int* pb, const int* p, int a) { *pb = *p + a; }

// c > 1: one step over the rows of two sequences (ma rows of sequence 0 at rows [0, ma), mb of sequence 1 after them)
void Worker::pair_body(int ma, int mb) {
    const int m = ma + mb, s0 = cur_seq;
    // [glm-steer] stv (pair_step): each sequence's rows by its own selection (read on the device)
    k_seq_inc<<<1, 1, 0, st>>>(d_seq);
    ar_idx = E->p2p && env_int("GLM_AR_P2P", 1) ? 0 : -1;
    CUDA_CHECK(cudaMemcpyAsync(d_tok, E->h_tok, (size_t)m * 4, cudaMemcpyHostToDevice, st));
    embed(d_tok, E->emb, R, m, st);
    aj_rec[0] = aj_rec[1] = false;
    grp = 0;
    def_qi = -1;  // review r15 L2: the lane deferral is plain step_body only
    wave_body(m, ma, true);
    join_bg();
    ar_idx = -1;
    for (int g = 0; g < 2; g++) {  // final norm into each sequence's own hfin (the MTP catch-up input)
        bind(g);
        view(g ? ma : 0);
        glm::final_norm(R, final_norm, xb, hfin, g ? mb : ma, st);
    }
    view(0);
    bind(s0);
    const int nv = p.v1 - p.v0;
    lin(lm, nullptr, xb, logits, m);
    argmax_rows(logits, nv, m, d_am2, st);
    CUDA_CHECK(cudaMemcpyAsync(E->h_am2 + (size_t)p.rank * 4 * MR, d_am2, (size_t)m * 8, cudaMemcpyDeviceToHost, st));
}
void Worker::pair_step(int ma, int mb) {
    // [glm-steer] (review L2) the steered variant only while either sequence is steered
    const bool v = E->st_nvec > 0 && (E->ssel.on() || E->eseq[1 - E->cur_seq].ssel.on());
    stv = v;
    run_graph((v ? gpair_v : gpair)[ma][mb], st, [&] { pair_body(ma, mb); }, E->use_graph);
    stv = false;  // [glm-steer]
    CUDA_CHECK(cudaStreamSynchronize(st));
}

// intra-step wavefront (lab 4a): group 0 = rows [0, wa), group 1 = rows [wa, m). Per MoE layer the GPU issues
// g0.post(l), g0.attn(l+1), g0.pre(l+1), g1.post(l), g1.attn(l+1), g1.pre(l+1), so the CPU lane always has the other
// group's cold experts queued while the GPU runs one group's attention. Group 1's attention at l needs group 0's KV /
// KDA snapshot at l, written earlier in stream order.
void Worker::wave_body(int m, int wa, bool pair) {
    // pair: group g = sequence g (own KDA / MLA state, own positions; the groups do not attend to each other)
    const int mb = m - wa;
    if (!pair) k_set_posb<<<1, 1, 0, st>>>(d_posb, d_pos, wa);
    auto blk0 = [&](int l, int g) {
        Layer& Y = L[l];
        const int r0 = g ? wa : 0, T = g ? mb : wa;
        grp = g;
        if (pair) bind(g);
        view(r0);
        mhc_mix(R, Y.hc_fn[0], mix, T, st);
        glm::mhc_pre(R, mix, Y.hc_base[0], Y.hc_scale[0], Y.in_ln, post, comb, xf, xb, T, st, true);
        if (Y.mla) mla_dec(l, T, pair || !g ? d_pos : d_posb);
        else kda(l, T, 0, true, pair ? 0 : r0);
        allreduce(T);
        steer_w(l, 0, T, pair ? g : cur_seq);  // [glm-steer]
        glm::merge(R, post, comb, sum, T, st);
    };
    auto pre = [&](int l, int g) {
        Layer& Y = L[l];
        const int r0 = g ? wa : 0, T = g ? mb : wa;
        grp = g;
        view(r0);
        mhc_mix(R, Y.hc_fn[1], mix, T, st);
        glm::mhc_pre(R, mix, Y.hc_base[1], Y.hc_scale[1], Y.post_ln, post, comb, xf, xb, T, st, true);
        moe_pre(l, T);
    };
    auto post_ = [&](int l, int g) {
        const int r0 = g ? wa : 0, T = g ? mb : wa;
        grp = g;
        view(r0);
        moe_post(l, T);
        allreduce(T);
        steer_w(l, 1, T, pair ? g : cur_seq);  // [glm-steer]
        glm::merge(R, post, comb, sum, T, st);
    };
    int l0 = 0;
    if (pair)  // dense layers per sequence (own attention state), no CPU work
        for (; l0 < E->nl && L[l0].dense; l0++) {
            Layer& Y = L[l0];
            for (int g = 0; g < 2; g++) {
                const int r0 = g ? wa : 0, T = g ? mb : wa;
                grp = 0;
                bind(g);
                view(r0);
                for (int blk = 0; blk < 2; blk++) {
                    mhc_mix(R, Y.hc_fn[blk], mix, T, st);
                    glm::mhc_pre(R, mix, Y.hc_base[blk], Y.hc_scale[blk], blk ? Y.post_ln : Y.in_ln, post, comb, xf, xb, T, st, true);
                    if (blk == 0) {
                        if (Y.mla) mla_dec(l0, T);
                        else kda(l0, T, 0, true, 0);
                    } else mlp(l0, T);
                    allreduce(T);
                    steer_w(l0, blk, T, g);  // [glm-steer]
                    glm::merge(R, post, comb, sum, T, st);
                }
            }
        }
    for (; l0 < E->nl && L[l0].dense; l0++) {  // dense layers: all rows together
        Layer& Y = L[l0];
        grp = 0;
        view(0);
        for (int blk = 0; blk < 2; blk++) {
            mhc_mix(R, Y.hc_fn[blk], mix, m, st);
            glm::mhc_pre(R, mix, Y.hc_base[blk], Y.hc_scale[blk], blk ? Y.post_ln : Y.in_ln, post, comb, xf, xb, m, st, true);
            if (blk == 0) {
                if (Y.mla) mla_dec(l0, m);
                else kda(l0, m, 0, true);
            } else mlp(l0, m);
            allreduce(m);
            steer_w(l0, blk, m, cur_seq);  // [glm-steer] (pair: the dense layers run per sequence above)
            glm::merge(R, post, comb, sum, m, st);
        }
    }
    if (l0 < E->nl) {
        blk0(l0, 0); pre(l0, 0);
        blk0(l0, 1); pre(l0, 1);
    }
    for (int l = l0; l < E->nl; l++) {
        post_(l, 0);
        if (l + 1 < E->nl) { blk0(l + 1, 0); pre(l + 1, 0); }
        post_(l, 1);
        if (l + 1 < E->nl) { blk0(l + 1, 1); pre(l + 1, 1); }
    }
    grp = 0;
    view(0);
}

// MLA at decode (m rows from the device position: graph-replayable)
void Worker::mla_dec(int l, int m, const int* dp) {
    if (!dp) dp = d_pos;
    Layer& Y = L[l];
    const int nh = p.nh();
    const int ldq = nh * DN + IH * ID;
    float* proj = big;
    float* wi = proj + (size_t)m * MLA_IN;
    float* qq = wi + (size_t)m * IH;
    float* qlat = qq + (size_t)m * ldq;
    float* ctxv = qlat + (size_t)m * nh * KVLR;
    float* ov = ctxv + (size_t)m * nh * KVLR;
    float* sc = ov + (size_t)m * nh * DV;
    bf16* qr = bigb;
    const bool sx = E->stamp_lvl == 5 && l != MTP_L;  // round 26 (GLM_STAMP=5): phase stamps of the MLA layers
    lin(Y.mw_in, xf, xb, proj, m);
    if (sx) stamp(3);
    mla_prep(proj, Y.q_a_ln, Y.kv_a_ln, Y.ik_w, Y.ik_b, qr, Y.kc, Y.ki, Y.gsc, wi, 0, m, st, dp, E->kring);
    if (sx) stamp(4);
    lin(Y.mw_q, nullptr, qr, qq, m, -1, false, -1, E->idx_skip ? dp : nullptr, nh * DN);  // r27: indexer rows below 2K
    if (sx) stamp(5);
    pool_keys_dec(Y.ki, Y.gsc, Y.ape, Y.pk, dp, m, st, E->kring);
    if (sx) stamp(6);
    const int ld = E->ctx / POOL;
    idx_score(qq + nh * DN, ldq, wi, Y.pk, sc, ld, 0, m, st, dp);
    if (sx) stamp(7);
    select_tokens(sc, ld, 0, d_sel, d_nsel, m, st, dp);
    if (sx) stamp(8);
    const float one = 1.f, zero = 0.f;
    const bool ubf = E->mla_ubf && Y.wuk_b && m <= MR;
    if (ubf) mla_uk_bf16(Y.wuk_b, qq, ldq, qlat, nh, m, st);
    else CUBLAS_CHECK_(cublasSgemmStridedBatched(cb, CUBLAS_OP_N, CUBLAS_OP_N, KVLR, m, DN, &one, wuk32(Y, st), KVLR,
                                            (long long)DN * KVLR, qq, ldq, DN, &zero, qlat, nh * KVLR, KVLR, nh));
    if (E->mla_tc > 0 && m <= MR && nh <= 24) mla_attn_tc_dec(qlat, Y.kc, d_sel, d_nsel, ctxv, nh, 0, m, 1.f / 16.f, st, dp, mla_scr, E->mla_tc);
    else if (E->mla_split && m <= MR) mla_attn_split(qlat, Y.kc, d_sel, d_nsel, ctxv, nh, 0, m, 1.f / 16.f, st, dp, mla_scr);
    else mla_attn(qlat, Y.kc, d_sel, d_nsel, ctxv, nh, 0, m, 1.f / 16.f, st, dp);
    if (ubf) mla_uv_bf16(Y.wuv_b, ctxv, ov, nh, m, st);
    else CUBLAS_CHECK_(cublasSgemmStridedBatched(cb, CUBLAS_OP_T, CUBLAS_OP_N, DV, m, KVLR, &one, wuv32(Y, st), KVLR,
                                            (long long)DV * KVLR, ctxv, nh * KVLR, KVLR, &zero, ov, nh * DV, DV, nh));
    if (sx) stamp(12);
    bf16* ovb = bigb;
    f2b(ov, ovb, (size_t)m * nh * DV, st);
    lin(Y.mo, nullptr, ovb, part, m);
    if (sx) stamp(13);
}

void Worker::step_body(int m, bool samp) {
    k_seq_inc<<<1, 1, 0, st>>>(d_seq);
    if (E->bg_bound && (E->first_moe == -1 || E->first_moe == -3)) k_bgq_wait<<<1, 1, 0, st>>>(E->bg_flag + p.rank, E->pfstat);  // at the graph head
    if (E->bg_bound && E->first_moe == -2) k_bgq_wait<<<1, 1, 0, st>>>(E->bg_flag + 4 + p.rank, E->pfstat);  // debug: copies only
    stampl(NL, 0);
    ar_idx = E->p2p && env_int("GLM_AR_P2P", 1) ? 0 : -1;
    CUDA_CHECK(cudaMemcpyAsync(d_tok, E->h_tok, (size_t)m * 4, cudaMemcpyHostToDevice, st));
    if (E->bg_bound && E->bg_perl) CUDA_CHECK(cudaMemcpyAsync(d_bgneed, E->bg_need, (NL + 1) * 4, cudaMemcpyHostToDevice, st));
    embed(d_tok, E->emb, R, m, st);
    aj_rec[0] = aj_rec[1] = false;
    grp = 0;
    def_qi = -1;
    const int wa = E->wave && m >= 2 ? std::min(E->wave_a, m - 1) : 0;
    if (wa) wave_body(m, wa);
    else for (int l = 0; l < E->nl; l++) {
        Layer& Y = L[l];
        stp = E->stamps2 && ((E->stamp_lvl == 2 && !Y.dense && !Y.mla) || (E->stamp_lvl == 5 && Y.mla))
                  ? E->stamps2 + ((size_t)p.rank * (NL + 1) + l) * 16 : nullptr;  // round 26: 5 = MLA layers (D4 gate)
        // round 15: defer this layer's lane rows (not the last layer: the final norm needs them)
        const bool dfr = E->lane_defer && !Y.dense && l + 1 < E->nl;
        for (int blk = 0; blk < 2; blk++) {
            if (E->dbg_delay[0] == p.rank && E->dbg_delay[1] == l && E->dbg_delay[2] == blk)
                k_spin<<<1, 32, 0, st>>>((unsigned long long)E->dbg_delay[3] * 1000);
            if (!blk) stamp(0);
            const bool first = l == 0 && blk == 0;
            // round 15 check mode (GLM_LANE_DEFER=2): the pending lane rows go in before this block's mHC, recomputed
            const bool dchk = !blk && def_qi >= 0 && E->lane_defer == 2;
            if (dchk) {
                const MoeOut* o2 = (E->def_split ? E->out2 : E->out) + def_qi;
                k_wait_out<<<1, 1, 0, st>>>(o2, d_seq, nullptr);
                k_def_add<<<16, 256, 0, st>>>(o2, R, pdef, m);
                def_qi = -1;
            }
            if (!(E->fuse_bnd && !first && !dchk)) {  // fused boundary: the previous block's kernel already produced xf / xb
                mhc_mix(R, Y.hc_fn[blk], mix, m, st);
                if (!blk) stamp(1);
                glm::mhc_pre(R, mix, Y.hc_base[blk], Y.hc_scale[blk], blk ? Y.post_ln : Y.in_ln, post, comb, xf, xb, m, st,
                             true, nullptr, nullptr);
            } else if (!blk) stamp(1);
            if (!blk) stamp(2);
            if (!blk) stampl(l, 6);
            if (blk == 0) {
                if (Y.mla) mla_dec(l, m);
                else kda(l, m, 0, true);
            } else {
                stamp(11);
                if (Y.dense) mlp(l, m);
                else if (dfr) {  // round 15: no lane wait here; the rows are added at the next layer's attention merge
                    moe_pre(l, m);
                    moe_post(l, m, !E->def_split);  // split: rank 0 still adds the exact part (out) here
                    k_cp4<<<1, 32, 0, st>>>(post, pdef, m * 4);
                    def_qi = grp * (NL + 1) + l;
                } else moe_dec(l, m);
            }
            if (E->stamp_lvl == 4) stampl(l, blk ? 13 : 12);  // all-reduce entry
            allreduce(m);
            if (!blk && def_qi >= 0) {  // GLM_LANE_DEFER=1: layer l - 1's lane rows, before this attention's merge
                const MoeOut* o2 = (E->def_split ? E->out2 : E->out) + def_qi;
                k_wait_out<<<1, 1, 0, st>>>(o2, d_seq, E->stamps && p.rank == 0 ? E->stamps + l * 16 + 14 : nullptr);
                k_def_add<<<16, 256, 0, st>>>(o2, R, pdef, m);
                def_qi = -1;
            }
            stampl(l, blk ? 8 : 7);
            if (!blk) stamp(9);
            steer_w(l, blk, m, cur_seq);  // [glm-steer] the sub-block's write (lane rows included) before the merge
            const float* fnn = blk == 0 ? Y.hc_fn[1] : l + 1 < E->nl ? L[l + 1].hc_fn[0] : nullptr;
            if (E->fuse_bnd && fnn) {  // merge + the next block's mHC in one kernel
                Layer& Z = blk == 0 ? Y : L[l + 1];
                const int nb = blk == 0 ? 1 : 0;
                glm::boundary(R, post, comb, sum, Z.hc_fn[nb], Z.hc_base[nb], Z.hc_scale[nb], nb ? Z.post_ln : Z.in_ln, xf, xb,
                              m, bnd_scr, bnd_bar, st);
            } else glm::merge(R, post, comb, sum, m, st);
            if (blk) stampl(l, 9);
            if (!blk) stamp(10);
        }
        stp = nullptr;
    }
    join_bg();
    ar_idx = -1;
    stampl(NL, 2);
    glm::final_norm(R, final_norm, xb, hfin, m, st);
    const int nv = p.v1 - p.v0;
    lin(lm, nullptr, xb, logits, m);
    if (samp) {
        topk_rows(logits, nv, m, E->h_invT, E->h_tk + (size_t)p.rank * MR, st);
        return;
    }
    argmax_rows(logits, nv, m, d_am, st);
    CUDA_CHECK(cudaMemcpyAsync(E->h_am + (size_t)p.rank * 2 * MR, d_am, (size_t)m * 8, cudaMemcpyDeviceToHost, st));
    stampl(NL, 3);
}

// MTP layer 45 for m rows: inputs d_mtok (token t + 1), mh (final normed hidden of row t), position d_mpos;
// writes the MTP cache rows, mhn (head-normed output, the next chain input) and the argmax per row
void Worker::moe_mtp(int m) {
    Layer& Y = L[MTP_L];
    const int ni = p.ne();
    float* lg = big;
    sgemm(Y.router, xf, lg, NE, m, H);
    route(lg, Y.rbias, d_ids, d_w, m, st);
    if (E->mtp_count) k_count<<<1, 32, 0, st>>>(d_ids, m * TOPK, mtp_cnt);
    k_plan<<<1, 256, 0, st>>>(d_ids, d_w, m, Y.slot, mtp_slab, sl, d_jobs, d_nj, nullptr, xf, d_seq);
    float* gub = big;
    lin(Y.sw_gu, xf, xb, gub, m);
    bf16* hb = bigb;
    glu(gub, hb, p.ns(), m, st);
    lin(Y.sw_d, nullptr, hb, part, m);
    expert_gemv(d_jobs, MXE, xf, gu, part, ni, m, st, d_nj, xhb, xyp, nullptr);
}
__global__ void k_seq_inc2(unsigned* s) { *s += 1; }


// MTP layer pass over m rows (inputs mh rows, d_mtok, position *dpos): cache rows, MoE, head, argmax + normalisers in
// d_am / d_mse. Returns the rows those results have (m)
int Worker::mtp_core(int m, const int* dpos) {
    Layer& Y = L[MTP_L];
    mtp_in(d_mtok, E->emb, mh, mw.enorm, mw.hnorm, xcat, m, st);
    lin(mw.eh, nullptr, xcat, mx_, m);
    add_rms(mx_, nullptr, Y.in_ln, xf, xb, m, st);
    mla_dec(MTP_L, m, dpos);
    allreduce(m);
    add_rms(mx_, sum, Y.post_ln, xf, xb, m, st);
    moe_mtp(m);
    allreduce(m);
    add_rms(mx_, sum, mw.head_norm, mhn, xb, m, st);
    const W8& lh = lm_d.N ? lm_d : lm4.q4 ? lm4 : lm;
    lin(lh, nullptr, xb, logits, m);
    argmax_rows(logits, lh.N, m, d_am, st);
    row_se(logits, lh.N, m, d_am, d_mse, st);
    return m;
}

void Worker::mtp_body(int m) {
    k_seq_inc2<<<1, 1, 0, st>>>(d_mseq);
    ar_seq = d_mseq;
    ar_idx = E->p2p && env_int("GLM_AR_P2P", 1) ? 200 : -1;  // tags disjoint from the step's (idx < 200)
    CUDA_CHECK(cudaMemcpyAsync(d_mtok, E->h_mtok, (size_t)m * 4, cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(d_mpos, E->h_mpos, 4, cudaMemcpyHostToDevice, st));
    m = mtp_core(m, d_mpos);
    CUDA_CHECK(cudaMemcpyAsync(E->h_mam + (size_t)p.rank * 2 * MR, d_am, (size_t)m * 8, cudaMemcpyDeviceToHost, st));
    CUDA_CHECK(cudaMemcpyAsync(E->h_mse + (size_t)p.rank * MR, d_mse, (size_t)m * 4, cudaMemcpyDeviceToHost, st));
    ar_idx = -1;
    ar_seq = nullptr;
}

