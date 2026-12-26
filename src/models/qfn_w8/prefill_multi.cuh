// Flash-Next / Qwen4 engine: several prompts in one batch, MTP prefill, ledger hooks, speculative body. Lines 12175-12816 of flash.cu before the R5 split.
// Holds: k_pf_swap / pf_swap, pf_layout, pf_units_multi, pf_multi_ok, rmin_save / rmin_load, prefill_multi, prefill_batch_mtp, prefill_mtp, led_* (ledger), spec_body, cond_if, lk_chain (kept by order).
// A piece of engine.cu, included there inside namespace flash (after prefill_batch_cp.cuh); not a standalone file.
// ---------------------------------------------------------------- several prompts in one batch (batched-prefill)
// A batch of rows of several prompts: each prompt's rows are a segment cut into PFM-row chunks from its first row, the
// mixer runs chunk by chunk with the chunk's own positions (cposd_), KV region rows (rbch_d_) and the segment's recurrent
// state (moved between its slot storage and the workspace around the segment's chunks, k_pf_swap), the HC / collective
// units and the MoE half over all rows of all prompts (each expert group read once per batch for every prompt).
struct PfSwapArg {
    float* ws[TB_N];
    int n[TB_N];        // floats of each piece (0: the layer has none)
    float** tab;        // [TB_N][LAYERS + 1][slots] slot storage
    int ns, li;
    int s16;            // [scale-s16] the slots' S is fp16 (the workspace's is fp32): converted on the way
    const int* slot;    // the segment's slot (device: one graph serves any slot assignment)
    const int* commit;  // its pending rows (cposd_ of its first chunk): the pending pieces only when > 0
    unsigned* wstep;    // the workspace step counter
    const unsigned* sstep;  // per-slot step counters
    int load;
};
__global__ void k_pf_swap(PfSwapArg a) { QE_IDLE_PROBE_SITE;
    const int s = *a.slot;
    const bool pend = a.load && a.commit && *a.commit > 0;
    if (a.load && blockIdx.x == 0 && threadIdx.x == 0) *a.wstep = a.sstep[s];
    for (int k = 0; k < TB_N; k++) {
        if (!a.n[k] || !a.ws[k]) continue;
        if ((k == TB_CP || k == TB_RP || k == TB_PP) && !pend) continue;  // pending rows: read by the commit only
        float* st = a.tab[((size_t)k * (LAYERS + 1) + a.li) * a.ns + s];
        if (!st) continue;
        if (k == TB_S && a.s16) {  // [scale-s16] fp16 slot storage <-> fp32 workspace (n % 4 == 0)
            __half* hs = reinterpret_cast<__half*>(st);
            const int q4 = a.n[k] / 4;
            for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < q4; i += gridDim.x * blockDim.x) {
                if (a.load) {
                    const float2 x = __half22float2(reinterpret_cast<const __half2*>(hs)[2 * i]);
                    const float2 y = __half22float2(reinterpret_cast<const __half2*>(hs)[2 * i + 1]);
                    reinterpret_cast<float4*>(a.ws[k])[i] = make_float4(x.x, x.y, y.x, y.y);
                } else {
                    const float4 v = reinterpret_cast<const float4*>(a.ws[k])[i];
                    reinterpret_cast<__half2*>(hs)[2 * i] = __floats2half2_rn(s16_sat(v.x), s16_sat(v.y));
                    reinterpret_cast<__half2*>(hs)[2 * i + 1] = __floats2half2_rn(s16_sat(v.z), s16_sat(v.w));
                }
            }
            continue;
        }
        float* dst = a.load ? a.ws[k] : st;
        const float* src = a.load ? st : a.ws[k];
        const int n4 = a.n[k] / 4;
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += gridDim.x * blockDim.x)
            reinterpret_cast<float4*>(dst)[i] = reinterpret_cast<const float4*>(src)[i];
        for (int i = n4 * 4 + blockIdx.x * blockDim.x + threadIdx.x; i < a.n[k]; i += gridDim.x * blockDim.x) dst[i] = src[i];
    }
}

void Worker::pf_swap(int li, int seg, bool load) {
    const Layer& L = li < LAYERS ? L_[li] : mtp_;
    const int vl = p_.v1 - p_.v0, kl = p_.k1 - p_.k0;
    const int ch = 2 * kl * DK + vl * DV;
    PfSwapArg a{};
    float* const ws[TB_N] = {L.S, L.conv_hist, L.conv_pend, L.rec_pend, L.ple_hist, L.ple_pend, L.ik_tail};
    const long long nf[TB_N] = {(long long)vl * DK * DV, 3LL * ch, (long long)MAXP * ch, 2LL * MAXP * vl * (2 * 128 + 2),
                                9LL * RW, (long long)MAXP * RW, (long long)IDX_TAIL * IDX_HD};
    bool any = false;
    for (int k = 0; k < TB_N; k++) {
        a.ws[k] = ws[k];
        a.n[k] = ws[k] ? (int)nf[k] : 0;
        any = any || (ws[k] && !(k == TB_CP || k == TB_RP || k == TB_PP));
    }
    if (!any) return;  // nothing per sequence in this layer's mixer (KV rows are addressed per chunk)
    a.tab = tab_;
    a.s16 = !slots_.empty() && slots_[0].s16 ? 1 : 0;  // [scale-s16]
    a.ns = (int)slots_.size();
    a.li = li;
    a.slot = segslot_d_ + seg;
    a.commit = cposd_ + 2 * pf_sfirst_[seg] + 1;
    a.wstep = stepc_;
    a.sstep = stepcs_;
    a.load = load ? 1 : 0;
    k_pf_swap<<<64, 256, 0, st_>>>(a);
    KCHK("k_pf_swap");
}

int Worker::pf_layout(const int* segn, int nseg, std::vector<int>& co, std::vector<int>& cseg) const {
    co.clear();
    cseg.clear();
    int r = 0;
    for (int j = 0; j < nseg; j++) {
        for (int o = 0; o < segn[j]; o += PFM) {
            co.push_back(r + o);
            cseg.push_back(j);
        }
        r += segn[j];
    }
    co.push_back(r);
    return (int)co.size() - 1;
}

// collective units of a multi-prompt batch: consecutive chunks (any prompts) of at most ARU_MAX rows together
int Worker::pf_units_multi(const std::vector<int>& co, int* ub, int* cb) const {
    static const int aru = env_int("FLASH_ARU", ARU_MAX);
    const int cap = std::max(PFM, std::min(ARU_MAX, aru));
    const int nch = (int)co.size() - 1;
    int nu = 0;
    for (int c = 0; c < nch;) {
        cb[nu] = c;
        ub[nu] = co[c];
        int e = c + 1;
        while (e < nch && co[e + 1] - co[c] <= cap) e++;
        c = e;
        nu++;
    }
    cb[nu] = nch;
    ub[nu] = co[nch];
    // [qfn-pf-tailmulti] the single-prompt tail rule (pf_units): greedy packing leaves only the last unit tiny; it takes
    // the last chunk of the unit before it (2+ chunks) or joins it (1 chunk), else the whole layout failed
    // pf_multi_ok (e.g. 1024 + 5 rows) and the prompts ran in batches of their own. pf_multi_ok checks the result.
    // Repeated while the last unit stays tiny (its chunks can be tiny prompt ends: 1000 + 10 + 15 rows); a steal that
    // would leave the unit before tiny (a small FLASH_ARU) joins the two instead (review L1 / L2).
    const bool merge = pf_tail_merge();
    auto tiny = [&](int rows) { return rows <= kMaxGemvW4Tokens || rows < 3 * p_.ngpu; };
    while (merge && nu >= 2 && tiny(co[nch] - ub[nu - 1])) {
        if (cb[nu - 1] - cb[nu - 2] >= 2 && !tiny(co[cb[nu - 1] - 1] - ub[nu - 2])) {
            cb[nu - 1]--;
            ub[nu - 1] = co[cb[nu - 1]];
        } else {
            nu--;
            cb[nu] = nch;
            ub[nu] = co[nch];
            break;  // (a join: the last unit now holds the one before, at least as large)
        }
    }
    return nu;
}

bool Worker::pf_multi_ok(const int* segn, int nseg) const {
    static const bool on = env_int("FLASH_AROV", 1) &&
                           env_int("FLASH_ARHC", 1) && !g_kchk;
    if (!on || p_.ngpu < 2 || nseg < 1 || nseg > PFSEG_MAX || dbgh_ || rowh_ || !agpf_[0] || (has_mtp_ && !Rmins_)) return false;
    for (int g = 0; g < p_.ngpu; g++) if (!agpf_[g] || !agdst_[0][g]) return false;
    for (const Layer& L : L_) if (!L.hca.uq || !L.hcm.uq) return false;
    if (has_mtp_ && (!mtp_.hca.uq || !mtp_.hcm.uq)) return false;
    int n = 0;
    for (int j = 0; j < nseg; j++) {
        if (segn[j] < 1) return false;
        n += segn[j];
    }
    if (n > pfbn_) return false;
    std::vector<int> co, cseg;
    const int nch = pf_layout(segn, nseg, co, cseg);
    if (nch > 32 || nch > (int)evd_.size()) return false;  // selection / attention masks are 32 bits
    int ub[64], cb[64];
    const int nu = pf_units_multi(co, ub, cb);
    if (nu > 63) return false;
    for (int u = 0; u < nu; u++)
        if (!allreduce_hc_ok(comm_, ub[u + 1] - ub[u], H) || ub[u + 1] - ub[u] > AG_CAP * p_.ngpu) {
            static const bool lg = env_int("FLASH_PF_MULTI_LOG", 0) != 0;
            if (lg) fprintf(stderr, "[flash] prefill batch: unit %d of %d has %d rows (collective limit %d rows)\n", u, nu,
                            ub[u + 1] - ub[u], comm_.rs_rows);
            return false;
        }
    return true;
}

void Worker::rmin_save(int slot) {  // the MTP chain row of the prompt end just prefilled -> slot's storage
    CUDA_CHECK(cudaSetDevice(dev_));
    if (!Rmins_ || !Rmin_) return;
    CUDA_CHECK(cudaMemcpyAsync(Rmins_ + (size_t)slot * RW, Rmin_, (size_t)RW * 4, cudaMemcpyDeviceToDevice, st_));
    CUDA_CHECK(cudaStreamSynchronize(st_));
}
void Worker::rmin_load(int slot) {
    CUDA_CHECK(cudaSetDevice(dev_));
    if (!Rmins_ || !Rmin_) return;
    CUDA_CHECK(cudaMemcpyAsync(Rmin_, Rmins_ + (size_t)slot * RW, (size_t)RW * 4, cudaMemcpyDeviceToDevice, st_));
    CUDA_CHECK(cudaStreamSynchronize(st_));
}

void Worker::prefill_multi(const PfSeg* sg, int nseg, const int* tokens, const bf16* ple_rows, const int* mtp_toks, int* out,
                           int* draft) {
    tp_stamp();  // [q4cp-smres] (a TP prefill batch counts as TP work)
    CHECK(!p_.pp(), "flash: pipeline stages (FLASH_PAR=pp / pp_prefill) do not support %s yet", "several prompts in one prefill batch");
    CUDA_CHECK(cudaSetDevice(dev_));
    PfCachePref pcp(dev_, p_.pp() || card_workers_ > 1);
    std::vector<int> segn(nseg);
    int n = 0;
    long long ctx_abs = 0;
    for (int j = 0; j < nseg; j++) {
        segn[j] = sg[j].n;
        n += sg[j].n;
        CHECK(sg[j].pos + sg[j].n <= max_ctx_, "flash: context %d > %d", sg[j].pos + sg[j].n, max_ctx_);
        ctx_abs = std::max(ctx_abs, (long long)sg[j].base * p_.period + sg[j].pos + sg[j].n);
    }
    CHECK(pf_multi_ok(segn.data(), nseg), "flash prefill_multi: layout of %d prompts, %d rows", nseg, n);
    for (int j = 0; j < nseg; j++) ss_claim(sg[j].slot);  // [qfn-bdec-lend]
    // the bound slot's state and sampling parameters to its storage: every segment's state is read from its slot
    CUDA_CHECK(cudaStreamSynchronize(st_));
    ws_save();
    if (spslot_) CUDA_CHECK(cudaMemcpyAsync(spslot_ + cur_slot_, sp_, sizeof(SampleParams), cudaMemcpyDeviceToDevice, st_));
    {  // multimodal RoPE: no segment has image rows or a shift (prefill_multi callers): plain positions for every chunk
        const int c[2] = {-2, 0};
        if (mmcur_) CUDA_CHECK(cudaMemcpyAsync(mmcur_, c, 8, cudaMemcpyHostToDevice, st_));
    }
    pf_nch_ = pf_layout(segn.data(), nseg, pf_co_, pf_cseg_);
    pfm_nseg_ = nseg;
    pf_sfirst_.assign(nseg, -1);
    pf_slast_.assign(nseg, -1);
    pf_end_.clear();
    std::vector<int> segstart(nseg, 0);
    for (int j = 1; j < nseg; j++) segstart[j] = segstart[j - 1] + segn[j - 1];
    unsigned sel = 0;
    pf_decmask_ = 0;
    for (int c = 0; c < pf_nch_; c++) {
        const int j = pf_cseg_[c];
        if (pf_sfirst_[j] < 0) pf_sfirst_[j] = c;
        pf_slast_[j] = c;
        const int pc = sg[j].pos + (pf_co_[c] - segstart[j]), mc = pf_co_[c + 1] - pf_co_[c];
        cposh_[2 * c] = pc;
        cposh_[2 * c + 1] = c == pf_sfirst_[j] ? sg[j].commit : 0;
        if (pc + mc > IDX_BUDGET + IDX_R - 1) sel |= 1u << c;
        if ((long long)pc >= pfsel_max()) pf_decmask_ |= 1u << c;
        for (int r = 0; r < PFM; r++) rbch_h_[(size_t)c * PFM + r] = sg[j].base * p_.own;
    }
    bool samp = false;
    for (int j = 0; j < nseg; j++) {
        segslot_h_[j] = sg[j].slot;
        for (int r = 0; r < sg[j].n; r++) rsl_h_[segstart[j] + r] = sg[j].slot;
        if (sg[j].end) {
            hsl_h_[pf_end_.size()] = sg[j].slot;
            pf_end_.push_back(segstart[j] + sg[j].n);
            samp = samp || sson_.at(sg[j].slot);
        }
    }
    const int nend = (int)pf_end_.size();
    pfs_now_ = pfs_ring_ && n >= pfs_min_rows() && pf_nch_ > 1 && (!dt_ || dt_stage_on());
    bt_want_ = prefill_borrow_tails(format_, n, pfbn_base_, pfs_now_, pfs_ext_lent_) || lend_take(n);
    al_want_ = n > pfbn_mid_;
    CHECK(!bt_want_ || ec_on_ || !ec_n_, "flash: big batch without the expert cache");
    CHECK(!al_want_ || al_room(ctx_abs), "flash: multi batch of %d rows on the KV tails at context %lld (pf_batch())", n, (long long)ctx_abs);
    kv_pf_pe_cap_ = kv_pf_pe_cap(n);
    ec_tick((int)(ctx_abs - ctx_off_), 1);  // KV in RAM: host rows up to the furthest segment end pinned
    kv_pf_pe_cap_ = 0;
    bt_want_ = al_want_ = false;
    pfs_kv_snap();
    pfs_full_ = pfs_ext_ ? (!pfs_ext_lent_ || bt_taken_) : true;
    if (!pfs_plan() && dt_) pfs_now_ = false;  // ([disk-tier-r5] disk mode stages only by the plan)
    xs_now_ = dt_xstage_now(n);  // [disk-tier-r5b] (after pfs_now_ and pfs_full_: the ring is free for it this batch)
    use(pfb_);
    pf_ = true;
    rd_pos_ = 0;
    memcpy(pfh_tok_, tokens, (size_t)n * 4);
    memcpy(pfh_ple_, ple_rows, (size_t)n * H * 2);
    static const bool mtp_in = env_int("FLASH_MTPB", 1);
    mtpb_ = mtp_toks && has_mtp_ && mtp_in;
    mtpb_last_ = false;
    if (mtpb_) memcpy(pfh_mt_, mtp_toks, (size_t)n * 4);
    const bool con0 = con_;
    con_ = false;  // constrained requests never join (callers); the bound slot's mask does not apply here
    pfm_ = true;
    // graph key: the layout (chunk rows, segments, prompt ends) and what the capture branches on
    // ([disk-tier-r5bfix] review L1: the exact staging and its ring extent too)
    std::vector<int> desc = {n, pf_nch_, nseg, (int)sel, (int)pf_decmask_, mtpb_, samp, pfs_now_, pfs_full_, xs_now_, xs_now_ && pfs_full_ && pfs_ext_, (int)bt_taken_};
    for (int c = 0; c <= pf_nch_; c++) desc.push_back(pf_co_[c]);
    for (int c = 0; c < pf_nch_; c++) desc.push_back(pf_cseg_[c]);
    for (int e : pf_end_) desc.push_back(e);
    auto [it, fresh] = pm_ids_.emplace(desc, (long long)pm_ids_.size() + 1);
    (void)fresh;
    const long long key = it->second;
    const int nch = pf_nch_;
    if (dfl_) dfl_multi_plan(sg, nseg, n);  // [q35-dfl-ctx] which rows of which prompt the tap hook keeps (outside the graph)
    run_cached(pmgraphs_, key, [&] {
        CUDA_CHECK(cudaMemcpyAsync(cposd_, cposh_, (size_t)2 * nch * 4, cudaMemcpyHostToDevice, st_));
        CUDA_CHECK(cudaMemcpyAsync(toks_, pfh_tok_, (size_t)n * 4, cudaMemcpyHostToDevice, st_));
        CUDA_CHECK(cudaMemcpyAsync(pler_, pfh_ple_, (size_t)n * H * 2, cudaMemcpyHostToDevice, st_));
        if (mtpb_) CUDA_CHECK(cudaMemcpyAsync(mtok_, pfh_mt_, (size_t)n * 4, cudaMemcpyHostToDevice, st_));
        CUDA_CHECK(cudaMemcpyAsync(rbch_d_, rbch_h_, (size_t)nch * PFM * 4, cudaMemcpyHostToDevice, st_));
        CUDA_CHECK(cudaMemcpyAsync(segslot_d_, segslot_h_, PFSEG_MAX * 4, cudaMemcpyHostToDevice, st_));
        CUDA_CHECK(cudaMemcpyAsync(rsl_d_, rsl_h_, (size_t)n * 4, cudaMemcpyHostToDevice, st_));
        CUDA_CHECK(cudaMemcpyAsync(hsl_d_, hsl_h_, PFSEG_MAX * 4, cudaMemcpyHostToDevice, st_));
        bt_clear_y(n);
        comm_begin_unit(ctr_, st_);
        trunk_batch(n, sel);
        if (nend > 0) {
            CUDA_CHECK(cudaMemcpyAsync(pfmo_h_, otok_, (size_t)nend * 4, cudaMemcpyDeviceToHost, st_));
            if (mtpb_) CUDA_CHECK(cudaMemcpyAsync(pfmo_h_ + PFSEG_MAX, motok_, (size_t)nend * 4, cudaMemcpyDeviceToHost, st_));
        }
    });
    // the MTP chain rows of the prompt ends to their slots (qe_start_finish: rmin_load before the first drafts)
    if (mtpb_)
        for (int j = 0; j < nend; j++)
            CUDA_CHECK(cudaMemcpyAsync(Rmins_ + (size_t)hsl_h_[j] * RW, mhR_ + (size_t)j * RW, (size_t)RW * 4,
                                       cudaMemcpyDeviceToDevice, st_));
    CUDA_CHECK(cudaStreamSynchronize(st_));
    CUDA_CHECK(cudaGetLastError());
    for (int j = 0; j < nend; j++) {
        out[j] = pfmo_h_[j];
        draft[j] = mtpb_ ? pfmo_h_[PFSEG_MAX + j] : -1;
    }
    if (dfl_) dfl_multi_end(sg, nseg);  // [q35-dfl-ctx] each prompt's kept rows into its ring
    // back to the bound slot: its parameters (sampling counter), RoPE shift, state in the workspace; nothing pending
    pfm_ = false;
    con_ = con0;
    mtpb_ = false;
    pfs_now_ = false;
    xs_now_ = false;  // ([disk-tier-r5bfix] review N1)
    pfs_log();
    pfs_skip_ = false;
    pfdec_ = false;
    pf_ = false;
    pf_end_.clear();
    use(dec_);
    if (spslot_) CUDA_CHECK(cudaMemcpyAsync(sp_, spslot_ + cur_slot_, sizeof(SampleParams), cudaMemcpyDeviceToDevice, st_));
    if (mmcur_) {
        const int c[2] = {cur_slot_, mmdel_h_.empty() ? 0 : mmdel_h_.at(cur_slot_)};
        CUDA_CHECK(cudaMemcpyAsync(mmcur_, c, 8, cudaMemcpyHostToDevice, st_));
    }
    for (int j = 0; j < nseg; j++) set_slot_prev_m(sg[j].slot, 0);  // prefill rows are committed already
    CUDA_CHECK(cudaStreamSynchronize(st_));
    ws_ensure();
}

// MTP block over the rows of the last prefill_batch (its trunk residual rows are still in the batch R), chunk by chunk
void Worker::prefill_batch_mtp(const int* mtp_toks, int pos, int n, int* draft) {
    CUDA_CHECK(cudaSetDevice(dev_));
    CHECK(has_mtp_ && n >= 1 && n <= pfbn_, "flash prefill_batch_mtp n=%d", n);
    bt_want_ = prefill_borrow_tails(format_, n, pfbn_base_, false, pfs_ext_lent_) || lend_take(n);
    al_want_ = n > pfbn_mid_;
    CHECK(!al_want_ || al_room(pos + ctx_off_ + n), "flash: MTP batch of %d rows on the KV tails at context %lld", n, (long long)(pos + ctx_off_ + n));
    kv_pf_pe_cap_ = kv_pf_pe_cap(n);
    ec_tick(pos + n, 1);
    kv_pf_pe_cap_ = 0;
    bt_want_ = al_want_ = false;
    use(pfb_);
    pf_ = true;
    const unsigned sel = batch_sel(pos, n);
    memcpy(pfh_mt_, mtp_toks, (size_t)n * 4);
    const int nch = (n + PFM - 1) / PFM;
    const long long key = ((long long)sel << 24) | ((long long)n << 3) | ((long long)bt_taken_ << 22) | (1LL << 60);
    gprio_rows_ = 0;  // (MTP batch: no node priorities)
    run_cached(pbgraphs_, key, [&] {
        CUDA_CHECK(cudaMemcpyAsync(cposd_, cposh_, (size_t)2 * nch * 4, cudaMemcpyHostToDevice, st_));
        CUDA_CHECK(cudaMemcpyAsync(mtok_, pfh_mt_, (size_t)n * 4, cudaMemcpyHostToDevice, st_));
        bt_clear_y(n);
        comm_begin_unit(ctr_, st_);
        ll_idx_ = 0;
        int* const mpos0 = mposd_;
        float* const rs0 = Rsave_;
        for (int c = 0; c < nch; c++) {
            const int off = c * PFM, mc = std::min(PFM, n - off);
            mposd_ = cposd_ + 2 * c;
            Rsave_ = R_ + (size_t)off * RW;
            sel_on_ = (sel >> c) & 1;
            mtp_core(mc, false, mtok_ + off, motok_, nullptr);
        }
        mposd_ = mpos0;
        Rsave_ = rs0;
        CUDA_CHECK(cudaMemcpyAsync(pfh_out_ + 1, motok_, 4, cudaMemcpyDeviceToHost, st_));
    });
    CUDA_CHECK(cudaStreamSynchronize(st_));
    CUDA_CHECK(cudaGetLastError());
    *draft = pfh_out_[1];
    pf_ = false;
    use(dec_);
}

void Worker::prefill_mtp(const int* mtp_toks, int pos, int m, int* draft) {
    CUDA_CHECK(cudaSetDevice(dev_));
    CHECK(has_mtp_ && m >= 1 && m <= PFM, "flash prefill_mtp m=%d", m);
    bt_want_ = lend_take(m);  // review M5: mtp_core writes m rows into the mixer block (its lent tails stay taken)
    kv_pf_pe_cap_ = kv_pf_pe_cap(m);
    ec_tick(pos + m, 1);
    kv_pf_pe_cap_ = 0;
    bt_want_ = false;
    use(pfb_);
    pf_ = true;
    sel_on_ = pos + m > IDX_BUDGET + IDX_R - 1;
    pfh_pos_[0] = pos;
    memcpy(pfh_mt_, mtp_toks, (size_t)m * 4);
    const long long key = ((long long)m << 4) | (sel_on_ << 1) | ((long long)bt_taken_ << 49) | (1LL << 40);
    run_cached(pgraphs_, key, [&] {
        CUDA_CHECK(cudaMemcpyAsync(mposd_, pfh_pos_, 4, cudaMemcpyHostToDevice, st_));
        CUDA_CHECK(cudaMemcpyAsync(mtok_, pfh_mt_, (size_t)m * 4, cudaMemcpyHostToDevice, st_));
        comm_begin_unit(ctr_, st_);
        ll_idx_ = 0;
        mtp_core(m, false, mtok_, motok_, nullptr);
        CUDA_CHECK(cudaMemcpyAsync(pfh_out_ + 1, motok_, 4, cudaMemcpyDeviceToHost, st_));
    });
    CUDA_CHECK(cudaStreamSynchronize(st_));
    CUDA_CHECK(cudaGetLastError());
    *draft = pfh_out_[1];
    pf_ = false;
    use(dec_);
}

// One speculative step entirely on the device: verify rows vtok_ (last emitted token + k drafts) at posd_[0], accept
// the matching prefix, MTP over the k + 1 verify rows (draft 1 from the last accepted row), the draft chain, and
// the next step's inputs; emitted tokens -> em_ (host-mapped: [count, tokens...]).
// [r3-ledger] the step ledger around spec_body: phases and their floor resources (tools/qwen4/floor.json holds the
// floors of the latency-bound ones), the launch / capture / finish hooks. Every hook returns at once when QE_LEDGER is
// unset, and a body opens its mark list only when spec_launch asked for it (led_want_).
static void led_declare_flash() {
    static bool done = false;
    if (done) return;
    done = true;
    auto& L = qe_ledger::get();
#ifdef QE_Q35
    L.model("qwen4");
#else
    L.model("qfn");
#endif
    L.phase("step_input", "latency", "n-gram rows + embedding of the verify rows (k_ngram, k_embed)");
    L.phase("hc", "latency", "HC reads / writes (k_hcd_s, k_hcu, k_hc_mid_dec) incl. the PLE layer's rows");
    L.phase("attention_proj", "vram", "GDN in_proj + conv (+ a/b side join) and out_proj INT8 GEMVs");
    L.phase("attention_dn", "latency", "GDN recurrence k_dn_rec_d (+ fused out norm)");
    L.phase("attention_qsa", "vram", "QSA layer: qkv / o projections, indexer, attention");
    L.phase("router", "latency", "router k_route_f (GEMV + top-k + jobs)");
    L.phase("moe", "vram", "routed + shared experts k_moe_gu / k_moe_dn");
    L.phase("head", "vram", "final HC read + lm_head (INT4 screen + rescore) + argmax");
    L.phase("drafter", "vram", "accept + MTP draft chain or DFlash2 block (drafter layers + draft head)");
}

void Worker::led_launch_begin(const char* kind, int rows) {
    if (!qe_ledger::on()) return;
    led_declare_flash();
    led_.reserve(dev_, 1024);  // outside any capture: the captured lists keep their events
    led_kind_ = kind;
    led_rows_ = rows;
    led_want_ = true;
    led_body_.clear();
    led_t0_ = qe_ledger::now_ms();
}
void Worker::led_captured(cudaGraphExec_t ge) {
    if (!qe_ledger::on()) return;
    if (ge) led_g_[ge] = led_body_;
    else led_.destroy(led_body_);  // no graph: its capture's events are freed (a later capture takes new ones)
    led_body_.clear();
}
void Worker::led_launched(cudaGraphExec_t ge) {
    if (!qe_ledger::on()) return;
    led_want_ = false;
    if (led_has_ && led_pend_eager_) led_.release(led_pend_);  // (a step launched before the previous one finished)
    if (ge) {
        auto it = led_g_.find(ge);
        led_pend_ = it != led_g_.end() ? it->second : qe_ledger::Marks::List();
        led_pend_eager_ = false;
    } else {
        led_pend_ = led_body_;
        led_pend_eager_ = true;
    }
    led_body_.clear();
    led_has_ = true;
}
void Worker::led_finish(int n) {
    if (!qe_ledger::on() || !led_has_) return;
    led_has_ = false;
    auto& L = qe_ledger::get();
    const std::string kd = L.k(led_kind_);
    if (L.sample(kd + "@" + std::to_string(dev_) + "/" + std::to_string(p_.rank))) {  // (per worker: two may share a card)
        led_.collect(led_pend_, kd, dev_);
        if (p_.rank == 0) L.sampled(kd);
    }
    if (led_pend_eager_) led_.release(led_pend_);
    if (led_.dropped()) L.meta(("dropped_marks_gpu" + std::to_string(dev_)).c_str(), std::to_string(led_.dropped()));
    if (p_.rank == 0) L.step(kd, led_pend_eager_ ? 0.0 : gpu_ms_last_, qe_ledger::now_ms() - led_t0_, n, led_rows_);
}

void Worker::spec_body(int k, bool lookup, int kd) {
    // [r3-ledger] the step's mark list: opened here (inside the capture when there is one), closed at every return
    struct LedBody {
        Worker* w;
        explicit LedBody(Worker* x) : w(x) { if (w->led_want_ && !w->in_cond_) w->led_.open(w->st_); }
        ~LedBody() {
            if (!w->led_.is_open()) return;
            w->led_quiet_ = false;
            w->ledp("drafter");
            w->led_body_ = w->led_.close();
        }
    } led_body{this};
    const int m = k + 1;
    comm_begin_unit(ctr_, st_);
    if (lookup) k_vtok_lk<<<1, 32, 0, st_>>>(vtok_, lk_, k);  // drafts of the previous step's lookup
    if (ngp_.flags) {  // staged rows (table not pinned): ids -> host -> rows
        NgramDev g = ngp_;
        g.phase = 1;
        k_ngram<<<m, 256, 0, st_>>>(vtok_, hist2_, g, pler_);
        k_ngram_handoff<<<1, 32, 0, st_>>>(g, m * PLE_HEADS);
        g.phase = 2;
        k_ngram<<<m, 256, 0, st_>>>(vtok_, hist2_, g, pler_);
    } else
    k_ngram<<<m, 256, 0, st_>>>(vtok_, hist2_, ngp_, pler_);
    KCHK("k_ngram");
    vchain_ = true;  // verify rows (penalty: row i continues the sampled rows < i)
    trunk(m, vtok_);
    vchain_ = false;
    led_quiet_ = led_.is_open();  // [r3-ledger] the rest of the body is one "drafter" phase (closed by led_body)
    if (dfl_ref_) dfl_ref_rows(k + 1);  // [q35-dflash-build] debug: fixed-text acceptance
    k_accept<<<1, 32, 0, st_>>>(vtok_, otok_, k, posd_, mposd_, acc_, hist2_, em_);  // otok_: argmax or sampled rows
    KCHK("k_accept");
    if (sampling_) pen_commit(sp_, em_, posd_, st_);  // the emitted tokens end at the new position
    // [qfn-mtp-conf] MTP steps: the chain runs while the running product of the draft head's p(top-1) stays >= tau,
    // up to conf_kmax_ drafts (the count -> em_[MAXM + 1], the next launch's verify rows)
    if (dfl_mode_ == 1) {  // [q35-dflash-build] drafts from the DFlash2 block (MTP layer: K / V only)
        if (lk_on_ && lk_dfl_) {  // [q4-lk-dfl] lookup drafts for the next step too (history += this step's tokens)
            k_hist_add<<<1, 32, 0, st_>>>(hd_, hn_d_, em_, lkrg_);
            lk_scan_emit();
            KCHK("lookup");
        }
        dfl_mtpkv(m);
        dfl_next(k, kd);
        return;
    }
    const bool conf = conf_last_ && !lookup && kd < 0;  // (conf_last_: set by spec_launch for this launch)
    conf_head_ = conf;
    mtp_core(m, false, otok_, motok_, acc_);
    k_draft0<<<1, 32, 0, st_>>>(motok_, acc_, dr_);
    if (conf) {
        k_conf0<<<1, 32, 0, st_>>>(dconf_, acc_, cprod_, cgo_, em_, conf_tau_, conf_kmin_, conf_kmax_);
        for (int j = 1; j < conf_kmax_; j++)
            cond_if(cgo_, [&] {
                k_setpos<<<1, 1, 0, st_>>>(mposd_, posd_, j - 1);
                mtp_core(1, true, dr_ + j - 1, dr_ + j, nullptr);
                k_conf_upd<<<1, 32, 0, st_>>>(dconf_, cprod_, cgo_, em_, conf_tau_, j, conf_kmin_, conf_kmax_);
            });
        conf_head_ = false;
        k_next_conf<<<1, 32, 0, st_>>>(vtok_, otok_, acc_, dr_, em_);
        KCHK("k_next_conf");
    } else {
    conf_head_ = false;
    // lookup steps: no MTP draft chain (the fill's draft is enough for a k=1 step); constrained: kd drafts
    const int kc = lookup ? 1 : kd >= 0 ? kd : k;
    for (int j = 1; j < kc; j++) {
        k_setpos<<<1, 1, 0, st_>>>(mposd_, posd_, j - 1);
        mtp_core(1, true, dr_ + j - 1, dr_ + j, nullptr);
    }
    k_next<<<1, 32, 0, st_>>>(vtok_, otok_, acc_, dr_, kc, em_);
    KCHK("k_next");
    }
    // ([q4-lk-dfl] also the MTP-picked steps beside the drafter: dfl_mode_ 0 inside spec_launch's drafter branch)
    if (lk_on_ && (kd < 0 || (lk_dfl_ && dfl_mode_ == 0))) {  // lookup drafts for the next step (history += this step's tokens)
        k_hist_add<<<1, 32, 0, st_>>>(hd_, hn_d_, em_, lkrg_);
        lk_scan_emit();
        KCHK("lookup");
        if (lookup && lk_kfull_ > 1) lk_chain();
    }
}

// [qfn-mtp-conf] body() runs only when *flag != 0 (device): a conditional IF node in a captured step graph (body
// captured into it on the side stream, as lk_chain), eager: the host reads the flag after a sync. Every rank sees the
// same flag (computed from all-gathered values), so the collectives inside stay matched.
void Worker::cond_if(const int* flag, const std::function<void()>& body) {
    cudaStreamCaptureStatus cs;
    CUDA_CHECK(cudaStreamIsCapturing(st_, &cs));
    if (cs != cudaStreamCaptureStatusActive) {
        int v = 0;
        CUDA_CHECK(cudaMemcpyAsync(&v, flag, 4, cudaMemcpyDeviceToHost, st_));
        CUDA_CHECK(cudaStreamSynchronize(st_));
        if (v) body();
        return;
    }
    cudaGraph_t g;
    const cudaGraphNode_t* deps;
    size_t nd;
    CUDA_CHECK(cudaStreamGetCaptureInfo(st_, &cs, nullptr, &g, nullptr, nullptr, nullptr));
    cudaGraphConditionalHandle h;
    CUDA_CHECK(cudaGraphConditionalHandleCreate(&h, g, 0, 0));
    k_conf_cond<<<1, 32, 0, st_>>>(h, flag);
    CUDA_CHECK(cudaStreamGetCaptureInfo(st_, &cs, nullptr, &g, &deps, nullptr, &nd));
    cudaGraphNodeParams cp = {};
    cp.type = cudaGraphNodeTypeConditional;
    cp.conditional.handle = h;
    cp.conditional.type = cudaGraphCondTypeIf;
    cp.conditional.size = 1;
    cudaGraphNode_t node;
    CUDA_CHECK(cudaGraphAddNode(&node, g, deps, nullptr, nd, &cp));
    CUDA_CHECK(cudaStreamUpdateCaptureDependencies(st_, &node, nullptr, 1, cudaStreamSetCaptureDependencies));
    cudaGraph_t bg = cp.conditional.phGraph_out[0];
    cudaStream_t s0 = st_;
    st_ = lkst_;
    cudaStream_t ps0 = pfs_;
    if (!pfs2_) mkstream(&pfs2_, cudaStreamNonBlocking, 0);
    pfs_ = pfs2_;
    CUDA_CHECK(cudaStreamBeginCaptureToGraph(st_, bg, nullptr, nullptr, 0, cudaStreamCaptureModeThreadLocal));
    in_cond_ = true;  // inside a conditional body: no ledger marks (ledp, LedBody)
    body();
    CUDA_CHECK(cudaStreamEndCapture(st_, &bg));
    in_cond_ = false;
    {
        size_t nb = 0;
        if (cudaGraphGetNodes(bg, nullptr, &nb) == cudaSuccess) gextra_nodes_ += nb;
        else (void)cudaGetLastError();
    }
    st_ = s0;
    pfs_ = ps0;
}

// after a lookup step: the MTP chain (drafts 2..kfull) for the next step, only if it is an MTP step. In a captured
// step graph a conditional node decides on the device (k_lk_cond); eager: the host reads the lookup result.
void Worker::lk_chain() {
    auto chain = [&]() {
        for (int j = 1; j < lk_kfull_; j++) {
            k_setpos<<<1, 1, 0, st_>>>(mposd_, posd_, j - 1);
            mtp_core(1, true, dr_ + j - 1, dr_ + j, nullptr);
        }
        k_next<<<1, 32, 0, st_>>>(vtok_, otok_, acc_, dr_, lk_kfull_, em_);
        KCHK("lk chain");
    };
    cudaStreamCaptureStatus cs;
    CUDA_CHECK(cudaStreamIsCapturing(st_, &cs));
    if (cs != cudaStreamCaptureStatusActive) {
        CUDA_CHECK(cudaStreamSynchronize(st_));
        if (em_h_[MAXM + 2] == 0) chain();
        return;
    }
    cudaGraph_t g;
    const cudaGraphNode_t* deps;
    size_t nd;
    CUDA_CHECK(cudaStreamGetCaptureInfo(st_, &cs, nullptr, &g, nullptr, nullptr, nullptr));
    cudaGraphConditionalHandle h;
    CUDA_CHECK(cudaGraphConditionalHandleCreate(&h, g, 0, 0));
    k_lk_cond<<<1, 32, 0, st_>>>(h, lk_);
    CUDA_CHECK(cudaStreamGetCaptureInfo(st_, &cs, nullptr, &g, &deps, nullptr, &nd));
    cudaGraphNodeParams cp = {};
    cp.type = cudaGraphNodeTypeConditional;
    cp.conditional.handle = h;
    cp.conditional.type = cudaGraphCondTypeIf;
    cp.conditional.size = 1;
    cudaGraphNode_t node;
    CUDA_CHECK(cudaGraphAddNode(&node, g, deps, nullptr, nd, &cp));
    CUDA_CHECK(cudaStreamUpdateCaptureDependencies(st_, &node, nullptr, 1, cudaStreamSetCaptureDependencies));
    cudaGraph_t body = cp.conditional.phGraph_out[0];
    cudaStream_t s0 = st_;
    st_ = lkst_;
    // the side branches (pfs_) of the outer capture stay in it until it ends: the body gets its own side stream
    // (joining pfs_ here failed with cudaErrorStreamCaptureMerge)
    cudaStream_t ps0 = pfs_;
    if (!pfs2_) mkstream(&pfs2_, cudaStreamNonBlocking, 0);
    pfs_ = pfs2_;
    CUDA_CHECK(cudaStreamBeginCaptureToGraph(st_, body, nullptr, nullptr, 0, cudaStreamCaptureModeThreadLocal));
    in_cond_ = true;  // inside a conditional body: no ledger marks (ledp, LedBody)
    chain();
    CUDA_CHECK(cudaStreamEndCapture(st_, &body));
    in_cond_ = false;
    {  // the body is instantiated with the outer graph but not reachable through the runtime API: counted for its
       // estimate here (review F3)
        size_t nb = 0;
        if (cudaGraphGetNodes(body, nullptr, &nb) == cudaSuccess) gextra_nodes_ += nb;
        else (void)cudaGetLastError();
    }
    st_ = s0;
    pfs_ = ps0;
}

