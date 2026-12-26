// Flash-Next / Qwen4 engine: multimodal rows, lookup history, speculative steps, NF sites, forward, PP hops. Lines 12817-13479 of flash.cu before the R5 split.
// Holds: mm_init, set_image_table, set_rope_slot / set_rope_chunk, set_history, k_lk_agree, lk_scan_emit, corpus_add, spec_init / spec_step / spec_launch* / spec_finish, nfs / nf_check, forward_mtp, forward, k_pp_*, pp_io, hop_in / hop_out, pp_in_rows / pp_out_rows, kv_arrays, dn_state, dump_resid.
// A piece of engine.cu, included there inside namespace flash (after prefill_multi.cuh); not a standalone file.
// ---- multimodal prompts (g_img: kernels/attention_rope.cuh, MmPos: engine.h)
void Worker::mm_init(int ns) {
    CUDA_CHECK(cudaSetDevice(dev_));
    mmcur_ = (int*)dalloc(2 * 4);
    mmdel_ = (int*)dalloc((size_t)ns * 4);
    mmtab_rows_ = pfbn_ + 8;  // a prefill chunk (<= pf_batch() rows) + the 3 rows before it (pooled indexer keys)
    mmtab_ = (int*)dalloc((size_t)(3 + 3 * mmtab_rows_) * 4);
    CUDA_CHECK(cudaMemset(mmcur_, 0, 2 * 4));
    CUDA_CHECK(cudaMemset(mmdel_, 0, (size_t)ns * 4));
    const int hdr[3] = {0, 0, -1};
    CUDA_CHECK(cudaMemcpy(mmtab_, hdr, sizeof hdr, cudaMemcpyHostToDevice));
    mmdel_h_.assign(ns, 0);
    mmtab_slot_ = -1;
    mm_.cur = mmcur_;  // (a kernel argument, never a per-card variable: the workers of a card would overwrite each other's)
    mm_.del = mmdel_;
    mm_.tab = mmtab_;
}
void Worker::set_image_table(const bf16* t) {
    CUDA_CHECK(cudaSetDevice(dev_));
    CUDA_CHECK(cudaStreamSynchronize(st_));
    CUDA_CHECK(cudaMemcpyToSymbol(g_img, &t, sizeof t));
}
void Worker::set_rope_slot(int s, int delta) {
    CUDA_CHECK(cudaSetDevice(dev_));
    if (mmdel_h_.at(s) == delta) return;
    mmdel_h_[s] = delta;
    CUDA_CHECK(cudaMemcpyAsync(mmdel_ + s, &mmdel_h_[s], 4, cudaMemcpyHostToDevice, st_));
    if (s == cur_slot_) {
        const int c[2] = {s, delta};
        CUDA_CHECK(cudaMemcpyAsync(mmcur_, c, 8, cudaMemcpyHostToDevice, st_));
    }
    CUDA_CHECK(cudaStreamSynchronize(st_));
}
void Worker::set_rope_chunk(int s, int i0, int m, const int* r3) {
    CUDA_CHECK(cudaSetDevice(dev_));
    if (!r3) {
        if (mmtab_slot_ != s) return;
        const int hdr[3] = {0, 0, -1};
        CUDA_CHECK(cudaMemcpyAsync(mmtab_, hdr, sizeof hdr, cudaMemcpyHostToDevice, st_));
        CUDA_CHECK(cudaStreamSynchronize(st_));
        mmtab_slot_ = -1;
        return;
    }
    const int a = std::max(0, i0 - 3), rows = i0 + m - a;
    CHECK(rows <= mmtab_rows_, "flash: multimodal chunk of %d rows (table %d)", rows, mmtab_rows_);
    std::vector<int> v(3 + 3 * (size_t)rows);
    v[0] = rows;
    v[1] = a;
    v[2] = s;
    std::copy(r3 + 3 * (size_t)a, r3 + 3 * (size_t)(i0 + m), v.begin() + 3);
    CUDA_CHECK(cudaMemcpyAsync(mmtab_, v.data(), v.size() * 4, cudaMemcpyHostToDevice, st_));
    CUDA_CHECK(cudaStreamSynchronize(st_));
    mmtab_slot_ = s;
}

void Worker::set_history(const int* ids, int n, int kfull) {
    if (p_.pp()) return;
    CUDA_CHECK(cudaSetDevice(dev_));
    if (!lk_on_) return;
    CHECK(lk_kfull_ < 0 || lk_kfull_ == kfull, "flash lookup: MTP k changed (%d -> %d)", lk_kfull_, kfull);
    lk_kfull_ = kfull;
    std::vector<int> hv;
    if (std::any_of(ids, ids + n, [](int t) { return t >= kImgToken; })) {  // image rows: <|image_pad|> (never drafted)
        hv.assign(ids, ids + n);
        for (int& t : hv) t = dev_tok(t);
        ids = hv.data();
    }
    CUDA_CHECK(cudaMemcpy(hd_, ids, (size_t)n * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(hn_d_, &n, 4, cudaMemcpyHostToDevice));
    {
        int rg[2] = {0, 0};
        for (int i = 0; i < n; i++) lk_region_tok(ids[i], rg);
        CUDA_CHECK(cudaMemcpy(lkrg_, rg, 8, cudaMemcpyHostToDevice));
    }
    if (lk_dfl_ && lkgate_h_) *lkgate_h_ = lkad_[cur_slot_].first > 0;  // [q4-lk-dfl-adapt] this slot's back-off for the scan below (review M1: a resync keeps it)
    CUDA_CHECK(cudaMemsetAsync(lkbest_, 0, 8, st_));
    if (lkbestc_) CUDA_CHECK(cudaMemsetAsync(lkbestc_, 0, 8, st_));
    lk_scan_emit();
    CUDA_CHECK(cudaStreamSynchronize(st_));
}

// rank 0's lookup result (count + drafts) into lk_ on every rank; counts the calls where a rank's own result differed
__global__ void k_lk_agree(const float* __restrict__ all, int n, int ngpu, int* __restrict__ lk, unsigned* __restrict__ diff) { QE_IDLE_PROBE_SITE;
    const int i = threadIdx.x;
    bool d = false;
    if (i < n) {
        const unsigned v0 = __float_as_uint(all[i]);
        for (int g = 1; g < ngpu; g++) d |= __float_as_uint(all[(size_t)g * n + i]) != v0;
        lk[i] = (int)v0;
    }
    if (__any_sync(0xffffffffu, d) && i == 0) atomicAdd(diff, 1u);
}
void Worker::lk_scan_emit() {
    k_lk_scan<<<std::min(512, (max_ctx_ + 255) / 256), 256, 0, st_>>>(hd_, hn_d_, lkbest_);
    // FLASH_CORPUS_MIN: shortest corpus match used (default 12)
    static const int cmin = env_int("FLASH_CORPUS_MIN", 12);
    if (cd_) k_lk_scan_c<<<std::min(1024, (ccap_ + 255) / 256), 256, 0, st_>>>(cd_, cn_d_, hd_, hn_d_, lkbestc_);
    // [q4-lk-dfl] beside the DFlash2 drafter only long matches draft (mmin = hi), and only when at least FLASH_LK_DFL_MIN
    // drafts follow the match (review M2: a periodic or nearly-ended source gives a few drafts; the block does better)
    const bool ld = lk_dfl_ && dfl_;
    k_lk_emit<<<1, 32, 0, st_>>>(hd_, hn_d_, lkbest_, ld ? lk_dfl_hi_ : lk_mmin_, lk_llo_, ld ? lk_dfl_hi_ : lk_hi_, lk_lmax_, lk_,
                                 em_ + MAXM + 2, lkrg_, nullptr, cd_, lkbestc_, cmin, ld ? lk_dfl_min_ : 0,
                                 ld ? lkgate_d_ : nullptr, lk_dfl_hil_, ld ? lk_dfl_ctx_ : 0);
    // one lookup result on every rank (decode hang seen in testing): the step graph branches on lk_[0] on each device (k_lk_cond:
    // the MTP draft chain, whose collectives every rank must enter) and k_vtok_lk builds the next verify rows from
    // lk_[1..]; a rank whose lookup differed (e.g. a corpus update landing between ranks) skipped the chain while the
    // others spun on its exchanges. All ranks take rank 0's lk_. The em_ copy only rank 0's host reads.
    if (p_.ngpu > 1) {
        if (!lkall_) {
            lkall_ = (float*)dalloc((size_t)p_.ngpu * kLkWords * 4);
            CUDA_CHECK(cudaHostAlloc((void**)&lkdiff_, 4, cudaHostAllocMapped));
            *lkdiff_ = 0;
        }
        allgather_small(reinterpret_cast<const float*>(lk_), kLkWords, lkall_, comm_, p_.rank, ctr_, st_);
        k_lk_agree<<<1, 32, 0, st_>>>(lkall_, kLkWords, p_.ngpu, lk_, lkdiff_);
    }
}

// ring of answers: an answer that does not fit the rest of the buffer starts again at 0 (the oldest are overwritten;
// the separator after it keeps a match from running into what is left of them)
void Worker::corpus_add(const int* ids, int n) {
    if (!cd_ || n <= 0) return;
    CUDA_CHECK(cudaSetDevice(dev_));
    if (n > ccap_ - 1) ids += n - (ccap_ - 1), n = ccap_ - 1;
    lkb::Ring rg{ccap_, cpos_, cfill_, cwrapped_};
    const int wpos = rg.begin(n);
    // on the work stream (decode hang seen in testing): a plain cudaMemcpy ran unordered with a step graph in flight (the
    // lookahead keeps one queued), which reads the corpus in k_lk_scan_c; the ranks saw the answer at different moments
    // and took different branches of the device-side lookup conditional. Pageable sources: the async copy returns once
    // they are staged; the step after it sees the corpus on every rank.
    std::vector<int> v(ids, ids + n);
    v.push_back(-1);
    CUDA_CHECK(cudaMemcpyAsync(cd_ + wpos, v.data(), v.size() * 4, cudaMemcpyHostToDevice, st_));
    rg.end(n);
    cpos_ = rg.pos, cfill_ = rg.fill, cwrapped_ = rg.wrapped;
    const int cw[2] = {rg.head(), rg.size_word()};
    CUDA_CHECK(cudaMemcpyAsync(cn_d_, cw, 8, cudaMemcpyHostToDevice, st_));
    CUDA_CHECK(cudaStreamSynchronize(st_));  // (the size words' host source is a local)
}

void Worker::spec_init(int last_tok, const int* drafts, int k, int pos, int commit, int h1, int h0) {
    CUDA_CHECK(cudaSetDevice(dev_));
    dfl_svm_.erase(cur_slot_);  // [park-lossless]
    dfl_kv_ = k;  // [q35-dflash-build] (the drafts' producer is not known here: the first step is no rate sample)
    dfl_prev_mode_ = -1;
    dfl_launch_.clear();
    std::vector<int> v = {last_tok};
    v.insert(v.end(), drafts, drafts + k);
    // [q4-tc-batch] (review L7 check) on the work stream: a plain cudaMemcpy runs on the legacy stream, unordered with
    // st_ (non-blocking); after sv_load's queued stash copies (a slot whose last step was batched, qe_trim) the stash's
    // {pos, commit} landed after these writes and the next step committed the undone row again
    CUDA_CHECK(cudaMemcpyAsync(vtok_, v.data(), v.size() * 4, cudaMemcpyHostToDevice, st_));
    const int pp[2] = {pos, commit};
    CUDA_CHECK(cudaMemcpyAsync(posd_, pp, 8, cudaMemcpyHostToDevice, st_));
    spos_ = pos;
    const int hh[2] = {dev_tok(h0), dev_tok(h1)};  // [t - 2, t - 1] committed tokens before the first verify row
    CUDA_CHECK(cudaMemcpyAsync(hist2_, hh, 8, cudaMemcpyHostToDevice, st_));
    CUDA_CHECK(cudaStreamSynchronize(st_));  // (pageable sources)
}

int Worker::spec_step(int k, int* emitted, bool lookup) {
    spec_launch(k, lookup);
    return spec_finish(emitted);
}

// a launched step that is not wanted (the reply ended before it): wait for it, keep nothing. It committed the rows
// of the step before it (deferred commit), so nothing is pending afterwards; its own rows are never committed.
void Worker::spec_discard() {
    CUDA_CHECK(cudaSetDevice(dev_));
    dfl_launch_.clear();  // [q35-dflash-build] (spec_init comes before the next step)
    CUDA_CHECK(cudaStreamSynchronize(st_));
    CUDA_CHECK(cudaGetLastError());
    nf_check("dropped step", spos_);  // its rows' guard flags belong to this slot, not to the next launch
    prev_m_ = 0;
    ht_tl_[2] = 0;  // (FLASH_HOSTT: the dropped step is no sample, and the next one has no previous finish: review L5)
    ht_fin_ = 0;
}

// [park-lossless] what a step launched ahead advances before anyone wants it: the verify row with its drafts, position,
// committed pair, sampling counter, the drafter's draft count and mode. ahead_save before the launch (stream-ordered copies);
// ahead_restore after spec_discard puts them back with nothing pending (the dropped step committed the rows before it), so the
// step that runs instead verifies the same drafts with the same random numbers
__global__ void k_ahead_save(int* __restrict__ abk, const int* __restrict__ vtok, const int* __restrict__ posd,
                             const int* __restrict__ hist2, const int* __restrict__ sp_cnt) { QE_IDLE_PROBE_SITE;
    for (int i = threadIdx.x; i < MAXM; i += blockDim.x) abk[i] = vtok[i];
    if (threadIdx.x < 2) {
        abk[MAXM + threadIdx.x] = posd[threadIdx.x];
        abk[MAXM + 2 + threadIdx.x] = hist2[threadIdx.x];
        abk[MAXM + 4 + threadIdx.x] = sp_cnt[threadIdx.x];
    }
}
void Worker::ahead_save() {
    CUDA_CHECK(cudaSetDevice(dev_));
    k_ahead_save<<<1, 64, 0, st_>>>(abk_, vtok_, posd_, hist2_,
                                    reinterpret_cast<const int*>(reinterpret_cast<const char*>(sp_) + offsetof(SampleParams, counter)));
    abk_kv_ = dfl_kv_, abk_mode_ = dfl_prev_mode_, abk_pos_ = spos_;
}
void Worker::ahead_restore() {
    CUDA_CHECK(cudaSetDevice(dev_));
    CHECK(abk_, "flash: a dropped step without saved rows");
    CUDA_CHECK(cudaMemcpyAsync(vtok_, abk_, MAXM * 4, cudaMemcpyDeviceToDevice, st_));
    CUDA_CHECK(cudaMemcpyAsync(posd_, abk_ + MAXM, 4, cudaMemcpyDeviceToDevice, st_));
    CUDA_CHECK(cudaMemsetAsync(posd_ + 1, 0, 4, st_));  // nothing pending to commit
    CUDA_CHECK(cudaMemcpyAsync(hist2_, abk_ + MAXM + 2, 8, cudaMemcpyDeviceToDevice, st_));
    CUDA_CHECK(cudaMemcpyAsync((char*)sp_ + offsetof(SampleParams, counter), abk_ + MAXM + 4, 8, cudaMemcpyDeviceToDevice, st_));
    CUDA_CHECK(cudaStreamSynchronize(st_));
    dfl_kv_ = abk_kv_, dfl_prev_mode_ = abk_mode_, spos_ = abk_pos_;
    dfl_launch_.clear();
    sv_live_ = true;
}

void Worker::spec_launch(int k, bool lookup) {
    if (dfl_ && (!lookup || lk_dfl_)) {  // [q35-dflash-build] verify the drafts in vtok_, draft with the picked mode
        // [q4-lk-dfl] a lookup step: verify the k lookup drafts (k_vtok_lk), then draft the next step as any step does
        tp_stamp();
        dpath_use(0);
        CUDA_CHECK(cudaSetDevice(dev_));
        const int mode = dfl_pick();
        // k caps the verified drafts (reply limit / context end; fewer than the drafts present is always valid)
        const int kv = lookup ? k : std::max(0, std::min(dfl_kv_, k)), kd = mode ? dfl_b_ - 1 : dfl_mtpk_;
        dfl_tr_step(kv + 1);  // ([q35-dfl-rev M6] the verify rows go to the tap ring in either mode)
        if (mode == 1) {
            // [q35-dfl-rev M6] the ring is bound only for a DFlash2 step (an MTP step never reads it: no store copies)
            if (cur_slot_ != dfl_slot_) dfl_bind(cur_slot_, spos_);  // (the ring held another conversation; [q35-dfl-ctx] this one's back)
            dfl_catchup();  // rows of MTP-drafted steps into the drafter's ring
            dfl_dirty();    // (the step's ring pass writes rows inside its graph)
        }
        conf_last_ = false;
        static const bool ec_late_dfl = env_int("FLASH_EC_LATE", 1) != 0;
        ec_tick(spos_ + kv + kd + 2, 0, !ec_late_dfl);
        sel_on_ = spos_ + kv + kd + 2 > IDX_BUDGET + IDX_R - 1;
        static const bool graphs = env_int("FLASH_GRAPH", 1);
        if (lk_dfl_ && lkgate_h_) *lkgate_h_ = lkad_[cur_slot_].first > 0;  // [q4-lk-dfl-adapt] backing off: no lookup drafts this step
        dfl_mode_ = mode;
        if (qe_ledger::on()) led_launch_begin(lookup ? (mode ? "dfl_lookup" : "mtp_lookup") : mode ? "dfl" : "mtp", kv + 1);  // [r3-ledger] (kind: drafter mode)
        if (!graphs) {
            spec_body(kv, lookup, kd);
            led_launched(nullptr);
            if (ec_late_dfl) ec_admit_late(ec_maxcopy_);
        } else {
            const long long key = (1LL << 40) | ((long long)lookup << 41) | ((long long)sampling_ << 20) | ((long long)sel_on_ << 16) |
                                  ((long long)mode << 24) | ((long long)kv << 8) | kd;
            cudaGraphExec_t& ge = cgraph_[key];
            if (!ge && !graph_skip() && !graph_refused(&ge)) {
                cudaGraph_t g;
                CUDA_CHECK(cudaStreamBeginCapture(st_, cudaStreamCaptureModeThreadLocal));
                spec_body(kv, lookup, kd);
                CUDA_CHECK(cudaStreamEndCapture(st_, &g));
                inst_graph(&ge, g, "spec-dfl");
                CUDA_CHECK(cudaGraphDestroy(g));
                led_captured(ge);
            }
            // [q35-dfl-rev L9] own events when none exist yet
            if (!ev0_) {
                if (!dfl_ev_[0]) { CUDA_CHECK(cudaEventCreate(&dfl_ev_[0])); CUDA_CHECK(cudaEventCreate(&dfl_ev_[1])); }
                ev0_ = dfl_ev_[0];
                ev1_ = dfl_ev_[1];
            }
            CUDA_CHECK(cudaEventRecord(ev0_, st_));
            const bool gl = ge && launch_graph(ge);
            if (!gl) spec_body(kv, lookup, kd);
            CUDA_CHECK(cudaEventRecord(ev1_, st_));
            led_launched(gl ? ge : nullptr);  // [r3-ledger]
            if (ec_late_dfl) ec_admit_late(ec_maxcopy_);
        }
        dfl_mode_ = -1;
        // ([q4-lk-dfl] a lookup step verified lookup drafts: kLkStep in place of the drafts' mode, no rate sample)
        dfl_launch_.push_back({mode, lookup ? kLkStep : dfl_prev_mode_});
        dfl_prev_mode_ = mode;
        dfl_lkv_ = kv;
        dfl_kv_ = kd;  // ([q4-dfl-adapt] a DFlash2 step: the block's pick replaces it at the finish, dfl_account)
        return;
    }
    tp_stamp();  // [q4cp-smres] (review M2: graph or eager)
    mtpconf_mark("S", k);
    dpath_use(0);  // (single-sequence decode path; no-op inside a batched step)
    CHECK(!p_.pp(), "flash: pipeline stages run batched steps (batch_launch) only, not %s", "the single-sequence device loop");
    CUDA_CHECK(cudaSetDevice(dev_));
    const bool ht = ht_on() && p_.rank == 0;
    if (ht) ht_tl_[0] = ht_now();
    conf_last_ = conf_on_ && !lookup && k >= conf_kmin_;  // (a requested k below kmin keeps the fixed chain)
    const int kc = conf_last_ ? std::max(k, conf_kmax_) : k;  // (the chain of a confidence step runs up to kmax drafts)
    ht_spec_ = ht;
    const int sp = spos_;
    static const bool ec_late = env_int("FLASH_EC_LATE", 1) != 0;
    ec_tick(sp + k + kc + 2, 0, !ec_late);
    ht_spec_ = false;
    if (ht) ht_tl_[1] = ht_now();
    static const bool graphs = env_int("FLASH_GRAPH", 1);
    if (qe_ledger::on()) led_launch_begin(lookup ? "mtp_lookup" : "mtp", k + 1);  // [r3-ledger]
    if (!graphs) {
        sel_on_ = sp + k + kc + 2 > IDX_BUDGET + IDX_R - 1;  // (as the graph path; qfn_confk review L5: eager conf-off steps kept a stale value)
        spec_body(k, lookup);
        led_launched(nullptr);
        if (ec_late) ec_admit_late(ec_maxcopy_);
    } else {
        sel_on_ = sp + k + kc + 2 > IDX_BUDGET + IDX_R - 1;  // verify rows and the draft chain of this step
        cudaGraphExec_t& ge = sgraph_[sampling_][sel_on_][lookup][k];
        if (!ge && !graph_skip() && !graph_refused(&ge)) {
            cudaGraph_t g;
            CUDA_CHECK(cudaStreamBeginCapture(st_, cudaStreamCaptureModeThreadLocal));
            spec_body(k, lookup);
            CUDA_CHECK(cudaStreamEndCapture(st_, &g));
            inst_graph(&ge, g, "spec");  // OOM: drops every cached graph and retries, else no graph (kv_seq.cu)
            CUDA_CHECK(cudaGraphDestroy(g));
            led_captured(ge);  // [r3-ledger]
        }
        if (!ev0_) { CUDA_CHECK(cudaEventCreate(&ev0_)); CUDA_CHECK(cudaEventCreate(&ev1_)); }
        CUDA_CHECK(cudaEventRecord(ev0_, st_));
        const bool gl = ge && launch_graph(ge);
        if (!gl) spec_body(k, lookup);  // no graph (out of memory): the same kernels eagerly
        CUDA_CHECK(cudaEventRecord(ev1_, st_));
        led_launched(gl ? ge : nullptr);  // [r3-ledger]
        if (ht) {
            if (!htev_[0]) { CUDA_CHECK(cudaEventCreate(&htev_[0])); CUDA_CHECK(cudaEventCreate(&htev_[1])); }
            CUDA_CHECK(cudaEventRecord(htev_[ht_i_], st_));  // = this step's end (after ev1_)
            ht_tl_[2] = ht_now();
        }
        if (ec_late) ec_admit_late(ec_maxcopy_);
    }
}

void Worker::spec_launch_con(int kv, int kd) {
    tp_stamp();  // [q4cp-smres] (review M2: graph or eager)
    conf_last_ = false;
    dpath_use(0);  // (single-sequence decode path; no-op inside a batched step)
    CUDA_CHECK(cudaSetDevice(dev_));
    static const bool ec_late = env_int("FLASH_EC_LATE", 1) != 0;
    ec_tick(spos_ + 2 * std::max(kv, kd) + 2, 0, !ec_late);
    static const bool graphs = env_int("FLASH_GRAPH", 1);
    sel_on_ = spos_ + 2 * std::max(kv, kd) + 2 > IDX_BUDGET + IDX_R - 1;
    if (!graphs || lp_on()) {  // (logprobs: the copy's host buffer is per slot, the graphs are not)
        spec_body(kv, false, kd);
        if (ec_late) ec_admit_late(ec_maxcopy_);
        return;
    }
    const long long key = ((long long)sampling_ << 20) | ((long long)sel_on_ << 16) | ((long long)kv << 8) | kd;
    cudaGraphExec_t& ge = cgraph_[key];
    if (!ge && !graph_skip() && !graph_refused(&ge)) {
        cudaGraph_t g;
        CUDA_CHECK(cudaStreamBeginCapture(st_, cudaStreamCaptureModeThreadLocal));
        spec_body(kv, false, kd);
        CUDA_CHECK(cudaStreamEndCapture(st_, &g));
        inst_graph(&ge, g, "spec-con");
        CUDA_CHECK(cudaGraphDestroy(g));
    }
    if (!ev0_) { CUDA_CHECK(cudaEventCreate(&ev0_)); CUDA_CHECK(cudaEventCreate(&ev1_)); }
    CUDA_CHECK(cudaEventRecord(ev0_, st_));
    if (!(ge && launch_graph(ge))) spec_body(kv, false, kd);
    CUDA_CHECK(cudaEventRecord(ev1_, st_));
    if (ec_late) ec_admit_late(ec_maxcopy_);
}

int Worker::spec_finish(int* emitted) {
    CUDA_CHECK(cudaSetDevice(dev_));
    cudaEvent_t f0 = ev0_, f1 = ev1_;
    CUDA_CHECK(cudaStreamSynchronize(st_));
    CUDA_CHECK(cudaGetLastError());
    if (f0) {
        float ms;
        CUDA_CHECK(cudaEventElapsedTime(&ms, f0, f1));
        gpu_ms_last_ = ms;
        if (keep_gpu_ms_) gpu_ms_.push_back(ms);  // [f1-gpums] flash_run only
    }
    bool ht_rec = false;  // (FLASH_HOSTT: this step's launch recorded its end event, htev_[ht_i_])
    if (ht_on() && p_.rank == 0 && htev_[0] && ht_tl_[2] > 0) {
        ht_rec = true;
        // phases: [0] previous finish return -> this launch entry, [1] ec_tick, [2] graph launch, [3] launch return ->
        // sync return (GPU busy), [4] GPU idle from the previous step's end to this step's start (events)
        const double ts = ht_now();
        if (ht_fin_ > 0) {
            ht_t_[0] += ht_tl_[0] - ht_fin_;
            ht_t_[1] += ht_tl_[1] - ht_tl_[0];
            ht_t_[2] += ht_tl_[2] - ht_tl_[1];
            ht_t_[3] += ts - ht_tl_[2];
            float gi;
            CUDA_CHECK(cudaEventElapsedTime(&gi, htev_[ht_i_ ^ 1], ev0_));
            ht_t_[4] += gi * 1e3;
            if (++ht_n_ % 50 == 0)
            {
                fprintf(stderr, "[hostt] %d steps, mean us: finish->launch %.1f, ec_tick %.1f, graph launch %.1f, launch->sync %.1f, GPU idle %.1f\n",
                        ht_n_, ht_t_[0] / ht_n_, ht_t_[1] / ht_n_, ht_t_[2] / ht_n_, ht_t_[3] / ht_n_, ht_t_[4] / ht_n_);
                const double d = std::max(1, ht_en_);
                fprintf(stderr, "[hostt] ec_tick %d calls, mean us: vram/kv %.1f, collect %.1f, landed %.1f, bound %.1f, admit %.1f, table H2D %.1f (%d dirty), copies %.1f\n",
                        ht_en_, ht_e_[0] / d, ht_e_[1] / d, ht_e_[2] / d, ht_e_[3] / d, ht_e_[4] / d, ht_e_[5] / d, ht_dirty_, ht_e_[6] / d);
            }
        }
        ht_i_ ^= 1;
        ht_tl_[2] = 0;
    }
    const int n = em_h_[0];
    for (int i = 0; i < n; i++) emitted[i] = em_h_[1 + i];
    nf_check("spec step", spos_);
    led_finish(n);  // [r3-ledger] (after the sync above)
    spos_ += n;
    if (dfl_ && !dfl_launch_.empty()) dfl_account(n);
    mtpconf_mark("A", n);
    // (FLASH_HOSTT, issue #145) the next step's sample (phases [0]-[4]; the GPU-idle phase reads this step's end event,
    // htev_[ht_i_ ^ 1] after the turn above) needs a step that recorded one; any other step leaves no finish time, so the
    // next step is no sample. DFlash2, constrained and FLASH_GRAPH=0 steps
    // record none: a finish time after one of them made the next recorded step read a never-recorded event
    // (cudaEventElapsedTime: cudaErrorInvalidResourceHandle, the process ended)
    if (ht_on() && p_.rank == 0) ht_fin_ = ht_rec ? ht_now() : 0;
    return n;
}

// guard: the lm_head input of a launch had non-finite values (the logits would be garbage): log it (stderr), once per
// new count, and return the flagged rows. NaN / Inf only, finite garbage passes. FLASH_GUARD=1 (default): the caller
// fails the sequences of those rows (capi.cpp: the request gets an error, its conversation is dropped, the
// server goes on), 2: log only (debugging), 3: abort the process (the old behaviour), 0: off.
__global__ void k_nf_site_poison(void* p, int kind) {  // FLASH_NF_SITES_TEST: one NaN at the site's first element
    if (kind == 0) *reinterpret_cast<float*>(p) = __int_as_float(0x7fc00000);
    else if (kind == 1) *reinterpret_cast<unsigned short*>(p) = 0x7fc0;
    else *reinterpret_cast<unsigned short*>(p) = 0x7e00;
}
void Worker::nfs(const void* p, size_t n, int kind, int site) {
    if (!nfs_d_ || !p || !n) return;
    const unsigned li = nfs_li_ < 0 ? (unsigned)LAYERS : (unsigned)nfs_li_;
    static const int test = env_int("FLASH_NF_SITES_TEST", -1);  // (test: poison layer*64+site once, to check the report)
    static bool poisoned = false;
    if (test >= 0 && !poisoned && (int)(li * 64u + (unsigned)site) == test) {
        poisoned = true;
        k_nf_site_poison<<<1, 1, 0, st_>>>(const_cast<void*>(p), kind);
    }
    k_nf_site<<<32, 256, 0, st_>>>(p, n, kind, li * 64u + (unsigned)site, nfs_d_);
}
// site names (code % 64); layer = code / 64 (LAYERS = the MTP block, LAYERS + 1 = before the first layer)
static const char* nfs_name(int s) {
    switch (s) {
        case 1: return "PLE key proj out"; case 2: return "PLE value proj out"; case 3: return "residual after PLE";
        case 4: return "mixer input x (hc_read hca)"; case 5: return "mixer out (part, before hc_write)";
        case 6: return "residual after mixer"; case 7: return "MoE input x (hc_read hcm)"; case 8: return "router logits";
        case 9: return "MoE out (part, before hc_write)"; case 10: return "residual after MoE";
        case 11: return "GDN in-proj out (proj)"; case 12: return "GDN conv out"; case 13: return "GDN a/b proj out";
        case 14: return "GDN recurrence out (o)"; case 15: return "GDN out-proj input (ab, bf16)";
        case 21: return "QSA qkv proj out (proj)"; case 22: return "QSA attention out (ab, bf16, o-proj input)";
        case 31: return "MTP fc_embedding out"; case 32: return "MTP fc_hidden out"; case 33: return "MTP combined residual";
        case 34: return "MTP input embedding (en)"; case 35: return "MTP input hidden (hn)"; case 40: return "embedding";
        default: return "?";
    }
}
void Worker::nfs_report(const char* what, int pos) {
    if (!nfs_h_) return;
    const unsigned c = ((volatile unsigned*)nfs_h_)[0], hits = ((volatile unsigned*)nfs_h_)[1];
    if (!c || c == nfs_seen_) return;
    nfs_seen_ = c;
    const int code = (int)c - 1, li = code / 64, site = code % 64;
    fprintf(stderr, "[flash] NF-SITE GPU%d: first non-finite value at %s %d, site %d (%s); seen by %s at position %d, %u hits so far "
            "(FLASH_NF_SITES)\n", dev_, li == LAYERS ? "layer (MTP block)" : li == LAYERS + 1 ? "layer (input)" : "layer", li, site,
            nfs_name(site), what, pos, hits);
    fflush(stderr);
}
void Worker::nf_layer(int li, int m) {
    if (!nfl_d_ || m <= 0) return;
    k_nf_rows<<<64, 256, 0, st_>>>(R_, (size_t)m * RW, nfl_d_ + (li < 0 ? LAYERS : li));
}
unsigned long long Worker::nf_check(const char* what, int pos) {
    if (!nf_h_) return 0;
    static const bool inject = env_int("FLASH_GUARD_TEST", 0);  // test: as if it fired
    // FLASH_GUARD_TEST_AT=a,b,...: only the a-th, b-th, ... check of each card fires (unset: every check, as before)
    static const std::vector<int> inject_at = [] {
        std::vector<int> v;
        if (const char* e = env_str("FLASH_GUARD_TEST_AT"))
            for (const char* q = e; *q;) {
                v.push_back(atoi(q));
                while (*q && *q != ',') q++;
                if (*q) q++;
            }
        return v;
    }();
    const bool inj = inject && (inject_at.empty() || std::find(inject_at.begin(), inject_at.end(), nf_calls_) != inject_at.end());
    nf_calls_++;
    nfs_report(what, pos);  // [i73-sm120]
    const unsigned real = *(volatile unsigned*)nf_h_, c = real + (inj ? 1u : 0u);
    if (c == nf_seen_) return 0;
    unsigned long long mask = 0;  // ([scale-m64] bit r: row r, up to 64 rows)
    for (int r = 0; r < MAXM; r++)
        if (((volatile unsigned*)nfr_h_)[r]) {
            mask |= 1ull << r;
            nfr_h_[r] = 0;
        }
    if (inj && !mask) mask = 1;
    char lay[96] = "";
    if (nfl_h_)
        for (int li = 0; li <= LAYERS; li++)
            if (((volatile unsigned*)nfl_h_)[li]) {
                snprintf(lay, sizeof lay, "; first non-finite residual after layer %d%s (FLASH_NF_LAYERS)", li, li == LAYERS ? " (MTP)" : "");
                break;
            }
    fprintf(stderr, "[flash] GUARD GPU%d rank %d of %d, stage %d of %d (layers %d-%d): non-finite lm_head input in %s at position %d, "
            "rows 0x%llx, check %d (%u launch blocks so far)%s\n", dev_, p_.rank, p_.ngpu, p_.stage, p_.nstage, p_.l0, p_.l1 - 1, what, pos,
            mask, nf_calls_, c, lay);
    fflush(stderr);
    nf_seen_ = real;  // (an injected fault does not shift the count)
    static const int mode = env_int("FLASH_GUARD", 1);
    if (mode == 3) {
        static std::atomic<int> once{0};
        if (once.exchange(1)) for (;;) pause();  // one card reports and aborts (one stack dump in the log)
        fprintf(stderr, "[flash] FATAL: the forward produced non-finite values (%s, position %d); exiting instead of "
                        "emitting garbage tokens (FLASH_GUARD=3)\n", what, pos);
        fflush(stderr);
        fflush(stdout);
        qe_log::drain();
        abort();
    }
    if (mode != 1) return 0;
    nf_pending_ |= mask;
    return mask;
}

void Worker::forward_mtp(const int* tokens, int pos, int m, bool chain, int* out) {
    tp_stamp();  // [q4cp-smres] (review M2: graph or eager)
    dpath_use(0);  // (single-sequence decode path; no-op inside a batched step)
    qe_wd_crumb(wdid_, dev_, "mtp (pos, rows)", pos, m);
    CUDA_CHECK(cudaSetDevice(dev_));
    sel_on_ = pos + m > IDX_BUDGET + IDX_R - 1;
    CHECK(has_mtp_ && m >= 1 && m <= MAXM && (!chain || m == 1), "flash mtp m=%d", m);
    ec_mtp_tick_ = true;  // [q4-ondemand] (review L1) the decode start: no bulk refill copies in front of the first steps
    ec_tick(pos + m, 1);
    ec_mtp_tick_ = false;
    memcpy(tok_h_, tokens, m * 4);
    pos_h_[0] = pos;
    pos_h_[1] = 0;
    static const bool graphs = env_int("FLASH_GRAPH", 1);
    if (!graphs) {
        body_mtp(m, chain);
    } else {
        cudaGraphExec_t& ge = mgraph_[sel_on_][chain][m];
        if (!ge && !graph_skip() && !graph_refused(&ge)) {
            cudaGraph_t g;
            CUDA_CHECK(cudaStreamBeginCapture(st_, cudaStreamCaptureModeThreadLocal));
            body_mtp(m, chain);
            CUDA_CHECK(cudaStreamEndCapture(st_, &g));
            inst_graph(&ge, g, "mtp");  // OOM: drops every cached graph and retries, else no graph (kv_seq.cu)
            CUDA_CHECK(cudaGraphDestroy(g));
        }
        if (!(ge && launch_graph(ge))) body_mtp(m, chain);
    }
    CUDA_CHECK(cudaStreamSynchronize(st_));
    CUDA_CHECK(cudaGetLastError());
    memcpy(out, out_h_, m * 4);
}

void Worker::forward(const int* tokens, int pos, int m, const bf16* ple_rows, int* out, float* logits_host, int commit) {
    tp_stamp();  // [q4cp-smres] (review M2: graph or eager)
    dpath_use(0);  // (single-sequence decode path; no-op inside a batched step)
    qe_wd_crumb(wdid_, dev_, "forward (pos, rows)", pos, m);
    CUDA_CHECK(cudaSetDevice(dev_));
    CHECK(m >= 1 && m <= MAXP, "flash forward m=%d (prompts: prefill())", m);
    CHECK(pos + m <= max_ctx_, "flash: context %d > %d", pos + m, max_ctx_);
    ec_tick(pos + m, 0);
    sel_on_ = pos + m > IDX_BUDGET + IDX_R - 1;

    memcpy(tok_h_, tokens, m * 4);
    pos_h_[0] = pos;
    pos_h_[1] = commit < 0 ? prev_m_ : commit;
    prev_m_ = m;
    CHECK(ple_rows || !layer_here(PLE_LAYER), "flash: n-gram rows missing for the PLE layer");
    if (ple_rows) memcpy(ple_h_, ple_rows, (size_t)m * H * 2);
    pp_in_rows(pp_din_, m);  // pipeline stage after the first: the previous stage's rows
    static const bool graphs = env_int("FLASH_GRAPH", 1);
    // a grammar-constrained forward (--mtp-k 0: structured output, the thinking budget's forced close) runs eagerly: the
    // graphs are keyed without the mask, so a graph captured unconstrained would replay without it
    if (!graphs || dump_ || con_) {
        body(m);
    } else {
        cudaGraphExec_t& gm = graph_[sampling_][sel_on_][m];
        if (!gm && !graph_skip() && !graph_refused(&gm)) {
            cudaGraph_t g;
            CUDA_CHECK(cudaStreamBeginCapture(st_, cudaStreamCaptureModeThreadLocal));
            body(m);
            CUDA_CHECK(cudaStreamEndCapture(st_, &g));
            inst_graph(&gm, g, "decode");
            CUDA_CHECK(cudaGraphDestroy(g));
        }
        if (!(gm && launch_graph(gm))) body(m);
    }
    pp_out_rows(pp_dout_, m);  // pipeline stage before the last: the rows for the next stage
    pp_hin_ = nullptr;
    pp_hout_ = nullptr;
    pp_nxo_ = 0;
    pp_skip_out_ = false;
    const int nv = p_.voc1 - p_.voc0;
    if (logits_host && p_.last())
        CUDA_CHECK(cudaMemcpyAsync(logits_host, logits_ + (size_t)(m - 1) * nv, (size_t)nv * 4, cudaMemcpyDeviceToHost, st_));
    CUDA_CHECK(cudaStreamSynchronize(st_));
    CUDA_CHECK(cudaGetLastError());
    memcpy(out, out_h_, m * 4);
}

// slow-link emulation of a pipeline hop (FLASH_TEST_LINK_GBPS, test only): the stream waits until the emulated link
// carried the bytes, minus what the real copy already took at FLASH_PP_REAL_GBPS (default 24)
__global__ void k_pp_spin(unsigned long long ns) { QE_IDLE_PROBE_SITE;  // wall-clock wait (global timer), not SM clocks
    unsigned long long t0, t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
    do { __nanosleep(1000); asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); } while (t - t0 < ns);
}
static void pp_link_emul(size_t bytes, cudaStream_t st) {
    static const double gbps = env_double("FLASH_TEST_LINK_GBPS", 0.0), real = env_double("FLASH_PP_REAL_GBPS", 24.0);
    if (gbps <= 0 || !bytes) return;
    const double ns = bytes / gbps - (real > 0 ? bytes / real : 0.0);
    if (ns > 1000) k_pp_spin<<<1, 1, 0, st>>>((unsigned long long)ns);
}
bool Worker::pp_hop16() {
    static const bool on = env_int("FLASH_PP_HOP16", 0) != 0;
    return on;
}
__global__ void k_pp_pack16(const float* __restrict__ x, bf16* __restrict__ y, size_t n) { QE_IDLE_PROBE_SITE;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) y[i] = __float2bfloat16(x[i]);
}
__global__ void k_pp_unpack16(const bf16* __restrict__ x, float* __restrict__ y, size_t n) { QE_IDLE_PROBE_SITE;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) y[i] = __bfloat162float(x[i]);
}
void Worker::pp_io(const void* in, void* out, int par) { pp_io(in, &out, out ? 1 : 0, par); }
void Worker::pp_io(const void* in, void* const* outs, int nout, int par) {
    CHECK(nout >= 0 && nout <= 4, "flash: pipeline stage %d: %d hop outputs (at most 4)", p_.stage, nout);
    pp_hin_ = static_cast<const char*>(in);
    pp_hout_ = nout > 0 ? static_cast<char*>(outs[0]) : nullptr;
    pp_nxo_ = std::max(0, nout - 1);
    pp_skip_out_ = nout == 0 && !p_.last() && p_.ngpu > 1;
    for (int o = 1; o < nout; o++) pp_hxo_[o - 1] = static_cast<char*>(outs[o]);
    pp_par_ = par & 1;
    // local: device memory of this card (P2P receive buffers, the driver's per-group decode buffers): the producer's peer
    // copy was the one link leg
    pp_in_local_ = false;
    cudaPointerAttributes a;
    if (in && cudaPointerGetAttributes(&a, in) == cudaSuccess) pp_in_local_ = a.type == cudaMemoryTypeDevice && a.device == dev_;
    (void)cudaGetLastError();
}
// wire rows (pinned host, or this card's receive buffer when the producer copied them peer-to-peer) -> fp32 rows; the
// link leg is emulated unless the rows are local already (the P2P producer emulated the one leg)
void Worker::hop_in(float* dst, const char* src, int rows, cudaStream_t s) {
    const size_t rb = pp_rowb(), bytes = (size_t)rows * rb;
    if (!pp_in_local_) pp_link_emul(bytes, s);
    if (pp_hop16()) {
        const bf16* w = reinterpret_cast<const bf16*>(src);
        if (!pp_in_local_) {  // into the card first (the unpack reads device memory)
            const size_t off = (size_t)(dst - (pp_hov_ ? pfb_.R : dst)) / RW;  // (the chunk's row within the batch)
            bf16* d = pp_wire_in_ + off * RW;
            CUDA_CHECK(cudaMemcpyAsync(d, src, bytes, cudaMemcpyDefault, s));
            w = d;
        }
        k_pp_unpack16<<<std::min<size_t>(1024, ((size_t)rows * RW + 255) / 256), 256, 0, s>>>(w, dst, (size_t)rows * RW);
    } else {
        CUDA_CHECK(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDefault, s));
    }
}
// fp32 rows -> wire rows (pinned host, or the next stage's receive buffer on its card: one peer copy) at row off of
// every output (PP x TP: one per receiving rank of the next stage that reads this rank's rows)
void Worker::hop_out(const float* src, size_t off, int rows, cudaStream_t s) {
    if (!pp_hout_) return;  // (PP x TP: no receiver of this rank's rows)
    const size_t rb = pp_rowb(), bytes = (size_t)rows * rb;
    const void* from = src;
    if (pp_hop16()) {
        const size_t wo = (size_t)(src - (pp_hov_ ? pfb_.R : src)) / RW;
        bf16* w = pp_wire_out_ + wo * RW;
        k_pp_pack16<<<std::min<size_t>(1024, ((size_t)rows * RW + 255) / 256), 256, 0, s>>>(src, w, (size_t)rows * RW);
        from = w;
    }
    for (int o = 0; o <= pp_nxo_; o++) {
        char* dst = (o ? pp_hxo_[o - 1] : pp_hout_) + off * rb;
        CUDA_CHECK(cudaMemcpyAsync(dst, from, bytes, cudaMemcpyDefault, s));
        pp_link_emul(bytes, s);
    }
}
void Worker::pp_in_rows(float* dst, int m) {
    if (p_.first() || !p_.pp()) return;
    CHECK(pp_hin_, "flash: pipeline stage %d: no input rows (pp_io) for this call", p_.stage);
    hop_in(dst, pp_hin_, m, st_);
}
void Worker::pp_out_rows(const float* src, int m) {
    if (p_.last() || !p_.pp() || pp_skip_out_) return;
    CHECK(pp_hout_, "flash: pipeline stage %d: no output rows (pp_io) for this call", p_.stage);
    hop_out(src, 0, m, st_);
}

Worker::KvArrays Worker::kv_arrays(int li) {
    Layer& L = li < LAYERS ? L_[li] : mtp_;
    CHECK(L.here && L.full && L.kc, "flash: layer %d has no KV on this worker", li);
    return {L.kc, L.vc, L.ks, L.vs, L.ikb, L.ik_tail};
}
Worker::DnState Worker::dn_state(int li) {
    Layer& L = L_[li];
    CHECK(L.here && !L.full && L.S, "flash: layer %d has no DeltaNet state on this worker", li);
    ws_ensure();  // the bound slot's state in the workspace
    return {L.S, L.conv_hist, p_.v0, p_.v1, p_.k0, p_.k1};
}

void Worker::dump_resid(float* host, int m) {
    CUDA_CHECK(cudaSetDevice(dev_));
    CUDA_CHECK(cudaMemcpy(host, R_, (size_t)m * RW * 4, cudaMemcpyDeviceToHost));
}

