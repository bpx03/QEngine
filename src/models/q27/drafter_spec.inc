// 27B worker (Worker: one card): lookup drafts and spec steps. Lines 3928-4233 of engine_worker.cpp before the q27 split.
// Holds: lk_init, lkb_alloc / lkb_sync, lk_set_history, mkv_fill / mkv_catch_up, run_spec, tree_step, run_spec_g_, set_dpath, free_dhost.
// Piece of engine_worker.cpp, included there at file scope in the old order; not a standalone file.
void Worker::lk_init(int cap, int mmin, int lmax) {
    CUDA_CHECK(cudaSetDevice(device));
    lk_dev_.cap = cap;
    lk_dev_.mmin = mmin;
    lk_dev_.lmax = lmax;
    lk_dev_.hd = (int*)dalloc((size_t)cap * 4, false);
    lk_dev_.hn = (int*)dalloc(4, false);
    lk_dev_.best = (unsigned long long*)dalloc(8, false);
    lk_dev_.lk = (int*)dalloc(32 * 4, false);
    CUDA_CHECK(cudaMemset(lk_dev_.hn, 0, 4));
    CUDA_CHECK(cudaMemset(lk_dev_.best, 0, 8));
    CUDA_CHECK(cudaMemset(lk_dev_.lk, 0, 32 * 4));
    CUDA_CHECK(cudaStreamCreateWithFlags(&lk_cst_, cudaStreamNonBlocking));
    // batched steps: a history per slot (QE_LKB=0: off)
    if (env_int("QE_LKB", 1)) {
        lkb_cap_ = cap;
        for (auto& sl : slots_) lkb_alloc(sl);
    }
}

void Worker::lkb_alloc(SeqSlot& sl) {
    LookupDev& d = sl.lk;
    d.cap = lkb_cap_;
    d.mmin = lk_dev_.mmin;
    d.lmax = lk_dev_.lmax;
    d.hd = (int*)dalloc((size_t)d.cap * 4, false);
    d.hn = (int*)dalloc(4, false);
    d.best = (unsigned long long*)dalloc(8, false);
    d.lk = (int*)dalloc(32 * 4, false);
    CUDA_CHECK(cudaMemset(d.hn, 0, 4));
    CUDA_CHECK(cudaMemset(d.best, 0, 8));
    CUDA_CHECK(cudaMemset(d.lk, 0, 32 * 4));
}

void Worker::lkb_sync(int i, const int* tail, int from, int n) {
    CUDA_CHECK(cudaSetDevice(device));
    const LookupDev& d = slots_[i].lk;
    n = std::min(n, d.cap);
    if (n > from)  // pinned source (Engine::lkb_pin_): an asynchronous copy, the host never waits
        CUDA_CHECK(cudaMemcpyAsync(d.hd + from, tail, (size_t)(n - from) * 4, cudaMemcpyHostToDevice, stream));
    lookup_set_len_scan(d, n, stream);
}

void Worker::lk_set_history(const int* ids, int n) {
    if (!lk_on()) return;
    CUDA_CHECK(cudaSetDevice(device));
    n = std::min(n, lk_dev_.cap);
    CUDA_CHECK(cudaMemcpyAsync(lk_dev_.hd, ids, (size_t)n * 4, cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(lk_dev_.hn, &n, 4, cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemsetAsync(lk_dev_.best, 0, 8, stream));
    lookup_scan_emit(lk_dev_, stream);
    // [q27-snapasync] the drafts' count through mapped host memory (a kernel store, not the copy engine: a snapshot copy
    // queued there would hold a 4-byte read back until it is done)
    if (!lk_cnt_h_) {
        CUDA_CHECK(cudaHostAlloc((void**)&lk_cnt_h_, 4, cudaHostAllocMapped | cudaHostAllocPortable));
        CUDA_CHECK(cudaHostGetDevicePointer((void**)&lk_cnt_d_, lk_cnt_h_, 0));
    }
    copy_int(lk_cnt_d_, lk_dev_.lk, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
}

// [q27-mtpkv-defer] MTP KV of the oldest m ring rows (the same per-row arithmetic as the block step's own fill: m <= 16
// rows take the same GEMV / norm / attn_prep code, rows are independent), then the ring drops them
void Worker::mkv_fill(int m, cudaStream_t st) {
    CUDA_CHECK(cudaSetDevice(device));
    cudaStream_t s0 = stream;
    stream = st;
    mtp_forward(m, mkv_ctr_ + 1, mkv_tok_, mkv_h_, nullptr, false, 0, true);
    stream = s0;
    mkv_compact(mkv_h_, mkv_tok_, mkv_ctr_, m, c_.hidden, st);
}

void Worker::mkv_catch_up() {
    if (!mkv_ctr_) return;
    CUDA_CHECK(cudaSetDevice(device));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    int c4[4] = {0, 0, 0, 0};
    CUDA_CHECK(cudaMemcpy(c4, mkv_ctr_, 16, cudaMemcpyDeviceToHost));
    int n = c4[0];
    if (c4[3] || n < 0 || n > kMkvCap) {  // (never seen: rows were dropped; MTP drafts of this slot are worse, outputs exact)
        fprintf(stderr, "[qengine] deferred MTP KV ring: error %d, rows %d (rows dropped; drafts only)\n", c4[3], n);
        n = 0;
    }
    while (n >= kMkvFlush) {  // (16-row passes, then the rest: <= 32 rows take the decode GEMV path)
        mkv_fill(kMkvFlush, stream);
        n -= kMkvFlush;
    }
    if (n > 0) mkv_fill(n, stream);
    CUDA_CHECK(cudaMemsetAsync(mkv_ctr_, 0, 4 * 4, stream));  // (also the undo mark: an undone step's rows are filled)
    CUDA_CHECK(cudaStreamSynchronize(stream));
}

void Worker::run_spec(int kv, int kd, bool launch, bool lookup, bool block, bool ring, bool plain) {
    // [q27-snapasync] a verification keeps every row and replays the accepted ones into S[cur ^ 1] (QE_DN_DEFER1: stashes
    // them; no pending rows right after a snapshot): never a store into S[cur], so it may run beside the snapshot copy.
    // (Relies on dn_pn = 0: snapshot_save_async flushes the pending rows and every other writer joins before it; with
    // pending rows the flush below would flip cur and dn_replay would write the S being copied: review L3)
    const bool sg = snap_grace_begin(true);
    run_spec_g_(kv, kd, launch, lookup, block, ring, plain);
    snap_grace_end(sg);
}

bool Worker::tree_step(int kv, int kd, bool lookup, bool block) const {
    // [q27-sib] default on (QE_DF_SIB=0 off): 1 card wide +3.5 %, sb3 +4.6..4.9 %, 32K +2.7 %, 96K +1.6 %, exact
    static const bool sib_env = env_int("QE_DF_SIB", 1) != 0;  // (QE_DF_SIB=0: linear block steps)
    return sib_env && sib_ok_ && block && dfl_ && !lookup && ngpu_ == 1 && !sampling && !constrained && !lsa_use_ &&
           kv == kDflDrafts && kd == kDflDrafts && dn_fuse_on() && !dn_defer1_on() && !p_.pos_split && kv_fp8_ && !kv4_ &&
           sib_ && sib_kernels_ok(dsh_);
}

void Worker::run_spec_g_(int kv, int kd, bool launch, bool lookup, bool block, bool ring, bool plain) {
    dpath_use(0);
    block = block && dfl_;
    ring = ring && dfl_ && !block;
    plain = plain && block;
    const bool tree = tree_step(kv, kd, lookup, block);
    auto key = std::make_tuple(kv, kd | (lookup ? 256 : 0) | (block ? 512 : 0) | (ring ? 1024 : 0) | (plain ? 4096 : 0) | (tree ? 8192 : 0), mode(), cur_slot_);
    cudaGraphExec_t sge = spec_graphs_.get(key);
    if (!sge) {
        cudaGraph_t g;
        CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        const bool defer = dn_pn_ != nullptr && dn_defer1_on();
        if (dn_pn_ && !defer) {  // pending rows of a batched step first, then as on master
            dn_flush_cur(stream);
            dn_single_begin(dn_cur_, dn_save_, dn_pn_, stream);
        } else if (!defer) {
            copy_int(dn_save_, dn_cur_, stream);
        }
        if (block && mkv_on()) copy_int(mkv_ctr_ + 2, mkv_ctr_, stream);  // [q27-mtpkv-defer] the undo mark
        if (lookup) lookup_to_tokens(lk_dev_, spec_.tokens, kv, stream);  // the previous step's lookup drafts
        if (tree) sib_check(sib_, spec_.tokens, spec_.pos, stream);  // [q27-sib] this step's drafts: a tree block?
        dfl_cap_ = block || ring;  // DFlash2: the tap rows of the verification
        sib_cap_ = tree;
        forward(kv + 1, true, true);
        dfl_cap_ = false;
        if (sampling) spec_accept_sampled(topk_all_, ngpu_, kv, sp_, spec_, stream);
        else if (tree) spec_accept_tree(spec_, kv, sib_, stream);
        else spec_accept(spec_, kv, stream);
        if (tree) sib_fix_launch();  // [q27-sib] a hit leaf's rows to row a + 1 (replay, taps, MTP rows, KV, conv ring)
        if (defer) {  // accepted rows -> stash (committed by the next step)
            DnStashSegs r{};
            r.n = 1;
            int li = 0;
            for (auto& L : layers_)
                if (!L.full) {
                    r.cv[li] = spec_cv_[li];
                    r.qk[li] = spec_qk_[li];
                    r.gb[li] = spec_gb_[li];
                    li++;
                }
            r.r0[0] = 0;
            r.cur[0] = dn_cur_;
            r.pn[0] = dn_pn_;
            r.pend[0] = dn_pend_;
            r.acc[0] = spec_.acc;
            r.save[0] = dn_save_;
            r.m[0] = kv + 1;
            dn_stash_seg(r, li, dn_ch_, dsh_, stream);
        } else {
            DnReplay rp{};
            int li = 0;
            for (auto& L : layers_)
                if (!L.full) {
                    rp.S[li] = L.dn.S;
                    rp.cv[li] = spec_cv_[li];
                    rp.qk[li] = spec_qk_[li];
                    rp.gb[li] = spec_gb_[li];
                    li++;
                }
            rp.n = li;
            dn_replay(rp, dn_ch_, dsh_, dn_slot_floats_, dn_cur_, spec_.acc, stream);
            dn_commit(dn_cur_, nullptr, 1, stream);
        }
        // an IF node around fn: it runs only when the step's lookup found no drafts (the history scan ran before)
        auto if_no_lookup = [&](const std::function<void()>& fn) {
            cudaStreamCaptureStatus cs;
            cudaGraph_t cg;
            const cudaGraphNode_t* deps;
            size_t nd;
            CUDA_CHECK(cudaStreamGetCaptureInfo(stream, &cs, nullptr, &cg, nullptr, nullptr, nullptr));
            cudaGraphConditionalHandle h;
            CUDA_CHECK(cudaGraphConditionalHandleCreate(&h, cg, 0, 0));
            lookup_cond(lk_dev_, h, stream);
            CUDA_CHECK(cudaStreamGetCaptureInfo(stream, &cs, nullptr, &cg, &deps, nullptr, &nd));
            cudaGraphNodeParams cp = {};
            cp.type = cudaGraphNodeTypeConditional;
            cp.conditional.handle = h;
            cp.conditional.type = cudaGraphCondTypeIf;
            cp.conditional.size = 1;
            cudaGraphNode_t node;
            CUDA_CHECK(cudaGraphAddNode(&node, cg, deps, nullptr, nd, &cp));
            CUDA_CHECK(cudaStreamUpdateCaptureDependencies(stream, &node, nullptr, 1, cudaStreamSetCaptureDependencies));
            cudaGraph_t body = cp.conditional.phGraph_out[0];
            cudaStream_t s0 = stream;
            stream = lk_cst_;
            CUDA_CHECK(cudaStreamBeginCaptureToGraph(stream, body, nullptr, nullptr, 0, cudaStreamCaptureModeThreadLocal));
            fn();
            CUDA_CHECK(cudaStreamEndCapture(stream, &body));
            stream = s0;
        };
        if (block || ring) dfl_ctx_rows(0, kv + 1, spec_.pos);  // DFlash2 context: positions *pos + row (before the advance)
        if (block) {
            // DFlash2 block step: the MTP pass only keeps its KV cache (batched steps of this slot draft with it),
            // the verified rows' taps go to the drafter's context, the drafter makes the next step's 7 drafts
            static const bool mtpkv = env_int("QE_DF_MTPKV", 1) != 0;
            if (mtpkv && mkv_on())  // [q27-mtpkv-defer] rows 0..kv to the ring (the accepted ones stay)
                mkv_append(mkv_h_, mkv_tok_, mkv_ctr_, xn_, spec_.mtp_tok, spec_.mtp_pos, spec_.acc, kv + 1, c_.hidden, kMkvCap, stream);
            else if (mtpkv)  // [q27-mtpkv-only] K / V only
                mtp_forward(kv + 1, spec_.mtp_pos, spec_.mtp_tok, xn_, spec_.hrow, false, 0, true);
            if (lk_on()) {
                lookup_append(lk_dev_, spec_.emit, stream);
                lookup_scan_emit(lk_dev_, stream, spec_.emit + 31);
            }
            spec_finish(spec_, kd, stream);  // tokens[0] = the anchor, pos = its position (drafts follow)
            if (lk_on() && !plain) if_no_lookup([&] { dfl_block(); });
            else dfl_block();
            sib_cap_ = false;
            CUDA_CHECK(cudaStreamEndCapture(stream, &g));
            CHECK(instantiate(&sge, g), "out of VRAM for a speculative-step graph");
            CUDA_CHECK(cudaGraphDestroy(g));
            spec_graphs_.put(key, sge);
            if (launch) CUDA_CHECK(cudaGraphLaunch(sge, stream));
            return;
        }
        // kd == 0: the MTP pass only fills its KV cache, no draft head
        mtp_forward(kv + 1, spec_.mtp_pos, spec_.mtp_tok, xn_, spec_.hrow, kd > 0);
        spec_select(spec_, stream);
        auto chain = [&]() {
            for (int r = 1; r < kd; r++) {
                mtp_forward(1, spec_.mtp_pos, spec_.mtp_tok, mtp_h_, spec_.hrow, true, mtp_draft_win());
                spec_append(spec_, r, stream);
            }
        };
        if (lookup && lk_on() && kd > 1) {
            // lookup of this step first; the chain (drafts 2..kd) in an IF node: only when no lookup drafts follow
            // (the emitted tokens are appended to the history before the scan, so the scan runs after accept)
            lookup_append(lk_dev_, spec_.emit, stream);
            lookup_scan_emit(lk_dev_, stream, spec_.emit + 31);
            cudaStreamCaptureStatus cs;
            cudaGraph_t cg;
            const cudaGraphNode_t* deps;
            size_t nd;
            CUDA_CHECK(cudaStreamGetCaptureInfo(stream, &cs, nullptr, &cg, nullptr, nullptr, nullptr));
            cudaGraphConditionalHandle h;
            CUDA_CHECK(cudaGraphConditionalHandleCreate(&h, cg, 0, 0));
            lookup_cond(lk_dev_, h, stream);
            CUDA_CHECK(cudaStreamGetCaptureInfo(stream, &cs, nullptr, &cg, &deps, nullptr, &nd));
            cudaGraphNodeParams cp = {};
            cp.type = cudaGraphNodeTypeConditional;
            cp.conditional.handle = h;
            cp.conditional.type = cudaGraphCondTypeIf;
            cp.conditional.size = 1;
            cudaGraphNode_t node;
            CUDA_CHECK(cudaGraphAddNode(&node, cg, deps, nullptr, nd, &cp));
            CUDA_CHECK(cudaStreamUpdateCaptureDependencies(stream, &node, nullptr, 1, cudaStreamSetCaptureDependencies));
            cudaGraph_t body = cp.conditional.phGraph_out[0];
            cudaStream_t s0 = stream;
            stream = lk_cst_;
            CUDA_CHECK(cudaStreamBeginCaptureToGraph(stream, body, nullptr, nullptr, 0, cudaStreamCaptureModeThreadLocal));
            chain();
            CUDA_CHECK(cudaStreamEndCapture(stream, &body));
            stream = s0;
            spec_finish(spec_, kd, stream);
        } else {
            chain();
            spec_finish(spec_, kd, stream);
            if (lk_on()) {  // drafts for the next step (their count at emit[31])
                lookup_append(lk_dev_, spec_.emit, stream);
                lookup_scan_emit(lk_dev_, stream, spec_.emit + 31);
            }
        }
        CUDA_CHECK(cudaStreamEndCapture(stream, &g));
        CHECK(instantiate(&sge, g), "out of VRAM for a speculative-step graph");
        CUDA_CHECK(cudaGraphDestroy(g));
        spec_graphs_.put(key, sge);
    }
    if (launch) CUDA_CHECK(cudaGraphLaunch(sge, stream));
}

void Worker::set_dpath(int single, int batched, int xh) {
    CUDA_CHECK(cudaSetDevice(device));
    CUDA_CHECK(cudaDeviceSynchronize());
    graphs_.clear();
    spec_graphs_.clear();
    batch_graphs_.clear();
    dpath_[0] = single, dpath_[1] = batched;
    comm_.dxfer = single;
    // the KV-split exchange of decode units on host memory only when both modes are (xh: forced by the calibration's
    // mixed-pick legs); each set has its own epoch counter (xep_, begin_unit), so switching sets needs no copy
    xh_ = xbufH_ && (xh < 0 ? single == kXferHost && batched == kXferHost : xh != 0);
}
void Worker::free_dhost() {
    CUDA_CHECK(cudaSetDevice(device));
    CUDA_CHECK(cudaDeviceSynchronize());
    comm_host_free(xbufH_);
    comm_host_free(xflagsH_);
    xbufH_ = nullptr, xflagsH_ = nullptr, xh_ = false;  // (xep_ stays: the device set keeps its own counter, no jump)
    for (int j = 0; j < kMaxLocalKv; j++) xpeer_bufH_[j] = nullptr, xpeer_flagsH_[j] = nullptr;
    dpath_[0] = dpath_[1] = kXferP2P;
    comm_.dxfer = kXferP2P;
    comm_.dhost = false;
    graphs_.clear();  // (every rank drops its graphs before the scrub goes: a graph holds the scrub barrier)
    spec_graphs_.clear();
    batch_graphs_.clear();
    comm_unbind_ll_scrub(ctr_);
}
