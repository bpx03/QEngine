// 27B worker (Worker: one card): exchanges, GEMM tune, slot undo, device alloc, CE loop. Lines 643-1013 of engine_worker.cpp before the q27 split.
// Holds: alloc_xchg, begin_unit, set_xchg_peer, xchg_fill, tune_gemm, undo_slot / trim_slot, spec_resync / save / restore, dalloc, ce_take_wait / ce_push / ce_loop, h4_pin / h4_unpin, Worker::~Worker.
// Piece of engine_worker.cpp, included there at file scope in the old order; not a standalone file.
// ---------------------------------------------------------------- stats exchange (kv-pos-split)
void Worker::alloc_xchg() {
    CUDA_CHECK(cudaSetDevice(device));
    xdone_ = (unsigned*)dalloc(4, false);
    CUDA_CHECK(cudaMemset(xdone_, 0, 4));
    rtab_ = (double2*)dalloc((size_t)kChunk * 32 * sizeof(double2), false);
    bool any = false;
    for (int j = 0; j < ash_.nkv; j++) any |= ash_.kv_x[j] == 3;
    if (!any) return;
    const int gh = c_.n_q / c_.n_kv;
    xbuf_ = (float*)dalloc((size_t)2 * 2 * kChunk * gh * kXchgFloats * 4, false);
    xflags_ = (unsigned*)dalloc(4 * sizeof(unsigned), false);
    CUDA_CHECK(cudaMemset(xflags_, 0, 4 * sizeof(unsigned)));
    if (comm_.p2p && comm_.dhost) {  // the host-memory candidates of the decode path (QE_DECODE_COMM)
        xbufH_ = (float*)comm_host_alloc((size_t)2 * 2 * kChunk * gh * kXchgFloats * 4, gpu_numa_node(device));
        xflagsH_ = (unsigned*)comm_host_alloc(4 * sizeof(unsigned), gpu_numa_node(device));
        xh_ = comm_.dxfer == kXferHost;  // (forced host)
        for (unsigned*& e : xep_) {  // (0 like the zeroed flags; each set counts its own units from here)
            e = (unsigned*)dalloc(sizeof(unsigned), false);
            CUDA_CHECK(cudaMemset(e, 0, sizeof(unsigned)));
        }
    }
}

void Worker::begin_unit(cudaStream_t st) {
    // per-set exchange epochs whenever the two sets exist (review round 5 T1 / T2): the unit bumps the counter of the
    // set its exchanges use (xchg_set), in the same kernel as the LL epoch; no copy between counters at a path switch
    if (xep_[0]) comm_begin_unit2(ctr_, xep_[xchg_set(xh_, in_pf_)], st);
    else comm_begin_unit(ctr_, st);
    ll_idx_ = 0;
    xidx_ = 0;
}

void Worker::set_xchg_peer(int j, float* buf, unsigned* flags) {
    xpeer_buf_[j] = buf;
    xpeer_flags_[j] = flags;
}

// Exchange pointers of the next full-attention layer: receive slot = exchange index parity (two
// slots per peer; the all-reduce between layers already orders writer and reader)
void Worker::xchg_fill(AttnShape& a) {
    a.rtab = p_.pos_split ? rtab_ : nullptr;  // (the old layout keeps the in-kernel RoPE)
    const int xs = xchg_set(xh_, in_pf_);  // the unit's flag set: the same call as begin_unit (its counter)
    a.xepoch = xep_[0] ? xep_[xs] : ctr_.epoch;
    a.xdone = xdone_;
    a.xidx = xidx_;
    const int gh = c_.n_q / c_.n_kv, slot = xidx_ & 1;
    bool any = false;
    for (int j = 0; j < ash_.nkv; j++) {
        if (ash_.kv_x[j] != 3) continue;
        any = true;
        CHECK(xbuf_ && xpeer_buf_[j] && xpeer_flags_[j], "exchange buffers of kv head %d not set", j);
        // decode rows only (prefill keeps its probe's path, review round 2 N5)
        const bool h = xs == 1;
        CHECK(!h || (xbufH_ && xpeer_bufH_[j] && xpeer_flagsH_[j]), "host exchange buffers of kv head %d not set", j);
        a.xo[j] = (h ? xbufH_ : xbuf_) + ((size_t)(slot * 2 + xridx_[j]) * kChunk) * gh * kXchgFloats;
        a.xflag[j] = (h ? xflagsH_ : xflags_) + xridx_[j] * 2 + slot;
        a.xpo[j] = (h ? xpeer_bufH_[j] : xpeer_buf_[j]) + ((size_t)(slot * 2 + xsidx_[j]) * kChunk) * gh * kXchgFloats;
        a.xpflag[j] = (h ? xpeer_flagsH_[j] : xpeer_flags_[j]) + xsidx_[j] * 2 + slot;
    }
    if (any) xidx_++;
    if (any && xs == 0 && comm_.p2p && !in_pf_) comm_test_spin(stream);  // test (QE_DECODE_TEST_STORE_US)
}

void Worker::tune_gemm() {
    CUDA_CHECK(cudaSetDevice(device));
    gemm_tune_defer(true);  // one save of the table after all shapes
    const int H = c_.hidden, I = p_.inter.size();
    const Layer* fa = nullptr;
    const Layer* dn = nullptr;
    for (auto& L : layers_) {
        if (L.full && !fa) fa = &L;
        if (!L.full && !dn) dn = &L;
    }
    for (int t = 64; t <= kChunk; t *= 2) {  // same calls (shapes, operands) as forward_prefill
        if (fa) {
            matmul(fa->fa.qkv, xn_, H, proj_, proj_ld_, t, stream);
            matmul(fa->fa.o, act_, ow_, partial_, H, t, stream);
        }
        if (dn) {
            matmul(dn->dn.in, xn_, H, proj_, proj_ld_, t, stream);
            matmul(dn->dn.out, act_, dsh_.nv * 128, partial_, H, t, stream);
        }
        const Layer& L = layers_[0];
        if (L.gate_up.glu) matmul(L.gate_up, xn_, H, reinterpret_cast<float*>(act_), I, t, stream);
        else matmul(L.gate_up, xn_, H, proj_, proj_ld_, t, stream);
        matmul(L.down, act_, I, partial_, H, t, stream);
        if (has_mtp) {
            matmul(mtp_.fc, mtp_in_ + p_.fc_k.b, 2 * H, partial_, H, t, stream);
            matmul(mtp_.qkv, xn_, H, proj_, proj_ld_, t, stream);
            matmul(mtp_.o, act_, ow_, partial_, H, t, stream);
            matmul(mtp_.gate_up, xn_, H, proj_, proj_ld_, t, stream);
            matmul(mtp_.down, act_, I, partial_, H, t, stream);
        }
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    gemm_tune_defer(false);
}

void Worker::undo_slot(int i) {
    snap_join();  // [q27-snapasync]
    CUDA_CHECK(cudaSetDevice(device));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    SeqSlot& sl = slots_.at(i);
    CUDA_CHECK(cudaMemcpyAsync(sl.dn_cur, sl.dn_save, 4, cudaMemcpyDeviceToDevice, stream));
    if (sl.dn_pn) CUDA_CHECK(cudaMemcpyAsync(sl.dn_pn, sl.dn_pn + 1, 4, cudaMemcpyDeviceToDevice, stream));  // (see undo_spec)
    CUDA_CHECK(cudaStreamSynchronize(stream));
}

void Worker::trim_slot(int i, int r, bool stash) {
    snap_join();  // [q27-snapasync]
    CUDA_CHECK(cudaSetDevice(device));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    lsa_invalidate(i, r);
    SeqSlot& sl = slots_.at(i);
    if (stash) {
        dn_trim(sl.dn_cur, sl.dn_save, sl.dn_pn, r, stream);
    } else {
        copy_int(sl.dn_cur, sl.dn_save, stream);
        if (r > 0) {
            if (!trim_acc_) trim_acc_ = (int*)dalloc(4, false);
            const int acc = r - 1;
            CUDA_CHECK(cudaMemcpy(trim_acc_, &acc, 4, cudaMemcpyHostToDevice));
            DnReplay rp{};
            int li = 0;
            for (size_t l = 0; l < layers_.size(); l++)
                if (!layers_[l].full) {
                    rp.S[li] = sl.S[li];
                    rp.cv[li] = spec_cv_[li];
                    rp.qk[li] = spec_qk_[li];
                    rp.gb[li] = spec_gb_[li];
                    li++;
                }
            rp.n = li;
            dn_replay(rp, dn_ch_, dsh_, dn_slot_floats_, sl.dn_cur, trim_acc_, stream);
            dn_commit(sl.dn_cur, nullptr, 1, stream);
        }
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
}

void Worker::spec_resync(int i, int pos, int tok) {
    CUDA_CHECK(cudaSetDevice(device));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const SpecState& ss = slots_.at(i).spec;
    CUDA_CHECK(cudaMemcpy(ss.tokens, &tok, 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(ss.pos, &pos, 4, cudaMemcpyHostToDevice));
}

void Worker::spec_save(int i, int* toks, int n) {
    CUDA_CHECK(cudaSetDevice(device));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaMemcpy(toks, slots_.at(i).spec.tokens, (size_t)n * 4, cudaMemcpyDeviceToHost));
}

void Worker::spec_restore(int i, int pos, const int* toks, int n) {
    CUDA_CHECK(cudaSetDevice(device));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const SpecState& ss = slots_.at(i).spec;
    CUDA_CHECK(cudaMemcpy(ss.tokens, toks, (size_t)n * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(ss.pos, &pos, 4, cudaMemcpyHostToDevice));
}

std::atomic<bool> g_qe_loaded{false};
// the engine's emergency release (engine.cpp): the KV pool's chunks past every region on this worker's card, for an
// out-of-memory on a worker thread while the engine thread waits for the step; true: memory was freed
std::function<bool(Worker*, size_t)> g_pool_emergency;  // set when the Engine's constructor is done (engine.cpp)

void* Worker::dalloc(size_t bytes, bool weight) {
    void* p;
    const cudaError_t r = cudaMalloc(&p, bytes);
    if (r == cudaErrorMemoryAllocation && !g_qe_loaded.load()) {
        // at load the card is too small for the weights + buffers: a clear stop (no abort, no core dump)
        size_t f = 0, t = 0;
        (void)cudaGetLastError();
        cudaMemGetInfo(&f, &t);
        int nd = 0;
        cudaGetDeviceCount(&nd);
        fprintf(stderr, "qengine: not enough GPU memory to load Qwen3.8-27B: GPU%d: %.1f MB requested, %.1f MB free of %.1f GB, "
                "%.2f GB weights + %.2f GB cache / buffers loaded so far. The weights take about %.1f GB per card on %d card%s, "
                "plus about 3 GB of buffers and the KV cache: use more cards or cards with more memory\n", device,
                bytes / 1048576.0, f / 1048576.0, t / 1e9, weight_bytes / 1e9, cache_bytes / 1e9, 15.0 / std::max(1, nd) + 0.8,
                std::max(1, nd), nd > 1 ? "s" : "");
        fflush(stderr);
        _exit(3);
    }
    if (r == cudaErrorMemoryAllocation) {  // serving (a lazily sized buffer): the cached graphs go, then the pool's unused tail
        (void)cudaGetLastError();
        drop_graphs();
        fprintf(stderr, "GPU%d: out of memory for a %.1f MB buffer while serving; graph caches cleared, retrying\n", device, bytes / 1048576.0);
        cudaError_t r2 = cudaMalloc(&p, bytes);
        if (r2 == cudaErrorMemoryAllocation && g_pool_emergency) {
            (void)cudaGetLastError();
            if (g_pool_emergency(this, bytes)) r2 = cudaMalloc(&p, bytes);
        }
        CUDA_CHECK(r2);
        (weight ? weight_bytes : cache_bytes) += bytes;
        allocs_.push_back(p);
        return p;
    }
    CUDA_CHECK(r);
    (weight ? weight_bytes : cache_bytes) += bytes;
    allocs_.push_back(p);
    return p;
}

// Copy-engine AR synchronization without device-side spinning: the copy thread of the sender records
// an event after each copy and publishes it here; the receiver's worker thread takes it (host wait
// for the publication only - the copy threads issue asynchronous work and publish at once) and makes
// its comm stream wait on it (cross-device event wait).
namespace {
struct CeHub {
    std::mutex mu;
    std::condition_variable cv;
    std::map<std::tuple<unsigned, int, int, int>, cudaEvent_t> ev;  // (seq, kind, src, dst)
    void put(unsigned seq, int kind, int src, int dst, cudaEvent_t e) {
        {
            std::lock_guard<std::mutex> lk(mu);
            ev[std::make_tuple(seq, kind, src, dst)] = e;
        }
        cv.notify_all();
    }
    cudaEvent_t take(unsigned seq, int kind, int src, int dst) {
        std::unique_lock<std::mutex> lk(mu);
        const auto key = std::make_tuple(seq, kind, src, dst);
        // bounded (collective watchdog): a peer whose host thread never publishes would hang this worker
        const int ms = qe_wd_budget_ms();
        if (ms <= 0) cv.wait(lk, [&] { return ev.count(key) != 0; });
        else if (!cv.wait_for(lk, std::chrono::milliseconds(ms), [&] { return ev.count(key) != 0; })) {
            char b[200];
            snprintf(b, sizeof b, "copy-engine all-reduce: GPU rank %d waited %d ms for the copy event of rank %d "
                     "(seq %u kind %d): rank %d not responding", dst, ms, src, seq, kind, src);
            lk.unlock();
            qe_wd_host_timeout(b);
        }
        cudaEvent_t e = ev[key];
        ev.erase(key);
        return e;
    }
};
CeHub g_ce_hub;
}  // namespace

void Worker::ce_take_wait(unsigned seq, int kind, cudaStream_t st) {
    for (int g = 0; g < ngpu_; g++) {
        if (g == rank) continue;
        cudaEvent_t e = g_ce_hub.take(seq, kind, g, rank);
        CUDA_CHECK(cudaStreamWaitEvent(st, e, 0));
        ce_old_take_.push_back(e);  // destroyed later (the wait above may still be pending)
        if (ce_old_take_.size() > 512) {
            CUDA_CHECK(cudaEventDestroy(ce_old_take_.front()));
            ce_old_take_.pop_front();
        }
    }
}

void Worker::ce_push(const CeCmd& c) {
    if (!ce_thread_.joinable()) {
        for (auto& s : ce_st_) CUDA_CHECK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
        ce_thread_ = std::thread([this] { ce_loop(); });
    }
    {
        std::lock_guard<std::mutex> lk(ce_mu_);
        ce_q_.push_back(c);
    }
    ce_cv_.notify_one();
}

void Worker::ce_loop() {
    CUDA_CHECK(cudaSetDevice(device));
    for (;;) {
        CeCmd c;
        {
            std::unique_lock<std::mutex> lk(ce_mu_);
            ce_cv_.wait(lk, [&] { return !ce_q_.empty(); });
            c = ce_q_.front();
            ce_q_.pop_front();
        }
        if (c.stop) return;
        for (int j = 0; j < 2; j++) {
            if (c.peer[j] < 0) continue;
            CUDA_CHECK(cudaStreamWaitEvent(ce_st_[j], c.ev, 0));
            if (c.ncp[j] == 1 && c.cp[j].bytes)
                CUDA_CHECK(cudaMemcpyPeerAsync(c.cp[j].dst, c.cp[j].dev, c.cp[j].src, device, c.cp[j].bytes, ce_st_[j]));
            for (int u = 0; c.ncp[j] > 1 && u < c.ncp[j]; u++)
                CUDA_CHECK(cudaMemcpyPeerAsync(c.cpx[j][u].dst, c.cpx[j][u].dev, c.cpx[j][u].src, device,
                                               c.cpx[j][u].bytes, ce_st_[j]));
            cudaEvent_t done;
            CUDA_CHECK(cudaEventCreateWithFlags(&done, cudaEventDisableTiming));
            CUDA_CHECK(cudaEventRecord(done, ce_st_[j]));
            if (qe_fault_skip(rank, "ce")) continue;  // test only (QE_FAULT_KIND=ce): never published
            g_ce_hub.put(c.seq, c.kind, rank, c.peer[j], done);  // the receiver destroys it
        }
        ce_old_.push_back(c.ev);  // destroyed later (not while a wait on it may be pending)
        if (ce_old_.size() > 256) { CUDA_CHECK(cudaEventDestroy(ce_old_.front())); ce_old_.pop_front(); }
    }
}

size_t Worker::h4_pin_bytes() const { return (size_t)round_up(p_.vocab.e - p_.vocab.b, 16) * c_.hidden * 2; }

bool Worker::h4_pin() {
    if (h4_host_) return true;
    if (cudaHostAlloc((void**)&h4_host_, h4_pin_bytes(), cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
        (void)cudaGetLastError();
        h4_host_ = nullptr;
        return false;
    }
    return true;
}

void Worker::h4_unpin() {
    if (h4_host_) cudaFreeHost(h4_host_);
    h4_host_ = nullptr;
    h4r_ = 0;
}

Worker::~Worker() {
    if (h4_host_) {
        cudaSetDevice(device);
        cudaDeviceSynchronize();
        cudaFreeHost(h4_host_);
        h4_host_ = nullptr;
    }
    if (dfl_) {  // the drafter's own allocations (drafter.cpp)
        cudaSetDevice(device);
        cudaDeviceSynchronize();
        dfl_unload();
    }
    if (ready_) {  // QE_EARLY_GEMV guard timeouts (each = a consumer that gave up waiting: wrong results)
        std::vector<unsigned> h(1024);
        if (cudaSetDevice(device) == cudaSuccess &&
            cudaMemcpy(h.data(), ready_ + 2048, 4096, cudaMemcpyDeviceToHost) == cudaSuccess) {
            unsigned long long t = 0;
            for (unsigned v : h) t += v;
            if (t) fprintf(stderr, "GPU%d: QE_EARLY_GEMV: %llu consumer waits timed out\n", device, t);
        }
    }
    cudaSetDevice(device);
    if (ce_thread_.joinable()) {
        CeCmd c;
        c.stop = true;
        ce_push(c);
        ce_thread_.join();
    }
    cudaDeviceSynchronize();
    for (cudaStream_t s : ce_st_)
        if (s) cudaStreamDestroy(s);
    graphs_.clear();
    spec_graphs_.clear();
    batch_graphs_.clear();
    for (void* p : allocs_) cudaFree(p);
    for (void* p : graph_reserve_) cudaFree(p);
    for (auto e : evs_) cudaEventDestroy(e);
    if (lk_cnt_h_) cudaFreeHost(lk_cnt_h_);
    for (cudaEvent_t e : {snap_ev0_, snap_ev_})
        if (e) cudaEventDestroy(e);
    for (cudaStream_t s : {stream, comm_stream_, pf_stream_, snap_st_})
        if (s) cudaStreamDestroy(s);
}

