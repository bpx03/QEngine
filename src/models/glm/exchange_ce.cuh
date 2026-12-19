// GLM engine: copy-engine prefill all-reduce (round 24). Lines 1778-1962 of src/glm/glm.cu before the split.
// Holds: GCeHub::put, Worker::ce_push, Worker::ce_loop, Worker::ce_take, k_ce_out, Worker::ar_ce, Worker::ar_on.
// A piece of engine.cu, included there inside namespace glm after moe.cuh; not a standalone header.
// ---------------------------------------------------------------- round 24: copy-engine prefill all-reduce
// ([glm-r24-arce]; idea of the 27B QE_AR_CE path). The SM form (allreduce_rs_rows_kernel, 4 or 64 blocks of 512 threads
// storing bf16 rows into the peers over PCIe) holds whole SMs for ~3-5 ms per call: no GEMM CTA (222 registers x 256)
// fits next to one of its blocks, so the overlapped GEMMs / merges ran 15-30 % slower (r23 trace). Here the rows move
// by cudaMemcpyPeerAsync on a copy thread per card; only ce_pack / ce_sum / the fp32 write-out run on the SMs. Same
// arithmetic as the SM form (bf16-rounded partials, owner sums in the fixed GPU order, bf16 sums, 0 + sum): bit-identical.
void GCeHub::put(unsigned seq, int kind, int src, int dst, cudaEvent_t e) {
    {
        std::lock_guard<std::mutex> lk(mu);
        ev[std::make_tuple(seq, kind, src, dst)] = e;
    }
    cv.notify_all();
}
// review r24-L3: nullptr after 120 s (a real hang: the caller reports it as an engine stall, exit 75, restartable)
cudaEvent_t GCeHub::take(unsigned seq, int kind, int src, int dst) {
    std::unique_lock<std::mutex> lk(mu);
    const auto key = std::make_tuple(seq, kind, src, dst);
    if (!cv.wait_for(lk, std::chrono::seconds(120), [&] { return ev.count(key) != 0; })) return nullptr;
    cudaEvent_t e = ev[key];
    ev.erase(key);
    return e;
}
// review r24-L3: what the stall report needs: the waiting card's call, the sender's last published call to it and the
// sender's copy-queue depth (a sender far behind vs one whose copy thread is stuck in the driver)
[[noreturn]] void Worker::ce_stall(unsigned seq, int kind, int src) {
    long long last = -1;
    size_t hub = 0;
    {
        std::lock_guard<std::mutex> lk(E->ce_hub.mu);
        hub = E->ce_hub.ev.size();
        for (auto& kv : E->ce_hub.ev)
            if (std::get<2>(kv.first) == src && std::get<3>(kv.first) == p.rank)
                last = std::max(last, (long long)std::get<0>(kv.first));
    }
    Worker* swp = this;
    for (auto& w : E->W)
        if (w->p.rank == src) swp = w.get();
    Worker& sw = *swp;
    size_t q = 0;
    {
        std::lock_guard<std::mutex> lk(sw.ce_mu);
        q = sw.ce_q.size();
    }
    char what[256];
    snprintf(what, sizeof what,
             "GLM copy-engine all-reduce: card %d waited 120 s for card %d (call %u kind %d); card %d's calls so far %u, "
             "its copy queue %zu, pending events %zu, its last unclaimed event for card %d: call %lld",
             dev, sw.dev, seq, kind, sw.dev, sw.ce_seq /* (unsynchronised read: report only) */, q, hub, dev, last);
    qe_wd_host_timeout(what);
}
void Worker::ce_push(const GCeCmd& c) {
    if (!ce_st[0]) {  // first use: copy streams + the copy thread
        for (auto& s : ce_st) CUDA_CHECK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
        ce_th = std::thread([this] { ce_loop(); });
        ce_th.detach();  // the engine is never destroyed (process exit ends the thread)
    }
    {
        std::lock_guard<std::mutex> lk(ce_mu);
        ce_q.push_back(c);
    }
    ce_cv.notify_one();
}
// the only host thread that issues peer copies: a worker never blocks in cudaMemcpyPeerAsync (full copy queue) while
// its peers wait for its kernels (the 27B 10-18 hang)
void Worker::ce_loop() {
    CUDA_CHECK(cudaSetDevice(dev));
    {   // review r24 M3: created inside run_all, the thread inherited the worker's pin (card 0: the caller CPU): all CPUs
        cpu_set_t cs;
        CPU_ZERO(&cs);
        const long n = sysconf(_SC_NPROCESSORS_ONLN);
        for (long i = 0; i < n && i < CPU_SETSIZE; i++) CPU_SET(i, &cs);
        pthread_setaffinity_np(pthread_self(), sizeof cs, &cs);
    }
    for (;;) {
        GCeCmd c;
        {
            std::unique_lock<std::mutex> lk(ce_mu);
            ce_cv.wait(lk, [&] { return !ce_q.empty(); });
            c = ce_q.front();
            ce_q.pop_front();
        }
        if (c.stop) return;
        for (int j = 0; j < 3; j++) {
            if (c.peer[j] < 0) continue;
            CUDA_CHECK(cudaStreamWaitEvent(ce_st[j], c.ev, 0));
            if (c.cp[j].bytes)
                CUDA_CHECK(cudaMemcpyPeerAsync(c.cp[j].dst, c.cp[j].dev, c.cp[j].src, dev, c.cp[j].bytes, ce_st[j]));
            cudaEvent_t done;
            CUDA_CHECK(cudaEventCreateWithFlags(&done, cudaEventDisableTiming));
            CUDA_CHECK(cudaEventRecord(done, ce_st[j]));
            E->ce_hub.put(c.seq, c.kind, p.rank, c.peer[j], done);  // the receiver destroys it (later)
            if (c.kind == 1) {  // review r24 M1: this card's own copies done (AG after RS on the same streams)
                if (j > 0) CUDA_CHECK(cudaStreamWaitEvent(ce_st[0], done, 0));
            }
        }
        if (c.kind == 1) {
            cudaEvent_t self;
            CUDA_CHECK(cudaEventCreateWithFlags(&self, cudaEventDisableTiming));
            CUDA_CHECK(cudaEventRecord(self, ce_st[0]));
            E->ce_hub.put(c.seq, 2, p.rank, p.rank, self);
        }
        ce_old.push_back(c.ev);  // destroyed later (not while a wait on it may be pending)
        if (ce_old.size() > 256) { CUDA_CHECK(cudaEventDestroy(ce_old.front())); ce_old.pop_front(); }
    }
}
void Worker::ce_take(unsigned seq, int kind, cudaStream_t s_) {
    for (int g = 0; g < p.ngpu; g++) {
        if (g == p.rank) continue;
        const auto t0 = std::chrono::steady_clock::now();
        cudaEvent_t e = E->ce_hub.take(seq, kind, g, p.rank);
        if (!e) ce_stall(seq, kind, g);
        hw_ce_us += glm_us_since(t0);
        CUDA_CHECK(cudaStreamWaitEvent(s_, e, 0));
        ce_old_take.push_back(e);
        if (ce_old_take.size() > 512) { CUDA_CHECK(cudaEventDestroy(ce_old_take.front())); ce_old_take.pop_front(); }
    }
}
// sum rows = 0 + bf16 sums (the SM form adds the sums to the zeroed rows: the same bits, -0 included)
__global__ void __launch_bounds__(256) k_ce_out(const uint2* __restrict__ s2, float* __restrict__ out, int n4) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += gridDim.x * blockDim.x) {
        const uint2 w = __ldcv(s2 + i);
        const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w.x));
        const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w.y));
        float4 r = make_float4(0.f, 0.f, 0.f, 0.f);
        // review r24 L6: 0 + x written as __fadd_rn (fast-math is on for this target and may fold a plain 0 + x)
        r.x = __fadd_rn(r.x, a.x); r.y = __fadd_rn(r.y, a.y); r.z = __fadd_rn(r.z, b.x); r.w = __fadd_rn(r.w, b.y);
        reinterpret_cast<float4*>(out)[i] = r;
    }
}
void Worker::ar_ce(float* sum_rows, const float* part_rows, int nr, cudaStream_t s_) {
    const Comm& c = E->comm;
    const unsigned seq = ++ce_seq;
    ce_pack(part_rows, nr, H, c, p.rank, 0, s_, 0);
    auto cmd = [&](int kind) {
        GCeCmd x;
        CUDA_CHECK(cudaEventCreateWithFlags(&x.ev, cudaEventDisableTiming));
        CUDA_CHECK(cudaEventRecord(x.ev, s_));
        x.seq = seq;
        x.kind = kind;
        for (int j = 0, k = 0; j < p.ngpu; j++) {
            if (j == p.rank) continue;
            x.peer[k] = j;
            x.cp[k++] = kind == 0 ? ce_rs_copy(c, p.rank, j, nr, H, 0, c.pstage[p.rank], seq) : ce_ag_copy(c, p.rank, j, nr, H, 0, seq);
        }
        ce_push(x);
    };
    // the waits are host-taken events, never a spinning kernel: a device-side flag wait (one warp in ce_wait, flags copied
    // after the rows) hung every run here: the pending peer copies did not run while the card spun (Xid 43 by the
    // watchdog; with cudaMemcpyPeerAsync and cudaMemcpyAsync alike, r24 step 2)
    cmd(0);
    ce_take(seq, 0, s_);  // the peers' rows of this card's owner range landed in prs1
    ce_sum(part_rows, false, nr, H, c, p.rank, 0, seq, s_);
    cmd(1);
    ce_take(seq, 1, s_);  // every owner's sums landed in prs2
    {   // review r24 M1: and this card's own outgoing copies are done, so no later spinning kernel (an SM all-reduce on
        // cms, the decode) runs while they are pending
        const auto t0 = std::chrono::steady_clock::now();
        cudaEvent_t e = E->ce_hub.take(seq, 2, p.rank, p.rank);
        if (!e) ce_stall(seq, 2, p.rank);
        hw_ce_us += glm_us_since(t0);
        CUDA_CHECK(cudaStreamWaitEvent(s_, e, 0));
        ce_old_take.push_back(e);
        if (ce_old_take.size() > 512) { CUDA_CHECK(cudaEventDestroy(ce_old_take.front())); ce_old_take.pop_front(); }
    }
    const int n4 = nr * H / 4;
    k_ce_out<<<std::min(1024, (n4 + 255) / 256), 256, 0, s_>>>(c.prs2[p.rank], sum_rows, n4);
    CUDA_CHECK(cudaGetLastError());
}
void Worker::ar_on(cudaStream_t s_, int T, bool ov) {
    // GLM_AR_CE=2 (default): only the overlapped all-reduces (the exposed ones keep the 64-block SM form: nothing
    // runs next to them, and the event hub's host coupling costs more there)
    bool all_ce = E->ar_ce && (ov || E->ar_ce_mode != 2) && p.ngpu > 1 && p.ngpu <= 4;
    for (int r0 = 0; all_ce && r0 < T; r0 += E->ar_rows) all_ce = ce_ar_ok(E->comm, std::min(E->ar_rows, T - r0), H, 0);
    if (all_ce) {
        for (int r0 = 0; r0 < T; r0 += E->ar_rows)
            ar_ce(sum + (size_t)r0 * H, part + (size_t)r0 * H, std::min(E->ar_rows, T - r0), s_);
        return;
    }
    CUDA_CHECK(cudaMemsetAsync(sum, 0, (size_t)T * H * 4, s_));
    for (int r0 = 0; r0 < T; r0 += E->ar_rows) {
        const int nr = std::min(E->ar_rows, T - r0);
        allreduce_add(sum + (size_t)r0 * H, part + (size_t)r0 * H, nr, H, E->comm, p.rank, ctr, s_, nullptr, 0.f, nullptr,
                      -1, ov);
    }
}
