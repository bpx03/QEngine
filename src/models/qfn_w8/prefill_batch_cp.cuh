// Flash-Next / Qwen4 engine: [q4cp] context-parallel prefill, lend checks, the batched prefill entry. Lines 11280-12174 of flash.cu before the R5 split.
// Holds: CpEnt, k_cp_*, cp_link / cp_begin / cp_table / cp_gather / cp_handover / cp_snap* / cp_ck_* / cp_next / cp_wait / cp_push, lend_audit / lend_use, bt_clear_y, PfCachePref, pfsel_max, prefill_batch (kept by order).
// A piece of engine.cu, included there inside namespace flash (after prefill_batch.cuh); not a standalone file.
// ---- [q4cp] context-parallel prefill: two one-card workers, batches alternating between the cards
struct CpEnt {
    const char* src;
    char* dst;
    long long unit;  // kind 0: bytes of the whole buffer; 1: bytes per position row; 2: bytes per complete IDX_R block
    int kind;
    long long cap;   // bytes of the source and the destination buffer (the push never goes past it)
};
// the layer's state after this batch -> the peer's same buffers (P2P stores), then the peer's flag = mine (dv[1])
__global__ void __launch_bounds__(512) k_cp_push(const CpEnt* __restrict__ e, int ne, const int* __restrict__ dv,
                                                 const int* __restrict__ rb, unsigned* __restrict__ ctr, unsigned* peer_flag,
                                                 unsigned* __restrict__ clip) {
    const int mine = dv[1];
    if (mine <= 0) return;  // (the prompt's last batch: nobody waits)
    const long long p0 = (long long)dv[2] + rb[0], n = dv[3];
    for (int k = 0; k < ne; k++) {
        long long off = 0, len = e[k].unit;
        if (e[k].kind == 1) { off = p0 * e[k].unit; len = n * e[k].unit; }
        else if (e[k].kind == 2) { const long long b0 = p0 / IDX_R, b1 = (p0 + n) / IDX_R; off = b0 * e[k].unit; len = (b1 - b0) * e[k].unit; }
        if (off + len > e[k].cap) {  // (a layout that does not hold these rows: counted, the host refuses the batch)
            if (blockIdx.x == 0 && threadIdx.x == 0) atomicAdd(clip, 1u);  // (review H2: its own counter)
            len = off < e[k].cap ? e[k].cap - off : 0;
        }
        const char* sp = e[k].src + off;
        char* dp = e[k].dst + off;
        if (((off | len | (long long)(uintptr_t)sp | (long long)(uintptr_t)dp) & 15) == 0) {
            const uint4* s4 = reinterpret_cast<const uint4*>(sp);
            uint4* d4 = reinterpret_cast<uint4*>(dp);
            for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < len / 16; i += (long long)gridDim.x * blockDim.x) d4[i] = __ldcg(s4 + i);
        } else {
            const unsigned* s1 = reinterpret_cast<const unsigned*>(sp);
            unsigned* d1 = reinterpret_cast<unsigned*>(dp);
            for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < len / 4; i += (long long)gridDim.x * blockDim.x) d1[i] = __ldcg(s1 + i);
        }
    }
    __threadfence_system();  // (every thread's stores ordered before the block's arrival; review L)
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
        if (atomicAdd(ctr, 1u) == gridDim.x - 1) {
            *ctr = 0;
            __threadfence_system();
            qe_st_release_sys(peer_flag, (unsigned)mine);
        }
    }
}
// [q35-d3-ckpt] the layer's committed state -> this worker's state copy, when the batch asked for it (dv[5])
__global__ void __launch_bounds__(512) k_cp_snap(const CpEnt* __restrict__ e, int ne, const int* __restrict__ dv) {
    if (!dv[5]) return;
    for (int k = 0; k < ne; k++) {
        const uint4* s4 = reinterpret_cast<const uint4*>(e[k].src);
        uint4* d4 = reinterpret_cast<uint4*>(e[k].dst);
        for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < e[k].unit / 16; i += (long long)gridDim.x * blockDim.x) d4[i] = s4[i];
    }
}
__global__ void k_cp_wait(const unsigned* flag, const int* __restrict__ dv) {
    if (threadIdx.x != 0) return;
    const unsigned want = (unsigned)dv[0];
    if (!want) return;
    // (review M4: the watchdog traps a card whose peer never pushes, instead of a silent hang)
    for (unsigned ws_ = 0; (int)(qe_ld_acquire_sys(flag) - want) < 0;) { __nanosleep(100); QE_WD_POLL(ws_, kWdCpX, -1, want, qe_ld_acquire_sys(flag)); }
    __threadfence_system();
}

// [cp-host] the push without peer access: the same rows as k_cp_push, into this worker's host slots (slot start = the
// first pushed byte), their (first row, rows) into hdr, then this worker's host flag = mine (the peer waits on it)
__global__ void __launch_bounds__(512) k_cp_push_host(const CpEnt* __restrict__ e, int ne, const int* __restrict__ dv,
                                                      const int* __restrict__ rb, unsigned* __restrict__ ctr, unsigned* flag,
                                                      unsigned* __restrict__ clip, long long* hdr) {
    const int mine = dv[1];
    if (mine <= 0) return;
    const long long p0 = (long long)dv[2] + rb[0], n = dv[3];
    if (blockIdx.x == 0 && threadIdx.x == 0) { hdr[0] = p0; hdr[1] = n; }
    for (int k = 0; k < ne; k++) {
        long long off = 0, len = e[k].unit;
        if (e[k].kind == 1) { off = p0 * e[k].unit; len = n * e[k].unit; }
        else if (e[k].kind == 2) { const long long b0 = p0 / IDX_R, b1 = (p0 + n) / IDX_R; off = b0 * e[k].unit; len = (b1 - b0) * e[k].unit; }
        if (off + len > e[k].cap) {
            if (blockIdx.x == 0 && threadIdx.x == 0) atomicAdd(clip, 1u);
            len = off < e[k].cap ? e[k].cap - off : 0;
        }
        const char* sp = e[k].src + off;
        char* dp = e[k].dst;  // (the slot)
        if (((off | len | (long long)(uintptr_t)sp | (long long)(uintptr_t)dp) & 15) == 0) {
            const uint4* s4 = reinterpret_cast<const uint4*>(sp);
            uint4* d4 = reinterpret_cast<uint4*>(dp);
            for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < len / 16; i += (long long)gridDim.x * blockDim.x) d4[i] = __ldcg(s4 + i);
        } else {
            const unsigned* s1 = reinterpret_cast<const unsigned*>(sp);
            unsigned* d1 = reinterpret_cast<unsigned*>(dp);
            for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < len / 4; i += (long long)gridDim.x * blockDim.x) d1[i] = __ldcg(s1 + i);
        }
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
        if (atomicAdd(ctr, 1u) == gridDim.x - 1) {
            *ctr = 0;
            __threadfence_system();
            qe_st_release_sys(flag, (unsigned)mine);
        }
    }
}
// [cp-host] after k_cp_wait (same stream): the peer's slots of this layer -> this worker's buffers, at the rows the
// peer's header names (the peer pushed its batch's rows, not this worker's)
__global__ void __launch_bounds__(512) k_cp_pull(const CpEnt* __restrict__ e, int ne, const int* __restrict__ dv,
                                                 const long long* hdr) {
    if (!dv[0]) return;  // (no wait: nothing pushed for this batch)
    const long long p0 = ((volatile const long long*)hdr)[0], n = ((volatile const long long*)hdr)[1];  // (after k_cp_wait's acquire)
    for (int k = 0; k < ne; k++) {
        long long off = 0, len = e[k].unit;
        if (e[k].kind == 1) { off = p0 * e[k].unit; len = n * e[k].unit; }
        else if (e[k].kind == 2) { const long long b0 = p0 / IDX_R, b1 = (p0 + n) / IDX_R; off = b0 * e[k].unit; len = (b1 - b0) * e[k].unit; }
        if (off + len > e[k].cap) len = off < e[k].cap ? e[k].cap - off : 0;
        const char* sp = e[k].src;  // (the slot)
        char* dp = e[k].dst + off;
        if (((off | len | (long long)(uintptr_t)sp | (long long)(uintptr_t)dp) & 15) == 0) {
            const uint4* s4 = reinterpret_cast<const uint4*>(sp);
            uint4* d4 = reinterpret_cast<uint4*>(dp);
            for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < len / 16; i += (long long)gridDim.x * blockDim.x) d4[i] = __ldcv(s4 + i);
        } else {
            const unsigned* s1 = reinterpret_cast<const unsigned*>(sp);
            unsigned* d1 = reinterpret_cast<unsigned*>(dp);
            for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < len / 4; i += (long long)gridDim.x * blockDim.x) d1[i] = __ldcv(s1 + i);
        }
    }
}

void Worker::cp_link(Worker* peer) {
    CHECK(p_.ngpu == 1 && p_.first() && p_.last() && !kvs_ && peer, "flash: context-parallel prefill needs one-card workers without KV streaming");
    CUDA_CHECK(cudaSetDevice(dev_));
    if (peer->dev_ != dev_ && env_int("FLASH_CP_HOST", 1)) {  // [cp-host] no peer access: staged through host memory
        int a = 0, b = 0;
        if (cudaDeviceCanAccessPeer(&a, dev_, peer->dev_) != cudaSuccess || cudaDeviceCanAccessPeer(&b, peer->dev_, dev_) != cudaSuccess) {
            (void)cudaGetLastError();
            a = b = 0;
        }
        cph_ = !(a && b) || !env_int("QE_P2P", 1);
    }
    if (peer->dev_ != dev_ && !cph_) {
        const cudaError_t e = cudaDeviceEnablePeerAccess(peer->dev_, 0);
        if (e == cudaErrorPeerAccessAlreadyEnabled) (void)cudaGetLastError();
        else CUDA_CHECK(e);
    }
    cp_peer_ = peer;
    if (!cpflag_) {
        cpflag_ = (unsigned*)dalloc((LAYERS + 1) * 4);
        cpctr_ = (unsigned*)dalloc((LAYERS + 2) * 4);  // [LAYERS + 1]: pushes clipped at a buffer end
        CUDA_CHECK(cudaMemset(cpflag_, 0, (LAYERS + 1) * 4));
        CUDA_CHECK(cudaMemset(cpctr_, 0, (LAYERS + 2) * 4));
        cpdv_ = (int*)dalloc(8 * 4);
        CUDA_CHECK(cudaMemset(cpdv_, 0, 8 * 4));
        CUDA_CHECK(cudaHostAlloc((void**)&cpdh_, 8 * 4, cudaHostAllocDefault));
        memset(cpdh_, 0, 8 * 4);
        mkstream(&cpst_, cudaStreamNonBlocking, 0);
        qe_wd_stream(wdid_, dev_, (void*)cpst_);  // [wd-cp-id] (stream states in a crash / stall report)
        CUDA_CHECK(cudaEventCreateWithFlags(&cpev_, cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&cpjn_, cudaEventDisableTiming));
    }
    if (cph_ && !cph_stage_) cp_host_stage();  // [cp-host]
}

void Worker::cp_begin(long long ctx_end) {
    CHECK(cp_peer_, "flash: cp_begin without cp_link");
    CUDA_CHECK(cudaSetDevice(dev_));
    std::vector<CpEnt> t;
    cp_table(t, cpoff_);
    if (cph_) {  // [cp-host] push into this worker's host slots; the pull table reads the peer's slots into own buffers
        CHECK(cph_slot_.size() == t.size() + 1 && cp_peer_->cph_slot_.size() == t.size() + 1 && cp_peer_->cph_stage_,
              "flash: context-parallel host staging does not match the table");
        std::vector<CpEnt> pull(t.size());
        for (size_t k = 0; k < t.size(); k++) {
            pull[k] = t[k];
            pull[k].src = cp_peer_->cph_stage_ + cp_peer_->cph_slot_[k];
            pull[k].dst = const_cast<char*>(t[k].src);
            t[k].dst = cph_stage_ + cph_slot_[k];
        }
        if (!cptab_pull_) CUDA_CHECK(cudaMalloc(&cptab_pull_, pull.size() * sizeof(CpEnt)));
        CUDA_CHECK(cudaStreamSynchronize(cpst_));
        CUDA_CHECK(cudaMemcpyAsync(cptab_pull_, pull.data(), pull.size() * sizeof(CpEnt), cudaMemcpyHostToDevice, st_));
        memset(cph_flag_, 0, (LAYERS + 1) * 4);
        CUDA_CHECK(cudaStreamSynchronize(st_));
    }
    for (const CpEnt& x : t) CHECK(x.src && x.dst, "flash: context-parallel table: a null buffer");
    // (review H1: one allocation for the worker's life: captured graphs hold its address; a later table must have the
    // same size, i.e. the same layers / buffers)
    if (!cptab_) { CUDA_CHECK(cudaMalloc(&cptab_, t.size() * sizeof(CpEnt))); cptab_n_ = t.size(); }
    CHECK(t.size() == cptab_n_, "flash: context-parallel table changed size (%zu vs %zu)", t.size(), cptab_n_);
    // (pf2c review L5: on this worker's streams, not the legacy stream / a device-wide sync: a TP rank's decode step queued
    // on the same card is not waited for)
    CUDA_CHECK(cudaStreamSynchronize(cpst_));
    if (ckst_) CUDA_CHECK(cudaStreamSynchronize(ckst_));
    CUDA_CHECK(cudaMemcpyAsync(cptab_, t.data(), t.size() * sizeof(CpEnt), cudaMemcpyHostToDevice, st_));
    CUDA_CHECK(cudaMemsetAsync(cpflag_, 0, (LAYERS + 1) * 4, st_));
    CUDA_CHECK(cudaMemsetAsync(cpctr_, 0, (LAYERS + 2) * 4, st_));
    // the KV rows of the whole prompt belong to the KV from now on (the peer writes rows this card has not reached)
    set_kv_top((int)((ctx_end + p_.period - 1) / p_.period));
    ec_tick((int)ctx_end, 1);
    CUDA_CHECK(cudaStreamSynchronize(st_));  // (t is host memory of this call: the copy has landed before it goes)
}

// the push table: this worker's buffers -> the peer's (same slot binding on both: slot 0 of a flash_run); off: the entry
// range of each layer ([LAYERS]: the MTP layer)
void Worker::cp_table(std::vector<CpEnt>& t, std::vector<int>& cpoff_) const {
    const int vl = p_.v1 - p_.v0, kl = p_.k1 - p_.k0;
    const int ch = 2 * kl * DK + vl * DV;
    t.clear();
    cpoff_.assign(LAYERS + 2, 0);
    auto full = [&](const Layer& a, const Layer& b) {
        const long long rk = (long long)(NKV * kv_hb()), rs = (long long)(NKV * 4 * kv_sf()), rows = std::min(rows_, cp_peer_->rows_);
        t.push_back({(const char*)a.kc, (char*)b.kc, rk, 1, rows * rk});
        t.push_back({(const char*)a.vc, (char*)b.vc, rk, 1, rows * rk});
        t.push_back({(const char*)a.ks, (char*)b.ks, rs, 1, rows * rs});
        t.push_back({(const char*)a.vs, (char*)b.vs, rs, 1, rows * rs});
        t.push_back({(const char*)a.ikb, (char*)b.ikb, (long long)IDX_HD * 2, 2, rows / IDX_R * IDX_HD * 2});
        t.push_back({(const char*)a.ik_tail, (char*)b.ik_tail, (long long)IDX_TAIL * IDX_HD * 4, 0, (long long)IDX_TAIL * IDX_HD * 4});
    };
    for (int li = 0; li < LAYERS; li++) {
        cpoff_[li] = (int)t.size();
        const Layer& a = L_[li];
        const Layer& b = cp_peer_->L_[li];
        if (a.full) full(a, b);
        else {
            t.push_back({(const char*)a.S, (char*)b.S, (long long)vl * DK * DV * 4, 0, (long long)vl * DK * DV * 4});
            t.push_back({(const char*)a.conv_hist, (char*)b.conv_hist, (long long)3 * ch * 4, 0, (long long)3 * ch * 4});
            t.push_back({(const char*)a.conv_pend, (char*)b.conv_pend, (long long)MAXP * ch * 4, 0, (long long)MAXP * ch * 4});
            t.push_back({(const char*)a.rec_pend, (char*)b.rec_pend, (long long)2 * MAXP * vl * DREC * 4, 0, (long long)2 * MAXP * vl * DREC * 4});
        }
        if (a.ple_hist) {
            t.push_back({(const char*)a.ple_hist, (char*)b.ple_hist, (long long)9 * RW * 4, 0, (long long)9 * RW * 4});
            t.push_back({(const char*)a.ple_pend, (char*)b.ple_pend, (long long)MAXP * RW * 4, 0, (long long)MAXP * RW * 4});
        }
    }
    cpoff_[LAYERS] = (int)t.size();
    if (has_mtp_ && mtp_.kc) full(mtp_, cp_peer_->mtp_);
    cpoff_[LAYERS + 1] = (int)t.size();
}

// [cp-host] the staging of this worker's pushes: one slot per table entry, as large as the entry's push of the biggest
// batch (whole buffer: kind 0; rows: kind 1; index blocks: kind 2), 256-byte aligned; pinned and mapped for both cards
void Worker::cp_host_stage() {
    std::vector<CpEnt> t;
    std::vector<int> off;
    cp_table(t, off);
    cph_rows_ = std::max(pfbn_, pfbn_base_) + PFM;
    cph_slot_.assign(t.size() + 1, 0);
    long long o = 0;
    for (size_t k = 0; k < t.size(); k++) {
        cph_slot_[k] = o;
        long long n = t[k].unit;
        if (t[k].kind == 1) n = (long long)cph_rows_ * t[k].unit;
        else if (t[k].kind == 2) n = ((long long)cph_rows_ / IDX_R + 2) * t[k].unit;
        n = std::min(n, t[k].cap);
        o += (n + 255) / 256 * 256;
    }
    cph_slot_[t.size()] = o;
    cph_bytes_ = (size_t)std::max<long long>(o, 256);
    const unsigned fl = cudaHostAllocMapped | cudaHostAllocPortable;
    CUDA_CHECK(cudaHostAlloc((void**)&cph_stage_, cph_bytes_, fl));
    CUDA_CHECK(cudaHostAlloc((void**)&cph_flag_, (LAYERS + 1) * 4, fl));
    CUDA_CHECK(cudaHostAlloc((void**)&cph_hdr_, (size_t)(LAYERS + 1) * 2 * sizeof(long long), fl));
    memset(cph_flag_, 0, (LAYERS + 1) * 4);
    memset(cph_hdr_, 0, (size_t)(LAYERS + 1) * 2 * sizeof(long long));
    if (p_.rank == 0)
        fprintf(stderr, "[flash] GPU%d D3 without peer access: pushes through %.1f MB of pinned host staging (%zu buffers, "
                "batches up to %d rows)\n", dev_, cph_bytes_ / 1e6, t.size(), cph_rows_);
}

void Worker::cp_gather(const std::vector<Worker*>& tp, int n, int base) {
    CUDA_CHECK(cudaSetDevice(dev_));
    CHECK(p_.ngpu == 1 && !kvs_, "flash: cp_gather on a one-card worker");
    int sdev = dev_;  // [cp-host] the source card of the current TP rank (peer copies without peer access)
    auto cp2 = [&](void* d, size_t dp, const void* s, size_t sp, size_t w, size_t h) {
        if (!(w && h)) return;
        if (cph_ && sdev != dev_) {
            cudaMemcpy3DPeerParms q = {};
            q.srcPtr = make_cudaPitchedPtr(const_cast<void*>(s), sp, w, h);
            q.srcDevice = sdev;
            q.dstPtr = make_cudaPitchedPtr(d, dp, w, h);
            q.dstDevice = dev_;
            q.extent = make_cudaExtent(w, h, 1);
            CUDA_CHECK(cudaMemcpy3DPeerAsync(&q, st_));
        } else CUDA_CHECK(cudaMemcpy2DAsync(d, dp, s, sp, w, h, cudaMemcpyDefault, st_));
    };
    auto cp1 = [&](void* d, const void* s, size_t n) {
        if (cph_ && sdev != dev_) CUDA_CHECK(cudaMemcpyPeerAsync(d, dev_, s, sdev, n, st_));
        else CUDA_CHECK(cudaMemcpyAsync(d, s, n, cudaMemcpyDefault, st_));
    };
    const int chc = 2 * LNK * DK + LNV * DV;
    for (const Worker* t : tp) {
        sdev = t->dev_;
        const Plan& q = t->p_;
        const int per = q.period, own = q.own, own0 = q.own0, nper = (n + per - 1) / per;
        CHECK(!t->kvs_ && per % IDX_R == 0 && own0 % IDX_R == 0 && own % IDX_R == 0,  // (pf2c review L3: the ikb row math)
              "flash: cp_gather: TP layout not on index-block bounds / KV in RAM (period %d own0 %d own %d)", per, own0, own);
        const size_t rbase = (size_t)base * own;
        auto kv = [&](Layer& C, const Layer& T) {
            const size_t rk = (size_t)NKV * kv_hb(), rs = (size_t)NKV * 4 * kv_sf(), rb = (size_t)IDX_HD * 2;
            cp2(C.kc + own0 * rk, per * rk, T.kc + rbase * rk, own * rk, own * rk, nper);
            cp2(C.vc + own0 * rk, per * rk, T.vc + rbase * rk, own * rk, own * rk, nper);
            cp2((char*)C.ks + own0 * rs, per * rs, (const char*)T.ks + rbase * rs, own * rs, own * rs, nper);
            cp2((char*)C.vs + own0 * rs, per * rs, (const char*)T.vs + rbase * rs, own * rs, own * rs, nper);
            cp2((char*)C.ikb + own0 / IDX_R * rb, per / IDX_R * rb, (const char*)T.ikb + rbase / IDX_R * rb, own / IDX_R * rb, own / IDX_R * rb, nper);
            if (q.rank == 0) cp1(C.ik_tail, T.ik_tail, IDX_TAIL * IDX_HD * 4);
        };
        const int vl = q.v1 - q.v0, kl = q.k1 - q.k0, ch = 2 * kl * DK + vl * DV;
        for (int li = 0; li < LAYERS; li++) {
            Layer& C = L_[li];
            const Layer& T = t->L_[li];
            if (C.full) kv(C, T);
            else {
                cp1(C.S + (size_t)q.v0 * DK * DV, T.S, (size_t)vl * DK * DV * 4);
                cp2(C.conv_hist + q.k0 * DK, chc * 4, T.conv_hist, ch * 4, (size_t)kl * DK * 4, 3);
                cp2(C.conv_hist + LNK * DK + q.k0 * DK, chc * 4, T.conv_hist + kl * DK, ch * 4, (size_t)kl * DK * 4, 3);
                cp2(C.conv_hist + 2 * LNK * DK + q.v0 * DV, chc * 4, T.conv_hist + 2 * kl * DK, ch * 4, (size_t)vl * DV * 4, 3);
            }
            if (q.rank == 0 && C.ple_hist && T.ple_hist) cp1(C.ple_hist, T.ple_hist, (size_t)9 * RW * 4);
        }
        if (has_mtp_ && mtp_.kc && t->mtp_.kc) kv(mtp_, t->mtp_);
        if (q.rank == 0) cp1(stepc_, t->stepc_, 4);
    }
    CUDA_CHECK(cudaStreamSynchronize(st_));
}

// [cp-stall] (diagnostics, FLASH_CP_STALL_MS) host mode: the per-layer push flags this worker wrote (host memory, read
// without a device call) and the current batch's (want, mine, pos, rows)
void Worker::cp_stall_dump(const char* tag) {
    if (!cph_flag_ || !cpdh_) { fprintf(stderr, "[cp-stall] %s GPU%d: no host flags (peer mode)\n", tag, dev_); return; }
    std::string s;
    unsigned prev = 0xFFFFFFFFu;
    int from = 0;
    for (int l = 0; l <= LAYERS; l++) {  // runs of equal values: "layers a-b = v"
        const unsigned v = ((volatile unsigned*)cph_flag_)[l];
        if (l > 0 && v != prev) { s += " " + std::to_string(from) + "-" + std::to_string(l - 1) + "=" + std::to_string(prev); from = l; }
        prev = v;
    }
    s += " " + std::to_string(from) + "-" + std::to_string(LAYERS) + "=" + std::to_string(prev);
    fprintf(stderr, "[cp-stall] %s GPU%d: batch want %d mine %d rows [%d, +%d); host enqueued up to wait L%d / push L%d; pushed flags per layer:%s\n", tag, dev_,
            ((volatile int*)cpdh_)[0], ((volatile int*)cpdh_)[1], ((volatile int*)cpdh_)[2], ((volatile int*)cpdh_)[3], cp_hw_.load(), cp_hp_.load(), s.c_str());
}

unsigned Worker::cp_clipped() {
    CUDA_CHECK(cudaSetDevice(dev_));
    unsigned v = 0;
    CUDA_CHECK(cudaMemcpy(&v, cpctr_ + LAYERS + 1, 4, cudaMemcpyDeviceToHost));
    return v;
}

unsigned Worker::cp_step() {
    CUDA_CHECK(cudaSetDevice(dev_));
    CUDA_CHECK(cudaStreamSynchronize(st_));
    unsigned v = 0;
    CUDA_CHECK(cudaMemcpy(&v, stepc_, 4, cudaMemcpyDeviceToHost));
    return v;
}

void Worker::cp_handover(const Worker* c, int np, int base, int from) {
    CUDA_CHECK(cudaSetDevice(dev_));
    CHECK(c && c->p_.ngpu == 1 && !kvs_ && !c->kvs_, "flash: hand-over from a context-parallel worker");
    const int per = p_.period, own = p_.own, own0 = p_.own0;
    CHECK(per % IDX_R == 0 && own0 % IDX_R == 0 && own % IDX_R == 0,  // (pf2c review L3: the ikb row math)
          "flash: cp_handover: TP layout not on index-block bounds (period %d own0 %d own %d)", per, own0, own);
    // periods [p0, p1) cover the rows [from, np) (whole periods: the rows past np are rewritten later anyway)
    const int p0 = from / per, nper = (np + per - 1) / per - p0;
    const size_t rbase = (size_t)base * own + (size_t)p0 * own;  // the slot region's first row + the skipped periods
    // [cp-host] across cards without peer access a default copy fails under WDDM (invalid argument): peer copies,
    // which the driver stages through host memory
    const int sdev = c->dev_;
    const bool xdev = sdev != dev_ && (cph_ || c->cph_);
    auto cp2 = [&](void* d, size_t dp, const void* s, size_t sp, size_t w, size_t h) {
        if (!(w && h)) return;
        if (xdev) {
            cudaMemcpy3DPeerParms q = {};
            q.srcPtr = make_cudaPitchedPtr(const_cast<void*>(s), sp, w, h);
            q.srcDevice = sdev;
            q.dstPtr = make_cudaPitchedPtr(d, dp, w, h);
            q.dstDevice = dev_;
            q.extent = make_cudaExtent(w, h, 1);
            CUDA_CHECK(cudaMemcpy3DPeerAsync(&q, st_));
        } else CUDA_CHECK(cudaMemcpy2DAsync(d, dp, s, sp, w, h, cudaMemcpyDefault, st_));
    };
    auto cp1 = [&](void* d, const void* s, size_t n) {
        if (xdev) CUDA_CHECK(cudaMemcpyPeerAsync(d, dev_, s, sdev, n, st_));
        else CUDA_CHECK(cudaMemcpyAsync(d, s, n, cudaMemcpyDefault, st_));
    };
    auto kv = [&](Layer& T, const Layer& S) {
        const size_t rk = (size_t)NKV * kv_hb(), rs = (size_t)NKV * 4 * kv_sf();
        const size_t c0 = (size_t)p0 * per + own0;  // first source row
        cp2(T.kc + rbase * rk, own * rk, S.kc + c0 * rk, per * rk, own * rk, nper);
        cp2(T.vc + rbase * rk, own * rk, S.vc + c0 * rk, per * rk, own * rk, nper);
        cp2((char*)T.ks + rbase * rs, own * rs, (const char*)S.ks + c0 * rs, per * rs, own * rs, nper);
        cp2((char*)T.vs + rbase * rs, own * rs, (const char*)S.vs + c0 * rs, per * rs, own * rs, nper);
        const size_t rb = (size_t)IDX_HD * 2;
        cp2((char*)T.ikb + rbase / IDX_R * rb, own / IDX_R * rb, (const char*)S.ikb + c0 / IDX_R * rb, per / IDX_R * rb, own / IDX_R * rb, nper);
        cp1(T.ik_tail, S.ik_tail, IDX_TAIL * IDX_HD * 4);
    };
    const int vl = p_.v1 - p_.v0, kl = p_.k1 - p_.k0;
    const int ch = 2 * kl * DK + vl * DV, chc = 2 * LNK * DK + LNV * DV;
    for (int li = 0; li < LAYERS; li++) {
        Layer& T = L_[li];
        const Layer& S = c->L_[li];
        if (!T.here) continue;
        if (T.full) kv(T, S);
        else {
            cp1(T.S, S.S + (size_t)p_.v0 * DK * DV, (size_t)vl * DK * DV * 4);
            cp2(T.conv_hist, ch * 4, S.conv_hist + p_.k0 * DK, chc * 4, (size_t)kl * DK * 4, 3);
            cp2(T.conv_hist + kl * DK, ch * 4, S.conv_hist + LNK * DK + p_.k0 * DK, chc * 4, (size_t)kl * DK * 4, 3);
            cp2(T.conv_hist + 2 * kl * DK, ch * 4, S.conv_hist + 2 * LNK * DK + p_.v0 * DV, chc * 4, (size_t)vl * DV * 4, 3);
        }
        if (T.ple_hist && S.ple_hist) cp1(T.ple_hist, S.ple_hist, (size_t)9 * RW * 4);
    }
    if (has_mtp_ && mtp_.kc && c->mtp_.kc) kv(mtp_, c->mtp_);
    cp1(stepc_, c->stepc_, 4);
    if (Rmin_ && c->Rmin_) cp1(Rmin_, c->Rmin_, (size_t)RW * 4);
    CUDA_CHECK(cudaStreamSynchronize(st_));
}

bool Worker::cp_snap_init() {
    if (snap_) return true;
    CHECK(cp_peer_ && p_.ngpu == 1, "flash: cp_snap_init on a worker without cp_link");
    CUDA_CHECK(cudaSetDevice(dev_));
    const int chc = 2 * LNK * DK + LNV * DV;
    so_s_.assign(LAYERS + 1, -1); so_c_.assign(LAYERS + 1, -1); so_p_.assign(LAYERS + 1, -1); so_i_.assign(LAYERS + 1, -1);
    struct Ent { long long off, n; const void* src; };
    std::vector<Ent> ents;
    std::vector<int> off(LAYERS + 2, 0);
    long long tot = 0;
    auto add = [&](std::vector<long long>& so, int li, const void* src, long long n) { so[li] = tot; ents.push_back({tot, n, src}); tot += (n + 255) / 256 * 256; };
    for (int li = 0; li <= LAYERS; li++) {  // (ws_state / pieces_of order and conditions)
        off[li] = (int)ents.size();
        if (li == LAYERS && !has_mtp_) continue;
        const Layer& L = li < LAYERS ? L_[li] : mtp_;
        if (L.S) {
            add(so_s_, li, L.S, (long long)LNV * DK * DV * 4);
            add(so_c_, li, L.conv_hist, (long long)3 * chc * 4);
        }
        if (L.ple_hist) add(so_p_, li, L.ple_hist, (long long)9 * RW * 4);
        if (L.ik_tail) add(so_i_, li, L.ik_tail, (long long)IDX_TAIL * IDX_HD * 4);
    }
    off[LAYERS + 1] = (int)ents.size();
    // (review L6: through dalloc_try, so the copy counts in the worker's memory / allocation tracking)
    void* buf = dalloc_try((size_t)tot);
    if (!buf) return false;
    std::vector<CpEnt> t;
    for (const Ent& x : ents) {
        CHECK(x.src && x.n % 16 == 0, "flash: state copy entry");
        t.push_back({(const char*)x.src, (char*)buf + x.off, x.n, 0, x.n});
    }
    const size_t tabn = std::max<size_t>(1, t.size()) * sizeof(CpEnt);
    void* tab = dalloc_try(tabn);
    snap_ = (char*)buf;
    snap_n_ = (size_t)tot;
    if (!tab) { cp_snap_free(); return false; }
    if (ckpt_fp16_env() && state16_env()) {  // (cp_ck_out runs on the checkpoint thread: no allocation there)
        ck16_ = (__half*)dalloc_try((size_t)LNV * DK * DV * 2);
        if (!ck16_) { cp_snap_free(); return false; }
    }
    CUDA_CHECK(cudaMemcpy(tab, t.data(), t.size() * sizeof(CpEnt), cudaMemcpyHostToDevice));
    if (!ckst_) CUDA_CHECK(cudaStreamCreateWithFlags(&ckst_, cudaStreamNonBlocking));
    snapoff_ = off;
    snaptab_ = tab;
    snaptab_n_ = tabn;
    return true;
}

void Worker::cp_snap_free() {
    if (!snap_) return;
    CUDA_CHECK(cudaSetDevice(dev_));
    cp_ck_sync();
    auto fr = [&](void* p, size_t n) {  // (a dalloc_try buffer: out of the tracking too)
        if (!p) return;
        CUDA_CHECK(cudaFree(p));
        for (size_t i = 0; i < allocs_.size(); i++)
            if (allocs_[i].first == p) { allocs_.erase(allocs_.begin() + i); wbytes_ -= n; break; }
    };
    fr(snap_, snap_n_);
    fr(snaptab_, snaptab_n_);
    fr(ck16_, (size_t)LNV * DK * DV * 2);
    ck16_ = nullptr;
    snap_ = nullptr;
    snaptab_ = nullptr;
    snap_n_ = snaptab_n_ = 0;
    if (ckst_) { CUDA_CHECK(cudaStreamDestroy(ckst_)); ckst_ = nullptr; }  // (review N3)
}

// one early-exit node per layer in every C batch graph (also in batches without a checkpoint: the copy has to come before
// each layer's push, so one kernel per batch cannot do it; review N1)
void Worker::cp_snap(int li) {
    if (!snap_ || !cp_peer_) return;
    const int e0 = snapoff_[li], e1 = snapoff_[li + 1];
    if (e1 <= e0) return;
    k_cp_snap<<<48, 512, 0, st_>>>(reinterpret_cast<const CpEnt*>(snaptab_) + e0, e1 - e0, cpdv_);
    KCHK("k_cp_snap");
}

// fp32 -> fp16 (saturated, to nearest) for D3 checkpoints under FLASH_CKPT_FP16
__global__ void k_ck_s16(const float* __restrict__ src, __half* __restrict__ dst, size_t n) {
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
        dst[i] = __float2half_rn(s16_sat(src[i]));
}
size_t Worker::cp_ck_out(const Worker* t, char* dst, size_t cap) {
    CHECK(snap_, "flash: cp_ck_out without a state copy");
    CUDA_CHECK(cudaSetDevice(dev_));
    const Plan& q = t->p_;
    const int vl = q.v1 - q.v0, kl = q.k1 - q.k0, ch = 2 * kl * DK + vl * DV, chc = 2 * LNK * DK + LNV * DV;
    size_t o = 0;
    auto cp = [&](const char* src, size_t n) {
        CHECK(o + n <= cap, "flash: D3 checkpoint past its blob (%zu + %zu > %zu)", o, n, cap);
        CUDA_CHECK(cudaMemcpyAsync(dst + o, src, n, cudaMemcpyDeviceToHost, ckst_));
        o += n;
    };
    for (int li = 0; li <= LAYERS; li++) {  // (TP rank t's pieces_of order, pend = false)
        if (li == LAYERS && !t->has_mtp_) break;
        const Layer& T = li < LAYERS ? t->L_[li] : t->mtp_;
        if (T.S) {
            CHECK(so_s_[li] >= 0, "flash: D3 checkpoint: layer %d has no DeltaNet state copy", li);
            if (ck16_) {
                const size_t nS = (size_t)vl * DK * DV;
                CHECK(o + nS * 2 <= cap, "flash: D3 checkpoint past its blob (%zu + %zu > %zu)", o, nS * 2, cap);
                k_ck_s16<<<256, 256, 0, ckst_>>>(reinterpret_cast<const float*>(snap_ + so_s_[li]) + (size_t)q.v0 * DK * DV, ck16_, nS);
                CUDA_CHECK(cudaMemcpyAsync(dst + o, ck16_, nS * 2, cudaMemcpyDeviceToHost, ckst_));
                o += nS * 2;
            } else cp(snap_ + so_s_[li] + (size_t)q.v0 * DK * DV * 4, (size_t)vl * DK * DV * 4);
            CHECK(o + (size_t)3 * ch * 4 <= cap, "flash: D3 checkpoint past its blob");
            const char* c = snap_ + so_c_[li];
            auto c2 = [&](size_t doff, size_t soff, size_t w) {
                CUDA_CHECK(cudaMemcpy2DAsync(dst + o + doff, (size_t)ch * 4, c + soff, (size_t)chc * 4, w, 3, cudaMemcpyDeviceToHost, ckst_));
            };
            c2(0, (size_t)q.k0 * DK * 4, (size_t)kl * DK * 4);
            c2((size_t)kl * DK * 4, (size_t)(LNK * DK + q.k0 * DK) * 4, (size_t)kl * DK * 4);
            c2((size_t)2 * kl * DK * 4, (size_t)(2 * LNK * DK + q.v0 * DV) * 4, (size_t)vl * DV * 4);
            o += (size_t)3 * ch * 4;
        }
        if (T.ple_hist) {
            CHECK(so_p_[li] >= 0, "flash: D3 checkpoint: layer %d has no PLE history copy", li);
            cp(snap_ + so_p_[li], (size_t)9 * RW * 4);
        }
        if (T.ik_tail) {
            CHECK(so_i_[li] >= 0, "flash: D3 checkpoint: layer %d has no key tail copy", li);
            cp(snap_ + so_i_[li], (size_t)IDX_TAIL * IDX_HD * 4);
        }
    }
    return o;
}

void Worker::cp_ck_sync() {
    if (!ckst_) return;
    CUDA_CHECK(cudaSetDevice(dev_));
    CUDA_CHECK(cudaStreamSynchronize(ckst_));
}

void Worker::cp_next(int want, int mine, int pos, int n, unsigned step, bool snap) {
    CHECK(cp_peer_ && (long long)pos + n <= std::min(rows_, cp_peer_->rows_),
          "flash: context-parallel batch [%d, %d) past the KV rows (%d / %d)", pos, pos + n, rows_, cp_peer_ ? cp_peer_->rows_ : 0);
    CHECK(!cph_ || n <= cph_rows_, "flash: context-parallel batch of %d rows past the host staging (%d)", n, cph_rows_);  // [cp-host]
    cpdh_[0] = want; cpdh_[1] = mine; cpdh_[2] = pos; cpdh_[3] = n;
    cpdh_[4] = (int)step;
    if (snap) {
        CHECK(snap_, "flash: a context-parallel checkpoint batch without a state copy");
        cp_ck_sync();  // (the previous checkpoint's copies out of the state copy first)
    }
    cpdh_[5] = snap ? 1 : 0;
    cp_set_ = true;
}

// [cp-pace] (see cp_wait) WDDM: work enqueued by this thread may still sit in the user-mode command buffer: submit it
// first (cudaStreamQuery flushes), else the peer waits for a push that was never sent. Bounded by the collective budget
void Worker::cp_pace_wait(int li, unsigned want) {
    volatile const unsigned* f = cp_peer_->cph_flag_ + li;
    if ((int)(*f - want) >= 0) return;
    (void)cudaStreamQuery(cpst_);
    (void)cudaStreamQuery(st_);
    if (dst_) (void)cudaStreamQuery(dst_);
    const auto t0 = std::chrono::steady_clock::now();
    const int budget = std::max(1000, qe_wd_budget_ms() > 0 ? qe_wd_budget_ms() : 20000);
    for (int i = 0; (int)(*f - want) < 0; i++) {
        std::this_thread::yield();
        if ((i & 1023) == 1023 && std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() > budget)
            CHECK(false, "flash: D3 host-paced wait: the peer's push of layer %d (want %u, seen %u) did not arrive in %d ms", li, want, *f, budget);
    }
}

void Worker::cp_wait(int li) {
    if (!cp_peer_) return;
    cp_hw_.store(li, std::memory_order_relaxed);
    if (cph_) {  // [cp-host] the peer's host flag, then its slots of this layer into own buffers
        // [cp-pace] host-paced: nothing of this layer is enqueued before the peer's push of it has landed (the host
        // reads the flag), so no queue of this card ever holds a wait on the other card (k_cp_wait stays as the check)
        const int want = cpdh_[0];
        if (want > 0 && g_cp_pace.load(std::memory_order_relaxed)) cp_pace_wait(li, (unsigned)want);
        k_cp_wait<<<1, 32, 0, st_>>>(cp_peer_->cph_flag_ + li, cpdv_);
        KCHK("k_cp_wait");
        const int e0 = cpoff_[li], e1 = cpoff_[li + 1];
        if (e1 <= e0) return;
        static const int nb = env_int("FLASH_CP_BLOCKS", 16);
        k_cp_pull<<<nb, 512, 0, st_>>>(reinterpret_cast<const CpEnt*>(cptab_pull_) + e0, e1 - e0, cpdv_, cp_peer_->cph_hdr_ + 2 * li);
        KCHK("k_cp_pull");
        return;
    }
    k_cp_wait<<<1, 32, 0, st_>>>(cpflag_ + li, cpdv_);
    KCHK("k_cp_wait");
}

void Worker::cp_push(int li) {
    if (!cp_peer_) return;
    cp_hp_.store(li, std::memory_order_relaxed);
    const int e0 = cpoff_[li], e1 = cpoff_[li + 1];
    if (e1 <= e0) return;
    static const int nb = env_int("FLASH_CP_BLOCKS", 16);
    CUDA_CHECK(cudaEventRecord(cpev_, st_));
    CUDA_CHECK(cudaStreamWaitEvent(cpst_, cpev_, 0));
    if (cph_)  // [cp-host] into own host slots, own host flag
        k_cp_push_host<<<nb, 512, 0, cpst_>>>(reinterpret_cast<const CpEnt*>(cptab_) + e0, e1 - e0, cpdv_, rbcur_, cpctr_ + li, cph_flag_ + li, cpctr_ + LAYERS + 1, cph_hdr_ + 2 * li);
    else
        k_cp_push<<<nb, 512, 0, cpst_>>>(reinterpret_cast<const CpEnt*>(cptab_) + e0, e1 - e0, cpdv_, rbcur_, cpctr_ + li, cp_peer_->cpflag_ + li, cpctr_ + LAYERS + 1);
    KCHK("k_cp_push");
}

// y (the all-reduced mixer / MoE sums before the residual update) is an accumulator: allreduce_add adds into it and its
// consumer (k_hc_write, the fused HC read) clears the rows it used, so it must be zero wherever a collective adds into
// it. Rows past pfbn_base_ are expert cache slots between big batches (bt_regs_), i.e. arbitrary bytes when a big batch
// takes them: those rows of y are cleared at the start of every big batch (inside its graph). Without this, a chunk whose
// all-reduce takes the generic path (allreduce_add into y + k_hc_write: a last chunk of < 3 x ngpu rows, or FLASH_AROV=0)
// added the sums to expert weights: NaN / garbage residual rows from that layer on (a server garble seen in testing: batches end at
// the checkpoints, e.g. [20986, 24576) = 3590 rows, last chunk 6 rows; flash_run never cut there).
static const bool g_lchk = env_int("FLASH_LEND_CHECK", 0) != 0;  // debug: lend_audit / lend_use
// FLASH_LEND_CHECK=1 (debug, once per card at the first prefill batch): every expert-cache slot (memory lent by the
// big-batch buffers' tails, the staging-ring extension, the K / V and indexer-key arrays' tails) against every buffer
// that is written while that memory is lent: all device allocations (those with lent parts reduced to their own
// part) and the sub-buffers carved out of them. Any overlap is logged with both owners. lend_use() then checks the
// run-time writes of the shared scratch (row GEMM workspace, MoE activations, pipeline slot 1) against the slots that
// hold a group at that moment.
void Worker::lend_audit() {
    if (!g_lchk || lend_done_) return;
    lend_done_ = true;
    struct Reg { uintptr_t a; size_t n; std::string what; };
    std::vector<Reg> regs;
    for (size_t i = 0; i < allocs_.size(); i++) {
        const uintptr_t a = (uintptr_t)allocs_[i].first;
        size_t n = allocs_[i].second;
        bool lend = false;
        for (auto& [la, own] : lend_own_) if (la == a) { n = std::min(n, own); lend = true; }
        if (n) regs.push_back({a, n, std::string(lend ? "own part of lending allocation #" : "allocation #") + std::to_string(i) +
                                         " (" + std::to_string(allocs_[i].second) + " B)"});
    }
    for (auto& [a, n, w] : lend_sub_) regs.push_back({a, n, w});
    lend_slots_.clear();
    long long nbt = 0, nkv = 0, nik = 0, nfx = 0, bad = 0;
    for (size_t i = 0; i < ec_slots_.size(); i++) {
        const EcSlot& sl = ec_slots_[i];
        if (sl.fx && !sl.live) continue;  // ([q4-i59] its piece given back: no memory)
        (sl.bt ? nbt : sl.fx ? nfx : sl.ik ? nik : nkv)++;
        lend_slots_.push_back({(uintptr_t)sl.addr, (int)i});
        const uintptr_t a = (uintptr_t)sl.addr, b = a + GRP_BYTES;
        for (const Reg& r : regs)
            if (a < r.a + r.n && b > r.a && bad++ < 12)
                fprintf(stderr, "[lendcheck] rank %d OVERLAP: %s slot %zu [%p, +%zu) with %s [%p, +%zu)\n", p_.rank,
                        sl.bt ? "bt" : sl.ss >= 0 ? "slot-state" : sl.fx ? "freed-VRAM" : sl.ik ? "indexer-key" : "KV-tail", i, (void*)a, (size_t)GRP_BYTES, r.what.c_str(), (void*)r.a, r.n);
    }
    // the bt regions themselves must not overlap own regions (slots are 256-aligned inside them)
    for (auto& [base, len] : bt_regs_)
        for (const Reg& r : regs)
            if ((uintptr_t)base < r.a + r.n && (uintptr_t)base + len > r.a && bad++ < 24)
                fprintf(stderr, "[lendcheck] rank %d OVERLAP: bt region [%p, +%zu) with %s [%p, +%zu)\n", p_.rank, (void*)base, len,
                        r.what.c_str(), (void*)r.a, r.n);
    std::sort(lend_slots_.begin(), lend_slots_.end());
    fprintf(stderr, "[lendcheck] rank %d: %zu slots (bt %lld, KV tail %lld, indexer keys %lld, freed VRAM %lld), %zu own regions, %zu sub-buffers: %lld overlaps\n",
            p_.rank, ec_slots_.size(), nbt, nkv, nik, nfx, regs.size(), lend_sub_.size(), bad);
}

void Worker::lend_use(const void* p, size_t bytes, const char* what) {
    if (!g_lchk || lend_slots_.empty() || !bytes) return;
    static thread_local int nrep = 0;
    const uintptr_t a = (uintptr_t)p, b = a + bytes;
    auto it = std::lower_bound(lend_slots_.begin(), lend_slots_.end(), std::make_pair(a >= GRP_BYTES ? a - GRP_BYTES + 1 : 0, -1));
    for (; it != lend_slots_.end() && it->first < b; ++it) {
        const EcSlot& sl = ec_slots_[it->second];
        if (sl.ci < 0 || (sl.bt && bt_taken_)) continue;  // empty, or taken back for this big batch
        if (it->first + GRP_BYTES > a && nrep++ < 12)
            fprintf(stderr, "[lendcheck] rank %d WRITE into a lent slot: %s [%p, +%zu) hits %s slot %d (group %d) at %p\n", p_.rank, what,
                    p, bytes, sl.bt ? "bt" : sl.ss >= 0 ? "slot-state" : sl.fx ? "freed-VRAM" : sl.ik ? "indexer-key" : "KV-tail", it->second, sl.ci, (void*)it->first);
    }
}

void Worker::bt_clear_y(int n) {
    if (n > bt_own_) CUDA_CHECK(cudaMemsetAsync(y_ + (size_t)bt_own_ * H, 0, (size_t)(n - bt_own_) * H * 4, st_));
}

// [qfn-pf-carve] prefill passes run with the context preference "prefer shared" (restored to the driver default when
// the call returns), so the pass's compute and comm kernels share one SM configuration while decode never sees it
// (device-wide it cost c=8 +1.7 %: the grouped decode MoE kernels live on L1). Eager prefill launches (the staging skip
// runs batches eagerly) take it at launch; prefill graphs also carry it per kernel node (graph_carve). FLASH_PF_CACHEPREF=0: off.
// (Not on prefill() / prefill_mtp / prefill_batch_mtp eager runs; their graphs do get the node carveout: review L3.)
struct PfCachePref {
    // review M1 / L1 / L2: counted per device (overlapping users on a card do not undo each other), restores the value it
    // replaced, skipped where another engine decodes on the same card meanwhile (pipeline stage workers of
    // FLASH_PAR=pp_prefill, several workers per card); clears only the error of its own failed call
    static std::atomic<int>* cnt() { static std::atomic<int> c[64]; return c; }
    static cudaFuncCache* prev() { static cudaFuncCache p[64]; return p; }
    static std::mutex& mu() { static std::mutex m; return m; }
    int dev = -1;
    PfCachePref(int d, bool shared_card) {
        static const bool e = env_int("FLASH_PF_CACHEPREF", 1) != 0;
        if (!e || shared_card || d < 0 || d >= 64) return;
        std::lock_guard<std::mutex> lk(mu());
        if (cnt()[d].load() == 0) {
            cudaFuncCache was = cudaFuncCachePreferNone;
            if (cudaDeviceGetCacheConfig(&was) != cudaSuccess || cudaDeviceSetCacheConfig(cudaFuncCachePreferShared) != cudaSuccess) {
                (void)cudaGetLastError();
                return;
            }
            prev()[d] = was;
        }
        cnt()[d]++;
        dev = d;
    }
    ~PfCachePref() {
        if (dev < 0) return;
        std::lock_guard<std::mutex> lk(mu());
        if (--cnt()[dev] == 0 && cudaDeviceSetCacheConfig(prev()[dev]) != cudaSuccess) (void)cudaGetLastError();
    }
};

// the position from which prefill rows attend one by one (k_qsa_dec / k_qsa_rowt) instead of k_qsa_pfsel; FLASH_PFSEL_MAX
// overrides. [q4pf-rowt-all] Qwen4 build: 0 (k_qsa_rowt from the first selection on: k_qsa_pfsel runs 4 warps per SM
// there, 10K 1.205 -> 1.156 s); Flash-Next: kPfselMax
long long Worker::pfsel_max() {
#ifdef QE_Q35
    constexpr long long d = 0;
#else
    constexpr long long d = kPfselMax;
#endif
    static const long long v = env_set("FLASH_PFSEL_MAX") ? (long long)env_double("FLASH_PFSEL_MAX", (double)d) : d;
    return v;
}

void Worker::prefill_batch(const int* tokens, int pos, int n, const bf16* ple_rows, int* out, const int* mtp_toks, bool last,
                           int* draft, bool ple_pinned) {
    tp_stamp();  // [q4cp-smres] (a TP prefill batch counts as TP work)
    qe_wd_crumb(wdid_, dev_, "prefill batch (pos, rows)", pos, n);
    CUDA_CHECK(cudaSetDevice(dev_));
    PfCachePref pcp(dev_, p_.pp() || card_workers_ > 1);
    CHECK(n >= 1 && n <= pfbn_, "flash prefill_batch n=%d", n);
    ht_fin_ = 0;  // (FLASH_HOSTT: the next step's GPU-idle phase would span this prefill: no sample, qfn_redund review L5)
    CHECK(pos + n <= max_ctx_, "flash: context %d > %d", pos + n, max_ctx_);
    // cold groups staged by the copy engine for batches of >= FLASH_PF_STAGE_MIN rows (default kPfStageMin; short ones
    // read only the groups they touch, zero-copy)
    const bool staged = pfs_ring_ && n >= pfs_min_rows() && (n + PFM - 1) / PFM > 1 && (!dt_ || dt_stage_on());
    pfs_now_ = staged;
    bt_want_ = prefill_borrow_tails(format_, n, pfbn_base_, staged, pfs_ext_lent_) || lend_take(n);
    al_want_ = n > pfbn_mid_;
    CHECK(!bt_want_ || ec_on_ || !ec_n_, "flash: big batch without the expert cache");
    CHECK(!al_want_ || al_room(pos + ctx_off_ + n), "flash: batch of %d rows on the KV tails at context %lld (pf_batch())", n, (long long)(pos + ctx_off_ + n));
    static const bool pft_host = env_int("FLASH_PFT_HOST", 0);  // debug: host phases
    const double th0 = pft_host ? now_s() : 0.0;
    kv_pf_pe_cap_ = kv_pf_pe_cap(n);
    ec_tick(pos + n, 1);
    kv_pf_pe_cap_ = 0;
    const double th1 = pft_host ? now_s() : 0.0;
    bt_want_ = al_want_ = false;  // (the next tick gives the tails back to the cache unless it is another big batch)
    if (pos == 0 && pf_ehits_ && pf_warm_on())
        CUDA_CHECK(cudaMemsetAsync(pf_ehits_, 0, (size_t)LAYERS * NE * 4, st_));
    pfs_kv_snap();
    // the ring extension: always (own memory) or while the cache has given its slots back (a big batch; the graph key
    // has n, so a replay always sees the same choice)
    pfs_full_ = pfs_ext_ ? (!pfs_ext_lent_ || bt_taken_) : true;
    if (!pfs_plan() && dt_) pfs_now_ = false;  // ([disk-tier-r5] disk mode stages only by the plan)
    xs_now_ = dt_xstage_now(n);  // [disk-tier-r5b] (after pfs_now_ and pfs_full_: the ring is free for it this batch)
    // [q4pf-pfsgraph] a staged batch whose host-backed groups all have live cache copies copies nothing: run it as a
    // normal batch (the cache table points every group to its slot: the same weights) instead of eagerly (the staged
    // batches launch eagerly; 1 card at 10K: ~350 ms of host launches per 4096-row batch, the GPU starved at batch
    // starts). Same batch split (pf_batch_rows does not look at this): bit-identical. FLASH_PFS_GRAPH=0 off
    {
#ifdef QE_Q35
        static const bool pg = env_int("FLASH_PFS_GRAPH", 1) != 0;
#else
        static const bool pg = env_int("FLASH_PFS_GRAPH", 0) != 0;
#endif
        bool none = pfs_skip_;
        for (int li = 0; li < LAYERS && none; li++) none = pfs_plan_[li].empty();
        if (pg && none) { pfs_skip_ = false; pfs_now_ = false; }
    }
    use(pfb_);
    pf_ = true;
    rd_pos_ = pos;
    const unsigned sel = batch_sel(pos, n);
    memcpy(pfh_tok_, tokens, (size_t)n * 4);
    CHECK(ple_rows || !layer_here(PLE_LAYER), "flash: n-gram rows missing for the PLE layer");
    if (ple_rows && !ple_pinned) memcpy(pfh_ple_, ple_rows, (size_t)n * H * 2);
    const bf16* ple_src = ple_rows && ple_pinned ? ple_rows : pfh_ple_;
    static const bool mtp_in = env_int("FLASH_MTPB", 1);  // MTP fill inside the batch pipeline
    mtpb_ = mtp_toks && has_mtp_ && mtp_in && (n + PFM - 1) / PFM > 1;
    mtpb_last_ = last;
    if (mtpb_) memcpy(pfh_mt_, mtp_toks, (size_t)n * 4);
    const int nch = (n + PFM - 1) / PFM;
    // long contexts: QSA prefill attention per row (k_qsa_dec) instead of the row-group kernel (k_qsa_pfsel): the union
    // of 8 rows' selected blocks grows with the context (x1.35 of one row at 2K, ~x3.2 at 60-90K), so pfsel's per-tile
    // work for 96 q rows is mostly masked there (2 GPUs 90K: 17.45 -> 16.91 s; 16K: 3.093 vs 3.114 s, pfsel kept below
    // kPfselMax positions (90K: 32768 17.09 s, 16384 17.02, 8192 16.93, 0 16.91); KL at 90K 8.7e-3 vs run-to-run noise 3.8e-2)
    // FLASH_PFSEL_MAX: the position from which prefill rows attend one by one (default kPfselMax; [q4pf-pfsel-deep])
    pfdec_ = (long long)pos >= pfsel_max();
    // pipeline hop overlapped chunk by chunk inside the graph (FLASH_PP_HOP_OV, default on; multi-chunk batches on the
    // overlapped all-reduce path): the graph holds the buffer addresses, so the key has the buffer parity
    static const bool hov = env_int("FLASH_PP_HOP_OV", 1) && env_int("FLASH_AROV", 1) && !g_kchk;
    pp_hov_ = p_.pp() && hov && nch > 1 && !pf1r_ok(n);  // (the one-rank trunk reads the whole batch at once: hop outside)
    CHECK(!pp_hov_ || ((p_.first() || pp_hin_) && (p_.last() || pp_hout_ || pp_skip_out_)), "flash: pipeline stage %d: no hop buffers (pp_io)", p_.stage);
    const long long key = ((long long)sel << 24) | ((long long)n << 3) | ((long long)sampling_ << 1) | (prev_m_ > 0 ? 1 : 0) |
                          ((long long)pp_hov_ << 57) | ((long long)(pp_hov_ ? pp_par_ : 0) << 60) |
                          ((long long)pfdec_ << 59) |
                          ((long long)con_ << 50) |
                          ((long long)mtpb_ << 61) | ((long long)(mtpb_ && last) << 62) | ((long long)pfs_now_ << 58) |
                          ((long long)(pfs_now_ && pfs_full_) << 2) |  // (the ring extension: as prefill_multi's key, qfn_p1_stage review L3)
                          // [disk-tier-r5bfix] (review L1) the exact staging (k_dt_xplan runs) and its ring extent (the extension while this
                          // batch holds it); bits 20 / 21 are free: n <= 32 x PFM = 65,536 rows ends at bit 19
                          ((long long)xs_now_ << 20) | ((long long)(xs_now_ && pfs_full_ && pfs_ext_) << 21) |
                          ((long long)bt_taken_ << 22);
    const double th2 = pft_host ? now_s() : 0.0;
    // pipeline stage: the previous stage's rows into the batch R (after ec_tick gave the big-batch tails back), this
    // stage's rows out of it after the launch; both on the stream, outside the graph
    if (!pp_hov_) pp_in_rows(pfb_.R, n);
    gprio_rows_ = n;  // (graph node priorities for big batches only, inst_graph)
    // the PLE rows outside the graph ([qfn-pf-bgap]): from the caller's pinned rows or this worker's staging buffer
    if (layer_here(PLE_LAYER)) CUDA_CHECK(cudaMemcpyAsync(pler_, ple_src, (size_t)n * H * 2, cudaMemcpyHostToDevice, st_));
    if (cp_peer_) {  // [q4cp] this batch's wait / push numbers and the one-card step count (outside the graph)
        CHECK(cp_set_ && pf1r_ok(n), "flash: context-parallel batch without cp_next / not on the one-rank trunk (n %d)", n);
        if (cpt_cap_) {  // [q35-dfl-ctx] where this batch's rows land in the TP ranks' D3 tap buffers
            const int rel = pos - cpt_lo_;
            CUDA_CHECK(cudaMemcpyAsync(cpt_rel_d_, &rel, 4, cudaMemcpyHostToDevice, st_));
        }
        CUDA_CHECK(cudaMemcpyAsync(cpdv_, cpdh_, 6 * 4, cudaMemcpyHostToDevice, st_));  // ([5]: the state copy, q35-d3-ckpt)
        CUDA_CHECK(cudaMemcpyAsync(stepc_, cpdh_ + 4, 4, cudaMemcpyHostToDevice, st_));
        cp_set_ = false;
    }
    run_cached(pbgraphs_, key, [&] {
        CUDA_CHECK(cudaMemcpyAsync(cposd_, cposh_, (size_t)2 * nch * 4, cudaMemcpyHostToDevice, st_));
        CUDA_CHECK(cudaMemcpyAsync(toks_, pfh_tok_, (size_t)n * 4, cudaMemcpyHostToDevice, st_));
        if (mtpb_) CUDA_CHECK(cudaMemcpyAsync(mtok_, pfh_mt_, (size_t)n * 4, cudaMemcpyHostToDevice, st_));
        bt_clear_y(n);
        comm_begin_unit(ctr_, st_);
        trunk_batch(n, sel);
        if (cp_peer_) {  // join the pushes
            CUDA_CHECK(cudaEventRecord(cpjn_, cpst_));
            CUDA_CHECK(cudaStreamWaitEvent(st_, cpjn_, 0));
        }
        CUDA_CHECK(cudaMemcpyAsync(pfh_out_, otok_, 4, cudaMemcpyDeviceToHost, st_));
        if (mtpb_) CUDA_CHECK(cudaMemcpyAsync(pfh_out_ + 1, motok_, 4, cudaMemcpyDeviceToHost, st_));
    });
    if (!pp_hov_) pp_out_rows(pfb_.R, n);
    pp_hov_ = false;
    pp_hin_ = nullptr;
    pp_hout_ = nullptr;
    pp_nxo_ = 0;
    pp_skip_out_ = false;
    const double th3 = pft_host ? now_s() : 0.0;
    CUDA_CHECK(cudaStreamSynchronize(st_));
    CUDA_CHECK(cudaGetLastError());
    if (pft_host) {
        const double te = now_s();
        fprintf(stderr, "[pft] rank %d pos %d n %d: tick %.2f ms, prep %.2f, launch %.2f, sync %.2f | at %.3f end %.3f\n", p_.rank, pos, n, (th1 - th0) * 1e3,
                (th2 - th1) * 1e3, (th3 - th2) * 1e3, (te - th3) * 1e3, th0 * 1e3, te * 1e3);
    }
    if (qnan_rec_) {
        for (int k = 0; k < qnan_n_; k++)
            if (qnan_rec_[4 * k] || qnan_rec_[4 * k + 1] || qnan_rec_[4 * k + 2]) {
                fprintf(stderr, "[qpf_nan] rank %d first non-finite at check %d (layer %d chunk pos %d, exchange %u): own q %u, received q %u, attention out %u\n",
                        p_.rank, k, qnan_meta_[k].first, qnan_meta_[k].second, qnan_rec_[4 * k + 3], qnan_rec_[4 * k], qnan_rec_[4 * k + 1], qnan_rec_[4 * k + 2]);
                break;
            }
        fprintf(stderr, "[qpf_nan] rank %d: %d checks\n", p_.rank, qnan_n_);
    }
    static const bool ecv = env_int("FLASH_EC_VERIFY", 0);
    if (ecv) { char w[48]; snprintf(w, sizeof(w), "after prefill batch pos %d", pos); ec_verify(w); }
    if (dfl_ && !p_.pp()) dfl_prefill_end(pos, n);  // [q35-dflash-build] the batch's last rows into the drafter's ring
    *out = pfh_out_[0];
    if (draft) *draft = mtpb_ ? pfh_out_[1] : -1;
    const bool done_mtp = mtpb_;
    mtpb_ = false;
    if (draft && !done_mtp) *draft = -2;  // not handled here: the caller runs prefill_batch_mtp
    pfs_now_ = false;
    xs_now_ = false;  // ([disk-tier-r5bfix] review N1)
    pfs_log();
    pfs_skip_ = false;
    pfdec_ = false;
    pf_ = false;
    use(dec_);
    prev_m_ = 0;  // prefill rows are committed already
}

