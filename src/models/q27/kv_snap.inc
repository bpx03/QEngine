// 27B worker (Worker: one card): reset and snapshots. Lines 1663-1830 of engine_worker.cpp before the q27 split.
// Holds: reset, snapshot_bytes, snap_issue / snap_join / snap_host_wait, snap grace, snapshot_save(_async), snapshot_restore, slot_small_save / restore.
// Piece of engine_worker.cpp, included there at file scope in the old order; not a standalone file.
void Worker::reset() {
    CUDA_CHECK(cudaSetDevice(device));
    snap_join();
    CUDA_CHECK(cudaMemsetAsync(dn_cur_, 0, 4, stream));
    CUDA_CHECK(cudaMemsetAsync(dn_save_, 0, 4, stream));
    if (dn_pn_) CUDA_CHECK(cudaMemsetAsync(dn_pn_, 0, 8, stream));
    for (auto& L : layers_) {
        if (L.full) continue;
        CUDA_CHECK(cudaMemsetAsync(L.dn.S, 0, dn_slot_floats_ * 4, stream));  // slot 0
        CUDA_CHECK(cudaMemsetAsync(L.dn.hist, 0, (size_t)kConvRing * dn_ch_ * 2, stream));
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
}

size_t Worker::snapshot_bytes() const {
    return (size_t)c_.n_lin() * (dn_slot_floats_ * 4 + (size_t)kConvRing * dn_ch_ * 2);
}

// [q27-snapasync] the side-stream copies of the snapshot staged by snapshot_save_async (the copy engine runs
// device-to-host copies in order: a small read the host waits for queues behind them)
void Worker::snap_issue() {
    if (!snap_dst_) return;
    const size_t hb = (size_t)kConvRing * dn_ch_ * 2;
    CUDA_CHECK(cudaStreamWaitEvent(snap_st_, snap_ev0_, 0));
    char* d = (char*)snap_dst_;
    int li = 0;
    for (auto& L : snap_S_) {
        CUDA_CHECK(cudaMemcpyAsync(d, L, dn_slot_floats_ * 4, cudaMemcpyDeviceToHost, snap_st_));
        d += dn_slot_floats_ * 4;
        CUDA_CHECK(cudaMemcpyAsync(d, (char*)snap_hist_ + li * hb, hb, cudaMemcpyDeviceToHost, snap_st_));
        d += hb;
        li++;
    }
    CUDA_CHECK(cudaEventRecord(snap_ev_, snap_st_));
    snap_dst_ = nullptr;
}

void Worker::snap_join() {
    if (!snap_pend_ || snap_in_grace_) return;
    cudaStreamCaptureStatus cs;
    CUDA_CHECK(cudaStreamIsCapturing(stream, &cs));
    // (inside a capture the wait cannot be recorded: every capturing entry joins before it begins; review L1)
    CHECK(cs == cudaStreamCaptureStatusNone, "snapshot copy pending inside a stream capture (GPU%d)", device);
    snap_issue();
    CUDA_CHECK(cudaStreamWaitEvent(stream, snap_ev_, 0));
    snap_pend_ = false;
}

void Worker::snap_host_wait() {
    if (!snap_host_) return;
    CUDA_CHECK(cudaSetDevice(device));  // (called from the Engine thread: review L4)
    snap_issue();
    CUDA_CHECK(cudaEventSynchronize(snap_ev_));
    snap_host_ = false;
}

bool Worker::snap_grace_begin(bool safe, bool issue) {
    // a call nested in a grace call must itself be safe beside the copy (review L2): today only the one-row run_ /
    // forward of a one-token prefill pass
    CHECK(!snap_in_grace_ || safe, "unsafe call nested in a snapshot grace call (GPU%d)", device);
    if (!snap_pend_ || snap_in_grace_) return false;
    if (safe && cur_slot_ == snap_slot_) {
        snap_in_grace_ = true;
        if (issue) snap_issue();  // (a call that waits for its own work on the host: the copies run beside it)
        return true;
    }
    snap_join();
    return false;
}

void Worker::snap_grace_end(bool g) {
    if (!g) return;
    snap_in_grace_ = false;
    snap_join();  // (issues the copies first: they run beside the launched step)
}

void Worker::snapshot_save_async(void* dst) {
    CUDA_CHECK(cudaSetDevice(device));
    if (!snap_st_) return snapshot_save(dst);
    snap_join();  // a previous copy still reads the staged rings
    if (dn_pn_) dn_flush_cur(stream);  // the state after the last step's accepted rows (no pending rows after it)
    CUDA_CHECK(cudaStreamSynchronize(stream));
    int cur;
    CUDA_CHECK(cudaMemcpy(&cur, dn_cur_, 4, cudaMemcpyDeviceToHost));
    const size_t hb = (size_t)kConvRing * dn_ch_ * 2;
    int li = 0;
    snap_S_.clear();
    for (auto& L : layers_) {
        if (L.full) continue;
        CUDA_CHECK(cudaMemcpyAsync((char*)snap_hist_ + li * hb, L.dn.hist, hb, cudaMemcpyDeviceToDevice, stream));
        snap_S_.push_back(L.dn.S + (size_t)cur * dn_slot_floats_);
        li++;
    }
    CUDA_CHECK(cudaEventRecord(snap_ev0_, stream));
    snap_dst_ = dst;
    snap_pend_ = snap_host_ = true;
    snap_slot_ = cur_slot_;
    // issued at once: the copies run beside the host's turnaround before the step and the step itself (issued only at the
    // step's launch, TP3 replies ended 1.6 ms later: the copies then shared PCIe with the step's exchange). The host's
    // small reads before the step avoid the copy engine (first token read before the snapshot, lookup count mapped)
    snap_issue();
}

void Worker::snapshot_save(void* dst) {
    CUDA_CHECK(cudaSetDevice(device));
    snap_join();
    if (dn_pn_) {  // the state after the last step's accepted rows
        dn_flush_cur(stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }
    int cur;
    CUDA_CHECK(cudaMemcpy(&cur, dn_cur_, 4, cudaMemcpyDeviceToHost));
    char* d = (char*)dst;
    for (auto& L : layers_) {
        if (L.full) continue;
        CUDA_CHECK(cudaMemcpyAsync(d, L.dn.S + (size_t)cur * dn_slot_floats_, dn_slot_floats_ * 4,
                                   cudaMemcpyDefault, stream));
        d += dn_slot_floats_ * 4;
        CUDA_CHECK(cudaMemcpyAsync(d, L.dn.hist, (size_t)kConvRing * dn_ch_ * 2,
                                   cudaMemcpyDefault, stream));
        d += (size_t)kConvRing * dn_ch_ * 2;
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
}

void Worker::snapshot_restore(const void* src) {
    CUDA_CHECK(cudaSetDevice(device));
    snap_join();  // (the source may be the snapshot in flight; the state it overwrites is the one being copied)
    CUDA_CHECK(cudaMemsetAsync(dn_cur_, 0, 4, stream));
    if (dn_pn_) CUDA_CHECK(cudaMemsetAsync(dn_pn_, 0, 8, stream));
    const char* d = (const char*)src;
    for (auto& L : layers_) {
        if (L.full) continue;
        CUDA_CHECK(cudaMemcpyAsync(L.dn.S, d, dn_slot_floats_ * 4, cudaMemcpyDefault, stream));
        d += dn_slot_floats_ * 4;
        CUDA_CHECK(cudaMemcpyAsync(L.dn.hist, d, (size_t)kConvRing * dn_ch_ * 2,
                                   cudaMemcpyDefault, stream));
        d += (size_t)kConvRing * dn_ch_ * 2;
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
}

size_t Worker::slot_small_bytes() const { return sizeof(SampleParams) + 16 + pen_state_bytes(c_.vocab); }

void Worker::slot_small_save(int slot, void* host) {
    CUDA_CHECK(cudaSetDevice(device));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    SeqSlot& sl = slots_.at(slot);
    char* h = (char*)host;
    CUDA_CHECK(cudaMemcpy(h, sl.sp, sizeof(SampleParams), cudaMemcpyDeviceToHost));
    h[sizeof(SampleParams)] = sl.sampling;
    CUDA_CHECK(cudaMemcpy(h + sizeof(SampleParams) + 16, sl.pen, pen_state_bytes(c_.vocab), cudaMemcpyDeviceToHost));
}

void Worker::slot_small_restore(int slot, const void* host) {
    CUDA_CHECK(cudaSetDevice(device));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    SeqSlot& sl = slots_.at(slot);
    const char* h = (const char*)host;
    SampleParams p;
    memcpy(&p, h, sizeof(p));
    if (p.pen) p.pen = sl.pen;  // (the parameters point at their own slot's counts)
    CUDA_CHECK(cudaMemcpy(sl.sp, &p, sizeof(p), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(sl.pen, h + sizeof(SampleParams) + 16, pen_state_bytes(c_.vocab), cudaMemcpyHostToDevice));
    sl.sampling = h[sizeof(SampleParams)] != 0;
    if (slot == cur_slot_) sampling = sl.sampling;
}

