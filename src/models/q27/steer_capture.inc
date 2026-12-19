// 27B worker (Worker: one card): activation steering and capture. Lines 3712-3794 of engine_worker.cpp before the q27 split.
// Holds: set_steer, set_steer_slot, steer_arg, cap_begin / cap_end, capture_rows, set_rope_delta.
// Piece of engine_worker.cpp, included there at file scope in the old order; not a standalone file.
// ---------------------------------------------------------------- activation steering (QE_STEER)
void Worker::set_steer(int nv, const int* flo, const int* fhi, const float* w) {
    CUDA_CHECK(cudaSetDevice(device));
    CHECK(!steer_w_, "steering vectors set twice");
    CHECK(nv >= 1, "no steering vectors");
    const int ns = std::max(1, (int)slots_.size()), L = c_.layers, H = c_.hidden;
    CHECK(ns <= 256, "steering: %d slots (row map holds 8 bits)", ns);
    steer_nv_ = nv;
    for (int v = 0; v < nv; v++) {
        CHECK(flo[v] >= 0 && fhi[v] < L && flo[v] <= fhi[v], "steering vector %d: layers %d..%d", v, flo[v], fhi[v]);
        steer_lo_ = std::min(steer_lo_, flo[v]);
        steer_hi_ = std::max(steer_hi_, fhi[v]);
    }
    steer_lo_v_.assign(flo, flo + nv);
    steer_hi_v_.assign(fhi, fhi + nv);
    const size_t wn = (size_t)nv * 2 * L * H;
    steer_w_ = (float*)dalloc(wn * 4, false);
    CUDA_CHECK(cudaMemcpy(steer_w_, w, wn * 4, cudaMemcpyHostToDevice));
    steer_sl_d_ = (int*)dalloc((size_t)ns * 16, false);
    steer_sc_d_ = (float*)dalloc((size_t)ns * 4, false);
    steer_sl_h_.assign((size_t)ns * 4, 0);
    for (int s = 0; s < ns; s++) steer_sl_h_[(size_t)s * 4] = -1, steer_sl_h_[(size_t)s * 4 + 3] = -1;
    steer_sc_h_.assign(ns, 0.f);
    CUDA_CHECK(cudaMemcpy(steer_sl_d_, steer_sl_h_.data(), (size_t)ns * 16, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(steer_sc_d_, steer_sc_h_.data(), (size_t)ns * 4, cudaMemcpyHostToDevice));
}

void Worker::set_steer_slot(int s, int vec, int mode, int lo, int hi, float scale) {
    if (!steer_w_) return;
    CHECK(vec >= -1 && vec < steer_nv_, "steering vector %d of %d", vec, steer_nv_);
    if (vec >= 0)
        CHECK((mode == 0 || mode == 1) && lo >= steer_lo_v_[vec] && hi <= steer_hi_v_[vec] && lo <= hi,
              "steering vector %d: mode %d layers %d..%d (vector layers %d..%d)", vec, mode, lo, hi, steer_lo_v_[vec],
              steer_hi_v_[vec]);
    int q[4] = {vec, vec >= 0 ? mode : 0, vec >= 0 ? lo : 0, vec >= 0 ? hi : -1};
    const float sc = vec >= 0 ? scale : 0.f;
    int* h = &steer_sl_h_.at((size_t)s * 4);
    if (std::equal(q, q + 4, h) && steer_sc_h_.at(s) == sc) return;
    std::copy(q, q + 4, h);
    steer_sc_h_[s] = sc;
    CUDA_CHECK(cudaSetDevice(device));
    steer_set_slot(steer_sl_d_ + (size_t)s * 4, steer_sc_d_ + s, q[0], q[1], q[2], q[3], sc, stream);
}

SteerArg Worker::steer_arg(int li, int slot) const {
    SteerArg a;
    if (!steer_w_ || li < steer_lo_ || li > steer_hi_) return a;
    a.w = steer_w_;
    a.sl = steer_sl_d_;
    a.sc = steer_sc_d_;
    a.li = li;
    a.layers = c_.layers;
    a.slot = std::max(0, slot);
    return a;
}

void Worker::cap_begin(int r0) {
    CUDA_CHECK(cudaSetDevice(device));
    const size_t n = (size_t)c_.layers * c_.hidden;
    if (!cap_buf_) cap_buf_ = (float*)dalloc(n * 4, false);
    CUDA_CHECK(cudaMemsetAsync(cap_buf_, 0, n * 4, stream));
    cap_ = cap_buf_;
    cap_r0_ = r0;
}

void Worker::cap_end(float* host) {
    CUDA_CHECK(cudaSetDevice(device));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    if (host && cap_buf_)
        CUDA_CHECK(cudaMemcpy(host, cap_buf_, (size_t)c_.layers * c_.hidden * 4, cudaMemcpyDeviceToHost));
    cap_ = nullptr;
}

void Worker::capture_rows(int li, int m) {
    const int skip = std::max(0, std::min(m, cap_r0_ - std::max(0, pf_p0_)));
    steer_capture(resid_, m, skip, c_.hidden, cap_ + (size_t)li * c_.hidden, stream);
}

void Worker::set_rope_delta(int delta) {
    CUDA_CHECK(cudaSetDevice(device));
    CUDA_CHECK(cudaMemcpy(slots_.at(cur_slot_).rdelta, &delta, 4, cudaMemcpyHostToDevice));
}

