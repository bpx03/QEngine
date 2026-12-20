// Flash-Next / Qwen4 engine: activation steering (QE_STEER). Lines 6802-6911 of flash.cu before the R5 split.
// Holds: set_steer, set_steer_slot, steer_arg, steer, cap_begin / cap_end, steer_flush.
// A piece of engine.cu, included there inside namespace flash (after tier_cache.cuh); not a standalone file.
// ---------------------------------------------------------------- activation steering (QE_STEER)
void Worker::set_steer(int nv, const int* flo, const int* fhi, const float* w, const float* w2) {
    CUDA_CHECK(cudaSetDevice(dev_));
    CHECK(!steer_w_, "flash: steering vectors set twice");
    CHECK(nv >= 1, "flash: no steering vectors");
    const int ns = std::max(1, (int)slots_.size());
    steer_nv_ = nv;
    for (int v = 0; v < nv; v++) {
        CHECK(flo[v] >= 0 && fhi[v] < LAYERS && flo[v] <= fhi[v], "flash: steering vector %d: layers %d..%d", v, flo[v], fhi[v]);
        steer_lo_ = std::min(steer_lo_, flo[v]);
        steer_hi_ = std::max(steer_hi_, fhi[v]);
    }
    steer_lo_v_.assign(flo, flo + nv);
    steer_hi_v_.assign(fhi, fhi + nv);
    const size_t wn = (size_t)nv * 2 * LAYERS * H;
    steer_w_ = (float*)dalloc(wn * 4);
    CUDA_CHECK(cudaMemcpy(steer_w_, w, wn * 4, cudaMemcpyHostToDevice));
    steer_sl_d_ = (int*)dalloc((size_t)ns * 4 * 4);
    steer_sc_d_ = (float*)dalloc((size_t)ns * 4);
    steer_csl_d_ = (int*)dalloc(4 * 4);
    steer_csc_d_ = (float*)dalloc(4);
    steer_sl_h_.assign((size_t)ns * 4, 0);
    for (int s = 0; s < ns; s++) steer_sl_h_[(size_t)s * 4] = -1;
    steer_sc_h_.assign(ns, 0.f);
    CUDA_CHECK(cudaMemcpy(steer_sl_d_, steer_sl_h_.data(), (size_t)ns * 16, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(steer_csl_d_, steer_sl_h_.data(), 16, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(steer_sc_d_, steer_sc_h_.data(), (size_t)ns * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(steer_csc_d_, steer_sc_h_.data(), 4, cudaMemcpyHostToDevice));
    // fused-path corrections: dw[v][mode][li] = the fused down weights of layer li + 1's attention HC read applied to
    // w[v][mode][li] on each stream, by the decode down kernel itself (row s of a 4-row input = w in stream s)
    steer_dw_ = (float*)dalloc((size_t)nv * 2 * LAYERS * HC * HCD_ROWS * 4);
    float* tmp = (float*)dalloc((size_t)HC * RW * 4);
    for (int vm = 0; vm < 2 * nv; vm++) {
        const int v = vm / 2;
        for (int li = std::max(1, flo[v]); li <= std::min(fhi[v], LAYERS - 2); li++) {
            const HcW& hw = L_[li + 1].hca;
            if (!hw.uq || !hcp_) continue;
            CUDA_CHECK(cudaMemsetAsync(tmp, 0, (size_t)HC * RW * 4, st_));
            for (int s2 = 0; s2 < HC; s2++)
                CUDA_CHECK(cudaMemcpyAsync(tmp + (size_t)s2 * RW + (size_t)s2 * H, steer_w_ + ((size_t)vm * LAYERS + li) * H, (size_t)H * 4,
                                           cudaMemcpyDeviceToDevice, st_));
            NT_LAUNCH(HC, k_hcd_s, dim3(HCD_ROWS / 16, HC * HCD_GPS / HCD_GPW / 4), 128, hw.fd.q, hw.fd.s, tmp, hcp_, HC,
                      (const float*)nullptr, (const float*)nullptr);
            k_steer_dw<<<HC, 384, 0, st_>>>(hcp_, steer_dw_ + (((size_t)vm * LAYERS + li) * HC) * HCD_ROWS);
            KCHK("steer dw");
        }
    }
    // rank-2 combine: the second directions (zero-filled where a vector is uncombined) + their fused-path corrections.
    // The correction loop mirrors the dw one above (same k_hcd_s partials, same k_steer_dw diagonal sum); vectors
    // whose w2 slice is all-zero are skipped (no correction to precompute; their device buffer stays zeroed).
    const size_t wn2 = (size_t)nv * 2 * LAYERS * H;
    bool any2 = false;
    for (size_t i = 0; w2 && i < wn2; i++)
        if (w2[i] != 0.f) { any2 = true; break; }
    if (any2) {
        steer_w2_ = (float*)dalloc(wn2 * 4);
        CUDA_CHECK(cudaMemcpy(steer_w2_, w2, wn2 * 4, cudaMemcpyHostToDevice));
        steer_dw2_ = (float*)dalloc((size_t)nv * 2 * LAYERS * HC * HCD_ROWS * 4);
        CUDA_CHECK(cudaMemset(steer_dw2_, 0, (size_t)nv * 2 * LAYERS * HC * HCD_ROWS * 4));
        float* tmp2 = (float*)dalloc((size_t)HC * RW * 4);
        for (int vm = 0; vm < 2 * nv; vm++) {
            const int v = vm / 2;
            bool nonzero = false;
            const float* slice = w2 + (size_t)vm * LAYERS * H;
            for (int li2 = 0; li2 < LAYERS && !nonzero; li2++)
                for (int d2 = 0; d2 < H; d2++)
                    if (slice[(size_t)li2 * H + d2] != 0.f) { nonzero = true; break; }
            if (!nonzero) continue;
            for (int li = std::max(1, flo[v]); li <= std::min(fhi[v], LAYERS - 2); li++) {
                const HcW& hw = L_[li + 1].hca;
                if (!hw.uq || !hcp_) continue;
                CUDA_CHECK(cudaMemsetAsync(tmp2, 0, (size_t)HC * RW * 4, st_));
                for (int s2 = 0; s2 < HC; s2++)
                    CUDA_CHECK(cudaMemcpyAsync(tmp2 + (size_t)s2 * RW + (size_t)s2 * H, steer_w2_ + ((size_t)vm * LAYERS + li) * H,
                                               (size_t)H * 4, cudaMemcpyDeviceToDevice, st_));
                NT_LAUNCH(HC, k_hcd_s, dim3(HCD_ROWS / 16, HC * HCD_GPS / HCD_GPW / 4), 128, hw.fd.q, hw.fd.s, tmp2, hcp_, HC,
                          (const float*)nullptr, (const float*)nullptr);
                k_steer_dw<<<HC, 384, 0, st_>>>(hcp_, steer_dw2_ + (((size_t)vm * LAYERS + li) * HC) * HCD_ROWS);
                KCHK("steer dw2");
            }
        }
    }
    CUDA_CHECK(cudaStreamSynchronize(st_));
}

void Worker::set_steer_slot(int s, int vec, int mode, int lo, int hi, float scale) {
    if (!steer_w_) return;
    CHECK(vec >= -1 && vec < steer_nv_, "flash: steering vector %d of %d", vec, steer_nv_);
    if (vec >= 0)
        CHECK((mode == 0 || mode == 1) && lo >= steer_lo_v_[vec] && hi <= steer_hi_v_[vec] && lo <= hi,
              "flash: steering vector %d: mode %d layers %d..%d (vector layers %d..%d)", vec, mode, lo, hi, steer_lo_v_[vec], steer_hi_v_[vec]);
    CUDA_CHECK(cudaSetDevice(dev_));
    int* q = &steer_sl_h_.at((size_t)s * 4);
    q[0] = vec;
    q[1] = vec >= 0 ? mode : 0;
    q[2] = vec >= 0 ? lo : 0;
    q[3] = vec >= 0 ? hi : -1;
    steer_sc_h_.at(s) = vec >= 0 ? scale : 0.f;
    CUDA_CHECK(cudaStreamSynchronize(st_));  // no launch in flight reads them
    CUDA_CHECK(cudaMemcpy(steer_sl_d_ + (size_t)s * 4, q, 16, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(steer_sc_d_ + s, &steer_sc_h_[s], 4, cudaMemcpyHostToDevice));
    if (s == cur_slot_) {
        CUDA_CHECK(cudaMemcpy(steer_csl_d_, q, 16, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(steer_csc_d_, &steer_sc_h_[s], 4, cudaMemcpyHostToDevice));
    }
}

SteerArg Worker::steer_arg(int li, const int* rslot) const {
    SteerArg a;
    a.w = steer_w_;
    a.dw = steer_dw_;
    a.w2 = steer_w2_;
    a.dw2 = steer_dw2_;
    a.sl = rslot ? steer_sl_d_ : steer_csl_d_;
    a.sc = rslot ? steer_sc_d_ : steer_csc_d_;
    a.rslot = rslot;
    a.li = li;
    return a;
}

void Worker::steer(int li, int m, const int* rslot, cudaStream_t s, float* R, const float* inj, float* y) {
    if (!steer_w_ || li < steer_lo_ || li > steer_hi_ || m <= 0) return;
    k_steer<<<m, STEER_T, 0, s>>>(R, inj, y, steer_arg(li, rslot));
    KCHK("k_steer");
}

void Worker::cap_begin() {
    CUDA_CHECK(cudaSetDevice(dev_));
    if (!cap_buf_) cap_buf_ = (float*)dalloc((size_t)LAYERS * H * 4);
    CUDA_CHECK(cudaMemset(cap_buf_, 0, (size_t)LAYERS * H * 4));
    cap_ = cap_buf_;
    cap_skip_ = 0;
}
void Worker::cap_end(float* host) {
    CUDA_CHECK(cudaSetDevice(dev_));
    CUDA_CHECK(cudaStreamSynchronize(st_));
    if (host) CUDA_CHECK(cudaMemcpy(host, cap_buf_, (size_t)LAYERS * H * 4, cudaMemcpyDeviceToHost));
    cap_ = nullptr;
}

void Worker::steer_flush(int m) {
    if (steer_pend_ < 0) return;
    const int li = steer_pend_;
    steer_pend_ = -1;
    steer(li, m, steer_prs_, st_, R_, inj_, ypend_ ? y_ : nullptr);
}

