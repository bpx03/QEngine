// 27B worker (Worker: one card): sampling, penalties, masks. Lines 1831-1926 of engine_worker.cpp before the q27 split.
// Holds: set_sampling, set_penalty, pen_host, set_constrained, set_ban, set_lp / lp_read, upload_mask / upload_drafts, apply_head_masks, lp_copy, masks_apply.
// Piece of engine_worker.cpp, included there at file scope in the old order; not a standalone file.
void Worker::set_sampling(const SampleParams& p, bool on) {
    CUDA_CHECK(cudaSetDevice(device));
    SeqSlot& sl = slots_.at(cur_slot_);
    SampleParams h = p;
    h.presence = h.frequency = 0.f;
    h.pen = sl.pen;
    CUDA_CHECK(cudaMemcpy(sl.sp, &h, sizeof(h), cudaMemcpyHostToDevice));
    sl.sampling = sampling = on;
}

void Worker::set_penalty(float presence, float frequency, const int* seed, int n) {
    CUDA_CHECK(cudaSetDevice(device));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    SeqSlot& sl = slots_.at(cur_slot_);
    if (presence != 0.f || frequency != 0.f) {
        if (!pseed_d_) pseed_d_ = (int*)dalloc((size_t)kPenSeedMax * 4, false);
        n = std::max(0, std::min(n, kPenSeedMax));
        if (n > 0) CUDA_CHECK(cudaMemcpy(pseed_d_, seed, (size_t)n * 4, cudaMemcpyHostToDevice));
        pen_reset(sl.pen, c_.vocab, pseed_d_, n, stream);
    }
    const float pf[2] = {presence, frequency};
    CUDA_CHECK(cudaMemcpyAsync((char*)sl.sp + offsetof(SampleParams, presence), pf, 8, cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
}

void Worker::pen_host(const int* toks, int n, int pos) {
    CUDA_CHECK(cudaSetDevice(device));
    const SampleParams* p = slots_.at(cur_slot_).sp;
    for (int i = 0; i < n; i += 16) pen_commit_host(p, toks + i, std::min(16, n - i), pos + i, stream);
}

void Worker::set_constrained(int i, bool on) {
    slots_.at(i).constrained = on;
    if (i == cur_slot_) constrained = on;
    if (!on) set_lp(i, false);
}

void Worker::set_ban(int i, const unsigned* host) {
    SeqSlot& s = slots_.at(i);
    CUDA_CHECK(cudaSetDevice(device));
    if (host) CUDA_CHECK(cudaMemcpyAsync(s.ban, host, mask_words() * 4, cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));  // (the host mask is the caller's)
    s.banned = host != nullptr;
    if (i == cur_slot_) banned = s.banned;
}

void Worker::set_lp(int i, bool on) {
    auto& s = slots_.at(i);
    if (on && !s.lp) {
        CUDA_CHECK(cudaSetDevice(device));
        CUDA_CHECK(cudaHostAlloc((void**)&s.lp, (size_t)(kMaxSpecK + 1) * p_.vocab.size() * 4, cudaHostAllocPortable));
    }
    s.lp_on = on;
    if (i == cur_slot_) lp_on_ = on;
}

void Worker::lp_read(int i, int row, float* out) {
    const auto& s = slots_.at(i);
    if (!s.lp) return;
    CUDA_CHECK(cudaStreamSynchronize(stream));
    memcpy(out + p_.vocab.b, s.lp + (size_t)row * p_.vocab.size(), (size_t)p_.vocab.size() * 4);
}

void Worker::upload_mask(int i, const unsigned* host, int rows) {
    CUDA_CHECK(cudaSetDevice(device));
    CUDA_CHECK(cudaMemcpyAsync(slots_.at(i).mask, host, mask_words() * 4 * rows,
                               cudaMemcpyHostToDevice, stream));
}

void Worker::upload_drafts(int i, const int* host, int n) {
    if (n <= 0) return;
    CUDA_CHECK(cudaSetDevice(device));
    CUDA_CHECK(cudaMemcpyAsync(slots_.at(i).spec.tokens + 1, host, n * 4, cudaMemcpyHostToDevice, stream));
}

void Worker::apply_head_masks() {
    lp_copy();
    masks_apply();
}

void Worker::lp_copy() {
    if (lp_rows_ > 0) {  // logprobs: raw logits, before the mask (row i: what emitted token i is chosen from)
        const size_t V = p_.vocab.size();
        const int rows = lp_all_ ? std::min(lp_rows_, kMaxSpecK + 1) : 1;
        CUDA_CHECK(cudaMemcpyAsync(slots_.at(cur_slot_).lp, logits_ + (lp_all_ ? 0 : (size_t)(lp_rows_ - 1) * V), rows * V * 4,
                                   cudaMemcpyDeviceToHost, stream));
        lp_rows_ = 0;
    }
}

void Worker::masks_apply() {
    for (const HeadMask& h : head_masks_)
        mask_logits(logits_, p_.vocab.size(), p_.vocab.b, h.bits, h.r0, h.rows, h.stride, stream);
    head_masks_.clear();
}

