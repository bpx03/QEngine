// Flash-Next / Qwen4 engine: KV streaming (FLASH_KV_STREAM) and selection reports. Lines 13480-13675 of flash.cu before the R5 split.
// Holds: kv_need, kvs_set_pe, kv_ram_periods, kvh_pin, kv_host_ensure / kv_host_release, kv_inval, kvs_report, selwin_report.
// A piece of engine.cu, included there inside namespace flash (after step_spec.cuh); not a standalone file.
// ---- KV streaming (FLASH_KV_STREAM, k_kv_need)
void Worker::kv_need(Layer& L, int m, const int* pos0, const int* rpos, const int* rbase, int* psel) {
    if (!kvs_ || m <= 0) return;
    // without selection a row sees at most 2051 positions: (KN_ENT + 7) / 8 blocks of 8 warps cover its blocks; the
    // rows of one sequence see nested prefixes, so the last row's blocks cover all (batched rows: every row)
    const dim3 g(std::min(16, (KN_ENT + 7) / 8), rpos ? m : 1);
    k_kv_need<<<g, 256, 0, st_>>>(L.kvp, pos0, rpos, rbase, nullptr, insel_, srows_ / IDX_R, p_, rpos ? 0 : m - 1, rpos ? nullptr : psel);
    KCHK("k_kv_need");
}

void Worker::kvs_set_pe(int pe) {
    if (!kvs_ || pe == kvs_pe_) return;
    pe = std::max(0, std::min(pe, kvs_P_));
    for (int li = 0; li <= LAYERS; li++) {
        Layer& L = li < LAYERS ? L_[li] : mtp_;
        if (li == LAYERS && !has_mtp_) break;
        if (!L.kvp.ctl) continue;
        k_kv_trim<<<std::max(1, std::min(64, (kvs_P_ - pe + 255) / 256)), 256, 0, st_>>>(L.kvp, pe);
    }
    kvs_pe_ = pe;
    // block-cache entries in use (the rest is lent to the expert cache): logged on large changes (>= P / 8)
    static thread_local int logged = -1;
    if (logged < 0 || std::abs(pe - logged) >= std::max(1, kvs_P_ / 8) || (pe == kvs_P_ && logged != pe) || (pe < 256 && logged >= 256)) {
        logged = pe;
        if (p_.rank == 0)
            fprintf(stderr, "[flash] KV in RAM: block cache in use %d of %d blocks (%.0f of %.0f MB per card)\n", pe, kvs_P_,
                    pe * IDX_R * kv_ram_tok_bytes() / 1e6, kvs_P_ * IDX_R * kv_ram_tok_bytes() / 1e6);
    }
}

int Worker::kv_ram_periods() const {
    if (!kvs_ || !kvh_lazy_) return periods();
    size_t rowb = 0;
    for (auto& a : kvh_arr_) rowb += a.row;
    // (host memory pressure, memory_pressure.h stage >= 1: no growth beyond what is pinned)
    const double grow = qe_memp::holding() ? 0.0 : 0.75 * (double)qe_hostmem::headroom() / p_.ngpu / std::max<size_t>(rowb, 1);  // rows
    const long long r = (long long)kvh_pinned_ + (long long)grow;
    return (int)std::min<long long>(periods(), r / p_.own);
}

void Worker::kvh_pin(int r0, int r1, size_t from) {  // slab by slab (a release unregisters whole slabs)
    for (int a0 = r0; a0 < r1; a0 += kvh_slab_, from = 0)
        for (size_t i = from; i < kvh_arr_.size(); i++) {
            const HArr& a = kvh_arr_[i];
            CUDA_CHECK(cudaHostRegister(a.p + (size_t)a0 * a.row, (size_t)(std::min(r1, a0 + kvh_slab_) - a0) * a.row,
                                        cudaHostRegisterMapped | cudaHostRegisterPortable));
        }
}

void Worker::kv_host_ensure(int periods, bool may_release) {
    if (!kvs_ || !kvh_lazy_) return;
    const int want = std::min(rows_, (int)(((long long)periods * p_.own + kvh_slab_ - 1) / kvh_slab_ * kvh_slab_));
    // Fast path for steady-state decode: requested rows and one lookahead slab are already pinned, nothing to join/release
    if (!kvh_th_.joinable() && want <= kvh_pinned_ &&
        kvh_pinned_ - std::max(want, kvh_min_) < 2 * kvh_slab_ &&
        (kvh_pinned_ >= rows_ || kvh_pinned_ - want >= kvh_slab_)) {
        kvh_low_ = 0;
        kvh_rel_due_ = false;
        return;
    }
    CUDA_CHECK(cudaSetDevice(dev_));
    size_t rowb = 0;
    for (auto& a : kvh_arr_) rowb += a.row;
    if (kvh_th_.joinable() && (kvh_done_.load() || want > kvh_pinned_)) {  // the slab pinned ahead
        // (inside a job the thread cannot be registering: it waits for the driver gate until the job ends; cancelled, it
        // gives up at once and the rows are pinned below, issue #32)
        if (!kvh_done_.load()) kvh_cancel_ = true;
        kvh_th_.join();
        kvh_cancel_ = false;
        kvh_part_ = kvh_bg_ > kvh_pinned_ ? 0 : kvh_bg_part_;  // (cancelled in the middle of the slab: its first arrays)
        kvs_host_ += (size_t)(kvh_bg_ - kvh_pinned_) * rowb;
        kvh_pinned_ = kvh_bg_;
    }
    static const bool lg = env_int("FLASH_KV_RAM_LOG", 1);
    if (want > kvh_pinned_) {  // not pinned ahead (a jump): now, synchronously
        const auto t0 = std::chrono::steady_clock::now();
        {
            // a slow driver call on this rank's thread inside a job: the peers' watchdogs wait instead of trapping (the
            // run() monitor still ends a real hang). Rare: update_top pins the regions' top before their steps
            QeWdSlow slow;
            kvh_pin(kvh_pinned_, want, kvh_part_);
            kvh_part_ = 0;
        }
        kvs_host_ += (size_t)(want - kvh_pinned_) * rowb;
        if (lg)
            fprintf(stderr, "[flash] GPU%d KV in RAM: pinned rows %d -> %d (%.2f GB, %.0f ms in the step)\n", dev_, kvh_pinned_, want, kvs_host_ / 1e9,
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        kvh_pinned_ = want;
        kvh_rel_due_ = false;
    } else if (!(kvh_pinned_ - std::max(want, kvh_min_) >= 2 * kvh_slab_)) {
        kvh_low_ = 0;
        kvh_rel_due_ = false;
    } else if (may_release && !kvh_th_.joinable() && ++kvh_low_ >= 256) {  // release all but one slab above the top
        // (only at a launch, after 256 launches in a row below: a region move lowers the top for a moment while
        // the rows above still hold a sequence). Done after the job (kv_host_release), not inside it
        kvh_low_ = 0;
        kvh_rel_keep_ = std::max(want, kvh_min_) + kvh_slab_;
        kvh_rel_due_ = true;
    }
    // keep one slab pinned beyond the top (background thread), while the host has room for it on every card
    if (!kvh_th_.joinable() && !kvh_rel_due_ && kvh_pinned_ < rows_ && kvh_pinned_ - want < kvh_slab_ && !qe_memp::holding() &&
        qe_hostmem::headroom() > (size_t)p_.ngpu * kvh_slab_ * rowb * 2) {
        const int r0 = kvh_pinned_, r1 = std::min(rows_, kvh_pinned_ + kvh_slab_);
        kvh_bg_ = r0;
        kvh_bg_part_ = kvh_part_;
        kvh_done_ = false;
        kvh_cancel_ = false;
        const int dev = dev_;
        kvh_th_ = std::thread([this, r0, r1, dev] {
            CUDA_CHECK(cudaSetDevice(dev));
            // array by array, one driver-gate turn each (review L5: the next job waits for one array's registration, not
            // for the slab's 443 MB); a step that needs the rows cancels between them (drv_gate.h)
            size_t i = kvh_bg_part_;
            for (; i < kvh_arr_.size(); i++) {
                qe_drv::Reg g(&kvh_cancel_);
                if (!g.ok()) break;
                const HArr& a = kvh_arr_[i];
                CUDA_CHECK(cudaHostRegister(a.p + (size_t)r0 * a.row, (size_t)(r1 - r0) * a.row, cudaHostRegisterMapped | cudaHostRegisterPortable));
            }
            kvh_bg_part_ = i;
            if (i == kvh_arr_.size()) kvh_bg_ = r1;
            kvh_done_ = true;
        });
    }
}

void Worker::kv_host_release() {
    if (!kvh_rel_due_) return;
    kvh_rel_due_ = false;
    const int keep = kvh_rel_keep_;
    if (!kvs_ || !kvh_lazy_ || kvh_th_.joinable() || kvh_pinned_ <= keep) return;
    int cur = 0;
    CUDA_CHECK(cudaGetDevice(&cur));
    CUDA_CHECK(cudaSetDevice(dev_));
    size_t rowb = 0;
    for (auto& a : kvh_arr_) rowb += a.row;
    CUDA_CHECK(cudaStreamSynchronize(st_));  // (a single-step lookahead may still read the rows)
    if (kvh_pinned_ < rows_)  // the arrays a cancelled pin-ahead registered of the slab above (kvh_part_)
        for (size_t i = 0; i < kvh_part_; i++) {
            const HArr& a = kvh_arr_[i];
            CUDA_CHECK(cudaHostUnregister(a.p + (size_t)kvh_pinned_ * a.row));
            madvise(a.p + (size_t)kvh_pinned_ * a.row, (size_t)(std::min(rows_, kvh_pinned_ + kvh_slab_) - kvh_pinned_) * a.row, MADV_DONTNEED);
        }
    kvh_part_ = 0;
    for (int r0 = (kvh_pinned_ - 1) / kvh_slab_ * kvh_slab_; r0 >= keep; r0 -= kvh_slab_) {
        const int n = std::min(kvh_slab_, rows_ - r0);
        for (auto& a : kvh_arr_) {
            CUDA_CHECK(cudaHostUnregister(a.p + (size_t)r0 * a.row));
            madvise(a.p + (size_t)r0 * a.row, (size_t)n * a.row, MADV_DONTNEED);
        }
        kvs_host_ -= (size_t)n * rowb;
    }
    fprintf(stderr, "[flash] GPU%d KV in RAM: released rows %d -> %d (%.2f GB pinned)\n", dev_, kvh_pinned_, keep, kvs_host_ / 1e9);
    kvh_pinned_ = keep;
    CUDA_CHECK(cudaSetDevice(cur));
}

void Worker::kv_inval(int base, int t0, int t1) {
    if (!kvs_) return;
    CUDA_CHECK(cudaSetDevice(dev_));
    const long long rb = (long long)base * p_.own;
    const int r0 = kv_rows(t0), r1 = kv_rows(t1);
    if (r1 <= r0) return;
    const int b0 = (int)((rb + r0) / IDX_R), b1 = (int)((rb + r1 + IDX_R - 1) / IDX_R);
    for (int li = 0; li <= LAYERS; li++) {
        Layer& L = li < LAYERS ? L_[li] : mtp_;
        if (li == LAYERS && !has_mtp_) break;
        if (!L.kvp.ctl) continue;
        k_kv_inval<<<std::min(256, (b1 - b0 + 255) / 256), 256, 0, st_>>>(L.kvp, b0, b1);
    }
}

void Worker::kvs_report() {
    if (!kvs_) return;
    CUDA_CHECK(cudaSetDevice(dev_));
    CUDA_CHECK(cudaStreamSynchronize(st_));
    unsigned long long miss = 0, fb = 0, hit = 0;
    for (int li = 0; li <= LAYERS; li++) {
        Layer& L = li < LAYERS ? L_[li] : mtp_;
        if (li == LAYERS && !has_mtp_) break;
        if (!L.kvp.ctl) continue;
        unsigned c[8];
        CUDA_CHECK(cudaMemcpy(c, L.kvp.ctl, 32, cudaMemcpyDeviceToHost));
        miss += c[3]; fb += c[4]; hit += c[5];
    }
    fprintf(stderr, "[kvstream] rank %d: block cache %d x 4 rows per layer (usable %d), hits %llu, misses %llu (%.1f MB from host), host fallbacks %llu; host rows %.2f GB\n",
            p_.rank, kvs_P_, kvs_pe_, hit, miss, miss * 4160.0 / 1e6, fb, kvs_host_ / 1e9);
}

void Worker::selwin_report() {
    if (!sw_c_) return;
    CUDA_CHECK(cudaSetDevice(dev_));
    unsigned long long h[32];
    CUDA_CHECK(cudaMemcpy(h, sw_c_, sizeof(h), cudaMemcpyDeviceToHost));
    for (int k = 0; k < 2; k++) {
        const unsigned long long* c = h + 16 * k;
        if (!c[0]) continue;
        const double r = (double)c[0], ca = (double)c[12];
        fprintf(stderr, "[selwin] rank %d %s: %llu rows in %llu layer calls, visible blocks/row %.0f, selected/row %.1f; outside 8K %.1f%% 16K %.1f%% 32K %.1f%%; "
                "union/call %.1f (out16K %.1f, out32K %.1f); misses/call out16K: H1 %.2f H8 %.2f H64 %.2f never-used %.2f; out32K H8 %.2f\n",
                p_.rank, k ? "prefill" : "decode", c[0], c[12], c[13] / r, c[1] / r, 100.0 * c[2] / c[1], 100.0 * c[3] / c[1], 100.0 * c[4] / c[1],
                c[5] / ca, c[6] / ca, c[7] / ca, c[8] / ca, c[9] / ca, c[10] / ca, c[14] / ca, c[11] / ca);
    }
}
