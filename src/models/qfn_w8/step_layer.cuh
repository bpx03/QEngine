// Flash-Next / Qwen4 engine: forward pieces of one layer: HC, GDN, QSA, MoE, PLE. Lines 6912-8854 of flash.cu before the R5 split.
// Holds: flush_y, hcd_pf2, xll switches, tail_pf, hcu_rows, hc_read, hc_write, gdn, qd_kv1_decide, qsa_kv, qsa, xpull, qsa_defers, ce_prewait, qsa_back, route trace (k_rtrace, rtrace_*), expert prefetch (k_epf_*, epf_*), moe, ple.
// A piece of engine.cu, included there inside namespace flash (after steer_host.cuh); not a standalone file.
// ---------------------------------------------------------------- forward pieces
void Worker::flush_y(int m) {  // apply a pending residual update (R_i += inj_i * y) explicitly
    steer_flush(m);  // a pending layer-output steering first (it applies the update of its rows itself)
    if (!ypend_) return;
    k_hc_write<<<m, 512, 0, st_>>>(R_, inj_, y_);
    KCHK("k_hc_write");
    ypend_ = false;
}

// prefill HC down (K-split atomics into the zeroed u / ss). Default 2 K splits per stream: exactly 2 float adds per
// output, order-independent ([qfn-boot-det]); FLASH_HCD_KS=4: the old 4-way split (4 adds in block order: run-to-run noise).
// FLASH_DETERMINISTIC (fu): the 4-way split with exact fixed-point sums per quarter, as before (the det gate md5s stay)
static void hcd_pf2(const HcW& w, const float* R, float* u, int m, float* ss, unsigned long long* fu, unsigned long long* fs,
                    cudaStream_t s) {
    static const int ksn = [] {
        const int v = env_int("FLASH_HCD_KS", 2);
        if (v != 2 && v != 4) fprintf(stderr, "[flash] FLASH_HCD_KS=%d: only 2 (default) or 4 (old split); using 2\n", v);
        return v == 4 ? 4 : 2;
    }();
    if (ksn == 4 || fu) k_hcd_pf2<1><<<dim3(3, HC * 4, (m + 31) / 32), 224, 0, s>>>(w.fd.q, w.fd.s, R, u, m, ss, fu, fs);
    else k_hcd_pf2<2><<<dim3(3, HC * 2, (m + 31) / 32), 224, 0, s>>>(w.fd.q, w.fd.s, R, u, m, ss, fu, fs);
}

// [qfn-tailpf] the next dense op's weights for the tail prefetch of the kernel before it (k_hcu / k_dn_out), single-sequence
// decode steps (m <= 8) only; FLASH_TAILPF=0: off; FLASH_TAILPF_MB: at most this many MB from the front of the matrix (the
// tiles the GEMV's first wave reads; 0 = the whole matrix). Off when another rank of this TP group shares the card (their
// L2 is shared; not measured). Consumed (cleared) by that launch.
// Paths without the prefetch (they keep the former behaviour): the BF16 / W16 HC path, the MTP layer, the head's HC read, the INT4 GDN checkpoint (dn_in8 / dn_out8 null), FLASH_ROUTER8=0, and
// every batched / prefill path.
static constexpr double TPF_MB_DEFAULT = 3.0;  // TP3 c=1 A/B: 3 MB 7.95 / 7.99 ms vs the whole matrix 7.99 / 8.00 (off 8.17), fewer DRAM bytes
// [q35-xsblk] blocks per peer of the decode q / partial sends (k_qxsend16 / k_qxsend / k_xsend): one 256-thread block
// stored a decode row set's 12 KB (q) / 25 KB (partials) over P2P alone (6.4 / 8.1 us on TP2); the stores spread over
// FLASH_XS_BLK blocks (same values, same slots; the last block raises the flag). Rows > 8: the former min(16, rows / 4)
// [q35-xll] decode QSA exchanges with the tag in each data word (FLASH_XLL, Qwen4 default 1; 0: flag protocol)
static bool xll_on() {
#ifdef QE_Q35
    static const bool on = env_int("FLASH_XLL", 1) != 0;
#else
    // [qfn4-xll] QFN c=1 code: TP3 GPU step 7.78 -> 7.68 ms, TP2 11.24 -> 11.00, bit-identical; batched n = 4 / 8 neutral
    // (rows > 8 keep the flag path); P2P only (comm_.p2p checked at each site)
    static const bool on = env_int("FLASH_XLL", 1) != 0;
#endif
    return on;
}
// [qfn4-xllq3] FLASH_XLLQ3=0: on more than 2 ranks the q exchange keeps the flag protocol and both sends stay unfused
// (k_qxsend16 / k_xsend_ll; the partial exchange stays tagged, which FLASH_XLL controls)
static bool xllq3_on() {
    static const bool on = env_int("FLASH_XLLQ3", 1) != 0;
    return on;
}
// the rank counts of the tagged q exchange and of the fused q / partial sends: one rule for the senders and the
// consumer (a mismatch would leave a flag waiter next to tagged words). 2 ranks as before; QFN also 3 / 4 ranks with an
// even head split; the Qwen4 build keeps 2 ranks only (its TP4 was never run: review M1); 1 rank: nothing to send (L1)
static bool xll_ranks_ok(const Plan& p) {
#ifdef QE_Q35
    return p.ngpu == 2;
#else
    return p.ngpu == 2 || (p.ngpu > 2 && p.ngpu <= 4 && NQ % p.ngpu == 0 && xllq3_on());
#endif
}
static int xs_blocks(int mr) {
#ifdef QE_Q35
    static const int xb = env_int("FLASH_XS_BLK", 8);
#else
    static const int xb = env_int("FLASH_XS_BLK", 0);  // [q4int2-review M5] QFN: as before (measured on Qwen4 TP2 only)
#endif
    return mr <= 8 && xb > 0 ? xb : std::min(16, (mr + 3) / 4);
}
void Worker::tail_pf(const W8& w, int m) {
    static const bool on = env_int("FLASH_TAILPF", 1);
    static const double cap_mb = env_double("FLASH_TAILPF_MB", TPF_MB_DEFAULT);
    if (tpf_on_ < 0) {
        int same = 0;
        for (int g = 0; g < p_.ngpu; g++) same += comm_.dev[g] == dev_;
        tpf_on_ = on && same == 1;
    }
    tpf_p_ = tpf_on_ && !pf_ && m <= 8 && w.q ? reinterpret_cast<const char*>(w.q) : nullptr;
    const size_t full = w8_qbytes(w.n, w.k);
    tpf_b_ = !tpf_p_ ? 0 : cap_mb > 0 ? std::min(full, (size_t)(cap_mb * 1048576.0)) : full;
}

// [q4pf2c-hcu3] HC up + mix of prefill rows from h / rinv: k_hcu_pf3 (the one-rank kernel, bit-identical to k_hcu_pf2 /
// pf1: same per-output products in the same order) for every caller (TP ranks' own rows, hc_rows / hc_read), Qwen4 and
// (since [pfs-hcu3]) Flash-Next. FLASH_HCU3_TP=0 / FLASH_HCU3=0: k_hcu_pf2 outside the one-rank trunk
static void hcu_rows(const HcW& w, const __half* hh, const float* rinv, const float* R, bf16* x, __half* xh, int m, cudaStream_t s) {
    static const bool h3 = env_int("FLASH_HCU3_TP", 1) != 0 && env_int("FLASH_HCU3", 1) != 0;
    if (h3 && m > DECM) {  // (row counts the one-rank trunk launches it with)
        constexpr int sm3 = hcu3_smem<2, 2>();
        static_assert(sm3 <= 48 * 1024, "k_hcu_pf3: static launch without the dynamic shared-memory opt-in");
#ifdef QE_Q35
        k_hcu_pf3<2, 2, 2, true><<<dim3(HCU_TILES / 8, std::max(1, std::min(2, (m + 15) / 16))), 256, sm3, s>>>(w.uq, w.us, hh, rinv, R, w.norm, x, xh, m);
#else
        // [pfs-hcu3] Flash-Next (LOWRANK 320: 20 k16 steps, the fp16 weight fragments take 80 registers): 1 block / SM.
        // 32K same binary vs k_hcu_pf2 (FLASH_HCU3=0): 3 cards -2.0 %, 2 cards -1.4 % (2 blocks / SM -1.7 / -1.1 %,
        // weights converted per stage -1.0 / -0.4 %); md5 equal (bit-identical)
        k_hcu_pf3<2, 2, 1, true><<<dim3(HCU_TILES / 8, std::max(1, std::min(2, (m + 15) / 16))), 256, sm3, s>>>(w.uq, w.us, hh, rinv, R, w.norm, x, xh, m);
#endif
        return;
    }
    // one block row: each block loops over the 32-row groups, cp.async one group ahead (FLASH_HCU3=0 or <= 32 rows)
    k_hcu_pf2<<<dim3((HCU_TILES + 7) / 8, 1), 256, 0, s>>>(w.uq, w.us, hh, rinv, R, w.norm, x, xh, m);
}

void Worker::hc_read(const HcW& w, int m, bool inject) {
    const bool hcs = w.uq && m <= DECM;  // split decode HC down: the pending residual update is fused in
    SteerArg sfa;  // a pending layer-output steering fused into the mid kernel, else applied separately first
    if (steer_pend_ >= 0) {
        static const bool fuse = env_int("FLASH_STEER_FUSE", 1);  // 0: separate kernel (check)
        if (fuse && hcs && steer_pend_ >= 1 && steer_pend_ + 1 < LAYERS && &w == &L_[steer_pend_ + 1].hca) {
            sfa = steer_arg(steer_pend_, steer_prs_);
            steer_pend_ = -1;
        } else {
            steer_flush(m);
        }
    }
    if (!hcs) flush_y(m);
    if (w.uq && m > DECM) {  // ([scale-m64] batched steps of DECM + 1 .. MAXM rows too)
        static const int v2 = env_int("FLASH_HCPF", 2);
        if (v2 == 2) {  // staged activations + K-split atomics, separate mid step
            if (detpart_) {  // deterministic: exact fixed-point K-split sums (the buffers are zeroed by the conversion)
                unsigned long long* fu = detpart_;
                unsigned long long* fs = detpart_ + (size_t)m * HC * HCD_ROWS;
                hcd_pf2(w, R_, hu_, m, hss_, fu, fs, st_);
                k_fx_to_f<<<256, 256, 0, st_>>>(fu, hu_, (size_t)m * HC * HCD_ROWS);
                k_fx_to_f<<<64, 256, 0, st_>>>(fs, hss_, (size_t)m * HC);
            } else {
            CUDA_CHECK(cudaMemsetAsync(hu_, 0, (size_t)m * HC * HCD_ROWS * 4, st_));
            CUDA_CHECK(cudaMemsetAsync(hss_, 0, (size_t)m * HC * 4, st_));
            hcd_pf2(w, R_, hu_, m, hss_, nullptr, nullptr, st_);  // + sums of squares
            }
            k_hc_mid_pf<<<m, 352, 0, st_>>>(hu_, hss_, hh_pf_, rinv_pf_, inject ? inj_ : nullptr);
            hcu_rows(w, hh_pf_, rinv_pf_, R_, x_, xh_, m, st_);
            KCHK("hc pf2");
            return;
        }
        k_hcd_pf<<<dim3(HCD_ROWS / 16, HC), 256, 0, st_>>>(w.fd.q, w.fd.s, R_, hu_, hss_, m);
        KCHK("k_hcd_pf");
        k_hcu_pf<<<(HCU_TILES + 7) / 8, 256, 0, st_>>>(w.uq, w.us, hu_, hss_, R_, w.norm, inject ? inj_ : nullptr, x_, xh_, m);
        KCHK("k_hcu_pf");
        return;
    }
    if (w.uq) {
        if (hcs) {  // split by groups (no wave tail) + one mid kernel (h, rinv, inj once, not per hcu block)
            const float* yp = ypend_ ? y_ : nullptr;
            static const int hcx = env_int("FLASH_HCDX", 9);  // staged-x HC down from m rows (0: off)
            if (hcx > 0 && m >= hcx)
                NT_LAUNCH(m, k_hcd_x, dim3(HC * HCD_GPS / HCD_GPW, (HCD_ROWS / 16 + HCDX_TW - 1) / HCDX_TW), 32 * HCDX_TW, w.fd.q, w.fd.s, R_, hcp_, m, yp, inj_);
            else
            NT_LAUNCH(m, k_hcd_s, dim3(HCD_ROWS / 16, HC * HCD_GPS / HCD_GPW / 4), 128, w.fd.q, w.fd.s, R_, hcp_, m, yp, inj_);
            const bool l2u = (hcl2_ & 2) && !pf_ && m <= 8;  // measured at m = 4 (MTP k = 3) only
            if (l2u) {  // HC up weights into L2 while the (latency-bound) mid kernel runs
                CUDA_CHECK(cudaEventRecord(pfe0_, st_));
                CUDA_CHECK(cudaStreamWaitEvent(pfs_, pfe0_, 0));
                prefetch_l2(w.uq, (size_t)HCU_TILES * (HCU_KS / 2) * 32 * 16, pfs_);
                CUDA_CHECK(cudaEventRecord(pfe1_, pfs_));
            }
            k_hc_mid_dec<<<m, 512, 0, st_>>>(hcp_, R_, hh_pf_, rinv_pf_, inject ? inj_ : nullptr, yp, inj_, sfa);
            if (l2u) CUDA_CHECK(cudaStreamWaitEvent(st_, pfe1_, 0));
            ypend_ = false;
            KCHK("k_hcd_s");
            NT_LAUNCH(m, k_hcu, (HCU_TILES + 7) / 8, 256, w.uq, w.us, hu_, hss_, R_, w.norm, nullptr, x_, xh_, m,
                      const_cast<float*>(yp), hh_pf_, rinv_pf_, tpf_p_, tpf_b_);  // y consumed: cleared for the next all-reduce
            tpf_p_ = nullptr; tpf_b_ = 0;
            KCHK("k_hcu");
            return;
        }
    }
    k_hc_norm<<<dim3(HC, m), 256, 0, st_>>>(R_, w.norm, hn_);
    KCHK("k_hc_norm");
    if (w.down16.w) gemv_w16(w.down16, hn_, RW, z_, HCD_ROWS, m, st_);
    else gemv_w8(w.down, hn_, RW, z_, HCD_ROWS, m, st_);
    k_hc_mid<<<m, 384, 0, st_>>>(z_, zb_, inj_, m);
    KCHK("k_hc_mid");
    if (w.up16.w) gemv_w16(w.up16, zb_, HCU_K, gates_, RW, m, st_);
    else gemv_w8(w.up, zb_, HCU_K, gates_, RW, m, st_);
    k_hc_mix<<<m, 512, 0, st_>>>(gates_, hn_, x_, xh_);
    KCHK("k_hc_mix");
    (void)inject;
}

void Worker::hc_write(int m) {
    // y = sum of the cards' partials, then R_i += inj_i * y
    static const bool ll = env_int("FLASH_LL", 1);
    KCHK("before AR");
    // [qfn-bdec5-hcl2b] FLASH_HCL2B (default 1; 0 off): batched steps of >= 9 rows prefetch too (trunk_b sets next_hc_ there)
    static const bool hcl2b = env_int("FLASH_HCL2B", 1) != 0;
    const bool l2d = ((hcl2_ & 1) || (hcl2b && in_batch_ && m > 8)) && !pf_ && next_hc_ && next_hc_->fd.q && m <= DECM;
    if (l2d) {  // the next HC read's down weights into L2 while the (latency-bound) all-reduce runs
        CUDA_CHECK(cudaEventRecord(pfe0_, st_));
        CUDA_CHECK(cudaStreamWaitEvent(pfs_, pfe0_, 0));
        prefetch_l2(next_hc_->fd.q, (size_t)next_hc_->fd.n * next_hc_->fd.k, pfs_);
        CUDA_CHECK(cudaEventRecord(pfe1_, pfs_));
    }
    if (p_.ngpu == 1) {
        // a 1-rank pipeline stage: no all-reduce. The partial IS the sum: the buffers swap roles, so the pending update
        // (R_i += inj_i * y, which clears y) reads the partial directly; the cleared buffer is the next producer's part_.
        // Two hc_write per layer (and per MTP block): the pointers are back in place at the end of every forward, also
        // for captured graphs.
        std::swap(y_, part_);
    } else if (fast_ar_d_ && arf_seq_d_ && ll && m <= DECM && p_.ngpu >= 2 && p_.ngpu <= 4 &&
               (!comm_.p2p || comm_.dxfer == kXferHost)) {
        const QfnCpuSlot* csl = (cpu_lane_pend_ && cpu_lane_m_ == m) ? &cpu_lane_->mailbox_dev()->slots[cpu_lane_par_] : nullptr;
        const unsigned long long* csq = csl ? cpu_seq_d_ : nullptr;
        if (csl) cpu_lane_pend_ = false;
        if (p_.ngpu == 4) k_ar_host_fast<4><<<1, 512, 0, st_>>>(y_, part_, fast_ar_d_, arf_seq_d_, m, p_.rank, csl, csq);
        else if (p_.ngpu == 2) k_ar_host_fast<2><<<1, 512, 0, st_>>>(y_, part_, fast_ar_d_, arf_seq_d_, m, p_.rank, csl, csq);
        else k_ar_host_fast<3><<<1, 512, 0, st_>>>(y_, part_, fast_ar_d_, arf_seq_d_, m, p_.rank, csl, csq);
    } else {
        allreduce_add(y_, part_, m, H, comm_, p_.rank, ctr_, st_, nullptr, 0.f, nullptr, ll && m <= kMaxBatchRows ? ll_idx_++ : -1);
    }
    if (cpu_lane_pend_) {
        cpu_lane_pend_ = false;
        k_cpu_lane_add<<<1, 256, 0, st_>>>(y_, &cpu_lane_->mailbox_dev()->slots[cpu_lane_par_], cpu_seq_d_, p_.ngpu, cpu_lane_m_);
        KCHK("k_cpu_lane_add");
    }
    if (l2d) CUDA_CHECK(cudaStreamWaitEvent(st_, pfe1_, 0));
    next_hc_ = nullptr;
    KCHK("AR");
    ypend_ = true;  // R_i += inj_i * y: applied by the next HC read (fused) or flush_y
}

// [pfs-uout] review4 H1: a DeltaNet prefill chunk of m rows takes gdn()'s fused chunked path (FLASH_DNF, FLASH_DN_CHUNK,
// the a / b row layout) with the bf16 out norm (FLASH_DNO8 off): the only branch that can defer its out-projection.
// The same statics as gdn() reads (the defaults of the Flash-Next build: this path is Flash-Next only)
bool Worker::gdn_pf_unit_out(int m) const {
    const int vl = p_.v1 - p_.v0;
    static const int cmin = env_int("FLASH_DN_CHUNK", 64);
    static const bool dnf = env_int("FLASH_DNF", 1) != 0;
    static const bool dno8 = env_int("FLASH_DNO8", 0) != 0;
    return dnf && !dno8 && cmin > 0 && m >= cmin && dn_ab_ld(vl) == 2 * vl;
}
void Worker::gdn(Layer& L, int li, int pos, int m) {
    (void)li; (void)pos;
    const int vl = p_.v1 - p_.v0, kl = p_.k1 - p_.k0;
    const int ch = 2 * kl * DK + vl * DV, ld = ch + vl * DV;
    static const int pfx = env_int("FLASH_PFX", 0);  // debug: bit0 GDN, bit1 MoE pf paths off
    // [pfs-uin] this chunk's in-projection rows already computed with its unit's (proj_ points into uinp_ for this call)
    struct ProjBack { float*& p; float* v; ~ProjBack() { p = v; } } projback{proj_, proj_};
    const bool uin = pf_ && uin_L_ == &L && x_ >= uin_x0_ && x_ + (size_t)m * H <= uin_x0_ + (size_t)uin_n_ * H;
    if (uin) proj_ = uinp_ + (size_t)((x_ - uin_x0_) / H) * ld;
    if (pf_ && !(pfx & 1)) {  // prefill: tensor-core GEMMs, rows committed at once
        if (uin) {}
        else if (L.dn_in8.q) rows8(L.dn_in8, x_, H, proj_, ld, m, st_);
        else if (const W8 e = pf8(L.dn_in); e.q) rows8(e, x_, H, proj_, ld, m, st_);  // [q35-i4a-pf8]
        else gemm_w4(L.dn_in, x_, H, proj_, ld, m, st_);
        KCHK("dn pf in");
        gemv_w16_rows(L.dn_ab, x_, H, proj2_, dn_ab_ld(vl), m, st_);
        KCHK("dn pf ab");
        float* cv = qbuf_;
        static const int cmin = env_int("FLASH_DN_CHUNK", 64);  // 0: sequential
        // [q4dnf] FLASH_DNF (default 1; 0 off): the chunk prep computes conv + SiLU, q / k norms and decay / beta from
        // the in_proj rows itself (no cv / qk / gb round trip), bitwise the separate kernels; the history after it
        // (default on in both builds; QFN since [qfn4-pfq] with the F32 prep, QE_DNF_CHECK=1 compares it with the plain one)
#ifdef QE_Q35
        static const bool dnf = env_int("FLASH_DNF", 1) != 0;
        static const int dnf_prep2 = env_int("QE_DNF_PREP2", 3);
#else
        // [qfn4-pfq] QFN TP3 10K -1.2 %, 90K -1.0 %, bit-identical
        static const bool dnf = env_int("FLASH_DNF", 1) != 0;
        static const int dnf_prep2 = env_int("QE_DNF_PREP2", 0);
#endif
        static const bool dnf_chk = env_int("QE_DNF_CHECK", 0) != 0;
        if (dnf && cmin > 0 && m >= cmin && dn_ab_ld(vl) == 2 * vl) {
            float* o = gates_;
            k_dn_rec_d<<<dim3(vl, 16), 128, 0, st_>>>(cv, ch, kl, vl, p_.k0, p_.v0, proj2_, L.A, L.dtb, L.S, L.rec_pend,
                                                       posd_ + 1, stepc_, o, 0, true);
            KCHK("dn pf commit");
            ::DeltaShape s{};
            s.nk = kl;
            s.nv = vl;
            for (int h = 0; h < vl; h++) s.v2k[h] = (p_.v0 + h) / (LNV / LNK) - p_.k0;
            s.ab_pad = vl;  // (dn_ab_ld(vl) == 2 vl, see below)
            s.ab_splits = 1;
            s.ab_rows = m;
            s.lazy_t = 0;
            ::DnConvIn ci{};
            ci.proj = proj_;
            ci.ld = ld;
            ci.w = L.conv_w;
            ci.ab = proj2_;
            ci.A = L.A;
            ci.dt_bias = L.dtb;
            ci.hist32 = L.conv_hist;
            ci.pend = L.conv_pend;
            ci.pn = posd_ + 1;
            ci.prep2 = dnf_prep2;
#ifdef QE_Q35
            ci.scan_auto = true;  // [q4dnf-s64] the 64-column scan when the 32-column grid takes 2 waves (review2 M3)
#endif
            if (dnf_chk) {  // debug: the separate front end too, compared inside dn_core_chunked
                static bool said = false;
                if (!said) { said = true; fprintf(stderr, "[q4dnf] check mode: plain front end + compare (m %d)\n", m); }
                k_dn_conv_par<<<dim3((ch + 255) / 256, (m + 15) / 16), 256, 0, st_>>>(proj_, ld, ch, L.conv_w, L.conv_hist,
                                                                                     L.conv_pend, posd_ + 1, cv, m);
                k_dn_qk<<<dim3(m, kl + 1), 128, 0, st_>>>(cv, ch, kl, vl, p_.k0, p_.v0, proj2_, L.A, L.dtb, dnqk_, dngb_);
            }
            ::dn_core_chunked(dnf_chk ? cv : nullptr, ch, s, dnf_chk ? dnqk_ : nullptr, dnf_chk ? dngb_ : nullptr, L.S, 0,
                              zero_d_, m, o, st_, 0, false, &ci);
            KCHK("dn pf core fused");
            k_dn_conv_hist<<<(ch + 255) / 256, 256, 0, st_>>>(proj_, ld, ch, L.conv_hist, L.conv_pend, posd_ + 1, m);
            KCHK("dn pf conv hist");
            // [q4dnf-o8] FLASH_DNO8 (default 1; 0 off): the out norm writes out_proj's R8 activations (no bf16 ab_ pass)
#ifdef QE_Q35
            static const bool dno8 = env_int("FLASH_DNO8", 1) != 0;
#else
            static const bool dno8 = env_int("FLASH_DNO8", 0) != 0;  // (QFN: opt-in, review2 M2)
#endif
            // [q35-i4a-pf8] an INT4 out_proj takes the same path on its INT8 expansion
            const W8 o8 = L.dn_out8.q ? L.dn_out8 : (dno8 ? pf8(L.dn_out) : W8{});
            int8_t* xq = dno8 && o8.q ? rows8_ws(o8, vl * DV, m, st_) : nullptr;
            if (xq) {
                lend_use(xq, (size_t)m * vl * DV + (size_t)m * vl * 8, "row GEMM workspace (pfact_)");
#ifdef QE_Q35
                static const bool dno8w = env_int("FLASH_DNO8W", 1) != 0;  // warp per (row, head); 0: block per
#else
                static const bool dno8w = env_int("FLASH_DNO8W", 0) != 0;
#endif
                if (dno8w)
                    k_dn_out_r8w<<<(m * vl + 7) / 8, 256, 0, st_>>>(o, proj_ + ch, ld, L.dn_norm, vl, m, xq,
                                                                     reinterpret_cast<float2*>(xq + (size_t)m * vl * DV));
                else
                    k_dn_out_r8<<<dim3(vl, m), 128, 0, st_>>>(o, proj_ + ch, ld, L.dn_norm, vl, xq,
                                                              reinterpret_cast<float2*>(xq + (size_t)m * vl * DV));
                KCHK("dn pf out r8");
                rows8(o8, ab_, vl * DV, part_, H, m, st_, true);
                return;
            }
            if (uin && uout_ && L.dn_out8.q) {  // [pfs-uout] the out-norm rows into the unit buffer; the out-projection
                                                 // runs once for the unit after its last chunk (trunk_batch_sp)
                k_dn_out<<<dim3(vl, m), 128, 0, st_>>>(o, proj_ + ch, ld, L.dn_norm, vl, nullptr, vl * DV,
                                                       uab_ + (size_t)((x_ - uin_x0_) / H) * vl * DV);
                KCHK("dn pf (unit out)");
                return;
            }
            k_dn_out<<<dim3(vl, m), 128, 0, st_>>>(o, proj_ + ch, ld, L.dn_norm, vl, nullptr, vl * DV, ab_);
            KCHK("dn pf");
            if (L.dn_out8.q) rows8(L.dn_out8, ab_, vl * DV, part_, H, m, st_);
            else if (o8.q) rows8(o8, ab_, vl * DV, part_, H, m, st_);  // [q35-i4a-pf8]
            else gemm_w4(L.dn_out, ab_, vl * DV, part_, H, m, st_);
            return;
        }
        CHECK(!(uin && uout_), "flash: [pfs-uout] chunk of %d rows outside the deferred out-projection path", m);
        if (m >= 16) {  // rows in parallel, then the new history
            k_dn_conv_par<<<dim3((ch + 255) / 256, (m + 15) / 16), 256, 0, st_>>>(proj_, ld, ch, L.conv_w, L.conv_hist, L.conv_pend,
                                                                             posd_ + 1, cv, m);
            k_dn_conv_hist<<<(ch + 255) / 256, 256, 0, st_>>>(proj_, ld, ch, L.conv_hist, L.conv_pend, posd_ + 1, m);
            KCHK("dn pf conv");
        } else
        k_dn_conv_d<<<(ch + 255) / 256, 256, 0, st_>>>(proj_, ld, ch, L.conv_w, L.conv_hist, L.conv_pend, posd_ + 1, cv, m, true);
        float* o = gates_;
        if (cmin > 0 && m >= cmin) {  // chunked (WY) delta rule on tensor cores (dn_chunk.cu of the 27B engine)
            // rows of a previous forward still pending: commit them first (m = 0: commit + state write only)
            k_dn_rec_d<<<dim3(vl, 16), 128, 0, st_>>>(cv, ch, kl, vl, p_.k0, p_.v0, proj2_, L.A, L.dtb, L.S, L.rec_pend,
                                                       posd_ + 1, stepc_, o, 0, true);
            KCHK("dn pf commit");
            ::DeltaShape s{};
            s.nk = kl;
            s.nv = vl;
            for (int h = 0; h < vl; h++) s.v2k[h] = (p_.v0 + h) / (LNV / LNK) - p_.k0;
            // ab_pad = vl matches the a/b rows only while dn_ab_ld(vl) == 2 * vl (TP1-3): at TP4 the rows are
            // [b vl][a vl][8 zero pad], not [b ab_pad][a ab_pad]; this fused path is not taken by Flash-Next today
            s.ab_pad = vl;
            s.ab_splits = 1;
            s.ab_rows = m;
            s.lazy_t = 0;
            k_dn_qk<<<dim3(m, kl + 1), 128, 0, st_>>>(cv, ch, kl, vl, p_.k0, p_.v0, proj2_, L.A, L.dtb, dnqk_, dngb_);
            KCHK("dn pf qk");
            ::dn_core_chunked(cv, ch, s, dnqk_, dngb_, L.S, 0, zero_d_, m, o, st_, 0);
            KCHK("dn pf core");
        } else
        k_dn_rec_d<<<dim3(vl, 16), 128, 0, st_>>>(cv, ch, kl, vl, p_.k0, p_.v0, proj2_, L.A, L.dtb, L.S, L.rec_pend,
                                                   posd_ + 1, stepc_, o, m, true);
        k_dn_out<<<dim3(vl, m), 128, 0, st_>>>(o, proj_ + ch, ld, L.dn_norm, vl, nullptr, vl * DV, ab_);
        KCHK("dn pf");
        if (L.dn_out8.q) rows8(L.dn_out8, ab_, vl * DV, part_, H, m, st_);
        else if (const W8 e = pf8(L.dn_out); e.q) rows8(e, ab_, vl * DV, part_, H, m, st_);  // [q35-i4a-pf8]
        else gemm_w4(L.dn_out, ab_, vl * DV, part_, H, m, st_);
        return;
    }
    static const bool abpe = env_int("FLASH_DNAB_PAR", 1);
    const bool abp = abpe && m <= 8;  // server agent c=8 (m = 32): 795 -> 642 tok/s with the side branch at every m
    if (abp) {  // the small a/b GEMV (2 blocks) on a side branch next to the in-projection
        CUDA_CHECK(cudaEventRecord(pfe0_, st_));
        CUDA_CHECK(cudaStreamWaitEvent(pfs_, pfe0_, 0));
        gemv_w16(L.dn_ab, x_, H, proj2_, dn_ab_ld(vl), m, pfs_);
        CUDA_CHECK(cudaEventRecord(pfe1_, pfs_));
    }
    float* cv = qbuf_;
    // [q35-dnconvf] in-projection + causal conv in one launch (bit-identical; FLASH_DNCONVF=0: two kernels)
#ifdef QE_Q35
    static const bool convf = env_int("FLASH_DNCONVF", 1) != 0;
#else
    // [qfn4-dnconvf] QFN c=1 code 384 k 3: TP3 GPU step 7.93 -> 7.80 ms, TP2 11.42 -> 11.24 ms, bit-identical
    static const bool convf = env_int("FLASH_DNCONVF", 1) != 0;
#endif
    const bool cf = convf && L.dn_in8.q && m <= 8 && !(m >= g_rows_min) && ch % 16 == 0;
    if (cf) {
        W8ConvArgs ca;
        ca.cw = L.conv_w; ca.hist = L.conv_hist; ca.pend = L.conv_pend; ca.pn = posd_ + 1; ca.out = cv; ca.ch = ch;
        gemv_w8_conv(L.dn_in8, x_, H, proj_, ld, m, st_, ca);
    } else if (L.dn_in8.q) gemv_w8_rows(L.dn_in8, x_, H, proj_, ld, m, st_);
    else gemv_w4h(L.dn_in, xh_, H, proj_, ld, m, st_);
    if (!abp) gemv_w16(L.dn_ab, x_, H, proj2_, dn_ab_ld(vl), m, st_);
    if (!cf) {
        k_dn_conv_d<<<(ch + 255) / 256, 256, 0, st_>>>(proj_, ld, ch, L.conv_w, L.conv_hist, L.conv_pend, posd_ + 1, cv, m);
        KCHK("k_dn_conv_d");
    }
    if (abp) CUDA_CHECK(cudaStreamWaitEvent(st_, pfe1_, 0));
    ledp("attention_proj");  // [r3-ledger] in_proj + conv (+ the a/b side branch joined)
    nfs(proj_, (size_t)m * ld, 0, 11);  // [i73-sm120] FLASH_NF_SITES
    nfs(cv, (size_t)m * ch, 0, 12);
    nfs(proj2_, (size_t)m * dn_ab_ld(vl), 0, 13);
    float* o = gates_;  // [m][vl][128]
#ifdef QE_Q35
    static const bool dnf = env_int("FLASH_DN_FUSE", 1);  // [q35-dnfuse] k_dn_out inside k_dn_rec_d (bit-identical); 0: two kernels
#else
    static const bool dnf = env_int("FLASH_DN_FUSE", 1);  // fused k_dn_out inside k_dn_rec_d (bit-identical on W8A16; 0: two kernels)
#endif
    if (dnf && L.dn_out8.q && dnctr_) {
        tail_pf(L.dn_out8, m);  // [qfn-tailpf] the out_proj weights, from the fused kernel's blocks
        k_dn_rec_d<true><<<dim3(vl, 16), 128, 0, st_>>>(cv, ch, kl, vl, p_.k0, p_.v0, proj2_, L.A, L.dtb, L.S, L.rec_pend,
                                                         posd_ + 1, stepc_, o, m, false, proj_ + ch, ld, L.dn_norm, ab_, vl * DV,
                                                         dnctr_, tpf_p_, tpf_b_);
        tpf_p_ = nullptr; tpf_b_ = 0;
        KCHK("k_dn_rec_d fused");
        ledp("attention_dn");  // [r3-ledger]
        nfs(o, (size_t)m * vl * DV, 0, 14);  // [i73-sm120]
        nfs(ab_, (size_t)m * vl * DV, 1, 15);
        gemv_w8_rows(L.dn_out8, ab_, vl * DV, part_, H, m, st_);
        return;
    }
    k_dn_rec_d<<<dim3(vl, 16), 128, 0, st_>>>(cv, ch, kl, vl, p_.k0, p_.v0, proj2_, L.A, L.dtb, L.S, L.rec_pend,
                                               posd_ + 1, stepc_, o, m);
    KCHK("k_dn_rec_d");
    ledp("attention_dn");  // [r3-ledger]
    if (L.dn_out8.q) {
        tail_pf(L.dn_out8, m);  // [qfn-tailpf] the out_proj weights, from k_dn_out's tail
        k_dn_out<<<dim3(vl, m), 128, 0, st_>>>(o, proj_ + ch, ld, L.dn_norm, vl, nullptr, vl * DV, ab_, tpf_p_, tpf_b_);
        tpf_p_ = nullptr; tpf_b_ = 0;
        KCHK("k_dn_out");
        nfs(o, (size_t)m * vl * DV, 0, 14);  // [i73-sm120]
        nfs(ab_, (size_t)m * vl * DV, 1, 15);
        gemv_w8_rows(L.dn_out8, ab_, vl * DV, part_, H, m, st_);
    } else {
    k_dn_out<<<dim3(vl, m), 128, 0, st_>>>(o, proj_ + ch, ld, L.dn_norm, vl, ah_, vl * DV);
    KCHK("k_dn_out");
    nfs(o, (size_t)m * vl * DV, 0, 14);  // [i73-sm120]
    nfs(ah_, (size_t)m * vl * DV, 2, 15);
    gemv_w4h(L.dn_out, ah_, vl * DV, part_, H, m, st_);
    }
    KCHK("dn_out gemv");
}

// k_idx_local threads per row block ([qfn-idx-lt512], tools/mb/mb_idxsel.cu): 512 for prefill rows (rows > DECM; a row's
// radix passes are latency-bound, 20K / 61K GK 50 -> 32 / 103 -> 86 us per 512-row launch), 1024 for decode / MTP /
// batched-step launches of <= 32 rows (16 rows: 10.1 vs 12.2 us at 1024 / 512). FLASH_IDX_LT=1024: the former launch
// everywhere. (The warp digit scan in radix_kth itself has no off-switch: it equals the serial scan.)
static int idx_local_threads(int rows) {
    static const int lt = std::min(1024, std::max(64, env_int("FLASH_IDX_LT", 512) / 32 * 32));
    return rows > DECM ? lt : 1024;
}
// KV1 attention layout (k_qsa_dec<true>, 2 blocks per SM) for prefill rows and, by kv1_dec, decode / verify launches of
// > 16 rows: decided once per worker, by whichever path launches k_qsa_dec first (qsa() or the batched qsa_b(), review L1).
// Off when another rank of this TP group shares the card (TP4 on 3 cards): KV1 blocks spin on the peers' q flags and take
// every SM's registers, so the same-card peer's q producer could not run (qfn-vram-ec review M1).
void Worker::qd_kv1_decide() {
    if (qd_kv1_ >= 0) return;
    int same = 0;
    for (int g = 0; g < p_.ngpu; g++) same += comm_.dev[g] == dev_;
    qd_kv1_ = env_int("FLASH_QD_KV1", 1) != 0 && same == 1;
    if (p_.rank == 0 || same > 1) {
        int nb = 0;
        const void* qdk = kv4_ ? (const void*)k_qsa_dec<true, 0, true>
                               : kv_i8_ ? (const void*)k_qsa_dec<true, 0, false, true>
                                        : (const void*)k_qsa_dec<true>;
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, qdk, 128, QD_SMEM1));
        const int kd = kv1_dec_mode();
        fprintf(stderr, "[flash] rank %d attention layout: %s (KV1 occupancy %d blocks per SM)\n", p_.rank,
                !qd_kv1_ ? (same > 1 ? "decode layout everywhere, a TP peer shares this card" : "decode layout everywhere, FLASH_QD_KV1=0")
                : kd == 0 ? "KV1 for prefill rows, decode layout for decode / verify (FLASH_QD_KV1_DEC=0)"
                : kd == 2 ? "KV1 for prefill rows and every decode / verify launch (FLASH_QD_KV1_DEC=2)"
                          : "KV1 for prefill rows and decode / verify launches of > 16 rows",
                nb);
    }
}

// [qfn-mtp-1row] the MTP layer's rows of a prefill batch that feeds no draft (not the prompt's last batch): only what
// later positions read, i.e. the QSA K/V rows and the indexer keys, with the same kernels and arguments as qsa()
// (bit-identical cache rows); no attention, no exchanges (every card skips the same work), no o_proj.
// KEEP IN SYNC with the K/V + indexer-key launches at the top of qsa() (a change to one alone desyncs the MTP cache).
void Worker::qsa_kv(Layer& L, int m) {
    lend_use(proj_, (size_t)m * L.qkv.n * 4, "QSA proj rows");
    const int ql = p_.q1 - p_.q0;
    const int ld = L.qkv.n;
    qsa_proj(L.qkv, L.qkv4, x_, xh_, H, proj_, ld, m);
    gemv_w16_rows(L.idx, x_, H, proj2_, (IDX_NH + 1) * IDX_HD, m, st_);
    const int nqp = qsa_a_ ? NQ : ql, qh0 = qsa_a_ ? 0 : p_.q0;
    (kv4_ ? k_qsa_prep<true> : kv_i8_ ? k_qsa_prep<false, true> : k_qsa_prep<false>)<<<dim3(nqp + 4, m), 256, 0, st_>>>(proj_, ld, L.q_norm, L.k_norm, curpos_, qbuf_, L.kc, L.vc, L.ks, L.vs, p_,
                                                   nqp, qh0, mm_, nullptr, rbcur_, nullptr, kvmap(L), QllSend());
    KCHK("k_qsa_prep (kv only)");
    if (m > 8) {
        k_idx_prep_rows<<<m, IDX_HD, 0, st_>>>(proj2_, (IDX_NH + 1) * IDX_HD, L.iq_norm, L.ik_norm, curpos_, gates_, L.ik_tail, L.ikb, p_, mm_, rbcur_);
        k_idx_tail<<<1, IDX_HD, 0, st_>>>(proj2_, (IDX_NH + 1) * IDX_HD, curpos_, L.ik_tail, m);
    } else
        k_idx_prep<<<1, IDX_HD, 0, st_>>>(proj2_, (IDX_NH + 1) * IDX_HD, L.iq_norm, L.ik_norm, curpos_, gates_, L.ik_tail, L.ikb, p_, m, mm_, rbcur_);
    KCHK("k_idx_prep (kv only)");
}

// [e-idxtile] decode / verify rows (2..8 of one sequence): the indexer scores by the rows x blocks tile kernel
// (k_idx_score_t: the index keys read once per step (tiles of 4 / 8 rows) instead of once per row; the same fp32 arithmetic per score, so
// the same scores and blocks). At 504K on 2 cards k_idx_score read the keys once per row: 1.35 of a 9.9 ms step.
// FLASH_IDX_TILE_DEC: default 1 (=0 off; Linux Qwen4 TP2 decode 500K +11 %, 1M +18 %, 32K flat, bit-exact)
static bool idx_tile_dec() {
    static const bool on = env_int("FLASH_IDX_TILE_DEC", 1) != 0;
    return on;
}
// [q4-idx-tc-dec] decode / verify / draft rows of one sequence (this function; the batched rows of step_rows.cuh keep
// the fp32 k_idx_score): the indexer scores on tensor cores with the prefill score kernel's arithmetic (k_idx_score_tcb
// for m <= 8, k_idx_score_mma above); the scores change by ~1e-6 against the fp32 kernels, so a near-tie block can
// change. FLASH_IDX_TC_DEC: default 0 (=1 on; opt-in until its gate; needs FLASH_IDX_TILE; read once more at load)
static bool idx_tc_dec() {
    return idx_tc_dec_on();  // [q4-idx-tc-dec] 1: decode indexer scores on tensor cores (FLASH_IDX_TC_DEC / --idx-tc-dec)
}
// [e-idxsel-tp] decode rows on 2+ TP ranks: the block selection's compaction over segments (k_idx_thr + k_idx_select_seg)
// instead of one k_idx_select block per row; the same threshold and list. FLASH_IDX_SELSEG_TP: default 1 (=0 off; needs
// the decode indexer segments, FLASH_IDX_SEG: default on in both builds)
static bool idx_selseg_tp() {
    static const bool on = env_int("FLASH_IDX_SELSEG_TP", 1) != 0;
    return on;
}

// [pr45] the chunk position the debug probes (FLASH_QPF_NAN, FLASH_QPF_CMP) print: where the layers' position pointer
// (curpos_: the trunk's posd_, the MTP block's mposd_ = cposd_ + 2 c in prefill_batch_mtp) points into the chunk table
// cposd_, the host copy of that entry; -1 where it does not (prefill_body, prefill_mtp: posd_ is its own buffer, no
// staged position). Before, the probes indexed cposh_ by posd_ - cposd_ on every path: a host read far outside cposh_
// off the chunked trunk path (PR #45 by aarisr; findings F1-F6 of)
int Worker::probe_chunk_pos() const {
    const uintptr_t p = (uintptr_t)curpos_, a = (uintptr_t)cposd_;  // (integers: < / >= across allocations is unspecified)
    if (!cposd_ || !cposh_ || p < a || p >= a + (size_t)2 * cpos_n_ * sizeof(int)) return -1;
    return cposh_[((p - a) / sizeof(int)) & ~(size_t)1];  // ([chunk][pos, commit]: the pos entry)
}

void Worker::qsa(Layer& L, int li, int pos, int m) {
    (void)li; (void)pos;
    float* const proj0 = proj_;
    float* const ax0 = attn_x_;
    if (qsa_split_ && qsa_buf_) { proj_ = projB_; attn_x_ = attnB_; }
    if (pf_) { lend_use(proj_, (size_t)m * L.qkv.n * 4, "QSA proj rows"); lend_use(attn_x_, (size_t)m * NQ * (HD + 2) * 4, "QSA attention partials"); }
    CHECK(!qsa_split_ || !qsa_buf_ || L.qkv.n <= (qsa_a_ ? NQ : p_.q1 - p_.q0) * HD + (p_.q1 - p_.q0) * HD + 2 * NKV * HD,
          "flash: QSA rows %d past the slot-1 projection buffer", L.qkv.n);
    struct Restore { Worker* w; float* p; float* a; ~Restore() { w->proj_ = p; w->attn_x_ = a; } } restore{this, proj0, ax0};
    if (qsa_split_) qpend_[qsa_buf_].L = nullptr;
    qsa_deferred_ = false;
    const int ql = p_.q1 - p_.q0;
    const int ld = L.qkv.n;
    // Lossless MTP recent-window QSA (FLASH_MTP_WIN): when li < 0 (MTP drafter) and decode with block selection,
    // attend only to the most recent mtp_win_tokens() tokens, skipping the full-context indexer pipeline & host KV thrash.
    const int mwin_tok = (li < 0 && !pf_) ? mtp_win_tokens() : 0;
    const int mwin_blk = (mwin_tok > 0 && sel_on_) ? std::max(1, (mwin_tok + IDX_R * p_.ngpu - 1) / (IDX_R * p_.ngpu)) : 0;
    // decode: the indexer projection + key prep on a graph side branch (only the block selection and later steps use
    // them), joined before the selection or at the end of the layer
    static const bool ipar = env_int("FLASH_IDX_PAR", 1);
    const bool ip = ipar && !pf_ && m <= 8 && !dbgh_ && mwin_blk == 0;
    cudaStream_t ist = ip ? pfs_ : st_;
    if (ip) {
        CUDA_CHECK(cudaEventRecord(pfe0_, st_));
        CUDA_CHECK(cudaStreamWaitEvent(pfs_, pfe0_, 0));
        gemv_w16_rows(L.idx, x_, H, proj2_, (IDX_NH + 1) * IDX_HD, m, ist);
        k_idx_prep<<<1, IDX_HD, 0, ist>>>(proj2_, (IDX_NH + 1) * IDX_HD, L.iq_norm, L.ik_norm, curpos_, gates_, L.ik_tail, L.ikb, p_, m, mm_, rbcur_);
        CUDA_CHECK(cudaEventRecord(pfe1_, pfs_));
    }
    bool ijoined = !ip;
    // (KEEP IN SYNC: qsa_kv repeats the K/V + indexer-key launches below for MTP rows that feed no draft)
    qsa_proj(L.qkv, L.qkv4, x_, xh_, H, proj_, ld, m);
    if (!pf_) nfs(proj_, (size_t)m * ld, 0, 21);  // [i73-sm120] FLASH_NF_SITES
    if (!ip && mwin_blk == 0) gemv_w16_rows(L.idx, x_, H, proj2_, (IDX_NH + 1) * IDX_HD, m, st_);
    const int nqp = qsa_a_ ? NQ : ql, qh0 = qsa_a_ ? 0 : p_.q0;
    // [q35-xll] the q send fused into k_qsa_prep (2 ranks, decode, the tagged-word path of the q exchange below)
    static const bool qx16_dec0 = env_int("FLASH_QX16_DEC", 1), qxprep = env_int("FLASH_QXPREP", 1);
    qsendf_ = qxprep && xll_on() && comm_.p2p && dec_k_ && xll_ranks_ok(p_) && m <= 8 && !pf_ && !qsa_a_ && !dhx_ && qx16_dec0 &&
              !(pf_ && env_str("FLASH_DEC_NOPF"));
    QllSend qsend;
    if (qsendf_) {
        for (int g = 0; g < p_.ngpu; g++) if (g != p_.rank) qsend.xd[g] = xqpr_[g];  // [qfn4-xllf3] every peer
        qsend.rw = QPC(p_) * kQllHW;
        qsend.xseq = xqseq_;
        qsend.slot_floats = (size_t)p_.ngpu * XROWS * qper(p_);
        qsend.rank_off = (size_t)p_.rank * XROWS * qper(p_);
        qsend.slot_mask = XSLOT - 1;
    }
    (kv4_ ? k_qsa_prep<true> : kv_i8_ ? k_qsa_prep<false, true> : k_qsa_prep<false>)<<<dim3(nqp + 4, m), 256, 0, st_>>>(proj_, ld, L.q_norm, L.k_norm, curpos_, qbuf_, L.kc, L.vc, L.ks, L.vs, p_,
                                                   nqp, qh0, mm_, nullptr, rbcur_, nullptr, kvmap(L), qsend);
    KCHK("k_qsa_prep");
    unsigned long long* dh = (dbgh_ && pf_ && li >= 0 && li < LAYERS) ? dbgh_ + li * DBGK : nullptr;
    if (dh) {
        k_dbg_hash<<<64, 256, 0, st_>>>(reinterpret_cast<const unsigned*>(x_), (size_t)m * H / 2, dh + 4);
        k_dbg_hash<<<64, 256, 0, st_>>>(reinterpret_cast<const unsigned*>(proj_), (size_t)m * ld, dh + 5);
        k_dbg_hash<<<64, 256, 0, st_>>>(reinterpret_cast<const unsigned*>(proj2_), (size_t)m * (IDX_NH + 1) * IDX_HD, dh + 6);
        k_dbg_hash<<<64, 256, 0, st_>>>(reinterpret_cast<const unsigned*>(qbuf_), (size_t)m * (NQ + 4) * HD, dh + 7);
    }
    if (ip || mwin_blk > 0) {
    } else if (m > 8) {
        k_idx_prep_rows<<<m, IDX_HD, 0, st_>>>(proj2_, (IDX_NH + 1) * IDX_HD, L.iq_norm, L.ik_norm, curpos_, gates_, L.ik_tail, L.ikb, p_, mm_, rbcur_);
        k_idx_tail<<<1, IDX_HD, 0, st_>>>(proj2_, (IDX_NH + 1) * IDX_HD, curpos_, L.ik_tail, m);
    } else
        k_idx_prep<<<1, IDX_HD, 0, st_>>>(proj2_, (IDX_NH + 1) * IDX_HD, L.iq_norm, L.ik_norm, curpos_, gates_, L.ik_tail, L.ikb, p_, m, mm_, rbcur_);
    KCHK("k_idx_prep");
    if (m > DECM) k_possub<<<1, 32, 0, st_>>>(possub_, curpos_, (m + DECM - 1) / DECM);
    // [xp2p-ignore] FLASH_XP2P=0 (an old internal A/B switch, never supported) took an unmaintained exchange path that
    // writes to a wrong address (illegal address in the first prefill, #74): ignored, the exchange path follows the cards
    static const bool p2p = [] {
        if (env_str("FLASH_XP2P")) fprintf(stderr, "[flash] warning: FLASH_XP2P is an internal test switch, not supported: ignored\n");
        return true;
    }();
    const int lbmax = lbc_;
    // attention over the chunk at once; with block selection in sub-chunks of DECM rows (its buffers are DECM rows)
    static const bool selsub = env_int("FLASH_SEL_SUB", 0);  // old: selection per 32 rows
    const int sub = sel_on_ && selsub ? DECM
                    : (sel_on_ && idx_lend_ && ec_on_ && !bt_taken_ && idx_lend_sub_on()) ? MAXM
                    : (sel_on_ ? idx_rows_ : kIdxRows);  // (idx_rows_ sub-chunks, or MAXM=64 when bt not borrowed)
    for (int t0 = 0; t0 < m; t0 += sub) {
        const int mr = std::min(sub, m - t0);
        const int* pp = t0 > 0 ? possub_ + t0 / DECM : curpos_;
        float* qb = qbuf_ + (size_t)t0 * (NQ + 4) * HD;
        static const bool tc_on = env_int("FLASH_ATTN_TC", 2) == 2;
        static const bool x16_on = env_int("FLASH_X16", 1);  // fp16 exchanges (prefill)
        // decode / verify rows (not prefill): m > 8 rows (lookup drafts) take the m <= 8 kernels (k_qsa_dec, fp32 partial
        // exchange), so a row's attention does not depend on the step's row count ([qfn-boot-det] M1; FLASH_DEC_INV=0: off)
        static const bool dec_inv = env_int("FLASH_DEC_INV", 1);
        const bool dinv = dec_inv && !pf_;
        const bool x16 = tc_on && x16_on && !sel_on_ && mr > 8 && !qsa_a_ && !dinv;
        // the partial-output exchange does not depend on the attention kernel: fp16 also with block selection
        const bool x16o = x16_on && mr > 8 && !qsa_a_ && !dinv;
        // (4-bit KV: kv4_mode keeps FP8 for every environment that picks a kernel without a 4-bit reader: FLASH_QSA_A,
        // FLASH_ATTN_TC != 2, FLASH_ATTN_DEC=0, FLASH_DEC_NOPF; the branches below that read fp8 rows are not reached)
        CHECK(!kv4_ || !qsa_a_, "flash: 4-bit KV with FLASH_QSA_A (kv4_mode should have kept FP8)");
        if (qsa_a_) {
            (kv_i8_ ? k_qsa_attn<true> : k_qsa_attn<false>)<<<dim3(NQ, mr), 256, 0, st_>>>(qb, L.kc, L.vc, L.ks, L.vs, pp, attn_x_, p_, rbcur_);
        } else {
            Xchg xq;
            // decode / verify rows, direct sends: host-memory slots when the decode collectives go through host memory
            const bool qdh = dhx_ && !pf_ && !(xstage_ && xout_ && mr > 8);
            for (int g = 0; g < p_.ngpu; g++) { xq.recv[g] = qdh ? xqprH_[g] : xqpr_[g]; xq.flags[g] = qdh ? xqpfH_[g] : xqpf_[g]; }
            if (xqrecvd_ && xstage_ && xout_ && mr > 8) {  // staged without peer access: device slots (and flags)
                xq.recv[p_.rank] = xqrecvd_;
                if (xqflagd_) xq.flags[p_.rank] = xqflagd_;
            }
            xq.seq = xqseq_;
            xq.done = xqdone_;
            xq.scnt = xqscnt_;
            {  // debug: FLASH_SPIN_RANK=r,ns delays rank r before each attention exchange (cross-card skew stress)
                static int sr = -1, sns = 0, sph = 0;
                static bool init = false;
                if (!init) { init = true; if (const char* e = env_str("FLASH_SPIN_RANK")) sscanf(e, "%d,%d,%d", &sr, &sns, &sph); }
                if (sr == p_.rank && sns > 0) k_spin<<<1, 1, 0, st_>>>(sns);
            }
            // block selection reads q in k_qsa_dec, which takes the peers' rows as fp16 too (x16o)
            // decode / MTP rows (mr <= 8, always k_qsa_dec): the peers' q as fp16 too (FLASH_QX16_DEC, default 1): k_qsa_dec
            // converts fp32 q to the same fp16 (q / 16) values, so the result is bit-identical with half the bytes
            static const bool qx16_dec = env_int("FLASH_QX16_DEC", 1);
            const bool q16 = x16 || (x16o && sel_on_ && dec_k_ && mr <= XROWS && !(pf_ && env_str("FLASH_DEC_NOPF"))) ||
                             (qx16_dec && dec_k_ && mr <= 8 && !(pf_ && env_str("FLASH_DEC_NOPF")));
            // staged prefill transfers (FLASH_COMM ce / host): the rows go into the outbox, then by copies
            const int qpar = xstage_ ? (++xq_k_) & (XSLOT - 1) : 0;  // the consumers' slot s & (XSLOT - 1)
            const bool qstg = xstage_ && xout_ && mr > 8;
            const Xchg xqs = qstg ? xchg_outbox(0, xq, qpar, qper(p_)) : xq;
            if (!pf_ && !qdh && !qstg && p_.ngpu > 1) comm_test_spin(st_);  // test (QE_DECODE_TEST_STORE_US): store stall
            // prefill with block selection: the q exchange on a side stream, under the indexer's score / selection
            // (joined before the attention, which waits for the peers' q anyway)
            // (opt-in: CE 16K -3 %, P2P neutral, host staging slower; with CE, 2 of 10 det 16K runs differed from the
            // reference, cause not found, 0 of 6 without it)
            static const bool qside_on = env_int("FLASH_QX_SIDE", 0);
            const bool qside = qside_on && pf_ && sel_on_ && mr > 8 && !dh;
            cudaStream_t qs = st_;
            if (qside) {
                CUDA_CHECK(cudaEventRecord(pfq0_, st_));
                CUDA_CHECK(cudaStreamWaitEvent(pfs_, pfq0_, 0));
                qs = pfs_;
            }
            // FLASH_QX_LOCAL: the peers' heads' q from this card's own x rows into its receive slot (+ its own flags)
            const bool qloc = qx_on_ && (L.qx.q || L.qx4.q) && pf_ && q16 && mr > 8 && t0 == 0 && mr == m && !qside;  // (mr > 8: not the decode fp16 term)
            if (qloc) {
                const int nqx = (NQ - ql) * HD;
                qsa_proj(L.qx, L.qx4, x_, nullptr, H, qxb_, nqx, m);
                for (int g = 0, j = 0; g < p_.ngpu; g++)
                    if (g != p_.rank)
                        (kv4_ ? k_qsa_prep<true> : kv_i8_ ? k_qsa_prep<false, true> : k_qsa_prep<false>)<<<dim3(QPC(p_), m), 256, 0, st_>>>(qxb_ + (size_t)(j++) * QPC(p_) * HD, nqx, L.q_norm, L.k_norm, curpos_,
                                                                     qbuf_, L.kc, L.vc, L.ks, L.vs, p_, QPC(p_), g * QPC(p_), mm_,
                                                                     nullptr, rbcur_, nullptr, kvmap(L), QllSend());
                k_qxlocal16<<<dim3(p_.ngpu - 1, std::min(16, (mr + 3) / 4)), 256, 0, st_>>>(qb, mr, xq, p_);
                KCHK("q local");
            } else {
            xb_add(XB_Q, (size_t)mr * qper(p_) * (q16 ? 2 : 4) * (p_.ngpu - 1));
            if (p_.ngpu < 2) {}  // pipeline stage (1 rank): every head is local, nothing to send
            // [qfn4-xllq3] ranks by xll_ranks_ok (QFN TP3: 8 q heads per card)
            else if (q16 && (qll_cur_ = xll_on() && comm_.p2p && dec_k_ && xll_ranks_ok(p_) && mr <= 8 && !pf_ && !qstg && !qside && !qdh && !qsa_a_)) {  // [q35-xll]
                CHECK(!qsendf_ || (t0 == 0 && mr == m), "fused q send: one decode chunk");
                if (!qsendf_) k_qxsend16_ll<<<dim3(p_.ngpu - 1, xs_blocks(mr)), 256, 0, qs>>>(qb, mr, xqs, p_);
            } else if (q16) {
                CHECK(!qsendf_, "fused q send without the tagged q path");
                k_qxsend16<<<dim3(p_.ngpu - 1, xs_blocks(mr)), 256, 0, qs>>>(qb, mr, xqs, p_);
            } else {
                CHECK(!qsendf_, "fused q send without the tagged q path");
                k_qxsend<<<dim3(p_.ngpu - 1, xs_blocks(mr)), 256, 0, qs>>>(qb, mr, xqs, p_);
            }
            KCHK("k_qxsend");
            if (qstg) xchg_send(0, xq, qpar, mr, (size_t)qper(p_) * (q16 ? 2 : 4), qper(p_), qs);
            }
            if (qside) CUDA_CHECK(cudaEventRecord(pfq1_, pfs_));
            if (sel_on_ && mwin_blk > 0) {  // Lossless MTP recent-window selection (FLASH_MTP_WIN)
                k_idx_recent<<<mr, 256, 0, st_>>>(pp, p_, lbmax, mwin_blk, isel_, insel_);
                KCHK("k_idx_recent");
                if (kvs_) {
                    const dim3 kg(std::min(16, (KN_ENT + 7) / 8), mr);
                    k_kv_need<<<kg, 256, 0, st_>>>(L.kvp, pp, nullptr, rbcur_, isel_, insel_, lbmax, p_, 0, mr <= DECM ? psel_ : nullptr);
                    KCHK("k_kv_need (mtp_win)");
                }
            } else if (sel_on_) {  // context beyond 2051 tokens: indexer top-512 block selection
                if (pf_) {
                    lend_use(iscore_, (size_t)mr * lbmax * 4, "indexer scores (iscore_)");
                    lend_use(isel_, (size_t)mr * lbmax * 4, "indexer sel (isel_)");
                }
                if (!ijoined) { CUDA_CHECK(cudaStreamWaitEvent(st_, pfe1_, 0)); ijoined = true; }
                Xchg xi;
                const bool idh = dhx_ && !pf_ && !(xstage_ && xouti_ && comm_.xfer == kXferCE);  // (as qdh)
                for (int g = 0; g < p_.ngpu; g++) { xi.recv[g] = idh ? xiprH_[g] : xipr_[g]; xi.flags[g] = idh ? xipfH_[g] : xipf_[g]; }
                xi.seq = xiseq_;
                xi.done = xidone_;
                const float* iq = gates_ + (size_t)t0 * IDX_NH * IDX_HD;
                static const bool ist = env_int("FLASH_IDX_TILE", 1);
                // [fp-idxtc] tensor-core scores (bf16 MMA, q hi + lo) for every prefill row, whatever its chunk size, so
                // a position gets the same scores (and blocks) however the prompt was split (cold, prefix-cache resume,
                // multi-prompt segments, short tails). Decode / verify / MTP-draft rows keep the fp32 kernels (without
                // FLASH_IDX_TC_DEC=1): a row's scores differ (~1e-6) between being prefilled and being decoded (review
                // M2). FLASH_IDX_TC=0: master's fp32 path; FLASH_IDX_TILE=0 turns off both the tile and the tensor-core
                // kernels (FLASH_IDX_TC / FLASH_IDX_TC_DEC then no-op)
                static const bool itc = env_int("FLASH_IDX_TC", 1);
                if (ist && !pf_ && mr <= 8 && idx_tc_dec())  // [q4-idx-tc-dec] decode rows: the live keys over the resident blocks
                    (mr <= 4 ? k_idx_score_tcb<1> : k_idx_score_tcb<2>)<<<idx_tcb_g_[mr > 4], IT_DNW * 32, k_idx_tcb_smem(mr <= 4 ? 1 : 2), st_>>>(
                        L.ikb, iq, pp, p_, lbmax, mr, iscore_, rbcur_);
                else if (ist && (pf_ ? itc : idx_tc_dec()))  // (and more than 8 decode rows under FLASH_IDX_TC_DEC)
                    k_idx_score_mma<<<dim3((lbmax + IT_BLK - 1) / IT_BLK, (mr + IT_ROWS - 1) / IT_ROWS), 256, IT_SMEM, st_>>>(L.ikb, iq, pp, p_, lbmax, mr, iscore_, rbcur_);
                else if (ist && mr > 8)  // rows x blocks tiles: keys read once per 16 rows
                    k_idx_score_t<<<dim3((lbmax + IS_BLK - 1) / IS_BLK, (mr + IS_ROWS - 1) / IS_ROWS), 256, IS_SMEM, st_>>>(L.ikb, iq, pp, p_, lbmax, mr, iscore_, rbcur_);
                else if (ist && mr >= 2 && idx_tile_dec())  // [e-idxtile] decode rows: tiles of 4 / 8 rows, keys read once
                    (mr <= 4 ? k_idx_score_t<4> : k_idx_score_t<8>)<<<dim3((lbmax + IS_BLK - 1) / IS_BLK, 1), 256, IS_SMEM, st_>>>(L.ikb, iq, pp, p_, lbmax, mr, iscore_, rbcur_);
                else
                k_idx_score<<<dim3((lbmax + 255) / 256, mr), 256, 0, st_>>>(L.ikb, iq, pp, p_, lbmax, iscore_, nullptr, rbcur_);
                KCHK("k_idx_score");
                // [q4pf-idxsel1] one rank, prefill rows: local top + selection in one kernel (bit-identical);
                // FLASH_IDX_SEL1=0 off (default on in the Qwen4 build)
#ifdef QE_Q35
                static const bool sel1_on = env_int("FLASH_IDX_SEL1", 1) != 0;
#else
                static const bool sel1_on = env_int("FLASH_IDX_SEL1", 0) != 0;
#endif
                const bool sel1 = sel1_on && pf_ && p_.ngpu == 1 && !kvs_ && !xstage_ && mr > DECM;
                if (sel1) {
                    // [pfs-sel1s] one pass over the scores (top 16 key bits in shared memory, rows of <= 49,152
                    // blocks = ~196K positions; longer rows take the old passes inside it); FLASH_IDX_SEL1S=0 off. Per
                    // device (D3 runs one-card workers on 2 cards): the shared-memory opt-in once; a device past 31 or one
                    // whose opt-in maximum is smaller takes k_idx_sel1 (review2 L1 / L2)
                    static const bool s1s = env_int("FLASH_IDX_SEL1S", 1) != 0;
                    constexpr int kCap = 49152;
                    static std::atomic<unsigned> s1s_ok{0}, s1s_tried{0};
                    bool use = false;
                    if (s1s && dev_ < 32) {
                        const unsigned bit = 1u << dev_;
                        if (!(s1s_tried.load() & bit)) {
                            int optin = 0;
                            CUDA_CHECK(cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev_));
                            if (optin >= kCap * 2 + 2048) {
                                CUDA_CHECK(cudaFuncSetAttribute(k_idx_sel1s, cudaFuncAttributeMaxDynamicSharedMemorySize, kCap * 2));
                                s1s_ok.fetch_or(bit);
                            }
                            s1s_tried.fetch_or(bit);
                        }
                        use = (s1s_ok.load() & bit) != 0;
                    }
                    if (use) {
                        k_idx_sel1s<<<mr, 1024, kCap * 2, st_>>>(iscore_, pp, p_, lbmax, xi, isel_, insel_, kCap);
                        KCHK("k_idx_sel1s");
                    } else {
                        k_idx_sel1<<<mr, 1024, 0, st_>>>(iscore_, pp, p_, lbmax, xi, isel_, insel_);
                    KCHK("k_idx_sel1");
                    }
                } else {
                const int ilt = idx_local_threads(mr);
                const int iseg = (!pf_ && icand_ && mr <= DECM) ? std::max(1, (lbmax + IDX_SEG - 1) / IDX_SEG) : 0;  // [q35-idxseg]
                if (iseg > 0 && iseg <= idx_seg_s_) {
                    static const bool one = env_int("FLASH_IDX_SEG1", 1);  // one launch (last block merges); 0: two kernels
                    if (one || idx_seg_gm_)
                        k_idx_local_seg1<<<dim3(iseg, mr), 512, idx_seg_gm_ ? idx_seg_smem() : (size_t)std::max(iseg * IDX_TOPB, IDX_SMALL) * 4, st_>>>(
                            iscore_, pp, p_, lbmax, iseg, icand_, ictr_, iloc_, nullptr, idx_seg_gm_ ? idx_seg_smem_cap_ : 0);
                    else {
                    k_idx_local_seg<<<dim3(iseg, mr), 512, 0, st_>>>(iscore_, pp, p_, lbmax, iseg, icand_);
                    k_idx_local_merge<<<mr, 1024, (size_t)iseg * IDX_TOPB * 4, st_>>>(icand_, pp, p_, iseg, iloc_);
                    }
                } else if (idx_gk_) k_idx_local<true><<<mr, ilt, 0, st_>>>(iscore_, pp, p_, lbmax, iloc_);
                else k_idx_local<<<mr, ilt, (size_t)lbmax * 4, st_>>>(iscore_, pp, p_, lbmax, iloc_);
                KCHK("k_idx_local");
                // copy-engine path (FLASH_COMM=ce): the keys go into a local outbox, then by peer copies + a flag copy
                // (as q / partials); else SM stores into the peers' memory (P2P), which on links with a high SM-store
                // tax stall this card's other kernels while they run
                const bool istg = xstage_ && xouti_ && comm_.xfer == kXferCE;
                const int ipar = istg ? (++xi_k_) & (XSLOT - 1) : 0;
                const Xchg xis = istg ? xchg_outbox(2, xi, ipar, IDX_TOPB) : xi;
                if (!pf_ && !idh && !istg && p_.ngpu > 1) comm_test_spin(st_);  // test (QE_DECODE_TEST_STORE_US)
                const size_t ib = (size_t)mr * IDX_TOPB * 4;
                // (emulation of the SM-store path on a slow link: the stores paced to the emulated rate)
                const float ipace = !istg && xstage_ && comm_.lemu > 0.f && !((env_int("FLASH_TEST_LINK_SKIP", 0) >> 4) & 1) ? comm_.lemu : 0.f;
                // P2P: several blocks per peer, 16-byte stores (FLASH_IDX_SB blocks per peer, 0 = one block, perf F.2)
                static const int isb = env_int("FLASH_IDX_SB", 16);
                if (p_.ngpu < 2) {
                    // pipeline stage: the local top keys are all the keys (k_idx_select reads them from iloc_)
                } else if (isb > 0 && !istg && ipace == 0.f && xiscnt_) {
                    Xchg xs = xis;
                    xs.scnt = xiscnt_;
                    k_idx_send16<<<dim3(p_.ngpu - 1, std::min(isb, (mr + 3) / 4)), 256, 0, st_>>>(iloc_, mr, xs, p_);
                } else
                k_idx_send<<<p_.ngpu - 1, 256, 0, st_>>>(iloc_, mr, xis, p_, ipace, comm_.lbusy[p_.rank]);
                if (istg) {
                    xchg_send(2, xi, ipar, mr, (size_t)IDX_TOPB * 4, IDX_TOPB, st_);
                    ce_prewait(xi);  // (k_idx_select waits for the peers' keys)
                }
                xb_add(XB_IDX, ib * (p_.ngpu - 1));
                // (KV streaming: the rows' keys made resident by the same blocks, kv_need below skipped)
                if (!istg) xpull(xi, 2, mr, 0, IDX_TOPB);  // (no peer access: the flags into device memory)
                static const bool isel_seg = env_int("FLASH_IDX_SELSEG", 1);  // [q35-idxsel] 0: k_idx_select
                // [q4-idx-tc-dec] Enable parallel multi-SM segmented selection (k_idx_thr + k_idx_select_seg) also under
                // FLASH_KV=ram (followed by parallel k_kv_need) and scale segment size cleanly when iseg * mr exceeds
                // resident block capacity (e.g. 2M-4M context) so decode never falls back to single-block k_idx_select.
                static const bool ss256 = env_int("FLASH_IDX_SELSEG256", 1) != 0;
                const int cap_sel = ss256 ? isel_cap256_ : isel_cap_;
                const int s_sel = (isel_seg && iseg > 0 && iseg <= idx_seg_s_ && iscnt_ && cap_sel >= mr)
                                      ? std::min(iseg, cap_sel / mr)
                                      : 0;
                const int sst = s_sel > 0 && s_sel * mr <= isel_cap_ ? 512 : 256;
                const int seg_sz = s_sel == iseg ? IDX_SEG
                                   : (s_sel > 0 ? ((lbmax + s_sel - 1) / s_sel + 255) / 256 * 256 : IDX_SEG);
                const bool selseg_ok = s_sel > 0 && (s_sel >= 2 || s_sel == iseg) &&
                                       (s_sel * mr <= (sst == 512 ? isel_cap_ : isel_cap256_));
                bool used_selseg = false;
                if (selseg_ok && p_.ngpu == 1) {
                    k_idx_select_seg<<<dim3(s_sel, mr), sst, 0, st_>>>(iscore_, iloc_, pp, p_, lbmax, s_sel, xi, isel_, insel_, iscnt_, isdone_,
                                                                       nullptr, nullptr, seg_sz);
                    used_selseg = true;
                } else if (selseg_ok && ithr_ && !istg && idx_selseg_tp()) {  // [e-idxsel-tp] TP ranks: threshold, then segments
                    k_idx_thr<<<mr, 1024, 0, st_>>>(iloc_, pp, p_, xi, ithr_);
                    KCHK("k_idx_thr");
                    k_idx_select_seg<<<dim3(s_sel, mr), sst, 0, st_>>>(iscore_, iloc_, pp, p_, lbmax, s_sel, xi, isel_, insel_, iscnt_, isdone_,
                                                                       nullptr, ithr_, seg_sz);
                    used_selseg = true;
                } else {
                    k_idx_select<<<mr, 1024, 0, st_>>>(iscore_, iloc_, pp, p_, lbmax, xi, isel_, insel_, nullptr, idx_gk_ && !(iseg > 0 && iseg <= idx_seg_s_),
                                                       kvs_ ? L.kvp : KvPool(), rbcur_, mr <= DECM ? psel_ : nullptr);
                }
                KCHK("k_idx_select");
                if (used_selseg && kvs_) {
                    const dim3 kg(std::min(16, (KN_ENT + 7) / 8), mr);
                    k_kv_need<<<kg, 256, 0, st_>>>(L.kvp, pp, nullptr, rbcur_, isel_, insel_, lbmax, p_, 0, mr <= DECM ? psel_ : nullptr);
                    KCHK("k_kv_need (sel)");
                }
                }
                if (dh) k_dbg_selhash<<<mr, 256, 0, st_>>>(isel_, insel_, lbmax, dh + 8);
                static const bool selwin = env_int("FLASH_SELWIN", 0);
                if (selwin && sw_c_) {
                    const int lx = li < 0 ? LAYERS : li;
                    k_sel_win<<<1, 1024, 0, st_>>>(isel_, insel_, pp, mr, lbmax, p_, sw_stamp_ + (size_t)lx * lbmax, sw_cid_ + lx,
                                                   sw_c_ + (pf_ ? 16 : 0));
                }
            }
            if (qside) CUDA_CHECK(cudaStreamWaitEvent(st_, pfq1_, 0));  // join the q exchange
            if (qstg && !qloc && comm_.xfer == kXferCE) ce_prewait(xq);  // (the attention kernels below wait for the q flags)
            if (!qstg && !qloc && !qsa_a_ && xq.recv[p_.rank] != xqrecvd_) xpull(xq, 0, mr, (size_t)qper(p_) * (q16 ? 2 : 4), qper(p_));
            if (!sel_on_) kv_need(L, mr, pp, nullptr, rbcur_, mr <= DECM ? psel_ : nullptr);  // streaming: every visible key resident (no selection)
            static const bool rows_k = env_int("FLASH_ATTN_ROWS", 1);
            static const bool tc_k = env_int("FLASH_ATTN_TC", 1);
            if (tc_k && !sel_on_ && mr > 8 && !dinv) {  // prefill chunk without block selection: tensor cores
                static const int tcv = env_int("FLASH_ATTN_TC", 2);
                if (tcv == 2) {  // 2 heads x 32 rows per block, fast fp8/int8 widening, Q in registers
                    AttnDst d{};
                    d.o[0] = attn_x_;
                    auto tf = kv4_ ? (x16 ? k_qsa_attn_tc2<2, true, true> : k_qsa_attn_tc2<2, false, true>)
                                   : kv_i8_ ? (x16 ? k_qsa_attn_tc2<2, true, false, true> : k_qsa_attn_tc2<2, false, false, true>)
                                            : (x16 ? k_qsa_attn_tc2<2, true> : k_qsa_attn_tc2<2>);
                    tf<<<dim3(NQ / 2, (mr + 31) / 32, 1), 128, TB_SMEM, st_>>>(qb, L.kc, L.vc, L.ks, L.vs, pp, d, p_, xq, mr, rbcur_, kvmap(L));
                } else
                (kv_i8_ ? k_qsa_attn_tc<true> : k_qsa_attn_tc<false>)<<<dim3(NQ, (mr + TA_ROWS - 1) / TA_ROWS), 128, TA_SMEM, st_>>>(qb, L.kc, L.vc, L.ks, L.vs, pp,
                                                                                            attn_x_, p_, xq, mr, rbcur_);
            } else if (dec_k_ && mr <= XROWS && !(pf_ && env_str("FLASH_DEC_NOPF"))) {
                // decode / verify rows: GQA tile (12 heads of a kv head x 16-key tiles), keys split over S blocks per
                // (kv head, row), with or without block selection
                AttnDst d{};
                d.o[0] = attn_x_;
                // prefill rows (a chunk with block selection): enough blocks from the rows, keys not split (no merge)
                static const int spf = env_set("FLASH_ATTN_DSPLIT_PF") ? std::max(1, std::min(dec_split_, env_int("FLASH_ATTN_DSPLIT_PF", 1))) : 1;
                // prefill rows with block selection: 8 rows per block over the union of their blocks (prefill-r3,
                // FLASH_ATTN_PFSEL=0: k_qsa_dec per row), FLASH_ATTN_PFS key splits (default 2: 2 x 64 x 2 blocks per
                // 512-row chunk, one block per SM)
                static const bool pfsel = env_int("FLASH_ATTN_PFSEL", 1);
                static const int pfs = env_set("FLASH_ATTN_PFS") ? std::max(1, std::min(8, env_int("FLASH_ATTN_PFS", 2))) : 2;
                static const int qpf_dbg = env_int("FLASH_QPF_DBG", 0);
                // copy-engine exchanges (FLASH_COMM=ce): FLASH_QPF_CE=1 (default) runs pfsel there too, the q flags waited
                // for by k_qpf_qwait before the kernel (no spinning pfsel blocks); 0: k_qsa_dec, which gave prompts long
                // enough for block selection other values over the copy engine than over P2P / host staging (#50).
                // Re-tested 2026-10-29 (pfsel_ce_2026-10-29: clean; the old "faults / NaN in batches > 2560 rows" of
                // 3008153 and the eager-batch deadlock were seen under an unstable GPU clock setting / lazy module loading)
                // and 2026-11-29 ([gh50-qpf-ce]: 3 cards, 32K greedy 500 tokens and logprobs = P2P, prefill
                // 32K 8,064 vs 8,067 / 8,312 vs 8,270 tok/s, 4 x 12K in shared batches clean)
                static const bool qpf_ce_on = env_int("FLASH_QPF_CE", 1);
                const bool ce_x = xstage_ && comm_.xfer == kXferCE;
                if (pfsel && !pfdec_ && pf_ && sel_on_ && mr > DECM && std::min(pfs, attn_split_) >= 1 && (!ce_x || qpf_ce_on)) {
                    const int S = std::min(pfs, attn_split_);
                    for (int z = 1; z < S; z++) d.o[z] = attn_spl_ + (size_t)(z - 1) * XROWS * NQ * (HD + 2);
                    const size_t smem = qpf_smem(lbmax);
                    // fp16 P.V and fp16 Q.K (4-bit: fp16 Q.K only under its bound, alloc_state; else fp32 Q.K)
                    auto kf = kv4_ ? (kv4_qkh_ok_ ? k_qsa_pfsel<true, true, true> : k_qsa_pfsel<true, false, true>)
                                   : kv_i8_ ? k_qsa_pfsel<true, true, false, true>
                                            : k_qsa_pfsel<true, true>;
                    if (qpf_attr_ < smem) {
#ifdef _WIN32  // [win] nvcc with an MSVC host cannot deduce a braced list of kernel template ids: a typed array
                        static decltype(&k_qsa_pfsel<true, true>) const qpf_all[] = {k_qsa_pfsel<true, true>, k_qsa_pfsel<true, true, true>,
                                                                                     k_qsa_pfsel<true, false, true>, k_qsa_pfsel<true, true, false, true>};
                        for (auto f2 : qpf_all)
#else
                        for (auto f2 : {k_qsa_pfsel<true, true>, k_qsa_pfsel<true, true, true>, k_qsa_pfsel<true, false, true>,
                                        k_qsa_pfsel<true, true, false, true>})
#endif
                            CUDA_CHECK(cudaFuncSetAttribute(f2, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
                        qpf_attr_ = smem;
                    }
                    // the row groups' block unions once (prefill-r4)
                    QpUnion qu = qpu_;
                    qu.ctr = nullptr;
                    k_qpf_union<<<(mr + QP_R - 1) / QP_R, 256, (size_t)((lbmax + 31) / 32) * 4, st_>>>(isel_, insel_, mr, lbmax, qu);
                    // one (kv head, row group, split) item per block
                    const int ngrp = (mr + QP_R - 1) / QP_R;
                    const int qdbg = ce_x && qpf_dbg == 0 ? 5 : qpf_dbg;
                    if (qdbg == 5) k_qpf_qwait<<<1, 32, 0, st_>>>(xq, p_);
                    kf<<<dim3(NKV, ngrp, S), QP_W * 32, smem, st_>>>(qb, L.kc, L.vc, L.ks, L.vs, pp, d,
                                                                                p_, xq, isel_, insel_, lbmax, mr, rbcur_, q16, qdbg, qu, 0, kvmap(L));
                    if (S > 1) k_attn_merge<<<dim3(NQ, mr), HD, 0, st_>>>(d, S);
                    static const bool qnan = env_int("FLASH_QPF_NAN", 0);  // debug: first NaN (device-side)
                    if (qnan) {
                        if (!qnan_rec_) { CUDA_CHECK(cudaHostAlloc((void**)&qnan_rec_, 4096 * 16, cudaHostAllocMapped)); memset(qnan_rec_, 0, 4096 * 16); }
                        if (qnan_n_ < 4096) {
                            qnan_meta_.push_back({li, probe_chunk_pos()});  // (PR #45: no read past cposh_)
                            k_qnan<<<64, 256, 0, st_>>>(qb, xqpr_[p_.rank], xqseq_, p_.ngpu, p_.rank, mr, qper(p_), q16, attn_x_, qnan_rec_ + 4 * qnan_n_);
                            qnan_n_++;
                        }
                    }
                } else {
                const int S = mr > DECM ? spf : dec_split_;
                for (int z = 1; z < S; z++) d.o[z] = attn_spl_ + (size_t)(z - 1) * XROWS * NQ * (HD + 2);
                // prefill rows (mr > DECM): one K / V buffer per warp, 2 blocks per SM (FLASH_QD_KV1=0: the decode layout).
                // Off when another rank of this TP group shares the card (TP4 on 3 cards): KV1 blocks spin on the peers'
                // q flags and take every SM's registers, so the same-card peer's q producer could not run (review M1).
                qd_kv1_decide();
                const bool kv1 = qd_kv1_ && (mr > DECM || kv1_dec(mr));
                // [q4pf-rowt] one rank, FP8, prefill rows: the transposed-MMA form of the KV1 kernel (8 q heads per kv head
                // fill the n8 of m16n8k16 instead of half of a 16-row tile); FLASH_QSA_ROWT=0 off (default on in the Qwen4 build)
#ifdef QE_Q35  // (the kernels exist only in the Qwen4 build: 8 q heads per kv head; review H1)
                static const bool rowt_on = env_int("FLASH_QSA_ROWT", 1) != 0;
                // [q4pf2c-rowtp] TP ranks too: the peers' q rows from the q exchange (as k_qsa_dec); FLASH_QSA_ROWT_TP=0: TP
                // ranks keep k_qsa_dec
                static const bool rowt_tp = env_int("FLASH_QSA_ROWT_TP", 1) != 0;
                if (rowt_on && kv1 && pf_ && mr > DECM && S == 1 && !kv4_ && !kvs_ && (p_.ngpu == 1 || rowt_tp)) {
                    if (!rowt_attr_) {
                        CUDA_CHECK(cudaFuncSetAttribute(k_qsa_rowt<0>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)QD_SMEM1));
                        CUDA_CHECK(cudaFuncSetAttribute(k_qsa_rowt<0>, cudaFuncAttributePreferredSharedMemoryCarveout, (int)cudaSharedmemCarveoutMaxShared));
                        rowt_attr_ = true;
                    }
                    // [q4pf-rowp] rows in pairs over their shared / own selected blocks; FLASH_QSA_ROWP=0 off
                    static const bool rowp = env_int("FLASH_QSA_ROWP", 1) != 0;
                    if (rowp) {
                        if (!rowp_attr_) {
                            CUDA_CHECK(cudaFuncSetAttribute(k_qsa_rowp, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)QD_SMEM1));
                            CUDA_CHECK(cudaFuncSetAttribute(k_qsa_rowp, cudaFuncAttributePreferredSharedMemoryCarveout, (int)cudaSharedmemCarveoutMaxShared));
                            rowp_attr_ = true;
                        }
                        k_qsa_rowp<<<dim3(NKV, (mr + 1) / 2), 128, QD_SMEM1, st_>>>(qb, L.kc, L.vc, L.ks, L.vs, pp, d, p_, xq, sel_on_ ? isel_ : nullptr,
                                                                                   insel_, lbmax, mr, rbcur_, kvmap(L), q16);
                    } else
                    k_qsa_rowt<0><<<dim3(NKV, mr), 128, QD_SMEM1, st_>>>(qb, L.kc, L.vc, L.ks, L.vs, pp, d, p_, xq, sel_on_ ? isel_ : nullptr, insel_,
                                                                     lbmax, rbcur_, kvmap(L), q16);
                } else
#endif
                {
                auto qdf = kv4_ ? (kv1 ? k_qsa_dec<true, 0, true> : k_qsa_dec<false, 0, true>)
                                : kv_i8_ ? (kv1 ? k_qsa_dec<true, 0, false, true> : k_qsa_dec<false, 0, false, true>)
                                         : (kv1 ? k_qsa_dec<true> : k_qsa_dec<false>);
                qdf<<<dim3(NKV, mr, S), 128, kv1 ? QD_SMEM1 : QD_SMEM, st_>>>(qb, L.kc, L.vc, L.ks, L.vs, pp, d, p_, xq,
                                                                        sel_on_ ? isel_ : nullptr, insel_, lbmax, nullptr, rbcur_, q16, kvmap(L),
                                                                        kvs_ && mr <= DECM ? psel_ : nullptr, mr <= DECM ? qd_mint(mr, S) : 0, qll_cur_);
                qll_cur_ = false;
                }
                // [q35-xll] the partial send fused into the merge (the tagged-word partial exchange of this decode chunk)
                static const bool xmerge = env_int("FLASH_XMERGE", 1);
                psendf_ = xmerge && S > 1 && xll_on() && comm_.p2p && xll_ranks_ok(p_) && mr <= 8 && !pf_ && dec_k_ && !dhx_ && !qsa_a_;
                PllSend ps;
                if (psendf_) {
                    for (int g = 0; g < p_.ngpu; g++) if (g != p_.rank) ps.xd[g] = xpr_[g];  // [qfn4-xllf3] every owner
                    ps.xseq = xseq_;
                    ps.slot_floats = (size_t)p_.ngpu * XROWS * xper(p_);
                    ps.rank_off = (size_t)p_.rank * XROWS * xper(p_);
                    ps.slot_mask = XSLOT - 1;
                    ps.nh = QPC(p_);
                }
#ifdef QE_Q35
                static const bool mcomb = env_int("FLASH_QSA_MCOMB", 1) != 0;  // [q35-qtail] merge + combine in one kernel (1 card)
#else
                static const bool mcomb = env_int("FLASH_QSA_MCOMB", 0) != 0;  // [q4int2-review M5] QFN: as before
#endif
                if (S > 1 && mcomb && p_.ngpu == 1 && !pf_ && mr <= DECM) { for (int z = 0; z < 8; z++) mld_[z] = d.o[z]; mls_ = S; }
                else if (S > 1) k_attn_merge<<<dim3(NQ, mr), HD, 0, st_>>>(d, S, ps);
                static const bool qcmp = env_int("FLASH_QPF_CMP", 0);
                if (qcmp && !kv4_ && pf_ && sel_on_ && mr > DECM && attnB_ && S == 1) {  // debug: k_qsa_pfsel shadow vs k_qsa_dec (eager)
                    const size_t smem = qpf_smem(lbmax);
                    auto cf = kv_i8_ ? k_qsa_pfsel<true, true, false, true> : k_qsa_pfsel<true, true>;
                    CUDA_CHECK(cudaFuncSetAttribute(cf, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
                    AttnDst d2{};
                    d2.o[0] = attnB_;
                    QpUnion qu = qpu_;
                    qu.ctr = nullptr;
                    k_qpf_union<<<(mr + QP_R - 1) / QP_R, 256, (size_t)((lbmax + 31) / 32) * 4, st_>>>(isel_, insel_, mr, lbmax, qu);
                    cf<<<dim3(NKV, (mr + QP_R - 1) / QP_R, 1), QP_W * 32, smem, st_>>>(qb, L.kc, L.vc, L.ks, L.vs, pp, d2,
                                                                                                    p_, xq, isel_, insel_, lbmax, mr, rbcur_, q16, 3, qu, 0, kvmap(L));
                    unsigned* cs = reinterpret_cast<unsigned*>(attnB_ + (size_t)XROWS * NQ * (HD + 2));  // (after the partials: 80 bytes of slack)
                    CUDA_CHECK(cudaMemsetAsync(cs, 0, 80, st_));
                    k_cmp_attn<<<mr, 32, 0, st_>>>(attn_x_, attnB_, mr, cs);
                    unsigned h[20];
                    CUDA_CHECK(cudaMemcpyAsync(h, cs, 80, cudaMemcpyDeviceToHost, st_));
                    CUDA_CHECK(cudaStreamSynchronize(st_));
                    static int nrep = 0;
                    const float e = __builtin_bit_cast(float, h[0]);
                    if (e > 2e-2f && nrep++ < 12) {
                        fprintf(stderr, "[qpf_cmp] rank %d layer %d chunk pos %d: max rel err %.3g, %u (row, head) > 2e-2:", p_.rank, li,
                                probe_chunk_pos(), e, h[1]);
                        for (unsigned k = 0; k < std::min(h[1], 16u); k++) fprintf(stderr, " %u/%u", h[4 + k] / 32, h[4 + k] % 32);
                        fprintf(stderr, "\n");
                    }
                }
                }
            } else if (tc_k && !sel_on_ && attn_split_ > 1 && mr <= DECM) {
                // decode / verify rows: tensor-core kernel with the keys split over gridDim.z blocks, merged after
                AttnDst d{};
                d.o[0] = attn_x_;
                for (int z = 1; z < attn_split_; z++) d.o[z] = attn_spl_ + (size_t)(z - 1) * XROWS * NQ * (HD + 2);
                (kv4_ ? k_qsa_attn_tc2<2, false, true> : kv_i8_ ? k_qsa_attn_tc2<2, false, false, true> : k_qsa_attn_tc2<2>)<<<dim3(NQ / 2, (mr + 31) / 32, attn_split_), 128, TB_SMEM, st_>>>(
                    qb, L.kc, L.vc, L.ks, L.vs, pp, d, p_, xq, mr, rbcur_, KvMap());
                k_attn_merge<<<dim3(NQ, mr), HD, 0, st_>>>(d, attn_split_);
            } else if (rows_k && mr > 8)  // many rows: one warp per row, rows of a block share K/V
                (kv_i8_ ? k_qsa_attn_rows<true> : k_qsa_attn_rows<false>)<<<dim3(NQ, (mr + 7) / 8), 256, 0, st_>>>(qb, L.kc, L.vc, L.ks, L.vs, pp, attn_x_, p_, xq,
                                                                          sel_on_ ? isel_ : nullptr, insel_, lbmax, mr, rbcur_);
            else
                (kv_i8_ ? k_qsa_attn_b<true> : k_qsa_attn_b<false>)<<<dim3(NQ, mr), 256, 0, st_>>>(qb, L.kc, L.vc, L.ks, L.vs, pp, attn_x_, p_, xq,
                                                             sel_on_ ? isel_ : nullptr, insel_, lbmax, rbcur_);
        }
        KCHK("k_qsa_attn");
        // [q35-qtail] the merge is folded into the combine only on its plain one-card path; any other path merges here
        const bool mc_late = mls_ > 0 && p2p && !dh && !x16o && !(qsa_split_ && qsa_defers(m, sel_on_));
        if (mls_ > 0 && !mc_late) { AttnDst md; for (int z = 0; z < 8; z++) md.o[z] = mld_[z]; k_attn_merge<<<dim3(NQ, mr), HD, 0, st_>>>(md, mls_); mls_ = 0; }
        if (dh) k_dbg_hash<<<64, 256, 0, st_>>>(reinterpret_cast<const unsigned*>(attn_x_), (size_t)mr * NQ * (HD + 2), dh + 9);
        const float* prow = proj_ + (size_t)t0 * ld;
        bf16* abr = ab_ + (size_t)t0 * ql * HD;
        if (p2p) {  // (without peer access the receive slots are pinned host memory, palloc)
            Xchg xc;
            const bool cdh = dhx_ && !pf_ && !(xstage_ && xout_ && mr > 8);  // (as qdh)
            for (int g = 0; g < p_.ngpu; g++) { xc.recv[g] = cdh ? xprH_[g] : xpr_[g]; xc.flags[g] = cdh ? xpfH_[g] : xpf_[g]; }
            if (xrecvd_ && xstage_ && xout_ && mr > 8) {  // staged without peer access: device slots (and flags)
                xc.recv[p_.rank] = xrecvd_;
                if (xflagd_) xc.flags[p_.rank] = xflagd_;
            }
            xc.seq = xseq_;
            xc.done = xdone_;
            xc.scnt = xscnt_;
            const int cpar = xstage_ ? (++xc_k_) & (XSLOT - 1) : 0;
            const bool cstg = xstage_ && xout_ && mr > 8;
            const Xchg xcs = cstg ? xchg_outbox(1, xc, cpar, xper(p_)) : xc;
            if (!pf_ && !cdh && !cstg && p_.ngpu > 1) comm_test_spin(st_);  // test (QE_DECODE_TEST_STORE_US)
            xb_add(XB_PART, (size_t)mr * (x16o ? (size_t)QPC(p_) * XP16 * 4 : (size_t)xper(p_) * 4) * (p_.ngpu - 1));
            if (qsa_split_ && !dh && qsa_defers(m, sel_on_)) {  // pipelined: the combine + o_proj in qsa_back
                // (qsa_defers(m) = x16o && (!cstg || xcs_) && mr == m: the pipelined loop asks it before the chunk)
                // CE (FLASH_QSA_PIPE_CE): the outbox of this parity is free once its previous side copies finished; the
                // copies + flag (value computed here, before the pending chunk's combine bumps the counter) on xcs_
                if (cstg && xce_rec_[cpar]) CUDA_CHECK(cudaStreamWaitEvent(st_, xce_[cpar], 0));
                if (p_.ngpu > 1) k_xsend16<<<dim3(p_.ngpu - 1, std::min(16, (mr + 3) / 4)), 256, 0, st_>>>(attn_x_, mr, xcs, p_, qsa_ahead_);
                if (cstg) {
                    k_seq_word<<<1, 1, 0, st_>>>(xsw_ + 4 + cpar, xc.seq, qsa_ahead_);
                    CUDA_CHECK(cudaEventRecord(xcf_, st_));
                    CUDA_CHECK(cudaStreamWaitEvent(xcs_, xcf_, 0));
                    xchg_send(1, xc, cpar, mr, (size_t)QPC(p_) * XP16 * 4, xper(p_), xcs_, xsw_ + 4 + cpar);
                    CUDA_CHECK(cudaEventRecord(xce_[cpar], xcs_));
                    xce_rec_[cpar] = true;
                }
                QsaBack& q = qpend_[qsa_buf_];
                q.L = &L; q.prow = prow; q.ax = attn_x_; q.mr = mr; q.ld = ld; q.ql = ql; q.nqp = nqp; q.ce = cstg;
                qsa_deferred_ = true;
                return;
            } else if (x16o) {
                CHECK(!psendf_, "fused partial send outside the tagged-word exchange");
                if (p_.ngpu > 1) k_xsend16<<<dim3(p_.ngpu - 1, std::min(16, (mr + 3) / 4)), 256, 0, st_>>>(attn_x_, mr, xcs, p_);
                if (cstg) { xchg_send(1, xc, cpar, mr, (size_t)QPC(p_) * XP16 * 4, xper(p_)); ce_prewait(xc); }
                else xpull(xc, 1, mr, (size_t)QPC(p_) * XP16 * 4, xper(p_));
                k_qsa_comb16<<<dim3(ql, mr), HD, 0, st_>>>(attn_x_, mr, prow, ld, abr, ql * HD, xc, p_, nqp * HD, kv4_);
            } else if (xll_on() && comm_.p2p && mr <= 8 && !cstg && !cdh && p_.ngpu > 1) {  // [q35-xll] tags in the data words ([q4int2-review] P2P only: without it the tagged words hung, watchdog trap)
                if (!psendf_) k_xsend_ll<<<dim3(p_.ngpu - 1, xs_blocks(mr)), 256, 0, st_>>>(attn_x_, mr, xc, p_);
                psendf_ = false;
                k_qsa_comb2_ll<<<dim3(ql, mr), HD, 0, st_>>>(attn_x_, mr, prow, ld, abr, ql * HD, xc, p_, nqp * HD, kv4_);
            } else {
            psendf_ = false;  // ([q4int2-review L2] a fused send without the tagged consumer (staged / host path): wasted stores only, cleared here)
            if (p_.ngpu > 1) k_xsend<<<dim3(p_.ngpu - 1, xs_blocks(mr)), 256, 0, st_>>>(attn_x_, mr, xcs, p_);
            KCHK("k_xsend");
            if (cstg) { xchg_send(1, xc, cpar, mr, (size_t)xper(p_) * 4, xper(p_)); ce_prewait(xc); }
            else xpull(xc, 1, mr, (size_t)xper(p_) * 4, xper(p_));
            if (mc_late) { AttnDst md; for (int z = 0; z < 8; z++) md.o[z] = mld_[z]; k_attn_mcomb1<<<dim3(ql, mr), HD, 0, st_>>>(md, mls_, mr, prow, ld, abr, ql * HD, xc, p_, nqp * HD, kv4_); }
            else
            k_qsa_comb2<<<dim3(ql, mr), HD, 0, st_>>>(attn_x_, mr, prow, ld, abr, ql * HD, xc, p_, nqp * HD, kv4_);
            mls_ = 0;
            }
            KCHK("k_qsa_comb2");
        } else {
            const int per = NQ * (HD + 2);
            for (int t = 0; t < mr; t++)
                allgather_small(attn_x_ + (size_t)t * per, per, attn_all_ + (size_t)t * p_.ngpu * per, comm_, p_.rank, ctr_, st_);
            k_qsa_comb<<<dim3(ql, mr), HD, 0, st_>>>(attn_all_, p_.ngpu, mr, prow, ld, abr, ql * HD, p_, kv4_);
            KCHK("k_qsa_comb");
        }
    }
    if (dh) k_dbg_hash<<<64, 256, 0, st_>>>(reinterpret_cast<const unsigned*>(ab_), (size_t)m * ql * HD / 2, dh + 10);
    if (!pf_) nfs(ab_, (size_t)m * ql * HD, 1, 22);  // [i73-sm120] FLASH_NF_SITES
    if (L.o4.q && !pf_) {  // [q35-i4a-qsa] INT4 o_proj: fp16 copy of the attention output for gemv_w4h
        xh_pack(ab_, ql * HD, ql * HD, m, ah_, ql * HD, st_);
        qsa_proj(L.o, L.o4, ab_, ah_, ql * HD, part_, H, m);
    } else qsa_proj(L.o, L.o4, ab_, nullptr, ql * HD, part_, H, m);
    if (!ijoined) CUDA_CHECK(cudaStreamWaitEvent(st_, pfe1_, 0));
    if (dh) k_dbg_hash<<<64, 256, 0, st_>>>(reinterpret_cast<const unsigned*>(part_), (size_t)m * H, dh + 11);
}

void Worker::xpull(Xchg& x, int kind, int mr, size_t rowb, size_t per) {
    static const bool on = env_int("QE_HOST_XPULL", 1);
    if (!on || p_.ngpu < 2 || mr <= 0) return;
    // peer access on, decode exchange on this card's host-memory slots (dhx_, QE_DECODE_COMM=host or a host pick): the
    // same pull into this card's device slots (bpx03#21: without it every attention block polled the host flags and read
    // the rows over PCIe, 3 cards 12.1 vs 8.3 ms per decode step)
    const bool hv = comm_.p2p && xpcntH_ &&
                    x.recv[p_.rank] == (kind == 0 ? xqrecvH_ : kind == 1 ? xrecvH_ : xirecvH_);
    if (!hv && (!xpcnt_ || comm_.p2p)) return;
    // kind 2 (indexer keys): flags only. Each row block of k_idx_select reads its peers' rows once (no redundant
    // host reads to save), but every block polled the host flag words: one serialized PCIe read per block and peer
    // (~0.64 ms per 512-row chunk, 3 cards without P2P); the rows stay in the host-mapped slot
    if (static const bool io = env_int("QE_HOST_XPULL_IDX", 1); kind == 2 && !io) return;
    float* const d = hv ? (kind == 0 ? xqrecvdH_ : kind == 1 ? xrecvdH_ : nullptr)
                        : (kind == 0 ? xqrecvd_ : kind == 1 ? xrecvd_ : nullptr);
    unsigned* const f = hv ? (kind == 0 ? xqflagdH_ : kind == 1 ? xflagdH_ : xiflagdH_)
                           : (kind == 0 ? xqflagd_ : kind == 1 ? xflagd_ : xiflagd_);
    if (!f) return;
    const int bytes = kind == 2 ? 0 : (int)((size_t)mr * rowb);
    const int gy = std::max(1, std::min(8, bytes / 16384));
    k_xpull<<<dim3(p_.ngpu - 1, gy), 256, 0, st_>>>(x.recv[p_.rank], d, x.flags[p_.rank], f, x.seq, (hv ? xpcntH_ : xpcnt_) + kXchgRanks * kind, p_.rank,
                                                    p_.ngpu, (size_t)XROWS * per, bytes);
    KCHK("k_xpull");
    if (d) x.recv[p_.rank] = d;
    x.flags[p_.rank] = f;
}

bool Worker::qsa_defers(int m, bool sel) const {
    static const bool x16_on = env_int("FLASH_X16", 1);
    static const bool selsub = env_int("FLASH_SEL_SUB", 0);
    const bool p2p = true;  // [xp2p-ignore] FLASH_XP2P is ignored (see qsa)
    const int sub = sel && selsub ? DECM
                    : (sel && idx_lend_ && ec_on_ && !bt_taken_ && idx_lend_sub_on()) ? MAXM
                    : (sel ? idx_rows_ : XROWS);  // qsa() runs the chunk in sub-chunks of this many rows
    const bool cstg = xstage_ && xout_ && m > 8;
    return p2p && x16_on && !qsa_a_ && m > 8 && m <= sub && (!cstg || xcs_);
}

void Worker::ce_prewait(const Xchg& x) {
    // Under the CE partial pipeline a pending chunk's copies run on xcs_ (and the slow-link emulation puts a kernel
    // there); a consumer grid spinning in every block held every SM, that kernel never started, its flags never left,
    // and the peers' consumers waited for them in turn (3 cards, FLASH_TEST_LINK_GBPS=3.3, 90K: collective timeout at
    // exchange 0x70). One spinning block leaves the other SMs free.
    // FLASH_CE_PREWAIT: 1 (default) = only when a kernel can sit on the side stream (the slow-link emulation's
    // k_link_emul; host staging: k_xs_flag / k_xs_wait / k_xs_local always run there; on the CE product path xcs_ holds
    // copies only, which need no SM, so the cycle cannot form there and the extra kernel per exchange cost 0.4 % of a
    // 3-card 90K prefill); 2 = always; 0 = off. A kernel added to xcs_ later must be added to the auto
    // condition.
    static const int mode = env_int("FLASH_CE_PREWAIT", 1);
    const bool side_kernels = comm_.lemu > 0.f || comm_.xfer == kXferHost;
    if ((mode >= 2 || (mode == 1 && side_kernels)) && pf_ && p_.ngpu > 1 && (comm_.xfer == kXferCE || comm_.xfer == kXferHost))
        k_qpf_qwait<<<1, 32, 0, st_>>>(x, p_);
}

void Worker::qsa_back(int slot) {
    QsaBack& q = qpend_[slot];
    if (!q.L) return;  // the chunk ran unsplit
    Xchg xc;
    for (int g = 0; g < p_.ngpu; g++) { xc.recv[g] = xpr_[g]; xc.flags[g] = xpf_[g]; }
    if (xrecvd_ && q.ce) {  // (staged without peer access: the device slots and flags)
        xc.recv[p_.rank] = xrecvd_;
        if (xflagd_) xc.flags[p_.rank] = xflagd_;
    }
    xc.seq = xseq_;
    xc.done = xdone_;
    xc.scnt = xscnt_;
    if (q.ce) ce_prewait(xc);  // (the partials of this chunk come by the side stream's copies)
    k_qsa_comb16<<<dim3(q.ql, q.mr), HD, 0, st_>>>(q.ax, q.mr, q.prow, q.ld, ab_, q.ql * HD, xc, p_, q.nqp * HD, kv4_);
    KCHK("k_qsa_comb16 (back)");
    qsa_proj(q.L->o, q.L->o4, ab_, nullptr, q.ql * HD, part_, H, q.mr);  // [q4int2-review H2] (INT4 o_proj: L.o is empty)
    q.L = nullptr;
}

// [disk-tier-r1] one routing-trace record: [layer, rows, has lookahead, record index], the rows' experts [8][TOPK],
// the lookahead logits [8][NE] (next layer's router on this layer's MoE input)
__global__ void k_rtrace(const int* __restrict__ gsel, const float* __restrict__ la, int m, int layer, unsigned* cnt, int* ring,
                         unsigned cap) {
    __shared__ unsigned slot;
    if (threadIdx.x == 0) slot = atomicAdd(cnt, 1u);
    __syncthreads();
    if (slot >= cap) return;
    int* r = ring + (size_t)slot * kRtRec;
    const int t = threadIdx.x;
    if (t == 0) { r[0] = layer; r[1] = m; r[2] = la ? 1 : 0; r[3] = (int)slot; }
    for (int i = t; i < m * TOPK; i += blockDim.x) r[4 + i] = gsel[i];
    if (la) {
        float* f = reinterpret_cast<float*>(r + 4 + kRtRows * TOPK);
        for (int i = t; i < m * NE; i += blockDim.x) f[i] = la[(i / NE) * RROWS + i % NE];
    }
}

// [disk-tier-r01fix] the ring only on the worker flash_run dumps (rtrace_owner: the first rank-0 worker of a one-rank layout that
// holds every layer, review L4 / L7), only on a route path that fills gsel (review M4), at most a quarter of MemAvailable
// (review L6); freed by the dump (review L4). The server never dumps: the env is ignored there with a line
std::atomic<int>& rtrace_owner() { static std::atomic<int> v{0}; return v; }  // 1: flash_run wants a trace, 2: claimed
void Worker::rtrace_alloc() {
    int want = 1;
    if (!rtrace_owner().compare_exchange_strong(want, 2)) {
        static std::atomic<bool> said{false};
        if (want == 0 && !said.exchange(true))
            fprintf(stderr, "[flash] FLASH_RTRACE ignored: the routing trace is a flash_run measurement (no dump in the server)\n");
        return;
    }
    const int rv = env_int("FLASH_ROUTE", 0);
    // [qfn2-pf-p0] FLASH_RTRACE_TP=1: also on a TP layout (rank 0; the router and the routing are replicated, every layer here)
    const bool tp_ok = env_int("FLASH_RTRACE_TP", 0);  // (rtrace_alloc runs on rank 0 only)
    if ((p_.ngpu != 1 && !tp_ok) || p_.pp() || views()) {
        fprintf(stderr, "[flash] FLASH_RTRACE ignored: the trace needs one rank holding every layer (no TP / pipeline stages / views)\n");
        return;
    }
    if (!env_int("FLASH_ROUTER8", 1) || rv == 1 || rv == 2) {
        fprintf(stderr, "[flash] FLASH_RTRACE ignored: FLASH_ROUTER8=0 / FLASH_ROUTE=1 or 2 route single rows through k_route2, which does "
                "not record the experts it picks (the trace would hold stale routing)\n");
        return;
    }
    const size_t rec = (size_t)kRtRec * 4;
    const double av = (double)qe_hostmem::available(true);
    const long long want_n = std::max(1024, env_int("FLASH_RTRACE_RECS", 32768));
    const long long cap_n = std::max<long long>(1024, (long long)(0.25 * av / rec));
    rt_cap_ = (unsigned)std::min<long long>({want_n, cap_n, 0x7fffffffLL / (long long)rec});
    if ((long long)rt_cap_ < want_n)
        fprintf(stderr, "[flash] FLASH_RTRACE_RECS=%lld: %.0f MB would exceed a quarter of MemAvailable (%.1f GB): %u records instead\n",
                want_n, want_n * rec / 1e6, av / 1e9, rt_cap_);
    const size_t b = (size_t)rt_cap_ * rec;
    if (cudaHostAlloc((void**)&rt_ring_, b, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
        cudaGetLastError();
        rt_ring_ = nullptr;
        fprintf(stderr, "[flash] FLASH_RTRACE: %.0f MB of mapped host memory not available: no trace\n", b / 1e6);
        return;
    }
    memset(rt_ring_, 0, b);
    CUDA_CHECK(cudaHostGetDevicePointer((void**)&rt_ring_d_, rt_ring_, 0));
    rt_cnt_ = (unsigned*)dalloc(4);
    CUDA_CHECK(cudaMemset(rt_cnt_, 0, 4));
    rt_la_ = (float*)dalloc((size_t)kRtRows * RROWS * 4);
    fprintf(stderr, "[flash] routing trace on (FLASH_RTRACE): %u records, %.0f MB of mapped host memory\n", rt_cap_, b / 1e6);
}

void Worker::rtrace(Layer& L, int m) {
    const bool mtp = &L == &mtp_;
    const int li = mtp ? LAYERS : (int)(&L - L_.data());
    const float* la = nullptr;
    if (!mtp && li + 1 < LAYERS && L_[li + 1].here) {
        const Layer& N = L_[li + 1];
        if (N.router8.q) gemv_w8(N.router8, x_, H, rt_la_, RROWS, m, st_);
        else gemv_w16(N.router, x_, H, rt_la_, RROWS, m, st_, 1, (size_t)kRtRows * RROWS);
        la = rt_la_;
    }
    k_rtrace<<<1, 256, 0, st_>>>(gsel_, la, m, li, rt_cnt_, rt_ring_d_, rt_cap_);
    KCHK("k_rtrace");
}

// header (int32): 'RTR3', record words, TOPK, NE, records written (review L5: a reader can tell a cut file), rows per record
void Worker::rtrace_dump(const char* path) {
    if (!rt_ring_) return;
    CUDA_CHECK(cudaSetDevice(dev_));
    CUDA_CHECK(cudaDeviceSynchronize());
    unsigned n = 0;
    CUDA_CHECK(cudaMemcpy(&n, rt_cnt_, 4, cudaMemcpyDeviceToHost));
    const unsigned k = std::min(n, rt_cap_);
    FILE* f = fopen(path, "wb");
    bool ok = f != nullptr;
    if (ok) {
        // [qfn2-pf-p1] (review L9) 'RTR3': + the rows per record (kRtRows; 'RTR2' records held 8)
        const int hdr[6] = {0x52545233 /* 'RTR3' */, kRtRec, TOPK, NE, (int)k, kRtRows};
        ok = fwrite(hdr, 4, 6, f) == 6 && fwrite(rt_ring_, (size_t)kRtRec * 4, k, f) == k;
        ok = (fclose(f) == 0) && ok;
    }
    if (!ok) {
        fprintf(stderr, "[flash] routing trace: writing %s failed (%s): file removed\n", path, strerror(errno));
        if (f) remove(path);
    } else {
        fprintf(stderr, "[flash] routing trace: %u records written to %s%s\n", k, path, n > rt_cap_ ? " (ring full: later ones dropped)" : "");
    }
    CUDA_CHECK(cudaFreeHost(rt_ring_));  // (review L4)
    rt_ring_ = rt_ring_d_ = nullptr;
}


// [qfn2-pf-p1] next-layer expert prefetch (default on where the host-backed rule applies; FLASH_EC_PF=0 off fixes)
// each row's top-TOPK lookahead experts counted per expert (rank by value, ties by index: the router's order)
__global__ void k_epf_mark(const float* __restrict__ la, int ld, int* __restrict__ marks) {
    __shared__ float s[NE];
    const int r = blockIdx.x, t = threadIdx.x;
    const float v = la[(size_t)r * ld + t];
    s[t] = v;
    __syncthreads();
    int rank = 0;
    for (int j = 0; j < NE; j++) rank += (s[j] > v) || (s[j] == v && j < t);
    if (rank < TOPK) atomicAdd(marks + t, 1);
}
// (review L10) entries a broken step left switched go back first; then the marked experts' host-backed groups, ordered by
// the rows that marked the expert (review M2; ties by expert, group), the first n; marks cleared
__global__ void k_epf_pick(int* __restrict__ marks, const int* __restrict__ gmap, int ndev, uintptr_t* __restrict__ tab,
                           int n, int* __restrict__ ci, uintptr_t* __restrict__ old, int* __restrict__ cnt, const char* ring) {
    __shared__ int sk[NE], sn[NE], stot;
    const int e = threadIdx.x;
    if (e < n && old[e]) {
        atomicCAS(reinterpret_cast<unsigned long long*>(tab + ci[e]), (unsigned long long)(uintptr_t)(ring + (size_t)e * GRP_BYTES),
                  (unsigned long long)old[e]);
        old[e] = 0;
    }
    if (e == 0) stot = 0;
    const int key = marks[e];
    marks[e] = 0;
    int c[NGRP], k = 0;
    if (key)
        for (int g = 0; g < NGRP; g++) {
            const int li = gmap[e * NGRP + g];
            if (li >= ndev && (tab[li - ndev] & 1)) c[k++] = li - ndev;
        }
    sk[e] = key;
    sn[e] = k;
    __syncthreads();
    if (k) atomicAdd(&stot, k);
    int base = 0;
    if (k)
        for (int f = 0; f < NE; f++) base += (sk[f] > key || (sk[f] == key && f < e)) ? sn[f] : 0;
    for (int i = 0; i < k && base + i < n; i++) { ci[base + i] = c[i]; old[base + i] = 0; }
    __syncthreads();
    if (e == 0) *cnt = min(stot, n);
}
// block k: group ci[k] host -> ring slot k, then its entry switched to the copy if it is still the host address (review L6)
__global__ void k_epf_copy(uintptr_t* __restrict__ tab, const int* __restrict__ ci, uintptr_t* __restrict__ old,
                           const int* __restrict__ cnt, char* __restrict__ ring) {
    const int k = blockIdx.x;
    if (k >= *cnt) return;
    const int i = ci[k];
    const uintptr_t p = tab[i];
    if (!(p & 1)) return;  // (cached meanwhile: nothing to do)
    const uint4* src = reinterpret_cast<const uint4*>(p & ~(uintptr_t)1);
    uint4* dst = reinterpret_cast<uint4*>(ring + (size_t)k * GRP_BYTES);
    for (size_t j = threadIdx.x; j < GRP_BYTES / 16; j += blockDim.x) dst[j] = src[j];
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        if (atomicCAS(reinterpret_cast<unsigned long long*>(tab + i), (unsigned long long)p, (unsigned long long)(uintptr_t)dst) == p)
            old[k] = p;
    }
}
// switched entries back (only where the entry still points at the ring slot: review L6); stats: picked, switched, layers
__global__ void k_epf_restore(uintptr_t* __restrict__ tab, const int* __restrict__ ci, uintptr_t* __restrict__ old,
                              const int* __restrict__ cnt, const char* ring, unsigned long long* stat) {
    unsigned sw = 0;
    const int n = *cnt;
    for (int k = threadIdx.x; k < n; k += blockDim.x)
        if (old[k]) {
            sw++;
            atomicCAS(reinterpret_cast<unsigned long long*>(tab + ci[k]), (unsigned long long)(uintptr_t)(ring + (size_t)k * GRP_BYTES),
                      (unsigned long long)old[k]);
            old[k] = 0;
        }
    if (!stat) return;
    for (int o = 16; o; o >>= 1) sw += __shfl_xor_sync(~0u, sw, o);
    if (threadIdx.x == 0 && n) {
        atomicAdd(stat + 0, (unsigned long long)n);
        atomicAdd(stat + 1, (unsigned long long)sw);
    }
    if (threadIdx.x == 0) atomicAdd(stat + 3, 1ull);
}
// (review M1) true hits: the layer's jobs whose group pointer lies in its ring parity (the job builder read the copy)
__global__ void k_epf_hits(const MoeJob* __restrict__ jobs, const int* __restrict__ njobs, const char* lo, const char* hi,
                           unsigned long long* stat) {
    unsigned h = 0;
    for (int j = threadIdx.x; j < *njobs; j += blockDim.x) {
        const char* g = reinterpret_cast<const char*>(jobs[j].gq);
        h += g >= lo && g < hi;
    }
    for (int o = 16; o; o >>= 1) h += __shfl_xor_sync(~0u, h, o);
    __shared__ unsigned sh[8];
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = h;
    __syncthreads();
    if (threadIdx.x == 0) {
        unsigned t = 0;
        for (int w = 0; w < (int)(blockDim.x >> 5); w++) t += sh[w];
        if (t) atomicAdd(stat + 2, (unsigned long long)t);
    }
}

// (review L11) on the worker's card, non-fatal (qe_destroy after a fault)
void Worker::epf_report() {
    if (!epf_stat_d_) return;
    cudaSetDevice(dev_);
    unsigned long long v[4] = {};
    if (cudaDeviceSynchronize() != cudaSuccess || cudaMemcpy(v, epf_stat_d_, sizeof(v), cudaMemcpyDeviceToHost) != cudaSuccess) {
        (void)cudaGetLastError();
        return;
    }
    fprintf(stderr, "[flash] GPU%d rank %d expert prefetch: %llu layers, picked %.2f / layer, switched %.2f, read by the job "
            "builder (hits) %.2f; hits / picked %.3f, late or unused %.2f / layer\n", dev_, p_.rank, v[3],
            v[3] ? (double)v[0] / v[3] : 0.0, v[3] ? (double)v[1] / v[3] : 0.0, v[3] ? (double)v[2] / v[3] : 0.0,
            v[0] ? (double)v[2] / v[0] : 0.0, v[3] ? ((double)v[1] - v[2]) / v[3] : 0.0);
}
void Worker::epf_free() {
    if (!epf_ev_join_) return;
    cudaSetDevice(dev_);
    for (int i = 0; i < LAYERS; i++) { cudaEventDestroy(epf_ev_pick_[i]); cudaEventDestroy(epf_ev_moe_[i]); }
    cudaEventDestroy(epf_ev_join_);
    epf_ev_join_ = nullptr;
    epf_on_ = false;
}

// (review L8) at the first tick, outside any capture: optional buffers (dalloc_try: off with a line when the card is short),
// the side stream at the lowest priority from mkstream (quiesce / release lists)
bool Worker::epf_alloc() {
    CUDA_CHECK(cudaSetDevice(dev_));
    epf_n_ = std::max(1, std::min(64, env_int("FLASH_EC_PF_N", epf_n_)));
    const size_t need[6] = {(size_t)MAXM * RROWS * 4, (size_t)NE * 4, (size_t)LAYERS * epf_n_ * 4,
                            (size_t)LAYERS * epf_n_ * sizeof(uintptr_t), (size_t)LAYERS * 4, (size_t)2 * epf_n_ * GRP_BYTES};
    void* p[6] = {};
    for (int i = 0; i < 6; i++)
        if (!(p[i] = dalloc_try(need[i]))) {
            fprintf(stderr, "[flash] GPU%d rank %d: next-layer expert prefetch off (FLASH_EC_PF): %.1f MB not free\n", dev_,
                    p_.rank, need[i] / 1e6);
            return false;  // (the buffers taken so far stay unused: < 10 MB)
        }
    epf_la_ = (float*)p[0]; epf_marks_ = (int*)p[1]; epf_ci_ = (int*)p[2]; epf_old_ = (uintptr_t*)p[3]; epf_cnt_ = (int*)p[4];
    epf_ring_ = (char*)p[5];
    CUDA_CHECK(cudaMemset(epf_marks_, 0, need[1]));
    CUDA_CHECK(cudaMemset(epf_old_, 0, need[3]));
    CUDA_CHECK(cudaMemset(epf_cnt_, 0, need[4]));
    if (env_int("FLASH_EC_PF_STATS", 0) && (epf_stat_d_ = (unsigned long long*)dalloc_try(4 * sizeof(unsigned long long))))
        CUDA_CHECK(cudaMemset(epf_stat_d_, 0, 4 * sizeof(unsigned long long)));
    int lo = 0, hi = 0;
    CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&lo, &hi));
    mkstream(&epf_st_, cudaStreamNonBlocking, lo);  // (lo: the lowest priority)
    for (int i = 0; i < LAYERS; i++) {
        CUDA_CHECK(cudaEventCreateWithFlags(&epf_ev_pick_[i], cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&epf_ev_moe_[i], cudaEventDisableTiming));
    }
    CUDA_CHECK(cudaEventCreateWithFlags(&epf_ev_join_, cudaEventDisableTiming));
    fprintf(stderr, "[flash] GPU%d rank %d: next-layer expert prefetch on (FLASH_EC_PF): up to %d host-backed groups per layer "
            "from %d rows, ring %.0f MB%s\n", dev_, p_.rank, epf_n_, env_int("FLASH_EC_PF_MIN_ROWS", 9), 2.0 * epf_n_ * GRP_BYTES / 1e6,
            epf_stat_d_ ? ", counters on (FLASH_EC_PF_STATS)" : "");
    return true;
}

// layer l's routing done: on the side stream, layer l+1's router on l's MoE input (x_), the marks, the pick for l+1
void Worker::epf_begin(Layer& L, int m) {
    static const int mmin = env_int("FLASH_EC_PF_MIN_ROWS", 9);  // (single-sequence steps: the fork, GEMV and joins cost more)
    if (!epf_on_ || pf_ || &L == &mtp_ || m > DECM || m < mmin) return;
    const int li = (int)(&L - L_.data());
    if (li < 0 || li + 1 >= LAYERS || !L_[li + 1].here || !L_[li + 1].router8.q) return;
    const Layer& N = L_[li + 1];
    CUDA_CHECK(cudaEventRecord(epf_ev_pick_[li], st_));  // (fork: x_ is this layer's MoE input)
    CUDA_CHECK(cudaStreamWaitEvent(epf_st_, epf_ev_pick_[li], 0));
    // (review L7) rows in chunks of 8: gemv_w8 packs x into the shared per-device workspace from 9 rows, which a GEMV on st_
    // could use at the same time; up to 8 rows it reads x_ directly
    for (int r0 = 0; r0 < m; r0 += 8)
        gemv_w8(N.router8, x_ + (size_t)r0 * H, H, epf_la_ + (size_t)r0 * RROWS, RROWS, std::min(8, m - r0), epf_st_);
    k_epf_mark<<<m, NE, 0, epf_st_>>>(epf_la_, RROWS, epf_marks_);
    k_epf_pick<<<1, NE, 0, epf_st_>>>(epf_marks_, N.gmap, N.ndev, ec_tab_d_ + N.coff, epf_n_, epf_ci_ + (size_t)(li + 1) * epf_n_,
                                      epf_old_ + (size_t)(li + 1) * epf_n_, epf_cnt_ + li + 1,
                                      epf_ring_ + (size_t)((li + 1) & 1) * epf_n_ * GRP_BYTES);
    KCHK("k_epf_pick");
    CUDA_CHECK(cudaEventRecord(epf_ev_pick_[li], epf_st_));
    epf_begun_[li] = true;
}

// layer l's MoE kernels done. (review M3) The restore of l and the copies for l+1 run on the side stream behind this point;
// the main stream waits only for the pick (x_ is overwritten from here on) and joins the side stream once, where the chain
// ends (the last layer of the step)
void Worker::epf_end(Layer& L) {
    if (!epf_on_ || pf_ || &L == &mtp_) return;
    const int li = (int)(&L - L_.data());
    if (li < 0 || li >= LAYERS) return;
    const char* ring_l = epf_ring_ + (size_t)(li & 1) * epf_n_ * GRP_BYTES;
    if (epf_launched_[li] && epf_stat_d_)  // (review M1) on st_: jobs_ still hold this layer's jobs
        k_epf_hits<<<1, 256, 0, st_>>>(jobs_, njobs_, ring_l, ring_l + (size_t)epf_n_ * GRP_BYTES, epf_stat_d_);
    if (!epf_launched_[li] && !epf_begun_[li]) return;
    if (epf_begun_[li]) CUDA_CHECK(cudaStreamWaitEvent(st_, epf_ev_pick_[li], 0));
    CUDA_CHECK(cudaEventRecord(epf_ev_moe_[li], st_));
    CUDA_CHECK(cudaStreamWaitEvent(epf_st_, epf_ev_moe_[li], 0));
    if (epf_launched_[li]) {
        k_epf_restore<<<1, 32, 0, epf_st_>>>(ec_tab_d_ + L.coff, epf_ci_ + (size_t)li * epf_n_, epf_old_ + (size_t)li * epf_n_,
                                             epf_cnt_ + li, ring_l, epf_stat_d_);
        KCHK("k_epf_restore");
        epf_launched_[li] = false;
    }
    if (epf_begun_[li]) {
        epf_begun_[li] = false;
        const Layer& N = L_[li + 1];
        k_epf_copy<<<epf_n_, 256, 0, epf_st_>>>(ec_tab_d_ + N.coff, epf_ci_ + (size_t)(li + 1) * epf_n_,
                                                epf_old_ + (size_t)(li + 1) * epf_n_, epf_cnt_ + li + 1,
                                                epf_ring_ + (size_t)((li + 1) & 1) * epf_n_ * GRP_BYTES);
        KCHK("k_epf_copy");
        epf_launched_[li + 1] = true;
    } else {  // end of the chain: one join
        CUDA_CHECK(cudaEventRecord(epf_ev_join_, epf_st_));
        CUDA_CHECK(cudaStreamWaitEvent(st_, epf_ev_join_, 0));
    }
}

#include "tier_disk.cuh"  // [disk-tier-r2 / r3]

void Worker::moe(Layer& L, int m) {
    static const int pfx = env_int("FLASH_PFX", 0);
    // [scale-m64] batched steps of more than DECM rows take this path too (the decode job lists hold DECM rows)
    if ((pf_ || m > DECM) && !(pfx & 2)) {  // prefill: router GEMM, per-expert row lists, each expert group read once for its rows
        int ns = 4;
        if (moe_pre_) {
        } else {
        if (L.router8.q) { rows8(L.router8, x_, H, rlog_, RROWS, m, st_); ns = 1; }
        else gemv_w16_rows(L.router, x_, H, rlog_, RROWS, m, st_, 4, (size_t)m * RROWS);
        k_topk_rows<<<m, NE, 0, st_>>>(rlog_, ns, gsel_, gw_, gsh_, L.stats, m);
        }
        if (dt_ && pf_ && pfs_use_) dt_pfpred(L, m);  // ([scale-m64] review H1: a wide decode step is no staged prefill)  // [disk-tier-r5] the next layer's experts, for its staging request (rlog_ is free now)
        // down into the slot buffer + ordered sums (not in deterministic mode: its fixed-point atomics are exact)
        // when the batch's slots fit the mixer scratch block
        const size_t srows = (size_t)moe_slot_rows_ + (bt_taken_ ? moe_slot_rows2c_ : 0);  // (the window cuts' buffer size)
        const size_t srows_all = (size_t)moe_slot_rows_ + (bt_taken_ ? moe_slot_rows2_ : 0);  // [q4pf-moe1w] (>= srows)
        const bool slot = !detpart_ && moe_slots_ && (size_t)m * (TOPK + 1) <= srows;
        // slot windows ([qfn-boot-det]): a larger batch (whole-batch MoE over host-backed groups, big batches) runs the
        // ordered down + sum once per window of <= srows slots (k_slot_cuts), the weights still read once; nwin bounds the
        // windows (each full window holds > srows - m slots). FLASH_MOE_WIN=0: the float-atomic k_moe_dn_pf (order noise)
        // (tried: exact fixed-point k_moe_dn_pf sums in the unused slot buffer: 1900 rows 0.277 s vs windows 0.252 s)
        static const bool win_on = env_int("FLASH_MOE_WIN", 1);
        const int nwin = (size_t)m < srows ? (int)((size_t)m * (TOPK + 1) / (srows - m)) + 2 : 0;
        const bool win = !detpart_ && !slot && moe_slots_ && win_on && nwin > 0 && nwin < kSlotCutMax;
        if (!detpart_ && !slot && !win) {
            static bool said = false;
            if (!said) {
                said = true;
                fprintf(stderr, "[flash] GPU%d: MoE down of %d rows over float atomics (slot rows %zu, windows %s): greedy output may "
                        "differ run to run (not reproducible, not batch-invariant)\n", dev_, m, srows, win_on ? "too many" : "off");
            }
        }
        if (pf_ && pf_ehits_ && &L != &mtp_ && pf_warm_on()) {
            const int li = (int)(&L - L_.data());
            if (li >= 0 && li < LAYERS)
                k_pf_ehits<<<std::min(64, (m * TOPK + 255) / 256), 256, 0, st_>>>(gsel_, m * TOPK, pf_ehits_ + (size_t)li * NE);
        }
        k_jobs_pf<<<1, NE, 0, st_>>>(m, L.gmap, L.groups, pf_ && pfs_use_ && &L != &mtp_ ? stab(L) : ctab(L), L.ndev, gsel_, gw_, gsh_,
                                     pfjobs_, pftl_, pfwl_, njobs_, slot || win ? pfinv_ : nullptr);
        KCHK("k_jobs_pf");
        if (dt_) dt_gate(L, pfjobs_, (int)sizeof(PfJob), true, m);  // [disk-tier-r3] absent cold groups read before the MoE (r5: and the next layer's ahead)
        if (dt_) dt_xstage(L, m);  // [disk-tier-r5b] the touched host-backed groups copied into the staging ring, the jobs pointed there
        if (!detpart_ && !slot && !win) CUDA_CHECK(cudaMemsetAsync(part_, 0, (size_t)m * H * 4, st_));
        const int mj = std::min(maxjob_pf_, maxjob_ + maxlg_ * ((m * (TOPK + 1) + PF_SHJ - 1) / PF_SHJ));  // bound of the job count
        k_jobtrap<<<1, 1, 0, st_>>>(njobs_, mj);  // a count past the grid would drop expert work silently: abort instead
        static const bool jobchk = env_int("FLASH_JOBCHK", 0);
        if (jobchk) { if (!jobchk_) { CUDA_CHECK(cudaHostAlloc((void**)&jobchk_, 32, cudaHostAllocMapped)); memset(jobchk_, 0, 32); }
                      k_jobchk<<<1, 1, 0, st_>>>(njobs_, mj, maxjob_pf_, 1, m, jobchk_); }
        // W4A8 gate_up (prefill-r3): the part's XH rows are quantized in place (each row's XQ bytes + scales fit its
        // 2H bytes; the rows are dead after this MoE, the next layer's input is gathered into them later)
        {
            int8_t* const xq = reinterpret_cast<int8_t*>(xh_);
            float2* const xqs = reinterpret_cast<float2*>(xq + H);
            // [q4pf-g128] FLASH_MOE_G128=1: MoE input scales per 128-k group (one integer flush per 128 k in gate_up instead
            // of per 64; lossy, opt-in: 10K -1.3 %)
            static const bool g128 = env_int("FLASH_MOE_G128", 0) != 0 && !moe_pre_;
            if (g128) k_xh_to_q<128><<<m, H / 16, 0, st_>>>(xh_, xq, xqs);
            else if (!moe_pre_) k_xh_to_q<64><<<m, H / 16, 0, st_>>>(xh_, xq, xqs);
            // half-group blocks (WT = 1: 128 registers, 2 blocks / SM). The whole-group variant (WT = 2, 248 registers,
            // 1 block / SM; tools/mb/mb_gu_det.cu) gave different activations for a few tokens now and then next to the
            // engine's other streams in an earlier test setup, and later proved deterministic but not faster.
            // [q4g-guwt2] Qwen4 one card: the whole-group block (WT = 2) is faster here (mb_moe4 4096 rows 1,295 -> 1,145 us,
            // bit-identical): FLASH_MOE_WT2=1 (default in the Qwen4 build), 0 off
#ifdef QE_Q35
            static const bool gu_wt2 = env_int("FLASH_MOE_WT2", 1) != 0;
#else
            static const bool gu_wt2 = env_int("FLASH_MOE_WT2", 0) != 0;
#endif
            static const bool xqchk = env_int("FLASH_DBG_XQCHK", 0);  // debug: inputs changed?
            const int li_dbg = (int)(&L - L_.data());
            if (xqchk && xqsnap_) {
                CUDA_CHECK(cudaMemcpyAsync(xqsnap_, xh_, (size_t)m * H * 2, cudaMemcpyDeviceToDevice, st_));
                CUDA_CHECK(cudaMemcpyAsync((char*)xqsnap_ + (size_t)pfbn_ * H * 2, pftl_, (size_t)m * (TOPK + 1) * 4, cudaMemcpyDeviceToDevice, st_));
            }
            lend_use(pfact_, (size_t)m * (TOPK + 1) * NGRP * GRP * 2, "MoE activations (pfact_)");
#ifdef QE_Q35
            auto gu_wf = [&]<int WF>() {  // [q35-nf4] NF4 routed experts + INT8 shared-expert records; [q35-int6] INT6 (WF 4); [q35-kf] kf (WF 5)
                if (g128) k_moe_gu_q<128, 1, false, kGuL128, WF><<<2 * mj, 256, 0, st_>>>(pfjobs_, njobs_, pftl_, pfwl_, xq, xqs, pfact_);
                else if (gu_wt2) k_moe_gu_q<64, 2, false, kGuL128, WF><<<mj, 256, 0, st_>>>(pfjobs_, njobs_, pftl_, pfwl_, xq, xqs, pfact_);
                else k_moe_gu_q<64, 1, false, kGuL128, WF><<<2 * mj, 256, 0, st_>>>(pfjobs_, njobs_, pftl_, pfwl_, xq, xqs, pfact_);
            };
            if (L.wf == 1) gu_wf.template operator()<1>();
            else if (L.wf == 4) gu_wf.template operator()<4>();
            else if (L.wf == 5) gu_wf.template operator()<5>();  // [q35-kf] kf routed experts + INT8 shared-expert records
            else
#endif
            if (format_ == WeightFormat::Int8) {
                if (g128) k_moe_gu_q_w8<8, 128, 1><<<2 * mj, 256, 0, st_>>>(pfjobs_, njobs_, pftl_, pfwl_, xq, xqs, pfact_);
                else if (gu_wt2) k_moe_gu_q_w8<8, 64, 2><<<mj, 256, 0, st_>>>(pfjobs_, njobs_, pftl_, pfwl_, xq, xqs, pfact_);
                else k_moe_gu_q_w8<8, 64, 1><<<2 * mj, 256, 0, st_>>>(pfjobs_, njobs_, pftl_, pfwl_, xq, xqs, pfact_);
            } else if (g128) k_moe_gu_q<128, 1><<<2 * mj, 256, 0, st_>>>(pfjobs_, njobs_, pftl_, pfwl_, xq, xqs, pfact_);
            else if (gu_wt2) k_moe_gu_q<64, 2><<<mj, 256, 0, st_>>>(pfjobs_, njobs_, pftl_, pfwl_, xq, xqs, pfact_);
            else k_moe_gu_q<64, 1><<<2 * mj, 256, 0, st_>>>(pfjobs_, njobs_, pftl_, pfwl_, xq, xqs, pfact_);
            static const bool gu2x = env_int("FLASH_DBG_GU2X", 0);  // debug: gate_up twice
#ifdef QE_Q35
            if (gu2x && actsnap_ && L.wf == 0) {  // ([q35-nf4] INT4 layers only: the rerun is the INT4 kernel)
#else
            if (gu2x && actsnap_) {
#endif
                const size_t rows = pfact_bytes_ / (GRP * 2);
                CUDA_CHECK(cudaMemcpyAsync(actsnap_, pfact_, pfact_bytes_, cudaMemcpyDeviceToDevice, st_));
                if (format_ == WeightFormat::Int8) k_moe_gu_q_w8<8, 64, 1><<<2 * mj, 256, 0, st_>>>(pfjobs_, njobs_, pftl_, pfwl_, xq, xqs, pfact_);
                else k_moe_gu_q<64, 1><<<2 * mj, 256, 0, st_>>>(pfjobs_, njobs_, pftl_, pfwl_, xq, xqs, pfact_);
                k_cmp_rows<<<(unsigned)rows, 64, 0, st_>>>(reinterpret_cast<const unsigned*>(pfact_), reinterpret_cast<const unsigned*>(actsnap_), (int)rows, GRP / 2, xqrec_, li_dbg, 2);
            }
            if (xqchk && xqsnap_) {
                k_cmp_rows<<<m, 256, 0, st_>>>(reinterpret_cast<const unsigned*>(xh_), reinterpret_cast<const unsigned*>(xqsnap_), m, H / 2, xqrec_, li_dbg, 0);
                k_cmp_rows<<<1, 256, 0, st_>>>(reinterpret_cast<const unsigned*>(pftl_), reinterpret_cast<const unsigned*>((char*)xqsnap_ + (size_t)pfbn_ * H * 2), 1, m * (TOPK + 1), xqrec_, li_dbg, 1);
            }
        }
        KCHK("k_moe_gu_pf");
        if (slot || win) {
            // W4A8 down (prefill-r3): the act rows quantized in place, then s8 MMA (user decision: kernel -15 %)
            if (win) {
                k_slot_cuts<<<1, NE, 0, st_>>>(m, gsel_, (int)srows, nwin, slcut_);
                static bool said = false;
                if (!said && p_.rank == 0) {
                    said = true;
                    fprintf(stderr, "[flash] MoE down in slot windows: %d rows x 11 slots over %zu slot rows (<= %d windows; reproducible, "
                                    "but a row's sum then depends on its batch: not batch-invariant)\n", m, srows, nwin);
                }
            }
            // [q4pf-moe1w] every window's slots fit the enlarged buffer: one down launch over all jobs (absolute slot rows)
            // and one sum kernel that adds the windows in order (k_moe_sum_w)
            const bool w1 = win && (size_t)m * (TOPK + 1) <= srows_all;
            for (int w = 0; w < (win && !w1 ? nwin : 1); w++) {
            const SlotBuf sb = win && !w1 ? SlotBuf{moe_slots_, moe_slot_rows_, moe_slots2_, 0, slcut_, w} : SlotBuf{moe_slots_, moe_slot_rows_, moe_slots2_};
            if (w == 0) {
                if (!maxloc_) {  // most local groups of one expert on this card (the act rows: <= m x 11 x maxloc)
                    for (int e = 0; e <= NE; e++) {
                        int c = 0;
                        for (int g = 0; g < NGRP; g++) c += (size_t)(e * NGRP + g) < p_.gcard.size() && p_.gcard[e * NGRP + g] == p_.rank;
                        maxloc_ = std::max(maxloc_, c);
                    }
                    if (!maxloc_) maxloc_ = NGRP;
                }
                const int nact = m * (TOPK + 1) * maxloc_;  // bound of the act rows of this part
                k_act_to_q<<<(nact * 8 + 255) / 256, 256, 0, st_>>>(pfact_, nact);
            }
            static const int dtt = env_int("FLASH_MOE_DQT", 2);
            // [qfn-moe-ncu] half2 slot stores + 3 blocks per SM (168 registers; ncu: 16 % occupancy, long-scoreboard and
            // lg-throttle stalls); bit-identical. FLASH_MOE_DN_PK=0: the old kernel (2-byte stores, 254 registers)
            static const bool dpk = env_int("FLASH_MOE_DN_PK", 1);
            // [q4g-dn2] down v2: one block per job, activations staged once (mb 727 -> 655 us, bit-identical);
            // FLASH_MOE_DN2=0 off (default on in the Qwen4 build)
#ifdef QE_Q35
            static const bool dn2 = env_int("FLASH_MOE_DN2", 1) != 0;
#else
            static const bool dn2 = env_int("FLASH_MOE_DN2", 0) != 0;
#endif
#ifdef QE_Q35
            if (L.wf != 0) {  // [q35-nf4] down v2 only (the other W4A8 down kernels have no NF4 / kf / INT6 / INT8-record path)
                static bool said = false;
                if (!said && (dtt == 1 || !dpk || !dn2)) {
                    said = true;
                    fprintf(stderr, "[flash] %s checkpoint: FLASH_MOE_DQT / FLASH_MOE_DN_PK / FLASH_MOE_DN2 ignored (MoE down v2)\n", L.wf == 4 ? "INT6" : L.wf == 5 ? "kf" : "NF4");
                }
                if (L.wf == 4) k_moe_dn_q2<2, 4><<<mj, 256, 0, st_>>>(pfjobs_, njobs_, pfact_, sb);
                else if (L.wf == 5) k_moe_dn_q2<2, 5><<<mj, 256, 0, st_>>>(pfjobs_, njobs_, pfact_, sb);  // [q35-kf]
                else k_moe_dn_q2<2, 1><<<mj, 256, 0, st_>>>(pfjobs_, njobs_, pfact_, sb);
            } else
#endif
            if (format_ == WeightFormat::Int8) {
                if (dtt == 1) k_moe_dn_q_w8<8, 1><<<dim3(H / 16 / 4, mj), 128, 0, st_>>>(pfjobs_, njobs_, pfact_, sb);
                else if (dpk && dn2) k_moe_dn_q2_w8<8, 2><<<mj, 256, 0, st_>>>(pfjobs_, njobs_, pfact_, sb);
                else k_moe_dn_q_w8<8, 2><<<dim3(H / 16 / 8, mj), 128, 0, st_>>>(pfjobs_, njobs_, pfact_, sb);
            } else if (dtt == 1 && dpk) k_moe_dn_q<1><<<dim3(H / 16 / 4, mj), 128, 0, st_>>>(pfjobs_, njobs_, pfact_, sb);
            else if (dtt == 1) k_moe_dn_q<1, false><<<dim3(H / 16 / 4, mj), 128, 0, st_>>>(pfjobs_, njobs_, pfact_, sb);
            else if (dpk && dn2) k_moe_dn_q2<2><<<mj, 256, 0, st_>>>(pfjobs_, njobs_, pfact_, sb);
            else if (dpk) k_moe_dn_q<2, true, 3><<<dim3(H / 16 / 8, mj), 128, 0, st_>>>(pfjobs_, njobs_, pfact_, sb);
            else k_moe_dn_q<2, false><<<dim3(H / 16 / 8, mj), 128, 0, st_>>>(pfjobs_, njobs_, pfact_, sb);
            if (w1) k_moe_sum_w<<<m, H / 8, 0, st_>>>(sb, slcut_, nwin, pfinv_, m * TOPK, L.gmap, part_);
            else k_moe_sum<<<m, H / 8, 0, st_>>>(sb, pfinv_, m * TOPK, L.gmap, part_);
            }
        } else {
#ifdef QE_Q35
            if (L.wf == 1) k_moe_dn_pf<2, 1><<<dim3(H / 16 / 8, mj), 128, 0, st_>>>(pfjobs_, njobs_, pftl_, pfact_, part_, detpart_);
            else if (L.wf == 4) k_moe_dn_pf<2, 4><<<dim3(H / 16 / 8, mj), 128, 0, st_>>>(pfjobs_, njobs_, pftl_, pfact_, part_, detpart_);
            else if (L.wf == 5) k_moe_dn_pf<2, 5><<<dim3(H / 16 / 8, mj), 128, 0, st_>>>(pfjobs_, njobs_, pftl_, pfact_, part_, detpart_);  // [q35-kf]
            else
#endif
            if (format_ == WeightFormat::Int8)
                k_moe_dn_pf_w8<8, 2><<<dim3(H / 16 / 8, mj), 128, 0, st_>>>(pfjobs_, njobs_, pftl_, pfact_, part_, detpart_);
            else k_moe_dn_pf<2><<<dim3(H / 16 / 8, mj), 128, 0, st_>>>(pfjobs_, njobs_, pftl_, pfact_, part_, detpart_);
        }
        KCHK("k_moe_dn_pf");
        if (detpart_) k_fx_to_f<<<256, 256, 0, st_>>>(detpart_, part_, (size_t)m * H);
        if (pf_ && !rdump_.empty() && &L != &mtp_) {  // debug routing dump (eager): this prefill's rows at rd_pos_
            const size_t li = &L - L_.data(), np = rdump_.size() / LAYERS / TOPK;
            if (rd_pos_ + m <= (int)np)
                CUDA_CHECK(cudaMemcpyAsync(rdump_.data() + (li * np + rd_pos_) * TOPK, gsel_, (size_t)m * TOPK * 4,
                                           cudaMemcpyDeviceToHost, st_));
            CUDA_CHECK(cudaStreamSynchronize(st_));
        }
        if (dbgh_) {  // routing and this card's MoE partial of the layer (debug hash)
            const int li = (int)(&L - L_.data());
            const int slot = li >= 0 && li < LAYERS ? li : LAYERS;
            k_dbg_hash<<<64, 256, 0, st_>>>(reinterpret_cast<const unsigned*>(gsel_), (size_t)m * TOPK, dbgh_ + slot * DBGK + 1);
            k_dbg_hash<<<64, 256, 0, st_>>>(reinterpret_cast<const unsigned*>(part_), (size_t)m * H, dbgh_ + slot * DBGK + 2);
        }
        return;
    }
    CHECK(m <= DECM, "flash moe: %d decode rows (the job lists hold %d; more take the gathered path)", m, DECM);  // ([scale-m64] review L4)
    static const int rv = env_int("FLASH_ROUTE", 0);  // 0: v5 if m <= 8, else v4 / route2
    // grouped MoE: from FLASH_MOE_G rows (default 9; 0 off) each job computes only the rows that picked its expert
    static const int gmin = env_int("FLASH_MOE_G", 9);
    const bool grouped = gmin > 0 && m >= gmin && m > 1 && !(L.router8.q && m <= 8 && (rv == 0 || rv == 5)) && rv != 2;
    bool sel_ok = false;  // [disk-tier-r01fix] (review M4) this path wrote gsel_ (k_route2 does not)
    if (L.router8.q && m <= 8 && (rv == 0 || rv == 5)) {  // router v5: GEMV + top-10 + jobs in one kernel
        sel_ok = true;
        k_route_f<<<dim3((RF_TILES + 3) / 4, RF_SPLIT), 512, 0, st_>>>(L.router8.q, L.router8.s, x_, m, rfpart_, rfcnt_, rlog_, gsel_, gw_,
                                                     gsh_, L.stats, L.gmap, L.groups, ctab(L), L.ndev, jobs_, jw_, njobs_,
                                                     coldcnt_);
        KCHK("k_route_f");
    } else {
    int RS = 4;  // router K split (33 row tiles alone would leave most SMs idle)
    // [qfn-bdec-rks] batched steps of FLASH_KS_MIN_ROWS (17)..32 rows: the router's K over FLASH_ROUTER_KS blocks per tile
    // (its 33 tiles alone use 33 SMs, compute-bound at 32 rows); k_topk_rows sums the slices (another fp32 sum order; KL
    // measured); 1: one block per tile. Off in the batch-invariant mode (FLASH_ATTN_CHUNK=1 / fixed-point MoE sums: a
    // row's logits must not depend on the step's row count, review M1) and on the single-sequence path (review L1)
    static const int rks = std::clamp(env_int("FLASH_ROUTER_KS", 2), 1, 4);
    static const int ksmin = env_int("FLASH_KS_MIN_ROWS", 17);  // (16-row steps: measured level / slower, n=4 16.70 -> 16.81 ms)
    if (L.router8.q && rks > 1 && !dn_fx_ && in_batch_ && bnseg_ >= 2 && m >= std::max(9, ksmin) && m <= DECM && (rv == 4 || (rv != 2 && m > 1))) {
        gemv_w8_ks(L.router8, x_, H, rlog_, RROWS, m, st_, rks, (size_t)MAXM * RROWS);
        RS = rks;
    } else if (L.router8.q) { gemv_w8(L.router8, x_, H, rlog_, RROWS, m, st_); RS = 1; }
    else gemv_w16(L.router, x_, H, rlog_, RROWS, m, st_, RS, (size_t)MAXM * RROWS);
    if (RS == 1) nfs(rlog_, (size_t)m * RROWS, 0, 8);  // [i73-sm120] FLASH_NF_SITES
    if (rv == 4 || (rv != 2 && m > 1)) {  // FLASH_ROUTE=1: the previous default (v4, route2 for m = 1)  // per-row top-10 blocks + one job-building block
        k_topk_rows<<<m, NE, 0, st_>>>(rlog_, RS, gsel_, gw_, gsh_, L.stats);
        KCHK("k_topk_rows");
        sel_ok = true;
        // [qfn-bdec4-jobs] grouped rows: the job list built on FLASH_JOBS_NB blocks (each its slice of the experts; the same
        // list, bit-identical); 1: the one-block k_jobs
        static const int jnb = std::max(1, std::min(32, env_int("FLASH_JOBS_NB", 16)));
        if (grouped && jnb > 1)
            k_jobs_p<<<jnb, NE, 0, st_>>>(m, L.gmap, L.groups, ctab(L), L.ndev, gsel_, gw_, gsh_, jobs_, jw_, njobs_, coldcnt_, jrow_);
        else
            k_jobs<<<1, NE, 0, st_>>>(m, L.gmap, L.groups, ctab(L), L.ndev, gsel_, gw_, gsh_, jobs_, jw_, njobs_, coldcnt_,
                                      grouped ? jrow_ : nullptr);
        KCHK("k_jobs");
    } else {
        k_route2<<<1, NE, 0, st_>>>(rlog_, m, L.gmap, L.groups, jobs_, jw_, njobs_, RS, L.stats, ctab(L), L.ndev, coldcnt_);
    }
    }
    ledp("router");  // [r3-ledger]
    if (rt_ring_ && m <= kRtRows && sel_ok) rtrace(L, m);  // [disk-tier-r1]
    epf_begin(L, m);  // [qfn2-pf-p1]
    struct EpfEnd { Worker* w; Layer* l; ~EpfEnd() { w->epf_end(*l); } } epf_end_guard{this, &L};
    if (dt_) {
        dt_hint(L, m);  // [disk-tier-r4] the next layer's likely absent experts: their reads start now (no wait)
        dt_gate(L, jobs_, (int)sizeof(MoeJob), false, m);  // [disk-tier-r3] absent cold groups read before the MoE
    }
    // grid over the worst-case job count of this card (blocks past *njobs exit)
    const int maxj = std::min(maxjob_, NGRP * (m * TOPK + 1));  // blocks past *njobs exit
    static const bool jobchk_d = env_int("FLASH_JOBCHK", 0);
    if (jobchk_d) { if (!jobchk_) { CUDA_CHECK(cudaHostAlloc((void**)&jobchk_, 32, cudaHostAllocMapped)); memset(jobchk_, 0, 32); }
                    k_jobchk<<<1, 1, 0, st_>>>(njobs_, maxj, maxjob_, 2, m, jobchk_); }
    // Hybrid AVX2 CPU cold-expert decode lane: split uncached host cold groups before GPU MoE launches
    if (cpu_lane_ && !pf_ && m <= DECM && &L != &mtp_ && !dt_ && !dn_fx_ && format_ == WeightFormat::Int8 && jobs_tmp_ && cpu_seq_d_) {
        const int li = (int)(&L - L_.data());
        if (li >= 0 && li < LAYERS) {
            const int par = li & (kCpuLaneSlots - 1);
            const uintptr_t hdev_lo = L.ncold > 0 && L.hgroups ? reinterpret_cast<uintptr_t>(L.hgroups) : 0;
            const uintptr_t hdev_hi = hdev_lo ? hdev_lo + (size_t)L.ncold * GRP_BYTES8 : 0;
            const uintptr_t hhost_lo = L.ncold > 0 && L.hgroups_h ? reinterpret_cast<uintptr_t>(L.hgroups_h) : 0;
            const QfnCpuConfig& ccfg = cpu_lane_->config();
            const int pct = grouped ? ccfg.pct_batch : cpu_pct_single_;
            const int min_cold = grouped ? ccfg.min_cold : cpu_min_cold_;
            const int max_cpu = grouped ? 0 : cpu_max_single_;
            const bool m1_first = cpu_m1_first_on();
            QfnCpuSlot* sl_dev = &cpu_lane_->mailbox_dev()->slots[par];
            if (grouped) {
                k_cpu_split<true><<<1, 256, 0, st_>>>(jobs_, jw_, jrow_, njobs_, jobs_tmp_, jw_tmp_, jrow_tmp_,
                                                      x_, m, p_.rank, hdev_lo, hdev_hi, hhost_lo, pct, min_cold, max_cpu,
                                                      sl_dev, cpu_seq_d_, m1_first);
            } else {
                k_cpu_split<false><<<1, 256, 0, st_>>>(jobs_, jw_, jrow_, njobs_, jobs_tmp_, jw_tmp_, jrow_tmp_,
                                                       x_, m, p_.rank, hdev_lo, hdev_hi, hhost_lo, pct, min_cold, max_cpu,
                                                       sl_dev, cpu_seq_d_, m1_first);
            }
            KCHK("k_cpu_split");
            cpu_lane_pend_ = true;
            cpu_lane_par_ = par;
            cpu_lane_m_ = m;
        }
    }
#ifdef QE_Q35
    // [q35-nf4] NF4 routed experts + INT8 shared-expert records (WF 1 kernels); [q35-int6] INT6 groups (WF 4); [q35-kf] kf (WF 5)
    if (L.wf != 0 && jobchk_d) k_jobtail<<<1, 1, 0, st_>>>(jobs_, njobs_, m, L.wf, jobchk_);  // [q35-kf-rev L1]
    auto moe_wf = [&]<int WF>() {
        if (grouped) {
            static const int gy1 = env_int("FLASH_MOE_GY", 320);
            k_moe_gu_g<WF><<<dim3(2 * GRP / 16, std::min(maxj, gy1 > 0 ? gy1 : maxj)), 128, 0, st_>>>(jobs_, njobs_, jrow_, jw_, xh_, acth_);
            KCHK("k_moe_gu_g");
            if (dn_fx_) k_moe_dn_g<true, WF><<<H / 16, 256, 0, st_>>>(jobs_, njobs_, jrow_, acth_, part_, m);
            else k_moe_dn_g<false, WF><<<H / 16, 256, 0, st_>>>(jobs_, njobs_, jrow_, acth_, part_, m);
            KCHK("k_moe_dn_g");
            return;
        }
        const int nt = (m + 7) / 8;
        if (nt == 1) k_moe_gu<1, WF><<<dim3(2 * GRP / 16, maxj), 128, 0, st_>>>(jobs_, njobs_, jw_, xh_, acth_, m);
        else if (nt == 2) k_moe_gu<2, WF><<<dim3(2 * GRP / 16, maxj), 128, 0, st_>>>(jobs_, njobs_, jw_, xh_, acth_, m);
        else if (nt == 3) k_moe_gu<3, WF><<<dim3(2 * GRP / 16, maxj), 128, 0, st_>>>(jobs_, njobs_, jw_, xh_, acth_, m);
        else k_moe_gu<4, WF><<<dim3(2 * GRP / 16, maxj), 128, 0, st_>>>(jobs_, njobs_, jw_, xh_, acth_, m);
        KCHK("k_moe_gu");
        if (dn_fx_) {
            if (nt == 1) k_moe_dn<1, true, false, WF><<<H / 16, 256, 0, st_>>>(jobs_, njobs_, acth_, part_, m);
            else if (nt == 2) k_moe_dn<2, true, false, WF><<<H / 16, 256, 0, st_>>>(jobs_, njobs_, acth_, part_, m);
            else if (nt == 3) k_moe_dn<3, true, false, WF><<<H / 16, 256, 0, st_>>>(jobs_, njobs_, acth_, part_, m);
            else k_moe_dn<4, true, false, WF><<<H / 16, 256, 0, st_>>>(jobs_, njobs_, acth_, part_, m);
        } else {
            if (nt == 1) k_moe_dn<1, false, false, WF><<<H / 16, 256, 0, st_>>>(jobs_, njobs_, acth_, part_, m);
            else if (nt == 2) k_moe_dn<2, false, false, WF><<<H / 16, 256, 0, st_>>>(jobs_, njobs_, acth_, part_, m);
            else if (nt == 3) k_moe_dn<3, false, false, WF><<<H / 16, 256, 0, st_>>>(jobs_, njobs_, acth_, part_, m);
            else k_moe_dn<4, false, false, WF><<<H / 16, 256, 0, st_>>>(jobs_, njobs_, acth_, part_, m);
        }
        KCHK("k_moe_dn");
    };
    if (L.wf == 1) { moe_wf.template operator()<1>(); return; }
    if (L.wf == 4) { moe_wf.template operator()<4>(); return; }
    if (L.wf == 5) { moe_wf.template operator()<5>(); return; }
#endif
    if (grouped) {
        static const int gy = env_int("FLASH_MOE_GY", 320);  // job blocks (loop past it)
        if (format_ == WeightFormat::Int8)
            k_moe_gu_g_w8<8><<<dim3(2 * GRP / 16, std::min(maxj, gy > 0 ? gy : maxj)), 128, 0, st_>>>(jobs_, njobs_, jrow_, jw_, xh_, acth_);
        else
            k_moe_gu_g<<<dim3(2 * GRP / 16, std::min(maxj, gy > 0 ? gy : maxj)), 128, 0, st_>>>(jobs_, njobs_, jrow_, jw_, xh_, acth_);
        KCHK("k_moe_gu_g");
        if (format_ == WeightFormat::Int8) {
            if (dn_fx_) k_moe_dn_g_w8<8, true><<<H / 16, 256, 0, st_>>>(jobs_, njobs_, jrow_, acth_, part_, m);
            else k_moe_dn_g_w8<8, false><<<H / 16, 256, 0, st_>>>(jobs_, njobs_, jrow_, acth_, part_, m);
        } else {
            if (dn_fx_) k_moe_dn_g<true><<<H / 16, 256, 0, st_>>>(jobs_, njobs_, jrow_, acth_, part_, m);
            else k_moe_dn_g<false><<<H / 16, 256, 0, st_>>>(jobs_, njobs_, jrow_, acth_, part_, m);
        }
        KCHK("k_moe_dn_g");
        return;
    }
    if (format_ == WeightFormat::Int8) {
        const int nt = (m + 7) / 8;
        if (nt == 1) k_moe_gu_w8<8, 1><<<dim3(2 * GRP / 16, maxj), 128, 0, st_>>>(jobs_, njobs_, jw_, xh_, acth_, m);
        else if (nt == 2) k_moe_gu_w8<8, 2><<<dim3(2 * GRP / 16, maxj), 128, 0, st_>>>(jobs_, njobs_, jw_, xh_, acth_, m);
        else if (nt == 3) k_moe_gu_w8<8, 3><<<dim3(2 * GRP / 16, maxj), 128, 0, st_>>>(jobs_, njobs_, jw_, xh_, acth_, m);
        else k_moe_gu_w8<8, 4><<<dim3(2 * GRP / 16, maxj), 128, 0, st_>>>(jobs_, njobs_, jw_, xh_, acth_, m);
    } else {
        NT_LAUNCH(m, k_moe_gu, dim3(2 * GRP / 16, maxj), 128, jobs_, njobs_, jw_, xh_, acth_, m);
    }
    KCHK("k_moe_gu");
    if (dn_fx_) {  // full batch invariance (FLASH_ATTN_CHUNK=1): fixed-point sums
        const int nt = (m + 7) / 8;
        if (format_ == WeightFormat::Int8) {
            if (nt == 1) k_moe_dn_w8<8, 1, true><<<H / 16, 256, 0, st_>>>(jobs_, njobs_, acth_, part_, m);
            else if (nt == 2) k_moe_dn_w8<8, 2, true><<<H / 16, 256, 0, st_>>>(jobs_, njobs_, acth_, part_, m);
            else if (nt == 3) k_moe_dn_w8<8, 3, true><<<H / 16, 256, 0, st_>>>(jobs_, njobs_, acth_, part_, m);
            else k_moe_dn_w8<8, 4, true><<<H / 16, 256, 0, st_>>>(jobs_, njobs_, acth_, part_, m);
        } else {
            if (nt == 1) k_moe_dn<1, true><<<H / 16, 256, 0, st_>>>(jobs_, njobs_, acth_, part_, m);
            else if (nt == 2) k_moe_dn<2, true><<<H / 16, 256, 0, st_>>>(jobs_, njobs_, acth_, part_, m);
            else if (nt == 3) k_moe_dn<3, true><<<H / 16, 256, 0, st_>>>(jobs_, njobs_, acth_, part_, m);
            else k_moe_dn<4, true><<<H / 16, 256, 0, st_>>>(jobs_, njobs_, acth_, part_, m);
        }
    } else if (format_ == WeightFormat::Int8) {
        const int nt = (m + 7) / 8;
        if (nt == 1) k_moe_dn_w8<8, 1><<<H / 16, 256, 0, st_>>>(jobs_, njobs_, acth_, part_, m);
        else if (nt == 2) k_moe_dn_w8<8, 2><<<H / 16, 256, 0, st_>>>(jobs_, njobs_, acth_, part_, m);
        else if (nt == 3) k_moe_dn_w8<8, 3><<<H / 16, 256, 0, st_>>>(jobs_, njobs_, acth_, part_, m);
        else k_moe_dn_w8<8, 4><<<H / 16, 256, 0, st_>>>(jobs_, njobs_, acth_, part_, m);
    } else
    NT_LAUNCH(m, k_moe_dn, H / 16, 256, jobs_, njobs_, acth_, part_, m);
    KCHK("k_moe_dn");
}

void Worker::ple(Layer& L, int pos, int m, const bf16* rows) {
    (void)pos; (void)rows;  // rows: staged into pler_ by body()
    flush_y(m);
    float* key = gates_;
    float* val = proj_;
    if (L.ple_key8.q) {  // W8A16 or [q35-nf4] INT8 key / value
        if (pf_) {
            rows8(L.ple_key8, pler_, H, key, RW, m, st_);
            rows8(L.ple_val8, pler_, H, val, H, m, st_);
        } else {
            gemv_w8(L.ple_key8, pler_, H, key, RW, m, st_);
            gemv_w8(L.ple_val8, pler_, H, val, H, m, st_);
        }
    } else
    if (pf_) {
        gemm_w4(L.ple_key, pler_, H, key, RW, m, st_);
        gemm_w4(L.ple_val, pler_, H, val, H, m, st_);
    } else {
        xh_pack(pler_, H, H, m, pleh_, H, st_);
        gemv_w4h(L.ple_key, pleh_, H, key, RW, m, st_);
        gemv_w4h(L.ple_val, pleh_, H, val, H, m, st_);
    }
    if (!pf_) { nfs(key, (size_t)m * RW, 0, 1); nfs(val, (size_t)m * H, 0, 2); }  // [i73-sm120]
    float* gv = proj2_;              // [m][10240]
    float* gvn = (float*)hn_;        // hn_ is [MAXM][10240] bf16 = half the bytes: use yd_ instead
    gvn = yd_;
    k_ple_gate<<<dim3(HC, m), 256, 0, st_>>>(key, val, R_, L.ple_nk, L.ple_nq, L.ple_nc, gv, gvn);
    KCHK("k_ple_gate");
    k_ple_conv<<<RW / 256, 256, 0, st_>>>(gv, gvn, L.ple_conv, L.ple_hist, L.ple_pend, posd_ + 1, R_, m, pf_);
    KCHK("k_ple_conv");
}

