// Flash-Next / Qwen4 engine: batched prefill: staging, row exchanges, batched trunks. Lines 9785-11279 of flash.cu before the R5 split.
// Holds: batch_sel, set_dpath, free_dhost, set_agpeer, alloc_staging, xchg_outbox / xchg_send, hc_rows, row_ag, pf_units, k_pf_bump, trunk_batch_sp, trunk_batch, pf1r_*, hc_read_pf1, trunk_batch_1r.
// A piece of engine.cu, included there inside namespace flash (after step.cuh); not a standalone file.
// ---------------------------------------------------------------- batched prefill
unsigned Worker::batch_sel(int pos, int n) {
    unsigned sel = 0;
    const int nch = (n + PFM - 1) / PFM;
    for (int c = 0; c < nch; c++) {
        const int pc = pos + c * PFM, mc = std::min(PFM, n - c * PFM);
        if (pc + mc > IDX_BUDGET + IDX_R - 1) sel |= 1u << c;
        cposh_[2 * c] = pc;
        cposh_[2 * c + 1] = c == 0 ? prev_m_ : 0;
    }
    return sel;
}

// layer by layer over n rows (positions cposd_): per layer the mixer half chunk by chunk (its buffers hold PFM rows;
// the chunk's residual rows are a view into R), then the MoE half over all n rows; R holds the n residual rows
void Worker::set_dpath(int single, int batched, int xh) {
    CUDA_CHECK(cudaSetDevice(dev_));
    drop_graphs(nullptr, 1.0);
    dpath_[0] = single, dpath_[1] = batched;
    comm_.dxfer = single;
    dhx_ = dhs_ && (xh < 0 ? single == kXferHost && batched == kXferHost : xh != 0);  // (one QSA flag set per run)
}
// Precondition: every rank idle (callers drain first: qe_reset / the path switch after e->drain()). cudaFree synchronizes
// the whole device, so a side-stream kernel spinning on a peer's flag would stall it (decode_host_path review L5).
// No Worker frees device memory at qe_destroy (released at process exit), so these slots are not freed on a host pick
// either (review L4: one engine per process)
void Worker::free_dhost() {
    CUDA_CHECK(cudaSetDevice(dev_));
    CUDA_CHECK(cudaStreamSynchronize(st_));
    for (void* q : {(void*)xrecvH_, (void*)xqrecvH_, (void*)xirecvH_, (void*)xflagsH_, (void*)xqflagsH_, (void*)xiflagsH_})
        comm_host_free(q);
    xrecvH_ = xqrecvH_ = xirecvH_ = nullptr;
    xflagsH_ = xqflagsH_ = xiflagsH_ = nullptr;
    for (void* q : {(void*)xrecvdH_, (void*)xqrecvdH_, (void*)xflagdH_, (void*)xqflagdH_, (void*)xiflagdH_, (void*)xpcntH_})
        if (q) CUDA_CHECK(cudaFree(q));
    xrecvdH_ = xqrecvdH_ = nullptr;
    xflagdH_ = xqflagdH_ = xiflagdH_ = xpcntH_ = nullptr;
    dhs_ = dhx_ = false;
    dpath_[0] = dpath_[1] = kXferP2P;
    comm_.dxfer = kXferP2P;
    comm_.dhost = false;
    drop_graphs(nullptr, 1.0);  // (every rank drops its graphs before the scrub goes: a graph holds the scrub barrier)
    comm_unbind_ll_scrub(ctr_);
}

void Worker::set_agpeer(int g, const Worker* w) {
    agdst_[0][g] = (char*)w->pfb_.x;
    agdst_[1][g] = (char*)w->pfb_.xh;
    agdst_[2][g] = (char*)w->pfb_.R;
    agpf_[g] = w->agflags_;
    hag_p_[g] = w->hag_h_;  // staged transfers (host staging: null otherwise)
    hagf_p_[g] = w->hagf_;
    hx_p_[g] = w->hx_;
    hxf_p_[g] = w->hxf_;
    xprH_[g] = w->xrecvH_, xpfH_[g] = w->xflagsH_;  // decode exchanges through host memory (null otherwise)
    xqprH_[g] = w->xqrecvH_, xqpfH_[g] = w->xqflagsH_;
    xiprH_[g] = w->xirecvH_, xipfH_[g] = w->xiflagsH_;
}

// Staged prefill transfers (comm_select_path picked the copy engine or host staging): the device outboxes of the QSA
// exchanges (q and partials separately: a receiver may still be copying the q rows when the partials are written), the
// dummy flags and the host-mapped flag words the peers write (both paths); for host staging the pinned staging rows
// (this card's NUMA node: its own D2H copies stay local)
void Worker::alloc_staging() {
    if (comm_.xfer == kXferP2P || p_.ngpu < 2) return;
    if (p_.rank == 0) {
        const char* ml = env_str("CUDA_MODULE_LOADING");
        fprintf(stderr, "[flash] staged transfers: CUDA module loading %s%s\n", ml ? ml : "(driver default)",
                ml && strcmp(ml, "EAGER") ? " (not EAGER: the first-launch deadlock guard is off)" : "");
    }
    xout_ = (float*)dalloc((size_t)p_.ngpu * XROWS * xper(p_) * 4);
    xoutc_ = (float*)dalloc((size_t)2 * p_.ngpu * XROWS * xper(p_) * 4);  // [parity]: pipelined partials (CE side copies)
    xdummy_ = (unsigned*)dalloc(kXchgRanks * 4);  // [sender]
    if (comm_.xfer == kXferCE) {  // the sequence-number words the copy engine copies into the peers' flags
        xouti_ = (float*)dalloc((size_t)p_.ngpu * XROWS * xper(p_) * 4);
        agw_ = (unsigned*)dalloc(4 * 4);
    }
    // the pipelined partials (CE, and host staging unless FLASH_QSA_PIPE_HOST=0): the side stream of their copies and
    // their precomputed flag values
    if (comm_.xfer == kXferCE || env_int("FLASH_QSA_PIPE_HOST", 1)) {
        xsw_ = (unsigned*)dalloc(8 * 4);  // [e 0..2], [4 + parity]: precomputed flags of the pipelined partials
        mkstream(&xcs_, cudaStreamNonBlocking, 0);
        CUDA_CHECK(cudaEventCreateWithFlags(&xcf_, cudaEventDisableTiming));
        for (auto& e : xce_) CUDA_CHECK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
    }
    auto mapped = [&](size_t b) {
        unsigned* h = nullptr;
        CUDA_CHECK(cudaHostAlloc((void**)&h, b, cudaHostAllocMapped | cudaHostAllocPortable));
        memset(h, 0, b);
        unsigned* d = nullptr;
        CUDA_CHECK(cudaHostGetDevicePointer((void**)&d, h, 0));
        return d;  // == h (UVA)
    };
    hagf_ = mapped(2 * 2 * kXchgRanks * 4);
    hxf_ = mapped(3 * kXchgRanks * 4);  // (3 kinds: the indexer exchange's words are hxf_ + 2 * kXchgRanks)
    if (comm_.xfer != kXferHost) return;
#ifdef _WIN32
    // [win] FLASH_XZC bits 2 / 4: the row all-gather's / QSA exchanges' staging rows identity-mapped (cudaHostAlloc
    // mapped + portable: the host pointer is the device pointer on every card), moved by SM loads / stores
    xzc_ag_ = !comm_.p2p && (xzc_bits() & 2);
    xzc_qx_ = !comm_.p2p ? (xzc_bits() >> 2) & 7 : 0;
    auto mapped_rows = [&](size_t b) {
        void* q = nullptr;
        CUDA_CHECK(cudaHostAlloc(&q, b, cudaHostAllocMapped | cudaHostAllocPortable));
        memset(q, 0, b);
        // (ws3_review #5) the peers dereference these rows too: identity-mapped on every card of the group
        for (int g = 0; g < p_.ngpu; g++) {
            CUDA_CHECK(cudaSetDevice(comm_.dev[g]));
            void* d = nullptr;
            CUDA_CHECK(cudaHostGetDevicePointer(&d, q, 0));
            CHECK(d == q, "flash: FLASH_XZC: host-mapped staging rows are not identity-mapped on device %d (%p -> %p); set "
                          "FLASH_XZC=0", comm_.dev[g], q, d);
        }
        CUDA_CHECK(cudaSetDevice(dev_));
        return (char*)q;
    };
    if (p_.rank == 0 && (xzc_ag_ || xzc_qx_ || (!comm_.p2p && comm_.hzc)))
        fprintf(stderr, "[flash] prefill exchanges without the copy engine (FLASH_XZC=%d): HC all-reduce %s, row all-gather %s, "
                        "QSA exchanges (q, partials, indexer keys) %s%s%s (SM loads / stores of host-mapped rows, %d blocks)\n", xzc_bits(),
                comm_.hzc ? "SM" : "copies", xzc_ag_ ? "SM" : "copies",
                xzc_qx_ & 1 ? "SM" : "copies", xzc_qx_ & 2 ? " / SM" : " / copies", xzc_qx_ & 4 ? " / SM" : " / copies", xzc_blocks());
#endif
    auto pinned = [&](size_t b) {
        constexpr size_t PG = (size_t)2 << 20;
        const size_t cap = (b + PG - 1) / PG * PG;
        void* q = nullptr;
        CHECK(posix_memalign(&q, PG, cap) == 0 && q, "staging: out of host memory");
        qfn_numa_place(q, cap, {gpu_numa_node(dev_)});
        memset(q, 0, cap);
        CUDA_CHECK(cudaHostRegister(q, cap, cudaHostRegisterPortable));
        return (char*)q;
    };
    const size_t agb = (size_t)2 * AG_CAP * (H * 2 + H * 2 + RW * 4);  // [2 channels]
    const size_t hxb = (size_t)3 * XSLOT * p_.ngpu * XROWS * xper(p_) * 4;
#ifdef _WIN32
    hag_h_ = xzc_ag_ ? mapped_rows(agb) : pinned(agb);
    hx_ = (float*)(xzc_qx_ ? mapped_rows(hxb) : pinned(hxb));
#else
    hag_h_ = pinned(agb);
    hx_ = (float*)pinned(hxb);
#endif
    hstage_b_ = agb + hxb;
}

// The send kernel's view of a staged exchange: receive buffer g -> outbox region g (the kernel adds the slot offset of
// (parity, rank), subtracted here), flags -> dummy words
Xchg Worker::xchg_outbox(int e, const Xchg& x, int par, size_t per) const {
    Xchg o = x;
    const ptrdiff_t slot = (ptrdiff_t)((size_t)par * p_.ngpu + p_.rank) * XROWS * per;
    float* const ob = e == 0 ? xout_ : e == 1 ? xoutc_ + (size_t)par * p_.ngpu * XROWS * xper(p_) : xouti_;
    for (int g = 0; g < kXchgRanks; g++) {
        o.recv[g] = (float*)((uintptr_t)(ob + (size_t)g * XROWS * xper(p_)) - (uintptr_t)(slot * 4));
        o.flags[g] = xdummy_;
    }
    return o;
}

// after the send kernel of a staged exchange e (0: q, 1: partials): every card PULLS its rows (rowb bytes each) from
// the peers' copies into its own receive slot (parity par), after their flags, then raises its own flag words for the
// consumer. CE: straight from the peers' device outboxes (peer copies issued by the receiver). Host: the sender first
// copies its outbox into its pinned rows (D2H), the receiver copies them in (H2D).
// The receiver copies: a push (the sender's copy into the peer's slot, then its flag by an SM store) has no ordering
// between the copy engine's writes landing in the peer's memory and the flag store; the receiver's own copy is
// complete on its stream before the consumer kernel starts.
void Worker::xchg_send(int e, Xchg& x, int par, int mr, size_t rowb, size_t per, cudaStream_t sx, const unsigned* flagw) {
    const int R = p_.rank, ng = p_.ngpu;
    cudaStream_t const st = sx ? sx : st_;
    const size_t bytes = (size_t)mr * rowb;
    float* const ob = e == 0 ? xout_ : e == 1 ? xoutc_ + (size_t)par * ng * XROWS * xper(p_) : xouti_;
    if (comm_.xfer == kXferCE) {
        // copy engine: push the outbox regions into the peers' receive slots, then the exchange's sequence number into
        // their flag words by copies of the same stream (the flag lands after the rows: an SM flag store after a pushed
        // copy had no ordering with it)
        for (int g = 0; g < ng; g++)
            if (g != R)
                CUDA_CHECK(cudaMemcpyAsync(x.recv[g] + ((size_t)par * ng + R) * XROWS * per, ob + (size_t)g * XROWS * xper(p_), bytes,
                                           cudaMemcpyDeviceToDevice, st));
        comm_link_emul(comm_, R, bytes * (ng - 1), st, 2 + e);
        if (!flagw) k_seq_word<<<1, 1, 0, st>>>(xsw_ + e, x.seq);
        const unsigned* const fw = flagw ? flagw : xsw_ + e;
        for (int g = 0; g < ng; g++)
            if (g != R) CUDA_CHECK(cudaMemcpyAsync(x.flags[g] + R, fw, 4, cudaMemcpyDeviceToDevice, st));
        KCHK("xchg ce");
        return;
    }
    // host staging: D2H of the outbox into this card's pinned rows, flags (host words), wait for the peers', H2D of the
    // peers' rows for this card (the receiver pulls), then the local flag words the consumer waits for
    // (per kind and slot: before, q had one region and the partials and the indexer keys shared one, so a sender could
    // rewrite rows a slow peer was still copying: the indexer keys of chunk c by the partials of chunk c, 3 cards
    // without P2P, the 32K token flips of v6 / v7)
    const size_t hreg = ((size_t)e * XSLOT + par) * ng * XROWS * xper(p_);
    float* const hb = hx_ + hreg;
#ifdef _WIN32
    // [win] FLASH_XZC bit 4: the rows by SM stores / loads of the host-mapped staging rows (the copies otherwise wait in
    // the card's one WDDM copy queue, and a copy behind this stream's spin below held every later copy of the card)
    const bool zc = (xzc_qx_ >> e) & 1;
    if (zc) {
        ZcBatch zb(st);
        for (int g = 0; g < ng; g++)
            if (g != R) zb.add(hb + (size_t)g * XROWS * xper(p_), ob + (size_t)g * XROWS * xper(p_), bytes);
        zb.go();
    } else
#endif
    for (int g = 0; g < ng; g++)
        if (g != R)
            CUDA_CHECK(cudaMemcpyAsync(hb + (size_t)g * XROWS * xper(p_), ob + (size_t)g * XROWS * xper(p_), bytes, cudaMemcpyDeviceToHost, st));
    FlagP fp;
    for (int g = 0; g < kMaxTp; g++) fp.f[g] = hxf_p_[g] ? hxf_p_[g] + e * kXchgRanks : nullptr;
    // (flagw: the pipelined partials on the side stream; the counter may move meanwhile (the pending chunk's combine),
    // so the value was computed on the compute stream before the copies were forked)
    const unsigned* const sv = flagw ? flagw : x.seq;
    const int sa = flagw ? 0 : 1;
    k_xs_flag<<<1, 32, 0, st>>>(fp, sv, R, ng, sa);
    k_xs_wait<<<1, 32, 0, st>>>(hxf_ + e * kXchgRanks, sv, R, ng, sa);
    if (!comm_.p2p) {  // never host -> host: such copy nodes in the prefill graphs ended in launch failures (v5, 3 cards
                       // without P2P, 32K / 90K): the staged slots must be device memory
        cudaPointerAttributes pa{};
        const bool dev = cudaPointerGetAttributes(&pa, x.recv[R]) == cudaSuccess && pa.type == cudaMemoryTypeDevice;
        (void)cudaGetLastError();
        CHECK(dev, "flash: staged exchange %d without peer access into host memory (receive slot %p): device slots required", e, (void*)x.recv[R]);
    }
#ifdef _WIN32  // (ZcBatch exists only there)
    if (zc) {
        ZcBatch zb(st);
        for (int g = 0; g < ng; g++)
            if (g != R) zb.add(x.recv[R] + ((size_t)par * ng + g) * XROWS * per, hx_p_[g] + hreg + (size_t)R * XROWS * xper(p_), bytes);
        zb.go();
    } else
#endif
    for (int g = 0; g < ng; g++)
        if (g != R) {
            const float* src = hx_p_[g] + hreg + (size_t)R * XROWS * xper(p_);
            // (cudaMemcpyDefault: without peer access the receive slots are host-mapped memory the peers' direct sends
            // reach, so this copy may land in host memory)
            CUDA_CHECK(cudaMemcpyAsync(x.recv[R] + ((size_t)par * ng + g) * XROWS * per, src, bytes, comm_.p2p ? cudaMemcpyHostToDevice : cudaMemcpyDefault, st));
        }
    k_xs_local<<<1, 32, 0, st>>>(x.flags[R], sv, R, ng, sa);
    KCHK("xchg host");
}

// HC read (down, mid, up) of m rows at explicit pointers on stream s (the prefill v2 kernels, own scratch)
void Worker::hc_rows(const HcW& w, float* R, float* inj, bf16* x, __half* xh, int m, cudaStream_t s) {
    if (m <= 0) return;
    const int set = s == st_ ? 1 : 0;  // scratch set of the stream (the comm stream's and st_'s run concurrently)
    float* const sp_hu = sp_hu_ + (size_t)set * AG_CAP * HC * HCD_ROWS;
    float* const sp_hss = sp_hss_ + (size_t)set * AG_CAP * HC;
    __half* const sp_hh = sp_hh_ + (size_t)set * AG_CAP * LOWRANK;
    float* const sp_rinv = sp_rinv_ + (size_t)set * AG_CAP * HC;
    unsigned long long* const sp_det = sp_det_ ? sp_det_ + (size_t)set * AG_CAP * (HC * HCD_ROWS + HC) : nullptr;
    if (sp_det) {
        unsigned long long* fu = sp_det;
        unsigned long long* fs = sp_det + (size_t)m * HC * HCD_ROWS;
        hcd_pf2(w, R, sp_hu, m, sp_hss, fu, fs, s);
        k_fx_to_f<<<256, 256, 0, s>>>(fu, sp_hu, (size_t)m * HC * HCD_ROWS);
        k_fx_to_f<<<64, 256, 0, s>>>(fs, sp_hss, (size_t)m * HC);
    } else {
        CUDA_CHECK(cudaMemsetAsync(sp_hu, 0, (size_t)m * HC * HCD_ROWS * 4, s));
        CUDA_CHECK(cudaMemsetAsync(sp_hss, 0, (size_t)m * HC * 4, s));
        hcd_pf2(w, R, sp_hu, m, sp_hss, nullptr, nullptr, s);
    }
    k_hc_mid_pf<<<m, 352, 0, s>>>(sp_hu, sp_hss, sp_hh, sp_rinv, inj);
    hcu_rows(w, sp_hh, sp_rinv, R, x, xh, m, s);
    KCHK("hc_rows");
}

// own rows [r0, r1) of x (bit 0), xh (bit 1), R (bit 2) to every card, then wait for the peers' rows (channel ch)
void Worker::row_ag(unsigned amask, int r0, int r1, cudaStream_t s, int ch, const int* rr, int rowb0) {
    RowAg a;
    for (int k = 0; k < 3; k++)
        for (int g = 0; g < kMaxTp; g++) a.dst[k][g] = agdst_[k][g];
    a.rowb[0] = rowb0 ? rowb0 : H * 2;  // (rowb0: the x arrays as compact rows of that size, agq_on_)
    a.rowb[1] = H * 2;
    a.rowb[2] = RW * 4;
    for (int g = 0; g < kMaxTp; g++) a.flags[g] = agpf_[g] ? agpf_[g] + ch * kXchgRanks : nullptr;
    for (int g = 0; g < kMaxTp; g++) a.acks[g] = agpf_[g] ? agpf_[g] + 2 * kXchgRanks + ch * kXchgRanks : nullptr;
    a.seq = agseq_ + ch;
    a.scnt = agscnt_ + ch * 2 * kXchgRanks;
    a.pm = 0;
    for (int g = 0; g < 2 * kXchgRanks; g++) a.rr[g] = rr && g < 2 * p_.ngpu ? rr[g] : 0;
    const bool ce = comm_.xfer == kXferCE;
    if (comm_.xfer == kXferHost && hag_h_ && hagf_ && rr) {
        // host staging: each card PULLS the peers' rows into its own arrays after their flags, then acknowledges, so the
        // sender keeps its pinned rows until every peer has copied them: own rows -> this card's pinned rows (D2H), flag,
        // wait, the peers' rows -> the local arrays (H2D), ack
        size_t koff[3], o = (size_t)ch * AG_CAP * (H * 2 + H * 2 + RW * 4);  // per channel (the streams run concurrently)
        for (int k = 0; k < 3; k++) koff[k] = o, o += (size_t)AG_CAP * a.rowb[k];
        RowAg ah = a;
        AckP ack;
        for (int g = 0; g < kMaxTp; g++) {
            ah.flags[g] = hagf_p_[g] ? hagf_p_[g] + ch * 2 * kXchgRanks : nullptr;
            ack.w[g] = hagf_p_[g] ? hagf_p_[g] + ch * 2 * kXchgRanks + kXchgRanks : nullptr;
        }
        k_rag_ackwait<<<1, 32, 0, s>>>(hagf_ + ch * 2 * kXchgRanks + kXchgRanks, a.seq, p_.rank, p_.ngpu);
#ifdef _WIN32
        // [win] FLASH_XZC bit 2: own rows into the host-mapped staging rows and the peers' rows out of theirs by SM
        // stores / loads (k_zc_copy), no copy-engine copies; same bytes, same flags and acks
        if (xzc_ag_) {
            ZcBatch put(s);
            for (int k = 0; k < 3; k++)
                if (((amask >> k) & 1) && r1 > r0) {
                    CHECK(r1 - r0 <= AG_CAP, "row_ag: %d rows", r1 - r0);
                    put.add(hag_h_ + koff[k], a.dst[k][p_.rank] + (size_t)r0 * a.rowb[k], (size_t)(r1 - r0) * a.rowb[k]);
                }
            put.go();
            k_row_ag_flag<<<1, 32, 0, s>>>(ah, p_.rank, p_.ngpu);
            k_row_ag_wait<<<1, 32, 0, s>>>(ah, p_.rank, p_.ngpu);
            ZcBatch get(s);
            for (int g = 0; g < p_.ngpu; g++) {
                const int g0 = rr[2 * g], g1 = rr[2 * g + 1];
                if (g == p_.rank || g1 <= g0) continue;
                for (int k = 0; k < 3; k++)
                    if ((amask >> k) & 1)
                        get.add(a.dst[k][p_.rank] + (size_t)g0 * a.rowb[k], hag_p_[g] + koff[k], (size_t)(g1 - g0) * a.rowb[k]);
            }
            get.go();
            k_rag_ack<<<1, 32, 0, s>>>(ack, a.seq, p_.rank, p_.ngpu);
            KCHK("row_ag host zc");
            return;
        }
#endif
        for (int k = 0; k < 3; k++)
            if (((amask >> k) & 1) && r1 > r0) {
                CHECK(r1 - r0 <= AG_CAP, "row_ag: %d rows", r1 - r0);
                CUDA_CHECK(cudaMemcpyAsync(hag_h_ + koff[k], a.dst[k][p_.rank] + (size_t)r0 * a.rowb[k], (size_t)(r1 - r0) * a.rowb[k],
                                           cudaMemcpyDeviceToHost, s));
            }
        k_row_ag_flag<<<1, 32, 0, s>>>(ah, p_.rank, p_.ngpu);
        k_row_ag_wait<<<1, 32, 0, s>>>(ah, p_.rank, p_.ngpu);
        for (int g = 0; g < p_.ngpu; g++) {
            const int g0 = rr[2 * g], g1 = rr[2 * g + 1];
            if (g == p_.rank || g1 <= g0) continue;
            for (int k = 0; k < 3; k++)
                if ((amask >> k) & 1)
                    CUDA_CHECK(cudaMemcpyAsync(a.dst[k][p_.rank] + (size_t)g0 * a.rowb[k], hag_p_[g] + koff[k],
                                               (size_t)(g1 - g0) * a.rowb[k], cudaMemcpyHostToDevice, s));
        }
        k_rag_ack<<<1, 32, 0, s>>>(ack, a.seq, p_.rank, p_.ngpu);
        KCHK("row_ag host");
        return;
    }
    if (ce) {
        // copy engine: own rows pushed into every peer's arrays, then the sequence number into their flag words by copies
        // of the same stream (ordered after the rows)
        for (int k = 0; k < 3; k++) {
            if (!((amask >> k) & 1) || r1 <= r0) continue;
            for (int g = 0; g < p_.ngpu; g++)
                if (g != p_.rank)
                    CUDA_CHECK(cudaMemcpyAsync(a.dst[k][g] + (size_t)r0 * a.rowb[k], a.dst[k][p_.rank] + (size_t)r0 * a.rowb[k],
                                               (size_t)(r1 - r0) * a.rowb[k], cudaMemcpyDeviceToDevice, s));
        }
        size_t eb = 0;
        for (int k = 0; k < 3; k++)
            if (((amask >> k) & 1) && r1 > r0) eb += (size_t)(r1 - r0) * a.rowb[k] * (p_.ngpu - 1);
        comm_link_emul(comm_, p_.rank, eb, s, 1);
        if (agw_) {
            k_seq_word<<<1, 1, 0, s>>>(agw_ + ch, a.seq);
            for (int g = 0; g < p_.ngpu; g++)
                if (g != p_.rank) CUDA_CHECK(cudaMemcpyAsync(a.flags[g] + p_.rank, agw_ + ch, 4, cudaMemcpyDeviceToDevice, s));
        } else {
            k_row_ag_flag<<<1, 32, 0, s>>>(a, p_.rank, p_.ngpu);  // (no staging words: the SM flag)
        }
    } else if (rr && comm_.pullm) {  // P2P loads instead of stores on the pulled pairs (prefill-r4)
        a.pm = comm_.pullm;
        k_row_ag_mix<<<dim3(p_.ngpu - 1, 16), 256, 0, s>>>(a, r0, r1, p_.rank, p_.ngpu, amask);
        k_row_ag_pull<<<dim3(p_.ngpu - 1, 16), 256, 0, s>>>(a, p_.rank, p_.ngpu, amask);
        k_row_ag_fin<<<1, 32, 0, s>>>(a, p_.rank, p_.ngpu);
        KCHK("row_ag pull");
        return;
    } else {
        k_row_ag<<<dim3(p_.ngpu - 1, 16), 256, 0, s>>>(a, r0, r1, p_.rank, p_.ngpu, amask);
    }
    k_row_ag_wait<<<1, 32, 0, s>>>(a, p_.rank, p_.ngpu);
    KCHK("row_ag");
}

// FLASH_PF_SP_MIN: a prompt batch alone takes the sequence-parallel trunk (the one every multi-prompt batch takes) from
// this many rows. Default kPfSpMin (80) with P2P exchanges (3 cards: 96 tokens 39.8 vs 40.9 ms, 200 56.9 vs 64.3; 2 cards
// 200 177.2 vs 182.7), PFM + 1 (the old choice) without (QE_P2P=0: 96 tokens 45.8 vs 40.2 ms) ([qfn-boot-det])
// FLASH_PF_TAIL_MERGE ([qfn-pf-tailchunk], 0 = off), one reading for hcsp_ok, pf_units and pf_units_multi (qfn_tail review L5)
static bool pf_tail_merge() {
    static const bool m = env_int("FLASH_PF_TAIL_MERGE", 1);
    return m;
}
int Worker::pf_sp_min() const {
    static const int e = env_set("FLASH_PF_SP_MIN") ? env_int("FLASH_PF_SP_MIN", kPfSpMin) : -1;
    return e >= 0 ? e : comm_.p2p ? kPfSpMin : PFM + 1;
}
bool Worker::hcsp_ok(int n) const {
    static const bool ov = (env_int("FLASH_AROV", 1)) && !g_kchk;
    static const bool fused = env_int("FLASH_ARHC", 1);
    static const bool dbg_sp = env_int("FLASH_DBGHASH", 0) == 2;  // hashes on the sp path too
    if (!ov || !fused || p_.ngpu < 2 || (dbgh_ && !dbg_sp) || !agpf_[0] || n < pf_sp_min()) return false;
    for (int g = 0; g < p_.ngpu; g++) if (!agpf_[g] || !agdst_[0][g]) return false;
    const bool merge = pf_tail_merge();  // (the collectives run per unit: units are checked below)
    if (!merge)
        for (int off = 0; off < n; off += PFM)
            if (!allreduce_hc_ok(comm_, std::min(PFM, n - off), H)) return false;
    int ub[64], cb[64];
    const int nu = pf_units(n, ub, cb);
    for (int u = 0; u < nu; u++)
        if (!allreduce_hc_ok(comm_, ub[u + 1] - ub[u], H) || ub[u + 1] - ub[u] > AG_CAP * p_.ngpu) return false;
    for (const Layer& L : L_) if (!L.hca.uq || !L.hcm.uq) return false;
    if (mtpb_ && (!mtp_.hca.uq || !mtp_.hcm.uq)) return false;
    return true;
}

// Prefill collective units (prefill-r2): a unit is FLASH_ARU rows of whole mixer chunks (default 2 chunks = 1024 rows;
// 1 chunk when the batch has only 2). One all-reduce (+ HC on own rows + row all-gather) per unit instead of per
// chunk, and the MoE half runs unit by unit, so every collective has a compute item after it that does not need it:
//   mixer u0 | AR(u0) under mixer u1 | AR(u1) under MoE u0 | AR(MoE u0) under MoE u1 | AR(MoE u1) under the next
//   layer's mixer u0 (the 27B's two micro-batches, with the MoE weights read once per unit).
// ub: nu + 1 row bounds, cb: nu + 1 chunk bounds; returns nu
int Worker::pf_units(int n, int* ub, int* cb) const {
    static const int aru = env_int("FLASH_ARU", ARU_MAX);
    const int nch = (n + PFM - 1) / PFM;
    int cpu = std::max(1, std::min(ARU_MAX, aru) / PFM);
    if (nch <= 2) cpu = 1;
    int nu = 0;
    for (int c = 0; c < nch; c += cpu, nu++) {
        cb[nu] = c;
        ub[nu] = c * PFM;
    }
    cb[nu] = nch;
    ub[nu] = n;
    // [qfn-pf-tailchunk] a last unit too small for the fused all-reduce + HC (allreduce_hc_ok: > kMaxGemvW4Tokens and
    // >= 3 rows per card) takes the last chunk of the unit before it (units stay <= ARU_MAX rows), or joins it when
    // that unit has one chunk: one tiny tail chunk (4097 rows: 1) sent the whole batch to the non sequence-parallel
    // trunk (4096 rows 440 ms, 4097 707 ms). A join can pass a user-set FLASH_ARU (e.g. 512: one 544-row unit), never
    // ARU_MAX: a unit has at most 2 chunks. FLASH_PF_TAIL_MERGE=0: off
    const bool merge = pf_tail_merge();
    if (merge && nu >= 2 && (n - ub[nu - 1] <= kMaxGemvW4Tokens || n - ub[nu - 1] < 3 * p_.ngpu)) {
        if (cb[nu - 1] - cb[nu - 2] >= 2) {
            cb[nu - 1]--;
            ub[nu - 1] = cb[nu - 1] * PFM;
        } else {
            nu--;
            cb[nu] = nch;
            ub[nu] = n;
        }
    }
    return nu;
}

// several prompts in one batch: the step counter of every segment's slot (as k_step_bump of the bound one)
__global__ void k_pf_bump(unsigned* __restrict__ stepcs, const int* __restrict__ segs, int nseg) { QE_IDLE_PROBE_SITE;
    if ((int)threadIdx.x < nseg) stepcs[segs[threadIdx.x]] += 1u;
}

void Worker::trunk_batch_sp(int n, unsigned selmask) {
    static const bool trc0 = env_int("FLASH_PF_TRACE", 0);
    auto tp0 = [&](const char* w) {
        if (!trc0) return;
        const cudaError_t e = cudaDeviceSynchronize();
        if (e != cudaSuccess) { fprintf(stderr, "[pftrace] rank %d n %d: fault by %s: %s\n", p_.rank, n, w, cudaGetErrorString(e)); exit(1); }
    };
    tp0("work before trunk_batch_sp");
    // all-reduce blocks of a unit (every collective is overlapped now)
    constexpr int ovb = 16;
    ll_idx_ = 0;
    pfs_use_ = false;
    // the step counter (parity of the pending-row buffers): the bound slot's, or every segment's in its storage
    if (pfm_) k_pf_bump<<<1, 32, 0, st_>>>(stepcs_, segslot_d_, pfm_nseg_);
    else k_step_bump<<<1, 1, 0, st_>>>(stepc_);
    tp0("step bump");
    if (trc0) {
        int mn = 1 << 30, mx = -1;
        for (int i = 0; i < n; i++) { mn = std::min(mn, pfh_tok_[i]); mx = std::max(mx, pfh_tok_[i]); }
        std::vector<int> td(n);
        CUDA_CHECK(cudaMemcpy(td.data(), toks_, (size_t)n * 4, cudaMemcpyDeviceToHost));
        int dmn = 1 << 30, dmx = -1;
        for (int i = 0; i < n; i++) { dmn = std::min(dmn, td[i]); dmx = std::max(dmx, td[i]); }
        fprintf(stderr, "[pftrace] rank %d n %d: host tokens %d..%d, device toks_ %d..%d, R_ %p embed %p\n", p_.rank, n, mn, mx, dmn, dmx,
                (void*)R_, (void*)embed_);
    }
    int* const rbc0 = rbcur_;
    float* const Rb = R_;
    bf16* const plerb = pler_;
    int* const posd0 = posd_;
    float* const partb = part_;
    float* const injb = inj_;
    bf16* const xb = x_;
    __half* const xhb = xh_;
    k_embed<<<n, 256, 0, st_>>>(embed_, toks_, Rb);
    KCHK("k_embed");
    tp0("k_embed");
    int ub[64], cb[64];
    const int nu = pfm_ ? pf_units_multi(pf_co_, ub, cb) : pf_units(n, ub, cb);
    CHECK(nu <= (int)evd_.size(), "prefill units %d", nu);
    // MoE parts: whole units of FLASH_MOE_U rows at most (default: one unit; a larger part reads the expert weights
    // once for more rows, its collectives still go unit by unit), at least 2 parts when there are 2 units
    // (big batches, n > pfbn_base_: 2048-row parts, prefill-r3)
    static const int moeu_e = env_int("FLASH_MOE_U", -1);
    const int moeu = moeu_e >= 0 ? moeu_e : (n > pfbn_base_ ? 2048 : 0);
    int mb[65], nmp = 0;
    for (int u = 0; u < nu;) {
        mb[nmp++] = u;
        int v = u + 1;
        while (v < nu && moeu > 0 && ub[v + 1] - ub[u] <= moeu && (nmp > 1 || v + 1 < nu)) v++;
        u = v;
    }
    mb[nmp] = nu;
    // a layer whose MoE reads many host-backed groups zero-copy (not staged: a batch below FLASH_PF_STAGE_MIN, or past
    // the ring's capacity, e.g. 2 cards with ~15 GB host-backed) runs its MoE over the whole batch: every part would
    // read them over PCIe again (2 cards 26K: 9.8 -> 10.5 s with 2 parts)
    static const double zc_mb = env_double("FLASH_MOE_ZC_MB", 8.0);
    const int mb1[2] = {0, nu};
    auto parts_of = [&](const Layer& L, const int*& pb) {
        const int zc = pfs_use_ && &L != &mtp_ ? std::max(0, L.ncold - pfs_capn()) : L.ncold;  // (MTP: never staged)
        // only when the whole batch's slots fit the ordered slot path ([qfn-boot-det]: 3 cards 1,900 rows, whole batch
        // over slot windows 0.252 s / float atomics 0.244 s vs per-unit parts 0.237 s, same tokens)
        const bool fits = (size_t)ub[nu] * (TOPK + 1) <= (size_t)moe_slot_rows_ + (bt_taken_ ? moe_slot_rows2_ : 0);
        if (nmp > 1 && fits && (double)zc * GRP_BYTES > zc_mb * 1048576.0) { pb = mb1; return 1; }
        pb = mb;
        return nmp;
    };
    auto rows_of = [&](int u, int g) { return ub[u] + (int)((long)(ub[u + 1] - ub[u]) * g / p_.ngpu); };
    CUDA_CHECK(cudaEventRecord(evm_, st_));
    CUDA_CHECK(cudaStreamWaitEvent(cst_, evm_, 0));  // fork
    pfs_use_ = pfs_now_ && pf_;
    if (pfs_use_) {
        CUDA_CHECK(cudaEventRecord(pfs_used_[0], st_));
        CUDA_CHECK(cudaStreamWaitEvent(dst_, pfs_used_[0], 0));
        pfs_copy(0);
        pfs_copy(1);
    }
    // the collective of unit u on cst_ after event `after`: sp = sequence-parallel (R updated on own rows, then the
    // next HC read on them and the all-gather of xh), else every row updated on every card; sli: steered layer output
    // xk: byte-counter kind of the reduce-scatter (XB_RS_MIX / XB_RS_MOE; the gather after it is xk + 1)
    // ml: the layer whose MoE input `next` is (agq_on_: quantized + routed here on the owner rows)
    auto ar_unit = [&](int u, cudaEvent_t after, bool sp, const HcW* next, int sli, int xk, const Layer* ml = nullptr) {
        const int off = ub[u], mc = ub[u + 1] - off;
        CUDA_CHECK(cudaStreamWaitEvent(cst_, after, 0));
        CHECK(allreduce_add_hc(Rb + (size_t)off * RW, injb + (size_t)off * HC, partb + (size_t)off * H, mc, H, comm_, p_.rank,
                               ctr_, cst_, ovb, sp), "prefill unit: all-reduce");
        const int o0 = rows_of(u, p_.rank), o1 = rows_of(u, p_.rank + 1);
        xb_add(xk, (size_t)(mc - (o1 - o0)) * H * 2);                                  // partial rows to their owners (bf16)
        if (!sp) xb_add(xk + 1, (size_t)(o1 - o0) * H * 2 * (p_.ngpu - 1));             // full mode: the owner's sums (bf16)
        const bool agq = sp && next && ml && agq_on_ && ml->router8.q;
        // CE: HC read + gather on the second comm stream (cst2_), the next reduce-scatter starts meanwhile
        const bool split = sp && next && cst2_ && xstage_ && comm_.xfer == kXferCE;
        cudaStream_t const ps = split ? cst2_ : cst_;
        if (sp && next) xb_add(xk + 1, (size_t)(o1 - o0) * (agq ? AGQ_ROWB : H * 2) * (p_.ngpu - 1));  // the next HC read's rows
        // (several prompts: every row with its slot's steering)
        if (!sp) steer(sli, mc, pfm_ ? rsl_d_ + off : nullptr, cst_, Rb + (size_t)off * RW, nullptr, nullptr);
        else if (sli >= 0) steer(sli, o1 - o0, pfm_ ? rsl_d_ + o0 : nullptr, cst_, Rb + (size_t)o0 * RW, nullptr, nullptr);
        if (split) {
            CUDA_CHECK(cudaEventRecord(evs_, cst_));
            CUDA_CHECK(cudaStreamWaitEvent(cst2_, evs_, 0));
        }
        if (sp && next && agq) {
            // MoE input (agq_on_): HC read, router (W8A8 row GEMM + top-10 from bf16(xh), as moe() does) and the
            // INT8 g64 quantization on the owner rows, compact rows (k_agq_pack) through the x arrays, unpacked into
            // XQ + scales in the XH rows and the batch routing rows (gsel_ / gw_ / gsh_ at absolute rows)
            int rr[2 * kMaxTp];
            for (int g = 0; g < p_.ngpu; g++) rr[2 * g] = rows_of(u, g), rr[2 * g + 1] = rows_of(u, g + 1);
            const int nr = o1 - o0;
            __half* const xho = xhb + (size_t)o0 * H;
            if (nr > 0) {
                hc_rows(*next, Rb + (size_t)o0 * RW, injb + (size_t)o0 * HC, agq_x_, xho, nr, ps);
                k_xh_to_x<<<64, 256, 0, ps>>>(xho, agq_x_, (size_t)nr * H / 2);
                k_x_to_r8<<<nr, H / 16, 0, ps>>>(agq_x_, H, H, agq_r8_, agq_r8s_);
                k_rows_q<<<dim3((nr + RQ_TB - 1) / RQ_TB, (ml->router8.n + RQ_NB - 1) / RQ_NB), 256, RQ_SMEM, ps>>>(
                    ml->router8.q, ml->router8.s, H, ml->router8.n, agq_r8_, agq_r8s_, agq_rlog_, RROWS, nr);
                k_topk_rows<<<nr, NE, 0, ps>>>(agq_rlog_, 1, gsel_ + (size_t)o0 * TOPK, gw_ + (size_t)o0 * TOPK, gsh_ + o0, nullptr, nr);
                int8_t* const xq = reinterpret_cast<int8_t*>(xho);
                k_xh_to_q<64><<<nr, H / 16, 0, ps>>>(xho, xq, reinterpret_cast<float2*>(xq + H));
                k_agq_pack<<<nr, H / 16, 0, ps>>>(xho, gsel_ + (size_t)o0 * TOPK, gw_ + (size_t)o0 * TOPK, gsh_ + o0,
                                                 reinterpret_cast<char*>(xb) + (size_t)o0 * AGQ_ROWB);
                KCHK("agq owner");
            }
            row_ag(1, o0, o1, ps, 0, rr, AGQ_ROWB);
            k_agq_unpack<<<mc, H / 16, 0, ps>>>(reinterpret_cast<const char*>(xb) + (size_t)off * AGQ_ROWB, xhb + (size_t)off * H,
                                               gsel_ + (size_t)off * TOPK, gw_ + (size_t)off * TOPK, gsh_ + off, o0 - off, o1 - off);
            KCHK("agq unpack");
        } else if (sp && next) {
            int rr[2 * kMaxTp];
            for (int g = 0; g < p_.ngpu; g++) rr[2 * g] = rows_of(u, g), rr[2 * g + 1] = rows_of(u, g + 1);
            hc_rows(*next, Rb + (size_t)o0 * RW, injb + (size_t)o0 * HC, xb + (size_t)o0 * H, xhb + (size_t)o0 * H, o1 - o0, ps);
            row_ag(2, o0, o1, ps, 0, rr);
            k_xh_to_x<<<64, 256, 0, ps>>>(xhb + (size_t)off * H, xb + (size_t)off * H, (size_t)mc * H / 2);
        }
        CUDA_CHECK(cudaEventRecord(evd_[u], ps));
    };
    auto at_rows = [&](int off) {  // batch row views at row off
        R_ = Rb + (size_t)off * RW;
        pler_ = plerb + (size_t)off * H;
        inj_ = injb + (size_t)off * HC;
        part_ = partb + (size_t)off * H;
        x_ = xb + (size_t)off * H;
        xh_ = xhb + (size_t)off * H;
    };
    // several prompts (pfm_): the chunk's KV region rows and attention variant; its segment's recurrent state of the
    // layer comes into the workspace before its first chunk and goes back to the slot after its last one
    auto mixer_chunk = [&](Layer& L, int li, int c, bool spx) {
        const int off = chunk_off(c, n), mc = chunk_off(c + 1, n) - off;
        posd_ = cposd_ + 2 * c;
        curpos_ = posd_;
        sel_on_ = (selmask >> c) & 1;
        const int sg = pfm_ ? pf_cseg_[c] : -1;
        if (pfm_) {
            rbcur_ = rbch_d_ + (size_t)c * PFM;
            pfdec_ = (pf_decmask_ >> c) & 1;
            if (c == pf_sfirst_[sg]) pf_swap(li < 0 ? LAYERS : li, sg, true);
        }
        at_rows(off);
        ypend_ = false;
        static const bool trc3 = env_int("FLASH_PF_TRACE", 0);
        auto tp3 = [&](const char* w) {
            if (!trc3) return;
            const cudaError_t e = cudaStreamSynchronize(st_);
            if (e != cudaSuccess) { fprintf(stderr, "[pftrace] rank %d n %d layer %d chunk %d (off %d, %d rows, full %d, sel %d): fault by %s: %s\n",
                                            p_.rank, n, li, c, off, mc, (int)L.full, (int)sel_on_, w, cudaGetErrorString(e)); exit(1); }
        };
        tp3("before chunk");
        if (!spx) {
            if (li == PLE_LAYER) ple(L, 0, mc, nullptr);
            tp3("ple");
            hc_read(L.hca, mc, true);
            tp3("hc_read");
        }
        if ((dfl_ || cpt_cap_) && li >= 0) dfl_tap(li, mc, off, n);  // [q35-dflash-build] (x_ = the chunk's rows here; [q35-dfl-ctx] multi-prompt batches too)
        if (L.full) qsa(L, li, 0, mc);
        else gdn(L, li, 0, mc);
        tp3(L.full ? "qsa" : "gdn");
        if (pfm_) {
            if (c == pf_slast_[sg]) pf_swap(li < 0 ? LAYERS : li, sg, false);
            rbcur_ = rbc0;
        }
    };
    auto last_row_R = [&](cudaStream_t s, int ch) {  // the last row's residual (owned by one rank of the last unit)
        const int u = nu - 1;
        int rr[2 * kMaxTp];
        for (int g = 0; g < p_.ngpu; g++) {
            const bool has = n - 1 >= rows_of(u, g) && n - 1 < rows_of(u, g + 1);
            rr[2 * g] = has ? n - 1 : 0;
            rr[2 * g + 1] = has ? n : 0;
        }
        row_ag(4, rr[2 * p_.rank], rr[2 * p_.rank + 1], s, ch, rr);
        xb_add(XB_MISC, (size_t)(rr[2 * p_.rank + 1] - rr[2 * p_.rank]) * RW * 4 * (p_.ngpu - 1));
    };
    // several prompts: the residual of every prompt-end row gathered from its owner, copied into mhR_ row j
    auto ends_R = [&](cudaStream_t s, int ch) {
        for (int j = 0; j < (int)pf_end_.size(); j++) {
            const int row = pf_end_[j] - 1;
            int u = 0;
            while (ub[u + 1] <= row) u++;
            int rr[2 * kMaxTp];
            for (int g = 0; g < p_.ngpu; g++) {
                const bool has = row >= rows_of(u, g) && row < rows_of(u, g + 1);
                rr[2 * g] = has ? row : 0;
                rr[2 * g + 1] = has ? row + 1 : 0;
            }
            row_ag(4, rr[2 * p_.rank], rr[2 * p_.rank + 1], s, ch, rr);
            xb_add(XB_MISC, (size_t)(rr[2 * p_.rank + 1] - rr[2 * p_.rank]) * RW * 4 * (p_.ngpu - 1));
            k_copy_row<<<RW / 512, 512, 0, s>>>(mhR_ + (size_t)j * RW, Rb, nullptr, row);
        }
    };
    auto reset_rows = [&]() { at_rows(0); posd_ = posd0; curpos_ = posd_; };
    bool clogged = false;
    tp0("setup before the layers");
    for (int li = 0; li < LAYERS; li++) {
        Layer& L = L_[li];
        const bool spm = li >= 1;  // this layer's mixer all-reduce is sequence-parallel (the MoE input HC on own rows)
        const bool spx = li >= 2;  // this layer's mixer input was gathered by the previous layer's MoE all-reduce
        // QSA layers, P2P: chunk c's partial combine + o_proj after chunk c + 1's front half (FLASH_QSA_PIPE=1)
        static const bool qpipe = env_int("FLASH_QSA_PIPE", 0);  // opt-in: 26K -0.3 % (noise)
        // CE (FLASH_QSA_PIPE_CE, default 1): the same pipeline with the partial copies on a side stream. A peer writes
        // chunk c + 2's partials into chunk c's receive slot only after this card's combine of chunk c: with the q
        // exchange its q of c + 2 orders it, with FLASH_QX_LOCAL (no q exchange) the indexer exchange of c + 2 (batches
        // whose chunks all have block selection), else the pipeline is off. (The 1.3.1 non-finite spec steps with
        // QX_LOCAL were not this ordering but attnB_ overlapping expert-cache slots, fixed in alloc_state.)
        static const bool qpipe_ce = env_int("FLASH_QSA_PIPE_CE", 1);
        // host staging (no peer access): the same pipeline, the side stream does D2H -> flags -> wait -> H2D -> local
        // flags; a receiver pulls into its own slot on its own side stream after its combine of the slot's previous
        // chunk (stream order), and a sender rewrites its pinned rows of a slot only after the peers' flags of the next
        // exchange, which follow their copies of the previous one on their side streams
        // (the selmask condition is the CE push's slot ordering; a host-staged receiver writes its own slot itself)
        const bool pipe_ce = qpipe_ce && xstage_ && (comm_.xfer == kXferCE || comm_.xfer == kXferHost) && xcs_ &&
                             (!qx_on_ || comm_.xfer == kXferHost || selmask == (cb[nu] >= 32 ? ~0u : (1u << cb[nu]) - 1));
        static const bool clog = env_int("FLASH_PF_CHUNK_LOG", 0);  // debug: the chunk rows of every batch (rank 0)
        if (clog && L.full && !clogged && p_.rank == 0) {
            clogged = true;
            std::string rs;
            for (int c = 0; c < cb[nu]; c++) rs += " " + std::to_string(chunk_off(c + 1, n) - chunk_off(c, n));
            fprintf(stderr, "[pfchunk] n %d segs %d chunks %d pipe %d sel %08x rows%s\n", n, pfm_ ? pfm_nseg_ : 1, cb[nu],
                    (int)(projB_ && !dbgh_ && cb[nu] > 1 && ((qpipe && !xstage_ && comm_.p2p) || pipe_ce)), selmask, rs.c_str());
        }
        if (L.full && projB_ && !dbgh_ && cb[nu] > 1 && ((qpipe && !xstage_ && comm_.p2p) || pipe_ce)) {
            // a chunk that qsa() cannot defer (<= 8 rows: a prompt's tail or a 1-row resume segment of a batch) sends
            // with the immediate exchange number (seq + 1): drain the pending chunk first, else both use the same
            // number and receive slot and combine each other's partials (club-3090#1879: wrong first token / EOS).
            // ahead = 1 only when the pending chunk really deferred its combine. FLASH_QSA_PIPE_FLUSH=0: the old loop.
            static const bool pflush = env_int("FLASH_QSA_PIPE_FLUSH", 1);
            int pend = -1, pend_u = -1;
            bool pend_def = false;
            auto back = [&](int c, int uu) {
                at_rows(chunk_off(c, n));
                qsa_back(c & 1);
                if (c == cb[uu + 1] - 1) {  // the unit's last chunk: its collective
                    CUDA_CHECK(cudaEventRecord(evp_[uu], st_));
                    ar_unit(uu, evp_[uu], spm, spm ? &L.hcm : nullptr, -1, XB_RS_MIX, &L);
                }
            };
            for (int u = 0; u < nu; u++) {
                if (li > 0) CUDA_CHECK(cudaStreamWaitEvent(st_, evd_[u], 0));  // the previous layer's MoE unit u
                for (int c = cb[u]; c < cb[u + 1]; c++) {
                    const bool dfr = qsa_defers(chunk_off(c + 1, n) - chunk_off(c, n), (selmask >> c) & 1);
                    if (pflush && !dfr && pend >= 0 && pend_def) {  // drain: the immediate exchange follows
                        back(pend, pend_u);
                        pend = -1;
                    }
                    qsa_split_ = 1;
                    qsa_buf_ = c & 1;
                    qsa_ahead_ = pend >= 0 && (pend_def || !pflush) ? 1 : 0;
                    qsa_deferred_ = false;
                    mixer_chunk(L, li, c, spx);
                    qsa_split_ = 0;
                    CHECK(!pflush || qsa_deferred_ == dfr, "flash: QSA pipeline chunk %d (%d rows): deferred %d, predicted %d",
                          c, chunk_off(c + 1, n) - chunk_off(c, n), (int)qsa_deferred_, (int)dfr);
                    if (pend >= 0) back(pend, pend_u);
                    pend = c;
                    pend_u = u;
                    pend_def = qsa_deferred_;
                }
            }
            back(pend, pend_u);
            qsa_ahead_ = 0;
            for (int q = 0; q < 2; q++)  // join the side copies (CE pipeline)
                if (xce_rec_[q]) CUDA_CHECK(cudaStreamWaitEvent(st_, xce_[q], 0));
        } else
        for (int u = 0; u < nu; u++) {
            if (li > 0) CUDA_CHECK(cudaStreamWaitEvent(st_, evd_[u], 0));  // the previous layer's MoE unit u
            uin_L_ = nullptr;  // (review4 L1: nothing of a previous unit carries over)
            uout_ = false;
            // [pfs-uin] DeltaNet layers whose input rows were gathered (spx): the unit's in-projection in one row GEMM
            // (1,024 rows instead of 2 x 512: same products per output, bit-identical; QFN 3 cards dn_in 5504 x 2560 at
            // M 512 / 2048: 140 / 169 TOPS); gdn() of each chunk reads its rows of it
            static const int pfx_u = env_int("FLASH_PFX", 0);  // (review3 L3: the debug switch off the GDN prefill path)
            if (uinp_ && spx && !L.full && L.dn_in8.q && !pfm_ && cb[u + 1] - cb[u] >= 2 && !(pfx_u & 1)) {
                const int vl = p_.v1 - p_.v0, kl = p_.k1 - p_.k0, uoff = chunk_off(cb[u], n);
                const int un = chunk_off(cb[u + 1], n) - uoff;
                // (review3 H1) only when every chunk of the unit takes the W8A8 row GEMM itself (rows8_ws: e.g. >= 64
                // rows), so a short tail chunk keeps its gemv_w8_rows path and its bits; and the unit fits the workspace
                bool all8 = un <= ARU_MAX && rows8_ws(L.dn_in8, H, un, st_) != nullptr;
                for (int c = cb[u]; c < cb[u + 1] && all8; c++)
                    all8 = rows8_ws(L.dn_in8, H, chunk_off(c + 1, n) - chunk_off(c, n), st_) != nullptr;
                if (all8) {
                    rows8(L.dn_in8, xb + (size_t)uoff * H, H, uinp_, 2 * kl * DK + 2 * vl * DV, un, st_);
                    uin_L_ = &L;
                    uin_x0_ = xb + (size_t)uoff * H;
                    uin_n_ = un;
                    // [pfs-uout] the out-projection once per unit too, when every chunk would take the W8A8 row GEMM
                    // (same products per output: bit-identical) and the out norm writes bf16 rows (FLASH_DNO8 off)
                    bool o8 = uab_ && L.dn_out8.q && rows8_ws(L.dn_out8, vl * DV, un, st_) != nullptr;
                    for (int c = cb[u]; c < cb[u + 1] && o8; c++) {
                        const int cm = chunk_off(c + 1, n) - chunk_off(c, n);
                        o8 = rows8_ws(L.dn_out8, vl * DV, cm, st_) != nullptr && gdn_pf_unit_out(cm);  // (review4 H1)
                    }
                    uout_ = o8;
                }
            }
            for (int c = cb[u]; c < cb[u + 1]; c++) mixer_chunk(L, li, c, spx);
            if (uout_) {
                const int vl = p_.v1 - p_.v0, uoff = chunk_off(cb[u], n);
                rows8(L.dn_out8, uab_, vl * DV, partb + (size_t)uoff * H, H, uin_n_, st_);
                KCHK("dn pf unit out");
                uout_ = false;
            }
            uin_L_ = nullptr;
            CUDA_CHECK(cudaEventRecord(evp_[u], st_));
            ar_unit(u, evp_[u], spm, spm ? &L.hcm : nullptr, -1, XB_RS_MIX, &L);
        }
        static const bool trc2 = env_int("FLASH_PF_TRACE", 0);
        auto tpt = [&](const char* w) {
            if (!trc2) return;
            const cudaError_t e = cudaStreamSynchronize(st_);
            if (e != cudaSuccess) { fprintf(stderr, "[pftrace] rank %d n %d layer %d: fault by %s: %s\n", p_.rank, n, li, w, cudaGetErrorString(e)); exit(1); }
        };
        tpt("mixer");
        const int* pb = mb;
        const int np = parts_of(L, pb);
        for (int p = 0; p < np; p++) {  // MoE parts: units [pb[p], pb[p + 1])
            const int u0 = pb[p], u1 = pb[p + 1], off = ub[u0], mc = ub[u1] - off;
            for (int u = u0; u < u1; u++) CUDA_CHECK(cudaStreamWaitEvent(st_, evd_[u], 0));
            reset_rows();
            at_rows(off);
            if (!spm) hc_read(L.hcm, mc, true);
            if (p == 0 && pfs_use_) CUDA_CHECK(cudaStreamWaitEvent(st_, pfs_cp_[li & 1], 0));
            if (dbgh_) k_dbg_hash<<<64, 256, 0, st_>>>(reinterpret_cast<const unsigned*>(xh_), (size_t)mc * H / 2, dbgh_ + li * DBGK + 3);
            if (rowh_) k_row_hash<<<mc, 256, 0, st_>>>(reinterpret_cast<const unsigned*>(xh_), H / 2, mc, rowh_ + ((size_t)li * rowh_n_ + off) * 4, 0);
            // MoE input quantized + routed by the mixer collectives (agq_on_): the routing rows of this part
            const bool pre = spm && agq_on_ && L.router8.q;
            int* const gs0 = gsel_; float* const gw0 = gw_; float* const gh0 = gsh_;
            if (pre) { gsel_ = gs0 + (size_t)off * TOPK; gw_ = gw0 + (size_t)off * TOPK; gsh_ = gh0 + off; moe_pre_ = true; }
            tpt("MoE input");
            moe_last_part_ = p == np - 1;  // ([disk-tier-r45fix] review L7: dt_pfpred posts after the last part)
            moe_first_part_ = p == 0;      // ([disk-tier-r5bfix] review L4: the exact staging copies a layer's groups once, not per part)
            moe(L, mc);
            moe_last_part_ = true;
            moe_first_part_ = true;
            tpt("moe()");
            if (pre) { gsel_ = gs0; gw_ = gw0; gsh_ = gh0; moe_pre_ = false; }
            if (rowh_) {
                k_row_hash<<<mc, 256, 0, st_>>>(reinterpret_cast<const unsigned*>(xh_), H / 2, mc, rowh_ + ((size_t)li * rowh_n_ + off) * 4, 1);
                k_row_hash<<<mc, 256, 0, st_>>>(reinterpret_cast<const unsigned*>(part_), H, mc, rowh_ + ((size_t)li * rowh_n_ + off) * 4, 2);
                k_row_hash<<<mc, 256, 0, st_>>>(reinterpret_cast<const unsigned*>(gsel_), TOPK, mc, rowh_ + ((size_t)li * rowh_n_ + off) * 4, 3);
                k_row_l1<<<mc, 256, 0, st_>>>(part_, H, mc, rowl1_ + (size_t)li * rowh_n_ + off);
            }
            CUDA_CHECK(cudaEventRecord(evp_[u0], st_));
            for (int u = u0; u < u1; u++) {
                if (li == 0) ar_unit(u, evp_[u0], false, nullptr, li, XB_RS_MOE);  // layer 1's mixer input (PLE) needs every row's residual
                else ar_unit(u, evp_[u0], true, li + 1 < LAYERS ? &L_[li + 1].hca : nullptr, li, XB_RS_MOE);
            }
        }
        reset_rows();
        if (pfs_use_ && li + 2 < LAYERS) {
            CUDA_CHECK(cudaEventRecord(pfs_used_[li & 1], st_));
            CUDA_CHECK(cudaStreamWaitEvent(dst_, pfs_used_[li & 1], 0));
            pfs_copy(li + 2);
        }
        {  // debug (FLASH_PF_TRACE=1, eager: FLASH_GRAPH=0): after every layer of a prefill batch: sync, fault?, non-finite
            // residual floats and out-of-range routing ids of this rank's rows
            static const bool trc = env_int("FLASH_PF_TRACE", 0);
            static int tb = 0;
            if (trc) {
                for (int u = 0; u < nu; u++) CUDA_CHECK(cudaStreamWaitEvent(st_, evd_[u], 0));
                if (!trc_) { CUDA_CHECK(cudaHostAlloc((void**)&trc_, 64, cudaHostAllocMapped)); }
                memset(trc_, 0, 64);
                k_nancnt<<<256, 256, 0, st_>>>(Rb, (size_t)n * RW, trc_);
                const cudaError_t e = cudaStreamSynchronize(st_);
                if (e != cudaSuccess || trc_[0] || li == LAYERS - 1)
                    fprintf(stderr, "[pftrace] rank %d batch %d (n %d, pos %d) layer %d: %s, non-finite residual %u\n", p_.rank, tb, n,
                            cposh_[0], li, cudaGetErrorString(e), trc_[0]);
                if (e != cudaSuccess) exit(1);
                if (li == LAYERS - 1) tb++;
            }
        }
    }
    for (int u = 0; u < nu; u++) CUDA_CHECK(cudaStreamWaitEvent(st_, evd_[u], 0));  // join
    ypend_ = false;
    const int nend = (int)pf_end_.size();
    if (pfm_) {  // several prompts: the heads of the prompt ends (their residual rows gathered in mhR_)
        if (nend > 0) {
            ends_R(st_, 1);
            R_ = mhR_;
            hc_read(mixer_, nend, false);
            R_ = Rb;
            bool samp = false;
            for (int j = 0; j < nend; j++) samp = samp || sson_.at(hsl_h_[j]);
            if (samp) head_sample_b(nend, otok_, hsl_d_);
            else {
                ban_rows_ = hsl_d_;  // [tool-choice-ban] (each prompt end its slot's ban)
                head(nend, otok_);
                ban_rows_ = nullptr;
            }
        }
    } else {
    last_row_R(st_, 1);
    x_ = xb + (size_t)(n - 1) * H;
    xh_ = xhb + (size_t)(n - 1) * H;
    R_ = Rb + (size_t)(n - 1) * RW;
    hc_read(mixer_, 1, false);
    R_ = Rb;
    if (sampling_) head_sample(1, otok_);
    else head(1, otok_);
    }
    x_ = xb;
    xh_ = xhb;
    if (!mtpb_) return;
    // MTP block as a 49th layer: residual rows from the trunk's own rows (in place), hca on own rows + gather on st_
    // (channel 1), its collectives on cst_ (channel 0), unit by unit as the trunk
    if (pfm_)
        for (int j = 0; j < nend; j++) k_set_last_tok<<<1, 1, 0, st_>>>(mtok_, pf_end_[j], otok_ + j);
    else if (mtpb_last_) k_set_last_tok<<<1, 1, 0, st_>>>(mtok_, n, otok_);
    xb_base_ = 8;
    struct XbBase { int& b; ~XbBase() { b = 0; } } xbb{xb_base_};
    // [qfn-mtp-1row] a batch whose MTP block feeds no draft (not the prompt's last batch; several prompts: no prompt end
    // in it) writes only the MTP layer's K/V + indexer keys (FLASH_MTPB_KV=0: the whole layer as before)
    static const bool kvo_on = env_int("FLASH_MTPB_KV", 1);
    // [qfn-mtp-1row] step 2: the prompt's last batch: K/V + indexer keys for every row but the last, then the whole layer
    // for the last row alone (mtp_core, 1 row; FLASH_MTP_1ROW=0: the whole layer for every row as before)
    static const bool one_on = env_int("FLASH_MTP_1ROW", 1);
    const bool one = kvo_on && one_on && !dbgh_ && !pfm_ && mtpb_last_ && !p_.pp();  // (mtpb_: n > PFM)
    const bool kvo = (kvo_on && !dbgh_ && (pfm_ ? nend == 0 : !mtpb_last_)) || one;
    const int nk = one ? n - 1 : n;  // rows whose K/V this loop writes (the last row's: mtp_core below)
    auto rows_k = [&](int u, int g) { return std::min(rows_of(u, g), nk); };
    for (int u = 0; u < nu; u++) {
        const int off = ub[u], mc = ub[u + 1] - off;
        const int o0 = rows_k(u, p_.rank), o1 = rows_k(u, p_.rank + 1), nr = o1 - o0;
        if (nr > 0) {
            float* const Ro = Rb + (size_t)o0 * RW;
            k_mtp_prep<<<dim3(nr, HC + 1), 256, 0, st_>>>(embed_, mtok_ + o0, Ro, mtp_pre_e_, mtp_pre_h_, mtp_en_, mtp_hn_);
            rows8(mtp_fce_, mtp_en_, H, mtp_fe_, H, nr, st_);
            rows8(mtp_fch_, mtp_hn_, H, mtp_fh_, H, nr * HC, st_);
            k_mtp_comb<<<nr, 512, 0, st_>>>(mtp_fe_, mtp_fh_, Ro);
            KCHK("mtp prep sp");
            hc_rows(mtp_.hca, Ro, injb + (size_t)o0 * HC, xb + (size_t)o0 * H, xhb + (size_t)o0 * H, nr, st_);
        }
        int rr[2 * kMaxTp];
        for (int g = 0; g < p_.ngpu; g++) rr[2 * g] = rows_k(u, g), rr[2 * g + 1] = rows_k(u, g + 1);
        row_ag(2, o0, o1, st_, 1, rr);
        xb_add(XB_AG_MIXIN, (size_t)nr * H * 2 * (p_.ngpu - 1));
        k_xh_to_x<<<64, 256, 0, st_>>>(xhb + (size_t)off * H, xb + (size_t)off * H, (size_t)mc * H / 2);
        for (int c = cb[u]; c < cb[u + 1]; c++) {
            const int coff = chunk_off(c, n), cm = std::min(chunk_off(c + 1, n), nk) - coff;
            if (cm <= 0) continue;  // (one: a last chunk of only the last row)
            posd_ = cposd_ + 2 * c;
            curpos_ = posd_;
            sel_on_ = (selmask >> c) & 1;
            const int sg = pfm_ ? pf_cseg_[c] : -1;
            if (pfm_) {
                rbcur_ = rbch_d_ + (size_t)c * PFM;
                pfdec_ = (pf_decmask_ >> c) & 1;
                if (c == pf_sfirst_[sg]) pf_swap(LAYERS, sg, true);
            }
            at_rows(coff);
            ypend_ = false;
            if (kvo) qsa_kv(mtp_, cm);
            else qsa(mtp_, -1, 0, cm);
            if (pfm_) {
                if (c == pf_slast_[sg]) pf_swap(LAYERS, sg, false);
                rbcur_ = rbc0;
            }
        }
        if (kvo) continue;
        CUDA_CHECK(cudaEventRecord(evp_[u], st_));
        ar_unit(u, evp_[u], true, &mtp_.hcm, -1, XB_RS_MIX);
    }
    if (one) {  // the last row: the whole MTP layer for it alone (its trunk residual on every card: last_row_R above)
        reset_rows();
        ypend_ = false;
        x_ = xb;
        xh_ = xhb;
        const int cl = cb[nu] - 1, coff = chunk_off(cl, n);
        int* const mpos0 = mposd_;
        float* const rs0 = Rsave_;
        k_setpos<<<1, 1, 0, st_>>>(mpos0, cposd_ + 2 * cl, n - 1 - coff);
        posd_ = cposd_ + 2 * cl;
        sel_on_ = (selmask >> cl) & 1;
        Rsave_ = Rb + (size_t)(n - 1) * RW;
        // (no comm_begin_unit: its collectives continue the batch unit's LL indices, the same sequence on every rank)
        mtp_core(1, false, mtok_ + n - 1, motok_, nullptr);  // (draft -> motok_, the chain input -> Rmin_)
        mposd_ = mpos0;
        Rsave_ = rs0;
        reset_rows();
        ypend_ = false;
        x_ = xb;
        xh_ = xhb;
        return;
    }
    if (kvo) {
        CUDA_CHECK(cudaMemsetAsync(motok_, 0xff, sizeof(int), st_));  // no draft from this batch (-1, not a stale one)
        reset_rows();
        ypend_ = false;
        x_ = xb;
        xh_ = xhb;
        return;
    }
    {
        const int* pb = mb;
        const int np = parts_of(mtp_, pb);
        for (int p = 0; p < np; p++) {
            const int u0 = pb[p], u1 = pb[p + 1], off = ub[u0], mc = ub[u1] - off;
            for (int u = u0; u < u1; u++) CUDA_CHECK(cudaStreamWaitEvent(st_, evd_[u], 0));
            reset_rows();
            at_rows(off);
            moe(mtp_, mc);
            CUDA_CHECK(cudaEventRecord(evp_[u0], st_));
            for (int u = u0; u < u1; u++) ar_unit(u, evp_[u0], true, nullptr, -1, XB_RS_MOE);
        }
    }
    reset_rows();
    for (int u = 0; u < nu; u++) CUDA_CHECK(cudaStreamWaitEvent(st_, evd_[u], 0));  // join
    ypend_ = false;
    if (pfm_) {  // several prompts: the MTP drafts of the prompt ends; their chain rows stay in mhR_ (prefill_multi)
        if (nend > 0) {
            ends_R(st_, 1);
            R_ = mhR_;
            hc_read(mtp_mixer_, nend, false);
            R_ = Rb;
            head(nend, motok_, true);
        }
        x_ = xb;
        xh_ = xhb;
        return;
    }
    last_row_R(st_, 1);
    k_copy_row<<<RW / 512, 512, 0, st_>>>(Rmin_, Rb, nullptr, n - 1);  // the draft chain continues from the last row
    x_ = xb + (size_t)(n - 1) * H;
    xh_ = xhb + (size_t)(n - 1) * H;
    R_ = Rb + (size_t)(n - 1) * RW;
    hc_read(mtp_mixer_, 1, false);
    R_ = Rb;
    head(1, motok_, true);
    x_ = xb;
    xh_ = xhb;
}

void Worker::trunk_batch(int n, unsigned selmask) {
    lend_audit();
    // staged prefill transfers: the QSA exchanges of this batch address their receive slots on the host (the counters
    // start even, so exchange k of the batch uses slot k & 1, also in a replayed graph)
    struct Stage {
        Worker* w;
        explicit Stage(Worker* x) : w(x) {
            if (!w->xout_) return;
            k_xpar_align<<<1, 1, 0, w->st_>>>(w->xseq_, w->xqseq_);
            if (w->xouti_) k_xpar_align<<<1, 1, 0, w->st_>>>(w->xiseq_, w->xiseq_);
            w->xstage_ = true;
            w->xq_k_ = w->xc_k_ = w->xi_k_ = 0;
            w->xce_rec_[0] = w->xce_rec_[1] = false;
        }
        ~Stage() { w->xstage_ = false; }
    } stage(this);
    if (pfm_ || hcsp_ok(n)) {  // (several prompts: always this path, pf_multi_ok checked its conditions)
        static bool said = false;
        if (!said && p_.rank == 0) { said = true; fprintf(stderr, "[flash] prefill: sequence-parallel HC\n"); }
        trunk_batch_sp(n, selmask);
        return;
    }
    static const bool ll = env_int("FLASH_LL", 1);
    static const bool ov = (env_int("FLASH_AROV", 1)) && !g_kchk;  // FLASH_AROV=0: same stream
    ll_idx_ = 0;
    pfs_use_ = false;  // staged cold groups only in the overlapped multi-chunk path below (it issues the copies)
    k_step_bump<<<1, 1, 0, st_>>>(stepc_);
    float* const Rb = R_;
    bf16* const plerb = pler_;
    int* const posd0 = posd_;
    const int nch = (n + PFM - 1) / PFM;
    if (p_.first()) {  // (later pipeline stages: the previous stage's rows, pp_in_rows before the graph or chunks below)
        k_embed<<<n, 256, 0, st_>>>(embed_, toks_, Rb);
        KCHK("k_embed");
    } else if (pp_hov_) {
        // overlapped hop: chunk c's rows land on the copy stream while earlier chunks of the first layer compute
        CUDA_CHECK(cudaEventRecord(hev_fork_, st_));
        CUDA_CHECK(cudaStreamWaitEvent(hopst_, hev_fork_, 0));
        for (int c = 0; c < nch; c++) {
            const int off = c * PFM, mc = std::min(PFM, n - off);
            hop_in(Rb + (size_t)off * RW, pp_hin_ + (size_t)off * pp_rowb(), mc, hopst_);
            CUDA_CHECK(cudaEventRecord(hev_in_[c], hopst_));
        }
    }
    if (pf1r_ok(n)) {  // [q4pf-hcfuse] one card, one stage: no collectives to overlap
        trunk_batch_1r(n, selmask);
        return;
    }
    if (ov && nch > 1) {
        // all-reduces + residual updates (R_c += inj_c * y_c) on cst_, chunk by chunk: the mixer of chunk c + 1 does not
        // need chunk c's sum (KV / DeltaNet state are written before the AR), the MoE half waits for all chunks, the
        // next layer's chunk c only for MoE piece c. Rows of part_ / y_ / inj_ are per chunk (batch-sized buffers).
        float* const partb = part_;
        float* const yb = y_;
        float* const injb = inj_;
        CUDA_CHECK(cudaEventRecord(evm_, st_));
        CUDA_CHECK(cudaStreamWaitEvent(cst_, evm_, 0));  // fork (graph capture: cst_ joins here)
        // fast = the all-reduce is on the critical path (the last mixer chunk before the MoE half, the first MoE piece
        // before the next layer): 64 blocks instead of the few overlapped ones
        static const int fastn = env_int("FLASH_AROV_FAST", 2);
        auto ar_chunk = [&](int c, cudaEvent_t after, bool fast = false, int sli = -1) {
            const int off = c * PFM, mc = std::min(PFM, n - off);
            CUDA_CHECK(cudaStreamWaitEvent(cst_, after, 0));
            static const int sc = env_int("FLASH_AROV_SPINC", 0);  // debug: lag the comm stream (ns)
            if (sc) k_spin<<<1, 1, 0, cst_>>>(sc);
            static const bool fused = env_int("FLASH_ARHC", 1);  // residual update in the AR tail
            constexpr int ovb = 8;  // fused tail: 8 (sweep 4 / 8 / 12 / 16)
            if (p_.ngpu == 1) {  // 1-rank pipeline stage: the update straight from the partial (k_hc_write clears it)
                k_hc_write<<<mc, 512, 0, cst_>>>(Rb + (size_t)off * RW, injb + (size_t)off * HC, partb + (size_t)off * H);
            } else if (!(fused && allreduce_add_hc(Rb + (size_t)off * RW, injb + (size_t)off * HC, partb + (size_t)off * H, mc, H, comm_,
                                            p_.rank, ctr_, cst_, fast ? 64 : ovb))) {
                allreduce_add(yb + (size_t)off * H, partb + (size_t)off * H, mc, H, comm_, p_.rank, ctr_, cst_, nullptr, 0.f,
                              nullptr, -1, !fast);
                k_hc_write<<<mc, 512, 0, cst_>>>(Rb + (size_t)off * RW, injb + (size_t)off * HC, yb + (size_t)off * H);
            }
            steer(sli, mc, nullptr, cst_, Rb + (size_t)off * RW, nullptr, nullptr);  // layer output of the chunk's rows
            CUDA_CHECK(cudaEventRecord(evd_[c], cst_));
        };
        // cold expert groups of layer li + 2 by copy engine while layers li + 1 / li + 2 compute (prefill staging ring)
        pfs_use_ = pfs_now_ && pf_;  // decided per batch in prefill_batch (graph key)
        if (pfs_use_) {
            CUDA_CHECK(cudaEventRecord(pfs_used_[0], st_));
            CUDA_CHECK(cudaStreamWaitEvent(dst_, pfs_used_[0], 0));  // fork (graph capture: joined by the MoE waits)
            pfs_copy(p_.l0);
            if (p_.l0 + 1 < p_.l1) pfs_copy(p_.l0 + 1);
        }
        for (int li = p_.l0; li < p_.l1; li++) {
            Layer& L = L_[li];
            for (int c = 0; c < nch; c++) {
                const int off = c * PFM, mc = std::min(PFM, n - off);
                if (li > p_.l0) CUDA_CHECK(cudaStreamWaitEvent(st_, evd_[c], 0));  // MoE piece c of the previous layer
                else if (pp_hov_ && !p_.first()) CUDA_CHECK(cudaStreamWaitEvent(st_, hev_in_[c], 0));  // its input rows
                static const int sm = env_int("FLASH_AROV_SPINM", 0);  // debug: lag compute
                if (sm && ((li * 7 + c * 3 + p_.rank) % 5 == 0)) k_spin<<<1, 1, 0, st_>>>(sm);
                posd_ = cposd_ + 2 * c;
                curpos_ = posd_;
                sel_on_ = (selmask >> c) & 1;
                R_ = Rb + (size_t)off * RW;
                pler_ = plerb + (size_t)off * H;
                inj_ = injb + (size_t)off * HC;
                part_ = partb + (size_t)off * H;
                ypend_ = false;
                if (li == PLE_LAYER) ple(L, 0, mc, nullptr);
                hc_read(L.hca, mc, true);
                if (dfl_ || cpt_cap_) dfl_tap(li, mc, off, n);  // [q35-dflash-build]
                if (L.full) qsa(L, li, 0, mc);
                else gdn(L, li, 0, mc);
                CUDA_CHECK(cudaEventRecord(evp_[c], st_));
                ar_chunk(c, evp_[c], fastn > 0 && c == nch - 1);
            }
            R_ = Rb;
            pler_ = plerb;
            inj_ = injb;
            part_ = partb;
            posd_ = posd0;
            curpos_ = posd_;
            for (int c = 0; c < nch; c++) CUDA_CHECK(cudaStreamWaitEvent(st_, evd_[c], 0));
            if (nfl_d_) k_nf_rows<<<64, 256, 0, st_>>>(Rb, (size_t)n * RW, nfl_d_ + li);  // (after the layer's mixer)
            if (dbgh_) k_dbg_hash<<<64, 256, 0, st_>>>(reinterpret_cast<const unsigned*>(Rb), (size_t)n * RW, dbgh_ + li * DBGK);
            hc_read(L.hcm, n, true);
            if (dbgh_) k_dbg_hash<<<64, 256, 0, st_>>>(reinterpret_cast<const unsigned*>(x_), (size_t)n * H / 2, dbgh_ + li * DBGK + 3);
            if (pfs_use_) CUDA_CHECK(cudaStreamWaitEvent(st_, pfs_cp_[li & 1], 0));
            moe(L, n);
            if (pfs_use_ && li + 2 < p_.l1) {  // ring half li & 1 is free again: layer li + 2 goes there
                CUDA_CHECK(cudaEventRecord(pfs_used_[li & 1], st_));
                CUDA_CHECK(cudaStreamWaitEvent(dst_, pfs_used_[li & 1], 0));
                pfs_copy(li + 2);
            }
            CUDA_CHECK(cudaEventRecord(evm_, st_));
            for (int c = 0; c < nch; c++) ar_chunk(c, evm_, c < fastn, li);
        }
        if (!p_.last()) {  // pipeline stage before the last: Rb holds the rows for the next stage
            if (pp_hov_) {  // overlapped hop: chunk c leaves once its last all-reduce + update is done
                for (int c = 0; c < nch; c++) {
                    const int off = c * PFM, mc = std::min(PFM, n - off);
                    CUDA_CHECK(cudaStreamWaitEvent(hopst_, evd_[c], 0));
                    hop_out(Rb + (size_t)off * RW, (size_t)off, mc, hopst_);
                }
                CUDA_CHECK(cudaEventRecord(hev_join_, hopst_));
                CUDA_CHECK(cudaStreamWaitEvent(st_, hev_join_, 0));
            }
            for (int c = 0; c < nch; c++) CUDA_CHECK(cudaStreamWaitEvent(st_, evd_[c], 0));  // join
            ypend_ = false;
            return;
        }
        if (!mtpb_) {
            for (int c = 0; c < nch; c++) CUDA_CHECK(cudaStreamWaitEvent(st_, evd_[c], 0));  // join
            ypend_ = false;
            R_ = Rb + (size_t)(n - 1) * RW;
            hc_read(mixer_, 1, false);
            R_ = Rb;
            if (sampling_) head_sample(1, otok_);
            else head(1, otok_);
            return;
        }
        // trunk head of the last row first (its token is the last row's MTP input when this is the prompt's last batch),
        // then the MTP block as a 49th layer in the same pipeline, its residual in place of the trunk rows it consumed
        for (int c = 0; c < nch; c++) CUDA_CHECK(cudaStreamWaitEvent(st_, evd_[c], 0));
        ypend_ = false;
        R_ = Rb + (size_t)(n - 1) * RW;
        hc_read(mixer_, 1, false);
        R_ = Rb;
        if (sampling_) head_sample(1, otok_);
        else head(1, otok_);
        if (mtpb_last_) k_set_last_tok<<<1, 1, 0, st_>>>(mtok_, n, otok_);
        for (int c = 0; c < nch; c++) {
            const int off = c * PFM, mc = std::min(PFM, n - off);
            posd_ = cposd_ + 2 * c;
            curpos_ = posd_;
            sel_on_ = (selmask >> c) & 1;
            float* const Rc = Rb + (size_t)off * RW;
            k_mtp_prep<<<dim3(mc, HC + 1), 256, 0, st_>>>(embed_, mtok_ + off, Rc, mtp_pre_e_, mtp_pre_h_, mtp_en_, mtp_hn_);
            rows8(mtp_fce_, mtp_en_, H, mtp_fe_, H, mc, st_);
            rows8(mtp_fch_, mtp_hn_, H, mtp_fh_, H, mc * HC, st_);
            k_mtp_comb<<<mc, 512, 0, st_>>>(mtp_fe_, mtp_fh_, Rc);  // MTP residual rows in place
            KCHK("mtp prep");
            R_ = Rc;
            inj_ = injb + (size_t)off * HC;
            part_ = partb + (size_t)off * H;
            ypend_ = false;
            hc_read(mtp_.hca, mc, true);
            qsa(mtp_, -1, 0, mc);
            CUDA_CHECK(cudaEventRecord(evp_[c], st_));
            ar_chunk(c, evp_[c], fastn > 0 && c == nch - 1);
        }
        R_ = Rb;
        inj_ = injb;
        part_ = partb;
        posd_ = posd0;
        curpos_ = posd_;
        for (int c = 0; c < nch; c++) CUDA_CHECK(cudaStreamWaitEvent(st_, evd_[c], 0));
        hc_read(mtp_.hcm, n, true);
        moe(mtp_, n);
        CUDA_CHECK(cudaEventRecord(evm_, st_));
        for (int c = 0; c < nch; c++) ar_chunk(c, evm_, false);
        for (int c = 0; c < nch; c++) CUDA_CHECK(cudaStreamWaitEvent(st_, evd_[c], 0));  // join
        ypend_ = false;
        k_copy_row<<<RW / 512, 512, 0, st_>>>(Rmin_, Rb, nullptr, n - 1);  // the draft chain continues from the last row
        R_ = Rb + (size_t)(n - 1) * RW;
        hc_read(mtp_mixer_, 1, false);
        R_ = Rb;
        head(1, motok_, true);
        return;
    }
    for (int li = p_.l0; li < p_.l1; li++) {
        Layer& L = L_[li];
        for (int c = 0; c < nch; c++) {
            const int off = c * PFM, mc = std::min(PFM, n - off);
            posd_ = cposd_ + 2 * c;
            curpos_ = posd_;
            sel_on_ = (selmask >> c) & 1;
            R_ = Rb + (size_t)off * RW;
            pler_ = plerb + (size_t)off * H;
            if (li == PLE_LAYER) ple(L, 0, mc, nullptr);
            hc_read(L.hca, mc, true);
            if (dfl_ || cpt_cap_) dfl_tap(li, mc, off, n);  // [q35-dflash-build]
            if (L.full) qsa(L, li, 0, mc);
            else gdn(L, li, 0, mc);
            hc_write(mc);
            flush_y(mc);
        }
        R_ = Rb;
        pler_ = plerb;
        posd_ = posd0;
        curpos_ = posd_;
        hc_read(L.hcm, n, true);
        moe(L, n);
        if (p_.ngpu == 1) {  // 1-rank pipeline stage: no all-reduce, the update reads the partial (roles swapped back below)
            std::swap(y_, part_);
        } else {
            for (int off = 0; off < n; off += PFM) {
                const int mc = std::min(PFM, n - off);
                allreduce_add(y_ + (size_t)off * H, part_ + (size_t)off * H, mc, H, comm_, p_.rank, ctr_, st_, nullptr, 0.f, nullptr,
                              ll && mc <= kMaxBatchRows ? ll_idx_++ : -1);
            }
        }
        KCHK("AR batch");
        ypend_ = true;
        flush_y(n);
        if (p_.ngpu == 1) std::swap(y_, part_);
        steer(li, n, nullptr, st_, R_, nullptr, nullptr);
    }
    if (!p_.last()) return;  // pipeline stage before the last: Rb holds the rows for the next stage
    R_ = Rb + (size_t)(n - 1) * RW;  // only the last row needs the head
    hc_read(mixer_, 1, false);
    R_ = Rb;
    if (sampling_) head_sample(1, otok_);
    else head(1, otok_);
}

// [q4pf-hcfuse] one-rank, single-stage prefill trunk (one card holding every layer). The overlapped path above exists to
// hide all-reduces under compute; with one rank it costs a k_hc_write per chunk and sum (656 launches per 4096-row
// batch, ~63 ms of a 514 ms pass on Qwen4-35B), 2 memsets per HC read and HC reads of 512 rows (hcd 91 us vs 328 us
// for 8x the rows). Here: each layer's mixer-side HC read once over the batch (its x / xh rows feed the mixer chunks
// at their offsets), the pending update (R_i += inj_i * y of the mixer or the MoE) applied inside the next HC down
// (k_hcd_pf1<true>), hu / ss cleared by k_hc_mid_pf1. Same per-row arithmetic in the same order: bit-identical to
// the overlapped path. Default on in the Qwen4-35B build (QFN: FLASH_PF1R=1 to opt in; its pipeline stages run the
// old path). FLASH_PF1R=0: off
const char* Worker::pf1r_env_off() {
#ifdef QE_Q35
    if (env_int("FLASH_PF1R", 1) == 0) return "FLASH_PF1R=0";
#else
    if (env_int("FLASH_PF1R", 0) == 0) return "FLASH_PF1R unset (off in this build)";
#endif
    if (env_int("FLASH_HCPF", 2) != 2) return "FLASH_HCPF";
    if (env_int("FLASH_HCD_KS", 2) == 4) return "FLASH_HCD_KS=4";
    if (g_kchk) return "FLASH_KCHK";
    if (env_int("FLASH_DETERMINISTIC", 0)) return "FLASH_DETERMINISTIC=1";  // (detpart_)
    if (env_int("FLASH_DBGHASH", 0)) return "FLASH_DBGHASH";              // (dbgh_)
    if (env_int("FLASH_NF_LAYERS", 0)) return "FLASH_NF_LAYERS";          // (nfl_d_)
    return nullptr;
}

bool Worker::pf1r_ok(int n) const {
#ifdef QE_Q35
    static const bool on = env_int("FLASH_PF1R", 1) != 0;
#else
    static const bool on = env_int("FLASH_PF1R", 0) != 0;
#endif
    static const int hcpf = env_int("FLASH_HCPF", 2);
    static const int hks = env_int("FLASH_HCD_KS", 2);
    // [q4pp-1r] 1-rank pipeline stages too (FLASH_PP_1R=0: their old overlapped path); their hop runs outside the graph
    static const bool stage_on = env_int("FLASH_PP_1R", 1) != 0;
    if (p_.pp() ? !stage_on : (!p_.first() || !p_.last())) return false;
    if (!on || p_.ngpu != 1 || pfm_ || detpart_ || dbgh_ || nfl_d_ || steer_w_ || hcpf != 2 || hks == 4 ||
        g_kchk || n <= DECM)
        return false;
    for (const Layer& L : L_) if (L.here && (!L.hca.uq || !L.hcm.uq)) return false;
    return true;
}

void Worker::hc_read_pf1(const HcW& w, int m, bool upd) {
    if (upd) k_hcd_pf1<true><<<dim3(HC * 2, (m + 31) / 32), 32 * (HCD_ROWS / 16), 0, st_>>>(w.fd.q, w.fd.s, R_, part_, inj_, hu_, m, hss_);
    else k_hcd_pf1<false><<<dim3(HC * 2, (m + 31) / 32), 32 * (HCD_ROWS / 16), 0, st_>>>(w.fd.q, w.fd.s, R_, part_, inj_, hu_, m, hss_);
    k_hc_mid_pf1<<<m, 352, 0, st_>>>(hu_, hss_, hh_pf_, rinv_pf_, inj_);
    // [q4pf-hcu1] FLASH_HCU1 = NT x 10 + MINB (default 22: 16-row stages, 2 blocks per SM, 2 row splits; 0: k_hcu_pf2)
    static const int hv = env_int("FLASH_HCU1", 22);
    const int hy = hv ? hv % 10 : 1;
    const dim3 gu((HCU_TILES + 7) / 8, std::max(1, std::min(hy, (m + 31) / 32)));
    // [q4pf2-hcu3] k_hcu_pf3 (ldmatrix B, swizzled residual staging, staged 16-byte x / xh stores; bit-identical to
    // k_hcu_pf1): mb 4096 rows 584 -> 289 us. FLASH_HCU3=0: k_hcu_pf1 / pf2 as FLASH_HCU1 says
    static const bool h3 = env_int("FLASH_HCU3", 1) != 0;
    if (h3) {
        constexpr int sm3 = hcu3_smem<2, 2>();
        static_assert(sm3 <= 48 * 1024, "k_hcu_pf3: static launch without the dynamic shared-memory opt-in");
#ifdef QE_Q35
        k_hcu_pf3<2, 2, 2, true><<<dim3(HCU_TILES / 8, std::max(1, std::min(2, (m + 15) / 16))), 256, sm3, st_>>>(
            w.uq, w.us, hh_pf_, rinv_pf_, R_, w.norm, x_, xh_, m);
#else  // ([pfs-hcu3] review L1: Flash-Next's 20 k16 steps spill at 2 blocks / SM; same output)
        k_hcu_pf3<2, 2, 1, true><<<dim3(HCU_TILES / 8, std::max(1, std::min(2, (m + 15) / 16))), 256, sm3, st_>>>(
            w.uq, w.us, hh_pf_, rinv_pf_, R_, w.norm, x_, xh_, m);
#endif
    } else if (hv == 22) k_hcu_pf1<2, 2><<<gu, 256, 0, st_>>>(w.uq, w.us, hh_pf_, rinv_pf_, R_, w.norm, x_, xh_, m);
    else if (hv == 21) k_hcu_pf1<2, 1><<<gu, 256, 0, st_>>>(w.uq, w.us, hh_pf_, rinv_pf_, R_, w.norm, x_, xh_, m);
    else if (hv == 23) k_hcu_pf1<2, 3><<<gu, 256, 0, st_>>>(w.uq, w.us, hh_pf_, rinv_pf_, R_, w.norm, x_, xh_, m);
    else if (hv == 12) k_hcu_pf1<1, 2><<<gu, 256, 0, st_>>>(w.uq, w.us, hh_pf_, rinv_pf_, R_, w.norm, x_, xh_, m);
    else k_hcu_pf2<<<gu, 256, 0, st_>>>(w.uq, w.us, hh_pf_, rinv_pf_, R_, w.norm, x_, xh_, m);
    KCHK("hc pf1");
}

void Worker::trunk_batch_1r(int n, unsigned selmask) {
    static bool said = false;
    if (!said) { said = true; fprintf(stderr, "[flash] prefill: one-rank trunk (fused residual updates, whole-batch HC reads)\n"); }
    float* const Rb = R_;
    bf16* const plerb = pler_;
    float* const injb = inj_;
    float* const partb = part_;
    bf16* const xb = x_;
    __half* const xhb = xh_;
    int* const posd0 = posd_;
    const int nch = (n + PFM - 1) / PFM;
    ypend_ = false;
    // hu / ss start at zero (k_hc_mid_pf1 keeps them zero afterwards; other paths use them in between)
    CUDA_CHECK(cudaMemsetAsync(hu_, 0, (size_t)n * HC * HCD_ROWS * 4, st_));
    CUDA_CHECK(cudaMemsetAsync(hss_, 0, (size_t)n * HC * 4, st_));
    auto chunk = [&](int c) {  // per-chunk state of the mixer (positions, selection mask, row offsets)
        const int off = c * PFM;
        posd_ = cposd_ + 2 * c;
        curpos_ = posd_;
        sel_on_ = (selmask >> c) & 1;
        R_ = Rb + (size_t)off * RW;
        pler_ = plerb + (size_t)off * H;
        x_ = xb + (size_t)off * H;
        xh_ = xhb + (size_t)off * H;
        inj_ = injb + (size_t)off * HC;
        part_ = partb + (size_t)off * H;
    };
    auto whole = [&]() {
        R_ = Rb; pler_ = plerb; x_ = xb; xh_ = xhb; inj_ = injb; part_ = partb; posd_ = posd0; curpos_ = posd_;
    };
    // host-backed (cold) expert groups of layer li + 2 staged by the copy engine while li + 1 / li + 2 compute (as the
    // overlapped path)
    pfs_use_ = pfs_now_ && pf_;
    if (pfs_use_) {
        CUDA_CHECK(cudaEventRecord(pfs_used_[0], st_));
        CUDA_CHECK(cudaStreamWaitEvent(dst_, pfs_used_[0], 0));
        pfs_copy(p_.l0);
        if (p_.l0 + 1 < p_.l1) pfs_copy(p_.l0 + 1);
    }
    bool pend = false;  // part / inj hold an update not yet in R (the previous MoE)
    for (int li = p_.l0; li < p_.l1; li++) {
        Layer& L = L_[li];
        cp_wait(li);  // [q4cp] the previous batch's state / K / V of this layer (the other card)
        if (li == PLE_LAYER) {  // the PLE gate reads and writes R: the update first
            if (pend) k_hc_write<<<n, 512, 0, st_>>>(Rb, injb, partb);
            pend = false;
            for (int c = 0; c < nch; c++) {
                chunk(c);
                ple(L, 0, std::min(PFM, n - c * PFM), nullptr);
            }
            whole();
        }
        hc_read_pf1(L.hca, n, pend);
        if (dfl_ || cpt_cap_) dfl_tap(li, n, 0, n);  // [q35-dflash-build] (x_ = the whole batch here)
        for (int c = 0; c < nch; c++) {
            chunk(c);
            const int mc = std::min(PFM, n - c * PFM);
            if (L.full) qsa(L, li, 0, mc);
            else gdn(L, li, 0, mc);
        }
        whole();
        cp_snap(li);  // [q35-d3-ckpt] this layer's state at the batch end (checkpoint batches only), before the push
        cp_push(li);  // [q4cp] this layer's state / K / V -> the other card
        hc_read_pf1(L.hcm, n, true);  // + the mixer's update
        if (pfs_use_) CUDA_CHECK(cudaStreamWaitEvent(st_, pfs_cp_[li & 1], 0));
        moe(L, n);
        if (pfs_use_ && li + 2 < p_.l1) {  // ring half li & 1 is free again: layer li + 2 goes there
            CUDA_CHECK(cudaEventRecord(pfs_used_[li & 1], st_));
            CUDA_CHECK(cudaStreamWaitEvent(dst_, pfs_used_[li & 1], 0));
            pfs_copy(li + 2);
        }
        pend = true;
    }
    if (pend) k_hc_write<<<n, 512, 0, st_>>>(Rb, injb, partb);
    KCHK("pf1 trunk");
    ypend_ = false;
    if (!mtpb_) cp_snap(LAYERS);  // [q35-d3-ckpt] no MTP block in this batch: its key tail as it is
    if (!p_.last()) return;  // pipeline stage before the last: Rb holds the rows for the next stage (pp_out_rows)
    R_ = Rb + (size_t)(n - 1) * RW;  // trunk head of the last row (as the overlapped path)
    hc_read(mixer_, 1, false);
    R_ = Rb;
    if (sampling_) head_sample(1, otok_);
    else head(1, otok_);
    if (!mtpb_) return;
    // the MTP block as a 41st layer, as in the overlapped path (serial updates instead of the comm stream).
    // [q4pf-mtpkv] as the sequence-parallel path ([qfn-mtp-1row]): a batch that feeds no draft writes only the MTP K/V
    // + indexer keys (FLASH_MTPB_KV=0: the whole layer); the prompt's last batch does that for every row but the last
    // and runs the whole layer for the last row alone (mtp_core; FLASH_MTP_1ROW=0: the whole layer for every row)
    if (mtpb_last_) k_set_last_tok<<<1, 1, 0, st_>>>(mtok_, n, otok_);
    static const bool kvo_on = env_int("FLASH_MTPB_KV", 1);
    static const bool one_on = env_int("FLASH_MTP_1ROW", 1);
    const bool one = kvo_on && one_on && mtpb_last_;
    const bool kvo = kvo_on && (!mtpb_last_ || one);
    const int nk = one ? n - 1 : n;
    cp_wait(LAYERS);  // [q4cp] the MTP layer's K / V of the previous batch
    for (int c = 0; c < nch; c++) {
        const int off = c * PFM, mc = std::min(PFM, nk - off);
        if (mc <= 0) continue;
        posd_ = cposd_ + 2 * c;
        curpos_ = posd_;
        sel_on_ = (selmask >> c) & 1;
        float* const Rc = Rb + (size_t)off * RW;
        k_mtp_prep<<<dim3(mc, HC + 1), 256, 0, st_>>>(embed_, mtok_ + off, Rc, mtp_pre_e_, mtp_pre_h_, mtp_en_, mtp_hn_);
        rows8(mtp_fce_, mtp_en_, H, mtp_fe_, H, mc, st_);
        rows8(mtp_fch_, mtp_hn_, H, mtp_fh_, H, mc * HC, st_);
        k_mtp_comb<<<mc, 512, 0, st_>>>(mtp_fe_, mtp_fh_, Rc);
        KCHK("mtp prep");
        R_ = Rc;
        inj_ = injb + (size_t)off * HC;
        part_ = partb + (size_t)off * H;
        ypend_ = false;
        hc_read(mtp_.hca, mc, true);
        if (kvo) { qsa_kv(mtp_, mc); continue; }
        qsa(mtp_, -1, 0, mc);
        k_hc_write<<<mc, 512, 0, st_>>>(Rc, inj_, part_);
    }
    whole();
    if (!one) cp_snap(LAYERS);  // [q35-d3-ckpt] (before the push: the peer's next one overwrites the key tail)
    cp_push(LAYERS);  // [q4cp]
    if (one) {  // the last row: the whole MTP layer for it alone (its trunk residual row is untouched above)
        ypend_ = false;
        const int cl = (n - 1) / PFM, coff = cl * PFM;
        int* const mpos0 = mposd_;
        float* const rs0 = Rsave_;
        k_setpos<<<1, 1, 0, st_>>>(mpos0, cposd_ + 2 * cl, n - 1 - coff);
        posd_ = cposd_ + 2 * cl;
        sel_on_ = (selmask >> cl) & 1;
        Rsave_ = Rb + (size_t)(n - 1) * RW;
        mtp_core(1, false, mtok_ + n - 1, motok_, nullptr);
        mposd_ = mpos0;
        Rsave_ = rs0;
        whole();
        ypend_ = false;
        cp_snap(LAYERS);  // [q35-d3-ckpt] the prompt's last batch: nobody pushes into it afterwards
        return;
    }
    if (kvo) {
        CUDA_CHECK(cudaMemsetAsync(motok_, 0xff, sizeof(int), st_));  // no draft from this batch
        ypend_ = false;
        return;
    }
    hc_read(mtp_.hcm, n, true);
    moe(mtp_, n);
    k_hc_write<<<n, 512, 0, st_>>>(Rb, injb, partb);
    ypend_ = false;
    k_copy_row<<<RW / 512, 512, 0, st_>>>(Rmin_, Rb, nullptr, n - 1);
    R_ = Rb + (size_t)(n - 1) * RW;
    hc_read(mtp_mixer_, 1, false);
    R_ = Rb;
    head(1, motok_, true);
}

