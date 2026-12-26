// Flash-Next / Qwen4 engine: loaders: the big batch (lazy mapping), row buffers, engine state. Lines 2772-3981 of flash.cu before the R5 split.
// Holds: bt_lazy_ok / bt_lazy_alloc / bt_lazy_bytes / bt_lazy_map, moe_slot_need, alloc_rows, use, idx_seg_smem, plog_add, alloc_state (incl. the lookup / corpus draft policy setup).
// A piece of engine.cu, included there inside namespace flash (after load_weights.cuh); not a standalone file.
// ---- [disk-tier-r5bfix] the disk tier's big batch, backed after the expert budget (review H1 / M1 / M2)
// R5b allocated the 8192-row batch (~79 KB per row + the MoE slot extension: ~0.47 GB on one card) before the expert budget
// whenever the tier was only *likely*. When dt_decide then left the tier off, the restore set the rows back but the memory stayed:
// ~0.47 GB fewer resident groups, and every prefill of >= 456 rows emptied the bt slots (H1); its bytes also raised the cold
// count dt_decide sees (M1), and a large FLASH_DISK_PFB could not fit the card at all (M2: exit 3). Now each such buffer reserves
// the address range of the big batch, backs the usual batch's rows (the same bytes the default allocates), and dt_pf_settle backs
// the rest only once the tier is on, capped to what is free above the margin.
bool Worker::bt_lazy_ok() {
    if (bt_gran_) return true;
    CUdevice cd;
    int vmm = 0;
    if (cuDeviceGet(&cd, dev_) != CUDA_SUCCESS ||
        cuDeviceGetAttribute(&vmm, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, cd) != CUDA_SUCCESS || !vmm)
        return false;
    CUmemAllocationProp pr = {};
    pr.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    pr.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    pr.location.id = cd;
    size_t g = 0;
    if (cuMemGetAllocationGranularity(&g, &pr, CU_MEM_ALLOC_GRANULARITY_MINIMUM) != CUDA_SUCCESS || !g) return false;
    if (!al_ndev_) {  // (as alloc_state's grant_devs: this card and its P2P peers, which write the x / xh / R rows of a TP batch)
        al_devs_[al_ndev_++] = dev_;
        if (comm_.p2p)
            for (int r = 0; r < p_.ngpu && al_ndev_ < 8; r++) {
                int can = 0;
                if (comm_.dev[r] != dev_ && cudaDeviceCanAccessPeer(&can, comm_.dev[r], dev_) == cudaSuccess && can)
                    al_devs_[al_ndev_++] = comm_.dev[r];
            }
    }
    bt_gran_ = g;
    return true;
}

// one physical chunk of sz bytes mapped at va (read / write for al_devs_), zeroed; false if any call fails (nothing left mapped)
static bool bt_map_chunk(int dev, CUdeviceptr va, size_t sz, const int* devs, int ndev, cudaStream_t st) {
    CUdevice cd;
    if (cuDeviceGet(&cd, dev) != CUDA_SUCCESS) return false;
    CUmemAllocationProp pr = {};
    pr.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    pr.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    pr.location.id = cd;
    CUmemGenericAllocationHandle h;
    if (cuMemCreate(&h, sz, &pr, 0) != CUDA_SUCCESS) { (void)cudaGetLastError(); return false; }
    if (cuMemMap(va, sz, 0, h, 0) != CUDA_SUCCESS) { cuMemRelease(h); (void)cudaGetLastError(); return false; }
    cuMemRelease(h);  // (the mapping keeps it)
    std::vector<CUmemAccessDesc> ad(ndev);
    for (int i = 0; i < ndev; i++) {
        ad[i].location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        ad[i].location.id = devs[i];
        ad[i].flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    }
    if (cuMemSetAccess(va, sz, ad.data(), ad.size()) != CUDA_SUCCESS) { cuMemUnmap(va, sz); (void)cudaGetLastError(); return false; }
    CUDA_CHECK(cudaMemsetAsync((void*)(uintptr_t)va, 0, sz, st));
    CUDA_CHECK(cudaStreamSynchronize(st));
    return true;
}

// a buffer of big_rows rows of rb bytes whose first base_rows rows are backed now; its bt region (expert-cache slots between big
// batches) from reg0_b to the backed rows' end, grown with them (bt_lazy_map)
char* Worker::bt_lazy_alloc(int kind, int base_rows, int big_rows, size_t rb, size_t reg0_b, bool reg) {
    const size_t g = bt_gran_;
    BtLazy z;
    z.kind = kind;
    z.rb = rb;
    z.tot_b = ((size_t)big_rows * rb + g - 1) / g * g;
    const size_t head = ((size_t)base_rows * rb + g - 1) / g * g;
    CUdeviceptr va = 0;
    if (cuMemAddressReserve(&va, z.tot_b, g, 0, 0) != CUDA_SUCCESS) {
        (void)cudaGetLastError();
        fprintf(stderr, "[flash] GPU%d: no address range for a big-batch buffer (%.0f MB)\n", dev_, z.tot_b / 1048576.0);
        qe_load_oom_exit("no device address range at load");
    }
    z.va = (char*)(uintptr_t)va;
    if (head && !bt_map_chunk(dev_, va, head, al_devs_, al_ndev_, st_)) {
        // the usual batch's rows do not fit: the same out-of-memory stop as dalloc (the load retry steps down as before)
        cuMemAddressFree(va, z.tot_b);
        dalloc_oom(head);
    }
    if (head) z.segs.push_back(head);
    z.map_b = head;
    z.reg0 = reg0_b;
    if (reg && (size_t)base_rows * rb > reg0_b) {
        z.reg = (int)bt_regs_.size();
        bt_regs_.push_back({z.va + reg0_b, (size_t)base_rows * rb - reg0_b});
    } else if (reg) {
        z.reg = -2;  // (a region once grown past reg0_b)
    }
    wbytes_ += head;
    allocs_.push_back({(void*)z.va, head});  // (the backed bytes: checksums / lend checks read only those; release frees tot_b)
    vmm_ranges_.push_back({(uintptr_t)z.va, z.segs});
    bt_lazy_.push_back(z);
    return z.va;
}

int Worker::moe_slot_need(int rows, int* need_c) const {
    // slot extension: the big batch's 2048-row MoE parts (k_moe_dn_q) need 2048 x 11 slot rows; [q4pf-moe1w] one rank holding every
    // layer: room for every slot of a big batch (FLASH_MOE_1WIN=0 off; default on in the Qwen4 build)
    if (rows <= pfbn_base_) { if (need_c) *need_c = 0; return 0; }
    int need = 2048 * (TOPK + 1) - moe_slot_rows_;
    if (need_c) *need_c = std::max(0, need);
#ifdef QE_Q35
    static const bool w1 = env_int("FLASH_MOE_1WIN", 1) != 0;
#else
    static const bool w1 = env_int("FLASH_MOE_1WIN", 0) != 0;
#endif
    if (w1 && p_.ngpu == 1 && p_.first() && p_.last()) need = std::max(need, rows * (TOPK + 1) - moe_slot_rows_);
    return std::max(0, need);
}

size_t Worker::bt_lazy_bytes(int rows) const {
    size_t b = 0;
    for (const BtLazy& z : bt_lazy_) {
        const int r = z.kind == 1 ? moe_slot_need(rows, nullptr) : rows;
        const size_t want = std::min(z.tot_b, ((size_t)r * z.rb + bt_gran_ - 1) / bt_gran_ * bt_gran_);
        if (want > z.map_b) b += want - z.map_b;
    }
    return b;
}

bool Worker::bt_lazy_map(int rows) {
    struct Done { size_t i, off, sz; };
    std::vector<Done> done;
    bool ok = true;
    for (size_t i = 0; i < bt_lazy_.size() && ok; i++) {
        BtLazy& z = bt_lazy_[i];
        const int r = z.kind == 1 ? moe_slot_need(rows, nullptr) : rows;
        const size_t want = std::min(z.tot_b, ((size_t)r * z.rb + bt_gran_ - 1) / bt_gran_ * bt_gran_);
        if (want <= z.map_b) continue;
        ok = bt_map_chunk(dev_, (CUdeviceptr)(uintptr_t)(z.va + z.map_b), want - z.map_b, al_devs_, al_ndev_, st_);
        if (ok) done.push_back({i, z.map_b, want - z.map_b});
    }
    if (!ok) {  // all or nothing: the parts mapped by this call go again
        for (const Done& d : done) cuMemUnmap((CUdeviceptr)(uintptr_t)(bt_lazy_[d.i].va + d.off), d.sz);
        return false;
    }
    for (const Done& d : done) {
        BtLazy& z = bt_lazy_[d.i];
        const int r = z.kind == 1 ? moe_slot_need(rows, nullptr) : rows;
        z.map_b += d.sz;
        z.segs.push_back(d.sz);
        wbytes_ += d.sz;
        for (auto& a : allocs_) if (a.first == (void*)z.va) a.second = z.map_b;
        for (auto& v : vmm_ranges_) if (v.first == (uintptr_t)z.va) v.second = z.segs;
        const size_t end = std::min(z.map_b, (size_t)r * z.rb);  // (the region ends at the rows the batch uses, as bt_buf's)
        if (z.reg >= 0) bt_regs_[z.reg].second = end - z.reg0;
        else if (z.reg == -2 && end > z.reg0) { z.reg = (int)bt_regs_.size(); bt_regs_.push_back({z.va + z.reg0, end - z.reg0}); }
    }
    return true;
}

void Worker::alloc_rows(int n, Bufs& b, int nb) {
    b.rows = n;
    const int n0 = n;
    if (nb > n) n = nb;  // batched rows: R and the MoE-half buffers (the chunk buffers below keep n0 rows)
    // rows past pfbn_base_ of the batch-sized buffers: borrowed from the expert cache (bt_buf; bt_row_bytes lists them)
    b.R = (float*)bt_buf(n, (size_t)RW * 4);
    if (n <= MAXM) b.R2 = (float*)dalloc((size_t)n * RW * 4);  // decode: ping-pong for the fused residual update
    b.inj = (float*)dalloc((size_t)n * HC * 4);
    b.hu = (float*)bt_buf(n, (size_t)HC * HCD_ROWS * 4);
    b.hss = (float*)dalloc((size_t)n * HC * 4);
    b.x = (bf16*)bt_buf(n, (size_t)H * 2);
    b.xh = (__half*)bt_buf(n, (size_t)H * 2);
    {  // in-projection rows (DeltaNet [q k v z] / QSA [q gate k v]) and out-projection inputs of this card's heads
        const int vl = p_.v1 - p_.v0, kl = p_.k1 - p_.k0, ql = p_.q1 - p_.q0;
        projw_ = std::max({9216, 2 * kl * DK + 2 * vl * DV, NQ * HD + ql * HD + 2 * NKV * HD});  // 3 cards: 9216
        outw_ = std::max({2048, vl * DV, ql * HD});                                            // 3 cards: 2048
    }
    {  // the mixer chunk's scratch in one block (gates, proj, proj2, yd, qbuf): the MoE half of a batch runs after every
       // mixer chunk of the layer, so its slot buffer (k_moe_dn_q) lives in the same block (moe_slots_)
        // qbuf: QSA q / k rows ((NQ + 4) x HD) or the DeltaNet conv output of this card's heads (2 kl DK + vl DV
        // channels: 10240 on a 1-rank pipeline stage, more than the QSA rows' 7168)
        const int dch = 2 * (p_.k1 - p_.k0) * DK + (p_.v1 - p_.v0) * DV;
        const size_t sg = (size_t)n0 * RW * 4, sp = (size_t)n0 * projw_ * 4,
                     sq = (size_t)n0 * std::max((NQ + 4) * HD, dch) * 4;
        char* blk = (char*)dalloc(3 * sg + sp + sq);
        b.gates = (float*)blk;
        b.proj = (float*)(blk + sg);
        b.proj2 = (float*)(blk + sg + sp);
        b.yd = (float*)(blk + 2 * sg + sp);
        b.qbuf = (float*)(blk + 3 * sg + sp);
        moe_slots_ = (__half*)blk;
        moe_slot_rows_ = (int)((3 * sg + sp + sq) / ((size_t)H * 2));
        // [q4pf-pfm-lend] one rank, chunks of more than kLendRows rows: the block's bytes past a kLendRows-row block go to
        // the expert cache between prefills (bt region; prefills with chunks of more than kLendRows rows take it back)
        // (decode uses the first MAXM rows of every sub-buffer of this block (dec_ = pfb_): each sub-buffer keeps its first
        // kLendRows rows, only the tails are lent; the first version lent the block's tail past 512 rows' worth of
        // bytes, i.e. proj2 / yd / qbuf whole, which decode wrote over cached expert groups: non-finite decode steps)
        if (pfm_lend_on() && n0 > kLendRows) {
            const size_t subs[5][2] = {{0, sg}, {sg, sp}, {sg + sp, sg}, {2 * sg + sp, sg}, {3 * sg + sp, sq}};  // gates proj proj2 yd qbuf
            lend_own_.push_back({(uintptr_t)blk, 0});
            for (auto& sb : subs) {
                const size_t own = sb[1] / n0 * kLendRows;
                lend_sub_.push_back({(uintptr_t)(blk + sb[0]), own, "mixer scratch sub-buffer, own rows"});
                bt_regs_.push_back({blk + sb[0] + own, sb[1] - own});
            }
            lend_rows_ = kLendRows;
        }
    }
    b.ah = (__half*)dalloc((size_t)n0 * outw_ * 2);
    b.ab = (bf16*)dalloc((size_t)n0 * outw_ * 2);
    b.part = (float*)bt_buf(n, (size_t)H * 4);
    b.y = (float*)bt_buf(n, (size_t)H * 4);
    b.rlog = (float*)bt_buf(n, (size_t)4 * RROWS * 4);
    b.pler = (bf16*)bt_buf(n, (size_t)H * 2);
    b.pleh = (__half*)dalloc((size_t)n0 * H * 2);
    b.gsel = (int*)dalloc((size_t)n * TOPK * 4);
    b.gw = (float*)dalloc((size_t)n * TOPK * 4);
    b.gsh = (float*)dalloc((size_t)n * 4);
    n = n0;
    if (has_mtp_) {
        // MTP scratch aliases trunk buffers that are free while the MTP block runs
        b.Rm = (float*)dalloc((size_t)n * RW * 4);
        if (n <= MAXM) b.Rm2 = (float*)dalloc((size_t)n * RW * 4);
        b.Rsave = (float*)dalloc((size_t)n * RW * 4);
        b.mtp_en = (bf16*)dalloc((size_t)n * H * 2);
        b.mtp_hn = (bf16*)dalloc((size_t)n * RW * 2);
        b.mtp_fe = (float*)dalloc((size_t)n * H * 4);
        b.mtp_fh = b.yd;  // [n * 4][2560] floats = [n][10240]
    }
}

void Worker::use(const Bufs& b) {
    R_ = b.R; R2_ = b.R2; Rm2_ = b.Rm2; inj_ = b.inj; hu_ = b.hu; hss_ = b.hss; gates_ = b.gates; x_ = b.x; xh_ = b.xh; proj_ = b.proj;
    proj2_ = b.proj2; ah_ = b.ah; ab_ = b.ab; part_ = b.part; y_ = b.y; qbuf_ = b.qbuf; rlog_ = b.rlog; yd_ = b.yd;
    pler_ = b.pler; pleh_ = b.pleh; gsel_ = b.gsel; gw_ = b.gw; gsh_ = b.gsh; Rm_ = b.Rm; Rsave_ = b.Rsave;
    mtp_en_ = b.mtp_en; mtp_hn_ = b.mtp_hn; mtp_fe_ = b.mtp_fe; mtp_fh_ = b.mtp_fh;
    brows_ = b.rows;
}

int Worker::idx_seg_smem() const {
    return (int)((idx_seg_gm_ ? std::max(idx_seg_smem_cap_, IDX_SMALL) : std::max(idx_seg_s_ * IDX_TOPB, IDX_SMALL)) * 4);
}
// [review L3] alloc_state's sizing lines are collected per pass and printed once the pass is final (a pass the D3 gate
// discards printed a pool and a lend band that the run never had)
static void plog_add(std::string& s, const char* fmt, ...) {
    char buf[1024];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof buf, fmt, ap);
    va_end(ap);
    s += buf;
}
void Worker::alloc_state() {
    const double mem_w0 = wbytes_ / 1e9;  // [q4cp] memory split (FLASH_MEM_SPLIT=1)
    CUDA_CHECK(cudaSetDevice(dev_));
    small_abort_point();  // ([q4-two-small-r2fix] review L1)
    // [q4-d3off-kvgrow] the pool sizing below runs twice when the D3 gate (set_d3_gate, D3 starts only) turns D3 off
    // before the pool exists: the C workers' hold is freed then and the second pass sizes the pool with that memory
  std::string plog;
  for (int d3pass = 0;; d3pass++) {
    plog.clear();
    al_ndev_ = 0;
    // the devices the VMM mappings (big-batch tails, stage band) grant access to: this card and its P2P peers, once
    // (i74: the stage band alone, e.g. FLASH_PFB_BIG=4096 with no big-batch tails, mapped with an empty access list:
    // cuMemSetAccess failed and the start aborted in alloc_full)
    auto grant_devs = [&]() {
        if (al_ndev_) return;
        al_devs_[al_ndev_++] = dev_;
        if (comm_.p2p)
            for (int r = 0; r < p_.ngpu && al_ndev_ < 8; r++) {
                int can = 0;
                if (comm_.dev[r] != dev_ && cudaDeviceCanAccessPeer(&can, comm_.dev[r], dev_) == cudaSuccess && can)
                    al_devs_[al_ndev_++] = comm_.dev[r];
            }
    };
    // owned KV rows for max_ctx positions
    const int periods = (max_ctx_ + p_.period - 1) / p_.period;
    rows_ = srows_ = periods * p_.own;
    lbc_ = srows_ / IDX_R;  // [q35-rev-m1] the indexer's local blocks of one context (a larger KV pool: below)
#ifdef QE_Q35
    // [q35-kvauto] 2+ cards (TP, KV in VRAM; user 2026-12-04): the pool takes the VRAM left after every routed expert group
    // of this rank is resident, never below the context's periods (one card: unchanged). FLASH_KV_AUTO=0 off;
    // FLASH_KV_AUTO_RESERVE_MB: kept for the state, buffers and rings allocated after the pool (default 4096: 3072 left 0.7 GB of experts host-backed in the server, 16 slots)
    if (p_.ngpu >= 2 && !p_.pp() && !kv_ram_mode() && !ec_defer_l_.empty() && env_int("FLASH_KV_AUTO", 1)) {
        kv_auto_ = true;
        long long ng = 0;
        for (int k = 0; k < (NE + 1) * NGRP; k++) ng += p_.gcard[k] == p_.rank;
        const double exp_b = (double)ng * ec_defer_l_.size() * GRP_BYTES + (double)ec_defer_l_.size() * (2 << 20);
        const double resv = (env_double("FLASH_KV_AUTO_RESERVE_MB", 4096.0) + load_margin().total_mb) * 1048576.0;
        const double per = (kv_ram_tok_bytes() + (double)KV_LAYERS * IDX_HD * 2 / IDX_R) * p_.own;  // bytes per period
        const double avail = ((double)free_bytes() - exp_b - resv) * card_share_;
        int pa = (int)std::min(avail / per, (double)(1 << 20) / p_.period * 8);
        // [win-d3-pool] no peer access (Windows / WDDM keeps ~1 GB more per card): the pool comes out ~0.9 GB smaller than
        // with P2P, and the D3 band of a 262K C-worker context (178 MB per K / V array) then misses the lend rule below (at
        // most 9/10 of an array), so D3 stopped at 224K. Grow the pool to the smallest size whose arrays lend the band,
        // out of the reserve, at most FLASH_CP_POOL_BORROW_MB (default 1024; 0 = off). P2P cards: unchanged
        if (!comm_.p2p && pp_lend_want(dev_)) {
            int narr = has_mtp_ ? 2 : 0;
            for (auto& L : L_) narr += L.full ? 2 : 0;
            const double arr_per = (double)p_.own * NKV * kv_hb();  // one K / V array's bytes per period
            const double cap = std::max(0.0, env_double("FLASH_CP_POOL_BORROW_MB", 1024.0)) * 1048576.0;
            if (narr && arr_per > 0 && cap > 0) {
                const double g = 2.0 * 1048576.0;
                const double band = std::ceil((double)pp_lend_want(dev_) / narr / g) * g;  // (as the lend rounds it)
                const int pb = (int)std::ceil((band + g) / 0.9 / arr_per) + 1, base = std::max(pa, periods);
                if (pb > base && (pb - base) * per <= cap) {
                    plog_add(plog, "[flash] GPU%d KV pool: %d -> %d periods so the D3 band (%.0f MB per K / V array) fits the "
                            "pool without peer access (%.2f GB of the reserve; FLASH_CP_POOL_BORROW_MB)\n", dev_, base, pb,
                            band / 1048576.0, (pb - base) * per / 1e9);
                    pa = pb;
                } else if (pb > base)
                    plog_add(plog, "[flash] GPU%d KV pool: the D3 band needs %d periods, %.2f GB more than the reserve may lend "
                            "(FLASH_CP_POOL_BORROW_MB %.0f)\n", dev_, pb, (pb - base) * per / 1e9, cap / 1048576.0);
            }
        }
        if (pa > periods) {
            rows_ = srows_ = pa * p_.own;  // (lbc_ stays the context's: a row never sees more than max_ctx_ positions)
            plog_add(plog, "[flash] GPU%d KV pool (2+ cards: sized from the VRAM left after full expert residency): %d periods = "
                    "%lld tokens (context %d), %.2f GB\n", dev_, pa, (long long)pa * p_.period, max_ctx_, pa * per / 1e9);
        } else
            plog_add(plog, "[flash] GPU%d KV pool: %d periods = %lld tokens (the context's; full expert residency leaves no "
                    "room for more)\n", dev_, periods, (long long)periods * p_.period);
    }
#endif
    // KV streaming (FLASH_KV_STREAM=1): the pool of FLASH_KV_STREAM_CTX positions (default 1M) lives in host memory,
    // VRAM keeps the indexer keys of the pool + a block cache of FLASH_KV_CACHE_BLOCKS blocks of 4 rows per layer
    kvs_ = kv_ram_mode();
    // (the RAM pool's lazy pinning, block cache and expert-cache tails are sized per card for all 13 KV layers; a stage
    // holds a few of them: not validated yet)
    CHECK(!(kvs_ && p_.pp()), "flash: FLASH_KV=ram is not supported with pipeline stages (FLASH_PAR=pp / pp_prefill) yet; use FLASH_KV=vram");
    if (kvs_) {
        // the pool (all conversations together) in host RAM: FLASH_KV_RAM_TOKENS (e.g. 10M) as the host-RAM plan fits it
        // (memory_budget.h: next to the experts and the n-gram table, within MemAvailable - margin at start), and as a last
        // guard at most what the host can pin next to the margin now (memory_host.h; shared by the cards, 3/4 of the headroom)
        const long long asked = std::max<long long>(max_ctx_, kv_ram_tokens());
        const long long want = g_kv_ram_plan >= 0 ? std::max<long long>(max_ctx_, std::min(asked, g_kv_ram_plan)) : asked;
        if (want < asked && p_.rank == 0)
            plog_add(plog, "[flash] KV in RAM: %.2fM tokens asked, %.2fM tokens planned (host RAM plan: next to the experts and the "
                    "n-gram table within MemAvailable - margin)\n", asked / 1e6, want / 1e6);
        const double per_tok = kv_ram_tok_bytes() * p_.own / p_.period;  // host bytes per position on a card
        // (less what the other load threads' pins in flight have not touched yet: MemAvailable does not lack it yet)
        static const long long cap_tok = (long long)(0.75 * std::max(0.0, (double)qe_hostmem::headroom(true) -
                                                                       (double)qe_hostmem::pin_untouched().load()) / p_.ngpu / per_tok);
        long long pc = std::max<long long>(max_ctx_, std::min(want, cap_tok));
        // 16384 (was 8192): a lone 262K prompt on 2 GPUs 111-139 s -> 57 s (VRAM mode 58 s); entries beyond the active
        // contexts stay with the expert cache (set_kv_active), so the size costs VRAM only while long contexts run.
        // During decode (and short prefills < 256 rows), cap active KV block cache at kvs_dec_P_ (default 2048 blocks,
        // scaling with active seqs) to keep ~775 MB/card (+3,100 W8A16 EC slots) in the expert cache; big prefills
        // expand to full kvs_P_. Cap device K/V backing array at kvs_dev_rows_ (<= 262144 rows) so 2M context keeps
        // identical static expert VRAM residency to 1M instead of doubling L.kc/L.vc to 6.98 GB/card.
        kvs_P_ = std::min(srows_ / IDX_R, env_int("FLASH_KV_CACHE_BLOCKS", 16384));
        kvs_dec_P_ = std::min(kvs_P_, kv_cache_dec_blocks(kvs_P_));
        kvs_dev_rows_ = std::min(srows_, std::max(kvs_P_ * IDX_R, env_int("FLASH_KV_DEV_ROWS", 262144)));
        if (pc < want && p_.rank == 0)
            plog_add(plog, "[flash] KV in RAM: %.2fM tokens (%.1f GB) requested, %.2fM tokens (%.1f GB) fit the host (MemAvailable %.1f GB, margin %.1f GB): pool capped\n",
                    want / 1e6, want * kv_ram_tok_bytes() / 1e9, pc / 1e6, pc * kv_ram_tok_bytes() / 1e9, qe_hostmem::available() / 1e9, qe_hostmem::margin() / 1e9);
        if (p_.rank == 0)
            plog_add(plog, "[flash] KV in RAM: %.2fM tokens = ~%.1f GB pinned (all conversations together), max %d per conversation; "
                    "VRAM: %.0f MB indexer keys + %.0f MB block cache (%d decode / %d prefill blocks, %d dev rows) per card\n",
                    pc / 1e6, pc * kv_ram_tok_bytes() / 1e9, max_ctx_, pc * (double)KV_LAYERS * IDX_HD * 2 / IDX_R * p_.own / p_.period / 1e6,
                    kvs_P_ * IDX_R * kv_ram_tok_bytes() / 1e6, kvs_dec_P_, kvs_P_, kvs_dev_rows_);
        if (pc > 2000000000LL / p_.own * p_.period / 4) pc = 2000000000LL / p_.own * p_.period / 4;  // int rows / blocks
        rows_ = (int)((pc + p_.period - 1) / p_.period) * p_.own;
        // FLASH_KV_RAM_LAZY=1: pin as the pool fills (needs registered host memory at its host address on the device);
        // default: the whole pool pinned at start, so cudaHostRegister stays out of running steps (it never runs
        // next to the step's spin-wait kernels)
        int hp = 0;
        CUDA_CHECK(cudaDeviceGetAttribute(&hp, cudaDevAttrCanUseHostPointerForRegisteredMem, dev_));
        kvh_lazy_ = hp && env_int("FLASH_KV_RAM_LAZY", 0);
        kvh_slab_ = 64 * p_.own;  // 64 periods: 98,304 positions on 3 cards (443 MB per card)
    }
    {  // FLASH_PFB: rows of a batched prefill (multiple of PFM; <= PFM: chunk by chunk)
        // FLASH_PFB: the batch whose buffers are always there (2048 = the server chunk); FLASH_PFB_BIG (0 off): larger
        // batches. Their rows up to 4096 (pfbn_mid_) are own memory that is expert-cache slots between big batches
        // (bt_regs_, taken by a big batch and refilled with the same groups after it); the rows past it share the
        // physical memory of the KV arrays' tails (FLASH_PFB_ALIAS, KV in VRAM; see engine.h al_*), so neither costs
        // static expert residency. Default on 2 cards with the alias 8192 (Qwen4) / 10240 (Flash-Next, [ws3-pfb10k] below)
        // (2-GPU prefill is bound by the ring copies of host-backed groups: fewer, bigger batches; 10K -21 %, 90K -7 %
        // for 8192), 4096 otherwise (3 cards: the 512 MB ring
        // holds a layer's cold groups, no gain from 8192). FLASH_PFB_ALIAS=0: the old own-memory tails (8192 on 2 cards
        // then cost ~880 static groups per card, agent c=8 -1.2 %)
        const int v = env_int("FLASH_PFB", 2048);
        // + one chunk: a short tail joins the last batch. At most 32 chunks in all: the per-chunk masks (block selection,
        // per-row attention) are 32-bit (a 33-chunk batch shifted by 32: undefined)
        auto rows_of = [](int r) { return flash_pp::batch_buf_rows(r, PFM); };
        bool al = !kvs_ && env_int("FLASH_PFB_ALIAS", 1) != 0 && arena_.empty();  // (a stage on the band: no alias of its own)
        if (al) {
            CUdevice cd;
            int vmm = 0;
            CUmemAllocationProp pr = {};
            pr.type = CU_MEM_ALLOCATION_TYPE_PINNED;
            pr.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
            size_t g = 0;
            al = cuDeviceGet(&cd, dev_) == CUDA_SUCCESS &&
                 cuDeviceGetAttribute(&vmm, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, cd) == CUDA_SUCCESS && vmm;
            pr.location.id = cd;
            al = al && cuMemGetAllocationGranularity(&g, &pr, CU_MEM_ALLOC_GRANULARITY_MINIMUM) == CUDA_SUCCESS && g > 0;
            al_gran_ = al ? g : 0;
        }
        // (pipeline stages: 8192 too; the driver picks the micro-batch up to it, exchange_pp_plan.h pick_microbatch)
        // slow host link (probe_host_link), 2 cards: 16384 (each pass restages ~15 GB of host-backed experts per card; at
        // 3.3 GB/s one pass ~4.9 s whatever its rows: 10K 10.0 -> 5.2 s)
        const double slow = env_double("FLASH_PFB_SLOW_GBPS", 8.0);
        const bool slow_link = p_.ngpu == 2 && g_host_link_gbps > 0 && g_host_link_gbps < slow;
        // [q4cp-tp] a context-parallel worker on the band (full layers): 8192-row batches (the peer half is staged once
        // per batch: 10K as 2 x 5184 rows 0.515 vs 4 x 2624 0.680 s, dev)
        const bool cpw = !arena_.empty() && p_.first() && p_.last() && p_.ngpu == 1;
        // [ws3-pfb10k] Flash-Next build, 2 TP cards (not pipeline stages): 10240 (10K prefill +22 % without P2P, +11 % with
        // P2P, 90K flat; 4 fewer device expert groups per card). Not bit-exact: another prefill split (md5
        // equal on the gate prompts, differs on a 10,296-token flash_run prompt; 2-card KL in the release tests).
        // Qwen4 (QE_Q35) keeps 8192
#ifdef QE_Q35
        constexpr int big2 = 8192;
#else
        constexpr int big2 = 10240;
#endif
        int vb = env_int("FLASH_PFB_BIG", slow_link ? 16384 : cpw ? 8192 : !arena_.empty() ? 4096 :
                                          p_.ngpu == 2 && !p_.pp() && al ? big2 : (p_.ngpu == 2 || p_.pp()) && al ? 8192 : 4096);
        // [q4cp-tp-bug1] a context-parallel worker (views, full layers) whose TP rank could not lend it a band runs the
        // big batches on its own KV tails: with 8192-row batches that faulted (illegal address in its second batch, the
        // peer pushing into it). Clamped to the base batch, with a log line
        // (review M1: also FLASH_CP=1's one-card workers: the KV-tail alias is mapped for this card only, the peer's
        // pushes into it fault)
        static const bool cpenv = env_int("FLASH_CP", 0) != 0;
        if ((views() || cpenv) && p_.first() && p_.last() && p_.ngpu == 1 && arena_.empty() && vb > 4096) {
            plog_add(plog, "[flash] GPU%d context-parallel worker without a band in the TP rank's KV arrays (pool too small to lend): "
                    "prefill batches clamped to 4096 rows (FLASH_PFB_BIG %d ignored)\n", dev_, vb);
            vb = 4096;
        }
#ifdef QE_Q35
        // [disk-tier-r5b] one disk pass per prompt: with the disk tier likely on (dt_pf_candidate), batches of FLASH_DISK_PFB rows
        // (default 8192) in own memory (no KV-tail alias: a small card's K / V arrays are far too short for it), rows past the base
        // batch lent to the expert cache between big batches as usual. Each layer's experts are then read from the disk once per
        // 8K prompt instead of once per 4,096-row batch (8 GB card / 16 GB host, same session: 15,557 -> 8,036 experts read)
        // [disk-tier-r5bfix] (review H1 / M1 / M2) the rows past the usual batch are only reserved here (bt_lazy_alloc) and backed
        // after the expert budget once dt_decide turned the tier on (dt_pf_settle, capped to what is free above the margin); no VMM:
        // no big disk batches
        if (!env_set("FLASH_PFB_BIG") && p_.ngpu == 1 && dt_pf_candidate()) {
            const int db = env_int("FLASH_DISK_PFB", 8192);
            if (db > std::max(v, vb) && bt_lazy_ok()) {
                dpf_back_ = rows_of(std::max(v, vb));
                vb = db;
                al = false;
                plog_add(plog, "[flash] GPU%d disk tier likely (host RAM short): prefill batches up to %d rows reserved (one disk pass "
                        "per prompt), backed only if the tier turns on; %d rows otherwise\n", dev_, rows_of(vb), dpf_back_);
            }
        }
#endif
        if (slow_link && p_.rank == 0 && !env_set("FLASH_PFB_BIG"))
            plog_add(plog, "[flash] slow host link (%.1f GB/s < FLASH_PFB_SLOW_GBPS %.1f): prefill batches up to 16384 rows\n", g_host_link_gbps, slow);
        pfbn_base_ = rows_of(v);
        pfbn_ = vb > v ? rows_of(vb) : pfbn_base_;
        // [q4pf-pfm-lend] own rows of the batch-sized buffers: the rows of a 512-row-chunk base batch (every prefill with
        // chunks of > 512 rows takes the rest back, lend_take); else pfbn_base_
        bt_own_ = pfm_lend_on() && PFM > kLendRows ? std::min(pfbn_base_, std::max(PFM, v) + kLendRows) : pfbn_base_;
        pfbn_mid_ = al ? std::min(pfbn_, std::max(pfbn_base_, rows_of(4096))) : pfbn_;
        if (pfbn_ > pfbn_mid_) {
            // chunks the buffer tails need, spread evenly over the K / V arrays' ends (KV fills every array from row 0)
            const size_t g = al_gran_;
            size_t need = 0;
            for (size_t rb : bt_row_bytes()) {
                const size_t head = ((size_t)pfbn_mid_ * rb + g - 1) / g * g, tot = (size_t)pfbn_ * rb;
                if (tot > head) need += (tot - head + g - 1) / g;
            }
            int narr = has_mtp_ ? 2 : 0;
            for (auto& L : L_) narr += L.full ? 2 : 0;
            const size_t asz = (size_t)rows_ * NKV * kv_hb(), vasz = (asz + g - 1) / g * g;
            const size_t per = narr ? (need + narr - 1) / narr : 0;
            al_arr_ = per * g;
            al_off_ = vasz - al_arr_;
            grant_devs();
            // a small pool: no alias, no rows past mid. FLASH_PFB_ALIAS_FRAC (default 0.5): the share of each K / V array the
            // big-batch tails may take (more: bigger batches, usable only while the KV rows end below the rest; the slow-link
            // case wants fewer, bigger passes: 2 cards at 3.3 GB/s restage 14-16 GB per pass)
            static const double afrac0 = std::clamp(env_double("FLASH_PFB_ALIAS_FRAC", 0.5), 0.05, 0.95);
            // 4-bit KV ([qfn-kv4-real] review L4): the arrays are half the FP8 size while the batch tails are not, so the
            // share is taken of the FP8-equivalent bytes (at most 0.95 of the array): the same batch sizes as FP8 at the
            // same context; the big batches are used while the KV rows end below (1 - share) of the pool (al_room)
            const double afrac = std::min(0.95, afrac0 * (double)HD / (double)kv_hb());
            if (!narr || (double)al_arr_ > afrac * (double)vasz) {
                // [q4-two-small-r3] two small cards with the disk tier likely on (dt_pf_candidate, the same on both ranks): the tails
                // are too short for the alias, so the big batch takes own memory instead (one disk pass per 8K prompt, as R5b on one
                // card); restored to the mid rows if the tier stays off (dpf_back_)
                bool own = false;
#ifdef QE_Q35
                // ([disk-tier-r5bfix] reserved here, backed after the budget once the tier is on, as on one card: dt_pf_settle)
                own = p_.ngpu == 2 && !env_set("FLASH_PFB_BIG") && env_int("FLASH_DISK_PFB", 8192) > 0 && dt_pf_candidate() && bt_lazy_ok();
#endif
                if (narr && p_.rank == 0)
                    plog_add(plog, "[flash] big prefill batches of %d rows need %.0f MB of each K / V array's %.0f MB tail (more than "
                            "FLASH_PFB_ALIAS_FRAC %.2f): %s\n", pfbn_, al_arr_ / 1048576.0, vasz / 1048576.0, afrac,
                            own ? "own memory reserved, backed only if the disk tier turns on (one disk pass per prompt)" :
                                  ("" + std::to_string(pfbn_mid_) + " rows").c_str());
                al_arr_ = 0;
                if (own) {
                    pfbn_ = std::max(pfbn_, rows_of(env_int("FLASH_DISK_PFB", 8192)));  // ([disk-tier-r5bfix] FLASH_DISK_PFB on two cards too)
                    dpf_back_ = pfbn_mid_;
                    pfbn_mid_ = pfbn_;
                } else {
                    pfbn_ = pfbn_mid_;
                }
            }
        }
    }
    lend_arr_ = lend_off_ = 0;
    if (p_.ngpu >= 2 && !p_.pp() && !kvs_ && al_gran_) {  // [q4pp-lend] the stage band of this card (set_pp_lend)
        const size_t want = pp_lend_want(dev_);
        int narr = has_mtp_ ? 2 : 0;
        for (auto& L : L_) narr += L.full ? 2 : 0;
        if (want && narr) {
            grant_devs();
            const size_t g = al_gran_, asz = (size_t)rows_ * NKV * kv_hb(), vasz = (asz + g - 1) / g * g;
            const size_t per = ((want + narr - 1) / narr + g - 1) / g * g;
            // [q35-dfl-ctx] the band fits only without the big-batch tails (a pool a little smaller than the one the
            // band was sized for, e.g. the DFlash2 drafter's 0.23 GB per card: 850K instead of 891K tokens, 178 + 16 MB
            // per array of 208 MB): the band wins (long prompts take D3 then; big TP batches only served prompts the
            // band now takes, or ran while D3 was busy) and the batches stay at pfbn_mid_ rows (FLASH_CP_LEND_TAILS=0: as before)
            // [q35-dfl-rev M3] Qwen4 builds with the drafter loaded only (FLASH_DFLASH=0 and the other models: the old rule)
#ifdef QE_Q35
            static const bool lend_first = env_int("FLASH_CP_LEND_TAILS", 1) != 0;
            // [q35-dfl-rev2 L1] dfl_want_ (the same on every rank), not dfl_: a drafter that failed to allocate on one
            // rank (dropped on all by dfl_agree) must not leave the ranks with different band / tails choices
            // [win-d3-pool] without peer access the band wins with or without the drafter (the pool was grown for the band
            // alone, above)
            if (lend_first && (dfl_want_ || !comm_.p2p) && al_arr_ && per + al_arr_ > vasz * 9 / 10 && per <= vasz * 9 / 10) {
                plog_add(plog, "[flash] GPU%d KV pool: the prefill-stage band (%.0f MB per array of %.0f MB) replaces the big-batch "
                        "tails (%.0f MB): prefill batches of %d rows\n", dev_, per / 1048576.0, vasz / 1048576.0, al_arr_ / 1048576.0, pfbn_mid_);
                al_arr_ = 0;
                pfbn_ = pfbn_mid_;
            }
#endif
            if (per + al_arr_ <= vasz * 9 / 10) {
                lend_arr_ = per;
                lend_off_ = vasz - al_arr_ - per;
                if (p_.rank == 0 || true)
                    plog_add(plog, "[flash] GPU%d KV pool: %.2f GB of the K / V arrays lendable to the prefill stage (%.0f MB per array, "
                            "from %.0f %% of the pool's rows up)\n", dev_, (double)per * narr / 1e9, per / 1048576.0, 100.0 * lend_off_ / vasz);
            } else {
                plog_add(plog, "[flash] GPU%d KV pool too small to lend %.2f GB to the prefill stage (%.0f MB per array of %.0f MB)\n",
                        dev_, want / 1e9, per / 1048576.0, vasz / 1048576.0);
            }
        }
    }
    // [q4-d3off-kvgrow] D3: the fit check after the load (qe_create, FLASH_CP_FIT) refuses D3 when the band is not in the KV
    // pool and the card has no band-sized room left beside it. With the pool sized from the VRAM left ([q35-kvauto]) that
    // room never remains (the pool or the expert budget takes it), so a band that does not fit the pool decides D3 here,
    // before any K / V exists: every rank reports, and when one cannot lend, the gate frees the holds and the pool is
    // sized again with that memory (no restart). Without [q35-kvauto] the check after the load decides, as before
    if (d3pass == 0 && s_d3_gate_) {
        const bool fit = lend_arr_ > 0 || !kv_auto_;
        if (s_d3_gate_(s_d3_ctx_, dev_, fit)) {
            set_pp_lend(dev_, 0);
            lend_arr_ = lend_off_ = 0;
            continue;
        }
    }
    break;
  }
    fputs(plog.c_str(), stderr);
    const int vl = p_.v1 - p_.v0, kl = p_.k1 - p_.k0;
    const int ch = 2 * kl * DK + vl * DV;
    for (auto& L : L_) {
        if (!L.here) continue;
        if (L.full) {
            alloc_full(L);
        } else {
            L.S = (float*)dalloc((size_t)vl * DK * DV * 4);
            L.conv_hist = (float*)dalloc((size_t)3 * ch * 4);
            L.conv_pend = (float*)dalloc((size_t)MAXP * ch * 4);
            L.rec_pend = (float*)dalloc((size_t)2 * MAXP * vl * DREC * 4);
        }
        if (L.ple_conv) {
            L.ple_hist = (float*)dalloc((size_t)9 * RW * 4);
            L.ple_pend = (float*)dalloc((size_t)MAXP * RW * 4);
        }
    }
    stepc_ = (unsigned*)dalloc(4);
    if (p_.pp()) {  // pipeline stage: the decode rows' hand-off staging (prefill rows go straight into the batch R)
        pp_din_ = (float*)dalloc((size_t)MAXM * RW * 4);   // (batched steps: up to MAXM rows of a sequence group)
        pp_dout_ = (float*)dalloc((size_t)MAXM * RW * 4);
        const size_t rows = (size_t)std::max(pfbn_, MAXM);
        // P2P receive buffers (the previous stage copies its rows straight here), before the expert budget takes the card
        // (FLASH_PP_RX_ROWS, default 4608 = 4096 + one chunk: 2 x 189 MB fp32 instead of 2 x 356 MB at the 8704-row
        // batch buffers; the driver keeps P2P micro-batches within it)
        // 2 stages: 8192 + 512 rows (2 x 356 MB), so the big micro-batches the 2-card stages want (host-backed experts
        // re-read per batch) go peer-to-peer too; more stages hold few host-backed groups and keep 4096 + 512 (the extra
        // 334 MB per stage cost 3 cards 5 % at 10K in resident experts)
        pp_rx_rows_ = std::min<int>((int)rows, std::max(PFM + MAXM, env_int("FLASH_PP_RX_ROWS", (p_.nstage <= 2 ? 8192 : 4096) + PFM)));
        if (pp_rx_want_ && !p_.first())
            for (auto& b : pp_rx_) b = arena_.empty() ? dalloc((size_t)pp_rx_rows_ * pp_rowb()) : arena_map((size_t)pp_rx_rows_ * pp_rowb(), false);
        if (pp_hop16()) {
            if (!p_.first()) pp_wire_in_ = (bf16*)dalloc(rows * RW * 2);
            if (!p_.last()) pp_wire_out_ = (bf16*)dalloc(rows * RW * 2);
        }
        mkstream(&hopst_, cudaStreamNonBlocking, 0);
        CUDA_CHECK(cudaEventCreateWithFlags(&hev_fork_, cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&hev_join_, cudaEventDisableTiming));
        hev_in_.resize(pfbn_ / PFM + PFSEG_MAX);
        for (auto& e : hev_in_) CUDA_CHECK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
    }
    if (env_int("FLASH_SELWIN", 0)) {  // KV streaming gate counters (k_sel_win)
        const size_t lb = srows_ / IDX_R;
        sw_stamp_ = (unsigned*)dalloc((size_t)(LAYERS + 1) * lb * 4);
        CUDA_CHECK(cudaMemset(sw_stamp_, 0, (size_t)(LAYERS + 1) * lb * 4));
        sw_cid_ = (unsigned*)dalloc((LAYERS + 1) * 4);
        CUDA_CHECK(cudaMemset(sw_cid_, 0, (LAYERS + 1) * 4));
        sw_c_ = (unsigned long long*)dalloc(2 * 16 * 8);
        CUDA_CHECK(cudaMemset(sw_c_, 0, 2 * 16 * 8));
    }
    coldcnt_ = (unsigned*)dalloc(4);
    rfcnt_ = (unsigned*)dalloc(4);
    rfpart_ = (float*)dalloc((size_t)RF_SPLIT * RF_TILES * 32 * 4 * 4);

    if (env_str("FLASH_STATS")) {
        for (auto& L : L_) if (L.here) L.stats = (int*)dalloc(NE * 4);
        if (has_mtp_) mtp_.stats = (int*)dalloc(NE * 4);
    }
    pf_ehits_ = (int*)dalloc((size_t)LAYERS * NE * 4);
    CUDA_CHECK(cudaMemset(pf_ehits_, 0, (size_t)LAYERS * NE * 4));
    if (env_str("FLASH_RTRACE") && p_.rank == 0) rtrace_alloc();  // [disk-tier-r1] routing trace ring (host-mapped)
    if (has_mtp_) {
        alloc_full(mtp_);
        Rmin_ = (float*)dalloc((size_t)RW * 4);
    }
    if (kv4_) {
        // 4-bit keys are widened in natural units, so k_qsa_pfsel's fp16 Q.K chains (QKH) sum partial logits q.k / 16 (FP8
        // keeps them ~0.57 amax_k smaller). Bound by construction: after RMSNorm x (1 + w) a row has |x|_2 <= 16 W
        // (W = max |1 + w| of its norm; RoPE and the rotation keep the norm), so |q / 16|_2 <= Wq; a dequantised key group
        // has every |value| <= its absmax x 1.002 (fp16 scale + value roundings), so |k^|_2 <= sqrt(32) x 1.002 x 16 Wk
        // = 90.7 Wk; any partial chain (Cauchy-Schwarz over a subset of dims) <= 90.7 Wq Wk. QKH stays on while that is
        // below 65,504 / 1.01 (fp16 sum rounding), i.e. Wq Wk < 715, for every QSA layer of this worker (+ MTP)
        double worst = 0;
        auto wmax = [&](const bf16* w) {
            std::vector<bf16> h(HD);
            CUDA_CHECK(cudaMemcpy(h.data(), w, HD * 2, cudaMemcpyDeviceToHost));
            double m = 0;
            for (auto& v : h) m = std::max(m, std::fabs(1.0 + (double)__bfloat162float(v)));
            return m;
        };
        for (auto& L : L_)
            if (L.here && L.full && L.q_norm && L.k_norm) worst = std::max(worst, wmax(L.q_norm) * wmax(L.k_norm));
        if (has_mtp_ && mtp_.q_norm && mtp_.k_norm) worst = std::max(worst, wmax(mtp_.q_norm) * wmax(mtp_.k_norm));
        // (YaRN multiplies the 64 rotary dims of q and k by its attention factor m >= 1: norms up to m x, product m^2)
        if (const double yf = yarn_factor(); yf > 0) { const double ym = std::max(1.0, (double)yarn_table(yf).m); worst *= ym * ym; }
        kv4_qkh_ok_ = 90.7 * 1.01 * worst < 65504.0;
        if (p_.rank == 0 || !kv4_qkh_ok_)
            fprintf(stderr, "[flash] rank %d 4-bit KV: fp16 Q.K bound 90.7 x max(Wq Wk) = %.0f %s 65,504: prefill-row Q.K %s\n", p_.rank,
                    90.7 * worst, kv4_qkh_ok_ ? "<" : ">=", kv4_qkh_ok_ ? "in fp16" : "in fp32");
    }
    alloc_rows(PFM, pfb_, pfbn_);
#ifndef QE_Q35
    {   // [pfs-uin] (FLASH_PF_UNIT_IN, default 1; 0 off: no buffer)
        static const bool uin = env_int("FLASH_PF_UNIT_IN", 1) != 0;
        const int vl = p_.v1 - p_.v0, kl = p_.k1 - p_.k0;
        if (uin && p_.ngpu > 1 && !p_.pp()) uinp_ = (float*)dalloc((size_t)ARU_MAX * (2 * kl * DK + 2 * vl * DV) * 4);
        // [pfs-uout] (FLASH_PF_UNIT_OUT, default 1; needs the unit in-projection)
        static const bool uout = env_int("FLASH_PF_UNIT_OUT", 1) != 0;
        if (uinp_ && uout) uab_ = (bf16*)dalloc((size_t)ARU_MAX * vl * DV * 2);
    }
#endif
    if (agq_on_) {  // AGQ owner scratch (the owner's rows of one collective unit)
        constexpr int AC = ARU_MAX / 2 + 2;
        agq_x_ = (bf16*)dalloc((size_t)AC * H * 2);
        agq_r8_ = (int8_t*)dalloc((size_t)AC * H);
        agq_r8s_ = (float2*)dalloc((size_t)AC * (H / 128) * 8);
        agq_rlog_ = (float*)dalloc((size_t)AC * RROWS * 4);
        CUDA_CHECK(cudaFuncSetAttribute(k_rows_q, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)RQ_SMEM));
    }
    // decode rows alias the prefill buffers (never live at the same time; every forward starts from the embedding),
    // except the decode-only ping-pong residuals
    dec_ = pfb_;
    dec_.rows = MAXM;
    dec_.R2 = (float*)dalloc((size_t)MAXM * RW * 4);
    if (has_mtp_) dec_.Rm2 = (float*)dalloc((size_t)MAXM * RW * 4);
    const int mch = pfbn_ / PFM + PFSEG_MAX;  // chunks of a batch: prefill_multi cuts every segment's last chunk short
    cposd_ = (int*)dalloc((size_t)2 * mch * 4);
    cpos_n_ = mch;
    {  // prefill collectives: the highest priority, so their few blocks get SMs ahead of the queued blocks of the
       // compute kernels they overlap (default priority: an all-reduce waited for MoE / GEMM blocks to retire)
        static const bool prio = env_int("FLASH_CST_PRIO", 1);
        int lo = 0, hi = 0;
        CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&lo, &hi));
        mkstream(&cst_, cudaStreamNonBlocking, prio ? hi : 0);
        qe_wd_stream(wdid_, dev_, (void*)cst_);
        // the copy-engine path: a second comm stream for the part of a collective after the reduce-scatter
        if (p_.ngpu > 1 && comm_.xfer == kXferCE) {
            mkstream(&cst2_, cudaStreamNonBlocking, prio ? hi : 0);
            CUDA_CHECK(cudaEventCreateWithFlags(&evs_, cudaEventDisableTiming));
        }
    }
    evp_.resize(mch);
    evd_.resize(mch);
    for (auto& e : evp_) CUDA_CHECK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
    for (auto& e : evd_) CUDA_CHECK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&evm_, cudaEventDisableTiming));
    mkstream(&pfs_, cudaStreamNonBlocking, 0);
    CUDA_CHECK(cudaEventCreateWithFlags(&pfe0_, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&pfe1_, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&pfq0_, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&pfq1_, cudaEventDisableTiming));
    hcl2_ = env_int("FLASH_HCL2", comm_.p2p ? 2 : 0);
    {  // [q35-idle] decode flag / counter waits: spin (0) or __nanosleep (1); Qwen4 default 0
#ifdef QE_Q35
        const int ws = env_int("FLASH_WAIT_SLEEP", 0);
#else
        const int ws = env_int("FLASH_WAIT_SLEEP", 1);
#endif
        CUDA_CHECK(cudaMemcpyToSymbol(g_wsleep, &ws, sizeof(ws)));
    }
    CUDA_CHECK(cudaHostAlloc((void**)&cposh_, (size_t)2 * mch * 4, cudaHostAllocDefault));
    {  // prefill_multi tables (small: ~0.1 MB per card + the per-slot MTP chain rows, allocated with the slots)
        rbch_d_ = (int*)dalloc((size_t)mch * PFM * 4);
        segslot_d_ = (int*)dalloc(PFSEG_MAX * 4);
        rsl_d_ = (int*)dalloc((size_t)pfbn_ * 4);
        hsl_d_ = (int*)dalloc(PFSEG_MAX * 4);
        CUDA_CHECK(cudaHostAlloc((void**)&rbch_h_, (size_t)mch * PFM * 4, cudaHostAllocDefault));
        CUDA_CHECK(cudaHostAlloc((void**)&segslot_h_, PFSEG_MAX * 4, cudaHostAllocDefault));
        CUDA_CHECK(cudaHostAlloc((void**)&rsl_h_, (size_t)pfbn_ * 4, cudaHostAllocDefault));
        CUDA_CHECK(cudaHostAlloc((void**)&hsl_h_, PFSEG_MAX * 4, cudaHostAllocDefault));
        CUDA_CHECK(cudaHostAlloc((void**)&pfmo_h_, 2 * PFSEG_MAX * 4, cudaHostAllocDefault));
        mhR_ = (float*)dalloc((size_t)PFSEG_MAX * RW * 4);
    }
    use(dec_);
    attn_x_ = (float*)dalloc((size_t)XROWS * NQ * (HD + 2) * 4);
    attn_all_ = (float*)dalloc((size_t)p_.ngpu * MAXM * NQ * (HD + 2) * 4);

    njobs_ = (int*)dalloc(4);
    // decode MoE down sums: exact fixed point with full batch invariance (FLASH_ATTN_CHUNK=1, or FLASH_MOE_DN_FX=1 alone;
    // c=8 k_moe_dn_g +4.5 % per launch, [qfn-boot-det]), else float (default)
    dn_fx_ = env_int("FLASH_MOE_DN_FX", env_int("FLASH_ATTN_CHUNK", 0));
    // job lists: a job is one local group of a routed expert (+ the shared expert's), at most the card's local groups
    // (3 cards: 896, 2 cards: ~1283 -> 1312); prefill jobs add the 64-row chunks of the batch's experts
    maxjob_ = std::max(MAXJOB, (plan_groups(p_) + 8 + 31) / 32 * 32);
    // most local groups of one expert on this card (shared expert included): the prefill job bound below. Jobs =
    // sum_e lg(e) ceil(cnt_e / 64) <= plan_groups + maxlg ceil(m (TOPK + 1) / 64). The former 2 * ... assumed <= 2 local
    // groups per expert, false on 2 GPUs (5 groups over 2 cards: 3 on one) -> jobs past the grid were skipped silently
    // (the shared expert's come last), at 97 % of the bound on a 16K prompt (qfn_prefill_r4)
    for (int e = 0; e <= NE; e++) {
        int c = 0;
        for (int g = 0; g < NGRP; g++) c += (size_t)(e * NGRP + g) < p_.gcard.size() && p_.gcard[e * NGRP + g] == p_.rank;
        maxlg_ = std::max(maxlg_, c);
    }
    if (!maxlg_) maxlg_ = NGRP;
    maxjob_pf_ = std::max(MAXJOB_PF, maxjob_ + maxlg_ * ((pfbn_ * (TOPK + 1) + PF_SHJ - 1) / PF_SHJ));
    jobs_ = (MoeJob*)dalloc((size_t)maxjob_ * sizeof(MoeJob));
    jw_ = (float*)dalloc((size_t)maxjob_ * MAXM * 4);
    acth_ = (__half*)dalloc((size_t)maxjob_ * MAXM * GRP * 2);
    jrow_ = (int*)dalloc((size_t)maxjob_ * (MAXM + 1) * 4);
    if (format_ == WeightFormat::Int8 && !p_.pp()) {
        jobs_tmp_ = (MoeJob*)dalloc((size_t)maxjob_ * sizeof(MoeJob));
        jw_tmp_ = (float*)dalloc((size_t)maxjob_ * MAXM * 4);
        jrow_tmp_ = (int*)dalloc((size_t)maxjob_ * (MAXM + 1) * 4);
        cpu_seq_d_ = (unsigned long long*)dalloc(8);
        CUDA_CHECK(cudaMemset(cpu_seq_d_, 0, 8));
    }
    if (!p_.pp() && p_.ngpu >= 2 && p_.ngpu <= kFastArMaxRanks) {
        arf_seq_d_ = (uint32_t*)dalloc(4);
        CUDA_CHECK(cudaMemset(arf_seq_d_, 0, 4));
    }
    toks_ = (int*)dalloc(pfbn_ * 4);
    posd_ = (int*)dalloc(8);  // [pos, rows of the previous forward to commit]
    pfjobs_ = (PfJob*)dalloc((size_t)maxjob_pf_ * sizeof(PfJob));
    pftl_ = (int*)dalloc((size_t)pfbn_ * (TOPK + 1) * 4);
    pfwl_ = (float*)dalloc((size_t)pfbn_ * (TOPK + 1) * 4);
    pfinv_ = (int*)dalloc((size_t)pfbn_ * TOPK * 4);
    slcut_ = (int*)dalloc(kSlotCutMax * 4);
    // ([disk-tier-r5bfix] the backed rows: the disk tier's big batch backs the rest after the budget, dt_pf_settle)
    pfact_bytes_ = (size_t)(bt_gran_ && dpf_back_ ? dpf_back_ : pfbn_) * (TOPK + 1) * NGRP * GRP * 2;
    pfact_ = (__half*)bt_buf(pfbn_, (size_t)(TOPK + 1) * NGRP * GRP * 2);
    {  // pipelined QSA chunks: slot 1 copies of proj_ (QSA rows: q, gate, k, v) and attn_x_ behind the row GEMMs'
       // quantized rows (4 MB), inside the rows of the buffer that are always this batch's own (pfbn_base_): the rows
       // past them are expert-cache slots outside big batches (bt_regs_). Sized by the whole buffer before, attn_x_'s
       // slot 1 reached ~1.8 MB into those slots on 2 cards and wrote attention partials over cached expert groups when
       // the pipeline ran in a batch of up to 2560 rows (QX NaN: non-finite MoE output in the next decode step)
        const int ql = p_.q1 - p_.q0;
        const size_t o0 = (size_t)4 << 20, pb = (size_t)PFM * ((qsa_a_ ? NQ : ql) * HD + ql * HD + 2 * NKV * HD) * 4,
                     ab = (size_t)XROWS * NQ * (HD + 2) * 4 + 256;
        const size_t own = (size_t)pfbn_base_ * (TOPK + 1) * NGRP * GRP * 2;
        if (o0 + pb + ab <= std::min(own, pfact_bytes_)) {
            projB_ = (float*)((char*)pfact_ + o0);
            attnB_ = (float*)((char*)pfact_ + o0 + pb);
            lend_sub_.push_back({(uintptr_t)projB_, pb, "QSA pipeline slot-1 proj (projB_)"});
            lend_sub_.push_back({(uintptr_t)attnB_, ab, "QSA pipeline slot-1 attention (attnB_)"});
            lend_sub_.push_back({(uintptr_t)pfact_, o0, "row GEMM workspace while pipelined (pfact_ 4 MB)"});
        }
    }
    if (pfbn_ > pfbn_base_) {
        // slot extension: the big batch's 2048-row MoE parts (k_moe_dn_q) need 2048 x 11 slot rows
        // [q4pf-moe1w] one rank holding every layer: room for every slot of a big batch, so the windowed down runs as one
        // launch and one sum kernel (k_moe_sum_w: the same per-window sums in the same order: bit-identical);
        // FLASH_MOE_1WIN=0 off (default on in the Qwen4 build) (moe_slot_need)
        int need_c = 0;
        const int need = moe_slot_need(pfbn_, &need_c);
        moe_slot_rows2c_ = need_c;
        if (bt_gran_ && dpf_back_) {
            // [disk-tier-r5bfix] the disk tier's big batch: the usual batch's extension backed now, the rest after the budget
            int need_bc = 0;
            const int need_b = moe_slot_need(dpf_back_, &need_bc);
            moe_slot_rows2c_ = need_bc;
            moe_slot_rows2_ = need_b;
            if (need > 0) {
                moe_slots2_ = (__half*)bt_lazy_alloc(1, need_b, need, (size_t)H * 2, 0, true);
                lend_own_.push_back({(uintptr_t)moe_slots2_, 0});
            }
        } else if (need > 0) {
            moe_slot_rows2_ = need;
            moe_slots2_ = (__half*)dalloc((size_t)need * H * 2);
            bt_regs_.push_back({(char*)moe_slots2_, (size_t)need * H * 2});
            lend_own_.push_back({(uintptr_t)moe_slots2_, 0});
        }
    }
    if (al_arr_ && p_.rank == 0)
        fprintf(stderr, "[flash] big prefill batches: %d rows, rows %d-%d on the KV tails (%zu of %zu chunks, %.1f MB per K / V array; "
                "used while the pool's KV rows end below %.0f%% of it)\n", pfbn_, pfbn_mid_, pfbn_, al_next_, al_pool_.size(),
                al_arr_ / 1048576.0, 100.0 * al_off_ / ((double)rows_ * NKV * kv_hb()));
    possub_ = (int*)dalloc(PFM / 32 * 4);
    dnqk_ = (float*)dalloc((size_t)PFM * 2 * LNK * DK * 4);
    dngb_ = (float*)dalloc((size_t)PFM * 2 * LNV * 4);
    zero_d_ = (int*)dalloc(4);
    attn_split_ = env_int("FLASH_ATTN_SPLIT", 4);  // decode attention key splits (1: old kernel)
    attn_split_ = std::max(1, std::min(8, attn_split_));
    dec_k_ = env_int("FLASH_ATTN_DEC", 1);  // GQA-tile decode attention (0: tc2 / old)
    if (!dec_k_ && env_int("FLASH_ATTN_CHUNK", 0) && p_.rank == 0)
        fprintf(stderr, "[flash] FLASH_ATTN_CHUNK=1 with FLASH_ATTN_DEC=0: decode attention is not batch-invariant (the chunked key "
                        "splits live in the default decode kernel)\n");
    dec_split_ = env_set("FLASH_ATTN_DSPLIT") ? std::max(1, std::min(8, env_int("FLASH_ATTN_DSPLIT", 8))) : 8;
    if (dec_k_) attn_split_ = std::max(attn_split_, dec_split_);
    CUDA_CHECK(cudaFuncSetAttribute(k_qsa_dec<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)QD_SMEM));
    CUDA_CHECK(cudaFuncSetAttribute(k_qsa_dec<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)QD_SMEM1));
    // 2 KV1 blocks per SM need the 100 KB carveout (1 block fits the 64 KB one): ask for it (review L1)
    CUDA_CHECK(cudaFuncSetAttribute(k_qsa_dec<true>, cudaFuncAttributePreferredSharedMemoryCarveout, (int)cudaSharedmemCarveoutMaxShared));
    CUDA_CHECK(cudaFuncSetAttribute(k_qsa_dec<false, 0, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)QD_SMEM));
    CUDA_CHECK(cudaFuncSetAttribute(k_qsa_dec<true, 0, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)QD_SMEM1));
    CUDA_CHECK(cudaFuncSetAttribute(k_qsa_dec<true, 0, true>, cudaFuncAttributePreferredSharedMemoryCarveout, (int)cudaSharedmemCarveoutMaxShared));
    CUDA_CHECK(cudaFuncSetAttribute(k_qsa_dec<false, 0, false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)QD_SMEM));
    CUDA_CHECK(cudaFuncSetAttribute(k_qsa_dec<true, 0, false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)QD_SMEM1));
    CUDA_CHECK(cudaFuncSetAttribute(k_qsa_dec<true, 0, false, true>, cudaFuncAttributePreferredSharedMemoryCarveout, (int)cudaSharedmemCarveoutMaxShared));
    CUDA_CHECK(cudaFuncSetAttribute(k_idx_score_t<>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)IS_SMEM));
    CUDA_CHECK(cudaFuncSetAttribute(k_idx_score_t<8>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)IS_SMEM));  // [e-idxtile]
    CUDA_CHECK(cudaFuncSetAttribute(k_idx_score_t<4>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)IS_SMEM));
    CUDA_CHECK(cudaFuncSetAttribute(k_idx_score_mma, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)IT_SMEM));
    {  // [q4-idx-tc-dec] Always prepare k_idx_score_tcb attributes and grid sizes so FLASH_IDX_TC_DEC=1 / --idx-tc-dec 1
       // works via either env var or CLI flag with zero extra VRAM.
        int nsm = 0, occ1 = 0, occ2 = 0;
        CUDA_CHECK(cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev_));
        CUDA_CHECK(cudaFuncSetAttribute(k_idx_score_tcb<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)k_idx_tcb_smem(1)));
        CUDA_CHECK(cudaFuncSetAttribute(k_idx_score_tcb<2>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)k_idx_tcb_smem(2)));
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ1, k_idx_score_tcb<1>, IT_DNW * 32, k_idx_tcb_smem(1)));
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ2, k_idx_score_tcb<2>, IT_DNW * 32, k_idx_tcb_smem(2)));
        idx_tcb_g_[0] = nsm * std::max(1, occ1);
        idx_tcb_g_[1] = nsm * std::max(1, occ2);
    }
    if (attn_split_ > 1) attn_spl_ = (float*)dalloc((size_t)(attn_split_ - 1) * XROWS * NQ * (HD + 2) * 4);
    mtok_ = (int*)dalloc(pfbn_ * 4);
    // ([disk-tier-r5bfix] the largest per-row table (2 MB per 4,096 rows): reserved for the disk tier's big batch, backed with it)
    hh_pf_ = (__half*)(bt_gran_ && dpf_back_ ? bt_lazy_alloc(0, dpf_back_, pfbn_, (size_t)LOWRANK * 2, 0, false) : dalloc((size_t)pfbn_ * LOWRANK * 2));
    hcp_ = (float*)dalloc((size_t)DECM * HC * HCD_GPS * HCD_ROWS * 4);  // decode HC down split by groups
    rinv_pf_ = (float*)dalloc((size_t)pfbn_ * HC * 4);
    logits_ = (float*)dalloc((size_t)MAXM * (p_.voc1 - p_.voc0) * 4);
    pairs_ = (float*)dalloc(MAXM * 2 * 4);
    pairs_all_ = (float*)dalloc((size_t)p_.ngpu * MAXM * 2 * 4);
    cpairs_ = (float*)dalloc(MAXM * 4 * 4);  // [qfn-mtp-conf] draft head (max, token, sum exp, -) per row
    cpairs_all_ = (float*)dalloc((size_t)p_.ngpu * MAXM * 4 * 4);
    dconf_ = (float*)dalloc(MAXM * 4);
    cprod_ = (float*)dalloc(4);
    cgo_ = (int*)dalloc(4);
    otok_ = (int*)dalloc(MAXM * 4);
    sp_ = (SampleParams*)dalloc(sizeof(SampleParams));
    CUDA_CHECK(cudaHostAlloc((void**)&tok_h_, MAXM * 4, cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc((void**)&pos_h_, 8, cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc((void**)&out_h_, MAXM * 4, cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc((void**)&ple_h_, (size_t)MAXM * H * 2, cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc((void**)&pfh_tok_, pfbn_ * 4, cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc((void**)&pfh_mt_, pfbn_ * 4, cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc((void**)&pfh_pos_, 8, cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc((void**)&pfh_out_, 8, cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc((void**)&pfh_ple_, (size_t)pfbn_ * H * 2, cudaHostAllocDefault));
    cand_ = (float*)dalloc((size_t)MAXM * kTopK * 2 * 4);
    cand_all_ = (float*)dalloc((size_t)p_.ngpu * MAXM * kTopK * 2 * 4);
    motok_ = (int*)dalloc(MAXM * 4);
    mposd_ = (int*)dalloc(4);
    vtok_ = (int*)dalloc(MAXM * 4);
    acc_ = (int*)dalloc(4);
    dr_ = (int*)dalloc(MAXM * 4);
    hist2_ = (int*)dalloc(8);
    CUDA_CHECK(cudaHostAlloc((void**)&em_h_, EM_WORDS * 4, cudaHostAllocMapped | cudaHostAllocPortable));
    memset(em_h_, 0, EM_WORDS * 4);
    lk_avail_ = env_int("FLASH_LOOKUP", 1) && !g_lookup_off.load() && !p_.pp();  // device lookup drafts (0: off)
    // [q4-lk-dfl] beside the DFlash2 drafter (was off, [q35-dfl-rev] M1): single-sequence lookup steps from a history match of
    // >= FLASH_LK_DFL_HI tokens with >= FLASH_LK_DFL_MIN copied drafts; the step after a lookup step verifies the block's
    // drafts. [q4-lk-dfl-adapt] default on (FLASH_LK_DFL=0: off) with two guards: past FLASH_LK_DFL_CTX history tokens a
    // match needs FLASH_LK_DFL_HILONG tokens (chance matches grow with the history; the plain form lost 8 % on RULER), and a
    // lookup step there that accepts < half of its drafts turns lookup off for FLASH_LK_DFL_OFF steps (doubling per failure in a
    // row, up to FLASH_LK_DFL_OFFMAX; a host-mapped word read by k_lk_emit, so no new graph shapes)
    lk_dfl_ = dfl_ && lk_avail_ && env_int("FLASH_LK_DFL", 1) != 0;
    lk_dfl_hi_ = std::max(1, env_int("FLASH_LK_DFL_HI", 16));
    lk_dfl_min_ = std::max(0, env_int("FLASH_LK_DFL_MIN", 8));  // (review M2: fewer drafts -> the block's step)
    lk_dfl_ctx_ = env_int("FLASH_LK_DFL_CTX", 8192);
    lk_dfl_hil_ = std::min(32, std::max(lk_dfl_hi_, env_int("FLASH_LK_DFL_HILONG", 32)));  // (review L2: k_lk_scan caps matches at 32)
    lk_dfl_off_ = std::max(0, env_int("FLASH_LK_DFL_OFF", 16));
    lk_dfl_offmax_ = std::max(lk_dfl_off_, env_int("FLASH_LK_DFL_OFFMAX", 256));
    if (lk_dfl_ && !lkgate_h_) {
        CUDA_CHECK(cudaHostAlloc((void**)&lkgate_h_, 4, cudaHostAllocMapped | cudaHostAllocPortable));
        *lkgate_h_ = 0;
        CUDA_CHECK(cudaHostGetDevicePointer((void**)&lkgate_d_, lkgate_h_, 0));
    }
    lk_on_ = lk_avail_ && (!dfl_ || lk_dfl_);
    // [qfn-mtp-conf] defaults from the c=1 server-path sweep (wide 30-prompt set and an agent / code-edit set, graphs
    // warm): kmin 3 / tau 0.60 / kmax 5 wide 351.8 -> 368.6 tok/s, agent 478.3 -> 485.4; kmax 6-7 lose on the agent
    // set (wide verify rows and chain passes cost more at 4K depth). FLASH_MTP_CONF=0: fixed k as before
#ifdef QE_Q35
    // [q35-conf] Qwen4-35B on 1 card: fixed k (server mtp_k 2) beats the confidence chain (code 371.4 vs 369.5 tok/s,
    // narrative 309.9 vs 302.7 with FLASH_MTP_CHAIN=main): off by default, FLASH_MTP_CONF=1 turns it on
    conf_on_ = (cli_mtp_conf() >= 0 ? cli_mtp_conf() != 0 : env_int("FLASH_MTP_CONF", 0) != 0) && !p_.pp();
#else
    conf_on_ = (cli_mtp_conf() >= 0 ? cli_mtp_conf() != 0 : env_int("FLASH_MTP_CONF", 1) != 0) && !p_.pp();
#endif
    {
        const char* mc = env_str("FLASH_MTP_CHAIN");
#ifdef QE_Q35
        // [q35-mtp-chain] Qwen4-35B: the trunk row as every chain step's hidden (BF16 reference conditional agreement
        // drafts 2 / 3 / 4: 0.47 / 0.18 / 0.17 -> 0.56 / 0.41 / 0.30); FLASH_MTP_CHAIN=pre: the previous draft's streams
        mtp_chain_main_ = !mc || strcmp(mc, "pre") != 0;
        // [q35-rev-m2] batched steps: their own switch FLASH_MTP_CHAIN_B (default pre: main measured -3.1 % at n=2 k=2,
        // -0.8 % at n=8 k=2 on GPU0; n >= 4 runs k=1 there, no chain pass)
        const char* mb = env_str("FLASH_MTP_CHAIN_B");
        mtp_chain_main_b_ = mb && !strcmp(mb, "main");
#else
        mtp_chain_main_ = mc && !strcmp(mc, "main");
#endif
    }
    // (qfn_confk review L2) the chain's keep / stop branch is taken by every rank from the same gathered words, but its
    // p(top-1) comes from __expf in each rank's own SASS: ranks of different compute capability (a multi-arch build on a
    // mixed rig) could round a p at tau differently, and a rank that skips a chain pass hangs its peers in the pass's
    // collectives. Such rigs keep the fixed chain (FLASH_MTP_CONF off); same-model rigs are unchanged
    if (conf_on_ && p_.ngpu > 1) {
        int cc0 = -1;
        bool mixed = false;
        for (int g = 0; g < p_.ngpu; g++) {
            int ma = 0, mi = 0;
            CUDA_CHECK(cudaDeviceGetAttribute(&ma, cudaDevAttrComputeCapabilityMajor, comm_.dev[g]));
            CUDA_CHECK(cudaDeviceGetAttribute(&mi, cudaDevAttrComputeCapabilityMinor, comm_.dev[g]));
            const int cc = ma * 10 + mi;
            if (cc0 < 0) cc0 = cc;
            else if (cc != cc0) mixed = true;
        }
        if (mixed) {
            conf_on_ = false;
            if (p_.rank == 0)
                fprintf(stderr, "[flash] TP ranks on GPUs of different compute capability: confidence draft count off (fixed k)\n");
        }
    }
    conf_tau_ = cli_mtp_tau() >= 0.f ? cli_mtp_tau() : (float)env_double("FLASH_MTP_TAU", 0.60);
    conf_kmax_ = std::max(1, std::min(cli_mtp_kmax() >= 0 ? cli_mtp_kmax() : env_int("FLASH_MTP_CONF_KMAX", 5), MAXP - 1));  // (the kept drafts are the next verify rows: <= MAXP, review H1)
    conf_kmin_ = std::max(1, std::min(cli_mtp_kmin() >= 0 ? cli_mtp_kmin() : env_int("FLASH_MTP_CONF_KMIN", 3), conf_kmax_));
    if (conf_on_ && !lk_avail_) mkstream(&lkst_, cudaStreamNonBlocking, 0);  // (conditional chain bodies; with lookup: below)
    if (env_int("FLASH_DETERMINISTIC", 0)) {  // fixed-order / exact float sums
        // MoE partial / HC down sums ([disk-tier-r5bfix] 16 KB per row: reserved for the disk tier's big batch, backed with it)
        const size_t rb = det_row_bytes();
        detpart_ = (unsigned long long*)(bt_gran_ && dpf_back_ ? bt_lazy_alloc(0, dpf_back_, pfbn_, rb, 0, false) : dalloc((size_t)pfbn_ * rb));
    }
    if (env_int("FLASH_DBGHASH", 0)) dbgh_ = (unsigned long long*)dalloc((size_t)(LAYERS + 1) * DBGK * 8);
    if (env_int("FLASH_DBG_XQCHK", 0)) {
        xqsnap_ = dalloc((size_t)pfbn_ * H * 2 + (size_t)pfbn_ * (TOPK + 1) * 8);
        if (env_int("FLASH_DBG_GU2X", 0)) actsnap_ = dalloc((size_t)pfbn_ * (TOPK + 1) * NGRP * GRP * 2);
        CUDA_CHECK(cudaHostAlloc((void**)&xqrec_, 8 * 4 + 200 * 24, cudaHostAllocMapped));
        memset(xqrec_, 0, 8 * 4 + 200 * 24);
    }
    if (env_int("FLASH_DBGHASH", 0) == 2) {
        rowh_n_ = pfbn_;
        rowh_ = (unsigned long long*)dalloc((size_t)LAYERS * rowh_n_ * 4 * 8);
        CUDA_CHECK(cudaMemset(rowh_, 0, (size_t)LAYERS * rowh_n_ * 4 * 8));
        rowl1_ = (double*)dalloc((size_t)LAYERS * rowh_n_ * 8);
        CUDA_CHECK(cudaMemset(rowl1_, 0, (size_t)LAYERS * rowh_n_ * 8));
    }
    {  // sequence-parallel HC prefill: row all-gather protocol (2 channels) and the HC scratch of one chunk's own rows
        agflags_ = (unsigned*)dalloc(4 * kXchgRanks * 4);  // [2 channels][kXchgRanks senders] flags, then [2 channels][kXchgRanks readers] acks (pull)
        agseq_ = (unsigned*)dalloc(2 * 4);
        agscnt_ = (unsigned*)dalloc(2 * 2 * kXchgRanks * 4);  // [2 channels][push blocks kXchgRanks | pull blocks kXchgRanks]
        CUDA_CHECK(cudaMemset(agflags_, 0, 4 * kXchgRanks * 4));
        CUDA_CHECK(cudaMemset(agseq_, 0, 2 * 4));
        CUDA_CHECK(cudaMemset(agscnt_, 0, 2 * 2 * kXchgRanks * 4));
        // own rows of one collective unit: <= AG_CAP (ARU_MAX / ngpu, 2 cards: 512)
        // [2 sets]: the comm stream's HC reads and the compute stream's (MTP block input) run concurrently
        sp_hu_ = (float*)dalloc((size_t)2 * AG_CAP * HC * HCD_ROWS * 4);
        sp_hss_ = (float*)dalloc((size_t)2 * AG_CAP * HC * 4);
        sp_hh_ = (__half*)dalloc((size_t)2 * AG_CAP * LOWRANK * 2);
        sp_rinv_ = (float*)dalloc((size_t)2 * AG_CAP * HC * 4);
        if (detpart_) {
            sp_det_ = (unsigned long long*)dalloc(det_sp_bytes());
            CUDA_CHECK(cudaMemset(sp_det_, 0, det_sp_bytes()));
        }
    }
    // policy (offline sweep over agent / code / edit traces): a match of >= 24 tokens
    // -> 16 drafts, >= 6 -> 8 drafts, shorter -> MTP step
    lk_mmin_ = env_int("FLASH_LK_MIN", 6);
    lk_llo_ = env_int("FLASH_LK_LO", 8);
#ifdef QE_Q35
    // [q35-lookup] Qwen4-35B: 16 drafts from a 16-token match (c=1, 1 card: explain30k 398 -> 406 tok/s, T 0.7 382 -> 413,
    // edit15k 616 -> 627, edit6k flat; matches of 16-23 filled all 8 drafts in 8.2 of 9 tokens)
    lk_hi_ = env_int("FLASH_LK_HI", 16);
#else
    lk_hi_ = env_int("FLASH_LK_HI", 24);
#endif
    lk_lmax_ = env_set("FLASH_LK_LMAX") ? std::min(MAXP - 1, env_int("FLASH_LK_LMAX", 16)) : 16;
    lk_llo_ = std::min(lk_llo_, lk_lmax_);
    if (lk_avail_ || (p_.pp() && env_int("FLASH_CORPUS", 0) > 0)) {
        hd_ = (int*)dalloc((size_t)(max_ctx_ + 64) * 4);
        hn_d_ = (int*)dalloc(4);
        lkbest_ = (unsigned long long*)dalloc(8);
        lk_ = (int*)dalloc(64 * 4);
        lkrg_ = (int*)dalloc(2 * 4);
        mkstream(&lkst_, cudaStreamNonBlocking, 0);
        // FLASH_CORPUS=1048576 (tokens) turns it on: server measurements were inconclusive
        ccap_ = env_int("FLASH_CORPUS", 0);
        if (ccap_ > 0) {
            cd_ = (int*)dalloc((size_t)(ccap_ + 64) * 4);
            CUDA_CHECK(cudaMemset(cd_, 0xff, (size_t)(ccap_ + 64) * 4));  // -1: separator / empty
            cn_d_ = (int*)dalloc(8);
            CUDA_CHECK(cudaMemset(cn_d_, 0, 8));
            corpus_scan_ = env_int("FLASH_CORPUS_SCAN", 1 << 21);
            fprintf(stderr, "[flash] lookup corpus: %d tokens (%.1f MB VRAM), accumulates the finished replies%s\n",
                    ccap_, (double)(ccap_ + 64) * 4 / 1048576.0,
                    lk_avail_ || !p_.pp() ? ""
                    : env_int("FLASH_PP_LOOKUP", 0) ? " (pp stages: read by the batched lookup drafts, FLASH_PP_LOOKUP=1)"
                                                    : " (pp stages: lookup drafts off, FLASH_PP_LOOKUP=1 turns them on)");
            lkbestc_ = (unsigned long long*)dalloc(8);
            CUDA_CHECK(cudaMemset(lkbestc_, 0, 8));
            lkc_ = (unsigned long long*)dalloc((size_t)MAXM * 8);
            CUDA_CHECK(cudaMemset(lkc_, 0, (size_t)MAXM * 8));
            blkccnt_ = (unsigned long long*)dalloc(8);
            CUDA_CHECK(cudaMemset(blkccnt_, 0, 8));
        }
    }
    CUDA_CHECK(cudaHostGetDevicePointer((void**)&em_, em_h_, 0));
    if (env_int("FLASH_NF_LAYERS", 0)) {
        CUDA_CHECK(cudaHostAlloc((void**)&nfl_h_, (LAYERS + 1) * 4, cudaHostAllocMapped | cudaHostAllocPortable));
        memset(nfl_h_, 0, (LAYERS + 1) * 4);
        CUDA_CHECK(cudaHostGetDevicePointer((void**)&nfl_d_, nfl_h_, 0));
    }
    if (env_int("FLASH_NF_SITES", 0)) {  // [i73-sm120]
        CUDA_CHECK(cudaHostAlloc((void**)&nfs_h_, 16, cudaHostAllocMapped | cudaHostAllocPortable));
        memset(nfs_h_, 0, 16);
        CUDA_CHECK(cudaHostGetDevicePointer((void**)&nfs_d_, nfs_h_, 0));
    }
    if (env_int("FLASH_GUARD", 1)) {
        CUDA_CHECK(cudaHostAlloc((void**)&nf_h_, 4, cudaHostAllocMapped | cudaHostAllocPortable));
        *nf_h_ = 0;
        CUDA_CHECK(cudaHostGetDevicePointer((void**)&nf_d_, nf_h_, 0));
        CUDA_CHECK(cudaHostAlloc((void**)&nfr_h_, MAXM * 4, cudaHostAllocMapped | cudaHostAllocPortable));
        memset(nfr_h_, 0, MAXM * 4);
        CUDA_CHECK(cudaHostGetDevicePointer((void**)&nfr_d_, nfr_h_, 0));
    }
    // the QSA exchanges' receive slots and flags are written by the peers' kernels: device memory reached over P2P,
    // or, without peer access (no P2P driver, QE_P2P=0), pinned host memory every card maps (zero-copy). Earlier
    // versions on such a box wrote into the peers' device memory and crashed in the first prefill.
    auto palloc = [&](size_t bytes) -> void* {
        if (comm_.p2p || p_.ngpu < 2) return dalloc(bytes);
        void* h = nullptr;
        CUDA_CHECK(cudaHostAlloc(&h, bytes, cudaHostAllocMapped | cudaHostAllocPortable));
        memset(h, 0, bytes);
        void* d = nullptr;
        CUDA_CHECK(cudaHostGetDevicePointer(&d, h, 0));
        return d;
    };
    if (!comm_.p2p && p_.ngpu > 1 && p_.rank == 0)
        fprintf(stderr, "[flash] no peer access: attention exchanges through pinned host memory (slower than P2P)\n");
    xrecv_ = (float*)palloc((size_t)XSLOT * p_.ngpu * XROWS * xper(p_) * 4);
    xscnt_ = (unsigned*)dalloc(kXchgRanks * 4);  // [peer]
    xqscnt_ = (unsigned*)dalloc(kXchgRanks * 4);
    xflags_ = (unsigned*)palloc(kXchgRanks * 4);
    xseq_ = (unsigned*)dalloc(4);
    xdone_ = (unsigned*)dalloc(4);
    xqrecv_ = (float*)palloc((size_t)XSLOT * p_.ngpu * XROWS * qper(p_) * 4);
    // (the test switch QE_HOST_DEVSLOT=0, host-mapped receive slots, is gone: host -> host copy nodes in the prefill
    // graphs ended in launch failures, and xchg_send requires device slots; review comm F5)
    if (env_set("QE_HOST_DEVSLOT") && !env_int("QE_HOST_DEVSLOT", 1) && p_.rank == 0) {
        static std::atomic<int> once{0};
        if (!once.exchange(1))
            fprintf(stderr, "[flash] QE_HOST_DEVSLOT=0 is no longer supported (host-mapped receive slots failed in the "
                            "prefill graphs): ignored\n");
    }
    if (!comm_.p2p && p_.ngpu > 1 && comm_.xfer == kXferHost && env_int("QE_HOST_STAGED", 1)) {
        xrecvd_ = (float*)dalloc((size_t)XSLOT * p_.ngpu * XROWS * xper(p_) * 4);
        xqrecvd_ = (float*)dalloc((size_t)XSLOT * p_.ngpu * XROWS * qper(p_) * 4);
        if (env_int("QE_HOST_DEVFLAG", 1)) {
            xflagd_ = (unsigned*)dalloc(kXchgRanks * 4);
            xqflagd_ = (unsigned*)dalloc(kXchgRanks * 4);
            CUDA_CHECK(cudaMemset(xflagd_, 0, kXchgRanks * 4));
            CUDA_CHECK(cudaMemset(xqflagd_, 0, kXchgRanks * 4));
            xiflagd_ = (unsigned*)dalloc(kXchgRanks * 4);
            CUDA_CHECK(cudaMemset(xiflagd_, 0, kXchgRanks * 4));
            xpcnt_ = (unsigned*)dalloc(3 * kXchgRanks * 4);
            CUDA_CHECK(cudaMemset(xpcnt_, 0, 3 * kXchgRanks * 4));
        }
    }
    xqflags_ = (unsigned*)palloc(kXchgRanks * 4);
    xqseq_ = (unsigned*)dalloc(4);
    xqdone_ = (unsigned*)dalloc(4);
    xirecv_ = (float*)palloc((size_t)XSLOT * p_.ngpu * XROWS * IDX_TOPB * 4);
    xiflags_ = (unsigned*)palloc(kXchgRanks * 4);
    if (comm_.p2p && comm_.dhost && p_.ngpu > 1) {  // decode exchanges through host memory (QE_DECODE_COMM / calibration)
        // on this card's NUMA node (it polls them), host pointer = device pointer (checked in comm_host_alloc)
        auto halloc = [&](size_t bytes) -> void* { return comm_host_alloc(bytes, gpu_numa_node(dev_)); };
        xrecvH_ = (float*)halloc((size_t)XSLOT * p_.ngpu * XROWS * xper(p_) * 4);
        xqrecvH_ = (float*)halloc((size_t)XSLOT * p_.ngpu * XROWS * qper(p_) * 4);
        xirecvH_ = (float*)halloc((size_t)XSLOT * p_.ngpu * XROWS * IDX_TOPB * 4);
        xflagsH_ = (unsigned*)halloc(kXchgRanks * 4);
        xqflagsH_ = (unsigned*)halloc(kXchgRanks * 4);
        xiflagsH_ = (unsigned*)halloc(kXchgRanks * 4);
        if (env_int("QE_HOST_XPULL", 1)) {  // their device pull slots (xpull, bpx03#21), outside allocs_: free_dhost frees them
            // (an allocation failure only costs speed: the consumers then read the host slots, as before)
            const size_t bx = (size_t)XSLOT * p_.ngpu * XROWS * xper(p_) * 4, bq = (size_t)XSLOT * p_.ngpu * XROWS * qper(p_) * 4;
            void* q[6] = {};
            const size_t b[6] = {bx, bq, kXchgRanks * 4, kXchgRanks * 4, kXchgRanks * 4, 3 * kXchgRanks * 4};
            bool ok = true;
            for (int i = 0; i < 6 && ok; i++)
                if (cudaMalloc(&q[i], b[i]) != cudaSuccess) (void)cudaGetLastError(), q[i] = nullptr, ok = false;
                else CUDA_CHECK(cudaMemsetAsync(q[i], 0, b[i], st_));
            if (ok) {
                CUDA_CHECK(cudaStreamSynchronize(st_));
                xrecvdH_ = (float*)q[0], xqrecvdH_ = (float*)q[1];
                xflagdH_ = (unsigned*)q[2], xqflagdH_ = (unsigned*)q[3], xiflagdH_ = (unsigned*)q[4], xpcntH_ = (unsigned*)q[5];
            } else {
                for (void* v : q) if (v) cudaFree(v);
                fprintf(stderr, "[flash] GPU%d: no VRAM for the device pull slots of the host decode path (%.0f MB): "
                                "its attention exchanges read host memory (slower)\n", dev_, (bx + bq) / 1048576.0);
            }
        }
        dhs_ = true;
        dpath_[0] = dpath_[1] = comm_.dxfer;
        dhx_ = comm_.dxfer == kXferHost;
    }
    xiseq_ = (unsigned*)dalloc(4);
    xidone_ = (unsigned*)dalloc(4);
    xiscnt_ = (unsigned*)dalloc(kXchgRanks * 4);
    alloc_staging();  // staged prefill transfers (FLASH_COMM ce / host)
    // block selection of a whole prefill chunk at once (XROWS rows: one indexer exchange per chunk, not per 32 rows)
    if (kvs_) psel_ = (int*)dalloc((size_t)MAXM * (srows_ / IDX_R) * 4);
    // Cap iscore_+isel_ scratch footprint at long contexts (2M-4M) so static VRAM expert residency stays high
    // (1M: 512 rows = 268 MB; 2M: 256 rows = 268 MB; 4M: 128 rows = 268 MB). Override via FLASH_IDX_ROWS / FLASH_IDX_SCRATCH_MB.
    {
        const size_t row_bytes = (size_t)lbc_ * 8;  // iscore_ (4B) + isel_ (4B) per row
        const size_t cap_bytes = (size_t)std::max(64.0, env_double("FLASH_IDX_SCRATCH_MB", 280.0)) * 1048576ULL;
        int want = env_set("FLASH_IDX_ROWS") ? env_int("FLASH_IDX_ROWS", kIdxRows)
                                             : (row_bytes > 0 ? (int)std::min<size_t>((size_t)kIdxRows, cap_bytes / row_bytes) : kIdxRows);
        want = std::clamp((want / DECM) * DECM, MAXM, kIdxRows);
        idx_rows_ = want;
    }
    iscore_ = (float*)dalloc((size_t)idx_rows_ * lbc_ * 4);  // ([q4pf-pfm-lend] qsa sub-chunks of idx_rows_ rows; [q35-rev-m1] context blocks)
    isel_ = (int*)dalloc((size_t)idx_rows_ * lbc_ * 4);
    // Lend prefill-only rows [MAXM, idx_rows_) of iscore_ and isel_ to the dynamic expert cache during decode and
    // short prefills (m <= MAXM); reclaimed cleanly via lend_take(n) when n > pfbn_base_ (or n > MAXM if idx_lend_sub=0).
    if (idx_lend_on() && !p_.pp() && env_int("FLASH_PFB_LEND", 1) && env_int("FLASH_EC", 1) && idx_rows_ > MAXM &&
        (size_t)(idx_rows_ - MAXM) * lbc_ * 4 >= GRP_BYTES) {
        const size_t own_b = (size_t)MAXM * lbc_ * 4;
        const size_t tail_b = (size_t)(idx_rows_ - MAXM) * lbc_ * 4;
        bt_regs_.push_back({(char*)iscore_ + own_b, tail_b});
        bt_regs_.push_back({(char*)isel_ + own_b, tail_b});
        lend_own_.push_back({(uintptr_t)iscore_, own_b});
        lend_own_.push_back({(uintptr_t)isel_, own_b});
        idx_lend_ = true;
        if (p_.rank == 0)
            fprintf(stderr, "[flash] indexer buffer lending: %.0f MB per card (rows %d..%d of iscore/isel) lent to expert cache during decode (FLASH_IDX_LEND=0: off)\n",
                    2.0 * tail_b / 1048576.0, MAXM, idx_rows_);
    }
    insel_ = (int*)dalloc(XROWS * 4);
    {  // block unions of the prefill attention's row groups (k_qpf_union)
        const int ng = (XROWS + QP_R - 1) / QP_R;
        qpu_.U = (int*)dalloc((size_t)ng * 4);
        qpu_.ublk = (int*)dalloc((size_t)ng * QP_UMAX * 4);
        qpu_.um = (unsigned char*)dalloc((size_t)ng * QP_UMAX);
        const size_t ub = (size_t)((lbc_ + 31) / 32) * 4;
        if (ub > 48 * 1024) CUDA_CHECK(smem_raise(dev_, k_qpf_union, (int)ub));
    }
    iloc_ = (unsigned*)dalloc((size_t)XROWS * IDX_TOPB * 4);
    dnctr_ = (unsigned*)dalloc((size_t)LNV * 4);  // [q35-dnfuse] (allocated here: never inside a graph capture)
    CUDA_CHECK(cudaMemset(dnctr_, 0, (size_t)LNV * 4));
    // [q35-idxseg] FLASH_IDX_SEG (default 1; 0: one k_idx_local block per decode row): decode rows' top-512 in segments
    // ([qfn-idxseg] default 1 in the Flash-Next build too)
    if (env_int("FLASH_IDX_SEG", 1)) {
        idx_seg_s_ = (lbc_ + IDX_SEG - 1) / IDX_SEG;
        // the merge keeps S x IDX_TOPB keys in dynamic shared memory next to the kernel's static shared memory, within the
        // card's opt-in limit ([q35-rev-h4]: the static 9 KB was not counted, S 45..48 aborted at start-up; S <= 44 on a
        // 3090, ~360K tokens per card); larger contexts merge from L2 ([q35-ctx-1m]), or with FLASH_IDX_SEG_GM=0 keep
        // k_idx_local / k_idx_select (never an abort)
        {
            int optin = 0;
            CUDA_CHECK(cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev_));
            cudaFuncAttributes fa{};
            CUDA_CHECK(cudaFuncGetAttributes(&fa, k_idx_local_seg1));
            idx_seg_gm_ = false;
            idx_seg_smem_cap_ = 0;
            if ((size_t)std::max(idx_seg_s_ * IDX_TOPB, IDX_SMALL) * 4 + fa.sharedSizeBytes > (size_t)optin &&
                env_int("FLASH_IDX_SEG_GM", 1) && (size_t)IDX_SMALL * 4 + fa.sharedSizeBytes <= (size_t)optin) {
                // [q35-ctx-1m] adaptive merge: keep up to FLASH_IDX_SMEM_KEYS (default 16384 = 64 KB smem, 1M ctx on 4 GPUs,
                // clamped to opt-in headroom) in fast shared memory even when booted at 2M-4M, falling back to L2 above smem_cap.
                idx_seg_gm_ = true;
                const int avail_keys = (int)(((size_t)optin - (size_t)fa.sharedSizeBytes) / 4);
                const int want_keys = std::max(IDX_SMALL, env_int("FLASH_IDX_SMEM_KEYS", 16384));
                idx_seg_smem_cap_ = std::max(IDX_SMALL, std::min(want_keys, (avail_keys / IDX_TOPB) * IDX_TOPB));
                if (p_.rank == 0)
                    fprintf(stderr, "[flash] decode indexer: %d segments exceed full smem merge (%d B opt-in): smem merge up to %d "
                            "keys (%d KB), L2 above (FLASH_IDX_SEG_GM=0: one block per row)\n",
                            idx_seg_s_, optin, idx_seg_smem_cap_, (idx_seg_smem_cap_ * 4) / 1024);
            } else if ((size_t)std::max(idx_seg_s_ * IDX_TOPB, IDX_SMALL) * 4 + fa.sharedSizeBytes > (size_t)optin) {
                if (p_.rank == 0)
                    fprintf(stderr, "[flash] decode indexer: %d segments exceed the shared-memory merge (%d B opt-in, %zu B static): "
                            "one block per row (k_idx_local / k_idx_select)\n", idx_seg_s_, optin,
                            (size_t)fa.sharedSizeBytes);
                idx_seg_s_ = 0;
            }
        }
        if (idx_seg_s_ > 0)
            CUDA_CHECK(smem_raise(dev_, k_idx_local_seg1, idx_seg_smem()));
        if (idx_seg_s_ > 0 && !idx_seg_gm_ && smem_raise(dev_, k_idx_local_merge, idx_seg_s_ * IDX_TOPB * 4) != cudaSuccess)
            cudaGetLastError();  // [q35-rev-l1] (debug path FLASH_IDX_SEG1=0: beyond the limit its launch reports the error)
        if (idx_seg_s_ > 0) {
            icand_ = (unsigned*)dalloc((size_t)MAXM * idx_seg_s_ * IDX_TOPB * 4);
            ictr_ = (unsigned*)dalloc((size_t)MAXM * 4);
            CUDA_CHECK(cudaMemset(ictr_, 0, (size_t)MAXM * 4));
            iscnt_ = (unsigned*)dalloc((size_t)MAXM * idx_seg_s_ * 4);
            {  // [q35-rev-m3] k_idx_select_seg's blocks spin on lower segments of their row: launches only while every
               // block of the grid can be resident at once (else k_idx_select)
                int nb = 0, nsm = 0;
                CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, k_idx_select_seg, 512, 0));
                CUDA_CHECK(cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev_));
                isel_cap_ = nb * nsm;
                CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, k_idx_select_seg, 256, 0));
                isel_cap256_ = nb * nsm;  // [q4-idx-tc-dec] the same at 256 threads (FLASH_IDX_SELSEG256)
            }
            isdone_ = (unsigned*)dalloc((size_t)MAXM * 4);
            if (p_.ngpu > 1) ithr_ = (unsigned*)dalloc((size_t)MAXM * 4);  // [e-idxsel-tp]
            CUDA_CHECK(cudaMemset(iscnt_, 0, (size_t)MAXM * idx_seg_s_ * 4));
            CUDA_CHECK(cudaMemset(isdone_, 0, (size_t)MAXM * 4));
        }
    }
    {  // the local block keys in shared memory when they fit (3 cards at 262144: 87.5 KB), else in place of the scores
        int optin = 0;
        CUDA_CHECK(cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev_));
        const size_t kb = std::max<size_t>((size_t)lbc_ * 4, 1024);
        idx_gk_ = kb + 2048 > (size_t)optin;
        if (!idx_gk_) CUDA_CHECK(smem_raise(dev_, k_idx_local<false>, (int)kb));
    }
    alloc_slots();  // recurrent state of the other sequence slots (kv_seq.cu), before the expert budget
    const double mem_w1 = wbytes_ / 1e9;
    load_deferred_groups();
    if (env_int("FLASH_MEM_SPLIT", 0))
        fprintf(stderr, "[mem] GPU%d rank %d: weights loaded before the state %.2f GB, state / buffers / KV %.2f GB (KV rows %lld), expert groups %.2f GB\n",
                dev_, p_.rank, mem_w0, mem_w1 - mem_w0, (long long)rows_, wbytes_ / 1e9 - mem_w1);
    ec_init();
    pfs_init();
    oom_reserve_take();  // emergency reserve (FLASH_OOM_RESERVE_MB), out of the margin left after the budget
    if (kvs_) {
        CHECK(dec_k_ && !qsa_a_ && env_int("FLASH_ATTN_TC", 2) == 2,
              "flash: FLASH_KV_STREAM needs the default attention kernels (FLASH_ATTN_DEC, FLASH_ATTN_TC=2, no FLASH_QSA_A)");
        if (!ec_n_ || !ec_on_) kvs_set_pe(kvs_P_);
        if (kvh_lazy_) {  // pinned at start: one sequence of max_ctx; then one slab ahead of the regions' top
            CUDA_CHECK(cudaSetDevice(dev_));
            const int r1 = std::min(rows_, (srows_ + kvh_slab_ - 1) / kvh_slab_ * kvh_slab_);
            kvh_pin(0, r1);
            size_t rowb = 0;
            for (auto& a : kvh_arr_) rowb += a.row;
            kvs_host_ = (size_t)r1 * rowb;
            kvh_pinned_ = kvh_min_ = r1;
        }
        fprintf(stderr, "[flash] GPU%d KV in RAM: pool %d rows (%lld positions, %.2f GB host%s), block cache %d x 4 rows per layer (%.0f MB), indexer keys %.0f MB\n",
                dev_, rows_, (long long)rows_ / p_.own * p_.period, (double)rows_ * kv_ram_tok_bytes() / 1e9,
                kvh_lazy_ ? ", pinned as used" : ", pinned at start", kvs_P_,
                kvs_P_ * IDX_R * kv_ram_tok_bytes() / 1e6, (double)KV_LAYERS * rows_ / IDX_R * IDX_HD * 2 / 1e6);
    }
}

// [det-2card] a mode A stage's exact-sum buffers: batches of FLASH_PFB_BIG rows (8192 where a stage has no band, 4096 on one)
size_t Worker::stage_det_bytes() {
    if (!env_int("FLASH_DETERMINISTIC", 0)) return 0;
    const int rows = flash_pp::batch_buf_rows(std::max(env_int("FLASH_PFB", 2048), env_int("FLASH_PFB_BIG", 8192)), PFM);
    return (size_t)rows * det_row_bytes() + det_sp_bytes();
}
