// Flash-Next / Qwen4 engine: [q4pp-lend] the stage band in the TP rank's KV arrays, deferred groups. Lines 4364-5016 of flash.cu before the R5 split.
// Holds: set_pp_lend, pp_lend_want / pp_lend_res, stage_arena_bytes, vmm_map3, set_arena, arena_map, lend_note / lend_fits, stage_take, cp_take, cp_band_init / cp_release, view_resident, pfs_alloc_fit, load_deferred_groups.
// A piece of engine.cu, included there inside namespace flash (after memory.cuh); not a standalone file.
// ---------------------------------------------------------------- [q4pp-lend] the stage band in the TP rank's KV arrays
static std::mutex g_lend_mu;
static std::map<int, size_t> g_lend_want;
Worker::D3Gate Worker::s_d3_gate_ = nullptr;
void* Worker::s_d3_ctx_ = nullptr;
void Worker::set_pp_lend(int dev, size_t bytes) { std::lock_guard<std::mutex> lk(g_lend_mu); g_lend_want[dev] = bytes; }
static bool pp_lend_res() { static const bool on = env_int("FLASH_PP_LEND_RES", 0) != 0; return on; }
static size_t pp_lend_want(int dev) {
    if (!env_int("FLASH_PP_LEND", 1)) return 0;
    std::lock_guard<std::mutex> lk(g_lend_mu);
    auto it = g_lend_want.find(dev);
    return it == g_lend_want.end() ? 0 : it->second;
}
// what a stage maps from the band: its QSA layers' K / V for ctx positions, the batch buffers (4096 + one chunk rows),
// the P2P receive buffers, the other ranks' expert groups of its layers (each mapping rounded to 2 MB)
size_t Worker::stage_arena_bytes(int l0, int l1, bool last, bool mtp, int ctx, int ng, int brows) {
    const size_t g = (size_t)2 << 20;
    auto rg = [&](size_t b) { return (b + g - 1) / g * g; };
    int nq = 0;
    for (int li = l0; li < l1; li++) nq += li % 4 == 3;
    if (last && mtp) nq++;
    size_t b = (size_t)nq * 2 * rg((size_t)ctx * NKV * kv_hb());
    const int rows = brows + PFM + PFM;  // (rows_of(brows): the batch rows + one chunk)
    for (size_t rb : bt_row_bytes()) b += rg((size_t)rows * rb);
    if (l0 > 0) b += 2 * rg((size_t)rows * RW * 4);
    const long long per_layer = ((NE + 1) * NGRP * (ng - 1) + ng - 1) / ng + 2;
    if (pp_lend_res()) b += rg((size_t)(l1 - l0) * per_layer * GRP_BYTES) + ((size_t)l1 - l0) * GRP_BYTES * 4;
    else b += rg((size_t)2 * per_layer * GRP_BYTES);  // the staging ring
    return b + (b / 50);  // + 2 %
}
char* Worker::vmm_map3(size_t head_bytes, size_t lend_chunks, size_t al_chunks) {
    const size_t g = al_gran_, total = head_bytes + (lend_chunks + al_chunks) * g;
    CUdevice cd;
    if (cuDeviceGet(&cd, dev_) != CUDA_SUCCESS) return nullptr;
    CUmemAllocationProp pr = {};
    pr.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    pr.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    pr.location.id = cd;
    CUdeviceptr va = 0;
    if (cuMemAddressReserve(&va, total, g, 0, 0) != CUDA_SUCCESS) return nullptr;
    if (head_bytes) {
        CUmemGenericAllocationHandle h;
        if (cuMemCreate(&h, head_bytes, &pr, 0) != CUDA_SUCCESS) return nullptr;
        if (cuMemMap(va, head_bytes, 0, h, 0) != CUDA_SUCCESS) return nullptr;
        cuMemRelease(h);
    }
    for (size_t i = 0; i < lend_chunks + al_chunks; i++) {
        CUmemGenericAllocationHandle h;
        if (cuMemCreate(&h, g, &pr, 0) != CUDA_SUCCESS) return nullptr;
        (i < lend_chunks ? lend_pool_ : al_pool_).push_back((unsigned long long)h);  // kept: mapped again by the stage / batches
        if (cuMemMap(va + head_bytes + i * g, g, 0, h, 0) != CUDA_SUCCESS) return nullptr;
    }
    std::vector<CUmemAccessDesc> ad(al_ndev_);
    for (int i = 0; i < al_ndev_; i++) {
        ad[i].location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        ad[i].location.id = al_devs_[i];
        ad[i].flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    }
    if (cuMemSetAccess(va, total, ad.data(), ad.size()) != CUDA_SUCCESS) return nullptr;
    void* p = (void*)(uintptr_t)va;
    CUDA_CHECK(cudaMemsetAsync(p, 0, total, st_));
    CUDA_CHECK(cudaStreamSynchronize(st_));
    wbytes_ += total;
    allocs_.push_back({p, total});
    {  // [q4-i59] its mappings (head, then the band / tail chunks; their handles stay in lend_pool_ / al_pool_)
        std::vector<size_t> segs;
        if (head_bytes) segs.push_back(head_bytes);
        segs.insert(segs.end(), lend_chunks + al_chunks, g);
        vmm_ranges_.push_back({(uintptr_t)va, segs});
    }
    return (char*)p;
}
void Worker::set_arena(const Worker* tp) {
    if (!tp || tp->device() != dev_ || tp->lend_pool_.empty()) return;
    arena_ = tp->lend_pool_;
    arena_g_ = tp->al_gran_;
    arena_next_ = 0;
    // [q4cp-tp] a context-parallel worker (full layers, views): the band's chunks highest first, interleaved over the TP
    // rank's K / V arrays, so its fixed buffers sit at the top and the per-prompt K / V scratch right below them
    // (FLASH_CP_DYN=0: the K / V for the whole context in the band, as a pipeline stage)
    static const bool dyn = env_int("FLASH_CP_DYN", 1) != 0;
    if (dyn && views() && p_.first() && p_.last() && p_.ngpu == 1) {
        const size_t nper = tp->lend_arr_ / tp->al_gran_, narr = nper ? tp->lend_pool_.size() / nper : 0;
        if (nper && narr * nper == tp->lend_pool_.size()) {
            arena_.clear();
            for (size_t k = nper; k-- > 0;)
                for (size_t a = 0; a < narr; a++) arena_.push_back(tp->lend_pool_[a * nper + k]);
            cpdyn_ = true;
            cp_nper_ = nper;
            cp_narr_ = narr;
            cp_tpoff_ = tp->lend_off_;
        }
    }
}
// the next chunks of the band as one VA range (this card + every card with peer access to it: P2P receive rows, the
// hand-over's peer copies); clear: zeroed at every take (accumulators). Out of band chunks: own memory (logged)
char* Worker::arena_map(size_t bytes, bool clear) {
    const size_t g = arena_g_, n = (bytes + g - 1) / g;
    if (arena_next_ + n > arena_.size()) {
        fprintf(stderr, "[flash] GPU%d stage: the TP rank's band is short by %.0f MB: own memory for this buffer\n", dev_,
                (double)(arena_next_ + n - arena_.size()) * g / 1048576.0);
        return (char*)dalloc(bytes);
    }
    CUdeviceptr va = 0;
    CHECK(cuMemAddressReserve(&va, n * g, g, 0, 0) == CUDA_SUCCESS, "flash: stage band: address reserve failed");
    for (size_t i = 0; i < n; i++)
        CHECK(cuMemMap(va + i * g, g, 0, (CUmemGenericAllocationHandle)arena_[arena_next_ + i], 0) == CUDA_SUCCESS, "flash: stage band: map failed");
    arena_next_ += n;
    int nd = 0;
    CUDA_CHECK(cudaGetDeviceCount(&nd));
    std::vector<CUmemAccessDesc> ad;
    for (int d = 0; d < nd; d++) {
        int can = d == dev_;
        if (d != dev_ && cudaDeviceCanAccessPeer(&can, d, dev_) != cudaSuccess) { (void)cudaGetLastError(); can = 0; }
        if (!can) continue;
        CUmemAccessDesc a = {};
        a.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        a.location.id = d;
        a.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        ad.push_back(a);
    }
    CHECK(cuMemSetAccess(va, n * g, ad.data(), ad.size()) == CUDA_SUCCESS, "flash: stage band: access failed");
    char* p = (char*)(uintptr_t)va;
    if (clear) arena_clear_.push_back({p, bytes});
    allocs_.push_back({p, n * g});
    vmm_ranges_.push_back({(uintptr_t)va, std::vector<size_t>(n, g)});  // [q4-i59] (the TP rank's chunks: unmapped only)
    return p;
}
static long long lend_rows_of(long long pos, int period, int own) { return (pos + period - 1) / period * own + 256; }
void Worker::lend_note(long long ctx_abs) {
    const long long c = std::max<long long>(ctx_abs, kv_top_);
    if ((size_t)lend_rows_of(c, p_.period, p_.own) * NKV * kv_hb() > (lend_fix_ ? lend_fix_ : lend_off_)) lend_dirty_ = true;
}
bool Worker::lend_fits(long long ctx_abs) const {
    if (!lend_arr_) return false;
    const long long c = std::max<long long>(ctx_abs, kv_top_);
    return (size_t)lend_rows_of(c, p_.period, p_.own) * NKV * kv_hb() <= lend_line_off();
}
bool Worker::stage_take(Worker* tp, long long tp_ctx_abs) {
    if (arena_.empty()) return true;  // (own memory: always)
    if (!tp->lend_fits(tp_ctx_abs)) return false;
    CUDA_CHECK(cudaSetDevice(dev_));
    if (tp->lend_dirty_ || !arena_valid_) {
        const auto t0 = std::chrono::steady_clock::now();
        size_t cp = 0;
        for (int li = 0; li < (int)L_.size() && li < (int)vsrc_.size() && !vres_own_; li++) {
            const Layer& L = L_[li];
            for (int j = 0; j < (int)L.cdev.size(); j++) {
                if (L.cdev[j] != 2) continue;
                int e = j + 1;
                while (e < (int)L.cdev.size() && L.cdev[e] == 2 && L.csrc_h[e] == L.csrc_h[e - 1] + GRP_BYTES &&
                       vsrc_[li][e] == vsrc_[li][e - 1] + GRP_BYTES) e++;
                CUDA_CHECK(cudaMemcpyAsync((void*)L.csrc_h[j], vsrc_[li][j], (size_t)(e - j) * GRP_BYTES, cudaMemcpyDefault, st_));
                cp += (size_t)(e - j) * GRP_BYTES;
                j = e - 1;
            }
        }
        for (auto& [p, b] : arena_clear_) CUDA_CHECK(cudaMemsetAsync(p, 0, b, st_));
        CUDA_CHECK(cudaStreamSynchronize(st_));
        static const bool lg = env_int("FLASH_PP_LEND_LOG", 1) != 0;
        if (lg) fprintf(stderr, "[flash] GPU%d stage takes the band: %.2f GB of resident groups copied again, scratch zeroed (%.0f ms)\n", dev_,
                        cp / 1e9, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        arena_valid_ = true;
        tp->lend_dirty_ = false;
    }
    return true;
}

bool Worker::cp_take(Worker* tp, int n, long long tp_ctx_abs) {
    if (!cpdyn_) return stage_take(tp, tp_ctx_abs);
    CUDA_CHECK(cudaSetDevice(dev_));
    const size_t g = arena_g_, rb = (size_t)NKV * kv_hb();
    cp_band_init(tp);
    const size_t cpa = ((size_t)n * rb + g - 1) / g, D = cpa * cp_kvva_.size();
    CHECK(cpa * g <= cp_kvres_, "flash: context-parallel prompt of %d positions > the worker's context", n);
    if (cp_dyn0_ + D > arena_.size()) return false;  // (the band cannot hold this prompt's K / V: TP)
    const size_t klow = cp_nper_ - 1 - (cp_dyn0_ + D - 1) / cp_narr_;
    const size_t low = cp_tpoff_ + klow * g;
    const size_t prev = tp->lend_low_;
    tp->lend_low_ = low;
    if (!stage_take(tp, tp_ctx_abs)) { tp->lend_low_ = prev; return false; }
    // the scratch mapping (VA fixed: captured graphs stay valid); every card with peer access may write it (the peer's pushes)
    int nd = 0;
    CUDA_CHECK(cudaGetDeviceCount(&nd));
    std::vector<CUmemAccessDesc> ad;
    for (int d = 0; d < nd; d++) {
        int can = d == dev_;
        if (d != dev_ && cudaDeviceCanAccessPeer(&can, d, dev_) != cudaSuccess) { (void)cudaGetLastError(); can = 0; }
        if (!can) continue;
        CUmemAccessDesc a = {};
        a.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        a.location.id = d;
        a.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        ad.push_back(a);
    }
    CUDA_CHECK(cudaDeviceSynchronize());  // (nothing of this worker reads the old mapping any more)
    for (size_t j = 0; j < cp_kvva_.size(); j++) {
        const CUdeviceptr va = (CUdeviceptr)cp_kvva_[j];
        if (cp_kvmap_[j]) CHECK(cuMemUnmap(va, cp_kvmap_[j]) == CUDA_SUCCESS, "flash: context-parallel K / V: unmap failed");
        for (size_t i = 0; i < cpa; i++)
            CHECK(cuMemMap(va + i * g, g, 0, (CUmemGenericAllocationHandle)arena_[cp_dyn0_ + j * cpa + i], 0) == CUDA_SUCCESS,
                  "flash: context-parallel K / V: map failed");
        CHECK(cuMemSetAccess(va, cpa * g, ad.data(), ad.size()) == CUDA_SUCCESS, "flash: context-parallel K / V: access failed");
        cp_kvmap_[j] = cpa * g;
    }
    static const bool lg = env_int("FLASH_CP_DYN_LOG", 0) != 0;
    if (lg) fprintf(stderr, "[flash] GPU%d context-parallel scratch for %d positions: %.0f MB of the band, TP rows below %.0f %% of the arrays\n",
                    dev_, n, D * g / 1048576.0, 100.0 * low / (double)(tp->lend_off_ + tp->lend_arr_));
    return true;
}
void Worker::cp_band_init(Worker* tp) {
    if (!cpdyn_ || cp_dyn0_) return;
    cp_dyn0_ = arena_next_;  // (the fixed buffers are mapped by now: the scratch starts below them)
    tp->lend_fix_ = cp_tpoff_ + (cp_nper_ - (cp_dyn0_ + cp_narr_ - 1) / cp_narr_) * arena_g_;
    tp->lend_low_ = tp->lend_fix_;
    fprintf(stderr, "[flash] GPU%d context-parallel band: fixed buffers %.0f MB at the top, the K / V scratch per prompt below; idle TP pool "
            "up to %.0f %% of the K / V arrays\n", dev_, cp_dyn0_ * arena_g_ / 1048576.0,
            100.0 * tp->lend_fix_ / (double)(tp->lend_off_ + tp->lend_arr_ + tp->al_arr_));
}
void Worker::cp_release(Worker* tp) {
    if (!cpdyn_ || !tp) return;
    tp->lend_low_ = tp->lend_fix_;  // (the scratch chunks stay mapped here; the TP pool may write them until the next take)
}

// [q4pp-res] resident view groups. Free memory (minus keep_b) holds the groups [x, ncold) of every stage layer plus a
// staging ring of 2 x x groups for the rest; x is the smallest that fits (0: every group resident, no ring). Copies go
// peer-to-peer (or from the TP ranks' host copies) once, here. Sources never move (view_groups), so the copies stay valid.
int Worker::view_resident(long long keep_b, bool own) {
    int nl = 0, mx = 0;
    long long tot = 0;
    for (const Layer& L : L_)
        if (L.here && L.ncold > 0) { nl++; mx = std::max(mx, L.ncold); tot += L.ncold; }
    if (!nl) return 0;
    const long long gb = (long long)GRP_BYTES;
    // (a stage on the TP rank's band: what is left of it, one mapping; else free VRAM)
    const bool band = !arena_.empty() && !own;
    vres_own_ = own;
    const long long room = band ? (long long)((arena_.size() - arena_next_) * arena_g_ - arena_g_) / gb
                                           : std::max(0LL, (long long)free_bytes() - keep_b - (64LL << 20)) / gb;  // groups
    // groups needed for x: sum over layers of max(0, ncold - x) + 2 x (ring)
    auto need = [&](int x) {
        long long n = 2LL * x;
        for (const Layer& L : L_) if (L.here) n += std::max(0, L.ncold - x);
        return n;
    };
    int x = 0;
    while (x < mx && need(x) > room) x++;
    if (x >= mx) {
        fprintf(stderr, "[flash] GPU%d stage view groups: no room for resident copies (%.2f GB free, %.2f GB kept)\n", dev_,
                free_bytes() / 1e9, keep_b / 1e9);
        return mx;
    }
    long long n = need(x) - 2LL * x;
    if (band) {
        if (x > 0) {  // a ring of 2 x x groups comes out of free VRAM, not the band: the band holds the rest (as many as fit)
            x = 0;
            while (x < mx && need(x) - 2LL * x > room) x++;
            n = need(x) - 2LL * x;
        }
        vres_ = arena_map((size_t)n * GRP_BYTES, false);
    } else
        for (;;) {
            if ((vres_ = (char*)dalloc_try((size_t)n * GRP_BYTES))) break;
            if (++x >= mx) return mx;
            n = need(x) - 2LL * x;
        }
    vsrc_.clear();
    for (Layer& L : L_) vsrc_.push_back(L.here ? L.csrc_h : std::vector<const char*>());
    vres_n_ = n;
    vres_x_ = x;
    const auto t0 = std::chrono::steady_clock::now();
    long long at = 0;
    for (Layer& L : L_) {
        if (!L.here) continue;
        for (int j = x; j < L.ncold; j++) {
            char* d = vres_ + (size_t)at++ * GRP_BYTES;
            // contiguous source runs in one copy
            int e = j + 1;
            while (e < L.ncold && L.csrc_h[e] == L.csrc_h[e - 1] + GRP_BYTES) e++;
            CUDA_CHECK(cudaMemcpyAsync(d, L.csrc_h[j], (size_t)(e - j) * GRP_BYTES, cudaMemcpyDefault, st_));
            for (int q = j; q < e; q++) {
                L.csrc[q] = L.csrc_h[q] = d + (size_t)(q - j) * GRP_BYTES;
                L.cdev[q] = 2;
            }
            at += e - j - 1;
            j = e - 1;
        }
    }
    CUDA_CHECK(cudaStreamSynchronize(st_));
    arena_valid_ = true;  // (on the band: valid until the TP rank writes there, lend_note / stage_take)
    fprintf(stderr, "[flash] GPU%d stage view groups: %.2f GB resident copies (%lld groups, %.0f ms), %d per layer staged\n", dev_,
            n * (double)GRP_BYTES / 1e9, n,
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(), x);
    return x;
}

void Worker::pfs_alloc_fit(int cap, int cap0, long long keep_b) {
    const int want = cap, want0 = cap0;
    cap0 = std::min(cap0, cap);
    const long long gb = (long long)GRP_BYTES;
    auto room = [&] { return std::max(0LL, (long long)free_bytes() - keep_b - (2LL << 20)) / (2 * gb); };  // groups per half
    pfs_ring_ = pfs_ext_ = nullptr;
    // the ring proper: what fits (keep_b 0: the budget reserved it, so the first try fits), then a few smaller tries
    if (keep_b > 0 && arena_.empty()) cap0 = (int)std::min<long long>(cap0, room());
    if (!arena_.empty() && cap0 > 0) pfs_ring_ = arena_map((size_t)2 * cap0 * GRP_BYTES, false);  // [q4pp-lend] in the band
    while (cap0 > 0 && !pfs_ring_ && !(pfs_ring_ = (char*)dalloc_try((size_t)2 * cap0 * GRP_BYTES))) cap0 = std::min<long long>(cap0 * 7 / 8, room());
    if (cap0 < want0) cap = cap0;  // (the extension continues the ring's positions: no extension past a shorter ring)
    if (cap > cap0) {  // the extension: a bt region (expert-cache slots outside big batches)
        int nx = cap - cap0;
        if (keep_b > 0) nx = (int)std::min<long long>(nx, room());
        while (nx > 0 && !(pfs_ext_ = (char*)dalloc_try((size_t)2 * nx * GRP_BYTES))) nx = std::min<long long>(nx * 7 / 8, room());
        cap = cap0 + nx;
        if (pfs_ext_) {
            const size_t xb = (size_t)2 * nx * GRP_BYTES;
            bt_regs_.push_back({pfs_ext_, xb});
            lend_own_.push_back({(uintptr_t)pfs_ext_, 0});
        }
    }
    pfs_cap_ = pfs_ring_ ? cap : 0;
    pfs_cap0_ = pfs_ring_ ? cap0 : 0;
    pfs_resv_ = 2LL * pfs_cap_ * gb;
    if (pfs_cap_ < want)
        fprintf(stderr, "[flash] GPU%d prefill staging ring reduced to 2 x %d groups (%d of them in the extension; wanted 2 x %d, "
                "%d in the extension): %.0f MB free, %.0f MB kept for the card's margin; the other cold groups are read "
                "zero-copy\n", dev_, pfs_cap_, pfs_cap_ - pfs_cap0_, want, want - want0, free_bytes() / 1048576.0, keep_b / 1048576.0);
}

// Trunk expert groups after all other allocations (weights, the full max_ctx KV pool + MTP, buffers): free device
// memory minus a margin (FLASH_EC_MARGIN_MB, default 256: graphs, lazy library allocations) decides how many of this
// card's routed groups stay on the device; the coldest (static cold list first, then by router-trace prior, then by
// index) are host-backed (pinned, full copy) and cached dynamically in the KV tail. The shared expert stays on device.
void Worker::load_deferred_groups() {
    small_abort_point();  // ([q4-two-small-r2fix] review L1)
    {  // the layers this worker reads from the files (shared expert views read none): their pages go once every rank is done
        for (auto& d : ec_defer_l_)
            if (!views()) g_load_drop.expect(d.st, d.pre);
        g_load_drop.ready();
    }
    // lazily grown GEMM workspaces (gemm.cu tl_alloc): reserved here per device, before the budget, for the largest
    // prefill chunk; a later growth that runs out of memory drops this card's cached graphs and retries (not while
    // capturing). Both are per device: this runs on the loader thread, the card is served from another one
    // every worker of the card in one list (mode A: a TP rank and a pipeline stage share a card): a growth that runs out
    // of memory drops the cached graphs of all of them that are not capturing (the memory may be any worker's)
    {
        std::lock_guard<std::mutex> lk(gemm_hook_mu());
        std::map<int, std::vector<Worker*>>& card = gemm_hook_card();
        card[dev_].push_back(this);
        // (flash_run drives a card's workers one phase at a time: mode A's stage workers prefill, then the TP ranks
        // decode, so a hook never drops graphs another thread is launching; the server refuses PP modes)
        gemm_set_oom_hook([](void* c) -> int {
            std::lock_guard<std::mutex> lk(gemm_hook_mu());
            int n = 0;
            bool any = false;
            for (Worker* k : *static_cast<std::vector<Worker*>*>(c)) {
                if (k->cp_on() != tl_cp_thread) continue;  // [q4int2-review M8] (D3: the other side's thread launches them)
                if (!k->st_) continue;  // [q4-i59 L2] a released D3 C worker (release_failed_load): nothing of it is left
                cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
                if (cudaStreamIsCapturing(k->st_, &cs) != cudaSuccess || cs != cudaStreamCaptureStatusNone) continue;
                n += k->drop_all_graphs(nullptr);
                any = true;
            }
            if (n > 0) return n;  // (the cheap, recoverable step first: graphs come back on demand)
            // then resident expert groups to host memory: only the worker whose serving thread hit the OOM moves its own
            // chunks (a foreign thread would race its moves and launches), never inside its capture
            // (the serving thread changed and has not ticked yet, review N-L5: the worker of this thread's device
            // adopts it; the old thread no longer drives it, vram_move keeps its g_vstate precheck)
            bool owner = false;
            for (Worker* k : *static_cast<std::vector<Worker*>*>(c)) owner |= k->vram_owner_here();
            if (!owner && tl_serving) {  // (only a thread that drives the workers, never a foreign one, R5-L7)
                int d = -1;
                if (cudaGetDevice(&d) != cudaSuccess) { (void)cudaGetLastError(); d = -1; }
                for (Worker* k : *static_cast<std::vector<Worker*>*>(c))
                    if (k->dev_ == d && k->vadapt_) {
                        k->vtid_.store(std::this_thread::get_id());
                        fprintf(stderr, "[flash] GPU%d: out of memory on a new serving thread, it takes over the expert-group moves\n", d);
                    }
            }
            for (Worker* k : *static_cast<std::vector<Worker*>*>(c)) {
                if (!k->st_ || !k->vram_owner_here()) continue;
                cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
                if (cudaStreamIsCapturing(k->st_, &cs) != cudaSuccess || cs != cudaStreamCaptureStatusNone) { (void)cudaGetLastError(); continue; }
                if (k->vram_reclaim((size_t)256 << 20, "GEMM workspace out of memory")) return 1;
            }
            return any ? 0 : -1;
        }, &card[dev_]);
    }
    // per-thread stack (local memory) for the largest kernel frame, reserved here before the budget. The context
    // starts with a 1024 B limit and grows it at the first launch of a kernel with a bigger frame
    // (was sample_rows_slots_kernel, 1056 B, until perf G cut it to 800 B; kept as a safety net for any later frame
    // above 1024 B: the first batched step with sampling, decode or prefill_multi). That growth is
    // a device allocation inside the launch: on a card the cached graphs have filled to a few MB it fails as
    // cudaErrorMemoryAllocation and the step aborts (final build check 1.3.1: first shared prefill batch after the 90K
    // bench). FLASH_STACK_RESERVE=0: off (lazy growth as before; for the repro)
    if (env_int("FLASH_STACK_RESERVE", 1)) {
        size_t cur = 0;
        CUDA_CHECK(cudaDeviceGetLimit(&cur, cudaLimitStackSize));
        const size_t need = sample_stack_need();
        if (need > cur) {
            const double f0 = free_bytes();
            CUDA_CHECK(cudaDeviceSetLimit(cudaLimitStackSize, need));
            if (p_.rank == 0)
                fprintf(stderr, "[flash] kernel stack reserved at load: %zu B per thread (default %zu), %.1f MB per card\n",
                        need, cur, (f0 - free_bytes()) / 1048576.0);
        }
    }
    {
        const double f0 = free_bytes();
        gemm_reserve_ws(PFM, std::max(H, NQ * HD / std::max(1, p_.ngpu)), (size_t)8 << 20);
        dn_chunk_reserve(p_.v1 - p_.v0, PFM);  // the chunked delta rule's scratch (gdn prefill, chunks of <= PFM rows)
        if (p_.rank == 0) fprintf(stderr, "[flash] GEMM + DeltaNet workspaces reserved at load: %.1f MB per card\n", (f0 - free_bytes()) / 1048576.0);
    }
    if (views()) {  // shared expert views: no budget (no own groups); the ring holds a layer's cold groups (capped)
        int mx = 0;
        for (const Layer& L : L_) if (L.here) mx = std::max(mx, L.ncold);
        const int pfs_mb = env_int("FLASH_PF_STAGE_MB", 512), pfs_xmb = env_int("FLASH_PF_STAGE_XMB", 2048);
        // [q4pp-res] the peer's groups resident here as far as the card allows; the ring stages only the rest
        // (a stage on the TP rank's band: the groups stay staged per batch, the ring in the band; FLASH_PP_LEND_RES=1: resident
        // copies in the band too, a larger band)
        // [q4cp-tp] FLASH_CP_VRES_OWN=1 (default): a band worker without FLASH_PP_LEND_RES keeps as many peer copies
        // resident as its own free memory holds (the band then carries only K / V, batch rows and the ring)
        static const bool vown_env = env_int("FLASH_CP_VRES_OWN", 1) != 0;  // (pf2c review L1: only the env part static)
        const bool vown = vown_env && p_.first() && p_.last();
        if (env_int("FLASH_PP_VIEW_RES", 1) && mx > 0 && (arena_.empty() || pp_lend_res()))
            mx = view_resident((long long)(load_margin().total_mb * 1048576.0));
        else if (env_int("FLASH_PP_VIEW_RES", 1) && mx > 0 && vown)
            mx = view_resident((long long)(load_margin().total_mb * 1048576.0), true);
        if (pfs_mb > 0 && mx > 0) {
            const long long cap_b = std::max<long long>((long long)pfs_mb, (long long)pfs_xmb) * 1048576 / GRP_BYTES;
            const long long ring = std::min<long long>(2LL * mx, cap_b);
            const long long ring0 = std::min<long long>(ring, (long long)pfs_mb * 1048576 / GRP_BYTES);
            // no expert budget here, so nothing reserved the ring: it takes what is free above the card's margin
            // (a stage next to a TP rank on its card: the rank's margin stays free), smaller when it does not fit
            pfs_alloc_fit((int)(ring / 2), (int)(ring0 / 2), (long long)(load_margin().total_mb * 1048576.0));
        }
        long long npeer = 0, nhost = 0;
        for (const Layer& L : L_)
            for (char d : L.cdev) (d ? npeer : nhost)++;
        long long nres = 0;
        for (const Layer& L : L_)
            for (char d : L.cdev) nres += d == 2;
        npeer -= nres;
        fprintf(stderr, "[flash] GPU%d stage expert views (TP rank %d): %d layers, staged cold groups per layer <= %d (%.2f GB from host, "
                "%.2f GB from peer VRAM, %.2f GB resident copies), staging ring 2 x %d groups\n", dev_, vown_, p_.l1 - p_.l0, mx,
                nhost * (double)GRP_BYTES / 1e9, npeer * (double)GRP_BYTES / 1e9, nres * (double)GRP_BYTES / 1e9, pfs_cap_);
        ec_defer_l_.clear();
        return;
    }
    if (ec_defer_l_.empty()) {
        (void)dt_pf_settle(0);  // ([disk-tier-r5bfix] review L3: no budget here, no disk tier: the usual batch, nothing backed)
        return;
    }
    std::vector<char> incold((size_t)LAYERS * NE, 0);
    for (int li = 0; li < LAYERS && li < (int)cold_.size(); li++)
        for (int e : cold_[li]) incold[(size_t)li * NE + e] = 1;
    struct G { double hot; int li, k; };
    std::vector<G> gs;
    long long shbytes = 0;  // the local shared-expert groups' device bytes (slots, or [q35-nf4 M1] INT8 records)
    for (auto& d : ec_defer_l_) {
#ifdef QE_Q35
        bool sh8 = false;
        (void)nf4_layer_format(*d.st, d.pre, sh8);
        const long long shb = sh8 ? (long long)SH8_BYTES : (long long)GRP_BYTES;
#else
        const long long shb = GRP_BYTES;
#endif
        for (int k = 0; k < (NE + 1) * NGRP; k++) {
            if (p_.gcard[k] != p_.rank) continue;
            const int e = k / NGRP;
            if (e == NE) { shbytes += shb; continue; }
            const double pr = (int)ec_prior_.size() == LAYERS * NE ? ec_prior_[(size_t)d.li * NE + e] : 0.0;
            gs.push_back({(incold[(size_t)d.li * NE + e] ? -1.0 : 0.0) + pr, d.li, k});
        }
    }
    std::stable_sort(gs.begin(), gs.end(), [](const G& a, const G& b) { return a.hot < b.hot; });
    const LoadMargin lm = load_margin();
    long long fr = (long long)free_bytes();  // ([disk-tier-r5bfix] again after the disk tier's big batch is backed: below)
    if (lm.hostreg_mb > 0 && p_.rank == 0)
        fprintf(stderr, "[flash] expert budget: %.0f MB per card kept for the GPU mappings of %.1f GB of host memory registered "
                "after load (archive + pinned prefixes)\n", lm.hostreg_mb, lm.hostreg_mb / std::max(1e-9, env_double("FLASH_PIN_VRAM_MB_PER_GB", 2.0)));
    gbudget_ = ((size_t)lm.graph_mb << 20) / (size_t)card_workers_;
    if (lm.graph_mb > 0 && p_.rank == 0)
        fprintf(stderr, "[flash] expert budget: %lld MB per card for the cached CUDA graphs (FLASH_GRAPH_MB), %.0f MB of it on "
                "top of FLASH_EC_MARGIN_MB\n", lm.graph_mb, lm.graph_add_mb);
    const double margin_mb = lm.total_mb;
    // + per layer: gmap, allocation rounding (2 MiB), the cache table (8 B per group)
    const long long other = shbytes + (long long)ec_defer_l_.size() * (2 << 20) + (long long)gs.size() * 8;
    // ((review N1) one formula for the budget and the check below: the bytes above the margin + tables, then this worker's share)
    const long long want = (long long)(margin_mb * 1048576.0) + other;
    long long avail = fr - want;
    long long nres = (long long)((double)avail * card_share_) / (long long)GRP_BYTES;
    // [q4-two-small-r2] small mode with the in-process retry armed (one card, or two cards in TP2): when the memory left here is
    // below the margin + the per-layer tables (other processes took VRAM during the load), even zero resident groups would eat
    // the margin, and the rest of the load (the shared-expert records, the staging, the graphs while serving) ran the card to
    // 0 MB: an out of memory a few allocations later (2 x 8 GB, 1.7 GiB taken: 8 retries each at 1-2 MB free, exit 3), or a
    // start whose graphs could not instantiate. Stop here instead, before any group, with the bytes short: the retry lowers
    // the context by that much at once (small_step) instead of 1/8 per try
    // At the lowest context (8,192 tokens) there is no lower step: the load goes on below its margin (never refuse what loads; the
    // staging ring below then keeps the margin free instead of taking it, and the VRAM-pressure paths handle the rest)
    // ([q4-two-small-r2fix] review L2: at the lowest context fewer slots are the lower step, when there are several, not fixed by
    // FLASH_MAX_SEQS and not lazy; flash_pp::small_budget_check)
    const bool squeezed = g_small_card() && avail < 0;  // ([q4-two-small-r2fix] review M3: the staging ring's rule below)
    if (squeezed && g_load_oom_throw) {
        const long long sh = -avail;
        const int ns = num_slots() ? num_slots() : std::clamp(max_seqs_env(), 1, kMaxSlots);
        const flash_pp::SmallBudget act = flash_pp::small_budget_check((double)avail, max_ctx_, ns, env_set("FLASH_MAX_SEQS"),
                                                                       slot_lazy_flag().load());
        if (act == flash_pp::SmallBudget::Short) {
            fprintf(stderr, "[flash] GPU%d: %.0f MB free for the expert groups, below the %.0f MB margin + %.0f MB of per-layer tables "
                    "the load keeps free (other processes took VRAM during the load?): %.0f MB short, %s\n", dev_,
                    fr / 1048576.0, margin_mb, other / 1048576.0, sh / 1048576.0,
                    max_ctx_ > 8192 ? "the context goes lower" : "fewer sequence slots at the lowest context");
            for (long long cur = g_small_short().load(); sh > cur && !g_small_short().compare_exchange_weak(cur, sh);) {}
            fflush(stderr);
            throw QeDevOom();
        }
        fprintf(stderr, "[flash] GPU%d: %.0f MB free for the expert groups at the lowest context, %.0f MB below the %.0f MB margin + "
                "%.0f MB of per-layer tables: every routed group host-backed, the staging ring only above the margin; the margin "
                "is short while other processes hold that VRAM (cached graphs are rebuilt as memory allows)\n", dev_, fr / 1048576.0,
                sh / 1048576.0, margin_mb, other / 1048576.0);
    }
    nres = std::max(0LL, std::min<long long>(nres, gs.size()));
    // prefill staging ring (2 x the most cold groups of a layer, capped by FLASH_PF_STAGE_MB): its groups come out of the
    // resident budget (the budget, the per-layer cold counts and the ring size settle in a few rounds)
    static const int pfs_mb = env_int("FLASH_PF_STAGE_MB", 512);
    // FLASH_PF_STAGE_XMB (default 1024, 0 off): the ring grows to hold every cold group of a layer (up to this size);
    // the part past FLASH_PF_STAGE_MB is lent to the expert cache between big batches (2 GPUs: ~620 cold groups per
    // layer vs 529 in a 512 MB ring; the rest was read zero-copy, ~2x per batch, over the PCIe link the ring copies
    // already keep busy, and those layers fell back to whole-batch MoE with the atomics down: 90K 22.1 -> 17.4 s)
    // pipeline stages (1 rank: a layer's ~1,070+ cold groups on 2 cards): up to 2048 MB, so the ring holds every cold
    // group of a layer (mode B 2 cards 90K 16.67 -> 14.49 s at 4096-row batches); TP keeps 1024
    const int pfs_xmb = env_int("FLASH_PF_STAGE_XMB", p_.pp() ? 2048 : 1024);
    long long ring0 = 0, ring = 0;
    // own ring: its groups come out of the resident budget ([disk-tier-r23fix] review L5: settled before the disk tier's decision,
    // which sees the host-backed groups as they would be with the ring)
    long long nres0 = nres;
    long long nres_ring = nres;
    auto ring_settle = [&] {
        nres_ring = nres0;
        if (pfs_mb <= 0) return;
        const long long cap_b = std::max<long long>((long long)pfs_mb, (long long)pfs_xmb) * 1048576 / GRP_BYTES;
        for (int it = 0; it < 4; it++) {
            std::map<int, int> per;
            int mx = 0;
            for (size_t i = 0; i < gs.size() - (size_t)nres_ring; i++) mx = std::max(mx, ++per[gs[i].li]);
            ring = std::min<long long>(2LL * mx, cap_b);
            ring0 = std::min<long long>(ring, (long long)pfs_mb * 1048576 / GRP_BYTES);
            nres_ring = std::max(0LL, nres0 - ring);
        }
    };
    ring_settle();
#ifdef QE_Q35
    {  // [disk-tier-r2 / r3] the disk tier: on when the host plan's RAM tier cannot hold the host-backed groups (or FLASH_DISK_TIER=1)
        std::vector<int> wf(LAYERS, 0);
        for (auto& d : ec_defer_l_) {
            bool sh8 = false;
            wf[d.li] = g_grp_bytes == GRP_BYTES6 ? 4 : nf4_layer_format(*d.st, d.pre, sh8);
        }
        // ([disk-tier-r5bfix] review M1: the cold count of the usual batch's layout; the big batch is not backed yet)
        // ([q4-two-small-r3fix] review L5: and the host-backed experts, for the two-card tier split by slot bytes)
        const long long ncg = std::max(0LL, (long long)gs.size() - nres_ring);
        std::set<long long> ckeys;
        for (long long i = 0; i < ncg; i++) ckeys.insert((long long)gs[i].li * (NE + 1) + gs[i].k / NGRP);
        dt_decide(ncg, (long long)ckeys.size(), wf);
        // [disk-tier-r5b] one disk pass per prompt: the tier on, the big batch's reserved rows are backed now (what fits above the
        // margin) and the budget is taken again from what is free; the tier off, nothing was backed (the default layout)
        // ([q4-two-small-r3fix] review M4: a card holding all its groups backs it only above them and its ring)
        if (dt_pf_settle(avail, ((long long)gs.size() + ring) * (long long)GRP_BYTES) > 0) {
            fr = (long long)free_bytes();
            avail = fr - want;
            nres = std::max(0LL, std::min<long long>((long long)((double)avail * card_share_) / (long long)GRP_BYTES, gs.size()));
            nres0 = nres;
            ring_settle();
        }
    }
#endif
    // [disk-tier-r5] FLASH_DISK_STAGE=1 (opt-in): the disk tier keeps the staging ring, its own part cut to FLASH_DISK_STAGE0_MB
    // (default 64; the rest is the extension, which the expert cache borrows outside big batches). Default: no ring, prefill reads
    // the RAM tier's slots through the gate (next layer read ahead) and the ring's VRAM stays resident groups, as R3 (8 GB card /
    // 16 GB host, 8K first token, same session: 4.39 s without the ring vs 4.61 s with it: the staged layers read more experts)
    // [disk-tier-r5b] also for the exact staging (FLASH_DISK_XSTAGE, default on): the same ring, filled after each layer's gate
    const bool dstage = dt_ && (env_int("FLASH_DISK_STAGE", 0) != 0 || dt_xstage_env());
    if (pfs_mb > 0 && (!dt_ || dstage)) {
        nres = nres_ring;
        pfs_cap_ = (int)(ring / 2);
        pfs_cap0_ = (int)(ring0 / 2);
        if (dt_)
            pfs_cap0_ = (int)std::max(1LL, std::min<long long>(pfs_cap0_, (long long)std::max(1, env_int("FLASH_DISK_STAGE0_MB", 64)) * 1048576 /
                                                                                 (long long)GRP_BYTES / 2));
        pfs_resv_ = ring * (long long)GRP_BYTES;
    }
    if (format_ == WeightFormat::Int8)
        nres = std::max(0LL, nres - std::max(0LL, 3LL * 64 * (long long)GRP_BYTES - (long long)pfs_resv_) / (long long)GRP_BYTES);
    const size_t ncold = gs.size() - nres;
    std::map<int, std::vector<char>> isc;
    for (auto& d : ec_defer_l_) isc[d.li].assign((NE + 1) * NGRP, 0);
    for (size_t i = 0; i < ncold; i++) isc[gs[i].li][gs[i].k] = 1;
    for (size_t i = 0; i < ec_defer_l_.size(); i++) {
        auto& d = ec_defer_l_[i];
        small_abort_point();  // ([q4-two-small-r2fix] review L1)
        if (i + 1 < ec_defer_l_.size()) prefetch_experts(*ec_defer_l_[i + 1].st, ec_defer_l_[i + 1].pre, false);
        load_groups(*d.st, L_[d.li], d.pre, isc[d.li]);
        g_load_drop.done(d.st, d.pre);  // (load_groups read the mapping synchronously)
    }
    g_s1.release();
    g_s2.release();
    g_s3.release();
    ec_defer_l_.clear();
    g_hs.release();
    // (the budget above kept the ring's bytes free: it fits unless the estimate was off; then smaller, never an abort)
    // [q4-two-small-r2] small mode, where the budget could not keep the ring's bytes (fewer resident groups fit than the ring
    // takes: VRAM taken during the load): the ring takes only what is free above the margin. It took the margin (keep 0), and
    // the first graphs then found 1-2 MB free (2 x 8 GB, 1.7 GiB taken: "graph instantiate out of memory" at start)
    // ([q4-two-small-r2fix] review M3: the whole margin only where the memory was short (squeezed) or in the disk tier (as R5b
    // measured it); a normal small-card start keeps only a FLASH_EC_MARGIN_MB above 256: flash_pp::small_ring_keep)
    const long long ring_keep = flash_pp::small_ring_keep(g_small_card(), pfs_mb > 0 && (!dt_ || dstage), dt_, squeezed, nres0, ring,
                                                          (long long)(margin_mb * 1048576.0), (long long)((lm.user_mb - 256.0) * 1048576.0));
    if (pfs_cap_ > 0) pfs_alloc_fit(pfs_cap_, pfs_cap0_, ring_keep);
    fprintf(stderr, "[flash] GPU%d group load: gather %.1f s, buffer wait %.1f s, copy + repack launches %.1f s\n", dev_, g_tg, g_tw, g_tl);
    fprintf(stderr, "[flash] GPU%d expert budget: %.2f GiB free -> %lld of %zu routed groups on the device, %zu host-backed (%.2f GB)\n",
            dev_, fr / 1073741824.0, nres, gs.size(), ncold, ncold * (double)GRP_BYTES / 1e9);
    ec_ngrp_ = gs.size();  // [qfn2-ecdecay-p2p] (ec_init / ec_rule_apply: host-backed share; budgeted loads only)
    if (!gs.empty()) {      // (review L1) the largest share over the process's ranks decides for all of them
        const int pm = (int)(1000.0 * ncold / gs.size());
        int cur = ec_cold_pm_max().load();
        while (pm > cur && !ec_cold_pm_max().compare_exchange_weak(cur, pm)) {}
    }
#ifdef QE_Q35
    if (g_grp_bytes == GRP_BYTES6 && ncold > 0) {  // [q35-int6] serves, but the host-backed groups cross PCIe on every miss
        if (p_.ngpu == 1 && !p_.pp())
            fprintf(stderr, "[flash] warning: INT6 experts (A-INT6) are sized for 2 cards: %.2f GB of them stay host-backed on GPU%d "
                    "and are read over PCIe when used (decode much slower). Run it on 2 cards (TP2), or use checkpoint A / A-NF4 "
                    "on one card\n", ncold * (double)GRP_BYTES / 1e9, dev_);
        else
            fprintf(stderr, "[flash] note: INT6 experts: %.2f GB of them host-backed on GPU%d (VRAM short; a smaller --max-ctx keeps "
                    "them all on the device)\n", ncold * (double)GRP_BYTES / 1e9, dev_);
    }
#endif
    if (dt_) dt_init();  // [disk-tier-r3] the RAM tier (seeded), the gate, the service thread
    else dt_verify_file();  // [disk-tier-r2] FLASH_DISK_VERIFY=2: this load's groups against the group file
    if (!vch_.empty()) {  // coldest chunks move first; the shared expert's last
        std::stable_sort(vch_.begin(), vch_.end(), [](const VChunk& a, const VChunk& b) { return a.hot < b.hot; });
        vadapt_ = true;  // (several workers on a card, mode A: moves only between pipelined prompts, vmove_begin)
        // (vready_: set by qe_create once the whole load is done, set_serving; a load-time dalloc still stops cleanly)
        if (p_.rank == 0)
            fprintf(stderr, "[flash] VRAM pressure: resident expert groups in %zu chunks per card (%s); when other processes take "
                    "VRAM and a card falls below %d MB free, the coldest go to host memory (up to what the others took) and come back "
                    "when they give it up (FLASH_VRAM_LOW_MB / _TARGET_MB)\n",
                    vch_.size(), card_workers_ > 1 ? "movable between pipelined prompts" : "movable", env_int("FLASH_VRAM_LOW_MB", 128));
    }
}

unsigned Worker::cold_hits() {
    CUDA_CHECK(cudaSetDevice(dev_));
    unsigned h;
    CUDA_CHECK(cudaMemcpy(&h, coldcnt_, 4, cudaMemcpyDeviceToHost));
    return h;
}

