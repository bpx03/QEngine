// Flash-Next / Qwen4 engine: VRAM pressure (other processes take memory). Lines 3982-4363 of flash.cu before the R5 split.
// Holds: g_vstate, vmove_begin / vmove_end, pp_hold_*, vmm_groups, set_serving, vram_quiesce / vram_move / vram_reclaim / vram_lend / vram_regrow / vram_tick, card_peer_bytes, load_margin*.
// A piece of engine.cu, included there inside namespace flash (after load_alloc.cuh); not a standalone file.
// ---------------------------------------------------------------- VRAM pressure (other processes take memory)
namespace {
std::atomic<int> g_vstate{0};  // 0 idle, 1 a chunk move, 2 a prompt in the pipeline (mode A)
}  // namespace
bool Worker::vmove_begin() { int z = 0; return g_vstate.compare_exchange_strong(z, 1); }
void Worker::vmove_end() { g_vstate.store(0); }
void Worker::pp_hold_begin() {
    for (int z = 0; !g_vstate.compare_exchange_weak(z, 2); z = 0) std::this_thread::yield();
}
void Worker::pp_hold_end() { g_vstate.store(0); }
namespace {
double vnow() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
bool vmm_host_ok(int dev) {
    CUdevice cd;
    int a = 0, b = 0;
    if (cuDeviceGet(&cd, dev) != CUDA_SUCCESS) return false;
    cuDeviceGetAttribute(&a, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, cd);
    cuDeviceGetAttribute(&b, CU_DEVICE_ATTRIBUTE_HOST_NUMA_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, cd);
    return a && b;
}
}  // namespace

char* Worker::vmm_groups(size_t bytes, const std::vector<double>& hot) {
    static const bool on = env_int("FLASH_VRAM_ADAPT", 1) != 0;
    if (!on || !vmm_host_ok(dev_)) return nullptr;
    CUdevice cd;
    if (cuDeviceGet(&cd, dev_) != CUDA_SUCCESS) return nullptr;
    CUmemAllocationProp pr = {};
    pr.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    pr.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    pr.location.id = cd;
    size_t g = 0;
    if (cuMemGetAllocationGranularity(&g, &pr, CU_MEM_ALLOC_GRANULARITY_MINIMUM) != CUDA_SUCCESS || !g) return nullptr;
    static const size_t chunk = std::max<size_t>(1, env_int("FLASH_VRAM_CHUNK_MB", 32)) << 20;
    const size_t ch = (chunk + g - 1) / g * g, total = (bytes + g - 1) / g * g;
    CUdeviceptr va = 0;
    if (cuMemAddressReserve(&va, total, g, 0, 0) != CUDA_SUCCESS) return nullptr;
    std::vector<VChunk> made;
    auto undo = [&] {
        for (auto& c : made) { cuMemUnmap((CUdeviceptr)(uintptr_t)c.va, c.bytes); cuMemRelease(c.hdev); }
        cuMemAddressFree(va, total);
        (void)cudaGetLastError();
        return (char*)nullptr;
    };
    for (size_t off = 0; off < total; off += ch) {
        const size_t sz = std::min(ch, total - off);
        CUmemGenericAllocationHandle h;
        if (cuMemCreate(&h, sz, &pr, 0) != CUDA_SUCCESS) return undo();
        if (cuMemMap(va + off, sz, 0, h, 0) != CUDA_SUCCESS) { cuMemRelease(h); return undo(); }
        const size_t g0 = off / GRP_BYTES, g1 = std::min(hot.size(), (off + sz + GRP_BYTES - 1) / GRP_BYTES);
        double hs = 0;
        for (size_t i = g0; i < g1; i++) hs = std::max(hs, hot[i]);  // a chunk is as hot as its hottest group
        made.push_back({(char*)(uintptr_t)(va + off), sz, (unsigned long long)h, 0, hs, false});
    }
    // read by this card; in mode A also by the stages of the other cards (shared expert views)
    std::vector<CUmemAccessDesc> ad;
    int nd = 0;
    cudaGetDeviceCount(&nd);
    for (int d = 0; d < nd; d++) {
        int can = d == dev_;
        if (!can) cudaDeviceCanAccessPeer(&can, d, dev_);
        if (!can) continue;
        if (!vmm_host_ok(d)) return undo();  // (a moved chunk is host memory every reader maps: all must support it, L5)
        CUmemAccessDesc x = {};
        x.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        x.location.id = d;
        x.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        ad.push_back(x);
    }
    if (cuMemSetAccess(va, total, ad.data(), ad.size()) != CUDA_SUCCESS) return undo();
    CUDA_CHECK(cudaMemsetAsync((void*)(uintptr_t)va, 0, total, st_));
    CUDA_CHECK(cudaStreamSynchronize(st_));
    wbytes_ += total;
    allocs_.push_back({(void*)(uintptr_t)va, total});
    {  // [q4-i59] its mappings (the chunks; their handles stay in vch_)
        std::vector<size_t> segs;
        for (auto& c : made) segs.push_back(c.bytes);
        vmm_ranges_.push_back({(uintptr_t)va, segs});
    }
    vch_.insert(vch_.end(), made.begin(), made.end());
    return (char*)(uintptr_t)va;
}

void Worker::set_serving() {
    vready_ = true;
    bool anyres = false;  // ([small-vram] review L8: no resident routed group at all, e.g. an 8 GB card: nothing to move)
    for (const Layer& L : L_) anyres |= L.ndev > 0;
    if (vch_.empty() && p_.rank == 0 && !views() && anyres)
        fprintf(stderr, "[flash] VRAM pressure: resident expert groups are not movable on this start (FLASH_VRAM_ADAPT=0, no VMM, or "
                "no deferred group load): VRAM taken by other processes is met by dropping graphs only\n");
    else if (vch_.empty() && p_.rank == 0 && !views())
        fprintf(stderr, "[flash] VRAM pressure: no routed expert group is resident on this card (all in host memory): VRAM taken by "
                "other processes is met by dropping graphs and the expert cache\n");
}

void Worker::vram_quiesce() {
    for (cudaStream_t s : {st_, cst_, cst2_, pfs_, pfs2_, lkst_, hopst_, xcs_, dst_, ec_cs_})  // (every stream this worker made)
        if (s) CUDA_CHECK(cudaStreamSynchronize(s));
}

// Moves chunk contents between device and host memory at the same VA: new memory mapped at a staging VA, copied there
// (the groups are read-only weights: copied while kernels run), every stream of this worker idle, then the chunk's VA
// remapped to the new memory and the old memory released. At most FLASH_VRAM_STEP_MB per call (bounded host time).
size_t Worker::vram_move(bool to_host, size_t want) {
    static const size_t step = std::max<size_t>(1, env_int("FLASH_VRAM_STEP_MB", 256)) << 20;
    auto& vch = vch_;
    auto& vtmp = vtmp_;
    auto& vtmp_bytes = vtmp_bytes_;
    auto& host_bytes = vhost_bytes_;
    const int dev = dev_;
    cudaStream_t vst = vst_;
    CUdevice cd;
    if (cuDeviceGet(&cd, dev) != CUDA_SUCCESS) return 0;
    int numa = -1;
    cuDeviceGetAttribute(&numa, CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID, cd);
    CUmemAllocationProp pr = {};
    pr.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    if (to_host) { pr.location.type = CU_MEM_LOCATION_TYPE_HOST_NUMA; pr.location.id = numa < 0 ? 0 : numa; }
    else { pr.location.type = CU_MEM_LOCATION_TYPE_DEVICE; pr.location.id = cd; }
    if (g_vstate.load() != 0) {  // mode A: a prompt is in the pipeline: no staging now (it would be discarded), back off
        vback_ = vnow() + 1.0;
        return 0;
    }
    std::vector<size_t> pick;
    size_t tot = 0;
    size_t lim = std::min(want, step);
    if (to_host) {  // pinned host memory: never past the host's margin (memory_host.h), else the OOM killer
        const size_t hr = qe_hostmem::headroom(true), keep = (size_t)2 << 30;
        if (hr < lim + keep) {
            if (!vhost_short_logged_)
                fprintf(stderr, "[flash] GPU%d VRAM pressure: host memory short (MemAvailable %.1f GB, margin %.1f GB): resident expert "
                        "groups stay on the card%s\n", dev, qe_hostmem::available() / 1e9, qe_hostmem::margin() / 1e9,
                        hr > keep ? " (fewer moved)" : "");
            vhost_short_logged_ = true;
            lim = hr > keep ? hr - keep : 0;
            if (lim < ((size_t)32 << 20)) return 0;
        } else {
            vhost_short_logged_ = false;
        }
        for (size_t i = 0; i < vch.size() && tot < lim; i++)
            if (!vch[i].host) { pick.push_back(i); tot += vch[i].bytes; }
    } else {
        for (size_t i = vch.size(); i-- > 0;)  // hottest first back (chunks larger than what is left are skipped)
            if (vch[i].host && tot + vch[i].bytes <= lim) { pick.push_back(i); tot += vch[i].bytes; }
    }
    if (pick.empty()) return 0;
    if (vtmp_bytes < tot) {
        if (vtmp) cuMemAddressFree((CUdeviceptr)vtmp, vtmp_bytes);
        vtmp = 0;
        vtmp_bytes = std::max(tot, step);
        CUdeviceptr v = 0;
        if (cuMemAddressReserve(&v, vtmp_bytes, 0, 0, 0) != CUDA_SUCCESS) { vtmp_bytes = 0; (void)cudaGetLastError(); return 0; }
        vtmp = (unsigned long long)v;
    }
    CUmemAccessDesc me = {};
    me.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    me.location.id = cd;
    me.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    std::vector<CUmemAccessDesc> all;
    int nd = 0;
    cudaGetDeviceCount(&nd);
    for (int d = 0; d < nd; d++) {
        int can = d == dev;
        if (!can) cudaDeviceCanAccessPeer(&can, d, dev);
        if (!can) continue;
        CUmemAccessDesc x = me;
        x.location.id = d;
        all.push_back(x);
    }
    QeWdSlow slow;  // (driver calls that may take a while: the peers' watchdogs wait instead of trapping)
    std::vector<unsigned long long> nh;
    size_t off = 0;
    for (size_t j = 0; j < pick.size(); j++) {
        auto& c = vch[pick[j]];
        CUmemGenericAllocationHandle h;
        if (cuMemCreate(&h, c.bytes, &pr, 0) != CUDA_SUCCESS) break;  // no host / device memory for it: stop here
        if (cuMemMap((CUdeviceptr)vtmp + off, c.bytes, 0, h, 0) != CUDA_SUCCESS) { cuMemRelease(h); break; }
        if (cuMemSetAccess((CUdeviceptr)vtmp + off, c.bytes, &me, 1) != CUDA_SUCCESS) {
            cuMemUnmap((CUdeviceptr)vtmp + off, c.bytes);
            cuMemRelease(h);
            break;
        }
        CUDA_CHECK(cudaMemcpyAsync((char*)(uintptr_t)vtmp + off, c.va, c.bytes, cudaMemcpyDefault, vst));
        nh.push_back((unsigned long long)h);
        off += c.bytes;
    }
    (void)cudaGetLastError();
    CUDA_CHECK(cudaStreamSynchronize(vst));
    if (!vmove_begin()) {  // mode A: a prompt is in the pipeline (the stages read these groups): not now
        for (size_t j = 0, o2 = 0; j < nh.size(); o2 += vch[pick[j]].bytes, j++) {
            cuMemUnmap((CUdeviceptr)vtmp + o2, vch[pick[j]].bytes);
            cuMemRelease((CUmemGenericAllocationHandle)nh[j]);
        }
        return 0;
    }
    vram_quiesce();
    size_t moved = 0;
    off = 0;
    for (size_t j = 0; j < nh.size(); j++) {
        auto& c = vch[pick[j]];
        const CUdeviceptr va = (CUdeviceptr)(uintptr_t)c.va;
        CHECK(cuMemUnmap(va, c.bytes) == CUDA_SUCCESS, "flash: VRAM move: unmap failed");
        CHECK(cuMemMap(va, c.bytes, 0, (CUmemGenericAllocationHandle)nh[j], 0) == CUDA_SUCCESS, "flash: VRAM move: map failed");
        CHECK(cuMemSetAccess(va, c.bytes, all.data(), all.size()) == CUDA_SUCCESS, "flash: VRAM move: access failed");
        CHECK(cuMemUnmap((CUdeviceptr)vtmp + off, c.bytes) == CUDA_SUCCESS, "flash: VRAM move: unmap of the staging VA failed");
        cuMemRelease(to_host ? c.hdev : c.hhost);  // the old memory: freed (VRAM back to the driver / host memory unpinned)
        if (to_host) { c.hhost = nh[j]; c.hdev = 0; host_bytes += c.bytes; }
        else { c.hdev = nh[j]; c.hhost = 0; host_bytes -= c.bytes; }
        c.host = to_host;
        moved += c.bytes;
        off += c.bytes;
    }
    vmove_end();
    return moved;
}

size_t Worker::vram_reclaim(size_t need, const char* why) {
    if (!vadapt_ || need == 0) return 0;
    if (vtid_.load() != std::thread::id{} && !vram_owner_here()) return 0;  // (only this worker's serving thread moves its chunks)
    CUDA_CHECK(cudaSetDevice(dev_));
    cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(st_, &cs) != cudaSuccess || cs != cudaStreamCaptureStatusNone) { (void)cudaGetLastError(); return 0; }
    if (!vst_) mkstream(&vst_, cudaStreamNonBlocking, 0);
    const double t0 = vnow(), f0 = free_bytes() / 1048576.0;
    const size_t m = vram_move(true, need);
    if (m) {
        vlog_moved_ += m;
        if (t0 - vlog_ > 2.0 || why) {
            fprintf(stderr, "[flash] GPU%d VRAM pressure (%s): %.0f MB free, %.0f MB of resident expert groups moved to host "
                    "memory (%.0f MB host-backed now, %.0f ms), %.0f MB free after\n", dev_, why ? why : "free memory below the low mark",
                    f0, vlog_moved_ / 1048576.0, vhost_bytes_ / 1048576.0, (vnow() - t0) * 1e3, free_bytes() / 1048576.0);
            vlog_ = t0;
            vlog_moved_ = 0;
        }
    }
    return m;
}

size_t Worker::vram_lend(size_t need, const char* why) {
    if (!vadapt_ || need == 0) return 0;
    // ([q4int2-review M2] the caller holds the driver gate, so the owning serving thread is not inside a move; mode B,
    // whose stage threads step on their own, never lends: qe_vram_lend)
    const std::thread::id prev = vtid_.exchange(std::this_thread::get_id());
    if (vlend_free_ < 0 && !vhost_bytes_) {  // [i71-vision-lend] the level to return to
        vlend_free_ = (long long)free_bytes();
        vlend_sum_ = vlend_free_ + (long long)wbytes_ + card_peer_bytes(nullptr);
    }
    const size_t m = vram_reclaim(need, why);
    if (!vhost_bytes_) vlend_free_ = -1;  // (nothing moved)
    vtid_.store(prev);
    return m;
}

// (owner only: vram_tick takes ownership only on a serving thread or when nobody owns the moves, review R6-L2)
size_t Worker::vram_regrow(size_t max_bytes) {
    if (!vadapt_ || (!vhost_bytes_ && !fx_off_bytes_)) return 0;
    if (vtid_.load() != std::thread::id{} && !vram_owner_here()) return 0;
    CUDA_CHECK(cudaSetDevice(dev_));
    if (!vhost_bytes_) return ec_fx_regrow(max_bytes);  // [q4-i59 M3a] the hot resident chunks first, then the fx pieces
    if (!vst_) mkstream(&vst_, cudaStreamNonBlocking, 0);
    const double t0 = vnow();
    const size_t m = vram_move(false, max_bytes);
    if (!vhost_bytes_) vlend_free_ = -1;  // [i71-vision-lend] every lent group is back
    if (m)
        fprintf(stderr, "[flash] GPU%d VRAM free again: %.0f MB of expert groups back on the device (%.0f MB still host-backed, "
                "%.0f ms), %.0f MB free\n", dev_, m / 1048576.0, vhost_bytes_ / 1048576.0, (vnow() - t0) * 1e3, free_bytes() / 1048576.0);
    return m;
}

// [q4-vram-cw] the card peers' tracked device bytes (own memory, not the band / views they map) + their graphs' estimate;
// *slack: their untracked growth allowance (workspaces). Read from this worker's thread while the peers run on theirs:
// relaxed word reads (a value one allocation old is fine for a 200 ms check)
long long Worker::card_peer_bytes(long long* slack) const {
    long long b = 0, sl = 0;
    for (const Worker* w : card_peers_) {
        b += (long long)__atomic_load_n(&w->wbytes_, __ATOMIC_RELAXED) - (long long)__atomic_load_n(&w->vhost_bytes_, __ATOMIC_RELAXED) +
             (long long)w->gbytes_.load(std::memory_order_relaxed);
        sl += (long long)w->gbudget_ + (64LL << 20);
    }
    if (slack) *slack = sl;
    return b;
}

void Worker::vram_tick() {
    if (!vadapt_) return;
    // ownership of the expert-group moves: taken by a thread that drives the workers (tl_serving), or when nobody owns
    // them; any other caller leaves them to the owner (so vram_regrow / vram_reclaim's owner checks can fail, R6-L2)
    if (!vram_owner_here()) {
        if (!tl_serving && vtid_.load() != std::thread::id{}) return;
        vtid_.store(std::this_thread::get_id());
    }
    static const double every = env_int("FLASH_VRAM_CHECK_MS", 200) / 1e3;
    const double now = vnow();
    if (now - vlast_ < every || now < vback_) return;
    vlast_ = now;
    static const size_t low = (size_t)env_int("FLASH_VRAM_LOW_MB", 128) << 20, target = (size_t)env_int("FLASH_VRAM_TARGET_MB", 256) << 20;
    const size_t fr = free_bytes();
    // what other processes took (their growth since the start): only that is given back, and it comes back as soon as
    // they give it up again (review H1: the engine's own graph / workspace growth used to move experts for good)
    // [q4-vram-cw] + the other workers of this process on this card (D3 C workers, stages): their bytes and graphs are own
    long long peer_slack = 0;
    const long long own = (long long)wbytes_ - (long long)vhost_bytes_ + card_peer_bytes(&peer_slack);
    // (NVML on demand below the low mark; while groups are host-backed every 2 s for the way back, else every 10 s)
    const double tl0 = vwatch_.t_last;
    const long long og = vwatch_.growth_lazy(fr < low, vhost_bytes_ > 0 ? 2.0 : 10.0, vnow, dev_, fr, own,
                                             (long long)gbudget_ + (128LL << 20) + peer_slack, "[flash]");
    static const bool vlog = env_int("FLASH_VRAM_LOG", 0) != 0;  // (diagnostic: one line per sample)
    if (vlog && vwatch_.t_last != tl0)
        fprintf(stderr, "[flash] GPU%d VRAM check: free %.0f MB, own %.0f MB (other workers on this card %.0f MB), others' growth "
                "%.0f MB (judged by mode %d), host-backed %.0f MB\n", dev_, fr / 1048576.0, own / 1048576.0,
                card_peer_bytes(nullptr) / 1048576.0, og / 1048576.0, vwatch_.mode, vhost_bytes_ / 1048576.0);
    // ([q4-i59 M3a] the fx pieces given back count like host-backed chunks: what this card gave the others)
    const long long host = (long long)vhost_bytes_ + (long long)fx_off_bytes_;
    if (fr < low && og > (128LL << 20)) {  // short of memory, and others caused it: what they took, at most (review N-M3)
        const long long want = std::min<long long>((long long)(target - fr), og + (64LL << 20) - host);
        // [q4-i59 M3a] the dedicated expert-cache slots (colder groups, no copy) first, then the resident chunks
        if (want > 0) {
            const size_t m = ec_fx_shed((size_t)want);
            if ((long long)m < want) vram_reclaim((size_t)(want - (long long)m), nullptr);
        }
        return;
    }
    // back: what is host-backed beyond what the others still hold (all of it once they are down to 64 MB), as far as
    // the low mark + 64 MB stay free (review N-M4: the way back completes)
    // (16 MB above the low mark: a card whose steady free sits near it, the desktop card, still takes its last chunk
    // back; a shrink needs the others to grow too, so this does not swing back)
    // [i71-vision-lend] after a lend (the server's vision encoder) down to the free level the card had before it, when that
    // was below the low mark (a card the start filled up): the groups it borrowed all come back once it is done
    long long fl = (long long)low + (16LL << 20);
    if (vlend_free_ >= 0) {
        // (untracked growth since the lend began; another process's growth past 64 MB is kept host-backed by keep_host below)
        const long long grew = vlend_sum_ - ((long long)fr + own);
        fl = std::max(0LL, std::min(fl, vlend_free_ - std::max(0LL, grew)));
    }
    if (host > 0 && (long long)fr > fl) {
        const long long keep_host = og > (64LL << 20) ? og : 0;
        const long long back = std::min<long long>({host - keep_host, (long long)fr - fl, 256LL << 20});
        if (back > 0) vram_regrow((size_t)back);
    }
}

// [q4-two-small-r2fix] (review M2) one computation for the load (Worker::load_margin) and the small-mode fit before it
// (load_margin_total_mb): at = the TP rank, or the card for the pipeline modes
Worker::LoadMargin Worker::load_margin_at(int at) {
    LoadMargin m;
    // free VRAM left after the resident groups: "256" for every card or a list per rank,
    // e.g. "256,2048,256" (room for the desktop on GPU1); a short list repeats its last value
    double margin_mb = 256;
    if (const char* e = env_str("FLASH_EC_MARGIN_MB")) {
        std::stringstream ss(e);
        int i = 0;
        // TP: one value per rank, as in 1.3.3 (= per card in --devices order); the pipeline modes index by the card
        // (CUDA ordinal): every stage is rank 0 there, and the desktop card's margin must follow the card (review comm F7)
        for (std::string x; std::getline(ss, x, ',') && i <= at; i++) margin_mb = atof(x.c_str());
    }
    m.user_mb = margin_mb;  // FLASH_EC_MARGIN_MB of this card
    // host memory registered after load (archive slabs + pinned prefixes, in the background): its GPU page tables
    // take 2 MB per GB on every card, outside the old margin (issue #3: 56 GB -> 112 MB of the 256 MB margin)
    static const double reg_rate = env_double("FLASH_PIN_VRAM_MB_PER_GB", 2.0);
    // (re-clamped here, after this card's host experts are pinned: the plan of qe_create was sized before them, so a
    // low-RAM host was charged for archive room it can never pin; fix_133_134 review #7)
    const double plan = std::min(g_host_reg_plan, std::max(0.0, (double)qe_hostmem::available(true) - (double)qe_hostmem::margin()));
    m.hostreg_mb = std::max(0.0, reg_rate) * plan / 1e9;
    margin_mb += m.hostreg_mb;
    // the emergency graph reserve (oom_reserve_take, after the budget) comes out of the host-registration share when
    // there is one; without it (archive off, little host RAM) it is added here, so the runtime allocations keep the
    // full margin of 1.3.2 (review 2026-11-01 #4)
    if (m.hostreg_mb <= 0) margin_mb += (double)oom_reserve_mb();
    // the cached CUDA graphs' working set (memory_graph.h): its own room, kept by the graph budget (graph_fit). Up to
    // 1.3.4 the graphs lived in FLASH_EC_MARGIN_MB; part of it (graph_oom::kGraphInMarginMb, at most half the margin)
    // is charged to the graph room, the rest is added (review F6: the full 256 MB on top cost 2 cards 1.6 % decode)
    // (kept once per card: the last worker loaded on a card leaves the margin free, so several workers on one card
    // share it, review F1)
    long long def_gmb = graph_oom::kGraphMbDefault;
    if (!env_set("FLASH_GRAPH_MB")) {
        int cur_dev = 0;
        cudaDeviceProp pr{};
        if (cudaGetDevice(&cur_dev) == cudaSuccess &&
            cudaGetDeviceProperties(&pr, cur_dev) == cudaSuccess &&
            pr.totalGlobalMem >= (20ULL << 30)) {
            def_gmb = graph_oom::kGraphMbLarge;
        }
    }
    m.graph_mb = std::max(0LL, env_ll("FLASH_GRAPH_MB", def_gmb));
    m.graph_add_mb = std::max(0.0, (double)m.graph_mb - std::min((double)graph_oom::kGraphInMarginMb, m.user_mb / 2));
    margin_mb += m.graph_add_mb;
    m.total_mb = margin_mb;
    return m;
}
Worker::LoadMargin Worker::load_margin() const { return load_margin_at(p_.pp() ? dev_ : p_.rank); }
double load_margin_total_mb(int at) { return Worker::load_margin_at(at).total_mb; }

