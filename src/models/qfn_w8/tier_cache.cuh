// Flash-Next / Qwen4 engine: dynamic expert cache, slot mapping, debug checks. Lines 5017-6801 of flash.cu before the R5 split.
// Holds: cold_hits, pfs_* (prefill streaming), k_pfs_smcopy, k_zc_copy, pfs_copy, ec_init, release_failed_load, ec_add_free, ec_fx_shed / ec_fx_regrow, ec_freeze, ec_collect / ec_tick / ec_admissions / ec_issue, ss_* slots, ec_stats; debug kernels (k_nancnt, k_qnan, k_row_hash, k_cmp_rows, k_job*), ec_verify, gsum, get_stats, dump_ikb, Worker::reset.
// A piece of engine.cu, included there inside namespace flash (after memory_lend.cuh); not a standalone file.
// ---------------------------------------------------------------- dynamic expert cache
// The cold expert groups (static set, --cold) always have their full copy in mapped pinned host memory. Device copies
// live in slots carved from the unused tail of the KV pool: every QSA layer's (trunk + MTP) K and V arrays hold rows
// [0, rows_) and the positions of the context so far use rows [0, rows(ctx)) of each, so the slots are taken from the
// end of each array backward. Before every launch (ec_tick) slots that the coming forward's KV rows (+ margin) would
// overlap are given back to the KV pool (table entry -> host, slot zeroed); slots freed by a shorter context come back.
// A launch that routes to a cold group without a live device copy reads it zero-copy (as the static offload) and the
// group becomes a copy candidate: an async H2D copy on ec_cs_ into a free slot or the slot of the resident group with
// the lowest decayed access count (frequency-aware, LFU with exponential aging, + hysteresis), at most ec_maxcopy_
// per launch; the table entry switches at the first tick after the copy lands. The table is device memory read by the
// job-building kernels, updated only between launches (never inside a running graph).
void Worker::pfs_init() {
    if (!ec_n_ || !pfs_ring_) return;
    std::vector<char*> ring;  // ring position -> device address ([0, cap): half 0, [cap, 2 cap): half 1)
    for (int h = 0; h < 2; h++)
        for (int p = 0; p < pfs_cap_; p++) ring.push_back(pfs_addr(h, p));
    // the extension is lent to the cache when the cache made bt slots of it (FLASH_PFB_LEND, ec_init)
    if (pfs_ext_) {
        pfs_ext_lent_ = false;
        for (const auto& sl : ec_slots_)
            if (sl.bt && sl.addr >= pfs_ext_ && sl.addr < pfs_ext_ + (size_t)2 * (pfs_cap_ - pfs_cap0_) * GRP_BYTES) { pfs_ext_lent_ = true; break; }
    }
    for (int h = 0; h < 2; h++) {
        pfs_runs_[h].clear();
        for (int p = 0; p < pfs_cap_; p++) {
            char* a = ring[(size_t)h * pfs_cap_ + p];
            auto& rs = pfs_runs_[h];
            if (!rs.empty() && rs.back().addr + (size_t)rs.back().n * GRP_BYTES == a) rs.back().n++;
            else rs.push_back({p, 1, a});
        }
    }
    auto table = [&](int cap) {
        std::vector<uintptr_t> t(ec_n_, 0);
        for (int li = 0; li < LAYERS; li++) {
            const Layer& L = L_[li];
            for (int j = 0; j < L.ncold; j++)
                t[L.coff + j] = j < cap ? (uintptr_t)ring[(size_t)(li & 1) * pfs_cap_ + j]
                              : dt_ ? dt_absent(j)  // ([disk-tier-r5] no host copy: the gate; disk mode stages only by pfs_plan)
                                    : ((uintptr_t)cold_d(L, j) | (!L.cdev.empty() && L.cdev[j] == 2 ? 0 : 1));
        }
        uintptr_t* d = (uintptr_t*)dalloc((size_t)ec_n_ * sizeof(uintptr_t));
        CUDA_CHECK(cudaMemcpy(d, t.data(), t.size() * sizeof(uintptr_t), cudaMemcpyHostToDevice));
        return d;
    };
    pfs_tab_d_ = table(pfs_cap_);
    pfs_tab0_d_ = pfs_cap0_ < pfs_cap_ ? table(pfs_cap0_) : pfs_tab_d_;
    pfs_touch_d_ = (unsigned char*)dalloc(ec_n_);
    if (!views()) {  // staging skip: this batch's table (FLASH_PF_STAGE_SKIP)
        pfs_tabv_d_ = (uintptr_t*)dalloc((size_t)ec_n_ * sizeof(uintptr_t));
        CUDA_CHECK(cudaHostAlloc((void**)&pfs_tabv_h_, (size_t)ec_n_ * sizeof(uintptr_t), cudaHostAllocDefault));
        pfs_res_.assign(ec_n_, 0);
        pfs_plan_.assign(LAYERS, {});
    }
    mkstream(&dst_, cudaStreamNonBlocking, 0);
    for (int i = 0; i < 2; i++) {
        CUDA_CHECK(cudaEventCreateWithFlags(&pfs_cp_[i], cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&pfs_used_[i], cudaEventDisableTiming));
    }
    if (p_.rank == 0 || env_str("FLASH_PF_STAGE_LOG"))
        fprintf(stderr, "[flash] GPU%d prefill staging ring: 2 x %d groups (%.0f MB, %s, %zu + %zu copies per layer pair; %d of them per half %s)\n", dev_,
                pfs_cap_, 2.0 * pfs_cap_ * GRP_BYTES / 1e6, "own memory",
                pfs_runs_[0].size(), pfs_runs_[1].size(), pfs_cap_ - pfs_cap0_,
                pfs_ext_lent_ ? "in the extension, cache slots outside big batches" : "in the extension (own memory)");
}

// staging skip (FLASH_PF_STAGE_SKIP, default on): before a staged batch, after its ec_tick. A host-backed group whose
// expert-cache copy is live (table entry = its slot, no copy in flight) is read from that slot; the ring takes only the
// others. The slots named here keep their groups until the next ec_tick (victims of this tick's copies already point
// to the host, so they are staged). Same weights, other address: bit-identical. Off: views (stage expert views),
// FLASH_PF_STAGE_SKIP=0.
bool Worker::pfs_plan() {
    static const bool on = env_int("FLASH_PF_STAGE_SKIP", 1) != 0;
    pfs_skip_ = false;
    if (!on || !pfs_now_ || !pfs_tabv_h_ || !ec_tab_h_) return false;
    const int capn = pfs_capn();
    auto dl = dt_lock();  // ([disk-tier-r5] the mirror is the service thread's too)
    for (int li = 0; li < LAYERS; li++) {
        const Layer& L = L_[li];
        if (!L.here || !L.ncold) continue;
        for (int j = 0; j < L.ncold; j++) {
            const int ci = L.coff + j;
            const uintptr_t t = ec_tab_h_[ci];
            const bool res = !(t & 1) && !ec_pend_[ci] && !dt_is_absent(t);
            pfs_res_[ci] = res && j < capn;
            // ([disk-tier-r5] disk mode: a RAM-tier address may change under the batch (the gates evict): the groups not staged
            // and not in the expert cache go through the gate, absent)
            pfs_tabv_h_[ci] = j < capn && !res ? (uintptr_t)pfs_addr(li & 1, j) : dt_ && !res ? dt_absent(j) : t;
        }
        // runs of groups to copy within each contiguous ring segment (a run never crosses a segment boundary of the ring)
        auto& pl = pfs_plan_[li];
        pl.clear();
        const char* rs = pfs_res_.data() + L.coff;
        const int n = std::min(L.ncold, capn);
        for (const PfsRun& r : pfs_runs_[li & 1]) {
            const int e = std::min(r.p0 + r.n, n);
            for (int a = r.p0; a < e;) {
                if (rs[a]) { a++; continue; }
                int b = a + 1;
                while (b < e && !rs[b]) b++;
                pl.push_back({a, b - a});
                a = b;
            }
        }
    }
    dl = {};
    if (dt_) dt_stage_plan();  // [disk-tier-r5] the positions to stage, for the service thread
    CUDA_CHECK(cudaMemcpyAsync(pfs_tabv_d_, pfs_tabv_h_, (size_t)ec_n_ * sizeof(uintptr_t), cudaMemcpyHostToDevice, st_));
    pfs_skip_ = true;
    return true;
}

// FLASH_PF_PASS_LOG=1 (debug): per card and prefill batch, the host-backed groups the batch's rows routed to (touched)
// against those staged, bytes copied / read from cache slots, copies issued; 2: per layer too
void Worker::pfs_kv_read(std::vector<unsigned>& v) {
    v.clear();
    for (int li = 0; li <= LAYERS; li++) {
        if (li == LAYERS && !has_mtp_) break;
        Layer& L = li < LAYERS ? L_[li] : mtp_;
        if (!L.here || !L.kvp.ctl) continue;
        unsigned c[8];
        CUDA_CHECK(cudaMemcpy(c, L.kvp.ctl, sizeof c, cudaMemcpyDeviceToHost));
        v.push_back(c[3]);
        v.push_back(c[4]);
    }
}
// FLASH_PF_PASS_LOG: the KV block-cache counters at the start of a prefill batch (the log prints this batch's deltas)
void Worker::pfs_kv_snap() {
    static const int lg = env_int("FLASH_PF_PASS_LOG", 0);
    if (lg && kvs_) pfs_kv_read(kvbc_last_);
}
void Worker::pfs_log() {
    static const int lg = env_int("FLASH_PF_PASS_LOG", 0);
    if (lg && kvs_) {  // KV in RAM: block-cache loads from host (ctl[3]) and failed claims (ctl[4]) of this batch, all layers
        std::vector<unsigned> c;
        pfs_kv_read(c);
        unsigned ld = 0, fl = 0;
        if (c.size() == kvbc_last_.size())
            for (size_t k = 0; k < c.size(); k += 2) { ld += c[k] - kvbc_last_[k]; fl += c[k + 1] - kvbc_last_[k + 1]; }
        fprintf(stderr, "[pfpass] GPU%d KV block cache: %u blocks loaded from host (%.1f MB), %u claims failed\n", dev_, ld,
                ld * (double)IDX_R * kv_ram_tok_bytes() / KV_LAYERS / 1e6, fl);
    }
    if (lg && ec_n_ && ec_touch_h_) {
        const bool staged = pfs_cp_bytes_ || pfs_cp_skip_;
        std::vector<unsigned char> t(ec_n_);
        if (staged) CUDA_CHECK(cudaMemcpy(t.data(), pfs_touch_d_, ec_n_, cudaMemcpyDeviceToHost));
        else memcpy(t.data(), ec_touch_h_, ec_n_);
        long long ncold = 0, touched = 0, tres = 0, res = 0;
        std::string per;
        for (int li = 0; li < LAYERS; li++) {
            const Layer& L = L_[li];
            if (!L.here || !L.ncold) continue;
            int lt = 0;
            for (int j = 0; j < L.ncold; j++) {
                const int ci = L.coff + j;
                const bool r = !(ec_tab_h_[ci] & 1);
                res += r;
                if (t[ci]) { lt++; tres += r; }
            }
            ncold += L.ncold;
            touched += lt;
            if (lg >= 2) per += " " + std::to_string(lt) + "/" + std::to_string(L.ncold);
        }
        fprintf(stderr, "[pfpass] GPU%d %s: host-backed groups %lld (%.2f GB), %lld in cache slots; touched %lld (%.2f GB, %lld of "
                "them in cache slots); staged %.2f GB in %lld copies, %.2f GB read from cache slots instead%s%s\n", dev_,
                staged ? "staged" : "zero-copy", ncold, ncold * (double)GRP_BYTES / 1e9, res, touched, touched * (double)GRP_BYTES / 1e9,
                tres, pfs_cp_bytes_ / 1e9, pfs_cp_n_, pfs_cp_skip_ / 1e9, lg >= 2 ? "; per layer touched/cold:" : "", per.c_str());
        if (staged) CUDA_CHECK(cudaMemset(pfs_touch_d_, 0, ec_n_));
    }
    pfs_cp_bytes_ = pfs_cp_skip_ = pfs_cp_n_ = 0;
}

// [qfn-p1-stage] FLASH_PF_STAGE_MIN, else kPfStageMin with peer access when the ring (without its extension, which short
// batches do not get) holds every layer's host-backed groups on this card, kPfStageMinPart when not: a ring short of a
// layer's groups stages part of them and reads the rest zero-copy anyway (2 cards, 1024 rows: 398 ms zero-copy vs 502
// staged); without peer access a staged batch runs eagerly over host-staged exchanges (3 cards QE_P2P=0, 16K + 1024:
// pass 200 -> 255 ms staged)
int Worker::pfs_min_rows() const {
    static const int e = env_set("FLASH_PF_STAGE_MIN") ? env_int("FLASH_PF_STAGE_MIN", kPfStageMin) : -1;
    if (e >= 0) return e;
    if (!comm_.p2p) return kPfStageMinPart;
    const int cap = pfs_ext_ ? pfs_cap0_ : pfs_cap_;
    for (const Layer& L : L_)
        if (L.here && L.ncold > cap) return kPfStageMinPart;
    return kPfStageMin;
}

#ifdef _WIN32
// [win] staging copies by SM loads from the mapped host groups (FLASH_PFS_SMCOPY): under WDDM every copy of a card, both
// directions and every stream, goes through one queue, so a layer pair's staging burst (~2-3 ms) held up the prefill
// exchange copies queued after it (nsys, 3 cards 10K). Same bytes into the same ring slots: bit-identical. 10K prefill
// 2 cards 3,512 -> 3,897 tok/s, 3 cards 5,472 -> 5,658 (8 blocks; 48: no gain, 128: slower, it takes SMs from the pass)
struct PfsSmCp {
    int n;
    char* d[32];
    const char* s[32];
    unsigned long long b[32];
};
__global__ void k_pfs_smcopy(const __grid_constant__ PfsSmCp a) {
    for (int r = 0; r < a.n; r++) {
        int4* __restrict__ d = (int4*)a.d[r];
        const int4* __restrict__ s = (const int4*)a.s[r];
        const size_t n = a.b[r] / 16, stride = (size_t)gridDim.x * blockDim.x * 4;
        size_t i = (size_t)blockIdx.x * blockDim.x * 4 + threadIdx.x;
        for (; i + 3 * blockDim.x < n; i += stride) {
            const int4 v0 = __ldcs(s + i), v1 = __ldcs(s + i + blockDim.x), v2 = __ldcs(s + i + 2 * blockDim.x), v3 = __ldcs(s + i + 3 * blockDim.x);
            d[i] = v0; d[i + blockDim.x] = v1; d[i + 2 * blockDim.x] = v2; d[i + 3 * blockDim.x] = v3;
        }
        for (; i < n; i += blockDim.x) d[i] = __ldcs(s + i);
    }
}
// [win] the prefill exchanges without the copy engine (FLASH_XZC): up to 16 runs (device <-> host-mapped) by SM loads
// and stores; loads bypass the caches (host rows a peer rewrote), a system fence after the stores (the flag kernel
// after this raises the peers' flags)
struct ZcCp {
    int n;
    char* d[16];
    const char* s[16];
    unsigned b[16];
};
__global__ void k_zc_copy(const __grid_constant__ ZcCp a) {
    const size_t t0 = (size_t)blockIdx.x * blockDim.x + threadIdx.x, nt = (size_t)gridDim.x * blockDim.x;
    for (int r = 0; r < a.n; r++) {
        if ((((uintptr_t)a.d[r] | (uintptr_t)a.s[r] | a.b[r]) & 15) == 0) {
            int4* __restrict__ d = (int4*)a.d[r];
            const int4* __restrict__ s = (const int4*)a.s[r];
            const size_t n = a.b[r] / 16;
            size_t i = t0;
            for (; i + 3 * nt < n; i += 4 * nt) {
                const int4 v0 = __ldcv(s + i), v1 = __ldcv(s + i + nt), v2 = __ldcv(s + i + 2 * nt), v3 = __ldcv(s + i + 3 * nt);
                d[i] = v0; d[i + nt] = v1; d[i + 2 * nt] = v2; d[i + 3 * nt] = v3;
            }
            for (; i < n; i += nt) d[i] = __ldcv(s + i);
        } else {  // (4-byte rows: the QSA exchanges' rows are QPC * 1032 bytes)
            unsigned* __restrict__ d = (unsigned*)a.d[r];
            const unsigned* __restrict__ s = (const unsigned*)a.s[r];
            for (size_t i = t0; i < a.b[r] / 4; i += nt) d[i] = __ldcv(s + i);
        }
    }
    __threadfence_system();
}
static int xzc_bits() {  // FLASH_XZC: 1 HC all-reduce (comm), 2 row all-gather, 4 / 8 / 16 QSA q / partials / indexer keys; 0 = copies
    static const int b = env_int("FLASH_XZC", 3);
    return b;
}
static int xzc_blocks() {  // blocks of 256 threads of k_zc_copy (FLASH_XZC_CB, default 8: 16 and 32 slower)
    static const int b = std::max(1, env_int("FLASH_XZC_CB", 8));
    return b;
}
// runs of one k_zc_copy launch (a full batch launches and starts the next)
struct ZcBatch {
    ZcCp a{};
    cudaStream_t s;
    explicit ZcBatch(cudaStream_t st) : s(st) {}
    void add(void* d, const void* src, size_t bytes) {
        if (!bytes) return;
        a.d[a.n] = (char*)d; a.s[a.n] = (const char*)src; a.b[a.n] = (unsigned)bytes;
        if (++a.n == 16) go();
    }
    void go() {
        if (!a.n) return;
        k_zc_copy<<<xzc_blocks(), 256, 0, s>>>(a);
        CUDA_CHECK(cudaGetLastError());
        a.n = 0;
    }
};
static int pfs_smcopy_blocks() {  // blocks of 256 threads (default 8, without peer access); 0 = the copy engine
    static const int b = env_int("FLASH_PFS_SMCOPY", 8);
    return b;
}
#endif

// copy engine: layer li's host-backed groups (up to pfs_cap_) into ring half li & 1 (on dst_)
void Worker::pfs_copy(int li) {
    pfs_used_once_ = true;
    if (dt_) { dt_stage_copy(li); return; }  // [disk-tier-r5] from the RAM tier, at run time
    const Layer& L = L_[li];
    const int n = std::min(L.ncold, pfs_capn());
#ifdef _WIN32
    PfsSmCp sm{};
    const int smb = !comm_.p2p && !link_host_emul() && L.hgroups ? pfs_smcopy_blocks() : 0;
    auto cp = [&](char* d, size_t off, size_t bytes) {  // one run: SM copy (batched per launch) or the copy engine
        if (smb <= 0) { CUDA_CHECK(cudaMemcpyAsync(d, L.hgroups_h + off, bytes, cudaMemcpyHostToDevice, dst_)); return; }
        sm.d[sm.n] = d; sm.s[sm.n] = L.hgroups + off; sm.b[sm.n] = bytes;
        if (++sm.n == 32) { k_pfs_smcopy<<<smb, 256, 0, dst_>>>(sm); CUDA_CHECK(cudaGetLastError()); sm.n = 0; }
    };
    auto cp_flush = [&]() { if (sm.n) { k_pfs_smcopy<<<smb, 256, 0, dst_>>>(sm); CUDA_CHECK(cudaGetLastError()); sm.n = 0; } };
#else
    auto cp = [&](char* d, size_t off, size_t bytes) { CUDA_CHECK(cudaMemcpyAsync(d, L.hgroups_h + off, bytes, cudaMemcpyHostToDevice, dst_)); };
    auto cp_flush = [&]() {};
#endif
    if (pfs_skip_ && L.csrc_h.empty()) {  // only the groups not read from their cache slot (pfs_plan's runs)
        const auto& pl = pfs_plan_[li];
        auto addr = [&](int pos) -> char* {  // ring address of position pos (contiguous within a run)
            for (const PfsRun& r : pfs_runs_[li & 1])
                if (pos >= r.p0 && pos < r.p0 + r.n) return r.addr + (size_t)(pos - r.p0) * GRP_BYTES;
            return nullptr;
        };
        for (const PfsCp& c : pl) {
            cp(addr(c.a), (size_t)c.a * GRP_BYTES, (size_t)c.n * GRP_BYTES);
            if (link_host_emul()) pp_link_emul((size_t)c.n * GRP_BYTES, dst_);
            pfs_cp_bytes_ += (long long)c.n * GRP_BYTES;
            pfs_cp_n_++;
        }
        cp_flush();
        for (int j = 0; j < n; j++) pfs_cp_skip_ += pfs_res_[L.coff + j] ? GRP_BYTES : 0;
        CUDA_CHECK(cudaEventRecord(pfs_cp_[li & 1], dst_));
        return;
    }
    for (const PfsRun& r : pfs_runs_[li & 1]) {
        const int k = std::min(r.n, n - r.p0);
        if (k <= 0) break;
        if (L.csrc_h.empty()) {
            pfs_cp_bytes_ += (long long)k * GRP_BYTES;
            pfs_cp_n_++;
            cp(r.addr, (size_t)r.p0 * GRP_BYTES, (size_t)k * GRP_BYTES);
            if (link_host_emul()) pp_link_emul((size_t)k * GRP_BYTES, dst_);
            continue;
        }
        cp_flush();
        // shared expert views: one copy per run of contiguous sources (host copies of a TP rank, a peer's resident groups)
        for (int a = 0; a < k;) {
            int e = a + 1;
            while (e < k && L.csrc_h[r.p0 + e] == L.csrc_h[r.p0 + e - 1] + GRP_BYTES && L.cdev[r.p0 + e] == L.cdev[r.p0 + a]) e++;
            CUDA_CHECK(cudaMemcpyAsync(r.addr + (size_t)a * GRP_BYTES, L.csrc_h[r.p0 + a], (size_t)(e - a) * GRP_BYTES, cudaMemcpyDefault, dst_));
            if (link_host_emul()) pp_link_emul((size_t)(e - a) * GRP_BYTES, dst_);
            a = e;
        }
    }
    cp_flush();
    CUDA_CHECK(cudaEventRecord(pfs_cp_[li & 1], dst_));
}

void Worker::ec_init() {
    // [q4-ondemand] the lazy KV pool (E1) is gone: its gain was the placement, which admission-time placement and the refill
    // give without moving resident experts to host memory. Said before any early return (review L2: an
    // all-resident start has no cold groups)
    if (p_.rank == 0 && (env_set("FLASH_KV_LAZY") || env_set("FLASH_KV_LAZY_CTX")))
        fprintf(stderr, "[flash] FLASH_KV_LAZY / FLASH_KV_LAZY_CTX are ignored (removed): the KV pool is reserved whole and its "
                "unused part lends to the expert cache (FLASH_EC_REFILL)\n");
    int n = 0;
    std::vector<Layer*> ls;
    for (auto& L : L_) ls.push_back(&L);
    for (Layer* L : ls) { L->coff = n; n += L->ncold; }
    ec_n_ = n;
    ec_st_.ncold = n;
    ec_on_ = n > 0 && !(env_int("FLASH_EC", 1) == 0) && !(views() && vres_ && vres_x_ == 0);  // (all resident: nothing to cache)
    // [q4-d3-nan-rev Q] the expert-cache slots cover the K / V arrays from the top down and know the big-batch tails, not the
    // prefill-stage band [lend_off_, al_off_): cache copies and the stage's band rows could overwrite each other. Bands are
    // made only when every expert group is resident (no cold groups), so this should never fire; if it does, the cold
    // groups are read from host memory without the cache (correct, slower) instead of sharing rows with the band
    if (ec_on_ && lend_arr_) {
        ec_on_ = false;
        fprintf(stderr, "[flash] GPU%d: %d cold expert groups next to the prefill-stage band: dynamic expert cache off (host reads)\n", dev_, n);
    }
    if (!n) return;
    ec_tab_d_ = (uintptr_t*)dalloc((size_t)n * sizeof(uintptr_t));
    CUDA_CHECK(cudaHostAlloc((void**)&ec_tab_h_, (size_t)n * sizeof(uintptr_t), cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc((void**)&ec_touch_h_, n, cudaHostAllocMapped | cudaHostAllocPortable));
    memset(ec_touch_h_, 0, n);
    CUDA_CHECK(cudaHostGetDevicePointer((void**)&ec_touch_d_, ec_touch_h_, 0));
    ec_host_.resize(n);
    ec_src_.resize(n);
    std::vector<double> prior(n, 0.0);
    // [win] expert-cache admissions (Linux candidate): with many host-backed groups (2 cards: 16.7 GB per card, batched
    // steps of 16-32 rows miss ~1,100 groups per card and step) the slow decay (0.999 per launch) kept old residents
    // "hotter" than new misses, so admissions stopped at the hysteresis long before the copy cap. 0.99 per launch makes
    // the cache follow the recent routing; batched steps admit up to 128 groups per launch (ec_admit_late), single-
    // sequence launches keep 16 (128 there: 2 cards narrative 210 -> 196 tok/s, the copies compete with the step's own
    // host reads). 2 cards: decode hit rate 60 -> 70 %, c=4 252 -> 266-286 tok/s, c=8 344 -> 344-365, c=1 code
    // 225 -> 251, narrative within noise; 3 cards unchanged. Only where groups are read from changes: bit-identical.
    // FLASH_EC_DECAY / FLASH_EC_COPIES (both) / FLASH_EC_COPIES_B (batched) override.
    // [qfn2-ecdecay-p2p] Linux: the same constants where at least a third of the card's routed groups are host-backed
    // (QFN 2 cards with P2P, 52 %: c=4 52.4 -> 43.5 ms/step, c=8 97.9 -> 90.5, c=16 100.5 -> 94.9, c=1 code 309.8 -> 315.9
    // tok/s, md5 equal); fewer host-backed groups (3 cards ~19 %) keep 0.999 / the single-sequence cap
    // (the rule is applied by ec_rule_apply at the first tick: every rank's share is known then)
#ifdef _WIN32
    constexpr double kEcDecay0 = 0.99;
    constexpr int kEcCopiesB0 = 128;
#else
    constexpr double kEcDecay0 = 0.999;
    const int kEcCopiesB0 = ec_maxcopy_;
    // QFN build; TP with / without P2P and PP mode B measured (review M1: 2 cards c=4 TP 52.4 -> 43.5 ms, no P2P 53.5 -> 44.6,
    // PP 70.8-78.0 -> 64.9); several workers per card not measured: off there; budgeted loads only
    // (ec_ngrp_ from the expert budget; review N3); Qwen4 one card (~42 % host-backed) not measured: off there
#ifndef QE_Q35
    ec_rule_ = ec_ngrp_ > 0 && card_workers_ == 1 && !g_small_card();
#endif
#endif
    // [small-vram] one small card (8 / 12 / 16 GB, g_small_card): the cache holds 0-45 % of the experts and every step is
    // miss-bound, so it follows the recent routing (0.99 per launch) and admits up to 64 groups per single-sequence launch
    // (128 batched): A-KF c=1 code / narrative 12 GB 135.2 / 102.5 -> 157.1 / 121.7 tok/s, 8 GB 75.7 / 52.0 -> 92.5 / 70.2,
    // 16 GB 252.4 / 206.2 -> 286.8 / 230.0; md5 unchanged. 24 GB cards and several cards: as before, except
    // [q4-two-small-r1] two cards in small mode (smaller card < 14 GiB): both TP ranks take these constants
    const bool small = g_small_card();
    const double kEcDecay = small ? 0.99 : kEcDecay0;
    const int kEcCopiesB = small ? 128 : kEcCopiesB0;
    if (small && !env_set("FLASH_EC_COPIES")) ec_maxcopy_ = 64;
    const double decay = env_double("FLASH_EC_DECAY", kEcDecay);  // per launch
    ec_logd_ = std::log(decay);
    ec_hyst_ = env_double("FLASH_EC_HYST", ec_hyst_);
    ec_maxcopy_ = cli_ec_copies() >= 0 ? cli_ec_copies() : env_int("FLASH_EC_COPIES", ec_maxcopy_);
    ec_maxcopy_b_ = cli_ec_copies_b() >= 0 ? cli_ec_copies_b()
                  : env_int("FLASH_EC_COPIES_B", (cli_ec_copies() >= 0 || env_set("FLASH_EC_COPIES")) ? ec_maxcopy_ : kEcCopiesB);
    // [q4-ec-adapt] FLASH_EC_ADAPT (default on where it applies on Linux since [q4-e1e3-default]; =0 turns it off): a card
    // whose decode launches miss (moving decode miss rate >= 6 % with >= 16 misses per launch, e.g. one 24 GB card at
    // 32K-128K: lent KV-tail slots fill only through admissions) takes the small-card constants (decay 0.99, 64 / 128
    // admissions per launch) until the rate falls below 2 % (tier_seed.h Adapt). Only where groups are read from changes
    // (same kernels, same job order): outputs equal. Measured layout only: the Qwen4 build, one card, one worker, no
    // pipeline stages, no disk tier (its absent groups are not counted as misses). Small cards already run these
    // constants; explicit FLASH_EC_DECAY / _COPIES / _COPIES_B win. Elsewhere off; an explicit FLASH_EC_ADAPT=1 there
    // prints why it is ignored. The default is off on Windows and in a --replicas worker (QE_REPLICA_SHARE; not measured
    // there), where an explicit FLASH_EC_ADAPT=1 still turns it on
    ec_ad_on_ = false;
    ec_ad_pend_ = false;
    ec_ad_ = ec_seed::Adapt();
#ifndef _WIN32
    // On multi-GPU W8A16 (1 MB/group, 2x W4A16) without P2P, boosting single-seq admissions above 16 MB/card floods
    // shared PCIe links during decode collectives (+1.7 ms mean / +4.8 ms p90 at 216K); default off unless ngpu==1 or explicit.
    const int ec_ad_def = (format_ == WeightFormat::Int8 && p_.ngpu > 1) ? 0 : 1;
#else
    const int ec_ad_def = 0;
#endif
    const int ec_ad_cli = cli_ec_adapt();
    const int ec_ad_v = ec_ad_cli >= 0 ? ec_ad_cli : env_int("FLASH_EC_ADAPT", ec_ad_def);
    const bool ec_ad_asked = ec_ad_cli >= 0 || env_set("FLASH_EC_ADAPT");
    if (ec_ad_v) {
        const char* why = nullptr;
#ifndef QE_Q35
        if (format_ != WeightFormat::Int8) why = "measured on the Qwen4 and QFN W8A16 builds only";
#endif
        if (!why && (card_workers_ != 1 || p_.pp())) why = "measured on one worker per card without pipeline stages only";
        if (!why && format_ != WeightFormat::Int8 && p_.ngpu != 1) why = "measured on one card, one worker only";
        if (!why && !ec_ad_asked && env_int("QE_REPLICA_SHARE", 1) > 1) why = "--replicas worker (default not measured there)";
        if (!why && dt_) why = "disk tier";
        if (!why && small) why = "small card: these constants are already in force";
        if (!why && !ec_on_) why = "no dynamic expert cache";
        if (!why && (cli_ec_copies() >= 0 || cli_ec_copies_b() >= 0 ||
                     env_set("FLASH_EC_DECAY") || env_set("FLASH_EC_COPIES") || env_set("FLASH_EC_COPIES_B")))
            why = "FLASH_EC_DECAY / FLASH_EC_COPIES / FLASH_EC_COPIES_B set";
        ec_ad_on_ = !why;
        if (why && ec_ad_asked && p_.rank == 0) fprintf(stderr, "[flash] FLASH_EC_ADAPT ignored: %s\n", why);
    }
    for (int li = 0; li < LAYERS; li++) {
        const Layer& L = L_[li];
        for (int j = 0; j < L.ncold; j++) {
            const int ci = L.coff + j;
            ec_host_[ci] = (uintptr_t)cold_d(L, j);
            ec_src_[ci] = cold_h(L, j);
            if ((int)ec_prior_.size() == LAYERS * NE) prior[ci] = ec_prior_[(size_t)li * NE + L.cexp[j]];
        }
    }
    ec_slot_of_.assign(n, -1);
    ec_pend_.assign(n, 0);
    ec_ls_.assign(n, -1e300);
    // prior: steady-state count of a group routed with probability p per token, ~3 tokens per launch
    for (int ci = 0; ci < n; ci++)
        if (prior[ci] > 0) ec_ls_[ci] = ec_seed::seed(prior[ci], decay);  // (tier_seed.h)
    for (int ci = 0; ci < n; ci++) ec_revert(ci);  // ([disk-tier-r3] disk tier: its RAM slot or absent)
    for (const Layer& L : L_)  // [q4pp-res] resident view copies: device memory, read in place
        for (int j = 0; j < (int)L.cdev.size() && j < L.ncold; j++)
            if (L.cdev[j] == 2) ec_tab_h_[L.coff + j] = ec_host_[L.coff + j];
    if (ec_on_) {
        std::vector<Layer*> kvl = ls;
        if (has_mtp_) kvl.push_back(&mtp_);
        const size_t asz = (size_t)(kvs_ ? kvs_dev_rows_ : srows_) * NKV * kv_hb();
        const int per = (int)(asz / GRP_BYTES);
        for (Layer* L : kvl) {
            if (!L->full || !L->kc || cpdyn_) continue;  // ([q4cp-tp] dynamic band: the K / V address space is not mapped)
            for (uint8_t* base : {L->kc, L->vc})
                for (int s2 = 0; s2 < per; s2++) {
                    EcSlot sl;
                    sl.off = asz - (size_t)(s2 + 1) * GRP_BYTES;
                    sl.addr = (char*)base + sl.off;
                    sl.ci = -1;
                    sl.live = true;
                    sl.al = al_arr_ && !kvs_ && sl.off + GRP_BYTES > al_off_;  // also big-batch rows (al_*)
                    CUDA_CHECK(cudaEventCreateWithFlags(&sl.ev, cudaEventDisableTiming));
                    ec_slots_.push_back(sl);
                }
        }
        // KV streaming: the indexer keys cover the whole (host-sized) pool; the tail above the contexts' blocks holds
        // expert-cache slots too (taken back as the contexts grow, like the K / V tails)
        const size_t iasz = (size_t)(rows_ / IDX_R) * IDX_HD * 2;
        if (kvs_)
            for (Layer* L : kvl) {
                if (!L->full || !L->ikb) continue;
                for (int s2 = 0; s2 < (int)(iasz / GRP_BYTES); s2++) {
                    EcSlot sl;
                    sl.off = iasz - (size_t)(s2 + 1) * GRP_BYTES;
                    sl.addr = (char*)L->ikb + sl.off;
                    sl.ci = -1;
                    sl.live = true;
                    sl.ik = true;
                    CUDA_CHECK(cudaEventCreateWithFlags(&sl.ev, cudaEventDisableTiming));
                    ec_slots_.push_back(sl);
                }
            }
        // slots ordered by offset descending (the last to be reclaimed by a growing context first; indexer-key slots
        // by their share of the array)
        // (the KV tails shared with big batches, al, after the others: filled last, like the bt slots)
        std::stable_sort(ec_slots_.begin(), ec_slots_.end(), [&](const EcSlot& a, const EcSlot& b) {
            if (a.al != b.al) return b.al;
            if (a.ik == b.ik) return a.off > b.off;
            return (double)a.off / (a.ik ? iasz : asz) > (double)b.off / (b.ik ? iasz : asz);
        });
        // the big-batch buffer tails (bt): after the KV slots (filled last), taken back for every big prefill batch
        static const bool bt_on = env_int("FLASH_PFB_LEND", 1);
        for (auto& [base, len] : bt_regs_) {
            if (!bt_on) break;
            const size_t a0 = ((size_t)base + 255) & ~(size_t)255, end = (size_t)base + len;
            for (size_t a = a0; a + GRP_BYTES <= end; a += GRP_BYTES) {
                EcSlot sl;
                sl.off = 0;
                sl.addr = (char*)a;
                sl.ci = -1;
                sl.live = true;
                sl.bt = true;
                CUDA_CHECK(cudaEventCreateWithFlags(&sl.ev, cudaEventDisableTiming));
                ec_slots_.push_back(sl);
                ec_st_.bt_slots++;
            }
        }
        // [qfn-bdec-lend] the state blocks of the sequence slots (after everything else: filled last; live while their
        // slot holds no conversation). Not on pipeline stages (their slots follow the driver's batches).
        ss_on_ = env_int("FLASH_SS_LEND", 1) && !p_.pp() && ss_regs_.size() > 1 && ss_regs_.size() <= 64;
        if (ss_on_) ss_want_ = (ss_regs_.size() >= 64 ? ~0ull : (1ull << ss_regs_.size()) - 1) & ~(1ull << cur_slot_);  // (no conversations yet)
        // [dyn-slots-r3] the lent blocks (backed, not the bound slot) are live from the start and seeded with the other slots
        // below: they started empty and filled at the copy rate during the first request (12 GB, 16 slots: first request
        // -9 %). FLASH_SS_SEED=0: off (lent from the first tick, empty)
        static const bool ss_seed = env_int("FLASH_SS_SEED", 1) != 0;
        const unsigned long long lent0 = slotp::seed_lent0(ss_on_, ss_seed, ss_want_.load(), ss_mapped_.load(), cur_slot_);
        ss_taken_ = lent0;
        for (int s = 0; ss_on_ && s < (int)ss_regs_.size(); s++) {
            const size_t a0 = ((size_t)ss_regs_[s].first + 255) & ~(size_t)255, end = (size_t)ss_regs_[s].first + ss_regs_[s].second;
            for (size_t a = a0; a + GRP_BYTES <= end; a += GRP_BYTES) {
                EcSlot sl;
                sl.off = (size_t)-1 >> 1;  // (never under KV rows: the frozen-calibration and KV-bound checks skip it)
                sl.addr = (char*)a;
                sl.ci = -1;
                sl.live = ((lent0 >> s) & 1ull) != 0;  // (else lent from the first tick after ss_release)
                sl.ss = s;
                CUDA_CHECK(cudaEventCreateWithFlags(&sl.ev, cudaEventDisableTiming));
                ec_slots_.push_back(sl);
            }
        }
        mkstream(&ec_cs_, cudaStreamNonBlocking, 0);
        CUDA_CHECK(cudaEventCreateWithFlags(&ec_evt_, cudaEventDisableTiming));
        // seed: the hottest cold groups by the router-trace prior (ties by index) into the slots, synchronously
        std::vector<int> ord(n);
        for (int i = 0; i < n; i++) ord[i] = i;
        std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) { return prior[a] > prior[b]; });
        static const int seed_max = env_int("FLASH_EC_SEED", 1 << 30);
        // (the state-block slots come last in ec_slots_; [dyn-slots-r3] those lent from the start (lent0) are seeded too, never
        // the bound slot's or an unbacked block's: the seed walks the seedable slots, not the first indices)
        std::vector<int> ss_of(ec_slots_.size());
        std::vector<char> live(ec_slots_.size());
        for (size_t i = 0; i < ec_slots_.size(); i++) ss_of[i] = ec_slots_[i].ss, live[i] = ec_slots_[i].live;
        const std::vector<int> seedable = slotp::seedable_slots(ss_of, live);  // ([dyn-slots-r3fix] review L9: unit-tested)
        const int ns = std::min<int>({n, (int)seedable.size(), seed_max});
        cudaEvent_t a, b;
        CUDA_CHECK(cudaEventCreate(&a));
        CUDA_CHECK(cudaEventCreate(&b));
        CUDA_CHECK(cudaEventRecord(a, ec_cs_));
        for (int k = 0, k2 = 0; k < n && k2 < ns; k++) {
            const int i = seedable[k2];
            const int ci = ord[k];
            // ([disk-tier-r3] from its RAM slot; [disk-tier-r23fix] review N6: a group that is not in RAM is not seeded, no
            // single-group disk reads; without the disk tier every group is seeded as before)
            if (!ec_src_copy(ec_slots_[i].addr, ci, ec_cs_, false)) continue;
            k2++;
            ec_slots_[i].ci = ci;
            ec_slot_of_[ci] = i;
            auto dl = dt_lock();
            ec_tab_h_[ci] = (uintptr_t)ec_slots_[i].addr;
        }
        CUDA_CHECK(cudaEventRecord(b, ec_cs_));
        dt_pin_commit(ec_cs_);
        CUDA_CHECK(cudaEventSynchronize(b));
        float ms = 0;
        CUDA_CHECK(cudaEventElapsedTime(&ms, a, b));
        if (ns && ms > 0) ec_st_.seed_gbs = (double)ns * GRP_BYTES / (ms * 1e6);
        CUDA_CHECK(cudaEventDestroy(a));
        CUDA_CHECK(cudaEventDestroy(b));
        ec_st_.slots = ec_slots_.size();
        ec_bound_ = 0;
    }
    // [q4-ondemand] FLASH_EC_REFILL: the KV's reclaimed cache slots hand their groups to empty live slots (device copies), and
    // empty live slots are refilled by decayed score outside decode launches. Not with the disk tier (its groups move between
    // RAM and disk) or on pipeline stages
    // (default on in both builds: Qwen4 [q4-ondemand], Flash-Next [qfn-refill-def])
    ec_refill_ = ec_on_ && !dt_ && !p_.pp() && env_int("FLASH_EC_REFILL", 1) != 0;  // (=0: off, 2.4.0 behaviour)
    CUDA_CHECK(cudaMemcpy(ec_tab_d_, ec_tab_h_, (size_t)n * sizeof(uintptr_t), cudaMemcpyHostToDevice));
}

// [q4-i59] issue #59: a D3 C worker whose load ran out of memory used to keep its partial allocations (2 x 16 GB cards:
// the TP ranks then served with that VRAM idle). Everything it made on the device goes back here
size_t Worker::release_failed_load(bool tp_rank) {
    CUDA_CHECK(cudaSetDevice(dev_));
    if (tp_rank && dfl_) dfl_drop(true);  // [small-fix] (review L3) the drafter (FLASH_DFLASH=1): its stores, codebook reference
    (void)cudaDeviceSynchronize();  // (load time: no work in flight on this card that is not this worker's or finished)
    (void)cudaGetLastError();
    const size_t had = wbytes_;
    drop_all_graphs(nullptr);
    if (rt_ring_) { (void)cudaFreeHost(rt_ring_); rt_ring_ = rt_ring_d_ = nullptr; }  // [disk-tier-r01fix] (review L4)
    dt_release();  // [disk-tier-r3] the RAM tier, its threads and the group file
    // [dyn-slots-r3fix] (review L3) the lazy slot blocks: chunks released, address ranges freed (small_load_retry loads again)
    for (auto& r : ss_vr_) r.free_all();
    ss_vr_.clear();
    ss_mapped_ = ~0ull;
    ss_host_ = 0;
    oom_reserve_free();  // (review L3: its graph-instantiate reserve, if alloc_state ran; outside allocs_)
    free_head_host();    // (review L3: the two-stage head's pinned rows, if its load got that far)
    for (auto& [p, n] : allocs_) {
        const uintptr_t a = (uintptr_t)p;
        auto it = std::find_if(vmm_ranges_.begin(), vmm_ranges_.end(), [&](const auto& r) { return r.first == a; });
        if (it == vmm_ranges_.end()) { cudaFree(p); continue; }
        size_t off = 0;
        for (size_t sz : it->second) { cuMemUnmap((CUdeviceptr)(a + off), sz); off += sz; }  // (handles released below / owned by the TP rank)
        size_t va_n = n;  // ([disk-tier-r5bfix] a big-batch buffer: its whole reserved range, not only the backed rows)
        for (const BtLazy& z : bt_lazy_) if ((uintptr_t)z.va == a) va_n = z.tot_b;
        cuMemAddressFree((CUdeviceptr)a, va_n);
    }
    allocs_.clear();
    vmm_ranges_.clear();
    bt_lazy_.clear();
    bt_gran_ = 0;
    for (unsigned long long h : al_pool_) cuMemRelease((CUmemGenericAllocationHandle)h);
    for (unsigned long long h : lend_pool_) cuMemRelease((CUmemGenericAllocationHandle)h);
    al_pool_.clear();
    lend_pool_.clear();
    for (auto& c : vch_) cuMemRelease((CUmemGenericAllocationHandle)(c.host ? c.hhost : c.hdev));
    vch_.clear();
    for (size_t k = 0; k < cp_kvva_.size(); k++) {  // [q4cp-tp] dynamic K / V: VA only (mapped per prompt, TP rank's chunks)
        if (k < cp_kvmap_.size() && cp_kvmap_[k]) cuMemUnmap((CUdeviceptr)cp_kvva_[k], cp_kvmap_[k]);
        cuMemAddressFree((CUdeviceptr)cp_kvva_[k], cp_kvres_);
    }
    cp_kvva_.clear();
    cp_kvmap_.clear();
    arena_.clear();
    // (review L1: every stream it made out of the watchdog first: st_ and cst_ are registered, the slot is TP rank 0's too)
    for (cudaStream_t q : mk_streams_) qe_wd_unstream(wdid_, (void*)q);
    for (cudaStream_t q : mk_streams_) cudaStreamDestroy(q);
    mk_streams_.clear();
    st_ = nullptr;
    if (st_part_) cudaStreamDestroy(st_part_);  // (review L3: the SM partition's streams and hand-off event, cp_part_init)
    if (cpst_part_) cudaStreamDestroy(cpst_part_);
    if (part_ev_) cudaEventDestroy(part_ev_);
    st_part_ = cpst_part_ = nullptr;
    part_ev_ = nullptr;
    gpart_ = nullptr;
    if (!tp_rank)  // ([small-fix] a TP rank's comm is the engine's, kept for the next worker)
        for (void* q : {(void*)comm_.ll, (void*)comm_.data, (void*)comm_.flags}) if (q) cudaFreeHost(q);  // (its own 1-card comm: host buffers only)
    comm_.ll = nullptr;
    comm_.data = nullptr;
    comm_.flags = nullptr;
    if (tp_rank) {  // [small-fix] its pinned host memory: the next worker pins its own (no double host RAM)
        size_t hb = 0;
        if (kvh_lazy_) {  // (review L2) lazy KV in RAM: every slab registered so far (whole slabs from row 0), then the mappings
            for (const HArr& a : kvh_arr_) {
                for (int a0 = 0; a0 < rows_; a0 += std::max(1, kvh_slab_))
                    if (cudaHostUnregister(a.p + (size_t)a0 * a.row) != cudaSuccess) { (void)cudaGetLastError(); break; }
                munmap(a.p, (size_t)rows_ * a.row);
            }
            kvh_arr_.clear();
            kvh_pinned_ = 0;
        }
        auto mapped_free = [](void* d) {  // (a mapped buffer known by its device address: the host pointer frees it)
            if (!d) return;
            cudaPointerAttributes a{};
            if (cudaPointerGetAttributes(&a, d) == cudaSuccess && a.hostPointer && cudaFreeHost(a.hostPointer) == cudaSuccess) return;
            (void)cudaGetLastError();
        };
        auto layer_host = [&](Layer& L) {
            if (L.hgroups_h) {  // host-backed expert groups (pin_host)
                size_t n = 0;
                if (unpin_host(L.hgroups_h, nullptr, &n)) hb += n;
                L.hgroups_h = nullptr;
                L.hgroups = nullptr;
            }
            // KV in host RAM (cudaHostAlloc or pin_host at a mapped device address; lazy pinning: reserved address space, kept)
            if (!kvh_lazy_) {
                for (void* d : {(void*)L.kvp.m.hk, (void*)L.kvp.m.hv, (void*)L.kvp.m.hks, (void*)L.kvp.m.hvs}) {
                    if (!d) continue;
                    auto it = std::find_if(kvh_pin_ptrs_.begin(), kvh_pin_ptrs_.end(), [&](const auto& kv) { return kv.first == d; });
                    if (it != kvh_pin_ptrs_.end()) { unpin_host(it->second, nullptr, nullptr); kvh_pin_ptrs_.erase(it); }
                    else mapped_free(d);
                }
            }
            L.kvp.m.hk = L.kvp.m.hv = nullptr;
            L.kvp.m.hks = L.kvp.m.hvs = nullptr;
        };
        for (Layer& L : L_) layer_host(L);
        layer_host(mtp_);
        hb += kvs_host_;
        kvs_host_ = 0;
        // the staging rows and step buffers in pinned host memory (cudaHostAlloc)
        for (void** q : {(void**)&cposh_, (void**)&rbch_h_, (void**)&segslot_h_, (void**)&rsl_h_, (void**)&hsl_h_,
                         (void**)&pfmo_h_, (void**)&tok_h_, (void**)&pos_h_, (void**)&out_h_, (void**)&ple_h_, (void**)&pfh_tok_,
                         (void**)&pfh_mt_, (void**)&pfh_pos_, (void**)&pfh_out_, (void**)&pfh_ple_, (void**)&em_h_, (void**)&drh_,
                         (void**)&lpc_h_, (void**)&lps_h_, (void**)&lpx_h_, (void**)&kvrb_h_, (void**)&bseg_h_, (void**)&bem_h_,
                         (void**)&nf_h_, (void**)&nfr_h_, (void**)&pfs_tabv_h_, (void**)&ec_tab_h_, (void**)&ec_touch_h_})  // (review L4)
            if (*q) { cudaFreeHost(*q); *q = nullptr; }
        mapped_free(hagf_);  // (review L4: mapped, known by the device address)
        mapped_free(hxf_);
        hagf_ = hxf_ = nullptr;
        // [q4-two-small-r2fix] (review M1) the host staging rows of the prefill exchanges without peer access (alloc_staging, comm_.xfer
        // == kXferHost: two consumer cards): posix_memalign + cudaHostRegister (Windows with FLASH_XZC bits 2 / 4: cudaHostAlloc
        // mapped). Kept by a failed load before: one pair per card and retry, pinned host RAM next to the routed experts
        auto rows_free = [&](void* q, bool host_alloc) {
            if (!q) return;
            if (host_alloc) {
                if (cudaFreeHost(q) != cudaSuccess) (void)cudaGetLastError();
                return;
            }
            if (cudaHostUnregister(q) != cudaSuccess) (void)cudaGetLastError();
            free(q);
        };
#ifdef _WIN32
        rows_free(hag_h_, xzc_ag_);
        rows_free(hx_, xzc_qx_ != 0);
#else
        rows_free(hag_h_, false);
        rows_free(hx_, false);
#endif
        if (hag_h_ || hx_) hb += hstage_b_;
        hag_h_ = nullptr;
        hx_ = nullptr;
        hstage_b_ = 0;
        {  // [q4-two-small-r2fix] (review N2) a released TP rank (nothing keeps the worker): the events of alloc_state /
           // alloc_staging / ec_init (one per expert-cache slot included: thousands per load), kept by a failed load before
           // (the device is idle: synchronized above, graphs dropped)
            auto ev = [](cudaEvent_t& e) {
                if (e && cudaEventDestroy(e) != cudaSuccess) (void)cudaGetLastError();
                e = nullptr;
            };
            for (EcSlot& sl : ec_slots_) ev(sl.ev);
            ec_slots_.clear();
            ec_slot_of_.clear();
            ev(hev_fork_), ev(hev_join_), ev(evs_), ev(evm_), ev(pfe0_), ev(pfe1_), ev(pfq0_), ev(pfq1_), ev(ec_evt_), ev(xcf_);
            for (auto& e : hev_in_) ev(e);
            for (auto& e : evp_) ev(e);
            for (auto& e : evd_) ev(e);
            for (auto& e : pfs_cp_) ev(e);
            for (auto& e : pfs_used_) ev(e);
            for (auto& e : xce_) ev(e);
        }
        // (review N2) the debug words' mapped host memory (FLASH_NF_*, FLASH_DBG_XQCHK)
        for (void** q : {(void**)&nfl_h_, (void**)&nfs_h_, (void**)&xqrec_})
            if (*q) { cudaFreeHost(*q); *q = nullptr; }
        nfl_d_ = nullptr;
        nfs_d_ = nullptr;
        // [q4-two-small-r2] the decode exchanges through host memory (comm_.dhost, two cards): their host slots and their device
        // pull slots live outside allocs_ (free_dhost frees them while serving). A failed load left them behind: 132 MB of
        // VRAM per card and retry (2 x 8 GB, measured), so every retry started with less than the one before
        for (void* q : {(void*)xrecvH_, (void*)xqrecvH_, (void*)xirecvH_, (void*)xflagsH_, (void*)xqflagsH_, (void*)xiflagsH_})
            if (q) comm_host_free(q);
        xrecvH_ = xqrecvH_ = xirecvH_ = nullptr;
        xflagsH_ = xqflagsH_ = xiflagsH_ = nullptr;
        for (void* q : {(void*)xrecvdH_, (void*)xqrecvdH_, (void*)xflagdH_, (void*)xqflagdH_, (void*)xiflagdH_, (void*)xpcntH_})
            if (q) (void)cudaFree(q);
        xrecvdH_ = xqrecvdH_ = nullptr;
        xflagdH_ = xqflagdH_ = xiflagdH_ = xpcntH_ = nullptr;
        if (!comm_.p2p && p_.ngpu > 1)  // (palloc without peer access: the QSA exchanges' receive slots in mapped pinned host memory)
            for (void** q : {(void**)&xrecv_, (void**)&xflags_, (void**)&xqrecv_, (void**)&xqflags_, (void**)&xirecv_, (void**)&xiflags_}) {
                mapped_free(*q);
                *q = nullptr;
            }
        {  // (review L9) out of the card's GEMM-hook list (the object itself stays: no destructor runs on a half-loaded worker;
           // what it keeps is its host-side bookkeeping, a few MB per retry, at most 8)
            std::lock_guard<std::mutex> lk(gemm_hook_mu());
            auto& v = gemm_hook_card()[dev_];
            v.erase(std::remove(v.begin(), v.end(), this), v.end());
        }
        host_bytes_ = 0;
        if (dev_first_) {  // (the next worker on this card is its first again: watchdog identity, GEMM hook)
            std::lock_guard<std::mutex> lk(card_workers_mu());
            std::vector<int>& v = card_workers();
            if (auto it = std::find(v.begin(), v.end(), dev_); it != v.end()) v.erase(it);
        }
        if (hb && p_.rank == 0) fprintf(stderr, "[flash] GPU%d: %.2f GB of pinned host memory of the failed load given back\n", dev_, hb / 1e9);
    }
    g_s1.release();  // (this thread's load scratch: the load threw before its own release)
    g_s2.release();
    g_s3.release();
    g_hs.release();
    (void)cudaGetLastError();
    wbytes_ = 0;
    return had;
}

int Worker::ec_add_free(const char* why) {
    if (!ec_on_ || !ec_n_ || p_.pp()) return 0;
    CUDA_CHECK(cudaSetDevice(dev_));
    int unc = 0;  // cold groups without a device copy now
    for (int ci = 0; ci < ec_n_; ci++) unc += ec_slot_of_[ci] < 0 && !ec_pend_[ci];
    const long long fr = (long long)free_bytes(), margin = (long long)(load_margin().total_mb * 1048576.0);
    const long long avail = (long long)((double)(fr - margin) * card_share_);
    // (review M3b: capped by every cold group, not by those uncached now: the KV-tail slots a growing context takes back
    // hand their groups to the empty fx slots through the admissions, so this VRAM is not idle in a long conversation)
    const long long want = std::min<long long>(avail > 0 ? avail / (long long)GRP_BYTES : 0, ec_n_);
    std::vector<char*> addrs;
    const long long piece = std::max<long long>(1, (256LL << 20) / (long long)GRP_BYTES);  // (pieces: no single huge block needed)
    while ((long long)addrs.size() < want) {
        const long long n = std::min<long long>(piece, want - (long long)addrs.size());
        char* q = (char*)dalloc_try((size_t)n * GRP_BYTES);
        if (!q) break;
        fx_pieces_.push_back({q, (int)n, (int)(ec_slots_.size() + addrs.size()), true});
        lend_own_.push_back({(uintptr_t)q, 0});  // (review L6, FLASH_LEND_CHECK: the whole block is lent to the cache)
        for (long long i = 0; i < n; i++) addrs.push_back(q + (size_t)i * GRP_BYTES);
    }
    std::vector<int> cand;
    for (int ci = 0; ci < ec_n_; ci++)
        if (ec_slot_of_[ci] < 0 && !ec_pend_[ci]) cand.push_back(ci);
    const size_t k = std::min(cand.size(), addrs.size());
    std::partial_sort(cand.begin(), cand.begin() + k, cand.end(), [&](int a2, int b2) { return ec_ls_[a2] > ec_ls_[b2]; });
    for (size_t i = 0; i < addrs.size(); i++) {
        EcSlot sl;
        sl.addr = addrs[i];
        sl.off = (size_t)-1 >> 1;  // (never under KV rows: the frozen-calibration and KV-bound checks skip it)
        sl.ci = -1;
        sl.live = true;
        sl.fx = true;
        CUDA_CHECK(cudaEventCreateWithFlags(&sl.ev, cudaEventDisableTiming));
        if (i < k && ec_src_copy(sl.addr, cand[i], ec_cs_, false)) {  // ([disk-tier-r3] only groups in RAM)
            sl.ci = cand[i];
            ec_slot_of_[sl.ci] = (int)ec_slots_.size();
            auto dl = dt_lock();
            ec_tab_h_[sl.ci] = (uintptr_t)sl.addr;
        }
        ec_slots_.push_back(sl);
    }
    if (!addrs.empty()) {
        dt_pin_commit(ec_cs_);
        CUDA_CHECK(cudaStreamSynchronize(ec_cs_));
        CUDA_CHECK(cudaMemcpy(ec_tab_d_, ec_tab_h_, (size_t)ec_n_ * sizeof(uintptr_t), cudaMemcpyHostToDevice));
        ec_st_.slots = ec_slots_.size();
        // (review M3a: the VRAM-pressure check runs for the fx pieces even without resident chunks; FLASH_VRAM_ADAPT=0: off)
        if (env_int("FLASH_VRAM_ADAPT", 1)) vadapt_ = true;
    }
    fprintf(stderr, "[flash] GPU%d %s: %.2f GB free above the %.0f MB load margin -> %zu dedicated expert-cache slots (%.2f GB, "
            "%zu filled now, the rest as the cache admits; given back first under VRAM pressure), %d of %d cold groups still "
            "read from host memory\n", dev_, why, std::max(0LL, fr - margin) / 1e9, margin / 1048576.0, addrs.size(),
            addrs.size() * (double)GRP_BYTES / 1e9, k, unc - (int)k, ec_n_);
    return (int)addrs.size();
}

size_t Worker::idle_bytes() const {
    const long long fr = (long long)free_bytes(), margin = (long long)(load_margin().total_mb * 1048576.0);
    return fr > margin ? (size_t)((double)(fr - margin) * card_share_) : 0;
}

int Worker::ec_uncached() const {
    if ((int)ec_slot_of_.size() < ec_n_ || (int)ec_pend_.size() < ec_n_) return ec_n_;  // (no cache built: all host-read)
    int unc = 0;
    for (int ci = 0; ci < ec_n_; ci++) unc += ec_slot_of_[ci] < 0 && !ec_pend_[ci];
    return unc;
}

// [q4-i59 M3a] VRAM pressure: the fx pieces go back before any resident chunk moves (they hold colder groups, and freeing
// them costs no copy). Their groups are read from the host copy again (table entry | 1, as an evicted slot), the table
// update is ordered on the work stream and every stream of this worker drains before the memory is freed (kernels in
// flight may read a slot). Called from vram_tick only, i.e. at ec_tick's start between launches (no launch is being
// assembled with slot addresses), never inside a capture. The newest pieces first; returns the bytes freed
size_t Worker::ec_fx_shed(size_t need) {
    if (need == 0 || fx_pieces_.empty() || !st_) return 0;
    cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(st_, &cs) != cudaSuccess || cs != cudaStreamCaptureStatusNone) { (void)cudaGetLastError(); return 0; }
    std::vector<size_t> pick;
    size_t tot = 0;
    for (size_t i = fx_pieces_.size(); i-- > 0 && tot < need;)
        if (fx_pieces_[i].held) { pick.push_back(i); tot += (size_t)fx_pieces_[i].n * GRP_BYTES; }
    if (pick.empty() || !vmove_begin()) return 0;  // (mode A: a prompt in the pipeline: later)
    CUDA_CHECK(cudaSetDevice(dev_));
    int out = 0;
    for (size_t i : pick)
        for (int s2 = fx_pieces_[i].s0; s2 < fx_pieces_[i].s0 + fx_pieces_[i].n; s2++) {
            EcSlot& sl = ec_slots_[s2];
            if (sl.ci >= 0) {
                ec_pend_[sl.ci] = 0;  // (a copy in flight into it: drained below before the free)
                ec_revert(sl.ci);
                ec_slot_of_[sl.ci] = -1;
                sl.ci = -1;
                out++;
            }
            sl.live = false;
        }
    CUDA_CHECK(cudaMemcpyAsync(ec_tab_d_, ec_tab_h_, (size_t)ec_n_ * sizeof(uintptr_t), cudaMemcpyHostToDevice, st_));
    ec_dirty_ = false;
    vram_quiesce();
    const double f0 = free_bytes() / 1048576.0;
    size_t freed = 0;
    for (size_t i : pick) {
        FxPiece& pc = fx_pieces_[i];
        const size_t b = (size_t)pc.n * GRP_BYTES;
        CUDA_CHECK(cudaFree(pc.base));
        for (size_t j = 0; j < allocs_.size(); j++)
            if (allocs_[j].first == pc.base) { allocs_.erase(allocs_.begin() + j); break; }
        for (size_t j = 0; j < lend_own_.size(); j++)
            if (lend_own_[j].first == (uintptr_t)pc.base) { lend_own_.erase(lend_own_.begin() + j); break; }
        wbytes_ -= b;
        fx_off_bytes_ += b;
        pc.held = false;
        pc.base = nullptr;
        freed += b;
    }
    vmove_end();
    fprintf(stderr, "[flash] GPU%d VRAM pressure: %.0f MB free, %.0f MB of dedicated expert-cache slots given back first (%d groups "
            "read from host memory again; %.0f MB of them given back now), %.0f MB free after\n", dev_, f0, freed / 1048576.0, out,
            fx_off_bytes_ / 1048576.0, free_bytes() / 1048576.0);
    return freed;
}

// [q4-i59 M3a] the way back (vram_regrow, after every resident chunk is back): the oldest given-back piece allocated again
// if it fits in max_bytes; its slots come back empty and live, the admissions refill them
size_t Worker::ec_fx_regrow(size_t max_bytes) {
    if (!fx_off_bytes_ || !st_) return 0;
    cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(st_, &cs) != cudaSuccess || cs != cudaStreamCaptureStatusNone) { (void)cudaGetLastError(); return 0; }
    for (FxPiece& pc : fx_pieces_) {
        if (pc.held) continue;
        const size_t b = (size_t)pc.n * GRP_BYTES;
        if (b > max_bytes) return 0;
        CUDA_CHECK(cudaSetDevice(dev_));
        char* q = (char*)dalloc_try(b);
        if (!q) return 0;
        pc.base = q;
        pc.held = true;
        lend_own_.push_back({(uintptr_t)q, 0});
        for (int i = 0; i < pc.n; i++) {
            EcSlot& sl = ec_slots_[pc.s0 + i];
            sl.addr = q + (size_t)i * GRP_BYTES;
            sl.ci = -1;
            sl.live = true;
        }
        fx_off_bytes_ -= b;
        fprintf(stderr, "[flash] GPU%d VRAM free again: %.0f MB of dedicated expert-cache slots back (empty, refilled as the cache "
                "admits; %.0f MB still given back), %.0f MB free\n", dev_, b / 1048576.0, fx_off_bytes_ / 1048576.0, free_bytes() / 1048576.0);
        return b;
    }
    return 0;
}

// touches of the last launch -> statistics, access counts, copy candidates are collected by ec_tick
void Worker::ec_freeze(bool on) {
    CUDA_CHECK(cudaSetDevice(dev_));
    CUDA_CHECK(cudaStreamSynchronize(st_));
    if (ec_n_) memset(ec_touch_h_, 0, ec_n_);
    ec_kind_ = -1;
    ec_frozen_ = on;
    if (on) return;
    // KV in RAM: the calibration's block cache sat on frozen expert slots, which are restored below: drop its entries
    // (the next tick sizes it again; review qfn_fix136 M3)
    if (kvs_ && ec_n_ && ec_on_) kvs_set_pe(0);  // (without the expert cache the block cache keeps all P blocks)
    // the slots the frozen launches' KV rows went over (ec_tick): their groups back from the host copy, the cache as before
    bool any = false;
    for (auto& sl : ec_slots_)
        if (sl.fz) {
            sl.fz = false;
            // ([disk-tier-r3] from its RAM slot; [disk-tier-r23fix] review N6: a group no longer in RAM leaves the slot empty, the
            // admissions refill it, instead of a synchronous single-group disk read)
            if (!ec_src_copy(sl.addr, sl.ci, ec_cs_, false)) {
                if (ec_slot_of_[sl.ci] >= 0 && &ec_slots_[ec_slot_of_[sl.ci]] == &sl) ec_slot_of_[sl.ci] = -1;
                sl.ci = -1;
                continue;
            }
            auto dl = dt_lock();
            ec_tab_h_[sl.ci] = (uintptr_t)sl.addr;
            any = true;
        }
    if (!any) return;
    dt_pin_commit(ec_cs_);
    CUDA_CHECK(cudaStreamSynchronize(ec_cs_));
    CUDA_CHECK(cudaMemcpy(ec_tab_d_, ec_tab_h_, (size_t)ec_n_ * sizeof(uintptr_t), cudaMemcpyHostToDevice));
}
static double ht_now() { return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static bool ht_on() { static const bool on = env_int("FLASH_HOSTT", 0); return on; }
static const bool g_ec_lstat = env_int("FLASH_JOBSTAT", 0) != 0;
void Worker::ec_collect() {
    if (!ec_n_ || ec_kind_ < 0 || ec_frozen_) return;
    const bool dtk = dt_ && ec_kind_ == 0;  // [disk-tier-r3] decode's uses: the RAM tier's LRU order (review N7: the touched keys)
    if (dtk) dt_tk_.clear();
    long long t = 0, ms = 0;
    const bool use_mult = ec_mult_on(format_ == WeightFormat::Int8);
    for (int ci = 0; ci < ec_n_; ci++) {
        if ((ci & 7) == 0 && ci + 8 <= ec_n_) {
            uint64_t w8;
            std::memcpy(&w8, ec_touch_h_ + ci, 8);
            if (!w8) { ci += 7; continue; }
        }
        const uint8_t cnt = ec_touch_h_[ci];
        if (!cnt) continue;
        ec_touch_h_[ci] = 0;
        t++;
        if (dtk) {
            const int key = dt_key(ci);
            if (dt_tk_.empty() || dt_tk_.back() != key) dt_tk_.push_back(key);
        }
        if (ec_tab_h_[ci] & 1) ms++;
        if (g_ec_lstat && (ec_tab_h_[ci] & 1) && ec_kind_ == 0) {  // debug FLASH_JOBSTAT: misses per layer
            if (ec_lmiss_.empty()) { ec_lmiss_.assign(LAYERS, 0); for (int li = 0; li < LAYERS; li++) ec_lof_.push_back(L_[li].coff); }
            const int li = (int)(std::upper_bound(ec_lof_.begin(), ec_lof_.end(), ci) - ec_lof_.begin()) - 1;
            if (li >= 0 && li < LAYERS) ec_lmiss_[li]++;
        }
        // decayed count += inc at the launch's time; decode launches only (FLASH_EC_MULT=1 weights by row hit count)
        if (ec_kind_ == 0) {
            const double cur = ec_ls_[ci] > -1e299 ? std::exp(ec_ls_[ci] + ec_now_ * ec_logd_) : 0.0;
            const double inc = use_mult ? (double)cnt : 1.0;
            ec_ls_[ci] = std::log(cur + inc) - ec_now_ * ec_logd_;
        }
        if ((ec_tab_h_[ci] & 1) && ec_on_ && !ec_pend_[ci] && ec_slot_of_[ci] < 0) ec_cand_.push_back(ci);
    }
    if (ec_kind_ == 0) {
        if (dtk) dt_touch(dt_tk_);
        ec_st_.dec_steps++;
        ec_st_.dec_touch += t;
        ec_st_.dec_miss += ms;
        ec_st_.step_miss.push_back((unsigned short)std::min<long long>(ms, 65535));
        if (ec_ad_on_) { ec_ad_ms_ = ms; ec_ad_t_ = t; ec_ad_pend_ = true; }  // [q4-ec-adapt] (ec_tick feeds the trigger)
    } else {
        ec_st_.pf_calls++;
        ec_st_.pf_touch += t;
        ec_st_.pf_miss += ms;
    }
    ec_kind_ = -1;
}

// (staging skip, pfs_plan: the cache slots a staged batch reads keep their groups until the next tick, because every
// copy into a slot is issued here or by ec_admit_late (batched steps, after their launch), on ec_cs_ behind an event
// recorded on st_, and the batch ends with a sync of st_)
// [qfn2-ecdecay-p2p] Linux: the Windows constants (decay 0.99 per launch, up to 128 admissions per batched launch) where at
// least a third of the routed groups are host-backed on the rank with the largest share (review L1: all ranks the same):
// QFN 2 cards with P2P 52 %: c=4 52.4 -> 43.5 ms/step, c=8 97.9 -> 90.5, c=16 100.5 -> 94.9, c=1 code +2 %, narrative
// +2.6 %, md5 equal; 3 cards (18 %) keep 0.999 / the single-sequence cap (forced there: c=4 15.51 -> 15.57). Env wins.
void Worker::ec_rule_apply() {
    ec_rule_done_ = true;
    if (!ec_rule_ || !ec_on_ || ec_cold_pm_max().load() < 334) return;
    // [qfn2-pf-p1] default on (user 12-14; FLASH_EC_PF=0 off) on TP / no-P2P layouts of the QFN build (review M5: not PP stages, not the Qwen4 build). Note:
    // a 3-card start whose host-backed share passes 1/3 (very long contexts) takes the rule and the prefetch too
#ifndef QE_Q35
    // On W8A16 (998 KB/group, 2x W4A16) next-layer lookahead prefetch saturates shared PCIe links with >95% late copies
    // (4x RTX 3090 A/B: FLASH_EC_PF=0 beats =1 by +15.8..+21.0% on c=4/c=8 and +1.5..+3.0% on c=1, bit-identical).
    // Default off for WeightFormat::Int8, on for Int4; FLASH_EC_PF=0|1 / --ec-pf overrides.
    if (ec_pf_on(format_ != WeightFormat::Int8) && !views() && ec_tab_d_ && !dt_ && !p_.pp()) epf_on_ = epf_alloc();
#else
    if (env_int("FLASH_EC_PF", 0)) fprintf(stderr, "[flash] FLASH_EC_PF ignored: the expert prefetch is a Flash-Next measurement\n");
#endif
    if (!env_set("FLASH_EC_DECAY")) {
        // the prior seeds (ec_init: log(3 p / (1 - decay)), steady-state counts) rescaled to the new decay, as if ec_init
        // had used it (before any tick: every live score is still a seed)
        const double d1 = 0.99;
        ec_seed::rescale(ec_ls_, std::exp(ec_logd_), d1);  // (tier_seed.h; tests/ec_seed_unit.cpp)
        ec_logd_ = std::log(d1);
    }
    if (cli_ec_copies_b() < 0 && cli_ec_copies() < 0 && !env_set("FLASH_EC_COPIES_B") && !env_set("FLASH_EC_COPIES"))
        ec_maxcopy_b_ = 128;
    fprintf(stderr, "[flash] GPU%d rank %d: %d of %zu routed groups host-backed (largest share over the ranks %.1f %% >= 1/3): "
            "expert cache decay %.3f per launch, up to %d admissions per batched launch (FLASH_EC_DECAY / FLASH_EC_COPIES_B "
            "override)\n", dev_, p_.rank, ec_n_, ec_ngrp_, ec_cold_pm_max().load() / 10.0, std::exp(ec_logd_), ec_maxcopy_b_);
}

// [q4-ec-adapt] the policy flipped (ec_tick, FLASH_EC_ADAPT): on = the small-card constants, off = the policy in force
// before (tier_seed.h Adapt::next). The decayed counts move to the new decay at the current clock (rescale_at), so
// residents and new misses compete on the same scale at once
void Worker::ec_adapt_apply() {
    ec_seed::AdaptPolicy cur;
    cur.logd = ec_logd_;
    cur.c = ec_maxcopy_;
    cur.cb = ec_maxcopy_b_;
    // Scale adaptive single-seq copy cap for 1 MB/group W8A16 (2x W4A16) so DMA bursts never starve non-P2P collectives
    const int adapt_c = (format_ == WeightFormat::Int8) ? (comm_.p2p ? 32 : 24) : ec_seed::Adapt::kCopies;
    const ec_seed::AdaptPolicy nx = ec_ad_.next(cur, adapt_c, ec_seed::Adapt::kCopiesB);
    ec_seed::rescale_at(ec_ls_, cur.logd, nx.logd, ec_now_);
    ec_logd_ = nx.logd;
    ec_maxcopy_ = nx.c;
    ec_maxcopy_b_ = nx.cb;
    if (ec_ad_.flips <= 16)  // (the first switches; the end-of-run expert-cache line counts them all)
        fprintf(stderr, "[flash] GPU%d: expert cache %s (decode miss rate %.1f %%, %.1f misses per launch, moving means): decay %.3f, "
                "up to %d / %d admissions per single / batched launch (FLASH_EC_ADAPT)\n", dev_, ec_ad_.fast ? "miss-bound" : "no longer miss-bound",
                ec_ad_.t > 0 ? 100.0 * ec_ad_.m / ec_ad_.t : 0.0, ec_ad_.m, std::exp(ec_logd_), ec_maxcopy_, ec_maxcopy_b_);
}

void Worker::ec_tick(int ctx_end, int kind, bool adm) {
    // (FLASH_HOSTT: only spec_launch's ticks, counted when they run to the end: qfn_redund review L4)
    const bool ht = ht_on() && p_.rank == 0 && kind == 0 && ht_spec_;
    double h0 = ht ? ht_now() : 0;
    auto hmark = [&](int i) { if (ht) { const double t = ht_now(); ht_e_[i] += t - h0; h0 = t; } };
    if (lend_arr_) lend_note((long long)ctx_end + ctx_off_);
    if (vready_) vram_tick();
    if (kvs_ && kvh_lazy_)  // KV in RAM: the host rows of every position in use pinned before the launch
        kv_host_ensure((int)((std::max<long long>(ctx_end + ctx_off_, kv_top_) + p_.period - 1) / p_.period), true);
    if (!ec_n_) return;
    if (!ec_rule_done_) ec_rule_apply();
    if (ec_frozen_) {  // (decode calibration) nothing learned; slots under this launch's KV rows read the host copy (ec_freeze restores them)
        memset(ec_touch_h_, 0, ec_n_);
        ec_kind_ = -1;
        static const int fmargin = env_int("FLASH_EC_MARGIN", 256);  // rows, as below
        const long long c = (long long)std::max<long long>(ctx_end + ctx_off_, kv_top_);
        const long long r = std::min<long long>(kvs_ ? rows_ : srows_, (c + p_.period - 1) / p_.period * p_.own + fmargin);
        // KV in RAM: the block cache in use for these rows, as the tick below sets it, so the calibration times the
        // decode step serving runs (before, Pe stayed 0: every KV read from host rows; ec_freeze review 1)
        if (kvs_) kvs_set_pe((int)(std::min<long long>((long long)kvs_dec_P_ * IDX_R, (r + IDX_R - 1) / IDX_R * IDX_R) / IDX_R));
        const size_t kb = (size_t)r * NKV * kv_hb(), ib = (size_t)((r + IDX_R - 1) / IDX_R) * IDX_HD * 2;
        bool ch = false;
        for (auto& sl : ec_slots_)
            if (!sl.bt && sl.ss < 0 && !sl.fz && sl.ci >= 0 && sl.off < (sl.ik ? ib : kb)) {
                sl.fz = true;
                ec_revert(sl.ci);
                ch = true;
            }
        if (ch) CUDA_CHECK(cudaMemcpyAsync(ec_tab_d_, ec_tab_h_, (size_t)ec_n_ * sizeof(uintptr_t), cudaMemcpyHostToDevice, st_));
        return;
    }
    hmark(0);
    const int own_end = ctx_end;  // this launch's context (relative to its region)
    ctx_end = (int)std::max<long long>(ctx_end + ctx_off_, kv_top_);  // sequence slots: the region's offset, all regions
    ec_collect();
    // [q4-ec-adapt] the last decode launch's counts into the trigger, here on the worker's thread (ec_stats() may run
    // ec_collect from another one) and before the clock moves (the rescale uses ec_now_ of that launch)
    if (ec_ad_pend_) {
        ec_ad_pend_ = false;
        if (ec_ad_on_ && !dt_ && ec_ad_.note(ec_ad_ms_, ec_ad_t_)) ec_adapt_apply();
    }
    hmark(1);
    ec_kind_ = kind;
    if (!ec_on_) return;
    if (kind == 0) {
        ec_now_++;  // the clock of the decayed counts: decode launches
        kv_pf_seen_ = 0;
        kv_pf_prompt_new_ = 0;
    }
    if (kind == 0) ec_dec_ms_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();  // [q4-ondemand]
    if ((++ec_pub_n_ & 63) == 1) {  // (published for the idle reclaim on another thread)
        int live = 0, nss = 0;
        for (auto& sl : ec_slots_) { live += sl.live; nss += (sl.ss >= 0 || sl.fx) && !sl.live; }  // ([q4-i59] given-back fx too)
        ec_live_pub_.store(live);
        // (cold groups fewer than slots, larger cards: what can ever be live is the demand, else "short" was false pressure, review Low 3)
        // ([qfn-bdec-lend] review M1: the state blocks of slots that hold a conversation can never be live: not counted)
        ec_cap_pub_.store((int)std::min<long long>((long long)ec_slots_.size() - nss, cold_bytes() / (long long)GRP_BYTES));
        // [i86-vision-decode] what the cache lacks with every state block lent (given-back fx pieces do not count), and one
        // sequence slot's share of the state-block slots: the idle reclaim weighs idle conversations' blocks with them
        int nfx = 0, nssb = 0, nkv = 0;
        // ([dyn-slots-r1fix] review L3: nkv = cache slots that live KV rows cover now, never live while the context holds them;
        // [dyn-slots-r2fix] review L1: not the big-batch tails (bt) or KV tails (al while al_taken_: all of them lie above the
        // KV rows then) lent to a prefill: they come back when it ends)
        int nun = 0;  // ([dyn-slots-r3] cache slots in unbacked lazy blocks: not lendable until their slot is first used)
        for (auto& sl : ec_slots_) { nfx += sl.fx && !sl.live; nssb += sl.ss >= 0; nkv += !sl.live && sl.ss < 0 && !sl.fx && !sl.bt && !(sl.al && al_taken_); nun += sl.ss >= 0 && !ss_backed(sl.ss); }
        ec_short_pub_.store((int)std::max<long long>(0, cold_bytes() / (long long)GRP_BYTES - ((long long)ec_slots_.size() - nfx - nun)));
        ec_ss_per_pub_.store(ss_on_ && !ss_regs_.empty() ? (nssb + (int)ss_regs_.size() - 1) / (int)ss_regs_.size() : 0);  // ([fix201-ssreclaim] review L3: rounded up)
        ec_spare_pub_.store(((long long)ec_slots_.size() - nfx - nkv - nun) - cold_bytes() / (long long)GRP_BYTES);  // [dyn-slots-r0]
        if (ss_on_) {
            int res[64] = {};
            for (auto& sl : ec_slots_)
                if (sl.ss >= 0 && sl.ss < 64 && sl.live && sl.ci >= 0) res[sl.ss]++;
            for (int s = 0; s < 64 && s < (int)ss_regs_.size(); s++) ss_res_pub_[s].store(res[s], std::memory_order_relaxed);
        }
    }
    // copies that landed: switch the table entries to the device slots
    for (auto& sl : ec_slots_)
        if (sl.ci >= 0 && ec_pend_[sl.ci] && cudaEventQuery(sl.ev) == cudaSuccess) {
            ec_pend_[sl.ci] = 0;
            {
                auto dl = dt_lock();  // ([disk-tier-r23fix] review L6)
                ec_tab_h_[sl.ci] = (uintptr_t)sl.addr;
            }
            ec_dirty_ = true;
        }
    hmark(2);
    // KV pool first: slots overlapping the rows of positions < ctx_end (+ margin) go back to the pool
    static const int margin = env_int("FLASH_EC_MARGIN", 256);  // rows
    // FLASH_EC_RESERVE=n: keep the slots of an n-token context reserved (measurement: the cache capacity of a long
    // context with a short prompt)
    static const long long reserve = env_ll("FLASH_EC_RESERVE", 0);
    const long long c = std::max<long long>(ctx_end, reserve);  // [q4-d3-nan] no max_ctx_ clamp (pool positions; see kv_bound_rows)
    long long rws = std::min<long long>(kvs_ ? rows_ : srows_, (c + p_.period - 1) / p_.period * p_.own + margin);
    size_t ibound = 0;
    if (kvs_) {  // streaming: the block cache grows with the contexts up to its P blocks, the expert cache keeps the rest
        ibound = (size_t)((rws + IDX_R - 1) / IDX_R) * IDX_HD * 2;  // indexer keys of every row in use (by pool row: all regions)
        // the block cache (fully associative) only needs entries for the active contexts (kv_act_): an idle region's
        // blocks need none. During decode and short prefills (< 256 rows), cap at kvs_dec_P_ (scaling with active seqs)
        // so the remaining ~775 MB/card stay live as dynamic expert-cache slots; big prefills use full kvs_P_.
        const int pe_cap = (kind == 1 && kv_pf_pe_cap_ > 0)
                               ? kv_pf_pe_cap_
                               : std::min(kvs_P_, std::max(kvs_dec_P_, std::max(1, kv_act_n_) * 1024));
        if (kv_act_ >= 0) {
            const long long ca = std::max<long long>(std::max<long long>(kv_act_, own_end), reserve);
            rws = std::min(rws, std::min<long long>(rows_, (ca + p_.period - 1) / p_.period * p_.own + margin));
        }
        rws = std::min<long long>((long long)pe_cap * IDX_R, (rws + IDX_R - 1) / IDX_R * IDX_R);
        kvs_set_pe((int)(rws / IDX_R));
    }
    const size_t bound = (size_t)rws * NKV * kv_hb();
    std::vector<int> killed;
    std::vector<std::pair<int, int>> copies;  // (slot, group)
    // (the bound slot's storage is written back by ws_save: never lent while bound)
    // ([dyn-slots-r3] an unbacked lazy block is never lent: no memory behind its cache slots)
    // ([dyn-slots-r3fix] nor a block in host memory, ss_map_host: cache slots there would be slower than the host copy's zero-copy)
    const unsigned long long ssw = ss_on_ ? ss_want_.load() & ~(1ull << cur_slot_) & ss_mapped_.load() & ~ss_host_ : 0ull;
    static const bool reseed_on = env_int("FLASH_EC_RESEED", 1) != 0;
    const bool reseed = reseed_on && (lend_rows_ > 0 || idx_lend_);  // (re-seed lent chunk / indexer bt slots)
    std::vector<int> seed_slots;
    std::vector<std::pair<int, int>> lost;  // [q4-ondemand] (slot, group) the KV takes back this tick
    if (bound != ec_bound_ || ibound != ec_ibound_ || bt_want_ != bt_taken_ || al_want_ != al_taken_ || (ss_on_ && ssw != ss_taken_)) {
        CHECK(!al_want_ || bound <= al_off_, "flash: big batch on the KV tails with the KV rows in use past them (%zu > %zu)", bound, al_off_);
        const bool kv_ec_restore = kvs_ && kv_ec_restore_on();
        for (int s2 = 0; s2 < (int)ec_slots_.size(); s2++) {
            EcSlot& sl = ec_slots_[s2];
            if (sl.fx) continue;  // [q4-i59] (no KV under it: live unless its piece was given back, ec_fx_shed / ec_fx_regrow)
            const bool kvlive = sl.off >= (sl.ik ? ibound : bound);
            const bool live = sl.ss >= 0 ? ((ssw >> sl.ss) & 1) != 0 : sl.bt ? !bt_want_ : kvlive && !(sl.al && al_want_);
            // lent to a big batch (bt, or a KV tail the KV does not use): no zeroing, its group comes back after it
            const bool lend = sl.ss < 0 && (sl.bt || (sl.al && al_want_ && kvlive));
            // streaming-KV prefill expansion temporarily borrows KV-tail slots above kvs_dec_P_ (still zeroed via killed,
            // but remember sl.prev so decode step 0 restores the exact hot experts immediately via ec_cs_)
            const bool kvs_pf_borrow = kv_ec_restore && kind == 1 && sl.ss < 0 && !sl.bt && !kvlive;
            if (sl.live && !live) {
                if (lend || kvs_pf_borrow) sl.prev = sl.ci;
                if (sl.ci >= 0) {
                    if (ec_pend_[sl.ci]) { CUDA_CHECK(cudaStreamWaitEvent(st_, sl.ev, 0)); ec_pend_[sl.ci] = 0; ec_st_.ev_kv_pend++; }
                    // [q4-ondemand] a KV row reclaim (not a lend, not a state block): the group may move to an empty slot
                    // (the wait above orders its landed copy before a device copy on st_)
                    if (ec_refill_ && !lend && sl.ss < 0) lost.push_back({s2, sl.ci});
                    ec_revert(sl.ci);
                    ec_slot_of_[sl.ci] = -1;
                    sl.ci = -1;
                    ec_dirty_ = true;
                    ec_st_.ev_kv++;
                }
                // (a borrowed tail is overwritten by the batch: no zeroing; a state block is zeroed whole by ss_claim, its
                // slot's state must not be touched here: review L4)
                if (!lend && sl.ss < 0) killed.push_back(s2);
            } else if (!sl.live && live) {
                ec_st_.revived++;
                // a borrowed tail (or streaming-KV prefill-expanded tail) comes back: copy its hot groups right back in
                if ((sl.bt || sl.al || (kv_ec_restore && sl.ss < 0)) && sl.prev >= 0 && ec_slot_of_[sl.prev] < 0 && !ec_pend_[sl.prev]) {
                    sl.ci = sl.prev;
                    ec_slot_of_[sl.ci] = s2;
                    ec_pend_[sl.ci] = 1;
                    copies.push_back({s2, sl.ci});
                } else if (((sl.bt && reseed) || (kv_ec_restore && sl.ss < 0 && reseed_on)) && sl.ci < 0) {
                    seed_slots.push_back(s2);
                }
                sl.prev = -1;
            }
            sl.live = live;
        }
        // [q4pf-pfm-lend] re-seed: lent slots that come back empty take the hottest host-backed groups (decayed count,
        // seeded from the router prior), so the chunk buffers lent between prefills hold experts again for decode
        if (!seed_slots.empty()) {
            std::vector<int> cand;
            for (int ci = 0; ci < (int)ec_slot_of_.size(); ci++)
                if (ec_slot_of_[ci] < 0 && !ec_pend_[ci]) cand.push_back(ci);
            const size_t k = std::min(cand.size(), seed_slots.size());
            std::partial_sort(cand.begin(), cand.begin() + k, cand.end(), [&](int a2, int b2) { return ec_ls_[a2] > ec_ls_[b2]; });
            for (size_t i = 0; i < k; i++) {
                EcSlot& sl = ec_slots_[seed_slots[i]];
                sl.ci = cand[i];
                ec_slot_of_[sl.ci] = seed_slots[i];
                ec_pend_[sl.ci] = 1;
                copies.push_back({seed_slots[i], sl.ci});
            }
            ec_st_.reseeded += k;
        }
        // [q4-ondemand] the reclaimed groups, hottest first, into empty live slots (highest offsets first: the last a growing
        // context takes): a device copy on st_ before the reclaimed slot is zeroed (ec_issue), the table entry points at the
        // new slot from this tick on (the copy precedes every later launch on st_)
        if (!lost.empty()) {
            std::sort(lost.begin(), lost.end(), [&](const std::pair<int, int>& a2, const std::pair<int, int>& b2) {
                return ec_ls_[a2.second] > ec_ls_[b2.second];
            });
            size_t li = 0;
            for (int h = 0; h < (int)ec_slots_.size() && li < lost.size(); h++) {
                if (!ec_home_ok(h)) continue;
                while (li < lost.size() && (ec_slot_of_[lost[li].second] >= 0 || ec_pend_[lost[li].second])) li++;  // (re-seeded above)
                if (li >= lost.size()) break;
                const auto [from, ci] = lost[li++];
                EcSlot& to = ec_slots_[h];
                to.ci = ci;
                ec_slot_of_[ci] = h;
                {
                    auto dl = dt_lock();
                    ec_tab_h_[ci] = (uintptr_t)to.addr;
                }
                ec_rehome_.push_back({ec_slots_[from].addr, to.addr});
                ec_dirty_ = true;
                ec_st_.rehomed++;
            }
        }
        ec_bound_ = bound;
        ec_ibound_ = ibound;
        bt_taken_ = bt_want_;
        al_taken_ = al_want_;
        ss_taken_ = ssw;
    }
    hmark(3);
    // [q4-ondemand] bulk refill outside decode launches: a prefill / forward tick (FLASH_EC_REFILL_MB per tick, its copies
    // share PCIe with the staging ring) or a pool change between launches (kv_claim: FLASH_EC_REFILL_GAP_MB, e.g. after an
    // idle conversation left VRAM). Decode keeps its admissions only (copies inside a single-sequence step cost it, [win])
    // (review L1: not forward_mtp's tick at the decode start; never within FLASH_EC_REFILL_QUIET_MS of a decode launch, so
    // the copies do not share the host link with another user's decode or an arriving user's short prefill: ramp_1c)
    static const double quiet_ms = env_double("FLASH_EC_REFILL_QUIET_MS", 100.0);
    if (ec_refill_ && kind != 0 && !ec_mtp_tick_ &&
        kvplace::refill_quiet(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(), ec_dec_ms_, quiet_ms)) {
        static const long long tick_b = (long long)std::max(0, env_int("FLASH_EC_REFILL_MB", 64)) << 20;
        static const long long gap_b = (long long)std::max(0, env_int("FLASH_EC_REFILL_GAP_MB", 256)) << 20;
        ec_refill(copies, (size_t)(ec_claim_tick_ ? gap_b : tick_b));
    }
    if (adm) {
        const size_t nrest = copies.size();
        ec_admissions(copies, nrest);
    }
    hmark(4);
    ec_issue(killed, copies);
    if (check_pool_on()) ec_check_pool("ec_tick");
    hmark(6);
    if (ht) ht_en_++;
}

void Worker::ec_admissions(std::vector<std::pair<int, int>>& copies, size_t nrest, int cap) {
    const int maxcopy = cap >= 0 ? cap : ec_maxcopy_;
    // admissions: candidates by decayed count (desc), into free live slots, then over the coldest residents
    if (!ec_cand_.empty() && maxcopy > 0) {
        std::sort(ec_cand_.begin(), ec_cand_.end(), [&](int a, int b) { return ec_ls_[a] > ec_ls_[b]; });
        std::vector<int>& fr = ec_fr_;
        std::vector<int>& vic = ec_vic_;
        fr.clear();
        vic.clear();
        // FLASH_EC_LOWFIRST=1: stress test, free slots lowest offset first (the next ones a growing context reclaims)
        static const bool lowfirst = env_int("FLASH_EC_LOWFIRST", 0);
        // [qfn-hostgap] one pass that keeps only what the loop below can use: at most `need` free slots (the lowest
        // indices, as the full list's front) and the `need` coldest residents (bounded max-heap on the decayed count,
        // then ascending), instead of every slot in two lists + a partial sort (35 us of the c=1 host turnaround).
        // FLASH_EC_SCAN_FULL=1: the old full lists
        static const bool full = env_int("FLASH_EC_SCAN_FULL", 0);
        const size_t need = std::min<size_t>(ec_cand_.size(), (size_t)maxcopy);
        bool vsorted = false;
        if (full || lowfirst) {
            for (int s2 = 0; s2 < (int)ec_slots_.size(); s2++) {
                const EcSlot& sl = ec_slots_[s2];
                if (!sl.live) continue;
                if (sl.ci < 0) fr.push_back(s2);
                else if (!ec_pend_[sl.ci]) vic.push_back(s2);
            }
            if (lowfirst) std::reverse(fr.begin(), fr.end());
        } else {
            auto& vh = ec_vh_;
            vh.clear();
            for (int s2 = 0; s2 < (int)ec_slots_.size(); s2++) {
                const EcSlot& sl = ec_slots_[s2];
                if (!sl.live) continue;
                if (sl.ci < 0) {
                    if (fr.size() < need) fr.push_back(s2);
                    if (fr.size() >= need) break;  // every candidate gets a free slot: no victim is read (review L1)
                } else if (!ec_pend_[sl.ci]) {
                    const double ls = ec_ls_[sl.ci];
                    if (vh.size() < need) {
                        vh.push_back({ls, s2});
                        std::push_heap(vh.begin(), vh.end());
                    } else if (ls < vh.front().first) {
                        std::pop_heap(vh.begin(), vh.end());
                        vh.back() = {ls, s2};
                        std::push_heap(vh.begin(), vh.end());
                    }
                }
            }
            std::sort_heap(vh.begin(), vh.end());  // ascending decayed count
            for (auto& pr : vh) vic.push_back(pr.second);
            vsorted = true;
        }
        size_t fi = 0, vi = 0;
        for (int ci : ec_cand_) {
            if ((int)(copies.size() - nrest) >= maxcopy) break;
            if (ec_slot_of_[ci] >= 0 || ec_pend_[ci]) continue;  // (review M2: revived this tick, or a copy in flight)
            int s2 = -1;
            if (fi < fr.size()) {
                s2 = fr[fi++];
            } else {
                if (!vsorted) {
                    const size_t k = std::min<size_t>(vic.size(), maxcopy);
                    std::partial_sort(vic.begin(), vic.begin() + k, vic.end(),
                                      [&](int a, int b) { return ec_ls_[ec_slots_[a].ci] < ec_ls_[ec_slots_[b].ci]; });
                    vsorted = true;
                }
                if (vi >= vic.size()) break;
                const int v = ec_slots_[vic[vi]].ci;
                const double sv = ec_ls_[v] > -1e299 ? std::exp(ec_ls_[v] + ec_now_ * ec_logd_) : 0.0;
                const double sc = std::exp(ec_ls_[ci] + ec_now_ * ec_logd_);
                if (sc <= sv + ec_hyst_) break;  // candidates only get colder, victims only hotter
                s2 = vic[vi++];
                ec_revert(v);
                ec_slot_of_[v] = -1;
                ec_st_.ev_freq++;
                ec_dirty_ = true;
            }
            EcSlot& sl = ec_slots_[s2];
            sl.ci = ci;
            ec_slot_of_[ci] = s2;
            ec_pend_[ci] = 1;
            copies.push_back({s2, ci});
        }
    }
    ec_cand_.clear();
}
// [q4-ondemand] a live, empty cache slot that no big batch borrows (bt / al slots are taken back for every big prefill batch)
bool Worker::ec_home_ok(int s2) const {
    const EcSlot& sl = ec_slots_[s2];
    return sl.live && sl.ci < 0 && !sl.bt && !sl.al && !sl.fz;
}
// [q4-ondemand] bulk refill: empty live slots (highest offsets first) take the hottest uncached groups by decayed count
// (seeded from the router prior), at most `bytes`; the copies go with the tick's other copies on ec_cs_ (table entries
// switch when they land, as admissions). Not counted as misses or by the E3 trigger
void Worker::ec_refill(std::vector<std::pair<int, int>>& copies, size_t bytes) {
    const size_t want = bytes / GRP_BYTES;
    if (!want) return;
    std::vector<int> homes;
    for (int s2 = 0; s2 < (int)ec_slots_.size() && homes.size() < want; s2++)
        if (ec_home_ok(s2)) homes.push_back(s2);
    if (homes.empty()) return;
    std::vector<char> elig(ec_n_);
    for (int ci = 0; ci < ec_n_; ci++) elig[ci] = ec_slot_of_[ci] < 0 && !ec_pend_[ci] && ec_ls_[ci] > -1e299;
    const std::vector<int> cand = kvplace::refill_pick(ec_ls_, elig, homes.size());
    const size_t k = cand.size();
    for (size_t i = 0; i < k; i++) {
        EcSlot& sl = ec_slots_[homes[i]];
        sl.ci = cand[i];
        ec_slot_of_[sl.ci] = homes[i];
        ec_pend_[sl.ci] = 1;
        copies.push_back({homes[i], sl.ci});
    }
    ec_st_.refilled += k;
}
// [q4-ondemand] the live expert-cache slots if the pool top were at top_tok positions: every KV-tail slot at or above that
// bound (as ec_tick computes it), every other slot as it is now
int Worker::ec_live_at(long long top_tok) const {
    if (!ec_on_ || ec_slots_.empty()) return 0;
    static const int margin = env_int("FLASH_EC_MARGIN", 256);
    long long rws = std::min<long long>(kvs_ ? rows_ : srows_, (top_tok + p_.period - 1) / p_.period * p_.own + margin);
    if (kvs_) rws = std::min<long long>((long long)kvs_dec_P_ * IDX_R, (rws + IDX_R - 1) / IDX_R * IDX_R);
    const size_t bound = (size_t)rws * NKV * kv_hb();
    int n = 0;
    for (const EcSlot& sl : ec_slots_) {
        const bool kvtail = sl.ss < 0 && !sl.bt && !sl.fx && !sl.ik;
        n += kvtail ? (sl.off >= bound && !(sl.al && al_want_)) : sl.live;
    }
    return n;
}
int Worker::ec_demand() const { return ec_on_ ? (int)(cold_bytes() / (long long)GRP_BYTES) : 0; }

void Worker::ec_issue(const std::vector<int>& killed, const std::vector<std::pair<int, int>>& copies) {
    if (ec_dirty_) {
        CUDA_CHECK(cudaMemcpyAsync(ec_tab_d_, ec_tab_h_, (size_t)ec_n_ * sizeof(uintptr_t), cudaMemcpyHostToDevice, st_));
        ec_dirty_ = false;
    }
    // [q4-ondemand] groups of reclaimed slots move on the card before those slots are zeroed / written as KV rows
    for (auto& [from, to] : ec_rehome_) CUDA_CHECK(cudaMemcpyAsync(to, from, GRP_BYTES, cudaMemcpyDeviceToDevice, st_));
    ec_rehome_.clear();
    for (int s2 : killed) CUDA_CHECK(cudaMemsetAsync(ec_slots_[s2].addr, 0, GRP_BYTES, st_));
    if (!copies.empty()) {
        // the copies start after everything queued so far on the work stream (readers of evicted slots, table update)
        CUDA_CHECK(cudaEventRecord(ec_evt_, st_));
        CUDA_CHECK(cudaStreamWaitEvent(ec_cs_, ec_evt_, 0));
        // FLASH_EC_DELAY=ns: stress test, the copies land late (slot reclaim / pointer switch vs in-flight copies)
        static const unsigned delay = (unsigned)env_int("FLASH_EC_DELAY", 0u);
        if (delay) k_spin<<<1, 1, 0, ec_cs_>>>(delay);
        for (auto& [s2, ci] : copies) {
            if (!ec_src_copy(ec_slots_[s2].addr, ci, ec_cs_, false)) {  // ([disk-tier-r3] its expert left RAM since: no admission)
                if (ec_slots_[s2].ci == ci) ec_slots_[s2].ci = -1;
                if (ec_slot_of_[ci] == s2) ec_slot_of_[ci] = -1;
                ec_pend_[ci] = 0;
                continue;
            }
            CUDA_CHECK(cudaEventRecord(ec_slots_[s2].ev, ec_cs_));
        }
        dt_pin_commit(ec_cs_);
        ec_st_.copies += copies.size();
    }
}
void Worker::ec_admit_late(int cap) {
    if (!ec_n_ || ec_frozen_ || !ec_on_) return;  // (as ec_tick: no admissions then)
    std::vector<std::pair<int, int>> copies;
    ec_admissions(copies, 0, cap >= 0 ? cap : ec_maxcopy_b_);  // (batched steps default to ec_maxcopy_b_)
    ec_issue({}, copies);
    if (check_pool_on()) ec_check_pool("ec_admit_late");
}

// Opt-in structural integrity verifier (FLASH_CHECK_POOL=1): checks slot<->cold-group bijection, table bit-0 invariants,
// and KV-tail bounds on host bookkeeping after every cache state transition. Zero overhead when off.
void Worker::ec_check_pool(const char* where) const {
    if (!ec_on_ || !ec_n_ || ec_frozen_) return;
    std::vector<int> seen(ec_n_, -1);
    for (int s2 = 0; s2 < (int)ec_slots_.size(); s2++) {
        const EcSlot& sl = ec_slots_[s2];
        CHECK(sl.ci >= -1 && sl.ci < ec_n_, "[check_pool] GPU%d %s: slot %d bad ci %d (ec_n %d)", dev_, where, s2, sl.ci, ec_n_);
        if (sl.live && !sl.fx && !sl.bt && sl.ss < 0) {
            const size_t lim = sl.ik ? ec_ibound_ : ec_bound_;
            CHECK(sl.off >= lim, "[check_pool] GPU%d %s: live slot %d off %zu < bound %zu (ik=%d)", dev_, where, s2, sl.off, lim, (int)sl.ik);
        }
        if (sl.ci >= 0) {
            CHECK(sl.live || sl.fz, "[check_pool] GPU%d %s: dead slot %d still owns cold group %d", dev_, where, s2, sl.ci);
            CHECK(seen[sl.ci] < 0, "[check_pool] GPU%d %s: cold group %d claimed by both slot %d and slot %d", dev_, where, sl.ci, seen[sl.ci], s2);
            seen[sl.ci] = s2;
            CHECK(ec_slot_of_[sl.ci] == s2, "[check_pool] GPU%d %s: slot %d owns %d but ec_slot_of_[%d]=%d", dev_, where, s2, sl.ci, sl.ci, ec_slot_of_[sl.ci]);
            if (!ec_pend_[sl.ci] && !sl.fz) {
                CHECK(ec_tab_h_[sl.ci] == (uintptr_t)sl.addr,
                      "[check_pool] GPU%d %s: resident group %d table %p != slot %d addr %p",
                      dev_, where, sl.ci, (void*)ec_tab_h_[sl.ci], s2, (void*)sl.addr);
                CHECK((ec_tab_h_[sl.ci] & 1) == 0, "[check_pool] GPU%d %s: resident group %d has host bit set", dev_, where, sl.ci);
            }
        }
    }
    for (int ci = 0; ci < ec_n_; ci++) {
        CHECK(ec_slot_of_[ci] == seen[ci], "[check_pool] GPU%d %s: ec_slot_of_[%d]=%d != slot scan %d", dev_, where, ci, ec_slot_of_[ci], seen[ci]);
        if (ec_slot_of_[ci] < 0) {
            CHECK(!ec_pend_[ci], "[check_pool] GPU%d %s: unslotted group %d still marked pending", dev_, where, ci);
            if (!views() && !dt_)
                CHECK(ec_tab_h_[ci] == (ec_host_[ci] | 1), "[check_pool] GPU%d %s: unslotted group %d table %p != host|1 %p",
                      dev_, where, ci, (void*)ec_tab_h_[ci], (void*)(ec_host_[ci] | 1));
        }
    }
}

// Prefill-driven expert cache warmup (FLASH_PF_WARM=1): reads exact per-(layer, expert) routing counts accumulated
// during the prompt's prefill pass and bulk-DMAs top prompt-hot uncached cold groups into cache slots before decode
// token 1 (100% lossless). Protects prompt-hot residents from eviction without inflating ec_ls_ scores (admitted
// groups receive only a small survival nudge above their evicted victim so normal decode LFU stays unpoisoned).
int Worker::ec_pf_warm(int n_active) {
    if (!pf_warm_on() || !ec_on_ || !ec_n_ || !pf_ehits_ || dt_ || ec_frozen_ || p_.pp()) return 0;
    const int cap0 = pf_warm_cap();
    if (cap0 <= 0) return 0;
    const int cap = std::max(16, cap0 / std::max(1, n_active));
    CUDA_CHECK(cudaSetDevice(dev_));
    std::vector<int> h((size_t)LAYERS * NE, 0);
    CUDA_CHECK(cudaMemcpyAsync(h.data(), pf_ehits_, h.size() * 4, cudaMemcpyDeviceToHost, st_));
    CUDA_CHECK(cudaMemsetAsync(pf_ehits_, 0, h.size() * 4, st_));
    CUDA_CHECK(cudaStreamSynchronize(st_));
    long long tot_tok = 0;
    for (int li = 0; li < LAYERS; li++) {
        long long s = 0;
        const int* row = h.data() + (size_t)li * NE;
        for (int e = 0; e < NE; e++) s += row[e];
        tot_tok = std::max(tot_tok, s / TOPK);
    }
    static const int min_tok = std::max(1, env_int("FLASH_PF_WARM_MIN_TOK", 32));
    if (tot_tok < min_tok) return 0;
    if (!ec_rule_done_) ec_rule_apply();
    // Settle any already-landed copies first so slot states and ec_tab_h_ are current.
    for (auto& sl : ec_slots_)
        if (sl.ci >= 0 && ec_pend_[sl.ci] && cudaEventQuery(sl.ev) == cudaSuccess) {
            ec_pend_[sl.ci] = 0;
            ec_tab_h_[sl.ci] = (uintptr_t)sl.addr;
            ec_dirty_ = true;
        }
    const int min_hit = pf_warm_min_hit();
    static const double min_prob = std::max(0.0, env_double("FLASH_PF_WARM_MIN_PROB", 0.015));
    std::vector<unsigned char> in_prompt(ec_n_, 0);
    std::vector<std::pair<int, int>> cand;  // (hits, ci)
    cand.reserve(512);
    for (int li = 0; li < LAYERS; li++) {
        const Layer& L = L_[li];
        if (!L.here || !L.ncold) continue;
        const int* row = h.data() + (size_t)li * NE;
        for (int j = 0; j < L.ncold; j++) {
            const int hits = row[L.cexp[j]];
            if (hits < min_hit) continue;
            const int ci = L.coff + j;
            in_prompt[ci] = 1;
            const double p_e = (double)hits / (double)tot_tok;
            if (p_e >= min_prob && ec_slot_of_[ci] < 0 && !ec_pend_[ci]) cand.push_back({hits, ci});
        }
    }
    if (cand.empty()) {
        if (ec_dirty_) {
            CUDA_CHECK(cudaMemcpyAsync(ec_tab_d_, ec_tab_h_, (size_t)ec_n_ * sizeof(uintptr_t), cudaMemcpyHostToDevice, st_));
            ec_dirty_ = false;
        }
        if (check_pool_on()) ec_check_pool("ec_pf_warm");
        return 0;
    }
    std::sort(cand.begin(), cand.end(), [&](const std::pair<int, int>& a, const std::pair<int, int>& b) {
        if (a.first != b.first) return a.first > b.first;
        return ec_ls_[a.second] > ec_ls_[b.second];
    });
    // Build free live slots and coldest live non-pending residents NOT hit in this prompt (so we never evict prompt-hot groups).
    std::vector<int> fr, vic;
    for (int s2 = 0; s2 < (int)ec_slots_.size(); s2++) {
        const EcSlot& sl = ec_slots_[s2];
        if (!sl.live || sl.fz) continue;
        if (sl.ci < 0) fr.push_back(s2);
        else if (!ec_pend_[sl.ci] && !in_prompt[sl.ci]) vic.push_back(s2);
    }
    const int eff_cap = std::min<int>(cap, std::max<int>(1, (int)(fr.size() + vic.size()) / 4));
    const size_t kvic = std::min<size_t>(vic.size(), (size_t)eff_cap);
    if (kvic > 0)
        std::partial_sort(vic.begin(), vic.begin() + kvic, vic.end(),
                          [&](int a, int b) { return ec_ls_[ec_slots_[a].ci] < ec_ls_[ec_slots_[b].ci]; });
    static const double vic_max = env_double("FLASH_PF_WARM_VIC_MAX", 6.0);
    std::vector<std::pair<int, int>> copies;
    copies.reserve(eff_cap);
    size_t fi = 0, vi = 0;
    for (const auto& [hits, ci] : cand) {
        (void)hits;
        if ((int)copies.size() >= eff_cap) break;
        if (ec_slot_of_[ci] >= 0 || ec_pend_[ci]) continue;
        int s2 = -1;
        double floor_s = 1.0;
        if (fi < fr.size()) {
            s2 = fr[fi++];
        } else {
            if (vi >= kvic) break;
            const int v = ec_slots_[vic[vi]].ci;
            const double sv = ec_ls_[v] > -1e299 ? std::exp(ec_ls_[v] + ec_now_ * ec_logd_) : 0.0;
            if (sv > vic_max) break;  // never evict globally hot decode residents
            s2 = vic[vi++];
            floor_s = sv + ec_hyst_ + 0.25;
            ec_revert(v);
            ec_slot_of_[v] = -1;
            ec_st_.ev_freq++;
            ec_dirty_ = true;
        }
        // Gentle survival floor on the admitted group only (does not poison normal decode LFU).
        const double cur = ec_ls_[ci] > -1e299 ? std::exp(ec_ls_[ci] + ec_now_ * ec_logd_) : 0.0;
        if (floor_s > cur) ec_ls_[ci] = std::log(floor_s) - ec_now_ * ec_logd_;
        EcSlot& sl = ec_slots_[s2];
        sl.ci = ci;
        ec_slot_of_[ci] = s2;
        ec_pend_[ci] = 1;
        copies.push_back({s2, ci});
    }
    const auto tw0 = std::chrono::steady_clock::now();
    ec_issue({}, copies);
    if (!copies.empty() && pf_warm_sync()) {
        CUDA_CHECK(cudaStreamSynchronize(ec_cs_));
        for (auto& [s2, ci] : copies) {
            if (ec_slots_[s2].ci == ci && ec_pend_[ci]) {
                ec_pend_[ci] = 0;
                ec_tab_h_[ci] = (uintptr_t)ec_slots_[s2].addr;
                ec_dirty_ = true;
            }
        }
        if (ec_dirty_) {
            CUDA_CHECK(cudaMemcpyAsync(ec_tab_d_, ec_tab_h_, (size_t)ec_n_ * sizeof(uintptr_t), cudaMemcpyHostToDevice, st_));
            ec_dirty_ = false;
        }
    }
    ec_st_.pf_warm_calls++;
    ec_st_.pf_warm_copies += (long long)copies.size();
    static const bool wlog = env_int("FLASH_PF_WARM_LOG", 0) != 0;
    if (wlog && !copies.empty()) {
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tw0).count();
        fprintf(stderr, "[pf_warm] GPU%d: prompt %lld tok (active=%d) -> admitted %zu/%zu candidates (%s, %.2f ms)\n",
                dev_, tot_tok, n_active, copies.size(), cand.size(), pf_warm_sync() ? "sync" : "async", ms);
    }
    if (check_pool_on()) ec_check_pool("ec_pf_warm");
    return (int)copies.size();
}

// [qfn-bdec-lend] slot s holds no conversation (FE: evicted / never used): its state block may hold expert groups (the
// next ec_tick makes its cache slots live). Its state is garbage from then on: every touch of the slot goes through
// ss_claim first.
void Worker::ss_release(int s) {
    if (!ss_on_ || s < 0 || s >= (int)ss_regs_.size()) return;
    ss_want_ |= 1ull << s;
}
// slot s is used (bound, reset, restored, stepped, its state read or written): its block back from the cache,
// synchronously and before any access: the cache slots out of the table (pending copies waited for), the table update
// and the zeroing of the whole block on the work stream, then a sync (callers write the state on other streams too)
void Worker::ss_claim(int s) {
    // [dyn-slots-r3] a lazy block is backed before its slot's first touch (the driver maps it on every rank in acquire_slot and
    // falls back to a reuse or a queue when it cannot); this is the last line for any other path
    // [dyn-slots-r3fix] (review L4) such a path is logged (it should not exist) and degrades: VRAM as in acquire_slot, else the
    // block in host memory (slower, never a fault). Only with neither device nor pinned host memory left does the process stop
    // (touching the unbacked range would fault)
    if (!ss_backed(s) && s < (int)ss_vr_.size()) {
        fprintf(stderr, "[flash] GPU%d: slot %d used before its lazy state block was backed (a path outside acquire_slot): backing it "
                "now\n", dev_, s);
        if (!ss_map(s) && !ss_map_host(s))
            CHECK(false, "flash: GPU%d: slot %d's state block could not be backed (no VRAM and no pinned host memory)", dev_, s);
    }
    if (!ss_on_ || s < 0 || s >= (int)ss_regs_.size()) return;
    const unsigned long long b = 1ull << s;
    ss_want_ &= ~b;
    if (!(ss_taken_ & b)) return;
    CUDA_CHECK(cudaSetDevice(dev_));
    const auto tc0 = std::chrono::steady_clock::now();  // [dyn-slots-r0] (the claim's cost: qe_slot_counters)
    const long long ev0 = ss_evicted_;
    // (launches still queued on st_ read the old table / slot bytes: the table update and the zeroing are queued after them)
    for (auto& sl : ec_slots_) {
        if (sl.ss != s || !sl.live) continue;
        if (sl.ci >= 0) {
            if (ec_pend_[sl.ci]) { CUDA_CHECK(cudaStreamWaitEvent(st_, sl.ev, 0)); ec_pend_[sl.ci] = 0; ec_st_.ev_kv_pend++; }
            ec_revert(sl.ci);
            ec_slot_of_[sl.ci] = -1;
            sl.ci = -1;
            ss_evicted_++;
        }
        sl.live = false;
    }
    ss_taken_ &= ~b;
    CUDA_CHECK(cudaMemcpyAsync(ec_tab_d_, ec_tab_h_, (size_t)ec_n_ * sizeof(uintptr_t), cudaMemcpyHostToDevice, st_));
    ec_dirty_ = false;
    CUDA_CHECK(cudaMemsetAsync(ss_regs_[s].first, 0, ss_regs_[s].second, st_));
    CUDA_CHECK(cudaStreamSynchronize(st_));
    ss_claims_++;
    const long long us = std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - tc0).count();
    ss_claim_n_.fetch_add(1, std::memory_order_relaxed);
    ss_claim_us_.fetch_add(us, std::memory_order_relaxed);
    if (us > ss_claim_max_us_.load(std::memory_order_relaxed)) ss_claim_max_us_.store(us, std::memory_order_relaxed);
    ss_claim_drop_.fetch_add(ss_evicted_ - ev0, std::memory_order_relaxed);
}

// [dyn-slots-r3] back slot s's lazy block: room from resident expert chunks first when the card has less free than the block plus
// the VRAM low mark (vram_reclaim: chunks to host; never dalloc, which would drop every cached graph), then its chunk mapped and
// zeroed on the work stream. false: no VRAM for it (nothing kept; the driver unmaps the ranks that did map, then reuses or queues).
// The driver asks every rank ss_can_back first (review M2), so a rank moves groups only when every rank can back the block.
// [dyn-slots-r3fix] (review M3) refused when the moves leave less free than the block plus half the low mark (else the map
// pushes the out-of-memory to the next graph / workspace allocation). Only the owning card maps it (review L1).
// FLASH_TEST_SLOT_MAP_FAIL=<rank> (test only): that rank's ss_can_back says no (before any move; review L8: the TP path where
// the other ranks would have moved groups). FLASH_TEST_SLOT_MAP_FAIL_LATE=<rank>: that rank refuses here, after its moves
bool Worker::ss_map(int s) {
    if (s < 0 || s >= (int)ss_vr_.size() || ss_backed(s) || ss_vr_[s].empty()) return true;
    CUDA_CHECK(cudaSetDevice(dev_));
    const auto t0 = std::chrono::steady_clock::now();
    qe_vmm::Range& r = ss_vr_[s];
    static const size_t low = (size_t)env_int("FLASH_VRAM_LOW_MB", 128) << 20;
    static const int test_late = env_int("FLASH_TEST_SLOT_MAP_FAIL_LATE", -1);
    size_t moved = 0;
    for (int i = 0; i < 4; i++) {  // (vram_reclaim moves in bounded steps)
        const size_t fr = free_bytes();
        if (fr >= r.total + low) break;
        const size_t m = vram_reclaim(r.total + low - fr, i ? nullptr : "a conversation slot's state block is backed");
        if (!m) break;
        moved += m;
    }
    ss_map_moved_.fetch_add((long long)moved, std::memory_order_relaxed);  // (counted refused or not: the moves happened)
    size_t add = 0;
    const size_t fr = free_bytes();
    const bool room = fr >= r.total + low / 2 && test_late != p_.rank;
    if (!room || !r.map_upto(r.total, st_, &add, false)) {
        r.release_above(0);
        (void)cudaGetLastError();
        fprintf(stderr, "[flash] GPU%d: slot %d's state block (%.0f MB) not backed: %.0f MB free after moving %.0f MB of expert groups%s\n", dev_, s,
                r.total / 1048576.0, free_bytes() / 1048576.0, moved / 1048576.0,
                test_late == p_.rank ? " (FLASH_TEST_SLOT_MAP_FAIL_LATE)" : !room ? " (below the block plus half the low mark)" : "");
        return false;
    }
    wbytes_ += add;
    ss_mapped_ |= 1ull << s;
    const long long us = std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t0).count();
    ss_map_n_.fetch_add(1, std::memory_order_relaxed);
    ss_map_us_.fetch_add(us, std::memory_order_relaxed);
    return true;
}
// [dyn-slots-r3fix] (review M2) what vram_reclaim could move to host now: the device-resident chunks, as far as the host margin
// allows (vram_move keeps 2 GB of headroom), at most ss_map's 4 passes of FLASH_VRAM_STEP_MB; 0 where it would move nothing
size_t Worker::vram_movable() {
    if (!vadapt_ || g_vstate.load() != 0) return 0;
    if (vtid_.load() != std::thread::id{} && !vram_owner_here()) return 0;
    static const size_t step = std::max<size_t>(1, env_int("FLASH_VRAM_STEP_MB", 256)) << 20;
    size_t dev = 0;
    for (const auto& c : vch_) dev += c.host ? 0 : c.bytes;
    const size_t hr = qe_hostmem::headroom(true), keep = (size_t)2 << 30;
    return std::min({dev, hr > keep ? hr - keep : (size_t)0, 4 * step});
}
bool Worker::ss_can_back(int s) {
    if (s < 0 || s >= (int)ss_vr_.size() || ss_backed(s) || ss_vr_[s].empty()) return true;
    static const int test_fail = env_int("FLASH_TEST_SLOT_MAP_FAIL", -1);
    if (test_fail == p_.rank) return false;
    static const size_t low = (size_t)env_int("FLASH_VRAM_LOW_MB", 128) << 20;
    const size_t need = ss_vr_[s].total + low, fr = free_bytes();
    return fr >= need || fr + vram_movable() >= need;
}
// [dyn-slots-r3fix] (review L4) the block in pinned host memory on the card's NUMA node (the expert chunks' host side), mapped for
// this card only; false: the host has no room for it either (the host margin and 2 GB stay free, as vram_move)
bool Worker::ss_map_host(int s) {
    if (s < 0 || s >= (int)ss_vr_.size() || ss_backed(s) || ss_vr_[s].empty()) return true;
    CUDA_CHECK(cudaSetDevice(dev_));
    qe_vmm::Range& r = ss_vr_[s];
    if (qe_hostmem::headroom(true) < r.total + ((size_t)2 << 30)) return false;
    CUdevice cd;
    int numa = -1;
    if (cuDeviceGet(&cd, dev_) == CUDA_SUCCESS) cuDeviceGetAttribute(&numa, CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID, cd);
    if (!r.map_upto(r.total, st_, nullptr, false, numa < 0 ? 0 : numa)) {
        r.release_above(0);
        (void)cudaGetLastError();
        return false;
    }
    ss_mapped_ |= 1ull << s;
    ss_host_ |= 1ull << s;
    fprintf(stderr, "[flash] GPU%d: slot %d's state block (%.0f MB) is in host memory (no VRAM for it): that slot decodes slower\n", dev_, s,
            r.total / 1048576.0);
    return true;
}
// undo a map of a slot that was never used (another rank refused): out of the cache first if it was lent meanwhile
void Worker::ss_unmap(int s) {
    if (s < 0 || s >= (int)ss_vr_.size() || !ss_backed(s) || ss_vr_[s].empty()) return;
    CUDA_CHECK(cudaSetDevice(dev_));
    const unsigned long long b = 1ull << s;
    const bool want = (ss_want_.load() & b) != 0;
    if (ss_taken_ & b) ss_claim(s);  // (cache slots out of the table, pending copies waited for)
    if (want) ss_want_ |= b;
    CUDA_CHECK(cudaStreamSynchronize(st_));
    ss_mapped_ &= ~b;
    const size_t freed = ss_vr_[s].release_above(0);
    if (!(ss_host_ & b)) wbytes_ -= std::min(wbytes_, freed);  // (a host block was never counted)
    ss_host_ &= ~b;
}

const Worker::EcStats& Worker::ec_stats() {
    ec_collect();
    int res = 0, live = 0;
    for (auto& sl : ec_slots_) { live += sl.live; res += sl.live && sl.ci >= 0 && !ec_pend_[sl.ci]; }
    ec_st_.resident = res;
    ec_st_.live_slots = live;
    return ec_st_;
}

// FLASH_JOBCHK: the job builders write every job routing produces, the MoE kernels run `bound` blocks: report a count
// above the launched grid (those jobs would be skipped) or above the job buffer
__global__ void k_nancnt(const float* p, size_t n, unsigned* out) { QE_IDLE_PROBE_SITE;  // debug: non-finite floats
    unsigned c = 0;
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) c += !isfinite(p[i]);
    if (c) atomicAdd(out, c);
}
__global__ void k_nancnt16(const __half* p, size_t n, unsigned* out) { QE_IDLE_PROBE_SITE;
    unsigned c = 0;
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) c += !isfinite(__half2float(p[i]));
    if (c) atomicAdd(out, c);
}
// debug (FLASH_QPF_NAN): non-finite own q rows / received q rows (slot of the exchange just consumed) / attention out
__global__ void k_qnan(const float* qb, const float* recv, const unsigned* seq, int ngpu, int rank, int mr, int qp, bool q16,
                       const float* ax, unsigned* rec) { QE_IDLE_PROBE_SITE;
    const unsigned s = *seq;  // bumped by the attention: this exchange's number
    unsigned c0 = 0, c1 = 0, c2 = 0;
    const size_t st = (size_t)gridDim.x * blockDim.x, i0 = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    for (size_t i = i0; i < (size_t)mr * (NQ + 4) * HD; i += st) c0 += !isfinite(qb[i]);
    for (int g = 0; g < ngpu; g++) {
        if (g == rank) continue;
        const float* r = recv + ((size_t)(s & 1) * ngpu + g) * XROWS * qp;
        if (q16) { const __half* h = reinterpret_cast<const __half*>(r); for (size_t i = i0; i < (size_t)mr * qp; i += st) c1 += !isfinite(__half2float(h[i])); }
        else for (size_t i = i0; i < (size_t)mr * qp; i += st) c1 += !isfinite(r[i]);
    }
    for (size_t i = i0; i < (size_t)mr * NQ * (HD + 2); i += st) c2 += !isfinite(ax[i]);
    if (c0) atomicAdd(rec, c0);
    if (c1) atomicAdd(rec + 1, c1);
    if (c2) atomicAdd(rec + 2, c2);
    if (blockIdx.x == 0 && threadIdx.x == 0) rec[3] = s;
}
// debug (FLASH_DBGHASH=2): per row hash of `words` 32-bit words per row, out[r * 4 + k] += hash
__global__ void k_row_hash(const unsigned* p, int words, int m, unsigned long long* out, int k) { QE_IDLE_PROBE_SITE;
    const int r = blockIdx.x;
    if (r >= m) return;
    unsigned long long h = 0ull;
    for (int i = threadIdx.x; i < words; i += blockDim.x)
        h += (unsigned long long)(p[(size_t)r * words + i] + 0x9e3779b9u) * (2654435761ull * (i + 1) | 1ull);
    for (int o = 16; o > 0; o >>= 1) h += __shfl_xor_sync(0xffffffffu, h, o);
    if ((threadIdx.x & 31) == 0) atomicAdd(out + (size_t)r * 4 + k, h);
}
__global__ void k_row_l1(const float* p, int n, int m, double* out) { QE_IDLE_PROBE_SITE;
    const int r = blockIdx.x;
    if (r >= m) return;
    __shared__ double red[8];
    double a = 0.0;
    for (int i = threadIdx.x; i < n; i += blockDim.x) a += fabs((double)p[(size_t)r * n + i]);
    for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = a;
    __syncthreads();
    if (threadIdx.x == 0) { double t = 0.0; for (int w = 0; w < (int)(blockDim.x >> 5); w++) t += red[w]; atomicAdd(out + r, t); }
}
// debug (FLASH_DBG_XQCHK): rows of a and b that differ -> rec [n][5] {layer, kind, row, first word, a word}, rec[0] count
__global__ void k_cmp_rows(const unsigned* a, const unsigned* b, int rows, int words, unsigned* rec, int li, int kind) { QE_IDLE_PROBE_SITE;
    const int r = blockIdx.x;
    if (r >= rows) return;
    __shared__ int first;
    if (threadIdx.x == 0) first = 1 << 30;
    __syncthreads();
    for (int i = threadIdx.x; i < words; i += blockDim.x)
        if (a[(size_t)r * words + i] != b[(size_t)r * words + i]) atomicMin(&first, i);
    __syncthreads();
    if (threadIdx.x == 0 && first < (1 << 30)) {
        const unsigned k = atomicAdd(rec, 1u);
        if (k < 200) {
            unsigned* e = rec + 8 + k * 6;
            e[0] = li; e[1] = kind; e[2] = r; e[3] = first; e[4] = a[(size_t)r * words + first]; e[5] = b[(size_t)r * words + first];
        }
    }
}
__global__ void k_jobtrap(const int* njobs, int bound) { QE_IDLE_PROBE_SITE;
    if (*njobs > bound) { printf("[flash] FATAL: prefill MoE job list %d > grid %d (expert work would be skipped)\n", *njobs, bound); __trap(); }
}
__global__ void k_jobchk(const int* njobs, int bound, int cap, int tag, int m, unsigned* flag) { QE_IDLE_PROBE_SITE;
    const int n = *njobs;
    if (n > bound || n > cap) {
        if (atomicAdd(flag, 1u) < 8) printf("[jobchk] tag %d m %d: %d jobs > grid %d / buffer %d\n", tag, m, n, bound, cap);
    }
    // the largest count so far (per tag): flag[1 + tag] = max njobs, flag[4 + tag] = the bound of that call
    if (n > (int)flag[1 + tag]) { flag[1 + tag] = (unsigned)n; flag[4 + tag] = (unsigned)bound; }
}
// FLASH_JOBCHK [q35-kf-rev L1]: k_moe_dn WF 1 / 5 finds the INT8 shared-expert records by a backward scan from the list
// end; a record before a routed job would be decoded as 4-bit codes (silent garbage): count such lists in flag[7]
__global__ void k_jobtail(const MoeJob* jobs, const int* njobs, int m, int wf, unsigned* flag) { QE_IDLE_PROBE_SITE;
    const int n = *njobs;
    bool rec = false;
    for (int j = 0; j < n; j++) {
        const bool r = (reinterpret_cast<uintptr_t>(jobs[j].gq) & 1) != 0;
        if (rec && !r) {
            if (atomicAdd(flag + 7, 1u) < 8) printf("[jobchk] wf %d m %d: INT8 record before routed job %d of %d (records must be the list tail)\n", wf, m, j, n);
            return;
        }
        rec |= r;
    }
}
// FLASH_EC_VERIFY: slot / ring contents vs their host groups (k_csum formula on both sides)
static unsigned long long host_csum(const char* p, size_t bytes) {
    const uint32_t* w = reinterpret_cast<const uint32_t*>(p);
    unsigned long long s = 0;
    for (size_t i = 0; i < bytes / 4; i++) s += (unsigned long long)w[i] * (1 + (i & 255));
    return s;
}
int Worker::ec_verify(const char* where) {
    if (dt_) return 0;  // [disk-tier-r3] (no host copy of every cold group: FLASH_DISK_VERIFY=1 checks each read instead)
    CUDA_CHECK(cudaSetDevice(dev_));
    CUDA_CHECK(cudaDeviceSynchronize());
    struct Item { const char* dev; const char* host; int ci; int slot; int li; const char* kind; };
    std::vector<Item> it;
    if (ec_hsum_.size() != ec_src_.size()) ec_hsum_.assign(ec_src_.size(), 0);
    auto layer_of = [&](int ci) { for (int li = 0; li < LAYERS; li++) if (ci >= L_[li].coff && ci < L_[li].coff + L_[li].ncold) return li; return -1; };
    for (int s2 = 0; s2 < (int)ec_slots_.size(); s2++) {
        const EcSlot& sl = ec_slots_[s2];
        if (!sl.live || sl.ci < 0 || ec_pend_[sl.ci]) continue;
        if (ec_tab_h_[sl.ci] != (uintptr_t)sl.addr) continue;  // the table does not point here (yet)
        if (views()) { const int li = layer_of(sl.ci); if (li >= 0 && L_[li].cdev[sl.ci - L_[li].coff]) continue; }  // (peer VRAM source)
        it.push_back({sl.addr, ec_src_[sl.ci], sl.ci, s2, layer_of(sl.ci), sl.bt ? "cache(bt tail)" : sl.ss >= 0 ? "cache(slot state)" : "cache"});
    }
    // (staging skip: the ring positions of groups the last staged batch read from cache slots were not copied)
    const bool skipped = !views() && !pfs_res_.empty();
    if (pfs_ring_ && pfs_used_once_)
        for (int li = LAYERS - 2; li < LAYERS; li++) {
            const Layer& L = L_[li];
            for (int j = 0; j < std::min(L.ncold, pfs_capn()); j++)
                if ((L.cdev.empty() || !L.cdev[j]) && !(skipped && pfs_res_[L.coff + j]))
                    it.push_back({pfs_addr(li & 1, j), cold_h(L, j), -1, j, li, "staging ring"});
        }
    if (it.empty()) return 0;
    if (!ec_vsum_d_) ec_vsum_d_ = (unsigned long long*)dalloc((ec_slots_.size() + 2 * (size_t)std::max(1, pfs_cap_)) * 8);
    CUDA_CHECK(cudaMemsetAsync(ec_vsum_d_, 0, it.size() * 8, st_));  // (all on st_: a non-blocking stream)
    for (size_t k = 0; k < it.size(); k++)
        k_csum<<<64, 256, 0, st_>>>(reinterpret_cast<const uint32_t*>(it[k].dev), GRP_BYTES / 4, ec_vsum_d_ + k);
    std::vector<unsigned long long> d(it.size());
    CUDA_CHECK(cudaMemcpyAsync(d.data(), ec_vsum_d_, it.size() * 8, cudaMemcpyDeviceToHost, st_));
    CUDA_CHECK(cudaStreamSynchronize(st_));
    int bad = 0, bad_ring = 0, bad_cache = 0;
    for (size_t k = 0; k < it.size(); k++) {
        unsigned long long h;
        if (it[k].ci >= 0) { if (!ec_hsum_[it[k].ci]) ec_hsum_[it[k].ci] = host_csum(it[k].host, GRP_BYTES); h = ec_hsum_[it[k].ci]; }
        else h = host_csum(it[k].host, GRP_BYTES);
        if (h != d[k]) {
            if (it[k].ci < 0) bad_ring++; else bad_cache++;
            if (bad == 0) {  // details of the first mismatch: zero words and the first differing word
                std::vector<uint32_t> dv(GRP_BYTES / 4);
                CUDA_CHECK(cudaMemcpy(dv.data(), it[k].dev, GRP_BYTES, cudaMemcpyDeviceToHost));
                const uint32_t* hv = reinterpret_cast<const uint32_t*>(it[k].host);
                size_t zd = 0, zh = 0, first = (size_t)-1, ndiff = 0;
                for (size_t w = 0; w < dv.size(); w++) {
                    zd += dv[w] == 0; zh += hv[w] == 0;
                    if (dv[w] != hv[w]) { ndiff++; if (first == (size_t)-1) first = w; }
                }
                fprintf(stderr, "[ec_verify] rank %d first mismatch (%s slot %d group %d layer %d): %zu of %zu words differ, first at word %zu (dev %08x host %08x); zero words dev %zu host %zu\n",
                        p_.rank, it[k].kind, it[k].slot, it[k].ci, it[k].li, ndiff, dv.size(), first, dv[first], hv[first], zd, zh);
            }
            if (bad < 4) fprintf(stderr, "[ec_verify] rank %d %s: MISMATCH %s slot %d group %d layer %d\n", p_.rank, where, it[k].kind, it[k].slot, it[k].ci, it[k].li);
            bad++;
        }
    }
    fprintf(stderr, "[ec_verify] rank %d %s: %zu groups checked, %d mismatches (ring %d, cache %d); ring cap %d, layer 46/47 ncold %d/%d\n", p_.rank, where,
            it.size(), bad, bad_ring, bad_cache, pfs_cap_, L_[LAYERS - 2].ncold, L_[LAYERS - 1].ncold);
    return bad;
}
// FLASH_GSUM: per-group sums of nb groups at stride GRP_BYTES (k_csum weights, word index within the group)
__global__ void k_gsum(const uint32_t* __restrict__ g, unsigned long long* __restrict__ out) { QE_IDLE_PROBE_SITE;
    const uint32_t* p = g + (size_t)blockIdx.x * (GRP_BYTES / 4);
    unsigned long long s = 0;
    for (size_t i = threadIdx.x; i < GRP_BYTES / 4; i += blockDim.x) s += (unsigned long long)p[i] * (1 + (i & 255));
    __shared__ unsigned long long sh[256];
    sh[threadIdx.x] = s;
    __syncthreads();
    for (int o = 128; o > 0; o >>= 1) { if ((int)threadIdx.x < o) sh[threadIdx.x] += sh[threadIdx.x + o]; __syncthreads(); }
    if (threadIdx.x == 0) out[blockIdx.x] = sh[0];
}
static unsigned long long gmix(unsigned long long h, unsigned long long id) {
    unsigned long long x = h ^ (id * 0x9E3779B97F4A7C15ull);
    x ^= x >> 31; x *= 0xBF58476D1CE4E5B9ull; x ^= x >> 29;
    return x;
}
void Worker::gsum(int nw, unsigned long long* experts, unsigned long long* other) {
    CUDA_CHECK(cudaSetDevice(dev_));
    CUDA_CHECK(cudaDeviceSynchronize());
    unsigned long long ex = 0;
    std::vector<Layer*> ls;
    for (auto& L : L_) ls.push_back(&L);
    if (has_mtp_) ls.push_back(&mtp_);
    std::vector<const void*> gbase;
    for (size_t k = 0; k < ls.size(); k++) {
        Layer& L = *ls[k];
        if (!L.gmap) continue;
        std::vector<int> gm((NE + 1) * NGRP);
        CUDA_CHECK(cudaMemcpy(gm.data(), L.gmap, gm.size() * 4, cudaMemcpyDeviceToHost));
        const int nd = std::min(L.ndev, 1 << 20);
        // [q35-nf4 L4] shared groups with an INT8 record (no slot): the record's bytes, not a slot
        std::vector<unsigned long long> rsum(NGRP, 0);
        std::vector<char> isrec(gm.size(), 0);
#ifdef QE_Q35
        {
            const char* rp[NGRP] = {};
            CUDA_CHECK(cudaMemcpy(rp, L.gmap + kSh8Off, sizeof rp, cudaMemcpyDeviceToHost));
            std::vector<char> hb(SH8_BYTES);
            for (int g = 0; g < NGRP; g++)
                if (rp[g] && gm[NE * NGRP + g] >= 0) {
                    CUDA_CHECK(cudaMemcpy(hb.data(), rp[g], SH8_BYTES, cudaMemcpyDeviceToHost));
                    rsum[g] = host_csum(hb.data(), SH8_BYTES);
                    isrec[NE * NGRP + g] = 1;
                }
        }
#endif
        int maxdev = 0;
        for (size_t i = 0; i < gm.size(); i++) if (!isrec[i] && gm[i] >= 0 && gm[i] < nd) maxdev = std::max(maxdev, gm[i] + 1);
        std::vector<unsigned long long> dsum(maxdev);
        if (maxdev) {
            unsigned long long* d;
            CUDA_CHECK(cudaMalloc(&d, (size_t)maxdev * 8));
            k_gsum<<<maxdev, 256, 0, st_>>>(reinterpret_cast<const uint32_t*>(L.groups), d);
            CUDA_CHECK(cudaMemcpyAsync(dsum.data(), d, (size_t)maxdev * 8, cudaMemcpyDeviceToHost, st_));
            CUDA_CHECK(cudaStreamSynchronize(st_));
            CUDA_CHECK(cudaFree(d));
            gbase.push_back(L.groups);
        }
        std::vector<int> cold;
        for (int i = 0; i < (int)gm.size(); i++) if (!isrec[i] && gm[i] >= nd) cold.push_back(i);
        std::vector<unsigned long long> hs(cold.size());
        std::vector<std::thread> th;
        for (int t = 0; t < 8; t++)
            th.emplace_back([&, t] {
                for (size_t q = t; q < cold.size(); q += 8)
                    hs[q] = !L.cdev.empty() && L.cdev[gm[cold[q]] - nd] ? 0ull
                            : dt_ && &L != &mtp_ ? dt_group_csum((int)k, cold[q])  // ([disk-tier-r23fix] review L4: from the group file)
                                                 : host_csum(cold_h(L, gm[cold[q]] - nd), GRP_BYTES);
            });
        for (auto& x : th) x.join();
        size_t ci = 0;
        for (int i = 0; i < (int)gm.size(); i++) {
            if (gm[i] < 0) continue;
            const unsigned long long h = isrec[i] ? rsum[i - NE * NGRP] : gm[i] < nd ? dsum[gm[i]] : hs[ci++];
            ex += gmix(h, ((unsigned long long)k << 20) | (unsigned)i);
        }
    }
    unsigned long long ot = 0;
    {
        unsigned long long* d;
        CUDA_CHECK(cudaMalloc(&d, 8));
        CUDA_CHECK(cudaMemsetAsync(d, 0, 8, st_));
        static const int gs2 = env_int("FLASH_GSUM", 0);
        FILE* fa = nullptr;
        if (gs2 >= 2) { char fn[256]; snprintf(fn, sizeof(fn), "%s.rank%d", env_str("FLASH_GSUM_OUT") ? env_str("FLASH_GSUM_OUT") : "gsum", p_.rank); fa = fopen(fn, "w"); }
        for (int i = 0; i < nw && i < (int)allocs_.size(); i++) {
            if (std::find(gbase.begin(), gbase.end(), allocs_[i].first) != gbase.end()) continue;  // the expert group arrays
            if (fa) {  // per allocation (index, bytes, sum) for a diff between processes
                unsigned long long* d1;
                CUDA_CHECK(cudaMalloc(&d1, 8));
                CUDA_CHECK(cudaMemsetAsync(d1, 0, 8, st_));
                k_csum<<<256, 256, 0, st_>>>((const uint32_t*)allocs_[i].first, allocs_[i].second / 4, d1);
                unsigned long long v;
                CUDA_CHECK(cudaMemcpyAsync(&v, d1, 8, cudaMemcpyDeviceToHost, st_));
                CUDA_CHECK(cudaStreamSynchronize(st_));
                CUDA_CHECK(cudaFree(d1));
                fprintf(fa, "%d %zu %016llx\n", i, allocs_[i].second, v);
            }
            k_csum<<<256, 256, 0, st_>>>((const uint32_t*)allocs_[i].first, allocs_[i].second / 4, d);
        }
        if (fa) fclose(fa);
        CUDA_CHECK(cudaMemcpyAsync(&ot, d, 8, cudaMemcpyDeviceToHost, st_));
        CUDA_CHECK(cudaStreamSynchronize(st_));
        CUDA_CHECK(cudaFree(d));
    }
    *experts = ex;
    *other = ot;
}
void Worker::ec_reset_stats() {
    ec_collect();
    EcStats z;
    z.ncold = ec_st_.ncold;
    z.slots = ec_st_.slots;
    z.bt_slots = ec_st_.bt_slots;
    z.seed_gbs = ec_st_.seed_gbs;
    ec_st_ = z;
}

void Worker::get_stats(std::vector<int>& out) {
    CUDA_CHECK(cudaSetDevice(dev_));
    out.assign((size_t)(LAYERS + 1) * NE, 0);
    for (int l = 0; l <= LAYERS; l++) {
        const Layer& L = l < LAYERS ? L_[l] : mtp_;
        if (L.stats) CUDA_CHECK(cudaMemcpy(out.data() + (size_t)l * NE, L.stats, NE * 4, cudaMemcpyDeviceToHost));
    }
}

// debug: the pooled indexer keys of the first nb blocks of every QSA layer (+ MTP) of this card -> file
void Worker::dump_ikb(const char* path, int nb) {
    CUDA_CHECK(cudaSetDevice(dev_));
    CUDA_CHECK(cudaStreamSynchronize(st_));
    nb = std::min(nb, rows_ / IDX_R);
    FILE* f = fopen(path, "wb");
    std::vector<bf16> h((size_t)nb * IDX_HD);
    for (int l = 0; l <= LAYERS; l++) {
        const Layer& L = l < LAYERS ? L_[l] : mtp_;
        if (!L.ikb) continue;
        CUDA_CHECK(cudaMemcpy(h.data(), L.ikb, h.size() * 2, cudaMemcpyDeviceToHost));
        fwrite(h.data(), 2, h.size(), f);
    }
    fclose(f);
}

void Worker::reset() {
    CUDA_CHECK(cudaSetDevice(dev_));
    const int vl = p_.v1 - p_.v0, kl = p_.k1 - p_.k0;
    const int ch = 2 * kl * DK + vl * DV;
    for (auto& L : L_) {
        if (L.S) CUDA_CHECK(cudaMemsetAsync(L.S, 0, (size_t)vl * DK * DV * 4, st_));
        if (L.conv_hist) CUDA_CHECK(cudaMemsetAsync(L.conv_hist, 0, (size_t)3 * ch * 4, st_));
        if (L.ple_hist) CUDA_CHECK(cudaMemsetAsync(L.ple_hist, 0, (size_t)9 * RW * 4, st_));
        if (L.ik_tail) CUDA_CHECK(cudaMemsetAsync(L.ik_tail, 0, IDX_TAIL * IDX_HD * 4, st_));
    }
    if (mtp_.ik_tail) CUDA_CHECK(cudaMemsetAsync(mtp_.ik_tail, 0, IDX_TAIL * IDX_HD * 4, st_));
    prev_m_ = 0;
    CUDA_CHECK(cudaStreamSynchronize(st_));
}

