// Shared collectives (27B, Flash-Next / Qwen4, GLM): host side. Lines 1627-2189 of comm.cu before the shared-kernels split.
// Holds: comm test hooks, comm_create, P2P enable / free, units, stream SMs, grid caps, allreduce_add(_hc), rs_own, allreduce_hc_ok.
// Piece of comm.cu, included there at file scope in the old order; not a standalone file.
float comm_test_store_us() {
    static const float v = (float)env_double("QE_DECODE_TEST_STORE_US", 0.0);
    return v;
}
void comm_test_spin(cudaStream_t st) {
    if (comm_test_store_us() > 0.f) test_spin_kernel<<<1, 1, 0, st>>>((unsigned long long)(comm_test_store_us() * 1000.f));
}

Comm comm_create(int ngpu, int max_elems, int ll_hidden) {
    Comm c;
    c.ngpu = ngpu;
    c.max_elems = max_elems;
    c.ll_hidden = ll_hidden;
    c.clear = !(env_int("QE_LL_NOCLEAR", 0));
    c.coal = env_set("QE_AR_COAL") ? env_int("QE_AR_COAL", true) != 0 : true;
    const unsigned fl = cudaHostAllocMapped | cudaHostAllocPortable;
    // (+ one barrier word per rank after the LL words, bump_epoch_scrub_kernel)
    const size_t llb = (size_t)ngpu * 4 * kMaxBatchRows * ((ll_hidden + 2) / 3) * sizeof(uint2) + (size_t)ngpu * sizeof(unsigned);
    CUDA_CHECK(cudaHostAlloc(&c.ll, llb, fl));
    memset(c.ll, 0, llb);
    CUDA_CHECK(cudaHostAlloc(&c.data, (size_t)ngpu * kCommSlots * max_elems * sizeof(float), fl));
    CUDA_CHECK(cudaHostAlloc(&c.flags, (size_t)ngpu * kCommSlots * sizeof(unsigned), fl));
    memset(c.flags, 0, (size_t)ngpu * kCommSlots * sizeof(unsigned));
    return c;
}

bool comm_enable_p2p(Comm& c, const int* devices) {
    if (!env_int("QE_P2P", 1) || c.ngpu < 2 || c.ngpu > 4) return false;
    // (two ranks on one card, a test of TP4 on 3 cards: their buffers are local to each other, no peer access needed)
    for (int i = 0; i < c.ngpu; i++)
        for (int j = 0; j < c.ngpu; j++) {
            int can = 0;
            if (i != j && devices[i] != devices[j] && (cudaDeviceCanAccessPeer(&can, devices[i], devices[j]) != cudaSuccess || !can))
                return false;
        }
    const size_t bytes = (size_t)4 * c.ngpu * kMaxBatchRows * pll_row_words(c.ll_hidden) * sizeof(uint4);
    for (int i = 0; i < c.ngpu; i++) {
        CUDA_CHECK(cudaSetDevice(devices[i]));
        for (int j = 0; j < c.ngpu; j++) {
            if (i == j || devices[i] == devices[j]) continue;
            const cudaError_t r = cudaDeviceEnablePeerAccess(devices[j], 0);
            if (r != cudaSuccess && r != cudaErrorPeerAccessAlreadyEnabled) {
                fprintf(stderr, "P2P: enabling peer access %d->%d failed (%s), host path\n",
                        devices[i], devices[j], cudaGetErrorString(r));
                cudaGetLastError();
                comm_free_p2p(c, devices);
                return false;
            }
            cudaGetLastError();
        }
        CUDA_CHECK(cudaMalloc(&c.pll[i], bytes));
        CUDA_CHECK(cudaMemset(c.pll[i], 0, bytes));
        CUDA_CHECK(cudaMalloc(&c.pag[i], (size_t)2 * c.ngpu * kAgWords * sizeof(uint2)));
        CUDA_CHECK(cudaMemset(c.pag[i], 0, (size_t)2 * c.ngpu * kAgWords * sizeof(uint2)));
        c.rs_rows = c.max_elems / c.ll_hidden;
        c.rs_own = (c.rs_rows + c.ngpu - 1) / c.ngpu;
        CUDA_CHECK(cudaMalloc(&c.prs1[i], (size_t)c.ngpu * c.rs_own * c.ll_hidden * 2));
        CUDA_CHECK(cudaMalloc(&c.prs2[i], (size_t)c.rs_rows * c.ll_hidden * 2));
        CUDA_CHECK(cudaMalloc(&c.pflags[i], (size_t)c.ngpu * kCommSlots * sizeof(unsigned)));
        CUDA_CHECK(cudaMemset(c.pflags[i], 0, (size_t)c.ngpu * kCommSlots * sizeof(unsigned)));
        if (env_int("QE_AR_CE", 1)) {  // copy-engine prefill all-reduce
            CUDA_CHECK(cudaMalloc(&c.cfl[i], (size_t)2 * c.ngpu * kCeSlots * sizeof(unsigned)));
            CUDA_CHECK(cudaMemset(c.cfl[i], 0, (size_t)2 * c.ngpu * kCeSlots * sizeof(unsigned)));
            CUDA_CHECK(cudaMalloc(&c.pstage[i], (size_t)c.rs_rows * c.ll_hidden * 2));
        }
        if ((env_int("QE_AR_OWNFIN", 0)) ||
            ((env_int("QE_AR_CE", 1)) && env_int("QE_AR_CEOF", 0))) {
            // owner-finished prefill AR: receive rows (SM path off by default: slower; CE path QE_AR_CEOF=1)
            c.pxsc_row = (c.ll_hidden / 128) * 4 * 2 * 2;  // the largest record set: gemm_i8v G = 32 (>= x_to_i8 layout)
            CUDA_CHECK(cudaMalloc(&c.pxn[i], (size_t)c.rs_rows * c.ll_hidden * 2));
            CUDA_CHECK(cudaMalloc(&c.pxq[i], (size_t)c.rs_rows * c.ll_hidden));
            CUDA_CHECK(cudaMalloc(&c.pxsc[i], (size_t)(c.rs_rows + 32) * c.pxsc_row * 4));
        }
    }
    CUDA_CHECK(cudaSetDevice(devices[0]));
    for (int i = 0; i < c.ngpu; i++) c.dev[i] = devices[i];
    c.p2p = true;
    return true;
}

void comm_free_p2p(Comm& c, const int* devices) {
    for (int i = 0; i < c.ngpu; i++) {
        cudaSetDevice(devices[i]);
        for (void* q : {(void*)c.pll[i], (void*)c.pag[i], (void*)c.prs1[i], (void*)c.prs2[i], (void*)c.pflags[i], (void*)c.pxn[i],
                        (void*)c.pxq[i], (void*)c.pxsc[i], (void*)c.cfl[i], (void*)c.pstage[i]})
            if (q) cudaFree(q);
        c.cfl[i] = nullptr;
        c.pstage[i] = nullptr;
        c.pxn[i] = nullptr;
        c.pxq[i] = nullptr;
        c.pxsc[i] = nullptr;
        c.pll[i] = nullptr;
        c.pag[i] = nullptr;
        c.prs1[i] = c.prs2[i] = nullptr;
        c.pflags[i] = nullptr;
    }
    c.p2p = false;
    // no peer access: there is no P2P path to time against host memory (every collective goes through it already)
    comm_free_decode_host(c);
    c.dcal = false;
}

__global__ void bump_epoch2_kernel(unsigned* a, unsigned* b) { QE_IDLE_PROBE_SITE; *a += 1, *b += 1; }
void comm_begin_unit(const CommCounters& ctr, cudaStream_t st);
// (27B KV split: the host decode candidate binds the LL scrub, which the host words need: their readers do not clear)
void comm_begin_unit2(const CommCounters& ctr, unsigned* xep, cudaStream_t st) {
    if (!ctr.ll_host) return (void)(bump_epoch2_kernel<<<1, 1, 0, st>>>(ctr.epoch, xep));
    comm_begin_unit(ctr, st);
    bump_epoch_kernel<<<1, 1, 0, st>>>(xep);
}
// The epoch bump of a unit on the host path (comm_bind_ll_scrub). Every kLLScrubUnits units all ranks meet here, so every
// collective of the earlier units has ended on every rank, and each rank clears its own words before it writes new ones.
__global__ void __launch_bounds__(kLL16Threads) bump_epoch_scrub_kernel(unsigned* epoch, uint2* ll, int ngpu, int rank, int hidden) { QE_IDLE_PROBE_SITE;
    const unsigned e = *epoch + 1;
    __syncthreads();  // (every thread has read the old value)
    if (threadIdx.x == 0) *epoch = e;
    if (e & (kLLScrubUnits - 1)) return;
    const size_t slot_words = (size_t)kMaxBatchRows * ((hidden + 2) / 3);  // uint2 units, as the LL kernels
    if (threadIdx.x == 0) {
        unsigned* bar = reinterpret_cast<unsigned*>(ll + (size_t)ngpu * 4 * slot_words);
        st_release_sys(bar + rank, e);
        for (int g = 0; g < ngpu; g++) {
            if (g == rank) continue;
            unsigned v = ld_acquire_sys(bar + g);
            for (unsigned ws = 0; (int)(v - e) < 0;) { v = ld_acquire_sys(bar + g); QE_WD_POLL(ws, kWdLL16, g, e, v); }
        }
    }
    __syncthreads();
    uint4* mine = reinterpret_cast<uint4*>(ll + (size_t)rank * 4 * slot_words);
    const size_t n = 2 * slot_words;  // 16-byte words of this rank's 4 slots
    for (size_t i = threadIdx.x; i < n; i += kLL16Threads) st_ll16(mine + i, make_uint4(0u, 0u, 0u, 0u));
    __threadfence_system();  // before this rank's next words, which a peer may be polling for
}

void comm_bind_ll_scrub(CommCounters& ctr, const Comm& c, int rank) {
    if ((c.p2p && !c.dhost) || c.ngpu < 2 || !c.ll || !c.clear) return;
    ctr.ll_host = c.ll;
    ctr.ll_rank = rank;
    ctr.ll_ngpu = c.ngpu;
    ctr.ll_hidden = c.ll_hidden;
}

void comm_begin_unit(const CommCounters& ctr, cudaStream_t st) {
    if (ctr.ll_host) bump_epoch_scrub_kernel<<<1, kLL16Threads, 0, st>>>(ctr.epoch, ctr.ll_host, ctr.ll_ngpu, ctr.ll_rank, ctr.ll_hidden);
    else bump_epoch_kernel<<<1, 1, 0, st>>>(ctr.epoch);
}

// [i93-nop2p] the prefill row all-reduces (allreduce_rows / rs_rows / hc_pull / rs_own kernels) end phase 1 with a
// grid-wide spin barrier (exchange: every block waits for the GPU's last block), so the whole grid must be resident at
// once. Up to 64 blocks of 512 threads do not fit on a small card (issue #93: RTX 5060 Ti, 36 SMs; rs_rows at 64+
// registers holds 1-2 blocks per SM): the resident blocks spin forever and the watchdog aborts. One block per SM is
// always resident on an otherwise idle SM (512 threads x <= 128 registers), and the kernels stride their rows over the
// grid, so the block count is capped below the SM count. [fix201-arcap] (review M1) 1/5 of the SMs stay spare, so a
// 1-block-per-SM variant (sm_86 OwnFin: 128 registers) still becomes resident when a few SMs are held by a kernel on
// another stream (a single-warp wait, a decode kernel): 82 SMs -> 66 (a 3090 keeps its 64 blocks), 36 -> 29. An
// occupancy-based cap (resident blocks per SM x SMs) is never lower for a kernel that launches at all, so it is not used.
// (review L1) A stream made in a green context (TP ranks sharing a card, the D3 C worker's partition) has only that
// partition's SMs: comm_stream_sms() records them, and the cap uses them. MPS active-thread limits are not seen.
// (review M2) The first capped launch on a card logs the kernel's registers and blocks per SM (diagnostic only).
// QE_AR_GRID_CAP (test only): 0 no cap (2.0.0 launches), 2 the SM count without spare SMs (the first #93 fix)
static std::mutex& st_sms_mu() { static std::mutex* m = new std::mutex; return *m; }
static std::unordered_map<cudaStream_t, int>& st_sms_map() { static auto* m = new std::unordered_map<cudaStream_t, int>; return *m; }
static std::atomic<bool> g_st_sms_any{false};
void comm_stream_sms(cudaStream_t st, int sms) {
    if (!st || sms <= 0) return;
    std::lock_guard<std::mutex> lk(st_sms_mu());
    st_sms_map()[st] = sms;
    g_st_sms_any.store(true);
}
static int stream_sms(cudaStream_t st) {
    if (!g_st_sms_any.load(std::memory_order_relaxed)) return 0;
    std::lock_guard<std::mutex> lk(st_sms_mu());
    auto it = st_sms_map().find(st);
    return it == st_sms_map().end() ? 0 : it->second;
}
static int ar_grid_cap(int nb, const void* fn, cudaStream_t st) {
    static const int mode = env_int("QE_AR_GRID_CAP", 1);
    if (mode == 0) return nb;
    static std::atomic<int> sms[16];
    int d = 0;
    if (cudaGetDevice(&d) != cudaSuccess) { (void)cudaGetLastError(); return nb; }
    int v = d >= 0 && d < 16 ? sms[d].load(std::memory_order_relaxed) : 0;
    if (v <= 0) {
        if (cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, d) != cudaSuccess || v <= 0) {
            (void)cudaGetLastError();
            return nb;
        }
        if (d >= 0 && d < 16) sms[d].store(v, std::memory_order_relaxed);
    }
    const int part = stream_sms(st);
    const int sm = part > 0 && part < v ? part : v;
    const int cap = mode == 2 ? sm : std::max(1, sm - sm / 5);
    if (nb > cap && d >= 0 && d < 16) {
        static std::atomic<bool> said[16];
        if (!said[d].exchange(true)) {
            cudaFuncAttributes fa{};
            int per = -1;
            if (cudaFuncGetAttributes(&fa, fn) != cudaSuccess) { (void)cudaGetLastError(); fa.numRegs = -1; }
            if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per, fn, 512, 0) != cudaSuccess) { (void)cudaGetLastError(); per = -1; }
            char ps[48] = "";
            if (part > 0 && part < v) snprintf(ps, sizeof ps, " (this stream's partition: %d)", part);
            fprintf(stderr, "[comm] GPU%d has %d SMs%s: the prefill all-reduce grids (grid-wide barrier) are capped at %d blocks "
                            "(%d asked, %d SMs kept spare); first capped kernel: %d registers, %d blocks of 512 threads per SM, "
                            "%d resident blocks\n",
                    d, v, ps, cap, nb, sm - cap, fa.numRegs, per, per > 0 ? per * sm : -1);
        }
    }
    return std::max(1, std::min(nb, cap));
}

static bool rs_rows_p2p(const Comm& c, int m, int h) {
    static const bool rs = env_set("QE_AR_RS_ROWS") ? env_int("QE_AR_RS_ROWS", true) != 0 : true;
    return rs && c.ngpu > 1 && m >= 3 * c.ngpu && m > kMaxGemvW4Tokens && c.p2p && c.prs1[0] != nullptr &&
           c.pflags[0] != nullptr && m <= c.rs_rows && h == c.ll_hidden;
}
bool allreduce_deferrable(const Comm& c, int m, int h, int rs_off) {
    static const bool on = env_int("QE_AR_DEFER", 1);
    return on && rs_rows_p2p(c, m, h) && rs_off + m <= c.rs_rows;
}
void allreduce_finish(float* resid, int m, int h, const Comm& c, int rank, const bf16* norm_w, float eps,
                      bf16* xn, int rs_off, cudaStream_t st, int8_t* xq, float* xsc, int G, int* ctr, bool wxn,
                      const SteerArg* sa) {
    const uint2* sums = c.prs2[rank] + (size_t)rs_off * (h >> 2);
    const SteerArg S = sa ? *sa : SteerArg();  // layer-output steering fused before the norm
    if (xq && G) CHECK((h >> 2) % 32 == 0, "fused quantization needs h %% 128 == 0 (%d)", h);
    if (!xq || !G) ar_finish_kernel<0><<<m, 512, 0, st>>>(resid, sums, h, norm_w, eps, xn, nullptr, nullptr, ctr, true, S);
    else if (gemm_i8_variant() >= 2) {
        if (G == 128) ar_finish_kernel<128, 2><<<m, 512, 0, st>>>(resid, sums, h, norm_w, eps, xn, xq, xsc, ctr, wxn, S);
        else if (G == 64) ar_finish_kernel<64, 2><<<m, 512, 0, st>>>(resid, sums, h, norm_w, eps, xn, xq, xsc, ctr, wxn, S);
        else ar_finish_kernel<32, 2><<<m, 512, 0, st>>>(resid, sums, h, norm_w, eps, xn, xq, xsc, ctr, wxn, S);
    } else if (gemm_i8_variant()) {
        if (G == 128) ar_finish_kernel<128><<<m, 512, 0, st>>>(resid, sums, h, norm_w, eps, xn, xq, xsc, ctr, wxn, S);
        else if (G == 64) ar_finish_kernel<64><<<m, 512, 0, st>>>(resid, sums, h, norm_w, eps, xn, xq, xsc, ctr, wxn, S);
        else ar_finish_kernel<32><<<m, 512, 0, st>>>(resid, sums, h, norm_w, eps, xn, xq, xsc, ctr, wxn, S);
    } else {
        if (G == 128) ar_finish_kernel<128, 0><<<m, 512, 0, st>>>(resid, sums, h, norm_w, eps, xn, xq, xsc, ctr, wxn, S);
        else if (G == 64) ar_finish_kernel<64, 0><<<m, 512, 0, st>>>(resid, sums, h, norm_w, eps, xn, xq, xsc, ctr, wxn, S);
        else ar_finish_kernel<32, 0><<<m, 512, 0, st>>>(resid, sums, h, norm_w, eps, xn, xq, xsc, ctr, wxn, S);
    }
}

static bool ar_rsum() {
    static const bool on = env_int("QE_AR_RSUM", 1);
    return on;
}
static bool ar1_split() {  // [q27-ar1-split] QE_AR1_SPLIT=0: one card keeps one 768-thread block per row
    static const bool v = env_int("QE_AR1_SPLIT", 1) != 0;
    return v;
}
static bool ar_split() {  // QE_AR_SPLIT: LL16 rows without the fused norm over 128-thread blocks (1, default) or one block
    static const bool v = env_int("QE_AR_SPLIT", 1) != 0;
    return v;
}
static int ar_rs_min() {  // min rows of the decode reduce-scatter + all-gather (MODE 2)
    static const int v = env_int("QE_AR_RS_MIN", 3);  // m >= 3: fewer bytes beat the extra hop (ar_bench)
    return v;
}

void allreduce_add(float* resid, const float* partial, int m, int h, const Comm& c, int rank,
                   const CommCounters& ctr, cudaStream_t st, const bf16* norm_w, float eps,
                   bf16* xn, int ll_idx, bool overlapped, __half* xh, bool defer, int rs_off, bool part_bf16,
                   const OwnFin* of, const SteerArg* sa) {
    if (qe_fault_skip(rank, "ar")) return;  // test only (QE_FAULT_SKIP_AR_RANK): this rank skips the collective
    if (ll_idx >= 0 && m <= kMaxBatchRows && c.dxfer == kXferHost && c.p2p && c.dhost) {  // decode: the host path
        allreduce_add(resid, partial, m, h, comm_decode_view(c), rank, ctr, st, norm_w, eps, xn, ll_idx, overlapped, xh,
                      defer, rs_off, part_bf16, of, sa);
        return;
    }
    if (ll_idx >= 0 && m <= kMaxBatchRows && c.p2p && !c.hview && ::comm_test_store_us() > 0.f)  // test: emulated store stall
        test_spin_kernel<<<1, 1, 0, st>>>((unsigned long long)(::comm_test_store_us() * 1000.f));
    // layer-output steering (steer.cuh): fused into the LL16 / LLC kernels below; after the others, the separate
    // steer_fix (a deferred all-reduce gets it in allreduce_finish instead)
    CHECK(!sa || sa->li < 0 || (!defer && !of), "steering: a deferred all-reduce is steered by allreduce_finish");
    const SteerArg S = sa && !defer ? *sa : SteerArg();
    bool fused = false;
    CHECK(!defer || allreduce_deferrable(c, m, h, rs_off), "allreduce defer %d", m);
    CHECK(!part_bf16 || (defer && m > kMaxGemvW4Tokens), "bf16 partials: deferred prefill rows only");
    CHECK(!of || (defer && allreduce_ownfin_ok(c, h) && norm_w), "owner-finished AR: deferred P2P rows only");
    CHECK(m * h <= c.max_elems && (h / 4) % kCommBlocks == 0, "allreduce %dx%d", m, h);
    CHECK(!xh || (m <= kMaxBatchRows && h % 64 == 0), "allreduce xh %d %d", m, h);
    if (ll_idx >= 0 && m <= kMaxBatchRows) {
        CHECK(ll_idx < 1023 && h == c.ll_hidden && h <= 3 * kLLThreads * kLLMaxWords &&
                  c.ngpu <= 4, "ll");
        static const int ll16 = env_int("QE_LL16", 1);  // min rows (0: off); one protocol for every row count keeps the norm bit-identical (MTP == greedy)
        // QE_AR_RSUM (default 1): the reduced sum is rounded to bf16 before the residual update (as
        // the prefill reduce-scatter does); this lets rows >= QE_AR_RS_MIN use the reduce-scatter +
        // all-gather protocol (MODE 2, P2P) with results bit-identical to the all-to-all (MODE 1).
        // QE_AR_RSUM=0: the old fp32 sum, all-to-all only.
        const int mode = !ar_rsum() ? 0 : (c.p2p && c.ngpu > 2 && m >= ar_rs_min()) ? 2 : 1;
        static const int arq = env_int("QE_AR_Q", 0);  // experimental, lossy
        if (arq && c.p2p && c.ngpu > 2 && h <= kQE * kLL16Threads) {
            const bool rs = m >= ar_rs_min();
            if (arq == 2) {
                if (rs) allreduce_llq_kernel<true, true><<<m, kLL16Threads, 0, st>>>(resid, partial, h, c, rank, ctr, ll_idx, norm_w, eps, xn, xh);
                else allreduce_llq_kernel<false, true><<<m, kLL16Threads, 0, st>>>(resid, partial, h, c, rank, ctr, ll_idx, norm_w, eps, xn, xh);
            } else {
                if (rs) allreduce_llq_kernel<true, false><<<m, kLL16Threads, 0, st>>>(resid, partial, h, c, rank, ctr, ll_idx, norm_w, eps, xn, xh);
                else allreduce_llq_kernel<false, false><<<m, kLL16Threads, 0, st>>>(resid, partial, h, c, rank, ctr, ll_idx, norm_w, eps, xn, xh);
            }
        } else if (ll16 > 0 && m >= ll16 && h <= 7 * kLL16Threads) {
            // QE_AR_LOSSLESS = min rows of the packed protocol (default 8: ar_bench m8 11,6 -> 10,5 us, m4 slower; 0: off)
            static const int lossless = env_int("QE_AR_LOSSLESS", 8);
            if (mode == 2 && lossless > 0 && m >= lossless)
                allreduce_llc_kernel<<<m, kLL16Threads, h * sizeof(float), st>>>(resid, partial, h, c, rank, ctr, ll_idx,
                                                                             norm_w, eps, xn, xh, S), fused = true;
            // QE_AR_SPLIT (default 1): without the norm / steering / xn / xh outputs, a row runs on blocks of 128
            // threads (bench/ll16_floor.cu replica m=4 5.50 -> 4.87 us); 0: one 768-thread block per row
            else if (mode >= 1 && ar_split() && !norm_w && !xn && !xh && S.li < 0) {
                const dim3 g(m, ((h + 6) / 7 + 127) / 128);
                static const int probe = env_int("QE_AR_PROBE", 0);  // [q35-tp2s] timing probe only (wrong results)
                if (mode == 2)
                    allreduce_ll16_kernel<2, 128><<<g, 128, 0, st>>>(resid, partial, h, c, rank, ctr, ll_idx, norm_w, eps, xn, xh, S);
                else if (probe == 1)
                    allreduce_ll16_kernel<1, 128, 1><<<g, 128, 0, st>>>(resid, partial, h, c, rank, ctr, ll_idx, norm_w, eps, xn, xh, S);
                else if (probe == 2)
                    allreduce_ll16_kernel<1, 128, 2><<<g, 128, 0, st>>>(resid, partial, h, c, rank, ctr, ll_idx, norm_w, eps, xn, xh, S);
                else if (probe == 3) {}  // no all-reduce kernel at all
                else if (probe == 4)
                    allreduce_ll16_kernel<1, 128, 4><<<g, 128, 0, st>>>(resid, partial, h, c, rank, ctr, ll_idx, norm_w, eps, xn, xh, S);
                else
                    allreduce_ll16_kernel<1, 128><<<g, 128, 0, st>>>(resid, partial, h, c, rank, ctr, ll_idx, norm_w, eps, xn, xh, S);
                fused = true;
            } else if (mode == 1 && c.ngpu == 1 && norm_w && S.li < 0 && m <= kMaxGemvW4Tokens && ctr.ar1 && ar1_split()) {
                ar1_norm_kernel<<<dim3(m, kLL16Threads / kAr1Threads), kAr1Threads, 0, st>>>(resid, partial, h, c.coal, ctr.epoch, ll_idx,
                                                                                         ctr.ar1, norm_w, eps, xn, xh);
                fused = true;
            } else if (mode == 2)
                allreduce_ll16_kernel<2><<<m, kLL16Threads, 0, st>>>(resid, partial, h, c, rank, ctr, ll_idx,
                                                                     norm_w, eps, xn, xh, S), fused = true;
            else if (mode == 1)
                allreduce_ll16_kernel<1><<<m, kLL16Threads, 0, st>>>(resid, partial, h, c, rank, ctr, ll_idx,
                                                                     norm_w, eps, xn, xh, S), fused = true;
            else
                allreduce_ll16_kernel<0><<<m, kLL16Threads, 0, st>>>(resid, partial, h, c, rank, ctr, ll_idx,
                                                                     norm_w, eps, xn, xh, S), fused = true;
        } else {
            allreduce_ll_kernel<<<m, kLLThreads, 0, st>>>(resid, partial, h, c, rank, ctr, ll_idx,
                                                          norm_w, eps, xn, xh, mode != 0);
        }
    } else if (m <= kMaxGemvW4Tokens)  // without LL (prefill, LL off): 33+ rows take the RS / overlapped path
        allreduce_kernel<<<kCommBlocks, 256, 0, st>>>(resid, partial, m, h, c, rank, ctr, norm_w,
                                                      eps, xn, xh, ar_rsum());
    else {
        const int ovb = env_int("QE_AR_OV_BLOCKS", 4);  // (read per call: in-process A/B)
        static const bool rs = env_set("QE_AR_RS_ROWS") ? env_int("QE_AR_RS_ROWS", true) != 0 : true;
        static const int allb = env_int("QE_AR_BLOCKS_ALL", 0);  // experiments
        const int nb0 = std::min(m, allb ? allb : overlapped ? ovb : 64);
        if (of) {
            auto go = [&](auto pbt, auto gt) {
                constexpr bool P = decltype(pbt)::value;
                constexpr int GG = decltype(gt)::value;
                const int nb = ar_grid_cap(nb0, (const void*)allreduce_rs_rows_kernel<P, GG>, st);
                allreduce_rs_rows_kernel<P, GG><<<nb, 512, 0, st>>>(resid, partial, m, h, c, rank, ctr, norm_w,
                                                                    eps, xn, rs_off, false, of->wxn, of->v2);
            };
            using T = std::true_type;
            using F = std::false_type;
            auto gsel = [&](auto pbt) {
                if (of->G == 0) go(pbt, std::integral_constant<int, 0>{});
                else if (of->G == 32) go(pbt, std::integral_constant<int, 32>{});
                else if (of->G == 64) go(pbt, std::integral_constant<int, 64>{});
                else if (of->G == 128) go(pbt, std::integral_constant<int, 128>{});
                else CHECK(false, "OwnFin G %d", of->G);
            };
            if (part_bf16) gsel(T{});
            else gsel(F{});
        } else if (rs && c.ngpu > 1 && m >= 3 * c.ngpu && part_bf16)
            allreduce_rs_rows_kernel<true><<<ar_grid_cap(nb0, (const void*)allreduce_rs_rows_kernel<true>, st), 512, 0, st>>>(resid, partial, m, h, c, rank, ctr, norm_w,
                                                               eps, xn, rs_off, !defer, false, false, defer ? (env_int("QE_DBG_AR", 0) | (env_int("QE_AR_W16", 0) ? 16 : 0) | (env_int("QE_AR_PACE", 0) ? 32 : 0)) : 0);
        else if (rs && c.ngpu > 1 && m >= 3 * c.ngpu)
            allreduce_rs_rows_kernel<<<ar_grid_cap(nb0, (const void*)allreduce_rs_rows_kernel<>, st), 512, 0, st>>>(resid, partial, m, h, c, rank, ctr, norm_w,
                                                         eps, xn, rs_off, !defer, false, false, defer ? (env_int("QE_DBG_AR", 0) | (env_int("QE_AR_W16", 0) ? 16 : 0) | (env_int("QE_AR_PACE", 0) ? 32 : 0)) : 0);
        else
            allreduce_rows_kernel<<<ar_grid_cap(nb0, (const void*)allreduce_rows_kernel, st), 512, 0, st>>>(resid, partial, m, h, c, rank, ctr, norm_w,
                                                      eps, xn);
    }
    if (!fused && S.li >= 0) steer_fix(resid, m, h, S, norm_w, eps, xn, xh, st);
}

// Flash-Next: R[i] += inj_i * allreduce(partial) for the 4 hyper-connection streams (rows >= 3 * ngpu, P2P);
// returns false when the shape needs the generic path (allreduce_add into y + the residual update kernel)
static void allreduce_hc_staged(float* R, const float* inj, const float* partial, int m, int h, const Comm& c, int rank,
                                cudaStream_t st, int blocks, bool own_rows);  // c.xfer != kXferP2P (below)
// Pull variant of allreduce_rs_rows_kernel<HCW> (prefill-r4): SM stores into a peer's memory (P2P over PCIe) stall the
// memory system of the sending card for every kernel next to them (W4A8 GEMM next to a 16-block store stream: 4.3x
// slower; next to SM loads of the same bytes from the peer: +12 %; tools/mb/mb_gdn.cu), so the rows move by loads where
// the probe allows it (c.pullm bit 4 i + j: rank i reads rank j's rows; else j stores them into i's memory, as before).
// Every card packs its rows (bf16) into its staging rows c.pstage (pulled pairs, local stores) or the owner's prs1
// (pushed pairs), raises the RS flags; the owner of a row range reads the peers' rows of its range and sums them in the
// fixed GPU order (the same values and order as the push path: bit-identical); the second exchange is the barrier that
// keeps the next call's writes off rows a peer may still read. Full mode (!own_rows): the owner writes its sums into
// its own prs2 rows (and stores them into pushed peers' prs2), every card reads the owners' sums after the second
// exchange (the next call's sums are written only after its first exchange, i.e. after every peer finished this tail).
__device__ __forceinline__ bool pull_pair(const Comm& c, int reader, int owner) { return (c.pullm >> (4 * reader + owner)) & 1u; }
__global__ void __launch_bounds__(512) allreduce_hc_pull_kernel(float* __restrict__ R, const float* __restrict__ partial,
                                                                 int m, int h, Comm c, int rank, CommCounters ctr,
                                                                 const float* __restrict__ inj, bool own_rows, bool flat) { QE_IDLE_PROBE_SITE;
    __shared__ unsigned s_seq;
    if (threadIdx.x == 0) s_seq = *ctr.seq + 1;
    __syncthreads();
    const unsigned s1 = s_seq, s2 = s_seq + 1;
    const int h4 = h >> 2;
    const float4* p4 = reinterpret_cast<const float4*>(partial);
    float4* r4 = reinterpret_cast<float4*>(R);
    auto owner_begin = [&](int g) { return (int)((long)m * g / c.ngpu); };
    const int ob = owner_begin(rank), oe = owner_begin(rank + 1);
    uint2* const stage = c.pstage[rank];
    for (int r = blockIdx.x; r < m; r += gridDim.x) {
        if (r >= ob && r < oe) continue;
        int og = 0;
        while (og + 1 < c.ngpu && r >= owner_begin(og + 1)) og++;
        uint2* const dst = pull_pair(c, og, rank) ? stage + (size_t)r * h4
                                                  : c.prs1[og] + ((size_t)rank * c.rs_own + (r - owner_begin(og))) * h4;
        for (int i = threadIdx.x; i < h4; i += blockDim.x) dst[i] = pack_bf16x4(p4[(size_t)r * h4 + i]);
    }
    exchange(c, rank, ctr, s1, true, kWdArRowsExchange);
    uint2* const sums = c.prs2[rank];
    // own rows (sequence-parallel HC, perf F.3): (row, column) items over all threads of the grid, 2 items per thread
    // with every peer's load issued before the sums (one row per block left 128 of 512 threads busy in its second pass
    // and one load pair in flight per thread); the same values and summation order per element (bit-identical)
    static constexpr int kU = 2;
    if (flat && own_rows && c.ngpu <= 4 && (h & 3) == 0) {
        const long ne = (long)(oe - ob) * h4, stride = (long)gridDim.x * blockDim.x;
        for (long e0 = (long)blockIdx.x * blockDim.x + threadIdx.x; e0 < ne; e0 += stride * kU) {
            uint2 pv[kU][4];
#pragma unroll
            for (int u = 0; u < kU; u++) {
                const long e = e0 + u * stride;
                if (e >= ne) continue;
                const int r = ob + (int)(e / h4), i = (int)(e % h4);
                const size_t idx = (size_t)r * h4 + i;
#pragma unroll
                for (int g = 0; g < 4; g++)
                    if (g < c.ngpu)
                        pv[u][g] = g == rank ? pack_bf16x4(p4[idx])
                                             : __ldcv(pull_pair(c, rank, g) ? c.pstage[g] + idx
                                                                            : c.prs1[rank] + ((size_t)g * c.rs_own + (r - ob)) * h4 + i);
            }
#pragma unroll
            for (int u = 0; u < kU; u++) {
                const long e = e0 + u * stride;
                if (e >= ne) continue;
                const int r = ob + (int)(e / h4), i = (int)(e % h4);
                float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
                for (int g = 0; g < 4; g++)
                    if (g < c.ngpu) {
                        const float4 x = unpack_bf16x4(pv[u][g]);
                        v.x += x.x; v.y += x.y; v.z += x.z; v.w += x.w;
                    }
                const float4 vb = unpack_bf16x4(pack_bf16x4(v));
                float4* rr = r4 + (size_t)r * 4 * h4 + i;
#pragma unroll
                for (int s4 = 0; s4 < 4; s4++) {
                    const float jj = inj[r * 4 + s4];
                    float4 x = rr[s4 * h4];
                    x.x += jj * vb.x; x.y += jj * vb.y; x.z += jj * vb.z; x.w += jj * vb.w;
                    rr[s4 * h4] = x;
                }
            }
        }
    } else
    for (int r = ob + blockIdx.x; r < oe; r += gridDim.x) {
        const float jj[4] = {inj[r * 4], inj[r * 4 + 1], inj[r * 4 + 2], inj[r * 4 + 3]};
        for (int i = threadIdx.x; i < h4; i += blockDim.x) {
            const size_t idx = (size_t)r * h4 + i;
            uint2 pv[4];
#pragma unroll
            for (int g = 0; g < 4; g++)
                if (g < c.ngpu)
                    pv[g] = g == rank ? pack_bf16x4(p4[idx])
                                      : __ldcv(pull_pair(c, rank, g) ? c.pstage[g] + idx
                                                                     : c.prs1[rank] + ((size_t)g * c.rs_own + (r - ob)) * h4 + i);
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
            for (int g = 0; g < 4; g++)
                if (g < c.ngpu) {
                    const float4 x = unpack_bf16x4(pv[g]);
                    v.x += x.x; v.y += x.y; v.z += x.z; v.w += x.w;
                }
            if (!own_rows) {
                const uint2 pk = pack_bf16x4(v);
                sums[idx] = pk;
                for (int g = 0; g < c.ngpu; g++)
                    if (g != rank && !pull_pair(c, g, rank)) c.prs2[g][idx] = pk;
                continue;
            }
            const float4 vb = unpack_bf16x4(pack_bf16x4(v));
            float4* rr = r4 + (size_t)r * 4 * h4 + i;
#pragma unroll
            for (int s4 = 0; s4 < 4; s4++) {
                float4 x = rr[s4 * h4];
                x.x += jj[s4] * vb.x; x.y += jj[s4] * vb.y; x.z += jj[s4] * vb.z; x.w += jj[s4] * vb.w;
                rr[s4 * h4] = x;
            }
        }
    }
    exchange(c, rank, ctr, s2, true, kWdArRowsExchange);
    if (!own_rows) {
        for (int r = blockIdx.x; r < m; r += gridDim.x) {
            int og = 0;
            while (og + 1 < c.ngpu && r >= owner_begin(og + 1)) og++;
            const uint2* const src = (og != rank && pull_pair(c, rank, og)) ? c.prs2[og] : c.prs2[rank];
            const float jj[4] = {inj[r * 4], inj[r * 4 + 1], inj[r * 4 + 2], inj[r * 4 + 3]};
            for (int i = threadIdx.x; i < h4; i += blockDim.x) {
                const size_t idx = (size_t)r * h4 + i;
                const float4 v = unpack_bf16x4(__ldcv(src + idx));
                float4* rr = r4 + (size_t)r * 4 * h4 + i;
#pragma unroll
                for (int s4 = 0; s4 < 4; s4++) {
                    float4 x = rr[s4 * h4];
                    x.x += jj[s4] * v.x; x.y += jj[s4] * v.y; x.z += jj[s4] * v.z; x.w += jj[s4] * v.w;
                    rr[s4 * h4] = x;
                }
            }
        }
    }
    bump_seq(ctr, s2);
}

bool allreduce_add_hc(float* R, const float* inj, const float* partial, int m, int h, const Comm& c, int rank,
                      const CommCounters& ctr, cudaStream_t st, int blocks, bool own_rows) {
    if (!allreduce_hc_ok(c, m, h)) return false;
    if (c.xfer != kXferP2P && c.xcnt[rank]) {
        allreduce_hc_staged(R, inj, partial, m, h, c, rank, st, blocks, own_rows);
        return true;
    }
    bool stg = c.pullm != 0 && c.ngpu <= 4;
    for (int g = 0; g < c.ngpu; g++) stg = stg && c.pstage[g] && c.prs2[g];
    if (stg) {
        static const bool flat = env_int("FLASH_AR_FLAT", 1);  // perf F.3 (0: one row per block in the pull phase)
        allreduce_hc_pull_kernel<<<ar_grid_cap(std::min(m, blocks), (const void*)allreduce_hc_pull_kernel, st), 512, 0, st>>>(R, partial, m, h, c, rank, ctr, inj, own_rows, flat);
        return true;
    }
    const int nb = ar_grid_cap(std::min(m, blocks), (const void*)allreduce_rs_rows_kernel<false, -1, true>, st);
    static const int w16 = env_int("FLASH_AR_W16", 0) ? 16 : 0;  // 16-byte P2P stores in phase 1 (and the sums)
    allreduce_rs_rows_kernel<false, -1, true><<<nb, 512, 0, st>>>(R, partial, m, h, c, rank, ctr, nullptr, 0.f, nullptr, 0,
                                                                  true, false, false, w16, inj, own_rows);
    return true;
}
// GLM owner mode only (src/glm). Review r20-L3: QE_AR_RS_ROWS=0 turns it off like the other row reduce-scatters, and the
// fault hook (QE_FAULT_SKIP_AR_RANK) skips it like allreduce_add
bool rs_own_ok(const Comm& c, int m, int h) {
    static const bool rs = env_set("QE_AR_RS_ROWS") ? env_int("QE_AR_RS_ROWS", true) != 0 : true;
    return rs && c.p2p && c.ngpu > 1 && m >= 3 * c.ngpu && m <= c.rs_rows && h == c.ll_hidden && (h / 4) % kCommBlocks == 0 &&
           c.prs1[0] != nullptr &&
           c.pflags[0] != nullptr && m * h <= c.max_elems;
}
void allreduce_rs_own(float* out, const float* partial, int m, int h, const Comm& c, int rank, const CommCounters& ctr,
                      cudaStream_t st, bool overlapped) {
    CHECK(rs_own_ok(c, m, h) && (h / 4) % kCommBlocks == 0, "allreduce_rs_own %dx%d", m, h);
    if (qe_fault_skip(rank, "ar")) return;  // test only (QE_FAULT_SKIP_AR_RANK): this rank skips the collective
    const int nb = ar_grid_cap(std::min(m, overlapped ? env_int("QE_AR_OV_BLOCKS", 4) : 64), (const void*)rs_own_kernel, st);
    rs_own_kernel<<<nb, 512, 0, st>>>(out, partial, m, h, c, rank, ctr);
}

bool allreduce_hc_ok(const Comm& c, int m, int h) {
    // (no peer access: only the host-staged variant, which needs no peer flags)
    const bool hs = !c.p2p && c.xfer == kXferHost && c.xcnt[0] != nullptr;
    return (c.p2p || hs) && c.ngpu > 1 && m >= 3 * c.ngpu && m > kMaxGemvW4Tokens && m <= c.rs_rows && h == c.ll_hidden &&
           c.prs1[0] != nullptr && (hs || c.pflags[0] != nullptr) && m * h <= c.max_elems;
}

