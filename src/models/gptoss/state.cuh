// gpt-oss engine: rank threads and per-card state. Lines 288-682 of src/gptoss/gptoss.cu before the split.
// Holds: Pool, Barrier (one thread per rank), LayerW, Rank, RouteLay / route_lay, Impl, yarn.
// A piece of engine.cu, included there inside namespace gptoss after moe_prefill.cuh; not a standalone header.
// ---------------------------------------------------------------- threads
struct Pool {   // one thread per rank; idle workers spin briefly, then sleep-poll (first step after an idle gap: <= 200 us late)
    int n = 0;
    std::vector<std::thread> th;
    std::function<void(int)> fn;
    std::atomic<uint64_t> gen{0};
    std::atomic<int> done{0};
    std::atomic<bool> stop{false};
    std::atomic<bool>* dead = nullptr;   // raised on the first error: barriers stop waiting
    std::mutex mu;
    std::string err;
    void start(int n_, const std::function<void(int)>& init) {
        n = n_;
        for (int r = 0; r < n; r++)
            th.emplace_back([this, r, init] {
                bool ok = true;
                try {
                    init(r);
                } catch (const std::exception& e) {
                    note(e.what());
                    ok = false;
                }
                uint64_t seen = 0;
                for (;;) {
                    long spins = 0;
                    while (gen.load(std::memory_order_acquire) == seen) {
                        if (++spins < 2000000)
                            cpu_relax();
                        else
                            std::this_thread::sleep_for(std::chrono::microseconds(200));
                    }
                    seen = gen.load(std::memory_order_acquire);
                    if (stop.load()) return;
                    try {
                        if (ok) fn(r);
                    } catch (const std::exception& e) {
                        note(e.what());
                    }
                    done.fetch_add(1, std::memory_order_release);
                }
            });
    }
    void note(const char* what) {
        std::lock_guard<std::mutex> g(mu);
        if (err.empty()) err = what;
        if (dead) dead->store(true);
    }
    // [gptoss-rel1-graph] forget a failed run() whose work touched no device state (a failed graph capture): the next
    // run() starts clean; the caller resets the barrier's dead flag
    void clear_error() {
        std::lock_guard<std::mutex> g(mu);
        err.clear();
    }
    void run(const std::function<void(int)>& f) {
        fn = f;
        done.store(0, std::memory_order_release);
        gen.fetch_add(1, std::memory_order_release);
        while (done.load(std::memory_order_acquire) < n) cpu_relax();
        std::lock_guard<std::mutex> g(mu);
        if (!err.empty()) throw std::runtime_error(err);
    }
    void shutdown() {
        if (th.empty()) return;
        stop.store(true);
        gen.fetch_add(1);
        for (auto& t : th) t.join();
        th.clear();
    }
    ~Pool() { shutdown(); }
};
struct Barrier {
    int n = 1;
    std::atomic<int> cnt{0};
    std::atomic<uint64_t> gen{0};
    std::atomic<bool> dead{false};
    // poll: called now and then while waiting (the prefill pass asks its own streams for a device-side error there: a
    // card that only waits makes no CUDA call and would never notice its own fault, review r4 L3); it may throw
    template <class F>
    void wait(F&& poll) {
        const uint64_t g = gen.load(std::memory_order_acquire);
        if (cnt.fetch_add(1, std::memory_order_acq_rel) + 1 == n) {
            cnt.store(0, std::memory_order_release);
            gen.fetch_add(1, std::memory_order_release);
        } else
            for (unsigned spins = 1; gen.load(std::memory_order_acquire) == g; spins++) {
                if (dead.load(std::memory_order_relaxed)) throw std::runtime_error("gptoss: another card failed during a prefill pass");
                if ((spins & 0xffffu) == 0) poll();
                cpu_relax();
            }
    }
    void wait() {
        wait([] {});
    }
};

// ---------------------------------------------------------------- per-card state
struct LayerW {
    D12 qkv12{}, wo12{};   // 12-bit copies of wqkv and wo (GPTOSS_DENSE=12)
    bf16 *wqkv = nullptr, *bqkv = nullptr, *wo = nullptr, *bo = nullptr, *n1 = nullptr, *n2 = nullptr;
    bf16 *wr = nullptr, *br = nullptr, *bgu = nullptr, *bdn = nullptr;
    float* sinks = nullptr;
    uint8_t *guc = nullptr, *dnc = nullptr;   // expert row records (codes + scales), mx_rs(90) / mx_rs(KB) bytes per row
};

constexpr int MAXLN = 4;   // lanes of a prefill chunk, at most
struct Rank {
    int rank = 0, dev = 0;
    cudaStream_t st = nullptr, st2 = nullptr;   // compute; prefill collectives
    cudaEvent_t evH[MAXLN] = {};   // [gptoss-rel2-hostpf] no peer access: the lane's partial is staged in pinned host memory
    float* hstage = nullptr;       // pinned host rows of this rank [lane][lane_cap][H] fp32: the peers' rows of its partial, then its own rows' sums / normed rows
    cudaEvent_t evP[MAXLN] = {}, evS[MAXLN] = {}, evD[MAXLN] = {};   // per lane: partial ready, own rows summed (row-owner form: and normed), normed rows of all owners ready
    int *rt = nullptr, *roff = nullptr;                  // route records of the two lanes (device routing), expert offsets
    unsigned *rsig = nullptr, *rsig_host = nullptr;      // signature of the pass' routing (compared between the cards)
    cublasHandle_t blas = nullptr;
    int kv0 = 0, kvn = 0, nq = 0, nrows = 0, ncol = 0, jb0 = 0, KB = 0, NR = 0, v0 = 0, vn = 0;
    LayerW L[NL];
    bf16 *nf = nullptr, *lm = nullptr;
    float* invf = nullptr;
    // sequence state
    bf16 *Kf = nullptr, *Vf = nullptr, *Kr = nullptr, *Vr = nullptr;
    // 8-bit store of the full layers (cfg.kv8 == 1, instead of Kf / Vf): [layer][max_ctx + KV8_PAD rows][kvn][64] int8,
    // scales [layer][rows][kvn]; Kq / Vq: bf16 staging rows of a decode step (MAXR rows)
    int8_t *K8 = nullptr, *V8 = nullptr;
    uint32_t* S8 = nullptr;
    uint32_t* K4 = nullptr;   // 12-bit K (cfg.kv8 == 3): nibble plane [layer][rows][kvn][8 words]
    bf16 *Kq = nullptr, *Vq = nullptr;
    int* pos = nullptr;
    unsigned* step = nullptr;
    ArBuf ar{};
    ArAux aux{};
    // two-stage head (plan D5)
    uint8_t* s8 = nullptr;
    float *s8base = nullptr, *lmlo = nullptr, *lmhi = nullptr, *lomax = nullptr, *thr = nullptr, *lbv = nullptr;
    int* lbi = nullptr;
    float* xmax = nullptr;
    ThrBuf tb{};
    Jobs jobs{};
    int *ord = nullptr, *ident = nullptr;
    // work rows (decode uses row 0)
    float *SUM = nullptr, *rinv = nullptr;
    float *Hs = nullptr, *part = nullptr, *PP[3] = {}, *q = nullptr, *apart = nullptr, *rlog = nullptr, *rw = nullptr;
    float *logits = nullptr, *res = nullptr;
    bf16* act = nullptr;
    bf16 *XN = nullptr, *AO = nullptr;
    int* ids = nullptr;
    // prefill scratch
    float *Y = nullptr, *Qf = nullptr, *S = nullptr, *Kg = nullptr, *Vg = nullptr, *Qg = nullptr, *Og = nullptr;
    float *GU = nullptr, *O = nullptr, *pw = nullptr;
    int *pexp = nullptr, *pinv = nullptr, *punits = nullptr;
    bf16 *G = nullptr, *A = nullptr, *Wd = nullptr, *Dd = nullptr, *Ksc = nullptr, *Vsc = nullptr;
    int* prow = nullptr;
    // pinned host
    float *h_host = nullptr, *res_host = nullptr;
    int* pos_host = nullptr;
    cudaGraphExec_t gexec[ASC * (MAXR + 1)] = {};   // decode step graph per (split class, row count)
    // [srv-gptoss-capi] sampled decode head (kernels/sample_head.cuh): per-row params, block results, row results, row 0's
    // logits on the host (filtered sampling of a one-row step)
    SampParam *sp = nullptr, *sp_host = nullptr;
    float* pen = nullptr;   // [gptoss-rel2-penalty] [slots][vn] penalty of each token for the slot's reply
    float *sblk = nullptr, *sout = nullptr, *sout_host = nullptr, *slog_host = nullptr;
    cudaGraphExec_t gexec_s[ASC * (MAXR + 1)] = {};   // the sampled step per (split class, row count)
    struct DfRank* df = nullptr;              // [gptoss-r15-dflash] drafter state of this card (drafter_dflash.cuh)
    cudaGraphExec_t gexec_g[ASC * (MAXR + 1)] = {};   // [gptoss-r15-samp2] the sampled step with the certified two-stage head
    unsigned char* stage = nullptr;           // [srv-gptoss-capi] pinned staging of rows_save / rows_load (allocated on first use)
    size_t stage_n = 0;                       // [gptoss-rel3-pin] its bytes (32 MiB, else 4 MiB); 0 with stage_off
    bool stage_off = false;                   // no pinned staging could be had: pageable copies (slower, same bytes)
    bool stage_said = false;                  // the pageable fallback was logged (and not yet left)
    int stage_tries = 0;                      // copies since the last failed try (another try after 256)
    std::map<std::string, size_t> bytes;
    std::vector<void*> dptr, hptr;   // every device / pinned host allocation of this card (freed by ~Impl)
    template <class T>
    T* halloc(size_t bytes_, unsigned flags = cudaHostAllocDefault) {
        void* p = nullptr;
        GCHECK(pin_try(&p, bytes_, flags, 0), "card %d: pinned host memory (%.2f MB) could not be allocated: free host RAM", dev, bytes_ / 1e6);
        hptr.push_back(p);
        return (T*)p;
    }
    size_t free_before = 0, free_mid = 0, free_after = 0, total = 0;

    template <class T>
    T* alloc(size_t n, const char* cat, bool zero = false) {
        T* p = nullptr;
        const size_t b = std::max<size_t>(n * sizeof(T), 16);
        const cudaError_t e = cudaMalloc(&p, b);
        if (e != cudaSuccess) {
            cudaGetLastError();
            fail(__FILE__, __LINE__, "card %d: cannot allocate %.1f MiB of %s (%s)", dev, b / 1048576.0, cat, cudaGetErrorString(e));
        }
        dptr.push_back(p);
        if (zero) CU(cudaMemset(p, 0, b));
        bytes[cat] += b;
        return p;
    }
    template <class T>
    T* up(const void* src, size_t n, const char* cat) {
        T* p = alloc<T>(n, cat);
        CU(cudaMemcpy(p, src, n * sizeof(T), cudaMemcpyHostToDevice));
        return p;
    }
};

// route record of a lane with T rows (k_route_plan): offsets in ints, class bases and grid bounds of the unit lists.
// A 64-token unit holds >= 33 rows; a remainder class has at most one unit per expert.
// Plan 5 (round 14): class 4 = units of 65..128 rows (the experts' full 128-row units and remainders above 64), class 0
// = a remainder of 33..64 rows; then every class but 4 has at most one unit per expert.
struct RouteLay {
    int row, w, exp, inv, units, ub[5], bound[5], ints;
};
static RouteLay route_lay(int T, int plan) {
    const int n4 = 4 * T;
    RouteLay y;
    y.row = 16;
    y.w = y.row + n4;
    y.exp = y.w + n4;
    y.inv = y.exp + n4;
    y.units = y.inv + n4;
    y.bound[0] = plan == 5 ? std::min(NE, n4 / 33 + 1) : n4 / 33 + 1;
    y.bound[1] = std::min(NE, n4 / 17 + 1);
    y.bound[2] = std::min(NE, n4 / 9 + 1);
    y.bound[3] = std::min(NE, n4);
    y.bound[4] = plan == 5 ? n4 / 65 + 1 : 0;
    y.ub[0] = 0;
    for (int c = 1; c < 5; c++) y.ub[c] = y.ub[c - 1] + y.bound[c - 1];
    y.ints = y.units + 3 * (y.ub[4] + y.bound[4]);
    return y;
}
static size_t route_ints(size_t T) { return (size_t)std::max(route_lay((int)T, 4).ints, route_lay((int)T, 5).ints); }

struct Impl {
    Config cfg;
    Plan plan;
    Files files;
    std::vector<Rank> R;
    Pool pool;
    Barrier bar;
    int ngpu = 0, pos = 0;
    double load_s = 0;
    Dump dump;
    const uint16_t* embed = nullptr;
    float att = 1.f;
    float invf[32];
    // prefill routing shared by rank 0 (pinned, portable)
    int* sh_ids = nullptr;
    float* sh_rw = nullptr;
    int* sh_rows = nullptr;
    float* sh_w = nullptr;
    float* sh_h = nullptr;   // [chunk][H] embedding rows of the chunk
    int sh_off[NE + 1] = {};
    int *sh_exp = nullptr, *sh_inv = nullptr, *sh_units = nullptr;   // fused path: expert per sorted row, sorted index of (t, k), units
    int sh_nunits[MAXLN] = {}, sh_ncls[MAXLN][4] = {};
    bool p2p = true;
    void* ar_host = nullptr;   // host all-reduce words (no peer access)
    size_t ar_host_nb = 0;
    long ar_launches = 0, ar_clears = 0;
    // [gptoss-rel2-tagwrap] before every launch that advances the step counter (a decode step, a drafter pass): see
    // Config::ar_clear. All cards are idle here (the launches are synchronous), and every card's words are zero
    // before any card launches again: a peer's store never meets a later clear. A zero tag is no step's tag
    // (collective + 1 is 1 .. 2 NL + drafter layers < 256, the threshold's tag is odd). One call = one k_begin launch.
    void ar_epoch() {
        static_assert(2 * NL + 2 * DF_L + 2 < 256, "a collective's index + 1 fits the tag's low byte");
        if (++ar_launches < cfg.ar_clear) return;
        ar_launches = 0;
        ar_clears++;
        pool.run([this](int g) {
            Rank& r = R[g];
            if (p2p) {
                CU(cudaMemsetAsync(r.ar.rd, 0, (size_t)AR_SLOTS * ngpu * MAXR * ARW * sizeof(uint4), r.st));
                if (r.tb.rd) CU(cudaMemsetAsync(r.tb.rd, 0, (size_t)4 * MAXR * sizeof(uint2), r.st));
            }
            CU(cudaMemsetAsync(r.aux.ss, 0, 8 * sizeof(uint2), r.st));
            CU(cudaMemsetAsync(r.aux.ready, 0, 8 * sizeof(uint2), r.st));
            CU(cudaMemsetAsync(r.aux.lg, 0, NE * sizeof(uint2), r.st));
            CU(cudaStreamSynchronize(r.st));
        });
        if (!p2p && ar_host) memset(ar_host, 0, ar_host_nb);
    }
    bool graph_ready[ASC * (MAXR + 1)] = {};
    // [srv-gptoss-capi] the bound sequence (Engine::bind: slot, first full-layer row, row limit) and the sampled head:
    // set_sampling for one-row decode steps (samp / spv), srows = the next step_rows runs the sampled head with srow[]
    int b_slot = 0, b_base = 0, lim = 0;
    long long df_tw = 0, df_last = 0;   // [gptoss-r15-dflash] rows written to the tap ring by all steps; first row of the last step
    int df_last_n = 0;
    int df_rs[MAXR] = {}, df_rp[MAXR] = {};   // slot and position of each row of the last step
    void df_clear(int slot, int a, int b);     // (review M3) store rows of the positions [a, b) that sit in the ring: zeroed
    void df_tap(Rank& r, int L, int R);
    static int df_tapi(int L) {
        for (int i = 0; i < DF_NTAP; i++)
            if (DF_TAP_LAYER[i] == L) return i;
        return -1;
    }
    // the prefill's own tap path: row-owner collective on lanes, no dump (a pass with a dump leaves the context to the caller)
    bool df_pf_live() const { return dfh && lanes_on() && cfg.pf_owner && !dump.layers && !dump.hfinal && R[0].df && R[0].df->ptap; }
    bool samp = false, srows = false, graph_s_ready[ASC * (MAXR + 1)] = {}, graph_g_ready[ASC * (MAXR + 1)] = {};
    SampParam spv{}, srow[MAXR] = {};

    void load_rank(Rank& r);
    // [gptoss-r15-dflash] (drafter_dflash.cuh)
    Files dfiles;
    struct DfHost* dfh = nullptr;
    void df_load(Rank& r);
    void df_free(Rank& r);
    void df_launch(Rank& r, int slot, bool host_taps, int ntg);
    void df_pass(int slot, int na, bool host_taps, int B, int bpos, int token, int* out);
    void df_flush(int slot, int B, int token, int* out);
    void alloc_ctx(Rank& r);
    size_t smax = 0;            // prefill score scratch, floats
    int pf_rows = 0;            // sgemm prefill attention: rows of one prefilled sequence its scratch is sized for (review r11 P6)
    std::atomic<bool> broken{false};   // an error left the cards in an unknown state: every later call fails
    long long steps = 0, graph_fails = 0;                 // [gptoss-rel1-graph] decode steps; failed captures
    long long graph_retry[3][MAXR + 1] = {};             // step from which a failed capture is tried again (head mode x rows)
    bool soft_rows = false;            // [gptoss-rel1-rowfault] step_rows: a non-finite row gets -1 instead of throwing
    std::vector<void*> shost;
    ~Impl();
    // smode: 0 greedy head, 1 sampled with the full head, 2 sampled with the certified two-stage head ([gptoss-r15-samp2])
    void launch_step(Rank& r, bool dumping, int R, int smode = 0, int nsg = NSPLIT);
    void prefill_chunk(Rank& r, int pos0, int T, bool last, int call_pos0);
    // ---- lanes of a prefill chunk (round 14). lane_cap = the most rows one lane can hold: the scratch of one compute
    // step is sized by it, the row-indexed buffers by the chunk. One lane under 512 rows, then as few lanes as fit
    // (two up to 2 * lane_cap rows; a chunk of <= 4,096 rows keeps the two-lane split of rounds 3-13).
    int lane_cap = 0;        // rows
    size_t rt_stride = 0;    // ints of one lane's route record
    size_t pp_lane = 0;      // rows of a lane's region in the peers' partial buffers PP (its own rows only)
    bool lanes_on() const { return cfg.pf_lanes && cfg.pf_rs && cfg.pf_fused && (p2p || cfg.pf_hostlanes); }
    int nlanes(int Tc) const {
        if (!lanes_on() || Tc < 512) return 1;
        if (cfg.pf_nlanes > 0) return std::min(cfg.pf_nlanes, MAXLN);
        return std::max(2, (Tc + lane_cap - 1) / lane_cap);
    }
    void ar_lane(Rank& r, const struct Lane& ln, const bf16* nw, int tap = -1);
    void df_prefill_ctx(Rank& r, const struct Lane* lanes, int nl, int pos0c, int Tc);   // [gptoss-r15-dflash]
    void df_prefill_plan(Rank& r, const struct Lane* lanes, int nl, int pos0c, int Tc);
    void ar_rows(Rank& r, int T, const bf16* nw);
    // wait for a stream inside a prefill pass without blocking in the driver: with events a card's streams depend on
    // the other cards' streams, so a card must leave when a peer failed (review pf3 L2) instead of waiting for work
    // that may never complete
    void meet(Rank& r) {
        bar.wait([&] {
            for (cudaStream_t s : {r.st, r.st2}) {
                const cudaError_t e = cudaStreamQuery(s);
                if (e != cudaSuccess && e != cudaErrorNotReady) CU(e);
            }
        });
    }
    void drain(cudaStream_t s) {
        for (long spins = 0;; spins++) {
            const cudaError_t e = cudaStreamQuery(s);
            if (e == cudaSuccess) return;
            if (e != cudaErrorNotReady) CU(e);
            if (bar.dead.load(std::memory_order_relaxed)) throw std::runtime_error("gptoss: another card failed during a prefill pass");
            if (spins < 4000000)
                cpu_relax();
            else
                std::this_thread::sleep_for(std::chrono::microseconds(100));
        }
    }
    void embed_row(int tok, float* out) const {
        const uint16_t* e = embed + (size_t)tok * H;
        for (int i = 0; i < H; i++) {
            const uint32_t u = (uint32_t)e[i] << 16;
            memcpy(out + i, &u, 4);
        }
    }
    int merge_res(int row = 0) {
        if (bar.dead.load()) broken.store(true);
        float bv = 0;
        int bi = -1;
        for (int g = 0; g < ngpu; g++) {
            const float v = R[g].res_host[2 * row];
            int i;
            memcpy(&i, R[g].res_host + 2 * row + 1, 4);
            if (bi < 0 || v > bv || (v == bv && i < bi)) {
                bv = v;
                bi = i;
            }
        }
        GCHECK(bi >= 0 && bi < VOCAB && std::isfinite(bv) && bv > -1e37f, "the logits are not finite (row %d)", row);
        return bi;
    }
};

static void yarn(float* invf, float* att) {
    const double base = 150000.0, factor = 32.0, orig = 4096.0, dim = HD;
    auto corr = [&](double nrot) { return dim * std::log(orig / (nrot * 2 * M_PI)) / (2 * std::log(base)); };
    const float low = (float)std::max(corr(32.0), 0.0), high = (float)std::min(corr(1.0), dim - 1);
    for (int i = 0; i < HD / 2; i++) {
        const float pf = powf((float)base, (float)(2 * i) / (float)dim);
        const float extra = 1.f / pf, inter = 1.f / ((float)factor * pf);
        const float ramp = std::min(std::max(((float)i - low) / (high - low), 0.f), 1.f);
        const float ef = 1.f - ramp;
        invf[i] = inter * (1.f - ef) + extra * ef;
    }
    *att = (float)(0.1 * std::log(factor) + 1.0);
}

// 12-bit repack of a bf16 matrix [N][K] (layout: kernels/format_d12.cuh D12; tools/gptoss/gptoss_dense12.py checks it)
