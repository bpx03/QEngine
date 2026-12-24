// Prompts on one card: routed experts that lie in host RAM and that few rows of a block use are computed by the processor (moe_lane.h: the same bits as k_pf_exp1, k_pf_level and k_pf_exp2
// store), chosen by moe_lane_pick.h. Piece of engine.cu, behind prefill.cuh; members of Engine::Impl::Prefill. Fast mode only (the original mode's experts run whole, in bf16).
// The calls, all on the host thread that issues the chunk, for a block with routed experts:
//   lane_rows(T)                     rows that the lane may add to a piece's output in a chunk of T tokens (0: the lane is off for it): the caller gives the output so many rows more
//   lane_record(r, k, T, ...)        right behind k_pf_plan: the block's routing and inputs go to pinned host memory on the card's stream, an event behind them
//   lane_block(r, k, b, ...)         behind stage_before, in front of the experts' launches. THE HOST WAITS HERE for the record (one wait a block with experts: the price of the lane),
//                                    picks, lets the lane compute and takes back what it could not (LanePick::back). Then, on the card's stream: the lane's results as rows N .. of
//                                    each piece's output, the entries' places (inv) with the lane's entries pointing at those rows (k_pf_sum10 reads through inv: no kernel of its own),
//                                    and the layer's table with PF_LANE in both words of a taken expert: its units return at their head (k_pf_exp1, k_pf_exp2)
//   lane_after(r, k, b)              behind the experts' launches: the layer's table as the map has it
// Why nothing can read a half-made state: every copy is on the card's stream between the launches it belongs to; the host changes its arrays only behind the wait for the NEXT block's record,
// which the card reaches behind all of this block's copies. The map (Impl::xm) is read, never changed. The placer is paused for the chunk (Still, prefill.cuh).
// With the staging on (M5_STAGE) the lane takes only chunks below its least size (the staging brings by heat what the lane would take by the block's routing).
#ifdef M5_XTAB_ON
struct LaneDev {
    Engine::Impl& e;
    int most, below, cap = 0, lnx = 0;                    // rows of an expert in a block up to which the lane takes it; chunks below so many tokens; tokens and lane rows that the arrays hold
    int *ids = nullptr, *inv = nullptr; float *ew = nullptr, *ls = nullptr; int8_t* x8 = nullptr;   // pinned: the record
    uint16_t* out = nullptr; unsigned short* img = nullptr;                                          // pinned: results [piece][lane row][LAT], two table images of a layer
    cudaEvent_t ev{};
    std::vector<std::vector<unsigned char>> lo1, lo2;     // [layer]: the card's row scales [piece][expert][EXR] and [piece][expert][LAT], fetched at the layer's first lane block
    LanePick pk;
    std::vector<lane::Job> jobs; std::vector<lane::Row> rows; std::vector<unsigned char> flag, any;
    long long blocks = 0, entries = 0, taken = 0, experts = 0, back = 0;
    double ms_rec = 0;                                    // of `ms`: the wait for the block's record (the card's own work in front of it); the rest is the lane
    int cutr = 0, parts = 4;                              // a job of at least cutr rows is cut into `parts` parts at slab borders (0: jobs are never cut)
    double ms = 0;
    explicit LaneDev(Engine::Impl& x) : e(x) {
        most = std::clamp(env_int("M5_LANE_ROWS", LANE_ROWS), 1, 256);      // prompts on one card: an expert in host RAM that at most so many rows of a block use is computed by the processor (32)
        below = env_int("M5_LANE_BELOW", stage_wanted() ? env_int("M5_STAGE_MIN", STAGE_MIN) : 1 << 30);   // prompts on one card: the processor lane takes chunks below so many tokens (with M5_STAGE: below M5_STAGE_MIN; else every chunk)
        cutr = env_int("M5_LANE_CUT", 0);                 // prompts on one card, processor lane: an expert with at least so many rows in a block is computed in parts by several workers (0: never)
        parts = std::clamp(env_int("M5_LANE_PARTS", 4), 1, 16);   // the parts of such an expert (4)
        e.c[0].use();
        CU(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming));
        CU(cudaHostAlloc((void**)&img, (size_t)2 * NEXP * 2 * sizeof(unsigned short), cudaHostAllocPortable));
        lo1.resize(e.xlayers), lo2.resize(e.xlayers);
        e.lane_pool();
        fprintf(stderr, "mistral5: prompts: routed experts in host RAM that at most %d rows of a block use are computed by the processor (%s; M5_LANE=0: off, M5_LANE_ROWS, M5_LANE_WORKERS)\n", most, lane::form_name(e.xlane->form()));
    }
    ~LaneDev() {
        if (blocks) fprintf(stderr, "mistral5: prompts: the processor lane took %lld of %lld uses of routed experts in %lld blocks (%lld experts; %lld given back to the card), %.1f ms of the host's waits in all: %.1f for the blocks' records, %.1f for the lane\n",
                            taken, entries, blocks, experts, back, ms, ms_rec, ms - ms_rec);
        if (e.dead) return;
        cudaEventDestroy(ev);
        release();
        cudaFreeHost(img);
    }
    void release() { for (void* q : {(void*)ids, (void*)inv, (void*)ew, (void*)ls, (void*)x8, (void*)out}) if (q) cudaFreeHost(q); ids = inv = nullptr, ew = ls = nullptr, x8 = nullptr, out = nullptr; }
    int rows_of(int T) const { return T < below ? std::min(T * (int)TOPK, (int)NEXP * most) : 0; }
    void room(Card& k, int T) {                           // arrays for a chunk of T tokens; a larger one: behind everything that reads the old ones
        if (T <= cap) return;
        CU(cudaStreamSynchronize(k.s));
        release();
        cap = std::max(T, std::min(e.cfg.chunk > 0 ? e.cfg.chunk : T, below - 1)), lnx = std::min(cap * (int)TOPK, (int)NEXP * most);
        const size_t N = (size_t)cap * TOPK;
        CU(cudaHostAlloc((void**)&ids, N * 4, cudaHostAllocPortable)); CU(cudaHostAlloc((void**)&inv, N * 4, cudaHostAllocPortable)); CU(cudaHostAlloc((void**)&ew, N * 4, cudaHostAllocPortable));
        CU(cudaHostAlloc((void**)&ls, (size_t)cap * 4, cudaHostAllocPortable)); CU(cudaHostAlloc((void**)&x8, (size_t)cap * LAT, cudaHostAllocPortable));
        CU(cudaHostAlloc((void**)&out, (size_t)EXH * lnx * LAT * 2, cudaHostAllocPortable));
    }
};
// One pool of workers for the prompts' lane and the steps' (moe_placer.cuh)
void Engine::Impl::lane_pool() {
    if (xlane) return;
    lane::Cfg c;
    const int cores = lane_cpus();                        // (what this process may use: state.cuh)
    c.workers = std::clamp(env_int("M5_LANE_WORKERS", 32), 0, std::max(cores - 4, 0));   // threads of the processor lane (32, measured best on 24 cores: 604 tokens 568 / 367 / 300 ms with 8 / 20 / 32; at most the cores less 4; 0: the thread that issues the prompt computes alone)
    c.spins = env_int("M5_LANE_SPINS", 200000);   // empty looks of a lane's worker at its queue before it sleeps (200000: awake across the blocks of a chunk, asleep between prompts)
    xlane = std::make_shared<lane::Lane>(c);
    fprintf(stderr, "mistral5: the processor lane: %d workers, %s\n", c.workers, lane::form_name(xlane->form()));
}
static LaneDev& lane_dev(Engine::Impl& e, std::shared_ptr<void>& keep) {
    if (!keep) keep = std::shared_ptr<void>(new LaneDev(e), [](void* q) { delete (LaneDev*)q; });
    return *(LaneDev*)keep.get();
}
int Engine::Impl::Prefill::lane_rows(int T, bool most) {   // most: the largest number for any chunk of up to T tokens (the scratch's size)
    if (lane_wanted() && e.xhost[0] && !e.cfg.exp8) {     // the original mode's experts of a prompt run whole in bf16: nothing for the processor's INT8 form
        static bool told = false;
        if (!told) told = true, fprintf(stderr, "mistral5: prompts: the processor lane is off in the original mode (it computes the fast mode's INT8 experts only)\n");
    }
    if (!lane_wanted() || !e.xhost[0] || !e.cfg.exp8) return 0;
    LaneDev& d = lane_dev(e, lnd);
    return d.rows_of(most ? std::min(T, d.below - 1) : T);
}
void Engine::Impl::Prefill::lane_record(int r, Card& k, int T, const int* d_ids, const float* d_ew, const int* d_inv, const float* d_ls, const char* d_x8) {
    LaneDev& d = lane_dev(e, lnd);
    const size_t N = (size_t)T * TOPK;
    d.room(k, T);
    CU(cudaMemcpyAsync(d.ids, d_ids, N * 4, cudaMemcpyDeviceToHost, k.s)); CU(cudaMemcpyAsync(d.ew, d_ew, N * 4, cudaMemcpyDeviceToHost, k.s)); CU(cudaMemcpyAsync(d.inv, d_inv, N * 4, cudaMemcpyDeviceToHost, k.s));
    CU(cudaMemcpyAsync(d.ls, d_ls, (size_t)T * 4, cudaMemcpyDeviceToHost, k.s)); CU(cudaMemcpyAsync(d.x8, d_x8, (size_t)T * LAT, cudaMemcpyDeviceToHost, k.s));
    CU(cudaEventRecord(d.ev, k.s));
}
// d_inv: the card's places of the entries; d_o2: the output of the first piece, `ps` values from a piece to the next, N rows of the card's and LN of the lane's each. Returns the experts taken
int Engine::Impl::Prefill::lane_block(int r, Card& k, int b, const Layer& L, int T, int LN, int* d_inv, bf16* d_o2, u64 ps) {
    LaneDev& d = lane_dev(e, lnd);
    const int N = T * TOPK, l = (int)((L.xt - e.xtab[r]) / (NEXP * 2));
    const auto t0 = std::chrono::steady_clock::now();
    CU(cudaEventSynchronize(d.ev));
    d.ms_rec += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (d.lo1[l].empty()) {                               // (the stream is idle behind the record: a plain copy)
        d.lo1[l].resize((size_t)EXH * NEXP * EXR), d.lo2[l].resize((size_t)EXH * NEXP * LAT);
        CU(cudaMemcpy(d.lo1[l].data(), L.lo1, d.lo1[l].size(), cudaMemcpyDeviceToHost)); CU(cudaMemcpy(d.lo2[l].data(), L.lo2, d.lo2[l].size(), cudaMemcpyDeviceToHost));
    }
    d.pk.pick(e.xm, l, NEXP, d.ids, N, d.most);
    d.blocks++, d.entries += N;
    const int n = (int)d.pk.rows.size();
    MCHECK(n <= LN && n <= d.lnx, "the processor lane: %d rows for %d places", n, std::min(LN, d.lnx));
    if (!n) { d.ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(); return 0; }
    d.rows.resize((size_t)EXH * n), d.flag.assign((size_t)EXH * n, 0), d.any.assign(n, 0), d.jobs.clear();
    const unsigned char* base = (const unsigned char*)e.xpr[r].base;
    const u64 pb = e.xpb[r];
    std::vector<int> ord(d.pk.take.size());               // the experts with the most rows first: the workers take jobs in the list's order, and a long job at the end would be the block's tail
    for (size_t i = 0; i < ord.size(); i++) ord[i] = (int)i;
    std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) { return d.pk.take[a].n > d.pk.take[b].n; });
    for (int h = 0; h < EXH; h++) for (int oi : ord) {
        const LanePick::Take& t = d.pk.take[oi];
        for (int j = 0; j < t.n; j++) {
            const int i = d.pk.rows[t.first + j], at = h * n + t.first + j;
            d.rows[at] = {d.x8 + (size_t)(i / TOPK) * LAT, d.ls[i / TOPK] * .0625f, d.ew[i], d.out + ((size_t)h * d.lnx + t.first + j) * LAT, &d.flag[at]};
        }
        const int x = xhalf(l, t.expert, 0, NEXP);
        lane::Job jb{};
        jb.layer = l, jb.expert = t.expert, jb.share = h;
        jb.w1 = base + (u64)e.xm.home[x] * pb + (u64)h * lane::W1_BYTES, jb.w2 = base + (u64)e.xm.home[x + 1] * pb + (u64)h * lane::NB2 * lane::W2_PIECE, jb.w2_step = (size_t)EXH * lane::NB2 * lane::W2_PIECE;
        jb.lo1 = d.lo1[l].data() + ((size_t)h * NEXP + t.expert) * EXR, jb.lo2 = d.lo2[l].data() + ((size_t)h * NEXP + t.expert) * LAT;
        jb.rows = &d.rows[(size_t)h * n + t.first], jb.n = t.n;
        if (d.cutr && t.n >= d.cutr) jb.cut1 = jb.cut2 = lane::cuts(d.parts);
        d.jobs.push_back(jb);
    }
    lane::List* li = e.xlane->submit(d.jobs.data(), (int)d.jobs.size());
    e.xlane->wait(li);
    e.xlane->release(li);
    for (int h = 0; h < EXH; h++) for (int j = 0; j < n; j++) d.any[j] |= d.flag[(size_t)h * n + j];
    d.back += d.pk.back(d.any.data());                    // an expert with an entry that the lane left to the card goes back whole: BEFORE its units are told to return
    d.ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (d.pk.take.empty()) return 0;
    d.taken += d.pk.taken, d.experts += (long long)d.pk.take.size();
    memcpy(d.img, &e.xm.at[(size_t)l * NEXP * 2], (size_t)NEXP * 2 * sizeof(unsigned short));
    for (const LanePick::Take& t : d.pk.take) {
        d.img[2 * t.expert] = d.img[2 * t.expert + 1] = (unsigned short)PF_LANE;
        for (int j = 0; j < t.n; j++) d.inv[d.pk.rows[t.first + j]] = N + t.first + j;
    }
    for (int h = 0; h < EXH; h++) CU(cudaMemcpyAsync(d_o2 + (u64)h * ps + (u64)N * LAT, d.out + (size_t)h * d.lnx * LAT, (size_t)n * LAT * 2, cudaMemcpyHostToDevice, k.s));
    CU(cudaMemcpyAsync(d_inv, d.inv, (size_t)N * 4, cudaMemcpyHostToDevice, k.s));
    CU(cudaMemcpyAsync((void*)L.xt, d.img, (size_t)NEXP * 2 * sizeof(unsigned short), cudaMemcpyHostToDevice, k.s));
    return (int)d.pk.take.size();
}
void Engine::Impl::Prefill::lane_after(int r, Card& k, int b) {
    LaneDev& d = lane_dev(e, lnd);
    const Layer& L = k.L[b];
    const int l = (int)((L.xt - e.xtab[r]) / (NEXP * 2));
    unsigned short* im = d.img + (size_t)NEXP * 2;
    memcpy(im, &e.xm.at[(size_t)l * NEXP * 2], (size_t)NEXP * 2 * sizeof(unsigned short));
    CU(cudaMemcpyAsync((void*)L.xt, im, (size_t)NEXP * 2 * sizeof(unsigned short), cudaMemcpyHostToDevice, k.s));
}
#else
int Engine::Impl::Prefill::lane_rows(int, bool) { return 0; }
void Engine::Impl::Prefill::lane_record(int, Card&, int, const int*, const float*, const int*, const float*, const char*) {}
int Engine::Impl::Prefill::lane_block(int, Card&, int, const Layer&, int, int, int*, bf16*, u64) { return 0; }
void Engine::Impl::Prefill::lane_after(int, Card&, int) {}
#endif
