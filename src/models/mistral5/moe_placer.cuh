// The exchange of routed experts on one card: the engine's part (the policy: moe_swap.h; the map: moe_place.h). Piece of engine.cu, behind load_place.cuh. Only with M5_SWAP=1 for now.
// One host thread, the placer, follows the routing record (xrec, host memory that the router's job writes at the head of its block). For every MoE layer of every step it calls the policy and puts
// what comes back on ONE stream of its own, in order: table words, copies place -> place, the w1 job's place numbers, the ready word; then what belongs behind the layer.
// The card's part (kernels/router.cuh, step_gemv_tc.cuh): the router's job counts the halves of its row that are in no slot (record word 11, with the step's tag above it) and stores the tag into the
// layer's `waits` word; the w1 job polls the layer's `ready` word for that tag before it reads its place numbers. No time-out: a slow placer is a pause, never another text.
// With every half keeping its home (M5_XCOPY = all slots) no place that a job could still read is ever written: a victim's slots are written in front of the ready word of a layer that does not use
// them, while the compute stream stands at that layer's wait. The exclusive form (homes given up) needs the stream tie of moe_swap.h's last rule and is not wired here.
struct Engine::Impl::Placer {
    Impl& e;
    XSwap sw;
    std::thread th;
    std::atomic<bool> quit{false};
    std::mutex step_mu;                                   // held while the layers of one step are served: placer_pause() takes it, so the map is nobody else's in the middle of a step
    std::mutex nap_mu; std::condition_variable nap_cv; std::atomic<unsigned> kick{0};   // no step for a while: it sleeps until placer_wake() (a step is issued) or 20 ms are over
    cudaStream_t s = nullptr;
    int layers = 0;
    FILE* log = nullptr;                                  // M5_SWAP_LOG: for every layer of every step served: int32 n, then n experts (one row: its ten; several rows: the entries of the list)
    bool many = false;                                    // the step in work has several rows: its experts come from xun, its w1 numbers go into the list
    long steps = 0, steps_many = 0, waited = 0, alone = 0;   // steps seen, of them with several rows; layers whose job waited; of them with nothing to do but the ready word
    // ---- the lane of a step (moe_lane_step.h; the words shared with the kernels: moe_lane_words.h). M5_LANE_STEP=1. [lane] Written
    // against the protocol of the card's side (moe_lane_words.h); what it takes from the engine is named here once: e.xlat (one row's latents in host memory, bf16 [layer][LAT]), e.xlatr
    // (the same for steps of several rows, [layer][row][LAT]; null until the card's side stores them: such steps are then left to the card, XW_CARD = 1), e.xew (the rows' ten expert
    // weights, float [layer][row][TOPK]: OPEN, not in the protocol yet), e.c[0].w2p (the sum's input, [row][W2S]), e.xlane, e.xhost[0]
    bool lane = false;
    cudaStream_t s2 = nullptr;                            // the lane's results and the second ready word: never behind the copies of halves (67 us each on their stream)
    cudaEvent_t ev = nullptr;
    lstep::Batch batch; std::vector<lstep::Work> works; lstep::Form form = lstep::SCALAR;
    static constexpr int RES_RING = 8;                    // layers whose results may still wait for their copy
    float* res = nullptr; int res_at = 0;                 // pinned: [RES_RING][MAXU][LAT]
    std::vector<char> arm;                                // [layer]: lstep::GDP or MQA, by the layer's block
    int workers = 8;
    long lane_layers = 0, lane_uses = 0, lane_kept = 0, lane_flagged = 0; double lane_s = 0;
    // Layer i of the step `tag` has lane uses (the card's marks in the rows' records). lane_begin: their parts go to the pool; lane_end: the results into the sum's input and the second
    // ready word. Between the two the placer sends the policy's table words and copies: host calls beside the workers' sums. Every use ends with a flag and its part is copied (NaN if
    // it could not be computed: lane_errors; the reply has to end with an error then), so the card's sum never waits for a word that does not come.
    std::vector<lstep::Use> lu; std::vector<int> lrow, lk; std::vector<uint8_t> lflag;
    lane::List* l1 = nullptr;
    std::atomic<long> lane_errors{0};                     // uses that ended without a result (an input beyond fp16; more rows for the card's activation than a use has room for)
    long lane_asked = 0;                                  // uses whose activations the card gave (a tanh input from 0.6 on: Impl::lane_act)
    double lane_t[6] = {};                                // s: marks to parts on their way | the policy's calls beside | wait for w1's parts | activations, second list | wait for w2's parts | copies and words
    struct ActCtx { Placer* p; int layer; unsigned tag; };
    static void act_card(void* c, const float* sums, float* a, int n) {   // the card's own act2 of n row sums, by the first thread of the layer's waiting sum
        ActCtx& x = *(ActCtx*)c;
        for (int at = 0; at < n; at += 16384) x.p->e.lane_act(x.layer, x.tag, sums + at, a + at, std::min(n - at, 16384), x.p->s2);
    }
    int chunk_n(int c) const { return std::min((int)lu.size() - c * lstep::Batch::MAXU, (int)lstep::Batch::MAXU); }
    void lane_begin(int i, unsigned tag) {
        using namespace lstep;
        const double t0 = now_s();
        const u64 pb = e.xpb[0]; const char* base = e.xpr[0].base;
        lu.clear(), lrow.clear(), lk.clear();
        for (int r = 0; r < (many ? e.cfg.rows : 1); r++) {
            const volatile int* q = rec(tag, i) + r * ISS;
            if ((unsigned)q[TOPK] != tag) continue;       // a row that is not in this step
            const unsigned mask = lwords::rec_mask((unsigned)q[TOPK + 1]);
            const uint16_t* lat = (const uint16_t*)e.xlatr + ((size_t)i * e.cfg.rows + r) * LAT;
            for (int k = 0; k < TOPK; k++) if (mask >> k & 1u) {
                const int x = xhalf(i, q[k], 0, NEXP);
                lu.push_back(Use{(const uint8_t*)base + (u64)e.xm.home[x] * pb, (const uint8_t*)base + (u64)e.xm.home[x + 1] * pb, lat, e.xew[((size_t)i * e.cfg.rows + r) * TOPK + k], arm[i], nullptr, nullptr});
                lrow.push_back(r), lk.push_back(k);
            }
        }
        const int nu = (int)lu.size(), nch = (nu + lstep::Batch::MAXU - 1) / lstep::Batch::MAXU;   // more uses than a batch holds (many rows on a small card): one batch after the other
        lflag.assign(nu, 99);
        for (int j = 0; j < nu; j++) lu[j].part = res + ((size_t)((res_at + j / lstep::Batch::MAXU) % RES_RING) * lstep::Batch::MAXU + j % lstep::Batch::MAXU) * LAT, lu[j].flag = &lflag[j];
        res_at = (res_at + nch) % RES_RING;
        l1 = nu ? e.xlane->submit_calls(lstep::Batch::call1, &batch, batch.begin(lu.data(), chunk_n(0), workers, form), true) : nullptr;
        lane_t[0] += now_s() - t0;
    }
    void lane_end(int i, unsigned tag, double t_begin) {
        using namespace lstep;
        if (static int told = 0; !told++ && getenv("M5_LANE_DEBUG")) {   // test: the card's activations of four inputs, through the waiting sum (Impl::lane_act)
            const float sv[4] = {0.5f, 9.7f, 31.f, -3.f}; float av[4];
            const double u0 = now_s();
            e.lane_act(i, tag, sv, av, 4, s2);
            fprintf(stderr, "lane_act: act2(0.5, 9.7, 31, -3) = %.9g %.9g %.9g %.9g in %.1f us\n", av[0], av[1], av[2], av[3], (now_s() - u0) * 1e6);
        }
        double t0 = now_s();
        lane_t[1] += t0 - t_begin;
        const int nu = (int)lu.size(), nch = (nu + lstep::Batch::MAXU - 1) / lstep::Batch::MAXU;
        ActCtx ax{this, i, tag};
        for (int c = 0; c < nch; c++) {
            if (c) l1 = e.xlane->submit_calls(lstep::Batch::call1, &batch, batch.begin(lu.data() + c * lstep::Batch::MAXU, chunk_n(c), workers, form), true);
            while (!l1->ready.load()) if (!e.xlane->work()) _mm_pause();   // (review M3: with no worker in the pool nobody else computes)
            e.xlane->release(l1);
            double t1 = now_s(); lane_t[2] += t1 - t0;
            lane::List* l2 = e.xlane->submit_calls(lstep::Batch::call2, &batch, batch.mid(act_card, &ax), true);
            t0 = now_s(), lane_t[3] += t0 - t1;
            while (!l2->ready.load()) if (!e.xlane->work()) _mm_pause();
            e.xlane->release(l2);
            batch.end();
            lane_asked += batch.asked;
            if (batch.errors) {
                if (!lane_errors.fetch_add(batch.errors)) fprintf(stderr, "mistral5: lane of a step: a use of layer %d could not be computed (an input beyond what 16-bit floats hold): its part is NaN, the reply must end\n", i);
            }
            t1 = now_s(), lane_t[4] += t1 - t0, t0 = t1;
        }
        for (int j = 0; j < nu; j++) CU(cudaMemcpyAsync(e.c[0].w2p + (size_t)lrow[j] * W2S + (size_t)lk[j] * LAT, lu[j].part, sizeof(float) * LAT, cudaMemcpyHostToDevice, s2));
        // THE TWELFTH ORDER (review A M3): the second ready word waits for EVERYTHING this layer put on the copies' stream, the copies of its taken experts too (the event is recorded
        // behind them). That is more than the sum of the ten needs, and it must stay: UnionJ (kernels/step_rows.cuh) reads the layer's table three times in a step of several rows (the
        // places, the count, the rows' marks), and the three agree only because no table word of this layer can land while the next step's router runs. To take the copies out of this
        // wait (up to 2 x 67 us an expert taken), UnionJ must first make count and marks from ONE read
        const unsigned card = 0;
        CU(cudaEventRecord(ev, s));
        CU(cudaStreamWaitEvent(s2, ev, 0));
        CU(cudaMemcpyAsync(e.xw + XW * i + lwords::XW_CARD, &card, 4, cudaMemcpyHostToDevice, s2));
        CU(cudaMemcpyAsync(e.xw + XW * i + lwords::XW_READY2, &tag, 4, cudaMemcpyHostToDevice, s2));
        const double t2 = now_s();
        lane_t[5] += t2 - t0;
        lane_layers++, lane_uses += nu, lane_s += t2 - t_begin + 0;
    }
    explicit Placer(Impl& x) : e(x) {}
    void put(const XOp& o, int layer, unsigned tag) {
        const u64 pb = e.xpb[0];
        char* base = e.xpr[0].base;
        switch (o.k) {
        case XO_COPY: CU(cudaMemcpyAsync(base + (u64)o.b * pb, base + (u64)o.a * pb, pb, cudaMemcpyDeviceToDevice, s)); break;
        case XO_TAB: { const unsigned short w = (unsigned short)o.b; CU(cudaMemcpyAsync(e.xtab[0] + o.a, &w, 2, cudaMemcpyHostToDevice, s)); break; }   // (pageable: the driver has copied it when the call returns)
        case XO_NUM: { const int w = o.b; CU(cudaMemcpyAsync(many ? e.c[0].un->id + o.a : e.c[0].xn(0) + (o.a / TOPK) * ISS + o.a % TOPK, &w, 4, cudaMemcpyHostToDevice, s)); break; }   // several rows: entry o.a of the list
        case XO_READY: CU(cudaMemcpyAsync(e.xw + XW * layer + 1, &tag, 4, cudaMemcpyHostToDevice, s)); break;
        }
    }
    const volatile int* rec(unsigned tag, int layer) const { return e.xrec + (size_t)(tag & (XREC - 1)) * e.xrec_str() + (size_t)layer * e.cfg.rows * ISS; }   // row 0 of a layer in the step's part of the record
    static bool there(const volatile int* q, unsigned tag) { return lwords::rec_tag16((unsigned)q[TOPK + 1]) == (tag & 0xffffu) && (unsigned)q[TOPK] == tag; }   // (moe_lane_words.h)   // word 11 is stored behind the ids and the tag
    const volatile int* un(int layer) const { return e.xun + (size_t)layer * XUN; }   // several rows: the layer's block of UnionJ ([0] tag, stored last; [1] entries; [2] entries with a half in no slot; [XUN0 + u] expert)
    // THE THIRTEENTH ORDER: the list is ONE block a layer for all steps, the rows' records are kept for XREC steps. Where nothing waits for the host the card runs on, so a placer that lost its
    // processor for longer than a step finds the NEXT step's list there: whole (its tag is later: waiting for an equal one never ended, with step_mu held), or half written under this step's tag
    // (the tag is stored last). So whether the card stands at a layer is asked of the records (word 11), and the list is read only where it stands: then nobody writes it
    static bool later(unsigned a, unsigned tag) { return (int)(a - tag) > 0; }
    bool rows_there(unsigned tag) const { for (int r = 1; r < e.cfg.rows; r++) if ((unsigned)(rec(tag, 0) + r * ISS)[TOPK] == tag) return true; return false; }
    bool step_there(unsigned tag, int layer) const { return there(rec(tag, layer), tag) || (e.xun && (unsigned)un(layer)[0] == tag); }
    void run() {
        e.c[0].use();
        std::vector<XOp> ops, behind;
        unsigned last = 0, seen = 0;
        long idle = 0, quiet = 0;
        // NAP_MS without a new step: sleep until a step is issued (placer_wake). It must outlast the time between two steps of a reply (the tail of a step, a step of 8 rows with misses: up to
        // 60 ms): the first form slept after 1 ms, between the last layer of a step and the first of the next, and every step then waited for the 20 ms bound (31.3 ms a step against 14.4)
        constexpr double NAP_MS = 200;
        double active = now_s();
        auto nap = [&] {
            if (++quiet & 1023) { _mm_pause(); return; }
            if (kick.load() != seen) seen = kick.load(), active = now_s();   // a step was issued: its record will come
            if ((now_s() - active) * 1e3 < NAP_MS) return;
            std::unique_lock<std::mutex> lk(nap_mu);
            nap_cv.wait_for(lk, std::chrono::milliseconds(20), [&] { return quit.load() || kick.load() != seen; });
            if (kick.load() != seen) seen = kick.load(), active = now_s();
        };
        while (!quit) {
            if (!last || ++idle > 4096) {                 // the first step, or far behind: the oldest step of the record that is newer than `last`
                unsigned best = 0;
                for (int i = 0; i < XREC; i++) { const unsigned t = (unsigned)(e.xrec + (size_t)i * e.xrec_str())[TOPK]; if (t > last && (!best || t < best) && step_there(t, 0)) best = t; }
                idle = 0;
                if (!best) { nap(); continue; }
                last = best - 1;
            }
            const unsigned tag = last + 1;
            if (!step_there(tag, 0)) { nap(); continue; }
            idle = 0, quiet = 0, steps++, active = now_s();
            std::lock_guard<std::mutex> step(step_mu);
            many = e.xun && ((unsigned)un(0)[0] == tag || (later((unsigned)un(0)[0], tag) && rows_there(tag)));
            int rows = 1;                                 // rows issued in this step (drafts that are not accepted count too: the policy's 64 tokens are rows issued)
            if (many) { rows = 0; for (int r = 0; r < e.cfg.rows; r++) rows += (unsigned)(rec(tag, 0) + r * ISS)[TOPK] == tag; steps_many++; }
            sw.step_begin(rows > 0 ? rows : 1);
            for (int i = 0; i < layers && !quit; i++) {
                int ids[XUN], n = TOPK, miss = 0;
                bool any = false;                         // the lane: a lane use in any row of the layer: the card's sum waits for the second ready word then, whatever the map says
                bool stands = false;                      // the card stands at this layer until the host's word: only then may the policy give up a slot
                if (many) {
                    const volatile int* q = un(i);
                    unsigned at;
                    while ((at = (unsigned)q[0]) != tag && !later(at, tag) && !quit) _mm_pause();
                    if (quit) break;
                    const int list_miss = at == tag ? q[2] : 0;   // this step's, or the next one's already: good enough for a ready word that nobody may need, for nothing else
                    n = 0;
                    for (int r = 0; r < e.cfg.rows; r++) {
                        const volatile int* w = rec(tag, i) + r * ISS;
                        while ((unsigned)w[TOPK] == tag && !there(w, tag) && !quit) _mm_pause();   // (word 11 comes behind the list's tag)
                        if ((unsigned)w[TOPK] != tag) continue;   // a row that is not in this step
                        const unsigned w11 = (unsigned)w[TOPK + 1];
                        stands |= lwords::rec_count(w11) != 0, any |= lwords::rec_mask(w11) != 0;
                        for (int k = 0; k < TOPK; k++) ids[n++] = w[k];
                    }
                    if (quit) break;
                    // the list of the layer: one entry an expert (an expert with more than 8 users has two). XO_NUM means places in it
                    if (stands) { n = std::clamp((int)q[1], 0, XUN - XUN0); for (int u = 0; u < n; u++) ids[u] = q[XUN0 + u]; }
                    else if (log) std::sort(ids, ids + n), n = (int)(std::unique(ids, ids + n) - ids);
                    miss = stands || list_miss;           // (without the lane a table word can land between the job's two counts: the card waits then, although no record says so)
                } else {
                    const volatile int* q = rec(tag, i);
                    while (!there(q, tag) && !later((unsigned)q[TOPK], tag) && !quit) _mm_pause();
                    if (quit || later((unsigned)q[TOPK], tag)) break;   // (XREC steps behind: this step has ended long ago)
                    for (int k = 0; k < TOPK; k++) ids[k] = q[k];
                    miss = (int)lwords::rec_count((unsigned)q[TOPK + 1]), stands = miss != 0;
                    any = lwords::rec_mask((unsigned)q[TOPK + 1]) != 0;
                }
                if (log) fwrite(&n, 4, 1, log), fwrite(ids, 4, n, log);
                double tl = 0;
                if (lane) {                               // first of all: the lane's parts on their way (the sum of the ten waits for them; everything else here is beside)
                    tl = now_s();
                    if (any) lane_begin(i, tag);
                }
                ops.clear(), behind.clear();
                sw.route_n(i, ids, n, ops, behind, stands);   // nothing in front of a ready word unless the card itself says that this layer waits
                if (lane) {                               // nothing waits at w1: the victims' table words, then the taken experts' copies at once (nobody reads the victims' slots:
                    for (const XOp& o : ops) if (o.k != XO_READY) put(o, i, tag);   // moe_swap.h), and the second ready word behind the table words
                    for (const XOp& o : behind) put(o, i, tag);
                    if (any) lane_end(i, tag, tl);
                    waited += miss != 0;
                    continue;
                }
                bool ready = false;
                for (const XOp& o : ops) put(o, i, tag), ready |= o.k == XO_READY;
                if (miss && !ready) put({XO_READY, i, 0, 0}, i, tag), alone++;   // the card saw a half at home that the map already has in a slot (its table word is on the way)
                waited += miss != 0;
                for (const XOp& o : behind) put(o, i, tag);
            }
            last = tag;
        }
    }
};
void Engine::Impl::placer_start() {
    if (!XTAB || !ng_pick(true, false, false, false) || !xrec || !xlayers || !env_int("M5_SWAP", SWAP_DEF)) return;
    c[0].use();
    // (review H1: the layers' words exist only where the placer runs: with them and no placer the router's job would store "waits" and the w1 job would wait for a word that nobody writes)
    // The victims are slots whose halves keep a home (XS_COPY); the slots without one stay what the start put there (the most used experts). With too few of them there is nothing to exchange
    if (xm.count(XS_COPY) + (int)xm.free_slot.size() < 512 || env_int("M5_XALIAS", 0)) {
        fprintf(stderr, "mistral5: the exchange of experts is off: it needs slots whose halves keep a home in host memory (M5_XCOPY; %d of %d slots have one)%s\n", xm.count(XS_COPY), xm.count(XS_COPY) + xm.count(XS_SOLE), env_int("M5_XALIAS", 0) ? ", and no M5_XALIAS" : "");
        return;
    }
    xw = c[0].mal<unsigned>((u64)xlayers * XW, true);
    xh0 = xm.places();
    for (int p = 0; p < xm.places(); p++) if (xm.kind[p] == XK_HOME) { xh0 = p; break; }
    placer = new Placer(*this);
    Placer& p = *placer;
    CU(cudaStreamCreate(&p.s));
    p.layers = xlayers - (cfg.mtp != 0);
    XSwapCfg sc;
    sc.win = std::clamp(env_int("M5_SWAP_WIN", sc.win), 0, 1 << 20), sc.urgent = std::clamp(env_int("M5_SWAP_URGENT", sc.urgent), 0, 64), sc.ring = std::clamp(env_int("M5_SWAP_RING", sc.ring), 0, 64);
    p.sw.topk = TOPK;
    sc.fill = true;                                       // slots that the prompts' staging borrowed (placer_lend) are taken again
    // [lane] the lane of a step: needs the pool and the host's access to the homes (M5_LANE), every half with a home (as the exchange), and a build with the fine grid
    if (lane_step_env()) {
        lane_pool();
        if (xlane && xhost[0] && xlatr && xew && xh0 > 0) {   // (the grid is a constant of the one-card build: nothing to refuse; xh0 > 0: place 0 is a slot, which the list forms read for a lane use)
            p.lane = sc.lane = xlane_step = true, sc.nums = false, sc.ring = 0;
            // No write-back of a half into a spare home while the lane runs (12-23, found on the server as one text of four that changed in two of three starts with few homes kept): the
            // PROCESSOR reads a home where it lies, at once, and no stream orders that read behind a copy into the home that is still on its way. The card's own reads are ordered by the stream
            sc.reserve = 0;
            xtin = c[0].mal<float>(XTN, true);
            CU(cudaHostAlloc((void**)&xtout, (size_t)(XTN + 1) * 4, cudaHostAllocPortable | cudaHostAllocMapped));
            memset(xtout, 0, (size_t)(XTN + 1) * 4);
            CU(cudaStreamCreate(&p.s2)); CU(cudaEventCreateWithFlags(&p.ev, cudaEventDisableTiming));
            CU(cudaMallocHost(&p.res, sizeof(float) * Placer::RES_RING * lstep::Batch::MAXU * LAT));
            p.works = std::vector<lstep::Work>(lstep::Batch::MAXU), p.batch.w = p.works.data();   // (a Work is not copied: no resize)
            p.form = lstep::form_best(), p.workers = std::clamp(std::min(env_int("M5_LANE_WORKERS", 32), lane_cpus() / 2), 1, 16);   // (review M2: half of the processors this process may use: the reply's own threads and the card's need the others)   // the parts are cut for so many of the pool's workers (16: more parts than cores gain nothing, the sums wait for memory)
            for (const Block& b : blocks) if (b.ffn == 'E') p.arm.push_back(b.mqa ? lstep::MQA : lstep::GDP);
            while ((int)p.arm.size() < p.layers) p.arm.push_back(lstep::MQA);
        } else fprintf(stderr, "mistral5: M5_LANE_STEP is off: it needs the host's access to the homes of the routed experts (see the line of the load) and at least one slot\n");
    }
    std::vector<XOp> ops;
    if (const char* f = env_str("M5_SWAP_LOG")) p.log = fopen(f, "wb");
    MCHECK(p.sw.init(xm, p.layers, NEXP, sc, ops), "the exchange of experts: the map has fewer layers than the engine");
    for (const XOp& o : ops) p.put(o, 0, 0);
    CU(cudaStreamSynchronize(p.s));
    fprintf(stderr, "mistral5: exchange of routed experts on (steps of one row and of several; the draft passes' own layer reads by the table): %d layers, %d experts on the card, %d slots as a transit ring; an expert is taken at its second miss within %d tokens, at most %d halves in front of a layer\n",
            p.layers, (int)p.sw.lru.size(), (int)p.sw.ring.size(), sc.win, sc.urgent);
    p.th = std::thread([&p] {                             // a fault in the thread must not end the process: it stops serving, and a layer that waits traps after WAIT_NS with its message
        try { p.run(); } catch (const std::exception& x) { fprintf(stderr, "mistral5: the exchange's thread stopped: %s\n", x.what()); } catch (...) { fprintf(stderr, "mistral5: the exchange's thread stopped\n"); }
    });
}
// a step is issued: the placer wakes if it sleeps (step.cuh, in front of the launch of a step's graph). Costs an atomic add and a notify
void Engine::Impl::placer_wake() { if (placer) placer->kick.fetch_add(1), placer->nap_cv.notify_one(); }
// around everything else that changes the map (a prompt chunk's staging): the placer stands between two steps meanwhile. No step may be on the card that still waits for a ready word
// (a step that is issued and not served yet would stand at its wait for the placer while the caller holds it: every issued step first)
// (review M5: and behind the lock the placer's own streams: a copy of the exchange may still be on its way when a chunk sends a layer's table words)
void Engine::Impl::placer_pause() {
    if (!placer) return;
    c[0].use();
    CU(cudaStreamSynchronize(c[0].s));
    placer->step_mu.lock();
    try {                                                 // (review A M2: a wait that throws must not leave the lock taken: the caller's guard is not made then)
        CU(cudaStreamSynchronize(placer->s));
        if (placer->s2) CU(cudaStreamSynchronize(placer->s2));
    } catch (...) { placer->step_mu.unlock(); throw; }
}
// Slots for the prompts' staging: the exchange gives up its least recently used experts until `need` slots are free. Only between placer_pause and placer_resume (the caller holds the
// policy; every issued step has ended: nobody reads the slots), and only where the exchange runs. The table words are on the card when it returns. Returns the free slots
int Engine::Impl::placer_lend(int need) {
    if (!placer || xm.count(XS_SOLE)) return (int)xm.free_slot.size();   // (only where every slot keeps a home: on a host with little memory the few that do are all the exchange has)
    Placer& p = *placer;
    std::vector<XOp> ops;
    if (p.sw.lend(need, ops)) {
        for (const XOp& o : ops) p.put(o, 0, 0);
        CU(cudaStreamSynchronize(p.s));
    }
    return (int)xm.free_slot.size();
}
void Engine::Impl::placer_resume() { if (placer) placer->step_mu.unlock(); }
void Engine::Impl::placer_stop() {
    if (!placer) return;
    Placer& p = *placer;
    c[0].use();
    if (!dead) cudaStreamSynchronize(c[0].s);             // steps that are issued end first: a layer of them may still wait for its ready word
    p.quit = true;
    p.nap_cv.notify_one();
    if (p.th.joinable()) p.th.join();
    c[0].use();
    if (!dead) cudaStreamSynchronize(p.s), cudaStreamDestroy(p.s);   // (after a stopped card nothing waits or frees: AGENTS.md)
    if (p.lane) {
        if (!dead) cudaStreamSynchronize(p.s2), cudaStreamDestroy(p.s2), cudaEventDestroy(p.ev), cudaFreeHost(p.res);
        fprintf(stderr, "mistral5: lane of a step: %ld layers with marked uses, %.2f uses a layer on the lane (%s, %d threads), %ld kept by the card by count, %ld left to the card by their inputs; %.1f us a layer from the marks to the second ready word's call\n",
                p.lane_layers, p.lane_layers ? (double)p.lane_uses / p.lane_layers : 0., lstep::form_name(p.form), p.workers, p.lane_kept, p.lane_flagged, p.lane_layers ? p.lane_s / p.lane_layers * 1e6 : 0.);
        if (p.lane_layers) fprintf(stderr, "mistral5: lane of a step, us a layer: marks to parts on their way %.1f | from the marks to the end of the policy's calls %.1f | wait for w1's parts %.1f | activations and second list %.1f | wait for w2's parts %.1f | copies and words %.1f; uses whose activations the card gave %ld, uses without a result %ld\n",
                                  p.lane_t[0] / p.lane_layers * 1e6, p.lane_t[1] / p.lane_layers * 1e6, p.lane_t[2] / p.lane_layers * 1e6, p.lane_t[3] / p.lane_layers * 1e6, p.lane_t[4] / p.lane_layers * 1e6, p.lane_t[5] / p.lane_layers * 1e6, p.lane_asked, p.lane_errors.load());
    }
    if (p.log) fclose(p.log);
    const XSwap& w = p.sw;
    fprintf(stderr, "mistral5: exchange: %ld steps (%ld of several rows), %.1f experts a step not on the card (one row: of %d), taken %ld, through the ring %ld, read at home %ld, no victim %ld; layers that waited %ld (%ld of them for the ready word alone)\n",
            p.steps, p.steps_many, p.steps ? (double)w.n_miss / p.steps : 0., p.layers * TOPK, (long)w.n_take, (long)w.n_transit, (long)w.n_direct, (long)w.n_novictim, p.waited, p.alone);
    delete placer;
    placer = nullptr;
}
