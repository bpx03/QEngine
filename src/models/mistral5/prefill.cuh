// Chunked prefill: the prompt but its last token, in chunks of up to NLN lanes (contiguous rows that go through the blocks as a
// unit). Piece of engine.cu. The split of the weights is the decode step's. One host thread issues the work of all cards,
// ordered by events only.
// The host stays at most Q blocks ahead of the cards, so a card that stops is noticed while work is still being issued.
//   S1: router + latent down; mixer up to wo      then collective 1: partials to the row owners, stream write, x_ffn back
//   S2: route, experts, sum per token             beside collective 1 (the experts read the streams before the mixer)
//   S3: shared expert or dense FFN, latent up     then collective 2: the same, with the next block's reads
// Collectives run on a copy stream per lane, beside the other lanes' compute. A row's streams exist on its owner only.
// The last prompt token goes through the decode step, which leaves the first new token; so the last block's output is
// not needed here and that block only advances its state. With the MTP layer loaded it runs in full: its output is the head input of every prompt token, from which
// mtp_in and mtp_kv make the rows of the MTP cache ("blocks" nb: the read of the head, nb + 1: the MTP layer).
// Rules
// - Prefill order of a block: the mixers of all lanes (the first lane mixer, then router; the other router, then mixer), then the FFN steps. INT8 experts take both lanes at once.
// - Prefill streams are ordered by events only: a kernel on a copy stream waits for its own card's compute stream too.
// - A copy stream that overwrites rows its peers pull waits for their eP too, also at the start of a chunk. After a change of the
//   event order or of a buffer's layout run tests/mistral5_events_test.py (CPU) and --fault late, below and above 16,384 tokens: the state must
//   not change. The driver runs a card's peer copies in order of issue, which can hide a missing event.
// - A lane's rows stay in the same bytes in every format they can take, as another lane may still read the block before.
// - Prefill and decode round in different places, so a state is never bitwise equal between them: decode sums 24-bit partials and
//   applies the RMS factor after the bf16 store (reads, GDP output); the prefill sums fp32 and applies it before. The shared and dense
//   w1 input is rounded twice in decode (bf16, then FP8), once in the prefill.
struct PfSeg { int t0, T, pos, row, ci = 0; };          // rows of one conversation: first row in the chunk, rows, position of the first, sequence; ci: its place in the chunk's list
struct PfLane { int l, t0, T, pos, row; std::vector<PfSeg> sg; };   // lane, first row in the chunk, rows; pos, row: of its first conversation; the conversations in it
struct PfCut {                                           // the scratch of one compute step, cut from the arena in order
    char* p; u64 at, cap;
    template <class T> T* get(u64 n) { T* q = (T*)(p + at); at += (n * sizeof(T) + 255) & ~255ull; MCHECK(at <= cap, "prefill scratch too small"); return q; }
};
constexpr int NLN = 2;                                   // lanes of a full chunk: while the collective of one runs, the others compute
struct PfCard {                                          // row-indexed buffers hold [chunk] rows, recv and R [NLN][own rows of a lane]
    cudaStream_t cs[NLN];
    cudaEvent_t eP[NLN], eS[NLN], eD[NLN], eR[NLN], eG[NLN], eL[NLN], eQ[NLN], eZ[NLN], eM[NLN], eB[NLN], eH[NLN], eJ[NLN], eC, eI, eV[2];   // partials, owner rows, reads in; router out, in; latents: partials, sums, in; mixer read in, decay rows done; own selections, all selections; split cache: peers' rows may come, index rows in, K/V rows of a window in
    char* pk;                                            // partials as int16 rows (link16)
    char* so[NLN];                                       // own selections on their way out [rows][SPK or the mask]
    float* db; bf16* xb;                                 // GDP decay and beta rows, or index key and head weights [chunk][DBR]; x8 reads back in bf16 for them
    int *ids, *nx, *rs; float *part, *recv, *R; bf16 *xm, *xs, *xf;   // [chunk]: tokens, the token after each, its sequence
    float* ry[NG]; bf16* rz[NG];                         // router rows and latents of every card
    float *lp, *lr, *ss[NG]; bf16* lx;                   // latent partials [3 cards][lane rows][256], the peers' ones, squares, own columns
    char* arena;
    char* rows = nullptr;                                // split cache: the peers' rows of one layer and conversation, see pieces()
    const unsigned* mask; const float* sc; const int* picked;   // the last mask, scores and expert ids, for the check
};
constexpr int DBR = 132;                                 // rows of Layer::db: at most (MQA); GDP has 32
constexpr int SHARE_N = 16384;                           // rows of context from which sharing the selection over the cards pays for its exchange
// The attention goes over the context in windows of KWIN positions, each expanded to fp16 in the same place; the sums of a token go on from window to window (k_pf_attn_g<true>). Windows
// start at fixed positions, so the split of a prompt does not matter. What still grows with the context, per token: index rows in fp16 (256 B) and the peers' index rows (88 B)
#ifndef M5_KWIN                                          // test builds: smaller windows, at least 34,816 rows
#define M5_KWIN (43 * KVPG)
#endif
constexpr int KWIN = M5_KWIN;
static_assert(KWIN % KVPG == 0 && KWIN % 1024 == 0 && KWIN >= 34816);
constexpr int PF_SCORE_ROWS = 1024;                      // tokens whose index scores are held at once, fewer where they need more than
constexpr u64 PF_SCORE_BYTES = 256ull << 20;
constexpr int EX8 = NG == 3 ? 1408 : 2048;                                // bytes of a row of w1's output: the widest card's share in whole tiles of 64
constexpr int PF_WB = 16;                                // warps (16-row tiles) per GEMM block
struct Engine::Impl::Prefill {
    Impl& e;
    int chunk, cap, own;                                 // rows of a chunk, of a lane, of a lane on one card
    u64 asz = 0, sob = 0;                                // bytes of the arena, of PfCard::so
    int gs = 0;                                          // the first position whose token attends to gathered rows
    std::array<PfCard, NG> c{};
    static constexpr int Q = 8;
    cudaEvent_t eB[NG][Q] = {};                          // the end of the last Q blocks
    int beats = 0;
    struct Mark { std::string name; int strm; cudaEvent_t ev; };   // strm 0: compute, 1 + l: the lane's copy stream
    int lane_min = 1024;                                 // a chunk is split so that a lane has more rows than this, where it can
    std::function<void()> probe;                         // the check: called with the shared expert alone in `part`
    std::function<void(int, int, const char*)> fault;    // test hook (step_fault.cuh): card, stream as in Mark, stage that was just issued
    std::function<void(cudaStream_t, void*, const void*, u64)> copy;   // test hook: pulls by a kernel of the pulling card instead of the copy engine
    std::string kind;                                    // of the block at work: behind the waiting stages of the profile
    bool prof = false, share = true;                     // share: the selection of a lane is split over the cards (off: a check that reads the scores)
    std::vector<Mark> marks[NG];

    static int score_rows(int cp) { return std::min(PF_SCORE_ROWS, std::max(64, (int)(PF_SCORE_BYTES / 4 / cp) / 64 * 64)); }
    static int lo(int T, int g) { return (int)((long long)T * g / NG); }
    Prefill(Impl& i, int rows, std::nullptr_t) : e(i), chunk((rows + 63) / 64 * 64), cap(std::min(chunk, (chunk / NLN + PF_TOK) / PF_TOK * PF_TOK)), own(cap / NG + 1) {}
    Prefill(Impl& i, int rows) : Prefill(i, rows, nullptr) {   // delegating: the destructor runs if this body throws
        const u64 C = chunk, T = cap, N = e.cfg.ctx;
        gs = gather_start(std::min(e.cfg.gather, 65536), e.cfg.ctx, PG);
        const u64 M = std::min<u64>(N, (gs + T + 1023) / 1024 * 1024), W = std::min<u64>(N, KWIN);   // M: the most rows that a lane with masked tokens sees
        const u64 lists = (T / PG + 1) * (std::min(W, (u64)PG * KSEL) + 64) * 6, sc = std::max(64 * N * 4, std::min(PF_SCORE_ROWS * N * 4, PF_SCORE_BYTES));
        const u64 mqa = T * 4 * (NHQ[0] * 256 + 512 + 512) + T * 2 * (XOS + 2 * H) + T * std::max<u64>(SPK, M / 8) +
                        std::max({N * 256 + sc + sc / 32, M * 1536 + lists, W * 1024 + T * W / 8 + lists + (N > W ? (T / PG + 1) * NHQ[0] * 32 * 132 * 4 : 0)});
        asz = std::max({T * 4 * (YS + 4 * GHC + GOR) + (T + GC) / GC * GHC * PSW * 4 + T * XOS * 2,
                        mqa,
                        T * 2 * LAT + T * 4 + T * TOPK * (2 * ER[0] + 4 * LAT + 12 * 4) + 12 * (T * TOPK / PF_TOK + NEXP),
                        e.cfg.exp8 ? C * LAT + C * 4 + C * TOPK * (EX8 + 2 * LAT + 16 + 6 * 4) + 12 * (C * TOPK / PF_TOK + NEXP) : 0}) + 16 * 256;   // INT8 experts: the whole chunk
        if (!e.link.p2p) fprintf(stderr, "mistral5: prompt exchanges through host memory by %s (M5_XZC=%d)\n", zc ? "kernels" : "the copy engines", zc);
        for (int r = 0; r < NG; r++) {
            Card& k = e.c[r]; PfCard& p = c[r];
            k.use();
            for (int l = 0; l < NLN; l++) {
                CU(cudaStreamCreate(&p.cs[l]));
                p.so[l] = k.mal<char>(sob = (own + MAXR) * std::max<u64>(SPK, M / 8));   // a lane of 32 conversations takes up to one row more of each
                for (cudaEvent_t* v : {&p.eP[l], &p.eS[l], &p.eD[l], &p.eR[l], &p.eG[l], &p.eL[l], &p.eQ[l], &p.eZ[l], &p.eM[l], &p.eB[l], &p.eH[l], &p.eJ[l]}) CU(cudaEventCreateWithFlags(v, cudaEventDisableTiming));
            }
            for (cudaEvent_t& v : eB[r]) CU(cudaEventCreateWithFlags(&v, cudaEventDisableTiming));
            p.ids = k.mal<int>(C), p.nx = k.mal<int>(C), p.rs = k.mal<int>(C), p.part = k.mal<float>(C * H), p.db = k.mal<float>(C * DBR), p.xb = e.cfg.gdpx8 ? k.mal<bf16>(C * H) : nullptr, p.pk = e.cfg.link16 ? k.mal<char>(C * LK16) : nullptr, p.recv = k.mal<float>((u64)NLN * (NG - 1) * own * H), p.R = k.mal<float>((u64)NLN * own * 3 * H);
            p.xm = k.mal<bf16>(C * H), p.xs = k.mal<bf16>(C * H), p.xf = k.mal<bf16>(C * H);
            for (int g = 0; g < NG; g++) p.ry[g] = k.mal<float>(C * RTR[g]), p.rz[g] = k.mal<bf16>(C * LATR), p.ss[g] = k.mal<float>(C);
            p.lp = k.mal<float>(C * LAT), p.lr = k.mal<float>(C * (NG - 1) * LATR), p.lx = k.mal<bf16>(C * LATR);
            p.arena = k.mal<char>(asz);
            for (cudaEvent_t* v : {&p.eC, &p.eI, &p.eV[0], &p.eV[1]}) CU(cudaEventCreateWithFlags(v, cudaEventDisableTiming));
            if (k.split) p.rows = k.mal<char>((NG - 1) * ((u64)ring() * k.kvb() + kv_held(0, (int)N) * k.ixb()));
        }
    }
    ~Prefill() {
        if (e.dead) return;                              // freeing would wait for the stopped card
        for (int r = 0; r < NG; r++) {
            cudaSetDevice(r);
            cudaDeviceSynchronize();
            for (int l = 0; l < NLN; l++) {
                cudaStreamDestroy(c[r].cs[l]);
                for (cudaEvent_t v : {c[r].eP[l], c[r].eS[l], c[r].eD[l], c[r].eR[l], c[r].eG[l], c[r].eL[l], c[r].eQ[l], c[r].eZ[l], c[r].eM[l], c[r].eB[l], c[r].eH[l], c[r].eJ[l]}) cudaEventDestroy(v);
            }
            for (cudaEvent_t v : eB[r]) cudaEventDestroy(v);
            for (cudaEvent_t v : {c[r].eC, c[r].eI, c[r].eV[0], c[r].eV[1]}) cudaEventDestroy(v);
            for (auto& m : marks[r]) cudaEventDestroy(m.ev);
        }
        for (auto& x : hops) {                           // idle since the loop above
            Hop& h = x.second;
            if (h.s) cudaStreamDestroy(h.s);
            for (cudaEvent_t v : {h.go, h.in[0], h.in[1], h.in[2], h.in[3], h.out[0], h.out[1], h.out[2], h.out[3]}) if (v) cudaEventDestroy(v);
            if (h.buf) link_free(h.buf);
        }
        for (auto& v : outs) for (Out& o : v) {
            if (!o.s) continue;
            cudaStreamDestroy(o.s);
            for (cudaEvent_t x : o.in) cudaEventDestroy(x);
            for (auto& y : o.out) for (cudaEvent_t x : y) if (x) cudaEventDestroy(x);
            link_free(o.buf);
        }
    }
    void mark(int r, int strm, const char* name) {       // end of a stage on a stream (profile only)
        if (fault) fault(r, strm, name);
        if (!prof) return;
        cudaEvent_t v;
        CU(cudaEventCreate(&v));
        CU(cudaEventRecord(v, strm ? c[r].cs[strm - 1] : e.c[r].s));
        marks[r].push_back({std::string(name) + (strncmp(name, "idle", 4) ? "" : kind), strm, v});
    }
    template <class F> void cards(F f) { for (int r = 0; r < NG; r++) { e.c[r].use(); f(r, e.c[r], c[r]); } }
    std::set<const void*> big[NG];
    void smem(int r, const void* f, int bytes) {         // more than 48 KB of shared memory has to be asked for, once per kernel and card
        if (big[r].insert(f).second) CU(cudaFuncSetAttribute(f, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
    }
    static void ok() { CU(cudaGetLastError()); }
    static unsigned grid(u64 n, int per) { return (unsigned)((n + per - 1) / per); }
    // Without P2P: rows of `width` bytes, `pitch` apart on card pr, side by side to card dr, through pinned host memory in pieces: the copy engine of the source fills one while that of the
    // target empties the one before (the host-staged copies of the other engines, QE_HOST_CE). The rows are read after everything that is on `s` now, and s goes on behind the last piece:
    // the order of events that the callers rely on is that of one copy on s. Never a peer copy of the driver: after a failed data check peer access may still be on.
    static constexpr u64 HPIECE = 2u << 20;
    static constexpr int HSLOTS = 4;
    // M5_XZC >= 1: kernels of the two cards move the pieces instead of their copy engines; same bytes. By itself (1: same streams and events too) as fast as the copies; 2 needs it, see early()
#ifdef _WIN32
    static constexpr int ZC_DEF = NG == 3 ? 2 : 0;   // (2 cards, 10K prompt: 5,871 tok/s by the copy engines, 5,710 with 2)
#else
    static constexpr int ZC_DEF = 0;
#endif
    static constexpr int ZC_BLOCKS = 8;                  // of 256 threads (Flash-Next: 16 and 32 were slower)
    const int zc = e.link.p2p ? 0 : env_int("M5_XZC", ZC_DEF);   // without P2P: prompt exchanges by the copy engines (0), by kernels on pinned host memory (1), these also as early as the rows are there and once for all peers (2, default on Windows with 3 cards)
    static void zcopy(cudaStream_t s, char* d, const char* p, u64 w, u64 pitch, u64 n) {
        MCHECK((((u64)d | (u64)p | w | pitch) & 3) == 0, "an exchange of %llu bytes that are not whole words", (unsigned long long)w);
        k_pf_zc<<<ZC_BLOCKS, 256, 0, s>>>(PfZc{d, p, w, pitch, (int)n});
        ok();
    }
    struct Hop { cudaStream_t s = nullptr; char* buf = nullptr; cudaEvent_t go = nullptr, in[HSLOTS] = {}, out[HSLOTS] = {}; u64 n = 0; };
    mutable std::map<std::pair<cudaStream_t, int>, Hop> hops;   // by target stream and source card
    Hop& hop(cudaStream_t s, int dr, int pr) const {
        Hop& h = hops[{s, pr}];
        if (h.s) return h;
        h.buf = (char*)link_alloc(HPIECE * HSLOTS, pr);
        auto ev = [](cudaEvent_t& v) { CU(cudaEventCreateWithFlags(&v, cudaEventDisableTiming)); };
        e.c[dr].use(), ev(h.go);
        for (cudaEvent_t& v : h.out) ev(v);
        e.c[pr].use();
        for (cudaEvent_t& v : h.in) ev(v);
        CU(cudaStreamCreate(&h.s));
        return h;
    }
    void staged(cudaStream_t s, char* d, int dr, const char* p, int pr, u64 width, u64 pitch, u64 n) const {
        MCHECK(n == 1 || width <= HPIECE, "rows of %llu bytes", (unsigned long long)width);
        Hop& h = hop(s, dr, pr);
        e.c[dr].use();
        CU(cudaEventRecord(h.go, s));
        bool first = true;
        auto piece = [&](const char* q, u64 w, u64 m) {
            const int i = (int)(h.n % HSLOTS);
            char* b = h.buf + i * HPIECE;
            e.c[pr].use();
            if (first) { CU(cudaStreamWaitEvent(h.s, h.go, 0)); first = false; }
            if (h.n >= HSLOTS) CU(cudaStreamWaitEvent(h.s, h.out[i], 0));
            if (zc) zcopy(h.s, b, q, w, m > 1 ? pitch : w, m);
            else CU(cudaMemcpy2DAsync(b, w, q, m > 1 ? pitch : w, w, m, cudaMemcpyDeviceToHost, h.s));
            CU(cudaEventRecord(h.in[i], h.s));
            e.c[dr].use();
            CU(cudaStreamWaitEvent(s, h.in[i], 0));
            if (zc) zcopy(s, d, b, w * m, w * m, 1);
            else CU(cudaMemcpyAsync(d, b, w * m, cudaMemcpyHostToDevice, s));
            CU(cudaEventRecord(h.out[i], s));
            d += w * m, h.n++;
        };
        if (n == 1) { for (u64 a = 0; a < width; a += HPIECE) piece(p + a, std::min(HPIECE, width - a), 1); return; }
        const u64 per = HPIECE / width;
        for (u64 a = 0; a < n; a += per) piece(p + a * pitch, width, std::min(per, n - a));
    }
    // M5_XZC=2: the store of an exchange waits for the event `ev` of its source alone, not for what the target's stream did before (staged(): the pulls of a stream one after the other, each a
    // store and then a load, while the compute waited: 0.6 of 1.7 s of a 10K prompt). A stream per source card and lane stores, all exchanges of a lane through one ring of pieces;
    // rows that all peers read are stored once. Every wait is for something issued before it, so the ring cannot lock up.
    static constexpr int OSLOTS = 16;
    struct Offer { std::vector<std::pair<int, u64>> at; int left; };   // slots and bytes; targets that have not read it yet
    struct Out { cudaStream_t s = nullptr; char* buf = nullptr; cudaEvent_t in[OSLOTS] = {}, out[OSLOTS][NG] = {}; unsigned read[OSLOTS] = {}; int open[OSLOTS] = {}; u64 n = 0; std::map<std::pair<const void*, int>, Offer> offers; };
    mutable Out outs[NG][NLN];
    u64 opiece() const { return std::max<u64>(HPIECE, ((u64)own * (e.cfg.link16 ? LK16 : H * 4) / 6 + 65535) / 65536 * 65536); }   // the largest exchange in 6 pieces: two of them fit the ring
    Out& outq(int pr, int l) const {
        Out& o = outs[pr][l];
        if (o.s) return o;
        o.buf = (char*)link_alloc(opiece() * OSLOTS, pr);
        for (int g = 0; g < NG; g++) { e.c[g].use(); for (int i = 0; i < OSLOTS; i++) CU(cudaEventCreateWithFlags(g == pr ? &o.in[i] : &o.out[i][g], cudaEventDisableTiming)); }
        e.c[pr].use();
        CU(cudaStreamCreate(&o.s));
        return o;
    }
    int store(Out& o, int pr, const char* p, u64 w, u64 pitch, u64 n, int targets) const {   // one piece into the next slot
        const int i = (int)(o.n++ % OSLOTS);
        MCHECK(!o.open[i], "the ring of the prompt exchanges is full");
        e.c[pr].use();
        for (int g = 0; g < NG; g++) if (o.read[i] >> g & 1) CU(cudaStreamWaitEvent(o.s, o.out[i][g], 0));
        o.read[i] = 0, o.open[i] = targets;
        zcopy(o.s, o.buf + i * opiece(), p, w, pitch, n);
        CU(cudaEventRecord(o.in[i], o.s));
        return i;
    }
    void load(Out& o, int i, cudaStream_t s, char* d, int dr, u64 bytes) const {
        e.c[dr].use();
        CU(cudaStreamWaitEvent(s, o.in[i], 0));
        zcopy(s, d, o.buf + i * opiece(), bytes, bytes, 1);
        CU(cudaEventRecord(o.out[i][dr], s));
        o.read[i] |= 1u << dr, o.open[i]--;
    }
    void offer(const void* p, int pr, int dr, u64 bytes, cudaEvent_t ev, int l) const {   // stores ahead of the pull; dr -1: for all peers
        if (zc < 2 || !bytes) return;
        Out& o = outq(pr, l);
        e.c[pr].use();
        CU(cudaStreamWaitEvent(o.s, ev, 0));
        Offer f{{}, dr < 0 ? NG - 1 : 1};
        for (u64 a = 0; a < bytes; a += opiece()) { const u64 b = std::min(opiece(), bytes - a); f.at.push_back({store(o, pr, (const char*)p + a, b, b, 1, f.left), b}); }
        MCHECK(o.offers.emplace(std::make_pair(p, dr), std::move(f)).second, "an exchange is offered twice");
    }
    void early(cudaStream_t s, char* d, int dr, const char* p, int pr, u64 w, u64 pitch, u64 n, cudaEvent_t ev, int l, bool all) const {
        Out& o = outq(pr, l);
        const auto key = std::make_pair((const void*)p, all ? -1 : dr);
        auto f = o.offers.find(key);
        if (f == o.offers.end() && all) offer(p, pr, -1, w, ev, l), f = o.offers.find(key);
        if (f != o.offers.end()) {
            for (auto& x : f->second.at) load(o, x.first, s, d, dr, x.second), d += x.second;
            if (!--f->second.left) o.offers.erase(f);
            return;
        }
        e.c[pr].use();
        CU(cudaStreamWaitEvent(o.s, ev, 0));
        const u64 step = n == 1 ? opiece() : opiece() / w;
        for (u64 a = 0; a < (n == 1 ? w : n); a += step) {
            const u64 m = std::min(step, (n == 1 ? w : n) - a), b = n == 1 ? m : m * w;
            load(o, n == 1 ? store(o, pr, p + a, m, m, 1, 1) : store(o, pr, p + a * pitch, w, pitch, m, 1), s, d, dr, b), d += b;
        }
    }
    // ev: the event of the source card behind which the rows are complete (s waits for it too); l: the lane; all: every peer pulls the same rows
    void pull(cudaStream_t s, void* d, int dr, const void* p, int pr, u64 bytes, cudaEvent_t ev = nullptr, int l = 0, bool all = false) const {
        if (bytes && copy) copy(s, d, p, bytes);
        else if (bytes && zc > 1 && ev) early(s, (char*)d, dr, (const char*)p, pr, bytes, bytes, 1, ev, l, all);
        else if (bytes && !e.link.p2p) staged(s, (char*)d, dr, (const char*)p, pr, bytes, bytes, 1);
        else if (bytes) CU(cudaMemcpyPeerAsync(d, dr, p, pr, bytes, s));
    }

    // cache rows [from, rows) of a sequence, from: the start of a page, from its pages on card g, into one piece; neighbouring pages go in one copy
    // index: index rows (VRAM); else K/V rows, in host memory with Config::kv_ram: copied page by page from there (registrations end at slab edges)
    void pull(cudaStream_t s, char* d, int dr, const char* base, int g, int seq, int from, int rows, u64 rb, bool index = false, cudaEvent_t ev = nullptr) const {
        const Card& o = e.c[g];
        const std::vector<int>& pg = e.pages[seq];
        const int pr = kv_pr(o.split);
        d -= from * rb;
        if (o.ram && !index) {
            for (int i = from / pr; i * pr < rows; i++) CU(cudaMemcpyAsync(d + i * pr * rb, base + pg[i] * o.kpb, std::min(pr, rows - i * pr) * rb, cudaMemcpyDefault, s));
            return;
        }
        for (int i = from / pr, n; i * pr < rows; i += n) {
            for (n = 1; (i + n) * pr < rows && pg[i + n] == pg[i] + n; n++) {}
            const int full = std::min(n, rows / pr - i), rest = std::min(n * pr, rows - i * pr) - full * pr;   // whole pages, then the rows of the last one
            if (full && zc > 1 && ev) early(s, d + i * pr * rb, dr, base + pg[i] * o.pb, g, pr * rb, o.pb, full, ev, 0, false);
            else if (full && !e.link.p2p) staged(s, d + i * pr * rb, dr, base + pg[i] * o.pb, g, pr * rb, o.pb, full);
            else if (full > 1 && !copy) {
                cudaMemcpy3DPeerParms q{};
                q.srcPtr = {(void*)(base + pg[i] * o.pb), o.pb, pr * rb, (size_t)full}, q.dstPtr = {d + i * pr * rb, pr * rb, pr * rb, (size_t)full};
                q.srcDevice = g, q.dstDevice = dr, q.extent = {pr * rb, (size_t)full, 1};
                CU(cudaMemcpy3DPeerAsync(&q, s));
            } else for (int k = 0; k < full; k++) pull(s, d + (i + k) * pr * rb, dr, base + pg[i + k] * o.pb, g, pr * rb);
            if (rest) pull(s, d + (i + full) * pr * rb, dr, base + pg[i + full] * o.pb, g, rest * rb, ev);
        }
    }

    template <int F, int EP, bool JOIN = false> void gemm(Card& k, PfG p, cudaStream_t st = nullptr) {
        p.slabs = (int)grid(p.rows, PF_WB * 16);
        if (!p.ul) p.units = (int)grid(p.T, PF_TOK);
        constexpr int sm = pf_smem(JOIN ? BR : F, PF_WB) - (EP == P_FP8 ? 0 : PF_WB * PF_TOK * 4);
        static_assert(sm <= 102400);
        smem(k.r, (const void*)k_pf_gemm<F, PF_WB, EP, JOIN>, sm);
        k_pf_gemm<F, PF_WB, EP, JOIN><<<p.units * p.slabs, PF_WB * 32, sm, st ? st : k.s>>>(p);
        ok();
    }
    template <int F, int EP> void gemm8(Card& k, PfG p) {   // INT8 tensor cores, units only
        constexpr int WB = 8, S = 3, sm = pf_smem8(F, WB, S, EP);
        p.slabs = (int)grid(p.rows, WB * 16);
        static_assert(sm <= 102400);
        smem(k.r, (const void*)k_pf_gemm8<F, WB, S, EP>, sm);
        k_pf_gemm8<F, WB, S, EP><<<p.units * p.slabs, WB * 32, sm, k.s>>>(p);
        ok();
    }
    void experts8(int r, Card& k, PfG g1, PfG g2, const Layer& L, int N, const char* x8, const float* step, char* y8, unsigned char* ye, bool w1 = true) {   // w1 = false: w2 alone (bench)
        g1.x8 = x8, g1.ldx8 = LAT, g1.xm = step, g1.y8 = y8, g1.ldy = EX8, g1.ye = ye, g1.lo = L.lo1;
        g2.x8 = y8, g2.ldx8 = EX8, g2.xe = ye, g2.lo = L.lo2;
        if (w1) {
            gemm8<F4, P_EXP>(k, g1);
            k_pf_level<<<grid(N, 8), 256, 0, k.s>>>(y8, EX8, ye, N, g1.rows);
        }
        ok();
        mark(r, 0, "expert w1");
        gemm8<F4C, P_RAW>(k, g2);
        mark(r, 0, "expert w2");
    }
    void dense8(Card& k, PfG p, const char* x8, int ld, int cols) {   // INT8 weights and activations
        constexpr int WB = 8, S = 2, sm = pf_smemd(WB, S);
        static_assert(sm <= 102400);
        p.x8 = x8, p.ldx8 = ld, p.xcols = cols, p.units = (int)grid(p.T, PF_TOK), p.slabs = (int)grid(p.rows, WB * 16);
        smem(k.r, (const void*)k_pf_dense8<WB, S>, sm);
        k_pf_dense8<WB, S><<<p.units * p.slabs, WB * 32, sm, k.s>>>(p);
        ok();
    }
    static PfG mk(const Mat& m, const bf16* x, int ldx, int T, void* y, int ldy) {
        PfG p{};
        p.w = m.p, p.rows = m.rows, p.nb = m.nb, p.x = x, p.ldx = ldx, p.T = T, p.y = y, p.ldy = ldy, p.fq = 1;
        return p;
    }
    // the last GEMM of a lane's partials (sums of its own, or added to those in `part`), in the form that travels
    template <int F, bool ADD> void finish(int r, Card& k, PfG p, int t0) {
        if (!e.cfg.link16) { gemm<F, ADD ? P_ADD : P_RAW>(k, p); return; }
        p.add = (const float*)p.y, p.y = c[r].pk + (u64)t0 * LK16;
        gemm<F, ADD ? P_ADD16 : P_RAW16>(k, p);
    }
    PfCut cut(int r) { return {c[r].arena, 0, asz}; }

    static PfRead rd(const Read& q, bf16* x, int fq) { return {q.nw, x, {q.c[0], q.c[1], q.c[2]}, fq}; }
    const Layer& lay(int r, int b) const { return b < (int)e.blocks.size() ? e.c[r].L[b] : e.mt[r].L[0]; }
    const Read& mix(int r, int b) const { return b == (int)e.blocks.size() ? e.c[r].out : lay(r, b).mix; }
    bool mix8(int b) const { return e.cfg.gdpx8 && b < (int)e.blocks.size() && !e.blocks[b].mqa; }   // the mixer read of block b travels and is used in 8 bits (x8)
    // a lane's rows of xm in either form stay in the lane's own bytes: another lane may still be reading a block with the other form
    static char* xm8(const PfCard& p, const PfLane& n, int row) { return (char*)(p.xm + (u64)n.t0 * H) + (u64)row * XD8; }
    // collective of a lane: partials of the own rows in, streams, reads `which` (1: x_ffn, 2: the mixer read and x_sc of block b), the other
    // owners' reads in. w = 0: no partials, the streams start as the embedding (or as they are, with keep)
    void coll(const PfLane& n, Write Layer::*w, int wb, int which, int b, bool keep = false) {
        const int l = n.l;
        const bool sc = which == 2 && b < (int)e.blocks.size() && e.blocks[b].ffn == 'E';
        cards([&](int r, Card& k, PfCard& p) { CU(cudaEventRecord(p.eP[l], k.s)); });
        const u64 pbytes = e.cfg.link16 ? LK16 : H * 4;  // bytes of a row of partials
        auto parts = [&](int g, int r) { return (const float*)((const char*)(e.cfg.link16 ? c[g].pk : (char*)c[g].part) + (u64)(n.t0 + lo(n.T, r)) * pbytes); };   // card g's of the rows of card r
        for (int i = 1; i < NG && w; i++) for (int r = 0; r < NG; r++) offer(parts((r + i) % NG, r), (r + i) % NG, r, (u64)(lo(n.T, r + 1) - lo(n.T, r)) * pbytes, c[(r + i) % NG].eP[l], l);   // in the order of the pulls
        cards([&](int r, Card& k, PfCard& p) {
            const int a = lo(n.T, r), m = lo(n.T, r + 1) - a;
            PfOwnP q{};
            q.bad = k.ctl->bad, q.rs = p.rs + n.t0 + a, q.where = bad_at(b, 0);
            q.R = p.R + (u64)l * own * 3 * H;
            q.ids = p.ids + n.t0 + a, q.emb = keep ? nullptr : e.emb;
            CU(cudaStreamWaitEvent(p.cs[l], p.eP[l], 0));   // its own partial is on the other stream too
            // a peer's eP also says that its pulls of this card's reads are done, of both lanes: its main stream waited for their eD.
            // So it is needed without partials too: at a chunk's start the rows of xm may still be on their way for the chunk before
            if (!w) for (int i = 1; i < NG; i++) CU(cudaStreamWaitEvent(p.cs[l], c[(r + i) % NG].eP[l], 0));
            if (w) {
                q.lk16 = e.cfg.link16, q.p[r] = parts(r, r);
                for (int i = 1; i < NG; i++) {
                    const int g = (r + i) % NG;
                    float* d = p.recv + (u64)(l * (NG - 1) + i - 1) * own * H;
                    CU(cudaStreamWaitEvent(p.cs[l], c[g].eP[l], 0));
                    pull(p.cs[l], d, r, parts(g, r), g, (u64)m * pbytes, c[g].eP[l], l);
                    q.p[g] = d;
                }
                const Write& x = lay(r, wb).*w;
                for (int i = 0; i < 3; i++) q.ret[i] = x.ret[i], q.wc[i] = x.wc[i];
            }
            const Layer& y = lay(r, b);
            const u64 at = (u64)(n.t0 + a) * H;
            if (which == 1) q.r[q.nr++] = rd(y.ffn, p.xf + at, e.cfg.fp8_act);
            else { const bool q8 = mix8(b); q.r[q.nr++] = rd(mix(r, b), q8 ? (bf16*)xm8(p, n, a) : p.xm + at, q8 ? 2 : 0); if (sc) q.r[q.nr++] = rd(y.sc, p.xs + at, 0); }
            mark(r, 1 + l, "partials in");
            if (m) k_pf_own<<<m, 384, 0, p.cs[l]>>>(q);
            ok();
            CU(cudaEventRecord(p.eS[l], p.cs[l]));
            mark(r, 1 + l, "owner");
        });
        cards([&](int r, Card&, PfCard& p) {
            auto from = [&](auto f) {                    // f(card, first value, bytes in bf16) for the rows of the other owners
                for (int i = 1; i < NG; i++) { const int g = (r + i) % NG; f(g, (u64)(n.t0 + lo(n.T, g)) * H, (u64)(lo(n.T, g + 1) - lo(n.T, g)) * H * 2); }
            };
            for (int i = 1; i < NG; i++) CU(cudaStreamWaitEvent(p.cs[l], c[(r + i) % NG].eS[l], 0));
            if (which == 1) from([&](int g, u64 a, u64 m) { pull(p.cs[l], p.xf + a, r, c[g].xf + a, g, m, c[g].eS[l], l, true); });
            else {                                       // the mixer read first: it can start on it
                from([&](int g, u64 a, u64 m) {
                    if (mix8(b)) pull(p.cs[l], xm8(p, n, lo(n.T, g)), r, xm8(c[g], n, lo(n.T, g)), g, m / (H * 2) * XD8, c[g].eS[l], l, true);
                    else pull(p.cs[l], p.xm + a, r, c[g].xm + a, g, m, c[g].eS[l], l, true);
                });
                CU(cudaEventRecord(p.eM[l], p.cs[l]));
                if (sc) from([&](int g, u64 a, u64 m) { pull(p.cs[l], p.xs + a, r, c[g].xs + a, g, m, c[g].eS[l], l, true); });
            }
            CU(cudaEventRecord(p.eD[l], p.cs[l]));
            mark(r, 1 + l, "reads in");
        });
        // a GEMM of 32 rows has work for a third of the SMs: it runs here, beside whatever the compute stream does
        if (which == 2 && b != (int)e.blocks.size()) cards([&](int r, Card& k, PfCard& p) {
            const bf16* x = p.xm + (u64)n.t0 * H;
            if (mix8(b)) {
                k_pf_unx8<<<n.T, 384, 0, p.cs[l]>>>(xm8(p, n, 0), p.xb + (u64)n.t0 * H);
                x = p.xb + (u64)n.t0 * H;
            }
            const Mat& db = lay(r, b).db;
            const int rows = db.rows;             // GDP: decay, beta; MQA: index key, head weights
            gemm<BR, P_RAW>(k, mk(db, x, H, n.T, p.db + (u64)n.t0 * DBR, rows), p.cs[l]);
            CU(cudaEventRecord(p.eB[l], p.cs[l]));
            mark(r, 1 + l, "decay beta, index key");
        });
    }
    void ready(const PfLane& n) { cards([&](int r, Card& k, PfCard& p) { CU(cudaStreamWaitEvent(k.s, p.eD[n.l], 0)); mark(r, 0, "idle: collective"); }); }

    // The first lane of a chunk starts with the mixer, whose read arrives first; the others with the router, so that the experts do not wait for it
    void s1(const PfLane& n, int b) {
        const Block& B = e.blocks[b];
        const bool first = n.l == 0 && B.ffn == 'E';
        if (first) cards([&](int r, Card& k, PfCard& p) { CU(cudaStreamWaitEvent(k.s, p.eM[n.l], 0)); mark(r, 0, "idle: mixer read"); });
        else ready(n);
        if (B.ffn == 'E' && !first) route_in(n, b);
        if (B.mqa) mqa(n, b); else cards([&](int r, Card& k, PfCard& p) { gdp(n, b, r, k, p); });
        if (first) ready(n), route_in(n, b);
    }
    void route_in(const PfLane& n, int b) {              // router rows and latents of all cards
        const int l = n.l, T = n.T;
        cards([&](int r, Card& k, PfCard& p) {
            PfG q = mk(k.L[b].rd, p.xs + (u64)n.t0 * H, H, T, p.ry[r] + (u64)n.t0 * RTR[r], RTR[r]);
            q.y2 = p.rz[r] + (u64)n.t0 * LATR, q.nr = RTR[r];
            gemm<BR, P_RD>(k, q);
            CU(cudaEventRecord(p.eR[l], k.s));
            mark(r, 0, "router, down");
        });
        cards([&](int r, Card&, PfCard& p) {
            for (int i = 1; i < NG; i++) {
                const int g = (r + i) % NG;
                CU(cudaStreamWaitEvent(p.cs[l], c[g].eR[l], 0));
                pull(p.cs[l], p.ry[g] + (u64)n.t0 * RTR[g], r, c[g].ry[g] + (u64)n.t0 * RTR[g], g, (u64)T * RTR[g] * 4, c[g].eR[l], l, true);
                pull(p.cs[l], p.rz[g] + (u64)n.t0 * LATR, r, c[g].rz[g] + (u64)n.t0 * LATR, g, (u64)T * LATR * 2, c[g].eR[l], l, true);
            }
            CU(cudaEventRecord(p.eG[l], p.cs[l]));
            mark(r, 1 + l, "router in");
        });
    }
    void gdp(const PfLane& n, int b, int r, Card& k, PfCard& p) {   // the GEMMs over the lane, the recurrence per conversation
        const Layer& L = k.L[b];
        const int T = n.T;
        int most = 0;
        for (auto& g : n.sg) most = std::max(most, g.T);
        const bf16* x = p.xm + (u64)n.t0 * H;
        PfCut a = cut(r);
        float *Y = a.get<float>((u64)T * YS), *o = a.get<float>((u64)T * GOR);
        bf16* xo = a.get<bf16>((u64)T * GOR);
        unsigned* z = a.get<unsigned>((u64)(most + GC - 1) / GC * GHC * PSW);
        const char* x8 = xm8(p, n, 0);
        const PfG g = mk(L.gdp, x, H, T, Y, YS);
        if (mix8(b)) dense8(k, g, x8, XD8, H); else if (e.cfg.gdp8) gemm<I8, P_RAW>(k, g); else gemm<BF, P_RAW>(k, g);
        mark(r, 0, "GDP q k v gate");
        CU(cudaStreamWaitEvent(k.s, p.eB[n.l], 0));
        mark(r, 0, "idle: decay beta");
        smem(r, (const void*)k_pf_prep, PF_PREP_SMEM);
        for (const PfSeg& s : n.sg) {                    // decay and beta rows of the lane lie at the stride of their GEMM (Layer::db.rows)
            const int o0 = s.t0 - n.t0, nc = (s.T + GC - 1) / GC;
            PfGdpP q{};
            q.y = Y + (u64)o0 * YS, q.db = p.db + (u64)n.t0 * DBR + (u64)o0 * L.db.rows, q.cw = L.cw, q.hist = e.ring(k, L, s.row), q.ea = L.ea, q.dt = L.dt, q.S = e.gdp_state(k, L, s.row), q.o = o + (u64)o0 * GOR, q.T = s.T, q.pos = s.pos;
            q.z = z;
            k_pf_prep<<<dim3(GHC, nc), PREP_W * 32, PF_PREP_SMEM, k.s>>>(q);
            ok();
            mark(r, 0, "GDP prep");
            constexpr int VS = 32;
            k_pf_scan<VS><<<GHC * 64 / VS, 320, 0, k.s>>>(q);
            ok();
            mark(r, 0, "GDP scan");
            k_pf_hist<<<grid(3 * NCONV, 256), 256, 0, k.s>>>(q.y, s.T, s.pos, (float*)q.hist);
            ok();
        }
        if (b + 1 == (int)e.blocks.size() && !e.cfg.mtp) return;   // the output of the last block is read by the MTP layer only
        for (const PfSeg& s : n.sg) {
            const int o0 = s.t0 - n.t0;
            k_pf_gate<<<s.T, GHC / 2 * 32, 0, k.s>>>(o + (u64)o0 * GOR, Y + (u64)o0 * YS, L.onw, s.T, xo + (u64)o0 * GOR, &k.ctl->bad[s.row], bad_at(b, 1));
        }
        ok();
        const PfG w = mk(L.wo, xo, GOR, T, p.part + (u64)n.t0 * H, H);
        if (e.cfg.gdp8) finish<I8, false>(r, k, w, n.t0); else finish<BF, false>(r, k, w, n.t0);
        mark(r, 0, "gate, wo");
    }
    // Index queries and keys, scores and selection (every card for its third of the tokens), their exchange beside the q, k, v projections, attention
    // Split cache: every card puts the rows of all cards together, layer by layer: its own cache and a copy of the peers' rows before the chunk (PfCard::rows), pulled while the blocks before
    // the layer run. The rows of the chunk itself every card computes anyway and writes to both places, so the lanes of a chunk share one fetch. From there on the kernels read the same values
    // as from a copy of the whole cache: the state does not differ by a bit.
    // Every conversation of the chunk has a piece of PfCard::rows (kvo, ixo), so their rows come in one fetch. Of the peers' K/V rows there is room for two windows in all, of the index rows
    // for the whole context. A chunk of one conversation that ends above two windows (wide) lets every lane pull its windows in turn, each after the peers have written the lane's own rows;
    // then only the owner writes K/V rows, and only whole windows come ahead of the layer.
    struct { int b = -1, id = 0, w[2] = {-1, -1}, upto[2] = {}; } have;   // the layer and chunk whose rows are in PfCard::rows; wide: the window in each place and its end
    std::vector<PfSeg> cur;                              // the conversations of the chunk at work
    std::vector<u64> kvo, ixo;                           // where their pieces start in PfCard::rows, rows of a peer
    int cend = 0, cid = 0;                               // the last position of the chunk: wide or not is decided by the chunk, for all its lanes; its number
    static bool wide(int end) { return end > 2 * KWIN; }
    int ring() const { return kv_held(0, std::min(e.cfg.ctx, 2 * KWIN)); }          // K/V rows of a peer that there is room for
    int room() const { return std::min(e.cfg.ctx, 2 * KWIN); }   // positions that the conversations of a chunk can have together (also with M5_KV=copy: setup() and run_chunk check the ring and two windows in both modes, review 7 M1)
    // the conversations of the next chunk: their rows from t0 on, in order; at most one if it ends above room()
    void setup(const std::vector<PfSeg>& sg) {
        MCHECK(!sg.empty() && sg[0].t0 == 0, "a chunk without rows");
        cur = sg, cid++, cend = 0, kvo.clear(), ixo.clear();
        u64 kv = 0, ix = 0;
        for (size_t i = 0; i < sg.size(); i++) {
            const PfSeg& s = sg[i];
            MCHECK(s.T > 0 && s.pos % GC == 0 && (!i || s.t0 == sg[i - 1].t0 + sg[i - 1].T) && s.t0 + s.T <= chunk, "conversation %d: %d rows from %d at position %d", s.row, s.T, s.t0, s.pos);
            kvo.push_back(kv), ixo.push_back(ix), cend = std::max(cend, s.pos + s.T);
            kv += (kv_held(0, s.pos + s.T) + 63) / 32 * 32, ix += (kv_held(0, s.pos + s.T) + 63) / 32 * 32;   // whole tiles, a spare one
        }
        MCHECK(sg.size() == 1 || (kv <= (u64)ring() && ix <= (u64)kv_held(0, e.cfg.ctx)), "%zu conversations of %d positions do not fit together", sg.size(), cend);
    }
    PfPieces pieces(int r, int b, int i, int win) const {   // of conversation i of the chunk, for the rows of that window (0: also of window 1); -1: no K/V rows of the peers
        const Card& k = e.c[r];
        PfPieces q{};
        char* at = c[r].rows;
        q.pg = k.pages(), q.seq = cur[i].row, q.own = k.split ? k.turn : 0, q.inv = k.L[b].kc.map;
        if (!k.split) { q.kv[0] = k.L[b].kv, q.ik[0] = k.L[b].ik; return q; }
        for (int g = 0; g < NG; g++) {
            const int t = kv_turn(g);
            q.kv[t] = g == r ? k.L[b].kv : win < 0 ? nullptr : at + ((long long)kvo[i] - (long long)(win / 2 * 2) * (KWIN / NG)) * (long long)k.kvb(), q.ik[t] = g == r ? k.L[b].ik : at + ring() * k.kvb() + ixo[i] * k.ixb();
            if (g != r) at += ring() * k.kvb() + kv_held(0, e.cfg.ctx) * k.ixb();
        }
        return q;
    }
    void rows_done() { cards([&](int, Card& k, PfCard& p) { CU(cudaEventRecord(p.eC, k.s)); }); }
    void after_rows(int r) {                               // on the copy stream of lane 0: what the cards were asked for before rows_done() is over
        CU(cudaStreamWaitEvent(c[r].cs[0], c[r].eC, 0));   // the layer before has read its rows
        for (int i = 1; i < NG; i++) CU(cudaStreamWaitEvent(c[r].cs[0], c[(r + i) % NG].eC, 0));   // the chunk before has written these
    }
    void kv_in(int r, int b, int i, int w, int to) {       // window w of the peers' K/V rows of conversation i, those before position `to`
        PfCard& p = c[r];
        const PfPieces q = pieces(r, b, i, w);
        for (int j = 1; j < NG; j++) {
            const int g = (r + j) % NG, t = kv_turn(g), from = w * (KWIN / NG);
            const Card& o = e.c[g];
            pull(p.cs[0], q.kv[t] + from * o.kvb(), r, o.L[b].kv, g, cur[i].row, from, kv_held(t, std::min(to, (w + 1) * KWIN)), o.kvb(), false, c[g].eC);
        }
        const int sl = w & 1;                            // the place of the window
        CU(cudaEventRecord(p.eV[sl], p.cs[0]));
        mark(r, 1, "K V rows in");
    }
    void fetch(int b) {                                    // the peers' rows before the chunk, on the copy stream of lane 0
        const bool wd = wide(cend);
        have.b = b, have.id = cid;
        rows_done();
        for (int w = 0; w < 2; w++) have.w[w] = !wd || (w + 1) * KWIN <= cur[0].pos ? w : -1, have.upto[w] = std::min(cur[0].pos, (w + 1) * KWIN);
        cards([&](int r, Card&, PfCard& p) {
            after_rows(r);
            if (cend > e.cfg.topk) {                         // the index first: it is needed first
                for (size_t i = 0; i < cur.size(); i++) {
                    const PfPieces q = pieces(r, b, (int)i, 0);
                    for (int j = 1; j < NG; j++) {
                        const int g = (r + j) % NG, t = kv_turn(g);
                        pull(p.cs[0], q.ik[t], r, e.c[g].L[b].ik, g, cur[i].row, 0, kv_held(t, cur[i].pos), e.c[g].ixb(), true, c[g].eC);   // whole tiles of 4: lanes start at multiples of 32
                    }
                }
                CU(cudaEventRecord(p.eI, p.cs[0]));
                mark(r, 1, "index rows in");
            }
            for (size_t i = 0; i < cur.size(); i++)
                for (int w = 0; w < 2; w++) if (have.w[w] == w && (!w || cur[i].pos > KWIN)) kv_in(r, b, (int)i, w, cur[i].pos);
        });
    }
    void window(int b, int w, int N) {                     // wide: window w has to come with all rows before N, unless it is there
        const int to = std::min(N, (w + 1) * KWIN);
        if (have.w[w & 1] == w && have.upto[w & 1] >= to) return;
        have.w[w & 1] = w, have.upto[w & 1] = to;
        rows_done();
        cards([&](int r, Card&, PfCard&) { after_rows(r), kv_in(r, b, 0, w, to); });
    }
    void fetch_next(int b) {                               // of the first attention layer from block b on
        while (b < (int)e.blocks.size() && !e.blocks[b].mqa) b++;
        if (e.cfg.kv_split && b < (int)e.blocks.size()) fetch(b);
    }
    static void put(Card& k, const PfKvP& p, const PfPieces& s, int T) {
        if (k.split) { if (k.raw) k_pf_kv<true, true><<<T, 160, 0, k.s>>>(p, s); else k_pf_kv<false, true><<<T, 160, 0, k.s>>>(p, s); }
        else if (k.raw) k_pf_kv<true><<<T, 160, 0, k.s>>>(p, s); else k_pf_kv<false><<<T, 160, 0, k.s>>>(p, s);
        ok();
    }
    static void expand(Card& k, int n0, int n, __half* K, __half* V, __half* I, __half* R, int part, const PfPieces& s) {
        const unsigned g = part == 1 ? grid((u64)n * 32, 256) : grid((u64)(n - n0 + 31) * 128, 256);
        if (k.split) { if (k.raw) k_pf_kvx<true, true><<<g, 256, 0, k.s>>>(n0, n, K, V, I, R, part, s); else k_pf_kvx<false, true><<<g, 256, 0, k.s>>>(n0, n, K, V, I, R, part, s); }
        else if (k.raw) k_pf_kvx<true><<<g, 256, 0, k.s>>>(n0, n, K, V, I, R, part, s); else k_pf_kvx<false><<<g, 256, 0, k.s>>>(n0, n, K, V, I, R, part, s);
        ok();
    }
    // A conversation of a lane: what its selection is like, the same on every card; fr, to: its tokens that card g selects; so: where they start in PfCard::so on card g
    struct PfSel { int o, N, cp, words, first, nw, cw, ww, tg, ng, lc; bool sel, cut3, pack, gath; u64 sb; int fr[NG], to[NG]; u64 so[NG]; };
    struct PfMqa { PfCut a; float* Y; bf16 *xq, *xo; std::vector<unsigned*> mask; std::vector<char*> in; };
    void mqa(const PfLane& n, int b) {
        const int l = n.l, T = n.T, fq = e.cfg.fp8_act, ns = (int)n.sg.size();
        const bool sp = e.cfg.kv_split, wd = sp && wide(cend);
        std::vector<PfSel> S(ns);
        u64 at[NG] = {};
        bool xch = false;                                // some conversation shares its selection over the cards
        for (int i = 0; i < ns; i++) {
            const PfSeg& s = n.sg[i];
            PfSel& x = S[i];
            x.o = s.t0 - n.t0, x.N = s.pos + s.T, x.cp = (x.N + 1023) / 1024 * 1024, x.words = x.cp / 32;
            x.first = std::max(0, std::min(s.T, e.cfg.topk - s.pos));   // tokens that see every row
            x.sel = x.first < s.T, x.cut3 = x.sel && share && x.N > SHARE_N, x.pack = x.words * 4 > SPK && s.pos >= gs;   // pack: selections only as lists of rows
            x.sb = x.pack ? SPK : x.words * 4;           // bytes of a selection on the link
            x.nw = (x.N + KWIN - 1) / KWIN, x.cw = std::min(x.cp, KWIN), x.ww = x.pack ? x.cw / 32 : x.words;   // windows, rows of the largest, words of its mask
            x.tg = std::min(s.T, std::max(0, gs - s.pos)), x.ng = (s.T - x.tg + PG - 1) / PG, x.lc = (std::min({x.N, KWIN, PG * e.cfg.topk}) + 63) / 32 * 32;   // tokens from tg on: gathered form
            x.gath = x.tg < s.T && x.sel;
            MCHECK((x.nw == 1 || x.pack) && x.N <= cend, "%d tokens under masks, chunk end %d", x.N, cend);
            for (int g = 0; g < NG; g++) {
                x.fr[g] = x.cut3 ? x.first + lo(s.T - x.first, g) : x.first, x.to[g] = x.cut3 ? x.first + lo(s.T - x.first, g + 1) : s.T;
                x.so[g] = at[g];
                if (x.cut3) at[g] += (x.to[g] - x.fr[g]) * x.sb;
            }
            xch |= x.cut3;
        }
        for (int g = 0; g < NG; g++) MCHECK(at[g] <= sob, "own selections of %llu bytes", (unsigned long long)at[g]);
        PfMqa q[NG];
        if (sp && (have.b != b || have.id != cid)) fetch(b);
        cards([&](int r, Card& k, PfCard& p) {
            const Layer& L = k.L[b];
            const int nh = NHQ[r], ld = nh * 256 + 512;
            PfCut a = cut(r);
            float *Y = a.get<float>((u64)T * ld), *db = p.db + (u64)n.t0 * DBR, *yi = a.get<float>((u64)T * 512);
            bf16 *xq = a.get<bf16>((u64)T * H), *xi = a.get<bf16>((u64)T * H), *xo = a.get<bf16>((u64)T * nh * 256);
            const bf16* x = p.xm + (u64)n.t0 * H;
            k_pf_mqa_in<<<T, 384, 0, k.s>>>(x, L.qw, L.qb, fq, xq, xi);
            ok();
            CU(cudaStreamWaitEvent(k.s, p.eB[l], 0));
            mark(r, 0, "idle: index key");
            PfMqa& y = q[r];
            for (int i = 0; i < ns; i++) {
                const PfSel& s = S[i];
                put(k, PfKvP{Y + (u64)s.o * ld, db + (u64)s.o * DBR, L.kw, L.kb, nh, ld, n.sg[i].pos, 1}, pieces(r, b, seg(n, i), wd ? -1 : 0), n.sg[i].T);
                y.mask.push_back(s.pack ? nullptr : a.get<unsigned>((u64)n.sg[i].T * s.words)), y.in.push_back(s.pack ? a.get<char>((u64)n.sg[i].T * SPK) : nullptr);
            }
            const PfCut keep = a;                        // what follows in the arena is free again after the selection, conversation by conversation
            bool any = false;
            for (auto& s : S) any |= s.sel;
            if (any) gemm<F8, P_RAW>(k, mk(L.iq, xi, H, T, yi, 512));
            if (sp && any) { CU(cudaStreamWaitEvent(k.s, p.eI, 0)); mark(r, 0, "idle: index rows"); }
            for (int i = 0; i < ns; i++) {
                const PfSel& s = S[i];
                const PfSeg& g = n.sg[i];
                PfCut z = keep;
                float* sc = nullptr;
                unsigned* ms = nullptr;                  // pack: the masks of a batch, until they are lists
                if (s.sel) {
                    __half* I = z.get<__half>((u64)s.cp * 128);
                    expand(k, 0, s.N, nullptr, nullptr, I, nullptr, 1, pieces(r, b, seg(n, i), 0));
                    mark(r, 0, "MQA index");
                    const int sr = score_rows(s.cp);
                    sc = z.get<float>((u64)sr * s.cp);
                    if (s.pack) ms = z.get<unsigned>((u64)sr * s.words);
                    for (int t = s.fr[r], m; t < s.to[r]; t += m) {
                        m = std::min(sr, s.to[r] - t);
                        const PfScoreP sq{yi + (u64)(s.o + t) * 512, db + (u64)(s.o + t) * 132, I, sc, m, g.pos + t, fq, s.cp};
                        k_pf_score<<<dim3(grid(m, 64), grid(g.pos + t + m, 1024)), 128, 0, k.s>>>(sq);
                        ok();
                        mark(r, 0, "MQA scores");
                        k_pf_select<<<m, 256, 0, k.s>>>(PfSelP{sc, s.pack ? ms : y.mask[i] + (u64)t * s.words, g.pos + t, s.cp, e.cfg.topk, s.words});
                        if (s.pack) k_pf_selpack<<<m, 256, 0, k.s>>>(ms, s.words, s.cut3 ? p.so[l] + s.so[r] + (u64)(t - s.fr[r]) * SPK : y.in[i] + (u64)t * SPK);
                        ok();
                        mark(r, 0, "MQA select");
                    }
                }
                if (s.first) k_pf_select<<<s.first, 256, 0, k.s>>>(PfSelP{nullptr, y.mask[i], g.pos, s.cp, e.cfg.topk, s.words});
                ok();
                p.mask = s.pack ? ms : y.mask[i], p.sc = sc;
                if (const int m = s.to[r] - s.fr[r]; s.cut3 && m && !s.pack) CU(cudaMemcpyAsync(p.so[l] + s.so[r], y.mask[i] + (u64)s.fr[r] * s.words, m * s.sb, cudaMemcpyDeviceToDevice, k.s));
            }
            CU(cudaEventRecord(p.eH[l], k.s));
            y.a = keep, y.Y = Y, y.xq = xq, y.xo = xo;
        });
        if (!share) return;                              // a check reads the scores and the masks now
        if (xch) cards([&](int r, Card&, PfCard& p) {
            CU(cudaStreamWaitEvent(p.cs[l], p.eH[l], 0));   // its own compute stream may still use these bytes of the arena for the step before
            for (int j = 1; j < NG; j++) {
                const int g = (r + j) % NG;
                CU(cudaStreamWaitEvent(p.cs[l], c[g].eH[l], 0));
                for (int i = 0; i < ns; i++) if (const PfSel& s = S[i]; s.cut3)
                    pull(p.cs[l], s.pack ? q[r].in[i] + s.fr[g] * s.sb : (char*)(q[r].mask[i] + (u64)s.fr[g] * s.words), r, c[g].so[l] + s.so[g], g, (s.to[g] - s.fr[g]) * s.sb, c[g].eH[l], l);
            }
            CU(cudaEventRecord(p.eJ[l], p.cs[l]));
            mark(r, 1 + l, "selections in");
        });
        cards([&](int r, Card& k, PfCard& p) {
            const Layer& L = k.L[b];
            const int nh = NHQ[r], ld = nh * 256 + 512;
            gemm<F8, P_RAW>(k, mk(L.gdp, q[r].xq, H, T, q[r].Y, ld));
            for (int i = 0; i < ns; i++) put(k, PfKvP{q[r].Y + (u64)S[i].o * ld, nullptr, L.kw, L.kb, nh, ld, n.sg[i].pos, 2}, pieces(r, b, seg(n, i), wd ? -1 : 0), n.sg[i].T);
        });
        bool waited = false;                             // for the selections of the peers
        for (int i = 0; i < ns; i++) {
            const PfSel& s = S[i];
            const PfSeg& g = n.sg[i];
            struct { __half *K, *V, *VR; int *idx, *nt; unsigned short* tm; unsigned* mask; float* st; } z[NG];
            cards([&](int r, Card&, PfCard&) {
                PfCut a = q[r].a;
                z[r].K = a.get<__half>((u64)s.cw * 256), z[r].V = s.tg || !s.gath ? a.get<__half>((u64)s.cw * 256) : nullptr, z[r].VR = s.gath ? a.get<__half>((u64)s.cw * 256) : nullptr;
                if (s.gath) z[r].idx = a.get<int>((u64)s.ng * s.lc), z[r].nt = a.get<int>(s.ng), z[r].tm = a.get<unsigned short>((u64)s.ng * s.lc);
                z[r].mask = s.pack ? a.get<unsigned>((u64)g.T * s.ww) : q[r].mask[i];
                z[r].st = s.nw > 1 ? a.get<float>((u64)s.ng * NHQ[r] * 32 * 132) : nullptr;
            });
            for (int w = 0; w < s.nw; w++) {
                const int r0 = w * KWIN, r1 = std::min(s.N, r0 + KWIN);
                if (wd) window(b, w, s.N);
                if (wd && !w) window(b, 1, s.N);
                cards([&](int r, Card& k, PfCard& p) {
                    if (const int sl = w & 1; sp && r0 < g.pos + (wd ? g.T : 0)) { CU(cudaStreamWaitEvent(k.s, p.eV[sl], 0)); mark(r, 0, "idle: K V rows"); }
                    expand(k, r0, r1, z[r].K, z[r].V, nullptr, z[r].VR, 2, pieces(r, b, seg(n, i), w));
                    mark(r, 0, "MQA q k v");
                });
                if (wd && w + 2 < s.nw) window(b, w + 2, s.N);   // the expansion was the last to read the place
                cards([&](int r, Card& k, PfCard& p) {
                    const int nh = NHQ[r], ld = nh * 256 + 512;
                    if (xch && !waited) { CU(cudaStreamWaitEvent(k.s, p.eJ[l], 0)); mark(r, 0, "idle: selections"); }
                    for (int h = 0; h < NG && s.pack; h++) if (s.to[h] > s.fr[h]) k_pf_selunpack<<<s.to[h] - s.fr[h], 256, 0, k.s>>>(h == r ? p.so[l] + s.so[r] : q[r].in[i] + s.fr[h] * s.sb, r0, s.ww, z[r].mask + (u64)s.fr[h] * s.ww);
                    ok();
                    p.mask = z[r].mask;
                    const PfAttnP at{q[r].Y + (u64)s.o * ld, ld, nh, s.gath ? s.tg : g.T, g.pos, s.ww, fq, z[r].mask, z[r].K, z[r].V, q[r].xo + (u64)s.o * nh * 256, &k.ctl->bad[g.row], bad_at(b, 1)};
                    smem(r, (const void*)k_pf_attn, 65536);
                    if (at.T) k_pf_attn<<<grid((u64)grid(at.T, 16) * nh, 8), 256, 65536, k.s>>>(at);
                    if (s.gath) {
                        PfAttnP u = at;
                        k_pf_lists<<<s.ng, 256, 0, k.s>>>(PfListP{z[r].mask + (u64)s.tg * s.ww, z[r].idx, z[r].tm, z[r].nt, g.T - s.tg, s.ww, s.lc});
                        mark(r, 0, "MQA lists");
                        u.q += (u64)s.tg * ld, u.out += (u64)s.tg * nh * 256, u.T = g.T - s.tg;
                        smem(r, (const void*)k_pf_attn_g<false>, 65536), smem(r, (const void*)k_pf_attn_g<true>, 65536);
                        const PfAttnG f{u, z[r].VR, z[r].idx, z[r].tm, z[r].nt, s.lc, z[r].st, !w, w + 1 == s.nw};
                        if (s.nw > 1) k_pf_attn_g<true><<<s.ng, nh * 32, 65536, k.s>>>(f); else k_pf_attn_g<false><<<s.ng, nh * 32, 65536, k.s>>>(f);
                    }
                    ok();
                    mark(r, 0, "MQA attention");
                });
                waited |= xch;
            }
        }
        cards([&](int r, Card& k, PfCard& p) {
            finish<F8, false>(r, k, mk(k.L[b].wo, q[r].xo, NHQ[r] * 256, T, p.part + (u64)n.t0 * H, H), n.t0);
            mark(r, 0, "MQA wo");
        });
    }
    static int seg(const PfLane& n, int i) { return n.sg[i].ci; }
    // n: the rows the experts take together, a lane or the whole chunk; ln: the lanes in it, each with a latent exchange of its own
    void s2(const PfLane& n, int b) { s2(n, b, {n}); }
    void s2(const PfLane& n, int b, const std::vector<PfLane>& ln) {
        const int T = n.T, N = T * TOPK;
        cards([&](int r, Card& k, PfCard& p) {
            const Layer& L = k.L[b];
            PfCut a = cut(r);
            const bool i8 = L.lo1 != nullptr;            // half the bytes: latents and w1's output in 8 bits, w2's output in bf16
            bf16 *lat = a.get<bf16>((u64)T * LAT / (i8 ? 2 : 1)), *a1 = a.get<bf16>(i8 ? (u64)N * EX8 / 2 : (u64)N * ER[r]);
            float *o2 = a.get<float>((u64)N * LAT / (i8 ? 2 : 1)), *ew = a.get<float>(N), *w = a.get<float>(N), *ls = a.get<float>(T);
            unsigned char* ye = a.get<unsigned char>((u64)N * 16);
            int *ids = a.get<int>(N), *row = a.get<int>(N), *inv = a.get<int>(N), *ul = a.get<int>(3 * (N / PF_TOK + NEXP)), *nu = a.get<int>(1);
            p.picked = ids;
            for (auto& q : ln) CU(cudaStreamWaitEvent(k.s, p.eG[q.l], 0));
            mark(r, 0, "idle: router");
            PfRouteP q{};
            for (int g = 0; g < NG; g++) q.y[g] = p.ry[g] + (u64)n.t0 * RTR[g], q.z[g] = p.rz[g] + (u64)n.t0 * LATR;
            q.bias = L.bias, q.kmin = k.kmin, q.kscale = k.kscale, q.lat = lat, q.ids = ids, q.ew = ew, q.lat8 = i8 ? (char*)lat : nullptr, q.ls = ls, q.T = T;
            k_pf_route<<<grid(T, 8), 256, 0, k.s>>>(q);
            k_pf_plan<<<1, 1024, 0, k.s>>>(ids, ew, N, row, w, inv, ul, nu, r == 0 ? L.hits : nullptr);
            ok();
            mark(r, 0, "route");
            PfG g1 = mk(L.ew1, lat, LAT, 0, a1, ER[r]), g2 = mk(L.ew2, a1, ER[r], 0, o2, LAT);
            g1.estride = L.ew1.bytes(), g2.estride = L.ew2.bytes(), g1.xi = row, g1.ew = w;
            for (PfG* g : {&g1, &g2}) g->ul = ul, g->nu = nu, g->units = N / PF_TOK + NEXP;
            if (i8) experts8(r, k, g1, g2, L, N, (const char*)lat, ls, (char*)a1, ye);
            else {
                gemm<F4, P_EXP>(k, g1);
                mark(r, 0, "expert w1");
                gemm<F4C, P_RAW>(k, g2);
                mark(r, 0, "expert w2");
            }
            const unsigned sg = grid((u64)T * LAT / 4, 256);
            if (i8) k_pf_sum10<<<sg, 256, 0, k.s>>>((const bf16*)o2, inv, T, p.lp + (u64)n.t0 * LAT); else k_pf_sum10<<<sg, 256, 0, k.s>>>(o2, inv, T, p.lp + (u64)n.t0 * LAT);
            ok();
            for (auto& q : ln) CU(cudaEventRecord(p.eL[q.l], k.s));
            mark(r, 0, "expert sum");
        });
        for (auto& q : ln) latents(q, b, p_at(n), T, ln[0].l);
    }
    static u64 p_at(const PfLane& n) { return (u64)n.t0 * LAT; }
    void latents(const PfLane& n, int b, u64 base, int all, int first) {   // base, all: where the experts left their sums, and the rows they took together
        const int l = n.l, T = n.T, t1 = n.t0 - (int)(base / LAT);
        auto lsum = [&](int g, int r) { return (const float*)(c[g].lp + base + ((u64)r * all + t1) * LATR); };
        for (int i = 1; i < NG; i++) for (int r = 0; r < NG; r++) offer(lsum((r + i) % NG, r), (r + i) % NG, r, (u64)T * LATR * 4, c[(r + i) % NG].eL[l], l);
        cards([&](int r, Card& k, PfCard& p) {           // latent sum by columns: card r owns 256 of 768
            const float* q[NG];
            CU(cudaStreamWaitEvent(p.cs[l], p.eL[l], 0));
            if (first != l) CU(cudaStreamWaitEvent(p.cs[l], p.eZ[first], 0));   // one lane after the other: the first one is needed first
            for (int i = 0; i < NG; i++) {
                const int g = (r + i) % NG;
                const float* s = lsum(g, r);
                q[g] = s;
                if (!i) continue;
                float* d = p.lr + (u64)n.t0 * (NG - 1) * LATR + (u64)(i - 1) * T * LATR;
                CU(cudaStreamWaitEvent(p.cs[l], c[g].eL[l], 0));
                pull(p.cs[l], d, r, s, g, (u64)T * LATR * 4, c[g].eL[l], l);
                q[g] = d;
            }
            k_pf_lat<<<grid(T, 8), 256, 0, p.cs[l]>>>(q[0], q[1], NG == 3 ? q[NG - 1] : nullptr, k.L[b].lnw + r * LATR, p.lx + (u64)n.t0 * LATR, p.ss[r] + n.t0, T);
            ok();
            CU(cudaEventRecord(p.eQ[l], p.cs[l]));
        });
        cards([&](int r, Card&, PfCard& p) {
            for (int i = 1; i < NG; i++) {
                const int g = (r + i) % NG;
                CU(cudaStreamWaitEvent(p.cs[l], c[g].eQ[l], 0));
                pull(p.cs[l], p.ss[g] + n.t0, r, c[g].ss[g] + n.t0, g, (u64)T * 4, c[g].eQ[l], l, true);
            }
            CU(cudaEventRecord(p.eZ[l], p.cs[l]));
            mark(r, 1 + l, "latents in");
        });
    }
    void s3(const PfLane& n, int b) {
        const Block& B = e.blocks[b];
        const int T = n.T;
        ready(n);
        cards([&](int r, Card& k, PfCard& p) {
            const Layer& L = k.L[b];
            PfCut a = cut(r);
            const int W = L.s1.rows;
            bf16* as = a.get<bf16>((u64)T * W);
            float* part = p.part + (u64)n.t0 * H;
            PfG q = mk(L.s1, p.xf + (u64)n.t0 * H, H, T, as, W);
            q.fq = e.cfg.fp8_act;
            gemm<F8, P_FP8>(k, q);
            mark(r, 0, B.ffn == 'E' ? "shared w1" : "dense w1");
            if (B.ffn == 'E' && probe) gemm<F8, P_RAW>(k, mk(L.s2, as, W, T, part, H));
            else if (B.ffn == 'E') {                     // with latent up
                CU(cudaStreamWaitEvent(k.s, p.eZ[n.l], 0));
                mark(r, 0, "idle: latents");
                PfG u = mk(L.s2, as, W, T, part, H);
                for (int g = 0; g < NG; g++) u.ts[g] = p.ss[g] + n.t0;
                u.tn = LAT, u.w2 = L.up.p, u.nb2 = L.up.nb, u.x2 = p.lx + (u64)n.t0 * LATR;
                if (e.cfg.link16) u.y = p.pk + (u64)n.t0 * LK16, gemm<F8, P_RAW16, true>(k, u); else gemm<F8, P_RAW, true>(k, u);
                mark(r, 0, "shared w2, latent up");
            } else {                                     // w2 is stored as two column halves, one below the other
                PfG u = mk(L.s2, as, W, T, part, H);
                u.rows = H;
                gemm<F8, P_RAW>(k, u);
                u.w += L.s2.bytes() / 2, u.x += DFR / 2;
                finish<F8, true>(r, k, u, n.t0);
                mark(r, 0, "dense w2");
            }
        });
        if (!probe || B.ffn != 'E') return;
        sync(), probe();                                 // the check: the shared expert alone, then latent up on top
        cards([&](int r, Card& k, PfCard& p) {
            CU(cudaStreamWaitEvent(k.s, p.eZ[n.l], 0));
            mark(r, 0, "idle: latents");
            PfG u = mk(k.L[b].up, p.lx + (u64)n.t0 * LATR, LATR, T, p.part + (u64)n.t0 * H, H);
            for (int g = 0; g < NG; g++) u.ts[g] = p.ss[g] + n.t0;
            u.tn = LAT;
            finish<BR, true>(r, k, u, n.t0);
            mark(r, 0, "latent up");
        });
    }
    // The MTP cache. Row i: the head input of token i and the embedding of token i + 1 through mtp_linear (an input column third per card), a collective into the empty streams,
    // then K, V and index key of the layer's mixer. Nothing else of the layer is needed
    void mtp_in(const PfLane& n) {
        const int T = n.T;
        ready(n);
        cards([&](int r, Card& k, PfCard& p) {
            PfCut a = cut(r);
            bf16* x = a.get<bf16>((u64)T * MTC);
            k_pf_mtp_in<<<T, 384, 0, k.s>>>(e.emb, p.nx + n.t0, p.xm + (u64)n.t0 * H, e.mx[r].ne, e.mx[r].nh, r * MTC, e.cfg.fp8_act, x);
            ok();
            finish<F8, false>(r, k, mk(e.mx[r].lin, x, MTC, T, p.part + (u64)n.t0 * H, H), n.t0);
            mark(r, 0, "MTP linear");
        });
    }
    void mtp_kv(const PfLane& n) {
        const int T = n.T;
        ready(n);
        cards([&](int r, Card& k, PfCard& p) {
            const Layer& L = e.mt[r].L[0];
            PfCut a = cut(r);
            float* Y = a.get<float>((u64)T * 512);
            bf16 *xq = a.get<bf16>((u64)T * H), *xi = a.get<bf16>((u64)T * H);
            k_pf_mqa_in<<<T, 384, 0, k.s>>>(p.xm + (u64)n.t0 * H, L.qw, L.qb, e.cfg.fp8_act, xq, xi);
            ok();
            Mat kv = L.gdp;                              // its last 512 rows: K, V
            kv.rows = 512, kv.p += (u64)(NHQ[r] * 16) * kv.tile();
            gemm<F8, P_RAW>(k, mk(kv, xq, H, T, Y, 512));
            CU(cudaStreamWaitEvent(k.s, p.eB[n.l], 0));
            for (const PfSeg& g : n.sg) {
                const int o0 = g.t0 - n.t0;
                const PfKvP q{Y + (u64)o0 * 512, p.db + (u64)g.t0 * DBR, L.kw, L.kb, 0, 512, g.pos, 3};
                PfPieces s{};                            // split: only the rows that this card holds
                s.pg = k.pages(), s.seq = g.row, s.own = k.split ? k.turn : 0, s.kv[s.own] = L.kv, s.ik[s.own] = L.ik, s.inv = L.kc.map;
                put(k, q, s, g.T);
            }
            mark(r, 0, "MTP K V");
        });
    }
    // the rows of a chunk: ids [rows], nx: the token after each (0: ids has one more), the conversations as setup() takes them
    void start(const std::vector<PfSeg>& sg, const int* ids, const int* nx = nullptr) {
        setup(sg);
        for (auto& v : outs) for (Out& o : v) o.offers.clear(), std::fill(o.open, o.open + OSLOTS, 0);   // of a chunk that an error ended
        const int T = sg.back().t0 + sg.back().T;
        std::vector<int> rs(T);
        for (const PfSeg& g : sg) std::fill(rs.begin() + g.t0, rs.begin() + g.t0 + g.T, g.row);
        cards([&](int, Card& k, PfCard& p) {
            CU(cudaMemcpyAsync(p.ids, ids, (size_t)T * 4, cudaMemcpyHostToDevice, k.s));
            CU(cudaMemcpyAsync(p.nx, nx ? nx : ids + 1, (size_t)T * 4, cudaMemcpyHostToDevice, k.s));
            CU(cudaMemcpyAsync(p.rs, rs.data(), (size_t)T * 4, cudaMemcpyHostToDevice, k.s));
            CU(cudaStreamSynchronize(k.s));             // rs lives on the stack
        });
    }
    void start(int T, const int* ids, int pos = 0, int row = 0) { start({{0, T, pos, row}}, ids); }
    // Lanes of the chunk set up last: one conversation is cut into whole GEMM units per lane, whole GDP chunks where they would not fit; several are cut
    // at whole GDP chunks of a conversation, near equal lanes
    std::vector<PfLane> lanes() const {
        const int T = cur.back().t0 + cur.back().T;
        int k = std::max((T + cap - 1) / cap, std::min(NLN, std::max(1, T / lane_min)));
        std::vector<int> cuts;
        if (cur.size() == 1) {
            int a = ((T + k - 1) / k + PF_TOK - 1) / PF_TOK * PF_TOK;
            if (a > cap || T < k * PF_TOK) a = ((T + k - 1) / k + GC - 1) / GC * GC;
            for (int t = a; t < T; t += a) cuts.push_back(t);
        } else for (int j = 1; j < k; j++) {
            const int x = (int)((long long)T * j / k);
            for (const PfSeg& g : cur) if (x >= g.t0 && x < g.t0 + g.T) {
                int y = g.t0 + std::min(g.T, (x - g.t0 + GC - 1) / GC * GC);
                if (y - (cuts.empty() ? 0 : cuts.back()) > cap) y = g.t0 + (x - g.t0) / GC * GC;
                if (y > (cuts.empty() ? 0 : cuts.back()) && y < T) cuts.push_back(y);
            }
        }
        cuts.push_back(T);
        std::vector<PfLane> v;
        for (int t = 0; int z : cuts) {
            PfLane n{(int)v.size(), t, z - t, 0, 0, {}};
            for (size_t i = 0; i < cur.size(); i++) {
                const PfSeg& g = cur[i];
                const int a = std::max(t, g.t0), y = std::min(z, g.t0 + g.T);
                if (a < y) n.sg.push_back({a, y - a, g.pos + a - g.t0, g.row, (int)i});
            }
            n.pos = n.sg[0].pos, n.row = n.sg[0].row;
            MCHECK(n.T <= cap, "lane of %d rows, %d allowed", n.T, cap);
            v.push_back(std::move(n)), t = z;
        }
        MCHECK((int)v.size() <= NLN, "%zu lanes", v.size());
        return v;
    }
    std::vector<PfLane> lanes(int T, int pos, int row) { setup({{0, T, pos, row}}); return lanes(); }
    PfLane whole(int T, int pos, int row) { setup({{0, T, pos, row}}); return {0, 0, T, pos, row, {{0, T, pos, row, 0}}}; }   // one lane, for the checks
    // one chunk of the conversations set up by start()
    void run_chunk() {
        const int nb = (int)e.blocks.size(), last = e.cfg.mtp ? nb : nb - 1;   // blocks below `last` run in full
        const auto ln = lanes();
        const int T = ln.back().t0 + ln.back().T;
        MCHECK(cur.size() == 1 || !wide(cend), "a chunk above two windows holds one conversation");
        fetch_next(0);
        for (auto& n : ln) coll(n, nullptr, 0, 2, 0);
        for (int b = 0; b < nb; b++) {
            if (prof) kind = std::string(" ") + (e.blocks[b].mqa ? '*' : 'M') + (e.blocks[b].ffn ? e.blocks[b].ffn : ' ');
            const bool ffn = e.blocks[b].ffn, moe = e.blocks[b].ffn == 'E', whole = moe && e.cfg.exp8 && ln.size() > 1;
            for (auto& n : ln) {                         // all mixers first: the collective of a lane has the next lane's beside it
                s1(n, b);
                if (e.blocks[b].mqa && &n == &ln.back()) fetch_next(b + 1);
                if (b < last) coll(n, &Layer::wmix, b, ffn ? 1 : 2, ffn ? b : b + 1);
            }
            if (b < last && ffn) {
                if (whole) s2(PfLane{0, 0, T, 0, 0, {}}, b, ln);   // the experts take all lanes: fuller units, the weights are read once
                for (auto& n : ln) {
                    if (moe && !whole) s2(n, b);
                    s3(n, b);
                    coll(n, &Layer::wffn, b, 2, b + 1);
                }
            }
            beat();
        }
        if (!e.cfg.mtp) return;
        if (prof) kind.clear();
        for (auto& n : ln) mtp_in(n), coll(n, &Layer::wmix, nb + 1, 2, nb + 1);
        for (auto& n : ln) mtp_kv(n);
        beat();
    }
    // polls until done(r) holds for every card. An error on any card, or STALL_S without that, ends the wait for all of them
    template <class F> void await(F done) {
        const double t0 = now_s();
        auto idle = [](cudaStream_t s) { const cudaError_t q = cudaStreamQuery(s); return q == cudaErrorNotReady ? cudaSuccess : q; };
        for (;;) {
            std::string late, err;
            for (int r = 0; r < NG; r++) {
                e.c[r].use();
                cudaError_t x = idle(e.c[r].s);
                for (int l = 0; l < NLN && !x; l++) x = idle(c[r].cs[l]);
                for (auto h = hops.begin(); zc && h != hops.end() && !x; ++h) if (h->first.second == r) x = idle(h->second.s);   // kernels run there too: their errors, and WDDM submits what is held back
                for (int l = 0; l < NLN && !x; l++) if (outs[r][l].s) x = idle(outs[r][l].s);
                if (x) err += (err.empty() ? "card " : ", card ") + std::to_string(r) + " stopped: " + cudaGetErrorString(x);
                if (!done(r)) late += (late.empty() ? "" : ", ") + std::to_string(r);
            }
            if (err.empty() && late.empty()) return;
            e.dead = !err.empty() || now_s() - t0 > STALL_S;
            MCHECK(err.empty(), "%s; restart the process", err.c_str());
            MCHECK(!e.dead, "cards %s finished nothing for %g s; restart the process", late.c_str(), STALL_S);
            std::this_thread::sleep_for(std::chrono::microseconds(50));
        }
    }
    static bool past(cudaEvent_t v) { return cudaEventQuery(v) != cudaErrorNotReady; }   // an error shows on the streams
    void beat() {
        cards([&](int r, Card& k, PfCard&) { CU(cudaEventRecord(eB[r][beats % Q], k.s)); });
        if (++beats >= Q) await([&](int r) { return past(eB[r][beats % Q]); });
    }
    void sync() {
        await([&](int r) {
            bool done = cudaStreamQuery(e.c[r].s) != cudaErrorNotReady;
            for (cudaStream_t x : c[r].cs) done &= cudaStreamQuery(x) != cudaErrorNotReady;
            return done;
        });
    }
    void report(double secs);
    void bench();
    void bench8(int b);
    bool check_select(int n);
};

double Engine::prefill_prompts(const std::vector<std::vector<int>>& prompts) {
    Impl& e = *m;
    reset(prompts);
    size_t n = prompts[0].size();
    for (auto& p : prompts) n = std::min(n, p.size());
    const int k = (int)n - 1;                            // rows every prompt has before its last token; longer ones go on token by token
    if (!k) return 0;
    double s = 0;
    for (size_t i = 0; i < prompts.size(); i++) s += prefill((int)i, std::vector<int>(prompts[i].begin(), prompts[i].begin() + k), 0, prompts[i][k]);
    unsigned pos0[MAXR] = {}, tok0[MAXR] = {}, nf[MAXR] = {};
    for (size_t i = 0; i < prompts.size(); i++) pos0[i] = k, tok0[i] = prompts[i][k], nf[i] = (unsigned)prompts[i].size();
    for (Card& c : e.c) { c.use(); e.sync_ctl(c, pos0, tok0, nf); CU(cudaDeviceSynchronize()); }
    e.pos = k;
    e.spos.assign(e.cfg.seqs, k);
    e.maybe_promote(k * (int)prompts.size(), k >= 64);
    if (e.pf->prof) e.pf->report(s);
    return s;
}
double Engine::prefill_each(const std::vector<std::vector<int>>& prompts) {
    Impl& e = *m;
    reset(prompts);
    double s = 0;
    unsigned pos0[MAXR] = {}, tok0[MAXR] = {}, nf[MAXR] = {};
    for (size_t i = 0; i < prompts.size(); i++) {
        const int k = (int)prompts[i].size() - 1;
        if (k) s += prefill((int)i, std::vector<int>(prompts[i].begin(), prompts[i].begin() + k), 0, prompts[i][k]);
        pos0[i] = e.spos[i] = k, tok0[i] = prompts[i][k], nf[i] = (unsigned)prompts[i].size();
    }
    for (Card& c : e.c) { c.use(); e.sync_ctl(c, pos0, tok0, nf); CU(cudaDeviceSynchronize()); }
    e.apart = true;
    e.maybe_promote(0, true);
    return s;
}
double Engine::prefill_more(int seq, const int* toks, int n, int next) {
    Impl& e = *m;
    MCHECK(seq >= 0 && seq < e.cfg.seqs && n > 0 && !e.last.open && !e.sbad[seq], "a prompt of %d tokens for sequence %d", n, seq);
    const int pos = e.spos[seq];
    MCHECK(pos % GC == 0, "a prefill from position %d, not a multiple of %d", pos, GC);
    double t;
    try { t = prefill(seq, std::vector<int>(toks, toks + n), pos, next); }
    catch (...) { e.sbad[seq] = bad_at(0, 0); throw; }       // its state is neither the old nor the new one
    e.spos[seq] = pos + n;
    e.maybe_promote(n, n >= 64);
    return t;
}
std::vector<unsigned> Engine::prefill_multi(const std::vector<Piece>& v) {
    Impl& e = *m;
    e.alive();
    MCHECK(e.pf && !e.last.open, "no prefill buffers (chunk 0), or a step is open");
    std::vector<PfSeg> sg;
    std::vector<int> ids, nx;
    std::set<int> seen;
    for (const Piece& x : v) {
        const int s = x.seq, pos = s >= 0 && s < e.cfg.seqs ? e.spos[s] : 0;
        MCHECK(s >= 0 && s < e.cfg.seqs && seen.insert(s).second && !e.sbad[s] && x.n > 0 && pos % GC == 0, "a piece of %d tokens for sequence %d at position %d", x.n, s, pos);
        MCHECK(pos + x.n <= std::min(e.cfg.ctx, (int)e.pages[s].size() * KVPG), "sequence %d: %d tokens from position %d, %zu pages", s, x.n, pos, e.pages[s].size());
        sg.push_back({(int)ids.size(), x.n, pos, s});
        ids.insert(ids.end(), x.toks, x.toks + x.n), nx.insert(nx.end(), x.toks + 1, x.toks + x.n), nx.push_back(x.next);
    }
    MCHECK(!sg.empty() && (int)ids.size() <= e.pf->chunk, "%zu rows, a chunk holds %d", ids.size(), e.pf->chunk);
    e.sync_all();
    for (Card& c : e.c) { c.use(); for (const PfSeg& g : sg) CU(cudaMemsetAsync(&c.ctl->bad[g.row], 0, 4, c.s)); CU(cudaStreamSynchronize(c.s)); }
    e.pf->have.b = -1;
    try {
        e.pf->start(sg, ids.data(), nx.data());
        e.pf->run_chunk();
    } catch (...) {
        if (!e.dead) e.pf->sync();
        throw;
    }
    e.pf->sync();
    std::vector<unsigned> bad(sg.size());
    for (Card& c : e.c) {
        c.use();
        for (size_t i = 0; i < sg.size(); i++) { unsigned x; CU(cudaMemcpy(&x, &c.ctl->bad[sg[i].row], 4, cudaMemcpyDeviceToHost)); if (!bad[i]) bad[i] = x; }
    }
    int tot_pf = 0;
    for (size_t i = 0; i < sg.size(); i++) {
        if (bad[i]) e.sbad[sg[i].row] = bad[i];          // its state is neither the old nor the new one
        else e.spos[sg[i].row] += sg[i].T, tot_pf += sg[i].T;
    }
    e.maybe_promote(tot_pf, tot_pf >= 64);
    return bad;
}
int Engine::prefill_room() const { return m->pf ? m->pf->room() : 0; }
int Engine::prefill_chunk() const { return m->pf ? m->pf->chunk : 0; }
void Engine::prefill_profile(bool on) { m->pf->prof = on; }
void Engine::prefill_bench() { MCHECK(m->pf, "no prefill buffers (chunk 0)"); m->pf->bench(); }
double Engine::prefill(int row, const std::vector<int>& prompt, int pos, int next) {
    Impl& e = *m;
    std::vector<int> ids = prompt;
    e.alive();
    MCHECK(e.pf, "no prefill buffers (chunk 0)");
    MCHECK(pos + (int)ids.size() <= std::min(e.cfg.ctx, (int)e.pages[row].size() * KVPG), "prompt of %zu tokens, context %d, %zu pages", ids.size(), e.cfg.ctx, e.pages[row].size());
    e.sync_all();
    for (Card& c : e.c) { c.use(); CU(cudaMemsetAsync(&c.ctl->bad[row], 0, 4, c.s)); CU(cudaStreamSynchronize(c.s)); }   // steps mark a NaN by place: it can be another sequence's
    for (int r = 0; r < NG && e.pf->prof; r++) { e.c[r].use(); for (int s = 0; s <= NLN; s++) e.pf->mark(r, s, "start"); }
    e.pf->have.b = -1;
    const double t0 = now_s();
    const int n = (int)ids.size(), k = (n + e.pf->chunk - 1) / e.pf->chunk;
    ids.push_back(next);
    try {
        for (int i = 0, a = 0; i < k; i++) {             // equal chunks, whole GDP chunks but the last
            const int b = i + 1 == k ? n : std::min(n, (int)((long long)n * (i + 1) / k + GC - 1) / GC * GC);
            e.pf->start(b - a, ids.data() + a, pos + a, row);
            e.pf->run_chunk();
            a = b;
        }
    } catch (...) {
        if (!e.dead) e.pf->sync();                       // throws the better message if a card has stopped
        throw;
    }
    e.pf->sync();
    const double t = now_s() - t0;
    for (Card& c : e.c) { unsigned x; c.use(); CU(cudaMemcpy(&x, &c.ctl->bad[row], 4, cudaMemcpyDeviceToHost)); check_bad(x, row, "the prompt"); }
    return t;
}
void Engine::Impl::Prefill::report(double secs) {        // stage table of the marks since the last report; the marks go
    for (int s = 0; s <= NLN; s++) {
        std::vector<std::string> order;
        std::map<std::string, std::array<double, NG>> t;
        for (int r = 0; r < NG; r++) {
            cudaEvent_t prev = nullptr;
            for (auto& m : marks[r]) if (m.strm == s) {
                float ms = 0;
                if (prev) CU(cudaEventElapsedTime(&ms, prev, m.ev));
                if (!t.count(m.name)) order.push_back(m.name);
                t[m.name][r] += ms, prev = m.ev;
            }
        }
        printf("%s, ms per card (total %.1f)\n", (s ? "copy stream of lane " + std::to_string(s - 1) : std::string("compute stream")).c_str(), secs * 1e3);
        std::array<double, NG> sum{};
        for (auto& n : order) { printf("  %-24s", n.c_str()); for (int r = 0; r < NG; r++) printf(" %8.2f", t[n][r]), sum[r] += t[n][r]; printf("  %5.1f %%\n", t[n][0] / secs / 10); }
        printf("  %-24s", "sum");
        for (int r = 0; r < NG; r++) printf(" %8.2f", sum[r]);
        printf("\n");
    }
    for (auto& v : marks) { for (auto& m : v) cudaEventDestroy(m.ev); v.clear(); }
}
