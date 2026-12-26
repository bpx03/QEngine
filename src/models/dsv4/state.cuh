// DSV4 engine: engine structures. Lines 88-1288 of src/dsv4/dsv4.cu before the R5 split.
// Holds: XJob, Card, Layer, Engine and the other runtime structs; mailbox swap; k_rec (record kernel, kept by order).
// A piece of engine.cu, included there inside namespace dsv4 after the umbrella head; not a standalone header.
// ---------------------------------------------------------------- structures

// FP4 bytes of an expert from the checkpoint (O_DIRECT) for admissions of experts whose host copy is not FP4
// (pack D): read into a pinned bounce buffer, then copied to the VRAM slot (dyn_apply), visible at a fixed token delay
struct XJob {
    std::atomic<int> state{0};    // 0 free, 1 queued, 2 read, 3 copy issued
    uint8_t* buf = nullptr;       // pinned, 6 aligned segments
    int fd[6] = {}, len[6] = {};
    size_t off[6] = {}, boff[6] = {}, delta[6] = {};
    // [dsv4-rel-ram]: set = no file runs: prep(J) fills buf (a GGUF expert re-packed from the file's mapping)
    void (*prep)(XJob*) = nullptr;
    const void* ctx = nullptr;
    int pl = 0, pe = 0;
};
constexpr int XJ_PER_CARD = 6;
constexpr size_t XJ_BYTES = 18800640 + 6 * 8192;
constexpr int PRED_ROWS = 6, PRED_STRIDE = 64;
static_assert(PRED_ROWS == 6, "the k_gemv_f32k row switches (predictor, DSV4_EARLYMR) end at 6 rows (review dec2 L6)");   // expert prediction for passes of up to 6 rows (DSpark verify)
struct XReader {
    std::mutex mu;
    std::condition_variable cv;
    std::vector<XJob*> q;
    bool quit = false;
    std::vector<std::thread> th;
    std::atomic<long> retries{0}, failed{0};
    void worker() {
        while (true) {
            XJob* J;
            {
                std::unique_lock<std::mutex> lk(mu);
                cv.wait(lk, [&] { return quit || !q.empty(); });
                if (quit) return;
                J = q.front();   // FIFO (review r7 M2): the first layers' reads first
                q.erase(q.begin());
            }
            bool bad = false;
            if (J->prep) {   // [dsv4-rel-ram]
                J->prep(J);
                J->state.store(2, std::memory_order_release);
                continue;
            }
            for (int i = 0; i < 6 && !bad; i++) {
                size_t a0 = J->off[i] & ~(size_t)4095, a1 = (J->off[i] + J->len[i] + 4095) & ~(size_t)4095;
                bool ok = false;
                for (int attempt = 0; attempt < 20; attempt++) {   // review r6 M3: give up and degrade, never abort
                    ssize_t r = pread(J->fd[i], J->buf + J->boff[i], a1 - a0, a0);
                    if (r >= (ssize_t)(J->off[i] - a0 + J->len[i])) { ok = true; break; }
                    retries++;
                    if (attempt < 3) fprintf(stderr, "expert read retry %d: %s\n", attempt, r < 0 ? strerror(errno) : "short");
                    std::this_thread::sleep_for(std::chrono::milliseconds(attempt < 10 ? 1 : 20));
                }
                if (!ok) { failed++; bad = true; break; }
                J->delta[i] = J->off[i] - a0;
            }
            J->state.store(bad ? 4 : 2, std::memory_order_release);   // 4: failed, the slot stays empty
        }
    }
    void push(XJob* J) {
        {
            std::lock_guard<std::mutex> lk(mu);
            q.push_back(J);
        }
        cv.notify_one();
    }
    void stop() {
        {
            std::lock_guard<std::mutex> lk(mu);
            quit = true;
        }
        cv.notify_all();
        for (auto& t : th) t.join();
    }
};

struct Layer {
    int card = 0, ratio = 0, lid = 0;
    bool dspark = false;                      // DSpark draft stage (window + whole block, 128 experts top-3)
    bool xcb3 = false;                        // R8: its experts are cb3g128 (xslots holds 128 x expert_bytes(XF_CB3))
    uint8_t* xslots = nullptr;                // DSpark: this stage's 128 FP4 experts in VRAM
    F8 wq_a, wq_b, wkv, wo_a, wo_b, i_wq_b, sh_w1, sh_w3, sh_w2, e_wkv;
    F8 wqkv;                                  // R10: [wq_a; wkv] (main layers; wq_a / wkv are views into it)
    float *q_norm = nullptr, *kv_norm = nullptr, *sink = nullptr, *attn_norm = nullptr, *ffn_norm = nullptr;
    float *hc_fn[2] = {}, *hc_scale[2] = {}, *hc_base[2] = {};
    // R10: the BF16 projections stay BF16 in VRAM (widened exactly in the GEMV)
    const bf16 *c_wkv = nullptr, *c_wgate = nullptr;
    F8 cq_wkv, cq_wgate;   // [dsv4-rel-q8]: the compressor linears as Q8_0 (GGUF mode), else unused
    float* c_norm = nullptr;
    const bf16 *i_wproj = nullptr, *i_wk = nullptr;
    float* i_knorm = nullptr;
    const bf16* gate_w = nullptr;
    float* gate_b = nullptr;
    float* gate_bv = nullptr;                 // [dsv4-images] the router's bias at positions of an image
    float* e_qk = nullptr;
    bf16* kvw = nullptr;                      // window KV: [ARING][512] ring (row p & kmask) or [maxctx][512] (DSV4_NOKVRING=1)
    int kmask = -1;                           // [dsv4-rel2-p1] ARING - 1 with the ring, -1 = absolute rows
    bf16* kvs = nullptr;                      // [dsv4-rel2-p1] prefill scratch [chunk + WIN][512] (ring mode, main layers)
    int kvs_p0 = 0;                           //   position of scratch row 0 during a prefill call (s - WIN)
    bool kvs_on = false;                      //   a prefill call holds the scratch (kv_in .. kv_out)
    bf16* kvsnap = nullptr;                   // [dsv4-rel2-p1] the ring at the prompt-end snapshot (ring mode)
    int* d_slot = nullptr;                    // [NE] global slot (card * GS + index) or -1, on the owner (routing: CAR, prediction)
    int* d_ls[MAXCARDS] = {};                        // R9: [NE] slot index on card k or -1, on card k (the GEMV kernels read it)
    int* d_dls[MAXCARDS] = {};                       // R16 pool split: [NE] pool slot index on card k or -1, on card k
    std::vector<int> h_slot;                  // global slot or -1
    std::vector<int8_t> hfmt;                 // host tier format per expert (-1: no host copy)
    std::vector<const uint8_t*> hx;           // host copy per expert
    std::vector<int> rank;                    // global usage rank
    // dynamic tier (decode): cb3 copies of host experts in this layer's share of the card's pool
    int* d_dslot = nullptr;                   // [NE] pool slot or -1 (device; what the kernels read)
    std::vector<int> h_dslot;                 // host mirror, kept equal to the device table in stream order
    std::vector<int> dpool;                   // pool slots owned by this layer
    std::vector<int> dyn_e;                   // expert in each owned slot (-1 free)
    std::vector<int> pend_e;                  // expert being copied into each owned slot (-1 none)
    std::vector<cudaEvent_t> pend_ev;
    std::vector<float> score;                 // LFU score per expert (lazy decay)
    std::vector<int> score_t, miss_t;         // token of the last score update / last miss
    // [dsv4-rel-tierreset]: the tier state at the end of the load (seeded pool), restored per request on opt-in
    std::vector<int> seed_e, seed_score_t, seed_miss_t;
    std::vector<float> seed_score;
    std::vector<int8_t> inpool;               // FP4 dynamic tier: expert sits in one of this layer's pool slots
    std::vector<int8_t> pin;                  // [dsv4-rel-ram]: a GGUF seed without a host copy: static in its pool slot
    std::vector<int8_t> bor;                  // R9: evicted for the current prefill (workspace borrowing)
    std::vector<int8_t> ck;                   // host copy is FP4 from the checkpoint (not in the pack file)
    std::vector<int8_t> own;                  // host copy is its own allocation (freeable by the memory guard)
    std::vector<int> pend_job, pend_t;        // pending admission from the checkpoint: card job index, decision token
    std::vector<int> pend_m;                  // R13 swap tier: victim (no host copy) whose slot bytes are being copied
                                              // D2H into pend_h; it stays resident until that copy is done (-1 none)
    std::vector<uint8_t*> pend_h;
    std::vector<int> st_q;                    // [d14-200-seedtier] review L4: host-copy seeds queued at the end of the
                                              // prefill (best first), issued one per decode pass by dyn_update (W14)
    // R8 attention split: card k's share of this layer's heads (wo_a groups g0 .. g0 + ng - 1) and wo_b rows
    // [n0, n0 + nn); on the owner views into the full weights, on the other cards own copies of the slices
    struct AShare {
        int g0 = 0, ng = 0, n0 = 0, nn = 0;
        F8 wq_b, wo_a, wo_b;
        float* sink = nullptr;
        bf16* ring = nullptr;   // other cards: window KV ring [ARING][512] (position p at row p % ARING)
    } ash[MAXCARDS];
};
constexpr int ARING = 256;                    // >= WIN + MAXR
constexpr int X1W = (QLR + HD / 2 + ITOPK + HD / 2 + IDIM / 2 + 2) / 3;   // LL12 words per row (X1 is NC-independent)
// [dsv4-nc2] X2W / X3W used to be constexpr 3 * OLR / 3 and 1728 / 3 -- the 3-card owner's share hardcoded as if it
// were universal. NC=2's shares are wider (wo_b 2560 rows > 1728; wo_a 4 groups = 4096 columns > 3 * OLR), so the
// LL12 row sizes are derived from the share generator's formulas (engine_plan.h, one source of truth): every NC gets
// buffers that fit its widest share. The / 3 is the LL12 packing (3 payload u32 per 16-byte word, rounded up as
// xseg's wpr does), NOT a divisor by the card count. NC=3 reproduces the old constants exactly; NC=4 shrinks (the
// extra slot capacity is never read); NC=2 is the fix.
constexpr int x3w_of(int nc) { return (wob_max(nc) + 2) / 3; }   // rx3 slot, LL12 words per row
constexpr int x2w_of(int nc) {   // rx2 slot, LL12 words per row: the wider of the fp32 and int8 + scales X2 segments
    const int c = woa_max(nc) * OLR, a = (c + 2) / 3, b = (c / 4 + c / 32 + 2) / 3;
    return a > b ? a : b;
}
// [dsv4-nc2] compile-time proof of the non-regression: NC=3 keeps the historical LL12 sizing bit for bit
static_assert(x3w_of(3) == 576 && x2w_of(3) == 1024, "NC=3 LL12 sizing must not change");
static_assert(x3w_of(2) == 854 && x2w_of(2) == 1366, "NC=2 LL12 sizing (the fix)");
static_assert(x3w_of(4) == 427 && x2w_of(4) == 683, "NC=4 LL12 sizing (shrinks, safe)");
constexpr int X1AW = (QLR + 2) / 3;        // [dsv4-200-chainA] X1a: qr per row as X1 sends it (bf16 QLR / 2 or fp32 QLR u32)

struct SrcCache {
    bf16* ckv = nullptr;   // [cap][512]   the active sequence's rows (a view into the pool at its base page)
    bf16* ik = nullptr;    // [cap][128]
    bf16* pck = nullptr;   // [dsv4-rel4-p2] the pool: [pages * KVPG][512] / [pages * KVPG][128], same page ids on every card
    bf16* pik = nullptr;
};
constexpr int KVPG = 256;   // [dsv4-rel4-p2] rows per page of the compressed K/V pool
// [dsv4-kvpack] row / page addressing for the compressed pools (the pitch follows E_kvpk)
static inline size_t kv_page_b() { return (size_t)KVPG * kv_row_b(); }
static inline size_t ik_page_b() { return (size_t)KVPG * ik_row_b(); }
static inline bf16* kv_rowp(bf16* base, size_t row) { return (bf16*)((uint8_t*)base + row * kv_row_b()); }
static inline bf16* ik_rowp(bf16* base, size_t row) { return (bf16*)((uint8_t*)base + row * ik_row_b()); }

// [dsv4-pf-nst] prefill expert stage ring depth: 8 measured no gain over 3 (round 1, i3) and costs ~92 MB of VRAM per
// card (review pf M3): 3
constexpr int NST = 3;
struct Card {
    int dev = 0, l0 = 0, l1 = 0;
    size_t keep_extra = 0;   // [dsv4-vram-headroom] VRAM left free beyond --reserve-gb (a card with a desktop on it)
    float* d_stw = nullptr;   // [dsv4-steer] the loaded steering vectors' w [nvec][2 modes][NL][D] (null: none loaded)
    cudaStream_t st = nullptr, cp = nullptr, st2 = nullptr;   // st2: decode expert predictor (beside the attention)
    cudaStream_t cpd = nullptr;                              // R13 swap tier: slot -> host copies (beside cp's H2D)
    cudaStream_t cxs = nullptr;                              // [dsv4-pf2-cpu]: xq D2H for the CPU experts (beside st)
    // R10 step graph: est = the eager compute stream (always the original st: the decode thread's tier updates, the graph
    // launch); cst / cst2 = capture streams, swapped into st / st2 by the capturing thread for the capture
    cudaStream_t est = nullptr, cst = nullptr, cst2 = nullptr;
    cudaEvent_t ev_p0 = nullptr, ev_p1 = nullptr;
    cudaEvent_t ev_e0 = nullptr, ev_e1 = nullptr;   // R11 early predictor fork / join (side stream st2)
    cudaEvent_t ev_s0 = nullptr, ev_s1 = nullptr;   // R17 shared expert fork / join (side stream st2)
    float* d_elg = nullptr;                          // R11 early predictor logits [NE], ids / weights [64]
    int* d_epid = nullptr;
    float* d_epw = nullptr;
    cublasHandle_t blas = nullptr;
    uint8_t* slots = nullptr;
    int nslots = 0, used_slots = 0;
    // R9 workspace borrowing: the chunk-sized prefill buffers carved from slots [nslots - nborrow, nslots) during a long
    // prefill; decode uses MAXR-row buffers (dws)
    struct WS {
        float *h = nullptr, *x = nullptr, *ao = nullptr, *qr = nullptr;
        bf16 *xb = nullptr, *deq = nullptr, *w13 = nullptr, *w2 = nullptr;
        int* sel = nullptr;
        uint8_t* cand = nullptr;
        uint8_t* stage[NST] = {};
        size_t xb_n = 0;   // [dsv4-pf8-xqh]
    } dws;
    int nborrow = 0;
    bool big = true;
    float *cosv[2] = {}, *sinv[2] = {};
    SrcCache src[4];
    float *tail_kv[4] = {}, *tail_sc[4] = {};    // ratio-2 compressor tail row (source owner card)
    float *sv_kv[4] = {}, *sv_sc[4] = {};        // DSpark: compressor input rows of the last verify pass (rollback)
    float *snap_kv[4] = {}, *snap_sc[4] = {};    // [dsv4-srv-pesnap] ratio-2 tail row at the snapshot position
    // DSpark (last card): main hidden of the target layers [WIN][3 * 5120], main_x, draft embeddings, results
    float *d_mh = nullptr, *d_mx = nullptr, *d_zero = nullptr, *d_conf = nullptr, *d_embf = nullptr;
    bf16* d_demb = nullptr;
    int* d_dtok = nullptr;
    unsigned long long* d_mkey = nullptr;   // R22 [dsv4-r22-mk8]: per draft row the packed (logit, id) argmax
    char* h_dout = nullptr;                      // pinned: draft ids [8] | confidences [8]
    // persistent activations (prefill chunk sized; decode uses row 0..)
    float *h = nullptr, *pre = nullptr, *apre = nullptr, *apost = nullptr, *acomb = nullptr, *fpre = nullptr,
          *fpost = nullptr, *fcomb = nullptr, *mix = nullptr, *ss = nullptr;
    float *x = nullptr, *ao = nullptr, *qr = nullptr, *kvt = nullptr;
    bf16* qrb = nullptr;                         // R15: decode qr FP8-rounded as bf16 [MAXR][QLR] (wq_b input, X1)
    bf16* xb = nullptr;                          // bf16 activations [chunk][8192]
    size_t xb_n = 0;                             // [dsv4-pf8-xqh] its size (bf16 elements)
    bf16* xbs = nullptr;                         // R18 (review r17 L6): linq scratch of the side stream [MAXR][8192]
    float* f32s = nullptr;                       // R18: same, fp32 [MAXR][8192]
    int *sel = nullptr;                          // [chunk][512]
    uint8_t* cand = nullptr;                     // [chunk][nbk_max]
    int *ids = nullptr, *rows = nullptr;
    float *rw = nullptr, *rwt = nullptr;
    float* f32tmp = nullptr;                     // decode / small temporaries [MAXR][32768]
    int cx_l = -1, cx_g0 = 0, cx_ng = 0;         // R11: the last compressor call's new rows (sent in attn_split's X1)
    float* f32tmp2 = nullptr;
    float* d_pbuf = nullptr;                     // [dsv4-dec1-plate] the predictor's own xp / logits / ids (late join)
    cudaEvent_t ev_p2 = nullptr;                 // [dsv4-dec1-plate] predictor input read (c.h / c.apre free again)
    float* ones = nullptr;                       // [chunk] of 1 (shared expert GLU weight)
    // phase region (attention / MoE / engram temporaries)
    char* phase = nullptr;
    size_t phase_bytes = 0;
    bf16* deq = nullptr;                         // dequantized weight slice
    size_t deq_elems = 0;
    bf16 *w13 = nullptr, *w2 = nullptr;          // expert dequant scratch
    uint8_t* dpool = nullptr;                    // dynamic tier pool: ndyn x expert_bytes(XF_CB3)
    int ndyn = 0;
    // R16 pool split: this card's pool region of layer l (byte offset, first slot index, slots); per-layer expert sizes
    // (pool_fmt) so a format with larger edge-layer experts (GGUF) fits the same layout
    size_t ploff[NL] = {};
    size_t dpool_bytes = 0;                  // R19: bytes of the split pool (its tail is borrowed by long prefills)
    int ps0[NL] = {}, pnl[NL] = {};
    // [dsv4-ctx-lazy] lazy context reservation (VMM): buffers whose size follows --max-ctx (compressed K/V + index keys
    // of the 4 sources, the rope tables) are address space for the full window, mapped only for the base context at
    // load; growth maps 2 MB chunks lent by the expert pool (loan zones: the last slots of each layer's pool region,
    // outside the prefill borrow tail). lzb: 0-3 ckv, 4-7 ik, 8-11 rope (cos 0, sin 0, cos 1, sin 1)
    struct LzBuf {
        unsigned long long va = 0;       // CUdeviceptr
        size_t cap = 0, base = 0, mapped = 0;   // reserved / mapped at load / mapped now (bytes, 2 MB multiples)
        unsigned long long hbase = 0;    // the base's own handle
        std::vector<int> ch;             // lent chunks mapped after the base, in order
        std::vector<unsigned long long> fresh;   // own handles mapped after the base (no zone could lend)
    } lzb[12];
    struct LzChunk { size_t off; unsigned long long h; int user = -1; };   // a zone chunk: dpool offset, handle, buffer or -1
    std::vector<LzChunk> lzc;
    int lz_nmax[NL] = {};                // loan zone per layer: its last lz_nmax slots (0: no zone)
    int lz_n[NL] = {};                   // of those, evicted now (the chunks inside them can be lent)
    int lz_c0[NL] = {}, lz_c1[NL] = {};  // the zone's chunks in lzc [c0, c1), from the region end downwards
    bool vg_said = false;                // [dsv4-vram-headroom] the VRAM guard warned (no VMM zones)
    bool lz_vmm = false;                 // dpool is a VMM mapping (zone chunks are their own handles)
    std::vector<CUmemAccessDesc> lz_acc; // this card + the peers with peer access
    float nv_credit = 0.f;                       // NVMe admission credit of this card (review r7 M3: per card)
    int nv_t = 0;
    XJob* xj = nullptr;                          // [XJ_PER_CARD] FP4 admissions read from the checkpoint
    uint4 *rx1 = nullptr, *rx2 = nullptr, *rx3 = nullptr;   // R8 attention split: LL12 receive words
    uint4* rx1a = nullptr;                                   // [dsv4-200-chainA] X1a (early qr) receive words
    int* d_cpflag = nullptr;                                 // [dsv4-200-cp1] comb_post device flags [NL][16]
    uint4 *rx4 = nullptr, *rx5 = nullptr, *rx5h = nullptr;  // R9 expert split: x / ids / w from the owner; choice rows + headers per sender
    uint4 *rxh = nullptr, *rxc = nullptr, *rxx = nullptr;   // R10 per-card graphs: hand-off (h, pre, sel | cand), head input x
    uint8_t *stg_w[3] = {}, *stg_s[3] = {};      // R8: prefill staging of the full wq_b / wo_a / wo_b of one layer
                                                 // ([dsv4-pf14-owb]: [2] also receives the helpers' wo_b rows; stg_l = -1)
    uint8_t* natbuf[NST] = {};                   // [dsv4-rel-ram]: pinned re-pack buffers of no-copy GGUF experts (prefill staging)
    bool hrows_off = false;                      // its allocation failed: no expert rows from this card
    float* hrows = nullptr;                      // [dsv4-rel-hostx]: this card's distributed-prefill result rows for the owner (pinned, mapped)
    int stg_l = -1;
    // [dsv4-pf4-asplit] prefill attention split: cublasLt (shares run with the algorithm of the full slice), workspace,
    // events (0: owner X1 ready, 1: o2 columns ready, 2: o2 pulls done, 3: wo_b rows ready), the selection held (tag)
    cublasLtHandle_t lt = nullptr;
    void* lt_ws = nullptr;
    bool as_init = false;   // [dsv4-pf5-idx] the split's events / stream created (lt may exist without them: the indexer)
    std::map<std::array<int, 7>, cublasLtMatmulAlgo_t> lt_algo;
    cudaEvent_t ev_as[4] = {};   // ([dsv4-pf14-owb]: on the owner [2] = the helpers' wo_b rows in its staging)
    std::vector<cudaEvent_t> ev_x1;   // [dsv4-pf5-x1b] other card: X1 rows of sub-block b landed (exchange stream); [64] + 1
    std::vector<cudaEvent_t> ev_ab;   // (owb: owner [3 b + 1] = its o2 pulls of block b) v2 per sub-block b: [3 b] o2 rows ready, [3 b + 1] pulls done, [3 b + 2] wo_b rows ready
    cudaStream_t ass = nullptr;       // v2: the exchange stream (o2 pulls; the owner's ao pulls)
    long sel_tag = -1;
    uint8_t* d_img = nullptr;                    // [dsv4-images] [chunk] 1: the row is a position of an image
    float* d_ysl = nullptr;                      // R8: this card's wo_b rows [MAXR][wob_max(NC)] before the push to the owner
    int* h_upd = nullptr;                        // pinned ring of table values for device updates
    unsigned upd_i = 0;
    uint8_t* stage[NST] = {};
    cudaEvent_t st_ready[NST] = {}, st_free[NST] = {};
    std::vector<cudaEvent_t> ev_px;   // R11 distributed prefill: per assigned expert, its rows' result ready (this card)
    // [dsv4-pf3-pfx] prefetch slots at the top of the phase region (slot j at phase + phase_bytes - (j + 1) * slot bytes):
    // copy done (cp) / last read done (the stream that computed the expert, or st for an unused slot)
    std::vector<cudaEvent_t> pf_rdy, pf_fre;
    int pf_ns = 0;                    // slots of this card the current layer's prefetch may use
    // [dsv4-pf12-pfxb] slots [pf_np, pf_ns) lie in the prefetch arena of the pool-tail borrow (pfa, pfa_bytes; long chunks)
    int pf_np = 0;                    // of them at the top of the phase region
    uint8_t* pfa = nullptr;
    size_t pfa_bytes = 0;
    cudaEvent_t ev_pfp = nullptr;     // predictor counts landed in E->h_pfcnt (owner stream)
    cudaEvent_t ev_stg = nullptr;     // the attention shares staged (owner stream): the owner's own prefetch copies wait
    cudaEvent_t ev_pdone = nullptr;   // R12 (review r11 L1): owner's scatter-adds of remote rows done (this card's stream)
    cudaStream_t sxc = nullptr;                    // [dsv4-pf8-ovl] owner compute stream of the early experts
    cublasHandle_t blas2 = nullptr;                // (its cuBLAS handle)
    cudaEvent_t ev_ox = nullptr, ev_oxe = nullptr; // start / all early experts done
    std::vector<cudaEvent_t> ev_oe;                // per early expert
    cudaEvent_t ev_xqd = nullptr;   // [dsv4-pf8-xqh] packed xq pushed to the helpers (owner, on cxs)
    cudaEvent_t ev_hs = nullptr;    // [dsv4-pf9-hsum] this helper's dense partial sum complete (its stream)
    std::vector<cudaEvent_t> ev_hr;   // [dsv4-pf15-hsred] chunks of the helpers' combined sum done (its exchange stream)
    cudaEvent_t ev_cxq = nullptr, ev_cy = nullptr, ev_q = nullptr;   // [dsv4-pf2-cpu]: xq D2H done / the CPU rows' adds done (owner)
    cudaEvent_t ev = nullptr, ev_route = nullptr;
    cudaEvent_t ev_brw = nullptr;                // R19: the borrowed slots' copy-back done (table updates wait on the GPU)
    cudaEvent_t ev_dyn = nullptr;                // R9: admissions' "after the victim's reads" (own event: the enqueue thread
                                                 // records ev at the hand-offs concurrently)
    cudaEvent_t tp0 = nullptr, tp1 = nullptr;
    cudaEvent_t ev_eg1 = nullptr;                // [dsv4-dec5-egz] decode: last read of layer 14's mapped staging
    cudaEvent_t ev_eg = nullptr;                 // last copy out of the pinned Engram staging    // timing (GPU attention half per decode layer)
    // decode host-mapped exchange
    char* d_rpack = nullptr;  // decode routing pack: ids [MAXR*6] | w [MAXR*6] | xq [MAXR][5120] (one D2H)
    char* h_rpack = nullptr;
    float* h_x = nullptr;     // pinned [MAXR][5120] xq of the MoE layer
    int* h_ids = nullptr;     // pinned [MAXR][6]
    float* h_w = nullptr;     // pinned [MAXR][6]
    float* h_y = nullptr;     // pinned [MAXR][5120] cold result (mapped: the combine reads it, no H2D copy)
    float* d_hy_map = nullptr;
    float* d_gu = nullptr;    // [MAXR][6][4608]
    float* d_hh = nullptr;    // [MAXR][6][2304]
    float* d_yx = nullptr;    // [MAXR][6][5120]
    int8_t* d_q8 = nullptr;   // R21 [dsv4-r21-dp4a]: GGUF pool x / h as int8 per 32 ([MAXR][5120] then [MAXR][6][2304])
    float* d_q8s = nullptr;   // their scales (one per 32)
    int8_t* d_di8 = nullptr;  // R22 [dsv4-r22-di8]: drafter int8 linears' x (int8 per 32, [MAXR][32768]) + scales
    float* d_di8s = nullptr;
    int8_t* d_dq8 = nullptr;  // R22 [dsv4-r22-dmoe8]: drafter MoE x / h as int8 per 32 (last card, with the int8 drafter)
    float* d_dq8s = nullptr;
    float *d_shg = nullptr, *d_shy = nullptr;
    float* part = nullptr;    // attention split partials
    bf16* d_embrow = nullptr;
    uint8_t* d_egrows = nullptr;
    int* d_egoff = nullptr;
    uint8_t* d_egbits = nullptr;
    float* d_cb = nullptr;    // codebooks: cb3 [8], cb2 [4], eg2 [4], eg3 [8], eg4 [16]
    uint8_t* d_gg = nullptr;  // R16 [dsv4-gguf-iq]: the GGUF i-quant grids (load_gguf_hooks.h), GGUF mode only
    uint32_t* d_gq8t = nullptr;   // [d14-200-i2a-wire]: k_moe_gq8 tables (gq7_tables_host), DSV4_GQ8=1 only
    uint8_t* d_gq8scr = nullptr;  // [d14-200-i2a-wire] review M3: one expert, GGUF order, for the xswap victim's D2H
    cudaStream_t gq8s = nullptr;  // review L1: the card's repack stream (lowest priority), with persistent events
    cudaEvent_t gq8_ea[8] = {}, gq8_eb[8] = {};   // per other device: ea recorded here for it, eb recorded here after a pack
    // [d14-200-seedtier]: fork of a compute stream to cpd for a W13 copy (re-recorded per copy), cpd's end for the join
    cudaEvent_t ev_stf = nullptr, ev_stt = nullptr;
    cudaEvent_t ev_stp = nullptr, ev_stq = nullptr;   // copy done on cpd -> the slot card's gq8s; gq8s's end for the join
    float* d_logits = nullptr;
    float* d_hx = nullptr;    // R9 head split: head input rows [MAXR][5120] (other cards)
    int* d_tok = nullptr;
    float* d_nll = nullptr;
    int* d_cnt = nullptr;     // R10: block counters of k_route_pub (0: routing, 1: predictor)
    bf16* d_xqs = nullptr;    // R10: q_fp8 of the FFN input (one row, bf16), from the fused mHC kernel
    bf16* d_obf = nullptr;    // R10: q_fp8 of the attention output [NH * HD] (one row), the wo_a input
};

struct EgTable {
    int bits = 0;
    size_t rowbytes = 0;
    uint8_t* base = nullptr;            // [rows][rowbytes]
    size_t nrows = 0;
    std::vector<int64_t> hot_ids;       // sorted rows at hot_bits
    int hot_bits = 0;
    size_t hot_rowbytes = 0;
    uint8_t* hot = nullptr;
};


// Engram rows lossless from the checkpoint on NVMe (user 2026-11-07): O_DIRECT 4 KiB reads (no page cache), a
// persistent I/O pool, rows deduplicated per batch, prefetched from token ids before the layer needs them. A row =
// 256 FP8 bytes (embed.weight) + 8 e8m0 bytes (embed.scale) -> 264 B staged per (token, slot). A failed or short read
// is retried (logged) until it succeeds: never a garbage row.
// [dsv4-pf-egwait]: Engram I/O threads (sync 4 KB O_DIRECT preads; 990 PRO: 16 -> 202 K, 32 -> 359 K, 64 -> 389 K IOPS)
static int eg_threads() { static const int n = getenv("DSV4_EGTHREADS") ? std::max(1, atoi(getenv("DSV4_EGTHREADS"))) : 32; return n; }
static const bool g_egwait_all = getenv("DSV4_EGWAITALL") != nullptr;   // off-switch: layer 1 waits for the whole batch
// [dsv4-pf5-egu] Engram reads by io_uring: a few threads with deep queues (990 PRO random 4 KB O_DIRECT: 32 sync threads
// 350 K IOPS, 4 threads x 128 in flight ~830 K); a failed or short read falls back to the sync retry path. DSV4_EGURING=0:
// off (sync preads); DSV4_EGUTHREADS (8, [dsv4-pf10-egq]) / DSV4_EGUQD (128)
static int eg_uring() { static const int v = getenv("DSV4_EGURING") ? atoi(getenv("DSV4_EGURING")) : 1; return v; }
// [dsv4-pf10-egq] 8 rings (was 4): a new prompt's rows (cold in the drive) arrive 503 -> 322-329 ms after the start
// (2.5K), layer 1 waits 51 -> 12 ms; a repeated prompt's rows ~200 ms either way (more rings do not help: 12 / 16 slower)
// (review pf10 L2) capped by the CPU count when unset: min(8, max(1, hardware threads / 4))
static int eg_uthreads() {
    static const int n = getenv("DSV4_EGUTHREADS") ? std::max(1, atoi(getenv("DSV4_EGUTHREADS")))
                                                   : std::min(8, std::max(1, (int)std::thread::hardware_concurrency() / 4));
    return n;
}
// [dsv4-dec5-egprof] DSV4_EGPROF=1: decode Engram batch timers (review dec5 L2-L4: every clock call behind the flag)
static const bool g_egprof = getenv("DSV4_EGPROF") != nullptr;
// [dsv4-dec5-egcap] reads one ring claims per submit round in a decode-sized batch (< 4096 jobs); 0 = no cap
static int eg_ucap() { static const int n = getenv("DSV4_EGUCAP") ? atoi(getenv("DSV4_EGUCAP")) : 16; return n > 0 ? n : 1 << 30; }
static int eg_uqd() { static const int n = getenv("DSV4_EGUQD") ? std::clamp(atoi(getenv("DSV4_EGUQD")), 1, 1024) : 128; return n; }
struct URing {   // a minimal io_uring (raw syscalls: no liburing on the build host)
    int fd = -1;
    unsigned *shead = nullptr, *stail = nullptr, *smask = nullptr, *sarr = nullptr, *chead = nullptr, *ctail = nullptr,
             *cmask = nullptr;
    io_uring_sqe* sqes = nullptr;
    io_uring_cqe* cqes = nullptr;
    void* m[3] = {};
    size_t ml[3] = {};
    void* dbufs = nullptr;   // buffers of a ring that failed mid-batch (kept until the ring is closed in stop)
    int err = 0;   // (review pf10 L6) errno of a failed init, saved before the cleanup
    bool init(unsigned qd) {
        io_uring_params p{};
        fd = (int)syscall(__NR_io_uring_setup, qd, &p);
        if (fd < 0) { err = errno; return false; }
        {   // (review pf10 M2) IORING_OP_READ (5.6+) must be supported, else every row would fail and retry
            const size_t pb = sizeof(io_uring_probe) + 256 * sizeof(io_uring_probe_op);
            std::vector<uint8_t> pbuf(pb, 0);
            io_uring_probe* pr = (io_uring_probe*)pbuf.data();
            const int rr = (int)syscall(__NR_io_uring_register, fd, IORING_REGISTER_PROBE, pr, 256);
            if (rr < 0 || pr->last_op < IORING_OP_READ || !(pr->ops[IORING_OP_READ].flags & IO_URING_OP_SUPPORTED)) {
                err = rr < 0 ? errno : EOPNOTSUPP;
                close(fd);
                fd = -1;
                return false;
            }
        }
        {   // (review pf10 L1) bound the io-wq workers of a buffered fd (5.15+; errors ignored)
            unsigned mw[2] = {4, 0};
            (void)syscall(__NR_io_uring_register, fd, IORING_REGISTER_IOWQ_MAX_WORKERS, mw, 2);
        }
        ml[0] = p.sq_off.array + p.sq_entries * 4;
        ml[1] = p.cq_off.cqes + p.cq_entries * sizeof(io_uring_cqe);
        ml[2] = p.sq_entries * sizeof(io_uring_sqe);
        const off_t mo[3] = {IORING_OFF_SQ_RING, IORING_OFF_CQ_RING, IORING_OFF_SQES};
        for (int i = 0; i < 3; i++) {
            m[i] = mmap(nullptr, ml[i], PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd, mo[i]);
            if (m[i] == MAP_FAILED) {
                err = errno;
                m[i] = nullptr;
                close_();
                return false;
            }
        }
        char *sq = (char*)m[0], *cq = (char*)m[1];
        shead = (unsigned*)(sq + p.sq_off.head);
        stail = (unsigned*)(sq + p.sq_off.tail);
        smask = (unsigned*)(sq + p.sq_off.ring_mask);
        sarr = (unsigned*)(sq + p.sq_off.array);
        chead = (unsigned*)(cq + p.cq_off.head);
        ctail = (unsigned*)(cq + p.cq_off.tail);
        cmask = (unsigned*)(cq + p.cq_off.ring_mask);
        cqes = (io_uring_cqe*)(cq + p.cq_off.cqes);
        sqes = (io_uring_sqe*)m[2];
        return true;
    }
    void close_() {
        for (int i = 0; i < 3; i++)
            if (m[i]) munmap(m[i], ml[i]), m[i] = nullptr;
        if (fd >= 0) close(fd);
        fd = -1;
        free(dbufs);   // (review pf10 L4) a failed ring's buffers, freed once its fd is closed (in-flight reads cancelled)
        dbufs = nullptr;
    }
};
struct EgReader {
    int fdw[2] = {-1, -1}, fds[2] = {-1, -1};
    int fdm[2] = {-1, -1};   // [dsv4-pf17-egmirror] O_DIRECT fds of verified reflink mirrors of the Q6_K tables (-1 none)
    // [dsv4-pf17-egmirror] review pf17b M2: a mirror that fails a read, or whose size / mtime / ctime changed since the
    // load, is dropped for the rest of the process (the original serves every row; never zero rows for a mirror fault)
    std::atomic<bool> mbad[2] = {false, false};
    struct stat mst[2] = {};
    void mirror_drop(int li, const char* why) {
        if (!mbad[li].exchange(true)) fprintf(stderr, "WARNING engram: mirror of layer %d dropped (%s): original file only from now on\n", li ? 14 : 1, why);
    }
    bool mirror_ok(int li) {   // once per prefill batch: unchanged since the load
        if (fdm[li] < 0 || mbad[li].load()) return false;
        struct stat a{};
        if (fstat(fdm[li], &a) != 0 || a.st_size != mst[li].st_size || a.st_mtim.tv_sec != mst[li].st_mtim.tv_sec ||
            a.st_mtim.tv_nsec != mst[li].st_mtim.tv_nsec || a.st_ctim.tv_sec != mst[li].st_ctim.tv_sec ||
            a.st_ctim.tv_nsec != mst[li].st_ctim.tv_nsec) {
            mirror_drop(li, "changed on disk since the load");
            return false;
        }
        return true;
    }
    size_t offw[2] = {}, offs[2] = {};        // file offset of row 0 of weight / scale, per engram layer
    struct Job { int fd; size_t off; int len; uint8_t* dst; int li; int fda = -1; };   // fda: the original, for a mirrored job
    std::atomic<size_t> done_l[2] = {0, 0};   // [dsv4-pf-egwait]: finished jobs per Engram layer (layer 1 waits for its own)
    size_t n_l[2] = {0, 0};
    std::vector<Job> jobs;
    // (review pf10 H1) claim word = (batch tag << 32) | index; a worker claims only with its batch's tag (CAS), so a
    // stale worker can never take indices of a newer batch against an older batch's count
    std::atomic<uint64_t> next{0};
    std::atomic<size_t> done{0}, njobs{0};
    bool claim(uint64_t seen, size_t nj, size_t& i) {
        const uint64_t tag = (uint32_t)seen;
        uint64_t v = next.load(std::memory_order_acquire);
        while (true) {
            if ((v >> 32) != tag || (v & 0xffffffffu) >= nj) return false;
            if (next.compare_exchange_weak(v, v + 1, std::memory_order_acq_rel, std::memory_order_acquire)) {
                i = (size_t)(v & 0xffffffffu);
                DCHECK(i < jobs.size(), "engram claim %zu of %zu", i, jobs.size());
                return true;
            }
        }
    }
    std::atomic<uint64_t> gen{0};
    std::atomic<bool> quit{false};
    std::vector<std::thread> th;
    std::atomic<long> retries{0}, failed{0}, consec{0};
    std::atomic<long long> tdone_ns{0};   // [dsv4-pf-pprof]: steady-clock time the last job of the batch finished
    // one job's bytes [a0, a0 + n) were read into buf (r = bytes read, < 0 failed): copy the row out or retry synchronously
    void finish(const Job& J, uint8_t* buf, ssize_t r) {
        const size_t a0 = J.off & ~(size_t)4095, a1 = (J.off + J.len + 4095) & ~(size_t)4095;
        bool ok = r >= (ssize_t)(J.off - a0 + J.len);
        int fd = J.fd;
        if (!ok && J.fda >= 0 && consec.load() < 16) {   // review pf17b M2: a mirrored row failed: the original, once
            mirror_drop(J.li, r < 0 ? strerror(errno) : "short read");
            fd = J.fda;
            r = pread(fd, buf, a1 - a0, a0);
            ok = r >= (ssize_t)(J.off - a0 + J.len);
        }
        for (int attempt = 0; !ok && attempt < (consec.load() >= 16 ? 0 : 200); attempt++) {   // = worker()'s retry loop
            retries++;
            if (attempt < 3 || attempt % 100 == 0)
                fprintf(stderr, "engram read retry %d (fd %d off %zu: %s)\n", attempt, fd, a0, r < 0 ? strerror(errno) : "short read");
            if (attempt) std::this_thread::sleep_for(std::chrono::milliseconds(attempt < 10 ? 1 : 50));   // (review pf10 M2)
            r = pread(fd, buf, a1 - a0, a0);
            ok = r >= (ssize_t)(J.off - a0 + J.len);
        }
        if (ok) {
            memcpy(J.dst, buf + (J.off - a0), J.len);
            consec.store(0, std::memory_order_relaxed);
        } else {
            memset(J.dst, 0, J.len);
            long nf = failed++;
            long nc = consec++;
            if (nf < 8) fprintf(stderr, "WARNING engram read failed (fd %d off %zu): zero row used\n", J.fd, a0);
            if (nc == 15) fprintf(stderr, "WARNING engram: 16 rows failed, Engram reads off (zero rows from now on)\n");
        }
        if (done.fetch_add(1, std::memory_order_release) + 1 == njobs.load())
            tdone_ns.store(std::chrono::duration_cast<std::chrono::nanoseconds>(clk::now().time_since_epoch()).count());
        if (g_egprof) {   // [dsv4-dec5-egprof] (review dec5 L2 / L3): latest finish time of the layer, before the count
            const long long t = std::chrono::duration_cast<std::chrono::nanoseconds>(clk::now().time_since_epoch()).count();
            long long o = tl_ns[J.li].load();
            while (o < t && !tl_ns[J.li].compare_exchange_weak(o, t)) {}
        }
        done_l[J.li].fetch_add(1, std::memory_order_release);
    }
    std::atomic<long long> tl_ns[2] = {0, 0};   // [dsv4-dec5-egprof]: time each layer's last row of the batch finished
    // [dsv4-pf5-egu] io_uring worker: up to qd reads in flight (8 KB buffer each: a row may cross a 4 KB page)
    void worker_uring(URing* U, int qd) {
        uint8_t *bufs = nullptr, *sb = nullptr;   // sb: the worker's sync scratch (review pf5 L1: never a ring slot)
        DCHECK(posix_memalign((void**)&bufs, 4096, (size_t)qd * 8192) == 0, "memalign");
        DCHECK(posix_memalign((void**)&sb, 4096, 8192) == 0, "memalign");
        std::vector<int> fb;
        std::vector<size_t> jid(qd);
        uint64_t seen = 0;
        while (true) {
            uint64_t g;
            int spins = 0;
            while ((g = gen.load(std::memory_order_acquire)) == seen) {
                if (quit) {
                    free(bufs);
                    free(sb);
                    U->close_();
                    return;
                }
                if (++spins < 2000) _mm_pause();
                else gen.wait(seen);
            }
            seen = g;
            const size_t nj = njobs.load(std::memory_order_acquire);   // review pf5 L6: this batch's count
            fb.clear();
            for (int i = 0; i < qd; i++) fb.push_back(i);
            int inflight = 0;
            bool more = true;
            while (more || inflight) {
                unsigned tail = *U->stail, add = 0;
                const unsigned capn = nj < 4096 ? (unsigned)eg_ucap() : ~0u;   // [dsv4-dec5-egcap] decode batches: spread over the rings
                while (more && !fb.empty() && add < capn) {
                    size_t i = 0;
                    if (!claim(seen, nj, i)) {
                        more = false;
                        break;
                    }
                    const Job& J = jobs[i];
                    if (consec.load() >= 16) {   // the device counts as gone: zero rows at once (finish's rule)
                        finish(J, sb, -1);
                        continue;
                    }
                    const int b = fb.back();
                    fb.pop_back();
                    jid[b] = i;
                    const size_t a0 = J.off & ~(size_t)4095, a1 = (J.off + J.len + 4095) & ~(size_t)4095;
                    const unsigned idx = (tail + add) & *U->smask;
                    io_uring_sqe* e = &U->sqes[idx];
                    memset(e, 0, sizeof *e);
                    e->opcode = IORING_OP_READ;
                    e->fd = J.fd;
                    e->off = a0;
                    e->addr = (unsigned long long)(uintptr_t)(bufs + (size_t)b * 8192);
                    e->len = (unsigned)(a1 - a0);
                    e->user_data = (unsigned long long)b;
                    U->sarr[idx] = idx;
                    add++;
                }
                __atomic_store_n(U->stail, tail + add, __ATOMIC_RELEASE);
                inflight += (int)add;
                if (!inflight) continue;
                // review pf5 M1: submit every SQE the kernel has not consumed yet (a partial or -EAGAIN submit leaves
                // some between head and tail); wait for a completion only when something was submitted
                const unsigned pend = tail + add - __atomic_load_n(U->shead, __ATOMIC_ACQUIRE);
                const int r = (int)syscall(__NR_io_uring_enter, U->fd, pend, (unsigned)inflight > pend ? 1 : 0,
                                           IORING_ENTER_GETEVENTS, nullptr, 0);
                if (r < 0 && (errno == EAGAIN || errno == EBUSY)) sched_yield();
                if (r < 0 && errno != EINTR && errno != EAGAIN && errno != EBUSY) {
                    // the ring failed: every job in flight is read again synchronously (own buffer: the kernel may still
                    // write the ring buffers, which are left allocated), and this worker reads with pread from now on
                    fprintf(stderr, "WARNING engram io_uring enter: %s: sync reads from now on\n", strerror(errno));
                    std::vector<bool> busy(qd, true);
                    for (int b : fb) busy[b] = false;
                    for (int b = 0; b < qd; b++)
                        if (busy[b]) finish(jobs[jid[b]], sb, -1);
                    free(sb);
                    U->dbufs = bufs;   // (not closed or freed here: requests may be in flight; stop() closes the ring)
                    worker_sync_from(seen);
                    return;
                }
                unsigned h = *U->chead;
                const unsigned ct = __atomic_load_n(U->ctail, __ATOMIC_ACQUIRE);
                for (; h != ct; h++) {
                    const io_uring_cqe* cq = &U->cqes[h & *U->cmask];
                    const int b = (int)cq->user_data;
                    const int res = cq->res;
                    errno = res < 0 ? -res : 0;
                    finish(jobs[jid[b]], bufs + (size_t)b * 8192, res);
                    fb.push_back(b);
                    inflight--;
                }
                __atomic_store_n(U->chead, h, __ATOMIC_RELEASE);
            }
        }
    }
    void worker() { worker_sync_from(0); }
    // the sync worker; seen = the batch generation already taken (a failed io_uring worker continues the current batch)
    void worker_sync_from(uint64_t seen0) {
        uint8_t* buf = nullptr;
        DCHECK(posix_memalign((void**)&buf, 4096, 8192) == 0, "memalign");
        uint64_t seen = seen0;
        bool cont = seen0 != 0;   // finish the current batch's remaining jobs first
        while (true) {
            if (!cont) {
                uint64_t g;
                int spins = 0;
                while ((g = gen.load(std::memory_order_acquire)) == seen) {
                    if (quit) { free(buf); return; }
                    if (++spins < 2000) _mm_pause();
                    else gen.wait(seen);   // futex sleep until the next submit (review r2 M5)
                }
                seen = g;
            }
            cont = false;
            const size_t nj = njobs.load(std::memory_order_acquire);   // review pf5 L6: this batch's count
            while (true) {
                size_t i = 0;
                if (!claim(seen, nj, i)) break;
                const Job& J = jobs[i];
                size_t a0 = J.off & ~(size_t)4095, a1 = (J.off + J.len + 4095) & ~(size_t)4095;
                size_t n = a1 - a0;
                bool ok = false;
                // review r8 M2: after 16 failed rows the device counts as gone: zero rows at once, no more retries
                // review r9 L6: 16 failures in a row (reset on a good row), not over the whole uptime
                int fd = J.fd;
                for (int attempt = 0; attempt < (consec.load() >= 16 ? 0 : 200); attempt++) {   // ~10 s, then degrade
                    ssize_t r = pread(fd, buf, n, a0);
                    if (r >= (ssize_t)(J.off - a0 + J.len)) { ok = true; break; }   // enough bytes (EOF short reads ok, review r2 M4)
                    if (J.fda >= 0 && fd != J.fda) {   // review pf17b M2: a mirrored row failed: the original from now on
                        mirror_drop(J.li, r < 0 ? strerror(errno) : "short read");
                        fd = J.fda;
                        attempt--;
                        continue;
                    }
                    retries++;
                    if (attempt < 3 || attempt % 100 == 0)
                        fprintf(stderr, "engram read retry %d (fd %d off %zu: %s)\n", attempt, fd, a0,
                                r < 0 ? strerror(errno) : "short read");
                    std::this_thread::sleep_for(std::chrono::milliseconds(attempt < 10 ? 1 : 50));
                }
                if (ok) {
                    memcpy(J.dst, buf + (J.off - a0), J.len);
                    consec.store(0, std::memory_order_relaxed);
                }
                else {   // a zero row (the Engram branch adds nothing for this n-gram slot), loudly counted
                    memset(J.dst, 0, J.len);
                    long nf = failed++;
                    long nc = consec++;
                    if (nf < 8) fprintf(stderr, "WARNING engram read failed (fd %d off %zu): zero row used\n", J.fd, a0);
                    if (nc == 15) fprintf(stderr, "WARNING engram: 16 rows failed, Engram reads off (zero rows from now on)\n");
                }
                // review pf M1: `done` first, so a per-layer wait that returned implies these jobs' `done` increments landed
                if (done.fetch_add(1, std::memory_order_release) + 1 == njobs.load())   // [dsv4-pf-pprof]: batch end
                    tdone_ns.store(std::chrono::duration_cast<std::chrono::nanoseconds>(clk::now().time_since_epoch()).count());
                done_l[J.li].fetch_add(1, std::memory_order_release);
            }
        }
    }
    std::vector<URing*> rings;
    bool uring = false;
    void start(int nthreads) {
        if (eg_uring()) {   // [dsv4-pf5-egu] (review pf10 M1): the rings that set up; sync preads only if ring 0 fails
            const int nt = eg_uthreads(), qd = eg_uqd();
            int er = 0;
            for (int i = 0; i < nt; i++) {
                URing* U = new URing;
                if (!U->init((unsigned)qd)) {
                    er = U->err;
                    delete U;
                    break;
                }
                rings.push_back(U);
            }
            if (!rings.empty() && (int)rings.size() < nt)
                fprintf(stderr, "engram: %zu of %d io_uring rings (%s)\n", rings.size(), nt, strerror(er));
            try {   // (review pf10 L3) run with the threads that started
                for (size_t i = 0; i < rings.size(); i++) {
                    th.emplace_back([this, i, qd] { worker_uring(rings[i], qd); });
                    nur++;
                }
            } catch (const std::system_error& ex) {
                fprintf(stderr, "engram: %d of %zu ring threads started (%s)\n", nur, rings.size(), ex.what());
            }
            if (nur > 0) {
                uring = true;
                return;
            }
            for (URing* U : rings) {
                U->close_();
                delete U;
            }
            rings.clear();
            fprintf(stderr, "engram: io_uring unavailable (%s): sync preads\n", strerror(er));
        }
        try {
            for (int i = 0; i < nthreads; i++) th.emplace_back([this] { worker(); });
        } catch (const std::system_error& ex) {
            fprintf(stderr, "engram: %zu of %d reader threads started (%s)\n", th.size(), nthreads, ex.what());
        }
        DCHECK(!th.empty(), "engram: no reader thread could start");
    }
    int nur = 0;   // io_uring worker threads running (rings beyond it are never used)
    void stop() {
        quit = true;
        gen.fetch_add(1);
        gen.notify_all();
        for (auto& t : th) t.join();
        th.clear();
        for (URing* U : rings) {   // (review pf10 L4) rings closed by their worker on quit are no-ops here; a ring that
            U->close_();           // failed mid-batch (or never got a thread) is closed now
            delete U;
        }
        rings.clear();
    }
    // submit rows (both layers: li per row) into dst (264 B per row); returns at once
    bool q6k = false;   // [dsv4-rel-q6k]: one 210 B Q6_K row per job (GGUF tables), else FP8 weight + e8m0 scale rows
    void submit(const std::vector<std::pair<int, int64_t>>& rows, uint8_t* dst) {
        // review pf M1: the previous batch fully done (a per-layer wait may have returned before its last done_l
        // increments; none may land after the counters are reset below)
        while (done.load(std::memory_order_acquire) < njobs || done_l[0].load(std::memory_order_acquire) + done_l[1].load() < njobs) _mm_pause();
        // stale workers of the last batch take nothing (review r2 M1, pf10 H1): the next batch's tag, index 0; no
        // worker holds that tag before gen is bumped below
        next.store((uint64_t)(uint32_t)(gen.load() + 1) << 32);
        jobs.resize(rows.size() * (q6k ? 1 : 2));
        n_l[0] = n_l[1] = 0;
        const bool big = rows.size() >= 4096;
        const bool um[2] = {big && mirror_ok(0), big && mirror_ok(1)};   // review pf17b M2: checked once per prefill batch
        for (size_t i = 0; i < rows.size(); i++) {
            int li = rows[i].first;
            int64_t r = rows[i].second;
            if (q6k) {
                // [dsv4-pf17-egmirror] prefill batches: every second row of a layer through its mirror inode (btrfs
                // serializes O_DIRECT reads per inode: ~490-520 K reads/s per file with 8 rings)
                const bool mi = um[li] && (i & 1);
                jobs[i] = {mi ? fdm[li] : fdw[li], offw[li] + (size_t)r * 210, 210, dst + i * 264, li, mi ? fdw[li] : -1};
                n_l[li]++;
                continue;
            }
            jobs[2 * i] = {fdw[li], offw[li] + (size_t)r * 256, 256, dst + i * 264, li};
            jobs[2 * i + 1] = {fds[li], offs[li] + (size_t)r * 8, 8, dst + i * 264 + 256, li};
            n_l[li] += 2;
        }
        done_l[0].store(0);
        done_l[1].store(0);
        tl_ns[0].store(0);
        tl_ns[1].store(0);
        done.store(0);
        tdone_ns.store(0);
        DCHECK(jobs.size() < 0xffffffffu, "engram batch %zu", jobs.size());
        njobs.store(jobs.size());
        gen.fetch_add(1, std::memory_order_release);
        gen.notify_all();
    }
    void wait() {
        while (done.load(std::memory_order_acquire) < njobs) _mm_pause();
    }
    // [dsv4-pf-egwait]: only Engram layer li's rows (eg_prefetch sorts the rows by layer: layer 1's are taken first)
    void wait(int li) {
        while (done_l[li].load(std::memory_order_acquire) < n_l[li]) _mm_pause();
    }
};

struct HashTabs {
    std::vector<int32_t> tmap;
    int64_t pad = 0;
    int64_t primes[2][3][8], mult[2][4], offs[2][24];
};

struct GgState;   // R16 [dsv4-gguf-iq] (load_gguf_hooks.h)
struct LinkLane;  // [d14-200-i1-link] (tier_link_engine.h)
struct SpState;   // [d14-200-s1t7-wire] (DSV4_SPARSE, below lane_job)
struct GmState;   // release prep [dsv4-rel-gguf] (load_gguf_model.h)
class Engine {
public:
    Options o;
    SafeTensors stf;
    std::vector<Card> cards;
    Layer L[NL];
    CpuLane lane;
    PfCpu pfcpu;                       // [dsv4-pf2-cpu] prefill experts of <= CPUPF_MAX rows on the CPU
    uint16_t* h_cxq = nullptr;         // [dsv4-pf2-cpu] xq of a chunk (pinned) [chunk][D] bf16
    float* h_cy = nullptr;             // [dsv4-pf2-cpu] CPU expert rows (pinned, mapped: the owner adds them in place)
    cudaEvent_t cy_last = nullptr;     // [dsv4-pf2-cpu] the previous layer's ev_cy (h_cy free again)
    // [dsv4-pf3-pfx] prefill prefetch of predicted host experts during the dense phase: the layer whose experts sit in
    // the slots, per expert its card (-1 none) and slot, the slot size, the predictor's counts (pinned)
    int pfx_l = -1;
    // [dsv4-pf15-cone] causal cone: prefill() allows it (no teacher-forced rows wanted); rows the last card holds after
    // forward (= n without the cone); first position a continuation may start from (rollback guard; 0 = anywhere)
    bool cone_ok = false;
    bool cone_lo = false;   // [dsv4-ctx2-xcone] this chunk runs layers 0-19 + layer 20's K/V / compressor only
    // [dsv4-ctx2-xcone] the last chunk fed did (review ctx1 L1); [dsv4-xcall] it persists across prefill calls (the held
    // state's layers 21-39 are pending: only a prefill of >= xcone_need() more rows completes it), saved in the seq blob
    bool xcone_prev = false;
    // [dsv4-xcall] review M1: the state is exact only from this position on (last layer-20-only chunk's end +
    // xcone_need(); 0 = complete): a held state with pos < xpend_until is pending (saved in the seq blob)
    int xpend_until = 0;
    int fwd_rows = 0, cone_min = 0;
    bool mh39_done = false;            // [dsv4-pf17-cone39] layer 39's DSpark capture taken before its K/V-only pass
    std::vector<int> pfx_card, pfx_j;
    size_t pfx_xb = 0;
    int* h_pfcnt = nullptr;
    const bf16* embed = nullptr;  // [V][5120] read in place from the mmapped checkpoint (page cache, no anon copy)
    const uint8_t* embed_q = nullptr;   // [dsv4-rel-q8]: the GGUF's Q8_0 embedding (rows decoded on use)
    bf16* h_emb = nullptr;       // pinned staging [chunk][5120]
    bf16* head = nullptr;        // on the last card (without the head split)
    bool hsplit = false;         // R9: head rows [hr[k], hr[k+1]) on card k
    bf16* head_k[MAXCARDS] = {};
    int hr[MAXCARDS + 1] = {};
    cudaEvent_t ev_hx = nullptr, ev_hd[MAXCARDS] = {};
    cudaEvent_t ev_probe[MAXCARDS] = {};   // review r9 M4: never recorded (context error probe of the host spins); r10 L3: per card
    // R10 whole-step decode graph (one multi-device graph per step parity, captured one step ahead on the enqueue
    // thread; per-step parameters come from the capture through cudaGraphExecUpdate, instantiate on a topology change)
    struct GSlot {
        cudaGraphExec_t ex[MAXCARDS] = {};      // R10: one single-device graph per card (no cross-card edges)
        cudaGraph_t pend[MAXCARDS] = {};      // captured graph whose update failed in a capture beside a running step: it is
                                         // instantiated at the boundary (instantiate / exec destroy while a step graph
                                         // waits for the lane deadlocked: R10-4)
        bool ready = false;              // captured for position s, not launched yet
        int s = -1, seq = 0;
        long nfwd = 0;                   // eager forwards when captured (any other forward invalidates it)
        int tc0[4] = {}, tn0[4] = {}, tc1[4] = {}, tn1[4] = {};   // compressor state before / after the step
    } gs[2];
    bool graph = false;                  // R10 default (DSV4_NOGRAPH=1 off)
    bool graph_cfg = false;              // review rel M2: the configured graph flag (sampling turns it off per request only)
    bool cap_pending = false;            // a capture job was given to the enqueue thread
    std::atomic<bool> cap_cancel{false};
    const int* pf_abort = nullptr;       // [srv-disconnect] the server's cancel flag of the prompt being prefilled
    bool cap_spec = false;                // R19: the pending capture is draft_block's speculative one  // R19 [dsv4-r19-gahead]: an eager forward drops a speculative capture early
    bool dyn_early = false;              // the tier apply of the coming step was done in the last step's head window
    std::atomic<bool> dyn_bnd{false};    // R11 (review r10 M1): eager one-row step applies the tier at its boundary, as the graph
    int cseq = 0;                        // seq of the step being captured
    long nfwd = 0;
    // [dsv4-steer] activation steering: loaded vectors (their w on every card, Card::d_stw) and the active sequence's
    // selection (st_vec -1 = off), set by the C API from the held sequence's key (set_steer)
    int st_nvec = 0;
    int st_vec = -1, st_mode = 0, st_lo = 0, st_hi = -1;
    float st_sc = 1.f;
    long g_upd = 0, g_inst = 0;          // graph updates / instantiations (log at exit)
    long g_ahead = 0, g_cancel = 0;      // R19: speculative captures in draft_block / captures cancelled
    int* h_tok = nullptr;                // pinned: the step's argmax (graph D2H)
    volatile int* egflag = nullptr;      // mapped [2 * 16]: Engram rows of layer li staged (seq)
    int* d_egflag = nullptr;
    float* fnorm = nullptr;
    EgTable eg[2];
    HashTabs hash;
    bool eg_nvme = false;
    EgReader egr;
    uint8_t* h_egraw = nullptr;              // fetched rows [n * 48][264] (pinned)
    std::vector<int> eg_map;                 // (token, layer, slot) -> unique row index of the fetched batch
    int eg_batch_s = -1, eg_batch_n = 0;     // tokens covered by the submitted batch
    float cb[5][16] = {};        // cb3, cb2, eg2, eg3, eg4
    std::vector<uint8_t*> host_arenas;
    int n_pageable = 0;
    // DSpark draft head (opt-in): 3 stages on the last card, main_proj / norms / Markov head / confidence head
    double hbudget = 0;                      // pinned host budget for experts (bytes)
    bool vg_nopeer = false;                  // [dsv4-vram-headroom] no peer access between every pair of cards (vg_zones)
    int vg_t = 0;                            // [dsv4-vram-headroom] VRAM guard: steps since the last check
    int guard_t = 0;                         // memory guard: steps since the last MemAvailable check
    bool guard_empty = false;                // nothing left to drop
    bool dspark = false;
    Layer M[3];
    F8 mp;
    float *mnorm = nullptr, *dnorm = nullptr, *conf_w = nullptr;
    bf16 *mk_emb = nullptr, *mk_head = nullptr;
    int8_t* mk_q = nullptr;   // R22 [dsv4-r22-mk8]: the Markov head as int8 (mk_head freed) + a scale per row
    float* mk_s = nullptr;
    std::vector<bf16> h_noise;               // embedding row of the noise token
    bf16* h_demb = nullptr;                  // pinned staging of the block's embedding rows
    int mh_pos0 = 0, mh_n = 0;               // positions of the captured main hidden rows (d_mh rows 0 .. mh_n - 1)
    int sv_base[4] = {}, sv_m[4] = {};       // position of saved compressor row 0, rows saved
    int sv_pass = -1;                        // [dsv4-srv-stop] pos right after the last verify pass's rollback (sv rows are
                                             // that pass's; -1 after any other forward)
    int sv_pb[4] = {}, sv_pm[4] = {};        // review dec4 M1: that pass's sv_base / sv_m (a speculative capture in
                                             // draft_block rewrites the live fields on the enqueue thread)
    // [dsv4-srv-pesnap] prompt-end snapshot: the sequence state at position snap_pos (the prompt without its last token,
    // so a next turn that drops the reasoning / regenerates still extends it). Window K/V, compressed K/V, index keys and
    // the drafter's K/V are stored by absolute position and never rewritten below pos, Engram hashes come from toks, the
    // peers' rings are rebuilt from the owner's K/V: only the ratio-2 compressor tail rows and a few counters are saved
    int snap_req = -1, snap_pos = -1, snap_cone = 0;
    int snap_got[4] = {};
    bool have_draft = false;
    // R8 adaptive DSpark: running ms per token of verify passes and of plain steps (EMA), current mode and its counter
    double ds_ms_spec = 0, ds_ms_plain = 0;
    double ds_wms = 0, ds_wtok = 0;     // R19 [dsv4-r19-judge]: the passes' ms and tokens since the last judgement
    bool ds_plain = true;
    int ds_cnt = 0;
    bool ds_probe = false;              // R19: plain steps measuring the rate after a spec start without a prior
    int lk_hold = 0;                         // R17: calls left without prompt lookup (after a miss)
    int drafts[8] = {};
    float dconf[8] = {};
    double enq_ms = 0;                    // R20: the enqueue thread's last job (ms)
    // sequence state
    int pos = 0;
    int dyn_clock = 0;
    int seed_dc = 0;                    // [dsv4-rel-tierreset]
    float seed_swap_credit = 0.f, seed_nv_credit = 0.f;   // review rel3 H1: the admission rate limiters too
    int seed_swap_t = 0, seed_nv_t = 0;
    std::vector<std::pair<float, int>> seed_card_nv;
    // [d14-200-seedtier] (DSV4_SEEDTIER, default on): the sequence's prompt routing counts [NL * NE] (prefill chunks), the copy
    // at the prompt-end snapshot; per prefill call: why a planned seed was not copied ([NL * NE]), the seeds copied
    // (DSV4_SEEDTIER_CHK) and the counters (ST_*), totals for the exit log
    std::vector<int> st_hist, st_hist_snap;
    std::vector<uint8_t> st_why;
    std::vector<std::pair<int, int>> st_done;
    long st_n[10] = {}, st_tot[10] = {};
    double st_b[2] = {}, st_btot[2] = {};   // bytes: W13 copies from staging, W14 host copies
    bool asplit = false;                // R8 attention split on (o.asplit and P2P between every pair)
    bool hostx = false;                 // release prep [dsv4-rel-hostx]: no P2P: the splits' LL12 receive words live in
                                        // mapped pinned host memory (peers store over PCIe to the host, the owner polls
                                        // there); DSV4_NOHOSTX=1 = the splits off without P2P (as before)
    bool xring_host = false;            // DSV4_XRING=host (more than 3 cards, with P2P): the decode receive rings in pinned host memory
    enum { XB_X1, XB_X1A, XB_X2, XB_X4, XB_N };
    bool xring_shared = false;          // rings in host memory and more than 3 cards: one ring per broadcast message for all
    uint4* xshared[XB_N] = {};
    bool psplit = false;                // R16: non-FP4 pool (M23 / GGUF) split over the cards (DSV4_NOPSPLIT=1 off)
    bool xsplit = false;                // R9 expert split on (o.xsplit, asplit, FP4 dynamic tier or none, no cb3 band)
    bool borrow = false;                // R9 workspace borrowing on (o.borrow, xsplit, FP4 dynamic tier)
    bool gborrow = false;               // R19 [dsv4-r19-pool]: borrowing from the split M23 / GGUF pool (tail of each card's pool)
    size_t borrow_bytes = 0;            // carved bytes per card
    int borrow_rows = 0;                // rows of the current carve (0: not borrowed)
    std::vector<std::tuple<int, int, int>> borrowed;   // (layer, pool index, expert) evicted for the current prefill
    unsigned xseq = 0;                  // forward passes (exchange tags)
    int pass_clock = 0;                 // forward passes of decode (= tokens at one row); NVMe admission ages (r7 M2)
    bool dyn_fp4 = false;
    bool m23conv = false;   // R16: host copies converted from the checkpoint at load (pack.json "convert": "m23")
    XFmt pfmt = XF_CB3;   // R16: format of the non-FP4 dynamic pool (cb3, or M23 for a Maya-budget pack)
    GgState* gg = nullptr;   // R16 [dsv4-gguf-iq]: --gguf-experts (expert bytes from Maya-S's GGUF), else null
    GmState* gm = nullptr;   // release prep [dsv4-rel-gguf]: --gguf (the whole model from the GGUF), else null
    SpState* sp = nullptr;   // [d14-200-s1t7-wire] DSV4_SPARSE=s1 | s1t7: the lane's w2T copies + thresholds, else null
    std::vector<std::vector<double>> use_cnt;   // [dsv4-rel-gguf]: routed-expert counts (learned profile, decayed)
    bool eg_q6k = false;     // [dsv4-rel-gguf]: Engram rows are the GGUF's Q6_K (210 B), else the checkpoint's FP8
    F8 head_q, head_qk[MAXCARDS];   // [dsv4-rel-q8]: Q8_0 head (whole / per-card rows with the head split)
    void* samp = nullptr;    // [dsv4-rel-sample]: sampler block on the last card (null / !samp_on: greedy)
    bool samp_on = false;
    int* h_emit = nullptr;   // pinned: the sampled acceptance [count, tokens]
    float* h_hx = nullptr;             // [dsv4-rel-hostx]: the head input rows in mapped host memory (no-P2P head split)
    float* h_hl[MAXCARDS] = {};               // the other cards' logit slices on their way to the last card (pinned)
    // R13 swap tier: free host FP4 expert buffers (own = separately allocated), homes for evicted experts without a
    // host copy; an admitted FP4-host expert gives its buffer back once resident
    bool swap = false;
    std::vector<std::pair<uint8_t*, bool>> hfree;
    // [dsv4-rel-xswap]: exclusive swap for the GGUF pool on the 128 GB plan: free pinned homes per expert size (a
    // victim without a host copy goes D2H into one; an admitted expert's copy becomes one at visibility)
    bool gswap = false;
    std::map<size_t, std::vector<uint8_t*>> ghome;
    long ngswap = 0, ngrecyc = 0;
    std::vector<uint8_t> nocopy;   // load: resident pool experts whose host copy is not loaded (over the budget)
    long nswap = 0, nrecyc = 0;
    float swap_credit = 0.f;
    int swap_t = 0;
    XReader xr;
    float nv_credit = 0.f;              // NVMe admission budget (o.nv_cap per token, burst 4 tokens)
    int nv_t = 0;
    std::atomic<bool> nv_off{false};    // checkpoint reads failed / not openable: no NVMe admissions (degrade; r9 L1: both threads)
    std::atomic<long> nv_fail{0};
    bool spec_defer = false;            // DSpark verify pass: tier updates wait for the accepted length (review r6 M1/M2)
    std::vector<std::vector<int>> spec_ids;   // per layer: the pass's routed ids, R x TOPK
    std::map<std::string, int> xfd;     // O_DIRECT fds of the checkpoint shards (FP4 admissions)        // dynamic tier over the FP4 slots (packs with FP4 host copies): pool = the slots
                                 // that hold experts with a host copy, reassigned through d_slot
    // run-ahead decode: per layer host buffers / mapped flags
    bool runahead = true;
    bool ra_multi = true;            // run-ahead also for passes of 2..8 rows (DSpark verify); DSV4_NORAM=1 off
    bool ra_on = false;              // the current forward runs ahead
    // R9 enqueue thread (default, DSV4_NOENQT=1 off; turns run-ahead on): all CUDA launches of a forward from a second host thread, the
    // decode thread only waits for routings and runs the CPU lane (the launches leave the lane's critical path)
    bool enq_thread = false;
    std::thread enq_th;
    std::atomic<int> enq_go{0}, enq_done{0};
    std::function<void()> enq_job;
    bool enq_quit = false;
    int ra_R = 1;                    // its rows
    int seq = 0;
    char* h_rp[NL] = {};
    char* d_rp[NL] = {};             // R10: device view of h_rp (mapped)
    volatile int* rflag = nullptr;   // mapped [NL]
    int* d_rflag = nullptr;
    float* hy[NL] = {};              // mapped [MAXR][5120] per layer
    float* d_hy[NL] = {};
    volatile int* yflag = nullptr;   // mapped [NL]
    LinkLane* lk = nullptr;          // [d14-200-i1-link] link lane (DSV4_LINKLANE=dev), else null
    volatile int* pflag = nullptr;   // mapped [NL]: predicted ids of the layer published (L3 prefetch)
    int* d_pflag = nullptr;
    volatile int* hpred = nullptr;   // mapped [NL][PRED_STRIDE]: predicted ids, rows x TOPK
    int* d_hpred = nullptr;
    volatile int* pflag2 = nullptr;  // R11 early prediction (layer l from layer l-1's FFN input): flag, ids
    int* d_pflag2 = nullptr;
    volatile int* hpred2 = nullptr;
    int* d_hpred2 = nullptr;
    std::vector<int> prev_ids;       // [NL][TOPK] last decode token's experts (statistics)
    int* d_yflag = nullptr;           // dynamic-tier token clock: never reset (review r2 M2)
    std::vector<int> toks;
    // [dsv4-images] (vision_rows.h, step_vision.cuh)
    std::unique_ptr<SafeTensors> img_st;   // the image weights' file; none: this start takes no images
    ImageRows images{D};
    std::vector<uint8_t> img_mask;         // of the rows of the running forward
    bool img_on = false;                   // one of them is a position of an image (only inside forward())
    int img_a = 0;                         // rows of the chunk that forward() has dropped: row 0 of a layer is img_mask[img_a]
    int tail_n[4] = {};          // ratio-2 compressor tail rows (0 / 1) per source
    int tc[4] = {};              // compressed rows per source
    // [dsv4-rel4-p2] compressed K/V pool (per source: pages of KVPG rows, the same page ids on every card). The active
    // sequence is one contiguous run [ab, ab + ares) (its view c.src[si].ckv / ik, so every kernel reads it as before);
    // parked sequences keep their runs (a switch back activates them in place, or moves them on the device) until the
    // active one grows into them, then they go to host RAM (or are dropped under memory pressure)
    int kvP[4] = {}, kvcap[4] = {}, ab[4] = {}, ares[4] = {};
    // [dsv4-ctx-lazy] (Card::lzb): pages / rope positions mapped on every card now (kvM, ropeM) and at load (kvB, ropeB)
    bool lz = false;
    int kvM[4] = {}, kvB[4] = {}, ropeM = 0, ropeB = 0;
    std::vector<float> lz_rope[4];       // host rope tables for the full window (cos 0, sin 0, cos 1, sin 1)
    std::vector<std::tuple<int, int, int>> lz_ev;   // (layer, global slot, expert) evicted for the loan
    std::vector<std::tuple<int, int, int>> lz_ev_lent;   // lz_ev entries of slots a give-back kept lent (review L9)
    clk::time_point lz_t_long{};         // the last time the active sequence held pages above the base
    int ctx_cap = 0;                     // [dsv4-rel8-ctxcap] > 0: the load could map only this many positions (maxctx at ready)
    bool lz_seed = false;                // [dsv4-rel8-giveback] --tier-reset: a give-back refills freed slots with their seeds
    long lz_cnt[4] = {};                 // grows, shrinks, slots evicted, chunks from fresh memory
    std::vector<int> kvown[4];   // page owner: 0 free, -1 the active sequence, rid > 0 a parked one
    // [dsv4-rel5-p3] a host copy of evicted rows: pinned when possible (async copies on every card's link), pageable as
    // the fallback; n = bytes in use, cap = the buffer's size (a reused buffer may be larger)
    struct HostKv {
        uint8_t* p = nullptr;
        size_t n = 0, cap = 0;
        bool pin = false;
        bool empty() const { return n == 0; }
        size_t size() const { return p ? cap : 0; }   // review rel5 M2: the archive counts the buffer, not the rows
    };
    struct KvRes {
        int base[4] = {}, np[4] = {}, tc[4] = {};
        HostKv host;                 // after eviction: the rows per source (ckv then ik) from the owner card
        bool dead = false;           // evicted without a host copy (memory pressure)
    };
    std::map<int, KvRes> kvres;
    int kv_rid = 0;
    size_t kv_host = 0;
    long kv_n[5] = {};           // in place, moved, from host, evicted to host, dropped (per conversation; moved: per run)
    std::multimap<size_t, HostKv> kvfree;   // [dsv4-rel5-p3] freed host buffers kept for the next eviction (by cap)
    size_t kvfree_b = 0, kv_pinned = 0;     // cached bytes; pinned bytes held (in use + cached)
    long kvh_n[3] = {};                     // host buffers reused, allocated pinned, allocated pageable
    double kv_floor_gib = 12.0;  // an eviction keeps a host copy only while MemAvailable stays above this (C API: its floor)
    // decode scratch on host
    std::vector<CpuJob> jobs;
    uint8_t* h_egrows = nullptr;
    uint8_t* h_egdz = nullptr;   // [dsv4-dec5-egz] decode staging, mapped: [2 Engram layers][MAXR x 24 rows][264 B]
    int* h_egoff = nullptr;
    uint8_t* h_egbits = nullptr;
    int* h_rows = nullptr;
    float* h_rw = nullptr;
    int* h_pids = nullptr;
    StepTimes* tm = nullptr;
    int dump_step = -1;          // -1: prefill dumps (when o.dump set), >= 0: decode step index
};

// review r9 H1: global slot g lies in its card's borrowable tail (overwritten by long prefills): its expert must stay in
// the pool (evicted / restored by borrow_ws), so the memory guard and the host RAM plan never make it static
static bool in_tail(const Engine* E, int g) {
    if (!E->borrow || g < 0) return false;
    const Card& k = E->cards[gs_card(g)];
    return gs_idx(g) >= k.used_slots - k.nborrow;
}

// review r9 M4: bounded host spin on a device-written (mapped) flag: every ~1 ms of spinning after the first second it
// probes the CUDA context (a GPU trap is sticky: any call returns it) and aborts with the error; 120 s without the
// flag and without an error aborts too (never a silent hang)
static void hspin(Engine* E, const volatile int* f, int v, const char* what);
// R10: true on the thread that is capturing the decode step graph (its launches go to the capture streams; host-side work
// of the step is done at the step boundary instead)
static thread_local bool tl_cap = false;
static int g_wl = -1;   // layer the decode thread is processing (diagnostics)
// R11 predictor records (DSV4_PREDREC=PREFIX): per decode position (mod REC_T) and layer the FFN router input x, the
// predictor input xp (fp16, written by the GPU into mapped host memory), the routing ids, the predicted ids, the
// prefetched ids and the residency at routing time; dumped to PREFIX_<k>.bin at each reset / destroy
constexpr int REC_T = 512;
struct RecRow { short ids[TOPK], pred[TOPK], pref[TOPK]; short npref, pad; uint8_t res[NE / 8]; };
static const char* g_rec = getenv("DSV4_PREDREC");
static __half* g_rec_x = nullptr;     // mapped [REC_T][NL][2][D]
static __half* g_rec_dx = nullptr;
static std::vector<RecRow> g_rec_rows;   // [REC_T][NL]
static thread_local int tl_rec_s = 0;   // position of the layer being enqueued (capture runs one step ahead)
static const bool g_admlog = getenv("DSV4_ADMLOG") != nullptr;   // R11: admission issue / apply log (M1 diagnosis)
// dsv4-fut [dsv4-fut-rec]: routing records of every pass (DSV4_FUTREC=PREFIX, off = no work): int32 words, tagged
//   1 layer : l, R, pass_clock, dyn_clock, npred, ids[R*TOPK] (-1: left out), pred[npred], res[12], pend[12] (bitmaps)
//   2 commit: R, accepted rows, pass_clock, dyn_clock, pos, lookup, row tokens[R], accepted tokens[accepted rows]
//   3 prefill chunk: l, n, dyn_clock, counts[NE]
// kept in host memory, written to PREFIX_<k>.bin at each reset / destroy
static const char* g_fut = getenv("DSV4_FUTREC");
static std::vector<int32_t> g_fut_buf;
static std::mutex g_fut_mu;
static int g_fut_k = 0;
static int g_rec_s = 0, g_rec_lo = 1 << 30, g_rec_hi = -1, g_rec_k = 0;
__global__ void k_rec(const float* x, __half* dst) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < D) dst[i] = __float2half_rn(x[i]);
}
static int g_htrace = getenv("DSV4_HTRACE") ? atoi(getenv("DSV4_HTRACE")) : -1;   // R10: per-layer hashes at this decode pos
static unsigned long long* g_hh = nullptr;   // mapped [NL]: hash of h after each layer (graph)
static unsigned long long g_lx[NL], g_ly[NL];
static int g_lid[NL][TOPK];
static unsigned long long hhash(const void* p, size_t n) {
    const uint32_t* w = (const uint32_t*)p;
    unsigned long long h = 0;
    for (size_t i = 0; i < n; i++) {
        unsigned long long v = (unsigned long long)w[i] * 0x9E3779B97F4A7C15ull + i;
        h += v ^ (v >> 29);
    }
    return h;
}
static inline int kseq(const Engine* E) { return tl_cap ? E->cseq : E->seq; }   // seq baked into the step's kernels
static void cap_wait(Engine* E);

