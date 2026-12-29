// Inkling engine: engine structs. Lines 3980-4062 of src/inkling/ink.cu before the split.
// Holds: dmalloc, Layer, AppState (one layer application), DLayer (drafter layer), TpCtx.
// A piece of engine.cu, included there inside namespace ink after head.cuh; not a standalone header.
// ---------------------------------------------------------------- engine
static void* dmalloc(size_t n, size_t* tot) {
    void* p = nullptr;
    CU(cudaMalloc(&p, n));
    *tot += n;
    return p;
}


struct Layer {
    bool full = false, loop = false;
    int NP = 0, offK = 0, offV = 0;   // fused projection rows: [q r gate sink | k (+kdyn) | v (+vdyn)]
    bf16* Wp = nullptr;               // [NP][H] BF16 (only with INK_BF16KEEP=1: A/B against the 12-bit path)
    bf16* Wo = nullptr;               // [H][QD]
    G12Args qp12{}, wo12{};           // the same matrices in G15 (lossless 12-bit), planes only
    G12Args qp8{}, wo8{};             // [ink-n4-int8] TP rank: the decode GEMVs' INT8 g128 planes (INK_DENSE8=1)
    float *qs = nullptr, *rs = nullptr, *proj = nullptr, *projT = nullptr;   // projT: [REL][DREL] copy of proj ([ink-attn-pT])
    float *kw = nullptr, *vw = nullptr;   // local [KVD][4], full [4][KVD]
    float *aw = nullptr, *mw = nullptr;   // [H][4]
    bf16 *nq = nullptr, *nk = nullptr, *nv = nullptr, *nm = nullptr;   // local: nq = attn_norm
    float* aq = nullptr;   // attention_input query (1 or 3 x H), null for layer 0
    float* mq = nullptr;   // mlp_input query
    bf16* Wr = nullptr;
    float* rb = nullptr;
    int fmt = 0;
    uint8_t *c13 = nullptr, *s13 = nullptr, *c2 = nullptr, *s2 = nullptr;
    float *f13 = nullptr, *f2 = nullptr;
    uint8_t *m13 = nullptr, *m2 = nullptr;   // [ink-tp-tcx] MXFP8: max scale byte per (rank) expert row (only with INK_TCX_MIN)
    bf16 *gd[4] = {}, *gf[4] = {}, *gg[4] = {};   // controllers attn(q), k, v, mlp
    // [ink-tp-dec1] the rank's rows of the fused projection: qp12 holds NPr gathered rows (q side [0, qr1), k [qr1, qr2),
    // v [qr2, NPr)), qmap[r] = the row in the full layout of P (null: all rows, in order); woR the rank's column chunks
    int NPr = 0, qr1 = 0, qr2 = 0;
    int* qmap = nullptr;
    G12Args woR{};
    // [ink-tp-pf] batched TP prefill: contiguous runs of the gathered rows (rank row, full-layout row, length, input
    // 0 q / 1 k / 2 v) for one cuBLAS GEMM each into the full layout of P; the rank's wo columns as BF16 [H][256 nc]
    std::vector<std::array<int, 4>> qruns;
    bf16* woB = nullptr;
    // [ink-pf3-qkv] the rank's compact P layout (ldp NPr, columns = the gathered rows): shifts dX = full column of
    // segment X's first rank element - its compact column; K / V (+ taps) blocks at cK / cKt / cV / cVt
    int dq = 0, dr = 0, dg = 0, ds = 0, cK = 0, cKt = -1, cV = 0, cVt = -1;
    bool pcok = false;   // pf3_review M1 / M2: whole GQA groups on the rank and 16 B aligned segment starts
};

struct AppState {   // one layer application (48): K/V cache + conv states
    bf16 *K = nullptr, *V = nullptr;
    int cap = 0, ring = 0;
    float *kst = nullptr, *vst = nullptr, *ast = nullptr, *mst = nullptr;
    float *kh = nullptr, *vh = nullptr, *ah = nullptr, *mh = nullptr;   // verify: raw conv inputs of the rows [VR][C]
    bf16 *K0 = nullptr, *V0 = nullptr;   // [ink-tp-dec1] the allocations (K / V are based so that KV head kv0 is in place)
    size_t kvb = 0;                      // their bytes
    // [ink-kv-bits] bytes of a K (or V) row of this application (rings: BF16; pool: the engine's form, kv_form.h) and the pool's
    // scale plane of the packed forms [KV head][POOL][scb], based as K / V are
    int cb = HD * 2, scb = 0;
    uint8_t *Sc = nullptr, *Sc0 = nullptr;
    void shift(ptrdiff_t rows) {   // K / V / scales moved by whole rows
        K = (bf16*)((uint8_t*)K + rows * cb);
        V = (bf16*)((uint8_t*)V + rows * cb);
        if (Sc) Sc += rows * scb;
    }
    size_t plane() const { return (size_t)cap * cb; }   // bytes of a KV head's rows of K (or V)
};
struct DLayer {   // drafter layer (BF16 as stored)
    bf16 *dn, *iln, *pln, *qn, *kn, *knc, *Wqkv, *Wkvc, *Wo, *Wgu, *Wd;
    G12Args Wqkv12{}, Wgu12{};   // [ink-dr-g15] lossless 12-bit copies (tensor-core GEMV); BF16 kept only for A/B 98
    G12Args Wgu12r{};            // [ink-tp-drv2b] TP: the rank's gate | up rows [f0, f0 + nf) (G15)
    bf16* Wdr = nullptr;         // [ink-tp-drv2b] the rank's down columns [H][nf]
    G12Args Wqkv12r{};           // [ink-tp-dra] TP: the rank's q | k | v head rows (G15)
    bf16* Wor = nullptr;         // [ink-tp-dra] the rank's o_proj columns [H][nq HD]
    int f0 = 0, nf = 0;
};

// [ink-tp-dec1] state shared by the ranks of one TP engine (one per Engine; ranks = Engine::Impl, one host thread each)
struct TpCtx {
    int N = 1;
    std::vector<Engine::Impl*> R;
    std::vector<int> devs;
    std::vector<TpShard> plan;
    TpBarrier bar;
    TpPool pool;
    bool push = false;   // ranks on distinct devices with peer access: P2P push collectives; else all on one device (direct)
    File file;           // one mapping for all ranks (replicated uploads are shared by device: key = mapped bytes)
    std::mutex rep_mu;
    std::map<std::tuple<int, const void*, size_t, int>, void*> rep;   // (device, host bytes, size, kind) -> device copy
    std::map<int, int> per_dev;   // ranks per device
    // review tp M2: abort word (pinned, mapped, portable): set by a failing rank, polled by every collective's wait loop
    unsigned* abort_h = nullptr;
    const unsigned* abort_d = nullptr;
    bool pf_ok = true;   // [ink-tp-pf] every rank's expert units fit the prefill expert GEMM tiles (else: decode-row prefill)
    // review tp3 M2: a pending TP prompt-end snapshot: every rank's async blob, assembled into *pend_out by ring_finalize
    std::vector<std::vector<unsigned char>> pend;
    std::vector<unsigned char>* pend_out = nullptr;
};
