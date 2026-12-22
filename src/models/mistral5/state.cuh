// Host state: one Card per GPU (weights, per-row state, work vectors, captured steps). Piece of engine.cu.

// hybrid_layer_pattern: M GDP mixer, * sparse MQA mixer, - dense FFN, E MoE. A block is a mixer and the FFN after it.
static const char* const PATTERN = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";
struct Block { int L; bool mqa; char ffn; int F; };   // tensor index of the mixer, 'E' / '-' / 0, tensor index of the FFN
static std::vector<Block> make_blocks() {             // MoE tensors sit under the index of their mixer, dense ones under their own
    std::vector<Block> b;
    for (int i = 0; PATTERN[i]; i++) {
        const char c = PATTERN[i];
        if (c == 'M' || c == '*') b.push_back({i, c == '*', 0, -1});
        else b.back().ffn = c, b.back().F = c == '-' ? i : b.back().L;
    }
    return b;
}
// (the split over the cards: state_split.h)
struct Mat {   // a weight matrix on a card
    char* p = nullptr;
    int rows = 0, nb = 0, fmt = 0, tc = 0;                                // nb: blocks of 32 columns; tc: rows in order, fragment tiles, by column (2)
    int trows() const { return tc == 2 ? 128 : tc ? 16 : 4; }
    u64 tile() const { return tc == 2 ? nb * cpiece(fmt) : tc ? tc_tile(fmt, nb) : row_tile(fmt, nb); }
    u64 bytes() const { return (u64)rows / trows() * tile(); }
};
constexpr int SIGB = 14, NSIG = 41 * SIGB * 32;                           // dependency counters: cache lines per block (the last one: head), words
struct Read { const bf16* nw = nullptr; float c[3] = {}; };               // one normalised read of the streams
struct Write { float ret[3] = {}, wc[3] = {}; };
struct Layer {
    Mat gdp, wo, db;                  // GDP: q, k, v, gate rows; MQA: q, k, v rows. db: decay + beta, or index key + weights_proj (bf16)
    Mat iq;                           // MQA: index query
    char* s2c = nullptr;              // s2 by column for the decode step (the prefill reads the tiles)
    Mat rd, ew1, ew2, up, s1, s2;     // router + latent down; experts (512 copies); latent up; shared or dense FFN
    float4* cw = nullptr; float *ea = nullptr, *dt = nullptr; bf16* onw = nullptr;   // GDP: conv taps, exp(A_log), dt_bias, output norm
    bf16 *qw = nullptr, *qb = nullptr, *kw = nullptr, *kb = nullptr;                 // indexer LayerNorms
    unsigned char *lo1 = nullptr, *lo2 = nullptr;                                    // row scales of the experts for the INT8 prefill [512][rows]
    float *y = nullptr, *ydb = nullptr;                                              // GDP, steps with several rows: the rows of the last step until commit
    float* bias = nullptr; bf16* lnw = nullptr;                                      // router bias, latent norm
    KvC kc;                           // Config::kv_ram: the layer's cache of K/V rows; kv then points into host memory
    float *S = nullptr, *hist = nullptr; int g = 0; char *kv = nullptr, *ik = nullptr;   // state of the sequences: its place in page 0 of the pool (kv_split.h, Pages); g: which page of a recurrent state
    Read mix, sc, ffn; Write wmix, wffn;
};
struct Sub { const char* name; int first, n; };
struct Lab { std::string name; int blocks; double bytes; int ar; std::vector<Sub> sub; };   // ar: a block that holds an exchange, -1 none

struct Card {
    int r = 0, seqs = 1, rows = 1, ctx = 0;   // sequences with a state; copies of the work vectors (rows of a step at most)
    int nr = 1;                       // rows of the step being captured
    int sm = 82;                      // SMs of the card
    // Blocks of a job that walks over a matrix (any number of them does the same work): at82 on a card of 82 SMs, where they were tuned, as many per SM on others. Written as numbers they left
    // SMs of a larger card idle and took a second round on a smaller one (74 SMs: the last 8 of 82 blocks waited for a place). most: what a table behind them holds
    int spread(int at82, int most = 1 << 30) const { return std::min(std::max(at82 * sm / 82, 1), most); }
    bool pass = false;                // the vectors of the MTP passes over many sequences (Impl::mb)
    bool mr = false;                  // it runs the kernels for several rows
    bool smp = false;                 // it has sampled rows
    bool solo = false;                // Config::seqs > 1, but all its rows are of one sequence: the kernels for few rows, its state fetched ahead
    bool split = false; int turn = 0; // Config::kv_split: the card holds the positions of its turn (kv_split.h)
    const KvMap* km = nullptr;        // which ones: Impl::km
    bool lastk = false;                // the MTP layer: attends to the last Config::topk positions and scores nothing (M5_MTP_WIN)
    char *rsc = nullptr, *hx = nullptr; float* qa = nullptr; int *own = nullptr, *nown = nullptr; float* csc = nullptr; int* cpo = nullptr; unsigned* hint = nullptr;   // of it (attention_split.cuh): received scores, received queries and sums; queries of all heads; selected rows held here; hint: SgP
    bool st = false;                  // the step being captured has steered rows: its launches take the kernels of steer.cuh
    StrP stp{};                       // the vectors and the choice of every sequence; st 0: none loaded
    bool raw = false;                 // unrounded activations: K/V and index keys in bf16
    cudaStream_t s = nullptr;
    u64 used = 0;
    std::vector<void*> mem;
    std::vector<Layer> L;
    Mat head;
    char* head4 = nullptr;            // the 4-bit screen of the head
    Read out;                         // the read before the head
    float kmin = 0, kscale = 0;       // fixed-point range of the router keys
    Ctl* ctl = nullptr; unsigned *sig = nullptr, *forced = nullptr; int fstr = 0;
    char* recv = nullptr;
    // work vectors, `rows` copies at the strides of kernels.cuh
    float *R, *ss1, *ss2, *ssl, *sso, *y, *ydb, *yrd, *w2p, *pwo, *psh, *pup, *isc, *part, *ew;
    bf16 *x1, *x2, *xo, *lat, *latn, *a1, *as;
    int *ids, *sel; unsigned* selg; float2 *best, *cand, *full; float *ub, *top;
    // steps with several rows (step_rows.cuh): converted inputs of the GEMVs (the indexer's query of its own), their sums and norms, expert list
    unsigned *xp = nullptr, *xq = nullptr; float *xs = nullptr, *rout = nullptr, *gpart = nullptr;   // gpart: GdpW
    UnionL* un = nullptr;
    float2* nz = nullptr; float4 *thr = nullptr, *win = nullptr, *cs = nullptr, *ab = nullptr; float* dots = nullptr;   // head_sample.cuh; all logits of a row for the host
    ListP le{}, lf{};                 // non-zero columns of w2: of the experts, [row * TOPK + slot]; of the shared expert or dense FFN, [row]
    std::map<std::array<int, 3>, cudaGraphExec_t> graph;                  // per number of rows, context bucket and kernels: 1 those for several rows, + 2 with sampled rows, + 4 all of one sequence of several, + 8 with steered rows
    std::vector<Lab> labs; u64* plog = nullptr;

    void use() const { CU(use_rank(r)); }
    template <class T> T* mal(u64 n, bool zero = false) {
        void* p = nullptr;
        const u64 b = (n * sizeof(T) + 255) & ~255ull;
        const cudaError_t e = cudaMalloc(&p, b);
        MCHECK(e == cudaSuccess, "card %d: cannot allocate %.2f GiB (%.2f GiB in use by the engine): %s", r, b / 1073741824., used / 1073741824., cudaGetErrorString(e));
        mem.push_back(p), used += b;
        if (zero) CU(cudaMemset(p, 0, b));
        return (T*)p;
    }
    // A receive buffer of the tagged-word exchanges, zeroed: peers write it, only this card polls it. With P2P in its own memory; without (hrx) in pinned host memory, which every card
    // reaches at the same address: the kernels, their order and the tags are the same. A 16-byte word is one aligned store and one aligned load over PCIe too, so it never arrives in parts
    bool hrx = false; std::vector<void*> hmem;
    char* rx(u64 n) {
        if (!hrx) return mal<char>(n, true);
        hmem.push_back(link_alloc(n, dev_of(r)));
        return (char*)hmem.back();
    }
    void drop_rx(void* p, u64 n) {    // gives a buffer of rx(n) back
        if (!hrx) { drop(p, n); return; }
        hmem.erase(std::find(hmem.begin(), hmem.end(), p));
        link_free(p);
    }
    void drop(void* p, u64 n) {       // gives a buffer of mal<char>(n) back
        CU(cudaFree(p));
        mem.erase(std::find(mem.begin(), mem.end(), p)), used -= (n + 255) & ~255ull;
    }
    u64 kvb() const { return raw ? KvF<true>::kvb : KvF<false>::kvb; }   // bytes of a K/V row, of an index row
    u64 ixb() const { return raw ? KvF<true>::ixb : KvF<false>::ixb; }
    int held(int n) const { return split ? km->held(turn, n) : n; }       // cache rows of the card for the first n positions
    int pr() const { return split ? km->pr(turn) : KVPG; }               // cache rows of a page
    char* pool = nullptr; int* pgt = nullptr; u64 pb = 0; int np = 0;    // the pool, its page table [sequence][np], bytes of a page, pages of a sequence at most
    // Config::kv_ram: pool and pb hold the index rows only; the K/V rows of a page lie in host memory, kpb bytes per page (else kpb = pb); state page q at spool + q * sb (else pool, pb);
    // pbf: bytes of a page of one card in host copies (move()), the same in both modes; pbo: its place there behind the cards before. An uneven split: all of them differ by card
    u64 kpb = 0, sb = 0, pbf = 0, pbo = 0; char* spool = nullptr; bool ram = false;
    Pages pages() const { return {pgt, np, (int)(kpb / kvb()), (int)(pb / ixb())}; }
    u64 ss() const { return sb / 4; }                                    // floats between two state pages
};

constexpr int ROWS_FEW = 8;            // steps with more rows take the kernels that walk over the weights (GdpW, BfW, ColW, UpW): 6 rows of 2 conversations 5.3 % slower with them, 8 rows of 2, 4, 8 conversations 4.7, 4.1, 3.5 % [m5-rows-few]
struct Mtp { Mat lin; unsigned* full = nullptr; bf16 *inb = nullptr; float* z = nullptr; bf16 *ne = nullptr, *nh = nullptr, *in = nullptr, *h = nullptr, *u = nullptr; char* low = nullptr; };   // u, low: the draft head's directions and its rows on them (0: the 4-bit screen of the full head). MTP: this card's input columns of mtp_linear, its input norms, inputs [row][MXS]; the head input of a draft
struct BatchRow { int seq, pos, tok, src; };   // a row of a pass over many sequences; src: MtpSrc
struct MtpRow { int pos, tok, src; };  // a row of a pass: position, the token after it, row of the main step with its head input
// GiB that a pool of Config::pool = -1 (and context_that_fits) leaves free on card g: graphs and CUDA's own buffers, 0.75 GiB; a card that drives a display 0.5 GiB more for the
// desktop (at 0.75 GiB a 1M start left 250 MiB free on that card and the browser drew artifacts; Flash-Next's 1 GiB halved the 1M context, as this card bounds the pool). QE_RESERVE_GB
// (GB per card, "0.8,3,0.8", the 27B's convention: src/common/vram_reserve.h) sets it. Read once, logged once
inline double pool_spare(int g) {
    static const qe_reserve::Reserve r = [] {
        qe_reserve::Reserve x = qe_reserve::per_card(NG, 0.75 * 1073741824., 1.25 * 1073741824., env_str("QE_RESERVE_GB"), "QE_RESERVE_GB");   // GB kept free per card beside the K/V pool, "0.8,2,0.8"; default 0.75 GiB, 1.25 on a card that drives a display
#if M5_NG == 4
        // four small cards: their pool is too small to lend the image encoder its room, so its card keeps that free
        if (const char* t = env_str("M5_VISION_ROOM")) {   // set by the server with --vision 1: card:bytes of the largest image
            int g = -1; double b = 0; cudaDeviceProp d;
            if (sscanf(t, "%d:%lf", &g, &b) == 2 && g >= 0 && g < NG && cudaGetDeviceProperties(&d, dev_of(g)) == cudaSuccess && d.totalGlobalMem < 20ull << 30 && x.bytes[g] < b + (192 << 20))
                x.bytes[g] = b + (192 << 20), x.from[g] = "room for the image encoder, --vision 1";
        }
#endif
        fprintf(stderr, "mistral5: VRAM kept free beside the K/V pool: %s\n", x.line().c_str());
        return x;
    }();
    return r.bytes[g] / 1073741824.;
}
// Cold experts (load.cuh): GiB that the experts leave free on a card beside pool_spare, for the buffers after the load, graphs and the K/V pool; M5_COLD_KEEP_GB sets it
constexpr double COLD_KEEP_GB = 4.0;
constexpr double STALL_S = 10;        // host: cards that finish no prefill block or no token for this long have stopped
// the first non-finite value of a row (bad_at), reported by a card: the row's state is lost
static void check_bad(unsigned x, int row, const std::string& at) {
    static const char* const kind[3] = {"the streams before block", "the mixer of block", "the FFN of block"};
    MCHECK(!x, "row %d: NaN or Inf in %s %d at %s; the sequence cannot go on, a reset clears it", row, kind[(x - 1) % 3], (int)(x - 1) / 3, at.c_str());
}

#ifdef _WIN32                          // the host array of K/V rows (step_pool.cuh, pool_init)
static void free_kv(char* p, u64) { cudaFreeHost(p); }
#else
static void free_kv(char* p, u64 n) { munmap(p, n); }
#endif
struct RowAdj;                         // step_sample.cuh
struct Engine::Impl {
    Config cfg;
    std::vector<Block> blocks = make_blocks();
    std::array<Card, NG> c;
    LinkPick link{};                  // P2P or host memory between the cards (exchange_comm.cu)
    bf16* emb = nullptr;              // embedding table, pinned host memory
    volatile u64* out = nullptr;      // [rows][OUTN] {position + 1, argmax}, written by card 0
    // steps with several rows (cfg.rows > 1): their rows, a ring by step tag; [rows] {step tag, bad_at, argmax}, written by card 0
    RowTab* tab = nullptr; volatile u64* outr = nullptr;
    volatile u64* outt = nullptr;     // steps with sampled rows: {step tag, best token} of a row
    // sampling (step_sample.cuh): the rule of every sequence, all logits of a row in host memory per card [HROWS + 1], counters
    std::vector<Sampling> samp; float* hdots[NG] = {};
    long long host_picks = 0; double host_secs = 0;
    // steering (step_steer.cuh): the choice of every sequence and of the spare one, as the cards have it; empty: no vectors
    std::vector<Steer> str;
    void steer_init();
    bool steered(int seq) const { return !str.empty() && str[seq].vec >= 0; }
    template <class V> bool any_steered(const V& rows) const { for (const auto& x : rows) if (steered(x.seq)) return true; return false; }
    void row_logits(int at);
    std::vector<char> cache(const std::array<Card, NG>& v, size_t layer, int seq, int n, bool index);   // step_split.cuh
    int host_pick(int at, int pos, const Sampling& s, const unsigned* mask, const RowAdj& adj);
    // the pool (step_pool.cuh): pages per sequence, of K/V and of the recurrent state; the spare one comes last
    std::vector<std::vector<int>> pages; std::vector<std::array<int, SPG>> spages; int npages = 0;
    // Config::kv_ram (step_pool.cuh): pages of a state (1 without), the cards' host arrays of K/V rows, pages registered from 0 on, the start line
    int sr = 1; char* hkv[NG] = {}; int* kmap[NG] = {}; std::vector<char*> regs[NG]; u64 hlen[NG] = {}; int pinned = 0; std::mutex pin_mu; std::string ram_line;
    const unsigned short* heat_ids[64] = {};   // block b: checkpoint id of each expert place (moe_heat.h) when the experts are in heat order, else null (places = ids)
    int ck_id(int b, int place) const { return heat_ids[b] ? heat_ids[b][place] : place; }   // test output (--check, --taps) names checkpoint ids (review 8 N-L2)
    bool ram_pin(int top);            // host rows of pages below top+1 registered (slabs of RAM_SLAB pages)
    int ram_unpin(int top);           // host rows above the slab of page top given back (no page there held, nothing in flight); pages released
    // the pool's VRAM per card: one address range (memory_vmm.h) mapped in chunks; chunks that lie wholly in pages lent to the vision encoder are given to the driver (step_pool.cuh, unmap_pages)
    qe_vmm::Range vr[NG];
    PinPlan pins;                                       // host RAM for the cold experts of all cards (load_pins.h), read once before the cards load
    std::vector<qe_vmm::Range> xr[NG]; int ncold[NG] = {}; u64 coldb[NG] = {};   // Config::cold: per card the ranges of the routed experts (VRAM, then host memory), experts per layer in host memory
    ::bf16* img = nullptr; size_t img_cap = 0;   // image table (img_table.h), rows; mapped host memory read by emb_row
    bool tok_ok(int t) const;         // a token id, or a row of the image table
    void pool_init();
    // an uneven split of the positions (kv_plan.h): the split (the equal one until pool_init), its two-ended pool, rows of a layer's cache per card
    KvMap km = kv_even(); KvEnds ends; int cache_rows[NG] = {};
    bool pool_uneven(int S, int nl, long long even, bool vram, double tok, std::string& bound);   // step_uneven.cuh
    double host_page() const { double n = 0; for (const Card& k : c) n += (double)k.kpb; return n; }   // host bytes of a page, all cards
    bool page_ok(int p) const { return ends ? p > 0 && p < npages : pool_page(p, npages, sr); }
    std::array<int, SPG> spare() const { return spare_state(ends ? ends.nst - 1 : 1); }
    void set_pages(int seq);          // the tables on the cards
    cudaStream_t xs[NG] = {}; char* stage[NG][2] = {};   // of move(): a copy stream and two pieces of pinned memory per card
    float* gdp_state(const Card& k, const Layer& l, int seq) const { return l.S + spages[seq][l.g] * k.ss(); }
    float* ring(const Card& k, const Layer& l, int seq) const { return l.hist + spages[seq][l.g] * k.ss(); }
    std::vector<char> rows(const Card& k, const Layer& l, int seq, int n, bool index);   // the first n rows that the card holds
    std::vector<int> spos;            // per sequence: the next position
    std::vector<unsigned> sbad;       // per sequence: bad_at, 0 while it is alive
    struct { std::vector<Row> rows; std::vector<int> at, out; int n = 0; bool open = false, mr = false; } last;   // the last step(); n: its places, 0: none since the reset
    int pos = 0;                      // steps of run() and prompt tokens since the reset (the rows run in lockstep)
    bool apart = false;               // after prefill_each(): the sequences are at different positions, run() cannot go on
    unsigned step = 1000;             // host copy of Ctl::step; the first tag differs from zeroed receive buffers
    bool dead = false;                // a card has stopped: nothing on the cards can be waited for or freed any more
    std::vector<int> buckets;         // index capacities with a captured step

    // MTP drafter (cfg.mtp > 0, step_mtp.cuh): a card's vectors and captured passes, its one layer in L[0]; rows of a pass, a ring by tag; {tag, probability, draft} by tag
    std::array<Card, NG> mt; std::array<Mtp, NG> mx;
    MtpTab* mtab = nullptr; volatile u64* mout = nullptr;
    std::vector<bf16> dirs;           // directions of the cheap draft head [DR][H]; empty: the full head's screen
    unsigned mstep = 1000;            // tag of the next pass
    // passes over the rows of many sequences (step_batch.cuh): their vectors, rows and sources by tag, {tag, probability, draft} [tag & 7][row]
    std::array<Card, NG> mb;
    RowTab* btab = nullptr; MtpSrc* bsrc = nullptr; volatile u64* bout = nullptr;
    unsigned bstep = 1000;
    struct Batch; std::unique_ptr<Batch> batch;
    // lookup drafts (Config::lookup, step_plan.h): per sequence its history, back-off and chance; 0: lookup is off
    std::vector<LkSeq> lk;
    std::unique_ptr<RoundCosts> rcost;   // of Engine::round
    RoundCosts& costs() { if (!rcost) rcost.reset(new RoundCosts(cfg.gdp8)); return *rcost; }
    LkSeq* lks(int seq) { if (!cfg.lookup || !cfg.mtp) return nullptr; if (lk.empty()) lk.resize(cfg.seqs); return &lk[seq]; }
    int pass_bucket(int n) const { const int b = bucket(n); return mt[0].lastk && b > cfg.topk ? buckets.back() : b; }   // of a pass: with Card::lastk the context does not matter
    void batch_init(int r);
    void batch_pass(Card& d, int cap, bool fill);
    void batch_warm();
    void batch_capture(int size, int cap, bool fill);
    unsigned batch_launch(const std::vector<BatchRow>& rows, int size, bool fill);
    Draft batch_wait(unsigned tag, int row);
    void mtp_init(int r);
    void mtp_pass(Card& d, int rows, int cap);
    void mtp_capture(int rows, int bucket);
    bool noisy(int seq) const;             // its drafts are chosen with the sampler's noise
    unsigned mtp_launch(const std::vector<MtpRow>& rows, int seq, int last);
    Draft mtp_wait(unsigned tag);

    Card& peer(const Card& c, int g) { return c.pass ? mb[g] : this->c[g]; }
    struct Prefill;                   // prefill.cuh
    std::unique_ptr<Prefill> pf;

    struct Taps;                      // step_taps.cuh, test only
    std::unique_ptr<Taps> taps;
    void tap_init();
    void tap_block(Card& c, int b);

    Impl(const Config& x, std::nullptr_t) : cfg(x.resolved()) {}
    explicit Impl(const Config& x);   // delegates to the one above, so ~Impl runs if it throws
    ~Impl();
    bool pf_owner() const;            // prefill.cuh: the owner of a token computes its router and decay rows for all cards
    void load();
    void load_card(const SafeTensors& st, int r);
    // step_launch.cuh: the launches of one step on a card
    void launch_begin(Card& c);
    void launch_block(Card& c, int b, int cap);
    void launch_end(Card& c);
    void rows_block(Card& c, int b, int cap);   // step_rows.cuh: launch_block for steps with several rows
    const unsigned* cnt(const Card& c) const { return c.pass ? mx[c.r].full : tab ? c.ctl->cnt : &c.ctl->step; }   // for tags, by row; passes: CountFull; plain decoding has one row, in every step
    ArP ar(Card& c, int idx, const float* p0, const float* p1, const Write* w, const Read* r1, const Read* r2, bool ln);
    // step.cuh
    int bucket(int n) const;
    void capture(int rows, int bucket, bool mr, bool smp = false, bool solo = false, bool st = false);
    void sync_ctl(Card& c, const unsigned* pos0, const unsigned* tok0, const unsigned* nforce);
    void alive() const { MCHECK(!dead, "a card has stopped, the engine cannot go on; restart the process"); }
    void sync_all() { for (auto& x : c) { x.use(); CU(cudaStreamSynchronize(x.s)); } }
};
