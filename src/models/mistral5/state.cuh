// Host state: one Card per GPU (weights, per-row state, work vectors, captured steps). Piece of engine_base.cuh.
#include "state_pack.cuh"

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
    // Whole matrices for the owner of a token in the prefill (load_own), the same bytes on every card: shared or dense FFN (s1 is then this card's rows of fs1, and s2 has no tiles any more: the steps read
    // s2c), latent up and the GDP's wo in the cards' pieces one behind the other (up, wo: this card's one among them)
    Mat fs1, fs2; char *fup = nullptr, *fwo = nullptr;
    float4* cw = nullptr; float *ea = nullptr, *dt = nullptr; bf16* onw = nullptr;   // GDP: conv taps, exp(A_log), dt_bias, output norm
    bf16 *qw = nullptr, *qb = nullptr, *kw = nullptr, *kb = nullptr;                 // indexer LayerNorms
    unsigned char *lo1 = nullptr, *lo2 = nullptr;                                    // row scales of the experts for the INT8 prefill [512][rows]
    float *y = nullptr, *ydb = nullptr;                                              // GDP, steps with several rows: the rows of the last step until commit
    float* bias = nullptr; bf16* lnw = nullptr;                                      // router bias, latent norm
    unsigned* hits = nullptr; unsigned short *tie = nullptr, *inv = nullptr;         // moe_promote.cuh: picks by place (card 0), the first number of the expert of a place, the place of a first number
    KeepP keep{};                     // experts of the decode steps that stay in VRAM (moe_keep.cuh)
    unsigned short* xt = nullptr;     // XTAB: the layer's table of places [512][w1, w2] (moe_tab.cuh); ew1.p and ew2.p are then the base of the places, and an expert's number its place
    KvC kc;                           // Config::kv_ram: the layer's cache of K/V rows; kv then points into host memory
    float *S = nullptr, *hist = nullptr; int g = 0; char *kv = nullptr, *ik = nullptr;   // state of the sequences: its place in page 0 of the pool (kv_split.h, Pages); g: which page of a recurrent state
    Read mix, sc, ffn; Write wmix, wffn;
};
struct Sub { const char* name; int first, n; };
struct Lab { std::string name; int blocks; double bytes; int ar; std::vector<Sub> sub; };   // ar: a block that holds an exchange, -1 none

struct Card {
    const Shape* shape = nullptr;             // of the engine: what every card holds
    bool dry = false;                         // a card on paper: its allocations are counted (used), nothing is allocated (memory_need.cuh)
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
    bool counts = false;               // the buffers of the scores have the size that the selection by a cutoff needs (step_split.cuh, counts_only)
    bool lastk = false;                // the MTP layer: attends to the last Config::topk positions and scores nothing (M5_MTP_WIN)
    char *rsc = nullptr, *hx = nullptr; float* qa = nullptr; int *own = nullptr, *nown = nullptr; float* csc = nullptr; int* cpo = nullptr; unsigned* hint = nullptr;   // of it (attention_split.cuh): received scores, received queries and sums; queries of all heads; selected rows held here; hint: SgP
    bool st = false;                  // the step being captured has steered rows: its launches take the kernels of steer.cuh
    StrP stp{};                       // the vectors and the choice of every sequence; st 0: none loaded
    int form = KV_FP8;                // of the K/V rows (kv_form.h)
    SelProbe* probe = nullptr;        // set: launch() launches nothing and only says here what its selections need and what the card holds (Impl::longest_context)
    cudaStream_t s = nullptr;
    u64 used = 0;
    Packed pk, sh;                    // what stays: seen by this card alone, by its peers too. peers: they can
    bool peers = false;
    // The slices of the matrices that the owner of a token may get whole for the prefill (load_own.cuh), by kind: 0 shared experts and latent up, 1 the GDP's wo, 2 dense FFNs. They go as a whole then
    Packed sl[3];
    std::map<void*, Packed> alone;    // of lone()
    std::vector<Layer> L;
    Mat head;
    char* head4 = nullptr;            // the 4-bit screen of the head
    Read out;                         // the read before the head
    float kmin = 0, kscale = 0;       // fixed-point range of the router keys
    CtlHead* ctl = nullptr; unsigned *sig = nullptr, *forced = nullptr; int fstr = 0;
    char* recv = nullptr;
    // work vectors, `rows` copies at the strides of kernels_base.cuh and Shape
    float *R, *ss1, *ss2, *ssl, *sso, *y, *ydb, *yrd, *w2p, *pwo, *psh, *pup, *isc, *part, *ew;
    bf16 *x1, *x2, *xo, *lat, *latn, *a1, *as;
    int *ids, *sel; unsigned* selg; float2 *best, *cand, *full; float *ub, *top;
    int* xn(int half) const { return ids + (half + 1) * MAXR * ISS; }   // XTAB: the places of a row's experts for the w1 (0) and the w2 (1) job, behind the ids (Gather)
    // steps with several rows (step_rows.cuh): converted inputs of the GEMVs (the indexer's query of its own), their sums and norms, expert list
    unsigned *xp = nullptr, *xq = nullptr; float *xs = nullptr, *rout = nullptr, *gpart = nullptr;   // gpart: GdpW
    UnionL* un = nullptr;
    float* zpart = nullptr;                                 // the shared w1's partial sums of ZS1W (kernels/step_gemv_zero.cuh), where rowzero_on()
    float2* nz = nullptr; float4 *thr = nullptr, *win = nullptr, *cs = nullptr, *ab = nullptr; float* dots = nullptr;   // head_sample.cuh; all logits of a row for the host
    ListP le{}, lf{};                 // non-zero columns of w2: of the experts, [row * TOPK + slot]; of the shared expert or dense FFN, [row]
    std::map<std::array<int, 3>, cudaGraphExec_t> graph;                  // per number of rows, context bucket and kernels: 1 those for several rows, + 2 with sampled rows, + 4 all of one sequence of several, + 8 with steered rows
    std::vector<Lab> labs; u64* plog = nullptr;

    void use() const { CU(use_rank(r)); }
    std::string peer_room(u64 need) const {   // after a failed allocation on the current card: the VRAM was there, so the peers' room was not (four cards, exchange_comm.h PEER_ROOM)
        size_t f = 0, t = 0;
        char b[160] = "";
        if (shape->ng > 3 && cudaMemGetInfo(&f, &t) == cudaSuccess && f >= need + (256ull << 20)) snprintf(b, sizeof b, "; %.1f GiB are free: %s", f / 1073741824., PEER_ROOM);
        return b;
    }
    static u64 whole(u64 b) { return (b + 255) & ~255ull; }
    template <class T> T* take(Packed& m, u64 n, bool zero, bool seen) {
        const u64 b = whole(n * sizeof(T));
        if (dry) { used += b; return (T*)256; }
        void* p = m.take(b, dev_of(r), seen && peers ? shape->ng : 0);
        if (!p) cudaGetLastError();
        MCHECK(p, "card %d: cannot allocate %.2f GiB (%.2f GiB in use by the engine): out of memory%s", r, b / 1073741824., used / 1073741824., seen || m.off ? peer_room(b).c_str() : "");   // (off: a cudaMalloc, which every peer maps)
        used += b;
        if (zero) CU(cudaMemset(p, 0, b));
        return (T*)p;
    }
    // Memory that stays until the engine ends. mal(): for this card alone. seen(): a peer copies out of it (Prefill::pull, offer: the source) or its kernels store into it; also the places where a prompt's
    // exchanges arrive: with these for the card alone the driver copies in another way, 3 % slower with two lanes (2.6.2's form, 8,014 tokens 347 -> 361 ms)
    template <class T> T* mal(u64 n, bool zero = false) { return take<T>(pk, n, zero, false); }
    template <class T> T* seen(u64 n, bool zero = false) { if (n * sizeof(T) > 1 << 20) sh.align(2 << 20); return take<T>(sh, n, zero, true); }   // (large ones begin as with a cudaMalloc)
    char* slice(int kind, u64 n) { return take<char>(sl[kind], n, false, false); }
    void drop_slices(int kind) { CU(cudaStreamSynchronize(s)); used -= sl[kind].at, sl[kind].close(); }
    template <class T> T* lone(u64 n, bool zero = false, bool seen = false) {   // memory of its own: drop() gives it back
        Packed m;
        T* p;
        try { p = take<T>(m, n, zero, seen); } catch (...) { m.close(); throw; }   // (its addresses too)
        if (!dry) alone[p] = std::move(m);
        return p;
    }
    // A receive buffer of the tagged-word exchanges, zeroed: peers write it, only this card polls it. With P2P in its own memory; without (hrx) in pinned host memory, which every card
    // reaches at the same address: the kernels, their order and the tags are the same. A 16-byte word is one aligned store and one aligned load over PCIe too, so it never arrives in parts
    bool hrx = false; std::vector<void*> hmem;
    char* rx(u64 n, bool alone = false) {   // alone: drop_rx() can give it back
        if (dry && hrx) return (char*)256;
        if (!hrx) return alone ? lone<char>(n, true, true) : seen<char>(n, true);
        hmem.push_back(link_alloc(n, dev_of(r)));
        return (char*)hmem.back();
    }
    void drop_rx(void* p, u64 n) {    // gives a buffer of rx(n, true) back
        if (!hrx) { drop(p, n); return; }
        hmem.erase(std::find(hmem.begin(), hmem.end(), p));
        link_free(p);
    }
    void drop(void* p, u64 n) {       // gives a buffer of lone<char>(n) back
        alone.at(p).close();
        alone.erase(p), used -= whole(n);
    }
    u64 kvb() const { return kv_row_bytes(form); }                       // bytes of a K/V row, of an index row
    u64 ixb() const { return IXB8; }
    int held(int n) const { return split ? km->held(turn, n) : n; }       // cache rows of the card for the first n positions
    int pr() const { return split ? km->pr(turn) : shape->KVPG; }               // cache rows of a page
    char* pool = nullptr; int* pgt = nullptr; u64 pb = 0; int np = 0;    // the pool, its page table [sequence][np], bytes of a page, pages of a sequence at most
    // Config::kv_ram: pool and pb hold the index rows only; the K/V rows of a page lie in host memory, kpb bytes per page (else kpb = pb); state page q at spool + q * sb (else pool, pb);
    // pbf: bytes of a page of one card in host copies (move()), the same in both modes; pbo: its place there behind the cards before. An uneven split: all of them differ by card
    u64 kpb = 0, sb = 0, pbf = 0, pbo = 0; char* spool = nullptr; bool ram = false;
    Pages pages() const { return {pgt, np, (int)(kpb / kvb()), (int)(pb / ixb())}; }
    u64 ss() const { return sb / 4; }                                    // floats between two state pages
};

// [m5-rowzero] the FFN launch of steps of 5 to 8 rows from kernels/step_gemv_zero.cuh: -0.5 to -1.8 % of a step on three cards; two and four cards are not measured
static bool rowzero_on(int ng) { return env_int("M5_ROWZERO", ng == 3); }   // 0: the FFN launch of 5 to 8 rows as in 2.6.2 (default 1 on three cards, 0 on two and four)
constexpr int ROWS_FEW = 8;            // steps with more rows take the kernels that walk over the weights (GdpW, BfW, ColW, UpW): 6 rows of 2 conversations 5.3 % slower with them, 8 rows of 2, 4, 8 conversations 4.7, 4.1, 3.5 % [m5-rows-few]
struct Mtp { Mat lin; unsigned* full = nullptr; bf16 *inb = nullptr; float* z = nullptr; bf16 *ne = nullptr, *nh = nullptr, *in = nullptr, *h = nullptr, *u = nullptr; char* low = nullptr; };   // u, low: the draft head's directions and its rows on them (0: the 4-bit screen of the full head). MTP: this card's input columns of mtp_linear, its input norms, inputs [row][MXS]; the head input of a draft
struct BatchRow { int seq, pos, tok, src; };   // a row of a pass over many sequences; src: MtpSrc
struct MtpRow { int pos, tok, src; };  // a row of a pass: position, the token after it, row of the main step with its head input
// GiB that a pool of Config::pool = -1 (and context_that_fits) leaves free on card g: graphs and CUDA's own buffers, 0.75 GiB; a card that drives a display 0.5 GiB more for the
// desktop (at 0.75 GiB a 1M start left 250 MiB free on that card and the browser drew artifacts; Flash-Next's 1 GiB halved the 1M context, as this card bounds the pool). QE_RESERVE_GB
// (GB per card, "0.8,3,0.8", the 27B's convention: src/common/vram_reserve.h) sets it. Read and logged once for a number of cards
inline double pool_spare(int g, int ng) {
    static std::mutex mu;
    static std::unique_ptr<const qe_reserve::Reserve> all[MAXCARDS + 1];   // by number of cards: a process may start one engine after another
    std::lock_guard<std::mutex> l(mu);
    if (!all[ng]) {
        qe_reserve::Reserve x = qe_reserve::per_card(ng, 0.75 * 1073741824., 1.25 * 1073741824., env_str("QE_RESERVE_GB"), "QE_RESERVE_GB");   // GB kept free per card beside the K/V pool, "0.8,2,0.8"; default 0.75 GiB, 1.25 on a card that drives a display
        // four small cards: their pool is too small to lend the image encoder its room, so its card keeps that free
        if (const char* t = ng > 3 ? env_str("M5_VISION_ROOM") : nullptr) {   // set by the server with --vision 1: card:bytes of the largest image
            int g = -1; double b = 0; cudaDeviceProp d;
            if (sscanf(t, "%d:%lf", &g, &b) == 2 && g >= 0 && g < ng && cudaGetDeviceProperties(&d, dev_of(g)) == cudaSuccess && d.totalGlobalMem < 20ull << 30 && x.bytes[g] < b + (192 << 20))
                x.bytes[g] = b + (192 << 20), x.from[g] = "room for the image encoder, --vision 1";
        }
        fprintf(stderr, "mistral5: VRAM kept free beside the K/V pool: %s\n", x.line().c_str());
        all[ng] = std::make_unique<const qe_reserve::Reserve>(std::move(x));
    }
    return all[ng]->bytes[g] / 1073741824.;
}
// Cold experts (load.cuh): GiB that the experts leave free on a card beside pool_spare, for the buffers after the load, graphs and the K/V pool; M5_COLD_KEEP_GB sets it
constexpr double COLD_KEEP_GB = 4.0;
inline double cold_keep_gb(const Config& c) { return env_double("M5_COLD_KEEP_GB", c.cold_keep > 0 ? c.cold_keep : COLD_KEEP_GB); }   // GiB a card keeps free after the experts (4; two cards with the K/V rows in host RAM by default: what context and pool need, about 1.5): more: a longer context, more experts in host RAM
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
struct Stager; struct Ckpt;            // load.cuh
struct XLater { int li; std::string f; bool low; };   // an MoE layer whose routed experts are loaded by place (load_place.cuh): its block (-1: the MTP layer's), tensor prefix, with the INT8 row scales
struct PfRun;                          // prefill_run.cuh
struct CommitRows { int n = 0, seq[MAXR], from[MAXR], to[MAXR]; };   // rows [from, to) of the last step that go into the recurrent state of their sequences
struct Engine::Impl {
    const int ng; const Shape sh;      // the number of cards, what each of them holds (state_split.h)
    const bool places;                 // the routed experts lie by a table of places (Shape::places; test builds with M5_XTAB: on every number of cards)
    Config cfg;
    std::vector<Block> blocks = make_blocks();
    std::vector<Card> c = std::vector<Card>(ng);
    LinkPick link{};                  // P2P or host memory between the cards (exchange_comm.cu)
    bf16* emb = nullptr;              // embedding table, pinned host memory
    volatile u64* out = nullptr;      // [rows][OUTN] {position + 1, argmax}, written by card 0
    // steps with several rows (cfg.rows > 1): their rows, a ring by step tag; [rows] {step tag, bad_at, argmax}, written by card 0
    RowTab* tab = nullptr; volatile u64* outr = nullptr;
    volatile u64* outt = nullptr;     // steps with sampled rows: {step tag, best token} of a row
    // sampling (step_sample.cuh): the rule of every sequence, all logits of a row in host memory per card [HROWS + 1], counters
    std::vector<Sampling> samp; float* hdots[MAXCARDS] = {};
    long long host_picks = 0; double host_secs = 0;
    // steering (step_steer.cuh): the choice of every sequence and of the spare one, as the cards have it; empty: no vectors
    std::vector<Steer> str;
    void steer_init();
    bool steered(int seq) const { return !str.empty() && str[seq].vec >= 0; }
    template <class V> bool any_steered(const V& rows) const { for (const auto& x : rows) if (steered(x.seq)) return true; return false; }
    void row_logits(int at);
    std::vector<char> cache(const std::vector<Card>& v, size_t layer, int seq, int n, bool index);   // step_split.cuh
    int host_pick(int at, int pos, const Sampling& s, const unsigned* mask, const RowAdj& adj);
    // the pool (step_pool.cuh): pages per sequence, of K/V and of the recurrent state; the spare one comes last
    std::vector<std::vector<int>> pages; std::vector<StPages> spages; int npages = 0;
    // Config::kv_ram (step_pool.cuh): pages of a state (1 without), the cards' host arrays of K/V rows, pages registered from 0 on, the start line
    int sr = 1; char* hkv[MAXCARDS] = {}; int* kmap[MAXCARDS] = {}; std::vector<char*> regs[MAXCARDS]; u64 hlen[MAXCARDS] = {}; int pinned = 0; std::mutex pin_mu; std::string ram_line;
    u64 slab_in[MAXCARDS] = {}; std::chrono::steady_clock::time_point ahead_at;   // bytes of the card's next slab that are faulted in; no try to pin ahead before
    std::array<unsigned short, NEXP> ckid[64] = {};        // block b: checkpoint id of each expert place (moe_heat.h; moe_promote.cuh moves them)
    int ck_id(int b, int place) const { return ckid[b][place]; }   // test output (--check, --taps) names checkpoint ids (review 8 N-L2)
    struct Promo; std::unique_ptr<Promo> promo;          // moe_promote.cuh: experts change places while the server runs (two cards)
    void promo_init(); void promo_pass(int n);
    void promo_of(PfRouteP& p, const Layer& l) const { if (sh.swaps) p.tie = l.tie, p.inv = l.inv; }   // the router's job of a prompt
    bool ram_pin(int top);            // host rows of pages below top+1 registered (slabs of RAM_SLAB pages)
    int ram_unpin(int top);           // host rows above the slab of page top given back (no page there held, nothing in flight); pages released
    int ram_ahead(int top, bool pin);   // a piece of the same ahead of time, on the copier's thread
    bool slab_reg(int r); void slabs_done(const char* how, double ms); void ram_drop(int from, int to);
    // the pool's VRAM per card: one address range (memory_vmm.h) mapped in chunks; chunks that lie wholly in pages lent to the vision encoder are given to the driver (step_pool.cuh, unmap_pages)
    qe_vmm::Range vr[MAXCARDS];
    PinPlan pins;                                       // host RAM for the cold experts of all cards (load_pins.h), read once before the cards load
    std::vector<qe_vmm::Range> xr[MAXCARDS]; int ncold[MAXCARDS] = {}; u64 coldb[MAXCARDS] = {};   // Config::cold: per card the ranges of the routed experts (VRAM, then host memory), experts per layer in host memory
    int cold0[MAXCARDS] = {};               // the first expert of a layer whose slices lie in host memory as a whole (NEXP: none)
    // XTAB (moe_place.h, load_place.cuh): the routed experts by place. The map (one for all cards), per card the range of places, bytes of a place, the table [layer][512][2]
    XMap xm; qe_vmm::Range xpr[MAXCARDS]; u64 xpb[MAXCARDS] = {}; unsigned short* xtab[MAXCARDS] = {}; int xlayers = 0;
    u64 xplace_bytes(int r) const { return (u64)sh.ER[r] * (LAT / 2 + LAT / 32); }   // of w1's rows of a card; w2's columns have the same
    void xtab_init(int nl, bool mtp, int slots, int copies, int spare, bool shuffle, unsigned seed);
    void xtab_load(Stager& sg, const Ckpt& ck, int r, const std::vector<XLater>& v);
    void tab_send(cudaStream_t* s = nullptr);
    static bool home_readable(const char* p);
    // The lane of a step (moe_placer.cuh, M5_LANE_STEP): the rows' latents and expert weights of every layer in host memory that the router's job writes ([layer][Config::rows][LAT] bf16 by column,
    // [layer][Config::rows][TOPK]); xlane_step: the placer runs it (set at its start: then the kernels leave lane uses out, and the placer answers every layer that has one)
    bf16* xlatr = nullptr; float* xew = nullptr; bool xlane_step = false;
    // The defaults of one card's steps behind the base (each a switch that turns it off): the exchange of experts, also in steps of several rows; prompts: the staging and the processor lane
    // (not on Windows: host access to the homes is not measured there). The staging keeps no slots free (that cost every reply 10 %): when a chunk of M5_STAGE_MIN tokens or more begins it borrows 960 from the exchange (placer_lend: the least recently used experts that keep their homes), and the exchange takes them again behind the prompt. Without the exchange, or with M5_XFREE set, as before
#ifdef _WIN32
    static constexpr int SWAP_DEF = 1, STAGE_DEF = 1, LANE_DEF = 0;
#else
    static constexpr int SWAP_DEF = 1, STAGE_DEF = 1, LANE_DEF = 1;
#endif
    // (review M2) The processors this process may use: its affinity mask (taskset, a container's cpuset) and its cgroup's cpu.max, not the machine's count: a pool sized by the
    // machine's 48 under a mask of 12 made a layer of the step lane take 2,408 us in place of 190
    static int lane_cpus() {
        static const int v = [] {
            int n = (int)std::thread::hardware_concurrency();
#ifdef __linux__
            cpu_set_t s;
            CPU_ZERO(&s);
            if (!sched_getaffinity(0, sizeof s, &s) && CPU_COUNT(&s) > 0) n = std::min(n > 0 ? n : 1 << 20, (int)CPU_COUNT(&s));
            const qe_hostmem::detail::CgDirs& d = qe_hostmem::detail::cg_dirs();
            for (const std::string& dir : d.dirs) {
                if (!d.v2) break;                         // (cgroup v1: cpu.cfs_quota_us lies in another hierarchy; the mask is what a container sets there too)
                if (FILE* f = fopen((dir + "/cpu.max").c_str(), "r")) {
                    double q = 0, per = 0;
                    if (fscanf(f, "%lf %lf", &q, &per) == 2 && q > 0 && per > 0) n = std::min(n, std::max(1, (int)(q / per + 0.999)));   // ("max 100000": no number, no bound)
                    fclose(f);
                }
            }
#endif
            return std::max(n, 1);
        }();
        return v;
    }
    // The lane of a step: on where the prompts' lane is and the process has 16 processors or more with AVX-512, 20 with AVX2 (8 cores, 16 threads, tok/s with it / without, code: 144 / 113 and
    // 102 / 114); M5_LANE_STEP=0: off
    static int lane_step_env() { static const int v = env_int("M5_LANE_STEP", LANE_DEF && lane_cpus() >= (lstep::form_best() == lstep::AVX512 ? 16 : 20) ? 1 : 0); return v; }
    bool lane_step_wanted() const { return sh.places && lane_step_env() && env_int("M5_SWAP", SWAP_DEF) && !env_int("M5_XALIAS", 0); }
    void lane_pool();                 // makes xlane if it is not there (prefill_lane.cuh)
    // The card's own activation act2 (kernels/step_gemv.cuh: its tanhf) of n floats, for the lane of a step: asked of the sum of the ten of `layer`, which stands at its wait for the second
    // ready word of the step in work (moe.cuh; only then, and only from the placer's thread). Blocks until the answer is there (about a round trip); throws if none comes
    void lane_act(int layer, unsigned tag, const float* s, float* a, int n, cudaStream_t st);
    float *xtin = nullptr, *xtout = nullptr; unsigned xtreq = 0, xttag = 0; int xtlayer = -1;   // card memory [XTN] that the host writes; host memory [XTN + 1] that the card writes (the last word: the request served)
    // the router's job of a main step on card 0 stores the rows' latents and weights for the host: where (nullptr: it does not)
    std::pair<bf16*, float*> xhostrows(const Card& c, const Layer& l) const {
        const size_t i = (l.xt - xtab[0]) / (NEXP * 2);
        if (xlane_step && xlatr && !c.pass && &c == &this->c[0] && (int)i < xlayers - (cfg.mtp != 0)) return {xlatr + i * cfg.rows * LAT, xew + i * cfg.rows * TOPK};
        return {};
    }
    bool xhost[MAXCARDS] = {};              // the homes of card r can be read by the host's own code at their addresses (load_place.cuh: asked for with M5_LANE, checked against a copy)
    std::shared_ptr<lane::Lane> xlane;   // the processor lane (moe_lane.h): one pool of workers for the prompts' lane (prefill_lane.cuh) and the steps'
    // 1: prompts on one card let the processor compute routed experts in host RAM that few rows of a block use (prefill_lane.cuh). 0 until its checks are through. Not with M5_XALIAS (the table is not the map's)
    bool lane_wanted() const { return sh.places && env_int("M5_LANE", LANE_DEF) && !env_int("M5_XALIAS", 0); }
    static bool lane_early() { static const bool v = env_int("M5_LANE_EARLY", 1); return v; }   // 0: prompts on one card make the experts' lists behind the block's mixer, as before the processor lane computed beside it
    int* xun = nullptr;               // the exchange, steps of several rows: the list of a step's experts per layer (moe_tab.cuh XUN), pinned host memory that card 0 writes
    int* xrec = nullptr;              // the routing record of the steps (moe_tab.cuh), pinned host memory that card 0 writes: [XREC][layers][Config::rows][ISS]
    int xrec_str() const { return xlayers * cfg.rows * ISS; }
    // what a job needs of the table: lists for the one-row kernels (the card's own, behind its ids), the record for the main steps
    TabP xtp(const Card& c, const Layer& l, bool lists) const {
        TabP p{l.xt, lists ? c.xn(0) : nullptr, lists ? c.xn(1) : nullptr, nullptr, nullptr, 0};
        if (xrec && !c.pass && c.r == 0 && &c == &this->c[0]) p.rec = xrec + (l.xt - xtab[0]) / (NEXP * 2) * cfg.rows * ISS, p.step = &c.ctl->step, p.rstr = xrec_str();
        if (xw && p.rec && lists && (l.xt - xtab[0]) / (NEXP * 2) < xlayers - (cfg.mtp != 0)) p.h0 = xh0, p.xw = xw + (l.xt - xtab[0]) / (NEXP * 2) * XW;
        if (xw && xun && p.rec && !lists && (l.xt - xtab[0]) / (NEXP * 2) < xlayers - (cfg.mtp != 0)) p.h0 = xh0, p.xw = xw + (l.xt - xtab[0]) / (NEXP * 2) * XW, p.xun = xun + (l.xt - xtab[0]) / (NEXP * 2) * XUN;   // steps of several rows   // steps of one row for now
        if (p.xw && xlane_step) p.lane = 1;
        return p;
    }
    std::string route_stats() const;  // step.cuh
    // the exchange of experts (moe_placer.cuh, M5_SWAP): the placer; per layer two device words, [0] waits (the router's job), [1] ready (the placer); the first place that is no slot
    struct Placer; Placer* placer = nullptr; unsigned* xw = nullptr; int xh0 = 0;
    void placer_start(); void placer_stop(); void placer_wake(); void placer_pause(); void placer_resume(); int placer_lend(int need);
    ::bf16* img = nullptr; size_t img_cap = 0;   // image table (img_table.h), rows; mapped host memory read by emb_row
    bool tok_ok(int t) const;         // a token id, or a row of the image table
    void pool_init();
    // an uneven split of the positions (kv_plan.h): the split (the equal one until pool_init), its two-ended pool, rows of a layer's cache per card
    KvMap km = kv_even(ng); KvEnds ends; int cache_rows[MAXCARDS] = {};
    bool pool_uneven(int S, int nl, long long even, bool vram, double tok, std::string& bound);   // step_uneven.cuh
    KvRoom kv_room(int nl, int keep, bool prompts);
    long long uneven_free(int r) const;
    double host_page() const { double n = 0; for (const Card& k : c) n += (double)k.kpb; return n; }   // host bytes of a page, all cards
    bool page_ok(int p) const { return ends ? p > 0 && p < npages : pool_page(p, npages, sr); }
    StPages spare() const { return spare_state(sh.SPG, ends ? ends.nst - 1 : 1); }
    void set_pages(int seq);          // the tables on the cards
    void check_cached(const PageSet& p);   // test (step_fault.cuh)
    cudaStream_t xs[MAXCARDS] = {}; char* stage[MAXCARDS][2] = {};   // of move(): a copy stream and two pieces of pinned memory per card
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
    std::vector<Card> mt = std::vector<Card>(ng); std::vector<Mtp> mx = std::vector<Mtp>(ng);
    MtpTab* mtab = nullptr; volatile u64* mout = nullptr;
    std::vector<bf16> dirs;           // directions of the cheap draft head [DR][H]; empty: the full head's screen
    unsigned mstep = 1000;            // tag of the next pass
    // passes over the rows of many sequences (step_batch.cuh): their vectors, rows and sources by tag, {tag, probability, draft} [tag & 7][row]
    std::vector<Card> mb = std::vector<Card>(ng);
    volatile u64* stamps[2] = {};     // of the passes, by path (step_mtp_stat.cuh pass_stamps)
    bool pass_need_fold = false;      // set while a draft pass over several conversations is captured (batch_capture, PassForms::form bit 4): its rows from host memory (Need) go into the launch of put and routed w1
    RowTab* btab = nullptr; MtpSrc* bsrc = nullptr; volatile u64* bout = nullptr;
    unsigned bstep = 1000;
    struct Batch; std::unique_ptr<Batch> batch;
    // lookup drafts (Config::lookup, step_plan.h): per sequence its history, back-off and chance; 0: lookup is off
    std::vector<LkSeq> lk;
    LkRest lk_rest;                   // of conversations between two turns
    std::unique_ptr<RoundCosts> rcost;   // of Engine::round
    RoundCosts& costs() { if (!rcost) rcost.reset(new RoundCosts(cfg.gdp8)); return *rcost; }
    LkSeq* lks(int seq) { if (!cfg.lookup || !cfg.mtp) return nullptr; if (lk.empty()) lk.resize(cfg.seqs); return &lk[seq]; }
    int pass_bucket(int n) const { const int b = bucket(n); return mt[0].lastk && b > cfg.topk ? buckets.back() : b; }   // of a pass: with Card::lastk the context does not matter
    void batch_init(int r); void batch_buffers(int r);
    void batch_warm();
    void batch_capture(int size, int cap, bool fill);
    unsigned batch_launch(const std::vector<BatchRow>& rows, int size, bool fill);
    Draft batch_wait(unsigned tag, int row);
    void mtp_init(int r); void mtp_buffers(int r);   // *_buffers: allocations alone, also of a card on paper (memory_need.cuh)
    void card_set(int r); void step_buffers(Card& k);   // step.cuh
    void mtp_capture(int rows, int bucket);                    // in the form that mtp_launch takes: Engine::warm makes the graphs with it before the first reply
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

    explicit Impl(const Config& x);   // x.cards: 1 to MAXCARDS
    virtual ~Impl();
    void start();                     // step.cuh: everything a start does, behind the constructor: a start that throws is cleaned up by ~Impl
    bool pf_owner() const;            // prefill.cuh: the owner of a token computes its router and decay rows for all cards
    // load_own.cuh: it computes its feed-forward and the GDP's output projection alone. own: what of it is loaded, OWN_* bits; ck: the checkpoint, open until that is decided
    int own = 0; bool heat_room = false; std::unique_ptr<SafeTensors> ck;   // heat_room: as many experts lie in host RAM as everything else needs room, own_room() included
    bool own_can() const; u64 own_room(int r) const; u64 own_bytes(int r, int what) const; int own_plan(const std::function<u64(int)>& later); void load_own(int what, bool keep);
    void load();
    void load_card(const SafeTensors& st, int r);
    // ---- What is compiled for each number of cards (engine_cards.cuh): the launches, and what only they know
    virtual void launch_begin(Card& c) = 0;                    // step_launch.cuh: the launches of one step on a card
    virtual void launch_block(Card& c, int b, int cap) = 0;
    virtual void launch_end(Card& c) = 0;
    virtual void rows_block(Card& c, int b, int cap) = 0;      // step_rows.cuh: launch_block for steps with several rows
    virtual void launch_reads(Card& c, int b) = 0;             // the reads of block b alone, for the checks
    virtual void mtp_pass(Card& d, int rows, int cap, int form) = 0;   // step_pass.cuh; form: PassForms::form & 3
    virtual void batch_pass(Card& d, int cap, bool fill) = 0;
    virtual void commit_rows(Card& c, const CommitRows& r) = 0;
    virtual void promote(Card& c, const PromoP& p, int pairs, int layers) = 0;   // Shape::swaps
    virtual void head_all(Card& c, const bf16* x, const float* ss) = 0;   // all logits of a row into Card::dots, behind them the row's factor
    virtual void tap_logits(Card& c, float* out) = 0;
    int longest_context(int asked);                            // step.cuh: what the launches of this start can select among
    int sel_most = 0;                                          // rows of a conversation that a card can select among with an uneven split (0: any)
    virtual void symbols(const bf16* img, const KvMap* km) = 0;   // on the current card: the image table, an uneven split (nullptr: as it is)
    virtual void preload() = 0;                                // puts the kernels of this number of cards on the current card
    virtual std::unique_ptr<PfRun> pf_run() = 0;               // prefill_cards.cuh
    const unsigned* ctl_counts(const Card& c) const { return (const unsigned*)((const char*)c.ctl + ctl_cnt(sh.SPG)); }   // Ctl::cnt
    const unsigned* cnt(const Card& c) const { return c.pass ? mx[c.r].full : tab ? ctl_counts(c) : &c.ctl->step; }   // for tags, by row; passes: CountFull; plain decoding has one row, in every step
    // step.cuh
    int bucket(int n) const;
    void capture(int rows, int bucket, bool mr, bool smp = false, bool solo = false, bool st = false);
    void sync_ctl(Card& c, const unsigned* pos0, const unsigned* tok0, const unsigned* nforce);
    void alive() const { MCHECK(!dead, "a card has stopped, the engine cannot go on; restart the process"); }
    void sync_all() { for (auto& x : c) { x.use(); CU(cudaStreamSynchronize(x.s)); } }
};
// ---- the forms of the selection, for the buffers and for the launches
// The scan on tensor cores and the selection by a cutoff (attention_topk.cuh); M5_SCAN_TC=0: the scalar scan and lists of candidates, for FP8 rows alone
static bool topk_on(const Card& c) {
    static const bool on = !getenv("M5_SCAN_TC") || atoi(getenv("M5_SCAN_TC"));
    return on && c.split;
}
// Card::counts: no launch wants the scores of all positions, so the buffers have the size that this selection uses [m5-vram-scores]. The passes of the MTP layer have the other scan, where they scan at all
static bool mtp_window() { static const bool on = !getenv("M5_MTP_WIN") || atoi(getenv("M5_MTP_WIN")); return on; }   // 0: the passes score and select over the whole history, as the main steps do
static bool counts_only(const Card& c, const Config& f) { return topk_on(c) && (!f.mtp || mtp_window()) && env_int("M5_SCORES", 1); }   // 0: decode steps: buffers for the scores of all positions of all cards, as before
static int score_stride(const Card& c, int cap) { return topk_on(c) ? kv_score_rows(*c.km, c.r, cap) : cap; }   // floats from a row's scores to the next one's, in a launch for `cap` positions
