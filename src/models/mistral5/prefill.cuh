// Chunked prefill: the prompt but its last token, in chunks of up to NLN lanes (contiguous rows that go through the blocks as a
// unit). Piece of engine.cu. The split of the weights is the decode step's. One host thread issues the work of all cards,
// ordered by events only.
// The host stays at most Q blocks ahead of the cards, so a card that stops is noticed while work is still being issued.
//   S1: mixer up to wo                            then collective 1: partials to the row owners, stream write, x_ffn back
//   S2: experts, sum per token                    beside collective 1 (the experts read the streams before the mixer)
//   S3: shared expert or dense FFN, latent up     then collective 2: the same, with the next block's mixer read and what the owner of a token makes for all cards from its reads: decay
//                                                 rows, experts and latents (packet()). In the original mode (byown off) every card runs the decay rows and, in S1 and S2, router and top 10 itself
// Collectives run on a copy stream per lane, beside the other lanes' compute. A row's streams exist on its owner only.
// The last prompt token goes through the decode step, which leaves the first new token; so the last block's output is
// not needed here and that block only advances its state. With the MTP layer loaded it runs in full: its output is the head input of every prompt token, from which
// mtp_in and mtp_kv make the rows of the MTP cache ("blocks" nb: the read of the head, nb + 1: the MTP layer).
// Rules
// - Prefill order of a block: the mixers of all lanes (without byown the first lane mixer, then router; the other router, then mixer), then the FFN steps. INT8 experts take both lanes at once.
// - Prefill streams are ordered by events only: a kernel on a copy stream waits for its own card's compute stream too.
// - A copy stream that overwrites rows its peers pull waits for their eP too, also at the start of a chunk. After a change of the
//   event order or of a buffer's layout run tests/mistral5_events_test.py (CPU) and --fault late, below and above 16,384 tokens: the state must
//   not change. The driver runs a card's peer copies in order of issue, which can hide a missing event.
// - A lane's rows stay in the same bytes in every format they can take, as another lane may still read the block before.
// - Prefill and decode round in different places, so a state is never bitwise equal between them: decode sums 24-bit partials and
//   applies the RMS factor after the bf16 store (reads, GDP output); the prefill sums fp32 and applies it before. The shared and dense
//   w1 input is rounded twice in decode (bf16, then FP8), once in the prefill.
struct PfSeg { int t0, T, pos, row, ci = 0, rest = 0; };   // rows of one conversation: first row in the chunk, rows, position of the first, sequence; ci: its place in the chunk's list; rest: rows that are sure to follow
struct PfLane { int l, t0, T, pos, row; std::vector<PfSeg> sg; };   // lane, first row in the chunk, rows; pos, row: of its first conversation; the conversations in it
struct PfCut {                                           // the scratch of one compute step, cut from the arena in order
    char* p; u64 at, cap;
    template <class T> T* get(u64 n) { T* q = (T*)(p + at); at += (n * sizeof(T) + 255) & ~255ull; MCHECK(at <= cap, "prefill scratch too small"); return q; }
};
constexpr int NLN = 2;                                   // lanes of a full chunk: while the collective of one runs, the others compute
constexpr int NPIECE = 3;                                // pieces of a lane's attention over the own rows (Prefill::work)
struct PfCard {                                          // row-indexed buffers hold [chunk] rows, recv and R [NLN][own rows of a lane]
    cudaStream_t cs[NLN];
    // The history's rows come in on a stream of their own: on cs[0] a layer's fetch (6 ms at 332K tokens) held back the collectives of lane 0 behind it, while the compute stream waited for them. Without
    // P2P it is cs[0]: there copies go through staging pieces that belong to a stream, or through the exchange ring of lane 0
    cudaStream_t cf = nullptr;
    cudaStream_t cx[NLN] = {};                           // P2P: what the owner of a token makes for all cards (`byown`), by lane; or, on cx[0], the router beside the mixer (`solo`)
    cudaStream_t other[2 * NLN] = {};                    // test (Prefill::flex): the streams with kernels once more, with the other priority
    float* dq = nullptr;                                 // byown: decay and beta rows of the own tokens for every card, or their index keys [NLN][own][DBR]
    char *rt = nullptr, *pkt = nullptr;                  // byown: router values of the own tokens [NLN][own][RTB]; what the experts need of all tokens [chunk][PKB]
    struct Plan { int *ids, *row, *inv, *ul, *nu; float *ew, *ls; float2* fu; } pl = {};   // byown: the experts' lists of a chunk (plan_ahead)
    unsigned *map[2] = {};                               // byown: places of the router rows, of the decay rows (P_MAP)
    cudaStream_t ci = nullptr;                           // the history's index rows, in pieces between the collectives (index_next); without P2P not used
    cudaEvent_t eP[NLN], eS[NLN], eD[NLN], eR[NLN], eG[NLN], eL[NLN], eQ[NLN], eZ[NLN], eM[NLN], eB[NLN], eH[NLN], eJ[NLN][NG], eO[NLN], eK, eC, eI, eV, eU[NLN], eW[NLN], eX[NLN][NPIECE], eY[NLN], eN[NLN], eE;   // partials, owner rows, reads in; router out, in; latents: partials, sums, in; mixer read in, decay rows done; own selections, all selections; decay rows made by the owner; lists of the experts; split cache: the history's rows may come, index rows in, K/V rows in; attention split by rows: queries out, in, partial sums out, in; K/V in host memory: new rows written, carried out
    char* pk;                                            // partials as int16 rows (link16)
    char* so[NLN];                                       // own selections on their way out [rows][SPK or the mask]
    float* db; bf16* xb;                                 // GDP decay and beta rows, or index key and head weights [chunk][DBR]; x8 reads back in bf16 for them
    int *ids, *nx, *rs; float *part, *recv, *R; bf16 *xm, *xs, *xf;   // [chunk]: tokens, the token after each, its sequence
    float* ry[NG]; bf16* rz[NG];                         // router rows and latents of every card
    float *lp, *lr, *ss[NG]; bf16* lx;                   // latent partials [3 cards][lane rows][256], the peers' ones, squares, own columns
    char* arena;
    int* jl = nullptr; int jlT[NLN] = {}, jlat = 0;      // unit lists of launches with units of two sizes (Prefill::listed), the lane lengths they were made for (0: none), the one to replace next
    char* rows = nullptr;                                // split cache: the peers' rows of one layer, see pieces(); K/V in host memory: this card's own K/V rows too
    const unsigned* mask; const float* sc; const int* picked;   // the last mask, scores and expert ids, for the check
    char* lat8e = nullptr;                               // one card with the processor lane: the int8 latents of a chunk's tokens, made in front of the mixer (plan_early) [chunk][LAT]
    // Experts in host RAM: the place `at` for the `most` likeliest ones of a layer, w1's slices, then w2's; the stream of the copies; in: w1's, w2's slices are there; done: the kernels are through with
    // them. first: the first expert that lies in host RAM as a whole; n: experts that the chunk at work brings ahead, b: the block they belong to
    struct { char* at = nullptr; cudaStream_t s = nullptr; cudaEvent_t in[2] = {}, done = nullptr; int first = NEXP, most = 0, n = 0, b = -1; double gbs = 0, speed = 1; } am;
};
constexpr int DBR = 132;                                 // rows of Layer::db: at most (MQA); GDP has 32
constexpr int SHARE_N = 16384;                           // rows of context from which sharing the selection over the cards pays for its exchange
// The K/V rows of the history that a chunk needs lie on a card in one piece, in the cache's format: its own ones, a third, which come from host memory (Config::kv_ram); and of conversations whose
// tokens still attend under masks the peers' ones too. KWIN: positions of all conversations of a chunk that there is room for; one conversation alone may be longer. What still grows with the context, per
// token: index rows in fp16 (256 B) and the peers' index rows (88 B)
#ifndef M5_KWIN                                          // test builds: smaller windows, at least 34,816 rows
#define M5_KWIN (ng_pick(258, 129, 129, 97) * KVPG)              // 264K, 396K, 397K positions (4 cards with 129: 528K, 70 MB more of the peers' K/V rows on every card)
#endif
constexpr int KWIN = M5_KWIN;
static_assert(KWIN % KVPG == 0 && KWIN % 1024 == 0 && KWIN >= 34816);
constexpr int PF_SCORE_ROWS = 1024;                      // tokens whose index scores are held at once, fewer where they need more than
constexpr u64 PF_SCORE_BYTES = 256ull << 20;
constexpr int EX8 = sp_up(ERM, 64);                                       // bytes of a row of w1's output: the widest card's share in whole tiles of 64
// Shapes of the bf16 GEMM blocks: warps of 16 rows, groups of 8 tokens, and what a step of 64 columns costs in us: l for a block however empty its SM is,
// w of the SM's time per block (fitted to 240 launches of 150 to 4,096 tokens, bench/results/mistral5/kbench/g16.cu; of 30 cases 29 get their best shape).
// Every shape gives the same bits. One shape for all (16 x 16) left the last wave of blocks mostly empty: 24 of 64 ms of a 600-token chunk
struct PfShape { int wb, n; float l, w; };
// fitted to the choice, not to the time; PF_JOINW: shared w2 with latent up
constexpr PfShape PF_FP8W[] = {{8, 12, 1.5f, 1.25f}, {8, 8, 1.15f, .95f}, {4, 8, .7f, .5f}, {4, 4, .3f, .3f}}, PF_JOINW[] = {{8, 16, 4.8f, .5f}, {8, 12, 5.3f, .35f}, {4, 8, .1f, .7f}, {4, 4, 1.f, .45f}},
                  PF_BFW[] = {{8, 8, 1.4f, 1.f}, {4, 8, 1.f, .65f}, {4, 4, .8f, .6f}}, PF_I8W[] = {{16, 16, 3.6f, 3.8f}, {8, 8, 2.f, .74f}, {4, 8, 1.7f, .44f}, {4, 4, 1.6f, .27f}};   // PF_I8W: the owner's wo, from 1,408 and 201 tokens
constexpr int PF_FEW = 2560;                             // tokens below which the experts take units of 64 rows: three blocks per SM instead of two (600 tokens -21 %, 1,500 -8 %, 3,000 even, 4,096 +5 %)
constexpr int PFX_ORDER = 4096, PFX_AHEAD = 8192;       // experts in host RAM (moe_cold.h): their units spread over the launch; the likeliest ones copied ahead
constexpr int PFX_SMALL = 1 << 14;                       // short pieces (Prefill::small): pulls by a kernel; measured on three cards only
constexpr int PFX_UNITS = 1 << 15;                       // the owner's shared w2 + latent up with units of two sizes (Prefill::listed); made for and measured on three cards of 82 SMs, others do without
constexpr int PFX_LISTS = 1 << 24;                       // attention over a long history with few jobs in a form of its own (Prefill::attend_few), three cards only
constexpr int PFX_DEF = 1 | 2 | 4 | 16 | 32 | 64 | 128 | 256 | 512 | 1024 | 2048 | PFX_ORDER | PFX_AHEAD | ng_pick(0, 0, PFX_SMALL | PFX_UNITS | PFX_LISTS, 0);   // Prefill::xmode
bool Engine::Impl::pf_owner() const { return cfg.link16 && cfg.exp8 && cfg.chunk > 0 && env_int("M5_PF_X", PFX_DEF) & 4; }
// load_own.cuh: whole matrices are of use to this prefill
bool Engine::Impl::own_can() const {                      // (M5_PF_X without 512, 1024 and 2048 is the old form: it needs the slices and the larger buffers, so nothing whole is loaded for it unless 8 keeps room for both)
    const int x = env_int("M5_PF_X", PFX_DEF), all = 512 | 1024 | 2048;
    return pf_owner() && cfg.gdp8 && (x & 8 || (x & all) == all);
}
struct Engine::Impl::Prefill {
    Impl& e;
    int chunk, cap, own;                                 // rows of a chunk, of a lane, of a lane on one card
    u64 asz = 0, sob = 0;                                // bytes of the arena, of PfCard::so
    int gs = 0;                                          // the first position whose token attends to gathered rows
    std::array<PfCard, NG> c{};
    static constexpr int Q = 8;
    cudaEvent_t eB[NG][Q] = {};                          // the end of the last Q blocks
    int beats = 0;
    struct Mark { std::string name; int strm; cudaEvent_t ev; };   // strm: stream()
    int lane_min = 1024;                                 // a chunk is split so that a lane has more rows than this, where it can (1,804 tokens in two lanes: even; 604: 65 -> 73 ms)
    std::function<void()> probe;                         // the check: called with the shared expert alone in `part`
    std::function<void(int, int, const char*)> fault;    // test hook (step_fault.cuh): card, stream as in Mark, stage that was just issued
    std::function<void(cudaStream_t, void*, const void*, u64)> copy;   // test hook: pulls by a kernel of the pulling card instead of the copy engine
    std::string kind;                                    // of the block at work: behind the waiting stages of the profile
    bool prof = false, look = false, share = true;       // share: the selection of a lane is split over the cards (off: a check that reads the scores); look: PfCard::mask has the whole selection (a check)
    std::vector<Mark> marks[NG];
    // A chunk of one lane has no other lane to compute while an exchange runs, so the card waited for each: 38 of 132 ms at 604 tokens. With P2P its router goes beside the mixer: behind the owner
    // the mixer's read comes on cs[0] as ever (eM), and the decay rows start on it at once; the experts' read, the router GEMM and the exchange of its rows run on cx, and s2() finds them there.
    // Why every buffer is free when cx writes it. xs, ry, rz of block b were last used by block b - 1: by this card's cx itself and by its k_pf_route, and by the peers' pulls on their cx. All of
    // that is over at the eP of the collective in front, as each compute stream waited for its eG before that eP; and cx waits for eS of all cards, which stand behind those eP.
    // The compute stream does not wait for eD of this collective: nothing on it reads xs. eG, later on the same stream, covers it.
    bool solo = false;                                   // the chunk at work has one lane and goes this way
    // A piece of one lane and few rows (a turn's new tokens behind a long history) spends a third of its time at its exchanges, the same at 8 and at 64 tokens. With P2P a pull of up to SMALL_KB is
    // a kernel of the pulling card (k_pf_zp) on the same stream behind the same events. Same bytes: same state bits.
    // 25 / 64 / 128 / 256 tokens behind 106,000: 21.5 / 25.1 / 28.9 / 34.5 -> 20.1 / 23.9 / 28.2 / 34.2 ms; slower from 512 on, where the copy engines are faster. The original
    // mode's sums travel in fp32, twice the bytes: with the deep rings of that time 128 tokens 40.3 -> 39.1, 256 51.0 -> 53.3 ms (G1)
    bool small = false;                                  // the chunk at work goes this way
    static constexpr int SMALL_ROWS = 256, SMALL_ROWS32 = 128, SMALL_KB = 1024, ZP_BLOCKS = 8;   // rows of a chunk (32: with fp32 sums) and KB of a pull at most; blocks of k_pf_zp (2 lose, 32 as 8)
    // The MTP layer reads the last KSEL rows of its cache only (step_mtp.cuh, mtp_window). A lane whose rows are all older than that at the end of what is to come writes none, and nobody reads what the last
    // block gives for them: it only advances its state there, as without the MTP layer
    bool tail[NLN] = {};                                 // of a lane: it writes MTP rows
    // The owner of a token has the whole of its reads, so it makes from them, for all cards, what else the block needs of the token (packet()): the decay and beta rows (MQA: index key), with the peers'
    // rows of that matrix behind its own; and, with the whole router and latent down matrix, the ten experts, their weights and the latents in 8 bits. They travel behind the mixer's read, decay rows
    // first, as the mixer needs them first. Gone with it: the experts' read (6 KB a token) and the exchange of router rows (2.4 KB) for a packet of 864 B, and on every card the unpacking of the
    // mixer's read and the decay rows of all tokens. Same products, same bits. Fast mode; without P2P too, where every byte crosses the link twice: 484 -> 442 ms for 8,014 tokens.
    // Memory of a card: 147 MB of router rows and 13 MB of decay rows; what this form and int16 partials leave unused (xs, xb and ry / rz of the peers' tokens, `part`, half of `recv`) took more.
    // Order, for lane l: behind the owner's kernel (eS) cx[l] makes the decay rows (eO), then the packet (eR); cs[l] fetches the mixer's read (eM, eD), the decay rows (eB), the packets (eG).
    // Every buffer is free when it is written. dq and the own rows of pkt were read by the peers' cs[l], ahead of their eB and eG, which their compute streams waited for before the eP that stands
    // before this card's owner kernel; pkt and db by this card's compute stream before its own eP; xs, xb and rt belong to cx[l] and to the owner's kernel, which waits for that eP as well.
    // The driver has a queue for the copies of each pair of cards (issued on a stream of the target) and serves it strictly in the order of issue, whatever the streams: a copy that waits for its event
    // holds back all that were issued behind it, ready or not. So what is needed first is issued first, and nothing that gets ready late, however small, goes in front of what the next step waits for.
    int xmode = env_int("M5_PF_X", PFX_DEF);             // bits; 1: index rows in pieces (P2P), 2: solo (P2P), 4: byown; 8 at the start: buffers for every form, so that they can change (test); 16: kernels of the copy streams first, 32: with 1, the K/V rows of the history in pieces too; 64: lanewise, 128: latepk, 256: places of the pieces (slots_to) (P2P); 4096, 8192: PFX_ORDER, PFX_AHEAD, bits 16 to 23 with it: so many experts whatever the chunk (test); 1 << 24: PFX_LISTS
    const bool flex = xmode & 8, owns = e.pf_owner();
    // Bit 16: the streams of the exchanges' kernels at the highest priority. The cards hand out blocks in the order of the launches over all streams: an owner's kernel waited 1.4 ms (median) behind
    // the 76 waves of an expert GEMM. With priority it gets the next blocks that end; what runs is not stopped.
    bool first = (e.link.p2p || owns) && xmode & 16;
    static void stream_of(cudaStream_t& s, bool hi) {
        int low = 0, top = 0;
        if (hi) CU(cudaDeviceGetStreamPriorityRange(&low, &top));
        CU(cudaStreamCreateWithPriority(&s, cudaStreamDefault, top));
    }
    bool byown = false;                                  // the chunk at work goes this way
    // With the whole matrices (load_own.cuh) the owner of a token also computes, for its tokens alone,
    // - the output projection of a GDP mixer (ownw): coll() fetches the other cards' values in front of it (GOR per card, where they lie in `pk`), multiplies on the lane's copy stream and writes the streams;
    // - the feed-forward (ownf, dense ones ownd): its read stays here (xf), every card sends its sums of the experts to the owner alone (latents_own), s3_own() leaves the whole write (own_sums), and the
    //   collective behind it brings no partials: the owner's kernel waits for its own card only.
    // The experts themselves stay split by rows, so every card still works on all tokens in s2(). A token's bits do not depend on its owner: the matrices and the order of the sums are the same everywhere.
    // Every buffer is free when it is written. own_sums of a lane: by its compute stream behind the owner's kernel of the mixer's collective (eS, eD), by cs[l] behind the owner's kernel that read it. Own rows
    // of xm: the peers' pulls of the block before ended before the eP of the mixer's collective, which this lane waits for in every block. Own rows of pkt: the peers' experts waited for them before the eL
    // that latents_own() waits for. lp: the peers' pulls stand in their cs[l] before the packets of the next block, which this card's experts wait for
    bool ownf = false, ownw = false, ownd = false;       // the chunk at work goes this way
    bool own_ffn(int b) const { return b < (int)e.blocks.size() && (e.blocks[b].ffn == 'E' ? ownf : e.blocks[b].ffn == '-' && ownd); }
    bool own_wo(int b) const { return ownw && b < (int)e.blocks.size() && !e.blocks[b].mqa; }
    static constexpr int GOB = GOR * 2;                  // bytes of a card's values of a token in front of wo
    u64 lrecv() const { return lrecv(e.own); }
    u64 lrecv(int w) const { return (u64)own * std::max((NG - 1) * pbytes(), w ? (u64)(NG - 1) * GOB + H * 4 : 0); }   // bytes of a lane in `recv`: the peers' partials, or their inputs of wo and the owner's sums behind them
    float* own_sums(const PfCard& p, int l) const { return (float*)((char*)p.recv + l * lrecv() + (u64)own * (NG - 1) * GOB); }   // fp32 rows of the own tokens of a lane
    bool xfown = false;                                  // xf holds the own tokens only
    bf16* xfo(const PfCard& p, const PfLane& n, int r) const { return p.xf + (xfown ? (u64)n.l * own : (u64)n.t0 + lo(n.T, r)) * H; }   // the FFN's read of the own tokens

    static int score_rows(int cp) { return std::min(PF_SCORE_ROWS, std::max(64, (int)(PF_SCORE_BYTES / 4 / cp) / 64 * 64)); }
    static int lo(int T, int g) { return (int)((long long)T * g / NG); }
    // Bytes that a card pulls from each peer for one block with experts, by one of the two lanes of a full chunk or by a lane of `rows` tokens: partials, FFN's read, latents, partials, mixer's read, then the packets or (not owns) the
    // experts' read, router rows and latents. The start times these copies (link_pick) to choose between P2P and host memory
    static std::vector<u64> lane_pulls(const Config& f, bool owns, int rows) {
        if (!f.chunk) return {};
        const u64 T = std::max(1, std::min(rows, f.chunk / NLN)), n = std::max<u64>(1, T / NG), pb = n * (f.link16 ? LK16 : H * 4);
        std::vector<u64> v{pb, n * H * 2, T * LATR * 4, pb, n * (f.gdpx8 ? XD8 : H * 2)};
        if (owns) v.push_back(n * PKB); else v.insert(v.end(), {n * H * 2, T * RTR[0] * 4, T * LATR * 2});
        return v;
    }
    Prefill(Impl& i, int rows, std::nullptr_t) : e(i), chunk((rows + 63) / 64 * 64), cap(std::min(chunk, (chunk / NLN + PF_TOK) / PF_TOK * PF_TOK)), own(cap / NG + 1) {}
    Prefill(Impl& i, int rows) : Prefill(i, rows, nullptr) {   // delegating: the destructor runs if this body throws
        const u64 C = chunk, T = cap, N = e.cfg.ctx;
        gs = gather_start(std::min(e.cfg.gather, 65536), e.cfg.ctx, 16);
        MCHECK(e.cfg.ctx <= KWIN || gs + chunk <= KWIN, "a chunk of %d tokens can start under masks and end above the window of %d positions", chunk, KWIN);   // small windows of test builds only
        const u64 M = std::min<u64>(N, (gs + T + 1023) / 1024 * 1024);   // M: the most rows that a lane with masked tokens sees
        const u64 np = T / PG + 2, mc = own + 1;         // pairs of a lane; tokens that a card selects for
        const u64 gath = np * ((std::min<u64>(N, PG * KSEL) + 32) * 5 + 8) + T * (NHA + (NG - 1) * NHQ[0]) * PSB;   // lists; partial sums
        const u64 find = std::max(std::min<u64>(N + 1023, SF_IW), (u64)SF_RUNMAX * 16) * 256 + mc * (SF_CAP * 8 + 4 * 6) + 64 + 16 * (N + 1023) * 4 + 2 * (N + 1023);   // select()
        const u64 mqa = T * 4 * (NHQ[0] * 256 + 512 + 512) + T * 2 * (XOS + H) + T * std::max(H * 2, NHA * 512) + T * std::max<u64>(SPK, M / 8) +
                        std::max({M * 256 + std::max(64 * M * 4, std::min(PF_SCORE_ROWS * M * 4, PF_SCORE_BYTES)), find, M * 1024 + gath});
        asz = std::max({T * 4 * (YS + 4 * GHC + GOR) + (T + GC) / GC * GHC * PSW * 4 + T * XOS * 2,
                        mqa, T * (DFR * 2 + H * 4),      // the dense FFN with the sums of its first half
                        T * 2 * LAT + T * 4 + T * TOPK * (2 * ER[0] + 4 * LAT + 12 * 4) + 12 * (T * TOPK * 2 / PF_TOK + NEXP),
                        e.cfg.exp8 ? C * LAT + C * 4 + C * TOPK * (EX8 + EXH * (2 * LAT + 16) + 6 * 4) + 12 * (C * TOPK * 2 / PF_TOK + NEXP) + 12 * NEXP * PF_TOK + (u64)lane_rows((int)C, true) * EXH * 2 * LAT : 0}) + 16 * 256;   // INT8 experts: the whole chunk
        if (!e.link.p2p) fprintf(stderr, "mistral5: prompt exchanges through host memory by %s (M5_XZC=%d)\n", zk ? "kernels" : "the copy engines", zc);
        for (int r = 0; r < NG; r++) {
            Card& k = e.c[r]; PfCard& p = c[r];
            k.use();
            for (int l = 0; l < NLN; l++) {
                stream_of(p.cs[l], first);
                p.so[l] = k.seen<char>(sob = (own + SEL_SPARE) * std::max<u64>(SPK, M / 8));
                for (cudaEvent_t* v : {&p.eP[l], &p.eS[l], &p.eD[l], &p.eR[l], &p.eG[l], &p.eL[l], &p.eQ[l], &p.eZ[l], &p.eM[l], &p.eB[l], &p.eH[l], &p.eO[l], &p.eU[l], &p.eW[l], &p.eY[l], &p.eN[l]}) CU(cudaEventCreateWithFlags(v, cudaEventDisableTiming));
                for (cudaEvent_t& v : p.eJ[l]) CU(cudaEventCreateWithFlags(&v, cudaEventDisableTiming));
                for (cudaEvent_t& v : p.eX[l]) CU(cudaEventCreateWithFlags(&v, cudaEventDisableTiming));
            }
            for (cudaEvent_t& v : eB[r]) CU(cudaEventCreateWithFlags(&v, cudaEventDisableTiming));
            p.jl = k.mal<int>((u64)NLN * (3 * PF_UL_MOST + 1));
            p.ids = k.mal<int>(C), p.nx = k.mal<int>(C), p.rs = k.mal<int>(C), p.part = e.cfg.link16 && !flex ? nullptr : k.seen<float>(C * H), p.db = k.seen<float>(C * DBR), p.xb = e.cfg.gdpx8 ? k.mal<bf16>(owns && !flex ? (u64)NLN * own * H : C * H) : nullptr, p.pk = e.cfg.link16 ? k.seen<char>(C * LK16) : nullptr, p.R = k.mal<float>((u64)NLN * own * 3 * H);
            p.xm = k.seen<bf16>(C * H), p.xs = k.seen<bf16>(owns && !flex ? (u64)NLN * own * H : C * H);
            for (int g = 0; g < NG; g++) p.ry[g] = owns && !flex ? nullptr : k.seen<float>(C * RTR[g]), p.rz[g] = owns && !flex ? nullptr : k.seen<bf16>(C * LATR), p.ss[g] = k.seen<float>(C);
            if (owns) p.dq = k.seen<float>((u64)NLN * own * DBR), p.rt = k.mal<char>((u64)NLN * own * RTB), p.pkt = k.seen<char>(C * PKB);
            if (!owns && ng_pick(true, false, false, false) && lane_rows((int)C, true) > 0) p.lat8e = k.mal<char>(C * LAT);
            if (owns || p.lat8e) {
                const u64 N = C * TOPK;
                p.pl = {k.mal<int>(N), k.mal<int>(N + NEXP * PF_TOK), k.mal<int>(N), k.mal<int>(3 * (N / (PF_TOK / 2) + NEXP)), k.mal<int>(1), k.mal<float>(N), k.mal<float>(C), k.mal<float2>(N + NEXP * PF_TOK)};
            }
            if (!scratch(r)) p.arena = k.seen<char>(asz);
            if (e.link.p2p) { CU(cudaStreamCreate(&p.cf)); CU(cudaStreamCreate(&p.ci)); for (cudaStream_t& v : p.cx) stream_of(v, first); if (flex) for (cudaStream_t& v : p.other) stream_of(v, !first); }
            else { p.cf = p.ci = p.cs[0]; for (cudaStream_t& v : p.cx) if (owns) stream_of(v, first); else v = p.cs[0]; }   // cx has kernels only, its results travel on cs
            for (cudaEvent_t* v : {&p.eK, &p.eC, &p.eI, &p.eV, &p.eE}) CU(cudaEventCreateWithFlags(v, cudaEventDisableTiming));
            // Where the history's rows arrive no peer looks, and the driver then seems to move them outside the queue in which the exchanges stand (604 tokens behind 200K 58.3 -> 55.3 and 58.7 -> 56.4 ms) [m5-pf-histway]
            if (k.split) p.rows = k.lone<char>(kv_rows_bytes(e.km, r, (int)N, KWIN, (int)k.kvb(), (int)k.ixb(), e.cfg.kv_ram), false, hist_seen());
        }
        if (owns) load_owner();
        ahead_init();
        cards([&](int r, Card&, PfCard&) { keep_init(r); });
        // what the owner has whole, and the buffers whose sizes follow from it
        e.load_own(e.own_plan([&](int w) { return form(w).all(); }), flex);
        xfown = e.own & OWN_FFN && e.own & OWN_DENSE && !flex;
        cards([&](int, Card& k, PfCard& p) {
            const Form f = form(e.own);
            p.xf = (bf16*)(xfown ? k.mal<char>(f.xf) : k.seen<char>(f.xf)), p.recv = (float*)k.seen<char>(f.recv), p.lp = (float*)k.seen<char>(f.lp), p.lr = (float*)k.seen<char>(f.lr), p.lx = (bf16*)k.mal<char>(f.lx);
        });
    }
    // Bytes of a card's buffers that depend on what the owner has whole (OWN_*): the FFN's read, `recv`, the experts' sums: with its feed-forward as int16 rows, for the owner alone. flex: room for both forms
    struct Form { u64 xf, recv, lp, lr, lx; u64 all() const { return xf + recv + lp + lr + lx; } };
    Form form(int w) const {
        const u64 C = chunk, O = (u64)NLN * own;
        const bool lq = w & OWN_FFN, less = lq && !flex;
        return {(less && w & OWN_DENSE ? O : C) * H * 2, NLN * lrecv(w), less ? C * LT16 : C * LAT * 4, less ? O * (NG - 1) * LT16 : C * (NG - 1 + EXH - 1) * LATR * 4, (lq ? std::max(C * LATR, O * LAT) : C * LATR) * 2};
    }
    static bool hist_seen() { return env_int("M5_HIST_SEEN", 0); }   // 1: the peers reach the place of the history's rows (PfCard::rows) too, as before; for a comparison
    u64 pbytes() const { return e.cfg.link16 ? LK16 : H * 4; }   // of a row of partials
    void need_part() { cards([&](int, Card& k, PfCard& p) { if (!p.part) p.part = k.seen<float>((u64)chunk * H); }); }   // for the checks: fp32 sums of a whole chunk
    void copy_over(char* d, int r, const char* q, int g, u64 bytes) {   // at the start, through host memory: no card reaches another's matrices
        std::vector<char> h(bytes);
        e.c[g].use(); CU(cudaMemcpy(h.data(), q, bytes, cudaMemcpyDeviceToHost));
        e.c[r].use(); CU(cudaMemcpy(d, h.data(), bytes, cudaMemcpyHostToDevice));
    }
    void load_owner() {                                  // the other cards' rows behind this card's own: router and latent down, decay and beta; in the order r, r + 1, r + 2
        cards([&](int r, Card& k, PfCard& p) {
            std::vector<unsigned> m[2];
            for (int j = 0; j < NG; j++) {
                const int g = (r + j) % NG;
                for (int i = 0; i < RTR[g] + LATR; i++) m[0].push_back(i < RTR[g] ? rt_expert(RTR0[g] + i) : rt_latent(g * LATR + i - RTR[g]));
                for (int i = 0; i < 4 * GHC; i++) m[1].push_back(g * own * 4 * GHC * 4 + i * 4);   // the rows of card g side by side: they go to it in one copy
            }
            for (int i = 0; i < 2; i++) { p.map[i] = k.mal<unsigned>(m[i].size()); CU(cudaMemcpy(p.map[i], m[i].data(), m[i].size() * 4, cudaMemcpyHostToDevice)); }
            for (size_t b = 0; b < e.blocks.size(); b++) for (Mat Layer::*w : {&Layer::rd, &Layer::db}) if (w == &Layer::rd ? e.blocks[b].ffn == 'E' : !e.blocks[b].mqa) {
                char* d = (k.L[b].*w).p + (k.L[b].*w).bytes();
                for (int j = 1; j < NG; j++) { const int g = (r + j) % NG; const Mat& o = e.c[g].L[b].*w; copy_over(d, r, o.p, g, o.bytes()); d += o.bytes(); }
            }
        });
    }
    ~Prefill() {
        if (e.dead) return;                              // freeing would wait for the stopped card
        for (int r = 0; r < NG; r++) {
            use_rank(r);
            cudaDeviceSynchronize();
            for (int l = 0; l < NLN; l++) {
                cudaStreamDestroy(c[r].cs[l]);
                for (cudaEvent_t v : {c[r].eP[l], c[r].eS[l], c[r].eD[l], c[r].eR[l], c[r].eG[l], c[r].eL[l], c[r].eQ[l], c[r].eZ[l], c[r].eM[l], c[r].eB[l], c[r].eH[l], c[r].eO[l], c[r].eU[l], c[r].eW[l], c[r].eY[l], c[r].eN[l]}) cudaEventDestroy(v);
                for (cudaEvent_t v : c[r].eJ[l]) cudaEventDestroy(v);
                for (cudaEvent_t v : c[r].eX[l]) cudaEventDestroy(v);
            }
            for (cudaEvent_t v : eB[r]) cudaEventDestroy(v);
            for (cudaEvent_t v : {c[r].eK, c[r].eC, c[r].eI, c[r].eV, c[r].eE}) cudaEventDestroy(v);
            if (e.link.p2p) cudaStreamDestroy(c[r].cf), cudaStreamDestroy(c[r].ci);
            if (e.link.p2p || owns) for (cudaStream_t v : c[r].cx) cudaStreamDestroy(v);
            for (cudaStream_t v : c[r].other) if (v) cudaStreamDestroy(v);
            if (c[r].am.s) cudaStreamDestroy(c[r].am.s);
            for (cudaEvent_t v : {c[r].am.in[0], c[r].am.in[1], c[r].am.done}) if (v) cudaEventDestroy(v);
            sc[r].free_all();                            // (memory that is mapped behind the experts too goes with that)
            for (auto& m : marks[r]) cudaEventDestroy(m.ev);
        }
        for (auto& x : hops) hop_close(x.second);        // idle since the loop above
        for (auto& v : outs) for (Out& o : v) {
            if (!o.s) continue;
            cudaStreamDestroy(o.s);
            for (cudaEvent_t x : o.in) cudaEventDestroy(x);
            for (auto& y : o.out) for (cudaEvent_t x : y) if (x) cudaEventDestroy(x);
            link_free(o.buf);
        }
    }
    static constexpr int NSTRM = 2 * NLN + 4, SAM = NSTRM - 1;   // streams of a card as mark() numbers them: compute, the lanes' copy streams, the history's K/V rows, its index rows, cx by lane, the experts copied ahead
    static std::string stream_name(int s) {
        return s == SAM ? "stream of the experts copied ahead" : s > NLN + 2 ? "owner's stream of lane " + std::to_string(s - NLN - 3) : s > NLN + 1 ? std::string("stream of the index rows") : s > NLN ? std::string("stream of the history")
             : s ? "copy stream of lane " + std::to_string(s - 1) : std::string("compute stream");
    }
    cudaStream_t stream(int r, int s) const { return s == SAM ? c[r].am.s : s > NLN + 2 ? c[r].cx[s - NLN - 3] : s > NLN + 1 ? c[r].ci : s > NLN ? c[r].cf : s ? c[r].cs[s - 1] : e.c[r].s; }
    void mark(int r, int strm, const char* name) {       // end of a stage on a stream (profile only)
        if (fault) fault(r, strm, name);
        if (!prof) return;
        cudaEvent_t v;
        CU(cudaEventCreate(&v));
        CU(cudaEventRecord(v, stream(r, strm)));
        marks[r].push_back({std::string(name) + (strncmp(name, "idle", 4) ? "" : kind), strm, v});
    }
    template <class F> void cards(F f) { for (int r = 0; r < NG; r++) { e.c[r].use(); f(r, e.c[r], c[r]); } }
    std::set<const void*> big[NG];
    void smem(int r, const void* f, int bytes) {         // more than 48 KB of shared memory has to be asked for, once per kernel and card
        if (big[r].insert(f).second) CU(cudaFuncSetAttribute(f, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
    }
    int nsm[NG] = {};
    int sms(int r) { if (!nsm[r]) CU(cudaDeviceGetAttribute(&nsm[r], cudaDevAttrMultiProcessorCount, dev_of(e.c[r].r))); return nsm[r]; }   // SMs of a card
    static void ok() { CU(cudaGetLastError()); }
    static unsigned grid(u64 n, int per) { return (unsigned)((n + per - 1) / per); }
    // M5_XZC >= 1: kernels of the two cards move the pieces instead of their copy engines; same bytes. By itself (1: same streams and events too) as fast as the copies; 2 needs it, see early()
#ifdef _WIN32
    static constexpr int ZC_DEF = ng_pick(0, 0, 2, 2);  // (2 cards, 10K prompt: 5,871 tok/s by the copy engines, 5,710 with 2)
#else
    static constexpr int ZC_DEF = 0;
#endif
    static constexpr int ZC_BLOCKS = 8;                  // of 256 threads (Flash-Next: 16 and 32 were slower)
    const int zc = e.link.p2p ? 0 : env_int("M5_XZC", ZC_DEF);   // without P2P: prompt exchanges by the copy engines (0), by kernels on pinned host memory (1), these also as early as the rows are there and once for all peers (2, default on Windows with 3 cards), the same by the copy engines (3)
    const bool zk = zc == 1 || zc == 2;                  // by kernels
    static void zcopy(cudaStream_t s, char* d, const char* p, u64 w, u64 pitch, u64 n) {
        MCHECK((((u64)d | (u64)p | w | pitch) & 3) == 0, "an exchange of %llu bytes that are not whole words", (unsigned long long)w);
        k_pf_zc<<<ZC_BLOCKS, 256, 0, s>>>(PfZc{d, p, w, pitch, (int)n});
        ok();
    }
    mutable std::map<std::pair<cudaStream_t, int>, Hop> hops;   // by target stream and source card
    // Without P2P: rows of `width` bytes, `pitch` apart on card pr, side by side to card dr, through pinned host memory in pieces (exchange_hop.cuh). Never a peer copy of the driver: after a failed data
    // check peer access may still be on.
    void staged(cudaStream_t s, char* d, int dr, const char* p, int pr, u64 width, u64 pitch, u64 n) const {
        MCHECK(n == 1 || width <= HPIECE, "rows of %llu bytes", (unsigned long long)width);
        Hop& h = hops[{s, pr}];
        auto src = [&] { e.c[pr].use(); };
        auto dst = [&] { e.c[dr].use(); };
        if (!h.s) hop_open(h, dev_of(pr), src, dst);
        hop_copy(h, s, d, p, width, pitch, n, src, dst,
                 [&](char* b, const char* q, u64 w, u64 at, u64 m) { if (zk) zcopy(h.s, b, q, w, at, m); else CU(cudaMemcpy2DAsync(b, w, q, at, w, m, cudaMemcpyDeviceToHost, h.s)); },
                 [&](char* to, const char* b, u64 bytes) { if (zk) zcopy(s, to, b, bytes, bytes, 1); else CU(cudaMemcpyAsync(to, b, bytes, cudaMemcpyHostToDevice, s)); });
    }
    // M5_XZC=2: the store of an exchange waits for the event `ev` of its source alone, not for what the target's stream did before (staged(): the pulls of a stream one after the other, each a
    // store and then a load, while the compute waited: 0.6 of 1.7 s of a 10K prompt). A stream per source card and lane stores, all exchanges of a lane through one ring of pieces;
    // rows that all peers read are stored once. Every wait is for something issued before it, so the ring cannot lock up.
    // Slots: coll() and the latent sums offer the rows of all targets before any of them is read, up to 6 pieces each (opiece): 12 of 16 with two targets, 18 with three
    static constexpr int OSLOTS = std::max(16, 8 * (NG - 1));
    static_assert(OSLOTS >= 6 * (NG - 1), "the ring holds one exchange for every target");
    struct Offer { std::vector<std::pair<int, u64>> at; int left; };   // slots and bytes; targets that have not read it yet
    struct Out { cudaStream_t s = nullptr; char* buf = nullptr; cudaEvent_t in[OSLOTS] = {}, out[OSLOTS][NG] = {}; unsigned read[OSLOTS] = {}; int open[OSLOTS] = {}; u64 n = 0; std::map<std::pair<const void*, int>, Offer> offers; };
    mutable Out outs[NG][NLN];
    u64 opiece() const { return std::max<u64>(HPIECE, ((u64)own * (e.cfg.link16 ? LK16 : H * 4) / 6 + 65535) / 65536 * 65536); }   // the largest exchange in 6 pieces: two of them fit the ring
    Out& outq(int pr, int l) const {
        Out& o = outs[pr][l];
        if (o.s) return o;
        o.buf = (char*)link_alloc(opiece() * OSLOTS, dev_of(pr));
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
        if (zk) zcopy(o.s, o.buf + i * opiece(), p, w, pitch, n);
        else CU(cudaMemcpy2DAsync(o.buf + i * opiece(), w, p, n > 1 ? pitch : w, w, n, cudaMemcpyDeviceToHost, o.s));
        CU(cudaEventRecord(o.in[i], o.s));
        return i;
    }
    void load(Out& o, int i, cudaStream_t s, char* d, int dr, u64 bytes) const {
        e.c[dr].use();
        CU(cudaStreamWaitEvent(s, o.in[i], 0));
        if (zk) zcopy(s, d, o.buf + i * opiece(), bytes, bytes, 1);
        else CU(cudaMemcpyAsync(d, o.buf + i * opiece(), bytes, cudaMemcpyHostToDevice, s));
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
        else if (bytes && small && bytes <= (u64)SMALL_KB << 10 && !(((u64)d | (u64)p | bytes) & 15) && s != c[dr].cf && s != c[dr].ci) {   // (the history's rows keep their copies)
            k_pf_zp<<<ZP_BLOCKS, 256, 0, s>>>(PfZp{(char*)d, (const char*)p, bytes / 16});
            ok();
        }
        else if (bytes && zc > 1 && ev) early(s, (char*)d, dr, (const char*)p, pr, bytes, bytes, 1, ev, l, all);
        else if (bytes && !e.link.p2p) staged(s, (char*)d, dr, (const char*)p, pr, bytes, bytes, 1);
        else if (bytes) CU(cudaMemcpyPeerAsync(d, dr, p, pr, bytes, s));
    }

    // cache rows [from, rows) of a sequence, from: the start of a page, from its pages on card g, into one piece; neighbouring pages go in one copy
    // index: index rows (VRAM); else K/V rows, in host memory with Config::kv_ram: up to HRUN neighbouring pages in one copy, not over the edge of a slab (a registration ends there), and not more,
    // as the small exchanges of the chunk have to get in between
    static constexpr int HRUN = 4;
    void pull(cudaStream_t s, char* d, int dr, const char* base, int g, int seq, int from, int rows, u64 rb, bool index = false, cudaEvent_t ev = nullptr) const {
        const Card& o = e.c[g];
        const std::vector<int>& pg = e.pages[seq];
        const int pr = o.pr();
        d -= from * rb;
        if (o.ram && !index) {
            for (int i = from / pr, n; i * pr < rows; i += n) {
                for (n = 1; n < HRUN && (i + n + 1) * pr <= rows && pg[i + n] == pg[i] + n && pg[i + n] % RAM_SLAB; n++) {}
                if (n > 1) CU(cudaMemcpy2DAsync(d + i * pr * rb, pr * rb, base + pg[i] * o.kpb, o.kpb, pr * rb, n, cudaMemcpyDefault, s));
                else CU(cudaMemcpyAsync(d + i * pr * rb, base + pg[i] * o.kpb, std::min(pr, rows - i * pr) * rb, cudaMemcpyDefault, s));
            }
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
        if constexpr (F == F8 && JOIN) { if (!listed<F, EP>(k, p, st)) shaped_as<F, EP, JOIN, PF_JOINW>(k, p, st, std::make_index_sequence<std::size(PF_JOINW)>()); }
        else if constexpr (F == F8) shaped_as<F, EP, JOIN, PF_FP8W>(k, p, st, std::make_index_sequence<std::size(PF_FP8W)>());
        else if constexpr (F == BR) shaped_as<F, EP, JOIN, PF_BFW>(k, p, st, std::make_index_sequence<std::size(PF_BFW)>());
        else if constexpr (F == I8S) shaped_as<F, EP, JOIN, PF_I8W>(k, p, st, std::make_index_sequence<std::size(PF_I8W)>());
        else gemm_as<F, EP, JOIN, 16, 16>(k, p, st);
    }
    // The owner's shared w2 + latent up for a lane's third of 1,281 to 1,408 tokens, i.e. in every full chunk: 11 equal units of 128 tokens are 264 blocks, 18 more than three an SM, and the launch
    // ends with the SMs that got four. Seven units of 128 and then units of 96, the large ones first: 8 % shorter in the engine, same bits; a fresh prompt of 8,014 tokens
    // 322.7 -> 321.5 ms, a full chunk behind 20,000 tokens level
    static constexpr int UL_BIG = 7, UL_SMALL = 96, UL_FROM = 1281, UL_TO = 1408;
    template <int F, int EP> bool listed(Card& k, PfG p, cudaStream_t st) {
        if (!(xmode & PFX_UNITS) || !ownf || p.ul || p.T < UL_FROM || p.T > UL_TO || sms(k.r) != 82) return false;   // (264 blocks are 18 too many for 82 SMs; other cards: shaped_as counts)
        static_assert(pf_units(UL_TO, UL_BIG, 128, UL_SMALL) <= PF_UL_MOST);
        PfCard& q = c[k.r];
        int i = 0;                                       // a list a length: the lanes of a chunk differ, and a list made again at every lane costs a launch each time (E1: the gain was gone)
        while (i < NLN && q.jlT[i] != p.T) i++;
        constexpr int LW = 3 * PF_UL_MOST + 1;           // words of a list, the last one its length
        if (i == NLN) {
            i = q.jlat, q.jlat = (i + 1) % NLN, q.jlT[i] = 0;
            k_pf_units<<<1, 1, 0, st ? st : k.s>>>(q.jl + i * LW, q.jl + i * LW + LW - 1, p.T, UL_BIG, 128, UL_SMALL);
            ok();
            q.jlT[i] = p.T;                              // not before: a launch that failed (no room for its code) would leave the next chunk of this length an old list, and wrong sums without an error
        }
        p.ul = q.jl + i * LW, p.nu = p.ul + LW - 1, p.units = pf_units(p.T, UL_BIG, 128, UL_SMALL), p.utok = 128, p.estride = 0;
        gemm_as<F, EP, true, 8, 16>(k, p, st);           // all launches of a list and all that read it are on one stream: the compute stream
        return true;
    }
    // the shape whose launch should end first: full waves of the card, then a last one that is as deep as its fullest SM
    template <int F, int EP, bool JOIN, const auto& S, size_t... I> void shaped_as(Card& k, const PfG& p, cudaStream_t st, std::index_sequence<I...>) {
        const int steps = (p.nb + 1) / 2 + (JOIN ? p.nb2 : 0);
        int best = 0; float least = 1e30f;
        ((void)[&] {
            const int per = fits<F, EP, JOIN, S[I].wb, S[I].n>(k.r), n = (int)(grid(p.rows, S[I].wb * 16) * grid(p.T, S[I].n * 8)), rest = n % (sms(k.r) * per);
            const float c = steps * (n / (sms(k.r) * per) * per * S[I].w + (rest ? std::max(S[I].l, (float)grid(rest, sms(k.r)) * S[I].w) : 0.f));
            if (c < least) least = c, best = (int)I;
        }(), ...);
        ((void)((int)I == best && (gemm_as<F, EP, JOIN, S[I].wb, S[I].n>(k, p, st), true)), ...);
    }
    // blocks of a shape an SM holds: by registers, threads and shared memory
    template <int F, int EP, bool JOIN, int WB, int N> int fits(int r) {
        static int per = 0;
        if (!per) {
            cudaFuncAttributes a{};
            CU(cudaFuncGetAttributes(&a, k_pf_gemm<F, WB, EP, JOIN, N>));
            per = std::max(1, sm_blocks(a.numRegs, pf_smem(F, WB, N * 8), WB * 32));
        }
        return per;
    }
    template <int F, int EP, bool JOIN, int WB, int N> void gemm_as(Card& k, PfG p, cudaStream_t st) {
        p.slabs = (int)grid(p.rows, WB * 16);
        if (!p.ul) p.units = (int)grid(p.T, N * 8), p.utok = N * 8;
        constexpr int sm = pf_smem(F, WB, N * 8);
        static_assert(sm <= 102400 && (!JOIN || F == F8));
        MCHECK(F != F8 || p.nb % 4 != 1, "a matrix of %d blocks of columns: the last turn of pf_weave_f8 takes two blocks and more", p.nb);
        smem(k.r, (const void*)k_pf_gemm<F, WB, EP, JOIN, N>, sm);
        k_pf_gemm<F, WB, EP, JOIN, N><<<p.units * p.slabs, WB * 32, sm, st ? st : k.s>>>(p);
        ok();
    }
    template <int F, int EP> void gemm8(Card& k, PfG p) { if (p.utok == PF_TOK) gemm8_as<F, EP, PF_N>(k, p); else gemm8_as<F, EP, PF_N / 2>(k, p); }
    template <int F, int EP, int N> void gemm8_as(Card& k, PfG p) {   // INT8 tensor cores, units only, of 8 N tokens; w1 (F4, P_EXP) or w2 (F4C, P_RAW)
        p.slabs = (int)grid(p.rows, 128);
        MCHECK(p.rows <= (EP == P_EXP ? EXR : LAT) && (EP == P_EXP || p.nb <= EXPC), "the experts of a prompt: %d rows, %d blocks of columns in one launch; the kernels hold for %d rows of an expert (one card runs them in pieces of that size)", p.rows, p.nb, EXR);
        const auto go = [&](auto kern, int sm) { smem(k.r, (const void*)kern, sm); kern<<<p.units * p.slabs, 256, sm, k.s>>>(p); ok(); };
        if constexpr (EP == P_EXP) go(k_pf_exp1<N, LAT / 32, EX8, N == PF_N ? 2 : 3>, Exp1S<N, LAT / 32>::END);
        else go(k_pf_exp2<N, EXPC, EX8, N == PF_N ? 2 : 3>, Exp2S<N, EXPC>::END);
    }
    // ny: rows from a piece of w2's output to the next (0: N; the processor lane's rows lie behind the card's N, prefill_lane.cuh)
    void experts8(int r, Card& k, PfG g1, PfG g2, const Layer& L, int N, const char* x8, char* y8, unsigned char* ye, bool w1 = true, int ldx = LAT, int ny = 0) {   // w1 = false: w2 alone (bench)
        g1.x8 = x8, g1.ldx8 = ldx, g1.y8 = y8, g1.ldy = EX8, g1.ye = ye, g1.lo = L.lo1;
        g2.x8 = y8, g2.xe = ye, g2.lo = L.lo2;
        if constexpr (EXH > 1) {                         // one card: an expert's rows in EXH pieces with the shapes and the arithmetic of so many cards' shares (prefill_gemm8.cuh); y of w2: EXH outputs one behind the other
            const u64 hb = g1.estride / EXH;
            for (int h = 0; h < EXH && w1; h++) {
                PfG a = g1;
                a.w = g1.w + h * hb, a.rows = EXR, a.y8 = y8 + h * EXR, a.ye = ye + (u64)h * N * 16, a.lo = L.lo1 + (u64)h * NEXP * EXR;
                gemm8<F4, P_EXP>(k, a);
                k_pf_level<<<grid(N, 8), 256, 0, k.s>>>(a.y8, EX8, a.ye, N, EXR);
            }
            ok();
            mark(r, 0, "expert w1");
            for (int h = 0; h < EXH; h++) {
                PfG b = g2;
                b.x8 = y8 + h * EXR, b.xe = ye + (u64)h * N * 16, b.nb = EXPC, b.an = h, b.lo = L.lo2 + (u64)h * NEXP * LAT, b.y = (bf16*)g2.y + (u64)h * (ny ? ny : N) * LAT;
                gemm8<F4C, P_RAW>(k, b);
            }
            mark(r, 0, "expert w2");
            return;
        }
        if (w1) {
            gemm8<F4, P_EXP>(k, g1);
            k_pf_level<<<grid(N, 8), 256, 0, k.s>>>(y8, EX8, ye, N, g1.rows);
        }
        ok();
        mark(r, 0, "expert w1");
        if (g2.an) here(r, k, 1);
        gemm8<F4C, P_RAW>(k, g2);
        mark(r, 0, "expert w2");
    }
    void dense8(Card& k, PfG p, const char* x8) {        // INT8 weights and activations (rows of XD8 bytes)
        constexpr int sm = Dense8S<PF_N>::END;
        static_assert(sm <= 51200);                      // two blocks per SM
        p.x8 = x8, p.units = (int)grid(p.T, PF_TOK), p.slabs = (int)grid(p.rows, 128);
        smem(k.r, (const void*)k_pf_dense8<PF_N, 2>, sm);
        k_pf_dense8<PF_N, 2><<<p.units * p.slabs, 256, sm, k.s>>>(p);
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
    static float* sums(const PfCard& p, const PfLane& n) { return p.part ? p.part + (u64)n.t0 * H : nullptr; }   // fp32 sums of a lane; int16 partials: not there (finish() writes pk)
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
        const bool ow = w == &Layer::wmix && own_wo(wb), of = w == &Layer::wffn && own_ffn(wb);   // the owner makes the write itself: from what the cards have in front of wo; in s3_own()
        const u64 pbytes = ow ? GOB : this->pbytes();
        bool st = false;                                 // steered rows in this write; the MTP layer's rows are not steered, as its passes
        if (w && wb < (int)e.blocks.size()) for (const PfSeg& g : n.sg) st |= e.steered(g.row);
        auto parts = [&](int g, int r) { return (const float*)((const char*)(e.cfg.link16 ? c[g].pk : (char*)c[g].part) + n.t0 * this->pbytes() + (u64)lo(n.T, r) * pbytes); };   // card g's of the rows of card r
        for (int i = 1; i < NG && w && !of; i++) for (int r = 0; r < NG; r++) offer(parts((r + i) % NG, r), (r + i) % NG, r, (u64)(lo(n.T, r + 1) - lo(n.T, r)) * pbytes, c[(r + i) % NG].eP[l], l);   // in the order of the pulls
        cards([&](int r, Card& k, PfCard& p) {
            const int a = lo(n.T, r), m = lo(n.T, r + 1) - a;
            StrP sp = k.stp;                             // steering: the block of this write as in steer_of()
            if (st) sp.blk = wb, sp.last = w == &Layer::wffn || !e.blocks[wb].ffn;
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
                for (int i = 1; i < NG && !of; i++) {
                    const int g = (r + i) % NG;
                    float* d = p.recv + (l * lrecv() + (u64)(i - 1) * own * pbytes) / 4;
                    CU(cudaStreamWaitEvent(p.cs[l], c[g].eP[l], 0));
                    pull(p.cs[l], d, r, parts(g, r), g, (u64)m * pbytes, c[g].eP[l], l);
                    q.p[g] = d;
                }
                if (ow || of) {
                    if (ow && m) {
                        PfG z = mk(k.L[wb].wo, nullptr, GOR, m, own_sums(p, l), H);
                        z.w = k.L[wb].fwo, z.nb = NG * z.nb;
                        for (int g = 0; g < NG; g++) z.xg[g] = (const bf16*)q.p[g];
                        gemm<I8S, P_RAW>(k, z, p.cs[l]);
                        mark(r, 1 + l, "wo of the own tokens");
                    }
                    q.one = 1, q.p[0] = own_sums(p, l);
                }
                const Write& x = lay(r, wb).*w;
                for (int i = 0; i < 3; i++) q.ret[i] = x.ret[i], q.wc[i] = x.wc[i];
            }
            const Layer& y = lay(r, b);
            const u64 at = (u64)(n.t0 + a) * H;
            if (which == 1) q.r[q.nr++] = rd(y.ffn, own_ffn(b) ? xfo(p, n, r) : p.xf + at, e.cfg.fp8_act);
            else { const bool q8 = mix8(b); q.r[q.nr++] = rd(mix(r, b), q8 ? (bf16*)xm8(p, n, a) : p.xm + at, q8 ? 2 : 0); if (sc) q.r[q.nr++] = rd(y.sc, byown ? p.xs + (u64)l * own * H : p.xs + at, 0); }
            mark(r, 1 + l, "partials in");
            if (m && st) k_pf_own_st<<<m, 384, 0, p.cs[l]>>>(q, sp); else if (m) k_pf_own<<<m, 384, 0, p.cs[l]>>>(q);
            ok();
            CU(cudaEventRecord(p.eS[l], p.cs[l]));
            mark(r, 1 + l, "owner");
        });
        cards([&](int r, Card&, PfCard& p) {
            auto from = [&](auto f) {                    // f(card, first value, bytes in bf16) for the rows of the other owners
                for (int i = 1; i < NG; i++) { const int g = (r + i) % NG; f(g, (u64)(n.t0 + lo(n.T, g)) * H, (u64)(lo(n.T, g + 1) - lo(n.T, g)) * H * 2); }
            };
            const bool home = which == 1 && own_ffn(b);  // the read stays where it is
            for (int i = 1; i < NG && !home; i++) CU(cudaStreamWaitEvent(p.cs[l], c[(r + i) % NG].eS[l], 0));
            if (home) {}
            else if (which == 1) from([&](int g, u64 a, u64 m) { pull(p.cs[l], p.xf + a, r, c[g].xf + a, g, m, c[g].eS[l], l, true); });
            else {                                       // the mixer read first: it can start on it
                from([&](int g, u64 a, u64 m) {
                    if (mix8(b)) pull(p.cs[l], xm8(p, n, lo(n.T, g)), r, xm8(c[g], n, lo(n.T, g)), g, m / (H * 2) * XD8, c[g].eS[l], l, true);
                    else pull(p.cs[l], p.xm + a, r, c[g].xm + a, g, m, c[g].eS[l], l, true);
                });
                CU(cudaEventRecord(p.eM[l], p.cs[l]));
                if (sc && solo) {
                    CU(cudaStreamWaitEvent(p.cx[0], p.eS[l], 0));
                    for (int i = 1; i < NG; i++) CU(cudaStreamWaitEvent(p.cx[0], c[(r + i) % NG].eS[l], 0));
                    from([&](int g, u64 a, u64 m) { pull(p.cx[0], p.xs + a, r, c[g].xs + a, g, m, c[g].eS[l], l, true); });
                    CU(cudaEventRecord(p.eD[l], p.cx[0]));
                    mark(r, NLN + 3, "experts' read in");
                    return;
                }
                if (sc && !byown) from([&](int g, u64 a, u64 m) { pull(p.cs[l], p.xs + a, r, c[g].xs + a, g, m, c[g].eS[l], l, true); });
            }
            CU(cudaEventRecord(p.eD[l], p.cs[l]));
            mark(r, 1 + l, "reads in");
        });
        const bool own_rows = byown && which == 2 && b != (int)e.blocks.size();
        const bool last = n.t0 + n.T == cur.back().t0 + cur.back().T;
        if (own_rows) packet(n, b, sc);
        if (own_rows && sc) {
            held.push_back(n);
            if (last || !latepk) { for (auto& x : held) packets_in(x); held.clear(); }
            if (last) plan_ahead(l, b, n.t0 + n.T);
        }
        index_next(l);
        // a GEMM of 32 rows has work for a third of the SMs: it runs here, beside whatever the compute stream does
        if (which == 2 && b != (int)e.blocks.size() && !own_rows) cards([&](int r, Card& k, PfCard& p) {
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
    void ready(const PfLane& n, const char* what) { cards([&](int r, Card& k, PfCard& p) { CU(cudaStreamWaitEvent(k.s, p.eD[n.l], 0)); mark(r, 0, what); }); }   // what: the name of the wait in the stage table

    // The first lane of a chunk starts with the mixer, whose read arrives first; the others with the router, so that the experts do not wait for it
    void s1(const PfLane& n, int b) {
        const Block& B = e.blocks[b];
        const bool first = n.l == 0 && B.ffn == 'E';
        const bool pe = first && pearly && e.c[0].L[b].lo1;   // one card, a chunk of one lane that the processor lane takes: the experts' lists in front of the mixer (plan_early)
        if (pe) { ready(n, "idle: experts' read"); route_in(n, b); plan_early(n, b); }
        if (first && !byown) cards([&](int r, Card& k, PfCard& p) { CU(cudaStreamWaitEvent(k.s, p.eM[n.l], 0)); mark(r, 0, "idle: mixer read"); });
        else ready(n, n.l ? "idle: mixer's read, lane 1" : "idle: mixer's read, lane 0");
        if (B.ffn == 'E' && (!first || solo) && !byown) route_in(n, b);
        if (B.mqa) mqa(n, b); else cards([&](int r, Card& k, PfCard& p) { gdp(n, b, r, k, p); });
        if (first && !solo && !byown && !pe) ready(n, "idle: experts' read"), route_in(n, b);
    }
    // byown: what the owner of the tokens makes of the reads of block b for all cards, and its way to them. sc: the block has experts
    void packet(const PfLane& n, int b, bool sc) {
        const int l = n.l, T = n.T, rows = lay(0, b).db.rows;
        const bool gd = b < (int)e.blocks.size() && !e.blocks[b].mqa;   // decay and beta rows differ by card; index key and head weights are the same on all
        const u64 rb = rows * 4, part = gd ? own * rb : 0;   // bytes of a token for one card; from the rows of one card to the next in dq
        cards([&](int r, Card& k, PfCard& p) {
            const int a = lo(T, r), m = lo(T, r + 1) - a;
            const cudaStream_t s = p.cx[l];
            const Layer& L = lay(r, b);
            CU(cudaStreamWaitEvent(s, p.eS[l], 0));
            if (m) {
                const bf16* x = p.xm + (u64)(n.t0 + a) * H;
                if (mix8(b)) {
                    bf16* y = p.xb + (u64)l * own * H;
                    k_pf_unx8<<<m, 384, 0, s>>>(xm8(p, n, a), y);
                    x = y;
                }
                float* dq = p.dq + (u64)l * own * DBR;
                PfG q = mk(L.db, x, H, m, dq, gd ? (int)rb : rows);
                if (gd) q.rows = rows * NG, q.map = p.map[1], gemm<BR, P_MAP>(k, q, s); else gemm<BR, P_RAW>(k, q, s);
            }
            CU(cudaEventRecord(p.eO[l], s));
            mark(r, NLN + 3 + l, "decay beta, index key");
            if (!sc) return;
            if (m) {
                char *rt = p.rt + (u64)l * own * RTB, *pk = p.pkt + (u64)(n.t0 + a) * PKB;
                PfG q = mk(L.rd, p.xs + (u64)l * own * H, H, m, rt, RTB);
                q.rows = NEXP + LAT, q.map = p.map[0];
                gemm<BR, P_MAP>(k, q, s);
                PfRouteP z{};
                for (int g = 0; g < NG; g++) z.y[g] = (const float*)rt + RTR0[g], z.ys[g] = RTB / 4, z.z[g] = (const bf16*)(rt + NEXP * 4) + g * LATR;
                z.zs = RTB / 2, z.bias = L.bias, z.kmin = k.kmin, z.kscale = k.kscale, z.T = m;
                e.promo_of(z, L);
                z.lat8 = pk, z.ids = (int*)(pk + PK_IDS), z.ew = (float*)(pk + PK_EW), z.ls = (float*)(pk + PK_LS), z.l8s = PKB, z.is = z.ss = PKB / 4;
                k_pf_route<<<grid(m, 8), 256, 0, s>>>(z);
                ok();
            }
            CU(cudaEventRecord(p.eR[l], s));
            mark(r, NLN + 3 + l, "router, top 10");
        });
        auto peers = [&](int r, auto f) { for (int i = 1; i < NG; i++) { const int g = (r + i) % NG; f(g, (u64)lo(T, g), (u64)(lo(T, g + 1) - lo(T, g))); } };
        cards([&](int r, Card&, PfCard& p) {
            char* d = (char*)(p.db + (u64)n.t0 * DBR);
            const u64 at = (u64)l * own * DBR * 4 + r * part, a = lo(T, r), m = lo(T, r + 1) - a;   // this card's rows in anybody's dq
            CU(cudaStreamWaitEvent(p.cs[l], p.eO[l], 0));
            if (m) CU(cudaMemcpyAsync(d + a * rb, (char*)p.dq + at, m * rb, cudaMemcpyDeviceToDevice, p.cs[l]));
            peers(r, [&](int g, u64 q, u64 v) {
                CU(cudaStreamWaitEvent(p.cs[l], c[g].eO[l], 0));
                pull(p.cs[l], d + q * rb, r, (char*)c[g].dq + at, g, v * rb, c[g].eO[l], l);
            });
            CU(cudaEventRecord(p.eB[l], p.cs[l]));
            mark(r, 1 + l, "decay beta in");
        });
    }
    // The packets are ready late, behind two GEMMs, and needed last, behind the mixers of all lanes. In front of the other lane's collective they held that back (300 -> 292 ms for 5,004 tokens
    // behind 202K), so the first lane's wait until it is issued: `held`
    bool latepk = false;                                 // the chunk at work goes this way
    std::vector<PfLane> held;
    void packets_in(const PfLane& n) {
        const int l = n.l, T = n.T;
        cards([&](int r, Card&, PfCard& p) {
            CU(cudaStreamWaitEvent(p.cs[l], p.eR[l], 0));
            for (int i = 1; i < NG; i++) {
                const int g = (r + i) % NG;
                const u64 q = lo(T, g), v = lo(T, g + 1) - q, at = (n.t0 + q) * PKB;
                CU(cudaStreamWaitEvent(p.cs[l], c[g].eR[l], 0));
                pull(p.cs[l], p.pkt + at, r, c[g].pkt + at, g, v * PKB, c[g].eR[l], l, true);
            }
            CU(cudaEventRecord(p.eG[l], p.cs[l]));
            mark(r, 1 + l, "packets in");
        });
    }
    // The lists of the experts (one block, 0.2 ms at 8K, and nothing beside it on the compute stream) as soon as the packets of all lanes are here, on the owner's stream of the last lane. The lists of
    // the block before are free: s2() read them before the eP that this lane's owner kernel waited for
    struct { int b = -1, T = 0; } planned;
    static int unit(int T) { return T < PF_FEW ? PF_TOK / 2 : PF_TOK; }   // rows of an expert unit, INT8 experts
    void plan_ahead(int l, int b, int T) {
        cards([&](int r, Card& k, PfCard& p) {
            const PfCard::Plan& x = p.pl;
            for (int i = 0; i <= l; i++) CU(cudaStreamWaitEvent(p.cx[l], p.eG[i], 0));
            k_pf_packet<<<grid(T * TOPK, 256), 256, 0, p.cx[l]>>>(p.pkt, T, x.ids, x.ew, x.ls);
            k_pf_plan<<<1, 1024, 0, p.cx[l]>>>(x.ids, x.ew, T * TOPK, x.row, nullptr, x.inv, x.ul, x.nu, unit(T), x.ls, x.fu, from_host(r, b) M5_PROMO_HITS(r, k.L[b]));
            ok();
            CU(cudaEventRecord(p.eK, p.cx[l]));
            mark(r, NLN + 3 + l, "plan");
        });
        planned = {b, T};
    }
    // One card, a chunk of one lane, the processor lane on: the routed experts read the streams from BEFORE the block's mixer, so top 10, the int8 latents, the unit lists and the lane's record are
    // made in front of the mixer, into lists and latents that stay (PfCard::pl, lat8e: the mixer reuses the step's scratch). s2() takes them and issues nothing of this again; the host's wait for the
    // record in lane_block() then meets a record that is long done, and the lane computes while the card does the mixer. Same kernels on the same inputs: same bits (M5_LANE_EARLY=0: as before).
    // The lists of the block before are free: its launches were issued on this stream before
    struct { int b = -1, T = 0; } early_at;
    bool pearly = false;                                 // the chunk at work goes this way
    void plan_early(const PfLane& n, int b) {
        const int T = n.T, N = T * TOPK;
        cards([&](int r, Card& k, PfCard& p) {
            const Layer& L = k.L[b];
            const PfCard::Plan& x = p.pl;
            CU(cudaStreamWaitEvent(k.s, p.eG[n.l], 0));
            PfRouteP q{};
            for (int g = 0; g < NG; g++) q.y[g] = p.ry[g] + (u64)n.t0 * RTR[g], q.ys[g] = RTR[g], q.z[g] = p.rz[g] + (u64)n.t0 * LATR;
            q.zs = LATR, q.l8s = LAT, q.is = TOPK, q.ss = 1;
            q.bias = L.bias, q.kmin = k.kmin, q.kscale = k.kscale, q.lat = (bf16*)p.lat8e, q.ids = x.ids, q.ew = x.ew, q.lat8 = p.lat8e, q.ls = x.ls, q.T = T;
            e.promo_of(q, L);
            k_pf_route<<<grid(T, 8), 256, 0, k.s>>>(q);
            k_pf_plan<<<1, 1024, 0, k.s>>>(x.ids, x.ew, N, x.row, nullptr, x.inv, x.ul, x.nu, unit(T), x.ls, x.fu, from_host(r, b) M5_PROMO_HITS(r, L));
            ok();
            mark(r, 0, "route");
            lane_record(r, k, T, x.ids, x.ew, x.inv, x.ls, p.lat8e);
        });
        early_at = {b, T};
    }
    void route_in(const PfLane& n, int b) {              // router rows and latents of all cards; solo: on cx, beside the mixer that is issued next
        const int l = n.l, T = n.T;
        cards([&](int r, Card& k, PfCard& p) {
            PfG q = mk(k.L[b].rd, p.xs + (u64)n.t0 * H, H, T, p.ry[r] + (u64)n.t0 * RTR[r], RTR[r]);
            q.y2 = p.rz[r] + (u64)n.t0 * LATR, q.nr = RTR[r];
            const cudaStream_t st = solo ? p.cx[0] : k.s;
            gemm<BR, P_RD>(k, q, st);
            CU(cudaEventRecord(p.eR[l], st));
            mark(r, solo ? NLN + 3 : 0, "router, down");
        });
        cards([&](int r, Card&, PfCard& p) {
            const cudaStream_t st = solo ? p.cx[0] : p.cs[l];
            for (int i = 1; i < NG; i++) {
                const int g = (r + i) % NG;
                CU(cudaStreamWaitEvent(st, c[g].eR[l], 0));
                pull(st, p.ry[g] + (u64)n.t0 * RTR[g], r, c[g].ry[g] + (u64)n.t0 * RTR[g], g, (u64)T * RTR[g] * 4, c[g].eR[l], l, true);
                pull(st, p.rz[g] + (u64)n.t0 * LATR, r, c[g].rz[g] + (u64)n.t0 * LATR, g, (u64)T * LATR * 2, c[g].eR[l], l, true);
            }
            CU(cudaEventRecord(p.eG[l], st));
            mark(r, solo ? NLN + 3 : 1 + l, "router in");
        });
    }
    void gdp(const PfLane& n, int b, int r, Card& k, PfCard& p) {   // the GEMMs over the lane, the recurrence per conversation
        const Layer& L = k.L[b];
        const int T = n.T;
        int most = 0;
        for (auto& g : n.sg) most = std::max(most, pf_groups(g.pos, g.T));
        const bf16* x = p.xm + (u64)n.t0 * H;
        PfCut a = cut(r);
        float *Y = a.get<float>((u64)T * YS), *o = a.get<float>((u64)T * GOR);
        bf16* xo = own_wo(b) ? (bf16*)(p.pk + (u64)n.t0 * LK16) : a.get<bf16>((u64)T * GOR);   // where partials travel from
        unsigned* z = a.get<unsigned>((u64)most * GHC * PSW);
        const char* x8 = xm8(p, n, 0);
        const PfG g = mk(L.gdp, x, H, T, Y, YS);
        if (mix8(b)) dense8(k, g, x8); else if (e.cfg.gdp8) gemm<I8, P_RAW>(k, g); else gemm<BF, P_RAW>(k, g);
        mark(r, 0, "GDP q k v gate");
        CU(cudaStreamWaitEvent(k.s, p.eB[n.l], 0));
        mark(r, 0, "idle: decay beta");
        smem(r, (const void*)k_pf_prep, PF_PREP_SMEM);
        for (const PfSeg& s : n.sg) {                    // decay and beta rows of the lane lie at the stride of their GEMM (Layer::db.rows)
            const int o0 = s.t0 - n.t0, nc = pf_groups(s.pos, s.T);
            PfGdpP q{};
            q.y = Y + (u64)o0 * YS, q.db = p.db + (u64)n.t0 * DBR + (u64)o0 * L.db.rows, q.cw = L.cw, q.hist = e.ring(k, L, s.row), q.ea = L.ea, q.dt = L.dt, q.S = e.gdp_state(k, L, s.row), q.o = o + (u64)o0 * GOR, q.T = s.T, q.pos = s.pos;
            q.z = z;
            static std::atomic<u64> prep_tag{0};         // number of the launch, for the kernel's ticket counter
            k_pf_prep<<<std::min(sms(r), GHC * nc), PREP_T, PF_PREP_SMEM, k.s>>>(q, ++prep_tag);
            ok();
            mark(r, 0, "GDP prep");
            constexpr int VS = 16;
            k_pf_scan<VS><<<GHC * 64 / VS, 320, 0, k.s>>>(q);
            ok();
            mark(r, 0, "GDP scan");
            k_pf_hist<<<grid(3 * NCONV, 256), 256, 0, k.s>>>(q.y, s.T, s.pos, (float*)q.hist);
            ok();
        }
        if (!output(n, b)) return;
        for (const PfSeg& s : n.sg) {
            const int o0 = s.t0 - n.t0;
            k_pf_gate<<<s.T, GHC / 2 * 32, 0, k.s>>>(o + (u64)o0 * GOR, Y + (u64)o0 * YS, L.onw, s.T, xo + (u64)o0 * GOR, &k.ctl->bad[s.row], bad_at(b, 1));
        }
        ok();
        if (own_wo(b)) { mark(r, 0, "gate"); return; }   // the rest: coll()
        const PfG w = mk(L.wo, xo, GOR, T, sums(p, n), H);
        if (e.cfg.gdp8) finish<I8, false>(r, k, w, n.t0); else finish<BF, false>(r, k, w, n.t0);
        mark(r, 0, "gate, wo");
    }
    // Index queries and keys, scores and selection (every card for its third of the tokens), their exchange beside the q, k, v projections, attention
    // Split cache: a card gets the peers' index rows of the history before the chunk (PfCard::rows), and its own K/V rows if they lie in host memory, layer by layer, while the blocks before the layer
    // run. The rows of the chunk itself every card computes anyway and writes to both places, so the lanes of a chunk share one fetch. From position max(gs, 2 KSEL) on a card attends over its own K/V
    // rows only (attention_history.cuh); conversations before that (`masked`) also need the peers' ones.
    // Every conversation of the chunk has a piece of PfCard::rows (kvo), so their rows come in one fetch. Of the K/V rows there is room for KWIN positions in all, of the index rows for the whole
    // context. A conversation that ends above KWIN is alone in its chunk (wide), and its rows lie over the peers' places too, which nobody needs then.
    struct { int b = -1, id = 0; } have;                 // the layer and chunk whose rows are in PfCard::rows
    std::vector<PfSeg> cur;                              // the conversations of the chunk at work
    std::vector<std::array<u64, NG>> kvo;                // where their pieces start in PfCard::rows, rows of a card, by turn; the same for K/V and index rows
    int cend = 0, cid = 0;                               // the last position of the chunk; its number
    static bool wide(int end) { return end > KWIN; }
    int ring(int t) const { return kv_ring(e.km, t, std::min(e.cfg.ctx, KWIN)); }   // K/V rows of the card with turn t that there is room for
    int room() const { return std::min(e.cfg.ctx, KWIN); }   // positions that the conversations of a chunk can have together (also with M5_KV=copy: setup() and run_chunk check the ring and KWIN in both modes, review 7 M1)
    // the conversations of the next chunk: their rows from t0 on, in order; at most one if it ends above room()
    void setup(const std::vector<PfSeg>& sg) {
        MCHECK(!sg.empty() && sg[0].t0 == 0, "a chunk without rows");
        if (flex && e.link.p2p && first != !!(xmode & 16)) { first ^= 1; for (PfCard& p : c) for (int l = 0; l < NLN; l++) std::swap(p.cs[l], p.other[l]), std::swap(p.cx[l], p.other[NLN + l]); }   // (test: the streams are idle)
        cur = sg, cid++, cend = 0, ix.left = 0, solo = false, byown = owns && xmode & 4, ownf = byown && e.own & OWN_FFN && xmode & 512, ownw = byown && e.own & OWN_WO && xmode & 1024, ownd = byown && e.own & OWN_DENSE && xmode & 2048, lanewise = e.link.p2p && xmode & 64, latepk = e.link.p2p && xmode & 128, held.clear(), planned.b = -1, kvo.clear();
        for (PfCard& p : c) p.am.n = 0, p.am.b = -1;
        if (kept[0] || kept[NG - 1]) cards([&](int r, Card& k, PfCard&) { if (kept[r]) CU(cudaMemsetAsync(kept[r], 255, nmoe() * sizeof(KeepL), k.s)); });   // the chunk writes over the places of moe_keep.cuh
        std::array<u64, NG> at{};
        for (size_t i = 0; i < sg.size(); i++) {
            const PfSeg& s = sg[i];
            MCHECK(s.T > 0 && s.pos >= 0 && (!i || s.t0 == sg[i - 1].t0 + sg[i - 1].T) && s.t0 + s.T <= chunk, "conversation %d: %d rows from %d at position %d", s.row, s.T, s.t0, s.pos);
            kvo.push_back(at), cend = std::max(cend, s.pos + s.T);
            for (int t = 0; t < NG; t++) at[t] += (e.km.held(e.km.even ? 0 : t, s.pos + s.T) + 63) / 32 * 32;   // whole tiles, a spare one
        }
        for (int t = 0; t < NG; t++) MCHECK(sg.size() == 1 || at[t] <= (u64)ring(t), "%zu conversations of %d positions do not fit together", sg.size(), cend);
    }
    bool masked(int i) const { return cur[i].pos < std::max(gs, 2 * KSEL); }   // has conversation i of the chunk tokens that attend under masks, over the rows of all cards?
    PfPieces pieces(int r, int b, int i) const {         // where the rows of conversation i of the chunk lie. PfCard::rows: the peers' index rows, this card's K/V rows, the peers'
        const Card& k = e.c[r];
        PfPieces q{};
        char* at = c[r].rows;
        q.pg = k.pages(), q.seq = cur[i].row, q.own = k.split ? k.turn : 0, q.inv = k.L[b].kc.map;
        if (!k.split) { q.kv[0] = k.L[b].kv, q.ik[0] = k.L[b].ik; return q; }
        for (int g = 0; g < NG; g++) if (const int t = kv_turn(g); g != r) q.ik[t] = at + kvo[i][t] * k.ixb(), at += kv_ring(e.km, t, e.cfg.ctx) * k.ixb();
        q.kv[q.own] = k.L[b].kv, q.ik[q.own] = k.L[b].ik;
        if (k.ram) q.ko = at + kvo[i][q.own] * k.kvb(), at += ring(q.own) * k.kvb();
        for (int g = 0; g < NG; g++) if (const int t = kv_turn(g); g != r) q.kv[t] = masked(i) ? at + kvo[i][t] * k.kvb() : nullptr, at += ring(t) * k.kvb();
        return q;
    }
    PfHistRows hist(int r, int b, int i) const {         // this card's rows, for the lists of selected rows
        const PfPieces p = pieces(r, b, i);
        MCHECK(!p.ko || (p.ko - c[r].rows) % 16 == 0, "K/V rows of the history start at byte %lld", (long long)(p.ko - c[r].rows));
        return {p.ko ? c[r].rows : nullptr, p.kv[p.own], p.ko ? (unsigned)((p.ko - c[r].rows) / 16) : 0u, p.own, p.seq, p.pg};
    }
    void rows_done() { cards([&](int, Card& k, PfCard& p) { CU(cudaEventRecord(p.eC, k.s)); }); }
    void after_rows(int r, cudaStream_t s = nullptr) {     // on a stream of the fetch (0: cf): what the cards were asked for before rows_done() is over
        if (!s) s = c[r].cf;
        CU(cudaStreamWaitEvent(s, c[r].eC, 0));         // the layer before has read its rows
        for (int i = 1; i < NG; i++) CU(cudaStreamWaitEvent(s, c[(r + i) % NG].eC, 0));   // the chunk before has written these
    }
    // The K/V rows a .. z - 1 of conversation i that this card holds, written by its compute stream into the copy in VRAM (k_pf_kv), to host memory, behind the kernel (eN). eE: they are there. The
    // compute stream waits for it before the next layer's rows go into the copy, which the layers share. That covers the readers: `cf` does its own card's copies one after the other, and the peers, which read
    // them for masks in a later chunk, wait for an eC behind that wait. After a prompt call nothing is on its way: sync() ends every stream, also after an error
    void kv_out(int r, int b, int i, int a, int z) {
        const Card& k = e.c[r];
        const char* from = pieces(r, b, i).ko;
        const std::vector<int>& pg = e.pages[cur[i].row];
        const int pr = k.pr(), end = e.km.held(k.turn, z);
        const u64 rb = k.kvb();
        for (int x = e.km.held(k.turn, a), y; x < end; x = y) {
            y = std::min(end, (x / pr + 1) * pr);
            CU(cudaMemcpyAsync(k.L[b].kv + pg[x / pr] * k.kpb + x % pr * rb, from + x * rb, (y - x) * rb, cudaMemcpyDefault, c[r].cf));
        }
    }
    void kv_rows(int r, int b, int i, int a, int z) {      // K/V rows of conversation i of the positions a .. z - 1 (a: the start of a page): this card's own from host memory, for masks the peers'
        const PfPieces q = pieces(r, b, i);
        for (int j = q.ko ? 0 : 1; j < (masked(i) ? NG : 1); j++) {
            const int g = (r + j) % NG, t = kv_turn(g), from = e.km.held(t, a), to = e.km.held(t, z);
            const Card& o = e.c[g];
            if (a < z && from < to) pull(c[r].cf, (j ? q.kv[t] : q.ko) + from * o.kvb(), r, o.L[b].kv, g, cur[i].row, from, to, o.kvb(), false, c[g].eC);
        }
    }
    void kv_in(int r, int b, int i) {                      // all before the chunk
        PfCard& p = c[r];
        kv_rows(r, b, i, 0, cur[i].pos);
        CU(cudaEventRecord(p.eV, p.cf));
        mark(r, NLN + 1, "K V rows in");
    }
    // With P2P the index rows of a layer come in pieces, one behind every collective before that layer. A card sends its peer copies one after the other, whatever their streams: in one go
    // (11 MB from each peer at 200K tokens) they held back the small exchanges behind them, 28 times 0.4 ms in a chunk of 604 tokens. Behind a collective all cards compute.
    // Order: the pieces of a layer follow each other on `ci`; the first waits as every fetch does (after_rows: the layer before has read the place, the peers' rows are written), eI stands behind the
    // last one, and mqa() issues what is left before it waits for eI. A piece waits only for a collective issued before it, so no wait can close a circle, also if the driver keeps the order of issue.
    // The K/V rows go along on `cf`, the same pages, eV behind the last ones: at 294K tokens 1.2 GB a chunk, which took half of the link while the exchanges ran (604 tokens 94 ms, without these copies 76).
    struct { int b = -1, page = 0, left = 0; size_t seq = 0; bool kv = false; } ix;   // the layer, the next page and its conversation, pages to come; kv: with the K/V rows
    std::vector<int> slots;                              // weights of the collectives to come before the layer's own read, the next one last; set by fetch_next()
    // Only with byown or solo (P2P): between the longer exchanges of two lanes without byown the pieces cost more than they gave (8,014 tokens 455 -> 463 ms)
    bool index_start(int b) {                            // false: not in pieces
        MCHECK(!ix.left, "index rows of layer %d are still to come", ix.b);
        if (!e.link.p2p || !(xmode & 1) || !(byown || solo) || cend <= e.cfg.topk) return false;
        ix = {b, 0, 0, 0, (xmode & 32) != 0};
        for (auto& g : cur) ix.left += (g.pos + KVPG - 1) / KVPG;
        cards([&](int r, Card&, PfCard& p) {
            after_rows(r, p.ci);
            if (ix.kv) after_rows(r);
            if (!ix.left) CU(cudaEventRecord(p.eI, p.ci));
            if (!ix.left && ix.kv) CU(cudaEventRecord(p.eV, p.cf));
        });
        if (slots.empty()) index_next(-1);
        return true;
    }
    void index_next(int l) {                             // the next piece, behind the collective of lane l issued last (-1: all that is left, now)
        if (!ix.left) return;
        const int sum = std::accumulate(slots.begin(), slots.end(), 0), w = slots.empty() ? 0 : slots.back();
        if (!slots.empty()) slots.pop_back();
        const int n = l < 0 || sum <= w ? ix.left : (ix.left * w + sum - 1) / sum;
        if (!n) return;
        cards([&](int, Card&, PfCard& p) {
            for (int g = 0; g < NG && l >= 0; g++) CU(cudaStreamWaitEvent(p.ci, c[g].eD[l], 0));
            for (int g = 0; g < NG && l >= 0 && ix.kv; g++) CU(cudaStreamWaitEvent(p.cf, c[g].eD[l], 0));
        });
        ix.left -= n;
        for (int k = n; k;) {
            const PfSeg& s = cur[ix.seq];
            const int a = ix.page, z = std::min(a + k, (s.pos + KVPG - 1) / KVPG);
            cards([&](int r, Card&, PfCard& p) {
                const PfPieces q = pieces(r, ix.b, (int)ix.seq);
                for (int j = 1; j < NG; j++) {
                    const int g = (r + j) % NG, t = kv_turn(g), from = a * e.c[g].pr(), to = std::min(z * e.c[g].pr(), (e.km.held(t, s.pos) + 3) & ~3);   // whole tiles of 4: the scales of a tile lie behind its rows
                    if (from < to) pull(p.ci, q.ik[t] + from * e.c[g].ixb(), r, e.c[g].L[ix.b].ik, g, s.row, from, to, e.c[g].ixb(), true);
                }
                if (ix.kv) kv_rows(r, ix.b, (int)ix.seq, a * KVPG, std::min(z * KVPG, s.pos));
            });
            k -= z - a, ix.page = z;
            if (z == (s.pos + KVPG - 1) / KVPG) ix.page = 0, ix.seq++;
        }
        cards([&](int r, Card&, PfCard& p) {
            if (!ix.left) CU(cudaEventRecord(p.eI, p.ci));
            mark(r, NLN + 2, "index rows in");
            if (ix.kv && !ix.left) CU(cudaEventRecord(p.eV, p.cf));
            if (ix.kv) mark(r, NLN + 1, "K V rows in");
        });
    }
    // In blocks with experts and with two lanes the pieces go only behind the mixers, where the experts run beside them: behind an FFN they were in the way of the partials that the next mixer waits for
    // (5,004 tokens behind 202K 291 -> 287 ms). A chunk of one lane needs every place: with the mixers' alone 604 tokens took 1.2 ms more, with the FFNs' alone 3
    std::vector<int> slots_to(int c0, int b, int nl) const {   // of the collectives between fetch_next() behind the mixers of block c0 (-1: before the chunk's first collective) and those that bring the read of block b
        std::vector<int> v;
        if (c0 < 0) v.insert(v.end(), nl, 1);
        for (int x = std::max(c0, 0); x < b; x++) {
            v.insert(v.end(), x == c0 ? 1 : nl, 1);
            if (e.blocks[x].ffn) v.insert(v.end(), nl, nl == 1 || e.blocks[x].ffn != 'E' || !(xmode & 256));
        }
        v.resize(std::max(0, (int)v.size() - nl));
        if (std::accumulate(v.begin(), v.end(), 0) == 0) std::fill(v.begin(), v.end(), 1);
        std::reverse(v.begin(), v.end());
        return v;
    }
    void fetch(int b) {                                    // the history's rows before the chunk, on their own stream
        have.b = b, have.id = cid;
        rows_done();
        const bool ixpace = index_start(b);
        cards([&](int r, Card&, PfCard& p) {
            if (ixpace && ix.kv) return;
            after_rows(r);
            mark(r, NLN + 1, "idle: layer before");
            if (cend > e.cfg.topk && !ixpace) {              // the index first: it is needed first
                for (size_t i = 0; i < cur.size(); i++) {
                    const PfPieces q = pieces(r, b, (int)i);
                    for (int j = 1; j < NG; j++) {
                        const int g = (r + j) % NG, t = kv_turn(g);
                        pull(p.cf, q.ik[t], r, e.c[g].L[b].ik, g, cur[i].row, 0, (e.km.held(t, cur[i].pos) + 3) & ~3, e.c[g].ixb(), true, c[g].eC);   // whole tiles of 4: the scales of a tile lie behind its rows
                    }
                }
                CU(cudaEventRecord(p.eI, p.cf));
                mark(r, NLN + 1, "index rows in");
            }
            for (size_t i = 0; i < cur.size(); i++) kv_in(r, b, (int)i);
        });
    }
    void fetch_next(int b, int nl) {                       // of the first attention layer from block b on; nl: lanes of the chunk
        const int c0 = b - 1;
        while (b < (int)e.blocks.size() && !e.blocks[b].mqa) b++;
        if (e.cfg.kv_split && b < (int)e.blocks.size()) slots = slots_to(c0, b, nl), fetch(b);
    }
    static void put(Card& k, const PfKvP& p, const PfPieces& s, int T) {
        if (k.split) split_pick(k, [&](auto raw, auto spl) { k_pf_kv<decltype(raw)::value, decltype(spl)::value><<<T, 160, 0, k.s>>>(p, s); });
        else if (k.raw) k_pf_kv<true><<<T, 160, 0, k.s>>>(p, s); else k_pf_kv<false><<<T, 160, 0, k.s>>>(p, s);
        ok();
    }
    static void expand(Card& k, int n0, int n, __half* K, __half* V, __half* I, int part, const PfPieces& s, int step = 1) {
        const unsigned g = std::min(grid((u64)(n - n0 + 31), 32), (unsigned)k.spread(KVXB));   // 8 warps of 4 rows
        if (k.split) split_pick(k, [&](auto raw, auto spl) { k_pf_kvx<decltype(raw)::value, decltype(spl)::value><<<g, 256, 0, k.s>>>(n0, n, K, V, I, part, s, step); });
        else if (k.raw) k_pf_kvx<true><<<g, 256, 0, k.s>>>(n0, n, K, V, I, part, s, step); else k_pf_kvx<false><<<g, 256, 0, k.s>>>(n0, n, K, V, I, part, s, step);
        ok();
    }
    static void lists(Card& k, const PfListP& p) {
        const unsigned g = grid(p.T + p.odd, PG);
        auto go = [&](auto raw, auto spl) {
            constexpr bool W = decltype(raw)::value;
            constexpr int P = decltype(spl)::value;
            if (p.mask) k_pf_lists<W, P><<<g, 256, 0, k.s>>>(p); else k_pf_merge<W, P><<<g, 256, 0, k.s>>>(p);
        };
        using none = std::integral_constant<int, 0>;
        if (k.split) split_pick(k, go); else if (k.raw) go(std::true_type{}, none{}); else go(std::false_type{}, none{});
        ok();
    }
    template <bool RAW, int R, int J, int TEAM = 1> void attend_as(int r, Card& k, const PfAttnH& p) {
        constexpr int sm = HcSm<RAW, R, J, TEAM>::WB * J;
        smem(r, (const void*)k_pf_attn_hl<RAW, R, J, TEAM>, sm);
        k_pf_attn_hl<RAW, R, J, TEAM><<<sms(r), J * TEAM * 32, sm, k.s>>>(p);
        ok();
    }
    // Few jobs with their lists of rows in shared memory (attention_history_list.cuh): as few at once in a block as give every job a place, for then its ring is deeper, and up to two of them have two warps
    // each. Same bits as k_pf_attn_h, in any chunk. More than four an SM (bf16: two): no, there the bytes are the bound (level from 512 tokens on: bench/results/mistral5/law_prompts_runs.md L2, E1).
    // Three cards only (G): on two and four it was neither run nor measured, so it is not in their libraries and the switch does nothing
    template <int G> bool attend_few(int r, Card& k, const PfAttnH& p) {
        if constexpr (G == 3) {
            const int n = grid(p.jobs, sms(r));
            if (!(xmode & PFX_LISTS) || n > (k.raw ? 2 : 4)) return false;
            if (k.raw) { if (n <= 1) attend_as<true, 11, 1, 2>(r, k, p); else attend_as<true, 5, 2, 2>(r, k, p); }
            else if (n <= 1) attend_as<false, 23, 1, 2>(r, k, p);
            else if (n <= 2) attend_as<false, 11, 2, 2>(r, k, p);
            else attend_as<false, 5, 4>(r, k, p);
            return true;
        }
        return false;
    }
    void attend(int r, Card& k, const PfAttnH& p) {
        if (attend_few<NG>(r, k, p)) return;
        constexpr int f = HSm<false>::W * HSm<false>::WB, w = HSm<true>::W * HSm<true>::WB;
        smem(r, k.raw ? (const void*)k_pf_attn_h<true> : (const void*)k_pf_attn_h<false>, k.raw ? w : f);
        if (k.raw) k_pf_attn_h<true><<<sms(r), HSm<true>::W * 32, w, k.s>>>(p); else k_pf_attn_h<false><<<sms(r), HSm<false>::W * 32, f, k.s>>>(p);
        ok();
    }
    template <int OUT> static void scores(Card& k, const PfScoreP& p, int end) { k_pf_score<OUT><<<dim3(grid(p.T, 64), grid(end - p.r0, 1024)), 128, 0, k.s>>>(p); ok(); }   // of the rows from p.r0 to end
    // A conversation of a lane: what its selection is like, the same on every card; fr, to: its tokens that card g selects; so: where they start in PfCard::so on card g
    struct PfSel { int o, N, cp, words, first, tg, mr, ng, lc; bool sel, cut3, pack, gath, parts; u64 sb; int fr[NG], to[NG]; u64 so[NG]; };
    struct PfMqa { PfCut a; float *Y, *yi; bf16 *xi, *xo; __half* q; char *ps, *rv[NG]; std::vector<unsigned*> mask; std::vector<char*> in; };   // q, ps: queries of all heads, partial sums for them; rv: the peers' for this card's
    // A card's order of work in the attention over its own rows: ranges of tokens (n: lo, hi), pairs before each (g), and the pairs at which its pieces end
    struct PfWork { int n = 0, lo[NG], hi[NG], g[NG + 1] = {}, pieces = 1, end[NPIECE]; };
    // Without anything to compute a card would wait for the peers' selections, and then for the partial sums of all tokens. So in a long lane it starts with the tokens that it selected itself, and the sums
    // travel piece by piece. A piece is whole rounds of the kernel's workers: 656 pairs x halves of the heads take as long as 100 (0.27 ms at 200K).
    PfWork work(int r, const PfSel& s, int T, int pos) {
        PfWork w;
        for (int j = 0; j < (s.parts ? NG : 1); j++) {
            const int g = (r + j) % NG, a = s.parts ? s.fr[g] : s.tg, z = s.parts ? s.to[g] : T;
            if (a < z) w.lo[w.n] = a, w.hi[w.n] = z, w.g[w.n + 1] = w.g[w.n] + (z - a + (pos + a) % PG + PG - 1) / PG, w.n++;
        }
        const int all = w.g[w.n], round = std::max(1, (int)(sms(r) * (e.c[r].raw ? HSm<true>::W : HSm<false>::W) / grid(NHA, 8)));
        w.end[0] = all;
        if (const int a = s.parts && s.fr[r] < s.to[r] ? w.g[1] / round * round : 0; a && a < all) {
            const int b = a + (all - a) / round / 2 * round;
            w.end[0] = a, w.pieces = b > a ? 3 : 2, w.end[1] = b > a ? b : all, w.end[2] = all;
        }
        return w;
    }
    template <class F> static void spans(const PfWork& w, int k, int pos, F&& f) {   // the tokens [a, z) of piece k, range by range; g: the pair in which a lies
        const int g0 = k ? w.end[k - 1] : 0, g1 = w.end[k];
        for (int i = 0; i < w.n; i++) {
            const int from = std::max(g0, w.g[i]), to = std::min(g1, w.g[i + 1]), o = w.lo[i] - (pos + w.lo[i]) % PG;   // o: where the range's first pair starts
            if (from < to) f(std::max(w.lo[i], o + (from - w.g[i]) * PG), std::min(w.hi[i], o + (to - w.g[i]) * PG), from);
        }
    }
    // the packed selections of this card's tokens of a conversation, out of a long history (attention_select.cuh); y, db: its rows from the conversation's first token of the lane on
    void select(int r, Card& k, PfCard& p, PfCut z, const PfSel& s, const PfSeg& g, const float* y, const float* db, const PfPieces& ix, char* out) {
        const int m = s.to[r] - s.fr[r], pos = g.pos + s.fr[r], end = pos + m, fq = e.cfg.fp8_act;
        if (!m) return;
        const int runs = g.pos >> 4, most = std::clamp(runs / 25, SF_RUNS, SF_RUNMAX), step = (runs + most - 1) / most, ns = runs / step * 16, nc = 1 + (m + 15) / 16 * 4;   // the sample: rows that every token sees
        const PfCut z0 = z;
        __half* I = z.get<__half>((u64)std::max(std::min(end, SF_IW), ns) * 128);
        PfCand c{z.get<float>(m), z.get<int>(m), z.get<unsigned>(m), z.get<float2>((u64)m * SF_CAP), z.get<int>(m), z.get<int>(nc)};
        PfScoreP q{y + (u64)s.fr[r] * 512, db + (u64)s.fr[r] * 132, I, c.c, m, pos, fq, ns, 0, 0, c};   // the sample's scores lie where the lists come to lie
        static_assert(SF_RUNMAX * 16 * sizeof(bf16) <= SF_CAP * sizeof(float2));
        expand(k, 0, ns, nullptr, nullptr, I, 1, ix, step);
        scores<1>(k, q, ns);
        const bool fewer = !getenv("M5_SEL_OWN") || atoi(getenv("M5_SEL_OWN"));   // 0: prompts: the cutoff of a token's list does not count the rows of its own lane, as in 2.7.1 (1: it does; the same selections)
        const float eighth = fewer ? .125f : 0.f, part = (float)ns / g.pos;
        k_pf_cut<<<m, 256, 0, k.s>>>((const bf16*)c.c, ns, ((pos > 400000 ? SF_AIM + 600 : SF_AIM) - eighth * s.fr[r]) * part, eighth * part, nc, c);
        ok();
        mark(r, 0, "MQA cutoffs");
        q.cap = s.cp;
        for (int w = 0; w < end; w += SF_IW) {
            const int to = std::min(end, w + SF_IW);
            expand(k, w, to, nullptr, nullptr, I, 1, ix);
            q.i0 = q.r0 = w, scores<2>(k, q, to);
        }
        mark(r, 0, "MQA scores");
        smem(r, (const void*)k_pf_pick, sizeof(SfSm));
        k_pf_pick<<<m, 256, sizeof(SfSm), k.s>>>(c, e.cfg.topk, out);
        q.sc = z.get<float>((u64)16 * s.cp);
        const PfRestP u{q, ix, e.cfg.topk, s.words, z.get<unsigned>((u64)16 * s.words), out};
        auto rest = [&](auto raw, auto spl) { k_pf_rest<decltype(raw)::value, decltype(spl)::value><<<sms(r), 256, 0, k.s>>>(u); };
        using none = std::integral_constant<int, 0>;
        if (k.split) split_pick(k, rest); else if (k.raw) rest(std::true_type{}, none{}); else rest(std::false_type{}, none{});
        ok();
        mark(r, 0, "MQA select");
        if (share || !look) return;                      // a check reads all scores and the masks
        z = z0;
        I = z.get<__half>((u64)s.cp * 128), q.I = I, q.i0 = q.r0 = 0, q.sc = z.get<float>((u64)m * s.cp);
        unsigned* ms = z.get<unsigned>((u64)m * s.words);
        expand(k, 0, end, nullptr, nullptr, I, 1, ix);
        scores<0>(k, q, end);
        k_pf_selunpack<<<m, 256, 0, k.s>>>(out, 0, s.words, ms);
        ok();
        p.sc = (const float*)q.sc, p.mask = ms;
    }
    void mqa(const PfLane& n, int b) {
        const int l = n.l, T = n.T, fq = e.cfg.fp8_act, ns = (int)n.sg.size();
        const bool sp = e.cfg.kv_split;
        std::vector<PfSel> S(ns);
        u64 at[NG] = {};
        bool xch = false, some = false;                  // some conversation shares its selection over the cards; has tokens that attend in the gathered form
        for (int i = 0; i < ns; i++) {
            const PfSeg& s = n.sg[i];
            PfSel& x = S[i];
            x.o = s.t0 - n.t0, x.N = s.pos + s.T, x.cp = (x.N + 1023) / 1024 * 1024, x.words = x.cp / 32;
            x.first = std::max(0, std::min(s.T, e.cfg.topk - s.pos));   // tokens that see every row
            x.sel = x.first < s.T, x.pack = x.sel && s.pos >= std::max(gs, 2 * KSEL), x.cut3 = x.sel && share && (x.N > SHARE_N || x.pack);   // pack: selections only as lists of rows, found without a score matrix
            x.sb = x.pack ? SPK : x.words * 4;           // bytes of a selection on the link
            x.tg = std::min(s.T, std::max(0, gs - s.pos)), x.ng = (s.T - x.tg + (s.pos + x.tg) % PG + PG - 1) / PG, x.lc = (std::min(x.N, PG * e.cfg.topk) + 31) / 16 * 16;   // tokens from tg on: gathered form
            x.gath = x.tg < s.T && x.sel, x.mr = !x.gath ? x.N : x.tg ? s.pos + x.tg : 0;   // mr: rows that tokens under masks see
            MCHECK((x.N <= KWIN || x.pack) && x.N <= cend, "%d tokens under masks, chunk end %d", x.N, cend);
            for (int g = 0; g < NG; g++) {
                auto part = [&](int h) { return x.first + sel_part(s.T - x.first, s.pos + x.first, h, x.pack ? PG : 1, NG); };   // pack: pairs stay together
                x.fr[g] = x.cut3 ? part(g) : x.first, x.to[g] = x.cut3 ? part(g + 1) : s.T;
                x.so[g] = at[g];
                if (x.cut3) at[g] += (x.to[g] - x.fr[g]) * x.sb;
            }
            xch |= x.cut3, some |= x.gath, x.parts = sp && ns == 1 && x.pack && x.cut3;
        }
        for (int g = 0; g < NG; g++) MCHECK(at[g] <= sob, "own selections of %llu bytes", (unsigned long long)at[g]);
        PfMqa q[NG];
        if (sp && (have.b != b || have.id != cid)) slots.clear(), fetch(b);
        index_next(-1);                                  // nothing is left but after an error in the count of the collectives: the waits for eI below rely on it
        const bool ram = sp && e.cfg.kv_ram;
        // Queries first: they travel to the cards that hold the rows while these select. Queries and partial sums lie in the arena by the heads' owners, [the lane's tokens][the card's heads]; a compute
        // stream waits for the pulls of all cards (eY) before it goes on to use these bytes again
        auto seg_q = [&](int r, int g) { return q[r].q + (sp ? (u64)T * NHQ0[g] * 256 : 0); };   // on card r: queries of the heads of card g; partial sums for them
        auto seg_p = [&](int r, int g) { return q[r].ps + (sp ? (u64)T * NHQ0[g] * PSB : 0); };
        cards([&](int r, Card& k, PfCard& p) {
            const Layer& L = k.L[b];
            const int nh = NHQ[r], ld = nh * 256 + 512;
            PfMqa& y = q[r];
            PfCut a = cut(r);
            y.Y = a.get<float>((u64)T * ld), y.yi = a.get<float>((u64)T * 512), y.xi = a.get<bf16>((u64)T * H), y.xo = a.get<bf16>((u64)T * nh * 256);
            y.q = a.get<__half>((u64)T * std::max(H, NHA * 256));
            bf16* xq = (bf16*)y.q;                       // free when the queries are written
            k_pf_mqa_in<<<T, 384, 0, k.s>>>(p.xm + (u64)n.t0 * H, L.qw, L.qb, fq, xq, y.xi);
            ok();
            gemm<F8, P_RAW>(k, mk(L.gdp, xq, H, T, y.Y, ld));
            if (ram) CU(cudaStreamWaitEvent(k.s, p.eE, 0));   // the rows of the layer before have left the copy
            for (int i = 0; i < ns; i++) put(k, PfKvP{y.Y + (u64)S[i].o * ld, nullptr, L.kw, L.kb, nh, ld, n.sg[i].pos, 2}, pieces(r, b, seg(n, i)), n.sg[i].T);
            if (some) k_pf_qpack<<<T, nh * 32, 0, k.s>>>(y.Y, ld, nh, seg_q(r, r));
            ok();
            if (some) CU(cudaEventRecord(p.eU[l], k.s));
            mark(r, 0, "MQA q k v");
            y.a = a;
            if (!ram) return;
            CU(cudaEventRecord(p.eN[l], k.s));
            CU(cudaStreamWaitEvent(p.cf, p.eN[l], 0));
            for (int i = 0; i < ns; i++) kv_out(r, b, seg(n, i), n.sg[i].pos, n.sg[i].pos + n.sg[i].T);
            CU(cudaEventRecord(p.eE, p.cf));
            mark(r, NLN + 1, "K V rows out");
        });
        if (some && sp) cards([&](int r, Card&, PfCard& p) {
            CU(cudaStreamWaitEvent(p.cs[l], p.eU[l], 0));   // these bytes of its arena had other uses before
            for (int j = 1; j < NG; j++) {
                const int g = (r + j) % NG;
                CU(cudaStreamWaitEvent(p.cs[l], c[g].eU[l], 0));
                pull(p.cs[l], seg_q(r, g), r, seg_q(g, g), g, (u64)T * NHQ[g] * 512, c[g].eU[l], l, true);
            }
            CU(cudaEventRecord(p.eW[l], p.cs[l]));
            mark(r, 1 + l, "queries in");
        });
        cards([&](int r, Card& k, PfCard& p) {
            const Layer& L = k.L[b];
            const int nh = NHQ[r], ld = nh * 256 + 512;
            PfMqa& y = q[r];
            PfCut a = y.a;
            float *Y = y.Y, *db = p.db + (u64)n.t0 * DBR, *yi = y.yi;
            CU(cudaStreamWaitEvent(k.s, p.eB[l], 0));
            mark(r, 0, "idle: index key");
            bool in = false;                             // a conversation goes on inside a tile of 4 index rows: the peers' tile has to be here before the chunk's rows go into it
            for (auto& g : cur) in |= g.pos & 3;
            if (sp && in) { CU(cudaStreamWaitEvent(k.s, p.eI, 0)); mark(r, 0, "idle: index rows"); }
            for (int i = 0; i < ns; i++) {
                const PfSel& s = S[i];
                put(k, PfKvP{Y + (u64)s.o * ld, db + (u64)s.o * DBR, L.kw, L.kb, nh, ld, n.sg[i].pos, 1}, pieces(r, b, seg(n, i)), n.sg[i].T);
                y.mask.push_back(s.pack ? nullptr : a.get<unsigned>((u64)n.sg[i].T * s.words)), y.in.push_back(s.pack ? a.get<char>((u64)n.sg[i].T * SPK) : nullptr);
            }
            const PfCut keep = a;                        // what follows in the arena is free again after the selection, conversation by conversation
            bool any = false;
            for (auto& s : S) any |= s.sel;
            if (any) gemm<F8, P_RAW>(k, mk(L.iq, y.xi, H, T, yi, 512));
            mark(r, 0, "MQA index rows, queries");
            if (sp && any) { CU(cudaStreamWaitEvent(k.s, p.eI, 0)); mark(r, 0, "idle: index rows"); }
            for (int i = 0; i < ns; i++) {
                const PfSel& s = S[i];
                const PfSeg& g = n.sg[i];
                PfCut z = keep;
                p.sc = nullptr, p.mask = y.mask[i];
                const PfPieces ix = pieces(r, b, seg(n, i));
                if (s.pack) select(r, k, p, z, s, g, yi + (u64)s.o * 512, db + (u64)s.o * 132, ix, s.cut3 ? p.so[l] + s.so[r] : y.in[i] + (u64)s.fr[r] * SPK);
                else if (s.sel) {
                    __half* I = z.get<__half>((u64)s.cp * 128);
                    expand(k, 0, s.N, nullptr, nullptr, I, 1, ix);
                    mark(r, 0, "MQA index");
                    const int sr = score_rows(s.cp);
                    float* sc = z.get<float>((u64)sr * s.cp);
                    for (int t = s.fr[r], m; t < s.to[r]; t += m) {
                        m = std::min(sr, s.to[r] - t);
                        scores<0>(k, PfScoreP{yi + (u64)(s.o + t) * 512, db + (u64)(s.o + t) * 132, I, sc, m, g.pos + t, fq, s.cp, 0, 0, {}}, g.pos + t + m);
                        mark(r, 0, "MQA scores");
                        k_pf_select<<<m, 256, 0, k.s>>>(PfSelP{sc, y.mask[i] + (u64)t * s.words, g.pos + t, s.cp, e.cfg.topk, s.words});
                        ok();
                        mark(r, 0, "MQA select");
                    }
                    p.sc = sc;
                }
                if (s.first) k_pf_select<<<s.first, 256, 0, k.s>>>(PfSelP{nullptr, y.mask[i], g.pos, s.cp, e.cfg.topk, s.words});
                ok();
                if (const int m = s.to[r] - s.fr[r]; s.cut3 && m && !s.pack) CU(cudaMemcpyAsync(p.so[l] + s.so[r], y.mask[i] + (u64)s.fr[r] * s.words, m * s.sb, cudaMemcpyDeviceToDevice, k.s));
            }
            CU(cudaEventRecord(p.eH[l], k.s));
            y.a = keep;
        });
        if (!share) return;                              // a check reads the scores and the masks now
        if (xch) cards([&](int r, Card&, PfCard& p) {
            CU(cudaStreamWaitEvent(p.cs[l], p.eH[l], 0));   // its own compute stream may still use these bytes of the arena for the step before
            for (int j = 1; j < NG; j++) {
                const int g = (r + j) % NG;
                CU(cudaStreamWaitEvent(p.cs[l], c[g].eH[l], 0));
                for (int i = 0; i < ns; i++) if (const PfSel& s = S[i]; s.cut3)
                    pull(p.cs[l], s.pack ? q[r].in[i] + s.fr[g] * s.sb : (char*)(q[r].mask[i] + (u64)s.fr[g] * s.words), r, c[g].so[l] + s.so[g], g, (s.to[g] - s.fr[g]) * s.sb, c[g].eH[l], l);
                CU(cudaEventRecord(p.eJ[l][j], p.cs[l]));   // those of card g are here
            }
            mark(r, 1 + l, "selections in");
        });
        // Tokens from s.tg on: every card attends over its own rows for all heads
        if (some) cards([&](int r, Card&, PfCard&) {
            PfMqa& y = q[r];
            y.ps = y.a.get<char>((u64)T * (sp ? NHA : NHQ[r]) * PSB);
            for (int j = 1; j < NG && sp; j++) y.rv[(r + j) % NG] = y.a.get<char>((u64)T * NHQ[r] * PSB);
        });
        PfWork wk[NG];                                   // of a lane in pieces: its only conversation
        cards([&](int r, Card& k, PfCard& p) {
            int sel_in = xch ? 1 : NG;                   // the selections of the cards r .. r + sel_in - 1 are here
            bool q_in = !sp, kv_in = !sp;
            auto have_sel = [&](int j) { if (j >= sel_in) { CU(cudaStreamWaitEvent(k.s, p.eJ[l][j], 0)); mark(r, 0, "idle: selections"); sel_in = j + 1; } };
            auto have_q = [&] { if (!q_in) { CU(cudaStreamWaitEvent(k.s, p.eW[l], 0)); mark(r, 0, "idle: queries"); } q_in = true; };
            auto have_kv = [&](int pos) { if (pos && !kv_in) { CU(cudaStreamWaitEvent(k.s, p.eV, 0)); mark(r, 0, "idle: K V rows"); kv_in = true; } };
            for (int i = 0; i < ns; i++) {
                const PfSel& s = S[i];
                const PfSeg& g = n.sg[i];
                const int nh = NHQ[r], ld = nh * 256 + 512;
                PfCut a = q[r].a;
                __half *K = nullptr, *V = nullptr;
                unsigned *ms = q[r].mask[i], *ad = nullptr;
                unsigned char* tm = nullptr;
                int2* nt = nullptr;
                int* job = nullptr;
                if (const u64 m = (u64)grid(s.mr, 32) * 8192) K = a.get<__half>(m), V = a.get<__half>(m);
                if (look && s.pack) ms = a.get<unsigned>((u64)g.T * s.words);
                if (s.gath) ad = a.get<unsigned>((u64)s.ng * s.lc), tm = a.get<unsigned char>((u64)s.ng * s.lc), nt = a.get<int2>(s.ng), job = a.get<int>(NPIECE);
                const char* own = p.so[l] + s.so[r];
                if (!s.parts) have_sel(NG - 1);
                if (s.mr) have_kv(g.pos), expand(k, 0, s.mr, K, V, nullptr, 2, pieces(r, b, seg(n, i))), mark(r, 0, "MQA K V");
                const PfAttnP at{q[r].Y + (u64)s.o * ld, ld, nh, s.gath ? s.tg : g.T, g.pos, s.words, fq, ms, K, V, q[r].xo + (u64)s.o * nh * 256, &k.ctl->bad[g.row], bad_at(b, 1)};
                smem(r, (const void*)k_pf_attn, 65536);
                if (at.T) k_pf_attn<<<grid((u64)grid(at.T, 16) * nh, 8), 256, 65536, k.s>>>(at), mark(r, 0, "MQA attention");
                ok();
                p.mask = ms;
                if (!s.gath) continue;
                const PfHistRows rows = hist(r, b, seg(n, i));
                const PfWork w = wk[r] = work(r, s, g.T, g.pos);
                PfAttnH u{};
                for (int x = 0, c = sp ? 0 : r, y = 0; x < (sp ? NHA : nh); x++, y++) {   // head x: the y-th of card c
                    if (sp && y == NHQ[c]) c++, y = 0;
                    const u64 t0 = s.o + s.tg;
                    u.q[x] = seg_q(r, c) + (t0 * NHQ[c] + y) * 256, u.qs[x] = NHQ[c] * 256, u.out[x] = seg_p(r, c) + (t0 * NHQ[c] + y) * PSB, u.os[x] = NHQ[c] * PSB, u.nh = x + 1;
                }
                u.T = g.T - s.tg, u.cap = s.lc, u.rows = rows;
                for (int x = 0; x < w.pieces; x++) {
                    int first = 1;                       // the lists of the piece's pairs; the first launch zeroes the counter
                    spans(w, x, g.pos, [&](int t0, int t1, int g0) {
                        if (s.parts) for (int j = 1; j < NG; j++) if (t0 >= s.fr[(r + j) % NG] && t0 < s.to[(r + j) % NG]) have_sel(j);
                        const int odd = (g.pos + t0) % PG;
                        lists(k, PfListP{s.pack ? nullptr : ms + (u64)t0 * s.words, s.words, q[r].in[i], own, s.cut3 ? s.fr[r] : 0, s.cut3 ? s.to[r] : 0, t0, t1 - t0, s.lc, odd, t0 - s.tg - odd, ad + (u64)g0 * s.lc, tm + (u64)g0 * s.lc, nt + g0, first ? job + x : nullptr, rows});
                        first = 0;
                    });
                    mark(r, 0, "MQA lists");
                    have_q(), have_kv(g.pos);
                    const int g0 = x ? w.end[x - 1] : 0;
                    u.jobs = (w.end[x] - g0) * (int)grid(u.nh, 8), u.job = job + x, u.ad = ad + (u64)g0 * s.lc, u.tm = tm + (u64)g0 * s.lc, u.nt = nt + g0;
                    attend(r, k, u);
                    if (s.parts) CU(cudaEventRecord(p.eX[l][x], k.s));
                    mark(r, 0, "MQA attention");
                }
                if (look && s.pack) for (int h = 0; h < NG; h++) if (s.to[h] > s.fr[h]) k_pf_selunpack<<<s.to[h] - s.fr[h], 256, 0, k.s>>>(h == r && s.cut3 ? own : q[r].in[i] + s.fr[h] * s.sb, 0, s.words, ms + (u64)s.fr[h] * s.words);
            }
            if (some && !S[0].parts) CU(cudaEventRecord(p.eX[l][0], k.s));
        });
        if (some && sp) {
            cards([&](int r, Card&, PfCard& p) {
                CU(cudaStreamWaitEvent(p.cs[l], p.eH[l], 0));   // the selection used these bytes of its arena
                for (int x = 0; x < NPIECE; x++) for (int j = 1; j < NG; j++) {
                    const int g = (r + j) % NG;
                    if (S[0].parts ? x >= wk[g].pieces : x > 0) continue;
                    CU(cudaStreamWaitEvent(p.cs[l], c[g].eX[l][x], 0));
                    auto in = [&](int t0, int t1, int) { const u64 o = (u64)t0 * NHQ[r] * PSB; pull(p.cs[l], q[r].rv[g] + o, r, seg_p(g, r) + o, g, (u64)(t1 - t0) * NHQ[r] * PSB, c[g].eX[l][x], l); };
                    if (S[0].parts) spans(wk[g], x, n.sg[0].pos, in); else in(0, T, 0);
                }
                CU(cudaEventRecord(p.eY[l], p.cs[l]));
                mark(r, 1 + l, "partial sums in");
            });
            cards([&](int r, Card& k, PfCard&) { for (int g = 0; g < NG; g++) CU(cudaStreamWaitEvent(k.s, c[g].eY[l], 0)); mark(r, 0, "idle: partial sums"); });
        }
        for (int i = 0; i < ns; i++) if (const PfSel& s = S[i]; s.gath) cards([&](int r, Card& k, PfCard&) {
            PfAttnS u{};
            const int nh = NHQ[r];
            const u64 t0 = s.o + s.tg;
            for (int g = 0; g < NG; g++) if (sp || g == r) u.in[sp ? kv_turn(g) : 0] = (g == r ? seg_p(r, r) : q[r].rv[g]) + t0 * nh * PSB;
            u.np = sp ? NG : 1, u.nh = nh, u.fq = fq, u.out = q[r].xo + t0 * nh * 256, u.bad = &k.ctl->bad[n.sg[i].row], u.where = bad_at(b, 1);
            k_pf_attn_s<<<n.sg[i].T - s.tg, nh * 32, 0, k.s>>>(u);
            ok();
            mark(r, 0, "MQA sums");
        });
        cards([&](int r, Card& k, PfCard& p) {
            finish<F8, false>(r, k, mk(k.L[b].wo, q[r].xo, NHQ[r] * 256, T, sums(p, n), H), n.t0);
            mark(r, 0, "MQA wo");
        });
    }
    static int seg(const PfLane& n, int i) { return n.sg[i].ci; }
    // Experts in host RAM (moe_cold.h). Copies: w1's slices of the experts first .. first + n - 1 of the next block with experts, then w2's, each half in one copy, as they lie side by side; behind `done`,
    // when the block before has read the place. s2() waits for each half in front of the launch that reads it: a late copy makes the card wait, never read something else. No kernel waits for anything.
    // The kernels read the other experts in host RAM where they lie, so a wrong guess costs time only
    void bring(int b) {
        const int nb = (int)e.blocks.size();
        while (b < nb && e.blocks[b].ffn != 'E') b++;
        if (b < nb) cards([&](int r, Card& k, PfCard& p) {
            auto& a = p.am;
            if (!a.n) return;
            CU(cudaStreamWaitEvent(a.s, a.done, 0));
            for (int j = 0; j < 2; j++) {
                const Mat& w = j ? k.L[b].ew2 : k.L[b].ew1;
                CU(cudaMemcpyAsync(a.at + j * a.most * w.bytes(), w.p + a.first * w.bytes(), a.n * w.bytes(), cudaMemcpyDefault, a.s));
                CU(cudaEventRecord(a.in[j], a.s));
                mark(r, SAM, j ? "experts ahead, w2" : "experts ahead, w1");
            }
            a.b = b;
        });
    }
    int brought(int r, int b) const { return c[r].am.b == b ? c[r].am.n : 0; }   // experts of block b that bring() copies
    int from_host(int r, int b) const { return c[r].am.first < NEXP && xmode & PFX_ORDER && cold_on ? c[r].am.first + brought(r, b) : NEXP; }   // the first expert whose units k_pf_plan spreads
    void here(int r, Card& k, int j) { CU(cudaStreamWaitEvent(k.s, c[r].am.in[j], 0)); mark(r, 0, "idle: experts ahead"); }
    bool cold_on = true;                                 // M5_COLD_AHEAD is not 0
    // The place, and what the copies reach: into all cards at once, as in a chunk, the best of three
    void ahead_init() {
        const int want = ahead_want();
        cold_on = want != 0;
        cards([&](int r, Card& k, PfCard& p) {
            auto& a = p.am;
            a.first = e.cold0[r], a.most = xmode & PFX_AHEAD ? ahead_most(NEXP - a.first, want, e.link.p2p) : 0;
            if (!a.most) return;
            CU(cudaStreamCreate(&a.s));
            for (cudaEvent_t* v : {&a.in[0], &a.in[1], &a.done}) CU(cudaEventCreateWithFlags(v, cudaEventDisableTiming));
            const Layer& L = layer0(r);
            if (!a.at) a.at = k.mal<char>(a.most * (L.ew1.bytes() + L.ew2.bytes()));
            int khz = 0;
            CU(cudaDeviceGetAttribute(&khz, cudaDevAttrClockRate, dev_of(r)));
            a.speed = khz > 0 ? sms(r) / 82. * khz / 1695e3 : 1.;
        });
        if (std::none_of(c.begin(), c.end(), [](const PfCard& p) { return p.am.most > 0; })) return;
        cudaEvent_t v[NG][2];
        cards([&](int r, Card&, PfCard&) { for (cudaEvent_t& x : v[r]) CU(cudaEventCreate(&x)); });
        for (int i = 0; i < 3; i++) {
            u64 n[NG] = {};
            cards([&](int r, Card&, PfCard& p) {
                if (!p.am.most) return;
                const Mat& w = layer0(r).ew1;
                n[r] = p.am.most * w.bytes();
                CU(cudaEventRecord(v[r][0], p.am.s));
                const cudaError_t x = cudaMemcpyAsync(p.am.at, w.p + p.am.first * w.bytes(), n[r], cudaMemcpyDefault, p.am.s);
                if (x != cudaSuccess) {                  // a driver whose copy engines do not take these ranges: the kernels read all of them where they lie
                    fprintf(stderr, "mistral5: card %d: no copies of experts in host RAM ahead of their layer: %s\n", r, cudaGetErrorString(x));
                    p.am.most = 0, cudaGetLastError();   // (or the next check of this thread fails)
                    return;
                }
                CU(cudaEventRecord(v[r][1], p.am.s));
            });
            cards([&](int r, Card&, PfCard& p) {
                if (!p.am.most) return;
                CU(cudaStreamSynchronize(p.am.s));
                float ms = 0;
                CU(cudaEventElapsedTime(&ms, v[r][0], v[r][1]));
                p.am.gbs = std::max(p.am.gbs, n[r] / (ms * 1e6));
            });
        }
        cards([&](int r, Card&, PfCard& p) {
            for (cudaEvent_t x : v[r]) cudaEventDestroy(x);
            if (p.am.most) fprintf(stderr, "mistral5: card %d: prompts copy up to %d of a layer's %d experts in host RAM into VRAM ahead of it (%.0f MB, %.1f GB/s: %d for 8,192 tokens, %d for 1,000; M5_COLD_AHEAD=0: none)\n", r, p.am.most, NEXP - p.am.first,
                                   p.am.most * (layer0(r).ew1.bytes() + layer0(r).ew2.bytes()) / 1e6, p.am.gbs, ahead_count(8192, p.am.most, p.am.gbs, p.am.speed), ahead_count(1000, p.am.most, p.am.gbs, p.am.speed));
        });
    }
    // Two cards: the scratch (arena, then the place of bring()) in chunks of their own, so that the memory can be mapped a second time, behind the experts of every layer, where the decode steps keep the
    // w1 slices of experts in host RAM that they have just used (moe_keep.cuh). Never at once: prompt calls start with idle cards, and setup() empties the places. The two addresses of a byte are never
    // used by the same launch, which is what the driver asks for. With P2P the other card copies out of the arena (queries, partial sums), so it has to reach these chunks
    qe_vmm::Range sc[NG];
    KeepL* kept[NG] = {};
    int nmoe() const { int n = 0; for (const Block& b : e.blocks) n += b.ffn == 'E'; return n; }
    bool scratch(int r) {
        if (!KEEP || e.cold0[r] == NEXP || !env_int("M5_COLD_FOLLOW", 1)) return false;   // two cards, experts in host RAM: decode steps keep those they have just used in VRAM, in the scratch of the prompts (+10 to +15 %); 0: they read them from host RAM every time
        Card& k = e.c[r];
        const Layer& L = layer0(r);
        const u64 ch = e.xr[r][0].chunk, A = (asz + 4095) & ~4095ull, P = (xmode & PFX_AHEAD ? ahead_most(NEXP - e.cold0[r], ahead_want(), e.link.p2p) : 0) * (L.ew1.bytes() + L.ew2.bytes());
        if (L.ew1.bytes() * NEXP % ch) return false;     // the places start with a chunk
        if (!sc[r].reserve(dev_of(r), A + P, ch, "mistral5 prompt scratch") || sc[r].chunk != ch || !sc[r].map_chunks(0, sc[r].ch.size(), k.s, nullptr, e.link.p2p)) { sc[r].free_all(); return false; }
        c[r].arena = sc[r].base, c[r].am.at = P ? sc[r].base + A : nullptr, k.used += sc[r].total;
        return true;
    }
    void keep_init(int r) {
        if (sc[r].empty()) return;
        Card& k = e.c[r];
        const u64 one = layer0(r).ew1.bytes(), ch = sc[r].chunk;
        const int n = nmoe(), per = (int)std::min<u64>(sc[r].ch.size() / n, KEEP_VA / ch), np = std::min<int>(KEEPS, per * ch / one);
        if (np < 4) return;
        CUdevice cd;
        MCHECK(cuDeviceGet(&cd, dev_of(r)) == CUDA_SUCCESS, "card %d", r);
        CUmemAccessDesc ad{};
        ad.location.type = CU_MEM_LOCATION_TYPE_DEVICE, ad.location.id = cd, ad.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        for (int i = 0; i < n; i++) for (int j = 0; j < per; j++) {
            qe_vmm::Range& g = e.xr[r][2 * i];       // w1 of the i-th layer with experts (load_experts)
            const size_t at = one * NEXP / ch + j;
            const CUdeviceptr va = (CUdeviceptr)(uintptr_t)g.base + at * ch;
            CUmemGenericAllocationHandle h;
            if (cuMemRetainAllocationHandle(&h, sc[r].base + (size_t)(i * per + j) * ch) != CUDA_SUCCESS) { fprintf(stderr, "mistral5: card %d: no places for used experts\n", r); return; }
            if (cuMemMap(va, ch, 0, h, 0) != CUDA_SUCCESS || cuMemSetAccess(va, ch, &ad, 1) != CUDA_SUCCESS) { cuMemRelease(h); fprintf(stderr, "mistral5: card %d: no places for used experts\n", r); return; }
            g.ch[at] = (unsigned long long)h;
        }
        kept[r] = k.mal<KeepL>(n);
        CU(cudaMemset(kept[r], 255, n * sizeof(KeepL)));
        for (int i = 0, b = 0; b < (int)e.blocks.size(); b++) if (e.blocks[b].ffn == 'E') k.L[b].keep = {kept[r] + i++, nullptr, e.cold0[r], np};
        fprintf(stderr, "mistral5: card %d: decode steps keep the %d experts in host RAM of every layer that they used last in the scratch of the prompts (M5_COLD_FOLLOW)\n", r, np);
    }
    const Layer& layer0(int r) const { for (size_t b = 0;; b++) if (e.blocks[b].ffn == 'E') return e.c[r].L[b]; }   // the first one with experts
    // n: the rows the experts take together, a lane or the whole chunk; ln: the lanes in it, each with a latent exchange of its own
    void s2(const PfLane& n, int b) { s2(n, b, {n}); }
    void s2(const PfLane& n, int b, const std::vector<PfLane>& ln) {
        const int T = n.T, N = T * TOPK;
        const bool ahead = byown && planned.b == b && !n.t0 && planned.T == T;
        const bool erl = pearly && early_at.b == b && !n.t0 && early_at.T == T && ln.size() == 1;   // plan_early() has made the lists, the latents and the lane's record
        cards([&](int r, Card& k, PfCard& p) {
            const Layer& L = k.L[b];
            PfCut a = cut(r);
            const bool i8 = L.lo1 != nullptr;
            const int ut = i8 ? unit(T) : PF_TOK;   // rows of a unit; i8: half the bytes, latents and w1's output in 8 bits, w2's output in bf16
            bf16 *lat = a.get<bf16>((u64)T * LAT / (i8 ? 2 : 1)), *a1 = a.get<bf16>(i8 ? (u64)N * EX8 / 2 : (u64)N * ER[r]);
            const int LN = i8 && !ahead ? lane_rows(T) : 0;   // rows of the processor lane behind the card's N in each piece of the experts' output (0: no lane for this chunk)
            float *o2 = a.get<float>((u64)(N + LN) * LAT / (i8 ? 2 : 1) * (i8 ? EXH : 1)), *ew = a.get<float>(N), *w = i8 ? nullptr : a.get<float>(N), *ls = a.get<float>(T);
            unsigned char* ye = a.get<unsigned char>((u64)N * 16 * EXH);
            const u64 NU = i8 ? (u64)(N / ut + NEXP) * ut : N;   // places in lists by unit
            int *ids = a.get<int>(N), *row = a.get<int>(NU), *inv = a.get<int>(N), *ul = a.get<int>(3 * (N / ut + NEXP)), *nu = a.get<int>(1);
            float2* fu = i8 ? a.get<float2>(NU) : nullptr;
            if (ahead || erl) ids = p.pl.ids, row = p.pl.row, inv = p.pl.inv, ul = p.pl.ul, nu = p.pl.nu, ew = p.pl.ew, ls = p.pl.ls, fu = p.pl.fu;
            if (erl) lat = (bf16*)p.lat8e;
            p.picked = ids;
            if (ahead) CU(cudaStreamWaitEvent(k.s, p.eK, 0)); else for (auto& q : ln) CU(cudaStreamWaitEvent(k.s, p.eG[q.l], 0));
            mark(r, 0, "idle: router");
            const char* lat8 = byown ? p.pkt + (u64)n.t0 * PKB : (const char*)lat;
            if (ahead || erl) {}
            else if (byown) k_pf_packet<<<grid(N, 256), 256, 0, k.s>>>(lat8, T, ids, ew, ls);
            else {
                PfRouteP q{};
                for (int g = 0; g < NG; g++) q.y[g] = p.ry[g] + (u64)n.t0 * RTR[g], q.ys[g] = RTR[g], q.z[g] = p.rz[g] + (u64)n.t0 * LATR;
                q.zs = LATR, q.l8s = LAT, q.is = TOPK, q.ss = 1;
                q.bias = L.bias, q.kmin = k.kmin, q.kscale = k.kscale, q.lat = lat, q.ids = ids, q.ew = ew, q.lat8 = i8 ? (char*)lat : nullptr, q.ls = ls, q.T = T;
                e.promo_of(q, L);
                k_pf_route<<<grid(T, 8), 256, 0, k.s>>>(q);
            }
            if (!ahead && !erl) k_pf_plan<<<1, 1024, 0, k.s>>>(ids, ew, N, row, w, inv, ul, nu, ut, i8 ? ls : nullptr, fu, from_host(r, b) M5_PROMO_HITS(r, L));
            ok();
            mark(r, 0, "route");
            if (LN && !erl) lane_record(r, k, T, ids, ew, inv, ls, lat8);
            if constexpr (XTAB) stage_before(r, k, b);
            const int laned = LN ? lane_block(r, k, b, L, T, LN, inv, (bf16*)o2, (u64)(N + LN) * LAT) : 0;
            // (review A) the layer's table says PF_LANE for the taken experts from here to lane_after: an error between the two must not leave it so for the steps that follow
            struct LaneBack { Prefill& p; int r; Card& k; int b; bool on; ~LaneBack() { if (on) try { p.lane_after(r, k, b); } catch (...) {} } } lane_back{*this, r, k, b, laned > 0};
            PfG g1 = mk(L.ew1, lat, LAT, 0, a1, ER[r]), g2 = mk(L.ew2, a1, ER[r], 0, o2, LAT);
            g1.estride = L.ew1.bytes(), g2.estride = L.ew2.bytes(), g1.xi = row, g1.ew = w, g1.fu = fu;
            for (PfG* g : {&g1, &g2}) g->ul = ul, g->nu = nu, g->units = N / ut + NEXP, g->utok = ut;
            if (const int an = brought(r, b)) {
                for (PfG* g : {&g1, &g2}) g->a0 = p.am.first, g->an = an;
                g1.am = p.am.at, g2.am = p.am.at + p.am.most * g1.estride;
                here(r, k, 0);
            }
            if constexpr (XTAB) g1.am = g2.am = (const char*)L.xt, g1.a0 = 0, g2.a0 = 1;   // by place (expert_off)
            if (i8) experts8(r, k, g1, g2, L, N, lat8, (char*)a1, ye, true, byown ? PKB : LAT, N + LN);
            else {
                gemm<F4, P_EXP>(k, g1);
                mark(r, 0, "expert w1");
                if (g2.an) here(r, k, 1);
                gemm<F4C, P_RAW>(k, g2);
                mark(r, 0, "expert w2");
            }
            if (laned) lane_back.on = false, lane_after(r, k, b);
            if constexpr (XTAB) stage_after(r, k, b);
            if (g2.an) CU(cudaEventRecord(p.am.done, k.s));   // (once a lane where every lane has its own launch: the last one counts)
            auto sum = [&](int t0, int t1) {
                if (ownf) { k_pf_sum10q<<<t1 - t0, 192, 0, k.s>>>((const bf16*)o2, inv, (char*)p.lp + (u64)n.t0 * LT16, t0, t1); ok(); return; }   // (the fast mode's experts leave bf16)
                const unsigned sg = grid((u64)(t1 - t0) * LAT / 4, 256);
                float* y = p.lp + (u64)n.t0 * LAT;
                if (i8) k_pf_sum10<<<sg, 256, 0, k.s>>>((const bf16*)o2, inv, T, y, t0, t1); else k_pf_sum10<<<sg, 256, 0, k.s>>>(o2, inv, T, y, t0, t1);
                if constexpr (EXH > 1) {                 // the second piece's sums, where two cards have the peer's (latents); the original mode's experts run whole: zeros
                    if (i8) k_pf_sum10<<<sg, 256, 0, k.s>>>((const bf16*)o2 + (u64)(N + LN) * LAT, inv, T, p.lr + (u64)n.t0 * LAT, t0, t1);
                    else CU(cudaMemsetAsync(p.lr + (u64)(n.t0 + t0) * LAT, 0, (u64)(t1 - t0) * LAT * 4, k.s));
                }
                ok();
            };
            const bool lanewise = this->lanewise || ownf;
            if (!lanewise) sum(0, T);
            for (auto& q : ln) {                         // lanewise: the first lane's sums leave before the other's are made
                if (lanewise) sum(q.t0 - n.t0, q.t0 - n.t0 + q.T);
                CU(cudaEventRecord(p.eL[q.l], k.s));
            }
            mark(r, 0, "expert sum");
        });
        for (auto& q : ln) if (ownf) latents_own(q, b, ln[0].l); else latents(q, b, p_at(n), T, ln[0].l);
        if (n.t0 + T == cur.back().t0 + cur.back().T) bring(b + 1);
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
            PfLatP z{{}, k.L[b].lnw + r * LATR, p.lx + (u64)n.t0 * LATR, {}, T};
            for (int g = 0; g < NG; g++) { z.p[g] = q[g]; if (g == r || lanewise) z.ss[g] = c[g].ss[r] + n.t0; }
            if constexpr (EXH > 1) z.p[NPL - 1] = p.lr + base + (u64)t1 * LATR;   // one card: the sums of the second piece (INT8 experts; else zeros)
            k_pf_lat<<<grid(T, 8), 256, 0, p.cs[l]>>>(z);
            ok();
            CU(cudaEventRecord(p.eQ[l], p.cs[l]));
            if (!lanewise) return;
            CU(cudaEventRecord(p.eZ[l], p.cs[l]));
            mark(r, 1 + l, "latents in");
        });
        if (lanewise) return;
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
    void latents_own(const PfLane& n, int b, int first) {   // the experts' sums of the own tokens, from all cards
        const int l = n.l, T = n.T;
        auto from = [&](int g, int r) { return (const char*)c[g].lp + (u64)(n.t0 + lo(T, r)) * LT16; };   // card g's of the rows of card r
        for (int i = 1; i < NG; i++) for (int r = 0; r < NG; r++) offer(from((r + i) % NG, r), (r + i) % NG, r, (u64)(lo(T, r + 1) - lo(T, r)) * LT16, c[(r + i) % NG].eL[l], l);
        cards([&](int r, Card& k, PfCard& p) {
            const int m = lo(T, r + 1) - lo(T, r);
            PfLatO z{{}, k.L[b].lnw, p.lx + (u64)l * own * LAT, p.ss[r] + l * own, m};
            CU(cudaStreamWaitEvent(p.cs[l], p.eL[l], 0));
            if (first != l) CU(cudaStreamWaitEvent(p.cs[l], p.eZ[first], 0));   // one lane after the other: the first one is needed first
            z.p[r] = from(r, r);
            for (int i = 1; i < NG; i++) {
                const int g = (r + i) % NG;
                char* d = (char*)p.lr + (u64)(l * (NG - 1) + i - 1) * own * LT16;
                CU(cudaStreamWaitEvent(p.cs[l], c[g].eL[l], 0));
                pull(p.cs[l], d, r, from(g, r), g, (u64)m * LT16, c[g].eL[l], l);
                z.p[g] = d;
            }
            if (m) k_pf_lat_own<<<grid(m, 8), 256, 0, p.cs[l]>>>(z);
            ok();
            CU(cudaEventRecord(p.eZ[l], p.cs[l]));
            mark(r, 1 + l, "latents in");
        });
    }
    // With P2P the kernel that sums a third of the latents writes the squares of its rows into the memory of all cards. As copies of 16 KB they stood in the queue of their pair of cards, and until the
    // sums of the other lane were made nothing behind them could leave: partials for the next mixer waited up to 1.1 ms a block (8,014 tokens). So `up` waits for the kernels of all cards (eZ).
    bool lanewise = false;                               // the chunk at work goes this way, and the sums of the experts are made lane by lane
    void have_latents(int r, Card& k, const PfLane& n) {
        for (int g = 0; g < NG; g++) if (g == r || (lanewise && !ownf)) CU(cudaStreamWaitEvent(k.s, c[g].eZ[n.l], 0));
        mark(r, 0, "idle: latents");
    }
    void s3_own(const PfLane& n, int b) {                // the owner's feed-forward: its tokens, all rows and columns
        const bool moe = e.blocks[b].ffn == 'E';
        ready(n, n.l ? "idle: FFN's read, lane 1" : "idle: FFN's read, lane 0");
        cards([&](int r, Card& k, PfCard& p) {
            const Layer& L = k.L[b];
            const int m = lo(n.T, r + 1) - lo(n.T, r), W = L.fs1.rows;
            PfCut a = cut(r);
            bf16* as = a.get<bf16>((u64)m * W);
            PfG q = mk(L.fs1, xfo(p, n, r), H, m, as, W);
            q.fq = e.cfg.fp8_act;
            if (m) gemm<F8, P_FP8>(k, q);
            mark(r, 0, moe ? "shared w1" : "dense w1");
            if (moe) have_latents(r, k, n);
            if (!m) return;
            PfG u = mk(L.fs2, as, W, m, own_sums(p, n.l), H);
            if (moe && probe) gemm<F8, P_RAW>(k, u);
            else if (moe) {
                u.ts[0] = p.ss[r] + n.l * own, u.tn = LAT, u.w2 = L.fup, u.nb2 = LAT / 32, u.x2 = p.lx + (u64)n.l * own * LAT;
                gemm<F8, P_RAW, true>(k, u);
            } else gemm<F8, P_RAW>(k, u);
            mark(r, 0, moe ? "shared w2, latent up" : "dense w2");
        });
        if (!probe || !moe) return;
        sync();
        auto f = std::move(probe);                       // the check: the shared expert alone, then all of it
        probe = nullptr, f();
        s3_own(n, b);
    }
    void s3(const PfLane& n, int b) {
        if (own_ffn(b)) { s3_own(n, b); return; }
        const Block& B = e.blocks[b];
        const int T = n.T;
        ready(n, n.l ? "idle: FFN's read, lane 1" : "idle: FFN's read, lane 0");
        cards([&](int r, Card& k, PfCard& p) {
            const Layer& L = k.L[b];
            PfCut a = cut(r);
            const int W = L.s1.rows;
            bf16* as = a.get<bf16>((u64)T * W);
            float* part = p.part || B.ffn == 'E' ? sums(p, n) : a.get<float>((u64)T * H);
            PfG q = mk(L.s1, p.xf + (u64)n.t0 * H, H, T, as, W);
            q.fq = e.cfg.fp8_act;
            gemm<F8, P_FP8>(k, q);
            mark(r, 0, B.ffn == 'E' ? "shared w1" : "dense w1");
            if (B.ffn == 'E' && probe) gemm<F8, P_RAW>(k, mk(L.s2, as, W, T, part, H));
            else if (B.ffn == 'E') {                     // with latent up
                have_latents(r, k, n);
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
            have_latents(r, k, n);
            PfG u = mk(k.L[b].up, p.lx + (u64)n.t0 * LATR, LATR, T, sums(p, n), H);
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
        ready(n, "idle: head's read");
        cards([&](int r, Card& k, PfCard& p) {
            PfCut a = cut(r);
            bf16* x = a.get<bf16>((u64)T * MTC);
            k_pf_mtp_in<<<T, 384, 0, k.s>>>(e.emb, p.nx + n.t0, p.xm + (u64)n.t0 * H, e.mx[r].ne, e.mx[r].nh, r * MTC, e.cfg.fp8_act, x);
            ok();
            finish<F8, false>(r, k, mk(e.mx[r].lin, x, MTC, T, sums(p, n), H), n.t0);
            mark(r, 0, "MTP linear");
        });
    }
    void mtp_kv(const PfLane& n) {
        const int T = n.T;
        ready(n, "idle: MTP layer's read");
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
    void start(int T, const int* ids, int pos = 0, int row = 0, int rest = 0) { start({{0, T, pos, row, 0, rest}}, ids); }
    // Lanes of the chunk set up last: one conversation is cut into whole GEMM units per lane, whole GDP groups where they would not fit; several are cut
    // at whole GDP groups of a conversation, near equal lanes. A group ends at a multiple of GC of the conversation (pf_group), so the first lane is shorter where the chunk starts elsewhere;
    // `cap` has the room for what the last one gets more
    std::vector<PfLane> lanes() const {
        const int T = cur.back().t0 + cur.back().T;
        int k = std::max((T + cap - 1) / cap, std::min(NLN, std::max(1, T / lane_min)));
        std::vector<int> cuts;
        if (cur.size() == 1) {
            int a = ((T + k - 1) / k + PF_TOK - 1) / PF_TOK * PF_TOK;
            if (a > cap || T < k * PF_TOK) a = ((T + k - 1) / k + GC - 1) / GC * GC;
            const int in = cur[0].pos % GC;              // rows of the first group that are not in this chunk
            for (int j = 1; j < k && a * j - in < T; j++) cuts.push_back(a * j - in);
        } else for (int j = 1; j < k; j++) {
            const int x = (int)((long long)T * j / k);
            for (const PfSeg& g : cur) if (x >= g.t0 && x < g.t0 + g.T) {
                const int in = g.pos % GC;
                int y = g.t0 + std::min(g.T, (x - g.t0 + in + GC - 1) / GC * GC - in);
                if (y - (cuts.empty() ? 0 : cuts.back()) > cap) y = g.t0 + std::max(0, (x - g.t0 + in) / GC * GC - in);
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
    bool output(const PfLane& n, int b) const { return b + 1 < (int)e.blocks.size() || tail[n.l]; }   // does anybody read the output of block b for the lane?
    void set_tail(const std::vector<PfLane>& ln) {
        const bool all = !(mtp_window() && e.cfg.kv_split);
        for (auto& n : ln) {
            bool x = all;
            for (const PfSeg& s : n.sg) { const PfSeg& c = cur[s.ci]; x |= s.pos + s.T > c.pos + c.T + c.rest - KSEL; }
            tail[n.l] = e.cfg.mtp && x;
        }
    }
    // one chunk of the conversations set up by start()
    void stage_chunk(int T); void stage_before(int r, Card& k, int b); void stage_after(int r, Card& k, int b);   // prefill_stage.cuh: where experts are brought onto the card ahead of a block
    std::shared_ptr<void> stg;                           // prefill_stage.cuh: the policy's streams, events and lists (StageDev), made at the first chunk that wants them
    cudaError_t stage_query(int r) const;                // is the policy's stream of card r through (cudaErrorNotReady: no)
    void stage_broke();                                  // a chunk that an error ended: what was brought leaves again
    // prefill_lane.cuh: routed experts in host RAM that few rows of a block use, computed by the processor
    int lane_rows(int T, bool most = false); void lane_record(int r, Card& k, int T, const int* ids, const float* ew, const int* inv, const float* ls, const char* x8);
    int lane_block(int r, Card& k, int b, const Layer& L, int T, int LN, int* inv, bf16* o2, u64 ps); void lane_after(int r, Card& k, int b);
    std::shared_ptr<void> lnd;                           // its pinned arrays and counters (LaneDev)
    void run_chunk() {
        const int nb = (int)e.blocks.size();
        const auto ln = lanes();
        set_tail(ln);
        const int T = ln.back().t0 + ln.back().T;
        struct Still { Impl& e; explicit Still(Impl& x) : e(x) { e.placer_pause(); } ~Still() { e.placer_resume(); } } still(e);   // the exchange's thread stands between two steps while a chunk is issued: the staging is the only one that changes the map
        struct Broke { Prefill& p; bool on; ~Broke() { if (on) p.stage_broke(); } } broke{*this, XTAB};   // (goes in front of `still`: the map is still this thread's)
        if constexpr (XTAB) stage_chunk(T);
        MCHECK(cur.size() == 1 || !wide(cend), "a chunk above %d positions holds one conversation", KWIN);
        solo = !byown && e.link.p2p && ln.size() == 1 && xmode & 2;
        pearly = ng_pick(true, false, false, false) && ln.size() == 1 && !byown && !solo && e.cfg.exp8 && c[0].lat8e && lane_early() && lane_rows(T) > 0, early_at.b = -1;
        small = e.link.p2p && !copy && ln.size() == 1 && T <= (e.cfg.link16 ? SMALL_ROWS : SMALL_ROWS32) && xmode & PFX_SMALL;
        for (PfCard& p : c) p.am.n = xmode & PFX_AHEAD && p.am.most ? (xmode >> 16 & 255) ? std::min(xmode >> 16 & 255, p.am.most) : ahead_count(T, p.am.most, p.am.gbs, p.am.speed) : 0;
        fetch_next(0, (int)ln.size());
        bring(0);
        for (auto& n : ln) coll(n, nullptr, 0, 2, 0);
        for (int b = 0; b < nb; b++) {
            if (prof) kind = std::string(" ") + (e.blocks[b].mqa ? '*' : 'M') + (e.blocks[b].ffn ? e.blocks[b].ffn : ' ');
            const bool ffn = e.blocks[b].ffn, moe = e.blocks[b].ffn == 'E', whole = moe && e.cfg.exp8 && ln.size() > 1;
            for (auto& n : ln) {                         // all mixers first: the collective of a lane has the next lane's beside it
                s1(n, b);
                if (e.blocks[b].mqa && &n == &ln.back()) fetch_next(b + 1, (int)ln.size());
                if (output(n, b)) coll(n, &Layer::wmix, b, ffn ? 1 : 2, ffn ? b : b + 1);
            }
            if (ffn) {
                if (whole) s2(PfLane{0, 0, T, 0, 0, {}}, b, ln);   // the experts take all lanes: fuller units, the weights are read once
                for (auto& n : ln) if (output(n, b)) {
                    if (moe && !whole) s2(n, b);
                    s3(n, b);
                    coll(n, &Layer::wffn, b, 2, b + 1);
                }
            }
            beat();
        }
        broke.on = false;                                // behind the last layer nothing is left on the card
        if (!e.cfg.mtp) return;
        if (prof) kind.clear();
        for (auto& n : ln) if (tail[n.l]) mtp_in(n), coll(n, &Layer::wmix, nb + 1, 2, nb + 1);
        for (auto& n : ln) if (tail[n.l]) mtp_kv(n);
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
                if (!x) x = idle(c[r].cf);
                if (!x) x = idle(c[r].ci);
                for (int l = 0; l < NLN && !x; l++) x = idle(c[r].cx[l]);
                if (!x && c[r].am.s) x = idle(c[r].am.s);
                for (auto h = hops.begin(); zc && h != hops.end() && !x; ++h) if (h->first.second == r) x = idle(h->second.s);   // kernels run there too: their errors, and WDDM submits what is held back
                for (int l = 0; l < NLN && !x; l++) if (outs[r][l].s) x = idle(outs[r][l].s);
                if constexpr (XTAB) if (!x) x = stage_query(r) == cudaErrorNotReady ? cudaSuccess : stage_query(r);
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
            done &= cudaStreamQuery(c[r].cf) != cudaErrorNotReady && cudaStreamQuery(c[r].ci) != cudaErrorNotReady;
            for (cudaStream_t x : c[r].cx) done &= cudaStreamQuery(x) != cudaErrorNotReady;
            if (c[r].am.s) done &= cudaStreamQuery(c[r].am.s) != cudaErrorNotReady;
            for (const Out& o : outs[r]) if (o.s) done &= cudaStreamQuery(o.s) != cudaErrorNotReady;   // stores that nobody will read, after an error inside a chunk
            // the staging too: after such an error the wait of the chunk's last layer is missing (moe_stage.h, after), and a step could read a slot that is written again before its table word has gone home
            if constexpr (XTAB) done &= stage_query(r) != cudaErrorNotReady;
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
    return s;
}
double Engine::prefill_more(int seq, const int* toks, int n, int next, int rest) {
    Impl& e = *m;
    MCHECK(seq >= 0 && seq < e.cfg.seqs && n > 0 && !e.last.open && !e.sbad[seq], "a prompt of %d tokens for sequence %d", n, seq);
    const int pos = e.spos[seq];
    double t;
    try { t = prefill(seq, std::vector<int>(toks, toks + n), pos, next, rest); }
    catch (...) { e.sbad[seq] = bad_at(0, 0); throw; }       // its state is neither the old nor the new one
    e.spos[seq] = pos + n;
    if (e.pf->prof) e.pf->report(t);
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
        MCHECK(s >= 0 && s < e.cfg.seqs && seen.insert(s).second && !e.sbad[s] && x.n > 0, "a piece of %d tokens for sequence %d at position %d", x.n, s, pos);
        MCHECK(pos + x.n <= std::min(e.cfg.ctx, (int)e.pages[s].size() * KVPG), "sequence %d: %d tokens from position %d, %zu pages", s, x.n, pos, e.pages[s].size());
        sg.push_back({(int)ids.size(), x.n, pos, s, 0, x.rest});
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
        for (const PfSeg& g : sg) e.sbad[g.row] = bad_at(0, 0);   // as in prefill_more: neither the old state nor the new one
        if (!e.dead) e.pf->sync();
        throw;
    }
    e.pf->sync();
    std::vector<unsigned> bad(sg.size());
    for (Card& c : e.c) {
        c.use();
        for (size_t i = 0; i < sg.size(); i++) { unsigned x; CU(cudaMemcpy(&x, &c.ctl->bad[sg[i].row], 4, cudaMemcpyDeviceToHost)); if (!bad[i]) bad[i] = x; }
    }
    for (size_t i = 0; i < sg.size(); i++) {
        if (bad[i]) e.sbad[sg[i].row] = bad[i];          // its state is neither the old nor the new one
        else e.spos[sg[i].row] += sg[i].T;
    }
    return bad;
}
int Engine::prefill_room() const { return m->pf ? m->pf->room() : 0; }
int Engine::prefill_chunk() const { return m->pf ? m->pf->chunk : 0; }
void Engine::prefill_profile(bool on) { m->pf->prof = on; }
void Engine::prefill_bench() { MCHECK(m->pf, "no prefill buffers (chunk 0)"); m->pf->bench(); }
double Engine::prefill(int row, const std::vector<int>& prompt, int pos, int next, int rest) {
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
    const int n = (int)ids.size(), C = e.pf->chunk, in = pos % GC, k = n <= C ? 1 : (n + in + C - 1) / C;
    ids.push_back(next);
    try {
        for (int i = 0, a = 0; i < k; i++) {             // equal chunks that end at multiples of GC of the conversation, but the last
            const int b = i + 1 == k ? n : std::min(n, (int)((long long)(n + in) * (i + 1) / k + GC - 1) / GC * GC - in);
            e.pf->start(b - a, ids.data() + a, pos + a, row, n - b + rest);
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
    for (int s = 0; s < NSTRM; s++) {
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
        if (s == SAM && !c[0].am.s) continue;
        printf("%s, ms per card (total %.1f)\n", stream_name(s).c_str(), secs * 1e3);
        std::array<double, NG> sum{};
        for (auto& n : order) { printf("  %-24s", n.c_str()); for (int r = 0; r < NG; r++) printf(" %8.2f", t[n][r]), sum[r] += t[n][r]; printf("  %5.1f %%\n", t[n][0] / secs / 10); }
        printf("  %-24s", "sum");
        for (int r = 0; r < NG; r++) printf(" %8.2f", sum[r]);
        printf("\n");
    }
    for (auto& v : marks) { for (auto& m : v) cudaEventDestroy(m.ev); v.clear(); }
}
