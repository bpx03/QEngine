// Constants, plain structs and small functions that the host code and the kernels of a prompt share with the jobs of a decode step. Piece of kernels_base.cuh: nothing here hangs on the number of cards.
// ---- control block, codes, waits (step_jobs.cuh)
struct CtlHead {                   // one per card, device memory: the part that the host reads and writes by name; behind it Ctl, whose pages of a state hang on the number of cards (step_jobs.cuh)
    unsigned step, base;           // step tag (never reset); tag at the last counter reset
    unsigned pos[MAXR];            // index of the current token of a row
    unsigned tok[MAXR];            // the current token
    unsigned nforce[MAXR];         // prompt length: positions below it take their token from `forced`
    u64 head_rows;                 // rows whose bound reached the best logit (their exact logits were computed)
    unsigned bad[MAXR];            // the first place a row's values stopped being finite, see bad_at (0: none)
    unsigned seq[MAXR];            // multi-row steps: the sequence of a row, the first row of that sequence in this step, and whether the
    unsigned seg[MAXR], keep[MAXR];   // state takes the row at once (its token is certain; only a first row)
};
// Places in the rest of it, by the pages of a recurrent state (Shape::SPG): st [page][MAXR + 1], rst [page][MAXR], cnt [MAXR]
constexpr size_t ctl_st(int page, int seq) { return sizeof(CtlHead) + ((size_t)page * (MAXR + 1) + seq) * 4; }
constexpr size_t ctl_rst(int spg, int page, int row) { return ctl_st(spg, 0) + ((size_t)page * MAXR + row) * 4; }
constexpr size_t ctl_cnt(int spg) { return ctl_rst(spg, spg, 0); }
constexpr size_t ctl_bytes(int spg) { return (ctl_cnt(spg) + MAXR * 4 + 7) / 8 * 8 + MAXR * sizeof(SmpRow); }   // all of it: the rows of the sampler lie at a multiple of 8
// Rows of a step as the host gives them, read by the first launch. n = 0: the step goes on with the rows, positions and tokens on the card
struct RowTab { unsigned n, pos[MAXR], tok[MAXR], seq[MAXR], seg[MAXR], keep[MAXR]; SmpRow smp[MAXR]; };
// NaN and Inf do not survive the stores: bf16, the 24-bit exchange words, FP8 and the squared ReLU turn them into ordinary
// numbers. So the sums that see every value (stream reads, partials, normalisers) are tested in fp32 and leave a code here;
// Finish hands it to the host with the token. kind 0: streams on the way into a block, 1: the mixer, 2: the FFN. Weights are not tested. Scratch that
// enters a product with weight 0 has to be finite.
HD constexpr unsigned bad_at(int block, int kind) { return (unsigned)(block * 3 + kind + 1); }
constexpr int BAD_SHIFT = 24;      // of the code in the low word of a step's output; the token below it
DI bool finite_(float v) { return fabsf(v) <= 3.40282347e38f; }
DI void mark_bad(unsigned* bad, unsigned where) { atomicCAS(bad, 0u, where); }
HD constexpr unsigned ar_tag(unsigned cnt, int idx) { return (cnt * 137u + (unsigned)idx + 1u) & 255u; }   // 8-bit tag of an all-reduce: rules in exchange_ar.cuh
constexpr int HCW = (H + ARV - 1) / ARV;                 // records of a stream write (hc.cuh)
constexpr int w2_shared_parts(int nb) { return ((nb + 1) / 2 + 5) / 6; }   // partial sums that the shared expert's w2 and a dense one leave (step_gemv_col.cuh W2Shared, W2Dense)
constexpr int w2_dense_parts(int nb) { return ((nb + 3) / 4 + 7) / 8; }
constexpr u64 WAIT_NS = 4000000000ull;   // a peer that never arrives traps instead of spinning
constexpr int PROF_B = 4096, PROF_S = 4, PROF_L = 512, PROF_E = 8;   // profile log: blocks per launch, ring of steps
DI u64 gtimer() { u64 t; asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t)); return t; }
DI unsigned ldv(const unsigned* p) { unsigned v; asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v; }
// ---- weights: the head screen (step_gemv.cuh), w2 by column (step_gemv_col.cuh), the order of 16 B pieces, lists (step_gemv_rows.cuh, step_gemv_zero.cuh)
constexpr int HT4 = 4 * H / 2 + 24 * 8 + 32;             // bytes of a tile
DI float act2(float s) { const float a = fmaxf(0.f, 16.f * tanhf(s * 0.0625f)); return a * a; }
HD constexpr int ccol(int f) { return f == F8 ? 128 : 64; }          // bytes of a column in a tile
HD constexpr int cpiece(int f) { return 128 + 32 * ccol(f); }        // bytes of a piece
HD constexpr int cpos(int f, int r) {
    const int t = (r >> 4) & 7, i = r & 7, h = (r >> 3) & 1;
    return f == F8 ? i * 16 + t * 2 + h : (2 * (t >> 1) + (i >> 2)) * 16 + (i & 3) * 4 + 2 * (t & 1) + h;
}
HD constexpr int crow(int f, int p) {
    const int g = p >> 4, k = p & 15;
    return f == F8 ? (k >> 1) * 16 + (k & 1) * 8 + g : ((g & ~1) + ((k >> 1) & 1)) * 16 + (k & 1) * 8 + 4 * (g & 1) + (k >> 2);
}
HD constexpr int frag32(int c) { return (c & ~31) | (((c >> 1) & 3) << 3) | (((c >> 3) & 3) << 1) | (c & 1); }   // value c of a row -> its place when the 16 B of a lane lie together
struct ListP { unsigned *ent, *cnt; int pieces; unsigned tag; };   // of a row or a user: [pieces][32], [pieces]; tag: layer
struct UnionL { int id[TOPK * MAXR], user[TOPK * MAXR][8], ord[TOPK * MAXR]; };   // expert (-1: no entry), row << 4 | slot (-1: none); all users by expert: user | expert << 16
HD constexpr size_t gdp_part(int tile, int grp, int part) { return ((size_t)(tile * (MAXR / 8) + grp) * 4 + part) * 128; }
HD constexpr size_t zs1_part(int unit, int nt, int tile, int k) { return ((size_t)(unit * nt + tile) * 6 + k) * 128; }
// ---- routed experts: kept places (moe_keep.cuh), places by table (moe_tab.cuh), swaps (moe_promote.cuh)
#include "moe_params.cuh"
// The routing record: the experts of every row and layer of the last XREC steps, in host memory that the card writes ([step & (XREC - 1)][layer][row][ISS]: ten ids, then the step's tag), by the job that
// has them first (the router's, at the head of its block): the host sees a miss a whole mixer before the experts' sum is needed, and every replay and policy starts from this record
constexpr int XREC = 256;
// Words of a row's record: [0..9] ids, [10] the step's tag, [11] halves in no slot | tag << 8, [12] the time of the router's word (globaltimer, ns, low word), [14] and [15] the start of the
// layer's w1 job in the step BEFORE and the end of its wait (the w1 job leaves them in the layer's device words; with the exchange only). XW: device words of a layer for the exchange:
// [0] waits (the router's job), [1] ready (the host), [2] start of the w1 job, [3] end of its wait, [4] steps of one row: which of the row's ten experts have their w1 in no slot (bit k), [5] start of the latent sum of the ten experts (LatAr). Record word [13]: that start in the step before.
// The stamps without the exchange (a step that misses nothing, M5_XALIAS): M5_XSTAMP=1
// The lane of a step (moe_lane_words.h, moe_placer.cuh M5_LANE_STEP): [6] READY2 and [7] CARD are the host's, [8] the mask of the row's ten that are lane uses (steps of one row), [9] the step's
// tag if the layer has a lane use in this step, else 0 (the router's job, every step). The sum of the ten experts (LatAr) waits for [6] == [9] when [9] is not 0
constexpr int XW = 12;
// A lane use in the place lists of a row (Gather: n1, n2): this bit on the place number: the w1 and the w2 job leave the use out (no read, no store). Steps of several rows: UnionJ gives a
// lane use's list entry place 0 for w1 (ExS computes it from a slot and nobody reads the result) and bit 15 on the entry's words of `ord`: the w2 job (ColL, ColW) stores nothing for them
constexpr int XL_SKIP = 1 << 16, XL_ORD = 1 << 15;
// While the sum of the ten of a layer waits for the second ready word, its first thread answers the host: for a request (word [10] of the layer: the step's tag << 8 | a number from 1 on that the host raises, [11]: n values) it
// computes act2 of the n floats at `tin` (card memory, written by the host) into `tout` (host memory), then stores the request's number at tout[XTN]. So the host gets the card's own
// activation (its tanhf) for inputs that no processor repeats bit for bit, without a kernel of its own, which could find no room beside a launch that waits (Impl::lane_act)
constexpr int XTN = 16384;
// Steps of several rows, for the exchange: the list of the step's experts of a layer (UnionJ) in host memory that the card writes, XUN ints a layer: [0] the step's tag (stored last, behind a
// fence), [1] entries, [2] entries with a half in no slot, [XUN0 + u] the expert of list entry u. The w1 job (ExS) reads entry u's place from UnionL::id[u] behind its wait
constexpr int XUN0 = 16, XUN = XUN0 + TOPK * MAXR;
struct TabP { const unsigned short* t; int *n1, *n2; int* rec; const unsigned* step; int rstr; int h0 = 0; unsigned* xw = nullptr; int* xun = nullptr; int lane = 0; };   // lane: 1: the processor computes the uses whose w1 or w2 lies at a home (the lane of a step)   // xun: the layer's list for steps of several rows (UnionJ)   // h0: the first place that is no slot; xw: the layer's two words of the exchange, [0] waits (the router's job: the step's tag if a half of its rows is in no slot, else 0), [1] ready (the host)   // the layer's table; where the numbers for the w1 and for the w2 job go, [row][ISS] (Gather); rec: the layer's part of the record (0: none), step: the step's tag, rstr: ints of a step
DI unsigned tab_both(const unsigned short* t, int e) { return *(const unsigned*)(t + 2 * e); }   // w1's place in the low half, w2's in the high one
DI int* tab_rec(const TabP& tb, int row, unsigned& tag) { tag = *tb.step; return tb.rec + (size_t)(tag & (XREC - 1)) * tb.rstr + row * ISS; }   // a row's place in the record
// ---- K/V and index rows (kv.cuh), selection (attention_indexer.cuh, attention_split.cuh)
// The forms of a K/V row: kv_form.h; F, the first template argument of every kernel that reads or writes one, is the form's number there. Index keys: FP8 with every form, in tiles of 4 rows x 128 codes,
// then a scale word per row (132 B per row).
template <int F> struct KvF {
    static constexpr int kvb = kv_row_bytes(F), ixb = IXB8;
    static constexpr bool RAW = F == KV_BF16, K4 = F == KV_K4;
    static constexpr float qf = RAW ? 1.f : 0x1p60f;   // FP8: the query side of dec8's 2^-120; the scale takes the other half
    DI static float sc(unsigned s) { return RAW ? 1.f : e8(s & 255u, 60); }
};
using KvI = KvF<KV_FP8>;                                 // the numbers of an index row
// N lanes x V values of the new index key: LayerNorm(wk x), eps 1e-6, then block FP8 of 128 (returns the scale)
template <int N, int V> DI float index_key(const float* y, const bf16* w, const bf16* b, int i0, int fq, float (&v)[V]) {
    float m = 0.f, q = 0.f, mx = 0.f;
#pragma unroll
    for (int i = 0; i < V; i++) v[i] = y[i0 + i], m += v[i];
    m = wsum(m, N) * (1.f / 128.f);
#pragma unroll
    for (int i = 0; i < V; i++) v[i] -= m, q += v[i] * v[i];
    q = rsqrtf(wsum(q, N) * (1.f / 128.f) + 1e-6f);
#pragma unroll
    for (int i = 0; i < V; i++) v[i] = fmaf(v[i] * q, lo(w[i0 + i]), lo(b[i0 + i])), mx = fmaxf(mx, fabsf(v[i]));
    return fq ? fp8_scale(wmax(mx, N)) : 1.f;
}

// K/V rows in host memory (Config::kv_ram, Flash-Next's FLASH_KV=ram adapted): the card keeps a cache of P rows per layer. map: pool row -> cache row (-1 none, -2 being
// filled); w: per cache row {call << 32 | pool row}. A call (the step tag) protects the rows it takes: a cache row is taken from another pool row only if its call differs.
// The host row is always the truth: the step writes it, nothing is written back. c: {clock hand, misses, rows read from host}
struct KvC { char* d = nullptr; unsigned long long* w = nullptr; int* map = nullptr; unsigned* c = nullptr; const char* host = nullptr; int P = 0, kvb = 0; };
constexpr int SEL_NB = 256;        // blocks at most: 1M positions
constexpr int SEL_G = 8192;        // words of scratch per row, two uses. SelectG: SG_OWN .. SG_REC (attention_topk.cuh). Select: [0, 1024) round totals, then per-block records; from 3072 on the same for M = 2: 768 and two records
constexpr int SEL_LO = 4000;       // words of that scratch: the lowest score of this card's rows, of all cards
constexpr int CANDS = 8192;        // places for the candidates of a row: two blocks of the selection
#ifdef M5_SELCHK
#define M5_CHK 1
#else
#define M5_CHK 0
#endif
constexpr int QAS = XHEADS * 256;                        // queries of all heads
// ---- steering (steer.cuh)
struct StrP { const Steer* st; const float* w; int nb, blk, last; uint4* own; };   // own: [row][NSL][DOTW + 1] in the card's memory where the exchange goes through host memory, else 0; st: of every sequence; w [vector][2 modes][nb blocks][H]; the block of this write, whether it is the block's last write
DI bool st_on(const StrP& s, const Steer& q) { return q.vec >= 0 && s.blk >= q.lo && s.blk <= q.hi && (q.mode || s.last); }
DI const float* st_vec(const StrP& s, const Steer& q) { return s.w + ((size_t)(q.vec * 2 + q.mode) * s.nb + s.blk) * H; }
constexpr int DOTW = ARW / 32;                           // words of an exchange that hold no values: a warp's part of the dot product each
// ---- head, sampler, drafter (head.cuh, head_sample.cuh, drafter.cuh)
constexpr int NCAND = 32, HWARPS = 1024;   // screen table, padded with -1e30. Logits here are without the common norm factor
constexpr int NZB = 41, NZW = NZB * 4, ABB = 41;          // blocks of `noise` (a warp, a row) and of `above`
constexpr int SMP_OPEN = 1 << 23;                          // in the host's word beside the token: not proven, the host decides
constexpr int MTPR = 8;            // rows of a pass at most
constexpr int MSIG = 24 * 32;                            // counters of a pass, words
constexpr int PSTW = 40;           // words of a pass in the table of stamps (PST, step_mtp_stat.cuh)
static_assert(MTPR <= STEP_MAX, "a step gives a slot up to MTPR tokens: raise STEP_MAX (engine.h), the server's run-ahead bound (qe_ahead_tokens)");
constexpr int MXS = 2 * H;         // input of mtp_linear, from row to row
// Rows of a pass as the host gives them, a ring of 8 by step tag. src: row of the main step whose head input is read, -1: that of the pass before. n = 0: one row, the draft
// of the pass before, with the position, token and head input that it left on the card. it, key: as in SmpRow, of the token that the draft stands for (it = 0: greedy)
struct MtpTab { unsigned n, seq, pos[MTPR], tok[MTPR]; int src[MTPR]; float it; u64 key; };
constexpr int DR = 512, DT8 = 8 * DR / 2 + 8 * DR / 32 * 2;
constexpr int DC = 128;
struct MtpSrc { int src[MAXR]; };  // row of the main step whose head input is read; -1 - i: row i of the pass before. A ring of 8 by step tag
