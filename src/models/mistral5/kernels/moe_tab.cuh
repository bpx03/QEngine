// The routed experts by place (moe_place.h): the build for one card, and test builds of three or four with -DM5_XTAB, which must give the bits of the engine without it. Piece of kernels.cuh.
// A layer's table: [512 experts][w1, w2] place numbers of 16 bits, in the card's memory; the host changes words of it between steps and between the blocks of a prompt chunk, ordered by streams
// (Engine::Impl::tab_send). The job that has the experts of a row translates them once: Gather (steps of one row, the drafter's passes) writes the places of w1 and of w2 beside the ids,
// UnionJ (steps of several rows) puts them into its list. The products get to a half by `base + place x bytes` with the code they had for `base + expert x bytes`: for them an expert is
// a number as before. The ids stay what they were (weights, row scales, the routing record). The prefill's products look a unit's expert up when a block starts (expert_off).
#if defined(M5_XTAB) || M5_NG == 1
#define M5_XTAB_ON 1
#endif
// The table is a member of the two jobs only in builds that have it (M5_TAB_MEMBER): an empty member would make the job of two cards 8 bytes larger behind its kept places, and
// [[no_unique_address]] moved the jobs of three cards (78 kernels with other argument offsets). Where there is none, the code that uses it is not compiled (M5_XTAB_ON)
#ifdef M5_XTAB_ON
constexpr bool XTAB = true;
#define M5_TAB_MEMBER TabP tb{};
#define M5_XW_MEMBER unsigned* xw = nullptr; const float* tin = nullptr; float* tout = nullptr;   // tin, tout: the lane of a step asks the waiting sum for activations (XTN, moe.cuh)
#define M5_TAB_INIT(x) , x
#define M5_GX_MEMBER bf16* xl = nullptr; float* xe = nullptr;   // GatherP: the rows' latents (bf16 by column, [row][LAT]) and expert weights ([row][TOPK]) of this layer in host memory, for the lane of a step
#else
#define M5_GX_MEMBER
constexpr bool XTAB = false;
#define M5_TAB_MEMBER
#define M5_XW_MEMBER
#define M5_TAB_INIT(x)
#endif
static_assert(!(XTAB && KEEP), "the kept places of two cards are a policy on the order of the experts: not with the table");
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
