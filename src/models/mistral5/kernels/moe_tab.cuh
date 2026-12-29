// The routed experts by place (moe_place.h): the kernels for one card (engine_cards1.cu defines M5_XTAB_ON), and test builds of three or four with -DM5_XTAB, which must give the bits of the engine without it. Piece of engine_cards.cuh.
// A layer's table: [512 experts][w1, w2] place numbers of 16 bits, in the card's memory; the host changes words of it between steps and between the blocks of a prompt chunk, ordered by streams
// (Engine::Impl::tab_send). The job that has the experts of a row translates them once: Gather (steps of one row, the drafter's passes) writes the places of w1 and of w2 beside the ids,
// UnionJ (steps of several rows) puts them into its list. The products get to a half by `base + place x bytes` with the code they had for `base + expert x bytes`: for them an expert is
// a number as before. The ids stay what they were (weights, row scales, the routing record). The prefill's products look a unit's expert up when a block starts (expert_off).
// The table is a member of the two jobs only in the kernels that have it (M5_TAB_MEMBER): an empty member would make the job of two cards 8 bytes larger behind its kept places, and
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
static_assert(XTAB == by_place(S));
static_assert(!(XTAB && KEEP), "the kept places of two cards are a policy on the order of the experts: not with the table");
