// The device code that depends on the number of cards, and the launches of it: compiled once for each number, 1 to 4, by engine_cards1.cu .. engine_cards4.cu into objects of the one library, side by side. Such a
// file gives the number as a constant, NG, in a namespace of its own and includes this one; Engine::Impl gets the object of the number that the start was given (cards_new, engine.cu): the
// only place that chooses. Everything else is host code that carries the number as a value (Shape, state_split.h).
// Why a constant and not a kernel argument: the hot kernels are at the limits of registers and blocks an SM, their loops over the cards are unrolled and their strides folded in. Measured on what it takes
// to get there: bench/results/mistral5/{kernel,tp4_runs}.md. Why an object each: they compile at the same time, and a start loads the code of its own number alone onto the cards.
// Row dimension: every job gets `row` (the row of the step); per-row vectors sit at a fixed stride. A one-row launch compiles with row = 0, so the strides cost nothing. A row's result does not depend
// on the number of rows. One launch = one k_stage kernel whose blocks run different jobs (kernels/step_jobs.cuh).
constexpr Shape S = shape_of(NG);
constexpr auto &ER = S.ER, &ER0 = S.ER0, &NHQ = S.NHQ, &NHQ0 = S.NHQ0, &RTR = S.RTR, &RTR0 = S.RTR0, &VR = S.VR, &VR0 = S.VR0;   // host code only
constexpr int LATR = S.LATR, LATR_C = S.LATR, ERM = S.ERM, HEADM = S.HEADM, RTRM = S.RTRM, VRM = S.VRM, EPC = S.EPC, GHC = S.GHC, NCONV = S.NCONV, GQR = S.GQR, GOR = S.GOR, DFR = S.DFR, MTC = S.MTC;
constexpr int NHQL = S.NHQ[NG - 1], RTRL = S.RTR[NG - 1];  // of the last card (3 cards: 5 heads, 168 router rows)
constexpr bool EVEN = S.EVEN;
constexpr int SSS = S.SSS, YS = S.YS, RDS = S.RDS, XOS = S.XOS, ASS = S.ASS, A1S = S.A1S, SPG = S.SPG, KVPG = S.KVPG, NGRP = S.NGRP, NPS = S.NPS;
constexpr u64 RB0 = S.RB0, RB1 = S.RB1, RB2 = S.RB2, RB3 = S.RB3, RB4 = S.RB4, RBT = S.RBT, HXB = S.HXB;
template <int SP> DI int at_turn(int pos) { return m5::at_turn<NG, SP>(pos); }   // (kernels/kv_place.cuh)
template <int SP> DI int at_place(int pos) { return m5::at_place<NG, SP>(pos); }
template <int SP> DI int at_pos(int turn, int row) { return m5::at_pos<NG, SP>(turn, row); }
template <int SP> DI int at_held(int turn, int n) { return m5::at_held<NG, SP>(turn, n); }
template <int SP> DI int at_row(const Pages& pg, int seq, int place, int step) { return m5::at_row<NG, SP>(pg, seq, place, step); }
// (cards 2 / 3 / 4: GDP norm partials of 12 / 8 / 6 heads x 16; GDP rows 9,216 / 6,144 / 4,608; router + latent rows 640 / 428 / 320; MQA heads 8 / 6 / 4; shared and dense rows 6,144 / 4,096 / 3,072; expert
// rows 2,048 / 1,376 / 1,024. yrd has 4 floats behind its last row: the router sends its values in words of three, on 2 cards two more than RDS)

// ---- shapes of the GEMVs whose input depends on the split: tuned for each number of cards, checked against its sizes
constexpr int form(int one, int two, int three, int four) { return NG == 1 ? one : NG == 2 ? two : NG == 3 ? three : four; }
// latent up (LATR_C inputs): a row over G lanes, B blocks of 32 values each: BfG<8, 1, 2> over 256 on 3 cards, <4, 3, 1> over 384 on 2, <2, 3, 1> over 192 on 4 (UpW, the walk for many rows, knows only the first)
constexpr int UP_G = form(8, 4, 8, 2), UP_B = form(3, 3, 1, 3), UP_U = form(1, 1, 2, 1), UP_F = form(1, 1, 4, 1);   // UP_F: UP_U in steps of few rows, 16 rows a warp (2 cards: 8, no registers for more; 4 cards: <2, 3, 1> has 16, <2, 3, 2> spilled 544 bytes)
static_assert(UP_G * UP_B * 32 == LATR_C, "latent up: a row's inputs");
static_assert(128 % (UP_U * 32 / UP_G) == 0 && 128 % (UP_F * 32 / UP_G) == 0, "latent up: a warp's rows lie in one piece of 128 rows, whose counter gets 128 / rpu adds (ArR)");
constexpr bool UPW_OK = UP_G == 8 && UP_B == 1 && UP_U == 2;   // the one shape that UpW walks: 3 cards
#define M5_UPG UP_G, UP_B, UP_U
#define M5_UPF UP_G, UP_B, UP_F
// CH x NW chunks of 8 blocks of 32 values: GDP wo (24 / 16 / 12 blocks on 2 / 3 / 4 cards: NW), MQA wo (64 / 48 / 32: CH, 2 warps), MTP linear (96 / 64 / 48:
// MTL_CH x MTL_NW). On 4 cards the GDP's wo has one and a half chunks: the kernels take the end of a row in the middle of a chunk (left)
constexpr int chunks_c(int values) { return (values / 32 + 7) / 8; }
constexpr int WOG_NW = chunks_c(GOR), WOM_CH = (chunks_c(HEADM * 256) + 1) / 2, MTL_NW = form(4, 4, 4, 2), MTL_CH = chunks_c(MTC) / MTL_NW;
// the GDP's wo in steps of several rows: its launch has blocks of 128 threads, 4 warps. One card's 6 chunks a tile go as 2 chunks on each of 3 warps (as the MQA's wo takes WOM_CH chunks a warp)
constexpr int WOR_CH = WOG_NW > 4 ? 2 : 1, WOR_NW = WOG_NW / WOR_CH;
static_assert(WOR_CH * WOR_NW == WOG_NW && WOR_NW <= 4, "the GDP's wo of several rows: a tile's warps fit a block of 128 threads");
static_assert(WOG_NW * 256 >= GOR && WOM_CH * 512 >= HEADM * 256 && MTL_CH * MTL_NW * 256 == MTC, "inputs of the GEMVs");
static_assert(4 * GHC <= DBS, "decay and betas of the GDP heads fit a row of ydb");
// counters of the rows of the shared w1, one per 32 rows, in slots of 32 words (sig()): how many slots (two as ever; one card: 128 counters, four)
constexpr int CPS = max_c(2, (EPC + 31) / 32);

#include "kernels/step_jobs.cuh"
#include "kernels/step_gemv.cuh"
#include "kernels/moe_keep.cuh"
#include "kernels/moe_tab.cuh"
#include "kernels/moe_promote.cuh"
#include "kernels/step_gemv_tc.cuh"
#include "kernels/step_gemv_col.cuh"
static_assert(Col<F8, 2, 6>::parts_of(EPC) <= NPS && Col<F8, 4, 8>::parts_of(DFR / 32) <= NPS, "psh holds NPS partial sums a row: the all-reduce adds no more, and part NPS would be the next row's");
static_assert(W2Shared::parts_of(EPC) == w2_shared_parts(EPC) && W2Dense::parts_of(DFR / 32) == w2_dense_parts(DFR / 32));
#include "kernels/step_gemv_rows.cuh"
#include "kernels/step_gemv_zero.cuh"
#include "kernels/step_gemv_walk.cuh"
#include "kernels/hc.cuh"
#include "kernels/exchange_ar.cuh"
#include "kernels/steer.cuh"
#include "kernels/router.cuh"
#include "kernels/moe.cuh"
#include "kernels/attention_gdp.cuh"
#include "kernels/kv.cuh"
#include "kernels/attention_indexer.cuh"
#include "kernels/attention.cuh"
#include "kernels/attention_split.cuh"
#include "kernels/attention_topk.cuh"
#include "kernels/head.cuh"
#include "kernels/head_sample.cuh"
#include "kernels/step_rows.cuh"
#include "kernels/drafter.cuh"

#ifndef M5_KERNELS_ONLY                                   // (tests/mistral5_kv_form.cu: the jobs without the launches)
static Ctl* ctl(const Card& c) { return static_cast<Ctl*>(c.ctl); }
// exact bf16 logits of all rows, without the common norm factor (--taps: step_taps.cuh)
template <int = 0> __global__ void k_tap_logits(const char* head, const bf16* x, float* out, int rows) {
    const int lane = threadIdx.x & 31, r = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (r >= rows) return;
    const float s = dot_bf(head + (size_t)r * H * 2, x, lane);
    if (lane == 0) out[r] = s;
}

// ---- the launches: what Engine::Impl leaves to the number of cards
struct CardsImpl final : Engine::Impl {
    explicit CardsImpl(const Config& c) : Impl(c) {}
    ArP ar(Card& c, int idx, const float* p0, const float* p1, const Write* w, const Read* r1, const Read* r2, bool ln);
    void gather_of(GatherP& g, const Card& c, const Layer& l) const {   // the router's job of a step: the members that GatherP has for this number of cards. A pass over the drafts has the MTP layer's experts, which stay where they are
#ifdef M5_XTAB_ON
        std::tie(g.xl, g.xe) = xhostrows(c, l);
#endif
        if (!c.pass) swaps_of(g, l);
    }
    template <class G> static void swaps_of(G& g, const Layer& l) { if constexpr (requires { g.hits; }) g.hits = l.hits, g.tie = l.tie; }
    void launch_begin(Card& c) override;
    void launch_block(Card& c, int b, int cap) override;
    void launch_end(Card& c) override;
    void rows_block(Card& c, int b, int cap) override;
    void launch_reads(Card& c, int b) override;
    void mtp_pass(Card& d, int rows, int cap, int form) override;
    void batch_pass(Card& d, int cap, bool fill) override;
    void commit_rows(Card& c, const CommitRows& r) override;
    void promote(Card& c, const PromoP& p, int pairs, int layers) override { promote_as<NG>(c, p, pairs, layers); }
    template <int C> static void promote_as(Card& c, const PromoP& p, int pairs, int layers) {
        if constexpr (shape_of(C).swaps) k_promote<C><<<(unsigned)pairs * (PROMO_B + 1) + layers, PROMO_T, 0, c.s>>>(p);
        CU(cudaGetLastError());
    }
    void head_all(Card& c, const bf16* x, const float* ss) override { k_head_all<><<<c.spread(164), 384, 0, c.s>>>(c.head.p, x, ss, VR[c.r], c.dots); CU(cudaGetLastError()); }
    void tap_logits(Card& c, float* out) override { k_tap_logits<><<<(VR[c.r] + 3) / 4, 128, 0, c.s>>>(c.head.p, c.x1, out, VR[c.r]); }
    void symbols(const bf16* img, const KvMap* km) override {
        if (img) CU(cudaMemcpyToSymbol(g_img, &img, sizeof img));
        if (km) { const KvMapOf<NG> m = km->of<NG>(); CU(cudaMemcpyToSymbol(g_kvm, &m, sizeof m)); }
    }
    void preload() override { preload_kernels(k_pf_route<NG>); }
    std::unique_ptr<PfRun> pf_run() override;
};
static_assert(sizeof(Ctl) == ctl_bytes(SPG) && sizeof(CtlHead) % 8 == 0, "the places of Ctl's members that the host knows (step_params.cuh)");
#include "step_split.cuh"
#include "step_launch.cuh"
#include "step_rows.cuh"
#include "step_pass.cuh"
#include "prefill_cards.cuh"

void CardsImpl::launch_reads(Card& c, int b) {
    launch(c, "read", 128, jobs(Ar{ar(c, 0, nullptr, nullptr, nullptr, &c.L[b].mix, blocks[b].ffn == 'E' ? &c.L[b].sc : nullptr, blocks[b].mqa)}, Ar::blocks), 0);
}
void CardsImpl::commit_rows(Card& c, const CommitRows& r) {
    CommitP p{};
    p.n = r.n;
    for (int i = 0; i < r.n; i++) p.seq[i] = r.seq[i], p.from[i] = r.from[i], p.to[i] = r.to[i];
    for (const Layer& l : c.L) if (l.S) p.l[p.layers++] = {l.S, l.y, l.ydb, l.ea, l.dt, nullptr, nullptr, nullptr, ctl(c), l.g, c.ss()};
    k_commit<><<<p.n * p.layers * Delta::blocks, Delta::WPB * 32, 0, c.s>>>(p);
    CU(cudaGetLastError());
}
std::unique_ptr<PfRun> CardsImpl::pf_run() { return std::make_unique<CardsRun>(); }
#endif
