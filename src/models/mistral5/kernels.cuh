// Mistral 5 device code: constants and the role pieces in their fixed order. Included once, by engine.cu, inside
// namespace m5. One launch = one k_stage kernel whose blocks run different jobs (kernels/step_jobs.cuh).
// Row dimension: every job gets `row` (the row of the step); per-row vectors sit at a fixed stride. A one-row launch
// compiles with row = 0, so the strides cost nothing. A row's result does not depend on the number of rows.
typedef unsigned long long u64;
typedef unsigned short bf16;
#define DI __device__ __forceinline__
#define HD __host__ __device__

enum { I8 = 0, F8 = 1, F4 = 2, BF = 3 };                 // INT8 g128 (bf16 scale), E4M3 + E8M0/32, E2M1 + E8M0/32, bf16
enum { E_RAW = 0, E_CONV = 1, E_ACT = 2 };               // GEMV epilogues: fp32; conv + SiLU; squared ReLU
enum { IN_RAW = 0, IN_RMS = 1, IN_LN = 2, IN_HEAD = 3 }; // GEMV inputs: as stored; RMS norm; LayerNorm; RMS norm per head
// per-row strides of the work vectors (elements)
// (cards 2 / 3 / 4: GDP norm partials of 12 / 8 / 6 heads x 16; GDP rows 9,216 / 6,144 / 4,608; router + latent rows 640 / 428 / 320; MQA heads 8 / 6 / 4; shared and dense rows 6,144 / 4,096 / 3,072; expert
// rows 2,048 / 1,376 / 1,024)
constexpr int DFR = 12288 / NG, MTC = 2 * H / NG;        // dense FFN rows per card; MTP input columns per card
constexpr int LATR_C = LAT / NG;                         // latent columns a card owns (router rows, latent up)
constexpr int GQR = GHC * GK, GOR = GHC * GV;            // GDP rows per card: of q, of the gate (= wo input); k rows 3 GQR, v rows 3 GOR
constexpr int RS = 3088, SSS = sp_up(max_c(GHC * 16, 96), 128), YS = 4 * GQR + 4 * GOR, DBS = 160, RDS = sp_up(RTRM + LATR_C, 128), XOS = HEADM * 256, ASS = DFR,
              A1S = TOPK * sp_up(ERM, 64), W2S = TOPK * LAT, ISS = 16, PTS = 64 * 392;
static_assert(YS >= HEADM * 256 + 1024 && XOS >= GOR && ASS >= ERM && LATR_C == LATR, "the vectors of the GDP, MQA and FFN blocks share their places");
// groups of heads of the split attention's partials (Attn<SP>, AttnW, MergeS): 3 cards: a group per card (6, 5, 5 heads); 2 and 4 cards: 4 groups of 4, two or one per card (Attn holds at most 6 heads)
constexpr int NGRP = ng_pick(4, 4, 3, 4);
// (yrd has 4 floats behind its last row: the router sends its values in words of three, on 2 cards two more than RDS)
// latent up (LATR_C inputs): a row over G lanes, B blocks of 32 values each: BfG<8, 1, 2> over 256 on 3 cards, <4, 3, 1> over 384 on 2, <2, 3, 1> over 192 on 4 (UpW, the walk for many rows, knows only the first)
constexpr int UP_G = ng_pick(8, 4, 8, 2), UP_B = ng_pick(3, 3, 1, 3), UP_U = ng_pick(1, 1, 2, 1), UP_F = ng_pick(1, 1, 4, 1);   // UP_F: UP_U in steps of few rows, 16 rows a warp (2 cards: 8, no registers for more; 4 cards: <2, 3, 1> has 16, <2, 3, 2> spilled 544 bytes)
static_assert(UP_G * UP_B * 32 == LATR_C, "latent up: a row's inputs");
static_assert(128 % (UP_U * 32 / UP_G) == 0 && 128 % (UP_F * 32 / UP_G) == 0, "latent up: a warp's rows lie in one piece of 128 rows, whose counter gets 128 / rpu adds (ArR)");
constexpr bool UPW_OK = UP_G == 8 && UP_B == 1 && UP_U == 2;   // the one shape that UpW walks: 3 cards
#define M5_UPG UP_G, UP_B, UP_U
#define M5_UPF UP_G, UP_B, UP_F
// GEMVs whose input depends on the split cover CH x NW chunks of 8 blocks of 32 values: GDP wo (24 / 16 / 12 blocks on 2 / 3 / 4 cards: NW), MQA wo (64 / 48 / 32: CH, 2 warps), MTP linear (96 / 64 / 48:
// MTL_CH x MTL_NW). On 4 cards the GDP's wo has one and a half chunks: the kernels take the end of a row in the middle of a chunk (left)
constexpr int chunks_c(int values) { return (values / 32 + 7) / 8; }
constexpr int WOG_NW = chunks_c(GOR), WOM_CH = (chunks_c(HEADM * 256) + 1) / 2, MTL_NW = ng_pick(4, 4, 4, 2), MTL_CH = chunks_c(MTC) / MTL_NW;
// the GDP's wo in steps of several rows: its launch has blocks of 128 threads, 4 warps. One card's 6 chunks a tile go as 2 chunks on each of 3 warps (as the MQA's wo takes WOM_CH chunks a warp)
constexpr int WOR_CH = ng_pick(2, 1, 1, 1), WOR_NW = WOG_NW / WOR_CH;
static_assert(WOR_CH * WOR_NW == WOG_NW && WOR_NW <= 4, "the GDP's wo of several rows: a tile's warps fit a block of 128 threads");
static_assert(WOG_NW * 256 >= GOR && WOM_CH * 512 >= HEADM * 256 && MTL_CH * MTL_NW * 256 == MTC, "inputs of the GEMVs");
constexpr int NPS = ng_pick(12, 8, 8, 8);                // partial sums of the shared or dense w2 (psh): 6 on two cards; one card: 11 (shared, 128 blocks of columns) and 12 (dense, 384). Asserted behind step_gemv_col.cuh
static_assert(4 * GHC <= DBS, "decay and betas of the GDP heads fit a row of ydb");
// counters of the rows of the shared w1, one per 32 rows, in slots of 32 words (sig()): how many slots (two as ever; one card: 128 counters, four)
constexpr int CPS = max_c(2, (EPC + 31) / 32);
constexpr int RREC = 16 * ARW;                           // floats of one row's residual record

#include "../../common/kernels/img_rows.cuh"           // g_img, emb_row: rows of the image table in place of token rows (ids >= kImgToken)
#include "kernels/kv_place.cuh"
#include "kernels/format.cuh"
#include "kernels/step_jobs.cuh"
#include "kernels/step_gemv.cuh"
#include "kernels/moe_keep.cuh"
#include "kernels/moe_tab.cuh"
#include "kernels/moe_promote.cuh"
#include "kernels/step_gemv_tc.cuh"
#include "kernels/step_gemv_col.cuh"
static_assert(Col<F8, 2, 6>::parts_of(EPC) <= NPS && Col<F8, 4, 8>::parts_of(DFR / 32) <= NPS, "psh holds NPS partial sums a row: the all-reduce adds no more, and part NPS would be the next row's");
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
#include "kernels/load_pack.cuh"
#include "kernels/prefill_gemm.cuh"
#include "kernels/prefill_units.cuh"
#include "kernels/prefill_gemm8.cuh"
#include "kernels/exchange_prefill.cuh"
#include "kernels/router_prefill.cuh"
#include "kernels/attention_gdp_prefill.cuh"
#include "kernels/attention_prefill.cuh"
#include "kernels/attention_select.cuh"
#include "kernels/attention_history.cuh"
#include "kernels/attention_history_list.cuh"
#include "kernels/drafter.cuh"
