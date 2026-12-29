// Mistral 5 device code, first part: constants, layouts, and every kernel piece whose types do not hang on the number of cards. Included by engine_base.cuh inside namespace m5, so by engine.cu and by the
// device code of each number of cards (engine_cards1.cu .. engine_cards4.cu). A kernel here is a template: it is compiled where it is launched, once. Those of a prompt that depend on the number of cards take
// it as their first argument C (launched by prefill_cards.cuh); C = 0: this form does not depend on it. The second part, the jobs of a decode step: engine_cards.cuh.
typedef unsigned long long u64;
typedef unsigned short bf16;
#define DI __device__ __forceinline__
#define HD __host__ __device__

template <int C> constexpr Shape SHAPE = C ? shape_of(C) : Shape{};   // of a kernel for C cards
#ifdef M5_XTAB                                            // test builds: 3 and 4 cards find their experts by a table of places too (engine_cards.cuh, moe_tab.cuh)
constexpr bool PLACES_TEST = true;
#else
constexpr bool PLACES_TEST = false;
#endif
constexpr bool by_place(const Shape& s) { return s.places || (PLACES_TEST && !s.swaps); }   // the routed experts lie by a table of places (not with the experts that two cards keep and swap)

enum { I8 = 0, F8 = 1, F4 = 2, BF = 3 };                 // INT8 g128 (bf16 scale), E4M3 + E8M0/32, E2M1 + E8M0/32, bf16
enum { E_RAW = 0, E_CONV = 1, E_ACT = 2 };               // GEMV epilogues: fp32; conv + SiLU; squared ReLU
enum { IN_RAW = 0, IN_RMS = 1, IN_LN = 2, IN_HEAD = 3 }; // GEMV inputs: as stored; RMS norm; LayerNorm; RMS norm per head
// per-row strides of the work vectors (elements); those that follow from the split: Shape
constexpr int RS = 3088, DBS = 160, W2S = TOPK * LAT, ISS = 16, PTS = 64 * 392;
constexpr int RREC = 16 * ARW;                           // floats of one row's residual record

#include "../../common/kernels/img_rows.cuh"           // g_img, emb_row: rows of the image table in place of token rows (ids >= kImgToken)
#include "kernels/kv_place.cuh"
#include "kernels/format.cuh"
#include "kernels/step_params.cuh"
#include "kernels/kv_codes.cuh"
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
#include "kernels/drafter_prefill.cuh"
