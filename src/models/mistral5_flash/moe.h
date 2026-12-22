#pragma once
#include "engine.h"
namespace m5 {
// Per-rank TP slice of one expert for any runtime R in 1..MAXG (including uneven TP=3: 2432, 2432, 2304):
// W1 rows [eh0, eh0 + ehr) (K = LAT), W2 input columns [eh0, eh0 + ehr) (rows LAT).
// Every rank's ehr is a multiple of 128 (and 64/32/16), and sum_r expr_of_ehr(ehr[r]) == EXPB exactly.
inline constexpr int ehr_of(int R, int r) { int o = 0, n = 0; tp_eh(R, r, o, n); return n; }
inline constexpr int eh0_of(int R, int r) { int o = 0, n = 0; tp_eh(R, r, o, n); return o; }
inline constexpr size_t w1qr_of(int ehr) { return (size_t)ehr * LAT / 2; }
inline constexpr size_t w1sr_of(int ehr) { return (size_t)ehr * LAT / 32; }
inline constexpr size_t w2qr_of(int ehr) { return (size_t)LAT * ehr / 2; }
inline constexpr size_t w2sr_of(int ehr) { return (size_t)LAT * ehr / 32; }
inline constexpr size_t expr_of(int ehr) { return (size_t)ehr * EXPB_PER_EH; }
inline constexpr size_t exp_off_of(int R, int r) { return (size_t)eh0_of(R, r) * EXPB_PER_EH; }
// host RAM holds every expert as its R rank slices back to back ([r][w1q | w1s | w2q | w2s], expr_of(ehr[r]) bytes each):
// a rank's upload is one contiguous copy, and the CPU lane reads W2 rows as R contiguous pieces
// VRAM slots in fragment order (M5_MOE_FRAG, default on): decode runs on tensor cores and reads each resident expert
// once per forward for all the rows that route to it (T <= 8)
// Column-major W2 tile layout in host RAM (M5_W2_COL, default on): 12 output tiles of 128 rows x (ehr/32) groups of 32 cols.
// Each (ot, g) tile is 2176 B (64B-aligned): 128 UE8M0 scale bytes + 32 columns x 64 bytes (1 cache line/col).
// Column c bytes [0..31]: rows [0..31] (lo) & [32..63] (hi); bytes [32..63]: rows [64..95] (lo) & [96..127] (hi).
// Exact byte parity: 12 * (ehr/32) * 2176 == 816 * ehr == w2qr_of(ehr) + w2sr_of(ehr) (0 extra bytes).
constexpr int W2C_R = 128;
constexpr int W2C_G = 32;
constexpr int W2C_NT = LAT / W2C_R;                        // 12
constexpr size_t W2C_TB = W2C_R + W2C_G * (W2C_R / 2);     // 128 + 2048 = 2176 bytes
static_assert(LAT % W2C_R == 0 && W2C_NT * W2C_TB / W2C_G == (LAT / 2) + (LAT / 32), "W2_COL exact byte match");
void k_moe_set_frag(bool on);
bool moe_frag();
void k_moe_set_w2_col(bool on);
bool moe_w2_col();
void repack_w2_slice_to_col(const uint8_t* w2q_full, const uint8_t* w2s_full, int eh0, int ehr, uint8_t* dst);
size_t moe_ws_bytes();  // decode workspace: plan, x as BF16, per-pair W2 partials
void k_moe_relayout(const uint8_t* src, uint8_t* dst, int ehr, cudaStream_t st);  // slice layout -> fragment order
void k_moe_relayout_n(const uint8_t* const* src, uint8_t* const* dst, int n, int ehr, cudaStream_t st);  // n <= 4 slices in one launch
void k_moe_decode(const float* xlat, const int* ids, const float* wts, const int8_t* fl, const int* smap, const uint8_t* pool,
                  const uint8_t* hbase, size_t exp_off, int ehr, int M, float* act, float* lat, cudaStream_t st, void* ws = nullptr);
void k_moe_set_part(int p);
void k_moe_assign(const int* ids, const int* smap, int T, int ngpu, int8_t* fl, int8_t* hfl, cudaStream_t st, void* ws = nullptr, const float* xlat = nullptr);
struct CpuJob;
// decode routing of T <= 8 rows in one kernel (fragment-order slots): top-k, the expert plan and (job != null) the CPU lane's job
void k_route_decode(const float* lg, int ldl, const float* rb, const int* steer, int T, int* ids, float* wts, const int* smap, const float* xlat, int8_t* fl,
                    int8_t* hfl, void* ws, const unsigned* dseq, int plus, int layer, int* h_ids, float* h_wts, float* h_xlat, CpuJob* job, cudaStream_t st,
                    bool jseq = false);
// the lane job of the last k_route_decode (called with jseq) from a side stream (see m5_moe.cu)
void k_publish_async(const int* ids, const float* wts, const float* xlat, const int8_t* fl, const void* ws, int T, int layer, int* h_ids, float* h_wts,
                     float* h_xlat, int8_t* h_fl, CpuJob* job, cudaStream_t st);
void k_moe_dequant(const uint8_t* slot, bf16* w1, bf16* w2, int ehr, cudaStream_t st, bool frag = false);
void k_gather_rows_bf(const float* xlat, const int* rows, int n, bf16* out, cudaStream_t st);
void k_scatter_add(const float* y, const int* rows, const float* w, int n, float* lat, cudaStream_t st);
}  // namespace m5
