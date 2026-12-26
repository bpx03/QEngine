#pragma once
#include "../../common/kernels/fzar.cuh"
// Qwen3.8-Flash-Next (qwen4_exp) decode engine for 2 or 3 GPUs: EP experts, TP GDN / QSA heads, QSA KV split by
// token position across the cards (each card owns `own` of every `period` positions), hyper-connection
// residual 4 x 2560 replicated in fp32.
#include "../../common/memory_others.h"
#include "../../common/memory_vmm.h"
#include <string>
#include <vector>
#include <array>
#include <map>
#include <deque>
#include <set>
#include <unordered_map>
#include <thread>
#include <atomic>
#include <mutex>
#include <chrono>
#include <algorithm>
#include <functional>
#include <memory>
#include <cstdio>
#include <cmath>
#include <cstdint>
#include <cstddef>
#include <cstring>
#include <cuda_fp16.h>

#include "../../common/common.h"
#include "../../common/kernels/comm.cuh"
#include "../../common/kernels/gemv.cuh"
#include "../../common/kernels/ops.cuh"
#include "format_ngram.h"  // also brings ../../common/qtypes.h (the expert / n-gram sizes below; [r5-qtypes])
#include "kv_place.h"      // [q4-ondemand]
#include "../../common/sample.cuh"
#include "../../common/head.cuh"
#include "../../common/qe_ledger.h"  // [r3-ledger]
#include "../../common/load_safetensors.h"
#include "memory_graph.h"
#include "tier_seed.h"  // [q4-ec-adapt] ec_seed::Adapt (Worker member)
#include "tier_lane.h"  // Portable hybrid AVX2 CPU cold-expert decode lane
#include "checkpoint.h"
#include <sys/stat.h>

// [q35-mtpft] tuned MTP weights over the checkpoint's (same tensor names, BF16; tools/q35_mtp_train.py): opened last
// with shadow on. FLASH_MTP_FT=<file>; default <model>/mtp_ft.safetensors when the file exists; FLASH_MTP_FT=0: off
inline void open_mtp_ft(SafeTensors& mst, const std::string& model) {
    const char* e = getenv("FLASH_MTP_FT");
    if (e && !strcmp(e, "0")) return;
    const std::string f = e && *e ? std::string(e) : model + "/mtp_ft.safetensors";
    struct stat sb;
    if (stat(f.c_str(), &sb) != 0) {
        if (e && *e) throw std::runtime_error("flash: FLASH_MTP_FT " + f + " not found");
        return;
    }
    mst.open(f, nullptr, true);
    fprintf(stderr, "[flash] MTP tuned weights: %s (FLASH_MTP_FT=0: the checkpoint's)\n", f.c_str());
}

namespace flash {
// a thread that drives the workers (the API caller in run() / each(), the rank threads): the only ones that may take
// over a worker's expert-group moves after an out-of-memory (Worker::vram_owner_here, review R5-L7)
inline thread_local bool tl_serving = false;
// [q4int2-review M8] set on the context-parallel (D3) prefill threads: a GEMM workspace OOM there drops only the C
// workers' graphs, one on a TP serving thread only the TP ranks' (the two sides launch concurrently under D3)
inline thread_local bool tl_cp_thread = false;
// [q4cp-smres] D3: SMs per card kept free of the C workers' prefill kernels while TP ranks decode (FLASH_CP_SMRES;
// 0 = off: the C workers use every SM). Default 16 (stall test 91K, 2 decoders: others' median gap 23.5 -> 15.8 ms,
// worst 128 -> 87 ms, TTFT 5.68 -> 6.4-6.55 s; 8: 19.3 ms / 6.03 s, 24: 13.2 ms / 7.58 s)
#if defined(QE_Q35) && defined(_WIN32)
// [win] WDDM: a C worker in a green-context partition next to the TP ranks' decode (collectives spinning on host flags)
// stalled the decode past the watchdog (2 decoders + a 72K D3 prompt, run 2 of 3); without the partition 3 of 3 ran
// (others' median gap ~57 ms): off by default on Windows
inline int cp_smres() { static const int k = env_int("FLASH_CP_SMRES", 0); return k; }
#elif defined(QE_Q35)
inline int cp_smres() { static const int k = env_int("FLASH_CP_SMRES", 16); return k; }
#else
inline int cp_smres() { static const int k = env_int("FLASH_CP_SMRES", 0); return k; }  // (QFN D3 is opt-in and unmeasured: off unless set)
#endif
// [q4cp-smres] time (steady clock, ms) of the last decode step / prefill batch a TP rank enqueued (graph or eager): the
// C workers keep the SMs free while it is recent. Stamped only once a C worker holds a partition (g_cp_part_live).
inline std::atomic<long long> g_tp_launch_ms{0};
inline std::atomic<bool> g_cp_part_live{false};
// [cp-pace] D3 over host memory, this prompt's batches host-paced per layer (eager; TP work runs beside them, no gate)
inline std::atomic<bool> g_cp_pace{false};
struct Xchg;  // kernels.cuh: a QSA exchange (receive buffers, flags, counters)
struct CpEnt;  // engine.cu: one buffer of the context-parallel push table
// block unions of the QSA prefill attention's row groups (kernels/prefill_quant.cuh k_qpf_union): U[g], ublk[g][QP_UMAX], um[g][QP_UMAX]
struct QpUnion {
    int* U = nullptr;
    int* ublk = nullptr;
    unsigned char* um = nullptr;
    unsigned* ctr = nullptr;  // persistent k_qsa_pfsel: [item fetch counter, exited blocks] (null: one item per block)
    int S = 0;                // its key splits
};

// [qwen4-35b] the model is a compile-time choice: QE_Q35 builds the Qwen4-35B-A3B engine (qwen4_moe: the same
// architecture with smaller dims) from these sources; without it, Qwen3.8-Flash-Next
// (model dims: H, HC, RW, LAYERS, NE, TOPK, INTER, VOCAB, NQ, NKV, HD, ROT, LNK, LNV, DK, DV, one config.h per model;
// src/models/qwen4/ is a thin model dir whose FAMILY file names this dir as its code base. This block keeps the
// line count of the dims block it replaced in the R5.2 move, so __LINE__ of the code below is unchanged; the other
// QE_Q35 branches below stay where they are used)
#ifdef QE_Q35
#include "../qwen4/config.h"
#else
#include "config.h"
#endif
constexpr int RROWS = (NE + 1 + 15) / 16 * 16;  // router logit rows: NE experts + shared_expert_gate, padded to 16 (QFN 528)
constexpr int kRtRows = 16;  // [qfn2-pf-p1] rows per routing-trace record (batched c=4 k=3 steps: 16)
constexpr int kRtRec = 4 + kRtRows * TOPK + kRtRows * NE;  // [disk-tier-r1] routing-trace record (int32 words)
// [qfn2-ecdecay-p2p review L1] largest host-backed share (per mille) over the process's ranks (from the expert budgets)
inline std::atomic<int>& ec_cold_pm_max() { static std::atomic<int> v{0}; return v; }
constexpr int KV_LAYERS = LAYERS / 4 + 1;       // full-attention (QSA) layers + the MTP layer (QFN 13)
// row stride (floats) of the DeltaNet a / b projection rows [b: vl][a: vl][pad]: the GEMV writes its whole padded output
// width (a multiple of 16), so the rows must be that wide. 2 vl is 32 / 48 on 3 / 2 cards (no pad) but 24 on 4 cards,
// where a 24-float stride let row t's 8 pad outputs land on row t + 1's first 8 b values (race)
__host__ __device__ constexpr int dn_ab_ld(int vl) { return (2 * vl + 15) / 16 * 16; }
#ifdef QE_Q35
constexpr int LOWRANK = 256, HCD_ROWS = 272, HCU_K = 256;
#else
constexpr int LOWRANK = 320, HCD_ROWS = 336, HCU_K = 384;  // Wd + 4 inject rows (pad 16), Wu K padded to g128
#endif
static_assert(HCD_ROWS == (LOWRANK + HC + 15) / 16 * 16 && HCU_K == (LOWRANK + 127) / 128 * 128, "HC dims");
constexpr int IDX_NH = 4, IDX_HD = 128, IDX_BUDGET = 2048, IDX_R = 4, IDX_TOPB = IDX_BUDGET / IDX_R;
// raw indexer keys by position mod IDX_TAIL: a verify forward writes up to MAXP rows past the accepted end, so with a
// ring of 4 the keys of a rejected row (pos + 4) overwrote the accepted ones (pos) its block still needed (the block's
// pooled key went wrong for good); 32 >= 4 + MAXP keeps every key a pooling reads
constexpr int IDX_TAIL = 32;
#ifdef QE_Q35
constexpr int PLE_LAYER = 1, PLE_HEADS = 16, PLE_DIM = 128, PLE_CONV = 4, PLE_DIL = 3, NGRAM_ROWS = 1250028;
#else
constexpr int PLE_LAYER = 1, PLE_HEADS = 16, PLE_DIM = 160, PLE_CONV = 4, PLE_DIL = 3, NGRAM_ROWS = 2500012;
#endif
static_assert(PLE_HEADS * PLE_DIM == H, "PLE: ple_embed_dim = hidden_size");
static_assert(PLE_DIM == NGRAM_DIM, "ngram_fmt.h");
#if defined(QE_Q35) && defined(QE_PFM)
constexpr int PFM = QE_PFM;            // (-DQE_PFM=n: another chunk size, experiments)
#elif defined(QE_Q35)
// [q4pf-pfm] Qwen4-35B (one card): 2048-row mixer chunks (fewer wave tails in the chunk GEMMs and DeltaNet prep, fewer
// launches): 10K 1.093 -> 0.997 s, 90K 10.53 -> 9.20 s (with [q4pf-pfm-lend]: the chunk buffers past 512 rows lent to the
// expert cache between prefills and re-seeded with the hottest host-backed groups: decode after 90K 0.94 misses / step)
constexpr int PFM = 2048;
#else
constexpr int PFM = 512;               // rows per prefill chunk
#endif
// rows of one prefill collective (all-reduce + HC on own rows + row all-gather) at most: a collective covers whole
// mixer chunks (FLASH_ARU, default 2 chunks), the MoE half runs per collective unit (prefill-r2)
constexpr int ARU_MAX = 2 * PFM;
// [qfn-p1-stage] FLASH_PF_STAGE_MIN default (Worker::pfs_min_rows): batches of >= this many rows (and 2+ mixer chunks)
// stage their host-backed expert groups by the copy engine instead of reading them zero-copy inside the MoE kernels.
// kPfStageMin (was 2048) with peer access when the ring holds every layer's host-backed groups (3 cards: appends of 1024-2047
// tokens, 90K growing conversation: pass 179-216 -> 168-169 ms; 16K: median -3.5 %; flash_run 1536 / 2047 rows -12 /
// -16 %; KV in RAM -4 %), else kPfStageMinPart (2 cards, ring short of a layer's groups: 1024 rows 398 -> 502 ms
// staged; no peer access: 200 -> 255 ms); bit-identical
constexpr int kPfStageMin = 1024, kPfStageMinPart = 2048;
// [scale-m64] rows of one forward outside prefill (batched steps: several sequences); the decode-shaped kernels (8-row
// tiles x 4, one warp lane per row in the job lists) take up to DECM rows, a batched step of DECM + 1 .. MAXM rows runs
// its weight-bound parts on the row-generic (prefill-shaped) kernels: HC pf2, row GEMMs, the gathered W4A8 MoE
constexpr int MAXM = 64;
constexpr int DECM = 32;
// em_ (host-mapped step output): [0] count, [1..] tokens, [MAXM + 1] confidence-chain drafts, [MAXM + 2 ..] lookup;
// [q4-dfl-adapt] [EM_DFLK] the DFlash2 step length the block picked, then its 7 draft confidences (float bits)
constexpr int EM_DFLK = MAXM + 2 + 32, EM_WORDS = EM_DFLK + 8;
// [qfn-ttft-seats32] sequence slots at most (FLASH_MAX_SEQS): a batched step holds <= kMaxSlots segments (one warp lane each in
// the step kernels); qe_step_batch fits them into brows_max rows ([scale-m64]), as groups when one launch would leave no draft row
constexpr int kMaxSlots = 32;  // [scale-m64] segments of a batched step: one warp lane per segment in the step kernels
// [dyn-slots-r3] lazy slot memory planned for these cards (the load fit then charges one slot's state block): FLASH_SLOT_LAZY
// (default 1), the VRAM moves on (FLASH_VRAM_ADAPT, they make room for a block), no pipeline stages, 2..64 slots, VMM with
// host chunks on every card. Worker::alloc_slots decides the same per card (a failed reserve there: that block is allocated)
// the load fit's decision (qe_create): lazy only where one charged block buys context; false: every block at load (flash_run too)
inline std::atomic<bool>& slot_lazy_flag() {
    static std::atomic<bool> f{false};
    return f;
}
// [dyn-slots-r3fix] Windows: never (the expert chunks' host side needs host-NUMA VMM chunks, a Linux driver feature; qe_create logs
// it once where lazy would have been considered)
inline bool slot_lazy_planned(const std::vector<int>& devs, bool pp, int slots) {
#ifdef _WIN32
    (void)devs, (void)pp, (void)slots;
    return false;
#else
    if (env_int("FLASH_SLOT_LAZY", 1) == 0 || env_int("FLASH_VRAM_ADAPT", 1) == 0 || pp || slots < 2 || slots > 64) return false;
    for (int d : devs)
        if (!qe_vmm::supported_host(d)) return false;
    return true;
#endif
}
// [small-vram] the sequence-slot default: FLASH_MAX_SEQS when set, else the small-card pick (flash_pp::small_card_slots,
// set once at start before any slot is sized) or the wide pick ([scale-wide]: Qwen4 2 cards 32, 1 card 24), else 16
inline int& g_slots_pick() { static int s = 0; return s; }
// [small-vram] one small card picked at start (flash_pp::small_card): the expert-cache constants of a miss-bound step
inline bool& g_small_card() { static bool b = false; return b; }
// [q4-two-small-r1] small mode that keeps DFlash2 as the default drafter (flash_pp::SmallPick::dflash, flash_pp::small_dfl)
inline bool& g_small_dfl() { static bool b = false; return b; }
// (the rule is flash_pp::dfl_default_of, unit-tested in qfn_pp_plan_unit; this header does not include exchange_pp_plan.h)
inline int dfl_default() { return g_small_card() && !g_small_dfl() ? 0 : 1; }
// [q4-two-small-r2] small mode, a load that stops before its expert groups (Worker::load_deferred_groups: the free memory at the
// budget is below the margin + the per-layer tables, so not even zero resident groups keep the margin free): the bytes it
// was short, the largest over the ranks; qe_create's retry step (small_step) lowers the context by that much and resets it
inline std::atomic<long long>& g_small_short() { static std::atomic<long long> v{0}; return v; }
// [q4-two-small-r2fix] (review L1) two small cards: a rank whose load ran out of memory raises this, and the other rank's load
// stops at its next check point (between weight layers, at alloc_state and between expert-group layers) instead of finishing a
// full load that the retry throws away; both still meet at qe_create's gate. Reset by the retry step and at each start
inline std::atomic<bool>& g_small_abort() { static std::atomic<bool> v{false}; return v; }
std::atomic<int>& rtrace_owner();
// [disk-tier-r3] the disk tier's inputs, set before the load: the model directory (the group file's default home and the
// fingerprint's files) and the host plan's RAM tier (tier_disk.h plan with the cold experts unbounded: what the host can
// pin for them; < 0: no plan, the tier only with FLASH_DISK_TIER=1) and its floor
struct DiskTierCfg {
    std::string model_dir;
    double plan_tier = -1, plan_floor = 0;
};
DiskTierCfg& disk_tier_config();
// [disk-tier-r5b] FLASH_DISK_XSTAGE (default 1): disk-mode prefill stages exactly the touched host-backed groups into a staging ring
inline bool dt_xstage_env() { static const bool b = env_int("FLASH_DISK_XSTAGE", 1) != 0; return b; }
struct DiskTier;  // tier_disk.cuh  // [disk-tier-r01fix] 1: flash_run will dump the routing trace (FLASH_RTRACE); 2: claimed by a worker
inline int max_seqs_env() { return env_set("FLASH_MAX_SEQS") || g_slots_pick() <= 0 ? env_int("FLASH_MAX_SEQS", 16) : g_slots_pick(); }
// [scale-s16] FLASH_STATE16=1: the slots' GDN recurrent state S stored as fp16 (half the bytes the batched steps
// read and write, half the per-slot memory); the workspace (single-sequence path, prefill) stays fp32: ws_copy and k_pf_swap convert; archived states keep the precision the state had ([park-lossless])
// FLASH_STATE16=2: the batched kernels store with stochastic rounding (counter hash, deterministic) instead of to nearest
// [scale-c1f16] default 1 in the Qwen4 build (fp16 slot state: 16 x 8K-token teacher-forced KL under the reorder floor),
// 0 in the Flash-Next build ([qfn-hiconc-def]: 3-card server c=32 +10.6 %, but the teacher-forced KL of fp16 slots is
// 1.0-1.4x the batch-reorder floor there, not under it; 8-pack level; and the c=1 flash_run text on 3 cards changes
// (det_tp3 md5 differs, 2 cards equal; slot count / residency alone does not change it): opt-in); FLASH_STATE16=0 turns it off
#ifdef QE_Q35
inline int state16_mode() { static const int v = std::clamp(env_int("FLASH_STATE16", 1), 0, 2); return v; }
#else
inline int state16_mode() { static const int v = std::clamp(env_int("FLASH_STATE16", 0), 0, 2); return v; }
#endif
inline bool state16_env() { return state16_mode() != 0; }
// [park-lossless] FLASH_CKPT_FP16=1 (default 0): prompt checkpoints (committed states: system end, message starts, periodic, prompt
// end) are archived with S as fp16 (fp16 slots only) and without the DFlash2 drafter's rows: smaller, so more conversations fit the
// archive; a reply that starts from a cached prompt can then differ from an uncached one. End states and parked replies stay exact
inline bool ckpt_fp16_env() { static const bool v = env_int("FLASH_CKPT_FP16", 0) != 0; return v; }  // prompt checkpoints in fp16 without the drafter rows: more conversations in the archive (default: exact)
#ifdef __CUDACC__
// [scale-s16] (round 2 review M1) fp32 -> fp16 for slot state: out-of-range values saturate at +-65504 (never inf), a NaN
// stays NaN (fminf / fmaxf alone would turn it into a finite -65504 that the non-finite guards no longer see)
__device__ __forceinline__ float s16_sat(float x) { return x != x ? x : fminf(fmaxf(x, -65504.f), 65504.f); }
#endif
// [small-vram] the card size the small-card rule sees: the device's own, or FLASH_TEST_VRAM_GB (test only: a hog-emulated
// small card on a 24 GB one, bench/vram_hog.py). (review L1) only a finite value > 0 counts, and the caller logs it
// [q4-two-small-r1fix] a list (FLASH_TEST_VRAM_GB=8,16) emulates a mixed pair: one size per card in the order of the
// engine's devices (the last one for the cards past the list)
// [q4-two-small-r2fix] (review L6) parsed once (flash_pp::parse_vram_list, engine.cu): a malformed entry is ignored (that card
// keeps its own size) and named by test_vram_log; test_vram_any(): any card emulated (the "> 0" checks and the log lines)
double test_vram_gb(int idx = 0);
bool test_vram_any();
// the start's emulation line (tag: the log prefix) with the ignored entries
void test_vram_log(const char* tag, FILE* f);
// (idx: the card's position in the engine's device list)
inline double vram_total_for_mode(double dev_total, int idx = 0) { return test_vram_gb(idx) > 0 ? test_vram_gb(idx) * 1073741824.0 : dev_total; }
constexpr int kSlotCutMax = 64;
// lone prompt batches from this many rows take the sequence-parallel trunk with P2P exchanges (FLASH_PF_SP_MIN,
// Worker::pf_sp_min; [qfn-boot-det]: 3 cards 64 tokens 36.3 vs 34.7 ms plain, 96 39.8 vs 40.9, 200 56.9 vs 64.3)
constexpr int kPfSpMin = 80;
constexpr int MAXP = 17;                // rows of a deferred-commit forward (verify: 1 + drafts); prompts use prefill()                // rows per forward (decode / verify / prefill chunks): 8-token mma tiles x 4
constexpr float EPS = 1e-6f;
constexpr double THETA = 1e7;
constexpr int EOS = 248044;
constexpr int IMAGE_PAD = 248056;  // <|image_pad|>: what the n-gram embedding (PLE) and the lookup see of an image row
inline int dev_tok(int t) { return t >= kImgToken ? IMAGE_PAD : t; }

// per-slot state pointer tables of the batched steps: S, conv history / pending, recurrence pending, PLE history /
// pending, indexer key ring
enum { TB_S = 0, TB_CH, TB_CP, TB_RP, TB_PH, TB_PP, TB_IT, TB_N };

// activation steering arguments of a kernel (see k_steer, kernels.cuh)
struct SteerArg {
    const float* w = nullptr;    // [vectors][2 modes][LAYERS][H]
    const float* dw = nullptr;   // [vectors][2 modes][LAYERS][HC][HCD_ROWS]
    const int* sl = nullptr;     // per slot {vector (-1 off), mode, lo, hi}
    const float* sc = nullptr;   // per slot scale
    const int* rslot = nullptr;
    int li = -1;  // layer whose output is steered (-1: none)
};

// KV streaming (FLASH_KV_STREAM, kernels.cuh k_kv_need): host rows of a layer's K / V + its page table
struct KvMap {
    const int* pt = nullptr;
    uint8_t *hk = nullptr, *hv = nullptr;
    float *hks = nullptr, *hvs = nullptr;
};
// multimodal RoPE tables of one worker, an argument of every kernel that rotates (rope_freq, kernels/attention_rope.cuh)
struct MmPos {
    const int* cur = nullptr;  // [2] bound slot, its shift
    const int* del = nullptr;  // [slots] shift
    const int* tab = nullptr;  // [3 + 3 * rows]: rows, first cache index, slot (-1: none), then (t, h, w) per row
};
// a layer's block cache (VRAM) and its residency state
struct KvPool {
    int* pt = nullptr;                 // [logical blocks]
    unsigned long long* st = nullptr;  // [P]
    unsigned* ctl = nullptr;           // [0] call id, [1] clock hand, [2] finished blocks of the call, [3] misses, [4] fallbacks, [5] hits, [6] usable blocks
    int P = 0;
    uint8_t *kc = nullptr, *vc = nullptr;  // device block rows
    float *ks = nullptr, *vs = nullptr;
    KvMap m;
    int k4 = 0;  // rows in the 4-bit format (kv4_mode)
};
constexpr bool kKvRamDefault = false;  // FLASH_KV default (ram | vram)
bool kv_ram_mode();          // FLASH_KV / FLASH_KV_STREAM
long long kv_ram_tokens();   // FLASH_KV_RAM_TOKENS
// Process-level CLI overrides for flash_w8_run (no setenv(), thread-safe before Worker creation; < 0 = read env var)
void set_cli_kv_ram(int v);
void set_cli_kv_ram_tokens(long long tokens);
void set_cli_kv_fmt(int v);           // 1 = int8, 0 = fp8
void set_cli_ngram_pin(int v);        // 1 = RAM pinned, 0 = NVMe/page-cache staged
void set_cli_pf_warm(int v);          // FLASH_PF_WARM: prefill-driven expert cache warmup
void set_cli_pf_warm_cap(int v);      // FLASH_PF_WARM_CAP
void set_cli_pf_warm_min_hit(int v);  // FLASH_PF_WARM_MIN_HIT
void set_cli_pf_warm_sync(int v);     // FLASH_PF_WARM_SYNC
void set_cli_ec_pf(int v);            // FLASH_EC_PF: next-layer lookahead expert prefetch
void set_cli_ec_mult(int v);          // FLASH_EC_MULT: multiplicity-weighted EC scoring
void set_cli_ec_copies(int v);        // FLASH_EC_COPIES
void set_cli_ec_copies_b(int v);      // FLASH_EC_COPIES_B
void set_cli_mtp_conf(int v);         // FLASH_MTP_CONF
void set_cli_mtp_kmin(int v);         // FLASH_MTP_CONF_KMIN
void set_cli_mtp_kmax(int v);         // FLASH_MTP_CONF_KMAX
void set_cli_mtp_tau(float v);        // FLASH_MTP_TAU
void set_cli_check_pool(int v);       // FLASH_CHECK_POOL
void set_cli_pcie_bal(int v);         // FLASH_PCIE_BAL: concurrent H2D PCIe-balanced expert split
void set_cli_kv_dec_blocks(int v);    // FLASH_KV_CACHE_DEC_BLOCKS: decode KV block-cache cap
void set_cli_kv_idle_s(double v);     // FLASH_KV_CACHE_IDLE_S: idle cooldown before trimming KV cache
void set_cli_idx_tc_dec(int v);       // FLASH_IDX_TC_DEC: tensor-core BF16 hi+lo decode indexer
void set_cli_mtp_win(int v);          // FLASH_MTP_WIN: MTP recent-window QSA tokens (0 = full)
void set_cli_idx_lend(int v);         // FLASH_IDX_LEND: lend upper iscore_/isel_ rows to EC during decode
void set_cli_disk_pause(int v);       // FLASH_DISK_PAUSE_BUSY: pause .qfk disk writes while decoding
void set_cli_kv_pf_expand(int v);     // FLASH_KV_PF_EXPAND_TOKS: min new prefill tokens to expand KV block cache (0 = legacy 256)
void set_cli_kv_ec_restore(int v);    // FLASH_KV_EC_RESTORE: immediately restore/reseed streaming-KV EC slots on decode
void set_cli_cpu_lane(int v);         // FLASH_CPU_LANE: -1=auto, 0=off, 1=on
void set_cli_cpu_threads(int v);      // FLASH_CPU_THREADS: 0=auto
void set_cli_cpu_pct(int v);          // FLASH_CPU_PCT: % of cold groups offloaded to CPU (single-seq)
void set_cli_cpu_pct_b(int v);        // FLASH_CPU_PCT_B: % of cold groups offloaded to CPU (batched)
void set_cli_cpu_min_cold(int v);     // FLASH_CPU_MIN_COLD: min cold misses per rank/layer to offload
void set_cli_cpu_max_single(int v);   // FLASH_CPU_MAX_SINGLE: max cold groups/rank on single-seq decode (0=uncapped)
void set_cli_cpu_pin(int v);          // FLASH_CPU_PIN: pin TP GPU + CPU lane threads 1:1 (default 1)
void set_cli_os_cpus(int v);          // FLASH_OS_CPUS: reserved unpinned OS cores (-1 = auto)
void set_cli_cpu_isa(int v);          // FLASH_CPU_ISA: 0=auto, 1=avx2, 2=scalar
void set_cli_ar_host_fast(int v);     // FLASH_AR_HOST_FAST: single-flag zero-storm host-RAM allreduce (default 1)
void set_cli_ec_adapt(int v);         // FLASH_EC_ADAPT: adaptive expert-cache admission rate (default 1 on Linux)
void set_cli_cpu_pcie_aware(int v);   // FLASH_CPU_PCIE_AWARE: PCIe-aware per-rank CPU offload policy (default 1)
void set_cli_kv_pf_mid_blocks(int v); // FLASH_KV_PF_MID_BLOCKS: mid-turn streaming-KV prefill block cap (default 4096)
void set_cli_idx_lend_sub(int v);     // FLASH_IDX_LEND_SUB: MAXM-row QSA sub-chunking to avoid bt evictions on <=base turns
void set_cli_cpu_m1_first(int v);     // FLASH_CPU_M1_FIRST: offload single-row (m=1) cold experts to CPU first
void set_cli_cpu_btouch(int v);       // FLASH_CPU_BTOUCH: Phase-1 barrier pre-touch of Phase-2 down_proj tiles (default 0)
bool ngram_pin_on();
bool pf_warm_on();
int pf_warm_cap();
int pf_warm_min_hit();
bool pf_warm_sync();
bool ec_pf_on(bool def = true);
bool ec_mult_on(bool def = false);
int cli_ec_copies();
int cli_ec_copies_b();
int cli_mtp_conf();
int cli_mtp_kmin();
int cli_mtp_kmax();
float cli_mtp_tau();
bool check_pool_on();
bool pcie_bal_on();
int kv_cache_dec_blocks(int kvs_P);
double kv_cache_idle_s();
bool idx_tc_dec_on();
int mtp_win_tokens();
bool idx_lend_on();
bool disk_pause_busy_on();
int kv_pf_expand_toks();
bool kv_ec_restore_on();
int cpu_lane_mode();
int cpu_threads_opt();
int cpu_pct_opt();
int cpu_pct_b_opt();
int cpu_min_cold_opt();
int cpu_max_single_opt();
bool cpu_pin_on();
int os_cpus_opt();
int cpu_isa_opt();
bool ar_host_fast_on();
int cli_ec_adapt();
bool cpu_pcie_aware_on();
int kv_pf_mid_blocks();
bool idx_lend_sub_on();
bool cpu_m1_first_on();
bool cpu_btouch_on();

// Dedicated no-P2P / host-collective single-flag BF16 allreduce ring (zero thread-storm, cache-line separated flags)
static constexpr int kFastArSlots = 4;
static constexpr int kFastArMaxRanks = 4;
static constexpr size_t kFastArStrideU32 = (size_t)DECM * (H / 2);  // DECM * H * 2B in uint32_t units (16B/64B aligned)
struct alignas(64) HostFastAr {
    alignas(64) uint32_t data[kFastArSlots][kFastArMaxRanks][kFastArStrideU32];
    alignas(64) uint32_t flags[kFastArSlots][kFastArMaxRanks * 16];  // separate 64B cache line per rank
};
// KV cache format (FLASH_KV_BITS / FLASH_KV_FMT, resolved once, load.cuh): FP8 (default for INT4 checkpoints),
// symmetric per-(row, head) INT8 (default for W8A16 checkpoints, or FLASH_KV_FMT=int8; 256 signed int8 bytes +
// 1 float scale = 1,040 B/tok/QSA-layer, zero FP8/FP4 anywhere), or 4-bit (FLASH_KV_BITS=4, [qfn-kv4-real]).
// 4-bit: 128 bytes of nibbles per (row, kv head) (byte i = code of dim 2i | code of dim 2i + 1 << 4, value (code - 7.5) x scale)
// and 8 fp16 group scales (dims 32 g .. 32 g + 31) in the 4 floats of the scale arrays; q / K / V rotated by a randomised
// 256-point Hadamard at the write (kv4_fwht), the attention output rotated back in the combine kernels.
int kv_fmt_env();  // FLASH_KV_FMT: 1 = int8, 0 = fp8, -1 = auto (int8 for WeightFormat::Int8, fp8 otherwise)
bool kv4_mode();
inline bool kv_int8_for(WeightFormat fmt) {
    if (kv4_mode()) return false;
    const int f = kv_fmt_env();
    return f >= 0 ? (f != 0) : (fmt == WeightFormat::Int8);
}
inline size_t kv_hb() { return kv4_mode() ? HD / 2 : HD; }  // K (or V) bytes of one (row, kv head)
inline size_t kv_sf() { return kv4_mode() ? 4 : 1; }        // scale floats of one (row, kv head)
// one KV layer, one token (both kv heads, K + V + scales): 1,040 B (FP8) / 576 B (4-bit)
inline double kv_layer_tok_bytes() { return (double)NKV * 2 * (kv_hb() + 4 * kv_sf()); }
// host RAM per token of the FLASH_KV=ram pool: KV_LAYERS (Flash-Next 13, Qwen4 11) x 1,040 / 576 B, for the whole machine
inline double kv_ram_tok_bytes() { return (double)KV_LAYERS * kv_layer_tok_bytes(); }
// the pool the host-RAM plan gives (tokens, memory_budget.h; < 0: FLASH_KV_RAM_TOKENS as asked); set before the Workers are made
void set_kv_ram_plan(long long tokens);
extern LoadDrop g_load_drop;  // load-time page cache of the layer files (load_safetensors.h), set up by qe_create
long long kv_ram_plan();
// YaRN RoPE scaling (opt-in; model card: rope_type yarn, factor 4.0, original_max_position_embeddings 262144):
// FLASH_YARN=<factor> (0 / 1: off), else the factor the caller set for a context above the native one (context /
// 262,144; set_yarn_factor before the Workers are made). Contexts above 262,144 need FLASH_KV=ram.
constexpr int NATIVE_CTX = 262144;
// [q35-ctx-1m] positions the model is trained for without scaling: Qwen4-35B-A3B is native to 1,048,576
// (max_position_embeddings, rope_type default, model card "1,048,576 natively"): contexts up to it need neither YaRN nor
// FLASH_KV=ram (the 2-card KV pool in VRAM holds them); Flash-Next: 262,144 (above: the YaRN opt-in)
#ifdef QE_Q35
constexpr int MODEL_CTX = 1048576;
#else
constexpr int MODEL_CTX = NATIVE_CTX;
#endif
// [q35-ctx-1m] the D3 C workers' context (FLASH_CP_MAX_CTX, default 262,144, at least 8192, at most the server's): their
// band in the TP KV arrays holds K / V for that many positions (262,144: 4.1 GB per card; 524,288 needed 7.1 GB, more
// than the 5.4 GB arrays of 24 GB cards: the load ran out of memory). Longer prompts prefill TP2 (flash_run: refused)
long long cp_ctx_of(long long ctx);
void set_yarn_factor(double f);
// host memory the engine will register after load (the archive + pinned-prefix budget, issue #3): its GPU mappings
// cost FLASH_PIN_VRAM_MB_PER_GB (2.0, measured: 4 KB GPU pages, THP or not) per GB on every card, charged to the
// expert budget at load (the qe_create path sets it; flash_run has no archive)
void set_host_reg_plan(double bytes);
// [q4-two-small-r2fix] (review M2) the expert budget's margin (MB) of TP rank `at` (or, pipeline stages, card `at`) as
// Worker::load_margin computes it at the load (FLASH_EC_MARGIN_MB of that rank, the host-registration charge of the plan set
// above, the graph room): the small-mode fit plans what exceeds its calibrated margin before the load
double load_margin_total_mb(int at);
// the host -> card link (bytes / s; the slowest card): measured once before the workers load (probe_host_link), or the
// slow-link emulation's rate (FLASH_TEST_LINK_HOST). 2 cards restage their host-backed experts every prefill pass
// (14-16 GB per card): on a slow link (< FLASH_PFB_SLOW_GBPS, default 8) the big batches default to 16384 rows
// (FLASH_PFB_BIG; fewer passes)
double probe_host_link(const std::vector<int>& devs);
std::vector<double> probe_host_links_concurrent(const std::vector<int>& devs);
std::vector<double> pcie_balanced_weights(const std::vector<int>& devs, const std::vector<double>& bw_conc, int max_ctx, WeightFormat fmt);
void set_pcie_bw_conc(const std::vector<double>& bw);
std::vector<double> pcie_bw_conc();
void set_host_link_gbps(double gbps);
double host_link_gbps();
long long oom_reserve_mb();  // FLASH_OOM_RESERVE_MB (64), 0 = off
double yarn_factor();        // 0: off
// ranks: 2, 3 or 4 (every split below divides: 24 QSA q heads, 48 DeltaNet value / 16 key heads, 512-position KV
// ownership per period of 512 x ngpu positions), or 1: a pipeline stage (FLASH_PAR=pp / pp_prefill, exchange_pp_plan.h) that
// holds whole layers [l0, l1) of the trunk; its collectives are local and its exchanges no-ops. PP x TP
// (FLASH_PAR=pptp): a pipeline stage of 2 or 3 ranks, each holding its TP slice of the stage's layers [l0, l1).
// tensor-parallel ranks at most: the comm layer's per-rank arrays (Comm::dev[4], pull mask 4 bits per rank) and the
// QSA / row exchanges hold 4
constexpr int kMaxTp = 4;
static_assert(sizeof(((Comm*)nullptr)->dev) / sizeof(int) >= kMaxTp, "Comm holds kMaxTp ranks");
// (issue #157) every per-rank array of the exchange kernels and their argument structs (Xchg, RowAg, AckP, FlagP,
// QllSend, PllSend, k_qsa_comb2_ll's shared records) is sized by this, never by a literal: k_qsa_comb2_ll's literal
// pr[4] overflowed on a 6-rank fork that raised kMaxTp. = kMaxTp; QE_XCHG_RANKS raises it only for the kernel unit test
// tests/xchg_ranks_unit.cu (5..8 ranks on one card, no engine)
#ifndef QE_XCHG_RANKS
#define QE_XCHG_RANKS kMaxTp
#endif
constexpr int kXchgRanks = QE_XCHG_RANKS;
static_assert(kXchgRanks >= kMaxTp, "the exchange structs hold kMaxTp ranks");
// the C API's FLASH_PAR=pp start-up: device lookup drafts off in this process (not on the stages)
extern std::atomic<bool> g_lookup_off;

struct Plan {
    int rank = 0, ngpu = 3;
    // pipeline stage (ngpu == 1): trunk layers [l0, l1), stage `stage` of `nstage`. The first stage (l0 == 0) embeds
    // the tokens, the last (l1 == LAYERS) runs the final mixer, lm_head and the MTP block; the others take the residual
    // rows of the previous stage and hand theirs to the next (Worker::pp_io). TP plans: [0, LAYERS), 1 stage.
    int l0 = 0, l1 = LAYERS, stage = 0, nstage = 1;
    int wid = -1;  // pipeline worker index (every rank of every stage, in order; watchdog identity), -1: TP rank
    int max_seqs = 0;  // sequence slots of this worker, 0: FLASH_MAX_SEQS (max_seqs_env: 16 or the start-up pick)
    bool first() const { return l0 == 0; }
    bool last() const { return l1 == LAYERS; }
    bool pp() const { return nstage > 1; }
    std::vector<int> gcard;  // expert group (e * NGRP + g, e = NE the shared expert) -> card
    int v0 = 0, v1 = 0;     // DeltaNet value heads
    int k0 = 0, k1 = 0;     // DeltaNet key heads used by them
    int q0 = 0, q1 = 0;     // QSA q heads whose gate / o_proj live here (the q part of all 24 heads is everywhere)
    int voc0 = 0, voc1 = 0; // lm_head rows
    int period = 1536, own0 = 0, own = 512;  // KV positions p with (p % period) in [own0, own0 + own)
};
// weights: relative share of expert groups per card (e.g. 176,160,176)
std::vector<Plan> make_plan(int ngpu, const std::vector<double>& group_weights);
// pipeline stages: one 1-rank plan per stage, stage s holding trunk layers [bounds[s], bounds[s + 1]) (exchange_pp_plan.h);
// tps (PP x TP): the ranks of every stage (empty: 1 each); the plans come stage by stage, rank by rank
std::vector<Plan> make_stage_plans(const std::vector<int>& bounds, const std::vector<int>& tps = {});
// default expert-group weights for ngpu cards (equal; heterogeneous PCIe / VRAM rigs are balanced dynamically)
std::vector<double> default_group_weights(int ngpu);
// Portable multi-socket NUMA placement with FLASH_NUMA_INTERLEAVE=0 opt-out and actionable Docker seccomp guidance
void qfn_numa_place(void* p, size_t n, const std::vector<int>& want);
// Exact RLIMIT_MEMLOCK startup pre-check (warns whenever a required pinned total exceeds rlim_cur)
void check_memlock_limit(size_t need, const char* what);
// Cleanly disables any partially enabled P2P peer mappings when comm_enable_p2p fails mid-way
void rollback_partial_p2p(const std::vector<int>& devs);
// local expert groups of a card under a plan (the shared expert's included): bound of its MoE job lists
int plan_groups(const Plan& p);
// TP ranks per card before the workers are made (a card listed twice: green contexts split its SMs between them)
void set_card_ranks(const std::vector<int>& devs);

struct HcW {     // one hyper-connection read: Wd (+ inject rows) and Wu, INT8 g128
    W8 down, up;
    W16 down16, up16;       // debug precision switch FLASH_HC16=1 (bf16 weights)
    // fused path (default): down with the norm weight folded in (W8, K = 10240), up permuted + INT8 g64
    W8 fd;
    uint4* uq = nullptr;
    __half* us = nullptr;
    bf16* norm = nullptr;   // hc_norm weight [10240] (applied as 1 + w)
    bool inject = true;
};
// Experts are split TP-wise in 128-wide groups of the intermediate dimension (NGRP = INTER / 128 per expert, the shared
// expert is expert NE: Flash-Next 5 groups, shared expert 512; QE_Q35 (Qwen4-35B-A3B) 4 groups, shared expert 256): a
// group is gate_up rows [gate 128g.. | up 128g..] (256 rows, GLU-interleaved per 16-row tile, K = H) + down columns
// [H x 128]. Groups are spread over the cards by a placement table (balanced load; the
// desktop card gets fewer), partial sums go into the layer's all-reduce.
constexpr int GRP = 128, NGRP = INTER / GRP;
// router / job kernels: one thread per expert, NWE warps (QFN 16); k_route2 merges NWE x TOPK warp candidates, RL2 per lane
constexpr int NWE = NE / 32, RL2 = NWE * TOPK / 32;
static_assert(NE % 32 == 0 && (NWE * TOPK) % 32 == 0, "router: whole warps of experts, whole candidate lanes");
static_assert(NE >= DECM * TOPK, "k_jobs: thread e < m x TOPK reads one (row, k) selection (m <= DECM: more rows take the gathered MoE)");
constexpr size_t GG_Q = qtypes::code_bytes(qtypes::QT_INT4_G128, (size_t)2 * GRP * H), GG_S = qtypes::scale_bytes(qtypes::QT_INT4_G128, (size_t)2 * GRP * H);
constexpr size_t GD_Q = qtypes::code_bytes(qtypes::QT_INT4_G128, (size_t)H * GRP), GD_S = qtypes::scale_bytes(qtypes::QT_INT4_G128, (size_t)H * GRP);
// [q35-int6] INT6 high-bit planes behind the INT4 group bytes (QE_Q35 checkpoints only; the offsets are build-independent
// so the WF 4 kernel code compiles in every build, only QE_Q35 instantiates it)
constexpr size_t GRP_BYTES4 = GG_Q + GG_S + GD_Q + GD_S;
template<int Bits> struct ExpertLayout {
    static_assert(Bits == 4 || Bits == 8);
    static constexpr size_t gate_q = (size_t)2 * GRP * H * Bits / 8;
    static constexpr size_t gate_s = GG_S;
    static constexpr size_t down_q = (size_t)H * GRP * Bits / 8;
    static constexpr size_t down_s = GD_S;
    static constexpr size_t gs = gate_q;
    static constexpr size_t dq = gs + gate_s;
    static constexpr size_t ds = dq + down_q;
    static constexpr size_t bytes = ds + down_s;
};
static_assert(ExpertLayout<4>::bytes == GRP_BYTES4);
#ifndef QE_Q35
static_assert(ExpertLayout<8>::bytes == 998400);
#endif
constexpr size_t GRP_BYTES8 = ExpertLayout<8>::bytes;
inline double weight_group_bytes(WeightFormat f) { return f == WeightFormat::Int8 ? (double)GRP_BYTES8 : (double)GRP_BYTES4; }
inline size_t group_bytes(WeightFormat f) { return f == WeightFormat::Int8 ? GRP_BYTES8 : GRP_BYTES4; }
constexpr size_t GG_H = qtypes::code_bytes(qtypes::QT_INT6_G128, (size_t)2 * GRP * H) - GG_Q, GD_H = qtypes::code_bytes(qtypes::QT_INT6_G128, (size_t)H * GRP) - GD_Q;
constexpr size_t I6_GH_OFF = GRP_BYTES4;             // gate_up high bits: from the group start (= MoeJob::gq)
constexpr size_t I6_DH_OFF = GD_Q + GD_S + GG_H;     // down high bits: from MoeJob::dq (= start + GG_Q + GG_S)
constexpr size_t GRP_BYTES6 = GRP_BYTES4 + GG_H + GD_H;
inline size_t g_grp_bytes = GRP_BYTES4;
#if defined(__CUDACC__) && defined(QE_FLASH_DEV_TU)
static __constant__ size_t c_grp_bytes = GRP_BYTES4;
#endif
#if defined(__CUDA_ARCH__) && defined(QE_FLASH_DEV_TU)
#define GRP_BYTES (c_grp_bytes)
#else
#define GRP_BYTES (g_grp_bytes)
#endif
constexpr int MAXJOB = 896;              // job lists: at least this (3 cards: >= the groups of any card, 2565 x 0.34 + margin);
                                         // a card with more local groups (2 cards: ~1283) sizes them by plan_groups
constexpr int PF_SHJ = 64;               // prefill: rows per shared-expert job (the shared expert sees every row)
constexpr int MAXJOB_PF = 3072;  // prefill jobs: (expert, 64-row chunk, local group) <= 896 + 2 x rows x 11 / 64 (4096 rows)
struct MoeJob {            // device descriptor of one local expert group
    const uint4* gq; const __half* gs;
    const uint4* dq; const __half* ds;
};
// Dynamic expert cache (cold groups, see Worker::ec_*): the kernels resolve a cold local group ci (gmap index >= ndev)
// through a device pointer table, entry = device slot address, or host-mapped address | 1 (served zero-copy over
// PCIe); every read sets touch[ci] (host-mapped bytes: the host sees which cold groups each launch used).
// [disk-tier-r3] the disk tier's absent cold-table entry (tier_disk.cuh): bit 62, the group's index j in its layer's cold list
// << 2, bit 1 (bit 0 clear: not a host address). [disk-tier-r5] here: the staging ring's tables use it too
constexpr uintptr_t kDtAbsent = (uintptr_t)1 << 62;
__host__ __device__ __forceinline__ uintptr_t dt_absent(int j) { return kDtAbsent | ((uintptr_t)j << 2) | 2; }
__host__ __device__ __forceinline__ bool dt_is_absent(uintptr_t p) { return (p >> 62) & 1; }
struct ColdTab {
    const uintptr_t* ptr = nullptr;
    unsigned char* touch = nullptr;
    __host__ __device__ ColdTab(std::nullptr_t = nullptr) {}
    __host__ __device__ ColdTab(const uintptr_t* p, unsigned char* t) : ptr(p), touch(t) {}
};
#ifdef __CUDACC__
template<int Bits>
__device__ __forceinline__ const char* grp_ptr_b(const char* groups, int li, int ndev, const ColdTab& ct, unsigned* coldcnt,
                                                 uint8_t mult = 1) {
    if (li < ndev) return groups + (size_t)li * ExpertLayout<Bits>::bytes;
    const int ci = li - ndev;
    const uintptr_t p = ct.ptr[ci];
    ct.touch[ci] = mult ? mult : (uint8_t)1;
    if ((p & 1) && coldcnt) atomicAdd(coldcnt, 1u);
    return reinterpret_cast<const char*>(p & ~(uintptr_t)1);
}
#ifdef QE_FLASH_DEV_TU
__device__ __forceinline__ const char* grp_ptr(const char* groups, int li, int ndev, const ColdTab& ct, unsigned* coldcnt,
                                               uint8_t mult = 1) {
    if (li < ndev) return groups + (size_t)li * GRP_BYTES;
    const int ci = li - ndev;
    const uintptr_t p = ct.ptr[ci];
    ct.touch[ci] = mult ? mult : (uint8_t)1;
    if ((p & 1) && coldcnt) atomicAdd(coldcnt, 1u);
    return reinterpret_cast<const char*>(p & ~(uintptr_t)1);
}
#endif
#endif
// [q35-nf4] checkpoint format "nf4" (Qwen4 build only, tools/q35_nf4_build.py): routed experts NF4 (same group bytes,
// kernels WF 1, gemv_h16.cuh xh_dequant_nf4) and the shared expert INT8 g128 from its BF16 tensors at load. An INT8
// shared-expert group is one record of SH8_BYTES in the W8 layout (gate_up 256 GLU-interleaved rows x H, then down
// H x 128; bf16 scales), outside the group array; the layer's gmap carries NGRP record pointers after its (NE + 1) x NGRP
// entries (null: the shared group is INT4 in its slot), and the job builders point a shared job at the record with bit 0
// of gq set (the WF 1 kernels take the INT8 path for such a job; INT4 / MTP layers never see the bit)
#ifdef QE_Q35
constexpr size_t SH8_GQ = qtypes::code_bytes(qtypes::QT_INT8_G128, (size_t)2 * GRP * H), SH8_GS = qtypes::scale_bytes(qtypes::QT_INT8_G128, (size_t)2 * GRP * H);
constexpr size_t SH8_DQ = qtypes::code_bytes(qtypes::QT_INT8_G128, (size_t)H * GRP), SH8_DS = qtypes::scale_bytes(qtypes::QT_INT8_G128, (size_t)H * GRP);
constexpr size_t SH8_BYTES = SH8_GQ + SH8_GS + SH8_DQ + SH8_DS;
constexpr int kSh8Off = ((NE + 1) * NGRP + 1) & ~1;  // ints of gmap before the record pointers (8-byte aligned)
constexpr size_t kGmapBytes = (size_t)kSh8Off * 4 + (size_t)NGRP * 8;
#else
constexpr size_t kGmapBytes = (size_t)(NE + 1) * NGRP * 4;
#endif
#ifdef __CUDACC__
__device__ __forceinline__ void sh8_fix(MoeJob& jb, const int* gmap, int g) {
#ifdef QE_Q35
    const char* p = reinterpret_cast<const char* const*>(gmap + kSh8Off)[g];
    if (p) {
        jb.gq = reinterpret_cast<const uint4*>(reinterpret_cast<uintptr_t>(p) | 1);
        jb.gs = reinterpret_cast<const __half*>(p + SH8_GQ);
        jb.dq = reinterpret_cast<const uint4*>(p + SH8_GQ + SH8_GS);
        jb.ds = reinterpret_cast<const __half*>(p + SH8_GQ + SH8_GS + SH8_DQ);
    }
#else
    (void)jb; (void)gmap; (void)g;
#endif
}
// the job of local group li (device slot or cold entry); shg >= 0: the shared expert's group shg, whose INT8 record
// (QE_Q35, [q35-nf4]) is taken first: such a group has no slot and no cold entry (its gmap entry is only the ">= 0 =
// local" marker), so the slot path and the cold table (touch / coldcnt) are never visited for it
#ifdef QE_FLASH_DEV_TU
__device__ __forceinline__ MoeJob grp_job(const char* groups, int li, int ndev, const ColdTab& ct, unsigned* coldcnt,
                                          const int* gmap = nullptr, int shg = -1, uint8_t mult = 1) {
    MoeJob jb;
#ifdef QE_Q35
    if (shg >= 0 && reinterpret_cast<const char* const*>(gmap + kSh8Off)[shg]) {
        sh8_fix(jb, gmap, shg);
        return jb;
    }
#else
    (void)gmap; (void)shg;
#endif
    const char* b = grp_ptr(groups, li, ndev, ct, coldcnt, mult);
    jb.gq = reinterpret_cast<const uint4*>(b);
    if (GRP_BYTES == GRP_BYTES8) {
        jb.gs = reinterpret_cast<const __half*>(b + ExpertLayout<8>::gs);
        jb.dq = reinterpret_cast<const uint4*>(b + ExpertLayout<8>::dq);
        jb.ds = reinterpret_cast<const __half*>(b + ExpertLayout<8>::ds);
    } else {
        jb.gs = reinterpret_cast<const __half*>(b + GG_Q);
        jb.dq = reinterpret_cast<const uint4*>(b + GG_Q + GG_S);
        jb.ds = reinterpret_cast<const __half*>(b + GG_Q + GG_S + GD_Q);
    }
    return jb;
}
#endif
template<int Bits>
__device__ __forceinline__ MoeJob grp_job_b(const char* groups, int li, int ndev, const ColdTab& ct, unsigned* coldcnt,
                                            uint8_t mult = 1) {
    MoeJob jb;
    const char* b = grp_ptr_b<Bits>(groups, li, ndev, ct, coldcnt, mult);
    jb.gq = reinterpret_cast<const uint4*>(b);
    jb.gs = reinterpret_cast<const __half*>(b + ExpertLayout<Bits>::gs);
    jb.dq = reinterpret_cast<const uint4*>(b + ExpertLayout<Bits>::dq);
    jb.ds = reinterpret_cast<const __half*>(b + ExpertLayout<Bits>::ds);
    return jb;
}
#endif
struct PfJob {             // prefill: one local expert group and its rows [off, off + n) of the token / weight lists
    MoeJob w;
    int off, n;
    int aoff;              // its rows of the activation buffer (each group of an expert has its own)
    int ng;                // first job of an expert: its local groups (consecutive jobs), else 0
};
struct Layer {
    bool here = true;      // the layer lives on this worker (pipeline stages hold a range of layers; the rest stay empty)
    bool full = false;
    HcW hca, hcm;
    // DeltaNet
    W4 dn_in, dn_out;      // in rows [q kl*128][k kl*128][v vl*128][z vl*128]
    W8 dn_in8, dn_out8;    // the same as INT8 g128 at load, used instead of W4 when the checkpoint carries the BF16
                           // tensors (in_proj_qkv + in_proj_z / out_proj ".weight", qfn-quant precision choice)
    W16 dn_ab;             // rows [b vl][a vl], zero-padded to dn_ab_ld(vl) rows (the output row stride)
    bf16* conv_w = nullptr;  // [ch][4]
    float *A = nullptr, *dtb = nullptr;
    bf16* dn_norm = nullptr;
    float* S = nullptr;    // state [vl][128][128] fp32 (k-major: S[k][v])
    float* conv_hist = nullptr;  // [3][ch] last committed inputs of the conv
    float* conv_pend = nullptr;  // [MAXM][ch] inputs of the last forward (deferred commit)
    float* rec_pend = nullptr;   // [2][MAXM][vl][DREC] recurrence inputs of the last forward
    // QSA
    W8 qkv, o;             // INT8; qkv rows [q 24 heads x 256][gate local heads x 256][k 2 x 256][v 2 x 256]
    W8 qx;                 // FLASH_QX_LOCAL: q rows of the peers' heads (owners ascending), prefill q without the exchange
    W4 qkv4, o4, qx4;      // [q35-i4a-qsa] the same rows as INT4 g128 when the checkpoint carries q/k/v/o_proj packed
                           // (opt-in checkpoint); qkv / o / qx then hold only n / k (q null): qsa_proj / qsa_out pick
    W16 idx;               // index_qk_proj [640, 2560]
    bf16 *q_norm = nullptr, *k_norm = nullptr, *iq_norm = nullptr, *ik_norm = nullptr;
    uint8_t *kc = nullptr, *vc = nullptr;  // fp8 e4m3 [rows][2][256] (4-bit: [rows][2][128]), rows = owned positions
    float *ks = nullptr, *vs = nullptr;    // per (row, head) scales [rows][2]
    bf16* ikb = nullptr;   // indexer block keys of owned complete blocks [rows / 4][128]
    float* ik_tail = nullptr;  // raw indexer keys of the last positions [IDX_TAIL][128] by position mod IDX_TAIL (all cards)
    KvPool kvp;                // KV streaming: block cache + host rows (kc / vc / ks / vs are then the cache's rows)
    // MoE
    W16 router;            // [528, 2560]: 512 router rows, row 512 = shared_expert_gate, zero pad (BF16; FLASH_ROUTER8=0)
    W8 router8;            // the same INT8 g128 (default: KL at the BF16 floor)
    char* groups = nullptr;   // local expert groups, stride GRP_BYTES (device: indices < ndev)
    char* hgroups = nullptr;  // cold groups in mapped pinned host memory (indices >= ndev): the full host copy
    char* hgroups_h = nullptr;  // the same, host address
    // shared expert views (mode A stage, Worker::set_views): the cold groups have no own host copy; csrc[j] is cold
    // group j's address for the kernels (host-mapped, or a peer card's VRAM), csrc_h[j] the copy source (the same under
    // UVA), cdev[j]: device memory (a peer TP rank's resident group). Empty: hgroups / hgroups_h as above.
    std::vector<const char*> csrc, csrc_h;
    std::vector<char> cdev;
    int ndev = 1 << 30;
    int ncold = 0, coff = 0;  // cold groups of this layer, their first entry of the expert-cache table
    std::vector<int> cexp;    // expert of every cold group
    std::vector<int> cgk;     // [disk-tier-r3] group index k (expert x NGRP + group) of every cold group
    int* gmap = nullptr;      // device [513][5]: local group index or -1 (QE_Q35: + the INT8 shared-expert record pointers, kGmapBytes)
#ifdef QE_Q35
    int wf = 0;               // [q35-nf4] expert group format of the layer: 0 INT4, 1 NF4 routed, 4 INT6 routed ([q35-int6]),
                              // 5 kf routed ([q35-kf]) (+ INT8 shared records)
    bool shr = false;         // [q35-nf4-lite] the shared expert as INT8 records (A-NF4); false with wf 1: NF4 groups in slots
    char* sh8[NGRP] = {};     // [q35-nf4] the INT8 shared-expert records this worker loaded itself (gmap may also point at
                              // a same-card TP rank's records: views)
#endif
    W8 ple_key8, ple_val8;    // PLE key / value INT8 g128 (W8A16 or [q35-nf4]; else ple_key / ple_val INT4)
    int* stats = nullptr;     // routing counts per expert (FLASH_STATS)
    // PLE (layer 1)
    W4 ple_key, ple_val;
    bf16 *ple_nk = nullptr, *ple_nq = nullptr, *ple_nc = nullptr, *ple_conv = nullptr;
    float* ple_hist = nullptr;  // [9][10240] normed gated values of the last 9 committed tokens
    float* ple_pend = nullptr;  // [MAXM][10240] of the last forward
};


// n-gram table formats (FLASH_NGRAM=bf16 | int8 | q6 | q5 | q4g32): format_ngram.h
struct NgramDev {          // n-gram table for the device-side gather (pinned + mapped host memory)
    const bf16* shard[128];
    const uint8_t* q8[128];  // quantized table (fmt != NG_BF16): byte rows of ngram_row_bytes(fmt)
    int is8 = 0;             // a quantized table (any fmt but NG_BF16)
    int fmt = NG_BF16;       // NgramFmt
    // FLASH_NGRAM_STAGE=1 (table not pinned): the step's row ids go to the host (req, mapped), a host thread copies the
    // rows into the mapped staging buffer (stage, [MAXM * 16] rows of ngram_row_bytes(fmt) bytes; allocated for
    // NGRAM_Q8_ROW, the largest)
    // and the kernels read them from there
    long long* req = nullptr;
    const uint8_t* stage = nullptr;
    unsigned* flags = nullptr;  // [0] request seq (GPU), [1] done seq (host), [2] rows requested
    int phase = 0;              // set per launch: 0 gather from the table, 1 write row ids, 2 gather from stage
    long long mult[3];
    long long vsz[PLE_HEADS], voff[PLE_HEADS];
};
// Pinned + mapped host memory without cudaHostAlloc (2-3 GB/s, holds the driver lock): 2 MB-aligned THP memory,
// filled (src) or zeroed (src null) by `threads` threads, each page-locking its own chunk with
// cudaHostRegister(Mapped | Portable) as soon as it is filled (chunked: ~8-12 GB/s for the 102 GB n-gram file vs
// 2.7); chunked memory is for kernel access only (a cudaMemcpy across two registrations fails with invalid value),
// otherwise one registration of the whole buffer after the fill. Device address == host address (UVA). Never freed.
// numa: NUMA nodes for the pages (one: preferred, several: interleaved; empty or a single-node machine: default)
char* pin_host(const void* src, size_t n, int threads = 32, bool chunked = false, const std::vector<int>& numa = {});
// The same for n bytes of a file at off whose mapping is src (chunked registration): 8 MB blocks resident in the
// page cache are copied, the others read with O_DIRECT (no page-cache churn: the file is larger than what stays
// cached next to its pinned copy, and its reads evicted the expert weights read next); the file's cached pages are
// dropped afterwards (POSIX_FADV_DONTNEED). Returns the address of byte off (the buffer may start up to 4 KB earlier).
char* pin_host_file(const std::string& path, size_t off, size_t n, const void* src, int threads = 32,
                    const std::vector<int>& numa = {});
// [qwen4-replica] the table from the replica router's sealed memfd (engine.cu); nullptr: not usable, pin a private copy
char* pin_host_memfd(int fd, const std::string& path, size_t off, size_t n);
// Gives a pin_host / pin_host_file buffer back (its address as returned): every registration unregistered in an idle gap
// of the scheduler (drv_gate.h), the pages returned piece by piece, the buffer freed. Nothing may read it any more.
// false: not a recorded buffer, stop was set while waiting, or a piece failed to unregister (those pieces and the buffer
// stay allocated: never freed while pinned). bytes: the buffer's size; piece_ms: the longest unregister; bad: failed pieces.
bool unpin_host(const void* ret, const std::atomic<bool>* stop, size_t* bytes, double* piece_ms = nullptr, int* bad = nullptr);

// [qwen4-35b] the checkpoint's dims against this build's (Flash-Next / QE_Q35): "" if they match, else why not (a
// checkpoint of the other model would be read as garbage: hidden size and layer count from the tensor shapes)
inline std::string ckpt_dims_mismatch(const SafeTensors& st) {
    const std::string pre = "model.language_model.layers.";
    const std::string hn = pre + "0.attn_hyper_connection.hc_norm.weight";
    if (!st.has(hn)) return "no " + hn;
    const long long rw = st.get(hn).shape.empty() ? -1 : st.get(hn).shape[0];
    const bool last = st.has(pre + std::to_string(LAYERS - 1) + ".mlp.gate.weight");
    const bool more = st.has(pre + std::to_string(LAYERS) + ".mlp.gate.weight");
    if (rw == RW && last && !more) return "";
    char b[256];
    snprintf(b, sizeof b, "checkpoint hidden x streams %lld, layers %s %d; this build: %s (hidden %d, %d layers)", rw,
             more ? "more than" : last ? "=" : "fewer than", LAYERS,
#ifdef QE_Q35
             "Qwen4-35B-A3B (flash_run_q35 / libqflash_q35.so)",
#else
             "Qwen3.8-Flash-Next (flash_run / libqflash.so)",
#endif
             H, LAYERS);
    return b;
}
// [q35-int6] the checkpoint's expert format (layer 0 carries mlp.experts.gate_up_proj.weight_hi: INT6 groups,
// tools/q35_int6_build.py); ckpt_format_init sets the process's group size before any worker sizes its memory
inline bool ckpt_int6(const SafeTensors& st) { return st.has("model.language_model.layers.0.mlp.experts.gate_up_proj.weight_hi"); }
inline void ckpt_format_init(const SafeTensors& st, WeightFormat fmt = WeightFormat::Int4) {
    if (fmt == WeightFormat::Int8) {
        g_grp_bytes = GRP_BYTES8;
        return;
    }
#ifdef QE_Q35
    g_grp_bytes = ckpt_int6(st) ? GRP_BYTES6 : GRP_BYTES4;
#else
    (void)st;
    g_grp_bytes = GRP_BYTES4;
#endif
}
constexpr int NGRAM_Q8_ROW = qtypes::row_bytes(qtypes::QT_NG_Q8, PLE_DIM);  // INT8 n-gram row: 160 int8, then the fp16 scale; the
                                           // largest quantized row, so also the staging slot size
struct HostTables {        // shared by the workers (host memory)
    const bf16* embed = nullptr;     // mapped pinned [vocab][2560]
    std::vector<const bf16*> ngram;  // 128 shards [2500012][160] (mmap)
    std::vector<const uint8_t*> ngram8;  // quantized table (FLASH_NGRAM=int8|q6|q5|q4g32): 128 shards of byte rows
    int ngfmt = NG_BF16, ngrb = PLE_DIM * 2;  // its NgramFmt and row bytes (ngram_row_bytes)
    // [disk-tier-r4] the INT8 shards' file (one file for all, else empty) and each shard's offset in it: the disk tier's n-gram row
    // reads (tier_disk_ngram.h)
    std::string ngram8_path;
    std::vector<uint64_t> ngram8_off;
    void ngram8_file(const SafeTensors& st) {
        ngram8_path.clear();
        ngram8_off.clear();
        for (const uint8_t* q : ngram8) {
            size_t off = 0;
            const std::string f = st.file_of(q, &off);
            if (f.empty() || (!ngram8_path.empty() && f != ngram8_path)) { ngram8_path.clear(); ngram8_off.clear(); return; }
            ngram8_path = f;
            ngram8_off.push_back(off);
        }
    }
    long long mult[3] = {0, 0, 0};
    long long vsz[PLE_HEADS] = {}, voff[PLE_HEADS] = {};
    // one table row -> out[160] (bf16), from the quantized table when it is loaded
    void row(long long r, bf16* out) const {
        if (!ngram8.empty()) {
            ngram_row_dec(ngram8[r / NGRAM_ROWS] + (size_t)(r % NGRAM_ROWS) * ngrb, ngfmt, out);
        } else {
            memcpy(out, ngram[r / NGRAM_ROWS] + (size_t)(r % NGRAM_ROWS) * PLE_DIM, PLE_DIM * 2);
        }
    }
};

class Worker {
public:
    Worker(const Plan& p, int device, const Comm& comm, int max_ctx, WeightFormat format = WeightFormat::Int4);
    void load(const SafeTensors& st, const HostTables& ht, const SafeTensors* mtp = nullptr);
    void alloc_state();             // KV pool for max_ctx, DeltaNet states, buffers
    size_t free_bytes() const;
    void test_hog(long long keep_mb);  // FLASH_TEST_VRAM_HOG_MB (engine.cu)
    std::vector<void*> hog_;
    void reset();                   // new sequence
    // [q4cp] context-parallel prefill on two one-card workers (FLASH_CP=1, flash_run): the prompt's batches alternate
    // between the two cards; a batch waits per layer for the previous batch's state / K / V of that layer, pushed by the
    // other card right after its mixer (P2P stores on a side stream). Exact: every batch sees the one-card state.
    void cp_link(Worker* peer);                 // both directions: flags, tables, peer access
    void cp_begin(long long ctx_end);           // per prompt: flags 0, KV rows up to ctx_end owned (no expert slots)
    void cp_next(int want, int mine, int pos, int n, unsigned step, bool snap = false);  // the next prefill_batch: wait for seq want (0: none), push as mine (0: none)
    // [q35-d3-ckpt] checkpoints inside a context-parallel prefill: cp_snap_init (after cp_link) gives the worker a device
    // copy of its committed recurrent state (DeltaNet state + conv history, PLE history, indexer key tails); a batch
    // whose cp_next asked for it (snap) copies each layer's state there right after the layer's mixer, before its push
    // (the peer's next push overwrites the live state). cp_ck_out: that copy -> host dst in the layout of TP rank t's
    // state_pieces_of(.., false) (its heads' slices), on a side stream; cp_ck_sync waits for those copies
    bool cp_snap_init();
    void cp_snap_free();
    bool cp_snap_on() const { return snap_ != nullptr; }
    size_t cp_snap_bytes() const { return snap_ ? snap_n_ : 0; }
    size_t cp_ck_out(const Worker* t, char* dst, size_t cap);
    void cp_ck_sync();
    bool cp_on() const { return cp_peer_ != nullptr; }
    // [q4cp-tp] dynamic band: map this C worker's K / V scratch for n positions from the highest free band chunks of the
    // TP rank tp (its rows in use, tp_ctx_abs positions, must stay below them), then stage_take; false: prefill TP-wise.
    // cp_release: the TP rank's line back to the fixed buffers (its pool may use the rest until the next take)
    bool cp_take(Worker* tp, int n, long long tp_ctx_abs);
    void cp_release(Worker* tp);
    void cp_band_init(Worker* tp);             // after alloc_state: the fixed part's line, the TP pool's idle limit
    unsigned cp_step();                         // the step counter now (the one-card count before the next batch)
    unsigned cp_clipped();                      // pushes clipped at a buffer end since cp_begin (0: none)
    void cp_stall_dump(const char* tag);        // [cp-stall] host mode: this worker's per-layer push flags + batch args (no device call)
    void cp_pace_wait(int li, unsigned want);   // [cp-pace] host waits for the peer's push of layer li
    // [q4cp-tp] TP rank: the prompt's state from the C worker c that ran the last batch (any card): this rank's owned
    // K / V / scale rows, indexer blocks and key ring of every QSA layer (+ MTP), its heads' DeltaNet state and conv
    // history, the PLE history, the step counter and the MTP chain row (2-D copies, peer copies for the other card)
    void cp_handover(const Worker* c, int np, int base = 0, int from = 0);  // base: the TP slot's region (periods); rows [from, np)
    // [q4cp-tp] C worker: the reverse hand-over: positions [0, n) of a TP slot (region base, periods) from every TP rank
    // into this worker's full layout (each rank's owned runs, the heads' state / conv history, PLE history, step)
    void cp_gather(const std::vector<Worker*>& tp, int n, int base);
    // m rows: tokens[i] at position pos + i; ple rows (16 n-gram embeddings per row, host-gathered) in ple_host.
    // Writes the argmax token of every row to out (host), logits of the last row optionally to logits_host.
    // commit: rows of the PREVIOUS forward that become state (DeltaNet, PLE conv); -1 = all of them
    void forward(const int* tokens, int pos, int m, const bf16* ple_rows, int* out, float* logits_host = nullptr,
                 int commit = -1);
    // pipeline stages (Plan::pp): where the next call (forward / prefill / prefill_batch / batch_launch) takes the residual
    // rows [m][RW] from (in, ignored on the first stage) and puts its own (out, ignored on the last stage). Each is pinned
    // host memory (host staging: D2H + H2D) or the consumer stage's receive buffer on its card (P2P, pp_rx: one copy); in
    // the wire format (fp32, or bf16 with FLASH_PP_HOP16=1). par: which of the boundary's two buffers (double buffering;
    // the overlapped prefill copies are in the batch graph, keyed by it). Cleared by the call.
    void pp_io(const void* in, void* out, int par = 0);
    // PP x TP (FLASH_PAR=pptp): this rank's rows go to several ranks of the next stage (outs[0..nout), nout <= 4)
    void pp_io(const void* in, void* const* outs, int nout, int par);
    // mode A with shared expert views (before load): this stage worker holds no expert weights of its own. Its expert
    // table points at the TP worker tp[own]'s resident groups (the same card: L.groups / ndev / gmap indices shared), the
    // other groups are cold: the TP ranks' pinned host copies (their cold groups) and the other TP ranks' resident
    // groups (peer VRAM with peer access, else one shared pinned host copy per (rank, layer) made at load). Every source
    // is immutable after load (TP resident groups never move, host copies are never freed), so the TP worker's expert
    // cache and this stage never evict each other: the stage's own cache / staging ring copy from those sources.
    void set_views(const std::vector<const Worker*>& tp, int own) { vtp_ = tp; vown_ = own; }
    // [q4pp-lend] mode A on a card shared with a TP rank: the TP rank's KV K / V arrays carry a lendable band
    // (set_pp_lend before its alloc_state: bytes the stage of this card needs) just below their big-batch alias tails;
    // the stage maps that physical memory (CUDA VMM) for its KV arrays, batch buffers, P2P receive buffers and resident
    // expert copies (set_arena before its alloc_state). The band is the stage's while the TP rank's KV rows in use end
    // below it (lend_fits); a pipelined prefill takes it (stage_take: resident copies again and scratch zeroed when the
    // TP rank wrote into the band since the last take), else the prompt prefills TP-wise.
    static void set_pp_lend(int dev, size_t bytes);
    // [q4-d3off-kvgrow] D3 starts: alloc_state calls gate(ctx, dev, fit) once per rank after the band decision (fit: the
    // band fits the KV pool, or the pool is not VRAM-sized); true = D3 off (the gate freed this card's hold): the pool is
    // sized again. All ranks call it (a barrier). nullptr: no gate
    using D3Gate = bool (*)(void* ctx, int dev, bool fit);
    static void set_d3_gate(D3Gate g, void* ctx) { s_d3_gate_ = g; s_d3_ctx_ = ctx; }
    // [q4-hogfix] while on (this thread): a load-time out-of-memory in dalloc throws std::bad_alloc instead of the clean
    // exit, so the D3 C workers' load can fall back to plain TP2 (pp_hybrid_init)
    static void set_load_oom_throw(bool on);
    static bool load_oom_throw_on();  // [small-fix] (this thread)
    static void dt_meets_reset();     // [q4-two-small-r3fix] (review L3) the disk tier's TP rank meetings, at the load's retry gate
    // [q4-i59] a D3 C worker whose load threw (set_load_oom_throw): frees every device allocation it made (its cudaMalloc
    // buffers, its VMM ranges and the physical chunks it created; the TP rank's band chunks it only mapped are unmapped),
    // its cached graphs and its own streams, and this thread's load scratch; returns the device bytes it had. The object
    // itself is not deleted (nothing else points at it; no destructor). Called at load only, every worker idle.
    // [small-fix] tp_rank: a small-VRAM TP rank (one card) whose load threw, loaded again in the same process with the fit
    // one step lower: also its pinned host buffers (host-backed expert groups, the KV-in-RAM pool, staging rows) and the
    // card's first-worker mark; not the engine's comm (shared, the next worker uses it)
    size_t release_failed_load(bool tp_rank = false);
    // [q4-i59] D3 ended off after the TP rank's load (fit check, C-worker OOM, hold failed): the VRAM free above the load
    // margin (the C workers' hold, their freed memory) becomes dedicated expert-cache slots (fx), at most one per cold
    // group (review M3b: KV-tail slots a growing context takes back move their groups here), the uncached ones seeded
    // with the hottest (router prior / decayed counts); returns the slots added. Load time only. Under VRAM pressure the
    // fx pieces go back first (ec_fx_shed, before any resident chunk moves) and come back when the others give the
    // memory up (vram_regrow, after the chunks)
    int ec_add_free(const char* why);
    // [q4-d3off-kvgrow] after ec_add_free: the VRAM free above the load margin (this worker's share of the card), the cold
    // groups still without a device copy, and whether the KV pool was sized from the VRAM left ([q35-kvauto])
    size_t idle_bytes() const;
    int ec_uncached() const;
    bool kv_auto() const { return kv_auto_; }
    static size_t stage_arena_bytes(int l0, int l1, bool last, bool mtp, int ctx, int ng, int brows = 4096);
    void set_arena(const Worker* tp);
    bool lend_fits(long long ctx_abs) const;           // TP rank: the KV rows of positions < ctx_abs (and all regions) below the band
    static int s_tp_st_prio;  // [q4cp-prio] stream priority of the TP ranks' main stream (D3 with FLASH_CP_PRIO=1: highest)
    static void set_tp_stream_prio(int p) { s_tp_st_prio = p; }
    // [q4cp-smres] D3: SMs kept free of the C workers' kernels: a C worker made while this is > 0 gets a green context of
    // the card's other SMs (set around the C workers' construction; FLASH_CP_SMRES). cp_part(true) moves its main
    // stream there (event hand-off; its batches then run without graphs: a graph binds to the context it was captured
    // in), cp_part(false) back to its own primary-context stream
    static int s_cp_res;
    static void set_cp_reserve(int k) { s_cp_res = k; }
    // (pf2c2 review M2) the env switches that keep the one-rank prefill trunk (pf1r_ok) off in every worker: their name,
    // nullptr if none. The D3 C workers run only that trunk: D3 is off when one is set
    static const char* pf1r_env_off();
    // [det-2card] FLASH_DETERMINISTIC=1: the exact-sum buffers of a worker with batches of `rows` rows (detpart_, sp_det_);
    // alloc_state allocates them, the hold of a mode A stage plans them (stage_det_bytes; 0 with the switch off)
    static size_t det_row_bytes() { return (size_t)std::max(H, HC * HCD_ROWS + HC) * 8; }
    static size_t det_sp_bytes() { return (size_t)2 * AG_CAP * (HC * HCD_ROWS + HC) * 8; }
    static size_t stage_det_bytes();
    void cp_part_init();
    void cp_part(bool on);
    bool cp_part_on() const { return part_on_; }
    void tp_stamp() const {  // [q4cp-smres] a TP rank enqueues a step / batch
        if (p_.ngpu > 1 && g_cp_part_live.load(std::memory_order_relaxed))
            g_tp_launch_ms.store(std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count(),
                                 std::memory_order_relaxed);
    }
    bool stage_take(Worker* tp, long long tp_ctx_abs);  // stage: false = the band is in use (prefill TP-wise)
    size_t lend_bytes() const { return lend_pool_.size() * al_gran_; }
    // positions (all regions together, absolute) that fit below the band (no band: unlimited)
    long long lend_line_pos() const {
        if (!lend_arr_) return 1LL << 60;
        const long long rows = (long long)(lend_line_off() / ((size_t)NKV * kv_hb())) - 256;
        return rows <= 0 ? 0 : rows / p_.own * p_.period;
    }
    size_t arena_used() const { return arena_next_ * arena_g_; }
    double lend_line_frac() const { return lend_arr_ ? (double)lend_off_ / (double)(lend_off_ + lend_arr_ + al_arr_) : 1.0; }
    bool views() const { return !vtp_.empty(); }
    const Layer* layer_ptr(int li) const { return li == LAYERS ? &mtp_ : &L_[li]; }
    void set_pp_rx(bool on) { pp_rx_want_ = on; }  // before alloc_state: P2P receive buffers (2 x the batch rows)
    void* pp_rx(int par) const { return pp_rx_[par & 1]; }
    int pp_rx_rows() const { return pp_rx_rows_; }
    static bool pp_hop16();                         // FLASH_PP_HOP16=1: bf16 rows on the wire (half the bytes)
    static size_t pp_rowb() { return (size_t)RW * (pp_hop16() ? 2 : 4); }
    const Plan& plan() const { return p_; }
    bool layer_here(int li) const { return li >= p_.l0 && li < p_.l1; }
    // mode A hand-over (exchange_pp.cpp): a QSA layer's KV arrays (rows by this card's position ownership) and a DeltaNet
    // layer's recurrent state of the bound slot, for the copy from a stage worker to the TP workers
    struct KvArrays { uint8_t *kc, *vc; float *ks, *vs; bf16* ikb; float* ik_tail; };
    KvArrays kv_arrays(int li);  // li = LAYERS: the MTP block
    struct DnState { float *S, *conv_hist; int v0, v1, k0, k1; };
    DnState dn_state(int li);
    float* ple_hist() { return L_[PLE_LAYER].here ? L_[PLE_LAYER].ple_hist : nullptr; }
    float* mtp_chain_row() { return Rmin_; }  // MTP chain input [RW] (the prompt end's MTP residual after a prefill)
    int cur_base() const { return cur_base_; }
    void sync() { CUDA_CHECK(cudaSetDevice(dev_)); CUDA_CHECK(cudaStreamSynchronize(st_)); }  // the worker's stream drained
    // prefill chunk of m <= PFM rows at pos (rows committed at once); argmax/sample of the last row -> *out;
    // mtp: also the MTP block over the rows (tokens shifted: mtp_toks[i] = t_{pos+i+1}) -> its draft in *draft
    void prefill(const int* tokens, int pos, int m, const bf16* ple_rows, int* out, const int* mtp_toks, int* draft);
    void prefill_mtp(const int* mtp_toks, int pos, int m, int* draft);  // MTP block over the last prefill chunk's rows
    // batched prefill of n <= pf_batch() rows: layer by layer, the mixer (attention / DeltaNet) in chunks of PFM rows,
    // the MoE half over all n rows at once (each expert group read once per batch); argmax/sample of the last row
    // ctx_end: the absolute context end of the coming batches (0: the sequence regions, kv_top_); rows past
    // pfbn_mid_ live in the tails of the KV arrays (al_*), usable while the KV rows in use stay below them
    // [q35-dfl-ctx] big prefill batches (rows past pfbn_mid_ on the KV tails): every TP rank must agree (the callers size
    // batches from W[0]); a rank that dropped its tails (pool too small) turns them off on the others
    bool pf_big_on() const { return pfbn_ > pfbn_mid_; }
    void pf_big_off() { pfbn_ = std::min(pfbn_, pfbn_mid_); }  // ([disk-tier-r5bfix] review L2: never raises the batch)
    // [q4-two-small-r3fix] (review M3) the batch rows and middle rows (dfl_agree makes them equal on every rank; only lowers them)
    std::pair<int, int> pf_rows() const { return {pfbn_, pfbn_mid_}; }
    void pf_rows_set(int n, int mid) { pfbn_ = std::min(pfbn_, n); pfbn_mid_ = std::min(pfbn_mid_, std::min(mid, pfbn_)); }
    int pf_batch(long long ctx_end = 0) const {
        if (pfbn_ > pfbn_mid_ && !al_room(ctx_end)) {
            // [q4-d3-nan-rev L1] logged at every off edge (al_said_ is cleared when the big batches come back), rank 0 only
            // (the ranks agree: pf_batch_all), at most once per 10 s, with the real bound (the pool top or the batch end)
            if (!al_said_) {
                al_said_ = true;
                static double last = -1e9;
                const double t = std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
                if (p_.rank == 0 && t - last >= 10.0) {
                    last = t;
                    fprintf(stderr, "[flash] GPU%d: prefill batches of %d rows instead of %d: the KV rows in use (pool position %lld) reach "
                            "the big-batch tails of the KV arrays\n", dev_, pfbn_mid_, pfbn_, std::max<long long>(ctx_end, kv_top_));
                }
            }
            return pfbn_mid_;
        }
        al_said_ = false;
        return pfbn_;
    }
    mutable bool al_said_ = false;
    // [q4-d3-nan-rev M1] the regions packed from row 0 up to position pos (absolute) would leave the big-batch tails free
    // (kv_top_ not counted: the pool top after a compaction)
    bool al_room_below(long long pos) const { return al_arr_ && pf_big_on() && kv_bound_rows(pos) * NKV * kv_hb() <= al_off_; }
    // rows of a prefill batch whose buffers never take memory from the expert cache (the rest of pf_batch() is
    // borrowed from it for the batch, prefill-r3)
    int pf_batch_base() const { return pfbn_base_; }
    // rows of the next prefill batch with r rows left and batches of up to B rows: nominal B - PFM (a tail of <= PFM
    // rows joins the last one); with big batches (B > pf_batch_base()) the last two are balanced when the plain split
    // would leave a tail of <= pf_batch_base() rows and both halves can be big: a small
    // batch stages only the base part of the cold groups (no ring extension) and runs the MoE over the whole batch
    // (2 GPUs 10K: 4096 + 4096 + 2105 -> 4096 + 3584 + 2617); only with a ring extension (pfs_ext_, L1)
    int pf_batch_rows(int r, int B) const {
        if (r <= B) return r;
        const int nb = B - PFM;
        if (pfs_ext_ && B > pfbn_base_ && r - nb <= pfbn_base_) {  // (3 GPUs: no extension, 10K +1.5 % when balanced)
            const int m = ((r + 1) / 2 + PFM - 1) / PFM * PFM;
            if (m <= nb && r - m > pfbn_base_) return m;
        }
        return nb;
    }
    // mtp_toks (optional): the MTP fill as a 49th layer of the batch (last: the prompt's last batch, the last row's MTP
    // token is the sampled one); *draft = the MTP draft of the last row, or -2 when the caller must run prefill_batch_mtp
    // (a batch that is not the prompt's last writes only the MTP K/V on the sequence-parallel path, [qfn-mtp-1row]: -1)
    // ple_pinned ([qfn-pf-bgap]): ple_rows is pinned host memory that stays untouched until the call returns: the PLE
    // rows go straight from it to the card (no copy into this worker's staging buffer)
    void prefill_batch(const int* tokens, int pos, int n, const bf16* ple_rows, int* out, const int* mtp_toks = nullptr,
                       bool last = false, int* draft = nullptr, bool ple_pinned = false);
    void prefill_batch_mtp(const int* mtp_toks, int pos, int n, int* draft);  // MTP block over the batch's rows
    // several prompts in one prefill batch (batched-prefill): segment j = rows [pos, pos + n) of slot `slot` (KV region at
    // period `base`; `commit` pending rows of its last forward committed first; `end`: its prompt ends here, so its last
    // row gets the head (sampled with the slot's parameters) and, with mtp_toks, the MTP draft). Rows of the segments are
    // concatenated in tokens / ple_rows / mtp_toks; the mixer runs per segment (its own positions, KV region and recurrent
    // state), HC and the MoE half over all rows at once (each expert group read once for every prompt). out[j] / draft[j]
    // for the segments with end set, in segment order. The workspace keeps the bound slot's state.
    struct PfSeg { int slot, base, pos, n, commit; bool end; };
    static constexpr int PFSEG_MAX = 16;
    bool pf_multi_ok(const int* segn, int nseg) const;
    int pf_sp_min() const;  // lone batches from this many rows on the sequence-parallel trunk (FLASH_PF_SP_MIN)  // the layout fits (units, collectives, buffers)
    // host-backed (cold) expert bytes of this card: every prefill pass reads / stages them over PCIe
    long long cold_bytes() const {
        long long n = 0;
        for (const Layer& L : L_) n += L.ncold;
        return n * (long long)GRP_BYTES;
    }
    void prefill_multi(const PfSeg* sg, int nseg, const int* tokens, const bf16* ple_rows, const int* mtp_toks, int* out,
                       int* draft);
    void rmin_load(int slot);
    void rmin_save(int slot);  // the MTP chain row of the bound slot's prompt end into slot's storage (pipeline prefill)  // the MTP chain residual of slot's prompt end (prefill_multi) into the chain input
    // MTP head over m rows at positions pos..: row i = (hidden, tokens[i]); chain = false: hidden rows of the last
    // trunk forward (rows 0..m-1), true: the MTP residual of the last row of the previous MTP call (m = 1).
    // out[i] = draft token predicted by row i.
    void forward_mtp(const int* tokens, int pos, int m, bool chain, int* out);
    bool has_mtp() const { return has_mtp_; }
    // [q35-dflash-build] DFlash2 block drafter (QE_Q35 only, default on, FLASH_DFLASH=0: MTP; INT4 layers by default,
    // FLASH_DFLASH_W4=0: INT8; drafter_dfl.cuh): 5 layers H 2048 on
    // the block input of target layers 20/24/28/32/36, context ring of 2048 positions, top-16 selector on the draft head.
    // dfl_on(): loaded (the single-sequence steps draft with it instead of the MTP chain); dfl_b(): block rows (drafts + 1)
    bool dfl_on() const { return dfl_ != nullptr; }
    int dfl_b() const { return dfl_b_; }
    long long dfl_steps(int mode) const { return dfl_steps_[mode]; }
    long long dfl_toks(int mode) const { return dfl_toks_[mode]; } long long dfl_lk(int t) const { return t ? dfl_lktoks_ : dfl_lksteps_; }  // tokens emitted by steps of that mode; [q4-lk-dfl] lookup steps / their tokens
    long long dfl_kvh(int k) const { return dfl_kvh_[k]; }  // [q4-dfl-adapt] DFlash2 steps that verified k drafts
    int dfl_lkv() const { return dfl_lkv_; }  // [q4-dfl-adapt] drafts the last launched drafter-managed step verified
    int dfl_kv() const { return dfl_kv_; }        // drafts the next step can verify (spec_launch's k caps it)
    void dfl_set_mtp_k(int k) { dfl_mtpk_ = k; }  // the MTP chain length of steps that pick MTP
    // debug (FLASH_DFLASH_REF): fixed-text acceptance: the verify rows' tokens are replaced by this sequence's (prompt +
    // reference answer), so drafts are scored on the same text whatever the drafter (any mode, MTP too)
    void dfl_set_ref(const std::vector<int>& ids);
    int* dfl_ref_ = nullptr;
    int dfl_nref_ = 0;
    void dfl_ref_rows(int m);
    void dfl_catchup();
    void dfl_tr_step(int m);     // [q35-dfl-rev M6] a single-sequence step writes tap-ring rows [spos_, spos_ + m) of cur_slot_
    void dfl_store_sync();       // [q35-dfl-rev M6] the stream-ordered store copies are done (before host access)
    void dfl_dirty();            // [q35-dfl-rev M6] the live ring is written (its slot's stored copy is old)
    std::map<int, int> dfl_svk_;  // [q35-dfl-rev L5] per slot: drafts in its stash row (sv_stash / batched steps / set_slot_drafts)
    cudaEvent_t dfl_ev_[2] = {nullptr, nullptr};  // [q35-dfl-rev L9] the DFlash2 steps' own timing events (not the ahead ring)
    // [q35-dfl-rev L3] pinned host bytes of the drafter per engine (codebooks + the ring stores of `slots` slots x ranks)
    static double dfl_host_bytes(int slots, int ranks);
    // [q35-dfl-rev2 L1] the drafter is meant to load on this worker (FLASH_DFLASH on, a draft-capable TP rank, the file
    // exists): the same on every TP rank, unlike dfl_ (a per-rank allocation can fail); the band rule reads this
    bool dfl_want_ = false;
    std::string dfl_file_;  // [park-lossless] the drafter file this worker opened (the disk cache's fingerprint)
    void dfl_no_load() { dfl_skip_ = true; }  // [q35-dfl-rev L8] this worker loads no drafter (flash_run FLASH_CP=1 peer)
    bool dfl_skip_ = false;
    void dfl_first(int tok, int pos, int* drafts);  // drafts of the block anchored at tok / pos (after a prefill), eager
    void dfl_reset(int from);                         // ring rows of positions >= from forgotten (new prompt / slot)
    double dfl_bench(int iters, double* ctx_ms);      // drafter pass (graph) ms; *ctx_ms: an 8-row context pass
    void dfl_drop(bool failed_load = false);                                  // free it (another rank has none: all ranks must agree)
    // [q35-dfl-ctx] context of prompts the TP ranks did not prefill themselves. D3: each context-parallel worker writes
    // the block-input rows of the prompt's last tapcap positions into both TP ranks' D3 tap buffers (cp_tap_set once,
    // cp_tap_win per prompt), the TP ranks turn them into ring rows after the hand-over (dfl_d3_end)
    bf16* dfl_d3buf() const;
    int dfl_tapcap() const;
    void cp_tap_set(bf16* dst0, bf16* dst1, int cap);
    bool cp_tap_on() const { return cpt_cap_ > 0; }
    void cp_tap_win(int t1) { cpt_lo_ = t1 - cpt_cap_; }
    // after a prompt [t0, t1) prefilled outside the TP ranks (d3: a D3 hand-over, else the pipeline's state hand-over):
    // every TP rank binds the slot and resets the picker of a new conversation; the captured rows only when d3 and the
    // capture is on (all ranks or none)
    void dfl_ext_end(int t0, int t1, bool d3);
    void dfl_d3_cap(bool on);
    void dfl_d3_free(const char* why = "another card has no D3 tap buffer");
    // [q35-dfl-rev2 L4] end of start-up: a D3 tap buffer no D3 setup turned on (no C workers, or no capture) is freed
    void dfl_d3_unused() { if (dfl_d3buf() && !dfl_d3_capon()) dfl_d3_free("no D3 context-parallel workers / capture on this layout"); }
    bool dfl_d3_capon() const;
    // [q35-dfl-rev H1] start-up agreement of the TP ranks W[0..ng) (after load + alloc_state): the drafter on every rank
    // or none, the D3 tap buffer on every rank or none, big prefill batches on every rank or none ([q35-dfl-rev2 M1]: every build)
    static void dfl_agree(Worker* const* W, int ng);
    // [q35-dfl-rev H1] the D3 capture of the context-parallel workers C[0..1] into the TP ranks W[0..1]: both C workers
    // or neither (the TP ranks read the rows only when both write them)
    static void dfl_cp_setup(Worker* const* W, Worker* const* C);
    // [q35-dfl-ctx] a conversation start that took slot y's rows below its start from elsewhere: from slot x's
    // (dfl_copy: x's ring becomes y's stored one) or from host memory / nothing (dfl_forget: y has no ring rows)
    void dfl_copy(int x, int y);
    void dfl_forget(int y);
    // [park-lossless] the drafter's context rows in an archived state: dfl_arch_ctx = the position they reach (0: none),
    // dfl_tail the bytes they take (card 0 only), pieces / load: their ranges, and a state's rows into slot y's ring
    static constexpr int DFL_WIN = 2048, DFL_ROW = 5124;
    static size_t dfl_tail(int ctx) { return (size_t)std::max(0, std::min(ctx, (int)DFL_WIN)) * DFL_ROW; }
    int dfl_arch_ctx(int s, int pos);
    struct Piece;  // (below)
    void dfl_arch_pieces(int s, int ctx, std::vector<Piece>& out);
    void dfl_arch_load(int y, int ctx, const char* src);
    void dfl_new_conv(int y) { dfl_sel_.erase(y); dfl_svm_.erase(y); }  // [q35-dfl-rev M4] slot y starts another conversation: its picker starts over
    // device-side speculative decoding (one graph per step): spec_init with the state after the prompt (last
    // emitted token, k drafts, its position, rows of the last forward to commit, the two committed tokens before it)
    void spec_init(int last_tok, const int* drafts, int k, int pos, int commit, int h1, int h0);
    int spec_step(int k, int* emitted, bool lookup = false);  // returns the number of emitted tokens (1..k + 1)
    // the same in two halves (lookahead: the next step is launched before the host handles this one's tokens)
    void spec_launch(int k, bool lookup = false);
    // grammar-constrained decoding: the bound slot verifies kv caller drafts (upload_drafts) with a mask per row
    // (upload_mask: [rows][MASK_WORDS] bits, row j = allowed after the pending token and drafts 1..j) and drafts kd
    void set_constrained(int slot, bool on);
    // logprobs (constrained slots): the target head's raw logits of every step of the slot go to a per-slot host buffer,
    // before the mask; lp_read: row of the slot's last step into out[token] (head ranks; the others do nothing)
    void set_lp(int slot, bool on);
    void lp_read(int slot, int row, float* out);
    bool constrained() const { return con_; }
    void upload_mask(const unsigned* host, int rows);
    // [q4-grammar-batch] grammar-constrained segments of the next batch_launch (the slot steps in the batch instead of
    // alone): its first row in the launch, mask rows (nm, from the caller's pinned [rows][MASK_WORDS] buffer) and its
    // planned drafts (nd, pinned; written into the slot's speculative row, so the segment verifies them). Consumed by
    // the next batch_launch (never by a launch ahead: constrained slots are never launched ahead)
    struct BCon { int slot, r0, nm, nd; const unsigned* mh; const int* dr; };
    void set_bcon(const BCon* v, int n) { bcon_.assign(v, v + n); }
    // [q4-stop-ahead] the next batch_launch copies every slot's speculative row (its next step's verify drafts) to a
    // pinned host buffer after its step (stream order, no sync): read with fin_row after its batch_finish
    void set_bwatch(bool on) { bwatch_ = on; }
    bool fin_rows() const { return bwatch_last_; }
    const int* fin_row(int slot) const { return drh_ + (size_t)slot * (MAXM + 1); }
    // [q4-logprobs-batch] a logprobs slot leaves the constrained single path and steps in the batched launch: its slot
    // stays captured (lp_slot_), unconstrained. A batched step with such a slot reduces every row's raw target logits on
    // the device (before masks / bans / the exact rescore): this card's top kTopK (value, token) and LP_PARTS partial
    // (max, sum of exp(x - max)); lp_top: row `row` of the slot's last batched step (0: none)
    static constexpr int LP_PARTS = 8, LP_K = 64;  // (LP_K = kTopK)
    void set_lp_batched(int slot);
    // exact[LP_K]: per candidate, its exact BF16 value when the INT4-screen head rescored it for the row, else NaN
    // (review L1: the emitted greedy token is the best rescored one)
    int lp_top(int slot, int row, float* cand, double* part, float* exact) const;
    // [tool-choice-ban] static token ban of a slot (tool_choice none): ids[0, n) get -inf on every target-head row of the
    // slot (single / batched / prefill heads, greedy and sampled, so drafts with them are rejected like any mismatch);
    // n = 0 clears it. The first ban of the process drops every cached graph once (the heads then hold the ban kernel,
    // a no-op for rows without a ban); before it the heads and graphs are exactly the ones without this feature.
    static constexpr int BAN_W = 8;    // per slot: count, up to 7 local rows of this card's vocabulary slice (more: refused)
    void set_ban(int slot, const int* ids, int n);
    // [logit-bias] OpenAI logit_bias of a slot (nullptr: none): values added to the target heads' logits on the ban's hook
    // (every row of the slot: single / batched / prefill, greedy and sampled, so drafts are judged by the biased logits),
    // after masks and bans, and again on the exact values of the two-stage head's candidates. Dense per card (one float
    // per local row): the step cost does not depend on the map's size; a slot has its own table. A banned
    // token gets -kBiasBan, finite on purpose: a grammar mask (-inf) stays below it, so a row whose mask allows only
    // banned tokens still follows the mask. Before the first bias of the process heads and graphs are exactly the ones
    // without it (then: as the first ban). false: no memory for the table (nothing applied).
    static constexpr float kBiasBan = 1e4f;
    struct BiasMap {
        std::vector<int> ids;      // ascending
        std::vector<float> vals;   // -kBiasBan: banned
        bool operator==(const BiasMap& o) const { return ids == o.ids && vals == o.vals; }
    };
    bool set_bias(int slot, const std::shared_ptr<const BiasMap>& m);
    void upload_drafts(const int* d, int n);
    void spec_launch_con(int kv, int kd);
    static constexpr int MASK_WORDS = (VOCAB + 31) / 32, MASK_ROWS = 8;
    int spec_finish(int* emitted);
    void spec_discard();
    // lookup drafts (FLASH_LOOKUP=1): the token history (prompt + emitted, incl. the pending token) before the first
    // step; after every step lookup_drafts() = the drafts found on the device for the next one (0: none)
    void set_history(const int* ids, int n, int kfull);  // kfull: drafts of an MTP step
    void corpus_add(const int* ids, int n);  // a finished answer into the lookup corpus (between requests)
    // [qfn-mtp-conf]
    bool conf_on() const { return conf_on_; }
    int conf_kmax() const { return conf_kmax_; }
    int conf_kmin() const { return conf_kmin_; }
    float conf_tau() const { return conf_tau_; }
    // drafts the last single-sequence step made for the next one (its verify rows - 1); kdef when it was not a
    // confidence step (lookup step, constrained, confidence off)
    int conf_next(int kdef) const { return conf_last_ ? em_h_[MAXM + 1] : kdef; }
    int lookup_drafts() const { return lk_on_ ? em_h_[MAXM + 2] : 0; } void lookup_draft_rows(int n, int* out) const { for (int i = 0; i < n && i < 31; i++) out[i] = em_h_[MAXM + 3 + i]; } void lk_adapt_reset() { if (lk_dfl_) lkad_[cur_slot_] = {0, 0}; }  // [q4-lk-dfl] (review M1) the next lookup step's drafts; [q4-lk-dfl-adapt] lk_adapt_reset at a reply start only (review M1)
    int lookup_match() const { return lk_on_ ? em_h_[MAXM + 2 + 31] : 0; }
    bool lookup_on() const { return lk_on_; }
    // [q35-lkcal] forget the lookup chain's draft count set by the start-up decode calibration's starts (k = kmax; no
    // lookup step ran: lookup was off on its slots), so the server's own k (Qwen4-35B: 2) is not refused as a change
    void lk_forget_k() { lk_kfull_ = -1; }
    void set_ngram(const NgramDev& n) { ngp_ = n; }
    // table not pinned (FLASH_NGRAM_PIN=0): the step's rows go through a mapped staging buffer filled by a host thread
    // soft (the runtime switch under host-memory pressure): a failed allocation returns false instead of aborting
    bool start_ngram_stage(const HostTables* ht, bool soft = false);
    void ngram_stop();
    bool ngram_staged() const { return ngp_.flags != nullptr; }
    // temperature <= 0: greedy; else sampled verification rows / first token (same seed on every card)
    void set_sampling(float temperature, float top_p, int top_k, float min_p, unsigned long long seed);
    // presence / frequency penalty of the bound slot (after set_sampling, which turns it off); its counts restart
    // with the distinct seed tokens. pen_host: host-known tokens of the bound slot at positions pos.. (first token,
    // steps without drafts)
    void set_penalty(float presence, float frequency, const int* seed, int n);
    void pen_host(const int* toks, int n, int pos);
    // per slot: lookup drafts off (device flag read by the batched lookup pick; the single path asks the host)
    void set_no_lookup(int slot, bool off);
    // multimodal prompts (Qwen M-RoPE, see rope_freq in kernels.cuh): the RoPE position shift of slot s (text
    // after images: cache index + delta), and the (t, h, w) positions of a prefill chunk's rows [i0 - 3, i0 + m) of
    // slot s (r3: 3 ints per prompt row; null: slot s has no table, e.g. a text prompt after an image one). The image
    // embedding table (host-mapped, all cards): rows of ids >= kImgToken (set_image_table).
    void set_rope_slot(int s, int delta);
    void set_rope_chunk(int s, int i0, int m, const int* r3);
    void set_image_table(const bf16* t);
    void set_prev_m(int n) { prev_m_ = n; }
    void set_cold(const std::vector<std::vector<int>>& c) { cold_ = c; }
    // per-token routing probability [48][512] (router trace): cold groups seed the expert cache hottest first
    void set_expert_prior(const std::vector<float>& f) { ec_prior_ = f; }
    // dynamic expert cache: cold groups cached in the unused tail of the KV pool (see ec_tick)
    struct EcStats {
        long long dec_steps = 0, dec_touch = 0, dec_miss = 0;  // decode launches, cold-group reads, of them from host
        long long pf_calls = 0, pf_touch = 0, pf_miss = 0;     // prefill / other launches
        long long copies = 0, ev_kv = 0, ev_freq = 0, revived = 0, ev_kv_pend = 0, reseeded = 0;  // ev_kv_pend: reclaimed with a copy in flight
        long long rehomed = 0, refilled = 0;  // [q4-ondemand] groups moved on the card out of reclaimed slots; bulk refill copies
        long long pf_warm_copies = 0, pf_warm_calls = 0;  // prefill-driven expert cache warmup (FLASH_PF_WARM)
        int ncold = 0, resident = 0, live_slots = 0, slots = 0, bt_slots = 0;  // bt_slots: of them in the borrowed big-batch tails
        double seed_gbs = 0;   // H2D bandwidth of the startup seed copy
        std::vector<unsigned short> step_miss;  // per decode launch (this card)
    };
    const EcStats& ec_stats();   // collects the touches of the last launch first
    void ec_reset_stats();
    // prefill-driven expert cache warmup (FLASH_PF_WARM): reads prompt per-expert hit counts and admits top cold groups
    int ec_pf_warm(int n_active = 1);
    // opt-in host-side expert-cache pool structural invariant checker (FLASH_CHECK_POOL=1)
    void ec_check_pool(const char* where) const;
    // debug (FLASH_EC_VERIFY=1): every resident expert-cache slot and the staging ring's last two layers checked against
    // their host groups (checksums); prints the mismatches. Returns their count.
    int ec_verify(const char* where);
    // debug (FLASH_GSUM=1): placement-independent weight hashes of this card: every routed expert group by identity
    // (layer, expert, group) wherever it lives (device or host-backed), and the non-expert weight allocations [0, nw)
    void gsum(int nw, unsigned long long* experts, unsigned long long* other);
    void set_draft_vocab(const std::vector<int>& ids) { draft_ids_ = ids; }
    double host_gb() const { return (host_bytes_ + dt_host_b_.load()) / 1e9; }
    // [disk-tier-r0] this worker's routed expert groups after the load: resident in VRAM (static) and host-backed (pinned);
    // layers without own groups (not here, shared expert views) count nothing
    void expert_tiers(long long& vram, long long& host, long long* disk = nullptr) const;  // ([disk-tier-r3] disk: on disk only)
    // [disk-tier-r3] the disk tier (tier_disk.cuh): on, and its counters for the end-of-run line
    bool dt_on() const { return dt_ != nullptr; }
    std::string dt_summary() const;
    void get_stats(std::vector<int>& out);
    unsigned cold_hits();
    // [f1-gpums] GPU time of every speculative step graph, kept only when keep_gpu_ms_ is set (flash_run sets it on
    // rank 0 for its end-of-run summary; the server never does, so its memory stays bounded); gpu_ms_last_ is always
    // the last step's
    std::vector<float> gpu_ms_;
    bool keep_gpu_ms_ = false;
    float gpu_ms_last_ = 0.f;
    void dump_resid(float* host, int m);  // R after the last forward ([m][10240])
    int device() const { return dev_; }
    // [q35-vision] vram_reclaim for a caller outside the serving thread (the vision encoder, under the engine's driver
    // gate: no job runs): ownership taken for the move, then given back; the groups come back by vram_tick's regrow
    size_t vram_lend(size_t need, const char* why);
    unsigned long long checksum(int first, int last);  // debug: of allocations [first, last)
    int nallocs() const { return (int)allocs_.size(); }
    float* dump_ = nullptr;
    // FLASH_RDUMP (debug, FLASH_GRAPH=0): top-10 experts of every prefill row per layer -> rdump_[layer][pos][10]
    std::vector<int> rdump_;
    int rd_pos_ = 0;
    // attention exchange (P2P): this card's receive buffer / flags, and the peers' (set after all workers exist)
    float* xrecv() const { return xrecv_; }
    unsigned* xflags() const { return xflags_; }
    void set_peer(int g, float* recv, unsigned* flags) { xpr_[g] = recv; xpf_[g] = flags; }
    void set_agpeer(int g, const Worker* w);  // sequence-parallel HC prefill: the peer's x / xh / R batch rows and flags
    // decode collectives' path per mode (0: single-sequence steps, 1: batched steps), comm_.dxfer values; set_dpath
    // drops every cached graph (they hold the Comm of their capture). free_dhost: the host-memory candidates go
    bool decode_host_ready() const { return dhs_; }
    void set_dpath(int single, int batched, int xh = -1);  // xh: QSA exchanges on host (-1: both modes host)
    void free_dhost();
    float* xqrecv() const { return xqrecv_; }
    unsigned* xqflags() const { return xqflags_; }
    void set_qpeer(int g, float* recv, unsigned* flags) { xqpr_[g] = recv; xqpf_[g] = flags; }
    float* xirecv() const { return xirecv_; }
    unsigned* xiflags() const { return xiflags_; }
    void set_ipeer(int g, float* recv, unsigned* flags) { xipr_[g] = recv; xipf_[g] = flags; }   // debug: host [48][m][10240] residual after every layer of the next forward
    double weight_gb() const { return wbytes_ / 1e9; }

    // ---- sequence state (kv_seq.cu): slot switching, host-RAM archive, prefix reuse. Device ranges in a fixed
    // order; the caller copies them on stream() (cudaMemcpyAsync) and synchronizes.
    struct Piece { char* p; size_t n; };
    int kv_rows(int ntok) const;  // owned KV rows of the positions [0, ntok) on this card
    // KV of the positions [t0, t1) (trunk QSA layers + MTP: fp8 K/V rows, their scales, pooled indexer keys)
    void kv_pieces(int t0, int t1, std::vector<Piece>& out);
    // recurrent state of the sequence: DeltaNet S + conv history, PLE history, indexer raw-key rings; pend: also the
    // deferred-commit buffers of the last forward (conv / recurrence / PLE inputs) and the step counter (parity)
    void state_pieces(bool pend, std::vector<Piece>& out);
    // expert-cache slots over rows < ntok -> KV ([q4-ondemand] a tick between launches: the refill takes its gap budget)
    void kv_claim(int ntok) { CUDA_CHECK(cudaSetDevice(dev_)); ec_claim_tick_ = true; ec_tick(ntok, 1); ec_claim_tick_ = false; }
    bool ec_claim_tick_ = false;
    bool ec_mtp_tick_ = false;  // [q4-ondemand] forward_mtp's tick (decode start, kind 1): no bulk refill there
    double ec_dec_ms_ = -1;     // [q4-ondemand] steady-clock time (ms) of this worker's last decode tick (refill_quiet)
    cudaStream_t stream() const { return st_; }
    // mode A (a TP rank and a pipeline stage per card; the stages read the TP ranks' groups): a chunk moves only while
    // no prompt is in the pipeline. vmove_begin / _end around a move (false: the pipeline runs, the move is skipped);
    // pp_hold_begin (waits for a move in progress) / _end around a pipelined prompt
    static bool vmove_begin();
    static void vmove_end();
    static void pp_hold_begin();
    static void pp_hold_end();
    int prev_m() const { return prev_m_; }
    // sequence slots (FLASH_MAX_SEQS): recurrent state per slot, KV of slot s in a region of the one pool starting at
    // period `base` (rows base * own on every card). use_slot points the layers (and the graph caches) at slot s;
    // kv_top: periods in use by all regions (the expert cache stays above them).
    int num_slots() const { return (int)slots_.size(); }
    int periods() const { return rows_ / p_.own; }
    int period() const { return p_.period; }
    int cur_slot() const { return cur_slot_; }
    void use_slot(int s, int base);
    bool kvh_release_due() const { return kvh_rel_due_; }
    void kv_host_release();  // no job running (FE::run after the job; drv_gate Reg held by the caller)
    void set_kv_top(int periods) { kv_top_ = (long long)periods * p_.period; kv_host_ensure(periods, false); }
    // KV in RAM: positions of the regions of the active sequences (generating / prefilling; -1: unknown = all regions).
    // The block cache is sized to them, not to the pool top: an idle conversation's host rows need no cache entries
    // (a 262K conversation idle under t8 kept 1.3 GB of entries away from the expert cache)
    void set_kv_active(long long pos, int n_act = 1) { kv_act_ = pos; kv_act_n_ = n_act; }
    // Hint total new prefill tokens for the current turn so medium continuation prefills (256..8191 tokens)
    // expand the streaming-KV block cache only to FLASH_KV_PF_MID_BLOCKS (default 4096 = 222 MB/card) instead of
    // wiping 3,100 KV-tail EC slots (886 MB/card) on every turn, while >=8K cold prefills still use full kvs_P_.
    void set_pf_new_toks(int n) { kv_pf_prompt_new_ = std::max(kv_pf_prompt_new_, n); }
    int kv_pf_pe_cap(int n) {
        if (n < 256) return 0;
        kv_pf_seen_ += n;
        const int thr = kv_pf_expand_toks();
        if (thr <= 0 || std::max(kv_pf_prompt_new_, kv_pf_seen_) >= thr) return kvs_P_;
        return std::min(kvs_P_, std::max(kvs_dec_P_, kv_pf_mid_blocks()));
    }
    // Portable hybrid AVX2 CPU cold-expert decode lane (shared across all TP ranks W[0..ng-1])
    static void cpu_lane_init(Worker* const* W, int ng);
    void cpu_lane_stop();
    bool cpu_lane_on() const { return cpu_lane_ != nullptr; }
    // Dedicated no-P2P / host-collective single-flag BF16 allreduce (shared across TP ranks W[0..ng-1])
    static void fast_ar_init(Worker* const* W, int ng);
    void fast_ar_stop();
    void pin_gpu_thread() const {
        if (cpu_lane_) cpu_lane_->pin_gpu_rank(p_.rank);
    }
    // KV in RAM: periods the pool may use now (pinned + what the host can still pin, at most periods())
    int kv_ram_periods() const;
    // zero the recurrent state of slot s; keep_lent ([dyn-slots-r3fix] review L7, qe_reset only): a block lent to the expert cache
    // now (released, its cache slots live) stays lent (its first use claims and zeroes it): the seeded groups survive the reset
    void reset_slot(int s, bool keep_lent = false);
    // instantiate (memory_graph.h): on OOM drop every cached graph and retry; false = no graph, the caller runs the
    // captured work eagerly (it never ran)
    // kind: the cache it goes to (FLASH_GRAPH_LOG=1 prints nodes and the free-memory drop of every instantiate)
    bool inst_graph(cudaGraphExec_t* e, cudaGraph_t g, const char* kind = "?");
    bool launch_graph(cudaGraphExec_t& e);  // false: out of memory, every graph dropped, run eagerly (kv_seq.cu)
    int glaunch_calls_ = 0;
    int drop_all_graphs(const cudaGraphExec_t* keep) { return drop_graphs(keep, 1.0); }  // map entries stay (= seen)
    // the least recently launched fraction `frac` of the cached graphs but *keep (1: all); issue #3 D4: an instantiate
    // OOM drops the older half first instead of every graph (a re-capture storm at the same low free memory)
    int drop_graphs(const cudaGraphExec_t* keep, double frac);
    std::unordered_map<cudaGraphExec_t, unsigned long long> xuse_;  // graph exec -> instantiate / launch tick (LRU of
                                                                    // drop_graphs); erased with every destroyed exec
    unsigned long long xtick_ = 0;
    size_t xheld_ = 0;  // cached graphs seen by the last drop_graphs (before it dropped)
    // graph memory budget (memory_graph.h): every cached graph's device memory is estimated at its instantiate from its
    // nodes, and the least recently launched graphs are destroyed before a new one would take the estimated total past
    // gbudget_ (the room the expert budget kept for graphs at load, FLASH_GRAPH_MB; 0 = no budget)
    // (several workers on one card: each gets FLASH_GRAPH_MB / their count, the room was kept once per card)
    // gbytes_ / gpeak_ / gfit_ and the counters below are atomics: qe_graph_info reads them from the server thread
    std::unordered_map<cudaGraphExec_t, size_t> xbytes_;
    size_t gbudget_ = 0;
    std::atomic<size_t> gbytes_{0}, gpeak_{0};
    std::atomic<long long> gfit_{0};  // graphs destroyed to stay in the budget
    std::atomic<long long> gbig_{0};  // graphs larger than the whole budget: run eagerly, nothing evicted for them
    bool gbig_last_ = false;          // the last inst_graph refused its graph for that reason
    std::set<std::pair<const void*, long long>> gbig_keys_;  // run_cached keys refused that way: run eagerly
    // decode-side graph slots refused that way (stable addresses: member arrays and map nodes never erased): not captured
    // again, so a too-big shape runs eagerly without a capture per step (graph_headroom_review2 N1)
    std::set<const cudaGraphExec_t*> gbig_slots_;
    size_t gextra_nodes_ = 0;  // nodes of conditional bodies captured since the last instantiate (lk_chain; not reachable
                               // through the runtime API, added to the next graph's estimate)
    void graph_forget(cudaGraphExec_t x);  // before cudaGraphExecDestroy: its LRU tick and its bytes
    void graph_list(const cudaGraphExec_t* keep, std::vector<std::pair<unsigned long long, cudaGraphExec_t*>>& all);
    int graph_fit(size_t need, const cudaGraphExec_t* keep, bool pf_only = false);
    // prefill-side graph admission (FLASH_PFGRAPH_WINDOW): a prompt-shaped key is captured only when it came back
    // within the last N prefill-side calls, and a prefill-side graph never evicts a decode-side one (runs eagerly)
    static int pf_window() { static const int w = env_int("FLASH_PFGRAPH_WINDOW", 64); return w; }  // 0 = off
    std::map<const void*, std::map<long long, unsigned long long>> pf_seen_;   // key -> pf_calls_ stamp of its last use
    std::map<std::pair<const void*, long long>, unsigned long long> pf_cool_;  // key refused for room -> stamp
    std::map<std::pair<const void*, long long>, std::thread::id> eager_tid_;  // [q4int2-review M4] thread of a key's last eager run
    unsigned long long pf_calls_ = 0;   // every call of a prefill-side graph cache
    bool pf_noroom_last_ = false;       // inst_graph: the last refusal was "no room among the prefill-side graphs"
    std::atomic<long long> pf_eager_{0};   // prefill-side steps run eagerly by the window (/api/stats graphs pf_eager)
    std::atomic<long long> pf_noroom_{0};  // ... refused for room (decode graphs keep the budget; pf_noroom)
    int graph_drop_pf(const cudaGraphExec_t* keep);  // drop every prefill-side graph except *keep
    // emergency VRAM reserve (FLASH_OOM_RESERVE_MB, default 64, inside the margin; with no host-registration plan it
    // is added to the margin): freed first when an instantiate or a launch runs out of memory, then one more try;
    // taken again only with real headroom after kRetakeAfter good instantiates / launches (kv_seq.cu)
    void* oom_res_ = nullptr;
    size_t oom_res_bytes_ = 0;
    bool oom_res_async_ = false;  // from the stream-ordered pool (freed without a device-wide sync)
    int oom_ok_ = 0;              // good instantiates / launches since the last out-of-memory
    static constexpr int kRetakeAfter = 64;
    void oom_reserve_take(bool retake = false);
    bool oom_reserve_free();
    bool graph_skip() { return gcool_.skip(); }        // a missing graph is not captured now (after a failed retry)
    bool graph_refused(const cudaGraphExec_t* e) const { return !gbig_slots_.empty() && gbig_slots_.count(e); }
    bool graph_too_big(cudaGraph_t g) const;
    int slot_prev_m(int s) const { return s == cur_slot_ ? prev_m_ : sprev_.at(s); }  // pending commit rows of slot s
    int rope_shift(int s) const { return mmdel_h_.empty() ? 0 : mmdel_h_.at(s); }  // multimodal RoPE shift of slot s
    void set_slot_prev_m(int s, int v) { if (s == cur_slot_) prev_m_ = v; else sprev_.at(s) = v; }
    // KV rows of the positions [t0, t1) of the region at period `base` (kv_pieces: the current slot's region)
    void kv_pieces_at(int base, int t0, int t1, std::vector<Piece>& out);
    // [park-lossless] write: the caller restores a blob of `bytes` into the pieces (fp16 slot storage: an fp32 state goes
    // into the bound slot's workspace, an fp16 one into the storage); read (default): the state as it is now (wide 0: fp16).
    // rows (with pend): the pending rows the blob holds; -1: those the slot has now (state_rows)
    struct StateIo { bool write = false; size_t bytes = 0; int wide = -1, rows = -1; };
    void state_pieces_of(int s, bool pend, std::vector<Piece>& out, const StateIo& io);
    void state_pieces_of(int s, bool pend, std::vector<Piece>& out) { state_pieces_of(s, pend, out, StateIo{}); }
    // an archived end state holds only the pending rows in use (of MAXP); pipeline stages (arch16_) all of them
    static constexpr int PEND_MAX = MAXP;
    int state_rows(int s, int rows = -1) const { return arch16_ ? (int)MAXP : std::clamp(rows < 0 ? slot_prev_m(s) : rows, 0, (int)MAXP); }
    // slot s's state exists only in the workspace at more precision than its storage holds (fp16 slots): leaving it rounds
    bool state_wide(int s) const { return !arch16_ && s == cur_slot_ && ws_live_ && slots_.at(s).s16; }
    // ... but the workspace was last filled from fp16 storage (a shared prefill pass or a batched step in between)
    bool ws_from16() const { return ws_from16_; }
    // pipeline stages (mode B): the stage threads bind slots between a state's size query and its copy, so their archived
    // states keep one layout, the storage's (fp16 S with fp16 slots)
    void set_arch16() { arch16_ = true; }
    bool arch16_ = false, ws_from16_ = false;
    // KV of positions [0, ntok) from the region at period `from` to the one at `to` (D2D, chunks in ascending order:
    // safe when moving down)
    void kv_move(int from, int to, int ntok);
    // batched speculative steps over several slots (step_rows.cuh): segment i = slot slots[i] (KV region at period
    // bases[slot] for every slot), k drafts each, at most lims[i] of them accepted; out[i * 64 ..] / cnt[i] per segment
    // [q35-lookup] rows (optional): rows of each segment (1 + its drafts, <= MAXP; default k + 1), <= MAXM in all
    // [forced-batch] fo (optional): per row of the step, the token that row emits whatever the head says (-1: none; the
    // rows of a forced segment: its forced tokens, every draft accepted up to its limit; qe_force)
    void batch_launch(const int* slots, const int* bases, const int* lims, int nseg, int k, const int* rows = nullptr,
                      const int* fo = nullptr);
    void batch_finish(int* out, int* cnt);
    // [qfn-bdec4-ahead] a batched step launched ahead and not wanted: wait for it, keep nothing (it committed the rows of
    // the step before it); slot_spec_reset: the slot's speculative rows from the host's view (as spec_init does for the
    // bound slot: verify row = the pending token + k copies, position pos, nothing pending to commit)
    void batch_discard();
    void slot_spec_reset(int s, int last_tok, int k, int pos, int h1, int h0, bool keep_commit = false);
    // [k0-batch-bug] k = 0 batched steps: the rows of n slots from the host view, rows = {slot, token, pos, h1, h0} x n
    // (commit count = slot_prev_m); one upload + one kernel, no sync ([q4int2-review M7])
    void slots_spec_reset_k0(const int* rows, int n);
    int* k0rows_d_ = nullptr;
    int* k0rows_h_ = nullptr;  // (pinned staging; k0rows_ev_: its last copy)
    cudaEvent_t k0rows_ev_ = nullptr;
    // the launch ahead saves every slot's speculative rows first; a drop restores the dropped slots' rows from that copy
    // (the same drafts verified next, so the next step's rows are those the dropped one had: output unchanged), with
    // nothing pending to commit (the dropped step committed it)
    void batch_launch_ahead(const int* slots, const int* bases, const int* lims, int nseg, int k, const int* rows = nullptr,
                            const int* fo = nullptr) {
        bsave_ = true;
        batch_launch(slots, bases, lims, nseg, k, rows, fo);
        bsave_ = false;
    }
    void slot_spec_restore(int s);
    // [park-lossless] the single-sequence step launched ahead: saved before its launch, put back when it is dropped
    void ahead_save();
    void ahead_restore();
    __half* ck16_ = nullptr;  // FLASH_CKPT_FP16: fp16 staging of a D3 checkpoint's S slice (cp_ck_out)
    int* abk_ = nullptr;  // verify row [MAXM], {pos, commit}, committed pair, sampling counter (device)
    int abk_kv_ = 0, abk_mode_ = -1, abk_pos_ = 0;
    SampleParams* sps_bk_ = nullptr;  // every slot's sampling parameters before a batched launch ahead (the counters)
    bool bsave_ = false;
    int *svt_bk_ = nullptr, *svp_bk_ = nullptr, *svh_bk_ = nullptr;
    // pipeline stages (exchange_pp.cpp decode_batched): copy the per-slot speculative state out of the last stage and into
    // the others, SPEC_ROW ints per slot (verify tokens, {pos, commit}, committed pair, host position, pending commits)
    static constexpr int SPEC_ROW = MAXM + 7;
    void spec_state_get(const int* slots, int n, int* buf);
    // [qfn-ttft-park] slot s's per-slot rows for a parked reply: speculative state (SPEC_ROW ints, with the drafts), sampling
    // parameters (with the counter) and flag, penalty counts when pen; restore writes them into slot s (any slot)
    void park_save(int s, bool pen, std::vector<char>& out);
    void park_restore(int s, bool pen, const std::vector<char>& in);
    bool lp_slot_on(int s) const { return lp_of(s) != nullptr; }
    void spec_state_set(const int* slots, int n, const int* buf);
    // the next step's verify drafts of slot (1..n of its speculative row): a constrained step's planned drafts (mode B)
    void set_slot_drafts(int slot, const int* d, int n);
  private:
    int* spec_h_ = nullptr;  // pinned scratch of spec_state_get
  public:
    void sv_load();          // the bound slot's speculative state from its stash (after batched steps / a switch)
    void ws_ensure();        // the bound slot's recurrent state into the workspace (after batched steps)
    void sv_set_live() { sv_live_ = true; }  // spec_init wrote the bound slot's state
    // teacher-forced evaluation (flash_run FLASH_TF): this card's logits slice of the last forward's m rows (permuted
    // order) and its row -> token map
    int vslice() const { return p_.voc1 - p_.voc0; }
    void copy_logits(float* host, int m) {
        CUDA_CHECK(cudaSetDevice(dev_));
        CUDA_CHECK(cudaMemcpy(host, logits_, (size_t)m * vslice() * 4, cudaMemcpyDeviceToHost));
    }
    // [q35-mtpft] FLASH_TF_HID: the last forward's trunk residual rows (the MTP's hidden input, fp32 [m][RW])
    void copy_rsave(float* host, int m) {
        CUDA_CHECK(cudaSetDevice(dev_));
        CUDA_CHECK(cudaMemcpy(host, Rsave_, (size_t)m * RW * 4, cudaMemcpyDeviceToHost));
    }
    void copy_lmap(int* host) {
        CUDA_CHECK(cudaSetDevice(dev_));
        CUDA_CHECK(cudaMemcpy(host, lmap_, (size_t)vslice() * 4, cudaMemcpyDeviceToHost));
    }
    int next_drafts(int slot, int k, int* out);  // the drafts slot's next step verifies (MTP drafts; device read)
    void set_bhist(int slot, const int* ids, int n);  // batched lookup: the slot's token history (prompt + emitted)
    bool batch_lookup() const { return blk_; }
    float bgpu_last_ = 0.f;           // [f1-gpums] GPU time of the last batched step (was a vector of every step; only its last element was read)
    unsigned long long bsteps_ = 0;  // batched steps finished on this worker
  public:
    float last_batch_ms() const { return bgpu_last_; }
    // activation steering (QE_STEER / QE_STEER_DIR, steer.h): nv vectors, w = [nv][2 modes][LAYERS][H] with the
    // sidecar strength folded in (add: alpha v; project: sqrt(alpha) unit v), vector v present on layers flo[v]..fhi[v];
    // applied to every HC stream of the residual at the output of the slot's layers. Set once after alloc_state,
    // before any forward (graphs capture the buffer addresses).
    void set_steer(int nv, const int* flo, const int* fhi, const float* w);
    bool steer_loaded() const { return steer_w_ != nullptr; }
    // per slot: the vector (-1: off, the default), its mode (0 add, 1 project), layers lo..hi (inside the vector's) and
    // scale (device values at fixed addresses: no graph changes)
    void set_steer_slot(int s, int vec, int mode, int lo, int hi, float scale);
    int steer_vec(int s) const { return steer_w_ ? steer_sl_h_.at((size_t)s * 4) : -1; }
    // activation capture (qe_capture, eager prefill): per layer the sum over rows >= skip of the layer output's stream
    // mean; cap_begin zeroes, cap_skip sets the rows to skip in the next forward, cap_end copies out [LAYERS][H]
    void cap_begin();
    void cap_skip(int skip) { cap_skip_ = skip; }
    void cap_end(float* host);
    void selwin_report();  // FLASH_SELWIN: selected blocks vs recent-position windows / a recency cache (stderr)
    void kvs_report();  // KV streaming: block cache hits / misses / host fallbacks (stderr)
    bool kv_stream() const { return kvs_; }
    bool kv_int8() const { return kv_i8_; }
    static bool prefill_borrow_tails(WeightFormat format, int n, int base, bool staged, bool extension_lent) {
        return n > base || (format == WeightFormat::Int8 && staged && extension_lent);
    }
    long long kv_pool_positions() const { return kvs_ ? (long long)rows_ / p_.own * p_.period : 0; }  // FLASH_KV=ram: the pool
    bool ec_enabled() const { return ec_on_; }  // dynamic expert cache on (cold groups exist, FLASH_EC != 0)
    // [dyn-slots-r0] the slot-block view for the driver's slot pick (kv_slots.h): lending on, slot s's block lent (no
    // conversation: released and not claimed since; ss_want_ is atomic: released on the driver thread, claimed on either)
    bool ss_lending() const { return ss_on_; }
    bool ss_lent(int s) const { return ss_on_ && s >= 0 && s < 64 && ((ss_want_.load() >> s) & 1ull); }
    // [dyn-slots-r3] lazy slot memory (FLASH_SLOT_LAZY, default on with VMM): the state blocks of slots 1..M-1 are reserved
    // address space at load; ss_map backs slot s's block (physical chunks; the room from resident expert chunks moved to host,
    // vram_reclaim, never dalloc); false: no VRAM for it (nothing kept). ss_unmap undoes a map whose slot was never used (the
    // other ranks refused). A backed block stays backed (lent to the expert cache while its slot holds no conversation)
    bool ss_backed(int s) const { return s < 0 || s >= 64 || ((ss_mapped_.load() >> s) & 1ull); }
    bool ss_lazy() const { return ss_lazy_; }
    bool ss_map(int s);
    void ss_unmap(int s);
    // [dyn-slots-r3fix] (review M2) could this rank back slot s's block now (free + movable resident bytes >= block + low mark)?
    // No side effects: the driver maps only when every rank says yes. (review L4) ss_map_host: the block in host memory, the
    // last resort of a touch outside acquire_slot (slower, never a fault)
    bool ss_can_back(int s);
    bool ss_map_host(int s);
    size_t vram_movable();  // resident expert bytes vram_reclaim could move to host now (bounded as ss_map's passes)
    unsigned long long ss_mapped_mask() const { return ss_mapped_.load(); }
    std::atomic<long long> ss_map_n_{0}, ss_map_us_{0}, ss_map_moved_{0};  // maps done, their time, resident bytes moved for them
    // the expert cache learns nothing while frozen (decode calibration: its dummy steps must not change which groups are
    // resident, the later steps' outputs depend on it): touches dropped, no scores, no admissions; unfreeze clears them
    void ec_freeze(bool on);
    // KV streaming: the host rows of the region at period `base`, positions [t0, t1) changed (archive restore, moves):
    // drop their cached blocks in every layer (stream order)
    void kv_inval(int base, int t0, int t1);

private:
    struct SlotState {
        std::vector<float*> S, conv_hist, conv_pend, rec_pend, ple_hist, ple_pend, ik_tail;  // per layer (+ MTP ik_tail)
        unsigned* stepc = nullptr;
        bool s16 = false;  // [scale-s16] S stored as fp16 (slot storage with FLASH_STATE16; the workspace is always fp32)
    };
    struct GraphSet {
        cudaGraphExec_t g[2][2][MAXM + 1] = {}, mg[2][2][MAXM + 1] = {}, sg[2][2][2][MAXM] = {};
        std::map<long long, cudaGraphExec_t> pg, pbg;
    };
    struct KvBase { uint8_t *kc, *vc; float *ks, *vs; bf16* ikb; const KvMap* hm; };  // hm: streamed rows (host)
    std::vector<SlotState> slots_;
    std::vector<GraphSet> gstash_;
    std::vector<int> gbase_, sprev_;
    unsigned* mask_d_ = nullptr;       // constrained: masks of the bound slot's step (device)
    int* ban_d_ = nullptr;             // [tool-choice-ban] [slots][BAN_W] (device): count, local rows (set_ban)
    int* bcur_d_ = nullptr;            // the bound slot (device; the single-sequence heads' rows)
    bool ban_any_ = false;             // a ban was ever set: the target heads apply ban_d_ (sticky, set_ban)
    const int* ban_rows_ = nullptr;    // slot of every head row in a batched / multi-prompt head (nullptr: the bound slot)
    void ban_bind(int s);              // bcur_d_ = s on st_ (ordered with the heads)
    std::vector<int> ban_inv_;         // token -> this card's local row (-1: not on this card), built at the first ban
    void ban_apply(int m, int n, const int* rows);  // ban_any_: the m head rows' banned tokens (logits_ width n) -> -inf
    void ban_inv_init();               // builds ban_inv_ once (first ban / bias)
    // [logit-bias] every slot's table on this card (d: allocated at its first bias; m: the map in it; on: in use) and the
    // slot -> table pointers on the device (null: none)
    struct BiasTab { float* d = nullptr; std::shared_ptr<const BiasMap> m; bool on = false; };
    std::vector<BiasTab> btabs_;
    const float** bptr_d_ = nullptr;
    bool bias_any_ = false;            // a bias was ever set: the target heads apply bptr_d_ (sticky, set_bias)
    float* bias_tab_alloc(size_t bytes);
    void bias_apply(int m, int n, const int* rows);   // += on the m head rows' logits
    void bias_cand(int m, int R, const int* rows);    // += on the two-stage head's exact candidate values
    void bias_trim(int m, int R, int keep, const int* rows);  // rows without a table: only their first `keep` candidates
    void bias_floor(int m, const int* rows);          // gathered sampling candidates: banned ones out when others remain
    bool con_ = false;                 // the bound slot is grammar-constrained
    std::vector<BCon> bcon_;           // [q4-grammar-batch] constrained segments of the next batch_launch (set_bcon)
    bool bmask_ = false;               // the batch being launched has mask rows (graph key bit)
    const int* mrows_ = nullptr;       // device mask flag per head row (bseg_d_ + kBsegMr) while such a batch's head runs
    unsigned* mpool_d_ = nullptr;      // [MAXM][MASK_WORDS] mask rows of a batch (row r: head row r), allocated at start-up
    void mask_rows_apply(int m, int n, const int* map);  // mrows_: rows with a flag keep only their mask's tokens
    std::vector<char> con_slot_;
    std::vector<float*> lp_host_;      // logprobs: per slot, pinned [MASK_ROWS][vocab slice]; kept once allocated
    std::vector<char> lp_slot_;
    std::vector<int> lp_map_;          // this card's row -> token
    float* lp_h_ = nullptr;            // the bound slot's (a constrained batch of one: that slot's) buffer, null: off
    float* lp_of(int s) const { return lp_slot_.empty() || !lp_slot_[s] ? nullptr : lp_host_[s]; }
    void lp_copy(int m) {              // (stream order: after this head's gemv, before its mask; lp_on(): never in a graph)
        if (lp_h_) CUDA_CHECK(cudaMemcpyAsync(lp_h_, logits_, (size_t)std::min(m, (int)MASK_ROWS) * (p_.voc1 - p_.voc0) * 4,
                                              cudaMemcpyDeviceToHost, st_));
    }
    bool lp_on() const { return con_ && lp_h_; }
    // [q4-stop-ahead] pinned [slots][MAXM + 1] speculative rows after a watched batched step (set_bwatch)
    int* drh_ = nullptr;
    bool bwatch_ = false, bwatch_last_ = false;
    // [q4-logprobs-batch] device reduction of a batched step's rows (lpb_: during a launch with a batched logprobs slot)
    float* lpc_d_ = nullptr;           // [MAXM][kTopK][2] (value, token as int bits), sorted descending
    double* lps_d_ = nullptr;          // [MAXM][LP_PARTS][2] (max, sum exp(x - max))
    float* lpx_d_ = nullptr;           // [MAXM][kTopK] exact (rescored) values of the list entries, NaN: screen only
    float* lpc_h_ = nullptr;           // pinned copies of all three, written after the step (outside its graph)
    double* lps_h_ = nullptr;
    float* lpx_h_ = nullptr;
    bool lpb_ = false, lpb_last_ = false;
    std::vector<std::vector<float>> lpst_c_;   // per slot: its rows of the last batched step with the reduction
    std::vector<std::vector<double>> lpst_s_;
    std::vector<std::vector<float>> lpst_x_;
    std::vector<int> lpst_n_;
    void lp_reduce(int m, int n);  // (in the target head, right after its gemv: raw logits; local ids)
    // after the head's exact rescore (ws: the INT4-screen candidates, else none): the entries' exact values, ids -> tokens
    void lp_done(int m, int n, const int* map, const H4Ws* ws, int R);
    float* lpdbg_d_ = nullptr;         // FLASH_LP_CHECK=1 (debug): the raw rows too, for qe_logits_read (full-row check)
    std::map<long long, cudaGraphExec_t> cgraph_;  // constrained step graphs (sampling, selection, kv, kd)
    SampleParams* spslot_ = nullptr;  // per slot (device): the bound slot's live copy is sp_
    std::vector<char> sson_;          // per slot: sampling on (temperature > 0)
    std::vector<int> stopk_;          // [q35-h4samp] per slot: its top_k (host mirror of set_sampling, kTopK = none)
    bool h4_sample_ok() const;        // the sampled heads may take the two-stage candidates (FLASH_HEAD4R_SAMPLE)
    void h4_cand(int m, const int* banrows);  // INT4 screen (+ masks / bans) + exact rescore of the top 64 -> cand_
    int* sson_d_ = nullptr;           // the same flags on the device (batched sampling)
    bool bsamp_ = false;              // the batched step being built samples (some slot has temperature > 0)
    PenState* pen_ = nullptr;         // per slot penalty counts (pen_state_bytes(VOCAB) each)
    PenState* pen_of(int s) const { return (PenState*)((char*)pen_ + (size_t)s * pen_state_bytes(VOCAB)); }
    int* nolk_d_ = nullptr;           // per slot: 1 = no lookup drafts (batched steps)
    static constexpr int kPenSeedMax = 8192;
    int* pseed_d_ = nullptr;          // set_penalty's seed tokens (device, kPenSeedMax)
    bool vchain_ = false;             // trunk rows are verify rows of one sequence (penalty: rows see earlier rows)
    void head_sample_b(int m, int* dst, const int* rs = nullptr, const int* ext = nullptr);  // rs: slot of every row (default rslot_); ext: verify rows' next inputs ([pen-par])
    std::vector<unsigned long long> guse_;  // per slot: last use of its graph set (LRU bound FLASH_SLOT_GRAPHS)
    unsigned long long gtick_ = 0;
    std::vector<KvBase> kvb_;   // slot-0 (pool start) KV pointers per layer, MTP last
    int cur_slot_ = 0, cur_base_ = 0;
    long long ctx_off_ = 0, kv_top_ = 0, kv_act_ = -1;  // expert cache: positions of the current region's start / of all regions
    int kv_act_n_ = 0;  // active sequences (for KV block-cache decode scaling)
    void alloc_slots();
    void bind_slot(int s, int base);
    int* rbcur_ = nullptr;   // [XROWS] KV region start row of the bound slot (read by the single-sequence kernels)
    // [q4cp] context-parallel prefill (cp_link)
    Worker* cp_peer_ = nullptr;
    unsigned* cpflag_ = nullptr;   // [LAYERS + 1] the peer writes the batch seq of each layer's pushed state (own memory)
    unsigned* cpctr_ = nullptr;    // [LAYERS + 1] push completion counters
    int* cpdv_ = nullptr;          // device [want, mine, pos, n]
    int* cpdh_ = nullptr;          // pinned host copy of cpdv_ + [4] step value
    void* cptab_ = nullptr;        // device CpEnt table
    size_t cptab_n_ = 0;
    std::vector<int> cpoff_;       // [LAYERS + 2] entry ranges per layer (LAYERS: the MTP layer)
    cudaStream_t cpst_ = nullptr;
    std::atomic<int> cp_hw_{-1}, cp_hp_{-1};  // [cp-stall] last layer whose wait / push the host thread has enqueued (this batch)
    cudaEvent_t cpev_ = nullptr, cpjn_ = nullptr;
    bool cp_set_ = false;          // cp_next called for the coming batch
    void cp_wait(int li);
    void cp_push(int li);
    // [cp-host] D3 without peer access (WDDM / no P2P): each push goes into this worker's pinned, mapped host staging
    // (one slot per table entry, sized for a whole batch), the batch's rows into cph_hdr_ and the layer's seq into
    // cph_flag_ (host memory both cards map); the peer waits on that flag and copies the slots into its own buffers
    // (k_cp_pull, from cp_wait). Off (P2P stores into the peer, as before) whenever the cards have peer access.
    bool cph_ = false;
    char* cph_stage_ = nullptr;          // pinned mapped staging of this worker's pushes
    size_t cph_bytes_ = 0;
    unsigned* cph_flag_ = nullptr;       // [LAYERS + 1] pinned mapped: the seq of each layer's pushed state
    long long* cph_hdr_ = nullptr;       // [LAYERS + 1][2] pinned mapped: (first row, rows) of each layer's push
    std::vector<long long> cph_slot_;    // [entries] staging offset of each table entry (+1: the end)
    int cph_rows_ = 0;                   // rows of the largest batch a slot holds
    void* cptab_pull_ = nullptr;         // device CpEnt table: the peer's slots -> this worker's buffers
    void cp_host_stage();                // (cp_link, host mode) the staging for this worker's pushes
    void cp_table(std::vector<CpEnt>& t, std::vector<int>& off) const;  // the push table: this worker's buffers -> the peer's
    // [q35-d3-ckpt] the state copy (cp_snap_init): device buffer, its CpEnt table (kind 0 entries), entry ranges per layer
    // (LAYERS: the MTP layer), per-layer offsets of S / conv history / PLE history / key tail in it (-1: none)
    char* snap_ = nullptr;
    void* snaptab_ = nullptr;
    size_t snap_n_ = 0, snaptab_n_ = 0;
    std::vector<int> snapoff_;
    std::vector<long long> so_s_, so_c_, so_p_, so_i_;
    cudaStream_t ckst_ = nullptr;
    void cp_snap(int li);
    // multimodal RoPE (MmPos, above): {bound slot, its shift}, shift per slot, chunk table (+ host copies)
    int *mmcur_ = nullptr, *mmdel_ = nullptr, *mmtab_ = nullptr;
    MmPos mm_;  // the three above, as every RoPE kernel of this worker takes them
    int mmtab_rows_ = 0, mmtab_slot_ = -1;
    std::vector<int> mmdel_h_;
    void mm_init(int ns);
    bool ws_live_ = false;   // the workspace holds the bound slot's state (else its storage does)
    SlotState ws_state() const;
    void pieces_of(const SlotState& q, int rows, std::vector<Piece>& out) const;
    void ws_copy(int s, bool to_storage);
    void ws_save();
    // batched steps
    float** tab_ = nullptr;          // device pointer tables [TB_N][LAYERS + 1][slots] of the per-slot state
    std::vector<int> kvi_;           // layer (MTP = LAYERS) -> kvb_ index
    unsigned* stepcs_ = nullptr;     // [slots] step counters (rec_pend parity)
    int *svt_ = nullptr, *svp_ = nullptr, *svh_ = nullptr;  // per slot: next verify tokens [MAXM + 1], {pos, commit}, committed pair
    std::vector<int> svpos_;         // per slot: host position of the next verify row
    bool sv_live_ = false;           // vtok_ / posd_ / hist2_ hold the bound slot's state (else its stash row does)
    int *kvrb_d_ = nullptr, *kvrb_h_ = nullptr;  // [slots] KV region start row
    // [kBsegWords]: segment slots [MAXM], accept limits [MAXM], row starts [MAXM + 1] ([q35-lookup]), identity row starts
    // (one row per segment: the MTP chain passes) [MAXM + 1], [forced-batch] forced output token per row [MAXM] (-1: none)
    // [q4-grammar-batch] mask flag per row [MAXM] (1: the row's mask is row r of mpool_d_)
    static constexpr int kBsegId = 3 * MAXM + 1, kBsegFo = 4 * MAXM + 2, kBsegMr = 5 * MAXM + 2, kBsegWords = 6 * MAXM + 2;
    int *bseg_d_ = nullptr, *bseg_h_ = nullptr;
    int* bsrow_h_ = nullptr;         // bseg_h_ + 2 * MAXM (host view of the row starts)
    int* rjb_ = nullptr;             // [MAXM] draft index of each row (k_bmeta)
    int blk_got_[MAXM] = {};         // [q35-lookup] per segment of the last step: long lookup drafts found for its next step
    int blk_hi_ = 0, blk_lmax_ = 0;  // FLASH_BLK_HI / FLASH_BLK_LMAX (0: no long lookup rows)
    int *rpos_ = nullptr, *rbase_ = nullptr, *rslot_ = nullptr, *bvt_ = nullptr, *bpn_ = nullptr;  // per row / segment
    int *chpos_ = nullptr, *chbase_ = nullptr, *bacc_ = nullptr, *bdr_ = nullptr;
    float* Rminb_ = nullptr;         // [MAXM][RW] MTP chain inputs per segment
    int *bem_h_ = nullptr, *bem_ = nullptr;  // host-mapped [MAXM][MAXM + 2] emitted tokens per segment
    std::map<long long, cudaGraphExec_t> bgraphs_;
    bool blk_ = false;               // FLASH_BATCH_LOOKUP: lookup drafts in batched steps
    int blk_min_ = 8;                // shortest match used (FLASH_BATCH_LK_MIN)
    int *hdb_ = nullptr, *hnb_ = nullptr, *blkcnt_ = nullptr;  // per-slot histories [slots][max_ctx + 64], lengths
    unsigned long long* lkbb_ = nullptr;  // [MAXM] best match per segment
    unsigned long long* lkc_ = nullptr;
    unsigned long long* blkccnt_ = nullptr;
    int bnseg_ = 0;
    std::vector<int> bslots_;
    float* const* tab(int kind, int li) const;
    void sv_stash();
    // (srow: device row starts of the nsg segments, [nsg + 1])
    void ple_b(Layer& L, int li, int m, const int* srow, int nsg);
    void gdn_b(Layer& L, int li, int m, const int* srow, int nsg);
    void qsa_b(Layer& L, int li, int m, const int* rp, const int* rb, const int* rs, const int* srow, int nsg);
    void trunk_b(int m, const int* toks, int nseg, const int* srow);
    void bdump(int li, int part, int m, int rps);
  public:
    void moe_dn_1w();
  private:
    void mtp_core_b(int m, bool chain, const int* toks, int* out, const int* rp, const int* rb, const int* rs, const int* srow, int nsg);
    void batch_body(int nseg, int k, int m);
    void* dalloc(size_t bytes);
    void dalloc_oom(size_t bytes);   // dalloc's out-of-memory stop (message, then throw / exit 3 at load)
    void* dalloc_try(size_t bytes);  // as dalloc, but nullptr when the card is out of memory (an optional buffer)
    // VRAM taken by other processes while serving (vram_*, engine.cu; club-3090 #1918): the resident expert groups
    // (L.groups) live in VMM chunks that move to host-pinned VMM memory at the same address when the card's free memory
    // falls below FLASH_VRAM_LOW_MB (kernels, gmap tables and captured graphs keep their addresses and read those
    // groups zero-copy, as cold groups) and come back when it stays above the target. FLASH_VRAM_ADAPT=0: off
    struct VChunk { char* va; size_t bytes; unsigned long long hdev, hhost; double hot; bool host; };
    std::vector<VChunk> vch_;            // every layer's chunks; coldest first once the load is done
    bool vadapt_ = false;                // chunks exist and the moves are allowed (one worker per card)
    bool vready_ = false;                // serving: the check runs, a failed serving-time dalloc reclaims and retries
    unsigned long long vtmp_ = 0;        // a VA range for staging the moves (vtmp_bytes_)
    size_t vtmp_bytes_ = 0, vhost_bytes_ = 0;
    double vlast_ = 0, vhigh_since_ = 0, vlog_ = 0;
    size_t vlog_moved_ = 0;
    qe_gpu_others::Watch vwatch_;        // what other processes took on this card (memory_others.h)
    std::atomic<std::thread::id> vtid_{};  // the serving thread of this worker (the only one that moves its chunks)
    double vback_ = 0;                   // no staging before this time (mode A: the pipeline held the moves)
    bool vhost_short_logged_ = false;
    // [i71-vision-lend] free bytes before the first lend of an episode (vram_lend while nothing was host-backed; -1: none
    // pending): the way back may fill the card down to that level (below the low mark when the card ran there before),
    // else the groups the encoder borrowed stayed host-backed (read zero-copy every step) until a restart. vlend_sum_:
    // free + own device bytes then; untracked growth during the episode (lazily made engine workspaces / graphs, what
    // torch keeps) lowers that level by as much (as it lowers the free memory without a lend) instead of keeping as many
    // lent groups host-backed
    long long vlend_free_ = -1, vlend_sum_ = 0;
    std::vector<const Worker*> card_peers_;  // [q4-vram-cw] (card_peer_add)
    long long card_peer_bytes(long long* slack) const;
public:
    // [q4-vram-cw] another worker of this process on this card (a D3 context-parallel worker, a pipeline stage): its
    // device bytes and captured graphs are this process's, never "other processes'" growth in vram_tick (container
    // NVML without per-process usage judged them as pressure: expert groups to host that never came back)
    void card_peer_add(const Worker* w) {
        if (w && w != this && w->dev_ == dev_ && std::find(card_peers_.begin(), card_peers_.end(), w) == card_peers_.end())
            card_peers_.push_back(w);
    }
    bool vram_owner_here() const { return vtid_.load() == std::this_thread::get_id(); }
    // the expert cache's live / total slots, published by this worker's own thread (ec_tick, every 64 launches): read
    // from other threads (the pressure-driven idle reclaim) without touching the cache's state
    std::atomic<int> ec_live_pub_{0}, ec_cap_pub_{0};
    // [i86-vision-decode] for the idle reclaim too: cold groups without a slot even with every lendable state block lent
    // (0: the cache is not short) and the cache slots one sequence slot's state block holds ([qfn-bdec-lend])
    std::atomic<int> ec_short_pub_{0}, ec_ss_per_pub_{0};
    // [dyn-slots-r0] cache slots with every lendable block lent minus the cold groups (negative: short by that much; a
    // grow is free while spare >= (claimed blocks + 1) x per), and per slot the resident cache groups its lent block holds
    // (the grow pick takes the block that drops the fewest)
    std::atomic<long long> ec_spare_pub_{0};
    std::atomic<int> ss_res_pub_[64] = {};
    // [dyn-slots-r0] claims that took a lent block back: count, time (us, sum / max), cached groups they dropped
    std::atomic<long long> ss_claim_n_{0}, ss_claim_us_{0}, ss_claim_max_us_{0}, ss_claim_drop_{0};
    unsigned long long ec_pub_n_ = 0;
    // the load is done (qe_create's end): the VRAM-pressure check runs, a serving-time dalloc reclaims instead of the
    // load-time stop; logs once when the resident groups cannot move (no VMM chunks)
    void set_serving();
private:
    cudaStream_t vst_ = nullptr;         // the moves' copies
    char* vmm_groups(size_t bytes, const std::vector<double>& hot);  // nullptr: not available (dalloc instead)
    void vram_tick();                    // before every launch (ec_tick): the free-memory check, every FLASH_VRAM_CHECK_MS
    size_t vram_reclaim(size_t need, const char* why);  // chunks to host until `need` more bytes are free (bounded); bytes freed
    size_t vram_regrow(size_t max_bytes);                // host chunks back to the device, then shed fx pieces; bytes
    // [q4-i59 M3a] the fx slots' 256 MB pieces (ec_add_free): slots [s0, s0 + n) of ec_slots_, held or given back
    struct FxPiece { char* base; int n; int s0; bool held; };
    std::vector<FxPiece> fx_pieces_;
    size_t fx_off_bytes_ = 0;            // bytes of fx pieces given back under VRAM pressure (counted like host-backed chunks)
    size_t ec_fx_shed(size_t need);      // fx pieces freed (their groups read from host again) until `need` bytes; bytes freed
    size_t ec_fx_regrow(size_t max_bytes);  // one given-back fx piece allocated again (empty slots, admissions refill); bytes
    size_t vram_move(bool to_host, size_t want);  // up to FLASH_VRAM_STEP_MB of chunks to host / back; bytes moved
    void vram_quiesce();                 // every stream of this worker idle (no kernel reads a chunk being moved)
    size_t vram_host_bytes() const { return vhost_bytes_; }
    void body(int m);
    void body_mtp(int m, bool chain);
    void head(int m, int* dst, bool draft = false);
    void head_sample(int m, int* dst);
    void trunk(int m, const int* toks);
    void mtp_core(int m, bool chain, const int* toks, int* out, const int* last_row);
    // [qfn-mtp-conf] draft count from the draft head's confidence (single-sequence MTP steps): FLASH_MTP_CONF (on),
    // FLASH_MTP_TAU (running-product threshold), FLASH_MTP_CONF_KMAX (most drafts)
    void cond_if(const int* flag, const std::function<void()>& body);
    bool conf_on_ = false, conf_head_ = false, conf_last_ = false;
    // [q35-mtp-chain] FLASH_MTP_CHAIN: the hidden input of MTP drafts 2..k: pre (the MTP layer's pre-mixer streams of the
    // previous draft, default) | main (the trunk's residual row of the accepted position, every chain step)
    bool mtp_chain_main_ = false;
    bool mtp_chain_main_b_ = false;  // [q35-rev-m2] batched steps (FLASH_MTP_CHAIN_B)
    float conf_tau_ = 0.60f;
    int conf_kmax_ = 5, conf_kmin_ = 3;
    float *cpairs_ = nullptr, *cpairs_all_ = nullptr, *dconf_ = nullptr, *cprod_ = nullptr;
    int* cgo_ = nullptr;
    void mtpconf_rec(int n, int m);  // [qfn-mtp-conf] debug dump of the draft head's confidence (FLASH_MTPCONF)
    void mtpconf_mark(const char* what, int v);
    FILE* mtpconf_f_ = nullptr;
    void spec_body(int k, bool lookup = false, int kd = -1);  // kd >= 0: draft chain length (constrained steps)
    void lk_chain();
  public:
    // guard: rows of the last launch whose lm_head input had non-finite values (bit r = row r), logged; also
    // accumulated for take_nf (FLASH_GUARD: 1 the caller fails those sequences, 2 log only, 3 abort, 0 off)
    unsigned long long nf_check(const char* what, int pos);  // ([scale-m64] one bit per row: up to 64 rows)
    // FLASH_NF_LAYERS=1 (debug, testers): per layer, did its residual hold a non-finite value (first one is printed
    // with the GUARD line): [LAYERS + 1] host-mapped flags
    unsigned* nfl_h_ = nullptr;
    unsigned* nfl_d_ = nullptr;
    void nf_layer(int li, int m);
    // [i73-sm120] FLASH_NF_SITES=1 (debug, testers): the first (layer, site) whose buffer holds a non-finite value, checked
    // after every projection / mixer / MoE / PLE / MTP stage of the decode forward (one tiny kernel per site); printed
    // once when it first appears (any launch, guard or not). [0] first code, [1] hits, [2] launches with a hit
    unsigned* nfs_h_ = nullptr;
    unsigned* nfs_d_ = nullptr;
    unsigned nfs_seen_ = 0;
    int nfs_li_ = 0;
    void nfs(const void* p, size_t n, int kind, int site);  // kind 0 f32, 1 bf16, 2 f16
    void nfs_report(const char* what, int pos);
    unsigned long long take_nf() { const unsigned long long m = nf_pending_; nf_pending_ = 0; return m; }
    void put_nf(unsigned long long m) { nf_pending_ |= m; }  // (flags taken out by take_nf back; pipeline prefill flow)
    int batch_rps() const { return brps_; }
    int corpus_head();
    int corpus_scan_ = 1 << 21;
    int batch_row0(int i) const { return bsrow_h_[i]; }  // [q35-lookup] first row of segment i of the last batched step
    int batch_lk(int i) const { return blk_got_[i]; }    // long lookup drafts the last step found for segment i (0: none)
    unsigned long long batch_corpus_picks();
    int batch_picks();
    int blk_hi() const { return blk_hi_; }
    int blk_lmax() const { return blk_lmax_; }
    void dump_ikb(const char* path, int nb);
  private:
    void alloc_full(Layer& L);
    // expert cache
    void load_groups(const SafeTensors& st, Layer& L, const std::string& pre, const std::vector<char>& isc);
#ifdef QE_Q35
    char* load_sh8(const SafeTensors& st, const std::string& pre, int g);  // [q35-nf4] INT8 shared-expert record
#endif
    void load_deferred_groups();
    // the VRAM a card keeps free after its load-time buffers (FLASH_EC_MARGIN_MB of the card + the host-registration
    // page tables + the graph room on top of the margin, or the emergency reserve without host registrations)
    struct LoadMargin { double user_mb = 256, hostreg_mb = 0, graph_add_mb = 0, total_mb = 256; long long graph_mb = 0; };
    LoadMargin load_margin() const;
    static LoadMargin load_margin_at(int at);  // [q4-two-small-r2fix] (review M2) also before the load (load_margin_total_mb)
    friend double load_margin_total_mb(int at);
    // a load-time staging ring (2 halves of cap groups, the first cap0 of each in pfs_ring_, the rest in the extension
    // pfs_ext_) fitted to the free memory minus keep_b: the extension shrinks first, then the ring; 0 groups: no ring
    // (the cold groups read zero-copy). Never aborts: the ring is an optimization with a fallback
    void pfs_alloc_fit(int cap, int cap0, long long keep_b);
    struct DeferL { const SafeTensors* st; std::string pre; int li; };
    std::vector<DeferL> ec_defer_l_;
    bool ec_defer_ = false;
    void ec_init();
    void ec_tick(int ctx_end, int kind, bool adm = true);  // before every launch: kind 0 decode step, 1 prefill / other
    // [qfn-bdec5-admit] the admissions of ec_tick (candidates into free / victim slots, their copies); adm = false in
    // ec_tick leaves them to ec_admit_late, run after the batched graph launch
    void ec_admissions(std::vector<std::pair<int, int>>& copies, size_t nrest, int cap = -1);
    void ec_issue(const std::vector<int>& killed, const std::vector<std::pair<int, int>>& copies);
    void ec_admit_late(int cap = -1);
  public:
    // [q4-ondemand] FLASH_EC_REFILL (cache slots that the KV takes back hand their groups to empty live slots on the card;
    // empty live slots are refilled by decayed score in non-decode ticks): on where the expert cache runs without the disk
    // tier, pipeline stages or the lazy KV pool
    bool ec_refill_ = false;
    std::vector<std::pair<char*, char*>> ec_rehome_;  // (from, to) device copies of this tick, issued before the kills' zeroing
    bool ec_home_ok(int s2) const;  // a live, empty slot that no big batch borrows
    void ec_refill(std::vector<std::pair<int, int>>& copies, size_t bytes);
    // [q4-ondemand] admission-time placement: live expert-cache slots if the pool top were at top_tok positions (every
    // other kind of slot as it is now), and the cold groups that want a slot; both 0 without the cache
    int ec_live_at(long long top_tok) const;
    int ec_demand() const;
  private:
    void ec_collect();
    ColdTab ctab(const Layer& L) const { return ColdTab(ec_tab_d_ ? ec_tab_d_ + L.coff : nullptr, ec_touch_d_ ? ec_touch_d_ + L.coff : nullptr); }
    // prefill staging of cold groups (own ring pfs_ring_): the copy engine copies a layer's host-backed groups into one half
    // of a device ring two layers ahead; the prefill MoE of that layer reads them through pfs_tab_d_ (ring addresses)
    // sequence-parallel HC in prefill (hcsp_ok): each card runs the hyper-connection reads only on its own rows of
    // every chunk (the rows its all-reduce reduces) and all-gathers x / xh, instead of HC on all rows on every card
    char* agdst_[3][kMaxTp] = {};      // [x, xh, R][rank] batch-row arrays of every card
    unsigned *agflags_ = nullptr, *agseq_ = nullptr, *agscnt_ = nullptr;  // [flags, acks][2 channels][kXchgRanks], [2], [2][2 * kXchgRanks]
    unsigned* agpf_[kMaxTp] = {};      // every card's agflags_
    float *sp_hu_ = nullptr, *sp_hss_ = nullptr, *sp_rinv_ = nullptr;
    __half* sp_hh_ = nullptr;
    unsigned long long* sp_det_ = nullptr;
    void hc_rows(const HcW& w, float* R, float* inj, bf16* x, __half* xh, int m, cudaStream_t s);
    // ch: protocol channel (one per stream); rr: [2 * rank] row range of every card (needed by the host-staged path)
    void row_ag(unsigned amask, int r0, int r1, cudaStream_t s, int ch, const int* rr = nullptr, int rowb0 = 0);
    // staged prefill transfers (comm_.xfer != kXferP2P, comm_select_path): pinned host staging of the row all-gather
    // ([x, xh, R] regions of AG_CAP own rows) and of the QSA exchanges ([4 peers][XROWS][XPER] for q and partials), the
    // host-mapped flag words, the device outbox of the staged exchanges, and the exchange counters of the batch
    static constexpr int AG_CAP = ARU_MAX / 2 + 2;
    char* hag_h_ = nullptr;
    size_t hstage_b_ = 0;               // [q4-two-small-r2fix] bytes of hag_h_ + hx_ (release_failed_load's log)
    unsigned* hagf_ = nullptr;          // [2 channels][data, ack][kXchgRanks senders]
    char* hag_p_[kMaxTp] = {};
    unsigned* hagf_p_[kMaxTp] = {};
    float* xouti_ = nullptr;  // CE: device outbox of the indexer-key exchange
    int xi_k_ = 0;            // indexer exchanges of the batch so far (staged slot parity)
    float *xout_ = nullptr, *xoutc_ = nullptr;  // device outboxes of q / partials
    // host staging: pinned rows of the staged exchanges [kind q, partials, indexer][XSLOT slots][ngpu][XROWS * xper]:
    // one region per kind and slot, so a sender never rewrites rows a peer may still be copying (the receiver's copy of
    // exchange s precedes its flag of s + 1 on its stream; the sender writes slot s again only after that flag)
    float* hx_ = nullptr;
    unsigned *xsw_ = nullptr, *agw_ = nullptr;  // CE: sequence-number words copied into the peers' flags after the rows
    unsigned* hxf_ = nullptr;           // [q, partials, indexer][kXchgRanks senders]
    float* hx_p_[kMaxTp] = {};
    unsigned* hxf_p_[kMaxTp] = {};
    unsigned* xdummy_ = nullptr;        // flag words the send kernels of a staged exchange raise (the copies follow)
    bool xstage_ = false;               // inside a prefill batch (counters aligned by k_xpar_align)
    // [win] host staging without the copy engine (FLASH_XZC, _WIN32 only): bit 2 the row all-gather, bits 4 / 8 / 16
    // the QSA exchanges q / partials / indexer keys (xzc_qx_ bit e) move their rows by SM stores / loads of host-mapped
    // (cudaHostAlloc, identity-mapped) staging rows
    bool xzc_ag_ = false;
    int xzc_qx_ = 0;
    int xq_k_ = 0, xc_k_ = 0;           // QSA exchanges of the batch so far
    void alloc_staging();
    void xchg_send(int e, Xchg& x, int par, int mr, size_t rowb, size_t per, cudaStream_t sx = nullptr,
                   const unsigned* flagw = nullptr);  // flagw: the flag value precomputed (pipelined partials, CE)
    cudaStream_t xcs_ = nullptr;                  // CE: copy stream of the pipelined partial exchange (FLASH_QSA_PIPE_CE)
    cudaEvent_t xcf_ = nullptr, xce_[2] = {};     // its fork event, copy-done event per outbox parity
    bool xce_rec_[2] = {};                        // recorded in this batch (waits / joins only on those: graph capture)  // after the send kernel (into the outbox)
    Xchg xchg_outbox(int e, const Xchg& x, int par, size_t per) const;        // the send kernel's view: outbox + dummy flags
    void trunk_batch_sp(int n, unsigned selmask);
    int pf_units(int n, int* ub, int* cb) const;
    bool hcsp_ok(int n) const;
    char* pfs_ring_ = nullptr;          // [2][pfs_cap_] groups (null: no staging)
    struct PfsRun { int p0, n; char* addr; };
    std::vector<PfsRun> pfs_runs_[2];   // contiguous slot runs of each ring half (one copy per run)
    bool pfs_now_ = false;
    int pfs_cap_ = 0;                   // groups per ring half (layers with more stage the first pfs_cap_, rest zero-copy)
    // ring extension (FLASH_PF_STAGE_XMB, prefill-compute): ring positions [pfs_cap0_, pfs_cap_) of each half live in
    // pfs_ext_, expert-cache slots between big batches (a bt region, as the big-batch buffer tails); a batch without
    // them stages the first pfs_cap0_ groups (pfs_tab0_d_) and reads the rest zero-copy as before
    int pfs_cap0_ = 0;
    char* pfs_ext_ = nullptr;
    bool pfs_ext_lent_ = false;         // the extension is cache slots outside big batches
    bool pfs_full_ = false;             // this batch stages pfs_cap_ groups per layer (else pfs_cap0_)
    // prefill batches from this position on run the QSA attention per row (k_qsa_dec) instead of k_qsa_pfsel
    static constexpr long long kPfselMax = 8192;
    static long long pfsel_max();       // (engine.cu: kPfselMax or the Qwen4 default, FLASH_PFSEL_MAX)
    // [q4pf-pfm-lend] chunk buffers past kLendRows rows lent to the expert cache between prefills (Qwen4 build, one rank,
    // PFM > kLendRows; FLASH_PFM_LEND=0 off): lend_rows_ = kLendRows when on; a prefill with more rows per chunk takes
    // them back (bt_want_)
    static constexpr int kLendRows = 512;
    // rows of a QSA indexer / attention sub-chunk (iscore_ / isel_ rows): 512 in the Qwen4 build (PFM 1024+: the [rows][n / 4]
    // score and selection arrays would be 268 MB each at 262K per 512 rows), else the whole chunk
#ifdef QE_Q35
    static constexpr int kIdxRows = PFM < 512 ? PFM : 512;
#else
    static constexpr int kIdxRows = PFM;  // (= XROWS)
#endif
    int lend_rows_ = 0;
    int idx_rows_ = kIdxRows;  // runtime rows of iscore_/isel_ (512 at <=1M, scaled down at 2M-4M to preserve static VRAM)
    bool idx_lend_ = false;  // upper rows [MAXM, idx_rows_) of iscore_/isel_ lent to EC during decode (FLASH_IDX_LEND)
    int bt_own_ = PFM;  // rows of the batch-sized buffers that are never lent (pfbn_base_, or less with [q4pf-pfm-lend])
    // review H3: the MoE slot rows run linearly from the mixer block's start; only the gates sub-buffer's first
    // kLendRows rows (= kLendRows * RW * 4 / (2 H) slot rows) stay owned, so a batch whose n * (TOPK + 1) slot rows pass
    // them (n >= 456 at H 2048) takes the lent tails back too
    static constexpr size_t kLendSlotRows = (size_t)kLendRows * RW * 4 / ((size_t)H * 2);
    bool lend_take(int n) const {
        if (lend_rows_ > 0 && (std::min(n, PFM) > lend_rows_ || (size_t)n * (TOPK + 1) > kLendSlotRows)) return true;
        // With FLASH_IDX_LEND_SUB=1, continuation prefills <= pfbn_base_ keep bt_want_=false and run QSA selection
        // in MAXM(64)-row sub-chunks over owned [0..MAXM) rows of iscore_/isel_, avoiding ~4,900-slot bt EC evictions.
        if (idx_lend_ && ec_on_ && n > MAXM) {
            if (idx_lend_sub_on() && n <= pfbn_base_) return false;
            return true;
        }
        return false;
    }
    bool pfm_lend_on() const {
#ifdef QE_Q35
        static const bool on = env_int("FLASH_PFM_LEND", 1) != 0;
        return on && p_.ngpu == 1 && p_.first() && p_.last();
#else
        return false;
#endif
    }
    bool rowp_attr_ = false;            // [q4pf-rowp] k_qsa_rowp attributes set
    bool rowt_attr_ = false;            // [q4pf-rowt] k_qsa_rowt attributes set
    bool pfdec_ = false;                // this prefill batch's QSA attention per row (k_qsa_dec), kPfselMax
    uintptr_t* pfs_tab0_d_ = nullptr;   // the table with pfs_cap0_ staged groups per layer
    int pfs_capn() const { return pfs_full_ ? pfs_cap_ : pfs_cap0_; }
    int pfs_min_rows() const;  // [qfn-p1-stage] rows from which a batch stages (FLASH_PF_STAGE_MIN, else by ring fit)
    char* pfs_addr(int half, int p) const {
        return p < pfs_cap0_ ? pfs_ring_ + ((size_t)half * pfs_cap0_ + p) * GRP_BYTES
                             : pfs_ext_ + ((size_t)half * (pfs_cap_ - pfs_cap0_) + (p - pfs_cap0_)) * GRP_BYTES;
    }
    long long pfs_resv_ = 0;            // bytes kept free for the ring by the expert budget
    uintptr_t* pfs_tab_d_ = nullptr;    // per cold group: its ring address (or host address | 1 past pfs_cap_)
    unsigned char* pfs_touch_d_ = nullptr;
    cudaStream_t dst_ = nullptr;
    cudaEvent_t pfs_cp_[2] = {}, pfs_used_[2] = {};
    bool pfs_use_ = false;              // set while a staged prefill batch is being built (moe() picks pfs_tab_d_)
    bool pfs_used_once_ = false;        // true once pfs_copy() has populated the staging ring (avoids ec_verify false positives)
    int* pf_ehits_ = nullptr;           // [LAYERS * NE] per-prompt prefill expert hit counts (FLASH_PF_WARM, 98 KB)
    ColdTab stab(const Layer& L) const {
        return ColdTab((pfs_skip_ ? pfs_tabv_d_ : pfs_full_ ? pfs_tab_d_ : pfs_tab0_d_) + L.coff, pfs_touch_d_ + L.coff);
    }
    // staging skip (FLASH_PF_STAGE_SKIP): a staged batch copies only the host-backed groups without a
    // live expert-cache copy; the others are read from their cache slot (the table of this batch, pfs_tabv_*, built after
    // its ec_tick: no slot it names changes before the next tick). Its copy list changes per batch, so such batches run
    // eagerly (run_cached)
    bool pfs_skip_ = false;
    std::vector<char> pfs_res_;          // per cold group: read from its cache slot in this batch
    uintptr_t* pfs_tabv_d_ = nullptr;   // this batch's table (device) and its pinned host copy
    uintptr_t* pfs_tabv_h_ = nullptr;
    long long pfs_cp_bytes_ = 0, pfs_cp_skip_ = 0, pfs_cp_n_ = 0;  // stats: bytes copied, bytes skipped, copies issued
    // the batch's copy plan per layer: runs (ring position, groups) of the groups to copy
    struct PfsCp { int a, n; };
    std::vector<std::vector<PfsCp>> pfs_plan_;
    void pfs_log();
    void pfs_kv_snap();
    void pfs_kv_read(std::vector<unsigned>& v);
    bool pfs_plan();                     // decides pfs_skip_ for the coming staged batch, fills and uploads its table
    void pfs_init();
    void pfs_copy(int li);
    struct EcSlot { char* addr; size_t off; int ci; cudaEvent_t ev; bool live; bool bt = false; int prev = -1; bool ik = false; bool fz = false; bool al = false; int ss = -1; bool fx = false; };  // fx: dedicated slot in VRAM freed at load ([q4-i59] ec_add_free; live unless its piece was given back under VRAM pressure, ec_fx_shed)  // ss: in the state block of sequence slot ss ([qfn-bdec-lend])  // al: a KV-array tail that is also mapped as big-batch rows (al_*)  // ik: in the tail of an indexer-key array (KV streaming)  // bt: a tail of the big-batch buffers (prev: its group when taken)  // pf: lent to the prefill staging ring
    std::vector<float> ec_prior_;
    std::vector<EcSlot> ec_slots_;
    std::vector<int> ec_slot_of_;      // cold group -> slot or -1
    std::vector<int> ec_cand_;         // copy candidates (missed groups of the last launch)
    std::vector<char> ec_pend_;        // copy in flight
    std::vector<double> ec_ls_;        // decayed access count, log domain: log(score) - t * log(decay)
    std::vector<uintptr_t> ec_host_;   // device-visible host address of every cold group
    std::vector<const char*> ec_src_;  // host address (copy source)
    std::vector<unsigned long long> ec_hsum_;  // FLASH_EC_VERIFY: host checksum per cold group (0: not computed yet)
    unsigned long long* ec_vsum_d_ = nullptr;   // FLASH_EC_VERIFY: device checksums [slots + ring]
    uintptr_t* ec_tab_d_ = nullptr;    // device table
    uintptr_t* ec_tab_h_ = nullptr;    // pinned mirror
    unsigned char *ec_touch_h_ = nullptr, *ec_touch_d_ = nullptr;
    cudaStream_t ec_cs_ = nullptr;
    cudaEvent_t ec_evt_ = nullptr;
    bool ec_on_ = false, ec_dirty_ = false, ec_frozen_ = false;
    int ec_n_ = 0, ec_kind_ = -1, ec_maxcopy_ = 16, ec_maxcopy_b_ = 16;
    size_t ec_ngrp_ = 0;  // [qfn2-ecdecay-p2p] routed groups of this card (resident + host-backed), set by the expert budget
    bool ec_rule_ = false, ec_rule_done_ = false;  // [qfn2-ecdecay-p2p] host-backed rule eligible / applied (first tick)
    void ec_rule_apply();
    // [q4-ec-adapt] FLASH_EC_ADAPT (default on: Qwen4 one card, one worker, Linux, not a --replicas worker): the small-card policy while this card is miss-bound (tier_seed.h Adapt);
    // the policy in force before the switch comes back when the misses fall. ec_collect leaves the launch's counts in
    // ec_ad_ms_ / ec_ad_t_ (ec_ad_pend_), ec_tick (the worker's thread) feeds them to the trigger
    bool ec_ad_on_ = false, ec_ad_pend_ = false;
    long long ec_ad_ms_ = 0, ec_ad_t_ = 0;
    ec_seed::Adapt ec_ad_;
    void ec_adapt_apply();
  public:
    const ec_seed::Adapt* ec_adapt() const { return ec_ad_on_ ? &ec_ad_ : nullptr; }  // (ec_summary)
  private:
    // [qfn2-pf-p1] next-layer expert prefetch (default on where the host-backed rule applies, FLASH_EC_PF=0 off; engine.cu epf_*)
    bool epf_on_ = false;
    int epf_n_ = 6;                      // groups per layer (FLASH_EC_PF_N; sweep after the review: c4 N 6 -4.5 %, c8 N 6 -3.2 %)
    cudaStream_t epf_st_ = nullptr;      // side stream (mkstream, lowest priority)
    float* epf_la_ = nullptr;            // [MAXM][RROWS] lookahead logits
    int* epf_marks_ = nullptr;           // [NE] rows that marked each expert (cleared by the pick)
    int* epf_ci_ = nullptr;              // [LAYERS][epf_n_] picked cold entries (relative to the layer's table)
    uintptr_t* epf_old_ = nullptr;       // [LAYERS][epf_n_] the entries before the switch (0: not switched)
    int* epf_cnt_ = nullptr;             // [LAYERS]
    char* epf_ring_ = nullptr;           // [2][epf_n_] groups
    unsigned long long* epf_stat_d_ = nullptr;  // FLASH_EC_PF_STATS: picked, switched, hits, layers (device memory)
    cudaEvent_t epf_ev_pick_[LAYERS] = {}, epf_ev_moe_[LAYERS] = {}, epf_ev_join_ = nullptr;
    bool epf_begun_[LAYERS] = {}, epf_launched_[LAYERS] = {};
    bool epf_alloc();
    void epf_begin(Layer& L, int m);
    void epf_end(Layer& L);
  public:
    void epf_report();  // [qfn2-pf-p1] (flash_run, qe_destroy; FLASH_EC_PF_STATS)
    void epf_free();
  private:

    std::vector<int> ec_fr_, ec_vic_;  // ec_tick admission scratch (reused)
    std::vector<std::pair<double, int>> ec_vh_;
    long long ec_now_ = 0;
    size_t ec_bound_ = (size_t)-1;
    double ec_logd_ = 0, ec_hyst_ = 0.5;
    EcStats ec_st_;
    struct Bufs {
        int rows = 0;
        float *R, *R2 = nullptr, *inj, *hu, *hss, *gates, *proj, *proj2, *part, *y, *qbuf, *rlog, *yd, *gw, *gsh;
        bf16 *x, *ab, *pler, *mtp_en = nullptr, *mtp_hn = nullptr;
        __half *xh, *ah, *pleh;
        int* gsel;
        float *Rm = nullptr, *Rm2 = nullptr, *Rsave = nullptr, *mtp_fe = nullptr, *mtp_fh = nullptr;
    };
    void alloc_rows(int n, Bufs& b, int nb = 0);
    static std::vector<size_t> bt_row_bytes();
    void* bt_buf(int n, size_t rb);  // nb > n: the buffers of the batched MoE half get nb rows
    void trunk_batch(int n, unsigned selmask);
    // [q4pf-hcfuse] one-rank (single stage) prefill trunk: residual updates folded into the next HC down, HC reads over
    // the whole batch (engine.cu trunk_batch_1r); pf1r_ok: conditions, FLASH_PF1R=0 off
    bool pf1r_ok(int n) const;
    void trunk_batch_1r(int n, unsigned selmask);
    void hc_read_pf1(const HcW& w, int m, bool upd);
    unsigned batch_sel(int pos, int n);  // chunks with block selection -> bits; also stages the chunk positions
    int pfbn_ = PFM;
    __half* moe_slots_ = nullptr;  // MoE down slot buffer (aliases the mixer chunk scratch, alloc_rows)
    int moe_slot_rows_ = 0;
    __half* moe_slots2_ = nullptr;  // its extension for the MoE parts of big batches (a borrowed region)
    int moe_slot_rows2_ = 0;
    // [q4pf-moe1w] rows of the extension that count for the slot-window cuts (moe_slot_rows2_ before the one-rank
    // enlargement): the windows' sums stay as they were, the enlarged buffer only lets one down launch write them all
    int moe_slot_rows2c_ = 0;
    // big prefill batches (prefill-r3): the batch buffers hold pfbn_ rows, their rows past pfbn_base_ (and the slot
    // extension) are expert cache slots outside such batches (bt_regs_: [address, bytes]); bt_want_: the coming
    // launch needs them, bt_taken_: given back by the cache
    int pfbn_base_ = PFM;
    std::vector<std::pair<char*, size_t>> bt_regs_;
    bool bt_want_ = false, bt_taken_ = false;
    // [qfn-bdec-lend] slot-state blocks (alloc_slots): [address, bytes] per slot; ss_want_: slots whose block the cache
    // may use (no conversation, set by ss_release), ss_taken_: lent now (applied by ec_tick, taken back by ss_claim)
    std::vector<std::pair<char*, size_t>> ss_regs_;
    std::atomic<unsigned long long> ss_want_{0};  // (set by the driver thread: ss_release)
    unsigned long long ss_taken_ = 0;
    bool ss_on_ = false;
    bool ss_lazy_ = false;                                // [dyn-slots-r3] blocks 1..M-1 reserved, backed on first use
    std::vector<qe_vmm::Range> ss_vr_;                    // their ranges (empty Range: dalloc'ed block)
    std::atomic<unsigned long long> ss_mapped_{~0ull};    // blocks with physical memory (the ec liveness mask)
    unsigned long long ss_host_ = 0;                      // [dyn-slots-r3fix] of those, blocks in host memory (ss_map_host)
    long long ss_claims_ = 0, ss_evicted_ = 0;  // blocks taken back, cached groups they dropped (FLASH_JOBSTAT line)
  public:
    std::vector<long long> ec_lmiss_;  // debug FLASH_JOBSTAT: expert-cache misses per layer (decode launches)
    std::vector<int> ec_lof_;
  private:
  public:
    void ss_release(int s);  // slot s holds no conversation: its state block may hold expert groups from the next tick
    void ss_claim(int s);    // slot s is used: its block back (groups out of the cache, zeroed), synchronously
    // the sizes of slot s's state pieces (the archive layout) without taking its block back (review L1: size queries)
    // wide ([park-lossless], fp16 slots): -1 as the state is now, 0 fp16, 1 fp32 (what a prompt's checkpoints hold)
    void state_sizes_of(int s, bool pend, std::vector<Piece>& out, int wide = -1, int rows = -1) const;
  private:
    // Big-batch rows past pfbn_mid_ (FLASH_PFB_ALIAS, default on with KV in VRAM): their buffer tails are mapped
    // (CUDA VMM) onto the same physical memory as the last al_arr_ bytes of every KV K / V array. Those bytes are
    // expert-cache slots (al) until a batch of more than pfbn_mid_ rows takes them (evicted, refilled after it, as the
    // bt slots) and KV only once the pool is nearly full; such a batch runs only while the KV rows in use end below
    // al_off_ (al_room; else pf_batch() gives pfbn_mid_). So the bigger batch costs no static expert residency.
    int pfbn_mid_ = PFM;
    size_t al_gran_ = 0, al_arr_ = 0, al_off_ = 0;   // VMM granularity, alias bytes per KV array, its offset there
    std::vector<unsigned long long> al_pool_;         // physical chunks (al_gran_ each) of the KV tails, in order
    size_t al_next_ = 0;                              // next unused chunk of al_pool_
    int al_ndev_ = 0, al_devs_[8] = {};               // devices granted access to the mappings (own + P2P peers)
    bool al_want_ = false, al_taken_ = false;
    bool al_room(long long ctx_end) const;            // the KV rows of the pool up to ctx_end (or kv_top_) end below al_off_
    size_t kv_bound_rows(long long ctx_abs) const;    // KV rows in use for an absolute context end (as ec_tick)
    char* vmm_map(size_t own_bytes, size_t al_chunks, bool to_pool);  // own head + al chunks (from / into al_pool_)
    void bt_clear_y(int n);  // big batch: its borrowed rows of the y accumulator zeroed (rows [pfbn_base_, n))
    int* pfinv_ = nullptr;         // slot of every (row, k) of the batch's routing
    int* slcut_ = nullptr;         // slot window cuts (k_slot_cuts, [qfn-boot-det]): [kSlotCutMax]
    bool mtpb_ = false, mtpb_last_ = false;  // prefill_batch with the MTP layer
    float* dnqk_ = nullptr;  // chunked DeltaNet inputs: normalized q / k [PFM][2][nk][128], decay / beta [PFM][2][nv]
    float* dngb_ = nullptr;
    int* zero_d_ = nullptr;
    int attn_split_ = 1;
    bool dec_k_ = true;
    int dec_split_ = 8;          // decode attention: key splits of the tensor-core kernel (scratch per split)
    float* attn_spl_ = nullptr;  // device 0 (state slot of the chunked DeltaNet)
    int* cposd_ = nullptr;  // device [chunk][pos, commit]
    // prefill batch geometry: chunk c = rows [pf_co_[c], pf_co_[c + 1]); prefill_batch: PFM rows each, prefill_multi:
    // every segment cut into PFM-row chunks from its first row (pf_layout)
    int pf_nch_ = 0;
    std::vector<int> pf_co_;
    int chunk_off(int c, int n) const { return pfm_ ? pf_co_[c] : std::min(n, c * PFM); }
    // multi-sequence batch being built (prefill_multi): segment of every chunk, first / last chunk of every segment,
    // batch rows (exclusive end) of the segments that end their prompt
    bool pfm_ = false;
    int pfm_nseg_ = 0;
    std::vector<int> pf_cseg_, pf_sfirst_, pf_slast_, pf_end_;
    unsigned pf_decmask_ = 0;
    int pf_layout(const int* segn, int nseg, std::vector<int>& co, std::vector<int>& cseg) const;  // chunk count
    int pf_units_multi(const std::vector<int>& co, int* ub, int* cb) const;
    void pf_swap(int li, int seg, bool load);  // segment's recurrent state of layer li <-> the workspace
    int *rbch_d_ = nullptr, *rbch_h_ = nullptr;      // [chunk][PFM] KV region start row of the chunk's slot
    int *segslot_d_ = nullptr, *segslot_h_ = nullptr; // [PFSEG_MAX] slot of every segment
    int *rsl_d_ = nullptr, *rsl_h_ = nullptr;        // [pfbn_] slot of every batch row (steering)
    int *hsl_d_ = nullptr, *hsl_h_ = nullptr;        // [PFSEG_MAX] slot of every head row (sampling)
    int* pfmo_h_ = nullptr;                          // pinned [2][PFSEG_MAX] heads: sampled tokens, MTP drafts
    float* mhR_ = nullptr;                           // [PFSEG_MAX][RW] residual rows of the segments' prompt ends
    float* Rmins_ = nullptr;                         // [slots][RW] MTP chain residual of each slot's prompt end
    std::map<long long, cudaGraphExec_t> pmgraphs_;
    std::map<std::vector<int>, long long> pm_ids_;   // layout -> graph key
    int* cposh_ = nullptr;  // pinned staging
    int cpos_n_ = 0;        // chunks in cposd_ / cposh_ (the allocation: [cpos_n_][pos, commit])
    std::map<long long, cudaGraphExec_t> pbgraphs_;
    void use(const Bufs& b);
    Bufs dec_, pfb_;
    int brows_ = MAXM;
    PfJob* pfjobs_ = nullptr;
    int* mtok_ = nullptr;
    __half* hh_pf_ = nullptr;
    float* rinv_pf_ = nullptr;
    int* pftl_ = nullptr;
    float* pfwl_ = nullptr;
    __half* pfact_ = nullptr;
    size_t pfact_bytes_ = 0;
    bool rq_attr_ = false;
    int rq_sms_ = 82;  // SMs of this card (rows8 block-width pick)
    int gprio_rows_ = 0;  // rows of the prompt batch being captured (inst_graph: node priorities for big batches)
    size_t qpf_attr_ = 0;
    QpUnion qpu_;
    int qd_kv1_ = -1;  // KV1 attention layout (-1: not decided yet; 0 with a TP peer on this card), qd_kv1_decide()
    void qd_kv1_decide();
    const char* tpf_p_ = nullptr;  // [qfn-tailpf] next dense weights for a kernel tail prefetch (tail_pf)
    size_t tpf_b_ = 0;
    int tpf_on_ = -1;  // -1: not decided (TP peer sharing the card: off)
    void tail_pf(const W8& w, int m);
    std::vector<unsigned> kvbc_last_;  // FLASH_PF_PASS_LOG: block-cache counters (loads, failed claims) per layer at batch start
    int maxlg_ = 0;  // most local groups of one expert on this card (prefill job bound)
    unsigned* qnan_rec_ = nullptr;  // FLASH_QPF_NAN: [checks][own q, received q, attention out, exchange] (host-mapped)
    int qnan_n_ = 0;
    std::vector<std::pair<int, int>> qnan_meta_;  // (layer, chunk position) per check
    unsigned* jobchk_ = nullptr;  // FLASH_JOBCHK: host-mapped [overflows, max njobs per tag 1..2, bound of that call per tag, [7] record-tail violations]
public:
    void jobchk_report() const {
        if (jobchk_) fprintf(stderr, "[jobchk] rank %d: prefill max %u jobs (bound %u), decode max %u (bound %u), %u overflows, %u record-tail violations\n",
                             p_.rank, jobchk_[2], jobchk_[5], jobchk_[3], jobchk_[6], jobchk_[0], jobchk_[7]);
    }
private:  // block unions of the prefill attention row groups (kernels/prefill_quant.cuh k_qpf_union)
    bool rm_attr_ = false;  // k_rows_qm's dynamic shared memory set on this device
    bool rm_off_ = false;   // k_rows_qm's opt-in refused on this device: k_rows_qt<4> (review2 L1)
    int maxloc_ = 0;  // most local groups of one expert on this card  // k_qsa_pfsel's dynamic shared memory set on this device  // k_rows_q's dynamic shared memory set on this device
    int* possub_ = nullptr;
    bool pf_ = false;          // prefill forward (prefill() / prefill_batch: any m): GEMM / gathered-MoE paths, rows committed at once
    void prefill_body(int m, bool mtp_fill, int hrow_last);
    template <class F> void run_cached(std::map<long long, cudaGraphExec_t>& cache, long long key, F fn);
    std::map<long long, cudaGraphExec_t> pgraphs_;
    std::map<const void*, std::map<long long, unsigned long long>> graph_use_;  // LRU ticks per graph cache
  public:
    // FLASH_XBYTES=1 (test): bytes this card sends to its peers in prefill forwards, by exchange kind (+8: MTP block);
    // counted when the work is enqueued, a graph's bytes counted at capture and added on every replay
    enum { XB_RS_MIX = 0, XB_AG_MOEIN, XB_RS_MOE, XB_AG_MIXIN, XB_Q, XB_PART, XB_IDX, XB_MISC, XB_N = 16 };
    unsigned long long xb_[XB_N] = {};
    void xb_report(size_t ntok) const;
  private:
    int xb_base_ = 0;
    std::map<std::pair<const void*, long long>, std::vector<unsigned long long>> xb_key_;
    void xb_add(int kind, size_t bytes) { if (pf_) xb_[xb_base_ + kind] += bytes; }
    unsigned long long graph_tick_ = 0;
  public:
    std::atomic<long long> graphs_evicted_{0}, graph_oom_{0}, graph_eager_{0};  // LRU evictions, instantiate OOMs, failed retries
    graph_oom::Cool gcool_;
    int ginst_calls_ = 0;  // instantiate calls of this card (FLASH_TEST_GRAPH_OOM)
    int graphs_live() const {
        int n = 0;
        for (auto* c : {&pgraphs_, &pbgraphs_}) for (auto& kv : *c) n += kv.second != nullptr;
        return n;
    }
  private:
    int *pfh_tok_ = nullptr, *pfh_mt_ = nullptr, *pfh_pos_ = nullptr, *pfh_out_ = nullptr;
    bf16* pfh_ple_ = nullptr;
    void hc_read(const HcW& w, int m, bool inject);
    void hc_write(int m);
    void flush_y(int m);
    bool ypend_ = false;
    float *R2_ = nullptr, *Rm2_ = nullptr;  // ping-pong partners of R_ / Rm_ (fused residual update)
    void gdn(Layer& L, int li, int pos, int m);
    void qsa(Layer& L, int li, int pos, int m);
    int probe_chunk_pos() const;  // [pr45] the debug probes' chunk position (-1: not in the chunk table)
    void qsa_kv(Layer& L, int m);  // prefill rows that feed no draft: K/V + indexer keys only ([qfn-mtp-1row])
    void moe(Layer& L, int m);
    // [disk-tier-r1] routing trace (FLASH_RTRACE=<file>, flash_run): per decode routing (m <= 8 rows) one record in a
    // host-mapped ring: layer, rows, the experts each row uses, and the next layer's router logits on this layer's MoE input
    // (the lookahead a disk tier could prefetch from). Debug / measurement only: nothing reads the ring on the GPU
    void rtrace(Layer& L, int m);
    void rtrace_alloc();
    // [disk-tier-r2 / r3] (tier_disk.cuh)
    DiskTier* dt_ = nullptr;
    char *dt_wb_ = nullptr, *dt_wbd_ = nullptr;  // the first start's write bounce (mapped; 64 groups)
    void dt_decide(long long ncold_groups, long long ncold_keys, const std::vector<int>& wf);
    void dt_write_batch(int li, const std::vector<std::pair<int, char*>>& kb, const std::vector<char>& cold);
    void dt_finish_write();
    void dt_verify_file();
    void dt_init();
    int dt_begin_write(std::string* why);  // [disk-tier-r23fix] lock + unique temp + reserved blocks (review M1 / L1)
    bool dt_probe_due() const;              // [disk-tier-r23fix] (review M2) the next layer re-derives a few groups against the file
    bool dt_probe(int li, const std::vector<int>& ks, const std::vector<const char*>& src);
    void dt_rewrite();
    uintptr_t ec_home(int ci);
    void ec_revert(int ci);
    bool ec_src_copy(char* dst, int ci, cudaStream_t s, bool capped = true);
    std::unique_lock<std::recursive_mutex> dt_lock();  // (review L6) held around the main thread's table-mirror writes
    void dt_pin_commit(cudaStream_t s);
    int dt_key(int ci) const;
    void dt_touch(const std::vector<int>& keys);
    std::vector<int> dt_tk_;  // (ec_collect: the keys a decode launch touched, review N7)
    void dt_serve(unsigned seq);
    void dt_pressure(double now);
    int dt_idle_evict();
    void dt_service();
    void dt_slabber();
    void dt_gate(Layer& L, void* jobs, int stride, bool pf, int m);
    void dt_hint(Layer& L, int m);       // [disk-tier-r4] the next layer's router on this MoE input: its top-k absent experts, posted
    void dt_hint_take(unsigned seq);     // [disk-tier-r4] the service thread queues a posted hint's reads (free slots only)
    void dt_hint_reader();               // [disk-tier-r4] a lookahead / prefill-ahead reader thread
    void dt_stage_serve(unsigned seq);   // [disk-tier-r5] a staging request: the layer's staged groups in RAM, pinned, answered
    void dt_stage_poll();                // [disk-tier-r5] advances the staging request being served (service thread)
    void dt_pfpred(Layer& L, int m);     // [disk-tier-r5] the next layer's predicted experts in a staged prefill batch
    void dt_stage_copy(int li);          // [disk-tier-r5] pfs_copy in disk mode (SM copy from the RAM tier into the ring)
    bool dt_stage_on() const;            // [disk-tier-r5] the staging ring serves disk-mode prefill now
    void dt_stage_plan();                // [disk-tier-r5] pfs_plan's staged positions handed to the service
    void dt_xstage(Layer& L, int m);     // [disk-tier-r5b] exact staging of the layer's touched host-backed groups (after its gate)
    bool dt_xstage_now(int n) const;     // [disk-tier-r5b] a prefill batch of n rows stages exactly (ring, not the planned staging)
    bool dt_pf_candidate() const;        // [disk-tier-r5b] at alloc_state: the disk tier is likely on (one disk pass: big own batches)
    bool xs_now_ = false;                // [disk-tier-r5b] this prefill batch stages exactly
    int dpf_back_ = 0;                   // [disk-tier-r5b] the batch rows without the disk tier's big batches (restored if it is off)
    bool moe_first_part_ = true;         // [disk-tier-r5bfix] (review L4) the MoE part being run is the layer's first (exact staging)
    // [disk-tier-r5bfix] (review H1 / M1 / M2) the disk tier's big batch is decided after the expert budget: alloc_state reserves
    // the address range of each big batch-sized buffer (CUDA VMM) but backs only the rows of the usual batch (dpf_back_), so the
    // budget and dt_decide see the default layout; dt_pf_settle backs the rest (tier on, capped to what is free above the margin)
    // or leaves it unbacked (tier off: the default path, unchanged)
    struct BtLazy {
        char* va = nullptr;
        size_t rb = 0;           // bytes per row
        size_t map_b = 0;        // backed bytes (from va)
        size_t tot_b = 0;        // reserved bytes
        int kind = 0;            // 0: rows = batch rows; 1: the MoE slot extension (moe_slot_need)
        int reg = -1;            // its bt_regs_ entry (-1: none)
        size_t reg0 = 0;         // the bt region's start (bytes from va)
        std::vector<size_t> segs;  // its mappings in order (head, then the grown part)
    };
    std::vector<BtLazy> bt_lazy_;
    size_t bt_gran_ = 0;                 // VMM granularity of the lazy buffers (0: no VMM, no big disk batches)
    bool bt_lazy_ok();                   // VMM usable for them (sets bt_gran_)
    char* bt_lazy_alloc(int kind, int base_rows, int big_rows, size_t rb, size_t reg0_b, bool reg);
    size_t bt_lazy_bytes(int rows) const;  // bytes the lazy buffers need backed beyond what they have, for a batch of rows
    bool bt_lazy_map(int rows);          // back them up to a batch of rows (all or nothing)
    int moe_slot_need(int rows, int* need_c) const;  // the MoE slot extension's rows for batches of `rows` (+ the window part)
    long long dt_pf_settle(long long avail, long long keep_b = 0);  // after dt_decide: big batches backed (tier on) or the default restored; bytes taken
    unsigned long long dt_group_csum(int li, int k);  // (FLASH_GSUM, review L4)
    void dt_release();
    std::atomic<size_t> dt_host_b_{0};  // the RAM tier's pinned bytes (changed by the slab thread: not in host_bytes_, review N2)
public:
    void rtrace_dump(const char* path);
    void dt_stop();  // [disk-tier-r23fix] (review M6) qe_destroy / flash_run's exit: the disk tier's threads and memory, cleanly
private:
    // pipelined QSA prefill chunks (prefill-r3, FLASH_QSA_PIPE): qsa() with qsa_split_ = 1 stops after sending the
    // chunk's partials (buffers of slot qsa_buf_), qsa_back(slot) combines them and runs o_proj later, after the next
    // chunk's front half (the partial exchange flies under it)
    void qsa_back(int slot);
    // whether qsa() with qsa_split_ defers a chunk of m rows (sends, combine + o_proj in qsa_back). Chunks it cannot
    // defer (<= 8 rows, ...) take the immediate exchange, whose number assumes no pending send: the pipelined loop
    // drains the pending chunk before such a chunk (1.3.3, club-3090#1879). qsa_deferred_: what the last qsa() did.
    bool qsa_defers(int m, bool sel) const;
    bool qsa_deferred_ = false;
    unsigned* trc_ = nullptr;  // FLASH_PF_TRACE counters (host-mapped)
    struct QsaBack { Layer* L = nullptr; const float* prow = nullptr; float* ax = nullptr; int mr = 0, ld = 0, ql = 0, nqp = 0; bool ce = false; };
    // CE prefill exchanges (FLASH_COMM=ce): the consumer kernels of the q / partial / indexer exchanges spin on the
    // peers' flags in every block; a grid larger than the card then holds every SM until the flags land. One block waits
    // for them first (k_qpf_qwait) so the other streams' kernels still get SMs (fix-134). FLASH_CE_PREWAIT=0: off.
    void ce_prewait(const Xchg& x);
    QsaBack qpend_[2];
    int qsa_split_ = 0, qsa_buf_ = 0, qsa_ahead_ = 0;
    float *projB_ = nullptr, *attnB_ = nullptr;  // slot 1 copies of proj_ / attn_x_ (in the MoE activation buffer)
    // prefill row GEMM of a W8 matrix: W8A8 (k_rows_q) for m >= 64 prefill rows, else gemv_w8_rows
    // preq ([q4dnf-o8]): the caller already wrote the R8 activations into rows8_ws (x unused)
    void rows8(const W8& w, const bf16* x, int ldx, float* y, int ldy, int m, cudaStream_t st, bool preq = false);
    // [q35-i4a-qsa] QSA projections on INT8 (rows8) or INT4 (gemm_w4 for prefill rows, gemv_w4h on the fp16 copy
    // of the input for decode); W8 = the INT8 matrix, W4 its INT4 twin (used when its q is set)
    void qsa_proj(const W8& w8, const W4& w4, const bf16* x, const __half* xh, int ldx, float* y, int ldy, int m);
    // the R8 activation workspace of a rows8 call that takes the row GEMM (xs after it), or nullptr (GEMV fallback)
    int8_t* rows8_ws(const W8& w, int ldx, int m, cudaStream_t st);
    void ple(Layer& L, int pos, int m, const bf16* rows);

    Plan p_;
    bool dev_first_ = true;  // the first worker on its card (per-card registrations, see the constructor)
    int card_workers_ = 1;
    double card_share_ = 1.0;  // the part of the card's free memory this worker's expert cache takes (several stages on a card)
  public:
    void set_card_share(double f) { card_share_ = std::clamp(f, 0.05, 1.0); }
    void set_card_workers(int n) { card_workers_ = std::max(1, n); }  // workers on this card (the graph budget is split)
  private:
    static D3Gate s_d3_gate_;
    static void* s_d3_ctx_;
    bool kv_auto_ = false;  // [q4-d3off-kvgrow] the KV pool sizing from the VRAM left ran (alloc_state, [q35-kvauto])
    int dev_, max_ctx_, rows_ = 0;  // owned KV rows per card (the pool: logical rows when streaming)
    // KV streaming (FLASH_KV_STREAM): rows_ = logical pool rows (FLASH_KV_STREAM_CTX positions, host memory), srows_ =
    // rows of one sequence of max_ctx (selection buffers, device K / V arrays: block cache + expert-cache tail),
    // kvs_P_ = cache blocks per layer, kvs_pe_ = blocks the cache may use now (the rest lent to the expert cache)
    bool kvs_ = false;
    bool kv4_ = false;  // 4-bit K / V rows (kv4_mode(), fixed for the process)
    bool kv_i8_ = false;  // symmetric per-head INT8 K / V rows (kv_int8_for(format_), zero FP8)
    WeightFormat format_ = WeightFormat::Int4;
    // 4-bit: k_qsa_pfsel's fp16 Q.K chains hold raw partial logits; allowed only where the q / k
    // norm weights bound them below fp16's range (alloc_state, kv4_qkh_bound)
    bool kv4_qkh_ok_ = true;
    int srows_ = 0, kvs_dev_rows_ = 0, kvs_P_ = 0, kvs_dec_P_ = 0, kvs_pe_ = -1;
    int kv_pf_pe_cap_ = 0;    // current prefill batch streaming-KV block-cache cap (0 = decode cap kvs_dec_P_)
    int kv_pf_seen_ = 0;      // consecutive prefill tokens since last decode step
    int kv_pf_prompt_new_ = 0;  // total new tokens of current prefill turn (set by CAPI / main)
    std::vector<std::pair<void*, void*>> kvh_pin_ptrs_;  // (dev_ptr, host_ptr) from pin_host (unpinned in release_failed_load)
    size_t kvs_host_ = 0;  // pinned host bytes of the streamed rows
    // lazy pinning: each host array is reserved address space (mmap), pinned in slabs of kvh_slab_ rows as the
    // regions' top grows (cudaHostRegister; device pointer = host pointer), released 2 slabs above the top
    bool kvh_lazy_ = false;
    int kvh_slab_ = 0, kvh_pinned_ = 0, kvh_min_ = 0;  // rows (kvh_min_: pinned at start, kept)
    struct HArr { char* p; size_t row; };
    std::vector<HArr> kvh_arr_;
    void kv_host_ensure(int periods, bool may_release);  // release: launch time only, after kvh_low_ calls in a row
    int kvh_low_ = 0;
    void kvh_pin(int r0, int r1, size_t from = 0);  // cudaHostRegister rows [r0, r1) of every host array (from: the first
                                                    // slab's arrays before it are registered already)
    // one slab pinned ahead in a background thread (kvh_bg_ rows when it is done), joined before the rows are used
    std::thread kvh_th_;
    std::atomic<bool> kvh_done_{false}, kvh_cancel_{false};  // (cancel: a step needs the rows now, issue #32)
    int kvh_bg_ = 0;
    // review L5: the thread registers array by array, one driver-gate turn each; cancelled in the middle of a slab, the
    // arrays it did stay registered: kvh_part_ of the slab at kvh_pinned_ (the next pin starts after them)
    size_t kvh_bg_part_ = 0, kvh_part_ = 0;
    // a release found due inside a launch (ec_tick) runs after the job, from the scheduler thread under the driver gate
    // (kv_host_release; issue #32: no GB-scale unregister inside a step): rows from kvh_rel_keep_ up go back
    bool kvh_rel_due_ = false;
    int kvh_rel_keep_ = 0;
    int* psel_ = nullptr;  // KV streaming: resolved blocks of the decode rows keys [MAXM][srows_ / 4] (residency pass -> k_qsa_dec)
    size_t ec_ibound_ = (size_t)-1;  // KV streaming: indexer-key bytes per array in use (expert-cache slots above)
    void kv_need(Layer& L, int m, const int* pos0, const int* rpos, const int* rbase, int* psel = nullptr);  // no-selection rows
    void kvs_set_pe(int pe);
    KvMap kvmap(const Layer& L) const { return kvs_ ? L.kvp.m : KvMap(); }
    Comm comm_;
    CommCounters ctr_;
    cudaStream_t st_ = nullptr;
    size_t wbytes_ = 0, host_bytes_ = 0;
    std::vector<std::vector<int>> cold_;
    std::vector<int> draft_ids_;
    int ndraft_ = 0;
    unsigned* coldcnt_ = nullptr;
    int* rt_ring_ = nullptr;      // [disk-tier-r1] trace ring (host-mapped; device address rt_ring_d_)
    int* rt_ring_d_ = nullptr;
    unsigned* rt_cnt_ = nullptr;  // records written (device)
    float* rt_la_ = nullptr;      // the lookahead router logits [8][RROWS]
    unsigned rt_cap_ = 0;
    int* gsel_ = nullptr;
    float *gw_ = nullptr, *gsh_ = nullptr;
    int* lmap_ = nullptr;
    std::vector<std::pair<void*, size_t>> allocs_;
    // [q4-i59] VMM ranges in allocs_ (base -> the sizes of its mappings in order) and the streams mkstream made: what
    // release_failed_load frees besides the cudaMalloc buffers
    std::vector<std::pair<uintptr_t, std::vector<size_t>>> vmm_ranges_;
    std::vector<cudaStream_t> mk_streams_;
    // debug FLASH_LEND_CHECK=1 (lend_audit, engine.cu): memory lent to the expert cache vs buffers written meanwhile.
    // lend_own_: allocations that contain lent memory -> their bytes that are never lent (0: lent / reclaimed by the
    // KV bound at run time); lend_sub_: own regions outside allocs_ (VMM heads) and sub-buffers carved out of them
    std::vector<std::pair<uintptr_t, size_t>> lend_own_;
    std::vector<std::tuple<uintptr_t, size_t, const char*>> lend_sub_;
    std::vector<std::pair<uintptr_t, int>> lend_slots_;  // sorted slot addresses -> ec_slots_ index (lend_use)
    bool lend_done_ = false;
    void lend_audit();
    void lend_use(const void* p, size_t bytes, const char* what);
    std::vector<Layer> L_;
    HcW mixer_;
    // MTP head
    bool has_mtp_ = false;
    Layer mtp_;
    HcW mtp_mixer_;
    W8 mtp_fce_, mtp_fch_;
    bf16 *mtp_pre_e_ = nullptr, *mtp_pre_h_ = nullptr;
    float* Rm_ = nullptr;     // MTP residual [MAXM][10240]
    bf16* mtp_en_ = nullptr;  // normed embedding [MAXM][2560]
    bf16* mtp_hn_ = nullptr;  // normed hidden streams [MAXM][4][2560]
    float* mtp_fe_ = nullptr; // fc_embedding out [MAXM][2560]
    float* mtp_fh_ = nullptr; // fc_hidden out [MAXM * 4][2560]
    float* Rsave_ = nullptr;  // trunk residual of the last verify forward (MTP input rows)
    // [q35-dflash-build] drafter state (drafter_dfl.cuh)
    struct Dfl;
    Dfl* dfl_ = nullptr;
    int dfl_b_ = 0;
    int dfl_slot_ = -1;  // slot whose prompt the ring holds
    void* dfl_alloc(size_t bytes);  // non-fatal load allocation (throws on out of memory)
    void dfl_load(const SafeTensors& st);
    void dfl_adapt_setup();  // [q4-dfl-adapt] block size, length rule, cost table, calibration
    void dfl_tap(int li, int mc, int off, int n);     // trunk hook: x_ rows [0, mc) = batch rows off.. of n
    void dfl_ctx(int rows, const int* pos, int row0); // ring rows from tap rows [0, rows) at positions *pos + row0 + r
    // block of anchor[acc ? *acc : 0] at *pos -> drafts in tok[1..7], [q4-dfl-adapt] step length in tok[8] (-> em[EM_DFLK])
    void dfl_block(const int* anchor, const int* acc, const int* pos, int* em = nullptr);
    void dfl_next(int kv, int kd);                    // spec step: ring rows of the kv + 1 verify rows, the block, next verify rows
    void dfl_mtpkv(int m);                            // MTP layer K / V of the verify rows only (DFlash steps keep the MTP cache)
    // per-step drafter choice of single-sequence steps (dfl_pick): emitted tokens per step of each mode (EMA over steps
    // whose drafts and drafting came from the same mode) against a fixed step cost ratio (dfl_account), the better one
    // runs, the other is re-probed now and then
    struct DflSel {
        int mode = 0;          // 1: DFlash2 block, 0: MTP chain (a conversation starts with MTP; [q4-dfl-adapt] with
                               // the adaptive length on DFlash2: dfl_pick / dfl_account)
        double tok[2] = {0, 0};  // EMA of the emitted tokens per step
        int have[2] = {0, 0};  // samples of each mode
        int run = 0;           // steps since the last switch
        int since = 0;         // steps since the other mode was last measured
        int probe = 0;         // steps left in a probe of the other mode
        int every = 0;         // (unused)
        double q = -1;         // DFlash2 / MTP tokens per step seen in this conversation (-1: none yet)
        double mq = 0;         // MTP tokens per step when q was seen
        bool tryx = false;     // the running DFlash2 period is such a try
        int nexp = 0;          // [q35-dfl-samp] MTP steps before the next try (0: FLASH_DFLASH_EXPLORE)
        double psum = 0;       // [q35-dfl-samp] tokens and steps of the running DFlash2 period (its mean sets q)
        int pn = 0;
        double cst[2] = {0, 0};  // [q4-dfl-adapt] EMA of the step cost (cost table units)
        double mq0 = 0;          // [q4-dfl-adapt] MTP tokens per step when MTP was last left
    };
    void dfl_account_rate(DflSel& s, int md, int n);  // [q4-dfl-adapt] the picker with the adaptive length
    double dfl_tm_ = 6.63;   // [q4-dfl-adapt] MTP k=2 step cost (cost table units)
    std::map<int, DflSel> dfl_sel_;  // per slot
    // [park-lossless] the drafter's host state of a parked reply (park_save / park_restore); dfl_svm_: the mode that drafted a
    // restored slot's stash row (sv_load takes it once; none: unknown, the first step is no rate sample)
    struct ParkDraft {
        int kv = -1, mode = -1, lk_off = 0, lk_miss = 0;
        bool has_sel = false;
        DflSel sel;
    };
    std::map<int, int> dfl_svm_;
    int dfl_mode_ = -1;      // mode of the step being captured / run (-1: not a drafter-managed step)
    int dfl_kv_ = 0;         // drafts in vtok_ (the next step verifies them)
    int dfl_mtpk_ = 2;       // MTP drafts of an MTP-picked step
    int dfl_prev_mode_ = -1; // mode that drafted vtok_
    std::deque<std::pair<int, int>> dfl_launch_;  // launched, unfinished steps: (mode, mode of the drafts it verifies)
    int dfl_lkv_ = 0;        // [q4-dfl-adapt] drafts the last launched step verifies
    float dfl_pc_[8] = {};   // [q4-dfl-adapt] confidences of the drafts in vtok_ (FLASH_DFLASH_CALDUMP)
    long long dfl_kvh_[8] = {};  // [q4-dfl-adapt] DFlash2 steps per verified draft count
    int dfl_pick();
    void dfl_account(int n);
    long long dfl_steps_[2] = {0, 0};
    long long dfl_toks_[2] = {0, 0}, dfl_lksteps_ = 0, dfl_lktoks_ = 0;  // ([q4-lk-dfl] lookup steps beside the drafter)
    void dfl_prefill_end(int pos, int n);             // after a prefill batch of n rows at pos: its last rows into the ring
    // [q35-dfl-ctx] the ring holds one conversation; the others' rings wait in pinned host memory (FLASH_DFLASH_STORE=0:
    // none, a switch starts empty as before). dfl_bind: the live ring becomes slot's (positions >= keep forgotten)
    void dfl_bind(int slot, int keep);
    void dfl_ctx_src(int rows, const int* pos, const bf16* src);  // dfl_ctx from other tap rows
    std::vector<int> dfl_mq_;                // multi-prompt batch: rows kept per segment (dfl_multi_plan)
    void dfl_multi_plan(const PfSeg* sg, int nseg, int n);
    void dfl_multi_end(const PfSeg* sg, int nseg);
    bf16* cpt_dst_[2] = {nullptr, nullptr};  // (context-parallel worker) the TP ranks' D3 tap buffers
    int cpt_cap_ = 0, cpt_lo_ = 0;
    int* cpt_rel_d_ = nullptr;               // this batch's first position - cpt_lo_ (device)
    const bf16* ctx_src_ = nullptr;          // dfl_ctx's tap rows (nullptr: dfl_->tap)
    W8 lm_;
    // [q35-head4r] verify head, greedy rows without masks / bans: INT4 RTN g128 screen of lm_'s rows + exact bf16 rescore
    // of the top h4r_ from mapped pinned host rows (same permuted row order as lm_), FLASH_HEAD4R=R (0: the INT8 head)
    W4 lm4_;
    bf16* h4host_ = nullptr;
public:
    void free_head_host() { if (h4host_) { cudaFreeHost(h4host_); h4host_ = nullptr; } }  // [q35-rev-m4] (qe_destroy)
private:
    H4Ws h4ws_{};
    int h4r_ = 0;
    W8 dlm_;               // balanced draft head (this card's share of the draft vocabulary by rank)
    int dlm_real_ = 0;  // balanced draft head: its real rows (the rest pad the slice to 16)
    int* dmap_ = nullptr;
    const bf16* embed_ = nullptr;
    int ll_idx_ = 0;
    // buffers
    float* R_ = nullptr;      // [MAXM][10240]
    bf16* hn_ = nullptr;      // normed HC input [MAXM][10240]
    float* z_ = nullptr;      // [MAXM][336]
    bf16* zb_ = nullptr;      // [MAXM][384]
    float* inj_ = nullptr;    // [MAXM][4]
    float* hu_ = nullptr;     // fused HC: per-stream down sums [MAXM][4][336]
    float* hss_ = nullptr;    // and sums of squares [MAXM][4]
    float* gates_ = nullptr;  // [MAXM][10240]
    bf16* x_ = nullptr;       // block input [MAXM][2560]
    __half* xh_ = nullptr;    // the same in XH layout
    int projw_ = 9216, outw_ = 2048;  // row widths of proj_ (in-projections) and ah_ / ab_ (out-projection inputs)
    float* proj_ = nullptr;   // [MAXM][projw_]
    // [pfs-uin] QFN sequence-parallel trunk: the DeltaNet in-projection of a whole 2-chunk unit in one row GEMM (uinp_:
    // 2 PFM rows of the in-projection width), read by gdn() for the unit's chunks (uin_L_ = the layer, uin_x0_ = its x rows)
    float* uinp_ = nullptr;
    const bf16* uin_x0_ = nullptr;
    const void* uin_L_ = nullptr;
    int uin_n_ = 0;
    bf16* uab_ = nullptr;  // [pfs-uout] the unit's DeltaNet out-norm rows (2 PFM rows x vl DV), out-projected once per unit
    bool uout_ = false;
    bool gdn_pf_unit_out(int m) const;
    float* proj2_ = nullptr;  // [MAXM][640]
    __half* ah_ = nullptr;    // XH input of an out projection [MAXM][2048]
    bf16* ab_ = nullptr;      // bf16 input of the INT8 o_proj [MAXM][2048]
    float* part_ = nullptr;   // [MAXM][2560]
    float* y_ = nullptr;      // [MAXM][2560]
    float* attn_x_ = nullptr; // exchange rows [MAXM][24 * 258]
    float* attn_all_ = nullptr;  // [ngpu][MAXM][24 * 258]
    float* qbuf_ = nullptr;   // roped/normed q [MAXM][24][256], k/v rows [MAXM][2][256] after it
    // MoE
    float* rlog_ = nullptr;   // router logits [MAXM][528]
    float* rfpart_ = nullptr;  // router v5: K-split partials
    unsigned* rfcnt_ = nullptr;  // router v5: arrival counter
    int* njobs_ = nullptr;    // device
    int dn_fx_ = 0;           // decode MoE down in exact fixed point (full batch invariance)
    int maxjob_ = MAXJOB, maxjob_pf_ = MAXJOB_PF;  // job list capacities of this card (decode, prefill)
    MoeJob* jobs_ = nullptr;  // [maxjob_]
    float* jw_ = nullptr;     // job weights [MAXJOB][MAXM]
    __half* acth_ = nullptr;  // weighted GLU activations XH [MAXJOB][MAXM][128]
    int* jrow_ = nullptr;     // grouped MoE (m > 8): per job {row count, rows} [MAXJOB][MAXM + 1]
    // Hybrid AVX2 CPU cold-expert decode lane (in-place cold split + mapped pinned doorbell)
    MoeJob* jobs_tmp_ = nullptr;
    float* jw_tmp_ = nullptr;
    int* jrow_tmp_ = nullptr;
    unsigned long long* cpu_seq_d_ = nullptr;
    std::shared_ptr<QfnCpuLane> cpu_lane_;
    bool cpu_lane_pend_ = false;
    int cpu_lane_par_ = 0;
    int cpu_lane_m_ = 0;
    int cpu_pct_single_ = 50;
    int cpu_min_cold_ = 2;
    int cpu_max_single_ = 2;
    std::shared_ptr<HostFastAr> fast_ar_owner_;
    HostFastAr* fast_ar_d_ = nullptr;
    uint32_t* arf_seq_d_ = nullptr;
    float* yd_ = nullptr;     // scratch [MAXM][10240] (PLE)
    int* toks_ = nullptr;     // device tokens [MAXM]
    int* posd_ = nullptr;     // device position
    bf16* pler_ = nullptr;    // device n-gram rows [MAXM][2560]
    __half* pleh_ = nullptr;  // XH of them
    float* logits_ = nullptr; // [MAXM][vocab slice]
    float *pairs_ = nullptr, *pairs_all_ = nullptr;
    int* otok_ = nullptr;
    float* xrecv_ = nullptr;
    // no peer access + host staging: device receive slots of the staged q / partial exchanges (the copies land here, the
    // consumers read device memory; the direct sends keep the host-mapped xrecv_ / xqrecv_)
    float *xrecvd_ = nullptr, *xqrecvd_ = nullptr;
    // ... and their consumer flag words in device memory (k_xs_local / k_qxlocal16 raise them on this card): the
    // consumers poll a flag in every block, from host-mapped words that was a PCIe read per block (k_qsa_comb16 4.3 ms
    // per 512-row chunk, 3 cards without P2P)
    unsigned *xflagd_ = nullptr, *xqflagd_ = nullptr, *xiflagd_ = nullptr;
    unsigned* xpcnt_ = nullptr;  // k_xpull block counters [q, partials, indexer][kXchgRanks]
    // no peer access, direct exchange: pull the peers' rows into the device slot, point x's own slot / flags there
    void xpull(Xchg& x, int kind, int mr, size_t rowb, size_t per);
    unsigned *xflags_ = nullptr, *xseq_ = nullptr, *xdone_ = nullptr, *xscnt_ = nullptr, *xqscnt_ = nullptr, *xiscnt_ = nullptr;
    float* xpr_[kMaxTp] = {};
    bool qsa_a_ = false;
    bool agq_on_ = false;     // MoE input quantized + routed on the owner, compact rows gathered
    bool moe_pre_ = false;    // this moe() call's rows are quantized and routed already (gsel_ / gw_ / gsh_ at the rows)
    bf16* agq_x_ = nullptr;   // owner scratch [AG_CAP][H]: router input x
    int8_t* agq_r8_ = nullptr;
    float2* agq_r8s_ = nullptr;
    float* agq_rlog_ = nullptr;
    bool qx_on_ = false;      // FLASH_QX_LOCAL: prefill q of the peers' heads computed here (no q exchange)
    float* qxb_ = nullptr;    // its fp32 projection rows [PFM][(NQ - local) x HD]
    uint4* w48_ = nullptr;    // [q35-i4a-pf8] INT8 scratch of one dense INT4 matrix (prefill: W8A8 row GEMM on it)
    W8 pf8(const W4& w);      // w expanded into w48_ (exact; null q: off, FLASH_W4PF8=0 or no scratch)
    float* xqrecv_ = nullptr;
    unsigned *xqflags_ = nullptr, *xqseq_ = nullptr, *xqdone_ = nullptr;
    float* xqpr_[kMaxTp] = {};
    unsigned* xqpf_[kMaxTp] = {};
    unsigned* xpf_[kMaxTp] = {};
    // decode collectives through host memory (comm_.dxfer == kXferHost, QE_DECODE_COMM): the decode / verify rows' QSA
    // q, partial and indexer exchanges (direct sends) land in pinned host-mapped slots + flags instead of the peers'
    // device memory, so no SM store crosses a peer link; prefill keeps the device slots (its own transfer path)
    bool dhx_ = false;        // the current step's exchanges use the host slots
    bool dhs_ = false;        // the host slots exist (QE_DECODE_COMM=host, or auto before the calibration)
    int dpath_[2] = {0, 0};   // decode path of single-sequence / batched steps (kXfer*)
    bool in_batch_ = false;   // inside batch_launch (its inner forwards keep the batched path)
    // the all-reduces / all-gathers follow the mode's pick; the flag-based QSA exchanges (dhx_) use host memory only
    // when both modes picked it, so one flag set serves the whole run (two sets behind one sequence counter could go
    // stale across 2^31 exchanges, review L2)
    void dpath_use(int mode) {
        if (!dhs_ || (in_batch_ && mode == 0)) return;
        comm_.dxfer = dpath_[mode];
    }
    float *xrecvH_ = nullptr, *xqrecvH_ = nullptr, *xirecvH_ = nullptr;
    unsigned *xflagsH_ = nullptr, *xqflagsH_ = nullptr, *xiflagsH_ = nullptr;
    float *xprH_[kMaxTp] = {}, *xqprH_[kMaxTp] = {}, *xiprH_[kMaxTp] = {};
    unsigned *xpfH_[kMaxTp] = {}, *xqpfH_[kMaxTp] = {}, *xipfH_[kMaxTp] = {};
    // ... and the device pull slots of those host slots (bpx03#21): k_xpull copies the peers' rows once into device
    // memory and raises device flags, as without peer access, so the attention blocks do not each poll host flags and
    // read the rows over PCIe (plain cudaMalloc, freed in free_dhost; QE_HOST_XPULL=0: off)
    float *xrecvdH_ = nullptr, *xqrecvdH_ = nullptr;
    unsigned *xflagdH_ = nullptr, *xqflagdH_ = nullptr, *xiflagdH_ = nullptr, *xpcntH_ = nullptr;
    int *tok_h_ = nullptr, *pos_h_ = nullptr, *out_h_ = nullptr;  // pinned staging (graph inputs / outputs)
    bf16* ple_h_ = nullptr;
    cudaGraphExec_t graph_[2][2][MAXM + 1] = {};  // [sampling][selection][m]
    cudaGraphExec_t mgraph_[2][2][MAXM + 1] = {};
    cudaGraphExec_t sgraph_[2][2][2][MAXM] = {};
    bool lk_on_ = false, lk_dfl_ = false; int lk_dfl_hi_ = 16, lk_dfl_min_ = 8; static constexpr int kLkStep = 2; int lk_dfl_ctx_ = 8192, lk_dfl_hil_ = 32, lk_dfl_off_ = 16, lk_dfl_offmax_ = 256; int *lkgate_h_ = nullptr, *lkgate_d_ = nullptr; std::map<int, std::pair<int, int>> lkad_;  /* [q4-lk-dfl-adapt] per slot {off, miss} */  // [q4-lk-dfl] (kLkStep: dfl_launch_ mark of a lookup step) FLASH_LK_DFL (default 1): lookup steps beside DFlash2 (match >= FLASH_LK_DFL_HI)
    bool lk_avail_ = false;  // [q35-dfl-rev M1] lookup buffers allocated (FLASH_LOOKUP, not PP); lk_on_ = lk_avail_ && no DFlash2 drafter
    int lk_mmin_ = 6, lk_llo_ = 8, lk_hi_ = 24, lk_lmax_ = 16, lk_kfull_ = -1;
    cudaStream_t lkst_ = nullptr;
    bool idx_seg_gm_ = false;  // [q35-ctx-1m] the segment merge reads from global memory (S beyond the smem opt-in)
    int idx_seg_smem_cap_ = 0; // max merge keys in dynamic smem when idx_seg_gm_ (smem radix up to this, gm above)
    int idx_seg_smem() const;  // k_idx_local_seg1's dynamic shared memory (engine.cu)
    unsigned* icand_ = nullptr;  // [q35-idxseg] decode indexer segment candidates [MAXM][idx_seg_s_][IDX_TOPB]
    int isel_cap_ = 0;  // [q35-rev-m3] blocks of k_idx_select_seg resident at once on this card
    int isel_cap256_ = 0;  // [q4-idx-tc-dec] the same at 256 threads per block (FLASH_IDX_SELSEG256)
    int idx_tcb_g_[2] = {0, 0};  // [q4-idx-tc-dec] grid of k_idx_score_tcb<1> / <2>: its resident blocks on this card
    int lbc_ = 0;  // indexer local blocks of one context (score / select row stride; [q35-rev-m1])
    int idx_seg_s_ = 0;          // segments per row (0: k_idx_local as before)
    unsigned* ictr_ = nullptr;   // [q35-idxseg] per-row arrival counters of k_idx_local_seg1
    unsigned* dnctr_ = nullptr;  // [q35-dnfuse] per value head arrival counters of k_dn_rec_d<true>
    unsigned *iscnt_ = nullptr, *isdone_ = nullptr;  // [q35-idxsel] segment counts [MAXM][S], row arrivals [MAXM]
    unsigned* ithr_ = nullptr;  // [e-idxsel-tp] TP ranks: the rows' global thresholds (k_idx_thr -> k_idx_select_seg) [MAXM]
    float* hcp_ = nullptr;  // decode HC down group partials [MAXM][HC][20][HCD_ROWS]
    unsigned long long* detpart_ = nullptr;  // FLASH_DETERMINISTIC: fixed-point MoE partial accumulator [pfbn_][H]
  public:
    static constexpr int DBGK = 12;          // FLASH_DBGHASH kinds per layer (flash_main prints the names)
    unsigned long long* dbgh_ = nullptr;     // FLASH_DBGHASH: per layer hashes of the prefill intermediates
    unsigned long long* rowh_ = nullptr;     // FLASH_DBGHASH=2: per (layer, row) hashes [LAYERS][pfbn_][4] (debug)
    double* rowl1_ = nullptr;
    void* xqsnap_ = nullptr;
    void* actsnap_ = nullptr;     // FLASH_DBG_GU2X: the first gate_up's output (debug)      // FLASH_DBG_XQCHK: copy of the MoE gate_up inputs (debug)
    unsigned* xqrec_ = nullptr;   // FLASH_DBG_XQCHK: host-mapped records of changed rows
    void dbg_xqrep(int rep) {
        if (!xqrec_) return;
        CUDA_CHECK(cudaSetDevice(dev_));
        CUDA_CHECK(cudaStreamSynchronize(st_));
        const unsigned n = xqrec_[0];
        if (n) printf("xqchk rep %d rank %d: %u changed rows during gate_up\n", rep, p_.rank, n);
        for (unsigned k = 0; k < n && k < 12; k++) {
            const unsigned* e = xqrec_ + 8 + k * 6;
            printf("  layer %u %s row %u word %u: now %08x was %08x\n", e[0], e[1] == 2 ? "act (gate_up run 2 vs 1)" : e[1] ? "tl" : "xh/xq", e[2], e[3], e[4], e[5]);
        }
        xqrec_[0] = 0;
    }                // FLASH_DBGHASH=2: per (layer, row) L1 norm of the MoE partial (debug)
    void dbg_rowl1(std::vector<double>& out) {
        out.assign((size_t)LAYERS * rowh_n_, 0.0);
        if (!rowl1_) return;
        CUDA_CHECK(cudaMemcpy(out.data(), rowl1_, out.size() * 8, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemset(rowl1_, 0, out.size() * 8));
    }
    int rowh_n_ = 0;
    void dbg_rowh(std::vector<unsigned long long>& out) {
        out.assign((size_t)LAYERS * rowh_n_ * 4, 0);
        if (!rowh_) return;
        CUDA_CHECK(cudaSetDevice(dev_));
        CUDA_CHECK(cudaStreamSynchronize(st_));
        CUDA_CHECK(cudaMemcpy(out.data(), rowh_, out.size() * 8, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemset(rowh_, 0, out.size() * 8));
    }
    void dbg_hashes(std::vector<unsigned long long>& out) {
        out.assign((size_t)(LAYERS + 1) * DBGK, 0);
        if (!dbgh_) return;
        CUDA_CHECK(cudaSetDevice(dev_));
        CUDA_CHECK(cudaStreamSynchronize(st_));
        CUDA_CHECK(cudaMemcpy(out.data(), dbgh_, out.size() * 8, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemset(dbgh_, 0, out.size() * 8));
    }
  private:
    unsigned *nf_h_ = nullptr, *nf_d_ = nullptr, nf_seen_ = 0;  // non-finite guard counter (host-mapped)
    unsigned *nfr_h_ = nullptr, *nfr_d_ = nullptr;   // per row: non-finite seen (host-mapped, MAXM rows)
    unsigned long long nf_pending_ = 0;              // rows flagged since the last take_nf (bit r: row r)
    int nf_calls_ = 0;                               // checks so far (FLASH_GUARD_TEST_AT)
    int brps_ = 1;                                   // rows per segment of the last batched step
    int *hd_ = nullptr, *hn_d_ = nullptr, *lk_ = nullptr;
    // uniform lookup result (decode hang seen in testing): every rank's lk_ gathered, rank 0's installed everywhere
    static constexpr int kLkWords = 1 + 31;  // count + up to 31 drafts (lk_lmax_ <= MAXP - 1 = 16)
    float* lkall_ = nullptr;
    unsigned* lkdiff_ = nullptr;  // host-mapped: lookups where a rank's own result differed from rank 0's
public:
    unsigned lk_disagreements() const { return lkdiff_ ? *(volatile unsigned*)lkdiff_ : 0u; }
private:
    unsigned long long* lkbest_ = nullptr;
    // global answer corpus for the lookup (FLASH_CORPUS tokens, default 0 = off): device copy on every card
    int *cd_ = nullptr, *cn_d_ = nullptr;
    unsigned long long* lkbestc_ = nullptr;
    int ccap_ = 0, cpos_ = 0, cfill_ = 0;
    bool cwrapped_ = false;
    void lk_scan_emit();
    int* lkrg_ = nullptr;  // lookup region state (device); k_lk_emit's region policy argument is nullptr (global policy)
    bool sel_on_ = false;     // indexer block selection in the graphs being built (context > 2051)
    int spos_ = 0;            // position of the device-side speculative loop
    float* xirecv_ = nullptr;
    unsigned *xiflags_ = nullptr, *xiseq_ = nullptr, *xidone_ = nullptr;
    float* xipr_[kMaxTp] = {};
    unsigned* xipf_[kMaxTp] = {};
    float* iscore_ = nullptr;
    bool idx_gk_ = false;     // block-selection keys in global memory (k_idx_local<true>): a card's blocks exceed smem
    int *isel_ = nullptr, *insel_ = nullptr;
    unsigned *sw_stamp_ = nullptr, *sw_cid_ = nullptr;  // FLASH_SELWIN (KV streaming gate)
    unsigned long long* sw_c_ = nullptr;
    unsigned* iloc_ = nullptr;
    bool sampling_ = false;
    SampleParams* sp_ = nullptr;
    float *cand_ = nullptr, *cand_all_ = nullptr;
    int* curpos_ = nullptr;   // positions of the layers being run (trunk posd_, MTP mposd_)
    int *motok_ = nullptr, *mposd_ = nullptr, *vtok_ = nullptr, *acc_ = nullptr, *dr_ = nullptr, *hist2_ = nullptr;
    int *em_ = nullptr, *em_h_ = nullptr;  // emitted tokens (host-mapped)
    NgramDev ngp_{};
    // [disk-tier-r45fix] (review L3) the n-gram staging thread (start_ngram_stage): stop flag, the thread (detached only if a
    // Worker were ever destroyed without ngram_stop), its mapped buffers (request, rows, flags)
    struct NgThread {
        std::thread t;
        ~NgThread() { if (t.joinable()) t.detach(); }
    };
    std::shared_ptr<std::atomic<bool>> ng_stop_;
    NgThread ng_thr_;
    void* ng_bufs_[3] = {nullptr, nullptr, nullptr};
    bool moe_last_part_ = true;  // [disk-tier-r45fix] (review L7) the MoE part being run is the layer's last
    cudaEvent_t ev0_ = nullptr, ev1_ = nullptr;
    cudaEvent_t ev1p_ = nullptr;  // FLASH_BGAP (diagnostic): the previous batched step's end event
    bool bgap_prev_ = false; double bgap_sum_ = 0, bgpu_sum_ = 0; int bgap_n_ = 0;
    double bgap_tfin_ = 0, bgap_tl0_ = 0, bgap_tg_ = 0, bgap_hpre_ = 0, bgap_hin_ = 0, bgap_te0_ = 0, bgap_te1_ = 0, bgap_hec_ = 0, bgap_tla_ = 0, bgap_hla_ = 0;  // host clock (us): finish, launch entry, graph launch
    // FLASH_HOSTT=1 (diagnostic): host phases of the single-sequence step and the GPU idle gap between steps (rank 0)
    cudaEvent_t htev_[2] = {nullptr, nullptr};
    int ht_i_ = 0, ht_n_ = 0;
    double ht_t_[6] = {0, 0, 0, 0, 0, 0}, ht_fin_ = 0, ht_tl_[3] = {0, 0, 0}, ht_e_[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    int ht_en_ = 0, ht_dirty_ = 0;
    bool ht_spec_ = false;  // (FLASH_HOSTT: the current ec_tick is spec_launch's)
    // batched prefill: all-reduces + residual updates on a second stream, overlapped with the next chunks' compute
    cudaStream_t cst_ = nullptr;
    // CE: second comm stream for the part of a prefill collective after the reduce-scatter (HC read,
    // router / quantization, row all-gather), so the next unit's reduce-scatter goes on the link meanwhile
    cudaStream_t cst2_ = nullptr;
    cudaEvent_t evs_ = nullptr;
    cudaStream_t pfs_ = nullptr;            // decode: L2 prefetch of the next HC weights (graph side branch)
    cudaStream_t pfs2_ = nullptr;  // side stream of the lookup chain's conditional body capture
    cudaEvent_t pfe0_ = nullptr, pfe1_ = nullptr;
    bool in_cond_ = false;
    // [r3-ledger] step ledger of the single-sequence decode step (QE_LEDGER=<path>; src/common/qe_ledger.h,
    // tools/ledger.py). Off: no member is touched beyond one static flag, captures and launches are unchanged.
    qe_ledger::Marks led_;
    std::map<cudaGraphExec_t, qe_ledger::Marks::List> led_g_;  // marks captured into each step graph
    qe_ledger::Marks::List led_body_, led_pend_;  // the last body's marks; the launched step's marks
    bool led_want_ = false, led_pend_eager_ = false, led_has_ = false;
    bool led_quiet_ = false;  // after the trunk: the drafter's own layers add no marks (one "drafter" phase)
    std::string led_kind_;
    double led_t0_ = 0, led_rows_ = 0;
    void led_launch_begin(const char* kind, int rows);
    void led_captured(cudaGraphExec_t ge);
    void led_launched(cudaGraphExec_t ge);
    void led_finish(int n);
    void ledp(const char* phase) {  // a phase of the decode step ends here (inside an opened step body only)
        if (led_.is_open() && !in_cond_ && !led_quiet_) led_.point(st_, phase);
    }
    float* mld_[8] = {};  // [q35-qtail] key splits (AttnDst) whose merge is folded into the combine (mls_ > 0)
    int mls_ = 0;
    const HcW* next_hc_ = nullptr;          // the HC read after the next all-reduce (prefetch target)
    // [q35-xll] qll_cur_: the q of this QSA layer went as tagged words (the attention polls them)
    bool qll_cur_ = false, qsendf_ = false, psendf_ = false;  // psendf_: k_attn_merge already sent the partial words  // [q35-xll] qsendf_: k_qsa_prep already sent the q words
    int hcl2_ = 2;                          // FLASH_HCL2 (default 2): bit 0 down weights during the AR (slower), bit 1 up weights during mid
    std::vector<cudaEvent_t> evp_, evd_;  // per chunk: partial ready (compute), reduced + applied (comm)
    cudaEvent_t evm_ = nullptr;
    cudaEvent_t pfq0_ = nullptr, pfq1_ = nullptr;  // prefill q exchange on the side stream (fork / join)           // MoE partials of the batch ready
    int prev_m_ = 0;
    unsigned* stepc_ = nullptr;
    float* Rmin_ = nullptr;   // MTP chain input row
    // pipeline stage hand-off (pp_io): host rows of the next call, and the decode rows' device staging (MAXM rows, the
    // graphs copy them to / from R_ at fixed addresses)
    const char* pp_hin_ = nullptr;
    char* pp_hout_ = nullptr;
    char* pp_hxo_[3] = {};                   // PP x TP: more receivers of this rank's rows (the next stage has more ranks)
    int pp_nxo_ = 0;
    bool pp_skip_out_ = false;               // PP x TP: no rank of the next stage reads this rank's rows
    int pp_par_ = 0;
    bool pp_in_local_ = false;               // the input is this card's own receive buffer (P2P: no link leg here)
    bool pp_rx_want_ = false;
    std::vector<const Worker*> vtp_;  // shared expert views (set_views)
    // [q4pp-res] resident view groups (FLASH_PP_VIEW_RES, mode A stage): the cold groups [vres_x_, ncold) of every layer
    // copied once into this stage's own VRAM at load (cdev = 2, read in place, never staged); [0, vres_x_) go through
    // the staging ring as before. Returns the ring groups per half still needed (0: all resident)
    int view_resident(long long keep_b, bool own = false);
    // [q4pp-lend] TP side: the band per K / V array, its offset, its chunks; dirty: the TP rank's rows reached into it
    size_t lend_arr_ = 0, lend_off_ = 0;
    // [q4cp-tp] dynamic band (context-parallel workers): the TP rows may reach lend_low_ (the lowest band byte a C worker
    // maps now; 0: lend_off_); the C worker's fixed buffers start at lend_fix_ (lend_note: dirty only past it)
    size_t lend_low_ = 0, lend_fix_ = 0;
    size_t lend_line_off() const { return lend_low_ ? lend_low_ : lend_off_; }
    std::vector<unsigned long long> lend_pool_;
    bool lend_dirty_ = false;  // (the band is zeroed at creation, the stage fills it after)
    void lend_note(long long ctx_abs);
    char* vmm_map3(size_t head_bytes, size_t lend_chunks, size_t al_chunks);
    // stage side: the TP rank's chunks, the next unused one; buffers zeroed at a take; the copies' sources
    std::vector<unsigned long long> arena_;
    size_t arena_next_ = 0, arena_g_ = 0;
    std::vector<std::pair<char*, size_t>> arena_clear_;
    std::vector<std::vector<const char*>> vsrc_;
    bool arena_valid_ = false;
    bool vres_own_ = false;
    bool cpdyn_ = false;               // [q4cp-tp] K / V scratch mapped per prompt from the top of the band
    size_t cp_nper_ = 0, cp_narr_ = 0, cp_dyn0_ = 0, cp_tpoff_ = 0;
    std::vector<unsigned long long> cp_kvva_;  // the K / V arrays' reserved VA (one per array)
    std::vector<size_t> cp_kvmap_;              // bytes mapped now per array
    size_t cp_kvres_ = 0;                       // reserved bytes per array  // [q4cp-tp] resident view copies in own memory although the worker has a band
    char* arena_map(size_t bytes, bool clear);
    char* vres_ = nullptr;
    long long vres_n_ = 0;
    int vres_x_ = 0;
    void* gctx_ = nullptr;  // CUgreenCtx: green context (TP ranks sharing a card), streams made in it
    void* gpart_ = nullptr;  // [q4cp-smres] CUgreenCtx of the D3 C worker's partition (null: none)
    cudaStream_t st_main_ = nullptr, st_part_ = nullptr, cpst_main_ = nullptr, cpst_part_ = nullptr;
    cudaEvent_t part_ev_ = nullptr;
    bool part_on_ = false;
    int gsms_ = 0;
    int wdid_ = 0;  // watchdog / breadcrumb identity (TP rank, or the pipeline worker index)
    void mkstream(cudaStream_t* s, unsigned flags, int prio);
    int vown_ = -1;
    void view_groups(Layer& L, int li, const SafeTensors& st, const std::string& pre);  // li = -1: the MTP block
    const char* cold_h(const Layer& L, int j) const { return L.csrc_h.empty() ? L.hgroups_h + (size_t)j * GRP_BYTES : L.csrc_h[j]; }
    const char* cold_d(const Layer& L, int j) const { return L.csrc.empty() ? L.hgroups + (size_t)j * GRP_BYTES : L.csrc[j]; }
    // copies out of the cold sources: host -> device (TP), or any (views: peer VRAM too)
    cudaMemcpyKind cold_kind() const { return vtp_.empty() ? cudaMemcpyHostToDevice : cudaMemcpyDefault; }
    void* pp_rx_[2] = {};
    int pp_rx_rows_ = 0;
    float *pp_din_ = nullptr, *pp_dout_ = nullptr;
    bf16 *pp_wire_in_ = nullptr, *pp_wire_out_ = nullptr;  // FLASH_PP_HOP16: bf16 rows before unpack / after pack
    cudaStream_t hopst_ = nullptr;           // overlapped prefill hop: copy stream, per-chunk input events, fork / join
    std::vector<cudaEvent_t> hev_in_;
    cudaEvent_t hev_fork_ = nullptr, hev_join_ = nullptr;
    bool pp_hov_ = false;                    // this prefill batch's hop runs chunk by chunk on hopst_ inside the graph
    void hop_in(float* dst, const char* src, int rows, cudaStream_t s);    // wire rows -> fp32 rows (+ link emulation)
    // fp32 rows -> wire rows at row `off` of every output (pp_hout_ + pp_hxo_) (+ link emulation)
    void hop_out(const float* src, size_t off, int rows, cudaStream_t s);
    void pp_in_rows(float* dst, int m);    // before a launch: the previous stage's rows (serial, outside the graph)
    void pp_out_rows(const float* src, int m);  // after it: this stage's rows (serial, outside the graph)
    // steering (set_steer): vectors, per-slot {vector, mode, lo, hi} and scale [slots] and the bound slot's copy [1]
    float *steer_w_ = nullptr, *steer_dw_ = nullptr, *steer_sc_d_ = nullptr, *steer_csc_d_ = nullptr;
    int *steer_sl_d_ = nullptr, *steer_csl_d_ = nullptr;
    int steer_nv_ = 0, steer_lo_ = LAYERS, steer_hi_ = -1;  // union of the vectors' file layers
    std::vector<int> steer_sl_h_, steer_lo_v_, steer_hi_v_;
    std::vector<float> steer_sc_h_;
    float* cap_ = nullptr;           // capture accumulators [LAYERS][H] (active between cap_begin / cap_end)
    float* cap_buf_ = nullptr;
    int cap_skip_ = 0;
    int steer_pend_ = -1;                // a layer output to steer, applied by the next HC read (fused) or flush
    const int* steer_prs_ = nullptr;     // its row -> slot map (nullptr: the bound slot)
    SteerArg steer_arg(int li, const int* rslot) const;
    // rows [0, m) of R at layer li's output now (y: pending update or null), or mark it pending (fused into the next
    // decode HC read; flush_y / an unfused read launch the separate kernel)
    void steer(int li, int m, const int* rslot, cudaStream_t s, float* R, const float* inj, float* y);
    void steer_mark(int li, const int* rslot) { if (steer_w_ && li >= steer_lo_ && li <= steer_hi_) { steer_pend_ = li; steer_prs_ = rslot; } }
    void steer_flush(int m);  // a pending layer-output steering as the separate kernel (before the pending update)
};

// expert cache statistics of all cards: per decode launch misses summed over the cards (steps aligned)
// cached CUDA graphs since the start (graph budget FLASH_GRAPH_MB, review F5): the largest card's estimated total and
// peak against its budget, graphs destroyed to stay in the budget, graphs too large for it, instantiate OOMs, steps
// run without graphs after a failed retry (all cards). Atomic reads: also called from the server thread.
inline std::string graph_summary(const std::vector<Worker*>& W) {
    std::map<int, std::array<long long, 3>> card;  // dev -> {est bytes, peak bytes, budget bytes}
    long long fit = 0, big = 0, oom = 0, eager = 0;
    for (const Worker* w : W) {
        if (!w) continue;
        auto& c = card[w->device()];
        c[0] += (long long)w->gbytes_.load(std::memory_order_relaxed);
        c[1] += (long long)w->gpeak_.load(std::memory_order_relaxed);
        c[2] += (long long)w->gbudget_;
        fit += w->gfit_.load(std::memory_order_relaxed); big += w->gbig_.load(std::memory_order_relaxed);
        oom += w->graph_oom_.load(std::memory_order_relaxed); eager += w->graph_eager_.load(std::memory_order_relaxed);
    }
    long long est = 0, peak = 0, bud = 0;
    for (auto& [d, c] : card) { est = std::max(est, c[0]); peak = std::max(peak, c[1]); bud = std::max(bud, c[2]); }
    char b[256];
    snprintf(b, sizeof b, "graphs: est %.0f MB (peak %.0f) of %.0f MB per card, %lld destroyed for the budget, %lld too big, "
             "%lld instantiate OOM, %lld eager", est / 1048576.0, peak / 1048576.0, bud / 1048576.0, fit, big, oom, eager);
    return b;
}

inline std::string ec_summary(std::vector<Worker*>& W) {
    long long st = 0, t = 0, ms = 0, pt = 0, pm = 0, cp = 0, ek = 0, ef = 0, ekp = 0;
    int nc = 0, res = 0, live = 0, slots = 0;
    double bw = 0;
    std::vector<int> per;
    for (Worker* w : W) {
        const Worker::EcStats& s = w->ec_stats();
        st = std::max(st, s.dec_steps); t += s.dec_touch; ms += s.dec_miss; pt += s.pf_touch; pm += s.pf_miss;
        cp += s.copies; ek += s.ev_kv; ekp += s.ev_kv_pend; ef += s.ev_freq; nc += s.ncold; res += s.resident; live += s.live_slots; slots += s.slots;
        bw = std::max(bw, s.seed_gbs);
        if (per.size() < s.step_miss.size()) per.resize(s.step_miss.size(), 0);
        for (size_t i = 0; i < s.step_miss.size(); i++) per[i] += s.step_miss[i];
    }
    std::vector<int> so = per;
    std::sort(so.begin(), so.end());
    char b[640];
    snprintf(b, sizeof b,
             "expert cache: %lld decode steps, misses/step mean %.2f p50 %d p90 %d max %d (all cards), cold-group hit rate "
             "%.1f%% decode (%lld/%lld) %.1f%% prefill (%lld/%lld); copies %lld, evicted kv %lld (copy in flight %lld) freq %lld; resident %d/%d "
             "cold groups, live slots %d/%d; seed H2D %.1f GB/s",
             st, st ? (double)ms / st : 0.0, so.empty() ? 0 : so[so.size() / 2], so.empty() ? 0 : so[so.size() * 9 / 10],
             so.empty() ? 0 : so.back(), t ? 100.0 * (t - ms) / t : 100.0, t - ms, t, pt ? 100.0 * (pt - pm) / pt : 100.0,
             pt - pm, pt, cp, ek, ekp, ef, res, nc, live, slots, bw);
    std::string dts;  // [disk-tier-r3]
    for (Worker* w : W)
        if (w->dt_on()) dts += "; " + w->dt_summary();
    {  // [q4-ondemand] FLASH_EC_REFILL: groups moved on the card out of reclaimed slots, bulk refill copies
        long long rh = 0, rf = 0;
        bool on = false;
        for (Worker* w : W) { const Worker::EcStats& s = w->ec_stats(); rh += s.rehomed; rf += s.refilled; on |= w->ec_refill_; }
        if (on) dts += "; refill: " + std::to_string(rh) + " moved on the card, " + std::to_string(rf) + " refilled";
    }
    for (Worker* w : W)  // [q4-ec-adapt] FLASH_EC_ADAPT since the start (switches, decode launches under the small-card policy)
        if (const ec_seed::Adapt* a = w->ec_adapt()) {
            char ab[160];
            snprintf(ab, sizeof ab, "; adapt: %lld switches, %s now, %lld of %lld decode launches miss-bound", a->flips,
                     a->fast ? "on" : "off", a->fast_launches, a->launches);
            dts += ab;
        }
    return std::string(b) + dts + "; " + graph_summary(W);
}

}  // namespace flash
