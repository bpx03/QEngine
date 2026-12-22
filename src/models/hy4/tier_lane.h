#pragma once
// [hy4-w4b] Hybrid AVX2 CPU Cold-Expert MoE Lane for Hy4-flash TP.
//
// Reads directly from existing per-rank pinned host slabs (W.h_arena: Q8 repacked signed int8
// + BF16 group-128 scales) with ZERO extra host RAM and ZERO PCIe weight traffic.
// Uses strict disjoint, CCD-balanced CPU core pinning:
//   - OS reserved cores : os_reserve cores (default 2), spread across 8-core CCD groups
//   - TP GPU rank cores : ngpu cores (1 dedicated core per GPU rank), spread across CCD groups
//   - CPU lane workers  : remaining cores
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <thread>
#include <vector>

namespace hy4 {

// Local copies of fixed Hy4 geometry constants (static_assert'd against hy4.h in hy4_tp.cu)
// so hy4_cpu.cpp compiles cleanly as pure host C++ with AVX2/FMA and zero CUDA header deps.
constexpr int CPU_ELAT = 1536;
constexpr int CPU_GRP = 128;
constexpr int CPU_TOPK = 16;
constexpr int CPU_NE = 512;
constexpr int CPU_MAXR = 8;
constexpr int CPU_MAX_GPUS = 16;
constexpr float CPU_CLAMP = 10.0f;
constexpr int CPU_PF_MAX_EXPS = 128;
constexpr int CPU_PF_MAX_M = 32;

struct CpuSliceView {
    const char* h_arena = nullptr;  // [ncold][sl_bytes] (compact cold arena or full [CPU_NE])
    const int* cold_idx = nullptr;  // optional [CPU_NE]: expert -> cold index in h_arena (null = identity)
    int ng = 0;                     // groups on this rank (inter_r = ng * CPU_GRP)
    int inter_r = 0;
    size_t sl_bytes = 0;
    size_t gu_s_off = 0;
    size_t dn_q_off = 0;
    size_t dn_s_off = 0;
};

struct CpuCoreMap {
    std::vector<int> os_cpus;
    std::vector<int> tp_cpus;
    std::vector<int> lane_cpus;
    int phys_cores = 0;         // distinct physical cores available in sched_getaffinity
    int l3_domains = 0;         // distinct L3/CCD/socket domains (>0 from sysfs, 0 = flat/VM fallback)
    int sockets = 1;            // distinct physical packages
    bool hybrid_intel = false;  // true when Intel P-core (cpu_core) + E-core (cpu_atom) topology detected
    int p_cores = 0;
    int e_cores = 0;
    bool compact_tp = false;     // true when TP rank threads share SMT siblings / OS cores to avoid starving lane cores
    bool tp_lane_shared = false; // true when any TP thread shares a logical/physical core with lane_cpus (auto spin_us=0)
};

struct CpuTopoEntry {
    int cpu = 0;
    int pkg = 0;
    int core = 0;
    int l3_grp = 0;
    bool is_atom = false;
};

// Runtime x86-64 CPUID check for AVX2 + FMA + F16C (returns false on pre-Haswell / non-x86 hosts).
bool cpu_has_avx2_fma_f16c();

// Pure topology mapper (exposed for unit testing across arbitrary CPU layouts).
// `os_reserve < 0` selects auto reservation based on physical core count P (4 if P>=28, 2 if P>=12, else 1).
CpuCoreMap build_cpu_core_map_from_topo(const std::vector<CpuTopoEntry>& topo, int ngpu, int req_lane_threads,
                                        int os_reserve = -1, bool allow_ecores = false, bool allow_smt = false);

// Partition available host CPUs (via sched_getaffinity + Linux sysfs topology) into OS / TP / CPU-lane sets.
CpuCoreMap build_cpu_core_map(int ngpu, int req_lane_threads, int os_reserve = -1);

// Pin calling thread to a single logical CPU or a set of CPUs (best-effort; returns true on success).
bool pin_current_thread(int cpu_id);
bool pin_current_thread_set(const std::vector<int>& cpus);

// Spec for one small-m cold expert offloaded to CPU during prefill.
struct PrefillColdExp {
    int e = 0;
    int m = 0;                      // 1..CPU_PF_MAX_M
    int rows[CPU_PF_MAX_M];         // token row indices in [0..n_tok-1]
    float wts[CPU_PF_MAX_M];        // router weights
};

class Hy4CpuLane {
   public:
    Hy4CpuLane() = default;
    ~Hy4CpuLane() { destroy(); }

    Hy4CpuLane(const Hy4CpuLane&) = delete;
    Hy4CpuLane& operator=(const Hy4CpuLane&) = delete;

    // Start pinned worker threads on `lane_cpus` (rank-0 caller does NOT steal a lane core).
    // `default_spin_us` sets the busy-wait spin window unless overridden by `HY4_CPU_SPIN_US`
    // (pass 0 when TP rank threads share physical cores with `lane_cpus` to avoid spin starvation).
    void init(const std::vector<int>& lane_cpus, int ngpu, int max_inter_r, int default_spin_us = 3000);
    void destroy();

    bool active() const { return nthreads_ > 0; }
    int num_threads() const { return nthreads_; }
    int spin_us() const { return spin_us_; }
    bool use_fp32() const { return use_fp32_; }
    void set_use_fp32(bool v) { use_fp32_ = v; }

    // Non-blocking background L3 prefetch of predicted cold expert slabs for upcoming layer.
    // Aborts instantaneously (<1 us) when `abort_prefetch()` or `run_layer()` is called.
    void start_prefetch(const int* exps, int n_exps, const CpuSliceView* slices, int ngpu);
    void abort_prefetch();

    // Compute CPU-assigned cold experts in `rids[0..R*CPU_TOPK-1]`:
    //   1. Group active choices (rw[ch] != 0) into unique experts in first-seen order (matching k_hy4_moe_group_q8).
    //   2. Eligible cold experts have `h_dslot[e] < 0` and `cnt <= max_cnt`.
    //   3. First `quota = (cpu_pct >= 100) ? n_elig : (cpu_pct <= 0 ? 0 : (n_elig * cpu_pct + 50) / 100)`
    //      eligible cold experts run on CPU across all `ngpu` TP slices; the rest run on GPU over PCIe in parallel.
    // Writes summed CPU_ELAT output into `out_aol[0..R*CPU_ELAT-1]`.
    // Returns number of unique cold experts processed on CPU; optionally accumulates `bytes_read`.
    int run_layer(int R, const int* rids, const float* rw, const int* h_dslot, int max_cnt, int cpu_pct,
                  const uint16_t* xl_bf16, const CpuSliceView* slices, int ngpu,
                  float* out_aol, uint64_t* bytes_read = nullptr);

    // Compute a list of small-m cold experts during prefill (overlapped with GPU MoE).
    // `xl_bf16` has shape [n_tok][CPU_ELAT]. Accumulates into `out_aol[0..n_tok*CPU_ELAT-1]` (caller zeroes or clears touched rows).
    // Returns number of experts processed.
    int run_prefill_cold(int n_tok, const PrefillColdExp* exps, int n_exps,
                         const uint16_t* xl_bf16, const CpuSliceView* slices, int ngpu,
                         float* out_aol, uint64_t* bytes_read = nullptr);

   private:
    struct ColdExp {
        int e;
        int cnt;
        int rows[CPU_MAXR];
        float wts[CPU_MAXR];
    };

    enum class JobKind : int {
        Decode = 0,
        Prefetch = 1,
        Prefill = 2,
    };

    struct Job {
        JobKind kind = JobKind::Decode;
        int R = 0;
        int n_cold = 0;
        int ngpu = 0;
        bool fp32 = false;
        bool fused = false;
        const CpuSliceView* slices = nullptr;
        ColdExp cold[CPU_MAXR * CPU_TOPK];
        int p1_tasks = 0;
        int p2_tasks = 0;
        int p1_chunks_per_rank[CPU_MAX_GPUS] = {};
        int p1_off[CPU_MAX_GPUS] = {};
        int p1_total_per_exp = 0;
        int p2_chunks_per_slice = 0;
        int max_ng = 0;
        // Prefetch payload
        int pf_exps[32] = {};
        int pf_n = 0;
        // Prefill payload
        const PrefillColdExp* pf_cold = nullptr;
        int pf_cold_n = 0;
        const uint16_t* pf_xl = nullptr;
    };

    void worker_loop(int tid);
    void exec_fused_slice(int tid, int slice_idx);
    void exec_phase1_task(int task_id);
    void exec_phase2_task(int task_id);
    void exec_prefetch_worker(int tid);
    void exec_prefill_slice(int tid, int slice_idx);
    void wait_idle();

    int nthreads_ = 0;
    int max_ngpu_ = 0;
    int max_inter_r_ = 0;
    int spin_us_ = 3000;
    bool use_avx2_ = false;  // runtime CPUID AVX2+FMA+F16C availability
    bool use_fp32_ = false;  // false = 15-bit INT16 vpmaddwd (default, ~115 GB/s); HY4_CPU_FP32=1 for FP32 FMA
    bool busy_ = false;
    std::vector<int> cpus_;
    std::vector<std::thread> workers_;

    // Pre-permuted FP32 input activations [CPU_MAXR][CPU_ELAT] (F16C-rounded to match GPU hy4_load_x2_f16)
    std::vector<float> x_perm_;
    // Pre-quantized INT16 duplicated input activations [CPU_MAXR][(CPU_ELAT>>5)*64] + per-group scales [CPU_MAXR][CPU_ELAT>>7]
    std::vector<int16_t> x_i16_;
    std::vector<float> x_sc_;
    // Intermediate Down inputs per slice [u * ngpu + g][k][...]:
    std::vector<float> act_raw_;   // [max_slices][CPU_MAXR][max_inter_r_] for 8-tile half-group assembly
    std::vector<float> act_perm_;
    std::vector<int16_t> act_i16_;
    std::vector<float> act_sc_;
    // Per-(slice, group) half-chunk completion counters (avoids extra barrier for 8-tile p1 chunks)
    std::vector<uint8_t> p1_grp_cnt_;
    // Per-slice deterministic Down outputs: [slice_idx][k][CPU_ELAT] -> summed in fixed (u, g) order!
    std::vector<float> slice_out_;
    // Prefill per-expert output buffers [CPU_PF_MAX_EXPS * max_ngpu_][CPU_PF_MAX_M][CPU_ELAT] (allocated lazily)
    std::vector<float> pf_slice_out_;

    Job job_;
    std::atomic<uint64_t> gen_{0};
    std::atomic<int> p1_next_{0};
    std::atomic<int> p1_done_{0};
    std::atomic<int> p2_next_{0};
    std::atomic<int> p2_done_{0};
    std::atomic<int> sleeping_{0};
    std::atomic<bool> waiter_sleeping_{false};
    std::atomic<bool> pf_abort_{false};
    std::atomic<bool> quit_{false};
    std::mutex mu_;
    std::condition_variable cv_go_;
    std::condition_variable cv_done_;
};

// Exposed for unit testing: compute one TP slice (gate_up + SwiGLU + down) for `cnt` tokens.
void hy4_cpu_slice_ref_test(const char* slab, int ng, size_t gu_s_off, size_t dn_q_off, size_t dn_s_off,
                            const uint16_t* xl_bf16, const float* wts, int cnt, float* out_elat,
                            bool use_fp32 = false);

}  // namespace hy4
