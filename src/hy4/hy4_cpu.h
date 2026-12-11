#pragma once
// [hy4-w4b] Hybrid AVX2 CPU Cold-Expert MoE Lane for Hy4-flash TP.
//
// Reads directly from existing per-rank pinned host slabs (W.h_arena: Q8 repacked signed int8
// + BF16 group-128 scales) with ZERO extra host RAM and ZERO PCIe weight traffic.
// Uses strict disjoint, CCD-balanced CPU core pinning:
//   - OS reserved cores : os_reserve cores (default 2), spread across 8-core CCD groups
//   - TP GPU rank cores : ngpu cores (1 dedicated core per GPU rank), spread across CCD groups
//   - CPU lane workers  : remaining cores (e.g. 5+6 = 11 on 16-vCPU TP=3, 5+5 = 10 on TP=4)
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
};

// Partition available host CPUs (via sched_getaffinity) into disjoint, CCD-balanced OS / TP / CPU-lane sets.
CpuCoreMap build_cpu_core_map(int ngpu, int req_lane_threads, int os_reserve = 2);

// Pin calling thread to a single logical CPU or a set of CPUs (best-effort; returns true on success).
bool pin_current_thread(int cpu_id);
bool pin_current_thread_set(const std::vector<int>& cpus);

class Hy4CpuLane {
   public:
    Hy4CpuLane() = default;
    ~Hy4CpuLane() { destroy(); }

    Hy4CpuLane(const Hy4CpuLane&) = delete;
    Hy4CpuLane& operator=(const Hy4CpuLane&) = delete;

    // Start pinned worker threads on `lane_cpus` (rank-0 caller does NOT steal a lane core).
    void init(const std::vector<int>& lane_cpus, int ngpu, int max_inter_r);
    void destroy();

    bool active() const { return nthreads_ > 0; }
    int num_threads() const { return nthreads_; }
    bool use_fp32() const { return use_fp32_; }
    void set_use_fp32(bool v) { use_fp32_ = v; }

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

   private:
    struct ColdExp {
        int e;
        int cnt;
        int rows[CPU_MAXR];
        float wts[CPU_MAXR];
    };

    struct Job {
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
    };

    void worker_loop(int tid);
    void exec_fused_slice(int tid, int slice_idx);
    void exec_phase1_task(int task_id);
    void exec_phase2_task(int task_id);

    int nthreads_ = 0;
    int max_ngpu_ = 0;
    int max_inter_r_ = 0;
    int spin_us_ = 3000;
    bool use_fp32_ = true;  // true = FP32 sequential (F16C-matched exact parity); HY4_CPU_INT16=1 for INT16 vpmaddwd
    std::vector<int> cpus_;
    std::vector<std::thread> workers_;

    // Pre-permuted FP32 input activations [CPU_MAXR][CPU_ELAT] (F16C-rounded to match GPU hy4_load_x2_f16)
    std::vector<float> x_perm_;
    // Pre-quantized INT16 duplicated input activations [CPU_MAXR][(CPU_ELAT>>5)*64] + per-group scales [CPU_MAXR][CPU_ELAT>>7]
    std::vector<int16_t> x_i16_;
    std::vector<float> x_sc_;
    // Intermediate Down inputs per slice [u * ngpu + g][k][...]:
    //   FP32 path : [inter_r] floats
    //   INT16 path: [(inter_r>>5)*64] int16 + [inter_r>>7] float scales
    std::vector<float> act_perm_;
    std::vector<int16_t> act_i16_;
    std::vector<float> act_sc_;
    // Per-slice deterministic Down outputs: [slice_idx][k][CPU_ELAT] -> summed in fixed (u, g) order!
    std::vector<float> slice_out_;

    Job job_;
    std::atomic<uint64_t> gen_{0};
    std::atomic<int> p1_next_{0};
    std::atomic<int> p1_done_{0};
    std::atomic<int> p2_next_{0};
    std::atomic<int> p2_done_{0};
    std::atomic<int> sleeping_{0};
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
