#pragma once
// Portable hybrid AVX2 CPU cold-expert decode lane for Qwen3.8-Flash-Next W8A16.
// Zero CUDA header dependency: included by both CUDA TUs (engine.cu) and pure host C++ (tier_lane.cpp).
//
// Reads L.hgroups in-place in QEngine's tile_w8_ob_kernel W8 MMA layout (signed int8_t bytes, BF16 g128 scales)
// with 0.0 GB extra host RAM and 0.0 MB extra VRAM. Uses a 4-slot mapped pinned doorbell ring so captured CUDA
// Graphs never break and warm layers (total_cpu_jobs == 0) pay zero CPU wait.

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <thread>
#include <vector>

namespace flash {

static constexpr int kCpuLaneSlots = 4;          // power-of-2 ring indexed by (layer_idx & 3)
static constexpr int kCpuLaneMaxRanks = 8;       // max TP ranks sharing one CPU lane
static constexpr int kCpuLaneMaxRows = 32;       // matches DECM (decode / batched decode max rows)
static constexpr int kCpuLaneH = 2560;           // QFN hidden size
static constexpr int kCpuLaneGrp = 128;          // expert intermediate group width
static constexpr int kCpuLaneMaxJobsRank = 128;  // max offloaded cold groups per rank per layer
static constexpr int kCpuLaneMaxJobsTot = 512;   // max merged cold groups per layer across all ranks

struct CpuGroupJob {
    const uint8_t* base;             // host address of cold group start in L.hgroups_h (GRP_BYTES8 = 998,400 B)
    int32_t nr;                      // number of active rows (1..kCpuLaneMaxRows)
    uint8_t rows[kCpuLaneMaxRows];   // active row indices in [0..m-1]
    float w[kCpuLaneMaxRows];        // corresponding routing weights
};

struct alignas(64) CpuRankBox {
    CpuGroupJob jobs[kCpuLaneMaxJobsRank];
};

// One slot in the 4-slot GPU<->CPU mapped pinned mailbox ring.
// Synchronization protocol (lock-free, zero PCIe atomics, CUDA-graph safe):
//   1. Each rank r writes jobs[] (if n_cpu > 0); rank 0 writes m and x[0..m*H-1].
//   2. Each rank r executes __threadfence_system() and st.release.sys.global.u64 to
//      rank_word[r] = (seq << 16) | (n_cpu & 0xFFFF).
//   3. After allreduce_add (which is a full cross-rank barrier), k_cpu_lane_add on every rank reads
//      rank_word[0..ng-1]. If sum(n_cpu) == 0 -> returns immediately (zero CPU wait!).
//      If sum(n_cpu) > 0 -> all ranks spin on ld.acquire.sys(done_seq) >= seq, then add y[0..m*H-1] to y_.
//   4. CPU leader polls rank_word[0..ng-1] across slots 0..3. When all ng ranks show the same seq > last_done[p]:
//      - If sum(n_cpu) == 0 -> updates last_done[p] = seq without reading payload.
//      - If sum(n_cpu) > 0 -> all GPUs are guaranteed waiting at done_seq >= seq, so payload is immutable;
//        CPU runs all cold groups in parallel into y[0..m*H-1] and stores done_seq = seq (release).
struct alignas(64) QfnCpuSlot {
    alignas(64) uint64_t rank_word[kCpuLaneMaxRanks];  // GPU -> CPU: (seq << 16) | n_cpu
    alignas(64) uint64_t done_seq;                     // CPU -> GPU: completed seq
    alignas(64) int32_t m;                             // active decode rows (1..kCpuLaneMaxRows), written by rank 0
    int32_t pad_[15];
    alignas(64) uint16_t x[kCpuLaneMaxRows * kCpuLaneH];  // BF16 MoE inputs [m][H], written by rank 0
    alignas(64) float y[kCpuLaneMaxRows * kCpuLaneH];     // FP32 summed cold expert output [m][H], written by CPU
    CpuRankBox rank[kCpuLaneMaxRanks];
};

struct QfnCpuMailbox {
    QfnCpuSlot slots[kCpuLaneSlots];
};

struct QfnCpuConfig {
    int ngpu = 1;
    int threads = 0;          // 0 = auto from portable build_cpu_core_map()
    int os_cpus = -1;         // -1 = auto (4 if P>=28, 2 if P>=12, else 1; FLASH_OS_CPUS overrides)
    int pct_single = 50;      // % of uncached cold groups offloaded to CPU for m <= 8
    int pct_batch = 50;       // % of uncached cold groups offloaded to CPU for m > 8 (grouped)
    int min_cold = 2;         // minimum uncached cold groups on a rank in a layer to trigger CPU offload
    int max_single = 2;       // max cold groups offloaded per rank/layer on single-seq (m <= 8; 0 = uncapped)
    int spin_us = -1;         // -1 = auto (0 when tp_lane_shared, else 3000 us; FLASH_CPU_SPIN_US overrides)
    int isa_mode = 0;         // 0 = auto, 1 = avx2, 2 = scalar (FLASH_CPU_ISA=auto|avx2|scalar)
    bool fp32_math = false;   // FLASH_CPU_FP32=1: exact FP32 FMA instead of INT16 vpmaddwd
    bool cpu_verify = false;  // FLASH_CPU_VERIFY=1: opt-in runtime INT16 vs FP32 parity verifier (0 cost when 0)
    bool log_stats = false;   // FLASH_CPU_STATS=1: log summary on destroy
    bool pin_threads = true;  // FLASH_CPU_PIN=1: pin TP GPU + CPU lane threads 1:1 (OS/CUDA/bg threads stay unpinned)
    bool bar_touch = false;   // FLASH_CPU_BTOUCH=1: pre-touch own Phase-2 down_proj tiles while waiting at Phase-1 barrier
};

struct QfnCpuStats {
    std::atomic<uint64_t> layers_seen{0};
    std::atomic<uint64_t> layers_offloaded{0};
    std::atomic<uint64_t> jobs_offloaded{0};
    std::atomic<uint64_t> compute_ns{0};
};

// Runtime ISA check (portable x86-64; false on non-x86)
bool qfn_cpu_has_avx2();

// Portable 3-zone physical core topology entry & map (matches QEngine generalizations.md §2: Hy4 / Mistral5).
//   - os_cores:   unpinned reserved cores for OS / Python / HTTP / CUDA driver / watchdog / background I/O (E-cores first on Intel Hybrid)
//   - gpu_cores:  ngpu dedicated P-cores for TP GPU worker threads (compact_tp on 6-16C consumer CPUs)
//   - lane_cores: remaining physical P-cores striped across L3/CCD domains (stride-8 fallback on flattened VMs), capped at 32 (1P) / 48 (2P+)
struct CpuTopoEntry {
    int cpu = 0;
    int pkg = 0;
    int core = 0;
    int l3_grp = 0;
    bool is_atom = false;
};

struct QfnCpuTopology {
    int logical_cpus = 0;
    int physical_cores = 0;
    int p_cores = 0;
    int e_cores = 0;
    int l3_domains = 0;
    int sockets = 1;
    bool hybrid_intel = false;
    bool compact_tp = false;
    bool tp_lane_shared = false;  // true if any gpu_core shares logical or physical (pkg, core) with lane_cores
    int default_spin_us = 3000;   // 0 when tp_lane_shared (prevents lane spin starving TP drivers), else 3000 us
    std::vector<int> os_cores;    // unpinned reserved OS cores (never forced via /proc/self/task/)
    std::vector<int> gpu_cores;   // dedicated TP GPU worker cores (1:1 pinned)
    std::vector<int> lane_cores;  // exclusive AVX2 CPU cold-expert decode worker cores (1:1 pinned)
};
QfnCpuTopology qfn_cpu_build_core_map_from_topo(const std::vector<CpuTopoEntry>& topo, int ngpu, int req_lane_threads,
                                                int os_reserve = -1, bool allow_ecores = false, bool allow_smt = false);
QfnCpuTopology qfn_cpu_discover_topology(int ngpu, int requested_threads, int os_reserve = -1);
void qfn_cpu_pin_current_to(int cpu_id);
void qfn_cpu_pin_current_mask(const std::vector<int>& cpus);

// Standalone evaluation helper for unit/parity testing (evaluates a single repacked W8A16 expert group on CPU).
// mode: 0 = AVX2 INT16 vpmaddwd (default), 1 = AVX2 FP32 FMA, 2 = portable scalar FP32.
void qfn_cpu_eval_group_test(const uint8_t* group_base, const uint16_t* x_bf16, int m,
                             const uint8_t* rows, const float* weights, int nr,
                             float* y_out, int mode);

class QfnCpuLane {
public:
    // mb_host must be mapped pinned host memory (allocated via cudaHostAllocMapped | cudaHostAllocPortable),
    // owned by the caller or freed via free_fn on destruction.
    using FreeFn = void (*)(void*);

    QfnCpuLane(QfnCpuMailbox* mb_host, QfnCpuMailbox* mb_dev, FreeFn free_fn, const QfnCpuConfig& cfg);
    ~QfnCpuLane();

    QfnCpuLane(const QfnCpuLane&) = delete;
    QfnCpuLane& operator=(const QfnCpuLane&) = delete;

    QfnCpuMailbox* mailbox_dev() const { return mb_dev_; }
    QfnCpuMailbox* mailbox_host() const { return mb_host_; }
    const QfnCpuConfig& config() const { return cfg_; }
    const QfnCpuTopology& topology() const { return topo_; }
    int num_threads() const { return nthreads_; }
    bool using_avx2() const { return use_avx2_; }
    const QfnCpuStats& stats() const { return stats_; }
    void pin_gpu_rank(int rank) const;
    void print_stats() const;

private:
    void leader_loop();
    void worker_loop(int tid);
    void run_phase1(int tid);
    void run_phase2(int tid);
    void bar_touch_phase2(int tid, uint64_t seen);

    QfnCpuMailbox* mb_host_ = nullptr;
    QfnCpuMailbox* mb_dev_ = nullptr;
    FreeFn free_fn_ = nullptr;
    QfnCpuConfig cfg_;
    QfnCpuTopology topo_;
    int nthreads_ = 1;
    int eff_spin_us_ = 3000;
    bool use_avx2_ = false;
    bool yield_mode_ = false;

    std::atomic<bool> stop_{false};
    std::vector<std::thread> workers_;  // worker 0 = leader, workers 1..nthreads_-1 = helpers

    // Current active batch state (immutable while workers execute a phase)
    QfnCpuSlot* cur_slot_ = nullptr;
    int cur_m_ = 0;
    int cur_njobs_ = 0;
    const CpuGroupJob* flat_jobs_[kCpuLaneMaxJobsTot] = {};

    // Quantized / FP32 input scratch for current layer ([m][H]); x_q16_ stores duplicated pairs [lo, hi] (2*H int16)
    alignas(64) int16_t x_q16_[kCpuLaneMaxRows][kCpuLaneH * 2];
    alignas(64) float x_sc_[kCpuLaneMaxRows][kCpuLaneH / 128];
    alignas(64) float x_f32_[kCpuLaneMaxRows][kCpuLaneH];

    // Intermediate SwiGLU activations between Phase 1 (gate_up) and Phase 2 (down):
    // act_f32_[j * kCpuLaneMaxRows + r_idx][128] -> quantized into act_q16_ / act_sc_
    std::vector<float> act_f32_;
    std::vector<int16_t> act_q16_;
    std::vector<float> act_sc_;

    // Zero-contention cache-line-padded per-worker generation barriers for Phase 1 / Phase 2 fan-out
    struct alignas(64) WorkerDone {
        std::atomic<uint64_t> gen{0};
    };
    alignas(64) std::atomic<uint64_t> phase_gen_{0};
    alignas(64) std::atomic<int> phase_kind_{0};  // 1 = gate_up, 2 = down
    alignas(64) std::atomic<int> phase_sleepers_{0};
    std::unique_ptr<WorkerDone[]> worker_done_;

    QfnCpuStats stats_;
};

}  // namespace flash
