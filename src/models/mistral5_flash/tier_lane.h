// CPU lane: routed MXFP4 experts on AVX2 cores, straight from host RAM.
// Lossless 15-bit signed INT16 activations (vpmaddwd, ~3e-5 rel error = 100x tighter than GPU BF16)
// with M5_CPU_FP32=1 exact FP32 fallback and M5_CPU_VERIFY=1 live parity audit.
#pragma once
#include <atomic>
#include <cstdint>
#include <thread>
#include <vector>

namespace m5 {
constexpr int FL_STRIDE = 16;  // 64-byte cache-line stride per flag slot (eliminates CPU/GPU false sharing)

// Topology-aware CPU core partitioning (ported from QEngine Hy4):
// auto-detects SMT siblings, L3/CCD domains, multi-socket packages, and Intel Hybrid P+E cores.
struct CpuCoreMap {
    std::vector<int> os_cpus;
    std::vector<int> tp_cpus;
    std::vector<int> lane_cpus;
    int admit_cpu = -1;         // dedicated core for background cache admission planner (off lane & TP)
    int phys_cores = 0;         // distinct physical cores in sched_getaffinity
    int l3_domains = 0;         // distinct L3/CCD/socket domains (>0 from sysfs, 0 = flat/VM fallback)
    int sockets = 1;            // distinct physical packages
    bool hybrid_intel = false;  // true when Intel P-core (cpu_core) + E-core (cpu_atom) topology detected
    int p_cores = 0;
    int e_cores = 0;
    bool compact_tp = false;     // true when TP rank threads share P-core SMT siblings / OS cores
    bool tp_lane_shared = false; // true when any TP rank thread shares a physical or logical core with lane_cpus
    int default_spin_us = 3000;  // 0 when tp_lane_shared (prevents lane spin starving TP drivers), else 3000 us
};

struct CpuTopoEntry {
    int cpu = 0;
    int pkg = 0;
    int core = 0;
    int l3_grp = 0;
    bool is_atom = false;
};

bool cpu_has_avx2_fma_f16c();
bool cpu_use_avx2();  // honors M5_CPU_ISA=auto|avx2|scalar + runtime CPUID guard
const char* cpu_isa_name();
// Synthetic MXFP4 slice parity test (INT16 vpmaddwd AVX2 vs FP32 AVX2 vs scalar, incl. UE8M0 edge codes)
bool m5_cpu_slice_ref_test(double* out_i16_rel = nullptr, double* out_f32_rel = nullptr);
// Synthetic W2_COL zero-skipping parity test (W2_COL vs row-major W2 across M=1..8, sparse & dense, AVX2/FP32/scalar)
bool m5_cpu_w2col_ref_test(double* out_i16_rel = nullptr, double* out_f32_rel = nullptr, double* out_sc_rel = nullptr);
CpuCoreMap build_cpu_core_map_from_topo(const std::vector<CpuTopoEntry>& topo, int ngpu, int req_lane_threads,
                                        int os_reserve = -1, bool allow_ecores = false, bool allow_smt = false);
CpuCoreMap build_cpu_core_map(int ngpu, int req_lane_threads, int os_reserve = -1);
bool pin_current_thread(int cpu_id);
bool pin_current_thread_set(const std::vector<int>& cpus);

struct CpuJob {  // lives in mapped pinned host memory; written by the GPU (rank 0)
    volatile unsigned seq;   // latent all-reduce sequence this job feeds (also the ready flag)
    volatile int layer;      // MoE index (0..nmoe-1)
    volatile int T;
    volatile int mode;  // 0: skip VRAM-resident experts, 1: skip all (GPU prefill)
};
struct CpuLane {
    int nth = 0;
    int nmoe = 0;
    std::vector<uint8_t*> layers;       // [nmoe] -> NE * EXPB bytes ([r][w1q|w1s|w2q|w2s])
    const uint8_t* resident = nullptr;  // [nmoe * NE] 1 = expert computed on GPU (skip here); null = all on CPU
    // mapped buffers
    CpuJob* job = nullptr;
    const int* ids = nullptr;
    const int8_t* pflags = nullptr;  // [T*TOPK] per-pair owner from the GPU (0 = CPU lane); null = use 'resident'
    const float* wts = nullptr;
    const float* xlat = nullptr;
    float* hb = nullptr;      // all-reduce host buffer base
    unsigned* fl = nullptr;   // all-reduce flags (64-byte strided by FL_STRIDE)
    int R = 1;
    std::vector<int> eh0, ehr;          // per-rank expert hidden geometry (supports heterogeneous M5_TP_GROUPS & TP=1..12)
    size_t maxn = 0;
    int max_rows = 0;
    std::vector<int> cores;
    int spin_us = 3000;                 // idle spin before sleep/yield (0 when tp_lane_shared; M5_CPU_SPIN_US overrides)
    bool shared_cores = false;          // true when TP driver threads share physical/logical cores with lane threads
    // runtime
    std::vector<std::thread> th;
    std::atomic<bool> quit{false};
    std::atomic<int> active{0};  // threads that compute (0 = all); the rest only join the barriers
    std::atomic<int> use_fp32{0};    // M5_CPU_FP32=1: force FP32 AVX2 kernel
    std::atomic<int> use_avx2{1};    // 1: AVX2+FMA+F16C, 0: pure scalar fallback (pre-AVX2 or M5_CPU_ISA=scalar)
    std::atomic<int> verify{0};      // M5_CPU_VERIFY=1: compare INT16 vs FP32 on every job
    std::atomic<int> cpu_skip{0};    // M5_CPU_SKIP=1: timing experiment (skip CPU experts)
    bool w2_col = false;             // M5_W2_COL=1: column-major W2 tiles with lossless CReLU^2 zero-skipping
    std::atomic<unsigned long long> jobs_done{0}, experts_done{0}, ns_busy{0}, pairs_cpu{0}, pairs_all{0};
    std::atomic<unsigned long long> drafter_misses{0}, drafter_total{0};
    std::atomic<unsigned long long> verify_alerts{0};
    double verify_worst_rel = 0.0;
    float* counts = nullptr;       // [nmoe * NE] fast EMA routing counts
    float* counts_slow = nullptr;  // [nmoe * NE] slow EMA routing counts (DualEMA)
    int* ver_ids = nullptr;        // [nmoe * VMAX * TOPK] last verify forward routed IDs (deferred until accept())
    int* ver_T = nullptr;          // [nmoe] row count recorded in ver_ids
    std::atomic<int> deferred_ver{1};  // 1: defer verify-row counts until accept() so rejected draft rows never pollute EMA
    // Prefill full-duplex host-DMA all-reduce job (reuses the idle AVX2 lane threads at L3 cache bandwidth!)
    struct PfRedJob {
        void* const* in = nullptr;
        void* out = nullptr;
        const float* add_f32 = nullptr;  // optional FP32 CPU partial added into the host sum (0 extra PCIe bytes!)
        int R = 1;
        size_t n = 0;
        bool bf16 = true;
    };
    PfRedJob pf_job;
    std::atomic<unsigned> pf_seq{0}, pf_done{0};
    void reduce_pf(void* const* in, void* out, int R, size_t n, bool bf16, const float* add_f32 = nullptr);

    // Prefill host-side top-ITOPK merge across R ranks' candidate lists (6x less H2D PCIe, 0 GPU topk_merge_all!)
    struct PfMergeJob {
        void* const* in = nullptr;  // R pinned pointers, each [tc][2*ITOPK] (u32 keys, i32 global pos)
        int* sel_out = nullptr;     // [tc][ITOPK] winning global positions
        int* nsel_out = nullptr;    // [tc] count of valid winners per row
        int tc = 0, R = 1, det = 0;
    };
    PfMergeJob pfm_job;
    std::atomic<unsigned> pfm_seq{0}, pfm_done{0};
    void merge_pf(void* const* in, int* sel_out, int* nsel_out, int tc, int R, int det = 0);

    // Hybrid CPU+GPU tail-expert prefill job (L2/L3-blocked lossless 15-bit INT16 vpmaddwd on idle CPU cores in parallel with GPU PCIe!)
    struct PfMoeJob {
        int layer = 0, T = 0;
        const uint16_t* xlat_bf = nullptr;  // [T][LAT] BF16 latent inputs
        float* lat_out = nullptr;           // [T][LAT] FP32 output (zeroed and accumulated in parallel)
        std::vector<int> exps;              // cold tail experts assigned to CPU
        std::vector<int> off;               // [NE + 1] offsets into rows/rw
        const int* rows = nullptr;          // [T * TOPK] token row indices
        const float* rw = nullptr;          // [T * TOPK] routing weights
    };
    PfMoeJob pm_job;
    std::atomic<unsigned> pm_seq{0}, pm_done{0};
    std::atomic<unsigned long long> pf_cpu_experts{0}, pf_cpu_ns{0}, last_pf_cpu_ns{0};
    void start_pf_moe(int layer, int T, const uint16_t* xlat_bf, float* lat_out,
                      std::vector<int>&& exps, const std::vector<int>& off, const int* rows, const float* rw);
    void wait_pf_moe();
    void start();
    void stop();
    ~CpuLane() { stop(); }
};
}  // namespace m5
