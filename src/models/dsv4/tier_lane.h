#pragma once
// DSV4 CPU expert lane: the cold routed experts of a decode step (rows R <= 8) on the host cores.
// [dsv4-rel3-isa] three builds of the kernels (tier_lane_isa.cpp): AVX-512BW only with DSV4_CPU_ISA=skx, AVX-512 (the Zen 4 set: VNNI, VBMI,
// BITALG, BF16) and AVX2 (x86-64-v3: AVX2, FMA, F16C), picked at start from cpuid (cpu_isa()); DSV4_CPU_ISA=avx2
// forces the AVX2 kernels. The AVX2 kernels keep the AVX-512 kernels' per-lane integer sums, float operations and
// reduction order, so both give the same bits. The rest of this unit (tier_lane.cpp) is plain x86-64.
// Formats per expert: native FP4 e2m1 + e8m0 g32 (kernel of gate (a'), checkpoint bytes), cb3g128 / cb2g128
// (codebook through vpermb, fp16 scale per 128). Activations: FP8-rounded fp32 from the GPU, int8 per row here.
#include <atomic>
#include <functional>
#include <memory>
#include <cstdint>
#include <thread>
#include <string>
#include <vector>

#include "engine.h"

namespace dsv4 {

// [dsv4-rel3-isa] 1 = Zen 4 AVX-512 (every extension of -march=znver4 and OS zmm state, unchanged),
// 2 = AVX-512BW (Skylake-SP / Cascade Lake / Cooper Lake, opt-in via DSV4_CPU_ISA=skx),
// 0 = AVX2 (x86-64-v3), -1 = neither (the lane cannot run).
// DSV4_CPU_ISA unset/auto/avx512 keeps the default (1 on Zen 4, else 0). Read once.
// Tier numbers are opaque IDs, not a capability order: use cpu_isa_supported() / cpu_isa_has_sparse().
int cpu_isa_select(const char* env, bool has_v3, bool has_skx, bool has_z4, bool* unknown_env = nullptr);
bool cpu_isa_supported(int isa);
inline bool cpu_isa_has_sparse(int isa) { return isa == 1; }
int cpu_isa();
const char* cpu_isa_name(int isa);

struct CpuJob {
    const uint8_t* base;   // expert bytes (engine.h expert_views layout)
    uint8_t fmt;           // XFmt
    int row;               // step row
    float w;               // routing weight
    // [dsv4-rel-ram]: an expert with no host copy: its three GGUF matrices in place (the file's page cache, ggml block
    // layout); base = nat[0] then (unique per expert: the grouping and prefetch key)
    const uint8_t* nat[3] = {nullptr, nullptr, nullptr};
    // [d14-200-s1t7-wire] DSV4_SPARSE (opt-in; nullptr = the dense path, today's bytes and results): the expert's w2
    // stored neuron-major (w2T [INTER][D], engine layout: codes, then the fp16 d per block; matrix format f2t) for the
    // lane's column-form down over the S1-selected neurons (tier_lane_colform.h k_cf_down_i8). s1n = its INTER neuron norms,
    // t2 the S1 threshold (keep neuron i when |h_i| x s1n_i >= t2, h after the FP8 rounding, routing weight included),
    // t3 the T7 threshold (keep w3 row i when |silu(min(g_i, CLAMP))| >= t3; t3 < 0 = no T7, w3 dense). Same for every
    // job of one expert (the grouping key stays base)
    const uint8_t* w2t = nullptr;
    const float* s1n = nullptr;
    float t2 = 0.f, t3 = -1.f;
    uint8_t f2t = 0;
};

class CpuLane {
public:
    // nthreads workers pinned to cpus first_cpu .. (the caller's thread takes part as worker 0)
    void start(int nthreads, int first_cpu);
    void stop();
    // codebooks (dsv4_quant.py values) for cb3 / cb2: snapped to the int8 grid here
    void set_codebooks(const float* cb3, const float* cb2);
    // y [R][5120] = sum over jobs (job order) of w * expert(xq[row]); xq FP8-rounded
    void run(int R, const float* xq, int nj, const CpuJob* jobs, float* y);
    // R20 [dsv4-r20-xh16]: the next run's xq is bf16 (the FP8-rounded values exactly), [R][5120] uint16
    void set_x16(bool on) { x16_ = on; }
    // prefetch (decode, while the GPU computes the layer's routing): every thread loads the slices of these experts
    // that it computes in run() (same per-expert row split), so they sit in its core's L2 / its CCD's L3; stops
    // early once *stop == stopval (checked every 8 KB). The calling thread (worker 0) does its own share before
    // returning; the next run() waits for nothing (stale workers only read).
    void prefetch(int n, const CpuJob* xs, const volatile int* stop, int stopval);
    void clear_pf() { pf_bases_.clear(); }   // decode thread: a layer without a run (review r11 L5)
    long pf_lines = 0;        // statistics: 64 B lines touched by worker 0 (last prefetch)
    int threads() const { return nt_; }
    double last_ms[5] = {};   // phase times of the last run (worker 0)
    // R24 [dsv4-r24-laneprof]: DSV4_LANEPROF=1: per worker, its own compute ms per phase (before each barrier) and
    // its barrier wait, summed over runs; report = one line (and reset). Timing only, no effect on results
    std::string prof_report(bool reset);
    void set_steal(bool on) { steal_ = on; }   // R24 (tests): between runs only; the default comes from DSV4_LANESTEAL at start()
    std::atomic<long> stolen1{0}, stolen3{0};   // R24 [dsv4-r24-steal]: units taken from other threads' ranges
    // [dsv4-rel3-isa] kernels of this lane (cpu_isa() at start); set_isa between runs only (tests)
    int isa() const { return isa_; }
    void set_isa(int v) { isa_ = cpu_isa_supported(v) ? v : 0; }
    // [d14-200-s1t7-wire] sparse jobs (CpuJob::w2t) run only in the AVX-512 kernels (tier_lane_colform.h); the AVX2 build
    // takes their dense path. Statistics: bytes of the expert matrices the last run did not read (skipped w3 rows and
    // w2T neurons, per distinct expert: the lane GB / pass stat subtracts it), cumulative counts of sparse groups and of
    // the w3 rows / w2T neurons they read (group unions)
    double last_saved = 0;
    std::atomic<long long> sp_groups{0}, sp_w3{0}, sp_w2{0};
    // tests: job j of the last run: gate / up outputs [2][INTER], h [INTER] (dense: the GLU output; sparse: after the T7
    // zeroing and the FP8 rounding), and for sparse jobs the T7 / S1 masks (INTER bits, 64 per word; T7 all ones when
    // the job has no T7)
    const float* gate_out(int j) const { return &gu_[(size_t)j * 2 * INTER]; }
    const float* h_out(int j) const { return &hs_[(size_t)j * INTER]; }
    const uint64_t* sp_mask3(int j) const { return &sm3_[(size_t)j * (INTER / 64)]; }
    const uint64_t* sp_mask2(int j) const { return &sm2_[(size_t)j * (INTER / 64)]; }

private:
    void worker(int id);
    void work(int id, uint64_t g) { isa_ == 1 ? work_avx512(id, g) : isa_ == 2 ? work_skx(id, g) : work_avx2(id, g); }
    void work_avx512(int id, uint64_t g);   // tier_lane_isa.cpp, one per build
    void work_skx(int id, uint64_t g);
    void work_avx2(int id, uint64_t g);
    int isa_ = 0;
public:
    struct alignas(64) Steal { std::atomic<uint64_t> fb{0}; };   // R24 [dsv4-r24-steal]: (front << 32) | back
private:
    bool steal_ = false;
    std::unique_ptr<Steal[]> st1_, st3_;
    struct alignas(64) Prof { double ph[5] = {}; double wait = 0; long n = 0; };
    std::vector<Prof> prof_;
    int nt_ = 0;
    std::vector<std::thread> th_;
    std::atomic<uint64_t> gen_{0}, bar_{0};   // 64-bit: no wrap (review L9)
    // [glm-idle] idle workers block on gen_ (futex) after their spin, counted here; every gen_ change goes through
    // bump_gen(), which wakes them. seq_cst on both sides (store-load), so no wake-up is lost
    std::atomic<int> sleepers_{0};
    void bump_gen(uint64_t g) {
        gen_.store(g, std::memory_order_seq_cst);
        if (sleepers_.load(std::memory_order_seq_cst) > 0) gen_.notify_all();
    }
    std::atomic<bool> quit_{false};
    // per generation (ring): 0 = run, 1 = prefetch; barrier base of a run
    uint8_t mode_[16] = {};
    uint64_t barbase_[16] = {};
    uint64_t runs_ = 0;
    // prefetch parameters (2-slot ring by generation parity)
    struct Pf { int n = 0; CpuJob xs[2 * MAXR * TOPK]; const volatile int* stop = nullptr; int stopval = 0; } pf_[2];
    void prefetch_work(int id, uint64_t g) { isa_ == 1 ? prefetch_work_avx512(id, g) : isa_ == 2 ? prefetch_work_skx(id, g) : prefetch_work_avx2(id, g); }
    void prefetch_work_avx512(int id, uint64_t g);
    void prefetch_work_skx(int id, uint64_t g);
    void prefetch_work_avx2(int id, uint64_t g);
    // job state
    int R_ = 0, nj_ = 0;
    const float* xq_ = nullptr;
    bool x16_ = false;
    const CpuJob* jobs_ = nullptr;
    // jobs grouped by expert (review r4 M7): rows of a pass that share an expert read its 16-row block from DRAM
    // once (the later jobs find it in L1 / L2); each job still runs the one-row kernel, so results are unchanged
    std::vector<int> gj_, gs_;
    // R11: experts prefetched since the last run (prefetch order): run() computes their groups first, so the lines
    // still sit in L3 when used (streaming the other experts from DRAM first evicted them); results unchanged
    // (per-job outputs, combined in job order)
    std::vector<const uint8_t*> pf_bases_;
    std::vector<int> gj2_, gs2_;
    float* y_ = nullptr;
    // buffers
    std::vector<int8_t> aq4_, aq_, hq_;
    std::vector<float> as32_, as128_, ascl_, gu_, hs_, hscl_, yj_;
    std::vector<float> hc_;               // [d14-200-s1t7-wire] per sparse job: h of its S1 neurons, 0 elsewhere
    std::vector<uint64_t> sm2_, sm3_;     // per sparse job: S1 / T7 masks (INTER bits)
    std::atomic<long long> saved_{0};     // bytes not read in this run (all threads; worker 0 moves it to last_saved)
    alignas(64) uint8_t lut3_[64] = {}, lut2_[64] = {};
    float eff3_ = 1.f, eff2_ = 1.f;
};

// [dsv4-pf2-cpu] prefill routed experts of few rows (<= 8) on the CPU from their host copies (tier_lane_pfcpu.h): the
// GPU's exact bf16 weights, FP8-rounded bf16 x, fp32 dots (order differs from the GPU), GLU + q_fp8 as the GPU.
// Persistent pinned workers; a run takes jobs in order (one worker per job), done(j) turns true when job j's rows
// are written.
class PfCpu {
public:
    struct Job {
        const uint8_t* base;   // expert bytes (engine layout)
        uint8_t fmt;           // XFmt (GGUF i-quant expert)
        int m;                 // rows (<= 8)
        const int* rows;       // token rows of xq
        const float* wt;       // routing weights
        float* y;              // [m][D] out
    };
    static bool fmt_ok(int f);
    void start(const std::vector<int>& cpus);
    void stop();
    bool started() const { return !th_.empty(); }
    int threads() const { return (int)th_.size(); }
    // xq [n][D] bf16 (host); prep() runs once on the first worker that starts (waits for xq / the output buffer),
    // the others wait for it
    // [dsv4-pf8-xqh] xe != nullptr: xq holds the packed rows instead (E4M3 codes [n][D] bytes, then xe [n][D / 32] the
    // power-of-2 block exponents), rebuilt to the same bf16 values in the gather
    void run(const uint16_t* xq, int nj, const Job* jobs, std::function<void()> prep, const int8_t* xe = nullptr);
    bool done(int j) const { return dn_[j].load(std::memory_order_acquire) != 0; }
    void wait_all();   // the run's jobs finished (worker loop exit)
    double busy_ms = 0;   // statistics: summed job ms over the workers (last runs)
    int isa() const { return isa_; }
    void set_isa(int v);   // [dsv4-rel3-isa] between runs only (tests)
private:
    int isa_ = 0;
    void worker(int id);
    std::vector<std::thread> th_;
    std::atomic<uint64_t> gen_{0};
    std::atomic<bool> quit_{false};
    std::atomic<int> next_{0}, fin_{0}, prep_st_{0};
    std::unique_ptr<std::atomic<uint8_t>[]> dn_;
    int cap_ = 0, nj_ = 0;
    const Job* jobs_ = nullptr;
    const uint16_t* xq_ = nullptr;
    const int8_t* xe_ = nullptr;   // [dsv4-pf8-xqh]
    std::function<void()> prep_;
    std::atomic<long> busy_ns_{0};
};

// [dsv4-rel3-isa] one prefill job (row gather + the expert) in each kernel build (tier_lane_isa.cpp); scratch xg [8][D],
// h13 [8][2 INTER] floats, hq [8][INTER]
namespace cpu_avx512 {
void pf_job(const PfCpu::Job& J, const uint16_t* xq, const int8_t* xe, uint16_t* xg, float* h13, uint16_t* hq);
void pf_init();
}
namespace cpu_skx {
void pf_job(const PfCpu::Job& J, const uint16_t* xq, const int8_t* xe, uint16_t* xg, float* h13, uint16_t* hq);
void pf_init();
}
namespace cpu_avx2 {
void pf_job(const PfCpu::Job& J, const uint16_t* xq, const int8_t* xe, uint16_t* xg, float* h13, uint16_t* hq);
void pf_init();
}

}  // namespace dsv4
