#pragma once
// N-GPU Tensor Parallel collectives and persistent worker pool for Hy4-flash.
// Supports 1..HY4_MAX_GPUS GPUs, both P2P (direct GPU peer writes) and No-P2P (pinned mapped host RAM).
// All AllReduces sum in deterministic rank order (0 .. ngpu-1) for bit-identical outputs across every card.
#include "engine_plan.h"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace hy4 {

constexpr int AR_SLOTS = 8;        // ring slots for GPU-side decode collectives (power of 2)
constexpr int AR_HBLK  = 8;        // max blocks for host-RAM decode collective (n=1 uses 3 blocks = 1 float4/thread)
constexpr int AR_PBLK  = 16;       // blocks for P2P bulk prefill collective
constexpr int AR_BULK_ROWS = 512;  // P2P prefill collective slice height (keeps P2P VRAM staging small)

// Reusable sense-reversing spin barrier across `n` threads (ranks 0..n-1).
struct TpBarrier {
    int n = 1;
    std::atomic<int> arrived{0};
    std::atomic<uint64_t> gen{0};
    uint64_t sense[HY4_MAX_GPUS] = {};

    void init(int ngpu);
    void wait(int rank);
};

// Sleeping CV barrier across `n` threads for slow phases (e.g. startup disk load -> 0% wasted CPU spin).
struct SleepBarrier {
    int n = 1;
    int arrived = 0;
    uint64_t gen = 0;
    std::mutex mu;
    std::condition_variable cv;

    void init(int ngpu) { n = ngpu; arrived = 0; gen = 0; }
    void wait() {
        if (n <= 1) return;
        std::unique_lock<std::mutex> lk(mu);
        const uint64_t my_gen = gen;
        if (++arrived == n) {
            arrived = 0;
            gen++;
            cv.notify_all();
        } else {
            cv.wait(lk, [&] { return gen != my_gen; });
        }
    }
};

// Persistent (ngpu - 1) worker thread pool: rank 0 executes on the caller thread, ranks 1..ngpu-1
// run on pinned per-device worker threads with adaptive spin-then-sleep (0% idle CPU).
struct TpPool {
    int ngpu = 1;
    int devs[HY4_MAX_GPUS] = {};
    int spin_us = 5000;
    std::vector<std::thread> workers;
    std::mutex mu;
    std::condition_variable cv_go, cv_done;
    std::atomic<uint64_t> job_gen{0};
    std::atomic<int> done_cnt{0};
    std::atomic<int> sleeping_cnt{0};
    std::atomic<bool> quit{false};
    const std::function<void(int)>* cur_fn = nullptr;

    void init(const Hy4Plan& plan);
    void pin_workers(const std::vector<int>& tp_cpus);
    void run(const std::function<void(int)>& fn);
    void destroy();
    ~TpPool() { destroy(); }
};

// Multi-GPU collective communication state for Hy4 TP.
struct Hy4Comm {
    int ngpu = 1;
    bool p2p = false;
    int devs[HY4_MAX_GPUS] = {};
    int sum_threads = 1;      // CPU threads used for No-P2P bulk prefill rank-order FP32 sum
    int dec_max_n4 = 0;       // max float4/int4 count for GPU-side decode collectives
    int p2p_bulk_n4 = 0;      // max float4 count per slice for P2P bulk prefill AllReduce

    // Decode-size host-RAM collective buffers (also used for No-P2P bcast_i32)
    float4* h_dec_buf = nullptr;                // pinned mapped [AR_SLOTS][ngpu][dec_max_n4]
    float4* d_dec_buf[HY4_MAX_GPUS] = {};       // per-device mapped pointers
    uint32_t* h_dec_flag = nullptr;             // pinned mapped [AR_SLOTS][ngpu][AR_HBLK]
    uint32_t* d_dec_flag[HY4_MAX_GPUS] = {};    // per-device mapped pointers

    // P2P-only GPU receive buffers (decode LL12 + prefill bulk)
    int p2p_ll_words = 0;
    uint4* d_ll_rbuf[HY4_MAX_GPUS] = {};        // per-GPU [AR_SLOTS][ngpu][p2p_ll_words]
    float4* d_pbulk_rbuf[HY4_MAX_GPUS] = {};    // per-GPU [2][ngpu][p2p_bulk_n4]
    uint32_t* d_pbulk_flag[HY4_MAX_GPUS] = {};  // per-GPU [2][ngpu][AR_PBLK]

    // Prefill bulk No-P2P pinned host buffers: [ngpu][chunk * D] inputs + [chunk * D] output (zero trailing sync)
    size_t bulk_slice_floats = 0;
    float* h_bulk[HY4_MAX_GPUS] = {};
    float* h_bulk_out = nullptr;
    TpBarrier bar;
    SleepBarrier load_bar;
    // Dedicated small CPU thread pool for No-P2P bulk FP32 reduction (avoids spawning threads per layer)
    struct SumPool;
    SumPool* sump = nullptr;

    // Monotonic per-rank collective tag (always equal across ranks since collectives run in lockstep)
    uint32_t tag_seq[HY4_MAX_GPUS] = {};
    uint32_t pbulk_seq[HY4_MAX_GPUS] = {};

    // CUDA Graph-safe collective tag passing (per-rank device tag base + 256-slot pinned host ring)
    static constexpr int GTAG_RING = 256;
    uint32_t* h_gtag[HY4_MAX_GPUS] = {};
    uint32_t* d_gtag[HY4_MAX_GPUS] = {};
    uint32_t gtag_idx[HY4_MAX_GPUS] = {};
    bool gcap[HY4_MAX_GPUS] = {};
    uint32_t gcap_off[HY4_MAX_GPUS] = {};

    void graph_capture_begin(int rank);
    int graph_capture_end(int rank);
    void graph_replay_prepare(int rank, int n_ar, cudaStream_t st);

    void init(const Hy4Plan& plan, int max_chunk_rows, int cpu_threads);
    void destroy();

    // FP32 AllReduce: sum[0..n_elems-1] = sum_{g=0}^{ngpu-1} part_g[0..n_elems-1].
    // Supports part == sum (in-place). n_elems must be a multiple of 4.
    // Must be called concurrently by all ranks 0..ngpu-1 (from inside TpPool::run).
    void allreduce_f32(int rank, const float* part, float* sum, int n_elems, cudaStream_t st);

    // Int32 Broadcast from `root` to all ranks: dst[0..n_elems-1] = src_root[0..n_elems-1].
    // n_elems must be a multiple of 4. Called concurrently by all ranks 0..ngpu-1.
    void bcast_i32(int rank, int root, const int* src, int* dst, int n_elems, cudaStream_t st);

    // Int32 AllGather of disjoint per-rank slices in-place in `buf`:
    // rank r owns buf[off_elems[r] .. off_elems[r] + cnt_elems[r]) and receives all other ranks' slices.
    // Reuses h_bulk[rank] pinned staging (0 extra RAM/VRAM). Called concurrently by all ranks 0..ngpu-1.
    void allgather_i32_slices(int rank, int* buf, const int* off_elems, const int* cnt_elems, cudaStream_t st);
};

}  // namespace hy4
