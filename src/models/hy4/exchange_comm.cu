#include "exchange_comm.cuh"

#include <immintrin.h>
#include <pthread.h>
#include <sched.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace hy4 {

// ---------------------------------------------------------------- TpBarrier

void TpBarrier::init(int ngpu) {
    n = ngpu;
    arrived.store(0, std::memory_order_relaxed);
    gen.store(0, std::memory_order_relaxed);
    for (int i = 0; i < HY4_MAX_GPUS; i++) sense[i] = 0;
}

void TpBarrier::wait(int rank) {
    if (n <= 1) return;
    const uint64_t next = ++sense[rank];
    if (arrived.fetch_add(1, std::memory_order_acq_rel) + 1 == n) {
        arrived.store(0, std::memory_order_relaxed);
        gen.store(next, std::memory_order_release);
    } else {
        int sp = 0;
        while (gen.load(std::memory_order_acquire) < next) {
            if (sp < 4096) {
                _mm_pause();
                sp++;
            } else {
                std::this_thread::yield();
            }
        }
    }
}

// ---------------------------------------------------------------- TpPool

void TpPool::init(const Hy4Plan& plan) {
    destroy();
    ngpu = plan.ngpu;
    for (int i = 0; i < ngpu; i++) devs[i] = plan.r[i].dev;
    if (const char* s = getenv("HY4_TP_SPIN_US"); s && *s) spin_us = std::max(0, atoi(s));
    quit.store(false, std::memory_order_relaxed);
    job_gen.store(0, std::memory_order_relaxed);
    done_cnt.store(0, std::memory_order_relaxed);
    sleeping_cnt.store(0, std::memory_order_relaxed);

    workers.reserve(std::max(0, ngpu - 1));
    for (int r = 1; r < ngpu; r++) {
        workers.emplace_back([this, r] {
            DCK(cudaSetDevice(devs[r]));
            uint64_t seen = 0;
            using clk = std::chrono::steady_clock;
            for (;;) {
                uint64_t g = job_gen.load(std::memory_order_acquire);
                if (g == seen) {
                    const auto t0 = clk::now();
                    while ((g = job_gen.load(std::memory_order_acquire)) == seen &&
                           !quit.load(std::memory_order_acquire)) {
                        for (int k = 0; k < 64; k++) _mm_pause();
                        if (spin_us == 0 ||
                            std::chrono::duration_cast<std::chrono::microseconds>(clk::now() - t0).count() >= spin_us) {
                            std::unique_lock<std::mutex> lk(mu);
                            sleeping_cnt.fetch_add(1, std::memory_order_seq_cst);
                            cv_go.wait(lk, [&] {
                                g = job_gen.load(std::memory_order_acquire);
                                return quit.load(std::memory_order_acquire) || g != seen;
                            });
                            sleeping_cnt.fetch_sub(1, std::memory_order_seq_cst);
                            break;
                        }
                    }
                }
                if (quit.load(std::memory_order_acquire)) return;
                seen = g;
                (*cur_fn)(r);
                if (done_cnt.fetch_add(1, std::memory_order_acq_rel) + 1 == ngpu - 1) {
                    // Wake caller if it fell back to waiting (rare during hot spin)
                    std::lock_guard<std::mutex> lk(mu);
                    cv_done.notify_one();
                }
            }
        });
    }
}

void TpPool::pin_workers(const std::vector<int>& tp_cpus) {
    if (ngpu <= 1 || tp_cpus.empty()) return;
    run([&](int r) {
        if (r > 0 && r < (int)tp_cpus.size() && tp_cpus[r] >= 0 && tp_cpus[r] < CPU_SETSIZE) {
            cpu_set_t cs;
            CPU_ZERO(&cs);
            CPU_SET(tp_cpus[r], &cs);
            (void)pthread_setaffinity_np(pthread_self(), sizeof(cs), &cs);
        }
    });
}

void TpPool::run(const std::function<void(int)>& fn) {
    if (ngpu <= 1) {
        DCK(cudaSetDevice(devs[0]));
        fn(0);
        return;
    }
    cur_fn = &fn;
    done_cnt.store(0, std::memory_order_relaxed);
    job_gen.fetch_add(1, std::memory_order_seq_cst);
    if (sleeping_cnt.load(std::memory_order_seq_cst) > 0) {
        std::lock_guard<std::mutex> lk(mu);
        cv_go.notify_all();
    }
    DCK(cudaSetDevice(devs[0]));
    fn(0);
    int sp = 0;
    while (done_cnt.load(std::memory_order_acquire) < ngpu - 1) {
        if (sp < 4096) {
            _mm_pause();
            sp++;
        } else {
            std::unique_lock<std::mutex> lk(mu);
            cv_done.wait_for(lk, std::chrono::microseconds(200),
                             [&] { return done_cnt.load(std::memory_order_acquire) >= ngpu - 1; });
        }
    }
}

void TpPool::destroy() {
    if (workers.empty()) return;
    {
        std::lock_guard<std::mutex> lk(mu);
        quit.store(true, std::memory_order_release);
    }
    cv_go.notify_all();
    for (auto& t : workers)
        if (t.joinable()) t.join();
    workers.clear();
}

// ---------------------------------------------------------------- CPU SumPool (No-P2P bulk prefill)

struct Hy4Comm::SumPool {
    int nthreads = 1;
    std::vector<std::thread> th;
    std::mutex mu;
    std::condition_variable cv_go, cv_done;
    std::atomic<uint64_t> gen{0};
    std::atomic<int> done{0};
    std::atomic<int> sleeping_cnt{0};
    std::atomic<bool> quit{false};
    float* const* bufs = nullptr;
    float* out = nullptr;
    int ngpu = 1;
    size_t total = 0;

    void init(int nt) {
        nthreads = std::max(1, nt);
        if (nthreads <= 1) return;
        th.reserve(nthreads - 1);
        for (int w = 1; w < nthreads; w++) {
            th.emplace_back([this, w] {
                uint64_t seen = 0;
                using clk = std::chrono::steady_clock;
                for (;;) {
                    uint64_t g = gen.load(std::memory_order_acquire);
                    if (g == seen) {
                        const auto t0 = clk::now();
                        while ((g = gen.load(std::memory_order_acquire)) == seen &&
                               !quit.load(std::memory_order_acquire)) {
                            for (int k = 0; k < 64; k++) _mm_pause();
                            if (std::chrono::duration_cast<std::chrono::microseconds>(clk::now() - t0).count() >= 2000) {
                                std::unique_lock<std::mutex> lk(mu);
                                sleeping_cnt.fetch_add(1, std::memory_order_seq_cst);
                                cv_go.wait(lk, [&] {
                                    g = gen.load(std::memory_order_acquire);
                                    return quit.load(std::memory_order_acquire) || g != seen;
                                });
                                sleeping_cnt.fetch_sub(1, std::memory_order_seq_cst);
                                break;
                            }
                        }
                    }
                    if (quit.load(std::memory_order_acquire)) return;
                    seen = g;
                    run_slice(w);
                    if (done.fetch_add(1, std::memory_order_acq_rel) + 1 == nthreads - 1) {
                        std::lock_guard<std::mutex> dlk(mu);
                        cv_done.notify_one();
                    }
                }
            });
        }
    }

    void run_slice(int w) const {
        const size_t i0 = total * (size_t)w / (size_t)nthreads;
        const size_t i1 = total * (size_t)(w + 1) / (size_t)nthreads;
        float* __restrict__ dst = out;
        const float* __restrict__ s0 = bufs[0];
        if (ngpu == 2) {
            const float* __restrict__ s1 = bufs[1];
            for (size_t i = i0; i < i1; i++) dst[i] = s0[i] + s1[i];
        } else if (ngpu == 3) {
            const float* __restrict__ s1 = bufs[1];
            const float* __restrict__ s2 = bufs[2];
            for (size_t i = i0; i < i1; i++) dst[i] = (s0[i] + s1[i]) + s2[i];
        } else if (ngpu == 4) {
            const float* __restrict__ s1 = bufs[1];
            const float* __restrict__ s2 = bufs[2];
            const float* __restrict__ s3 = bufs[3];
            for (size_t i = i0; i < i1; i++) dst[i] = ((s0[i] + s1[i]) + s2[i]) + s3[i];
        } else {
            for (size_t i = i0; i < i1; i++) {
                float acc = s0[i];
                for (int g = 1; g < ngpu; g++) acc += bufs[g][i];
                dst[i] = acc;
            }
        }
    }

    void sum(float* const* b, float* dst, int ng, size_t n) {
        bufs = b;
        out = dst;
        ngpu = ng;
        total = n;
        if (nthreads <= 1 || n < 65536) {
            const int saved = nthreads;
            nthreads = 1;
            run_slice(0);
            nthreads = saved;
            return;
        }
        done.store(0, std::memory_order_relaxed);
        gen.fetch_add(1, std::memory_order_seq_cst);
        if (sleeping_cnt.load(std::memory_order_seq_cst) > 0) {
            std::lock_guard<std::mutex> lk(mu);
            cv_go.notify_all();
        }
        run_slice(0);
        int sp = 0;
        while (done.load(std::memory_order_acquire) < nthreads - 1) {
            if (sp < 4096) { _mm_pause(); sp++; }
            else {
                std::unique_lock<std::mutex> lk(mu);
                cv_done.wait_for(lk, std::chrono::microseconds(100),
                                 [&] { return done.load(std::memory_order_acquire) >= nthreads - 1; });
            }
        }
    }

    ~SumPool() {
        if (th.empty()) return;
        {
            std::lock_guard<std::mutex> lk(mu);
            quit.store(true, std::memory_order_release);
        }
        cv_go.notify_all();
        for (auto& t : th)
            if (t.joinable()) t.join();
    }
};

// ---------------------------------------------------------------- CUDA Collective Kernels

namespace {

struct P2pLlPtrs {
    uint4* rb[HY4_MAX_GPUS];
};

struct P2pBulkPtrs {
    float4* rb[HY4_MAX_GPUS];
    uint32_t* fl[HY4_MAX_GPUS];
};

// P2P decode AllReduce (LL12): 16-byte uint4 stores carry 3 fp32 values + 32-bit tag.
// Deterministic 0..ngpu-1 rank summation order; supports part == sum.
__global__ void __launch_bounds__(256) k_hy4_ar_ll12_p2p(
    const float* __restrict__ part, float* __restrict__ sum, int n,
    const __grid_constant__ P2pLlPtrs p, int rank, int ngpu, int ws, int slot, uint32_t tag,
    const uint32_t* __restrict__ d_tag_base = nullptr, uint32_t tag_off = 0) {
    if (d_tag_base) {
        tag = *d_tag_base + tag_off;
        slot = (int)((tag - 1u) & (AR_SLOTS - 1));
    }
    const int w = blockIdx.x * blockDim.x + threadIdx.x;
    const int i0 = w * 3;
    if (i0 >= n) return;
    float v0 = part[i0];
    float v1 = (i0 + 1 < n) ? part[i0 + 1] : 0.f;
    float v2 = (i0 + 2 < n) ? part[i0 + 2] : 0.f;
    for (int g = 0; g < ngpu; g++) {
        uint4* dst = p.rb[g] + ((size_t)slot * ngpu + rank) * ws + w;
        asm volatile("st.volatile.global.v4.u32 [%0], {%1, %2, %3, %4};" ::
                     "l"(dst), "r"(__float_as_uint(v0)), "r"(__float_as_uint(v1)),
                     "r"(__float_as_uint(v2)), "r"(tag) : "memory");
    }
    const uint4* rb = p.rb[rank] + (size_t)slot * ngpu * ws + w;
    float s0 = 0.f, s1 = 0.f, s2 = 0.f;
    for (int g = 0; g < ngpu; g++) {
        uint4 x;
        const unsigned long long t0 = clock64();
        do {
            asm volatile("ld.volatile.global.v4.u32 {%0, %1, %2, %3}, [%4];"
                         : "=r"(x.x), "=r"(x.y), "=r"(x.z), "=r"(x.w)
                         : "l"(rb + (size_t)g * ws) : "memory");
            if (x.w == tag) break;
            if (clock64() - t0 > 30000000000ULL) {
                printf("hy4-ar ll12 timeout: rank %d peer %d slot %d w %d tag %u got %u\n",
                       rank, g, slot, w, tag, x.w);
                __trap();
            }
        } while (true);
        s0 += __uint_as_float(x.x);
        s1 += __uint_as_float(x.y);
        s2 += __uint_as_float(x.z);
    }
    sum[i0] = s0;
    if (i0 + 1 < n) sum[i0 + 1] = s1;
    if (i0 + 2 < n) sum[i0 + 2] = s2;
}

// P2P bulk prefill AllReduce: AR_PBLK blocks push float4 chunks to all peers, fence, set per-block flags,
// wait for all ranks, sum in exact 0..ngpu-1 rank order. Supports part == sum.
__global__ void __launch_bounds__(256) k_hy4_ar_bulk_p2p(
    const float4* __restrict__ part, float4* __restrict__ sum, int n4,
    const __grid_constant__ P2pBulkPtrs p, int rank, int ngpu, int max_n4, int slot, uint32_t tag) {
    const int b = blockIdx.x, nblk = gridDim.x;
    const int per = (n4 + nblk - 1) / nblk;
    const int i0 = b * per;
    const int i1 = min(n4, i0 + per);
    for (int g = 0; g < ngpu; g++) {
        if (g == rank) continue;
        float4* dst = p.rb[g] + ((size_t)slot * ngpu + rank) * max_n4;
        for (int i = i0 + threadIdx.x; i < i1; i += blockDim.x) dst[i] = part[i];
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x < ngpu && threadIdx.x != rank) {
        uint32_t* fl = p.fl[threadIdx.x] + ((size_t)slot * ngpu + rank) * AR_PBLK + b;
        asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(fl), "r"(tag) : "memory");
    }
    if (threadIdx.x < ngpu && threadIdx.x != rank) {
        const uint32_t* fl = p.fl[rank] + ((size_t)slot * ngpu + threadIdx.x) * AR_PBLK + b;
        uint32_t got = 0;
        const unsigned long long t0 = clock64();
        for (;;) {
            asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(got) : "l"(fl) : "memory");
            if (got == tag) break;
            __nanosleep(64);
            if (clock64() - t0 > 30000000000ULL) {
                printf("hy4-ar bulk p2p timeout: rank %d peer %d slot %d blk %d tag %u got %u\n",
                       rank, threadIdx.x, slot, b, tag, got);
                __trap();
            }
        }
    }
    __syncthreads();
    const float4* base = p.rb[rank] + (size_t)slot * ngpu * max_n4;
    for (int i = i0 + threadIdx.x; i < i1; i += blockDim.x) {
        float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
        for (int g = 0; g < ngpu; g++) {
            float4 v;
            if (g == rank) {
                v = part[i];
            } else {
                const uint4* p4 = reinterpret_cast<const uint4*>(base + (size_t)g * max_n4 + i);
                uint4 u;
                asm volatile("ld.volatile.global.v4.u32 {%0, %1, %2, %3}, [%4];"
                             : "=r"(u.x), "=r"(u.y), "=r"(u.z), "=r"(u.w) : "l"(p4) : "memory");
                v = make_float4(__uint_as_float(u.x), __uint_as_float(u.y),
                                __uint_as_float(u.z), __uint_as_float(u.w));
            }
            acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
        }
        sum[i] = acc;
    }
}

// No-P2P GPU-side decode AllReduce over pinned mapped host RAM (ZERO host sync).
// Coalesced float4 writes + per-block release/acquire flags + __nanosleep(64) backoff
// avoids PCIe spin storms on virtualized / non-P2P root complexes. Supports part == sum.
__global__ void __launch_bounds__(256) k_hy4_ar_host_dec(
    const float4* __restrict__ part, float4* __restrict__ sum, int n4,
    float4* __restrict__ hbuf, uint32_t* __restrict__ hflag,
    int rank, int ngpu, int max_n4, int slot, uint32_t tag,
    const uint32_t* __restrict__ d_tag_base = nullptr, uint32_t tag_off = 0) {
    if (d_tag_base) {
        tag = *d_tag_base + tag_off;
        slot = (int)((tag - 1u) & (AR_SLOTS - 1));
    }
    const int b = blockIdx.x, nblk = gridDim.x;
    const int per = (n4 + nblk - 1) / nblk;
    const int i0 = b * per;
    const int i1 = min(n4, i0 + per);
    // Phase 1: write own slice coalesced directly to pinned mapped host RAM via volatile PCIe stores
    uint4* my_dst = reinterpret_cast<uint4*>(hbuf + ((size_t)slot * ngpu + rank) * max_n4);
    for (int i = i0 + threadIdx.x; i < i1; i += blockDim.x) {
        const float4 v = part[i];
        asm volatile("st.volatile.global.v4.u32 [%0], {%1, %2, %3, %4};" ::
                     "l"(my_dst + i), "r"(__float_as_uint(v.x)), "r"(__float_as_uint(v.y)),
                     "r"(__float_as_uint(v.z)), "r"(__float_as_uint(v.w)) : "memory");
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        uint32_t* my_fl = hflag + ((size_t)slot * ngpu + rank) * AR_HBLK + b;
        asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(my_fl), "r"(tag) : "memory");
    }
    // Phase 2: only ngpu-1 threads poll peer flags with 64ns backoff
    if (threadIdx.x < ngpu && threadIdx.x != rank) {
        const uint32_t* peer_fl = hflag + ((size_t)slot * ngpu + threadIdx.x) * AR_HBLK + b;
        uint32_t got = 0;
        const unsigned long long t0 = clock64();
        for (;;) {
            asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(got) : "l"(peer_fl) : "memory");
            if (got == tag) break;
            __nanosleep(64);
            if (clock64() - t0 > 30000000000ULL) {
                printf("hy4-ar host dec timeout: rank %d peer %d slot %d blk %d tag %u got %u\n",
                       rank, threadIdx.x, slot, b, tag, got);
                __trap();
            }
        }
    }
    __syncthreads();
    // Phase 3: issue all peer volatile PCIe reads concurrently before summing in exact 0..ngpu-1 rank order
    const uint4* base = reinterpret_cast<const uint4*>(hbuf + (size_t)slot * ngpu * max_n4);
    for (int i = i0 + threadIdx.x; i < i1; i += blockDim.x) {
        const float4 own = part[i];
        if (ngpu == 3) {
            const int p0 = (rank == 0) ? 1 : 0;
            const int p1 = (rank == 2) ? 1 : 2;
            uint4 u0, u1;
            asm volatile("ld.volatile.global.v4.u32 {%0, %1, %2, %3}, [%4];"
                         : "=r"(u0.x), "=r"(u0.y), "=r"(u0.z), "=r"(u0.w)
                         : "l"(base + (size_t)p0 * max_n4 + i) : "memory");
            asm volatile("ld.volatile.global.v4.u32 {%0, %1, %2, %3}, [%4];"
                         : "=r"(u1.x), "=r"(u1.y), "=r"(u1.z), "=r"(u1.w)
                         : "l"(base + (size_t)p1 * max_n4 + i) : "memory");
            const float4 f0 = make_float4(__uint_as_float(u0.x), __uint_as_float(u0.y),
                                          __uint_as_float(u0.z), __uint_as_float(u0.w));
            const float4 f1 = make_float4(__uint_as_float(u1.x), __uint_as_float(u1.y),
                                          __uint_as_float(u1.z), __uint_as_float(u1.w));
            const float4 r0 = (rank == 0) ? own : f0;
            const float4 r1 = (rank == 1) ? own : ((rank == 0) ? f0 : f1);
            const float4 r2 = (rank == 2) ? own : f1;
            sum[i] = make_float4((r0.x + r1.x) + r2.x, (r0.y + r1.y) + r2.y,
                                 (r0.z + r1.z) + r2.z, (r0.w + r1.w) + r2.w);
        } else if (ngpu == 4) {
            uint4 pv[4];
            for (int g = 0; g < 4; g++) {
                if (g != rank) {
                    asm volatile("ld.volatile.global.v4.u32 {%0, %1, %2, %3}, [%4];"
                                 : "=r"(pv[g].x), "=r"(pv[g].y), "=r"(pv[g].z), "=r"(pv[g].w)
                                 : "l"(base + (size_t)g * max_n4 + i) : "memory");
                }
            }
            float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
            for (int g = 0; g < 4; g++) {
                const float4 v = (g == rank) ? own
                                             : make_float4(__uint_as_float(pv[g].x), __uint_as_float(pv[g].y),
                                                           __uint_as_float(pv[g].z), __uint_as_float(pv[g].w));
                acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
            }
            sum[i] = acc;
        } else {
            float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
            for (int g = 0; g < ngpu; g++) {
                float4 v;
                if (g == rank) {
                    v = own;
                } else {
                    uint4 u;
                    asm volatile("ld.volatile.global.v4.u32 {%0, %1, %2, %3}, [%4];"
                                 : "=r"(u.x), "=r"(u.y), "=r"(u.z), "=r"(u.w)
                                 : "l"(base + (size_t)g * max_n4 + i) : "memory");
                    v = make_float4(__uint_as_float(u.x), __uint_as_float(u.y),
                                    __uint_as_float(u.z), __uint_as_float(u.w));
                }
                acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
            }
            sum[i] = acc;
        }
    }
}

// GPU-side small int32 broadcast (<= MAXR * ITOPK) via pinned mapped host RAM (ZERO host sync).
// Root writes coalesced int4 payload -> fence -> flag; peers acquire flag -> volatile read -> dst.
// Also includes a light exit barrier via own flag so root never wraps AR_SLOTS ahead of slow peers.
__global__ void __launch_bounds__(256) k_hy4_bcast_i32_host(
    const int4* __restrict__ src, int4* __restrict__ dst, int n4,
    int4* __restrict__ hbuf, uint32_t* __restrict__ hflag,
    int rank, int root, int ngpu, int max_n4, int slot, uint32_t tag) {
    const int b = blockIdx.x, nblk = gridDim.x;
    const int per = (n4 + nblk - 1) / nblk;
    const int i0 = b * per;
    const int i1 = min(n4, i0 + per);
    int4* root_buf = hbuf + ((size_t)slot * ngpu + root) * max_n4;
    if (rank == root) {
        for (int i = i0 + threadIdx.x; i < i1; i += blockDim.x) {
            const int4 v = src[i];
            root_buf[i] = v;
            if (dst != src) dst[i] = v;
        }
        __threadfence_system();
        __syncthreads();
        if (threadIdx.x == 0) {
            uint32_t* fl = hflag + ((size_t)slot * ngpu + root) * AR_HBLK + b;
            asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(fl), "r"(tag) : "memory");
        }
        // Wait for peers to finish reading? No need: the very next AllReduce (attention o_proj)
        // synchronizes all ranks before AR_SLOTS (8) collectives can wrap around!
    } else {
        if (threadIdx.x == 0) {
            const uint32_t* fl = hflag + ((size_t)slot * ngpu + root) * AR_HBLK + b;
            uint32_t got = 0;
            const unsigned long long t0 = clock64();
            for (;;) {
                asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(got) : "l"(fl) : "memory");
                if (got == tag) break;
                __nanosleep(64);
                if (clock64() - t0 > 30000000000ULL) {
                    printf("hy4-bcast timeout: rank %d root %d slot %d blk %d tag %u got %u\n",
                           rank, root, slot, b, tag, got);
                    __trap();
                }
            }
        }
        __syncthreads();
        for (int i = i0 + threadIdx.x; i < i1; i += blockDim.x) {
            const uint4* p4 = reinterpret_cast<const uint4*>(root_buf + i);
            uint4 u;
            asm volatile("ld.volatile.global.v4.u32 {%0, %1, %2, %3}, [%4];"
                         : "=r"(u.x), "=r"(u.y), "=r"(u.z), "=r"(u.w) : "l"(p4) : "memory");
            dst[i] = make_int4((int)u.x, (int)u.y, (int)u.z, (int)u.w);
        }
    }
}

}  // namespace

// ---------------------------------------------------------------- Hy4Comm

void Hy4Comm::init(const Hy4Plan& plan, int max_chunk_rows, int cpu_threads) {
    destroy();
    ngpu = plan.ngpu;
    p2p = plan.p2p;
    for (int i = 0; i < ngpu; i++) {
        devs[i] = plan.r[i].dev;
        tag_seq[i] = 0;
        pbulk_seq[i] = 0;
        gtag_idx[i] = 0;
        gcap[i] = false;
        gcap_off[i] = 0;
    }
    bar.init(ngpu);
    load_bar.init(ngpu);
    if (ngpu <= 1) return;

    // Decode-size collective capacity: covers MAXR * D floats (24,576) and MAXR * ITOPK int32s (16,384)
    const int max_dec_elems = std::max(MAXR * D, MAXR * ITOPK);
    dec_max_n4 = (max_dec_elems + 3) / 4;
    p2p_ll_words = (MAXR * D + 2) / 3;
    p2p_bulk_n4 = (AR_BULK_ROWS * D) / 4;

    // Pinned mapped host RAM for No-P2P decode AllReduce + small int32 broadcasts (tiny: ~2-3 MB)
    const size_t hbuf_bytes = (size_t)AR_SLOTS * ngpu * dec_max_n4 * sizeof(float4);
    const size_t hflg_bytes = (size_t)AR_SLOTS * ngpu * AR_HBLK * sizeof(uint32_t);
    DCK(cudaHostAlloc((void**)&h_dec_buf, hbuf_bytes, cudaHostAllocPortable | cudaHostAllocMapped));
    DCK(cudaHostAlloc((void**)&h_dec_flag, hflg_bytes, cudaHostAllocPortable | cudaHostAllocMapped));
    memset(h_dec_buf, 0, hbuf_bytes);
    memset(h_dec_flag, 0, hflg_bytes);
    for (int r = 0; r < ngpu; r++) {
        DCK(cudaSetDevice(devs[r]));
        DCK(cudaHostGetDevicePointer((void**)&d_dec_buf[r], h_dec_buf, 0));
        DCK(cudaHostGetDevicePointer((void**)&d_dec_flag[r], h_dec_flag, 0));
        DCK(cudaHostAlloc((void**)&h_gtag[r], (size_t)GTAG_RING * sizeof(uint32_t), cudaHostAllocPortable));
        memset(h_gtag[r], 0, (size_t)GTAG_RING * sizeof(uint32_t));
        DCK(cudaMalloc((void**)&d_gtag[r], sizeof(uint32_t)));
        DCK(cudaMemset(d_gtag[r], 0, sizeof(uint32_t)));
    }

    if (p2p) {
        const size_t ll_bytes = (size_t)AR_SLOTS * ngpu * p2p_ll_words * sizeof(uint4);
        const size_t pb_bytes = (size_t)2 * ngpu * p2p_bulk_n4 * sizeof(float4);
        const size_t pf_bytes = (size_t)2 * ngpu * AR_PBLK * sizeof(uint32_t);
        for (int r = 0; r < ngpu; r++) {
            DCK(cudaSetDevice(devs[r]));
            DCK(cudaMalloc(&d_ll_rbuf[r], ll_bytes));
            DCK(cudaMemset(d_ll_rbuf[r], 0, ll_bytes));
            DCK(cudaMalloc(&d_pbulk_rbuf[r], pb_bytes));
            DCK(cudaMemset(d_pbulk_rbuf[r], 0, pb_bytes));
            DCK(cudaMalloc(&d_pbulk_flag[r], pf_bytes));
            DCK(cudaMemset(d_pbulk_flag[r], 0, pf_bytes));
        }
    }

    // Pinned host staging for bulk prefill collectives (full chunk size -> 1 single D2H/sum/H2D per AllReduce!)
    bulk_slice_floats = (size_t)std::max(AR_BULK_ROWS, max_chunk_rows) * D;
    for (int r = 0; r < ngpu; r++) {
        DCK(cudaHostAlloc((void**)&h_bulk[r], bulk_slice_floats * sizeof(float), cudaHostAllocPortable));
    }
    DCK(cudaHostAlloc((void**)&h_bulk_out, bulk_slice_floats * sizeof(float), cudaHostAllocPortable));

    const int hw = std::max(1, plan.hw_threads);
    sum_threads = std::clamp(cpu_threads > 0 ? std::min(cpu_threads, hw) : hw, 1, 16);
    if (!p2p) {
        sump = new SumPool();
        sump->init(sum_threads);
    }
}

void Hy4Comm::destroy() {
    if (sump) {
        delete sump;
        sump = nullptr;
    }
    for (int r = 0; r < ngpu; r++) {
        if (d_ll_rbuf[r] || d_pbulk_rbuf[r] || d_pbulk_flag[r] || d_gtag[r]) {
            cudaSetDevice(devs[r]);
            if (d_ll_rbuf[r]) { cudaFree(d_ll_rbuf[r]); d_ll_rbuf[r] = nullptr; }
            if (d_pbulk_rbuf[r]) { cudaFree(d_pbulk_rbuf[r]); d_pbulk_rbuf[r] = nullptr; }
            if (d_pbulk_flag[r]) { cudaFree(d_pbulk_flag[r]); d_pbulk_flag[r] = nullptr; }
            if (d_gtag[r]) { cudaFree(d_gtag[r]); d_gtag[r] = nullptr; }
        }
        if (h_gtag[r]) { cudaFreeHost(h_gtag[r]); h_gtag[r] = nullptr; }
        if (h_bulk[r]) { cudaFreeHost(h_bulk[r]); h_bulk[r] = nullptr; }
        d_dec_buf[r] = nullptr;
        d_dec_flag[r] = nullptr;
        gcap[r] = false;
        gcap_off[r] = 0;
    }
    if (h_bulk_out) { cudaFreeHost(h_bulk_out); h_bulk_out = nullptr; }
    if (h_dec_buf) { cudaFreeHost(h_dec_buf); h_dec_buf = nullptr; }
    if (h_dec_flag) { cudaFreeHost(h_dec_flag); h_dec_flag = nullptr; }
    ngpu = 1;
}

void Hy4Comm::graph_capture_begin(int rank) {
    gcap[rank] = true;
    gcap_off[rank] = 0;
}

int Hy4Comm::graph_capture_end(int rank) {
    gcap[rank] = false;
    return (int)gcap_off[rank];
}

void Hy4Comm::graph_replay_prepare(int rank, int n_ar, cudaStream_t st) {
    if (ngpu <= 1 || n_ar <= 0) return;
    uint32_t base = tag_seq[rank] + 1u;
    if (base == 0u || base + (uint32_t)n_ar < base) base = 1u;
    tag_seq[rank] = base + (uint32_t)n_ar - 1u;
    const uint32_t idx = (gtag_idx[rank]++) & (uint32_t)(GTAG_RING - 1);
    h_gtag[rank][idx] = base;
    DCK(cudaMemcpyAsync(d_gtag[rank], &h_gtag[rank][idx], sizeof(uint32_t), cudaMemcpyHostToDevice, st));
}

void Hy4Comm::allreduce_f32(int rank, const float* part, float* sum, int n_elems, cudaStream_t st) {
    if (ngpu <= 1) {
        if (sum != part)
            DCK(cudaMemcpyAsync(sum, part, (size_t)n_elems * sizeof(float), cudaMemcpyDeviceToDevice, st));
        return;
    }
    DCHECK(n_elems > 0 && (n_elems & 3) == 0, "hy4_ar: n_elems=%d must be positive multiple of 4", n_elems);

    // Fast GPU-side path for decode / verify passes (n <= MAXR rows -> <= 24,576 floats)
    if (n_elems <= MAXR * D) {
        const uint32_t* d_tb = nullptr;
        uint32_t toff = 0;
        uint32_t tag = 1;
        int slot = 0;
        if (gcap[rank]) {
            d_tb = d_gtag[rank];
            toff = gcap_off[rank]++;
        } else {
            tag = ++tag_seq[rank];
            if (tag == 0) tag = ++tag_seq[rank];
            slot = (int)((tag - 1u) & (AR_SLOTS - 1));
        }
        if (p2p) {
            P2pLlPtrs ptrs{};
            for (int g = 0; g < ngpu; g++) ptrs.rb[g] = d_ll_rbuf[g];
            const int nw = (n_elems + 2) / 3;
            k_hy4_ar_ll12_p2p<<<(nw + 255) / 256, 256, 0, st>>>(
                part, sum, n_elems, ptrs, rank, ngpu, p2p_ll_words, slot, tag, d_tb, toff);
        } else {
            const int n4 = n_elems >> 2;
            const int nblk = std::min(AR_HBLK, std::max(1, (n4 + 255) / 256));
            k_hy4_ar_host_dec<<<nblk, 256, 0, st>>>(
                reinterpret_cast<const float4*>(part), reinterpret_cast<float4*>(sum), n4,
                d_dec_buf[rank], d_dec_flag[rank], rank, ngpu, dec_max_n4, slot, tag, d_tb, toff);
        }
        return;
    }

    // Bulk prefill AllReduce in AR_BULK_ROWS-sized slices for P2P
    if (p2p) {
        P2pBulkPtrs ptrs{};
        for (int g = 0; g < ngpu; g++) {
            ptrs.rb[g] = d_pbulk_rbuf[g];
            ptrs.fl[g] = d_pbulk_flag[g];
        }
        const int total4 = n_elems >> 2;
        for (int off4 = 0; off4 < total4; off4 += p2p_bulk_n4) {
            const int cnt4 = std::min(p2p_bulk_n4, total4 - off4);
            uint32_t tag = ++pbulk_seq[rank];
            if (tag == 0) tag = ++pbulk_seq[rank];
            const int slot = (int)((tag - 1u) & 1u);
            k_hy4_ar_bulk_p2p<<<AR_PBLK, 256, 0, st>>>(
                reinterpret_cast<const float4*>(part) + off4, reinterpret_cast<float4*>(sum) + off4,
                cnt4, ptrs, rank, ngpu, p2p_bulk_n4, slot, tag);
        }
        return;
    }

    // No-P2P bulk prefill AllReduce: single-shot D2H -> parallel FP32 sum into h_bulk_out -> async H2D.
    // Separate h_bulk_out lets the final H2D return async with zero trailing sync/barrier (the next
    // collective's D2H + sync + bar strictly precedes any overwrite of h_bulk_out).
    const size_t slice = bulk_slice_floats;
    for (size_t off = 0; off < (size_t)n_elems; off += slice) {
        const size_t cnt = std::min(slice, (size_t)n_elems - off);
        DCK(cudaMemcpyAsync(h_bulk[rank], part + off, cnt * sizeof(float), cudaMemcpyDeviceToHost, st));
        DCK(cudaStreamSynchronize(st));
        bar.wait(rank);
        if (rank == 0) sump->sum(h_bulk, h_bulk_out, ngpu, cnt);
        bar.wait(rank);
        DCK(cudaMemcpyAsync(sum + off, h_bulk_out, cnt * sizeof(float), cudaMemcpyHostToDevice, st));
        if (off + slice < (size_t)n_elems) {
            DCK(cudaStreamSynchronize(st));
            bar.wait(rank);
        }
    }
}

void Hy4Comm::bcast_i32(int rank, int root, const int* src, int* dst, int n_elems, cudaStream_t st) {
    if (ngpu <= 1) {
        if (dst != src)
            DCK(cudaMemcpyAsync(dst, src, (size_t)n_elems * sizeof(int), cudaMemcpyDeviceToDevice, st));
        return;
    }
    DCHECK(n_elems > 0 && (n_elems & 3) == 0, "hy4_bcast: n_elems=%d must be positive multiple of 4", n_elems);

    // Fast GPU-side path for decode / verify (<= MAXR * ITOPK = 16,384 int32s = 64 KB)
    if (n_elems <= dec_max_n4 * 4) {
        uint32_t tag = ++tag_seq[rank];
        if (tag == 0) tag = ++tag_seq[rank];
        const int slot = (int)((tag - 1u) & (AR_SLOTS - 1));
        const int n4 = n_elems >> 2;
        const int nblk = std::min(AR_HBLK, std::max(1, (n4 + 1023) / 1024));
        k_hy4_bcast_i32_host<<<nblk, 256, 0, st>>>(
            reinterpret_cast<const int4*>(src), reinterpret_cast<int4*>(dst), n4,
            reinterpret_cast<int4*>(d_dec_buf[rank]), d_dec_flag[rank],
            rank, root, ngpu, dec_max_n4, slot, tag);
        return;
    }

    // Bulk prefill broadcast via h_bulk[0] in slices
    const size_t slice = bulk_slice_floats;  // sizeof(float) == sizeof(int) == 4
    int* hbuf = reinterpret_cast<int*>(h_bulk[0]);
    for (size_t off = 0; off < (size_t)n_elems; off += slice) {
        const size_t cnt = std::min(slice, (size_t)n_elems - off);
        if (rank == root) {
            DCK(cudaMemcpyAsync(hbuf, src + off, cnt * sizeof(int), cudaMemcpyDeviceToHost, st));
            if (dst != src)
                DCK(cudaMemcpyAsync(dst + off, src + off, cnt * sizeof(int), cudaMemcpyDeviceToDevice, st));
            DCK(cudaStreamSynchronize(st));
        }
        bar.wait(rank);
        if (rank != root) {
            DCK(cudaMemcpyAsync(dst + off, hbuf, cnt * sizeof(int), cudaMemcpyHostToDevice, st));
            DCK(cudaStreamSynchronize(st));
        }
        bar.wait(rank);
    }
}

void Hy4Comm::allgather_i32_slices(int rank, int* buf, const int* off_elems, const int* cnt_elems, cudaStream_t st) {
    if (ngpu <= 1) return;
    const size_t slice = bulk_slice_floats;  // sizeof(float) == sizeof(int) == 4
    size_t max_cnt = 0;
    for (int g = 0; g < ngpu; g++) max_cnt = std::max(max_cnt, (size_t)std::max(0, cnt_elems[g]));
    for (size_t off = 0; off < max_cnt; off += slice) {
        if (cnt_elems[rank] > 0 && off < (size_t)cnt_elems[rank]) {
            const size_t cnt = std::min(slice, (size_t)cnt_elems[rank] - off);
            DCK(cudaMemcpyAsync(reinterpret_cast<int*>(h_bulk[rank]), buf + off_elems[rank] + off,
                                cnt * sizeof(int), cudaMemcpyDeviceToHost, st));
            DCK(cudaStreamSynchronize(st));
        }
        bar.wait(rank);
        bool did_h2d = false;
        for (int g = 0; g < ngpu; g++) {
            if (g == rank || cnt_elems[g] <= 0 || off >= (size_t)cnt_elems[g]) continue;
            const size_t cnt = std::min(slice, (size_t)cnt_elems[g] - off);
            DCK(cudaMemcpyAsync(buf + off_elems[g] + off, reinterpret_cast<const int*>(h_bulk[g]),
                                cnt * sizeof(int), cudaMemcpyHostToDevice, st));
            did_h2d = true;
        }
        if (did_h2d) DCK(cudaStreamSynchronize(st));
        bar.wait(rank);
    }
}

}  // namespace hy4
