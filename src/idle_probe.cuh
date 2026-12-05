// [q35-idle] Per-block SM-occupancy probe (debug build switch QE_IDLE_PROBE, off by default: the macro is empty and
// the kernels compile as before). With the switch every instrumented kernel's thread 0 records, per block:
// globaltimer at entry and at exit (exit = thread 0's return), the SM id, the kernel's source line and file hash,
// the block's linear index and the grid / block size. Records go to a device buffer that the host arms for a window of
// decode steps (idle_probe_arm / idle_probe_disarm, one buffer per device); tools/q35_idle_map.py builds the timeline.
// globaltimer ticks every 1,024 ns unless a profiler is attached: run under `nsys profile -t none -s none` (32 ns).
#pragma once
#ifndef QE_IDLE_PROBE
#define QE_IDLE_PROBE_SITE
#else
#include <cuda_runtime.h>
#include <cstdint>
#include <vector>

struct IdleRec {
    unsigned long long t0, t1;
    unsigned int meta;   // file hash (12 bits) << 20 | line (20 bits)
    unsigned int smid;   // SM id (8 bits) | warps per block << 8
    unsigned int blk;    // linear block index
    unsigned int nblk;   // blocks in the grid
};
static_assert(sizeof(IdleRec) == 32, "IdleRec");

struct IdleCtl {
    IdleRec* buf;
    unsigned int* cnt;
    unsigned int cap;
};
static __device__ IdleCtl g_idle_ctl;

__host__ __device__ constexpr unsigned int qe_idle_fhash(const char* s, unsigned int h = 2166136261u, unsigned int b = 2166136261u) {
    // FNV-1a of the basename (reset at each '/')
    return *s == 0 ? (b & 0xFFFu) : (*s == '/' ? qe_idle_fhash(s + 1, 2166136261u, 2166136261u)
                                               : qe_idle_fhash(s + 1, (h ^ (unsigned char)*s) * 16777619u, (h ^ (unsigned char)*s) * 16777619u));
}

struct IdleProbe {
    unsigned long long t0;
    unsigned int slot, meta, smid;
    bool on;
    __device__ __forceinline__ IdleProbe(unsigned int m) {
        on = false;
        if (threadIdx.x == 0 && threadIdx.y == 0 && threadIdx.z == 0) {
            const IdleCtl c = g_idle_ctl;
            if (c.buf) {
                asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
                unsigned int s;
                asm volatile("mov.u32 %0, %%smid;" : "=r"(s));
                smid = s | ((blockDim.x * blockDim.y * blockDim.z + 31) / 32) << 8;
                slot = atomicAdd(c.cnt, 1u);  // consumed at the exit: the atomic's latency overlaps the kernel body
                meta = m;
                on = slot < c.cap;
            }
        }
    }
    __device__ __forceinline__ ~IdleProbe() {
        if (on) {
            unsigned long long t1;
            asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t1));
            IdleRec r;
            r.t0 = t0;
            r.t1 = t1;
            r.meta = meta;
            r.smid = smid;
            r.blk = blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z);
            r.nblk = gridDim.x * gridDim.y * gridDim.z;
            g_idle_ctl.buf[slot] = r;
        }
    }
};
#define QE_IDLE_CAT2(a, b) a##b
#define QE_IDLE_CAT(a, b) QE_IDLE_CAT2(a, b)
#define QE_IDLE_PROBE_SITE IdleProbe QE_IDLE_CAT(qe_idle_p_, __LINE__)((qe_idle_fhash(__FILE__) << 20) | (unsigned)__LINE__)

// Host: one arm function per translation unit (each TU has its own copy of g_idle_ctl), registered at static init.
typedef void (*IdleArmFn)(const IdleCtl&);
inline std::vector<IdleArmFn>& idle_probe_registry() {
    static std::vector<IdleArmFn> v;
    return v;
}
static void idle_probe_arm_tu(const IdleCtl& c) { cudaMemcpyToSymbol(g_idle_ctl, &c, sizeof(c)); }
static const int idle_probe_reg_tu = (idle_probe_registry().push_back(idle_probe_arm_tu), 0);
// Arms (c.buf != null) or disarms (c.buf == null) every TU on the current device.
inline void idle_probe_set(const IdleCtl& c) {
    for (IdleArmFn f : idle_probe_registry()) f(c);
}
#endif
