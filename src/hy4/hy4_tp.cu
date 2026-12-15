// Tencent Hy4-flash (HY-V4-Flash W8A16 + Engram + DFly2) N-GPU Tensor Parallel inference engine.
//
// Architecture:
//   - Arbitrary N-GPU Tensor Parallelism (1..12 GPUs, zero hardcoded GPU/CPU/RAM/VRAM counts).
//   - Supports both full-mesh P2P and no-P2P topologies (PCIe / virtualized / consumer multi-GPU).
//   - Routed W8A16 experts sharded across the 12 128-wide intermediate groups (e_inter = e_ng * 128);
//     every GPU holds an identical synchronized LFU VRAM pool (dpool) + its 1/N pinned mapped host arena
//     (or 100% VRAM residency with 0 GiB host expert RAM when all 512 experts fit in VRAM).
//   - Attention heads (DSA 32 heads, SWA 64 heads), dense L0 MLP (13824), shared experts (1536),
//     DFly2 drafter (5 layers), and lm_head vocab (120832) sharded across all N GPUs.
//   - Hybrid KV: 30 SWA layers use a 1.18 MB/layer VRAM ring + one shared 5.3 MB prefill scratch;
//     12 DSA layers use either per-card VRAM KV or ONE shared pinned mapped host-RAM KV table
//     with per-card hybrid VRAM staging (kv_stage + kv_cur, race-free).
//   - 12 DSA FlashCompressedIndexers distributed round-robin across ranks (1/N VRAM), broadcasting
//     only the compact 2048-entry top-k selection when context > 2048.
//   - Fused routed + shared expert output into 1 single AllReduce (D = 3072) per MoE layer.

#include <fcntl.h>
#include <pthread.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <immintrin.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <map>
#include <mutex>
#include <numeric>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>

#include "../json.h"
#include "../safetensors.h"
#include "hy4.h"
#include "hy4_ar.cuh"
#include "hy4_cpu.h"
#include "hy4_groups.h"
#include "hy4_kernels.cuh"
#include "hy4_plan.h"
#include "hy4_sample.h"

#ifndef MADV_POPULATE_READ
#define MADV_POPULATE_READ 22
#endif

namespace hy4 {

static_assert(CPU_ELAT == ELAT, "CPU_ELAT mismatch");
static_assert(CPU_GRP == 128, "CPU_GRP mismatch");
static_assert(CPU_TOPK == TOPK, "CPU_TOPK mismatch");
static_assert(CPU_NE == NE, "CPU_NE mismatch");
static_assert(CPU_MAXR == MAXR, "CPU_MAXR mismatch");
static_assert(CPU_MAX_GPUS == HY4_MAX_GPUS, "CPU_MAX_GPUS mismatch");
static_assert(CPU_CLAMP == CLAMP, "CPU_CLAMP mismatch");

using clk = std::chrono::steady_clock;
static double ms_since(clk::time_point t) { return std::chrono::duration<double, std::milli>(clk::now() - t).count(); }
static inline unsigned cdiv(size_t a, size_t b) { return (unsigned)((a + b - 1) / b); }

static inline int dfly_target_slot(int l) {
    for (int i = 0; i < DFLY_NL; i++)
        if (DFLY_TARGETS[i] == l) return i;
    return -1;
}

static void logf_(const char* fmt, ...) __attribute__((format(printf, 1, 2)));
static void logf_(const char* fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vfprintf(stderr, fmt, ap);
    va_end(ap);
    fflush(stderr);
}

static std::string rd_file(const std::string& p) {
    std::ifstream f(p, std::ios::binary);
    DCHECK(f.good(), "open %s", p.c_str());
    std::ostringstream s;
    s << f.rdbuf();
    return s.str();
}

static double mem_avail_gib() {
    FILE* f = fopen("/proc/meminfo", "r");
    if (!f) return -1.0;
    char k[64];
    long v = 0;
    double out = -1.0;
    while (fscanf(f, "%63s %ld kB\n", k, &v) == 2) {
        if (!strcmp(k, "MemAvailable:")) {
            out = (double)v / (1024.0 * 1024.0);
            break;
        }
    }
    fclose(f);
    return out;
}

// ---------------------------------------------------------------- memory accounting & host alloc

constexpr int ARING = 1024;  // >= WIN + MAXR, power of two (WIN = 512)
constexpr int NST = 3;       // prefill expert DMA staging ring slots
constexpr int ATT_SQ = 512;  // attention / dense MLP prefill sub-block rows

enum MTag : int {
    MT_OTHER = 0,
    MT_WS = 1,
    MT_KV = 2,
    MT_WT = 3,
    MT_HEAD = 4,
    MT_DFLY = 5,
    MT_POOL = 6,
    NMTAG = 7
};
static const char* MTAG_NAME[NMTAG] = {
    "other", "workspaces", "KV + indexer caches", "layer weights", "head + norms", "DFly2 drafter", "Q8 expert pool"
};

static std::atomic<int64_t> g_vram_bytes[HY4_MAX_GPUS][NMTAG];
static thread_local int tl_mtag = MT_OTHER;

static void* dmalloc(size_t b) {
    void* p = nullptr;
    DCK(cudaMalloc(&p, b));
    int dev = 0;
    DCK(cudaGetDevice(&dev));
    if (dev >= 0 && dev < HY4_MAX_GPUS)
        g_vram_bytes[dev][tl_mtag].fetch_add((int64_t)b, std::memory_order_relaxed);
    return p;
}

static void dfree(void* p, size_t b, int tag = -1) {
    if (!p) return;
    int dev = 0;
    DCK(cudaGetDevice(&dev));
    DCK(cudaFree(p));
    const int t = tag >= 0 ? tag : tl_mtag;
    if (dev >= 0 && dev < HY4_MAX_GPUS)
        g_vram_bytes[dev][t].fetch_sub((int64_t)b, std::memory_order_relaxed);
}

// Fast pinned + mapped host allocator via mmap + parallel page touch + cudaHostRegister.
// Avoids cudaHostAlloc's single-threaded zeroing (~10x faster for 140 GiB host arenas).
// When portable=false, registers only on the current CUDA device (saves ~2/3 of GPU MMU page-table VRAM
// for per-rank expert slabs that are never touched by peer GPUs).
struct HRegInfo {
    size_t len = 0;
    int dev = -1;  // -1 when portable across all contexts
};
static std::mutex g_hreg_mu;
static std::map<void*, HRegInfo> g_hreg_maps;

// Pure Linux multi-NUMA auto-interleave (zero libnuma dependency; silent no-op on 1-NUMA hosts).
// On 2P/4P EPYC or Xeon servers, interleaves pinned expert/KV/Engram pages across all online NUMA nodes
// via SYS_mbind(MPOL_INTERLEAVE) so every socket contributes full local DRAM bandwidth; logs an actionable
// warning once if Docker seccomp / capabilities block mbind.
static void maybe_numa_interleave(void* p, size_t len) {
#if defined(__linux__) && defined(SYS_mbind)
    struct NumaCfg {
        int n_nodes = 1;
        unsigned long maxnode = 0;
        std::vector<unsigned long> mask;
        std::string online_str;
        bool want = false;
    };
    static const NumaCfg cfg = [] {
        NumaCfg c;
        std::ifstream f("/sys/devices/system/node/online");
        if (!f.good()) return c;
        std::getline(f, c.online_str);
        while (!c.online_str.empty() &&
               (c.online_str.back() == '\n' || c.online_str.back() == '\r' || c.online_str.back() == ' '))
            c.online_str.pop_back();
        std::vector<int> nodes;
        size_t i = 0;
        while (i < c.online_str.size()) {
            while (i < c.online_str.size() && (c.online_str[i] == ',' || c.online_str[i] == ' ')) i++;
            if (i >= c.online_str.size()) break;
            char* end = nullptr;
            long a = strtol(c.online_str.c_str() + i, &end, 10);
            if (end == c.online_str.c_str() + i) break;
            i = (size_t)(end - c.online_str.c_str());
            long b = a;
            if (i < c.online_str.size() && c.online_str[i] == '-') {
                i++;
                b = strtol(c.online_str.c_str() + i, &end, 10);
                if (end > c.online_str.c_str() + i) i = (size_t)(end - c.online_str.c_str());
            }
            if (b >= a && a >= 0 && b < 1024) {
                for (long n = a; n <= b; n++) nodes.push_back((int)n);
            }
        }
        c.n_nodes = (int)nodes.size();
        if (c.n_nodes <= 1) return c;
        int max_id = 0;
        for (int n : nodes) max_id = std::max(max_id, n);
        const size_t bits_per_word = sizeof(unsigned long) * 8;
        c.mask.assign((size_t)(max_id / (int)bits_per_word + 1), 0UL);
        for (int n : nodes) c.mask[(size_t)n / bits_per_word] |= (1UL << ((size_t)n % bits_per_word));
        c.maxnode = (unsigned long)(max_id + 2);  // Linux mbind maxnode is 1 + highest_node_id + 1
        c.want = true;
        if (const char* s = getenv("HY4_NUMA_INTERLEAVE"); s && *s) c.want = (atoi(s) != 0);
        return c;
    }();
    if (cfg.n_nodes <= 1) return;
    static std::atomic<int> logged{0};  // 0=none, 1=logged
    if (!cfg.want) {
        if (logged.exchange(1, std::memory_order_relaxed) == 0) {
            logf_("hy4-tp: multi-NUMA host (%d nodes: %s) — auto-interleaving disabled via HY4_NUMA_INTERLEAVE=0\n",
                  cfg.n_nodes, cfg.online_str.c_str());
        }
        return;
    }
    constexpr int HY4_MPOL_INTERLEAVE = 3;
    const long rc = syscall(SYS_mbind, p, len, HY4_MPOL_INTERLEAVE, cfg.mask.data(), cfg.maxnode, 0UL);
    if (rc == 0) {
        if (logged.exchange(1, std::memory_order_relaxed) == 0) {
            logf_("hy4-tp: multi-NUMA host (%d nodes: %s) -> auto-interleaving host expert/KV/Engram RAM across all NUMA nodes (HY4_NUMA_INTERLEAVE=0 to disable)\n",
                  cfg.n_nodes, cfg.online_str.c_str());
        }
    } else {
        const int err = errno;
        if (logged.exchange(1, std::memory_order_relaxed) == 0) {
            logf_("WARNING hy4-tp: multi-NUMA host (%d nodes: %s) but mbind(MPOL_INTERLEAVE) was denied (%s); "
                  "launch with 'numactl --interleave=all' (bare-metal) or Docker '--cap-add=SYS_NICE' / '--security-opt seccomp=unconfined' "
                  "for full multi-socket DRAM bandwidth\n",
                  cfg.n_nodes, cfg.online_str.c_str(), strerror(err));
        }
    }
#else
    (void)p;
    (void)len;
#endif
}

static void warn_if_low_memlock(size_t est_pin_bytes) {
    struct rlimit rl{};
    if (getrlimit(RLIMIT_MEMLOCK, &rl) != 0) return;
    if (rl.rlim_cur == RLIM_INFINITY || rl.rlim_cur >= est_pin_bytes) return;
    logf_("WARNING hy4-tp: RLIMIT_MEMLOCK is %.2f GiB (needs ~%.0f GiB pinned host RAM) — "
          "pass '--ulimit memlock=-1' in Docker or 'ulimit -l unlimited' on bare-metal to avoid cudaHostRegister failure\n",
          (double)rl.rlim_cur / 1073741824.0, (double)est_pin_bytes / 1073741824.0);
}

static uint8_t* host_alloc_mapped(size_t bytes, void** d_out, int touch_threads, bool portable = true) {
    const size_t ps = 4096;
    const size_t len = (bytes + ps - 1) & ~(ps - 1);
    void* p = mmap(nullptr, len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    DCHECK(p != MAP_FAILED, "host_alloc_mapped mmap %zu bytes failed (%s)", len, strerror(errno));
    // Match hy4.cu R24: 4 KB pages avoid Linux THP synchronous compaction stalls (defrag=[madvise])
    // when pinning 140+ GiB of host RAM; opt-in HY4_HUGEPAGE=1 enables MADV_HUGEPAGE.
    static const bool use_hp = getenv("HY4_HUGEPAGE") && atoi(getenv("HY4_HUGEPAGE")) != 0;
    madvise(p, len, use_hp ? MADV_HUGEPAGE : MADV_NOHUGEPAGE);
    madvise(p, len, MADV_DONTDUMP);
    madvise(p, len, MADV_DONTFORK);
    maybe_numa_interleave(p, len);
    const int nt = std::max(1, std::min(touch_threads, 16));
    const size_t npg = len / ps;
    if (nt <= 1 || npg < 1024) {
        for (size_t i = 0; i < npg; i++) ((volatile uint8_t*)p)[i * ps] = 0;
    } else {
        std::vector<std::thread> th;
        th.reserve(nt);
        for (int t = 0; t < nt; t++) {
            const size_t i0 = npg * (size_t)t / (size_t)nt;
            const size_t i1 = npg * (size_t)(t + 1) / (size_t)nt;
            th.emplace_back([p, ps, i0, i1] {
                for (size_t i = i0; i < i1; i++) ((volatile uint8_t*)p)[i * ps] = 0;
            });
        }
        for (auto& x : th) x.join();
    }
    const unsigned int flags = cudaHostRegisterMapped | (portable ? cudaHostRegisterPortable : 0u);
    int dev = -1;
    if (!portable) DCK(cudaGetDevice(&dev));
    DCK(cudaHostRegister(p, len, flags));
    {
        std::lock_guard<std::mutex> lk(g_hreg_mu);
        g_hreg_maps[p] = HRegInfo{len, dev};
    }
    if (d_out) DCK(cudaHostGetDevicePointer(d_out, p, 0));
    return (uint8_t*)p;
}

static void host_free_mapped(void* p) {
    if (!p) return;
    HRegInfo info{};
    {
        std::lock_guard<std::mutex> lk(g_hreg_mu);
        auto it = g_hreg_maps.find(p);
        if (it != g_hreg_maps.end()) {
            info = it->second;
            g_hreg_maps.erase(it);
        }
    }
    if (info.len > 0) {
        if (info.dev >= 0) cudaSetDevice(info.dev);
        cudaHostUnregister(p);
        munmap(p, info.len);
    } else {
        cudaFreeHost(p);
    }
}

// ---------------------------------------------------------------- small GPU kernels & BLAS helpers

static __global__ void k_f2bf2(const float* src, int sld, bf16* dst, int dld, int rows, int cols) {
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < (size_t)rows * cols;
         i += (size_t)gridDim.x * blockDim.x) {
        const int r = (int)(i / (size_t)cols), cc = (int)(i % (size_t)cols);
        dst[(size_t)r * dld + cc] = __float2bfloat16(src[(size_t)r * sld + cc]);
    }
}

static __global__ void k_fill_f32(float* dst, float v, size_t n) {
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
        dst[i] = v;
}

static __global__ void k_set_i32(int* arr, int idx, int val) { arr[idx] = val; }

static __global__ void k_evict_above(int* arr, int limit) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e < NE && arr[e] >= limit) arr[e] = -1;
}

// [hy4-v2] Load-time GPU BF16 -> compressed-tensors group-128 symmetric INT8 quantizer (for post-absorption a_wq_abs)
static __global__ void k_quant_bf16_g128_i32(const bf16* __restrict__ w, int N, int K,
                                             int32_t* __restrict__ out_pk, bf16* __restrict__ out_sc) {
    const int ng = K >> 7;
    const size_t gid = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (gid >= (size_t)N * ng) return;
    const int row = (int)(gid / (size_t)ng);
    const int g = (int)(gid % (size_t)ng);
    const bf16* src = w + (size_t)row * K + g * 128 + lane * 4;
    float v[4];
    float am = 0.f;
#pragma unroll
    for (int u = 0; u < 4; u++) {
        v[u] = __bfloat162float(src[u]);
        am = fmaxf(am, fabsf(v[u]));
    }
    am = warp_max(am);
    float best_err = FLT_MAX;
    float best_s = 1.f;
    bf16 best_sb = __float2bfloat16(0.f);
    if (am > 0.f) {
        for (int step = 0; step <= 16; step++) {
            const float ratio = 1.f - 0.20f * ((float)step / 16.f);
            bf16 sb = __float2bfloat16(am * (ratio / 127.f));
            float s = __bfloat162float(sb);
            if (!(s > 0.f)) {
                sb = __float2bfloat16(1.e-37f);
                s = __bfloat162float(sb);
            }
            float e = 0.f;
#pragma unroll
            for (int u = 0; u < 4; u++) {
                const float q = fminf(fmaxf(rintf(v[u] / s), -127.f), 127.f);
                const float d = fabsf(q * s - v[u]);
                e += d * d * sqrtf(d);
            }
            e = warp_sum(e);
            if (e < best_err) {
                best_err = e;
                best_s = s;
                best_sb = sb;
            }
        }
    }
    uint32_t pk = 0;
#pragma unroll
    for (int u = 0; u < 4; u++) {
        const int qi = (am == 0.f) ? 0 : (int)rintf(fminf(fmaxf(v[u] / best_s, -127.f), 127.f));
        pk |= ((uint32_t)(qi + 128) & 0xFFu) << (8 * u);
    }
    out_pk[(size_t)row * (K >> 2) + g * 32 + lane] = (int32_t)pk;
    if (lane == 0) out_sc[(size_t)row * ng + g] = best_sb;
}

static void rms(cudaStream_t s, const float* x, int ldx, const float* w, float* y, int ldy, int n, int K) {
    if (n > 0) k_rms<<<n, 256, 0, s>>>(x, ldx, w, y, ldy, K);
}

static void rope(cudaStream_t s, float* x, int ldx, int n, int nh, int hd, const float* inv_freq, int pos0,
                 int pstride = 1, int inv = 0, const int* rope3 = nullptr) {
    if (n > 0) k_rope_otf<<<n, 256, 0, s>>>(x, ldx, n, nh, hd, inv_freq, pos0, pstride, inv, rope3);
}

static void gemm_bf16(cublasHandle_t h, const bf16* X, int ldx, const bf16* W, int ldw, float* C, int ldc, int n, int N,
                      int K) {
    const float one = 1.f, zero = 0.f;
    const cublasStatus_t st =
        cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, N, n, K, &one, W, CUDA_R_16BF, ldw, X, CUDA_R_16BF, ldx, &zero, C,
                     CUDA_R_32F, ldc, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    if (st != CUBLAS_STATUS_SUCCESS) {
        size_t fb = 0, tb = 0;
        cudaMemGetInfo(&fb, &tb);
        DCHECK(false, "gemm_bf16 %d x %d x %d failed: cublas=%d cuda=%s vram_free=%.1f/%.1f MB",
               n, N, K, (int)st, cudaGetErrorString(cudaGetLastError()), fb / 1e6, tb / 1e6);
    }
}

static void sgemm(cublasHandle_t h, const float* X, int ldx, const float* W, int ldw, float* C, int ldc, int n, int N,
                  int K) {
    const float one = 1.f, zero = 0.f;
    const cublasStatus_t st = cublasSgemm(h, CUBLAS_OP_T, CUBLAS_OP_N, N, n, K, &one, W, ldw, X, ldx, &zero, C, ldc);
    if (st != CUBLAS_STATUS_SUCCESS) {
        size_t fb = 0, tb = 0;
        cudaMemGetInfo(&fb, &tb);
        DCHECK(false, "sgemm %d x %d x %d failed: cublas=%d cuda=%s vram_free=%.1f/%.1f MB",
               n, N, K, (int)st, cudaGetErrorString(cudaGetLastError()), fb / 1e6, tb / 1e6);
    }
}

static void rope_inv_freqs(int kind, float out[32]) {
    const double base = kind ? 10000000.0 : 10000.0;
    for (int j = 0; j < 32; j++) out[j] = 1.f / powf((float)base, (float)(2 * j) / (float)RD);
}

// Tensor upload helpers (all strictly checked for dtype and shape)
static float* up_f32(const TensorInfo& t, int r0 = 0, int nr = -1) {
    const size_t cols = (t.shape.size() == 2) ? (size_t)t.shape[1] : 1;
    const size_t nrows = (nr < 0) ? ((size_t)t.shape[0] - (size_t)r0) : (size_t)nr;
    const size_t n = nrows * cols;
    std::vector<float> buf(n);
    if (t.dtype == "F32") {
        memcpy(buf.data(), t.data + (size_t)r0 * cols * 4, n * 4);
    } else if (t.dtype == "BF16") {
        const uint16_t* s = (const uint16_t*)t.data + (size_t)r0 * cols;
        for (size_t i = 0; i < n; i++) {
            uint32_t u = (uint32_t)s[i] << 16;
            memcpy(&buf[i], &u, 4);
        }
    } else {
        DCHECK(false, "up_f32: unsupported dtype %s", t.dtype.c_str());
    }
    float* d = (float*)dmalloc(n * 4);
    DCK(cudaMemcpy(d, buf.data(), n * 4, cudaMemcpyHostToDevice));
    return d;
}

static const bf16* up_bf16_rows(const TensorInfo& t, int r0 = 0, int nr = -1) {
    DCHECK(t.dtype == "BF16" && t.shape.size() == 2, "up_bf16_rows: expected 2D BF16, got %s dim %zu",
           t.dtype.c_str(), t.shape.size());
    const size_t K = (size_t)t.shape[1];
    const size_t rows = (nr < 0) ? ((size_t)t.shape[0] - (size_t)r0) : (size_t)nr;
    const size_t nb = rows * K * 2;
    bf16* d = (bf16*)dmalloc(nb);
    DCK(cudaMemcpy(d, t.data + (size_t)r0 * K * 2, nb, cudaMemcpyHostToDevice));
    return d;
}

static const bf16* up_bf16_cols(const TensorInfo& t, int c0, int nc) {
    DCHECK(t.dtype == "BF16" && t.shape.size() == 2, "up_bf16_cols: expected 2D BF16, got %s dim %zu",
           t.dtype.c_str(), t.shape.size());
    const size_t N = (size_t)t.shape[0], K = (size_t)t.shape[1];
    DCHECK(c0 >= 0 && nc > 0 && (size_t)(c0 + nc) <= K, "up_bf16_cols: [%d, %d) out of K=%zu", c0, c0 + nc, K);
    const size_t nb = N * (size_t)nc * 2;
    if (c0 == 0 && (size_t)nc == K) {
        bf16* d = (bf16*)dmalloc(nb);
        DCK(cudaMemcpy(d, t.data, nb, cudaMemcpyHostToDevice));
        return d;
    }
    std::vector<uint16_t> tmp(N * (size_t)nc);
    const uint16_t* src = (const uint16_t*)t.data;
    for (size_t r = 0; r < N; r++) memcpy(&tmp[r * (size_t)nc], src + r * K + c0, (size_t)nc * 2);
    bf16* d = (bf16*)dmalloc(nb);
    DCK(cudaMemcpy(d, tmp.data(), nb, cudaMemcpyHostToDevice));
    return d;
}

// ---------------------------------------------------------------- structures

struct HashTabs {
    std::vector<int32_t> tmap;
    int64_t pad = 0;
    int64_t primes[EG_NL][EG_NS][EG_ROWS] = {};
    int64_t offs[EG_NL][EG_NS * EG_ROWS] = {};
    int64_t mult[EG_NL][EG_NGRAM] = {};
};

// Shared host-side Engram tables & pinned staging (1 per Engram layer, shared by all N GPUs)
struct EgShared {
    const void* tab = nullptr;     // mmap'd checkpoint table (I8 or BF16) [rows][EG_HD]
    size_t tab_bytes = 0;
    int64_t rows = 0;
    bool is_i8 = false;
    const bf16* tscale = nullptr;  // optional per-row BF16 scales [rows]
    size_t tscale_bytes = 0;
    bool use_scale = false;
    void* h_ram = nullptr;         // non-null when --engram-ram 1 copied table into RAM
    bf16* h_sram = nullptr;        // non-null when --engram-ram 1 copied scales into RAM
    void* h_stage = nullptr;       // pinned [EG_SUB][COLS][EG_HD] (1 or 2 B/elem)
    bf16* h_sstage = nullptr;      // pinned [EG_SUB][COLS] BF16 scales
    uint8_t* h_live = nullptr;     // pinned [EG_SUB] non-masked flags
};

// Synchronized host-side dynamic LFU + static prior expert residency state for one MoE layer
struct DynLayer {
    int n_static = 0;               // [0 .. n_static-1]: static prior-pinned slots (never evicted, 0 host RAM)
    int base_slots = 0;             // [0 .. base_slots-1]: permanent slots surviving prefill (static + base_dyn)
    int borrow_slots = 0;           // [base_slots .. nslots-1]: tail slots borrowed during decode, reclaimed by pfs_ring
    int nslots = 0;                 // base_slots + borrow_slots
    int ncold = NE;                 // number of non-static experts stored in compact W.h_arena[0..ncold-1]
    std::vector<int> slot_ids;      // [nslots]: global slot index in c.dpool
    std::vector<int> h_dslot;       // [NE]: global c.dpool slot index, or -1 (cold)
    std::vector<int> h_cold_idx;    // [NE]: compact index in W.h_arena[0..ncold-1], or -1 (static-only in VRAM)
    std::vector<int> cold_e;        // [ncold]: ascending expert id for each entry of W.h_arena
    std::vector<int> dyn_e;         // [nslots]: resident expert id, or -1 (free)
    std::vector<int> pend_e;        // [nslots]: in-flight H2D admission expert id, or -1
    std::vector<float> score;       // [NE]: decayed LFU usage score
    std::vector<float> score_fast;  // [NE]: DualEMA fast score (decay 0.85)
    std::vector<float> score_slow;  // [NE]: DualEMA slow score (decay 0.96)
    std::vector<int> score_t;       // [NE]: last dyn_clock when score[e] was updated
    std::vector<int> miss_t;        // [NE]: last dyn_clock of a cold miss (for dyn_window)
    struct AdmitOp {
        int j = -1;                 // local slot index in [n_static .. nslots-1]
        int gslot = -1;             // global c.dpool slot index == slot_ids[j]
        int e = -1;
        int victim = -1;
    };
    std::vector<AdmitOp> pend_ops;  // in-flight admission batch on every rank's c.cp
};

// Dual-format linear weight (auto-supports BOTH v1 BF16 and v2 group-128 W8A16 checkpoints)
struct LinW {
    const bf16* bf = nullptr;  // non-null when BF16 (v1)
    uint4* q = nullptr;        // non-null when repacked Q8 (v2)
    bf16* s = nullptr;         // repacked BF16 group-128 scales
    int n = 0, k = 0;
    bool is_w8() const { return q != nullptr; }
    bool valid() const { return bf != nullptr || q != nullptr; }
};

static void free_linw(LinW& w) {
    if (w.bf) { cudaFree((void*)w.bf); w.bf = nullptr; }
    if (w.q)  { cudaFree(w.q);         w.q = nullptr; }
    if (w.s)  { cudaFree(w.s);         w.s = nullptr; }
    w.n = w.k = 0;
}

static LinW repack_i32_to_linw(const int32_t* h_pk, const bf16* h_sc, int N, int K, cudaStream_t s) {
    DCHECK(N % 16 == 0 && K % 128 == 0, "repack_i32_to_linw: bad shape [%d,%d]", N, K);
    const size_t qb = (size_t)N * (size_t)K;
    const size_t sb = (size_t)N * (size_t)(K / 128) * 2;
    int32_t* d_pk = nullptr;
    bf16* d_sc = nullptr;
    DCK(cudaMalloc(&d_pk, qb));
    DCK(cudaMalloc(&d_sc, sb));
    DCK(cudaMemcpyAsync(d_pk, h_pk, qb, cudaMemcpyHostToDevice, s));
    DCK(cudaMemcpyAsync(d_sc, h_sc, sb, cudaMemcpyHostToDevice, s));
    LinW out{};
    out.n = N;
    out.k = K;
    out.q = (uint4*)dmalloc(qb);
    out.s = (bf16*)dmalloc(sb);
    xq8_repack(d_pk, d_sc, N, K, out.q, out.s, s);
    DCK(cudaStreamSynchronize(s));
    DCK(cudaFree(d_pk));
    DCK(cudaFree(d_sc));
    return out;
}

static LinW quant_bf16_to_linw(const bf16* d_w, int N, int K, cudaStream_t s) {
    DCHECK(N % 16 == 0 && K % 128 == 0, "quant_bf16_to_linw: bad shape [%d,%d]", N, K);
    const size_t qb = (size_t)N * (size_t)K;
    const size_t sb = (size_t)N * (size_t)(K / 128) * 2;
    int32_t* d_pk = nullptr;
    bf16* d_sc = nullptr;
    DCK(cudaMalloc(&d_pk, qb));
    DCK(cudaMalloc(&d_sc, sb));
    const size_t ngrp = (size_t)N * (size_t)(K / 128);
    k_quant_bf16_g128_i32<<<cdiv(ngrp * 32, 256), 256, 0, s>>>(d_w, N, K, d_pk, d_sc);
    LinW out{};
    out.n = N;
    out.k = K;
    out.q = (uint4*)dmalloc(qb);
    out.s = (bf16*)dmalloc(sb);
    xq8_repack(d_pk, d_sc, N, K, out.q, out.s, s);
    DCK(cudaStreamSynchronize(s));
    DCK(cudaFree(d_pk));
    DCK(cudaFree(d_sc));
    return out;
}

static LinW up_linw_rows(SafeTensors& st, const std::string& base, int full_n, int full_k, cudaStream_t s,
                         int r0 = 0, int nr = -1) {
    const int rows = (nr < 0) ? (full_n - r0) : nr;
    const std::string pk_name = base + ".weight_packed";
    if (st.has(pk_name)) {
        const TensorInfo& pk = st.get(pk_name);
        const TensorInfo& sc = st.get(base + ".weight_scale");
        DCHECK(pk.dtype == "I32" && pk.shape.size() == 2 && pk.shape[0] == full_n && pk.shape[1] == full_k / 4,
               "%s: bad packed shape/dtype", pk_name.c_str());
        DCHECK(sc.dtype == "BF16" && sc.shape.size() == 2 && sc.shape[0] == full_n && sc.shape[1] == full_k / 128,
               "%s: bad scale shape/dtype", (base + ".weight_scale").c_str());
        const int32_t* h_pk = (const int32_t*)pk.data + (size_t)r0 * (size_t)(full_k / 4);
        const bf16* h_sc = (const bf16*)sc.data + (size_t)r0 * (size_t)(full_k / 128);
        return repack_i32_to_linw(h_pk, h_sc, rows, full_k, s);
    }
    const TensorInfo& t = st.get(base + ".weight");
    DCHECK(t.shape.size() == 2 && t.shape[0] == full_n && t.shape[1] == full_k,
           "%s.weight: bad shape (expected [%d,%d])", base.c_str(), full_n, full_k);
    LinW out{};
    out.bf = up_bf16_rows(t, r0, rows);
    out.n = rows;
    out.k = full_k;
    return out;
}

static LinW up_linw_cols(SafeTensors& st, const std::string& base, int full_n, int full_k,
                         int c0, int nc, cudaStream_t s) {
    const std::string pk_name = base + ".weight_packed";
    if (st.has(pk_name)) {
        const TensorInfo& pk = st.get(pk_name);
        const TensorInfo& sc = st.get(base + ".weight_scale");
        DCHECK(pk.dtype == "I32" && pk.shape.size() == 2 && pk.shape[0] == full_n && pk.shape[1] == full_k / 4,
               "%s: bad packed shape/dtype", pk_name.c_str());
        DCHECK(sc.dtype == "BF16" && sc.shape.size() == 2 && sc.shape[0] == full_n && sc.shape[1] == full_k / 128,
               "%s: bad scale shape/dtype", (base + ".weight_scale").c_str());
        DCHECK(c0 >= 0 && nc > 0 && c0 + nc <= full_k && c0 % 128 == 0 && nc % 128 == 0,
               "%s: bad col slice [%d,%d) of %d", pk_name.c_str(), c0, c0 + nc, full_k);
        if (c0 == 0 && nc == full_k) {
            return repack_i32_to_linw((const int32_t*)pk.data, (const bf16*)sc.data, full_n, full_k, s);
        }
        const int pk_w = full_k / 4, pk_c0 = c0 / 4, pk_nc = nc / 4;
        const int sc_w = full_k / 128, sc_c0 = c0 / 128, sc_nc = nc / 128;
        std::vector<int32_t> tmp_pk((size_t)full_n * pk_nc);
        std::vector<bf16> tmp_sc((size_t)full_n * sc_nc);
        const int32_t* spk = (const int32_t*)pk.data;
        const bf16* ssc = (const bf16*)sc.data;
        for (int r = 0; r < full_n; r++) {
            memcpy(&tmp_pk[(size_t)r * pk_nc], spk + (size_t)r * pk_w + pk_c0, (size_t)pk_nc * 4);
            memcpy(&tmp_sc[(size_t)r * sc_nc], ssc + (size_t)r * sc_w + sc_c0, (size_t)sc_nc * 2);
        }
        return repack_i32_to_linw(tmp_pk.data(), tmp_sc.data(), full_n, nc, s);
    }
    const TensorInfo& t = st.get(base + ".weight");
    DCHECK(t.shape.size() == 2 && t.shape[0] == full_n && t.shape[1] == full_k,
           "%s.weight: bad shape (expected [%d,%d])", base.c_str(), full_n, full_k);
    LinW out{};
    out.bf = up_bf16_cols(t, c0, nc);
    out.n = full_n;
    out.k = nc;
    return out;
}

// Per-rank, per-layer GPU weights & state
struct RankLayer {
    int lid = 0;
    int anh = 0;  // local attention heads on this rank

    // Attention
    LinW a_wq_a{};                   // [QLR][D] (replicated)
    LinW a_wq_abs{};                 // [anh * KVW][QLR] (sharded, kv_b K absorbed)
    LinW a_wkv_a{};                  // [KVW][D] (replicated)
    const bf16* a_wv = nullptr;      // [anh][VD][HD] (sharded, kv_b V lifted)
    LinW a_wgate{};                  // [anh * VD][D] (sharded)
    LinW a_wo{};                     // [D][anh * VD] (column-sharded)
    float* a_qnorm = nullptr;        // [QLR]
    float* a_kvnorm = nullptr;       // [HD]
    float* a_onorm = nullptr;        // [D]
    float* a_sink = nullptr;         // [anh] (sharded)

    // Norms & HyperCloud (replicated)
    float* attn_norm = nullptr;
    float* ffn_norm = nullptr;
    float* hc_fn[2] = {};
    float* hc_scale[2] = {};
    float* hc_base[2] = {};

    // DSA compressed indexer (non-null ONLY on rank == plan.idx_owner[lid])
    const bf16* x_wq = nullptr;      // [IH * IDIM][QLR]
    const bf16* x_wk_tok = nullptr;  // [IDIM][D]
    const bf16* x_wproj = nullptr;   // [IH][D]
    float* x_knorm_tok = nullptr;    // [IDIM]
    float* x_knorm = nullptr;        // [IDIM]
    float* x_kv = nullptr;           // [IDIM][IDIM]
    float* x_kgate = nullptr;        // [IDIM][IDIM]
    float* x_ape = nullptr;          // [ICR][IDIM]
    bf16* x_ik = nullptr;            // [maxctx / ICR][IDIM]
    bf16* x_tail = nullptr;          // [XTAIL_RING][IDIM]
    bf16* x_tail_snap = nullptr;     // [XTAIL_RING][IDIM] prompt-end snapshot of x_tail
    int* x_ver_sel = nullptr;        // [MAXR][ITOPK] on DFly2 target layers (every rank)

    // Dense layer 0 MLP (sharded)
    LinW m_d_gate{};                 // [d_inter][D]
    LinW m_d_up{};                   // [d_inter][D]
    LinW m_d_down{};                 // [D][d_inter]
    float* m_d_norm = nullptr;       // [D]

    // MoE layers 1..41
    const bf16* m_gate = nullptr;    // [NE][D] (replicated)
    float* m_gate_b = nullptr;       // [NE] (replicated)
    LinW m_sh_gate{};                // [sh_inter][D] (sharded)
    LinW m_sh_up{};                  // [sh_inter][D] (sharded)
    LinW m_sh_down{};                // [D][sh_inter] (column-sharded)
    LinW m_xl_down{};                // [ELAT][D] (replicated)
    LinW m_xl_up{};                  // [D][ELAT] (replicated)
    float* m_cnorm = nullptr;        // [D] (replicated)

    // Routed Q8 expert slice residency on this rank (layers 1..41)
    char* h_arena = nullptr;   // pinned host [ncold][sl_bytes] (null when all_vram or ncold == 0)
    char* d_arena = nullptr;   // mapped device pointer into h_arena
    int* d_dslot = nullptr;    // device [NE]: global c.dpool slot index, or -1 (cold)
    int* d_cold_idx = nullptr; // device [NE]: compact index in h_arena (null when identity / n_static == 0)

    // Engram GPU weights & staging (replicated on layers 1, 11, 21, 31)
    float* e_hnorm = nullptr;
    float* e_qk = nullptr;
    float* e_gamma = nullptr;
    LinW e_kv{};                     // [(HC + 1) * D][EG_DIM]
    float* e_kvb = nullptr;
    float* e_sc = nullptr;
    void* e_dstage = nullptr;
    bf16* e_dsstage = nullptr;
    uint8_t* e_dlive = nullptr;

    // KV cache
    bf16* kvw = nullptr;         // SWA: [ARING][KVW] VRAM; DSA (kv_ram=0): [maxctx][KVW] VRAM
    bf16* d_kvw_host = nullptr;  // DSA (kv_ram=1): mapped device pointer to shared E->h_kvw[lid]
    int kmask = -1;              // ARING - 1 on SWA, -1 on DSA
};

struct Q8DecScratch {
    float* lat32 = nullptr;   // [MAXR][ELAT]
    bf16* xl = nullptr;       // [MAXR][ELAT]
    bf16* act = nullptr;      // [MAXR * TOPK][e_inter]
    float* ychoice = nullptr; // [MAXR * TOPK][ELAT]
    float* aol = nullptr;     // [MAXR][ELAT]
    float* up = nullptr;      // [MAXR][D]
    float* d_shg = nullptr;   // [MAXR][3 * sh_inter]
    float* d_shy = nullptr;   // [MAXR][D]
    float* logits = nullptr;  // [MAXR][NE]
    int* rids = nullptr;      // [MAXR * TOPK]
    float* rw = nullptr;      // [MAXR * TOPK]
    int* d_nuniq = nullptr;   // [1]
    int* d_uexp = nullptr;    // [MAXR * TOPK]
    int* d_ucnt = nullptr;    // [MAXR * TOPK]
    int* d_uchoice = nullptr; // [MAXR * TOPK * MAXR]
    uint8_t* d_ucpu = nullptr; // [MAXR * TOPK]: 1 if unique expert handled by CPU lane
    float* d_cpu_aol = nullptr; // Rank 0 only: [MAXR * ELAT] uploaded CPU cold-expert sum
};

struct RankDFlyLayer {
    int anh = 0;  // == c.rp.dsa_nh
    LinW a_wq_a{};                   // [QLR][D]
    LinW a_wq_abs{};                 // [anh * KVW][QLR]
    LinW a_wkv_a{};                  // [KVW][D]
    const bf16* a_wv = nullptr;      // [anh * VD][HD]
    LinW a_wgate{};                  // [anh * VD][D]
    LinW a_wo{};                     // [D][anh * VD]
    float* a_qnorm = nullptr;        // [QLR]
    float* a_kvnorm = nullptr;       // [HD]
    float* a_onorm = nullptr;        // [D]
    float* a_sink = nullptr;         // [anh]
    float* attn_norm = nullptr;      // [D]
    float* ffn_norm = nullptr;       // [D]
    LinW m_d_gate{};                 // [dfly_inter][D]
    LinW m_d_up{};                   // [dfly_inter][D]
    LinW m_d_down{};                 // [D][dfly_inter]
};

struct RankDFly {
    RankDFlyLayer L[DFLY_NL];
    const bf16* f_eh = nullptr;      // [D][2 * D]
    float* f_enorm = nullptr;        // [D]
    float* f_hnorm = nullptr;        // [D]
    float* f_gate = nullptr;         // [D]
    float* final_norm = nullptr;     // [D]
    LinW hc_gate{};                  // [dfly_hc_inter][2 * D] (sharded)
    LinW hc_up{};                    // [dfly_hc_inter][2 * D] (sharded)
    LinW hc_down{};                  // [D][dfly_hc_inter] (column-sharded)
    float* hc_hnorm = nullptr;       // [D]
    float* hc_enorm = nullptr;       // [D]
    float* conf_w = nullptr;         // [D] (Rank 0)
    float* conf_b = nullptr;         // [1] (Rank 0)
    // Working scratch (~1.5 MB/rank)
    float* h = nullptr;              // [DFLY_QW][D]
    float* x = nullptr;              // [DFLY_QW][D]
    float* ao = nullptr;             // [DFLY_QW][D]
    float* qr = nullptr;             // [DFLY_QW][QLR]
    float* mlp_gu = nullptr;         // [DFLY_QW][2 * dfly_inter]
    float* mlp_act = nullptr;        // [DFLY_QW][dfly_inter]
    float* comb = nullptr;           // [2 * D]
    float* target_h = nullptr;       // [D]
    float* corr = nullptr;           // [D]
    float* hc_gu = nullptr;          // [2 * dfly_hc_inter]
    float* hc_act = nullptr;         // [dfly_hc_inter]
    bf16* d_emb = nullptr;           // [DFLY_QW][D]
    int* d_sel = nullptr;            // [DFLY_QW][DFLY_LDSL]
    float* d_conf = nullptr;         // [8] (Rank 0)
    float* h_conf = nullptr;         // pinned [8] (Rank 0)
};

struct RankState {
    int rank = 0;
    int dev = 0;
    Hy4RankPlan rp{};

    cudaStream_t st = nullptr;   // main compute stream
    cudaStream_t st2 = nullptr;  // side stream (shared expert overlap)
    cudaStream_t cp = nullptr;   // async H2D copy stream (prefill stage + decode LFU admissions)
    cublasHandle_t blas = nullptr;
    void* blas_ws = nullptr;     // fixed 32 MiB cuBLAS workspace (prevents runtime cudaMalloc OOM)
    size_t blas_ws_bytes = 0;
    cudaEvent_t ev_s0 = nullptr, ev_s1 = nullptr;
    cudaEvent_t ev_xl_ready = nullptr;  // [hy4-w4b] Rank 0: signals D2H rids/rw/xl ready for CPU lane
    cudaEvent_t ev_eg[EG_NL] = {};
    cudaEvent_t st_rdy[NST] = {};
    cudaEvent_t st_free[NST] = {};
    cudaEvent_t pfs_rdy[2] = {};   // [hy4-v2] double-buffered whole-layer prefill staging ready events
    cudaEvent_t pfs_free[2] = {};  // [hy4-v2] double-buffered whole-layer prefill staging free events
    cudaEvent_t ev_adm[NL] = {};   // per-layer decode LFU admission completion event

    // Core activations & workspaces
    float* h = nullptr;      // [C][HC][D]
    float* x = nullptr;      // [C][D]
    float* ao = nullptr;     // [C][D]
    float* qr = nullptr;     // [C][QLR]
    float* mix = nullptr;    // [C][NMIX]
    float* ss = nullptr;     // [C]
    float* apre = nullptr;   // [C][HC]
    float* apost = nullptr;  // [C][HC]
    float* acomb = nullptr;  // [C][HC * HC]
    float* fpre = nullptr;   // [C][HC]
    float* fpost = nullptr;  // [C][HC]
    float* fcomb = nullptr;  // [C][HC * HC]
    float* hpre = nullptr;   // [C][HC]
    float* pre = nullptr;    // [C][HC]
    float* ones = nullptr;   // [C] all 1.0f
    float* head_x = nullptr; // [MAXR][D]

    char* phase = nullptr;   // shared phase scratch (attention / dense / MoE / Engram / indexer)
    size_t phase_bytes = 0;
    bf16* deq = nullptr;     // BF16 activation / FP32 widen scratch for lin32
    size_t deq_elems = 0;
    bf16* w8_x1 = nullptr;   // [hy4-v2] dedicated W8 decode BF16 scratch for c.st (CUDA-Graph safe)
    bf16* w8_x2 = nullptr;   // [hy4-v2] dedicated W8 decode BF16 scratch for c.st2 (stream-race free)
    size_t w8_x_elems = 0;
    bf16* xb = nullptr;      // [C][ELAT] gathered latent activations for prefill MoE
    int* sel = nullptr;      // [C][ITOPK] DSA selected key rows
    bf16* ik_buf = nullptr;  // [maxctx / ICR][IDIM] single reusable VRAM staging for query-sharded DSA indexer
    bf16* kvs = nullptr;     // [WIN + C][KVW] shared SWA prefill scratch
    float* part = nullptr;   // [MAXR][anh_max][32][HD + 2] decode split-K attention partials
    int* rows = nullptr;     // [C * TOPK]
    float* rwt = nullptr;    // [C * TOPK]
    bf16* d_emb = nullptr;   // [C][D] device embedding landing buffer
    int* d_rope3 = nullptr;  // [C][3] device 3D M-RoPE positions for multimodal prefill
    const int* d_rope3_cur = nullptr;  // non-null during chunks using 3D M-RoPE

    // Hybrid VRAM staging for host-RAM DSA KV (allocated only when kv_in_ram)
    bf16* kv_stage = nullptr;    // [KV_STAGE_ROWS][KVW]
    bf16* kv_cur = nullptr;      // [C][KVW]
    int* kv_ht_k = nullptr;      // [KV_HT_SIZE]
    int* kv_ht_v = nullptr;      // [KV_HT_SIZE]
    int* kv_uniq = nullptr;      // [KV_STAGE_ROWS]
    int* kv_sel = nullptr;       // [max(KV_STAGE_MS, MAXR) * DFLY_LDSL]
    int* kv_stat = nullptr;      // [2]
    int* h_kv_stat = nullptr;    // pinned [2]

    // Prefill expert DMA staging ring (legacy fallback: 3 x sl_bytes) + grouped prefill job tables
    uint8_t* stage[NST] = {};
    PfMoeJob* d_pf_jobs = nullptr;   // device [pf_jobs_cap]
    PfMoeJob* h_pf_jobs = nullptr;   // pinned host [(NL - 1) * pf_jobs_cap] (one slice per MoE layer)
    int pf_jobs_cap = 0;
    int pfs_map[2][NE] = {};         // [buf][e] -> slot in pfs_ring[buf], or -1
    int pfs_used[2] = {0, 0};        // slots populated in pfs_ring[buf] ([pfs_used..pfs_cap) free for big KV stage)
    // Unified Q8 VRAM pool: [0..base_slots_total-1] permanent + [base_slots_total..total_pool_slots-1] borrowable pfs_ring[2]
    uint8_t* dpool = nullptr;
    size_t dpool_bytes = 0;

    // Decode Q8 scratch
    Q8DecScratch q8{};

    // On-the-fly RoPE inverse frequencies: [0] SWA (theta=1e4), [1] DSA (theta=1e7) -- 256 bytes total
    float* rope_inv[2] = {};

    // Output head (vocab-parallel shard [v0 .. v1)) + replicated final norms & hc_head
    const bf16* head = nullptr;  // [vr][D]
    float* fnorm = nullptr;      // [D]
    float* hc_head_fn = nullptr;
    float* hc_head_base = nullptr;
    float* hc_head_scale = nullptr;
    float* d_logits = nullptr;      // [MAXR][vr]
    VocabPart* d_vpart = nullptr;   // [MAXR]
    VocabPart* h_vpart = nullptr;   // pinned [MAXR]
    int* d_tgt = nullptr;           // [MAXR]
    float* d_spairs = nullptr;        // [MAXR][SAMP_TOPK][2] local top-64 pairs
    float* h_spairs = nullptr;        // pinned [MAXR][SAMP_TOPK][2]
    float* h_spairs_merged = nullptr; // Rank 0 only: pinned [MAXR][SAMP_TOPK][2] merged buffer for ngpu > 8
    float* d_spairs_all = nullptr;    // Rank 0 only: [ngpu][MAXR][SAMP_TOPK][2]
    int* d_tok = nullptr;           // Rank 0 only: [MAXR]

    RankLayer L[NL];
    RankDFly dfly;

    // [B2] Lazily captured CUDA Graphs for position-independent decode & DFly2 subgraphs
    struct DecGraphSlot {
        cudaGraphExec_t exec = nullptr;
        int n_ar = 0;
        uint8_t state = 0;  // 0=cold(eager once), 1=capture next, 2=ready, 3=disabled
    };
    DecGraphSlot g_layer_pre[NL][MAXR];
    DecGraphSlot g_layer_post[NL][MAXR];
    DecGraphSlot g_layer_mid[NL][MAXR];  // [hy4-w4b] post-attn -> router + xl_down + D2H
    DecGraphSlot g_layer_hot[NL][MAXR];  // [hy4-w4b] shared expert || GPU MoE (hot + GPU-cold)
    DecGraphSlot g_layer_end[NL][MAXR];  // [hy4-w4b] merge CPU aol -> xl_up -> AllReduce -> hc_post
    DecGraphSlot g_dfly_pre[DFLY_NL];
    DecGraphSlot g_dfly_post[DFLY_NL];
    DecGraphSlot g_dfly_hc[DFLY_N];

    uint8_t* pfs_buf(int buf, int base_slots_total, int pfs_cap) const {
        return dpool + (size_t)(base_slots_total + buf * pfs_cap) * rp.sl_bytes;
    }
};

// Persistent CPU thread pool for parallel Engram row gathering (page faults)
struct EgGatherPool {
    std::mutex mu;
    std::condition_variable cv_go, cv_done;
    std::vector<std::thread> th;
    std::function<void(int, int)> fn;
    int nw = 0, active = 0, gen = 0, pending = 0;
    bool quit = false;

    void ensure(int n) {
        if (nw >= n) return;
        for (int w = nw; w < n; w++) {
            th.emplace_back([this, w] {
                int my_gen = 0;
                for (;;) {
                    std::function<void(int, int)> job;
                    int cur_nw = 0;
                    {
                        std::unique_lock<std::mutex> lk(mu);
                        cv_go.wait(lk, [&] { return quit || (gen != my_gen && w < active); });
                        if (quit) return;
                        my_gen = gen;
                        job = fn;
                        cur_nw = active;
                    }
                    job(w, cur_nw);
                    {
                        std::lock_guard<std::mutex> lk(mu);
                        if (--pending == 0) cv_done.notify_one();
                    }
                }
            });
        }
        nw = n;
    }

    void run(int n, std::function<void(int, int)> f) {
        if (n <= 1) { f(0, 1); return; }
        std::unique_lock<std::mutex> lk(mu);
        ensure(n);
        fn = std::move(f);
        active = n;
        pending = n;
        gen++;
        cv_go.notify_all();
        cv_done.wait(lk, [&] { return pending == 0; });
    }

    ~EgGatherPool() {
        {
            std::lock_guard<std::mutex> lk(mu);
            quit = true;
        }
        cv_go.notify_all();
        for (auto& t : th)
            if (t.joinable()) t.join();
    }
};

// Background Engram prefetcher for decode (overlaps layers 1->11->21->31 NVMe faults with GPU compute)
struct EgAsyncPrefetch {
    std::mutex mu;
    std::condition_variable cv_go, cv_done;
    std::thread th;
    Engine* cur_E = nullptr;
    int cur_s = 0, cur_n = 0;
    uint64_t job_id = 0, cur_job = 0, done_job = 0;
    std::atomic<uint64_t> ready_l[EG_NL]{};
    bool active = false, quit = false;

    void start(Engine* E, int s, int n);
    bool matches(const Engine* E, int s, int n) const {
        return active && cur_E == E && cur_s == s && cur_n == n;
    }
    void wait_layer(int li) {
        if (ready_l[li].load(std::memory_order_acquire) >= cur_job) return;
        std::unique_lock<std::mutex> lk(mu);
        cv_done.wait(lk, [&] {
            return ready_l[li].load(std::memory_order_acquire) >= cur_job || done_job >= cur_job;
        });
    }
    void wait_all() {
        if (!active) return;
        std::unique_lock<std::mutex> lk(mu);
        cv_done.wait(lk, [&] { return done_job >= cur_job; });
        active = false;
        cur_E = nullptr;
    }
    void stop() {
        wait_all();
        {
            std::lock_guard<std::mutex> lk(mu);
            quit = true;
        }
        cv_go.notify_all();
        if (th.joinable()) th.join();
    }
    ~EgAsyncPrefetch() { stop(); }
};

class Engine {
public:
    Options o;
    SafeTensors stf;
    Hy4Plan plan{};
    TpPool pool;
    Hy4Comm comm;
    std::vector<RankState> R;

    // Embeddings (host mmap + pinned staging) & multimodal M-RoPE state
    const bf16* embed = nullptr;
    bf16* h_emb = nullptr;   // pinned [chunk][D]
    int* h_rope3 = nullptr;  // pinned [chunk][3]
    int rope_delta = 0;      // post-image text M-RoPE offset (persisted in Hy4SeqHdr)
    const bf16* mm_emb = nullptr;   // one-shot for next prefill(): [mm_count][D]
    int mm_count = 0;
    int mm_cursor = 0;
    const int* mm_rope3 = nullptr;  // one-shot for next prefill(): [mm_rope_n][3]
    int mm_rope_n = 0;
    int mm_rope_delta = 0;
    bool mm_active = false;

    // Shared host-RAM DSA KV (when kv_in_ram == true): ONE allocation across all N GPUs
    bool kv_in_ram = false;
    bf16* h_kvw[NL] = {};
    // Shared host-RAM DSA indexer key mirror (for multi-GPU query-sharded prefill indexer)
    bool idx_shard = false;
    bf16* h_x_ik[NL] = {};

    // Engram shared host state
    bool eg_on = false;
    HashTabs hash;
    EgShared eg[EG_NL];
    EgGatherPool eg_pool;
    EgAsyncPrefetch eg_async;

    // Synchronized Q8 VRAM pool state across all N GPUs
    int nslots_per_layer = 0;      // average slots/layer across 41 MoE layers (for summary display)
    int total_pool_slots = 0;      // total slots in c.dpool per GPU
    int base_slots_total = 0;      // [0..base_slots_total-1]: permanent static + base_dyn slots
    int pfs_cap = 0;               // slots per double-buffered prefill staging ring buffer (tail = 2 * pfs_cap)
    int pfs_borrow_min_n = 512;    // HY4_PFS_BORROW_MIN_N: min chunk size to reclaim borrowed slots for pfs_ring[2]
    int pfs_min_n = 512;           // HY4_PFS_MIN_N: min chunk size for whole-layer lookahead copy into pfs_ring[2]
    bool has_prior = false;        // true when expert_prior.bin loaded
    bool all_vram = false;         // true when all (NL-1)*NE experts fit in VRAM (0 host expert RAM)
    DynLayer dyn[NL];
    int dyn_clock = 0;
    bool graphs_on = true;         // [B2] CUDA Graphs for decode & DFly2 (HY4_GRAPH=0 disables)
    bool pf_legacy = false;        // HY4_PREFILL_LEGACY=1: legacy per-expert loop fallback
    bool pf_use_lookahead = false; // active chunk uses lookahead pfs_ring[0..1]
    bool pf_use_pfs = false;       // active chunk uses pfs_ring[0..1] (lookahead or on-demand)

    // Optional routing frequency recorder (HY4_ROUTE_DUMP=<path>) for building expert_prior.bin
    std::string route_dump_path;
    uint64_t route_cnt[NL][NE] = {};
    uint64_t route_toks = 0;

    // Prefill shared routing host buffers (Rank 0 fills, all ranks read after barrier)
    int* h_pids = nullptr;     // pinned [chunk * TOPK]
    float* h_rw = nullptr;     // pinned [chunk * TOPK]
    int* h_rows = nullptr;     // pinned [chunk * TOPK]
    float* h_wts = nullptr;    // pinned [chunk * TOPK]
    std::vector<int> pf_order;
    std::vector<int> pf_cnt;
    std::vector<int> pf_base;
    std::vector<int> pf_seed_slot;
    int pf_acc = 0;
    uint64_t pf_prompt_cnt[NL][NE] = {};
    bool pf_used_pfs_any = false;
    bool pf_warm = true;            // HY4_PF_WARM=1: refill borrowed pfs slots + warm top prompt experts post-prefill

    // Decode per-layer host route copy (Rank 0 async D2H, read at end of step for LFU)
    int* h_dec_rids[NL] = {};    // pinned [MAXR * TOPK]
    float* h_dec_rw[NL] = {};    // pinned [MAXR * TOPK]

    // [hy4-w4b] Hybrid AVX2 CPU cold-expert MoE lane + disjoint CCD-balanced core pinning.
    // Two explicit default CPU/GPU cold-expert offload profiles selected by lane thread count
    // (override anytime via HY4_CPU_PCT_R1 / HY4_CPU_PCT_BATCH):
    //   - Standard tier (< 14 lane threads, e.g. <= 16-vCPU / 2-CCD hosts): r1=75%, batch=65%
    //   - High-core tier (>= 14 lane threads, e.g. >= 22-vCPU / 3+-CCD hosts): r1=80%, batch=75%
    static constexpr int CPU_LANE_HI_THREADS = 14;
    static constexpr int CPU_PCT_R1_STD = 70, CPU_PCT_BATCH_STD = 65;
    static constexpr int CPU_PCT_R1_HI = 80, CPU_PCT_BATCH_HI = 85;
    bool cpu_lane_on = false;
    bool ar_early = true;           // HY4_AR_EARLY=1: overlap GPU MoE m_xl_up + AllReduce with CPU lane
    bool dual_ema = false;          // HY4_DUAL_EMA=0: single EMA 0.96 gives +4% higher hit rate on Hy4 512E
    bool bg_bound = true;           // HY4_BG_BOUND=1: defer H2D admissions after DFly2 + NBIO-2-first stagger
    int admit_step_cap = NL * 2;    // HY4_ADMIT_STEP_CAP: max experts admitted per decode step (default 2/layer = 84)
    bool kv_big_stage = true;       // HY4_KV_BIG_STAGE=1: chunk-level KV staging into unused pfs_ring tail
    bool df_opt = false;            // HY4_DF_OPT=0: default tau=0.45 with 1-sync fused DFly2 (opt-in =1)
    float df_t_base_ms = 19.f;      // EMA fixed base latency for R=1 verify pass
    float df_t_row_ms = 3.8f;       // EMA marginal verify latency per extra draft row
    float df_t_5l_ms = 2.6f;        // EMA 5-layer DFly2 trunk latency
    int cpu_pct_r1 = CPU_PCT_R1_STD;       // HY4_CPU_PCT_R1 (0..100): % of cold experts on CPU at R=1
    int cpu_pct_batch = CPU_PCT_BATCH_STD; // HY4_CPU_PCT_BATCH (0..100): % of cold experts on CPU at R>1
    int cpu_max_cnt_r1 = 1;       // HY4_CPU_MAX_CNT_R1
    int cpu_max_cnt_batch = MAXR; // HY4_CPU_MAX_CNT_BATCH
    CpuCoreMap cpu_map;
    Hy4CpuLane cpu_lane;
    uint16_t* h_cpu_xl = nullptr;   // pinned [MAXR * ELAT] (bf16)
    float* h_cpu_aol = nullptr;     // pinned [MAXR * ELAT] (f32)
    CpuSliceView cpu_slices[NL][HY4_MAX_GPUS] = {};
    pthread_t pinned_dec_tid{};
    bool dec_tid_pinned = false;
    double step_wait_route_ms = 0.0;
    double step_cpu_ms = 0.0;
    uint64_t step_lane_bytes = 0;
    int step_nucold = 0;

    // Sampling state (Rank 0)
    void* samp = nullptr;
    bool samp_on = false;
    int* h_samp_tok = nullptr;  // pinned [MAXR]
    int* h_emit = nullptr;      // pinned [MAXR + 2] for samp_merge_accept

    // TP-sharded DFly2 speculative drafter state (shared across ranks)
    bool dfly_on = false;
    bool dfly_have_h = false;
    int dfly_src_row = 0;
    bool dfly_have_draft = false;
    int dfly_draft_pos = -1;
    int dfly_draft_anchor = -1;
    int dfly_draft_nd = 0;
    bool dfly_stop = false;
    bool dfly_adapt = true;        // [hy4-v2] HY4_DFLY_ADAPT=1: EMA acceptance throttle/cooldown
    float dfly_acc_ema = 2.5f;     // EMA of emitted tokens/pass on DFly2 passes
    int dfly_skip_cd = 0;          // cooldown steps skipping DFly2 when EMA < 1.45
    int drafts[8] = {};
    float dconf[8] = {};
    bf16* dfly_h_emb = nullptr;  // pinned [DFLY_QW][D]
    std::vector<bf16> dfly_mask_emb;

    // Wave 4C: Prompt Lookup n-gram speculative drafting (0 = off; default 5 or HY4_LOOKUP)
    int lk_min = 0;
    int lk_hold = 0;
    bool lk_pre_ready = false;
    int lk_pre_pos = -1;
    int lk_pre_anchor = -1;
    int lk_pre_nd = 0;
    int lk_pre_drafts[MAXR] = {};
    long lk_passes = 0;
    long lk_verified = 0;
    long lk_accepted = 0;
    long lk_dfly_skipped = 0;

    // Sequence, prompt-end snapshot, periodic partial-prefix checkpoints, and parked-archive state
    struct PrefixCp {
        int pos = 0;
        int rope_delta = 0;
        std::vector<bf16> swa;     // [N_SWA_LAYERS * WIN * KVW] chronological [pos - WIN .. pos)
        std::vector<bf16> x_tail;  // [N_DSA_LAYERS * XTAIL_RING * IDIM]
    };
    int pos = 0;
    std::vector<int> toks;
    int snap_mark_pos = -1;
    int snap_saved_pos = -1;
    std::vector<bf16> h_swa_snap;  // 30 SWA rings [30][ARING][KVW] (~35.4 MB host RAM, 0 VRAM)
    int cp_step = 32768;           // HY4_CP_STEP (multiple of 1024, >= 4096, or 0 = off)
    std::vector<PrefixCp> cps;     // sorted strictly ascending by pos
    std::set<int> parked_ids;
    int next_park_id = 0;
    const int* pf_abort = nullptr;
    double kv_floor_gib = 16.0;
    size_t host_expert_bytes = 0;
    size_t host_kv_bytes = 0;
    size_t host_engram_bytes = 0;
};

// ---------------------------------------------------------------- Engram hashing & gathering

static void load_hash(Engine* E) {
    HashTabs& H = E->hash;
    H.tmap.assign(EG_LOOKUP, 0);
    for (int li = 0; li < EG_NL; li++) {
        const std::string n = "model.layers." + std::to_string(EG_LAYERS[li]) + ".engram_layer.lookup_table";
        DCHECK(E->stf.has(n), "engram: %s missing from checkpoint", n.c_str());
        const TensorInfo& t = E->stf.get(n);
        DCHECK(t.dtype == "I32" && t.shape.size() == 1 && t.shape[0] == EG_LOOKUP,
               "engram: %s bad shape/dtype", n.c_str());
        if (li == 0) memcpy(H.tmap.data(), t.data, (size_t)EG_LOOKUP * 4);
        else DCHECK(memcmp(H.tmap.data(), t.data, (size_t)EG_LOOKUP * 4) == 0,
                    "engram: lookup_table mismatch on layer %d", EG_LAYERS[li]);
    }
    H.pad = H.tmap[EG_PAD_ID];
    int32_t mx = 0;
    for (int i = 0; i < EG_LOOKUP; i++) {
        DCHECK(H.tmap[i] >= 0, "engram: negative lookup_table[%d]", i);
        if (H.tmap[i] > mx) mx = H.tmap[i];
    }
    DCHECK((int64_t)mx + 1 == EG_CVS, "engram: compressed vocab %lld != %lld", (long long)mx + 1, (long long)EG_CVS);
    for (int li = 0; li < EG_NL; li++) {
        int64_t run = 0;
        for (int o = 0; o < EG_NS; o++)
            for (int h = 0; h < EG_ROWS; h++) {
                H.primes[li][o][h] = EG_HEAD_VOCAB[li][o][h];
                H.offs[li][o * EG_ROWS + h] = run;
                run += EG_HEAD_VOCAB[li][o][h];
            }
        for (int k = 0; k < EG_NGRAM; k++) H.mult[li][k] = EG_MULT[li][k];
    }
}

static void eg_hash(const Engine* E, const std::vector<int>& toks, int i, int li, int64_t* out) {
    const HashTabs& H = E->hash;
    int64_t tk[EG_NGRAM];
    for (int sh = 0; sh < EG_NGRAM; sh++) {
        const int t = i - sh >= 0 ? toks[i - sh] : EG_PAD_ID;
        tk[sh] = (int64_t)H.tmap[t >= 0 && t < EG_LOOKUP ? t : EG_PAD_ID];
    }
    int64_t roll = tk[0] * H.mult[li][0];
    for (int k = 1; k < EG_NGRAM; k++) {
        roll ^= tk[k] * H.mult[li][k];
        for (int h = 0; h < EG_ROWS; h++)
            out[(k - 1) * EG_ROWS + h] = roll % H.primes[li][k - 1][h] + H.offs[li][(k - 1) * EG_ROWS + h];
    }
}

static void gather_engram_block(Engine* E, int li, int s_pos, int m) {
    const EgShared& EG = E->eg[li];
    constexpr int COLS = EG_NS * EG_ROWS;
    const int tot = m * COLS;
    int64_t small_rows[MAXR * COLS];
    std::vector<int64_t> big_rows;
    int64_t* rptr = small_rows;
    if (tot > MAXR * COLS) {
        big_rows.resize((size_t)tot);
        rptr = big_rows.data();
    }
    for (int i = 0; i < m; i++) {
        const int tok = E->toks[s_pos + i];
        EG.h_live[i] = (uint8_t)(tok < IMG_TOKEN && tok != EG_MASK_IDS[0] && tok != EG_MASK_IDS[1] && tok != EG_MASK_IDS[2]);
        eg_hash(E, E->toks, s_pos + i, li, rptr + (size_t)i * COLS);
    }
    const int ngt = std::max(1, std::min({16, E->plan.hw_threads, tot}));
    auto gather = [&, rptr](int w, int nw) {
        if (EG.is_i8) {
            const int8_t* tab = (const int8_t*)EG.tab;
            int8_t* dst = (int8_t*)EG.h_stage;
            const bool sc = EG.use_scale && EG.tscale && EG.h_sstage;
            for (int k = w; k < tot; k += nw) {
                const int64_t r = rptr[k];
                memcpy(dst + (size_t)k * EG_HD, tab + (size_t)r * EG_HD, (size_t)EG_HD);
                if (sc) EG.h_sstage[k] = EG.tscale[r];
            }
        } else {
            const bf16* tab = (const bf16*)EG.tab;
            bf16* dst = (bf16*)EG.h_stage;
            for (int k = w; k < tot; k += nw) {
                const int64_t r = rptr[k];
                memcpy(dst + (size_t)k * EG_HD, tab + (size_t)r * EG_HD, (size_t)EG_HD * 2);
            }
        }
    };
    if (ngt == 1) gather(0, 1);
    else E->eg_pool.run(ngt, gather);
}

void EgAsyncPrefetch::start(Engine* E, int s, int n) {
    if (active) wait_all();
    std::lock_guard<std::mutex> lk(mu);
    if (!th.joinable()) {
        quit = false;
        const std::vector<int> os_cpus = (E && E->cpu_lane_on) ? E->cpu_map.os_cpus : std::vector<int>{};
        th = std::thread([this, os_cpus] {
            if (!os_cpus.empty()) pin_current_thread_set(os_cpus);
            uint64_t my_job = 0;
            for (;;) {
                Engine* e_loc = nullptr;
                int s_loc = 0, n_loc = 0;
                {
                    std::unique_lock<std::mutex> ul(mu);
                    cv_go.wait(ul, [&] { return quit || job_id != my_job; });
                    if (quit) return;
                    my_job = job_id;
                    e_loc = cur_E;
                    s_loc = cur_s;
                    n_loc = cur_n;
                }
                for (int li = 0; li < EG_NL; li++) {
                    if (e_loc->eg[li].tab && e_loc->eg[li].h_stage)
                        gather_engram_block(e_loc, li, s_loc, n_loc);
                    {
                        std::lock_guard<std::mutex> ul(mu);
                        ready_l[li].store(my_job, std::memory_order_release);
                        if (li == EG_NL - 1) done_job = my_job;
                    }
                    cv_done.notify_all();
                }
            }
        });
    }
    cur_E = E;
    cur_s = s;
    cur_n = n;
    cur_job = ++job_id;
    active = true;
    cv_go.notify_one();
}

// ---------------------------------------------------------------- linear & kv_b absorption helpers

template <typename WT>
static void lin32(RankState& c, const WT* W, int N, int K, const float* x, int ldx, int n, float* y, int ldy,
                  cudaStream_t sx = nullptr, bool force_fp32 = false) {
    const cudaStream_t s = sx ? sx : c.st;
    if (n <= MAXR) {
        if constexpr (!std::is_same_v<WT, float>) {
            if ((K & 7) == 0 && (ldx & 3) == 0) {
                if (N <= 4096 && K >= 1024) {
                    switch (n) {
                        case 1: k_gemv_bf16k<1, 4><<<cdiv(N, 2), 256, 0, s>>>(W, N, K, x, ldx, y, ldy); break;
                        case 2: k_gemv_bf16k<2, 4><<<cdiv(N, 2), 256, 0, s>>>(W, N, K, x, ldx, y, ldy); break;
                        case 3: k_gemv_bf16k<3, 4><<<cdiv(N, 2), 256, 0, s>>>(W, N, K, x, ldx, y, ldy); break;
                        case 4: k_gemv_bf16k<4, 4><<<cdiv(N, 2), 256, 0, s>>>(W, N, K, x, ldx, y, ldy); break;
                        case 5: k_gemv_bf16k<5, 4><<<cdiv(N, 2), 256, 0, s>>>(W, N, K, x, ldx, y, ldy); break;
                        case 6: k_gemv_bf16k<6, 4><<<cdiv(N, 2), 256, 0, s>>>(W, N, K, x, ldx, y, ldy); break;
                        case 7: k_gemv_bf16k<7, 4><<<cdiv(N, 2), 256, 0, s>>>(W, N, K, x, ldx, y, ldy); break;
                        default: k_gemv_bf16k<8, 4><<<cdiv(N, 2), 256, 0, s>>>(W, N, K, x, ldx, y, ldy); break;
                    }
                    return;
                }
                switch (n) {
                    case 1: k_gemv_bf16<1><<<cdiv(N, 8), 256, 0, s>>>(W, N, K, x, ldx, y, ldy); break;
                    case 2: k_gemv_bf16<2><<<cdiv(N, 8), 256, 0, s>>>(W, N, K, x, ldx, y, ldy); break;
                    case 3: k_gemv_bf16<3><<<cdiv(N, 8), 256, 0, s>>>(W, N, K, x, ldx, y, ldy); break;
                    case 4: k_gemv_bf16<4><<<cdiv(N, 8), 256, 0, s>>>(W, N, K, x, ldx, y, ldy); break;
                    case 5: k_gemv_bf16<5><<<cdiv(N, 8), 256, 0, s>>>(W, N, K, x, ldx, y, ldy); break;
                    case 6: k_gemv_bf16<6><<<cdiv(N, 8), 256, 0, s>>>(W, N, K, x, ldx, y, ldy); break;
                    case 7: k_gemv_bf16<7><<<cdiv(N, 8), 256, 0, s>>>(W, N, K, x, ldx, y, ldy); break;
                    default: k_gemv_bf16<8><<<cdiv(N, 8), 256, 0, s>>>(W, N, K, x, ldx, y, ldy); break;
                }
                return;
            }
        }
        if (N <= 4096 && K >= 1024) {
            switch (n) {
                case 1: k_gemv_f32k<1, 4><<<cdiv(N, 2), 256, 0, s>>>(W, N, K, x, ldx, y, ldy); break;
                case 2: k_gemv_f32k<2, 4><<<cdiv(N, 2), 256, 0, s>>>(W, N, K, x, ldx, y, ldy); break;
                case 3: k_gemv_f32k<3, 4><<<cdiv(N, 2), 256, 0, s>>>(W, N, K, x, ldx, y, ldy); break;
                case 4: k_gemv_f32k<4, 4><<<cdiv(N, 2), 256, 0, s>>>(W, N, K, x, ldx, y, ldy); break;
                case 5: k_gemv_f32k<5, 4><<<cdiv(N, 2), 256, 0, s>>>(W, N, K, x, ldx, y, ldy); break;
                case 6: k_gemv_f32k<6, 4><<<cdiv(N, 2), 256, 0, s>>>(W, N, K, x, ldx, y, ldy); break;
                case 7: k_gemv_f32k<7, 4><<<cdiv(N, 2), 256, 0, s>>>(W, N, K, x, ldx, y, ldy); break;
                default: k_gemv_f32k<8, 4><<<cdiv(N, 2), 256, 0, s>>>(W, N, K, x, ldx, y, ldy); break;
            }
            return;
        }
        switch (n) {
            case 1: k_gemv_f32<1><<<cdiv(N, 8), 256, 0, s>>>(W, N, K, x, ldx, y, ldy); break;
            case 2: k_gemv_f32<2><<<cdiv(N, 8), 256, 0, s>>>(W, N, K, x, ldx, y, ldy); break;
            case 3: k_gemv_f32<3><<<cdiv(N, 8), 256, 0, s>>>(W, N, K, x, ldx, y, ldy); break;
            case 4: k_gemv_f32<4><<<cdiv(N, 8), 256, 0, s>>>(W, N, K, x, ldx, y, ldy); break;
            case 5: k_gemv_f32<5><<<cdiv(N, 8), 256, 0, s>>>(W, N, K, x, ldx, y, ldy); break;
            case 6: k_gemv_f32<6><<<cdiv(N, 8), 256, 0, s>>>(W, N, K, x, ldx, y, ldy); break;
            case 7: k_gemv_f32<7><<<cdiv(N, 8), 256, 0, s>>>(W, N, K, x, ldx, y, ldy); break;
            default: k_gemv_f32<8><<<cdiv(N, 8), 256, 0, s>>>(W, N, K, x, ldx, y, ldy); break;
        }
        return;
    }
    DCHECK(!sx || sx == c.st, "lin32: side stream is decode-only");
    if constexpr (!std::is_same_v<WT, float>) {
        static const bool lin32_fp32 = getenv("HY4_LIN32_FP32") != nullptr;
        if (!lin32_fp32 && !force_fp32) {
            const int nb = (int)std::min<size_t>((size_t)n, std::max<size_t>(1, c.deq_elems / (size_t)K));
            for (int r0 = 0; r0 < n; r0 += nb) {
                const int m = std::min(nb, n - r0);
                k_to_bf16s<<<cdiv((size_t)m * K, 256), 256, 0, s>>>(x + (size_t)r0 * ldx, ldx, m, K, c.deq, K);
                gemm_bf16(c.blas, c.deq, K, W, K, y + (size_t)r0 * ldy, ldy, m, N, K);
            }
            return;
        }
        const size_t cap = c.deq_elems / 2;
        DCHECK(cap >= (size_t)K, "lin32 bf16 widen scratch too small for K=%d", K);
        int nb = (int)std::min<size_t>((size_t)N, cap / (size_t)K);
        if (nb >= 32) nb = nb / 32 * 32;
        for (int n0 = 0; n0 < N; n0 += nb) {
            const int Nb = std::min(nb, N - n0);
            k_bf16_f32<<<cdiv((size_t)Nb * K, 256), 256, 0, s>>>(W + (size_t)n0 * K, (size_t)Nb * K, (float*)c.deq);
            sgemm(c.blas, x, ldx, (const float*)c.deq, K, y + n0, ldy, n, Nb, K);
        }
        return;
    }
    sgemm(c.blas, x, ldx, (const float*)W, K, y, ldy, n, N, K);
}

static void lin32(RankState& c, const LinW& W, int N, int K, const float* x, int ldx, int n, float* y, int ldy,
                  cudaStream_t sx = nullptr, bool force_fp32 = false) {
    if (!W.is_w8()) {
        lin32(c, W.bf, N, K, x, ldx, n, y, ldy, sx, force_fp32);
        return;
    }
    const cudaStream_t s = sx ? sx : c.st;
    if (n <= MAXR) {
        bf16* xb = (sx && sx != c.st) ? c.w8_x2 : c.w8_x1;
        DCHECK((size_t)n * (size_t)K <= c.w8_x_elems, "lin32 w8 decode scratch overflow (%d x %d > %zu)",
               n, K, c.w8_x_elems);
        k_to_bf16s<<<cdiv((size_t)n * (size_t)K, 256), 256, 0, s>>>(x, ldx, n, K, xb, K);
        xq8_linear_gemv(W.q, W.s, N, K, xb, K, y, ldy, n, s);
        return;
    }
    DCHECK(!sx || sx == c.st, "lin32 w8: side stream is decode-only");
    const int nb = (int)std::min<size_t>((size_t)n, std::max<size_t>(1, c.deq_elems / (size_t)K));
    for (int r0 = 0; r0 < n; r0 += nb) {
        const int m = std::min(nb, n - r0);
        k_to_bf16s<<<cdiv((size_t)m * (size_t)K, 256), 256, 0, s>>>(x + (size_t)r0 * ldx, ldx, m, K, c.deq, K);
        xq8_linear_gemm(c.dev, W.q, W.s, N, K, c.deq, K, y + (size_t)r0 * ldy, ldy, m, s);
    }
}

static void absorb_kv_b_slice(RankState& c, const bf16* wq_b, const bf16* wkv_b, int anh,
                              LinW& out_qabs, const bf16*& out_wv, bool qabs_w8) {
    const int QKH = NOPE + RD, KVH = NOPE + VD;
    const size_t qn = (size_t)anh * KVW * QLR;
    const size_t vn = (size_t)anh * VD * HD;
    bf16* qa = (bf16*)dmalloc(qn * 2);
    bf16* va = (bf16*)dmalloc(vn * 2);
    float* tq = (float*)dmalloc((size_t)HD * QLR * 4);
    cudaStream_t bs = nullptr;
    DCHECK(cublasGetStream(c.blas, &bs) == CUBLAS_STATUS_SUCCESS, "absorb_kv_b: cublasGetStream");
    const float one = 1.f, zero = 0.f;
    for (int h = 0; h < anh; h++) {
        const bf16* knope = wkv_b + (size_t)h * KVH * HD;
        const bf16* vh = knope + (size_t)NOPE * HD;
        const bf16* qnope = wq_b + (size_t)h * QKH * QLR;
        const bf16* qrope = qnope + (size_t)NOPE * QLR;
        DCHECK(cublasGemmEx(c.blas, CUBLAS_OP_N, CUBLAS_OP_T, QLR, HD, NOPE, &one, qnope, CUDA_R_16BF, QLR, knope,
                            CUDA_R_16BF, HD, &zero, tq, CUDA_R_32F, QLR, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) ==
                   CUBLAS_STATUS_SUCCESS,
               "absorb_kv_b head %d", h);
        k_f2bf2<<<256, 256, 0, bs>>>(tq, QLR, qa + (size_t)h * KVW * QLR, QLR, HD, QLR);
        DCK(cudaMemcpyAsync(qa + ((size_t)h * KVW + HD) * QLR, qrope, (size_t)RD * QLR * 2,
                            cudaMemcpyDeviceToDevice, bs));
        DCK(cudaMemcpyAsync(va + (size_t)h * VD * HD, vh, (size_t)VD * HD * 2, cudaMemcpyDeviceToDevice, bs));
    }
    DCK(cudaStreamSynchronize(bs));
    dfree(tq, (size_t)HD * QLR * 4);
    if (qabs_w8) {
        out_qabs = quant_bf16_to_linw(qa, anh * KVW, QLR, bs);
        dfree(qa, qn * 2);
    } else {
        out_qabs = LinW{qa, nullptr, nullptr, anh * KVW, QLR};
    }
    out_wv = va;
}

// Per-thread XAlloc callbacks for concurrent N-GPU xload_slice_slabs
static thread_local std::vector<void*> tl_xg_dbuf, tl_xg_hbuf;
static thread_local int tl_xg_touch_threads = 4;
static std::atomic<size_t> g_xg_charged{0};

static void* xg_dev_groups(int, const std::vector<double>&) { return nullptr; }
static void* xg_host_groups(int n) {
    return host_alloc_mapped((size_t)n * GRP_BYTES, nullptr, tl_xg_touch_threads, /*portable=*/false);
}
static void* xg_dev_buf(size_t b, bool zero) {
    void* p = nullptr;
    DCK(cudaMalloc(&p, b));
    if (zero) DCK(cudaMemset(p, 0, b));
    tl_xg_dbuf.push_back(p);
    return p;
}
static void* xg_host_buf(size_t b) {
    void* p = nullptr;
    DCK(cudaHostAlloc(&p, b, cudaHostAllocPortable));
    tl_xg_hbuf.push_back(p);
    return p;
}
static void xg_charge(size_t b) { g_xg_charged.fetch_add(b, std::memory_order_relaxed); }
static void xg_release() {
    for (void* p : tl_xg_dbuf) cudaFree(p);
    for (void* p : tl_xg_hbuf) cudaFreeHost(p);
    tl_xg_dbuf.clear();
    tl_xg_hbuf.clear();
}

// ---------------------------------------------------------------- [hy4-v2] routing dump & non-uniform pool planner

static void dump_route_counts(Engine* E, bool reset_after) {
    if (!E || E->route_dump_path.empty() || E->route_toks == 0) return;
    FILE* f = fopen(E->route_dump_path.c_str(), "ab");
    if (!f) {
        logf_("WARNING hy4-tp: could not open HY4_ROUTE_DUMP=%s (%s)\n", E->route_dump_path.c_str(), strerror(errno));
        return;
    }
    const size_t n_u64 = (size_t)(NL - 1) * NE;
    const size_t nw = fwrite(&E->route_cnt[1][0], sizeof(uint64_t), n_u64, f);
    fclose(f);
    if (nw == n_u64) {
        logf_("hy4-tp: dumped routing counts (%llu tokens) -> %s\n",
              (unsigned long long)E->route_toks, E->route_dump_path.c_str());
    }
    if (reset_after) {
        memset(E->route_cnt, 0, sizeof(E->route_cnt));
        E->route_toks = 0;
    }
}

static bool load_expert_prior(const std::string& path, float out[NL - 1][NE]) {
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) return false;
    const size_t expect = (size_t)(NL - 1) * NE;
    const size_t nr = fread(&out[0][0], sizeof(float), expect, f);
    fclose(f);
    if (nr != expect) return false;
    // Sanitize and normalize each layer so sum_e prior[l][e] == TOPK (16.0)
    for (int li = 0; li < NL - 1; li++) {
        double sum = 0.0;
        for (int e = 0; e < NE; e++) {
            float v = out[li][e];
            if (!std::isfinite(v) || v < 0.f) v = 0.f;
            out[li][e] = v;
            sum += v;
        }
        if (sum > 0.0) {
            const float scale = (float)((double)TOPK / sum);
            for (int e = 0; e < NE; e++) out[li][e] *= scale;
        } else {
            const float u = (float)TOPK / (float)NE;
            for (int e = 0; e < NE; e++) out[li][e] = u;
        }
    }
    return true;
}

// Partition `total_slots` global c.dpool slots across 41 MoE layers:
//   - [0 .. base_slots_total - 1]: permanent per-layer slots (static prior-pinned + permanent base_dyn)
//   - [base_slots_total .. total_slots - 1]: 2 * pfs_cap tail slots (prefill staging ring during prefill,
//                                            borrowed back as extra dynamic LFU slots during decode!)
static void plan_dpool_layout(Engine* E, int total_slots, bool has_prior, const float prior[NL - 1][NE],
                              float static_frac, bool want_pfs) {
    constexpr int NLM = NL - 1;
    E->total_pool_slots = std::max(0, total_slots);
    E->nslots_per_layer = E->total_pool_slots / NLM;
    E->base_slots_total = 0;
    E->pfs_cap = 0;

    for (int l = 1; l < NL; l++) {
        DynLayer& D_ = E->dyn[l];
        D_.n_static = 0;
        D_.base_slots = 0;
        D_.borrow_slots = 0;
        D_.nslots = 0;
        D_.ncold = NE;
        D_.slot_ids.clear();
        D_.h_dslot.assign(NE, -1);
        D_.h_cold_idx.assign(NE, 0);
        std::iota(D_.h_cold_idx.begin(), D_.h_cold_idx.end(), 0);
        D_.cold_e.resize(NE);
        std::iota(D_.cold_e.begin(), D_.cold_e.end(), 0);
        D_.dyn_e.clear();
        D_.pend_e.clear();
        D_.score.assign(NE, 0.f);
        D_.score_fast.assign(NE, 0.f);
        D_.score_slow.assign(NE, 0.f);
        D_.score_t.assign(NE, 0);
        D_.miss_t.assign(NE, -1000000);
        D_.pend_ops.clear();
    }
    if (E->total_pool_slots <= 0) return;

    if (E->all_vram) {
        E->base_slots_total = NLM * NE;
        E->pfs_cap = 0;
        for (int l = 1; l < NL; l++) {
            DynLayer& D_ = E->dyn[l];
            D_.n_static = NE;
            D_.base_slots = NE;
            D_.borrow_slots = 0;
            D_.nslots = NE;
            D_.ncold = 0;
            D_.slot_ids.resize(NE);
            D_.dyn_e.resize(NE);
            D_.pend_e.assign(NE, -1);
            D_.h_cold_idx.assign(NE, -1);
            D_.cold_e.clear();
            const int base = (l - 1) * NE;
            for (int e = 0; e < NE; e++) {
                D_.slot_ids[e] = base + e;
                D_.h_dslot[e] = base + e;
                D_.dyn_e[e] = e;
            }
        }
        return;
    }

    // Build global sorted order of (li, e) by prior probability descending
    struct PairP {
        float p;
        int li;
        int e;
    };
    std::vector<PairP> ranked;
    if (has_prior && static_frac > 0.f) {
        ranked.reserve((size_t)NLM * NE);
        for (int li = 0; li < NLM; li++)
            for (int e = 0; e < NE; e++) ranked.push_back({prior[li][e], li, e});
        std::sort(ranked.begin(), ranked.end(), [](const PairP& a, const PairP& b) {
            if (a.p != b.p) return a.p > b.p;
            return a.li != b.li ? a.li < b.li : a.e < b.e;
        });
    }

    auto calc_static_counts = [&](int base_budget, int out_nstat[NLM], std::vector<uint8_t>& out_mask) {
        for (int li = 0; li < NLM; li++) out_nstat[li] = 0;
        out_mask.assign((size_t)NLM * NE, 0);
        if (!has_prior || static_frac <= 0.f || base_budget <= 0) return;
        const int n_stat_tot = std::min((int)ranked.size(), (int)std::round((double)base_budget * (double)static_frac));
        for (int i = 0; i < n_stat_tot; i++) {
            const auto& pp = ranked[i];
            out_mask[(size_t)pp.li * NE + pp.e] = 1;
            out_nstat[pp.li]++;
        }
    };

    // 2-pass exact sizing of pfs_cap (monotone: pass 2 can only shrink pfs_cap -> grow base_budget -> grow n_static)
    int n_stat[NLM] = {};
    std::vector<uint8_t> stat_mask;
    const int pfs_max = want_pfs ? std::min(NE, E->total_pool_slots / 4) : 0;
    if (pfs_max >= 32) {
        calc_static_counts(E->total_pool_slots - 2 * pfs_max, n_stat, stat_mask);
        int max_ncold = 0;
        for (int li = 0; li < NLM; li++) max_ncold = std::max(max_ncold, NE - n_stat[li]);
        E->pfs_cap = std::min(pfs_max, max_ncold);
    } else {
        E->pfs_cap = 0;
    }
    E->base_slots_total = E->total_pool_slots - 2 * E->pfs_cap;
    calc_static_counts(E->base_slots_total, n_stat, stat_mask);

    // Distribute remaining permanent dynamic slots (base_slots_total - sum(n_stat)) across non-full layers
    int stat_sum = 0;
    for (int li = 0; li < NLM; li++) stat_sum += n_stat[li];
    int dyn_rem = E->base_slots_total - stat_sum;
    int n_bdyn[NLM] = {};
    if (dyn_rem > 0) {
        double cold_mass[NLM] = {};
        double mass_sum = 0.0;
        for (int li = 0; li < NLM; li++) {
            if (n_stat[li] >= NE) continue;
            double m = 0.0;
            if (has_prior) {
                for (int e = 0; e < NE; e++)
                    if (!stat_mask[(size_t)li * NE + e]) m += prior[li][e];
            } else {
                m = (double)(NE - n_stat[li]);
            }
            cold_mass[li] = std::max(m, 1e-4);
            mass_sum += cold_mass[li];
        }
        int assigned = 0;
        for (int li = 0; li < NLM; li++) {
            if (n_stat[li] >= NE || mass_sum <= 0.0) continue;
            const int cap = NE - n_stat[li];
            n_bdyn[li] = std::min(cap, (int)std::floor((double)dyn_rem * cold_mass[li] / mass_sum));
            assigned += n_bdyn[li];
        }
        // Assign leftover slots round-robin to layers with highest remaining capacity
        for (int pass = 0; assigned < dyn_rem && pass < NE; pass++) {
            bool prog = false;
            for (int li = 0; li < NLM && assigned < dyn_rem; li++) {
                if (n_stat[li] + n_bdyn[li] < NE) {
                    n_bdyn[li]++;
                    assigned++;
                    prog = true;
                }
            }
            if (!prog) break;
        }
    }

    // Assign permanent global slot IDs [0 .. base_slots_total - 1]
    int gcur = 0;
    for (int li = 0; li < NLM; li++) {
        DynLayer& D_ = E->dyn[li + 1];
        D_.n_static = n_stat[li];
        D_.base_slots = n_stat[li] + n_bdyn[li];
        D_.slot_ids.reserve(D_.base_slots + 32);
        D_.dyn_e.reserve(D_.base_slots + 32);
        D_.h_dslot.assign(NE, -1);
        D_.h_cold_idx.assign(NE, -1);
        D_.cold_e.clear();

        // Populate static slots [0 .. n_static-1] in ascending expert order
        for (int e = 0; e < NE; e++) {
            if (stat_mask[(size_t)li * NE + e]) {
                const int gs = gcur++;
                D_.slot_ids.push_back(gs);
                D_.dyn_e.push_back(e);
                D_.h_dslot[e] = gs;
            } else {
                D_.h_cold_idx[e] = (int)D_.cold_e.size();
                D_.cold_e.push_back(e);
            }
        }
        D_.ncold = (int)D_.cold_e.size();
        // Populate permanent dynamic slots [n_static .. base_slots-1]
        for (int k = 0; k < n_bdyn[li]; k++) {
            D_.slot_ids.push_back(gcur++);
            D_.dyn_e.push_back(-1);
        }
        // Seed initial LFU scores softly from prior so decode eviction respects routing skew
        if (has_prior) {
            for (int e = 0; e < NE; e++) {
                D_.score[e] = prior[li][e];
                D_.score_fast[e] = prior[li][e];
                D_.score_slow[e] = prior[li][e];
            }
        }
    }
    DCHECK(gcur == E->base_slots_total, "plan_dpool_layout: gcur %d != base_slots_total %d", gcur, E->base_slots_total);

    // Lend tail slots [base_slots_total .. total_pool_slots - 1] to non-full layers for decode LFU!
    const int borrow_tot = E->total_pool_slots - E->base_slots_total;
    int bcur = E->base_slots_total;
    for (int pass = 0; bcur < E->total_pool_slots && pass < NE; pass++) {
        bool prog = false;
        for (int li = 0; li < NLM && bcur < E->total_pool_slots; li++) {
            DynLayer& D_ = E->dyn[li + 1];
            if ((int)D_.slot_ids.size() < NE) {
                D_.slot_ids.push_back(bcur++);
                D_.dyn_e.push_back(-1);
                D_.borrow_slots++;
                prog = true;
            }
        }
        if (!prog) break;
    }
    (void)borrow_tot;

    for (int l = 1; l < NL; l++) {
        DynLayer& D_ = E->dyn[l];
        D_.nslots = (int)D_.slot_ids.size();
        D_.pend_e.assign(D_.nslots, -1);
    }
}

// ---------------------------------------------------------------- create() & memory management

Engine* create(const Options& opt) {
    auto t0 = clk::now();
    Engine* E = new Engine();
    E->o = opt;
    if (E->o.ckpt.empty() && getenv("HY4_CKPT")) E->o.ckpt = getenv("HY4_CKPT");
    DCHECK(E->o.gguf_model.empty(), "hy4-tp: GGUF checkpoints are not supported; pass --ckpt <dir>");
    DCHECK(!E->o.ckpt.empty(), "hy4-tp: pass --ckpt <dir> (or set HY4_CKPT)");
    E->o.chunk = std::max(MAXR + 1, E->o.chunk);
    E->lk_min = getenv("HY4_LOOKUP") ? std::max(0, atoi(getenv("HY4_LOOKUP"))) : 6;
    if (const char* s = getenv("HY4_AR_EARLY"); s && *s) E->ar_early = (atoi(s) != 0);
    if (const char* s = getenv("HY4_DUAL_EMA"); s && *s) E->dual_ema = (atoi(s) != 0);
    if (const char* s = getenv("HY4_BG_BOUND"); s && *s) E->bg_bound = (atoi(s) != 0);
    if (const char* s = getenv("HY4_ADMIT_STEP_CAP"); s && *s) E->admit_step_cap = std::clamp(atoi(s), 1, NL * 2);
    if (const char* s = getenv("HY4_KV_BIG_STAGE"); s && *s) E->kv_big_stage = (atoi(s) != 0);
    if (const char* s = getenv("HY4_DF_OPT"); s && *s) E->df_opt = (atoi(s) != 0);
    if (const char* s = getenv("HY4_PF_WARM"); s && *s) E->pf_warm = (atoi(s) != 0);
    if (const char* s = getenv("HY4_CP_STEP"); s && *s) {
        const int v = atoi(s);
        E->cp_step = (v <= 0) ? 0 : std::max(4096, (v / 1024) * 1024);
    }

    // 1. Open safetensors index
    {
        Json ix = Json::parse(rd_file(E->o.ckpt + "/model.safetensors.index.json"));
        std::vector<std::string> files;
        std::map<std::string, std::set<std::string>> names;
        for (auto& kv : ix["weight_map"].obj) {
            const std::string& fn = kv.second.str;
            if (std::find(files.begin(), files.end(), fn) == files.end()) files.push_back(fn);
            names[fn].insert(kv.first);
        }
        DCHECK(!files.empty(), "empty weight_map in %s", E->o.ckpt.c_str());
        std::stable_partition(files.begin(), files.end(), [](const std::string& f) { return f.rfind("q_", 0) != 0; });
        for (auto& fn : files) E->stf.open(E->o.ckpt + "/" + fn, &names[fn]);
        logf_("hy4-tp: %zu shards opened, %zu tensors\n", files.size(), ix["weight_map"].obj.size());
    }
    SafeTensors& st = E->stf;

    // 2. Discover visible GPUs & build arbitrary N-GPU TP plan
    int ndev = 0;
    DCK(cudaGetDeviceCount(&ndev));
    DCHECK(ndev >= 1, "hy4-tp: no CUDA devices found");
    int ngpu = std::min(ndev, NGRP);
    if (const char* tp_env = getenv("HY4_TP"); tp_env && *tp_env) {
        int req = atoi(tp_env);
        DCHECK(req >= 1 && req <= ndev && req <= NGRP, "HY4_TP=%d invalid (ndev=%d, max=%d)", req, ndev, NGRP);
        ngpu = req;
    }
    E->plan = build_tp_plan(ngpu);
    print_tp_plan(E->plan);

    for (int r = 0; r < HY4_MAX_GPUS; r++)
        for (int t = 0; t < NMTAG; t++) g_vram_bytes[r][t].store(0, std::memory_order_relaxed);

    if (const char* gs = getenv("HY4_GRAPH"); gs && *gs) E->graphs_on = (atoi(gs) != 0);
    if (const char* pl = getenv("HY4_PREFILL_LEGACY"); pl && *pl) E->pf_legacy = (atoi(pl) != 0);
    if (const char* pb = getenv("HY4_PFS_BORROW_MIN_N"); pb && *pb) E->pfs_borrow_min_n = std::max(MAXR + 1, atoi(pb));
    if (const char* pm = getenv("HY4_PFS_MIN_N"); pm && *pm) E->pfs_min_n = std::max(MAXR + 1, atoi(pm));
    if (const char* da = getenv("HY4_DFLY_ADAPT"); da && *da) E->dfly_adapt = (atoi(da) != 0);
    if (const char* rd = getenv("HY4_ROUTE_DUMP"); rd && *rd) E->route_dump_path = rd;
    E->idx_shard = (ngpu > 1);
    if (const char* is = getenv("HY4_IDX_SHARD"); is && *is) E->idx_shard = (ngpu > 1) && (atoi(is) != 0);

    // 3. Decide DSA KV placement: VRAM vs ONE shared pinned mapped host-RAM table
    {
        if (E->o.kv_ram >= 0) E->kv_in_ram = (E->o.kv_ram != 0);
        else if (const char* kv = getenv("HY4_KV"); kv && *kv)
            E->kv_in_ram = (strcmp(kv, "ram") == 0 || strcmp(kv, "RAM") == 0 || atoi(kv) != 0);
        else
            E->kv_in_ram = (E->o.maxctx > 65536);
        if (E->kv_in_ram) {
            const double active_gib = (double)12 * E->o.maxctx * KVW * 2 / 1073741824.0;
            logf_("hy4-tp: shared host-RAM DSA KV (ctx %d -> %.2f GiB total across all %d GPUs, hybrid VRAM staging)\n",
                  E->o.maxctx, active_gib, ngpu);
        }
        // Warn early if RLIMIT_MEMLOCK is smaller than expected pinned host RAM (experts + active KV).
        const size_t est_kv_pin = E->kv_in_ram ? ((size_t)12 * (size_t)E->o.maxctx * KVW * 2 + (size_t)1ULL << 30) : 0ULL;
        const size_t est_exp_pin = (ngpu >= 12) ? 0ULL : (size_t)100ULL << 30;
        if (est_kv_pin + est_exp_pin > 0) warn_if_low_memlock(est_kv_pin + est_exp_pin);
    }

    // 4. Initialize worker pool & collectives
    E->pool.init(E->plan);
    E->comm.init(E->plan, E->o.chunk, E->o.cpu_threads);
    E->R.resize(ngpu);

    // Allocate shared host-RAM DSA KV once before per-rank setup maps it
    if (E->kv_in_ram) {
        const size_t bytes_l = (size_t)E->o.maxctx * KVW * 2;
        const int touch_th = std::min(16, E->plan.hw_threads);
        for (int l = 0; l < NL; l++) {
            if (!is_dsa(l)) continue;
            E->h_kvw[l] = (bf16*)host_alloc_mapped(bytes_l, nullptr, touch_th);
            E->host_kv_bytes += bytes_l;
        }
    }
    // Allocate shared pinned host-RAM mirror of DSA x_ik for multi-GPU query-sharded prefill indexer
    if (E->idx_shard) {
        const size_t ik_rows = (size_t)(E->o.maxctx + ICR - 1) / ICR;
        const size_t ik_bytes = ik_rows * IDIM * 2;
        const int touch_th = std::min(16, E->plan.hw_threads);
        int n_dsa = 0;
        for (int l = 0; l < NL; l++) {
            if (!is_dsa(l)) continue;
            E->h_x_ik[l] = (bf16*)host_alloc_mapped(ik_bytes, nullptr, touch_th, /*portable=*/true);
            n_dsa++;
        }
        logf_("hy4-tp: query-sharded DSA indexer ON (%d GPUs, host mirror %.2f GiB, %.0f MiB/GPU staging)\n",
              ngpu, (double)n_dsa * (double)ik_bytes / 1073741824.0, (double)ik_bytes / 1048576.0);
    }

    // Check Engram presence & initialize shared Engram host metadata
    E->eg_on = !getenv("HY4_NOENGRAM") &&
               st.has("model.layers." + std::to_string(EG_LAYERS[0]) +
                      ".engram_layer.multi_head_embedding.embedding.weight");
    if (E->eg_on) {
        load_hash(E);
        for (int li = 0; li < EG_NL; li++) {
            const int l = EG_LAYERS[li];
            const std::string egp = "model.layers." + std::to_string(l) + ".engram_layer.";
            const TensorInfo& tab = st.get(egp + "multi_head_embedding.embedding.weight");
            DCHECK((tab.dtype == "BF16" || tab.dtype == "I8") && tab.shape.size() == 2 && tab.shape[1] == EG_HD,
                   "engram: layer %d bad table", l);
            EgShared& EG = E->eg[li];
            EG.is_i8 = (tab.dtype == "I8");
            EG.tab = tab.data;
            EG.tab_bytes = tab.nbytes;
            EG.rows = tab.shape[0];
            int64_t psum = 0;
            for (int o = 0; o < EG_NS; o++)
                for (int h = 0; h < EG_ROWS; h++) psum += EG_HEAD_VOCAB[li][o][h];
            DCHECK(psum == EG.rows, "engram: layer %d primes sum %lld != %lld", l, (long long)psum, (long long)EG.rows);
            if (E->o.engram_ram == 0) {
                const uintptr_t a0 = (uintptr_t)tab.data & ~(uintptr_t)4095;
                madvise((void*)a0, (size_t)((uintptr_t)tab.data + tab.nbytes - a0), MADV_RANDOM);
            }
            const std::string scn = egp + "multi_head_embedding.embedding.weight_scale";
            if (EG.is_i8 && st.has(scn)) {
                const TensorInfo& sct = st.get(scn);
                DCHECK(sct.dtype == "BF16" && sct.shape.size() == 1 && sct.shape[0] == EG.rows,
                       "engram: bad scale tensor %s", scn.c_str());
                EG.tscale = (const bf16*)sct.data;
                EG.tscale_bytes = sct.nbytes;
                if (E->o.engram_ram == 0) {
                    const uintptr_t s0 = (uintptr_t)sct.data & ~(uintptr_t)4095;
                    madvise((void*)s0, (size_t)((uintptr_t)sct.data + sct.nbytes - s0), MADV_RANDOM);
                }
                EG.use_scale = (getenv("HY4_ENGRAM_SCALE") != nullptr);
            }
            const size_t sb = (size_t)EG_SUB * EG_NS * EG_ROWS * EG_HD * (EG.is_i8 ? 1 : 2);
            DCK(cudaHostAlloc(&EG.h_stage, sb, cudaHostAllocPortable));
            DCK(cudaHostAlloc((void**)&EG.h_live, EG_SUB, cudaHostAllocPortable));
            if (EG.tscale) {
                DCK(cudaHostAlloc((void**)&EG.h_sstage, (size_t)EG_SUB * EG_NS * EG_ROWS * 2, cudaHostAllocPortable));
            }
        }
    }

    // On-the-fly RoPE inverse frequencies (256 bytes total instead of 537 MB/GPU at 1M context!)
    float rope_fr[2][32];
    rope_inv_freqs(0, rope_fr[0]);
    rope_inv_freqs(1, rope_fr[1]);

    // Host embeddings & shared prefill/decode pinned host arrays
    {
        const TensorInfo& em = st.get("model.embed_tokens.weight");
        DCHECK(em.dtype == "BF16" && em.nbytes == (size_t)V * D * 2, "embed_tokens must be BF16 [%d][%d]", V, D);
        E->embed = (const bf16*)em.data;
        DCK(cudaHostAlloc(&E->h_emb, (size_t)E->o.chunk * D * 2, cudaHostAllocPortable));
        DCK(cudaHostAlloc(&E->h_rope3, (size_t)E->o.chunk * 3 * 4, cudaHostAllocPortable));
        DCK(cudaHostAlloc(&E->h_pids, (size_t)E->o.chunk * TOPK * 4, cudaHostAllocPortable));
        DCK(cudaHostAlloc(&E->h_rw, (size_t)E->o.chunk * TOPK * 4, cudaHostAllocPortable));
        DCK(cudaHostAlloc(&E->h_rows, (size_t)E->o.chunk * TOPK * 4, cudaHostAllocPortable));
        DCK(cudaHostAlloc(&E->h_wts, (size_t)E->o.chunk * TOPK * 4, cudaHostAllocPortable));
        DCK(cudaHostAlloc(&E->h_samp_tok, (size_t)MAXR * 4, cudaHostAllocPortable));
        DCK(cudaHostAlloc(&E->h_emit, (size_t)(MAXR + 2) * 4, cudaHostAllocPortable));
        for (int l = 1; l < NL; l++) {
            DCK(cudaHostAlloc(&E->h_dec_rids[l], (size_t)MAXR * TOPK * 4, cudaHostAllocPortable));
            DCK(cudaHostAlloc(&E->h_dec_rw[l], (size_t)MAXR * TOPK * 4, cudaHostAllocPortable));
        }
        DCK(cudaHostAlloc(&E->h_cpu_xl, (size_t)MAXR * ELAT * 2, cudaHostAllocPortable));
        DCK(cudaHostAlloc(&E->h_cpu_aol, (size_t)MAXR * ELAT * 4, cudaHostAllocPortable));
        E->dfly_on = (E->o.dspark != 0) &&
                     (st.has("model.dfly_layers.0.self_attn.q_a_proj.weight") ||
                      st.has("model.dfly_layers.0.self_attn.q_a_proj.weight_packed"));
        if (E->dfly_on) {
            DCK(cudaHostAlloc(&E->dfly_h_emb, (size_t)DFLY_QW * D * 2, cudaHostAllocPortable));
            E->dfly_mask_emb.resize(D);
            memcpy(E->dfly_mask_emb.data(), E->embed + (size_t)DFLY_MASK_ID * D, (size_t)D * 2);
        }
    }

    // 5. Parallel per-rank initialization: streams, workspaces, non-expert weights, KV/indexer, head
    const bool is_v2_w8_trunk = st.has("model.layers.0.self_attn.q_a_proj.weight_packed");
    bool qabs_w8 = is_v2_w8_trunk;
    if (const char* qs = getenv("HY4_QABS_W8"); qs && *qs) qabs_w8 = (atoi(qs) != 0);
    logf_("hy4-tp: checkpoint trunk format = %s (q_abs=%s)\n",
          is_v2_w8_trunk ? "Full-W8A16 (v2)" : "BF16 (v1)", qabs_w8 ? "W8A16" : "BF16");

    const int C = E->o.chunk;
    E->pool.run([&](int rank) {
        RankState& c = E->R[rank];
        c.rank = rank;
        c.rp = E->plan.r[rank];
        c.dev = c.rp.dev;
        DCK(cudaSetDevice(c.dev));
        xq8_init_device();
        const int max_gemm_k = std::max({D, ELAT, c.rp.d_inter, c.rp.swa_nh * VD});
        xq8_reserve_gemm_ws(c.dev, C, max_gemm_k);

        DCK(cudaStreamCreateWithFlags(&c.st, cudaStreamNonBlocking));
        DCK(cudaStreamCreateWithFlags(&c.st2, cudaStreamNonBlocking));
        DCK(cudaStreamCreateWithFlags(&c.cp, cudaStreamNonBlocking));
        DCHECK(cublasCreate(&c.blas) == CUBLAS_STATUS_SUCCESS, "cublasCreate rank %d", rank);
        DCHECK(cublasSetStream(c.blas, c.st) == CUBLAS_STATUS_SUCCESS, "cublasSetStream rank %d", rank);
        tl_mtag = MT_WS;
        c.blas_ws_bytes = (size_t)32 * 1024 * 1024;
        c.blas_ws = dmalloc(c.blas_ws_bytes);
        DCHECK(cublasSetWorkspace(c.blas, c.blas_ws, c.blas_ws_bytes) == CUBLAS_STATUS_SUCCESS,
               "cublasSetWorkspace rank %d", rank);
        DCK(cudaEventCreateWithFlags(&c.ev_s0, cudaEventDisableTiming));
        DCK(cudaEventCreateWithFlags(&c.ev_s1, cudaEventDisableTiming));
        DCK(cudaEventCreateWithFlags(&c.ev_xl_ready, cudaEventDisableTiming));
        for (int li = 0; li < EG_NL; li++) {
            DCK(cudaEventCreateWithFlags(&c.ev_eg[li], cudaEventDisableTiming));
            DCK(cudaEventRecord(c.ev_eg[li], c.st));
        }
        for (int i = 0; i < NST; i++) {
            DCK(cudaEventCreateWithFlags(&c.st_rdy[i], cudaEventDisableTiming));
            DCK(cudaEventCreateWithFlags(&c.st_free[i], cudaEventDisableTiming));
            DCK(cudaEventRecord(c.st_free[i], c.st));
        }
        for (int i = 0; i < 2; i++) {
            DCK(cudaEventCreateWithFlags(&c.pfs_rdy[i], cudaEventDisableTiming));
            DCK(cudaEventCreateWithFlags(&c.pfs_free[i], cudaEventDisableTiming));
            DCK(cudaEventRecord(c.pfs_rdy[i], c.st));
            DCK(cudaEventRecord(c.pfs_free[i], c.st));
        }
        for (int l = 0; l < NL; l++) DCK(cudaEventCreateWithFlags(&c.ev_adm[l], cudaEventDisableTiming));

        // Configure shared memory attributes for attention kernels
        DCK(cudaFuncSetAttribute(k_attn, cudaFuncAttributeMaxDynamicSharedMemorySize, AT_SMEM));
        DCK(cudaFuncSetAttribute(k_attn_s, cudaFuncAttributeMaxDynamicSharedMemorySize, AT_SMEM));
        DCK(cudaFuncSetAttribute(k_attn_s, cudaFuncAttributePreferredSharedMemoryCarveout,
                                 cudaSharedmemCarveoutMaxShared));
        DCK(cudaFuncSetAttribute(k_attn_tc2_hy4, cudaFuncAttributeMaxDynamicSharedMemorySize, HY4_TC_SMEM));

        // Workspaces
        tl_mtag = MT_WS;
        const int anh_max = std::max(c.rp.dsa_nh, c.rp.swa_nh);
        c.h = (float*)dmalloc((size_t)C * HC * D * 4);
        c.x = (float*)dmalloc((size_t)C * D * 4);
        c.ao = (float*)dmalloc((size_t)C * D * 4);
        c.qr = (float*)dmalloc((size_t)C * QLR * 4);
        c.mix = (float*)dmalloc((size_t)C * NMIX * 4);
        c.ss = (float*)dmalloc((size_t)C * 4);
        c.apre = (float*)dmalloc((size_t)C * HC * 4);
        c.apost = (float*)dmalloc((size_t)C * HC * 4);
        c.acomb = (float*)dmalloc((size_t)C * HC * HC * 4);
        c.fpre = (float*)dmalloc((size_t)C * HC * 4);
        c.fpost = (float*)dmalloc((size_t)C * HC * 4);
        c.fcomb = (float*)dmalloc((size_t)C * HC * HC * 4);
        c.hpre = (float*)dmalloc((size_t)C * HC * 4);
        c.pre = (float*)dmalloc((size_t)C * HC * 4);
        c.ones = (float*)dmalloc((size_t)C * 4);
        k_fill_f32<<<cdiv(C, 256), 256, 0, c.st>>>(c.ones, 1.f, (size_t)C);
        c.head_x = (float*)dmalloc((size_t)MAXR * D * 4);

        // Size phase scratch to cover attention, dense MLP, Engram, DSA indexer, and MoE prefill
        const int sq = std::min(ATT_SQ, C);
        const size_t att_b = (size_t)sq * anh_max * (KVW + HD + VD) * 4;
        const size_t dns_b = (size_t)sq * 3 * c.rp.d_inter * 4;
        const size_t eg_b = (size_t)EG_SUB * (EG_DIM + (HC + 1) * D) * 4;
        const size_t idx_b = (size_t)2048 * IDIM * 4 + 3 * (size_t)(2048 + ICR) * IDIM * 4 +
                             (size_t)std::max(1, E->o.maxctx / ICR) * 4 + (size_t)IH * IDIM * 16 + 65536;
        const size_t moe_loop_b = (size_t)C * (ELAT * 4 + ELAT * 4 + 2 * c.rp.e_inter * 4 +
                                               c.rp.e_inter * 4 + c.rp.e_inter * 2 + ELAT * 2) + 4096;
        const size_t moe_grp_b = (size_t)C * (ELAT * 4 + ELAT * 2 +
                                              std::max((size_t)ELAT * 4 + 3 * (size_t)c.rp.sh_inter * 4,
                                                       (size_t)TOPK * (size_t)c.rp.e_inter * 2)) + 8192;
        const size_t moe_up_b = (size_t)C * (ELAT + D) * 4 + 4096;
        c.phase_bytes = std::max({att_b, dns_b, eg_b, idx_b, moe_loop_b, moe_grp_b, moe_up_b});
        c.phase = (char*)dmalloc(c.phase_bytes);

        c.deq_elems = (size_t)16 * 1024 * 1024;  // 32 MB BF16 activation/widen scratch (fits 4096 x 3072)
        c.deq = (bf16*)dmalloc(c.deq_elems * 2);
        c.w8_x_elems = (size_t)MAXR * (size_t)std::max({8192, c.rp.d_inter, 2 * D, c.rp.swa_nh * VD});
        c.w8_x1 = (bf16*)dmalloc(c.w8_x_elems * 2);
        c.w8_x2 = (bf16*)dmalloc(c.w8_x_elems * 2);
        c.xb = (bf16*)dmalloc((size_t)C * ELAT * 2);
        c.sel = (int*)dmalloc((size_t)C * ITOPK * 4);
        if (E->idx_shard) {
            const size_t ik_rows = (size_t)(E->o.maxctx + ICR - 1) / ICR;
            c.ik_buf = (bf16*)dmalloc(ik_rows * IDIM * 2);
        }
        c.kvs = (bf16*)dmalloc((size_t)(WIN + C) * KVW * 2);
        c.part = (float*)dmalloc((size_t)MAXR * anh_max * 32 * (HD + 2) * 4);
        c.rows = (int*)dmalloc((size_t)C * TOPK * 4);
        c.rwt = (float*)dmalloc((size_t)C * TOPK * 4);
        c.d_emb = (bf16*)dmalloc((size_t)C * D * 2);
        c.d_rope3 = (int*)dmalloc((size_t)C * 3 * 4);

        if (E->kv_in_ram) {
            c.kv_stage = (bf16*)dmalloc((size_t)KV_STAGE_ROWS * KVW * 2);
            c.kv_cur = (bf16*)dmalloc((size_t)C * KVW * 2);
            c.kv_ht_k = (int*)dmalloc((size_t)KV_HT_SIZE * 4);
            c.kv_ht_v = (int*)dmalloc((size_t)KV_HT_SIZE * 4);
            c.kv_uniq = (int*)dmalloc((size_t)KV_STAGE_ROWS * 4);
            c.kv_sel = (int*)dmalloc((size_t)std::max(KV_STAGE_MS, MAXR) * DFLY_LDSL * 4);
            c.kv_stat = (int*)dmalloc(8);
            DCK(cudaHostAlloc(&c.h_kv_stat, 8, cudaHostAllocPortable));
        }

        for (int i = 0; i < NST; i++) c.stage[i] = (uint8_t*)dmalloc(c.rp.sl_bytes);
        c.pf_jobs_cap = NE + (C * TOPK) / PF_TILE_ROWS + 16;
        c.d_pf_jobs = (PfMoeJob*)dmalloc((size_t)c.pf_jobs_cap * sizeof(PfMoeJob));
        DCK(cudaHostAlloc(&c.h_pf_jobs, (size_t)(NL - 1) * (size_t)c.pf_jobs_cap * sizeof(PfMoeJob),
                          cudaHostAllocPortable));

        // Decode Q8 scratch
        c.q8.lat32 = (float*)dmalloc((size_t)MAXR * ELAT * 4);
        c.q8.xl = (bf16*)dmalloc((size_t)MAXR * ELAT * 2);
        c.q8.act = (bf16*)dmalloc((size_t)MAXR * TOPK * c.rp.e_inter * 2);
        c.q8.ychoice = (float*)dmalloc((size_t)MAXR * TOPK * ELAT * 4);
        c.q8.aol = (float*)dmalloc((size_t)MAXR * ELAT * 4);
        c.q8.up = (float*)dmalloc((size_t)MAXR * D * 4);
        c.q8.d_shg = (float*)dmalloc((size_t)MAXR * 3 * c.rp.sh_inter * 4);
        c.q8.d_shy = (float*)dmalloc((size_t)MAXR * D * 4);
        c.q8.logits = (float*)dmalloc((size_t)MAXR * NE * 4);
        c.q8.rids = (int*)dmalloc((size_t)MAXR * TOPK * 4);
        c.q8.rw = (float*)dmalloc((size_t)MAXR * TOPK * 4);
        c.q8.d_nuniq = (int*)dmalloc(4);
        c.q8.d_uexp = (int*)dmalloc((size_t)MAXR * TOPK * 4);
        c.q8.d_ucnt = (int*)dmalloc((size_t)MAXR * TOPK * 4);
        c.q8.d_uchoice = (int*)dmalloc((size_t)MAXR * TOPK * MAXR * 4);
        c.q8.d_ucpu = (uint8_t*)dmalloc((size_t)MAXR * TOPK);
        c.q8.d_cpu_aol = (float*)dmalloc((size_t)MAXR * ELAT * 4);

        // On-the-fly RoPE inverse frequencies (128 bytes x 2)
        for (int k = 0; k < 2; k++) {
            c.rope_inv[k] = (float*)dmalloc(32 * sizeof(float));
            DCK(cudaMemcpy(c.rope_inv[k], rope_fr[k], 32 * sizeof(float), cudaMemcpyHostToDevice));
        }

        // Load all 42 layers' non-expert weights + KV/indexer caches
        auto t2 = [&](const std::string& nm, int n0, int n1) -> const TensorInfo& {
            const TensorInfo& t = st.get(nm);
            DCHECK(t.shape.size() == 2 && t.shape[0] == n0 && t.shape[1] == n1,
                   "%s: bad shape (expected [%d,%d])", nm.c_str(), n0, n1);
            return t;
        };
        auto t1 = [&](const std::string& nm, int n0) -> const TensorInfo& {
            const TensorInfo& t = st.get(nm);
            DCHECK(t.shape.size() == 1 && t.shape[0] == n0, "%s: bad shape (expected [%d])", nm.c_str(), n0);
            return t;
        };

        for (int l = 0; l < NL; l++) {
            RankLayer& W = c.L[l];
            W.lid = l;
            const bool dsa = is_dsa(l);
            const int full_nh = dsa ? NH : SWA_NH;
            const int h0 = dsa ? c.rp.dsa_h0 : c.rp.swa_h0;
            const int anh = dsa ? c.rp.dsa_nh : c.rp.swa_nh;
            W.anh = anh;
            const std::string mp = "model.layers." + std::to_string(l) + ".";
            const std::string sa = mp + "self_attn.";
            const std::string ml = mp + "mlp.";

            tl_mtag = MT_WT;
            W.a_wq_a = up_linw_rows(st, sa + "q_a_proj", QLR, D, c.st);
            W.a_wkv_a = up_linw_rows(st, sa + "kv_a_proj_with_mqa", KVW, D, c.st);
            {
                const bf16* qb_tmp = up_bf16_rows(t2(sa + "q_b_proj.weight", full_nh * QKHD, QLR),
                                                  h0 * QKHD, anh * QKHD);
                const bf16* kvb_tmp = up_bf16_rows(t2(sa + "kv_b_proj.weight", full_nh * (NOPE + VD), HD),
                                                   h0 * (NOPE + VD), anh * (NOPE + VD));
                absorb_kv_b_slice(c, qb_tmp, kvb_tmp, anh, W.a_wq_abs, W.a_wv, qabs_w8);
                dfree((void*)qb_tmp, (size_t)anh * QKHD * QLR * 2);
                dfree((void*)kvb_tmp, (size_t)anh * (NOPE + VD) * HD * 2);
            }
            W.a_wgate = up_linw_rows(st, sa + "linear_gate", full_nh * VD, D, c.st, h0 * VD, anh * VD);
            W.a_wo = up_linw_cols(st, sa + "o_proj", D, full_nh * VD, h0 * VD, anh * VD, c.st);
            W.a_qnorm = up_f32(t1(sa + "q_a_layernorm.weight", QLR));
            W.a_kvnorm = up_f32(t1(sa + "kv_a_layernorm.weight", HD));
            W.a_onorm = up_f32(t1(sa + "post_proj_norm.weight", D));
            W.a_sink = up_f32(t1(sa + "learnable_sink_param", full_nh), h0, anh);

            W.attn_norm = up_f32(t1(mp + "input_layernorm.weight", D));
            W.ffn_norm = up_f32(t1(mp + "post_attention_layernorm.weight", D));
            const char* hk[2] = {"attn", "mlp"};
            for (int i = 0; i < 2; i++) {
                const std::string hp = mp + "hc_" + hk[i] + "_layer.hc_pre.hc_";
                W.hc_fn[i] = up_f32(t2(hp + "fn", NMIX, HC * D));
                W.hc_scale[i] = up_f32(t1(hp + "scale", HC_NSC));
                W.hc_base[i] = up_f32(t1(hp + "base", NMIX));
            }

            if (is_dense(l)) {
                W.m_d_gate = up_linw_rows(st, ml + "gate_proj", DINTER, D, c.st, c.rp.d_i0, c.rp.d_inter);
                W.m_d_up = up_linw_rows(st, ml + "up_proj", DINTER, D, c.st, c.rp.d_i0, c.rp.d_inter);
                W.m_d_down = up_linw_cols(st, ml + "down_proj", D, DINTER, c.rp.d_i0, c.rp.d_inter, c.st);
                W.m_d_norm = up_f32(t1(ml + "post_fc2_norm.weight", D));
            } else {
                W.m_gate = up_bf16_rows(t2(ml + "gate.weight", NE, D));
                W.m_gate_b = up_f32(t1(ml + "gate.e_score_correction_bias", NE));
                W.m_sh_gate = up_linw_rows(st, ml + "shared_experts.gate_proj", INTER, D, c.st,
                                           c.rp.sh_i0, c.rp.sh_inter);
                W.m_sh_up = up_linw_rows(st, ml + "shared_experts.up_proj", INTER, D, c.st,
                                         c.rp.sh_i0, c.rp.sh_inter);
                W.m_sh_down = up_linw_cols(st, ml + "shared_experts.down_proj", D, INTER,
                                           c.rp.sh_i0, c.rp.sh_inter, c.st);
                W.m_xl_down = up_linw_rows(st, ml + "routed_expert_down_proj", ELAT, D, c.st);
                W.m_xl_up = up_linw_rows(st, ml + "routed_expert_up_proj", D, ELAT, c.st);
                W.m_cnorm = up_f32(t1(ml + "combine_output_norm.weight", D));
                W.d_dslot = (int*)dmalloc(NE * 4);
                DCK(cudaMemset(W.d_dslot, 0xff, NE * 4));
            }

            // DSA Indexer weights + cache: query projections replicated when idx_shard is active;
            // token-key pooling + persistent x_ik/x_tail owned by rank == plan.idx_owner[l].
            if (dsa && (E->plan.idx_owner[l] == rank || E->idx_shard)) {
                tl_mtag = MT_WT;
                W.x_wq = up_bf16_rows(t2(sa + "compressed_indexer.query_projection.weight", IH * IDIM, QLR));
                W.x_wproj = up_bf16_rows(t2(sa + "compressed_indexer.head_weight_projection.weight", IH, D));
            }
            if (dsa && E->plan.idx_owner[l] == rank) {
                tl_mtag = MT_WT;
                W.x_wk_tok = up_bf16_rows(t2(sa + "compressed_indexer.token_key_projection.weight", IDIM, D));
                W.x_knorm_tok = up_f32(t1(sa + "compressed_indexer.token_key_norm.weight", IDIM));
                W.x_knorm = up_f32(t1(sa + "compressed_indexer.key_norm.weight", IDIM));
                W.x_kv = up_f32(t2(sa + "compressed_indexer.key_value_projection.weight", IDIM, IDIM));
                W.x_kgate = up_f32(t2(sa + "compressed_indexer.key_gate_projection.weight", IDIM, IDIM));
                W.x_ape = up_f32(t2(sa + "compressed_indexer.intra_group_ape", ICR, IDIM));
                tl_mtag = MT_KV;
                const size_t ik_rows = (size_t)(E->o.maxctx + ICR - 1) / ICR;
                W.x_ik = (bf16*)dmalloc(ik_rows * IDIM * 2);
                DCK(cudaMemset(W.x_ik, 0, ik_rows * IDIM * 2));
                W.x_tail = (bf16*)dmalloc((size_t)XTAIL_RING * IDIM * 2);
                DCK(cudaMemset(W.x_tail, 0, (size_t)XTAIL_RING * IDIM * 2));
                W.x_tail_snap = (bf16*)dmalloc((size_t)XTAIL_RING * IDIM * 2);
                DCK(cudaMemset(W.x_tail_snap, 0, (size_t)XTAIL_RING * IDIM * 2));
            }
            if (E->dfly_on && dfly_target_slot(l) >= 0) {
                tl_mtag = MT_DFLY;
                W.x_ver_sel = (int*)dmalloc((size_t)MAXR * ITOPK * 4);
                DCK(cudaMemset(W.x_ver_sel, 0xff, (size_t)MAXR * ITOPK * 4));
            }

            // Engram projections (replicated on the 4 Engram layers: ~47 MB/layer)
            if (E->eg_on && is_engram(l)) {
                tl_mtag = MT_WT;
                const int li = eg_slot(l);
                const std::string egp = mp + "engram_layer.";
                std::vector<float> hn((size_t)EG_NS * EG_ROWS * EG_HD);
                for (int j = 0; j < EG_NS * EG_ROWS; j++) {
                    const TensorInfo& t = t1(egp + "lookup_per_head_norms." + std::to_string(j) + ".weight", EG_HD);
                    const uint16_t* a = (const uint16_t*)t.data;
                    for (int d = 0; d < EG_HD; d++) {
                        const uint32_t u = (uint32_t)a[d] << 16;
                        memcpy(&hn[(size_t)j * EG_HD + d], &u, 4);
                    }
                }
                W.e_hnorm = (float*)dmalloc(hn.size() * 4);
                DCK(cudaMemcpy(W.e_hnorm, hn.data(), hn.size() * 4, cudaMemcpyHostToDevice));

                std::vector<float> qk((size_t)HC * D);
                for (int s = 0; s < HC; s++) {
                    const TensorInfo& nk = t1(egp + "norm_key." + std::to_string(s) + ".weight", D);
                    const TensorInfo& nq = t1(egp + "norm_query." + std::to_string(s) + ".weight", D);
                    const uint16_t* a = (const uint16_t*)nk.data;
                    const uint16_t* b = (const uint16_t*)nq.data;
                    for (int d = 0; d < D; d++) {
                        const uint32_t ua = (uint32_t)a[d] << 16, ub = (uint32_t)b[d] << 16;
                        float fa, fb;
                        memcpy(&fa, &ua, 4);
                        memcpy(&fb, &ub, 4);
                        qk[(size_t)s * D + d] = fa * fb;
                    }
                }
                W.e_qk = (float*)dmalloc((size_t)HC * D * 4);
                DCK(cudaMemcpy(W.e_qk, qk.data(), (size_t)HC * D * 4, cudaMemcpyHostToDevice));
                W.e_gamma = up_f32(t1(egp + "unified_pre_gamma", D));

                const bool eg_w8 = st.has(egp + "key_projs.0.weight_packed");
                std::vector<uint16_t> kvw;
                std::vector<int32_t> kv_pk;
                std::vector<bf16> kv_sc;
                if (eg_w8) {
                    kv_pk.resize((size_t)(HC + 1) * D * (EG_DIM / 4));
                    kv_sc.resize((size_t)(HC + 1) * D * (EG_DIM / 128));
                } else {
                    kvw.resize((size_t)(HC + 1) * D * EG_DIM);
                }
                std::vector<float> kvb((size_t)(HC + 1) * D), scf((size_t)HC * D);
                for (int s = 0; s <= HC; s++) {
                    const std::string nm = s < HC ? egp + "key_projs." + std::to_string(s) : egp + "value_proj";
                    if (eg_w8) {
                        const TensorInfo& pk = st.get(nm + ".weight_packed");
                        const TensorInfo& sc = st.get(nm + ".weight_scale");
                        DCHECK(pk.dtype == "I32" && pk.shape.size() == 2 && pk.shape[0] == D && pk.shape[1] == EG_DIM / 4,
                               "%s.weight_packed: bad shape/dtype", nm.c_str());
                        DCHECK(sc.dtype == "BF16" && sc.shape.size() == 2 && sc.shape[0] == D && sc.shape[1] == EG_DIM / 128,
                               "%s.weight_scale: bad shape/dtype", nm.c_str());
                        memcpy(&kv_pk[(size_t)s * D * (EG_DIM / 4)], pk.data, (size_t)D * EG_DIM);
                        memcpy(&kv_sc[(size_t)s * D * (EG_DIM / 128)], sc.data, (size_t)D * (EG_DIM / 128) * 2);
                    } else {
                        const TensorInfo& wt = t2(nm + ".weight", D, EG_DIM);
                        memcpy(&kvw[(size_t)s * D * EG_DIM], wt.data, (size_t)D * EG_DIM * 2);
                    }
                    const TensorInfo& bt = t1(nm + ".bias", D);
                    const uint16_t* b = (const uint16_t*)bt.data;
                    for (int d = 0; d < D; d++) {
                        const uint32_t u = (uint32_t)b[d] << 16;
                        memcpy(&kvb[(size_t)s * D + d], &u, 4);
                    }
                    if (s < HC) {
                        const TensorInfo& st_ = t1(egp + "unified_per_hc_scales." + std::to_string(s), D);
                        const uint16_t* a = (const uint16_t*)st_.data;
                        for (int d = 0; d < D; d++) {
                            const uint32_t u = (uint32_t)a[d] << 16;
                            memcpy(&scf[(size_t)s * D + d], &u, 4);
                        }
                    }
                }
                if (eg_w8) {
                    W.e_kv = repack_i32_to_linw(kv_pk.data(), kv_sc.data(), (HC + 1) * D, EG_DIM, c.st);
                } else {
                    bf16* kvd = (bf16*)dmalloc(kvw.size() * 2);
                    DCK(cudaMemcpy(kvd, kvw.data(), kvw.size() * 2, cudaMemcpyHostToDevice));
                    W.e_kv = LinW{kvd, nullptr, nullptr, (HC + 1) * D, EG_DIM};
                }
                W.e_kvb = (float*)dmalloc(kvb.size() * 4);
                DCK(cudaMemcpy(W.e_kvb, kvb.data(), kvb.size() * 4, cudaMemcpyHostToDevice));
                W.e_sc = (float*)dmalloc(scf.size() * 4);
                DCK(cudaMemcpy(W.e_sc, scf.data(), scf.size() * 4, cudaMemcpyHostToDevice));

                tl_mtag = MT_WS;
                const size_t sb = (size_t)EG_SUB * EG_NS * EG_ROWS * EG_HD * (E->eg[li].is_i8 ? 1 : 2);
                W.e_dstage = dmalloc(sb);
                W.e_dlive = (uint8_t*)dmalloc(EG_SUB);
                if (E->eg[li].tscale) W.e_dsstage = (bf16*)dmalloc((size_t)EG_SUB * EG_NS * EG_ROWS * 2);
            }

            // KV cache allocation
            tl_mtag = MT_KV;
            if (!dsa) {
                W.kmask = ARING - 1;
                W.kvw = (bf16*)dmalloc((size_t)ARING * KVW * 2);
                DCK(cudaMemset(W.kvw, 0, (size_t)ARING * KVW * 2));
            } else if (E->kv_in_ram) {
                W.kmask = -1;
                DCK(cudaHostGetDevicePointer((void**)&W.d_kvw_host, E->h_kvw[l], 0));
            } else {
                W.kmask = -1;
                W.kvw = (bf16*)dmalloc((size_t)E->o.maxctx * KVW * 2);
                DCK(cudaMemset(W.kvw, 0, (size_t)E->o.maxctx * KVW * 2));
            }
        }

        // Vocab-parallel output head + replicated final norm & hc_head
        tl_mtag = MT_HEAD;
        c.head = up_bf16_rows(t2("lm_head.weight", V, D), c.rp.v0, c.rp.vr);
        c.fnorm = up_f32(t1("model.norm.weight", D));
        c.hc_head_fn = up_f32(t2("model.hc_head.hc_head_fn", HC, HC * D));
        c.hc_head_base = up_f32(t1("model.hc_head.hc_head_base", HC));
        c.hc_head_scale = up_f32(t1("model.hc_head.hc_head_scale", 1));
        c.d_logits = (float*)dmalloc((size_t)MAXR * c.rp.vr * 4);
        c.d_vpart = (VocabPart*)dmalloc((size_t)MAXR * sizeof(VocabPart));
        DCK(cudaHostAlloc(&c.h_vpart, (size_t)MAXR * sizeof(VocabPart), cudaHostAllocPortable));
        c.d_tgt = (int*)dmalloc((size_t)MAXR * 4);
        c.d_spairs = (float*)dmalloc((size_t)MAXR * SAMP_TOPK * 2 * 4);
        DCK(cudaHostAlloc(&c.h_spairs, (size_t)MAXR * SAMP_TOPK * 2 * 4, cudaHostAllocPortable));
        if (rank == 0) {
            DCK(cudaHostAlloc(&c.h_spairs_merged, (size_t)MAXR * SAMP_TOPK * 2 * 4, cudaHostAllocPortable));
            c.d_spairs_all = (float*)dmalloc((size_t)ngpu * MAXR * SAMP_TOPK * 2 * 4);
            c.d_tok = (int*)dmalloc((size_t)MAXR * 4);
            E->samp = dmalloc(samp_bytes());
        }

        // TP-sharded 5-layer DFly2 speculative drafter (allocated BEFORE Step 6 so Q8 pool budgets around it)
        if (E->dfly_on) {
            tl_mtag = MT_DFLY;
            const std::string root = "model.dfly_layers.";
            RankDFly& D2 = c.dfly;
            const int anh = c.rp.dsa_nh, h0 = c.rp.dsa_h0;
            for (int i = 0; i < DFLY_NL; i++) {
                RankDFlyLayer& DL = D2.L[i];
                DL.anh = anh;
                const std::string lp = root + std::to_string(i) + ".";
                const std::string sa = lp + "self_attn.";
                const std::string ml = lp + "mlp.";
                DL.attn_norm = up_f32(t1(lp + "input_layernorm.weight", D));
                DL.ffn_norm = up_f32(t1(lp + "post_attention_layernorm.weight", D));
                DL.a_wq_a = up_linw_rows(st, sa + "q_a_proj", QLR, D, c.st);
                DL.a_wkv_a = up_linw_rows(st, sa + "kv_a_proj_with_mqa", KVW, D, c.st);
                DL.a_qnorm = up_f32(t1(sa + "q_a_layernorm.weight", QLR));
                DL.a_kvnorm = up_f32(t1(sa + "kv_a_layernorm.weight", HD));
                DL.a_onorm = up_f32(t1(sa + "post_proj_norm.weight", D));
                DL.a_sink = up_f32(t1(sa + "learnable_sink_param", NH), h0, anh);
                const bf16* wqb = up_bf16_rows(t2(sa + "q_b_proj.weight", NH * QKHD, QLR), h0 * QKHD, anh * QKHD);
                const bf16* wkvb = up_bf16_rows(t2(sa + "kv_b_proj.weight", NH * (NOPE + VD), HD),
                                                h0 * (NOPE + VD), anh * (NOPE + VD));
                absorb_kv_b_slice(c, wqb, wkvb, anh, DL.a_wq_abs, DL.a_wv, qabs_w8);
                dfree((void*)wqb, (size_t)anh * QKHD * QLR * 2);
                dfree((void*)wkvb, (size_t)anh * (NOPE + VD) * HD * 2);
                DL.a_wgate = up_linw_rows(st, sa + "linear_gate", NH * VD, D, c.st, h0 * VD, anh * VD);
                DL.a_wo = up_linw_cols(st, sa + "o_proj", D, NH * VD, h0 * VD, anh * VD, c.st);
                DL.m_d_gate = up_linw_rows(st, ml + "gate_proj", DFLY_INTER, D, c.st,
                                           c.rp.dfly_i0, c.rp.dfly_inter);
                DL.m_d_up = up_linw_rows(st, ml + "up_proj", DFLY_INTER, D, c.st,
                                         c.rp.dfly_i0, c.rp.dfly_inter);
                DL.m_d_down = up_linw_cols(st, ml + "down_proj", D, DFLY_INTER,
                                           c.rp.dfly_i0, c.rp.dfly_inter, c.st);
            }
            D2.f_eh = up_bf16_rows(t2(root + "mtp_fusion.eh_proj.weight", D, 2 * D));
            D2.f_enorm = up_f32(t1(root + "mtp_fusion.enorm.weight", D));
            D2.f_hnorm = up_f32(t1(root + "mtp_fusion.hnorm.weight", D));
            D2.f_gate = up_f32(t1(root + "mtp_fusion.gate", D));
            D2.final_norm = up_f32(t1(root + "final_norm.weight", D));
            D2.hc_gate = up_linw_rows(st, root + "hidden_correction.gate_proj", DFLY_HC_INTER, 2 * D, c.st,
                                      c.rp.dfly_hc_i0, c.rp.dfly_hc_inter);
            D2.hc_up = up_linw_rows(st, root + "hidden_correction.up_proj", DFLY_HC_INTER, 2 * D, c.st,
                                    c.rp.dfly_hc_i0, c.rp.dfly_hc_inter);
            D2.hc_down = up_linw_cols(st, root + "hidden_correction.down_proj", D, DFLY_HC_INTER,
                                      c.rp.dfly_hc_i0, c.rp.dfly_hc_inter, c.st);
            D2.hc_hnorm = up_f32(t1(root + "hidden_correction.hidden_norm.weight", D));
            D2.hc_enorm = up_f32(t1(root + "hidden_correction.embed_norm.weight", D));
            if (rank == 0 && st.has(root + "confidence_head.proj.weight")) {
                D2.conf_w = up_f32(t2(root + "confidence_head.proj.weight", 1, D));
                if (st.has(root + "confidence_head.proj.bias"))
                    D2.conf_b = up_f32(t1(root + "confidence_head.proj.bias", 1));
            }
            D2.h = (float*)dmalloc((size_t)DFLY_QW * D * 4);
            D2.x = (float*)dmalloc((size_t)DFLY_QW * D * 4);
            D2.ao = (float*)dmalloc((size_t)DFLY_QW * D * 4);
            D2.qr = (float*)dmalloc((size_t)DFLY_QW * QLR * 4);
            D2.mlp_gu = (float*)dmalloc((size_t)DFLY_QW * 2 * c.rp.dfly_inter * 4);
            D2.mlp_act = (float*)dmalloc((size_t)DFLY_QW * c.rp.dfly_inter * 4);
            D2.comb = (float*)dmalloc((size_t)2 * D * 4);
            D2.target_h = (float*)dmalloc((size_t)D * 4);
            D2.corr = (float*)dmalloc((size_t)D * 4);
            D2.hc_gu = (float*)dmalloc((size_t)2 * c.rp.dfly_hc_inter * 4);
            D2.hc_act = (float*)dmalloc((size_t)c.rp.dfly_hc_inter * 4);
            D2.d_emb = (bf16*)dmalloc((size_t)DFLY_QW * D * 2);
            D2.d_sel = (int*)dmalloc((size_t)DFLY_QW * DFLY_LDSL * 4);
            if (rank == 0) {
                D2.d_conf = (float*)dmalloc(8 * 4);
                DCK(cudaHostAlloc(&D2.h_conf, 8 * 4, cudaHostAllocPortable));
            }
        }
        // Warm up cuBLAS now so lazy cubin loads happen before VRAM pool sizing
        gemm_bf16(c.blas, c.xb, D, c.head, D, c.x, D, std::min(E->o.chunk, 8), std::min(c.rp.vr, 256), D);
        if (E->eg_on && c.L[EG_LAYERS[0]].e_kv.bf) {
            gemm_bf16(c.blas, c.xb, EG_DIM, c.L[EG_LAYERS[0]].e_kv.bf, EG_DIM, (float*)c.phase, (HC + 1) * D,
                      std::min(E->o.chunk, 37), (HC + 1) * D, EG_DIM);
        }
        sgemm(c.blas, c.x, D, c.x, D, c.ao, D, 1, std::min(E->o.chunk, 4), 64);
        DCK(cudaStreamSynchronize(c.st));
    });
    logf_("hy4-tp: non-expert weights & workspaces loaded in %.1f s\n", ms_since(t0) / 1e3);
    if (E->dfly_on) {
        const double df_gb = (double)g_vram_bytes[E->R[0].dev][MT_DFLY].load(std::memory_order_relaxed) / 1e9;
        logf_("hy4-tp: TP-sharded DFly2 drafter loaded across %d GPU(s) (%d layers, %d drafts, tau %.2f, %.2f GB/GPU, 0 mirrors)\n",
              ngpu, DFLY_NL, std::clamp(E->o.dspark_n, 1, DFLY_N), E->o.dspark_tau, df_gb);
    }

    // 6a. Load optional routing prior (expert_prior.bin) & decide VRAM pool sizing strategy:
    //   - All-VRAM mode: 100% of 41*512 experts fit in VRAM -> 0 host expert RAM.
    //   - Prior-split hybrid mode: pre-allocate c.dpool before Step 7 so static prior-pinned experts repack
    //     directly into VRAM (0 host RAM!) and only remaining ncold experts allocate compact pinned host RAM.
    //   - Uniform hybrid mode (no prior): load host arenas first, then size c.dpool cleanly from exact post-load free.
    double tp_res_gb = (fabs(E->o.reserve_gb - 0.6) < 1e-6) ? (E->graphs_on ? 0.45 : 0.25) : E->o.reserve_gb;
    if (const char* rs = getenv("HY4_RESERVE_GB"); rs && *rs) tp_res_gb = std::max(0.10, atof(rs));

    float prior_tbl[NL - 1][NE] = {};
    const bool no_prior = getenv("HY4_NO_PRIOR") && atoi(getenv("HY4_NO_PRIOR")) != 0;
    if (!no_prior) {
        std::string ppath = E->o.ckpt + "/expert_prior.bin";
        if (const char* pe = getenv("HY4_EXPERT_PRIOR"); pe && *pe) ppath = pe;
        E->has_prior = load_expert_prior(ppath, prior_tbl);
        if (E->has_prior) logf_("hy4-tp: loaded routing prior %s\n", ppath.c_str());
    }
    float static_frac = E->has_prior ? 0.40f : 0.0f;
    if (const char* sf = getenv("HY4_STATIC_FRAC"); sf && *sf)
        static_frac = std::clamp((float)atof(sf), 0.0f, 0.95f);
    if (!E->has_prior) static_frac = 0.0f;
    const bool want_pfs = !(getenv("HY4_NO_PFS") && atoi(getenv("HY4_NO_PFS")) != 0);

    bool dpool_prealloc = false;
    {
        const char* lce = getenv("HY4_LOAD_CHE");
        const int load_ch = std::max(1, (lce && *lce) ? atoi(lce) : 8);
        bool fits_all = (E->o.dyn != 0);
        int min_pre_slots = (NL - 1) * NE;
        for (int r = 0; r < ngpu; r++) {
            DCK(cudaSetDevice(E->R[r].dev));
            size_t free_b = 0, tot_b = 0;
            DCK(cudaMemGetInfo(&free_b, &tot_b));
            const size_t slb = E->R[r].rp.sl_bytes;
            const size_t load_need = (size_t)(2 * load_ch + 2) * slb + (size_t)64 * 1024 * 1024;
            const size_t mmu_est = std::max(load_need, (size_t)(NL - 1) * (size_t)NE * slb / 384);
            const size_t reserve_all = std::max(load_need, (size_t)(tp_res_gb * 1e9));
            const size_t need_all = (size_t)(NL - 1) * (size_t)NE * slb + reserve_all;
            if (free_b < need_all) fits_all = false;
            const size_t reserve_hyb = (size_t)(tp_res_gb * 1e9) + mmu_est;
            const size_t avail_hyb = free_b > reserve_hyb ? free_b - reserve_hyb : 0;
            const int sr = E->o.dyn ? (int)std::min<size_t>((size_t)(NL - 1) * NE, avail_hyb / slb) : 0;
            min_pre_slots = std::min(min_pre_slots, sr);
        }
        E->all_vram = fits_all;
        if (E->all_vram) {
            plan_dpool_layout(E, (NL - 1) * NE, false, prior_tbl, 0.f, false);
            dpool_prealloc = true;
            E->pool.run([&](int rank) {
                RankState& c = E->R[rank];
                tl_mtag = MT_POOL;
                c.dpool_bytes = (size_t)E->total_pool_slots * c.rp.sl_bytes;
                c.dpool = (uint8_t*)dmalloc(c.dpool_bytes);
            });
            logf_("hy4-tp: synchronized Q8 VRAM pool = %d/%d slots/layer (100.0%% resident -- 0 GiB host expert RAM!)\n",
                  NE, NE);
        } else if (E->o.dyn && E->has_prior && static_frac > 0.f && min_pre_slots > 0) {
            plan_dpool_layout(E, min_pre_slots, true, prior_tbl, static_frac, want_pfs);
            dpool_prealloc = true;
            E->pool.run([&](int rank) {
                RankState& c = E->R[rank];
                tl_mtag = MT_POOL;
                c.dpool_bytes = (size_t)E->total_pool_slots * c.rp.sl_bytes;
                c.dpool = (uint8_t*)dmalloc(c.dpool_bytes);
            });
        }
    }

    // 7. Parallel N-GPU sliced Q8 routed expert load (layer-synchronized to read NVMe once!)
    {
        auto tx0 = clk::now();
        g_xg_charged.store(0, std::memory_order_relaxed);
        const int th_per_rank = std::max(1, E->plan.hw_threads / ngpu);
        const bool drop_off = getenv("HY4_NODROPCACHE") != nullptr;
        E->pool.run([&](int rank) {
            RankState& c = E->R[rank];
            tl_xg_touch_threads = th_per_rank;
            XAlloc al{};
            al.device_groups = xg_dev_groups;
            al.host_groups = xg_host_groups;
            al.device_buf = xg_dev_buf;
            al.host_buf = xg_host_buf;
            al.charge_host = xg_charge;
            al.release_bufs = xg_release;
            al.device = c.dev;
            al.cold_slab = true;

            for (int l = 1; l < NL; l++) {
                const std::string pre = "model.layers." + std::to_string(l) + ".";
                RankLayer& W = c.L[l];
                const DynLayer& D_ = E->dyn[l];
                if (E->all_vram) {
                    char* direct = (char*)(c.dpool + (size_t)(l - 1) * (size_t)NE * c.rp.sl_bytes);
                    xload_slice_slabs(st, al, pre, c.rp.e_g0, c.rp.e_ng, W.h_arena, W.d_arena, direct, th_per_rank, c.st);
                    DCK(cudaMemcpy(W.d_dslot, D_.h_dslot.data(), NE * 4, cudaMemcpyHostToDevice));
                } else if (dpool_prealloc && D_.n_static > 0) {
                    xload_slice_slabs(st, al, pre, c.rp.e_g0, c.rp.e_ng, W.h_arena, W.d_arena,
                                      (char*)c.dpool, th_per_rank, c.st,
                                      D_.h_dslot.data(), D_.h_cold_idx.data(), D_.ncold);
                    DCK(cudaMemcpy(W.d_dslot, D_.h_dslot.data(), NE * 4, cudaMemcpyHostToDevice));
                    tl_mtag = MT_WS;
                    W.d_cold_idx = (int*)dmalloc(NE * 4);
                    DCK(cudaMemcpy(W.d_cold_idx, D_.h_cold_idx.data(), NE * 4, cudaMemcpyHostToDevice));
                } else {
                    xload_slice_slabs(st, al, pre, c.rp.e_g0, c.rp.e_ng, W.h_arena, W.d_arena, nullptr, th_per_rank, c.st);
                }
                E->comm.load_bar.wait();
                if (rank == 0) {
                    if (!drop_off) st.drop_prefix(pre, {"engram"});
                    if (l == 1 || l % 10 == 0 || l == NL - 1) {
                        logf_("hy4-tp: experts layer %d/%d loaded (%.1f s, MemAvail %.1f GiB)\n",
                              l, NL - 1, ms_since(tx0) / 1e3, mem_avail_gib());
                    }
                }
                E->comm.load_bar.wait();
            }
        });
        E->host_expert_bytes = g_xg_charged.load(std::memory_order_relaxed);
        logf_("hy4-tp: all %d MoE layers loaded in %.1f s (host expert RAM %.2f GiB, total startup %.1f s)\n",
              NL - 1, ms_since(tx0) / 1e3, E->host_expert_bytes / 1073741824.0, ms_since(t0) / 1e3);
    }

    // 6b. Hybrid mode without static pre-alloc: measure exact post-load free VRAM and allocate c.dpool
    {
        if (!dpool_prealloc && !E->all_vram) {
            int min_slots = (NL - 1) * NE;
            for (int r = 0; r < ngpu; r++) {
                DCK(cudaSetDevice(E->R[r].dev));
                size_t free_b = 0, tot_b = 0;
                DCK(cudaMemGetInfo(&free_b, &tot_b));
                const size_t reserve = (size_t)(tp_res_gb * 1e9);
                const size_t avail = free_b > reserve ? free_b - reserve : 0;
                const int sr = E->o.dyn ? (int)std::min<size_t>((size_t)(NL - 1) * NE, avail / E->R[r].rp.sl_bytes) : 0;
                min_slots = std::min(min_slots, sr);
                logf_("  rank %d (dev %d): post-load free %.2f / %.2f GB -> up to %d slots (%.1f/layer, %.2f MB/slot)\n",
                      r, E->R[r].dev, free_b / 1e9, tot_b / 1e9, sr, (double)sr / (NL - 1), E->R[r].rp.sl_bytes / 1e6);
            }
            plan_dpool_layout(E, min_slots, E->has_prior, prior_tbl, 0.f, want_pfs);
            if (E->total_pool_slots > 0) {
                E->pool.run([&](int rank) {
                    RankState& c = E->R[rank];
                    tl_mtag = MT_POOL;
                    c.dpool_bytes = (size_t)E->total_pool_slots * c.rp.sl_bytes;
                    c.dpool = (uint8_t*)dmalloc(c.dpool_bytes);
                });
            }
        }
        if (!E->all_vram) {
            size_t min_post_free = (size_t)-1;
            for (int r = 0; r < ngpu; r++) {
                DCK(cudaSetDevice(E->R[r].dev));
                size_t fb = 0, tb = 0;
                DCK(cudaMemGetInfo(&fb, &tb));
                min_post_free = std::min(min_post_free, fb);
            }
            int st_tot = 0, mn_s = NE, mx_s = 0, mn_st = NE, mx_st = 0;
            double est_hit = 0.0;
            for (int l = 1; l < NL; l++) {
                const DynLayer& D_ = E->dyn[l];
                st_tot += D_.n_static;
                mn_s = std::min(mn_s, D_.nslots);
                mx_s = std::max(mx_s, D_.nslots);
                mn_st = std::min(mn_st, D_.n_static);
                mx_st = std::max(mx_st, D_.n_static);
                if (E->has_prior) {
                    for (int e = 0; e < NE; e++)
                        if (D_.h_dslot[e] >= 0) est_hit += prior_tbl[l - 1][e];
                }
            }
            const double avg_s = (double)E->total_pool_slots / (NL - 1);
            logf_("hy4-tp: unified Q8 VRAM pool = %d slots (avg %.1f/512 [min %d..max %d], %.1f%%) | "
                  "static=%d [%d..%d] base_dyn=%d borrow_pfs=%d (2x%d) | post-pool free %.0f MiB (reserve %.2f GB)%s\n",
                  E->total_pool_slots, avg_s, mn_s, mx_s, 100.0 * avg_s / NE,
                  st_tot, mn_st, mx_st, E->base_slots_total - st_tot, 2 * E->pfs_cap, E->pfs_cap,
                  min_post_free / 1048576.0, tp_res_gb,
                  (E->has_prior && st_tot > 0) ? "" : "");
            if (E->has_prior && st_tot > 0) {
                logf_("hy4-tp: static prior expected hit rate = %.2f%% (before dynamic LFU)\n",
                      100.0 * est_hit / ((NL - 1) * TOPK));
            }
        }
    }

    // 8. Optional Engram RAM preload (--engram-ram 1): multi-threaded 32 MiB pread() + page-cache eviction
    if (E->eg_on && E->o.engram_ram != 0) {
        size_t need = 0;
        for (int li = 0; li < EG_NL; li++) need += E->eg[li].tab_bytes + E->eg[li].tscale_bytes;
        const double avail = mem_avail_gib();
        const double need_gib = need / 1073741824.0;
        if (avail >= 0 && avail < need_gib + 4.0) {
            logf_("WARNING hy4-tp: --engram-ram 1 needs %.2f GiB (+4 GiB headroom), only %.2f GiB free -> keeping on disk\n",
                  need_gib, avail);
            // Fall back to disk-mode random-access hint
            for (int li = 0; li < EG_NL; li++) {
                EgShared& EG = E->eg[li];
                const uintptr_t a0 = (uintptr_t)EG.tab & ~(uintptr_t)4095;
                madvise((void*)a0, (size_t)((uintptr_t)EG.tab + EG.tab_bytes - a0), MADV_RANDOM);
                if (EG.tscale && EG.tscale_bytes) {
                    const uintptr_t s0 = (uintptr_t)EG.tscale & ~(uintptr_t)4095;
                    madvise((void*)s0, (size_t)((uintptr_t)EG.tscale + EG.tscale_bytes - s0), MADV_RANDOM);
                }
            }
        } else {
            auto te0 = clk::now();
            struct EgJob {
                char* dst;
                const void* src_mmap;
                int fd;
                size_t file_off;
                size_t nbytes;
            };
            std::map<std::string, int> open_fds;
            auto get_fd = [&](const void* ptr, size_t len, size_t* out_off) -> int {
                size_t off = 0;
                std::string path = st.file_of(ptr, &off);
                if (path.empty()) return -1;
                *out_off = off;
                auto it = open_fds.find(path);
                if (it != open_fds.end()) return it->second;
                int fd = ::open(path.c_str(), O_RDONLY);
                if (fd >= 0) {
                    posix_fadvise(fd, (off_t)off, (off_t)len, POSIX_FADV_SEQUENTIAL);
                    open_fds[path] = fd;
                }
                return fd;
            };

            std::vector<EgJob> jobs;
            std::vector<std::pair<const void*, size_t>> src_mmaps;
            constexpr size_t EG_CHUNK = 32ULL << 20;  // 32 MiB stripes
            auto enqueue_copy = [&](char* dst, const void* src, size_t bytes) {
                src_mmaps.push_back({src, bytes});
                size_t foff = 0;
                int fd = get_fd(src, bytes, &foff);
                for (size_t off = 0; off < bytes; off += EG_CHUNK) {
                    const size_t n = std::min(EG_CHUNK, bytes - off);
                    jobs.push_back({dst + off, (const char*)src + off, fd, foff + off, n});
                }
            };

            for (int li = 0; li < EG_NL; li++) {
                EgShared& EG = E->eg[li];
                EG.h_ram = mmap(nullptr, EG.tab_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
                DCHECK(EG.h_ram != MAP_FAILED, "engram RAM mmap failed");
                madvise(EG.h_ram, EG.tab_bytes, MADV_HUGEPAGE);
                maybe_numa_interleave(EG.h_ram, EG.tab_bytes);
                enqueue_copy((char*)EG.h_ram, EG.tab, EG.tab_bytes);
                if (EG.tscale && EG.tscale_bytes) {
                    EG.h_sram = (bf16*)mmap(nullptr, EG.tscale_bytes, PROT_READ | PROT_WRITE,
                                            MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
                    DCHECK(EG.h_sram != MAP_FAILED, "engram scale RAM mmap failed");
                    madvise(EG.h_sram, EG.tscale_bytes, MADV_HUGEPAGE);
                    maybe_numa_interleave(EG.h_sram, EG.tscale_bytes);
                    enqueue_copy((char*)EG.h_sram, EG.tscale, EG.tscale_bytes);
                }
            }

            int ncpu = (int)std::thread::hardware_concurrency();
            int nw = std::clamp(ncpu / 2, 4, 16);
            if (const char* s = getenv("HY4_ENGRAM_THREADS"); s && *s) nw = std::clamp(atoi(s), 1, 32);
            nw = std::min(nw, std::max(1, (int)jobs.size()));

            std::atomic<size_t> next_job{0};
            std::atomic<int> io_err{0};
            std::vector<std::thread> ths;
            ths.reserve(nw);
            for (int t = 0; t < nw; t++) {
                ths.emplace_back([&] {
                    for (;;) {
                        const size_t ji = next_job.fetch_add(1, std::memory_order_relaxed);
                        if (ji >= jobs.size()) break;
                        const EgJob& j = jobs[ji];
                        if (j.fd >= 0) {
                            size_t done = 0;
                            while (done < j.nbytes) {
                                ssize_t r = ::pread(j.fd, j.dst + done, j.nbytes - done, (off_t)(j.file_off + done));
                                if (r < 0) {
                                    if (errno == EINTR) continue;
                                    io_err.store(errno, std::memory_order_relaxed);
                                    memcpy(j.dst + done, (const char*)j.src_mmap + done, j.nbytes - done);
                                    break;
                                }
                                if (r == 0) {
                                    memcpy(j.dst + done, (const char*)j.src_mmap + done, j.nbytes - done);
                                    break;
                                }
                                done += (size_t)r;
                            }
                            posix_fadvise(j.fd, (off_t)j.file_off, (off_t)j.nbytes, POSIX_FADV_DONTNEED);
                        } else {
                            memcpy(j.dst, j.src_mmap, j.nbytes);
                        }
                    }
                });
            }
            for (auto& th : ths) th.join();
            for (auto& kv : open_fds) {
                posix_fadvise(kv.second, 0, 0, POSIX_FADV_DONTNEED);
                ::close(kv.second);
            }
            for (auto& sm : src_mmaps) {
                const uintptr_t a0 = (uintptr_t)sm.first & ~(uintptr_t)4095;
                madvise((void*)a0, (size_t)((uintptr_t)sm.first + sm.second - a0), MADV_DONTNEED);
            }

            for (int li = 0; li < EG_NL; li++) {
                EgShared& EG = E->eg[li];
                EG.tab = EG.h_ram;
                if (EG.h_sram) {
                    EG.tscale = EG.h_sram;
                    EG.use_scale = true;
                }
            }
            E->host_engram_bytes = need;
            const double sec = ms_since(te0) / 1e3;
            logf_("hy4-tp: Engram tables preloaded into host RAM (%.2f GiB in %.1f s, %.0f MB/s, %d threads%s)\n",
                  need_gib, sec, (need / 1048576.0) / std::max(0.01, sec), nw,
                  io_err.load() ? ", fallback-memcpy" : "");
        }
    }

    // 9. [hy4-w4b] Hybrid AVX2 CPU cold-expert MoE lane + topology-aware core pinning
    //    Initialized AFTER startup expert load & Engram preload so disk loading uses all host vCPUs.
    {
        // Precedence: explicit --cpu-lane 0|1 CLI flag > HY4_CPU_LANE env > auto (-1).
        int lane_mode = E->o.cpu_lane;  // -1 = auto, 0 = off, 1 = on
        if (lane_mode < 0) {
            if (const char* s = getenv("HY4_CPU_LANE"); s && *s) {
                if (strcmp(s, "auto") == 0 || strcmp(s, "AUTO") == 0) lane_mode = -1;
                else lane_mode = (atoi(s) != 0) ? 1 : 0;
            }
        }
        const double avg_vram_frac = E->all_vram ? 1.0 : ((double)E->total_pool_slots / ((double)(NL - 1) * (double)NE));
        const bool has_avx2 = cpu_has_avx2_fma_f16c();
        bool want_lane = false;
        const char* off_reason = nullptr;
        if (E->all_vram) {
            want_lane = false;
            off_reason = "all experts in VRAM";
        } else if (lane_mode == 0) {
            want_lane = false;
            off_reason = "disabled (--cpu-lane 0 / HY4_CPU_LANE=0)";
        } else if (!has_avx2) {
            want_lane = false;
            off_reason = "CPU lacks AVX2+FMA+F16C (GPU-only fallback)";
        } else if (lane_mode < 0 && ngpu >= 8 && avg_vram_frac >= 0.75) {
            // On 8x-10x 24 GB rigs (~78-86% VRAM resident, tiny 0.6-1.2 MB/GPU slices across 8-10 PCIe links),
            // auto-disabling CPU offload avoids 41 per-layer host syncs/pass; --cpu-lane 1 / HY4_CPU_LANE=1 forces ON.
            want_lane = false;
            off_reason = "auto-OFF (TP>=8 with >=75% experts in VRAM; pass --cpu-lane 1 or HY4_CPU_LANE=1 to force)";
        } else {
            want_lane = true;
        }

        // os_res < 0 selects automatic reservation from physical core count P (4 if P>=28, 2 if P>=12, else 1).
        int os_res = -1;
        if (const char* s = getenv("HY4_OS_CPUS"); s && *s) os_res = std::max(0, atoi(s));
        int req_th = E->o.cpu_threads;
        if (const char* s = getenv("HY4_CPU_THREADS"); s && *s) req_th = std::max(0, atoi(s));
        E->cpu_map = build_cpu_core_map(ngpu, req_th, os_res);
        const int n_lane = (int)E->cpu_map.lane_cpus.size();
        const bool hi_tier = (n_lane >= Engine::CPU_LANE_HI_THREADS);
        E->cpu_pct_r1 = hi_tier ? Engine::CPU_PCT_R1_HI : Engine::CPU_PCT_R1_STD;
        E->cpu_pct_batch = hi_tier ? Engine::CPU_PCT_BATCH_HI : Engine::CPU_PCT_BATCH_STD;

        bool r1_env = false, batch_env = false;
        if (const char* s = getenv("HY4_CPU_PCT_R1"); s && *s) {
            E->cpu_pct_r1 = std::clamp(atoi(s), 0, 100);
            r1_env = true;
        }
        if (const char* s = getenv("HY4_CPU_PCT_BATCH"); s && *s) {
            E->cpu_pct_batch = std::clamp(atoi(s), 0, 100);
            batch_env = true;
        }
        if (const char* s = getenv("HY4_CPU_MAX_CNT_R1"); s && *s) E->cpu_max_cnt_r1 = std::clamp(atoi(s), 0, MAXR);
        if (const char* s = getenv("HY4_CPU_MAX_CNT_BATCH"); s && *s) E->cpu_max_cnt_batch = std::clamp(atoi(s), 0, MAXR);

        if (want_lane && !E->all_vram && n_lane >= 2 &&
            (E->cpu_pct_r1 > 0 || E->cpu_pct_batch > 0)) {
            int max_inter_r = 128;
            for (int r = 0; r < ngpu; r++) max_inter_r = std::max(max_inter_r, E->R[r].rp.e_inter);
            for (int l = 1; l < NL; l++) {
                const int* cidx = (E->dyn[l].n_static > 0) ? E->dyn[l].h_cold_idx.data() : nullptr;
                for (int r = 0; r < ngpu; r++) {
                    const RankState& cr = E->R[r];
                    E->cpu_slices[l][r] = CpuSliceView{
                        cr.L[l].h_arena, cidx, cr.rp.e_ng, cr.rp.e_inter, cr.rp.sl_bytes,
                        cr.rp.sl_gu_s, cr.rp.sl_dn_q, cr.rp.sl_dn_s
                    };
                }
            }
            E->cpu_lane.init(E->cpu_map.lane_cpus, ngpu, max_inter_r);
            E->pool.pin_workers(E->cpu_map.tp_cpus);
            E->cpu_lane_on = E->cpu_lane.active();
            auto fmt_cpus = [](const std::vector<int>& v) {
                std::string s;
                for (size_t i = 0; i < v.size(); i++) {
                    if (i) s += ',';
                    s += std::to_string(v[i]);
                }
                return s;
            };
            const char* pct_src = (r1_env && batch_env)
                                      ? "env"
                                      : ((r1_env || batch_env)
                                             ? (hi_tier ? "auto:>=14th+env" : "auto:<14th+env")
                                             : (hi_tier ? "auto:>=14th" : "auto:<14th"));
            char topo_buf[160];
            if (E->cpu_map.hybrid_intel) {
                snprintf(topo_buf, sizeof(topo_buf), "hybrid %dP+%dE%s",
                         E->cpu_map.p_cores, E->cpu_map.e_cores, E->cpu_map.compact_tp ? ", compact-tp" : "");
            } else if (E->cpu_map.l3_domains > 0) {
                snprintf(topo_buf, sizeof(topo_buf), "%dP/%dsock/%dL3%s",
                         E->cpu_map.phys_cores, E->cpu_map.sockets, E->cpu_map.l3_domains,
                         E->cpu_map.compact_tp ? ", compact-tp" : "");
            } else {
                snprintf(topo_buf, sizeof(topo_buf), "%dP/stride8-vm%s",
                         E->cpu_map.phys_cores, E->cpu_map.compact_tp ? ", compact-tp" : "");
            }
            logf_("hy4-tp: CPU cold-expert lane ON (%d AVX2 %s threads, %s, r1=%d%% batch=%d%% [%s]) | CPUs os=[%s] tp=[%s] lane=[%s]\n",
                  E->cpu_lane.num_threads(), E->cpu_lane.use_fp32() ? "FP32" : "INT16",
                  topo_buf, E->cpu_pct_r1, E->cpu_pct_batch, pct_src,
                  fmt_cpus(E->cpu_map.os_cpus).c_str(),
                  fmt_cpus(E->cpu_map.tp_cpus).c_str(),
                  fmt_cpus(E->cpu_map.lane_cpus).c_str());
        } else {
            if (!off_reason) off_reason = (n_lane < 2) ? "insufficient physical CPUs" : "cpu_pct=0";
            logf_("hy4-tp: CPU cold-expert lane OFF (%s)\n", off_reason);
        }
    }

    return E;
}

void print_memory(Engine* E) {
    if (!E) return;
    logf_("hy4-tp memory summary (TP=%d, %s, ctx=%d, kv=%s, Q8 slots=%d/%d per layer):\n",
          E->plan.ngpu, E->plan.p2p ? "P2P" : "no-P2P", E->o.maxctx,
          E->kv_in_ram ? "host-RAM" : "VRAM", E->nslots_per_layer, NE);
    for (int r = 0; r < E->plan.ngpu; r++) {
        const int dev = E->R[r].dev;
        DCK(cudaSetDevice(dev));
        size_t free_b = 0, tot_b = 0;
        DCK(cudaMemGetInfo(&free_b, &tot_b));
        double sum_gb = 0;
        std::string brk;
        for (int t = 0; t < NMTAG; t++) {
            const double gb = (double)g_vram_bytes[dev][t].load(std::memory_order_relaxed) / 1e9;
            sum_gb += gb;
            if (gb >= 0.01) {
                char buf[64];
                snprintf(buf, sizeof buf, "%s%s %.2f", brk.empty() ? "" : ", ", MTAG_NAME[t], gb);
                brk += buf;
            }
        }
        logf_("  rank %d (dev %d): allocated %.2f GB [%s], free %.2f / %.2f GB\n",
              r, dev, sum_gb, brk.c_str(), free_b / 1e9, tot_b / 1e9);
    }
    logf_("  host RAM: experts %.2f GiB, DSA KV %.2f GiB, Engram %.2f GiB (MemAvailable %.2f GiB)\n",
          E->host_expert_bytes / 1073741824.0, E->host_kv_bytes / 1073741824.0,
          E->host_engram_bytes / 1073741824.0, mem_avail_gib());
}

static void drop_dec_graphs(Engine* E) {
    if (!E) return;
    auto clear_slot = [](RankState::DecGraphSlot& g) {
        if (g.exec) {
            cudaGraphExecDestroy(g.exec);
            g.exec = nullptr;
        }
        g.n_ar = 0;
        g.state = 0;
    };
    for (int rank = 0; rank < E->plan.ngpu && rank < (int)E->R.size(); rank++) {
        RankState& c = E->R[rank];
        DCK(cudaSetDevice(c.dev));
        if (c.st) DCK(cudaStreamSynchronize(c.st));
        for (int l = 0; l < NL; l++)
            for (int r = 0; r < MAXR; r++) {
                clear_slot(c.g_layer_pre[l][r]);
                clear_slot(c.g_layer_post[l][r]);
                clear_slot(c.g_layer_mid[l][r]);
                clear_slot(c.g_layer_hot[l][r]);
                clear_slot(c.g_layer_end[l][r]);
            }
        for (int i = 0; i < DFLY_NL; i++) {
            clear_slot(c.g_dfly_pre[i]);
            clear_slot(c.g_dfly_post[i]);
        }
        for (int i = 0; i < DFLY_N; i++) clear_slot(c.g_dfly_hc[i]);
    }
    if (!E->R.empty()) DCK(cudaSetDevice(E->R[0].dev));
}

void destroy(Engine* E) {
    if (!E) return;
    const bool vlog = getenv("HY4_VRAM_LOG") && atoi(getenv("HY4_VRAM_LOG")) != 0;
    auto min_free_mib = [&]() -> double {
        size_t mf = (size_t)-1;
        for (int r = 0; r < E->plan.ngpu && r < (int)E->R.size(); r++) {
            cudaSetDevice(E->R[r].dev);
            size_t fb = 0, tb = 0;
            if (cudaMemGetInfo(&fb, &tb) == cudaSuccess) mf = std::min(mf, fb);
        }
        return mf == (size_t)-1 ? 0.0 : mf / 1048576.0;
    };
    double free_pre_drop = vlog ? min_free_mib() : 0.0;
    dump_route_counts(E, false);
    drop_dec_graphs(E);
    if (vlog) {
        double free_post_drop = min_free_mib();
        logf_("hy4-tp: vram-log: min_free before drop_graphs=%.1f MiB, after drop_graphs=%.1f MiB (graphs=%.1f MiB)\n",
              free_pre_drop, free_post_drop, free_post_drop - free_pre_drop);
    }
    if (E->lk_passes > 0) {
        logf_("hy4-tp: prompt lookup: %ld passes, %ld drafts verified, %ld accepted (%.1f%%), %ld DFly2 drafts skipped\n",
              E->lk_passes, E->lk_verified, E->lk_accepted,
              E->lk_verified ? 100.0 * E->lk_accepted / E->lk_verified : 0.0, E->lk_dfly_skipped);
    }
    E->eg_async.stop();
    const int ngpu = E->plan.ngpu;
    E->pool.run([&](int rank) {
        RankState& c = E->R[rank];
        DCK(cudaSetDevice(c.dev));
        cudaDeviceSynchronize();
        for (int l = 0; l < NL; l++) {
            RankLayer& W = c.L[l];
            free_linw(W.a_wq_a);
            free_linw(W.a_wq_abs);
            free_linw(W.a_wkv_a);
            if (W.a_wv) cudaFree((void*)W.a_wv);
            free_linw(W.a_wgate);
            free_linw(W.a_wo);
            if (W.a_qnorm) cudaFree(W.a_qnorm);
            if (W.a_kvnorm) cudaFree(W.a_kvnorm);
            if (W.a_onorm) cudaFree(W.a_onorm);
            if (W.a_sink) cudaFree(W.a_sink);
            if (W.attn_norm) cudaFree(W.attn_norm);
            if (W.ffn_norm) cudaFree(W.ffn_norm);
            for (int i = 0; i < 2; i++) {
                if (W.hc_fn[i]) cudaFree(W.hc_fn[i]);
                if (W.hc_scale[i]) cudaFree(W.hc_scale[i]);
                if (W.hc_base[i]) cudaFree(W.hc_base[i]);
            }
            if (W.x_wq) cudaFree((void*)W.x_wq);
            if (W.x_wk_tok) cudaFree((void*)W.x_wk_tok);
            if (W.x_wproj) cudaFree((void*)W.x_wproj);
            if (W.x_knorm_tok) cudaFree(W.x_knorm_tok);
            if (W.x_knorm) cudaFree(W.x_knorm);
            if (W.x_kv) cudaFree(W.x_kv);
            if (W.x_kgate) cudaFree(W.x_kgate);
            if (W.x_ape) cudaFree(W.x_ape);
            if (W.x_ik) cudaFree(W.x_ik);
            if (W.x_tail) cudaFree(W.x_tail);
            if (W.x_tail_snap) cudaFree(W.x_tail_snap);
            if (W.x_ver_sel) cudaFree(W.x_ver_sel);
            free_linw(W.m_d_gate);
            free_linw(W.m_d_up);
            free_linw(W.m_d_down);
            if (W.m_d_norm) cudaFree(W.m_d_norm);
            if (W.m_gate) cudaFree((void*)W.m_gate);
            if (W.m_gate_b) cudaFree(W.m_gate_b);
            free_linw(W.m_sh_gate);
            free_linw(W.m_sh_up);
            free_linw(W.m_sh_down);
            free_linw(W.m_xl_down);
            free_linw(W.m_xl_up);
            if (W.m_cnorm) cudaFree(W.m_cnorm);
            if (W.d_dslot) cudaFree(W.d_dslot);
            if (W.d_cold_idx) cudaFree(W.d_cold_idx);
            if (W.h_arena) host_free_mapped(W.h_arena);
            if (W.e_hnorm) cudaFree(W.e_hnorm);
            if (W.e_qk) cudaFree(W.e_qk);
            if (W.e_gamma) cudaFree(W.e_gamma);
            free_linw(W.e_kv);
            if (W.e_kvb) cudaFree(W.e_kvb);
            if (W.e_sc) cudaFree(W.e_sc);
            if (W.e_dstage) cudaFree(W.e_dstage);
            if (W.e_dsstage) cudaFree(W.e_dsstage);
            if (W.e_dlive) cudaFree(W.e_dlive);
            if (W.kvw) cudaFree(W.kvw);
            if (c.ev_adm[l]) cudaEventDestroy(c.ev_adm[l]);
        }
        if (c.dpool) cudaFree(c.dpool);
        {
            RankDFly& D2 = c.dfly;
            for (int i = 0; i < DFLY_NL; i++) {
                RankDFlyLayer& DL = D2.L[i];
                free_linw(DL.a_wq_a);
                free_linw(DL.a_wq_abs);
                free_linw(DL.a_wkv_a);
                if (DL.a_wv) cudaFree((void*)DL.a_wv);
                free_linw(DL.a_wgate);
                free_linw(DL.a_wo);
                if (DL.a_qnorm) cudaFree(DL.a_qnorm);
                if (DL.a_kvnorm) cudaFree(DL.a_kvnorm);
                if (DL.a_onorm) cudaFree(DL.a_onorm);
                if (DL.a_sink) cudaFree(DL.a_sink);
                if (DL.attn_norm) cudaFree(DL.attn_norm);
                if (DL.ffn_norm) cudaFree(DL.ffn_norm);
                free_linw(DL.m_d_gate);
                free_linw(DL.m_d_up);
                free_linw(DL.m_d_down);
            }
            if (D2.f_eh) cudaFree((void*)D2.f_eh);
            if (D2.f_enorm) cudaFree(D2.f_enorm);
            if (D2.f_hnorm) cudaFree(D2.f_hnorm);
            if (D2.f_gate) cudaFree(D2.f_gate);
            if (D2.final_norm) cudaFree(D2.final_norm);
            free_linw(D2.hc_gate);
            free_linw(D2.hc_up);
            free_linw(D2.hc_down);
            if (D2.hc_hnorm) cudaFree(D2.hc_hnorm);
            if (D2.hc_enorm) cudaFree(D2.hc_enorm);
            if (D2.conf_w) cudaFree(D2.conf_w);
            if (D2.conf_b) cudaFree(D2.conf_b);
            if (D2.h) cudaFree(D2.h);
            if (D2.x) cudaFree(D2.x);
            if (D2.ao) cudaFree(D2.ao);
            if (D2.qr) cudaFree(D2.qr);
            if (D2.mlp_gu) cudaFree(D2.mlp_gu);
            if (D2.mlp_act) cudaFree(D2.mlp_act);
            if (D2.comb) cudaFree(D2.comb);
            if (D2.target_h) cudaFree(D2.target_h);
            if (D2.corr) cudaFree(D2.corr);
            if (D2.hc_gu) cudaFree(D2.hc_gu);
            if (D2.hc_act) cudaFree(D2.hc_act);
            if (D2.d_emb) cudaFree(D2.d_emb);
            if (D2.d_sel) cudaFree(D2.d_sel);
            if (D2.d_conf) cudaFree(D2.d_conf);
            if (D2.h_conf) cudaFreeHost(D2.h_conf);
        }
        for (int i = 0; i < NST; i++) {
            if (c.stage[i]) cudaFree(c.stage[i]);
            if (c.st_rdy[i]) cudaEventDestroy(c.st_rdy[i]);
            if (c.st_free[i]) cudaEventDestroy(c.st_free[i]);
        }
        for (int i = 0; i < 2; i++) {
            if (c.pfs_rdy[i]) cudaEventDestroy(c.pfs_rdy[i]);
            if (c.pfs_free[i]) cudaEventDestroy(c.pfs_free[i]);
        }
        if (c.d_pf_jobs) cudaFree(c.d_pf_jobs);
        if (c.h_pf_jobs) cudaFreeHost(c.h_pf_jobs);
        if (c.head) cudaFree((void*)c.head);
        if (c.fnorm) cudaFree(c.fnorm);
        if (c.hc_head_fn) cudaFree(c.hc_head_fn);
        if (c.hc_head_base) cudaFree(c.hc_head_base);
        if (c.hc_head_scale) cudaFree(c.hc_head_scale);
        if (c.d_logits) cudaFree(c.d_logits);
        if (c.d_vpart) cudaFree(c.d_vpart);
        if (c.h_vpart) cudaFreeHost(c.h_vpart);
        if (c.d_tgt) cudaFree(c.d_tgt);
        if (c.d_spairs) cudaFree(c.d_spairs);
        if (c.h_spairs) cudaFreeHost(c.h_spairs);
        if (c.h_spairs_merged) cudaFreeHost(c.h_spairs_merged);
        if (c.d_spairs_all) cudaFree(c.d_spairs_all);
        if (c.d_tok) cudaFree(c.d_tok);
        if (rank == 0 && E->samp) cudaFree(E->samp);
        if (c.h) cudaFree(c.h);
        if (c.x) cudaFree(c.x);
        if (c.ao) cudaFree(c.ao);
        if (c.qr) cudaFree(c.qr);
        if (c.mix) cudaFree(c.mix);
        if (c.ss) cudaFree(c.ss);
        if (c.apre) cudaFree(c.apre);
        if (c.apost) cudaFree(c.apost);
        if (c.acomb) cudaFree(c.acomb);
        if (c.fpre) cudaFree(c.fpre);
        if (c.fpost) cudaFree(c.fpost);
        if (c.fcomb) cudaFree(c.fcomb);
        if (c.hpre) cudaFree(c.hpre);
        if (c.pre) cudaFree(c.pre);
        if (c.ones) cudaFree(c.ones);
        if (c.head_x) cudaFree(c.head_x);
        if (c.phase) cudaFree(c.phase);
        if (c.deq) cudaFree(c.deq);
        if (c.w8_x1) cudaFree(c.w8_x1);
        if (c.w8_x2) cudaFree(c.w8_x2);
        if (c.xb) cudaFree(c.xb);
        if (c.sel) cudaFree(c.sel);
        if (c.ik_buf) cudaFree(c.ik_buf);
        if (c.kvs) cudaFree(c.kvs);
        if (c.part) cudaFree(c.part);
        if (c.rows) cudaFree(c.rows);
        if (c.rwt) cudaFree(c.rwt);
        if (c.d_emb) cudaFree(c.d_emb);
        if (c.d_rope3) cudaFree(c.d_rope3);
        if (c.kv_stage) cudaFree(c.kv_stage);
        if (c.kv_cur) cudaFree(c.kv_cur);
        if (c.kv_ht_k) cudaFree(c.kv_ht_k);
        if (c.kv_ht_v) cudaFree(c.kv_ht_v);
        if (c.kv_uniq) cudaFree(c.kv_uniq);
        if (c.kv_sel) cudaFree(c.kv_sel);
        if (c.kv_stat) cudaFree(c.kv_stat);
        if (c.h_kv_stat) cudaFreeHost(c.h_kv_stat);
        if (c.q8.lat32) cudaFree(c.q8.lat32);
        if (c.q8.xl) cudaFree(c.q8.xl);
        if (c.q8.act) cudaFree(c.q8.act);
        if (c.q8.ychoice) cudaFree(c.q8.ychoice);
        if (c.q8.aol) cudaFree(c.q8.aol);
        if (c.q8.up) cudaFree(c.q8.up);
        if (c.q8.d_shg) cudaFree(c.q8.d_shg);
        if (c.q8.d_shy) cudaFree(c.q8.d_shy);
        if (c.q8.logits) cudaFree(c.q8.logits);
        if (c.q8.rids) cudaFree(c.q8.rids);
        if (c.q8.rw) cudaFree(c.q8.rw);
        if (c.q8.d_nuniq) cudaFree(c.q8.d_nuniq);
        if (c.q8.d_uexp) cudaFree(c.q8.d_uexp);
        if (c.q8.d_ucnt) cudaFree(c.q8.d_ucnt);
        if (c.q8.d_uchoice) cudaFree(c.q8.d_uchoice);
        if (c.q8.d_ucpu) cudaFree(c.q8.d_ucpu);
        if (c.q8.d_cpu_aol) cudaFree(c.q8.d_cpu_aol);
        for (int k = 0; k < 2; k++) {
            if (c.rope_inv[k]) cudaFree(c.rope_inv[k]);
        }
        if (c.ev_s0) cudaEventDestroy(c.ev_s0);
        if (c.ev_s1) cudaEventDestroy(c.ev_s1);
        if (c.ev_xl_ready) cudaEventDestroy(c.ev_xl_ready);
        for (int li = 0; li < EG_NL; li++)
            if (c.ev_eg[li]) cudaEventDestroy(c.ev_eg[li]);
        if (c.blas) cublasDestroy(c.blas);
        if (c.blas_ws) cudaFree(c.blas_ws);
        if (c.st) cudaStreamDestroy(c.st);
        if (c.st2) cudaStreamDestroy(c.st2);
        if (c.cp) cudaStreamDestroy(c.cp);
    });
    (void)ngpu;
    E->cpu_lane.destroy();
    E->comm.destroy();
    E->pool.destroy();
    for (int l = 0; l < NL; l++) {
        if (E->h_kvw[l]) host_free_mapped(E->h_kvw[l]);
        if (E->h_x_ik[l]) host_free_mapped(E->h_x_ik[l]);
    }
    for (int li = 0; li < EG_NL; li++) {
        if (E->eg[li].h_stage) cudaFreeHost(E->eg[li].h_stage);
        if (E->eg[li].h_sstage) cudaFreeHost(E->eg[li].h_sstage);
        if (E->eg[li].h_live) cudaFreeHost(E->eg[li].h_live);
        if (E->eg[li].h_ram) munmap(E->eg[li].h_ram, E->eg[li].tab_bytes);
        if (E->eg[li].h_sram) munmap(E->eg[li].h_sram, E->eg[li].tscale_bytes);
    }
    if (E->h_emb) cudaFreeHost(E->h_emb);
    if (E->h_rope3) cudaFreeHost(E->h_rope3);
    if (E->h_pids) cudaFreeHost(E->h_pids);
    if (E->h_rw) cudaFreeHost(E->h_rw);
    if (E->h_rows) cudaFreeHost(E->h_rows);
    if (E->h_wts) cudaFreeHost(E->h_wts);
    if (E->h_samp_tok) cudaFreeHost(E->h_samp_tok);
    if (E->h_emit) cudaFreeHost(E->h_emit);
    if (E->dfly_h_emb) cudaFreeHost(E->dfly_h_emb);
    for (int l = 1; l < NL; l++) {
        if (E->h_dec_rids[l]) cudaFreeHost(E->h_dec_rids[l]);
        if (E->h_dec_rw[l]) cudaFreeHost(E->h_dec_rw[l]);
    }
    if (E->h_cpu_xl) cudaFreeHost(E->h_cpu_xl);
    if (E->h_cpu_aol) cudaFreeHost(E->h_cpu_aol);
    delete E;
}

// ---------------------------------------------------------------- forward sub-blocks (per rank)

// Opt-in per-stage decode profiler (HY4_TP_PROF=1, zero overhead when unset)
struct TpProf {
    bool on = false;
    bool init_done = false;
    int ngpu = 1;
    int devs[HY4_MAX_GPUS] = {};
    cudaEvent_t ev[NL][6] = {};
    cudaEvent_t ev_moe[HY4_MAX_GPUS][NL][2] = {};
    cudaEvent_t ev_head = nullptr;
    double wsum[7] = {};  // 0:engram, 1:attn, 2:ar_attn, 3:moe, 4:ar_moe, 5:head, 6:dyn_host
    double wmoe[HY4_MAX_GPUS] = {};
    long wsteps = 0;
    long total_steps = 0;

    void ensure(const Hy4Plan& plan) {
        if (init_done) return;
        ngpu = plan.ngpu;
        for (int r = 0; r < ngpu; r++) {
            devs[r] = plan.r[r].dev;
            DCK(cudaSetDevice(devs[r]));
            if (r == 0) {
                for (int l = 0; l < NL; l++)
                    for (int k = 0; k < 6; k++) DCK(cudaEventCreate(&ev[l][k]));
                DCK(cudaEventCreate(&ev_head));
            }
            for (int l = 0; l < NL; l++) {
                DCK(cudaEventCreate(&ev_moe[r][l][0]));
                DCK(cudaEventCreate(&ev_moe[r][l][1]));
            }
        }
        DCK(cudaSetDevice(devs[0]));
        init_done = true;
    }
    void rec(int l, int k, cudaStream_t st) {
        if (on && init_done) DCK(cudaEventRecord(ev[l][k], st));
    }
    void rec_moe(int rank, int l, int k, cudaStream_t st) {
        if (on && init_done) DCK(cudaEventRecord(ev_moe[rank][l][k], st));
    }
    void rec_head(cudaStream_t st) {
        if (on && init_done) DCK(cudaEventRecord(ev_head, st));
    }
    void flush() {
        if (!on || !init_done || wsteps == 0) return;
        const double inv = 1.0 / (double)wsteps;
        std::string rstr;
        for (int r = 0; r < ngpu; r++) {
            char buf[32];
            snprintf(buf, sizeof(buf), "%sr%d=%.2f", r ? " " : "", r, wmoe[r] * inv);
            rstr += buf;
        }
        logf_("HY4_TP_PROF (steps %ld..%ld, %ld avg ms): engram %.2f | attn %.2f | ar_attn %.2f | moe %.2f | ar_moe %.2f | head %.2f | dyn %.2f | sum %.2f | moe_ranks[%s]\n",
              total_steps - wsteps + 1, total_steps, wsteps,
              wsum[0] * inv, wsum[1] * inv, wsum[2] * inv, wsum[3] * inv, wsum[4] * inv,
              wsum[5] * inv, wsum[6] * inv,
              (wsum[0] + wsum[1] + wsum[2] + wsum[3] + wsum[4] + wsum[5] + wsum[6]) * inv,
              rstr.c_str());
        for (int k = 0; k < 7; k++) wsum[k] = 0.0;
        for (int r = 0; r < ngpu; r++) wmoe[r] = 0.0;
        wsteps = 0;
    }
    void finish(double dyn_ms, double* head_out = nullptr) {
        if (!on || !init_done) return;
        DCK(cudaSetDevice(devs[0]));
        double e = 0, a = 0, aa = 0, m = 0, am = 0;
        for (int l = 0; l < NL; l++) {
            float dt = 0;
            cudaEventElapsedTime(&dt, ev[l][0], ev[l][1]); e += dt;
            cudaEventElapsedTime(&dt, ev[l][1], ev[l][2]); a += dt;
            cudaEventElapsedTime(&dt, ev[l][2], ev[l][3]); aa += dt;
            cudaEventElapsedTime(&dt, ev[l][3], ev[l][4]); m += dt;
            cudaEventElapsedTime(&dt, ev[l][4], ev[l][5]); am += dt;
        }
        float hd = 0;
        cudaEventElapsedTime(&hd, ev[NL - 1][5], ev_head);
        if (head_out) *head_out = hd;
        for (int r = 0; r < ngpu; r++) {
            DCK(cudaSetDevice(devs[r]));
            double mr = 0;
            for (int l = 0; l < NL; l++) {
                float dt = 0;
                cudaEventElapsedTime(&dt, ev_moe[r][l][0], ev_moe[r][l][1]);
                mr += dt;
            }
            wmoe[r] += mr;
        }
        DCK(cudaSetDevice(devs[0]));
        wsum[0] += e; wsum[1] += a; wsum[2] += aa; wsum[3] += m; wsum[4] += am;
        wsum[5] += hd; wsum[6] += dyn_ms;
        wsteps++;
        total_steps++;
        if (wsteps == 64) flush();
    }
    ~TpProf() { flush(); }
};
static TpProf g_prof;

// Opt-in per-chunk prefill stage profiler (HY4_PF_PROF=1, zero overhead when unset)
struct PfProf {
    bool on = false;
    double eg_ms = 0, idx_ms = 0, kv_ms = 0, attn_ms = 0, moe_ms = 0;
    long kv_batches = 0, kv_retries = 0, kv_fallbacks = 0, kv_uniq_tot = 0;
    clk::time_point t_start{};

    PfProf() {
        const char* s = getenv("HY4_PF_PROF");
        on = s && atoi(s) != 0;
    }
    void begin() {
        eg_ms = idx_ms = kv_ms = attn_ms = moe_ms = 0.0;
        kv_batches = kv_retries = kv_fallbacks = kv_uniq_tot = 0;
        t_start = clk::now();
    }
    void finish(int s, int n) {
        const double tot_ms = ms_since(t_start);
        const double attn_net = std::max(0.0, attn_ms - idx_ms - kv_ms);
        const double kv_gb = (double)kv_uniq_tot * KVW * 2.0 / 1e9;
        const double avg_u = kv_batches > 0 ? (double)kv_uniq_tot / (double)kv_batches : 0.0;
        logf_("HY4_PF_PROF pos=%d+%d: %.2f s (%.0f tok/s) [idx=%.2f kv_stage=%.2f attn=%.2f moe=%.2f eg=%.2f s] | "
              "kv: batches=%ld retries=%ld fallbacks=%ld avg_uniq=%.0f (%.2f GB)\n",
              s, n, tot_ms / 1e3, n / std::max(1e-6, tot_ms / 1e3),
              idx_ms / 1e3, kv_ms / 1e3, attn_net / 1e3, moe_ms / 1e3, eg_ms / 1e3,
              kv_batches, kv_retries, kv_fallbacks, avg_u, kv_gb);
    }
};
static PfProf g_pf_prof;

template <typename Fn>
static void run_dec_graph(Engine* E, int rank, RankState::DecGraphSlot& g, cudaStream_t st, Fn&& fn) {
    if (!E->graphs_on || g_prof.on || g.state == 3) {
        fn();
        return;
    }
    if (g.state == 2) {
        if (g.n_ar > 0) E->comm.graph_replay_prepare(rank, g.n_ar, st);
        DCK(cudaGraphLaunch(g.exec, st));
        return;
    }
    if (g.state == 0) {
        g.state = 1;
        fn();
        return;
    }
    cudaError_t ce = cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal);
    if (ce != cudaSuccess) {
        g.state = 3;
        fn();
        return;
    }
    E->comm.graph_capture_begin(rank);
    fn();
    const int n_ar = E->comm.graph_capture_end(rank);
    cudaGraph_t gr = nullptr;
    ce = cudaStreamEndCapture(st, &gr);
    if (ce != cudaSuccess || !gr) {
        if (gr) cudaGraphDestroy(gr);
        g.state = 3;
        fn();
        return;
    }
    cudaGraphExec_t ex = nullptr;
    ce = cudaGraphInstantiate(&ex, gr, 0);
    cudaGraphDestroy(gr);
    if (ce != cudaSuccess || !ex) {
        g.state = 3;
        fn();
        return;
    }
    g.exec = ex;
    g.n_ar = n_ar;
    g.state = 2;
    if (g.n_ar > 0) E->comm.graph_replay_prepare(rank, g.n_ar, st);
    DCK(cudaGraphLaunch(g.exec, st));
}

static void hc_mixes_rank(RankState& c, const RankLayer& W, int which, const float* h, int n,
                          float* pre, float* post, float* comb) {
    if (n <= MAXR) {
        k_hc_dot<<<dim3(NMIX + 1, n), 256, 0, c.st>>>(h, W.hc_fn[which], c.mix, c.ss);
    } else {
        sgemm(c.blas, h, HC * D, W.hc_fn[which], HC * D, c.mix, NMIX, n, NMIX, HC * D);
        k_sumsq<<<n, 256, 0, c.st>>>(h, HC * D, c.ss);
    }
    k_hc_finish<<<cdiv((size_t)n * 32, 256), 256, 0, c.st>>>(c.mix, c.ss, W.hc_scale[which], W.hc_base[which],
                                                             n, pre, post, comb);
}

static void engram_rank(Engine* E, int rank, int l, int s, int n) {
    const int li = eg_slot(l);
    DCHECK(li >= 0, "engram_rank: layer %d not Engram", l);
    RankState& c = E->R[rank];
    const RankLayer& W = c.L[l];
    const EgShared& EG = E->eg[li];
    constexpr int COLS = EG_NS * EG_ROWS;
    float* emb = (float*)c.phase;
    float* kv = emb + (size_t)EG_SUB * EG_DIM;
    const bool prefetched = (n <= EG_SUB) && E->eg_async.matches(E, s, n);

    for (int i0 = 0; i0 < n; i0 += EG_SUB) {
        const int m = std::min(EG_SUB, n - i0);
        if (!prefetched) {
            DCK(cudaEventSynchronize(c.ev_eg[li]));
            E->comm.bar.wait(rank);
            if (rank == 0) gather_engram_block(E, li, s + i0, m);
        } else if (rank == 0) {
            E->eg_async.wait_layer(li);
        }
        E->comm.bar.wait(rank);

        DCK(cudaMemcpyAsync(W.e_dstage, EG.h_stage, (size_t)m * COLS * EG_HD * (EG.is_i8 ? 1 : 2),
                            cudaMemcpyHostToDevice, c.st));
        if (EG.is_i8 && EG.use_scale && W.e_dsstage && EG.h_sstage)
            DCK(cudaMemcpyAsync(W.e_dsstage, EG.h_sstage, (size_t)m * COLS * 2, cudaMemcpyHostToDevice, c.st));
        DCK(cudaMemcpyAsync(W.e_dlive, EG.h_live, (size_t)m, cudaMemcpyHostToDevice, c.st));
        DCK(cudaEventRecord(c.ev_eg[li], c.st));

        if (EG.is_i8)
            k_eg_rows_i8<<<m * COLS, 128, 0, c.st>>>((const int8_t*)W.e_dstage,
                                                     EG.use_scale ? W.e_dsstage : nullptr, W.e_hnorm, m, emb);
        else
            k_eg_rows<<<m * COLS, 128, 0, c.st>>>((const bf16*)W.e_dstage, W.e_hnorm, m, emb);
        lin32(c, W.e_kv, (HC + 1) * D, EG_DIM, emb, EG_DIM, m, kv, (HC + 1) * D);
        k_eg_gate<<<dim3(m, HC), 256, 0, c.st>>>(kv, W.e_kvb, W.e_qk, W.e_sc, W.e_gamma,
                                                 W.e_dlive, c.h + (size_t)i0 * HC * D);
    }
}

static void hy4_indexer_rank(Engine* E, int rank, int l, int s, int n, int* selk) {
    static const bool g_noidx = getenv("HY4_NOIDX") && atoi(getenv("HY4_NOIDX")) != 0;
    if (g_noidx) {
        *selk = 0;
        return;
    }
    DCHECK(s + n <= E->o.maxctx, "hy4_indexer: pos %d > maxctx %d (layer %d)", s + n, E->o.maxctx, l);
    RankState& c = E->R[rank];
    const RankLayer& W = c.L[l];
    cudaStream_t st = c.st;
    const int owner = E->plan.idx_owner[l];

    if (rank == owner) {
        // Step 1: token keys -> gated 4-to-1 group pooling -> RMSNorm -> DSA RoPE -> W.x_ik + W.x_tail
        constexpr int KB = 2048;
        float* ktok = (float*)c.phase;
        float* raw = ktok + (size_t)KB * IDIM;
        float* vals = raw + (size_t)(KB + ICR) * IDIM;
        float* gates = vals + (size_t)(KB + ICR) * IDIM;
        for (int t0 = 0; t0 < n; t0 += KB) {
            const int m = std::min(KB, n - t0);
            const int sp = s + t0;
            lin32(c, W.x_wk_tok, IDIM, D, c.x + (size_t)t0 * D, D, m, ktok, IDIM);
            rms(st, ktok, IDIM, W.x_knorm_tok, ktok, IDIM, m, IDIM);
            const int g0 = sp / ICR;
            const int g1 = (sp + m) / ICR;
            const int ng = g1 - g0;
            if (ng > 0) {
                k_hy4_idx_gather<<<ng, IDIM, 0, st>>>(ktok, W.x_tail, sp, g0, raw);
                sgemm(c.blas, raw, IDIM, W.x_kv, IDIM, vals, IDIM, ng * ICR, IDIM, IDIM);
                sgemm(c.blas, raw, IDIM, W.x_kgate, IDIM, gates, IDIM, ng * ICR, IDIM, IDIM);
                k_hy4_idx_pool_otf<<<ng, IDIM, 0, st>>>(vals, gates, W.x_ape, W.x_knorm, c.rope_inv[1], g0, W.x_ik,
                                                        E->rope_delta, c.d_rope3_cur, s, n);
                if (E->h_x_ik[l]) {
                    DCK(cudaMemcpyAsync(E->h_x_ik[l] + (size_t)g0 * IDIM, W.x_ik + (size_t)g0 * IDIM,
                                        (size_t)ng * IDIM * 2, cudaMemcpyDeviceToHost, st));
                }
            }
            const int nt = std::min(m, XTAIL_RING);
            k_hy4_idx_write_tail<<<nt, IDIM, 0, st>>>(ktok, sp, m, W.x_tail);
        }
    }

    // Step 2: <= ITOPK context needs no pruning and no broadcast
    if (s + n <= ITOPK) {
        *selk = 0;
        return;
    }

    // Step 3: score & select top 511 history groups + causal tail -> c.sel[n][ITOPK].
    // For prefill (n >= ngpu * 16) with idx_shard ON, all GPUs score disjoint query slices in parallel
    // (using owner's W.x_ik or peer's c.ik_buf staged from E->h_x_ik[l]) and exchange via allgather_i32_slices.
    // 2D split-key launch on k_hy4_idx_pf saturates all SMs with zero reductions or FP reordering (bit-exact).
    static const bool g_idx_split = !(getenv("HY4_IDX_SPLIT") && atoi(getenv("HY4_IDX_SPLIT")) == 0);
    const int ngpu = E->plan.ngpu;
    const bool shard = E->idx_shard && ngpu > 1 && n >= ngpu * 16;
    const int T = (s + n) / ICR;

    if (shard) {
        if (rank == owner) DCK(cudaStreamSynchronize(st));
        E->comm.bar.wait(rank);
    }

    if (shard || rank == owner) {
        const int q0 = shard ? (n * rank) / ngpu : 0;
        const int q1 = shard ? (n * (rank + 1)) / ngpu : n;
        const int qn = q1 - q0;
        if (qn > 0) {
            const bf16* ik_ptr = W.x_ik;
            if (rank != owner) {
                DCK(cudaMemcpyAsync(c.ik_buf, E->h_x_ik[l], (size_t)T * IDIM * 2, cudaMemcpyHostToDevice, st));
                ik_ptr = c.ik_buf;
            }
            const size_t row_bytes = (size_t)IH * IDIM * 6 + (size_t)IH * 4 + (size_t)IGTOPK * 4 + (size_t)T * 4 + 2048;
            const int QB = std::max(1, std::min({qn, 64, (int)(c.phase_bytes / std::max<size_t>(row_bytes, 1))}));
            char* ptr = c.phase;
            auto take = [&](size_t bytes) -> void* {
                void* r = ptr;
                ptr += (bytes + 255) & ~(size_t)255;
                return r;
            };
            float* qi = (float*)take((size_t)QB * IH * IDIM * 4);
            bf16* qib = (bf16*)take((size_t)QB * IH * IDIM * 2);
            float* wi = (float*)take((size_t)QB * IH * 4);
            int* grp_ids = (int*)take((size_t)QB * IGTOPK * 4);
            float* sc = (float*)take((size_t)QB * T * 4);
            DCHECK(ptr <= c.phase + c.phase_bytes, "hy4_indexer phase overflow (layer %d T=%d QB=%d)", l, T, QB);
            const int ntile_max = (T + IPF_TK - 1) / IPF_TK;
            for (int b0 = q0; b0 < q1; b0 += QB) {
                const int nb = std::min(QB, q1 - b0);
                const int pos0 = s + b0;
                if (pos0 + nb <= ITOPK) {
                    k_hy4_idx_expand<<<nb, 256, 0, st>>>(grp_ids, pos0, c.sel + (size_t)b0 * ITOPK);
                    continue;
                }
                lin32(c, W.x_wq, IH * IDIM, QLR, c.qr + (size_t)b0 * QLR, QLR, nb, qi, IH * IDIM);
                rope(st, qi, IH * IDIM, nb, IH, IDIM, c.rope_inv[1], pos0 + E->rope_delta, 1, 0,
                     c.d_rope3_cur ? (c.d_rope3_cur + (size_t)b0 * 3) : nullptr);
                k_to_bf16s<<<cdiv((size_t)nb * IH * IDIM, 256), 256, 0, st>>>(qi, IH * IDIM, nb, IH * IDIM, qib, IH * IDIM);
                lin32(c, W.x_wproj, IH, D, c.x + (size_t)b0 * D, D, nb, wi, IH);
                if (n <= MAXR) {
                    k_hy4_idx_sr<<<cdiv(T, IDXSR_NT), IDXSR_NT, 0, st>>>(qib, wi, nb, ik_ptr, T, pos0, sc, T);
                } else {
                    const int bx = (int)cdiv((size_t)nb, HY4_IPF_R);
                    const int ns = g_idx_split ? std::max(1, std::min({std::max(1, ntile_max / 2), (int)cdiv(328, bx), 32})) : 1;
                    k_hy4_idx_pf<<<dim3(bx, ns), 256, 0, st>>>(qib, wi, nb, ik_ptr, T, pos0, sc, T);
                }
                k_topk<<<nb, 1024, 0, st>>>(sc, T, T, IGTOPK - 1, grp_ids, IGTOPK, nullptr, 0);
                k_hy4_idx_expand<<<nb, 256, 0, st>>>(grp_ids, pos0, c.sel + (size_t)b0 * ITOPK);
            }
        }
    }

    // Exchange c.sel[n][ITOPK] across all peers, then save last pass's rows for DFly2 target layers
    if (shard) {
        int off_e[HY4_MAX_GPUS] = {};
        int cnt_e[HY4_MAX_GPUS] = {};
        for (int g = 0; g < ngpu; g++) {
            const int g0 = (n * g) / ngpu;
            const int g1 = (n * (g + 1)) / ngpu;
            off_e[g] = g0 * ITOPK;
            cnt_e[g] = (g1 - g0) * ITOPK;
        }
        E->comm.allgather_i32_slices(rank, c.sel, off_e, cnt_e, st);
    } else {
        E->comm.bcast_i32(rank, owner, c.sel, c.sel, n * ITOPK, st);
    }
    if (W.x_ver_sel) {
        const int nrows = n <= MAXR ? n : 1;
        const int* src_sel = n <= MAXR ? c.sel : (c.sel + (size_t)(n - 1) * ITOPK);
        DCK(cudaMemcpyAsync(W.x_ver_sel, src_sel, (size_t)nrows * ITOPK * 4, cudaMemcpyDeviceToDevice, st));
    }
    *selk = ITOPK;
}

static void attention_rank(Engine* E, int rank, int l, int s, int n, bool skip_pre = false, bool skip_post = false) {
    RankState& c = E->R[rank];
    const RankLayer& W = c.L[l];
    cudaStream_t st = c.st;
    const bool dsa = is_dsa(l);
    const int anh = W.anh;
    const int kind = dsa ? 1 : 0;

    // 1. Replicated q_a + kv_a projections, norms, and k_rope
    if (!skip_pre) {
        lin32(c, W.a_wq_a, QLR, D, c.x, D, n, c.qr, QLR);
        rms(st, c.qr, QLR, W.a_qnorm, c.qr, QLR, n, QLR);
    }

    const bool host_kv = dsa && E->kv_in_ram;
    const bool stage_direct = host_kv && (s + n <= KV_STAGE_ROWS) && (n > MAXR || s + n <= ITOPK);
    bf16* kvb = nullptr;
    int kvm = -1;
    int att_pos0 = s;

    {
        float* kv = c.ao;  // temporary [n][KVW]
        if (!skip_pre) {
            lin32(c, W.a_wkv_a, KVW, D, c.x, D, n, kv, KVW);
            rms(st, kv, KVW, W.a_kvnorm, kv, KVW, n, HD);
        }
        rope(st, kv, KVW, n, 1, KVW, c.rope_inv[kind], s + E->rope_delta, 1, 0, c.d_rope3_cur);

        if (!dsa) {
            if (n > MAXR) {
                // SWA prefill: copy live [s - prev .. s) out of W.kvw BEFORE touching W.kvw, write all n
                // new rows to linear scratch c.kvs, then persist only the last min(n, ARING) rows into W.kvw
                // so prev is never clobbered and no two threads race on the same ring slot when n > ARING.
                const int prev = std::min(s, WIN);
                if (prev > 0) k_swa_ring_in<<<prev, 128, 0, st>>>(W.kvw, s, prev, W.kmask, c.kvs);
                k_kv_store<<<cdiv((size_t)n * KVW, 256), 256, 0, st>>>(kv, KVW, n, KVW, c.kvs, KVW, prev, -1);
                const int keep = std::min(n, ARING);
                const int off = n - keep;
                k_kv_store<<<cdiv((size_t)keep * KVW, 256), 256, 0, st>>>(
                    kv + (size_t)off * KVW, KVW, keep, KVW, W.kvw, KVW, s + off, W.kmask);
                kvb = c.kvs;
                kvm = -1;
                att_pos0 = prev;
            } else {
                // SWA decode / verify (n <= MAXR << ARING - WIN): safe direct ring update
                k_kv_store<<<cdiv((size_t)n * KVW, 256), 256, 0, st>>>(kv, KVW, n, KVW, W.kvw, KVW, s, W.kmask);
                kvb = W.kvw;
                kvm = W.kmask;
                att_pos0 = s;
            }
        } else if (stage_direct) {
            if (s > 0) {
                if (n <= MAXR) {
                    // SM coalesced copy from mapped host KV avoids H2D copy-engine blocking behind c.cp admissions
                    const size_t n_u4 = (size_t)s * (KVW / 8);
                    k_kv_copy_bf16<<<(unsigned)std::min<size_t>(256, cdiv(n_u4, 256)), 256, 0, st>>>(
                        W.d_kvw_host, c.kv_stage, n_u4);
                } else {
                    DCK(cudaMemcpyAsync(c.kv_stage, E->h_kvw[l], (size_t)s * KVW * 2, cudaMemcpyHostToDevice, st));
                }
            }
            k_kv_store<<<cdiv((size_t)n * KVW, 256), 256, 0, st>>>(kv, KVW, n, KVW, c.kv_stage, KVW, s, -1);
            if (rank == 0)
                DCK(cudaMemcpyAsync(E->h_kvw[l] + (size_t)s * KVW, c.kv_stage + (size_t)s * KVW,
                                    (size_t)n * KVW * 2, cudaMemcpyDeviceToHost, st));
            kvb = c.kv_stage;
            kvm = -1;
            att_pos0 = s;
        } else if (host_kv) {
            // Race-free host KV: every rank keeps current [s..s+n) in local VRAM c.kv_cur;
            // rank 0 commits c.kv_cur -> E->h_kvw[l] D2H (strictly visible after this layer's AllReduce).
            k_kv_store<<<cdiv((size_t)n * KVW, 256), 256, 0, st>>>(kv, KVW, n, KVW, c.kv_cur, KVW, 0, -1);
            if (rank == 0)
                DCK(cudaMemcpyAsync(E->h_kvw[l] + (size_t)s * KVW, c.kv_cur,
                                    (size_t)n * KVW * 2, cudaMemcpyDeviceToHost, st));
            kvb = W.d_kvw_host;
            kvm = -1;
            att_pos0 = s;
        } else {
            k_kv_store<<<cdiv((size_t)n * KVW, 256), 256, 0, st>>>(kv, KVW, n, KVW, W.kvw, KVW, s, -1);
            kvb = W.kvw;
            kvm = -1;
            att_pos0 = s;
        }
    }

    // 2. DSA FlashCompressedIndexer (owned by idx_owner[l], broadcast c.sel when s + n > ITOPK)
    const bool pfp = g_pf_prof.on && rank == 0 && n > MAXR;
    int hy4_nsel = 0;
    if (dsa) {
        clk::time_point ti0{};
        if (pfp) {
            DCK(cudaStreamSynchronize(st));
            ti0 = clk::now();
        }
        hy4_indexer_rank(E, rank, l, s, n, &hy4_nsel);
        if (pfp) {
            DCK(cudaStreamSynchronize(st));
            g_pf_prof.idx_ms += ms_since(ti0);
        }
    }
    const bool use_sel = hy4_nsel > 0;
    const int wlen_eff = use_sel ? 0 : (dsa ? std::min(ITOPK, s + n) : WIN);
    if (host_kv && !stage_direct && !use_sel) {
        // Only reachable with HY4_NOIDX=1 past 16K context: ensure rank 0's D2H landed before peer reads
        if (rank == 0) DCK(cudaStreamSynchronize(st));
        E->comm.bar.wait(rank);
    }

    // 3. Local-head attention sub-blocks
    const int SQ = std::min(ATT_SQ, E->o.chunk);
    float* q = (float*)c.phase;
    float* o = q + (size_t)SQ * anh * KVW;
    float* v = o + (size_t)SQ * anh * HD;

    // [hy4-kv-big] Zero-extra-VRAM chunk-level KV staging into the unused tail [pfs_used[buf]..pfs_cap) of
    // pfs_ring[l & 1] (~250-320 MB = 218K-280K KV rows!), using c.kv_stage (18 MiB) as a 1M-slot dedup hash table
    // and remapping c.sel in-place. Eliminates mini-batch halving, PCIe KV thrashing, and fragmented attn grids!
    const bool g_kv_big = E->kv_big_stage;
    const int pfs_buf_id = l & 1;
    const int pfs_used_slots = (E->pf_use_pfs && E->pf_use_lookahead) ? c.pfs_used[pfs_buf_id] : 0;
    const int pfs_free_slots = (E->pf_use_pfs && !E->all_vram && E->pfs_cap > pfs_used_slots)
                                   ? (E->pfs_cap - pfs_used_slots) : 0;
    const int big_cap = (g_kv_big && pfs_free_slots > 0)
                            ? std::min(KV_BIG_MAX_UNIQ, (int)(((size_t)pfs_free_slots * c.rp.sl_bytes) / ((size_t)KVW * 2)))
                            : 0;
    const bool use_big_stage = (n > MAXR && E->o.attn_tc && host_kv && !stage_direct && use_sel && big_cap >= 32768);
    bf16* const big_stage_buf = use_big_stage
                                    ? reinterpret_cast<bf16*>(
                                          c.pfs_buf(pfs_buf_id, E->base_slots_total, E->pfs_cap) +
                                          (size_t)pfs_used_slots * c.rp.sl_bytes)
                                    : nullptr;
    int* const big_ht_k = reinterpret_cast<int*>(c.kv_stage);
    int* const big_ht_v = big_ht_k + KV_BIG_HT_SIZE;
    int* const big_uniq = big_ht_v + KV_BIG_HT_SIZE;
    int big_staged_end = 0;
    int big_cur_span = n;
    bool big_used_ring = false;

    // [hy4-kv-adapt] Fallback adaptive host-RAM KV staging into c.deq (32 MB = 29,127 KV rows) when big_stage off.
    static const bool g_kv_adapt = !(getenv("HY4_KV_STAGE_ADAPT") && atoi(getenv("HY4_KV_STAGE_ADAPT")) == 0);
    const int deq_cap = (int)(c.deq_elems / KVW);
    const bool use_deq_stage = g_kv_adapt && (deq_cap > KV_STAGE_ROWS) &&
                               ((size_t)deq_cap * 4 <= (size_t)KV_STAGE_ROWS * KVW * 2);
    const int stage_cap = use_deq_stage ? std::min(deq_cap, KV_HT_SIZE / 2) : KV_STAGE_ROWS;
    bf16* const stage_buf = use_deq_stage ? c.deq : c.kv_stage;
    int* const uniq_buf = use_deq_stage ? reinterpret_cast<int*>(c.kv_stage) : c.kv_uniq;
    int cur_ms = KV_STAGE_MS;

    for (int b0 = 0; b0 < n; b0 += SQ) {
        const int m = std::min(SQ, n - b0);
        // Chunk-level big KV staging before lin32(a_wq_abs) when advancing past previous staged span
        bool b0_in_big = false;
        if (use_big_stage) {
            if (b0 < big_staged_end) {
                b0_in_big = true;
            } else {
                clk::time_point tk0{};
                if (pfp) {
                    DCK(cudaStreamSynchronize(st));
                    tk0 = clk::now();
                }
                int span = std::min(big_cur_span, n - b0);
                // Keep span a multiple of SQ whenever span >= SQ so every inner b0 block aligns cleanly
                if (span > SQ) span = (span / SQ) * SQ;
                int* const sel_span = c.sel + (size_t)b0 * ITOPK;
                bool ok = false;
                for (;;) {
                    const int total = span * ITOPK;
                    k_kv_dedup_clear_big<<<cdiv(KV_BIG_HT_SIZE, 256), 256, 0, st>>>(big_ht_k, c.kv_stat);
                    k_kv_dedup_insert_big<<<cdiv(total, 256), 256, 0, st>>>(
                        sel_span, total, big_ht_k, big_ht_v, big_uniq, c.kv_stat, big_cap);
                    DCK(cudaMemcpyAsync(c.h_kv_stat, c.kv_stat, 8, cudaMemcpyDeviceToHost, st));
                    DCK(cudaStreamSynchronize(st));
                    if (c.h_kv_stat[1] == 0 && c.h_kv_stat[0] <= big_cap) {
                        ok = true;
                        break;
                    }
                    if (span <= SQ) break;
                    span = std::max(SQ, (span >> 1) / SQ * SQ);
                    big_cur_span = span;
                    if (pfp) g_pf_prof.kv_retries++;
                }
                if (ok) {
                    const int total = span * ITOPK;
                    k_kv_dedup_remap_big_inplace<<<cdiv(total, 256), 256, 0, st>>>(sel_span, total, big_ht_k, big_ht_v);
                    if (c.h_kv_stat[0] > 0) {
                        k_kv_gather_uniq_tp<<<c.h_kv_stat[0], 96, 0, st>>>(
                            W.d_kvw_host, c.kv_cur, s, n, big_uniq, c.kv_stat, big_stage_buf, big_cap);
                    }
                    big_staged_end = b0 + span;
                    b0_in_big = true;
                    big_used_ring = true;
                    if (pfp) {
                        DCK(cudaStreamSynchronize(st));
                        g_pf_prof.kv_ms += ms_since(tk0);
                        g_pf_prof.kv_batches++;
                        g_pf_prof.kv_uniq_tot += c.h_kv_stat[0];
                    }
                    if (span < n && c.h_kv_stat[0] * 5 <= big_cap * 2) {
                        big_cur_span = std::min(n, span << 1);
                    }
                } else if (pfp) {
                    DCK(cudaStreamSynchronize(st));
                    g_pf_prof.kv_ms += ms_since(tk0);
                }
            }
        }

        lin32(c, W.a_wq_abs, anh * KVW, QLR, c.qr + (size_t)b0 * QLR, QLR, m, q, anh * KVW);
        rope(st, q, anh * KVW, m, anh, KVW, c.rope_inv[kind], s + b0 + E->rope_delta, 1, 0,
             c.d_rope3_cur ? (c.d_rope3_cur + (size_t)b0 * 3) : nullptr);

        const int* sel_eff = use_sel ? (c.sel + (size_t)b0 * ITOPK) : nullptr;
        const bf16* ckv_eff = use_sel ? kvb : nullptr;
        int nsplit = 1, nk_a = 1 << 30;
        if (m <= MAXR) {
            const int nk = use_sel ? hy4_nsel : std::min(wlen_eff, att_pos0 + b0 + m);
            nsplit = std::max(1, std::min(32, (nk + AT_KT - 1) / AT_KT));
            nk_a = nk;
        }

        if (m > MAXR && E->o.attn_tc) {
            const unsigned nht = cdiv((size_t)anh, HY4_TC_NH);
            if (b0_in_big) {
                k_attn_tc2_hy4<<<dim3(m, nht), 256, HY4_TC_SMEM, st>>>(
                    q, att_pos0 + b0, big_stage_buf, big_stage_buf, sel_eff, hy4_nsel, ITOPK, W.a_sink, o, wlen_eff, anh);
            } else if (host_kv && !stage_direct && use_sel) {
                for (int q0 = 0; q0 < m; ) {
                    int mm = std::min(cur_ms, m - q0);
                    const int* sel_q = sel_eff + (size_t)q0 * ITOPK;
                    clk::time_point tk0{};
                    if (pfp) {
                        DCK(cudaStreamSynchronize(st));
                        tk0 = clk::now();
                    }
                    bool staged = false;
                    for (;;) {
                        const int total = mm * ITOPK;
                        k_kv_dedup_clear<<<cdiv(KV_HT_SIZE, 256), 256, 0, st>>>(c.kv_ht_k, c.kv_stat);
                        k_kv_dedup_insert<<<cdiv(total, 256), 256, 0, st>>>(
                            sel_q, total, c.kv_ht_k, c.kv_ht_v, uniq_buf, c.kv_stat, stage_cap);
                        DCK(cudaMemcpyAsync(c.h_kv_stat, c.kv_stat, 8, cudaMemcpyDeviceToHost, st));
                        DCK(cudaStreamSynchronize(st));
                        if (c.h_kv_stat[1] == 0 && c.h_kv_stat[0] <= stage_cap) {
                            staged = true;
                            break;
                        }
                        if (!g_kv_adapt || mm <= 1) break;
                        mm = std::max(1, mm >> 1);
                        cur_ms = mm;
                        if (pfp) g_pf_prof.kv_retries++;
                    }
                    const bf16* kv_q = kvb;
                    const bf16* ckv_q = ckv_eff;
                    const int* sel_use = sel_q;
                    if (staged) {
                        const int total = mm * ITOPK;
                        k_kv_dedup_remap<<<cdiv(total, 256), 256, 0, st>>>(
                            sel_q, total, c.kv_ht_k, c.kv_ht_v, c.kv_sel);
                        if (c.h_kv_stat[0] > 0)
                            k_kv_gather_uniq_tp<<<c.h_kv_stat[0], 96, 0, st>>>(
                                W.d_kvw_host, c.kv_cur, s, n, uniq_buf, c.kv_stat, stage_buf, stage_cap);
                        kv_q = stage_buf;
                        ckv_q = stage_buf;
                        sel_use = c.kv_sel;
                        if (pfp) g_pf_prof.kv_uniq_tot += c.h_kv_stat[0];
                        if (g_kv_adapt && mm == cur_ms && cur_ms < KV_STAGE_MS &&
                            c.h_kv_stat[0] * 5 <= stage_cap * 2) {
                            cur_ms = std::min(KV_STAGE_MS, cur_ms << 1);
                        }
                    } else if (pfp) {
                        g_pf_prof.kv_fallbacks++;
                    }
                    if (pfp) {
                        DCK(cudaStreamSynchronize(st));
                        g_pf_prof.kv_ms += ms_since(tk0);
                        g_pf_prof.kv_batches++;
                    }
                    k_attn_tc2_hy4<<<dim3(mm, nht), 256, HY4_TC_SMEM, st>>>(
                        q + (size_t)q0 * anh * KVW, att_pos0 + b0 + q0, kv_q, ckv_q, sel_use,
                        hy4_nsel, ITOPK, W.a_sink, o + (size_t)q0 * anh * HD, wlen_eff, anh);
                    q0 += mm;
                }
            } else {
                k_attn_tc2_hy4<<<dim3(m, nht), 256, HY4_TC_SMEM, st>>>(
                    q, att_pos0 + b0, kvb, ckv_eff, sel_eff, hy4_nsel, ITOPK, W.a_sink, o, wlen_eff, anh);
            }
        } else {
            const bf16* kvb_run = kvb;
            const bf16* ckv_run = ckv_eff;
            const int* sel_run = sel_eff;
            if (host_kv && !stage_direct && use_sel && m <= MAXR) {
                const int total = m * ITOPK;
                k_kv_dedup_clear<<<cdiv(KV_HT_SIZE, 256), 256, 0, st>>>(c.kv_ht_k, c.kv_stat);
                k_kv_dedup_insert<<<cdiv(total, 256), 256, 0, st>>>(
                    sel_eff, total, c.kv_ht_k, c.kv_ht_v, c.kv_uniq, c.kv_stat, KV_STAGE_ROWS);
                k_kv_dedup_remap<<<cdiv(total, 256), 256, 0, st>>>(
                    sel_eff, total, c.kv_ht_k, c.kv_ht_v, c.kv_sel);
                k_kv_gather_uniq_tp<<<total, 96, 0, st>>>(
                    W.d_kvw_host, c.kv_cur, s, n, c.kv_uniq, c.kv_stat, c.kv_stage);
                kvb_run = c.kv_stage;
                ckv_run = c.kv_stage;
                sel_run = c.kv_sel;
            }
            const unsigned nhg = cdiv((size_t)anh, AT_HG);
            const auto kern = ((long long)nsplit * AT_KT >= nk_a) ? k_attn_s : k_attn;
            kern<<<dim3(m, nhg, nsplit), 256, AT_SMEM, st>>>(
                q, att_pos0 + b0, kvb_run, ckv_run, sel_run, hy4_nsel, ITOPK, W.a_sink, o,
                nsplit, c.part, 0, -1, wlen_eff, 0, kvm, nullptr, nullptr, nullptr, anh);
            if (nsplit > 1)
                k_attn_comb<<<dim3(m, anh), 256, 0, st>>>(c.part, nsplit, W.a_sink, o, 0, 0, nullptr, nullptr, nullptr, anh);
        }

        if (skip_post) continue;

        // Per-head V projection (fused 16B GEMV on decode, strided batched cuBLAS on prefill), gate, local o_proj
        if (m <= MAXR) {
            const unsigned nb_wv = cdiv((size_t)anh * VD, 8);
            switch (m) {
                case 1: k_wv_gemv_bf16<1><<<nb_wv, 256, 0, st>>>(W.a_wv, anh, o, v); break;
                case 2: k_wv_gemv_bf16<2><<<nb_wv, 256, 0, st>>>(W.a_wv, anh, o, v); break;
                case 3: k_wv_gemv_bf16<3><<<nb_wv, 256, 0, st>>>(W.a_wv, anh, o, v); break;
                case 4: k_wv_gemv_bf16<4><<<nb_wv, 256, 0, st>>>(W.a_wv, anh, o, v); break;
                case 5: k_wv_gemv_bf16<5><<<nb_wv, 256, 0, st>>>(W.a_wv, anh, o, v); break;
                case 6: k_wv_gemv_bf16<6><<<nb_wv, 256, 0, st>>>(W.a_wv, anh, o, v); break;
                case 7: k_wv_gemv_bf16<7><<<nb_wv, 256, 0, st>>>(W.a_wv, anh, o, v); break;
                default: k_wv_gemv_bf16<8><<<nb_wv, 256, 0, st>>>(W.a_wv, anh, o, v); break;
            }
        } else {
            bf16* ob = (bf16*)q;
            k_to_bf16s<<<cdiv((size_t)m * anh * HD, 256), 256, 0, st>>>(o, anh * HD, m, anh * HD, ob, anh * HD);
            const float one = 1.f, zero = 0.f;
            DCHECK(cublasGemmStridedBatchedEx(
                       c.blas, CUBLAS_OP_T, CUBLAS_OP_N, VD, m, HD, &one, W.a_wv, CUDA_R_16BF, HD, (long long)VD * HD,
                       ob, CUDA_R_16BF, anh * HD, HD, &zero, v, CUDA_R_32F, anh * VD, VD, anh,
                       CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) == CUBLAS_STATUS_SUCCESS,
                   "hy4-tp kv_b V layer %d rank %d", l, rank);
        }
        float* g = o;
        lin32(c, W.a_wgate, anh * VD, D, c.x + (size_t)b0 * D, D, m, g, anh * VD);
        k_gate_mul<<<cdiv((size_t)m * anh * VD, 256), 256, 0, st>>>(v, g, m, anh * VD, anh * VD);
        lin32(c, W.a_wo, D, anh * VD, v, anh * VD, m, c.ao + (size_t)b0 * D, D);
    }

    if (big_used_ring && !E->pf_use_lookahead) {
        DCK(cudaEventRecord(c.pfs_free[pfs_buf_id], st));
    }

    if (skip_post) return;

    // 4. AllReduce partial o_proj across all ranks, then post_proj_norm
    if (rank == 0 && n == 1 && g_prof.on) g_prof.rec(l, 2, st);
    E->comm.allreduce_f32(rank, c.ao, c.ao, n * D, st);
    rms(st, c.ao, D, W.a_onorm, c.ao, D, n, D);
}

static void dense_mlp_rank(Engine* E, int rank, int l, int n) {
    RankState& c = E->R[rank];
    const RankLayer& W = c.L[l];
    cudaStream_t st = c.st;
    const int d_inter = c.rp.d_inter;
    const int SQ = std::min(ATT_SQ, E->o.chunk);
    for (int b0 = 0; b0 < n; b0 += SQ) {
        const int m = std::min(SQ, n - b0);
        float* H = (float*)c.phase;
        float* h = H + (size_t)m * 2 * d_inter;
        lin32(c, W.m_d_gate, d_inter, D, c.x + (size_t)b0 * D, D, m, H, 2 * d_inter);
        lin32(c, W.m_d_up, d_inter, D, c.x + (size_t)b0 * D, D, m, H + d_inter, 2 * d_inter);
        k_glu_rows<<<cdiv((size_t)m * d_inter, 256), 256, 0, st>>>(H, c.ones, m, h, NO_CLAMP, d_inter);
        lin32(c, W.m_d_down, D, d_inter, h, d_inter, m, c.ao + (size_t)b0 * D, D);
    }
    if (n == 1 && g_prof.on) {
        if (rank == 0) g_prof.rec(l, 4, st);
        g_prof.rec_moe(rank, l, 1, st);
    }
    E->comm.allreduce_f32(rank, c.ao, c.ao, n * D, st);
    rms(st, c.ao, D, W.m_d_norm, c.ao, D, n, D);
}

// ---------------------------------------------------------------- synchronized dynamic LFU + static prior pool

static void record_decode_routes(Engine* E, int R_rows) {
    if (!E || E->route_dump_path.empty() || R_rows <= 0) return;
    const int M = R_rows * TOPK;
    for (int l = 1; l < NL; l++) {
        const int* ids = E->h_dec_rids[l];
        const float* rw = E->h_dec_rw[l];
        for (int i = 0; i < M; i++) {
            if (rw[i] == 0.f) continue;
            const int e = ids[i];
            if (e >= 0 && e < NE) E->route_cnt[l][e]++;
        }
    }
    E->route_toks += (uint64_t)R_rows;
}

static void dyn_apply_all(Engine* E, bool force_sync) {
    if (E->total_pool_slots <= 0 || E->all_vram) return;
    const int ngpu = E->plan.ngpu;
    for (int l = 1; l < NL; l++) {
        DynLayer& D_ = E->dyn[l];
        if (D_.pend_ops.empty()) continue;
        bool ready = true;
        for (int r = 0; r < ngpu; r++) {
            DCK(cudaSetDevice(E->R[r].dev));
            if (force_sync) {
                DCK(cudaEventSynchronize(E->R[r].ev_adm[l]));
            } else {
                cudaError_t q = cudaEventQuery(E->R[r].ev_adm[l]);
                if (q == cudaErrorNotReady) {
                    ready = false;
                    break;
                }
                DCK(q);
            }
        }
        if (!ready) continue;

        for (const auto& op : D_.pend_ops) {
            if (op.victim >= 0 && D_.h_dslot[op.victim] == op.gslot) D_.h_dslot[op.victim] = -1;
            D_.h_dslot[op.e] = op.gslot;
            D_.dyn_e[op.j] = op.e;
            D_.pend_e[op.j] = -1;
        }
        // Enqueue tiny device slot-table updates on every rank's main stream
        for (int r = 0; r < ngpu; r++) {
            RankState& c = E->R[r];
            DCK(cudaSetDevice(c.dev));
            int* dslot = c.L[l].d_dslot;
            for (const auto& op : D_.pend_ops) {
                if (op.victim >= 0) k_set_i32<<<1, 1, 0, c.st>>>(dslot, op.victim, -1);
                k_set_i32<<<1, 1, 0, c.st>>>(dslot, op.e, op.gslot);
            }
        }
        D_.pend_ops.clear();
    }
    DCK(cudaSetDevice(E->R[0].dev));
}

// Reclaim borrowed tail slots [base_slots_total .. total_pool_slots-1] from decode LFU before prefill uses pfs_ring[2].
static void evict_borrowed_slots_host(Engine* E, bool evicted_layer[NL]) {
    for (int l = 0; l < NL; l++) evicted_layer[l] = false;
    if (E->total_pool_slots <= 0 || E->all_vram || E->pfs_cap <= 0) return;
    dyn_apply_all(E, true);
    for (int l = 1; l < NL; l++) {
        DynLayer& D_ = E->dyn[l];
        for (int j = D_.base_slots; j < D_.nslots; j++) {
            const int ve = D_.dyn_e[j];
            if (ve >= 0) {
                if (D_.h_dslot[ve] == D_.slot_ids[j]) D_.h_dslot[ve] = -1;
                D_.dyn_e[j] = -1;
                evicted_layer[l] = true;
            }
            D_.pend_e[j] = -1;
        }
    }
}

// Whole-layer coalesced async H2D of all non-resident cold experts of layer `l` into pfs_ring[l & 1] on `c.cp`.
static void pfs_copy_layer(Engine* E, int rank, int l) {
    if (l < 1 || l >= NL || E->pfs_cap <= 0 || E->all_vram) return;
    RankState& c = E->R[rank];
    const RankLayer& W = c.L[l];
    const DynLayer& D_ro = E->dyn[l];
    const int buf = l & 1;
    int* map = c.pfs_map[buf];
    for (int e = 0; e < NE; e++) map[e] = -1;
    DCK(cudaStreamWaitEvent(c.cp, c.pfs_free[buf], 0));
    if (D_ro.ncold > 0 && W.h_arena) {
        uint8_t* const dst_base = c.pfs_buf(buf, E->base_slots_total, E->pfs_cap);
        const char* const src_base = W.h_arena;
        const size_t slb = c.rp.sl_bytes;
        int dst = 0;
        int run_src = -1, run_dst = -1, run_len = 0;
        auto flush_run = [&]() {
            if (run_len > 0) {
                DCK(cudaMemcpyAsync(dst_base + (size_t)run_dst * slb,
                                    src_base + (size_t)run_src * slb,
                                    (size_t)run_len * slb, cudaMemcpyHostToDevice, c.cp));
                run_len = 0;
            }
        };
        for (int cidx = 0; cidx < D_ro.ncold && dst < E->pfs_cap; cidx++) {
            const int e = D_ro.cold_e[cidx];
            if (D_ro.h_dslot[e] >= 0) {
                flush_run();
                continue;
            }
            map[e] = dst;
            if (run_len == 0) {
                run_src = cidx;
                run_dst = dst;
                run_len = 1;
            } else if (cidx == run_src + run_len && dst == run_dst + run_len) {
                run_len++;
            } else {
                flush_run();
                run_src = cidx;
                run_dst = dst;
                run_len = 1;
            }
            dst++;
        }
        flush_run();
        c.pfs_used[buf] = dst;
    } else {
        c.pfs_used[buf] = 0;
    }
    DCK(cudaEventRecord(c.pfs_rdy[buf], c.cp));
}

// On-demand coalesced async H2D of only the routed cold experts in E->pf_order (used for small prefill chunks MAXR < n < pfs_min_n).
static void pfs_copy_ondemand(Engine* E, int rank, int l) {
    RankState& c = E->R[rank];
    const RankLayer& W = c.L[l];
    const DynLayer& D_ro = E->dyn[l];
    const int buf = l & 1;
    int* map = c.pfs_map[buf];
    for (int e = 0; e < NE; e++) map[e] = -1;
    DCK(cudaStreamWaitEvent(c.cp, c.pfs_free[buf], 0));
    if (D_ro.ncold > 0 && W.h_arena) {
        uint8_t* const dst_base = c.pfs_buf(buf, E->base_slots_total, E->pfs_cap);
        const char* const src_base = W.h_arena;
        const size_t slb = c.rp.sl_bytes;
        int dst = 0;
        int run_src = -1, run_dst = -1, run_len = 0;
        auto flush_run = [&]() {
            if (run_len > 0) {
                DCK(cudaMemcpyAsync(dst_base + (size_t)run_dst * slb,
                                    src_base + (size_t)run_src * slb,
                                    (size_t)run_len * slb, cudaMemcpyHostToDevice, c.cp));
                run_len = 0;
            }
        };
        for (int e : E->pf_order) {
            if (dst >= E->pfs_cap) break;
            if (D_ro.h_dslot[e] >= 0) continue;
            const int cidx = D_ro.h_cold_idx[e];
            if (cidx < 0) continue;
            map[e] = dst;
            if (run_len == 0) {
                run_src = cidx;
                run_dst = dst;
                run_len = 1;
            } else if (cidx == run_src + run_len && dst == run_dst + run_len) {
                run_len++;
            } else {
                flush_run();
                run_src = cidx;
                run_dst = dst;
                run_len = 1;
            }
            dst++;
        }
        flush_run();
        c.pfs_used[buf] = dst;
    } else {
        c.pfs_used[buf] = 0;
    }
    DCK(cudaEventRecord(c.pfs_rdy[buf], c.cp));
}

static void dyn_update_decode(Engine* E, int R_rows, StepTimes* tm) {
    if (E->total_pool_slots <= 0 || E->all_vram || !E->o.dyn) return;
    E->dyn_clock += R_rows;
    const int t = E->dyn_clock;
    const int ngpu = E->plan.ngpu;
    const float decay = E->o.dyn_decay;
    const int win = E->o.dyn_window;
    const float margin = E->o.dyn_margin;
    const int M = R_rows * TOPK;
    const bool dual = E->dual_ema;
    constexpr float DF_FAST = 0.85f, DF_SLOW = 0.96f, WS_SLOW = 0.45f;
    const int step_cap = E->bg_bound ? E->admit_step_cap : (NL * 2);
    int step_admits = 0;

    // Staggered NBIO-2-first rank order for TP=4: start shared-NBIO odd ranks (1, 3) before (0, 2)
    int r_order[HY4_MAX_GPUS];
    if (E->bg_bound && ngpu == 4) {
        r_order[0] = 1; r_order[1] = 3; r_order[2] = 0; r_order[3] = 2;
    } else {
        for (int r = 0; r < ngpu; r++) r_order[r] = r;
    }

    for (int l = 1; l < NL; l++) {
        DynLayer& D_ = E->dyn[l];
        const int* ids = E->h_dec_rids[l];
        const float* rw = E->h_dec_rw[l];

        // Count occurrences per expert in this pass (multi-row reuse weighting for DualEMA!)
        int e_cnt[MAXR * TOPK];
        int e_uniq[MAXR * TOPK];
        int n_u = 0;
        for (int i = 0; i < M; i++) {
            if (rw[i] == 0.f) continue;
            const int e = ids[i];
            if (e < 0 || e >= NE) continue;
            const bool res = D_.h_dslot[e] >= 0;
            if (tm) {
                if (res) { tm->nhot++; tm->ndyn++; }
                else { tm->ncold++; }
            }
            int u = -1;
            for (int j = 0; j < n_u; j++) { if (e_uniq[j] == e) { u = j; break; } }
            if (u < 0) { u = n_u++; e_uniq[u] = e; e_cnt[u] = 0; }
            e_cnt[u]++;
        }

        std::vector<int> cands;
        for (int u = 0; u < n_u; u++) {
            const int e = e_uniq[u];
            const int cnt = e_cnt[u];
            const bool res = D_.h_dslot[e] >= 0;
            const float dt = (float)(t - D_.score_t[e]);
            const float inc = dual ? (1.0f + 0.5f * (float)(cnt - 1)) : (float)cnt;
            D_.score[e] = D_.score[e] * powf(decay, dt) + (float)cnt;
            if (dual && !D_.score_fast.empty()) {
                D_.score_fast[e] = D_.score_fast[e] * powf(DF_FAST, dt) + inc;
                D_.score_slow[e] = D_.score_slow[e] * powf(DF_SLOW, dt) + inc;
            }
            D_.score_t[e] = t;
            if (!res && win >= 0) {
                // Multi-row hit (cnt >= 2 in same verify pass) qualifies immediately as a candidate!
                if (cnt >= 2 || (t - D_.miss_t[e] <= win)) cands.push_back(e);
                D_.miss_t[e] = t;
            }
        }
        if (cands.empty() || !D_.pend_ops.empty() || D_.n_static >= D_.nslots || step_admits >= step_cap) continue;

        auto sc_e = [&](int e) -> float {
            const float dt = (float)(t - D_.score_t[e]);
            if (dual && !D_.score_fast.empty()) {
                return (1.f - WS_SLOW) * (D_.score_fast[e] * powf(DF_FAST, dt)) +
                       WS_SLOW * (D_.score_slow[e] * powf(DF_SLOW, dt));
            }
            return D_.score[e] * powf(decay, dt);
        };
        std::sort(cands.begin(), cands.end(), [&](int a, int b) {
            const float sa = sc_e(a), sb = sc_e(b);
            return sa != sb ? sa > sb : a < b;
        });

        for (int e : cands) {
            if (step_admits >= step_cap) break;
            int best_j = -1, victim = -1;
            float best_vscore = 1e30f;
            for (int j = D_.n_static; j < D_.nslots; j++) {
                if (D_.pend_e[j] >= 0) continue;
                const int ve = D_.dyn_e[j];
                if (ve < 0) {
                    best_j = j;
                    victim = -1;
                    break;
                }
                const float vs = sc_e(ve);
                if (vs < best_vscore) {
                    best_vscore = vs;
                    best_j = j;
                    victim = ve;
                }
            }
            if (best_j < 0) break;
            if (victim >= 0 && sc_e(e) <= best_vscore + margin) continue;
            D_.pend_e[best_j] = e;
            D_.pend_ops.push_back({best_j, D_.slot_ids[best_j], e, victim});
            step_admits++;
            if (tm) tm->nadmit++;
            if (D_.pend_ops.size() >= 2) break;
        }

        if (!D_.pend_ops.empty()) {
            // Launch synchronized async H2D on every rank's copy stream c.cp (NBIO-2-first stagger)
            for (int ri = 0; ri < ngpu; ri++) {
                const int r = r_order[ri];
                RankState& c = E->R[r];
                DCK(cudaSetDevice(c.dev));
                uint8_t* pbase = c.dpool;
                const char* hbase = c.L[l].h_arena;
                const size_t slb = c.rp.sl_bytes;
                for (const auto& op : D_.pend_ops) {
                    const int cidx = D_.h_cold_idx[op.e];
                    DCHECK(cidx >= 0 && cidx < D_.ncold, "dyn_update_decode: bad cidx=%d for e=%d l=%d", cidx, op.e, l);
                    DCK(cudaMemcpyAsync(pbase + (size_t)op.gslot * slb, hbase + (size_t)cidx * slb, slb,
                                        cudaMemcpyHostToDevice, c.cp));
                }
                DCK(cudaEventRecord(c.ev_adm[l], c.cp));
            }
        }
    }
    DCK(cudaSetDevice(E->R[0].dev));
}

// ---------------------------------------------------------------- MoE prefill & decode (per rank)

static void moe_prefill_rank(Engine* E, int rank, int l, int n) {
    RankState& c = E->R[rank];
    const RankLayer& W = c.L[l];
    cudaStream_t st = c.st;
    const int e_inter = c.rp.e_inter;
    const int sh_inter = c.rp.sh_inter;
    const size_t slb = c.rp.sl_bytes;
    const bool use_grouped = !E->pf_legacy && (E->all_vram || E->pf_use_pfs);

    // 1. Rank 0 computes router in FP32 and async-D2Hs ids/weights; all ranks overlap xl_down + shared expert
    if (rank == 0) {
        float* logits = (float*)c.phase;
        lin32(c, W.m_gate, NE, D, c.x, D, n, logits, NE, nullptr, true);
        k_route<<<cdiv((size_t)n * 32, 256), 256, 0, st>>>(logits, W.m_gate_b, n, c.rows, c.rwt);
        DCK(cudaMemcpyAsync(E->h_pids, c.rows, (size_t)n * TOPK * 4, cudaMemcpyDeviceToHost, st));
        DCK(cudaMemcpyAsync(E->h_rw, c.rwt, (size_t)n * TOPK * 4, cudaMemcpyDeviceToHost, st));
        DCK(cudaEventRecord(c.ev_s0, st));
    }

    // Carve phase buffers cleanly after router logits are consumed (stream-ordered behind k_route)
    char* p = c.phase;
    auto align256 = [](char* q) -> char* { return (char*)(((uintptr_t)q + 255) & ~(uintptr_t)255); };
    float* aol = nullptr;
    float* Yq8 = nullptr;
    float* H = nullptr;
    float* hf = nullptr;
    bf16* hq = nullptr;
    bf16* xl = nullptr;
    bf16* pf_act = nullptr;

    if (use_grouped) {
        aol = (float*)p;                                      p = align256(p + (size_t)n * ELAT * 4);
        xl  = (bf16*)p;                                       p = align256(p + (size_t)n * ELAT * 2);
        char* tail_p = p;
        // Phase A scratch (xl_down + shared expert) overlaps Phase B scratch (pf_act) cleanly on stream `st`
        Yq8 = (float*)tail_p;                                 tail_p = align256(tail_p + (size_t)n * ELAT * 4);
        H   = (float*)tail_p;                                 tail_p = align256(tail_p + (size_t)n * 2 * sh_inter * 4);
        hf  = (float*)tail_p;                                 tail_p = align256(tail_p + (size_t)n * sh_inter * 4);
        DCHECK(tail_p <= c.phase + c.phase_bytes, "moe_prefill grp phaseA overflow layer %d n %d", l, n);
        pf_act = (bf16*)p;
        DCHECK(align256((char*)(pf_act + (size_t)n * TOPK * e_inter)) <= c.phase + c.phase_bytes,
               "moe_prefill grp phaseB overflow layer %d n %d", l, n);
    } else {
        aol = (float*)p;                                      p = align256(p + (size_t)n * ELAT * 4);
        Yq8 = (float*)p;                                      p = align256(p + (size_t)n * ELAT * 4);
        H   = (float*)p;                                      p = align256(p + (size_t)n * 2 * e_inter * 4);
        hf  = (float*)p;                                      p = align256(p + (size_t)n * e_inter * 4);
        hq  = (bf16*)p;                                       p = align256(p + (size_t)n * e_inter * 2);
        xl  = (bf16*)p;                                       p = align256(p + (size_t)n * ELAT * 2);
        DCHECK(p <= c.phase + c.phase_bytes, "moe_prefill phase overflow layer %d n %d", l, n);
    }

    // Latent down projection (D -> ELAT bf16) + zero routed accumulator
    lin32(c, W.m_xl_down, ELAT, D, c.x, D, n, Yq8, ELAT);
    k_to_bf16s<<<cdiv((size_t)n * ELAT, 256), 256, 0, st>>>(Yq8, ELAT, n, ELAT, xl, ELAT);
    DCK(cudaMemsetAsync(aol, 0, (size_t)n * ELAT * 4, st));

    // Sharded shared expert partial -> c.ao [n][D]
    lin32(c, W.m_sh_gate, sh_inter, D, c.x, D, n, H, 2 * sh_inter);
    lin32(c, W.m_sh_up, sh_inter, D, c.x, D, n, H + sh_inter, 2 * sh_inter);
    k_glu_rows<<<cdiv((size_t)n * sh_inter, 256), 256, 0, st>>>(H, c.ones, n, hf, NO_CLAMP, sh_inter);
    lin32(c, W.m_sh_down, D, sh_inter, hf, sh_inter, n, c.ao, D);

    // 2. Rank 0 waits only on router D2H event (overlapping CPU histogram/sort with GPU xl_down + shared expert!)
    if (rank == 0) {
        DCK(cudaEventSynchronize(c.ev_s0));
        DynLayer& D_ = E->dyn[l];
        E->pf_cnt.assign(NE, 0);
        for (int i = 0; i < n * TOPK; i++) E->pf_cnt[E->h_pids[i]]++;
        for (int e = 0; e < NE; e++) E->pf_prompt_cnt[l][e] += (uint64_t)E->pf_cnt[e];
        if (!E->route_dump_path.empty()) {
            for (int e = 0; e < NE; e++) E->route_cnt[l][e] += (uint64_t)E->pf_cnt[e];
            if (l == 1) E->route_toks += (uint64_t)n;
        }

        if (E->o.dyn && !E->all_vram && !D_.score.empty()) {
            const int t = E->dyn_clock;
            const float rate = n >= 64 ? 64.f / (float)n : 1.f;
            for (int e = 0; e < NE; e++) {
                if (E->pf_cnt[e]) {
                    const float dt = (float)(t - D_.score_t[e]);
                    const float add = rate * (float)E->pf_cnt[e];
                    D_.score[e] = D_.score[e] * powf(E->o.dyn_decay, dt) + add;
                    if (!D_.score_fast.empty()) {
                        D_.score_fast[e] = D_.score_fast[e] * powf(0.85f, dt) + add;
                        D_.score_slow[e] = D_.score_slow[e] * powf(0.96f, dt) + add;
                    }
                    D_.score_t[e] = t;
                }
            }
        }

        E->pf_order.clear();
        for (int e = 0; e < NE; e++)
            if (E->pf_cnt[e]) E->pf_order.push_back(e);

        // Warm seeding targets permanent dynamic slots ONLY: [D_.n_static .. D_.base_slots - 1]
        // (never touches static slots or borrowed pfs_ring tail slots).
        E->pf_seed_slot.assign(NE, -1);
        const int seed_hi = E->pf_use_pfs ? D_.base_slots : D_.nslots;
        if (E->o.dyn && !E->all_vram && D_.n_static < seed_hi) {
            const int t = E->dyn_clock;
            auto sc_e = [&](int e) { return D_.score[e] * powf(E->o.dyn_decay, (float)(t - D_.score_t[e])); };
            std::vector<int> freev, cs;
            for (int j = D_.n_static; j < seed_hi; j++)
                if (D_.dyn_e[j] < 0 && D_.pend_e[j] < 0) freev.push_back(j);
            for (int e = 0; e < NE; e++)
                if (E->pf_cnt[e] && D_.h_dslot[e] < 0) cs.push_back(e);
            std::sort(cs.begin(), cs.end(), [&](int a, int b) {
                return E->pf_cnt[a] != E->pf_cnt[b] ? E->pf_cnt[a] > E->pf_cnt[b] : a < b;
            });
            const size_t nfree = std::min(freev.size(), cs.size());
            for (size_t i = 0; i < nfree; i++) E->pf_seed_slot[cs[i]] = freev[i];

            if (n >= 64 && E->o.dyn_window >= 0 && nfree < cs.size()) {
                std::vector<int> rem(cs.begin() + nfree, cs.end());
                std::sort(rem.begin(), rem.end(), [&](int a, int b) {
                    const float sa = sc_e(a), sb = sc_e(b);
                    return sa != sb ? sa > sb : (E->pf_cnt[a] != E->pf_cnt[b] ? E->pf_cnt[a] > E->pf_cnt[b] : a < b);
                });
                std::vector<int> victs;
                for (int j = D_.n_static; j < seed_hi; j++)
                    if (D_.dyn_e[j] >= 0 && D_.pend_e[j] < 0) victs.push_back(j);
                std::sort(victs.begin(), victs.end(), [&](int a, int b) {
                    const float sa = sc_e(D_.dyn_e[a]), sb = sc_e(D_.dyn_e[b]);
                    return sa != sb ? sa < sb : a < b;
                });
                std::vector<char> vused(victs.size(), 0);
                for (int e : rem) {
                    if (E->pf_cnt[e] < 2) continue;
                    const float se = sc_e(e);
                    for (size_t vi = 0; vi < victs.size(); vi++) {
                        if (vused[vi]) continue;
                        const int j = victs[vi];
                        const int ve = D_.dyn_e[j];
                        if (se <= sc_e(ve) + 0.5f) break;
                        if (!use_grouped && E->pf_cnt[ve] > 0 && ve > e) continue;  // legacy ascending-order stream safety
                        E->pf_seed_slot[e] = j;
                        vused[vi] = 1;
                        break;
                    }
                }
            }
        }

        E->pf_base.assign(NE, 0);
        int acc = 0;
        for (int e : E->pf_order) {
            E->pf_base[e] = acc;
            acc += E->pf_cnt[e];
        }
        E->pf_acc = acc;
        std::vector<int> fill(NE, 0);
        for (int i = 0; i < n; i++) {
            for (int k = 0; k < TOPK; k++) {
                const int e = E->h_pids[i * TOPK + k];
                const int p_idx = E->pf_base[e] + fill[e]++;
                E->h_rows[p_idx] = i;
                E->h_wts[p_idx] = E->h_rw[i * TOPK + k];
            }
        }
    }
    E->comm.bar.wait(rank);

    // 3. Every rank executes its 1/N expert slices
    const DynLayer& D_ro = E->dyn[l];
    DCK(cudaMemcpyAsync(c.rows, E->h_rows, (size_t)E->pf_acc * 4, cudaMemcpyHostToDevice, st));
    DCK(cudaMemcpyAsync(c.rwt, E->h_wts, (size_t)E->pf_acc * 4, cudaMemcpyHostToDevice, st));

    if (use_grouped) {
        static const bool pf_grouped_only = getenv("HY4_PF_GROUPED_ONLY") && atoi(getenv("HY4_PF_GROUPED_ONLY")) != 0;
        static const int pf_gemm_min_m = [] {
            const char* s = getenv("HY4_PF_GEMM_MIN_M");
            return (s && *s) ? std::max(1, atoi(s)) : 33;
        }();
        const int buf = l & 1;
        if (!E->all_vram && E->pf_use_pfs) {
            if (!E->pf_use_lookahead) pfs_copy_ondemand(E, rank, l);
            DCK(cudaStreamWaitEvent(st, c.pfs_rdy[buf], 0));
        }

        const uint8_t* const pfs_base =
            (!E->all_vram && E->pf_use_pfs) ? c.pfs_buf(buf, E->base_slots_total, E->pfs_cap) : nullptr;
        auto resolve_slab = [&](int e) -> const char* {
            const int res_gslot = D_ro.h_dslot[e];
            if (res_gslot >= 0) return (const char*)(c.dpool + (size_t)res_gslot * slb);
            const int ps = pfs_base ? c.pfs_map[buf][e] : -1;
            if (ps >= 0) return (const char*)(pfs_base + (size_t)ps * slb);
            return W.d_arena + (size_t)D_ro.h_cold_idx[e] * slb;
        };

        // Hybrid dispatch on pfs_ring[buf]:
        //   - Small experts (m < pf_gemm_min_m, or all if HY4_PF_GROUPED_ONLY=1): 2 fused grouped TC launches
        //   - Large experts (m >= pf_gemm_min_m): high-AI Tensor Core gemm_w4 (1 worker-thread wakeup/layer)
        PfMoeJob* const hj = c.h_pf_jobs + (size_t)(l - 1) * (size_t)c.pf_jobs_cap;
        int n_jobs = 0;
        std::vector<int> big_exps;
        if (!pf_grouped_only) big_exps.reserve(E->pf_order.size());
        for (int e : E->pf_order) {
            const int m = E->pf_cnt[e];
            if (!pf_grouped_only && m >= pf_gemm_min_m) {
                big_exps.push_back(e);
                continue;
            }
            const char* wb = resolve_slab(e);
            const int base = E->pf_base[e];
            for (int off = 0; off < m; off += PF_TILE_ROWS) {
                DCHECK(n_jobs < c.pf_jobs_cap, "moe_prefill: pf_jobs_cap overflow (%d >= %d)", n_jobs, c.pf_jobs_cap);
                hj[n_jobs++] = PfMoeJob{wb, base + off, std::min(PF_TILE_ROWS, m - off)};
            }
        }

        if (n_jobs > 0) {
            DCK(cudaMemcpyAsync(c.d_pf_jobs, hj, (size_t)n_jobs * sizeof(PfMoeJob), cudaMemcpyHostToDevice, st));
            k_hy4_pf_gu_q8_tp<<<dim3(e_inter / 8, n_jobs), 128, 0, st>>>(
                c.d_pf_jobs, n_jobs, c.rows, c.rwt, e_inter, c.rp.sl_gu_s, xl, pf_act);
            launch_hy4_pf_dn_q8_tp(c.rp.e_ng, n_jobs, c.d_pf_jobs, c.rows,
                                   c.rp.sl_dn_q, c.rp.sl_dn_s, pf_act, aol, st);
        }

        if (!big_exps.empty()) {
            // pf_act is now dead on stream `st`; reuse c.phase after xl for high-AI gemm_w4 per-expert scratch
            int max_m = 0;
            for (int e : big_exps) max_m = std::max(max_m, E->pf_cnt[e]);
            char* bp = align256((char*)(xl + (size_t)n * ELAT));
            float* b_Yq8 = (float*)bp; bp = align256(bp + (size_t)max_m * ELAT * 4);
            float* b_H   = (float*)bp; bp = align256(bp + (size_t)max_m * 2 * e_inter * 4);
            float* b_hf  = (float*)bp; bp = align256(bp + (size_t)max_m * e_inter * 4);
            bf16*  b_hq  = (bf16*)bp;  bp = align256(bp + (size_t)max_m * e_inter * 2);
            DCHECK(bp <= c.phase + c.phase_bytes, "moe_prefill big_exps phase overflow layer %d max_m %d", l, max_m);

            xq8_run_on_dev(c.dev, [&] {
                for (int e : big_exps) {
                    const int m = E->pf_cnt[e];
                    const int* rws = c.rows + E->pf_base[e];
                    const float* wt = c.rwt + E->pf_base[e];
                    const char* wb = resolve_slab(e);
                    k_gather_bf16<<<cdiv((size_t)m * ELAT / 8, 256), 256, 0, st>>>(xl, ELAT, rws, m, c.xb);
                    xq8_slice_gemm(wb, e_inter, c.rp.sl_gu_s, c.rp.sl_dn_q, c.rp.sl_dn_s, false,
                                   c.xb, ELAT, b_H, 2 * e_inter, m, st, true, true);
                    k_glu_rows_tiled<<<cdiv((size_t)m * e_inter, 256), 256, 0, st>>>(b_H, wt, m, b_hf, CLAMP, e_inter);
                    k_to_bf16s<<<cdiv((size_t)m * e_inter, 256), 256, 0, st>>>(b_hf, e_inter, m, e_inter, b_hq, e_inter);
                    xq8_slice_gemm(wb, e_inter, c.rp.sl_gu_s, c.rp.sl_dn_q, c.rp.sl_dn_s, true,
                                   b_hq, e_inter, b_Yq8, ELAT, m, st, true, true);
                    k_scatter_add<<<cdiv((size_t)m * ELAT, 256), 256, 0, st>>>(b_Yq8, rws, m, aol, ELAT);
                }
            });
        }

        // Zero-PCIe D2D warm seeding from pfs_ring[buf] into permanent base_dyn slots (all reads of c.dpool done!)
        if (!E->all_vram && pfs_base && E->o.dyn) {
            for (int e : E->pf_order) {
                const int sj = E->pf_seed_slot[e];
                if (sj < 0) continue;
                const int ps = c.pfs_map[buf][e];
                if (ps < 0) continue;
                const int gslot = D_ro.slot_ids[sj];
                const int ve = D_ro.dyn_e[sj];
                DCK(cudaMemcpyAsync(c.dpool + (size_t)gslot * slb, pfs_base + (size_t)ps * slb, slb,
                                    cudaMemcpyDeviceToDevice, st));
                if (ve >= 0) k_set_i32<<<1, 1, 0, st>>>(W.d_dslot, ve, -1);
                k_set_i32<<<1, 1, 0, st>>>(W.d_dslot, e, gslot);
            }
        }

        if (!E->all_vram && E->pf_use_pfs) {
            DCK(cudaEventRecord(c.pfs_free[buf], st));
            if (E->pf_use_lookahead && l + 2 < NL) pfs_copy_layer(E, rank, l + 2);
        }
    } else {
        // Legacy per-expert 3-slot pipelined H2D staging loop (HY4_PREFILL_LEGACY=1 or pfs_cap == 0)
        std::vector<int> cold_list;
        cold_list.reserve(E->pf_order.size());
        for (int e : E->pf_order)
            if (D_ro.h_dslot[e] < 0) cold_list.push_back(e);
        const int nc = (int)cold_list.size();

        auto enqueue_cold = [&](int ci) {
            const int e = cold_list[ci];
            const int cidx = D_ro.h_cold_idx[e];
            const int slot = ci % NST;
            DCK(cudaStreamWaitEvent(c.cp, c.st_free[slot], 0));
            DCK(cudaMemcpyAsync(c.stage[slot], W.h_arena + (size_t)cidx * slb, slb, cudaMemcpyHostToDevice, c.cp));
            DCK(cudaEventRecord(c.st_rdy[slot], c.cp));
        };
        for (int ci = 0; ci < std::min(NST, nc); ci++) enqueue_cold(ci);

        uint8_t* const pbase = E->total_pool_slots > 0 ? c.dpool : nullptr;
        int cold_cursor = 0;
        for (int e : E->pf_order) {
            const int m = E->pf_cnt[e];
            const int* rws = c.rows + E->pf_base[e];
            const float* wt = c.rwt + E->pf_base[e];
            const int res_gslot = D_ro.h_dslot[e];
            int ci = -1;
            const char* wb = nullptr;

            if (res_gslot >= 0) {
                wb = (const char*)(pbase + (size_t)res_gslot * slb);
            } else {
                ci = cold_cursor++;
                const int slot = ci % NST;
                DCK(cudaStreamWaitEvent(st, c.st_rdy[slot], 0));
                wb = (const char*)c.stage[slot];
                const int sj = E->pf_seed_slot[e];
                if (sj >= 0) {
                    const int gslot = D_ro.slot_ids[sj];
                    const int ve = D_ro.dyn_e[sj];
                    DCK(cudaMemcpyAsync(pbase + (size_t)gslot * slb, wb, slb, cudaMemcpyDeviceToDevice, st));
                    if (ve >= 0) k_set_i32<<<1, 1, 0, st>>>(W.d_dslot, ve, -1);
                    k_set_i32<<<1, 1, 0, st>>>(W.d_dslot, e, gslot);
                }
            }

            k_gather_bf16<<<cdiv((size_t)m * ELAT / 8, 256), 256, 0, st>>>(xl, ELAT, rws, m, c.xb);
            xq8_slice_gemm(wb, e_inter, c.rp.sl_gu_s, c.rp.sl_dn_q, c.rp.sl_dn_s, false, c.xb, ELAT, H, 2 * e_inter, m, st);
            k_glu_rows_tiled<<<cdiv((size_t)m * e_inter, 256), 256, 0, st>>>(H, wt, m, hf, CLAMP, e_inter);
            k_to_bf16s<<<cdiv((size_t)m * e_inter, 256), 256, 0, st>>>(hf, e_inter, m, e_inter, hq, e_inter);
            xq8_slice_gemm(wb, e_inter, c.rp.sl_gu_s, c.rp.sl_dn_q, c.rp.sl_dn_s, true, hq, e_inter, Yq8, ELAT, m, st);

            if (ci >= 0) {
                DCK(cudaEventRecord(c.st_free[ci % NST], st));
                if (ci + NST < nc) enqueue_cold(ci + NST);
            }
            k_scatter_add<<<cdiv((size_t)m * ELAT, 256), 256, 0, st>>>(Yq8, rws, m, aol, ELAT);
        }
    }

    // 4. Latent up projection (ELAT -> D) + add to local shared expert partial -> 1 SINGLE AllReduce!
    float* up = (float*)align256((char*)(aol + (size_t)n * ELAT));
    lin32(c, W.m_xl_up, D, ELAT, aol, ELAT, n, up, D);
    k_add4<<<cdiv((size_t)n * D / 4, 256), 256, 0, st>>>((float4*)c.ao, (const float4*)up, (size_t)n * D / 4);
    E->comm.allreduce_f32(rank, c.ao, c.ao, n * D, st);
    rms(st, c.ao, D, W.m_cnorm, c.ao, D, n, D);

    // 5. Commit host-side seeding state on Rank 0 after all ranks finished reading D_ro
    if (E->comm.p2p) E->comm.bar.wait(rank);
    if (rank == 0 && E->o.dyn && !E->all_vram && E->total_pool_slots > 0) {
        DynLayer& D_ = E->dyn[l];
        const int buf = l & 1;
        for (int e : E->pf_order) {
            const int sj = E->pf_seed_slot[e];
            if (sj < 0) continue;
            if (use_grouped && E->pf_use_pfs && c.pfs_map[buf][e] < 0) continue;
            const int gslot = D_.slot_ids[sj];
            const int ve = D_.dyn_e[sj];
            if (ve >= 0) D_.h_dslot[ve] = -1;
            D_.h_dslot[e] = gslot;
            D_.dyn_e[sj] = e;
        }
    }
}

static void ensure_dec_thread_pinned(Engine* E) {
    if (!E->cpu_lane_on || E->cpu_map.tp_cpus.empty()) return;
    const pthread_t self = pthread_self();
    if (!E->dec_tid_pinned || !pthread_equal(E->pinned_dec_tid, self)) {
        pin_current_thread(E->cpu_map.tp_cpus[0]);
        E->pinned_dec_tid = self;
        E->dec_tid_pinned = true;
    }
}

static bool use_cpu_lane_for(const Engine* E, int l, int R_rows) {
    if (!E->cpu_lane_on || is_dense(l) || R_rows <= 0 || R_rows > MAXR) return false;
    return (R_rows > 1) ? (E->cpu_pct_batch > 0 && E->cpu_max_cnt_batch > 0)
                        : (E->cpu_pct_r1 > 0 && E->cpu_max_cnt_r1 > 0);
}

static void moe_decode_stage_a(Engine* E, int rank, int l, int R_rows) {
    RankState& c = E->R[rank];
    const RankLayer& W = c.L[l];
    cudaStream_t st = c.st;
    Q8DecScratch& q = c.q8;
    const int* dslot = (E->total_pool_slots > 0) ? W.d_dslot : nullptr;

    lin32(c, W.m_gate, NE, D, c.x, D, R_rows, q.logits, NE);
    k_route<<<cdiv((size_t)R_rows * 32, 256), 256, 0, st>>>(
        q.logits, W.m_gate_b, R_rows, q.rids, q.rw, nullptr, E->o.car_margin, dslot, E->o.drop_w);
    lin32(c, W.m_xl_down, ELAT, D, c.x, D, R_rows, q.lat32, ELAT, st);
    k_to_bf16s<<<cdiv((size_t)R_rows * ELAT, 256), 256, 0, st>>>(q.lat32, ELAT, R_rows, ELAT, q.xl, ELAT);
    if (rank == 0) {
        DCK(cudaMemcpyAsync(E->h_dec_rids[l], q.rids, (size_t)R_rows * TOPK * 4, cudaMemcpyDeviceToHost, st));
        DCK(cudaMemcpyAsync(E->h_dec_rw[l], q.rw, (size_t)R_rows * TOPK * 4, cudaMemcpyDeviceToHost, st));
        DCK(cudaMemcpyAsync(E->h_cpu_xl, q.xl, (size_t)R_rows * ELAT * 2, cudaMemcpyDeviceToHost, st));
    }
}

static void moe_decode_stage_b(Engine* E, int rank, int l, int R_rows) {
    RankState& c = E->R[rank];
    const RankLayer& W = c.L[l];
    cudaStream_t st = c.st;
    Q8DecScratch& q = c.q8;
    const int e_inter = c.rp.e_inter;
    const int sh_inter = c.rp.sh_inter;
    const int* dslot = (E->total_pool_slots > 0) ? W.d_dslot : nullptr;
    const char* pbase = (E->total_pool_slots > 0) ? (const char*)c.dpool : nullptr;

    // Shared expert on side stream c.st2 (overlaps GPU MoE + CPU cold-expert lane!)
    DCK(cudaEventRecord(c.ev_s0, st));
    DCK(cudaStreamWaitEvent(c.st2, c.ev_s0, 0));
    lin32(c, W.m_sh_gate, sh_inter, D, c.x, D, R_rows, q.d_shg, 2 * sh_inter, c.st2);
    lin32(c, W.m_sh_up, sh_inter, D, c.x, D, R_rows, q.d_shg + sh_inter, 2 * sh_inter, c.st2);
    k_glu_rows<<<cdiv((size_t)R_rows * sh_inter, 256), 256, 0, c.st2>>>(
        q.d_shg, c.ones, R_rows, q.d_shg + (size_t)R_rows * 2 * sh_inter, NO_CLAMP, sh_inter);
    lin32(c, W.m_sh_down, D, sh_inter, q.d_shg + (size_t)R_rows * 2 * sh_inter, sh_inter, R_rows, q.d_shy, D, c.st2);
    DCK(cudaEventRecord(c.ev_s1, c.st2));

    // GPU-side MoE: computes all hot experts + GPU share of cold experts (skips CPU-assigned cold experts)
    if (R_rows > 1) {
        k_hy4_moe_group_q8<<<1, 128, 0, st>>>(
            q.rids, q.rw, R_rows * TOPK, q.d_nuniq, q.d_uexp, q.d_ucnt, q.d_uchoice,
            dslot, E->cpu_max_cnt_batch, E->cpu_pct_batch, q.d_ucpu);
        k_hy4_moe_gu_q8_b_tp<<<dim3(2 * e_inter / 16, R_rows * TOPK), 128, 0, st>>>(
            q.d_nuniq, q.d_uexp, q.d_ucnt, q.d_uchoice, q.rw, dslot, pbase, W.d_arena,
            e_inter, c.rp.sl_bytes, c.rp.sl_gu_s, q.xl, q.act, q.d_ucpu, W.d_cold_idx);
        launch_hy4_moe_dn_q8_b_tp(c.rp.e_ng, R_rows, q.d_nuniq, q.d_uexp, q.d_ucnt, q.d_uchoice,
                                  dslot, pbase, W.d_arena, c.rp.sl_bytes, c.rp.sl_dn_q, c.rp.sl_dn_s,
                                  q.act, q.ychoice, st, q.d_ucpu, W.d_cold_idx);
        k_hy4_moe_sum<<<cdiv((size_t)R_rows * ELAT, 256), 256, 0, st>>>(q.ychoice, R_rows, q.aol, q.rw);
    } else {
        k_hy4_moe_gu_q8_tp<<<dim3(2 * e_inter / 16, R_rows * TOPK), 128, 0, st>>>(
            q.rids, q.rw, dslot, pbase, W.d_arena, e_inter, c.rp.sl_bytes, c.rp.sl_gu_s, q.xl, q.act,
            E->cpu_pct_r1, W.d_cold_idx);
        launch_hy4_moe_dn_q8_tp(c.rp.e_ng, R_rows, q.rids, q.rw, dslot, pbase, W.d_arena,
                                c.rp.sl_bytes, c.rp.sl_dn_q, c.rp.sl_dn_s, q.act, q.ychoice, st,
                                E->cpu_pct_r1, W.d_cold_idx);
        k_hy4_moe_sum<<<cdiv((size_t)R_rows * ELAT, 256), 256, 0, st>>>(q.ychoice, R_rows, q.aol);
    }
    // Rejoin c.st2 inside the same graph capture
    DCK(cudaStreamWaitEvent(st, c.ev_s1, 0));
    // [hy4-ar-early] Overlap m_xl_up(gpu_aol) + d_shy + AllReduce(c.ao) with CPU lane!
    // Mathematically identical since W.m_xl_up is linear & replicated across all N ranks.
    if (E->ar_early) {
        lin32(c, W.m_xl_up, D, ELAT, q.aol, ELAT, R_rows, q.up, D, st);
        k_add_pair4<<<cdiv((size_t)R_rows * D / 4, 256), 256, 0, st>>>(
            (float4*)c.ao, (const float4*)q.d_shy, (const float4*)q.up, (size_t)R_rows * D / 4);
        E->comm.allreduce_f32(rank, c.ao, c.ao, R_rows * D, st);
    }
}

static void moe_decode_cpu_rank0(Engine* E, int l, int R_rows) {
    RankState& c = E->R[0];
    Q8DecScratch& q = c.q8;
    const int* h_dslot = (E->total_pool_slots > 0) ? E->dyn[l].h_dslot.data() : nullptr;
    const int max_cnt = (R_rows > 1) ? E->cpu_max_cnt_batch : E->cpu_max_cnt_r1;
    const int cpu_pct = (R_rows > 1) ? E->cpu_pct_batch : E->cpu_pct_r1;

    auto tw0 = clk::now();
    DCK(cudaEventSynchronize(c.ev_xl_ready));
    E->step_wait_route_ms += ms_since(tw0);

    uint64_t lbytes = 0;
    auto tc0 = clk::now();
    const int nc = E->cpu_lane.run_layer(
        R_rows, E->h_dec_rids[l], E->h_dec_rw[l], h_dslot, max_cnt, cpu_pct,
        E->h_cpu_xl, E->cpu_slices[l], E->plan.ngpu, E->h_cpu_aol, &lbytes);
    E->step_cpu_ms += ms_since(tc0);
    E->step_lane_bytes += lbytes;
    E->step_nucold += nc;

    if (!E->ar_early) {
        DCK(cudaMemcpyAsync(q.d_cpu_aol, E->h_cpu_aol, (size_t)R_rows * ELAT * 4, cudaMemcpyHostToDevice, c.st));
    }
}

static void moe_decode_stage_c(Engine* E, int rank, int l, int R_rows) {
    RankState& c = E->R[rank];
    const RankLayer& W = c.L[l];
    cudaStream_t st = c.st;
    Q8DecScratch& q = c.q8;

    if (E->ar_early) {
        // Every rank already holds AllReduced GPU MoE + shared expert in c.ao; add replicated m_xl_up(cpu_aol) locally!
        lin32(c, W.m_xl_up, D, ELAT, q.d_cpu_aol, ELAT, R_rows, q.up, D, st);
        k_add_pair4<<<cdiv((size_t)R_rows * D / 4, 256), 256, 0, st>>>(
            (float4*)c.ao, (const float4*)c.ao, (const float4*)q.up, (size_t)R_rows * D / 4);
        if (R_rows == 1 && g_prof.on) {
            if (rank == 0) g_prof.rec(l, 4, st);
            g_prof.rec_moe(rank, l, 1, st);
        }
        rms(st, c.ao, D, W.m_cnorm, c.ao, D, R_rows, D);
        return;
    }

    if (rank == 0) {
        k_add_pair4<<<cdiv((size_t)R_rows * ELAT / 4, 256), 256, 0, st>>>(
            (float4*)q.aol, (const float4*)q.aol, (const float4*)q.d_cpu_aol, (size_t)R_rows * ELAT / 4);
    }
    lin32(c, W.m_xl_up, D, ELAT, q.aol, ELAT, R_rows, q.up, D, st);
    k_add_pair4<<<cdiv((size_t)R_rows * D / 4, 256), 256, 0, st>>>(
        (float4*)c.ao, (const float4*)q.d_shy, (const float4*)q.up, (size_t)R_rows * D / 4);
    if (R_rows == 1 && g_prof.on) {
        if (rank == 0) g_prof.rec(l, 4, st);
        g_prof.rec_moe(rank, l, 1, st);
    }
    E->comm.allreduce_f32(rank, c.ao, c.ao, R_rows * D, st);
    rms(st, c.ao, D, W.m_cnorm, c.ao, D, R_rows, D);
}

static void verify_cpu_layer_diag(Engine* E, int rank, int l, int R_rows) {
    static const bool v_on = getenv("HY4_CPU_VERIFY") && atoi(getenv("HY4_CPU_VERIFY")) != 0;
    if (!v_on || R_rows != 1 || l < 1 || l >= NL) return;
    static std::atomic<int> v_step_r[HY4_MAX_GPUS]{};
    const int call_idx = v_step_r[rank].fetch_add(1, std::memory_order_relaxed);
    const int step = call_idx / (NL - 1);
    if (step >= 3) return;

    RankState& c = E->R[rank];
    const RankLayer& W = c.L[l];
    Q8DecScratch& q = c.q8;
    cudaStream_t st = c.st;
    DCK(cudaStreamSynchronize(st));

    static float h_got[HY4_MAX_GPUS][ELAT];
    static float h_ref[HY4_MAX_GPUS][ELAT];
    static float h_chk[HY4_MAX_GPUS][HC * D];
    static int dslot_diff[HY4_MAX_GPUS];
    static float h2d_err = 0.f;
    static int dev_rids[HY4_MAX_GPUS][TOPK];
    static float dev_rw[HY4_MAX_GPUS][TOPK];
    static float step_max_rel = 0.f;
    static float step_max_hdiff = 0.f;
    static int step_worst_l = 0;

    DCK(cudaMemcpy(h_got[rank], q.aol, ELAT * sizeof(float), cudaMemcpyDeviceToHost));
    if (E->ar_early && rank == 0) {
        for (int i = 0; i < ELAT; i++) h_got[0][i] += E->h_cpu_aol[i];
    }
    DCK(cudaMemcpy(h_chk[rank], c.h, HC * D * sizeof(float), cudaMemcpyDeviceToHost));
    DCK(cudaMemcpy(dev_rids[rank], q.rids, TOPK * sizeof(int), cudaMemcpyDeviceToHost));
    DCK(cudaMemcpy(dev_rw[rank], q.rw, TOPK * sizeof(float), cudaMemcpyDeviceToHost));
    if (rank == 0) {
        float dca[ELAT];
        DCK(cudaMemcpy(dca, q.d_cpu_aol, ELAT * sizeof(float), cudaMemcpyDeviceToHost));
        float e2 = 0.f;
        for (int i = 0; i < ELAT; i++) e2 = std::max(e2, fabsf(dca[i] - E->h_cpu_aol[i]));
        h2d_err = e2;
    }
    int dd = 0;
    if (E->total_pool_slots > 0) {
        int ds[NE];
        DCK(cudaMemcpy(ds, W.d_dslot, NE * sizeof(int), cudaMemcpyDeviceToHost));
        for (int e = 0; e < NE; e++)
            if (ds[e] != E->dyn[l].h_dslot[e]) dd++;
    }
    dslot_diff[rank] = dd;

    // Recompute exact GPU-only full MoE (cpu_pct = 0) into q.aol (dead scratch after m_xl_up)
    const int* dslot = (E->total_pool_slots > 0) ? W.d_dslot : nullptr;
    const char* pbase = (E->total_pool_slots > 0) ? (const char*)c.dpool : nullptr;
    k_hy4_moe_gu_q8_tp<<<dim3(2 * c.rp.e_inter / 16, TOPK), 128, 0, st>>>(
        q.rids, q.rw, dslot, pbase, W.d_arena, c.rp.e_inter, c.rp.sl_bytes, c.rp.sl_gu_s, q.xl, q.act, 0, W.d_cold_idx);
    launch_hy4_moe_dn_q8_tp(c.rp.e_ng, 1, q.rids, q.rw, dslot, pbase, W.d_arena,
                            c.rp.sl_bytes, c.rp.sl_dn_q, c.rp.sl_dn_s, q.act, q.ychoice, st, 0, W.d_cold_idx);
    k_hy4_moe_sum<<<cdiv((size_t)ELAT, 256), 256, 0, st>>>(q.ychoice, 1, q.aol);
    DCK(cudaMemcpyAsync(h_ref[rank], q.aol, ELAT * sizeof(float), cudaMemcpyDeviceToHost, st));
    DCK(cudaStreamSynchronize(st));

    E->comm.bar.wait(rank);
    if (rank == 0) {
        if (l == 1) { step_max_rel = 0.f; step_max_hdiff = 0.f; step_worst_l = 1; }
        const int ngpu = E->plan.ngpu;
        int rids_diff_host = 0, rids_diff_ranks = 0;
        for (int k = 0; k < TOPK; k++) {
            if (dev_rids[0][k] != E->h_dec_rids[l][k] || fabsf(dev_rw[0][k] - E->h_dec_rw[l][k]) > 1e-6f)
                rids_diff_host++;
            for (int r = 1; r < ngpu; r++)
                if (dev_rids[r][k] != dev_rids[0][k]) rids_diff_ranks++;
        }
        float h_diff = 0.f;
        for (int r = 1; r < ngpu; r++)
            for (int i = 0; i < HC * D; i++)
                h_diff = std::max(h_diff, fabsf(h_chk[r][i] - h_chk[0][i]));
        float max_abs = 0.f, max_ref = 0.f;
        int worst_d = 0;
        for (int d = 0; d < ELAT; d++) {
            float gs = 0.f, rs = 0.f;
            for (int r = 0; r < ngpu; r++) { gs += h_got[r][d]; rs += h_ref[r][d]; }
            const float err = fabsf(gs - rs);
            if (err > max_abs) { max_abs = err; worst_d = d; }
            max_ref = std::max(max_ref, fabsf(rs));
        }
        const float rel = max_abs / std::max(1e-6f, max_ref);
        if (rel > step_max_rel) { step_max_rel = rel; step_worst_l = l; }
        if (h_diff > step_max_hdiff) step_max_hdiff = h_diff;
        int tot_dd = 0;
        for (int r = 0; r < ngpu; r++) tot_dd += dslot_diff[r];
        if (rel > 5e-4f || tot_dd > 0 || rids_diff_host > 0 || rids_diff_ranks > 0 || h2d_err > 0.f || h_diff > 1e-5f) {
            float got_w = 0.f, ref_w = 0.f;
            for (int r = 0; r < ngpu; r++) { got_w += h_got[r][worst_d]; ref_w += h_ref[r][worst_d]; }
            logf_("CPU_VERIFY ALERT step=%d l=%d gstate=%d: dd=%d rh=%d rr=%d h2d=%.2e hdiff=%.2e | "
                  "aol_diff=%.3e (ref=%.3f rel=%.3e d=%d got=%.4f ref=%.4f cpu=%.4f)\n",
                  step, l, (int)c.g_layer_hot[l][0].state, tot_dd, rids_diff_host, rids_diff_ranks,
                  h2d_err, h_diff, max_abs, max_ref, rel, worst_d, got_w, ref_w, E->h_cpu_aol[worst_d]);
        }
        if (l == NL - 1) {
            logf_("CPU_VERIFY STEP=%d SUMMARY (all 41 layers): worst_rel=%.3e (l=%d) max_hdiff=%.3e\n",
                  step, step_max_rel, step_worst_l, step_max_hdiff);
        }
    }
    E->comm.bar.wait(rank);
}

static void moe_decode_rank(Engine* E, int rank, int l, int R_rows) {
    if (use_cpu_lane_for(E, l, R_rows)) {
        RankState& c = E->R[rank];
        moe_decode_stage_a(E, rank, l, R_rows);
        if (rank == 0) DCK(cudaEventRecord(c.ev_xl_ready, c.st));
        moe_decode_stage_b(E, rank, l, R_rows);
        if (rank == 0) moe_decode_cpu_rank0(E, l, R_rows);
        if (E->ar_early) {
            E->comm.bar.wait(rank);
            DCK(cudaMemcpyAsync(c.q8.d_cpu_aol, E->h_cpu_aol, (size_t)R_rows * ELAT * 4, cudaMemcpyHostToDevice, c.st));
        }
        moe_decode_stage_c(E, rank, l, R_rows);
        verify_cpu_layer_diag(E, rank, l, R_rows);
        return;
    }
    RankState& c = E->R[rank];
    const RankLayer& W = c.L[l];
    cudaStream_t st = c.st;
    Q8DecScratch& q = c.q8;
    const int e_inter = c.rp.e_inter;
    const int sh_inter = c.rp.sh_inter;
    const int* dslot = (E->total_pool_slots > 0) ? W.d_dslot : nullptr;
    const char* pbase = (E->total_pool_slots > 0) ? (const char*)c.dpool : nullptr;

    // 1. Router (replicated FP32 GEMV + deterministic k_route)
    lin32(c, W.m_gate, NE, D, c.x, D, R_rows, q.logits, NE);
    k_route<<<cdiv((size_t)R_rows * 32, 256), 256, 0, st>>>(
        q.logits, W.m_gate_b, R_rows, q.rids, q.rw, nullptr, E->o.car_margin, dslot, E->o.drop_w);
    if (rank == 0 && ((E->o.dyn && !E->all_vram) || !E->route_dump_path.empty())) {
        DCK(cudaMemcpyAsync(E->h_dec_rids[l], q.rids, (size_t)R_rows * TOPK * 4, cudaMemcpyDeviceToHost, st));
        DCK(cudaMemcpyAsync(E->h_dec_rw[l], q.rw, (size_t)R_rows * TOPK * 4, cudaMemcpyDeviceToHost, st));
    }

    // 2. Sharded shared expert on side stream c.st2 (overlaps routed experts!)
    DCK(cudaEventRecord(c.ev_s0, st));
    DCK(cudaStreamWaitEvent(c.st2, c.ev_s0, 0));
    lin32(c, W.m_sh_gate, sh_inter, D, c.x, D, R_rows, q.d_shg, 2 * sh_inter, c.st2);
    lin32(c, W.m_sh_up, sh_inter, D, c.x, D, R_rows, q.d_shg + sh_inter, 2 * sh_inter, c.st2);
    k_glu_rows<<<cdiv((size_t)R_rows * sh_inter, 256), 256, 0, c.st2>>>(
        q.d_shg, c.ones, R_rows, q.d_shg + (size_t)R_rows * 2 * sh_inter, NO_CLAMP, sh_inter);
    lin32(c, W.m_sh_down, D, sh_inter, q.d_shg + (size_t)R_rows * 2 * sh_inter, sh_inter, R_rows, q.d_shy, D, c.st2);
    DCK(cudaEventRecord(c.ev_s1, c.st2));

    // 3. Fused W8A16 TP-sliced routed experts (ZERO host sync!)
    lin32(c, W.m_xl_down, ELAT, D, c.x, D, R_rows, q.lat32, ELAT, st);
    k_to_bf16s<<<cdiv((size_t)R_rows * ELAT, 256), 256, 0, st>>>(q.lat32, ELAT, R_rows, ELAT, q.xl, ELAT);
    if (R_rows > 1) {
        k_hy4_moe_group_q8<<<1, 128, 0, st>>>(q.rids, q.rw, R_rows * TOPK, q.d_nuniq, q.d_uexp, q.d_ucnt, q.d_uchoice);
        k_hy4_moe_gu_q8_b_tp<<<dim3(2 * e_inter / 16, R_rows * TOPK), 128, 0, st>>>(
            q.d_nuniq, q.d_uexp, q.d_ucnt, q.d_uchoice, q.rw, dslot, pbase, W.d_arena,
            e_inter, c.rp.sl_bytes, c.rp.sl_gu_s, q.xl, q.act, nullptr, W.d_cold_idx);
        launch_hy4_moe_dn_q8_b_tp(c.rp.e_ng, R_rows, q.d_nuniq, q.d_uexp, q.d_ucnt, q.d_uchoice,
                                  dslot, pbase, W.d_arena, c.rp.sl_bytes, c.rp.sl_dn_q, c.rp.sl_dn_s,
                                  q.act, q.ychoice, st, nullptr, W.d_cold_idx);
        k_hy4_moe_sum<<<cdiv((size_t)R_rows * ELAT, 256), 256, 0, st>>>(q.ychoice, R_rows, q.aol, q.rw);
    } else {
        k_hy4_moe_gu_q8_tp<<<dim3(2 * e_inter / 16, R_rows * TOPK), 128, 0, st>>>(
            q.rids, q.rw, dslot, pbase, W.d_arena, e_inter, c.rp.sl_bytes, c.rp.sl_gu_s, q.xl, q.act, 0, W.d_cold_idx);
        launch_hy4_moe_dn_q8_tp(c.rp.e_ng, R_rows, q.rids, q.rw, dslot, pbase, W.d_arena,
                                c.rp.sl_bytes, c.rp.sl_dn_q, c.rp.sl_dn_s, q.act, q.ychoice, st, 0, W.d_cold_idx);
        k_hy4_moe_sum<<<cdiv((size_t)R_rows * ELAT, 256), 256, 0, st>>>(q.ychoice, R_rows, q.aol);
    }

    // 4. Latent up projection + join shared expert -> 1 SINGLE GPU-side AllReduce!
    lin32(c, W.m_xl_up, D, ELAT, q.aol, ELAT, R_rows, q.up, D, st);
    DCK(cudaStreamWaitEvent(st, c.ev_s1, 0));
    k_add_pair4<<<cdiv((size_t)R_rows * D / 4, 256), 256, 0, st>>>(
        (float4*)c.ao, (const float4*)q.d_shy, (const float4*)q.up, (size_t)R_rows * D / 4);
    if (R_rows == 1 && g_prof.on) {
        if (rank == 0) g_prof.rec(l, 4, st);
        g_prof.rec_moe(rank, l, 1, st);
    }
    E->comm.allreduce_f32(rank, c.ao, c.ao, R_rows * D, st);
    rms(st, c.ao, D, W.m_cnorm, c.ao, D, R_rows, D);
}

static void layer_fwd_rank(Engine* E, int rank, int l, int s, int n) {
    RankState& c = E->R[rank];
    const RankLayer& W = c.L[l];
    cudaStream_t st = c.st;
    const bool pr = (rank == 0 && n == 1 && g_prof.on);

    const bool pfp = g_pf_prof.on && rank == 0 && n > MAXR;
    if (pr) g_prof.rec(l, 0, st);
    if (E->eg_on && is_engram(l)) {
        clk::time_point te0{};
        if (pfp) {
            DCK(cudaStreamSynchronize(st));
            te0 = clk::now();
        }
        engram_rank(E, rank, l, s, n);
        if (pfp) {
            DCK(cudaStreamSynchronize(st));
            g_pf_prof.eg_ms += ms_since(te0);
        }
    }
    if (pr) g_prof.rec(l, 1, st);

    if (n <= MAXR && E->graphs_on && !g_prof.on) {
        // [B2] Graph 1: position-independent attention pre-projections (hc_mixes(0) -> q_a/qnorm + kv_a/kvnorm)
        run_dec_graph(E, rank, c.g_layer_pre[l][n - 1], st, [&] {
            hc_mixes_rank(c, W, 0, c.h, n, c.apre, c.apost, c.acomb);
            k_hc_pre_rms<<<n, 1024, 0, st>>>(c.h, c.apre, W.attn_norm, n, c.x);
            lin32(c, W.a_wq_a, QLR, D, c.x, D, n, c.qr, QLR);
            rms(st, c.qr, QLR, W.a_qnorm, c.qr, QLR, n, QLR);
            lin32(c, W.a_wkv_a, KVW, D, c.x, D, n, c.ao, KVW);
            rms(st, c.ao, KVW, W.a_kvnorm, c.ao, KVW, n, HD);
        });
        // Position-dependent attention core (RoPE, KV store, DSA indexer, attention scores -> o)
        attention_rank(E, rank, l, s, n, true, true);
        // [B2/W4B] Post-attention + FFN/MoE tail
        const int anh = W.anh;
        const int SQ = std::min(ATT_SQ, E->o.chunk);
        float* q = (float*)c.phase;
        float* o = q + (size_t)SQ * anh * KVW;
        float* v = o + (size_t)SQ * anh * HD;
        auto emit_attn_out_and_ffn_pre = [&] {
            const unsigned nb_wv = cdiv((size_t)anh * VD, 8);
            switch (n) {
                case 1: k_wv_gemv_bf16<1><<<nb_wv, 256, 0, st>>>(W.a_wv, anh, o, v); break;
                case 2: k_wv_gemv_bf16<2><<<nb_wv, 256, 0, st>>>(W.a_wv, anh, o, v); break;
                case 3: k_wv_gemv_bf16<3><<<nb_wv, 256, 0, st>>>(W.a_wv, anh, o, v); break;
                case 4: k_wv_gemv_bf16<4><<<nb_wv, 256, 0, st>>>(W.a_wv, anh, o, v); break;
                case 5: k_wv_gemv_bf16<5><<<nb_wv, 256, 0, st>>>(W.a_wv, anh, o, v); break;
                case 6: k_wv_gemv_bf16<6><<<nb_wv, 256, 0, st>>>(W.a_wv, anh, o, v); break;
                case 7: k_wv_gemv_bf16<7><<<nb_wv, 256, 0, st>>>(W.a_wv, anh, o, v); break;
                default: k_wv_gemv_bf16<8><<<nb_wv, 256, 0, st>>>(W.a_wv, anh, o, v); break;
            }
            float* g = o;
            lin32(c, W.a_wgate, anh * VD, D, c.x, D, n, g, anh * VD);
            k_gate_mul<<<cdiv((size_t)n * anh * VD, 256), 256, 0, st>>>(v, g, n, anh * VD, anh * VD);
            lin32(c, W.a_wo, D, anh * VD, v, anh * VD, n, c.ao, D);
            E->comm.allreduce_f32(rank, c.ao, c.ao, n * D, st);
            rms(st, c.ao, D, W.a_onorm, c.ao, D, n, D);
            k_hc_post<<<cdiv((size_t)n * D, 256), 256, 0, st>>>(c.h, c.ao, c.apost, c.acomb, n);
            hc_mixes_rank(c, W, 1, c.h, n, c.fpre, c.fpost, c.fcomb);
            k_hc_pre_rms<<<n, 1024, 0, st>>>(c.h, c.fpre, W.ffn_norm, n, c.x);
        };
        if (use_cpu_lane_for(E, l, n)) {
            // [hy4-w4b] Overlapped 3-graph CPU+GPU MoE:
            //   Graph 2a (mid): post-attn -> router -> xl_down -> Rank 0 D2H (rids, rw, xl)
            //   Graph 2b (hot): shared expert || GPU MoE (launched IMMEDIATELY on all ranks!)
            //   Rank 0 host   : AVX2 CPU lane on 11 dedicated cores IN PARALLEL with all GPUs!
            //   Graph 2c (end): add CPU aol on Rank 0 -> xl_up -> AllReduce -> hc_post
            run_dec_graph(E, rank, c.g_layer_mid[l][n - 1], st, [&] {
                emit_attn_out_and_ffn_pre();
                moe_decode_stage_a(E, rank, l, n);
            });
            if (rank == 0) DCK(cudaEventRecord(c.ev_xl_ready, st));
            run_dec_graph(E, rank, c.g_layer_hot[l][n - 1], st, [&] {
                moe_decode_stage_b(E, rank, l, n);
            });
            if (rank == 0) moe_decode_cpu_rank0(E, l, n);
            if (E->ar_early) {
                E->comm.bar.wait(rank);
                DCK(cudaMemcpyAsync(c.q8.d_cpu_aol, E->h_cpu_aol, (size_t)n * ELAT * 4, cudaMemcpyHostToDevice, st));
            }
            run_dec_graph(E, rank, c.g_layer_end[l][n - 1], st, [&] {
                moe_decode_stage_c(E, rank, l, n);
                k_hc_post<<<cdiv((size_t)n * D, 256), 256, 0, st>>>(c.h, c.ao, c.fpost, c.fcomb, n);
            });
            verify_cpu_layer_diag(E, rank, l, n);
        } else {
            run_dec_graph(E, rank, c.g_layer_post[l][n - 1], st, [&] {
                emit_attn_out_and_ffn_pre();
                if (is_dense(l)) dense_mlp_rank(E, rank, l, n);
                else moe_decode_rank(E, rank, l, n);
                k_hc_post<<<cdiv((size_t)n * D, 256), 256, 0, st>>>(c.h, c.ao, c.fpost, c.fcomb, n);
            });
        }
        return;
    }

    // Attention sub-block
    clk::time_point ta0{};
    if (pfp) {
        DCK(cudaStreamSynchronize(st));
        ta0 = clk::now();
    }
    hc_mixes_rank(c, W, 0, c.h, n, c.apre, c.apost, c.acomb);
    k_hc_pre_rms<<<n, 1024, 0, st>>>(c.h, c.apre, W.attn_norm, n, c.x);
    attention_rank(E, rank, l, s, n);
    k_hc_post<<<cdiv((size_t)n * D, 256), 256, 0, st>>>(c.h, c.ao, c.apost, c.acomb, n);
    if (pfp) {
        DCK(cudaStreamSynchronize(st));
        g_pf_prof.attn_ms += ms_since(ta0);
    }
    if (pr) g_prof.rec(l, 3, st);
    if (n == 1 && g_prof.on) g_prof.rec_moe(rank, l, 0, st);

    // FFN sub-block
    clk::time_point tm0{};
    if (pfp) {
        DCK(cudaStreamSynchronize(st));
        tm0 = clk::now();
    }
    hc_mixes_rank(c, W, 1, c.h, n, c.fpre, c.fpost, c.fcomb);
    k_hc_pre_rms<<<n, 1024, 0, st>>>(c.h, c.fpre, W.ffn_norm, n, c.x);
    if (is_dense(l)) dense_mlp_rank(E, rank, l, n);
    else if (n <= MAXR) moe_decode_rank(E, rank, l, n);
    else moe_prefill_rank(E, rank, l, n);
    k_hc_post<<<cdiv((size_t)n * D, 256), 256, 0, st>>>(c.h, c.ao, c.fpost, c.fcomb, n);
    if (pfp) {
        DCK(cudaStreamSynchronize(st));
        g_pf_prof.moe_ms += ms_since(tm0);
    }
    if (pr) g_prof.rec(l, 5, st);
}

// ---------------------------------------------------------------- vocab-parallel output head

static void head_rows_gemv_local(int m, const bf16* W, int vr, const float* x, float* y, cudaStream_t st) {
    if (m == 1) {
        k_gemv_bf16<1><<<cdiv(vr, 8), 256, 0, st>>>(W, vr, D, x, D, y, vr);
        return;
    }
    switch (m) {
        case 2: k_gemv_bf16s<2, 1><<<cdiv(vr, 8), 256, 0, st>>>(W, vr, D, x, D, y, vr); break;
        case 3: k_gemv_bf16s<3, 4><<<cdiv(vr, 32), 256, 0, st>>>(W, vr, D, x, D, y, vr); break;
        case 4: k_gemv_bf16s<4, 4><<<cdiv(vr, 32), 256, 0, st>>>(W, vr, D, x, D, y, vr); break;
        case 5: k_gemv_bf16s<5, 4><<<cdiv(vr, 32), 256, 0, st>>>(W, vr, D, x, D, y, vr); break;
        case 6: k_gemv_bf16s<6, 2><<<cdiv(vr, 16), 256, 0, st>>>(W, vr, D, x, D, y, vr); break;
        case 7: k_gemv_bf16s<7, 4><<<cdiv(vr, 32), 256, 0, st>>>(W, vr, D, x, D, y, vr); break;
        case 8: k_gemv_bf16s<8, 4><<<cdiv(vr, 32), 256, 0, st>>>(W, vr, D, x, D, y, vr); break;
        default: DCHECK(false, "head_rows_gemv_local: bad m=%d", m);
    }
}

// Upload per-rank top-64 sampling pairs to Rank 0's d_spairs_all (supports arbitrary ngpu 1..12;
// folds all ranks into 1 merged top-64 list per row in pinned c0.h_spairs_merged if ngpu > 8 so
// sample.cu's head[8] never overflows and the async H2D source stays live until c0.st syncs).
static int upload_spairs_to_rank0(Engine* E, int m) {
    const int ngpu = E->plan.ngpu;
    RankState& c0 = E->R[0];
    DCK(cudaSetDevice(c0.dev));
    const size_t rb = (size_t)m * SAMP_TOPK * 2 * 4;
    if (ngpu <= 8) {
        for (int r = 0; r < ngpu; r++) {
            DCK(cudaMemcpyAsync((char*)c0.d_spairs_all + (size_t)r * rb, E->R[r].h_spairs, rb,
                                cudaMemcpyHostToDevice, c0.st));
        }
        return ngpu;
    }
    // Fold ngpu > 8 into 1 merged top-64 list per row in pinned host memory (tiny: <= 12 * 8 * 64 pairs)
    float* const merged = c0.h_spairs_merged;
    for (int row = 0; row < m; row++) {
        int hd[HY4_MAX_GPUS] = {};
        for (int k = 0; k < SAMP_TOPK; k++) {
            int best = -1;
            float bv = -FLT_MAX;
            for (int g = 0; g < ngpu; g++) {
                if (hd[g] >= SAMP_TOPK) continue;
                const float v = E->R[g].h_spairs[((size_t)row * SAMP_TOPK + hd[g]) * 2];
                if (best < 0 || v > bv) { best = g; bv = v; }
            }
            float* dst = merged + ((size_t)row * SAMP_TOPK + k) * 2;
            if (best < 0) {
                dst[0] = -FLT_MAX;
                dst[1] = 0.f;
            } else {
                const float* src = E->R[best].h_spairs + ((size_t)row * SAMP_TOPK + hd[best]) * 2;
                memcpy(dst, src, 2 * sizeof(float));
                hd[best]++;
            }
        }
    }
    DCK(cudaMemcpyAsync(c0.d_spairs_all, merged, rb, cudaMemcpyHostToDevice, c0.st));
    return 1;
}

static void head_eval(Engine* E, int row0, int n, int* tok_out, const int* tgt, float* nll_out, float* logits_out,
                      bool allow_sample) {
    const int ngpu = E->plan.ngpu;
    const bool use_samp = allow_sample && tok_out && E->samp_on && !nll_out;

    for (int i0 = 0; i0 < n; i0 += MAXR) {
        const int m = std::min(MAXR, n - i0);
        E->pool.run([&](int rank) {
            RankState& c = E->R[rank];
            cudaStream_t st = c.st;
            const float* hptr = c.h + (size_t)(row0 + i0) * HC * D;

            // HyperCloud head reduction + final RMSNorm + vocab-parallel lm_head shard
            k_sumsq<<<m, 256, 0, st>>>(hptr, HC * D, c.ss);
            sgemm(c.blas, hptr, HC * D, c.hc_head_fn, HC * D, c.mix, HC, m, HC, HC * D);
            k_hc_head_pre<<<cdiv((size_t)m * HC, 256), 256, 0, st>>>(
                c.mix, c.ss, c.hc_head_scale, c.hc_head_base, m, c.hpre);
            k_hc_pre<<<cdiv((size_t)m * D, 256), 256, 0, st>>>(hptr, c.hpre, m, c.head_x);
            rms(st, c.head_x, D, c.fnorm, c.head_x, D, m, D);
            head_rows_gemv_local(m, c.head, c.rp.vr, c.head_x, c.d_logits, st);

            if (logits_out) {
                for (int r = 0; r < m; r++) {
                    DCK(cudaMemcpyAsync(logits_out + (size_t)(i0 + r) * V + c.rp.v0,
                                        c.d_logits + (size_t)r * c.rp.vr,
                                        (size_t)c.rp.vr * 4, cudaMemcpyDeviceToHost, st));
                }
            }
            if (use_samp) {
                samp_topk_local(c.d_logits, c.rp.vr, m, c.rp.v0, c.d_spairs, st);
                DCK(cudaMemcpyAsync(c.h_spairs, c.d_spairs, (size_t)m * SAMP_TOPK * 2 * 4,
                                    cudaMemcpyDeviceToHost, st));
            }
            if ((tok_out && !use_samp) || nll_out) {
                if (nll_out) DCK(cudaMemcpyAsync(c.d_tgt, tgt + i0, (size_t)m * 4, cudaMemcpyHostToDevice, st));
                k_vocab_part<<<m, 1024, 0, st>>>(c.d_logits, c.rp.vr, c.rp.v0, nll_out ? c.d_tgt : nullptr, c.d_vpart);
                DCK(cudaMemcpyAsync(c.h_vpart, c.d_vpart, (size_t)m * sizeof(VocabPart), cudaMemcpyDeviceToHost, st));
            }
            if (rank == 0 && n == 1 && g_prof.on) g_prof.rec_head(st);
            DCK(cudaStreamSynchronize(st));
        });

        // Merge across ranks on host (Rank 0)
        if (use_samp) {
            RankState& c0 = E->R[0];
            const int eff_ng = upload_spairs_to_rank0(E, m);
            samp_merge_rows(E->samp, c0.d_spairs_all, eff_ng, m, c0.d_tok, c0.st);
            DCK(cudaMemcpyAsync(E->h_samp_tok, c0.d_tok, (size_t)m * 4, cudaMemcpyDeviceToHost, c0.st));
            DCK(cudaStreamSynchronize(c0.st));
            for (int r = 0; r < m; r++) tok_out[i0 + r] = E->h_samp_tok[r];
        } else if (tok_out || nll_out) {
            for (int r = 0; r < m; r++) {
                float best_v = -INFINITY;
                int best_id = 0;
                float gmax = -INFINITY;
                float tgt_v = 0.f;
                for (int g = 0; g < ngpu; g++) {
                    const VocabPart& vp = E->R[g].h_vpart[r];
                    if (vp.max_v > best_v || (vp.max_v == best_v && vp.best_id < best_id)) {
                        best_v = vp.max_v;
                        best_id = vp.best_id;
                    }
                    if (vp.max_v > gmax) gmax = vp.max_v;
                    if (vp.has_tgt) tgt_v = vp.tgt_v;
                }
                if (tok_out) tok_out[i0 + r] = best_id;
                if (nll_out) {
                    double se = 0.0;
                    for (int g = 0; g < ngpu; g++) {
                        const VocabPart& vp = E->R[g].h_vpart[r];
                        se += (double)vp.sum_exp * exp((double)vp.max_v - (double)gmax);
                    }
                    nll_out[i0 + r] = (float)(log(se) + (double)gmax - (double)tgt_v);
                }
            }
        }
    }
}

static void run_forward_block(Engine* E, int s, int n, bool async_engram, const int* chunk_rope3 = nullptr) {
    // Stage token embeddings (and optional 3D M-RoPE positions) on host
    for (int i = 0; i < n; i++) {
        const int tok = E->toks[s + i];
        if (tok >= IMG_TOKEN) {
            DCHECK(E->mm_emb && E->mm_cursor < E->mm_count,
                   "hy4-tp: mm_emb underflow at pos %d (cursor=%d count=%d)", s + i, E->mm_cursor, E->mm_count);
            memcpy(E->h_emb + (size_t)i * D, E->mm_emb + (size_t)E->mm_cursor * D, (size_t)D * 2);
            E->mm_cursor++;
        } else {
            DCHECK(tok >= 0 && tok < V, "token id %d out of [0, %d)", tok, V);
            memcpy(E->h_emb + (size_t)i * D, E->embed + (size_t)tok * D, (size_t)D * 2);
        }
    }
    if (chunk_rope3) memcpy(E->h_rope3, chunk_rope3, (size_t)n * 3 * 4);
    if (async_engram && E->eg_on && n <= EG_SUB) E->eg_async.start(E, s, n);

    // [hy4-v2] Configure double-buffered prefill staging ring (reclaiming borrowed tail slots only for large chunks)
    bool evicted_layer[NL] = {};
    E->pf_use_pfs = (n >= E->pfs_borrow_min_n) && !E->pf_legacy && !E->all_vram && (E->pfs_cap > 0);
    E->pf_use_lookahead = E->pf_use_pfs && (n >= E->pfs_min_n);
    if (E->pf_use_pfs) {
        E->pf_used_pfs_any = true;
        evict_borrowed_slots_host(E, evicted_layer);
    }

    if (g_pf_prof.on && n > MAXR) g_pf_prof.begin();
    E->pool.run([&](int rank) {
        RankState& c = E->R[rank];
        if (E->pf_use_pfs) {
            for (int l = 1; l < NL; l++) {
                if (evicted_layer[l]) k_evict_above<<<1, NE, 0, c.st>>>(c.L[l].d_dslot, E->base_slots_total);
            }
            DCK(cudaEventRecord(c.pfs_free[0], c.st));
            DCK(cudaEventRecord(c.pfs_free[1], c.st));
            c.pfs_used[0] = 0;
            c.pfs_used[1] = 0;
            if (E->pf_use_lookahead) {
                pfs_copy_layer(E, rank, 1);
                if (NL > 2) pfs_copy_layer(E, rank, 2);
            }
        }
        if (chunk_rope3) {
            DCK(cudaMemcpyAsync(c.d_rope3, E->h_rope3, (size_t)n * 3 * 4, cudaMemcpyHostToDevice, c.st));
            c.d_rope3_cur = c.d_rope3;
        } else {
            c.d_rope3_cur = nullptr;
        }
        DCK(cudaMemcpyAsync(c.d_emb, E->h_emb, (size_t)n * D * 2, cudaMemcpyHostToDevice, c.st));
        k_embed<<<cdiv((size_t)n * D, 256), 256, 0, c.st>>>(c.d_emb, n, c.h, c.pre);
        for (int l = 0; l < NL; l++) layer_fwd_rank(E, rank, l, s, n);
        if (E->pf_use_pfs) {
            DCK(cudaStreamWaitEvent(c.st, c.pfs_rdy[0], 0));
            DCK(cudaStreamWaitEvent(c.st, c.pfs_rdy[1], 0));
        }
    });
    E->pf_use_pfs = false;
    E->pf_use_lookahead = false;
    if (E->cpu_lane_on) E->cpu_lane.abort_prefetch();
    if (g_pf_prof.on && n > MAXR) {
        DCK(cudaSetDevice(E->R[0].dev));
        DCK(cudaStreamSynchronize(E->R[0].st));
        g_pf_prof.finish(s, n);
    }
    if (async_engram && E->eg_on && n <= EG_SUB) E->eg_async.wait_all();
}

// ---------------------------------------------------------------- TP-sharded DFly2 speculative drafter

static void dfly_save_target_h(Engine* E, int row_idx, int src_row) {
    if (!E->dfly_on) return;
    E->pool.run([&](int rank) {
        RankState& c = E->R[rank];
        DCK(cudaMemcpyAsync(c.dfly.target_h, c.head_x + (size_t)row_idx * D, (size_t)D * 4,
                            cudaMemcpyDeviceToDevice, c.st));
    });
    E->dfly_have_h = true;
    E->dfly_src_row = src_row;
    E->dfly_have_draft = false;
}

static void dfly_draft_tp(Engine* E, int anchor_pos, int anchor_tok, int src_row,
                          int max_n_override = -1, float tau_override = -1.f) {
    const int ngpu = E->plan.ngpu;
    const int n_draft = std::clamp(max_n_override > 0 ? max_n_override : E->o.dspark_n, 1, DFLY_N);
    const float eff_tau = (tau_override >= 0.f) ? tau_override : E->o.dspark_tau;
    DCHECK(anchor_pos >= 1 && anchor_pos + DFLY_QW <= E->o.maxctx,
           "dfly_draft_tp: anchor_pos %d out of range [1, %d]", anchor_pos, E->o.maxctx - DFLY_QW);
    DCHECK(src_row >= 0 && src_row < MAXR, "dfly_draft_tp: src_row %d", src_row);

    // Stage [anchor_tok, MASK x5] embeddings on host
    memcpy(E->dfly_h_emb, E->embed + (size_t)anchor_tok * D, (size_t)D * 2);
    for (int r = 1; r < DFLY_QW; r++)
        memcpy(E->dfly_h_emb + (size_t)r * D, E->dfly_mask_emb.data(), (size_t)D * 2);

    const bool early_tau = (eff_tau > 0.f || E->df_opt) && (E->R[0].dfly.conf_w != nullptr);
    const bool use_df_opt = E->df_opt && (E->R[0].dfly.conf_w != nullptr);
    float cp = 1.f;
    float exp_tok = 1.f;
    const float t_fixed = std::max(5.f, E->df_t_base_ms + E->df_t_5l_ms);
    const float t_row = std::max(1.5f, E->df_t_row_ms);
    float best_tps = 1.f / t_fixed;
    int drafted = 0;
    E->dfly_stop = false;
    auto t5l_0 = clk::now();
    double t5l_ms = 0.0;

    E->pool.run([&](int rank) {
        RankState& c = E->R[rank];
        RankDFly& D2 = c.dfly;
        cudaStream_t st = c.st;

        // 1. Upload [anchor, MASK x5] -> D2.h [6][D] fp32
        DCK(cudaMemcpyAsync(D2.d_emb, E->dfly_h_emb, (size_t)DFLY_QW * D * 2, cudaMemcpyHostToDevice, st));
        k_bf16_f32<<<cdiv((size_t)DFLY_QW * D, 256), 256, 0, st>>>(D2.d_emb, (size_t)DFLY_QW * D, D2.h);

        // 2. Slot-0 MTP fusion: h[0] += gate * eh_proj(concat(enorm(h[0]), hnorm(target_h)))
        rms(st, D2.h, D, D2.f_enorm, D2.comb, D, 1, D);
        rms(st, D2.target_h, D, D2.f_hnorm, D2.comb + D, D, 1, D);
        lin32(c, D2.f_eh, D, 2 * D, D2.comb, 2 * D, 1, D2.ao, D);
        k_dfly_fuse_slot0<<<cdiv((size_t)D, 256), 256, 0, st>>>(D2.h, D2.f_gate, D2.ao, D);

        // 3. 5 TP-sharded dense MLA + SwiGLU layers reusing target KV from {25, 29, 33, 37, 41}
        const int anh = c.rp.dsa_nh;
        const int df_inter = c.rp.dfly_inter;
        const unsigned nhg = cdiv((size_t)anh, AT_HG);
        float* q = (float*)c.phase;
        float* o = q + (size_t)DFLY_QW * anh * KVW;
        float* v = o + (size_t)DFLY_QW * anh * HD;
        const bool host_kv = E->kv_in_ram;

        for (int i = 0; i < DFLY_NL; i++) {
            const RankDFlyLayer& DL = D2.L[i];
            const RankLayer& TW = c.L[DFLY_TARGETS[i]];
            bf16* const kvw_i = host_kv ? TW.d_kvw_host : TW.kvw;
            const int* const tsel_i = TW.x_ver_sel;

            // Pre-norm MLA projections (q_a/kv_a replicated, q_abs sharded by anh) — CUDA-graphed
            float* kv = D2.ao;  // [6][KVW] fits inside [6][D]
            run_dec_graph(E, rank, c.g_dfly_pre[i], st, [&] {
                rms(st, D2.h, D, DL.attn_norm, D2.x, D, DFLY_QW, D);
                lin32(c, DL.a_wq_a, QLR, D, D2.x, D, DFLY_QW, D2.qr, QLR);
                rms(st, D2.qr, QLR, DL.a_qnorm, D2.qr, QLR, DFLY_QW, QLR);
                lin32(c, DL.a_wkv_a, KVW, D, D2.x, D, DFLY_QW, kv, KVW);
                rms(st, kv, KVW, DL.a_kvnorm, kv, KVW, DFLY_QW, HD);
                lin32(c, DL.a_wq_abs, anh * KVW, QLR, D2.qr, QLR, DFLY_QW, q, anh * KVW);
            });
            rope(st, kv, KVW, DFLY_QW, 1, KVW, c.rope_inv[1], anchor_pos + E->rope_delta, 1, 0);
            rope(st, q, anh * KVW, DFLY_QW, anh, KVW, c.rope_inv[1], anchor_pos + E->rope_delta, 1, 0);

            int nsplit = 1;
            if (anchor_pos + DFLY_QW <= ITOPK) {
                bf16* kv_use = kvw_i;
                if (host_kv) {
                    const size_t n_u4 = (size_t)anchor_pos * (KVW / 8);
                    k_kv_copy_bf16<<<(unsigned)std::min<size_t>(256, cdiv(n_u4, 256)), 256, 0, st>>>(
                        kvw_i, c.kv_stage, n_u4);
                    k_kv_store<<<cdiv((size_t)DFLY_QW * KVW, 256), 256, 0, st>>>(
                        kv, KVW, DFLY_QW, KVW, c.kv_stage, KVW, anchor_pos, -1);
                    kv_use = c.kv_stage;
                } else {
                    k_kv_store<<<cdiv((size_t)DFLY_QW * KVW, 256), 256, 0, st>>>(
                        kv, KVW, DFLY_QW, KVW, kvw_i, KVW, anchor_pos, -1);
                }
                const int nk = anchor_pos + DFLY_QW;
                nsplit = std::max(1, std::min(32, (nk + AT_KT - 1) / AT_KT));
                const auto kern = ((long long)nsplit * AT_KT >= nk) ? k_attn_s : k_attn;
                kern<<<dim3(DFLY_QW, nhg, nsplit), 256, AT_SMEM, st>>>(
                    q, anchor_pos, kv_use, nullptr, nullptr, 0, ITOPK, DL.a_sink, o,
                    nsplit, c.part, 0, -1, ITOPK, 0, -1, nullptr, nullptr, nullptr, anh);
            } else {
                const int use_tsel = anchor_pos > ITOPK ? 1 : 0;
                bf16* kv_use = kvw_i;
                if (host_kv) {
                    k_kv_gather_dfly<<<ITOPK, 96, 0, st>>>(
                        kvw_i, tsel_i + (size_t)src_row * ITOPK, anchor_pos, use_tsel, c.kv_stage);
                    k_kv_store<<<cdiv((size_t)DFLY_QW * KVW, 256), 256, 0, st>>>(
                        kv, KVW, DFLY_QW, KVW, c.kv_stage, KVW, ITOPK, -1);
                    k_dfly_build_sel_staged<<<DFLY_QW, 256, 0, st>>>(
                        tsel_i + (size_t)src_row * ITOPK, anchor_pos, use_tsel, D2.d_sel);
                    kv_use = c.kv_stage;
                } else {
                    k_kv_store<<<cdiv((size_t)DFLY_QW * KVW, 256), 256, 0, st>>>(
                        kv, KVW, DFLY_QW, KVW, kvw_i, KVW, anchor_pos, -1);
                    k_dfly_build_sel<<<DFLY_QW, 256, 0, st>>>(
                        tsel_i + (size_t)src_row * ITOPK, anchor_pos, use_tsel, D2.d_sel);
                }
                const int nk = DFLY_LDSL;
                nsplit = std::max(1, std::min(32, (nk + AT_KT - 1) / AT_KT));
                const auto kern = ((long long)nsplit * AT_KT >= nk) ? k_attn_s : k_attn;
                kern<<<dim3(DFLY_QW, nhg, nsplit), 256, AT_SMEM, st>>>(
                    q, anchor_pos, kv_use, kv_use, D2.d_sel, DFLY_LDSL, DFLY_LDSL, DL.a_sink, o,
                    nsplit, c.part, 0, -1, 0, 0, -1, nullptr, nullptr, nullptr, anh);
            }
            if (nsplit > 1)
                k_attn_comb<<<dim3(DFLY_QW, anh), 256, 0, st>>>(
                    c.part, nsplit, DL.a_sink, o, 0, 0, nullptr, nullptr, nullptr, anh);

            // Fused V projection + gate + local o_proj -> AllReduce + post_proj_norm + SwiGLU MLP (+ final_norm on last)
            run_dec_graph(E, rank, c.g_dfly_post[i], st, [&] {
                k_wv_gemv_bf16<DFLY_QW><<<cdiv((size_t)anh * VD, 8), 256, 0, st>>>(DL.a_wv, anh, o, v);
                float* g = o;
                lin32(c, DL.a_wgate, anh * VD, D, D2.x, D, DFLY_QW, g, anh * VD);
                k_gate_mul<<<cdiv((size_t)DFLY_QW * anh * VD, 256), 256, 0, st>>>(v, g, DFLY_QW, anh * VD, anh * VD);
                lin32(c, DL.a_wo, D, anh * VD, v, anh * VD, DFLY_QW, D2.ao, D);
                E->comm.allreduce_f32(rank, D2.ao, D2.ao, DFLY_QW * D, st);
                rms(st, D2.ao, D, DL.a_onorm, D2.ao, D, DFLY_QW, D);
                k_add<<<cdiv((size_t)DFLY_QW * D, 256), 256, 0, st>>>(D2.h, D2.ao, (size_t)DFLY_QW * D);

                rms(st, D2.h, D, DL.ffn_norm, D2.x, D, DFLY_QW, D);
                lin32(c, DL.m_d_gate, df_inter, D, D2.x, D, DFLY_QW, D2.mlp_gu, 2 * df_inter);
                lin32(c, DL.m_d_up, df_inter, D, D2.x, D, DFLY_QW, D2.mlp_gu + df_inter, 2 * df_inter);
                k_glu_rows<<<cdiv((size_t)DFLY_QW * df_inter, 256), 256, 0, st>>>(
                    D2.mlp_gu, c.ones, DFLY_QW, D2.mlp_act, NO_CLAMP, df_inter);
                lin32(c, DL.m_d_down, D, df_inter, D2.mlp_act, df_inter, DFLY_QW, D2.ao, D);
                E->comm.allreduce_f32(rank, D2.ao, D2.ao, DFLY_QW * D, st);
                k_add<<<cdiv((size_t)DFLY_QW * D, 256), 256, 0, st>>>(D2.h, D2.ao, (size_t)DFLY_QW * D);
                if (i == DFLY_NL - 1) rms(st, D2.h, D, D2.final_norm, D2.h, D, DFLY_QW, D);
            });
        }

        // 5. Sequential TP-sharded hidden correction + fused 1-sync vocab-parallel lm_head & early stopping
        const int hc_inter = c.rp.dfly_hc_inter;
        for (int step = 0; step < n_draft; step++) {
            run_dec_graph(E, rank, c.g_dfly_hc[step], st, [&] {
                k_bf16_f32<<<cdiv((size_t)D, 256), 256, 0, st>>>(D2.d_emb, (size_t)D, D2.ao);
                rms(st, D2.h + (size_t)(step + 1) * D, D, D2.hc_hnorm, D2.comb, D, 1, D);
                rms(st, D2.ao, D, D2.hc_enorm, D2.comb + D, D, 1, D);
                lin32(c, D2.hc_gate, hc_inter, 2 * D, D2.comb, 2 * D, 1, D2.hc_gu, 2 * hc_inter);
                lin32(c, D2.hc_up, hc_inter, 2 * D, D2.comb, 2 * D, 1, D2.hc_gu + hc_inter, 2 * hc_inter);
                k_glu_rows<<<cdiv((size_t)hc_inter, 256), 256, 0, st>>>(
                    D2.hc_gu, c.ones, 1, D2.hc_act, NO_CLAMP, hc_inter);
                lin32(c, D2.hc_down, D, hc_inter, D2.hc_act, hc_inter, 1, D2.corr, D);
                E->comm.allreduce_f32(rank, D2.corr, D2.corr, D, st);
                k_add<<<cdiv((size_t)D, 256), 256, 0, st>>>(D2.corr, D2.h + (size_t)(step + 1) * D, (size_t)D);
                if (rank == 0 && D2.conf_w) k_dfly_conf<<<1, 256, 0, st>>>(D2.conf_w, D2.conf_b, D2.corr, D2.d_conf + step);
            });

            // Fused 1-sync: launch lm_head + argmax + conf D2H together (cuts 2 syncs/draft -> 1 sync/draft!)
            head_rows_gemv_local(1, c.head, c.rp.vr, D2.corr, c.d_logits, st);
            k_vocab_part<<<1, 1024, 0, st>>>(c.d_logits, c.rp.vr, c.rp.v0, nullptr, c.d_vpart);
            DCK(cudaMemcpyAsync(c.h_vpart, c.d_vpart, sizeof(VocabPart), cudaMemcpyDeviceToHost, st));
            if (rank == 0 && D2.conf_w) {
                DCK(cudaMemcpyAsync(D2.h_conf + step, D2.d_conf + step, 4, cudaMemcpyDeviceToHost, st));
            }
            DCK(cudaStreamSynchronize(st));
            if (step == 0 && rank == 0) t5l_ms = ms_since(t5l_0);
            E->comm.bar.wait(rank);
            if (rank == 0) {
                if (D2.conf_w) {
                    E->dconf[step] = D2.h_conf[step];
                    const float p = 1.f / (1.f + expf(-D2.h_conf[step]));
                    cp *= p;
                    if (use_df_opt) {
                        const float cand_exp = exp_tok + cp;
                        const float cand_tps = cand_exp / (t_fixed + (float)(step + 1) * t_row);
                        if (cand_tps <= best_tps) {
                            E->dfly_stop = true;
                        } else {
                            exp_tok = cand_exp;
                            best_tps = cand_tps;
                        }
                    } else if (early_tau && cp < eff_tau) {
                        E->dfly_stop = true;
                    }
                } else {
                    E->dconf[step] = 10.f;
                }
                if (!E->dfly_stop) {
                    float best_v = -INFINITY;
                    int best_id = 0;
                    for (int g = 0; g < ngpu; g++) {
                        const VocabPart& vp = E->R[g].h_vpart[0];
                        if (vp.max_v > best_v || (vp.max_v == best_v && vp.best_id < best_id)) {
                            best_v = vp.max_v;
                            best_id = vp.best_id;
                        }
                    }
                    E->drafts[step] = best_id;
                    drafted = step + 1;
                    if (step + 1 < n_draft) memcpy(E->dfly_h_emb, E->embed + (size_t)best_id * D, (size_t)D * 2);
                }
            }
            E->comm.bar.wait(rank);
            if (E->dfly_stop) break;
            if (step + 1 < n_draft) {
                DCK(cudaMemcpyAsync(D2.d_emb, E->dfly_h_emb, (size_t)D * 2, cudaMemcpyHostToDevice, st));
            }
        }
    });
    if (t5l_ms > 0.5 && t5l_ms < 40.0) {
        E->df_t_5l_ms = 0.90f * E->df_t_5l_ms + 0.10f * (float)t5l_ms;
    }

    if (early_tau) {
        for (int step = drafted; step < n_draft; step++) E->dconf[step] = -100.f;
    }
    E->dfly_draft_nd = drafted;
    E->dfly_have_draft = true;
    E->dfly_draft_pos = anchor_pos;
    E->dfly_draft_anchor = anchor_tok;
}

// ---------------------------------------------------------------- Hy4-native prompt-end snapshot & archive

static constexpr int N_SWA_LAYERS = 30;
static constexpr int N_DSA_LAYERS = 12;
static constexpr size_t CP_SWA_ELEMS = (size_t)N_SWA_LAYERS * WIN * KVW;
static constexpr size_t CP_TAIL_ELEMS = (size_t)N_DSA_LAYERS * XTAIL_RING * IDIM;
static constexpr size_t CP_RECORD_BYTES = 8 + CP_SWA_ELEMS * 2 + CP_TAIL_ELEMS * 2;

static void capture_cp_tp(Engine* E, int P) {
    if (!E || P < WIN || P > E->pos) return;
    if (!E->cps.empty() && E->cps.back().pos >= P) {
        for (const auto& c : E->cps) if (c.pos == P) return;
        while (!E->cps.empty() && E->cps.back().pos > P) E->cps.pop_back();
    }
    Engine::PrefixCp cp;
    cp.pos = P;
    cp.rope_delta = E->rope_delta;
    try {
        cp.swa.resize(CP_SWA_ELEMS);
        cp.x_tail.resize(CP_TAIL_ELEMS);
    } catch (const std::bad_alloc&) {
        return;
    }
    const int r0 = (P - WIN) & (ARING - 1);
    const int n1 = std::min(WIN, ARING - r0);
    const int n2 = WIN - n1;
    E->pool.run([&](int rank) {
        RankState& c = E->R[rank];
        int swa_idx = 0, dsa_idx = 0;
        for (int l = 0; l < NL; l++) {
            RankLayer& W = c.L[l];
            if (!is_dsa(l)) {
                if (rank == 0) {
                    bf16* dst = cp.swa.data() + (size_t)swa_idx * WIN * KVW;
                    if (n1 > 0) {
                        DCK(cudaMemcpyAsync(dst, W.kvw + (size_t)r0 * KVW,
                                            (size_t)n1 * KVW * 2, cudaMemcpyDeviceToHost, c.st));
                    }
                    if (n2 > 0) {
                        DCK(cudaMemcpyAsync(dst + (size_t)n1 * KVW, W.kvw,
                                            (size_t)n2 * KVW * 2, cudaMemcpyDeviceToHost, c.st));
                    }
                }
                swa_idx++;
            } else {
                if (E->plan.idx_owner[l] == rank && W.x_tail) {
                    DCK(cudaMemcpyAsync(cp.x_tail.data() + (size_t)dsa_idx * XTAIL_RING * IDIM,
                                        W.x_tail, (size_t)XTAIL_RING * IDIM * 2, cudaMemcpyDeviceToHost, c.st));
                }
                dsa_idx++;
            }
        }
        DCK(cudaStreamSynchronize(c.st));
    });
    E->cps.push_back(std::move(cp));
}

static void maybe_capture_cp_decode(Engine* E, int s_before, int pos_after) {
    if (!E || E->cp_step <= 0 || pos_after < E->cp_step) return;
    const int next_cp = ((s_before / E->cp_step) + 1) * E->cp_step;
    if (next_cp <= pos_after && (pos_after - next_cp) <= (ARING - WIN)) {
        capture_cp_tp(E, next_cp);
    }
}

static void pf_warm_cache_tp(Engine* E, int n_tot) {
    if (!E || !E->pf_warm || !E->o.dyn || E->all_vram || E->total_pool_slots <= 0 || E->o.dyn_window < 0) return;
    if (!E->pf_used_pfs_any && n_tot < 64) return;
    dyn_apply_all(E, true);
    const int ngpu = E->plan.ngpu;
    int r_order[HY4_MAX_GPUS];
    if (ngpu == 4) { r_order[0] = 1; r_order[1] = 3; r_order[2] = 0; r_order[3] = 2; }
    else { for (int r = 0; r < ngpu; r++) r_order[r] = r; }

    const int t = E->dyn_clock;
    const float decay = E->o.dyn_decay;
    int total_warm = 0;
    for (int l = 1; l < NL; l++) {
        DynLayer& D_ = E->dyn[l];
        if (!D_.pend_ops.empty() || D_.n_static >= D_.nslots) continue;
        const uint64_t* pcnt = E->pf_prompt_cnt[l];

        std::vector<int> free_j;
        for (int j = D_.n_static; j < D_.nslots; j++) {
            if (D_.dyn_e[j] < 0 && D_.pend_e[j] < 0) free_j.push_back(j);
        }
        std::vector<int> cands;
        cands.reserve(NE);
        for (int e = 0; e < NE; e++) {
            if (D_.h_dslot[e] < 0 && D_.h_cold_idx[e] >= 0 && (pcnt[e] > 0 || D_.score[e] > 0.f))
                cands.push_back(e);
        }
        if (cands.empty()) continue;
        auto sc_e = [&](int e) { return D_.score[e] * powf(decay, (float)(t - D_.score_t[e])); };
        std::sort(cands.begin(), cands.end(), [&](int a, int b) {
            const bool ha = pcnt[a] > 0, hb = pcnt[b] > 0;
            if (ha != hb) return ha > hb;
            if (pcnt[a] != pcnt[b]) return pcnt[a] > pcnt[b];
            const float sa = sc_e(a), sb = sc_e(b);
            return sa != sb ? sa > sb : a < b;
        });

        size_t ci = 0;
        for (int j : free_j) {
            if (ci >= cands.size()) break;
            const int e = cands[ci++];
            D_.pend_e[j] = e;
            D_.pend_ops.push_back({j, D_.slot_ids[j], e, -1});
            total_warm++;
        }
        // Also upgrade up to 8 cold dynamic slots with hot prompt experts (pcnt >= 2) replacing unseen victims
        if (n_tot >= 64 && ci < cands.size()) {
            std::vector<int> victs;
            for (int j = D_.n_static; j < D_.nslots; j++) {
                if (D_.pend_e[j] >= 0) continue;
                const int ve = D_.dyn_e[j];
                if (ve >= 0 && pcnt[ve] == 0) victs.push_back(j);
            }
            std::sort(victs.begin(), victs.end(), [&](int a, int b) {
                const float sa = sc_e(D_.dyn_e[a]), sb = sc_e(D_.dyn_e[b]);
                return sa != sb ? sa < sb : a < b;
            });
            int nsw = 0;
            for (size_t vi = 0; vi < victs.size() && ci < cands.size() && nsw < 8; vi++) {
                const int e = cands[ci++];
                if (pcnt[e] < 2) break;
                const int j = victs[vi];
                const int ve = D_.dyn_e[j];
                D_.pend_e[j] = e;
                D_.pend_ops.push_back({j, D_.slot_ids[j], e, ve});
                nsw++;
                total_warm++;
            }
        }
        if (!D_.pend_ops.empty()) {
            for (int ri = 0; ri < ngpu; ri++) {
                const int r = r_order[ri];
                RankState& c = E->R[r];
                DCK(cudaSetDevice(c.dev));
                uint8_t* pbase = c.dpool;
                const char* hbase = c.L[l].h_arena;
                const size_t slb = c.rp.sl_bytes;
                for (const auto& op : D_.pend_ops) {
                    const int cidx = D_.h_cold_idx[op.e];
                    DCK(cudaMemcpyAsync(pbase + (size_t)op.gslot * slb, hbase + (size_t)cidx * slb, slb,
                                        cudaMemcpyHostToDevice, c.cp));
                }
                DCK(cudaEventRecord(c.ev_adm[l], c.cp));
            }
        }
    }
    DCK(cudaSetDevice(E->R[0].dev));
    // For longer prefills (>= 256 tok), commit immediately (~25-30 ms once) so decode token 1 starts warm!
    if (total_warm > 0 && n_tot >= 256) dyn_apply_all(E, true);
}

static void capture_snap_tp(Engine* E, int P) {
    if (P <= 0 || P > E->pos) return;
    if (E->h_swa_snap.empty()) E->h_swa_snap.resize((size_t)N_SWA_LAYERS * ARING * KVW);
    E->pool.run([&](int rank) {
        RankState& c = E->R[rank];
        int swa_idx = 0;
        for (int l = 0; l < NL; l++) {
            RankLayer& W = c.L[l];
            if (!is_dsa(l)) {
                if (rank == 0) {
                    DCK(cudaMemcpyAsync(E->h_swa_snap.data() + (size_t)swa_idx * ARING * KVW,
                                        W.kvw, (size_t)ARING * KVW * 2, cudaMemcpyDeviceToHost, c.st));
                }
                swa_idx++;
            } else if (E->plan.idx_owner[l] == rank && W.x_tail && W.x_tail_snap) {
                DCK(cudaMemcpyAsync(W.x_tail_snap, W.x_tail, (size_t)XTAIL_RING * IDIM * 2,
                                    cudaMemcpyDeviceToDevice, c.st));
            }
        }
        DCK(cudaStreamSynchronize(c.st));
    });
    E->snap_saved_pos = P;
}

// ---------------------------------------------------------------- public engine API (hy4.h)

void set_mm(Engine* E, const uint16_t* emb, int n_emb, const int* rope3, int n_rope, int rope_delta) {
    if (!E) return;
    E->mm_emb = reinterpret_cast<const bf16*>(emb);
    E->mm_count = std::max(0, n_emb);
    E->mm_cursor = 0;
    E->mm_rope3 = rope3;
    E->mm_rope_n = std::max(0, n_rope);
    E->mm_rope_delta = rope_delta;
    E->mm_active = (emb != nullptr || rope3 != nullptr);
}

int prefill(Engine* E, const std::vector<int>& ids, std::vector<float>* nll, std::vector<int>* argmax, int follow) {
    (void)follow;
    if (g_prof.on) g_prof.flush();
    DCHECK(!ids.empty(), "prefill: empty prompt");
    const int n_tot = (int)ids.size();
    DCHECK(E->pos + n_tot <= E->o.maxctx, "prefill: %d + %d exceeds maxctx %d", E->pos, n_tot, E->o.maxctx);

    const bool mm_active = E->mm_active;
    const int* mm_rope3 = mm_active ? E->mm_rope3 : nullptr;
    const int mm_rope_n = mm_active ? E->mm_rope_n : 0;
    const int mm_rope_delta = mm_active ? E->mm_rope_delta : 0;
    struct MmGuard {
        Engine* E;
        ~MmGuard() {
            E->mm_active = false;
            E->mm_emb = nullptr;
            E->mm_count = 0;
            E->mm_cursor = 0;
            E->mm_rope3 = nullptr;
            E->mm_rope_n = 0;
            E->mm_rope_delta = 0;
            for (auto& r : E->R) r.d_rope3_cur = nullptr;
        }
    } mm_guard{E};

    dyn_apply_all(E, true);
    memset(E->pf_prompt_cnt, 0, sizeof(E->pf_prompt_cnt));
    E->pf_used_pfs_any = false;

    const int s0 = E->pos;
    if (E->snap_mark_pos == s0 && s0 > 0) capture_snap_tp(E, s0);

    E->toks.insert(E->toks.end(), ids.begin(), ids.end());
    E->pos += n_tot;
    E->dfly_have_draft = false;
    E->dfly_acc_ema = 2.5f;
    E->dfly_skip_cd = 0;
    E->lk_pre_ready = false;
    E->lk_hold = 0;

    if (nll) nll->assign(std::max(0, n_tot - 1), 0.f);
    if (argmax) argmax->assign(std::max(0, n_tot - 1), 0);

    int last_tok = 0;
    const int C = E->o.chunk;
    for (int c0 = 0; c0 < n_tot;) {
        if (E->pf_abort && *E->pf_abort) {
            if (mm_active && c0 > 0) {
                if (mm_rope3 && c0 <= mm_rope_n)
                    E->rope_delta = mm_rope3[(size_t)(c0 - 1) * 3] - (s0 + c0 - 1);
                else
                    E->rope_delta = mm_rope_delta;
            }
            E->pos = s0 + c0;
            E->toks.resize((size_t)E->pos);
            while (!E->cps.empty() && E->cps.back().pos > E->pos) E->cps.pop_back();
            E->dfly_have_h = false;
            E->dfly_have_draft = false;
            E->lk_pre_ready = false;
            throw PrefillAborted("prefill aborted by client disconnect");
        }
        const int s = s0 + c0;
        int m = std::min(C, n_tot - c0);
        // Split cleanly at snap_mark_pos so the prompt-end snapshot captures exact state at P
        if (E->snap_mark_pos > s && E->snap_mark_pos < s + m) m = E->snap_mark_pos - s;
        // Split cleanly at periodic checkpoint multiples (HY4_CP_STEP) for bit-exact partial-prefix reuse
        if (E->cp_step > 0) {
            const int next_cp = ((s / E->cp_step) + 1) * E->cp_step;
            if (next_cp > s && next_cp < s + m) m = next_cp - s;
        }
        // Split cleanly at mm_rope_n so a chunk never straddles 3D M-RoPE and post-image scalar delta
        if (mm_rope3 && c0 < mm_rope_n && c0 + m > mm_rope_n) m = mm_rope_n - c0;

        const int* chunk_rope3 = (mm_rope3 && c0 < mm_rope_n) ? (mm_rope3 + (size_t)c0 * 3) : nullptr;
        if (mm_active && !chunk_rope3) E->rope_delta = mm_rope_delta;

        run_forward_block(E, s, m, m <= MAXR, chunk_rope3);

        if (E->snap_mark_pos == s + m) capture_snap_tp(E, s + m);
        if (E->cp_step > 0 && ((s + m) % E->cp_step) == 0 && (s + m) >= E->cp_step) {
            capture_cp_tp(E, s + m);
        }

        if (nll || argmax) {
            const int eval_n = std::min(m, (n_tot - 1) - c0);
            if (eval_n > 0) {
                head_eval(E, 0, eval_n, argmax ? (argmax->data() + c0) : nullptr,
                          nll ? (ids.data() + c0 + 1) : nullptr, nll ? (nll->data() + c0) : nullptr, nullptr, false);
            }
        }
        if (c0 + m == n_tot) {
            head_eval(E, m - 1, 1, &last_tok, nullptr, nullptr, nullptr, true);
            dfly_save_target_h(E, 0, m <= MAXR ? m - 1 : 0);
        }
        c0 += m;
    }
    if (mm_active) {
        if (mm_rope3 && mm_rope_n > 0 && n_tot < mm_rope_n - 1)
            E->rope_delta = mm_rope3[(size_t)(n_tot - 1) * 3] - (s0 + n_tot - 1);
        else
            E->rope_delta = mm_rope_delta;
    }
    pf_warm_cache_tp(E, n_tot);
    return last_tok;
}

static int decode_impl(Engine* E, int t, StepTimes* tm, float* logits_out, bool allow_sample) {
    ensure_dec_thread_pinned(E);
    static const bool prof_env = getenv("HY4_TP_PROF") && atoi(getenv("HY4_TP_PROF")) != 0;
    if (prof_env) {
        g_prof.on = true;
        g_prof.ensure(E->plan);
    }
    auto t0 = clk::now();
    DCHECK(E->pos + 1 <= E->o.maxctx, "decode: pos %d exceeds maxctx %d", E->pos, E->o.maxctx);
    dyn_apply_all(E, false);

    const int s = E->pos;
    E->toks.push_back(t);
    E->pos++;
    E->lk_pre_ready = false;

    E->step_wait_route_ms = 0.0;
    E->step_cpu_ms = 0.0;
    E->step_lane_bytes = 0;
    E->step_nucold = 0;
    run_forward_block(E, s, 1, true);
    int next_tok = 0;
    head_eval(E, 0, 1, &next_tok, nullptr, nullptr, logits_out, allow_sample);
    dfly_save_target_h(E, 0, 0);
    maybe_capture_cp_decode(E, s, E->pos);

    auto td0 = clk::now();
    record_decode_routes(E, 1);
    if (E->o.dyn && !E->all_vram) dyn_update_decode(E, 1, tm);
    const double dyn_ms = ms_since(td0);
    double head_ms = 0.0;
    if (g_prof.on) g_prof.finish(dyn_ms, &head_ms);

    if (tm) {
        tm->total += ms_since(t0);
        tm->wait_route += E->step_wait_route_ms;
        tm->cpu += E->step_cpu_ms;
        tm->lane_bytes += (double)E->step_lane_bytes;
        tm->host_bytes += (double)E->step_lane_bytes;
        tm->nucold += E->step_nucold;
        tm->head += head_ms;
        tm->rows += 1;
        tm->plain += 1;
    }
    return next_tok;
}

int decode(Engine* E, int t, StepTimes* tm) { return decode_impl(E, t, tm, nullptr, true); }
int decode_logits(Engine* E, int t, float* out) { return decode_impl(E, t, nullptr, out, false); }
int decode_logits_plain(Engine* E, int t, float* out) {
    E->dfly_have_draft = false;
    return decode_impl(E, t, nullptr, out, false);
}

// Wave 4C: Prompt Lookup n-gram suffix matcher (longest recent match >= lk_min in last 256K tokens).
static int lookup_find(const Engine* E, int t, int* out, int maxd) {
    const int Lmin = E->lk_min;
    if (Lmin <= 0 || maxd <= 0) return 0;
    const std::vector<int>& h = E->toks;
    const int H = (int)h.size();
    if (H < Lmin + 1) return 0;
    const int t_prev = h[H - 1];
    const int jlo = std::max(Lmin - 1, H - 1 - 262144);
    int bj = -1, bl = 0;
    for (int j = H - 2; j >= jlo; j--) {
        if (h[j] != t) continue;
        if (Lmin >= 2 && h[j - 1] != t_prev) continue;
        int L = (Lmin >= 2) ? 2 : 1;
        while (L < 32 && j - L >= 0 && h[j - L] == h[H - L]) L++;
        if (L > bl) {
            bl = L;
            bj = j;
            if (L >= 32) break;
        }
    }
    if (bl < Lmin) return 0;
    const int nd = std::min(maxd, std::max(2, bl));
    int k = 0;
    for (int i = bj + 1; i < H && k < nd; i++) {
        if (h[i] < 0 || h[i] >= V) break;
        out[k++] = h[i];
        if (h[i] == EOS) break;
    }
    return k;
}

static int decode_spec_tp(Engine* E, int t, std::vector<int>& out, StepTimes* tm, int cap) {
    ensure_dec_thread_pinned(E);
    DCHECK(t >= 0 && t < V, "decode_spec: token id %d", t);
    if (cap == 1 || E->pos + 2 > E->o.maxctx) {
        out.push_back(decode_impl(E, t, tm, nullptr, true));
        if (tm) tm->npass += 1;
        return 1;
    }

    int max_lk = std::min(MAXR - 1, E->o.maxctx - E->pos - 1);
    if (cap > 0) max_lk = std::min(max_lk, cap - 1);

    int lk[MAXR] = {};
    int nlk = 0;
    bool lk_from_pre = false;
    if (E->lk_min > 0 && max_lk > 0) {
        if (E->lk_pre_ready && E->lk_pre_pos == E->pos && E->lk_pre_anchor == t) {
            nlk = std::min(E->lk_pre_nd, max_lk);
            for (int j = 0; j < nlk; j++) lk[j] = E->lk_pre_drafts[j];
            lk_from_pre = true;
        } else if (E->lk_hold > 0) {
            E->lk_hold--;
        } else {
            nlk = lookup_find(E, t, lk, max_lk);
        }
    }
    E->lk_pre_ready = false;

    bool dfly_can = E->dfly_on && E->dfly_have_h && E->pos >= 1 && E->pos + DFLY_QW <= E->o.maxctx;
    if (dfly_can && E->dfly_adapt && E->dfly_skip_cd > 0) {
        E->dfly_skip_cd--;
        dfly_can = false;
    }
    const bool dfly_ready = dfly_can && E->dfly_have_draft && E->dfly_draft_pos == E->pos && E->dfly_draft_anchor == t;
    const bool lk_direct = (nlk > 0) && (!dfly_can || (!dfly_ready && (lk_from_pre || nlk >= 3)));

    const int eff_dspark_n = (E->dfly_adapt && E->dfly_acc_ema < 1.95f) ? std::min(E->o.dspark_n, 2) : E->o.dspark_n;
    const float eff_dspark_tau =
        (E->dfly_adapt && E->dfly_acc_ema < 1.95f && E->o.dspark_tau > 0.f)
            ? std::min(0.85f, E->o.dspark_tau + 0.20f)
            : E->o.dspark_tau;

    auto t0 = clk::now();
    double draft_ms = 0.0;
    bool use_lk = false;
    int nd = 0;
    const int* dd = E->drafts;

    if (lk_direct) {
        use_lk = true;
        dd = lk;
        nd = nlk;
    } else if (dfly_can) {
        if (!dfly_ready) {
            auto td0 = clk::now();
            dfly_draft_tp(E, E->pos, t, E->dfly_src_row, eff_dspark_n, eff_dspark_tau);
            draft_ms += ms_since(td0);
        }
        int nd_dfly = std::clamp(eff_dspark_n, 1, DFLY_N);
        nd_dfly = std::min(nd_dfly, E->dfly_draft_nd);
        if (!E->df_opt && eff_dspark_tau > 0.f) {
            float cp = 1.f;
            int k = 0;
            while (k < nd_dfly && (cp *= (1.f / (1.f + expf(-E->dconf[k])))) >= eff_dspark_tau) k++;
            nd_dfly = k;
        }
        if (cap > 0) nd_dfly = std::min(nd_dfly, cap - 1);
        if (nlk > nd_dfly && (nd_dfly == 0 || lk[0] == E->drafts[0])) {
            use_lk = true;
            dd = lk;
            nd = nlk;
        } else {
            use_lk = false;
            dd = E->drafts;
            nd = nd_dfly;
        }
    } else if (nlk > 0) {
        use_lk = true;
        dd = lk;
        nd = nlk;
    } else {
        out.push_back(decode_impl(E, t, tm, nullptr, true));
        if (tm) tm->npass += 1;
        return 1;
    }

    if (cap > 0) nd = std::min(nd, cap - 1);
    nd = std::min(nd, std::min(MAXR - 1, E->o.maxctx - E->pos - 1));
    const int R = nd + 1;
    const int s = E->pos;
    DCHECK(s + R <= E->o.maxctx, "decode_spec: pos %d + %d > maxctx %d", s, R, E->o.maxctx);

    dyn_apply_all(E, false);
    E->toks.push_back(t);
    for (int j = 0; j < nd; j++) E->toks.push_back(dd[j]);
    E->pos = s + R;

    E->step_wait_route_ms = 0.0;
    E->step_cpu_ms = 0.0;
    E->step_lane_bytes = 0;
    E->step_nucold = 0;
    auto tv0 = clk::now();
    run_forward_block(E, s, R, true);
    const double ver_ms = ms_since(tv0);
    if (ver_ms > 4.0 && ver_ms < 250.0) {
        if (R == 1) {
            E->df_t_base_ms = 0.90f * E->df_t_base_ms + 0.10f * (float)ver_ms;
        } else {
            const float est_row = ((float)ver_ms - E->df_t_base_ms) / (float)(R - 1);
            if (est_row > 1.5f && est_row < 60.f) E->df_t_row_ms = 0.90f * E->df_t_row_ms + 0.10f * est_row;
        }
    }

    auto th0 = clk::now();
    int g[MAXR] = {};
    int a = 0;
    if (E->samp_on) {
        // Compute vocab-parallel logits + local top-64 pairs on all ranks, then exact speculative acceptance on Rank 0
        E->pool.run([&](int rank) {
            RankState& c = E->R[rank];
            cudaStream_t st = c.st;
            k_sumsq<<<R, 256, 0, st>>>(c.h, HC * D, c.ss);
            sgemm(c.blas, c.h, HC * D, c.hc_head_fn, HC * D, c.mix, HC, R, HC, HC * D);
            k_hc_head_pre<<<cdiv((size_t)R * HC, 256), 256, 0, st>>>(
                c.mix, c.ss, c.hc_head_scale, c.hc_head_base, R, c.hpre);
            k_hc_pre<<<cdiv((size_t)R * D, 256), 256, 0, st>>>(c.h, c.hpre, R, c.head_x);
            rms(st, c.head_x, D, c.fnorm, c.head_x, D, R, D);
            head_rows_gemv_local(R, c.head, c.rp.vr, c.head_x, c.d_logits, st);
            samp_topk_local(c.d_logits, c.rp.vr, R, c.rp.v0, c.d_spairs, st);
            DCK(cudaMemcpyAsync(c.h_spairs, c.d_spairs, (size_t)R * SAMP_TOPK * 2 * 4,
                                cudaMemcpyDeviceToHost, st));
            DCK(cudaStreamSynchronize(st));
        });
        RankState& c0 = E->R[0];
        const int eff_ng = upload_spairs_to_rank0(E, R);
        int in_toks[MAXR + 1];
        in_toks[0] = t;
        for (int j = 0; j < nd; j++) in_toks[j + 1] = dd[j];
        samp_merge_accept(E->samp, c0.d_spairs_all, eff_ng, in_toks, nd, s, EOS, -1, E->h_emit, c0.st);
        DCK(cudaStreamSynchronize(c0.st));
        a = E->h_emit[0] - 1;
        DCHECK(a >= 0 && a <= nd, "decode_spec: sampled acceptance %d of %d", a, nd);
        for (int j = 0; j <= a; j++) g[j] = E->h_emit[1 + j];
    } else {
        head_eval(E, 0, R, g, nullptr, nullptr, nullptr, false);
        while (a < nd && dd[a] == g[a]) a++;
    }
    const double head_ms = ms_since(th0);

    if (use_lk) {
        E->lk_passes++;
        E->lk_verified += nd;
        E->lk_accepted += a;
        if (a == 0) E->lk_hold = 8;
    } else if (E->dfly_adapt && nd > 0) {
        E->dfly_acc_ema = 0.80f * E->dfly_acc_ema + 0.20f * (float)(a + 1);
        if (E->dfly_acc_ema < 1.45f) E->dfly_skip_cd = 12;
    }

    for (int j = 0; j < a; j++)
        if (g[j] == EOS) { a = j; break; }
    for (int j = 0; j <= a; j++) out.push_back(g[j]);

    // Update dynamic LFU ONLY on the (a + 1) accepted rows (deferred after DFly2 when HY4_BG_BOUND=1 to avoid PCIe clash!)
    auto tc0 = clk::now();
    record_decode_routes(E, a + 1);
    if (!E->bg_bound && E->o.dyn && !E->all_vram) dyn_update_decode(E, a + 1, tm);
    double commit_ms = ms_since(tc0);

    // Zero-copy exact rollback to s + a + 1 (linear DSA KV/x_ik + 16-slot x_tail + 1024-slot SWA ring)
    E->toks.resize((size_t)(s + a + 1));
    E->pos = s + a + 1;
    maybe_capture_cp_decode(E, s, E->pos);

    // Save post-final_norm hidden state of last accepted row `a` on all ranks, then pre-draft next step
    dfly_save_target_h(E, a, a);
    auto td1 = clk::now();
    if (g[a] != EOS && (cap <= 0 || a + 1 < cap)) {
        int next_nlk = 0;
        if (E->lk_min > 0 && E->lk_hold == 0) {
            const int next_max = std::min(MAXR - 1, E->o.maxctx - E->pos - 1);
            if (next_max > 0) next_nlk = lookup_find(E, g[a], E->lk_pre_drafts, next_max);
        }
        if (next_nlk >= 3 || (!E->dfly_on && next_nlk >= 1)) {
            E->lk_pre_ready = true;
            E->lk_pre_pos = E->pos;
            E->lk_pre_anchor = g[a];
            E->lk_pre_nd = next_nlk;
            if (E->dfly_on) E->lk_dfly_skipped++;
        } else if (E->dfly_on && !(E->dfly_adapt && E->dfly_skip_cd > 0) && E->pos + DFLY_QW <= E->o.maxctx) {
            const int next_n = (E->dfly_adapt && E->dfly_acc_ema < 1.95f) ? std::min(E->o.dspark_n, 2) : E->o.dspark_n;
            const float next_tau =
                (E->dfly_adapt && E->dfly_acc_ema < 1.95f && E->o.dspark_tau > 0.f)
                    ? std::min(0.85f, E->o.dspark_tau + 0.20f)
                    : E->o.dspark_tau;
            dfly_draft_tp(E, E->pos, g[a], a, next_n, next_tau);
        }
    }
    draft_ms += ms_since(td1);
    if (E->bg_bound && E->o.dyn && !E->all_vram) {
        auto tc1 = clk::now();
        dyn_update_decode(E, a + 1, tm);
        commit_ms += ms_since(tc1);
    }

    if (tm) {
        tm->wait_route += E->step_wait_route_ms;
        tm->cpu += E->step_cpu_ms;
        tm->lane_bytes += (double)E->step_lane_bytes;
        tm->host_bytes += (double)E->step_lane_bytes;
        tm->nucold += E->step_nucold;
        tm->head += head_ms;
        tm->draft += draft_ms;
        tm->commit += commit_ms;
        tm->total += ms_since(t0);
        tm->npass += 1;
        tm->nacc += a;
        tm->rows = R;
        tm->plain = (nd == 0) ? 1 : 0;
    }
    return a + 1;
}

int decode_spec(Engine* E, int t, std::vector<int>& out, StepTimes* tm, int cap) {
    if (E->dfly_on || E->lk_min > 0) return decode_spec_tp(E, t, out, tm, cap);
    const int nxt = decode_impl(E, t, tm, nullptr, true);
    out.push_back(nxt);
    if (tm) tm->npass++;
    return 1;
}

void forward_rows(Engine* E, const int* t, int n, float* out) {
    ensure_dec_thread_pinned(E);
    DCHECK(n >= 1 && n <= MAXR, "forward_rows: n=%d out of [1..%d]", n, MAXR);
    DCHECK(E->pos + n <= E->o.maxctx, "forward_rows: pos %d + %d > maxctx %d", E->pos, n, E->o.maxctx);
    dyn_apply_all(E, false);

    const int s = E->pos;
    for (int i = 0; i < n; i++) E->toks.push_back(t[i]);
    E->pos += n;

    run_forward_block(E, s, n, true);
    head_eval(E, 0, n, nullptr, nullptr, nullptr, out, false);
    dfly_save_target_h(E, n - 1, n - 1);
    maybe_capture_cp_decode(E, s, E->pos);
    if (E->o.dyn && !E->all_vram) dyn_update_decode(E, n, nullptr);
}

void reset(Engine* E) {
    E->eg_async.wait_all();
    dyn_apply_all(E, true);
    if (!E->route_dump_path.empty() && E->route_toks >= 512) dump_route_counts(E, true);
    E->pos = 0;
    E->toks.clear();
    E->rope_delta = 0;
    E->mm_active = false;
    E->mm_emb = nullptr;
    E->mm_count = 0;
    E->mm_cursor = 0;
    E->mm_rope3 = nullptr;
    E->mm_rope_n = 0;
    E->mm_rope_delta = 0;
    E->snap_mark_pos = -1;
    E->snap_saved_pos = -1;
    E->cps.clear();
    E->dfly_have_h = false;
    E->dfly_have_draft = false;
    E->dfly_draft_pos = -1;
    E->dfly_draft_anchor = -1;
    E->dfly_draft_nd = 0;
    E->dfly_acc_ema = 2.5f;
    E->dfly_skip_cd = 0;
    E->lk_hold = 0;
    E->lk_pre_ready = false;
    E->lk_pre_pos = -1;
    E->lk_pre_anchor = -1;
    E->lk_pre_nd = 0;
}

void set_sampling(Engine* E, float temperature, float top_p, int top_k, float min_p, unsigned long long seed) {
    E->samp_on = (temperature > 0.f);
    if (E->samp_on && E->samp) {
        RankState& c0 = E->R[0];
        DCK(cudaSetDevice(c0.dev));
        samp_set(E->samp, temperature, top_p, top_k, min_p, seed, c0.st);
        DCK(cudaStreamSynchronize(c0.st));
    }
}

double tier_reset(Engine* E) {
    if (E->total_pool_slots <= 0 || E->all_vram) return -1.0;
    auto t0 = clk::now();
    dyn_apply_all(E, true);
    for (int l = 1; l < NL; l++) {
        DynLayer& D_ = E->dyn[l];
        // Preserve static prior-pinned slots [0 .. n_static-1] (they are not in W.h_arena); reset dynamic slots only.
        for (int j = D_.n_static; j < D_.nslots; j++) {
            const int ve = D_.dyn_e[j];
            if (ve >= 0 && D_.h_dslot[ve] == D_.slot_ids[j]) D_.h_dslot[ve] = -1;
            D_.dyn_e[j] = -1;
            D_.pend_e[j] = -1;
        }
        D_.score.assign(NE, 0.f);
        D_.score_fast.assign(NE, 0.f);
        D_.score_slow.assign(NE, 0.f);
        D_.score_t.assign(NE, 0);
        D_.miss_t.assign(NE, -1000000);
        D_.pend_ops.clear();
    }
    E->pool.run([&](int rank) {
        RankState& c = E->R[rank];
        for (int l = 1; l < NL; l++) {
            DCK(cudaMemcpyAsync(c.L[l].d_dslot, E->dyn[l].h_dslot.data(), NE * 4, cudaMemcpyHostToDevice, c.st));
        }
        DCK(cudaStreamSynchronize(c.st));
    });
    E->dyn_clock = 0;
    return ms_since(t0);
}

// ---------------------------------------------------------------- Hy4-native sequence state & C-API hooks

struct Hy4SeqHdr {
    uint32_t magic = 0x48593454u;  // "HY4T"
    uint32_t version = 1;
    int32_t pos = 0;
    int32_t snap_pos = -1;
    int32_t swa_keep = 0;
    int32_t has_dfly_h = 0;
    int32_t has_ver_sel = 0;
    int32_t rope_delta = 0;
};

void set_prefill_abort(Engine* E, const int* flag) { E->pf_abort = flag; }
void snap_mark(Engine* E, int P) {
    if (P <= 0) {
        E->snap_mark_pos = -1;
        E->snap_saved_pos = -1;
    } else {
        E->snap_mark_pos = P;
    }
}
int snap_pos(Engine* E) { return E->snap_saved_pos; }
int engine_pos(Engine* E) { return E->pos; }
const std::vector<int>& engine_tokens(Engine* E) { return E->toks; }

int snap_restore(Engine* E) {
    const int P = E->snap_saved_pos;
    if (P <= 0 || P > E->pos || E->h_swa_snap.empty()) return -1;
    E->eg_async.wait_all();
    dyn_apply_all(E, true);
    E->pool.run([&](int rank) {
        RankState& c = E->R[rank];
        int swa_idx = 0;
        for (int l = 0; l < NL; l++) {
            RankLayer& W = c.L[l];
            if (!is_dsa(l)) {
                DCK(cudaMemcpyAsync(W.kvw, E->h_swa_snap.data() + (size_t)swa_idx * ARING * KVW,
                                    (size_t)ARING * KVW * 2, cudaMemcpyHostToDevice, c.st));
                swa_idx++;
            } else if (E->plan.idx_owner[l] == rank && W.x_tail && W.x_tail_snap) {
                DCK(cudaMemcpyAsync(W.x_tail, W.x_tail_snap, (size_t)XTAIL_RING * IDIM * 2,
                                    cudaMemcpyDeviceToDevice, c.st));
            }
        }
        DCK(cudaStreamSynchronize(c.st));
    });
    E->pos = P;
    E->toks.resize((size_t)P);
    while (!E->cps.empty() && E->cps.back().pos > P) E->cps.pop_back();
    E->dfly_have_h = false;
    E->dfly_have_draft = false;
    E->lk_hold = 0;
    E->lk_pre_ready = false;
    return P;
}

int cp_step(const Engine* E) { return E ? E->cp_step : 0; }
int cp_count(const Engine* E) { return E ? (int)E->cps.size() : 0; }

int cp_restore(Engine* E, int target_pos) {
    if (!E || target_pos < WIN || target_pos > E->pos) return -1;
    int idx = -1;
    for (int i = 0; i < (int)E->cps.size(); i++) {
        if (E->cps[i].pos == target_pos) { idx = i; break; }
    }
    if (idx < 0) return -1;
    const Engine::PrefixCp& cp = E->cps[idx];
    if (cp.swa.size() != CP_SWA_ELEMS || cp.x_tail.size() != CP_TAIL_ELEMS) return -1;

    E->eg_async.wait_all();
    dyn_apply_all(E, true);
    const int r0 = (target_pos - WIN) & (ARING - 1);
    const int n1 = std::min(WIN, ARING - r0);
    const int n2 = WIN - n1;
    E->pool.run([&](int rank) {
        RankState& c = E->R[rank];
        int swa_idx = 0, dsa_idx = 0;
        for (int l = 0; l < NL; l++) {
            RankLayer& W = c.L[l];
            if (!is_dsa(l)) {
                const bf16* sp = cp.swa.data() + (size_t)swa_idx * WIN * KVW;
                if (n1 > 0) {
                    DCK(cudaMemcpyAsync(W.kvw + (size_t)r0 * KVW, sp,
                                        (size_t)n1 * KVW * 2, cudaMemcpyHostToDevice, c.st));
                }
                if (n2 > 0) {
                    DCK(cudaMemcpyAsync(W.kvw, sp + (size_t)n1 * KVW,
                                        (size_t)n2 * KVW * 2, cudaMemcpyHostToDevice, c.st));
                }
                swa_idx++;
            } else {
                if (E->plan.idx_owner[l] == rank && W.x_tail) {
                    DCK(cudaMemcpyAsync(W.x_tail, cp.x_tail.data() + (size_t)dsa_idx * XTAIL_RING * IDIM,
                                        (size_t)XTAIL_RING * IDIM * 2, cudaMemcpyHostToDevice, c.st));
                }
                dsa_idx++;
            }
        }
        DCK(cudaStreamSynchronize(c.st));
    });
    E->pos = target_pos;
    E->toks.resize((size_t)target_pos);
    E->rope_delta = cp.rope_delta;
    if (E->snap_saved_pos > target_pos) E->snap_saved_pos = -1;
    E->cps.resize((size_t)(idx + 1));
    E->dfly_have_h = false;
    E->dfly_have_draft = false;
    E->lk_hold = 0;
    E->lk_pre_ready = false;
    return target_pos;
}

int trim(Engine* E, int L) {
    if (L <= 0 || L > E->pos) return 0;
    if (L == E->pos) return 1;
    if (L == E->snap_saved_pos) return snap_restore(E) == L ? 1 : 0;
    // Exact zero-copy rollback requires both SWA ring (512 slack) and DSA 16-slot x_tail ring (12 slack) intact
    const int delta = E->pos - L;
    if (delta > XTAIL_RING - ICR || delta >= ARING - WIN) return 0;
    E->pos = L;
    E->toks.resize((size_t)L);
    if (E->snap_saved_pos > L) E->snap_saved_pos = -1;
    while (!E->cps.empty() && E->cps.back().pos > L) E->cps.pop_back();
    E->dfly_have_h = false;
    E->dfly_have_draft = false;
    E->lk_hold = 0;
    E->lk_pre_ready = false;
    return 1;
}

size_t seq_bytes(Engine* E, bool /*park*/) {
    if (!E || E->pos <= 0) return 0;
    const int pos = E->pos;
    const int ng = pos / ICR;
    const int swa_keep = std::min(pos, WIN);
    const bool has_snap = (E->snap_saved_pos > 0 && E->snap_saved_pos <= pos && !E->h_swa_snap.empty());
    size_t b = sizeof(Hy4SeqHdr);
    b += (size_t)pos * 4;                                          // toks
    b += (size_t)N_DSA_LAYERS * (size_t)pos * KVW * 2;             // DSA KV
    b += (size_t)N_DSA_LAYERS * (size_t)ng * IDIM * 2;             // DSA x_ik
    b += (size_t)N_DSA_LAYERS * (size_t)XTAIL_RING * IDIM * 2;     // DSA x_tail
    b += (size_t)N_SWA_LAYERS * (size_t)swa_keep * KVW * 2;        // SWA active window
    if (E->dfly_on && E->dfly_have_h) b += (size_t)D * 4;          // DFly2 target_h
    if (E->dfly_on && pos > ITOPK) b += (size_t)DFLY_NL * ITOPK * 4;  // DFly2 x_ver_sel
    if (has_snap) {
        b += (size_t)N_SWA_LAYERS * ARING * KVW * 2;
        b += (size_t)N_DSA_LAYERS * XTAIL_RING * IDIM * 2;
    }
    int n_cp = 0;
    for (const auto& cp : E->cps) {
        if (cp.pos >= WIN && cp.pos <= pos && cp.swa.size() == CP_SWA_ELEMS && cp.x_tail.size() == CP_TAIL_ELEMS)
            n_cp++;
    }
    if (n_cp > 0) b += 4 + (size_t)n_cp * CP_RECORD_BYTES;
    return b;
}

size_t seq_save(Engine* E, std::vector<uint8_t>& out) {
    out.clear();
    if (!E || E->pos <= 0) return 0;
    E->eg_async.wait_all();
    dyn_apply_all(E, true);

    const int pos = E->pos;
    const int ng = pos / ICR;
    const int swa_keep = std::min(pos, WIN);
    const bool has_dfly_h = E->dfly_on && E->dfly_have_h;
    const bool has_ver_sel = E->dfly_on && pos > ITOPK;
    const bool has_snap = (E->snap_saved_pos > 0 && E->snap_saved_pos <= pos && !E->h_swa_snap.empty());
    int n_cp = 0;
    for (const auto& cp : E->cps) {
        if (cp.pos >= WIN && cp.pos <= pos && cp.swa.size() == CP_SWA_ELEMS && cp.x_tail.size() == CP_TAIL_ELEMS)
            n_cp++;
    }

    Hy4SeqHdr hdr{};
    hdr.version = n_cp > 0 ? 2u : 1u;
    hdr.pos = pos;
    hdr.snap_pos = has_snap ? E->snap_saved_pos : -1;
    hdr.swa_keep = swa_keep;
    hdr.has_dfly_h = has_dfly_h ? 1 : 0;
    hdr.has_ver_sel = has_ver_sel ? 1 : 0;
    hdr.rope_delta = E->rope_delta;

    const size_t total = seq_bytes(E, false);
    out.resize(total);
    uint8_t* p = out.data();
    auto put = [&](const void* src, size_t n) {
        if (n > 0) memcpy(p, src, n);
        p += n;
    };
    put(&hdr, sizeof(hdr));
    put(E->toks.data(), (size_t)pos * 4);

    // 1. 12 DSA layers: kvw + x_ik + x_tail
    for (int l = 0; l < NL; l++) {
        if (!is_dsa(l)) continue;
        const size_t kv_b = (size_t)pos * KVW * 2;
        if (E->kv_in_ram) {
            put(E->h_kvw[l], kv_b);
        } else {
            DCK(cudaSetDevice(E->R[0].dev));
            DCK(cudaMemcpy(p, E->R[0].L[l].kvw, kv_b, cudaMemcpyDeviceToHost));
            p += kv_b;
        }
        const int own = E->plan.idx_owner[l];
        DCK(cudaSetDevice(E->R[own].dev));
        const size_t ik_b = (size_t)ng * IDIM * 2;
        if (ik_b > 0) {
            DCK(cudaMemcpy(p, E->R[own].L[l].x_ik, ik_b, cudaMemcpyDeviceToHost));
            p += ik_b;
        }
        const size_t tl_b = (size_t)XTAIL_RING * IDIM * 2;
        DCK(cudaMemcpy(p, E->R[own].L[l].x_tail, tl_b, cudaMemcpyDeviceToHost));
        p += tl_b;
    }

    // 2. 30 SWA layers: chronological last `swa_keep` rows [pos - swa_keep .. pos)
    DCK(cudaSetDevice(E->R[0].dev));
    const int r0 = (pos - swa_keep) & (ARING - 1);
    const int n1 = std::min(swa_keep, ARING - r0);
    const int n2 = swa_keep - n1;
    for (int l = 0; l < NL; l++) {
        if (is_dsa(l)) continue;
        const bf16* ring = E->R[0].L[l].kvw;
        if (n1 > 0) {
            const size_t b1 = (size_t)n1 * KVW * 2;
            DCK(cudaMemcpy(p, ring + (size_t)r0 * KVW, b1, cudaMemcpyDeviceToHost));
            p += b1;
        }
        if (n2 > 0) {
            const size_t b2 = (size_t)n2 * KVW * 2;
            DCK(cudaMemcpy(p, ring, b2, cudaMemcpyDeviceToHost));
            p += b2;
        }
    }

    // 3. DFly2 target_h + x_ver_sel (if active)
    if (has_dfly_h) {
        DCK(cudaSetDevice(E->R[0].dev));
        DCK(cudaMemcpy(p, E->R[0].dfly.target_h, (size_t)D * 4, cudaMemcpyDeviceToHost));
        p += (size_t)D * 4;
    }
    if (has_ver_sel) {
        DCK(cudaSetDevice(E->R[0].dev));
        const size_t sb = (size_t)ITOPK * 4;
        for (int i = 0; i < DFLY_NL; i++) {
            const int tl = DFLY_TARGETS[i];
            DCK(cudaMemcpy(p, E->R[0].L[tl].x_ver_sel + (size_t)E->dfly_src_row * ITOPK, sb, cudaMemcpyDeviceToHost));
            p += sb;
        }
    }

    // 4. Optional prompt-end snapshot
    if (has_snap) {
        put(E->h_swa_snap.data(), (size_t)N_SWA_LAYERS * ARING * KVW * 2);
        const size_t tl_b = (size_t)XTAIL_RING * IDIM * 2;
        for (int l = 0; l < NL; l++) {
            if (!is_dsa(l)) continue;
            const int own = E->plan.idx_owner[l];
            DCK(cudaSetDevice(E->R[own].dev));
            DCK(cudaMemcpy(p, E->R[own].L[l].x_tail_snap, tl_b, cudaMemcpyDeviceToHost));
            p += tl_b;
        }
    }
    // 5. Optional periodic partial-prefix checkpoints (v2 payload)
    if (n_cp > 0) {
        int32_t cnt = n_cp;
        put(&cnt, 4);
        for (const auto& cp : E->cps) {
            if (cp.pos < WIN || cp.pos > pos || cp.swa.size() != CP_SWA_ELEMS || cp.x_tail.size() != CP_TAIL_ELEMS)
                continue;
            int32_t cpos = cp.pos;
            int32_t crd = cp.rope_delta;
            put(&cpos, 4);
            put(&crd, 4);
            put(cp.swa.data(), CP_SWA_ELEMS * 2);
            put(cp.x_tail.data(), CP_TAIL_ELEMS * 2);
        }
    }
    DCK(cudaSetDevice(E->R[0].dev));
    DCHECK((size_t)(p - out.data()) == total, "seq_save size mismatch %zu != %zu", (size_t)(p - out.data()), total);
    return total;
}

int seq_load(Engine* E, const std::vector<uint8_t>& in) {
    if (!E || in.size() < sizeof(Hy4SeqHdr)) return -1;
    Hy4SeqHdr hdr{};
    memcpy(&hdr, in.data(), sizeof(hdr));
    if (hdr.magic != 0x48593454u || (hdr.version != 1 && hdr.version != 2)) return -1;
    if (hdr.pos <= 0 || hdr.pos > E->o.maxctx) return -1;
    const int pos = hdr.pos;
    const int ng = pos / ICR;
    const int swa_keep = hdr.swa_keep;
    if (swa_keep < 0 || swa_keep > WIN || swa_keep > pos) return -1;
    const bool has_snap = (hdr.snap_pos > 0 && hdr.snap_pos <= pos);

    size_t expect = sizeof(Hy4SeqHdr) + (size_t)pos * 4 +
                    (size_t)N_DSA_LAYERS * ((size_t)pos * KVW * 2 + (size_t)ng * IDIM * 2 + (size_t)XTAIL_RING * IDIM * 2) +
                    (size_t)N_SWA_LAYERS * (size_t)swa_keep * KVW * 2 +
                    (hdr.has_dfly_h ? (size_t)D * 4 : 0) +
                    (hdr.has_ver_sel ? (size_t)DFLY_NL * ITOPK * 4 : 0) +
                    (has_snap ? ((size_t)N_SWA_LAYERS * ARING * KVW * 2 + (size_t)N_DSA_LAYERS * XTAIL_RING * IDIM * 2) : 0);
    int32_t n_cp = 0;
    if (hdr.version == 1) {
        if (in.size() != expect) return -1;
    } else {
        if (in.size() < expect + 4) return -1;
        memcpy(&n_cp, in.data() + expect, 4);
        if (n_cp < 0 || n_cp > 1024) return -1;
        if (in.size() != expect + 4 + (size_t)n_cp * CP_RECORD_BYTES) return -1;
    }

    reset(E);
    const uint8_t* p = in.data() + sizeof(hdr);
    E->toks.resize((size_t)pos);
    memcpy(E->toks.data(), p, (size_t)pos * 4);
    p += (size_t)pos * 4;
    E->pos = pos;
    E->rope_delta = hdr.rope_delta;

    // Pre-compute byte offsets inside blob so all N ranks can restore concurrently
    const uint8_t* dsa_kvw_ptr[NL] = {};
    const uint8_t* dsa_ik_ptr[NL] = {};
    const uint8_t* dsa_tail_ptr[NL] = {};
    for (int l = 0; l < NL; l++) {
        if (!is_dsa(l)) continue;
        dsa_kvw_ptr[l] = p; p += (size_t)pos * KVW * 2;
        dsa_ik_ptr[l] = p; p += (size_t)ng * IDIM * 2;
        dsa_tail_ptr[l] = p; p += (size_t)XTAIL_RING * IDIM * 2;
    }
    const uint8_t* swa_ptr[NL] = {};
    for (int l = 0; l < NL; l++) {
        if (is_dsa(l)) continue;
        swa_ptr[l] = p; p += (size_t)swa_keep * KVW * 2;
    }
    const uint8_t* dfly_h_ptr = hdr.has_dfly_h ? p : nullptr;
    if (hdr.has_dfly_h) p += (size_t)D * 4;
    const uint8_t* ver_sel_ptr[DFLY_NL] = {};
    if (hdr.has_ver_sel) {
        for (int i = 0; i < DFLY_NL; i++) { ver_sel_ptr[i] = p; p += (size_t)ITOPK * 4; }
    }
    const uint8_t* snap_swa_ptr = has_snap ? p : nullptr;
    if (has_snap) {
        E->h_swa_snap.resize((size_t)N_SWA_LAYERS * ARING * KVW);
        memcpy(E->h_swa_snap.data(), snap_swa_ptr, (size_t)N_SWA_LAYERS * ARING * KVW * 2);
        p += (size_t)N_SWA_LAYERS * ARING * KVW * 2;
    }
    const uint8_t* snap_tail_ptr[NL] = {};
    if (has_snap) {
        for (int l = 0; l < NL; l++) {
            if (!is_dsa(l)) continue;
            snap_tail_ptr[l] = p; p += (size_t)XTAIL_RING * IDIM * 2;
        }
    }
    if (hdr.version == 2 && n_cp > 0) {
        p += 4;  // n_cp already validated
        E->cps.clear();
        E->cps.reserve((size_t)n_cp);
        int prev_cp = 0;
        for (int i = 0; i < n_cp; i++) {
            int32_t cpos = 0, crd = 0;
            memcpy(&cpos, p, 4); p += 4;
            memcpy(&crd, p, 4); p += 4;
            if (cpos < WIN || cpos > pos || cpos <= prev_cp) {
                E->cps.clear();
                break;
            }
            Engine::PrefixCp cp;
            cp.pos = cpos;
            cp.rope_delta = crd;
            cp.swa.resize(CP_SWA_ELEMS);
            cp.x_tail.resize(CP_TAIL_ELEMS);
            memcpy(cp.swa.data(), p, CP_SWA_ELEMS * 2); p += CP_SWA_ELEMS * 2;
            memcpy(cp.x_tail.data(), p, CP_TAIL_ELEMS * 2); p += CP_TAIL_ELEMS * 2;
            prev_cp = cpos;
            E->cps.push_back(std::move(cp));
        }
    }

    // Restore shared host-RAM DSA KV and indexer x_ik mirror once on CPU
    if (E->kv_in_ram) {
        const size_t kv_b = (size_t)pos * KVW * 2;
        for (int l = 0; l < NL; l++)
            if (is_dsa(l)) memcpy(E->h_kvw[l], dsa_kvw_ptr[l], kv_b);
    }
    if (E->idx_shard && ng > 0) {
        const size_t ik_b = (size_t)ng * IDIM * 2;
        for (int l = 0; l < NL; l++)
            if (is_dsa(l) && E->h_x_ik[l]) memcpy(E->h_x_ik[l], dsa_ik_ptr[l], ik_b);
    }

    // Restore per-rank GPU state concurrently across all N GPUs
    const int r0 = (pos - swa_keep) & (ARING - 1);
    const int n1 = std::min(swa_keep, ARING - r0);
    const int n2 = swa_keep - n1;
    E->pool.run([&](int rank) {
        RankState& c = E->R[rank];
        for (int l = 0; l < NL; l++) {
            RankLayer& W = c.L[l];
            if (is_dsa(l)) {
                if (!E->kv_in_ram) {
                    DCK(cudaMemcpyAsync(W.kvw, dsa_kvw_ptr[l], (size_t)pos * KVW * 2, cudaMemcpyHostToDevice, c.st));
                }
                if (E->plan.idx_owner[l] == rank) {
                    if (ng > 0)
                        DCK(cudaMemcpyAsync(W.x_ik, dsa_ik_ptr[l], (size_t)ng * IDIM * 2, cudaMemcpyHostToDevice, c.st));
                    DCK(cudaMemcpyAsync(W.x_tail, dsa_tail_ptr[l], (size_t)XTAIL_RING * IDIM * 2,
                                        cudaMemcpyHostToDevice, c.st));
                    if (has_snap && W.x_tail_snap) {
                        DCK(cudaMemcpyAsync(W.x_tail_snap, snap_tail_ptr[l], (size_t)XTAIL_RING * IDIM * 2,
                                            cudaMemcpyHostToDevice, c.st));
                    }
                }
            } else {
                const uint8_t* sp = swa_ptr[l];
                if (n1 > 0) {
                    const size_t b1 = (size_t)n1 * KVW * 2;
                    DCK(cudaMemcpyAsync(W.kvw + (size_t)r0 * KVW, sp, b1, cudaMemcpyHostToDevice, c.st));
                    sp += b1;
                }
                if (n2 > 0) {
                    const size_t b2 = (size_t)n2 * KVW * 2;
                    DCK(cudaMemcpyAsync(W.kvw, sp, b2, cudaMemcpyHostToDevice, c.st));
                }
            }
        }
        if (E->dfly_on && dfly_h_ptr) {
            DCK(cudaMemcpyAsync(c.dfly.target_h, dfly_h_ptr, (size_t)D * 4, cudaMemcpyHostToDevice, c.st));
        }
        if (E->dfly_on && hdr.has_ver_sel) {
            for (int i = 0; i < DFLY_NL; i++) {
                const int tl = DFLY_TARGETS[i];
                DCK(cudaMemcpyAsync(c.L[tl].x_ver_sel, ver_sel_ptr[i], (size_t)ITOPK * 4, cudaMemcpyHostToDevice, c.st));
            }
        }
        DCK(cudaStreamSynchronize(c.st));
    });

    E->snap_saved_pos = has_snap ? hdr.snap_pos : -1;
    E->dfly_have_h = (E->dfly_on && dfly_h_ptr != nullptr);
    E->dfly_src_row = 0;
    E->dfly_have_draft = false;
    E->lk_hold = 0;
    E->lk_pre_ready = false;
    return pos;
}

int seq_park(Engine* E, std::vector<uint8_t>& out) {
    if (seq_save(E, out) == 0) return 0;
    reset(E);
    const int id = ++E->next_park_id;
    E->parked_ids.insert(id);
    return id;
}

int seq_unpark(Engine* E, const std::vector<uint8_t>& in, int id) {
    if (id <= 0 || !E->parked_ids.erase(id)) return -1;
    return seq_load(E, in);
}

void seq_res_free(Engine* E, int id) {
    if (E && id > 0) E->parked_ids.erase(id);
}
size_t seq_res_host(Engine*, int) { return 0; }  // blob bytes already accounted by hy4_capi archive
bool seq_res_alive(Engine* E, int id) { return E && id > 0 && E->parked_ids.count(id) > 0; }
void seq_res_floor(Engine* E, double gib) { E->kv_floor_gib = gib; }
void seq_res_info(Engine*, int* nvram, double* vram_mb, double* host_mb, long cnt[5]) {
    if (nvram) *nvram = 0;
    if (vram_mb) *vram_mb = 0.0;
    if (host_mb) *host_mb = 0.0;
    if (cnt) memset(cnt, 0, 5 * sizeof(long));
}
void seq_res_hostinfo(Engine*, double* pinned_mb, double* cache_mb, long cnt[3]) {
    if (pinned_mb) *pinned_mb = 0.0;
    if (cache_mb) *cache_mb = 0.0;
    if (cnt) memset(cnt, 0, 3 * sizeof(long));
}
void seq_res_trim(Engine*) {}
int ctx_idle(Engine*) { return 0; }
void set_lz_seed(Engine*, bool) {}
bool lz_held_above(Engine*, bool) { return false; }
int engine_max_ctx(Engine* E) { return E->o.maxctx; }
bool engine_kv_in_ram(const Engine* E) { return E->kv_in_ram; }
long long engine_kv_pool_tokens(const Engine* E) { return std::max<long long>(E->o.maxctx, E->o.kv_ram_tokens); }

// Runtime option setters (kept ABI-compatible with hy4_main.cpp / hy4_capi.cpp)
std::string lane_prof(Engine*, bool) { return ""; }
void set_fuse(Engine*, int) {}
void set_lookup(Engine* E, int n) {
    if (!E) return;
    E->lk_min = std::max(0, n);
    E->lk_hold = 0;
    E->lk_pre_ready = false;
}
void set_dspark(Engine* E, int n, float tau) {
    if (n >= 0) E->o.dspark_n = n;
    if (tau >= 0.f) E->o.dspark_tau = tau;
}
void set_dump_step(Engine*, int) {}
void set_prefetch(Engine* E, int n) { E->o.prefetch = n; }
void set_prefetch_mr(Engine* E, int on) { E->o.prefetch_mr = on; }
void set_pf_early(Engine* E, int n) { E->o.pf_early = n; }
void set_nv_cap(Engine* E, float cap) { E->o.nv_cap = cap; }
void set_car(Engine* E, float margin) { if (E->o.car_margin != margin) { E->o.car_margin = margin; drop_dec_graphs(E); } }
void set_drop(Engine* E, float w) { if (E->o.drop_w != w) { E->o.drop_w = w; drop_dec_graphs(E); } }
void set_gg_fp32(Engine*, int) {}
void set_dyn_window(Engine* E, int w) { E->o.dyn_window = w; }
void set_small_prefill(Engine* E, int n) { E->o.small_prefill = n; }
void set_pprof(Engine*, int) {}
double instr_ms(Engine*) { return 0.0; }
void set_f32k(Engine*, int) {}
void set_q1(Engine*, int) {}
void set_runahead(Engine*, int) {}
void set_qrb(Engine*, int) {}

}  // namespace hy4
