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

// ---------------------------------------------------------------- CUDA VMM driver helper (zero -lcuda link dep)

struct Hy4VmmDrv {
    decltype(&cuDeviceGet) dev_get = nullptr;
    decltype(&cuDeviceGetAttribute) dev_attr = nullptr;
    decltype(&cuMemGetAllocationGranularity) gran = nullptr;
    decltype(&cuMemAddressReserve) reserve = nullptr;
    decltype(&cuMemAddressFree) vfree = nullptr;
    decltype(&cuMemCreate) create = nullptr;
    decltype(&cuMemRelease) release = nullptr;
    decltype(&cuMemMap) map = nullptr;
    decltype(&cuMemUnmap) unmap = nullptr;
    decltype(&cuMemSetAccess) access = nullptr;
    bool ok = false;
};

static Hy4VmmDrv& hy4_vmm_drv() {
    static Hy4VmmDrv d = [] {
        Hy4VmmDrv r;
        auto get = [](const char* n, void** f) {
            cudaDriverEntryPointQueryResult q{};
            if (cudaGetDriverEntryPointByVersion(n, f, 12000, cudaEnableDefault, &q) != cudaSuccess ||
                q != cudaDriverEntryPointSuccess) {
                (void)cudaGetLastError();
                *f = nullptr;
                return false;
            }
            return true;
        };
        r.ok = get("cuDeviceGet", (void**)&r.dev_get) &&
               get("cuDeviceGetAttribute", (void**)&r.dev_attr) &&
               get("cuMemGetAllocationGranularity", (void**)&r.gran) &&
               get("cuMemAddressReserve", (void**)&r.reserve) &&
               get("cuMemAddressFree", (void**)&r.vfree) &&
               get("cuMemCreate", (void**)&r.create) &&
               get("cuMemRelease", (void**)&r.release) &&
               get("cuMemMap", (void**)&r.map) &&
               get("cuMemUnmap", (void**)&r.unmap) &&
               get("cuMemSetAccess", (void**)&r.access);
        return r;
    }();
    return d;
}

static bool hy4_vmm_supported(int dev, size_t* out_gran = nullptr) {
    Hy4VmmDrv& d = hy4_vmm_drv();
    if (!d.ok) return false;
    CUdevice cd = 0;
    if (d.dev_get(&cd, dev) != CUDA_SUCCESS) return false;
    int supp = 0;
    if (d.dev_attr(&supp, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, cd) != CUDA_SUCCESS || !supp)
        return false;
    CUmemAllocationProp p = {};
    p.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    p.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    p.location.id = cd;
    size_t g = 0;
    if (d.gran(&g, &p, CU_MEM_ALLOC_GRANULARITY_MINIMUM) != CUDA_SUCCESS || g == 0) return false;
    if (out_gran) *out_gran = g;
    return true;
}

struct Hy4VRange {
    CUdeviceptr va = 0;
    size_t reserved = 0;
    size_t mapped = 0;
    size_t gran = 0;
    int dev = -1;
    int mtag = MT_OTHER;
    std::vector<CUmemGenericAllocationHandle> h;
    std::vector<size_t> hsz;
};

static inline size_t vmm_up(size_t b, size_t g) { return ((b + g - 1) / g) * g; }
static inline size_t vmm_dn(size_t b, size_t g) { return (b / g) * g; }

static bool vr_reserve(Hy4VRange& v, size_t bytes, int dev, int mtag, size_t gran) {
    Hy4VmmDrv& d = hy4_vmm_drv();
    if (!d.ok || gran == 0) return false;
    const size_t res = vmm_up(std::max<size_t>(bytes, gran), gran);
    CUdeviceptr va = 0;
    if (d.reserve(&va, res, gran, 0, 0) != CUDA_SUCCESS) {
        (void)cudaGetLastError();
        return false;
    }
    v.va = va;
    v.reserved = res;
    v.mapped = 0;
    v.gran = gran;
    v.dev = dev;
    v.mtag = mtag;
    v.h.clear();
    v.hsz.clear();
    return true;
}

static void vr_grow(Hy4VRange& v, size_t bytes, cudaStream_t zero_st = nullptr) {
    if (bytes == 0) return;
    Hy4VmmDrv& d = hy4_vmm_drv();
    DCHECK(d.ok && v.reserved > 0 && (bytes % v.gran) == 0,
           "vr_grow: bad args bytes=%zu gran=%zu res=%zu", bytes, v.gran, v.reserved);
    DCHECK(v.mapped + bytes <= v.reserved,
           "vr_grow: overflow mapped=%zu + bytes=%zu > reserved=%zu", v.mapped, bytes, v.reserved);
    CUdevice cd = 0;
    DCHECK(d.dev_get(&cd, v.dev) == CUDA_SUCCESS, "vr_grow: cuDeviceGet(%d)", v.dev);
    CUmemAllocationProp p = {};
    p.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    p.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    p.location.id = cd;
    CUmemGenericAllocationHandle hh = 0;
    CUresult cr = d.create(&hh, bytes, &p, 0);
    DCHECK(cr == CUDA_SUCCESS, "vr_grow: cuMemCreate(%zu B, dev=%d) failed (%d)", bytes, v.dev, (int)cr);
    const CUdeviceptr dst = v.va + v.mapped;
    cr = d.map(dst, bytes, 0, hh, 0);
    if (cr != CUDA_SUCCESS) {
        d.release(hh);
        DCHECK(false, "vr_grow: cuMemMap(%zu B, dev=%d) failed (%d)", bytes, v.dev, (int)cr);
    }
    CUmemAccessDesc a = {};
    a.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    a.location.id = cd;
    a.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    cr = d.access(dst, bytes, &a, 1);
    if (cr != CUDA_SUCCESS) {
        d.unmap(dst, bytes);
        d.release(hh);
        DCHECK(false, "vr_grow: cuMemSetAccess(%zu B, dev=%d) failed (%d)", bytes, v.dev, (int)cr);
    }
    v.h.push_back(hh);
    v.hsz.push_back(bytes);
    v.mapped += bytes;
    if (v.dev >= 0 && v.dev < HY4_MAX_GPUS)
        g_vram_bytes[v.dev][v.mtag].fetch_add((int64_t)bytes, std::memory_order_relaxed);
    if (zero_st) {
        DCK(cudaMemsetAsync((void*)(uintptr_t)dst, 0, bytes, zero_st));
    }
}

static bool vr_try_grow(Hy4VRange& v, size_t bytes, cudaStream_t zero_st = nullptr) {
    if (bytes == 0) return true;
    Hy4VmmDrv& d = hy4_vmm_drv();
    if (!d.ok || v.reserved == 0 || (bytes % v.gran) != 0 || v.mapped + bytes > v.reserved) return false;
    CUdevice cd = 0;
    if (d.dev_get(&cd, v.dev) != CUDA_SUCCESS) return false;
    CUmemAllocationProp p = {};
    p.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    p.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    p.location.id = cd;
    CUmemGenericAllocationHandle hh = 0;
    if (d.create(&hh, bytes, &p, 0) != CUDA_SUCCESS) {
        (void)cudaGetLastError();
        return false;
    }
    const CUdeviceptr dst = v.va + v.mapped;
    if (d.map(dst, bytes, 0, hh, 0) != CUDA_SUCCESS) {
        d.release(hh);
        (void)cudaGetLastError();
        return false;
    }
    CUmemAccessDesc a = {};
    a.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    a.location.id = cd;
    a.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    if (d.access(dst, bytes, &a, 1) != CUDA_SUCCESS) {
        d.unmap(dst, bytes);
        d.release(hh);
        (void)cudaGetLastError();
        return false;
    }
    v.h.push_back(hh);
    v.hsz.push_back(bytes);
    v.mapped += bytes;
    if (v.dev >= 0 && v.dev < HY4_MAX_GPUS)
        g_vram_bytes[v.dev][v.mtag].fetch_add((int64_t)bytes, std::memory_order_relaxed);
    if (zero_st) {
        DCK(cudaMemsetAsync((void*)(uintptr_t)dst, 0, bytes, zero_st));
    }
    return true;
}

static void vr_shrink_last(Hy4VRange& v) {
    DCHECK(!v.h.empty(), "vr_shrink_last: empty VRange");
    Hy4VmmDrv& d = hy4_vmm_drv();
    const size_t b = v.hsz.back();
    const CUdeviceptr addr = v.va + v.mapped - b;
    DCHECK(d.unmap(addr, b) == CUDA_SUCCESS, "vr_shrink_last: cuMemUnmap(%zu B, dev=%d)", b, v.dev);
    DCHECK(d.release(v.h.back()) == CUDA_SUCCESS, "vr_shrink_last: cuMemRelease(dev=%d)", v.dev);
    v.h.pop_back();
    v.hsz.pop_back();
    v.mapped -= b;
    if (v.dev >= 0 && v.dev < HY4_MAX_GPUS)
        g_vram_bytes[v.dev][v.mtag].fetch_sub((int64_t)b, std::memory_order_relaxed);
}

static void vr_destroy(Hy4VRange& v) {
    if (v.reserved == 0) return;
    Hy4VmmDrv& d = hy4_vmm_drv();
    while (!v.h.empty()) vr_shrink_last(v);
    if (v.va) {
        d.vfree(v.va, v.reserved);
        v.va = 0;
    }
    v.reserved = 0;
    v.mapped = 0;
    v.gran = 0;
    v.dev = -1;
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

