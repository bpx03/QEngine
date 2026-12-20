// DSV4 engine: loading helpers. Lines 1781-3282 of src/dsv4/dsv4.cu before the R5 split.
// Holds: dmalloc, uploads, host arenas, lazy ctx zones (lz_*), M23 convert, DSpark load, sparse lane, Engram mirror.
// A piece of engine.cu, included there inside namespace dsv4 after step_launch.cuh; not a standalone header.
// ---------------------------------------------------------------- loading

static std::string rd_file(const std::string& p) {
    std::ifstream f(p, std::ios::binary);
    if (!f) throw std::runtime_error("cannot read " + p);
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

// R9 VRAM audit: bytes allocated per card and category (g_mtag set by the loader)
static const char* MTAG[] = {"context/other", "workspaces (prefill + decode)", "compressed KV / index caches", "layer weights",
                             "attention shares", "window KV", "head", "DSpark drafter", "expert slots", "exchange rings",
                             "slot tables / small"};
constexpr int NMTAG = 11;
static int g_mtag = 0;
static double g_mb[MAXCARDS][NMTAG] = {};
static void* dmalloc(size_t b) {
    void* p = nullptr;
    DCK(cudaMalloc(&p, std::max<size_t>(b, 16)));
    int d = 0;
    cudaGetDevice(&d);
    if (d >= 0 && d < MAXCARDS) g_mb[d][g_mtag] += (double)std::max<size_t>(b, 16);
    return p;
}
static void dfree(void* p, size_t b) {   // R23 (review r22 L8): a dmalloc'd buffer back, with its accounting
    if (!p) return;
    DCK(cudaFree(p));
    int d = 0;
    cudaGetDevice(&d);
    if (d >= 0 && d < MAXCARDS) g_mb[d][g_mtag] -= (double)std::max<size_t>(b, 16);
}
// [dsv4-rel2-p1] window K/V layout: a ring of ARING rows per layer on the owner (row p & (ARING - 1), the peers' ring
// layout), a fixed prefill scratch of chunk + WIN rows per main layer (never borrowed from the pool) and a snapshot
// ring; DSV4_NOKVRING=1 = the old [maxctx] rows by absolute position
static const bool g_kring = getenv("DSV4_NOKVRING") == nullptr;
static double kv_bytes(const Options& o, bool main) {
    if (!g_kring) return (double)o.maxctx * HD * 2;
    return (double)(2 * 256 + (main ? o.chunk + 128 : 0)) * HD * 2;   // ring + snapshot ring (+ scratch)
}
static void kv_alloc(Engine* E, Layer& W, bool main);
// [dsv4-rel2-p1b] the indexer's score workspace tiled over the keys: S holds 64 query rows x 32 heads x IDX_TK keys
// (tiles of IDX_TK; a context whose sources hold <= IDX_TK rows runs one tile = the old calls); DSV4_NOIDXTILE=1 = S
// over all maxctx keys
static const bool g_idxtile = getenv("DSV4_NOIDXTILE") == nullptr;
constexpr int IDX_TK = 32768;
static int idx_tk(int maxctx) { return g_idxtile ? std::min(maxctx, IDX_TK) : maxctx; }
static size_t idx_ws(int maxctx) {
    return (size_t)64 * 32 * idx_tk(maxctx) * 4 + (size_t)64 * maxctx * 4 * 2 + (size_t)64 * 4096 * 6;
}
static float* up_f32(const TensorInfo& t) {   // BF16 / F32 tensor -> fp32 device
    size_t n = t.nbytes / (t.dtype == "BF16" ? 2 : 4);
    std::vector<float> h(n);
    if (t.dtype == "BF16") {
        const uint16_t* s = (const uint16_t*)t.data;
        for (size_t i = 0; i < n; i++) {
            uint32_t u = (uint32_t)s[i] << 16;
            memcpy(&h[i], &u, 4);
        }
    } else {
        DCHECK(t.dtype == "F32", "dtype %s", t.dtype.c_str());
        memcpy(h.data(), t.data, n * 4);
    }
    float* d = (float*)dmalloc(n * 4);
    DCK(cudaMemcpy(d, h.data(), n * 4, cudaMemcpyHostToDevice));
    return d;
}
static const bf16* up_bf16(const TensorInfo& t) {   // R10: BF16 tensor as is
    DCHECK(t.dtype == "BF16", "dtype %s (BF16 expected)", t.dtype.c_str());
    bf16* d = (bf16*)dmalloc(t.nbytes);
    DCK(cudaMemcpy(d, t.data, t.nbytes, cudaMemcpyHostToDevice));
    return d;
}
// release prep [dsv4-rel-q8]: a GGUF Q8_0 tensor (dtype "Q8_0": blocks of fp16 d + 32 int8, row-major [N][K]) rows
// [r0, r0 + nr) -> device int8 [nr][K] + fp16 scales [nr][K / 32] at w / sq + row offset (lossless split)
static void q8_split_rows(const TensorInfo& t, int r0, int nr, int8_t* dw, __half* ds) {
    const int K = (int)t.shape[1], nb = K / 32;
    DCHECK(t.dtype == "Q8_0" && K % 32 == 0 && t.nbytes == (size_t)t.shape[0] * nb * 34, "Q8_0 tensor layout");
    const size_t rc = 1024;   // rows per host chunk
    std::vector<int8_t> hw(rc * K);
    std::vector<uint16_t> hs(rc * nb);
    for (int c0 = 0; c0 < nr; c0 += (int)rc) {
        const int n = std::min<int>((int)rc, nr - c0);
        for (int r = 0; r < n; r++) {
            const uint8_t* src = (const uint8_t*)t.data + (size_t)(r0 + c0 + r) * nb * 34;
            for (int b = 0; b < nb; b++) {
                memcpy(&hs[(size_t)r * nb + b], src + (size_t)b * 34, 2);
                memcpy(&hw[(size_t)r * K + (size_t)b * 32], src + (size_t)b * 34 + 2, 32);
            }
        }
        DCK(cudaMemcpy(dw + (size_t)c0 * K, hw.data(), (size_t)n * K, cudaMemcpyHostToDevice));
        DCK(cudaMemcpy(ds + (size_t)c0 * nb, hs.data(), (size_t)n * nb * 2, cudaMemcpyHostToDevice));
    }
}
static F8 up_q8(const TensorInfo& t, int r0 = 0, int nr = -1) {
    F8 f;
    f.N = nr < 0 ? (int)t.shape[0] - r0 : nr;
    f.K = (int)t.shape[1];
    int8_t* dw = (int8_t*)dmalloc((size_t)f.N * f.K);
    __half* ds = (__half*)dmalloc((size_t)f.N * (f.K / 32) * 2);
    q8_split_rows(t, r0, f.N, dw, ds);
    f.w = (const uint8_t*)dw;
    f.sq = ds;
    return f;
}
static F8 up_f8(SafeTensors& st, const std::string& name) {
    if (st.get(name + ".weight").dtype == "Q8_0") return up_q8(st.get(name + ".weight"));
    const TensorInfo& w = st.get(name + ".weight");
    const TensorInfo& s = st.get(name + ".scale");
    F8 f;
    f.N = (int)w.shape[0];
    f.K = (int)w.shape[1];
    DCHECK(s.shape[0] * 32 == f.N && s.shape[1] * 32 == f.K, "%s scale shape", name.c_str());
    uint8_t* dw = (uint8_t*)dmalloc(w.nbytes);
    uint8_t* ds = (uint8_t*)dmalloc(s.nbytes);
    DCK(cudaMemcpy(dw, w.data, w.nbytes, cudaMemcpyHostToDevice));
    DCK(cudaMemcpy(ds, s.data, s.nbytes, cudaMemcpyHostToDevice));
    f.w = dw;
    f.s = ds;
    return f;
}

// R8: two FP8 weights with the same K stacked by rows ([a; b]) in one allocation: one GEMV launch for both (same values)
static F8 up_f8_cat(SafeTensors& st, const std::string& na, const std::string& nb) {
    if (st.get(na + ".weight").dtype == "Q8_0") {   // [dsv4-rel-q8]: the same stacking for Q8_0 rows
        const TensorInfo& qa = st.get(na + ".weight");
        const TensorInfo& qb = st.get(nb + ".weight");
        DCHECK(qb.dtype == "Q8_0" && qa.shape[1] == qb.shape[1], "%s / %s: Q8_0 shapes", na.c_str(), nb.c_str());
        F8 f;
        const int Na = (int)qa.shape[0], Nb = (int)qb.shape[0];
        f.N = Na + Nb;
        f.K = (int)qa.shape[1];
        int8_t* dw = (int8_t*)dmalloc((size_t)f.N * f.K);
        __half* ds = (__half*)dmalloc((size_t)f.N * (f.K / 32) * 2);
        q8_split_rows(qa, 0, Na, dw, ds);
        q8_split_rows(qb, 0, Nb, dw + (size_t)Na * f.K, ds + (size_t)Na * (f.K / 32));
        f.w = (const uint8_t*)dw;
        f.sq = ds;
        return f;
    }
    const TensorInfo& wa = st.get(na + ".weight");
    const TensorInfo& sa = st.get(na + ".scale");
    const TensorInfo& wb = st.get(nb + ".weight");
    const TensorInfo& sb = st.get(nb + ".scale");
    DCHECK(wa.shape[1] == wb.shape[1] && wa.shape[0] % 32 == 0, "%s / %s shapes", na.c_str(), nb.c_str());
    F8 f;
    f.N = (int)(wa.shape[0] + wb.shape[0]);
    f.K = (int)wa.shape[1];
    uint8_t* dw = (uint8_t*)dmalloc(wa.nbytes + wb.nbytes);
    uint8_t* ds = (uint8_t*)dmalloc(sa.nbytes + sb.nbytes);
    DCK(cudaMemcpy(dw, wa.data, wa.nbytes, cudaMemcpyHostToDevice));
    DCK(cudaMemcpy(dw + wa.nbytes, wb.data, wb.nbytes, cudaMemcpyHostToDevice));
    DCK(cudaMemcpy(ds, sa.data, sa.nbytes, cudaMemcpyHostToDevice));
    DCK(cudaMemcpy(ds + sa.nbytes, sb.data, sb.nbytes, cudaMemcpyHostToDevice));
    f.w = dw;
    f.s = ds;
    return f;
}

// rope tables as dsv4_model.rope_table: kind 0 = theta 10000 plain, kind 1 = 160000 + YaRN (x16 from 64K)
static void rope_tables(int maxpos, int kind, std::vector<float>& cs, std::vector<float>& sn) {
    const int dim = RD;
    double base = kind ? 160000.0 : 10000.0;
    float fr[32];
    for (int j = 0; j < 32; j++) fr[j] = 1.f / powf((float)base, (float)(2 * j) / (float)dim);
    if (kind) {
        const double orig = 65536, rfac = 16, bfast = 32, bslow = 1;
        auto corr = [&](double rot) { return dim * log(orig / (rot * 2 * M_PI)) / (2 * log(base)); };
        int low = std::max((int)floor(corr(bfast)), 0), high = std::min((int)ceil(corr(bslow)), dim - 1);
        for (int j = 0; j < 32; j++) {
            float ramp = std::min(std::max(((float)j - (float)low) / std::max((float)(high - low), 1e-3f), 0.f), 1.f);
            float smooth = 1.f - ramp;
            fr[j] = fr[j] / (float)rfac * (1.f - smooth) + fr[j] * smooth;
        }
    }
    cs.resize((size_t)maxpos * 32);
    sn.resize((size_t)maxpos * 32);
    for (int p = 0; p < maxpos; p++)
        for (int j = 0; j < 32; j++) {
            float a = (float)p * fr[j];
            cs[(size_t)p * 32 + j] = (float)cos((double)a);
            sn[(size_t)p * 32 + j] = (float)sin((double)a);
        }
}

static void read_into(const std::string& path, void* dst, size_t bytes) {
    int fd = open(path.c_str(), O_RDONLY);
    DCHECK(fd >= 0, "open %s", path.c_str());
    // parallel preads in 64 MB pieces
    const size_t piece = (size_t)64 << 20;
    std::atomic<size_t> next{0};
    auto rdr = [&] {
        while (true) {
            size_t off = next.fetch_add(piece);
            if (off >= bytes) return;
            size_t n = std::min(piece, bytes - off);
            size_t got = 0;
            while (got < n) {
                ssize_t r = pread(fd, (char*)dst + off + got, n - got, off + got);
                DCHECK(r > 0, "pread %s", path.c_str());
                got += r;
            }
        }
    };
    std::vector<std::thread> th;
    for (int i = 0; i < 8; i++) th.emplace_back(rdr);
    for (auto& t : th) t.join();
    close(fd);
}

// pinned host memory, else pageable (degrade under RAM pressure, review M4); aborts only if both fail
// [dsv4-rel-thp] (advisor 2c, coordinator 11-14): DSV4_THP=1: large host arenas (>= 64 MB) as 2 MB-aligned anonymous
// mappings with MADV_HUGEPAGE (transparent huge pages, madvise mode), touched, then registered with CUDA: the lane
// reads them through 2 MB TLB entries instead of 4 KB. Off by default until measured
static double mem_avail_gib();
static const bool g_thp = getenv("DSV4_THP") && atoi(getenv("DSV4_THP")) != 0;
static std::mutex g_thp_mu;
static std::map<void*, std::pair<void*, size_t>> g_thp_maps;   // aligned pointer -> (mapping, length)
// R24 [dsv4-r24-pin]: default for large arenas (DSV4_HOSTALLOC=1: cudaHostAlloc as before): an anonymous mapping on
// 4 KB pages (MADV_NOHUGEPAGE), faulted in by 16 threads, then cudaHostRegister: measured 34.6 GB/s touch + 25.8 GB/s
// register vs 3.2 GB/s for cudaHostAlloc (bench/results/dsv4/r24/lb.txt)
static const bool g_hreg = !getenv("DSV4_HOSTALLOC") || atoi(getenv("DSV4_HOSTALLOC")) == 0;
static uint8_t* host_alloc_thp(size_t b, bool huge = true) {
    const size_t H = 2u << 20, len = (b + H - 1) / H * H + H;
    void* m = mmap(nullptr, len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (m == MAP_FAILED) return nullptr;
    uint8_t* a = (uint8_t*)(((uintptr_t)m + H - 1) & ~(uintptr_t)(H - 1));
    madvise(a, (b + H - 1) / H * H, huge ? MADV_HUGEPAGE : MADV_NOHUGEPAGE);
    // review r24 M1: like the driver's cudaHostAlloc mappings, never in a core dump, never copied into a fork child
    madvise(m, len, MADV_DONTDUMP);
    madvise(m, len, MADV_DONTFORK);
    if (huge) for (size_t o = 0; o < b; o += 4096) a[o] = 0;   // fault in (huge pages where the kernel has them)
    else {   // R24: 16 threads, 64 MB pieces
        std::atomic<size_t> nx{0};
        std::vector<std::thread> th;
        for (int i = 0; i < 16; i++)
            th.emplace_back([&] {
                for (size_t o0; (o0 = nx.fetch_add(64u << 20)) < b;)
                    for (size_t o = o0; o < std::min(b, o0 + (64u << 20)); o += 4096) ((volatile uint8_t*)a)[o] = 0;
            });
        for (auto& x : th) x.join();
    }
    if (cudaHostRegister(a, b, cudaHostRegisterPortable) != cudaSuccess) {
        cudaGetLastError();
        munmap(m, len);
        return nullptr;
    }
    std::lock_guard<std::mutex> lk(g_thp_mu);
    g_thp_maps[a] = {m, len};
    return a;
}
static uint8_t* host_alloc(size_t b, int* n_pageable) {
    uint8_t* p = nullptr;
    // review rel3 M2: the touch faults anonymous pages (no failure path): only with room for them beyond the margin
    if ((g_thp || g_hreg) && b >= (64u << 20) && mem_avail_gib() * 1073741824.0 > (double)b + 12.0 * 1073741824.0 &&
        (p = host_alloc_thp(b, g_thp)))
        return p;
    if (cudaHostAlloc(&p, b, cudaHostAllocPortable) == cudaSuccess) return p;
    cudaGetLastError();
    p = (uint8_t*)malloc(b);
    DCHECK(p, "host RAM: cannot allocate %.2f GB for experts (pinned and pageable failed)", b / 1e9);
    (*n_pageable)++;
    return p;
}

#include "load_gguf_hooks.h"   // R16 [dsv4-gguf-iq]
#include "moe_decode_gguf.cuh"   // decode GEMV dispatch of the GGUF pool experts (gg_moe)

// review r13 L7: a swap home must be pinned (a D2H into pageable memory blocks the decode thread)
static bool is_pinned(const void* p) {
    cudaPointerAttributes a{};
    if (cudaPointerGetAttributes(&a, p) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    return a.type == cudaMemoryTypeHost;
}
static void host_free(void* p) {
    if (g_thp || g_hreg) {
        std::lock_guard<std::mutex> lk(g_thp_mu);
        auto it = g_thp_maps.find(p);
        if (it != g_thp_maps.end()) {
            cudaHostUnregister(p);
            munmap(it->second.first, it->second.second);
            g_thp_maps.erase(it);
            return;
        }
    }
    if (cudaFreeHost(p) != cudaSuccess) {   // pageable fallback of host_alloc
        cudaGetLastError();
        free(p);
    }
}
// /proc/meminfo MemAvailable and /proc/self/status (VmRSS, RssShmem, VmHWM), GiB
static double mem_avail_gib() {
    double v = -1;
    FILE* f = fopen("/proc/meminfo", "r");
    if (!f) return v;
    char k[64];
    long x;
    while (fscanf(f, "%63s %ld kB\n", k, &x) == 2)
        if (!strcmp(k, "MemAvailable:")) v = x / 1048576.0;
    fclose(f);
    return v;
}
static void log_mem(const char* when) {
    double rss = 0, shm = 0, hwm = 0, tot = 0;
    char line[256];
    if (FILE* f = fopen("/proc/self/status", "r")) {
        while (fgets(line, sizeof line, f)) {
            long x;
            if (sscanf(line, "VmRSS: %ld", &x) == 1) rss = x / 1048576.0;
            if (sscanf(line, "RssShmem: %ld", &x) == 1) shm = x / 1048576.0;
            if (sscanf(line, "VmHWM: %ld", &x) == 1) hwm = x / 1048576.0;
        }
        fclose(f);
    }
    if (FILE* f = fopen("/proc/meminfo", "r")) {
        while (fgets(line, sizeof line, f)) {
            long x;
            if (sscanf(line, "MemTotal: %ld", &x) == 1) tot = x / 1048576.0;
        }
        fclose(f);
    }
    logf_("memory %s: RSS %.2f GiB (shmem %.2f), peak RSS %.2f GiB, MemTotal %.2f GiB, MemAvailable %.2f GiB\n", when, rss,
          shm, hwm, tot, mem_avail_gib());
}
static XFmt pool_fmt(const Engine* E, int l);   // R16 pool helpers (defined beside set_slot)
static Card& pool_card(Engine* E, Card& c, int slot);
static uint8_t* pool_slot_ptr(Engine* E, Card& c, int l, int slot);
static uint8_t* pool_base(Engine* E, Card& k, int l);
static int pool_lidx(Engine* E, int l, int slot);
static void set_pslot(Engine* E, Layer& W, int e, int g);
static void tier_snapshot(Engine* E);   // [dsv4-rel-tierreset]
static void tail_readahead(Engine* E);  // [dsv4-rel-load128]
static double mem_avail_gib();
static int m23_threads();
static double m23_conv_bytes();
static void m23_convert_list(Engine* E, int l, const std::vector<std::pair<int, uint8_t*>>& todo);
// ---- [dsv4-ctx-lazy] lazy context reservation: CUDA VMM entry points, resolved from the driver at run time (no -lcuda)
struct LzDrv {
    decltype(&cuMemCreate) create = nullptr;
    decltype(&cuMemRelease) release = nullptr;
    decltype(&cuMemMap) map = nullptr;
    decltype(&cuMemUnmap) unmap = nullptr;
    decltype(&cuMemSetAccess) access = nullptr;
    decltype(&cuMemAddressReserve) reserve = nullptr;
    decltype(&cuMemAddressFree) vfree = nullptr;
    bool ok = false;
};
static LzDrv& lzd() {
    static LzDrv d = [] {
        LzDrv r;
        auto get = [](const char* n, void** f) {
            cudaDriverEntryPointQueryResult q;
            if (cudaGetDriverEntryPointByVersion(n, f, 12000, cudaEnableDefault, &q) != cudaSuccess || q != cudaDriverEntryPointSuccess) {
                (void)cudaGetLastError();
                *f = nullptr;
                return false;
            }
            return true;
        };
        r.ok = get("cuMemCreate", (void**)&r.create) && get("cuMemRelease", (void**)&r.release) && get("cuMemMap", (void**)&r.map) &&
               get("cuMemUnmap", (void**)&r.unmap) && get("cuMemSetAccess", (void**)&r.access) &&
               get("cuMemAddressReserve", (void**)&r.reserve) && get("cuMemAddressFree", (void**)&r.vfree);
        return r;
    }();
    return d;
}
constexpr size_t LZG = 2u << 20;   // the VMM granularity of these cards (one loan chunk)
static size_t lz_up(size_t b) { return (b + LZG - 1) / LZG * LZG; }
static size_t lz_dn(size_t b) { return b / LZG * LZG; }
// zero-filled new memory (as cudaMalloc's fresh pages): 1 the context buffers, 2 the pool (DSV4_LZ_ZERO, test knob)
static int lz_zero() {
    static const int v = getenv("DSV4_LZ_ZERO") ? atoi(getenv("DSV4_LZ_ZERO")) : 3;
    return v;
}
// the base context mapped at load (DSV4_CTX_BASE, default 32,768 positions)
static int lz_base_ctx() {
    static const int v = getenv("DSV4_CTX_BASE") ? std::max(4096, atoi(getenv("DSV4_CTX_BASE"))) : 32768;
    return v;
}
static bool lz_mk(const Card& c, size_t b, unsigned long long* h) {
    CUmemAllocationProp pr = {};
    pr.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    pr.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    pr.location.id = c.dev;
    CUmemGenericAllocationHandle hh = 0;
    if (lzd().create(&hh, b, &pr, 0) != CUDA_SUCCESS) return false;
    *h = (unsigned long long)hh;
    return true;
}
static bool lz_map(const Card& c, unsigned long long va, size_t b, unsigned long long h) {
    if (lzd().map((CUdeviceptr)va, b, 0, (CUmemGenericAllocationHandle)h, 0) != CUDA_SUCCESS) return false;
    if (lzd().access((CUdeviceptr)va, b, c.lz_acc.data(), c.lz_acc.size()) == CUDA_SUCCESS) return true;
    lzd().unmap((CUdeviceptr)va, b);   // (review kb L: no mapping left behind on a failed access)
    return false;
}
// a lazily mapped buffer: cap bytes of address space, base bytes mapped (own memory, VRAM audit tag g_mtag)
static void lz_buf_init(Card& c, Card::LzBuf& b, size_t cap, size_t base) {
    b.cap = lz_up(std::max<size_t>(cap, 1));
    b.base = b.mapped = std::min(b.cap, lz_up(std::max<size_t>(base, 1)));
    CUdeviceptr va = 0;
    DCHECK(lzd().reserve(&va, b.cap, LZG, 0, 0) == CUDA_SUCCESS, "card %d: VMM address reservation of %zu bytes failed (DSV4_NOCTXLAZY=1: static context reservation)", c.dev, b.cap);
    b.va = (unsigned long long)va;
    DCHECK(lz_mk(c, b.base, &b.hbase) && lz_map(c, b.va, b.base, b.hbase), "card %d: VMM mapping of %zu bytes failed (DSV4_NOCTXLAZY=1: static context reservation)", c.dev, b.base);
    if (lz_zero() & 1) DCK(cudaMemset((void*)(uintptr_t)b.va, 0, b.base));
    if (c.dev >= 0 && c.dev < MAXCARDS) g_mb[c.dev][g_mtag] += (double)b.base;
}
// the whole buffer mapped from own memory (a card without loan zones; at load)
static bool lz_buf_full(Card& c, Card::LzBuf& b) {
    while (b.mapped < b.cap) {
        unsigned long long h = 0;
        if (!lz_mk(c, LZG, &h)) return false;
        if (!lz_map(c, b.va + b.mapped, LZG, h)) {
            lzd().release((CUmemGenericAllocationHandle)h);
            return false;
        }
        b.fresh.push_back(h);
        b.ch.push_back(-(int)b.fresh.size());   // < 0: own handle fresh[-1 - x]
        b.mapped += LZG;
        if (c.dev >= 0 && c.dev < MAXCARDS) g_mb[c.dev][2] += (double)LZG;
    }
    b.base = b.mapped;   // review rel7 M2: part of the base (never given back); ch / fresh keep the handles
    return true;
}
// [dsv4-rel8-ctxcap] (rel7 review L6) card c has no loan zones and cannot map its context buffers for the full maxctx
// (not enough VRAM): instead of aborting the load (rule: if the model loads, it runs), the partial mapping is undone,
// the context is capped to the positions whose buffers fit in 3/4 of the card's free VRAM above `keep` (the rest stays
// for the expert pool; at least the base context, always mapped), the K/V page counts and every card's buffer caps
// follow, and this card maps that in full. maxctx itself drops at the end of create() (ctx_cap); a warning says so.
// base: the buffers' bases before the failed full mapping
static void lz_cap_ctx(Engine* E, Card& c, const size_t base[12], size_t keep) {
    for (int j = 0; j < 12; j++) {   // undo: everything above the old base (all of it own fresh handles at load)
        Card::LzBuf& b = c.lzb[j];
        while (b.mapped > base[j] && !b.ch.empty()) {
            const int x = b.ch.back();
            b.ch.pop_back();
            b.mapped -= LZG;
            DCHECK(lzd().unmap(b.va + b.mapped, LZG) == CUDA_SUCCESS, "card %d: context cap: unmap failed", c.dev);
            if (x < 0) lzd().release((CUmemGenericAllocationHandle)b.fresh[-1 - x]);
            if (c.dev >= 0 && c.dev < MAXCARDS) g_mb[c.dev][2] -= (double)LZG;
        }
        b.ch.clear();
        b.fresh.clear();
        b.base = b.mapped;
    }
    size_t fr = 0, to = 0;
    DCK(cudaMemGetInfo(&fr, &to));
    const size_t room = fr > keep ? (fr - keep) / 4 * 3 : 0;
    const size_t pk = (size_t)KVPG * HD * 2, pi = (size_t)KVPG * IDIM * 2;
    auto pages = [&](int si, int m) { return ((si == 3 ? m : m / 2 + 1) + KVPG - 1) / KVPG + (E->kvP[si] - E->kvcap[si]); };
    auto caps = [&](int m, size_t cap[12]) {
        for (int si = 0; si < 4; si++) cap[si] = lz_up((size_t)pages(si, m) * pk), cap[4 + si] = lz_up((size_t)pages(si, m) * pi);
        for (int t = 8; t < 12; t++) cap[t] = lz_up((size_t)m * 32 * 4);
    };
    auto cost = [&](int m) {
        size_t cap[12], t = 0;
        caps(m, cap);
        for (int j = 0; j < 12; j++) t += cap[j] > c.lzb[j].base ? std::min(cap[j], c.lzb[j].cap) - std::min(c.lzb[j].base, cap[j]) : 0;
        return t;
    };
    const int m0 = E->ctx_cap ? E->ctx_cap : E->o.maxctx;
    int m = m0 / 4096 * 4096;
    while (m > E->ropeB && cost(m) > room) m -= 4096;
    if (m <= E->ropeB) m = E->ropeB;
    for (int tr = 0; tr < 2; tr++) {
        size_t cap[12];
        caps(m, cap);
        for (int si = 0; si < 4; si++) {
            const int extra = E->kvP[si] - E->kvcap[si];
            E->kvcap[si] = ((si == 3 ? m : m / 2 + 1) + KVPG - 1) / KVPG;
            E->kvP[si] = std::max(E->kvB[si], E->kvcap[si] + extra);
            E->kvown[si].assign(E->kvP[si], 0);
            E->kvM[si] = std::min(E->kvM[si], E->kvP[si]);
        }
        E->ropeM = std::min(E->ropeM, m);
        for (auto& cc : E->cards) {   // every card's growth stops at the capped window
            size_t over = 0;
            for (int j = 0; j < 12; j++) {
                over += cc.lzb[j].mapped > cap[j] ? cc.lzb[j].mapped - cap[j] : 0;
                cc.lzb[j].cap = std::max(cc.lzb[j].base, std::min(cc.lzb[j].cap, cap[j]));
            }
            if (tr == 0 && &cc != &c && over)   // review rel8 L4: a card mapped in full before the cap keeps it (its pool is sized)
                logf_("card %d: %.0f MB of context buffers stay mapped above the capped context (mapped in full before the cap)\n",
                      cc.dev, over / 1e6);
        }
        E->ctx_cap = m;
        bool ok = true;
        for (auto& b : c.lzb) ok = ok && lz_buf_full(c, b);
        if (ok) break;
        DCHECK(tr == 0 && m > E->ropeB, "card %d: no VRAM even for the base context buffers (%d positions)", c.dev, E->ropeB);
        size_t b2[12];
        for (int j = 0; j < 12; j++) b2[j] = base[j];
        for (int j = 0; j < 12; j++) {   // undo again; the base context only
            Card::LzBuf& b = c.lzb[j];
            while (b.mapped > b2[j] && !b.ch.empty()) {
                const int x = b.ch.back();
                b.ch.pop_back();
                b.mapped -= LZG;
                DCHECK(lzd().unmap(b.va + b.mapped, LZG) == CUDA_SUCCESS, "card %d: context cap: unmap failed", c.dev);
                if (x < 0) lzd().release((CUmemGenericAllocationHandle)b.fresh[-1 - x]);
                if (c.dev >= 0 && c.dev < MAXCARDS) g_mb[c.dev][2] -= (double)LZG;
            }
            b.ch.clear();
            b.fresh.clear();
            b.base = b.mapped;
        }
        m = E->ropeB;
    }
    logf_("WARNING card %d: no VRAM to map the context buffers for %d positions (no loan zones): the context is capped to %d "
          "positions (%.1f GB free; a smaller --max-ctx or more free VRAM gives the requested one)\n", c.dev, m0, m, fr / 1e9);
}
// review rel7 M2: the pages / positions every card maps for good (bases) and now
static void lz_sync_base(Engine* E) {
    for (int si = 0; si < 4; si++) {
        size_t b = SIZE_MAX, m = SIZE_MAX;
        for (auto& c : E->cards) {
            b = std::min({b, c.lzb[si].base / ((size_t)KVPG * HD * 2), c.lzb[4 + si].base / ((size_t)KVPG * IDIM * 2)});
            m = std::min({m, c.lzb[si].mapped / ((size_t)KVPG * HD * 2), c.lzb[4 + si].mapped / ((size_t)KVPG * IDIM * 2)});
        }
        E->kvB[si] = (int)std::min<size_t>(E->kvP[si], b);
        E->kvM[si] = (int)std::min<size_t>(E->kvP[si], m);
    }
    size_t b = SIZE_MAX, m = SIZE_MAX;
    for (auto& c : E->cards)
        for (int t = 8; t < 12; t++) b = std::min(b, c.lzb[t].base / (32 * 4)), m = std::min(m, c.lzb[t].mapped / (32 * 4));
    E->ropeB = (int)std::min<size_t>(E->o.maxctx, b);
    E->ropeM = (int)std::min<size_t>(E->o.maxctx, m);
}
// the loan zones of card c for a pool of off bytes with its layer layout (ploff / pnl): layers whose region ends below
// the prefill borrow tail, the last nmax slots each, nmax so that the zones hold every buffer's growth (lz_nmax)
static bool lz_zones(Engine* E, Card& c, size_t off) {
    size_t lmax = 0;
    for (auto& b : c.lzb) lmax += b.cap - b.mapped;
    for (int l = 0; l < NL; l++) c.lz_nmax[l] = c.lz_n[l] = 0;
    if (!lmax) return true;
    const size_t tail = E->gborrow ? E->borrow_bytes + 256 + LZG : 0;
    std::vector<int> el;
    for (int l = 0; l < NL; l++) {
        const size_t xb = expert_bytes(pool_fmt(E, l));
        if (c.pnl[l] >= 8 && c.ploff[l] + (size_t)c.pnl[l] * xb + tail <= off) el.push_back(l);
    }
    if (el.empty()) return false;
    for (int extra = 2; extra <= 64; extra++) {
        size_t capz = 0;
        bool more = false;
        for (int l : el) {
            const size_t xb = expert_bytes(pool_fmt(E, l));
            const int n = std::min(c.pnl[l] / 2, (int)((lmax / el.size() + xb - 1) / xb) + extra);
            more |= n < c.pnl[l] / 2;
            const size_t end = c.ploff[l] + (size_t)c.pnl[l] * xb, lo = lz_up(c.ploff[l] + (size_t)(c.pnl[l] - n) * xb), hi = lz_dn(end);
            capz += hi > lo ? hi - lo : 0;
            c.lz_nmax[l] = hi > lo ? n : 0;
        }
        if (capz >= lmax + lmax / 8) return true;   // (1/8 spare: the boundary chunks of partly lent slots)
        if (!more) break;
    }
    for (int l = 0; l < NL; l++) c.lz_nmax[l] = 0;
    return false;
}
// [dsv4-vram-headroom] no lazy context (no peer access between every pair of cards): the split pool still becomes a VMM
// range with zones (the same layout and addresses as the cudaMalloc it replaces), the top VG_ZONE slots of each layer
// region whose end lies below the prefill borrow tail, so vram_guard can evict them (the coldest seeds) and give their
// chunks back when another process took the card's VRAM. No loans (E->lz stays false). DSV4_NOVGPOOL=1: cudaMalloc
constexpr int VG_ZONE = 3;
static bool vg_zones(Engine* E, Card& c, size_t off) {
    static const bool novg = getenv("DSV4_NOVGPOOL") != nullptr;   // the plain cudaMalloc pool (no give-back)
    for (int l = 0; l < NL; l++) c.lz_nmax[l] = c.lz_n[l] = 0;
    if (novg || E->lz || !E->psplit || !E->vg_nopeer || !lzd().ok) return false;   // (with peer access the peers read the pool: zones need their access too)
    const size_t tail = E->gborrow ? E->borrow_bytes + 256 + LZG : 0;
    bool any = false;
    for (int l = 0; l < NL; l++) {
        const size_t xb = expert_bytes(pool_fmt(E, l));
        if (c.pnl[l] < 8 || c.ploff[l] + (size_t)c.pnl[l] * xb + tail > off) continue;
        const int n = VG_ZONE;
        const size_t lo = lz_up(c.ploff[l] + (size_t)(c.pnl[l] - n) * xb), hi = lz_dn(c.ploff[l] + (size_t)c.pnl[l] * xb);
        c.lz_nmax[l] = hi > lo ? n : 0;
        any |= hi > lo;
    }
    if (any && c.lz_acc.empty()) {   // (no lazy context: only this card maps the range)
        CUmemAccessDesc a = {};
        a.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        a.location.id = c.dev;
        a.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        c.lz_acc.push_back(a);
    }
    return any;
}
// the split pool of card c (off bytes) as one VMM range: one handle per stretch between the loan zones, a 2 MB handle
// per zone chunk (lent to the context buffers on demand)
// [kb-dsv4-load] false (everything undone) when the VRAM is not there any more: another process took it between the
// sizing (cudaMemGetInfo) and these mappings; the caller sizes the pool again (morning list 39: degrade, never abort).
// DSV4_TEST_POOLFAIL=n: the first n pool mappings fail (test)
static bool lz_pool_alloc(Engine* E, Card& c, size_t off) {
    (void)E;
    const size_t tot = lz_up(std::max<size_t>(off, 1));
    CUdeviceptr va = 0;
    if (lzd().reserve(&va, tot, LZG, 0, 0) != CUDA_SUCCESS) return false;
    c.lzc.clear();
    std::vector<std::pair<size_t, size_t>> done;   // mapped (offset, bytes), for the undo
    static std::atomic<int> test_fail{getenv("DSV4_TEST_POOLFAIL") ? atoi(getenv("DSV4_TEST_POOLFAIL")) : 0};
    bool ok = test_fail.fetch_sub(1) <= 0;
    auto big = [&](size_t a, size_t b) {
        if (!ok || b <= a) return;
        unsigned long long h = 0;
        if (!lz_mk(c, b - a, &h)) { ok = false; return; }
        if (lzd().map(va + a, b - a, 0, (CUmemGenericAllocationHandle)h, 0) != CUDA_SUCCESS) ok = false;
        else done.push_back({a, b - a});
        lzd().release((CUmemGenericAllocationHandle)h);   // the mapping keeps it
    };
    size_t cur = 0;
    for (int l = 0; l < NL && ok; l++) {
        c.lz_c0[l] = c.lz_c1[l] = (int)c.lzc.size();
        if (!c.lz_nmax[l]) continue;
        const size_t xb = expert_bytes(pool_fmt(E, l));
        const size_t lo = lz_up(c.ploff[l] + (size_t)(c.pnl[l] - c.lz_nmax[l]) * xb), hi = lz_dn(c.ploff[l] + (size_t)c.pnl[l] * xb);
        big(cur, lo);
        for (size_t o = hi; o > lo && ok; o -= LZG) {
            unsigned long long h = 0;
            if (!lz_mk(c, LZG, &h)) { ok = false; break; }
            if (lzd().map(va + o - LZG, LZG, 0, (CUmemGenericAllocationHandle)h, 0) != CUDA_SUCCESS) {
                lzd().release((CUmemGenericAllocationHandle)h);
                ok = false;
                break;
            }
            done.push_back({o - LZG, LZG});
            c.lzc.push_back({o - LZG, h, -1});
        }
        c.lz_c1[l] = (int)c.lzc.size();
        cur = hi;
    }
    big(cur, tot);
    if (ok && lzd().access(va, tot, c.lz_acc.data(), c.lz_acc.size()) != CUDA_SUCCESS) ok = false;
    if (!ok) {
        for (auto& [o, b] : done) lzd().unmap(va + o, b);
        for (auto& ch : c.lzc) lzd().release((CUmemGenericAllocationHandle)ch.h);
        c.lzc.clear();
        lzd().vfree(va, tot);
        cudaGetLastError();
        return false;
    }
    c.dpool = (uint8_t*)(uintptr_t)va;
    c.lz_vmm = true;
    if (lz_zero() & 2) DCK(cudaMemset(c.dpool, 0, tot));
    if (c.dev >= 0 && c.dev < MAXCARDS) g_mb[c.dev][g_mtag] += (double)off;
    return true;
}
// the pool memory back (the pool is sized again, review r19 M1; nothing lent at load)
static void pool_free(Card& c) {
    if (!c.dpool) return;
    if (!c.lz_vmm) {
        DCK(cudaFree(c.dpool));
    } else {
        DCK(cudaDeviceSynchronize());
        const CUdeviceptr va = (CUdeviceptr)(uintptr_t)c.dpool;
        // every stretch and chunk is its own mapping: unmap them in address order
        std::vector<std::pair<size_t, size_t>> m;   // (offset, bytes) of the chunk mappings
        for (auto& ch : c.lzc) m.push_back({ch.off, LZG});
        std::sort(m.begin(), m.end());
        const size_t tot = lz_up(std::max<size_t>(c.dpool_bytes, 1));
        size_t cur = 0;
        for (auto& [o, b] : m) {
            if (o > cur) lzd().unmap(va + cur, o - cur);
            lzd().unmap(va + o, b);
            cur = o + b;
        }
        if (tot > cur) lzd().unmap(va + cur, tot - cur);
        for (auto& ch : c.lzc) lzd().release((CUmemGenericAllocationHandle)ch.h);
        c.lzc.clear();
        lzd().vfree(va, tot);
        c.lz_vmm = false;
    }
    c.dpool = nullptr;
}
static void lz_shrink(Engine* E, bool force, bool restore = true);   // [dsv4-ctx-lazy] (with the K/V pool helpers)
static size_t lz_restore(Engine* E);   // [dsv4-rel8-giveback]
static size_t lz_seed_fill(Engine* E, const std::vector<std::pair<int, int>>& freed);
// [dsv4-ctx-lazy] pool slot g lies in a loan zone (the last lz_nmax slots of its layer's region on its card)
static bool in_lzone(const Engine* E, int g) {
    if (!E->lz || g < 0) return false;
    const Card& k = E->cards[gs_card(g)];
    const int idx = gs_idx(g);
    for (int l = 0; l < NL; l++)
        if (idx >= k.ps0[l] && idx < k.ps0[l] + k.pnl[l]) return k.lz_nmax[l] > 0 && idx - k.ps0[l] >= k.pnl[l] - k.lz_nmax[l];
    return false;
}
// review r19 H1: global pool slot g of a split M23 / GGUF pool lies in its card's largest borrowable region (the tail
// [dpool_bytes - borrow_bytes - 256, dpool_bytes) a chunk-sized prefill carves): its expert must keep an exact host
// copy (evicted / restored by gborrow_ws), so the seeding and the memory guard never make it static (as in_tail).
// [dsv4-ctx-lazy]: the loan zones count as such a region too (their slots may be lent to the context)
static bool in_gtail(const Engine* E, int g) {
    if (in_lzone(E, g)) return true;
    if (!E->gborrow || g < 0) return false;
    const Card& k = E->cards[gs_card(g)];
    const size_t need = E->borrow_bytes + 256;
    if (k.dpool_bytes <= need) return true;
    const int idx = gs_idx(g);
    for (int l = NL - 1; l >= 0; l--)
        if (idx >= k.ps0[l] && idx < k.ps0[l] + k.pnl[l])
            return k.ploff[l] + (size_t)(idx - k.ps0[l] + 1) * expert_bytes(pool_fmt(E, l)) > k.dpool_bytes - need;
    return false;
}
#include "tier_link_engine.h"   // [d14-200-i1-link] (opt-in DSV4_LINKLANE)
static void read_runs(const std::string& path, void* dst, const std::vector<std::pair<size_t, size_t>>& runs) {
    int fd = open(path.c_str(), O_RDONLY);
    DCHECK(fd >= 0, "open %s", path.c_str());
    std::vector<size_t> doff(runs.size());
    size_t acc = 0;
    for (size_t i = 0; i < runs.size(); i++) {
        doff[i] = acc;
        acc += runs[i].second;
    }
    std::atomic<size_t> next{0};
    auto rdr = [&] {
        while (true) {
            size_t i = next.fetch_add(1);
            if (i >= runs.size()) return;
            size_t got = 0, n = runs[i].second;
            while (got < n) {
                ssize_t r = pread(fd, (char*)dst + doff[i] + got, n - got, runs[i].first + got);
                DCHECK(r > 0, "pread %s", path.c_str());
                got += r;
            }
        }
    };
    std::vector<std::thread> th;
    for (int i = 0; i < 8; i++) th.emplace_back(rdr);
    for (auto& t : th) t.join();
    close(fd);
}

// R16: host copies of layer l's experts (ascending id, the ones the load reads: a host format, not resident, not a
// checkpoint copy) converted from the checkpoint's FP4 into M23 (format_m23.h = dsv4_pack.py's rule), into ar back to
// back. pread per tensor (no mmap faults) and POSIX_FADV_DONTNEED after it, so the 289 GB pass leaves no page cache.
static int m23_threads() { return std::max(4, std::min(32, (int)std::thread::hardware_concurrency() - 2)); }
// review r16 L6: the converter threads' read buffers (one FP4 expert each), counted in the host RAM plan
static double m23_conv_bytes() { return (double)m23_threads() * expert_bytes(XF_FP4); }
static void m23_convert_list(Engine* E, int l, const std::vector<std::pair<int, uint8_t*>>& todo) {
    for (auto& t : todo)
        DCHECK(E->L[l].hfmt[t.first] == XF_M23, "layer %d expert %d: format %d in an M23 pack", l, t.first, (int)E->L[l].hfmt[t.first]);
    std::atomic<size_t> next{0};
    auto wk = [&] {
        std::map<std::string, int> fds;
        std::vector<uint8_t> buf[6];
        while (true) {
            const size_t i = next.fetch_add(1);
            if (i >= todo.size()) break;
            const int e = todo[i].first;
            const std::string px = "layers." + std::to_string(l) + ".ffn.experts." + std::to_string(e) + ".";
            const uint8_t* w[3];
            const uint8_t* sc[3];
            int k = 0;
            for (const char* wn : {"w1", "w3", "w2"})
                for (const char* kn : {".weight", ".scale"}) {
                    const TensorInfo& t = E->stf.get(px + wn + kn);
                    {   // review r16 L7: the shapes the conversion assumes (w1 / w3 [2304][5120], w2 [5120][2304])
                        const size_t N = wn[1] == '2' ? D : INTER, K = wn[1] == '2' ? INTER : D;
                        const size_t want = kn[1] == 'w' ? N * K / 2 : N * K / 32;
                        DCHECK(t.nbytes == want, "m23: %s%s%s has %zu bytes, %zu expected", px.c_str(), wn, kn, t.nbytes, want);
                    }
                    size_t foff = 0;
                    const std::string path = E->stf.file_of(t.data, &foff);
                    DCHECK(!path.empty(), "m23: no file for %s%s%s", px.c_str(), wn, kn);
                    auto it = fds.find(path);
                    if (it == fds.end()) {
                        const int fd = open(path.c_str(), O_RDONLY);
                        DCHECK(fd >= 0, "open %s", path.c_str());
                        it = fds.emplace(path, fd).first;
                    }
                    buf[k].resize(t.nbytes);
                    size_t got = 0;
                    while (got < t.nbytes) {
                        const ssize_t r = pread(it->second, buf[k].data() + got, t.nbytes - got, (off_t)(foff + got));
                        if (r < 0 && errno == EINTR) continue;   // review r16 L6
                        DCHECK(r > 0, "pread %s", path.c_str());
                        got += (size_t)r;
                    }
                    posix_fadvise(it->second, (off_t)foff, (off_t)t.nbytes, POSIX_FADV_DONTNEED);
                    (kn[1] == 'w' ? w : sc)[k / 2] = buf[k].data();
                    k++;
                }
            m23_expert(w, sc, E->cb[0], E->cb[1], todo[i].second);
        }
        for (auto& f : fds) close(f.second);
    };
    std::vector<std::thread> th;
    const int nt = std::min<int>(m23_threads(), (int)todo.size());
    for (int i = 0; i < nt; i++) th.emplace_back(wk);
    for (auto& t : th) t.join();
}

static void load_hash(Engine* E) {
    // tools/dsv4/dsv4_pack.py hash: int32 V tmap | int64 pad | primes [2][3][8] | mult [2][4] | offs [2][24]
    std::string b = rd_file(E->o.packed + "/engram_hash.bin");
    size_t need = (size_t)V * 4 + 8 + (48 + 8 + 48) * 8;
    DCHECK(b.size() == need, "engram_hash.bin size %zu != %zu", b.size(), need);
    const char* p = b.data();
    E->hash.tmap.resize(V);
    memcpy(E->hash.tmap.data(), p, (size_t)V * 4);
    p += (size_t)V * 4;
    memcpy(&E->hash.pad, p, 8);
    p += 8;
    memcpy(E->hash.primes, p, 48 * 8);
    p += 48 * 8;
    memcpy(E->hash.mult, p, 8 * 8);
    p += 8 * 8;
    memcpy(E->hash.offs, p, 48 * 8);
}
// rows [24] of engram layer li for the token at index i of toks (the last n-1 tokens before it as history)
static void eg_hash(const Engine* E, const std::vector<int>& toks, int i, int li, int64_t* out) {
    const HashTabs& H = E->hash;
    int64_t tk[4];
    for (int sh = 0; sh < 4; sh++) tk[sh] = i - sh >= 0 ? (int64_t)H.tmap[toks[i - sh]] : H.pad;
    int64_t roll = tk[0] * H.mult[li][0];
    for (int k = 1; k < 4; k++) {
        roll ^= tk[k] * H.mult[li][k];
        for (int h = 0; h < 8; h++) out[(k - 1) * 8 + h] = roll % H.primes[li][k - 1][h] + H.offs[li][(k - 1) * 8 + h];
    }
}

// DSpark draft head on the last card: 3 window-only stages (mtp.0..2) with all 128 experts each in VRAM (FP4
// checkpoint bytes), main_proj + main_norm (stage 0), final norm, Markov head and confidence head (stage 2)
static constexpr int DS_NE = 128, DS_NOISE = 128799, DS_T0 = 37;
static double host_budget(const Options& o) {   // pinned host bytes for experts (review r4 M5)
    if (o.host_budget_gib > 0) return o.host_budget_gib * 1073741824.0;
    long pages = sysconf(_SC_PHYS_PAGES), psz = sysconf(_SC_PAGE_SIZE);
    double b = (double)pages * psz - 26.0 * 1073741824.0;   // 24 GiB OS headroom + ~2 GiB buffers
    FILE* f = fopen("/proc/meminfo", "r");   // and what is free now - 16 GiB: the rest of the process (CUDA contexts, staging, embed copy, hash tables) took ~6 GiB beyond the expert plan (R6g: 4.2 GiB left at a 10 GiB margin); OOM kill at load, R6d
    if (f) {
        char k[64];
        long v;
        while (fscanf(f, "%63s %ld kB\n", k, &v) == 2)
            if (!strcmp(k, "MemAvailable:")) b = std::min(b, v * 1024.0 - 16.0 * 1073741824.0);
        fclose(f);
    }
    return b;
}
static double dspark_bytes(const Options& o) {
    struct stat sb;
    const bool cb3 = o.dspark_cb3 && stat((o.packed + "/draft_cb3.bin").c_str(), &sb) == 0 &&
                     (size_t)sb.st_size == 3 * DS_NE * expert_bytes(XF_CB3);   // R8: as load_dspark decides
    return 3 * (190e6 + kv_bytes(o, false) + DS_NE * (double)expert_bytes(cb3 ? XF_CB3 : XF_FP4)) + 80e6 + 2 * 66.2e6 +
           (double)WIN * 3 * D * 4 + 30e6;
}
// R22 [dsv4-r22-dmoe8]: the drafter's cb3 MoE in int8 (repacked experts, prmt codebook, dp4a); DSV4_NODMOE8=1 = the
// R19 fp32 kernel (decided at load: the expert layout differs)
static const bool g_dmoe8 = getenv("DSV4_NODMOE8") == nullptr;
// R22 [dsv4-r22-di8]: the drafter's attention / shared-expert FP8 linears as int8 + dp4a; DSV4_NODI8=1 = FP8 (at load)
static const bool g_di8 = getenv("DSV4_NODI8") == nullptr;
// R22 [dsv4-r22-mk8]: Markov bias + argmax fused, int8 head; DSV4_NOMK8=1 = the R8 kernels (at load)
static const bool g_mk8 = getenv("DSV4_NOMK8") == nullptr;
static void load_dspark(Engine* E) {
    SafeTensors& st = E->stf;
    Card& c = E->cards.back();
    DCK(cudaSetDevice(c.dev));
    const size_t XB = expert_bytes(XF_FP4);
    // R23 (review r22 L8): one accounted load-time scratch (the cb3 repack, the Markov head conversion in chunks)
    uint8_t* scr = nullptr;
    size_t scrb = 0;
    auto scratch = [&](size_t b) {
        if (b > scrb) { dfree(scr, scrb); scr = (uint8_t*)dmalloc(b); scrb = b; }
        return scr;
    };
    for (int i = 0; i < 3; i++) {
        Layer& W = E->M[i];
        W.card = (int)E->cards.size() - 1;
        W.ratio = 0;
        W.lid = NL + i;
        W.dspark = true;
        std::string p = "mtp." + std::to_string(i) + ".";
        std::string a = p + "attn.";
        W.wq_a = up_f8(st, a + "wq_a");
        W.wq_b = up_f8(st, a + "wq_b");
        W.wkv = up_f8(st, a + "wkv");
        W.wo_a = up_f8(st, a + "wo_a");
        W.wo_b = up_f8(st, a + "wo_b");
        W.q_norm = up_f32(st.get(a + "q_norm.weight"));
        W.kv_norm = up_f32(st.get(a + "kv_norm.weight"));
        W.sink = up_f32(st.get(a + "attn_sink"));
        W.attn_norm = up_f32(st.get(p + "attn_norm.weight"));
        W.ffn_norm = up_f32(st.get(p + "ffn_norm.weight"));
        const char* hk[2] = {"attn", "ffn"};
        for (int j = 0; j < 2; j++) {
            W.hc_fn[j] = up_f32(st.get(p + "hc_" + hk[j] + "_fn"));
            W.hc_scale[j] = up_f32(st.get(p + "hc_" + hk[j] + "_scale"));
            W.hc_base[j] = up_f32(st.get(p + "hc_" + hk[j] + "_base"));
        }
        std::string f = p + "ffn.";
        W.gate_w = up_bf16(st.get(f + "gate.weight"));
        W.gate_b = up_f32(st.get(f + "gate.bias"));
        W.sh_w1 = up_f8_cat(st, f + "shared_experts.w1", f + "shared_experts.w3");   // R8: [w1; w3] one GEMV
        W.sh_w2 = up_f8(st, f + "shared_experts.w2");
        if (g_di8 && !W.wq_a.sq) {   // R22 [dsv4-r22-di8]: the drafter's own FP8 linears as int8 (in place; scales per row and 128); a GGUF drafter's are Q8_0 already
            for (F8* t : {&W.wq_a, &W.wq_b, &W.wkv, &W.wo_a, &W.wo_b, &W.sh_w1, &W.sh_w2}) {
                DCHECK(t->K % 128 == 0 && !t->si, "drafter int8: K %d", t->K);
                float* si = (float*)dmalloc((size_t)t->N * (t->K / 128) * 4);
                k_f8_to_i8<<<cdiv((size_t)t->N * (t->K / 128) * 32, 256), 256>>>((uint8_t*)t->w, t->s, si, t->N, t->K);
                t->si = si;
            }
            DCK(cudaDeviceSynchronize());
            for (F8* t : {&W.wq_a, &W.wq_b, &W.wkv, &W.wo_a, &W.wo_b, &W.sh_w1, &W.sh_w2}) {   // R23 (review r22 L11)
                dfree((void*)t->s, (size_t)(t->N / 32) * (t->K / 32));   // the e8m0 scales: unused by the int8 path
                t->s = nullptr;
            }
            if (!c.d_di8) {
                c.d_di8 = (int8_t*)dmalloc((size_t)2 * MAXR * NH * HD);   // main stream, then the side stream's
                c.d_di8s = (float*)dmalloc((size_t)2 * MAXR * NH * HD / 32 * 4);
                i8_smem_init();
            }
        }
        kv_alloc(E, W, false);   // [dsv4-rel2-p1]
        std::vector<int> tab(DS_NE + 1);
        for (int e = 0; e < DS_NE; e++) tab[e] = e;
        tab[DS_NE] = -1;   // the router's padding id (TOPK-wide layout, 3 used)
        W.d_slot = (int*)dmalloc(tab.size() * 4);
        DCK(cudaMemcpy(W.d_slot, tab.data(), tab.size() * 4, cudaMemcpyHostToDevice));
        const std::string dcb = E->o.packed + "/draft_cb3.bin";
        struct stat sb;
        if (E->o.dspark_cb3 && stat(dcb.c_str(), &sb) == 0 && (size_t)sb.st_size == 3 * DS_NE * expert_bytes(XF_CB3)) {
            const size_t XB3 = expert_bytes(XF_CB3), nb = (size_t)DS_NE * XB3;
            W.xcb3 = true;
            W.xslots = (uint8_t*)dmalloc(nb);
            std::vector<uint8_t> buf(nb);
            int fd = open(dcb.c_str(), O_RDONLY);
            DCHECK(fd >= 0 && pread(fd, buf.data(), nb, (off_t)(i * nb)) == (ssize_t)nb, "read %s", dcb.c_str());
            close(fd);
            DCK(cudaMemcpy(W.xslots, buf.data(), nb, cudaMemcpyHostToDevice));
            if (g_dmoe8) {   // R22 [dsv4-r22-dmoe8]: selector layout for the int8 kernel (in place)
                cb3_repack(W.xslots, DS_NE, XB3, scratch((size_t)INTER * (D / 128) * 48), 0);
                DCK(cudaDeviceSynchronize());
                if (!c.d_dq8) {
                    c.d_dq8 = (int8_t*)dmalloc((size_t)MAXR * (D + TOPK * INTER));
                    c.d_dq8s = (float*)dmalloc((size_t)MAXR * (D + TOPK * INTER) / 32 * 4);
                }
            }
            continue;
        }
        W.xslots = (uint8_t*)dmalloc((size_t)DS_NE * XB);
        for (int e = 0; e < DS_NE; e++) {
            std::string px = f + "experts." + std::to_string(e) + ".";
            uint8_t* dst = W.xslots + (size_t)e * XB;
            size_t off = 0;
            for (const char* w : {"w1", "w3", "w2"}) {
                const TensorInfo& q = st.get(px + w + ".weight");
                const TensorInfo& sc = st.get(px + w + ".scale");
                DCK(cudaMemcpy(dst + off, q.data, q.nbytes, cudaMemcpyHostToDevice));
                DCK(cudaMemcpy(dst + off + q.nbytes, sc.data, sc.nbytes, cudaMemcpyHostToDevice));
                off += q.nbytes + sc.nbytes;
            }
            DCHECK(off == XB, "dspark expert bytes %zu", off);
        }
    }
    E->mp = up_f8(st, "mtp.0.main_proj");
    E->mnorm = up_f32(st.get("mtp.0.main_norm.weight"));
    E->dnorm = up_f32(st.get("mtp.2.norm.weight"));
    E->conf_w = up_f32(st.get("mtp.2.confidence_head.proj.weight"));
    for (int k = 0; k < 2; k++) {
        const TensorInfo& t = st.get(k ? "mtp.2.markov_head.head.weight" : "mtp.2.markov_head.embed.weight");
        DCHECK(t.nbytes == (size_t)V * 256 * 2, "markov bytes %zu", t.nbytes);
        if (k && g_mk8) {   // R22 [dsv4-r22-mk8]; R23 (review r22 L8): converted in chunks, the bf16 head never on the card
            E->mk_q = (int8_t*)dmalloc((size_t)V * 256);
            E->mk_s = (float*)dmalloc((size_t)V * 4);
            const int rc = 8192;   // rows per chunk (4 MB)
            bf16* tb = (bf16*)scratch((size_t)rc * 256 * 2);
            for (int r0 = 0; r0 < V; r0 += rc) {   // (legacy stream: each copy waits for the previous chunk's kernel)
                const int nr = std::min(rc, V - r0);
                DCK(cudaMemcpy(tb, (const uint8_t*)t.data + (size_t)r0 * 512, (size_t)nr * 512, cudaMemcpyHostToDevice));
                k_mk_to_i8<<<cdiv((size_t)nr * 32, 256), 256>>>(tb, E->mk_q + (size_t)r0 * 256, E->mk_s + r0, nr);
            }
            DCK(cudaDeviceSynchronize());
            c.d_mkey = (unsigned long long*)dmalloc(64);
            continue;
        }
        bf16* d = (bf16*)dmalloc(t.nbytes);
        DCK(cudaMemcpy(d, t.data, t.nbytes, cudaMemcpyHostToDevice));
        (k ? E->mk_head : E->mk_emb) = d;
    }
    dfree(scr, scrb);
    c.d_mh = (float*)dmalloc((size_t)WIN * 3 * D * 4);
    c.d_mx = (float*)dmalloc((size_t)MAXR * D * 4);
    c.d_zero = (float*)dmalloc((size_t)MAXR * D * 4);
    DCK(cudaMemset(c.d_zero, 0, (size_t)MAXR * D * 4));
    c.d_conf = (float*)dmalloc(256);
    c.d_embf = (float*)dmalloc((size_t)MAXR * 256 * 4);
    c.d_demb = (bf16*)dmalloc((size_t)MAXR * D * 2);
    c.d_dtok = (int*)dmalloc(64);
    DCK(cudaHostAlloc(&c.h_dout, 256, cudaHostAllocPortable));
    DCK(cudaHostAlloc(&E->h_demb, (size_t)MAXR * D * 2, cudaHostAllocPortable | cudaHostAllocMapped));
    E->dspark = true;
    DCHECK(E->L[DS_T0].card == (int)E->cards.size() - 1, "DSpark: target layer %d is not on the last card", DS_T0);
    logf_("DSpark draft head loaded on card %d (3 stages, %d experts each%s, block %d)\n", c.dev, DS_NE,
          E->M[0].xcb3 ? " as cb3g128" : "", E->o.dspark_n);
}

static void mem_guard(Engine* E, bool force);
// [dsv4-pf12-pfxb]: host-expert prefetch arena carved with the pool-tail borrow (GGUF) for chunks of at least
// DSV4_PFXB_MIN rows (default 6145: where the phase regions leave no prefetch slots): DSV4_PFXB slots (default 32,
// 0 = off) of the largest GGUF expert; set at load (g_pfxa_bytes), part of borrow_need so the load plan's borrowable
// tail (in_gtail) and the carve agree
static size_t g_pfxa_bytes = 0;
static const int E_pfxb_n = std::clamp(getenv("DSV4_PFXB") ? atoi(getenv("DSV4_PFXB")) : 32, 0, 448);   // 64: 10K 4.949 s, 32: 4.84
static const int E_pfxb_min = getenv("DSV4_PFXB_MIN") ? std::max(MAXR + 1, atoi(getenv("DSV4_PFXB_MIN"))) : 6145;
static size_t pfxa_need(size_t C) { return C >= (size_t)E_pfxb_min ? (g_pfxa_bytes + 255) & ~(size_t)255 : 0; }
// R9 borrowing: bytes of the chunk-sized prefill buffers for C rows (the carve in borrow_ws, same order / alignment);
// arena: + the prefetch arena of a borrowed carve ([dsv4-pf12-pfxb]; not in the separate no-borrow allocation)
static size_t borrow_need(size_t C, int maxctx, bool arena = true) {
    auto al = [](size_t b) { return (b + 255) & ~(size_t)255; };
    const size_t XB = expert_bytes(XF_FP4);
    return al(C * HC * D * 4) + 2 * al(C * D * 4) + al(C * QLR * 4) +
           al(std::max({C * 8192, std::min<size_t>(C, 512) * 32768, (size_t)MAXR * (32768 + D)}) * 2) + al(C * ITOPK * 4) +
           al(C * (size_t)(maxctx / CAND_BS + 1)) + al((size_t)4096 * 8192 * 2) + al((size_t)2 * INTER * D * 2) +
           al((size_t)D * INTER * 2) + NST * al(XB) + (arena ? pfxa_need(C) : 0);
}
// FP4 bytes of expert (l, e) from the mapped checkpoint into dst (device), slot layout w1 w3 w2 (weight, scale each)
static void ck_copy(Engine* E, int l, int e, uint8_t* dst, cudaStream_t s);
static void ws_carve(Card& c, uint8_t* p, size_t C, int maxctx, size_t arena = 0);
static bool ws_alloc_big_all(Engine* E);
static void ws_big_carve(Engine* E, Card& c, void* p);

// review r9 M1 / R10-10 (one helper since review r14 M1): the borrowable tail [n - nborrow, n) of a card's resident list
// (rank order) holds only experts with an FP4 host copy: every other tail expert is swapped with the coldest FP4-host
// expert before the tail. Same resident set, so residency does not depend on the host RAM budget at load
static void tail_swap(Engine* E, std::vector<std::pair<int, int>>& a, int nborrow) {
    const int n = (int)a.size(), t0 = n - nborrow;
    int j = t0 - 1;
    for (int i = std::max(t0, 0); i < n; i++) {
        const int hf = E->L[a[i].second / NE].hfmt[a[i].second % NE];
        if (hf == XF_FP4) continue;
        while (j >= 0) {
            const int hj = E->L[a[j].second / NE].hfmt[a[j].second % NE];
            if (hj == XF_FP4) break;
            j--;
        }
        if (j < 0) break;
        std::swap(a[i], a[j--]);
    }
}
// R14 test hook DSV4_VRAM_STEAL_MB=MB[@card][,late]: an app that takes VRAM after the plan (review r14 L3: one card only
// with @card; ',late' takes it after the re-measure, right before the slot cudaMalloc, to run the retry loop)
static void vram_steal_hook(int k, bool late) {
    const char* st = getenv("DSV4_VRAM_STEAL_MB");
    if (!st) return;
    const char* at = strchr(st, '@');
    if (at && atoi(at + 1) != k) return;
    if ((strstr(st, "late") != nullptr) != late) return;
    void* hog = nullptr;
    if (cudaMalloc(&hog, (size_t)(atof(st) * 1048576)) != cudaSuccess) cudaGetLastError();
    else logf_("test hook: %.0f MB taken on card %d after the plan%s\n", atof(st), k, late ? " (after the re-measure)" : "");
}

#include "load_gguf_model.h"   // release prep [dsv4-rel-gguf]
// [dsv4-rel-hostx]: an LL12 receive buffer: device memory with P2P, else mapped pinned host memory (portable: every
// card stores / polls through the same address over PCIe); zeroed
static bool x_in_host(const Engine* E) { return E->hostx || E->xring_host; }   // the one place that decides where they live
static void* xalloc(Engine* E, size_t b) {
    if (!x_in_host(E)) return dmalloc(b);
    void* h = nullptr;
    DCK(cudaHostAlloc(&h, b, cudaHostAllocPortable | cudaHostAllocMapped));
    memset(h, 0, b);
    return h;
}
// the ring of a message that goes to every other card (XB_X1 ..). In card memory each receiver has its own and the sender
// stores the message once per receiver. In host memory, with more than 3 cards, all share one: one store however many
// cards read it (PeerDst::add drops the repeats). Safe: a ring is written again only after every other card answered
// the layer (X3 / X5), so all have read it. (3 cards keep their own rings, as before.)
static uint4* xalloc_shared(Engine* E, int kind, size_t b) {
    if (!E->xring_shared) return (uint4*)xalloc(E, b);
    if (!E->xshared[kind]) E->xshared[kind] = (uint4*)xalloc(E, b);
    return E->xshared[kind];
}
// [dsv4-rel-ram]: an expert with no host copy (GGUF mode): its three matrices in the GGUF mapping (page cache)
static void gg_nat_ptrs(const Engine* E, int l, int e, const uint8_t* p[3]) {
    for (int m = 0; m < 3; m++) {
        size_t nb;
        p[m] = E->gg->m.expert_slice(*E->gg->m.expert_tensor(l, m), e, &nb);
        DCHECK(p[m], "GGUF: no slice for layer %d expert %d matrix %d", l, e, m);
    }
}
// [d14-200-s1t7-wire] DSV4_SPARSE=s1 | s1t7 (opt-in; 0 / unset = today's lane, bytes and results unchanged): the S1 / T7
// sparse reads on the CPU lane ( section 5 and "S1 / T7 lane wiring"). The lane reads each covered expert's
// w2 neuron-major (w2T, ffn_down_t_exps of the GGUF set: its own quantisation of w2) from a separate host arena; the
// host copies (row-major w2) stay exactly as they are, so their other readers (GPU admissions into pool slots incl. the
// gq8 repack, prefill staging / dequant / the fused fx paths, the CPU prefill workers, xswap, tier reset, the drafter)
// are untouched: no format bit; w2T types outside the four i-quants are refused (merge review H1). Cost: host RAM for the arena (mat_bytes(w2T) per covered expert),
// sized at start from MemAvailable - 24 GiB (DSV4_SPARSE_GIB=n: n GiB, at most MemAvailable - 8 GiB); the experts are covered cold-first (not resident
// in VRAM now, then by usage rank); an uncovered expert takes the dense path. DSV4_SPARSE_T0=1: every threshold 0
// (the dense column form: a gate arm). DSV4_SPARSE_DIR: a GGUF set holding only the format's tensors, when the expert
// set lacks them. A missing format logs one line and leaves the mode off
struct SpState {
    int mode = 0;
    SpMeta meta;
    GgufModel extra;                     // DSV4_SPARSE_DIR (when used)
    const GgufModel* src = nullptr;      // the set the tensors came from
    std::vector<const uint8_t*> w2t;     // [NL * NE]: the arena copy (engine layout), nullptr = dense path
    uint8_t* arena = nullptr;
    size_t arena_b = 0;
    int ncov = 0;                        // covered entries: the prefix [0, ncov) of ent (sp_shed shrinks it)
    std::vector<SpEntry> ent;            // R8 review M4: the arena entries in arena order (the memory guard's give-back)
};
// a lane job: the host copy, else (GGUF) the file's bytes in place
static CpuJob lane_job(const Engine* E, const Layer& W, int e, int row, float w) {
    CpuJob J{W.hx[e], (uint8_t)W.hfmt[e], row, w};
    if (!J.base) {
        DCHECK(E->gg, "layer %d expert %d: no host copy", W.lid, e);
        gg_nat_ptrs(E, W.lid, e, J.nat);
        J.base = J.nat[0];
    }
    if (E->sp) {   // [d14-200-s1t7-wire]
        const size_t k = (size_t)W.lid * NE + e;
        if (const uint8_t* p = E->sp->w2t[k]) {
            J.w2t = p;
            J.s1n = &E->sp->meta.norm[k * INTER];
            J.t2 = E->sp->meta.t2[k];
            J.t3 = E->sp->meta.t3[k];
            J.f2t = (uint8_t)E->sp->meta.f2t[W.lid];
        }
    }
    return J;
}
static double mem_avail_gib();
// [d14-200-s1t7-wire] at the end of the load (host copies and VRAM seeds in place, lane started)
static void sp_setup(Engine* E) {
    const char* env = getenv("DSV4_SPARSE");
    const int mode = sp_mode_parse(env);
    if (mode == 0) return;
    auto off = [&](const std::string& why) { logf_("DSV4_SPARSE=%s: %s: sparse reads off\n", env, why.c_str()); };
    if (mode < 0) return off("not 0 | s1 | s1t7");
    if (!E->gg) return off("needs the GGUF expert mode (--gguf / --gguf-experts)");
    if (E->lane.isa() != 1) return off("needs the AVX-512 lane kernels (this CPU lane runs the AVX2 build)");
    SpState* S = new SpState;
    S->mode = mode;
    const bool t0 = getenv("DSV4_SPARSE_T0") && atoi(getenv("DSV4_SPARSE_T0")) != 0;
    std::string why;
    S->src = &E->gg->m;
    bool ok = sp_meta_load(*S->src, mode, t0, &S->meta, &why);
    const char* xd = getenv("DSV4_SPARSE_DIR");
    if (!ok && xd && *xd) {
        std::string e2;
        if (S->extra.open_dir(xd, &e2)) {
            S->src = &S->extra;
            ok = sp_meta_load(*S->src, mode, t0, &S->meta, &why);
            if (!ok) why += std::string(" in DSV4_SPARSE_DIR ") + xd;
        } else
            why += std::string("; DSV4_SPARSE_DIR ") + xd + ": " + e2;
    }
    if (!ok) {
        delete S;
        return off(why);
    }
    // the arena: cold-first order (not resident in VRAM now, then usage rank), within the cap
    const double G = 1073741824.0;
    const char* cg = getenv("DSV4_SPARSE_GIB");
    const double av = mem_avail_gib();
    // default: MemAvailable - 24 GiB (room for the K/V archive and the guards); DSV4_SPARSE_GIB=n asks for n GiB, granted
    // up to MemAvailable - 8 GiB (the memory guard's floor)
    double cap = (av - 24.0) * G;
    if (cg && *cg) cap = std::min(atof(cg), av - 8.0) * G;
    std::vector<std::tuple<int, int, int, int>> ord;   // (resident, rank, l, e)
    for (int l = 0; l < NL; l++) {
        const Layer& W = E->L[l];
        for (int e = 0; e < NE; e++)
            ord.push_back({W.h_slot[e] >= 0 || W.h_dslot[e] >= 0, W.rank.empty() ? e : W.rank[e], l, e});
    }
    std::sort(ord.begin(), ord.end());
    std::vector<std::pair<int, size_t>> take;   // (l * NE + e, arena offset)
    std::vector<std::pair<int, size_t>> exb;    // (l * NE + e, w2T bytes): the memory guard's entries (sp_layout)
    size_t tot = 0;
    int nres = 0;
    for (auto& [res, rk, l, e] : ord) {
        const size_t xb = mat_bytes(S->meta.f2t[l], INTER, D);
        if ((double)(tot + xb) > cap) break;
        take.push_back({l * NE + e, tot});
        exb.push_back({l * NE + e, xb});
        tot += (xb + 4095) & ~(size_t)4095;
        nres += res;
    }
    if (take.empty()) {
        delete S;
        return off("no host RAM for the w2T copies (MemAvailable " + std::to_string((int)av) + " GiB, cap " + std::to_string(cap / G) + " GiB)");
    }
    void* m = mmap(nullptr, tot, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (m == MAP_FAILED) {
        delete S;
        return off("mmap of " + std::to_string(tot / G) + " GiB failed");
    }
    madvise(m, tot, MADV_HUGEPAGE);   // (the lane streams it: 2 MB pages where the kernel has them)
    S->arena = (uint8_t*)m;
    S->arena_b = tot;
    S->w2t.assign((size_t)NL * NE, nullptr);
    const auto t1 = clk::now();
    std::atomic<size_t> next{0};
    std::vector<std::thread> th;
    for (int i = 0; i < 16; i++)
        th.emplace_back([&] {
            std::vector<uint8_t> buf;
            for (size_t u; (u = next.fetch_add(1)) < take.size();) {
                const int le = take[u].first;
                sp_w2t_read(*S->src, S->meta, le / NE, le % NE, S->arena + take[u].second, buf);
            }
        });
    for (auto& x : th) x.join();
    for (auto& [le, off2] : take) S->w2t[le] = S->arena + off2;
    S->ncov = (int)take.size();
    size_t tot2 = 0;   // R8 review M4: the memory guard's entries, the same layout as take (checked)
    S->ent = sp_layout(exb, &tot2);
    DCHECK(tot2 == tot && S->ent.back().off == take.back().second, "DSV4_SPARSE: arena layout %zu != %zu", tot2, tot);
    for (const GgFile& F : S->src->files()) posix_fadvise(F.fd, 0, 0, POSIX_FADV_DONTNEED);   // (the reads' page cache)
    // review L6 (s1t7 kernel review): the norms in the file must be those of these w2T bytes: one expert per layer
    double nmax = 0;
    for (int l = 0; l < NL; l++)
        for (auto& [le, off2] : take)
            if (le / NE == l) {
                nmax = std::max(nmax, sp_norm_check(S->meta, l, le % NE, S->w2t[le]));
                break;
            }
    double mt3 = 0, mt2 = 0;
    for (size_t k = 0; k < S->meta.t2.size(); k++) { mt3 += S->meta.t3[k]; mt2 += S->meta.t2[k]; }
    logf_("DSV4_SPARSE=%s%s: lane w2T copies of %d of %d experts (%d of them in VRAM now), %.2f GiB arena (cap %.2f GiB, "
          "MemAvailable %.1f GiB), read in %.1f s from %s; mean t3 %.4g (-1: no T7), t2 %.4g; norm check (1 expert per layer) max rel "
          "diff %.2e%s\n", sp_mode_name(mode), t0 ? " (thresholds 0)" : "", S->ncov, NL * NE, nres, tot / G, cap / G, av,
          ms_since(t1) / 1e3, S->src == &E->gg->m ? "the expert set" : xd, mt3 / S->meta.t3.size(), mt2 / S->meta.t2.size(),
          nmax, nmax > 1e-3 ? " (WARNING: the norms do not match these w2T bytes)" : "");
    E->sp = S;
}
static void sp_free(Engine* E) {
    if (!E->sp) return;
    const long long ng = E->lane.sp_groups.load();
    if (ng)
        logf_("DSV4_SPARSE: %lld sparse expert groups on the lane, w3 rows read %.1f, w2T neurons read %.1f of %d per group\n",
              ng, (double)E->lane.sp_w3.load() / ng, (double)E->lane.sp_w2.load() / ng, INTER);
    if (E->sp->arena) munmap(E->sp->arena, E->sp->arena_b);
    delete E->sp;
    E->sp = nullptr;
}
// the engine-layout bytes of expert e of layer l re-packed from the GGUF into dst (expert_bytes of its format)
// [dsv4-rel-load128]: the slices are read with pread (large sequential reads, page cache) instead of 4 KB faults on the
// MADV_RANDOM mapping (ld2 / ld3: the prefill's re-packs of the cold tail 26.8 -> 31-40 s); the same bytes go into
// gg_repack, so the result is identical
static void gg_repack_expert(const Engine* E, int l, int e, uint8_t* dst) {
    const XFmt xf = E->gg->fmt[l];
    MatView mv[3];
    expert_views(xf, dst, mv);
    const int Nm[3] = {INTER, INTER, D}, Km[3] = {D, D, INTER};
    static thread_local std::vector<uint8_t> buf;
    for (int m = 0; m < 3; m++) {
        const GgTensor& t = *E->gg->m.expert_tensor(l, m);
        size_t nb;
        const uint8_t* src = E->gg->m.expert_slice(t, e, &nb);
        DCHECK(src, "GGUF: no slice for layer %d expert %d matrix %d", l, e, m);
        const GgFile& F = E->gg->m.files()[t.file];
        const off_t fo = (off_t)(src - F.base);
        buf.resize(nb);
        size_t got = 0;
        while (got < nb) {
            const ssize_t r = pread(F.fd, buf.data() + got, nb - got, fo + (off_t)got);
            if (r < 0 && errno == EINTR) continue;
            if (r <= 0) break;
            got += (size_t)r;
        }
        gg_repack(mat_fmt(xf, m), got == nb ? buf.data() : src, Nm[m], Km[m], (uint8_t*)mv[m].q);   // (read error: the mapping)
    }
}
// [dsv4-rel-ram]: the host bytes a prefill stages for expert e into stage buffer b of card c: the host copy, else the
// GGUF expert re-packed into the card's pinned buffer b (after that buffer's previous copy has finished)
static const uint8_t* stage_src(const Engine* E, Card& c, const Layer& W, int e, int b) {
    if (W.hx[e]) return W.hx[e];
    if (!c.natbuf[b]) {
        size_t mx = 0;
        for (int l = 0; l < NL; l++) mx = std::max(mx, expert_bytes(E->gg->fmt[l]));
        DCK(cudaHostAlloc((void**)&c.natbuf[b], mx, cudaHostAllocPortable));
    }
    const auto tq = clk::now();
    DCK(cudaEventSynchronize(c.st_ready[b]));   // the last copy out of this buffer is done
    gg_repack_expert(E, W.lid, e, c.natbuf[b]);
    if (pf_on()) { std::lock_guard<std::mutex> lk(g_pf_mu); g_pf.lh[W.lid].ssrc += ms_since(tq); g_pf.lh[W.lid].nssrc++; }   // [dsv4-pf-pprof]
    return c.natbuf[b];
}
// the layer hand-off p -> c (h, pre, sel, cand of n rows) on c.st
static void hand_off(Engine* E, Card& c, Card& p, int n) {
    const size_t ldc = E->o.maxctx / CAND_BS + 1;
    const size_t b0 = (size_t)n * HC * D * 4, b1 = (size_t)n * HC * 4, b2 = (size_t)n * ITOPK * 4, b3 = (size_t)n * ldc;
    DCK(cudaMemcpyAsync(c.h, p.h, b0, cudaMemcpyDefault, c.st));
    DCK(cudaMemcpyAsync(c.pre, p.pre, b1, cudaMemcpyDefault, c.st));
    DCK(cudaMemcpyAsync(c.sel, p.sel, b2, cudaMemcpyDefault, c.st));
    DCK(cudaMemcpyAsync(c.cand, p.cand, b3, cudaMemcpyDefault, c.st));
}
static void xzero(Engine* E, void* p, size_t b) {
    if (x_in_host(E)) memset(p, 0, b);
    else DCK(cudaMemset(p, 0, b));
}
// the embedding row of token t as bf16 (the checkpoint's BF16 as is; [dsv4-rel-q8] a GGUF Q8_0 row decoded: int8 x fp16
// rounded once to bf16, as the prefill GEMM's weights)
static void emb_row(const Engine* E, int t, bf16* dst) {
    if (!E->embed_q) { memcpy(dst, E->embed + (size_t)t * D, (size_t)D * 2); return; }
    const uint8_t* r = E->embed_q + (size_t)t * (D / 32) * 34;
    for (int b = 0; b < D / 32; b++) {
        uint16_t h;
        memcpy(&h, r + b * 34, 2);
        __half_raw hr;
        hr.x = h;
        const float d = __half2float(__half(hr));
        const int8_t* q = (const int8_t*)(r + b * 34 + 2);
        for (int j = 0; j < 32; j++) dst[b * 32 + j] = __float2bfloat16(d * (float)q[j]);
    }
}
// [dsv4-vision] vision injection (v1): the engine side of the C API dsv4_add_image. Lazy: the first add_image builds
// the VisionStore (DSV4_VISION_DIR, default /app/models/dsv4/vision in the container) + the VisionTower (Maya
// v1.2.22; room lending, the last card = the drafter card E->cards.back().dev) and reads the three marker rows.
// Call convention: the server calls it serially per picture before dsv4_start (as dsv4_start, no concurrency).
static bool vision_ensure(Engine* E, std::string& err) {
    if (E->vit != nullptr && E->vit->loaded()) return true;
    if (E->vstore == nullptr) {
        const char* ev = getenv("DSV4_VISION_DIR");
        const std::string dir = (ev != nullptr && *ev != '\0') ? ev : "/app/models/dsv4/vision";
        E->vstore = new strata::ds4::VisionStore();
        if (!E->vstore->open(dir, err)) {
            err = "[dsv4] vision: " + err;
            delete E->vstore;
            E->vstore = nullptr;
            return false;
        }
    }
    // the geometry comes from the checkpoint's own config; out (the LLM dim) from the aligner's first weight's shape
    const strata::ds4::VisTensor* w1 = E->vstore->find("aligner.w1.weight");
    if (w1 == nullptr || w1->shape.size() != 2) {
        err = "[dsv4] vision: aligner.w1.weight missing or not 2-d";
        return false;
    }
    maya::ds4::VisionGeo g;
    g.layers = (int) E->vstore->cfg_num("vision.num_hidden_layers", 0);
    g.dim = (int) E->vstore->cfg_num("vision.hidden_size", 1024);
    g.heads = (int) E->vstore->cfg_num("vision.num_attention_heads", 16);
    g.inter = (int) E->vstore->cfg_num("vision.intermediate_size", 2816);
    g.patch = (int) E->vstore->cfg_num("vision.patch_size", 14);
    g.merge = (int) E->vstore->cfg_num("vision.downsample_ratio", 3);
    g.theta = (float) E->vstore->cfg_num("vision.rope_theta", 10000.0);
    g.eps = 1e-6f;
    g.max_tokens = (int) E->vstore->cfg_num("vision.max_image_tokens", 1024);
    g.out = (int) w1->shape[0];
    if (g.layers <= 0) {
        err = "[dsv4] vision: no vision.num_hidden_layers in the config";
        return false;
    }
    E->vit = new maya::ds4::VisionTower();
    if (!E->vit->load(g, E->cards.back().dev, E->vstore->reader(), err)) {   // Maya v1.2.22: no lazy parameter; the VRAM comes from the encode's room
        err = "[dsv4] vision: tower load: " + err;
        delete E->vit;   // (~VisionTower releases what the half-way load took)
        E->vit = nullptr;
        return false;
    }
    E->mk_start.assign(D, 0);
    E->mk_newline.assign(D, 0);
    E->mk_end.assign(D, 0);
    if (!E->vstore->read_bf16("image_start", E->mk_start.data()) ||
        !E->vstore->read_bf16("image_newline", E->mk_newline.data()) ||
        !E->vstore->read_bf16("image_end", E->mk_end.data())) {
        err = "[dsv4] vision: marker row (image_start / image_newline / image_end) missing or unreadable";
        delete E->vit;
        E->vit = nullptr;
        return false;
    }
    E->vpatch = g.patch;
    logf_("[dsv4-vision] tower loaded (maya v1.2.22): %d layers, grid up to %d patches, room %.1f MiB on CUDA%d (borrowed per encode)\n",
          g.layers, E->vit->max_patches(), (double) E->vit->room_bytes() / (1 << 20), E->cards.back().dev);
    return true;
}
// [dsv4-vision] vision injection (v1): when position pos is covered by one of the pictures' spans and the token is
// the image token, copy the matching row (image_start / an IMAGE row / image_newline / image_end, each [D] BF16)
// into dst and return true; else return false (the caller falls back to the emb_row table lookup). Reads only
// E->images: safe under emb_slice's concurrent threads. Layout (offset = pos - span.start):
//   offset 0 = image_start; offset total-1 = image_end; in between r -= 1, then row = r/(n_w+1), col = r%(n_w+1),
//   col < n_w is the IMAGE row rows[row*n_w+col], col == n_w is image_newline.
// v1: a span must not cross a prefill chunk boundary (the server feeds a whole picture's span in one call).
static bool image_row_at(const Engine* E, int pos, bf16* dst) {
    if (E->images.empty()) return false;
    for (const ImageSpan& sp : E->images) {
        const int total = sp.n_h * (sp.n_w + 1) + 2;
        if (pos < sp.start || pos >= sp.start + total) continue;
        if (E->toks[pos] != kImageToken) { logf_("[dsv4-vision] WARNING pos %d in span but toks=%d != %d, no inject\n", pos, E->toks[pos], kImageToken); return false; }
        int r = pos - sp.start;
        const uint16_t* src;
        if (r == 0) src = E->mk_start.data();
        else if (r == total - 1) src = E->mk_end.data();
        else {
            r -= 1;
            const int row = r / (sp.n_w + 1), col = r % (sp.n_w + 1);
            src = col < sp.n_w ? sp.rows.data() + (size_t)(row * sp.n_w + col) * D : E->mk_newline.data();
        }
        memcpy(dst, src, (size_t)D * 2);
        return true;
    }
    return false;
}
// [dsv4-vision] kVisTail room borrowing (defined beside gborrow_ws): lend the vision card's expert-pool tail to a
// picture's room; vis_tail_give reads the experts back. A nullptr from take means the caller falls back to cudaMalloc.
static uint8_t* vis_tail_take(Engine* E, size_t need, std::string& err);
static bool vis_tail_give(Engine* E);
// [dsv4-vision] the engine side of the C API dsv4_add_image: validates start/width/height (both sides multiples of
// the patch size and > 0, spans not overlapping), runs the ViT encode synchronously, keeps rows/n_h/n_w in images.
// 0 = success; -1 = failure (the reason goes to stderr, as the C API's convention).
int add_image(Engine* E, int start, int width, int height, const uint8_t* rgb) {
    if (E == nullptr || rgb == nullptr) {
        fprintf(stderr, "[dsv4] add_image: null handle or rgb\n");
        return -1;
    }
    std::string err;
    if (!vision_ensure(E, err)) {
        fprintf(stderr, "[dsv4] add_image: %s\n", err.c_str());
        return -1;
    }
    const int patch = E->vpatch > 0 ? E->vpatch : 14;
    if (start < 0 || width <= 0 || height <= 0 || width % patch != 0 || height % patch != 0) {
        fprintf(stderr, "[dsv4] add_image: bad span/picture: start=%d %dx%d (both sides must be multiples of %d, > 0)\n",
                start, width, height, patch);
        return -1;
    }
    std::vector<uint16_t> rows;
    int n_h = 0, n_w = 0;
    {   // [dsv4-vision] room lending: kVisTail (borrow the vision card's expert-pool tail, works while busy) ->
        // kVisFree (cudaMalloc fallback) -> a clear error. QEngine's VRAM policy "uses all of it" (the expert pool +
        // KV fill the free VRAM), so kVisFree can fail with < room bytes while busy; kVisTail borrows from the region
        // already reserved as lendable (in_gtail guarantees those experts keep an exact host copy) and reads them
        // back after the encode. The Maya analogue: take_vis_room / lend_tail.
        const int vdev = E->cards.back().dev;
        int prev_dev = 0;
        cudaGetDevice(&prev_dev);
        cudaSetDevice(vdev);
        const size_t need = E->vit->room_bytes();
        uint8_t* room = vis_tail_take(E, need, err);   // kVisTail; nullptr = not lendable (err says why)
        bool used_tail = room != nullptr;
        uint8_t* room_raw = nullptr;
        if (!used_tail) {
            const std::string tail_why = err;   // the kVisTail failure reason, into the kVisFree log
            const cudaError_t ce = cudaMalloc(&room_raw, need + 256);   // +256 slack: the pointer is raised to 256 alignment, the raw one is freed
            if (ce != cudaSuccess) {
                cudaGetLastError();
                fprintf(stderr, "[dsv4] add_image: no room for the picture: kVisTail unavailable (%s) and "
                        "cudaMalloc(%zu MiB) on CUDA%d failed: %s\n", tail_why.c_str(), need >> 20, vdev, cudaGetErrorString(ce));
                cudaSetDevice(prev_dev);
                return -1;
            }
            room = (uint8_t*) (((uintptr_t) room_raw + 255) & ~(uintptr_t) 255);
            logf_("[dsv4-vision] room kVisFree: cudaMalloc %zu MiB on CUDA%d (kVisTail unavailable: %s)\n",
                  need >> 20, vdev, tail_why.c_str());
        }
        const bool enc_ok = E->vit->encode(rgb, width, height, room, rows, n_h, n_w, err);
        if (used_tail) vis_tail_give(E);   // the encode synchronized its stream (the Maya contract), the pool tail is safe to read back
        else cudaFree(room_raw);
        cudaSetDevice(prev_dev);
        if (!enc_ok) {
            fprintf(stderr, "[dsv4] add_image: encode %dx%d failed: %s\n", width, height, err.c_str());
            return -1;
        }
    }
    const int total = n_h * (n_w + 1) + 2;
    for (const ImageSpan& sp : E->images) {   // spans must not overlap (the injection point would pair the wrong picture)
        const int a0 = sp.start, a1 = sp.start + sp.n_h * (sp.n_w + 1) + 2;
        if (start < a1 && a0 < start + total) {
            fprintf(stderr, "[dsv4] add_image: span [%d, %d) overlaps an existing one\n", start, start + total);
            return -1;
        }
    }
    ImageSpan sp;
    sp.start = start;
    sp.n_h = n_h;
    sp.n_w = n_w;
    {   // [dsv4-vision] rows health summary (min/max/mean; an all-equal spread would mean a dead encode)
        float lo = 1e30f, hi = -1e30f, sum = 0;
        for (uint16_t b : rows) { uint32_t u = (uint32_t) b << 16; float v; memcpy(&v, &u, 4); lo = std::min(lo, v); hi = std::max(hi, v); sum += v; }
        float mean = rows.empty() ? 0 : sum / rows.size();
        logf_("[dsv4-vision] rows: %zu vals, min %.4f max %.4f mean %.4f\n", rows.size(), lo, hi, mean);
    }
    sp.rows = std::move(rows);
    E->images.push_back(std::move(sp));
    logf_("[dsv4-vision] image at prompt %d: %dx%d -> grid %dx%d, %d-token span\n", start, width, height, n_h, n_w,
          total);
    return 0;
}
// [dsv4-vision] the engine side of the C API dsv4_clear_images: drop the added pictures (the tower and the marker
// rows stay resident for the next round)
void clear_images(Engine* E) {
    if (E != nullptr) E->images.clear();
}
// [dsv4-pf3-lazy] cuBLAS loads its kernels lazily (CUDA lazy loading): the first prefill of a process loaded them
// (~54 ms; ~1.2 s when another thread held the mmap lock, e.g. a reader of /proc/PID/smaps_rollup). The prefill's cuBLAS
// shapes run once per card here, on the empty split pool as scratch (garbage values, results unused), before the pool is
// seeded. Review pf3 M2: a cuBLAS error here (no VRAM for kernel code) is logged and ends the warm-up of that card, never
// the load. DSV4_BLASWARM=0 off, 1 = one GEMM of each kind, 2 (default) = the shapes below
// [dsv4-pf8-ovl] the owner compute stream + its cuBLAS handle, at load after the slots (their count stays; cublasCreate
// allocates its workspace), never inside a prefill; with the distributed prefill only. Review pf8 M1: a failure (VRAM)
// leaves them unset and the prefill keeps one stream
static void ovl_init(Engine* E) {
    if (E->cards.size() < 3 || E->o.chunk <= MAXR || !E->o.pdist || !E->asplit) return;
    for (auto& c : E->cards) {
        DevGuard dg(c.dev);
        if (c.sxc) continue;
        cudaStream_t s = nullptr;
        cublasHandle_t h = nullptr;
        cudaEvent_t e0 = nullptr, e1 = nullptr;
        bool ok = cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) == cudaSuccess &&
                  cudaEventCreateWithFlags(&e0, cudaEventDisableTiming) == cudaSuccess &&
                  cudaEventCreateWithFlags(&e1, cudaEventDisableTiming) == cudaSuccess && cublasCreate(&h) == CUBLAS_STATUS_SUCCESS;
        if (ok) ok = cublasSetStream(h, s) == CUBLAS_STATUS_SUCCESS && cublasSetMathMode(h, CUBLAS_DEFAULT_MATH) == CUBLAS_STATUS_SUCCESS;
        if (!ok) {
            if (h) cublasDestroy(h);
            if (e0) cudaEventDestroy(e0);
            if (e1) cudaEventDestroy(e1);
            if (s) cudaStreamDestroy(s);
            (void)cudaGetLastError();
            logf_("card %d: owner compute stream not created (prefill keeps one stream)\n", c.dev);
            continue;
        }
        c.sxc = s; c.blas2 = h; c.ev_ox = e0; c.ev_oxe = e1;
    }
}
static void blas_warm(Engine* E) {
    static const int lvl = getenv("DSV4_BLASWARM") ? atoi(getenv("DSV4_BLASWARM")) : 2;
    if (lvl <= 0 || lvl > 2) return;
    const auto t0 = clk::now();
    int ncall = 0;
    for (auto& c : E->cards) {
        DevGuard dg(c.dev);
        const size_t pb = c.dpool_bytes ? c.dpool_bytes : 0;
        const int nmax = std::max(MAXR + 1, std::min(E->o.chunk, lvl >= 2 ? 10240 : 2048));
        const size_t need = (size_t)nmax * HC * D * 4 + (size_t)nmax * D * 4 + (size_t)2 * INTER * D * 2 + (64 << 20);
        if (!c.dpool || pb < need) {   // (review pf3 L3: only the split pool has a byte size here)
            if (c.dpool && pb) logf_("card %d: cuBLAS warm-up skipped (pool %.2f GB < %.2f GB scratch)\n", c.dev, pb / 1e9, need / 1e9);
            else logf_("card %d: cuBLAS warm-up skipped (no split pool to use as scratch)\n", c.dev);
            continue;
        }
        uint8_t* p = c.dpool;
        float* X = (float*)p;                                       // [nmax][HC * D] fp32 (also read as bf16)
        float* Y = (float*)(p + (size_t)nmax * HC * D * 4);         // [nmax][D] fp32 (>= [nmax][2 * INTER])
        bf16* Wb = (bf16*)((uint8_t*)Y + (size_t)nmax * D * 4);     // [2 * INTER][D] bf16 (any weight)
        bool ok = true;
        auto gb = [&](const bf16* x, int ldx, int ldc, int n, int N, int K) {   // = gemm_bf16 without the abort
            if (!ok) return;
            float al = 1.f, be = 0.f;
            ok = cublasGemmEx(c.blas, CUBLAS_OP_T, CUBLAS_OP_N, N, n, K, &al, Wb, CUDA_R_16BF, ldx, x, CUDA_R_16BF, ldx, &be, Y,
                              CUDA_R_32F, ldc, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) == CUBLAS_STATUS_SUCCESS;
            ncall += ok;
        };
        auto sg = [&](int ldx, int ldc, int n, int N, int K) {   // = sgemm without the abort
            if (!ok) return;
            float al = 1.f, be = 0.f;
            ok = cublasSgemm(c.blas, CUBLAS_OP_T, CUBLAS_OP_N, N, n, K, &al, (const float*)Wb, ldx, X, ldx, &be, Y, ldc) ==
                 CUBLAS_STATUS_SUCCESS;
            ncall += ok;
        };
        DCK(cudaMemsetAsync(p, 0, need, c.st));                     // (zeros: no NaN / denormal paths)
        std::vector<int> ns;
        if (lvl == 1) ns = {std::min(nmax, 512)};
        else for (int n = 16; n <= nmax; n *= 2) ns.push_back(n);
        if (lvl >= 2 && ns.back() != nmax) ns.push_back(nmax);
        for (int n : ns) {
            sg(HC * D, NMIX, n, NMIX, HC * D);           // hc mixes
            sg(D, NE, n, NE, D);                         // router
            gb((const bf16*)X, D, NE, n, NE, D);         // [dsv4-pf3-pfx] predictor
        }
        // routed experts on the cuBLAS path (> DSV4_FXMAX rows): w1 / w3 and w2
        std::vector<int> ms;
        if (lvl == 1) ms = {256};
        else for (int m = 129; m <= std::min(nmax, 4096); m = m < 512 ? m + 64 : m * 3 / 2) ms.push_back(m);
        for (int m : ms) {
            gb((const bf16*)X, D, 2 * INTER, m, 2 * INTER, D);
            gb((const bf16*)X, INTER, D, m, D, INTER);
        }
        const cudaError_t se = cudaStreamSynchronize(c.st);
        if (!ok || se != cudaSuccess) {
            logf_("WARNING card %d: cuBLAS warm-up stopped (%s): its kernels load at the first prefill\n", c.dev,
                  se != cudaSuccess ? cudaGetErrorString(se) : "cuBLAS error");
            (void)cudaGetLastError();
        }
    }
    logf_("cuBLAS warm-up (level %d): %d GEMMs on %zu cards in %.0f ms\n", lvl, ncall, E->cards.size(), ms_since(t0));
}
// [dsv4-pf17-egmirror] review pf17b M3: the extents of [off, off + len) of fd, merged where both the logical and the
// physical ranges continue; false (err set) on an ioctl failure, a hole or an extent whose bytes are not plainly on disk
static bool eg_fiemap(int fd, size_t off, size_t len, std::vector<std::array<uint64_t, 3>>& out, std::string& err) {
    constexpr int NX = 256;
    std::vector<uint64_t> mem((sizeof(fiemap) + NX * sizeof(fiemap_extent)) / 8 + 1);
    const uint64_t end = off + len;
    uint64_t pos = off;
    bool last = false;
    out.clear();
    while (pos < end && !last) {
        fiemap* fm = (fiemap*)mem.data();
        memset(fm, 0, mem.size() * 8);
        fm->fm_start = pos;
        fm->fm_length = end - pos;
        fm->fm_flags = FIEMAP_FLAG_SYNC;
        fm->fm_extent_count = NX;
        if (ioctl(fd, FS_IOC_FIEMAP, fm) != 0) { err = std::string("FIEMAP: ") + strerror(errno); return false; }
        if (fm->fm_mapped_extents == 0) { err = "FIEMAP: no extents"; return false; }
        for (unsigned i = 0; i < fm->fm_mapped_extents; i++) {
            const fiemap_extent& x = fm->fm_extents[i];
            if (x.fe_flags & (FIEMAP_EXTENT_UNKNOWN | FIEMAP_EXTENT_DELALLOC | FIEMAP_EXTENT_ENCODED | FIEMAP_EXTENT_DATA_INLINE |
                              FIEMAP_EXTENT_DATA_TAIL | FIEMAP_EXTENT_UNWRITTEN | FIEMAP_EXTENT_NOT_ALIGNED)) {
                err = "FIEMAP: extent not plainly on disk (flags " + std::to_string(x.fe_flags) + ")";
                return false;
            }
            if (!out.empty() && out.back()[0] + out.back()[2] == x.fe_logical && out.back()[1] + out.back()[2] == x.fe_physical)
                out.back()[2] += x.fe_length;
            else
                out.push_back({x.fe_logical, x.fe_physical, x.fe_length});
            pos = x.fe_logical + x.fe_length;
            last |= (x.fe_flags & FIEMAP_EXTENT_LAST) != 0;
        }
    }
    // no holes inside the range (a hole reads as zeros in both files, but then the "same extents" proof is void)
    if (out.empty() || out[0][0] > off || out.back()[0] + out.back()[2] < end) { err = "FIEMAP: range not fully mapped"; return false; }
    for (size_t i = 1; i < out.size(); i++)
        if (out[i][0] != out[i - 1][0] + out[i - 1][2]) { err = "FIEMAP: hole in the range"; return false; }
    return true;
}
// [dsv4-pf17-egmirror] opt-in DSV4_EGMIRROR=<mirror of Engram layer 1's table file>,<mirror of layer 14's> (',' between
// the two; ':' is accepted as the separator only when the value has no ','; an empty first entry ",<path>" mirrors only
// layer 14; one path when both tables sit in the same file mirrors both): reflink copies (cp --reflink=always on btrfs /
// XFS: no extra data blocks) of the GGUF shards that hold the Q6_K Engram tables. A second inode lifts the per-file
// O_DIRECT read cap; prefill batches read every second row through it. Review pf17b M3: a mirror is used only if it is
// another file of the same size on the same filesystem, not older than the original, and FIEMAP shows the table's byte
// range on exactly the same physical extents in both files (shared extents = the same bytes), plus 64 sampled table pages
// equal. The mirror must not be modified while the engine runs: a read error, or a changed size / mtime / ctime (checked per
// prefill batch), drops it for the rest of the process (EgReader::mirror_drop). Off by default (unset)
static bool g_egm_seen = false;
static bool g_embra_chk = true;   // [dsv4-pf10-embra] the first prefill's page-cache check (pprof on)   // eg_mirror_open ran (review pf17b L5)
static bool env_on(const char* k) { const char* v = getenv(k); return v && atoi(v) != 0; }   // review pf17b L6
static void eg_mirror_open(Engine* E) {
    g_egm_seen = true;
    const char* ev = getenv("DSV4_EGMIRROR");
    if (!ev || !*ev) return;
    std::string list(ev);
    const char sep = list.find(',') != std::string::npos ? ',' : ':';   // review pf17b L2
    std::vector<std::string> ps;
    for (size_t a = 0;;) {
        const size_t c = list.find(sep, a);
        std::string t = list.substr(a, c == std::string::npos ? std::string::npos : c - a);
        while (!t.empty() && t.front() == ' ') t.erase(t.begin());
        while (!t.empty() && t.back() == ' ') t.pop_back();
        ps.push_back(t);
        if (c == std::string::npos) break;
        a = c + 1;
    }
    if (ps.size() > 2) logf_("warning: DSV4_EGMIRROR: %zu entries, only the first two are used\n", ps.size());
    struct stat o0{}, o1{};   // review pf17b L3: both tables in one file + one path -> the path mirrors both
    if (ps.size() == 1 && E->egr.fdw[0] >= 0 && E->egr.fdw[1] >= 0 && fstat(E->egr.fdw[0], &o0) == 0 &&
        fstat(E->egr.fdw[1], &o1) == 0 && o0.st_dev == o1.st_dev && o0.st_ino == o1.st_ino)
        ps.push_back(ps[0]);
    for (int li = 0; li < 2; li++) {
        const int lay = li ? 14 : 1;
        const std::string path = li < (int)ps.size() ? ps[li] : "";
        if (E->egr.fdw[li] < 0) continue;
        if (path.empty()) {
            logf_("engram: layer %d table: no mirror given\n", lay);
            continue;
        }
        std::string why;
        const int fd = open(path.c_str(), O_RDONLY | O_DIRECT);
        struct stat a{}, b{};
        const size_t t0 = E->egr.offw[li], tl = (size_t)E->eg[li].nrows * 210;
        if (fd < 0) why = std::string("open: ") + strerror(errno);
        else if (fstat(fd, &a) != 0 || fstat(E->egr.fdw[li], &b) != 0) why = std::string("fstat: ") + strerror(errno);
        else if (a.st_size != b.st_size) why = "size " + std::to_string(a.st_size) + " != " + std::to_string(b.st_size);
        else if (a.st_dev == b.st_dev && a.st_ino == b.st_ino) why = "the same file as the original";   // (review pf17b L4)
        else if (a.st_dev != b.st_dev) why = "on another filesystem (not a reflink)";
        else if (a.st_mtim.tv_sec < b.st_mtim.tv_sec || (a.st_mtim.tv_sec == b.st_mtim.tv_sec && a.st_mtim.tv_nsec < b.st_mtim.tv_nsec))
            why = "older than the original (the original was replaced after the mirror was made)";
        else if (tl == 0 || t0 + tl > (size_t)b.st_size) why = "table range outside the file";
        if (why.empty()) {
            std::vector<std::array<uint64_t, 3>> xa, xb;
            std::string err;
            if (!eg_fiemap(fd, t0, tl, xa, err) || !eg_fiemap(E->egr.fdw[li], t0, tl, xb, err)) why = err;
            else if (xa != xb) why = "the table's extents differ (not a reflink of this file, or the original changed)";
        }
        if (why.empty()) {   // a cheap byte check on top: the header page and 63 pages inside the table
            uint8_t *p = nullptr, *q = nullptr;
            if (posix_memalign((void**)&p, 4096, 4096) != 0 || posix_memalign((void**)&q, 4096, 4096) != 0) why = "no buffer";
            const size_t pa = t0 / 4096, pn = std::max<size_t>(1, (t0 + tl) / 4096 - pa);
            uint64_t x = 0x243f6a8885a308d3ull;
            for (int k = 0; why.empty() && k < 64; k++) {
                x = x * 6364136223846793005ull + 1442695040888963407ull;
                const off_t o = (off_t)((k == 0 ? 0 : pa + (x >> 11) % pn) * 4096);
                const ssize_t r1 = pread(fd, p, 4096, o), r2 = pread(E->egr.fdw[li], q, 4096, o);
                if (r1 <= 0 || r1 != r2) why = std::string("read at ") + std::to_string(o) + " failed" + (r1 < 0 ? std::string(": ") + strerror(errno) : "");
                else if (memcmp(p, q, (size_t)r1) != 0) why = "page at offset " + std::to_string(o) + " differs";
            }
            free(p);
            free(q);
        }
        if (why.empty()) {
            E->egr.fdm[li] = fd;
            E->egr.mst[li] = a;
            logf_("engram: layer %d table also read through the mirror %s (reflink proven by FIEMAP)\n", lay, path.c_str());
        } else {
            if (fd >= 0) close(fd);
            logf_("warning: engram mirror %s for layer %d not used (%s): original file only\n", path.c_str(), lay, why.c_str());
        }
    }
}
