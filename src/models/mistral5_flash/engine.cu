#include <immintrin.h>
// Mistral 5 NemoChonk-Flash engine: load, tensor-parallel forward, P2P-free all-reduce, CPU expert lane.
#include "engine.h"
#include "tier_lane.h"
#include "moe.h"
#include "format_w8.h"
#include "attention.h"
#include "kv_disk.h"
#include <cuda.h>
#include "../../common/json.h"
#include "../../common/load_safetensors.h"
#include "../../common/lookup_host.h"
#include "../../common/drafter_lookup.h"
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <pthread.h>
#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <fstream>
#include <functional>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <sstream>

namespace m5 {
constexpr int ISC_ROWS = 64;  // query rows per indexer-score pass (bounds the scratch)

// Dynamic CUDA VMM driver helper (zero -lcuda link dependency; resolves cuMem* at runtime via CUDA 12.0+ entry points)
struct M5VmmDrv {
    decltype(&cuDeviceGet) dev_get = nullptr;
    decltype(&cuDeviceGetAttribute) dev_attr = nullptr;
    decltype(&cuGetErrorString) err_str = nullptr;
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
static M5VmmDrv& vmm_drv() {
    static M5VmmDrv d = [] {
        M5VmmDrv r;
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
        (void)get("cuGetErrorString", (void**)&r.err_str);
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
static bool m5_vmm_supported(int dev, size_t* out_gran = nullptr) {
    M5VmmDrv& d = vmm_drv();
    if (!d.ok) return false;
    CUdevice cd = 0;
    if (d.dev_get(&cd, dev) != CUDA_SUCCESS) return false;
    int supp = 0;
    if (d.dev_attr(&supp, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, cd) != CUDA_SUCCESS || !supp) return false;
    CUmemAllocationProp p = {};
    p.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    p.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    p.location.id = cd;
    size_t g = 0;
    if (d.gran(&g, &p, CU_MEM_ALLOC_GRANULARITY_MINIMUM) != CUDA_SUCCESS || g == 0) return false;
    if (out_gran) *out_gran = g;
    return true;
}
#define CU(x)                                                                                    \
    do {                                                                                         \
        CUresult r_ = (x);                                                                       \
        if (r_ != CUDA_SUCCESS) {                                                                \
            const char* s_ = "?";                                                                \
            if (vmm_drv().err_str) vmm_drv().err_str(r_, &s_);                                   \
            fprintf(stderr, "[m5] %s failed: %s (%d) (%s:%d)\n", #x, s_, (int)r_, __FILE__, __LINE__); \
            abort();                                                                             \
        }                                                                                        \
    } while (0)
// A reserved virtual range whose physical memory is mapped chunk by chunk from its start (CUDA VMM): the address
// never changes, so kernels and captured graphs keep working while the KV cache grows and the expert pool gives way.
struct VRange {
    CUdeviceptr va = 0;
    size_t reserved = 0, mapped = 0;
    std::vector<CUmemGenericAllocationHandle> h;
    std::vector<size_t> hsz;
};
static CUmemAllocationProp vprop(int dev) {
    CUmemAllocationProp p = {};
    p.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    p.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    p.location.id = dev;
    return p;
}
static size_t vgran(int dev) {
    static size_t g = 0;
    if (!g) { CUmemAllocationProp p = vprop(dev); CU(vmm_drv().gran(&g, &p, CU_MEM_ALLOC_GRANULARITY_MINIMUM)); }
    return g;
}
static void vr_reserve(VRange& v, size_t bytes, int dev) {
    const size_t g = vgran(dev);
    v.reserved = (bytes + g - 1) / g * g;
    CU(vmm_drv().reserve(&v.va, v.reserved, 0, 0, 0));
}
static void vr_grow(VRange& v, size_t bytes, int dev) {
    if (v.mapped + bytes > v.reserved) { fprintf(stderr, "[m5] VMM range full\n"); abort(); }
    CUmemAllocationProp p = vprop(dev);
    CUmemGenericAllocationHandle h;
    CU(vmm_drv().create(&h, bytes, &p, 0));
    CU(vmm_drv().map(v.va + v.mapped, bytes, 0, h, 0));
    CUmemAccessDesc a = {};
    a.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    a.location.id = dev;
    a.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    CU(vmm_drv().access(v.va + v.mapped, bytes, &a, 1));
    v.h.push_back(h);
    v.hsz.push_back(bytes);
    v.mapped += bytes;
}
static void vr_shrink_last(VRange& v) {
    const size_t b = v.hsz.back();
    CU(vmm_drv().unmap(v.va + v.mapped - b, b));
    CU(vmm_drv().release(v.h.back()));
    v.h.pop_back();
    v.hsz.pop_back();
    v.mapped -= b;
}
constexpr int KV_PAGE = 8192;  // positions per KV growth step (K and V pages 4 MB, indexer keys 2 MB per layer)
constexpr int PF_AR_SLOTS = 4;
constexpr size_t PF_AR_STRIPE = 256 * (size_t)D;  // 2.88 MB BF16 / 5.76 MB FP32 per GPU (fits inside CPU L3!)
struct PfBarrier {
    std::atomic<int> cnt{0};
    std::atomic<unsigned> gen{0};
    void wait(int n) {
        const unsigned g = gen.load(std::memory_order_acquire);
        if (cnt.fetch_add(1, std::memory_order_acq_rel) == n - 1) {
            cnt.store(0, std::memory_order_relaxed);
            gen.store(g + 1, std::memory_order_release);
        } else {
            while (gen.load(std::memory_order_acquire) == g) _mm_pause();
        }
    }
};
static double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static int env_i(const char* k, int d) { const char* v = getenv(k); return v && *v ? atoi(v) : d; }
static std::vector<int> env_list(const char* k) {
    std::vector<int> r;
    const char* v = getenv(k);
    if (!v || !*v) return r;
    std::stringstream ss(v);
    std::string it;
    while (std::getline(ss, it, ',')) {
        auto dash = it.find('-');
        if (dash == std::string::npos) r.push_back(atoi(it.c_str()));
        else for (int a = atoi(it.substr(0, dash).c_str()), b = atoi(it.substr(dash + 1).c_str()); a <= b; a++) r.push_back(a);
    }
    return r;
}

struct Rank {
    int dev = 0;
    // Per-rank uneven-capable TP geometry (supports all R in 1..MAXG, including TP=3 on 3x3090)
    int gh0 = 0, gh = 0;          // GDP heads
    int hq0 = 0, hq = 0;          // MQA query heads
    int nf0 = 0, nf = 0;          // Dense FFN hidden rows/cols
    int ns0 = 0, ns = 0;          // Shared MoE hidden rows/cols
    int nl0 = 0, nl = 0;          // Latent up-proj input cols
    int eh0 = 0, ehr = 0;         // Routed expert hidden slice
    size_t exp_off = 0, expr = 0; // Byte offset & size of this rank's slice inside EXPB
    int nv0 = 0, nv = 0;          // LM head vocab slice
    int dc0 = 0, dc = 0, mtp_kc = 0;  // MTP linear input col slice
    bool mtp_split_half = false;  // true for R in {2, 4, 8} (zero-copy split across scb/lnb halves)
    cudaStream_t st = nullptr;
    cublasHandle_t cb = nullptr;
    std::vector<BlockW> bw;
    bf16 *head = nullptr, *fnorm = nullptr;  // head: vocab shard [VOCAB/R, D]
    Q8 qhead;                                // INT8 head (M5_INT8=1)
    bf16* wtmp = nullptr;                    // prefill: BF16 hi/lo of one INT8 matrix
    size_t wtmp_n = 0;
    std::vector<float*> conv, ssm;           // per GDP layer
    std::vector<bf16*> kc, vc, ikc;          // per attention layer
    // activations
    float *streams = nullptr, *part = nullptr, *upd = nullptr, *qkvz = nullptr, *db = nullptr, *co = nullptr, *ldec = nullptr, *beta = nullptr, *go = nullptr;
    float *scf = nullptr, *rlog = nullptr, *rw = nullptr, *xlat = nullptr, *lat = nullptr, *g = nullptr, *qkv = nullptr, *iq = nullptr, *ikw = nullptr, *iwt = nullptr, *isc = nullptr, *logits = nullptr, *bestv = nullptr;
    int *rid = nullptr, *sel = nullptr, *besti = nullptr;
    bf16 *hb_ = nullptr, *scb = nullptr, *yb = nullptr, *fb = nullptr, *ab = nullptr, *latb = nullptr, *ob = nullptr, *lnb = nullptr, *emb = nullptr;
    unsigned* ctr = nullptr;
    unsigned* dseq = nullptr;  // all-reduce sequence (device, advanced by the collectives themselves)
    int* dpos = nullptr;       // position of the forward (device copy of *hpos)
    int* hpos = nullptr;       // pinned
    void* cbws = nullptr;      // cuBLAS workspace (no allocations during capture)
    cudaGraphExec_t gx[4] = {};  // decode graphs (T = 1), by attention mode: dense / sparse, + 2: split (no replicated cache)
    cudaGraphExec_t gv[4][VMAX + 1] = {};  // verify graphs (T = 2..VMAX)
    std::vector<bf16*> rkc, rvc, rikc;  // replicated recent cache [kv_rep][HD | HD | IHD] per attention layer
    float* rpart = nullptr;             // replicated attention partials
    bf16* hfin = nullptr;         // final normed hidden of every row [max_chunk][D] (MTP input)
    float* mx = nullptr;          // MTP residual [max_chunk][D]
    bf16 *mh = nullptr, *hsrc = nullptr, *mnorm_e = nullptr, *mnorm_h = nullptr, *mnorm = nullptr;
    Q8 qmtpl;                     // mtp_linear, this rank's 2*D/R input columns
    bf16* mtpl = nullptr;
    cudaGraphExec_t gm[4][VMAX + 1] = {};
    cudaGraphExec_t gmkv[VMAX + 1] = {};  // KV-only MTP catch-up graphs (ffn=0, for strong lookup hits)
    void* gdp_ws = nullptr;       // prefill-only chunkwise GDP scratch inside K.pfr (0 decode VRAM!)
    size_t gdp_ws_b = 0;
    bf16* hprev = nullptr;          // final hidden row of position Engine::hprev_pos (drafter prefill, first slot)
    std::vector<bf16*> hsnap;       // per snapshot slot: final hidden row of the snapshot's last position
    std::vector<float*> srow, cs_save, cin;  // verify: per GDP layer states after rows 0..T-2, conv window before, conv inputs
    float** rb_tab = nullptr;                // device [5][ngdp]: ssm, srow, conv, cs_save, cin (one-launch rollback)
    std::vector<VRange> kvr;      // dynamic KV: [att layer][K, V, indexer keys]
    VRange poolr;                 // dynamic expert pool
    float *s1 = nullptr, *g1 = nullptr, *s2 = nullptr, *g2 = nullptr;  // split-KV attention exchange buffers
    float* lstat = nullptr;  // logit stats of the head rows [VMAX][4]
    LogitCand* lcand = nullptr;  // top logit candidates per shard [VMAX][LCAND]
    int* lncand = nullptr;       // candidate count per row [VMAX] (overflow if > LCAND)
    std::vector<bf16*> hk, hv;    // RAM tier: host copies of every local K/V row (registered page by page)
    bf16* stage = nullptr;        // RAM tier: [SUBR][ITOPK][2][HD] selected rows older than the ring
    int* nsel = nullptr;
    // unified KV (m5_attn.h)
    std::vector<VRange> ukbr, uvbr;  // [ring | lazy line cache] per attention layer (line cache mapped when L > u_nr)
    std::vector<bf16*> ukb, uvb;     // [ring | line cache][HD] per attention layer
    std::vector<int*> utag;          // line-cache tags per attention layer
    std::vector<VRange> ikrr, iksr;  // indexer keys: replicated (positions < irep), this rank's later positions
    std::vector<bf16*> ikr, iks;
    UkvCtl uctl = {};
    bf16 *uok = nullptr, *uov = nullptr;  // overflow rows of one call [no][HD]
    int* usrc = nullptr;                  // [ARB][ITOPK] row of each selected entry
    char* dslab = nullptr;  // decode activations (Engine::td rows); prefill binds them in pfr, lent from the expert pool
    VRange pfr;
    std::vector<std::vector<float*>> snap;  // [slot][2*ngdp]: conv, ssm copies
    // routed experts on this GPU
    uint8_t* pool = nullptr;      // [nslots][EXPR] resident TP slices
    int* smap = nullptr;          // [nmoe][NE] slot or -1 (identical on all ranks)
    float* act = nullptr;
    void* mws = nullptr;  // tensor-core expert decode workspace (plan, x as BF16, W2 partials, tile counters)
    cudaStream_t pst = nullptr;                      // side stream: the CPU lane's job (rank 0)
    bool pub_open = false;                           // side-stream work not yet joined into st
    cudaEvent_t ev_route = nullptr, ev_pub = nullptr;
    cudaEvent_t ev_cut = nullptr, ev_up = nullptr;  // async admission: compute stream past the smap cut; uploads done         // decode workspace [dec_rows * TOPK][EHR]
    bf16 *w1b = nullptr, *w2b = nullptr, *xg = nullptr, *ab2 = nullptr, *ar_bf = nullptr;
    float *hh = nullptr, *yy = nullptr, *rwd = nullptr;
    int* rowsd = nullptr;
    uint8_t* stg[4] = {};
    cudaStream_t cst = nullptr;
    cudaEvent_t ev_copy[4] = {}, ev_free[4] = {};
    cudaEvent_t ev_d2h[PF_AR_SLOTS] = {}, ev_h2d[PF_AR_SLOTS] = {}, ev_pf_done = nullptr;
    bool pf_h2d_live[PF_AR_SLOTS] = {};
    int xchg_slot = 0;            // double-buffered pf_in/pf_out slot for host-merged top-k prefill exchange
    bool pf_has_cpu_moe = false;  // this layer ran hybrid CPU+GPU tail experts (add e->pf_lat_cpu in ar_lat!)
    double pf_t_moe0 = 0.0;       // r==0 wall-clock start of moe_prefill_gpu for closed-loop hybrid balancing
    int pf_ncold_gpu = 0, pf_nhot_gpu = 0, pf_ncpu_exp = 0;
    float pf_cpu_pred_raw_us = 0.f;
    int *h_ids = nullptr, *h_rows = nullptr;
    int8_t* pfl = nullptr;  // per-pair owner flags (decode)
    std::vector<const uint8_t*> hexp;  // device view of the pinned host experts, per MoE layer
    float *h_wts = nullptr, *h_rw = nullptr;
};

struct Engine {
    Config cfg;
    int R = 1;
    std::vector<int> tp_weights;       // M5_TP_GROUPS weights (default uniform {1,...,1})
    bool tp_uniform = true;
    size_t expr_max = 0;               // max per-rank expert slice bytes
    bool all_vram = false;             // true when 100% of routed experts fit in VRAM
    bool decode_no_cpu = false;        // true when decode CPU lane is disabled (all_vram / --no-cpu-lane / pre-AVX2 / <2 cores / TP>=8+75% VRAM)
    bool p2p = false;                  // true when full-mesh GPU P2P is verified & enabled (M5_NOP2P=1 forces false)
    bool vmm_ok = true;                // runtime CUDA VMM availability across all ranks
    bool w2_col = true;                // M5_W2_COL=1: column-major W2 tiles (zero-skipping CReLU^2 columns in host RAM)
    bool mtp_win = true;               // M5_MTP_WIN=1: windowed MTP attention over last ITOPK=2048 VRAM-ring rows (0 indexer/fill!)
    bool gdp_chunk = true;             // M5_GDP_CHUNK=1: chunkwise-32 parallel TF32/FP32 GDP prefill (0 decode VRAM!)
    bool graph_on = true;              // M5_GRAPH=1: CUDA graph decode/verify/MTP capture & replay (runtime toggle via set_graph_enabled)
    int u_lc_contig = 0;               // largest P where [0..P) are directly mapped at kb[nr+p] (enables dense=3 prefill skip)
    lkb::Hist lk_hist;                 // host-side 4-gram prompt-lookup history (M5_LOOKUP=1, greedy only)
    lkb::LkAdapt lk_adapt;             // per-conversation lookup adaptive backoff
    std::vector<std::vector<int>> snap_hist;  // per snapshot slot: saved token history for lk_hist
    int check_pool = 0;                // M5_CHECK_POOL=1|2 opt-in pool integrity verifier (0 in production)
    double ram_floor_gib = 8.0;        // M5_RAM_FLOOR_GIB: MemAvailable guard floor for archive_pressure()
    std::mutex vram_mu;                // serializes vram_reserve / vram_release C API calls
    size_t vram_hold_bytes = 0;        // active VRAM loan held by vision encoder (protects pool_grow / kv_fit / lend)
    std::mutex arch_mu;                // protects ram_arch list against concurrent probe_cached (m5c_archive_reusable)
    CpuCoreMap cpu_map;
    int admit_core = -1;
    std::vector<Block> blocks;
    int ngdp = 0, natt = 0, nmoe = 0;
    float ro[NS];
    SafeTensors st;
    const bf16* tok_emb = nullptr;
    std::vector<Rank> rk;
    // mapped host memory
    float* hb = nullptr;
    unsigned* fl = nullptr;
    float* hb_dev[MAXG] = {};
    unsigned* fl_dev[MAXG] = {};
    uint4 *ll = nullptr, *bfb = nullptr, *ll_dev[MAXG] = {}, *bfb_dev[MAXG] = {};  // decode all-reduce buffers (glm_ar.cu port)
    uint4 *llf = nullptr, *llf_dev[MAXG] = {};  // FP32 LL lines of the decode latent all-reduce [8][R][2048]
    unsigned *arfl = nullptr, *arfl_dev[MAXG] = {};
    bool ar_dec = true;
    bool pf_ar = true;  // M5_AR_PF: full-duplex pipelined DMA + 24-core AVX2 host all-reduce for prefill (4x less PCIe bytes!)
    bool pf_hybrid = true;  // M5_PF_HYBRID: hybrid CPU+GPU tail-expert prefill using L2/L3-blocked lossless INT16 vpmaddwd!
    bool pf_adaptive = true;  // M5_PF_ADAPT: closed-loop wall-clock feedback so CPU never stalls GPUs on any rig/prompt!
    int pf_cpu_maxn = 48;
    float pf_cpu_tbase = 110.f, pf_cpu_ttok = 14.0f, pf_gpu_texp = 115.f, pf_cpu_maxfrac = 0.30f;
    float pf_cpu_scale = 1.0f, pf_gpu_texp_est = 115.f;  // updated deterministically on r==0 before pf_bar!
    uint16_t* pf_xlat_bf = nullptr;  // pinned [max_chunk][LAT] BF16 latent inputs for CPU hybrid prefill
    float* pf_lat_cpu = nullptr;     // [max_chunk][LAT] FP32 CPU hybrid prefill partial (added in ar_lat on host, 0 extra PCIe!)
    void* pf_in[PF_AR_SLOTS][MAXG] = {};
    void* pf_out[PF_AR_SLOTS] = {};
    PfBarrier pf_bar;
    int ar_cpu = 1;  // M5_AR_CPU: decode latent all-reduce in one block on LL lines with the CPU partial: 1 FP32 payloads, 2 BF16, 0 off
    bool route1 = true;  // M5_ROUTE1: decode routing, expert plan and lane job in one kernel
    int fuse_wide = 1;  // M5_AR_WIDE: wide write inside the BF16 all-reduce kernel: 0 off, 1 one-row forwards, 2 all
    float mtp_cw = 4.f;  // drafter layer count weight in the VRAM expert ranking
    size_t maxn = 0;
    CpuJob* job = nullptr;
    int* h_ids = nullptr;
    float *h_wts = nullptr, *h_xlat = nullptr;
    bf16* h_emb = nullptr;  // pinned staging [max_chunk, D]
    float* h_logits = nullptr;
    CpuLane lane;
    int pos = 0;
    std::atomic<int> live_pos{0};  // updated per chunk during prefill for live :9393 prefill tok/s
    // RAM + NVMe conversation state archive (--archive-gib / --disk-cache / --disk-cache-gb / --disk-eager)
    struct RamArchEntry {
        std::vector<int> toks;
        std::shared_ptr<const std::vector<uint8_t>> blob;
        double last_s = 0.0;
        bool queued_disk = false;
        bool disk_eligible = true;
    };
    double arch_cap_gib = 32.0;
    bool disk_eager = false;
    int disk_eager_min = 65536;
    std::list<RamArchEntry> ram_arch;
    m5_disk::DiskCache disk;
    std::atomic<int> arch_ram_n{0};
    std::atomic<long long> arch_ram_bytes{0};
    std::atomic<long long> arch_saved{0};
    std::atomic<long long> arch_loaded_ram{0};
    std::atomic<long long> arch_loaded_disk{0};
    std::atomic<long long> arch_evicted{0};
    std::atomic<int> arch_last_src{0};  // 0="", 1="snapshot", 2="ram", 3="disk"
    volatile int* abort_flag = nullptr;
    std::string dump_path;
    // TP worker pool
    std::vector<std::thread> workers;
    std::mutex mu;
    std::condition_variable cv, cv_done;
    unsigned long long gen = 0;
    int done = 0;
    bool quit = false;
    std::function<void(int)> fn;
    std::vector<int> snap_pos;
    // expert residency (same on every rank): slot of (layer, expert), owner of each slot, decayed routing counts
    int nslots = 0, dec_rows = 8;
    int vrows = 0, vpos = 0;  // last verify forward: rows, start position
    bool verify_next = false;
    int nb_main = 0;       // main blocks; blocks[nb_main] is the MTP drafter when mtp
    bool mtp = false, mtp_pf = false, draft_steer = true;
    int mtp_lastT = 1;
    size_t vmargin_rt = 160u << 20;  // margin left free once warm (graphs captured)
    int hprev_pos = -1;   // position whose final hidden row is in Rank::hprev (-1: none)
    int hlast_row = 0;    // hfin row of position pos-1 after the last forward / accept
    std::vector<int> snap_hpos;
    float* h_mlogits = nullptr;
    float *h_lstat = nullptr, *h_mlstat = nullptr;  // [R][VMAX][4] / [R][4]: per-shard logit stats (k_logit_stats)
    LogitCand *h_lcand = nullptr, *h_mlcand = nullptr;  // [R][VMAX][LCAND] / [R][LCAND]
    int *h_lncand = nullptr, *h_mlncand = nullptr;      // [R][VMAX] / [R]
    int last_n = 0;
    bool w8 = true;  // INT8 trunk
    bool kv_dyn = true;  // KV mapped as the context grows; the expert pool gives way and takes it back at reset
    int kv_cap = 0, kv_init = KV_PAGE;
    bool kv_split = true;  // KV split by position over the ranks (m5_attn.h)
    int kv_rep = 16384;    // M5_KV_REP: every rank also keeps the first kv_rep positions; attention without host exchange while L <= kv_rep
    int kv_lcap = 0;       // local KV rows mapped per rank
    int kv_pl = KV_PAGE;   // local rows per growth page
    int lds = 0;           // local KV capacity per rank (rows)
    int kv_ring = 0;       // RAM tier (split only): VRAM ring of the last kv_ring local K/V rows, every row in host RAM; 0 = all rows in VRAM
    bool kv_uni = true;    // M5_KV_UNI: unified KV (m5_attn.h) in place of the split / replicated caches
    int u_nr = 4096, u_nc = 65536, u_lognc = 16, u_nc_cur = 0, u_lognc_cur = 0, u_no = 16384, u_irep = 65536, u_fsub = 64;
    int u_rep = 0, u_spl = 0, u_host = 0;  // mapped: replicated key positions, split key rows per rank, registered host positions
    std::vector<int> u_host_segs;          // starting position of each registered host K/V segment (1-to-1 with cudaHostRegister)
    bool u_lc_mapped = false;              // whether any unified KV line-cache tier is currently mapped in VRAM
    int isc_ld = 0;                        // indexer-score row stride
    int td = 8;          // rows of the permanent (decode) activation slab; longer forwards lend a slab from the expert pool
    bool lent = false;
    std::vector<bf16*> uhk, uhv;           // host K/V of every position per attention layer (shared by the ranks)
    size_t vmargin = 512u << 20, pool_chunk = 16u << 20;  // 16 MiB VMM chunk (~5.7 slots) eliminates 64 MiB rounding waste
    float hyst = 1.0f;
    std::string prior_path;
    long tok_since_save = 0;
    std::vector<int> res_slot, slot_owner;
    std::vector<float> counts, counts_slow, counts_pf;  // DualEMA fast/slow + prefill histogram
    std::vector<int> ver_ids, ver_T;                    // deferred verify-row routing IDs until accept()
    bool ver_uncommitted = false;
    bool dual_ema = true;          // M5_DUAL_EMA: DualEMA score = fast + ema_wslow * slow
    float ema_fast = 0.85f;        // M5_EMA_FAST: fast decay per rebalance
    float ema_slow = 0.96f;        // M5_EMA_SLOW: slow decay per rebalance (protects globally hot experts)
    float ema_wslow = 0.50f;       // M5_EMA_WSLOW: slow EMA weight
    float demand_boost = 2.0f;     // M5_DEMAND_BOOST: extra fast-EMA priority for multi-row (m>=2) cold misses
    int admit_prefill = 384;       // M5_ADMIT_PREFILL: cap prefill evictions (prevents 2400-expert short-prompt wipes!)
    int pf_min_hit = 2;            // M5_PF_MIN_HIT: min prefill hits to evict a warm expert when pool is full
    float pf_weight = 16.0f;       // M5_PF_WEIGHT: per-expert cap when blending prefill histogram into DualEMA
    uint8_t* resident = nullptr;  // host bitmap for the CPU lane
    int8_t* h_pfl = nullptr;      // mapped per-pair owner flags for the CPU lane
    int coop = 2;                 // misses per token the GPUs read from host RAM
    long tok_since_rebalance = 0;
    double t_rebalance = 0;
    long admitted = 0;
    std::vector<std::pair<int, int>> pend;  // async admission in flight: (slot, global expert), not in smap yet
    int* h_smap[2] = {};                    // pinned staging of res_slot for the smap copies
    int smap_sel = 0;
    bool admit_async = true;   // M5_ADMIT_ASYNC: uploads on the copy stream while decode goes on
    int bg_bound = 1;          // M5_BG_BOUND: 1 = step-boundary NBIO-2-first bounded batches (zero mid-step PCIe/DDR4 contention), 0 = async overlap
    int mtp_floor = 0;         // M5_MTP_FLOOR: dedicated VRAM slots reserved for MTP layer (0 = off, 384/512 = pinned drafter)
    bool force_logits = false; // copy full VOCAB logits D2H during captured graphs (temp > 0 or --logits-out)
    int rebal_every = 4;       // M5_REBAL_EVERY: decode tokens between rebalances
    int admit_decode = 8;      // M5_ADMIT_DECODE: evictions per decode rebalance (step-boundary bounded)
    float rebal_decay = 0.9f;  // M5_REBAL_DECAY: routing-count decay per decode rebalance
    unsigned long long admit_bytes = 0;
    // M5_ADMIT_BG (default on): decode rebalances planned by a background thread from a snapshot (counts, residency);
    // the main thread only takes the snapshot and applies a finished plan (evictions, smap, uploads) between forwards
    bool adm_bg = true;
    std::thread adm_th;
    std::mutex adm_mu;
    std::condition_variable adm_cv;
    bool adm_req = false, adm_ready = false, adm_quit = false;
    std::vector<float> adm_counts;
    std::vector<int> adm_res, adm_owner;
    int adm_ns = 0, adm_budget = 0;
    std::vector<std::array<int, 3>> adm_out;  // (slot, expert, victim or -1)
    double t_fwd = 0;
    long n_fwd_tok = 0;
};

// ---------- loading ----------
static const TensorInfo& T_(Engine* e, const std::string& n) {
    if (!e->st.has(n)) { fprintf(stderr, "[m5] missing tensor %s\n", n.c_str()); abort(); }
    return e->st.get(n);
}
static float bf2f(const void* p, size_t i) {
    uint16_t b;
    memcpy(&b, (const char*)p + 2 * i, 2);
    uint32_t u = (uint32_t)b << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}
static void* dalloc(size_t n) { void* p; CK(cudaMalloc(&p, n ? n : 16)); return p; }
// rows [r0, r0+nr) of a [N, K] BF16 tensor -> device (optionally appended at dst row offset)
static void up_rows(bf16* dst, const TensorInfo& t, long r0, long nr, cudaStream_t st) {
    const long K = t.shape.size() > 1 ? t.shape[1] : 1;
    CK(cudaMemcpyAsync(dst, t.data + (size_t)r0 * K * 2, (size_t)nr * K * 2, cudaMemcpyHostToDevice, st));
}
// columns [c0, c0+nc) of a [N, K] BF16 tensor -> device [N, nc]
static void up_cols(bf16* dst, const TensorInfo& t, long c0, long nc, cudaStream_t st) {
    const long N = t.shape[0], K = t.shape[1];
    CK(cudaMemcpy2DAsync(dst, nc * 2, t.data + c0 * 2, K * 2, nc * 2, N, cudaMemcpyHostToDevice, st));
}
static bf16* up_all(const TensorInfo& t, cudaStream_t st) {
    bf16* p = (bf16*)dalloc(t.nbytes);
    CK(cudaMemcpyAsync(p, t.data, t.nbytes, cudaMemcpyHostToDevice, st));
    return p;
}
static float* up_f32(const TensorInfo& t, size_t i0, size_t n, cudaStream_t st) {  // BF16 or F32 -> device fp32
    std::vector<float> h(n);
    for (size_t i = 0; i < n; i++) h[i] = t.dtype == "F32" ? ((const float*)t.data)[i0 + i] : bf2f(t.data, i0 + i);
    float* p = (float*)dalloc(n * 4);
    CK(cudaMemcpyAsync(p, h.data(), n * 4, cudaMemcpyHostToDevice, st));
    CK(cudaStreamSynchronize(st));
    return p;
}
static void logits3(Engine* e, const std::string& n, float* out, int kind) {  // 0 read: sigmoid, 1 write: 2 sigmoid, 2 retention
    const TensorInfo& t = T_(e, n);
    for (int i = 0; i < NS; i++) {
        const float x = bf2f(t.data, i);
        out[i] = kind == 0 ? 1.f / (1.f + expf(-x)) : kind == 1 ? 2.f / (1.f + expf(-x)) : 1.f - MAXF / (1.f + expf(x));
    }
}

static bool g_w8mma = true;
static void q8_frag(Q8& q, long N, long Kd, cudaStream_t st) {  // row-major INT8 -> MMA fragment order (rows padded to 16)
    if (!g_w8mma) return;
    int8_t* f = (int8_t*)dalloc((size_t)((N + 15) / 16 * 16) * Kd);
    k_w8_to_frag(q.q, (int)N, (int)Kd, f, st);
    CK(cudaStreamSynchronize(st));
    CK(cudaFree(q.q));
    q.q = f;
    q.frag = true;
}
struct Bump {
    char* base;
    size_t off = 0;
    template <class P> void take(P*& p, size_t n) {
        if (base) p = reinterpret_cast<P*>(base + off);
        off += (n + 255) / 256 * 256;
    }
};
// The forward's row-sized activations for T rows and, for prefill (pf), its scratch (INT8 hi/lo dequant, expert
// dequant), in one slab at base (nullptr: size only). Decode binds a small permanent slab (T = td); a longer forward
// binds a slab lent from the expert pool's tail (lend / unlend), so these ~350 MB hold experts while decoding.
static size_t acts_bind(Engine* e, Rank& K, char* base, size_t T, bool pf) {
    const int gh = K.gh, hq = K.hq;
    const int CC = gh * GK + gh * NHH * GK + gh * NHH * GV, GZ = gh * GV;
    Bump b{base};
    b.take(K.streams, T * NS * D * 4);
    b.take(K.part, T * D * 4);
    b.take(K.upd, T * D * 4);
    b.take(K.qkvz, T * (CC + GZ + gh + gh * NHH) * 4);
    b.take(K.db, T * (gh + gh * NHH) * 4);
    b.take(K.co, T * CC * 4);
    b.take(K.ldec, T * gh * 4);
    b.take(K.beta, T * gh * NHH * 4);
    b.take(K.go, T * gh * GV * 4);
    b.take(K.scf, T * D * 4);
    b.take(K.rlog, T * (NE + LAT) * 4);
    b.take(K.rw, T * TOPK * 4);
    b.take(K.rid, T * TOPK * 4);
    b.take(K.xlat, T * LAT * 4);
    b.take(K.lat, T * LAT * 4);
    b.take(K.g, T * std::max(K.nf, K.ns) * 4);
    b.take(K.qkv, T * (hq * HD + 2 * HD + IHD + IH) * 4);
    b.take(K.iq, T * IH * IHD * 4);
    b.take(K.ikw, T * (IHD + IH) * 4);
    b.take(K.iwt, T * IH * 4);
    b.take(K.isc, std::min<size_t>(T, ISC_ROWS) * (size_t)e->isc_ld * 4);
    b.take(K.sel, T * ITOPK * 4);
    if (e->mtp) {
        b.take(K.mx, T * D * 4);
        b.take(K.hsrc, T * D * 2);
    }
    b.take(K.hb_, T * D * 2);
    b.take(K.scb, T * D * 2);
    b.take(K.yb, T * std::max(GZ, hq * HD) * 2);
    b.take(K.fb, T * D * 2);
    b.take(K.ab, T * std::max({K.nf, K.ns, K.mtp_kc}) * 2);
    b.take(K.latb, T * LAT * 2);
    b.take(K.ob, T * hq * HD * 2);
    b.take(K.lnb, T * D * 2);
    b.take(K.emb, T * D * 2);
    b.take(K.xg, T * LAT * 2);
    const int ehr = K.ehr;
    b.take(K.ab2, T * ehr * 2);
    b.take(K.hh, T * ehr * 4);
    b.take(K.yy, T * LAT * 4);
    b.take(K.rowsd, T * TOPK * 4);
    b.take(K.rwd, T * TOPK * 4);
    if (pf) {
        b.take(K.wtmp, K.wtmp_n * 2);
        b.take(K.w1b, (size_t)ehr * LAT * 2);
        b.take(K.w2b, (size_t)LAT * ehr * 2);
        b.take(K.ar_bf, T * D * 2);
        const size_t gw = e->gdp_chunk ? gdp_chunk_ws_bytes((int)T, K.gh) : 0;
        if (gw > K.wtmp_n * 2) {
            b.take(K.gdp_ws, gw);
            if (base) K.gdp_ws_b = gw;
        } else if (base) {
            K.gdp_ws = K.wtmp;
            K.gdp_ws_b = K.wtmp_n * 2;
        }
    } else if (base) {
        K.wtmp = nullptr;
        K.w1b = nullptr;
        K.w2b = nullptr;
        K.ar_bf = nullptr;
        K.gdp_ws = nullptr;
        K.gdp_ws_b = 0;
    }
    return b.off;
}
static void numa_interleave_range(void* p, size_t len);
static void load_rank(Engine* e, int r) {
    Rank& K = e->rk[r];
    CK(cudaSetDevice(K.dev));
    cudaStream_t st = K.st;
    const int R = e->R, gh = K.gh, hq = K.hq;
    const int GQ = gh * GK, GKR = gh * NHH * GK, GVR = gh * NHH * GV, GZ = gh * GV;
    K.bw.resize(e->blocks.size());
    for (size_t b = 0; b < e->blocks.size(); b++) {
        const Block& B = e->blocks[b];
        BlockW& W = K.bw[b];
        const std::string m = B.mbase + ".";
        W.anorm = up_all(T_(e, m + "attention_norm.weight"), st);
        if (B.mt == 'M') {
            const std::string a = m + "attention.";
            const int h0 = K.gh0;
            W.wqkvz = (bf16*)dalloc((size_t)(GQ + GKR + GVR + GZ + gh + gh * NHH) * D * 2);  // + decay, beta rows
            up_rows(W.wqkvz, T_(e, a + "wq.weight"), (long)h0 * GK, GQ, st);
            up_rows(W.wqkvz + (size_t)GQ * D, T_(e, a + "wk.weight"), (long)h0 * NHH * GK, GKR, st);
            up_rows(W.wqkvz + (size_t)(GQ + GKR) * D, T_(e, a + "wv.weight"), (long)h0 * NHH * GV, GVR, st);
            up_rows(W.wqkvz + (size_t)(GQ + GKR + GVR) * D, T_(e, a + "wo_gate.weight"), (long)h0 * GV, GZ, st);
            up_rows(W.wqkvz + (size_t)(GQ + GKR + GVR + GZ) * D, T_(e, a + "w_decay.weight"), h0, gh, st);
            up_rows(W.wqkvz + (size_t)(GQ + GKR + GVR + GZ + gh) * D, T_(e, a + "w_beta.weight"), (long)h0 * NHH, gh * NHH, st);
            {   // conv taps for the rank channels, fp32 [CC][CONVW]
                std::vector<float> cw((size_t)(GQ + GKR + GVR) * CONVW);
                const TensorInfo& qc = T_(e, a + "q_conv1d.weight");
                const TensorInfo& kc = T_(e, a + "k_conv1d.weight");
                const TensorInfo& vc = T_(e, a + "v_conv1d.weight");
                size_t o = 0;
                for (int i = 0; i < GQ * CONVW; i++) cw[o++] = bf2f(qc.data, (size_t)h0 * GK * CONVW + i);
                for (int i = 0; i < GKR * CONVW; i++) cw[o++] = bf2f(kc.data, (size_t)h0 * NHH * GK * CONVW + i);
                for (int i = 0; i < GVR * CONVW; i++) cw[o++] = bf2f(vc.data, (size_t)h0 * NHH * GV * CONVW + i);
                W.conv = (float*)dalloc(cw.size() * 4);
                CK(cudaMemcpyAsync(W.conv, cw.data(), cw.size() * 4, cudaMemcpyHostToDevice, st));
                CK(cudaStreamSynchronize(st));
            }
            W.alog = up_f32(T_(e, a + "decay.A_log"), h0, gh, st);
            W.dtb = up_f32(T_(e, a + "decay.dt_bias"), h0, gh, st);
            W.onorm = (bf16*)dalloc((size_t)GZ * 2);
            CK(cudaMemcpyAsync(W.onorm, T_(e, a + "o_norm.weight").data + (size_t)h0 * GV * 2, (size_t)GZ * 2, cudaMemcpyHostToDevice, st));
            W.wo = (bf16*)dalloc((size_t)D * GZ * 2);
            up_cols(W.wo, T_(e, a + "wo.weight"), (long)h0 * GV, GZ, st);
        } else {
            const std::string a = m + "attention.";
            const int q0 = K.hq0;
            W.wqkv = (bf16*)dalloc((size_t)(hq * HD + 2 * HD + IHD + IH) * D * 2);  // + indexer key and head-weight rows
            up_rows(W.wqkv, T_(e, a + "wq.weight"), (long)q0 * HD, hq * HD, st);
            up_rows(W.wqkv + (size_t)hq * HD * D, T_(e, a + "wk.weight"), 0, HD, st);
            up_rows(W.wqkv + (size_t)(hq * HD + HD) * D, T_(e, a + "wv.weight"), 0, HD, st);
            W.owo = (bf16*)dalloc((size_t)D * hq * HD * 2);
            up_cols(W.owo, T_(e, a + "wo.weight"), (long)q0 * HD, hq * HD, st);
            const std::string x = a + "indexer.";
            W.iqn_w = up_all(T_(e, x + "q_input_norm.weight"), st);
            W.iqn_b = up_all(T_(e, x + "q_input_norm.bias"), st);
            W.iwq = up_all(T_(e, x + "wq_b.weight"), st);
            up_rows(W.wqkv + (size_t)(hq * HD + 2 * HD) * D, T_(e, x + "wk.weight"), 0, IHD, st);
            up_rows(W.wqkv + (size_t)(hq * HD + 2 * HD + IHD) * D, T_(e, x + "weights_proj.weight"), 0, IH, st);
            W.ikn_w = up_all(T_(e, x + "k_norm.weight"), st);
            W.ikn_b = up_all(T_(e, x + "k_norm.bias"), st);
        }
        if (B.ft) {
            const std::string f = B.fbase + ".";
            W.fnorm = up_all(T_(e, f + "ffn_norm.weight"), st);
            if (B.ft == '-') {
                W.dw1 = (bf16*)dalloc((size_t)K.nf * D * 2);
                up_rows(W.dw1, T_(e, f + "ffn.ffn.w1.weight"), K.nf0, K.nf, st);
                W.dw2 = (bf16*)dalloc((size_t)D * K.nf * 2);
                up_cols(W.dw2, T_(e, f + "ffn.ffn.w2.weight"), K.nf0, K.nf, st);
            } else {
                // router (BF16 weights, FP32 accumulation, as vLLM's fp32-compute gate on the BF16 shortcut) + latent down projection;
                // with the INT8 trunk the gate stays BF16 alone in 'down' and the down projection goes to qdn
                W.down = (bf16*)dalloc((size_t)(NE + LAT) * D * 2);
                up_rows(W.down, T_(e, f + "gate.weight"), 0, NE, st);
                up_rows(W.down + (size_t)NE * D, T_(e, f + "routed_expert_down_proj.weight"), 0, LAT, st);
                W.rbias = up_f32(T_(e, f + "router_biases"), 0, NE, st);
                W.lnorm = up_all(T_(e, f + "routed_expert_norm.weight"), st);
                W.up = (bf16*)dalloc((size_t)D * K.nl * 2);
                up_cols(W.up, T_(e, f + "routed_expert_up_proj.weight"), K.nl0, K.nl, st);
                W.sw1 = (bf16*)dalloc((size_t)K.ns * D * 2);
                up_rows(W.sw1, T_(e, f + "shared_experts.w1.weight"), K.ns0, K.ns, st);
                W.sw2 = (bf16*)dalloc((size_t)D * K.ns * 2);
                up_cols(W.sw2, T_(e, f + "shared_experts.w2.weight"), K.ns0, K.ns, st);
                if (!B.mtp) W.snorm = up_all(T_(e, f + "shortcut_moe_pre_norm.weight"), st);
            }
        }
        CK(cudaStreamSynchronize(st));
        if (e->w8) {
            auto q8 = [&](bf16*& w, Q8& q, long N, long Kd, bool keep = false) {
                if (Kd % W8G != 0) return;  // e.g. R=8: GZ=320, nl=192 stay exact native BF16
                q.q = (int8_t*)dalloc((size_t)N * Kd);
                q.s = (bf16*)dalloc((size_t)N * (Kd / W8G) * 2);
                k_w8_quant(w, (int)N, (int)Kd, q.q, q.s, st);
                CK(cudaStreamSynchronize(st));
                q8_frag(q, N, Kd, st);
                K.wtmp_n = std::max(K.wtmp_n, (size_t)N * Kd);
                if (!keep) { CK(cudaFree(w)); w = nullptr; }
            };
            if (W.wqkvz) q8(W.wqkvz, W.qwqkvz, GQ + GKR + GVR + GZ + gh + gh * NHH, D);
            if (W.wo) q8(W.wo, W.qwo, D, GZ);
            if (W.wqkv) q8(W.wqkv, W.qwqkv, hq * HD + 2 * HD + IHD + IH, D);
            if (W.owo) q8(W.owo, W.qowo, D, hq * HD);
            if (W.iwq) q8(W.iwq, W.qiwq, IH * IHD, D);
            if (W.dw1) q8(W.dw1, W.qdw1, K.nf, D);
            if (W.dw2) q8(W.dw2, W.qdw2, D, K.nf);
            if (W.down) {  // gate rows stay BF16; the latent down projection [LAT, D] goes INT8
                bf16* dn = W.down + (size_t)NE * D;
                q8(dn, W.qdn, LAT, D, true);
                bf16* g = (bf16*)dalloc((size_t)NE * D * 2);
                CK(cudaMemcpyAsync(g, W.down, (size_t)NE * D * 2, cudaMemcpyDeviceToDevice, st));
                CK(cudaStreamSynchronize(st));
                CK(cudaFree(W.down));
                W.down = g;
            }
            if (W.up) q8(W.up, W.qup, D, K.nl);
            if (W.sw1) q8(W.sw1, W.qsw1, K.ns, D);
            if (W.sw2) q8(W.sw2, W.qsw2, D, K.ns);
        }
    }
    if (e->mtp) {
        const int kc = K.mtp_kc;
        K.mtpl = (bf16*)dalloc((size_t)D * kc * 2);
        const TensorInfo& mt = T_(e, "mtp_linear.weight");
        if (K.mtp_split_half) {
            up_cols(K.mtpl, mt, (long)r * kc, kc, st);
        } else {
            // Interleaved per-half shard for R in {1, 3, 5, 6, 7}: cols [dc0..+dc] of emb half + cols [D+dc0..+dc] of h half
            CK(cudaMemcpy2DAsync(K.mtpl, (size_t)kc * 2, mt.data + (size_t)K.dc0 * 2, (size_t)(2 * D) * 2, (size_t)K.dc * 2, D, cudaMemcpyHostToDevice, st));
            CK(cudaMemcpy2DAsync(K.mtpl + K.dc, (size_t)kc * 2, mt.data + (size_t)(D + K.dc0) * 2, (size_t)(2 * D) * 2, (size_t)K.dc * 2, D, cudaMemcpyHostToDevice, st));
        }
        K.mnorm_e = up_all(T_(e, "mtp_norm_e.weight"), st);
        K.mnorm_h = up_all(T_(e, "mtp_norm_h.weight"), st);
        K.mnorm = up_all(T_(e, "mtp_norm.weight"), st);
        CK(cudaStreamSynchronize(st));
        if (e->w8 && kc % W8G == 0) {
            K.qmtpl.q = (int8_t*)dalloc((size_t)D * kc);
            K.qmtpl.s = (bf16*)dalloc((size_t)D * (kc / W8G) * 2);
            k_w8_quant(K.mtpl, D, kc, K.qmtpl.q, K.qmtpl.s, st);
            CK(cudaStreamSynchronize(st));
            q8_frag(K.qmtpl, D, kc, st);
            CK(cudaFree(K.mtpl));
            K.mtpl = nullptr;
            K.wtmp_n = std::max(K.wtmp_n, (size_t)D * kc);
        }
    }
    const int nv = K.nv;
    K.head = (bf16*)dalloc((size_t)nv * D * 2);
    up_rows(K.head, T_(e, "output.weight"), K.nv0, nv, st);
    if (e->w8) {
        CK(cudaStreamSynchronize(st));
        K.qhead.q = (int8_t*)dalloc((size_t)nv * D);
        K.qhead.s = (bf16*)dalloc((size_t)nv * (D / W8G) * 2);
        k_w8_quant(K.head, nv, D, K.qhead.q, K.qhead.s, st);
        CK(cudaStreamSynchronize(st));
        q8_frag(K.qhead, nv, D, st);
        CK(cudaStreamSynchronize(st));
        CK(cudaFree(K.head));
        K.head = nullptr;
    }
    K.fnorm = up_all(T_(e, "norm.weight"), st);
    // state
    const int CC = GQ + GKR + GVR;
    for (int i = 0; i < e->ngdp; i++) {
        K.conv.push_back((float*)dalloc((size_t)(CONVW - 1) * CC * 4));
        K.ssm.push_back((float*)dalloc((size_t)gh * GV * GK * 4));
    }
    for (int i = 0; i < e->natt; i++) {
        if (e->kv_uni) {  // ring mapped now, line cache VMM-mapped lazily when L > u_nr, indexer keys VMM-grown (kv_fit), host K/V shared
            const size_t g = vgran(K.dev);
            const size_t ring_b = ((size_t)e->u_nr * HD * 2 + g - 1) / g * g;
            const size_t lc_b = ((size_t)e->u_nc * HD * 2 + g - 1) / g * g;
            VRange rk_v, rv_v;
            vr_reserve(rk_v, ring_b + lc_b, K.dev);
            vr_reserve(rv_v, ring_b + lc_b, K.dev);
            vr_grow(rk_v, ring_b, K.dev);
            vr_grow(rv_v, ring_b, K.dev);
            K.ukbr.push_back(rk_v);
            K.uvbr.push_back(rv_v);
            K.ukb.push_back((bf16*)rk_v.va);
            K.uvb.push_back((bf16*)rv_v.va);
            int* tg = (int*)dalloc((size_t)e->u_nc * 4);
            CK(cudaMemsetAsync(tg, 0xff, (size_t)e->u_nc * 4, st));
            K.utag.push_back(tg);
            VRange a, b;
            const int rep_res = (std::min(e->u_irep, e->cfg.max_ctx) + 8191) / 8192 * 8192;
            vr_reserve(a, (size_t)rep_res * IHD * 2, K.dev);
            const int splr_fit = e->cfg.max_ctx > e->u_irep
                ? (((e->cfg.max_ctx - e->u_irep + KB * R - 1) / (KB * R) * KB + 8191) / 8192 * 8192)
                : 0;
            const int splr = e->cfg.max_ctx > e->u_irep ? std::max(std::max(0, e->lds - e->u_irep / R), splr_fit) : 0;
            if (splr > 0) vr_reserve(b, (size_t)splr * IHD * 2, K.dev);
            K.ikrr.push_back(a);
            K.iksr.push_back(b);
            K.ikr.push_back((bf16*)a.va);
            K.iks.push_back((bf16*)b.va);
            continue;
        }
        if (e->kv_dyn && e->kv_ring) {  // RAM tier: indexer keys VMM-grown, K/V ring in VRAM, every K/V row in host RAM
            for (int a = 0; a < 3; a++) {
                VRange v;
                if (a == 2) vr_reserve(v, (size_t)e->lds * IHD * 2, K.dev);
                K.kvr.push_back(v);
            }
            K.kc.push_back((bf16*)dalloc((size_t)e->kv_ring * HD * 2));
            K.vc.push_back((bf16*)dalloc((size_t)e->kv_ring * HD * 2));
            K.ikc.push_back((bf16*)K.kvr[3 * i + 2].va);
            for (int a = 0; a < 2; a++) {
                const size_t hnb = (size_t)e->lds * HD * 2;
                void* hp = mmap(nullptr, hnb, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
                if (hp == MAP_FAILED) { fprintf(stderr, "[m5] host KV reserve failed\n"); abort(); }
                numa_interleave_range(hp, hnb);
                (a ? K.hv : K.hk).push_back((bf16*)hp);
            }
        } else if (e->kv_dyn) {  // address space for max_ctx, physical pages mapped by kv_fit
            for (int a = 0; a < 3; a++) {
                VRange v;
                vr_reserve(v, (size_t)(e->kv_split ? e->lds : e->cfg.max_ctx) * (a == 2 ? IHD : HD) * 2, K.dev);
                K.kvr.push_back(v);
            }
            K.kc.push_back((bf16*)K.kvr[3 * i].va);
            K.vc.push_back((bf16*)K.kvr[3 * i + 1].va);
            K.ikc.push_back((bf16*)K.kvr[3 * i + 2].va);
        } else {
            K.kc.push_back((bf16*)dalloc((size_t)e->cfg.max_ctx * HD * 2));
            K.vc.push_back((bf16*)dalloc((size_t)e->cfg.max_ctx * HD * 2));
            K.ikc.push_back((bf16*)dalloc((size_t)e->cfg.max_ctx * IHD * 2));
        }
    }
    // activations: row-sized ones in the slab (acts_bind); these are fixed-size or persist across forwards
    const size_t T = e->cfg.max_chunk;
    const int aw1 = aw1_of(hq);
    if (e->kv_split) {
        K.s1 = (float*)dalloc((size_t)ARB * aw1 * 4);
        K.g1 = (float*)dalloc((size_t)R * ARB * aw1 * 4);
        if (!e->kv_uni) {
            K.s2 = (float*)dalloc((size_t)ARB * AW2 * 4);
            K.g2 = (float*)dalloc((size_t)R * ARB * AW2 * 4);
        }
        K.nsel = (int*)dalloc(ARB * 4);
        if (e->kv_ring) K.stage = (bf16*)dalloc((size_t)SUBR * ITOPK * 2 * HD * 2);
    }
    if (e->kv_uni) {
        K.uok = (bf16*)dalloc((size_t)e->u_no * HD * 2);
        K.uov = (bf16*)dalloc((size_t)e->u_no * HD * 2);
        K.usrc = (int*)dalloc((size_t)ARB * ITOPK * 4);
        K.uctl.claim = (unsigned long long*)dalloc((size_t)e->u_nc * 8);
        K.uctl.ftok = (unsigned*)dalloc((size_t)e->u_nc * 4);
        K.uctl.ov_key = (unsigned long long*)dalloc((size_t)e->u_no * 8);
        unsigned* ctl = (unsigned*)dalloc(16);
        K.uctl.ep = ctl;
        K.uctl.ovc = ctl + 1;
        K.uctl.done = ctl + 2;
        CK(cudaMemsetAsync(K.uctl.claim, 0, (size_t)e->u_nc * 8, st));
        CK(cudaMemsetAsync(K.uctl.ftok, 0, (size_t)e->u_nc * 4, st));
        CK(cudaMemsetAsync(K.uctl.ov_key, 0, (size_t)e->u_no * 8, st));
        CK(cudaMemsetAsync(ctl, 0, 16, st));
        K.rpart = (float*)dalloc(mqa_rep_part_floats(ARB, hq) * 4);
    }
    if (e->kv_split && e->kv_rep > 0) {
        for (int i = 0; i < e->natt; i++) {
            K.rkc.push_back((bf16*)dalloc((size_t)e->kv_rep * HD * 2));
            K.rvc.push_back((bf16*)dalloc((size_t)e->kv_rep * HD * 2));
            K.rikc.push_back((bf16*)dalloc((size_t)e->kv_rep * IHD * 2));
        }
        K.rpart = (float*)dalloc(mqa_rep_part_floats(ARB, hq) * 4);
    }
    K.logits = (float*)dalloc((size_t)nv * 4 * VMAX);
    K.lstat = (float*)dalloc(4 * 4 * VMAX);
    K.lcand = (LogitCand*)dalloc(sizeof(LogitCand) * LCAND * VMAX);
    K.lncand = (int*)dalloc(sizeof(int) * VMAX);
    K.hfin = (bf16*)dalloc((size_t)T * D * 2);
    if (e->mtp) {
        K.mh = (bf16*)dalloc((size_t)D * 2);  // rank_mtp only ever writes 1 row (saves 11-45 MiB/GPU!)
        K.hprev = (bf16*)dalloc((size_t)D * 2);
    }
    for (int i = 0; i < e->ngdp; i++) {
        K.srow.push_back((float*)dalloc((size_t)(VMAX - 1) * gh * GV * GK * 4));
        K.cs_save.push_back((float*)dalloc((size_t)(CONVW - 1) * CC * 4));
        K.cin.push_back((float*)dalloc((size_t)VMAX * CC * 4));
    }
    {
        std::vector<float*> tab;
        for (auto* v : {&K.ssm, &K.srow, &K.conv, &K.cs_save, &K.cin}) for (int i = 0; i < e->ngdp; i++) tab.push_back((*v)[i]);
        K.rb_tab = (float**)dalloc(sizeof(float*) * tab.size());
        CK(cudaMemcpy(K.rb_tab, tab.data(), sizeof(float*) * tab.size(), cudaMemcpyHostToDevice));
    }
    K.bestv = (float*)dalloc(4);
    K.besti = (int*)dalloc(4);
    if (e->kv_dyn) {  // decode slab; the prefill slab's address range, mapped while lent
        K.dslab = (char*)dalloc(acts_bind(e, K, nullptr, (size_t)e->td, false));
        acts_bind(e, K, K.dslab, (size_t)e->td, false);
        const size_t g = vgran(K.dev);
        vr_reserve(K.pfr, (acts_bind(e, K, nullptr, T, true) + g - 1) / g * g, K.dev);
    } else {  // no VMM pool to lend from: one permanent slab for the longest forward
        K.dslab = (char*)dalloc(acts_bind(e, K, nullptr, T, true));
        acts_bind(e, K, K.dslab, T, true);
    }
    K.ctr = (unsigned*)dalloc(64);
    CK(cudaMemset(K.ctr, 0, 64));
    K.dseq = (unsigned*)dalloc(64);
    CK(cudaMemset(K.dseq, 0, 64));
    K.dpos = (int*)dalloc(64);
    CK(cudaHostAlloc((void**)&K.hpos, 64, 0));
    K.cbws = dalloc(4 << 20);  // 4 MiB sufficient for cuBLAS GEMM; saves 28 MiB/GPU (+10 expert slots)
    CB(cublasSetWorkspace(K.cb, K.cbws, 4 << 20));
    CK(cudaStreamSynchronize(st));
}

static void gemm(Rank& K, const bf16* X, int ldx, const bf16* W, int N, int Kd, float* Y, int ldy, int M, float beta = 0.f);
static void pool_run(Engine* e, const std::function<void(int)>& f);
static void numa_interleave_range(void* p, size_t len);
static double mem_avail_gib() {
    std::ifstream f("/proc/meminfo");
    if (!f.good()) return -1.0;
    std::string k;
    unsigned long long kb = 0;
    std::string unit;
    while (f >> k >> kb >> unit) {
        if (k == "MemAvailable:") return (double)kb / (1024.0 * 1024.0);
    }
    return -1.0;
}
// Multi-socket NUMA interleaving helper (zero libnuma dependency via raw SYS_mbind; supports arbitrary node lists)
static void numa_interleave_range(void* p, size_t len) {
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
        while (!c.online_str.empty() && (c.online_str.back() == '\n' || c.online_str.back() == '\r' || c.online_str.back() == ' '))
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
            if (b >= a && a >= 0 && b < 1024)
                for (long n = a; n <= b; n++) nodes.push_back((int)n);
        }
        c.n_nodes = (int)nodes.size();
        if (c.n_nodes <= 1) return c;
        int max_id = 0;
        for (int n : nodes) max_id = std::max(max_id, n);
        const size_t bpw = sizeof(unsigned long) * 8;
        c.mask.assign((size_t)(max_id / (int)bpw + 1), 0UL);
        for (int n : nodes) c.mask[(size_t)n / bpw] |= (1UL << ((size_t)n % bpw));
        c.maxnode = (unsigned long)(max_id + 2);
        c.want = env_i("M5_NUMA_INTERLEAVE", 1) != 0;
        return c;
    }();
    if (cfg.n_nodes <= 1) return;
    static std::atomic<int> logged{0};
    if (!cfg.want) {
        if (logged.exchange(1, std::memory_order_relaxed) == 0)
            fprintf(stderr, "[m5] multi-NUMA host (%d nodes: %s) — auto-interleaving disabled via M5_NUMA_INTERLEAVE=0\n",
                    cfg.n_nodes, cfg.online_str.c_str());
        return;
    }
    if (syscall(SYS_mbind, p, len, 3 /*MPOL_INTERLEAVE*/, cfg.mask.data(), cfg.maxnode, 0UL) == 0) {
        if (logged.exchange(1, std::memory_order_relaxed) == 0)
            fprintf(stderr, "[m5] multi-NUMA host (%d nodes: %s) -> auto-interleaving host expert/KV RAM across all NUMA nodes\n",
                    cfg.n_nodes, cfg.online_str.c_str());
    } else if (logged.exchange(1, std::memory_order_relaxed) == 0) {
        fprintf(stderr, "[m5] WARNING: multi-NUMA host (%d nodes: %s) but SYS_mbind(MPOL_INTERLEAVE) denied (%s); "
                        "run with 'numactl --interleave=all' (bare-metal) or Docker '--cap-add=SYS_NICE' / '--security-opt seccomp=unconfined'\n",
                cfg.n_nodes, cfg.online_str.c_str(), strerror(errno));
    }
#else
    (void)p; (void)len;
#endif
}
static void check_memlock(size_t est_pin_bytes) {
    struct rlimit rl {};
    if (getrlimit(RLIMIT_MEMLOCK, &rl) == 0 && rl.rlim_cur != RLIM_INFINITY && rl.rlim_cur < est_pin_bytes)
        fprintf(stderr, "[m5] WARNING: RLIMIT_MEMLOCK is %.2f GiB (needs ~%.1f GiB pinned host RAM); "
                        "run with '--ulimit memlock=-1' (Docker) or 'ulimit -l unlimited' (bare-metal)\n",
                (double)rl.rlim_cur / (double)(1ULL << 30), (double)est_pin_bytes / (double)(1ULL << 30));
}
static bool probe_and_enable_p2p(Engine* e) {
    if (e->R <= 1) return false;
    if (env_i("M5_NOP2P", 0) != 0) {
        if (e->cfg.verbose) fprintf(stderr, "[m5] P2P: disabled via M5_NOP2P=1 -> host-RAM collectives\n");
        return false;
    }
    for (int i = 0; i < e->R; i++) {
        for (int j = 0; j < e->R; j++) {
            if (i == j) continue;
            int can = 0;
            if (cudaDeviceCanAccessPeer(&can, e->rk[i].dev, e->rk[j].dev) != cudaSuccess || !can) {
                (void)cudaGetLastError();
                if (e->cfg.verbose) fprintf(stderr, "[m5] P2P: unavailable (%d->%d) -> host-RAM collectives\n", e->rk[i].dev, e->rk[j].dev);
                return false;
            }
        }
    }
    std::vector<std::pair<int, int>> enabled;
    for (int i = 0; i < e->R; i++) {
        CK(cudaSetDevice(e->rk[i].dev));
        for (int j = 0; j < e->R; j++) {
            if (i == j) continue;
            cudaError_t err = cudaDeviceEnablePeerAccess(e->rk[j].dev, 0);
            if (err == cudaErrorPeerAccessAlreadyEnabled) {
                (void)cudaGetLastError();
                continue;
            }
            if (err != cudaSuccess) {
                (void)cudaGetLastError();
                for (auto& pr : enabled) {
                    cudaSetDevice(pr.first);
                    cudaDeviceDisablePeerAccess(pr.second);
                }
                (void)cudaGetLastError();
                if (e->cfg.verbose)
                    fprintf(stderr, "[m5] P2P: enable failed mid-way (%d->%d: %s) -> rolled back %zu pairs to host-RAM collectives\n",
                            e->rk[i].dev, e->rk[j].dev, cudaGetErrorString(err), enabled.size());
                return false;
            }
            enabled.emplace_back(e->rk[i].dev, e->rk[j].dev);
        }
    }
    if (e->cfg.verbose) fprintf(stderr, "[m5] P2P: enabled (full mesh across %d GPUs; M5_NOP2P=1 to disable)\n", e->R);
    return true;
}
static void load_experts(Engine* e) {
    // Fast parallel pread + MADV_HUGEPAGE + POSIX_FADV_DONTNEED + NUMA interleave (Hy4 PR #65 pattern):
    // reads experts in file-offset order per shard so NVMe streams sequentially with 0 OS page-cache bloat.
    const double t0 = now_s();
    const size_t est_exp_pin = env_i("M5_GPU_EXPERTS", 1) ? (size_t)e->nmoe * NE * EXPB : 0;
    const size_t est_kv_pin = e->kv_uni ? ((size_t)e->natt * 2 * 32768 * HD * 2) : 0;
    check_memlock(est_exp_pin + est_kv_pin + (512ULL << 20));
    e->lane.layers.resize(e->nmoe);
    const size_t lb = (size_t)NE * EXPB;
    for (int l = 0; l < e->nmoe; l++) {
        void* p = nullptr;
        if (posix_memalign(&p, 2 << 20, lb)) { fprintf(stderr, "[m5] host alloc failed\n"); abort(); }
        madvise(p, lb, MADV_HUGEPAGE);
        numa_interleave_range(p, lb);
        e->lane.layers[l] = (uint8_t*)p;
    }
    std::vector<std::string> base(e->nmoe);
    for (auto& B : e->blocks) if (B.ft == 'E') base[B.moe] = B.fbase;
    struct ExpLoc {
        int l, x;
        int fid[4];
        size_t off[4];
    };
    std::map<std::string, int> file_id;
    std::vector<std::string> file_paths;
    std::vector<ExpLoc> items;
    items.reserve((size_t)e->nmoe * NE);
    bool pread_ok = true;
    auto get_fid = [&](const std::string& fn) {
        auto it = file_id.find(fn);
        if (it != file_id.end()) return it->second;
        int fid = (int)file_paths.size();
        file_id[fn] = fid;
        file_paths.push_back(fn);
        return fid;
    };
    for (int l = 0; l < e->nmoe; l++) {
        for (int x = 0; x < NE; x++) {
            const std::string p = base[l] + ".experts." + std::to_string(x) + ".";
            const TensorInfo& a = T_(e, p + "w1.weight");
            const TensorInfo& b = T_(e, p + "w1.weight_scale");
            const TensorInfo& c = T_(e, p + "w2.weight");
            const TensorInfo& f = T_(e, p + "w2.weight_scale");
            if (a.nbytes != W1Q || b.nbytes != W1S || c.nbytes != W2Q || f.nbytes != W2S) { fprintf(stderr, "[m5] bad expert shape %s\n", p.c_str()); abort(); }
            size_t oa = 0, ob = 0, oc = 0, of = 0;
            std::string fa = e->st.file_of(a.data, &oa), fb = e->st.file_of(b.data, &ob), fc = e->st.file_of(c.data, &oc), ff = e->st.file_of(f.data, &of);
            if (fa.empty() || fb.empty() || fc.empty() || ff.empty()) { pread_ok = false; break; }
            items.push_back({l, x, {get_fid(fa), get_fid(fb), get_fid(fc), get_fid(ff)}, {oa, ob, oc, of}});
        }
        if (!pread_ok) break;
    }
    const int nth = std::max(1, env_i("M5_LOAD_THREADS", 16));
    if (pread_ok) {
        std::vector<int> fds(file_paths.size(), -1);
        for (size_t i = 0; i < file_paths.size(); i++) {
            fds[i] = open(file_paths[i].c_str(), O_RDONLY);
            if (fds[i] < 0) { pread_ok = false; break; }
            posix_fadvise(fds[i], 0, 0, POSIX_FADV_SEQUENTIAL);
        }
        if (pread_ok) {
            std::vector<std::vector<ExpLoc>> by_file(file_paths.size());
            for (const auto& it : items) by_file[it.fid[0]].push_back(it);
            for (auto& vf : by_file) std::sort(vf.begin(), vf.end(), [](const ExpLoc& a, const ExpLoc& b) { return a.off[0] < b.off[0]; });
            // Group into ~8-expert sequential chunks so threads read sequentially within shards (cross-shard tensors read via their own fd)
            struct Chunk { int fid; size_t beg, end; };
            std::vector<Chunk> chunks;
            for (int fid = 0; fid < (int)by_file.size(); fid++)
                for (size_t i = 0; i < by_file[fid].size(); i += 8)
                    chunks.push_back({fid, i, std::min(i + 8, by_file[fid].size())});
            std::atomic<size_t> next_ch{0};
            auto pread_all = [](int fd, void* buf, size_t n, size_t off) {
                uint8_t* p = (uint8_t*)buf;
                while (n > 0) {
                    ssize_t r = pread(fd, p, n, (off_t)off);
                    if (r <= 0) { fprintf(stderr, "[m5] pread failed\n"); abort(); }
                    p += r; off += (size_t)r; n -= (size_t)r;
                }
            };
            auto work = [&]() {
                const int R = e->R;
                std::vector<uint8_t> bw1q(W1Q), bw1s(W1S), bw2q(W2Q), bw2s(W2S);
                const size_t tsz[4] = {W1Q, W1S, W2Q, W2S};
                uint8_t* tbuf[4] = {bw1q.data(), bw1s.data(), bw2q.data(), bw2s.data()};
                for (size_t ci; (ci = next_ch.fetch_add(1)) < chunks.size();) {
                    const Chunk ch = chunks[ci];
                    size_t drop_lo = SIZE_MAX, drop_hi = 0;
                    for (size_t k = ch.beg; k < ch.end; k++) {
                        const ExpLoc& el = by_file[ch.fid][k];
                        for (int ti = 0; ti < 4; ti++) {
                            pread_all(fds[el.fid[ti]], tbuf[ti], tsz[ti], el.off[ti]);
                            if (el.fid[ti] == ch.fid) {
                                drop_lo = std::min(drop_lo, el.off[ti]);
                                drop_hi = std::max(drop_hi, el.off[ti] + tsz[ti]);
                            }
                        }
                        uint8_t* d = e->lane.layers[el.l] + (size_t)el.x * EXPB;
                        for (int s = 0; s < R; s++) {
                            const int eh0 = e->rk[s].eh0, ehr = e->rk[s].ehr;
                            const size_t w1qr = w1qr_of(ehr), w1sr = w1sr_of(ehr), w2qr = w2qr_of(ehr);
                            uint8_t* o = d + e->rk[s].exp_off;
                            memcpy(o, bw1q.data() + (size_t)eh0 * (LAT / 2), w1qr);
                            memcpy(o + w1qr, bw1s.data() + (size_t)eh0 * (LAT / 32), w1sr);
                            if (e->w2_col) {
                                repack_w2_slice_to_col(bw2q.data(), bw2s.data(), eh0, ehr, o + w1qr + w1sr);
                            } else {
                                for (int row = 0; row < LAT; row++) {
                                    memcpy(o + w1qr + w1sr + (size_t)row * (ehr / 2), bw2q.data() + (size_t)row * (EH / 2) + (size_t)eh0 / 2, ehr / 2);
                                    memcpy(o + w1qr + w1sr + w2qr + (size_t)row * (ehr / 32), bw2s.data() + (size_t)row * (EH / 32) + (size_t)eh0 / 32, ehr / 32);
                                }
                            }
                        }
                    }
                    if (drop_hi > drop_lo) posix_fadvise(fds[ch.fid], (off_t)drop_lo, (off_t)(drop_hi - drop_lo), POSIX_FADV_DONTNEED);
                }
            };
            std::vector<std::thread> th;
            for (int i = 0; i < nth; i++) th.emplace_back(work);
            for (auto& t : th) t.join();
        }
        for (int fd : fds) if (fd >= 0) close(fd);
    }
    if (!pread_ok) {
        std::atomic<long> next{0};
        const long total = (long)e->nmoe * NE;
        auto work = [&]() {
            const int R = e->R;
            for (long i; (i = next.fetch_add(1)) < total;) {
                const int l = (int)(i / NE), x = (int)(i % NE);
                uint8_t* d = e->lane.layers[l] + (size_t)x * EXPB;
                const std::string p = base[l] + ".experts." + std::to_string(x) + ".";
                const TensorInfo& a = T_(e, p + "w1.weight");
                const TensorInfo& b = T_(e, p + "w1.weight_scale");
                const TensorInfo& c = T_(e, p + "w2.weight");
                const TensorInfo& f = T_(e, p + "w2.weight_scale");
                for (int s = 0; s < R; s++) {
                    const int eh0 = e->rk[s].eh0, ehr = e->rk[s].ehr;
                    const size_t w1qr = w1qr_of(ehr), w1sr = w1sr_of(ehr), w2qr = w2qr_of(ehr);
                    uint8_t* o = d + e->rk[s].exp_off;
                    memcpy(o, (const uint8_t*)a.data + (size_t)eh0 * (LAT / 2), w1qr);
                    memcpy(o + w1qr, (const uint8_t*)b.data + (size_t)eh0 * (LAT / 32), w1sr);
                    if (e->w2_col) {
                        repack_w2_slice_to_col((const uint8_t*)c.data, (const uint8_t*)f.data, eh0, ehr, o + w1qr + w1sr);
                    } else {
                        for (int row = 0; row < LAT; row++) {
                            memcpy(o + w1qr + w1sr + (size_t)row * (ehr / 2), (const uint8_t*)c.data + (size_t)row * (EH / 2) + (size_t)eh0 / 2, ehr / 2);
                            memcpy(o + w1qr + w1sr + w2qr + (size_t)row * (ehr / 32), (const uint8_t*)f.data + (size_t)row * (EH / 32) + (size_t)eh0 / 32, ehr / 32);
                        }
                    }
                }
            }
        };
        std::vector<std::thread> th;
        for (int i = 0; i < nth; i++) th.emplace_back(work);
        for (auto& t : th) t.join();
    }
    // Drop safetensors mmap page cache for routed experts (keeps trunk cached, 0 page-cache bloat)
    for (int l = 0; l < e->nmoe; l++) e->st.drop_prefix(base[l] + ".experts.");
    if (e->cfg.verbose) fprintf(stderr, "[m5] %d x %d experts in host RAM (%.1f GiB) in %.1fs (%s%s)\n", e->nmoe, NE, (double)e->nmoe * lb / (1 << 30), now_s() - t0, pread_ok ? "pread" : "mmap", e->w2_col ? ", w2_col" : "");
}

static void pool_run(Engine* e, const std::function<void(int)>& f) {
    {
        std::unique_lock<std::mutex> lk(e->mu);
        e->fn = f;
        e->done = 0;
        e->gen++;
    }
    e->cv.notify_all();
    std::unique_lock<std::mutex> lk(e->mu);
    e->cv_done.wait(lk, [&] { return e->done == e->R; });
}
static void pool_worker(Engine* e, int r, int core) {
    if (core >= 0) {
        cpu_set_t cs;
        CPU_ZERO(&cs);
        CPU_SET(core, &cs);
        pthread_setaffinity_np(pthread_self(), sizeof(cs), &cs);
    }
    CK(cudaSetDevice(e->rk[r].dev));
    unsigned long long seen = 0;
    while (true) {
        std::function<void(int)> f;
        {
            std::unique_lock<std::mutex> lk(e->mu);
            e->cv.wait(lk, [&] { return e->quit || e->gen != seen; });
            if (e->quit) return;
            seen = e->gen;
            f = e->fn;
        }
        f(r);
        {
            std::unique_lock<std::mutex> lk(e->mu);
            e->done++;
        }
        e->cv_done.notify_all();
    }
}


// the 4 copies of upload_slice as batch operations (one cudaMemcpy3DBatchAsync for many slices)
static void slice_ops(Engine* e, int r, int layer, int x, uint8_t* dst, std::vector<cudaMemcpy3DBatchOp>& ops) {
    const uint8_t* E = e->lane.layers[layer] + (size_t)x * EXPB;
    auto op = [&](const uint8_t* s, size_t sp, uint8_t* d, size_t dp, size_t w, size_t h) {
        cudaMemcpy3DBatchOp o{};
        o.src.type = cudaMemcpyOperandTypePointer;
        o.src.op.ptr.ptr = const_cast<uint8_t*>(s);
        o.src.op.ptr.rowLength = h > 1 ? sp : 0;
        o.dst.type = cudaMemcpyOperandTypePointer;
        o.dst.op.ptr.ptr = d;
        o.dst.op.ptr.rowLength = h > 1 ? dp : 0;
        o.extent = make_cudaExtent(w, h, 1);
        o.srcAccessOrder = cudaMemcpySrcAccessOrderStream;
        o.flags = cudaMemcpyFlagPreferOverlapWithCompute;
        ops.push_back(o);
    };
    const Rank& K = e->rk[r];
    op(E + K.exp_off, 0, dst, 0, K.expr, 1);  // the rank's slice is contiguous in host RAM
}
// copy the rank's TP slice of (layer, expert) from pinned host RAM into dst (a VRAM slot or a staging buffer)
static void upload_slice(Engine* e, int r, int layer, int x, uint8_t* dst, cudaStream_t st) {
    const Rank& K = e->rk[r];
    const uint8_t* E = e->lane.layers[layer] + (size_t)x * EXPB;
    CK(cudaMemcpyAsync(dst, E + K.exp_off, K.expr, cudaMemcpyHostToDevice, st));
}
// Re-choose the resident experts over all layers at once: the nslots (layer, expert) pairs with the largest decayed
// routing counts (every layer routes TOPK experts per token, so counts compare across layers). Free slots are filled
// without limit; replacing a resident pair needs a count larger by the hysteresis factor and is limited by 'budget'.
// res_slot -> every rank's device smap, on its compute stream (pinned staging, two alternating buffers)
static void smap_push(Engine* e) {
    const size_t n = e->res_slot.size();
    if (!e->h_smap[0])
        for (int i = 0; i < 2; i++) CK(cudaHostAlloc((void**)&e->h_smap[i], n * 4, cudaHostAllocPortable));
    int* h = e->h_smap[e->smap_sel ^= 1];
    memcpy(h, e->res_slot.data(), n * 4);
    pool_run(e, [&](int r) { CK(cudaMemcpyAsync(e->rk[r].smap, h, n * 4, cudaMemcpyHostToDevice, e->rk[r].st)); });
}
// Commit a finished async admission batch (smap and the lane's bitmap); with wait, block until its uploads are done.
// Returns false while a batch is still uploading.
// Opt-in pool integrity verifier (M5_CHECK_POOL=1: full slot tables + 32-slot byte check; =2: all slots byte check).
// Zero runtime overhead when M5_CHECK_POOL=0 (production default).
static void verify_pool_integrity(Engine* e, const char* tag) {
    if (!e || e->check_pool <= 0 || e->nslots <= 0) return;
    int struct_errs = 0, dslot_mis = 0, byte_mis = 0;
    const int N = e->nmoe * NE;
    if ((int)e->slot_owner.size() != e->nslots) struct_errs++;
    int res_cnt = 0;
    std::vector<int> sample_slots;
    for (int s = 0; s < std::min(e->nslots, (int)e->slot_owner.size()); s++) {
        const int g = e->slot_owner[s];
        if (g < -1 || g >= N) { struct_errs++; continue; }
        if (g >= 0) {
            res_cnt++;
            if (e->res_slot[g] != s || !e->resident[g]) struct_errs++;
            if (e->check_pool >= 2 || (int)sample_slots.size() < 32) sample_slots.push_back(s);
        }
    }
    int res_cnt2 = 0;
    for (int g = 0; g < N; g++) {
        const int s = e->res_slot[g];
        if (s < -1 || s >= e->nslots) { struct_errs++; continue; }
        if (s >= 0) {
            res_cnt2++;
            if (e->slot_owner[s] != g || !e->resident[g]) struct_errs++;
        } else if (e->resident[g]) {
            struct_errs++;
        }
    }
    if (res_cnt != res_cnt2) struct_errs++;
    std::vector<int> h_dev_smap(N);
    for (int r = 0; r < e->R; r++) {
        Rank& K = e->rk[r];
        CK(cudaSetDevice(K.dev));
        CK(cudaStreamSynchronize(K.st));
        if (e->kv_dyn && K.poolr.mapped < (size_t)e->nslots * K.expr) struct_errs++;
        CK(cudaMemcpy(h_dev_smap.data(), K.smap, sizeof(int) * (size_t)N, cudaMemcpyDeviceToHost));
        for (int g = 0; g < N; g++) if (h_dev_smap[g] != e->res_slot[g]) dslot_mis++;
        if (!sample_slots.empty() && K.pool && K.stg[0] && K.stg[1]) {
            std::vector<uint8_t> got(K.expr), expect(K.expr);
            for (int s : sample_slots) {
                const int g = e->slot_owner[s];
                if (g < 0) continue;
                const uint8_t* hsrc = e->lane.layers[g / NE] + (size_t)(g % NE) * EXPB + K.exp_off;
                CK(cudaMemcpy(got.data(), K.pool + (size_t)s * K.expr, K.expr, cudaMemcpyDeviceToHost));
                if (moe_frag()) {
                    CK(cudaMemcpyAsync(K.stg[0], hsrc, K.expr, cudaMemcpyHostToDevice, K.st));
                    k_moe_relayout(K.stg[0], K.stg[1], K.ehr, K.st);
                    CK(cudaMemcpyAsync(expect.data(), K.stg[1], K.expr, cudaMemcpyDeviceToHost, K.st));
                    CK(cudaStreamSynchronize(K.st));
                    if (memcmp(got.data(), expect.data(), K.expr) != 0) byte_mis++;
                } else {
                    if (memcmp(got.data(), hsrc, K.expr) != 0) byte_mis++;
                }
            }
        }
    }
    fprintf(stderr, "[m5-pool-chk] %s: nslots=%d resident=%d checked=%zu struct_errs=%d dslot_mis=%d byte_mis=%d\n",
            tag, e->nslots, res_cnt, sample_slots.size(), struct_errs, dslot_mis, byte_mis);
    if (struct_errs || dslot_mis || byte_mis) {
        fprintf(stderr, "[m5-pool-chk] FATAL pool corruption detected at %s\n", tag);
        abort();
    }
}
static bool admit_poll(Engine* e, bool wait) {
    if (e->pend.empty()) return true;
    for (int r = 0; r < e->R; r++) {
        Rank& K = e->rk[r];
        CK(cudaSetDevice(K.dev));
        if (wait) CK(cudaEventSynchronize(K.ev_up));
        else {
            const cudaError_t q = cudaEventQuery(K.ev_up);
            if (q == cudaErrorNotReady) return false;
            CK(q);
        }
    }
    for (auto& mv : e->pend) {
        e->res_slot[mv.second] = mv.first;
        e->resident[mv.second] = 1;
    }
    e->admitted += (long)e->pend.size();
    e->pend.clear();
    smap_push(e);
    if (e->check_pool > 0) verify_pool_integrity(e, "admit_poll");
    return true;
}
// Combine DualEMA fast + slow scores into a single ranking vector
static std::vector<float> build_scores(const Engine* e) {
    std::vector<float> wc(e->counts);
    if (e->dual_ema && e->counts_slow.size() == wc.size()) {
        const float ws = e->ema_wslow;
        for (size_t i = 0; i < wc.size(); i++) wc[i] += ws * e->counts_slow[i];
    }
    return wc;
}
// The rebalance plan from a snapshot (scores, residency): (slot, expert, victim or -1) per upload, best first.
// Supports dedicated MTP floor (M5_MTP_FLOOR), optional min_pf_hits filter for prefill evictions, and lower-slot placement for hot experts.
static void adm_plan(const Engine* e, std::vector<float>& wc, const std::vector<int>& res_slot, const std::vector<int>& slot_owner, int ns, int budget,
                     std::vector<std::array<int, 3>>& plan, const std::vector<float>* pf_hits = nullptr, int pf_min_hit = 0) {
    const int N = e->nmoe * NE;
    const int mtp_base = (e->nmoe - 1) * NE;
    const int mtp_fl = (e->mtp && e->mtp_floor > 0) ? std::min({e->mtp_floor, NE, ns}) : 0;
    if (e->mtp && e->mtp_cw != 1.f && mtp_fl == 0)
        for (int i = mtp_base; i < N; i++) wc[i] *= e->mtp_cw;
    const float* c = wc.data();
    const float hyst = e->hyst;
    auto hi = [&](int a, int b) { return c[a] > c[b] || (c[a] == c[b] && a < b); };
    std::vector<char> want(N, 0);
    std::vector<int> missing, victims, freeslots;
    if (mtp_fl > 0) {
        std::vector<int> mord(NE);
        for (int i = 0; i < NE; i++) mord[i] = mtp_base + i;
        if (mtp_fl < NE) std::nth_element(mord.begin(), mord.begin() + mtp_fl, mord.end(), hi);
        for (int i = 0; i < mtp_fl; i++) {
            const int g = mord[i];
            want[g] = 1;
            if (res_slot[g] < 0 && (mtp_fl == NE || c[g] > 0)) missing.push_back(g);
        }
        const int main_ns = ns - mtp_fl;
        if (main_ns > 0 && mtp_base > 0) {
            std::vector<int> ord(mtp_base);
            for (int i = 0; i < mtp_base; i++) ord[i] = i;
            if (main_ns < mtp_base) std::nth_element(ord.begin(), ord.begin() + main_ns, ord.end(), hi);
            for (int i = 0; i < std::min(main_ns, mtp_base); i++) {
                const int g = ord[i];
                want[g] = 1;
                if (res_slot[g] < 0 && c[g] > 0) missing.push_back(g);
            }
        }
    } else {
        std::vector<int> ord(N);
        for (int i = 0; i < N; i++) ord[i] = i;
        std::nth_element(ord.begin(), ord.begin() + ns, ord.end(), hi);
        for (int i = 0; i < ns; i++) {
            const int g = ord[i];
            want[g] = 1;
            if (res_slot[g] < 0 && c[g] > 0) missing.push_back(g);
        }
    }
    // Sort missing: MTP floor first (0 overlap!), then hottest descending
    std::sort(missing.begin(), missing.end(), [&](int a, int b) {
        const bool ma = mtp_fl > 0 && a >= mtp_base, mb = mtp_fl > 0 && b >= mtp_base;
        if (ma != mb) return ma;
        return hi(a, b);
    });
    // Sort free slots ascending so hotter experts fill lower slots (away from lend() pool_shrink tail)
    for (int s = 0; s < ns && s < (int)slot_owner.size(); s++) if (slot_owner[s] < 0) freeslots.push_back(s);
    for (int g = 0; g < N; g++) if (res_slot[g] >= 0 && !want[g]) victims.push_back(g);
    std::sort(victims.begin(), victims.end(), [&](int a, int b) { return c[a] < c[b] || (c[a] == c[b] && a > b); });
    size_t vi = 0, fi = 0;
    int evictions = 0;
    for (int g : missing) {
        if (fi < freeslots.size()) { plan.push_back({freeslots[fi++], g, -1}); continue; }
        if (evictions >= budget || vi >= victims.size()) break;
        if (pf_hits && pf_min_hit > 0 && (*pf_hits)[g] < (float)pf_min_hit) continue;
        const int v = victims[vi];
        const bool force_mtp = mtp_fl > 0 && g >= mtp_base && v < mtp_base;
        if (!force_mtp && !(c[g] > c[v] * hyst)) break;
        vi++;
        evictions++;
        plan.push_back({res_slot[v], g, v});
    }
}
// Apply a plan to the current residency (moves that went stale are skipped): evictions, smap, uploads on the copy stream.
// In M5_BG_BOUND=1 mode (default), launches NBIO-2 ranks (1, 3) first and commits at the step boundary so H2D DMA never
// contends with active MoE PCIe all-reduces, drafter AR, or CPU lane DDR4 reads!
static void adm_apply(Engine* e, const std::vector<std::array<int, 3>>& plan, bool async) {
    std::vector<std::pair<int, int>> moves;  // (slot, global expert)
    int evictions = 0;
    for (const auto& m : plan) {
        const int slot = m[0], g = m[1], v = m[2];
        if (slot < 0 || slot >= e->nslots || e->res_slot[g] >= 0) continue;
        if (v >= 0) {
            if (e->res_slot[v] != slot) continue;
            e->res_slot[v] = -1;
            e->resident[v] = 0;
            evictions++;
        } else if (e->slot_owner[slot] >= 0) continue;
        e->slot_owner[slot] = g;
        moves.emplace_back(slot, g);
    }
    if (moves.empty()) return;
    const bool sync_bound = !async || (e->bg_bound > 0);
    if (!sync_bound) smap_push(e);  // async mode: victims must leave smap before their slots are overwritten
    // NBIO-2-first launch order on 4-GPU rigs (ranks 1, 3 share NBIO-2 @ 13 GB/s each; start them first!)
    auto run_rank_upload = [&](int r) {
        Rank& K = e->rk[r];
        CK(cudaSetDevice(K.dev));
        if (!sync_bound) {
            CK(cudaEventRecord(K.ev_cut, K.st));
            CK(cudaStreamWaitEvent(K.cst, K.ev_cut, 0));
        }
        std::vector<cudaMemcpy3DBatchOp> ops;
        for (size_t g0 = 0; g0 < moves.size(); g0 += 4) {
            const int n = (int)std::min<size_t>(4, moves.size() - g0);
            const uint8_t* srcs[4];
            uint8_t* slots[4];
            ops.clear();
            const size_t expr = K.expr;
            for (int i = 0; i < n; i++) {
                const auto& mv = moves[g0 + i];
                slots[i] = K.pool + (size_t)mv.first * expr;
                srcs[i] = K.stg[i];
                slice_ops(e, r, mv.second / NE, mv.second % NE, moe_frag() ? K.stg[i] : slots[i], ops);
            }
            CK(cudaMemcpy3DBatchAsync(ops.size(), ops.data(), 0, K.cst));
            if (moe_frag()) k_moe_relayout_n(srcs, slots, n, K.ehr, K.cst);
        }
        CK(cudaEventRecord(K.ev_up, K.cst));
    };
    if (sync_bound && e->R == 4) {
        // Stagger NBIO-2 ranks (1, 3) immediately, then NBIO-3/0 (0, 2)
        const int order[4] = {1, 3, 0, 2};
        for (int r : order) run_rank_upload(r);
    } else {
        pool_run(e, run_rank_upload);
    }
    e->admit_bytes += (unsigned long long)moves.size() * EXPB;
    e->pend = moves;
    if (sync_bound) admit_poll(e, true);  // finishes at boundary -> 0 dead slots, 0 mid-step PCIe/DDR4 contention!
    if (e->cfg.verbose > 1) fprintf(stderr, "[m5] rebalance: %zu uploads (%d evictions)%s\n", moves.size(), evictions, sync_bound ? " bound-sync" : " queued");
}
static void rebalance(Engine* e, int budget, bool async, const std::vector<float>* pf_hits = nullptr, int pf_min_hit = 0) {
    if (e->nslots <= 0) return;
    if (!admit_poll(e, !async)) return;  // the previous batch is still uploading: next time
    const double t0 = now_s();
    std::vector<float> wc = build_scores(e);
    std::vector<std::array<int, 3>> plan;
    adm_plan(e, wc, e->res_slot, e->slot_owner, e->nslots, budget, plan, pf_hits, pf_min_hit);
    adm_apply(e, plan, async);
    e->t_rebalance += now_s() - t0;
}
static void adm_main(Engine* e) {
    const int core = getenv("M5_ADMIT_CORE") ? atoi(getenv("M5_ADMIT_CORE")) : e->admit_core;
    if (core >= 0) pin_current_thread(core);
    std::unique_lock<std::mutex> lk(e->adm_mu);
    for (;;) {
        e->adm_cv.wait(lk, [&] { return e->adm_req || e->adm_quit; });
        if (e->adm_quit) return;
        std::vector<float> wc = std::move(e->adm_counts);
        std::vector<int> res = std::move(e->adm_res), own = std::move(e->adm_owner);
        const int ns = e->adm_ns, budget = e->adm_budget;
        lk.unlock();
        std::vector<std::array<int, 3>> plan;
        adm_plan(e, wc, res, own, ns, budget, plan);
        lk.lock();
        e->adm_out = std::move(plan);
        e->adm_ready = true;
        e->adm_req = false;
    }
}
// decode: apply a finished background plan (once the previous uploads are committed); request = snapshot for the next
static void rebalance_bg(Engine* e, bool request) {
    if (e->nslots <= 0) return;
    if (!e->pend.empty() && !admit_poll(e, false)) return;
    const double t0 = now_s();
    std::vector<std::array<int, 3>> plan;
    bool have = false;
    {
        std::lock_guard<std::mutex> lk(e->adm_mu);
        if (e->adm_ready) { plan = std::move(e->adm_out); e->adm_ready = false; have = true; }
    }
    if (have) adm_apply(e, plan, e->admit_async);
    if (request) {
        bool queued = false;
        {
            std::lock_guard<std::mutex> lk(e->adm_mu);
            if (!e->adm_req && !e->adm_ready) {
                e->adm_counts = build_scores(e);
                e->adm_res = e->res_slot;
                e->adm_owner = e->slot_owner;
                e->adm_ns = e->nslots;
                e->adm_budget = e->admit_decode;
                e->adm_req = true;
                queued = true;
            }
        }
        if (queued) e->adm_cv.notify_one();
    }
    e->t_rebalance += now_s() - t0;
}
// Routing popularity persisted across restarts (M5_ROUTE_PRIOR=file): the cache starts warm with the expert mix of
// earlier sessions instead of filling from the first prompt.
static void prior_save(Engine* e) {
    if (e->prior_path.empty()) return;
    const std::string tmp = e->prior_path + ".tmp";
    FILE* f = fopen(tmp.c_str(), "wb");
    if (!f) return;
    const int hdr[2] = {e->nmoe, NE};
    bool ok = fwrite(hdr, 4, 2, f) == 2 && fwrite(e->counts.data(), 4, e->counts.size(), f) == e->counts.size();
    ok = (fclose(f) == 0) && ok;
    if (ok) rename(tmp.c_str(), e->prior_path.c_str());
}
static void prior_load(Engine* e) {
    if (e->prior_path.empty()) return;
    FILE* f = fopen(e->prior_path.c_str(), "rb");
    if (!f) return;
    int hdr[2] = {0, 0};
    std::vector<float> c(e->counts.size());
    // a prior saved without the MTP layer (one MoE layer fewer) still seeds the main layers
    const bool ok = fread(hdr, 4, 2, f) == 2 && hdr[0] > 0 && hdr[0] <= e->nmoe && hdr[1] == NE &&
                    fread(c.data(), 4, (size_t)hdr[0] * NE, f) == (size_t)hdr[0] * NE;
    fclose(f);
    if (!ok) return;
    double s = 0;
    for (float v : c) s += v;
    if (s <= 0) return;
    e->counts = c;
    e->counts_slow = c;
    rebalance(e, 1 << 30, false);
    if (e->cfg.verbose) fprintf(stderr, "[m5] routing prior %s: %d experts resident at start\n", e->prior_path.c_str(), (int)e->admitted);
}
static void decay_counts(Engine* e, float f_fast, float f_slow = -1.f) {
    for (auto& c : e->counts) c *= f_fast;
    if (e->dual_ema && !e->counts_slow.empty()) {
        const float fs = f_slow >= 0.f ? f_slow : e->ema_slow;
        for (auto& c : e->counts_slow) c *= fs;
    }
}
// Commit accepted verify rows [0..keep) into DualEMA counts (+ demand_boost for multi-row cold misses!)
static void commit_verify_counts(Engine* e, int keep) {
    if (!e->ver_uncommitted || e->counts.empty()) return;
    e->ver_uncommitted = false;
    const int nmain = e->mtp ? e->nmoe - 1 : e->nmoe;
    const float boost = e->demand_boost;
    for (int l = 0; l < nmain; l++) {
        const int T = e->ver_T[l];
        const int kr = std::min(keep, T);
        if (kr <= 0) continue;
        const int* ids = e->ver_ids.data() + (size_t)l * VMAX * TOPK;
        int hit_cnt[NE] = {};
        int touched[VMAX * TOPK];
        int nt = 0;
        for (int t = 0; t < kr; t++) {
            for (int k = 0; k < TOPK; k++) {
                const int ex = ids[t * TOPK + k];
                const size_t gi = (size_t)l * NE + ex;
                e->counts[gi] += 1.f;
                e->counts_slow[gi] += 1.f;
                if (boost > 0.f && e->res_slot[gi] < 0) {
                    if (hit_cnt[ex] == 0) touched[nt++] = ex;
                    hit_cnt[ex]++;
                }
            }
        }
        if (boost > 0.f) {
            for (int i = 0; i < nt; i++) {
                const int ex = touched[i];
                if (hit_cnt[ex] >= 2) e->counts[(size_t)l * NE + ex] += boost;
            }
        }
        e->ver_T[l] = 0;
    }
}

static void setup_experts_gpu(Engine* e) {
    // pin the host expert RAM for DMA, then give every GPU the same number of VRAM slots
    const double t0 = now_s();
    for (int l = 0; l < e->nmoe; l++) CK(cudaHostRegister(e->lane.layers[l], (size_t)NE * EXPB, cudaHostRegisterPortable | cudaHostRegisterMapped));
    const double t1 = now_s();
    const size_t T = e->cfg.max_chunk;
    const size_t expr_max = e->expr_max;
    pool_run(e, [&](int r) {
        Rank& K = e->rk[r];
        K.smap = (int*)dalloc(sizeof(int) * e->nmoe * NE);
        CK(cudaMemsetAsync(K.smap, 0xff, sizeof(int) * e->nmoe * NE, K.st));
        K.act = (float*)dalloc(sizeof(float) * e->dec_rows * TOPK * K.ehr);
        if (moe_frag()) {
            K.mws = dalloc(moe_ws_bytes());
            CK(cudaMemsetAsync(K.mws, 0, moe_ws_bytes(), K.st));
        }
        CK(cudaEventCreateWithFlags(&K.ev_cut, cudaEventDisableTiming));
        CK(cudaStreamCreateWithFlags(&K.pst, cudaStreamNonBlocking));
        CK(cudaEventCreateWithFlags(&K.ev_route, cudaEventDisableTiming));
        CK(cudaEventCreateWithFlags(&K.ev_pub, cudaEventDisableTiming));
        CK(cudaEventCreateWithFlags(&K.ev_up, cudaEventDisableTiming));
        K.pfl = (int8_t*)dalloc(e->dec_rows * TOPK);
        for (int l = 0; l < e->nmoe; l++) { void* dp = nullptr; CK(cudaHostGetDevicePointer(&dp, e->lane.layers[l], 0)); K.hexp.push_back((const uint8_t*)dp); }
        for (int i = 0; i < 4; i++) {
            K.stg[i] = (uint8_t*)dalloc(K.expr);
            CK(cudaEventCreateWithFlags(&K.ev_copy[i], cudaEventDisableTiming));
            CK(cudaEventCreateWithFlags(&K.ev_free[i], cudaEventDisableTiming));
        }
        CK(cudaHostAlloc((void**)&K.h_ids, T * TOPK * 4, 0));
        CK(cudaHostAlloc((void**)&K.h_wts, T * TOPK * 4, 0));
        CK(cudaHostAlloc((void**)&K.h_rows, T * TOPK * 4, 0));
        CK(cudaHostAlloc((void**)&K.h_rw, T * TOPK * 4, 0));
        CK(cudaStreamSynchronize(K.st));
    });
    const size_t margin = e->vmargin;
    long ns = (long)e->nmoe * NE;
    for (int r = 0; r < e->R; r++) {
        CK(cudaSetDevice(e->rk[r].dev));
        size_t fr, tot;
        CK(cudaMemGetInfo(&fr, &tot));
        const long nsr = fr > margin ? (long)((fr - margin) / e->rk[r].expr) : 0;
        ns = std::min(ns, nsr);
    }
    if (const char* v = getenv("M5_SLOTS")) ns = std::min<long>(ns, atol(v));
    if (e->kv_dyn) {
        // Reserve generous virtual address space (VA costs 0 physical VRAM!) per rank proportional to K.expr
        // so pool_grow() after runtime margin shrink & lazy KV unmapping always fits (including heterogeneous M5_TP_GROUPS).
        const size_t kvb = e->kv_uni ? ((size_t)e->u_rep + e->u_spl) * e->natt * IHD * 2 : (size_t)e->kv_lcap * e->natt * (2 * HD + IHD) * 2;
        const size_t extra_va = kvb + (e->vmargin > e->vmargin_rt ? e->vmargin - e->vmargin_rt : 0) + (512ULL << 20);
        const size_t CH = e->pool_chunk;
        long ns_cap = (long)e->nmoe * NE;
        for (int r = 0; r < e->R; r++) {
            const size_t er = e->rk[r].expr;
            const size_t res_slots = (size_t)std::min<long>((long)e->nmoe * NE, ns + (long)(extra_va / er) + 16);
            const size_t res = (res_slots * er + CH - 1) / CH * CH;
            const size_t nch = std::min(res / CH, (size_t)ns * er / CH);
            ns_cap = std::min<long>(ns_cap, (long)(nch * CH / er));
        }
        e->nslots = (int)std::max<long>(0, ns_cap);
        pool_run(e, [&](int r) {
            Rank& K = e->rk[r];
            const size_t er = K.expr;
            const size_t res_slots = (size_t)std::min<long>((long)e->nmoe * NE, ns + (long)(extra_va / er) + 16);
            const size_t res = std::max(CH, (res_slots * er + CH - 1) / CH * CH);
            const size_t need_b = (size_t)e->nslots * er;
            const size_t nch = std::min(res / CH, (need_b + CH - 1) / CH);
            vr_reserve(K.poolr, res, K.dev);
            for (size_t i = 0; i < nch; i++) vr_grow(K.poolr, CH, K.dev);
            K.pool = (uint8_t*)K.poolr.va;
        });
    } else {
        ns = ns / e->nmoe * e->nmoe;
        e->nslots = (int)ns;
        pool_run(e, [&](int r) {
            Rank& K = e->rk[r];
            if (e->nslots) K.pool = (uint8_t*)dalloc((size_t)e->nslots * K.expr);
        });
    }
    e->res_slot.assign((size_t)e->nmoe * NE, -1);
    e->slot_owner.assign(e->nslots, -1);
    e->counts.assign((size_t)e->nmoe * NE, 0.f);
    e->counts_slow.assign((size_t)e->nmoe * NE, 0.f);
    e->counts_pf.assign((size_t)e->nmoe * NE, 0.f);
    e->ver_ids.assign((size_t)e->nmoe * VMAX * TOPK, 0);
    e->ver_T.assign(e->nmoe, 0);
    CK(cudaHostAlloc((void**)&e->resident, (size_t)e->nmoe * NE, 0));
    CK(cudaHostAlloc((void**)&e->h_pfl, e->dec_rows * TOPK, cudaHostAllocMapped | cudaHostAllocPortable));
    e->coop = env_i("M5_COOP", 0);
    e->admit_async = env_i("M5_ADMIT_ASYNC", 1) != 0;
    e->bg_bound = env_i("M5_BG_BOUND", 0);  // async decode admission (16/4) hides rebalance latency (prefill stays sync & capped at 384!)
    e->mtp_floor = env_i("M5_MTP_FLOOR", 0);
    e->rebal_every = std::max(1, env_i("M5_REBAL_EVERY", 4));
    e->admit_decode = env_i("M5_ADMIT_DECODE", e->bg_bound ? 12 : 16);
    e->adm_bg = env_i("M5_ADMIT_BG", 1) != 0;
    e->dual_ema = env_i("M5_DUAL_EMA", 1) != 0;
    if (const char* v = getenv("M5_EMA_FAST")) e->ema_fast = (float)atof(v);
    if (const char* v = getenv("M5_EMA_SLOW")) e->ema_slow = (float)atof(v);
    if (const char* v = getenv("M5_EMA_WSLOW")) e->ema_wslow = (float)atof(v);
    if (const char* v = getenv("M5_DEMAND_BOOST")) e->demand_boost = (float)atof(v);
    e->admit_prefill = env_i("M5_ADMIT_PREFILL", 384);
    e->pf_min_hit = env_i("M5_PF_MIN_HIT", 2);
    if (const char* v = getenv("M5_PF_WEIGHT")) e->pf_weight = (float)atof(v);
    if (e->adm_bg) e->adm_th = std::thread(adm_main, e);
    if (const char* d = getenv("M5_REBAL_DECAY")) e->rebal_decay = (float)atof(d);
    if (moe_frag() && e->coop) {
        fprintf(stderr, "[m5] M5_COOP reads slice-layout experts from host RAM: needs M5_MOE_FRAG=0; coop off\n");
        e->coop = 0;
    }
    if (const char* h = getenv("M5_REBAL_HYST")) e->hyst = (float)atof(h);
    if (const char* pp = getenv("M5_ROUTE_PRIOR")) e->prior_path = pp;
    memset(e->resident, 0, (size_t)e->nmoe * NE);
    if (e->cfg.verbose)
        fprintf(stderr, "[m5] experts: host RAM pinned in %.1fs; %d VRAM slots per GPU (%d per layer, %.1f%% of experts, %.2f GiB/GPU; KV mapped for %d positions)\n", t1 - t0,
                e->nslots, e->nslots / std::max(e->nmoe, 1), 100.0 * e->nslots / ((double)e->nmoe * NE), (double)e->nslots * expr_max / (1 << 30), e->kv_cap);
}

// GPU prefill of the routed experts of one MoE block: every expert the chunk uses, resident slices from VRAM,
// the rest streamed from pinned host RAM through a 4-deep staging ring. Writes this rank's latent partial.
static void moe_prefill_gpu(Engine* e, Rank& K, int r, int layer, int T) {
    CK(cudaMemcpyAsync(K.h_ids, K.rid, (size_t)T * TOPK * 4, cudaMemcpyDeviceToHost, K.st));
    CK(cudaMemcpyAsync(K.h_wts, K.rw, (size_t)T * TOPK * 4, cudaMemcpyDeviceToHost, K.st));
    CK(cudaStreamSynchronize(K.st));
    std::vector<int> cnt(NE, 0), off(NE + 1, 0);
    for (int i = 0; i < T * TOPK; i++) cnt[K.h_ids[i]]++;
    if (r == 0 && !e->counts_pf.empty()) {
        float* cpf = e->counts_pf.data() + (size_t)layer * NE;
        for (int x = 0; x < NE; x++) if (cnt[x]) cpf[x] += (float)cnt[x];
    }
    for (int x = 0; x < NE; x++) off[x + 1] = off[x] + cnt[x];
    std::vector<int> fill(off.begin(), off.end() - 1);
    for (int i = 0; i < T * TOPK; i++) {
        const int x = K.h_ids[i], p = fill[x]++;
        K.h_rows[p] = i / TOPK;
        K.h_rw[p] = K.h_wts[i];
    }
    CK(cudaMemcpyAsync(K.rowsd, K.h_rows, (size_t)T * TOPK * 4, cudaMemcpyHostToDevice, K.st));
    CK(cudaMemcpyAsync(K.rwd, K.h_rw, (size_t)T * TOPK * 4, cudaMemcpyHostToDevice, K.st));
    CK(cudaMemsetAsync(K.lat, 0, (size_t)T * LAT * 4, K.st));
    std::vector<int> gpu_used, cold_all, cpu_exps;
    gpu_used.reserve(NE);
    cold_all.reserve(NE);
    for (int x = 0; x < NE; x++) {
        if (!cnt[x]) continue;
        if (e->res_slot[(size_t)layer * NE + x] >= 0) gpu_used.push_back(x);
        else cold_all.push_back(x);
    }
    // Deterministic closed-loop makespan split (identical on all R ranks!): offload smallest-n tail cold experts to idle
    // CPU AVX2 cores in parallel with GPU PCIe, targeting t_cpu <= 0.80 * t_gpu so CPU NEVER stalls GPUs on any rig/prompt!
    const int nhot_gpu = (int)gpu_used.size();
    float t_cpu_raw = 0.f;
    if (e->pf_hybrid && (e->pf_ar || e->R == 1) && e->pf_xlat_bf && e->pf_lat_cpu && T >= 64 && !cold_all.empty()) {
        std::sort(cold_all.begin(), cold_all.end(), [&](int a, int b) {
            return cnt[a] < cnt[b] || (cnt[a] == cnt[b] && a < b);
        });
        const float gpu_texp = e->pf_adaptive ? e->pf_gpu_texp_est : e->pf_gpu_texp;
        const float cpu_scale = e->pf_adaptive ? e->pf_cpu_scale : 1.0f;
        const int max_cpu = (int)(cold_all.size() * e->pf_cpu_maxfrac);
        float t_gpu = (float)nhot_gpu * 15.f + (float)cold_all.size() * gpu_texp;
        size_t split = 0;
        while (split < cold_all.size() && (int)split < max_cpu) {
            const int n = cnt[cold_all[split]];
            if (n > e->pf_cpu_maxn) break;
            const float dt_raw = e->pf_cpu_tbase + e->pf_cpu_ttok * (float)n;
            if ((t_cpu_raw + dt_raw) * cpu_scale > 0.80f * (t_gpu - gpu_texp)) break;
            t_cpu_raw += dt_raw;
            t_gpu -= gpu_texp;
            split++;
        }
        if (split > 0) {
            cpu_exps.assign(cold_all.begin(), cold_all.begin() + split);
            for (size_t i = split; i < cold_all.size(); i++) gpu_used.push_back(cold_all[i]);
        } else {
            for (int x : cold_all) gpu_used.push_back(x);
        }
    } else {
        for (int x : cold_all) gpu_used.push_back(x);
    }
    K.pf_has_cpu_moe = !cpu_exps.empty();
    if (r == 0) {
        K.pf_nhot_gpu = nhot_gpu;
        K.pf_ncold_gpu = (int)cold_all.size() - (int)cpu_exps.size();
        K.pf_ncpu_exp = (int)cpu_exps.size();
        K.pf_cpu_pred_raw_us = t_cpu_raw;
    }
    if (K.pf_has_cpu_moe && r == 0) {
        // Pack xlat [T][LAT] FP32 -> BF16 (24 MB at T=8192 -> ~0.9 ms on Rank 0) and wake CPU lane threads immediately!
        k_f32_to_bf(K.xlat, T * LAT, K.xg, K.st);
        CK(cudaMemcpyAsync(e->pf_xlat_bf, K.xg, (size_t)T * LAT * 2, cudaMemcpyDeviceToHost, K.st));
        CK(cudaStreamSynchronize(K.st));
        K.pf_t_moe0 = now_s();
        e->lane.start_pf_moe(layer, T, e->pf_xlat_bf, e->pf_lat_cpu, std::move(cpu_exps), off, K.h_rows, K.h_rw);
    } else if (r == 0) {
        K.pf_t_moe0 = now_s();
    }
    const auto& used = gpu_used;
    // VRAM-resident experts are already placed first in gpu_used while K.cst prefills staging ring stg[0..3] with cold experts!
    std::vector<int> stage_of(used.size(), -1);
    size_t issued = 0;
    int ring = 0, inflight = 0;
    auto issue = [&](size_t u) {
        const int x = used[u];
        if (e->res_slot[(size_t)layer * NE + x] >= 0) return;
        const int b = ring++ & 3;
        CK(cudaStreamWaitEvent(K.cst, K.ev_free[b], 0));
        upload_slice(e, r, layer, x, K.stg[b], K.cst);
        CK(cudaEventRecord(K.ev_copy[b], K.cst));
        stage_of[u] = b;
        inflight++;
    };
    const int ehr = K.ehr;
    const size_t expr = K.expr;
    for (size_t u = 0; u < used.size(); u++) {
        while (issued < used.size() && (issued <= u || inflight < 3)) issue(issued++);
        const int x = used[u];
        const int slot = e->res_slot[(size_t)layer * NE + x];
        const uint8_t* src;
        if (slot >= 0) src = K.pool + (size_t)slot * expr;
        else {
            CK(cudaStreamWaitEvent(K.st, K.ev_copy[stage_of[u]], 0));
            src = K.stg[stage_of[u]];
            inflight--;
        }
        k_moe_dequant(src, K.w1b, K.w2b, ehr, K.st, slot >= 0 && moe_frag());
        if (slot < 0) CK(cudaEventRecord(K.ev_free[stage_of[u]], K.st));
        const int n = cnt[x];
        k_gather_rows_bf(K.xlat, K.rowsd + off[x], n, K.xg, K.st);
        gemm(K, K.xg, LAT, K.w1b, ehr, LAT, K.hh, ehr, n);
        k_crelu2_bf(K.hh, n * ehr, K.ab2, K.st);
        gemm(K, K.ab2, ehr, K.w2b, LAT, ehr, K.yy, LAT, n);
        k_scatter_add(K.yy, K.rowsd + off[x], K.rwd + off[x], n, K.lat, K.st);
    }
}

static void kv_fit(Engine* e, int need, bool allow_lc = true);
Engine* create(const Config& cfg) {
    const double t0 = now_s();
    Engine* e = new Engine();
    e->cfg = cfg;
    int ndev = 0;
    CK(cudaGetDeviceCount(&ndev));
    std::vector<int> devs = cfg.devices;
    if (devs.empty()) devs = env_list("M5_DEVICES");
    if (devs.empty()) {
        const int n = cfg.ngpu > 0 ? std::min(cfg.ngpu, ndev) : ndev;
        for (int i = 0; i < n; i++) devs.push_back(i);
    } else if (cfg.ngpu > 0 && (int)devs.size() > cfg.ngpu) {
        devs.resize(cfg.ngpu);
    }
    e->R = (int)devs.size();
    const int R = e->R;
    if (R < 1 || R > MAXG) {
        fprintf(stderr, "[m5] unsupported TP GPU count %d (supported: 1..%d)\n", R, MAXG);
        abort();
    }
    // Parse optional heterogeneous TP weights (M5_TP_GROUPS=4,4,2,2)
    e->tp_weights.assign(R, 1);
    e->tp_uniform = true;
    if (const char* gs = getenv("M5_TP_GROUPS"); gs && *gs) {
        std::vector<int> w;
        std::stringstream gss(gs);
        std::string tok;
        while (std::getline(gss, tok, ',')) if (!tok.empty()) w.push_back(atoi(tok.c_str()));
        bool ok = ((int)w.size() == R);
        for (int v : w) if (v <= 0) ok = false;
        if (ok) {
            e->tp_weights = w;
            for (int i = 1; i < R; i++) if (w[i] != w[0]) { e->tp_uniform = false; break; }
            if (cfg.verbose && !e->tp_uniform) fprintf(stderr, "[m5] heterogeneous TP groups enabled: M5_TP_GROUPS=%s\n", gs);
        } else {
            fprintf(stderr, "[m5] WARNING: ignoring invalid M5_TP_GROUPS=%s (expected %d positive integers)\n", gs, R);
        }
    }
    // Runtime CUDA VMM support check (zero -lcuda; graceful cudaMalloc fallback if driver/container lacks VMM)
    e->vmm_ok = true;
    for (int d : devs) {
        CK(cudaSetDevice(d));
        if (!m5_vmm_supported(d)) {
            e->vmm_ok = false;
            fprintf(stderr, "[m5] note: CUDA VMM unavailable on device %d -> falling back to static cudaMalloc\n", d);
            break;
        }
    }
    e->check_pool = env_i("M5_CHECK_POOL", 0);
    if (const char* v = getenv("M5_RAM_FLOOR_GIB"); v && *v) e->ram_floor_gib = std::max(0.0, atof(v));
    e->w8 = env_i("M5_INT8", 1) != 0;
    e->w2_col = env_i("M5_W2_COL", 1) != 0;
    e->mtp_win = env_i("M5_MTP_WIN", 1) != 0;
    e->gdp_chunk = env_i("M5_GDP_CHUNK", 1) != 0;
    e->graph_on = env_i("M5_GRAPH", 1) != 0;
    k_moe_set_w2_col(e->w2_col);
    e->lane.w2_col = e->w2_col;
    e->kv_dyn = e->vmm_ok && (env_i("M5_KV_DYNAMIC", 1) != 0);
    e->kv_split = env_i("M5_KV_SPLIT", 1) != 0;
    e->kv_rep = env_i("M5_KV_REP", 16384);
    std::string kv_ram_mode = cfg.kv_ram.empty() ? "auto" : cfg.kv_ram;
    if (const char* v = getenv("M5_KV_RAM"); v && *v) kv_ram_mode = v;
    if (kv_ram_mode == "vram") {
        if ((R == 1 || (e->tp_uniform && (NHQ % R == 0))) && e->kv_dyn) {
            e->kv_uni = false;
            if (cfg.verbose) fprintf(stderr, "[m5] --kv-ram vram: using pure VRAM split VMM KV cache\n");
        } else {
            e->kv_uni = e->kv_split && e->kv_dyn && env_i("M5_KV_UNI", 1) != 0;
            if (cfg.verbose) fprintf(stderr, "[m5] note: --kv-ram vram requires uniform NHQ%%R==0 + VMM; keeping unified KV\n");
        }
    } else {
        e->kv_uni = e->kv_split && e->kv_dyn && env_i("M5_KV_UNI", 1) != 0;
    }
    if (!e->kv_uni && (!e->tp_uniform || (NHQ % R != 0))) e->kv_split = false;
    if (e->kv_split) {
        e->lds = (cfg.max_ctx + KB * R - 1) / (KB * R) * KB;
        e->kv_pl = 8192;  // local rows per page: K, V 4 MB, indexer keys 2 MB per layer
        e->lds = (e->lds + e->kv_pl - 1) / e->kv_pl * e->kv_pl;
        e->kv_init = e->kv_pl * R;
        e->kv_ring = (kv_ram_mode == "vram") ? 0 : (env_i("M5_KV_HOST", 1) ? env_i("M5_KV_RING", 8192) : 0);
    } else {
        e->lds = cfg.max_ctx;
    }
    e->isc_ld = e->lds;
    if (e->kv_uni) {
        e->kv_ring = 0;
        e->kv_rep = 0;
        e->u_nr = std::max(env_i("M5_KV_URING", 4096), ITOPK + 2 * VMAX);
        int lg = 14;  // default max line-cache tier 65536 (832 MiB when >32K; lazily tiered 0 -> 16K -> 32K -> 64K!)
        const int lc_req = env_i("M5_KV_LCACHE", 65536);
        while (lg > 8 && (1 << lg) > lc_req) lg--;
        while ((1 << (lg + 1)) <= lc_req && lg < 20) lg++;
        e->u_lognc = lg;
        e->u_nc = 1 << lg;
        e->u_nc_cur = 0;
        e->u_lognc_cur = 0;
        e->u_no = std::max(env_i("M5_KV_OVF", 16384), 64);
        // Align u_irep to lcm(8192, KB*R) so both 8192-pos VMM pages and per-rank split offset (u_irep/R) are exact for all R=1..8!
        auto gcd_i = [](int a, int b) { while (b) { int t = a % b; a = b; b = t; } return a; };
        const int irep_align = (8192 / gcd_i(8192, KB * R)) * (KB * R);
        const int irep_req = std::max(env_i("M5_KV_IREP", 65536), ITOPK);
        e->u_irep = (R == 1) ? cfg.max_ctx : std::max(irep_align, ((irep_req + irep_align / 2) / irep_align) * irep_align);
        e->u_fsub = std::min(std::max(env_i("M5_KV_FSUB", 64), VMAX), ARB);
        e->isc_ld = std::max(e->lds, std::min(e->u_irep, cfg.max_ctx));
        e->kv_init = 8192;
        fprintf(stderr, "[m5] unified KV: ring %d, max line cache %d (tiered lazy), overflow %d rows/layer; indexer keys replicated below %d\n", e->u_nr, e->u_nc,
                e->u_no, e->u_irep);
    }
    e->td = std::max(VMAX, std::min(8, env_i("M5_DEC_ROWS", 8)));
    e->vmargin = (size_t)env_i("M5_VRAM_MARGIN_MB", 512) << 20;
    e->vmargin_rt = (size_t)env_i("M5_VRAM_RT_MARGIN_MB", 160) << 20;
    // params.json
    std::ifstream pf(cfg.model_dir + "/params.json");
    std::stringstream ss;
    ss << pf.rdbuf();
    Json P = Json::parse(ss.str());
    if (P["dim"].i() != D || P["n_heads"].i() != NHQ || P["head_dim"].i() != HD || P["n_kv_heads"].i() != 1 || P["vocab_size"].i() != VOCAB ||
        P["gdp"]["n_qk_heads"].i() != GH || P["gdp"]["num_householder"].i() != NHH || P["moe"]["num_experts"].i() != NE ||
        P["moe"]["expert_latent_dim"].i() != LAT || P["moe"]["expert_hidden_dim"].i() != EH || P["dsa"]["topk"].i() != ITOPK) {
        fprintf(stderr, "[m5] params.json does not match the compiled NemoChonk-Flash geometry\n");
        abort();
    }
    const std::string pat = P["hybrid_layer_pattern"].str;
    for (int i = 0; i < (int)pat.size(); i++) {
        const char c = pat[i];
        if (c == 'M' || c == '*') {
            Block B;
            B.msub = i; B.mt = c; B.mbase = "layers." + std::to_string(i);
            if (c == 'M') B.gdp = e->ngdp++; else B.att = e->natt++;
            e->blocks.push_back(B);
        } else {
            Block& B = e->blocks.back();
            B.fsub = i; B.ft = c;
            B.fbase = c == '-' ? "layers." + std::to_string(i) : B.mbase;  // MoE weights live under the mixer index
            if (c == 'E') B.moe = e->nmoe++;
        }
    }
    e->nb_main = (int)e->blocks.size();
    // checkpoint
    for (int i = 1; i <= 64; i++) {
        char fn[128];
        snprintf(fn, sizeof fn, "/consolidated-%05d-of-00013.safetensors", i);
        std::ifstream t(cfg.model_dir + fn);
        if (!t.good()) break;
        e->st.open(cfg.model_dir + fn);
    }
    e->mtp = env_i("M5_MTP", 1) && e->st.has("mtp_linear.weight");
    e->draft_steer = env_i("M5_DRAFT_STEER", 0) != 0;
    g_w8mma = env_i("M5_W8_MMA", 1) != 0;
    k_w8_set_v2(env_i("M5_W8_MMA2", 1) != 0);
    if (const char* v = getenv("M5_MTP_COUNT_W")) e->mtp_cw = (float)atof(v);
    if (e->mtp) {
        Block B;
        B.mt = '*'; B.ft = 'E'; B.mtp = true;
        B.mbase = B.fbase = "mtp_layers.0";
        B.att = e->natt++;
        B.moe = e->nmoe++;
        e->blocks.push_back(B);
    }
    for (auto& B : e->blocks) {
        if (B.mtp) continue;
        logits3(e, B.mbase + ".attention_connection.reader.read_logit", B.a_read, 0);
        logits3(e, B.mbase + ".attention_connection.writer.write_logit", B.a_wr, 1);
        logits3(e, B.mbase + ".attention_connection.writer.discount.retention_logit", B.a_ret, 2);
        if (B.ft) {
            logits3(e, B.fbase + ".ffn_connection.reader.read_logit", B.f_read, 0);
            logits3(e, B.fbase + ".ffn_connection.writer.write_logit", B.f_wr, 1);
            logits3(e, B.fbase + ".ffn_connection.writer.discount.retention_logit", B.f_ret, 2);
        }
        if (B.ft == 'E') logits3(e, B.fbase + ".shortcut_moe_reader.read_logit", B.s_read, 0);
    }
    logits3(e, "wide_residual_readout.read_logit", e->ro, 0);
    e->tok_emb = (const bf16*)T_(e, "tok_embeddings.weight").data;
    // mapped host buffers
    e->pf_ar = env_i("M5_AR_PF", 1) != 0;
    e->pf_hybrid = env_i("M5_PF_HYBRID", 1) != 0;
    e->pf_adaptive = env_i("M5_PF_ADAPT", 1) != 0;
    e->pf_cpu_maxn = env_i("M5_PF_CPU_MAXN", 48);
    if (const char* v = getenv("M5_PF_CPU_TBASE")) e->pf_cpu_tbase = (float)atof(v);
    if (const char* v = getenv("M5_PF_CPU_TTOK")) e->pf_cpu_ttok = (float)atof(v);
    if (const char* v = getenv("M5_PF_GPU_TEXP")) e->pf_gpu_texp = (float)atof(v);
    if (const char* v = getenv("M5_PF_CPU_MAXFRAC")) e->pf_cpu_maxfrac = (float)atof(v);
    e->pf_gpu_texp_est = e->pf_gpu_texp;
    // When pipelined host-DMA allreduce handles T > VMAX, cap e->hb to 2048 rows so --chunk 8192/16384 needs minimal pinned RAM!
    e->maxn = (size_t)(e->pf_ar ? std::min(cfg.max_chunk, 2048) : cfg.max_chunk) * D;
    CK(cudaHostAlloc((void**)&e->hb, sizeof(float) * 2 * (R + 1) * e->maxn, cudaHostAllocMapped | cudaHostAllocPortable));
    if (e->pf_ar && R > 1) {
        for (int s = 0; s < PF_AR_SLOTS; s++) {
            for (int r = 0; r < R; r++) CK(cudaHostAlloc(&e->pf_in[s][r], PF_AR_STRIPE * 4, cudaHostAllocPortable));
            CK(cudaHostAlloc(&e->pf_out[s], PF_AR_STRIPE * 4, cudaHostAllocPortable));
        }
    }
    if (e->pf_hybrid && (e->pf_ar || R == 1)) {
        CK(cudaHostAlloc((void**)&e->pf_xlat_bf, sizeof(uint16_t) * (size_t)cfg.max_chunk * LAT, cudaHostAllocPortable));
        if (posix_memalign((void**)&e->pf_lat_cpu, 64, sizeof(float) * (size_t)cfg.max_chunk * LAT)) abort();
    }
    CK(cudaHostAlloc((void**)&e->fl, 4096, cudaHostAllocMapped | cudaHostAllocPortable));
    memset(e->fl, 0, 4096);
    e->ar_dec = env_i("M5_AR_BF16", 1) != 0;
    e->ar_cpu = env_i("M5_AR_CPU", 1);
    e->fuse_wide = env_i("M5_AR_WIDE", 1);
    e->route1 = env_i("M5_ROUTE1", 1) != 0;
    e->rk.resize(R);
    for (int r = 0; r < R; r++) e->rk[r].dev = devs[r];
    e->p2p = probe_and_enable_p2p(e);
    if (e->p2p) {
        CK(cudaSetDevice(e->rk[0].dev));
        CK(cudaMalloc((void**)&e->ll, sizeof(uint4) * 8 * R * 1024));
        CK(cudaMemset(e->ll, 0, sizeof(uint4) * 8 * R * 1024));
        CK(cudaMalloc((void**)&e->bfb, sizeof(uint4) * 8 * R * (VMAX * D / 8)));
        CK(cudaMalloc((void**)&e->llf, sizeof(uint4) * 8 * R * 2048));
        CK(cudaMemset(e->llf, 0, sizeof(uint4) * 8 * R * 2048));
        CK(cudaMalloc((void**)&e->arfl, sizeof(unsigned) * 8 * R * 16));
        CK(cudaMemset(e->arfl, 0, sizeof(unsigned) * 8 * R * 16));
    } else {
        CK(cudaHostAlloc((void**)&e->ll, sizeof(uint4) * 8 * R * 1024, cudaHostAllocMapped | cudaHostAllocPortable));
        memset(e->ll, 0, sizeof(uint4) * 8 * R * 1024);
        CK(cudaHostAlloc((void**)&e->bfb, sizeof(uint4) * 8 * R * (VMAX * D / 8), cudaHostAllocMapped | cudaHostAllocPortable));
        CK(cudaHostAlloc((void**)&e->llf, sizeof(uint4) * 8 * R * 2048, cudaHostAllocMapped | cudaHostAllocPortable));
        memset(e->llf, 0, sizeof(uint4) * 8 * R * 2048);
        CK(cudaHostAlloc((void**)&e->arfl, sizeof(unsigned) * 8 * R * 16, cudaHostAllocMapped | cudaHostAllocPortable));
        memset(e->arfl, 0, sizeof(unsigned) * 8 * R * 16);
    }
    CK(cudaHostAlloc((void**)&e->job, 4096, cudaHostAllocMapped | cudaHostAllocPortable));
    memset((void*)e->job, 0, 4096);
    CK(cudaHostAlloc((void**)&e->h_ids, sizeof(int) * cfg.max_chunk * TOPK, cudaHostAllocMapped | cudaHostAllocPortable));
    CK(cudaHostAlloc((void**)&e->h_wts, sizeof(float) * cfg.max_chunk * TOPK, cudaHostAllocMapped | cudaHostAllocPortable));
    CK(cudaHostAlloc((void**)&e->h_xlat, sizeof(float) * cfg.max_chunk * LAT, cudaHostAllocMapped | cudaHostAllocPortable));
    CK(cudaHostAlloc((void**)&e->h_emb, sizeof(bf16) * cfg.max_chunk * D, cudaHostAllocPortable));
    CK(cudaHostAlloc((void**)&e->h_logits, sizeof(float) * VOCAB * VMAX, cudaHostAllocPortable));
    CK(cudaHostAlloc((void**)&e->h_mlogits, sizeof(float) * VOCAB, cudaHostAllocPortable));
    CK(cudaHostAlloc((void**)&e->h_lstat, sizeof(float) * 4 * VMAX * MAXG, cudaHostAllocPortable));
    CK(cudaHostAlloc((void**)&e->h_mlstat, sizeof(float) * 4 * MAXG, cudaHostAllocPortable));
    CK(cudaHostAlloc((void**)&e->h_lcand, sizeof(LogitCand) * LCAND * VMAX * MAXG, cudaHostAllocPortable));
    CK(cudaHostAlloc((void**)&e->h_mlcand, sizeof(LogitCand) * LCAND * MAXG, cudaHostAllocPortable));
    CK(cudaHostAlloc((void**)&e->h_lncand, sizeof(int) * VMAX * MAXG, cudaHostAllocPortable));
    CK(cudaHostAlloc((void**)&e->h_mlncand, sizeof(int) * MAXG, cudaHostAllocPortable));
    e->expr_max = 0;
    for (int r = 0; r < R; r++) {
        Rank& K = e->rk[r];
        K.dev = devs[r];
        tp_gh_w(e->tp_weights, r, K.gh0, K.gh);
        tp_hq_w(e->tp_weights, r, K.hq0, K.hq);
        tp_dff_w(e->tp_weights, r, K.nf0, K.nf);
        tp_sh_w(e->tp_weights, r, K.ns0, K.ns);
        tp_lat_w(e->tp_weights, r, K.nl0, K.nl);
        tp_eh_w(e->tp_weights, r, K.eh0, K.ehr);
        K.exp_off = (size_t)K.eh0 * EXPB_PER_EH;
        K.expr = expr_of(K.ehr);
        e->expr_max = std::max(e->expr_max, K.expr);
        tp_vocab_w(e->tp_weights, r, K.nv0, K.nv);
        K.mtp_split_half = e->tp_uniform && (R % 2 == 0) && (D % (R / 2) == 0) && ((D / (R / 2)) % W8G == 0);
        if (K.mtp_split_half) {
            K.mtp_kc = 2 * D / R;
            K.dc0 = 0;
            K.dc = K.mtp_kc;
        } else {
            tp_d_w(e->tp_weights, r, K.dc0, K.dc);
            K.mtp_kc = 2 * K.dc;
        }
        CK(cudaSetDevice(K.dev));
        CK(cudaStreamCreateWithFlags(&K.st, cudaStreamNonBlocking));
        CK(cudaStreamCreateWithFlags(&K.cst, cudaStreamNonBlocking));
        for (int s = 0; s < PF_AR_SLOTS; s++) {
            CK(cudaEventCreateWithFlags(&K.ev_d2h[s], cudaEventDisableTiming));
            CK(cudaEventCreateWithFlags(&K.ev_h2d[s], cudaEventDisableTiming));
            K.pf_h2d_live[s] = false;
        }
        CK(cudaEventCreateWithFlags(&K.ev_pf_done, cudaEventDisableTiming));
        CB(cublasCreate(&K.cb));
        CB(cublasSetStream(K.cb, K.st));
        CB(cublasSetMathMode(K.cb, CUBLAS_DEFAULT_MATH));
        CK(cudaHostGetDevicePointer((void**)&e->hb_dev[r], e->hb, 0));
        CK(cudaHostGetDevicePointer((void**)&e->fl_dev[r], e->fl, 0));
        if (e->p2p) {
            e->ll_dev[r] = e->ll;
            e->bfb_dev[r] = e->bfb;
            e->llf_dev[r] = e->llf;
            e->arfl_dev[r] = e->arfl;
        } else {
            CK(cudaHostGetDevicePointer((void**)&e->ll_dev[r], e->ll, 0));
            CK(cudaHostGetDevicePointer((void**)&e->bfb_dev[r], e->bfb, 0));
            CK(cudaHostGetDevicePointer((void**)&e->llf_dev[r], e->llf, 0));
            CK(cudaHostGetDevicePointer((void**)&e->arfl_dev[r], e->arfl, 0));
        }
    }
    {
        std::vector<std::thread> th;
        for (int r = 0; r < R; r++) th.emplace_back(load_rank, e, r);
        load_experts(e);
        for (auto& t : th) t.join();
    }
    if (cfg.verbose) fprintf(stderr, "[m5] trunk loaded on %d GPUs (%d blocks: %d GDP, %d attention, %d MoE)\n", R, (int)e->blocks.size(), e->ngdp, e->natt, e->nmoe);
    // Topology-aware CPU core partitioning (honors explicit M5_TP_CORES / M5_LANE_CORES / M5_ADMIT_CORE / M5_CPU_THREADS)
    int req_threads = cfg.cpu_threads;
    if (req_threads <= 0) {
        if (const char* v = getenv("M5_CPU_THREADS"); v && *v) req_threads = atoi(v);
        else if (const char* v2 = getenv("M5_LANE_THREADS"); v2 && *v2) req_threads = atoi(v2);
    }
    e->cpu_map = build_cpu_core_map(R, req_threads);
    e->admit_core = e->cpu_map.admit_cpu;
    std::vector<int> tpc = env_list("M5_TP_CORES");
    const bool custom_tp_lane = !tpc.empty() || !cfg.cpu_cores.empty() || getenv("M5_LANE_CORES") != nullptr;
    if (tpc.empty()) tpc = e->cpu_map.tp_cpus;
    std::vector<int> lane_cores = !cfg.cpu_cores.empty() ? cfg.cpu_cores : env_list("M5_LANE_CORES");
    if (lane_cores.empty()) lane_cores = e->cpu_map.lane_cpus;
    int lane_nth = req_threads > 0 ? req_threads : (int)lane_cores.size();
    if (lane_nth <= 0) lane_nth = std::max(1, (int)e->cpu_map.lane_cpus.size());
    bool tp_lane_shared = e->cpu_map.tp_lane_shared;
    if (custom_tp_lane) {
        tp_lane_shared = false;
        for (int tc : tpc) for (int lc : lane_cores) if (tc == lc) tp_lane_shared = true;
    }
    const int spin_us = env_i("M5_CPU_SPIN_US", tp_lane_shared ? 0 : e->cpu_map.default_spin_us);
    if (cfg.verbose) {
        fprintf(stderr, "[m5] CPU topology: %d phys (%d P, %d E%s), %d L3 domains, %d socket(s) -> tp=%zu%s, lane=%d, admit=%d, isa=%s, spin_us=%d%s\n",
                e->cpu_map.phys_cores, e->cpu_map.p_cores, e->cpu_map.e_cores, e->cpu_map.hybrid_intel ? " hybrid" : "",
                e->cpu_map.l3_domains, e->cpu_map.sockets, tpc.size(), e->cpu_map.compact_tp ? "(compact)" : "",
                lane_nth, getenv("M5_ADMIT_CORE") ? atoi(getenv("M5_ADMIT_CORE")) : e->admit_core,
                cpu_isa_name(), spin_us, tp_lane_shared ? " (tp_lane_shared)" : "");
    }
    for (int r = 0; r < R; r++) e->workers.emplace_back(pool_worker, e, r, r < (int)tpc.size() ? tpc[r] : -1);
    // CPU lane
    CpuLane& L = e->lane;
    L.nth = lane_nth;
    L.nmoe = e->nmoe;
    L.cores = lane_cores;
    L.shared_cores = tp_lane_shared;
    L.spin_us = spin_us;
    CK(cudaHostGetDevicePointer((void**)&L.job, e->job, 0));
    L.job = e->job;
    L.ids = e->h_ids;
    L.wts = e->h_wts;
    L.xlat = e->h_xlat;
    L.hb = e->hb;
    L.fl = e->fl;
    L.R = R;
    L.eh0.resize(R);
    L.ehr.resize(R);
    for (int r = 0; r < R; r++) { L.eh0[r] = e->rk[r].eh0; L.ehr[r] = e->rk[r].ehr; }
    L.maxn = e->maxn;
    L.max_rows = cfg.max_chunk;
    e->dec_rows = env_i("M5_DEC_ROWS", 8);
    k_moe_set_frag(env_i("M5_MOE_FRAG", 1) != 0);  // VRAM expert slots in tensor-core fragment order
    if (moe_frag() && e->dec_rows > 8) e->dec_rows = 8;
    kv_fit(e, e->kv_init, false);  // don't map KV line cache until an actual forward exceeds u_nr - RING_GUARD!
    const bool gpu_exp = env_i("M5_GPU_EXPERTS", 1) != 0;
    if (gpu_exp) {
        setup_experts_gpu(e);
        L.resident = e->resident;
        L.pflags = e->h_pfl;
    }
    // Auto CPU lane policy (--cpu-lane auto|0|1, --no-cpu-lane, M5_CPU_LANE=auto|0|1):
    // Auto-disables decode CPU lane on:
    //   1) all_vram (100% experts resident; keeps M5_MOE_FRAG=1)
    //   2) pre-AVX2 CPUs (!cpu_use_avx2()), <2 available lane cores, or high-TP high-residency (R>=8 & >=75% VRAM)
    //      using GPU PCIe UVA cold-expert read-through (M5_MOE_FRAG=0, coop=TOPK).
    int cpu_lane_mode = cfg.cpu_lane;
    if (const char* v = getenv("M5_CPU_LANE")) {
        if (!strcmp(v, "auto")) cpu_lane_mode = -1;
        else cpu_lane_mode = atoi(v) != 0 ? 1 : 0;
    }
    const bool fits_all = gpu_exp && e->nslots >= e->nmoe * NE;
    const double res_frac = gpu_exp ? (double)e->nslots / std::max(1, e->nmoe * NE) : 0.0;
    const bool auto_off_high_tp = gpu_exp && (R >= 8) && (res_frac >= 0.75);
    const bool auto_off_cpu = gpu_exp && (!cpu_use_avx2() || lane_nth < 2);
    if (fits_all && cpu_lane_mode != 1) {
        e->all_vram = true;
        e->decode_no_cpu = true;
        e->pf_hybrid = false;
        if (e->admitted < (long)e->nmoe * NE) {
            std::fill(e->counts.begin(), e->counts.end(), 1.f);
            std::fill(e->counts_slow.begin(), e->counts_slow.end(), 1.f);
            rebalance(e, 1 << 30, false);
        }
        if (R == 1 || !e->pf_ar) L.nth = 0;  // zero idle spin threads when no host prefill reduce is needed
        if (cfg.verbose) fprintf(stderr, "[m5] all_vram=1 (%d/%d experts resident): decode CPU lane auto-disabled\n", e->nslots, e->nmoe * NE);
    } else if (gpu_exp && (cpu_lane_mode == 0 || (cpu_lane_mode < 0 && (auto_off_high_tp || auto_off_cpu)))) {
        e->decode_no_cpu = true;
        e->pf_hybrid = false;
        k_moe_set_frag(false);  // slice layout enables GPU PCIe UVA read-through for cold decode experts (fl=2)
        e->coop = TOPK;
        if (R == 1 || !e->pf_ar) L.nth = 0;
        const char* why = cpu_lane_mode == 0 ? "requested (--no-cpu-lane / M5_CPU_LANE=0)"
                          : (auto_off_high_tp ? "TP>=8 with >=75% VRAM residency"
                             : (!cpu_use_avx2() ? "pre-AVX2 CPU" : "<2 physical lane cores"));
        if (cfg.verbose) fprintf(stderr, "[m5] decode CPU lane disabled (%s): GPU PCIe UVA fallback active for cold experts\n", why);
    }
    if (gpu_exp) {
        prior_load(e);
        if (e->check_pool > 0) verify_pool_integrity(e, "init");
    }
    L.counts = e->counts.empty() ? nullptr : e->counts.data();
    L.counts_slow = e->counts_slow.empty() ? nullptr : e->counts_slow.data();
    L.ver_ids = e->ver_ids.empty() ? nullptr : e->ver_ids.data();
    L.ver_T = e->ver_T.empty() ? nullptr : e->ver_T.data();
    L.deferred_ver.store(env_i("M5_DEFER_VER", 1) != 0 ? 1 : 0, std::memory_order_relaxed);
    L.start();
    // Configure RAM archive (--archive-gib / M5_ARCHIVE_GIB) with /proc/meminfo MemAvailable clamp + NVMe disk cache
    if (const char* v = getenv("M5_ARCHIVE_GIB"); v && *v) e->arch_cap_gib = std::max(0.0, atof(v));
    {
        const double av = mem_avail_gib();
        if (av > 0.0 && e->arch_cap_gib > 0.0) {
            const double max_safe = std::max(0.0, av - e->ram_floor_gib);
            if (e->arch_cap_gib > max_safe) {
                if (cfg.verbose)
                    fprintf(stderr, "[m5] MemAvailable=%.1f GiB (floor %.1f GiB): clamping --archive-gib %.1f -> %.1f GiB\n",
                            av, e->ram_floor_gib, e->arch_cap_gib, max_safe);
                e->arch_cap_gib = max_safe;
            }
        }
    }
    if (const char* v = getenv("M5_DISK_EAGER"); v && *v) e->disk_eager = atoi(v) != 0;
    if (const char* v = getenv("M5_DISK_EAGER_TOKS"); v && *v) e->disk_eager_min = std::max(0, atoi(v));
    if (const char* dd = getenv("M5_DISK_CACHE"); dd && *dd) {
        double gb = 200.0, res_gb = 10.0;
        if (const char* v = getenv("M5_DISK_CACHE_GB"); v && *v) gb = std::max(0.0, atof(v));
        if (const char* v = getenv("M5_DISK_RESERVE_GB"); v && *v) res_gb = std::max(0.0, atof(v));
        const int min_toks = std::max(0, env_i("M5_DISK_MIN_TOKENS", 2048));
        const std::string fp = m5_disk::checkpoint_fingerprint(cfg.model_dir, e->ngdp, e->natt, e->mtp ? 1 : 0);
        e->disk.open_dir(dd, fp, gb, res_gb, min_toks, cfg.max_ctx);
    }
    if (cfg.verbose) fprintf(stderr, "[m5] ready in %.1fs (TP=%d, max_ctx %d, chunk %d, %d lane threads)\n", now_s() - t0, R, cfg.max_ctx, cfg.max_chunk, L.nth);
    return e;
}

void destroy(Engine* e) {
    if (!e) return;
    disk_persist(e);
    e->disk.stop(false);
    if (e->adm_th.joinable()) {
        {
            std::lock_guard<std::mutex> lk(e->adm_mu);
            e->adm_quit = true;
        }
        e->adm_cv.notify_all();
        e->adm_th.join();
    }
    admit_poll(e, true);
    {
        std::unique_lock<std::mutex> lk(e->mu);
        e->quit = true;
    }
    e->cv.notify_all();
    for (auto& t : e->workers) t.join();
    e->lane.stop();
    delete e;  // process exit frees the rest
}

// ---------- forward ----------
static void gemm(Rank& K, const bf16* X, int ldx, const bf16* W, int N, int Kd, float* Y, int ldy, int M, float beta) {
    static const bool own = env_i("M5_BF_GEMV", 1) != 0;
    if (own && M <= 2 && Kd % 32 == 0 && ldx % 8 == 0 && (size_t)M * Kd * 2 <= 48 * 1024) { k_bf_gemv(X, ldx, W, N, Kd, Y, ldy, M, beta, K.st); return; }
    const float alpha = 1.f;
    CB(cublasGemmEx(K.cb, CUBLAS_OP_T, CUBLAS_OP_N, N, M, Kd, &alpha, W, CUDA_R_16BF, Kd, X, CUDA_R_16BF, ldx, &beta, Y, CUDA_R_32F, ldy,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
}
// y = x W^T for a trunk weight: INT8 (GEMV for M <= 8; BF16 hi + lo GEMMs for prefill) or plain BF16 (cuBLAS)
static void lin(Rank& K, const bf16* X, int ldx, const bf16* Wb, const Q8& Wq, int N, int Kd, float* Y, int ldy, int M, float beta = 0.f) {
    if (!Wq.q) { gemm(K, X, ldx, Wb, N, Kd, Y, ldy, M, beta); return; }
    if (M <= 8) {
        if (Wq.frag) k_w8_mma(X, ldx, Wq.q, Wq.s, N, Kd, Y, ldy, M, beta, K.st);
        else k_w8_gemv(X, ldx, Wq.q, Wq.s, N, Kd, Y, ldy, M, beta, K.st);
        return;
    }
    if ((size_t)N * Kd > K.wtmp_n || !K.wtmp) { fprintf(stderr, "[m5] INT8 GEMM of %d rows without the prefill slab\n", M); abort(); }
    if (Wq.frag) k_w8_dequant_frag(Wq.q, Wq.s, N, Kd, 0, K.wtmp, K.st);
    else k_w8_dequant(Wq.q, Wq.s, N, Kd, 0, K.wtmp, K.st);
    gemm(K, X, ldx, K.wtmp, N, Kd, Y, ldy, M, beta);
    if (Wq.frag) k_w8_dequant_frag(Wq.q, Wq.s, N, Kd, 1, K.wtmp, K.st);
    else k_w8_dequant(Wq.q, Wq.s, N, Kd, 1, K.wtmp, K.st);
    gemm(K, X, ldx, K.wtmp, N, Kd, Y, ldy, M, 1.f);
}
// Closed-loop hybrid prefill calibration (called on r==0 BEFORE pf_bar so all R ranks read identical updated estimates).
static void pf_adapt_update(Engine* e, const Rank& K, double actual_gpu_us, double actual_cpu_us) {
    if (!e->pf_adaptive) return;
    if (K.pf_ncpu_exp > 0 && K.pf_cpu_pred_raw_us > 100.f && actual_cpu_us > 50.0) {
        const float obs = std::clamp((float)(actual_cpu_us / (double)K.pf_cpu_pred_raw_us), 0.25f, 12.0f);
        e->pf_cpu_scale = 0.70f * e->pf_cpu_scale + 0.30f * obs;
        if (actual_cpu_us > 0.90 * actual_gpu_us && actual_gpu_us > 500.0) {
            e->pf_cpu_scale = std::clamp(std::max(e->pf_cpu_scale, obs * 1.15f), 0.25f, 12.0f);
        }
    }
    if (K.pf_ncold_gpu >= 16 && actual_gpu_us > 500.0) {
        const double cold_us = std::max(200.0, actual_gpu_us - 15.0 * (double)K.pf_nhot_gpu);
        const float obs_g = std::clamp((float)(cold_us / (double)K.pf_ncold_gpu), 25.f, 600.f);
        e->pf_gpu_texp_est = 0.80f * e->pf_gpu_texp_est + 0.20f * obs_g;
    }
}
// Host-merged double-buffered Copy-Engine DMA candidate exchange for prefill (L > u_irep, T > VMAX):
// Each rank D2H's its local top-ITOPK (1 MB) -> 24 idle CPU cores merge the R lists into exact global top-ITOPK
// positions (~0.1 ms in L2/L3!) -> each rank async H2D's ONLY the winning int32 positions (0.5 MB instead of 3.0 MB =
// 6x less H2D PCIe!), skipping GPU topk_merge_all AND eliminating the second cudaStreamSynchronize + barrier!
static void xchg_merge_pf(Engine* e, Rank& K, int r, int tc, cudaStream_t st) {
    static_assert((size_t)ARB * CW <= PF_AR_STRIPE, "pf_in stripe must fit ARB * CW floats");
    static_assert((size_t)ARB * (ITOPK + 1) <= PF_AR_STRIPE, "pf_out stripe must fit ARB * (ITOPK + 1) ints");
    static const int det = getenv("M5_DET_SEL") && atoi(getenv("M5_DET_SEL"));
    const int R = e->R;
    const int sl = K.xchg_slot;
    K.xchg_slot ^= 1;
    const size_t d2h_bytes = (size_t)tc * CW * sizeof(float);
    CK(cudaMemcpyAsync(e->pf_in[sl][r], K.s1, d2h_bytes, cudaMemcpyDeviceToHost, st));
    CK(cudaStreamSynchronize(st));
    if (K.pf_h2d_live[sl]) {
        CK(cudaEventSynchronize(K.ev_h2d[sl]));
        K.pf_h2d_live[sl] = false;
    }
    e->pf_bar.wait(R);
    int* out_sel = reinterpret_cast<int*>(e->pf_out[sl]);
    int* out_nsel = out_sel + (size_t)tc * ITOPK;
    if (r == 0) e->lane.merge_pf(e->pf_in[sl], out_sel, out_nsel, tc, R, det);
    e->pf_bar.wait(R);
    CK(cudaMemcpyAsync(K.sel, out_sel, (size_t)tc * ITOPK * sizeof(int), cudaMemcpyHostToDevice, st));
    CK(cudaMemcpyAsync(K.nsel, out_nsel, (size_t)tc * sizeof(int), cudaMemcpyHostToDevice, st));
}
// Full-duplex pipelined DMA + 24-core AVX2 host all-reduce for prefill (T > VMAX):
// Replaces O(R^2) SM zero-copy all-to-all (16 B/elem/GPU) with O(R) hardware DMA Copy-Engine transfers
// (2 B D2H + 2 B H2D in BF16 = 4 B/elem/GPU, 4x less PCIe bytes, full-duplex overlap, L3-resident AVX2 sum!).
static void allreduce_pf(Engine* e, Rank& K, int r, const float* part, float* out, int n, bool use_bf16, const float* add_cpu = nullptr) {
    const int nstripes = (int)(((size_t)n + PF_AR_STRIPE - 1) / PF_AR_STRIPE);
    const size_t eb = use_bf16 ? 2 : 4;
    if (use_bf16) k_f32_to_bf(part, n, K.ar_bf, K.st);
    const char* d_src = use_bf16 ? (const char*)K.ar_bf : (const char*)part;
    char* d_dst = use_bf16 ? (char*)K.ar_bf : (char*)out;
    auto slen = [&](int s) -> size_t {
        const size_t off = (size_t)s * PF_AR_STRIPE;
        return std::min<size_t>(PF_AR_STRIPE, (size_t)n - off);
    };
    // Prologue: kick off stripe 0 D2H on Copy Engine 0 (K.st)
    CK(cudaMemcpyAsync(e->pf_in[0][r], d_src, slen(0) * eb, cudaMemcpyDeviceToHost, K.st));
    CK(cudaEventRecord(K.ev_d2h[0], K.st));
    for (int s = 0; s < nstripes; s++) {
        const int sl = s & (PF_AR_SLOTS - 1);
        if (s + 1 < nstripes) {
            const int nsl = (s + 1) & (PF_AR_SLOTS - 1);
            const size_t noff = (size_t)(s + 1) * PF_AR_STRIPE;
            CK(cudaMemcpyAsync(e->pf_in[nsl][r], d_src + noff * eb, slen(s + 1) * eb, cudaMemcpyDeviceToHost, K.st));
            CK(cudaEventRecord(K.ev_d2h[nsl], K.st));
        }
        // Wait for this rank's D2H of stripe s AND any prior H2D still reading pf_out[sl]
        CK(cudaEventSynchronize(K.ev_d2h[sl]));
        if (K.pf_h2d_live[sl]) {
            CK(cudaEventSynchronize(K.ev_h2d[sl]));
            K.pf_h2d_live[sl] = false;
        }
        // On stripe 0 when hybrid CPU MoE ran (or MoE finished on GPU), wait for CPU experts and calibrate closed-loop model BEFORE pf_bar!
        if (s == 0 && r == 0 && (add_cpu || (!use_bf16 && K.pf_t_moe0 > 0.0))) {
            const double t_gpu_us = K.pf_t_moe0 > 0.0 ? (now_s() - K.pf_t_moe0) * 1e6 : 0.0;
            if (add_cpu) e->lane.wait_pf_moe();
            const double t_cpu_us = add_cpu ? (double)e->lane.last_pf_cpu_ns.load(std::memory_order_acquire) * 1e-3 : 0.0;
            if (K.pf_t_moe0 > 0.0) {
                pf_adapt_update(e, K, t_gpu_us, t_cpu_us);
                K.pf_t_moe0 = 0.0;
            }
        }
        e->pf_bar.wait(e->R);
        if (r == 0) e->lane.reduce_pf(e->pf_in[sl], e->pf_out[sl], e->R, slen(s), use_bf16, add_cpu ? (add_cpu + (size_t)s * PF_AR_STRIPE) : nullptr);
        e->pf_bar.wait(e->R);
        // Launch H2D of reduced stripe s on Copy Engine 1 (K.cst) in full-duplex parallel with D2H of stripe s+1!
        const size_t off = (size_t)s * PF_AR_STRIPE;
        CK(cudaMemcpyAsync(d_dst + off * eb, e->pf_out[sl], slen(s) * eb, cudaMemcpyHostToDevice, K.cst));
        CK(cudaEventRecord(K.ev_h2d[sl], K.cst));
        K.pf_h2d_live[sl] = true;
    }
    CK(cudaEventRecord(K.ev_pf_done, K.cst));
    CK(cudaStreamWaitEvent(K.st, K.ev_pf_done, 0));
    if (use_bf16) k_bf_to_f32(K.ar_bf, n, out, K.st);
}
// returns true when ep (the wide write of the result) ran inside the all-reduce kernel; out is then not written
static bool allreduce(Engine* e, Rank& K, int r, const float* part, float* out, int n, int has_cpu, const WideEp* ep = nullptr,
                      const int* ncpu = nullptr, bool ar_bf = true, bool allow_pf = false) {
    static const bool noar = getenv("M5_EXP_NOAR") != nullptr;  // timing experiment only (wrong results)
    if (noar && !has_cpu) {
        if (out != part) CK(cudaMemcpyAsync(out, part, (size_t)n * 4, cudaMemcpyDeviceToDevice, K.st));
        return false;
    }
    // Single-GPU (TP=1) prefill fast path: zero host PCIe round-trip; fuse CPU tail experts if hybrid prefill ran.
    if (e->R == 1 && !has_cpu && allow_pf) {
        if (!ar_bf && (K.pf_has_cpu_moe || K.pf_t_moe0 > 0.0)) {
            const bool had_cpu = K.pf_has_cpu_moe;
            K.pf_has_cpu_moe = false;
            if (had_cpu || K.pf_t_moe0 > 0.0) {
                CK(cudaEventRecord(K.ev_d2h[0], K.st));
                CK(cudaEventSynchronize(K.ev_d2h[0]));
                const double t_gpu_us = K.pf_t_moe0 > 0.0 ? (now_s() - K.pf_t_moe0) * 1e6 : 0.0;
                if (had_cpu) e->lane.wait_pf_moe();
                const double t_cpu_us = had_cpu ? (double)e->lane.last_pf_cpu_ns.load(std::memory_order_acquire) * 1e-3 : 0.0;
                if (K.pf_t_moe0 > 0.0) {
                    pf_adapt_update(e, K, t_gpu_us, t_cpu_us);
                    K.pf_t_moe0 = 0.0;
                }
            }
            if (out != part) CK(cudaMemcpyAsync(out, part, (size_t)n * 4, cudaMemcpyDeviceToDevice, K.st));
            if (had_cpu) {
                CK(cudaMemcpyAsync(K.upd, e->pf_lat_cpu, (size_t)n * 4, cudaMemcpyHostToDevice, K.st));
                k_add_f32(out, K.upd, (size_t)n, K.st);
            }
            return false;
        }
        if (out != part) CK(cudaMemcpyAsync(out, part, (size_t)n * 4, cudaMemcpyDeviceToDevice, K.st));
        return false;
    }
    if (!has_cpu && ar_bf && e->ar_dec && n <= VMAX * D) {
        if (ep && (e->fuse_wide > 1 || (e->fuse_wide == 1 && n == D)) &&
            k_allreduce_dec(part, out, n, r, e->R, K.dseq, e->ll_dev[r], 1024, e->bfb_dev[r], VMAX * D / 8, e->arfl_dev[r], K.st, ep))
            return true;
        if (k_allreduce_dec(part, out, n, r, e->R, K.dseq, e->ll_dev[r], 1024, e->bfb_dev[r], VMAX * D / 8, e->arfl_dev[r], K.st)) return false;
    }
    if (has_cpu && e->ar_dec && e->ar_cpu && e->R <= 4 && n <= 6 * 1024) {  // decode latent all-reduce with the CPU lane
        if (e->ar_cpu == 2) k_allreduce_cpu(part, out, n, r, e->R, K.dseq, e->ll_dev[r], 1024, e->hb_dev[r], e->fl_dev[r], e->maxn, ncpu, K.st);
        else k_allreduce_cpu32(part, out, n, r, e->R, K.dseq, e->llf_dev[r], 2048, e->hb_dev[r], e->fl_dev[r], e->maxn, K.st);
        return false;
    }
    // Prefill (T > dec_rows, K.ar_bf lent & CPU lane idle when gpu_pf): full-duplex pipelined DMA + AVX2 host reduce!
    // Must never trigger for T <= dec_rows (when a CPU decode job owns e->lane and expects K.dseq to increment!).
    if (!has_cpu && allow_pf && e->pf_ar && e->R > 1 && K.ar_bf && e->rk[0].stg[0]) {
        const float* add_cpu = (!ar_bf && K.pf_has_cpu_moe) ? e->pf_lat_cpu : nullptr;
        if (!ar_bf) K.pf_has_cpu_moe = false;
        allreduce_pf(e, K, r, part, out, n, ar_bf && e->ar_dec, add_cpu);
        return false;
    }
    k_allreduce(part, out, n, r, e->R, K.dseq, e->hb_dev[r], e->fl_dev[r], has_cpu, e->maxn, K.ctr, K.st, ar_bf);
    return false;
}
// all-reduce of K.part, then the wide write of the sum (+ the next normalized reads), fused when the kernel allows
static void ar_wide(Engine* e, Rank& K, int r, int T, const float* wr, const float* rt, int nr, const float* fa, const bf16* wa, bf16* oa,
                    const float* fb, const bf16* wb, bf16* ob) {
    WideEp ep{};
    ep.s = K.streams;
    for (int i = 0; i < 3; i++) {
        ep.wr[i] = wr[i];
        ep.rt[i] = rt[i];
        ep.fa[i] = fa ? fa[i] : 0.f;
        ep.fb[i] = fb ? fb[i] : 0.f;
    }
    ep.nr = nr;
    ep.wa = wa;
    ep.oa = oa;
    ep.wb = wb;
    ep.ob = ob;
    if (!allreduce(e, K, r, K.part, K.upd, T * D, 0, &ep, nullptr, true, T > e->dec_rows))
        k_wide_write_read(K.streams, T, K.upd, wr, rt, nr, fa, wa, oa, fb, wb, ob, K.st);
}

struct Prof {
    bool on = false;
    std::vector<cudaEvent_t> ev;
    std::vector<const char*> nm;
    std::map<std::string, double> acc;
    std::map<std::string, long> cnt;
    void mark(const char* n, cudaStream_t st) {
        if (!on) return;
        if (ev.size() <= nm.size()) { cudaEvent_t x; CK(cudaEventCreate(&x)); ev.push_back(x); }
        CK(cudaEventRecord(ev[nm.size()], st));
        nm.push_back(n);
    }
    void flush() {
        if (!on || nm.size() < 2) { nm.clear(); return; }
        CK(cudaEventSynchronize(ev[nm.size() - 1]));
        for (size_t i = 1; i < nm.size(); i++) {
            float ms;
            CK(cudaEventElapsedTime(&ms, ev[i - 1], ev[i]));
            acc[nm[i]] += ms;
            cnt[nm[i]]++;
        }
        nm.clear();
    }
};
static Prof g_prof;
std::string prof_report() {
    std::string s;
    double tot = 0;
    for (auto& kv : g_prof.acc) tot += kv.second;
    for (auto& kv : g_prof.acc) {
        char b[160];
        snprintf(b, sizeof b, "  %-14s %9.2f ms  %5.1f%%  (%ld)\n", kv.first.c_str(), kv.second, 100 * kv.second / std::max(tot, 1e-9), g_prof.cnt[kv.first]);
        s += b;
    }
    return s;
}
// sparse MQA of one block: input K.hb_ (normed rows), output K.part (this rank's o-projection partial)
// rank 0: the lane job of the routing just enqueued, from the side stream (joined at the end of the forward)
static void publish_side(Engine* e, Rank& K, int T, int layer) {
    CK(cudaEventRecord(K.ev_route, K.st));
    CK(cudaStreamWaitEvent(K.pst, K.ev_route, 0));
    k_publish_async(K.rid, K.rw, K.xlat, K.pfl, K.mws, T, layer, e->h_ids, e->h_wts, e->h_xlat, e->h_pfl, e->job, K.pst);
    K.pub_open = true;
}
static void publish_join(Rank& K) {
    if (!K.pub_open) return;
    CK(cudaEventRecord(K.ev_pub, K.pst));
    CK(cudaStreamWaitEvent(K.st, K.ev_pub, 0));
    K.pub_open = false;
}
// attention without host exchange: the replicated recent cache holds every position of the sequence
static bool rep_now(const Engine* e, int L) { return e->kv_split && e->kv_rep > 0 && L <= e->kv_rep; }
// attention with host exchanges at this length (graph mode bit; unified KV: candidates only, above irep)
static bool xchg_now(const Engine* e, int L) {
    if (e->R == 1) return false;
    return e->kv_uni ? L > std::max(e->u_irep, ITOPK) : (e->kv_split && !rep_now(e, L));
}
static int attn_rounds(const Engine* e, int L) { return e->kv_uni ? (xchg_now(e, L) ? 1 : 0) : (xchg_now(e, L) ? 2 : 0); }
static void attn_block(Engine* e, Rank& K, int r, const Block& B, const BlockW& W, int T, int pos0, const int* dp, int L, cudaStream_t st, bool kv_only = false) {
    const int R = e->R, hq = K.hq, LDA = hq * HD + 2 * HD + IHD + IH;
            lin(K, K.hb_, D, W.wqkv, W.qwqkv, LDA, D, K.qkv, LDA, T);
          if (e->kv_uni) {
            const int a = B.att, nr = e->u_nr, nc = e->u_nc_cur, lognc = e->u_lognc_cur;
            k_ukv_store(K.qkv, LDA, hq * HD, T, K.ukb[a], K.uvb[a], nr, nc, K.utag[a], e->uhk[a], e->uhv[a], pos0, dp, r, R, st);
            k_ukv_ikey(K.qkv + hq * HD + 2 * HD, LDA, W.ikn_w, W.ikn_b, T, K.ikr[a], K.iks[a], e->u_irep, pos0, dp, r, R, K.iwt, st);
            if (kv_only) return;
            if (B.mtp && e->mtp_win) {
                // Windowed MTP attention over the last ITOPK=2048 VRAM-ring rows (0 indexer/topk/xchg/fill, lossless main verify!)
                for (int t0 = 0; t0 < T; t0 += ARB) {
                    const int tc = std::min(ARB, T - t0);
                    k_mqa_uni(K.qkv + (size_t)t0 * LDA, LDA, tc, hq, K.ukb[a], K.uvb[a], nr, nc, K.uok, K.uov, e->uhk[a], e->uhv[a], pos0 + t0, dp,
                              nullptr, nullptr, 2, K.rpart, K.ob + (size_t)t0 * hq * HD, st);
                }
                lin(K, K.ob, hq * HD, W.owo, W.qowo, D, hq * HD, K.part, D, T);
                return;
            }
            const bool sparse = L > ITOPK, xch = xchg_now(e, L);
            if (sparse) {
                k_layernorm_bf(K.hb_, W.iqn_w, W.iqn_b, T, D, IEPS, K.lnb, st);
                lin(K, K.lnb, D, W.iwq, W.qiwq, IH * IHD, D, K.iq, IH * IHD, T);
            }
            UkvCtl uc = K.uctl;
            uc.tag = K.utag[a];
            const bool direct_lc = (!B.mtp && sparse && !dp && nc > 0 && L <= nc && pos0 <= e->u_lc_contig);
            const int fsub = (direct_lc || (T > VMAX && nc > 0 && L <= nc)) ? ARB : e->u_fsub;
            for (int t0 = 0; t0 < T; t0 += ARB) {
                const int tc = std::min(ARB, T - t0);
                if (sparse) {
                    k_iscore_mma(K.iq + (size_t)t0 * IH * IHD, K.iwt + (size_t)t0 * IH, K.ikr[a], K.iks[a], e->u_irep, tc, pos0 + t0, dp, r, R, xch ? 1 : 0,
                                 e->isc_ld, K.isc, st);
                    k_topk_cand(K.isc, e->isc_ld, tc, pos0 + t0, dp, xch ? r : 0, xch ? R : 1, K.s1, st);
                    if (xch) {
                        // Use host-merged prefill exchange ONLY when T > e->dec_rows (gpu_pf, CPU lane idle).
                        // For T <= e->dec_rows (incl. T=5..8), k_route_decode already accounted for +1 K.dseq in 'plus'
                        // and dispatched a decode job to e->lane; skipping k_xchg would deadlock allreduce(..., has_cpu=1)!
                        if (!dp && T > e->dec_rows && e->pf_ar && R > 1 && e->pf_in[0][0]) {
                            xchg_merge_pf(e, K, r, tc, st);
                        } else {
                            k_xchg(K.s1, K.g1, tc, CW, 0, CW, 0, CW, r, R, K.dseq, e->hb_dev[r], e->fl_dev[r], e->maxn, K.ctr, st);
                            k_topk_merge_all(K.g1, tc, R, K.sel, K.nsel, st);
                        }
                    } else {
                        k_topk_merge_all(K.s1, tc, 1, K.sel, K.nsel, st);
                    }
                }
                for (int u0 = 0; u0 < tc; u0 += fsub) {
                    const int un = std::min(fsub, tc - u0);
                    if (direct_lc) {
                        k_mqa_uni(K.qkv + (size_t)(t0 + u0) * LDA, LDA, un, hq, K.ukb[a], K.uvb[a], nr, nc, K.uok, K.uov, e->uhk[a], e->uhv[a], pos0 + t0 + u0, dp,
                                  K.sel + (size_t)u0 * ITOPK, K.nsel + u0, 3, K.rpart, K.ob + (size_t)(t0 + u0) * hq * HD, st);
                    } else {
                        if (sparse)
                            k_ukv_fill(K.sel + (size_t)u0 * ITOPK, K.nsel + u0, un, T - t0 - u0, pos0 + t0 + u0, dp, nr, nc, lognc, e->u_no, uc, K.ukb[a],
                                       K.uvb[a], K.uok, K.uov, e->uhk[a], e->uhv[a], K.usrc, st);
                        k_mqa_uni(K.qkv + (size_t)(t0 + u0) * LDA, LDA, un, hq, K.ukb[a], K.uvb[a], nr, nc, K.uok, K.uov, e->uhk[a], e->uhv[a], pos0 + t0 + u0, dp,
                                  K.usrc, K.nsel + u0, sparse ? 0 : 1, K.rpart, K.ob + (size_t)(t0 + u0) * hq * HD, st);
                    }
                }
            }
          } else if (e->kv_split) {
            // KV split by position: each rank stores its rows, scores its keys, attends over its share for all heads
            const int ring = e->kv_ring;
            k_kv_store(K.qkv, LDA, hq * HD, T, K.kc[B.att], K.vc[B.att], ring, ring ? K.hk[B.att] : nullptr, ring ? K.hv[B.att] : nullptr, pos0, dp, r, R, st);
            k_ikey_store(K.qkv + hq * HD + 2 * HD, LDA, W.ikn_w, W.ikn_b, T, K.ikc[B.att], pos0, dp, r, R, K.iwt, st);
            if (kv_only) {
                if (rep_now(e, L)) {
                    k_kv_store(K.qkv, LDA, hq * HD, T, K.rkc[B.att], K.rvc[B.att], 0, nullptr, nullptr, pos0, dp, 0, 1, st);
                    k_ikey_store(K.qkv + hq * HD + 2 * HD, LDA, W.ikn_w, W.ikn_b, T, K.rikc[B.att], pos0, dp, 0, 1, K.iwt, st);
                }
                return;
            }
            const bool sparse = L > ITOPK;
            if (sparse) {
                k_layernorm_bf(K.hb_, W.iqn_w, W.iqn_b, T, D, IEPS, K.lnb, st);
                lin(K, K.lnb, D, W.iwq, W.qiwq, IH * IHD, D, K.iq, IH * IHD, T);
            }
            if (rep_now(e, L)) {  // the replicated recent cache holds every row: rank-local attention for this rank's heads
                k_kv_store(K.qkv, LDA, hq * HD, T, K.rkc[B.att], K.rvc[B.att], 0, nullptr, nullptr, pos0, dp, 0, 1, st);
                k_ikey_store(K.qkv + hq * HD + 2 * HD, LDA, W.ikn_w, W.ikn_b, T, K.rikc[B.att], pos0, dp, 0, 1, K.iwt, st);
                for (int t0 = 0; t0 < T; t0 += ARB) {
                    const int tc = std::min(ARB, T - t0);
                    if (sparse) {
                        k_iscore_local(K.iq + (size_t)t0 * IH * IHD, K.iwt + (size_t)t0 * IH, K.rikc[B.att], tc, pos0 + t0, dp, 0, 1, e->lds, K.isc, st);
                        k_topk_local(K.isc, e->lds, tc, pos0 + t0, dp, 0, 1, K.s1, st);
                        k_topk_merge(K.s1, tc, 0, 1, K.sel, K.nsel, st);
                    }
                    k_mqa_rep(K.qkv + (size_t)t0 * LDA, LDA, tc, hq, K.rkc[B.att], K.rvc[B.att], pos0 + t0, dp, K.sel, K.nsel, sparse ? 0 : 1, K.rpart,
                              K.ob + (size_t)t0 * hq * HD, st);
                }
            } else
            for (int t0 = 0; t0 < T; t0 += ARB) {
                const int tc = std::min(ARB, T - t0);
                const int aw1 = aw1_of(hq);
                k_pack_q(K.qkv + (size_t)t0 * LDA, LDA, hq, tc, K.s1, st);
                if (sparse) {
                    k_iscore_local(K.iq + (size_t)t0 * IH * IHD, K.iwt + (size_t)t0 * IH, K.ikc[B.att], tc, pos0 + t0, dp, r, R, e->lds, K.isc, st);
                    k_topk_local(K.isc, e->lds, tc, pos0 + t0, dp, r, R, K.s1, st);
                }
                // round 1: q of this rank's heads (+ its local top-k candidates when sparse) to every rank
                const int w1 = sparse ? aw1 : hq * HD;
                k_xchg(K.s1, K.g1, tc, aw1, 0, w1, 0, w1, r, R, K.dseq, e->hb_dev[r], e->fl_dev[r], e->maxn, K.ctr, st);
                if (sparse) k_topk_merge(K.g1, tc, r, R, K.sel, K.nsel, st);
                if (sparse && ring) {
                    for (int u0 = 0; u0 < tc; u0 += SUBR) {
                        const int uc = std::min(SUBR, tc - u0);
                        k_stage_old(K.hk[B.att], K.hv[B.att], ring, K.sel, K.nsel, u0, uc, T - t0, pos0 + t0, dp, r, R, K.stage, st);
                        k_mqa_partial(K.g1, tc, u0, uc, T - t0, pos0 + t0, dp, r, R, hq, K.kc[B.att], K.vc[B.att], ring, K.stage, K.sel, K.nsel, 0, K.s2, st);
                    }
                } else {
                    k_mqa_partial(K.g1, tc, 0, tc, T - t0, pos0 + t0, dp, r, R, hq, K.kc[B.att], K.vc[B.att], ring, K.stage, K.sel, K.nsel, sparse ? 0 : 1, K.s2, st);
                }
                // round 2: every rank reads only its own heads' partials (o, max, sum) from each rank
                k_xchg(K.s2, K.g2, tc, AW2, 0, AW2, r * hq * (HD + 2), hq * (HD + 2), r, R, K.dseq, e->hb_dev[r], e->fl_dev[r], e->maxn, K.ctr, st);
                k_mqa_combine(K.g2, tc, r, R, hq, K.ob + (size_t)t0 * hq * HD, st);
            }
          } else {
            k_indexer_keys(K.qkv + hq * HD + 2 * HD, LDA, W.ikn_w, W.ikn_b, T, K.ikc[B.att], pos0, dp, K.iwt, st);
            if (kv_only) {
                k_kv_store(K.qkv, LDA, hq * HD, T, K.kc[B.att], K.vc[B.att], 0, nullptr, nullptr, pos0, dp, 0, 1, st);
                return;
            }
            const int* sel = nullptr;
            if (L > ITOPK) {
                k_layernorm_bf(K.hb_, W.iqn_w, W.iqn_b, T, D, IEPS, K.lnb, st);
                lin(K, K.lnb, D, W.iwq, W.qiwq, IH * IHD, D, K.iq, IH * IHD, T);
                for (int t0 = 0; t0 < T; t0 += ISC_ROWS)
                    k_indexer_select(K.iq + (size_t)t0 * IH * IHD, K.iwt + (size_t)t0 * IH, K.ikc[B.att], std::min(ISC_ROWS, T - t0), pos0 + t0, dp,
                                     e->cfg.max_ctx, K.sel + (size_t)t0 * ITOPK, K.isc, st);
                sel = K.sel;
            }
            k_mqa_attn(K.qkv, LDA, T, hq, K.kc[B.att], K.vc[B.att], pos0, dp, sel, K.ob, st);
          }
            lin(K, K.ob, hq * HD, W.owo, W.qowo, D, hq * HD, K.part, D, T);
}
static void rank_forward(Engine* e, int r, int T, int pos0, FILE* dump, bool graph = false, bool verify = false) {
    Rank& K = e->rk[r];
    cudaStream_t st = K.st;
    CK(cudaMemcpyAsync(K.dpos, K.hpos, 4, cudaMemcpyHostToDevice, st));
    const int* dp = graph ? K.dpos : nullptr;
    const int gh = K.gh;
    const int GQ = gh * GK, GKR = gh * NHH * GK, GVR = gh * NHH * GV, GZ = gh * GV, CC = GQ + GKR + GVR;
    CK(cudaMemcpyAsync(K.emb, e->h_emb, (size_t)T * D * 2, cudaMemcpyHostToDevice, st));
    k_embed_streams(K.emb, T, K.streams, st);
    const int L = pos0 + T;
    const bool P = r == 0 && !graph && g_prof.on;
    auto M = [&](const char* n) { if (P) g_prof.mark(n, st); };
    M("start");
    const int LDQ = CC + GZ + gh + gh * NHH;
    bool have = false;  // reads of this block already produced by the previous fused write
    auto next_reads = [&](size_t b, const float* wr, const float* rt) {
        // all-reduce K.part, write the update, then the reads the next block starts with (fused); last block: plain write
        if (b + 1 < (size_t)e->nb_main) {
            const Block& N = e->blocks[b + 1];
            const BlockW& NW = K.bw[b + 1];
            if (N.ft == 'E') ar_wide(e, K, r, T, wr, rt, 2, N.a_read, NW.anorm, K.hb_, N.s_read, NW.snorm, K.scb);
            else ar_wide(e, K, r, T, wr, rt, 1, N.a_read, NW.anorm, K.hb_, nullptr, nullptr, nullptr);
            have = true;
        } else {
            ar_wide(e, K, r, T, wr, rt, 0, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
        }
    };
    for (size_t b = 0; b < (size_t)e->nb_main; b++) {
        const Block& B = e->blocks[b];
        const BlockW& W = K.bw[b];
        if (!have) {
            k_wide_read_norm(K.streams, T, B.a_read, W.anorm, K.hb_, nullptr, st);
            if (B.ft == 'E') k_wide_read_norm(K.streams, T, B.s_read, W.snorm, K.scb, nullptr, st);
            M("read");
        }
        have = false;
        if (B.ft == 'E') {
            if (W.qdn.q) {  // [router logits (BF16 gate) | latent input (INT8)]
                gemm(K, K.scb, D, W.down, NE, D, K.rlog, NE + LAT, T);
                lin(K, K.scb, D, nullptr, W.qdn, LAT, D, K.xlat, LAT, T);
            } else gemm(K, K.scb, D, W.down, NE + LAT, D, K.rlog, NE + LAT, T);  // [router logits | latent input]
            if (!W.qdn.q) CK(cudaMemcpy2DAsync(K.xlat, LAT * 4, K.rlog + NE, (NE + LAT) * 4, LAT * 4, T, cudaMemcpyDeviceToDevice, st));
            const int plus = 2 + (B.mt != 'M' ? attn_rounds(e, pos0 + T) * ((T + ARB - 1) / ARB) : 0);
            const bool gpu_pf = (e->rk[0].stg[0] && T > e->dec_rows);
            const bool need_cpu = !gpu_pf && !e->decode_no_cpu;
            if (moe_frag() && K.mws && K.pool && T <= e->dec_rows && e->route1) {
                k_route_decode(K.rlog, NE + LAT, W.rbias, nullptr, T, K.rid, K.rw, K.smap + (size_t)B.moe * NE, K.xlat, K.pfl, nullptr, K.mws, K.dseq, plus, B.moe,
                               nullptr, nullptr, nullptr, nullptr, st, need_cpu && r == 0);
                if (need_cpu && r == 0) publish_side(e, K, T, B.moe);
            } else {
                k_router(K.rlog, NE + LAT, W.rbias, T, K.rid, K.rw, st);
                if (K.pool && T <= e->dec_rows) k_moe_assign(K.rid, K.smap + (size_t)B.moe * NE, T, e->coop, K.pfl, r == 0 ? e->h_pfl : nullptr, st, moe_frag() ? K.mws : nullptr, K.xlat);
                if (r == 0 && need_cpu)
                    k_publish_route(K.rid, K.rw, K.xlat, T, K.dseq, plus, B.moe, 0, e->h_ids, e->h_wts, e->h_xlat, e->job, st);
            }
            M("router");
        }
        // mixer
        if (B.mt == 'M') {
            lin(K, K.hb_, D, W.wqkvz, W.qwqkvz, LDQ, D, K.qkvz, LDQ, T);
            M("gdp_in");
            // verify (2..VMAX rows): the fused prep also keeps what accept() needs to roll this layer back to any row
            if (verify && T >= 2 && T <= VMAX)
                k_gdp_prep(K.qkvz, LDQ, K.qkvz + CC + GZ, LDQ, K.conv[B.gdp], W.conv, W.alog, W.dtb, T, gh, K.co, K.ldec, K.beta, st, K.cs_save[B.gdp], K.cin[B.gdp]);
            else
                k_gdp_prep(K.qkvz, LDQ, K.qkvz + CC + GZ, LDQ, K.conv[B.gdp], W.conv, W.alog, W.dtb, T, gh, K.co, K.ldec, K.beta, st);
            if (e->gdp_chunk && T >= 256 && !verify && K.gdp_ws && K.gdp_ws_b >= gdp_chunk_ws_bytes(T, gh))
                k_gdp_scan_chunk(K.co, K.ldec, K.beta, K.ssm[B.gdp], T, gh, K.go, K.gdp_ws, K.gdp_ws_b, st);
            else
                k_gdp_scan(K.co, nullptr, nullptr, K.ldec, K.beta, K.ssm[B.gdp], T, gh, K.go, st, verify ? K.srow[B.gdp] : nullptr);
            k_gdp_out(K.go, K.qkvz, LDQ, W.onorm, T, gh, K.yb, st);
            M("gdp_core");
            lin(K, K.yb, GZ, W.wo, W.qwo, D, GZ, K.part, D, T);
            M("gdp_out");
        } else {
            attn_block(e, K, r, B, W, T, pos0, dp, L, st);
            M("mqa");
        }
        if (B.ft) ar_wide(e, K, r, T, B.a_wr, B.a_ret, 1, B.f_read, W.fnorm, K.fb, nullptr, nullptr, nullptr);
        else next_reads(b, B.a_wr, B.a_ret);
        M("ar_mix");
        if (B.ft) {
            if (B.ft == '-') {
                const int nf = K.nf;
                lin(K, K.fb, D, W.dw1, W.qdw1, nf, D, K.g, nf, T);
                k_crelu2_bf(K.g, T * nf, K.ab, st);
                lin(K, K.ab, nf, W.dw2, W.qdw2, D, nf, K.part, D, T);
                M("dense");
            } else {
                const int ns = K.ns, nl = K.nl;
                lin(K, K.fb, D, W.sw1, W.qsw1, ns, D, K.g, ns, T);
                k_crelu2_bf(K.g, T * ns, K.ab, st);
                lin(K, K.ab, ns, W.sw2, W.qsw2, D, ns, K.part, D, T);
                M("shared");
                // routed experts: GPU part (resident slices at decode, everything at prefill); the CPU lane adds the rest
                const bool gpu_pf = (K.stg[0] && T > e->dec_rows);
                if (gpu_pf) moe_prefill_gpu(e, K, r, B.moe, T);
                else if (K.pool) k_moe_decode(K.xlat, K.rid, K.rw, K.pfl, K.smap + (size_t)B.moe * NE, K.pool, K.hexp[B.moe], K.exp_off, K.ehr, T, K.act, K.lat, st, K.mws);
                else CK(cudaMemsetAsync(K.lat, 0, (size_t)T * LAT * 4, st));
                M("moe_gpu");
                // During GPU prefill (gpu_pf) or CPU-lane-disabled decode, 100% of experts ran on GPU: skip CPU wait!
                // Keep exact FP32 (ar_bf=false) on MoE latent all-reduce for zero accuracy loss!
                allreduce(e, K, r, K.lat, K.lat, T * LAT, (gpu_pf || e->decode_no_cpu) ? 0 : 1, nullptr, nullptr, false, gpu_pf);
                M("ar_lat_cpu");
                k_rms_bf(K.lat, W.lnorm, T, LAT, EPS, K.latb, st);
                lin(K, K.latb + K.nl0, LAT, W.up, W.qup, D, nl, K.part, D, T, 1.f);
                M("lat_up");
            }
            next_reads(b, B.f_wr, B.f_ret);
            M("ar_ffn");
        }
        if (dump && r == 0) {
            std::vector<float> h((size_t)T * NS * D);
            CK(cudaMemcpyAsync(h.data(), K.streams, h.size() * 4, cudaMemcpyDeviceToHost, st));
            CK(cudaStreamSynchronize(st));
            fwrite(h.data(), 4, h.size(), dump);
        }
    }
    publish_join(K);
    // final readout of every row (the MTP drafter reads them), head on the last row or on every verify row
    k_wide_read_norm(K.streams, T, e->ro, K.fnorm, K.hfin, nullptr, st);
    const int nv = K.nv, nv0 = K.nv0, nh = verify ? T : 1;
    lin(K, K.hfin + (size_t)(T - nh) * D, D, K.head, K.qhead, nv, D, K.logits, nv, nh);
    k_logit_stats(K.logits, nv, nh, nv0, K.lstat, st, K.lcand, K.lncand, 6.f);
    CK(cudaMemcpyAsync(e->h_lstat + (size_t)r * VMAX * 4, K.lstat, (size_t)nh * 16, cudaMemcpyDeviceToHost, st));
    CK(cudaMemcpyAsync(e->h_lcand + (size_t)r * VMAX * LCAND, K.lcand, sizeof(LogitCand) * (size_t)nh * LCAND, cudaMemcpyDeviceToHost, st));
    CK(cudaMemcpyAsync(e->h_lncand + (size_t)r * VMAX, K.lncand, sizeof(int) * (size_t)nh, cudaMemcpyDeviceToHost, st));
    if (!graph || e->force_logits)
        CK(cudaMemcpy2DAsync(e->h_logits + nv0, (size_t)VOCAB * 4, K.logits, (size_t)nv * 4, (size_t)nv * 4, nh, cudaMemcpyDeviceToHost, st));
    M("head");
    if (!graph) CK(cudaStreamSynchronize(st));
    if (P) g_prof.flush();
}
// MTP drafter (single residual stream): x = mtp_linear([norm_e(emb) | norm_h(h)]); x += attn(attention_norm(x));
// x += moe(ffn_norm(x)) + shared(ffn_norm(x)); out = mtp_norm(x); draft logits of the last row. Hidden rows in K.hsrc.
static int mtp_run(Engine* e, const int* toks, int T, int pos0, int hrow0, int ffn = 1, bool want_argmax = true,
                   const int* img_pos = nullptr, const uint16_t* img_emb = nullptr, int n_img = 0, int base_idx = 0);
static void rank_mtp(Engine* e, int r, int T, int pos0, bool graph, int ffn = 1) {
    Rank& K = e->rk[r];
    cudaStream_t st = K.st;
    const int R = e->R, mb = e->nb_main;
    const Block& B = e->blocks[mb];
    const BlockW& W = K.bw[mb];
    const bool P = r == 0 && !graph && g_prof.on;
    auto M = [&](const char* n) { if (P) g_prof.mark(n, st); };
    M("start");
    CK(cudaMemcpyAsync(K.dpos, K.hpos, 4, cudaMemcpyHostToDevice, st));
    const int* dp = graph ? K.dpos : nullptr;
    const int L = pos0 + T;
    CK(cudaMemcpyAsync(K.emb, e->h_emb, (size_t)T * D * 2, cudaMemcpyHostToDevice, st));
    k_rms_b2b(K.emb, K.mnorm_e, T, D, EPS, K.scb, st);
    k_rms_b2b(K.hsrc, K.mnorm_h, T, D, EPS, K.lnb, st);
    const int kc = K.mtp_kc;
    if (K.mtp_split_half) {
        const bf16* xin = r < R / 2 ? K.scb + (size_t)r * kc : K.lnb + (size_t)(r - R / 2) * kc;
        lin(K, xin, D, K.mtpl, K.qmtpl, D, kc, K.part, D, T);
    } else {
        // Pack [scb[:, dc0..+dc] | lnb[:, dc0..+dc]] into K.ab ([T][2*dc]) for R in {1, 3, 5, 6, 7}
        CK(cudaMemcpy2DAsync(K.ab, (size_t)kc * 2, K.scb + K.dc0, (size_t)D * 2, (size_t)K.dc * 2, T, cudaMemcpyDeviceToDevice, st));
        CK(cudaMemcpy2DAsync(K.ab + K.dc, (size_t)kc * 2, K.lnb + K.dc0, (size_t)D * 2, (size_t)K.dc * 2, T, cudaMemcpyDeviceToDevice, st));
        lin(K, K.ab, kc, K.mtpl, K.qmtpl, D, kc, K.part, D, T);
    }
    allreduce(e, K, r, K.part, K.mx, T * D, 0, nullptr, nullptr, true, T > e->dec_rows);
    M("m_in");
    k_rms_bf(K.mx, W.anorm, T, D, EPS, K.hb_, st);
    attn_block(e, K, r, B, W, T, pos0, dp, L, st, !ffn);
    M("m_attn");
    if (!ffn) {  // prefill / lookup catch-up: only the drafter's KV & indexer keys are needed (skip MQA/owo/allreduce!)
        if (!graph) CK(cudaStreamSynchronize(st));
        if (P) g_prof.flush();
        return;
    }
    allreduce(e, K, r, K.part, K.upd, T * D, 0, nullptr, nullptr, true, T > e->dec_rows);
    M("m_ar_attn");
    // only the last row's output is read (the next draft): experts, shared expert and head on that row alone
    float* x1 = K.mx + (size_t)(T - 1) * D;
    k_add_f32(x1, K.upd + (size_t)(T - 1) * D, (size_t)D, st);
    T = 1;
    k_rms_bf(x1, W.fnorm, T, D, EPS, K.fb, st);
    if (W.qdn.q) {
        gemm(K, K.fb, D, W.down, NE, D, K.rlog, NE + LAT, T);
        lin(K, K.fb, D, nullptr, W.qdn, LAT, D, K.xlat, LAT, T);
    } else gemm(K, K.fb, D, W.down, NE + LAT, D, K.rlog, NE + LAT, T);
    if (!W.qdn.q) CK(cudaMemcpy2DAsync(K.xlat, LAT * 4, K.rlog + NE, (NE + LAT) * 4, LAT * 4, T, cudaMemcpyDeviceToDevice, st));
    const int* steer = (e->draft_steer && K.pool) ? K.smap + (size_t)B.moe * NE : nullptr;
    const bool need_cpu = !e->decode_no_cpu;
    const bool route1 = moe_frag() && K.mws && K.pool && T <= e->dec_rows && e->route1;
    if (route1) {
        k_route_decode(K.rlog, NE + LAT, W.rbias, steer, T, K.rid, K.rw, K.smap + (size_t)B.moe * NE, K.xlat, K.pfl, nullptr, K.mws, K.dseq, 1, B.moe, nullptr,
                       nullptr, nullptr, nullptr, st, need_cpu && r == 0);
        if (need_cpu && r == 0) publish_side(e, K, T, B.moe);
    } else {
        k_router(K.rlog, NE + LAT, W.rbias, T, K.rid, K.rw, st, steer);
        if (K.pool && T <= e->dec_rows) k_moe_assign(K.rid, K.smap + (size_t)B.moe * NE, T, e->coop, K.pfl, r == 0 ? e->h_pfl : nullptr, st, moe_frag() ? K.mws : nullptr, K.xlat);
    }
    if (r == 0 && !route1 && need_cpu)
        k_publish_route(K.rid, K.rw, K.xlat, T, K.dseq, 1, B.moe, (e->rk[0].stg[0] && T > e->dec_rows) ? 1 : 0, e->h_ids, e->h_wts, e->h_xlat, e->job, st);
    M("m_router");
    const int ns = K.ns, nl = K.nl;
    lin(K, K.fb, D, W.sw1, W.qsw1, ns, D, K.g, ns, T);
    k_crelu2_bf(K.g, T * ns, K.ab, st);
    lin(K, K.ab, ns, W.sw2, W.qsw2, D, ns, K.part, D, T);
    M("m_shared");
    if (K.stg[0] && T > e->dec_rows) moe_prefill_gpu(e, K, r, B.moe, T);
    else if (K.pool) k_moe_decode(K.xlat, K.rid, K.rw, K.pfl, K.smap + (size_t)B.moe * NE, K.pool, K.hexp[B.moe], K.exp_off, K.ehr, T, K.act, K.lat, st, K.mws);
    else CK(cudaMemsetAsync(K.lat, 0, (size_t)T * LAT * 4, st));
    M("m_moe_gpu");
    allreduce(e, K, r, K.lat, K.lat, T * LAT, need_cpu ? 1 : 0, nullptr, nullptr, false);
    M("m_ar_lat_cpu");
    k_rms_bf(K.lat, W.lnorm, T, LAT, EPS, K.latb, st);
    lin(K, K.latb + K.nl0, LAT, W.up, W.qup, D, nl, K.part, D, T, 1.f);
    allreduce(e, K, r, K.part, K.upd, T * D, 0);
    M("m_lat_up_ar");
    k_add_f32(x1, K.upd, (size_t)D, st);
    k_rms_bf(x1, K.mnorm, 1, D, EPS, K.mh, st);
    const int nv = K.nv, nv0 = K.nv0;
    publish_join(K);
    lin(K, K.mh, D, K.head, K.qhead, nv, D, K.logits, nv, 1);
    k_logit_stats(K.logits, nv, 1, nv0, K.lstat, st, K.lcand, K.lncand, 6.f);
    CK(cudaMemcpyAsync(e->h_mlstat + (size_t)r * 4, K.lstat, 16, cudaMemcpyDeviceToHost, st));
    CK(cudaMemcpyAsync(e->h_mlcand + (size_t)r * LCAND, K.lcand, sizeof(LogitCand) * LCAND, cudaMemcpyDeviceToHost, st));
    CK(cudaMemcpyAsync(e->h_mlncand + r, K.lncand, sizeof(int), cudaMemcpyDeviceToHost, st));
    if (!graph || e->force_logits)
        CK(cudaMemcpyAsync(e->h_mlogits + nv0, K.logits, (size_t)nv * 4, cudaMemcpyDeviceToHost, st));
    M("m_head");
    if (!graph) CK(cudaStreamSynchronize(st));
    if (P) g_prof.flush();
}
static void rank_mtp_graph(Engine* e, int r, int pos0, int T) {
    Rank& K = e->rk[r];
    const bool win = e->mtp_win && e->kv_uni;
    const int mode = win ? 0 : ((pos0 + T > ITOPK ? 1 : 0) | (xchg_now(e, pos0 + T) ? 2 : 0));
    cudaGraphExec_t& gx = K.gm[mode][T];
    if (!gx) {
        cudaGraph_t g;
        CK(cudaStreamBeginCapture(K.st, cudaStreamCaptureModeThreadLocal));
        rank_mtp(e, r, T, pos0, true);
        CK(cudaStreamEndCapture(K.st, &g));
        CK(cudaGraphInstantiate(&gx, g, 0));
        CK(cudaGraphDestroy(g));
    }
    CK(cudaGraphLaunch(gx, K.st));
    CK(cudaStreamSynchronize(K.st));
}
static void rank_mtp_kv_graph(Engine* e, int r, int pos0, int T) {
    Rank& K = e->rk[r];
    cudaGraphExec_t& gx = K.gmkv[T];
    if (!gx) {
        cudaGraph_t g;
        CK(cudaStreamBeginCapture(K.st, cudaStreamCaptureModeThreadLocal));
        rank_mtp(e, r, T, pos0, true, 0);
        CK(cudaStreamEndCapture(K.st, &g));
        CK(cudaGraphInstantiate(&gx, g, 0));
        CK(cudaGraphDestroy(g));
    }
    CK(cudaGraphLaunch(gx, K.st));
    CK(cudaStreamSynchronize(K.st));
}
// one decode token through a captured graph (captured on first use per attention mode)
static void rank_decode_graph(Engine* e, int r, int pos0, int T = 1) {
    Rank& K = e->rk[r];
    const int mode = (pos0 + T > ITOPK ? 1 : 0) | (xchg_now(e, pos0 + T) ? 2 : 0);
    cudaGraphExec_t& gx = T == 1 ? K.gx[mode] : K.gv[mode][T];
    if (!gx) {
        cudaGraph_t g;
        CK(cudaStreamBeginCapture(K.st, cudaStreamCaptureModeThreadLocal));
        rank_forward(e, r, T, pos0, nullptr, true, T > 1);
        CK(cudaStreamEndCapture(K.st, &g));
        CK(cudaGraphInstantiate(&gx, g, 0));
        CK(cudaGraphDestroy(g));
    }
    CK(cudaGraphLaunch(gx, K.st));
    CK(cudaStreamSynchronize(K.st));
}

static size_t free_min(Engine* e) {
    size_t fmin = SIZE_MAX;
    for (int r = 0; r < e->R; r++) {
        CK(cudaSetDevice(e->rk[r].dev));
        size_t fr, tot;
        CK(cudaMemGetInfo(&fr, &tot));
        fmin = std::min(fmin, fr);
    }
    return fmin;
}
static size_t eff_margin(const Engine* e) { return e->vmargin + e->vram_hold_bytes; }
static void archive_pressure(Engine* e, size_t upcoming_bytes = 0);
// Hand at least 'bytes' (whole chunks) of the expert pool's tail back to CUDA on every rank (supports heterogeneous M5_TP_GROUPS).
static void pool_shrink(Engine* e, size_t bytes) {
    admit_poll(e, true);  // no upload may target a slot that goes away
    const size_t CH = e->pool_chunk;
    const size_t req_ch = (bytes + CH - 1) / CH;
    if (!req_ch) return;
    int ns = e->nslots;
    for (int r = 0; r < e->R; r++) {
        const size_t mapped = e->rk[r].poolr.mapped;
        const size_t drop = std::min(req_ch * CH, mapped);
        const int nsr = (int)std::min<size_t>((size_t)e->nmoe * NE, (mapped - drop) / e->rk[r].expr);
        ns = std::min(ns, nsr);
    }
    if (ns >= e->nslots) return;
    for (int s = ns; s < e->nslots; s++) {
        const int g = e->slot_owner[s];
        if (g >= 0) { e->res_slot[g] = -1; e->resident[g] = 0; }
    }
    e->slot_owner.resize(ns);
    e->nslots = ns;
    pool_run(e, [&](int r) {
        Rank& K = e->rk[r];
        CK(cudaMemcpyAsync(K.smap, e->res_slot.data(), sizeof(int) * e->res_slot.size(), cudaMemcpyHostToDevice, K.st));
        CK(cudaStreamSynchronize(K.st));
        if (K.pst) CK(cudaStreamSynchronize(K.pst));
        if (K.cst) CK(cudaStreamSynchronize(K.cst));
        const size_t keep_b = ((size_t)ns * K.expr + CH - 1) / CH * CH;
        while (K.poolr.mapped > keep_b && !K.poolr.h.empty()) vr_shrink_last(K.poolr);
    });
    if (e->check_pool > 0) verify_pool_integrity(e, "pool_shrink");
}
// Map pool chunks into the free VRAM above the margin (supports heterogeneous M5_TP_GROUPS; next rebalance fills empty slots).
static void pool_grow(Engine* e) {
    if (e->vram_hold_bytes > 0) return;  // vision encoder holds a VRAM loan: never steal borrowed pages back until vram_release()!
    const size_t CH = e->pool_chunk;
    const size_t margin = eff_margin(e);
    int ns_max = e->nmoe * NE;
    for (int r = 0; r < e->R; r++) {
        Rank& K = e->rk[r];
        CK(cudaSetDevice(K.dev));
        size_t fr = 0, tot = 0;
        CK(cudaMemGetInfo(&fr, &tot));
        const size_t add_ch = std::min(fr > margin ? (fr - margin) / CH : 0, (K.poolr.reserved - K.poolr.mapped) / CH);
        const size_t tot_mapped = K.poolr.mapped + add_ch * CH;
        ns_max = std::min(ns_max, (int)std::min<size_t>((size_t)e->nmoe * NE, tot_mapped / K.expr));
    }
    if (ns_max <= e->nslots) return;
    pool_run(e, [&](int r) {
        Rank& K = e->rk[r];
        const size_t want_b = std::min(K.poolr.reserved, ((size_t)ns_max * K.expr + CH - 1) / CH * CH);
        while (K.poolr.mapped + CH <= want_b) vr_grow(K.poolr, CH, K.dev);
    });
    int actual = e->nmoe * NE;
    for (int r = 0; r < e->R; r++)
        actual = std::min(actual, (int)std::min<size_t>((size_t)e->nmoe * NE, e->rk[r].poolr.mapped / e->rk[r].expr));
    e->nslots = std::max(e->nslots, actual);
    e->slot_owner.resize(e->nslots, -1);
    if (e->check_pool > 0) verify_pool_integrity(e, "pool_grow");
}
// Make the KV cache hold positions [0, need): map pages of local rows, taking VRAM from the expert pool when needed.
// unified KV: positions [0, need) -> replicated indexer keys (8192-position pages, 2 MB per layer), this rank's split
// keys above irep (8192-row pages), host K/V pages registered (32768 positions, 16 MB per K/V per layer)
static void kv_fit_uni(Engine* e, int need, bool allow_lc = true) {
    need = std::min(need, e->cfg.max_ctx);
    // Tiered lazy line cache: 0 (<=4K) -> 16K (<=16K) -> 32K (<=32K) -> u_nc (64K max). Zero hash collisions up to 64K!
    int nc_t = e->u_nc_cur, lg_t = e->u_lognc_cur;
    if (allow_lc && need > (e->u_nr - RING_GUARD)) {
        int lg = std::min(14, e->u_lognc);
        while (lg < e->u_lognc && (1 << lg) < need) lg++;
        if ((1 << lg) > nc_t) { nc_t = 1 << lg; lg_t = lg; }
    }
    const bool grow_lc = nc_t > e->u_nc_cur;
    if (need <= e->kv_cap && !grow_lc) return;
    const int R = e->R, irep = std::min(e->u_irep, e->cfg.max_ctx);
    if (e->uhk.empty()) {  // reserve host K/V for max_ctx positions (NUMA-interleaved across all sockets; pages registered as ctx grows)
        const size_t nb = (size_t)((e->cfg.max_ctx + 32767) / 32768 * 32768) * HD * 2;
        for (int i = 0; i < 2 * e->natt; i++) {
            void* hp = mmap(nullptr, nb, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
            if (hp == MAP_FAILED) { fprintf(stderr, "[m5] host KV reserve failed\n"); abort(); }
            numa_interleave_range(hp, nb);
            (i & 1 ? e->uhv : e->uhk).push_back((bf16*)hp);
        }
    }
    const int rep_t = std::max(e->u_rep, std::min(irep, (need + 8191) / 8192 * 8192));
    const int spl_t = std::max(e->u_spl, need > irep ? ((need - irep + KB * R - 1) / (KB * R) * KB + 8191) / 8192 * 8192 : 0);
    const int host_t = std::max(e->u_host, (need + 32767) / 32768 * 32768);
    const size_t g = vgran(e->rk[0].dev);
    const size_t lc_delta_b = grow_lc ? (((size_t)(nc_t - e->u_nc_cur) * HD * 2 + g - 1) / g * g) : 0;
    const size_t bytes = ((size_t)(rep_t - e->u_rep) + (size_t)(spl_t - e->u_spl)) * IHD * 2 * e->natt + 2 * lc_delta_b * e->natt;
    if (bytes && e->nslots > 0) {
        const size_t fmin = free_min(e);
        const size_t margin = eff_margin(e);
        if (fmin < bytes + margin) pool_shrink(e, bytes + margin - fmin);
    }
    pool_run(e, [&](int r) {
        Rank& K = e->rk[r];
        for (int i = 0; i < e->natt; i++) {
            if (grow_lc) {
                vr_grow(K.ukbr[i], lc_delta_b, K.dev);
                vr_grow(K.uvbr[i], lc_delta_b, K.dev);
                // Preserve existing [0..u_nc_cur-1] entries (since p & (nc_t-1) == p for p < u_nc_cur!); only clear new upper half
                CK(cudaMemsetAsync(K.utag[i] + e->u_nc_cur, 0xff, (size_t)(nc_t - e->u_nc_cur) * 4, K.st));
            }
            for (int p = e->u_rep; p < rep_t; p += 8192) vr_grow(K.ikrr[i], (size_t)8192 * IHD * 2, K.dev);
            for (int p = e->u_spl; p < spl_t; p += 8192) vr_grow(K.iksr[i], (size_t)8192 * IHD * 2, K.dev);
        }
        if (grow_lc) {
            CK(cudaStreamSynchronize(K.st));
            // Decode graphs bake u_nc_cur/u_lognc_cur; clear on tier change (rare: 4K/16K/32K crossings)
            for (auto& gx : K.gx) if (gx) { CK(cudaGraphExecDestroy(gx)); gx = nullptr; }
            for (auto& m : K.gv) for (auto& gx : m) if (gx) { CK(cudaGraphExecDestroy(gx)); gx = nullptr; }
            for (auto& m : K.gm) for (auto& gx : m) if (gx) { CK(cudaGraphExecDestroy(gx)); gx = nullptr; }
            for (auto& gx : K.gmkv) if (gx) { CK(cudaGraphExecDestroy(gx)); gx = nullptr; }
        }
    });
    if (grow_lc) { e->u_nc_cur = nc_t; e->u_lognc_cur = lg_t; e->u_lc_mapped = true; }
    if (host_t > e->u_host) {
        // Keep [0..32768) as segment 0 so kv_trim() can always unregister segments >= 1 cleanly in 1-to-1 match.
        auto reg_seg = [&](int p0, int p1) {
            if (p1 <= p0) return;
            const size_t off = (size_t)p0 * HD, nb = (size_t)(p1 - p0) * HD * 2;
            archive_pressure(e, nb * (size_t)(2 * e->natt));  // evict idle RAM archives before growing pinned host KV (0 B swap)
            e->u_host_segs.push_back(p0);
            // Parallel THP pre-fault across ranks (avoids slow 4KB serial page faults inside cudaHostRegister!)
            pool_run(e, [&](int r) {
                for (int idx = r; idx < 2 * e->natt; idx += e->R) {
                    bf16* hb = (idx & 1) ? e->uhv[idx >> 1] : e->uhk[idx >> 1];
                    char* base = reinterpret_cast<char*>(hb + off);
                    madvise(base, nb, MADV_HUGEPAGE);
                    for (size_t b = 0; b < nb; b += (2u << 20)) base[b] = 0;
                }
            });
            CK(cudaSetDevice(e->rk[0].dev));
            for (int i = 0; i < e->natt; i++) {
                CK(cudaHostRegister(e->uhk[i] + off, nb, cudaHostRegisterMapped | cudaHostRegisterPortable));
                CK(cudaHostRegister(e->uhv[i] + off, nb, cudaHostRegisterMapped | cudaHostRegisterPortable));
            }
        };
        if (e->u_host == 0 && host_t > 32768) {
            reg_seg(0, 32768);
            reg_seg(32768, host_t);
        } else {
            reg_seg(e->u_host, host_t);
        }
    }
    e->u_rep = rep_t;
    e->u_spl = spl_t;
    e->u_host = host_t;
    e->kv_cap = std::min({e->cfg.max_ctx, host_t, rep_t < irep ? rep_t : irep + spl_t / KB * KB * R});
    if (e->cfg.verbose) fprintf(stderr, "[m5] KV cache now %d positions (line cache %d); %d expert slots per GPU\n", e->kv_cap, e->u_nc_cur, e->nslots);
}
// unified KV, new conversation or a rewind: forget the line caches; rewind to pos: the rings get the host rows of the
// positions just before pos back (another branch may have overwritten their slots)
static void ukv_rewind(Engine* e, int pos) {
    const int lo = std::max(0, pos - e->u_nr);
    pool_run(e, [&](int r) {
        Rank& K = e->rk[r];
        for (int i = 0; i < e->natt; i++) {
            CK(cudaMemsetAsync(K.utag[i], 0xff, (size_t)e->u_nc * 4, K.st));
            for (int p = lo; p < pos;) {  // contiguous runs of ring slots
                const int s = p % e->u_nr, n = std::min(pos - p, e->u_nr - s);
                CK(cudaMemcpyAsync(K.ukb[i] + (size_t)s * HD, e->uhk[i] + (size_t)p * HD, (size_t)n * HD * 2, cudaMemcpyHostToDevice, K.st));
                CK(cudaMemcpyAsync(K.uvb[i] + (size_t)s * HD, e->uhv[i] + (size_t)p * HD, (size_t)n * HD * 2, cudaMemcpyHostToDevice, K.st));
                p += n;
            }
        }
        CK(cudaStreamSynchronize(K.st));
    });
}
static void kv_fit(Engine* e, int need, bool allow_lc) {
    if (e->kv_uni) { kv_fit_uni(e, need, allow_lc); return; }
    if (!e->kv_dyn || need <= e->kv_cap) return;
    const int PL = e->kv_pl;
    const int lneed = e->kv_split ? kv_local_n(std::min(need, e->cfg.max_ctx), 0, e->R) : std::min(need, e->cfg.max_ctx);  // rank 0 holds the most
    const int lcap = std::min((lneed + PL - 1) / PL * PL, (e->kv_split ? e->lds : (e->cfg.max_ctx + PL - 1) / PL * PL));
    const int pages = (lcap - e->kv_lcap) / PL;
    if (pages <= 0) return;
    const size_t bytes = (size_t)pages * e->natt * PL * ((e->kv_ring ? 0 : 2 * HD) + IHD) * 2;
    if (e->nslots > 0) {
        const size_t fmin = free_min(e);
        const size_t margin = eff_margin(e);
        if (fmin < bytes + margin) pool_shrink(e, bytes + margin - fmin);
    }
    pool_run(e, [&](int r) {
        Rank& K = e->rk[r];
        for (int p = 0; p < pages; p++)
            for (int i = 0; i < e->natt; i++) {
                if (e->kv_ring) {
                    const size_t off = (size_t)(e->kv_lcap + p * PL) * HD, nb = (size_t)PL * HD * 2;
                    for (bf16* hb : {K.hk[i], K.hv[i]}) {
                        madvise(hb + off, nb, MADV_HUGEPAGE);
                        CK(cudaHostRegister(hb + off, nb, cudaHostRegisterMapped | cudaHostRegisterPortable));
                    }
                } else {
                    vr_grow(K.kvr[3 * i], (size_t)PL * HD * 2, K.dev);
                    vr_grow(K.kvr[3 * i + 1], (size_t)PL * HD * 2, K.dev);
                }
                vr_grow(K.kvr[3 * i + 2], (size_t)PL * IHD * 2, K.dev);
            }
    });
    e->kv_lcap = lcap;
    e->kv_cap = std::min(e->cfg.max_ctx, e->kv_split ? lcap * e->R : lcap);
    if (e->cfg.verbose) fprintf(stderr, "[m5] KV cache now %d positions (%d rows per GPU); %d expert slots per GPU\n", e->kv_cap, lcap, e->nslots);
}
// New conversation: drop the KV pages beyond the first one and give the VRAM back to the expert pool.
static void kv_trim(Engine* e) {
    if (e->kv_uni) {  // back to the first page of replicated keys and host rows; unmap lazy line cache & split keys
        ukv_rewind(e, 0);
        if (e->u_rep <= 8192 && e->u_spl == 0 && e->u_host <= 32768 && !e->u_lc_mapped) return;
        pool_run(e, [&](int r) {
            Rank& K = e->rk[r];
            for (int i = 0; i < e->natt; i++) {
                while (K.ukbr[i].h.size() > 1) vr_shrink_last(K.ukbr[i]);
                while (K.uvbr[i].h.size() > 1) vr_shrink_last(K.uvbr[i]);
                while (K.ikrr[i].h.size() > 1) vr_shrink_last(K.ikrr[i]);
                while (!K.iksr[i].h.empty()) vr_shrink_last(K.iksr[i]);
            }
            if (e->u_lc_mapped) {
                for (auto& gx : K.gx) if (gx) { CK(cudaGraphExecDestroy(gx)); gx = nullptr; }
                for (auto& m : K.gv) for (auto& gx : m) if (gx) { CK(cudaGraphExecDestroy(gx)); gx = nullptr; }
                for (auto& m : K.gm) for (auto& gx : m) if (gx) { CK(cudaGraphExecDestroy(gx)); gx = nullptr; }
                for (auto& gx : K.gmkv) if (gx) { CK(cudaGraphExecDestroy(gx)); gx = nullptr; }
            }
        });
        e->u_lc_mapped = false;
        e->u_nc_cur = 0;
        e->u_lognc_cur = 0;
        e->u_lc_contig = 0;
        CK(cudaSetDevice(e->rk[0].dev));
        if (e->u_host_segs.size() > 1) {
            for (size_t s = 1; s < e->u_host_segs.size(); s++) {
                const int p0 = e->u_host_segs[s];
                const int p1 = (s + 1 < e->u_host_segs.size()) ? e->u_host_segs[s + 1] : e->u_host;
                const size_t off = (size_t)p0 * HD, nb = (size_t)(p1 - p0) * HD * 2;
                for (int i = 0; i < e->natt; i++) {
                    CK(cudaHostUnregister(e->uhk[i] + off));
                    madvise(e->uhk[i] + off, nb, MADV_DONTNEED);
                    CK(cudaHostUnregister(e->uhv[i] + off));
                    madvise(e->uhv[i] + off, nb, MADV_DONTNEED);
                }
            }
            const int kept_end = e->u_host_segs[1];
            e->u_host_segs.resize(1);
            e->u_host = kept_end;
        }
        e->u_rep = std::min(e->u_rep, 8192);
        e->u_spl = 0;
        e->kv_cap = std::min({e->cfg.max_ctx, e->u_host, e->u_rep});
        for (auto& sp : e->snap_pos) if (sp > e->kv_cap) sp = -1;
        if (e->nslots > 0 || e->rk[0].poolr.reserved) pool_grow(e);
        if (e->cfg.verbose) fprintf(stderr, "[m5] KV cache back to %d positions; %d expert slots per GPU\n", e->kv_cap, e->nslots);
        return;
    }
    if (!e->kv_dyn || e->kv_lcap <= e->kv_pl) return;
    const int pages = (e->kv_lcap - e->kv_pl) / e->kv_pl;
    pool_run(e, [&](int r) {
        Rank& K = e->rk[r];
        for (int p = 0; p < pages; p++)
            for (int i = 0; i < e->natt; i++) {
                if (e->kv_ring) {
                    const size_t off = (size_t)(e->kv_lcap - (p + 1) * e->kv_pl) * HD, nb = (size_t)e->kv_pl * HD * 2;
                    for (bf16* hb : {K.hk[i], K.hv[i]}) {
                        CK(cudaHostUnregister(hb + off));
                        madvise(hb + off, nb, MADV_DONTNEED);
                    }
                    vr_shrink_last(K.kvr[3 * i + 2]);
                } else {
                    for (int a = 0; a < 3; a++) vr_shrink_last(K.kvr[3 * i + a]);
                }
            }
    });
    e->kv_lcap = e->kv_pl;
    e->kv_cap = std::min(e->cfg.max_ctx, e->kv_split ? e->kv_lcap * e->R : e->kv_lcap);
    for (auto& sp : e->snap_pos) if (sp > e->kv_cap) sp = -1;  // their KV is gone
    if (e->nslots > 0 || e->rk[0].poolr.reserved) pool_grow(e);
    if (e->cfg.verbose) fprintf(stderr, "[m5] KV cache back to %d positions; %d expert slots per GPU\n", e->kv_cap, e->nslots);
}
// a forward of more than td rows: bind its activations in a slab lent from the expert pool's tail (the experts in
// those chunks go back to the CPU lane until the next rebalance after unlend refills the regrown slots)
static void lend(Engine* e, int T) {
    if (e->lent || !e->kv_dyn) return;
    size_t bytes = 0;
    for (int r = 0; r < e->R; r++) bytes = std::max(bytes, acts_bind(e, e->rk[r], nullptr, (size_t)T, true));
    const size_t g = vgran(e->rk[0].dev);
    bytes = (bytes + g - 1) / g * g;
    if (e->nslots > 0) {
        const size_t fmin = free_min(e);
        const size_t margin = eff_margin(e);
        if (fmin < bytes + margin) pool_shrink(e, bytes + margin - fmin);
    }
    pool_run(e, [&](int r) {
        Rank& K = e->rk[r];
        CK(cudaStreamSynchronize(K.st));
        vr_grow(K.pfr, bytes, K.dev);
        acts_bind(e, K, (char*)K.pfr.va, (size_t)T, true);
    });
    e->lent = true;
}
static void unlend(Engine* e) {
    if (!e->lent) return;
    pool_run(e, [&](int r) {
        Rank& K = e->rk[r];
        CK(cudaStreamSynchronize(K.st));
        if (K.pst) CK(cudaStreamSynchronize(K.pst));
        acts_bind(e, K, K.dslab, (size_t)e->td, false);
        vr_shrink_last(K.pfr);
    });
    e->lent = false;
    if (e->nslots > 0 || e->rk[0].poolr.reserved) pool_grow(e);
}
static void copy_embs(Engine* e, const int* tokens, int base_idx, int count,
                      const int* img_pos, const uint16_t* img_emb, int n_img) {
    int k = 0;
    if (n_img > 0 && img_pos && img_emb) {
        k = (int)(std::lower_bound(img_pos, img_pos + n_img, base_idx) - img_pos);
    }
    for (int i = 0; i < count; i++) {
        const int idx = base_idx + i;
        if (k < n_img && img_pos && img_emb && img_pos[k] == idx) {
            memcpy(e->h_emb + (size_t)i * D, img_emb + (size_t)k * D, (size_t)D * 2);
            k++;
        } else {
            const int tok = tokens[idx];
            const size_t safe_tok = (tok >= 0 && tok < VOCAB) ? (size_t)tok : 0;
            memcpy(e->h_emb + (size_t)i * D, e->tok_emb + safe_tok * D, (size_t)D * 2);
        }
    }
}
void vram_reserve(Engine* e, size_t bytes) {
    if (!e || bytes == 0) return;
    std::lock_guard<std::mutex> lk(e->vram_mu);
    e->vram_hold_bytes = std::max(e->vram_hold_bytes, bytes);
    if (!e->kv_dyn || e->nslots <= 0) return;
    admit_poll(e, true);
    const size_t fmin = free_min(e);
    const size_t margin = std::min(e->vmargin, e->vmargin_rt);
    if (fmin < bytes + margin) pool_shrink(e, bytes + margin - fmin);
    if (e->check_pool > 0) verify_pool_integrity(e, "vram_reserve");
}
void vram_release(Engine* e) {
    if (!e) return;
    std::lock_guard<std::mutex> lk(e->vram_mu);
    e->vram_hold_bytes = 0;
    if (!e->kv_dyn) return;
    if (e->nslots > 0 || e->rk[0].poolr.reserved) pool_grow(e);
    if (e->check_pool > 0) verify_pool_integrity(e, "vram_release");
}
size_t vram_lend(Engine* e, int dev, size_t bytes) {
    if (!e || e->rk.empty()) return 0;
    const int d = (dev >= 0 && dev < e->R) ? e->rk[dev].dev : e->rk[0].dev;
    if (bytes > 0) {
        vram_reserve(e, bytes);
    } else {
        vram_release(e);
    }
    size_t f = 0, tot = 0;
    CK(cudaSetDevice(d));
    CK(cudaMemGetInfo(&f, &tot));
    if (bytes > 0 && f < bytes) {
        // Borrow could not be satisfied: release hold so pool_grow() is not left blocked while caller retries or aborts
        vram_release(e);
        CK(cudaSetDevice(d));
        CK(cudaMemGetInfo(&f, &tot));
    }
    return f;
}
int forward(Engine* e, const int* tokens, int T, float* logits) {
    return forward_embeds(e, tokens, T, nullptr, nullptr, 0, logits);
}
int forward_embeds(Engine* e, const int* tokens, int T, const int* img_pos, const uint16_t* img_emb, int n_img, float* logits) {
    // Commit any previous verify forward whose caller didn't invoke accept() (e.g., M5_PROF_ROWS)
    if (e->ver_uncommitted) commit_verify_counts(e, e->vrows > 0 ? e->vrows : VMAX);
    if (T > e->dec_rows && !e->pend.empty()) admit_poll(e, true);  // ensure K.cst is free before prefill DMA!
    if (T > e->dec_rows && !e->counts_pf.empty()) std::fill(e->counts_pf.begin(), e->counts_pf.end(), 0.f);
    int done = 0;
    int best = -1;
    // Pre-grow unified KV ONCE upfront for the full prompt (batched THP cudaHostRegister + single pool_shrink
    // instead of ~35 mid-prefill 1s stalls across a 1M prompt!).
    if (T > e->dec_rows && e->kv_uni && e->pos + T <= e->cfg.max_ctx) {
        kv_fit(e, e->pos + T);
    }
    const bool lend_now = std::min(T, e->cfg.max_chunk) > e->td && e->kv_dyn && !e->lent;
    if (lend_now) lend(e, std::min(T, e->cfg.max_chunk));
    while (done < T) {
        if (done > 0 && aborted(e)) {
            if (lend_now) unlend(e);
            return -5;
        }
        const int n = std::min(T - done, e->cfg.max_chunk);
        if (e->pos + n > e->cfg.max_ctx) {
            if (lend_now) unlend(e);
            fprintf(stderr, "[m5] context full (%d)\n", e->cfg.max_ctx);
            return -1;
        }
        kv_fit(e, e->pos + n);
        copy_embs(e, tokens, done, n, img_pos, img_emb, n_img);
        FILE* dump = nullptr;
        if (!e->dump_path.empty()) { dump = fopen(e->dump_path.c_str(), "wb"); e->dump_path.clear(); }
        const int p0 = e->pos;
        for (int r = 0; r < e->R; r++) *e->rk[r].hpos = p0;
        const bool ver = e->verify_next && n <= VMAX;
        if (n <= (ver ? VMAX : 1) && !dump && !e->lent && e->graph_on) pool_run(e, [&](int r) { rank_decode_graph(e, r, p0, n); });
        else pool_run(e, [&](int r) { rank_forward(e, r, n, p0, dump, false, ver); });
        e->vrows = ver ? n : 0;
        e->vpos = p0;
        e->last_n = n;
        if (ver && n > 1 && e->lane.deferred_ver.load(std::memory_order_relaxed)) e->ver_uncommitted = true;
        if (dump) fclose(dump);
        e->pos += n;
        e->live_pos.store(e->pos, std::memory_order_release);
        if (e->kv_uni && e->u_nc_cur > 0 && p0 <= e->u_lc_contig && e->pos <= e->u_nc_cur) {
            e->u_lc_contig = std::max(e->u_lc_contig, e->pos);
        }
        e->hlast_row = n - 1;
        if (e->mtp_pf && !ver) {
            // drafter KV, one slot behind the chunk: slot p = (token p+1, hidden p) for p = p0-1 .. p0+n-2 (slot p0-1 from the
            // previous chunk's or the restored snapshot's last hidden row); the last row's slot waits for the next token
            const bool lag = p0 > 0 && e->hprev_pos == p0 - 1;
            const int m = lag ? n : n - 1;
            const int mtp_base = done + (lag ? 0 : 1);
            if (m > 0) mtp_run(e, tokens, m, lag ? p0 - 1 : p0, lag ? -2 : 0, 0, true, img_pos, img_emb, n_img, mtp_base);
            pool_run(e, [&](int r) {
                Rank& K = e->rk[r];
                CK(cudaMemcpyAsync(K.hprev, K.hfin + (size_t)(n - 1) * D, (size_t)D * 2, cudaMemcpyDeviceToDevice, K.st));
                CK(cudaStreamSynchronize(K.st));
            });
            e->hprev_pos = p0 + n - 1;
        } else e->hprev_pos = -1;
        done += n;
        // Cold-start multi-chunk VRAM expert warmup: populate empty VRAM expert slots right after Chunk 1 (0 evictions!)
        // so Chunks 2..N immediately hit VRAM (~33% hit rate) instead of streaming 512/512 cold experts for the whole prompt!
        if (done < T && e->nslots > 0 && T > e->dec_rows && !e->counts_pf.empty()) {
            int nfree = 0;
            for (int s = 0; s < e->nslots; s++) if (e->slot_owner[s] < 0) nfree++;
            if (nfree >= std::max(256, e->nslots / 4)) {
                const double tw0 = now_s();
                std::vector<float> wc = build_scores(e);
                for (size_t i = 0; i < e->counts_pf.size(); i++) wc[i] += e->counts_pf[i];
                std::vector<std::array<int, 3>> plan;
                adm_plan(e, wc, e->res_slot, e->slot_owner, e->nslots, /*budget=*/0, plan);
                adm_apply(e, plan, /*async=*/false);
                if (e->cfg.verbose && !plan.empty()) {
                    fprintf(stderr, "[m5] cold prefill warmup: populated %zu empty VRAM expert slots in %.2fs (remaining %d tok)\n",
                            plan.size(), now_s() - tw0, T - done);
                }
            }
        }
    }
    if (lend_now) unlend(e);
    if (e->nslots > 0) {
        if (!e->pend.empty()) admit_poll(e, false);  // commit uploads that finished
        if (T > e->dec_rows) {
            // Prefill warm cache (GLM pf_warm_cache pattern): gently blend bounded prefill histogram into DualEMA
            // and cap evictions at admit_prefill (default 384) with pf_min_hit>=2 so short prompts NEVER wipe 2400 warm experts!
            decay_counts(e, e->dual_ema ? e->ema_fast : 0.8f, e->ema_slow);
            const float pfw = e->pf_weight;
            for (size_t i = 0; i < e->counts_pf.size(); i++) {
                if (e->counts_pf[i] > 0.f) {
                    const float w = std::min(e->counts_pf[i], pfw);
                    e->counts[i] += w;
                    e->counts_slow[i] += 0.5f * w;
                }
            }
            // Synchronous prefill rebalance (bounded <= 384 evictions on warm pool) so zero DMA leaks into decode!
            rebalance(e, e->admit_prefill, false, &e->counts_pf, e->pf_min_hit);
            e->tok_since_rebalance = 0;
        } else if (!e->verify_next) {
            // Plain decode (T == 1): verify forwards trigger rebalance from accept() with accepted-only counts!
            e->tok_since_rebalance += T;
            if (e->tok_since_rebalance >= e->rebal_every) {
                e->tok_since_save += e->tok_since_rebalance;
                if (e->tok_since_save >= 4096) { prior_save(e); e->tok_since_save = 0; }
                decay_counts(e, e->dual_ema ? e->ema_fast : e->rebal_decay, e->ema_slow);
                if (e->kv_dyn && e->vmargin > e->vmargin_rt) {  // warm: hand the setup margin's spare VRAM to the pool
                    const int before = e->nslots;
                    e->vmargin = e->vmargin_rt;
                    pool_grow(e);
                    if (e->cfg.verbose && e->nslots != before) fprintf(stderr, "[m5] expert pool grew to %d slots per GPU (runtime margin %zu MB)\n", e->nslots, e->vmargin >> 20);
                }
                if (e->adm_bg) rebalance_bg(e, true);
                else rebalance(e, e->admit_decode, e->admit_async);
                e->tok_since_rebalance = 0;
            } else if (e->adm_bg) rebalance_bg(e, false);
        }
    }
    if (e->verify_next) return 0;
    // Update prompt-lookup token history (with unique negative sentinels on image slots so patches never false-match)
    if (T > 0) {
        if (n_img > 0 && img_pos) {
            std::vector<int> htoks(tokens, tokens + T);
            const int base_id = e->lk_hist.size() + 1;
            for (int k = 0; k < n_img; k++) {
                const int p = img_pos[k];
                if (p >= 0 && p < T) htoks[p] = -(base_id + p);
            }
            e->lk_hist.add(htoks.data(), T);
        } else {
            e->lk_hist.add(tokens, T);
        }
    }
    best = row_argmax(e, 0);
    if (logits) memcpy(logits, e->h_logits, sizeof(float) * VOCAB);
    return best;
}

void reset(Engine* e) {
    for (int r = 0; r < e->R; r++) {
        Rank& K = e->rk[r];
        CK(cudaSetDevice(K.dev));
        const int CC = K.gh * GK + K.gh * NHH * GK + K.gh * NHH * GV;
        for (auto p : K.conv) CK(cudaMemset(p, 0, (size_t)(CONVW - 1) * CC * 4));
        for (auto p : K.ssm) CK(cudaMemset(p, 0, (size_t)K.gh * GV * GK * 4));
    }
    e->pos = 0;
    e->live_pos.store(0, std::memory_order_release);
    e->hprev_pos = -1;
    e->u_lc_contig = 0;
    e->lk_hist.clear();
    e->lk_adapt = {};
    for (auto& sp : e->snap_pos) sp = -1;
    kv_trim(e);
}
int position(Engine* e) { return e->pos; }
void set_dump(Engine* e, const char* path) { e->dump_path = path ? path : ""; }
const float* last_logits(Engine* e) { return e->h_logits + (size_t)(e->vrows > 1 ? e->vrows - 1 : 0) * VOCAB; }
const float* row_logits(Engine* e, int t) { return e->h_logits + (size_t)t * VOCAB; }
const float* mtp_logits(Engine* e) { return e->h_mlogits; }
static int stat_argmax(const Engine* e, const float* st, size_t stride) {
    float m = -INFINITY;
    int b = 0;
    for (int r = 0; r < e->R; r++) {
        const float* s = st + (size_t)r * stride;
        if (s[0] > m) { m = s[0]; memcpy(&b, &s[1], 4); }  // ranks hold ascending vocab shards: ties keep the first index
    }
    return b;
}
static float stat_top1(const Engine* e, const float* st, size_t stride) {
    float m = -INFINITY;
    for (int r = 0; r < e->R; r++) m = std::max(m, st[(size_t)r * stride]);
    double den = 0;
    for (int r = 0; r < e->R; r++) den += (double)st[(size_t)r * stride + 2] * std::exp((double)st[(size_t)r * stride] - (double)m);
    return den > 0 ? (float)(1.0 / den) : 0.f;
}
int row_argmax(Engine* e, int t) { return stat_argmax(e, e->h_lstat + (size_t)t * 4, (size_t)VMAX * 4); }
float row_top1(Engine* e, int t) { return stat_top1(e, e->h_lstat + (size_t)t * 4, (size_t)VMAX * 4); }
int mtp_argmax(Engine* e) { return stat_argmax(e, e->h_mlstat, 4); }
float mtp_top1(Engine* e) { return stat_top1(e, e->h_mlstat, 4); }
static bool gather_cands(const Engine* e, const float* st, size_t st_stride, const LogitCand* hc, size_t hc_stride,
                         const int* hnc, size_t hnc_stride, float margin, std::vector<LogitCand>& out, float& max_v, double& z_t1) {
    if (margin > 6.0f) return false;
    float m = -INFINITY;
    for (int r = 0; r < e->R; r++) m = std::max(m, st[(size_t)r * st_stride]);
    double z = 0.0;
    for (int r = 0; r < e->R; r++) {
        const float mr = st[(size_t)r * st_stride];
        z += (double)st[(size_t)r * st_stride + 2] * std::exp((double)mr - (double)m);
    }
    max_v = m;
    z_t1 = z;
    const float thr = m - margin;
    out.clear();
    for (int r = 0; r < e->R; r++) {
        const float mr = st[(size_t)r * st_stride];
        if (mr < thr) continue;  // zero tokens on this shard can pass global thr
        const int nc = hnc[(size_t)r * hnc_stride];
        if (nc > LCAND) return false;  // rare flat-distribution overflow: fall back to exact full D2H scan
        const LogitCand* src = hc + (size_t)r * hc_stride;
        for (int i = 0; i < nc; i++) if (src[i].val >= thr) out.push_back(src[i]);
    }
    std::sort(out.begin(), out.end(), [](const LogitCand& a, const LogitCand& b) { return a.id < b.id; });
    return !out.empty();
}
bool row_cands(Engine* e, int t, float margin, std::vector<LogitCand>& out, float& max_v, double& z_t1) {
    return gather_cands(e, e->h_lstat + (size_t)t * 4, (size_t)VMAX * 4, e->h_lcand + (size_t)t * LCAND, (size_t)VMAX * LCAND,
                        e->h_lncand + t, (size_t)VMAX, margin, out, max_v, z_t1);
}
bool mtp_cands(Engine* e, float margin, std::vector<LogitCand>& out, float& max_v, double& z_t1) {
    return gather_cands(e, e->h_mlstat, 4, e->h_mlcand, (size_t)LCAND, e->h_mlncand, 1, margin, out, max_v, z_t1);
}
const float* fetch_row_logits(Engine* e, int t) {
    if (!e->force_logits) {
        pool_run(e, [&](int r) {
            Rank& K = e->rk[r];
            CK(cudaMemcpyAsync(e->h_logits + (size_t)t * VOCAB + K.nv0, K.logits + (size_t)t * K.nv, (size_t)K.nv * 4, cudaMemcpyDeviceToHost, K.st));
            CK(cudaStreamSynchronize(K.st));
        });
    }
    return e->h_logits + (size_t)t * VOCAB;
}
const float* fetch_mtp_logits(Engine* e) {
    if (!e->force_logits) {
        pool_run(e, [&](int r) {
            Rank& K = e->rk[r];
            CK(cudaMemcpyAsync(e->h_mlogits + K.nv0, K.logits, (size_t)K.nv * 4, cudaMemcpyDeviceToHost, K.st));
            CK(cudaStreamSynchronize(K.st));
        });
    }
    return e->h_mlogits;
}
int last_argmax(Engine* e) { return row_argmax(e, e->vrows > 1 ? e->vrows - 1 : 0); }
int last_rows(Engine* e) { return e->last_n; }
bool has_mtp(Engine* e) { return e->mtp; }
void copy_hidden(Engine* e, int row0, int rows, void* out) {
    Rank& K = e->rk[0];
    CK(cudaSetDevice(K.dev));
    CK(cudaMemcpy(out, K.hfin + (size_t)row0 * D, (size_t)rows * D * 2, cudaMemcpyDeviceToHost));
}
void set_mtp_prefill(Engine* e, bool on) { e->mtp_pf = on && e->mtp; }
static int mtp_run_body(Engine* e, const int* toks, int T, int pos0, int hrow0, int ffn, bool want_argmax,
                        const int* img_pos, const uint16_t* img_emb, int n_img, int base_idx);
static int mtp_run(Engine* e, const int* toks, int T, int pos0, int hrow0, int ffn, bool want_argmax,
                   const int* img_pos, const uint16_t* img_emb, int n_img, int base_idx) {
    const bool ln = T > e->td && e->kv_dyn && !e->lent;
    if (ln) lend(e, T);
    const int res = mtp_run_body(e, toks, T, pos0, hrow0, ffn, want_argmax, img_pos, img_emb, n_img, base_idx);
    if (ln) unlend(e);
    return res;
}
static int mtp_run_body(Engine* e, const int* toks, int T, int pos0, int hrow0, int ffn, bool want_argmax,
                        const int* img_pos, const uint16_t* img_emb, int n_img, int base_idx) {
    kv_fit(e, pos0 + T);
    copy_embs(e, toks, base_idx, T, img_pos, img_emb, n_img);
    for (int r = 0; r < e->R; r++) *e->rk[r].hpos = pos0;
    const int lastT = e->mtp_lastT;
    pool_run(e, [&](int r) {
        Rank& K = e->rk[r];
        if (hrow0 == -2) {
            CK(cudaMemcpyAsync(K.hsrc, K.hprev, (size_t)D * 2, cudaMemcpyDeviceToDevice, K.st));
            if (T > 1) CK(cudaMemcpyAsync(K.hsrc + D, K.hfin, (size_t)(T - 1) * D * 2, cudaMemcpyDeviceToDevice, K.st));
        } else {
            const bf16* src = hrow0 >= 0 ? K.hfin + (size_t)hrow0 * D : K.mh + (size_t)(lastT - 1) * D;
            CK(cudaMemcpyAsync(K.hsrc, src, (size_t)T * D * 2, cudaMemcpyDeviceToDevice, K.st));
        }
        if (T <= VMAX && !e->lent && e->graph_on) {
            if (ffn) rank_mtp_graph(e, r, pos0, T);
            else rank_mtp_kv_graph(e, r, pos0, T);
        } else rank_mtp(e, r, T, pos0, false, ffn);
    });
    if (!ffn) return -1;
    e->mtp_lastT = 1;  // the output row of a pass is row 0 (last row only)
    if (!want_argmax) return -1;
    return mtp_argmax(e);
}
int mtp_pass(Engine* e, const int* toks, int T, int pos0, int hrow0) {
    if (!e->mtp || T < 1 || T > e->cfg.max_chunk || (hrow0 < 0 && T != 1)) return -1;
    return mtp_run(e, toks, T, pos0, hrow0, 1, false);
}
void mtp_kv_update(Engine* e, const int* toks, int T, int pos0, int hrow0) {
    if (!e->mtp || T < 1 || T > e->cfg.max_chunk || (hrow0 < 0 && T != 1)) return;
    mtp_run(e, toks, T, pos0, hrow0, 0, false);
}
void lookup_add(Engine* e, const int* toks, int n) {
    if (!e || !toks || n <= 0) return;
    e->lk_hist.add(toks, n);
}
int lookup_find(Engine* e, int max_drafts, int mmin, int hi, int* out_drafts, int* out_match_len) {
    if (!e || !out_drafts || max_drafts <= 0 || !lkb::lk_allowed(e->lk_adapt)) return 0;
    const auto m = e->lk_hist.find();
    const int fol = e->lk_hist.follow(m);
    const int n = lkb::lk_len(m.len, fol, mmin, max_drafts, hi, max_drafts);
    if (n <= 0) return 0;
    int valid = 0;
    for (int i = 0; i < n; i++) {
        const int tok = e->lk_hist.t[m.j + 1 + i];
        if (tok < 0 || tok >= VOCAB) break;  // stop before any image sentinel
        out_drafts[valid++] = tok;
    }
    if (out_match_len) *out_match_len = m.len;
    return valid;
}
void lookup_after(Engine* e, bool was_lookup, int drafts, int emitted) {
    if (!e) return;
    static const int lk_off = env_i("M5_LK_OFF", 16);
    static const int lk_offmax = env_i("M5_LK_OFFMAX", 256);
    lkb::lk_after_step(e->lk_adapt, was_lookup, drafts, emitted, lk_off, lk_offmax);
}
int max_ctx(Engine* e) { return e->cfg.max_ctx; }
int mtp_forward(Engine* e, const int* toks, int T, int pos0, int hrow0) {
    if (!e->mtp || T < 1 || T > e->cfg.max_chunk || (hrow0 < 0 && T != 1)) return -1;
    return mtp_run(e, toks, T, pos0, hrow0);
}
int forward_rows(Engine* e, const int* tokens, int T, int* argmax_rows) {
    if (T < 1 || T > VMAX) return -1;
    e->verify_next = true;
    e->vrows = 0;
    const int r = forward(e, tokens, T, nullptr);
    e->verify_next = false;
    if (r < 0) return r;
    for (int t = 0; t < T && argmax_rows; t++) argmax_rows[t] = row_argmax(e, t);
    return 0;
}
void accept(Engine* e, int a) {
    const int T = e->vrows;
    const int acc_tok = std::max(1, std::min(T > 0 ? T : 1, a + 1));
    if (e->ver_uncommitted) commit_verify_counts(e, acc_tok);
    if (T > 1 && a >= 0 && a < T - 1) {
        pool_run(e, [&](int r) {
            Rank& K = e->rk[r];
            k_gdp_rollback_all(K.rb_tab, e->ngdp, a, K.gh, K.st);  // ordered before the next forward on this stream
        });
        e->pos = e->vpos + a + 1;
        e->live_pos.store(e->pos, std::memory_order_release);
        e->u_lc_contig = std::min(e->u_lc_contig, e->pos);
        e->hlast_row = a;
        e->hprev_pos = -1;
    }
    if (e->nslots > 0) {
        e->tok_since_rebalance += acc_tok;
        if (e->tok_since_rebalance >= e->rebal_every) {
            e->tok_since_save += e->tok_since_rebalance;
            if (e->tok_since_save >= 4096) { prior_save(e); e->tok_since_save = 0; }
            decay_counts(e, e->dual_ema ? e->ema_fast : e->rebal_decay, e->ema_slow);
            if (e->kv_dyn && e->vmargin > e->vmargin_rt) {
                const int before = e->nslots;
                e->vmargin = e->vmargin_rt;
                pool_grow(e);
                if (e->cfg.verbose && e->nslots != before) fprintf(stderr, "[m5] expert pool grew to %d slots per GPU (runtime margin %zu MB)\n", e->nslots, e->vmargin >> 20);
            }
            if (e->adm_bg) rebalance_bg(e, true);
            else rebalance(e, e->admit_decode, e->admit_async);
            e->tok_since_rebalance = 0;
        } else if (e->adm_bg) rebalance_bg(e, false);
    }
}
void snapshot(Engine* e, int slot) {
    if ((int)e->snap_pos.size() <= slot) e->snap_pos.resize(slot + 1, -1);
    for (int r = 0; r < e->R; r++) {
        Rank& K = e->rk[r];
        const int CC = K.gh * GK + K.gh * NHH * GK + K.gh * NHH * GV;
        const size_t cb = (size_t)(CONVW - 1) * CC * 4, sb = (size_t)K.gh * GV * GK * 4;
        CK(cudaSetDevice(K.dev));
        if ((int)K.snap.size() <= slot) K.snap.resize(slot + 1);
        auto& S = K.snap[slot];
        if (S.empty()) for (int i = 0; i < e->ngdp; i++) { S.push_back((float*)dalloc(cb)); S.push_back((float*)dalloc(sb)); }
        for (int i = 0; i < e->ngdp; i++) {
            CK(cudaMemcpyAsync(S[2 * i], K.conv[i], cb, cudaMemcpyDeviceToDevice, K.st));
            CK(cudaMemcpyAsync(S[2 * i + 1], K.ssm[i], sb, cudaMemcpyDeviceToDevice, K.st));
        }
        if (e->mtp && e->pos > 0) {
            if ((int)K.hsnap.size() <= slot) K.hsnap.resize(slot + 1, nullptr);
            if (!K.hsnap[slot]) K.hsnap[slot] = (bf16*)dalloc((size_t)D * 2);
            CK(cudaMemcpyAsync(K.hsnap[slot], K.hfin + (size_t)e->hlast_row * D, (size_t)D * 2, cudaMemcpyDeviceToDevice, K.st));
        }
        CK(cudaStreamSynchronize(K.st));
    }
    e->snap_pos[slot] = e->pos;
    if ((int)e->snap_hpos.size() <= slot) e->snap_hpos.resize(slot + 1, -1);
    e->snap_hpos[slot] = e->mtp && e->pos > 0 ? e->pos - 1 : -1;
    if ((int)e->snap_hist.size() <= slot) e->snap_hist.resize(slot + 1);
    e->snap_hist[slot] = e->lk_hist.t;
}
bool restore(Engine* e, int slot) {
    if (slot >= (int)e->snap_pos.size() || e->snap_pos[slot] < 0) return false;
    for (int r = 0; r < e->R; r++) {
        Rank& K = e->rk[r];
        const int CC = K.gh * GK + K.gh * NHH * GK + K.gh * NHH * GV;
        const size_t cb = (size_t)(CONVW - 1) * CC * 4, sb = (size_t)K.gh * GV * GK * 4;
        CK(cudaSetDevice(K.dev));
        auto& S = K.snap[slot];
        for (int i = 0; i < e->ngdp; i++) {
            CK(cudaMemcpyAsync(K.conv[i], S[2 * i], cb, cudaMemcpyDeviceToDevice, K.st));
            CK(cudaMemcpyAsync(K.ssm[i], S[2 * i + 1], sb, cudaMemcpyDeviceToDevice, K.st));
        }
        if (slot < (int)e->snap_hpos.size() && e->snap_hpos[slot] >= 0 && slot < (int)K.hsnap.size() && K.hsnap[slot])
            CK(cudaMemcpyAsync(K.hprev, K.hsnap[slot], (size_t)D * 2, cudaMemcpyDeviceToDevice, K.st));
        CK(cudaStreamSynchronize(K.st));
    }
    e->pos = e->snap_pos[slot];
    e->live_pos.store(e->pos, std::memory_order_release);
    e->arch_last_src.store(1, std::memory_order_relaxed);
    e->hprev_pos = slot < (int)e->snap_hpos.size() ? e->snap_hpos[slot] : -1;
    e->u_lc_contig = 0;
    if (slot < (int)e->snap_hist.size()) e->lk_hist.set(e->snap_hist[slot].data(), (int)e->snap_hist[slot].size());
    else e->lk_hist.clear();
    e->lk_adapt = {};
    if (e->kv_uni) ukv_rewind(e, e->pos);
    return true;
}

// ---------- TP-independent KV + GDP conversation state serialization & RAM/NVMe archive ----------
namespace {
struct SeqBlobHdr {
    uint32_t magic;      // 0x3153354Du ("M5S1")
    int32_t pos;
    int32_t ngdp;
    int32_t natt;
    int32_t hprev_pos;
    int32_t has_hprev;
    int32_t pad0;
    int32_t pad1;
};
constexpr uint32_t SEQ_BLOB_MAGIC = 0x3153354Du;
constexpr int FULL_Q = GH * GK;
constexpr int FULL_K = GH * NHH * GK;
constexpr int FULL_V = GH * NHH * GV;
constexpr int FULL_CC = FULL_Q + FULL_K + FULL_V;

size_t seq_blob_bytes(int pos, int ngdp, int natt, bool has_hprev) {
    size_t n = sizeof(SeqBlobHdr);
    if (has_hprev) n += (size_t)D * 2;
    n += (size_t)ngdp * GH * GV * GK * 4;                      // ssm
    n += (size_t)ngdp * (CONVW - 1) * FULL_CC * 4;             // conv [q | k | v]
    n += (size_t)natt * 2 * (size_t)pos * HD * 2;              // uhk + uhv
    n += (size_t)natt * (size_t)pos * IHD * 2;                 // unsharded indexer keys
    return n;
}
}  // namespace

static bool seq_save_impl(Engine* e, int slot, std::vector<uint8_t>& blob) {
    if (!e || !e->kv_uni) return false;
    const bool from_snap = slot >= 0;
    int pos = 0;
    if (from_snap) {
        if (slot >= (int)e->snap_pos.size() || e->snap_pos[slot] <= 0 || e->snap_pos[slot] > e->pos) return false;
        if (slot >= (int)e->rk[0].snap.size() || (int)e->rk[0].snap[slot].size() < 2 * e->ngdp) return false;
        pos = e->snap_pos[slot];
    } else {
        if (e->pos <= 0) return false;
        pos = e->pos;
    }
    const int ngdp = e->ngdp, natt = e->natt, R = e->R;
    const int hp_pos = from_snap
        ? (slot < (int)e->snap_hpos.size() ? e->snap_hpos[slot] : -1)
        : e->hprev_pos;
    const bf16* hp_ptr = from_snap
        ? (slot < (int)e->rk[0].hsnap.size() ? e->rk[0].hsnap[slot] : nullptr)
        : e->rk[0].hprev;
    const bool has_hp = e->mtp && hp_pos >= 0 && hp_ptr != nullptr;
    const size_t total = seq_blob_bytes(pos, ngdp, natt, has_hp);
    try {
        blob.resize(total);
    } catch (const std::bad_alloc&) {
        return false;
    }
    madvise(blob.data(), blob.size(), MADV_HUGEPAGE);
    uint8_t* p = blob.data();
    SeqBlobHdr hdr{SEQ_BLOB_MAGIC, pos, ngdp, natt, has_hp ? hp_pos : -1, has_hp ? 1 : 0, 0, 0};
    memcpy(p, &hdr, sizeof hdr);
    p += sizeof hdr;
    if (has_hp) {
        CK(cudaSetDevice(e->rk[0].dev));
        CK(cudaMemcpyAsync(p, hp_ptr, (size_t)D * 2, cudaMemcpyDeviceToHost, e->rk[0].st));
        CK(cudaStreamSynchronize(e->rk[0].st));
        p += (size_t)D * 2;
    }
    // 1. GDP ssm [ngdp][GH][GV][GK] FP32 (unsharded across heads)
    uint8_t* ssm_base = p;
    const size_t ssm_layer_b = (size_t)GH * GV * GK * 4;
    p += (size_t)ngdp * ssm_layer_b;
    // 2. GDP conv [ngdp][CONVW-1][FULL_Q | FULL_K | FULL_V] FP32 (unsharded)
    uint8_t* conv_base = p;
    const size_t conv_layer_f = (size_t)(CONVW - 1) * FULL_CC;
    p += (size_t)ngdp * conv_layer_f * 4;
    pool_run(e, [&](int r) {
        Rank& K = e->rk[r];
        const int gh = K.gh, gh0 = K.gh0;
        const int gq = gh * GK, gk = gh * NHH * GK, gv = gh * NHH * GV, cc = gq + gk + gv;
        std::vector<float> tmp((size_t)(CONVW - 1) * cc);
        for (int i = 0; i < ngdp; i++) {
            const float* src_ssm = from_snap ? K.snap[slot][2 * i + 1] : K.ssm[i];
            const float* src_conv = from_snap ? K.snap[slot][2 * i] : K.conv[i];
            uint8_t* ds = ssm_base + (size_t)i * ssm_layer_b + (size_t)gh0 * GV * GK * 4;
            CK(cudaMemcpyAsync(ds, src_ssm, (size_t)gh * GV * GK * 4, cudaMemcpyDeviceToHost, K.st));
            CK(cudaMemcpyAsync(tmp.data(), src_conv, tmp.size() * 4, cudaMemcpyDeviceToHost, K.st));
            CK(cudaStreamSynchronize(K.st));
            float* dc = reinterpret_cast<float*>(conv_base) + (size_t)i * conv_layer_f;
            for (int j = 0; j < CONVW - 1; j++) {
                const float* sr = tmp.data() + (size_t)j * cc;
                float* dr = dc + (size_t)j * FULL_CC;
                memcpy(dr + (size_t)gh0 * GK, sr, (size_t)gq * 4);
                memcpy(dr + FULL_Q + (size_t)gh0 * NHH * GK, sr + gq, (size_t)gk * 4);
                memcpy(dr + FULL_Q + FULL_K + (size_t)gh0 * NHH * GV, sr + gq + gk, (size_t)gv * 4);
            }
        }
    });
    // 3. Host K & V [natt][2][pos][HD] BF16 (already unsharded in e->uhk / e->uhv) — parallelized across ranks!
    const size_t kv_layer_b = (size_t)pos * HD * 2;
    uint8_t* kv_base = p;
    pool_run(e, [&](int r) {
        for (int idx = r; idx < 2 * natt; idx += R) {
            const int i = idx >> 1;
            const bf16* src = (idx & 1) ? e->uhv[i] : e->uhk[i];
            memcpy(kv_base + (size_t)idx * kv_layer_b, src, kv_layer_b);
        }
    });
    p += (size_t)(2 * natt) * kv_layer_b;
    // 4. Indexer keys [natt][pos][IHD] BF16 (replicated [0..n_rep) from rank 0 + split [u_irep..pos) gathered by KB=256 blocks)
    uint8_t* ik_base = p;
    const size_t ik_layer_b = (size_t)pos * IHD * 2;
    const int n_rep = std::min(pos, e->u_irep);
    if (n_rep > 0) {
        CK(cudaSetDevice(e->rk[0].dev));
        for (int i = 0; i < natt; i++) {
            CK(cudaMemcpyAsync(ik_base + (size_t)i * ik_layer_b, e->rk[0].ikr[i], (size_t)n_rep * IHD * 2, cudaMemcpyDeviceToHost, e->rk[0].st));
        }
        CK(cudaStreamSynchronize(e->rk[0].st));
    }
    if (pos > e->u_irep) {
        const int irep = e->u_irep;
        const int tail = pos - irep;
        const int nblk = (tail + KB - 1) / KB;
        pool_run(e, [&](int r) {
            Rank& K = e->rk[r];
            const int n_spl = kv_local_n(pos, r, R) - irep / R;
            if (n_spl <= 0) return;
            std::vector<bf16> tmp((size_t)n_spl * IHD);
            for (int i = 0; i < natt; i++) {
                CK(cudaMemcpyAsync(tmp.data(), K.iks[i], (size_t)n_spl * IHD * 2, cudaMemcpyDeviceToHost, K.st));
                CK(cudaStreamSynchronize(K.st));
                bf16* dst = reinterpret_cast<bf16*>(ik_base + (size_t)i * ik_layer_b);
                for (int blk = r; blk < nblk; blk += R) {
                    const int p0 = irep + blk * KB;
                    const int len = std::min(KB, pos - p0);
                    const int loc = (blk / R) * KB;
                    memcpy(dst + (size_t)p0 * IHD, tmp.data() + (size_t)loc * IHD, (size_t)len * IHD * 2);
                }
            }
        });
    }
    return true;
}

bool seq_save(Engine* e, std::vector<uint8_t>& blob) {
    return seq_save_impl(e, -1, blob);
}

bool seq_save_snapshot(Engine* e, int slot, std::vector<uint8_t>& blob) {
    return slot >= 0 && seq_save_impl(e, slot, blob);
}

bool seq_load(Engine* e, const std::vector<uint8_t>& blob) {
    if (!e || !e->kv_uni || blob.size() < sizeof(SeqBlobHdr)) return false;
    SeqBlobHdr hdr{};
    memcpy(&hdr, blob.data(), sizeof hdr);
    if (hdr.magic != SEQ_BLOB_MAGIC || hdr.pos <= 0 || hdr.pos > e->cfg.max_ctx ||
        hdr.ngdp != e->ngdp || hdr.natt != e->natt)
        return false;
    const bool has_hp = hdr.has_hprev != 0;
    if (blob.size() != seq_blob_bytes(hdr.pos, hdr.ngdp, hdr.natt, has_hp)) return false;
    admit_poll(e, true);
    const int pos = hdr.pos, ngdp = hdr.ngdp, natt = hdr.natt, R = e->R;
    kv_fit(e, pos, true);
    const uint8_t* p = blob.data() + sizeof hdr;
    if (has_hp) {
        const uint8_t* hp_src = p;
        if (e->mtp) {
            pool_run(e, [&](int r) {
                Rank& K = e->rk[r];
                CK(cudaMemcpyAsync(K.hprev, hp_src, (size_t)D * 2, cudaMemcpyHostToDevice, K.st));
                CK(cudaStreamSynchronize(K.st));
            });
        }
        p += (size_t)D * 2;
    }
    // 1 & 2. GDP ssm + conv scattered to this topology's ranks (works across TP=1..8!)
    const uint8_t* ssm_base = p;
    const size_t ssm_layer_b = (size_t)GH * GV * GK * 4;
    p += (size_t)ngdp * ssm_layer_b;
    const uint8_t* conv_base = p;
    const size_t conv_layer_f = (size_t)(CONVW - 1) * FULL_CC;
    p += (size_t)ngdp * conv_layer_f * 4;
    pool_run(e, [&](int r) {
        Rank& K = e->rk[r];
        const int gh = K.gh, gh0 = K.gh0;
        const int gq = gh * GK, gk = gh * NHH * GK, gv = gh * NHH * GV, cc = gq + gk + gv;
        std::vector<float> tmp((size_t)(CONVW - 1) * cc);
        for (int i = 0; i < ngdp; i++) {
            const uint8_t* ss = ssm_base + (size_t)i * ssm_layer_b + (size_t)gh0 * GV * GK * 4;
            CK(cudaMemcpyAsync(K.ssm[i], ss, (size_t)gh * GV * GK * 4, cudaMemcpyHostToDevice, K.st));
            const float* sc = reinterpret_cast<const float*>(conv_base) + (size_t)i * conv_layer_f;
            for (int j = 0; j < CONVW - 1; j++) {
                const float* sr = sc + (size_t)j * FULL_CC;
                float* dr = tmp.data() + (size_t)j * cc;
                memcpy(dr, sr + (size_t)gh0 * GK, (size_t)gq * 4);
                memcpy(dr + gq, sr + FULL_Q + (size_t)gh0 * NHH * GK, (size_t)gk * 4);
                memcpy(dr + gq + gk, sr + FULL_Q + FULL_K + (size_t)gh0 * NHH * GV, (size_t)gv * 4);
            }
            CK(cudaMemcpyAsync(K.conv[i], tmp.data(), tmp.size() * 4, cudaMemcpyHostToDevice, K.st));
            CK(cudaStreamSynchronize(K.st));
        }
    });
    // 3. Host K & V (parallelized across ranks!)
    const size_t kv_layer_b = (size_t)pos * HD * 2;
    const uint8_t* kv_base = p;
    pool_run(e, [&](int r) {
        for (int idx = r; idx < 2 * natt; idx += R) {
            const int i = idx >> 1;
            bf16* dst = (idx & 1) ? e->uhv[i] : e->uhk[i];
            memcpy(dst, kv_base + (size_t)idx * kv_layer_b, kv_layer_b);
        }
    });
    p += (size_t)(2 * natt) * kv_layer_b;
    // 4. Indexer keys -> ikr (all ranks) + iks (split by KB=256 blocks)
    const uint8_t* ik_base = p;
    const size_t ik_layer_b = (size_t)pos * IHD * 2;
    const int n_rep = std::min(pos, e->u_irep);
    const int irep = e->u_irep;
    const int tail = pos > irep ? pos - irep : 0;
    const int nblk = (tail + KB - 1) / KB;
    pool_run(e, [&](int r) {
        Rank& K = e->rk[r];
        const int n_spl = tail > 0 ? (kv_local_n(pos, r, R) - irep / R) : 0;
        std::vector<bf16> tmp(n_spl > 0 ? (size_t)n_spl * IHD : 0);
        for (int i = 0; i < natt; i++) {
            const bf16* src = reinterpret_cast<const bf16*>(ik_base + (size_t)i * ik_layer_b);
            if (n_rep > 0) CK(cudaMemcpyAsync(K.ikr[i], src, (size_t)n_rep * IHD * 2, cudaMemcpyHostToDevice, K.st));
            if (n_spl > 0) {
                for (int blk = r; blk < nblk; blk += R) {
                    const int p0 = irep + blk * KB;
                    const int len = std::min(KB, pos - p0);
                    const int loc = (blk / R) * KB;
                    memcpy(tmp.data() + (size_t)loc * IHD, src + (size_t)p0 * IHD, (size_t)len * IHD * 2);
                }
                CK(cudaMemcpyAsync(K.iks[i], tmp.data(), (size_t)n_spl * IHD * 2, cudaMemcpyHostToDevice, K.st));
            }
            CK(cudaStreamSynchronize(K.st));
        }
    });
    ukv_rewind(e, pos);
    e->pos = pos;
    e->live_pos.store(pos, std::memory_order_release);
    e->hprev_pos = has_hp ? hdr.hprev_pos : -1;
    e->u_lc_contig = 0;
    e->vrows = 0;
    e->ver_uncommitted = false;
    for (auto& sp : e->snap_pos) sp = -1;
    return true;
}

static void arch_recount(Engine* e) {
    long long b = 0;
    for (const auto& en : e->ram_arch) b += (long long)en.blob->size();
    e->arch_ram_n.store((int)e->ram_arch.size(), std::memory_order_relaxed);
    e->arch_ram_bytes.store(b, std::memory_order_relaxed);
}

// /proc/meminfo MemAvailable guard: evicts oldest idle RAM KV archives (spilling to NVMe disk first if enabled)
// whenever free host memory drops below ram_floor_gib (guarantees 0 B swap on constrained hosts).
static void archive_pressure_locked(Engine* e, size_t upcoming_bytes) {
    if (!e || e->ram_arch.empty() || e->ram_floor_gib <= 0.0) return;
    double av = mem_avail_gib();
    if (av < 0.0) return;
    const double need_gib = (double)upcoming_bytes / (double)(1ULL << 30);
    bool dropped = false;
    while (!e->ram_arch.empty() && (av - need_gib) < e->ram_floor_gib) {
        auto lru = e->ram_arch.begin();
        for (auto it = e->ram_arch.begin(); it != e->ram_arch.end(); ++it) {
            if (it->last_s < lru->last_s) lru = it;
        }
        const double freed_gib = (double)lru->blob->size() / (double)(1ULL << 30);
        if (e->disk.active() && lru->disk_eligible && !lru->queued_disk && (int)lru->toks.size() >= e->disk.min_tokens) {
            e->disk.enqueue(lru->toks, lru->blob, false);
        }
        e->ram_arch.erase(lru);
        e->arch_evicted.fetch_add(1, std::memory_order_relaxed);
        av += freed_gib;
        dropped = true;
    }
    if (dropped) arch_recount(e);
}

static void archive_pressure(Engine* e, size_t upcoming_bytes) {
    if (!e) return;
    std::lock_guard<std::mutex> lk(e->arch_mu);
    archive_pressure_locked(e, upcoming_bytes);
}

static void arch_insert_ram(Engine* e, std::vector<int> toks, std::shared_ptr<const std::vector<uint8_t>> blob,
                            bool queued_disk, bool disk_eligible = true) {
    std::lock_guard<std::mutex> lk(e->arch_mu);
    const uint64_t cap = (uint64_t)(std::max(0.0, e->arch_cap_gib) * (double)(1ull << 30));
    if (cap == 0 || !blob || blob->size() > cap) return;
    archive_pressure_locked(e, blob->size());
    const double av = mem_avail_gib();
    const double blob_gib = (double)blob->size() / (double)(1ULL << 30);
    if (av >= 0.0 && e->ram_floor_gib > 0.0 && (av - blob_gib) < e->ram_floor_gib) {
        if (e->cfg.verbose)
            fprintf(stderr, "[m5] archive: skipping RAM cache of %zu tok (%.2f GiB): MemAvailable %.2f GiB < floor %.1f GiB\n",
                    toks.size(), blob_gib, av, e->ram_floor_gib);
        return;
    }
    // Remove superseded shorter prefix (or duplicate) of the same conversation in RAM.
    // A RAM-only mid-decode park entry (disk_eligible == false) never erases a clean disk-eligible prompt checkpoint!
    for (auto it = e->ram_arch.begin(); it != e->ram_arch.end();) {
        if (it->toks.size() <= toks.size() && memcmp(it->toks.data(), toks.data(), it->toks.size() * 4) == 0) {
            if (!disk_eligible && it->disk_eligible) {
                ++it;
                continue;
            }
            it = e->ram_arch.erase(it);
        } else {
            ++it;
        }
    }
    uint64_t used = 0;
    for (const auto& x : e->ram_arch) used += x.blob->size();
    while (used + blob->size() > cap && !e->ram_arch.empty()) {
        auto lru = e->ram_arch.begin();
        for (auto it = e->ram_arch.begin(); it != e->ram_arch.end(); ++it) {
            if (it->last_s < lru->last_s) lru = it;
        }
        // Spill clean prompt checkpoints to NVMe disk cache before evicting from RAM
        if (e->disk.active() && lru->disk_eligible && !lru->queued_disk && (int)lru->toks.size() >= e->disk.min_tokens) {
            e->disk.enqueue(lru->toks, lru->blob, false);
        }
        used -= std::min(used, (uint64_t)lru->blob->size());
        e->ram_arch.erase(lru);
        e->arch_evicted.fetch_add(1, std::memory_order_relaxed);
    }
    Engine::RamArchEntry en;
    en.toks = std::move(toks);
    en.blob = std::move(blob);
    en.last_s = m5_disk::wall_s();
    en.queued_disk = queued_disk;
    en.disk_eligible = disk_eligible;
    e->ram_arch.push_back(std::move(en));
    arch_recount(e);
}

bool archive_save_ex(Engine* e, const int* toks, int n, int computed_toks, int snap_slot, bool disk_eligible) {
    if (!e || !e->kv_uni || !toks || n <= 0) return false;
    if (snap_slot >= 0) {
        if (snap_slot >= (int)e->snap_pos.size() || e->snap_pos[snap_slot] != n || n > e->pos) return false;
    } else {
        if (e->pos != n) return false;
    }
    const bool has_hp = snap_slot >= 0
        ? (e->mtp && snap_slot < (int)e->snap_hpos.size() && e->snap_hpos[snap_slot] >= 0 &&
           snap_slot < (int)e->rk[0].hsnap.size() && e->rk[0].hsnap[snap_slot] != nullptr)
        : (e->mtp && e->hprev_pos >= 0 && e->rk[0].hprev != nullptr);
    const size_t blob_b = seq_blob_bytes(n, e->ngdp, e->natt, has_hp);
    const uint64_t ram_cap = (uint64_t)(std::max(0.0, e->arch_cap_gib) * (double)(1ull << 30));
    const bool want_ram = ram_cap > 0 && blob_b <= ram_cap;
    const bool want_disk = disk_eligible && e->disk.active() && n >= e->disk.min_tokens &&
                           (e->disk_eager || (e->disk_eager_min > 0 && computed_toks >= e->disk_eager_min) || !want_ram);
    if (!want_ram && !want_disk) return false;
    e->disk.reap();
    // Skip if exact token sequence is already in RAM (upgrading disk_eligible / enqueueing if needed)
    {
        std::lock_guard<std::mutex> lk(e->arch_mu);
        for (auto& en : e->ram_arch) {
            if ((int)en.toks.size() == n && memcmp(en.toks.data(), toks, (size_t)n * 4) == 0) {
                en.last_s = m5_disk::wall_s();
                if (disk_eligible) en.disk_eligible = true;
                if (want_disk && en.disk_eligible && !en.queued_disk) {
                    if (e->disk.enqueue(en.toks, en.blob, false)) en.queued_disk = true;
                }
                return true;
            }
        }
    }
    archive_pressure(e, blob_b);
    auto blob = std::make_shared<std::vector<uint8_t>>();
    if (!seq_save_impl(e, snap_slot, *blob)) return false;
    std::vector<int> tv(toks, toks + n);
    bool qd = false;
    if (want_disk) qd = e->disk.enqueue(tv, blob, false);
    if (want_ram) arch_insert_ram(e, std::move(tv), std::move(blob), qd, disk_eligible);
    e->arch_saved.fetch_add(1, std::memory_order_relaxed);
    return true;
}

bool archive_save(Engine* e, const int* toks, int n, int computed_toks) {
    return archive_save_ex(e, toks, n, computed_toks, -1, true);
}

int archive_reusable(Engine* e, const int* prompt, int n, bool allow_exact) {
    if (!e || !e->kv_uni || !prompt || n <= (allow_exact ? 0 : 1)) return 0;
    e->disk.reap();
    int kr = 0;
    {
        std::lock_guard<std::mutex> lk(e->arch_mu);
        for (auto& en : e->ram_arch) {
            const int k = (int)en.toks.size();
            if (k > kr && (allow_exact ? k <= n : k < n) && memcmp(en.toks.data(), prompt, (size_t)k * 4) == 0) {
                kr = k;
            }
        }
    }
    auto [_bd, kd] = e->disk.best_prefix(prompt, n, allow_exact);
    return std::max(kr, kd);
}

int archive_restore_ex(Engine* e, const int* prompt, int n, bool allow_exact) {
    if (!e || !e->kv_uni || !prompt || n <= (allow_exact ? 0 : 1)) return 0;
    e->disk.reap();
    // 1. Best prefix match in RAM archive (grab shared_ptr under arch_mu so seq_load never holds arch_mu)
    std::shared_ptr<const std::vector<uint8_t>> best_blob;
    int kr = 0;
    {
        std::lock_guard<std::mutex> lk(e->arch_mu);
        Engine::RamArchEntry* best_ram = nullptr;
        for (auto& en : e->ram_arch) {
            const int k = (int)en.toks.size();
            if (k > kr && (allow_exact ? k <= n : k < n) && memcmp(en.toks.data(), prompt, (size_t)k * 4) == 0) {
                kr = k;
                best_ram = &en;
            }
        }
        if (best_ram) {
            best_ram->last_s = m5_disk::wall_s();
            best_blob = best_ram->blob;
        }
    }
    // 2. Best prefix match on NVMe disk cache
    auto [best_disk, kd] = e->disk.best_prefix(prompt, n, allow_exact);
    if (kr == 0 && kd == 0) return 0;
    // Pick longest reused prefix (tie-break: RAM is instant!)
    if (kr >= kd && best_blob) {
        if (seq_load(e, *best_blob)) {
            e->arch_loaded_ram.fetch_add(1, std::memory_order_relaxed);
            e->arch_last_src.store(2, std::memory_order_relaxed);
            e->lk_hist.set(prompt, kr);
            e->lk_adapt = {};
            return kr;
        }
    }
    if (best_disk && kd > 0) {
        const bool has_hp = e->mtp && e->hprev_pos >= 0 && e->rk[0].hprev != nullptr;
        archive_pressure(e, seq_blob_bytes(n, e->ngdp, e->natt, has_hp));
        auto blob = std::make_shared<std::vector<uint8_t>>();
        std::vector<int> toks = best_disk->m.toks;
        if (e->disk.load_entry(best_disk, *blob) && seq_load(e, *blob)) {
            e->arch_loaded_disk.fetch_add(1, std::memory_order_relaxed);
            e->arch_last_src.store(3, std::memory_order_relaxed);
            e->lk_hist.set(prompt, kd);
            e->lk_adapt = {};
            if (e->arch_cap_gib > 0.0) arch_insert_ram(e, std::move(toks), std::move(blob), true);
            return kd;
        }
    }
    return 0;
}

int archive_restore(Engine* e, const int* prompt, int n) {
    return archive_restore_ex(e, prompt, n, false);
}

void archive_stats(Engine* e, int* ram_n, long long* ram_bytes, int* disk_n, long long* disk_bytes,
                   long long* saved, long long* loaded_ram, long long* loaded_disk, long long* evicted, int* last_src) {
    if (!e) return;
    if (ram_n) *ram_n = e->arch_ram_n.load(std::memory_order_relaxed);
    if (ram_bytes) *ram_bytes = e->arch_ram_bytes.load(std::memory_order_relaxed);
    if (disk_n) *disk_n = e->disk.num_archives();
    if (disk_bytes) *disk_bytes = (long long)e->disk.bytes();
    if (saved) *saved = e->arch_saved.load(std::memory_order_relaxed);
    if (loaded_ram) *loaded_ram = e->arch_loaded_ram.load(std::memory_order_relaxed);
    if (loaded_disk) *loaded_disk = e->arch_loaded_disk.load(std::memory_order_relaxed);
    if (evicted) *evicted = e->arch_evicted.load(std::memory_order_relaxed);
    if (last_src) *last_src = e->arch_last_src.load(std::memory_order_relaxed);
}

void archive_check_pressure(Engine* e) {
    if (e) archive_pressure(e, 0);
}

const float* step_logits(Engine* e, int tok) {
    if (!e) return nullptr;
    const bool prev = e->force_logits;
    e->force_logits = true;
    const int r = forward(e, &tok, 1, nullptr);
    e->force_logits = prev;
    if (r < 0) return nullptr;
    return e->h_logits;
}

void set_abort_flag(Engine* e, volatile int* flag) {
    if (e) e->abort_flag = flag;
}

bool aborted(Engine* e) {
    return e && e->abort_flag && (*e->abort_flag != 0);
}

int num_gpus(Engine* e) { return e ? e->R : 0; }
int vram_slots(Engine* e) { return e ? e->nslots : 0; }
int kv_cap(Engine* e) { return e ? e->kv_cap : 0; }
bool kv_in_ram(Engine* e) { return e ? e->kv_uni : false; }

void disk_persist(Engine* e) {
    if (!e || !e->disk.active()) return;
    e->disk.reap();
    std::lock_guard<std::mutex> lk(e->arch_mu);
    for (auto& en : e->ram_arch) {
        if (en.disk_eligible && !en.queued_disk && (int)en.toks.size() >= e->disk.min_tokens) {
            if (e->disk.enqueue(en.toks, en.blob, true)) en.queued_disk = true;
        }
    }
}

bool disk_flush(Engine* e, double seconds) {
    if (!e) return true;
    disk_persist(e);
    return e->disk.flush(seconds);
}
void prof_enable(bool on) { g_prof.on = on; g_prof.acc.clear(); g_prof.cnt.clear(); }
void bench(Engine* e) {
    // micro-benchmarks: all-reduce latency (n = D floats, 4 GPUs), BF16 GEMV (M = 1) bandwidth
    const int iters = 400;
    std::vector<double> ar_us(e->R);
    pool_run(e, [&](int r) {
        Rank& K = e->rk[r];
        for (int i = 0; i < 20; i++) allreduce(e, K, r, K.part, K.upd, D, 0);
        CK(cudaStreamSynchronize(K.st));
        const double t0 = now_s();
        for (int i = 0; i < iters; i++) allreduce(e, K, r, K.part, K.upd, D, 0);
        CK(cudaStreamSynchronize(K.st));
        ar_us[r] = (now_s() - t0) / iters * 1e6;
    });
    fprintf(stderr, "[m5-bench] all-reduce n=%d: %.1f us per call (rank 0)\n", D, ar_us[0]);
    pool_run(e, [&](int r) {
        if (r) return;
        Rank& K = e->rk[r];
        const BlockW& W = K.bw[0];  // GDP block: wqkvz [7680, D]
        const int N = K.gh * GK + K.gh * NHH * GK + K.gh * NHH * GV + K.gh * GV;
        for (int i = 0; i < 10; i++) lin(K, K.hb_, D, W.wqkvz, W.qwqkvz, N, D, K.qkvz, N, 1);
        CK(cudaStreamSynchronize(K.st));
        double t0 = now_s();
        for (int i = 0; i < iters; i++) lin(K, K.hb_, D, W.wqkvz, W.qwqkvz, N, D, K.qkvz, N, 1);
        CK(cudaStreamSynchronize(K.st));
        double us = (now_s() - t0) / iters * 1e6;
        fprintf(stderr, "[m5-bench] %s GEMV M=1 N=%d K=%d: %.1f us (%.0f GB/s)\n", W.qwqkvz.q ? "INT8" : "BF16 cuBLAS", N, D, us, (double)N * D * (W.qwqkvz.q ? 1.03 : 2.0) / us / 1e3);
        {
            const int nv = K.nv;
            for (int i = 0; i < 5; i++) lin(K, K.hb_, D, K.head, K.qhead, nv, D, K.logits, nv, 1);
            CK(cudaStreamSynchronize(K.st));
            const double h0 = now_s();
            for (int i = 0; i < 50; i++) lin(K, K.hb_, D, K.head, K.qhead, nv, D, K.logits, nv, 1);
            CK(cudaStreamSynchronize(K.st));
            const double hu = (now_s() - h0) / 50 * 1e6;
            fprintf(stderr, "[m5-bench] head M=1 N=%d: %.1f us (%.0f GB/s)\n", nv, hu, (double)nv * D * (K.qhead.q ? 1.03 : 2.0) / hu / 1e3);
        }
        for (int i = 0; i < 10; i++) k_wide_read_norm(K.streams, 1, e->blocks[0].a_read, W.anorm, K.hb_, nullptr, K.st);
        CK(cudaStreamSynchronize(K.st));
        t0 = now_s();
        for (int i = 0; i < iters; i++) k_wide_read_norm(K.streams, 1, e->blocks[0].a_read, W.anorm, K.hb_, nullptr, K.st);
        CK(cudaStreamSynchronize(K.st));
        fprintf(stderr, "[m5-bench] small kernel (wide_read_norm T=1): %.1f us\n", (now_s() - t0) / iters * 1e6);
    });
}
void set_copy_logits(Engine* e, bool on) {
    if (e->force_logits == on) return;
    e->force_logits = on;
    pool_run(e, [&](int r) {
        Rank& K = e->rk[r];
        for (auto& g : K.gx) if (g) { CK(cudaGraphExecDestroy(g)); g = nullptr; }
        for (auto& m : K.gv) for (auto& g : m) if (g) { CK(cudaGraphExecDestroy(g)); g = nullptr; }
        for (auto& m : K.gm) for (auto& g : m) if (g) { CK(cudaGraphExecDestroy(g)); g = nullptr; }
    });
}
void set_graph_enabled(Engine* e, bool on) {
    if (e) e->graph_on = on;
}
void set_cpu_skip(Engine* e, bool on) {
    if (e) e->lane.cpu_skip.store(on ? 1 : 0, std::memory_order_relaxed);
}
void set_knob(Engine* e, const char* key, const char* val) {
    if (!key || !val) return;
    set_spec_knob(key, val);
    if (!e) return;
    admit_poll(e, true);
    auto eq = [&](const char* k) { return strcmp(key, k) == 0; };
    if (eq("M5_GRAPH")) e->graph_on = atoi(val) != 0;
    else if (eq("M5_CPU_SKIP")) e->lane.cpu_skip.store(atoi(val) != 0 ? 1 : 0, std::memory_order_relaxed);
    else if (eq("M5_CPU_FP32")) e->lane.use_fp32.store(atoi(val) != 0 ? 1 : 0, std::memory_order_relaxed);
    else if (eq("M5_CPU_VERIFY")) e->lane.verify.store(atoi(val) != 0 ? 1 : 0, std::memory_order_relaxed);
    else if (eq("M5_ADMIT_ASYNC")) e->admit_async = atoi(val) != 0;
    else if (eq("M5_BG_BOUND")) e->bg_bound = atoi(val);
    else if (eq("M5_MTP_FLOOR")) {
        e->mtp_floor = atoi(val);
        if (e->mtp_floor > 0 && e->nslots > 0) rebalance(e, e->mtp_floor, false);
    } else if (eq("M5_REBAL_EVERY")) e->rebal_every = std::max(1, atoi(val));
    else if (eq("M5_ADMIT_DECODE")) e->admit_decode = atoi(val);
    else if (eq("M5_ADMIT_BG")) {
        e->adm_bg = atoi(val) != 0;
        if (e->adm_bg && !e->adm_th.joinable()) e->adm_th = std::thread(adm_main, e);
    } else if (eq("M5_DUAL_EMA")) e->dual_ema = atoi(val) != 0;
    else if (eq("M5_EMA_FAST")) e->ema_fast = (float)atof(val);
    else if (eq("M5_EMA_SLOW")) e->ema_slow = (float)atof(val);
    else if (eq("M5_EMA_WSLOW")) e->ema_wslow = (float)atof(val);
    else if (eq("M5_DEMAND_BOOST")) e->demand_boost = (float)atof(val);
    else if (eq("M5_ADMIT_PREFILL")) e->admit_prefill = atoi(val);
    else if (eq("M5_PF_MIN_HIT")) e->pf_min_hit = atoi(val);
    else if (eq("M5_PF_WEIGHT")) e->pf_weight = (float)atof(val);
    else if (eq("M5_DEFER_VER")) e->lane.deferred_ver.store(atoi(val) != 0 ? 1 : 0, std::memory_order_relaxed);
    else if (eq("M5_REBAL_DECAY")) e->rebal_decay = (float)atof(val);
    else if (eq("M5_REBAL_HYST")) e->hyst = (float)atof(val);
    else if (eq("M5_MTP_COUNT_W")) e->mtp_cw = (float)atof(val);
    else if (eq("M5_GDP_CHUNK")) e->gdp_chunk = atoi(val) != 0;
    else if (eq("M5_MTP_WIN") || eq("M5_AR_CPU")) {
        if (eq("M5_MTP_WIN")) e->mtp_win = atoi(val) != 0;
        else e->ar_cpu = atoi(val);
        pool_run(e, [&](int r) {
            Rank& K = e->rk[r];
            for (auto& g : K.gx) if (g) { CK(cudaGraphExecDestroy(g)); g = nullptr; }
            for (auto& m : K.gv) for (auto& g : m) if (g) { CK(cudaGraphExecDestroy(g)); g = nullptr; }
            for (auto& m : K.gm) for (auto& g : m) if (g) { CK(cudaGraphExecDestroy(g)); g = nullptr; }
            for (auto& g : K.gmkv) if (g) { CK(cudaGraphExecDestroy(g)); g = nullptr; }
        });
    }
}
void reload_knobs(Engine* e) {
    admit_poll(e, true);
    e->admit_async = env_i("M5_ADMIT_ASYNC", 1) != 0;
    e->bg_bound = env_i("M5_BG_BOUND", 0);
    e->mtp_floor = env_i("M5_MTP_FLOOR", 0);
    e->rebal_every = std::max(1, env_i("M5_REBAL_EVERY", 4));
    e->admit_decode = env_i("M5_ADMIT_DECODE", e->bg_bound ? 12 : 16);
    e->adm_bg = env_i("M5_ADMIT_BG", 1) != 0;
    e->dual_ema = env_i("M5_DUAL_EMA", 1) != 0;
    e->ema_fast = getenv("M5_EMA_FAST") ? (float)atof(getenv("M5_EMA_FAST")) : 0.85f;
    e->ema_slow = getenv("M5_EMA_SLOW") ? (float)atof(getenv("M5_EMA_SLOW")) : 0.96f;
    e->ema_wslow = getenv("M5_EMA_WSLOW") ? (float)atof(getenv("M5_EMA_WSLOW")) : 0.50f;
    e->demand_boost = getenv("M5_DEMAND_BOOST") ? (float)atof(getenv("M5_DEMAND_BOOST")) : 2.0f;
    e->admit_prefill = env_i("M5_ADMIT_PREFILL", 384);
    e->pf_min_hit = env_i("M5_PF_MIN_HIT", 2);
    e->pf_weight = getenv("M5_PF_WEIGHT") ? (float)atof(getenv("M5_PF_WEIGHT")) : 16.0f;
    e->lane.deferred_ver.store(env_i("M5_DEFER_VER", 1) != 0 ? 1 : 0, std::memory_order_relaxed);
    if (e->adm_bg && !e->adm_th.joinable()) e->adm_th = std::thread(adm_main, e);
    if (const char* d = getenv("M5_REBAL_DECAY")) e->rebal_decay = (float)atof(d);
    if (const char* h = getenv("M5_REBAL_HYST")) e->hyst = (float)atof(h);
    if (const char* v = getenv("M5_MTP_COUNT_W")) e->mtp_cw = (float)atof(v);
    e->lane.use_fp32.store(env_i("M5_CPU_FP32", 0) != 0 ? 1 : 0, std::memory_order_relaxed);
    e->lane.verify.store(env_i("M5_CPU_VERIFY", 0) != 0 ? 1 : 0, std::memory_order_relaxed);
    const int new_ar_cpu = env_i("M5_AR_CPU", 1);
    if (new_ar_cpu != e->ar_cpu) {
        e->ar_cpu = new_ar_cpu;
        pool_run(e, [&](int r) {
            Rank& K = e->rk[r];
            for (auto& g : K.gx) if (g) { CK(cudaGraphExecDestroy(g)); g = nullptr; }
            for (auto& m : K.gv) for (auto& g : m) if (g) { CK(cudaGraphExecDestroy(g)); g = nullptr; }
            for (auto& m : K.gm) for (auto& g : m) if (g) { CK(cudaGraphExecDestroy(g)); g = nullptr; }
        });
    }
    if (e->mtp_floor > 0 && e->nslots > 0) rebalance(e, e->mtp_floor, false);
}
void set_coop(Engine* e, int c) {
    e->coop = c;
    pool_run(e, [&](int r) {  // the value is baked into the captured decode graphs
        Rank& K = e->rk[r];
        for (auto& g : K.gx) if (g) { CK(cudaGraphExecDestroy(g)); g = nullptr; }
        for (auto& m : K.gv) for (auto& g : m) if (g) { CK(cudaGraphExecDestroy(g)); g = nullptr; }
    });
}
void bench2(Engine* e) {
    if (moe_frag()) { fprintf(stderr, "[m5-bench2] times the slice-layout kernels: run with M5_MOE_FRAG=0\n"); return; }
    const int l = 0;
    std::vector<int> res, non;
    for (int x = 0; x < NE; x++) (e->res_slot[(size_t)l * NE + x] >= 0 ? res : non).push_back(x);
    fprintf(stderr, "[m5-bench2] layer %d: %zu resident, %zu not\n", l, res.size(), non.size());
    for (int r = 0; r < e->R; r++) {
        CK(cudaSetDevice(e->rk[r].dev));
        size_t fr, tot;
        CK(cudaMemGetInfo(&fr, &tot));
        fprintf(stderr, "[m5-bench2] GPU %d: %.0f MiB free of %.0f\n", r, fr / 1048576.0, tot / 1048576.0);
    }
    if (res.size() < 10 || non.size() < 200) return;
    // GPU: routed-expert decode kernels for one token on rank 0; 32 different expert sets so L2 does not hold the weights
    pool_run(e, [&](int r) {
        if (r) return;
        Rank& K = e->rk[r];
        const int NSET = 32;
        int* dids = (int*)dalloc(NSET * TOPK * 4);
        float* dw = (float*)dalloc(NSET * TOPK * 4);
        int8_t* dfl = (int8_t*)dalloc(NSET * TOPK);
        auto run = [&](int nres, int nhost, const char* tag) {
            std::vector<int> ids;
            for (int j = 0; j < NSET; j++) {
                for (int i = 0; i < nres; i++) ids.push_back(res[(j * 3 + i) % res.size()]);
                for (int i = nres; i < TOPK; i++) ids.push_back(non[(j * TOPK + i) % non.size()]);
            }
            std::vector<float> w(NSET * TOPK, 0.1f);
            CK(cudaMemcpyAsync(dids, ids.data(), NSET * TOPK * 4, cudaMemcpyHostToDevice, K.st));
            CK(cudaMemcpyAsync(dw, w.data(), NSET * TOPK * 4, cudaMemcpyHostToDevice, K.st));
            k_moe_assign(dids, K.smap + (size_t)l * NE, NSET, nhost, dfl, nullptr, K.st);
            for (int part : {0, 1, 2}) {
                k_moe_set_part(part);
                for (int j = 0; j < NSET; j++) k_moe_decode(K.xlat, dids + j * TOPK, dw + j * TOPK, dfl + j * TOPK, K.smap + (size_t)l * NE, K.pool, K.hexp[l], K.exp_off, K.ehr, 1, K.act, K.lat, K.st);
                CK(cudaStreamSynchronize(K.st));
                const int it = 320;
                const double t0 = now_s();
                for (int i = 0; i < it; i++) { const int j = i % NSET; k_moe_decode(K.xlat, dids + j * TOPK, dw + j * TOPK, dfl + j * TOPK, K.smap + (size_t)l * NE, K.pool, K.hexp[l], K.exp_off, K.ehr, 1, K.act, K.lat, K.st); }
                CK(cudaStreamSynchronize(K.st));
                fprintf(stderr, "[m5-bench2] GPU moe decode %-18s %-9s %.1f us\n", tag, part == 0 ? "dec1+2" : part == 1 ? "dec1" : "dec2", (now_s() - t0) / it * 1e6);
            }
            k_moe_set_part(0);
        };
        run(10, 0, "10 VRAM");
        run(6, 0, "6 VRAM");
        run(6, 2, "6 VRAM + 2 host");
        run(0, 2, "2 host");
        run(0, 4, "4 host");
        CK(cudaFree(dids)); CK(cudaFree(dw)); CK(cudaFree(dfl));
    });
    // CPU lane: wall time of one decode job (T = 1) with U experts, for several thread counts
    CpuLane& L = e->lane;
    float* saved = L.counts;
    L.counts = nullptr;
    unsigned s = 0x40000000u;
    for (int nact : {6, 8, 10, 12, 16, 20, 24, 28}) {
        if (nact > L.nth) continue;
        L.active = nact;
        for (int U : {1, 2, 4, 6}) {
            double tot = 0;
            const int it = 48;
            for (int j = 0; j < it; j++) {
                for (int k = 0; k < TOPK; k++) { e->h_ids[k] = non[(j * TOPK + k) % non.size()]; e->h_wts[k] = 0.1f; e->h_pfl[k] = k < U ? 0 : 1; }
                e->job->layer = (j * 7) % e->nmoe;  // rotate layers: weights come from DRAM, not L3
                e->job->T = 1;
                e->job->mode = 0;
                ++s;
                std::atomic_thread_fence(std::memory_order_seq_cst);
                const double t0 = now_s();
                e->job->seq = s;
                volatile unsigned* f = L.fl + ((size_t)(s & 1) * (L.R + 1) + L.R) * FL_STRIDE;
                while (*f != s) _mm_pause();
                tot += now_s() - t0;
            }
            const double us = tot / it * 1e6;
            fprintf(stderr, "[m5-bench2] CPU lane %2d thr, %d experts: %7.1f us/job  %6.1f us/expert  %5.1f GB/s\n", nact, U, us, us / U, U * (double)EXPB / us / 1e3);
        }
    }
    L.active = 0;
    L.counts = saved;
}
std::string stats(Engine* e) {
    char b[1024];
    const unsigned long long exp_done = e->lane.experts_done.load();
    const double busy_s = e->lane.ns_busy.load() * 1e-9;
    const double lane_gbs = busy_s > 1e-9 ? ((double)exp_done * EXPB / busy_s / 1e9) : 0.0;
    const int src_id = e->arch_last_src.load(std::memory_order_relaxed);
    const char* src_s = src_id == 1 ? "snapshot" : (src_id == 2 ? "ram" : (src_id == 3 ? "disk" : ""));
    snprintf(b, sizeof b,
             "{\"pos\":%d,\"tp\":%d,\"all_vram\":%d,\"kv_cap\":%d,\"max_ctx\":%d,\"lane_threads\":%d,\"total_experts\":%d,"
             "\"lane_jobs\":%llu,\"lane_experts\":%llu,\"lane_busy_s\":%.3f,\"lane_gb_s\":%.1f,\"vram_slots\":%d,\"pairs_cpu\":%llu,\"pairs_all\":%llu,"
             "\"drafter_misses\":%llu,\"drafter_total\":%llu,\"admitted\":%ld,\"admit_gb\":%.2f,\"rebalance_s\":%.3f,\"pf_cpu_exp\":%llu,\"pf_cpu_s\":%.3f,\"verify_alerts\":%llu,\"verify_worst_rel\":%.2e,"
             "\"arch_ram\":%d,\"arch_ram_bytes\":%lld,\"arch_disk\":%d,\"arch_disk_bytes\":%lld,\"arch_saved\":%lld,\"arch_loaded_ram\":%lld,\"arch_loaded_disk\":%lld,\"arch_evicted\":%lld,\"arch_last_src\":\"%s\"}",
             e->live_pos.load(std::memory_order_acquire), e->R, e->all_vram ? 1 : 0, e->kv_cap, e->cfg.max_ctx, e->lane.nth, e->nmoe * NE,
             (unsigned long long)e->lane.jobs_done.load(), exp_done, busy_s, lane_gbs, e->nslots,
             (unsigned long long)e->lane.pairs_cpu.load(), (unsigned long long)e->lane.pairs_all.load(),
             (unsigned long long)e->lane.drafter_misses.load(), (unsigned long long)e->lane.drafter_total.load(),
             e->admitted, (double)e->admit_bytes / 1e9, e->t_rebalance,
             (unsigned long long)e->lane.pf_cpu_experts.load(), e->lane.pf_cpu_ns.load() * 1e-9,
             (unsigned long long)e->lane.verify_alerts.load(), e->lane.verify_worst_rel,
             e->arch_ram_n.load(std::memory_order_relaxed), e->arch_ram_bytes.load(std::memory_order_relaxed),
             e->disk.num_archives(), e->disk.bytes(),
             e->arch_saved.load(std::memory_order_relaxed), e->arch_loaded_ram.load(std::memory_order_relaxed),
             e->arch_loaded_disk.load(std::memory_order_relaxed), e->arch_evicted.load(std::memory_order_relaxed), src_s);
    return b;
}
}  // namespace m5
