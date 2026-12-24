// How the cards reach each other: the start-up choice of the other engines (src/common/kernels/comm.cu), called as the 27B calls it (q27/engine_setup.inc). A TU of its own: the
// engine's device code does not see it. Names, probe, data check and log lines are the common ones: QE_P2P=0, QE_COMM=auto|p2p|ce|host (prompts), QE_DECODE_COMM=auto|p2p|host.
// Where that choice keeps P2P for the prompts and nobody asked for it, the start times what a prompt does and takes the faster way (exchange_rule.h says why the common probe is not enough).
#include "exchange_comm.h"
#include "exchange_rule.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

#include "../../common/kernels/comm.cu"

// What comm.cu's collectives, which this engine does not launch, ask of the other engines' files
bool qe_fault_skip(int, const char*) { return false; }
void qe_wd_register(void (*)(const QeWdDev&)) {}          // no device watchdog here: the waits of kernels/ have their own limit (WAIT_NS)
int gemm_i8_variant() { return 0; }
void steer_fix(float*, int, int, const SteerArg&, const bf16*, float, bf16*, __half*, cudaStream_t) { throw std::logic_error("mistral5: no steering"); }
extern "C" __attribute__((visibility("hidden"))) const char* qe_internal_build_id() { return "mistral5"; }   // key of the probe's start-up cache (comm_cache.h); cards, links and driver are in the key too

#define CU(x) CUDA_CHECK(x)
namespace m5 {
#include "exchange_hop.cuh"
// The exchanges of one block with experts of a prompt chunk, by all cards at once: each copy waits for the peers' events and pulls from one peer after the other, as Prefill::pull does
struct LinkTimer {
    typedef unsigned long long u;
    const int ng, *dev;
    u most = 0;                                              // bytes of the largest copy
    struct K { cudaStream_t s = nullptr; cudaEvent_t t0 = nullptr, t1 = nullptr, at = nullptr; char *src = nullptr, *dst = nullptr; ProbeChk* res = nullptr; } k[4];
    std::map<std::pair<int, int>, Hop> hops;                 // by target and source
    void use(int r) const { CU(cudaSetDevice(dev[r])); }
    static unsigned salt(int r) { return 0x9E3779B9u * (unsigned)(r + 7); }
    LinkTimer(int n, const int* d, const std::vector<u>& v, const std::vector<u>& w) : ng(n), dev(d) { for (auto* q : {&v, &w}) for (u x : *q) most = std::max(most, x); }
    void open() {                                            // not in the constructor: the destructor frees what is there when it throws
        for (int r = 0; r < ng; r++) {
            use(r);
            CU(cudaStreamCreate(&k[r].s));
            CU(cudaEventCreate(&k[r].t0)); CU(cudaEventCreate(&k[r].t1)); CU(cudaEventCreateWithFlags(&k[r].at, cudaEventDisableTiming));
            CU(cudaMalloc(&k[r].src, most)); CU(cudaMalloc(&k[r].dst, most)); CU(cudaMalloc(&k[r].res, ng * sizeof(ProbeChk)));
            probe_fill_kernel<<<256, 512, 0, k[r].s>>>((unsigned*)k[r].src, most / 4, salt(r));
            CU(cudaGetLastError());
        }
    }
    ~LinkTimer() {
        for (int r = 0; r < ng; r++) { cudaSetDevice(dev[r]); if (k[r].s) cudaStreamSynchronize(k[r].s); }
        for (auto& h : hops) hop_close(h.second);
        for (int r = 0; r < ng; r++) {
            cudaSetDevice(dev[r]);
            if (k[r].s) cudaStreamDestroy(k[r].s);
            for (cudaEvent_t e : {k[r].t0, k[r].t1, k[r].at}) if (e) cudaEventDestroy(e);
            for (void* p : {(void*)k[r].src, (void*)k[r].dst, (void*)k[r].res}) if (p) cudaFree(p);
        }
        cudaGetLastError();
    }
    void pull(bool p2p, int r, int g, u n) {
        use(r);
        CU(cudaStreamWaitEvent(k[r].s, k[g].at, 0));
        if (p2p) { CU(cudaMemcpyPeerAsync(k[r].dst, dev[r], k[g].src, dev[g], n, k[r].s)); return; }
        Hop& h = hops[{r, g}];
        cudaStream_t s = k[r].s;
        auto src = [&] { use(g); };
        auto dst = [&] { use(r); };
        if (!h.s) hop_open(h, dev[g], src, dst);
        hop_copy(h, s, k[r].dst, k[g].src, n, n, 1, src, dst, [&](char* b, const char* q, u w, u at, u m) { CU(cudaMemcpy2DAsync(b, w, q, at, w, m, cudaMemcpyDeviceToHost, h.s)); },
                 [&](char* to, const char* b, u bytes) { CU(cudaMemcpyAsync(to, b, bytes, cudaMemcpyHostToDevice, s)); });
    }
    void pass(bool p2p, const std::vector<u>& pulls) {
        for (u n : pulls) {
            for (int r = 0; r < ng; r++) { use(r); CU(cudaEventRecord(k[r].at, k[r].s)); }
            for (int r = 0; r < ng; r++) for (int i = 1; i < ng; i++) pull(p2p, r, (r + i) % ng, n);
        }
    }
    void sync() { for (int r = 0; r < ng; r++) { use(r); CU(cudaStreamSynchronize(k[r].s)); } }
    double rate(bool p2p, const std::vector<u>& pulls) {     // GB/s into the slowest card
        u all = 0;                                           // into a card in one pass
        for (u x : pulls) all += x * (ng - 1);
        const auto t0 = std::chrono::steady_clock::now();
        pass(p2p, pulls), sync();                                   // wakes links and clocks up; opens the staging pieces
        const int passes = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() > 100 && p2p ? 1 : 3;   // a very slow link: once is enough
        for (int r = 0; r < ng; r++) { use(r); CU(cudaEventRecord(k[r].t0, k[r].s)); }
        for (int i = 0; i < passes; i++) pass(p2p, pulls);
        for (int r = 0; r < ng; r++) { use(r); CU(cudaEventRecord(k[r].t1, k[r].s)); }
        sync();
        float worst = 0;
        for (int r = 0; r < ng; r++) { float ms = 0; use(r); CU(cudaEventElapsedTime(&ms, k[r].t0, k[r].t1)); worst = std::max(worst, ms); }
        return worst > 0 ? all * passes / (worst * 1e6) : 0;
    }
    bool intact() {                                          // the words that the peer copies bring. The common data check writes with the copy engines and reads with kernels only
        const ProbeChk none{0u, 0u, ~0ull};
        for (int r = 0; r < ng; r++) { use(r); CU(cudaEventRecord(k[r].at, k[r].s)); }
        for (int r = 0; r < ng; r++) for (int i = 1; i < ng; i++) {
            const int g = (r + i) % ng;
            use(r);
            CU(cudaMemsetAsync(k[r].dst, 0, most, k[r].s));
            CU(cudaMemcpyAsync(k[r].res + g, &none, sizeof none, cudaMemcpyHostToDevice, k[r].s));
            pull(true, r, g, most);
            probe_verify_kernel<<<256, 512, 0, k[r].s>>>((const unsigned*)k[r].dst, most / 4, salt(g), k[r].res + g);
            CU(cudaGetLastError());
        }
        sync();
        unsigned bad = 0;
        for (int r = 0; r < ng; r++) for (int i = 1; i < ng; i++) { ProbeChk x; use(r); CU(cudaMemcpy(&x, k[r].res + (r + i) % ng, sizeof x, cudaMemcpyDeviceToHost)); bad += x.bad != 0; }
        return !bad;
    }
};
// how: where the numbers are from, for the start line. false: none, the common choice stays
static bool link_rate(int ng, const int* dev, const std::vector<unsigned long long>& pulls, const std::vector<unsigned long long>& small, LinkRate& x, std::string& how) {
    if (const char* t = env_str("M5_TEST_LINKS")) {          // test only: GB/s by P2P and through host memory instead of the measurement ("3.4,12"), of a short turn behind them ("12,15.6,12,7.2")
        if (sscanf(t, "%lf,%lf,%lf,%lf", &x.p2p, &x.host, &x.p2p_s, &x.host_s) >= 2) { how = "TEST: M5_TEST_LINKS"; return true; }
        fprintf(stderr, "mistral5: M5_TEST_LINKS=%s: two numbers expected (P2P, host memory); ignored\n", t);
    }
    if (env_int("CUDA_LAUNCH_BLOCKING", 0)) return false;    // copies one after the other: says nothing
    const std::string key = links_key(comm_cache_hw_key(dev, ng, true), pulls, HPIECE, HSLOTS, small);
    std::map<std::string, std::string> kv;
    if (comm_cache_read("prompt", key, kv, &how) && links_parse(kv, x)) { how = "measured " + how + ", start-up cache; QE_COMM_CACHE=refresh measures again"; return true; }
    int prev = 0;
    CU(cudaGetDevice(&prev));
    const unsigned long long since = comm_now_us();
    const auto t0 = std::chrono::steady_clock::now();
    CommBusyWatch watch(dev, ng);
    watch.start(since);
    bool ok = true;
    try {
        LinkTimer t(ng, dev, pulls, small);
        t.open();
        x.p2p = t.rate(true, pulls), x.p2p_s = t.rate(true, small);
        if (!t.intact()) x.p2p = 0;
        x.host = t.rate(false, pulls), x.host_s = t.rate(false, small);
    } catch (const std::exception& e) {                      // no memory for it, say: the start goes on as it did without this
        fprintf(stderr, "mistral5: the exchanges of the prompts could not be measured (%s)\n", e.what());
        ok = false;
    }
    cudaGetLastError();
    CU(cudaSetDevice(prev));
    if (!ok) return false;
    char b[64];
    snprintf(b, sizeof b, "measured now, %.0f ms", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    how = b;
    watch.poll(since);
    std::string why;
    if (comm_cache_busy(dev, ng, why, since, &watch)) how += ", not kept: " + why;
    else if (x.p2p > 0) comm_cache_write("prompt", key, links_record(x));
    return true;
}

LinkPick link_pick(int ng, int hidden, const int* dev, const std::vector<unsigned long long>& pulls, const std::vector<unsigned long long>& small, bool by_host) {
    if (ng == 1) return LinkPick{false, false, false};     // one card: nothing travels between cards, nothing to choose or to time; the receive buffers of its own words (steering) lie in its memory
    Comm c = comm_create(ng, 64 * hidden, hidden);          // small: only the choice is used
    const bool had = comm_enable_p2p(c, dev);
    if (had) fprintf(stderr, "P2P: peer access between all %d GPUs (the paths: [comm] prefill transfers, [comm] decode collectives)\n", ng);
    const int path = comm_select_path(c, dev, "QE_COMM", false);   // false: the P2P path copies with the copy engines
    const bool verified = c.p2p_verified;
    if (path == kXferHost && c.p2p) {
        comm_free_p2p(c, dev);
        fprintf(stderr, "QE_COMM: collectives through pinned host memory (no peer access)\n");
    }
    LinkPick p{c.p2p, !c.p2p || c.dxfer == kXferHost, had};   // had: nothing switches peer access off again, also not comm_free_p2p
    auto asked = [](const char* v) { const char* s = getenv(v); if (s) for (const char* w : {"p2p", "pull", "push", "ce", "host"}) if (!strcmp(s, w)) return true; return false; };   // (another word is auto, as comm_select_path says)
    const bool can = had && verified, all = !p.p2p && !asked("QE_COMM"), steps = p.p2p && p.host && !asked("QE_DECODE_COMM");
    std::string timed;
    const bool time_it = env_int("M5_LINKS", 1);           // 0: the exchanges of a prompt are not timed, the common choice stands, as in 2.6.2; off switch for a comparison
    if (by_host && p.p2p) p.p2p = false, timed = " (with P2P the start did not fit)";
    if (LinkRate x; time_it && p.p2p && !pulls.empty() && !asked("QE_COMM") && env_int("QE_COMM_PROBE", 1) && link_rate(ng, dev, pulls, small, x, timed)) {
        char b[260];
        p.p2p = prompts_by_p2p(x);
        snprintf(b, sizeof b, " (GB/s into a card while all pull at once: P2P %.1f%s, host memory %.1f, in a short turn %.1f and %.1f; ", x.p2p, x.p2p > 0 ? "" : ", words arrive wrong", x.host, x.p2p_s, x.host_s);
        timed = b + timed + ")";
    }
    if (ng == 4 || !timed.empty())                         // one plain line with both choices
        fprintf(stderr, "mistral5: %d cards: steps exchange %s, prompts %s%s%s\n", ng, p.host ? "through pinned host memory" : "from card to card (P2P)", p.p2p ? "from card to card (P2P)" : "through pinned host memory",
                timed.c_str(), can ? "" : had ? "; peer access is there, its data check failed or was off ([comm] lines)" : "; no peer access between all of them");
    // The cards could reach each other and do not (qengine #12; three of four 3090s across two CPUs): on one CPU host memory costs 5 to 9 % of the decode speed and more of the prompts'. The rule stays, the
    // owner can compare. Not when the owner asked for host memory, and not for a choice that was timed
    if (can && (all || steps))
        fprintf(stderr, "mistral5: WARNING peer access between all %d cards works (data check ok), but the start-up rule chose host memory for %s; the reason is in the [comm] lines above. "
                        "%s forces P2P: compare the speed\n", ng, all ? "everything" : "the steps", all ? "QE_COMM=p2p QE_DECODE_COMM=p2p" : "QE_DECODE_COMM=p2p");
    comm_free_p2p(c, dev);
    for (int i = 0; i < ng; i++) for (uint2* q : {c.hrs[i], c.hag[i]}) if (q) cudaHostUnregister(q), free(q);
    for (void* q : {(void*)c.ll, (void*)c.data, (void*)c.flags}) if (q) cudaFreeHost(q);
    return p;
}
void* link_alloc(size_t bytes, int card) { return comm_host_alloc(bytes, gpu_numa_node(card)); }
void link_free(void* p) { comm_host_free(p); }
}  // namespace m5
