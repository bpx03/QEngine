// The exchange's placer and the lane of a step (src/models/mistral5/moe_placer.cuh, as it is) on a stand-in for the engine and the driver: copies happen at once, a "card" thread writes
// the routing record and waits for the host's words as the kernels do. From the independent review of the one-card branch (12-23), which found with it that nothing compiled the placer
// in a test. A member that moe_placer.cuh takes from Engine::Impl has to exist in the stand-in below: add it there when the build of this test says so.
//   mistral5_placer_mock WORKERS STEPS SLOTS COPIES PAUSE_EVERY : 0 when every layer got its words; a layer that waits longer than 4 s: "TRAP" (what WAIT_NS does), exit 3
//   mistral5_placer_mock                                        : the review's cases one after the other (each in a process of its own), "placer mock: N of M ok"
//     pauses in both forms; no worker in the pool (M3); fewer than 512 slots that can be exchanged: the placer is off and no word is set, so nothing waits (H1); no slot with a home
// Every place carries a signature of the half that lies there (its first 8 bytes; the copies carry it along). The "card" checks every slot that its table led it to: when it reads
// the routing, and again when it has the host's word: "WRONG HALF", exit 4. Planted faults (MOCK_FAULT, read here only; test flags of XSwapCfg): 1 a victim that the same step uses,
// 2 a table word in front of its copy, 3 an expert with only one half in place: each must be found. 2 is found where the word lands (a word that leads to a slot must find its half
// there): by timing it would never show, the window is one copy long and the card reads that expert a step later at the earliest.
//   mistral5_placer_mock WORKERS STEPS SLOTS COPIES PAUSE_EVERY ROWS LATE : steps of ROWS rows (UnionJ's list, one block a layer for all steps). LATE: every 20th step the placer's thread
//     loses its processor in front of the list of layer 5, where nothing misses from there on, and gets it back when the card is one step further at the same layer: 1: that step's list
//     stands there whole (before the cure: a wait without an end, then "TRAP"); 2: it is half written, still under the old step's tag, and says "miss" (before the cure: the policy gave
//     up slots of a layer at which the card did not stand: "WRONG ORDER", exit 4)
// Build: g++ -std=c++20 -O2 -w -pthread -ffp-contract=off -DM5_NG=1 -Isrc/models/mistral5 -Isrc tests/mistral5_placer_mock.cpp src/models/mistral5/moe_lane.cpp src/models/mistral5/moe_lane_step.cpp
#include <array>
#include <functional>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/time.h>
#include <sys/wait.h>
#include "moe_place.h"
#include "moe_swap.h"
#include "moe_lane.h"
#include "moe_lane_step.h"
#include "moe_lane_words.h"
#include "kv_split.h"
#include <chrono>
#include <condition_variable>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <immintrin.h>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <unistd.h>
typedef unsigned long long u64; typedef unsigned short bf16;
// A stream of the stand-in: what is put on it runs in order on a thread of its own, some time later (as on a card: a copy of a half takes a while, more copies wait behind it).
// A small copy takes its bytes when it is called, as the driver does for pageable memory. So a table word that is sent in front of its copy leads to a slot without the half for a while
#include <deque>
struct MStream {
    std::mutex m; std::condition_variable cv; std::deque<std::function<void()>> q; bool busy = false, quit = false; std::thread th;
    MStream() { th = std::thread([this] { for (;;) { std::function<void()> f; { std::unique_lock<std::mutex> l(m); cv.wait(l, [&] { return quit || !q.empty(); }); if (q.empty()) return; f = std::move(q.front()); q.pop_front(); busy = true; } f(); { std::lock_guard<std::mutex> l(m); busy = false; } cv.notify_all(); } }); }
    void put(std::function<void()> f) { { std::lock_guard<std::mutex> l(m); q.push_back(std::move(f)); } cv.notify_all(); }
    void sync() { std::unique_lock<std::mutex> l(m); cv.wait(l, [&] { return q.empty() && !busy; }); }
    void end() { { std::lock_guard<std::mutex> l(m); quit = true; } cv.notify_all(); th.join(); }
};
struct MEvent { std::atomic<long> asked{0}, done{0}; };
typedef MStream* cudaStream_t; typedef MEvent* cudaEvent_t;
enum { cudaMemcpyDeviceToDevice, cudaMemcpyHostToDevice, cudaHostAllocPortable = 1, cudaHostAllocMapped = 2, cudaEventDisableTiming = 2 };
static bool own_stream(cudaStream_t s) { return s && s != (cudaStream_t)1; }
// the table of the stand-in, for the rule "a word that leads to a slot stands behind the copy that fills it": checked when the word lands
static struct { unsigned short* tab = nullptr; int n = 0, h0 = 0; char* base = nullptr; size_t pb = 0; bool order = false; std::atomic<bool> stands{false}; } G;
// With the lane every table word goes out while the card stands at a layer (or is on its way to that wait): only then nobody reads the slots that are given up, of whatever layer they are
static void tab_sent(void* d) {
    if (!G.order || (unsigned short*)d < G.tab || (unsigned short*)d >= G.tab + G.n) return;
    if (!G.stands) { printf("WRONG ORDER: a table word goes out while the card does not stand at a layer\n"); fflush(stdout); _exit(4); }
}
static void tab_landed(void* d) {
    if (!G.tab || (unsigned short*)d < G.tab || (unsigned short*)d >= G.tab + G.n) return;
    const int x = (int)((unsigned short*)d - G.tab), place = *(unsigned short*)d;
    if (place < G.h0 && *(volatile long long*)(G.base + (size_t)place * G.pb) != x + 1) { printf("WRONG HALF: the table word of half %d leads to slot %d, which does not hold it yet\n", x, place); fflush(stdout); _exit(4); }
}
static int copy_us() { static const int us = getenv("MOCK_COPY_US") ? atoi(getenv("MOCK_COPY_US")) : 40; return us; }
static int cudaMemcpyAsync(void* d, const void* s, size_t n, int, cudaStream_t st) {
    if (n == 2) tab_sent(d);
    if (!own_stream(st)) { memcpy(d, s, n); std::atomic_thread_fence(std::memory_order_seq_cst); return 0; }
    if (n <= 64) { std::array<char, 64> b; memcpy(b.data(), s, n); st->put([=] { memcpy(d, b.data(), n); std::atomic_thread_fence(std::memory_order_seq_cst); if (n == 2) tab_landed(d); }); }
    else st->put([=] { if (n > 4096) usleep(copy_us()); memcpy(d, s, n); std::atomic_thread_fence(std::memory_order_seq_cst); });
    return 0;
}
static int cudaStreamCreate(cudaStream_t* s) { *s = new MStream; return 0; }
static int cudaStreamDestroy(cudaStream_t s) { if (own_stream(s)) s->end(); return 0; }
static int cudaEventCreateWithFlags(cudaEvent_t* e, int) { *e = new MEvent; return 0; }
static int cudaEventDestroy(cudaEvent_t) { return 0; }
static int cudaEventRecord(cudaEvent_t e, cudaStream_t s) { const long v = ++e->asked; if (own_stream(s)) s->put([=] { e->done.store(v); }); else e->done.store(v); return 0; }
static int cudaStreamWaitEvent(cudaStream_t s, cudaEvent_t e, int) { const long v = e->asked.load(); if (own_stream(s)) s->put([=] { while (e->done.load() < v) usleep(5); }); return 0; }
static std::atomic<unsigned> issued{0}, ended{0};
static int cudaStreamSynchronize(cudaStream_t s) { if (s == (cudaStream_t)1) while (ended.load() != issued.load()) usleep(5); else if (s) s->sync(); return 0; }   // 1: the card's own stream
static int cudaHostAlloc(void** p, size_t n, int) { *p = calloc(1, n); return 0; }
static int cudaMallocHost(void* p, size_t n) { *(void**)p = calloc(1, n); return 0; }
static int cudaFreeHost(void* p) { free(p); return 0; }
#define CU(x) do { if (x) throw std::runtime_error("cuda"); } while (0)
#define MCHECK(c, ...) do { if (!(c)) { fprintf(stderr, __VA_ARGS__); fputc('\n', stderr); throw std::runtime_error("check"); } } while (0)
static double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static int env_int(const char* n, int d) { const char* v = getenv(n); return v && *v ? atoi(v) : d; }
static const char* env_str(const char* n) { return getenv(n); }
namespace m5 {
constexpr int TOPK = 10, ISS = 16, LAT = 768, W2S = TOPK * LAT, NEXP = 512, XREC = 256, XW = 12, XUN0 = 16, XUN = XUN0 + TOPK * 32, XTN = 16384, A1S = TOPK * 4096;
constexpr bool XTAB = true;
struct Block { char ffn; bool mqa; };
struct UnL { int id[320]; };
struct Card { cudaStream_t s = (cudaStream_t)1; float* w2p; UnL* un; int* ids; void use() const {} int* xn(int) const { return ids; } template <class T> T* mal(u64 n, bool = false) { return (T*)calloc(n, sizeof(T)); } };
struct Engine { struct Impl; };
struct Engine::Impl {
    struct { int rows = 1, mtp = 0; } cfg;
    std::vector<Block> blocks;
    Card c[1];
    XMap xm; struct { char* base; } xpr[1]; u64 xpb[1]; unsigned short* xtab[1]; int xlayers = 28;
    bf16* xlatr = nullptr; float* xew = nullptr; bool xlane_step = false, dead = false;
    static constexpr int SWAP_DEF = 1;
    static int lane_step_env() { return env_int("M5_LANE_STEP", 1); }
    int workers = 8;
    std::shared_ptr<lane::Lane> xlane;
    void lane_pool() { if (xlane) return; lane::Cfg k; k.workers = workers, k.spins = 200000; xlane = std::make_shared<lane::Lane>(k); }
    void lane_act(int, unsigned, const float* s, float* a, int n, cudaStream_t) { for (int i = 0; i < n; i++) a[i] = s[i]; }
    float *xtin = nullptr, *xtout = nullptr;
    struct { bf16 *lat, *a1; int *n1, *n2; float* ew; } xfix;
    bool xhost[1] = {true};
    int *xun = nullptr, *xrec = nullptr;
    int xrec_str() const { return xlayers * cfg.rows * ISS; }
    struct Placer; Placer* placer = nullptr; unsigned* xw = nullptr; int xh0 = 0;
    void placer_start(); void placer_stop(); void placer_wake(); void placer_pause(); void placer_resume(); int placer_lend(int need);
    static int lane_cpus() { return 16; }
    void lane_repair(int, int, int, int, cudaStream_t) {}
};
// the placer's thread loses its processor in a wait, when the card's thread says so (stall 1), and has lost it (2) until the card gives it back (0)
static std::atomic<int> stall{0};
static void mock_pause() { int one = 1; if (stall.load() == 1 && stall.compare_exchange_strong(one, 2)) while (stall.load() == 2) usleep(5); else __builtin_ia32_pause(); }
#define _mm_pause mock_pause
#include "moe_placer.cuh"
#undef _mm_pause
}
using namespace m5;
static int all(const char* self) {                       // the review's cases, each in a process of its own (a TRAP ends its process)
    struct Case { const char* what; const char* args; const char* env; int want; const char* line; } cs[] = {
        {"pauses, the lane of a step", "6 300 8000 8000 10", "M5_LANE_STEP=1", 0, "placer runs, words set, lane of a step on"},
        {"pauses, the exchange alone", "6 300 8000 8000 10", "M5_LANE_STEP=0", 0, "placer runs, words set, lane of a step off"},
        {"no worker in the pool (review M3)", "0 300 8000 8000 10", "M5_LANE_STEP=1", 0, "placer runs"},
        {"400 slots: the exchange is off and no word is set (review H1)", "6 300 400 400 0", "M5_LANE_STEP=1", 0, "placer is off, words not set"},
        {"400 slots, no lane (review H1)", "6 300 400 400 0", "M5_LANE_STEP=0", 0, "placer is off, words not set"},
        {"no slot keeps a home", "6 300 8000 0 0", "M5_LANE_STEP=1", 0, "placer is off, words not set"},
        {"steps of 4 rows, the lane of a step", "6 300 8000 8000 10 4 0", "M5_LANE_STEP=1", 0, "placer runs, words set, lane of a step on"},
        {"steps of 4 rows, the exchange alone", "6 300 8000 8000 10 4 0", "M5_LANE_STEP=0", 0, "placer runs, words set, lane of a step off"},
        {"the placer a step late, the next list there, the lane of a step", "6 300 8000 8000 0 4 1", "M5_LANE_STEP=1", 0, "15 times late"},
        {"the placer a step late, the next list there, the exchange alone", "6 300 8000 8000 0 4 1", "M5_LANE_STEP=0", 0, "15 times late"},
        {"the placer a step late, the next list half there, the lane", "6 300 8000 8000 0 4 2", "M5_LANE_STEP=1", 0, "15 times late"},
        {"the placer a step late, the next list half there, no lane", "6 300 8000 8000 0 4 2", "M5_LANE_STEP=0", 0, "15 times late"},
        {"fault: a victim that the same step uses, the exchange alone: found", "6 300 8000 8000 0", "M5_LANE_STEP=0 MOCK_FAULT=1", 4, "WRONG HALF"},
        {"fault: a victim that the same step uses, the lane of a step: found", "6 300 8000 8000 0", "M5_LANE_STEP=1 MOCK_FAULT=1", 4, "WRONG HALF"},
        {"fault: a table word in front of its copy, the lane of a step: found", "6 300 8000 8000 0", "M5_LANE_STEP=1 MOCK_FAULT=2", 4, "WRONG HALF"},
        {"fault: a table word in front of its copy, the exchange alone: found", "6 300 8000 8000 0", "M5_LANE_STEP=0 MOCK_FAULT=2", 4, "WRONG HALF"},
        {"fault: an expert with one half in place, the exchange alone: found", "6 300 8000 8000 0", "M5_LANE_STEP=0 MOCK_FAULT=3", 4, "WRONG HALF"},
        {"fault: an expert with one half in place, the lane of a step: found", "6 300 8000 8000 0", "M5_LANE_STEP=1 MOCK_FAULT=3", 4, "WRONG HALF"},
    };
    int ok = 0, n = 0;
    for (const Case& c : cs) {
        char cmd[1024];
        snprintf(cmd, sizeof cmd, "env %s timeout 60 %s %s 2>/dev/null", c.env, self, c.args);
        FILE* f = popen(cmd, "r");
        std::string out; char b[512];
        while (f && fgets(b, sizeof b, f)) out += b;
        const int st = f ? pclose(f) : -1, code = WIFEXITED(st) ? WEXITSTATUS(st) : -1;
        const bool good = code == c.want && out.find(c.line) != std::string::npos && (c.want || out.find("map rule 0;") != std::string::npos);
        printf("  %-66s %s\n", c.what, good ? "ok" : "FAILED");
        if (!good) printf("%s    (exit %d)\n", out.c_str(), code);
        ok += good, n++;
    }
    printf("placer mock: %d of %d ok\n", ok, n);
    return ok != n;
}
int main(int argc, char** argv) {
    if (argc < 6) return all(argv[0]);
    const int R = argc > 6 ? atoi(argv[6]) : 1, late = argc > 7 ? atoi(argv[7]) : 0;
    const int workers = atoi(argv[1]), steps = atoi(argv[2]), slots = atoi(argv[3]), copies = atoi(argv[4]), every = atoi(argv[5]);
    Engine::Impl e;
    e.workers = workers, e.cfg.rows = R;
    for (int i = 0; i < 28; i++) e.blocks.push_back({'E', i % 3 == 0});
    e.c[0].w2p = (float*)calloc(R * W2S, 4), e.c[0].un = new UnL, e.c[0].ids = (int*)calloc(64, 4);
    const int n = 28 * NEXP * 2;
    std::vector<int> o(n);
    for (int i = 0; i < n; i++) { const int x = i / 2, l = x % 28, r = x / 28; o[i] = xhalf(l, r, i & 1, NEXP); }
    if (!e.xm.init(n, slots, copies, 128, o)) return 9;
    e.xpb[0] = lstep::HALF;
    // all places share one half's bytes in this stand-in: the address range is backed by the same few pages is too much trouble, so copies are left out of the memory: a small HALF of zeros a place
    e.xpr[0].base = (char*)mmap(nullptr, (size_t)e.xm.places() * lstep::HALF, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    e.xtab[0] = (unsigned short*)calloc(n, 2);
    for (int i = 0; i < n; i++) e.xtab[0][i] = e.xm.at[i];
    auto sig = [&](int place) -> volatile long long& { return *(volatile long long*)(e.xpr[0].base + (size_t)place * lstep::HALF); };
    for (int i = 0; i < n; i++) { if (e.xm.slot[i] >= 0) sig(e.xm.slot[i]) = i + 1; if (e.xm.home[i] >= 0) sig(e.xm.home[i]) = i + 1; }
    e.xrec = (int*)calloc((size_t)XREC * e.xrec_str(), 4), e.xun = (int*)calloc(28 * XUN, 4), e.xlatr = (bf16*)calloc(28 * R * LAT, 2), e.xew = (float*)calloc(28 * R * TOPK, 4);
    e.placer_start();
    G.tab = e.xtab[0], G.n = n, G.h0 = e.xh0, G.base = e.xpr[0].base, G.pb = lstep::HALF;
    if (e.placer) { const int f = env_int("MOCK_FAULT", 0); e.placer->sw.cfg.test_wrong_victim = f == 1, e.placer->sw.cfg.test_tab_first = f == 2, e.placer->sw.cfg.test_one_half = f == 3; }
    printf("placer %s, words %s, lane of a step %s\n", e.placer ? "runs" : "is off", e.xw ? "set" : "not set", e.xlane_step ? "on" : "off");
    std::atomic<bool> stop{false};
    std::mt19937 g(5);
    double worst = 0; long waits = 0, lates = 0;
    G.order = R > 1 && e.placer && e.xlane_step;
    // A layer of a step of several rows: UnionJ's order of writes (ids and tags of the rows, the list, its tag, then word 11 of every row). calm: only experts that are in slots
    // back: the placer gets its processor again here: 1: when the list and the records are written, 2: when the list is written but for its tag
    auto several = [&](unsigned tag, int l, bool calm, int back) {
        const bool ln = e.xlane_step;
        int id[32][TOPK];
        std::vector<int> un;
        auto home = [&](int x) { return e.xtab[0][xhalf(l, x, 0, NEXP)] >= e.xh0 || e.xtab[0][xhalf(l, x, 1, NEXP)] >= e.xh0; };
        for (int r = 0; r < R; r++) for (int k = 0; k < TOPK; k++) { bool no; do { id[r][k] = g() % 4 ? g() % 200 : g() % NEXP; no = calm && home(id[r][k]); for (int j = 0; j < k; j++) no |= id[r][j] == id[r][k]; } while (no); un.push_back(id[r][k]); }
        std::sort(un.begin(), un.end()), un.erase(std::unique(un.begin(), un.end()), un.end());
        const int n = (int)un.size();
        std::vector<int> p1(n), p2(n);
        volatile int *q = e.xun + (size_t)l * XUN, *w = e.xrec + (size_t)(tag & (XREC - 1)) * e.xrec_str() + (size_t)l * R * ISS;
        for (int r = 0; r < R; r++) { for (int k = 0; k < TOPK; k++) w[r * ISS + k] = id[r][k], e.xew[(l * R + r) * TOPK + k] = .1f; w[r * ISS + TOPK] = (int)tag; }
        int hs = 0;
        for (int u = 0; u < n; u++) { p1[u] = e.xtab[0][xhalf(l, un[u], 0, NEXP)], p2[u] = e.xtab[0][xhalf(l, un[u], 1, NEXP)], e.c[0].un->id[u] = p1[u], hs += p1[u] >= e.xh0 || p2[u] >= e.xh0; }
        auto look = [&](const char* when) {
            for (int u = 0; u < n; u++) if (sig(p1[u]) != xhalf(l, un[u], 0, NEXP) + 1 || sig(p2[u]) != xhalf(l, un[u], 1, NEXP) + 1) { printf("WRONG HALF: step %u of %d rows, layer %d, expert %d %s\n", tag, R, l, un[u], when); fflush(stdout); _exit(4); }
        };
        if (e.xw) ((volatile unsigned*)e.xw)[XW * l] = hs && !ln ? tag : 0;
        for (int u = 0; u < n; u++) q[XUN0 + u] = un[u];
        q[1] = n, q[2] = hs;
        std::atomic_thread_fence(std::memory_order_seq_cst);
        if (back == 2) { stall = 0; usleep(5000); }       // the old tag over the new list for a while
        if (hs) G.stands = true;
        q[0] = (int)tag;
        std::atomic_thread_fence(std::memory_order_seq_cst);
        for (int r = 0; r < R; r++) {
            unsigned cnt = 0, mk = 0;
            for (int k = 0; k < TOPK; k++) { const int a = e.xtab[0][xhalf(l, id[r][k], 0, NEXP)] >= e.xh0, b = e.xtab[0][xhalf(l, id[r][k], 1, NEXP)] >= e.xh0; cnt += a + b, mk |= (unsigned)(ln && (a || b)) << k; }
            w[r * ISS + TOPK + 1] = (int)(cnt | mk << 6 | (tag & 0xffff) << 16);
        }
        if (back == 1) stall = 0;
        if (!e.xw || !hs) { look("at the router's read"); return; }
        const double t0 = now_s(); waits++;
        volatile unsigned* rd = e.xw + XW * l + (ln ? 6 : 1);
        while (*rd != tag) if (now_s() - t0 > 4.) { printf("TRAP: step %u of %d rows, layer %d waited 4 s for the host's word\n", tag, R, l); fflush(stdout); _exit(3); }
        worst = std::max(worst, now_s() - t0);
        if (!ln) for (int u = 0; u < n; u++) p1[u] = ((volatile int*)e.c[0].un->id)[u];
        look("behind the host's word");
        G.stands = false;
    };
    std::thread card([&] {
        for (unsigned tag = 1; !stop; tag++) {
            while (issued.load() < tag) { if (stop) return; usleep(2); }
            constexpr int LL = 5;                         // the placer is late at this layer, from step 20 n + 10 to the next one
            const bool one = late && tag % 20 == 10, two = late && tag % 20 == 11;
            for (int l = 0; l < 28 && R > 1; l++) {
                if (one && l == LL) {                     // the placer has served layer 4 and waits for this layer's list: now it loses its processor
                    stall = 1;
                    const double t0 = now_s();
                    while (stall.load() != 2) if (now_s() - t0 > 4.) { printf("TRAP: the placer does not wait for step %u, layer %d\n", tag, l); fflush(stdout); _exit(3); }
                    lates++;
                }
                several(tag, l, (one && l >= LL) || (two && l < LL), two && l == LL ? late : 0);
            }
            for (int l = 0; l < 28 && R == 1; l++) {
                int id[TOPK]; for (int k = 0; k < TOPK; k++) { bool dup; do { id[k] = g() % 4 ? g() % 200 : g() % NEXP; dup = false; for (int j = 0; j < k; j++) dup |= id[j] == id[k]; } while (dup); }
                unsigned mask = 0; int cnt = 0, p1[TOPK], p2[TOPK];
                for (int k = 0; k < TOPK; k++) { p1[k] = e.xtab[0][xhalf(l, id[k], 0, NEXP)], p2[k] = e.xtab[0][xhalf(l, id[k], 1, NEXP)]; const int a = p1[k] >= e.xh0, b = p2[k] >= e.xh0; cnt += a + b; if (a || b) mask |= 1u << k; e.xew[l * TOPK + k] = .1f; e.c[0].ids[k] = p1[k]; }
                // what a job would read: the places the table gave (the w1 place may be given again by the host in front of its word). Every one must hold its half
                auto look = [&](bool again) {
                    for (int k = 0; k < TOPK; k++) {
                        const int a = again && !e.xlane_step ? e.c[0].ids[k] : p1[k], b = p2[k];
                        if (sig(a) != xhalf(l, id[k], 0, NEXP) + 1 || sig(b) != xhalf(l, id[k], 1, NEXP) + 1) { printf("WRONG HALF: step %u, layer %d, expert %d reads place %d / %d %s\n", tag, l, id[k], a, b, again ? "behind the host's word" : "at the router's read"); fflush(stdout); _exit(4); }
                    }
                };
                const bool ln = e.xlane_step;
                volatile int* q = e.xrec + (size_t)(tag & (XREC - 1)) * e.xrec_str() + (size_t)l * ISS;
                if (e.xw) ((volatile unsigned*)e.xw)[XW * l] = cnt && !ln ? tag : 0;
                for (int k = 0; k < TOPK; k++) q[k] = id[k];
                std::atomic_thread_fence(std::memory_order_seq_cst);
                q[10] = (int)tag, q[11] = (int)((unsigned)cnt | (ln ? mask << 6 : 0) | (tag & 0xffff) << 16);
                if (!e.xw || !cnt) { look(false); continue; }   // no words: the jobs wait for nothing and read at once
                const double t0 = now_s(); waits++;
                volatile unsigned* w = e.xw + XW * l + (ln ? 6 : 1);
                while (*w != tag) if (now_s() - t0 > 4.) { printf("TRAP: step %u, layer %d waited 4 s for the host's word\n", tag, l); fflush(stdout); _exit(3); }
                worst = std::max(worst, now_s() - t0);
                look(true);
            }
            ended.fetch_add(1);
        }
    });
    const double t0 = now_s();
    for (int s = 0; s < steps; s++) {
        e.placer_wake(), issued.fetch_add(1);
        while (ended.load() != issued.load()) usleep(5);
        if (every && s % every == every - 1) { e.placer_pause(); usleep(300); e.placer_resume(); }
        if (s == steps / 2) usleep(400000);               // a break between two replies: the placer goes to sleep
    }
    const double t = now_s() - t0;
    stop = true; card.join();
    rusage r0{}, r1{}; getrusage(RUSAGE_SELF, &r0); sleep(2); getrusage(RUSAGE_SELF, &r1);
    const double idle = (r1.ru_utime.tv_sec - r0.ru_utime.tv_sec) + (r1.ru_utime.tv_usec - r0.ru_utime.tv_usec) * 1e-6 + (r1.ru_stime.tv_sec - r0.ru_stime.tv_sec) + (r1.ru_stime.tv_usec - r0.ru_stime.tv_usec) * 1e-6;
    e.placer_stop();
    if (late) printf("%ld times late\n", lates);
    printf("%d steps in %.2f s, %ld waits, the longest %.2f ms; processor time of the whole process in 2 s without a step: %.3f s; map rule %d; ended\n", steps, t, waits, worst * 1e3, idle, e.xm.broken());
    return 0;
}
