// The host side of Glimmer's image tower (src/models/glimmer/vision.cu) on a stand-in for the CUDA runtime: jobs, the cache's memory, batches,
// order between streams. No GPU, kernels do nothing. Built and run by test_glimmer_vision.py:  glimmer_vision_host MODEL all|race|rest
// MODEL: any directory with the checkpoint's headers (the test makes one of zeros). race: two submits at once, for the thread sanitizer.
#include <cuda_runtime.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "../src/models/glimmer/vision.h"

namespace fake {
using Clock = std::map<const void*, int>;                    // per stream: how many of its operations came before
struct Copy { char* dst; size_t n; const void* stream; Clock after; };
std::mutex mu;
std::map<const void*, Clock> stream, event;
std::vector<Copy> copies;
std::map<void*, size_t> host;                                // pinned blocks
std::function<bool(size_t)> no_host = [](size_t) { return false; };   // this allocation fails (or waits)
std::function<bool()> no_pin = [] { return false; };          // the same for ordinary memory that is to be pinned (the weights)
std::atomic<int> pinning{0}, together{0};                     // calls at work, the most at once
std::atomic<int> no_stream{0}, peer_on{0}, peer_copies{0}, kernels{0};
std::atomic<int> no_wait{0};                                  // the n-th wait for an event from now on fails, 0: none
std::atomic<bool> throws{false};                              // an error is an exception, as in the engine
std::atomic<size_t> registered{0}, largest_reg{0};            // ordinary memory pinned in parts (the weights read behind the start)
std::map<void*, size_t> regs;
int op(const void* s) { return ++stream[s][s]; }
size_t pinned(size_t least) { std::lock_guard<std::mutex> g(mu); size_t n = 0; for (auto& [p, b] : host) n += b >= least ? b : 0; return n; }
}  // namespace fake

extern "C" {
cudaError_t cudaHostAlloc(void** p, size_t n, unsigned) {
    if (fake::no_host(n)) return *p = nullptr, cudaErrorMemoryAllocation;
    *p = malloc(n);
    std::lock_guard<std::mutex> g(fake::mu);
    fake::host[*p] = n;
    return cudaSuccess;
}
cudaError_t cudaFreeHost(void* p) { { std::lock_guard<std::mutex> g(fake::mu); fake::host.erase(p); } free(p); return cudaSuccess; }
cudaError_t cudaHostRegister(void* p, size_t n, unsigned) {
    if (fake::no_pin()) return cudaErrorMemoryAllocation;
    fake::together = std::max(fake::together.load(), ++fake::pinning);
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
    fake::pinning--;
    std::lock_guard<std::mutex> g(fake::mu);
    fake::regs[p] = n, fake::registered += n, fake::largest_reg = std::max(fake::largest_reg.load(), n);
    return cudaSuccess;
}
cudaError_t cudaHostUnregister(void* p) { std::lock_guard<std::mutex> g(fake::mu); fake::registered -= fake::regs[p], fake::regs.erase(p); return cudaSuccess; }
cudaError_t cudaSetDevice(int) { return cudaSuccess; }
cudaError_t cudaGetLastError() { return cudaSuccess; }
cudaError_t cudaGetDeviceProperties(cudaDeviceProp* p, int) { memset((void*)p, 0, sizeof *p); p->multiProcessorCount = 82; return cudaSuccess; }
cudaError_t cudaDeviceCanAccessPeer(int* can, int, int) { *can = 1; return cudaSuccess; }
cudaError_t cudaDeviceEnablePeerAccess(int, unsigned) { fake::peer_on++; return cudaSuccess; }
cudaError_t cudaFuncSetAttribute(const void*, cudaFuncAttribute, int) { return cudaSuccess; }
cudaError_t cudaStreamCreateWithFlags(cudaStream_t* s, unsigned) { if (fake::no_stream > 0) return fake::no_stream--, cudaErrorMemoryAllocation; *s = (cudaStream_t)malloc(8); return cudaSuccess; }
cudaError_t cudaStreamDestroy(cudaStream_t s) { free(s); return cudaSuccess; }
cudaError_t cudaStreamSynchronize(cudaStream_t) { return cudaSuccess; }
cudaError_t cudaEventCreateWithFlags(cudaEvent_t* e, unsigned) { *e = (cudaEvent_t)malloc(8); return cudaSuccess; }
cudaError_t cudaEventDestroy(cudaEvent_t e) { free(e); return cudaSuccess; }
cudaError_t cudaEventQuery(cudaEvent_t) { return cudaSuccess; }
cudaError_t cudaEventSynchronize(cudaEvent_t) { return cudaSuccess; }
cudaError_t cudaEventRecord(cudaEvent_t e, cudaStream_t s) { std::lock_guard<std::mutex> g(fake::mu); fake::op(s), fake::event[e] = fake::stream[s]; return cudaSuccess; }
cudaError_t cudaStreamWaitEvent(cudaStream_t s, cudaEvent_t e, unsigned) {
    if (fake::no_wait > 0 && !--fake::no_wait) return cudaErrorInvalidValue;
    std::lock_guard<std::mutex> g(fake::mu);
    for (auto& [x, n] : fake::event[e]) { int& m = fake::stream[s][x]; m = std::max(m, n); }
    return cudaSuccess;
}
cudaError_t cudaMemcpyAsync(void* d, const void*, size_t n, cudaMemcpyKind, cudaStream_t s) { std::lock_guard<std::mutex> g(fake::mu); fake::op(s), fake::copies.push_back({(char*)d, n, s, fake::stream[s]}); return cudaSuccess; }
cudaError_t cudaMemcpyPeerAsync(void*, int, const void*, int, size_t, cudaStream_t s) { std::lock_guard<std::mutex> g(fake::mu); fake::op(s), fake::peer_copies++; return cudaSuccess; }
cudaError_t cudaMemsetAsync(void*, int, size_t, cudaStream_t s) { std::lock_guard<std::mutex> g(fake::mu); fake::op(s); return cudaSuccess; }
// what the compiler's launch stubs call
static thread_local cudaStream_t next;
unsigned __cudaPushCallConfiguration(dim3, dim3, size_t, cudaStream_t s) { next = s; return 0; }
cudaError_t __cudaPopCallConfiguration(dim3*, dim3*, size_t*, void* s) { *(cudaStream_t*)s = next; return cudaSuccess; }
cudaError_t __cudaGetKernel(cudaKernel_t* k, const void*) { *k = nullptr; return cudaSuccess; }
cudaError_t __cudaLaunchKernel(cudaKernel_t, dim3, dim3, void**, size_t, cudaStream_t s) { std::lock_guard<std::mutex> g(fake::mu); fake::op(s), fake::kernels++; return cudaSuccess; }
void** __cudaRegisterFatBinary(void*) { static void* h; return &h; }
void __cudaRegisterFatBinaryEnd(void**) {}
void __cudaUnregisterFatBinary(void**) {}
void __cudaRegisterFunction(void**, const char*, char*, const char*, int, uint3*, uint3*, dim3*, dim3*, int*) {}
}
[[noreturn]] void qe_fatal_cuda(int e, const char* f, int l) { if (fake::throws) throw std::runtime_error("CUDA"); fprintf(stderr, "CUDA error %d at %s:%d: the process ends\n", e, f, l); _Exit(1); }
[[noreturn]] void qe_fatal_check() { _Exit(1); }

using namespace glv;
static int bad = 0;
static void is(bool ok, const char* what) { printf("%s  %s\n", ok ? "ok  " : "FAIL", what); fflush(stdout); bad += !ok; }
static std::string gb_file;                                 // QE_MEMAVAIL_GB=@file (src/common/memory_host.h): what the host has free
static void host_memory(int gb) { FILE* f = fopen(gb_file.c_str(), "w"); fprintf(f, "%d\n", gb); fclose(f); }
static bool eventually(const std::function<bool()>& f) { for (int i = 0; i < 200; i++) { if (f()) return true; std::this_thread::sleep_for(std::chrono::milliseconds(10)); } return false; }

constexpr size_t SLAB_B = (size_t)SLAB * HID * 2, WEIGHTS = (size_t)1 << 30;
constexpr int FULL = 28 * 64;                                // side of an image of 4,096 tokens: two fill a slab
static std::vector<uint8_t> px((size_t)FULL * FULL * 3, 77);
static uint64_t key = 1;
static Image img(int side) { return {px.data(), side, side, {key++, 5}}; }
static size_t slabs() { return (fake::pinned(SLAB_B) - fake::pinned(WEIGHTS)) / SLAB_B; }
template <class O> void no_peer(O& o) { if constexpr (requires { o.peer; }) o.peer = false; }

struct Engine {                                              // plays the engine's worker; lends malloc'ed memory
    Vision v;
    std::vector<cudaStream_t> st;
    std::vector<size_t> avail;
    std::vector<char*> work;
    std::vector<size_t> bytes;
    Engine(const char* m, int cards, Options o) : v(m, [&] { std::vector<int> c; for (int i = 0; i < cards; i++) c.push_back(i); return c; }(), o), st(cards), avail(cards, (size_t)4 << 30), work(cards, nullptr), bytes(cards) {
        for (auto& s : st) cudaStreamCreateWithFlags(&s, 0);
    }
    bool planned() { for (int i = 0; i < 3000; i++) { if (v.plan(avail.data())) return true; if (!v.busy()) return false; std::this_thread::sleep_for(std::chrono::milliseconds(1)); } return false; }   // (the weights are being read)
    void lend() { for (size_t c = 0; c < st.size(); c++) if (const size_t n = v.need((int)c).work) { free(v.take_work((int)c)); v.lend((int)c, work[c] = (char*)malloc(n), bytes[c] = n); } }
    bool finish(int j) { for (int i = 0; i < 5000 && !v.done(j); i++) { if (v.plan(avail.data())) lend(); v.advance(st.data()); std::this_thread::sleep_for(std::chrono::microseconds(200)); } return v.done(j) && !v.failed(j); }
    ~Engine() { for (size_t c = 0; c < st.size(); c++) free(v.take_work((int)c)); }
};

static void cache_memory(const char* model) {
    Options o;
    o.cache_bytes = SLAB_B;                                  // one slab
    Engine e(model, 1, o);
    auto many = [&](int n) { std::vector<Image> x; for (int i = 0; i < n; i++) x.push_back(img(FULL)); return e.v.submit(x); };
    const int a = many(10);
    is(a > 0 && slabs() == 5, "10 images of 4,096 tokens in use at once: the cache grows over its limit");
    is(e.finish(a), "and they are computed");
    const void* const* table = e.v.slabs();
    e.v.release(a);
    is(eventually([] { return slabs() == 1; }), "released: the memory above the limit goes back to the system");
    const int b = many(4);
    is(b > 0 && table == e.v.slabs() && e.finish(b), "and is taken again for the next ones");
    bool places = true;
    for (int i = 0; i < 4; i++) places &= (const char*)table[e.v.row(b, i) / SLAB] + (size_t)(e.v.row(b, i) % SLAB) * HID * 2 == e.v.rows(b, i);
    is(places, "the cards' table leads to their rows");
    e.v.release(b);
    eventually([] { return slabs() == 1; });
    const int f = many(2);                                   // the limit is full of images in use
    host_memory(4);
    is(f > 0 && many(1) == Vision::NO_ROOM && slabs() == 1, "above the limit and little free host memory: NO_ROOM, nothing pinned");
    host_memory(1000);
    is(e.finish(f), "the images that were there are not touched");
    e.v.release(f);
    const int g = many(6);
    e.v.release(g);
    is(eventually([&] { return slabs() == 1 && !e.v.busy(); }), "a request dropped before its turn leaves nothing behind");
}

static void lock(const char* model) {
    Engine e(model, 1, {});
    e.finish(e.v.submit({img(28)}));                         // (slab and weights are there)
    fake::no_host = [](size_t n) { if (n == SLAB_B) std::this_thread::sleep_for(std::chrono::milliseconds(400)); return false; };
    std::atomic<bool> stop{false};
    double most = 0;
    std::thread worker([&] {
        while (!stop) {
            const auto t = std::chrono::steady_clock::now();
            e.v.busy();
            most = std::max(most, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count());
            std::this_thread::sleep_for(std::chrono::microseconds(100));
        }
    });
    const int j = e.v.submit({img(FULL), img(FULL)});
    stop = true;
    worker.join();
    fake::no_host = [](size_t) { return false; };
    printf("      a new slab took 400 ms, the engine's worker waited %.1f ms at most\n", most);
    is(j > 0 && most < 200, "the engine's worker does not wait for a new slab");
}

// the weights before the first image: one thread, piece by piece, only while the server says that nobody asks; an image takes the rest at once
static void ahead(const char* model) {
    constexpr size_t ALL = (size_t)SEGS * SEG;
    auto within = [](int s, const std::function<bool()>& f) { for (int i = 0; i < s * 100; i++) { if (f()) return true; std::this_thread::sleep_for(std::chrono::milliseconds(10)); } return false; };
    auto rests = [] { const size_t a = fake::registered; std::this_thread::sleep_for(std::chrono::milliseconds(700)); return fake::registered == a; };
    {
        Engine e(model, 1, {});
        const bool r = e.v.read_ahead(false);
        std::this_thread::sleep_for(std::chrono::milliseconds(200));
        is(!r && !fake::registered && !fake::pinned(WEIGHTS), "a request is open at the start: nothing is read");
        e.v.read_ahead(true), e.v.read_ahead(true);
        is(within(60, [] { return fake::registered >= 2 * SEG; }), "nobody asks: the weights are read");
        e.v.read_ahead(false);
        std::this_thread::sleep_for(std::chrono::milliseconds(1500));   // (the piece that was begun ends)
        const size_t at = fake::registered;
        is(rests() && at < ALL, "a request comes: no further piece begins");
        printf("      %zu of %zu MB were read by then\n", at >> 20, ALL >> 20);
        is(within(300, [&] { return e.v.read_ahead(true); }) && fake::registered == ALL && fake::largest_reg == SEG && !fake::pinned(WEIGHTS), "quiet again: read to the end, pinned in blocks of 30 MiB, never in one piece");
        is(e.finish(e.v.submit({img(280)})) && fake::registered == ALL, "and the first image takes them, they are read once");
    }
    is(!fake::registered, "the tower ends: its blocks are pinned no longer");
    {
        Engine e(model, 1, {});
        e.v.read_ahead(true);
        within(60, [] { return fake::registered >= SEG; });
        e.v.read_ahead(false);                               // (the image's own request is open)
        const size_t at = fake::registered;
        const int j = e.v.submit({img(280)});
        is(at < ALL && within(120, [&] { return e.v.plan(e.avail.data()); }) && e.finish(j) && fake::registered == ALL, "an image that comes meanwhile reads the rest at once, whatever the server says");
    }
    {
        Engine e(model, 1, {});
        e.v.read_ahead(true);
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    is(!fake::registered, "the tower ends while it reads: the reading ends, nothing stays pinned");
    host_memory(9);
    Engine e(model, 1, {});
    const bool no = e.v.read_ahead(true);
    std::this_thread::sleep_for(std::chrono::milliseconds(300));
    is(no && !fake::registered && !fake::pinned(WEIGHTS), "little host memory: nothing is read ahead, and no more calls are asked for");
    host_memory(1000);
    is(e.finish(e.v.submit({img(280)})) && fake::registered == ALL && fake::largest_reg == SEG && fake::together == 1 && !fake::pinned(WEIGHTS), "the first image reads them: pinned in blocks, one at a time, never in one piece (it would stop every launch for 0.65 s)");
    fake::no_host = [](size_t) { return false; };
}

// GLIMMER_TOWER_REST_S (test_glimmer_vision.py sets 0.2): the weights go back when nobody has sent an image for so long, and the next one reads them again. Also one that is on its way at that moment
static void rest(const char* model) {
    constexpr size_t ALL = (size_t)SEGS * SEG;
    auto pause = [] { std::this_thread::sleep_for(std::chrono::milliseconds(300)); };
    Engine e(model, 1, {});
    int j = e.v.submit({img(280)});
    is(e.finish(j) && fake::registered == ALL, "an image: the weights are there");
    pause();
    e.v.read_ahead(true);
    is(fake::registered == ALL, "its request is still open: they stay, however long ago it came");
    e.v.release(j);
    e.v.read_ahead(true);
    is(fake::registered == ALL, "it ends: they stay for a while");
    pause();
    e.v.read_ahead(false);
    is(fake::registered == ALL, "somebody asks for something: they stay");
    is(!e.v.read_ahead(true) && !fake::registered && !fake::pinned(WEIGHTS), "nobody for so long: the weights go back, and the server is to go on asking");
    e.v.read_ahead(true);
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    is(!fake::registered, "and are not read ahead again");
    j = e.v.submit({img(280)});
    is(j > 0 && e.finish(j) && fake::registered == ALL, "the next image reads them again and is computed");
    e.v.release(j);
    pause();                                                 // the case of the review: the lock is open while a slab is pinned (or the image resized), and rest comes just then
    std::atomic<bool> open{false}, asked{false};
    auto until = [](std::atomic<bool>& x) { for (int i = 0; !x && i < 3000; i++) std::this_thread::sleep_for(std::chrono::milliseconds(1)); };
    fake::no_host = [&](size_t n) { if (n == SLAB_B) { open = true; until(asked); } return false; };
    std::thread server([&] { until(open); e.v.read_ahead(true); asked = true; });
    j = e.v.submit({img(FULL), img(FULL), img(FULL)});       // (more than a slab)
    server.join();
    is(open && j > 0 && fake::registered == ALL, "images on their way into the queue: the weights do not go");
    is(e.finish(j), "and the images are computed");
    e.v.release(j);
    pause();
    open = false, asked = false;                             // the same with a submit that takes longer than the time itself
    std::thread late([&] { until(open); pause(); e.v.read_ahead(true); asked = true; });
    j = e.v.submit({img(FULL), img(FULL), img(FULL)});
    late.join();
    fake::no_host = [](size_t) { return false; };
    is(open && j > 0 && e.finish(j) && fake::registered == ALL, "a submit longer than that time: they go, and its images read them again");
    e.v.release(j);
}

// the pairs of a video over three cards: whole pairs a card, nothing travels, an image stays on the first card when the engine says so
static void dealt(const char* model) {
    auto pair = [&](int w, int h) { return Image{px.data(), w, h, {key++, 6}, px.data() + 3}; };
    auto pairs = [&](int n) { std::vector<Image> x; for (int i = 0; i < n; i++) x.push_back(pair(640, 360)); return x; };   // 66 rows, 1,056 patches: the next pair would begin inside a strip of 64
    size_t alone = 0;
    {
        Engine e(model, 1, {});
        const int j = e.v.submit(pairs(6));
        e.planned();
        alone = e.v.need(0).work;
        e.lend();
        is(e.finish(j), "six pairs on one card");
        e.v.release(j);
    }
    fake::peer_copies = 0;
    Engine e(model, 3, {});
    int j = e.v.submit(pairs(6));
    const bool planned = e.planned();
    const size_t a = e.v.need(0).work, b = e.v.need(1).work, c = e.v.need(2).work;
    printf("      work block: %zu KB on one card, %zu / %zu / %zu KB on three\n", alone >> 10, a >> 10, b >> 10, c >> 10);
    e.lend();
    is(planned && a && b && c && e.finish(j) && !fake::peer_copies, "six pairs on three cards: every card has work, no copy between the cards");
    is(a == b && c <= a && a < alone * 0.7, "two pairs a card, each card with room for its own keys and values only (the last one without the patches between two pairs)");
    e.v.release(j);
    for (int k = 0; k < 3; k++) free(e.v.take_work(k));
    e.avail = {(size_t)4 << 30, 0, (size_t)4 << 30};
    j = e.v.submit(pairs(7));
    const bool two = e.planned() && e.v.need(0).work && !e.v.need(1).work && e.v.need(2).work;
    e.lend();
    is(two && e.finish(j) && !fake::peer_copies, "a card without room is left out: seven pairs on the two others");
    e.v.release(j);
    for (int k = 0; k < 3; k++) free(e.v.take_work(k));
    e.avail = {(size_t)4 << 30, (size_t)4 << 30, (size_t)4 << 30};
    j = e.v.submit(pairs(1));
    const bool one = e.planned() && e.v.need(0).work && !e.v.need(1).work && !e.v.need(2).work;
    e.lend();
    is(one && e.finish(j), "one pair: one card");
    e.v.release(j);
    for (int k = 0; k < 3; k++) free(e.v.take_work(k));
    j = e.v.submit(pairs(10));                               // 3 / 3 / 4 would take as long as 4 / 4 / 4
    const long before = e.v.made();
    const bool ten = e.planned();
    const size_t w0 = e.v.need(0).work, w1 = e.v.need(1).work;
    e.lend();
    for (int i = 0; i < 5000 && e.v.made() == before; i++) { if (e.v.plan(e.avail.data())) e.lend(); e.v.advance(e.st.data()); std::this_thread::sleep_for(std::chrono::microseconds(200)); }
    is(ten && w0 < w1 + (w1 >> 1) && e.v.made() - before == 10 && e.finish(j), "ten pairs that fit: one pass, not one of nine and one of one");
    e.v.release(j);
    for (int k = 0; k < 3; k++) free(e.v.take_work(k));
    j = e.v.submit(pairs(9));
    const long at = e.v.made();
    bool nine = e.planned();
    const std::vector<size_t> tight{e.v.need(0).work, e.v.need(1).work, e.v.need(2).work};
    e.lend(), nine &= e.finish(j) && e.v.made() - at == 9;
    e.v.release(j);
    for (int k = 0; k < 3; k++) free(e.v.take_work(k));
    e.avail.assign(3, *std::max_element(tight.begin(), tight.end()));
    j = e.v.submit(pairs(20));
    const long then = e.v.made();
    e.planned(), e.lend();
    for (int i = 0; i < 5000 && e.v.made() == then; i++) { if (e.v.plan(e.avail.data())) e.lend(); e.v.advance(e.st.data()); std::this_thread::sleep_for(std::chrono::microseconds(200)); }
    is(nine && e.v.made() - then == 9 && e.finish(j), "room for three a card and twenty pairs: nine in a pass, the same number a card (four on one would hold up the others)");
    e.v.release(j);
    e.avail.assign(3, (size_t)4 << 30);
    Options o;
    o.cut_images = false;
    Engine f(model, 3, o);
    f.avail = {(size_t)4 << 30, (size_t)8 << 30, (size_t)8 << 30};
    j = f.v.submit({img(FULL), img(FULL)});
    const bool first = f.planned() && f.v.need(0).work && !f.v.need(1).work && !f.v.need(2).work;
    f.lend();
    is(first && f.finish(j) && !fake::peer_copies, "the engine wants images whole: they stay on the first card, whatever room the others have");
    f.v.release(j);
    f.avail = {0, (size_t)8 << 30, (size_t)8 << 30};
    free(f.v.take_work(0));
    j = f.v.submit({img(FULL)});
    is(!f.planned() && f.v.busy(), "and wait when that card has no room");
    f.v.release(j);
}

// a card that cannot be opened, a launch that fails
static void broken(const char* model) {
    auto pairs = [&](int n) { std::vector<Image> x; for (int i = 0; i < n; i++) x.push_back({px.data(), 640, 360, {key++, 6}, px.data() + 3}); return x; };
    {
        Engine e(model, 3, {});
        fake::no_stream = 1;                                 // (the first card that is opened)
        const int j = e.v.submit(pairs(6));
        const bool ok = e.finish(j);
        fake::no_stream = 0;
        is(ok && !e.v.failed(j), "no memory for the streams of one card of three: the others compute its pairs, no pair fails");
        e.v.release(j);
    }
    {
        Options o;
        o.cut_images = false;
        Engine e(model, 3, o);
        e.finish(e.v.submit({img(28)}));                     // (the weights are there, card 0 is open)
        e.avail = {0, (size_t)4 << 30, 0};
        free(e.v.take_work(0));
        const int j = e.v.submit(pairs(2));
        fake::no_stream = 1;
        const bool planned = e.v.plan(e.avail.data());
        const bool waits = !planned && !fake::no_stream && !e.v.failed(j) && e.v.busy();
        fake::no_stream = 0;
        e.avail.assign(3, (size_t)4 << 30);
        is(waits && e.finish(j), "the only card with room cannot be opened: the pairs wait for another one");
        e.v.release(j);
    }
    Engine e(model, 1, {});
    e.finish(e.v.submit({img(28)}));
    fake::throws = true;
    const int j = e.v.submit({img(280)});
    e.planned(), e.lend();
    e.v.advance(e.st.data(), 1);
    fake::no_wait = 1;                                       // the next layer's
    bool thrown = false;
    try { for (int i = 0; i < 100 && !thrown; i++) e.v.advance(e.st.data(), 1); } catch (const std::exception&) { thrown = true; }
    fake::no_wait = 0;
    const int k = fake::kernels;
    is(thrown && e.v.failed(j) && !e.v.busy() && !e.v.advance(e.st.data(), 1) && fake::kernels == k, "a launch fails in the middle of an image: the image has failed, nothing more is launched for it");
    e.v.release(j);
    is(e.finish(e.v.submit({img(280)})), "and the next image is computed");
    fake::throws = false;
}

static void shortage(const char* model) {
    Engine e(model, 1, {});
    auto fails = [&] { const int j = e.v.submit({img(280)}); const bool f = j > 0 && !e.finish(j) && e.v.failed(j); e.v.release(j); return f; };
    fake::no_stream = 2;
    is(fails(), "no memory for the tower's streams: its images fail, the process goes on");
    fake::no_stream = 0;
    fake::no_host = [](size_t n) { return n < 1000000 && n != 4096 * sizeof(void*); };
    is(fails(), "no pinned memory for a batch's tables: the same");
    fake::no_host = [](size_t) { return false; };
    is(e.finish(e.v.submit({img(280)})), "the next image tries again");
    std::atomic<bool> read{false};                           // the weights cannot be read, and that shows while the first slab is pinned
    const size_t before = fake::registered;
    fake::no_pin = [&] { return read = true; };
    fake::no_host = [&](size_t n) { if (n >= WEIGHTS) return true; if (n == SLAB_B) { while (!read) std::this_thread::yield(); std::this_thread::sleep_for(std::chrono::milliseconds(300)); } return false; };
    Engine x(model, 1, {});
    const int j = x.v.submit({img(280)});
    is(j > 0 && !x.finish(j) && x.v.failed(j) && x.v.submit({img(280)}) == Vision::NO_ROOM, "a tower that cannot be read: the first image's job fails, the next image gets NO_ROOM");
    fake::no_host = [](size_t) { return false; }, fake::no_pin = [] { return false; };
    is(fake::registered == before, "and nothing of it stays pinned");
    {                                                        // a system that does not pin memory that is there already (WSL2, by a report)
        fake::no_pin = [] { return true; };
        Engine z(model, 1, {});
        is(z.finish(z.v.submit({img(280)})) && fake::registered == before && fake::pinned(WEIGHTS) >= WEIGHTS, "the system refuses cudaHostRegister: the weights come in one block of cudaHostAlloc, the image is computed");
    }
    is(!fake::pinned(WEIGHTS), "and that block goes with the tower");
    {                                                        // the third block is refused: nothing further is touched, pinned or packed
        std::atomic<int> asked{0};
        fake::no_pin = [&] { return ++asked >= 3; };
        Engine z(model, 1, {});
        for (int i = 0; i < 6000 && !z.v.read_ahead(true); i++) std::this_thread::sleep_for(std::chrono::milliseconds(10));
        is(asked == 3 && fake::registered == before, "an error in the middle of the weights: the reading ends there, no further block is asked for");
        printf("      %d blocks asked for, the third one refused\n", asked.load());
        fake::no_pin = [] { return false; };
    }
    host_memory(1);                                          // (less than the weights)
    Engine y(model, 1, {});
    const int k = y.v.submit({img(280)});
    is((k == Vision::NO_ROOM || (!y.finish(k) && y.v.failed(k))) && fake::registered == before, "the host has less than the weights take: they are not read, the image fails");
    host_memory(1000);
}

static void planning(const char* model) {
    Engine e(model, 1, {});
    int j = e.v.submit({img(FULL)});
    e.planned();
    const size_t single = e.v.need(0).work;
    e.lend();
    is(e.finish(j), "an image");
    e.v.release(j);
    e.avail = {0};                                           // the block is still with the tower, nothing else is free
    j = e.v.submit({img(FULL)});
    is(e.planned() && !e.v.need(0).work && e.finish(j), "the last work block serves the next image when nothing else is free");
    e.v.release(j);
    free(e.v.take_work(0));
    e.avail = {(size_t)4 << 30};
    j = e.v.submit({img(FULL), img(FULL), img(FULL), img(FULL)});
    const bool one = e.planned();
    const size_t big = e.v.need(0).work;
    e.avail = {single};                                      // a conversation took the rest before it was lent
    const bool two = e.v.plan(e.avail.data());
    const size_t less = e.v.need(0).work;
    is(one && two && less && less <= single && single < big, "a batch that can no longer have its memory is formed again, smaller");
    is(e.finish(j), "and all its images are computed");
    e.v.release(j);
    free(e.v.take_work(0));
    e.avail = {(size_t)4 << 30};
    j = e.v.submit({img(FULL)});
    const bool planned = e.planned();
    e.avail = {0};
    is(planned && !e.v.plan(e.avail.data()) && !e.v.need(0).work && e.v.busy(), "not even one image fits: it waits");
    const int k = e.v.submit({img(FULL)});
    e.v.release(j);
    e.avail = {(size_t)4 << 30};
    is(e.finish(k), "and runs when there is room");
    e.v.release(k);
    j = e.v.submit({img(FULL)});
    e.planned();
    e.v.release(j);                                          // its client left between plan and lend
    e.avail = {0};
    free(e.v.take_work(0));
    is(!e.v.plan(e.avail.data()) && !e.v.busy(), "a planned image that nobody waits for any more is forgotten");
}

// pairs of video frames beside images: batches of one kind, rows that lie right, room for the pixels that comes back
static void video(const char* model) {
    Engine e(model, 1, {});
    is(Vision::pair_tokens(1920, 1080) == 252 && Vision::pair_tokens(320, 240) == 20 && Vision::pair_tokens(10, 10) == 1 && Vision::pair_tokens(0, 9) == 0 && Vision::pair_tokens(1920, 1080, 100) <= 100, "positions of a pair: cells of 56 pixels, at most 256");
    auto pair = [&](int w, int h) { return Image{px.data(), w, h, {key++, 6}, px.data() + 3}; };
    std::vector<Image> x;
    for (int i = 0; i < 12; i++) x.push_back(pair(1280, 720));
    x.push_back(img(560)), x.push_back(pair(640, 640)), x.push_back(img(28)), x.push_back({px.data(), 640, 640, {key++, 6}, px.data()});   // (the last frame twice)
    const int j = e.v.submit(x);
    bool right = j > 0;
    for (int i = 0; right && i < 16; i++) right = e.v.count(j, i) == (i == 12 ? 400 : i == 14 ? 1 : i > 12 ? 121 : Vision::pair_tokens(1280, 720));
    is(right, "twelve pairs, an image, a pair, an image and a pair in one job: their rows");
    int batches = 0;
    for (int i = 0; i < 9000 && !e.v.done(j); i++) { if (e.v.plan(e.avail.data())) e.lend(), batches++; e.v.advance(e.st.data()); std::this_thread::sleep_for(std::chrono::microseconds(200)); }
    printf("      %d batches\n", batches);
    is(e.v.done(j) && !e.v.failed(j) && batches >= 5, "all are computed, images and pairs never in one batch");
    const int a = e.v.row(j, 0), b = e.v.row(j, 1);
    is(b - a > Vision::pair_tokens(1280, 720), "a pair has more room than its rows while its pixels wait there");
    e.v.release(j);
}

// a prompt whose K/V has the oldest images: they need no rows (submit_cached, absent)
static void absent(const char* model) {
    Engine e(model, 1, {});
    const Image a = img(560), b = img(280), c = img(280);
    const int j = e.v.submit({b});
    const bool ok = e.finish(j);
    const long made = e.v.made();
    const int k = e.v.submit_cached({a.key, b.key, c.key}, true);
    is(ok && e.v.submit_cached({a.key, b.key}) == Vision::GONE && k > 0 && e.v.images(k) == 3 && !e.v.count(k, 0) && e.v.count(k, 1) == 100 && !e.v.count(k, 2) && e.v.row(k, 1) == e.v.row(j, 0), "a job with absent images: count 0, the others have their rows");
    is(e.v.done(k) && !e.v.failed(k) && !e.v.busy(), "it is done when the others are, the tower has nothing to do for it");
    e.v.release(j), e.v.release(k);
    const int l = e.v.submit({a});
    is(l > 0 && e.v.images(k) == -1 && e.finish(l) && e.v.made() == made + 1 && e.v.count(l, 0) == 400, "released; an absent image that comes later is computed");
    e.v.release(l);
}

static void order(const char* model) {
    Engine e(model, 1, {});
    const int j = e.v.submit({img(FULL)});
    e.planned();
    std::vector<char*> seg;
    for (int i = 0; i < 20; i++) seg.push_back((char*)malloc(SEG)), e.v.lend_seg(0, seg.back());
    fake::copies.clear();
    cudaMemsetAsync(seg[0], 0, SEG, e.st[0]);                // the last user of what is lent: still queued on the engine's stream
    const int last = fake::stream[e.st[0]][e.st[0]];
    e.lend();
    int into = 0, early = 0;
    const bool ok = e.finish(j);
    for (auto& c : fake::copies) {
        bool lent = c.dst >= e.work[0] && c.dst < e.work[0] + e.bytes[0];
        for (char* s : seg) lent |= c.dst == s;
        into += lent, early += lent && c.after[e.st[0]] < last;
    }
    printf("      %d copies into lent memory, %d of them not behind its last user\n", into, early);
    is(ok && into >= SEGS && !early, "copies into lent memory wait for its last user on the engine's stream");
    e.v.release(j);
    for (void* s : e.v.take_segs(0, SEGS)) free(s);
}

static void links(const char* model) {
    for (int way = 0; way < 3; way++) {                      // the engine's decision; the switch in the environment; neither
        Options o;
        if (way == 0) no_peer(o);
        if (way == 1) setenv("QE_P2P", "0", 1);
        fake::peer_on = 0, fake::peer_copies = 0;
        Engine e(model, 3, o);
        const int j = e.v.submit({img(FULL)});
        const bool ok = e.finish(j) && e.v.need(1).work == 0;
        e.v.release(j);
        unsetenv("QE_P2P");
        if (way < 2) is(ok && !fake::peer_on && !fake::peer_copies, way ? "QE_P2P=0: the same" : "the engine uses no peer access: it is not switched on, no copy between cards");
        else is(ok && fake::peer_on && fake::peer_copies, "otherwise the cards copy directly");
    }
}

// two threads submit new images, every third one the same as the other thread's, while the cache takes slabs
static void race(const char* model) {
    static std::atomic<bool> over{false};
    fake::no_pin = [] { while (!over) std::this_thread::sleep_for(std::chrono::milliseconds(1)); return true; };   // (the weights never come)
    fake::no_host = [](size_t n) { return n >= WEIGHTS; };
    Vision v(model, {0});
    int job[2][12];
    auto client = [&](int who) { for (int i = 0; i < 12; i++) job[who][i] = v.submit({{px.data(), FULL, FULL, {(i % 3 ? who * 1000 : 0) + 100 + (uint64_t)i, 6}}}); };
    std::thread a(client, 0), b(client, 1);
    a.join(), b.join();
    over = true;
    bool ok = true;
    for (int i = 0; i < 12; i++) ok = ok && job[0][i] > 0 && job[1][i] > 0 && (v.row(job[0][i], 0) == v.row(job[1][i], 0)) == (i % 3 == 0);
    is(ok, "two threads submit at once: an image both bring has one place, the others have their own");
}

int main(int ac, char** av) {
    if (ac < 3) return 2;
    const std::string only = av[2];
    gb_file = std::string(getenv("TMPDIR") ? getenv("TMPDIR") : "/tmp") + "/glimmer_vision_host." + std::to_string(getpid());
    setenv("QE_MEMAVAIL_GB", ("@" + gb_file).c_str(), 1);
    host_memory(1000);
    if (only == "race") race(av[1]);
    if (only == "rest") rest(av[1]);
    for (auto& [name, f] : std::vector<std::pair<std::string, void (*)(const char*)>>{{"memory", cache_memory}, {"lock", lock}, {"planning", planning}, {"video", video}, {"absent", absent}, {"order", order}, {"links", links}, {"dealt", dealt}, {"broken", broken}, {"ahead", ahead}, {"shortage", shortage}})
        if (only == "all" || only == name) f(av[1]);
    printf("%d failed\n", bad);
    fflush(stdout);
    remove(gb_file.c_str());
    _Exit(bad != 0);
}
