// Impl::lane_act (src/models/mistral5/step_lane.cuh, as it is) against a stand-in of the card: the host's request for the card's activations while a layer's sum of the ten waits.
// The fault it is for (12-23, one text of four that changed from run to run on the server): one word says "answered" for all layers, and a request's number is the step's tag and a count
// from 1 in its layer, so two layers of one step ask with the SAME number: the second layer's wait ended at once on the first one's answer and took its values. The cure is the host's
// clearing of that word in front of every request.
// Here a thread plays the waiting sum of each layer, as kernels/moe.cuh does: it reads the layer's request words, writes its values (every layer another function of the input, so a
// value says whose it is), then the word; it answers LATE, so a wait that ends on an old word always reads old values. Cases: two and more layers of a step ask with the same number;
// several requests in one layer; requests of 1 to 3,000 values; many steps.
// Control (the fix's "fails before"): the same run with the clearing undone by the stand-in's copy (--old): the test must then find values of another layer.
//   g++ -std=c++20 -O2 -pthread -Isrc/models/mistral5 tests/mistral5_lane_act_unit.cpp -o lane_act && ./lane_act        exit 0: all right and the control found
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <immintrin.h>
#include <random>
#include <stdexcept>
#include <thread>
#include <vector>

typedef int* cudaStream_t;
enum { cudaMemcpyHostToDevice };
static std::atomic<bool> g_old{false};
static volatile unsigned* g_done = nullptr;
static unsigned g_before = 0;                             // the word's value before the host's last clear
static const float* g_tin = nullptr;
// the driver's copy out of pageable memory: the bytes are taken at the call. --old: the first copy of a request (the values) puts the word "answered" back to what it was, as if the host had
// not cleared it
static int cudaMemcpyAsync(void* d, const void* s, size_t n, int, cudaStream_t) {
    if (g_old && d == (void*)g_tin) *g_done = g_before;
    memcpy(d, s, n);
    std::atomic_thread_fence(std::memory_order_seq_cst);
    return 0;
}
#define CU(x) do { if (x) throw std::runtime_error("cuda"); } while (0)
#define MCHECK(c, ...) do { if (!(c)) { char b_[512]; snprintf(b_, sizeof b_, __VA_ARGS__); throw std::runtime_error(b_); } } while (0)
static double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
#define M5_XTAB_ON 1
namespace m5 {
constexpr int XW = 12, XTN = 16384;
struct Engine { struct Impl; };
struct Engine::Impl {                                     // what lane_act takes from the engine
    unsigned* xw = nullptr;
    float *xtin = nullptr, *xtout = nullptr; unsigned xtreq = 0, xttag = 0; int xtlayer = -1;
    void lane_act(int layer, unsigned tag, const float* s, float* a, int n, cudaStream_t st);
};
#include "step_lane.cuh"
}  // namespace m5
using namespace m5;

static float answer(int layer, float v) { return v * (float)(layer + 2) + (float)layer; }   // every layer another function: a value says whose it is

// steps x layers; returns the values that were not the asking layer's own
static long run(int steps, int layers, bool old, long* asked) {
    Engine::Impl e;
    std::vector<unsigned> xw((size_t)layers * XW, 0u);
    std::vector<float> tin(XTN, 0.f), tout(XTN + 1, 0.f);
    e.xw = xw.data(), e.xtin = tin.data(), e.xtout = tout.data();
    g_done = (volatile unsigned*)(tout.data() + XTN), g_tin = tin.data(), g_old = old, g_before = 0;
    std::atomic<bool> stop{false};
    std::thread card([&] {                                // the sum of the ten of each layer in turn, as LatAr waits (kernels/moe.cuh)
        for (unsigned tag = 1; !stop; tag++)
            for (int l = 0; l < layers && !stop; l++) {
                volatile unsigned* w = xw.data() + (size_t)l * XW;
                while ((int)(w[9] - tag) < 0 && !stop) _mm_pause();   // the router's word: this layer has a lane use in this step (the test's host writes it and may be a step ahead where nothing is asked)
                unsigned served = 0;
                while ((int)(w[6] - tag) < 0 && !stop) {     // until the second ready word
                    const unsigned rq = w[10];
                    if (rq >> 8 == (tag & 0xffffffu) && (rq & 255u) != served) {
                        const int n = std::min((int)w[11], (int)XTN);
                        std::this_thread::sleep_for(std::chrono::microseconds(150));   // late: a wait that ends on an old word reads old values
                        for (int i = 0; i < n; i++) tout[i] = answer(l, tin[i]);
                        std::atomic_thread_fence(std::memory_order_seq_cst);
                        *g_done = rq, served = rq & 255u;
                    }
                }
            }
    });
    std::mt19937 g(7);
    long wrong = 0, n_asked = 0;
    std::vector<float> s(3000), a(3000);
    struct Join { std::atomic<bool>& stop; std::thread& t; ~Join() { stop = true; if (t.joinable()) t.join(); } } join{stop, card};   // (also when lane_act throws)
    for (unsigned tag = 1; tag <= (unsigned)steps; tag++)
        for (int l = 0; l < layers; l++) {
            volatile unsigned* w = xw.data() + (size_t)l * XW;
            w[9] = tag;
            const int reqs = (tag + l) % 5 == 0 ? 0 : 1 + (int)(g() % 3);   // some layers ask nothing, most once, some two or three times
            for (int q = 0; q < reqs; q++) {
                const int n = 1 + (int)(g() % (q == 0 && g() % 7 == 0 ? 3000 : 40));
                for (int i = 0; i < n; i++) s[i] = (float)(g() % 100000) * 1e-3f;
                g_before = *g_done;
                e.lane_act(l, tag, s.data(), a.data(), n, nullptr);
                for (int i = 0; i < n; i++) wrong += a[i] != answer(l, s[i]);
                n_asked += n;
            }
            w[6] = tag;                                    // the second ready word: the layer's sum goes on
        }
    if (asked) *asked = n_asked;
    return wrong;
}

int main(int argc, char** argv) {
    const bool only_old = argc > 1 && !strcmp(argv[1], "--old");
    int bad = 0;
    try {
        if (!only_old) {
            long asked = 0;
            const long w = run(400, 6, false, &asked);
            printf("  %d steps of %d layers, %ld values asked: %ld were another layer's or stale    %s\n", 400, 6, asked, w, w ? "FAILED" : "ok");
            bad += w != 0;
            const long w1 = run(200, 1, false, &asked);    // one layer, several requests in it
            printf("  %d steps of one layer, %ld values asked: %ld wrong                           %s\n", 200, asked, w1, w1 ? "FAILED" : "ok");
            bad += w1 != 0;
        }
        long asked = 0;
        const long w2 = run(400, 6, true, &asked);         // the control: without the host's clearing
        printf("  control, the word not cleared in front of a request: %ld of %ld values of another layer or stale: %s\n", w2, asked, w2 ? "found" : "NOT FOUND");
        bad += w2 == 0;
    } catch (const std::exception& x) {
        printf("  FAILED: %s\n", x.what());
        bad++;
    }
    printf("lane_act: %s\n", bad ? "FAILED" : "ok: the layers' answers are never mixed, and the control is found");
    return bad != 0;
}
