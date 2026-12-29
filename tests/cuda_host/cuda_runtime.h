// A CUDA kernel on the CPU: stands in for <cuda_runtime.h>, <cuda_fp16.h>, <cuda_bf16.h> in tests that compile a kernel's own source with g++ (-Itests/cuda_host).
// Every thread of a block is a fiber, a block is an OS thread. A warp's 32 lanes meet at every warp operation (shuffle, vote, tensor operation, barrier object);
// between two of them the warps of a block advance in random order. So a run shows what the source computes, and besides, of every access to shared memory:
//   races      accesses of two warps to the same bytes, one of them a write, with no barrier between them (vector clocks, so it does not depend on the order of this run)
//   conflicts  cycles of an instruction of a warp beyond those its bytes need: 32 banks of 4 bytes, one row of each a cycle
// The accesses are seen through the calls that g++ puts in front of every load and store (-fsanitize=kernel-address with calls; ours, no runtime library):
//   FLAGS="-std=c++20 -O1 -g -w -no-pie -mf16c -mfma -ffp-contract=off -Itests/cuda_host -fsanitize=kernel-address --param asan-instrumentation-with-call-threshold=0
//          --param asan-stack=0 --param asan-globals=0"
// What it is not: 2^x is rounded correctly here, approximated on a card, so values are compared between two ways to compute them, never with a card's. A warp's accesses
// take effect in the order of the source, those of the lanes together: cards behave like this, but CUDA does not promise it. No time is measured.
// Small pieces of PTX that a kernel's headers define for a card (`#ifndef GL_ON_HOST`) are at the end of this file.
#pragma once
#define GL_ON_HOST 1
#include <immintrin.h>
#include <unistd.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <vector>

#define __global__
#define __device__
#define __host__
#define __forceinline__ inline
#define __launch_bounds__(...)
#define __grid_constant__
#define __shared__ thread_local
#define __align__(n) __attribute__((aligned(n)))
#define __restrict__ __restrict
#define ONHOST_RAW __attribute__((no_sanitize("kernel-address"), noinline))

// vectors of a card: loaded and stored as a whole
#define ONHOST_VEC2(V, T) struct alignas(8) V { T x, y; V() = default; V(T a, T b) : x(a), y(b) {} V(const V& o) { *this = o; } \
    V& operator=(const V& o) { uint64_t v; memcpy(&v, &o, 8), memcpy(this, &v, 8); return *this; } }
#define ONHOST_VEC4(V, T) struct alignas(16) V { T x, y, z, w; V() = default; V(T a, T b, T c, T d) : x(a), y(b), z(c), w(d) {} V(const V& o) { *this = o; } \
    V& operator=(const V& o) { _mm_store_si128((__m128i*)this, _mm_load_si128((const __m128i*)&o)); return *this; } }
ONHOST_VEC2(uint2, uint32_t); ONHOST_VEC2(int2, int); ONHOST_VEC2(float2, float);
ONHOST_VEC4(uint4, uint32_t); ONHOST_VEC4(float4, float);
inline uint2 make_uint2(uint32_t a, uint32_t b) { return {a, b}; }
inline uint4 make_uint4(uint32_t a, uint32_t b, uint32_t c, uint32_t d) { return {a, b, c, d}; }
inline int2 make_int2(int a, int b) { return {a, b}; }
inline float2 make_float2(float a, float b) { return {a, b}; }
inline float4 make_float4(float a, float b, float c, float d) { return {a, b, c, d}; }

namespace onhost {
constexpr int SMEM = 102400, GRAIN = 1;                       // bytes of shared memory; of a cell of the race check (kernels store single bytes, two warps side by side)
struct Dim { int x; };
using Copies = std::vector<std::pair<unsigned, const char*>>;
struct Fiber { void* sp = nullptr; char* stack = nullptr; int tid = 0; bool done = false; Copies copies; std::vector<Copies> groups; };   // copies asked for: not committed yet; by commit group
struct Clocks { std::vector<uint32_t> c; void join(const Clocks& o) { if (c.size() < o.c.size()) c.resize(o.c.size()); for (size_t i = 0; i < o.c.size(); i++) c[i] = std::max(c[i], o.c[i]); } };
struct Bar { int count = 0, left = 0; unsigned phase = 0; Clocks now, last; };   // mbarrier: a phase ends with its last arrival
struct Warp {
    int n = 0; unsigned gen = 0;                              // lanes at the present warp operation
    int in_sync = 0;                                          // lanes at the block's barrier
    std::function<bool()> ready;                              // set: the warp waits for this; it need not be asked before
    struct Box { alignas(16) uint32_t in[32][12], out[32][4]; } box[2];
    Clocks t;
    std::map<std::pair<const void*, int>, std::vector<uint32_t>> acc;   // accesses since the last warp operation: (code, how often a lane has been there) -> bytes {address | size << 20}
    std::map<const void*, int> times[32];
};
struct Cost { long n = 0, cycles = 0, least = 0; int worst = 0, worst_least = 0; bool write = false; };
struct Report {                                              // of all blocks of a launch, and of all launches that are given the same one
    std::mutex m;
    std::map<const void*, Cost> cost;
    std::map<std::pair<const void*, const void*>, long> races;
    std::string fault;
};
struct Cell { const void* pc = nullptr; int warp = -1; uint32_t clock = 0; uint32_t* read = nullptr; const void* read_pc = nullptr; };   // last write; clocks of the reads since
struct Block {
    int threads, warps, index;
    std::vector<Fiber> f;
    std::vector<Warp> w;
    std::map<unsigned, Bar> bars;
    std::vector<Cell> cell;
    std::vector<uint32_t> reads;
    int at_sync = 0; unsigned sync_gen = 0;
    long steps = 0;                                           // anything that let somebody go on
    void* home = nullptr;
    Report* rep;
    bool watch;
    std::mt19937 rnd;
};
struct Grid { std::atomic<int> n{0}; std::atomic<unsigned> gen{0}; std::atomic<bool> fault{false}; int blocks = 0; };
inline thread_local Block* B = nullptr;
inline thread_local Fiber* me = nullptr;
inline thread_local Grid* G = nullptr;
}  // namespace onhost
inline thread_local onhost::Dim threadIdx, blockIdx, blockDim, gridDim;
namespace gl { alignas(128) inline thread_local char sm[onhost::SMEM]; }   // `extern __shared__ char sm[]` of the kernels
extern "C" inline __attribute__((used)) void onhost_no_init() asm("_ZTHN2gl2smE");   // g++ calls this in front of an `extern thread_local`: nothing to do
extern "C" inline void onhost_no_init() {}

extern "C" void onhost_switch(void** from, void* to);
asm(R"(
.text
.globl onhost_switch
.type onhost_switch, @function
onhost_switch:
    pushq %rbp; pushq %rbx; pushq %r12; pushq %r13; pushq %r14; pushq %r15
    movq %rsp, (%rdi)
    movq %rsi, %rsp
    popq %r15; popq %r14; popq %r13; popq %r12; popq %rbx; popq %rbp
    ret
.size onhost_switch, .-onhost_switch
)");

namespace onhost {
ONHOST_RAW inline void give_up(const std::string& why) {      // the launch ends with a fault
    { std::lock_guard<std::mutex> l(B->rep->m); if (B->rep->fault.empty()) B->rep->fault = why; }
    G->fault = true;
}
ONHOST_RAW inline void home() { onhost_switch(&me->sp, B->home); }   // to the block's scheduler; back when it is this fiber's turn

// ---- accesses to shared memory
ONHOST_RAW inline void seen(const void* p, size_t size, bool write, const void* pc) {
    const size_t a = (const char*)p - gl::sm;
    if (a >= (size_t)SMEM || !B || !me || !B->watch) return;
    const int lane = me->tid & 31;
    Warp& w = B->w[me->tid >> 5];
    std::vector<uint32_t>& v = w.acc[{(const char*)pc + (write ? 1ull << 63 : 0), w.times[lane][pc]++}];
    v.push_back((uint32_t)(a | size << 20));
}
ONHOST_RAW inline void settle(int iw) {                      // the accesses of a warp since its last operation: banks and races
    Warp& w = B->w[iw];
    if (w.acc.empty()) return;
    for (auto& [key, v] : w.acc) {
        const bool write = (uint64_t)key.first >> 63;
        const void* pc = (const void*)((uint64_t)key.first & ~(1ull << 63));
        std::vector<int> words;
        for (uint32_t x : v) for (uint32_t b = (x & 0xfffff) / 4; b <= ((x & 0xfffff) + (x >> 20) - 1) / 4; b++) words.push_back(b);
        std::sort(words.begin(), words.end()), words.erase(std::unique(words.begin(), words.end()), words.end());
        int bank[32] = {}, most = 0;
        for (int b : words) most = std::max(most, ++bank[b & 31]);
        const int least = ((int)words.size() + 31) / 32;
        {
            std::lock_guard<std::mutex> l(B->rep->m);
            Cost& c = B->rep->cost[pc];
            c.n++, c.cycles += most, c.least += least, c.write = write;
            if (most - least > c.worst - c.worst_least) c.worst = most, c.worst_least = least;
            if (c.n == 1) c.worst = most, c.worst_least = least;
        }
        auto race = [&](const void* other) { std::lock_guard<std::mutex> l(B->rep->m); B->rep->races[{pc, other}]++; };
        for (uint32_t x : v) for (uint32_t g = (x & 0xfffff) / GRAIN; g <= ((x & 0xfffff) + (x >> 20) - 1) / GRAIN; g++) {
            Cell& c = B->cell[g];
            uint32_t* r = &B->reads[(size_t)g * B->warps];
            if (c.warp >= 0 && c.warp != iw && c.clock > w.t.c[c.warp]) race(c.pc);
            if (!write) { r[iw] = w.t.c[iw], c.read_pc = pc; continue; }
            for (int u = 0; u < B->warps; u++) if (u != iw && r[u] > w.t.c[u]) race(c.read_pc);
            c.pc = pc, c.warp = iw, c.clock = w.t.c[iw];
        }
    }
    w.acc.clear();
    for (auto& t : w.times) t.clear();
}

// ---- operations of a warp: all lanes bring `in`, the last one works, each takes `out`
template <class F> ONHOST_RAW void meet(const uint32_t* in, int nin, uint32_t* out, int nout, const F& work) {
    const int iw = me->tid >> 5, lane = me->tid & 31;
    Warp& w = B->w[iw];
    const unsigned gen = w.gen;
    Warp::Box& b = w.box[gen & 1];
    for (int i = 0; i < nin; i++) b.in[lane][i] = in[i];
    if (++w.n == 32) { settle(iw), work(b), w.n = 0, w.gen++, B->steps++; }
    else while (w.gen == gen) home();
    for (int i = 0; i < nout; i++) out[i] = b.out[lane][i];
}
ONHOST_RAW inline void sync_block() {
    Block& b = *B;
    const unsigned gen = b.sync_gen;
    b.w[me->tid >> 5].in_sync++;
    if (++b.at_sync == b.threads) {
        Clocks all;
        for (int i = 0; i < b.warps; i++) settle(i), all.join(b.w[i].t);
        for (int i = 0; i < b.warps; i++) b.w[i].t = all, b.w[i].t.c[i]++, b.w[i].in_sync = 0;
        b.at_sync = 0, b.sync_gen++, b.steps++;
    } else while (b.sync_gen == gen) home();
}
ONHOST_RAW inline void grid_sync() {                         // all blocks of the launch
    sync_block();
    if (me->tid == 0) {
        const unsigned gen = G->gen;
        if (++G->n == G->blocks) G->n = 0, G->gen++;
        else for (int i = 0; G->gen == gen && !G->fault; i++) if (i > 200) std::this_thread::sleep_for(std::chrono::microseconds(20));
        B->steps++;
    }
    sync_block();
}

// ---- barrier objects
ONHOST_RAW inline void bar_init(unsigned at, int count) { B->bars[at] = Bar{count, count}; B->steps++; }
ONHOST_RAW inline void arrive(unsigned at, int n, int iw) {
    Bar& b = B->bars.at(at);
    Warp& w = B->w[iw];
    b.now.join(w.t), w.t.c[iw]++;
    for (; n > 0; n--) if (!--b.left) b.left = b.count, b.phase++, b.last = b.now, b.now = {};
    B->steps++;
}
ONHOST_RAW inline bool arrived(unsigned at, unsigned parity, int iw) {
    Bar& b = B->bars.at(at);
    if ((b.phase & 1u) == parity) return false;
    B->w[iw].t.join(b.last);
    return true;
}

// ---- a launch
ONHOST_RAW inline void run_block(Grid& g, Report& rep, int index, int grid, int threads, const std::function<void()>& kernel, bool watch, unsigned seed) {
    Block b;
    b.threads = threads, b.warps = threads / 32, b.index = index, b.rep = &rep, b.watch = watch, b.rnd.seed(seed * 1009 + index);
    b.f.resize(threads), b.w.resize(b.warps);
    if (watch) b.cell.resize(SMEM / GRAIN), b.reads.assign((size_t)SMEM / GRAIN * b.warps, 0);
    for (int i = 0; i < b.warps; i++) b.w[i].t.c.assign(b.warps, 0), b.w[i].t.c[i] = 1;
    B = &b, G = &g;
    blockIdx.x = index, blockDim.x = threads, gridDim.x = grid;
    for (size_t i = 0; i < (size_t)SMEM; i++) gl::sm[i] = (char)b.rnd();   // what a block finds in its shared memory
    constexpr size_t STACK = 96 * 1024;
    static std::map<int, std::pair<std::unique_ptr<char[]>, size_t>> kept;   // by block, for the next launch too. Not filled: a page that no thread touches takes no memory
    static std::mutex m;
    char* stacks;
    { std::lock_guard<std::mutex> l(m); auto& k = kept[index]; if (k.second < STACK * threads) k.first.reset(), k.first.reset(new char[STACK * threads]), k.second = STACK * threads; stacks = k.first.get(); }
    static thread_local const std::function<void()>* body;
    body = &kernel;
    int left = threads;
    static thread_local int* rest;
    rest = &left;
    void (*start)() = +[]() __attribute__((no_sanitize("kernel-address"))) { (*body)(); me->done = true, --*rest, B->steps++; for (;;) home(); };
    for (int i = 0; i < threads; i++) {
        Fiber& f = b.f[i];
        f.tid = i, f.stack = stacks + STACK * i;
        void** sp = (void**)(((uintptr_t)f.stack + STACK - 64) & ~(uintptr_t)15);
        *--sp = nullptr, *--sp = (void*)start;                // as behind a call
        for (int k = 0; k < 6; k++) *--sp = nullptr;
        f.sp = sp;
    }
    // a warp at random goes on until each of its lanes waits: for the others of the warp, or for more
    long quiet = 0;
    const int slow = b.rnd() % 3 ? -1 : b.rnd() % b.warps;   // in some blocks one warp hardly gets on
    while (left && !g.fault) {
        const int iw = b.rnd() % b.warps;
        Warp& w = b.w[iw];
        if ((iw == slow && b.rnd() % 32) || w.in_sync == 32 || (w.ready && !w.ready())) { if (++quiet > 4000l * b.warps) { give_up("block " + std::to_string(index) + ": nobody can go on, " + std::to_string(left) + " threads left"); break; } continue; }
        w.ready = nullptr;
        const long s = b.steps;
        for (int l = 0; l < 32; l++) {
            Fiber& f = b.f[iw * 32 + l];
            if (f.done) continue;
            me = &f, threadIdx.x = f.tid;
            onhost_switch(&b.home, f.sp);
        }
        quiet = b.steps == s ? quiet + 1 : 0;
        if (quiet > 4000l * b.warps) { give_up("block " + std::to_string(index) + ": nobody can go on, " + std::to_string(left) + " threads left"); break; }
    }
    for (int i = 0; i < b.warps; i++) settle(i);
    if (g.fault) g.gen++;                                     // the others may be waiting
    B = nullptr, me = nullptr;
}
// kernel(): the call of the kernel function. threads: a multiple of 32; one OS thread per block
inline bool launch(int grid, int threads, const std::function<void()>& kernel, Report& rep, bool watch = false, unsigned seed = 1) {
    Grid g;
    g.blocks = grid;
    std::vector<std::thread> t;
    for (int i = 0; i < grid; i++) t.emplace_back([&, i] { run_block(g, rep, i, grid, threads, kernel, watch, seed); });
    for (auto& x : t) x.join();
    return !g.fault;
}
inline std::string where(const void* pc) {                   // file:line of the kernel's code
    char exe[512] = {}, cmd[1024], line[512], last[512] = "?";
    if (readlink("/proc/self/exe", exe, sizeof exe - 1) <= 0) return "?";
    snprintf(cmd, sizeof cmd, "addr2line -i -e %s %p", exe, (const char*)pc - 1);
    if (FILE* p = popen(cmd, "r")) { std::string r; while (fgets(line, sizeof line, p)) { const char* s = strrchr(line, '/'); std::string x = s ? s + 1 : line; while (!x.empty() && (x.back() == '\n' || x.back() == ')')) x.pop_back(); if (x.find("cuda_runtime.h") == std::string::npos && r.empty()) r = x; } pclose(p); if (!r.empty()) return r; }
    return last;
}
}  // namespace onhost

// what g++ calls in front of every load and store. The functions have names of ours and the compiler's symbols (asm): g++ 15 has them built in, with other types of parameters
#define ONHOST_CALLED(NAME, SYMBOL, ARGS) \
    extern "C" ONHOST_RAW inline __attribute__((used)) void NAME ARGS asm(SYMBOL); \
    extern "C" ONHOST_RAW inline __attribute__((used)) void NAME ARGS
#define ONHOST_CALLS(N) \
    ONHOST_CALLED(onhost_load##N, "__asan_load" #N "_noabort", (uintptr_t a)) { onhost::seen((const void*)a, N, false, __builtin_return_address(0)); } \
    ONHOST_CALLED(onhost_store##N, "__asan_store" #N "_noabort", (uintptr_t a)) { onhost::seen((const void*)a, N, true, __builtin_return_address(0)); }
ONHOST_CALLS(1) ONHOST_CALLS(2) ONHOST_CALLS(4) ONHOST_CALLS(8) ONHOST_CALLS(16)
ONHOST_CALLED(onhost_loadN, "__asan_loadN_noabort", (uintptr_t a, size_t n)) { onhost::seen((const void*)a, n, false, __builtin_return_address(0)); }
ONHOST_CALLED(onhost_storeN, "__asan_storeN_noabort", (uintptr_t a, size_t n)) { onhost::seen((const void*)a, n, true, __builtin_return_address(0)); }
extern "C" ONHOST_RAW inline __attribute__((used)) void __asan_handle_no_return() {}
extern "C" ONHOST_RAW inline __attribute__((used)) void __asan_before_dynamic_init(const void*) {}   // around the constructors of a test's globals
extern "C" ONHOST_RAW inline __attribute__((used)) void __asan_after_dynamic_init() {}

// ---- CUDA's functions
template <class T> ONHOST_RAW T __shfl_xor_sync(unsigned, T v, unsigned by, int = 32) {
    static_assert(sizeof(T) == 4);
    uint32_t x, y; memcpy(&x, &v, 4);
    onhost::meet(&x, 1, &y, 1, [&](auto& b) { for (int i = 0; i < 32; i++) b.out[i][0] = b.in[i ^ (by & 31)][0]; });
    T r; memcpy(&r, &y, 4); return r;
}
inline int __any_sync(unsigned, int p) { uint32_t x = p != 0, y; onhost::meet(&x, 1, &y, 1, [](auto& b) { uint32_t a = 0; for (int i = 0; i < 32; i++) a |= b.in[i][0]; for (int i = 0; i < 32; i++) b.out[i][0] = a; }); return y; }
inline void __syncthreads() { onhost::sync_block(); }
inline void __syncwarp() { onhost::meet(nullptr, 0, nullptr, 0, [](auto&) {}); }
inline void __threadfence() {}
inline long long clock64() { return 0; }
inline void __trap() { onhost::give_up("trap"); for (;;) onhost::home(); }
inline size_t __cvta_generic_to_shared(const void* p) { return (const char*)p - gl::sm; }
template <class T> T __ldcg(const T* p) { return *p; }
inline int atomicMax(int* p, int v) { int o = __atomic_load_n(p, __ATOMIC_RELAXED); while (o < v && !__atomic_compare_exchange_n(p, &o, v, true, __ATOMIC_RELAXED, __ATOMIC_RELAXED)); return o; }
inline uint32_t __float_as_uint(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
inline int __float_as_int(float f) { int u; memcpy(&u, &f, 4); return u; }
inline float __uint_as_float(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
inline float atomicAdd(float* p, float v) {
    uint32_t *q = reinterpret_cast<uint32_t*>(p), o = __atomic_load_n(q, __ATOMIC_RELAXED);
    while (!__atomic_compare_exchange_n(q, &o, __float_as_uint(__uint_as_float(o) + v), true, __ATOMIC_RELAXED, __ATOMIC_RELAXED));
    return __uint_as_float(o);
}
inline float __int_as_float(int u) { float f; memcpy(&f, &u, 4); return f; }
inline int __float2int_rn(float x) { return (int)std::nearbyintf(x); }
inline float __fdividef(float a, float b) { return a / b; }
inline float __fdiv_rn(float a, float b) { return a / b; }
inline float __expf(float x) { return expf(x); }
inline float rsqrtf(float x) { return 1.f / sqrtf(x); }
inline uint32_t __byte_perm(uint32_t a, uint32_t b, uint32_t s) { const uint64_t v = (uint64_t)b << 32 | a; uint32_t r = 0; for (int i = 0; i < 4; i++) r |= (uint32_t)(v >> 8 * (s >> 4 * i & 7) & 255) << 8 * i; return r; }
using std::max; using std::min;
inline int max(int a, unsigned b) { return std::max(a, (int)b); }
inline int min(int a, unsigned b) { return std::min(a, (int)b); }

struct __half { uint16_t x; };
struct __half2 { __half x, y; };
struct __nv_bfloat16 { uint16_t x; };
struct __nv_bfloat162 { __nv_bfloat16 x, y; };
inline float __half2float(__half h) { return _cvtsh_ss(h.x); }
inline __half __float2half_rn(float f) { return {_cvtss_sh(f, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC)}; }
inline __half __float2half_rd(float f) { return {_cvtss_sh(f, _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC)}; }
inline __half __low2half(__half2 v) { return v.x; }
inline __half __high2half(__half2 v) { return v.y; }
inline __half2 __halves2half2(__half a, __half b) { return {a, b}; }
inline __half2 __floats2half2_rn(float a, float b) { return {__float2half_rn(a), __float2half_rn(b)}; }
inline __half2 __float2half2_rn(float a) { return __floats2half2_rn(a, a); }
inline float2 __half22float2(__half2 v) { return {__half2float(v.x), __half2float(v.y)}; }
inline __half2 __hmul2(__half2 a, __half2 b) { return __floats2half2_rn(__half2float(a.x) * __half2float(b.x), __half2float(a.y) * __half2float(b.y)); }
inline __half2 __hadd2(__half2 a, __half2 b) { return __floats2half2_rn(__half2float(a.x) + __half2float(b.x), __half2float(a.y) + __half2float(b.y)); }
inline __half2 __hfma2(__half2 a, __half2 b, __half2 c) { return __floats2half2_rn(fmaf(__half2float(a.x), __half2float(b.x), __half2float(c.x)), fmaf(__half2float(a.y), __half2float(b.y), __half2float(c.y))); }
inline __half2 __hmax2(__half2 a, __half2 b) { return __floats2half2_rn(fmaxf(__half2float(a.x), __half2float(b.x)), fmaxf(__half2float(a.y), __half2float(b.y))); }
inline float2 __bfloat1622float2(__nv_bfloat162 v) { return {__uint_as_float((uint32_t)v.x.x << 16), __uint_as_float((uint32_t)v.y.x << 16)}; }
inline __nv_bfloat16 __float2bfloat16_rn(float f) { const uint32_t u = __float_as_uint(f); if (f != f) return {0x7fff}; const uint32_t r = u & 0xffff, h = u >> 16; return {(uint16_t)(h + (r > 0x8000 || (r == 0x8000 && (h & 1))))}; }
inline __nv_bfloat162 __floats2bfloat162_rn(float a, float b) { return {__float2bfloat16_rn(a), __float2bfloat16_rn(b)}; }

// ---- the kernels' PTX (kernels/format.cuh, exchange_link.cuh, attention.cuh)
namespace gl {
inline uint4 ld_stream(const uint4* p) { return *p; }
// m16n8k32: rows of a [16][32 bytes], columns of b [8][32 bytes]; lane 4 g + t holds rows g, g + 8 and the bytes 4 t .. of both halves
template <class A> ONHOST_RAW void mma_host(uint32_t (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1, const uint32_t (&m)[4]) {
    const uint32_t in[10] = {a[0], a[1], a[2], a[3], b0, b1, m[0], m[1], m[2], m[3]};
    onhost::meet(in, 10, c, 4, [](auto& x) {
        A ra[16][32]; int8_t cb[8][32];
        for (int l = 0; l < 32; l++) for (int e = 0; e < 4; e++) {
            const int g = l >> 2, k = (l & 3) * 4 + e, s = 8 * e;
            ra[g][k] = (A)(x.in[l][0] >> s), ra[g + 8][k] = (A)(x.in[l][1] >> s), ra[g][k + 16] = (A)(x.in[l][2] >> s), ra[g + 8][k + 16] = (A)(x.in[l][3] >> s);
            cb[g][k] = (int8_t)(x.in[l][4] >> s), cb[g][k + 16] = (int8_t)(x.in[l][5] >> s);
        }
        for (int l = 0; l < 32; l++) for (int i = 0; i < 4; i++) {
            const int row = (l >> 2) + 8 * (i >> 1), col = (l & 3) * 2 + (i & 1);
            int z = 0;
            for (int k = 0; k < 32; k++) z += (int)ra[row][k] * cb[col][k];
            x.out[l][i] = x.in[l][6 + i] + (uint32_t)z;
        }
    });
}
inline void mma0(uint32_t (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1, const uint4& m) { mma_host<int8_t>(c, a, b0, b1, {m.x, m.y, m.z, m.w}); }
inline void mma(uint32_t (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) { mma_host<int8_t>(c, a, b0, b1, {c[0], c[1], c[2], c[3]}); }
inline void mma_u8_0(uint32_t (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1, const uint4& m) { mma_host<uint8_t>(c, a, b0, b1, {m.x, m.y, m.z, m.w}); }
inline void mma_u8(uint32_t (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) { mma_host<uint8_t>(c, a, b0, b1, {c[0], c[1], c[2], c[3]}); }
// m16n8k16, fp16 x fp16 -> fp32: rows of a [16][16], columns of b [8][16]; lane 4 g + t holds rows g, g + 8 and the values 2 t, 2 t + 1 of both halves. The order of a card's sum is not
// documented: here ascending, in fp64, rounded once
ONHOST_RAW inline void mma_h(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    uint32_t in[10] = {a[0], a[1], a[2], a[3], b0, b1}, out[4];
    memcpy(in + 6, c, 16);
    onhost::meet(in, 10, out, 4, [](auto& x) {
        static thread_local float ra[16][16], cb[8][16];
        for (int l = 0; l < 32; l++) for (int e = 0; e < 2; e++) {
            const int g = l >> 2, k = (l & 3) * 2 + e, s = 16 * e;
            for (int h = 0; h < 2; h++) for (int r = 0; r < 2; r++) ra[g + 8 * r][k + 8 * h] = __half2float({(uint16_t)(x.in[l][2 * h + r] >> s)});
            for (int h = 0; h < 2; h++) cb[g][k + 8 * h] = __half2float({(uint16_t)(x.in[l][4 + h] >> s)});
        }
        for (int l = 0; l < 32; l++) for (int i = 0; i < 4; i++) {
            const int row = (l >> 2) + 8 * (i >> 1), col = (l & 3) * 2 + (i & 1);
            double z = __uint_as_float(x.in[l][6 + i]);
            for (int k = 0; k < 16; k++) z += (double)ra[row][k] * cb[col][k];
            x.out[l][i] = __float_as_uint((float)z);
        }
    });
    memcpy(c, out, 16);
}
inline __half2 h2ex2(__half2 x) { return __floats2half2_rn(exp2f(__half2float(x.x)), exp2f(__half2float(x.y))); }
inline float ex2(float x) { return exp2f(x); }
inline uint4 lds4(unsigned s) { return *reinterpret_cast<const uint4*>(sm + s); }
inline uint2 lds2(unsigned s) { return *reinterpret_cast<const uint2*>(sm + s); }
inline void st4v(char* p, const uint4& v) { *reinterpret_cast<uint4*>(p) = v; }
inline uint4 ld4v(const char* p) { return *reinterpret_cast<const uint4*>(p); }
inline void st2v(char* p, uint2 v) { *reinterpret_cast<uint2*>(p) = v; }
inline uint2 ld2v(const char* p) { return *reinterpret_cast<const uint2*>(p); }
inline void st1v(char* p, uint32_t v) { *reinterpret_cast<uint32_t*>(p) = v; }
inline uint32_t ld1v(const char* p) { return *reinterpret_cast<const uint32_t*>(p); }
// a copy is there when its thread has waited for it, not before
inline void cp16(unsigned s, const void* g, bool ok = true) { memset(sm + s, 0x5b, 16); onhost::me->copies.push_back({s, ok ? (const char*)g : nullptr}); }
ONHOST_RAW inline void copies_done() { for (auto& [s, g] : onhost::me->copies) { static const uint4 zero(0, 0, 0, 0); const uint4 v = g ? *(const uint4*)g : zero; memcpy(sm + s, &v, 16), onhost::seen(sm + s, 16, true, __builtin_return_address(0)); } onhost::me->copies.clear(); }
ONHOST_RAW inline void cp_commit() { onhost::me->groups.push_back(std::move(onhost::me->copies)), onhost::me->copies.clear(); }
template <int N> ONHOST_RAW void cp_wait() {                  // until no more than the N last groups are on their way; what is not committed is not waited for
    auto& g = onhost::me->groups;
    onhost::Copies open = std::move(onhost::me->copies);
    while ((int)g.size() > N) onhost::me->copies = std::move(g.front()), g.erase(g.begin()), copies_done();
    onhost::me->copies = std::move(open);
}
inline void wz_sts(unsigned s, uint32_t v) { *reinterpret_cast<uint32_t*>(sm + s) = v; }
inline void grid_barrier(unsigned*, int) { onhost::grid_sync(); }
inline void touch(const void* p) { (void)*(const volatile char*)p; }
inline void ahead(const void*) {}
inline void bar_init(unsigned at, int count) { onhost::bar_init(at, count); }
ONHOST_RAW inline void bar_wait(unsigned at, unsigned parity) {   // by a warp
    for (uint32_t ok = 0;;) {
        onhost::meet(&ok, 0, &ok, 1, [&](auto& b) {
            const int iw = onhost::me->tid >> 5;
            const bool r = onhost::arrived(at, parity, iw);
            for (auto& o : b.out) o[0] = r;
            if (!r) onhost::B->steps--, onhost::B->w[iw].ready = [at, parity] { return (onhost::B->bars.at(at).phase & 1u) != parity; };
        });
        if (ok) return;
        onhost::home();
    }
}
ONHOST_RAW inline void bar_wait_asleep(unsigned at, unsigned parity) { bar_wait(at, parity); }
ONHOST_RAW inline void bar_arrive(unsigned at) { onhost::meet(&at, 1, nullptr, 0, [&](auto&) { onhost::arrive(at, 1, onhost::me->tid >> 5); }); }   // of a warp, behind all its loads and stores
ONHOST_RAW inline void bar_arrive_flat(unsigned at) { onhost::meet(&at, 1, nullptr, 0, [&](auto&) { onhost::arrive(at, 1, onhost::me->tid >> 5); }); }   // of a warp, behind all its loads and stores
ONHOST_RAW inline void bar_arrive_copies(unsigned at) { copies_done(); onhost::meet(&at, 1, nullptr, 0, [&](auto&) { onhost::arrive(at, 32, onhost::me->tid >> 5); }); }   // of a thread, behind its copies
}  // namespace gl
