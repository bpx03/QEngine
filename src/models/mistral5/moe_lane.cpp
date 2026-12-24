// The CPU lane (moe_lane.h, rules there): the pool of workers, the lists, and the scalar form, which is the arithmetic of the kernels written out value by value. The vector
// forms (moe_lane_impl.inc, included twice below) must give its bits.
// A job runs in four steps. 1: w1's sums and the ending of k_pf_exp1 (tanh^2, the expert's weight, a step per token and slab, bytes), in parts of whole slabs of rows. 2: k_pf_level
// and the entries' flags, by whoever ends the last part. 3: w2's sums, in parts of whole slabs of columns. 4: the sums of the slabs in their order, the bf16 values, the flags.
// No fused multiply-add but the written ones: there is no product followed by a sum in the floating point code here, so a compiler has nothing to fuse.
#include "moe_lane.h"

#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <new>
#include <thread>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#define M5_LANE_PAUSE() _mm_pause()
#else
#define M5_LANE_PAUSE() std::this_thread::yield()
#endif
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <pthread.h>
#include <sched.h>
#endif
// The vector forms need GCC's target pragma (one file, two instruction sets). Other compilers (MSVC: the Windows build; clang) build the scalar form only
#if defined(__x86_64__) && defined(__GNUC__) && !defined(__clang__)
#define M5_LANE_VEC 1
#endif

namespace m5 {
namespace lane {
namespace {
typedef uint8_t u8;
constexpr int M2[8] = {0, 1, 2, 3, 4, 6, 8, 12};              // magnitudes of the codes times 2
inline uint32_t fbits(float v) { uint32_t u; memcpy(&u, &v, 4); return u; }
inline float bfloat(uint32_t u) { float v; memcpy(&v, &u, 4); return v; }
inline float e8(unsigned s, int add) { return bfloat((s + (unsigned)add) << 23); }   // 2^(s + add - 127)
inline int nib(const u8* p, size_t n) { return (p[n >> 1] >> (4 * (n & 1))) & 15; }
inline int moved(int c, unsigned n) { return (int)((long long)((uint64_t)(uint32_t)c << 32) >> (n & 63)); }   // to the next slab's unit: c * 2^(32 - n), rounded down
// a slab's exponent from its largest tanh^2 and the expert's weight x 256: m <= 255 * 2^(e - 127)
inline unsigned slab_e(float m, float wq) { m *= wq; return m > 1e-30f ? (fbits(m * (256.f / 255.f)) >> 23) - 7u : 1u; }

// Orders. w1: the lane keeps a slab's 128 values in the order of the tiles' lanes (16 rows a tile: g, g + 8, g + 1, g + 9, ...); w2's inputs stay in that order. cpinv: the row of a nibble of w2's columns
struct Maps {
    u8 s1row[SLAB], cpinv[SLAB];
    constexpr Maps() : s1row(), cpinv() {
        for (int i = 0; i < SLAB; i++) { const int q = i >> 2, k = i & 3; s1row[i] = (u8)((q >> 2) * 16 + 2 * (q & 3) + (k >> 1) + 8 * (k & 1)); }
        for (int r = 0; r < SLAB; r++) cpinv[cpos4(r)] = (u8)r;
    }
};
constexpr Maps MAPS;

struct Scratch {                                           // a thread's own buffers, grown when a job needs more
    void* p[4] = {};
    size_t cap[4] = {};
    void* need(int i, size_t bytes) {
        if (bytes > cap[i]) {
            if (p[i]) ::operator delete(p[i], std::align_val_t(64));
            cap[i] = (bytes + 4095) / 4096 * 4096;
            p[i] = ::operator new(cap[i], std::align_val_t(64));
        }
        return p[i];
    }
    ~Scratch() { for (void* q : p) if (q) ::operator delete(q, std::align_val_t(64)); }
};
struct ListImpl;
struct St {                                                // a job in flight
    const Job* job = nullptr;
    ListImpl* list = nullptr;
    int n = 0, nlive = 0, fault = 0;
    bool chained = true;                                   // w2 in one part: its sums move from slab to slab in place; else acc holds every slab's own sums
    u8 *a8 = nullptr, *e = nullptr, *hi = nullptr, *mv = nullptr, *flag = nullptr;   // [n][ROWS] w2's inputs in the lane's order; [n][NSLAB] exponents, "an input from 0.6 on", moves; [n]
    int* live = nullptr;                                   // rows that the lane computes
    int32_t* acc = nullptr;                                // [n][LATS], or [NSLAB][n][LATS], in the form's own order of w2's rows
    u8 wide[NSLAB] = {};
    u8 lo2e[LATS / 128][64] = {}, lo2o[LATS / 128][64] = {};   // w2's row scales in the order of a column's code bytes: low nibbles, high nibbles
    std::atomic<int> left1{0}, left3{0};
};
inline int fault_border(const St& j) {                     // fault 3: the first border of the first computed row whose sum moves
    if (j.fault != 3 || !j.nlive) return -1;
    for (int p = 1; p < NSLAB; p++) if (j.mv[j.live[0] * NSLAB + p] != 32) return p;
    return -1;
}
struct Fns { void (*p1)(St&, int, int, Scratch&); void (*p3)(St&, int, int, Scratch&); void (*fin)(St&, Scratch&); };

// ---- the scalar form
inline float tanh_low(float x) {
    const float z = x * x, s = fmaf(fmaf(fmaf(z, bfloat(0x3c80f082u), -0.052303962409496307373f), z, 0.1331529766321182251f), z, -0.33332768082618713379f);
    return fmaf(x, s * z, x);
}
inline float sat(float s) { return s > 0.f ? (s < 1.f ? s : 1.f) : 0.f; }
void p1_scalar(St& j, int s0, int s1, Scratch& sc) {
    const Job& job = *j.job;
    const int n = j.n;
    int8_t* W = (int8_t*)sc.need(0, (size_t)SLAB * LATS);  // a slab's integers by row: magnitude x 2 << (block scale - row scale), signed
    int8_t* xc = (int8_t*)sc.need(1, (size_t)n * LATS);    // latents by column
    for (int t = 0; t < n; t++) for (int c = 0; c < LATS; c++) xc[(size_t)t * LATS + c] = job.rows[t].x8[xl8(c)];
    for (int p = s0; p < s1; p++) {
        bool wide = false;
        for (int r = 0; r < SLAB; r++) {
            const int row = p * SLAB + r, lo = job.lo1[row];
            for (int b = 0; b < NB1; b++) {
                const unsigned sh = (unsigned)(job.w1[w1_scale(row, b)] - lo);
                wide |= sh > 3;
                for (int cc = 0; cc < 32; cc++) { const int q = nib(job.w1, w1_code(row, b * 32 + cc)), mg = M2[q & 7] << (sh & 3); W[r * LATS + b * 32 + cc] = (int8_t)(q & 8 ? -mg : mg); }
            }
        }
        j.wide[p] = wide;
        for (int t = 0; t < n; t++) {
            const Row& rw = job.rows[t];
            const int8_t* x = xc + (size_t)t * LATS;
            float y[SLAB], m = 0.f;
            bool hi = false;
            for (int i = 0; i < SLAB; i++) {
                const int r = MAPS.s1row[i], row = p * SLAB + r;
                const int8_t* w = W + r * LATS;
                int s = 0;
                for (int c = 0; c < LATS; c++) s += (int)x[c] * w[c];
                if (job.tap && job.tap->s1) job.tap->s1[(size_t)t * ROWS + row] = s;
                const float v = (float)s * (e8(job.lo1[row], -1) * rw.f);
                hi |= v >= 0.6f;
                const float z = tanh_low(sat(v));
                y[i] = z * z, m = fmaxf(m, y[i]);
            }
            const float wq = rw.ew * 256.f;
            const unsigned e = slab_e(m, wq);
            const float st = e8(254u - e, 0);
            j.hi[t * NSLAB + p] = hi, j.e[t * NSLAB + p] = (u8)e;
            u8* a = j.a8 + (size_t)t * ROWS + p * SLAB;
            for (int i = 0; i < SLAB; i++) a[i] = (u8)(fbits(fmaf(y[i] * wq, st, 12582912.f)) & 255u);
        }
    }
}
void p3_scalar(St& j, int s0, int s1, Scratch& sc) {
    const Job& job = *j.job;
    const int n = j.n;
    int8_t* W = (int8_t*)sc.need(0, (size_t)LATS * SLAB);  // a slab's integers by row: (magnitude x 2) << 3 >> d, d = row scale + 3 - block scale, rounded down
    for (int p = s0; p < s1; p++) {
        for (int r = 0; r < LATS; r++) for (int cb = 0; cb < SLAB / 32; cb++) {
            const int blk = p * (SLAB / 32) + cb, d = std::clamp(job.lo2[r] + 3 - job.w2[w2_scale(r, blk, job.w2_step)], 0, 7);
            for (int cc = 0; cc < 32; cc++) { const int q = nib(job.w2, w2_code(r, blk * 32 + cc, job.w2_step)), mg = (M2[q & 7] << 3) >> d; W[r * SLAB + cb * 32 + cc] = (int8_t)(q & 8 ? -mg : mg); }
        }
        int32_t* acc = j.acc + (j.chained ? 0 : (size_t)p * n * LATS);
        for (int li = 0; li < j.nlive; li++) {
            const int t = j.live[li];
            int32_t* y = acc + (size_t)t * LATS;
            if (!j.chained || p == 0) memset(y, 0, sizeof(int32_t) * LATS);
            else for (int r = 0; r < LATS; r++) y[r] = moved(y[r], j.mv[t * NSLAB + p]);
            const u8* a = j.a8 + (size_t)t * ROWS + p * SLAB;
            u8 x[SLAB];
            for (int i = 0; i < SLAB; i++) x[MAPS.s1row[i]] = a[i];
            for (int r = 0; r < LATS; r++) {
                const int8_t* w = W + r * SLAB;
                int s = 0;
                for (int k = 0; k < SLAB; k++) s += (int)x[k] * w[k];
                y[r] = (int)((unsigned)y[r] + (unsigned)s);
            }
        }
    }
}
void fin_scalar(St& j, Scratch&) {
    const Job& job = *j.job;
    for (int li = 0; li < j.nlive; li++) {
        const int t = j.live[li];
        int32_t c[LATS];
        memcpy(c, j.acc + (size_t)t * LATS, sizeof c);
        if (!j.chained)
            for (int p = 1; p < NSLAB; p++) {
                const int32_t* s = j.acc + ((size_t)p * j.n + t) * LATS;
                for (int r = 0; r < LATS; r++) c[r] = (int)((unsigned)moved(c[r], j.mv[t * NSLAB + p]) + (unsigned)s[r]);
            }
        const float st = e8(j.e[t * NSLAB + NSLAB - 1], 0);
        for (int r = 0; r < LATS; r++) {
            const float v = (float)c[r] * (e8(job.lo2[r], -1) * st);
            job.rows[t].out[r] = (uint16_t)((fbits(v) + 0x8000u) >> 16);
        }
        if (job.tap && job.tap->s2) memcpy(job.tap->s2 + (size_t)t * LATS, c, sizeof c);
    }
}
const Fns F_SCALAR{p1_scalar, p3_scalar, fin_scalar};

// ---- step 2, the same for every form: the flags, then k_pf_level: a slab's step more than 5 bits below the token's largest is raised to that, its bytes shifted (rounded half up)
void level(St& j) {
    const Job& job = *j.job;
    bool wide = false;
    for (int p = 0; p < NSLAB; p++) wide |= j.wide[p] != 0;
    j.nlive = 0;
    for (int t = 0; t < j.n; t++) {
        u8 *e = j.e + t * NSLAB, *mv = j.mv + t * NSLAB, *a = j.a8 + (size_t)t * ROWS;
        bool hi = false;
        int m = 0;
        for (int p = 0; p < NSLAB; p++) hi |= j.hi[t * NSLAB + p] != 0, m = std::max(m, (int)e[p]);
        j.flag[t] = (u8)((hi ? CARD_TANH : 0) | (wide ? CARD_WIDE : 0));
        if (j.flag[t]) continue;
        j.live[j.nlive++] = t;
        if (job.tap && job.tap->e0) memcpy(job.tap->e0 + (size_t)t * NSLAB, e, NSLAB);
        for (int p = 0; p < NSLAB; p++) {
            const int d = m - 5 - e[p];
            if (d <= 0) continue;
            const unsigned sh = (unsigned)std::min(d - 1, 8);
            u8* v = a + p * SLAB;
            for (int i = 0; i < SLAB; i++) { const unsigned q = ((unsigned)v[i] >> sh) & (0xffu >> sh); v[i] = (u8)(d > 8 ? 0u : (q >> 1) + (q & 1)); }
            e[p] = (u8)(m - 5);
        }
        mv[0] = 32;
        for (int p = 1; p < NSLAB; p++) mv[p] = (u8)(32 + e[p] - e[p - 1]);
        if (job.tap && job.tap->e) memcpy(job.tap->e + (size_t)t * NSLAB, e, NSLAB);
        if (job.tap && job.tap->a8) for (int i = 0; i < ROWS; i++) job.tap->a8[(size_t)t * ROWS + (i & ~(SLAB - 1)) + MAPS.s1row[i & (SLAB - 1)]] = a[i];
    }
    for (int rs = 0; rs < LATS / 128; rs++) for (int b = 0; b < 64; b++) j.lo2e[rs][b] = job.lo2[rs * 128 + MAPS.cpinv[2 * b]], j.lo2o[rs][b] = job.lo2[rs * 128 + MAPS.cpinv[2 * b + 1]];
}
}  // namespace

// ---- the vector forms
#ifdef M5_LANE_VEC
#pragma GCC push_options
#pragma GCC target("avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx512vbmi,avx2,fma")
#define M5_LANE_512 1
namespace a512 {
#include "moe_lane_impl.inc"
}
#undef M5_LANE_512
#pragma GCC pop_options
#pragma GCC push_options
#pragma GCC target("avx2,fma")
namespace a2 {
#include "moe_lane_impl.inc"
}
#pragma GCC pop_options
#endif

namespace {
const Fns* fns_of(Form f) {
#ifdef M5_LANE_VEC
    static const Fns F512{a512::p1, a512::p3, a512::fin}, F2{a2::p1, a2::p3, a2::fin};
    if (f == AVX512) return &F512;
    if (f == AVX2) return &F2;
#endif
    (void)f;
    return &F_SCALAR;
}
struct ListImpl : List {
    std::atomic<int> left{0};                              // jobs not done; a list of calls: parts not returned
    void (*fn)(void*, int) = nullptr;                      // a list of calls (submit_calls)
    void* ctx = nullptr;
    St* st = nullptr;
    int cap_st = 0;
    void* arena = nullptr;
    size_t cap_arena = 0;
    ~ListImpl() { delete[] st; if (arena) ::operator delete(arena, std::align_val_t(64)); }
};
struct Ticket { St* j; int ph, s0, s1; ListImpl* calls = nullptr; };   // a part: slabs s0 .. s1 - 1 of step 1 or 3; ph 0: part s0 of a list of calls
}  // namespace

bool form_has(Form f) {
    if (f == SCALAR) return true;
#ifdef M5_LANE_VEC
    __builtin_cpu_init();
    if (f == AVX2) return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
    if (f == AVX512) return __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") && __builtin_cpu_supports("avx512vl") && __builtin_cpu_supports("avx512dq") &&
                            __builtin_cpu_supports("avx512vnni") && __builtin_cpu_supports("avx512vbmi") && __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#endif
    return false;
}
const char* form_name(Form f) { return f == AVX512 ? "AVX-512 VNNI VBMI" : f == AVX2 ? "AVX2" : "scalar"; }
Form form_best() {
    static const Form best = [] {
        Form f = form_has(AVX512) ? AVX512 : form_has(AVX2) ? AVX2 : SCALAR;
        const char* v = getenv("M5_LANE_FORM");            // the CPU lane's form for experts of a prompt in host RAM: avx512 (with VNNI and VBMI), avx2 or scalar; unset: the widest one this CPU has. The same bits in each: for comparisons
        if (v && *v) {
            const Form w = !strcmp(v, "avx512") ? AVX512 : !strcmp(v, "avx2") ? AVX2 : SCALAR;
            if ((w == SCALAR && strcmp(v, "scalar")) || !form_has(w)) fprintf(stderr, "M5_LANE_FORM=%s: not a form this build and CPU can run (avx512, avx2, scalar); the lane runs %s\n", v, form_name(f));
            else f = w;
        }
        return f;
    }();
    return best;
}
int low(const uint8_t* w1, const uint8_t* w2, uint8_t* lo1, uint8_t* lo2) {
    int wide = 0;
    for (int r = 0; r < ROWS; r++) {
        int a = 255, m = 0;
        for (int b = 0; b < NB1; b++) { const int s = w1[w1_scale(r, b)]; a = std::min(a, s), m = std::max(m, s); }
        lo1[r] = (u8)std::max(a, m - 3), wide += m > a + 3;
    }
    for (int r = 0; r < LATS; r++) {
        int a = 255, m = 0;
        for (int b = 0; b < NB2; b++) { const int s = w2[w2_scale(r, b)]; a = std::min(a, s), m = std::max(m, s); }
        lo2[r] = (u8)std::max(a, m - 3);
    }
    return wide;
}
uint16_t cuts(int parts) {
    parts = std::clamp(parts, 1, NSLAB);
    unsigned m = 0;
    for (int i = 1; i < parts; i++) m |= 1u << (i * NSLAB / parts);
    return (uint16_t)m;
}
int slot_row(int i) { return MAPS.s1row[i & (SLAB - 1)]; }

struct Lane::Impl {
    Cfg cfg;
    Form form = SCALAR;
    const Fns* fn = nullptr;
    std::vector<int> cpus;
    std::vector<std::thread> th;
    std::atomic<bool> quit{false};
    // the queue: parts of step 1 in the order of the jobs; parts of step 3 go first, their job's bytes are still in a cache
    std::atomic_flag lock = ATOMIC_FLAG_INIT;
    std::vector<Ticket> fifo, hot;
    size_t head = 0;
    std::atomic<int> pending{0};
    std::atomic<int> sleepers{0};
    std::mutex m;
    std::condition_variable cv;
    std::vector<ListImpl*> spare;                          // the caller's thread only
    Scratch mine;                                          // the caller's thread only

    void take() { while (lock.test_and_set(std::memory_order_acquire)) M5_LANE_PAUSE(); }
    void give() { lock.clear(std::memory_order_release); }
    void push(const Ticket* t, int n, bool first) {
        if (n <= 0) return;
        take();
        for (int i = 0; i < n; i++) (first ? hot : fifo).push_back(t[i]);
        pending.fetch_add(n);
        give();
        if (sleepers.load() > 0) { { std::lock_guard<std::mutex> g(m); } cv.notify_all(); }
    }
    bool pop(Ticket& t) {
        if (pending.load(std::memory_order_relaxed) <= 0) return false;
        take();
        bool got = true;
        if (!hot.empty()) t = hot.back(), hot.pop_back();
        else if (head < fifo.size()) { t = fifo[head++]; if (head == fifo.size()) fifo.clear(), head = 0; }
        else got = false;
        if (got) pending.fetch_sub(1);
        give();
        return got;
    }
    static int parts_of(unsigned cut, int (&at)[NSLAB + 1]) {
        int k = 0;
        at[k++] = 0;
        for (int s = 1; s < NSLAB; s++) if (cut >> s & 1) at[k++] = s;
        at[k] = NSLAB;
        return k;
    }
    void finish(St& j, Scratch& sc) {
        const Job& job = *j.job;
        if (j.nlive) fn->fin(j, sc);
        for (int t = 0; t < j.n; t++) {
            if (j.flag[t]) memset(job.rows[t].out, 0, sizeof(uint16_t) * LATS);
            *job.rows[t].flag = j.flag[t];
        }
        ListImpl* l = j.list;
        l->done.fetch_add((uint32_t)j.n);
        if (l->left.fetch_sub(1) == 1) l->ready.store(1);
    }
    void run(const Ticket& t, Scratch& sc) {
        if (t.ph == 0) {                                   // somebody else's work on these workers: the list's own function; `ready` last, as for jobs
            ListImpl* l = t.calls;
            l->fn(l->ctx, t.s0);
            l->done.fetch_add(1);
            if (l->left.fetch_sub(1) == 1) l->ready.store(1);
            return;
        }
        St& j = *t.j;
        if (t.ph == 1) {
            fn->p1(j, t.s0, t.s1, sc);
            if (j.left1.fetch_sub(1) != 1) return;
            level(j);
            if (!j.nlive) { finish(j, sc); return; }
            int at[NSLAB + 1];
            const int k = parts_of(j.job->cut2, at);
            Ticket more[NSLAB];
            for (int i = 1; i < k; i++) more[i - 1] = {&j, 3, at[i], at[i + 1]};
            j.left3.store(k);
            push(more, k - 1, true);
            fn->p3(j, at[0], at[1], sc);
        } else fn->p3(j, t.s0, t.s1, sc);
        if (j.left3.fetch_sub(1) == 1) finish(j, sc);
    }
    void worker(int i) {
        if (i < (int)cpus.size() && cpus[i] >= 0) {
#ifdef _WIN32
            if (cpus[i] < 64) SetThreadAffinityMask(GetCurrentThread(), (DWORD_PTR)1 << cpus[i]);
#else
            cpu_set_t cs;
            CPU_ZERO(&cs);
            CPU_SET(cpus[i], &cs);
            pthread_setaffinity_np(pthread_self(), sizeof cs, &cs);
#endif
        }
        Scratch sc;
        long idle = 0;
        Ticket t;
        while (!quit.load(std::memory_order_relaxed)) {
            if (pop(t)) { run(t, sc); idle = 0; continue; }
            if (cfg.spins < 0 || idle++ < cfg.spins) { M5_LANE_PAUSE(); continue; }
            std::unique_lock<std::mutex> lk(m);
            sleepers.fetch_add(1);
            cv.wait(lk, [&] { return pending.load() > 0 || quit.load(); });
            sleepers.fetch_sub(1);
            idle = 0;
        }
    }
};

Lane::Lane(const Cfg& c) : p(new Impl) {
    p->cfg = c;
    p->form = c.form >= 0 && c.form <= AVX512 && form_has((Form)c.form) ? (Form)c.form : form_best();
    p->fn = fns_of(p->form);
    if (c.cpus) p->cpus.assign(c.cpus, c.cpus + std::max(c.workers, 0));
    for (int i = 0; i < c.workers; i++) p->th.emplace_back([this, i] { p->worker(i); });
}
Lane::~Lane() {
    p->quit.store(true);
    { std::lock_guard<std::mutex> g(p->m); }
    p->cv.notify_all();
    for (auto& t : p->th) t.join();
    for (ListImpl* l : p->spare) delete l;
    delete p;
}
Form Lane::form() const { return p->form; }
List* Lane::submit(const Job* jobs, int n) {
    ListImpl* l;
    if (p->spare.empty()) l = new ListImpl;
    else l = p->spare.back(), p->spare.pop_back();
    if (n > l->cap_st) { delete[] l->st; l->st = new St[n]; l->cap_st = n; }
    auto up = [](size_t b) { return (b + 63) / 64 * 64; };
    size_t bytes = 0;
    uint32_t entries = 0;
    for (int i = 0; i < n; i++) {
        const size_t m = (size_t)jobs[i].n;
        bytes += up(m * ROWS) + 3 * up(m * NSLAB) + up(m) + up(m * sizeof(int)) + up(m * LATS * sizeof(int32_t)) * (jobs[i].cut2 & 0xfffeu ? NSLAB : 1);
        entries += (uint32_t)m;
    }
    if (bytes > l->cap_arena) {
        if (l->arena) ::operator delete(l->arena, std::align_val_t(64));
        l->cap_arena = bytes + bytes / 4;
        l->arena = ::operator new(l->cap_arena, std::align_val_t(64));
    }
    l->ready.store(0), l->done.store(0), l->entries = entries, l->left.store(n);
    if (n <= 0) { l->ready.store(1); return l; }
    u8* at = (u8*)l->arena;
    std::vector<Ticket> tk;
    for (int i = 0; i < n; i++) {
        St& j = l->st[i];
        const size_t m = (size_t)jobs[i].n;
        j.job = &jobs[i], j.list = l, j.n = jobs[i].n, j.nlive = 0, j.fault = p->form == SCALAR ? 0 : p->cfg.fault;
        j.chained = !(jobs[i].cut2 & 0xfffeu);
        j.a8 = at, at += up(m * ROWS);
        j.e = at, at += up(m * NSLAB);
        j.hi = at, at += up(m * NSLAB);
        j.mv = at, at += up(m * NSLAB);
        j.flag = at, at += up(m);
        j.live = (int*)at, at += up(m * sizeof(int));
        j.acc = (int32_t*)at, at += up(m * LATS * sizeof(int32_t)) * (j.chained ? 1 : NSLAB);
        memset(j.wide, 0, sizeof j.wide);
        int b[NSLAB + 1];
        const int k = Impl::parts_of(jobs[i].cut1, b);
        j.left1.store(k), j.left3.store(0);
        for (int q = 0; q < k; q++) tk.push_back({&j, 1, b[q], b[q + 1]});
    }
    p->push(tk.data(), (int)tk.size(), false);
    return l;
}
List* Lane::submit_calls(void (*fn)(void* ctx, int part), void* ctx, int parts, bool first) {
    ListImpl* l;
    if (p->spare.empty()) l = new ListImpl;
    else l = p->spare.back(), p->spare.pop_back();
    l->fn = fn, l->ctx = ctx;
    l->ready.store(0), l->done.store(0), l->entries = (uint32_t)(parts > 0 ? parts : 0), l->left.store(parts);
    if (parts <= 0) { l->ready.store(1); return l; }
    std::vector<Ticket> tk((size_t)parts);
    for (int i = 0; i < parts; i++) tk[i] = Ticket{nullptr, 0, first ? parts - 1 - i : i, 0, l};   // (the hot queue gives its last ticket first)
    p->push(tk.data(), parts, first);
    return l;
}
bool Lane::work() {
    Ticket t;
    if (!p->pop(t)) return false;
    p->run(t, p->mine);
    return true;
}
void Lane::wait(List* l) {
    for (long idle = 0; !l->ready.load();) {
        if (work()) { idle = 0; continue; }
        if (++idle < 4096) M5_LANE_PAUSE(); else std::this_thread::yield();
    }
}
void Lane::release(List* l) { p->spare.push_back(static_cast<ListImpl*>(l)); }
}  // namespace lane
}  // namespace m5
