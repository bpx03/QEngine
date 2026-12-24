// Where the time inside a launch goes. Only in measuring builds (EXTRA=-DGL_CLOCKS for build.sh); else every call is empty.
// A block notes its start, then when one of its threads passes a place, all of it in shared memory: a note in device memory would wait behind the weights that are on their way (up to 5 us
// a time). At its end it adds the notes to the sums over all launches with `rows` rows, by kind of work, block and place. With a log (g_log, benches only) it also leaves the times themselves
// and its SM. Every SM has its own clock, so times count from the block's own start: the blocks of a launch with one block to an SM start together.
#pragma once
#include "format.cuh"

namespace gl {

#ifdef GL_CLOCKS
constexpr int CK_KINDS = 8, CK_BLOCKS = 256, CK_PLACES = 8, CK_MARKS = 32, CK_T = CK_KINDS * CK_PLACES + CK_MARKS;   // marks: of the log only
struct Clocks { long long sum[CK_KINDS][CK_BLOCKS][CK_PLACES]; int n[CK_KINDS][CK_BLOCKS][CK_PLACES], rows; };
constexpr int CL_RUNS = 24, CL_BLOCKS = 1024;
struct ClockLog { int n[CL_BLOCKS], sm[CL_RUNS][CL_BLOCKS]; long long start[CL_RUNS][CL_BLOCKS]; unsigned t[CL_RUNS][CL_BLOCKS][CK_T]; };   // of the last CL_RUNS launches
__device__ Clocks g_clocks;
__device__ ClockLog* g_log;
__shared__ unsigned ck_t[CK_T];
__shared__ long long ck_start;
DI int this_sm() { int v; asm volatile("mov.u32 %0, %%smid;" : "=r"(v)); return v; }
DI void clock_start() {
    if (threadIdx.x < CK_T) ck_t[threadIdx.x] = 0;
    if (threadIdx.x == 0) ck_start = clock64();
}
DI unsigned clock_since() { return (unsigned)(clock64() - ck_start); }
DI void clock_at(int kind, int place, int) { ck_t[kind * CK_PLACES + place] = clock_since(); }   // by one thread
DI void clock_mark(int i) { if (i < CK_MARKS) ck_t[CK_KINDS * CK_PLACES + i] = clock_since(); }
DI void clock_add(int i, unsigned v) { ck_t[CK_KINDS * CK_PLACES + i] += v; }
DI void clock_end(int rows) {                                 // by thread 0, behind the last work of the block
    const int b = blockIdx.x;
    if (b < CK_BLOCKS && rows == g_clocks.rows)
#pragma unroll 1
        for (int i = 0; i < CK_KINDS * CK_PLACES; i++) if (ck_t[i]) g_clocks.sum[i / CK_PLACES][b][i % CK_PLACES] += ck_t[i], g_clocks.n[i / CK_PLACES][b][i % CK_PLACES]++;
    ClockLog* const l = g_log;
    if (l && b < CL_BLOCKS) {
        const int r = l->n[b]++ % CL_RUNS;
        l->sm[r][b] = this_sm(), l->start[r][b] = ck_start;
#pragma unroll 1
        for (int i = 0; i < CK_T; i++) l->t[r][b][i] = ck_t[i];
    }
}
// A block of a launch, in the order in which they end (glimmer_run with GLIMMER_CLOCKS=ROWS: print_events in engine.cu)
struct ClockEvent { long long start; int kind, block, sm; unsigned t[CK_PLACES], end; };
__device__ ClockEvent* g_events;
__device__ unsigned g_events_n, g_events_cap;
DI void clock_event(int kind, int rows) {                    // by thread 0, behind the last work of the block
    if (!g_events || rows != g_clocks.rows) return;
    const unsigned i = atomicAdd(&g_events_n, 1u);
    if (i >= g_events_cap) return;
    ClockEvent& e = g_events[i];
    e.start = ck_start, e.kind = kind, e.block = blockIdx.x, e.sm = this_sm(), e.end = clock_since();
#pragma unroll 1
    for (int p = 0; p < CK_PLACES; p++) e.t[p] = ck_t[kind * CK_PLACES + p];
}
// us of the blocks [b0, b1) at a place: first, middle and last of their means. mhz: of the SMs
inline void clock_print(const Clocks& c, int kind, int b0, int b1, const char* what, std::vector<const char*> places, double mhz) {
    printf("CLOCKS %-22s", what);
    for (int p = 0; p < (int)places.size(); p++) {
        std::vector<double> v;
        for (int b = b0; b < b1 && b < CK_BLOCKS; b++) if (c.n[kind][b][p]) v.push_back((double)c.sum[kind][b][p] / c.n[kind][b][p] / mhz);
        if (v.empty()) continue;
        std::sort(v.begin(), v.end());
        printf("  %s %.1f..%.1f..%.1f", places[p], v[0], v[v.size() / 2], v.back());
    }
    printf("\n");
}
#else
DI void clock_start() {}
DI void clock_event(int, int) {}
DI void clock_at(int, int, int) {}
DI void clock_mark(int) {}
DI void clock_add(int, unsigned) {}
DI unsigned clock_since() { return 0; }
DI void clock_end(int) {}
#endif

}  // namespace gl
