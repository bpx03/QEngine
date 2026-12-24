// Muse Glimmer 1.5 kernels: shared pieces (tensor-core operations, copies, scales). Layouts: ../format.h.
// Epilogues: E_RAW fp32 rows; E_GLU silu(gate) * up as bf16 (rows g / g + 8 of a tile are gate / up of one column), with the
// largest value per token for the next product's int8 scale; E_BF bf16 rows; E_SUM the sum of rows g and g + 8 as bf16 (an INT8 matrix as
// two of 4 bits).
#pragma once
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include "../format.h"

#define DI __device__ __forceinline__
namespace gl {
using bf16 = __nv_bfloat16;
enum { E_RAW = 0, E_GLU = 1, E_BF = 2, E_SUM = 3 };
enum { IN_I8 = 0, IN_BF = 1 };                // activations: int8 of k_quant, or bf16 rounded to int8 while they are loaded

struct Mat { const uint4* w; const uint2* sc; const float* grid; int N, K; };   // weights in tiles; scales; row grids
struct Act {                                                 // rows of stride K
    const int8_t* q; const float* xs; int ldt;               // int8, sums [K / 256][ldt]
    const bf16* x;                                           // bf16
    const float* amax; int T;                                // [T] largest absolute value
};

DI unsigned sma(const void* p) { return (unsigned)__cvta_generic_to_shared(p); }
#ifndef GL_ON_HOST                             // tests/cuda_host has these for tests on the CPU
DI uint4 ld_stream(const uint4* p) {          // read once: not kept in L1
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}
DI void mma0(uint32_t (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1, const uint4& m) {   // sums start at m (a register quad: no moves)
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};"
        : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(m.x), "r"(m.y), "r"(m.z), "r"(m.w));
}
DI void mma(uint32_t (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
#endif
DI void frag(uint32_t (&a)[4], uint32_t w0, uint32_t w1) {   // row g: q; row g + 8: 16 (q - 8)
    a[0] = w0 & 0x0F0F0F0Fu, a[1] = w0 & 0xF0F0F0F0u, a[2] = w1 & 0x0F0F0F0Fu, a[3] = w1 & 0xF0F0F0F0u;
}
DI float2 h2(uint32_t v) { return __half22float2(*reinterpret_cast<const __half2*>(&v)); }
// A group's term of a row in units of the row's grid, s (sum + offset x) rounded to an integer: its bits are added to an int32 that
// started at -groups * MAGIC_BITS (sum_start). c = MAGIC + sum. The steps, in this order, are part of the model's definition: the
// zero point first (the large parts cancel, 24 bits are enough), then one rounding
struct Sc { float s, o; };
DI Sc sc_lo(uint32_t v) { const float2 f = h2(v); return {f.x, f.y}; }
DI Sc sc_hi(uint32_t v) { const float2 f = h2(v); return {f.x * 0.0625f, f.y * 16.f + 128.f}; }
DI uint32_t term(uint32_t c, float x, const Sc& a) { return __float_as_uint(fmaf(fmaf(x, a.o, __uint_as_float(c) - MAGIC), a.s, MAGIC)); }
GL_HD constexpr uint32_t sum_start(int groups) { return 0u - (uint32_t)groups * MAGIC_BITS; }
DI float sum_out(uint32_t a, float grid, float sx) { return (float)(int)a * (grid * sx); }
DI float silu(float x) { return x / (1.f + __expf(-x)); }
DI float a8_scale(float amax) { return __half2float(__float2half_rn(fmaxf(__fdiv_rn(amax, 127.f), 0x1p-24f))); }
DI int a8(float x, float inv) { return max(-127, min(127, __float2int_rn(x * inv))); }
DI float2 b2(uint32_t v) { return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v)); }
DI uint32_t bytes4(int a, int b, int c, int d) { return (a & 255) | (b & 255) << 8 | (c & 255) << 16 | (uint32_t)(d & 255) << 24; }
// 4 words of a thread to p [word][thread & 3] (the 64 columns of 4 threads in an INT8 row), as one store of 16 bytes a thread: half the time of four stores of 4 bytes. By a whole warp
DI void st_words(void* p, const uint32_t (&v)[4]) {
    const int j = threadIdx.x;
    const bool a = j & 1, b = j & 2;
    const uint32_t x = __shfl_xor_sync(0xffffffffu, a ? v[0] : v[1], 1), y = __shfl_xor_sync(0xffffffffu, a ? v[2] : v[3], 1);
    const uint32_t p0 = a ? x : v[0], p1 = a ? v[1] : x, p2 = a ? y : v[2], p3 = a ? v[3] : y;   // words 0 and 2, or 1 and 3, of this thread and its neighbour
    const uint32_t c = __shfl_xor_sync(0xffffffffu, b ? p0 : p2, 2), d = __shfl_xor_sync(0xffffffffu, b ? p1 : p3, 2);
    static_cast<uint4*>(p)[j & 3] = b ? make_uint4(c, d, p2, p3) : make_uint4(p0, p1, c, d);
}
// 256 columns of 8 NT INT8 rows into L1, by the 32 lanes of a warp; xr: as the tile products step through them. The assembler drops a load whose result nobody uses: so these are
// asynchronous copies of 4 bytes to a place in shared memory that nobody reads (junk [32])
template <int NT> DI void ask_rows(const uint4* const (&xr)[NT], int ahead, void* junk) {
    const int t = threadIdx.x & 3;                           // xr points to bytes 16 t of a row's group; a lane takes the sectors t and t + 4 of its row
    const unsigned d = sma(junk) + (threadIdx.x & 31) * 4;
#pragma unroll
    for (int n = 0; n < NT; n++)
#pragma unroll
        for (int k = 0; k < 2; k++) asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" ::"r"(d), "l"(reinterpret_cast<const char*>(xr[n] + ahead * 16) + t * 16 + k * 128) : "memory");
}
// and their sums over these columns: line: those of the group, a float a row. One more trip to L2 in every group else, behind the products, and nobody would have asked for it
template <int NT> DI void ask_sums(const float* line, void* junk) {
    const int lane = threadIdx.x & 31;
    if (lane < NT) asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" ::"r"(sma(junk) + lane * 4), "l"(line + lane * 8) : "memory");
}
#ifndef GL_ON_HOST
DI void cp16(unsigned s, const void* g, bool ok = true) { asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(s), "l"(g), "r"(ok ? 16 : 0) : "memory"); }
DI void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N> DI void cp_wait() { asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory"); }
DI uint4 lds4(unsigned s) { uint4 v; asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(s) : "memory"); return v; }
DI uint2 lds2(unsigned s) { uint2 v; asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "r"(s) : "memory"); return v; }
#endif
DI void raise(float* p, float v) { atomicMax(reinterpret_cast<int*>(p), __float_as_int(v)); }   // values >= 0 order as integers

// ---- Weights into L2 beside a kernel that leaves DRAM idle: a launch gets more blocks than it has rows, and those load the first bytes the next product
// (k_verify_t) asks for: the first group of every share of columns, tile by tile; deep > 1: then the second one, .. Real loads, one word per 32-byte sector and one in flight per
// thread: the prefetch instruction drops requests, more in flight delay the rows' own
struct Warm { const uint4* w = nullptr; int tiles = 0, parts = 1, G = 0, deep = 1; };
DI void warm_up(const Warm& w, int block, int blocks, uint32_t* keep /* shared: the loads need a use */) {
    uint32_t v = 0;
    for (int i = block * blockDim.x + threadIdx.x; i < w.tiles * w.parts * w.deep * 64; i += blocks * blockDim.x) {
        const int d = (i >> 6) / (w.tiles * w.parts), u = (i >> 6) % (w.tiles * w.parts);
        const char* p = reinterpret_cast<const char*>(w.w + ((size_t)(u / w.parts) * w.G + u % w.parts * w.G / w.parts + d) * 128) + (i & 63) * 32;
        v = *reinterpret_cast<const uint32_t*>(p + (v == 0x7a3c19e5u ? 4 : 0));
    }
    if (v == 0x7a3c19e5u) *keep = v;
}
}  // namespace gl
