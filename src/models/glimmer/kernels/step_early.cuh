// Tiles of a product that start before their input is there (any INT8 rows: gathered from other cards, made by a norm, by the attention) and use the time until then: they load their first
// weights, go through their code once without effect, and wait at a gate. Whoever makes the rows opens it. For blocks of 13 warps with the grid's other blocks doing something else.
//   Gate          a counter in device memory that must reach a number. It is set back by a later launch, when nobody looks at it any more
//   early_tiles   the tiles; the first groups of columns wait in registers, further ones in L2
#pragma once
#include "../step_plan.h"
#include "format.cuh"
#include "step_clocks.cuh"

namespace gl {

constexpr int EARLY_TH = 416, EARLY_DRY = 1 << 16;           // bytes of scratch of a block
GL_HD constexpr int early_tiles_of(int nt) { return nt == 1 ? 2 : 3; }   // tiles of a block, by 12 of its 13 warps (the last one looks at the gate): measured
struct Gate { unsigned* n; unsigned need; };
struct Tiles { Mat m; int blocks, deep, late, help = 0, tile0 = 0, tile1 = 0; };    // help: the warp without a tile asks for the rows and their sums (Helper). deep: groups of each warp's columns that go to L2 while it waits, behind those in registers; late: cycles before the first load,
                                                             // so that the loads of whoever opens the gate go first
DI void gate_open(const Gate& g, unsigned by) {               // by every thread of a block, behind its last write
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) atomicAdd(g.n, by);
}
DI void gate_wait(const Gate& g) {                            // one thread. (Not from L1: and nobody may have read, on this SM, what the gate stands for)
    unsigned v;
    const long long c0 = clock64();
    do {                                                     // about 10 s: a fault, not a wait
        asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(v) : "l"(g.n) : "memory");
        if (v < g.need && clock64() - c0 > (1ll << 34)) __trap();
    } while (v < g.need);
}
template <int NT> struct EarlyShared {                         // shared memory of a block
    static constexpr int TILES = early_tiles_of(NT), WARPS = 12 / TILES;
    uint4 part[TILES][WARPS][NT][32];
    alignas(16) bf16 out[TILES][NT * 8][16];
    float sm[32];
    int go, late, sink[32];
    int done[6];                                             // of each warp of the block's first tile: the group it is at (Helper)
};

// The rows of a group of columns and their sums, asked for into L1 by the block's warp without a tile, for all its tiles. A load that misses L1 comes back behind everything its warp has ordered from
// memory before it (cards_runs C95): behind the weights, for a warp of a tile; this one orders none. Nobody waits for it: a group that is not in L1 yet is loaded as ever
template <int NT> struct Helper {
    static constexpr int NW = EarlyShared<NT>::WARPS, FAR = 3;   // groups of a warp that are asked for, the one at work included: more than L1 keeps is of no use
    const uint4* xr[NT];                                     // column 0
    const float* xs;
    int ldt;
    EarlyShared<NT>* sh;
    DI Helper(const Act& x, int K, EarlyShared<NT>& to) : xs(x.xs), ldt(x.ldt), sh(&to) {
        const int g = (threadIdx.x & 31) >> 2, t = threadIdx.x & 3;
#pragma unroll
        for (int n = 0; n < NT; n++) xr[n] = reinterpret_cast<const uint4*>(x.q + (size_t)(8 * n + g < x.T ? 8 * n + g : 0) * K) + t;
    }
    DI void ask(int group) const { ask_rows<NT>(xr, group, sh->sink), ask_sums<NT>(xs + (size_t)group * ldt, sh->sink); }
    DI int upto() const {                                    // groups of every warp that may be asked for now; one value for the whole warp
        const volatile int* const d = sh->done;
        int low = d[0];
#pragma unroll
        for (int j = 1; j < NW; j++) low = min(low, d[j]);
        return __shfl_sync(0xffffffffu, low, 0) + FAR;
    }
};


// Block `block` of the tiles of q.m over the rows x (NT x 8 of them or fewer), 13 warps. It starts whenever it likes: x is not read before the gate opens. scratch: [EARLY_DRY] of this block.
// out(tile, values [row][16] in shared memory, real, scratch): what becomes of a tile's 16 output columns, called by one warp; real = false in the dry pass
// GATES: of the first product's matrix only the attention's gates, tiles 0 .. GATE_TILES - 1: a stretch at each end of it. Of them those from Tiles::tile0 to tile1 - 1
constexpr int GATE_TILES = KV_HEADS * GATE_H / 16, GATE_GAP = (RAW - KV_HEADS * GATE_H) / 16;
template <int NT, bool GATES = false, class Out> DI void early_tiles(const Tiles& q, const Act& x, const Gate& gate, int block, EarlyShared<NT>& sh, char* scratch, const Out& out, int ck = 0) {
    constexpr int TILES = EarlyShared<NT>::TILES, NW = EarlyShared<NT>::WARPS, HOLD = 2;   // groups of columns in registers
    const Mat& m = q.m;
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, i = w / NW, warp = w % NW, tile = block * TILES + i + (GATES ? q.tile0 : 0);
    const int g = lane >> 2, t = lane & 3, G = m.K / GRP;
    volatile int* const flag = &sh.go;
    if (tid == 0) *flag = 0;
    if (tid < NW) sh.done[tid] = 0;
    volatile int* const at = q.help && i == 0 && lane == 0 ? sh.done + warp : nullptr;   // who tells the helper how far this block is
    // GATES has more blocks than there are SMs for: one that starts behind the open gate goes to work at once
    if (GATES && tid == 0) { unsigned v; asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(v) : "l"(gate.n) : "memory"); sh.late = v >= gate.need; }
    __syncthreads();
    const bool late = GATES && sh.late;
    if (w == TILES * NW) {                             // the last warp waits at the gate
        if (!late) __syncthreads();                          // (the dry pass)
        if (lane == 0) { gate_wait(gate), *flag = 1; clock_at(ck, 2, 0); }
        if (q.help) {
            __syncwarp();
            const Helper<NT> help(x, m.K, sh);
#pragma unroll 1
            for (int k = 0; k < (G + NW - 1) / NW; k++) {
                while (help.upto() <= k) {}
#pragma unroll 1
                for (int j = 0; j < NW; j++) { const int c = j * G / NW + k; if (c < (j + 1) * G / NW) help.ask(c); }
            }
        }
        __syncthreads();
        return;
    }
    if (tile >= (GATES ? q.tile1 : m.N / 16)) { if (!late) __syncthreads(); __syncthreads(); return; }
    const int gb = warp * G / NW, ge = (warp + 1) * G / NW, mt = GATES && tile >= GATE_TILES / 2 ? tile + GATE_GAP : tile;   // mt: in the matrix
    const uint4* wp = m.w + ((size_t)mt * G + gb) * 128 + lane;
    const uint2* sp = m.sc + ((size_t)mt * G + gb) * 8 + g;
    uint4 v[HOLD][4];
    uint2 s[HOLD];
    if (q.late) { const long long c0 = clock64(); while (clock64() - c0 < q.late) {} }
#pragma unroll
    for (int j = 0; j < HOLD; j++) {
        s[j] = make_uint2(0, 0);
#pragma unroll
        for (int c = 0; c < 4; c++) v[j][c] = make_uint4(0, 0, 0, 0);
        if (gb + j >= ge) continue;
#pragma unroll
        for (int c = 0; c < 4; c++) v[j][c] = ld_stream(wp + j * 128 + c * 32);
        s[j] = sp[j * 8];
    }
    const uint4 mq = make_uint4(MAGIC_BITS, MAGIC_BITS, MAGIC_BITS, MAGIC_BITS);
    char* const dry = scratch + i * 2048;
#pragma unroll 1
    for (int pass = late; pass < 2; pass++) {
        const bool real = pass;
        if (real) {
            // further groups into L2, a load at a time, until the gate opens
            for (int k = 2 * HOLD; k < 2 * min(q.deep + HOLD, ge - gb) && !*flag; k++) {
                uint32_t z;
                asm volatile("ld.global.u32 %0, [%1];" : "=r"(z) : "l"(reinterpret_cast<const char*>(m.w + ((size_t)mt * G + gb) * 128) + k * 1024 + lane * 32));
                reinterpret_cast<volatile int*>(sh.sink)[lane] = (int)z;   // (waits for the load)
            }
            while (!*flag) {}
        }
        // (the dry pass does not read the rows: L1 would keep what is not finished)
        const int8_t* const xq = real ? x.q : reinterpret_cast<const int8_t*>(scratch);
        const uint4* xr[NT];
#pragma unroll
        for (int n = 0; n < NT; n++) xr[n] = reinterpret_cast<const uint4*>(xq + (size_t)(8 * n + g < x.T ? 8 * n + g : 0) * m.K) + gb * 16 + t;
        const float* xs = (real ? x.xs + (size_t)gb * x.ldt : reinterpret_cast<const float*>(scratch)) + 2 * t;
        const float* const top = real ? x.amax : reinterpret_cast<const float*>(scratch);
        if (real && !q.help) ask_rows<NT>(xr, 0, sh.sink), ask_rows<NT>(xr, 1, sh.sink);
        uint32_t f[NT][4];
#pragma unroll
        for (int n = 0; n < NT; n++) f[n][0] = f[n][1] = f[n][2] = f[n][3] = sum_start(ge - gb);
#pragma unroll 1
        for (int k = gb; k < (real ? ge : gb + 1); k++) {
            if (real && at) *at = k - gb;
            uint32_t c4[NT][4];
#pragma unroll
            for (int c = 0; c < 4; c++) {
                uint32_t a[4], b[4];
                frag(a, v[0][c].x, v[0][c].y), frag(b, v[0][c].z, v[0][c].w);
#pragma unroll
                for (int n = 0; n < NT; n++) {
                    const uint4 u = xr[n][c * 4];
                    if (c == 0) mma0(c4[n], a, u.x, u.y, mq); else mma(c4[n], a, u.x, u.y);
                    mma(c4[n], b, u.z, u.w);
                }
            }
            const Sc a = sc_lo(s[0].x), h = sc_hi(s[0].y);
            if (real) {
#pragma unroll
                for (int j = 0; j + 1 < HOLD; j++) {
                    s[j] = s[j + 1];
#pragma unroll
                    for (int c = 0; c < 4; c++) v[j][c] = v[j + 1][c];
                }
                wp += 128, sp += 8;
                if (k + HOLD < ge) {
#pragma unroll
                    for (int c = 0; c < 4; c++) v[HOLD - 1][c] = ld_stream(wp + (HOLD - 1) * 128 + c * 32);
                    s[HOLD - 1] = sp[(HOLD - 1) * 8];
                    if (!q.help) ask_rows<NT>(xr, 2, sh.sink);   // and its activations: else every group makes four trips to L2, one behind the other
                }
            }
#pragma unroll
            for (int n = 0; n < NT; n++) {
                const float2 u = *reinterpret_cast<const float2*>(xs + n * 8);
                f[n][0] += term(c4[n][0], u.x, a), f[n][1] += term(c4[n][1], u.y, a), f[n][2] += term(c4[n][2], u.x, h), f[n][3] += term(c4[n][3], u.y, h);
                xr[n] += 16;
            }
            xs += x.ldt;
        }
        if (real && at) *at = 1 << 16;
        if (warp)
#pragma unroll
            for (int n = 0; n < NT; n++) sh.part[i][warp][n][lane] = make_uint4(f[n][0], f[n][1], f[n][2], f[n][3]);
        __syncthreads();
        if (real && tid == 0) clock_at(ck, 3, 0);
        if (warp) continue;
        const float g0 = m.grid[mt * 16 + g], g1 = m.grid[mt * 16 + g + 8];
#pragma unroll 1
        for (int k = 1; k < NW; k++)
#pragma unroll
            for (int n = 0; n < NT; n++) { const uint4 z = sh.part[i][k][n][lane]; f[n][0] += z.x, f[n][1] += z.y, f[n][2] += z.z, f[n][3] += z.w; }
#pragma unroll
        for (int n = 0; n < NT; n++)
#pragma unroll
            for (int e = 0; e < 2; e++) {
                const int row = 8 * n + 2 * t + e;
                if (row >= x.T) continue;
                const float z = a8_scale(top[row]);
                bf16* o = sh.out[i][row] + g;
                o[0] = __float2bfloat16(sum_out(f[n][e], g0, z)), o[8] = __float2bfloat16(sum_out(f[n][2 + e], g1, z));
            }
        __syncwarp();
        out(tile, sh.out[i][0], real, dry);
        if (real && tid == 0) clock_at(ck, 5, 0);
    }
}

// early_tiles for a product some of whose columns come later than the others (down behind h: step_travel.cuh). The warps of a tile take its groups in turn, in the order of their arrival; *flag says
// how many parts are there. A group's activations are asked for when its part is: L1 would keep what is not finished
template <int NT, class Out> DI void late_tiles(const Tiles& q, const Act& x, const Gate& gate, const Late& L, int block, EarlyShared<NT>& sh, char* scratch, const Out& out, int ck = 0) {
    constexpr int TILES = EarlyShared<NT>::TILES, NW = EarlyShared<NT>::WARPS, HOLD = 2;
    const Mat& m = q.m;
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, i = w / NW, warp = w % NW, tile = block * TILES + i;
    const int g = lane >> 2, t = lane & 3, G = m.K / GRP;
    volatile int* const flag = &sh.go;
    uint8_t* const order = reinterpret_cast<uint8_t*>(sh.sm);   // the group at each place (sm: only blocks with a row use it)
    static_assert(sizeof sh.sm >= UN_COLS, "places of the groups");
    if (tid == 0) *flag = 0;
    if (tid < NW) sh.done[tid] = 0;
    volatile int* const at_k = q.help && i == 0 && lane == 0 ? sh.done + warp : nullptr;   // who tells the helper how far this block is
    if (tid < G) {
        int c = 0;
#pragma unroll 1
        while (tid >= L.from[c + 1]) c++;
        order[tid] = (uint8_t)late_group(L, tid, c, block, q.blocks);
    }
    __syncthreads();
    if (w == TILES * NW) {                                   // the last warp waits at the gates
        __syncthreads();                                     // (the dry pass)
        if (q.help) {
            const Helper<NT> help(x, m.K, sh);
            int open = 0, part = 0, p = 0;                   // parts that are there; the part of place p, the next one to ask for
            long long c0 = clock64();
#pragma unroll 1
            while (open <= UN_REST || p < G) {
                if (open <= UN_REST) {                       // a look at the next gate, then a few groups: the look comes back behind what was asked for before it
                    unsigned v;
                    asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(v) : "l"(open ? L.rest + open - 1 : gate.n) : "memory");
                    if (__shfl_sync(0xffffffffu, v, 0) >= gate.need) {
                        if (lane == 0) { *flag = open + 1; if (open == 0) clock_at(ck, 2, 0); if (open == 1) clock_at(ck, 6, 0); if (open == UN_REST) clock_at(ck, 4, 0); }
                        open++, c0 = clock64();
                    } else if (clock64() - c0 > (1ll << 34)) __trap();   // (gate_wait)
                }
                const int end = min(min(G, help.upto() * NW), open > UN_REST ? G : p < NW ? NW : p + 2);
#pragma unroll 1
                for (; p < end; p++) {
#pragma unroll 1
                    while (p >= L.from[part + 1]) part++;
                    if (part >= open) break;
                    help.ask(order[p]);
                }
            }
        } else if (lane == 0) {
            gate_wait(gate), *flag = 1;
            clock_at(ck, 2, 0);
#pragma unroll 1
            for (int c = 0; c < UN_REST; c++) { gate_wait(Gate{L.rest + c, gate.need}), *flag = 2 + c; if (c == 0) clock_at(ck, 6, 0); }
            clock_at(ck, 4, 0);
        }
        __syncthreads();
        return;
    }
    if (tile >= m.N / 16) { __syncthreads(), __syncthreads(); return; }
    const int cnt = (G - warp + NW - 1) / NW;                // groups of this warp: places warp, warp + NW, ..
    auto col = [&](int n) { return (int)order[warp + n * NW]; };
    const uint4* const w0 = m.w + (size_t)tile * G * 128 + lane;
    const uint2* const s0 = m.sc + (size_t)tile * G * 8 + g;
    uint4 v[HOLD][4];
    uint2 s[HOLD];
#pragma unroll
    for (int j = 0; j < HOLD; j++) {
        s[j] = make_uint2(0, 0);
#pragma unroll
        for (int c = 0; c < 4; c++) v[j][c] = make_uint4(0, 0, 0, 0);
        if (j >= cnt) continue;
        const int at = col(j);
#pragma unroll
        for (int c = 0; c < 4; c++) v[j][c] = ld_stream(w0 + at * 128 + c * 32);
        s[j] = s0[at * 8];
    }
    const uint4 mq = make_uint4(MAGIC_BITS, MAGIC_BITS, MAGIC_BITS, MAGIC_BITS);
    char* const dry = scratch + i * 2048;
#pragma unroll 1
    for (int pass = 0; pass < 2; pass++) {
        const bool real = pass;
        if (real) {
            // further groups into L2, a load at a time, until the first gate opens
#pragma unroll 1
            for (int k = 2 * HOLD; k < 2 * min(q.deep + HOLD, cnt) && !*flag; k++) {
                uint32_t z;
                asm volatile("ld.global.u32 %0, [%1];" : "=r"(z) : "l"(reinterpret_cast<const char*>(m.w + ((size_t)tile * G + col(k >> 1)) * 128) + (k & 1) * 1024 + lane * 32));
                reinterpret_cast<volatile int*>(sh.sink)[lane] = (int)z;
            }
            while (!*flag) {}
        }
        const int8_t* const xq = real ? x.q : reinterpret_cast<const int8_t*>(scratch);
        const uint4* xr[NT];                                 // column 0
#pragma unroll
        for (int n = 0; n < NT; n++) xr[n] = reinterpret_cast<const uint4*>(xq + (size_t)(8 * n + g < x.T ? 8 * n + g : 0) * m.K) + t;
        const float* const xs = (real ? x.xs : reinterpret_cast<const float*>(scratch)) + 2 * t;
        const float* const top = real ? x.amax : reinterpret_cast<const float*>(scratch);
        uint32_t f[NT][4];
#pragma unroll
        for (int n = 0; n < NT; n++) f[n][0] = f[n][1] = f[n][2] = f[n][3] = sum_start(cnt);
        int asked = 0, part = 0;                             // groups whose activations are on order; the part of the next one to ask for
        const int end = real ? cnt : 1;
#pragma unroll 1
        for (int k = 0; k < end; k++) {
            if (real && q.help) {
                if (at_k) *at_k = k;
#pragma unroll 1
                while (warp + k * NW >= L.from[part + 1]) part++;
                while (*flag <= part) {}
            } else if (real) {
                // up to two groups ahead, as far as they are there; group k itself must be
#pragma unroll 1
                while (asked < min(cnt, k + 3)) {
                    const int p = warp + asked * NW;
#pragma unroll 1
                    while (p >= L.from[part + 1]) part++;
                    if (*flag <= part) { if (asked > k) break; while (*flag <= part) {} }
                    ask_rows<NT>(xr, col(asked), sh.sink);
                    asked++;
                }
            }
            const int at = col(k);
            uint32_t c4[NT][4];
#pragma unroll
            for (int c = 0; c < 4; c++) {
                uint32_t a[4], b[4];
                frag(a, v[0][c].x, v[0][c].y), frag(b, v[0][c].z, v[0][c].w);
#pragma unroll
                for (int n = 0; n < NT; n++) {
                    const uint4 u = xr[n][at * 16 + c * 4];
                    if (c == 0) mma0(c4[n], a, u.x, u.y, mq); else mma(c4[n], a, u.x, u.y);
                    mma(c4[n], b, u.z, u.w);
                }
            }
            const Sc a = sc_lo(s[0].x), h = sc_hi(s[0].y);
            if (real) {
#pragma unroll
                for (int j = 0; j + 1 < HOLD; j++) {
                    s[j] = s[j + 1];
#pragma unroll
                    for (int c = 0; c < 4; c++) v[j][c] = v[j + 1][c];
                }
                if (k + HOLD < cnt) {
                    const int to = col(k + HOLD);
#pragma unroll
                    for (int c = 0; c < 4; c++) v[HOLD - 1][c] = ld_stream(w0 + to * 128 + c * 32);
                    s[HOLD - 1] = s0[to * 8];
                }
            }
#pragma unroll
            for (int n = 0; n < NT; n++) {
                const float2 u = *reinterpret_cast<const float2*>(xs + (size_t)at * x.ldt + n * 8);
                f[n][0] += term(c4[n][0], u.x, a), f[n][1] += term(c4[n][1], u.y, a), f[n][2] += term(c4[n][2], u.x, h), f[n][3] += term(c4[n][3], u.y, h);
            }
        }
        if (real && at_k) *at_k = 1 << 16;
        if (warp)
#pragma unroll
            for (int n = 0; n < NT; n++) sh.part[i][warp][n][lane] = make_uint4(f[n][0], f[n][1], f[n][2], f[n][3]);
        __syncthreads();
        if (real && tid == 0) clock_at(ck, 3, 0);
        if (warp) continue;
        const float g0 = m.grid[tile * 16 + g], g1 = m.grid[tile * 16 + g + 8];
#pragma unroll 1
        for (int k = 1; k < NW; k++)
#pragma unroll
            for (int n = 0; n < NT; n++) { const uint4 z = sh.part[i][k][n][lane]; f[n][0] += z.x, f[n][1] += z.y, f[n][2] += z.z, f[n][3] += z.w; }
#pragma unroll
        for (int n = 0; n < NT; n++)
#pragma unroll
            for (int e = 0; e < 2; e++) {
                const int row = 8 * n + 2 * t + e;
                if (row >= x.T) continue;
                const float z = a8_scale(top[row]);
                bf16* o = sh.out[i][row] + g;
                o[0] = __float2bfloat16(sum_out(f[n][e], g0, z)), o[8] = __float2bfloat16(sum_out(f[n][2 + e], g1, z));
            }
        __syncwarp();
        out(tile, sh.out[i][0], real, dry);
        if (real && tid == 0) clock_at(ck, 5, 0);
    }
}
}  // namespace gl
