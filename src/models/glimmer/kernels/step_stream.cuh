// The products of a gathered step of 17 to 32 rows. A launch is a list of jobs, a product each with the work on its input rows in front of it, for ONE long-lived block of 16 warps on every SM.
//
// What bounds such a kernel is not DRAM's rate but the chain of instructions that one warp goes through for a load: waits, addresses, copies, barriers, one behind the other, 0.3 to 0.9 us. A
// form in which every warp walks through every small stage has only one such chain at a time and cannot catch up (kernels/prefill_products.cuh, early_units). Here every warp has its own:
//
//   warps 0 to 12    warp w has tile w % n of the unit in turn and every c-th group of 256 columns from w / n on. It loads its own weights, D groups ahead, into its own part of shared memory and
//                    waits for nobody there. In the first T blocks they first do a row of the input: gathered from the cards, norm, INT8 (step_stream.cuh); their first D groups are on the way then
//   warps 13 to 15   the activations: a group each in turn, all rows, into a ring of A groups in shared memory
//
// unit = 0: a block has whole rows of the matrix (tiles of its own, all columns): no sum leaves the SM. With units several blocks share one: a block that does not have a unit's first column
// leaves its sums in memory; the one that has it is at the end of its stretch then, waits for them word by word (EMPTYS: not there yet), adds, scales, sends. No fence and no counter: a fence
// waits for every load of its thread.
//
// Who waits for whom: rows for words of other cards, blocks for the rows of their card (gate), a unit's last block for the other pieces. All of them come from jobs that began before, or from
// blocks of this launch, which are all on the card (one to an SM). So nothing waits in a circle, however late a card is; a word that never comes is a trap after 10 s.
// Two sets of gates and sums take turns. A gate is set back by block 0 in the next job, when the words of its own row have arrived: then every tile of the job before has been sent, and every block
// that has a tile has passed the gate; blocks without one do not look at it.
// arch: public (kernel benches in tools/glimmer)
#pragma once
#include "../step_plan.h"
#include "step_clocks.cuh"
#include "exchange.cuh"
#include "step_early.cuh"
#include "step_norm.cuh"
#include "step_travel.cuh"

namespace gl {

constexpr int SR_JOBS = 4;
constexpr int H_ROWS = 64;                                    // rows of the words of h: [tile of 8 columns][row][16 bytes], a warp's store is contiguous
enum { ROWS_THERE, ROWS_GATHER, ROWS_NORM, ROWS_H };          // what the first blocks do: nothing; the attention's columns; residual and norm; the FFN's 19,968 columns
enum { TO_WORDS, TO_ROWS, TO_H };                             // columns as words to all cards (o, down); as rows of this card; gate_up
struct SyncSet { unsigned gate, ended, rest[UN_REST]; };      // rows that are ready; blocks that have sent their columns; rows whose part c of the late columns is ready
struct StreamJob {
    Mat m;                                                    // N = 0: rows only
    int waves, before, to;
    int late, upto[UN_REST + 1];                              // ROWS_H: groups of columns that come behind the first gate (0: all are there); how many are there at the first gate, with each part
    Wave w[SR_WAVES];
    UnitShape shape;                                          // how the blocks share it (step_plan.h)
    Int8Rows x;                                               // input rows
    SyncSet *sync, *last;                                     // of this job; of the one before, to be set back (null: none)
    uint4* sums;                                              // sums of pieces, EMPTYS where there is none: unit_sums_bytes()
    // rows. in: their words. own: this card's columns of them in device memory, in the same places (P2P: in.in)
    Link in, h8, top;                                         // ROWS_H: h8, top: the columns that travel as INT8, the largest values
    char* own;
    const bf16* ao;                                           // ROWS_GATHER: this card's columns as rows
    int split[NG_MAX];                                        // ROWS_H: units of 16 columns: card g's columns before split[g] travel as bf16
    float* h; const int* sel; const float *wpost, *wpre; Steer st; int layer;   // ROWS_NORM, as in k_residual
    // columns
    Link out; char* own_out; int at;                          // at: this card's first unit of 16 columns (TO_H: of 8)
    bf16* y; int ldy;
};
struct Stream {
    int T;                                                    // rows
    int far, hold;                                            // groups of every warp into L2 behind them; staging waits for the job before (1; every block must have a share of every product)
    int space;                                                // pace of a row of h on its way to the other cards (travel_send); 0: as fast as it goes
    int flight;                                               // who asks for the first groups of weights, and how many are on their way (layer_job)
    unsigned stall;                                           // tests: blocks are late at random, 0: none
    unsigned lead;                                            // bench: ROWS_THERE opens the gate, ROWS_NORM looks for words after so many cycles
    char* scratch;                                            // [T][EARLY_DRY] for dry passes
    Late order;                                               // of the groups of columns, for the ROWS_H job with late columns
    StreamJob job[SR_JOBS];
};
static_assert(sizeof(Stream) <= 4096, "kernel parameters");

// v, in a way that hides where it comes from: what is computed from it stays where it stands, instead of waiting in registers in front of a loop
DI int stay(int v) { int r; asm volatile("mov.b32 %0, %1;" : "=r"(r) : "r"(v)); return r; }

// Thread g of a tile's 8 row groups has word q of 8 rows; afterwards it has all 8 words of row g. Lanes 4 apart, same t
DI void turn8(uint32_t (&w)[8]) {
    const int g = (threadIdx.x & 31) >> 2;
#pragma unroll
    for (int b = 4; b; b >>= 1) {
        const bool hi = g & b;
#pragma unroll
        for (int q = 0; q < 8; q++) {
            if (q & b) continue;
            const uint32_t r = __shfl_xor_sync(0xffffffffu, hi ? w[q] : w[q | b], b * 4);
            if (hi) w[q] = r; else w[q | b] = r;
        }
    }
}
// 8 columns (a) and the 8 behind them (b) of row `row` = 32 k + 8 (g / 2) + 2 t + g % 2 of tile `tile` (place in the output), by a warp
DI void stream_send(const StreamJob& J, int tile, int row, int T, uint4 a, uint4 b, bool travels) {
    const int lane = threadIdx.x & 31;
    if (J.to == TO_ROWS) {
        if (row >= T) return;
        uint4* y = reinterpret_cast<uint4*>(J.y + (size_t)row * J.ldy + tile * 16);
        y[0] = a, y[1] = b;
        return;
    }
    a = make_uint4(filled(a.x), filled(a.y), filled(a.z), filled(a.w)), b = make_uint4(filled(b.x), filled(b.y), filled(b.z), filled(b.w));
    const Link& l = J.out;
    auto put = [&](size_t at, const uint4& v) {
        if (travels && l.host) st4v(l.out[l.rank] + at, v), st4v(l.old + at, make_uint4(EMPTY16, EMPTY16, EMPTY16, EMPTY16));
        else if (travels)
#pragma unroll
            for (int g = 0; g < NG_MAX; g++) if (g < l.ng && g != l.rank && l.out[g]) st4v(l.out[g] + at, v);
        st4v(J.own_out + at, v);
    };
    if (J.to == TO_H) { if (row < T) put(((size_t)(J.at + tile) * H_ROWS + row) * 16, a); return; }
    // [unit][row][32 bytes]: threads 16 lanes apart have rows 16 apart: they swap halves, then a store is 512 contiguous bytes
    const bool hi = lane & 16;
    const uint4 v = hi ? a : b;
    const uint4 r = make_uint4(__shfl_xor_sync(0xffffffffu, v.x, 16), __shfl_xor_sync(0xffffffffu, v.y, 16), __shfl_xor_sync(0xffffffffu, v.z, 16), __shfl_xor_sync(0xffffffffu, v.w, 16));
    const int low = row & ~16;
    const size_t at = ((size_t)(J.at + tile) * X_ROWS + low) * 32 + (hi ? 16 : 0);
    if (low < T) put(at, hi ? r : a);
    if (low + 16 < T) put(at + 16 * 32, hi ? b : r);
}

DI int lds1b(unsigned a) { unsigned v; asm volatile("ld.shared.u8 %0, [%1];" : "=r"(v) : "r"(a)); return (int)v; }

// ---- a row of a job's input, by the first 416 threads of a block. Then it counts at the gate
DI void stream_reset(const StreamJob& J, int row) {           // by block 0, behind the words of its row, in front of the gate
    if (row || !J.last) return;
    if (threadIdx.x == 0) J.last->gate = 0, J.last->rest[0] = J.last->rest[1] = J.last->rest[2] = J.last->rest[3] = 0, J.sync->ended = 0;   // (`ended`: the loaders of this job looked at the other set, those of the job behind it look at this one)
}
DI void stream_ready(const StreamJob& J) {
    __threadfence();
    row_sync<SR_ROW>();
    if (threadIdx.x == 0 && J.m.N) atomicAdd(&J.sync->gate, 1u);
}
template <bool STEER> DI void stream_norm(const StreamJob& J, int row, int T, float* sm, char* scratch, int kind, unsigned lead) {   // as half_residual
    const int tid = stay(threadIdx.x);
    float x[16], post[16], pre[16];
    float* hr = J.h + (size_t)(J.sel ? J.sel[row] : row) * HID;
    ld16(hr, x), ld16(J.wpost, post), ld16(J.wpre, pre);
    const bool here = mine(J.in, tid);
    const size_t at = (size_t)(tid * X_ROWS + row) * 32;
    char* const in = (here ? J.own : J.in.in) + at;
    const Int8Rows dry{reinterpret_cast<int8_t*>(scratch), reinterpret_cast<float*>(scratch) + 4096, reinterpret_cast<float*>(scratch) + 8192, 1};
#pragma unroll 1
    for (int pass = 0; pass < 2; pass++) {                    // a dry pass first: the code is in the SM's caches when the words come
        const bool real = pass;
        if (real && lead) { const unsigned c0 = (unsigned)clock(); while ((unsigned)clock() - c0 < lead) {} }   // (bench)
        const char* const from = real || !J.in.host ? in : J.own + at;   // (host memory: not a poll before it is time)
        uint4 a = ld4v(from), b = ld4v(from + 16);
        for (Patience wait; real; wait()) {
            const bool u = arrived(a, EMPTY16), v = arrived(b, EMPTY16);
            if (u && v) break;
            if (!u) a = ld4v(in);
            if (!v) b = ld4v(in + 16);
        }
        if (real && passed(J.in, tid)) st4v(J.in.pass + at, a), st4v(J.in.pass + at + 16, b);
        if (real && tid == 0) clock_at(kind, 0, T);
        float n[16];
#pragma unroll
        for (int i = 0; i < 16; i++) n[i] = x[i];
        add_row<SR_ROW>(n, a, b, post, sm);
        if (STEER && J.st.row) steer_row<SR_ROW>(n, J.st, row, J.layer, sm);
#pragma unroll
        for (int i = 0; i < 16; i++) x[i] = real ? n[i] : x[i];
        norm_row<SR_ROW>(n, pre, real ? J.x : dry, real ? row : 0, sm);
        if (real) { stream_reset(J, row), stream_ready(J); if (tid == 0) clock_at(kind, 1, T); }   // (behind the barriers of the sums: everybody's words are here)
    }
    // what nobody waits for: the residual row, the words back to EMPTY (host memory: by their sender)
    st16(hr, x);
    if (here || !J.in.host) { const uint4 e = make_uint4(EMPTY16, EMPTY16, EMPTY16, EMPTY16); st4v(in, e), st4v(in + 16, e); }
}
// How fast stores leave for the other cards: bytes a tick of the SMs' clock, both halves of the answer in the unit in which travel_send waits. As many blocks as a step has rows, every one 512
// contiguous bytes a warp to each of two places. First some ms of nothing: a card that has been idle counts slower ticks. ticks: of the slowest block, its stores through the link
constexpr int PACE_BLOCKS = 24, PACE_ROUNDS = 24;
__global__ void __launch_bounds__(416) k_link_rate(char* __restrict__ a, char* __restrict__ b, char* __restrict__ c, long long warm, long long* ticks) {
    const long long c0 = clock64();
    while (clock64() - c0 < warm) {}
    __syncthreads();
    const long long c1 = clock64();
    const size_t at = ((size_t)blockIdx.x * 416 + threadIdx.x) * 16;
#pragma unroll 1
    for (int i = 0; i < PACE_ROUNDS; i++) {
        const uint4 v = make_uint4(i, 0, 0, 0);
        if (a) st4v(a + at, v);
        if (b) st4v(b + at, v);
        if (c) st4v(c + at, v);
    }
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) atomicMax(ticks, clock64() - c1);
}
// What the warps without a tile do for a row of h whose other columns come late
DI void stream_h_idle(const StreamJob& J, int row, int T, int space) {
    const int w = (stay(threadIdx.x) >> 5) - UN_IDLE;
    if (w >= UN_SEND && w < UN_SEND + UN_REST) travel_rest(J.h8, J.split, J.x, J.sync->rest, row, w - UN_SEND);
    else if (w >= 0 && w < UN_SEND) travel_send(J.h8, J.split, J.x, row, T, w, space);
}
// 48 x 416 columns. This card's own ones, and those of the other cards before split, are bf16 words [tile of 8 columns][row]; every card rounds them itself with the row's largest value
DI void stream_h(const StreamJob& J, int row, int T, float* sm, int kind) {
    static_assert(UN_REST == 4, "stream_reset");
    const int tid = stay(threadIdx.x);
    const Link &l = J.h8, &m = J.top;
    const size_t base = (size_t)row * FFN;
    uint4 a[3], b[3];
    bool own[3], wide[3];
    auto at = [&](int j) { return J.own + ((size_t)j * 2 * H_ROWS + row) * 16; };
#pragma unroll
    for (int i = 0; i < 3; i++) {
        const int j = stay(tid) + i * SR_ROW;
        own[i] = mine(l, j), wide[i] = own[i];
#pragma unroll
        for (int g = 0; g < NG_MAX; g++) if (g < l.ng && j >= l.at[g] && j < J.split[g]) wide[i] = true;
        a[i] = b[i] = make_uint4(0, 0, 0, 0);
        if (wide[i]) a[i] = ld4v(at(j)), b[i] = ld4v(at(j) + H_ROWS * 16);
    }
    float v = 0.f;                                            // the largest of this card's columns
#pragma unroll
    for (int i = 0; i < 3; i++) {
        if (!wide[i]) continue;
        char* const from = at(stay(tid) + i * SR_ROW);
        for (Patience wait;; wait()) {
            const bool p = arrived(a[i], EMPTY16), q = arrived(b[i], EMPTY16);
            if (p && q) break;
            if (!p) a[i] = ld4v(from);
            if (!q) b[i] = ld4v(from + H_ROWS * 16);
        }
        if (!own[i]) continue;
        const uint32_t w[8] = {a[i].x, a[i].y, a[i].z, a[i].w, b[i].x, b[i].y, b[i].z, b[i].w};
#pragma unroll
        for (int k = 0; k < 8; k++) { const float2 f = b2(w[k]); v = fmaxf(v, fmaxf(fabsf(f.x), fabsf(f.y))); }
    }
    v = row_max<SR_ROW>(v, sm);
    row_sync<SR_ROW>();                                       // (sm is used again)
    if (tid == 0) {                                           // the largest values of the other cards, as in quant8_row
        const size_t r = (size_t)row * NG_MAX * 4;
        const uint32_t mine_ = __float_as_uint(v);
        if (m.host) st1v(m.out[m.rank] + r + m.rank * 4, mine_);
        else for (int g = 0; g < m.ng; g++) if (g != m.rank && m.out[g]) st1v(m.out[g] + r + m.rank * 4, mine_);
        for (int g = 0; g < m.ng; g++) {
            if (g == m.rank) continue;
            char* p = m.in + r + g * 4;
            uint32_t w = ld1v(p);
            for (Patience wait; w == EMPTY16; w = ld1v(p)) wait();
            if (m.pass && g == m.from) st1v(m.pass + r + g * 4, w);
            if (!m.host) st1v(p, EMPTY16);
            v = fmaxf(v, __uint_as_float(w));
        }
        if (m.host) st1v(m.old + r + m.rank * 4, EMPTY16);
        J.x.amax[row] = v, sm[0] = v;
        clock_at(kind, 0, T);
    }
    row_sync<SR_ROW>();
    const float inv = 1.f / a8_scale(sm[0]);
    uint4 q[3];
    int sum[3] = {0, 0, 0};
#pragma unroll
    for (int i = 0; i < 3; i++) {
        const int j = stay(tid) + i * SR_ROW;
        q[i] = make_uint4(0, 0, 0, 0);
        if (wide[i]) q[i] = to8(a[i], b[i], inv, sum[i]);
        q[i] = turned(q[i]);
        if (own[i] && j >= J.split[l.rank] && !J.late) send4(l, base + j * 16, q[i]), clear4(l, base + j * 16, EMPTY8);   // (late: travel_send)
    }
#pragma unroll
    for (int i = 0; i < 3; i++) {
        const int j = stay(tid) + i * SR_ROW;
        if (!wide[i] && !J.late) {
            char* const p = l.in + base + j * 16;
            q[i] = ld4v(p);
            for (Patience wait; !arrived(q[i], EMPTY8); q[i] = ld4v(p)) wait();
            if (passed(l, j)) st4v(l.pass + base + j * 16, q[i]);
            if (!l.host) st4v(p, make_uint4(EMPTY8, EMPTY8, EMPTY8, EMPTY8));
            sum[i] = sum16(q[i]);
        }
        // (a group of columns is near or not as a whole, so the 16 lanes that add its values are of one mind; the other half of the warp takes part in what they exchange)
        put_turned(wide[i] || !J.late, q[i], sum[i], j, row, FFN, J.x.q, J.x.xs, J.x.lds);
    }
    row_sync<SR_ROW>();
    stream_reset(J, row), stream_ready(J);
    if (tid == 0) clock_at(kind, 1, T);
    const uint4 e = make_uint4(EMPTY16, EMPTY16, EMPTY16, EMPTY16);
#pragma unroll
    for (int i = 0; i < 3; i++) if (wide[i]) { char* const p = at(stay(tid) + i * SR_ROW); st4v(p, e), st4v(p + H_ROWS * 16, e); }
}

constexpr int UN_ORDER = UN_FIX - 128 - UN_COLS;              // place of the order of the groups in shared memory

// The weights of one warp: its groups in order, over units and waves, D of them on their way. Where there is no tile it loads zeros, so that all warps keep step
struct UnitLoad {
    int v, k, len, gr, tile, tiles;                          // wave; place in the stretch, its length; the group's place in the order; tile in the wave, how many there are (own rows: up to the block's last)
    int c, unit;                                             // of the shape: what is read from a launch's list of jobs by number costs a trip, and this runs for every group
    const uint4* w; const uint2* sc;                         // this tile, column 0
    unsigned at, ring, end;                                  // places in shared memory
    bool more;
    DI void wave(const StreamJob& J, int G, int i, int b) {  // to the stretch of wave v, k groups from its start
        const int lane = threadIdx.x & 31, B = gridDim.x;
#pragma unroll 1
        for (more = false; v < J.waves; v++) {
            const Wave x = J.w[v];
            const Stretch S(x, v, unit, G, b, B);
            len = S.e - S.s;
            if (k < len) {
                const int at = S.s + k, u = unit ? at / G : 0;
                gr = at % G, tile = S.tile + u * unit + i, tiles = unit ? x.tiles : Stretch::cut(x.tiles, b + 1, B, v);
                w = J.m.w + (size_t)(x.tile0 + tile) * G * 128 + lane, sc = J.m.sc + (size_t)(x.tile0 + tile) * G * 8 + (lane & 3) * 2, more = true;
                return;
            }
            k -= len;
        }
    }
    DI void next(const StreamJob& J, int G, int i, int b, unsigned junk) {   // a group, as a group of copies of its own
        const int lane = threadIdx.x & 31;
        if (more) {
            const bool ok = tile < tiles;                    // (else nothing is read, zeros are written)
            const int col = lds1b(junk + (UN_ORDER - 16) + gr);
            const uint4* s = w + col * 128;
            const unsigned d = at + lane * 16;
            cp16(d, s, ok), cp16(d + 512, s + 32, ok), cp16(d + 1024, s + 64, ok), cp16(d + 1536, s + 96, ok);
            cp16(lane < 4 ? at + 2048 + lane * 16 : junk + (lane & 7) * 16, sc + col * 8, ok);   // no branch: the two halves of a warp would each close the group of copies, and it counts them by warp
            k += c, gr += c;
            if (gr >= G) gr -= G, tile += unit, w += (size_t)unit * G * 128, sc += (size_t)unit * G * 8;
            if (__builtin_expect(k >= len, 0)) k -= len, v++, wave(J, G, i, b);
        }
        cp_commit();
        if ((at += UN_RING) == end) at = ring;
    }
    DI void far(unsigned junk) {                             // a group into L2: half of every 32 bytes to a place that nobody reads
        const int lane = threadIdx.x & 31;
        const uint4* s = w - lane + lds1b(junk + (UN_ORDER - 16) + gr) * 128 + lane * 2;
        const bool ok = more && tile < tiles;
        cp16(junk + (lane & 7) * 16, ok ? s : w, ok), cp16(junk + (lane & 7) * 16, ok ? s + 64 : w, ok);
        cp_commit();
    }
};

// One job of a launch. KIND: what its rows need (ROWS_..). Every job of a layer has code of its own: with one piece of code for all four, their parts would share the registers (400 bytes on
// the stack, 1.6 us a product) and be read from the list by number (0.9 us)
template <int NT, bool STEER, int KIND> DI void layer_job(const Stream& p, const StreamJob& J, int jn, char* sm) {
    const unsigned s0 = sma(sm);
    const int B = gridDim.x, T = p.T;
    volatile int* const flag = reinterpret_cast<int*>(sm);    // the job whose gate is open; whose scales are there
    float* const rowf = reinterpret_cast<float*>(sm + UN_FIX - 128);
    auto wait = [&](unsigned a, unsigned parity) {
        uint32_t ok;
        do { asm volatile("{ .reg .pred p; mbarrier.test_wait.parity.shared.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }" : "=r"(ok) : "r"(a), "r"(parity) : "memory"); } while (!ok);
    };
    // ---- a row of a job's input, by the first 13 warps of the first T blocks
    auto row_work = [&]() {
        const int tid = stay(threadIdx.x), b = stay(blockIdx.x);
        if (b >= T || tid >= SR_ROW) return;
        if (KIND == ROWS_NORM) stream_norm<STEER>(J, b, T, rowf, p.scratch + (size_t)b * EARLY_DRY, jn, p.lead);
        else if (KIND == ROWS_H) stream_h(J, b, T, rowf, jn);
        else {
            if (KIND == ROWS_GATHER) { if (tid < 256) gather_row<256>(J.ao, 4096, J.in, J.x.q, J.x.xs, J.x.lds, J.x.amax, b, rowf); }
            else if (b == 0 && p.lead) { const unsigned c0 = (unsigned)clock(); while ((unsigned)clock() - c0 < p.lead) {} }   // (bench: rows that are there count from then on)
            row_sync<SR_ROW>();
            stream_reset(J, b), stream_ready(J);
        }
    };
    const int tid = stay(threadIdx.x), b0 = stay(blockIdx.x);
    if (p.stall) {                                            // tests: this block is late, up to 0.3 ms
        uint32_t r = (p.stall + b0 * 2654435761u + jn * 40503u + (tid >= SR_ROW ? 77u : 0u)) * 2246822519u;
        r ^= r >> 15, r *= 3266489917u, r ^= r >> 13;
        if (r % 7 == 0) { const long long c0 = clock64(); while (clock64() - c0 < (long long)((r >> 4) % 500000u)) {} }
    }
    const UnitShape O = J.shape;                             // (by value: see UnitLoad)
    const int G = J.m.K / GRP, D = O.D, tag = jn + 1;
    int have = 0;                                             // groups of this block in the job
    if (J.m.N)
#pragma unroll 1
        for (int v = 0; v < J.waves; v++) { const Stretch S(J.w[v], v, O.unit, G, b0, B); have += S.e - S.s; }
    if (KIND == ROWS_H && J.late) {                           // (behind the barrier below; a block without a tile needs it for the late columns of its row)
        __syncthreads();
        if (tid < G) {
            int c = 0;
#pragma unroll 1
            while (tid >= p.order.from[c + 1]) c++;
            sm[UN_ORDER + tid] = (char)late_group(p.order, tid, c, b0, B);
        }
    }
    if (!have) {                                              // (it does not look at the gates either: nobody would know when they may be set back)
        row_work();
        if (KIND == ROWS_H && J.late && b0 < T) { __syncthreads(); stream_h_idle(J, b0, T, p.space); }
        if (p.hold && tid == 0) atomicAdd(&J.sync->ended, 1u);
        return;
    }
    const unsigned junk = s0 + 16, bar = s0 + 144, scale = bar + UN_A * 16, sums = s0 + UN_FIX, act = sums + O.sums;
    __syncthreads();                                          // everybody is through with the shared memory of the job before
    if (!(KIND == ROWS_H && J.late) && tid < G) sm[UN_ORDER + (O.unit ? tid : (tid + G - b0 * G / B) % G)] = (char)tid;   // every SM begins at another group: the activations of a group have one home in L2
    if (tid == 0) flag[2] = 0;                                // loading warps that are through with the first groups
    if (tid == 0)
#pragma unroll 1
        for (int i = 0; i < O.A; i++) {
            asm volatile("mbarrier.init.shared.b64 [%0], %1;" ::"r"(bar + i * 16), "r"(32) : "memory");
            asm volatile("mbarrier.init.shared.b64 [%0], %1;" ::"r"(bar + i * 16 + 8), "r"(O.n) : "memory");
        }
    if (O.sums)
#pragma unroll 1
        for (int i = tid; i < O.n * NT * 32; i += SR_TH) *reinterpret_cast<uint4*>(sm + UN_FIX + i * 16) = make_uint4(0, 0, 0, 0);
    __syncthreads();
    // ---- the first D groups on their way, then the row, then the gate. What follows from the numbers of thread and block is computed again behind it (stay): else it would live through the row's
    // work, and there are no registers for both
    auto loader = [&](UnitLoad& L, int warp_, int b_, int from) {
        const int w = warp_ % O.n, q = warp_ / O.n;
        L.c = O.c, L.unit = O.unit, L.v = 0, L.k = q + from * O.c, L.ring = act + O.A * O.act + warp_ * O.D * UN_RING, L.end = L.ring + O.D * UN_RING, L.at = L.ring, L.more = false;
        if (q < O.c) L.wave(J, G, w, b_);
    };
    // Who asks for the first D groups: the multiplying warps, all at once (flight 0): 5 MB in front of the words and rows of the other loads then; or the warps for the activations, which have
    // nothing to do yet: `flight` groups each on their way, until the gate opens
    const bool brings = tid >= UN_W * 32;                     // activations
    if (brings) {
        // Staging takes DRAM from the SMs that still multiply the job before, and all cards wait for the last of them: `hold`: not before everybody is through
        if (p.hold && jn && J.last) while (*static_cast<const volatile unsigned*>(&J.last->ended) < (unsigned)B) {}
        __syncwarp();
        if (p.flight) {
            const int all = O.n * O.c, mine = (tid >> 5) - UN_W;
#pragma unroll 1
            for (int j = mine; j < all * O.D; j += UN_L) {
                const int w = j % all, k = j / all;
                if (flag[0] != tag) { if (p.flight == 1) cp_wait<0>(); else if (p.flight == 2) cp_wait<1>(); else if (p.flight == 3) cp_wait<2>(); else cp_wait<3>(); }
                __syncwarp();
                UnitLoad L;
                loader(L, w, b0, k);
                L.at = L.ring + k * UN_RING;
                L.next(J, G, w % O.n, b0, junk);
            }
            cp_wait<0>();
            __threadfence_block();
            __syncwarp();
            if ((tid & 31) == 0) atomicAdd(const_cast<int*>(flag) + 2, 1);
            // the next `far` groups of every warp into L2, as long as the gate is closed
#pragma unroll 1
            for (int j = all * O.D + mine; j < all * (O.D + p.far); j += UN_L) {
                int open = flag[0] == tag;                   // (the warp stays in one piece)
                open = __shfl_sync(0xffffffffu, open, 0);
                if (open) break;
                if (p.flight == 1) cp_wait<0>(); else if (p.flight == 2) cp_wait<1>(); else if (p.flight == 3) cp_wait<2>(); else cp_wait<3>();
                UnitLoad L;
                loader(L, j % all, b0, j / all);
                L.far(junk);
            }
        }
    } else {
        if (!p.flight) {
            UnitLoad L;
            const int warp = tid >> 5;
            loader(L, warp, b0, 0);
            if (warp / O.n < O.c)
#pragma unroll 1
                for (int k = 0; k < O.D; k++) L.next(J, G, warp % O.n, b0, junk);
        }
        if (tid == 0) clock_at(jn, 6, T);
        row_work();
        // columns that come late: by warps without a tile, while the others multiply what is there. As soon as the card's own columns of THIS row are INT8
        if (KIND == ROWS_H && J.late) { const int b = stay(blockIdx.x); if (b < T) stream_h_idle(J, b, T, p.space); }
        if (tid == 0) { gate_wait(Gate{&J.sync->gate, (unsigned)T}); flag[0] = tag; clock_at(jn, 2, T); }
        else while (flag[0] != tag) {}
        if (p.flight) while (flag[2] != UN_L) {}
        __syncwarp();                                        // (groups of copies are counted by warp: it must be in one piece)
    }
    if (!brings) {
    const int me = stay(threadIdx.x), warp = me >> 5, lane = me & 31, g = lane >> 2, t = lane & 3, b = stay(blockIdx.x), i = warp % O.n, q = warp / O.n, step_t = O.unit;
    const bool work = q < O.c;
    UnitLoad L;
    loader(L, warp, b, O.D);
    // ---- products
    const uint4 mq = make_uint4(MAGIC_BITS, MAGIC_BITS, MAGIC_BITS, MAGIC_BITS);
    unsigned at = L.ring, xa = act;
    int slot = q, round = 0, k = q;                          // of the activations; groups of the segment before this team's next one
    xa += q * O.act;
#pragma unroll 1
    for (int v = 0; v < J.waves; v++) {
        const Wave w = J.w[v];
        const Stretch S(w, v, O.unit, G, b, B);
        const int tiles = O.unit ? w.tiles : Stretch::cut(w.tiles, b + 1, B, v);
#pragma unroll 1
        for (int s = S.s; s < S.e;) {                        // a segment: the block's groups of a unit
            const int u = O.unit ? s / G : 0, g0 = s - u * G, end = min(S.e, (u + 1) * G), len = end - s, tile = S.tile + u * step_t + i;
            const bool last = end == S.e && v + 1 == J.waves;
            uint32_t f[NT][4];
#pragma unroll
            for (int a = 0; a < NT; a++) f[a][0] = f[a][1] = f[a][2] = f[a][3] = 0u;
            int terms = 0;
            float r0 = 0.f, r1 = 0.f;                        // the tile's row grids, asked for now: nobody waits for them until the end
            if (q == 0 && tile < tiles) asm volatile("ld.global.f32 %0, [%2];\n\tld.global.f32 %1, [%2+32];" : "=f"(r0), "=f"(r1) : "l"(J.m.grid + (w.tile0 + tile) * 16 + g));
            if (work) {
#pragma unroll 1
                for (; k < len; k += O.c) {
                    uint4 wv[4];
                    // the oldest group has landed: D - 1 later ones may be on their way (a number in the instruction)
                    if (D == 2) cp_wait<1>(); else if (D == 3) cp_wait<2>(); else if (D == 4) cp_wait<3>(); else if (D == 5) cp_wait<4>(); else if (D == 6) cp_wait<5>(); else cp_wait<0>();
#pragma unroll
                    for (int h = 0; h < 4; h++) wv[h] = lds4(at + h * 512 + lane * 16);
                    const uint2 z = lds2(at + 2048 + g * 8);
                    if ((at += UN_RING) == L.end) at = L.ring;
                    L.next(J, G, i, b, junk);
                    wait(bar + slot * 16, round & 1);
                    const Sc a0 = sc_lo(z.x), a1 = sc_hi(z.y);
                    uint32_t c[NT][4];
#pragma unroll
                    for (int h = 0; h < 4; h++) {
                        uint32_t x[4], y[4];
                        frag(x, wv[h].x, wv[h].y), frag(y, wv[h].z, wv[h].w);
#pragma unroll
                        for (int a = 0; a < NT; a++) {
                            const uint4 r = lds4(xa + a * 2048 + h * 512 + lane * 16);
                            if (h == 0) mma0(c[a], x, r.x, r.y, mq); else mma(c[a], x, r.x, r.y);
                            mma(c[a], y, r.z, r.w);
                        }
                    }
#pragma unroll
                    for (int a = 0; a < NT; a++) {
                        const uint2 e = lds2(xa + NT * 2048 + 2 * t * 4 + a * 32);
                        const float v0 = __uint_as_float(e.x), v1 = __uint_as_float(e.y);
                        uint32_t (&o)[4] = f[a];
                        o[0] += term(c[a][0], v0, a0), o[1] += term(c[a][1], v1, a0), o[2] += term(c[a][2], v0, a1), o[3] += term(c[a][3], v1, a1);
                    }
                    {
                        if (lane == 0) { unsigned long long e; asm volatile("mbarrier.arrive.shared.b64 %0, [%1];" : "=l"(e) : "r"(bar + slot * 16 + 8) : "memory"); }
                        __syncwarp();
                        slot += O.c, xa += O.c * O.act, terms++;
                        if (slot >= O.A) slot -= O.A, round++, xa -= O.A * O.act;
                    }
                }
                k -= len;
            }
            s = end;
            if (me == 0) clock_at(jn, 3 + v, T);
            const uint32_t st = sum_start(terms);
#pragma unroll
            for (int a = 0; a < NT; a++) f[a][0] += st, f[a][1] += st, f[a][2] += st, f[a][3] += st;
            if (O.c > 1) {
                const unsigned to = sums + (i * NT * 32 + lane) * 16;
                if (work)
#pragma unroll
                    for (int a = 0; a < NT; a++)
#pragma unroll
                        for (int e = 0; e < 4; e++) asm volatile("red.shared.add.u32 [%0], %1;" ::"r"(to + a * 512 + e * 4), "r"(f[a][e]) : "memory");
                row_sync<SR_ROW>();
                if (q == 0)
#pragma unroll
                    for (int a = 0; a < NT; a++) {
                        const uint4 z = lds4(to + a * 512);
                        f[a][0] = z.x, f[a][1] = z.y, f[a][2] = z.z, f[a][3] = z.w;
                        *reinterpret_cast<uint4*>(sm + (to - s0) + a * 512) = make_uint4(0, 0, 0, 0);
                    }
                if (!last) row_sync<SR_ROW>();               // (the place is used again)
            }
            if (!q && tile < tiles) [&] {
            // sums of a piece: [wave][block][tile of the unit][row group][lane]
            uint4* const out = J.sums + (((size_t)(v * B + b) * O.n + i) * NT) * 32 + lane;
            if (O.unit && g0) {                      // not the unit's first column: its sums go to the block that has it
#pragma unroll
                for (int a = 0; a < NT; a++) st4v(reinterpret_cast<char*>(out + a * 32), make_uint4(f[a][0], f[a][1], f[a][2], f[a][3]));
                return;
            }
            while (flag[1] != tag) {}
            if (O.unit && len < G) {                 // the pieces behind this one
                const int total = (w.tiles + O.unit - 1) / O.unit * G;
                uint4* in = out;
#pragma unroll 1
                for (int j = b + 1; j < B; j++) {
                    const int from = Stretch::cut(total, j, B, v);
                    if (from >= (u + 1) * G) break;
                    in += (size_t)O.n * NT * 32;
                    if (from == Stretch::cut(total, j + 1, B, v)) continue;   // (nothing comes from there)
                    uint4 y[NT];
#pragma unroll
                    for (int a = 0; a < NT; a++) y[a] = ld4v(reinterpret_cast<const char*>(in + a * 32));
#pragma unroll
                    for (int a = 0; a < NT; a++) {
                        for (Patience wt; !arrived(y[a], EMPTYS); y[a] = ld4v(reinterpret_cast<const char*>(in + a * 32))) wt();
                        f[a][0] += y[a].x, f[a][1] += y[a].y, f[a][2] += y[a].z, f[a][3] += y[a].w;
                        st4e(in + a * 32, EMPTYS);
                    }
                }
            }
            static_assert(NT <= 4, "a warp sends 32 rows at a time");
            {
                uint32_t o8[8];
#pragma unroll
                for (int a = 0; a < 4; a++)
#pragma unroll
                    for (int e = 0; e < 2; e++) {
                        o8[2 * a + e] = 0u;
                        if (a >= NT) continue;
                        const int row = 8 * a + 2 * t + e;
                        const float z = reinterpret_cast<const float*>(sm + (scale - s0))[row], y0 = sum_out(f[a][e], r0, z), y1 = sum_out(f[a][2 + e], r1, z);
                        const __nv_bfloat162 r2 = J.to == TO_H ? __floats2bfloat162_rn(silu(y0) * y1, 0.f) : __floats2bfloat162_rn(y0, y1);
                        o8[2 * a + e] = *reinterpret_cast<const uint32_t*>(&r2);
                    }
                turn8(o8);
                auto low = [&](int j) { return (o8[j] & 0xffffu) | o8[j + 1] << 16; };
                auto high = [&](int j) { return o8[j] >> 16 | (o8[j + 1] & 0xffff0000u); };
                stream_send(J, w.out + tile, 8 * (g >> 1) + 2 * t + (g & 1), T, make_uint4(low(0), low(2), low(4), low(6)), make_uint4(high(0), high(2), high(4), high(6)), J.to != TO_H || v + 1 < J.waves);
            }
            }();
        }
        if (me == 0) clock_at(jn, 5, T);
    }
    if (me == 0 && p.hold) atomicAdd(&J.sync->ended, 1u);
    return;
    }
    // ---- activations: every third group of the run
    {
        const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3, b = b0;
        const int8_t* xr[NT]; bool ok[NT];
#pragma unroll
        for (int a = 0; a < NT; a++) { const int r = a * 8 + g; ok[a] = r < T; xr[a] = J.x.q + t * 16 + (size_t)(ok[a] ? r : 0) * J.m.K; }
        const float* const xs = J.x.xs + (lane * 4 < T ? lane * 4 : 0);
        const int lds = J.x.lds;
        int slot = warp - UN_W, round = 0, k = slot;
        unsigned at = act + slot * O.act;
        while (flag[0] != tag) {}
        bool fresh = true;
        int part = 0;                                        // of the late columns, whose gate is still to be seen
#pragma unroll 1
        for (int v = 0; v < J.waves; v++) {
            const Stretch S(J.w[v], v, O.unit, G, b, B);
            const int len = S.e - S.s;
            int at_ = (S.s + k) % G;
#pragma unroll 1
            for (; k < len; k += UN_L) {
                if (round) wait(bar + slot * 16 + 8, (round - 1) & 1);
                if (KIND == ROWS_H && J.late)
#pragma unroll 1
                    while (k >= J.upto[part]) {              // (rows of its own: k is the place in the order. Every warp looks itself: a part may have no group for one of them)
                        if (lane == 0) { gate_wait(Gate{&J.sync->rest[part], (unsigned)T}); if (part == 0) clock_at(jn, 7, T); if (part == UN_REST - 1) clock_at(jn, 4, T); }
                        __syncwarp();
                        part++;
                    }
                const int gr = lds1b(s0 + UN_ORDER + at_);
#pragma unroll
                for (int a = 0; a < NT; a++) {
                    const int8_t* s = xr[a] + gr * GRP;
                    const unsigned d = at + a * 2048 + lane * 16;
                    cp16(d, s, ok[a]), cp16(d + 512, s + 64, ok[a]), cp16(d + 1024, s + 128, ok[a]), cp16(d + 1536, s + 192, ok[a]);
                }
                if (lane < NT * 2) cp16(at + NT * 2048 + lane * 16, xs + (size_t)gr * lds);
                asm volatile("cp.async.mbarrier.arrive.noinc.shared.b64 [%0];" ::"r"(bar + slot * 16) : "memory");
                if (warp == UN_W && fresh) {                 // the scales of the rows, once for all tiles of the SM: thousands of threads that read these few words in device memory queue up at one place of L2
#pragma unroll 1
                    for (int r = lane; r < T; r += 32) reinterpret_cast<float*>(sm + (scale - s0))[r] = a8_scale(__ldcg(J.x.amax + r));
                    __syncwarp();
                    if (lane == 0) flag[1] = tag;
                    fresh = false;
                }
                slot += UN_L, at += UN_L * O.act, at_ += UN_L;
                if (slot >= O.A) slot -= O.A, at -= O.A * O.act, round++;
                if (at_ >= G) at_ -= G;
            }
            k -= len;
        }
    }
}

// JOBS: a bit for each of the four of a layer (o behind the attention's rows, gate_up, down, the next layer's first product); 16: a product alone, its rows are there (benches)
template <int NT, bool STEER, int JOBS> __global__ void __launch_bounds__(SR_TH, 1) k_layer(const __grid_constant__ Stream p) {
    extern __shared__ __align__(128) char sm[];
    if (threadIdx.x == 0) reinterpret_cast<volatile int*>(sm)[0] = reinterpret_cast<volatile int*>(sm)[1] = 0;
    clock_start();
    if (JOBS & 1) layer_job<NT, false, ROWS_GATHER>(p, p.job[0], 0, sm);
    if (JOBS & 2) layer_job<NT, false, ROWS_NORM>(p, p.job[1], 1, sm);
    if (JOBS & 4) layer_job<NT, false, ROWS_H>(p, p.job[2], 2, sm);
    if (JOBS & 8) layer_job<NT, STEER, ROWS_NORM>(p, p.job[3], 3, sm);
    if (JOBS & 16) layer_job<NT, false, ROWS_THERE>(p, p.job[0], 0, sm);
    if (threadIdx.x == 0) clock_end(p.T);
}

}  // namespace gl
