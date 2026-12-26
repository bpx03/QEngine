// Half a layer of a gathered step in one launch. Between the kernels of a layer lie pauses of 1 to 2 us, and a kernel that begins has to read before it can send: here every block is
// there from the start, has asked for what it needs, and waits for what is still missing. Blocks of 13 warps, one on an SM, with one of four parts, by their number:
//   gather     a row of a product's input from the cards (exchange.cuh)                                     T blocks
//   tiles      three tiles of the product (o or down), whose output goes straight to all cards              waits at the gate of the gathered rows (step_early.cuh)
//   residual   a row: h += norm(output), the norm of the next product, INT8                                 T blocks; waits for the output's words
//   next       three tiles of the next layer's first product                                                waits at the gate of the residual's rows
// A block waits for blocks with smaller numbers, which are placed first, and for other cards; so any number of free SMs will do. Bits: the same functions as in the kernels of their own.
//
// Dry passes: code that runs once comes from L2 or DRAM line by line. While a block waits, it runs through the instructions that it will need, with results that go to `scratch`; then they
// are in the caches of its SM (0.8 us of 2.8 behind the last word of a row).
#pragma once
#include "exchange.cuh"
#include "step_early.cuh"
#include "step_norm.cuh"
#include "step_travel.cuh"

namespace gl {

struct Half {
    int T, layer;
    const bf16* in;                                          // the gathered rows: this card's columns
    Link lg, lt;                                             // their words; (FFN) the largest values
    int8_t* xq; float *xs, *xmax; int lds;                   // INT8
    Tiles t;                                                 // the product
    Link lr; char* own;                                      // its words: [unit of 16 columns][row][32 bytes]; where this card's own columns go (device memory)
    float* h; const int* sel; const float *wpost, *wpre;     // the residual, as in k_residual
    Int8Rows o; Steer st; float* zero;
    Tiles n; bf16* ny;                                       // the next product: rows of n.m.N
    char* scratch;                                           // [block][EARLY_DRY] for the dry passes
    Gate gathered, normed;                                   // all rows of x, of o are there
    unsigned* reset;                                         // [2]: the gates of the other half
    Warm warm;                                               // weights of the kernel behind this one, by the blocks that are done first
    char* gate[2];                                           // the next product is the gates of both K/V heads: the words of the cards that have the heads (AttP::gate_tiles)
    Late late; int space = 0;                                // (FFN; rest is set back by the attention's half) down begins with this card's columns of h; pace of what travels (travel_send)
    const float* abl_v = nullptr; float abl_s = 0.f;
};
// A row of h whose other columns come late: this card's are INT8 when the first gate opens, then they leave and the others come, part by part
DI void late_row(const Half& p, int row, float* sm) {
    const int tid = threadIdx.x;
    const Link& l = p.lg;
    uint4 a[3], b[3];                                        // asked for in front of the largest value: warp 0 waits for that
#pragma unroll
    for (int i = 0; i < 3; i++) {
        const int j = tid + i * 416;
        a[i] = b[i] = make_uint4(0, 0, 0, 0);
        if (mine(l, j)) { const uint4* s = reinterpret_cast<const uint4*>(p.in + (size_t)row * FFN) + 2 * j; a[i] = s[0], b[i] = s[1]; }
    }
    if (tid == 0) p.xmax[row] = sm[0] = top_of_all(p.lt, row, __float_as_uint(p.xmax[row])), clock_at(5, 0, 0);
    __syncthreads();
    const float inv = 1.f / a8_scale(sm[0]);
#pragma unroll
    for (int i = 0; i < 3; i++) {
        const int j = tid + i * 416;
        if (!__any_sync(0xffffffffu, mine(l, j))) continue;  // (a whole warp: turned() needs all its lanes)
        int sum = 0;
        const uint4 q = turned(to8(a[i], b[i], inv, sum));   // (zeros where the columns are another card's: nothing is stored)
        put_turned(mine(l, j), q, sum, j, row, FFN, p.xq, p.xs, p.lds);
    }
    gate_open(p.gathered, 1);
    if (tid == 0) clock_at(5, 1, 0);
    const int w = tid >> 5;
    const Int8Rows x{p.xq, p.xs, p.xmax, p.lds};
    if (w < UN_SEND) travel_send(l, l.at, x, row, p.T, w, p.space);
    else if (w < UN_SEND + UN_REST) travel_rest(l, l.at, x, p.late.rest, row, w - UN_SEND);
}
// A tile's 16 columns, values [row][16] of up to 32 rows in shared memory, by one warp. As words to all cards, 512 contiguous bytes a store; as columns of bf16 rows
DI void send_tile(const Half& p, int unit, const bf16* v, int rows, bool real, char* dry) {
    const int lane = threadIdx.x & 31;
#pragma unroll 1
    for (int r = lane >> 1; r < rows; r += 16) {
        uint4 a = reinterpret_cast<const uint4*>(v)[2 * r + (lane & 1)];
        a = make_uint4(filled(a.x), filled(a.y), filled(a.z), filled(a.w));
        const size_t at = (size_t)(unit * X_ROWS + r) * 32 + (lane & 1) * 16;
        const size_t d = r * 32 + (lane & 1) * 16;
        if (p.lr.host) st4v(real ? p.lr.out[p.lr.rank] + at : dry + d, a), st4v(real ? p.lr.old + at : dry + d, make_uint4(EMPTY16, EMPTY16, EMPTY16, EMPTY16));
        else
#pragma unroll
            for (int g = 0; g < NG_MAX; g++) if (g < p.lr.ng && g != p.lr.rank && p.lr.out[g]) st4v(real ? p.lr.out[g] + at : dry + d, a);
        st4v(real ? p.own + at : dry + d, a);
    }
}

DI void store_tile(bf16* y, int ldy, int tile, const bf16* v, int rows, bool real, char* dry) {
    const int lane = threadIdx.x & 31;
#pragma unroll 1
    for (int r = lane >> 1; r < rows; r += 16)
        *reinterpret_cast<uint4*>((real ? reinterpret_cast<char*>(y + (size_t)r * ldy + tile * 16) : dry + r * 32) + (lane & 1) * 16) = reinterpret_cast<const uint4*>(v)[2 * r + (lane & 1)];
}

// A tile of the gates to the card of its K/V head
DI void gate_tile(const Half& p, int tile, const bf16* v, int rows, bool real, char* dry) {
    const int lane = threadIdx.x & 31;
#pragma unroll 1
    for (int r = lane >> 1; r < rows; r += 16) {
        const uint4 a = reinterpret_cast<const uint4*>(v)[2 * r + (lane & 1)];
        st4v((real ? p.gate[tile >= GATE_TILES / 2] + gate_at(tile, r) : dry + r * 32) + (lane & 1) * 16, make_uint4(filled(a.x), filled(a.y), filled(a.z), filled(a.w)));
    }
}

template <bool STEER> DI void half_residual(const Half& p, int row, bool signal, float* sm, int ck = 0) {
    const int tid = threadIdx.x;
    float x[16], post[16], pre[16], z[16];
    float* hr = p.h + (size_t)(p.sel ? p.sel[row] : row) * HID;
    ld16(hr, x), ld16(p.wpost, post), ld16(p.wpre, pre);
    const bool here = mine(p.lr, tid);
    const size_t at = (size_t)(tid * X_ROWS + row) * 32;
    char* const in = (here ? p.own : p.lr.in) + at;
    char* const s = p.scratch + (size_t)blockIdx.x * EARLY_DRY;
    const Int8Rows dry{reinterpret_cast<int8_t*>(s), reinterpret_cast<float*>(s) + 4096, reinterpret_cast<float*>(s) + 8192, 1};
#pragma unroll 1
    for (int pass = 0; pass < 2; pass++) {
        const bool real = pass;
        uint4 a = ld4v(in), b = ld4v(in + 16);
        for (Patience wait; real; wait()) {
            const bool u = arrived(a, EMPTY16), v = arrived(b, EMPTY16);
            if (u && v) break;
            if (!u) a = ld4v(in);
            if (!v) b = ld4v(in + 16);
        }
        if (real && passed(p.lr, tid)) st4v(p.lr.pass + at, a), st4v(p.lr.pass + at + 16, b);
        if (real && tid == 0) clock_at(ck, 0, 0);
#pragma unroll
        for (int i = 0; i < 16; i++) z[i] = x[i];
        add_row(z, a, b, post, sm, p.abl_v, p.abl_s);
        if (STEER) steer_row(z, p.st, row, p.layer, sm);
        float n[16];
#pragma unroll
        for (int i = 0; i < 16; i++) n[i] = z[i];
        norm_row(n, pre, real ? p.o : dry, real ? row : 0, sm);
        if (p.zero && tid == 0) (real ? p.zero : dry.amax)[real ? row : 0] = 0.f;
        if (signal) gate_open(real ? p.normed : Gate{reinterpret_cast<unsigned*>(dry.amax) + 64, 0}, 1);
        if (real && tid == 0) clock_at(ck, 1, 0);
    }
    // what nobody waits for: the residual row for the other half, the words back to EMPTY (host memory: by their sender)
    st16(hr, z);
    if (here || !p.lr.host) { const uint4 e = make_uint4(EMPTY16, EMPTY16, EMPTY16, EMPTY16); st4v(in, e), st4v(in + 16, e); }
}

// FF: the FFN's half (gathers h, computes down), else the attention's (o). NEXT: the next first product, 2: the gates in its place (card 1). LATE: with Half::late
template <int NT, bool FF, bool STEER, int NEXT, bool LATE> __global__ void __launch_bounds__(EARLY_TH, 1) k_half(const __grid_constant__ Half p) {
    __shared__ EarlyShared<NT> sh;
    constexpr int CK = FF ? 5 : 4;
    clock_start();
    float* const sm = sh.sm;
    char* const dry = p.scratch + (size_t)blockIdx.x * EARLY_DRY;
    const int T = p.T, b = blockIdx.x, first = T + p.t.blocks;
    const Act x{p.xq, p.xs, p.lds, nullptr, p.xmax, T};
    if (b < T) {
        if (b == 0 && threadIdx.x == 0) p.reset[0] = p.reset[1] = 0;
        if (!FF && LATE && b == 0 && threadIdx.x < UN_REST) p.late.rest[threadIdx.x] = 0;
        if (FF && LATE) late_row(p, b, sm);
        else if (FF) quant8_row(p.in, FFN, p.lg, p.lt, p.xq, p.xs, p.lds, p.xmax, b, sm[0]);
        else if (threadIdx.x < 256) gather_row(p.in, 4096, p.lg, p.xq, p.xs, p.lds, p.xmax, b, sm);
        else __syncthreads();
        if (!FF || !LATE) { gate_open(p.gathered, 1); if (threadIdx.x == 0) clock_at(CK, 1, 0); }
    } else if (b < first) {
        const auto send = [&](int tile, const bf16* v, bool real, char* d) { send_tile(p, p.lr.at[p.lr.rank] + tile, v, T, real, d); };
        if constexpr (FF && LATE) late_tiles<NT>(p.t, x, p.gathered, p.late, b - T, sh, dry, send, CK);
        else early_tiles<NT>(p.t, x, p.gathered, b - T, sh, dry, send, CK);
    }
    else if (b < T + first) half_residual<STEER>(p, b - first, NEXT != 0, sm, CK);
    else if constexpr (NEXT != 0) {
        const Act xn{p.o.q, p.o.xs, p.o.lds, nullptr, p.o.amax, T};
        const auto keep = [&](int tile, const bf16* v, bool real, char* d) { store_tile(p.ny, p.n.m.N, tile, v, T, real, d); };
        const auto away = [&](int tile, const bf16* v, bool real, char* d) { gate_tile(p, tile, v, T, real, d); };
        if constexpr (NEXT == 2) early_tiles<NT, true>(p.n, xn, p.normed, b - T - first, sh, dry, away, CK);
        else early_tiles<NT>(p.n, xn, p.normed, b - T - first, sh, dry, keep, CK);
    }
    if (b >= T && b < first) warm_up(p.warm, b - T, first - T, reinterpret_cast<uint32_t*>(sh.sink));   // (not the rows' blocks: their SMs are wanted)
    if (threadIdx.x == 0) clock_event(CK, T);
}
}  // namespace gl
