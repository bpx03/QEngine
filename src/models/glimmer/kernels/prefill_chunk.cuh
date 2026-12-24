// INT4 products of a prompt chunk, second form of k_prefill (prefill_products.cuh): the same bits, fewer instructions around each product, fewer joules (a long load runs at the card's power limit).
// Numbers and the forms that lost: bench/results/glimmer/pfgemm_runs.md; bench: tools/glimmer/pf_bench.cu.
//   block    8 warps on an SM of their own; its unit is 256 rows of the matrix x 64 tokens, a warp's share 64 x 32 (4 row tiles x 4 token groups)
//   ring     shared memory holds two groups of 256 columns (4 steps each). A place is half a group: all warps copy it, a barrier says that it has come, a byte per warp that it has been read
//   group    128 products of a warp, one written schedule: every load, nibble, copy and rounding stands between two products, and a flag is looked at some products before the branch that needs it, so a warp
//            is hardly ever seen waiting by the tensor cores. The next step's rows are read into the registers that the last products free
//   order    of the units: some token tiles stay in L2 while all row blocks pass by (a byte from DRAM costs 8 times the joules of one from L2)
//   ending   a block takes one ticket behind the last full round. What is left there is cut into pieces of columns; when all pieces of a unit have left their sums, each adds up and writes a share of the tokens
// For more than 64 rows. Reads only rows that are there, but sums (Act::xs) up to the next multiple of 64 tokens. arch: public (kernel benches in tools/glimmer)
#pragma once
#include <algorithm>
#include "format.cuh"

namespace gl {
template <int MR, int NT, int RW, int TW> struct ChunkShape {        // MR row tiles of 16 and NT groups of 8 tokens a warp, RW x TW warps
    static constexpr int ROWS = RW * MR * 16, TOK = TW * NT * 8, TH = RW * TW * 32, PART = TH * MR * NT;   // PART: uint4 of a piece's sums
    static constexpr int WB = ROWS * 32, ST = WB + TOK * 64, HALF = 4 * ST + 32, SMEM = 2 * HALF;          // bytes: weights of a step (64 columns), a step, a half of the ring (with its barriers and flags)
    static_assert(RW * TW == 8 && RW * MR % 8 == 0 && MR % 2 == 0 && NT % 2 == 0);
};
// Units: `full` whole ones (a multiple of the blocks); the rest in `parts` pieces each, at most one a block. ctr[0]: tickets; ctr[1 + 8 j + warp]: pieces of unit j that have come and gone. All are 0 again at the end
struct ChunkPlan { int grid, full, parts, pieces, stay; uint4 magic; };
constexpr size_t STAY_BYTES = 3500000;                       // activations that stay in L2 (5.5 of its 6 MB hold)
template <int MR, int NT, int RW, int TW> ChunkPlan chunk_plan(int N, int K, int T, int grid, size_t stay_bytes = STAY_BYTES) {
    using P = ChunkShape<MR, NT, RW, TW>;
    const int units = N / P::ROWS * ((T + P::TOK - 1) / P::TOK), rem = units % grid, G = K / GRP;
    const int fit = (int)(stay_bytes / ((size_t)P::TOK * K)), stay = fit >= 4 ? fit : 1 << 16;   // fewer than 4: all token tiles pass by for one row block after the other (down: 1 % faster)
    ChunkPlan p{grid, units - rem, 1, rem, stay, make_uint4(MAGIC_BITS, MAGIC_BITS, MAGIC_BITS, MAGIC_BITS)};
    double best = 1e30;
    for (int q = 1; rem && q * rem <= grid && q <= std::min(2 * NT, G / 2); q++) {   // a piece costs as much as 4 groups beside its own: its start, the sums that meet
        const double t = (G + q - 1) / q + (q > 1 ? 4. : 0.);
        if (t < best) best = t, p.parts = q, p.pieces = rem * q;
    }
    return p;
}

#ifndef GL_ON_HOST
DI uint4 ldg4(const char* p) { uint4 r; asm("ld.global.nc.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p)); return r; }
DI uint2 ldg2(const char* p) { uint2 r; asm("ld.global.nc.v2.b32 {%0, %1}, [%2];" : "=r"(r.x), "=r"(r.y) : "l"(p)); return r; }
// The ring's barriers and flags. ld.volatile: ptxas takes a plain load out of a waiting loop
DI void ring_init(unsigned bar) { asm volatile("mbarrier.init.shared.b64 [%0], 256;" ::"r"(bar) : "memory"); }
DI void ring_sent(unsigned bar) { asm volatile("cp.async.mbarrier.arrive.noinc.shared.b64 [%0];" ::"r"(bar) : "memory"); }
DI uint32_t ring_come(unsigned bar, unsigned parity) {       // one look: a place's copies are there
    uint32_t ok;
    asm volatile("{ .reg .pred p; mbarrier.test_wait.parity.shared.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }" : "=r"(ok) : "r"(bar), "r"(parity) : "memory");
    return ok;
}
DI uint32_t ring_held(unsigned word, unsigned want) {        // one look: is there a warp that has not read the place's last round?
    uint2 z;
    asm volatile("ld.volatile.shared.v2.u32 {%0, %1}, [%2];" : "=r"(z.x), "=r"(z.y) : "r"(word) : "memory");
    return (z.x ^ want) | (z.y ^ want);
}
DI void ring_left(unsigned word, int warp, unsigned want) { asm volatile("st.shared.u8 [%0], %1;" ::"r"(word + warp), "r"(want) : "memory"); }
DI void run_end() { asm volatile("pmevent 0;" ::: "memory"); }   // ptxas leaves what is not urgent for the end of a straight run of code (100 instructions in one gap); an event nobody listens to ends the run
DI void spin() {}                                            // in a waiting loop; on the CPU the others get their turn
#endif
DI float a8_scale_q(float amax) {                            // a8_scale: amax / 127, correctly rounded by a product and one correction (checked for every mantissa: pf_bench), without the division's slow path.
    const float a = fmaxf(amax, 127.f * 0x1p-24f), q = a * 0x1.020408p-7f, e = fmaf(-127.f, q, a);   // infinity gives NaN: so a row that has overflowed is reported
    return __half2float(__float2half_rn(fmaf(e, 0x1.020408p-7f, q)));
}
// 8 values of a lane, one of each of 8 blocks of 8 columns (this lane's column g of them), two bf16 a word -> the 8 columns of block g
DI uint4 turn8(const uint32_t (&x)[4], int g) {
    const bool b0 = g & 1, b1 = g & 2, b2 = g & 4;
    const unsigned give = b0 ? 0x5410u : 0x7632u, ka = b0 ? 0x3254u : 0x5410u, kb = b0 ? 0x3276u : 0x7610u;
    uint32_t y[4], z[4];
#pragma unroll
    for (int i = 0; i < 2; i++) {
        const uint32_t r = __shfl_xor_sync(0xffffffffu, __byte_perm(x[2 * i], x[2 * i + 1], give), 4);
        y[2 * i] = __byte_perm(x[2 * i], r, ka), y[2 * i + 1] = __byte_perm(x[2 * i + 1], r, kb);
    }
#pragma unroll
    for (int i = 0; i < 2; i++) {
        const uint32_t r = __shfl_xor_sync(0xffffffffu, b1 ? y[2 * i] : y[2 * i + 1], 8);
        z[2 * i] = b1 ? r : y[2 * i], z[2 * i + 1] = b1 ? y[2 * i + 1] : r;
    }
    const uint32_t r0 = __shfl_xor_sync(0xffffffffu, b2 ? z[0] : z[2], 16), r1 = __shfl_xor_sync(0xffffffffu, b2 ? z[1] : z[3], 16);
    return make_uint4(b2 ? r0 : z[0], b2 ? r1 : z[1], b2 ? z[2] : r0, b2 ? z[3] : r1);
}

// The ending of a warp's share of a unit. A warp's tokens: B column i of token group n is token (i >> 1) * 2 NT + 2 n + (i & 1), so those of a lane lie side by side
template <int MR, int NT, int EPI, int PART>
DI void chunk_end(uint32_t (&f)[MR][NT][4], int j, int piece, int tile, int tok, const Mat& m, const Act& x, void* y, int ldy, const ChunkPlan& pl, unsigned* ctr, uint4* ws, float* amax_out) {
    constexpr int TT = 2 * NT, B = EPI == E_GLU ? MR : 2 * MR, OWN = 8 / B;   // tokens of a lane; blocks of 8 columns a token has here; tokens of a store of 16 bytes a lane
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    auto mine = [&](int i) { return j < 0 || i / OWN * pl.parts / (TT / OWN) == piece; };
    if (j >= 0) {                                            // a piece: its sums as [token][row tiles / 2] x {low, high rows of a tile, of the next one}
        auto at = [&](int p, int i, int q) { return ws + ((size_t)j * pl.parts + p) * PART + (size_t)tid * MR * NT + i * (MR / 2) + q; };
#pragma unroll
        for (int i = 0; i < TT; i++)
#pragma unroll
            for (int q = 0; q < MR / 2; q++) *at(piece, i, q) = make_uint4(f[2 * q][i >> 1][i & 1], f[2 * q][i >> 1][2 + (i & 1)], f[2 * q + 1][i >> 1][i & 1], f[2 * q + 1][i >> 1][2 + (i & 1)]);
        unsigned* const came = ctr + 1 + j * 8 + warp;       // counts who comes, then who goes. Every piece has a block of its own, and all blocks are on the card at once (one an SM; no other launch that waits for its blocks may run beside this one)
        __threadfence();
        __syncwarp();
        if (lane == 0) { atomicInc(came, 2 * pl.parts - 1); while (*(volatile unsigned*)came < (unsigned)pl.parts) spin(); }
        __syncwarp();
        __threadfence();
#pragma unroll 1
        for (int p = 0; p < pl.parts; p++) {
            if (p == piece) continue;                        // its own sums are still here
#pragma unroll
            for (int i = 0; i < TT; i++) if (mine(i))
#pragma unroll
                for (int q = 0; q < MR / 2; q++) {
                    const uint4 v = __ldcg(at(p, i, q));
                    f[2 * q][i >> 1][i & 1] += v.x, f[2 * q][i >> 1][2 + (i & 1)] += v.y, f[2 * q + 1][i >> 1][i & 1] += v.z, f[2 * q + 1][i >> 1][2 + (i & 1)] += v.w;
                }
        }
        __syncwarp();
        if (lane == 0) atomicInc(came, 2 * pl.parts - 1);
    }
    float gr[MR][2], z[TT], mv[TT];
    const int nt = min(x.T - tok, NT * 8);
#pragma unroll
    for (int r = 0; r < MR; r++) { const float* q = m.grid + (tile + r) * 16 + g; gr[r][0] = q[0], gr[r][1] = q[8]; }
#pragma unroll
    for (int i = 0; i < TT; i++) { const int q = t * TT + i; z[i] = x.amax[tok + (q < nt ? q : 0)]; }
#pragma unroll
    for (int i = 0; i < TT; i++) z[i] = a8_scale_q(z[i]), mv[i] = 0.f;
    auto value = [&](int o) {                                // block o of the lane's, token by token; the largest one is rounded behind the search: rounding keeps the order
        const int i = o / B, b = o % B;
        if (EPI == E_GLU) {
            const float e = silu(sum_out(f[b][i >> 1][i & 1], gr[b][0], z[i])) * sum_out(f[b][i >> 1][2 + (i & 1)], gr[b][1], z[i]);
            mv[i] = fmaxf(mv[i], fabsf(e));
            return e;
        }
        return sum_out(f[b >> 1][i >> 1][(b & 1) * 2 + (i & 1)], gr[b >> 1][b & 1], z[i]);
    };
#pragma unroll
    for (int o = 0; o < TT * B; o += 8) {
        if (!mine(o / B)) continue;
        uint32_t e[4];
#pragma unroll
        for (int i = 0; i < 4; i++) { const float lo = value(o + 2 * i), hi = value(o + 2 * i + 1); const __nv_bfloat162 b = __floats2bfloat162_rn(lo, hi); e[i] = *reinterpret_cast<const uint32_t*>(&b); }
        const uint4 r = turn8(e, g);
        const int k = o + g, q = t * TT + k / B;
        if (q < nt) *reinterpret_cast<uint4*>(reinterpret_cast<bf16*>(y) + (size_t)(tok + q) * ldy + tile * (EPI == E_GLU ? 8 : 16) + k % B * 8) = r;
    }
    if (EPI == E_GLU) {                                      // largest values over the lanes g: half of the tokens change places until a lane has TT / 8 of them
        static_assert(TT % 8 == 0);
        auto meet = [&](int n, int b) {
            const bool up = g >> b & 1;
#pragma unroll
            for (int i = 0; i < n; i++) { const float x = mv[i], z = mv[n + i], r = __shfl_xor_sync(0xffffffffu, up ? x : z, 4 << b); mv[i] = fmaxf(up ? z : x, r); }
        };
        meet(TT / 2, 2), meet(TT / 4, 1), meet(TT / 8, 0);
#pragma unroll
        for (int i = 0; i < TT / 8; i++) { const int q = t * TT + g * (TT / 8) + i; if (q < nt) raise(amax_out + tok + q, __bfloat162float(__float2bfloat16(mv[i]))); }
    }
}

// Where things stand in the loop, for each ending. A step's products are 0 to 31, four steps are a group. Nothing here changes a value, but ptxas orders the instructions by it and the time moves by 5 %: found by trying
// (tools/kernelsearch, specs/glimmer_chunk*.py). After a change of the loop: search again. tests/glimmer_chunk_host.cpp tells whether a set of places is right
struct ChunkOrder {
    int bias;                                                // 1: MAGIC_BITS taken off with every addition, not at the start: of three operands ptxas makes an IADD3, of two an IMAD, which costs the products four times as much
    int p0, p1, half;                                        // tile o is rounded behind product p0 + o p1 / 16 of steps 3 and 0, its second half `half` products later
    int c0, c1;                                              // copy j of a place stands in front of product c0 + j c1 / 2
    int w, wd, g, s;                                         // behind which product: the loads of the next weights, one every wd; those of scales and sums; the scales' unpacking
    int l0, l1, l2;                                          // looks at the flags in steps 0, 1, 2, for the branches at product 1 of the next step
    uint32_t ends[4];                                        // behind which products of a step a straight run of code ends (run_end)
    int zero;                                                // 1: a group's sums start at 0 and become floats by a conversion, not at MAGIC_BITS: four registers less
};
constexpr ChunkOrder CHUNK_ORDER[2] = {
    {1, 6, 52, 3, 4, 2, 18, 0, 9, 16, 27, 28, 31, {0x00020000u, 0x000A0000u, 0x00020000u, 0x00040000u}, 1},   // gate_up
    {1, 7, 44, 0, 5, 4, 22, 0, 12, 16, 29, 28, 28, {0x02100010u, 0x00100010u, 0x00100010u, 0x00020010u}, 1}};  // down, qkvg, o

template <int MR, int NT, int RW, int TW, int EPI, int K>
__global__ void __launch_bounds__(256, 1) k_chunk(const __grid_constant__ Mat m, const __grid_constant__ Act x, void* __restrict__ y, int ldy, const __grid_constant__ ChunkPlan pl, unsigned* __restrict__ ctr, uint4* __restrict__ ws, float* __restrict__ amax_out) {
    using P = ChunkShape<MR, NT, RW, TW>;
    constexpr int G = K / GRP, TT = 2 * NT, NW = RW * MR / 8, Q = 2 * MR * NT, ST = P::ST, BAR = 4 * ST, FLG = BAR + 16;   // Q: products of a step
    constexpr int SPAN = 64, CX = P::TOK / SPAN, READS = 16;  // tokens that one copy of all threads covers; copies; reads of a unit's place: 8 loaders, 8 consumers
    constexpr uint32_t FLIP = 0x01010101u;
    constexpr ChunkOrder O = CHUNK_ORDER[EPI == E_GLU ? 0 : 1];
    constexpr uint32_t BIAS = O.bias ? MAGIC_BITS : 0u;
    static_assert(O.bias || !O.half);
    static_assert(P::TOK % SPAN == 0);
    extern __shared__ __align__(128) char sm[];
    struct Unit { int n, gb, tile, tok, piece, j; };         // groups (0: no more units), the first one, first row tile and token; j: unit of the last round of which this is a piece; -1: a whole one, -2: whole, and the block's last
    __shared__ int s_tag[4], s_read[4];
    __shared__ Unit s_unit[4];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3, rw = warp / TW, tw = warp % TW;
    const unsigned s0 = sma(sm);
    if (tid == 0)
        for (int i = 0; i < 4; i++) {
            const unsigned o = (i >> 1) * P::HALF + BAR;
            s_tag[i] = -1, s_read[i] = READS;
            ring_init(s0 + o + (i & 1) * 8);
            *reinterpret_cast<uint2*>(sm + o + 16 + (i & 1) * 8) = make_uint2(0, 0);
        }
    __syncthreads();
    // ---- the block's units, one after the other. The first warp that needs number s takes a ticket and works out the place for all
    auto put = [&](int s, const Unit& r) {
        volatile Unit& u = s_unit[s & 3];
        u.n = r.n, u.gb = r.gb, u.tile = r.tile, u.tok = r.tok, u.piece = r.piece, u.j = r.j;
        __threadfence_block();
        *(volatile int*)&s_tag[s & 3] = s;
    };
    auto claim = [&](int s) {
        if (lane) return;
        while (*(volatile int*)&s_tag[s & 3] != s) if (atomicCAS(&s_read[s & 3], READS, 0) != READS) spin(); else {
            const int u = (int)atomicInc(ctr, pl.full + pl.grid - 1), nrb = m.N / P::ROWS, ntb = (x.T + P::TOK - 1) / P::TOK;
            Unit r{0, 0, 0, 0, 0, -1};
            if (u < pl.full + pl.pieces) {
                const bool whole = u < pl.full || pl.parts == 1;
                const int unit = whole ? u : pl.full + (u - pl.full) / pl.parts, piece = whole ? 0 : (u - pl.full) % pl.parts;
                const int stay = min(pl.stay, ntb), grp = unit / (stay * nrb), gsz = min(stay, ntb - grp * stay), ix = unit - grp * stay * nrb;   // `stay` token tiles x all row blocks, the tiles first
                const int gb = whole ? 0 : piece * G / pl.parts, ge = whole ? G : (piece + 1) * G / pl.parts;
                r = {ge - gb, gb, ix / gsz * RW * MR, (grp * stay + ix % gsz) * P::TOK, piece, whole ? (u < pl.full ? -1 : -2) : unit - pl.full};
            }
            put(s, r);
        }
    };
    auto unit_of = [&](int s) {
        while (*(volatile int*)&s_tag[s & 3] != s) spin();
        __threadfence_block();
        const volatile Unit& q = s_unit[s & 3];
        const Unit r{q.n, q.gb, q.tile, q.tok, q.piece, q.j};
        return r;
    };
    auto done_with = [&](int s) { __syncwarp(); if (lane == 0) atomicAdd(&s_read[s & 3], 1); };
    auto left = [&](unsigned word, unsigned want) { ring_left(word, warp, want); };
    // ---- the loader. Behind the last unit it goes on with rows that nobody uses: no test in the loop. Its last copies may still be under way when the block ends; no launch begins before this one is complete
    const char *wg = nullptr, *xg = nullptr;                 // of the group whose places are being filled
    int lseq = 0;
    const int xi = tid >> 2, xj = xi & 7, xn = (xi >> 3) % NT, xw = (xi >> 3) / NT;
    auto advance = [&] {
        const Unit q = unit_of(lseq);
        done_with(lseq);
        if (q.n && q.j == -1) claim(++lseq);
        else if (q.n) { ++lseq; if (tid == 0) { while (*(volatile int*)&s_read[lseq & 3] != READS) spin(); s_read[lseq & 3] = 0; put(lseq, Unit{0, 0, 0, 0, 0, -1}); } }   // its ticket behind the full rounds is used
        wg = reinterpret_cast<const char*>(m.w + ((size_t)(q.tile + warp) * G + q.gb) * 128 + lane);
        int row = q.tok + xw * NT * 8 + (xj >> 1) * TT + 2 * xn + (xj & 1);
        if (row >= x.T) row -= 64;                           // behind the last row: one of the tile before (T > 64). All of them on the last row would queue at one slice of L2
        xg = reinterpret_cast<const char*>(x.q) + (size_t)row * K + q.gb * GRP + t * 16;
    };
    constexpr int NC = 2 * (NW + CX);                        // copies of a thread for a place
    auto copy = [&](int i, unsigned half, int p) {           // the i-th of them for place p of a half
        const int h = i / (NW + CX), j = i % (NW + CX);
        const unsigned d = half + tid * 16 + (2 * p + h) * ST;
        if (j < NW) cp16(d + j * 4096, wg + (2 * p + h) * 512 + (size_t)(j * 8) * G * 2048);
        else cp16(d + P::WB + (j - NW) * SPAN * 64, xg + (2 * p + h) * 64 + (size_t)((j - NW) * SPAN) * K);
    };
    claim(0);
    if (!unit_of(0).n) return;
    advance();
#pragma unroll
    for (int p = 0; p < 3; p++) {                            // group 0, and the first half of group 1
#pragma unroll
        for (int i = 0; i < NC; i++) copy(i, s0 + (p >> 1) * P::HALF, p & 1);
        ring_sent(s0 + (p >> 1) * P::HALF + BAR + (p & 1) * 8);
        if (p == 1) wg += 2048, xg += GRP;
    }
    // ---- products
    const uint4 mq = O.zero ? make_uint4(0, 0, 0, 0) : pl.magic;
    const unsigned wl = (rw * MR * 32 + lane) * 16, xl = P::WB + (tw * NT * 32 + lane) * 16;
    auto act = [&](unsigned s, int h, int n) { return lds4(s + xl + h * ST + n * 512); };
    auto wei = [&](unsigned s, int h, int r) { return lds4(s + wl + h * ST + r * 512); };
    uint32_t f[MR][NT][4], c[MR][NT][4], a[MR][2][4];        // a unit's sums, a group's, fragments of the weights of a step
    uint4 v[NT], w[MR];
    float un[TT]; Sc zs[MR][2]; uint2 zr[MR];                // a group's sums of the activations; scales
    unsigned sb = s0, ra = 0, rb = 0;                        // the half of this group; rounds of this half and of the other one, as four equal bytes
    const unsigned both = 2 * s0 + P::HALF;
    while (!ring_come(s0 + BAR, 0)) spin();
#pragma unroll
    for (int n = 0; n < NT; n++) v[n] = act(sb, 0, n);
#pragma unroll
    for (int r = 0; r < MR; r++) {
        w[r] = wei(sb, 0, r), frag(a[r][0], w[r].x, w[r].y), frag(a[r][1], w[r].z, w[r].w);
#pragma unroll
        for (int n = 0; n < NT; n++) c[r][n][0] = c[r][n][1] = c[r][n][2] = c[r][n][3] = O.zero ? 0u : MAGIC_BITS;
    }
    // A tile (o = row tile + MR x token group) is rounded behind its last product of step 3 and before its first one of the next step 0: behind products place_of(o) and place_of(o) + O.half of these 2 Q
    constexpr int P0 = O.p0, P1 = O.p1;                       // (a lambda without captures takes no member of a local object: g++ 15)
    auto place_of = [](int o) { return P0 + o * P1 / (MR * NT); };
    for (int seq = 0;; seq++) {
        int NK;
        const char *sp, *up;                                 // scales, sums
        {
            const Unit q = unit_of(seq);
            if (!q.n) break;
            NK = q.n;
            sp = reinterpret_cast<const char*>(m.sc + ((size_t)(q.tile + rw * MR) * G + q.gb) * 8 + g);
            const int tok = q.tok + tw * NT * 8;
            up = reinterpret_cast<const char*>(x.xs + (size_t)q.gb * x.ldt + (tok < x.T ? tok : 0) + t * TT);
        }
        // The tiles that are rounded in step 0 round the group before it, in a unit's first group with factors of 0: one more term of 0
#pragma unroll
        for (int r = 0; r < MR; r++) {
            zs[r][0] = zs[r][1] = Sc{0.f, 0.f};
#pragma unroll
            for (int n = 0; n < NT; n++) f[r][n][0] = f[r][n][1] = f[r][n][2] = f[r][n][3] = BIAS ? 0u : sum_start(place_of(n * MR + r) >= Q ? NK + 1 : NK);
        }
#pragma unroll
        for (int i = 0; i < TT; i++) un[i] = 0.f;
        auto round_half = [&](int n, int r, int half) {
            const Sc &p = zs[r][0], &q = zs[r][1];
            auto term = [](uint32_t c, float x, const Sc& a) { return O.zero ? __float_as_uint(fmaf(fmaf(x, a.o, (float)(int)c), a.s, MAGIC)) : gl::term(c, x, a); };   // the same value: a group's sum is below 2^22
            if (half == 0) f[r][n][0] = f[r][n][0] + term(c[r][n][0], un[2 * n], p) - BIAS, f[r][n][1] = f[r][n][1] + term(c[r][n][1], un[2 * n + 1], p) - BIAS;
            else f[r][n][2] = f[r][n][2] + term(c[r][n][2], un[2 * n], q) - BIAS, f[r][n][3] = f[r][n][3] + term(c[r][n][3], un[2 * n + 1], q) - BIAS;
        };
#pragma unroll 1
        for (int k = 0; k < NK; k++) {
            const unsigned so = both - sb;                   // the other half: the next group's
            uint32_t ok = 1, busy = 0;
            // (as plain loops: the same statements in a function per step come out of ptxas 4 to 9 % slower)
#pragma unroll
            for (int h = 0; h < 4; h++)
#pragma unroll
                for (int i = 0; i < Q; i++) {
                    const int n = i / (2 * MR), s = i / MR % 2, r = i % MR;
                    // ---- in front of product i. Places of a half: 0 (steps 0, 1), 1 (steps 2, 3). A step's rows are read during the step before it
                    if (h == 1 && i == 0) left(sb + FLG, ra ^ FLIP);
                    if (h == 3 && i == 0) left(sb + FLG + 8, ra ^ FLIP);
                    if (h == 1 && i == 1) if (busy | (ok ^ 1u)) { while (ring_held(so + FLG + 8, rb)) spin(); while (!ring_come(sb + BAR + 8, ra & 1)) spin(); }
                    if (h == 2 && i == 1) if (busy | (k == NK - 2)) { while (ring_held(sb + FLG, ra ^ FLIP)) spin(); if (k == NK - 2) advance(); }   // the group after the next one is another unit's
                    if (h == 3 && i == 1) if (!ok) while (!ring_come(so + BAR, rb & 1)) spin();
                    if (h == 1 || h == 2) {                  // the next group's place 1, left in the last step 3; this half's place 0, for the group after the next one
                        constexpr int LAST = O.c0 + (NC - 1) * O.c1 / 2;
#pragma unroll
                        for (int j = 0; j < NC; j++) if (i == O.c0 + j * O.c1 / 2) copy(j, h == 1 ? so : sb, h == 1);
                        if (i == LAST) ring_sent((h == 1 ? so + 8 : sb) + BAR);
                        if (h == 1 && i == LAST + 2) wg += 2048, xg += GRP;
                    }
                    // ---- product i
                    const uint32_t p0 = s ? v[n].z : v[n].x, p1 = s ? v[n].w : v[n].y;
                    if (h == 0 && s == 0) mma0(c[r][n], a[r][0], p0, p1, mq); else mma(c[r][n], a[r][s], p0, p1);
                    // ---- behind it
                    if (h == 3 || h == 0)
#pragma unroll
                        for (int o = 0; o < MR * NT; o++) {
                            if (place_of(o) == (h == 0 ? Q : 0) + i) round_half(o / MR, o % MR, 0);
                            if (place_of(o) + O.half == (h == 0 ? Q : 0) + i) round_half(o / MR, o % MR, 1);
                        }
                    if (i % (2 * MR) == 2 * MR - 1) v[n] = act(h == 3 ? so : sb, (h + 1) & 3, n);
                    if (i >= O.w && i <= O.w + 3 * O.wd)
#pragma unroll
                        for (int q = 0; q < MR; q++) if (i == O.w + q * O.wd) w[q] = wei(h == 3 ? so : sb, (h + 1) & 3, q);
                    if (n == NT - 1) { if (s) frag(a[r][1], w[r].z, w[r].w); else frag(a[r][0], w[r].x, w[r].y); }
                    if (h == 1 && i == O.g)
#pragma unroll
                        for (int q = 0; q < MR; q++) zr[q] = ldg2(sp + (size_t)q * G * 64);
                    if (h == 1 && i >= O.g + 2 && i % 2 == O.g % 2 && (i - O.g - 2) / 2 < NT / 2) { const int e = (i - O.g - 2) / 2; const uint4 q = ldg4(up + e * 16); un[4 * e] = __uint_as_float(q.x), un[4 * e + 1] = __uint_as_float(q.y), un[4 * e + 2] = __uint_as_float(q.z), un[4 * e + 3] = __uint_as_float(q.w); }
                    if (h == 1 && i == Q - 2) sp += 64, up += (size_t)x.ldt * 4;
                    if (h == 2 && i >= O.s && i < O.s + MR) { const int q = i - O.s; zs[q][0] = sc_lo(zr[q].x), zs[q][1] = sc_hi(zr[q].y); }
                    if (O.ends[h] >> i & 1) run_end();
                    // ---- looks at the flags, some products before the branch that needs them
                    if (h == 0 && i == O.l0) ok = ring_come(sb + BAR + 8, ra & 1), busy = ring_held(so + FLG + 8, rb);
                    if (h == 1 && i == O.l1) busy = ring_held(sb + FLG, ra ^ FLIP);
                    if (h == 2 && i == O.l2) ok = ring_come(so + BAR, rb & 1);
                }
            sb = so;
            const unsigned z = ra ^ FLIP;
            ra = rb, rb = z;
        }
#pragma unroll
        for (int o = 0; o < MR * NT; o++) {
            if (place_of(o) >= Q) round_half(o / MR, o % MR, 0);
            if (place_of(o) + O.half >= Q) round_half(o / MR, o % MR, 1);
        }
        const Unit u = unit_of(seq);
        done_with(seq);
        const int tok = u.tok + tw * NT * 8;
        if (tok < x.T) chunk_end<MR, NT, EPI, P::PART>(f, u.j, u.piece, u.tile + rw * MR, tok, m, x, y, ldy, pl, ctr, ws, amax_out);
    }
}

// Rows for which this kernel takes less time than the narrower tiles of k_prefill: not up to 112, and not where two tiles of 112 or three of 96 fit better than four or five of 64 (by time)
constexpr bool chunk_pays(int T) { return T > 112 && !(T > 192 && T <= 224) && !(T > 256 && T <= 288); }
#ifndef GL_ON_HOST
struct ChunkLaunch { const Mat& m; const Act& x; void* y; int ldy, blocks, dev; unsigned* ctr; uint4* ws; size_t ws_bytes; float* amax_out; cudaStream_t s; };   // dev: a number per card, for what is set once
template <int EPI, int K> cudaError_t launch_chunk_of(const ChunkLaunch& a) {
    using P = ChunkShape<4, 4, 4, 2>;
    static bool set[32] = {};                                // one per kernel
    auto* k = k_chunk<4, 4, 4, 2, EPI, K>;
    const ChunkPlan pl = chunk_plan<4, 4, 4, 2>(a.m.N, K, a.x.T, a.blocks);
    if (pl.parts > 1 && (size_t)pl.pieces * P::PART * 16 > a.ws_bytes) return cudaErrorInvalidValue;   // cards of more than 384 SMs
    if (!set[a.dev & 31]) { if (const cudaError_t e = cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, P::SMEM)) return e; set[a.dev & 31] = true; }
    k<<<a.blocks, P::TH, P::SMEM, a.s>>>(a.m, a.x, a.y, a.ldy, pl, a.ctr, a.ws, a.amax_out);
    return cudaSuccess;
}
// For the matrices of the model; false: not a case of this kernel, or one where it does not pay (k_prefill takes any). any: whenever it can
template <int EPI> bool launch_chunk(const ChunkLaunch& a, cudaError_t& err, bool any = false) {
    if (a.m.N % ChunkShape<4, 4, 4, 2>::ROWS || a.x.T <= 64 || !(any || chunk_pays(a.x.T))) return false;
    if constexpr (EPI == E_GLU || EPI == E_BF) if (a.m.K == 6656) { err = launch_chunk_of<EPI, 6656>(a); return true; }
    if constexpr (EPI == E_BF) {
        if (a.m.K == 4096) { err = launch_chunk_of<EPI, 4096>(a); return true; }
        if (a.m.K == 19968) { err = launch_chunk_of<EPI, 19968>(a); return true; }
    }
    return false;
}
#endif
constexpr size_t CHUNK_CTR(int blocks) { return 1 + 8 * (size_t)blocks; }   // counters, all 0 before the first launch
constexpr int CHUNK_PAD = 64;                                // floats that Act::xs has behind its last row
}  // namespace gl
