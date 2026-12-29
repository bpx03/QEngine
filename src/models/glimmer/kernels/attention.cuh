// Attention of Muse Glimmer 1.5, window and global layers, decode rows and prompt chunks: one launch per layer, from the raw
// q / k / v / gate rows to the input of o_proj. Layouts and work plan: ../attention_plan.h.
//   stage 0  norms, RoPE (window layers), Q to INT8, K / V stored (INT8 rows, or the model's 4-bit format)
//   stage 1  scores and P x V. Block = one SM = 12 warps x 16 rows; a stream of key tiles goes through shared memory in four
//            slots on barriers per slot (warps drift apart by up to two tiles). Global layers: four more warps load the 4-bit tiles and widen them
//   stage 2  parts of split units folded in key order; gate; bf16 rows and the largest value per token
//   stage 3  (DEC) INT8 rows and column sums for the o_proj product
// Stages are separated by grid barriers: all blocks must be resident, so grid = SMs, one block per SM, and no other kernel
// with a grid barrier may run on the card at the same time.
//
// Numerics. Scores: INT8 x INT8, one scale per row of Q, of K. Weights p = 2^(s - tile max) times the key's V scale on 8 bits,
// rounded down after an ordered dither, so that the many small weights keep their mean; INT8 V. Sums per tile are exact
// integers. The error is far below that of the trained 4-bit K / V (gl_ref.py attn). Softmax sums in fp32.
//
// Speed of the global loop. It runs at the register limit of 16 warps (128), and there the order that the assembler gives it decides: compiled without
// --register-usage-level=6 (../attention.cu) it puts loads right in front of their products and no-ops between those. What keeps registers free: the scores
// become fp16 pairs after each half of a tile's keys, V products go two fragments at a time, V addresses are four bases with constant steps.
// arch: public (kernel benches in tools/glimmer)
#pragma once
#include "../attention_plan.h"
#include "exchange_link.cuh"
#include "format.cuh"
#include "kv_rows.cuh"

namespace gl {

// Where a token's raw rows lie, in pieces of 128 values: by K/V head of the launch the first q and gate piece, the k and v piece
struct AttAt { uint8_t q[8], g[8], k[8], v[8]; };
struct AttP {
    const bf16* x; int ldx;                                  // raw rows [token][pieces of AttAt]
    AttAt at;
    AttDims d; int kv0, nkv;                                 // heads of this card; the first of its K/V heads; K/V heads of the model
    const AttTok* tok; const float4* rope;                   // [token][32] (cos, sin) of frequencies 2 i, 2 i + 1
    const int* off; const AttSeg* seg; const AttSplit* split;
    int layer; char* pool;                                   // number among the window or global layers; page 0
    char* q8; float* qs; int qcap;                           // [K/V head][qcap row tiles]: 2,048 bytes, 16 scales
    char *part, *fold; unsigned* sync;                       // parts; fold_bytes() to fold in: whole segments, a first half; sync: zeroed once
    bf16* y; int ldy; float* amax;                           // gated output [token][nq * 128] (not DEC); largest values
    int8_t* yq; float* ys; int lds;                          // DEC: INT8 rows, sums [256 columns][lds]
    float qscale; bool gate;                                 // A_LOG x the model's scale of Q; false: no gate rows
    char* gate_in; bool gate_clear, gate_tiles;              // the gate comes from another card (k_send_gates), [token][K/V head of the model][thread]; clear: this card sets the words back;
                                                             // tiles: from the product's tiles (step_half.cuh), [K/V head][query head][16 dims][token of X_ROWS][32 bytes]
    const float *qn, *kn;                                    // weights of the norms of Q and K, null: 1
    char* tail; const int2* twice;                           // private copies of trees (attention_plan.h); rows stored into one more of them: {token, tail_word}
    // fronts (attention_plan.h), [token of the launch][FRONT_B], first halves front_half bytes behind them. in: where this card reads those of its K/V head; a
    // word is there when it is not EMPTY16, the reader sets it back if front_clear. out: where the cards of K/V head 0 and 1 read those of this launch.
    // q: the front's rows of a head's q, in place of x; or as words, [token][K/V head][its query head][32] pairs of its first and second 64 dims: where the
    // front reads them and sets them back, where a card with the K/V head sends its own (null: it does not)
    char *front_in, *front_out[2]; size_t front_half; const bf16* front_q[2]; char *front_words, *front_send; bool front_clear;
    const WzP* zero;                                         // window layers: the plan of k_winzero (kernels/attention_zero.cuh) for this step, null: k_attention
};
constexpr int A_W = UTILES, A_LD = 4;                        // warps with rows; in global layers: warps that only load key tiles
constexpr int A_KEEP = 4;                                    // DEC: row tiles of a block that wait for stage 3: a plan has at most so many splits a block
template <bool LOADS> constexpr int A_TH = (A_W + (LOADS ? A_LD : 0)) * 32;   // threads of a block; LOADS: with warps that only load key tiles (4-bit tiles read as INT8)
constexpr int A_S = 4, A_LA = 2, A_JG = 4, A_NAP = 200;   // slots, tiles a warp fills ahead, groups of 8 keys scored at once; ns between two questions of a loading warp (50 to 500: the same time)
struct Yes { static constexpr bool value = true; };
struct No { static constexpr bool value = false; };
constexpr int A_Q = A_S * T8_B, A_BAR = A_Q + UROWS * HD, A_MQ = A_BAR + 2 * A_S * 8, A_LO = A_MQ + 16;   // A_LO (global layers): {L, off} of a lane between two tiles
template <bool LOADS> constexpr int A_SMEM = A_LO + (LOADS ? UROWS * 32 : 0);   // of a block
static_assert(A_SMEM<true> <= 101376, "shared memory of an SM");
template <int F> constexpr bool F_LOADS = KV_FORM[F].bits == 4 && !KV_FORM[F].wide;   // a format whose tiles are widened to INT8 by the loading warps
constexpr int W_QB = 4096, W_Q0 = T16_B, W_SMEM = A_SMEM<true>;   // the wide formats (attention_wide.cuh): bytes of a row tile of Q, their place behind the one slot; shared memory (stage 2 needs more than stage 1)
static_assert(W_Q0 + A_W * W_QB <= W_SMEM);
template <int F> constexpr int F_TH = A_TH<F_LOADS<F>>;      // threads and shared memory of a kernel by the format of its keys
template <int F> constexpr int F_SMEM = KV_FORM[F].wide ? W_SMEM : A_SMEM<F_LOADS<F>>;
constexpr float A_LOG = 0.08838834764831845f * 1.4426950408889634f;   // log2(e) / sqrt(128)

#ifndef GL_ON_HOST
DI void mma_u8(uint32_t (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
DI void mma_u8_0(uint32_t (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1, const uint4& m) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};"
        : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(m.x), "r"(m.y), "r"(m.z), "r"(m.w));
}
DI __half2 h2ex2(__half2 x) { uint32_t y; asm("ex2.approx.f16x2 %0, %1;" : "=r"(y) : "r"(hu(x))); return uh(y); }
DI float ex2(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
DI void touch(const void* p) { uint32_t v; asm volatile("ld.global.u32 %0, [%1];" : "=r"(v) : "l"(p)); }
DI void ahead(const void* p) { asm volatile("prefetch.global.L2 [%0];" ::"l"(p)); }   // into L2
// barrier objects in shared memory: a phase ends when `count` have arrived; whoever waits asks for the parity of the phases that have ended
DI void bar_init(unsigned at, int count) { asm volatile("mbarrier.init.shared.b64 [%0], %1;" ::"r"(at), "r"(count) : "memory"); }
DI void bar_wait(unsigned at, unsigned parity) {
    uint32_t ok;
    do { asm volatile("{ .reg .pred p; mbarrier.test_wait.parity.shared.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }" : "=r"(ok) : "r"(at), "r"(parity) : "memory"); } while (!ok);
}
DI void bar_wait_asleep(unsigned at, unsigned parity) {      // with naps between the questions, for a warp that is ahead: a question is five instructions of a scheduler that others need
    for (;;) {
        uint32_t ok;
        asm volatile("{ .reg .pred p; mbarrier.test_wait.parity.shared.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }" : "=r"(ok) : "r"(at), "r"(parity) : "memory");
        if (ok) return;
        asm volatile("nanosleep.u32 %0;" ::"r"(A_NAP));
    }
}
DI void bar_arrive_flat(unsigned at) {                        // bar_arrive without a branch, for the middle of a loop
    unsigned long long z;
    asm volatile("{ .reg .pred p; setp.eq.u32 p, %2, 0; @p mbarrier.arrive.shared.b64 %0, [%1]; }" : "=l"(z) : "r"(at), "r"(threadIdx.x & 31) : "memory");
}
DI void bar_arrive(unsigned at) {                             // of a warp, behind all its loads and stores
    if ((threadIdx.x & 31) == 0) { unsigned long long z; asm volatile("mbarrier.arrive.shared.b64 %0, [%1];" : "=l"(z) : "r"(at) : "memory"); }
}
DI void bar_arrive_copies(unsigned at) { asm volatile("cp.async.mbarrier.arrive.noinc.shared.b64 [%0];" ::"r"(at) : "memory"); }   // of a thread, once its copies are there
DI void grid_barrier(unsigned* s, int grid) {                // counts arrivals; a round = grid of them
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        const unsigned e = atomicInc(s, (unsigned)grid * (1u << 20) - 1) / grid;
        const long long c0 = clock64();
        unsigned v;
        do {
            asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(s) : "memory");
            if (v / grid == e && clock64() - c0 > (1ll << 34)) __trap();   // about 10 s: a fault, not a wait
        } while (v / grid == e);
    }
    __syncthreads();
}
#endif
DI __half2 dup(float x) { return __float2half2_rn(x); }
DI float hmaxf(__half2 v) { const float2 f = __half22float2(v); return fmaxf(f.x, f.y); }
// A window tile in the pool, by the conversation's table of ring pages; a global one, by its page; tile i of a tail in private copy `copy` (from 1)
template <int F = KV_I8> DI char* ring_tile(uint64_t win, const AttP& a, int kv, int tile) {
    constexpr KvForm f = KV_FORM[F];
    const uint32_t* const rt = reinterpret_cast<const uint32_t*>(win);
    if (f.layers == 1 && f.tiles == RING_TILES) return a.pool + rt[a.layer * a.nkv + a.kv0 + kv] * PAGE_B + (size_t)(tile & (RING_TILES - 1)) * f.tile_b;
    const int r = a.layer * a.nkv + a.kv0 + kv;
    return a.pool + rt[ring_page(f, r, tile)] * PAGE_B + ring_byte(f, r, tile);
}
template <int F = KV_K4> DI char* page_tile(uint32_t page, const AttP& a, int tile) { return a.pool + page * PAGE_B + ((size_t)a.layer * PAGE_TILES + (tile & (PAGE_TILES - 1))) * KV_FORM[F].tile_b; }
template <bool GLOB, int F = GLOB ? KV_K4 : KV_I8> DI char* tail_at(const AttP& a, int layer, int copy, int kv, int i) {
    constexpr bool WIDE = KV_FORM[F].wide;
    return a.tail + (size_t)((copy - 1) * a.d.nk + kv) * tail_bytes(WIDE) + (GLOB ? (size_t)TAIL_TILES * WINDOW_LAYERS * tail_place(WIDE) + (size_t)(layer * TAIL_TILES + i) * T4_B : (size_t)(layer * TAIL_TILES + i) * tail_place(WIDE));
}

// The wide formats: word of the values dim, dim + 1 of row rr in a row tile of Q: register `half of 16 dims, rows 0-7 / 8-15` of lane 4 (rr & 7) + t, for 8 steps of 16 dims
GL_HD constexpr int wide_q_at(int rr, int dim) { return ((dim >> 4) * 4 + (dim >> 3 & 1) * 2 + (rr >> 3)) * 32 + (rr & 7) * 4 + (dim >> 1 & 3); }

// The page of a key tile: of a conversation, by K/V head of the model; of the copies that fronts are made from, by page, the two heads side by side
template <int KEYS> DI const uint32_t* page_of(const AttP& a, const AttSeg* s, int tile) {
    return reinterpret_cast<const uint32_t*>(s->pt) + (KEYS == KEYS_FRONT ? tile / PAGE_TILES * 2 + s->kv : (a.kv0 + s->kv) * PT_N + tile / PAGE_TILES);
}

// The sum of squares of a lane's four values of a raw row, in the order that every k_attention had when the compiler chose it. Written out, as two kernels must round alike:
// under -use_fast_math the terms of a * a + b * b + . are ordered by the code around them, and another order is now and then another INT8 value (T1, T2)
DI float row_sq(const float (&f)[4]) { return fmaf(f[3], f[3], fmaf(f[2], f[2], fmaf(f[0], f[0], f[1] * f[1]))); }
// The RoPE turn of a lane's two pairs, c = {cos, sin} of both: one product is rounded, the other fused, and which one is written out for the same reason
DI void rope_turn(float (&f)[4], float x0, float x1, float y0, float y1, const float4& c) {
    f[0] = fmaf(x0, c.x, -(y0 * c.y)), f[1] = fmaf(x1, c.z, -(y1 * c.w)), f[2] = fmaf(y0, c.x, x0 * c.y), f[3] = fmaf(y1, c.z, x1 * c.w);
}
// ---- stage 0. A warp takes a head's 128 values: lane i dims 2 i, 2 i + 1, 64 + 2 i, 65 + 2 i
template <bool GLOB, int KEYS, int F> DI void att_prep(const AttP& a, int T, int again) {   // again: K and V rows stored once more (AttP::twice)
    constexpr bool ONLYQ = KEYS == KEYS_FRONT;               // rows of q, nothing is stored
    const int lane = threadIdx.x & 31, nq = a.d.nq, nk = a.d.nk, per = ONLYQ ? nq : nq + 2 * nk, d0 = 2 * lane;
    const int G = d0 >> 5, b = (d0 >> 4) & 1, t = (d0 >> 2) & 3, e = d0 & 3;
    for (int it = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5); it < T * per + again * 2 * nk; it += gridDim.x * (blockDim.x >> 5)) {
        int tk = it / per, hr = it % per, tail = 0;
        const bool more = it >= T * per;
        if (more) { const int e = it - T * per; const int2 w = a.twice[e / (2 * nk)]; tk = w.x, tail = w.y, hr = nq + e % (2 * nk); }
        const bool isq = hr < nq, isv = hr >= nq + nk;
        const AttTok k = a.tok[tk];
        if (!more) tail = k.tail;
        if (!ONLYQ && hr == 0 && lane == 0) a.amax[tk] = 0.f;
        const int piece = isq ? a.at.q[hr / a.d.nh] + hr % a.d.nh : isv ? a.at.v[hr - nq - nk] : a.at.k[hr - nq];
        const uint32_t* r = reinterpret_cast<const uint32_t*>((ONLYQ ? a.front_q[hr / a.d.nh] : a.x) + (size_t)tk * a.ldx + piece * HD);
        uint2 rw;
        if (ONLYQ && a.front_words) {                        // the rows are still on their way
            char* const w = a.front_words + ((size_t)tk * nq + hr) * 256 + lane * 8;
            rw = ld2v(w);
            for (Patience wait; rw.x == EMPTY16 || rw.y == EMPTY16; wait()) rw = ld2v(w);
            st2v(w, make_uint2(EMPTY16, EMPTY16));
        } else rw = make_uint2(r[lane], r[lane + 32]);
        if (KEYS == KEYS_REST && isq && a.front_send) st2v(a.front_send + ((size_t)tk * a.nkv * a.d.nh + a.kv0 * a.d.nh + hr) * 256 + lane * 8, make_uint2(filled(rw.x), filled(rw.y)));
        const float2 p = b2(rw.x), q = b2(rw.y);
        float f[4] = {p.x, p.y, q.x, q.y};
        if (!isv) {
            float rs = rsqrtf(shadd<32>(row_sq(f)) * (1.f / HD) + 1e-5f);
            const float* nw = isq ? a.qn : a.kn;
            if (nw) f[0] *= nw[d0], f[1] *= nw[d0 + 1], f[2] *= nw[d0 + 64], f[3] *= nw[d0 + 65];
            if (GLOB) f[0] *= rs, f[1] *= rs, f[2] *= rs, f[3] *= rs;
            else {
                const float4 c = a.rope[(size_t)tk * 32 + lane];
                const float x0 = f[0] * rs, x1 = f[1] * rs, y0 = f[2] * rs, y1 = f[3] * rs;
                rope_turn(f, x0, x1, y0, y1, c);
            }
        }
        const float am = shmax<32>(fmaxf(fmaxf(fabsf(f[0]), fabsf(f[1])), fmaxf(fabsf(f[2]), fabsf(f[3]))));
        if (isq) {                                           // the A fragment of row rr of its tile
            const int nh = a.d.nh, kv = hr / nh, row = k.idx * nh + hr % nh, rr = row & 15;
            const size_t tile = (size_t)kv * a.qcap + k.rt + (row >> 4);
            if (KV_FORM[F].wide) {
                uint32_t* const w = reinterpret_cast<uint32_t*>(a.q8 + tile * W_QB);
                w[wide_q_at(rr, d0)] = hu(fp16_pair(f[0], f[1])), w[wide_q_at(rr, d0 + 64)] = hu(fp16_pair(f[2], f[3]));
                continue;
            }
            const float s = fmaxf(am, 1e-30f) * (1.f / 127.f), inv = 1.f / s;
            uint16_t* o = reinterpret_cast<uint16_t*>(a.q8 + tile * 2048 + G * 512 + ((rr & 7) * 4 + t) * 16 + (b * 2 + (rr >> 3)) * 4 + e);
            o[0] = (uint16_t)bytes4(a8(f[0], inv), a8(f[1], inv), 0, 0), o[512] = (uint16_t)bytes4(a8(f[2], inv), a8(f[3], inv), 0, 0);
            if (lane == 0) a.qs[tile * 16 + rr] = s * a.qscale;
            continue;
        }
        const int kv = (hr - nq) % nk, key = k.pos & (KT - 1), kt = k.pos / KT;
        kv_pack<F>([&] { return tail ? tail_at<GLOB, F>(a, a.layer, tail & 255, kv, kt - (tail >> 8)) : GLOB ? page_tile<F>(k.page[kv], a, kt) : ring_tile<F>(k.win, a, kv, kt); }, isv, key, f, am, {lane, d0, G, b, t, e});
    }
}

// Segments of a row: (M, L) = its maximum (log2) and weight over 2^M, V = the fp16 mean. A segment without a visible key is
// (-1e37, 0, 0): folding it changes no bit. Returns the weight of the new segment
DI float fold_ml(float& M, float& L, float m, float l) {
    const float N = fmaxf(M, m), b = l * ex2(m - N), s = fmaf(L, ex2(M - N), b);
    M = N, L = s;
    return s > 0.f ? b / s : 0.f;
}
DI uint32_t fold_v(uint32_t v, uint32_t x, float w) {
    const float2 a = h2(v), b = h2(x);
    return hu(__floats2half2_rn(fmaf(w, b.x - a.x, a.x), fmaf(w, b.y - a.y, a.y)));
}

DI uint32_t gated(uint32_t v, uint32_t g, bool gate, float& am) {   // fp16 pair x sigmoid(gate) as bf16
    const float2 a = h2(v), z = b2(g);
    const __nv_bfloat162 y = gate ? __floats2bfloat162_rn(a.x / (1.f + __expf(-z.x)), a.y / (1.f + __expf(-z.y))) : __floats2bfloat162_rn(a.x, a.y);
    const float2 q = __bfloat1622float2(y);
    am = fmaxf(am, fmaxf(fabsf(q.x), fabsf(q.y)));
    return *reinterpret_cast<const uint32_t*>(&y);
}

struct WideRows { int tile, nh, at, last; float qscale; };   // key tile; query heads of a K/V head; position of the warp's first row; AttSeg::last; A_LOG x the model's scale of Q
template <bool GLOB> DI void wide_tile(const char* slot, const char* q, const WideRows& r, float (&M)[2], float (&L)[2], float (&o)[16][4]);   // attention_wide.cuh

// GIN: the gates come from another card, 1: in the order of the threads, 2: of the tiles (AttP). A form of its own: the code costs long chunks 1.5 % even where it is skipped
// KEYS (global, not DEC): KEYS_FRONT computes the fronts of both K/V heads for other cards, KEYS_REST goes on from those of its head
template <bool GLOB, bool DEC, int GIN = 0, int KEYS = KEYS_ALL, int F = GLOB ? KV_K4 : KV_I8> __global__ void __launch_bounds__(F_TH<F>, 1) k_attention(const __grid_constant__ AttP a) {
    extern __shared__ __align__(128) char sm[];
    constexpr KvForm FORM = KV_FORM[F];
    constexpr bool LOADS = F_LOADS<F>, WIDE = FORM.wide;   // (default formats: LOADS = GLOB)
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3, grid = gridDim.x;
    const int s0 = a.off[blockIdx.x], s1 = a.off[blockIdx.x + 1], nsplit = a.off[grid + 1], T = a.off[grid + 2];
    att_prep<GLOB, KEYS, F>(a, T, KEYS == KEYS_FRONT ? 0 : a.off[grid + 3]);
    const unsigned sb = sma(sm), bar = sb + A_BAR;            // barriers full[4], empty[4]
    if (tid == 0) *reinterpret_cast<uint4*>(sm + A_MQ) = make_uint4(MAGIC_BITS, MAGIC_BITS, MAGIC_BITS, MAGIC_BITS);   // start of the integer sums
    if (tid == 0)
        for (int i = 0; i < A_S; i++) {
            bar_init(bar + i * 8, LOADS ? A_LD : A_TH<false>);
            bar_init(bar + (A_S + i) * 8, A_W);
        }
    // the first entries of the work lists into L1 while the other blocks finish: behind the barrier every round trip counts
    if (s0 < s1) { const AttSeg* e = a.seg + s0; touch(e), touch(e + 1); if (GLOB) touch(page_of<KEYS>(a, e, e->a)); else touch(reinterpret_cast<const uint32_t*>(e->win) + (F == KV_I8 ? a.layer * a.nkv : ring_page(FORM, a.layer * a.nkv + a.kv0 + e->kv, e->a))); }
    if (blockIdx.x < nsplit) touch(a.split + blockIdx.x);
    grid_barrier(a.sync, grid);

    // ---- stage 1
    auto key_tile = [&](const AttSeg* s, int tile) {
        const int copy = -1 - s->last, i = tile - s->pos / KT;
        if (copy > 0 && i >= 0) return tail_at<GLOB, F>(a, a.layer, copy, s->kv, i);
        return GLOB ? page_tile<F>(*page_of<KEYS>(a, s, tile), a, tile) : ring_tile<F>(s->win, a, s->kv, tile);
    };
    if (LOADS && warp >= A_W)                                // the loading warps: four of the 16 shares of every tile in the block's list, two of K and two of V
#pragma unroll 1
        for (int is = s0, fi = 0; is < s1; is++) {
            const AttSeg* const s = a.seg + is;
            const int from = s->a, to = s->b, own = s->last < -1 ? s->pos / KT : -1;   // own: where a private copy begins
            const char* src = nullptr;
#pragma unroll 1
            for (int tile = from; tile < to; tile++, fi++) {
                // (a window tile of a private copy has a place of tail_place bytes, more than its own: each is asked for. Global ones lie side by side there too)
                src = tile == from || tile == own || (!GLOB && own >= 0 && tile > own) || !(tile & (PAGE_TILES - 1)) ? key_tile(s, tile) : src + T4_B;
                const int sl = fi & (A_S - 1), u = (warp - A_W) * 32 + lane;
                const Raw k0 = t4_load_k(src, u), k1 = t4_load_k(src, u + 128), v0 = t4_load_v(src, u), v1 = t4_load_v(src, u + 128);
                if (fi >= A_S) bar_wait_asleep(bar + (A_S + sl) * 8, (fi / A_S - 1) & 1);   // every warp has read what the slot held
                char* const d = sm + sl * T8_B;
                t4_store_k(k0, d, d + T8_K, d + T8_V, u), t4_store_k(k1, d, d + T8_K, d + T8_V, u + 128), t4_store_v(v0, d + 8192, u), t4_store_v(v1, d + 8192, u + 128);
                bar_arrive(bar + sl * 8);
            }
        }
    // INT8 tiles: every thread copies its bytes of the next tile. The place in the stream of tiles; it runs A_LA tiles ahead of the warp's own (ci)
    int fs = s0, ft = s0 < s1 ? a.seg[s0].a : 0, ci = 0;
    auto fill = [&](int fi) {
        if (LOADS || WIDE || fs == s1) return;
        const int sl = fi & (A_S - 1), rnd = fi / A_S;
        const AttSeg* s = a.seg + fs;
        if (rnd) bar_wait(bar + (A_S + sl) * 8, (rnd - 1) & 1);
        const char* src = key_tile(s, ft);
        const unsigned d = sb + sl * T8_B + tid * 16;
#pragma unroll
        for (int i = 0; i < 3; i++)
            if (tid + i * A_TH<false> < T8_B / 16) cp16(d + i * A_TH<false> * 16, src + (tid + i * A_TH<false>) * 16);
        bar_arrive_copies(bar + sl * 8);
        if (++ft == s->b) { fs++; if (fs < s1) ft = a.seg[fs].a; }
    };
#pragma unroll 1
    for (int i = 0; i < A_LA; i++) fill(i);
    const uint4* const qp = reinterpret_cast<const uint4*>(sm + A_Q + warp * 2048) + lane;
    __half2 sq[2] = {dup(0.f), dup(0.f)};
    unsigned span = 0;                                   // the warp's rows see all keys of tiles span >> 16 .. (span & 0xffff) - 1
    int at = 0, part = -1;                               // position of its first row; whole tokens, or rows of one token. The next part
    float FM[2] = {-1e37f, -1e37f}, FL[2] = {0.f, 0.f};  // folded so far (values in a.fold)
    float M[2], L[2], off[2], o[16][4];                  // the sum
    auto zero = [&] {
        M[0] = M[1] = -1e37f, L[0] = L[1] = off[0] = off[1] = 0.f;
        if (LOADS) reinterpret_cast<float4*>(sm + A_LO)[tid] = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
        for (int n = 0; n < 16; n++) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.f;
    };
#pragma unroll 1
    for (int is = LOADS && warp >= A_W ? s1 : s0; is < s1; is++) {
        const AttSeg* const sg = a.seg + is;
        const bool on = warp >= sg->w0 && warp < sg->w1 && warp * 16 < sg->nrow;
        if (!(sg->fold & GOES_ON)) part = sg->part, FM[0] = FM[1] = -1e37f, FL[0] = FL[1] = 0.f, zero();
        if (!(sg->fold & GOES_ON) && warp * 16 < sg->nrow) {
            const int nh = a.d.nh;
            at = a.tok[sg->tok + (sg->row0 + warp * 16) / nh].pos;
            span = ((sg->last >= 0 ? sg->last : at) + 1) / KT | (GLOB ? 0 : (max(0, at + 15 / nh - WINDOW + 1) + KT - 1) / KT) << 16;
            const size_t qt = (size_t)sg->kv * a.qcap + sg->rt + warp;
            const uint4* q = reinterpret_cast<const uint4*>(a.q8 + qt * (WIDE ? W_QB : 2048)) + lane;
            if (WIDE)
#pragma unroll
                for (int i = 0; i < W_QB / 512; i++) reinterpret_cast<uint4*>(sm + W_Q0 + warp * W_QB)[i * 32 + lane] = __ldcg(q + i * 32);
            else
#pragma unroll
            for (int i = 0; i < 4; i++) const_cast<uint4*>(qp)[i * 32] = __ldcg(q + i * 32);
            if (!WIDE) sq[0] = dup(__ldcg(a.qs + qt * 16 + g)), sq[1] = dup(__ldcg(a.qs + qt * 16 + g + 8));
        }
        int tile = sg->a;
        uint32_t* const fv = reinterpret_cast<uint32_t*>(a.fold + (size_t)blockIdx.x * PART_B + PART_O + warp * 4096) + lane;
        // ---- a key segment, or a half of one
#pragma unroll 1
        while (tile < sg->b) {
            auto goal = [&](int tile) { return min(sg->t1, GLOB ? sum_end(tile, sg->st) : (tile / sg->st + 1) * sg->st); };   // where the sum with this tile ends
            const int end = min(goal(tile), sg->b);
            uint32_t old[16][2];
            unsigned run = (unsigned)tile | (unsigned)(end - tile) << 16;   // global layers: this tile, and how many are left, in one register (a bound of its own is spilled: 100 cycles a tile)
            auto wide_step = [&] {                       // the wide formats: one slot, filled by all warps, read by all, in turn
                if constexpr (WIDE) {
                    __syncthreads();
                    wide_load<F>(key_tile(sg, tile), sm, tid, F_TH<F>);
                    __syncthreads();
                    if (on) wide_tile<GLOB>(sm, sm + W_Q0 + warp * W_QB, WideRows{tile, a.d.nh, at, sg->last, a.qscale}, M, L, o);
                    tile++;
                }
            };
            auto tile_step = [&](auto early) {           // early: the last tile of a segment, whose folded values are asked for beside its P x V
                const int now = LOADS ? (int)(run & 0xffffu) : tile;
                const char* sl = sm + (ci & (A_S - 1)) * T8_B;
                bar_wait(bar + (ci & (A_S - 1)) * 8, (ci / A_S) & 1);
                if (on) {
                    // scores as fp16 pairs [j][row half], keys 8 j + 2 t, + 1, over the row's Q scale
                    __half2 sc[8][2];
#pragma unroll
                    for (int jj = 0; jj < 8; jj += A_JG) {
                        uint32_t c[A_JG][4];
                        const uint4 mq = lds4(sb + A_MQ);
#pragma unroll
                        for (int h = 0; h < 2; h++) {
                            const uint4* kp = reinterpret_cast<const uint4*>(sl + g * HD + ((g ^ h) & 1) * 64) + t;
                            const uint4 u = qp[h * 64], v = qp[h * 64 + 32];
                            const uint32_t a0[4] = {u.x, u.y, u.z, u.w}, a1[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
                            for (int j = 0; j < A_JG; j++) {
                                const uint4 b = kp[(jj + j) * 64];
                                if (h == 0) mma0(c[j], a0, b.x, b.y, mq); else mma(c[j], a0, b.x, b.y);
                                mma(c[j], a1, b.z, b.w);
                            }
                        }
#pragma unroll
                        for (int j = 0; j < A_JG; j++) {
                            const float4 k = reinterpret_cast<const float4*>(sl + T8_K)[(jj + j) * 4 + t];   // {S, -MAGIC S} of two keys
#pragma unroll
                            for (int r = 0; r < 2; r++)
                                sc[jj + j][r] = __floats2half2_rn(fmaf(__uint_as_float(c[j][2 * r]), k.x, k.y), fmaf(__uint_as_float(c[j][2 * r + 1]), k.z, k.w));
                        }
                    }
                    const uint4* vs = reinterpret_cast<const uint4*>(sl + T8_V) + t * 2;
                    const uint4 v0 = vs[0], v1 = vs[1];
                    uint32_t vz[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
                    float sv = 0x1p-6f;
                    const bool all = now < (span & 0xffff) && now >= (span >> 16);
                    if (GLOB && !all) {                      // keys that the row must not see. A row tile of a global layer is one token (nh = 16, att_launch), so its rows see the same keys: one
                        // mask for both. (Little code and no registers here: at the limit the sums would be spilled in every tile)
                        const int n = (sg->last < 0 ? at : sg->last) + 1 - now * KT - 2 * t;   // the lane sees its keys 8 j + e < n
#pragma unroll
                        for (int j = 0; j < 8; j++) {
                            const uint32_t seen = (8 * j < n ? 0xffffu : 0u) | (8 * j + 1 < n ? 0xffff0000u : 0u);
                            sc[j][0] = uh((hu(sc[j][0]) & seen) | (0xfbfffbffu & ~seen)), sc[j][1] = uh((hu(sc[j][1]) & seen) | (0xfbfffbffu & ~seen)), vz[j] &= seen;   // -65504, 0
                        }
                    }
                    if (GLOB || all)                         // (a V scale is 2^-14 x 256 at least: the bound is for a tile without a visible key)
                        sv = fmaxf(sv, hmaxf(__hmax2(__hmax2(__hmax2(uh(vz[0]), uh(vz[1])), __hmax2(uh(vz[2]), uh(vz[3]))), __hmax2(__hmax2(uh(vz[4]), uh(vz[5])), __hmax2(uh(vz[6]), uh(vz[7]))))));
                    else {                               // keys that a row must not see; the V scale counts visible keys only
                        const int nh = a.d.nh, r0 = at + g / nh, r1 = at + (g + 8) / nh, d0 = now * KT + 2 * t;
                        const int p[2] = {d0 - r0, d0 - r1};     // first key of the lane minus the row's position
                        const int ah[2] = {sg->last < 0 ? 0 : sg->last - r0, sg->last < 0 ? 0 : sg->last - r1};   // how far ahead it may look
#pragma unroll
                        for (int j = 0; j < 8; j++) {
                            const float2 w = h2(vz[j]);
                            uint32_t seen = 0;
#pragma unroll
                            for (int r = 0; r < 2; r++) {
                                const int k = p[r] + 8 * j;
                                const bool x0 = k > ah[r] || (!GLOB && k <= -WINDOW), x1 = k + 1 > ah[r] || (!GLOB && k + 1 <= -WINDOW);
                                const uint32_t y = hu(sc[j][r]);
                                sc[j][r] = uh((x0 ? 0xfbffu : y & 0xffffu) | (x1 ? 0xfbff0000u : y & 0xffff0000u));   // -65504
                                if (!x0) sv = fmaxf(sv, w.x), seen |= 0xffffu;
                                if (!x1) sv = fmaxf(sv, w.y), seen |= 0xffff0000u;
                            }
                            vz[j] &= seen;               // a key that is not there yet has any scale at all: weight 0 x infinity would not be 0
                        }
                        sv = shmax<32>(sv, 4);
                    }
                    // p = 2^(s - tile max), rounded so that p <= 1; times the V scale on 8 bits
                    float mx[2], ref[2], lt[2];
#pragma unroll
                    for (int r = 0; r < 2; r++)
                        mx[r] = hmaxf(__hmax2(__hmax2(__hmax2(sc[0][r], sc[1][r]), __hmax2(sc[2][r], sc[3][r])), __hmax2(__hmax2(sc[4][r], sc[5][r]), __hmax2(sc[6][r], sc[7][r]))));
#pragma unroll
                    for (int i = 1; i < 4; i <<= 1) {
                        const float x = __shfl_xor_sync(0xffffffffu, mx[0], i), y = __shfl_xor_sync(0xffffffffu, mx[1], i), z = __shfl_xor_sync(0xffffffffu, sv, i);
                        mx[0] = fmaxf(mx[0], x), mx[1] = fmaxf(mx[1], y), sv = fmaxf(sv, z);
                    }
                    uint32_t P[2][4];
                    {
                        const __half2 z = dup(__fdividef(254.f, sv));
                        __half2 md[2], l[2] = {dup(0.f), dup(0.f)};
                        uint32_t lo[2];
#pragma unroll
                        for (int r = 0; r < 2; r++) {
                            const __half mh = __float2half_rd(-(fmaxf(mx[r], -60000.f) * __half2float(__low2half(sq[r]))));   // no visible key: far below every real maximum
                            md[r] = __halves2half2(mh, mh), ref[r] = -__half2float(mh);
                        }
#pragma unroll
                        for (int j = 0; j < 8; j++) {
                            const __half2 w = __hmul2(uh(vz[j]), z);
                            // dither d: floor(x + d) = the low byte of 1024 + (x + d - 1/2), as long as that is not below 1023.75
                            const float d0 = (((j * 22) & 15) + 0.5f) * 0.0625f - 0.5f, d1 = (((j * 22 + 11) & 15) + 0.5f) * 0.0625f - 0.5f;
                            const __half2 d = __floats2half2_rn(d0 > -0.25f ? d0 : -0.25f, d1 > -0.25f ? d1 : -0.25f);
#pragma unroll
                            for (int r = 0; r < 2; r++) {
                                const __half2 p = h2ex2(__hfma2(sc[j][r], sq[r], md[r]));
                                l[r] = __hadd2(l[r], p);
                                const uint32_t b = hu(__hadd2(__hfma2(p, w, d), dup(1024.f)));
                                if (j & 1) P[j >> 2][(j & 2) + r] = __byte_perm(lo[r], b, 0x6420); else lo[r] = b;
                            }
                        }
                        const float2 l0 = __half22float2(l[0]), l1 = __half22float2(l[1]);
                        lt[0] = l0.x + l0.y, lt[1] = l1.x + l1.y;
                    }
                    if (decltype(early)::value)
#pragma unroll
                        for (int n = 0; n < 16; n++) old[n][0] = __ldcg(fv + n * 64), old[n][1] = __ldcg(fv + n * 64 + 32);
                    // o += f (sum + MAGIC); the offset off = MAGIC (f + ..) leaves before a rescale, at every fourth tile and at the end
                    float f[2], al[2];
                    bool move = false;
                    float4* const lo = reinterpret_cast<float4*>(sm + A_LO) + tid;   // global layers: these four are in the way of the scores, and wait in shared memory
                    if (LOADS) { const float4 x = *lo; L[0] = x.x, L[1] = x.y, off[0] = x.z, off[1] = x.w; }
#pragma unroll
                    for (int r = 0; r < 2; r++) {
                        const float m = fmaxf(M[r], ref[r]), be = ex2(ref[r] - m);
                        move |= m != M[r];
                        al[r] = ex2(M[r] - m), L[r] = fmaf(L[r], al[r], lt[r] * be), M[r] = m;
                        f[r] = be * sv * (1.f / 65024.f);   // 254 x 256
                    }
                    if (__any_sync(0xffffffffu, move) || (now & 3) == 0) {
#pragma unroll
                        for (int n = 0; n < 16; n++)
#pragma unroll
                            for (int e = 0; e < 4; e++) o[n][e] = (o[n][e] - off[e >> 1]) * al[e >> 1];
                        off[0] = off[1] = 0.f;
                    }
                    const uint4 mq = lds4(sb + A_MQ);
                    constexpr int G = LOADS ? 2 : 1;          // fragments at a time
#pragma unroll
                    for (int n = 0; n < 16; n += G) {
                        uint4 v[G];
                        uint32_t c[G][4];
#pragma unroll
                        for (int i = 0; i < G; i++) v[i] = *reinterpret_cast<const uint4*>(sl + 8192 + (LOADS ? v_base(n, lane) : lane * 16) + (n + i) * 512);
                        if (LOADS && n + G == 16) bar_arrive_flat(bar + (A_S + (ci & (A_S - 1))) * 8);   // the slot has been read: room for the next tile
#pragma unroll
                        for (int i = 0; i < G; i++) mma_u8_0(c[i], P[0], v[i].x, v[i].y, mq);
#pragma unroll
                        for (int i = 0; i < G; i++) mma_u8(c[i], P[1], v[i].z, v[i].w);
#pragma unroll
                        for (int i = 0; i < G; i++)
#pragma unroll
                            for (int e = 0; e < 4; e++) o[n + i][e] = fmaf(__uint_as_float(c[i][e]), f[e >> 1], o[n + i][e]);
                    }
                    off[0] = fmaf(MAGIC, f[0], off[0]), off[1] = fmaf(MAGIC, f[1], off[1]);
                    if (LOADS) *lo = make_float4(L[0], L[1], off[0], off[1]);
                }
                if (!LOADS || !on) bar_arrive(bar + (A_S + (ci & (A_S - 1))) * 8);
                fill(ci + A_LA);
                if (LOADS) run -= 0xffffu; else tile++;
                ci++;
            };
            const bool again = (sg->fold & 1) && (tile / sg->st) * sg->st > sg->t0;   // there are folded values
            constexpr bool EARLY = !DEC && F == KV_I8;        // (a second copy of the loop's body: too much code for the global kernel, whose segments are long)
            const bool ask = EARLY && again && sg->b == sg->t1 && !(sg->fold & (GOES_ON | SAME_TILE));
#pragma unroll 1
            while (LOADS ? run > 0xffffu : tile < end - ask) if constexpr (WIDE) wide_step(); else tile_step(No());
            if (LOADS) tile = (int)(run & 0xffffu);
            if constexpr (EARLY) if (ask) tile_step(Yes());
            if (tile < goal(tile - 1) || (sg->fold & SAME_TILE)) break;   // the next entry goes on with it
            if (warp * 16 >= sg->nrow) continue;
            // ---- end of the segment (or half): its mean in fp16, then folded, or left as a part. All that this needs is worked out here, and both folds
            // are the same code: what lives through the loop over the tiles costs it registers, and code that is not in the instruction cache costs more
            const bool fold = sg->fold & 1, last = tile >= sg->t1;
            bool open = false, hold = false, second = false;   // a first half: the next part completes it; the second half follows here. A second half, its first one is held
            if (const int half = GLOB ? half_of(sg->st) : 0; half) {
                const int base = (tile - 1) / sg->st * sg->st;
                if (tile <= base + half) hold = !last, open = last && tile == base + half && (sg->fold & 2);
                else second = sg->t0 < base + half;
            }
            if (LOADS) { const float4 x = reinterpret_cast<const float4*>(sm + A_LO)[tid]; L[0] = x.x, L[1] = x.y, off[0] = x.z, off[1] = x.w; }
            uint32_t v[16][2];
#pragma unroll
            for (int r = 0; r < 2; r++) {
                const bool any = M[r] > -100.f;          // a visible key
                L[r] = any ? shadd<4>(L[r]) : shadd<4>(0.f), M[r] = any ? M[r] : -1e37f;
                const float in = any ? 1.f / L[r] : 0.f;
#pragma unroll
                for (int n = 0; n < 16; n++) v[n][r] = hu(__floats2half2_rn((o[n][2 * r] - off[r]) * in, (o[n][2 * r + 1] - off[r]) * in));
            }
            uint32_t* const hv = GLOB ? fv + (size_t)grid * PART_B / 4 : fv;   // the place of a first half
            float4* const hm = reinterpret_cast<float4*>(a.fold + (size_t)2 * grid * PART_B) + (size_t)blockIdx.x * FOLD_TH + tid;
#pragma unroll 1
            for (int level = GLOB ? 0 : 1; level < 2; level++) {   // behind its first half, then behind the segments before
                if (level ? !fold || hold : !second) continue;
                if (GLOB && !level) { const float4 e = __ldcg(hm); FM[0] = e.x, FL[0] = e.y, FM[1] = e.z, FL[1] = e.w; }
                else if (GLOB) { const float4 e = again ? __ldcg(hm + (size_t)grid * FOLD_TH) : make_float4(-1e37f, 0.f, -1e37f, 0.f); FM[0] = e.x, FL[0] = e.y, FM[1] = e.z, FL[1] = e.w; }
                const float w0 = fold_ml(FM[0], FL[0], M[0], L[0]), w1 = fold_ml(FM[1], FL[1], M[1], L[1]);
                if (!level || again) {
                    const uint32_t* q = level ? fv : hv;
                    if (!ask)
#pragma unroll
                        for (int n = 0; n < 16; n++) old[n][0] = __ldcg(q + n * 64), old[n][1] = __ldcg(q + n * 64 + 32);
#pragma unroll
                    for (int n = 0; n < 16; n++) v[n][0] = fold_v(old[n][0], v[n][0], w0), v[n][1] = fold_v(old[n][1], v[n][1], w1);
                }
                M[0] = FM[0], M[1] = FM[1], L[0] = FL[0], L[1] = FL[1];
            }
            if (hold || (fold && !last)) {
                uint32_t* const q = hold ? hv : fv;
                if (GLOB) hm[hold ? 0 : (size_t)grid * FOLD_TH] = make_float4(M[0], L[0], M[1], L[1]);
#pragma unroll
                for (int n = 0; n < 16; n++) q[n * 64] = v[n][0], q[n * 64 + 32] = v[n][1];
                if (!last) zero();
                continue;
            }
            if (part >= 0) {
                char* p = a.part + (size_t)part++ * PART_B;
                if (open) L[0] = __int_as_float(__float_as_int(L[0]) | 0x80000000), L[1] = __int_as_float(__float_as_int(L[1]) | 0x80000000);   // (0 too)
                if (t == 0) reinterpret_cast<float2*>(p)[warp * 16 + g] = make_float2(M[0], L[0]), reinterpret_cast<float2*>(p)[warp * 16 + g + 8] = make_float2(M[1], L[1]);
                uint32_t* z = reinterpret_cast<uint32_t*>(p + PART_O + warp * 4096) + lane;
#pragma unroll
                for (int n = 0; n < 16; n++) z[n * 64] = v[n][0], z[n * 64 + 32] = v[n][1];
                if (!last) zero();
                continue;
            }
            if (DEC || KEYS == KEYS_FRONT) continue;     // these plans have parts only
            const int nh = a.d.nh;
#pragma unroll
            for (int r = 0; r < 2; r++) {
                const int in = warp * 16 + g + 8 * r, row = sg->row0 + in, tk = sg->tok + row / nh, col = (sg->kv * nh + row % nh) * HD + 2 * t;
                float am = 0.f;
                if (in < sg->nrow) {
                    const uint32_t* gt = reinterpret_cast<const uint32_t*>(a.x + (size_t)tk * a.ldx + (a.at.g[sg->kv] + row % nh) * HD + 2 * t);
                    uint32_t* y = reinterpret_cast<uint32_t*>(a.y + (size_t)tk * a.ldy + col);
                    uint32_t gv[16];
#pragma unroll
                    for (int n = 0; n < 16; n++) gv[n] = a.gate ? gt[n * 4] : 0u;
#pragma unroll
                    for (int n = 0; n < 16; n++) y[n * 4] = gated(v[n][r], gv[n], a.gate, am);
                }
                am = shmax<4>(am);
                if (nh == 16) { am = shmax<32>(am, 4); if (lane == 0) raise(a.amax + tk, am); }
                else if (t == 0 && in < sg->nrow) raise(a.amax + tk, am);
            }
        }
    }
    if (!nsplit) return;
    grid_barrier(a.sync, grid);

    // ---- stage 2: a block takes a row tile of a split unit, each of its first 8 warps 2 x 8 dims (n = 2 warp, + 1) of its 16 rows
    constexpr int KEEP = A_KEEP;
    uint32_t kept[KEEP][2][2];
    float* rowmax = reinterpret_cast<float*>(sm + F_SMEM<F> - 1024);   // [warp][16]
#pragma unroll 1
    for (int it = blockIdx.x, k = 0; it < nsplit; it += grid, k++) {
        const AttSplit s = a.split[it];
        const int nh = a.d.nh, nparts = s.nparts + s.nparts2;
        // the tile's share of every part through shared memory, all loads at once; short loops: code that runs once is fetched once
        float M[2] = {-1e37f, -1e37f}, L[2] = {0.f, 0.f};
        uint32_t o[2][2] = {}, h[2][2];                       // [n][row half]; h: a first half whose second one is still to come
        float HM[2], HL[2];
        bool open = false, first = true;
        char* const fr = KEYS == KEYS_REST && s.front ? a.front_in + (size_t)(s.tok + s.row0 / nh) * FRONT_B : nullptr;
        uint4 fx[2], fy[2];                                   // [the fold, a first half behind it]
        if (KEYS == KEYS_REST && fr && warp < 8)              // asked for beside the parts
#pragma unroll
            for (int i = 0; i < 2; i++) if (i < s.front) fx[i] = ld4v(fr + i * a.front_half + tid * 16), fy[i] = ld4v(fr + i * a.front_half + 4096 + g * 16);
        constexpr int SLOT = 4096 + 128, AHEAD = 21;          // bytes of a part: values, then {max, weight} of 16 rows
        static_assert(AHEAD * SLOT <= F_SMEM<F> - 1024, "the rows' largest values lie behind the staged parts");
        uint32_t gt[2][2] = {};                               // the gate's rows, asked for together with the parts
        if (warp < 8)
#pragma unroll
            for (int r = 0; r < 2; r++) {
                const int row = s.row0 + min(g + 8 * r, s.nrow - 1);
                const uint32_t* q = reinterpret_cast<const uint32_t*>(a.x + (size_t)(s.tok + row / nh) * a.ldx + (a.at.g[s.kv] + row % nh) * HD + 16 * warp + 2 * t);
                if (!GIN && KEYS != KEYS_FRONT && a.gate) gt[0][r] = q[0], gt[1][r] = q[4];
            }
        char* const gw = GIN == 2 ? a.gate_in + gate_at(((a.kv0 + s.kv) * 16 + g) * 8 + (warp & 7), s.tok + s.row0 / nh) + t * 4
                       : GIN ? a.gate_in + ((size_t)(s.tok + s.row0 / nh) * a.nkv + a.kv0 + s.kv) * (HD * 32) + (tid & 255) * 16 : nullptr;   // (tid: of the first 8 warps)
        constexpr size_t GN = gate_at(64, 0);       // (tiles) from head g to head g + 8
        auto gate_word = [&] { return GIN == 2 ? make_uint4(ld1v(gw), ld1v(gw + 16), ld1v(gw + GN), ld1v(gw + GN + 16)) : ld4v(gw); };
        uint4 gn = make_uint4(EMPTY16, 0, 0, 0);
        if (GIN && warp < 8) gn = gate_word();                   // asked for now, needed behind the parts
#pragma unroll 1
        for (int i = 0; i < nparts; i += AHEAD) {
            const int m = min(AHEAD, nparts - i);
#pragma unroll 1
            for (int j = 0; j < m; j++) {
                const int e = i + j - s.nparts, w = e < 0 ? s.w : s.w2;   // from 0 on: the branch's own parts
                const char* q = a.part + (size_t)(e < 0 ? s.part + i + j : s.part2 + e) * PART_B;
                if (tid < SLOT / 16) cp16(sb + j * SLOT + tid * 16, tid < 256 ? q + PART_O + w * 4096 + tid * 16 : q + w * 128 + (tid - 256) * 16);
            }
            cp_commit();
            cp_wait<0>();
            __syncthreads();
            if (KEYS == KEYS_REST && fr && warp < 8 && !i) {  // the fold of the segments before the first part here
#pragma unroll
                for (int k = 0; k < 2; k++) {
                    if (k >= s.front) continue;
                    char* const f = fr + k * a.front_half;
                    for (Patience wait; !arrived(fx[k], EMPTY16) || !arrived(fy[k], EMPTY16); wait()) fx[k] = ld4v(f + tid * 16), fy[k] = ld4v(f + 4096 + g * 16);
                    if (a.front_clear) st4v(f + tid * 16, make_uint4(EMPTY16, EMPTY16, EMPTY16, EMPTY16));
                }
                o[0][0] = fx[0].x, o[0][1] = fx[0].y, o[1][0] = fx[0].z, o[1][1] = fx[0].w, first = false;
                M[0] = __uint_as_float(fy[0].x), L[0] = __uint_as_float(fy[0].y), M[1] = __uint_as_float(fy[0].z), L[1] = __uint_as_float(fy[0].w);
                if (s.front > 1) {
                    h[0][0] = fx[1].x, h[0][1] = fx[1].y, h[1][0] = fx[1].z, h[1][1] = fx[1].w, open = true;
                    HM[0] = __uint_as_float(fy[1].x), HL[0] = __uint_as_float(fy[1].y), HM[1] = __uint_as_float(fy[1].z), HL[1] = __uint_as_float(fy[1].w);
                }
            }
            if (warp < 8)
#pragma unroll 1
                for (int j = 0; j < m; j++) {
                    const char* q = sm + j * SLOT;
                    const float2* e = reinterpret_cast<const float2*>(q + 4096) + g;
                    const uint32_t* z = reinterpret_cast<const uint32_t*>(q + warp * 512) + lane;
                    float m[2] = {e[0].x, e[8].x}, l[2] = {e[0].y, e[8].y};
                    uint32_t x[2][2] = {{z[0], z[32]}, {z[64], z[96]}};
                    if (GLOB && open) {
#pragma unroll
                        for (int r = 0; r < 2; r++) {
                            const float w = fold_ml(HM[r], HL[r], m[r], l[r]);
                            x[0][r] = fold_v(h[0][r], x[0][r], w), x[1][r] = fold_v(h[1][r], x[1][r], w), m[r] = HM[r], l[r] = HL[r];
                        }
                    }
                    open = GLOB && __float_as_int(e[0].y) < 0;       // of all rows of a part or of none
#pragma unroll
                    for (int r = 0; r < 2; r++) {
                        if (open) { HM[r] = m[r], HL[r] = fabsf(l[r]), h[0][r] = x[0][r], h[1][r] = x[1][r]; continue; }
                        const float w = fold_ml(M[r], L[r], m[r], l[r]);
                        o[0][r] = first ? x[0][r] : fold_v(o[0][r], x[0][r], w), o[1][r] = first ? x[1][r] : fold_v(o[1][r], x[1][r], w);
                    }
                    first &= open;
                }
            __syncthreads();
        }
        if (KEYS == KEYS_REST && fr && a.front_clear && warp == 0 && t < s.front) st4v(fr + t * a.front_half + 4096 + g * 16, make_uint4(EMPTY16, EMPTY16, EMPTY16, EMPTY16));   // all have read it (t: 0, 1)
        if (KEYS == KEYS_FRONT) {                             // to the card of its K/V head
            char* const to = a.front_out[s.kv] + (size_t)(s.tok + s.row0 / nh) * FRONT_B;
            if (warp < 8) st4v(to + tid * 16, make_uint4(filled(o[0][0]), filled(o[0][1]), filled(o[1][0]), filled(o[1][1])));
            if (warp == 0 && t == 0) st4v(to + 4096 + g * 16, make_uint4(__float_as_uint(M[0]), __float_as_uint(L[0]), __float_as_uint(M[1]), __float_as_uint(L[1])));
            if (warp < 8 && open) {
                st4v(to + a.front_half + tid * 16, make_uint4(filled(h[0][0]), filled(h[0][1]), filled(h[1][0]), filled(h[1][1])));
                if (warp == 0 && t == 0) st4v(to + a.front_half + 4096 + g * 16, make_uint4(__float_as_uint(HM[0]), __float_as_uint(HL[0]), __float_as_uint(HM[1]), __float_as_uint(HL[1])));
            }
            continue;
        }
        if (warp < 8) {
        if (GIN) {
            for (Patience wait; !arrived(gn, EMPTY16); wait()) gn = gate_word();
            if (GIN == 2) st1v(gw, EMPTY16), st1v(gw + 16, EMPTY16), st1v(gw + GN, EMPTY16), st1v(gw + GN + 16, EMPTY16);
            else if (a.gate_clear) st4v(gw, make_uint4(EMPTY16, EMPTY16, EMPTY16, EMPTY16));
            gt[0][0] = gn.x, gt[1][0] = gn.y, gt[0][1] = gn.z, gt[1][1] = gn.w;
        }
#pragma unroll
        for (int r = 0; r < 2; r++) {
            const int row = s.row0 + g + 8 * r, tk = s.tok + row / nh, col = (s.kv * nh + row % nh) * HD + 16 * warp + 2 * t;
            const bool ok = g + 8 * r < s.nrow;
            float am = 0.f;
#pragma unroll
            for (int n = 0; n < 2; n++) {
                uint32_t w2 = 0;
                if (ok) {
                    w2 = gated(o[n][r], gt[n][r], a.gate, am);
                    if (!DEC) *reinterpret_cast<uint32_t*>(a.y + (size_t)tk * a.ldy + col + 8 * n) = w2;
                }
                if (DEC) kept[k & (KEEP - 1)][n][r] = w2;
            }
            am = shmax<4>(am);
            if (t == 0) rowmax[warp * 16 + g + 8 * r] = am;
        }
        }
        __syncthreads();
        if (warp == 0) {                                     // per row, or for the one token of the tile
            const bool ok = lane < s.nrow;
            float m = 0.f;
            if (ok)
#pragma unroll
                for (int i = 0; i < 8; i++) m = fmaxf(m, rowmax[i * 16 + lane]);
            if (nh == 16) m = shmax<32>(m);
            if (nh == 16 ? lane == 0 : ok) raise(a.amax + s.tok + (s.row0 + lane) / nh, m);
        }
        __syncthreads();
    }
    if (!DEC) return;
    grid_barrier(a.sync, grid);

    // ---- stage 3
    int* sum = reinterpret_cast<int*>(sm);                    // [warp][pair of heads]
#pragma unroll 1
    for (int it = blockIdx.x, k = 0; it < nsplit; it += grid, k++) {
        const AttSplit s = a.split[it];
        const int nh = a.d.nh;
        if (warp < 8)
#pragma unroll
        for (int r = 0; r < 2; r++) {
            const int row = s.row0 + g + 8 * r, tk = s.tok + row / nh, col = (s.kv * nh + row % nh) * HD + 16 * warp + 2 * t;
            int ss = 0;
            if (g + 8 * r < s.nrow) {
                const float inv = 1.f / a8_scale(__ldcg(a.amax + tk));
#pragma unroll
                for (int n = 0; n < 2; n++) {
                    const float2 q = b2(kept[k & (KEEP - 1)][n][r]);
                    const int c0 = a8(q.x, inv), c1 = a8(q.y, inv);
                    *reinterpret_cast<uint16_t*>(a.yq + (size_t)tk * a.d.nq * HD + x_pos(col + 8 * n)) = (uint16_t)bytes4(c0, c1, 0, 0);
                    ss += c0 + c1;
                }
            }
            ss += __shfl_xor_sync(0xffffffffu, ss, 1), ss += __shfl_xor_sync(0xffffffffu, ss, 2), ss += __shfl_xor_sync(0xffffffffu, ss, 4);
            if ((lane & 7) == 0) sum[warp * 8 + (g >> 1) + 4 * r] = ss;
        }
        __syncthreads();
        if (tid < 8 && 2 * tid < s.nrow) {
            int v = 0;
#pragma unroll
            for (int i = 0; i < 8; i++) v += sum[i * 8 + tid];
            const int row = s.row0 + 2 * tid;
            a.ys[(size_t)((s.kv * nh + row % nh) >> 1) * a.lds + s.tok + row / nh] = (float)v;
        }
        __syncthreads();
    }
}

#ifndef GL_ON_HOST
// The launch of a form of it on a card's SMs (attention.cu, compiled with an option of its own). format: of the keys, KvFormat; those that are not the default's: attention_small.cu, attention_wide.cu
void att_launch(cudaStream_t st, int dev, int sms, const AttP& a, bool global, bool dec, int keys, int format);
void att_launch_small(cudaStream_t st, int dev, int sms, const AttP& a, bool dec);
void att_launch_wide(cudaStream_t st, int dev, int sms, const AttP& a, bool global, bool dec, int keys);
#endif

}  // namespace gl
