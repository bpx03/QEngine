// arch: public (kernel benches in tools/glimmer)
// Window attention of a decode step on one card ([gl15-win-par]): k_attention<false, true> (attention.cuh) with the same plan, tables and stages, but another stage 1.
// There a row tile's warp walks the four key tiles of a segment one behind the other, and 8 of a block's 12 warps have no rows (units of 4 row tiles at 16 rows).
// What a tile gives a row tile does not depend on the sums so far: scores, the weights P as bytes, the tile's maximum, weight and V scale. Only P x V into the fp32 sums is
// a chain. HELP: the warps without rows make these for the tiles ahead of their row warp, which takes them from shared memory and only multiplies and adds. Same
// operations on the same values in the same order: same bits.
//   who makes the scores of a segment's tiles (tile - first tile, mod 4): 3 helpers a row tile: row warp, helper 0, 1, 2; 2 helpers: row warp, 0, 1, 0; 1: row warp, 0, ..
//   hand-over [row tile][slot of the key tile]: P 2 x 16 B a lane, then {the rows' maxima as fp16, weight of row half 0, 1, V scale}; a flag = the tile's number in the block + 1
// Tiles are asked for up to four ahead as their slots get free, without waiting (a helper needs the tile behind the row warp's at once).
#pragma once
#include "attention.cuh"

namespace gl {

constexpr int W_Q = A_S * T8_B, W_H = W_Q + 4 * 2048, W_HB = 3 * 512;   // Q rows of 12 row tiles; with helpers of 4, then the hand-overs
constexpr int W_BAR = W_Q + 32768, W_MQ = W_BAR + 2 * A_S * 8, W_FL = W_MQ + 16, W_QF = W_FL + 64, W_SMEM = W_QF + 16;   // W_QF: by row tile, the entry whose Q is in shared memory, + 1
static_assert(W_H + 4 * A_S * W_HB <= W_BAR && UROWS * HD <= 32768 && W_SMEM <= 101376, "shared memory of an SM");

#ifndef GL_ON_HOST
DI bool bar_test(unsigned at, unsigned parity) {
    uint32_t ok;
    asm volatile("{ .reg .pred p; mbarrier.test_wait.parity.shared.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }" : "=r"(ok) : "r"(at), "r"(parity) : "memory");
    return __all_sync(0xffffffffu, ok != 0u);
}
DI void grid_barrier_nf(unsigned* s, int grid) {            // grid_barrier without its fence (account arms: may read what is not stored yet)
    __syncthreads();
    if (threadIdx.x == 0) {
        const unsigned e = atomicInc(s, (unsigned)grid * (1u << 20) - 1) / grid;
        const long long c0 = clock64();
        unsigned v;
        do {
            asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(s) : "memory");
            if (v / grid == e && clock64() - c0 > (1ll << 34)) __trap();
        } while (v / grid == e);
    }
    __syncthreads();
}
DI uint32_t lds1v(unsigned s) { uint32_t v; asm volatile("ld.volatile.shared.u32 %0, [%1];" : "=r"(v) : "r"(s) : "memory"); return v; }
DI void sts1v(unsigned s, uint32_t v) { asm volatile("st.volatile.shared.u32 [%0], %1;" ::"r"(s), "r"(v) : "memory"); }

// STAMP (bench): clocks from the block's start by warp, stamp [block][warp][W_ST]: 0 rows stored, 1 behind barrier 1, 2 Q there; per tile of the first four 3 + 4 i: the tile is there,
// + 1: P made or taken, + 2: multiplied and added, + 3: its slot given back; 19 parts written, 20 behind barrier 2, 21 folded, 22 behind barrier 3, 23 the end
constexpr int W_ST = 28;                                     // 24: a row tile's parts staged, 25: folded (before the gate)
// COPY 1: in a block of at most four key tiles whose row tiles leave warps without rows, those warps copy the tiles, all four at once: a warp that asks for copies stands still
// until they are taken (about 1,000 clocks a tile), and today every warp asks. 2: the tiles that hold no key of this step are asked for before barrier 1
// QF: the row warps ask for their Q rows before anybody asks for a key tile: an SM gets its bytes from L2 in the order asked (A3: Q came 4,300 to 4,600 clocks behind barrier 1, behind the tiles)
// F2: a row tile is folded by two blocks, 64 dims each, when the card has the blocks (stage 2 waits for its slowest block: 7,800 clocks, A2); the sums of 256 columns are then added by both
// NOF (account): barriers without a fence, bits 1, 2, 4 = barrier 1, 2, 3. Stamps 26: a word that nobody wrote, loaded past L1 right behind barrier 1; 27: the row tile's token there
template <bool HELP, bool STAMP = false, int COPY = 0, bool QF = false, bool F2 = false, int NOF = 0> __global__ void __launch_bounds__(A_TH<false>, 1)
k_window(const __grid_constant__ AttP a, long long* stamp = nullptr) {
    const long long c00 = STAMP ? clock64() : 0;
    auto mark = [&](int k) { if (STAMP && (threadIdx.x & 31) == 0) stamp[((size_t)blockIdx.x * UTILES + (threadIdx.x >> 5)) * W_ST + k] = clock64() - c00; };
    extern __shared__ __align__(128) char sm[];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3, grid = gridDim.x;
    const int s0 = a.off[blockIdx.x], s1 = a.off[blockIdx.x + 1], nsplit = a.off[grid + 1], T = a.off[grid + 2];
    att_prep<false, KEYS_ALL>(a, T, a.off[grid + 3]);
    mark(0);
    const unsigned sb = sma(sm), bar = sb + W_BAR;            // barriers full[4], empty[4]
    if (tid == 0) *reinterpret_cast<uint4*>(sm + W_MQ) = make_uint4(MAGIC_BITS, MAGIC_BITS, MAGIC_BITS, MAGIC_BITS);
    if (tid < 20) reinterpret_cast<uint32_t*>(sm + W_FL)[tid] = 0u;
    const int NF = F2 && nsplit && 2 * nsplit <= grid ? 2 : 1;   // blocks that fold a row tile
    if (NF == 2 && tid < 16)                               // the sums of 256 columns are added by two blocks
        for (int tk = blockIdx.x; tk < T; tk += grid) a.ys[(size_t)tid * a.lds + tk] = 0.f;
    int rmax = 0, ntile = 0;                                   // row tiles of the block's largest entry; its key tiles
    if (COPY)
        for (int i = s0; i < s1; i++) {
            const AttSeg* e = a.seg + i;
            rmax = max(rmax, e->w0 != 0 || e->w1 != UTILES ? UTILES : (e->nrow + 15) >> 4), ntile += e->b - e->a;
        }
    const bool few = COPY && s0 < s1 && rmax < UTILES && ntile <= A_S;
    const int cw = few ? rmax : 0, NC = (UTILES - cw) * 32;    // the threads that copy: from warp cw on
    if (tid == 0)
        for (int i = 0; i < A_S; i++) {
            bar_init(bar + i * 8, NC);
            bar_init(bar + (A_S + i) * 8, A_W);
        }
    if (s0 < s1) { const AttSeg* e = a.seg + s0; touch(e), touch(e + 1); touch(reinterpret_cast<const uint32_t*>(e->win) + a.layer * a.nkv); }
    if (blockIdx.x < nsplit) touch(a.split + blockIdx.x);
    if (COPY == 2) __syncthreads();

    // ---- stage 1
    auto key_tile = [&](const AttSeg* s, int tile) {
        const int copy = -1 - s->last, i = tile - s->pos / KT;
        if (copy > 0 && i >= 0) return tail_at<false>(a, a.layer, copy, s->kv, i);
        return ring_tile(s->win, a, s->kv, tile);
    };
    // every thread copies its bytes of the next tile of the block's stream. must: wait for the slot; else only if it is free
    int fs = s0, ft = s0 < s1 ? a.seg[s0].a : 0, fi = 0, ci = 0;
    auto fill = [&](bool must) {
        if (fs == s1) return false;
        const int sl = fi & (A_S - 1), rnd = fi / A_S;
        if (rnd) {
            if (must) bar_wait(bar + (A_S + sl) * 8, (rnd - 1) & 1);
            else if (!bar_test(bar + (A_S + sl) * 8, (rnd - 1) & 1)) return false;
        }
        const AttSeg* s = a.seg + fs;
        if (few) {
            if (warp >= cw) {
                const char* src = key_tile(s, ft);
#pragma unroll 1
                for (int i = tid - cw * 32; i < T8_B / 16; i += NC) cp16(sb + sl * T8_B + i * 16, src + i * 16);
                bar_arrive_copies(bar + sl * 8);
            }
        } else {
            const char* src = key_tile(s, ft);
            const unsigned d = sb + sl * T8_B + tid * 16;
#pragma unroll
            for (int i = 0; i < 3; i++)
                if (tid + i * A_TH<false> < T8_B / 16) cp16(d + i * A_TH<false> * 16, src + (tid + i * A_TH<false>) * 16);
            bar_arrive_copies(bar + sl * 8);
        }
        if (++ft == s->b) { fs++; if (fs < s1) ft = a.seg[fs].a; }
        fi++;
        return true;
    };
    const int LA = HELP || few ? A_S : A_LA;
    if (COPY == 2 && few)                                    // tiles before the step's first position, not in a private copy: nobody writes them in this launch
#pragma unroll 1
        while (fs < s1 && ft < a.seg[fs].pos / KT) fill(true);
    if (NOF & 1) grid_barrier_nf(a.sync, grid); else grid_barrier(a.sync, grid);
    mark(1);
    if (STAMP) { const int u = __ldcg(a.off + grid + 2); if ((threadIdx.x & 31) == 0) stamp[((size_t)blockIdx.x * UTILES + (threadIdx.x >> 5)) * W_ST + 26] = clock64() - c00 + (u & 0); }
    if (!QF)
#pragma unroll 1
        while (fi < LA && fill(true)) {}
    __half2 sq[2] = {dup(0.f), dup(0.f)};
    unsigned span = 0;
    int at = 0, part = -1;
    float FM[2] = {-1e37f, -1e37f}, FL[2] = {0.f, 0.f};
    float M[2], L[2], off[2], o[16][4];
    auto zero = [&] {
        M[0] = M[1] = -1e37f, L[0] = L[1] = off[0] = off[1] = 0.f;
#pragma unroll
        for (int n = 0; n < 16; n++) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.f;
    };
#pragma unroll 1
    for (int is = s0; is < s1; is++) {
        const AttSeg* const sg = a.seg + is;
        const bool on = warp >= sg->w0 && warp < sg->w1 && warp * 16 < sg->nrow;
        // the warps without rows: helper hk of row tile rw
        const int R = (sg->nrow + 15) >> 4;
        const bool help = HELP && R <= 4 && sg->w0 == 0 && sg->w1 == UTILES && !(sg->fold & (GOES_ON | SAME_TILE));
        const int nhl = help ? min(3, (UTILES - R) / R) : 0;
        const int hk = help && warp >= R ? (warp - R) / R : -1, rw = hk >= 0 ? (warp - R) % R : warp;
        const bool helper = hk >= 0 && hk < nhl;
        const uint4* const qp = reinterpret_cast<const uint4*>(sm + W_Q + rw * 2048) + lane;
        if (!(sg->fold & GOES_ON)) part = sg->part, FM[0] = FM[1] = -1e37f, FL[0] = FL[1] = 0.f, zero();
        const bool rows = !(sg->fold & GOES_ON) && (warp * 16 < sg->nrow || helper);
        uint4 qv[4] = {};
        float qs0 = 0.f, qs1 = 0.f;
        if (rows) {                                          // asked for; used behind the first copies' requests
            const int nh = a.d.nh;
            at = a.tok[sg->tok + (sg->row0 + rw * 16) / nh].pos;
            const size_t qt = (size_t)sg->kv * a.qcap + sg->rt + rw;
            if (!helper) {
                const uint4* q = reinterpret_cast<const uint4*>(a.q8 + qt * 2048) + lane;
#pragma unroll
                for (int i = 0; i < 4; i++) qv[i] = __ldcg(q + i * 32);
            }
            qs0 = __ldcg(a.qs + qt * 16 + g), qs1 = __ldcg(a.qs + qt * 16 + g + 8);
            if (STAMP && is == s0 && (threadIdx.x & 31) == 0) stamp[((size_t)blockIdx.x * UTILES + (threadIdx.x >> 5)) * W_ST + 27] = clock64() - c00 + (at & 0);
        }
        if (QF && is == s0) {
            __syncthreads();
#pragma unroll 1
            while (fi < LA && fill(true)) {}
        }
        if (rows) {
            const int nh = a.d.nh;
            span = ((sg->last >= 0 ? sg->last : at) + 1) / KT | ((max(0, at + 15 / nh - WINDOW + 1) + KT - 1) / KT) << 16;
            if (!helper) {
#pragma unroll
                for (int i = 0; i < 4; i++) const_cast<uint4*>(qp)[i * 32] = qv[i];
                if (HELP && QF && lane == 0) sts1v(sb + W_QF + rw * 4, (uint32_t)(is + 1));
            }
            sq[0] = dup(qs0), sq[1] = dup(qs1);
        }
        if (HELP && !QF) __syncthreads();                    // the helpers read their row tile's Q
        if (HELP && QF && helper) while (lds1v(sb + W_QF + rw * 4) != (uint32_t)(is + 1)) {}
        mark(2);
        int tile = sg->a;
        uint32_t* const fv = reinterpret_cast<uint32_t*>(a.fold + (size_t)blockIdx.x * PART_B + PART_O + warp * 4096) + lane;
#pragma unroll 1
        while (tile < sg->b) {
            auto goal = [&](int tile) { return min(sg->t1, (tile / sg->st + 1) * sg->st); };
            const int end = min(goal(tile), sg->b);
            uint32_t old[16][2];
            auto tile_step = [&] {
                const int slot = ci & (A_S - 1), pos = (tile - sg->a) & 3;
                const int mk = few ? (pos < 2 || !nhl ? -1 : nhl >= 2 ? pos - 2 : pos == 3 ? 0 : -1)   // the helpers copy first: the row warp makes the first two tiles itself
                             : nhl == 3 ? pos - 1 : nhl == 2 ? (pos == 0 ? -1 : pos == 2 ? 1 : 0) : nhl == 1 ? (pos & 1) - 1 : -1;   // the helper that makes this tile's scores, -1: the row warp
                const bool make = (on && mk < 0) || (helper && mk == hk);
#pragma unroll 1
                while (fi <= ci) fill(true);
#pragma unroll 1
                while (fi < ci + LA && fill(false)) {}
                const char* sl = sm + slot * T8_B;
                const unsigned hb = sb + W_H + (rw * A_S + slot) * W_HB + lane * 16, fl = sb + W_FL + (rw * A_S + slot) * 4;
                uint32_t P[2][4], mdw = 0u;
                float lt[2] = {0.f, 0.f}, sv = 0x1p-6f;
                if (make || on) bar_wait(bar + slot * 8, (ci / A_S) & 1);
                const int sk = 3 + 4 * (ci & 3);
                if (ci < 4) mark(sk);
                if (make) {
                    // scores as fp16 pairs [j][row half], keys 8 j + 2 t, + 1, over the row's Q scale
                    __half2 sc[8][2];
#pragma unroll
                    for (int jj = 0; jj < 8; jj += A_JG) {
                        uint32_t c[A_JG][4];
                        const uint4 mq = lds4(sb + W_MQ);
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
                    const bool all = tile < (span & 0xffff) && tile >= (span >> 16);
                    if (all)
                        sv = fmaxf(sv, hmaxf(__hmax2(__hmax2(__hmax2(uh(vz[0]), uh(vz[1])), __hmax2(uh(vz[2]), uh(vz[3]))), __hmax2(__hmax2(uh(vz[4]), uh(vz[5])), __hmax2(uh(vz[6]), uh(vz[7]))))));
                    else {                               // keys that a row must not see; the V scale counts visible keys only
                        const int nh = a.d.nh, r0 = at + g / nh, r1 = at + (g + 8) / nh, d0 = tile * KT + 2 * t;
                        const int p[2] = {d0 - r0, d0 - r1};
                        const int ah[2] = {sg->last < 0 ? 0 : sg->last - r0, sg->last < 0 ? 0 : sg->last - r1};
#pragma unroll
                        for (int j = 0; j < 8; j++) {
                            const float2 w = h2(vz[j]);
                            uint32_t seen = 0;
#pragma unroll
                            for (int r = 0; r < 2; r++) {
                                const int k = p[r] + 8 * j;
                                const bool x0 = k > ah[r] || k <= -WINDOW, x1 = k + 1 > ah[r] || k + 1 <= -WINDOW;
                                const uint32_t y = hu(sc[j][r]);
                                sc[j][r] = uh((x0 ? 0xfbffu : y & 0xffffu) | (x1 ? 0xfbff0000u : y & 0xffff0000u));   // -65504
                                if (!x0) sv = fmaxf(sv, w.x), seen |= 0xffffu;
                                if (!x1) sv = fmaxf(sv, w.y), seen |= 0xffff0000u;
                            }
                            vz[j] &= seen;
                        }
                        sv = shmax<32>(sv, 4);
                    }
                    float mx[2];
#pragma unroll
                    for (int r = 0; r < 2; r++)
                        mx[r] = hmaxf(__hmax2(__hmax2(__hmax2(sc[0][r], sc[1][r]), __hmax2(sc[2][r], sc[3][r])), __hmax2(__hmax2(sc[4][r], sc[5][r]), __hmax2(sc[6][r], sc[7][r]))));
#pragma unroll
                    for (int i = 1; i < 4; i <<= 1) {
                        const float x = __shfl_xor_sync(0xffffffffu, mx[0], i), y = __shfl_xor_sync(0xffffffffu, mx[1], i), z = __shfl_xor_sync(0xffffffffu, sv, i);
                        mx[0] = fmaxf(mx[0], x), mx[1] = fmaxf(mx[1], y), sv = fmaxf(sv, z);
                    }
                    {
                        const __half2 z = dup(__fdividef(254.f, sv));
                        __half2 md[2], l[2] = {dup(0.f), dup(0.f)};
                        __half mh[2];
                        uint32_t lo[2];
#pragma unroll
                        for (int r = 0; r < 2; r++) {
                            mh[r] = __float2half_rd(-(fmaxf(mx[r], -60000.f) * __half2float(__low2half(sq[r]))));
                            md[r] = __halves2half2(mh[r], mh[r]);
                        }
                        mdw = hu(__halves2half2(mh[0], mh[1]));
#pragma unroll
                        for (int j = 0; j < 8; j++) {
                            const __half2 w = __hmul2(uh(vz[j]), z);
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
                    if (helper) {
                        *reinterpret_cast<uint4*>(sm + (hb - sb)) = make_uint4(P[0][0], P[0][1], P[0][2], P[0][3]);
                        *reinterpret_cast<uint4*>(sm + (hb - sb) + 512) = make_uint4(P[1][0], P[1][1], P[1][2], P[1][3]);
                        *reinterpret_cast<uint4*>(sm + (hb - sb) + 1024) = make_uint4(mdw, __float_as_uint(lt[0]), __float_as_uint(lt[1]), __float_as_uint(sv));
                        if (lane == 0) sts1v(fl, (uint32_t)(ci + 1));
                    }
                }
                if (on) {
                    if (mk >= 0) {                       // from its helper
                        while (lds1v(fl) != (uint32_t)(ci + 1)) {}
                        const uint4 x = lds4(hb), y = lds4(hb + 512), z = lds4(hb + 1024);
                        P[0][0] = x.x, P[0][1] = x.y, P[0][2] = x.z, P[0][3] = x.w, P[1][0] = y.x, P[1][1] = y.y, P[1][2] = y.z, P[1][3] = y.w;
                        mdw = z.x, lt[0] = __uint_as_float(z.y), lt[1] = __uint_as_float(z.z), sv = __uint_as_float(z.w);
                    }
                    if (ci < 4) mark(sk + 1);
                    const __half2 mdh = uh(mdw);
                    const float ref[2] = {-__half2float(__low2half(mdh)), -__half2float(__high2half(mdh))};
                    // o += f (sum + MAGIC); the offset off = MAGIC (f + ..) leaves before a rescale, at every fourth tile and at the end
                    float f[2], al[2];
                    bool move = false;
#pragma unroll
                    for (int r = 0; r < 2; r++) {
                        const float m = fmaxf(M[r], ref[r]), be = ex2(ref[r] - m);
                        move |= m != M[r];
                        al[r] = ex2(M[r] - m), L[r] = fmaf(L[r], al[r], lt[r] * be), M[r] = m;
                        f[r] = be * sv * (1.f / 65024.f);   // 254 x 256
                    }
                    if (__any_sync(0xffffffffu, move) || (tile & 3) == 0) {
#pragma unroll
                        for (int n = 0; n < 16; n++)
#pragma unroll
                            for (int e = 0; e < 4; e++) o[n][e] = (o[n][e] - off[e >> 1]) * al[e >> 1];
                        off[0] = off[1] = 0.f;
                    }
                    const uint4 mq = lds4(sb + W_MQ);
#pragma unroll
                    for (int n = 0; n < 16; n++) {
                        const uint4 v = *reinterpret_cast<const uint4*>(sl + 8192 + lane * 16 + n * 512);
                        uint32_t c[4];
                        mma_u8_0(c, P[0], v.x, v.y, mq);
                        mma_u8(c, P[1], v.z, v.w);
#pragma unroll
                        for (int e = 0; e < 4; e++) o[n][e] = fmaf(__uint_as_float(c[e]), f[e >> 1], o[n][e]);
                    }
                    off[0] = fmaf(MAGIC, f[0], off[0]), off[1] = fmaf(MAGIC, f[1], off[1]);
                    if (ci < 4) mark(sk + 2);
                }
                bar_arrive(bar + (A_S + slot) * 8);
                if (ci < 4) mark(sk + 3);
                tile++, ci++;
            };
            const bool again = (sg->fold & 1) && (tile / sg->st) * sg->st > sg->t0;   // there are folded values
#pragma unroll 1
            while (tile < end) tile_step();
            if (tile < goal(tile - 1) || (sg->fold & SAME_TILE)) break;   // the next entry goes on with it
            if (warp * 16 >= sg->nrow) continue;
            // ---- end of the segment: its mean in fp16, then folded, or left as a part
            const bool fold = sg->fold & 1, last = tile >= sg->t1;
            uint32_t v[16][2];
#pragma unroll
            for (int r = 0; r < 2; r++) {
                const bool any = M[r] > -100.f;          // a visible key
                L[r] = any ? shadd<4>(L[r]) : shadd<4>(0.f), M[r] = any ? M[r] : -1e37f;
                const float in = any ? 1.f / L[r] : 0.f;
#pragma unroll
                for (int n = 0; n < 16; n++) v[n][r] = hu(__floats2half2_rn((o[n][2 * r] - off[r]) * in, (o[n][2 * r + 1] - off[r]) * in));
            }
            if (fold) {                                  // behind the segments before
                const float w0 = fold_ml(FM[0], FL[0], M[0], L[0]), w1 = fold_ml(FM[1], FL[1], M[1], L[1]);
                if (again) {
#pragma unroll
                    for (int n = 0; n < 16; n++) old[n][0] = __ldcg(fv + n * 64), old[n][1] = __ldcg(fv + n * 64 + 32);
#pragma unroll
                    for (int n = 0; n < 16; n++) v[n][0] = fold_v(old[n][0], v[n][0], w0), v[n][1] = fold_v(old[n][1], v[n][1], w1);
                }
                M[0] = FM[0], M[1] = FM[1], L[0] = FL[0], L[1] = FL[1];
            }
            if (fold && !last) {
#pragma unroll
                for (int n = 0; n < 16; n++) fv[n * 64] = v[n][0], fv[n * 64 + 32] = v[n][1];
                zero();
                continue;
            }
            if (part >= 0) {
                char* p = a.part + (size_t)part++ * PART_B;
                if (t == 0) reinterpret_cast<float2*>(p)[warp * 16 + g] = make_float2(M[0], L[0]), reinterpret_cast<float2*>(p)[warp * 16 + g + 8] = make_float2(M[1], L[1]);
                uint32_t* z = reinterpret_cast<uint32_t*>(p + PART_O + warp * 4096) + lane;
#pragma unroll
                for (int n = 0; n < 16; n++) z[n * 64] = v[n][0], z[n * 64 + 32] = v[n][1];
                if (!last) zero();
                mark(19);
                continue;
            }
        }
    }
    if (!nsplit) return;
    if (NOF & 2) grid_barrier_nf(a.sync, grid); else grid_barrier(a.sync, grid);
    mark(20);

    // ---- stage 2: a block takes a row tile of a split unit, each of its first 8 warps 2 x 8 dims (n = 2 warp, + 1) of its 16 rows; NF = 2: 4 warps of each of two blocks
    constexpr int KEEP = 4;                                   // row tiles of a block that wait for stage 3
    uint32_t kept[KEEP][2][2];
    float* rowmax = reinterpret_cast<float*>(sm + W_SMEM - 1024);   // [warp][16]
    const int FW = 8 / NF;                                    // warps of a block that fold
#pragma unroll 1
    for (int it = blockIdx.x, k = 0; it < NF * nsplit; it += grid, k++) {
        const AttSplit s = a.split[it % nsplit];
        const int hf = it / nsplit, vw = warp + hf * FW;      // vw: the warp of the 8 whose dims this one has
        const int nh = a.d.nh, nparts = s.nparts + s.nparts2;
        float M[2] = {-1e37f, -1e37f}, L[2] = {0.f, 0.f};
        uint32_t o[2][2] = {};                                // [n][row half]
        bool first = true;
        constexpr int SLOT = 4096 + 128, AHEAD = 21;          // bytes of a part: values, then {max, weight} of 16 rows
        static_assert(AHEAD * SLOT <= W_SMEM - 1024, "the rows' largest values lie behind the staged parts");
        uint32_t gt[2][2] = {};                               // the gate's rows, asked for together with the parts
        if (warp < FW)
#pragma unroll
            for (int r = 0; r < 2; r++) {
                const int row = s.row0 + min(g + 8 * r, s.nrow - 1);
                const uint32_t* q = reinterpret_cast<const uint32_t*>(a.x + (size_t)(s.tok + row / nh) * a.ldx + (a.at.g[s.kv] + row % nh) * HD + 16 * vw + 2 * t);
                if (a.gate) gt[0][r] = q[0], gt[1][r] = q[4];
            }
#pragma unroll 1
        for (int i = 0; i < nparts; i += AHEAD) {
            const int m = min(AHEAD, nparts - i);
#pragma unroll 1
            for (int j = 0; j < m; j++) {
                const int e = i + j - s.nparts, w = e < 0 ? s.w : s.w2;   // from 0 on: the branch's own parts
                const char* q = a.part + (size_t)(e < 0 ? s.part + i + j : s.part2 + e) * PART_B;
                const int u = tid < 256 ? tid + hf * FW * 32 : tid;   // the place of this thread's 16 bytes in the slot
                if (tid < FW * 32 || (tid >= 256 && tid < SLOT / 16)) cp16(sb + j * SLOT + u * 16, u < 256 ? q + PART_O + w * 4096 + u * 16 : q + w * 128 + (u - 256) * 16);
            }
            __syncwarp();
            cp_commit();
            cp_wait<0>();
            __syncthreads();
            if (!k) mark(24);
            if (warp < FW)
#pragma unroll 1
                for (int j = 0; j < m; j++) {
                    const char* q = sm + j * SLOT;
                    const float2* e = reinterpret_cast<const float2*>(q + 4096) + g;
                    const uint32_t* z = reinterpret_cast<const uint32_t*>(q + vw * 512) + lane;
                    const float pm[2] = {e[0].x, e[8].x}, pl[2] = {e[0].y, e[8].y};
                    const uint32_t x[2][2] = {{z[0], z[32]}, {z[64], z[96]}};
#pragma unroll
                    for (int r = 0; r < 2; r++) {
                        const float w = fold_ml(M[r], L[r], pm[r], pl[r]);
                        o[0][r] = first ? x[0][r] : fold_v(o[0][r], x[0][r], w), o[1][r] = first ? x[1][r] : fold_v(o[1][r], x[1][r], w);
                    }
                    first = false;
                }
            __syncthreads();
        }
        if (!k) mark(25);
        if (warp < FW) {
#pragma unroll
            for (int r = 0; r < 2; r++) {
                const bool ok = g + 8 * r < s.nrow;
                float am = 0.f;
#pragma unroll
                for (int n = 0; n < 2; n++) {
                    uint32_t w2 = 0;
                    if (ok) w2 = gated(o[n][r], gt[n][r], a.gate, am);
                    kept[k & (KEEP - 1)][n][r] = w2;
                }
                am = shmax<4>(am);
                if (t == 0) rowmax[warp * 16 + g + 8 * r] = am;
            }
        }
        __syncthreads();
        if (warp == 0) {                                     // per row, or for the one token of the tile; with two blocks each raises what it has
            const bool ok = lane < s.nrow;
            float m = 0.f;
            if (ok)
#pragma unroll
                for (int i = 0; i < 8; i++) if (i < FW) m = fmaxf(m, rowmax[i * 16 + lane]);
            if (nh == 16) m = shmax<32>(m);
            if (nh == 16 ? lane == 0 : ok) raise(a.amax + s.tok + (s.row0 + lane) / nh, m);
        }
        __syncthreads();
    }
    mark(21);
    if (NOF & 4) grid_barrier_nf(a.sync, grid); else grid_barrier(a.sync, grid);
    mark(22);

    // ---- stage 3: INT8 rows and column sums for the o_proj product
    int* sum = reinterpret_cast<int*>(sm);                    // [warp][pair of heads]
#pragma unroll 1
    for (int it = blockIdx.x, k = 0; it < NF * nsplit; it += grid, k++) {
        const AttSplit s = a.split[it % nsplit];
        const int hf = it / nsplit, vw = warp + hf * FW;
        const int nh = a.d.nh;
        if (warp < FW)
#pragma unroll
        for (int r = 0; r < 2; r++) {
            const int row = s.row0 + g + 8 * r, tk = s.tok + row / nh, col = (s.kv * nh + row % nh) * HD + 16 * vw + 2 * t;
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
            for (int i = 0; i < 8; i++) if (i < FW) v += sum[i * 8 + tid];
            const int row = s.row0 + 2 * tid;
            float* const y = a.ys + (size_t)((s.kv * nh + row % nh) >> 1) * a.lds + s.tok + row / nh;
            if (NF == 2) atomicAdd(y, (float)v); else *y = (float)v;   // whole numbers below 2^24: the sum of the two is exact in any order
        }
        __syncthreads();
    }
    mark(23);
}
#endif

}  // namespace gl
