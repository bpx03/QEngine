// arch: public (kernel benches in tools/glimmer)
// Window attention of a verify round (1 to 32 rows of one conversation: a chain or a tree of drafts), one launch, written by its trips to memory ([gl15-winzero]).
// Same arithmetic and same bits as k_attention<false, DEC> (attention.cuh); what differs is who does what and when:
//   a block brings its piece of the plan with one load and then asks for all its bytes at once;
//   stage 1  a piece = (K/V head, key segment of up to 4 tiles, up to 4 row tiles) on one block of 16 warps. Q of its row tiles is made in the block from the raw rows;
//            a piece with a tile of the round's own keys (the tail) builds that tile in shared memory from the raw k and v rows of its rows' ancestors (a piece's
//            rows lie on one path of the tree). Per (row tile, key tile): scores and weights P by one warp, P x V by dims on the row tile's warps (4, 8 or 16),
//            which chain the tiles in key order. A part per (row tile, segment) is stored
//   -- grid barrier --
//   stage 2  a warp folds 16 dims of a row tile's parts (in registers), gates them and raises the token's largest value; the 8 warps of a row tile lie on 8 blocks
//   -- grid barrier (DEC) --
//   stage 3  (DEC) INT8 rows and the sums of 256 columns
// K and V rows of the round's tokens are stored as att_prep stores them (ring, private copies of trees, rows stored twice), by blocks without a piece, else behind a block's parts.
// The plan (WzP, wz_plan in attention_plan.h) is a device table. Limits (wz_plan says no, the caller takes today's kernel): one run, nh = 16, up to 32 tokens no deeper than 16,
// pieces <= WZ_PIECES, T x nk x 8 <= WZ_FOLDS x grid, no fronts. Gates from x, or as words of another card in either order (AttP::gate_in, gate_tiles).
#pragma once
#include "attention.cuh"

namespace gl {

constexpr int WZ_TH = 512;                                   // (the plan's layout and its host code: attention_plan.h)
constexpr int WZ_Q = 4 * T8_B, WZ_QS = WZ_Q + 4 * 2048, WZ_HB = WZ_QS + 256, WZ_HBB = 3 * 512, WZ_MQ = WZ_HB + 16 * WZ_HBB, WZ_LP = WZ_MQ + 16, WZ_SMEM = WZ_LP + 128;   // WZ_LP: the block's WzLocal
static_assert(WZ_SMEM <= 101376, "shared memory of an SM");
// STAMP (bench): clocks from the block's first instruction, [block][warp][WZ_ST]: 0 requests issued; 1 Q made and the first tiles there; 2 the warp starts its scores; 3 its scores and P made;
// 4 its part stored; 5 behind barrier 1; 6 folded; 7 gated; 8 behind barrier 2; 9 the end; 10 raw rows asked for; 11 Q rows made
constexpr int WZ_ST = 12;
constexpr int WZ_RAW = 4096 + 512, WZ_FW = WZ_SEGS * 640 + 512;   // a row tile's raw q rows and RoPE row (in the place of the P of later); a folding warp's staged parts and gate; such warps of a block
static_assert(4 * WZ_RAW <= 16 * WZ_HBB && WZ_FOLDS * WZ_FW <= WZ_SMEM, "shared memory of an SM");

#ifndef GL_ON_HOST                                         // (tests/cuda_host has it for tests on the CPU)
DI void wz_sts(unsigned s, uint32_t v) { asm volatile("st.volatile.shared.u32 [%0], %1;" ::"r"(s), "r"(v) : "memory"); }
#endif
struct WzRaw { uint2 w; float4 c; };                         // a head's 128 raw values of a lane; its RoPE pair

// All tiles of a piece in one phase: every pair's scores side by side, one barrier, then P x V. Measured against it ( to K19): phases of one or two tiles,
// which overlap copies with products (5 us longer at 16 rows: half of the warps wait for the other half in each), the tail's keys in loops over arrays (2.5 to 6 us longer),
// four Q rows in step and the fold unrolled (more code, slower when it is cold)
template <bool DEC, bool STAMP = false> __global__ void __launch_bounds__(WZ_TH, 1) k_winzero(const __grid_constant__ AttP a, const WzP* dp, long long* stamp = nullptr) {
    const long long c00 = STAMP ? clock64() : 0;
    auto mark = [&](int k) { if (STAMP && (threadIdx.x & 31) == 0) stamp[((size_t)blockIdx.x * 16 + (threadIdx.x >> 5)) * WZ_ST + k] = clock64() - c00; };
    extern __shared__ __align__(128) char sm[];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3, grid = gridDim.x, nk = a.d.nk;
    const unsigned sb = sma(sm);
    // The plan (dp, a device table: the same for all window layers of a step, and for a graph that is replayed) comes into shared memory by warp 0 alone, one load a
    // lane: plain loads of all warps in flight at a block's start are what makes the fetch of its code dear, and the others need nothing else
    WzLocal* const lp = reinterpret_cast<WzLocal*>(sm + WZ_LP);
    auto plan = [&](int pi, bool all) {                      // all: the head too; else only the piece (words 16 to 26)
        if (warp == 0 && (all || lane >= 16)) {
            const uint32_t* w = lane < 6 ? reinterpret_cast<const uint32_t*>(dp) + lane : lane < 8 ? &dp->ring[a.layer][lane - 6] : lane < 16 ? reinterpret_cast<const uint32_t*>(dp->depth) + (lane - 8)
                                : reinterpret_cast<const uint32_t*>(dp->piece + min(pi, WZ_PIECES - 1)) + min(lane - 16, 10);
            reinterpret_cast<uint32_t*>(lp)[lane] = *w;
        }
        __syncthreads();
    };
    plan((int)blockIdx.x, true);
    const WzLocal& p = *lp;
    const int T = p.T, np = p.np, nseg = p.nseg, pos0 = p.pos0, ntw = p.ntw;
    float* const qs = reinterpret_cast<float*>(sm + WZ_QS);
    const int d0 = 2 * lane, G = d0 >> 5, hb = (d0 >> 4) & 1, pt = (d0 >> 2) & 3, e4 = d0 & 3;   // att_prep's lane: dims 2 lane, + 1, + 64, + 65
    // this warp's share of stage 2: 16 dims (vw) of a row tile; its gate words are asked for now
    const int fj = blockIdx.x + warp * grid, frt = fj >> 3, fvw = fj & 7;
    const bool folds = fj < T * nk * 8;                      // (the plan keeps them to the first WZ_FOLDS warps)
    const int fkv = folds ? frt / T : 0, ftok = folds ? frt - fkv * T : 0;
    auto zeros = [&](int b) {
        if (blockIdx.x == b) {
#pragma unroll 1
            for (int i = tid; i < T; i += WZ_TH) a.amax[i] = 0.f;
#pragma unroll 1
            for (int i = tid; DEC && i < T * nk * 8; i += WZ_TH) a.ys[(size_t)(i % (nk * 8)) * a.lds + i / (nk * 8)] = 0.f;
        }
    };
    if (tid == 0) *reinterpret_cast<uint4*>(sm + WZ_MQ) = make_uint4(MAGIC_BITS, MAGIC_BITS, MAGIC_BITS, MAGIC_BITS);

    // ---- raw rows (att_prep's arithmetic, in the same order)
    auto raw = [&](int tk, int piece, bool rope) {
        const uint32_t* r = reinterpret_cast<const uint32_t*>(a.x + (size_t)tk * a.ldx + piece * HD);
        WzRaw v;
        v.w = make_uint2(r[lane], r[lane + 32]);
        v.c = rope ? a.rope[(size_t)tk * 32 + lane] : make_float4(0.f, 0.f, 0.f, 0.f);
        return v;
    };
    auto values = [&](const WzRaw& v, bool isq, bool isv, float (&f)[4]) {   // normed and turned; returns the largest
        const float2 x = b2(v.w.x), y = b2(v.w.y);
        f[0] = x.x, f[1] = x.y, f[2] = y.x, f[3] = y.y;
        if (!isv) {
            float rs = rsqrtf(shadd<32>(row_sq(f)) * (1.f / HD) + 1e-5f);
            const float* nw = isq ? a.qn : a.kn;
            if (nw) f[0] *= nw[d0], f[1] *= nw[d0 + 1], f[2] *= nw[d0 + 64], f[3] *= nw[d0 + 65];
            const float4 c = v.c;
            const float x0 = f[0] * rs, x1 = f[1] * rs, y0 = f[2] * rs, y1 = f[3] * rs;
            rope_turn(f, x0, x1, y0, y1, c);
        }
        return shmax<32>(fmaxf(fmaxf(fabsf(f[0]), fabsf(f[1])), fmaxf(fabsf(f[2]), fabsf(f[3]))));
    };
    // Q rows of a row tile, two of a warp in step (a warp walks one row's chain at 5 clocks an instruction; two side by side cost little more, four are twice the code).
    // jj: the warp's first row among the piece's (row tile * 16 + row), the others 16 apart; n: rows of the piece
    auto q_make = [&]<int N>(const WzRaw (&v)[N], int jj0, int n) {
        float f[N][4], ss[N], am[N];
#pragma unroll
        for (int i = 0; i < N; i++) { const float2 x = b2(v[i].w.x), y = b2(v[i].w.y); f[i][0] = x.x, f[i][1] = x.y, f[i][2] = y.x, f[i][3] = y.y; }
#pragma unroll
        for (int i = 0; i < N; i++) ss[i] = row_sq(f[i]);
#pragma unroll
        for (int o = 1; o < 32; o <<= 1)
#pragma unroll
            for (int i = 0; i < N; i++) ss[i] += __shfl_xor_sync(0xffffffffu, ss[i], o);
#pragma unroll
        for (int i = 0; i < N; i++) {
            const float rs = rsqrtf(ss[i] * (1.f / HD) + 1e-5f);
            if (a.qn) f[i][0] *= a.qn[d0], f[i][1] *= a.qn[d0 + 1], f[i][2] *= a.qn[d0 + 64], f[i][3] *= a.qn[d0 + 65];
            const float4 c = v[i].c;
            const float x0 = f[i][0] * rs, x1 = f[i][1] * rs, y0 = f[i][2] * rs, y1 = f[i][3] * rs;
            rope_turn(f[i], x0, x1, y0, y1, c);
            am[i] = fmaxf(fmaxf(fabsf(f[i][0]), fabsf(f[i][1])), fmaxf(fabsf(f[i][2]), fabsf(f[i][3])));
        }
#pragma unroll
        for (int o = 1; o < 32; o <<= 1)
#pragma unroll
            for (int i = 0; i < N; i++) am[i] = fmaxf(am[i], __shfl_xor_sync(0xffffffffu, am[i], o));
#pragma unroll
        for (int i = 0; i < N; i++) {
            const int jj = jj0 + 16 * i, rr = jj & 15;
            if (jj >= n) continue;
            const float s = fmaxf(am[i], 1e-30f) * (1.f / 127.f), inv = 1.f / s;
            uint16_t* o = reinterpret_cast<uint16_t*>(sm + WZ_Q + (jj >> 4) * 2048 + G * 512 + ((rr & 7) * 4 + pt) * 16 + (hb * 2 + (rr >> 3)) * 4 + e4);
            o[0] = (uint16_t)bytes4(a8(f[i][0], inv), a8(f[i][1], inv), 0, 0), o[512] = (uint16_t)bytes4(a8(f[i][2], inv), a8(f[i][3], inv), 0, 0);
            if (lane == 0) qs[jj] = s * a.qscale;
        }
    };
    // a K or V row of a key: the lane's four INT8 values and the row's scale; then into a tile T8 (global or shared memory)
    auto kv_calc = [&](const WzRaw& v, bool isv) {
        float f[4];
        const float am = values(v, false, isv, f);
        const float s = up5(fmaxf(am * (1.f / 127.f), isv ? 0x1p-14f : 0.f)), inv = 1.f / s;
        return make_uint2(bytes4(a8(f[0], inv), a8(f[1], inv), a8(f[2], inv), a8(f[3], inv)), __float_as_uint(s));
    };
    auto kv_put = [&](uint2 cs, int pos, bool isv, char* o) {
        const int key = pos & (KT - 1);
        const float s = __uint_as_float(cs.y);
        const int c0 = (int8_t)cs.x, c1 = (int8_t)(cs.x >> 8), c2 = (int8_t)(cs.x >> 16), c3 = (int8_t)(cs.x >> 24);
        if (!isv) {
            char* w = o + key * HD + pt * 16 + (G & 1) * 8 + hb * 4 + e4;
            *reinterpret_cast<uint16_t*>(w + (key & 1) * 64) = (uint16_t)bytes4(c0, c1, 0, 0);
            *reinterpret_cast<uint16_t*>(w + (~key & 1) * 64) = (uint16_t)bytes4(c2, c3, 0, 0);
        } else {
            char* w = o + 8192 + (d0 * 4 + ((key >> 1) & 3)) * 16 + (key >> 4) * 4 + ((key >> 3) & 1) * 2 + (key & 1);
            w[0] = (char)c0, w[64] = (char)c1, w[4096] = (char)c2, w[4096 + 64] = (char)c3;
        }
        if (lane == 0) {
            if (isv) reinterpret_cast<__half*>(o + T8_V)[rec_at(key)] = v_scale(s);
            else reinterpret_cast<float2*>(o + T8_K)[key] = make_float2(s, -MAGIC * s);
        }
    };
    // K and V of the round's tokens to where the next rounds read them: every warp its share of the rows. A row a warp on the blocks without a piece; what they do
    // not take: one row a block, the last blocks first, they have the least work (16 rows on each of the first four blocks: those 5,000 clocks late, K6)
    auto kv_global = [&] {
        const int b = blockIdx.x, rows = (T + ntw) * 2 * nk, idle = grid - np, busy = grid - idle;
#pragma unroll 1
        for (int it = b >= busy ? b - busy + warp * idle : idle * 16 + (busy - 1 - b) + warp * busy; it < rows; it += b >= busy ? rows : busy * 16) {
            const int e = it / (2 * nk), h = it - e * 2 * nk, kv = h % nk;
            const bool isv = h >= nk;
            const int tk = e < T ? e : a.twice[e - T].x, tail = e < T ? dp->tail[tk] : a.twice[e - T].y, pos = pos0 + p.depth[tk], kt = pos / KT;
            char* o = tail ? tail_at<false>(a, a.layer, tail & 255, kv, kt - (tail >> 8)) : a.pool + (size_t)p.ring[kv] * PAGE_B + (size_t)(kt & (RING_TILES - 1)) * T8_B;
            kv_put(kv_calc(raw(tk, isv ? a.at.v[kv] : a.at.k[kv], !isv), isv), pos, isv, o);
        }
    };

    // ---- stage 1. No warp polls: a poll in shared memory takes the pipe that the copies of the tiles come through. A warp waits for its own
    // copies, and a block barrier makes the tiles everybody's
#pragma unroll 1
    for (int pi = (int)blockIdx.x < np ? (int)blockIdx.x : -1; pi >= 0;) {
        const WzPiece& pc = p.pc;
        const int R = pc.nrt, nt = pc.nt, kv = pc.kv, wsh = R == 1 ? 4 : R == 2 ? 3 : 2, WB = 1 << wsh, NN = 16 >> wsh;   // warps of a row tile; fragments of V of a warp
        const int r = warp >> wsh, q = warp & (WB - 1);
        const bool on = r < R, me = pi == (int)blockIdx.x;
        // what this warp makes of raw rows: Q rows of the piece's row tiles; keys of the tail
        int kslot[WZ_KEYS] = {-1, -1};
        // the raw q rows and RoPE rows of the piece's row tiles, then its key tiles, as copies: what is asked for at once lands side by side, the first tile with the last
        auto ask = [&](int k) {
            const char* src = a.pool + (size_t)p.ring[kv] * PAGE_B + (size_t)((pc.ta + k) & (RING_TILES - 1)) * T8_B;
            const unsigned d = sb + k * T8_B + tid * 16;
#pragma unroll
            for (int c = 0; c < 3; c++)
                if (tid + c * WZ_TH < T8_B / 16) cp16(d + c * WZ_TH * 16, src + (tid + c * WZ_TH) * 16);
        };
#pragma unroll 1
        for (int i = 0; i < R; i++) {
            const char* src = reinterpret_cast<const char*>(a.x + (size_t)(pc.tok0 + i) * a.ldx + a.at.q[kv] * HD);
            const char* rp = reinterpret_cast<const char*>(a.rope + (size_t)(pc.tok0 + i) * 32);
            if (tid < 256) cp16(sb + WZ_HB + i * WZ_RAW + tid * 16, src + tid * 16);
            else if (tid < 288) cp16(sb + WZ_HB + i * WZ_RAW + tid * 16, rp + (tid - 256) * 16);
        }
        __syncwarp();
        cp_commit();
        if (me) mark(10);
#pragma unroll 1
        for (int k = 0; k < nt; k++) ask(k);
        __syncwarp();
        cp_commit();                                         // one commit group for all tiles
        if (me) mark(0);
        __syncwarp();
        cp_wait<1>();
        __syncthreads();                                     // the raw rows are there
        auto q_raw = [&](int jj) {                           // (a row past the piece's: the last one again, not stored)
            jj = min(jj, R * 16 - 1);
            const char* b = sm + WZ_HB + (jj >> 4) * WZ_RAW;
            WzRaw v;
            v.w = make_uint2(*reinterpret_cast<const uint32_t*>(b + (jj & 15) * 256 + lane * 4), *reinterpret_cast<const uint32_t*>(b + (jj & 15) * 256 + 128 + lane * 4));
            v.c = *reinterpret_cast<const float4*>(b + 4096 + lane * 16);
            return v;
        };
#pragma unroll 1
        for (int i0 = 0; i0 < R; i0 += 2) {                  // this warp's row of every row tile, two in step
            const WzRaw rq[2] = {q_raw(warp + 16 * i0), q_raw(warp + 16 * i0 + 16)};
            q_make(rq, warp + 16 * i0, R * 16);
        }
        if (me) mark(11);
        const int var = (int)pc.var - 1, depth = var >= 0 ? p.depth[var] + 1 : 0;
        uint2 kc[WZ_KEYS];                                         // the tail's keys of this warp: worked out now (plain loads of their raw rows, while the tiles are on their way),
        int kpos[WZ_KEYS];                                         // stored when the tile is there
        auto key = [&](int i) {
            const int idx = warp + 16 * i;
            if (idx >= 2 * depth) return;
            const int j = pc.path[idx >> 1], slot = (pos0 + p.depth[j]) / KT - pc.ta;
            if (slot < 0 || slot >= nt) return;
            kslot[i] = slot, kpos[i] = pos0 + p.depth[j], kc[i] = kv_calc(raw(j, idx & 1 ? a.at.v[kv] : a.at.k[kv], !(idx & 1)), idx & 1);
        };
#pragma unroll
        for (int i = 0; i < WZ_KEYS; i++) key(i);
        const int tk = pc.tok0 + min(r, R - 1), at = pos0 + p.depth[tk], first = var >= 0 ? max(0, pos0 / KT - pc.ta) : nt;   // first: the first slot with keys of the round
        const unsigned span = (at + 1) / KT | ((max(0, at - WINDOW + 1) + KT - 1) / KT) << 16;
        const uint4* const qp = reinterpret_cast<const uint4*>(sm + WZ_Q + min(r, R - 1) * 2048) + lane;
        const int kA = on && q < 4 ? (q - r) & 3 : -1;       // the tile whose scores this warp makes: the warps of one tile lie on different schedulers
        __half2 sq[2];
        float M[2] = {-1e37f, -1e37f}, L[2] = {0.f, 0.f}, off[2] = {0.f, 0.f}, o[4][4];
#pragma unroll
        for (int n = 0; n < 4; n++) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.f;
        auto stage_a = [&](int k) {
            const int tile = pc.ta + k;
            const char* sl = sm + k * T8_B;
            const unsigned hbase = sb + WZ_HB + (r * 4 + k) * WZ_HBB + lane * 16;
            // scores as fp16 pairs [j][row half], keys 8 j + 2 t, + 1, over the row's Q scale
            __half2 sc[8][2];
#pragma unroll
            for (int jj = 0; jj < 8; jj += A_JG) {
                uint32_t c[A_JG][4];
                const uint4 mq = lds4(sb + WZ_MQ);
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
                    const float4 ks = reinterpret_cast<const float4*>(sl + T8_K)[(jj + j) * 4 + t];   // {S, -MAGIC S} of two keys
#pragma unroll
                    for (int h = 0; h < 2; h++)
                        sc[jj + j][h] = __floats2half2_rn(fmaf(__uint_as_float(c[j][2 * h]), ks.x, ks.y), fmaf(__uint_as_float(c[j][2 * h + 1]), ks.z, ks.w));
                }
            }
            const uint4* vs = reinterpret_cast<const uint4*>(sl + T8_V) + t * 2;
            const uint4 v0 = vs[0], v1 = vs[1];
            uint32_t vz[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
            float sv = 0x1p-6f;
            const bool all = tile < (int)(span & 0xffff) && tile >= (int)(span >> 16);
            if (all)
                sv = fmaxf(sv, hmaxf(__hmax2(__hmax2(__hmax2(uh(vz[0]), uh(vz[1])), __hmax2(uh(vz[2]), uh(vz[3]))), __hmax2(__hmax2(uh(vz[4]), uh(vz[5])), __hmax2(uh(vz[6]), uh(vz[7]))))));
            else {                                   // keys that a row must not see; the V scale counts visible keys only
                const int kd = tile * KT + 2 * t - at;   // first key of the lane minus the row's position (the same for both row halves: a row tile is one token)
#pragma unroll
                for (int j = 0; j < 8; j++) {
                    const float2 w = h2(vz[j]);
                    uint32_t seen = 0;
#pragma unroll
                    for (int h = 0; h < 2; h++) {
                        const int kk = kd + 8 * j;
                        const bool x0 = kk > 0 || kk <= -WINDOW, x1 = kk + 1 > 0 || kk + 1 <= -WINDOW;
                        const uint32_t y = hu(sc[j][h]);
                        sc[j][h] = uh((x0 ? 0xfbffu : y & 0xffffu) | (x1 ? 0xfbff0000u : y & 0xffff0000u));   // -65504
                        if (!x0) sv = fmaxf(sv, w.x), seen |= 0xffffu;
                        if (!x1) sv = fmaxf(sv, w.y), seen |= 0xffff0000u;
                    }
                    vz[j] &= seen;
                }
                sv = shmax<32>(sv, 4);
            }
            float mx[2];
#pragma unroll
            for (int h = 0; h < 2; h++)
                mx[h] = hmaxf(__hmax2(__hmax2(__hmax2(sc[0][h], sc[1][h]), __hmax2(sc[2][h], sc[3][h])), __hmax2(__hmax2(sc[4][h], sc[5][h]), __hmax2(sc[6][h], sc[7][h]))));
#pragma unroll
            for (int i = 1; i < 4; i <<= 1) {
                const float x = __shfl_xor_sync(0xffffffffu, mx[0], i), y = __shfl_xor_sync(0xffffffffu, mx[1], i), z = __shfl_xor_sync(0xffffffffu, sv, i);
                mx[0] = fmaxf(mx[0], x), mx[1] = fmaxf(mx[1], y), sv = fmaxf(sv, z);
            }
            uint32_t P[2][4];
            float lt[2];
            __half mh[2];
            {
                const __half2 z = dup(__fdividef(254.f, sv));
                __half2 md[2], l[2] = {dup(0.f), dup(0.f)};
                uint32_t lo[2];
#pragma unroll
                for (int h = 0; h < 2; h++) {
                    mh[h] = __float2half_rd(-(fmaxf(mx[h], -60000.f) * __half2float(__low2half(sq[h]))));
                    md[h] = __halves2half2(mh[h], mh[h]);
                }
#pragma unroll
                for (int j = 0; j < 8; j++) {
                    const __half2 w = __hmul2(uh(vz[j]), z);
                    const float dd0 = (((j * 22) & 15) + 0.5f) * 0.0625f - 0.5f, dd1 = (((j * 22 + 11) & 15) + 0.5f) * 0.0625f - 0.5f;
                    const __half2 d = __floats2half2_rn(dd0 > -0.25f ? dd0 : -0.25f, dd1 > -0.25f ? dd1 : -0.25f);
#pragma unroll
                    for (int h = 0; h < 2; h++) {
                        const __half2 pw = h2ex2(__hfma2(sc[j][h], sq[h], md[h]));
                        l[h] = __hadd2(l[h], pw);
                        const uint32_t b = hu(__hadd2(__hfma2(pw, w, d), dup(1024.f)));
                        if (j & 1) P[j >> 2][(j & 2) + h] = __byte_perm(lo[h], b, 0x6420); else lo[h] = b;
                    }
                }
                const float2 l0 = __half22float2(l[0]), l1 = __half22float2(l[1]);
                lt[0] = l0.x + l0.y, lt[1] = l1.x + l1.y;
            }
            *reinterpret_cast<uint4*>(sm + (hbase - sb)) = make_uint4(P[0][0], P[0][1], P[0][2], P[0][3]);
            *reinterpret_cast<uint4*>(sm + (hbase - sb) + 512) = make_uint4(P[1][0], P[1][1], P[1][2], P[1][3]);
            *reinterpret_cast<uint4*>(sm + (hbase - sb) + 1024) = make_uint4(hu(__halves2half2(mh[0], mh[1])), __float_as_uint(lt[0]), __float_as_uint(lt[1]), __float_as_uint(sv));
        };
        auto stage_b = [&](int k) {
            const int tile = pc.ta + k;
            const char* sl = sm + k * T8_B;
            const unsigned hbase = sb + WZ_HB + (r * 4 + k) * WZ_HBB + lane * 16;
            const uint4 x = lds4(hbase), y = lds4(hbase + 512), z = lds4(hbase + 1024);
            const uint32_t P0[4] = {x.x, x.y, x.z, x.w}, P1[4] = {y.x, y.y, y.z, y.w};
            const __half2 mdh = uh(z.x);
            const float ref[2] = {-__half2float(__low2half(mdh)), -__half2float(__high2half(mdh))}, lt[2] = {__uint_as_float(z.y), __uint_as_float(z.z)}, sv = __uint_as_float(z.w);
            float f[2], al[2];
            bool move = false;
#pragma unroll
            for (int h = 0; h < 2; h++) {
                const float m = fmaxf(M[h], ref[h]), be = ex2(ref[h] - m);
                move |= m != M[h];
                al[h] = ex2(M[h] - m), L[h] = fmaf(L[h], al[h], lt[h] * be), M[h] = m;
                f[h] = be * sv * (1.f / 65024.f);        // 254 x 256
            }
            if (__any_sync(0xffffffffu, move) || (tile & 3) == 0) {
#pragma unroll
                for (int n = 0; n < 4; n++)
#pragma unroll
                    for (int e = 0; e < 4; e++) o[n][e] = (o[n][e] - off[e >> 1]) * al[e >> 1];
                off[0] = off[1] = 0.f;
            }
            const uint4 mq = lds4(sb + WZ_MQ);
            if (NN == 4) {                // no branch between the products: two of them in turn cover the latency of each
                uint4 v[4];
                uint32_t c[4][4];
#pragma unroll
                for (int i = 0; i < 4; i++) v[i] = *reinterpret_cast<const uint4*>(sl + 8192 + lane * 16 + q * 2048 + i * 512);
#pragma unroll
                for (int i = 0; i < 4; i++) mma_u8_0(c[i], P0, v[i].x, v[i].y, mq);
#pragma unroll
                for (int i = 0; i < 4; i++) mma_u8(c[i], P1, v[i].z, v[i].w);
#pragma unroll
                for (int i = 0; i < 4; i++)
#pragma unroll
                    for (int e = 0; e < 4; e++) o[i][e] = fmaf(__uint_as_float(c[i][e]), f[e >> 1], o[i][e]);
            } else
#pragma unroll
            for (int i = 0; i < 2; i++) {
                if (i >= NN) continue;
                const uint4 v = *reinterpret_cast<const uint4*>(sl + 8192 + lane * 16 + (q * NN + i) * 512);
                uint32_t c[4];
                mma_u8_0(c, P0, v.x, v.y, mq);
                mma_u8(c, P1, v.z, v.w);
#pragma unroll
                for (int e = 0; e < 4; e++) o[i][e] = fmaf(__uint_as_float(c[e]), f[e >> 1], o[i][e]);
            }
            off[0] = fmaf(MAGIC, f[0], off[0]), off[1] = fmaf(MAGIC, f[1], off[1]);
        };
        __syncwarp();
        cp_wait<0>();
        __syncthreads();                                 // all tiles are there
        if (first < nt) {                                // keys of the round into the tiles of the tail
#pragma unroll
            for (int i = 0; i < WZ_KEYS; i++) if (kslot[i] >= 0) kv_put(kc[i], kpos[i], (warp + 16 * i) & 1, sm + kslot[i] * T8_B);
            __syncthreads();
        }
        if (me) mark(1);
        sq[0] = dup(qs[min(r, R - 1) * 16 + g]), sq[1] = dup(qs[min(r, R - 1) * 16 + g + 8]);
        if (kA >= 0 && kA < nt) {
            if (me) mark(2);
            stage_a(kA);
            if (me) mark(3);
        }
        __syncthreads();
        if (on)
#pragma unroll 1
            for (int k = 0; k < nt; k++) stage_b(k);
        if (on) {
            // the segment's mean in fp16, with its maximum and weight: a part. A thread's place in it is where its fold reads 16 bytes: [n / 2][lane]{n even: rows g, g + 8; n odd}
            uint32_t v[4][2];
#pragma unroll
            for (int h = 0; h < 2; h++) {
                const bool any = M[h] > -100.f;              // a visible key
                L[h] = any ? shadd<4>(L[h]) : shadd<4>(0.f), M[h] = any ? M[h] : -1e37f;
                const float in = any ? 1.f / L[h] : 0.f;
#pragma unroll
                for (int n = 0; n < 4; n++) v[n][h] = hu(__floats2half2_rn((o[n][2 * h] - off[h]) * in, (o[n][2 * h + 1] - off[h]) * in));
            }
            char* const pb = a.part + (size_t)((kv * T + tk) * WZ_SEGS + pc.seg) * WZ_PART;   // (pc: still this piece)
#pragma unroll
            for (int i = 0; i < 4; i++) {
                const int n = q * NN + i;
                if (i < NN) *reinterpret_cast<uint2*>(pb + (n >> 1) * 512 + lane * 16 + (n & 1) * 8) = make_uint2(v[i][0], v[i][1]);
            }
            if (q == 0 && t == 0) *reinterpret_cast<float4*>(pb + 4096 + g * 16) = make_float4(M[0], L[0], M[1], L[1]);
            if (pi == (int)blockIdx.x) mark(4);
        }
        const int next = pc.next;                            // (in front of the barrier: behind it warp 0 writes the next piece over this one)
        __syncthreads();
        pi = next ? next : -1;
        if (pi >= 0) plan(pi, false);                        // the block's next piece
    }
    kv_global();
    zeros(grid - 1);
    grid_barrier(a.sync, grid);
    mark(5);

    // ---- stage 2: all parts into registers, the weights of the nine folds, then the values
    uint32_t kept[2][2] = {};
    if (folds) {
        const char* const pb = a.part + (size_t)frt * WZ_SEGS * WZ_PART;
        const unsigned fb = sb + warp * WZ_FW;               // staged: [part]{values 512 B, {max, weight} 128 B}, then the gate's 16 dims of 16 rows
#pragma unroll 1
        for (int j = 0; j < nseg; j++) {
            cp16(fb + j * 640 + lane * 16, pb + (size_t)j * WZ_PART + fvw * 512 + lane * 16);
            if (t == 0) cp16(fb + j * 640 + 512 + g * 16, pb + (size_t)j * WZ_PART + 4096 + g * 16);
        }
        // the gate: from x as a copy; or words of another card (k_send_gates), [token][K/V head of the model][thread of a row tile's 8 folding warps], asked for now
        // In the order of tiles (gate_tiles: the tiles of card 1's down send them, step_half.cuh) a lane has one word in each of four pieces of 16 B: head g and g + 8, dims 16 fvw + 2 t and + 8
        const bool by_tiles = !DEC && a.gate_tiles;
        constexpr size_t GN = gate_at(64, 0);                // from head g to head g + 8
        char* const gw = !a.gate_in ? nullptr : by_tiles ? a.gate_in + gate_at(((a.kv0 + fkv) * 16 + g) * 8 + fvw, ftok) + t * 4
                                              : a.gate_in + ((size_t)ftok * a.nkv + a.kv0 + fkv) * (HD * 32) + (fvw * 32 + lane) * 16;
        auto gate_words = [&] { return by_tiles ? make_uint4(ld1v(gw), ld1v(gw + 16), ld1v(gw + GN), ld1v(gw + GN + 16)) : ld4v(gw); };
        uint4 gn = make_uint4(EMPTY16, 0, 0, 0);
        if (gw) gn = gate_words();
        else if (a.gate) cp16(fb + WZ_SEGS * 640 + lane * 16, reinterpret_cast<const char*>(a.x + (size_t)ftok * a.ldx + (a.at.g[fkv] + (lane >> 1)) * HD + 16 * fvw + 8 * (lane & 1)));
        __syncwarp();
        cp_commit();
        cp_wait<0>();
        __syncwarp();
        uint32_t gt[2][2] = {};
        if (a.gate && !gw)
#pragma unroll
            for (int r = 0; r < 2; r++)
#pragma unroll
                for (int n = 0; n < 2; n++) gt[n][r] = *reinterpret_cast<const uint32_t*>(sm + warp * WZ_FW + WZ_SEGS * 640 + ((g + 8 * r) * 2 + n) * 16 + t * 4);
        float M[2] = {-1e37f, -1e37f}, L[2] = {0.f, 0.f};
        uint32_t o[2][2] = {};
        // the weights are a chain of their own (maximum, weight), a third as long as the values' behind them
        uint4 e = lds4(fb + 512 + g * 16);
#pragma unroll 1
        for (int j = 0; j < nseg; j++) {
            const uint4 now = e;
            e = lds4(fb + min(j + 1, nseg - 1) * 640 + 512 + g * 16);   // the next part's, while this one is worked on
            const float w0 = fold_ml(M[0], L[0], __uint_as_float(now.x), __uint_as_float(now.y)), w1 = fold_ml(M[1], L[1], __uint_as_float(now.z), __uint_as_float(now.w));
            __syncwarp();
            if (t == 0) wz_sts(fb + j * 640 + 512 + g * 16, __float_as_uint(w0)), wz_sts(fb + j * 640 + 516 + g * 16, __float_as_uint(w1));
        }
        __syncwarp();
        uint4 x = lds4(fb + lane * 16);
        uint2 w = make_uint2(0, 0);
        o[0][0] = x.x, o[0][1] = x.y, o[1][0] = x.z, o[1][1] = x.w;
        x = lds4(fb + min(1, nseg - 1) * 640 + lane * 16), w = lds2(fb + min(1, nseg - 1) * 640 + 512 + g * 16);
#pragma unroll 1
        for (int j = 1; j < nseg; j++) {
            const uint4 y = x;
            const float w0 = __uint_as_float(w.x), w1 = __uint_as_float(w.y);
            const int nx = min(j + 1, nseg - 1);
            x = lds4(fb + nx * 640 + lane * 16), w = lds2(fb + nx * 640 + 512 + g * 16);
            o[0][0] = fold_v(o[0][0], y.x, w0), o[0][1] = fold_v(o[0][1], y.y, w1), o[1][0] = fold_v(o[1][0], y.z, w0), o[1][1] = fold_v(o[1][1], y.w, w1);
        }
        if (__any_sync(0xffffffffu, o[0][0] != 0x9e3779b9u)) mark(6);
        if (gw) {                                            // (behind the folds: the words have had that time)
            for (Patience wait; !arrived(gn, EMPTY16); wait()) gn = gate_words();
            if (by_tiles) st1v(gw, EMPTY16), st1v(gw + 16, EMPTY16), st1v(gw + GN, EMPTY16), st1v(gw + GN + 16, EMPTY16);
            else if (a.gate_clear) st4v(gw, make_uint4(EMPTY16, EMPTY16, EMPTY16, EMPTY16));
            gt[0][0] = gn.x, gt[1][0] = gn.y, gt[0][1] = gn.z, gt[1][1] = gn.w;
        }
        float am = 0.f;
        {                                                    // gated() of attention.cuh for the thread's four pairs, in step
            float2 av[4], ev[4];
#pragma unroll
            for (int i = 0; i < 4; i++) { av[i] = h2(o[i >> 1][i & 1]); const float2 z = b2(gt[i >> 1][i & 1]); ev[i] = make_float2(-z.x, -z.y); }
            if (a.gate) {
#pragma unroll
                for (int i = 0; i < 4; i++) ev[i].x = __expf(ev[i].x), ev[i].y = __expf(ev[i].y);
#pragma unroll
                for (int i = 0; i < 4; i++) av[i].x = av[i].x / (1.f + ev[i].x), av[i].y = av[i].y / (1.f + ev[i].y);
            }
#pragma unroll
            for (int i = 0; i < 4; i++) {
                const __nv_bfloat162 y = __floats2bfloat162_rn(av[i].x, av[i].y);
                const float2 qv = __bfloat1622float2(y);
                am = fmaxf(am, fmaxf(fabsf(qv.x), fabsf(qv.y)));
                kept[i >> 1][i & 1] = *reinterpret_cast<const uint32_t*>(&y);
            }
        }
#pragma unroll
        for (int r = 0; r < 2; r++) {
            const int col = (fkv * 16 + g + 8 * r) * HD + 16 * fvw + 2 * t;
#pragma unroll
            for (int n = 0; n < 2; n++) {
                if (!DEC) *reinterpret_cast<uint32_t*>(a.y + (size_t)ftok * a.ldy + col + 8 * n) = kept[n][r];
            }
        }
        am = shmax<32>(am);
        if (lane == 0) raise(a.amax + ftok, am);
        mark(7);
    }
    if (!DEC) return;
    grid_barrier(a.sync, grid);
    mark(8);

    // ---- stage 3: INT8 rows and the sums of 256 columns (whole numbers: exact in any order)
    if (folds) {
        const float inv = 1.f / a8_scale(__ldcg(a.amax + ftok));
#pragma unroll
        for (int r = 0; r < 2; r++) {
            const int col = (fkv * 16 + g + 8 * r) * HD + 16 * fvw + 2 * t;
            int ss = 0;
#pragma unroll
            for (int n = 0; n < 2; n++) {
                const float2 qv = b2(kept[n][r]);
                const int c0 = a8(qv.x, inv), c1 = a8(qv.y, inv);
                *reinterpret_cast<uint16_t*>(a.yq + (size_t)ftok * a.d.nq * HD + x_pos(col + 8 * n)) = (uint16_t)bytes4(c0, c1, 0, 0);
                ss += c0 + c1;
            }
            ss += __shfl_xor_sync(0xffffffffu, ss, 1), ss += __shfl_xor_sync(0xffffffffu, ss, 2), ss += __shfl_xor_sync(0xffffffffu, ss, 4);
            if ((lane & 7) == 0) atomicAdd(a.ys + (size_t)(fkv * 8 + (g >> 1) + 4 * r) * a.lds + ftok, (float)ss);
        }
    }
    mark(9);
}

}  // namespace gl
