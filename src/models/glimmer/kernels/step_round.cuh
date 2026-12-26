// The round on one card, 1 to 32 rows: a product that is on the card before its input ([gl15-round]). One block to an SM, alive for the whole launch.
//   shares   every block owns a fixed range of the matrix's tiles (16 rows each) and takes them through all columns in rounds of W x MR tiles; 64 columns per stage through shared
//            memory, as the chunk kernel (prefill_products.cuh). No tickets, no pieces, no sums in global memory: the addresses of a block's weights are known when it starts
//   early    so it asks for its first stages at once (`lead`), while the first T blocks do the row work in front of the product (PRO: 1 residual + norm + INT8 rows, as k_residual;
//            2 INT8 rows of the FFN's output, as k_quant<true>) and open a gate. Three launches of a layer vanish
//   next     blocks that are done put the first stages of the next launch's shares into L2
// Bits: the terms, their rounding and the ending are those of the other product kernels (format.cuh), the row work calls the functions of step_norm.cuh with the same 416 threads: a
// row's bits do not depend on the form. Checked against today's kernels by tools/glimmer/round_bench.cu.
// Warps without a tile leave at the gate: a warp that spins on a barrier takes every second instruction slot of its scheduler.
// arch: public (kernel benches in tools/glimmer)
#pragma once
#include "format.cuh"
#ifndef GL_ROUND_PRODUCTS_ONLY                               // step_round.cu: a second translation unit must not define step_norm.cuh's kernels again; no row work there
#include "step_norm.cuh"
#endif

namespace gl {

constexpr int RD_SMAX = 10, RD_GATES = 4, RD_REC = 8;        // RD_REC: groups whose scales and sums are in shared memory; at most (RD_REC - 2) x 4 / CW stages on their way
template <int MR, int NT, int W, int CW = 1, int BW = W> struct RdShape {  // W x MR tiles a round; BW warps in the block (W x TW work; 16 with row work in front, which needs 13)
    static constexpr int SLOTS = W * MR, ROWS = SLOTS * 16, TOK = NT * 8, TH = BW * 32, SPG = 4 / CW;
    static constexpr int WB = ROWS * 32 * CW, ST = WB + TOK * 64 * CW;           // a stage: 64 CW columns of the round's tiles and of the rows
    static constexpr int RB = ROWS * 4 + TOK * 4;                                // a group's scales and sums; ring of RD_REC
    static constexpr int TAIL = RD_REC * RB + 16 + 2 * RD_SMAX * 8;                   // + quad of the start value, barriers
    static constexpr int FIT = (100352 - TAIL) / ST, S = FIT > RD_SMAX ? RD_SMAX : FIT;
    static constexpr int SMEM = S * ST + TAIL;
    static_assert(S >= 3 && (CW == 1 || CW == 2 || CW == 4), "at least three stages; whole groups");
};
// The next launch's first stages, for L2: block b of `blocks` takes the first `stages` x 512 bytes of the tiles of its own first round there
struct RoundNext { const uint4* w = nullptr; int ntile = 0, G = 0, slots = 16, stages = 0; };
struct RoundP {
    const int* cut = nullptr;                                // [grid + 1] first tile of every block; null: equal shares
    int depth = 6;                                           // stages on their way
    int lead = 0;                                            // PRO: stages of weights asked for in front of the gate (at most depth)
    int late = 0;                                            // PRO: 1 = a block with a row asks only behind its row
    int poll = 0;                                            // PRO: cycles between two looks at the gate
    int rot = 0;                                             // 1: every block begins at columns of its own and goes round. All blocks need every row's 64 bytes of a stage, and at the
                                                             // same moment they queue at one slice of L2 (R1: 820 cycles a stage whatever the tiles)
    int dbg = 0;                                             // bench, wrong results: 1 no products (every load kept), 2 rows copied for the first stages only, 4 the rows' bytes loaded once a stage, not once a chunk
    unsigned* gate = nullptr; int word = 0;                  // PRO: [RD_GATES] counters; this launch's. A launch clears the others: launches in a row take different ones, the first of a
                                                             // chain 0 and no other one 0 (round_word)
#ifndef GL_ROUND_PRODUCTS_ONLY
    const bf16* ry = nullptr; float* h = nullptr; const int* sel = nullptr; const float *wpost = nullptr, *wpre = nullptr; const float* abl_v = nullptr; float abl_s = 0.f; Steer st = {}; int layer = 0; float* zero = nullptr;   // PRO 1: as k_residual
#endif
    const bf16* f = nullptr;                                 // PRO 2: the bf16 rows [row][K]; their largest values are in x.amax
    RoundNext next = {};
    unsigned long long* stamp = nullptr;                     // bench: [block][2] ns at the gate, at the end; then [block][16 warps][8] cycles: waiting for a stage, multiplying,
                                                             // asking for the next, rounding a group, storing, all; first stage landed, last stage landed (from the block's start)
};
GL_HD constexpr int round_word(int i) { return i ? 1 + (i - 1) % (RD_GATES - 1) : 0; }   // of launch i of a chain (at least two launches)

DI unsigned long long rd_ns() { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
// one thread of every block. Past L1; and nothing the gate stands for has been read on this SM before
DI void round_wait(const unsigned* gate, unsigned need, int poll) {
    unsigned v;
    const long long c0 = clock64();
    for (;;) {
        asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(v) : "l"(gate) : "memory");
        if (v >= need) break;
        const long long c1 = clock64();
        if (c1 - c0 > (1ll << 34)) __trap();                 // about 10 s: a fault, not a wait
        while (clock64() - c1 < poll) {}
    }
}
#ifndef GL_ROUND_PRODUCTS_ONLY
// k_quant<true> for one row, by threads 0 .. 415 (whole warps)
DI void round_quant_row(const bf16* __restrict__ x, int K, const Int8Rows& o, int tok) {
    const int tid = threadIdx.x;
    const uint4* r = reinterpret_cast<const uint4*>(x + (size_t)tok * K);
    uint32_t w[3][8];
#pragma unroll
    for (int i = 0; i < 3; i++) {
        const int j = tid + i * 416;
        uint4 a = make_uint4(0, 0, 0, 0), b = a;
        if (j < K / 16) a = r[2 * j], b = r[2 * j + 1];
        w[i][0] = a.x, w[i][1] = a.y, w[i][2] = a.z, w[i][3] = a.w, w[i][4] = b.x, w[i][5] = b.y, w[i][6] = b.z, w[i][7] = b.w;
    }
    const float inv = 1.f / a8_scale(o.amax[tok]);
#pragma unroll
    for (int i = 0; i < 3; i++) {
        const int j = tid + i * 416;
        int sum = 0;
        uint32_t v[4];
#pragma unroll
        for (int t = 0; t < 4; t++) {
            const float2 p = b2(w[i][2 * t]), q = b2(w[i][2 * t + 1]);
            const int a = a8(p.x, inv), b = a8(p.y, inv), c = a8(q.x, inv), d = a8(q.y, inv);
            sum += (a + b) + (c + d), v[t] = bytes4(a, b, c, d);
        }
        if (j < K / 16) st_words(o.q + (size_t)tok * K + (j >> 2) * 64, v);
#pragma unroll
        for (int s = 1; s < 16; s <<= 1) sum += __shfl_xor_sync(0xffffffffu, sum, s);
        if ((tid & 15) == 0 && j < K / 16) o.xs[(size_t)(j >> 4) * o.lds + tok] = (float)sum;
    }
}
// k_residual<true, STEER> for one row: threads 0 .. 415 do it, the others keep step at its barriers
template <bool STEER> DI void round_residual_row(const RoundP& p, const Int8Rows& o, int row, float* sm) {
    const int tid = threadIdx.x;
    if (tid < N_TH) {
        float post[16], pre[16], v[16];
        ld16(p.wpost, post), ld16(p.wpre, pre);
        float* hr = p.h + (size_t)(p.sel ? p.sel[row] : row) * HID;
        ld16(hr, v);
        const uint4* q = reinterpret_cast<const uint4*>(p.ry + (size_t)row * HID) + 2 * tid;
        const uint4 a = q[0], b = q[1];
        add_row(v, a, b, post, sm, p.abl_v, p.abl_s);
        if (STEER) steer_row(v, p.st, row, p.layer, sm);
        st16(hr, v);
        if (p.zero && tid == 0) p.zero[row] = 0.f;
        norm_row(v, pre, o, row, sm);
    } else {
        if (p.abl_v) __syncthreads(), __syncthreads();       // add_row ablation
        __syncthreads(), __syncthreads();                    // add_row
        if (STEER) { const SteerRow s = p.st.row[row]; if (s.vec >= 0 && p.layer >= s.lo && p.layer <= s.hi && s.mode != 0) __syncthreads(), __syncthreads(); }
        __syncthreads(), __syncthreads(), __syncthreads();   // norm_row, int8_row
    }
}
#endif

// TW: warps of a tile: each has a part of the row tiles (NE of them) and copies a part of the chunks. LF: all loads of a stage in front of its products. HW: the block's warps without a
// tile stay and copy the rows' bytes and the group records of every stage (helpers); XW: so many warps more in the block, for that
template <int MR, int NT, int W, int CW, int EPI, int PRO, bool STEER = false, int TW = 1, bool LF = false, bool HW = false, int XW = 0>
__global__ void __launch_bounds__((PRO ? 16 : W * TW + XW) * 32, 1) k_round(const __grid_constant__ Mat m, const __grid_constant__ Act x, void* __restrict__ y, int ldy, float* __restrict__ amax_out, const __grid_constant__ RoundP p) {
    using P = RdShape<MR, NT, W, CW, PRO ? 16 : W * TW + XW>;
    static_assert(CW % TW == 0 && W * TW + XW <= 16 && (!XW || HW), "a tile's warps share the chunks of a stage");
    constexpr int NE = (NT + TW - 1) / TW;
    constexpr int SPG = P::SPG;
    extern __shared__ __align__(128) char sm[];
    __shared__ float rs[16];
    constexpr int S = P::S;
    const unsigned s0 = sma(sm), r0 = s0 + S * P::ST, q0 = r0 + RD_REC * P::RB, b0 = q0 + 16;   // b0: barriers full[S], empty[S]
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int G = m.K / GRP, nb = gridDim.x, b = blockIdx.x, all = m.N / 16, nt = x.T, NK = G * SPG;
    // this block's share, its rounds, and the warps that have a tile in the longest one
    const int t0 = p.cut ? p.cut[b] : (int)((long long)all * b / nb), t1 = p.cut ? p.cut[b + 1] : (int)((long long)all * (b + 1) / nb);
    const int n = t1 - t0, nr = (n + P::SLOTS - 1) / P::SLOTS, most = nr ? (n + nr - 1) / nr : 0, na = TW * ((most + MR - 1) / MR), A = na * 32;
    const bool act = warp < na;
    const int nhw = HW && nr == 1 ? (PRO ? 16 : W * TW + XW) - na : 0;   // helper warps. Only with one round: the ring of group records is counted by round, and a helper that is ahead
                                                                         // would write the next round's records over places the round before still needs (R13)
    const int ts = warp / TW, tw = warp % TW, e0 = tw * NE;   // tile slot of the warp, its part, its first row tile
    const int D = max(1, min(min(p.depth, S - 1), (RD_REC - 2) * SPG));
    if (tid == 0) {
        *reinterpret_cast<uint4*>(sm + S * P::ST + RD_REC * P::RB) = make_uint4(MAGIC_BITS, MAGIC_BITS, MAGIC_BITS, MAGIC_BITS);
        for (int i = 0; i < S && na; i++) {
            asm volatile("mbarrier.init.shared.b64 [%0], %1;" ::"r"(b0 + i * 8), "r"(A + nhw * 32) : "memory");
            asm volatile("mbarrier.init.shared.b64 [%0], %1;" ::"r"(b0 + (S + i) * 8), "r"(na) : "memory");
        }
        if (PRO && b == 0)
            for (int i = 0; i < RD_GATES; i++) if (i != p.word) p.gate[i] = 0;
    }
    __syncthreads();
    auto wait = [&](unsigned bar, unsigned parity) {
        uint32_t ok;
        do { asm volatile("{ .reg .pred p; mbarrier.test_wait.parity.shared.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }" : "=r"(ok) : "r"(bar), "r"(parity) : "memory"); } while (!ok);
    };
    // ---- loader: running sources of this thread, for the round that is being asked for
    const uint4* wg[MR];
    const int8_t* xg[NT];
    bool wok[MR], xok[NT];
    int tile0 = 0, ntile = 0, wk = 0;                        // wk: stages of this round whose weights are asked for
    const int grot = p.rot ? (int)((long long)G * b / nb) : 0;
    auto col = [&](int k) { int gr = k / SPG + grot; if (gr >= G) gr -= G; return gr * 4 + k % SPG * CW; };   // the first chunk of 64 columns of stage k of a round
    auto grp = [&](int j) { int gr = j + grot; if (gr >= G) gr -= G; return gr; };
    auto round_of = [&](int r) {
        tile0 = t0 + (int)((long long)n * r / nr), ntile = t0 + (int)((long long)n * (r + 1) / nr) - tile0;
#pragma unroll
        for (int i = 0; i < MR; i++) { const int q = ts * MR + i; wok[i] = q < ntile; wg[i] = m.w + (size_t)(tile0 + (wok[i] ? q : 0)) * G * 128 + lane; }   // every warp copies its own tiles
        wk = 0;
#pragma unroll
        for (int i = 0; i < NT; i++) { const int q = tid + i * A; xok[i] = (q >> 2) < nt; xg[i] = x.q + (size_t)(xok[i] ? q >> 2 : 0) * m.K + (q & 3) * 16; }
    };
    int pre = 0;                                             // stages whose weights are asked for already
    if (act && nr) {
        round_of(0);
        if (PRO && !(p.late && b < nt)) {
            pre = min(min(p.lead, D), NK);
#pragma unroll 1
            for (int k = 0; k < pre; k++)
#pragma unroll
                for (int i = 0; i < MR; i++)
#pragma unroll
                    for (int c = 0; c < CW; c++) if (c % TW == tw) cp16(s0 + k * P::ST + c * (P::WB / CW) + ((ts * MR + i) * 32 + lane) * 16, wg[i] + (col(k) + c) * 32, wok[i]);
        }
    }
#ifdef GL_ROUND_PRODUCTS_ONLY
    static_assert(!PRO, "no row work in this translation unit");
#else
    // ---- the row work in front, and the gate
    if (PRO) {
        const Int8Rows o{const_cast<int8_t*>(x.q), const_cast<float*>(x.xs), const_cast<float*>(x.amax), x.ldt};
        if (b < nt) {
            if (PRO == 1) round_residual_row<STEER>(p, o, b, rs);
            else if (tid < N_TH) round_quant_row(p.f, m.K, o, b);
            __threadfence();
            __syncthreads();
            if (tid == 0) atomicAdd(p.gate + p.word, 1u);
        }
        if (tid == 0) round_wait(p.gate + p.word, (unsigned)nt, p.poll);
        __syncthreads();
        if (p.stamp && tid == 0) p.stamp[2 * b] = rd_ns();
    }
#endif
    if (!act || !nr) {
        if (p.stamp && tid == 0) p.stamp[2 * b + 1] = rd_ns();
        if (nhw && warp >= na) {                             // a helper: the same ring of stages as the warps that multiply, as far ahead as the ring has room
            const int hq = (warp - na) * 32 + lane, HT = nhw * 32, nrw = na / TW * MR * 4;
            int hi = 0, hs = 0;
#pragma unroll 1
            for (int r = 0; r < nr; r++) {
                round_of(r);
#pragma unroll 1
                for (int k = 0; k < NK; k++) {
                    if (hs) wait(b0 + (S + hi) * 8, (hs - 1) & 1);
                    const unsigned d = s0 + hi * P::ST;
                    const int cst = col(k);
#pragma unroll 1
                    for (int q = hq; q < P::TOK * 4 * CW; q += HT) {
                        const int c = q / (P::TOK * 4), z = q % (P::TOK * 4), row = z >> 2;
                        cp16(d + P::WB + c * P::TOK * 64 + z * 16, x.q + (size_t)(row < nt ? row : 0) * m.K + (z & 3) * 16 + (size_t)(cst + c) * 64, row < nt);
                    }
#pragma unroll 1
                    for (int w = 0; w < 2; w++) {            // the groups whose scales and sums are asked for with this stage: group 0 with stage 0, the next group with a group's last stage
                        const int j = w == 0 ? (k == 0 ? 0 : -1) : (k % SPG == SPG - 1 && k + 1 < NK ? k / SPG + 1 : -1);
                        if (j < 0) continue;
                        const unsigned e = r0 + (j & (RD_REC - 1)) * P::RB;
                        const int gr = grp(j);
#pragma unroll 1
                        for (int q = hq; q < nrw + P::TOK / 4; q += HT) {
                            if (q < nrw) cp16(e + q * 16, reinterpret_cast<const char*>(m.sc + ((size_t)(tile0 + ((q >> 2) < ntile ? q >> 2 : 0)) * G + gr) * 8) + (q & 3) * 16);
                            else { const int v = (q - nrw) * 4; cp16(e + P::ROWS * 4 + v * 4, x.xs + (size_t)gr * x.ldt + (v < nt ? v : 0)); }
                        }
                    }
                    asm volatile("cp.async.mbarrier.arrive.noinc.shared.b64 [%0];" ::"r"(b0 + hi * 8) : "memory");
                    if (++hi == S) hi = 0, hs++;
                }
            }
        }
        return;
    }
    // lane parts of the shared-memory addresses
    const unsigned wl = s0 + (ts * MR * 32 + lane) * 16, xl = s0 + P::WB + (g * 4 + t) * 16 + e0 * 512;   // (a row tile past NT: bytes of shared memory that nobody uses, results dropped)
    const unsigned scl = r0 + (ts * MR * 8 + g) * 8, xsl = r0 + P::ROWS * 4 + 2 * t * 4 + e0 * 32;
    const int NRW = na / TW * MR * 4;
    auto records = [&](int j) {                              // scales and sums of the round's j-th group
        const unsigned d = r0 + (j & (RD_REC - 1)) * P::RB;
        const int gr = grp(j);
        if (tid < NRW) cp16(d + tid * 16, reinterpret_cast<const char*>(m.sc + ((size_t)(tile0 + ((tid >> 2) < ntile ? tid >> 2 : 0)) * G + gr) * 8) + (tid & 3) * 16);
        else if (tid - NRW < P::TOK / 4) { const int q = (tid - NRW) * 4; cp16(d + P::ROWS * 4 + q * 4, x.xs + (size_t)gr * x.ldt + (q < nt ? q : 0)); }
    };
    int ii = 0, is = 0, ci = 0, cs = 0;                      // stages issued / consumed: slot and round of the ring
    auto issue = [&](int k) {
        if (is) wait(b0 + (S + ii) * 8, (is - 1) & 1);       // every warp has read what this slot held
        const unsigned d = s0 + ii * P::ST;
        const int cst = col(k);
        if (pre) pre--;
        else
#pragma unroll
            for (int i = 0; i < MR; i++)
#pragma unroll
                for (int c = 0; c < CW; c++) if (c % TW == tw) cp16(d + c * (P::WB / CW) + ((ts * MR + i) * 32 + lane) * 16, wg[i] + (cst + c) * 32, wok[i]);   // a copy that is not ok clears its place
        if (!nhw && (!(p.dbg & 2) || k < S))
#pragma unroll
            for (int i = 0; i < NT; i++)
#pragma unroll
                for (int c = 0; c < CW; c++) if (tid + i * A < P::TOK * 4) cp16(d + P::WB + c * P::TOK * 64 + (tid + i * A) * 16, xg[i] + (cst + c) * 64, xok[i]);
        if (!nhw && k == 0) records(0);
        if (!nhw && k % SPG == SPG - 1 && k + 1 < NK) records(k / SPG + 1);
        asm volatile("cp.async.mbarrier.arrive.noinc.shared.b64 [%0];" ::"r"(b0 + ii * 8) : "memory");
        if (++ii == S) ii = 0, is++;
    };
    const uint4 mq = lds4(q0);
    const bool ck = p.stamp != nullptr;
    long long twt = 0, tp = 0, ti = 0, tt = 0, te = 0, first = 0, last = 0;
    const long long cstart = clock64();
#pragma unroll 1
    for (int r = 0; r < nr; r++) {
        if (r) round_of(r);
#pragma unroll 1
        for (int k = 0; k < D && k < NK; k++) issue(k);
        uint32_t f[MR][NE][4], c[MR][NE][4];
#pragma unroll
        for (int a = 0; a < MR; a++)
#pragma unroll
            for (int e = 0; e < NE; e++)
#pragma unroll
                for (int i = 0; i < 4; i++) { f[a][e][i] = sum_start(G); c[a][e][i] = 0u; }
#pragma unroll 1
        for (int gr = 0; gr < G; gr++) {
#pragma unroll
            for (int h = 0; h < SPG; h++) {
                const int k = gr * SPG + h;
                const long long ca = ck ? clock64() : 0;
                wait(b0 + ci * 8, cs & 1);
                const long long cb = ck ? clock64() : 0;
                if (ck) { twt += cb - ca, last = cb - cstart; if (!first) first = cb - cstart; }
                if (LF) {
                    uint4 wv[CW][MR], vv[CW][NE];
#pragma unroll
                    for (int cw = 0; cw < CW; cw++) {
                        const unsigned so = ci * P::ST + cw * (P::WB / CW), sx = ci * P::ST + cw * P::TOK * 64;
#pragma unroll
                        for (int i = 0; i < MR; i++) wv[cw][i] = lds4(wl + so + i * 512);
#pragma unroll
                        for (int e = 0; e < NE; e++) vv[cw][e] = lds4(xl + sx + e * 512);
                    }
#pragma unroll
                    for (int cw = 0; cw < CW; cw++)
#pragma unroll
                        for (int i = 0; i < MR; i++) {
                            uint32_t a0[4], a1[4];
                            frag(a0, wv[cw][i].x, wv[cw][i].y), frag(a1, wv[cw][i].z, wv[cw][i].w);
#pragma unroll
                            for (int e = 0; e < NE; e++) {
                                const uint4 v = vv[cw][e];
                                if (h * CW + cw == 0) mma0(c[i][e], a0, v.x, v.y, mq); else mma(c[i][e], a0, v.x, v.y);
                                mma(c[i][e], a1, v.z, v.w);
                            }
                        }
                } else
#pragma unroll
                for (int cw = 0; cw < CW; cw++) {
                    const unsigned so = ci * P::ST + cw * (P::WB / CW), sx = ci * P::ST + cw * P::TOK * 64;
                    uint32_t a[MR][2][4];
#pragma unroll
                    for (int i = 0; i < MR; i++) { const uint4 w = lds4(wl + so + i * 512); frag(a[i][0], w.x, w.y), frag(a[i][1], w.z, w.w); }
#pragma unroll
                    for (int e = 0; e < NE; e++) {
                        const uint4 v = lds4(xl + ((p.dbg & 4) ? ci * P::ST : sx) + e * 512);
#pragma unroll
                        for (int i = 0; i < MR; i++) {
                            if (p.dbg & 1) { c[i][e][0] ^= v.x ^ a[i][0][0], c[i][e][1] ^= v.y ^ a[i][0][2], c[i][e][2] ^= v.z ^ a[i][1][0], c[i][e][3] ^= v.w ^ a[i][1][2]; continue; }
                            if (h * CW + cw == 0) mma0(c[i][e], a[i][0], v.x, v.y, mq); else mma(c[i][e], a[i][0], v.x, v.y);
                            mma(c[i][e], a[i][1], v.z, v.w);
                        }
                    }
                }
                if (lane == 0) { unsigned long long z; asm volatile("mbarrier.arrive.shared.b64 %0, [%1];" : "=l"(z) : "r"(b0 + (S + ci) * 8) : "memory"); }
                if (++ci == S) ci = 0, cs++;
                const long long cc = ck ? clock64() : 0;
                if (k + D < NK) issue(k + D);
                if (ck) tp += cc - cb, ti += clock64() - cc;
            }
            const long long cd = ck ? clock64() : 0;
            const unsigned ro = (gr & (RD_REC - 1)) * P::RB;
#pragma unroll
            for (int i = 0; i < MR; i++) {
                const uint2 z = lds2(scl + ro + i * 64);
                const Sc u = sc_lo(z.x), v = sc_hi(z.y);
#pragma unroll
                for (int e = 0; e < NE; e++) {
                    const uint2 q = lds2(xsl + ro + e * 32);
                    const float u0 = __uint_as_float(q.x), u1 = __uint_as_float(q.y);
                    f[i][e][0] += term(c[i][e][0], u0, u), f[i][e][1] += term(c[i][e][1], u1, u), f[i][e][2] += term(c[i][e][2], u0, v), f[i][e][3] += term(c[i][e][3], u1, v);
                }
            }
            if (ck) tt += clock64() - cd;
        }
        // ---- the round's tiles are done
        const long long ce = ck ? clock64() : 0;
        float gq[MR][2];
#pragma unroll
        for (int i = 0; i < MR; i++) { const float* q = m.grid + (tile0 + min(ts * MR + i, ntile - 1)) * 16 + g; gq[i][0] = q[0], gq[i][1] = q[8]; }
#pragma unroll
        for (int e = 0; e < NE; e++)
#pragma unroll
            for (int j = 0; j < 2; j++) {
                const int tk = (e0 + e) * 8 + 2 * t + j;
                float mv = 0.f;
                if (tk < nt) {
                    const float z = a8_scale(x.amax[tk]);
                    const size_t row = (size_t)tk * ldy;
#pragma unroll
                    for (int i = 0; i < MR; i++) {
                        const int tl = ts * MR + i;
                        if (tl >= ntile) continue;
                        const float u = sum_out(f[i][e][j], gq[i][0], z), v = sum_out(f[i][e][2 + j], gq[i][1], z);
                        if (EPI == E_GLU) { const bf16 o = __float2bfloat16(silu(u) * v); reinterpret_cast<bf16*>(y)[row + (tile0 + tl) * 8 + g] = o; mv = fmaxf(mv, fabsf(__bfloat162float(o))); }
                        else if (EPI == E_SUM) reinterpret_cast<bf16*>(y)[row + (tile0 + tl) * 8 + g] = __float2bfloat16(u + v);
                        else if (EPI == E_BF) { bf16* o = reinterpret_cast<bf16*>(y) + row + (tile0 + tl) * 16 + g; o[0] = __float2bfloat16(u), o[8] = __float2bfloat16(v); }
                        else { float* o = reinterpret_cast<float*>(y) + row + (tile0 + tl) * 16 + g; o[0] = u, o[8] = v; }
                    }
                }
                if (EPI == E_GLU) {
#pragma unroll
                    for (int o = 4; o < 32; o <<= 1) mv = fmaxf(mv, __shfl_xor_sync(0xffffffffu, mv, o));
                    if (g == 0 && tk < nt) raise(amax_out + tk, mv);
                }
            }
        if (ck) te += clock64() - ce;
    }
    if (ck && lane == 0) {
        unsigned long long* o = p.stamp + 2 * nb + (b * 16 + warp) * 8;   // (16 warps at most)
        o[0] = twt, o[1] = tp, o[2] = ti, o[3] = tt, o[4] = te, o[5] = clock64() - cstart, o[6] = first, o[7] = last;
    }
    if (p.stamp && tid == 0) p.stamp[2 * b + 1] = rd_ns();
    // ---- the next launch's first stages into L2: a word of every 32 bytes, one load on its way per thread
    if (p.next.stages) {
        const RoundNext& q = p.next;
        const int a0 = (int)((long long)q.ntile * b / nb), a1 = (int)((long long)q.ntile * (b + 1) / nb), an = a1 - a0, ar = (an + q.slots - 1) / q.slots, first = ar ? an / ar : 0;
        const int per = q.stages * 16;                       // sectors of a tile
        uint32_t v = 0;
        for (int i = tid; i < first * per; i += A) {
            const char* s = reinterpret_cast<const char*>(q.w + (size_t)(a0 + i / per) * q.G * 128) + (i % per) * 32;
            v = *reinterpret_cast<const uint32_t*>(s + (v == 0x7a3c19e5u ? 4 : 0));
        }
        if (v == 0x7a3c19e5u) rs[0] = 1.f;
    }
}
}  // namespace gl
