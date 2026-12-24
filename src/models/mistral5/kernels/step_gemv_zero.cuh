// The FFN launch of a step with 5 to 8 rows, written from zero [m5-rowzero]. Piece of kernels.cuh, behind step_gemv_rows.cuh. The forms that lost (the inputs by cp.async, two groups of
// rows, a dry pass, the routed w2 from a counter) stand on perf/mistral5-rowzero.
// What was measured first (K0): a launch is the sum of its blocks' lives over its places, and a block's life is two to four times its instructions, because its
// trips to memory follow each other while it holds a place. So here a block stays, and the trips of its next unit are under way while this unit's products run.
// The sums are those of TcR, ColL and ColM: the same products in the same mma, the same order of every fp32 addition. What is free and used: which block makes a unit, when it asks
// for its operands, and who finishes a piece.
// Rules
// - A unit stores at the place its number gives; no sum's order depends on which block made it.
// - Words that another SM wrote in this launch or the one before are read with ldv (L1 has no coherence).
// - All jobs of a launch share one pool of shared memory: POOL is the launch's.
constexpr int ZPOOL = 9600;                              // ColL's lists and sums of one unit; ZS1W 8,192 B, ZS2 6,912

// Shared w1 by parts of the columns (the sums of TcR<F8, 2, 6, E_LIST, IN_RMS, 2, 2>). Measured (Z1, Z2): a tile's block pulls its weights (51 KB) AND the
// whole converted input (49 KB a group of 8 rows) through its SM's port, on 43 or 86 SMs. Here a block has ONE of the six partial sums (two chunks: 8.2 KB of inputs, read once
// into shared memory) for six tiles, a tile a warp: 58 KB a block, on 90 blocks. The six partial sums of a tile meet in `part` ([group][tile][6][8 rows][16]); ZS1F adds them in
// their order, rounds the piece and writes its lists.
HD constexpr size_t zs1_part(int unit, int nt, int tile, int k) { return ((size_t)(unit * nt + tile) * 6 + k) * 128; }
template <int POOL = ZPOOL> struct ZS1W {
    GemvP p; const unsigned* xp; float* part;
    static constexpr int RU = 8, NW = 6;
    static int blocks(int rows) { return (rows / 16 + NW - 1) / NW * 6; }
    struct Ck { uint4 v[8], sc; };
    DI void run(int blk, int unit, u64* prof) const {
        struct Pool { uint4 in[16][32]; };
        static_assert(sizeof(Pool) <= POOL);
        uint4 (&in)[16][32] = ((Pool*)shared_pool<POOL>())->in;
        const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, q = lane & 3, nb = p.nb, k = blk % 6, tile = blk / 6 * NW + warp, nt = p.rows / 16;
        if (warp >= NW) return;
        const bool mine = tile < nt;
        const char* wb = p.w + (u64)(mine ? tile : 0) * tc_tile(F8, nb) + (size_t)k * 2 * (8 * tc_blk(F8) + tc_sc(F8));
        constexpr int CB = 8 * tc_blk(F8) + tc_sc(F8);
        Ck ck[2];
        uint4 z[3];                                       // the inputs first (it changed nothing: Z4)
#pragma unroll
        for (int i = 0; i < 3; i++) if (warp + i * NW < 16) z[i] = ((const uint4*)xp)[(size_t)(unit * nb + k * 16 + warp + i * NW) * 32 + lane];
        if (mine) {
#pragma unroll
            for (int c = 0; c < 2; c++) {
                const char* cp = wb + c * CB;
#pragma unroll
                for (int b = 0; b < 8; b++) ck[c].v[b] = ldcs(cp + b * tc_blk(F8) + lane * 16);
                ck[c].sc = ldcs(cp + 8 * tc_blk(F8) + g * 16);
            }
        }
#pragma unroll
        for (int i = 0; i < 3; i++) if (warp + i * NW < 16) in[warp + i * NW][lane] = z[i];
        __syncthreads();
        PMARK(prof, 6);
        if (!mine) return;
        float r[4][4];
#pragma unroll
        for (int i = 0; i < 4; i++) r[i][0] = r[i][1] = r[i][2] = r[i][3] = 0.f;
#pragma unroll
        for (int c = 0; c < 2; c++) {
            const Ck& cc = ck[c];
#pragma unroll
            for (int pr = 0; pr < 4; pr++) {
                float acc[2][4];
#pragma unroll
                for (int i = 0; i < 2; i++) {
                    const int b = 2 * pr + i;
                    unsigned x[4], a[4], d[4];
                    const uint4 xc = in[c * 8 + b][lane];
                    x[0] = xc.x, x[1] = xc.y, x[2] = xc.z, x[3] = xc.w;
                    const uint4 w = cc.v[b];
                    float ac2[4] = {0.f, 0.f, 0.f, 0.f};
                    acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f;
                    pair8(w.x, a[0], a[1]), pair8(w.y, a[2], a[3]), pair8(w.z, d[0], d[1]), pair8(w.w, d[2], d[3]);
                    mma(acc[i], a, x[0], x[1]);
                    mma(ac2, d, x[2], x[3]);
#pragma unroll
                    for (int kk = 0; kk < 4; kk++) acc[i][kk] += ac2[kk];
                }
                const unsigned sc = pr == 0 ? cc.sc.x : pr == 1 ? cc.sc.y : pr == 2 ? cc.sc.z : cc.sc.w;
#pragma unroll
                for (int kk = 0; kk < 4; kk++) {
                    acc[0][kk] *= e8((sc >> (kk < 2 ? 0 : 16)) & 255u, 0), acc[1][kk] *= e8((sc >> (kk < 2 ? 8 : 24)) & 255u, 0);
                    r[pr][kk] += (acc[0][kk] + acc[1][kk]) * 1.f;
                }
            }
        }
        float* o = part + zs1_part(unit, nt, tile, k);
#pragma unroll
        for (int kk = 0; kk < 4; kk++) o[(2 * q + (kk & 1)) * 16 + g + 8 * (kk >> 1)] = ((r[0][kk] + r[1][kk]) + (r[2][kk] + r[3][kk])) * 256.f;
    }
};
// the pieces of ZS1W: a warp per piece and row of the step, behind the counter of its blocks (Dep).
template <int POOL = ZPOOL> struct ZS1F {
    GemvP p; ListP ls; const float* part;
    static constexpr int RU = 8;
    static int blocks(int rows, int nr, int T) { return (rows / 32 * nr + T / 32 - 1) / (T / 32); }
    DI void run(int blk, int unit, u64* prof) const {
        const int lane = threadIdx.x & 31, i = blk * (blockDim.x >> 5) + (threadIdx.x >> 5), np = p.rows / 32, nt = p.rows / 16, row0 = unit * 8, nr = min(8, p.nr - row0);
        const int piece = i % np, n = i / np;
        PMARK(prof, 6);
        if (n >= nr) return;
        const int o = row0 + n, tile = piece * 2 + (lane >> 4);
        float s = 0.f;
#pragma unroll
        for (int k = 0; k < 6; k++) s += __uint_as_float(ldv((const unsigned*)part + zs1_part(unit, nt, tile, k) + n * 16 + (lane & 15)));
        s = act2(s);
        if (p.fq) s = lo(f2b(r4(s))), s = fpe(s, fp8_grid(wmax(s)));
        else s = lo(f2b(s));
        const unsigned on = __ballot_sync(0xffffffffu, s != 0.f);
        if (s != 0.f) ls.ent[(o * ls.pieces + piece) * 32 + __popc(on & ((1u << lane) - 1u))] = list_word<F8, 2>(s, piece, lane);
        __threadfence();
        __syncwarp();
        if (lane == 0) *(volatile unsigned*)(ls.cnt + o * ls.pieces + piece) = list_tag(ls, p.ctl, o) | __popc(on);
    }
};

// Shared w2 (the sums of ColL<F8, 2, 6> / ColM): a block is one unit (128 weight rows, a part) and takes ALL rows of the step, one after the other: the counts of all rows in
// one wait, the next row's list joined and its DEPTH chunks asked for before this row's products, the list after that on its way. One count for the all-reduce at the end, not one a row.
template <int DEPTH, int POOL = ZPOOL> struct ZS2 {
    GemvP p; ListP ls; int parts; unsigned* rc = nullptr;
    static constexpr int RU = MAXR, K = 2, NW = 6, CT = cpiece(F8), RL = 32 / K;   // RL: rows of a step at most, a lane a count
    using L = ColL<F8, K, NW, 1, POOL>;
    using Ch = typename L::Chunk;
    static int parts_of(int nb) { return L::parts_of(nb); }
    static int blocks(int rows, int parts) { return rows / 128 * parts; }
    // ColL::piece's end for K = 2, as it stands there
    DI static void fin(float (&s)[4], const float (&c)[8][4], const uint4 (&sc)[2], int q) {
        const float one = 256.f;
        const unsigned z0[4] = {sc[0].x, sc[0].y, sc[0].z, sc[0].w}, z1[4] = {sc[1].x, sc[1].y, sc[1].z, sc[1].w};
        constexpr int N = K;
        float z[N][2];
#pragma unroll
        for (int i = 0; i < N; i++) {
            const int t = 2 * q + i;
            unsigned s0 = t < 2 ? z0[0] : t < 4 ? z0[1] : t < 6 ? z0[2] : z0[3], s1 = t < 2 ? z1[0] : t < 4 ? z1[1] : t < 6 ? z1[2] : z1[3];
            float a[4];
#pragma unroll
            for (int k = 0; k < 4; k++) a[k] = q == 0 ? c[i][k] : q == 1 ? c[2 + i][k] : q == 2 ? c[4 + i][k] : c[6 + i][k];
            s0 >>= 16 * (t & 1), s1 >>= 16 * (t & 1);
            z[i][0] = a[0] * e8(s0 & 255u, 0) + a[1] * e8(s1 & 255u, 0);
            z[i][1] = a[2] * e8((s0 >> 8) & 255u, 0) + a[3] * e8((s1 >> 8) & 255u, 0);
        }
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const float v = z[i >> 1][i & 1];
            s[i] += v * one;
        }
    }
    DI void run(int blk, int, u64* prof) const {
        struct Pool { unsigned list[NW][2][K * 32 + 16]; float sm[NW][128]; };
        static_assert(sizeof(Pool) <= POOL && DEPTH >= 1 && DEPTH <= 4);
        Pool& pool = *(Pool*)shared_pool<POOL>();
        const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, q = lane & 3, pa = 2 * q % K;
        if (warp >= NW) return;
        const int part = blk % parts, rg = blk / parts, k0 = (part * NW + warp) * K, R = min(p.nr, RL);
        const char* b = p.w + (u64)(rg * p.nb + k0) * CT;
        uint4 sc[2];
#pragma unroll
        for (int i = 0; i < 2; i++) sc[i] = k0 + pa + i < p.nb ? ldcs(b + (pa + i) * CT + g * 16) : make_uint4(0, 0, 0, 0);
        // the counts of all lists: lane j + K i has piece j of row i
        unsigned ca = 0u;
        const int ri = lane / K, pj = lane % K;
        if (ri < R && k0 + pj < p.nb) {
            const unsigned *c = ls.cnt + ri * ls.pieces + k0 + pj, tag = list_tag(ls, p.ctl, ri);
            const u64 t0 = gtimer();
            unsigned it = 0;
            while (((ca = ldv(c)) & ~63u) != tag) if ((++it & 4095u) == 0 && gtimer() - t0 > WAIT_NS) __trap();
            ca &= 63u;
        }
        __syncwarp();
        asm volatile("" ::: "memory");
        PMARK(prof, 6);
        unsigned en[K];
        auto words = [&](int row) {
#pragma unroll
            for (int j = 0; j < K; j++) en[j] = row < R && k0 + j < p.nb ? ldv(ls.ent + (row * ls.pieces + k0 + j) * 32 + lane) : 0u;
        };
        Ch x[DEPTH], xn[DEPTH];
        int n = 0, nn = 0;
        auto next = [&](int i) {
            nn = L::join(pool.list[warp][i & 1], __shfl_sync(0xffffffffu, ca, (i * K + lane) & 31), en, lane);
#pragma unroll
            for (int d = 0; d < DEPTH; d++) if (16 * d < nn) L::load(xn[d], b, pool.list[warp][i & 1] + 16 * d, g, q);
        };
        words(0);
        next(0);
        if (1 < R) words(1);
#pragma unroll 1
        for (int row = 0; row < R; row++) {
#pragma unroll
            for (int d = 0; d < DEPTH; d++) x[d] = xn[d];
            n = nn;
            if (row + 1 < R) next(row + 1);
            if (row + 2 < R) words(row + 2);
            const unsigned* to = pool.list[warp][row & 1];
            float c[8][4], s[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int t = 0; t < 8; t++) c[t][0] = c[t][1] = c[t][2] = c[t][3] = 0.f;
#pragma unroll 1
            for (int at = 0; at < n; at += 16 * DEPTH) {
#pragma unroll
                for (int d = 0; d < DEPTH; d++) {
                    if (at + 16 * d >= n) break;
                    Col<F8, K, NW>::sums(c, x[d].w, x[d].b0, x[d].b1);
                    if (at + 16 * (d + DEPTH) < n) L::load(x[d], b, to + at + 16 * (d + DEPTH), g, q);
                }
            }
            fin(s, c, sc, q);
#pragma unroll
            for (int k = 0; k < 4; k++) pool.sm[warp][crow(F8, g * 16 + 4 * q + k)] = s[k];
            __syncthreads();
            for (int h = warp; h < 4; h += NW) {
                const int at = h * 32 + lane;
                float t = 0.f;
#pragma unroll
                for (int k = 0; k < NW; k++) t += pool.sm[k][at];
                ((float*)p.y)[row * p.yr + part * RS + rg * 128 + at] = t;
            }
            __syncthreads();
        }
        if (rc) {
            __threadfence();
            __syncthreads();
            if (threadIdx.x == 0) atomicAdd(rc + rg, (unsigned)R);
        }
    }
};
