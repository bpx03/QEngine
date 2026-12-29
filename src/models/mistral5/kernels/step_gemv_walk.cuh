// The GDP projections of 4 to 8 rows as a walk [m5-prod-walk]. Piece of engine_cards.cuh, behind step_gemv_rows.cuh.
// TcR<FMT, CH, NW, EPI, IN_RMS, CH, 2, 1> (a tile of 16 weight rows a block of NW warps, the rows of the step as columns of the mma, inputs from Prep) on nblk blocks
// that stay: a block takes every nblk-th tile, and the chunks of its next tile are on their way while it ends the one before. So the launch is not rounds of blocks
// that each start with nothing asked for (384 tiles on 246 places: two rounds, the second 9 us for 8 us of bytes), and with 128 blocks every block has three tiles.
// The products, their order, the sums and the epilogue are TcR's: same bits. ([m5-pace] looped over tiles without the overlap and lost; its retry condition is this.)
template <int FMT, int CH, int NW, int EPI> struct TcRW {
    GemvP p; const unsigned* xp; const float *xs, *rout; const unsigned* wc; int wn, nblk;
    static constexpr int RU = 8;                      // rows a block works on
    using T1 = Tc<FMT, CH, NW, EPI, IN_RMS>;
    struct Ck { uint4 v[8]; uint4 sc; };
    DI void run(int blk, int unit, u64* prof) const {
        static_assert((FMT == I8 || FMT == F8) && NW >= 4 && (EPI == E_CONV || EPI == E_RAW));
        __shared__ float sm[NW][8][16];               // [warp][row][weight row]
        const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nt = (blockDim.x >> 5) / NW, wt = warp % NW;
        const int g = lane >> 2, q = lane & 3, nb = p.nb, b0 = wt * CH * 8;
        const int t0 = blk * nt + warp / NW, stp = nblk * nt, ntile = p.rows / 16;
        const bool mine = warp < nt * NW && t0 < ntile;
        const int J = mine ? ((ntile - 1 - t0) / stp + 1) * CH : 0;   // chunks of this warp, tile after tile
        auto load = [&](Ck& k, int j) {               // one chunk in flight: weights and scales
            const char* cp = p.w + (u64)(t0 + j / CH * stp) * tc_tile(FMT, nb) + (size_t)(wt * CH + j % CH) * (8 * tc_blk(FMT) + tc_sc(FMT));
            const int left = nb - b0 - j % CH * 8;
#pragma unroll
            for (int b = 0; b < 8; b++) {
                k.v[b] = make_uint4(0, 0, 0, 0);
                if (b < left) k.v[b] = ldcs(cp + b * tc_blk(FMT) + lane * 16);
            }
            k.sc = make_uint4(0, 0, 0, 0);
            if (left > 0) {
                const char* s = cp + min(left, 8) * tc_blk(FMT);
                if (FMT == I8) { const uint2 z = __ldcs((const uint2*)s + g); k.sc.x = z.x, k.sc.y = z.y; }
                else k.sc = ldcs(s + g * 16);
            }
        };
        Ck cur, nxt;
        if (mine) load(cur, 0);
        if (wc) wait_count(wc, p.ctl, wn);
        PMARK(prof, 6);
        if (!mine) return;
        if (J > 1) load(nxt, 1);
        const int row0 = unit * 8, nr = min(8, p.nr - row0), hn = wt * 2 + (lane >> 4), ho = row0 + hn;
        float r[4][4];                                // [pair of blocks][weight row g, g + 8][row 2 q, 2 q + 1]
#pragma unroll
        for (int i = 0; i < 4; i++) r[i][0] = r[i][1] = r[i][2] = r[i][3] = 0.f;
        float hh[4] = {0.f, 0.f, 0.f, 0.f}; float4 hcv = make_float4(0.f, 0.f, 0.f, 0.f); float* hist0 = nullptr; int hback = 0; bool hc = false;
#pragma unroll 1
        for (int j = 0; j < J; j++) {
            const int c = j % CH, tile = t0 + j / CH * stp;
            if (EPI == E_CONV && c == 0) {            // what the one row and value that the lane finishes needs from memory, asked for at the tile's start
                const int hm = tile * 16 + (lane & 15);
                hc = hn < nr && hm < p.nconv;
                if (hc) {
                    const Ctl& z = *p.ctl;
                    const unsigned ring = z.pos[ho];
                    hcv = p.cw[hm], hback = ho - (int)z.seg[ho];
                    hist0 = p.hist + (size_t)z.rst[p.g][ho] * p.ss + hm;
#pragma unroll
                    for (int k = 1; k < 4; k++) if (k > hback) hh[k] = hist0[((ring - k) & (HRING - 1)) * p.nconv];
                    hist0 += (ring & (HRING - 1)) * p.nconv;
                }
            }
            uint4 xc[8];
            float4 sx[2];
#pragma unroll
            for (int b = 0; b < 8; b++) xc[b] = ((const uint4*)xp)[(size_t)(unit * nb + min(b0 + c * 8 + b, nb - 1)) * 32 + lane];
            if (FMT == I8)
#pragma unroll
                for (int i = 0; i < 2; i++) sx[i] = ((const float4*)xs)[((unit * (nb / 8) + b0 / 8 + c) * 4 + q) * 2 + i];
#pragma unroll
            for (int pr = 0; pr < 4; pr++) {
                float acc[2][4], s0 = 0.f, s1 = 0.f;
#pragma unroll
                for (int i = 0; i < 2; i++) {
                    const int b = 2 * pr + i;
                    unsigned a[4], d[4];
                    const uint4 w = cur.v[b];
                    float ac2[4] = {0.f, 0.f, 0.f, 0.f};
                    acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f;
                    if (FMT == F8) pair8(w.x, a[0], a[1]), pair8(w.y, a[2], a[3]), pair8(w.z, d[0], d[1]), pair8(w.w, d[2], d[3]);
                    else pairi(w.x, a[0], a[1]), pairi(w.y, a[2], a[3]), pairi(w.z, d[0], d[1]), pairi(w.w, d[2], d[3]);
                    mma(acc[i], a, xc[b].x, xc[b].y);
                    mma(ac2, d, xc[b].z, xc[b].w);
#pragma unroll
                    for (int k = 0; k < 4; k++) acc[i][k] += ac2[k];
                }
                if (FMT == I8) {
                    s0 = pr == 0 ? sx[0].x : pr == 1 ? sx[0].y : pr == 2 ? sx[0].z : sx[0].w, s1 = pr == 0 ? sx[1].x : pr == 1 ? sx[1].y : pr == 2 ? sx[1].z : sx[1].w;
                    const unsigned sc = pr < 2 ? cur.sc.x : cur.sc.y;
#pragma unroll
                    for (int k = 0; k < 4; k++) {
                        const float z = (acc[0][k] + acc[1][k] - 1.5f * ((k & 1) ? s1 : s0)) * (k < 2 ? lo(sc) : hi(sc));
                        r[pr][k] += (z + 0.f) * 1.f;
                    }
                } else {
                    const unsigned sc = pr == 0 ? cur.sc.x : pr == 1 ? cur.sc.y : pr == 2 ? cur.sc.z : cur.sc.w;
#pragma unroll
                    for (int k = 0; k < 4; k++) {
                        acc[0][k] *= e8((sc >> (k < 2 ? 0 : 16)) & 255u, 0), acc[1][k] *= e8((sc >> (k < 2 ? 8 : 24)) & 255u, 0);
                        r[pr][k] += (acc[0][k] + acc[1][k]) * 1.f;
                    }
                }
            }
            if (j + 1 < J) {                          // the next chunk becomes the current one, the one behind it is asked for: also across the end of a tile
                cur = nxt;
                if (j + 2 < J) load(nxt, j + 2);
            }
            if (c + 1 < CH) continue;
            float fs[2];
#pragma unroll
            for (int k = 0; k < 2; k++) fs[k] = 256.f * (FMT != F8 && 2 * q + k < nr ? rout[row0 + 2 * q + k] : 1.f);
#pragma unroll
            for (int k = 0; k < 4; k++) sm[warp][2 * q + (k & 1)][g + 8 * (k >> 1)] = ((r[0][k] + r[1][k]) + (r[2][k] + r[3][k])) * fs[k & 1];
#pragma unroll
            for (int i = 0; i < 4; i++) r[i][0] = r[i][1] = r[i][2] = r[i][3] = 0.f;
            __syncthreads();
            const int first = warp - wt;              // the warps of this tile
#pragma unroll 1
            for (int i = wt * 32 + lane; i < 8 * 16; i += NW * 32) {
                const int n = i >> 4, jj = i & 15, m = tile * 16 + jj;
                if (n >= nr) break;
                const int o = row0 + n;
                float s = 0.f;
#pragma unroll
                for (int k = 0; k < NW; k++) s += sm[first + k][n][jj];
                if (EPI == E_RAW) ((float*)p.y)[o * p.yr + m] = s;
                if (EPI == E_CONV) {
                    float t = s;
                    if (hc) {
                        float hv[4];
#pragma unroll
                        for (int k = 1; k < 4; k++) {
                            hv[k] = hh[k];
                            if (k > hback) continue;
                            hv[k] = 0.f;
#pragma unroll
                            for (int w = 0; w < NW; w++) hv[k] += sm[first + w][n - k][jj];
                        }
                        t = (hcv.x * s + hcv.z * hv[2]) + (hcv.y * hv[1] + hcv.w * hv[3]);
                        *hist0 = s;
                    }
                    ((float*)p.y)[o * p.yr + m] = t / (1.f + expf(-t));
                }
            }
            __syncthreads();                          // the sums of the tile are read: the next tile may write its own
        }
    }
};
