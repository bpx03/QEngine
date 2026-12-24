// GEMVs of a step with several rows: the weights are read once for up to 8 rows. Piece of kernels.cuh.
// The one-row kernels (step_gemv*.cuh) keep the 8 blocks of 32 inputs of a chunk apart by giving each a column of the mma. Here a column is a
// row of the step and every block starts from zero accumulators, so a row goes through the same products, scales and sums, in the same order, as
// alone: its result is bitwise the same for every number of rows.

// the sum that wsum(v[lane]) gives for 32 values in memory, from 4 lanes (q = lane & 3)
DI float quad_sum32(const float* v, int q) {
    float a[8];
#pragma unroll
    for (int j = 0; j < 8; j++) a[j] = v[q + 4 * j];
#pragma unroll
    for (int o = 4; o; o >>= 1)
#pragma unroll
        for (int j = 0; j < o; j++) a[j] += a[j + o];
    a[0] += __shfl_xor_sync(0xffffffffu, a[0], 2);
    return a[0] + __shfl_xor_sync(0xffffffffu, a[0], 1);
}

HD constexpr int frag32(int c) { return (c & ~31) | (((c >> 1) & 3) << 3) | (((c >> 3) & 3) << 1) | (c & 1); }   // value c of a row -> its place when the 16 B of a lane lie together
// Inputs of a GEMV for all rows of the step, converted once per launch: the values Tc makes in its registers (norm, FP8 rounding, fp16), in the order of
// the tensor-core fragments: [group of 8 rows][block of 32 values][row][lane q] 16 B. INT8 also needs the sums of the inputs over two blocks:
// [group][chunk of 8 blocks][4 row pairs][2 rows][4 pairs of blocks]. rout: the part of the norm that the output takes.
// shared memory that the jobs of a launch have in common: the same memory for all that ask for the same number of bytes
template <int B> DI char* shared_pool() { __shared__ __align__(16) char p[B]; return p; }
constexpr int GDPW_POOL = 49152, GDPW_POOL16 = 24576;       // of the launches with GdpW: 32 rows, 16 rows
struct PrepP { GemvP g; unsigned* xp; float *xs, *rout; };
template <int FMT, int IN> struct Prep {
    PrepP p;
    static constexpr int RU = MAXR;                   // one set of blocks for all rows
    static int blocks(int rows, int nb, int T) { const int w = T / 32; return (rows * (nb / 8) + w - 1) / w; }
    DI void run(int blk, int, u64*) const {
        const GemvP& m = p.g;
        const int lane = threadIdx.x & 31, it = blk * (blockDim.x >> 5) + (threadIdx.x >> 5), g = lane >> 2, q = lane & 3, nc = m.nb / 8;
        const int c = it / m.nr, row = it % m.nr, n = row & 7, grp = row >> 3, kb = c * 8 + g, w0 = kb * 16 + q;
        if (c >= nc) return;
        const unsigned* xb = (const unsigned*)(m.x + row * m.xr);
        unsigned x[4];
#pragma unroll
        for (int k = 0; k < 4; k++) x[k] = xb[w0 + 4 * k];
        float rs = rms_scale(m, row, lane), ro = rs, ra = 0.f, rb = 0.f;
        if (IN == IN_LN) {
            const float a = wsum(m.ssp[row * SSS + 32 + lane]) * m.ssn, v = wsum(m.ssp[row * SSS + 64 + lane]) * m.ssn;
            ra = rs * a, rb = rsqrtf(rs * rs * (v - a * a) + 1e-6f);
        }
        if (FMT == I8) { const float z = Tc<I8, 1, 1, E_RAW, IN>::pow2(rs); ro = rs / z, rs = z; }
        if (FMT != BF) {
            float v[8], sx = 0.f;
#pragma unroll
            for (int k = 0; k < 4; k++) {
                v[2 * k] = lo(x[k]) * rs, v[2 * k + 1] = hi(x[k]) * rs;
                if (IN == IN_LN) {
                    const unsigned lw = ((const unsigned*)m.lnw)[w0 + 4 * k], lb = ((const unsigned*)m.lnb)[w0 + 4 * k];
                    v[2 * k] = fmaf((v[2 * k] - ra) * rb, lo(lw), lo(lb)), v[2 * k + 1] = fmaf((v[2 * k + 1] - ra) * rb, hi(lw), hi(lb));
                }
            }
            if (FMT == F8 && m.fq) {
                float z = 0.f;
#pragma unroll
                for (int k = 0; k < 8; k++) z = fmaxf(z, fabsf(v[k]));
                const float gr = fp8_grid(wmax(z, 4));
#pragma unroll
                for (int k = 0; k < 8; k++) v[k] = fpe(v[k], gr);
            }
#pragma unroll
            for (int k = 0; k < 4; k++) {
                const __half2 z = __floats2half2_rn(v[2 * k], v[2 * k + 1]);
                if (FMT == I8) { const float2 f = __half22float2(z); sx += f.x + f.y; }
                x[k] = *(const unsigned*)&z;
            }
            if (FMT == I8) {
                sx += __shfl_xor_sync(0xffffffffu, sx, 1);
                sx += __shfl_xor_sync(0xffffffffu, sx, 2);
                sx += __shfl_xor_sync(0xffffffffu, sx, 4);
                if ((lane & 7) == 0) p.xs[((grp * nc + c) * 4 + (n >> 1)) * 8 + (n & 1) * 4 + (g >> 1)] = sx;
            }
        }
        ((uint4*)p.xp)[(size_t)(grp * m.nb + kb) * 32 + n * 4 + q] = make_uint4(x[0], x[1], x[2], x[3]);
        if (c == 0 && lane == 0) p.rout[row] = ro;
    }
};

// Non-zero columns of a w2 for one row, as the w1 epilogue leaves them: per piece of 32 columns a list of words {value in fp16, place << 16} in column order and a count
// {tag, count}. place: offset of the column inside a warp's K pieces of the tile (step_gemv_col.cuh) in units of a column, the number of the piece from bit 12 on.
// A reader waits for the count of its step and layer, so the list is its own signal.
struct ListP { unsigned *ent, *cnt; int pieces; unsigned tag; };   // of a row or a user: [pieces][32], [pieces]; tag: layer
DI unsigned list_tag(const ListP& l, const Ctl* ctl, int row) { return (ctl->cnt[row] * 64u + l.tag) << 6; }
template <int FMT, int K> DI unsigned list_word(float v, int piece, int col) {
    const unsigned h = h16(v), j = piece % K, unit = ccol(FMT);   // a value that is zero only in fp16 keeps its place: -0
    return (h ? h : 0x8000u) | (j * (cpiece(FMT) / unit) + 128 / unit + col) << 16 | j << 28;
}

// Tc for rows 8 grp .. 8 grp + 7 of the p.nr rows of a step; lanes 4 n .. 4 n + 3 hold the inputs of the n-th of them. IN_HEAD, IN_RAW: converted here, else by a Prep in
// the same launch: the block has its first weights under way before it waits for that.
// The routed experts of a step, one entry for up to 8 users (UnionJ)
struct UnionL { int id[TOPK * MAXR], user[TOPK * MAXR][8], ord[TOPK * MAXR]; };   // expert (-1: no entry), row << 4 | slot (-1: none); all users by expert: user | expert << 16
// E_LIST: squared ReLU, rounded, as lists for a ColL of LK pieces per warp; a block holds the two tiles of a piece. PS: chunks per partial sum, as many as a warp of Tc has
enum { E_LIST = 3 };
// GR: groups of 8 rows that a block takes one after the other on the weights in its registers
template <int FMT, int CH, int NW, int EPI, int IN = IN_RMS, int PS = CH, int LK = 2, int GR = 1> struct TcR {
    GemvP p; const unsigned* xp; const float *xs, *rout; const unsigned* wc; int wn; ListP ls; unsigned* rc = nullptr;   // rc: a counter per 128 rows, one per tile and group
    static constexpr int NP = CH / PS;                // partial sums of a warp
    static constexpr int RU = 8 * GR;                 // rows a block works on
    static constexpr int KR = PS == 1 ? 1 : GR;       // groups whose sums stay in registers from chunk to chunk
    // partial sums of a block. NP > 1 (not E_LIST): one tile a block, so its NW warps' (one card's wo of several rows has 3 warps a tile: 6 sums a group, not 12: with 12 the launch of
    // 32 rows had 25,088 B of shared memory and an SM of sm_120, which keeps 1 KB a block for itself, held 3 of the 4 blocks promised)
    static constexpr int MW = EPI == E_LIST ? 2 * NW * NP : NP > 1 ? NW * NP : (NW == 12 ? 12 : NW == 4 ? 4 : 6) * NP;
    static_assert(EPI == E_LIST || NP == 1 || NW * NP <= 12);
    static constexpr int WV = FMT == BF ? 2 : 1;
    static constexpr bool SELF = IN == IN_HEAD || IN == IN_RAW, OUT = !SELF && FMT != F8;
    using T1 = Tc<FMT, CH, NW, EPI, IN>;
    struct Ck { uint4 v[8][WV]; uint4 sc; };
    DI void run(int blk, int unit, u64* prof) const {
        __shared__ float sm_[GR][MW][8][16];          // [group][warp][row][weight row]
        const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nt = (blockDim.x >> 5) / NW, tile = blk * nt + warp / NW, wt = warp % NW;
        const int g = lane >> 2, q = lane & 3, nb = p.nb;
        const bool mine = warp < nt * NW && tile * 16 < p.rows;
        const int b0 = wt * CH * 8;
        const char* wb = p.w + (u64)tile * tc_tile(FMT, nb) + (size_t)wt * CH * (8 * tc_blk(FMT) + tc_sc(FMT));
        auto load = [&](Ck& k, int c) {               // one chunk in flight: weights and scales
            const char* cp = wb + c * (8 * tc_blk(FMT) + tc_sc(FMT));
            const int left = nb - b0 - c * 8;
#pragma unroll
            for (int b = 0; b < 8; b++)
#pragma unroll
                for (int i = 0; i < WV; i++) {
                    k.v[b][i] = make_uint4(0, 0, 0, 0);
                    if (b < left) k.v[b][i] = ldcs(cp + b * tc_blk(FMT) + (lane * WV + i) * 16);
                }
            k.sc = make_uint4(0, 0, 0, 0);
            if (FMT != BF && left > 0) {
                const char* s = cp + min(left, 8) * tc_blk(FMT);
                if (FMT == I8) { const uint2 z = __ldcs((const uint2*)s + g); k.sc.x = z.x, k.sc.y = z.y; }
                else k.sc = ldcs(s + g * 16);
            }
        };
        Ck cur, nxt;
        if (mine) {
            load(cur, 0);
        }
        // E_CONV: what the one row and value that the lane finishes needs from memory. Three trips one after the other, behind the weights in the queue: at the end of the block they would cost it 2 us
        constexpr bool HEAD = EPI == E_CONV && GR == 1 && NW >= 4;
        const int hn = wt * 2 + (lane >> 4), hm = tile * 16 + (lane & 15), ho = unit * 8 + hn;
        const bool hc = HEAD && mine && hn < min(8, p.nr - unit * 8) && hm < p.nconv;
        float hh[4] = {0.f, 0.f, 0.f, 0.f}; float4 hcv = make_float4(0.f, 0.f, 0.f, 0.f); float* hist0 = nullptr; int hback = 0;
        if (hc) {
            const Ctl& z = *p.ctl;
            const unsigned ring = z.pos[ho];
            hcv = p.cw[hm], hback = ho - (int)z.seg[ho];
            hist0 = p.hist + (size_t)z.rst[p.g][ho] * p.ss + hm;
#pragma unroll
            for (int k = 1; k < 4; k++) if (k > hback) hh[k] = hist0[((ring - k) & (HRING - 1)) * p.nconv];
            hist0 += (ring & (HRING - 1)) * p.nconv;
        }
        if (wc) wait_count(wc, p.ctl, wn);
        PMARK(prof, 6);
        if (!mine) return;
        if (CH > 1) load(nxt, 1);                     // not before the wait: more bytes in flight only make the trips of the jobs beside longer
        float r_[KR][4][4];                           // [group][pair of blocks][weight row g, g + 8][row 2 q, 2 q + 1]
#pragma unroll
        for (int k = 0; k < KR; k++)
#pragma unroll
            for (int i = 0; i < 4; i++) r_[k][i][0] = r_[k][i][1] = r_[k][i][2] = r_[k][i][3] = 0.f;
#pragma unroll 1
        for (int c = 0; c < CH; c++) {
#pragma unroll
          for (int gi = 0; gi < GR; gi++) {
            const int grp = unit * GR + gi, row0 = grp * 8, nr = min(8, p.nr - row0), row = row0 + (g < nr ? g : 0);
            if (GR > 1 && nr <= 0) break;
            float (&r)[4][4] = r_[KR > 1 ? gi : 0];
            float (&sm)[MW][8][16] = sm_[gi];
            uint4 xc[8];
            float4 sx[2];
            if (!SELF) {
#pragma unroll
                for (int b = 0; b < 8; b++) xc[b] = ((const uint4*)xp)[(size_t)(grp * nb + min(b0 + c * 8 + b, nb - 1)) * 32 + lane];
                if (FMT == I8)
#pragma unroll
                    for (int i = 0; i < 2; i++) sx[i] = ((const float4*)xs)[((grp * (nb / 8) + b0 / 8 + c) * 4 + q) * 2 + i];
            }
#pragma unroll
            for (int pr = 0; pr < 4; pr++) {
                float f0 = 1.f, f1 = 1.f, acc[2][4], s0 = 0.f, s1 = 0.f, rs = 1.f, sh = 0.f;
                if (IN == IN_HEAD) {                  // a head per 64 values
                    const int h = ((b0 + c * 8) >> 1) + pr;
                    float a = 0.f;
                    rs = h * 2 < nb ? T1::head_scale(p, row, h) : 0.f, a = rs;
                    if (FMT == I8) rs = T1::pow2(rs), a = a / fmaxf(T1::pow2(a), 1e-30f);
                    f0 = __shfl_sync(0xffffffffu, a, 8 * q), f1 = __shfl_sync(0xffffffffu, a, 8 * q + 4);
                }
#pragma unroll
                for (int i = 0; i < 2; i++) {
                    const int b = 2 * pr + i, kb = b0 + c * 8 + b;
                    unsigned x[4];
                    if (SELF) {
                        const unsigned* xb = (const unsigned*)(p.x + row * p.xr);
                        float s = 0.f;
#pragma unroll
                        for (int k = 0; k < 4; k++) x[k] = kb < nb ? xb[kb * 16 + q + 4 * k] : 0u;
                        if (FMT != BF) {
                            float v[8];
#pragma unroll
                            for (int k = 0; k < 4; k++) v[2 * k] = lo(x[k]) * rs, v[2 * k + 1] = hi(x[k]) * rs;
                            if (FMT == F8 && p.fq) {
                                float z = 0.f;
#pragma unroll
                                for (int k = 0; k < 8; k++) z = fmaxf(z, fabsf(v[k]));
                                const float gr = fp8_grid(wmax(z, 4));
#pragma unroll
                                for (int k = 0; k < 8; k++) v[k] = fpe(v[k], gr);
                            }
#pragma unroll
                            for (int k = 0; k < 4; k++) {
                                const __half2 z = __floats2half2_rn(v[2 * k], v[2 * k + 1]);
                                if (FMT == I8) { const float2 f = __half22float2(z); s += f.x + f.y; }
                                x[k] = *(const unsigned*)&z;
                            }
                            if (FMT == I8) s += __shfl_xor_sync(0xffffffffu, s, 1), s += __shfl_xor_sync(0xffffffffu, s, 2);
                        }
                        sh += s;
                    } else x[0] = xc[b].x, x[1] = xc[b].y, x[2] = xc[b].z, x[3] = xc[b].w;
                    unsigned a[4], d[4];
                    const uint4 w = cur.v[b][0];
                    float ac2[4] = {0.f, 0.f, 0.f, 0.f};
                    acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f;
                    if (FMT == BF) {
                        const uint4 z = cur.v[b][WV - 1];
                        a[0] = w.x, a[1] = w.y, a[2] = w.z, a[3] = w.w, d[0] = z.x, d[1] = z.y, d[2] = z.z, d[3] = z.w;
                        mma_bf(acc[i], a, x[0], x[1]);
                        mma_bf(ac2, d, x[2], x[3]);
                    } else {
                        if (FMT == F8) pair8(w.x, a[0], a[1]), pair8(w.y, a[2], a[3]), pair8(w.z, d[0], d[1]), pair8(w.w, d[2], d[3]);
                        else pairi(w.x, a[0], a[1]), pairi(w.y, a[2], a[3]), pairi(w.z, d[0], d[1]), pairi(w.w, d[2], d[3]);
                        mma(acc[i], a, x[0], x[1]);
                        mma(ac2, d, x[2], x[3]);
                    }
#pragma unroll
                    for (int k = 0; k < 4; k++) acc[i][k] += ac2[k];
                }
                if (FMT == I8) {
                    if (SELF) s0 = __shfl_sync(0xffffffffu, sh, 8 * q), s1 = __shfl_sync(0xffffffffu, sh, 8 * q + 4);
                    else s0 = pr == 0 ? sx[0].x : pr == 1 ? sx[0].y : pr == 2 ? sx[0].z : sx[0].w, s1 = pr == 0 ? sx[1].x : pr == 1 ? sx[1].y : pr == 2 ? sx[1].z : sx[1].w;
                    const unsigned sc = pr < 2 ? cur.sc.x : cur.sc.y;
#pragma unroll
                    for (int k = 0; k < 4; k++) {
                        const float z = (acc[0][k] + acc[1][k] - 1.5f * ((k & 1) ? s1 : s0)) * (k < 2 ? lo(sc) : hi(sc));
                        r[pr][k] += (z + 0.f) * ((k & 1) ? f1 : f0);
                    }
                } else {
                    const unsigned sc = pr == 0 ? cur.sc.x : pr == 1 ? cur.sc.y : pr == 2 ? cur.sc.z : cur.sc.w;
#pragma unroll
                    for (int k = 0; k < 4; k++) {
                        if (FMT != BF) acc[0][k] *= e8((sc >> (k < 2 ? 0 : 16)) & 255u, 0), acc[1][k] *= e8((sc >> (k < 2 ? 8 : 24)) & 255u, 0);
                        r[pr][k] += (acc[0][k] + acc[1][k]) * ((k & 1) ? f1 : f0);
                    }
                }
            }
            if (NP > 1 && (c + 1) % PS == 0) {
#pragma unroll
                for (int k = 0; k < 4; k++) sm[warp * NP + c / PS][2 * q + (k & 1)][g + 8 * (k >> 1)] = ((r[0][k] + r[1][k]) + (r[2][k] + r[3][k])) * (FMT == BF ? 1.f : 256.f);   // (review: 256 is the INT8 / FP8 codes' scale; bf16 sums are whole. One card's wo of several rows is the first bf16 matrix with partial sums)
#pragma unroll
                for (int i = 0; i < 4; i++) r[i][0] = r[i][1] = r[i][2] = r[i][3] = 0.f;
            }
            if (NP == 1 && c + 1 == CH) {
                float fs[2];
#pragma unroll
                for (int j = 0; j < 2; j++) fs[j] = (FMT == BF ? 1.f : 256.f) * (OUT && 2 * q + j < nr ? rout[row0 + 2 * q + j] : 1.f);
#pragma unroll
                for (int k = 0; k < 4; k++) sm[warp][2 * q + (k & 1)][g + 8 * (k >> 1)] = ((r[0][k] + r[1][k]) + (r[2][k] + r[3][k])) * fs[k & 1];
                if (KR < GR)
#pragma unroll
                    for (int i = 0; i < 4; i++) r[i][0] = r[i][1] = r[i][2] = r[i][3] = 0.f;
            }
          }
            if (c + 1 < CH) {
                cur = nxt;
                if (c + 2 < CH) load(nxt, c + 2);
            }
        }
        __syncthreads();
#pragma unroll 1
        for (int gi = 0; gi < GR; gi++) {
        const int row0 = (unit * GR + gi) * 8, nr = min(8, p.nr - row0);
        if (GR > 1 && nr <= 0) break;
        const float (&sm)[MW][8][16] = sm_[gi];
        if constexpr (EPI == E_LIST) {
            const int piece = blk * nt / 2 + warp / (2 * NW);
#pragma unroll 1
            for (int n = warp % (2 * NW); n < nr; n += 2 * NW) {
                const int f = (warp / (2 * NW) * 2 + (lane >> 4)) * NW * NP, o = row0 + n;
                float s = 0.f;
#pragma unroll
                for (int k = 0; k < NW * NP; k++) s += sm[f + k][n][lane & 15];
                s = act2(s);
                if (p.fq) s = lo(f2b(r4(s))), s = fpe(s, fp8_grid(wmax(s)));
                else s = lo(f2b(s));
                const unsigned on = __ballot_sync(0xffffffffu, s != 0.f);
                if (s != 0.f) ls.ent[(o * ls.pieces + piece) * 32 + __popc(on & ((1u << lane) - 1u))] = list_word<F8, LK>(s, piece, lane);
                __threadfence();
                __syncwarp();
                if (lane == 0) *(volatile unsigned*)(ls.cnt + o * ls.pieces + piece) = list_tag(ls, p.ctl, o) | __popc(on);
            }
            continue;
        }
        const int first = warp - wt;                  // the warps of this tile
#pragma unroll 1
        for (int i = wt * 32 + lane; i < 8 * 16; i += NW * 32) {
            const int n = i >> 4, j = i & 15, m = tile * 16 + j;
            if (n >= nr) break;
            const int o = row0 + n;
            float s = 0.f;
#pragma unroll
            for (int k = 0; k < NW * NP; k++) s += sm[first * NP + k][n][j];   // NP > 1: one tile a block
            if (EPI == E_RAW) ((float*)p.y)[o * p.yr + m] = s;
            if (EPI == E_ACT) ((bf16*)p.y)[o * p.yr + m] = act_out(p, s, m, o);
            if (EPI == E_CONV) {
                float t = s;
                if (HEAD) {                           // the three tokens before: rows of this step (their raw sums again), else the ring
                    if (hc) {
                        float hv[4];
#pragma unroll
                        for (int k = 1; k < 4; k++) {
                            hv[k] = hh[k];
                            if (k > hback) continue;
                            hv[k] = 0.f;
#pragma unroll
                            for (int w = 0; w < NW; w++) hv[k] += sm[first + w][n - k][j];
                        }
                        t = (hcv.x * s + hcv.z * hv[2]) + (hcv.y * hv[1] + hcv.w * hv[3]);
                        *hist0 = s;
                    }
                } else if (m < p.nconv) {
                    const Ctl& z = *p.ctl;
                    float* hist = p.hist + (size_t)z.rst[p.g][o] * p.ss;
                    const unsigned ring = z.pos[o];
                    const int back = o - (int)z.seg[o];
                    const float4 cv = p.cw[m];
                    float hv[4];
#pragma unroll
                    for (int k = 1; k < 4; k++) {
                        if (k > back) { hv[k] = hist[((ring - k) & (HRING - 1)) * p.nconv + m]; continue; }
                        hv[k] = 0.f;
#pragma unroll
                        for (int w = 0; w < NW; w++) hv[k] += sm[first + w][n - k][j];
                    }
                    t = (cv.x * s + cv.z * hv[2]) + (cv.y * hv[1] + cv.w * hv[3]);
                    hist[(ring & (HRING - 1)) * p.nconv + m] = s;
                }
                ((float*)p.y)[o * p.yr + m] = t / (1.f + expf(-t));
            }
        }
        }
        if (rc) {
            __threadfence();
            __syncthreads();
            if (wt == 0 && lane == 0 && mine) atomicAdd(rc + tile / 8, 1u);
        }
    }
};

// w1 in FP8 with E_LIST for GR groups of 8 rows on one read of the weights, which are taken apart once for all groups; the sums of TcR<F8, CH, NW, E_LIST, IN_RMS, PS, LK>. A block of 2 NW warps holds
// the two tiles of a piece [m5-many-dense]
template <int CH, int NW, int GR, int LK, int PS, int POOL = GR * 2 * NW * (CH / PS) * 512> struct TcR2 {   // POOL: shared_pool
    GemvP p; const unsigned* xp; ListP ls;
    static constexpr int RU = 8 * GR, NP = CH / PS, MW = 2 * NW * NP;   // PS: chunks of a partial sum
    struct Ck { uint4 v[8], sc; };
    DI void run(int blk, int unit, u64*) const {
        static_assert(GR * MW * 512 <= POOL);
        float (&sm_)[GR][MW][8][16] = *(float (*)[GR][MW][8][16])shared_pool<POOL>();   // [group][partial sum][row][weight row]
        const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, tile = blk * 2 + warp / NW, wt = warp % NW, g = lane >> 2, q = lane & 3, nb = p.nb, b0 = wt * CH * 8;
        if (warp >= 2 * NW) return;
        const bool mine = tile * 16 < p.rows;
        const char* wb = p.w + (u64)tile * tc_tile(F8, nb) + (size_t)wt * CH * (8 * tc_blk(F8) + tc_sc(F8));
        auto load = [&](Ck& k, int c) {
            const char* cp = wb + c * (8 * tc_blk(F8) + tc_sc(F8));
#pragma unroll
            for (int b = 0; b < 8; b++) k.v[b] = ldcs(cp + b * tc_blk(F8) + lane * 16);
            k.sc = ldcs(cp + 8 * tc_blk(F8) + g * 16);
        };
        Ck cur, nxt;
        if (mine) {
            load(cur, 0), load(nxt, 1);
            float r[GR][4][4];
#pragma unroll
            for (int i = 0; i < GR * 16; i++) r[i >> 4][(i >> 2) & 3][i & 3] = 0.f;
#pragma unroll 1
            for (int c = 0; c < CH; c++) {
#pragma unroll
                for (int pr = 0; pr < 4; pr++) {
                    unsigned a[2][4], d[2][4];
#pragma unroll
                    for (int i = 0; i < 2; i++) { const uint4 w = cur.v[2 * pr + i]; pair8(w.x, a[i][0], a[i][1]), pair8(w.y, a[i][2], a[i][3]), pair8(w.z, d[i][0], d[i][1]), pair8(w.w, d[i][2], d[i][3]); }
                    const unsigned sc = pr == 0 ? cur.sc.x : pr == 1 ? cur.sc.y : pr == 2 ? cur.sc.z : cur.sc.w;
                    const float e[4] = {e8(sc & 255u, 0), e8((sc >> 16) & 255u, 0), e8((sc >> 8) & 255u, 0), e8(sc >> 24, 0)};   // of rows g and g + 8: the first block, the second
#pragma unroll
                    for (int gi = 0; gi < GR; gi++) {
                        const uint4* xc = (const uint4*)xp + (size_t)((unit * GR + gi) * nb + b0 + c * 8 + 2 * pr) * 32 + lane;
                        float acc[2][4];
#pragma unroll
                        for (int i = 0; i < 2; i++) {
                            const uint4 x = xc[i * 32];
                            float ac2[4] = {0.f, 0.f, 0.f, 0.f};
                            acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f;
                            mma(acc[i], a[i], x.x, x.y);
                            mma(ac2, d[i], x.z, x.w);
#pragma unroll
                            for (int k = 0; k < 4; k++) acc[i][k] = (acc[i][k] + ac2[k]) * e[2 * i + (k >> 1)];
                        }
#pragma unroll
                        for (int k = 0; k < 4; k++) r[gi][pr][k] += acc[0][k] + acc[1][k];
                    }
                }
                if ((c + 1) % PS == 0)
#pragma unroll
                    for (int gi = 0; gi < GR; gi++) {
#pragma unroll
                        for (int k = 0; k < 4; k++) sm_[gi][warp * NP + c / PS][2 * q + (k & 1)][g + 8 * (k >> 1)] = ((r[gi][0][k] + r[gi][1][k]) + (r[gi][2][k] + r[gi][3][k])) * 256.f;
#pragma unroll
                        for (int i = 0; i < 4; i++) r[gi][i][0] = r[gi][i][1] = r[gi][i][2] = r[gi][i][3] = 0.f;
                    }
                if (c + 1 < CH) {
                    cur = nxt;
                    if (c + 2 < CH) load(nxt, c + 2);
                }
            }
        }
        __syncthreads();
        const int piece = blk;
#pragma unroll 1
        for (int n = warp; n < min(8 * GR, p.nr - unit * 8 * GR); n += 2 * NW) {
            const int f = (lane >> 4) * NW * NP, o = unit * 8 * GR + n;
            float s = 0.f;
#pragma unroll
            for (int k = 0; k < NW * NP; k++) s += sm_[n >> 3][f + k][n & 7][lane & 15];
            s = act2(s);
            if (p.fq) s = lo(f2b(r4(s))), s = fpe(s, fp8_grid(wmax(s)));
            else s = lo(f2b(s));
            const unsigned on = __ballot_sync(0xffffffffu, s != 0.f);
            if (s != 0.f) ls.ent[(o * ls.pieces + piece) * 32 + __popc(on & ((1u << lane) - 1u))] = list_word<F8, LK>(s, piece, lane);
            __threadfence();
            __syncwarp();
            if (lane == 0) *(volatile unsigned*)(ls.cnt + o * ls.pieces + piece) = list_tag(ls, p.ctl, o) | __popc(on);
        }
    }
};

// The inputs of all rows into L1 at once, by one block: beside a job that fills the memory queue every trip to L2 takes microseconds, and without this each row of
// the jobs below would make its own. Returns a word that has to be used (keep_alive)
DI unsigned warm_rows(const bf16* x, int xr, int nr) {
    unsigned a = 0u;
    for (int i = threadIdx.x; i < nr * 192; i += 4 * blockDim.x) {
        unsigned v[4];
#pragma unroll
        for (int k = 0; k < 4; k++) { const int s = i + k * blockDim.x; v[k] = s < nr * 192 ? *(const unsigned*)(x + s / 192 * xr + s % 192 * 16) : 0u; }
        a |= v[0] | v[1] | v[2] | v[3];
    }
    return a;
}
// BfG for all rows: the weights stay in registers, the rows take turns
template <int G, int B, int UU> struct BfGR {
    GemvP p; unsigned* rc = nullptr;                  // rc: a counter per 128 rows, one per warp
    const unsigned* wc = nullptr; int wn = 0;         // waits for this counter itself, with its weights under way
    static constexpr int RU = 8, rpu = UU * 32 / G;
    DI void run(int blk, int unit, u64* prof) const {
        const int lane = threadIdx.x & 31, pos = lane & (G - 1), rg = lane / G, n0 = unit * RU, n1 = min(n0 + RU, p.nr);
        const int r0 = (blk * (blockDim.x >> 5) + (threadIdx.x >> 5)) * rpu + rg;
        constexpr int CR = 32 / G;
        constexpr bool WARM = B * G >= 96;            // not for the short inputs of latent up
        uint4 v[UU][B * 4], xr[B * 4];
#pragma unroll
        for (int u = 0; u < UU; u++)
#pragma unroll
            for (int k = 0; k < B * 4; k++) v[u][k] = r0 - rg < p.rows ? ldcs(p.w + (size_t)(r0 + u * CR) * p.nb * 64 + (pos * B * 4 + k) * 16) : make_uint4(0, 0, 0, 0);
        if (wc) wait_count(wc, p.ctl, wn);
        PMARK(prof, 6);
        const unsigned keep = WARM ? warm_rows(p.x + n0 * p.xr, p.xr, n1 - n0) : 0u;
        if (r0 - rg >= p.rows) return;
#pragma unroll 1
        for (int row = n0; row < n1; row++) {
            const uint4* xp = (const uint4*)(p.x + row * p.xr) + pos * B * 4;
#pragma unroll
            for (int k = 0; k < B * 4; k++) xr[k] = xp[k];
            const float rs = rms_scale(p, row, lane);
#pragma unroll
            for (int u = 0; u < UU; u++) {
                float a = 0.f;
#pragma unroll
                for (int b = 0; b < B; b++) {
                    float d = 0.f;
#pragma unroll
                    for (int k = 4 * b; k < 4 * b + 4; k++) {
                        const unsigned w[4] = {v[u][k].x, v[u][k].y, v[u][k].z, v[u][k].w}, x[4] = {xr[k].x, xr[k].y, xr[k].z, xr[k].w};
#pragma unroll
                        for (int j = 0; j < 4; j++) d = fmaf(lo(w[j]), lo(x[j]), d), d = fmaf(hi(w[j]), hi(x[j]), d);
                    }
                    a += d;
                }
                a = wsum(a, G) * rs;
                if (pos == 0 && r0 + u * CR < p.rows) ((float*)p.y)[row * p.yr + r0 + u * CR] = a;
            }
        }
        if (WARM && p.nr < 0) *(volatile unsigned*)p.y = keep;   // never
        if (rc) {
            __threadfence();
            __syncwarp();
            if (lane == 0) atomicAdd(rc + r0 / 128, 1u);
        }
    }
};
// The same for a whole matrix and many rows of the step: a block keeps the inputs of G rows in shared memory and walks over the weight rows, the next one's always under way
template <int G = 8, int POOL = GDPW_POOL> struct BfW {
    GemvP p; int nblk;
    static constexpr int RU = MAXR;
    DI void run(int blk, int, u64*) const {
        const int lane = threadIdx.x & 31, nw = blockDim.x >> 5, nu = (p.nr + G - 1) / G, un = blk % nu, n0 = un * G, n1 = min(n0 + G, p.nr), step = (nblk + nu - 1 - un) / nu * nw;
        int r = blk / nu * nw + (threadIdx.x >> 5);
        uint4 nx[12];
        auto load = [&](int i) {
#pragma unroll
            for (int k = 0; k < 12; k++) nx[k] = ldcs(p.w + (size_t)i * p.nb * 64 + (lane * 12 + k) * 16);
        };
        if (r < p.rows) load(r);
        static_assert(G % 4 == 0 && G * 6144 <= POOL);
        uint4 (&in)[G][12][32] = *(uint4 (*)[G][12][32])shared_pool<POOL>();   // the 32 words of a load side by side: else they hit the same banks
#pragma unroll 1
        for (int i = threadIdx.x; i < (n1 - n0) * 384; i += 4 * blockDim.x) {
            uint4 z[4];
#pragma unroll
            for (int k = 0; k < 4; k++) { const int s = i + k * blockDim.x; if (s < (n1 - n0) * 384) z[k] = ((const uint4*)(p.x + (n0 + s / 384) * p.xr))[s % 384]; }
#pragma unroll
            for (int k = 0; k < 4; k++) { const int s = i + k * blockDim.x; if (s < (n1 - n0) * 384) in[s / 384][s % 12][s % 384 / 12] = z[k]; }
        }
        __syncthreads();
        float rs[G];
#pragma unroll
        for (int n = 0; n < G; n++) rs[n] = n0 + n < n1 ? p.ssp[(n0 + n) * SSS + lane] : 0.f;
#pragma unroll
        for (int n = 0; n < G; n++) rs[n] = rsqrtf(wsum(rs[n]) * p.ssn + 1e-5f);   // rms_scale
#pragma unroll 1
        while (r < p.rows) {
            float w[96];
#pragma unroll
            for (int k = 0; k < 12; k++) w[8 * k] = lo(nx[k].x), w[8 * k + 1] = hi(nx[k].x), w[8 * k + 2] = lo(nx[k].y), w[8 * k + 3] = hi(nx[k].y), w[8 * k + 4] = lo(nx[k].z), w[8 * k + 5] = hi(nx[k].z), w[8 * k + 6] = lo(nx[k].w), w[8 * k + 7] = hi(nx[k].w);
            if (r + step < p.rows) load(r + step);
#pragma unroll 1
            for (int m = 0; m < G; m += 4) {              // four rows side by side: each is one long chain of sums
                float a[4], d[4];
#pragma unroll
                for (int b = 0; b < 3; b++) {             // sums in the order of BfG<32, 3, 1>
#pragma unroll
                    for (int k = 4 * b; k < 4 * b + 4; k++)
#pragma unroll
                        for (int n = 0; n < 4; n++) {
                            const uint4 x = in[m + n][k][lane];
                            const unsigned z[4] = {x.x, x.y, x.z, x.w};
                            if (k == 4 * b) d[n] = 0.f;
#pragma unroll
                            for (int j = 0; j < 4; j++) d[n] = fmaf(w[8 * k + 2 * j], lo(z[j]), d[n]), d[n] = fmaf(w[8 * k + 2 * j + 1], hi(z[j]), d[n]);
                        }
#pragma unroll
                    for (int n = 0; n < 4; n++) a[n] = b ? a[n] + d[n] : 0.f + d[n];
                }
#pragma unroll
                for (int n = 0; n < 4; n++) {
                    a[n] = wsum(a[n]) * rs[m + n];
                    if (lane == 0 && n0 + m + n < n1) ((float*)p.y)[(n0 + m + n) * p.yr + r] = a[n];
                }
            }
            r += step;
        }
    }
};
// BfRow for 8 rows: half a weight row in registers at a time
struct BfRowR {
    GemvP p;
    static constexpr int RU = 8, rpu = 1;
    DI void run(int blk, int grp, u64*) const {
        const int lane = threadIdx.x & 31, r = blk * (blockDim.x >> 5) + (threadIdx.x >> 5), nr = min(8, p.nr - grp * 8);
        if (r >= p.rows) return;
        const char* a0 = p.w + (size_t)r * H * 2 + lane * 192;
        float s[8];
#pragma unroll
        for (int n = 0; n < 8; n++) s[n] = 0.f;
#pragma unroll 1
        for (int h = 0; h < 2; h++) {
            uint4 a[6];
#pragma unroll
            for (int k = 0; k < 6; k++) a[k] = ldcs(a0 + (6 * h + k) * 16);
#pragma unroll
            for (int n = 0; n < 8; n++) {
                if (n >= nr) break;
                const char* x0 = (const char*)(p.x + (grp * 8 + n) * p.xr) + lane * 192;
                uint4 b[6];
#pragma unroll
                for (int k = 0; k < 6; k++) b[k] = *(const uint4*)(x0 + (6 * h + k) * 16);
#pragma unroll
                for (int k = 0; k < 6; k++)
                    s[n] += ((lo(a[k].x) * lo(b[k].x) + hi(a[k].x) * hi(b[k].x)) + (lo(a[k].y) * lo(b[k].y) + hi(a[k].y) * hi(b[k].y))) + ((lo(a[k].z) * lo(b[k].z) + hi(a[k].z) * hi(b[k].z)) + (lo(a[k].w) * lo(b[k].w) + hi(a[k].w) * hi(b[k].w)));
            }
        }
#pragma unroll
        for (int n = 0; n < 8; n++) {
            if (n >= nr) break;
            const int row = grp * 8 + n;
            const float v = wsum(s[n]) * rms_scale(p, row, lane);
            if (lane == 0) ((float*)p.y)[row * p.yr + r] = v;
        }
    }
};
// Screen for 8 rows, over the same 4-bit tiles. A warp takes 16 weight rows; lane 4 g + q reads 32 codes of rows g and g + 8, its four codes of mma i are 4 i .. 4 i + 3,
// and the inputs are taken in the same order. Codes become bf16 1 + (q + 0.5) / 16, exact; 1.5 * sum(x) of a group of 128 is taken back.
// The bound needs more room than Screen's: an mma cuts its sums off instead of rounding them. 8 mma of 16 products a group: 8 * 17 * 2^-23 * 2 |x|_1, over all groups
// 1.8e-3 * largest scale * |x|; MMA_ERR is about twice that (the row's own rounding error is about 1 * scale * |x|).
template <int GR = 1> struct ScreenR {                     // GR: groups of 8 rows on one read of the tiles
    GemvP p; float* ub;
    static constexpr int RU = 8 * GR, GC3 = 3;             // GC3: groups of 128 columns in flight
    static constexpr float MMA_ERR = 4e-3f;
    struct Buf { uint4 v[GC3][2]; unsigned s[GC3][2]; };
    DI void run(int blk, int unit, u64*) const {
        __shared__ float sx[RU][24], nx[RU];
        const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, q = lane & 3, wi = blk * (blockDim.x >> 5) + warp, nt = (p.rows + 15) / 16;
        const int row0 = unit * RU, nr = min(RU, p.nr - row0);
        auto load = [&](Buf& f, int t, int c) {
#pragma unroll
            for (int i = 0; i < 2; i++) {
                const int r = t * 16 + g + 8 * i, u = r & 3;
                const char* tp = p.w + (u64)(r >> 2) * HT4;
#pragma unroll
                for (int k = 0; k < GC3; k++) {
                    const int j = c * GC3 + k;
                    f.v[k][i] = make_uint4(0, 0, 0, 0), f.s[k][i] = 0u;
                    if (r < p.rows) f.v[k][i] = ldcs(tp + u * (H / 2) + j * 64 + q * 16), f.s[k][i] = __ldcs((const unsigned*)(tp + 2 * H + j * 8) + (u >> 1));
                }
            }
        };
        int t = wi;
        Buf cur, nxt;
        load(cur, t, 0);
#pragma unroll 1
        for (int n = warp; n < nr; n += blockDim.x >> 5) {   // sums and norms of the inputs
            float s = 0.f, d = 0.f;
            if (lane < 24)
#pragma unroll
                for (int k = 0; k < 16; k++) {
                    const uint4 z = ((const uint4*)(p.x + (row0 + n) * p.xr))[lane * 16 + k];
                    s += ((lo(z.x) + hi(z.x)) + (lo(z.y) + hi(z.y))) + ((lo(z.z) + hi(z.z)) + (lo(z.w) + hi(z.w)));
                    d += ((lo(z.x) * lo(z.x) + hi(z.x) * hi(z.x)) + (lo(z.y) * lo(z.y) + hi(z.y) * hi(z.y))) + ((lo(z.z) * lo(z.z) + hi(z.z) * hi(z.z)) + (lo(z.w) * lo(z.w) + hi(z.w) * hi(z.w)));
                }
            if (lane < 24) sx[n][lane] = s;
            d = sqrtf(wsum(d));
            if (lane == 0) nx[n] = d;
        }
        __syncthreads();
        float best[GR][2]; int bi[GR][2];
#pragma unroll
        for (int k = 0; k < GR; k++) best[k][0] = best[k][1] = -1e30f, bi[k][0] = bi[k][1] = 0;
        while (t < nt) {
            const int nxt_t = t + p.ust;
            float r[GR][4], m[2] = {0.f, 0.f};
#pragma unroll
            for (int k = 0; k < GR; k++) r[k][0] = r[k][1] = r[k][2] = r[k][3] = 0.f;
#pragma unroll 1
            for (int c = 0; c < 24 / GC3; c++) {
                if (c + 1 < 24 / GC3) load(nxt, t, c + 1);
                else if (nxt_t < nt) load(nxt, nxt_t, 0);
#pragma unroll
                for (int k = 0; k < GC3; k++) {
                    const int j = c * GC3 + k;
                    const uint4 w0 = cur.v[k][0], w1 = cur.v[k][1];
                    const float c0 = (g & 1) ? hi(cur.s[k][0]) : lo(cur.s[k][0]), c1 = (g & 1) ? hi(cur.s[k][1]) : lo(cur.s[k][1]);
                    unsigned f[4][2][4];
#pragma unroll
                    for (int h = 0; h < 4; h++) {
                        const unsigned u0 = h == 0 ? w0.x : h == 1 ? w0.y : h == 2 ? w0.z : w0.w, u1 = h == 0 ? w1.x : h == 1 ? w1.y : h == 2 ? w1.z : w1.w;
                        auto pr = [](unsigned w, int s) {   // codes at bits s, s + 4
                            return ((s == 0 ? w << 3 : w >> (s - 3)) & 0x78u) | ((s < 16 ? w << (15 - s) : w >> (s - 15)) & 0x780000u) | 0x3f843f84u;
                        };
                        f[h][0][0] = pr(u0, 0), f[h][0][1] = pr(u1, 0), f[h][0][2] = pr(u0, 8), f[h][0][3] = pr(u1, 8), f[h][1][0] = pr(u0, 16), f[h][1][1] = pr(u1, 16), f[h][1][2] = pr(u0, 24), f[h][1][3] = pr(u1, 24);
                    }
#pragma unroll
                    for (int gi = 0; gi < GR; gi++) {
                        const int n = gi * 8 + g;
                        const uint4* xb = (const uint4*)(p.x + (row0 + (n < nr ? n : 0)) * p.xr) + j * 16 + q * 4;
                        float a[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
                        for (int h = 0; h < 4; h++) {
                            const uint4 z = xb[h];
                            mma_bf(a, f[h][0], z.x, z.y);
                            mma_bf(a, f[h][1], z.z, z.w);
                        }
                        const float s0 = -1.5f * sx[gi * 8 + 2 * q][j], s1 = -1.5f * sx[gi * 8 + 2 * q + 1][j];
                        r[gi][0] += (a[0] + s0) * c0, r[gi][1] += (a[1] + s1) * c0, r[gi][2] += (a[2] + s0) * c1, r[gi][3] += (a[3] + s1) * c1;
                    }
                    m[0] = fmaxf(m[0], c0), m[1] = fmaxf(m[1], c1);
                }
                cur = nxt;
            }
#pragma unroll
            for (int i = 0; i < 2; i++) {
                const int y = t * 16 + g + 8 * i;
                if (y >= p.rows) continue;
                const float e = ((const float*)(p.w + (u64)(y >> 2) * HT4 + 2 * H + 192))[y & 3] + MMA_ERR * m[i];
#pragma unroll
                for (int gi = 0; gi < GR; gi++)
#pragma unroll
                    for (int j = 0; j < 2; j++) {
                        const int n = gi * 8 + 2 * q + j;
                        if (n >= nr) continue;
                        const float v = r[gi][2 * i + j] + e * nx[n];
                        ub[(size_t)(row0 + n) * HROWS + y] = v;
                        if (v > best[gi][j]) best[gi][j] = v, bi[gi][j] = y;
                    }
            }
            t = nxt_t;
        }
#pragma unroll
        for (int gi = 0; gi < GR; gi++)
#pragma unroll
        for (int j = 0; j < 2; j++) {
#pragma unroll
            for (int o = 16; o > 2; o >>= 1) {
                const float z = __shfl_xor_sync(0xffffffffu, best[gi][j], o); const int i = __shfl_xor_sync(0xffffffffu, bi[gi][j], o);
                if (z > best[gi][j] || (z == best[gi][j] && i < bi[gi][j])) best[gi][j] = z, bi[gi][j] = i;
            }
            if (g == 0 && gi * 8 + 2 * q + j < nr) ((float2*)p.y)[(row0 + gi * 8 + 2 * q + j) * p.yr + wi] = make_float2(best[gi][j], __int_as_float(bi[gi][j]));
        }
    }
};
// Routed w1 for the users of a step: every warp walks over the tiles of 16 rows of the step's list, each `warps`-th one, the next weights always under way. One
// read per expert; a column of the mma is a user, so a lane ends up with two users' values of rows g and g + 8 and no sum crosses lanes.
// CHUNK_SUMS: the order of Tc<F4, 1, 3>, a warp per chunk; false: of Tc<F4, 3, 1>
// It walks in pieces of two tiles and leaves lists (ListP of a user: [row * TOPK + slot]) for a ColL of LK pieces per warp
// AHEAD: chunks on their way beside the one in work
// CTR: a warp takes the next piece from a counter (p.y, zero at the start of the step) and not every `warps`-th one: blocks that start late or wait take less, and no last round is half empty [m5-many-counter]
template <bool CHUNK_SUMS, int LK, int AHEAD = 1, bool CTR = false> struct ExS {
    GemvP p; const UnionL* un; ListP ls; int nblk;
    static constexpr int RU = MAXR;
    struct Ck { uint2 v[8]; uint4 sc; };
    DI void run(int blk, int, u64*) const {
        const int lane = threadIdx.x & 31, g = lane >> 2, q = lane & 3, per = p.rpe / 16, warps = nblk * (blockDim.x >> 5), N = p.nr * TOPK * per;
#ifdef M5_XTAB_ON
        if (p.wc) {                                       // the exchange: the union job found a half in no slot: the host sends copies and the entries' places, then the ready word (as Tc<F4>)
            const unsigned w = ldv(p.wc);
            if (w) {
                const u64 t0 = gtimer();
                for (unsigned it = 0; ldv(p.wc + 1) != w;) if ((++it & 4095u) == 0 && gtimer() - t0 > WAIT_NS) __trap();
            }
        }
#endif
        auto load = [&](Ck& k, const char* t, int c) {
            const char* cp = t + c * (8 * tc_blk(F4) + tc_sc(F4));
#pragma unroll
            for (int b = 0; b < 8; b++) k.v[b] = __ldcs((const uint2*)(cp + b * 256) + lane);
            k.sc = ldcs(cp + 8 * tc_blk(F4) + g * 16);
        };
        auto at = [&](int i) -> const char* {         // tile i of the list, or 0 behind its end
            if (i >= N) return nullptr;
#ifdef M5_XTAB_ON
            const int id = p.wc ? (int)ldv((const unsigned*)un->id + i / per) : un->id[i / per];   // behind the wait and past L1: the host may have written the place
#else
            const int id = un->id[i / per];
#endif
            return id < 0 ? nullptr : w1_from(p, id) + (u64)(i % per) * tc_tile(F4, 24);
        };
        auto claim = [&](int n) { return lane == 0 ? (int)atomicAdd((unsigned*)p.y, (unsigned)n) : 0; };   // on its way until a shuffle asks for it
        int i = (blk * (blockDim.x >> 5) + (threadIdx.x >> 5)) * 2, nc = 0;
        bool two = true;                              // the first claim is for two pieces
        if constexpr (CTR) nc = claim(2), i = __shfl_sync(0xffffffffu, nc, 0) * 2;
        const char* w = at(i);
        if (!w) return;
        Ck cur, nx[AHEAD];
        load(cur, w, 0);
        if (AHEAD > 1) load(nx[0], w, 1);
        float tile0[4];
#pragma unroll 1
        while (w) {
            int ni = (i & 1) ? i - 1 + 2 * warps : i + 1;
            if constexpr (CTR) if (i & 1) {               // a piece ahead: the answer has the time of six chunks
                ni = two ? i + 1 : __shfl_sync(0xffffffffu, nc, 0) * 2;
                two = false, nc = claim(1);
            }
            const char* wn = at(ni);
            const int u = i / per, in = un->user[u][g], o0 = un->user[u][2 * q], o1 = un->user[u][2 * q + 1];
            const uint4* xb = (const uint4*)(p.x + (max(in, 0) >> 4) * p.xr) + q;
            float r[4][4];
#pragma unroll
            for (int a = 0; a < 4; a++) r[a][0] = r[a][1] = r[a][2] = r[a][3] = 0.f;
            float s[4] = {0.f, 0.f, 0.f, 0.f};
            unsigned to = 0u;                         // how far behind its place the tile goes besides (moe_keep.cuh)
            if constexpr (KEEP) to = w1_to(p, un->id[i / per]);
#pragma unroll 1
            for (int c = 0; c < 3; c++) {
                const int c2 = c + AHEAD;                 // a tile has three chunks
                if (c2 < 3) load(nx[AHEAD - 1], w, c2);
                else if (wn) load(nx[AHEAD - 1], wn, c2 - 3);
                if constexpr (KEEP) if (to) {             // in front of the products: behind them the weights would stay in registers for it
                    char* cp = (char*)w + to + c * (8 * tc_blk(F4) + tc_sc(F4));
#pragma unroll
                    for (int b = 0; b < 8; b++) ((uint2*)(cp + b * 256))[lane] = cur.v[b];
                    if (q == 0) *(uint4*)(cp + 8 * tc_blk(F4) + g * 16) = cur.sc;
                }
#pragma unroll
                for (int pr = 0; pr < 4; pr++) {
                    float acc[2][4];
#pragma unroll
                    for (int b = 0; b < 2; b++) {
                        const int kb = 2 * pr + b;
                        uint4 x = make_uint4(0, 0, 0, 0);
                        if (in >= 0) x = xb[(c * 8 + kb) * 4];
                        unsigned a[4], d[4];
                        float ac2[4] = {0.f, 0.f, 0.f, 0.f};
                        acc[b][0] = acc[b][1] = acc[b][2] = acc[b][3] = 0.f;
                        tile4(cur.v[kb].x, cur.v[kb].y, a, d);
                        mma(acc[b], a, x.x, x.y);
                        mma(ac2, d, x.z, x.w);
#pragma unroll
                        for (int k = 0; k < 4; k++) acc[b][k] += ac2[k];
                    }
                    const unsigned sc = pr == 0 ? cur.sc.x : pr == 1 ? cur.sc.y : pr == 2 ? cur.sc.z : cur.sc.w;
#pragma unroll
                    for (int k = 0; k < 4; k++) r[pr][k] += acc[0][k] * e8((sc >> (k < 2 ? 0 : 16)) & 255u, 0) + acc[1][k] * e8((sc >> (k < 2 ? 8 : 24)) & 255u, 0);
                }
                if (CHUNK_SUMS) {
#pragma unroll
                    for (int k = 0; k < 4; k++) s[k] += ((r[0][k] + r[1][k]) + (r[2][k] + r[3][k])) * 16384.f;
#pragma unroll
                    for (int a = 0; a < 4; a++) r[a][0] = r[a][1] = r[a][2] = r[a][3] = 0.f;
                }
                cur = nx[0];
                if (AHEAD > 1) nx[0] = nx[AHEAD - 1];
            }
            if (!CHUNK_SUMS)
#pragma unroll
                for (int k = 0; k < 4; k++) s[k] = ((r[0][k] + r[1][k]) + (r[2][k] + r[3][k])) * 16384.f;
            if (i & 1) {                              // the piece is complete: a list per user, 8 lanes with 4 rows each
                const int piece = i % per >> 1;
#pragma unroll
                for (int j = 0; j < 2; j++) {
                    const int o = j ? o1 : o0;
                    const float e = o < 0 ? 0.f : p.ew[(o >> 4) * ISS + (o & 15)];
                    const float a[4] = {tile0[j], tile0[2 + j], s[j], s[2 + j]};
                    float v[4];
                    unsigned on = 0u;
#pragma unroll
                    for (int k = 0; k < 4; k++) { v[k] = lo(f2b(act2(a[k]) * e)); if constexpr (!GRID14) on |= (unsigned)(v[k] != 0.f) << (8 * k + g); }
                    if constexpr (GRID14) {               // w2's inputs on the fine grid of their block of 32 (step_gemv.cuh): a lane's four, then the block's largest. (The other builds keep their one loop)
                        float m = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
#pragma unroll
                        for (int k = 4; k < 32; k <<= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, k));
                        const float g14 = grid14(m);
#pragma unroll
                        for (int k = 0; k < 4; k++) v[k] = on14(v[k], g14), on |= (unsigned)(v[k] != 0.f) << (8 * k + g);
                    }
#pragma unroll
                    for (int k = 4; k < 32; k <<= 1) on |= __shfl_xor_sync(0xffffffffu, on, k);
                    if (o < 0) continue;
                    const int l = ((o >> 4) * TOPK + (o & 15)) * ls.pieces + piece;
#pragma unroll
                    for (int k = 0; k < 4; k++) if (v[k] != 0.f) ls.ent[l * 32 + __popc(on & ((1u << (8 * k + g)) - 1u))] = list_word<F4, LK>(v[k], piece, 8 * k + g);
                    if (g == 0) tile0[j] = __uint_as_float(__popc(on));
                }
                __threadfence();
                __syncwarp();
                if (g == 0)
#pragma unroll
                    for (int j = 0; j < 2; j++) {
                        const int o = j ? o1 : o0;
                        if (o >= 0) *(volatile unsigned*)(ls.cnt + ((o >> 4) * TOPK + (o & 15)) * ls.pieces + piece) = list_tag(ls, p.ctl, o >> 4) | __float_as_uint(tile0[j]);
                    }
            } else
#pragma unroll
                for (int k = 0; k < 4; k++) tile0[k] = s[k];
            i = ni, w = wn;
        }
    }
};
// Col over the lists of the w1 epilogues: the same products in the same mma, without the work on the inputs that every group of rows would repeat. Shared and dense w2:
// the rows of the step that read the same weights next to each other; routed (un): the users in the order of their experts. A unit: 128 weight rows of one part (all
// pieces if routed) for one row of the step, NW warps; UN units in a block.
template <int FMT, int K, int NW, int UN = 1, int POOL = UN * NW * (K * 32 + 16 + 128) * 4> struct ColL {
    GemvP p; ListP ls; const UnionL* un; int parts; unsigned* rc = nullptr;   // rc: a counter per 128 rows, one per unit (ArR)
    static constexpr int RU = MAXR, CT = cpiece(FMT), CB = ccol(FMT);
    static int parts_of(int nb) { return ((nb + K - 1) / K + NW - 1) / NW; }
    static int blocks(int rows, int R, int parts) { return (rows / 128 * R * (parts ? parts : TOPK) + UN - 1) / UN; }
    struct Chunk { uint4 w[4]; unsigned b0, b1; };
    DI static void load(Chunk& f, const char* b, const unsigned* at, int g, int q) {   // 16 columns of a list
        unsigned e[4];
#pragma unroll
        for (int i = 0; i < 4; i++) e[i] = at[2 * q + (i & 1) + 8 * (i >> 1)];
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const char* a = b + (e[i] >> 16 & 0xfffu) * CB + g * (CB / 8);
            if (FMT == F8) f.w[i] = *(const uint4*)a;
            else { const uint2 z = *(const uint2*)a; f.w[i].x = z.x, f.w[i].y = z.y; }
            if ((int)(e[i] >> 28) != g % K) e[i] = 0u;
        }
        f.b0 = (e[0] & 0xffffu) | e[1] << 16, f.b1 = (e[2] & 0xffffu) | e[3] << 16;
    }
    DI static int join(unsigned* to, unsigned c_, const unsigned (&e)[K], int lane) {   // the pieces' lists as one without gaps; its length
        int n = 0;
#pragma unroll
        for (int j = 0; j < K; j++) {
            const int c = (int)__shfl_sync(0xffffffffu, c_, j);
            if (lane < c) to[n + lane] = e[j];
            n += c;
        }
        if (lane < (-n & 15)) to[n + lane] = 0u;
        __syncwarp();
        asm volatile("" ::: "memory");
        return n;
    }
    DI static void piece(float (&s)[4], const char* b, const unsigned* to, int n, const uint4 (&sc)[2], int g, int q, const Chunk& first) {   // n columns of K pieces into the rows of a lane
        float c[8][4];
#pragma unroll
        for (int t = 0; t < 8; t++) c[t][0] = c[t][1] = c[t][2] = c[t][3] = 0.f;
        Chunk x[2];
        x[0] = first;
#pragma unroll 1
        for (int at = 0; at < n; at += 32) {
#pragma unroll
            for (int h = 0; h < 2; h++) {
                if (at + 16 * h >= n) break;
                if (at + 16 * h + 16 < n) load(x[1 - h], b, to + at + 16 * h + 16, g, q);
                Col<FMT, K, NW>::sums(c, x[h].w, x[h].b0, x[h].b1);
            }
        }
        const float one = FMT == F8 ? 256.f : 16384.f;
        if (K == 8) {
            float a[4];
            Col<FMT, K, NW>::finish(a, c, sc, q);
#pragma unroll
            for (int i = 0; i < 4; i++) s[i] += a[i];
        } else {
            const unsigned z0[4] = {sc[0].x, sc[0].y, sc[0].z, sc[0].w}, z1[4] = {sc[1].x, sc[1].y, sc[1].z, sc[1].w};
            constexpr int N = K;              // halves t a lane scales, rows g and g + 8: 2 q, 2 q + 1; 4 pieces: also those of its neighbour, which has the other two pieces
            float z[N][2];
#pragma unroll
            for (int i = 0; i < N; i++) {
                const int t = (K == 2 ? 2 * q : 4 * (q >> 1)) + i;
                unsigned s0 = t < 2 ? z0[0] : t < 4 ? z0[1] : t < 6 ? z0[2] : z0[3], s1 = t < 2 ? z1[0] : t < 4 ? z1[1] : t < 6 ? z1[2] : z1[3];
                float a[4];
#pragma unroll
                for (int k = 0; k < 4; k++) a[k] = K == 2 ? (q == 0 ? c[i][k] : q == 1 ? c[2 + i][k] : q == 2 ? c[4 + i][k] : c[6 + i][k]) : (q < 2 ? c[i][k] : c[4 + i][k]);
                s0 >>= 16 * (t & 1), s1 >>= 16 * (t & 1);
                z[i][0] = a[0] * e8(s0 & 255u, 0) + a[1] * e8(s1 & 255u, 0);
                z[i][1] = a[2] * e8((s0 >> 8) & 255u, 0) + a[3] * e8((s1 >> 8) & 255u, 0);
            }
#pragma unroll
            for (int i = 0; i < 4; i++) {
                float v = z[i >> 1][i & 1];
                if (K == 4) {
                    const float a = z[N - 2 + (i >> 1)][i & 1];
                    v = ((q & 1) ? a : v) + __shfl_xor_sync(0xffffffffu, (q & 1) ? v : a, 1);
                }
                s[i] += v * one;
            }
        }
    }
    DI void run(int blk, int, u64*) const {
        struct Pool { unsigned list[UN * NW][K * 32 + 16]; float sm[UN * NW][128]; };
        static_assert(sizeof(Pool) <= POOL);
        Pool& pool = *(Pool*)shared_pool<POOL>();
        const int wb = threadIdx.x >> 5, lane = threadIdx.x & 31, unit = blk * UN + wb / NW, warp = wb % NW, f0 = wb - warp, ng = p.rows / 128, g = lane >> 2, q = lane & 3, pa = 2 * q % K;
        if (wb >= UN * NW || unit >= ng * p.nr * (un ? TOPK : parts)) return;
        int rg, part, row, l0;
        bool sk = false;                                  // XTAB: a lane use (moe_tab.cuh XL_ORD): the processor stores this expert's part of the row: no products, no store
        const char* w = p.w;
        if (un) {
            const int z = un->ord[unit / ng];
            rg = unit % ng, part = z & 15, row = (z >> 4) & (XTAB ? 0x7ff : 0xfff), l0 = (row * TOPK + part) * ls.pieces, w += (u64)(XTAB ? (int)((unsigned)z >> 16) : z >> 16) * p.estride;   // (XTAB: a place, up to 65,534)
#ifdef M5_XTAB_ON
            sk = (z & XL_ORD) != 0;
#endif
        } else row = unit % p.nr, part = unit / p.nr % parts, rg = unit / p.nr / parts, l0 = row * ls.pieces;
        const unsigned tag = list_tag(ls, p.ctl, row);
        float s[4] = {0.f, 0.f, 0.f, 0.f};
        unsigned* to = pool.list[wb];
        const int nu = (p.nb + K - 1) / K, u0 = un ? 0 : part * NW, u1 = sk ? u0 : un ? nu : min(nu, u0 + NW);
#pragma unroll 1
        for (int u = u0 + warp; u < u1; u += NW) {
            const int k0 = u * K;
            const char* b = w + (u64)(rg * p.nb + k0) * CT;
            uint4 sc[2];                              // of the pieces pa, pa + 1; fewer than 8 pieces: the columns of the mma repeat them and the lanes share the scales
#pragma unroll
            for (int i = 0; i < 2; i++) sc[i] = k0 + pa + i < p.nb ? ldcs(b + (pa + i) * CT + g * 16) : make_uint4(0, 0, 0, 0);
            unsigned c_ = 0u, e[K];                   // a list may be read only after its count has been seen, unless it comes from a launch before: then in the same trip
            auto words = [&] {
#pragma unroll
                for (int j = 0; j < K; j++) e[j] = k0 + j < p.nb ? ldv(ls.ent + (l0 + k0 + j) * 32 + lane) : 0u;
            };
            if (un) words();
            if (lane < K && k0 + lane < p.nb) {
                const unsigned* c = ls.cnt + l0 + k0 + lane;
                const u64 t0 = gtimer();
                unsigned it = 0;
                while (((c_ = ldv(c)) & ~63u) != tag) if ((++it & 4095u) == 0 && gtimer() - t0 > WAIT_NS) __trap();
                c_ &= 63u;
            }
            __syncwarp();
            asm volatile("" ::: "memory");
            if (!un) words();
            const int n = join(to, c_, e, lane);
            Chunk x;
            if (n > 0) load(x, b, to, g, q);
            piece(s, b, to, n, sc, g, q, x);
        }
#pragma unroll
        for (int i = 0; i < 4; i++) pool.sm[wb][K == 8 ? crow(FMT, g * 16 + (q & 1) * 8 + (q >> 1) * 4 + i) : crow(FMT, g * 16 + 4 * q + i)] = s[i];
        __syncthreads();
        for (int h = warp; h < 4; h += NW) {
            const int at = h * 32 + lane;
            float t = 0.f;
#pragma unroll
            for (int k = 0; k < NW; k++) t += pool.sm[f0 + k][at];
            if (!sk) ((float*)p.y)[row * p.yr + part * (un ? LAT : RS) + rg * 128 + at] = t;
        }
        if (rc) {
            __threadfence();
            __syncthreads();
            if (threadIdx.x == f0 * 32) atomicAdd(rc + rg, 1u);
        }
    }
};
// The same for the shared or dense w2 of many rows: a block keeps its weights (128 rows, a part) in L1 and takes rl rows of the step one after the other, UN at a
// time; the next ones' lists are on their way meanwhile
template <int FMT, int K, int NW, int UN = 1, int POOL = UN * NW * (2 * (K * 32 + 16) + 128) * 4> struct ColM {
    GemvP p; ListP ls; int parts, rl; unsigned* rc = nullptr;
    static constexpr int RU = MAXR, CT = cpiece(FMT);
    using L = ColL<FMT, K, NW, UN, POOL>;
    static int parts_of(int nb) { return L::parts_of(nb); }
    static int blocks(int rows, int R, int parts, int rl) { return rows / 128 * parts * ((R + rl - 1) / rl); }
    static constexpr int RL = UN * 32 / K;            // rl at most: a lane has the count of one piece of one row
    DI void run(int blk, int, u64*) const {
        struct Pool { unsigned list[UN * NW][2][K * 32 + 16]; float sm[UN * NW][128]; };
        static_assert(sizeof(Pool) <= POOL);
        Pool& pool = *(Pool*)shared_pool<POOL>();
        const int wb = threadIdx.x >> 5, lane = threadIdx.x & 31, un = wb / NW, warp = wb % NW, f0 = wb - warp, g = lane >> 2, q = lane & 3, pa = 2 * q % K, rb = (p.nr + rl - 1) / rl;
        if (wb >= UN * NW) return;
        const int r0 = blk % rb * rl, part = blk / rb % parts, rg = blk / rb / parts, k0 = (part * NW + warp) * K;
        const char* b = p.w + (u64)(rg * p.nb + k0) * CT;
        uint4 sc[2];
#pragma unroll
        for (int i = 0; i < 2; i++) sc[i] = k0 + pa + i < p.nb ? ldcs(b + (pa + i) * CT + g * 16) : make_uint4(0, 0, 0, 0);
        // the counts of all lists: lane j + K i has piece j of the i-th row of this warp
        unsigned ca = 0u;
        const int ri = lane / K, pj = lane % K, rw = r0 + ri * UN + un;
        if (ri * UN < rl && rw < p.nr && k0 + pj < p.nb) {
            const unsigned *c = ls.cnt + rw * ls.pieces + k0 + pj, tag = list_tag(ls, p.ctl, rw);
            const u64 t0 = gtimer();
            unsigned it = 0;
            while (((ca = ldv(c)) & ~63u) != tag) if ((++it & 4095u) == 0 && gtimer() - t0 > WAIT_NS) __trap();
            ca &= 63u;
        }
        __syncwarp();
        asm volatile("" ::: "memory");
        unsigned en[K];
        auto words = [&](int row) {
#pragma unroll
            for (int j = 0; j < K; j++) en[j] = row < p.nr && k0 + j < p.nb ? ls.ent[((row * ls.pieces) + k0 + j) * 32 + lane] : 0u;
        };
        typename L::Chunk x, xn;
        int n = 0, nn = 0;
        auto next = [&](int i) {                          // joins the lists of the i-th row and asks for its first columns
            nn = L::join(pool.list[wb][i & 1], __shfl_sync(0xffffffffu, ca, (i * K + lane) & 31), en, lane);
            if (nn > 0) L::load(xn, b, pool.list[wb][i & 1], g, q);
        };
        words(r0 + un);
        next(0);
        if (UN < rl) words(r0 + UN + un);
#pragma unroll 1
        for (int i = 0; i * UN < rl; i++) {
            const int row = r0 + i * UN + un;
            x = xn, n = nn;
            if ((i + 1) * UN < rl) next(i + 1);
            if ((i + 2) * UN < rl) words(row + 2 * UN);
            float s[4] = {0.f, 0.f, 0.f, 0.f};
            if (row < p.nr) L::piece(s, b, pool.list[wb][i & 1], n, sc, g, q, x);
#pragma unroll
            for (int k = 0; k < 4; k++) pool.sm[wb][crow(FMT, g * 16 + 4 * q + k)] = s[k];
            __syncthreads();
            for (int h = warp; h < 4 && row < p.nr; h += NW) {
                const int at = h * 32 + lane;
                float t = 0.f;
#pragma unroll
                for (int k = 0; k < NW; k++) t += pool.sm[f0 + k][at];
                ((float*)p.y)[row * p.yr + part * RS + rg * 128 + at] = t;
            }
            __threadfence();
            __syncthreads();
            if (rc && threadIdx.x == f0 * 32 && row < p.nr) atomicAdd(rc + rg, 1u);
        }
    }
};
// ColL over the routed experts for many rows: nblk blocks walk over the units, so that the trips of a unit (its list, then its first columns) are made while the ones before it
// are computed. The lists come from the launch before
template <int FMT, int K, int NW, int UN, int POOL = UN * NW * (2 * (K * 32 + 16) + 128) * 4> struct ColW {
    GemvP p; ListP ls; const UnionL* un; int nblk;
    static constexpr int RU = MAXR, CT = cpiece(FMT);
    using L = ColL<FMT, K, NW, UN, POOL>;
    struct Raw { unsigned e[K], c; uint4 sc[2]; const char* b; int row, part, rg; };
    DI void run(int blk, int, u64*) const {
        struct Pool { unsigned list[UN * NW][2][K * 32 + 16]; float sm[UN * NW][128]; };
        static_assert(sizeof(Pool) <= POOL);
        Pool& pool = *(Pool*)shared_pool<POOL>();
        const int wb = threadIdx.x >> 5, lane = threadIdx.x & 31, warp = wb % NW, f0 = wb - warp, g = lane >> 2, q = lane & 3, pa = 2 * q % K, ng = p.rows / 128, nu = (p.nb + K - 1) / K, U = (nu + NW - 1) / NW;
        if (wb >= UN * NW) return;
        const int u0 = blk * UN + wb / NW, N = ng * p.nr * TOPK, J = u0 < N ? ((N - 1 - u0) / (nblk * UN) + 1) * U : 0;   // units x passes of this warp
        auto ord = [&](int j) { const int u = u0 + j / U * nblk * UN; return u < N ? un->ord[u / ng] : 0; };
        auto fetch = [&](Raw& r, int j, int z) {
            const int k0 = (warp + j % U * NW) * K;
            r.rg = (u0 + j / U * nblk * UN) % ng, r.part = z & 15, r.row = (z >> 4) & (XTAB ? 0x7ff : 0xfff);
            const int l0 = (r.row * TOPK + r.part) * ls.pieces + k0;
            r.b = p.w + (u64)(XTAB ? (int)((unsigned)z >> 16) : z >> 16) * p.estride + (u64)(r.rg * p.nb + k0) * CT;
#ifdef M5_XTAB_ON
            if (z & XL_ORD) r.rg |= 1 << 20;         // a lane use (moe_tab.cuh): computed like the others, from the slot that UnionJ gave it, and not stored; the mark rides on rg, which only the store reads
#endif
            r.c = lane < K && k0 + lane < p.nb ? ls.cnt[l0 + lane] & 63u : 0u;
#pragma unroll
            for (int i = 0; i < K; i++) r.e[i] = k0 + i < p.nb ? ls.ent[(l0 + i) * 32 + lane] : 0u;
#pragma unroll
            for (int i = 0; i < 2; i++) r.sc[i] = k0 + pa + i < p.nb ? ldcs(r.b + (pa + i) * CT + g * 16) : make_uint4(0, 0, 0, 0);
        };
        int z1 = ord(0), z2 = ord(1);
        Raw nx;
        typename L::Chunk x, xn;
        int n = 0, nn = 0;
        uint4 sc[2], sn[2];
        const char *b = nullptr, *bn = nullptr;
        int row = 0, part = 0, rg = 0, rn = 0, pn = 0, gn = 0;
        auto next = [&](int j) {
            nn = L::join(pool.list[wb][j & 1], nx.c, nx.e, lane), bn = nx.b, sn[0] = nx.sc[0], sn[1] = nx.sc[1], rn = nx.row, pn = nx.part, gn = nx.rg;
            if (nn > 0) L::load(xn, bn, pool.list[wb][j & 1], g, q);
        };
        if (J > 0) { fetch(nx, 0, z1); next(0); }
        if (J > 1) fetch(nx, 1, z2);
        z1 = ord(2);
        float s[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll 1
        for (int j = 0; j < J; j++) {
            x = xn, n = nn, b = bn, sc[0] = sn[0], sc[1] = sn[1], row = rn, part = pn, rg = gn;
            if (j + 1 < J) next(j + 1);
            if (j + 2 < J) fetch(nx, j + 2, z1), z1 = ord(j + 3);
            if (warp + j % U * NW < nu) L::piece(s, b, pool.list[wb][j & 1], n, sc, g, q, x);
            if (j % U != U - 1) continue;
#pragma unroll
            for (int i = 0; i < 4; i++) pool.sm[wb][K == 8 ? crow(FMT, g * 16 + (q & 1) * 8 + (q >> 1) * 4 + i) : crow(FMT, g * 16 + 4 * q + i)] = s[i], s[i] = 0.f;
            __syncthreads();
            for (int h = warp; h < 4; h += NW) {
                const int at = h * 32 + lane;
                float t = 0.f;
#pragma unroll
                for (int k = 0; k < NW; k++) t += pool.sm[f0 + k][at];
                if (!XTAB || rg < 1 << 20) ((float*)p.y)[row * p.yr + part * LAT + rg * 128 + at] = t;
            }
            __syncthreads();
        }
    }
};
// BfGR<8, 1, 2> (latent up) for many rows: a block keeps the short inputs of all rows in shared memory and walks over the weight rows
template <int POOL> struct UpW {
    GemvP p; unsigned* rc; int nblk;
    static constexpr int RU = MAXR;
    DI void run(int blk, int, u64*) const {
        struct Pool { uint4 x[MAXR][4][8]; float rs[MAXR]; };
        static_assert(sizeof(Pool) <= POOL);
        Pool& pool = *(Pool*)shared_pool<POOL>();
        const int lane = threadIdx.x & 31, pos = lane & 7, rg = lane >> 3, warp = threadIdx.x >> 5, nw = blockDim.x >> 5, R = (p.nr + 3) / 4 * 4;
        int r0 = (blk * nw + warp) * 8 + rg;
        uint4 v[2][4];
        auto load = [&](int r) {
#pragma unroll
            for (int u = 0; u < 2; u++)
#pragma unroll
                for (int k = 0; k < 4; k++) v[u][k] = ldcs(p.w + (size_t)(r + u * 4) * p.nb * 64 + (pos * 4 + k) * 16);
        };
        if (r0 - rg < p.rows) load(r0);
        for (int i = threadIdx.x; i < R * 32; i += blockDim.x) pool.x[i >> 5][i & 3][(i >> 2) & 7] = i / 32 < p.nr ? ((const uint4*)(p.x + (i >> 5) * p.xr))[i & 31] : make_uint4(0, 0, 0, 0);
#pragma unroll 1
        for (int n = warp; n < R; n += nw) {
            const float a = n < p.nr ? rms_scale(p, n, lane) : 0.f;
            if (lane == 0) pool.rs[n] = a;
        }
        __syncthreads();
#pragma unroll 1
        while (r0 - rg < p.rows) {
            float w[2][32];
#pragma unroll
            for (int u = 0; u < 2; u++)
#pragma unroll
                for (int k = 0; k < 4; k++) {
                    const unsigned z[4] = {v[u][k].x, v[u][k].y, v[u][k].z, v[u][k].w};
#pragma unroll
                    for (int j = 0; j < 4; j++) w[u][8 * k + 2 * j] = lo(z[j]), w[u][8 * k + 2 * j + 1] = hi(z[j]);
                }
            const int rn = r0 + nblk * nw * 8;
            if (rn - rg < p.rows) load(rn);
#pragma unroll 1
            for (int m = 0; m < R; m += 4) {
                float d[4][2];
#pragma unroll
                for (int k = 0; k < 4; k++)
#pragma unroll
                    for (int n = 0; n < 4; n++) {
                        const uint4 x = pool.x[m + n][k][pos];
                        const unsigned z[4] = {x.x, x.y, x.z, x.w};
#pragma unroll
                        for (int u = 0; u < 2; u++) {
                            if (k == 0) d[n][u] = 0.f;
#pragma unroll
                            for (int j = 0; j < 4; j++) d[n][u] = fmaf(w[u][8 * k + 2 * j], lo(z[j]), d[n][u]), d[n][u] = fmaf(w[u][8 * k + 2 * j + 1], hi(z[j]), d[n][u]);
                        }
                    }
#pragma unroll
                for (int n = 0; n < 4; n++)
#pragma unroll
                    for (int u = 0; u < 2; u++) {
                        const float a = wsum(0.f + d[n][u], 8) * pool.rs[m + n];
                        if (pos == 0 && m + n < p.nr) ((float*)p.y)[(m + n) * p.yr + r0 + u * 4] = a;
                    }
            }
            __threadfence();
            __syncwarp();
            if (lane == 0) atomicAdd(rc + r0 / 128, 1u);
            r0 = rn;
        }
    }
};
// The GDP projections (INT8) of 9 to 32 rows. GdpW: a block keeps the converted inputs of one of the 4 parts of the columns (3 chunks, all rows) in shared memory and its warps walk
// over the tiles, so weights are read once and nothing else is read twice. The parts' sums meet in GdpS: the sums of TcR<I8, 3, 4, E_CONV> in the same order
struct GdpWP { GemvP g; const unsigned* xp; const float *xs, *rout; float* part; const unsigned* wc; int wn, nblk; };   // part: [tile][group][part][8 rows][16]
HD constexpr size_t gdp_part(int tile, int grp, int part) { return ((size_t)(tile * (MAXR / 8) + grp) * 4 + part) * 128; }
template <int GM, int POOL = GDPW_POOL> struct GdpW {   // GM: groups of 8 rows, all of them computed
    GdpWP p;
    static constexpr int RU = MAXR, CH = 3;
    static_assert(CH * 8 * GM * 512 <= POOL);
    struct Ck { uint4 v[8]; uint2 sc; };
    DI void run(int blk, int, u64* prof) const {
        uint4 (&in)[CH * 8][GM][32] = *(uint4 (*)[CH * 8][GM][32])shared_pool<POOL>();
        const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, q = lane & 3, nb = p.g.nb, wt = blk & 3, nw = blockDim.x >> 5, b0 = wt * CH * 8, nt = p.g.rows / 16;
        const int step = (p.nblk + 3 - wt) / 4 * nw;      // warps of this part
        int tile = (blk >> 2) * nw + warp;
        constexpr int CB = 8 * tc_blk(I8) + tc_sc(I8);
        auto load = [&](Ck& k, int t, int c) {
            const char* cp = p.g.w + (u64)t * tc_tile(I8, nb) + (size_t)(wt * CH + c) * CB;
#pragma unroll
            for (int b = 0; b < 8; b++) k.v[b] = ldcs(cp + b * tc_blk(I8) + lane * 16);
            k.sc = __ldcs((const uint2*)(cp + 8 * tc_blk(I8)) + g);
        };
        Ck cur, nxt;
        if (tile < nt) load(cur, tile, 0);
        wait_count(p.wc, p.g.ctl, p.wn);
        PMARK(prof, 6);
#pragma unroll 1
        for (int b = warp; b < CH * 8; b += nw) {         // 512 bytes of a block and group per warp and load
            uint4 z[GM];
#pragma unroll
            for (int k = 0; k < GM; k++) z[k] = ((const uint4*)p.xp)[(size_t)(k * nb + b0 + b) * 32 + lane];
#pragma unroll
            for (int k = 0; k < GM; k++) in[b][k][lane] = z[k];
        }
        __syncthreads();
        float fs[GM][2];
#pragma unroll
        for (int k = 0; k < GM; k++)
#pragma unroll
            for (int j = 0; j < 2; j++) { const int o = k * 8 + 2 * q + j; fs[k][j] = o < p.g.nr ? 256.f * p.rout[o] : 0.f; }
#pragma unroll 1
        while (tile < nt) {
            const int tn = tile + step;
            float r[GM][4][4];
#pragma unroll
            for (int k = 0; k < GM * 16; k++) r[k >> 4][(k >> 2) & 3][k & 3] = 0.f;
#pragma unroll 1
            for (int c = 0; c < CH; c++) {
                if (c + 1 < CH) load(nxt, tile, c + 1);
                else if (tn < nt) load(nxt, tn, 0);
                float4 sx[GM][2];                     // sums of the inputs over two blocks
#pragma unroll
                for (int k = 0; k < GM; k++)
#pragma unroll
                    for (int j = 0; j < 2; j++) sx[k][j] = ((const float4*)p.xs)[(((size_t)k * (nb / 8) + wt * CH + c) * 4 + q) * 2 + j];
#pragma unroll
                for (int pr = 0; pr < 4; pr++) {
                    unsigned a[2][4], d[2][4];
#pragma unroll
                    for (int i = 0; i < 2; i++) { const uint4 w = cur.v[2 * pr + i]; pairi(w.x, a[i][0], a[i][1]), pairi(w.y, a[i][2], a[i][3]), pairi(w.z, d[i][0], d[i][1]), pairi(w.w, d[i][2], d[i][3]); }
                    const unsigned sc = pr < 2 ? cur.sc.x : cur.sc.y;
                    const float sc0 = lo(sc), sc1 = hi(sc);
#pragma unroll
                    for (int k = 0; k < GM; k++) {
                        float acc[2][4], ac2[2][4];
#pragma unroll
                        for (int i = 0; i < 2; i++) {
                            const uint4 x = in[c * 8 + 2 * pr + i][k][lane];
#pragma unroll
                            for (int j = 0; j < 4; j++) acc[i][j] = ac2[i][j] = 0.f;
                            mma(acc[i], a[i], x.x, x.y);
                            mma(ac2[i], d[i], x.z, x.w);
                        }
                        const float s0 = (&sx[k][0].x)[pr], s1 = (&sx[k][1].x)[pr];
#pragma unroll
                        for (int j = 0; j < 4; j++) {
                            const float u = acc[0][j] + ac2[0][j], v = acc[1][j] + ac2[1][j];
                            r[k][pr][j] += (u + v - 1.5f * ((j & 1) ? s1 : s0)) * (j < 2 ? sc0 : sc1) + 0.f;
                        }
                    }
                }
                cur = nxt;
            }
#pragma unroll
            for (int k = 0; k < GM; k++) {
                float* o = p.part + gdp_part(tile, k, wt);
#pragma unroll
                for (int j = 0; j < 4; j++) o[(2 * q + (j & 1)) * 16 + g + 8 * (j >> 1)] = ((r[k][0][j] + r[k][1][j]) + (r[k][2][j] + r[k][3][j])) * fs[k][j & 1];
            }
            tile = tn;
        }
    }
};
struct GdpS {     // sums of the 4 parts, conv, SiLU: 4 weight rows of one row of the step per thread
    GdpWP p;
    static constexpr int RU = MAXR;
    static int blocks(int rows, int R, int T) { return (rows / 4 * R + T - 1) / T; }
    DI void run(int blk, int, u64*) const {
        const GemvP& m = p.g;
        const int i = blk * blockDim.x + threadIdx.x, o = i / (m.rows / 4), m4 = i % (m.rows / 4), tile = m4 >> 2;
        if (o >= m.nr) return;
        const int grp = o >> 3, n = o & 7;
        auto raw = [&](int row) {                         // of row `row` of the group
            float4 s = make_float4(0.f, 0.f, 0.f, 0.f), z[4];
#pragma unroll
            for (int k = 0; k < 4; k++) z[k] = ((const float4*)(p.part + gdp_part(tile, grp, k)))[row * 4 + (m4 & 3)];
#pragma unroll
            for (int k = 0; k < 4; k++) s.x += z[k].x, s.y += z[k].y, s.z += z[k].z, s.w += z[k].w;
            return s;
        };
        const float4 s = raw(n);
        float t[4] = {s.x, s.y, s.z, s.w};
        if (m4 * 4 < m.nconv) {                           // the three tokens before: rows of this step, else the ring
            const Ctl& z = *m.ctl;
            float* hist = m.hist + (size_t)z.rst[m.g][o] * m.ss + m4 * 4;
            const unsigned ring = z.pos[o];
            const int back = o - (int)z.seg[o];
            float4 cv[4], hv[4];
#pragma unroll
            for (int j = 0; j < 4; j++) cv[j] = m.cw[m4 * 4 + j];
#pragma unroll
            for (int k = 1; k < 4; k++) hv[k] = k > back ? *(const float4*)(hist + ((ring - k) & (HRING - 1)) * m.nconv) : raw(n - k);
            const float h1[4] = {hv[1].x, hv[1].y, hv[1].z, hv[1].w}, h2[4] = {hv[2].x, hv[2].y, hv[2].z, hv[2].w}, h3[4] = {hv[3].x, hv[3].y, hv[3].z, hv[3].w};
#pragma unroll
            for (int j = 0; j < 4; j++) t[j] = (cv[j].x * t[j] + cv[j].z * h2[j]) + (cv[j].y * h1[j] + cv[j].w * h3[j]);
            *(float4*)(hist + (ring & (HRING - 1)) * m.nconv) = s;
        }
#pragma unroll
        for (int j = 0; j < 4; j++) t[j] = t[j] / (1.f + expf(-t[j]));
        *(float4*)((float*)m.y + o * m.yr + m4 * 4) = make_float4(t[0], t[1], t[2], t[3]);
    }
};
