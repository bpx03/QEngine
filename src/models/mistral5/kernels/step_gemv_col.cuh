// w2 GEMV over the columns whose input is not exactly zero (a squared ReLU leaves many). Piece of kernels.cuh.
// Weights by column, `nb` pieces of 32 columns per tile of 128 rows: 128 scale bytes, then 32 columns of 128 codes (FP8 bytes, MXFP4
// nibbles, in the halves that format.cuh, pair8 and pair4, take apart). Lane group g of the decode step reads the positions 16 g .. 16 g + 15 of
// the tile; position <-> row: crow, cpos. FP8: the rows g and g + 8 of the eight 16-row tiles. MXFP4: 16 bytes of a column are the rows of two
// 16-row tiles, a half for the rows i, i + 8 of both, so that one transposing ldmatrix makes the fragments of the prefill GEMM.
// A warp owns 128 rows and K pieces at a time: it rounds their inputs, lists the non-zero columns in shared memory and runs them 16 at a
// time through the tensor cores. Column n of the mma carries only piece n, so its sums stay apart until their scales are applied.
// The NW warps of a block share the rows and add up. `parts` partial sums of all rows leave the kernel (RS or LAT apart in y): the consumer adds them.
// FFN: a part is a run of NW x K pieces. Experts (p.ids): a part is an expert.
HD constexpr int ccol(int f) { return f == F8 ? 128 : 64; }          // bytes of a column in a tile
HD constexpr int cpiece(int f) { return 128 + 32 * ccol(f); }        // bytes of a piece
HD constexpr int cpos(int f, int r) {
    const int t = (r >> 4) & 7, i = r & 7, h = (r >> 3) & 1;
    return f == F8 ? i * 16 + t * 2 + h : (2 * (t >> 1) + (i >> 2)) * 16 + (i & 3) * 4 + 2 * (t & 1) + h;
}
HD constexpr int crow(int f, int p) {
    const int g = p >> 4, k = p & 15;
    return f == F8 ? (k >> 1) * 16 + (k & 1) * 8 + g : ((g & ~1) + ((k >> 1) & 1)) * 16 + (k & 1) * 8 + 4 * (g & 1) + (k >> 2);
}
DI unsigned h16(float v) { const __half h = __float2half_rn(v); return *(const unsigned short*)&h; }
template <int FMT, int K, int NW> struct Col {
    GemvP p; int parts; const unsigned* wp = nullptr; int wn = 0;   // wp: a counter per piece (experts: per expert) that must reach wn per step
    static constexpr int parts_of(int nb) { return ((nb + K - 1) / K + NW - 1) / NW; }
    static constexpr int blocks(int rows, int nb, int experts) { return rows / 128 * (experts ? experts : parts_of(nb)); }
    static constexpr int CT = cpiece(FMT), CB = ccol(FMT);
    struct Chunk { uint4 w[4]; unsigned b0, b1; };       // 16 columns: weights (MXFP4: x and y), inputs
    // sixteen columns into the sums c[16-row tile][rows g, g + 8 of two pieces]
    DI static void sums(float (&c)[8][4], const uint4 (&cw)[4], unsigned b0, unsigned b1) {
        const unsigned w[4][4] = {{cw[0].x, cw[0].y, cw[0].z, cw[0].w}, {cw[1].x, cw[1].y, cw[1].z, cw[1].w}, {cw[2].x, cw[2].y, cw[2].z, cw[2].w}, {cw[3].x, cw[3].y, cw[3].z, cw[3].w}};
#pragma unroll
        for (int t = 0; t < (FMT == F8 ? 8 : 4); t++) {   // half t of two columns side by side
            const unsigned sel = t & 1 ? 0x7632u : 0x5410u, h0 = __byte_perm(w[0][t >> 1], w[1][t >> 1], sel), h1 = __byte_perm(w[2][t >> 1], w[3][t >> 1], sel);
            if (FMT == F8) {
                unsigned a[4];
                pair8(h0, a[0], a[1]), pair8(h1, a[2], a[3]);
                mma(c[t], a, b0, b1);
            } else {
                unsigned y[4], z[4];
                pair4(h0, y), pair4(h1, z);
                const unsigned a[4] = {y[0], y[1], z[0], z[1]}, d[4] = {y[2], y[3], z[2], z[3]};
                mma(c[2 * t], a, b0, b1);
                mma(c[2 * t + 1], d, b0, b1);
            }
        }
    }
    // their scales and the sum over the lanes q: four rows of the 128 per lane
    DI static void finish(float (&s)[4], const float (&c)[8][4], const uint4 (&sc)[2], int q) {
        const unsigned z0[4] = {sc[0].x, sc[0].y, sc[0].z, sc[0].w}, z1[4] = {sc[1].x, sc[1].y, sc[1].z, sc[1].w};
        float z[16];                                 // rows g, g + 8 of the eight tiles: pieces 2q and 2q + 1
#pragma unroll
        for (int t = 0; t < 8; t++) {
            const unsigned s0 = z0[t >> 1] >> (16 * (t & 1)), s1 = z1[t >> 1] >> (16 * (t & 1));
            z[2 * t] = c[t][0] * e8(s0 & 255u, 0) + c[t][1] * e8(s1 & 255u, 0);
            z[2 * t + 1] = c[t][2] * e8((s0 >> 8) & 255u, 0) + c[t][3] * e8((s1 >> 8) & 255u, 0);
        }
        float h[8];                                  // sum over q: a lane keeps 8, then 4 of the 16 values
#pragma unroll
        for (int i = 0; i < 8; i++) h[i] = ((q & 1) ? z[8 + i] : z[i]) + __shfl_xor_sync(0xffffffffu, (q & 1) ? z[i] : z[8 + i], 1);
#pragma unroll
        for (int i = 0; i < 4; i++) s[i] = (((q & 2) ? h[4 + i] : h[i]) + __shfl_xor_sync(0xffffffffu, (q & 2) ? h[i] : h[4 + i], 2)) * (FMT == F8 ? 256.f : 16384.f);
    }
    DI void run(int blk, int row, u64*) const {
        __shared__ unsigned list[NW][K * 32 + 16];       // input in fp16, column << 16
        __shared__ float sm[NW][128];
        const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, ng = p.rows / 128, rg = blk % ng, part = blk / ng, g = lane >> 2, q = lane & 3;
        if (warp >= NW) return;
        const int nu = (p.nb + K - 1) / K, u0 = p.ids ? 0 : part * NW, u1 = p.ids ? nu : min(nu, u0 + NW);
#ifdef M5_XTAB_ON
        if constexpr (FMT == F4) if (p.ids && p.ids[row * ISS + part] & XL_SKIP) return;   // a lane use (moe_tab.cuh): the processor stores this expert's part of the row
#endif
        const char* wb = p.w + (p.ids ? (u64)p.ids[row * ISS + part] * p.estride : 0);
        const bf16* xb = p.x + row * p.xr + (p.ids ? part * p.xstride / 2 : 0);
        float s[4] = {0.f, 0.f, 0.f, 0.f};
        if (wp && p.ids) wait_piece(wp + part, p.ctl, wn);
#pragma unroll 1
        for (int u = u0 + warp; u < u1; u += NW) {
            const int k0 = u * K;
            const char* b = wb + (u64)(rg * p.nb + k0) * CT;
            const bf16* x = xb + k0 * 32;
            unsigned* ls = list[warp];
            uint4 sc[2];
#pragma unroll
            for (int i = 0; i < 2; i++) { const int j = 2 * q + i; sc[i] = j < K && k0 + j < p.nb ? ldcs(b + j * CT + g * 16) : make_uint4(0, 0, 0, 0); }
#pragma unroll
            for (int j = 0; j < K; j++) if (wp && !p.ids && k0 + j < p.nb) wait_piece(wp + k0 + j, p.ctl, wn);
            int n = 0;
#pragma unroll
            for (int j = 0; j < K; j++) {
                float v = k0 + j < p.nb ? lo(x[j * 32 + lane]) : 0.f;
                if constexpr (GRID14 && FMT == F4) v = on14(v, grid14(wmax(fabsf(v))));   // (step_gemv.cuh; a branch at compile time: the other builds keep their text)
                else
                if (FMT == F8 && p.fq) v = fpe(v, fp8_grid(wmax(fabsf(v))));
                const unsigned on = __ballot_sync(0xffffffffu, v != 0.f);
                if (v != 0.f) ls[n + __popc(on & ((1u << lane) - 1u))] = h16(v) | (unsigned)(j * 32 + lane) << 16;
                n += __popc(on);
            }
            if (lane < (-n & 15)) ls[n + lane] = 0u;     // fill the last chunk
            __syncwarp();
            asm volatile("" ::: "memory");
            auto load = [&](Chunk& f, int at) {
                unsigned e[4];
#pragma unroll
                for (int i = 0; i < 4; i++) e[i] = ls[at + 2 * q + (i & 1) + 8 * (i >> 1)];
#pragma unroll
                for (int i = 0; i < 4; i++) {
                    const unsigned col = e[i] >> 16, j = col >> 5;
                    const char* a = b + j * CT + 128 + (col & 31) * CB + g * (CB / 8);
                    if (FMT == F8) f.w[i] = ldcs(a);
                    else { const uint2 z = __ldcs((const uint2*)a); f.w[i].x = z.x, f.w[i].y = z.y; }
                    if (j != (unsigned)g) e[i] = 0u;
                }
                f.b0 = (e[0] & 0xffffu) | e[1] << 16, f.b1 = (e[2] & 0xffffu) | e[3] << 16;
            };
            float c[8][4];
#pragma unroll
            for (int t = 0; t < 8; t++) c[t][0] = c[t][1] = c[t][2] = c[t][3] = 0.f;
            Chunk cur, nxt;
            if (n > 0) load(cur, 0);
#pragma unroll 1
            for (int at = 0; at < n; at += 16) {
                if (at + 16 < n) load(nxt, at + 16);
                sums(c, cur.w, cur.b0, cur.b1);
                cur = nxt;
            }
            float a[4];
            finish(a, c, sc, q);
#pragma unroll
            for (int i = 0; i < 4; i++) s[i] += a[i];
        }
#pragma unroll
        for (int i = 0; i < 4; i++) { const int k = (q & 1) * 8 + (q >> 1) * 4 + i; sm[warp][crow(FMT, g * 16 + k)] = s[i]; }
        __syncthreads();
        if (threadIdx.x >= 128) return;
        float t = 0.f;
#pragma unroll
        for (int k = 0; k < NW; k++) t += sm[k][threadIdx.x];
        ((float*)p.y)[row * p.yr + part * (p.ids ? LAT : RS) + rg * 128 + threadIdx.x] = t;
    }
};
using W2Shared = Col<F8, 2, 6>;
                          // 43 pieces, launches of 192 threads
using W2Dense = Col<F8, 4, 8>;                           // 128 pieces, 256 threads
