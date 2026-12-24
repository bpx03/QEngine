// Row-owner side of a prefill collective: a token's streams live on one card. The owner adds the cards' partials, writes
// the streams and leaves the next normalised reads, which the other cards pull. Piece of kernels.cuh.
// A row's read is complete here (the RMS factor applied); FP8 linears get it already rounded to block FP8.
struct PfRead { const bf16* nw; bf16* x; float c[3]; int fq; };   // x in fragment layout (prefill_gemm.cuh); fq 1: rounded to FP8, 2: x8 rows (prefill_gemm8.cuh)
struct PfOwnP {
    const float* p[NG];                                  // partials [n][H] in card order; 0: the streams start as the embedding (or stay, emb = 0)
    int lk16;                                            // the partials are int16 rows of LK16 bytes (prefill_gemm.cuh)
    int one;                                             // p[0] is the whole write, fp32: the owner has computed it itself (Prefill::coll, s3_own)
    const bf16* emb; const int* ids;
    float* R;                                            // [n][3][H]
    float ret[3], wc[3];
    PfRead r[2]; int nr;
    unsigned *bad, where;                                // not finite: mark_bad; bad [sequence]
    const int* rs;                                       // the sequence of each row
};
// Without P2P, M5_XZC: n rows of w bytes, `pitch` apart, side by side at d, by loads and stores of this card (Flash-Next's k_zc_copy): one side is pinned host memory at its host address.
// Loads bypass the caches (a peer rewrites the host rows); the fence puts the stores in host memory before the event behind the launch
struct PfZc { char* d; const char* s; u64 w, pitch; int n; };
__global__ void k_pf_zc(const __grid_constant__ PfZc p) {
    const u64 t0 = (u64)blockIdx.x * blockDim.x + threadIdx.x, nt = (u64)gridDim.x * blockDim.x;
    const bool wide = (((u64)p.d | (u64)p.s | p.w | p.pitch) & 15) == 0;
    for (int r = 0; r < p.n; r++) {
        char* d = p.d + r * p.w;
        const char* s = p.s + r * p.pitch;
        if (wide) {
            int4* y = (int4*)d;
            const int4* x = (const int4*)s;
            const u64 n = p.w / 16;
            u64 i = t0;
            for (; i + 3 * nt < n; i += 4 * nt) {
                const int4 a = __ldcv(x + i), b = __ldcv(x + i + nt), c = __ldcv(x + i + 2 * nt), e = __ldcv(x + i + 3 * nt);
                y[i] = a, y[i + nt] = b, y[i + 2 * nt] = c, y[i + 3 * nt] = e;
            }
            for (; i < n; i += nt) y[i] = __ldcv(x + i);
        } else for (u64 i = t0; i < p.w / 4; i += nt) ((unsigned*)d)[i] = __ldcv((const unsigned*)s + i);
    }
    __threadfence_system();
}
// Short pieces with P2P (Prefill::small): the pulling card's own kernel loads n16 words of 16 bytes from a peer's memory, in place of a peer copy: the start of a copy engine costs more than a few KB.
// Loads past the caches: the peer rewrites these rows. No fence: the stores are local, and the event behind the launch orders them
struct PfZp { char* d; const char* s; u64 n16; };
__global__ void k_pf_zp(const __grid_constant__ PfZp p) {
    const u64 nt = (u64)gridDim.x * blockDim.x;
    for (u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x; i < p.n16; i += nt) ((int4*)p.d)[i] = __ldcv((const int4*)p.s + i);
}
// A block per row, 384 threads: four lanes hold 32 columns. Bound by DRAM (105 KB a row), with 16-byte loads and stores of the streams: 43 -> 28 us for 201 rows, 190 -> 163 us for 1,365. Longer-lived
// blocks, down to one per SM, are not faster (bench/results/mistral5/kbench/own.cu)
template <bool S> DI void own_row(const PfOwnP& p, const StrP* st) {   // S: with steered rows among them (kernels/steer.cuh)
    __shared__ float sq[2][12], s8[2 * XG];
    const int t = threadIdx.x, c0 = t * 8, lane = t & 31, warp = t >> 5;
    const size_t n = blockIdx.x;
    float r[3][8];
    float old[3][8];
    if (p.p[0] || !p.emb) {
#pragma unroll
        for (int k = 0; k < 3; k++) {
            const float4* q = (const float4*)(p.R + (n * 3 + k) * H + c0);
            const float4 x = q[0], y = q[1];
            old[k][0] = x.x, old[k][1] = x.y, old[k][2] = x.z, old[k][3] = x.w, old[k][4] = y.x, old[k][5] = y.y, old[k][6] = y.z, old[k][7] = y.w;
        }
    }
    if (p.p[0]) {
        float a[NG][8], w8[8];                           // w8: the write, the cards' partials in card order
        if (p.one) {
            const float4* q = (const float4*)(p.p[0] + n * H + c0);
            const float4 x = q[0], y = q[1];
            w8[0] = x.x, w8[1] = x.y, w8[2] = x.z, w8[3] = x.w, w8[4] = y.x, w8[5] = y.y, w8[6] = y.z, w8[7] = y.w;
        } else {
#pragma unroll
            for (int g = 0; g < NG; g++) {
                if (p.lk16) {
                    const bf16* q = (const bf16*)((const char*)p.p[g] + n * LK16);
                    const float s = lo(q[H + (c0 >> 5)]);
                    const uint4 z = *(const uint4*)(q + c0);
                    const unsigned w[4] = {z.x, z.y, z.z, z.w};
#pragma unroll
                    for (int i = 0; i < 8; i++) a[g][i] = lk_val(w[i >> 1] >> (16 * (i & 1)), s);
                } else
#pragma unroll
                    for (int i = 0; i < 8; i++) a[g][i] = p.p[g][n * H + c0 + i];
            }
#pragma unroll
            for (int i = 0; i < 8; i++) {
#if M5_NG == 1                                           // the card's partial is the whole write
                w8[i] = a[0][i];
#elif M5_NG == 2 || M5_NG == 3 || M5_NG == 4
                w8[i] = a[0][i] + a[1][i];
#endif
#pragma unroll
                for (int g = 2; g < NG; g++) w8[i] += a[g][i];
            }
        }
        float v[8] = {}, c = 0.f;                        // what a steered row's write gets: c v
        bool on = false;
        if constexpr (S) {
            const Steer q = st->st[p.rs[n]];
            if ((on = st_on(*st, q))) {
                const float4* w = (const float4*)(st_vec(*st, q) + c0);
                const float4 x = w[0], y = w[1];
                v[0] = x.x, v[1] = x.y, v[2] = x.z, v[3] = x.w, v[4] = y.x, v[5] = y.y, v[6] = y.z, v[7] = y.w, c = q.scale;
                if (q.mode) {
                    float d = 0.f;
#pragma unroll
                    for (int i = 0; i < 8; i++) d = fmaf(w8[i], v[i], d);
                    d = wsum(d);
                    if (lane == 0) sq[0][warp] = d;
                    __syncthreads();
                    d = 0.f;
#pragma unroll
                    for (int k = 0; k < 12; k++) d += sq[0][k];
                    c *= -d;
                    __syncthreads();                     // sq is used again below
                }
            }
        }
#pragma unroll
        for (int i = 0; i < 8; i++) {
            float u = w8[i];
            if constexpr (S) if (on) u = fmaf(c, v[i], u);
#pragma unroll
            for (int k = 0; k < 3; k++) r[k][i] = fmaf(old[k][i], p.ret[k], p.wc[k] * u);
        }
    } else if (!p.emb) {
#pragma unroll
        for (int i = 0; i < 24; i++) r[i / 8][i % 8] = old[i / 8][i % 8];
    } else {
        const bf16* e = emb_row(p.emb, p.ids[n]) + c0;
#pragma unroll
        for (int i = 0; i < 8; i++) r[0][i] = r[1][i] = r[2][i] = lo(e[i]);
    }
#pragma unroll
    for (int k = 0; k < 3; k++) {
        float4* q = (float4*)(p.R + (n * 3 + k) * H + c0);
        q[0] = make_float4(r[k][0], r[k][1], r[k][2], r[k][3]), q[1] = make_float4(r[k][4], r[k][5], r[k][6], r[k][7]);
    }
    float v[2][8];
#pragma unroll
    for (int a = 0; a < 2; a++) {
        if (a >= p.nr) break;
        float q = 0.f;
#pragma unroll
        for (int i = 0; i < 8; i++) v[a][i] = p.r[a].c[0] * r[0][i] + p.r[a].c[1] * r[1][i] + p.r[a].c[2] * r[2][i], q += v[a][i] * v[a][i];
        q = wsum(q);
        if (lane == 0) sq[a][warp] = q;
    }
    __syncthreads();
#pragma unroll
    for (int a = 0; a < 2; a++) {
        if (a >= p.nr) break;
        float q = 0.f, m = 0.f;
#pragma unroll
        for (int k = 0; k < 12; k++) q += sq[a][k];
        if (t == 0 && !finite_(q)) mark_bad(p.bad + p.rs[n], p.where);
        const float f = rsqrtf(q / H + 1e-5f);
#pragma unroll
        for (int i = 0; i < 8; i++) v[a][i] *= f * lo(p.r[a].nw[c0 + i]), m = fmaxf(m, fabsf(v[a][i]));
        if (p.r[a].fq == 2) { x8_row(v[a], (char*)p.r[a].x + n * XD8, s8); continue; }
        if (p.r[a].fq) {
            const float gr = fp8_grid(wmax(m, 4));
#pragma unroll
            for (int i = 0; i < 8; i++) v[a][i] = fpe(v[a][i], gr);
        }
#pragma unroll
        for (int i = 0; i < 8; i += 2) *(unsigned*)(p.r[a].x + n * H + xperm(c0 + i)) = (unsigned)f2b(v[a][i]) | (unsigned)f2b(v[a][i + 1]) << 16;   // two neighbours of a column pair stay neighbours
    }
}
__global__ void k_pf_own(const __grid_constant__ PfOwnP p) { own_row<false>(p, nullptr); }
__global__ void k_pf_own_st(const __grid_constant__ PfOwnP p, const __grid_constant__ StrP s) { own_row<true>(p, &s); }
// Latent sum by column owner: 256 of 768 columns of every row (2 cards: 384, 4 cards: 192), and their share of the row's sum of squares, for every card that ss names (0: not that one). The peers' are
// written straight into their memory: as copies, 16 KB behind this kernel, they held back every later copy of their pair of cards until it was done (Prefill::lanewise)
constexpr int NPL = NG + EXH - 1;                          // sums that the latent sum adds: the cards'; one card: those of its EXH pieces of the experts' rows (prefill_gemm8.cuh)
struct PfLatP { const float* p[NPL]; const bf16* nw; bf16* x; float* ss[NG]; int T; };   // p: the cards' sums in card order
__global__ void k_pf_lat(const __grid_constant__ PfLatP p) {
    const int T = p.T;
    const size_t n = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (n >= (size_t)T) return;
    float q = 0.f;
#if M5_NG == 4                                           // 48 words of four values: lanes 0 to 15 take two
    static_assert(LATR_C % 4 == 0 && LATR_C / 4 <= 64);
#pragma unroll
    for (int i = 0; i < 2; i++) {
        const int k = (lane + 32 * i) * 4;
        if (k >= LATR_C) break;
#elif M5_NG == 1 || M5_NG == 2 || M5_NG == 3
    static_assert(LATR_C % 128 == 0);                    // whole words of four values per lane
#pragma unroll
    for (int i = 0; i < LATR_C / 32; i += 4) {
        const int k = lane * (LATR_C / 32) + i;
#endif
        float4 v[NG];
#pragma unroll
        for (int g = 0; g < NG; g++) v[g] = *(const float4*)(p.p[g] + n * LATR_C + k);
#if M5_NG == 3
        const float s[4] = {(v[0].x + v[1].x) + v[2].x, (v[0].y + v[1].y) + v[2].y, (v[0].z + v[1].z) + v[2].z, (v[0].w + v[1].w) + v[2].w};
#elif M5_NG == 4
        const float s[4] = {((v[0].x + v[1].x) + v[2].x) + v[3].x, ((v[0].y + v[1].y) + v[2].y) + v[3].y, ((v[0].z + v[1].z) + v[2].z) + v[3].z, ((v[0].w + v[1].w) + v[2].w) + v[3].w};
#elif M5_NG == 2
        const float s[4] = {v[0].x + v[1].x, v[0].y + v[1].y, v[0].z + v[1].z, v[0].w + v[1].w};
#elif M5_NG == 1                                         // the sums of the two pieces of the experts' rows, added as two cards add their shares
        static_assert(NPL == 2);
        const float4 v1 = *(const float4*)(p.p[1] + n * LATR_C + k);
        const float s[4] = {v[0].x + v1.x, v[0].y + v1.y, v[0].z + v1.z, v[0].w + v1.w};
#endif
#pragma unroll
        for (int j = 0; j < 4; j++) q += s[j] * s[j], p.x[n * LATR_C + xperm(k + j)] = f2b(s[j] * lo(p.nw[k + j]));
    }
    q = wsum(q);
    if (lane == 0)
#pragma unroll
        for (int g = 0; g < NG; g++) if (p.ss[g]) p.ss[g][n] = q;
}
// The same by the owner of a token, whose feed-forward it computes alone (Prefill::latents_own): all 768 latents of its rows, from rows of LT16 bytes; the sum of their squares
struct PfLatO { const char* p[NG]; const bf16* nw; bf16* x; float* ss; int T; };
__global__ void k_pf_lat_own(const __grid_constant__ PfLatO p) {   // a warp per token
    const size_t n = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (n >= (size_t)p.T) return;
    static_assert(LAT == 3 * 256);
    float q = 0.f;
#pragma unroll
    for (int i = 0; i < 3; i++) {
        const int k = (lane + 32 * i) * 8;               // eight latents of one step
        float s[8];
#pragma unroll
        for (int g = 0; g < NG; g++) {
            const char* r = p.p[g] + n * LT16;
            const float f = lo(((const bf16*)r)[LAT + (k >> 5)]);
            const uint4 z = *(const uint4*)((const bf16*)r + k);
            const unsigned w[4] = {z.x, z.y, z.z, z.w};
#pragma unroll
            for (int j = 0; j < 8; j++) { const float v = lk_val(w[j >> 1] >> (16 * (j & 1)), f); s[j] = g ? s[j] + v : v; }
        }
#pragma unroll
        for (int j = 0; j < 8; j += 2) {
            q += s[j] * s[j], q += s[j + 1] * s[j + 1];
            *(unsigned*)(p.x + n * LAT + xperm(k + j)) = (unsigned)f2b(s[j] * lo(p.nw[k + j])) | (unsigned)f2b(s[j + 1] * lo(p.nw[k + j + 1])) << 16;
        }
    }
    q = wsum(q);
    if (lane == 0) p.ss[n] = q;
}
