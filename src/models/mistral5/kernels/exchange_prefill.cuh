// Row-owner side of a prefill collective: a token's streams live on one card. The owner adds the three partials, writes
// the streams and leaves the next normalised reads, which the other cards pull. Piece of kernels.cuh.
// A row's read is complete here (the RMS factor applied); FP8 linears get it already rounded to block FP8.
struct PfRead { const bf16* nw; bf16* x; float c[3]; int fq; };   // x in fragment layout (prefill_gemm.cuh); fq 1: rounded to FP8, 2: x8 rows (prefill_gemm8.cuh)
struct PfOwnP {
    const float* p[NG];                                  // partials [n][H] in card order; 0: the streams start as the embedding (or stay, emb = 0)
    int lk16;                                            // the partials are int16 rows of LK16 bytes (prefill_gemm.cuh)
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
__global__ void k_pf_own(const __grid_constant__ PfOwnP p) {   // a block per row, 384 threads: four lanes hold 32 columns
    __shared__ float sq[2][12], s8[2 * XG];
    const size_t n = blockIdx.x;
    const int t = threadIdx.x, c0 = t * 8, lane = t & 31, warp = t >> 5;
    float r[3][8];
    if (p.p[0]) {
        float a[NG][8];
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
#if M5_NG == 3
            const float u = (a[0][i] + a[1][i]) + a[2][i];
#else
            const float u = a[0][i] + a[1][i];
#endif
#pragma unroll
            for (int k = 0; k < 3; k++) r[k][i] = fmaf(p.R[(n * 3 + k) * H + c0 + i], p.ret[k], p.wc[k] * u);
        }
    } else if (!p.emb) {
#pragma unroll
        for (int i = 0; i < 24; i++) r[i / 8][i % 8] = p.R[(n * 3 + i / 8) * H + c0 + i % 8];
    } else {
        const bf16* e = emb_row(p.emb, p.ids[n]) + c0;
#pragma unroll
        for (int i = 0; i < 8; i++) r[0][i] = r[1][i] = r[2][i] = lo(e[i]);
    }
#pragma unroll
    for (int k = 0; k < 3; k++)
#pragma unroll
        for (int i = 0; i < 8; i++) p.R[(n * 3 + k) * H + c0 + i] = r[k][i];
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
        for (int i = 0; i < 8; i++) p.r[a].x[n * H + xperm(c0 + i)] = f2b(v[a][i]);
    }
}
// Latent sum by column owner: 256 of 768 columns of every row (2 cards: 384, c unused), and their share of the row's sum of squares
__global__ void k_pf_lat(const float* a, const float* b, const float* c, const bf16* nw, bf16* x, float* ss, int T) {
    const size_t n = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (n >= (size_t)T) return;
    float q = 0.f;
#pragma unroll
    for (int i = 0; i < LATR_C / 32; i++) {
        const int k = lane * (LATR_C / 32) + i;
#if M5_NG == 3
        const float s = (a[n * LATR_C + k] + b[n * LATR_C + k]) + c[n * LATR_C + k];
#else
        const float s = a[n * LATR_C + k] + b[n * LATR_C + k];
#endif
        q += s * s;
        x[n * LATR_C + xperm(k)] = f2b(s * lo(nw[k]));
    }
    q = wsum(q);
    if (lane == 0) ss[n] = q;
}
