// Scalar GEMVs: bf16 rows, the INT8 head screen. Piece of kernels.cuh.
struct GemvP {
    const char* w; const bf16* x; const float* ssp; void* y;
    const int* ids; const float* ew; u64 estride;     // experts: ids, weights folded into the activation, bytes per expert
    float* hist; const float4* cw; const Ctl* ctl;    // conv epilogue: ring of raw projections, taps (current token first)
    int g; u64 ss;                                    // the ring of a sequence: hist + Ctl::st[g][sequence] * ss
    const bf16 *lnw, *lnb;                            // IN_LN: weight and bias
    int rows, nb, ust, rpe, xstride, nconv, xr, yr;   // xr, yr: elements between two rows of the step
    float ssn; int fq, nr;                                // fq: dynamic FP8 rounding on; nr: rows of the step
};
DI float rms_scale(const GemvP& p, int row, int lane) { return rsqrtf(wsum(p.ssp[row * SSS + lane]) * p.ssn + 1e-5f); }
DI float act2(float s) { const float a = fmaxf(0.f, 16.f * tanhf(s * 0.0625f)); return a * a; }
// the activation of a w1 row as w2 reads it: expert weight folded in (bf16), or 4 significant bits (w2 adds the FP8 grid)
DI bf16 act_out(const GemvP& p, float s, int r, int row) {
    float a = act2(s);
    if (p.ew) a *= p.ew[row * ISS + r / p.rpe];
    else if (p.fq) a = r4(a);
    return f2b(a);
}

// bf16 matrix, a row over G lanes B blocks of 32 values per lane, UU rows per lane at once; one launch unit per warp
template <int G, int B, int UU> struct BfG {
    GemvP p;
    static constexpr int rpu = UU * 32 / G;           // rows per warp
    DI void run(int blk, int row, u64*) const {
        const int lane = threadIdx.x & 31, pos = lane & (G - 1), rg = lane / G;
        const int r0 = (blk * (blockDim.x >> 5) + (threadIdx.x >> 5)) * rpu + rg;
        if (r0 - rg >= p.rows) return;
        constexpr int CR = 32 / G;
        uint4 v[UU][B * 4], xr[B * 4];
#pragma unroll
        for (int u = 0; u < UU; u++)
#pragma unroll
            for (int k = 0; k < B * 4; k++) v[u][k] = ldcs(p.w + (size_t)(r0 + u * CR) * p.nb * 64 + (pos * B * 4 + k) * 16);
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
};
// exact dot product of a bf16 row of 3,072 (two halves of 6 words per lane): few registers
DI float dot_bf(const char* w, const bf16* xb, int lane) {
    const char *a0 = w + lane * 192, *x0 = (const char*)xb + lane * 192;
    float s = 0.f;
#pragma unroll 1
    for (int h = 0; h < 2; h++) {
        uint4 a[6], b[6];
#pragma unroll
        for (int k = 0; k < 6; k++) a[k] = ldcs(a0 + (6 * h + k) * 16), b[k] = *(const uint4*)(x0 + (6 * h + k) * 16);
#pragma unroll
        for (int k = 0; k < 6; k++)
            s += ((lo(a[k].x) * lo(b[k].x) + hi(a[k].x) * hi(b[k].x)) + (lo(a[k].y) * lo(b[k].y) + hi(a[k].y) * hi(b[k].y))) + ((lo(a[k].z) * lo(b[k].z) + hi(a[k].z) * hi(b[k].z)) + (lo(a[k].w) * lo(b[k].w) + hi(a[k].w) * hi(b[k].w)));
    }
    return wsum(s);
}
// one row per warp: the launches it shares with 384-thread jobs keep two blocks per SM
struct BfRow {
    GemvP p;
    static constexpr int rpu = 1;
    DI void run(int blk, int row, u64*) const {
        const int lane = threadIdx.x & 31, r = blk * (blockDim.x >> 5) + (threadIdx.x >> 5);
        if (r >= p.rows) return;
        const float s = dot_bf(p.w + (size_t)r * H * 2, p.x + row * p.xr, lane) * rms_scale(p, row, lane);
        if (lane == 0) ((float*)p.y)[row * p.yr + r] = s;
    }
};

// Head screen: the rows of 3,072 in 4 bits, in row order; a lane holds 3 blocks of 32 values. A tile is 4 rows of codes, 24 groups of
// 4 bf16 scales, then per row the bound of k_pack_head4. A warp takes every ust-th tile (the next tile's loads are issued
// before the current arithmetic) and writes for every row an upper bound of its exact logit (without the common norm factor):
// screened sum + bound * |x| (Cauchy-Schwarz). It also keeps the row with the largest bound.
constexpr int HT4 = 4 * H / 2 + 24 * 8 + 32;             // bytes of a tile
constexpr int HROWS = NG == 3 ? 87384 : 131072;                             // stride of the bounds: the most rows of a card
struct Screen {
    GemvP p; float* ub;
    static constexpr int B = 3;
    struct Buf { uint4 v[4][B]; uint2 g[B]; float4 e; };
    DI static void load(Buf& q, const char* tp, int lane) {
#pragma unroll
        for (int u = 0; u < 4; u++)
#pragma unroll
            for (int k = 0; k < B; k++) q.v[u][k] = ldcs(tp + u * (H / 2) + (lane * B + k) * 16);
#pragma unroll
        for (int b = 0; b < B; b++) q.g[b] = __ldcs((const uint2*)(tp + 2 * H) + ((lane * B + b) >> 2));
        q.e = __ldcs((const float4*)(tp + 2 * H + 192));
    }
    DI void run(int blk, int row, u64*) const {
        const int lane = threadIdx.x & 31, wi = blk * (blockDim.x >> 5) + (threadIdx.x >> 5), nt = p.rows / 4;
        int t = wi;
        Buf c, n;
        load(c, p.w + (u64)t * HT4, lane);
        unsigned x[B * 16];   // pairs of bf16 values
        float sx[B], xx = 0.f;
#pragma unroll
        for (int k = 0; k < B * 4; k++) { const uint4 z = ((const uint4*)(p.x + row * p.xr))[lane * B * 4 + k]; x[4 * k] = z.x, x[4 * k + 1] = z.y, x[4 * k + 2] = z.z, x[4 * k + 3] = z.w; }
#pragma unroll
        for (int b = 0; b < B; b++) {
            sx[b] = 0.f;
#pragma unroll
            for (int i = 16 * b; i < 16 * b + 16; i++) sx[b] += lo(x[i]) + hi(x[i]), xx += lo(x[i]) * lo(x[i]) + hi(x[i]) * hi(x[i]);
        }
        xx = sqrtf(wsum(xx));
        float best = -1e30f; int bi = 0;
        for (;;) {
            const int nx = t + p.ust;
            const bool more = nx < nt;
            if (more) load(n, p.w + (u64)nx * HT4, lane);
            float s[4];
#pragma unroll
            for (int u = 0; u < 4; u++) {
                float a = 0.f;
#pragma unroll
                for (int b = 0; b < B; b++) {
                    const uint4 z = c.v[u][b];
                    const unsigned w[4] = {z.x, z.y, z.z, z.w};
                    float d = 0.f;
#pragma unroll
                    for (int j = 0; j < 4; j++)
#pragma unroll
                        for (int i = 0; i < 8; i++) {    // code q as 1 + (q + 0.5) / 16; the 1.5 * sum(x) is taken back below
                            const unsigned v = ((i < 5 ? w[j] << (19 - 4 * i) : w[j] >> (4 * i - 19)) & 0x00780000u) | 0x3f840000u, xp = x[16 * b + 4 * j + (i >> 1)];
                            d = fmaf(__uint_as_float(v), (i & 1) ? hi(xp) : lo(xp), d);
                        }
                    const unsigned g = u < 2 ? c.g[b].x : c.g[b].y;
                    a += fmaf(-1.5f, sx[b], d) * ((u & 1) ? hi(g) : lo(g));
                }
                s[u] = wsum(a);
            }
            s[0] += c.e.x * xx, s[1] += c.e.y * xx, s[2] += c.e.z * xx, s[3] += c.e.w * xx;
            if (lane == 0) ((float4*)(ub + (size_t)row * HROWS))[t] = make_float4(s[0], s[1], s[2], s[3]);
#pragma unroll
            for (int u = 0; u < 4; u++) if (s[u] > best) best = s[u], bi = 4 * t + u;
            if (!more) break;
            c = n, t = nx;
        }
        if (lane == 0) ((float2*)p.y)[row * p.yr + wi] = make_float2(best, __int_as_float(bi));
    }
};
