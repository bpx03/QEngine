// The three residual streams (fp32): write of a sublayer output, normalised reads. Piece of kernels.cuh.
// A record of 16 floats holds 5 consecutive values of the 3 streams (and a pad); one thread owns one record.
// A read leaves x = (weighted sum of the streams) * norm weight in bf16 and the sum of squares as per-warp partials:
// the consumer applies the RMS factor. RD_LN adds the partials of sum x and sum x^2 for the indexer's LayerNorm.
enum { AR_X = 1, AR_W = 2, AR_R1 = 4, AR_R2 = 8, AR_LN = 16 };
struct ReadP { const bf16* nw; bf16* x; float* ss; float c[3]; };
struct Hc {
    static constexpr int NW = (H + ARV - 1) / ARV;    // records; the arrays are padded to 5 * NW = 3,075 values
    DI static void get(const float* R, float (&r)[3][ARV], int w) {
        float t[16];
#pragma unroll
        for (int i = 0; i < 4; i++) { const float4 z = ((const float4*)R)[4 * w + i]; t[4 * i] = z.x, t[4 * i + 1] = z.y, t[4 * i + 2] = z.z, t[4 * i + 3] = z.w; }
#pragma unroll
        for (int k = 0; k < 15; k++) r[k / 5][k % 5] = t[k];
    }
    DI static void put(float* R, const float (&r)[3][ARV], int w) {
#pragma unroll
        for (int i = 0; i < 4; i++) ((float4*)R)[4 * w + i] = make_float4(r[4 * i / 5][4 * i % 5], r[(4 * i + 1) / 5][(4 * i + 1) % 5], r[(4 * i + 2) / 5][(4 * i + 2) % 5], i < 3 ? r[(4 * i + 3) / 5 % 3][(4 * i + 3) % 5] : 0.f);
    }
    DI static void read(const ReadP& p, const float (&r)[3][ARV], int w, int row, bool ln, const Ctl* ctl, unsigned where) {
        float q = 0.f, l1 = 0.f, l2 = 0.f;
        bf16 o[ARV];
#pragma unroll
        for (int j = 0; j < ARV; j++) {
            const float v = p.c[0] * r[0][j] + p.c[1] * r[1][j] + p.c[2] * r[2][j];
            q += v * v;
            o[j] = 0;
            if (w < NW) o[j] = f2b(v * lo(p.nw[ARV * w + j]));
            const float u = lo(o[j]);
            l1 += u, l2 += u * u;
        }
        const bool head = (w & 31) == 0;
        float* ss = p.ss + row * SSS + (w >> 5);
        q = wsum(q);
        if (head) ss[0] = q;
        if (head && !finite_(q)) mark_bad((unsigned*)&ctl->bad[row], where);
        if (ln) {
            l1 = wsum(l1), l2 = wsum(l2);
            if (head) ss[32] = l1, ss[64] = l2;
        }
        if (w < NW)
#pragma unroll
            for (int j = 0; j < ARV; j++) p.x[row * RS + ARV * w + j] = o[j];
    }
};
