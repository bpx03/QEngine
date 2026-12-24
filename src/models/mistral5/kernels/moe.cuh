// Latent all-reduce: sum of the 10 expert partials of this card, all-reduce over the cards (768 values), RMS norm
// (weight applied here, the factor as 8 partials for latent up). The expert GEMVs are Tc<F4> (w1) and Col<F4> (w2). Piece of kernels.cuh.
struct LatP { Ex e; const float* part; const bf16* nw; bf16* x; float* ss; };
struct LatAr {
    LatP p;
    static constexpr int threads = LW;
    DI void run(int blk, int row, u64* pr) const {
        const int w = blk * blockDim.x + threadIdx.x;
        if (w >= LW) return;
        const unsigned tag = ex_tag(p.e, row);
        const float* part = p.part + row * W2S;
        float a[3] = {0.f, 0.f, 0.f}, nw[3];
#pragma unroll
        for (int j = 0; j < 3; j++) nw[j] = lo(p.nw[3 * w + j]);   // beside the GEMVs' weights a trip of its own at the end takes 1 to 2 us
#pragma unroll
        for (int e = 0; e < TOPK; e++)
#pragma unroll
            for (int j = 0; j < 3; j++) a[j] += part[e * LAT + 3 * w + j];
        ex_send(p.e, row, LW, w, tag, a[0], a[1], a[2]);
        PMARK(pr, 2);
        float s[3] = {0.f, 0.f, 0.f};
#if M5_NG == 4
        const ExIn in = ex_take(p.e, row, LW, w, tag);
#endif
#pragma unroll
        for (int g = 0; g < NG; g++) {
            float3 v = make_float3(a[0], a[1], a[2]);
#if M5_NG == 4
            if (g != p.e.rank) v = ex_of(in, g, p.e.rank);
#elif M5_NG == 2 || M5_NG == 3
            if (g != p.e.rank) v = ex_recv(p.e, row, LW, w, tag, g);
#endif
            PMARK(pr, 3 + g);
            s[0] += v.x, s[1] += v.y, s[2] += v.z;
        }
        const float q = wsum(s[0] * s[0] + s[1] * s[1] + s[2] * s[2]);
        if ((w & 31) == 0) p.ss[row * SSS + (w >> 5)] = q;
#pragma unroll
        for (int j = 0; j < 3; j++) p.x[row * LAT + 3 * w + j] = f2b(s[j] * nw[j]);
    }
};
