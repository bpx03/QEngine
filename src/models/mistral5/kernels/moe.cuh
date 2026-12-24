// Latent all-reduce: sum of the 10 expert partials of this card, all-reduce over the cards (768 values), RMS norm
// (weight applied here, the factor as 8 partials for latent up). The expert GEMVs are Tc<F4> (w1) and Col<F4> (w2). Piece of kernels.cuh.
struct LatP { Ex e; const float* part; const bf16* nw; bf16* x; float* ss; };
struct LatAr {
    LatP p;
    M5_XW_MEMBER                                         // xw: the layer's words of the exchange; this job leaves its start there (moe_tab.cuh)
    static constexpr int threads = LW;
    DI void run(int blk, int row, u64* pr) const {
        const int w = blk * blockDim.x + threadIdx.x;
        if (w >= LW) return;
        const unsigned tag = ex_tag(p.e, row);
#ifdef M5_XTAB_ON
        if (xw && w == 0 && row == 0) xw[5] = (unsigned)gtimer();
        if (xw) {                                         // the lane of a step (moe_tab.cuh): the layer has uses that the processor computes: their parts of the input stand when the host's second ready word does
            const unsigned any = ldv(xw + 9);
            if (any) {
                const u64 t0 = gtimer();
                unsigned served = 0u;                     // requests of this wait: word [10] = the step's tag << 8 | a number from 1 on (an older step's word has another tag)
                for (unsigned it = 0; ldv(xw + 6) != any;) {
                    if (tin && w == 0 && row == 0) {      // the host asks for activations (moe_tab.cuh XTN)
                        const unsigned rq = ldv(xw + 10);
                        if (rq >> 8 == (any & 0xffffffu) && (rq & 255u) != served) {
                            const int n = min((int)ldv(xw + 11), XTN);
                            for (int i = 0; i < n; i++) tout[i] = act2(__uint_as_float(ldv((const unsigned*)tin + i)));
                            __threadfence_system();
                            *(volatile unsigned*)(tout + XTN) = rq, served = rq & 255u;
                        }
                    }
                    if ((++it & 4095u) == 0 && gtimer() - t0 > WAIT_NS) __trap();
                }
            }
        }
#endif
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
#elif M5_NG == 1                                         // the card's own sum is the whole one
            (void)tag;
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
