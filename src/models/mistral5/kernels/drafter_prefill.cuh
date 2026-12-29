// The drafter's kernels outside of a pass: its cheap head at the load, the inputs of its layer for the rows of a prompt. Piece of kernels_base.cuh; the passes: drafter.cuh.
// its tiles, from the bf16 head and the directions: a block per row, 512 threads, a warp per group of 32 columns. The step with the smallest squared error of 8
template <int = 0> __global__ void k_pack_draft(const bf16* head, const bf16* u, char* dst, int rows) {
    const int r = blockIdx.x, t = threadIdx.x, lane = t & 31, g = t >> 5;
    if (r >= rows) return;
    const bf16 *w = head + (size_t)r * H, *d = u + (size_t)t * H;
    float v = 0.f;
    for (int i = 0; i < H; i += 2) { const unsigned a = *(const unsigned*)(w + i), b = *(const unsigned*)(d + i); v += lo(a) * lo(b) + hi(a) * hi(b); }
    const float m = fmaxf(wmax(fabsf(v)), 1e-12f);
    auto code = [&](float st) { return fminf(fmaxf(floorf(v / st), -8.f), 7.f); };
    float best = 0.f, sc = 0.f;
    for (int c = 0; c < 8; c++) {
        const float z = lo(f2b(m * (2.f - 0.15f * c))), st = z * 0.0625f, e = v - (code(st) + 0.5f) * st, q = wsum(e * e);
        if (c == 0 || q < best) best = q, sc = z;
    }
    unsigned o = (unsigned)((int)code(sc * 0.0625f) + 8) << (4 * (lane & 7));
#pragma unroll
    for (int k = 1; k < 8; k <<= 1) o |= __shfl_xor_sync(0xffffffffu, o, k);
    char* tp = dst + (size_t)(r >> 3) * DT8;
    if ((lane & 7) == 0) ((unsigned*)(tp + (t >> 4) * 64))[(r & 7) * 2 + (lane >> 3 & 1)] = o;
    if (lane == 0) ((bf16*)(tp + 8 * DR / 2 + g * 16))[r & 7] = f2b(sc);
}
// Prefill: this card's MTC (3 cards: 2,048, 4: 1,536) input columns of mtp_linear (from c0 on) for the rows of a lane, in fragment layout. h: head inputs in fragment layout. A block per row, 384 threads
template <int C> __global__ void k_pf_mtp_in(const bf16* emb, const int* ids, const bf16* h, const bf16* ne, const bf16* nh, int c0, int fq, bf16* out) {
    constexpr int MTC = SHAPE<C>.MTC;
    __shared__ float sq[12];
    const size_t n = blockIdx.x;
    const int t = threadIdx.x;
    for (int half = 0; half < 2; half++) {
        if (c0 + MTC <= half * H || c0 >= (half + 1) * H) continue;
        float v[8], q = 0.f, m = 0.f;
        const bf16* e = emb_row(emb, ids[n]) + t * 8;
#pragma unroll
        for (int i = 0; i < 8; i++) v[i] = lo(half ? h[n * H + xperm(t * 8 + i)] : e[i]), q += v[i] * v[i];
        q = wsum(q);
        if ((t & 31) == 0) sq[t >> 5] = q;
        __syncthreads();
        q = 0.f;
#pragma unroll
        for (int i = 0; i < 12; i++) q += sq[i];
        const float f = rsqrtf(q / H + 1e-5f);
#pragma unroll
        for (int i = 0; i < 8; i++) v[i] *= f * lo((half ? nh : ne)[t * 8 + i]), m = fmaxf(m, fabsf(v[i]));
        const float g = fp8_grid(wmax(m, 4));
        const int c = half * H + t * 8 - c0;
#pragma unroll
        for (int i = 0; i < 8; i++) if (c >= 0 && c < MTC) out[n * MTC + xperm(c + i)] = f2b(fq ? fpe(v[i], g) : v[i]);
        __syncthreads();
    }
}
