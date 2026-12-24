// MTP drafter: the jobs that only its passes have. Piece of kernels.cuh. Math: x = mtp_linear [norm_e(embedding of the next token); norm_h(head input)], one
// sparse MQA + MoE block on a single residual, mtp_norm, the shared head. The block runs on the jobs of the decode step (step_mtp.cuh).
// A pass has `n` rows, consecutive positions of one sequence: all leave K/V and an index key, the last one becomes a draft.
constexpr int MTPR = 8;            // rows of a pass at most
constexpr int PSTW = 40;           // words of a pass in the table of stamps (PST, step_mtp_stat.cuh)
static_assert(MTPR <= STEP_MAX, "a step gives a slot up to MTPR tokens: raise STEP_MAX (engine.h), the server's run-ahead bound (qe_ahead_tokens)");
constexpr int MXS = 2 * H;         // input of mtp_linear, from row to row
// Rows of a pass as the host gives them, a ring of 8 by step tag. src: row of the main step whose head input is read, -1: that of the pass before. n = 0: one row, the draft
// of the pass before, with the position, token and head input that it left on the card. it, key: as in SmpRow, of the token that the draft stands for (it = 0: greedy)
struct MtpTab { unsigned n, seq, pos[MTPR], tok[MTPR]; int src[MTPR]; float it; u64 key; };
// One row of a pass, whatever the number of rows: a one-row job at row `at`
template <class J> struct One {
    static constexpr int RU = MAXR;
    J j; int at;
    DI void run(int b, int, u64* pr) const { j.run(b, at, pr); }
};
// First launch. Block 0: the rows into the control block, all counters to zero. Then two blocks per row: the halves of the input, normalised and in block FP8
struct MtpBegin {
    Ctl* ctl; const MtpTab* tab; unsigned* sig; int nsig; const bf16* emb;
    const bf16 *x, *hx; const float *ss, *hs;            // head inputs [row][RS] and their sums of squares: of the main step, of the pass before
    const bf16 *ne, *nh; bf16* out; int nr, fq;
    volatile u64* stamp = nullptr;                       // host memory, [tag & 7][PSTW]: card 0 notes when a pass begins (step_mtp_stat.cuh); 0: off
    static constexpr int RU = MAXR;
    static int blocks(int rows) { return 1 + 2 * rows; }   // of 384 threads
    DI void run(int blk, int, u64*) const {
        __shared__ float sq[12];
        const int t = threadIdx.x, lane = t & 31;
        const MtpTab& a = tab[ctl->step & 7u];           // the tag moves in the last launch of a pass (DraftEnd)
        const unsigned n = a.n;
        if (blk == 0) {
            if (stamp && t == 0) stamp[(ctl->step & 7u) * PSTW] = gtimer();
            for (int i = t * 4; i < nsig; i += blockDim.x * 4) *(uint4*)(sig + i) = make_uint4(0, 0, 0, 0);
            if (t < nr) ctl->cnt[t] += 1u;
            if (t < MTPR && n) ctl->pos[t] = a.pos[t], ctl->tok[t] = a.tok[t], ctl->seq[t] = a.seq, ctl->seg[t] = 0, ctl->bad[t] = 0;
            if (t == 0) ctl->smp[0].it = a.it, ctl->smp[0].key = a.key;
            return;
        }
        const int row = (blk - 1) >> 1, half = (blk - 1) & 1;
        const int src = n ? a.src[row] : -1;
        const bf16* in = half ? (src < 0 ? hx : x + src * RS) : emb_row(emb, (int)(n ? a.tok[row] : ctl->tok[0]));
        const bf16* nw = (half ? nh : ne) + t * 8;
        const uint4 z = *(const uint4*)(in + t * 8);
        const unsigned w[4] = {z.x, z.y, z.z, z.w};
        float v[8], q = 0.f;
#pragma unroll
        for (int i = 0; i < 8; i++) v[i] = (i & 1) ? hi(w[i >> 1]) : lo(w[i >> 1]), q += v[i] * v[i];
        q = wsum(q);
        if (lane == 0) sq[t >> 5] = q;
        float f = 1.f;
        if (half) { const float* s = src < 0 ? hs : ss + src * SSS; f = rsqrtf(wsum(s[lane]) / H + 1e-5f); }   // the head input is kept without its RMS factor
        __syncthreads();
        q = 0.f;
#pragma unroll
        for (int i = 0; i < 12; i++) q += sq[i];
        f *= rsqrtf(q * f * f / H + 1e-5f);
        float m = 0.f;
#pragma unroll
        for (int i = 0; i < 8; i++) v[i] *= f * lo(nw[i]), m = fmaxf(m, fabsf(v[i]));
        const float g = fp8_grid(wmax(m, 4));
#pragma unroll
        for (int i = 0; i < 8; i++) out[row * MXS + half * H + t * 8 + i] = f2b(fq ? fpe(v[i], g) : v[i]);
    }
};
// The head of a draft: the 4-bit screen without its bounds. A warp leaves its best row, and the sum of exp(logit) of its rows relative to that one
struct DraftScreen {
    GemvP p; float* sum;
    static constexpr int B = Screen::B;
    DI void run(int blk, int, u64*) const {
        const int lane = threadIdx.x & 31, wi = blk * (blockDim.x >> 5) + (threadIdx.x >> 5), nt = p.rows / 4;
        int t = wi;
        Screen::Buf c, n;
        Screen::load(c, p.w + (u64)t * HT4, lane);
        unsigned x[B * 16];
        float sx[B];
#pragma unroll
        for (int k = 0; k < B * 4; k++) { const uint4 z = ((const uint4*)p.x)[lane * B * 4 + k]; x[4 * k] = z.x, x[4 * k + 1] = z.y, x[4 * k + 2] = z.z, x[4 * k + 3] = z.w; }
#pragma unroll
        for (int b = 0; b < B; b++) {
            sx[b] = 0.f;
#pragma unroll
            for (int i = 16 * b; i < 16 * b + 16; i++) sx[b] += lo(x[i]) + hi(x[i]);
        }
        const float f = rms_scale(p, 0, lane);
        float best = -1e30f, all = 0.f; int bi = 0;
        for (;;) {
            const int nx = t + p.ust;
            const bool more = nx < nt;
            if (more) Screen::load(n, p.w + (u64)nx * HT4, lane);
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
                        for (int i = 0; i < 8; i++) {
                            const unsigned v = ((i < 5 ? w[j] << (19 - 4 * i) : w[j] >> (4 * i - 19)) & 0x00780000u) | 0x3f840000u, xp = x[16 * b + 4 * j + (i >> 1)];
                            d = fmaf(__uint_as_float(v), (i & 1) ? hi(xp) : lo(xp), d);
                        }
                    const unsigned g = u < 2 ? c.g[b].x : c.g[b].y;
                    a += fmaf(-1.5f, sx[b], d) * ((u & 1) ? hi(g) : lo(g));
                }
                s[u] = wsum(a);
            }
            const float old = best;
#pragma unroll
            for (int u = 0; u < 4; u++) if (s[u] > best) best = s[u], bi = 4 * t + u;
            if (best != old) all *= expf(fmaxf((old - best) * f, -80.f));
            all += expf((s[0] - best) * f) + expf((s[1] - best) * f) + expf((s[2] - best) * f) + expf((s[3] - best) * f);
            if (!more) break;
            c = n, t = nx;
        }
        if (lane == 0) ((float2*)p.y)[wi] = make_float2(best, __int_as_float(bi)), sum[wi] = all;
    }
};
// The cheap form: the head on DR directions of the head input (the principal ones of the drafter's outputs, m5_draft.py basis), in 4 bits: an eighth of the bytes. Only the 128
// rows per card that go on to DraftRescore depend on it. Tile of 8 rows: [lane][8 rows] 16 codes each, then [16 groups of 32 columns][8 rows] bf16 scales
constexpr int DR = 512, DT8 = 8 * DR / 2 + 8 * DR / 32 * 2;
struct DraftProj {                                       // z = U h, a direction per warp
    const char* u; const bf16* h; float* z;
    static int blocks(int T) { return (DR + T / 32 - 1) / (T / 32); }
    DI void run(int blk, int, u64*) const {
        const int i = blk * (blockDim.x >> 5) + (threadIdx.x >> 5);
        if (i >= DR) return;
        const float v = dot_bf(u + (size_t)i * H * 2, h, threadIdx.x & 31);
        if ((threadIdx.x & 31) == 0) z[i] = v;
    }
};
struct DraftScreen8 {
    const char* w; const float* z; float2* best; const Ctl* ctl; const unsigned* wc; int wn, rows, ust;
    struct Buf { uint4 c[4]; uint4 s; };
    DI static void load(Buf& q, const char* tp, int lane) {
#pragma unroll
        for (int k = 0; k < 4; k++) q.c[k] = ldcs(tp + (lane * 4 + k) * 16);
        q.s = ldcs(tp + 8 * DR / 2 + (lane >> 1) * 16);
    }
    DI void run(int blk, int, u64*) const {
        const int lane = threadIdx.x & 31, wi = blk * (blockDim.x >> 5) + (threadIdx.x >> 5), nt = (rows + 7) / 8;
        int t = wi;
        Buf c, n;
        load(c, w + (u64)t * DT8, lane);
        wait_count(wc, ctl, wn);
        float x[16], sx = 0.f;
#pragma unroll
        for (int k = 0; k < 4; k++) { const float4 a = ((const float4*)z)[lane * 4 + k]; x[4 * k] = a.x, x[4 * k + 1] = a.y, x[4 * k + 2] = a.z, x[4 * k + 3] = a.w; }
#pragma unroll
        for (int k = 0; k < 16; k++) sx += x[k];
        sx *= -1.5f;
        float b = -1e30f; int bi = 0;
        for (;;) {
            const int nx = t + ust;
            const bool more = nx < nt;
            if (more) load(n, w + (u64)nx * DT8, lane);
            const unsigned sc[4] = {c.s.x, c.s.y, c.s.z, c.s.w};
#pragma unroll
            for (int r = 0; r < 8; r++) {
                const uint4 q = c.c[r >> 1];
                const unsigned v[2] = {r & 1 ? q.z : q.x, r & 1 ? q.w : q.y};
                float d = sx;
#pragma unroll
                for (int k = 0; k < 16; k++) {
                    const unsigned a = v[k >> 3]; const int i = k & 7;
                    d = fmaf(__uint_as_float(((i < 5 ? a << (19 - 4 * i) : a >> (4 * i - 19)) & 0x00780000u) | 0x3f840000u), x[k], d);
                }
                d = wsum(d * ((r & 1) ? hi(sc[r >> 1]) : lo(sc[r >> 1])));
                if (d > b && 8 * t + r < rows) b = d, bi = 8 * t + r;
            }
            if (!more) break;
            c = n, t = nx;
        }
        if (lane == 0) best[wi] = make_float2(b, __int_as_float(bi));
    }
};
// its tiles, from the bf16 head and the directions: a block per row, 512 threads, a warp per group of 32 columns. The step with the smallest squared error of 8
__global__ void k_pack_draft(const bf16* head, const bf16* u, char* dst, int rows) {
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
// The exact logits of the best row of each of DC groups of the screen's warps. A warp per group
constexpr int DC = 128;
struct DraftRescore {
    HeadP p; int nw;                                     // nw: warps of the screen
    static constexpr int blocks = DC / 4;                // of 128 threads
    DI void run(int blk, int, u64*) const {
        const int lane = threadIdx.x & 31, c = blk * 4 + (threadIdx.x >> 5), i = c + DC * lane;
        if (threadIdx.x >= 128) return;
        const float2 v = i < nw ? p.best[i] : make_float2(-1e30f, 0.f);
        float b = v.x; int bi = __float_as_int(v.y);
        max_row(b, bi);
        const float s = dot_bf(p.head + (size_t)bi * H * 2, p.x, lane);
        if (lane == 0) p.sc[c] = make_float2(s, __int_as_float(bi));
    }
};
// A sampled row: the candidates' logits become their draft_score, with the noise that the main step will use for this token; f, the factor of the logits, is then 1
DI bool draft_noise(float2 (&v)[DC / 32], const HeadP& p, int row, float& f) {
    const SmpRow& s = p.ctl->smp[row];
    if (!(s.it > 0.f)) return false;
    const float t = 1.f / s.it;
    const u64 key = s.key;
#pragma unroll
    for (int k = 0; k < DC / 32; k++) v[k].x = draft_score(v[k].x * f, t, key, (unsigned)(p.base + __float_as_int(v[k].y)));
    f = 1.f;
    return true;
}
// Last job of a pass, one block, after DraftRescore: the draft over all cards and its probability (sum = 0: among the rescored rows). Leaves the next pass its row, and moves the step tag
struct DraftEnd {
    HeadP p; const float *sum, *hs; int nw, at;          // nw: warps of the screen; at: the row of the draft in this pass
    volatile u64* stamp = nullptr;
    static constexpr int RU = MAXR;
    DI void run(int, int, u64*) const {
        if (threadIdx.x >= 32) return;
        const int lane = threadIdx.x;
        float2 v0[DC / 32];
#pragma unroll
        for (int k = 0; k < DC / 32; k++) v0[k] = p.sc[lane + 32 * k];
        float f = rsqrtf(wsum(hs[lane]) / H + 1e-5f);
        const bool noisy = draft_noise(v0, p, 0, f);
        float b = v0[0].x; int bi = __float_as_int(v0[0].y);
#pragma unroll
        for (int k = 1; k < DC / 32; k++) if (v0[k].x > b) b = v0[k].x, bi = __float_as_int(v0[k].y);
        max_row(b, bi);
        float all = 0.f;
        if (sum && !noisy)
#pragma unroll 4
            for (int i = lane; i < nw; i += 32) all += sum[i] * expf(fminf((p.best[i].x - b) * f, 20.f));
        else
#pragma unroll
            for (int k = 0; k < DC / 32; k++) all += expf(fmaxf((v0[k].x - b) * f, -80.f));   // over the rescored rows alone, their exact logits
        all = wsum(all);
        if (lane) return;
        bi += p.base, b *= f;
        const unsigned tag = ex_tag(p.e, 0);
        ex_send(p.e, 0, 1, 0, tag, b, __int_as_float(bi), all);
        const float own = b;
        float top = b, oth[NG];
#if M5_NG == 4
        const ExIn in = ex_take(p.e, 0, 1, 0, tag);
#endif
#pragma unroll
        for (int g = 0; g < NG; g++) {
            oth[g] = own;
            if (g == p.e.rank) continue;
#if M5_NG == 4
            const float3 v = ex_of(in, g, p.e.rank);
#elif M5_NG == 1 || M5_NG == 2 || M5_NG == 3
            const float3 v = ex_recv(p.e, 0, 1, 0, tag, g);
#endif
            const int i = __float_as_int(v.y);
            oth[g] = v.x, p.top[g] = v.z;
            if (v.x > top || (v.x == top && i < bi)) top = v.x, bi = i;
        }
        p.top[p.e.rank] = all;
        float z = 0.f;
#pragma unroll
        for (int g = 0; g < NG; g++) z += p.top[g] * expf(fmaxf(oth[g] - top, -80.f));   // in card order: every card finds the same
        const float conf = z >= 1.f ? 1.f / z : z > 0.f ? 1.f : 0.f;                     // a NaN becomes 0
        Ctl& c = *p.ctl;
        const unsigned step = c.step, pos = c.pos[at];
        if (stamp) stamp[(step & 7u) * PSTW + 1] = gtimer();
        if (p.outr) p.outr[step & 7u] = (u64)step << 32 | (u64)(unsigned)(conf * 16383.f) << 18 | (unsigned)(bi & (VOCAB - 1));
        c.tok[0] = (unsigned)(bi & (VOCAB - 1)), c.pos[0] = pos + 1, c.seq[0] = c.seq[at], c.seg[0] = 0, c.bad[0] = 0;
        c.base = step, c.step = step + 1;
    }
};
// ---- passes over rows of many sequences (step_batch.cuh). Rows, positions and tokens come in through RowsIn, every row of a pass becomes a draft
struct MtpSrc { int src[MAXR]; };  // row of the main step whose head input is read; -1 - i: row i of the pass before. A ring of 8 by step tag
// Beside RowsIn in the passes over many sequences: the full passes that a row took part in. A fill pass runs exchange 0 alone, so the tags of the others count full passes only (cnt() in state.cuh)
struct CountFull {
    unsigned* cnt; int nr;                                 // nr: 0 in a fill pass
    static constexpr int RU = MAXR;
    DI void run(int, int, u64*) const { if ((int)threadIdx.x < nr) cnt[threadIdx.x] += 1u; }
};
struct MtpInR {                    // MtpBegin's two blocks per row, of 384 threads
    const Ctl* ctl; const MtpSrc* tab; const bf16* emb; const bf16 *x, *hx; const float *ss, *hs; const bf16 *ne, *nh; bf16* out; int fq;
    volatile u64* stamp = nullptr;
    DI void run(int half, int row, u64*) const {
        __shared__ float sq[12];
        const int t = threadIdx.x, lane = t & 31, src = tab[ctl->step & 7u].src[row], i0 = src < 0 ? -1 - src : src;
        if (stamp && !half && !row && !t) stamp[(ctl->step & 7u) * PSTW] = gtimer();
        const bf16* in = half ? (src < 0 ? hx : x) + (size_t)i0 * RS : emb_row(emb, (int)ctl->tok[row]);
        const bf16* nw = (half ? nh : ne) + t * 8;
        const uint4 z = *(const uint4*)(in + t * 8);
        const unsigned w[4] = {z.x, z.y, z.z, z.w};
        float v[8], q = 0.f;
#pragma unroll
        for (int i = 0; i < 8; i++) v[i] = (i & 1) ? hi(w[i >> 1]) : lo(w[i >> 1]), q += v[i] * v[i];
        q = wsum(q);
        if (lane == 0) sq[t >> 5] = q;
        float f = 1.f;
        if (half) f = rsqrtf(wsum(((src < 0 ? hs : ss) + (size_t)i0 * SSS)[lane]) / H + 1e-5f);
        __syncthreads();
        q = 0.f;
#pragma unroll
        for (int i = 0; i < 12; i++) q += sq[i];
        f *= rsqrtf(q * f * f / H + 1e-5f);
        float m = 0.f;
#pragma unroll
        for (int i = 0; i < 8; i++) v[i] *= f * lo(nw[i]), m = fmaxf(m, fabsf(v[i]));
        const float g = fp8_grid(wmax(m, 4));
#pragma unroll
        for (int i = 0; i < 8; i++) out[row * MXS + half * H + t * 8 + i] = f2b(fq ? fpe(v[i], g) : v[i]);
    }
};
// DraftScreen8 for all rows on one read of its tiles, on tensor cores: a warp takes two tiles of 8 head rows, a lane 8 codes of each group of 32 columns; its inputs, bf16, lie in the same
// order in shared memory
struct DraftScreenR {
    const char* w; const float* z; float2* best; const Ctl* ctl; const unsigned* wc; int wn, rows, nr, nblk;
    static constexpr int RU = MAXR, GR = MAXR / 8, NC = DR / 32;
    DI void run(int blk, int, u64*) const {
        __shared__ uint4 in[GR][NC][32];
        __shared__ float sx[MAXR][NC];
        const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, q = lane & 3, nw = blockDim.x >> 5, wi = blk * nw + warp, nt = (rows + 15) / 16, ng = (nr + 7) / 8;
        auto load = [&](unsigned (&c)[2][NC], unsigned (&s)[2][NC], int t) {
#pragma unroll
            for (int i = 0; i < 2; i++) {
                const bool on = 16 * t + 8 * i < rows;
                const char* tp = w + (u64)(2 * t + i) * DT8;
#pragma unroll
                for (int k = 0; k < NC; k++) {
                    c[i][k] = s[i][k] = 0u;
                    if (on) c[i][k] = __ldcs((const unsigned*)(tp + ((2 * k + (q >> 1)) * 4 + (g >> 1)) * 16) + (g & 1) * 2 + (q & 1)), s[i][k] = __ldcs((const unsigned*)(tp + 8 * DR / 2 + k * 16) + (g >> 1));
                }
            }
        };
        unsigned c[2][NC], sc[2][NC], cn[2][NC], sn[2][NC];
        int t = wi;
        if (t < nt) load(cn, sn, t);
        wait_count(wc, ctl, wn);
#pragma unroll 1
        for (int i = warp; i < ng * NC; i += nw) {       // 8 rows x 32 columns per warp
            const int k = i % NC, r = i / NC * 8 + g;
            const float4 *p = (const float4*)(z + (size_t)min(r, nr - 1) * DR + k * 32 + q * 8), a = p[0], b = p[1];
            const unsigned v[4] = {(unsigned)f2b(a.x) | (unsigned)f2b(a.y) << 16, (unsigned)f2b(a.z) | (unsigned)f2b(a.w) << 16, (unsigned)f2b(b.x) | (unsigned)f2b(b.y) << 16, (unsigned)f2b(b.z) | (unsigned)f2b(b.w) << 16};
            in[i / NC][k][lane] = make_uint4(v[0], v[1], v[2], v[3]);
            float s = 0.f;
#pragma unroll
            for (int j = 0; j < 4; j++) s += lo(v[j]) + hi(v[j]);
            s = wsum(s, 4);
            if (q == 0) sx[r][k] = -1.5f * s;
        }
        __syncthreads();
        float b[GR][2]; int bi[GR][2];
#pragma unroll
        for (int i = 0; i < GR; i++) b[i][0] = b[i][1] = -1e30f, bi[i][0] = bi[i][1] = 0;
#pragma unroll 1
        while (t < nt) {
#pragma unroll
            for (int i = 0; i < 2 * NC; i++) c[i / NC][i % NC] = cn[i / NC][i % NC], sc[i / NC][i % NC] = sn[i / NC][i % NC];
            const int tn = t + nblk * nw;
            if (tn < nt) load(cn, sn, tn);
#pragma unroll 1
            for (int gi = 0; gi < ng; gi++) {
                float r[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
                for (int k = 0; k < NC; k++) {
                    auto pr = [](unsigned w, int s) { return ((s == 0 ? w << 3 : w >> (s - 3)) & 0x78u) | ((s < 16 ? w << (15 - s) : w >> (s - 15)) & 0x780000u) | 0x3f843f84u; };   // codes at bits s, s + 4
                    const unsigned f0[4] = {pr(c[0][k], 0), pr(c[1][k], 0), pr(c[0][k], 8), pr(c[1][k], 8)}, f1[4] = {pr(c[0][k], 16), pr(c[1][k], 16), pr(c[0][k], 24), pr(c[1][k], 24)};
                    const uint4 x = in[gi][k][lane];
                    float a[4] = {0.f, 0.f, 0.f, 0.f};
                    mma_bf(a, f0, x.x, x.y);
                    mma_bf(a, f1, x.z, x.w);
                    const float s0 = (g & 1) ? hi(sc[0][k]) : lo(sc[0][k]), s1 = (g & 1) ? hi(sc[1][k]) : lo(sc[1][k]), x0 = sx[gi * 8 + 2 * q][k], x1 = sx[gi * 8 + 2 * q + 1][k];
                    r[0] += (a[0] + x0) * s0, r[1] += (a[1] + x1) * s0, r[2] += (a[2] + x0) * s1, r[3] += (a[3] + x1) * s1;
                }
#pragma unroll
                for (int i = 0; i < 4; i++) { const int y = 16 * t + g + 8 * (i >> 1); if (y < rows && r[i] > b[gi][i & 1]) b[gi][i & 1] = r[i], bi[gi][i & 1] = y; }
            }
            t = tn;
        }
#pragma unroll 1
        for (int gi = 0; gi < ng; gi++)
#pragma unroll
            for (int j = 0; j < 2; j++) {
                float v = b[gi][j]; int i = bi[gi][j];
#pragma unroll
                for (int o = 16; o > 2; o >>= 1) {
                    const float y = __shfl_xor_sync(0xffffffffu, v, o); const int k = __shfl_xor_sync(0xffffffffu, i, o);
                    if (y > v || (y == v && k < i)) v = y, i = k;
                }
                const int n = gi * 8 + 2 * q + j;
                if (g == 0 && n < nr) best[(size_t)n * HWARPS + wi] = make_float2(v, __int_as_float(i));
            }
    }
};
struct DraftRescoreR {
    HeadP p; int nw;
    static constexpr int blocks = DraftRescore::blocks;
    DI void run(int blk, int row, u64* pr) const {
        HeadP q = p;
        q.best += row * HWARPS, q.x += row * RS, q.sc += row * DC;
        DraftRescore{q, nw}.run(blk, 0, pr);
    }
};
struct DraftEndR {                 // a block per row: the draft over all cards and its probability among the rescored rows
    HeadP p; const float* hs; volatile u64* stamp = nullptr;
    DI void run(int, int row, u64*) const {
        if (threadIdx.x >= 32) return;
        const int lane = threadIdx.x;
        float2 v0[DC / 32];
#pragma unroll
        for (int k = 0; k < DC / 32; k++) v0[k] = p.sc[row * DC + lane + 32 * k];
        float f = rsqrtf(wsum(hs[row * SSS + lane]) / H + 1e-5f);
        draft_noise(v0, p, row, f);
        float b = v0[0].x; int bi = __float_as_int(v0[0].y);
#pragma unroll
        for (int k = 1; k < DC / 32; k++) if (v0[k].x > b) b = v0[k].x, bi = __float_as_int(v0[k].y);
        max_row(b, bi);
        float all = 0.f;
#pragma unroll
        for (int k = 0; k < DC / 32; k++) all += expf(fmaxf((v0[k].x - b) * f, -80.f));
        all = wsum(all);
        if (lane) return;
        bi += p.base, b *= f;
        const unsigned tag = ex_tag(p.e, row);
        ex_send(p.e, row, 1, 0, tag, b, __int_as_float(bi), all);
        float top = b, oth[NG], sum[NG];
#if M5_NG == 4
        const ExIn in = ex_take(p.e, row, 1, 0, tag);
#endif
#pragma unroll
        for (int g = 0; g < NG; g++) {
            oth[g] = b, sum[g] = all;
            if (g == p.e.rank) continue;
#if M5_NG == 4
            const float3 v = ex_of(in, g, p.e.rank);
#elif M5_NG == 1 || M5_NG == 2 || M5_NG == 3
            const float3 v = ex_recv(p.e, row, 1, 0, tag, g);
#endif
            const int i = __float_as_int(v.y);
            oth[g] = v.x, sum[g] = v.z;
            if (v.x > top || (v.x == top && i < bi)) top = v.x, bi = i;
        }
        float z = 0.f;
#pragma unroll
        for (int g = 0; g < NG; g++) z += sum[g] * expf(fmaxf(oth[g] - top, -80.f));
        const float conf = z >= 1.f ? 1.f / z : z > 0.f ? 1.f : 0.f;   // a NaN becomes 0
        const unsigned step = p.ctl->step;
        if (stamp) stamp[(step & 7u) * PSTW + 1 + row] = gtimer();
        if (p.outr) p.outr[(step & 7u) * MAXR + row] = (u64)step << 32 | (u64)(unsigned)(conf * 16383.f) << 18 | (unsigned)(bi & (VOCAB - 1));
    }
};
// Prefill: this card's MTC (3 cards: 2,048, 4: 1,536) input columns of mtp_linear (from c0 on) for the rows of a lane, in fragment layout. h: head inputs in fragment layout. A block per row, 384 threads
__global__ void k_pf_mtp_in(const bf16* emb, const int* ids, const bf16* h, const bf16* ne, const bf16* nh, int c0, int fq, bf16* out) {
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
