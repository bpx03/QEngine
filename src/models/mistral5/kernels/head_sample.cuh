// The head of steps with sampled rows: the rule of sample_rule.h with the certified screen. Piece of kernels.cuh. Greedy rows of the same step go through it without noise and get their argmax.
// The noise of a token moves its bound and its exact value alike, so the screen rules out as many rows as in a greedy step, also where the distribution is flat.
//   1. rescore: as in a greedy step; noise: every warp of 41 blocks takes the exact logit of the row with its largest bound + noise
//   2. top: L, the largest exact logit known; P, the largest exact value + noise of a row that min_p would keep against L (w: its logit)
//   3. cand: exact logits of all rows whose bound + noise reaches P; of those that could rule w out (bound above w - ln(min_p)); with top_k or top_p of those above w; with SF_TOP of those above L
//   4. win: the largest exact value + noise over the cards. 5. above: bounds and exact logits over the winner: the largest, mass, number
//   6. end: is the winner in the kept set? If that is not proven, the host takes all logits (HeadAll) and applies the rule itself.
// Exact logits are written over the bounds in `ub`, which is therefore only read past L1 (ldw) here. The logits are sums without the common norm factor; z = sum * f.
struct SmpP { HeadP h; const float* ss; float2* nz; float4 *thr, *win, *cs, *ab; volatile u64* outt; };   // nz [row][NZW]; thr, win [row]; cs, ab [row][HWARPS]; outt: {step, best token} of a row for the host
constexpr int NZB = 41, NZW = NZB * 4, ABB = 41;          // blocks of `noise` (a warp, a row) and of `above`
constexpr int SMP_OPEN = 1 << 23;                          // in the host's word beside the token: not proven, the host decides
constexpr u64 RB4 = RB3 + 2 * NG * 16;                     // receive slots of their own: win, end (2)
DI float head_f(const float* ss, int row, int lane) { return rsqrtf(wsum(ss[row * SSS + lane]) / H + 1e-5f); }
struct SmpV { float f, it, lnp; u64 key; unsigned flags; };
DI SmpV smp_of(const SmpP& p, int row, int lane) {
    const SmpRow& s = p.h.ctl->smp[row];
    const float it = s.it, f = head_f(p.ss, row, lane);
    return {it > 0.f ? f * it : 1.f, it, it > 0.f ? s.lnp : -INFINITY, s.key, it > 0.f ? s.flags : s.flags & SF_TOP};
}
DI float noise(const SmpV& v, int id) { return v.it > 0.f ? gumbel(v.key, (unsigned)id) : 0.f; }
DI void max3(float& b, int& bi, float& d) {                // over the warp: the larger b, then the lower bi; d goes with it
#pragma unroll
    for (int o = 16; o; o >>= 1) {
        const float z = __shfl_xor_sync(0xffffffffu, b, o), y = __shfl_xor_sync(0xffffffffu, d, o); const int i = __shfl_xor_sync(0xffffffffu, bi, o);
        if (z > b || (z == b && i < bi)) b = z, bi = i, d = y;
    }
}
DI float4 ldf4(const float* p) { const uint4 x = ldw(p); return make_float4(__uint_as_float(x.x), __uint_as_float(x.y), __uint_as_float(x.z), __uint_as_float(x.w)); }
struct SRescore {                      // Rescore, and the exact logits become the bounds of their rows
    SmpP p;
    static constexpr int blocks = Rescore::blocks;
    DI void run(int blk, int row, u64*) const {
        const int lane = threadIdx.x & 31, c = blk * 4 + (threadIdx.x >> 5);
        if (threadIdx.x >= 128) return;
        const float2 v = p.h.best[row * HWARPS + c + 32 * lane];
        float b = v.x; int bi = __float_as_int(v.y);
        max_row(b, bi);
        const float s = dot_bf(p.h.head + (size_t)bi * H * 2, p.h.x + row * RS, lane);
        if (lane) return;
        p.h.sc[row * NCAND + c] = make_float2(s, __int_as_float(bi));
        *(volatile float*)((float*)p.h.ub + (size_t)row * HROWS + bi) = s;
    }
};
struct SNoise {
    SmpP p;
    static constexpr int blocks = NZB;
    DI void run(int blk, int row, u64*) const {
        const int lane = threadIdx.x & 31, wi = blk * 4 + (threadIdx.x >> 5), nt = p.h.rows / 4;
        if (threadIdx.x >= 128) return;
        const SmpV v = smp_of(p, row, lane);
        if (!(v.it > 0.f)) { if (lane == 0) p.nz[row * NZW + wi] = make_float2(-1e30f, 0.f); return; }
        const float* ub = p.h.ub + (size_t)row * HROWS;
        float b = -INFINITY; int bi = 0;
        for (int q = wi * 32 + lane; q < nt; q += NZW * 32) {
            const float4 z = ldf4(ub + 4 * q);
            const float w[4] = {z.x, z.y, z.z, z.w};
#pragma unroll
            for (int k = 0; k < 4; k++) { const float x = fmaf(w[k], v.f, noise(v, p.h.base + 4 * q + k)); if (x > b) b = x, bi = 4 * q + k; }
        }
        max_row(b, bi);
        const float s = dot_bf(p.h.head + (size_t)bi * H * 2, p.h.x + row * RS, lane);
        if (lane == 0) {
            p.nz[row * NZW + wi] = make_float2(s, __int_as_float(bi));
            *(volatile float*)((float*)p.h.ub + (size_t)row * HROWS + bi) = s;
        }
    }
};
struct STop {                          // one block
    SmpP p;
    DI void run(int, int row, u64*) const {
        if (threadIdx.x >= 32) return;
        const int lane = threadIdx.x;
        const SmpV v = smp_of(p, row, lane);
        float2 e[1 + (NZW + 31) / 32];
        e[0] = p.h.sc[row * NCAND + lane];
#pragma unroll
        for (int k = 0; k < (NZW + 31) / 32; k++) e[1 + k] = lane + 32 * k < NZW ? p.nz[row * NZW + lane + 32 * k] : make_float2(-1e30f, 0.f);
        float L = e[0].x;
#pragma unroll
        for (int k = 1; k < 1 + (NZW + 31) / 32; k++) L = fmaxf(L, e[k].x);
        L = wmax(L);
        float b = -INFINITY, d = -1e30f; int bi = 0;
#pragma unroll
        for (int k = 0; k < 1 + (NZW + 31) / 32; k++) {
            const int i = __float_as_int(e[k].y);
            const float x = fmaf(e[k].x, v.f, noise(v, p.h.base + i));
            if (e[k].x * v.f >= fmaf(L, v.f, v.lnp) && (x > b || (x == b && i < bi))) b = x, bi = i, d = e[k].x;
        }
        max3(b, bi, d);
        if (lane) return;
        Ex x = p.h.e;
        x.idx = 254, x.slot = 1;
        const unsigned tag = ex_tag(x, row);
        ex_send(x, row, 1, 0, tag, L, b, d);
        float3 g[NG];
#if M5_NG == 4
        const ExIn in = ex_take(x, row, 1, 0, tag);
#pragma unroll
        for (int q = 0; q < NG; q++) g[q] = q == x.rank ? make_float3(L, b, d) : ex_of(in, q, x.rank);
        L = fmaxf(fmaxf(g[0].x, g[1].x), fmaxf(g[2].x, g[3].x));
#elif M5_NG == 1 || M5_NG == 2 || M5_NG == 3
#pragma unroll
        for (int q = 0; q < NG; q++) { g[q] = q == x.rank ? make_float3(L, b, d) : ex_recv(x, row, 1, 0, tag, q); }
#if M5_NG == 3
        L = fmaxf(fmaxf(g[0].x, g[1].x), g[2].x);
#elif M5_NG == 2
        L = fmaxf(g[0].x, g[1].x);
#elif M5_NG == 1
        L = g[0].x;
#endif
#endif
        float P = -INFINITY, w = L;
#pragma unroll
        for (int q = 0; q < NG; q++) if (g[q].z * v.f >= fmaf(L, v.f, v.lnp) && g[q].y > P) P = g[q].y, w = g[q].z;
        p.thr[row] = make_float4(L, P, w, 0.f);
    }
};
struct SCand {
    SmpP p;
    DI void run(int blk, int row, u64*) const {
        const int lane = threadIdx.x & 31, wi = blk * (blockDim.x >> 5) + (threadIdx.x >> 5), nw = p.h.ncand * (blockDim.x >> 5), nt = p.h.rows / 4;
        const SmpV v = smp_of(p, row, lane);
        const float4 t = p.thr[row];
        float* ub = (float*)p.h.ub + (size_t)row * HROWS;
        const float zmin = fmaf(t.x, v.f, v.lnp), zout = t.z * v.f - v.lnp, zabove = (v.flags & (SF_TOPK | SF_TOPP)) ? t.z * v.f : INFINITY, top = (v.flags & SF_TOP) ? t.x : INFINITY;
        auto on1 = [&](float u, int r) {                 // a NaN counts as passed
            const float z = u * v.f;
            return (!(z < zmin) && !(fmaf(u, v.f, noise(v, p.h.base + r)) < t.y)) || z > zout || z > zabove || u >= top;
        };
        float b = -INFINITY, d = -1e30f, mass = 0.f; int bi = 0, cnt = 0;
        for (int q = wi; q < nt; q += nw * 96) {         // as Cand
            unsigned on = 0;
            float4 z[3];
#pragma unroll
            for (int k = 0; k < 3; k++) { const int t4 = q + (32 * k + lane) * nw; z[k] = t4 < nt ? ldf4(ub + 4 * t4) : make_float4(-1e30f, -1e30f, -1e30f, -1e30f); }
#pragma unroll 1
            for (int k = 0; k < 3; k++) {
                const int r = 4 * (q + (32 * k + lane) * nw);
                if (r < 4 * nt) on |= ((unsigned)on1(z[k].x, r) | (unsigned)on1(z[k].y, r + 1) << 1 | (unsigned)on1(z[k].z, r + 2) << 2 | (unsigned)on1(z[k].w, r + 3) << 3) << (4 * k);
            }
            for (unsigned any = __ballot_sync(0xffffffffu, on != 0); any; any &= any - 1) {
                const int l = __ffs(any) - 1;
                for (unsigned m = __shfl_sync(0xffffffffu, on, l); m; m &= m - 1) {
                    const int i = __ffs(m) - 1, r = 4 * (q + (32 * (i >> 2) + l) * nw) + (i & 3);
                    cnt++;
                    const float s = dot_bf(p.h.head + (size_t)r * H * 2, p.h.x + row * RS, lane);
                    if (lane == 0) *(volatile float*)(ub + r) = s;
                    const float x = fmaf(s, v.f, noise(v, p.h.base + r));
                    if (!(s * v.f < zmin) && (x > b || (x == b && r < bi))) b = x, bi = r, d = s;
                    if (v.flags & SF_TOPP) mass += expf(fminf((s - t.x) * v.f, 80.f));
                }
            }
        }
        if (lane == 0) p.cs[row * HWARPS + wi] = make_float4(b, __int_as_float(bi), d, mass);
        if (lane == 0 && cnt) atomicAdd(&p.h.ctl->head_rows, (u64)cnt);
    }
};
struct SWin {                          // one block
    SmpP p;
    DI void run(int, int row, u64*) const {
        if (threadIdx.x >= 32) return;
        const int lane = threadIdx.x;
        float b = -INFINITY, d = -1e30f, mass = 0.f; int bi = 0;
        for (int i = lane; i < p.h.ncand * (int)(blockDim.x >> 5); i += 32) {
            const float4 v = p.cs[row * HWARPS + i];
            const int j = __float_as_int(v.y);
            mass += v.w;
            if (v.x > b || (v.x == b && j < bi)) b = v.x, bi = j, d = v.z;
        }
        max3(b, bi, d), mass = wsum(mass);
        if (lane) return;
        Ex x = p.h.e;
        for (int g = 0; g < NG; g++) x.wr[g] += RB4 - RB3;
        x.rd += RB4 - RB3, x.idx = 253, x.slot = 0;
        const unsigned tag = ex_tag(x, row);
        bi += p.h.base;
        ex_send(x, row, 1, 0, tag, b, __int_as_float(bi), d);
#if M5_NG == 4
        const ExIn in = ex_take(x, row, 1, 0, tag);
#endif
#pragma unroll
        for (int g = 0; g < NG; g++) {
            if (g == x.rank) continue;
#if M5_NG == 4
            const float3 v = ex_of(in, g, x.rank);
#elif M5_NG == 1 || M5_NG == 2 || M5_NG == 3
            const float3 v = ex_recv(x, row, 1, 0, tag, g);
#endif
            const int i = __float_as_int(v.y);
            if (v.x > b || (v.x == b && i < bi)) b = v.x, bi = i, d = v.z;
        }
        p.win[row] = make_float4(b, __int_as_float(bi), d, mass);
    }
};
struct SAbove {
    SmpP p;
    static constexpr int blocks = ABB;
    DI void run(int blk, int row, u64*) const {
        if (threadIdx.x >= 128) return;
        const int lane = threadIdx.x & 31, wi = blk * 4 + (threadIdx.x >> 5), nt = p.h.rows / 4;
        const SmpV v = smp_of(p, row, lane);
        const float4 w = p.win[row];
        const float L = p.thr[row].x;
        const float* ub = p.h.ub + (size_t)row * HROWS;
        float b = -INFINITY, mass = 0.f; int bi = 0, n = 0;
        for (int q = wi * 32 + lane; q < nt; q += ABB * 128) {
            const float4 z = ldf4(ub + 4 * q);
            const float u[4] = {z.x, z.y, z.z, z.w};
#pragma unroll
            for (int k = 0; k < 4; k++) {
                if (u[k] > b) b = u[k], bi = 4 * q + k;
                if (u[k] > w.z) n++, mass += expf(fminf((u[k] - L) * v.f, 80.f));
            }
        }
        max_row(b, bi), mass = wsum(mass);
#pragma unroll
        for (int o = 16; o; o >>= 1) n += __shfl_xor_sync(0xffffffffu, n, o);
        if (lane == 0) p.ab[row * HWARPS + wi] = make_float4(b, __int_as_float(bi), mass, __int_as_float(n));
    }
};
struct SEnd {                          // one block; the only writer of pos and tok
    SmpP p;
    DI void run(int, int row, u64*) const {
        if (threadIdx.x >= 32) return;
        const int lane = threadIdx.x;
        const SmpV v = smp_of(p, row, lane);
        float b = -INFINITY, mass = 0.f; int bi = 0, n = 0;
        for (int i = lane; i < ABB * 4; i += 32) {
            const float4 q = p.ab[row * HWARPS + i];
            const int j = __float_as_int(q.y);
            mass += q.z, n += __float_as_int(q.w);
            if (q.x > b || (q.x == b && j < bi)) b = q.x, bi = j;
        }
        max_row(b, bi), mass = wsum(mass);
#pragma unroll
        for (int o = 16; o; o >>= 1) n += __shfl_xor_sync(0xffffffffu, n, o);
        if (lane) return;
        const float4 w = p.win[row];
        const SmpRow& s = p.h.ctl->smp[row];
        const float L = p.thr[row].x;
        float known = w.w;
        unsigned bad = p.h.ctl->bad[row];
        bi += p.h.base;
        Ex x = p.h.e;
        for (int g = 0; g < NG; g++) x.wr[g] += RB4 - RB3;
        x.rd += RB4 - RB3, x.idx = 252, x.slot = 1;
        const unsigned tag = ex_tag(x, row);
        ex_send(x, row, 1, 0, tag, b, __int_as_float(bi), __uint_as_float(bad));
        x.slot = 2;
        ex_send(x, row, 1, 0, tag, mass, __int_as_float(n), known);
#if M5_NG == 4
        x.slot = 1;
        const ExIn in1 = ex_take(x, row, 1, 0, tag);
        x.slot = 2;
        const ExIn in2 = ex_take(x, row, 1, 0, tag);
#endif
#pragma unroll
        for (int g = 0; g < NG; g++) {
            if (g == x.rank) continue;
#if M5_NG == 4
            const float3 a = ex_of(in1, g, x.rank), c = ex_of(in2, g, x.rank);
#elif M5_NG == 1 || M5_NG == 2 || M5_NG == 3
            x.slot = 1;
            const float3 a = ex_recv(x, row, 1, 0, tag, g);
            x.slot = 2;
            const float3 c = ex_recv(x, row, 1, 0, tag, g);
#endif
            const int i = __float_as_int(a.y);
            if (!bad) bad = __float_as_uint(a.z);
            if (a.x > b || (a.x == b && i < bi)) b = a.x, bi = i;
            mass += c.x, n += __float_as_int(c.y), known += c.z;
        }
        // proven: no row can lie so high that min_p drops the winner; fewer than top_k rows above it; less than top_p of the mass above it (bounds stand for what is not known exactly)
        const float zw = w.z * v.f;
        bool sure = zw >= fmaf(b, v.f, v.lnp);
        if (v.flags & SF_TOPK) sure = sure && n < s.top_k;
        if (v.flags & SF_TOPP) {
            const float own = expf(fminf((w.z - L) * v.f, 80.f));
            sure = sure && mass * 1.0001f < s.top_p * ((v.flags & SF_TOPK) ? mass + own : fmaxf(known, own));
        }
        const unsigned tok = (unsigned)__float_as_int(w.y), pos = p.h.ctl->pos[row], lo = bad << BAD_SHIFT | (sure ? 0u : (unsigned)SMP_OPEN) | (tok & (VOCAB - 1));
        if (p.outt) p.outt[row] = (u64)p.h.ctl->step << 32 | (unsigned)bi;
        if (p.h.outr) p.h.outr[row] = (u64)p.h.ctl->step << 32 | lo;
        p.h.ctl->tok[row] = tok, p.h.ctl->pos[row] = pos + 1;
    }
};
// All exact logits of a row of the last step for the host, with the factor of z in front of the temperature: a launch of its own, for rows that are not proven and for masks
__global__ void k_head_all(const char* head, const bf16* x, const float* ss, int rows, float* out) {
    const int lane = threadIdx.x & 31, nw = gridDim.x * (blockDim.x >> 5), wi = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (wi == 0) { const float f = head_f(ss, 0, lane); if (lane == 0) out[HROWS] = f; }
    for (int r = wi; r < rows; r += nw) {
        const float s = dot_bf<12>(head + (size_t)r * H * 2, x, lane);
        if (lane == 0) out[r] = s;
    }
}
