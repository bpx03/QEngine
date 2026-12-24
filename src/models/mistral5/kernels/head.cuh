// Certified two-stage greedy head. Piece of kernels.cuh.
// 1. Screen: an upper bound of every row's exact logit from a 4-bit copy of the head (step_gemv.cuh). 2. Rescore: 32 groups of warps, each
//    takes the exact bf16 logit of the row with its largest bound. 3. Top: the largest exact logit over the cards. 4. Cand: every row whose
//    bound reaches it gets its exact logit. 5. Finish: best of the cards -> token. The result is the argmax of the bf16 head, ties to the
//    lowest id. Few rows pass 4 (a median of 3 over the cards on generated text); if all do, it is the full head.
constexpr int NCAND = 32, HWARPS = 1024;   // screen table, padded with -1e30. Logits here are without the common norm factor
struct HeadP { Ex e; const float2* best; const float* ub; int base, rows, ncand; const char* head; const bf16* x; float2* sc; float* top; float2* full; Ctl* ctl; const unsigned* forced; int fstr; volatile u64* out; int outn; volatile u64* outr; };   // outr: multi-row steps, {step, bad_at of any card, argmax} of a row
DI void max_row(float& b, int& bi) {   // over the warp: the larger logit, then the lower row
#pragma unroll
    for (int o = 16; o; o >>= 1) {
        const float z = __shfl_xor_sync(0xffffffffu, b, o); const int i = __shfl_xor_sync(0xffffffffu, bi, o);
        if (z > b || (z == b && i < bi)) b = z, bi = i;
    }
}
struct Rescore {   // 8 blocks of 128 threads, one group per warp
    HeadP p;
    static constexpr int blocks = 8;
    DI void run(int blk, int row, u64*) const {
        const int lane = threadIdx.x & 31, c = blk * 4 + (threadIdx.x >> 5);
        if (threadIdx.x >= 128) return;
        const float2 v = p.best[row * HWARPS + c + 32 * lane];
        float b = v.x; int bi = __float_as_int(v.y);
        max_row(b, bi);
        const float s = dot_bf(p.head + (size_t)bi * H * 2, p.x + row * RS, lane);
        if (lane == 0) p.sc[row * NCAND + c] = make_float2(s, __int_as_float(bi));
    }
};
struct Top {       // one block
    HeadP p;
    DI void run(int, int row, u64*) const {
        if (threadIdx.x >= 32) return;
        float b = wmax(p.sc[row * NCAND + threadIdx.x].x);
        if (threadIdx.x) return;
        Ex e = p.e;
        e.idx = 254, e.slot = 1;   // a slot of its own: a fast card may send its Finish word before this one is read
        const unsigned tag = ex_tag(e, row);
        ex_send(e, row, 1, 0, tag, b, 0.f, 0.f);
#if M5_NG == 4
        const ExIn in = ex_take(e, row, 1, 0, tag);
#pragma unroll
        for (int g = 0; g < NG; g++) if (g != e.rank) b = fmaxf(b, ex_of(in, g, e.rank).x);
#elif M5_NG == 1 || M5_NG == 2 || M5_NG == 3
#pragma unroll
        for (int g = 0; g < NG; g++) if (g != e.rank) b = fmaxf(b, ex_recv(e, row, 1, 0, tag, g).x);
#endif
        p.top[row] = b;
    }
};
struct Cand {
    HeadP p;
    DI void run(int blk, int row, u64*) const {
        const int lane = threadIdx.x & 31, wi = blk * (blockDim.x >> 5) + (threadIdx.x >> 5), nw = p.ncand * (blockDim.x >> 5);
        const float top = p.top[row];
        const float4* ub = (const float4*)(p.ub + (size_t)row * HROWS);
        const int known = __float_as_int(p.sc[row * NCAND + lane].y), nt = p.rows / 4;   // rows Rescore has done
        float b = -1e30f; int bi = 0, cnt = 0;
        // rows of nearly the same logit lie together in the head (unused tokens), hundreds at a time: neighbours go to different warps
        for (int q = wi; q < nt; q += nw * 96) {         // a lane looks at 3 x 4 rows, one round of loads
            float4 z[3];
#pragma unroll
            for (int k = 0; k < 3; k++) { const int t = q + (32 * k + lane) * nw; z[k] = t < nt ? ub[t] : make_float4(-1e30f, -1e30f, -1e30f, -1e30f); }
            unsigned on = 0;                             // a NaN counts as passed
#pragma unroll
            for (int k = 0; k < 3; k++) on |= ((unsigned)!(z[k].x < top) | (unsigned)!(z[k].y < top) << 1 | (unsigned)!(z[k].z < top) << 2 | (unsigned)!(z[k].w < top) << 3) << (4 * k);
            for (unsigned any = __ballot_sync(0xffffffffu, on != 0); any; any &= any - 1) {
                const int l = __ffs(any) - 1;
                for (unsigned m = __shfl_sync(0xffffffffu, on, l); m; m &= m - 1) {
                    const int i = __ffs(m) - 1, r = 4 * (q + (32 * (i >> 2) + l) * nw) + (i & 3);
                    if (__any_sync(0xffffffffu, r == known)) continue;
                    cnt++;
                    const float s = dot_bf(p.head + (size_t)r * H * 2, p.x + row * RS, lane);
                    if (s > b || (s == b && r < bi)) b = s, bi = r;
                }
            }
        }
        if (lane == 0) p.full[row * HWARPS + wi] = make_float2(b, __int_as_float(bi));
        if (lane == 0 && cnt) atomicAdd(&p.ctl->head_rows, (u64)cnt);
    }
};
struct Finish {    // one block; the only writer of pos and tok
    HeadP p;
    DI void run(int, int row, u64* pr) const {
        if (threadIdx.x >= 32) return;
        const float2 v0 = p.sc[row * NCAND + threadIdx.x];
        float b = v0.x; int bi = __float_as_int(v0.y);
        for (int i = threadIdx.x; i < p.ncand * (int)(blockDim.x >> 5); i += 32) {
            const float2 v = p.full[row * HWARPS + i];
            const int j = __float_as_int(v.y);
            if (v.x > b || (v.x == b && j < bi)) b = v.x, bi = j;
        }
        max_row(b, bi);
        if (threadIdx.x) return;
        bi += p.base;
        const unsigned tag = ex_tag(p.e, row);
        unsigned bad = p.ctl->bad[row];
        ex_send(p.e, row, 1, 0, tag, b, __int_as_float(bi), __uint_as_float(bad));
        PMARK(pr, 2);
#if M5_NG == 4
        const ExIn in = ex_take(p.e, row, 1, 0, tag);
#endif
#pragma unroll
        for (int g = 0; g < NG; g++) {
            if (g == p.e.rank) continue;
#if M5_NG == 4
            const float3 v = ex_of(in, g, p.e.rank);
#elif M5_NG == 1 || M5_NG == 2 || M5_NG == 3
            const float3 v = ex_recv(p.e, row, 1, 0, tag, g);
#endif
            PMARK(pr, 3 + g);
            const int i = __float_as_int(v.y);
            if (!bad) bad = __float_as_uint(v.z);
            if (v.x > b || (v.x == b && i < bi)) b = v.x, bi = i;
        }
        const unsigned pos = p.ctl->pos[row];
        if (p.outr) p.outr[row] = (u64)p.ctl->step << 32 | bad << BAD_SHIFT | (unsigned)bi;
        p.ctl->tok[row] = pos + 1 < p.ctl->nforce[row] ? p.forced[row * p.fstr + pos + 1] : (unsigned)bi;
        p.ctl->pos[row] = pos + 1;
        if (p.out) p.out[row * p.outn + pos % (unsigned)p.outn] = (u64)(pos + 1) << 32 | bad << BAD_SHIFT | (unsigned)bi;   // host memory: {position + 1, bad_at of any card, argmax}
    }
};
