// Router: gather the cards' router rows and latents, top 10 of 512, expert weights. Piece of kernels.cuh.
// Selection by sigmoid(logit) + bias, weights sigmoid / sum * 3.16 without the bias. The key is taken in fixed point: 23
// bits over the model's key range (2.4e-7 steps) and the index below them, so ties go to the lowest id. One block.
struct GatherP { Ex e; const float* y; const float* bias; bf16* lat; int* ids; float* ew; float kmin, kscale; M5_GX_MEMBER M5_PROMO_MEMBER };
template <bool HALF = false, int POOL = 6320> struct Gather {   // HALF: the latents in fp16 and fragment order, as ExS reads them
    GatherP p; int part = 0;                             // 0 all, 1 sends the card's words only, 2 takes the words in and selects: a later launch, beside other work
    KeepOf kp{};                                         // steps of one row: numbers for w1 (moe_keep.cuh); of several: UnionJ
    M5_TAB_MEMBER                                        // tb: steps of one row: the places of w1 and w2 (moe_tab.cuh); of several: UnionJ
    DI void run(int, int row, u64* pr) const {
        struct Sm { float4 cand[64]; float sc[(GW + 1) * NG * 3]; int id10[16]; };   // cand: 10 keys per warp
        static_assert(sizeof(Sm) <= POOL);
        Sm& sm = *(Sm*)shared_pool<POOL>();
        float4* cand = sm.cand; float* sc = sm.sc; int* id10 = sm.id10;
        const int t = threadIdx.x, lane = t & 31, warp = t >> 5, T = blockDim.x < 256 ? 128 : 256, n = NEXP / T;   // 2 or 4 scores per thread
        if (t >= T) return;
        const unsigned tag = ex_tag(p.e, row);
        float a[2][3], bias[4];
#pragma unroll
        for (int i = 0; i < 4; i++) bias[i] = i < n ? p.bias[n * t + i] : 0.f;   // beside a GEMV a trip to memory is long
#if M5_NG == 2                                           // experts that changed places (moe_promote.cuh): ties go by their first numbers
        int tie[4];
#pragma unroll
        for (int i = 0; i < 4; i++) tie[i] = i >= n ? 0 : p.tie ? p.tie[n * t + i] : n * t + i;
#endif
#if M5_NG == 1                                           // one card: the row of yrd is whole (512 router rows, 768 latents), nothing travels; part 1 has no work
        (void)tag, (void)a;
        if (part == 1) return;
        PMARK(pr, 2);
#pragma unroll
        for (int i = 0; i < 4; i++) if (i < n) sc[n * t + i] = p.y[row * RDS + n * t + i];
#pragma unroll
        for (int i = 0; i < LAT / 128; i++) {
            const int o = t + i * T;
            if (o < LAT) {
                const float f = p.y[row * RDS + RTRM + o];
                p.lat[row * LAT + (HALF ? frag32(o) : o)] = f2b(f);   // (HALF: put on the grid and into fp16 below)
                if (!HALF && p.xl) p.xl[row * LAT + o] = f2b(f);      // the host's copy: the w1 job puts its input on the grid itself, and so does the lane
            }
        }
#elif M5_NG == 2 || M5_NG == 3 || M5_NG == 4
#pragma unroll
        for (int q = 0; q < 2; q++) {
            const int w = t + q * T;
            if (w >= GW) continue;
#pragma unroll
            for (int j = 0; j < 3; j++) a[q][j] = p.y[row * RDS + 3 * w + j];
            if (part != 2) ex_send(p.e, row, GW, w, tag, a[q][0], a[q][1], a[q][2]);
        }
        if (part == 1) return;
        PMARK(pr, 2);
        static_assert(GW <= 256, "two words a thread");
        constexpr int NP = ng_pick(1, 2, 2, 3);             // peers (2 cards: one of the two places is not used)
        constexpr bool TOG = HALF || NG == 4;            // all polls in flight together
        uint4 in[2][NP];
        if (TOG) {
            const char* rd = p.e.rd + row * RBT + (size_t)p.e.slot * NG * GW * 16 + t * 16;
            auto ok = [&](const uint4& z) { return z.w == tag; };
            const bool two = t + T < GW;
#if M5_NG == 3
            const char *p0 = rd + peer(p.e.rank, 0) * GW * 16, *p1 = rd + peer(p.e.rank, 1) * GW * 16;
            if (two) in[1][0] = ldw(p0 + T * 16), in[1][1] = ldw(p1 + T * 16);
            if (t < GW) poll2(in[0][0], in[0][1], p0, p1, ok);
            if (two && !(ok(in[1][0]) && ok(in[1][1]))) poll2(in[1][0], in[1][1], p0 + T * 16, p1 + T * 16, ok);
#elif M5_NG == 4                                         // every block of this job has at least 128 threads: one word a thread
            static_assert(GW <= 128);
            if (t < GW) polln<3>(in[0], {rd + peer(p.e.rank, 0) * GW * 16, rd + peer(p.e.rank, 1) * GW * 16, rd + peer(p.e.rank, 2) * GW * 16}, ok);
            (void)two;
#elif M5_NG == 2
            const char* p0 = rd + peer(p.e.rank, 0) * GW * 16;
            if (two) in[1][0] = ldw(p0 + T * 16);
            if (t < GW) poll1(in[0][0], p0, ok);
            if (two && !ok(in[1][0])) poll1(in[1][0], p0 + T * 16, ok);
#endif
        }
        for (int q = 0; q < 2; q++) {
            const int w = t + q * T;
            if (w >= GW) continue;
#pragma unroll
            for (int g = 0; g < NG; g++) {
                float3 v = make_float3(a[q][0], a[q][1], a[q][2]);
#if M5_NG == 4
                if (TOG && g != p.e.rank) { const uint4 z = of_card(in[q], g, p.e.rank); v = make_float3(__uint_as_float(z.x), __uint_as_float(z.y), __uint_as_float(z.z)); }
#elif M5_NG == 2 || M5_NG == 3
                if (HALF && g != p.e.rank) { const uint4 z = in[q][g == peer(p.e.rank, 0) ? 0 : 1]; v = make_float3(__uint_as_float(z.x), __uint_as_float(z.y), __uint_as_float(z.z)); }
#endif
                else if (g != p.e.rank) v = ex_recv(p.e, row, GW, w, tag, g);
                PMARK(pr, 3 + g);
                const float f[3] = {v.x, v.y, v.z};
#pragma unroll
                for (int j = 0; j < 3; j++) {
#if M5_NG == 3
                    const int r = 3 * w + j, nr = g == 2 ? 168 : 172;   // rank g: nr router rows, 256 latents
                    if (r < nr) sc[g * 172 + r] = f[j];
                    else if (r < nr + 256) { const int o = g * 256 + r - nr;
#elif M5_NG == 2 || M5_NG == 4
                    static_assert(EVEN);
                    const int r = 3 * w + j, nr = RTRM;                  // rank g: 256 router rows, 384 latents; 4 cards: 128, 192
                    if (r < nr) sc[g * RTRM + r] = f[j];
                    else if (r < nr + LATR_C) { const int o = g * LATR_C + r - nr;
#endif
                    p.lat[row * LAT + (HALF ? frag32(o) : o)] = HALF ? (bf16)h16(lo(f2b(f[j]))) : f2b(f[j]); }
                }
            }
        }
#endif
        __syncthreads();
        if constexpr (HALF && GRID14) {                  // a block of 32 latents a warp: on the fine grid of its largest (step_gemv.cuh), then fp16 as ExS reads it; the same value in bf16 by column for the host
            for (int b = warp; b < LAT / 32; b += T >> 5) {
                bf16* z = p.lat + row * LAT + b * 32 + lane;
                const float v = lo((unsigned)*z), u = on14(v, grid14(wmax(fabsf(v))));
                *z = (bf16)h16(u);
#ifdef M5_XTAB_ON
                if (p.xl) p.xl[row * LAT + frag32(b * 32 + lane)] = f2b(u);
#endif
            }
        }
#ifdef M5_XTAB_ON
        if (p.xl) __threadfence_system();                // the host reads the latents when it has the row's record (below, or UnionJ's)
#endif
        // every warp extracts its 10 best keys, then the sorted lists merge by rank
        unsigned* cd = (unsigned*)cand;
#if M5_NG == 2
        static_assert(sizeof(sm.sc) >= NEXP * 6);         // behind the scores: the place of a first number
        unsigned short* inv = (unsigned short*)(sc + NEXP);
#endif
        unsigned k[4];
#pragma unroll
        for (int i = 0; i < 4; i++) {
            k[i] = 0;
            if (i < n) {
                const int e = n * t + i;
                const float key = (1.f / (1.f + expf(-sc[e])) + bias[i] - p.kmin) * p.kscale;
#if M5_NG == 2
                k[i] = (min((unsigned)fmaxf(key, 0.f), 0x7fffffu) << 9) | (unsigned)(511 - tie[i]);
                inv[tie[i]] = (unsigned short)e;
#elif M5_NG == 1 || M5_NG == 3 || M5_NG == 4
                k[i] = (min((unsigned)fmaxf(key, 0.f), 0x7fffffu) << 9) | (unsigned)(511 - e);
#endif
            }
        }
        for (int r = 0; r < TOPK; r++) {
            unsigned m = max(max(k[0], k[1]), max(k[2], k[3]));
#pragma unroll
            for (int o = 16; o; o >>= 1) m = max(m, __shfl_xor_sync(0xffffffffu, m, o));
            if (lane == 0) cd[warp * TOPK + r] = m;
#pragma unroll
            for (int i = 0; i < 4; i++) if (k[i] == m) k[i] = 0;
        }
        __syncthreads();
        const int nc = (T >> 5) * TOPK;
        if (t < nc) {
            const unsigned m = cd[t];
            int q = 0;
            for (int i = 0; i < nc / 4; i++) {
                const uint4 c = ((const uint4*)cand)[i];
                q += (c.x > m) + (c.y > m) + (c.z > m) + (c.w > m);
            }
#if M5_NG == 2
            if (q < TOPK) id10[q] = inv[511 - (int)(m & 511u)];
#elif M5_NG == 1 || M5_NG == 3 || M5_NG == 4
            if (q < TOPK) id10[q] = 511 - (int)(m & 511u);
#endif
        }
        __syncthreads();
        if (warp == 0) {
            const float v = lane < TOPK ? 1.f / (1.f + expf(-sc[id10[lane]])) : 0.f;
            const float s = wsum(v);
            if (lane < TOPK) p.ids[row * ISS + lane] = id10[lane], p.ew[row * ISS + lane] = v / s * RSCALE;
#if M5_NG == 2
            if (p.hits && lane < TOPK) atomicAdd(p.hits + id10[lane], 1u);
#endif
#ifdef M5_XTAB_ON
            if (p.xe && lane < TOPK) p.xe[row * TOPK + lane] = v / s * RSCALE;   // the host's copy, in front of the row's record
            if (p.xe && !tb.t) __threadfence_system();   // (steps of several rows: UnionJ tells the host later, and its fence does not order another job's stores)
            if (tb.t) {
                const unsigned z = lane < TOPK ? tab_both(tb.t, id10[lane]) : 0u;
                // the exchange (moe_placer.cuh): halves of this row that are in no slot, by the table words just read (the card's view)
                int ms = 0;
                unsigned m1 = 0u, sk = 0u;                // m1: the experts (by their place among the ten) whose w1 is in no slot: only their blocks of the w1 job wait. sk: the row's lane uses
                if (tb.xw) m1 = __ballot_sync(0xffffffffu, lane < TOPK && (int)(z & 0xffffu) >= tb.h0), ms = __popc(m1) + __popc(__ballot_sync(0xffffffffu, lane < TOPK && (int)(z >> 16) >= tb.h0));
                if (tb.xw && tb.lane) {                   // the lane of a step: a use with a half at a home is the processor's, but those the count rule leaves to the card (moe_lane_words.h)
                    const unsigned mk = __ballot_sync(0xffffffffu, lane < TOPK && ((int)(z & 0xffffu) >= tb.h0 || (int)(z >> 16) >= tb.h0));
                    constexpr int KE = lwords::KEEP_EVERY;   // card_keeps(rank, m), written out: a host function
                    const int rank = __popc(mk & ((1u << lane) - 1u)), m = __popc(mk);
                    sk = __ballot_sync(0xffffffffu, (mk >> lane & 1u) && !(KE > 0 && m >= KE && rank % (KE > 0 ? KE : 1) == KE - 1));
                }
                if (lane < TOPK) tb.n1[row * ISS + lane] = (int)(z & 0xffffu) | (sk >> lane & 1u ? XL_SKIP : 0), tb.n2[row * ISS + lane] = (int)(z >> 16) | (sk >> lane & 1u ? XL_SKIP : 0);
                // the record: ids, the step's tag and the count | tag << 8 by ONE store of the warp into one line of 64 bytes, so that a reader who finds the tag in words 10 and 11 has this step's ids
                // Data, fence, word (review, 12-23): the row's weights (above) and ids go to host memory first, then a fence of the whole warp, then the words the host waits for (the
                // tag in 10, count | mask | tag16 in 11). Without the fence the words could arrive in front of the weights, and the host would take an older step's
                if (tb.rec) {
                    unsigned tag; int* q = tab_rec(tb, row, tag);
                    const unsigned was = tb.xw && lane >= 13 && lane < ISS ? tb.xw[lane == 13 ? 5 : lane - 12] : 0u;   // the stamps of the step before: the latent sum's start, the w1 job's start and the end of its wait
                    if (lane < TOPK) q[lane] = id10[lane];
                    __threadfence_system();
                    if (lane >= TOPK && lane < ISS) q[lane] = lane == TOPK ? (int)tag : lane == TOPK + 1 ? (int)((unsigned)ms | sk << 6 | (tag & 0xffffu) << 16) : lane == 12 ? (int)(unsigned)gtimer() : (int)was;
                }
                // the w1 job of the layer waits for the host's ready word; with the lane of a step nothing waits there, and the sum of the ten waits for the second ready word if the row has a lane use
                if (tb.xw && lane == 0) tb.xw[4] = m1, tb.xw[8] = sk, tb.xw[9] = sk ? *tb.step : 0u, *(volatile unsigned*)tb.xw = ms && !tb.lane ? *tb.step : 0u;
            }
#endif
        }
        if constexpr (KEEP) if (kp.k) {
            int* v = (int*)cand;
            static_assert(sizeof(sm.cand) >= (16 + 2 * KEEPS) * 4);
            __syncthreads();
            if (t < TOPK) v[t] = id10[t];
            __syncthreads();
            keep_pick(kp, v, v + 16, v + 16 + KEEPS, TOPK);
            if (t < TOPK) kp.to[row * ISS + t] = v[t];
        }
    }
};
