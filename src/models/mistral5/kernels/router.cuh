// Router: gather the cards' router rows and latents, top 10 of 512, expert weights. Piece of kernels.cuh.
// Selection by sigmoid(logit) + bias, weights sigmoid / sum * 3.16 without the bias. The key is taken in fixed point: 23
// bits over the model's key range (2.4e-7 steps) and the index below them, so ties go to the lowest id. One block.
struct GatherP { Ex e; const float* y; const float* bias; bf16* lat; int* ids; float* ew; float kmin, kscale; };
template <bool HALF = false, int POOL = 6320> struct Gather {   // HALF: the latents in fp16 and fragment order, as ExS reads them
    GatherP p; int part = 0;                             // 0 all, 1 sends the card's words only, 2 takes the words in and selects: a later launch, beside other work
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
        constexpr int NP = ng_pick(2, 2, 3);             // peers (2 cards: one of the two places is not used)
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
        __syncthreads();
        // every warp extracts its 10 best keys, then the sorted lists merge by rank
        unsigned* cd = (unsigned*)cand;
        unsigned k[4];
#pragma unroll
        for (int i = 0; i < 4; i++) {
            k[i] = 0;
            if (i < n) {
                const int e = n * t + i;
                const float key = (1.f / (1.f + expf(-sc[e])) + bias[i] - p.kmin) * p.kscale;
                k[i] = (min((unsigned)fmaxf(key, 0.f), 0x7fffffu) << 9) | (unsigned)(511 - e);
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
            if (q < TOPK) id10[q] = 511 - (int)(m & 511u);
        }
        __syncthreads();
        if (warp == 0) {
            const float v = lane < TOPK ? 1.f / (1.f + expf(-sc[id10[lane]])) : 0.f;
            const float s = wsum(v);
            if (lane < TOPK) p.ids[row * ISS + lane] = id10[lane], p.ew[row * ISS + lane] = v / s * RSCALE;
        }
    }
};
