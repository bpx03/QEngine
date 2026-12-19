//@ Shared GEMM kernels (27B prefill, Flash-Next / Qwen4 dense GEMMs): W4A8 with a continuous stage stream. Lines 2212-2592 of gemm.cu before the gemm split.
//@ Holds: the stage-stream W4A8 kernel.
//@ Piece of gemm.cu, included there inside the anonymous namespace; not a standalone file.
// ---------------------------------------------------------------- W4A8, continuous stage stream across units
// gemm_i8v_kernel<HM = 2, OPT = 1> (signed high nibbles, mbarrier pipeline) without the per-unit
// block barriers: the x / record copies, the weight-scale copies and the weight-register loads are
// three streams over one global sequence of stages (all units of this block back to back), so
// the next unit's first stages are already in flight while the current unit's last stages and
// epilogue run, and warps never wait for each other at a unit boundary. Unit ids come from the
// stream-K counter as before; thread 0 publishes unit n in a ring of shared slots (release / acquire
// with a sequence tag) when any of its streams first needs it, and fetches unit n + 1 right after.
template <int WT, int TB, int G, int NST = STAGES>
constexpr size_t i8c_smem() {
    return (size_t)NST * TB * kXRow + (size_t)NST * (TB / 16) * v_blk<G, false>() * 16 + 4 * 8 * 64 + 16 + 16 * NST + 32 + 8 * 32;
}

template <int WT, int TB, int G, int MINB = 1, int NST = STAGES>
__global__ void __launch_bounds__(kThreads, MINB) gemm_i8c_kernel(const uint4* __restrict__ wq,
                                                           const bf16* __restrict__ ws, int N, int K,
                                                           const int8_t* __restrict__ x,
                                                           const float4* __restrict__ xsc, int T,
                                                           float* __restrict__ c, int ldc, bool glu,
                                                           int* __restrict__ ctr, float* __restrict__ wsp,
                                                           int full, int parts, int grp_rows) {
    extern __shared__ __align__(128) uint4 dyn_smem[];
    constexpr int NWB = 3;
    constexpr int SUB = BKI / G, KS = 4 / SUB;
    constexpr int KN = 2, BLK = v_blk<G, false>();
    constexpr int WR = 8 / WT, MT = TB / WT / 16, ROWS = block_rows<WT>();
    constexpr int XST = TB * kXRow, RST = (TB / 16) * BLK * 16;
    constexpr int NXI = TB * 8 / kThreads, NRI = ((TB / 16) * BLK + kThreads - 1) / kThreads;
    static_assert(MT >= 1 && TB % (16 * WT) == 0, "token tile");
    static_assert(G == 32 || G == 64 || G == 128, "group");
    static_assert(TB * 8 % kThreads == 0, "x chunks per thread");
    static_assert(NWB - 1 <= NST - 1, "weight prefetch distance");
    char* const smb = reinterpret_cast<char*>(dyn_smem);
    const unsigned sm0 = __cvta_generic_to_shared(smb);
    const unsigned srec0 = sm0 + NST * XST;
    const unsigned ssm0 = srec0 + NST * RST;
    const unsigned mq0 = ssm0 + 4 * 8 * 64;
    const unsigned mb0 = mq0 + 16;                 // mbarriers full[NST], empty[NST]
    const unsigned us0 = mb0 + 16 * NST;           // unit ring: tag[8], then 8 slots of 8 ints (u, Unit fields)
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int wr = warp % WR, wt = warp / WR;
    const int g = lane >> 2, t = lane & 3;
    const int nkt = K / BKI;
    const int groups = K >> 7;
    const int rb = (N + ROWS - 1) / ROWS;
    const int tbn = (T + TB - 1) / TB;
    const int tiles = rb * tbn;
    const int total = full + (tiles - full) * parts;
    const int tokw = wt * (TB / WT);
    const unsigned a_lane = sm0 + (tokw + (lane & 7) + ((lane >> 3) & 1) * 8) * kXRow + (lane >> 4) * 16;
    const unsigned r_lane = srec0 + (tokw / 16) * BLK * 16 + g * 16;
    const unsigned s_lane = ssm0 + wr * 64 + t * 4;
    const bool wthr = wt == 0 && lane < 4;  // issues the weight-scale copies of its row warp

    struct Unit { int u, tile, kb, nk, part, rbi, tbi, pad; };
    auto decode = [&](int u) {
        Unit d;
        d.u = u;
        d.pad = 0;
        int ke;
        if (u < full) {
            d.tile = u; d.kb = 0; ke = nkt; d.part = -1;
        } else {
            const int r = (u - full) / parts;
            d.part = (u - full) % parts;
            d.tile = full + r;
            d.kb = d.part * nkt / parts;
            ke = (d.part + 1) * nkt / parts;
        }
        d.nk = ke - d.kb;
        const int GRP = min(grp_rows, rb);
        const int grp = d.tile / (GRP * tbn);
        const int gsz = min(GRP, rb - grp * GRP), idx = d.tile - grp * GRP * tbn;
        d.tbi = idx / gsz;
        d.rbi = grp * GRP + idx % gsz;
        return d;
    };
    // unit ring: thread 0 decodes and publishes unit n (fields in slot n & 7, tag n + 1) when one of its
    // streams first needs it; every other reader spins on the tag (acquire); u >= total ends the work
    int pub_n = 0, nxt = 0;  // (thread 0) last published unit, id fetched for the next one
    auto get_unit = [&](int n) -> Unit {
        const unsigned sl = us0 + 32 + (n & 7) * 32, tg = us0 + (n & 7) * 4;
        if (tid == 0) {
            if (n > pub_n) {
                nxt = i8c_publish(nxt, n, sl, tg, total, full, parts, nkt, grp_rows, rb, tbn, ctr);
                pub_n = n;
            }
        } else {
            uint32_t v;
            do {
                asm volatile("ld.acquire.cta.shared.u32 %0, [%1];" : "=r"(v) : "r"(tg) : "memory");
            } while (v != (uint32_t)(n + 1));
        }
        Unit d;
        asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(d.u), "=r"(d.tile), "=r"(d.kb), "=r"(d.nk) : "r"(sl) : "memory");
        asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(d.part), "=r"(d.rbi), "=r"(d.tbi), "=r"(d.pad) : "r"(sl + 16) : "memory");
        return d;
    };

    // ---- X stream (x tile + records), all threads
    const int8_t* xg[NXI];
    bool xok[NXI];
    const float4* rg[NRI];
    bool rok[NRI];
    int gx = 0, endx = 0, nx = -1;
    bool xdone = false;
    auto x_switch = [&]() {
        while (gx == endx && !xdone) {
            const Unit d = get_unit(++nx);
            if (d.u >= total) { xdone = true; break; }
            const int tok0 = d.tbi * TB;
#pragma unroll
            for (int i = 0; i < NXI; i++) {
                const int idx = tid + i * kThreads, tok = tok0 + (idx >> 3);
                xg[i] = x + (size_t)min(tok, T - 1) * K + d.kb * BKI + (idx & 7) * 16;
                xok[i] = tok < T;
            }
#pragma unroll
            for (int i = 0; i < NRI; i++) {
                const int idx = tid + i * kThreads, tt = (tok0 >> 4) + idx / BLK;
                rok[i] = tt * 16 < T;
                rg[i] = xsc + ((size_t)(rok[i] ? tt : 0) * groups + d.kb) * BLK + idx % BLK;
            }
            endx += d.nk;
        }
    };
    auto load_x = [&]() {
        x_switch();
        if (xdone) return;
        const int stage = gx % NST;
        if (gx >= NST) {
            const unsigned eb = mb0 + NST * 8 + stage * 8, par = ((gx / NST) + 1) & 1;
            uint32_t ok;
            do {
                asm volatile("{ .reg .pred p; mbarrier.test_wait.parity.shared.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }"
                             : "=r"(ok) : "r"(eb), "r"(par) : "memory");
            } while (!ok);
        }
#pragma unroll
        for (int i = 0; i < NXI; i++) {
            const int idx = tid + i * kThreads;
            const unsigned d = sm0 + stage * XST + (idx >> 3) * kXRow + (idx & 7) * 16;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(d), "l"(xg[i]), "r"(xok[i] ? 16 : 0));
            xg[i] += BKI;
        }
#pragma unroll
        for (int i = 0; i < NRI; i++) {
            const int idx = tid + i * kThreads;
            if ((TB / 16) * BLK % kThreads == 0 || idx < (TB / 16) * BLK) {
                const unsigned d = srec0 + stage * RST + idx * 16;
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(d), "l"(rg[i]), "r"(rok[i] ? 16 : 0));
            }
            rg[i] += BLK;
        }
        asm volatile("cp.async.mbarrier.arrive.noinc.shared.b64 [%0];" ::"r"(mb0 + stage * 8));
        gx++;
    };
    // ---- W stream (weight-scale rows), threads wthr; ring of 4 by global stage
    const bf16* sg = ws;
    int gw = 0, endw = 0, nw = -1;
    bool wdone = false;
    auto load_w = [&]() {
        if (!wthr) return;
        while (gw == endw && !wdone) {
            const Unit d = get_unit(++nw);
            if (d.u >= total) { wdone = true; break; }
            const int rt0 = (d.rbi * ROWS + wr * 32) / 16 + (lane >> 1);
            sg = ws + (size_t)(rt0 < N / 16 ? rt0 : 0) * groups * 16 + d.kb * 16 + (lane & 1) * 8;
            endw += d.nk;
        }
        if (wdone) return;
        const unsigned d = ssm0 + ((gw & 3) * 8 + wr) * 64 + lane * 16;
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 16;" ::"r"(d), "l"(sg));
        sg += 16;
        gw++;
    };
    // ---- Q stream (packed weight words in registers), all threads, one stage ahead
    const uint4 *wg0 = wq, *wg1 = wq;
    int gq = 0, endq = 0, nq = -1;
    bool qdone = false;
    uint4 qw[4];
    auto load_wreg = [&]() {
        while (gq == endq && !qdone) {
            const Unit d = get_unit(++nq);
            if (d.u >= total) { qdone = true; break; }
            const int rt0 = (d.rbi * ROWS + wr * 32) / 16;
            wg0 = wq + ((size_t)(rt0 < N / 16 ? rt0 : 0) * (K / 64) + d.kb * 2) * 32 + lane;
            wg1 = wq + ((size_t)(rt0 + 1 < N / 16 ? rt0 + 1 : 0) * (K / 64) + d.kb * 2) * 32 + lane;
            endq += d.nk;
        }
        if (qdone) return;
        qw[0] = ldg_v(wg0);
        qw[1] = ldg_v(wg0 + 32);
        qw[2] = ldg_v(wg1);
        qw[3] = ldg_v(wg1 + 32);
        wg0 += 64;
        wg1 += 64;
        gq++;
    };

    uint4* const mq_s = reinterpret_cast<uint4*>(smb + (mq0 - sm0));
    if (tid == 0) {
        *mq_s = make_uint4(kMagicBits, kMagicBits, kMagicBits, kMagicBits);
        for (int b = 0; b < NST; b++) {
            asm volatile("mbarrier.init.shared.b64 [%0], %1;" ::"r"(mb0 + b * 8), "r"(kThreads));
            asm volatile("mbarrier.init.shared.b64 [%0], %1;" ::"r"(mb0 + NST * 8 + b * 8), "r"(8));
        }
        int* ring = reinterpret_cast<int*>(smb + (us0 - sm0));
        for (int i = 0; i < 8; i++) ring[i] = 0;
        // unit 0 now, unit 1 fetched (published on first need)
        nxt = i8c_publish(atomicAdd(ctr, 1), 0, us0 + 32, us0, total, full, parts, nkt, grp_rows, rb, tbn, ctr);
    }
    __syncthreads();
    // prologue of the streams
#pragma unroll
    for (int s = 0; s < NWB - 1; s++) load_w();
#pragma unroll
    for (int s = 0; s < NST - 1; s++) load_x();
    load_wreg();

    auto load_sw = [&](int gs, float swf[4][2]) {
        const unsigned a = s_lane + (gs & 3) * 8 * 64;
#pragma unroll
        for (int n = 0; n < 4; n++) {
            const uint32_t v = *reinterpret_cast<const uint32_t*>(smb + (a - sm0) + n * 16);
            const float2 f = __bfloat1622float2(*reinterpret_cast<const bf162*>(&v));
            swf[n][0] = (n & 1) ? f.x * 0.0625f : f.x;
            swf[n][1] = (n & 1) ? f.y * 0.0625f : f.y;
        }
    };
    float acc[MT][4][4];
    uint32_t cc[2][4][4];
    static_assert((SUB * MT) % 2 == 0, "tile ring parity");
    auto flush = [&](int m, const uint32_t cm[4][4], const float4 r, const float swf[4][2]) {
#pragma unroll
        for (int n = 0; n < 4; n++)
#pragma unroll
            for (int e = 0; e < 4; e++) {
                const float f = __int_as_float(cm[n][e]);
                const float sx = (e >> 1) ? r.z : r.x, nm = (e >> 1) ? r.w : r.y;
                acc[m][n][e] = fmaf(fmaf(f, sx, nm), swf[n][e & 1], acc[m][n][e]);
            }
    };
    float4 rec[2];
    float sw[4][2];
    int gc = 0;  // consumer: global stage
    for (int nc = 0;; nc++) {
        const Unit d = get_unit(nc);
        if (d.u >= total) break;
#pragma unroll
        for (int m = 0; m < MT; m++)
#pragma unroll
            for (int n = 0; n < 4; n++)
#pragma unroll
                for (int e = 0; e < 4; e++) acc[m][n][e] = 0.f;
        for (int kc = 0; kc < d.nk; kc++, gc++) {
            const int stage = gc % NST;
            {
                const unsigned fb = mb0 + stage * 8, par = (gc / NST) & 1;
                uint32_t ok;
                do {
                    asm volatile("{ .reg .pred p; mbarrier.test_wait.parity.shared.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }"
                                 : "=r"(ok) : "r"(fb), "r"(par) : "memory");
                } while (!ok);
            }
            load_w();  // stage gc + NWB - 1 (any unit)
            uint32_t bw[SUB][4][KS][2];
            {
                constexpr uint32_t M4 = 0x0F0F0F0Fu, M4H = 0xF0F0F0F0u;
#pragma unroll
                for (int sub = 0; sub < SUB; sub++)
#pragma unroll
                    for (int i = 0; i < 2; i++)
#pragma unroll
                        for (int ks = 0; ks < KS; ks++) {
                            const int s = sub * KS + ks;
                            const uint4 q = qw[2 * i + (s >> 1)];
                            const uint32_t w0 = (s & 1) ? q.z : q.x, w1 = (s & 1) ? q.w : q.y;
                            bw[sub][2 * i][ks][0] = and_v<M4>(w0);
                            bw[sub][2 * i][ks][1] = and_v<M4>(w1);
                            bw[sub][2 * i + 1][ks][0] = andxor_v<M4H, 0x80808080u>(w0);
                            bw[sub][2 * i + 1][ks][1] = andxor_v<M4H, 0x80808080u>(w1);
                        }
            }
            load_wreg();  // stage gc + 1
            const unsigned xa = a_lane + stage * XST, ra = r_lane + stage * RST;
            const uint4 mq = *mq_s;
#pragma unroll
            for (int sub = 0; sub < SUB; sub++) {
#pragma unroll
                for (int m = 0; m < MT; m++) {
                    const int j = sub * MT + m;
                    const float4* rp = reinterpret_cast<const float4*>(smb + (ra - sm0) + (m * BLK + sub * KN * 8) * 16);
                    const float4 cq = rp[0];
                    rec[j & 1] = rp[8];
                    uint32_t (*cj)[4] = cc[j & 1];
#pragma unroll
                    for (int ks = 0; ks < KS; ks++) {
                        uint32_t a[4];
                        const int s = sub * KS + ks;
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                                     : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3]) : "r"(xa + m * 16 * kXRow + s * 32));
#pragma unroll
                        for (int n = 0; n < 4; n++) {
                            if (n & 1) {
                                if (ks == 0) mma_s8s8_initq(cj[n], a, bw[sub][n][ks][0], bw[sub][n][ks][1], mq);
                                else mma_s8(cj[n], a, bw[sub][n][ks][0], bw[sub][n][ks][1]);
                            } else {
                                if (ks == 0) mma_s8u8_initq(cj[n], a, bw[sub][n][ks][0], bw[sub][n][ks][1], cq);
                                else mma_s8u8(cj[n], a, bw[sub][n][ks][0], bw[sub][n][ks][1]);
                            }
                        }
                    }
                    if (j == 0) {
                        if (kc > 0) flush(MT - 1, cc[1], rec[1], sw);
                        load_sw(gc, sw);
                    } else {
                        flush((j - 1) % MT, cc[(j - 1) & 1], rec[(j - 1) & 1], sw);
                    }
                    if (j == MT - 1) load_x();  // stage gc + NST - 1 (any unit)
                }
            }
            __syncwarp();
            if (lane == 0) {
                uint64_t st;
                asm volatile("mbarrier.arrive.shared.b64 %0, [%1];" : "=l"(st) : "r"(mb0 + NST * 8 + stage * 8) : "memory");
            }
        }
        if (d.nk > 0) flush(MT - 1, cc[1], rec[1], sw);
        // epilogue of this unit (the next unit's stages are already streaming in)
        const int row0 = d.rbi * ROWS + wr * 32, tok0 = d.tbi * TB, rt0 = row0 / 16;
        const bool v0 = rt0 < N / 16, v1 = rt0 + 1 < N / 16;
        if (d.part >= 0) {
            float* pw = wsp + ((size_t)(d.tile - full) * parts + d.part) * ROWS * TB;
#pragma unroll
            for (int m = 0; m < MT; m++)
#pragma unroll
                for (int n = 0; n < 4; n++) {
                    const int lt = tokw + m * 16 + g, lr = wr * 32 + n * 8 + 2 * t;
                    *reinterpret_cast<float2*>(pw + (size_t)lt * ROWS + lr) = make_float2(acc[m][n][0], acc[m][n][1]);
                    *reinterpret_cast<float2*>(pw + (size_t)(lt + 8) * ROWS + lr) = make_float2(acc[m][n][2], acc[m][n][3]);
                }
        } else if (glu) {
            bf16* act = reinterpret_cast<bf16*>(c);
#pragma unroll
            for (int i = 0; i < 2; i++) {
                if (!(i == 0 ? v0 : v1)) continue;
                const int col = (row0 + i * 16) / 2 + 2 * t;
#pragma unroll
                for (int m = 0; m < MT; m++)
#pragma unroll
                    for (int h = 0; h < 2; h++) {
                        const int tk = tok0 + tokw + m * 16 + g + h * 8;
                        if (tk < T) {
                            const float g0 = acc[m][2 * i][2 * h], g1 = acc[m][2 * i][2 * h + 1];
                            const float u0 = acc[m][2 * i + 1][2 * h], u1 = acc[m][2 * i + 1][2 * h + 1];
                            *reinterpret_cast<bf162*>(act + (size_t)tk * ldc + col) = __floats2bfloat162_rn(
                                g0 / (1.f + __expf(-g0)) * u0, g1 / (1.f + __expf(-g1)) * u1);
                        }
                    }
            }
        } else {
#pragma unroll
            for (int n = 0; n < 4; n++) {
                if (!((n < 2) ? v0 : v1)) continue;
                const int r = row0 + n * 8 + 2 * t;
#pragma unroll
                for (int m = 0; m < MT; m++)
#pragma unroll
                    for (int h = 0; h < 2; h++) {
                        const int tk = tok0 + tokw + m * 16 + g + h * 8;
                        if (tk < T)
                            *reinterpret_cast<float2*>(c + (size_t)tk * ldc + r) =
                                make_float2(acc[m][n][2 * h], acc[m][n][2 * h + 1]);
                    }
            }
        }
    }
    asm volatile("cp.async.wait_all;" ::: "memory");  // (no copies are issued past the last unit)
}

