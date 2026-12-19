//@ Shared GEMM kernels (27B prefill, Flash-Next / Qwen4 dense GEMMs): W4A8 with 16 warps of 16 rows. Lines 2593-2957 of gemm.cu before the gemm split.
//@ Holds: the 16-warp W4A8 kernel.
//@ Piece of gemm.cu, included there inside the anonymous namespace; not a standalone file.
// ---------------------------------------------------------------- W4A8, 16 warps of 16 rows (4 warps per scheduler)
// gemm_i8v_kernel's inner loop with half the warp tile (16 weight rows x 64 tokens, 128 registers):
// the block is still 256 rows x 64 tokens (same L2 traffic, stream-K decomposition, records and
// epilogue layouts), but 512 threads give each scheduler 4 warps to hide the ldmatrix / record /
// MMA latencies that 2 warps of the 32-row tile leave exposed. Per MMA: unpack 0.5, ldmatrix 0.5,
// records 0.5 LDS.128 (vs 0.5 / 0.25 / 0.375).
constexpr int kWThreads = 512;
template <int TB, int G, int HM, int NST = STAGES>
constexpr size_t i8w_smem() {
    return (size_t)NST * TB * kXRow + (size_t)NST * (TB / 16) * v_blk<G, false>() * 16 + 4 * 16 * 32 + 16 + 16 * NST;
}

template <int TB, int G, int HM, int OPT = 0, int NST = STAGES>
__global__ void __launch_bounds__(kWThreads, 1) gemm_i8w_kernel(const uint4* __restrict__ wq,
                                                           const bf16* __restrict__ ws, int N, int K,
                                                           const int8_t* __restrict__ x,
                                                           const float4* __restrict__ xsc, int T,
                                                           float* __restrict__ c, int ldc, bool glu,
                                                           int* __restrict__ ctr, float* __restrict__ wsp,
                                                           int full, int parts, int grp_rows) {
    extern __shared__ __align__(128) uint4 dyn_smem[];
    __shared__ int s_unit;
    constexpr bool MB = OPT & 1, PF = OPT & 2, PSU = OPT & 4;
    constexpr bool HS = HM == 2;
    static_assert(HM == 0 || HM == 2, "high-nibble mode");
    constexpr int NWB = 3;
    constexpr int SUB = BKI / G, KS = 4 / SUB;
    constexpr int KN = 2, BLK = v_blk<G, false>();
    constexpr int MT = TB / 16, ROWS = 256;
    constexpr int XST = TB * kXRow, RST = (TB / 16) * BLK * 16;
    constexpr int NXI = (TB * 8 + kWThreads - 1) / kWThreads, NRI = ((TB / 16) * BLK + kWThreads - 1) / kWThreads;
    static_assert(G == 32 || G == 64 || G == 128, "group");
    static_assert(NWB - 1 <= NST - 1, "weight prefetch distance");
    char* const smb = reinterpret_cast<char*>(dyn_smem);
    const unsigned sm0 = __cvta_generic_to_shared(smb);
    const unsigned srec0 = sm0 + NST * XST;
    const unsigned ssm0 = srec0 + NST * RST;  // weight scales [4][16 warps][32 B]
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, t = lane & 3;
    const int nkt = K / BKI;
    const int groups = K >> 7;
    const int rb = (N + ROWS - 1) / ROWS;
    const int tiles = rb * ((T + TB - 1) / TB);
    const int total = full + (tiles - full) * parts;
    const unsigned a_lane = sm0 + ((lane & 7) + ((lane >> 3) & 1) * 8) * kXRow + (lane >> 4) * 16;
    const unsigned r_lane = srec0 + g * 16;
    const unsigned s_lane = ssm0 + warp * 32 + t * 4;
    const unsigned mb0 = ssm0 + 4 * 16 * 32 + 16;  // mbarriers full[NST], empty[NST]

    int tile, kb, nk, part, row0, tok0;
    bool v0;
    const int8_t* xg[NXI];
    bool xok[NXI];
    const float4* rg[NRI];
    bool rok[NRI];
    const uint4* wg;   // packed weight words of the warp's 16-row tile (stage = 2 chunks = 64 uint4)
    const bf16* sg;    // weight-scale row half of this lane (lanes 0, 1)
    int kx = 0, kw;
    auto decode = [&](int u) {
        int ke;
        if (u < full) {
            tile = u; kb = 0; ke = nkt; part = -1;
        } else {
            const int r = (u - full) / parts;
            part = (u - full) % parts;
            tile = full + r;
            kb = part * nkt / parts;
            ke = (part + 1) * nkt / parts;
        }
        nk = ke - kb;
        int rbi, tbi;
        {
            const int GRP = min(grp_rows, rb);
            const int tbn = (T + TB - 1) / TB, grp = tile / (GRP * tbn);
            const int gsz = min(GRP, rb - grp * GRP), idx = tile - grp * GRP * tbn;
            tbi = idx / gsz;
            rbi = grp * GRP + idx % gsz;
        }
        row0 = rbi * ROWS + warp * 16;
        tok0 = tbi * TB;
        const int rt0 = row0 / 16;
        v0 = rt0 < N / 16;
        wg = wq + ((size_t)(v0 ? rt0 : 0) * (K / 64) + kb * 2) * 32 + lane;
        sg = ws + (size_t)(v0 ? rt0 : 0) * groups * 16 + kb * 16 + (lane & 1) * 8;
#pragma unroll
        for (int i = 0; i < NXI; i++) {
            const int idx = tid + i * kWThreads, tok = tok0 + (idx >> 3);
            xg[i] = x + (size_t)min(tok, T - 1) * K + kb * BKI + (idx & 7) * 16;
            xok[i] = tok < T;
        }
#pragma unroll
        for (int i = 0; i < NRI; i++) {
            const int idx = tid + i * kWThreads, tt = (tok0 >> 4) + idx / BLK;
            rok[i] = tt * 16 < T;
            rg[i] = xsc + ((size_t)(rok[i] ? tt : 0) * groups + kb) * BLK + idx % BLK;
        }
        kw = 0;
    };
    auto load_x = [&]() {
        const int stage = kx % NST;
        if (MB && kx >= NST) {  // the buffer's previous stage must be consumed by all warps
            const unsigned eb = mb0 + NST * 8 + stage * 8, par = ((kx / NST) + 1) & 1;
            uint32_t ok;
            do {
                asm volatile("{ .reg .pred p; mbarrier.test_wait.parity.shared.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }"
                             : "=r"(ok) : "r"(eb), "r"(par) : "memory");
            } while (!ok);
        }
#pragma unroll
        for (int i = 0; i < NXI; i++) {
            const int idx = tid + i * kWThreads;
            if ((TB * 8) % kWThreads == 0 || idx < TB * 8) {
                const unsigned d = sm0 + stage * XST + (idx >> 3) * kXRow + (idx & 7) * 16;
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(d), "l"(xg[i]), "r"(xok[i] ? 16 : 0));
            }
            xg[i] += BKI;
        }
#pragma unroll
        for (int i = 0; i < NRI; i++) {
            const int idx = tid + i * kWThreads;
            if ((TB / 16) * BLK % kWThreads == 0 || idx < (TB / 16) * BLK) {
                const unsigned d = srec0 + stage * RST + idx * 16;
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(d), "l"(rg[i]), "r"(rok[i] ? 16 : 0));
            }
            rg[i] += BLK;
        }
        if constexpr (MB) asm volatile("cp.async.mbarrier.arrive.noinc.shared.b64 [%0];" ::"r"(mb0 + stage * 8));
        kx++;
    };
    auto load_w = [&]() {  // weight-scale row (2 x 16 B per warp) of stage kw
        if (lane < 2) {
            const unsigned d = ssm0 + ((kw & 3) * 16 + warp) * 32 + lane * 16;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 16;" ::"r"(d), "l"(sg));
        }
        sg += 16;
        kw++;
    };
    uint4 qw[2];
    auto load_wreg = [&]() {
        qw[0] = ldg_v(wg);
        qw[1] = ldg_v(wg + 32);
        wg += 64;
    };
    auto prologue = [&]() {
#pragma unroll
        for (int s = 0; s < NST - 1; s++) {
            if (s < nk && s < NWB - 1) load_w();
            if (s < nk) load_x();
            cp_async_commit();
        }
        load_wreg();
    };
    uint4* const mq_s = reinterpret_cast<uint4*>(smb + NST * XST + NST * RST + 4 * 16 * 32);
    if (HS && tid == 0) *mq_s = make_uint4(kMagicBits, kMagicBits, kMagicBits, kMagicBits);
    if (MB && tid == 0)
        for (int b = 0; b < NST; b++) {
            asm volatile("mbarrier.init.shared.b64 [%0], %1;" ::"r"(mb0 + b * 8), "r"(kWThreads));
            asm volatile("mbarrier.init.shared.b64 [%0], %1;" ::"r"(mb0 + NST * 8 + b * 8), "r"(16));
        }
    int gsc = 0;
    bool first = true;
    for (;;) {
        if (first) {
            first = false;
            if (tid == 0) s_unit = atomicAdd(ctr, 1);
            __syncthreads();
            if (s_unit >= total) break;
            decode(s_unit);
            prologue();
        }
        float acc[MT][2][4];
#pragma unroll
        for (int m = 0; m < MT; m++)
#pragma unroll
            for (int n = 0; n < 2; n++)
#pragma unroll
                for (int e = 0; e < 4; e++) acc[m][n][e] = 0.f;
        uint32_t cc[2][2][4];
        static_assert((SUB * MT) % 2 == 0, "tile ring parity");
        auto load_sw = [&](int kcs, float swf[2][2]) {
            const unsigned a = s_lane + (kcs & 3) * 16 * 32;
#pragma unroll
            for (int n = 0; n < 2; n++) {
                const uint32_t v = *reinterpret_cast<const uint32_t*>(smb + (a - sm0) + n * 16);
                const float2 f = __bfloat1622float2(*reinterpret_cast<const bf162*>(&v));
                swf[n][0] = (HS && n) ? f.x * 0.0625f : f.x;
                swf[n][1] = (HS && n) ? f.y * 0.0625f : f.y;
            }
        };
        auto flush = [&](int m, const uint32_t cm[2][4], const float4 r, const float swf[2][2]) {
#pragma unroll
            for (int n = 0; n < 2; n++)
#pragma unroll
                for (int e = 0; e < 4; e++) {
                    const float f = __int_as_float(cm[n][e]);
                    const float sx = (e >> 1) ? r.z : r.x, nm = (e >> 1) ? r.w : r.y;
                    acc[m][n][e] = fmaf(fmaf(f, sx, nm), swf[n][e & 1], acc[m][n][e]);
                }
        };
        float4 rec[2];
        float sw[2][2];
        for (int kc = 0; kc < nk; kc++) {
            const int stage = gsc % NST;
            if constexpr (MB) {
                const unsigned fb = mb0 + stage * 8, par = (gsc / NST) & 1;
                uint32_t ok;
                do {
                    asm volatile("{ .reg .pred p; mbarrier.test_wait.parity.shared.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }"
                                 : "=r"(ok) : "r"(fb), "r"(par) : "memory");
                } while (!ok);
            } else {
                cp_async_wait<NST - 2>();
                __syncthreads();
            }
            if (kc + NWB - 1 < nk) load_w();
            cp_async_commit();
            uint32_t bw[SUB][2][KS][2];
            auto unpack = [&](int sub) {
                constexpr uint32_t M4 = 0x0F0F0F0Fu, M4H = 0xF0F0F0F0u;
#pragma unroll
                    for (int ks = 0; ks < KS; ks++) {
                        const int s = sub * KS + ks;
                        const uint4 q = qw[s >> 1];
                        const uint32_t w0 = (s & 1) ? q.z : q.x, w1 = (s & 1) ? q.w : q.y;
                        bw[sub][0][ks][0] = and_v<M4>(w0);
                        bw[sub][0][ks][1] = and_v<M4>(w1);
                        if constexpr (HS) {
                            bw[sub][1][ks][0] = andxor_v<M4H, 0x80808080u>(w0);
                            bw[sub][1][ks][1] = andxor_v<M4H, 0x80808080u>(w1);
                        } else {
                            bw[sub][1][ks][0] = (w0 >> 4) & M4;
                            bw[sub][1][ks][1] = (w1 >> 4) & M4;
                        }
                    }
            };
            if constexpr (!PSU) {
#pragma unroll
                for (int sub = 0; sub < SUB; sub++) unpack(sub);
                if (kc + 1 < nk) load_wreg();
            }
            const unsigned xa = a_lane + stage * XST, ra = r_lane + stage * RST;
            uint4 mq;
            if constexpr (HS) mq = *mq_s;
            uint32_t af[2][KS][4];
            auto load_a = [&](int jj, uint32_t (&ad)[KS][4]) {
#pragma unroll
                for (int ks = 0; ks < KS; ks++)
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                                 : "=r"(ad[ks][0]), "=r"(ad[ks][1]), "=r"(ad[ks][2]), "=r"(ad[ks][3])
                                 : "r"(xa + (jj % MT) * 16 * kXRow + ((jj / MT) * KS + ks) * 32));
            };
            if constexpr (PF) load_a(0, af[0]);
#pragma unroll
            for (int sub = 0; sub < SUB; sub++) {
                if constexpr (PSU) {
                    unpack(sub);
                    if (kc + 1 < nk) {
#pragma unroll
                        for (int cw = 0; cw < 2; cw++)
                            if ((2 * cw + 1) / KS == sub) qw[cw] = ldg_v(wg + cw * 32);
                    }
                }
#pragma unroll
                for (int m = 0; m < MT; m++) {
                    const int j = sub * MT + m;
                    const float4* rp = reinterpret_cast<const float4*>(smb + (ra - sm0) + (m * BLK + sub * KN * 8) * 16);
                    const float4 cq = rp[0];
                    rec[j & 1] = rp[8];
                    uint32_t (*cj)[4] = cc[j & 1];
                    if (PF && j + 1 < SUB * MT) load_a(j + 1, af[(j + 1) & 1]);
                    if (!PF) load_a(j, af[j & 1]);
#pragma unroll
                    for (int ks = 0; ks < KS; ks++) {
                        const uint32_t* a = af[j & 1][ks];
                        if (ks == 0) mma_s8u8_initq(cj[0], a, bw[sub][0][ks][0], bw[sub][0][ks][1], cq);
                        else mma_s8u8(cj[0], a, bw[sub][0][ks][0], bw[sub][0][ks][1]);
                        if constexpr (HS) {
                            if (ks == 0) mma_s8s8_initq(cj[1], a, bw[sub][1][ks][0], bw[sub][1][ks][1], mq);
                            else mma_s8(cj[1], a, bw[sub][1][ks][0], bw[sub][1][ks][1]);
                        } else {
                            if (ks == 0) mma_s8u8_initq(cj[1], a, bw[sub][1][ks][0], bw[sub][1][ks][1], cq);
                            else mma_s8u8(cj[1], a, bw[sub][1][ks][0], bw[sub][1][ks][1]);
                        }
                    }
                    if (j == 0) {
                        if (kc > 0) flush(MT - 1, cc[1], rec[1], sw);
                        load_sw(kc, sw);
                    } else {
                        flush((j - 1) % MT, cc[(j - 1) & 1], rec[(j - 1) & 1], sw);
                    }
                    if (j == MT - 1) {
                        if (kc + NST - 1 < nk) load_x();
                        cp_async_commit();
                    }
                }
            }
            if constexpr (PSU) wg += 64;
            if constexpr (MB) {
                __syncwarp();
                if (lane == 0) {
                    uint64_t st;
                    asm volatile("mbarrier.arrive.shared.b64 %0, [%1];" : "=l"(st) : "r"(mb0 + NST * 8 + stage * 8) : "memory");
                }
            }
            gsc++;
        }
        if (nk > 0) flush(MT - 1, cc[1], rec[1], sw);
        cp_async_wait<0>();
        __syncthreads();
        const int e_part = part, e_tile = tile, e_row0 = row0, e_tok0 = tok0;
        const bool e_v0 = v0;
        if (tid == 0) s_unit = atomicAdd(ctr, 1);
        __syncthreads();
        const bool more = s_unit < total;
        if (more) {
            decode(s_unit);
            prologue();
        }

        if (e_part >= 0) {
            float* pw = wsp + ((size_t)(e_tile - full) * parts + e_part) * ROWS * TB;
#pragma unroll
            for (int m = 0; m < MT; m++)
#pragma unroll
                for (int n = 0; n < 2; n++) {
                    const int lt = m * 16 + g, lr = warp * 16 + n * 8 + 2 * t;
                    *reinterpret_cast<float2*>(pw + (size_t)lt * ROWS + lr) = make_float2(acc[m][n][0], acc[m][n][1]);
                    *reinterpret_cast<float2*>(pw + (size_t)(lt + 8) * ROWS + lr) = make_float2(acc[m][n][2], acc[m][n][3]);
                }
        } else if (glu) {
            bf16* act = reinterpret_cast<bf16*>(c);
            if (e_v0) {
                const int col = e_row0 / 2 + 2 * t;
#pragma unroll
                for (int m = 0; m < MT; m++)
#pragma unroll
                    for (int h = 0; h < 2; h++) {
                        const int tk = e_tok0 + m * 16 + g + h * 8;
                        if (tk < T) {
                            const float g0 = acc[m][0][2 * h], g1 = acc[m][0][2 * h + 1];
                            const float u0 = acc[m][1][2 * h], u1 = acc[m][1][2 * h + 1];
                            *reinterpret_cast<bf162*>(act + (size_t)tk * ldc + col) = __floats2bfloat162_rn(
                                g0 / (1.f + __expf(-g0)) * u0, g1 / (1.f + __expf(-g1)) * u1);
                        }
                    }
            }
        } else if (e_v0) {
#pragma unroll
            for (int n = 0; n < 2; n++) {
                const int r = e_row0 + n * 8 + 2 * t;
#pragma unroll
                for (int m = 0; m < MT; m++)
#pragma unroll
                    for (int h = 0; h < 2; h++) {
                        const int tk = e_tok0 + m * 16 + g + h * 8;
                        if (tk < T)
                            *reinterpret_cast<float2*>(c + (size_t)tk * ldc + r) =
                                make_float2(acc[m][n][2 * h], acc[m][n][2 * h + 1]);
                    }
            }
        }
        if (!more) break;
    }
}

