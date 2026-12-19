//@ Shared GEMM kernels (27B prefill, Flash-Next / Qwen4 dense GEMMs): W4A8 with activations as the A operand. Lines 934-2211 of gemm.cu before the gemm split.
//@ Holds: the A-operand W4A8 kernels and their tiles.
//@ Piece of gemm.cu, included there inside the anonymous namespace; not a standalone file.
// ---------------------------------------------------------------- W4A8, activations as the A operand
// Same inputs as gemm_i8_kernel, different inner structure:
// - MMA roles swapped: A = 16 tokens x 32 k (ldmatrix from the x tile), B = 8 weight rows (the
//   packed W4 word of lane (g, t) holds row g / g+8 at k positions 4t..4t+3 and 16+4t.., i.e.
//   exactly the two B fragments of the 8-row halves of a 16-row tile), C = tokens x rows;
// - weights enter the MMA as unsigned nibbles u = w + 8 (s8 x u8 -> s32: unpack = one AND per
//   register, a shift for the odd nibbles); the zero point is folded into the accumulator start
//   C = M_bits - 8 sum_g x_t taken from the pre-pass record, so the integer result M + sum w x is
//   exact and the flush fma(f, sx, -M sx) is unchanged;
// - per activation sub-group (G k) a warp runs all its MMAs (MT token tiles x 4 row tiles,
//   chain depth G / 32) on separate accumulators before flushing them into acc with
//   acc = fma(fma(f, sx, -M sx), sw, acc): the flush of one sub-group overlaps the MMAs of the
//   next instead of serialising on a per-tile accumulator (the old kernel's 57 % tensor pipe).
// Warp tile: (TB / WT) tokens x 32 rows; block: 8 warps = (8 / WT) row groups x WT token groups.
__device__ __forceinline__ void mma_s8u8(uint32_t c[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.u8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, "
        "{%8,%9}, {%0,%1,%2,%3};"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// first step of a sub-group: C = the record constants of tokens g (c0, c1) and g + 8 (c2, c3)
__device__ __forceinline__ void mma_s8u8_init(uint32_t c[4], const uint32_t a[4], uint32_t b0,
                                              uint32_t b1, uint32_t cg, uint32_t cg8) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.u8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, "
        "{%8,%9}, {%10,%10,%11,%11};"
        : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(cg), "r"(cg8));
}

// NWB: weight stage buffers (issued NWB - 1 stages ahead); the scale rows have NWB + 1 buffers
template <int WT, int TB, int G, int NST = STAGES, int NWB = 3, bool WREG = true>
constexpr size_t i8t_smem() {
    return (size_t)NST * TB * 128 + (size_t)NST * ((128 / G + 1) / 2) * TB * 16 + (WREG ? 0 : NWB * 4 * (kThreads / WT) * 16) + (NWB + 1) * 8 * 64;
}

template <int WT, int TB, int G, int CCB, int ABL = 0, int MINB = 1, int NST = STAGES, int NWB = 3, bool WREG = true>
__global__ void __launch_bounds__(kThreads, MINB) gemm_i8t_kernel(const uint4* __restrict__ wq,
                                                           const bf16* __restrict__ ws, int N, int K,
                                                           const int8_t* __restrict__ x,
                                                           const float4* __restrict__ xsc, int T,
                                                           float* __restrict__ c, int ldc, bool glu,
                                                           int* __restrict__ ctr, float* __restrict__ wsp,
                                                           int full, int parts, int grp_rows) {
    extern __shared__ __align__(128) uint4 dyn_smem[];
    __shared__ int s_unit;
    constexpr int SUB = BKI / G, KS = 4 / SUB;  // sub-groups per stage, k32 steps per sub-group
    constexpr int NREC = (SUB + 1) / 2;         // float4 records {sx0, C0, sx1, C1} per token and stage
    constexpr int WR = 8 / WT, MT = TB / WT / 16, ROWS = block_rows<WT>();
    static_assert(MT >= 1 && TB % (16 * WT) == 0, "token tile");
    (void)CCB;
    static_assert(G == 32 || G == 64 || G == 128, "group");
    uint4* xs = dyn_smem;                                                       // [NST][TB * 8]
    float4* srec = reinterpret_cast<float4*>(dyn_smem + NST * TB * 8);         // [NST][TB][NREC]
    constexpr int WTHR = kThreads / WT;  // threads of one token group (wt == 0) load the weights
    uint4* wsm = dyn_smem + NST * TB * 8 + NST * NREC * TB;                    // [NWB][4 chunks][WTHR]
    uint4* ssm = wsm + (WREG ? 0 : NWB * 4 * WTHR);                             // [NWB + 1][row warp][4 x 16 B]
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int wr = warp % WR, wt = warp / WR;
    const int g = lane >> 2, t = lane & 3;
    const int nkt = K / BKI;
    const int groups = K >> 7;
    const int rb = (N + ROWS - 1) / ROWS;
    const int tiles = rb * ((T + TB - 1) / TB);
    const int total = full + (tiles - full) * parts;
    const int tokw = wt * (TB / WT);  // first token of the warp within the block tile

    // unit state (set by decode; the loads below read it, so the next unit's prologue runs on
    // the next unit's values while the current unit's epilogue uses its saved copies)
    int tile, kb, nk, part, row0, tok0, rt0;
    bool v0, v1;
    const uint4 *wp0, *wp1;
    const bf16 *sp0, *sp1;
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
        row0 = rbi * ROWS + wr * 32;
        tok0 = tbi * TB;
        rt0 = row0 / 16;
        v0 = rt0 < N / 16;
        v1 = rt0 + 1 < N / 16;
        wp0 = wq + (size_t)(v0 ? rt0 : 0) * (K / 64) * 32 + lane;
        wp1 = wq + (size_t)(v1 ? rt0 + 1 : 0) * (K / 64) * 32 + lane;
        // (rows past N read row 0: valid addresses, their results are never stored)
        sp0 = ws + (size_t)(v0 ? rt0 : 0) * groups * 16;
        sp1 = ws + (size_t)(v1 ? rt0 + 1 : 0) * groups * 16;
    };
    uint4 qcur[4], qnxt[4];  // WREG: packed weight words of the stage / the next stage in flight
    bool first = true;
    for (;;) {

        auto load_x = [&](int stage, int kc) {
            uint4* xb = xs + stage * TB * 8;
#pragma unroll
            for (int i = 0; i < (TB * 8 + kThreads - 1) / kThreads; i++) {
                const int idx = tid + i * kThreads;
                if (idx >= TB * 8) break;
                const int r = idx >> 3, ch = idx & 7;
                const int tok = tok0 + r;
                const int8_t* src = x + (size_t)min(tok, T - 1) * K + ((ABL & 1) ? 0 : (kb + kc) * BKI) + ch * 16;
                cp_async16(&xb[swz(r, ch)], src, tok < T);
            }
            if (!(ABL & 2))
#pragma unroll
            for (int i = 0; i < (TB * NREC + kThreads - 1) / kThreads; i++) {  // records: [token][NREC]
                const int idx = tid + i * kThreads;
                if (idx >= TB * NREC) break;
                const int tl = idx / NREC, r = idx % NREC, tok = tok0 + tl;
                const float4* src = xsc + ((size_t)min(tok, T - 1) * groups + ((ABL & 1) ? 0 : kb + kc)) * NREC + r;
                cp_async16(srec + (stage * TB + tl) * NREC + r, src, tok < T);
            }
        };

        auto load_w = [&](int buf, int kc) {
            if ((ABL & (8 | 64)) || wt != 0) return;
            const size_t ci = (size_t)((ABL & 1) ? 0 : kb + kc) * 2;
            if constexpr (!WREG) {
                uint4* d = wsm + (size_t)buf * 4 * WTHR + wr * 32 + lane;
                cp_async16(d + 0 * WTHR, wp0 + ci * 32, v0);
                cp_async16(d + 1 * WTHR, wp0 + (ci + 1) * 32, v0);
                cp_async16(d + 2 * WTHR, wp1 + ci * 32, v1);
                cp_async16(d + 3 * WTHR, wp1 + (ci + 1) * 32, v1);
            }
            if (lane < 4)
                cp_async16(ssm + ((kc % (NWB + 1)) * 8 + wr) * 4 + lane,
                           (lane < 2 ? sp0 : sp1) + ((size_t)((ABL & 1) ? 0 : kb + kc) * 16) + (lane & 1) * 8, true);
        };

        auto load_wreg = [&](int kcs, uint4 qd[4]) {
            if (ABL & 8) return;
            const size_t ci = (size_t)((ABL & 1) ? 0 : kb + kcs) * 2;
            qd[0] = __ldg(wp0 + ci * 32);
            qd[1] = __ldg(wp0 + (ci + 1) * 32);
            qd[2] = __ldg(wp1 + ci * 32);
            qd[3] = __ldg(wp1 + (ci + 1) * 32);
        };
        // prologue groups: [w(0) x(0)] [w(1) x(1)] ... (NST - 1 groups); each iteration kc then commits
        // [w(kc + NWB - 1)] at the top and [x(kc + NST - 1)] after the first sub-group, so the
        // wait<NST - 2> + barrier at the top of iteration kc + 1 guarantees w(kc + 1) and x(kc + 1)
        static_assert(NWB - 1 <= NST - 1, "weight prefetch distance");
        auto prologue = [&]() {
#pragma unroll
            for (int s = 0; s < NST - 1; s++) {
                if (s < nk && s < NWB - 1) load_w(s % NWB, s);
                if (s < nk) load_x(s, s);
                cp_async_commit();
            }
            if constexpr (WREG) load_wreg(0, qnxt);
        };
        if (first) {
            first = false;
            if (tid == 0) s_unit = atomicAdd(ctr, 1);
            __syncthreads();
            if (s_unit >= total) break;
            decode(s_unit);
            prologue();
        }
        float acc[MT][4][4];
#pragma unroll
        for (int m = 0; m < MT; m++)
#pragma unroll
            for (int n = 0; n < 4; n++)
#pragma unroll
                for (int e = 0; e < 4; e++) acc[m][n][e] = 0.f;
        uint32_t cc[2][4][4];  // ring of integer accumulator sets (tile parity)
        float3 rec_p[2];       // record of the pending (last) tile of the previous stage
        static_assert((SUB * MT) % 2 == 0, "tile ring parity");
        auto load_sw = [&](int kcs, float swf[4][2]) {  // weight scales of stage kcs: tile n/2, rows (n & 1) * 8 + 2t, +1
            if (ABL & 8) {
#pragma unroll
                for (int n = 0; n < 4; n++) { swf[n][0] = 0.01f * (n + 1); swf[n][1] = 0.02f; }
            } else {
                const bf16* s0 = reinterpret_cast<const bf16*>(ssm + ((kcs % (NWB + 1)) * 8 + wr) * 4);
#pragma unroll
                for (int n = 0; n < 4; n++) {
                    const float2 f = __bfloat1622float2(*reinterpret_cast<const bf162*>(s0 + n * 8 + 2 * t));
                    swf[n][0] = f.x;
                    swf[n][1] = f.y;
                }
            }
        };
        auto flush_last = [&](int m, const uint32_t cm[4][4], const float3 r[2], const float swf[4][2]) {
#pragma unroll
            for (int n = 0; n < 4; n++)
#pragma unroll
                for (int e = 0; e < 4; e++) {
                    const float f = __int_as_float(cm[n][e]);
                    const float3 rr = r[e >> 1];
                    acc[m][n][e] = fmaf(fmaf(f, rr.x, rr.y), swf[n][e & 1], acc[m][n][e]);
                }
        };

        for (int kc = 0; kc < nk; kc++) {
            if (!(ABL & 16)) {
                cp_async_wait<NST - 2>();
                __syncthreads();
            }
            if (kc + NWB - 1 < nk) load_w((kc + NWB - 1) % NWB, kc + NWB - 1);
            cp_async_commit();
            if constexpr (WREG) {
#pragma unroll
                for (int i = 0; i < 4; i++) qcur[i] = qnxt[i];
                if (kc + 1 < nk) load_wreg(kc + 1, qnxt);
            }
            if (ABL & 128) {
                if (!(ABL & 32) && kc + NST - 1 < nk) load_x((kc + NST - 1) % NST, kc + NST - 1);
                cp_async_commit();
            }

            float sw[4][2];
            load_sw(kc, sw);

            const int stage = kc % NST;
            const uint4* xb = xs + stage * TB * 8;
            const float2* rb0 = reinterpret_cast<const float2*>(srec + (stage * TB + tokw + g) * NREC);
            const uint4* wd = wsm + (size_t)(kc % NWB) * 4 * WTHR + wr * 32 + lane;
            auto load_rec = [&](int sub, int m, float3 r[2]) {  // (sx, -M sx, C) of tokens g, g + 8 of tile m
                if (ABL & 2) {
                    const float sx = 1e-3f * (m + 1 + sub);
                    r[0] = make_float3(sx, -kMagic * sx, __int_as_float((int)kMagicBits - 8 * (m + kc)));
                    r[1] = make_float3(sx * 0.5f, -kMagic * sx * 0.5f, __int_as_float((int)kMagicBits - 8 * (sub + 1)));
                } else {
                    const float2 ra = rb0[(m * 16) * NREC * 2 + sub], rc = rb0[(m * 16 + 8) * NREC * 2 + sub];
                    r[0] = make_float3(ra.x, -kMagic * ra.x, ra.y);
                    r[1] = make_float3(rc.x, -kMagic * rc.x, rc.y);
                }
            };
            auto load_a = [&](int s, int m, int sub, uint32_t a[4]) {
                if (ABL & 4) {
                    a[0] = 0x01010101u * (m + 1) + s; a[1] = 0x02020202u + kc; a[2] = 0x03030303u + sub; a[3] = 0x04040404u;
                } else {
                    const int r = tokw + m * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
                    ldmatrix_x4(a, &xb[swz(r, 2 * s + (lane >> 4))]);
                }
            };
            // The stage's SUB * MT token tiles j = sub * MT + m stream through a ring of 2 integer
            // accumulator sets; the flush of tile j - 1 (acc += ((f - M) sx) sw) is issued after
            // the MMAs of tile j, also across the stage boundary (the last tile of a stage is flushed
            // after the first MMAs of the next stage with the previous stage's weight scales), so a
            // warp reaches the barrier with MMAs queued and never waits on its own flush.
            auto flush = [&](int m, const uint32_t cm[4][4], const float3 r[2], const float swf[4][2]) {
#pragma unroll
                for (int n = 0; n < 4; n++)
#pragma unroll
                    for (int e = 0; e < 4; e++) {
                        const float f = __int_as_float(cm[n][e]);
                        const float3 rr = r[e >> 1];
                        acc[m][n][e] = fmaf(fmaf(f, rr.x, rr.y), swf[n][e & 1], acc[m][n][e]);
                    }
            };
            float3 rec[2][2];  // ring: tiles j - 1, j (slot j & 1)
#pragma unroll
            for (int sub = 0; sub < SUB; sub++) {
                // B fragments of this sub-group: bw[n][ks] for row tile n (0/1: rows 0-7 / 8-15 of
                // 16-row tile 0, 2/3: tile 1), k32 step ks; unsigned nibbles (even / odd of a word)
                uint32_t bw[4][KS][2];
                if (ABL & 8) {
#pragma unroll
                    for (int n = 0; n < 4; n++)
#pragma unroll
                        for (int s = 0; s < KS; s++) { bw[n][s][0] = 0x01020304u * (n + 1) + kc; bw[n][s][1] = 0x05060708u + s + sub; }
                } else {
                    constexpr uint32_t M4 = 0x0F0F0F0Fu;
#pragma unroll
                    for (int i = 0; i < 2; i++)  // 16-row tile i
#pragma unroll
                        for (int ks = 0; ks < KS; ks++) {
                            const int s = sub * KS + ks;  // k32 step of the stage: chunk s / 2, words (s & 1) * 2, +1
                            const uint4 q = WREG ? qcur[2 * i + (s >> 1)] : wd[(2 * i + (s >> 1)) * WTHR];
                            const uint32_t w0 = (s & 1) ? q.z : q.x, w1 = (s & 1) ? q.w : q.y;
                            bw[2 * i][ks][0] = w0 & M4;            bw[2 * i][ks][1] = w1 & M4;
                            bw[2 * i + 1][ks][0] = (w0 >> 4) & M4; bw[2 * i + 1][ks][1] = (w1 >> 4) & M4;
                        }
                }
#pragma unroll
                for (int m = 0; m < MT; m++) {
                    const int j = sub * MT + m;  // tile index within the stage
                    load_rec(sub, m, rec[j & 1]);
                    const float3* rj = rec[j & 1];
                    const uint32_t cg = __float_as_uint(rj[0].z), cg8 = __float_as_uint(rj[1].z);
                    uint32_t (*cj)[4] = cc[j & 1];
#pragma unroll
                    for (int ks = 0; ks < KS; ks++) {
                        uint32_t a[4];
                        load_a(sub * KS + ks, m, sub, a);
                        if (ks == 0) {
#pragma unroll
                            for (int n = 0; n < 4; n++) mma_s8u8_init(cj[n], a, bw[n][ks][0], bw[n][ks][1], cg, cg8);
                        } else {
#pragma unroll
                            for (int n = 0; n < 4; n++) mma_s8u8(cj[n], a, bw[n][ks][0], bw[n][ks][1]);
                        }
                    }
                    if (j == 0) {
                        if (kc > 0) {  // last tile of the previous stage, with that stage's weight scales
                            float swp[4][2];
                            load_sw(kc - 1, swp);
                            flush(MT - 1, cc[1], rec_p, swp);
                        }
                    } else {
                        flush((j - 1) % MT, cc[(j - 1) & 1], rec[(j - 1) & 1], sw);
                    }
                    if (j == MT - 1 && !(ABL & 128)) {  // next x stage, issued away from the barrier
                        if (!(ABL & 32) && kc + NST - 1 < nk) load_x((kc + NST - 1) % NST, kc + NST - 1);
                        cp_async_commit();
                    }
                }
            }
            // carry the last tile (slot 1: even tile count per stage) to the next stage
#pragma unroll
            for (int h = 0; h < 2; h++) rec_p[h] = rec[1][h];
        }
        if (nk > 0) {
            float swp[4][2];
            load_sw(nk - 1, swp);
            flush_last(MT - 1, cc[1], rec_p, swp);
        }
        cp_async_wait<0>();
        __syncthreads();  // every warp is done with the stage buffers: the next unit's prologue may refill them
        const int e_part = part, e_tile = tile, e_row0 = row0, e_tok0 = tok0;
        const bool e_v0 = v0, e_v1 = v1;
        if (tid == 0) s_unit = atomicAdd(ctr, 1);
        __syncthreads();
        const bool more = s_unit < total;
        if (more) {  // the next unit's first stages land while this unit stores its outputs
            decode(s_unit);
            prologue();
        }

        if (e_part >= 0) {  // split tile: fp32 partial [TB tokens][ROWS] for sk_reduce_kernel (tokmajor)
            float* pw = wsp + ((size_t)(e_tile - full) * parts + e_part) * ROWS * TB;
#pragma unroll
            for (int m = 0; m < MT; m++)
#pragma unroll
                for (int n = 0; n < 4; n++) {
                    const int lt = tokw + m * 16 + g, lr = wr * 32 + n * 8 + 2 * t;
                    *reinterpret_cast<float2*>(pw + (size_t)lt * ROWS + lr) = make_float2(acc[m][n][0], acc[m][n][1]);
                    *reinterpret_cast<float2*>(pw + (size_t)(lt + 8) * ROWS + lr) = make_float2(acc[m][n][2], acc[m][n][3]);
                }
        } else if (glu) {  // tile i: rows (n = 2i) gate, (n = 2i + 1) up of activation columns tile*8 + 2t, +1
            bf16* act = reinterpret_cast<bf16*>(c);
#pragma unroll
            for (int i = 0; i < 2; i++) {
                if (!(i == 0 ? e_v0 : e_v1)) continue;
                const int col = (e_row0 + i * 16) / 2 + 2 * t;
#pragma unroll
                for (int m = 0; m < MT; m++)
#pragma unroll
                    for (int h = 0; h < 2; h++) {
                        const int tk = e_tok0 + tokw + m * 16 + g + h * 8;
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
                if (!((n < 2) ? e_v0 : e_v1)) continue;
                const int r = e_row0 + n * 8 + 2 * t;
#pragma unroll
                for (int m = 0; m < MT; m++)
#pragma unroll
                    for (int h = 0; h < 2; h++) {
                        const int tk = e_tok0 + tokw + m * 16 + g + h * 8;
                        if (tk < T)
                            *reinterpret_cast<float2*>(c + (size_t)tk * ldc + r) =
                                make_float2(acc[m][n][2 * h], acc[m][n][2 * h + 1]);
                    }
            }
        }
        if (!more) break;
    }
}

// init step with the C quad of the record (4 distinct PTX registers: ptxas uses the LDS.128 quad)
__device__ __forceinline__ void mma_s8u8_initq(uint32_t c[4], const uint32_t a[4], uint32_t b0, uint32_t b1, const float4 q) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.u8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, "
        "{%8,%9}, {%10,%11,%12,%13};"
        : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(__float_as_uint(q.x)),
          "r"(__float_as_uint(q.y)), "r"(__float_as_uint(q.z)), "r"(__float_as_uint(q.w)));
}

template <uint32_t M> __device__ __forceinline__ uint32_t and_v(uint32_t a) {
    uint32_t r;
    asm volatile("and.b32 %0, %1, %2;" : "=r"(r) : "r"(a), "n"(M));
    return r;
}
__device__ __forceinline__ uint4 ldg_v(const uint4* p) {
    uint4 r;
    asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
    return r;
}
__device__ __forceinline__ uint4 ldg_v_na(const uint4* p) {  // streamed once per block: no L1 allocation
    uint4 r;
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
    return r;
}

template <uint32_t M, uint32_t X> __device__ __forceinline__ uint32_t andxor_v(uint32_t a) {
    uint32_t r;  // (a & M) ^ X: one LOP3
    asm volatile("lop3.b32 %0, %1, %2, %3, 0x6A;" : "=r"(r) : "r"(a), "n"(M), "n"(X));
    return r;
}
__device__ __forceinline__ void mma_s8s8_initq(uint32_t c[4], const uint32_t a[4], uint32_t b0, uint32_t b1, const uint4 q) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, "
        "{%8,%9}, {%10,%11,%12,%13};"
        : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(q.x), "r"(q.y), "r"(q.z), "r"(q.w));
}
// x tile rows of 144 B (128 B + 16 B pad): ldmatrix rows of a matrix land in 8 distinct 16-B bank
// groups without an XOR swizzle, so every per-step offset is an immediate
constexpr int kXRow = 144;
template <int WT, int TB, int G, int HM, int NST = STAGES, int OPT = 0>
constexpr size_t i8v_smem() {
    return (size_t)NST * TB * kXRow + (size_t)NST * (TB / 16) * v_blk<G, HM == 1>() * 16 + 4 * 8 * 64 + 16 + 16 * NST + 16 + 4 * 32 +
           ((OPT & 524288) ? (size_t)NST * 8 * 4 * 32 * 16 : 0);
}

// gemm_i8c_kernel: thread 0 decodes stream-K unit u (fields u, tile, kb, nk, part, rbi, tbi) into ring slot
// sl, releases tag n + 1 at tg and fetches the next unit id (returned); out of line so the integer
// divisions stay out of the K loop's register allocation
__device__ __noinline__ int i8c_publish(int u, int n, unsigned sl, unsigned tg, int total, int full, int parts, int nkt,
                                        int grp_rows, int rb, int tbn, int* ctr) {
    int f[7] = {u, 0, 0, 0, 0, 0, 0};
    if (u < total) {
        int tile, kb, ke, part;
        if (u < full) {
            tile = u; kb = 0; ke = nkt; part = -1;
        } else {
            const int r = (u - full) / parts;
            part = (u - full) % parts;
            tile = full + r;
            kb = part * nkt / parts;
            ke = (part + 1) * nkt / parts;
        }
        const int GRP = min(grp_rows, rb);
        const int grp = tile / (GRP * tbn);
        const int gsz = min(GRP, rb - grp * GRP), idx = tile - grp * GRP * tbn;
        f[1] = tile; f[2] = kb; f[3] = ke - kb; f[4] = part; f[5] = grp * GRP + idx % gsz; f[6] = idx / gsz;
    }
    asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};" ::"r"(sl), "r"(f[0]), "r"(f[1]), "r"(f[2]), "r"(f[3]) : "memory");
    asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};" ::"r"(sl + 16), "r"(f[4]), "r"(f[5]), "r"(f[6]), "r"(0) : "memory");
    asm volatile("st.release.cta.shared.u32 [%0], %1;" ::"r"(tg), "r"(n + 1) : "memory");
    return atomicAdd(ctr, 1);
}

template <int WT, int TB, int G, int HM, int MINB = 1, int NST = STAGES, int OPT = 0>
__global__ void __launch_bounds__(kThreads, MINB) gemm_i8v_kernel(const uint4* __restrict__ wq,
                                                           const bf16* __restrict__ ws, int N, int K,
                                                           const int8_t* __restrict__ x,
                                                           const float4* __restrict__ xsc, int T,
                                                           float* __restrict__ c, int ldc, bool glu,
                                                           int* __restrict__ ctr, float* __restrict__ wsp,
                                                           int full, int parts, int grp_rows,
                                                           int8_t* __restrict__ gq, float* __restrict__ gqs, bool o16) {
    extern __shared__ __align__(128) uint4 dyn_smem[];
    __shared__ int s_unit, s_skf;
    __shared__ float s_gred[2][TB][8];  // GLU quantization: per-warp amax / int sums per token
    constexpr int NWB = 3;
    constexpr int SUB = BKI / G, KS = 4 / SUB;  // sub-groups per stage, k32 steps per sub-group
    constexpr bool MB = OPT & 1, PF = OPT & 2;
    constexpr bool CSL = OPT & 8;  // continuous stream across units (requires MB, nk >= 3)
    static_assert(!CSL || MB, "CSL needs the mbarrier pipeline");
    constexpr bool C1 = OPT & 4096;  // single accumulator set, immediate flush
    constexpr int NSL = (OPT & 8192) ? 32 : (OPT & 16384) ? 256 : (OPT & 2097152) ? 64 : (OPT & 4194304) ? 128
                      : (OPT & 8388608) ? 16 : 0;  // mbarrier spin back-off (ns)
    constexpr bool WSM = OPT & 524288;          // weight words through shared memory (x stream)
    constexpr bool NAL = OPT & 16777216;        // weight LDGs without L1 allocation
    constexpr bool CS2 = OPT & 1048576;         // one load stream across unit boundaries (needs WSM, MB)
    static_assert(!WSM || !CSL, "WSM replaces the register weight stream CSL switches");
    constexpr bool SKF = OPT & 131072;          // in-kernel stream-K fixup (tickets in ctr[1 + split tile])
    constexpr bool SEP = OPT & 65536;           // ... without the block barrier (spin on a published unit id)
    constexpr bool EP = (OPT & 32768) || SEP;  // next unit's prologue in the last stage (needs MB)
    static_assert(!EP || (MB && !CSL), "EP needs the mbarrier pipeline");
    constexpr int AB = OPT & ~15 & ~4096 & ~8192 & ~16384 & ~32768 & ~65536 & ~131072 & ~524288 & ~1048576 & ~2097152 &
                       ~4194304 & ~8388608 & ~16777216;  // ablation bits (bench only)
    constexpr bool HI = HM == 1, HS = HM == 2;  // HI: C_hi records; HS: high nibbles as signed 16 w
    constexpr int KN = v_kinds<HI>(), BLK = v_blk<G, HI>();
    constexpr int WR = 8 / WT, MT = TB / WT / 16, ROWS = block_rows<WT>();
    constexpr int XST = TB * kXRow, RST = (TB / 16) * BLK * 16;  // bytes per stage: x tile, records
    constexpr int NXI = TB * 8 / kThreads, NRI = ((TB / 16) * BLK + kThreads - 1) / kThreads;
    static_assert(MT >= 1 && TB % (16 * WT) == 0, "token tile");
    static_assert(G == 32 || G == 64 || G == 128, "group");
    static_assert(TB * 8 % kThreads == 0, "x chunks per thread");
    static_assert(NWB - 1 <= NST - 1, "weight prefetch distance");
    char* const smb = reinterpret_cast<char*>(dyn_smem);
    const unsigned sm0 = __cvta_generic_to_shared(smb);                 // x stages [NST][TB][144 B]
    const unsigned srec0 = sm0 + NST * XST;                             // records [NST][TB / 16][BLK]
    const unsigned ssm0 = srec0 + NST * RST;                            // weight scales [NWB + 1][8][64 B]
    const unsigned mb0 = ssm0 + 4 * 8 * 64 + 16;                        // mbarriers full[NST], empty[NST]
    const unsigned wsm0 = mb0 + 16 * NST + 16 + 4 * 32;                // WSM: weight words [NST][8 warps][4][32 lanes]
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int wr = warp % WR, wt = warp / WR;
    const int g = lane >> 2, t = lane & 3;
    const int nkt = K / BKI;
    const int groups = K >> 7;
    const int rb = (N + ROWS - 1) / ROWS;
    const int tiles = rb * ((T + TB - 1) / TB);
    const int total = full + (tiles - full) * parts;
    const int tokw = wt * (TB / WT);
    // lane parts of the smem reads: ldmatrix row (tokens r, r + 8 of a 16-token tile) and the chunk
    // of the lane's 8 x 8 matrix, record pair g of the warp's first 16-token tile, scale words
    const unsigned a_lane = sm0 + (tokw + (lane & 7) + ((lane >> 3) & 1) * 8) * kXRow + (lane >> 4) * 16;
    const unsigned r_lane = srec0 + (tokw / 16) * BLK * 16 + g * 16;
    const unsigned s_lane = ssm0 + wr * 64 + t * 4;

    int tile, kb, nk, part, row0, tok0;
    bool v0, v1;
    // per-unit running sources of this thread (decode sets them, each stage advances them)
    const int8_t* xg[NXI];
    bool xok[NXI];
    const float4* rg[NRI];
    bool rok[NRI];
    const uint4 *wg0, *wg1;  // packed weight words, row tiles rt0 / rt0 + 1 (stage = 2 chunks = 64 uint4)
    const bf16* sg;          // weight-scale row of this lane (lane < 4 of the wt == 0 warps)
    int kx = 0, kw = 0;      // global counts of issued stage loads: x / records, weight scales
    auto ptr_q = [&](int rbi_, int kb_) {  // weight words of row block rbi_ from stage kb_
        const int rt = (rbi_ * ROWS + wr * 32) / 16;
        wg0 = wq + ((size_t)(rt < N / 16 ? rt : 0) * (K / 64) + kb_ * 2) * 32 + lane;
        wg1 = wq + ((size_t)(rt + 1 < N / 16 ? rt + 1 : 0) * (K / 64) + kb_ * 2) * 32 + lane;
    };
    auto ptr_s = [&](int rbi_, int kb_) {  // weight-scale row of row block rbi_ from stage kb_
        const int rt = (rbi_ * ROWS + wr * 32) / 16;
        const bool a0 = rt < N / 16, a1 = rt + 1 < N / 16;
        sg = ws + (size_t)((lane < 2 ? a0 : a1) ? rt + (lane >> 1 & 1) : 0) * groups * 16 + kb_ * 16 + (lane & 1) * 8;
    };
    auto ptr_x = [&](int tok0_, int kb_) {
#pragma unroll
        for (int i = 0; i < NXI; i++) {
            const int idx = tid + i * kThreads, tok = tok0_ + (idx >> 3);
            xg[i] = x + (size_t)min(tok, T - 1) * K + kb_ * BKI + (idx & 7) * 16;
            xok[i] = tok < T;
        }
#pragma unroll
        for (int i = 0; i < NRI; i++) {
            const int idx = tid + i * kThreads, tt = (tok0_ >> 4) + idx / BLK;
            rok[i] = tt * 16 < T;
            rg[i] = xsc + ((size_t)(rok[i] ? tt : 0) * groups + kb_) * BLK + idx % BLK;
        }
    };
    auto set_unit = [&](int tile_, int kb_, int nk_, int part_, int rbi_, int tbi_) {
        tile = tile_; kb = kb_; nk = nk_; part = part_;
        row0 = rbi_ * ROWS + wr * 32;
        tok0 = tbi_ * TB;
        const int rt0 = row0 / 16;
        v0 = rt0 < N / 16;
        v1 = rt0 + 1 < N / 16;
    };
    auto decode = [&](int u, bool with_ptr = true) {
        (void)with_ptr;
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
        row0 = rbi * ROWS + wr * 32;
        tok0 = tbi * TB;
        const int rt0 = row0 / 16;
        v0 = rt0 < N / 16;
        v1 = rt0 + 1 < N / 16;
        if (EP && !with_ptr) return;
        wg0 = wq + ((size_t)(v0 ? rt0 : 0) * (K / 64) + kb * 2) * 32 + lane;
        wg1 = wq + ((size_t)(v1 ? rt0 + 1 : 0) * (K / 64) + kb * 2) * 32 + lane;
        sg = ws + (size_t)((lane < 2 ? v0 : v1) ? rt0 + (lane >> 1 & 1) : 0) * groups * 16 + kb * 16 + (lane & 1) * 8;
#pragma unroll
        for (int i = 0; i < NXI; i++) {
            const int idx = tid + i * kThreads, tok = tok0 + (idx >> 3);
            xg[i] = x + (size_t)min(tok, T - 1) * K + kb * BKI + (idx & 7) * 16;
            xok[i] = tok < T;
        }
#pragma unroll
        for (int i = 0; i < NRI; i++) {
            const int idx = tid + i * kThreads, tt = (tok0 >> 4) + idx / BLK;
            rok[i] = tt * 16 < T;
            rg[i] = xsc + ((size_t)(rok[i] ? tt : 0) * groups + kb) * BLK + idx % BLK;
        }
    };
    // CS2: the load stream's unit (sequence xs_n, stages left xs_left) and the on-demand unit ring
    int xs_n = -1, xs_left = 0, pub_n = 0, nxt2 = 0;
    bool xs_done = false;
    const unsigned ur2 = mb0 + 16 * NST;  // ring: tags[4], slots[4][8 ints] (same place as the CSL ring)
    auto cs_get = [&](int n, int f[7]) {
        const unsigned tg = ur2 + (n & 3) * 4, sl = ur2 + 16 + (n & 3) * 32;
        if (tid == 0 && n > pub_n) {
            nxt2 = i8c_publish(nxt2, n, sl, tg, total, full, parts, nkt, grp_rows, rb, (T + TB - 1) / TB, ctr);
            pub_n = n;
        } else if (tid != 0) {
            uint32_t v;
            do {
                asm volatile("ld.acquire.cta.shared.u32 %0, [%1];" : "=r"(v) : "r"(tg) : "memory");
            } while (v != (uint32_t)(n + 1));
        }
        int dummy;
        asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(f[0]), "=r"(f[1]), "=r"(f[2]), "=r"(f[3]) : "r"(sl) : "memory");
        asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(f[4]), "=r"(f[5]), "=r"(f[6]), "=r"(dummy) : "r"(sl + 16) : "memory");
        (void)dummy;
    };
    auto load_x = [&]() {  // x tile + records of the next stage into buffer kx % NST, advance
        if constexpr (CS2) {  // the stream moves to the next unit by itself
            while (xs_left == 0 && !xs_done) {
                int f[7];
                cs_get(++xs_n, f);
                if (f[0] >= total) {
                    xs_done = true;
                } else {
                    ptr_x(f[6] * TB, f[2]);
                    ptr_q(f[5], f[2]);
                    ptr_s(f[5], f[2]);
                    xs_left = f[3];
                }
            }
            if (xs_done) return;
        }
        const int stage = kx % NST;
#pragma unroll
        for (int i = 0; i < NXI; i++) {
            const int idx = tid + i * kThreads;
            if (MB && i == 0 && kx >= NST) {  // the buffer's previous stage must be consumed by all warps
                const unsigned eb = mb0 + NST * 8 + stage * 8;
                const unsigned par = ((kx / NST) + 1) & 1;
                uint32_t ok;
                do {
                    asm volatile("{ .reg .pred p; mbarrier.test_wait.parity.shared.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }"
                                 : "=r"(ok) : "r"(eb), "r"(par) : "memory");
                    if (NSL && !ok) __nanosleep(NSL);
                } while (!ok);
            }
            const unsigned d = sm0 + stage * XST + (idx >> 3) * kXRow + (idx & 7) * 16;
            if (!(AB & 128)) asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(d), "l"(xg[i]), "r"(xok[i] ? 16 : 0));
            xg[i] += BKI;
        }
#pragma unroll
        for (int i = 0; i < NRI; i++) {
            const int idx = tid + i * kThreads;
            if ((TB / 16) * BLK % kThreads == 0 || idx < (TB / 16) * BLK) {
                const unsigned d = srec0 + stage * RST + idx * 16;
                if (!(AB & 128)) asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(d), "l"(rg[i]), "r"(rok[i] ? 16 : 0));
            }
            rg[i] += BLK;
        }
        if constexpr (WSM) {  // this lane's 4 packed weight words of the stage (row tiles rt0, rt0 + 1, 2 chunks)
            const unsigned d = wsm0 + ((stage * 8 + warp) * 4 * 32 + lane) * 16;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 16;" ::"r"(d), "l"(wg0));
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 16;" ::"r"(d + 32 * 16), "l"(wg0 + 32));
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 16;" ::"r"(d + 2 * 32 * 16), "l"(wg1));
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 16;" ::"r"(d + 3 * 32 * 16), "l"(wg1 + 32));
            wg0 += 64;
            wg1 += 64;
        }
        if constexpr (CS2) {  // weight-scale rows of the same stage (ring by global stage)
            if (wt == 0 && lane < 4) {
                const unsigned d = ssm0 + ((kx & 3) * 8 + wr) * 64 + lane * 16;
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 16;" ::"r"(d), "l"(sg));
            }
            sg += 16;
            xs_left--;
        }
        if constexpr (MB) {
            const unsigned fb = mb0 + stage * 8;  // full[stage]: completes when every thread's copies landed
            asm volatile("cp.async.mbarrier.arrive.noinc.shared.b64 [%0];" ::"r"(fb));
        }
        kx++;
    };
    auto load_w = [&]() {  // weight-scale rows of stage kw (16 B x 4 per row warp), advance
        if constexpr (CS2) return;  // (part of the load stream)
        if (wt == 0 && lane < 4) {
            const unsigned d = ssm0 + ((kw & 3) * 8 + wr) * 64 + lane * 16;  // ring by global stage
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 16;" ::"r"(d), "l"(sg));
        }
        sg += 16;
        kw++;
    };
    uint4 qw[4];  // packed weight words of the next stage (in flight; unpacked at the stage top)
    auto load_wreg = [&]() {  // volatile: stays behind the (volatile) unpack of the previous words
        if constexpr (WSM) return;
        if (AB & 64) {
            qw[0] = make_uint4(tid, 1, 2, 3); qw[1] = make_uint4(4, tid, 6, 7); qw[2] = make_uint4(8, 9, tid, 11); qw[3] = make_uint4(12, 13, 14, tid);
        } else {
        if constexpr (NAL) {
            qw[0] = ldg_v_na(wg0);
            qw[1] = ldg_v_na(wg0 + 32);
            qw[2] = ldg_v_na(wg1);
            qw[3] = ldg_v_na(wg1 + 32);
        } else {
            qw[0] = ldg_v(wg0);
            qw[1] = ldg_v(wg0 + 32);
            qw[2] = ldg_v(wg1);
            qw[3] = ldg_v(wg1 + 32);
        }
        }
        wg0 += 64;
        wg1 += 64;
    };
    auto prologue = [&]() {
        if constexpr (CS2) {
#pragma unroll
            for (int s = 0; s < NST - 1; s++) load_x();
            return;
        }
#pragma unroll
        for (int s = 0; s < NST - 1; s++) {
            if (s < nk && s < NWB - 1) load_w();
            if (s < nk) load_x();
            cp_async_commit();
        }
        load_wreg();
    };
    // magic accumulator start of the signed high-nibble tiles, read from shared memory once per stage:
    // a constant would be rematerialized by ptxas into every init MMA's C quad (4 MOVs each)
    uint4* const mq_s = reinterpret_cast<uint4*>(smb + NST * XST + NST * RST + 4 * 8 * 64);
    if (HS && tid == 0) *mq_s = make_uint4(kMagicBits, kMagicBits, kMagicBits, kMagicBits);
    const unsigned ur0 = mb0 + 16 * NST;  // CSL unit ring: tags[4], then 4 slots of 8 ints
    int nun = 0, nxt = 0;                 // CSL: sequence number of the current unit; (thread 0) next unit id
    int ep_next = 0, ep_u = 0;            // EP: (thread 0) fetched next unit id; next unit id of all threads
    int ep_nk = 0;                        // EP: stages of the next unit
    auto sep_pub = [&](int n, int u) {    // SEP (thread 0): unit id of unit sequence n into ring slot n & 3
        asm volatile("st.shared.u32 [%0], %1;" ::"r"(ur0 + 16 + (n & 3) * 4), "r"(u) : "memory");
        asm volatile("st.release.cta.shared.u32 [%0], %1;" ::"r"(ur0 + (n & 3) * 4), "r"(n + 1) : "memory");
    };
    auto sep_get = [&](int n) -> int {
        uint32_t v;
        do {
            asm volatile("ld.acquire.cta.shared.u32 %0, [%1];" : "=r"(v) : "r"(ur0 + (n & 3) * 4) : "memory");
        } while (v != (uint32_t)(n + 1));
        uint32_t u;
        asm volatile("ld.shared.u32 %0, [%1];" : "=r"(u) : "r"(ur0 + 16 + (n & 3) * 4) : "memory");
        return (int)u;
    };
    auto ring_read = [&](int n, int f[7], bool spin) {
        const unsigned tg = ur0 + (n & 3) * 4, sl = ur0 + 16 + (n & 3) * 32;
        if (spin) {
            uint32_t v;
            do {
                asm volatile("ld.acquire.cta.shared.u32 %0, [%1];" : "=r"(v) : "r"(tg) : "memory");
            } while (v != (uint32_t)(n + 1));
        }
        asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(f[0]), "=r"(f[1]), "=r"(f[2]), "=r"(f[3]) : "r"(sl) : "memory");
        int dummy;
        asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(f[4]), "=r"(f[5]), "=r"(f[6]), "=r"(dummy) : "r"(sl + 16) : "memory");
        (void)dummy;
    };
    if (MB && tid == 0)
        for (int b = 0; b < NST; b++) {
            asm volatile("mbarrier.init.shared.b64 [%0], %1;" ::"r"(mb0 + b * 8), "r"(kThreads));
            asm volatile("mbarrier.init.shared.b64 [%0], %1;" ::"r"(mb0 + NST * 8 + b * 8), "r"(8));
        }
    int gsc = 0;  // global count of consumed stages (buffer gsc % NST, phase gsc / NST)
    bool first = true;
    for (;;) {
        if (first) {
            first = false;
            if constexpr (CS2) {
                if (tid == 0) {
                    for (int i = 0; i < 4; i++) asm volatile("st.shared.u32 [%0], %1;" ::"r"(ur2 + i * 4), "r"(0) : "memory");
                    nxt2 = i8c_publish(atomicAdd(ctr, 1), 0, ur2 + 16, ur2, total, full, parts, nkt, grp_rows, rb,
                                       (T + TB - 1) / TB, ctr);
                }
                __syncthreads();
                int f[7];
                cs_get(0, f);
                if (f[0] >= total) break;
                set_unit(f[1], f[2], f[3], f[4], f[5], f[6]);  // (the load stream enters unit 0 in prologue())
            } else if constexpr (CSL) {
                if (tid == 0) {
                    for (int i = 0; i < 4; i++) asm volatile("st.shared.u32 [%0], %1;" ::"r"(ur0 + i * 4), "r"(0) : "memory");
                    nxt = i8c_publish(atomicAdd(ctr, 1), 0, ur0 + 16, ur0, total, full, parts, nkt, grp_rows, rb,
                                      (T + TB - 1) / TB, ctr);
                }
                __syncthreads();
                int f[7];
                ring_read(0, f, false);
                if (f[0] >= total) break;
                set_unit(f[1], f[2], f[3], f[4], f[5], f[6]);
                ptr_q(f[5], f[2]);
                ptr_s(f[5], f[2]);
                ptr_x(f[6] * TB, f[2]);
            } else {
                if (tid == 0) {
                    s_unit = atomicAdd(ctr, 1);
                    if (SEP)
                        for (int i = 0; i < 4; i++) asm volatile("st.shared.u32 [%0], %1;" ::"r"(ur0 + i * 4), "r"(0) : "memory");
                }
                __syncthreads();
                if (s_unit >= total) break;
                decode(s_unit);
            }
            prologue();
        }
        float acc[MT][4][4];
#pragma unroll
        for (int m = 0; m < MT; m++)
#pragma unroll
            for (int n = 0; n < 4; n++)
#pragma unroll
                for (int e = 0; e < 4; e++) acc[m][n][e] = 0.f;
        uint32_t cc[C1 ? 1 : 2][4][4];  // ring of integer accumulator sets (tile parity)
        static_assert((SUB * MT) % 2 == 0, "tile ring parity");
        auto load_sw = [&](int kcs, float swf[4][2]) {  // tile n/2, rows (n & 1) * 8 + 2t, +1; HI: odd n / 16
            const unsigned a = s_lane + (kcs & 3) * 8 * 64;
#pragma unroll
            for (int n = 0; n < 4; n++) {
                const uint32_t v = *reinterpret_cast<const uint32_t*>(smb + (a - sm0) + n * 16);
                const float2 f = __bfloat1622float2(*reinterpret_cast<const bf162*>(&v));
                swf[n][0] = ((HI || HS) && (n & 1)) ? f.x * 0.0625f : f.x;
                swf[n][1] = ((HI || HS) && (n & 1)) ? f.y * 0.0625f : f.y;
            }
        };
        auto flush = [&](int m, const uint32_t cm[4][4], const float4 r, const float swf[4][2]) {
#pragma unroll
            for (int n = 0; n < 4; n++)
#pragma unroll
                for (int e = 0; e < 4; e++) {
                    const float f = __int_as_float(cm[n][e]);
                    const float sx = (e >> 1) ? r.z : r.x, nm = (e >> 1) ? r.w : r.y;
                    if (AB & 256) acc[m][n][e] = fmaf(f, sx, acc[m][n][e]);
                    else acc[m][n][e] = fmaf(fmaf(f, sx, nm), swf[n][e & 1], acc[m][n][e]);
                }
        };
        float4 rec[2];  // ring: scales of tiles j - 1, j (slot j & 1); slot 1 carries a stage's last tile
        float sw[4][2];  // weight scales; at the top of a stage still the previous stage's (deferred flush)
        for (int kc = 0; kc < nk; kc++) {
            const int stage = gsc % NST;
            if constexpr (MB) {
                const unsigned fb = mb0 + stage * 8, par = (gsc / NST) & 1;
                uint32_t ok;
                do {
                    asm volatile("{ .reg .pred p; mbarrier.test_wait.parity.shared.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }"
                                 : "=r"(ok) : "r"(fb), "r"(par) : "memory");
                    if (NSL && !ok) __nanosleep(NSL);
                } while (!ok);
            } else {
                cp_async_wait<NST - 2>();
                __syncthreads();
            }
            bool nv = false;  // CSL: a next unit exists (read at kc = nk - 2)
            if constexpr (EP) {
                if (tid == 0 && kc == max(0, nk - (SEP ? 4 : 3))) ep_next = atomicAdd(ctr, 1);
                if (SEP && tid == 0 && kc == max(0, nk - 2)) sep_pub(nun + 1, ep_next);
                if (kc == nk - 1) {
                    if constexpr (SEP) {
                        ep_u = sep_get(nun + 1);
                    } else {
                        if (tid == 0) s_unit = ep_next;
                        __syncthreads();  // every warp is past stage nk - 2: its buffers may be refilled
                        ep_u = s_unit;
                    }
                    if (ep_u < total) {  // sources of the next unit (this unit's are dead now)
                        const int c_tile = tile, c_kb = kb, c_nk = nk, c_part = part, c_row0 = row0, c_tok0 = tok0;
                        const bool c_v0 = v0, c_v1 = v1;
                        decode(ep_u);
                        ep_nk = nk;
                        tile = c_tile; kb = c_kb; nk = c_nk; part = c_part; row0 = c_row0; tok0 = c_tok0; v0 = c_v0; v1 = c_v1;
                        if constexpr (SEP) {  // stage 0 now (its buffer held stage nk - 3), stage 1 mid-stage
                            if (ep_nk > 0) { load_w(); load_x(); }
                        } else {
#pragma unroll
                            for (int s2 = 0; s2 < NST - 1; s2++)
                                if (s2 < ep_nk) { if (s2 < NWB - 1) load_w(); load_x(); }
                        }
                    }
                }
            }
            if constexpr (CSL) {
                if (tid == 0 && kc == 1)
                    nxt = i8c_publish(nxt, nun + 1, ur0 + 16 + ((nun + 1) & 3) * 32, ur0 + ((nun + 1) & 3) * 4, total, full,
                                      parts, nkt, grp_rows, rb, (T + TB - 1) / TB, ctr);
                if (kc >= nk - 2) {
                    int f[7];
                    ring_read(nun + 1, f, kc == nk - 2);
                    nv = f[0] < total;
                    if (nv && kc == nk - 2) ptr_s(f[5], f[2]);  // weight-scale stream moves to the next unit
                }
            }
            if (kc + NWB - 1 < nk || (CSL && nv)) load_w();
            cp_async_commit();
            // B fragments of the whole stage: bw[sub][n][ks] for row tile n (0/1: rows 0-7 / 8-15 of
            // 16-row tile 0, 2/3: tile 1); afterwards qw is free for the next stage's weights
            uint32_t bw[WSM ? 1 : SUB][4][KS][2];
            if constexpr (!WSM) {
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
                        if constexpr (HS) {
                            bw[sub][2 * i + 1][ks][0] = andxor_v<M4H, 0x80808080u>(w0);
                            bw[sub][2 * i + 1][ks][1] = andxor_v<M4H, 0x80808080u>(w1);
                        } else if constexpr (HI) {
                            bw[sub][2 * i + 1][ks][0] = and_v<M4H>(w0);
                            bw[sub][2 * i + 1][ks][1] = and_v<M4H>(w1);
                        } else {
                            bw[sub][2 * i + 1][ks][0] = (w0 >> 4) & M4;
                            bw[sub][2 * i + 1][ks][1] = (w1 >> 4) & M4;
                        }
                    }
            }
            if (kc + 1 < nk) {
                load_wreg();
            } else if (EP && ep_u < total) {  // weight registers: stage 0 of the next unit
                load_wreg();
            } else if (CSL && nv) {  // weight registers: first stage of the next unit
                int f[7];
                ring_read(nun + 1, f, false);
                ptr_q(f[5], f[2]);
                load_wreg();
            }
            const unsigned xa = a_lane + stage * XST, ra = r_lane + stage * RST;
            uint4 mq;
            if constexpr (HS) mq = *mq_s;
            uint32_t af[2][KS][4];  // PF: A fragments of tiles j (slot j & 1) and j + 1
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
                uint32_t bws[4][KS][2];  // WSM: this sub-group's B fragments, unpacked from shared memory
                if constexpr (WSM) {
                    constexpr uint32_t M4 = 0x0F0F0F0Fu, M4H = 0xF0F0F0F0u;
                    const char* wb = smb + (wsm0 - sm0) + ((stage * 8 + warp) * 4 * 32 + lane) * 16;
#pragma unroll
                    for (int i = 0; i < 2; i++)
#pragma unroll
                        for (int ks = 0; ks < KS; ks++) {
                            const int s = sub * KS + ks;
                            const uint4 q = *reinterpret_cast<const uint4*>(wb + (2 * i + (s >> 1)) * 32 * 16);
                            const uint32_t w0 = (s & 1) ? q.z : q.x, w1 = (s & 1) ? q.w : q.y;
                            bws[2 * i][ks][0] = and_v<M4>(w0);
                            bws[2 * i][ks][1] = and_v<M4>(w1);
                            if constexpr (HS) {
                                bws[2 * i + 1][ks][0] = andxor_v<M4H, 0x80808080u>(w0);
                                bws[2 * i + 1][ks][1] = andxor_v<M4H, 0x80808080u>(w1);
                            } else {
                                bws[2 * i + 1][ks][0] = (w0 >> 4) & M4;
                                bws[2 * i + 1][ks][1] = (w1 >> 4) & M4;
                            }
                        }
                }
                auto bwv = [&](int n, int ks, int h) -> uint32_t { return WSM ? bws[n][ks][h] : bw[WSM ? 0 : sub][n][ks][h]; };
#pragma unroll
                for (int m = 0; m < MT; m++) {
                    const int j = sub * MT + m;
                    const unsigned rm = ra + (m * BLK + sub * KN * 8) * 16;
                    const float4* rp = reinterpret_cast<const float4*>(smb + (rm - sm0));
                    float4 cq, cqh;
                    if (AB & 32) {
                        cq = make_float4(__int_as_float(kMagicBits), __int_as_float(kMagicBits), __int_as_float(kMagicBits + j), __int_as_float(kMagicBits));
                        cqh = cq;
                        rec[j & 1] = make_float4(1e-3f * (j + 1), -kMagic * 1e-3f, 2e-3f, -kMagic * 2e-3f);
                    } else {
                        cq = rp[0];
                        cqh = HI ? rp[8] : cq;
                        rec[j & 1] = rp[(KN - 1) * 8];
                    }
                    uint32_t (*cj)[4] = cc[C1 ? 0 : (j & 1)];
                    if (PF && j + 1 < SUB * MT) load_a(j + 1, af[(j + 1) & 1]);
#pragma unroll
                    for (int ks = 0; ks < KS; ks++) {
                        uint32_t a[4];
                        const int s = sub * KS + ks;
                        if constexpr (PF) {
#pragma unroll
                            for (int q = 0; q < 4; q++) a[q] = af[j & 1][ks][q];
                        } else if (AB & 16) {
                            a[0] = 0x01010101u * (m + 1) + s; a[1] = 0x02020202u + kc; a[2] = 0x03030303u + sub; a[3] = 0x04040404u + j;
                        } else {
                            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                                         : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3]) : "r"(xa + m * 16 * kXRow + s * 32));
                        }
#pragma unroll
                        for (int n = 0; n < 4; n++) {
                            if (HS && (n & 1)) {
                                if (ks == 0) mma_s8s8_initq(cj[n], a, bwv(n, ks, 0), bwv(n, ks, 1), mq);
                                else mma_s8(cj[n], a, bwv(n, ks, 0), bwv(n, ks, 1));
                            } else {
                                if (ks == 0) mma_s8u8_initq(cj[n], a, bwv(n, ks, 0), bwv(n, ks, 1), (n & 1) ? cqh : cq);
                                else mma_s8u8(cj[n], a, bwv(n, ks, 0), bwv(n, ks, 1));
                            }
                        }
                    }
                    if constexpr (C1) {
                        if (j == 0) load_sw(gsc, sw);
                        flush(m, cc[0], rec[j & 1], sw);
                    } else if (j == 0) {
                        if (kc > 0) flush(MT - 1, cc[1], rec[1], sw);
                        load_sw(gsc, sw);  // after the previous stage's last flush: no second register set
                    } else {
                        flush((j - 1) % MT, cc[(j - 1) & 1], rec[(j - 1) & 1], sw);
                    }
                    if (j == MT - 1) {  // next x stage, issued away from the barrier
                        if (CS2 || kc + NST - 1 < nk) {
                            load_x();
                        } else if (SEP && kc == nk - 1 && ep_u < total && ep_nk > 1) {  // next unit's stage 1
                            load_w();
                            load_x();
                        } else if (CSL && nv) {
                            if (kc == nk - 2) {
                                int f[7];
                                ring_read(nun + 1, f, false);
                                ptr_x(f[6] * TB, f[2]);
                            }
                            load_x();
                        }
                        cp_async_commit();
                    }
                }
            }
            if constexpr (MB) {  // this warp is done with the stage's buffer
                __syncwarp();
                if (lane == 0) {
                    uint64_t st;
                    asm volatile("mbarrier.arrive.shared.b64 %0, [%1];" : "=l"(st) : "r"(mb0 + NST * 8 + stage * 8) : "memory");
                }
            }
            gsc++;
        }
        if (!C1 && nk > 0) flush(MT - 1, cc[C1 ? 0 : 1], rec[1], sw);
        const int e_part = part, e_tile = tile, e_row0 = row0, e_tok0 = tok0;
        const bool e_v0 = v0, e_v1 = v1;
        bool more;
        if constexpr (EP) {  // the next unit's first stages are in flight since the last stage's top
            more = ep_u < total;
            if (nk == 0) {  // (no last stage ran: fetch now)
                if constexpr (SEP) {
                    if (tid == 0) sep_pub(nun + 1, atomicAdd(ctr, 1));
                    ep_u = sep_get(nun + 1);
                } else {
                    if (tid == 0) s_unit = atomicAdd(ctr, 1);
                    __syncthreads();
                    ep_u = s_unit;
                }
                more = ep_u < total;
                if (more) { decode(ep_u); prologue(); }
                ep_u = total;  // unit variables already set
            }
            if constexpr (SEP) nun++;
        } else if constexpr (CS2) {  // the next unit's first stages are already in flight
            int f[7];
            cs_get(nun + 1, f);
            more = f[0] < total;
            if (more) set_unit(f[1], f[2], f[3], f[4], f[5], f[6]);
            nun++;
        } else if constexpr (CSL) {  // the next unit's first stages are already in flight
            int f[7];
            ring_read(nun + 1, f, true);
            more = f[0] < total;
            if (more) set_unit(f[1], f[2], f[3], f[4], f[5], f[6]);
            nun++;
        } else {
            cp_async_wait<0>();
            __syncthreads();
            if (tid == 0) s_unit = atomicAdd(ctr, 1);
            __syncthreads();
            more = s_unit < total;
            if (more) {
                decode(s_unit);
                prologue();
            }
        }

        if (AB & 512) {
            float sacc = 0.f;
#pragma unroll
            for (int m = 0; m < MT; m++)
#pragma unroll
                for (int n = 0; n < 4; n++)
#pragma unroll
                    for (int e = 0; e < 4; e++) sacc += acc[m][n][e];
            if (sacc == 12345.678f) c[tid] = sacc;
        } else if (e_part >= 0) {
            float* pw = wsp + ((size_t)(e_tile - full) * parts + e_part) * ROWS * TB;
#pragma unroll
            for (int m = 0; m < MT; m++)
#pragma unroll
                for (int n = 0; n < 4; n++) {
                    const int lt = tokw + m * 16 + g, lr = wr * 32 + n * 8 + 2 * t;
                    *reinterpret_cast<float2*>(pw + (size_t)lt * ROWS + lr) = make_float2(acc[m][n][0], acc[m][n][1]);
                    *reinterpret_cast<float2*>(pw + (size_t)(lt + 8) * ROWS + lr) = make_float2(acc[m][n][2], acc[m][n][3]);
                }
            if constexpr (SKF) {  // the block finishing the tile's last part sums all parts (order p = 0 .. parts - 1)
                __threadfence();
                __syncthreads();
                if (tid == 0) s_skf = atomicAdd(ctr + 1 + (e_tile - full), 1) == parts - 1;
                __syncthreads();
                if (s_skf) {
                    __threadfence();
                    const int rbase = e_row0 - wr * 32, tbase = e_tok0;
                    const float* pt = wsp + (size_t)(e_tile - full) * parts * ROWS * TB;
                    const size_t ps = (size_t)ROWS * TB;
                    if (glu) {
                        bf16* act = reinterpret_cast<bf16*>(c);
                        for (int i = tid; i < TB * (ROWS / 2); i += kThreads) {
                            const int lt = i / (ROWS / 2), o = i % (ROWS / 2), lr = (o / 8) * 16 + o % 8;
                            const int tok = tbase + lt;
                            if (tok >= T || rbase + lr >= N) continue;
                            float gv = 0.f, uv = 0.f;
                            for (int p = 0; p < parts; p++) {
                                gv += __ldcg(pt + p * ps + (size_t)lt * ROWS + lr);
                                uv += __ldcg(pt + p * ps + (size_t)lt * ROWS + lr + 8);
                            }
                            act[(size_t)tok * ldc + rbase / 2 + o] = __float2bfloat16(gv / (1.f + __expf(-gv)) * uv);
                        }
                    } else {
                        for (int i = tid; i < TB * ROWS; i += kThreads) {
                            const int lt = i / ROWS, o = i % ROWS, tok = tbase + lt;
                            if (tok >= T || rbase + o >= N) continue;
                            float v = 0.f;
                            for (int p = 0; p < parts; p++) v += __ldcg(pt + p * ps + (size_t)lt * ROWS + o);
                            if (o16) reinterpret_cast<bf16*>(c)[(size_t)tok * ldc + rbase + o] = __float2bfloat16(v);
                            else c[(size_t)tok * ldc + rbase + o] = v;
                        }
                    }
                }
            }
        } else if (glu && gq) {
            // GLU + int8 quantization of the activations for the next (down) GEMM, G = 64: the block's 128
            // activation columns are one 128-k group, warps 4j..4j+3 hold sub-group j; lane (g, t) holds
            // columns 2t, 2t + 1 of the 8-column halves i = 0, 1 of its warp's 16 columns, which are
            // exactly the 4 bytes of word t of the MMA k permutation (k 2t, 2t + 8, 2t + 1, 2t + 9)
            bf16* act = reinterpret_cast<bf16*>(c);
            const int K2 = N / 2, sj = wr >> 2;
            bf162 av[MT][2][2];
            float am[MT][2];
#pragma unroll
            for (int m = 0; m < MT; m++)
#pragma unroll
                for (int h = 0; h < 2; h++) {
                    float mx = 0.f;
#pragma unroll
                    for (int i = 0; i < 2; i++) {
                        const float g0 = acc[m][2 * i][2 * h], g1 = acc[m][2 * i][2 * h + 1];
                        const float u0 = acc[m][2 * i + 1][2 * h], u1 = acc[m][2 * i + 1][2 * h + 1];
                        av[m][h][i] = __floats2bfloat162_rn(g0 / (1.f + __expf(-g0)) * u0, g1 / (1.f + __expf(-g1)) * u1);
                        const float2 f = __bfloat1622float2(av[m][h][i]);
                        mx = fmaxf(mx, fmaxf(fabsf(f.x), fabsf(f.y)));
                    }
                    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
                    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
                    am[m][h] = mx;
                    if (t == 0) s_gred[0][m * 16 + g + h * 8][wr] = mx;
                }
            asm volatile("bar.sync %0, 128;" ::"r"(1 + sj) : "memory");
            int sm[MT][2];
#pragma unroll
            for (int m = 0; m < MT; m++)
#pragma unroll
                for (int h = 0; h < 2; h++) {
                    const int lt = m * 16 + g + h * 8, tk = e_tok0 + lt;
                    const float* r4 = s_gred[0][lt] + 4 * sj;
                    const float mx = fmaxf(fmaxf(r4[0], r4[1]), fmaxf(r4[2], r4[3]));
                    const float sc = mx > 0.f ? __uint_as_float(__float_as_uint(mx / 127.f) & ~3u) : 1.f;
                    const float inv = mx > 0.f ? __frcp_rn(sc) : 0.f;
                    const float2 f0 = __bfloat1622float2(av[m][h][0]), f1 = __bfloat1622float2(av[m][h][1]);
                    const int q0 = __float2int_rn(f0.x * inv), q1 = __float2int_rn(f1.x * inv);
                    const int q2 = __float2int_rn(f0.y * inv), q3 = __float2int_rn(f1.y * inv);
                    int sum = q0 + q1 + q2 + q3;
                    sum += __shfl_xor_sync(0xffffffffu, sum, 1);
                    sum += __shfl_xor_sync(0xffffffffu, sum, 2);
                    sm[m][h] = sum;
                    am[m][h] = sc;
                    if (tk < T) {
                        const int col = (e_row0 + 0 * 16) / 2;  // warp's first activation column
                        *reinterpret_cast<bf162*>(act + (size_t)tk * ldc + col + 2 * t) = av[m][h][0];
                        *reinterpret_cast<bf162*>(act + (size_t)tk * ldc + col + 8 + 2 * t) = av[m][h][1];
                        *reinterpret_cast<uint32_t*>(gq + (size_t)tk * K2 + col + 4 * t) =
                            (uint32_t)(q0 & 0xFF) | ((uint32_t)(q1 & 0xFF) << 8) | ((uint32_t)(q2 & 0xFF) << 16) |
                            ((uint32_t)(q3 & 0xFF) << 24);
                    }
                    if (t == 0) s_gred[1][lt][wr] = __int_as_float(sum);
                }
            asm volatile("bar.sync %0, 128;" ::"r"(1 + sj) : "memory");
            if ((wr & 3) == 0 && t == 0) {
#pragma unroll
                for (int m = 0; m < MT; m++)
#pragma unroll
                    for (int h = 0; h < 2; h++) {
                        const int lt = m * 16 + g + h * 8, tk = e_tok0 + lt;
                        const float* r4 = s_gred[1][lt] + 4 * sj;
                        const int sum = __float_as_int(r4[0]) + __float_as_int(r4[1]) + __float_as_int(r4[2]) + __float_as_int(r4[3]);
                        if (tk < T) i8v_rec_store<64, false>(gqs, tk, (e_row0 / 2) / 128, K2 / 128, sj, am[m][h], sum);
                    }
            }
            (void)sm;
        } else if (glu) {
            bf16* act = reinterpret_cast<bf16*>(c);
#pragma unroll
            for (int i = 0; i < 2; i++) {
                if (!(i == 0 ? e_v0 : e_v1)) continue;
                const int col = (e_row0 + i * 16) / 2 + 2 * t;
#pragma unroll
                for (int m = 0; m < MT; m++)
#pragma unroll
                    for (int h = 0; h < 2; h++) {
                        const int tk = e_tok0 + tokw + m * 16 + g + h * 8;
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
                if (!((n < 2) ? e_v0 : e_v1)) continue;
                const int r = e_row0 + n * 8 + 2 * t;
#pragma unroll
                for (int m = 0; m < MT; m++)
#pragma unroll
                    for (int h = 0; h < 2; h++) {
                        const int tk = e_tok0 + tokw + m * 16 + g + h * 8;
                        if (tk < T) {
                            if (o16)
                                *reinterpret_cast<bf162*>(reinterpret_cast<bf16*>(c) + (size_t)tk * ldc + r) =
                                    __floats2bfloat162_rn(acc[m][n][2 * h], acc[m][n][2 * h + 1]);
                            else
                                *reinterpret_cast<float2*>(c + (size_t)tk * ldc + r) =
                                    make_float2(acc[m][n][2 * h], acc[m][n][2 * h + 1]);
                        }
                    }
            }
        }
        if (!more) break;
        if (EP && ep_u < total) decode(ep_u, false);  // unit variables of the next unit (sources already advanced)
    }
}

