// GEMVs on tensor cores (weights in fragment order, kernels/format.cuh "Layouts"). Piece of kernels.cuh.
// Column j of the mma's n = 8 carries only block j of the input (the other columns are zero), so one accumulator keeps
// the 8 partial sums of a row apart and each takes its own scale afterwards. A warp owns CH chunks of one tile (16
// rows), NW warps share a tile and meet in shared memory.
// Inputs go in without loss where the format allows it: bf16 values are exact in fp16 (INT8: times a power of two, the
// rest of the norm is applied to the output), FP8-rounded values too.
template <int FMT, int CH, int NW, int EPI, int IN = IN_RAW, bool LATE = false> struct Tc {   // LATE: waits for GemvP::wc itself, with its first weights under way
    GemvP p;
    static constexpr int WV = FMT == BF ? 2 : 1;      // 16-byte words per lane and block (F4: half of one)
    struct Ck { uint4 v[8][WV]; unsigned sc, xr[4], lw[4], lb[4]; };
    DI static float head_scale(const GemvP& p, int row, int h) {   // RMS norm of one head of 64 values, from 16 partials
        const float4 *q = (const float4*)(p.ssp + row * SSS) + 4 * h, a = q[0], b = q[1], c = q[2], d = q[3];
        return rsqrtf((((a.x + a.y) + (a.z + a.w)) + ((b.x + b.y) + (b.z + b.w)) + (((c.x + c.y) + (c.z + c.w)) + ((d.x + d.y) + (d.z + d.w)))) * p.ssn + 1e-5f);
    }
    DI static float pow2(float v) { return __uint_as_float(__float_as_uint(v) & 0x7f800000u); }
    DI void run(int blk, int row, u64* prof) const {
        __shared__ float sm[12][16];
        const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nt = (blockDim.x >> 5) / NW, tile = blk * nt + warp / NW, wt = warp % NW;
        const int g = lane >> 2, q4 = lane & 3, nb = p.nb;
        if (warp >= nt * NW) return;   // warps that do not fill a tile
        if (tile * 16 >= p.rows) return;
        const char* wb = p.w;
        const char* xb = (const char*)(p.x + row * p.xr);
        int tl = tile;
        unsigned to = 0u;                                 // experts: how far behind their place the weights go besides (moe_keep.cuh)
#ifdef M5_XTAB_ON
        if constexpr (FMT == F4 && !LATE) if (p.rpe && p.wc) {   // [swap] the router found a half in no slot: the host sends copies and place numbers, then the ready word
            const bool stamp = tile == 0 && threadIdx.x == 0;   // the job's start and the end of its wait into the layer's words: the window behind the router's word (moe_tab.cuh)
            if (stamp) ((unsigned*)p.wc)[2] = (unsigned)gtimer();
            const unsigned w = ldv(p.wc);                 // (past L1, as every word that is rewritten inside a launch)
            // Only the blocks of an expert whose w1 the router saw in no slot wait: the host changes no other expert's place number, and writes no slot that this layer reads. The others compute
            // meanwhile, so a copy hides behind them and behind the rest of the launch
            if (w && (ldv(p.wc + 4) >> (tile / (p.rpe / 16)) & 1u)) {
                const u64 t0 = gtimer();
                for (unsigned it = 0; ldv(p.wc + 1) != w;) if ((++it & 4095u) == 0 && gtimer() - t0 > WAIT_NS) __trap();   // a ready word that never comes stops the card, as every other wait: never another text
            }
            if (stamp) ((unsigned*)p.wc)[3] = (unsigned)gtimer();
        }
#endif
        if (p.rpe) {
            const int e = tile / (p.rpe / 16);
            tl -= e * (p.rpe / 16);
            if constexpr (KEEP && FMT == F4) { const int id = p.ids[row * ISS + e]; wb = w1_from(p, id), to = w1_to(p, id); }
#ifdef M5_XTAB_ON
            else {
                const unsigned pl = ldv((const unsigned*)p.ids + row * ISS + e);   // [swap] behind the wait and past L1: the host may have written the number
                if constexpr (FMT == F4) if (pl & XL_SKIP) return;   // a lane use (moe_tab.cuh): the processor computes this expert for the row
                wb += (u64)pl * p.estride;
            }
#else
            else wb += (u64)p.ids[row * ISS + e] * p.estride;
#endif
            xb += (u64)e * p.xstride;
        }
        wb += (u64)tl * tc_tile(FMT, nb) + (size_t)wt * CH * (8 * tc_blk(FMT) + tc_sc(FMT));
        const int b0 = wt * CH * 8;
        auto load = [&](Ck& q, int c) {   // one chunk in flight: weights, scales, inputs
            const char* cp = wb + c * (8 * tc_blk(FMT) + tc_sc(FMT));
            const int left = nb - b0 - c * 8, xo = ((b0 + c * 8 + g) * 32) / 2 + q4;
#pragma unroll
            for (int b = 0; b < 8; b++)
#pragma unroll
                for (int k = 0; k < WV; k++) {
                    q.v[b][k] = make_uint4(0, 0, 0, 0);
                    if (b < left) {
                        if (FMT == F4) { const uint2 z = __ldcs((const uint2*)(cp + b * 256) + lane); q.v[b][k].x = z.x, q.v[b][k].y = z.y; }
                        else q.v[b][k] = ldcs(cp + b * tc_blk(FMT) + (lane * WV + k) * 16);
                    }
                }
            q.sc = 0;
            if (FMT != BF && left > 0) q.sc = __ldcs((const unsigned*)(cp + min(left, 8) * tc_blk(FMT)) + (FMT == I8 ? g * 2 + (q4 >> 1) : lane));
#pragma unroll
            for (int k = 0; k < 4; k++) {
                if (LATE) break;                          // behind the wait
                q.xr[k] = g < left ? ((const unsigned*)xb)[xo + 4 * k] : 0u;
                if (IN == IN_LN) q.lw[k] = ((const unsigned*)p.lnw)[xo + 4 * k], q.lb[k] = ((const unsigned*)p.lnb)[xo + 4 * k];
            }
        };
        Ck cur, nxt;
        load(cur, 0);
        if (CH > 1) load(nxt, 1);
        static_assert(!LATE || CH == 1);
        if (LATE) {
            wait_count(p.wc, p.ctl, p.wn);
            PMARK(prof, 6);
#if M5_NG == 4                                           // the row ends inside a chunk (WOG_NW): what lies behind it is of another layer, and a NaN times a weight of 0 is a NaN
#pragma unroll
            for (int k = 0; k < 4; k++) cur.xr[k] = b0 + g < nb ? ((const unsigned*)xb)[((b0 + g) * 32) / 2 + q4 + 4 * k] : 0u;
#elif M5_NG == 1 || M5_NG == 2 || M5_NG == 3
            static_assert(GOR % 256 == 0);
#pragma unroll
            for (int k = 0; k < 4; k++) cur.xr[k] = ((const unsigned*)xb)[((b0 + g) * 32) / 2 + q4 + 4 * k];
#endif
        }
        float hv[4] = {0.f, 0.f, 0.f, 0.f}, cv[4] = {0.f, 0.f, 0.f, 0.f};
        unsigned ring = 0;
        const int r = tile * 16 + (NW == 1 ? (q4 < 2 ? g + 8 * q4 : -100000) : (lane < 16 && wt == 0 ? lane : -100000));   // the matrix row this lane finishes
        float* hist = p.hist;
        if (EPI == E_CONV && r >= 0 && r < p.nconv) {
            ring = p.ctl->pos[row], hist += (size_t)p.ctl->rst[p.g][row] * p.ss;
            const float4 z = p.cw[r];
            cv[0] = z.x, cv[1] = z.y, cv[2] = z.z, cv[3] = z.w;
#pragma unroll
            for (int k = 1; k < 4; k++) hv[k] = hist[((ring - k) & (HRING - 1)) * p.nconv + r];
        }
        float rs = 1.f, rout = 1.f, ra = 0.f, rb = 0.f;   // input scale, output scale; LN: x' = (x * rs - ra) * rb
        if (IN == IN_RMS || IN == IN_LN) rs = rms_scale(p, row, lane);
        if (IN == IN_LN) {
            const float m = wsum(p.ssp[row * SSS + 32 + lane]) * p.ssn, v = wsum(p.ssp[row * SSS + 64 + lane]) * p.ssn;
            ra = rs * m, rb = rsqrtf(rs * rs * (v - m * m) + 1e-6f);
        }
        if (IN == IN_RMS && FMT == I8) { const float z = pow2(rs); rout = rs / z, rs = z; }
        if (IN == IN_RMS && FMT == BF) rout = rs;
        float r0 = 0.f, r1 = 0.f;   // rows g and g + 8
#pragma unroll 1
        for (int c = 0; c < CH; c++) {
            if constexpr (KEEP && FMT == F4) if (to) {       // in front of the products: behind them the weights would stay in registers for it
                char* cp = (char*)wb + to + c * (8 * tc_blk(FMT) + tc_sc(FMT));
#pragma unroll
                for (int b = 0; b < 8; b++) ((uint2*)(cp + b * 256))[lane] = make_uint2(cur.v[b][0].x, cur.v[b][0].y);
                ((unsigned*)(cp + 8 * tc_blk(FMT)))[lane] = cur.sc;
            }
            unsigned xh[4];
            float sx = 0.f;
            if (IN == IN_HEAD) {   // one head per 64 values: the input of block g, the output column pair q4
                const int h = (b0 + c * 8) >> 1, hi_ = h + (g >> 1), ho = h + q4;
                rs = hi_ * 2 < nb ? head_scale(p, row, hi_) : 0.f, rout = ho * 2 < nb ? head_scale(p, row, ho) : 0.f;
                if (FMT == I8) rs = pow2(rs), rout = rout / fmaxf(pow2(rout), 1e-30f);
            }
            if (FMT == BF) {
#pragma unroll
                for (int k = 0; k < 4; k++) xh[k] = cur.xr[k];
            } else {
                float v[8];
#pragma unroll
                for (int k = 0; k < 4; k++) {
                    v[2 * k] = lo(cur.xr[k]), v[2 * k + 1] = hi(cur.xr[k]);
                    if (IN != IN_RAW) v[2 * k] *= rs, v[2 * k + 1] *= rs;
                    if (IN == IN_LN) v[2 * k] = fmaf((v[2 * k] - ra) * rb, lo(cur.lw[k]), lo(cur.lb[k])), v[2 * k + 1] = fmaf((v[2 * k + 1] - ra) * rb, hi(cur.lw[k]), hi(cur.lb[k]));
                }
                // (the grid's arm is a branch of its own at compile time: the other builds keep the text they had, and so their machine code)
                if constexpr (GRID14 && FMT == F4) {      // the routed experts' latents on the fine grid (step_gemv.cuh); the four lanes of a quad hold one block of 32 values
                    float m = fmaxf(fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))), fmaxf(fmaxf(fabsf(v[4]), fabsf(v[5])), fmaxf(fabsf(v[6]), fabsf(v[7]))));
                    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
                    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
                    const float g14 = grid14(m);
#pragma unroll
                    for (int k = 0; k < 8; k++) v[k] = on14(v[k], g14);
                } else
                if (FMT == F8 && p.fq) {   // the four lanes of a quad hold one block of 32 values
                    float m = fmaxf(fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))), fmaxf(fmaxf(fabsf(v[4]), fabsf(v[5])), fmaxf(fabsf(v[6]), fabsf(v[7]))));
                    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
                    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
                    const float gr = fp8_grid(m);
#pragma unroll
                    for (int k = 0; k < 8; k++) v[k] = fpe(v[k], gr);
                }
#pragma unroll
                for (int k = 0; k < 4; k++) {
                    const __half2 z = __floats2half2_rn(v[2 * k], v[2 * k + 1]);
                    if (FMT == I8) { const float2 f = __half22float2(z); sx += f.x + f.y; }
                    xh[k] = *(const unsigned*)&z;
                }
            }
            float acc[4] = {0.f, 0.f, 0.f, 0.f}, ac2[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int b = 0; b < 8; b++) {
                const bool on = g == b;
                const unsigned x0 = on ? xh[0] : 0u, x1 = on ? xh[1] : 0u, x2 = on ? xh[2] : 0u, x3 = on ? xh[3] : 0u;
                unsigned a[4], d[4];
                const uint4 w = cur.v[b][0];
                if (FMT == BF) {
                    const uint4 z = cur.v[b][WV - 1];
                    a[0] = w.x, a[1] = w.y, a[2] = w.z, a[3] = w.w, d[0] = z.x, d[1] = z.y, d[2] = z.z, d[3] = z.w;
                    mma_bf(acc, a, x0, x1);
                    mma_bf(ac2, d, x2, x3);
                    continue;
                }
                if (FMT == F4) tile4(w.x, w.y, a, d);
                else if (FMT == F8) pair8(w.x, a[0], a[1]), pair8(w.y, a[2], a[3]), pair8(w.z, d[0], d[1]), pair8(w.w, d[2], d[3]);
                else pairi(w.x, a[0], a[1]), pairi(w.y, a[2], a[3]), pairi(w.z, d[0], d[1]), pairi(w.w, d[2], d[3]);
                mma(acc, a, x0, x1);
                mma(ac2, d, x2, x3);
            }
#pragma unroll
            for (int k = 0; k < 4; k++) acc[k] += ac2[k];
            if (FMT == I8) {   // take the 1.5 * sum(x) of the block back, then the group scales
                sx += __shfl_xor_sync(0xffffffffu, sx, 1);
                sx += __shfl_xor_sync(0xffffffffu, sx, 2);
                const float s0 = __shfl_sync(0xffffffffu, sx, 8 * q4), s1 = __shfl_sync(0xffffffffu, sx, 8 * q4 + 4);
                acc[0] = (acc[0] + acc[1] - 1.5f * (s0 + s1)) * lo(cur.sc), acc[1] = 0.f;
                acc[2] = (acc[2] + acc[3] - 1.5f * (s0 + s1)) * hi(cur.sc), acc[3] = 0.f;
            } else if (FMT != BF) {
                acc[0] *= e8(cur.sc & 255u, 0), acc[1] *= e8((cur.sc >> 8) & 255u, 0);
                acc[2] *= e8((cur.sc >> 16) & 255u, 0), acc[3] *= e8(cur.sc >> 24, 0);
            }
            const float f = IN == IN_HEAD ? rout : 1.f;
            r0 += (acc[0] + acc[1]) * f, r1 += (acc[2] + acc[3]) * f;
            if (c + 1 < CH) {
                cur = nxt;
                if (c + 2 < CH) load(nxt, c + 2);
            }
        }
        const float fs = (FMT == F4 ? 16384.f : FMT == BF ? 1.f : 256.f) * (IN == IN_RMS ? rout : 1.f);
        r0 += __shfl_xor_sync(0xffffffffu, r0, 1), r1 += __shfl_xor_sync(0xffffffffu, r1, 1);
        r0 += __shfl_xor_sync(0xffffffffu, r0, 2), r1 += __shfl_xor_sync(0xffffffffu, r1, 2);
        float s = (q4 == 0 ? r0 : r1) * fs;
        if (NW > 1) {
            if (q4 < 2) sm[warp][g + 8 * q4] = s;
            __syncthreads();
            if (r < 0) return;
            s = 0.f;
#pragma unroll
            for (int k = 0; k < NW; k++) s += sm[warp + k][lane];
        } else if (q4 >= 2) return;
        if (EPI == E_RAW) ((float*)p.y)[row * p.yr + r] = s;
        if (EPI == E_ACT) ((bf16*)p.y)[row * p.yr + r] = act_out(p, s, r, row);
        if (EPI == E_CONV) {
            float t = s;
            if (r < p.nconv) {
                t = (cv[0] * s + cv[2] * hv[2]) + (cv[1] * hv[1] + cv[3] * hv[3]);
                hist[(ring & (HRING - 1)) * p.nconv + r] = s;
            }
            ((float*)p.y)[row * p.yr + r] = t / (1.f + expf(-t));
        }
    }
};
