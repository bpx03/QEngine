// gpt-oss kernels: fused MXFP4 GEMM, third and fourth forms (speed plan P3, round 5), row gather. Lines 3312-3596 of src/gptoss/gptoss_kernels.cuh before the split.
// Holds: g3_perm, k_mx_gemm3, k_mx_gemm4, k_gather_rows_p, k_act_all_p.
// A piece of kernels.cuh, included there inside namespace gptoss after attention_prefill.cuh; not a standalone header.
// ---- third form of the fused expert GEMM (speed plan P3). The second form is byte-bound: a 128-row x 32-token
// block streams 184 KB of weights and 184 KB of activations for 23.6 MF (64 flops per byte). Here a block is
// 240 weight rows (15 warps) x 8 * NTT tokens (NTT = 8: 64 tokens, 4: 32 tokens for the experts' remainders):
// per flop half the weight bytes and (NTT = 8) a quarter of the activation re-reads.
//  - activations come in the fragment layout (X_perm: per 32 columns, 16 B slot t = the bf16 pairs at columns
//    2t, 8 + 2t, 16 + 2t, 24 + 2t; written by k_gather_rows_p / k_act_all_p), staged 160 columns at a time by plain
//    16 B copies; one 16 B shared load = the B fragments of two MMAs. 5 block steps per tile (odd): the 32 lanes
//    spread evenly over the bank groups.
//  - the block's scale offset (0..15) is folded into the fragment table (16 x 256 bf16 pairs, exact powers of two),
//    the row's base scale multiplies the finished sums: no per-block partial accumulators.
constexpr int G3_KTB = 5;
__device__ __forceinline__ int g3_perm(int c) { return (c & ~31) | (((c >> 1) & 3) << 3) | (((c >> 3) & 3) << 1) | (c & 1); }
template <int NTT>
__global__ void __launch_bounds__(480) k_mx_gemm3(const uint8_t* cod, int NRW, int KB, const bf16* X, int ldx,
                                                  const int* units, float* out, int ldo, const int* ncnt = nullptr) {
    __shared__ uint32_t tab[16 * 256];
    __shared__ __align__(16) uint4 xs[NTT * 8 * G3_KTB * 4];
    if (ncnt && (int)blockIdx.y >= *ncnt) return;   // device routing: the grid is the upper bound of the unit count
    for (int i = threadIdx.x; i < 4096; i += 480) {
        const float2 v = fp4pair((i & 15u) | (((i >> 4) & 15u) << 16));
        const float f = 16384.f * (float)(1 << (i >> 8));
        const bf162 r = __floats2bfloat162_rn(v.x * f, v.y * f);
        tab[i] = *(const uint32_t*)&r;
    }
    const int u = blockIdx.y;
    const int e = units[3 * u], o = units[3 * u + 1], cnt = units[3 * u + 2];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int row0 = blockIdx.x * 240 + warp * 16;
    const bool live = row0 < NRW;
    const size_t rA = (size_t)e * NRW + (live ? row0 : 0) + g, rB = rA + 8;
    const uint8_t *cA = cod + rA * mx_rs(KB), *cB = cod + rB * mx_rs(KB);
    const uint8_t *tA = cA + KB * 16, *tB = cB + KB * 16;
    float c[NTT][4];
#pragma unroll
    for (int i = 0; i < NTT; i++)
#pragma unroll
        for (int j = 0; j < 4; j++) c[i][j] = 0.f;
    for (int ks = 0; ks * G3_KTB < KB; ks++) {
        __syncthreads();   // the table (first pass) / every warp is done with the previous tile
        // the tile's weight blocks and scale nibbles go to registers before the staging, all loads issued together:
        // one DRAM round trip per tile instead of one per block step; the next tile's lines are asked for now
        const int nb = min(G3_KTB, KB - ks * G3_KTB), bb0 = ks * G3_KTB;
        uint4 wa[G3_KTB], wb[G3_KTB];
        uint32_t na = 0, nbv = 0;
        if (live) {
#pragma unroll
            for (int b = 0; b < G3_KTB; b++)
                if (b < nb) {
                    wa[b] = *(const uint4*)(cA + (bb0 + b) * 16);
                    wb[b] = *(const uint4*)(cB + (bb0 + b) * 16);
                }
#pragma unroll
            for (int j = 0; j < (G3_KTB + 2) / 2; j++)
                if ((bb0 >> 1) + j <= (KB - 1) >> 1) {
                    na |= (uint32_t)tA[(bb0 >> 1) + j] << (8 * j);
                    nbv |= (uint32_t)tB[(bb0 >> 1) + j] << (8 * j);
                }
            if (bb0 + G3_KTB < KB) {
                asm volatile("prefetch.global.L1 [%0];" ::"l"(cA + (bb0 + G3_KTB) * 16));
                asm volatile("prefetch.global.L1 [%0];" ::"l"(cA + (bb0 + 2 * G3_KTB) * 16 - 16));
                asm volatile("prefetch.global.L1 [%0];" ::"l"(cB + (bb0 + G3_KTB) * 16));
                asm volatile("prefetch.global.L1 [%0];" ::"l"(cB + (bb0 + 2 * G3_KTB) * 16 - 16));
            }
        }
        for (int q = threadIdx.x; q < NTT * 8 * G3_KTB * 4; q += 480) {
            const int tok = q / (G3_KTB * 4), u16 = ks * G3_KTB * 4 + q % (G3_KTB * 4);
            xs[q] = tok < cnt && u16 < KB * 4 ? *(const uint4*)(X + (size_t)(o + tok) * ldx + u16 * 8) : make_uint4(0, 0, 0, 0);
        }
        __syncthreads();
        if (!live) continue;
#pragma unroll
        for (int b = 0; b < G3_KTB; b++) {
            if (b >= nb) break;
            const int nsh = 4 * (bb0 + b) - 8 * (bb0 >> 1);   // nibble of block bb0 + b inside na / nbv
            const uint32_t* ta = tab + ((na >> nsh) & 15u) * 256;
            const uint32_t* tb = tab + ((nbv >> nsh) & 15u) * 256;
            const int sh = 8 * t;
            const uint32_t f00 = ta[(wa[b].x >> sh) & 255u], f01 = tb[(wb[b].x >> sh) & 255u], f02 = ta[(wa[b].y >> sh) & 255u], f03 = tb[(wb[b].y >> sh) & 255u];
            const uint32_t f10 = ta[(wa[b].z >> sh) & 255u], f11 = tb[(wb[b].z >> sh) & 255u], f12 = ta[(wa[b].w >> sh) & 255u], f13 = tb[(wb[b].w >> sh) & 255u];
#pragma unroll
            for (int i = 0; i < NTT; i++) {
                const uint4 xv = xs[((i * 8 + g) * G3_KTB + b) * 4 + t];
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                             : "+f"(c[i][0]), "+f"(c[i][1]), "+f"(c[i][2]), "+f"(c[i][3])
                             : "r"(f00), "r"(f01), "r"(f02), "r"(f03), "r"(xv.x), "r"(xv.y));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                             : "+f"(c[i][0]), "+f"(c[i][1]), "+f"(c[i][2]), "+f"(c[i][3])
                             : "r"(f10), "r"(f11), "r"(f12), "r"(f13), "r"(xv.z), "r"(xv.w));
            }
        }
    }
    if (!live) return;
    const float sa = __int_as_float((int)tA[(KB + 1) >> 1] << 23), sb = __int_as_float((int)tB[(KB + 1) >> 1] << 23);
#pragma unroll
    for (int i = 0; i < NTT; i++)
#pragma unroll
        for (int j = 0; j < 2; j++) {
            const int tok = i * 8 + 2 * t + j;
            if (tok < cnt) {
                float* po = out + (size_t)(o + tok) * ldo + row0 + g;
                po[0] = c[i][j] * sa;
                po[8] = c[i][2 + j] * sb;
            }
        }
}
// ---- fourth form (round 5). ncu of the third form: one block per SM, no eligible warp 82-88 % of the time, DRAM at
// 40 % (64-token units) / 66 % (8-token units) of its rate: the warps sit in blocking weight loads (units whose
// weights are in L2 already run at 114 TF, cold ones at 38). Here nothing of a tile is loaded by a blocking load:
//  - the tile's weight codes (240 rows x KTB blocks of 16 B) and activations (8 * NTT tokens x KTB * 4 slots of 16 B)
//    are copied into shared memory by cp.async one tile ahead (two stages each), while the tile in front computes;
//    one barrier per tile (all copies of the tile have landed and every warp has left the stage that is refilled next);
//  - the rows' scale tails (offset nibbles + base scale) are staged once per block;
//  - the fragments and the order of the MMAs per accumulator are those of the third form (K blocks ascending, two
//    MMAs per block): the sums are bit-identical for every KTB. The table has the 256 byte values at scale offset 2
//    (1 KB instead of 16 KB); the block's offset k - 2 is added to the exponent fields of the non-zero halves (the
//    e2m1 values x 4 are 2 .. 24: exponent field 128 .. 131, so bit 14 of a half tells zero from non-zero, and
//    -2 .. +13 never leaves the field or borrows from the other half).
// Shared bytes (g4_smem): table 1 KB + tails + 2 weight stages + 2 activation stages <= 99 KB, one block per SM.
// The activation rows are padded to 4 mod 8 slots of 16 B when KTB is even (bank spread of the 32 lanes: lane groups
// g and g + 1 must land 16 words apart; odd KTB has it by itself).
__host__ __device__ constexpr int g4_xst(int KTB) { return KTB * 4 + ((KTB & 1) ? 0 : 4); }   // slots per token row: 4 mod 8 (review r5 L2)
__host__ __device__ constexpr int g4_ts(int KB) { return (((KB + 1) >> 1) + 1 + 15) >> 4; }
__host__ __device__ constexpr int g4_smem(int NTT, int KTB, int KB) { return 16 * (64 + 240 * g4_ts(KB) + 2 * 240 * KTB + 2 * NTT * 8 * g4_xst(KTB)); }
// Round 14: (a) the MMAs of the 8-token groups past the unit's count are skipped (their accumulators were never
// stored); (b) NTT = 16: units of up to 128 tokens (64 accumulators per thread, <16,3>: 88.6 KB shared), so an expert's
// rows need one weight stream per 128 rows instead of one per 64 + one for a remainder (the kernel is bound by the
// weight bytes: ~3.5 us per unit and slab-set, the tokens add at the tensor rate); (c) EP = 1 (gate_up): the
// epilogue adds the bias, applies SwiGLU and the routing weight and stores the bf16 activation in the fragment layout
// (what k_act_all_p made from the fp32 sums: same operations in the same order, the scale product is its own
// rounding step); `out` is then the bf16 A buffer with ldo = NRW / 2, `ebias` the layer's [expert][NRW] bias and
// `ew` the routing weight per sorted row.
template <int NTT, int KTB, int EP = 0>
__global__ void __launch_bounds__(480) k_mx_gemm4(const uint8_t* cod, int NRW, int KB, const bf16* X, int ldx,
                                                  const int* units, float* out, int ldo, const int* ncnt = nullptr,
                                                  const bf16* ebias = nullptr, const float* ew = nullptr) {
    extern __shared__ __align__(16) uint4 g4sm[];
    constexpr int XST = g4_xst(KTB), XN = NTT * 8 * XST, WN = 240 * KTB;
    if (ncnt && (int)blockIdx.y >= *ncnt) return;   // device routing: the grid is the upper bound of the unit count
    const int TS = g4_ts(KB);
    uint32_t* tab = (uint32_t*)g4sm;
    uint4* tl = g4sm + 64;
    uint4* ws = tl + 240 * TS;
    uint4* xs = ws + 2 * WN;
    const int u = blockIdx.y;
    const int e = units[3 * u], o = units[3 * u + 1], cnt = units[3 * u + 2];
    const int nt = min(NTT, (cnt + 7) >> 3);   // live 8-token groups
    const int rowb = blockIdx.x * 240;
    const uint8_t* cb = cod + (size_t)e * NRW * mx_rs(KB);
    const size_t rs = mx_rs(KB);
    if (threadIdx.x < 256) {
        const float2 v = fp4pair((threadIdx.x & 15u) | ((threadIdx.x >> 4) << 16));
        const bf162 r = __floats2bfloat162_rn(v.x * 65536.f, v.y * 65536.f);
        tab[threadIdx.x] = *(const uint32_t*)&r;
    }
    for (int q = threadIdx.x; q < 240 * TS; q += 480) {
        const int row = min(rowb + q / TS, NRW - 1);
        cp16(tl + q, cb + row * rs + KB * 16 + (q % TS) * 16);
    }
    // token rows past the unit's count stay zero in both stages (their accumulators are never stored)
    for (int q = threadIdx.x; q < 2 * XN; q += 480)
        if ((q % XN) / XST >= cnt || (q % XN) % XST >= KTB * 4) xs[q] = make_uint4(0, 0, 0, 0);
    const int NT = (KB + KTB - 1) / KTB;
    auto issue = [&](int ks) {
        const int st = ks & 1, bb0 = ks * KTB;
        uint4* wd = ws + st * WN;
        for (int q = threadIdx.x; q < WN; q += 480) {
            const int b = q % KTB;
            if (bb0 + b < KB) cp16(wd + q, cb + min(rowb + q / KTB, NRW - 1) * rs + (bb0 + b) * 16);
        }
        uint4* xd = xs + st * XN;
        for (int q = threadIdx.x; q < NTT * 8 * KTB * 4; q += 480) {
            const int tok = q / (KTB * 4), j = q % (KTB * 4);
            if (tok < cnt && bb0 * 4 + j < KB * 4) cp16(xd + tok * XST + j, X + (size_t)(o + tok) * ldx + (bb0 * 4 + j) * 8);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    issue(0);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int rl = warp * 16 + g;   // rows rl and rl + 8 of the block
    const bool live = rowb + warp * 16 < NRW;
    const uint32_t *tla = (const uint32_t*)(tl + rl * TS), *tlb = (const uint32_t*)(tl + (rl + 8) * TS);
    float c[NTT][4];
#pragma unroll
    for (int i = 0; i < NTT; i++)
#pragma unroll
        for (int j = 0; j < 4; j++) c[i][j] = 0.f;
    for (int ks = 0; ks < NT; ks++) {
        asm volatile("cp.async.wait_all;" ::: "memory");
        __syncthreads();   // tile ks is in its stage (and the table, the tails); every warp has left the other stage
        if (ks + 1 < NT) issue(ks + 1);
        if (!live) continue;
        const int bb0 = ks * KTB, nb = min(KTB, KB - bb0);
        const uint4 *wA = ws + (ks & 1) * WN + rl * KTB, *wB = wA + 8 * KTB;
        const uint4* xt = xs + (ks & 1) * XN;
#pragma unroll
        for (int b = 0; b < KTB; b++) {
            if (b >= nb) break;
            const int bb = bb0 + b;
            const uint32_t ka = (tla[bb >> 3] >> (4 * (bb & 7))) & 15u, kb = (tlb[bb >> 3] >> (4 * (bb & 7))) & 15u;
            const uint4 wa = wA[b], wb = wB[b];
            const int sh = 8 * t;
#define G4F(w, k) ({ const uint32_t v_ = tab[((w) >> sh) & 255u]; v_ + ((k) - 2u) * ((v_ >> 7) & 0x00800080u); })
            const uint32_t f00 = G4F(wa.x, ka), f01 = G4F(wb.x, kb), f02 = G4F(wa.y, ka), f03 = G4F(wb.y, kb);
            const uint32_t f10 = G4F(wa.z, ka), f11 = G4F(wb.z, kb), f12 = G4F(wa.w, ka), f13 = G4F(wb.w, kb);
#undef G4F
#define G4MMA(i) { \
                const uint4 xv = xt[((i) * 8 + g) * XST + b * 4 + t]; \
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};" \
                             : "+f"(c[i][0]), "+f"(c[i][1]), "+f"(c[i][2]), "+f"(c[i][3]) \
                             : "r"(f00), "r"(f01), "r"(f02), "r"(f03), "r"(xv.x), "r"(xv.y)); \
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};" \
                             : "+f"(c[i][0]), "+f"(c[i][1]), "+f"(c[i][2]), "+f"(c[i][3]) \
                             : "r"(f10), "r"(f11), "r"(f12), "r"(f13), "r"(xv.z), "r"(xv.w)); }
            if (nt == NTT) {   // a full unit: no test per 8-token group (one branch per block step, uniform in the block)
#pragma unroll
                for (int i = 0; i < NTT; i++) G4MMA(i)
            } else {
#pragma unroll
                for (int i = 0; i < NTT; i++) {
                    if (i >= nt) break;
                    G4MMA(i)
                }
            }
#undef G4MMA
        }
    }
    if (!live) return;
    const int sbi = (KB + 1) >> 1;   // the base scale byte behind the nibbles
    const float sa = __int_as_float((int)((tla[sbi >> 2] >> (8 * (sbi & 3))) & 255u) << 23);
    const float sb = __int_as_float((int)((tlb[sbi >> 2] >> (8 * (sbi & 3))) & 255u) << 23);
    if (EP) {   // rows 2 j (gate) and 2 j + 1 (up) sit in the lane groups g and g + 1 of a warp: the even group stores
        const bf16* bb = ebias + (size_t)e * NRW + rowb + rl;
        const float bA = bf2f(bb[0]), bB = bf2f(bb[8]);
        const int ja = g3_perm((rowb + rl) >> 1), jb = g3_perm(((rowb + rl) >> 1) + 4);
#pragma unroll
        for (int i = 0; i < NTT; i++) {
            if (i >= nt) break;
#pragma unroll
            for (int j = 0; j < 2; j++) {
                const int tok = i * 8 + 2 * t + j;
                const float va = __fadd_rn(__fmul_rn(c[i][j], sa), bA), vb = __fadd_rn(__fmul_rn(c[i][2 + j], sb), bB);
                const float ua = __shfl_xor_sync(0xffffffffu, va, 4), ub = __shfl_xor_sync(0xffffffffu, vb, 4);
                if (!(g & 1) && tok < cnt) {
                    const float wt = ew[o + tok];
                    bf16* pa = (bf16*)out + (size_t)(o + tok) * ldo;
                    pa[ja] = __float2bfloat16_rn(swiglu(va, ua) * wt);
                    pa[jb] = __float2bfloat16_rn(swiglu(vb, ub) * wt);
                }
            }
        }
        return;
    }
#pragma unroll
    for (int i = 0; i < NTT; i++)
#pragma unroll
        for (int j = 0; j < 2; j++) {
            const int tok = i * 8 + 2 * t + j;
            if (tok < cnt) {
                float* po = out + (size_t)(o + tok) * ldo + rowb + rl;
                po[0] = c[i][j] * sa;
                po[8] = c[i][2 + j] * sb;
            }
        }
}
// k_gather_rows into the fragment layout of k_mx_gemm3 (16 B units: 4 bf16 pairs from 4 places of the source row)
__global__ void k_gather_rows_p(const bf16* X, const int* rows, int n, bf16* out) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)n * 360) return;
    const size_t r = i / 360;
    const int u = (int)(i % 360), b = u >> 2, t = u & 3;
    const uint32_t* src = (const uint32_t*)(X + (size_t)rows[r] * 2880 + b * 32 + 2 * t);
    ((uint4*)out)[i] = make_uint4(src[0], src[4], src[8], src[12]);
}
// k_act_all into the fragment layout of k_mx_gemm3
__global__ void k_act_all_p(const float* GU, const bf16* bias, const int* ex, const float* w, int n, int NR, bf16* A) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int half = NR / 2;
    if (i >= (size_t)n * half) return;
    const size_t r = i / half;
    const int j = (int)(i % half);
    const float* g = GU + r * NR;
    const bf16* b = bias + (size_t)ex[r] * NR;
    A[r * half + g3_perm(j)] = __float2bfloat16_rn(swiglu(g[2 * j] + bf2f(b[2 * j]), g[2 * j + 1] + bf2f(b[2 * j + 1])) * w[r]);
}

