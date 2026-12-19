//@ Shared GEMM kernels (27B prefill, Flash-Next / Qwen4 dense GEMMs): W4A8 GEMM and its lean variant. Lines 468-933 of gemm.cu before the gemm split.
//@ Holds: INT8-activation W4 GEMM (W4A8), the lean variant (QE_PREFILL_INT8_KERNEL).
//@ Piece of gemm.cu, included there inside the anonymous namespace; not a standalone file.
// ---------------------------------------------------------------- INT8-activation W4 GEMM (W4A8)
// GA102 runs s8 x s8 -> s32 MMA at twice the fp16-accumulate rate. Activations are quantized
// per (token, group of G k) to int8 by x_to_i8_kernel; weights enter as exact signed int8
// (u - 8) unpacked from the nibbles. A k32 MMA step takes the two 16-k W4 words of a chunk, so
// lane t holds k {2t, 2t+8, 2t+1, 2t+9} (+16) of every 32-k block: the activations are packed
// in the same permutation by the pre-pass, which makes the dot product order-independent.
// The int32 accumulator starts at the bit pattern of M = 1.5 * 2^23, so after a group the
// register already holds the float M + sum (|sum| < 2^22) and the int -> float conversion is a
// subtraction (I2F runs at a quarter rate on sm_86). Per group: tmp += (c - M) * sx[t][g];
// per 128-k weight group: acc += tmp * sw[n][g128].
constexpr int BKI = 128;                   // k per pipeline stage (one weight group)
constexpr float kMagic = 12582912.f;       // 1.5 * 2^23
constexpr uint32_t kMagicBits = 0x4B400000u;

__device__ __forceinline__ void mma_s8(uint32_t c[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, "
        "{%8,%9}, {%0,%1,%2,%3};"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// first step of a group: C operand = the magic constant (no accumulator zeroing)
__device__ __forceinline__ void mma_s8_init(uint32_t c[4], const uint32_t a[4], uint32_t b0,
                                            uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, "
        "{%8,%9}, {%10,%10,%10,%10};"
        : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(kMagicBits));
}

// 4 nibbles (u = w + 8, even or odd positions of q) -> 4 signed int8 bytes (w)
__device__ __forceinline__ uint32_t nib4_to_s8x4(uint32_t q) {
    const uint32_t u = (q & 0x0F0F0F0Fu) | 0x80808080u;
    return (u - 0x08080808u) ^ 0x80808080u;
}
// two 16-k W4 words -> A fragment of one k32 MMA step
__device__ __forceinline__ void dequant_s8(uint32_t q0, uint32_t q1, uint32_t a[4]) {
    a[0] = nib4_to_s8x4(q0);
    a[1] = nib4_to_s8x4(q0 >> 4);
    a[2] = nib4_to_s8x4(q1);
    a[3] = nib4_to_s8x4(q1 >> 4);
}

// ---------------------------------------------------------------- W4A8 lean variant (QE_PREFILL_INT8_KERNEL=2, default)
// gemm_i8t_kernel with a shorter instruction stream per MMA (the SASS of
// gemm_i8t_kernel<1,64,64> had 11.2 instructions per IMMA in the K loop, 120 of 715 per stage
// register moves building the init MMA's C quad {C_g, C_g, C_g8, C_g8}):
// - scale records in MMA-operand order per 16-token tile and 128-k group: for each sub-group and
//   token pair (g, g + 8) a float4 {C_g, C_g, C_g8, C_g8} that is the init MMA's C operand as
//   loaded (no register shuffles) and a float4 {sx_g, -M sx_g, sx_g8, -M sx_g8} (no FMUL); one
//   LDS.128 each, a warp reads 128 contiguous bytes (8 pairs) per load;
// - HI: the odd (high) nibbles enter the MMA in place as 16 u (<= 240, still u8: one AND, no
//   shift); their accumulators start at C_hi = M_bits - 128 sum x and use the weight scale sw / 16
//   (exact): fma(f, sx, -M sx) is then 16 x the low-nibble formula's value, rounded once, so
//   fma(that, sw / 16, acc) is bit-identical to gemm_i8t_kernel's flush;
// - the weight scales of the previous stage stay in registers for the deferred flush.
// Same tile decomposition, pipeline, stream-K and epilogue as gemm_i8t_kernel (bit-identical outputs).
template <bool HI> constexpr int v_kinds() { return HI ? 3 : 2; }
template <int G, bool HI> constexpr int v_blk() { return (128 / G) * v_kinds<HI>() * 8; }  // float4 per (16-token tile, 128-k group)
constexpr size_t i8v_rec_floats(int k, int G, bool HI) {  // per token; buffers hold ceil16(t) tokens
    return (size_t)(k / 128) * (128 / G) * (HI ? 3 : 2) * 2;
}
// record of token r (GEMM-local), 128-k group grp, sub-group sub: scale sc, int8 sum of the sub-group
template <int G, bool HI>
__device__ __forceinline__ void i8v_rec_store(float* xsc, int r, int grp, int groups, int sub, float sc, int sum) {
    constexpr int SUB = 128 / G, KN = v_kinds<HI>();
    float2* p = reinterpret_cast<float2*>(reinterpret_cast<float4*>(xsc) + ((size_t)(r >> 4) * groups + grp) * (SUB * KN * 8) +
                                          sub * KN * 8 + (r & 7)) + ((r >> 3) & 1);
    const float c = __int_as_float((int)kMagicBits - 8 * sum);
    p[0] = make_float2(c, c);
    if constexpr (HI) {
        const float ch = __int_as_float((int)kMagicBits - 128 * sum);
        p[16] = make_float2(ch, ch);
    }
    p[(KN - 1) * 16] = make_float2(sc, -kMagic * sc);
}
// One block per token, thread j quantizes k [16j, 16j + 16): xq[t][k] int8 in the MMA
// permutation (byte 4u + i of each 16-k half <- k 2u + {0, 8, 1, 9}[i]); scale records per
// (token, 128-k group): ceil(SUB / 2) float4 {sx(0), C(0), sx(1), C(1)} for the SUB = 128 / G
// sub-groups, where C = M_bits - 8 * sum of the sub-group's int8 values is the MMA accumulator
// start of the u8 x s8 kernel (weights as nibbles u = w + 8: M + sum u x + C = M + sum w x
// exactly); -M sx is recomputed by the kernels (exact: sx has 22 significant bits).
// FMT: 1 = gemm_i8t_kernel records, 2 / 3 = gemm_i8v_kernel records (3: with C_hi)
template <int G, int FMT = 1>
__global__ void x_to_i8_kernel(const bf16* __restrict__ x, int ldx, int K, int8_t* __restrict__ xq,
                               float* __restrict__ xsc, int* __restrict__ ctr, int nctr) {
    const int t = blockIdx.x;
    if (t == 0)  // stream-K counters of the GEMM that follows on this stream
        for (int i = threadIdx.x; i < nctr; i += blockDim.x) ctr[i] = 0;
    const bf16* r = x + (size_t)t * ldx;
    constexpr int L = G / 16;  // lanes per group
    for (int j = threadIdx.x; j < K / 16; j += blockDim.x) {
        const uint4 p0 = *reinterpret_cast<const uint4*>(r + 16 * j);
        const uint4 p1 = *reinterpret_cast<const uint4*>(r + 16 * j + 8);
        const uint32_t w[8] = {p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w};
        float v[16];
        float mx = 0.f;
#pragma unroll
        for (int i = 0; i < 8; i++) {
            const float2 f = __bfloat1622float2(*reinterpret_cast<const bf162*>(&w[i]));
            v[2 * i] = f.x;
            v[2 * i + 1] = f.y;
            mx = fmaxf(mx, fmaxf(fabsf(f.x), fabsf(f.y)));
        }
#pragma unroll
        for (int o = 1; o < L; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
        // scale with 22 significant bits: M * sc is then exact in fp32, so the kernel's
        // fma(f, sc, -M * sc) equals (f - M) * sc rounded once
        const float sc = mx > 0.f ? __uint_as_float(__float_as_uint(mx / 127.f) & ~3u) : 1.f;
        const float inv = mx > 0.f ? __frcp_rn(sc) : 0.f;
        uint32_t o[4];
        int sum = 0;
#pragma unroll
        for (int u = 0; u < 4; u++) {
            const int q0 = __float2int_rn(v[2 * u] * inv), q1 = __float2int_rn(v[2 * u + 8] * inv);
            const int q2 = __float2int_rn(v[2 * u + 1] * inv), q3 = __float2int_rn(v[2 * u + 9] * inv);
            sum += q0 + q1 + q2 + q3;
            o[u] = (uint32_t)(q0 & 0xFF) | ((uint32_t)(q1 & 0xFF) << 8) | ((uint32_t)(q2 & 0xFF) << 16) |
                   ((uint32_t)(q3 & 0xFF) << 24);
        }
#pragma unroll
        for (int o2 = 1; o2 < L; o2 <<= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o2);
        constexpr int NREC = (128 / G + 1) / 2;
        if (FMT >= 2 && (j % L) == 0) i8v_rec_store<G, FMT == 3>(xsc, t, (16 * j) / 128, K / 128, ((16 * j) % 128) / G, sc, sum);
        else if ((j % L) == 0) {
            const int sub = ((16 * j) % 128) / G;
            *reinterpret_cast<float2*>(xsc + (((size_t)t * (K / 128) + (16 * j) / 128) * NREC + sub / 2) * 4 +
                                       (sub & 1) * 2) = make_float2(sc, __int_as_float((int)kMagicBits - 8 * sum));
        }
        *reinterpret_cast<uint4*>(xq + (size_t)t * K + 16 * j) = make_uint4(o[0], o[1], o[2], o[3]);
    }
}
constexpr size_t i8_rec_floats(int k, int G) { return (size_t)(k / 128) * ((128 / G + 1) / 2) * 4; }  // per token
// (the old format has the same size: (k / 128) * max(2, 128 / G) * 2 floats)
// (QE_PREFILL_INT8_KERNEL=0) master's pre-pass for gemm_i8_kernel: one block per token, thread j quantizes k [16j, 16j + 16): xq[t][k] int8 in the MMA
// permutation (byte 4u + i of each 16-k half <- k 2u + {0, 8, 1, 9}[i]), scales
// xsc[t][k / 128][SP][2] = {sx, -M sx} per G-group (SP = max(2, 128 / G) pairs: 16-byte rows).
template <int G>
__global__ void x_to_i8_old_kernel(const bf16* __restrict__ x, int ldx, int K, int8_t* __restrict__ xq,
                               float* __restrict__ xsc, int* __restrict__ ctr, int nctr) {
    const int t = blockIdx.x;
    if (t == 0)  // stream-K counters of the GEMM that follows on this stream
        for (int i = threadIdx.x; i < nctr; i += blockDim.x) ctr[i] = 0;
    const bf16* r = x + (size_t)t * ldx;
    constexpr int L = G / 16;  // lanes per group
    for (int j = threadIdx.x; j < K / 16; j += blockDim.x) {
        const uint4 p0 = *reinterpret_cast<const uint4*>(r + 16 * j);
        const uint4 p1 = *reinterpret_cast<const uint4*>(r + 16 * j + 8);
        const uint32_t w[8] = {p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w};
        float v[16];
        float mx = 0.f;
#pragma unroll
        for (int i = 0; i < 8; i++) {
            const float2 f = __bfloat1622float2(*reinterpret_cast<const bf162*>(&w[i]));
            v[2 * i] = f.x;
            v[2 * i + 1] = f.y;
            mx = fmaxf(mx, fmaxf(fabsf(f.x), fabsf(f.y)));
        }
#pragma unroll
        for (int o = 1; o < L; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
        // scale with 22 significant bits: M * sc is then exact in fp32, so the kernel's
        // fma(f, sc, -M * sc) equals (f - M) * sc rounded once
        const float sc = mx > 0.f ? __uint_as_float(__float_as_uint(mx / 127.f) & ~3u) : 1.f;
        const float inv = mx > 0.f ? __frcp_rn(sc) : 0.f;
        constexpr int SP = G == 128 ? 2 : 128 / G;  // (sx, -M sx) pairs per 128-k group (16-byte rows)
        if ((j % L) == 0)
            *reinterpret_cast<float2*>(xsc + (((size_t)t * (K / 128) + (16 * j) / 128) * SP +
                                              ((16 * j) % 128) / G) * 2) = make_float2(sc, -kMagic * sc);
        uint32_t o[4];
#pragma unroll
        for (int u = 0; u < 4; u++) {
            const int q0 = __float2int_rn(v[2 * u] * inv), q1 = __float2int_rn(v[2 * u + 8] * inv);
            const int q2 = __float2int_rn(v[2 * u + 1] * inv), q3 = __float2int_rn(v[2 * u + 9] * inv);
            o[u] = (uint32_t)(q0 & 0xFF) | ((uint32_t)(q1 & 0xFF) << 8) | ((uint32_t)(q2 & 0xFF) << 16) |
                   ((uint32_t)(q3 & 0xFF) << 24);
        }
        *reinterpret_cast<uint4*>(xq + (size_t)t * K + 16 * j) = make_uint4(o[0], o[1], o[2], o[3]);
    }
}



// Persistent ("stream-K") scheduling: the grid is at most the number of SMs; blocks grab work
// units from a counter. Units 0 .. full-1 are whole output tiles (256 x TB, tile = unit, row
// block fastest as in the plain grid); the remaining rem tiles (the last partial wave) are
// split into `parts` K-ranges each: every part stores its fp32 partial to the workspace
// [tile][part][ROWS][TB] and sk_reduce_kernel sums the parts in a fixed order (deterministic)
// and runs the epilogue. The work counter is zeroed by x_to_i8_kernel.
// Q8 (W8A8 of an INT8 checkpoint): the weights are already signed int8 in the s8 m16n8k32 A-fragment order with the
// activation permutation of the pre-pass (q8_layout.h), so a stage stages 4 uint4 per 16-row tile (INT4: 2) and they
// enter the MMA as loaded; the rest (s8 x s8 from the magic constant, {sx, -M sx} flush, stream-K) is unchanged.
// |sum| per activation group <= 128 * 128 * 127 < 2^22 keeps the magic-constant accumulation exact for G <= 128.
template <int WT, int TB, int G, bool DIRECT, bool Q8 = false>
__global__ void __launch_bounds__(kThreads) gemm_i8_kernel(const uint4* __restrict__ wq,
                                                          const bf16* __restrict__ ws, int N, int K,
                                                          const int8_t* __restrict__ x,
                                                          const float* __restrict__ xsc, int T,
                                                          float* __restrict__ c, int ldc, bool glu,
                                                          int* __restrict__ ctr, float* __restrict__ wsp,
                                                          int full, int parts) {
    extern __shared__ __align__(128) uint4 dyn_smem[];
    __shared__ int s_unit;
    uint4* xs = dyn_smem;                                                     // [STAGES][TB * 8]
    constexpr int SUB = BKI / G;  // activation groups per stage
    constexpr int SP = SUB < 2 ? 2 : SUB;  // stored (sx, -M sx) pairs per token and stage
    float* ss = reinterpret_cast<float*>(dyn_smem + STAGES * TB * 8);  // [STAGES][TB][SP][sx, -M sx]
    // weights of the next stage, staged by cp.async (double buffer): [2][WU chunks][thread]
    constexpr int WU = Q8 ? 8 : 4;  // uint4 per thread and stage (2 tiles x 2 64-k chunks; Q8: 2 x 4 32-k sub-chunks)
    uint4* wsm = dyn_smem + STAGES * TB * 8 + STAGES * TB * SP / 2;
    uint4* ssm = wsm + 2 * WU * kThreads;  // group scales of the stage: [buf][warp][4 x 16 B]
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    constexpr int WR = 8 / WT, NT8 = TB / 8 / WT, ROWS = block_rows<WT>();
    static_assert(NT8 >= 2 && NT8 % 2 == 0, "token tile");
    static_assert(G == 32 || G == 64 || G == 128, "group");
    const int wr = warp % WR, wt = warp / WR;
    const int g = lane >> 2, t = lane & 3;
    const int nkt = K / BKI;
    const int groups = K >> 7;
    const int rb = (N + ROWS - 1) / ROWS;
    const int tiles = rb * ((T + TB - 1) / TB);
    const int total = full + (tiles - full) * parts;

    for (;;) {
        if (tid == 0) s_unit = atomicAdd(ctr, 1);
        __syncthreads();
        const int u = s_unit;
        if (u >= total) break;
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
        const int nk = ke - kb;
        const int row0 = (tile % rb) * ROWS + wr * 32;
        const int tok0 = (tile / rb) * TB;

        auto load_x = [&](int stage, int kc) {
            uint4* xb = xs + stage * TB * 8;
#pragma unroll
            for (int i = 0; i < (TB * 8 + kThreads - 1) / kThreads; i++) {
                const int idx = tid + i * kThreads;
                if (idx >= TB * 8) break;
                const int r = idx >> 3, ch = idx & 7;
                const int tok = tok0 + r;
                const int8_t* src = x + (size_t)min(tok, T - 1) * K + (kb + kc) * BKI + ch * 16;
                cp_async16(&xb[swz(r, ch)], src, tok < T);
            }
            {  // scales: SP / 2 16-byte pieces per token
                constexpr int P = SP / 2;
                if (tid < TB * P) {
                    const int tok = tok0 + tid / P, pc = tid % P;
                    const float* src = xsc + (((size_t)min(tok, T - 1) * groups + kb + kc) * SP + pc * 2) * 2;
                    cp_async16(ss + ((stage * TB + tid / P) * SP + pc * 2) * 2, src, tok < T);
                }
            }
        };

        float acc[2][NT8][4];
#pragma unroll
        for (int i = 0; i < 2; i++)
#pragma unroll
            for (int j = 0; j < NT8; j++)
#pragma unroll
                for (int e = 0; e < 4; e++) acc[i][j][e] = 0.f;

        const int rt0 = row0 / 16;
        const bool v0 = rt0 < N / 16, v1 = rt0 + 1 < N / 16;
        const uint4* wp0 = wq + (size_t)(v0 ? rt0 : 0) * (K / 64) * (Q8 ? 2 : 1) * 32 + lane;
        const uint4* wp1 = wq + (size_t)(v1 ? rt0 + 1 : 0) * (K / 64) * (Q8 ? 2 : 1) * 32 + lane;
        // (rows past N: zero-filled -> w = -8 (Q8: 0); their results are never stored)
        const bf16* sp0 = ws + (size_t)(v0 ? rt0 : 0) * groups * 16;
        const bf16* sp1 = ws + (size_t)(v1 ? rt0 + 1 : 0) * groups * 16;
        auto load_w = [&](int buf, int kc) {
            uint4* d = wsm + (size_t)buf * WU * kThreads + tid;  // [buf][chunk][thread]: conflict-free
            if constexpr (Q8) {
                const size_t ci = (size_t)(kb + kc) * 4;  // first 32-k sub-chunk of the stage
#pragma unroll
                for (int j = 0; j < 4; j++) {
                    cp_async16(d + j * kThreads, wp0 + (ci + j) * 32, v0);
                    cp_async16(d + (4 + j) * kThreads, wp1 + (ci + j) * 32, v1);
                }
            } else {
                const size_t ci = (size_t)(kb + kc) * 2;  // first 64-k chunk of the stage
                cp_async16(d + 0 * kThreads, wp0 + ci * 32, v0);
                cp_async16(d + 1 * kThreads, wp0 + (ci + 1) * 32, v0);
                cp_async16(d + 2 * kThreads, wp1 + ci * 32, v1);
                cp_async16(d + 3 * kThreads, wp1 + (ci + 1) * 32, v1);
            }
            if (lane < 4)  // 2 m-tiles x 16 bf16 scales (always a valid address; row 0 for rows past N)
                cp_async16(ssm + (buf * 8 + warp) * 4 + lane,
                           (lane < 2 ? sp0 : sp1) + ((size_t)(kb + kc) * 16) + (lane & 1) * 8, true);
        };

        // groups: [x(0) w(0)] [x(1)] ... each iteration kc then commits [w(kc+1)] and [x(kc+2)];
        // the wait<1> at the top of iteration kc leaves only x(kc+1) pending: x(kc), w(kc) are in
        load_w(0, 0);
#pragma unroll
        for (int s = 0; s < STAGES - 1; s++) {
            if (s < nk) load_x(s, s);
            cp_async_commit();
        }

        for (int kc = 0; kc < nk; kc++) {
            cp_async_wait<STAGES - 2>();
            __syncthreads();
            if (kc + 1 < nk) load_w((kc + 1) & 1, kc + 1);
            cp_async_commit();
            if (kc + STAGES - 1 < nk) load_x((kc + STAGES - 1) % STAGES, kc + STAGES - 1);
            cp_async_commit();

            uint32_t aw[2][4][4];  // [mtile][k32 step][reg]
            if constexpr (Q8) {
                const uint4* d = wsm + (size_t)(kc & 1) * WU * kThreads + tid;
#pragma unroll
                for (int i = 0; i < 2; i++)
#pragma unroll
                    for (int j = 0; j < 4; j++) {
                        const uint4 v = d[(i * 4 + j) * kThreads];
                        aw[i][j][0] = v.x; aw[i][j][1] = v.y; aw[i][j][2] = v.z; aw[i][j][3] = v.w;
                    }
            } else {
                const uint4* d = wsm + (size_t)(kc & 1) * 4 * kThreads + tid;
                const uint4 q00 = d[0], q01 = d[kThreads], q10 = d[2 * kThreads], q11 = d[3 * kThreads];
                dequant_s8(q00.x, q00.y, aw[0][0]);
                dequant_s8(q00.z, q00.w, aw[0][1]);
                dequant_s8(q01.x, q01.y, aw[0][2]);
                dequant_s8(q01.z, q01.w, aw[0][3]);
                dequant_s8(q10.x, q10.y, aw[1][0]);
                dequant_s8(q10.z, q10.w, aw[1][1]);
                dequant_s8(q11.x, q11.y, aw[1][2]);
                dequant_s8(q11.z, q11.w, aw[1][3]);
            }
            const bf16* s0 = reinterpret_cast<const bf16*>(ssm + ((kc & 1) * 8 + warp) * 4);
            const bf16* s1 = s0 + 16;
            const float sw[2][2] = {{__bfloat162float(s0[g]), __bfloat162float(s0[g + 8])},
                                    {__bfloat162float(s1[g]), __bfloat162float(s1[g + 8])}};

            const int stage = kc % STAGES;
            const uint4* xb = xs + stage * TB * 8;
            const float* sb = ss + stage * TB * SP * 2;
#pragma unroll
            for (int jp = 0; jp < NT8 / 2; jp++) {
                float tmp[2][2][4];
                uint32_t cc[2][2][4];
#pragma unroll
                for (int s = 0; s < 4; s++) {
                    const int mi = lane >> 3;
                    const int r = wt * (TB / WT) + (jp * 2 + (mi >> 1)) * 8 + (lane & 7);
                    const int chn = s * 2 + (mi & 1);
                    uint32_t b[4];
                    ldmatrix_x4(b, &xb[swz(r, chn)]);
                    if ((s % (4 / SUB)) == 0) {
#pragma unroll
                        for (int i = 0; i < 2; i++) {
                            mma_s8_init(cc[i][0], aw[i][s], b[0], b[1]);
                            mma_s8_init(cc[i][1], aw[i][s], b[2], b[3]);
                        }
                    } else {
#pragma unroll
                        for (int i = 0; i < 2; i++) {
                            mma_s8(cc[i][0], aw[i][s], b[0], b[1]);
                            mma_s8(cc[i][1], aw[i][s], b[2], b[3]);
                        }
                    }
                    if (((s + 1) % (4 / SUB)) == 0) {  // end of an activation group: flush
                        const int sub = s / (4 / SUB);
#pragma unroll
                        for (int h = 0; h < 2; h++) {
                            const int tk = wt * (TB / WT) + (jp * 2 + h) * 8 + 2 * t;
                            const float2 pa = *reinterpret_cast<const float2*>(sb + (tk * SP + sub) * 2);
                            const float2 pb = *reinterpret_cast<const float2*>(sb + ((tk + 1) * SP + sub) * 2);
#pragma unroll
                            for (int i = 0; i < 2; i++) {
#pragma unroll
                                for (int e = 0; e < 4; e++) {
                                    const float f = __int_as_float(cc[i][h][e]);
                                    const float sx = (e & 1) ? pb.x : pa.x, nm = (e & 1) ? pb.y : pa.y;
                                    // fma(f, sx, -M sx) == (f - M) * sx rounded once (M sx exact)
                                    if (DIRECT) {
                                        acc[i][jp * 2 + h][e] = fmaf(fmaf(f, sx, nm), sw[i][e >> 1], acc[i][jp * 2 + h][e]);
                                    } else if (sub == 0) {
                                        tmp[i][h][e] = fmaf(f, sx, nm);
                                    } else {
                                        tmp[i][h][e] += fmaf(f, sx, nm);
                                    }
                                }
                            }
                        }
                    }
                }
                if (!DIRECT) {
#pragma unroll
                    for (int i = 0; i < 2; i++)
#pragma unroll
                        for (int h = 0; h < 2; h++) {
                            float* a = acc[i][jp * 2 + h];
                            a[0] = fmaf(tmp[i][h][0], sw[i][0], a[0]);
                            a[1] = fmaf(tmp[i][h][1], sw[i][0], a[1]);
                            a[2] = fmaf(tmp[i][h][2], sw[i][1], a[2]);
                            a[3] = fmaf(tmp[i][h][3], sw[i][1], a[3]);
                        }
                }
            }
        }
        cp_async_wait<0>();

        if (part >= 0) {  // split tile: publish the fp32 partial, sk_reduce_kernel sums the parts
            float* pw = wsp + ((size_t)(tile - full) * parts + part) * ROWS * TB;
#pragma unroll
            for (int i = 0; i < 2; i++)
#pragma unroll
                for (int j = 0; j < NT8; j++) {
                    const int lr = wr * 32 + i * 16 + g, lt = wt * (TB / WT) + j * 8 + 2 * t;
                    *reinterpret_cast<float2*>(pw + (size_t)lr * TB + lt) = make_float2(acc[i][j][0], acc[i][j][1]);
                    *reinterpret_cast<float2*>(pw + (size_t)(lr + 8) * TB + lt) = make_float2(acc[i][j][2], acc[i][j][3]);
                }
        }
        const bool emit = part < 0;
        if (emit) {
            if (glu) {
                bf16* act = reinterpret_cast<bf16*>(c);
#pragma unroll
                for (int i = 0; i < 2; i++) {
                    if (!(i == 0 ? v0 : v1)) continue;
                    const int col = (row0 + i * 16) / 2 + g;
#pragma unroll
                    for (int j = 0; j < NT8; j++) {
                        const int tk = tok0 + wt * (TB / WT) + j * 8 + 2 * t;
                        if (tk < T)
                            act[(size_t)tk * ldc + col] =
                                __float2bfloat16(acc[i][j][0] / (1.f + __expf(-acc[i][j][0])) * acc[i][j][2]);
                        if (tk + 1 < T)
                            act[(size_t)(tk + 1) * ldc + col] =
                                __float2bfloat16(acc[i][j][1] / (1.f + __expf(-acc[i][j][1])) * acc[i][j][3]);
                    }
                }
            } else {
#pragma unroll
                for (int i = 0; i < 2; i++) {
                    if (!(i == 0 ? v0 : v1)) continue;
                    const int r = row0 + i * 16 + g;
#pragma unroll
                    for (int j = 0; j < NT8; j++) {
                        const int tk = tok0 + wt * (TB / WT) + j * 8 + 2 * t;
                        if (tk < T) {
                            c[(size_t)tk * ldc + r] = acc[i][j][0];
                            c[(size_t)tk * ldc + r + 8] = acc[i][j][2];
                        }
                        if (tk + 1 < T) {
                            c[(size_t)(tk + 1) * ldc + r] = acc[i][j][1];
                            c[(size_t)(tk + 1) * ldc + r + 8] = acc[i][j][3];
                        }
                    }
                }
            }
        }
        __syncthreads();  // smem stages are reused by the next unit's prologue
    }
}

