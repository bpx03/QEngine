//@ Shared GEMM kernels (27B prefill, Flash-Next / Qwen4 dense GEMMs): W4 GEMM, fp16-accumulate W4 GEMM. Lines 26-467 of gemm.cu before the gemm split.
//@ Holds: the anonymous namespace opens here; W4 GEMM tiles and kernels, fp16-accumulate variant.
//@ Piece of gemm.cu, included there first, at file scope; not a standalone file.
namespace {

constexpr int BT = 128;   // tokens per block
constexpr int BK = 64;    // k per pipeline stage
constexpr int STAGES = 3;
constexpr int kThreads = 256;
// 8 warps as WR (rows) x WT (tokens); a warp covers 32 weight rows x (128 / WT) tokens.
// WT = 1 (block = 256 rows) dequantizes each weight fragment once per 128 tokens.
template <int WT> constexpr int block_rows() { return 32 * (8 / WT); }

__device__ __forceinline__ void cp_async16(void* smem, const void* gmem, bool pred) {
    const unsigned s = __cvta_generic_to_shared(smem);
    const int n = pred ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(s), "l"(gmem), "r"(n));
}
__device__ __forceinline__ void cp_async8(void* smem, const void* gmem, bool pred) {
    const unsigned s = __cvta_generic_to_shared(smem);
    const int n = pred ? 8 : 0;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;" ::"r"(s), "l"(gmem), "r"(n));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;"); }
template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;" ::"n"(N));
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t r[4], const void* smem) {
    const unsigned s = __cvta_generic_to_shared(smem);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(s));
}

__device__ __forceinline__ void mma_bf16(float c[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, "
        "{%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// X tile in shared memory: [BT tokens][BK k] bf16, 128-byte rows, 16-byte chunks XOR-swizzled
// by (row & 7) so ldmatrix row reads are bank-conflict free.
__device__ __forceinline__ int swz(int row, int chunk) { return row * 8 + (chunk ^ (row & 7)); }

// Dequantize one packed u32 (8 nibbles) into 4 bf16x2 A-fragment registers, scaled by the
// row scales (rows g and g+8) and rounded to bf16 like the reference decompression.
__device__ __forceinline__ void dequant_scaled(uint32_t q, bf162 sg, bf162 sg8, uint32_t a[4]) {
    const bf162 bias = __halves2bfloat162(__float2bfloat16(136.f), __float2bfloat16(136.f));
#pragma unroll
    for (int j = 0; j < 4; j++) {
        uint32_t v = ((q >> (4 * j)) & 0x000F000Fu) | 0x43004300u;
        bf162 h = __hsub2(*reinterpret_cast<bf162*>(&v), bias);
        h = __hmul2(h, (j & 1) ? sg8 : sg);
        a[j] = *reinterpret_cast<uint32_t*>(&h);
    }
}

// TB: tokens per block (128 for prefill chunks; 64 / 32 for short appends, so little compute is
// spent on padding rows)
template <bool W4T, int WT, int TB = BT>
__global__ void __launch_bounds__(kThreads) gemm_kernel(const uint4* __restrict__ wq,
                                                       const bf16* __restrict__ ws, int N, int K,
                                                       const bf16* __restrict__ x, int ldx, int T,
                                                       float* __restrict__ c, int ldc,
                                                       size_t cstride, bool glu) {
    __shared__ __align__(128) uint4 xs[STAGES][TB * BK / 8];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    constexpr int WR = 8 / WT, NT8 = TB / 8 / WT;  // n-tiles (8 tokens) per warp
    static_assert(NT8 >= 2 && NT8 % 2 == 0, "token tile");
    const int wr = warp % WR, wt = warp / WR;  // warp row group, warp token group
    const int g = lane >> 2, t = lane & 3;
    const int row0 = blockIdx.x * block_rows<WT>() + wr * 32;  // two 16-row tiles
    const int tok0 = blockIdx.y * TB;
    // split-K over gridDim.z (tiny N): slice z covers chunks [kb, ke) and writes c + z*cstride
    const int nkt = K / BK;
    const int kb = blockIdx.z * nkt / gridDim.z, ke = (blockIdx.z + 1) * nkt / gridDim.z;
    const int nk = ke - kb;
    c += blockIdx.z * cstride;

    // --- producer: X tile loads (each thread 4 x 16B per stage) ---
    auto load_x = [&](int stage, int kc) {
#pragma unroll
        for (int i = 0; i < (TB * BK / 8 + kThreads - 1) / kThreads; i++) {
            const int idx = tid + i * kThreads;
            if (idx >= TB * BK / 8) break;
            const int r = idx >> 3, ch = idx & 7;
            const int tok = tok0 + r;
            const bf16* src = x + (size_t)min(tok, T - 1) * ldx + (kb + kc) * BK + ch * 8;
            cp_async16(&xs[stage][swz(r, ch)], src, tok < T);
        }
    };

    float acc[2][NT8][4];
#pragma unroll
    for (int i = 0; i < 2; i++)
#pragma unroll
        for (int j = 0; j < NT8; j++)
#pragma unroll
            for (int e = 0; e < 4; e++) acc[i][j][e] = 0.f;

    // weight fragment pointers for the warp's two 16-row tiles (N may not fill the block)
    const int rt0 = row0 / 16;
    const bool v0 = rt0 < N / 16, v1 = rt0 + 1 < N / 16;
    const uint4* wp0;
    const uint4* wp1;
    if (W4T) {
        wp0 = wq + (size_t)rt0 * (K / 64) * 32 + lane;
        wp1 = wq + (size_t)(rt0 + 1) * (K / 64) * 32 + lane;
    } else {
        wp0 = wq + (size_t)rt0 * (K / 16) * 32 + lane;
        wp1 = wq + (size_t)(rt0 + 1) * (K / 16) * 32 + lane;
    }

#pragma unroll
    for (int s = 0; s < STAGES - 1; s++) {
        if (s < nk) load_x(s, s);
        cp_async_commit();
    }

    for (int kc = 0; kc < nk; kc++) {
        // weights for this k chunk (A fragments), loaded before waiting on the X tile
        uint32_t aw[2][4][4];  // [mtile][kstep][reg]
        if (W4T) {
            const uint4 z = make_uint4(0x88888888u, 0x88888888u, 0x88888888u, 0x88888888u);
            const uint4 q0 = v0 ? wp0[(size_t)(kb + kc) * 32] : z;
            const uint4 q1 = v1 ? wp1[(size_t)(kb + kc) * 32] : z;
            const int gi = ((kb + kc) * BK) >> 7;
            const int groups = K >> 7;
            const bf16* s0 = ws + ((size_t)(v0 ? rt0 : 0) * groups + gi) * 16;
            const bf16* s1 = ws + ((size_t)(v1 ? rt0 + 1 : 0) * groups + gi) * 16;
            const bf162 s0g = __bfloat162bfloat162(s0[g]), s0g8 = __bfloat162bfloat162(s0[g + 8]);
            const bf162 s1g = __bfloat162bfloat162(s1[g]), s1g8 = __bfloat162bfloat162(s1[g + 8]);
            const uint32_t w0[4] = {q0.x, q0.y, q0.z, q0.w}, w1[4] = {q1.x, q1.y, q1.z, q1.w};
#pragma unroll
            for (int s = 0; s < 4; s++) {
                dequant_scaled(w0[s], s0g, s0g8, aw[0][s]);
                dequant_scaled(w1[s], s1g, s1g8, aw[1][s]);
            }
        } else {
            const uint4 z = make_uint4(0, 0, 0, 0);
#pragma unroll
            for (int s = 0; s < 4; s++) {
                const uint4 a0 = v0 ? wp0[(size_t)((kb + kc) * 4 + s) * 32] : z;
                const uint4 a1 = v1 ? wp1[(size_t)((kb + kc) * 4 + s) * 32] : z;
                aw[0][s][0] = a0.x; aw[0][s][1] = a0.y; aw[0][s][2] = a0.z; aw[0][s][3] = a0.w;
                aw[1][s][0] = a1.x; aw[1][s][1] = a1.y; aw[1][s][2] = a1.z; aw[1][s][3] = a1.w;
            }
        }

        cp_async_wait<STAGES - 2>();
        __syncthreads();
        // prefetch stage kc + STAGES - 1 (its buffer was consumed in iteration kc - 1)
        if (kc + STAGES - 1 < nk) load_x((kc + STAGES - 1) % STAGES, kc + STAGES - 1);
        cp_async_commit();

        const uint4* xb = xs[kc % STAGES];
#pragma unroll
        for (int s = 0; s < 4; s++) {
#pragma unroll
            for (int jp = 0; jp < NT8 / 2; jp++) {  // pairs of n-tiles (8 tokens each)
                const int mi = lane >> 3;
                const int r = wt * (TB / WT) + (jp * 2 + (mi >> 1)) * 8 + (lane & 7);
                const int ch = s * 2 + (mi & 1);
                uint32_t b[4];
                ldmatrix_x4(b, &xb[swz(r, ch)]);
#pragma unroll
                for (int i = 0; i < 2; i++) {
                    mma_bf16(acc[i][jp * 2], aw[i][s], b[0], b[1]);
                    mma_bf16(acc[i][jp * 2 + 1], aw[i][s], b[2], b[3]);
                }
            }
        }
    }
    cp_async_wait<0>();

    // epilogue: c0 (row g, tok 2t) c1 (row g, tok 2t+1) c2 (row g+8, tok 2t) c3 (row g+8, tok 2t+1)
    if (glu) {  // rows g / g + 8 of each 16-row tile: gate / up of activation column tile*8+g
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
        return;
    }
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

// ---------------------------------------------------------------- fp16-accumulate W4 GEMM
// GA102 tensor cores run fp16-accumulate MMA at twice the fp32-accumulate rate. Weights enter
// as exact integers (q - 8) in fp16, activations as fp16 scaled per token so that |x| <= 16:
// a chunk of 64 products then stays far below the fp16 range (64 * 8 * 16 = 8192). Each chunk's
// fp16 partial is scaled by the weight group scale and added to fp32 accumulators; the token
// scale is applied in the epilogue.
__device__ __forceinline__ void mma_h16(uint32_t c[2], const uint32_t a[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, "
        "{%0,%1};"
        : "+r"(c[0]), "+r"(c[1])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void dequant_int_h(uint32_t q, uint32_t a[4]) {
    const half2 bias = __halves2half2(__float2half(1032.f), __float2half(1032.f));
#pragma unroll
    for (int j = 0; j < 4; j++) {
        uint32_t v = ((q >> (4 * j)) & 0x000F000Fu) | 0x64006400u;
        half2 h = __hsub2(*reinterpret_cast<half2*>(&v), bias);
        a[j] = *reinterpret_cast<uint32_t*>(&h);
    }
}

constexpr float kXTarget = 16.f;

// one block per token: xs[t] = amax / 16, xh[t][k] = x[t][k] / xs[t] in fp16
__global__ void x_to_h_kernel(const bf16* __restrict__ x, int ldx, int K, __half* __restrict__ xh,
                              float* __restrict__ xs) {
    const int t = blockIdx.x;
    const bf16* r = x + (size_t)t * ldx;
    float mx = 0.f;
    for (int k = threadIdx.x * 2; k < K; k += blockDim.x * 2) {
        const float2 f = __bfloat1622float2(*reinterpret_cast<const bf162*>(r + k));
        mx = fmaxf(mx, fmaxf(fabsf(f.x), fabsf(f.y)));
    }
    __shared__ float red[32];
    for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = mx;
    __syncthreads();
    if (threadIdx.x < 32) {
        mx = threadIdx.x < (blockDim.x >> 5) ? red[threadIdx.x] : 0.f;
        for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
        if (threadIdx.x == 0) red[0] = mx;
    }
    __syncthreads();
    const float sc = red[0] > 0.f ? red[0] / kXTarget : 1.f, inv = 1.f / sc;
    if (threadIdx.x == 0) xs[t] = sc;
    __half* o = xh + (size_t)t * K;
    for (int k = threadIdx.x * 2; k < K; k += blockDim.x * 2) {
        const float2 f = __bfloat1622float2(*reinterpret_cast<const bf162*>(r + k));
        *reinterpret_cast<half2*>(o + k) = __floats2half2_rn(f.x * inv, f.y * inv);
    }
}

// Q8: INT8 weights in the Q8 layout (q8_layout.h) enter as w / 16 (byte_perm decode, exact; |w / 16| <= 8 as for
// INT4, so the chunk bound above holds) and the flush scale carries the factor 16.
template <int WT, int TB, bool Q8 = false>
__global__ void __launch_bounds__(kThreads) gemm_h_kernel(const uint4* __restrict__ wq,
                                                         const bf16* __restrict__ ws, int N, int K,
                                                         const __half* __restrict__ x,
                                                         const float* __restrict__ xsc, int T,
                                                         float* __restrict__ c, int ldc,
                                                         size_t cstride, bool glu) {
    __shared__ __align__(128) uint4 xs[STAGES][TB * BK / 8];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    constexpr int WR = 8 / WT, NT8 = TB / 8 / WT;
    static_assert(NT8 >= 2 && NT8 % 2 == 0, "token tile");
    const int wr = warp % WR, wt = warp / WR;
    const int g = lane >> 2, t = lane & 3;
    const int row0 = blockIdx.x * block_rows<WT>() + wr * 32;
    const int tok0 = blockIdx.y * TB;
    const int nkt = K / BK;
    const int kb = blockIdx.z * nkt / gridDim.z, ke = (blockIdx.z + 1) * nkt / gridDim.z;
    const int nk = ke - kb;
    c += blockIdx.z * cstride;

    auto load_x = [&](int stage, int kc) {
#pragma unroll
        for (int i = 0; i < (TB * BK / 8 + kThreads - 1) / kThreads; i++) {
            const int idx = tid + i * kThreads;
            if (idx >= TB * BK / 8) break;
            const int r = idx >> 3, ch = idx & 7;
            const int tok = tok0 + r;
            const __half* src = x + (size_t)min(tok, T - 1) * K + (kb + kc) * BK + ch * 8;
            cp_async16(&xs[stage][swz(r, ch)], src, tok < T);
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
    constexpr int UPC = Q8 ? 2 : 1;  // uint4 per lane per 64-k chunk
    const uint4* wp0 = wq + (size_t)rt0 * (K / 64) * UPC * 32 + lane;
    const uint4* wp1 = wq + (size_t)(rt0 + 1) * (K / 64) * UPC * 32 + lane;

#pragma unroll
    for (int s = 0; s < STAGES - 1; s++) {
        if (s < nk) load_x(s, s);
        cp_async_commit();
    }

    for (int kc = 0; kc < nk; kc++) {
        uint32_t aw[2][4][4];
        const int gi = ((kb + kc) * BK) >> 7;
        const int groups = K >> 7;
        const bf16* s0 = ws + ((size_t)(v0 ? rt0 : 0) * groups + gi) * 16;
        const bf16* s1 = ws + ((size_t)(v1 ? rt0 + 1 : 0) * groups + gi) * 16;
        constexpr float kWs = Q8 ? 16.f : 1.f;  // Q8 weights enter as w / 16
        const float sc[2][2] = {{__bfloat162float(s0[g]) * kWs, __bfloat162float(s0[g + 8]) * kWs},
                                {__bfloat162float(s1[g]) * kWs, __bfloat162float(s1[g + 8]) * kWs}};
        if constexpr (Q8) {
            const uint4 z = make_uint4(0, 0, 0, 0);
            const size_t c0 = (size_t)(kb + kc) * 2;
            const uint4 q00 = v0 ? wp0[c0 * 32] : z, q01 = v0 ? wp0[(c0 + 1) * 32] : z;
            const uint4 q10 = v1 ? wp1[c0 * 32] : z, q11 = v1 ? wp1[(c0 + 1) * 32] : z;
#pragma unroll
            for (int s = 0; s < 4; s++) {
                q8_frag_h(s < 2 ? q00 : q01, s & 1, aw[0][s]);
                q8_frag_h(s < 2 ? q10 : q11, s & 1, aw[1][s]);
            }
        } else {
            const uint4 z = make_uint4(0x88888888u, 0x88888888u, 0x88888888u, 0x88888888u);
            const uint4 q0 = v0 ? wp0[(size_t)(kb + kc) * 32] : z;
            const uint4 q1 = v1 ? wp1[(size_t)(kb + kc) * 32] : z;
            const uint32_t w0[4] = {q0.x, q0.y, q0.z, q0.w}, w1[4] = {q1.x, q1.y, q1.z, q1.w};
#pragma unroll
            for (int s = 0; s < 4; s++) {
                dequant_int_h(w0[s], aw[0][s]);
                dequant_int_h(w1[s], aw[1][s]);
            }
        }

        cp_async_wait<STAGES - 2>();
        __syncthreads();
        if (kc + STAGES - 1 < nk) load_x((kc + STAGES - 1) % STAGES, kc + STAGES - 1);
        cp_async_commit();

        const uint4* xb = xs[kc % STAGES];
#pragma unroll
        for (int jp = 0; jp < NT8 / 2; jp++) {
            uint32_t ch[2][2][2] = {};
#pragma unroll
            for (int s = 0; s < 4; s++) {
                const int mi = lane >> 3;
                const int r = wt * (TB / WT) + (jp * 2 + (mi >> 1)) * 8 + (lane & 7);
                const int chn = s * 2 + (mi & 1);
                uint32_t b[4];
                ldmatrix_x4(b, &xb[swz(r, chn)]);
#pragma unroll
                for (int i = 0; i < 2; i++) {
                    mma_h16(ch[i][0], aw[i][s], b[0], b[1]);
                    mma_h16(ch[i][1], aw[i][s], b[2], b[3]);
                }
            }
#pragma unroll
            for (int i = 0; i < 2; i++)
#pragma unroll
                for (int h = 0; h < 2; h++) {
                    const float2 lo = __half22float2(*reinterpret_cast<half2*>(&ch[i][h][0]));
                    const float2 hi = __half22float2(*reinterpret_cast<half2*>(&ch[i][h][1]));
                    float* a = acc[i][jp * 2 + h];
                    a[0] += lo.x * sc[i][0];
                    a[1] += lo.y * sc[i][0];
                    a[2] += hi.x * sc[i][1];
                    a[3] += hi.y * sc[i][1];
                }
        }
    }
    cp_async_wait<0>();

    // token scales
#pragma unroll
    for (int j = 0; j < NT8; j++) {
        const int tk = tok0 + wt * (TB / WT) + j * 8 + 2 * t;
        const float sa = tk < T ? xsc[tk] : 0.f, sb = tk + 1 < T ? xsc[tk + 1] : 0.f;
#pragma unroll
        for (int i = 0; i < 2; i++) {
            acc[i][j][0] *= sa; acc[i][j][2] *= sa;
            acc[i][j][1] *= sb; acc[i][j][3] *= sb;
        }
    }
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
        return;
    }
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

