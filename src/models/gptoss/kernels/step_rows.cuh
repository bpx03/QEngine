// gpt-oss kernels: dense products with the rows of a step as tensor-core columns (round 7). Lines 744-906 of src/gptoss/gptoss_kernels.cuh before the split.
// Holds: mma_bf16, dense_mma, k_gemv_m, k_qkv_m.
// A piece of kernels.cuh, included there inside namespace gptoss after exchange_ar_split.cuh; not a standalone header.
// ---------------------------------------------------------------- dense products with the rows of a step as tensor-core columns (round 7)
// out[c][row] = W[row] . x[c] for 16 weight rows and up to 8 NC input rows; bf16 operands, fp32 accumulation in the
// MMA. A block owns the 16 weight rows wa + g and wb + g (g = 0..7); its warps split K (K % 32 == 0) into runs of
// 32-weight groups. In a group, lane (g, t) takes 16 B = 8 weights of row wa + g and of row wb + g at element 8 t,
// and the same 8 elements of input row g (and g + 8): two MMAs per group, the k index of the MMA being a fixed
// permutation of the 16 elements a quad of lanes holds (the same permutation on both operands). So every weight
// load is a coalesced 16 B load and the weights go from memory into the fragments as they are.
// A column's sums see only that column's input: the value of (row, input row) is the same for every R and every
// column the input sits in (gptoss_kbench d7check), which is what batch == alone and drafts == plain need; the
// single-row step runs the same kernels. The warp partials are added in warp order.
// After the call warp 0's lane (g, t) holds c[4 n + 0..3] = rows wa + g / wa + g / wb + g / wb + g of input rows
// 8 n + 2 t / 2 t + 1 / 2 t / 2 t + 1; the other warps return false.
constexpr int DM_MAXW = 16;
__host__ __device__ constexpr int dm_smem(int NC, int warps) { return warps * 4 * NC * 32 * 4; }
// warps per block: ~9 groups (288 weights of each of the 16 rows) per warp: 10 for K = 2880, 6 for 1536, 4 for 1024
// (gptoss_kbench, card A: q/k/v 15.2 us at 5-15 warps; o_proj 12.1 / 12.4 / 12.4 us at 6 / 8 / 12)
__host__ __device__ constexpr int dm_warps(int K) { return ((K >> 5) + 8) / 9 > DM_MAXW ? DM_MAXW : ((K >> 5) + 8) / 9; }
__device__ __forceinline__ void mma_bf16(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
template <int NC, int UG>
__device__ __forceinline__ bool dense_mma(const bf16* wa, const bf16* wb, int K, const bf16* x, int ldx, int R, float* red, float* c) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3, nw = blockDim.x >> 5;
    const int G = K >> 5, j0 = warp * G / nw, j1 = (warp + 1) * G / nw;
    const uint4* pa = (const uint4*)(wa + (size_t)g * K) + t;       // 4 uint4 per group
    const uint4* pb = (const uint4*)(wb + (size_t)g * K) + t;
    const uint4* px[NC];
    bool xon[NC];
#pragma unroll
    for (int n = 0; n < NC; n++) {
        xon[n] = 8 * n + g < R;
        px[n] = (const uint4*)(x + (size_t)(xon[n] ? 8 * n + g : 0) * ldx) + t;
    }
#pragma unroll
    for (int i = 0; i < 4 * NC; i++) c[i] = 0.f;
    int j = j0;
    for (; j + UG <= j1; j += UG) {   // UG groups per round: 2 UG weight loads of a lane in flight
        uint4 a[UG], b[UG];
#pragma unroll
        for (int u = 0; u < UG; u++) {
            a[u] = pa[4 * (j + u)];
            b[u] = pb[4 * (j + u)];
        }
#pragma unroll
        for (int n = 0; n < NC; n++)
#pragma unroll
            for (int u = 0; u < UG; u++) {
                uint4 xv = make_uint4(0, 0, 0, 0);
                if (xon[n]) xv = px[n][4 * (j + u)];
                mma_bf16(c + 4 * n, a[u].x, b[u].x, a[u].y, b[u].y, xv.x, xv.y);
                mma_bf16(c + 4 * n, a[u].z, b[u].z, a[u].w, b[u].w, xv.z, xv.w);
            }
    }
    for (; j < j1; j++) {
        const uint4 a = pa[4 * j], b = pb[4 * j];
#pragma unroll
        for (int n = 0; n < NC; n++) {
            uint4 xv = make_uint4(0, 0, 0, 0);
            if (xon[n]) xv = px[n][4 * j];
            mma_bf16(c + 4 * n, a.x, b.x, a.y, b.y, xv.x, xv.y);
            mma_bf16(c + 4 * n, a.z, b.z, a.w, b.w, xv.z, xv.w);
        }
    }
    if (nw == 1) return true;
#pragma unroll
    for (int i = 0; i < 4 * NC; i++) red[(warp * 4 * NC + i) * 32 + lane] = c[i];
    __syncthreads();
    if (warp) return false;
    for (int w = 1; w < nw; w++)
#pragma unroll
        for (int i = 0; i < 4 * NC; i++) c[i] += red[(w * 4 * NC + i) * 32 + lane];
    return true;
}
// o_proj (and any dense [N][K] product, N % 16 == 0): block = weight rows 16 b .. 16 b + 15
template <int NC, int UG = 2, int PUSH = 0>
__global__ void __launch_bounds__(32 * DM_MAXW) k_gemv_m(const bf16* W, int N, int K, const bf16* x, int ldx, int R,
                                                         const bf16* bias, float* out, int ldo, const __grid_constant__ ArPush ps = ArPush{}) {
    extern __shared__ float red[];   // dm_smem(NC, warps) bytes
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int ra = blockIdx.x * 16 + g, rb = ra + 8;
    float c[4 * NC];
    // loaded before the products: the epilogue then waits for nothing but the sums
    const float ba = bias ? bf2f(bias[ra]) : 0.f, bb = bias ? bf2f(bias[rb]) : 0.f;
    if (!dense_mma<NC, UG>(W + (size_t)blockIdx.x * 16 * K, W + (size_t)(blockIdx.x * 16 + 8) * K, K, x, ldx, R, red, c)) return;
#pragma unroll
    for (int n = 0; n < NC; n++)
#pragma unroll
        for (int h = 0; h < 2; h++) {
            const int col = 8 * n + 2 * t + h;
            const float va = c[4 * n + h] + ba, vb = c[4 * n + 2 + h] + bb;
            if (col < R) {
                out[(size_t)col * ldo + ra] = va;
                out[(size_t)col * ldo + rb] = vb;
            }
            if (PUSH) {   // (out row = H floats = the payload; the peers' row stride is 4 ARW floats) lanes g = 0 and 4 gather rows ra .. ra + 3 (lanes + 4, + 8, + 12) and store one word per peer
                const float a1 = __shfl_down_sync(0xffffffffu, va, 4), a2 = __shfl_down_sync(0xffffffffu, va, 8), a3 = __shfl_down_sync(0xffffffffu, va, 12);
                const float b1 = __shfl_down_sync(0xffffffffu, vb, 4), b2 = __shfl_down_sync(0xffffffffu, vb, 8), b3 = __shfl_down_sync(0xffffffffu, vb, 12);
#ifndef GPTOSS_AR_NOSTORE
                if (col < R && (g & 3) == 0)
                    for (int i = 0; i < ps.n; i++) {
                        float* d = ps.d[i] + (size_t)col * (4 * ARW);
                        asm volatile("st.volatile.global.v4.f32 [%0], {%1, %2, %3, %4};" ::"l"(d + ra), "f"(va), "f"(a1), "f"(a2), "f"(a3) : "memory");
                        asm volatile("st.volatile.global.v4.f32 [%0], {%1, %2, %3, %4};" ::"l"(d + rb), "f"(vb), "f"(b1), "f"(b2), "f"(b3) : "memory");
                    }
#endif
            }
        }
}
// q | k | v: block = 8 RoPE pairs (rows d and d + 32) of one head; the epilogue of k_qkv per (pair, input row)
template <int NC, int UG = 2>
__global__ void __launch_bounds__(32 * DM_MAXW) k_qkv_m(const bf16* W, const bf16* bias, const bf16* x, int nq, int kvn,
                                                        const int* posp, const float* invf, float att, float* q, bf16* Kd,
                                                        bf16* Vd, int ring, int R) {
    extern __shared__ float red[];   // dm_smem(NC, warps) bytes
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int head = blockIdx.x >> 2, d = (blockIdx.x & 3) * 8 + g;
    const int r0 = head * 64 + d, r1 = r0 + 32;
    float c[4 * NC];
    // everything the epilogue needs is loaded and computed before the products: it then waits for the sums only
    const float b0 = bf2f(bias[r0]), b1 = bf2f(bias[r1]);
    const bool rot = head < nq + kvn, isk = head < nq + kvn;
    float cs[2 * NC], sn[2 * NC];
    size_t krow[2 * NC];
#pragma unroll
    for (int i = 0; i < 2 * NC; i++) {
        const int rr = 8 * (i >> 1) + 2 * t + (i & 1);
        cs[i] = 1.f;
        sn[i] = 0.f;
        krow[i] = 0;
        if (rr >= R || threadIdx.x >= 32) continue;
        const int pos = posp[rr];
        if (rot) {
            const float fr = (float)pos * invf[d];
            cs[i] = cosf(fr) * att;
            sn[i] = sinf(fr) * att;
        }
        krow[i] = ring == 2 ? (size_t)rr : ring ? (size_t)posp[2 * MAXR + rr] * RING_ROWS + (size_t)(pos & 255) : (size_t)posp[MAXR + rr] + (size_t)pos;
    }
    if (!dense_mma<NC, UG>(W + (size_t)(r0 - g) * 2880, W + (size_t)(r1 - g) * 2880, 2880, x, 2880, R, red, c)) return;
#pragma unroll
    for (int i = 0; i < 2 * NC; i++) {
        const int n = i >> 1, h = i & 1, rr = 8 * n + 2 * t + h;
        if (rr >= R) continue;
        float a = c[4 * n + h] + b0, b = c[4 * n + 2 + h] + b1;
        if (rot) {
            // explicit operations: the NC = 1 and NC = 2 instances must round alike (review r7 L3)
            const float x1 = __fmaf_rn(a, cs[i], -__fmul_rn(b, sn[i])), x2 = __fmaf_rn(b, cs[i], __fmul_rn(a, sn[i]));
            a = x1;
            b = x2;
        }
        if (head < nq) {
            q[(size_t)rr * nq * 64 + r0] = a;
            q[(size_t)rr * nq * 64 + r1] = b;
            continue;
        }
        bf16* dst = (isk ? Kd : Vd) + (krow[i] * kvn + (head - nq - (isk ? 0 : kvn))) * 64;
        dst[d] = __float2bfloat16_rn(a);
        dst[d + 32] = __float2bfloat16_rn(b);
    }
}

