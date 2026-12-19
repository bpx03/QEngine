// Flash-Next / Qwen4 kernels: many-row GEMV / GEMM of prefill chunks. Lines 5392-5587 of flash_kernels.cuh before the R4 split.
// Holds: k_rows_gemv, k_rows_gemm; also k_qsa_comb (QSA partial combine, kept here by the include order).
// A piece of kernels.cuh, included there inside namespace flash after kernels/attention_qsa_dec.cuh; not a standalone header.
// Many-row GEMV for prefill chunks: y[t][n] = sum_k x[t][k] W[n][k] over m rows in one launch, grid (N / 16 tiles,
// ceil(m / 32) row groups), 4 warps split K; W8 (int8 g128, fp16 mma on exact int8 values, x widened bf16 -> fp16)
// or W16 (bf16 mma). The decode GEMVs cover <= 32 rows with N / 16 blocks; here the row groups fill the GPU.
__device__ __forceinline__ uint32_t bf2_to_h2(uint32_t v) {
    const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v));
    const __half2 h = __floats2half2_rn(f.x, f.y);
    return *reinterpret_cast<const uint32_t*>(&h);
}
__device__ __forceinline__ void mma_bf(float c[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
template <bool W8M, int NT = 4, int NW = 4>
__global__ void __launch_bounds__(NW * 32) k_rows_gemv(const uint4* __restrict__ wq, const bf16* __restrict__ ws, int K,
                                                   const bf16* __restrict__ x, int ldx, float* __restrict__ y, int ldy, int m) { QE_IDLE_PROBE_SITE;
    const int r = blockIdx.x, t0 = blockIdx.y * 8 * NT, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, t4 = lane & 3;
    const int nks = K >> 4;  // k-steps
    const int kb = warp * nks / NW, ke = (warp + 1) * nks / NW;
    const uint32_t* xr[NT];
#pragma unroll
    for (int j = 0; j < NT; j++) {
        const int t = t0 + 8 * j + g;
        xr[j] = reinterpret_cast<const uint32_t*>(x + (size_t)(t < m ? t : t0) * ldx) + t4;
    }
    float acc[NT][4];
#pragma unroll
    for (int j = 0; j < NT; j++) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
    if constexpr (W8M) {
        // [N/16][K/32][32][16 B]: one load = two k-steps; scales per 128-k group (8 k-steps)
        const uint4* qp = wq + (size_t)r * (K >> 5) * 32 + lane;
        const bf16* sp = ws + (size_t)r * (K >> 7) * 16;
        for (int k2 = kb >> 1; k2 < (ke >> 1); k2 += 4) {  // one 128-k group per iteration (kb, ke multiples of 8)
            const int gi = k2 >> 2;
            float c[NT][4];
#pragma unroll
            for (int j = 0; j < NT; j++) c[j][0] = c[j][1] = c[j][2] = c[j][3] = 0.f;
#pragma unroll
            for (int i = 0; i < 4; i++) {
                const uint4 w = __ldg(qp + (size_t)(k2 + i) * 32);
                const uint32_t wv[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
                for (int h = 0; h < 2; h++) {
                    uint32_t a[4];
                    a_from_w8(wv[h * 2], wv[h * 2 + 1], a);
                    const int k0 = ((k2 + i) * 2 + h) * 8;  // in bf16 pairs
#pragma unroll
                    for (int j = 0; j < NT; j++) mma16(c[j], a, bf2_to_h2(__ldg(xr[j] + k0)), bf2_to_h2(__ldg(xr[j] + k0 + 4)));
                }
            }
            const float sg = __bfloat162float(sp[gi * 16 + g]), sg8 = __bfloat162float(sp[gi * 16 + g + 8]);
#pragma unroll
            for (int j = 0; j < NT; j++) { acc[j][0] += c[j][0] * sg; acc[j][1] += c[j][1] * sg; acc[j][2] += c[j][2] * sg8; acc[j][3] += c[j][3] * sg8; }
        }
    } else {
        const uint4* wp = wq + (size_t)r * nks * 32 + lane;
        for (int ks = kb; ks < ke; ks++) {
            const uint4 w = __ldg(wp + (size_t)ks * 32);
            const uint32_t a[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
            for (int j = 0; j < NT; j++) mma_bf(acc[j], a, __ldg(xr[j] + ks * 8), __ldg(xr[j] + ks * 8 + 4));
        }
    }
    __shared__ float red[NW][NT][4][32];
#pragma unroll
    for (int j = 0; j < NT; j++)
#pragma unroll
        for (int i = 0; i < 4; i++) red[warp][j][i][lane] = acc[j][i];
    __syncthreads();
    if (warp != 0) return;
#pragma unroll
    for (int j = 0; j < NT; j++) {
#pragma unroll
        for (int i = 0; i < 4; i++) {
            float v = 0.f;
#pragma unroll
            for (int w = 0; w < NW; w++) v += red[w][j][i][lane];
            acc[j][i] = v;
        }
        const int n0 = t0 + 8 * j + 2 * t4, n1 = n0 + 1, row0 = r * 16;
        if (n0 < m) { y[(size_t)n0 * ldy + row0 + g] = acc[j][0]; y[(size_t)n0 * ldy + row0 + g + 8] = acc[j][2]; }
        if (n1 < m) { y[(size_t)n1 * ldy + row0 + g] = acc[j][1]; y[(size_t)n1 * ldy + row0 + g + 8] = acc[j][3]; }
    }
}
// Prefill GEMM for W8 / W16 matrices: block = 4 warps x one 16-row weight tile each (64 outputs), 32 rows; the x rows are
// staged per 128-k chunk in shared memory (cp.async, 2 stages) and shared by the 4 warps; bf16 mma (int8 weights widened
// exactly to bf16). grid (N / 64, ceil(m / 32)). N must be a multiple of 64, K of 128, ldx of 8.
constexpr int RG_XS = 128 + 8;  // smem row (bf16)
__device__ __forceinline__ uint32_t s8x2_bf16(uint32_t v) {  // two int8 (bytes 0, 1 of v) -> bf16x2 (exact)
    const int a = (int)(signed char)(v & 0xFF), b = (int)(signed char)((v >> 8) & 0xFF);
    const __nv_bfloat162 h = __floats2bfloat162_rn((float)a, (float)b);
    return *reinterpret_cast<const uint32_t*>(&h);
}
template <bool W8M, int RM = 32>  // RM rows per block (32 / 64)
__global__ void __launch_bounds__(128) k_rows_gemm(const uint4* __restrict__ wq, const bf16* __restrict__ ws, int K, int N,
                                                   const bf16* __restrict__ x, int ldx, float* __restrict__ y, int ldy, int m) { QE_IDLE_PROBE_SITE;
    __shared__ __align__(16) bf16 xs[2][RM][RG_XS];
    constexpr int NTT = RM / 8;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3;
    const int Tr = blockIdx.x * 4 + warp, t0 = blockIdx.y * RM;
    const bool live = Tr * 16 < N;  // N % 64 != 0: the last block's extra warps only help staging
    const int T = live ? Tr : 0;
    const int nchunk = K / 128;
    auto stage = [&](int ck, int buf) {
        for (int i = threadIdx.x; i < RM * 16; i += 128) {  // RM rows x 16 chunks of 16 bytes
            const int r = i >> 4, c = i & 15, t = t0 + r;
            const bool ok = t < m;
            const unsigned sa = (unsigned)__cvta_generic_to_shared(&xs[buf][r][c * 8]);
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(sa),
                         "l"(x + (size_t)(ok ? t : t0) * ldx + ck * 128 + c * 8), "r"(ok ? 16 : 0));
        }
        asm volatile("cp.async.commit_group;");
    };
    float acc[NTT][4];
#pragma unroll
    for (int j = 0; j < NTT; j++) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
    stage(0, 0);
    for (int ck = 0; ck < nchunk; ck++) {
        const int buf = ck & 1;
        // this warp's weights of the chunk (issued before the wait: their latency overlaps it)
        uint4 w[W8M ? 4 : 8];
        if constexpr (W8M) {
#pragma unroll
            for (int i = 0; i < 4; i++) w[i] = __ldg(wq + ((size_t)T * (K >> 5) + ck * 4 + i) * 32 + lane);
        } else {
#pragma unroll
            for (int i = 0; i < 8; i++) w[i] = __ldg(wq + ((size_t)T * (K >> 4) + ck * 8 + i) * 32 + lane);
        }
        if (ck + 1 < nchunk) { stage(ck + 1, buf ^ 1); asm volatile("cp.async.wait_group 1;"); }
        else asm volatile("cp.async.wait_group 0;");
        __syncthreads();
        float c[NTT][4];
#pragma unroll
        for (int j = 0; j < NTT; j++) c[j][0] = c[j][1] = c[j][2] = c[j][3] = 0.f;
#pragma unroll
        for (int kp = 0; kp < 4; kp++) {  // pairs of k-steps (32 k)
            uint32_t b[NTT][4];
#pragma unroll
            for (int j = 0; j < NTT; j++) ta_ldsm4(b[j], &xs[buf][j * 8 + (lane & 7)][kp * 32 + (lane >> 3) * 8]);
#pragma unroll
            for (int h = 0; h < 2; h++) {
                uint32_t a[4];
                if constexpr (W8M) {
                    const uint4 wv = w[kp];
                    const uint32_t lo = h ? wv.z : wv.x, hi = h ? wv.w : wv.y;
                    a[0] = s8x2_bf16(lo); a[1] = s8x2_bf16(lo >> 16); a[2] = s8x2_bf16(hi); a[3] = s8x2_bf16(hi >> 16);
                } else {
                    const uint4 wv = w[kp * 2 + h];
                    a[0] = wv.x; a[1] = wv.y; a[2] = wv.z; a[3] = wv.w;
                }
#pragma unroll
                for (int j = 0; j < NTT; j++) mma_bf(c[j], a, b[j][2 * h], b[j][2 * h + 1]);
            }
        }
        if constexpr (W8M) {
            const float sg = __bfloat162float(ws[((size_t)T * nchunk + ck) * 16 + g]), sg8 = __bfloat162float(ws[((size_t)T * nchunk + ck) * 16 + g + 8]);
#pragma unroll
            for (int j = 0; j < NTT; j++) { acc[j][0] += c[j][0] * sg; acc[j][1] += c[j][1] * sg; acc[j][2] += c[j][2] * sg8; acc[j][3] += c[j][3] * sg8; }
        } else {
#pragma unroll
            for (int j = 0; j < NTT; j++) { acc[j][0] += c[j][0]; acc[j][1] += c[j][1]; acc[j][2] += c[j][2]; acc[j][3] += c[j][3]; }
        }
        __syncthreads();  // the buffer is restaged two chunks later
    }
    if (!live) return;
    const int row0 = T * 16;
#pragma unroll
    for (int j = 0; j < NTT; j++) {
        const int n0 = t0 + 8 * j + 2 * t4, n1 = n0 + 1;
        if (n0 < m) { y[(size_t)n0 * ldy + row0 + g] = acc[j][0]; y[(size_t)n0 * ldy + row0 + g + 8] = acc[j][2]; }
        if (n1 < m) { y[(size_t)n1 * ldy + row0 + g] = acc[j][1]; y[(size_t)n1 * ldy + row0 + g + 8] = acc[j][3]; }
    }
}
// combine the cards' partials of the local q heads, * sigmoid(gate) -> XH input of o_proj. grid (local heads, m)
__global__ void k_qsa_comb(const float* __restrict__ all, int ngpu, int m, const float* __restrict__ proj, int ld,
                           bf16* __restrict__ out, int ldo, Plan p, bool rot = false) { QE_IDLE_PROBE_SITE;
    __shared__ float xs[HD];
    const int hl = blockIdx.x, t = blockIdx.y, d = threadIdx.x, h = p.q0 + hl;
    // all: per row t the gathered [ngpu][24][HD + 2] (one all-gather per row)
    const size_t per = (size_t)NQ * (HD + 2);
    float M = -INFINITY;
    for (int g = 0; g < ngpu; g++) M = fmaxf(M, all[((size_t)t * ngpu + g) * per + (size_t)h * (HD + 2) + HD]);
    float a = 0.f, L = 0.f;
    for (int g = 0; g < ngpu; g++) {
        const float* o = all + ((size_t)t * ngpu + g) * per + (size_t)h * (HD + 2);
        if (o[HD] == -INFINITY) continue;
        const float c = __expf(o[HD] - M);
        a += c * o[d];
        L += c * o[HD + 1];
    }
    float v = a / L;
    if (rot) v = kv4_fwht(v, d, xs) * kv4_sign(d);  // (as k_qsa_comb2)
    const float gate = proj[(size_t)t * ld + NQ * HD + hl * HD + d];
    out[(size_t)t * ldo + hl * HD + d] = __float2bfloat16(v * sigm(gate));
}

