// gpt-oss kernels: gate_up on tensor cores, rows as MMA columns (plan D7). Lines 1744-1944 of src/gptoss/gptoss_kernels.cuh before the split.
// Holds: k_gu_mma, k_gu_mma2, k_argmax.
// A piece of kernels.cuh, included there inside namespace gptoss after moe_union.cuh; not a standalone header.
// ---------------------------------------------------------------- gate_up on tensor cores, rows as MMA columns (plan D7)
// A warp owns 16 weight rows (8 gate / up pairs) of one expert and walks their 90 MXFP4 blocks; the fragments come
// from a 256-entry byte -> bf16-pair table (unscaled codes), the block scale multiplies the block's partial sums, the
// input rows are the 8 MMA columns: every input row that uses this expert rides on the same weight read, and a
// column's result does not depend on the other columns. x[c] = input of column c (stride ldx), `cols` <= 8 columns;
// act[c] (stride lda) = bf16(swiglu(gate, up) * rw[c]) for this card's NR / 2 units.
// The next line of every weight row is prefetched one line ahead: a warp alone keeps only 16 short streams in flight.
__global__ void __launch_bounds__(256) k_gu_mma(const uint8_t* cod, const bf16* bias, int NR, int e, const bf16* x, int ldx,
                                                int cols, const float* rw, bf16* act, int lda) {
    __shared__ uint32_t tab[256];
    {
        const float2 v = fp4pair((threadIdx.x & 15u) | ((threadIdx.x >> 4) << 16));
        const bf162 r = __floats2bfloat162_rn(v.x * 16384.f, v.y * 16384.f);
        tab[threadIdx.x] = *(const uint32_t*)&r;
    }
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int row0 = (blockIdx.x * 8 + warp) * 16;
    if (row0 >= NR) return;
    const uint8_t* rA = cod + ((size_t)e * NR + row0 + g) * 1488;
    const uint8_t* rB = rA + 8 * 1488;
    const uint32_t baseA = rA[1440 + 45], baseB = rB[1440 + 45];
    const uint32_t* xp = (const uint32_t*)(x + (size_t)min(g, cols - 1) * ldx) + t;
    const bool xon = g < cols;
    float c0 = 0.f, c1 = 0.f, c2 = 0.f, c3 = 0.f;
#pragma unroll 2
    for (int b = 0; b < 90; b++) {
        if ((b & 7) == 0 && t == 0) {   // one line (8 blocks) ahead, once per row
            asm volatile("prefetch.global.L1 [%0];" ::"l"(rA + b * 16 + 256));
            asm volatile("prefetch.global.L1 [%0];" ::"l"(rB + b * 16 + 256));
        }
        const uint4 wa = *(const uint4*)(rA + b * 16), wb = *(const uint4*)(rB + b * 16);
        const float sa = __int_as_float((int)(baseA + ((rA[1440 + (b >> 1)] >> ((b & 1) * 4)) & 15u)) << 23);
        const float sb = __int_as_float((int)(baseB + ((rB[1440 + (b >> 1)] >> ((b & 1) * 4)) & 15u)) << 23);
        float p0 = 0.f, p1 = 0.f, p2 = 0.f, p3 = 0.f;
#pragma unroll
        for (int half = 0; half < 2; half++) {
            const uint32_t alo = half ? wa.z : wa.x, ahi = half ? wa.w : wa.y;
            const uint32_t blo = half ? wb.z : wb.x, bhi = half ? wb.w : wb.y;
            const uint32_t a0 = tab[(alo >> (8 * t)) & 255u], a1 = tab[(blo >> (8 * t)) & 255u];
            const uint32_t a2 = tab[(ahi >> (8 * t)) & 255u], a3 = tab[(bhi >> (8 * t)) & 255u];
            const int k0 = b * 16 + half * 8;   // word index: 2 inputs per word
            uint32_t b0 = xp[k0], b1 = xp[k0 + 4];
            if (!xon) b0 = b1 = 0u;
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                         : "+f"(p0), "+f"(p1), "+f"(p2), "+f"(p3)
                         : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        }
        c0 += p0 * sa;
        c1 += p1 * sa;
        c2 += p2 * sb;
        c3 += p3 * sb;
    }
    // lane (g, t): weight rows row0 + g (c0, c1) and row0 + g + 8 (c2, c3), columns 2t and 2t + 1
    const float bA = bf2f(bias[(size_t)e * NR + row0 + g]), bB = bf2f(bias[(size_t)e * NR + row0 + g + 8]);
    c0 += bA;
    c1 += bA;
    c2 += bB;
    c3 += bB;
    // gate = even weight row (even g), up = the next row: the lane 4 further holds it
    const float u0 = __shfl_xor_sync(0xffffffffu, c0, 4), u1 = __shfl_xor_sync(0xffffffffu, c1, 4);
    const float u2 = __shfl_xor_sync(0xffffffffu, c2, 4), u3 = __shfl_xor_sync(0xffffffffu, c3, 4);
    if (g & 1) return;
    const int unitA = (row0 + g) / 2, unitB = unitA + 4;
    if (2 * t < cols) {
        act[(size_t)(2 * t) * lda + unitA] = __float2bfloat16_rn(swiglu(c0, u0) * rw[2 * t]);
        act[(size_t)(2 * t) * lda + unitB] = __float2bfloat16_rn(swiglu(c2, u2) * rw[2 * t]);
    }
    if (2 * t + 1 < cols) {
        act[(size_t)(2 * t + 1) * lda + unitA] = __float2bfloat16_rn(swiglu(c1, u1) * rw[2 * t + 1]);
        act[(size_t)(2 * t + 1) * lda + unitB] = __float2bfloat16_rn(swiglu(c3, u3) * rw[2 * t + 1]);
    }
}

// The same with the weights staged: a block owns 128 weight rows of one routed expert (blockIdx.y = k) and brings
// their codes into shared memory in three thirds of 30 blocks (61 KB; every thread issues its 15 loads back to back,
// so the whole third is in flight at once), then the 8 warps run the MMAs from shared memory. Needs 68.6 KB of
// dynamic shared memory (GU_MMA_SMEM): one block per SM, 60 blocks for the 4 experts of card A = one wave.
constexpr int GU_MMA_SMEM = 1024 + 128 * 48 + 128 * 480;
__global__ void __launch_bounds__(256) k_gu_mma2(const uint8_t* cod, const bf16* bias, int NR, const int* ids, const bf16* x,
                                                 int ldx, int cols, const float* rw, bf16* act, int lda) {
    extern __shared__ __align__(16) unsigned char sm[];
    uint32_t* tab = (uint32_t*)sm;
    uint8_t* tails = sm + 1024;              // [128 rows][48]: 45 nibble bytes, the base byte, pad
    uint4* codes = (uint4*)(sm + 1024 + 128 * 48);   // [128 rows][30 blocks]
    const int e = ids[blockIdx.y];
    const int rowb = blockIdx.x * 128;
    {
        const float2 v = fp4pair((threadIdx.x & 15u) | ((threadIdx.x >> 4) << 16));
        const bf162 r = __floats2bfloat162_rn(v.x * 16384.f, v.y * 16384.f);
        tab[threadIdx.x] = *(const uint32_t*)&r;
    }
    const uint8_t* rec0 = cod + ((size_t)e * NR + rowb) * 1488;
    for (int q = threadIdx.x; q < 128 * 3; q += 256) {
        const int r = q / 3, i = q % 3;
        ((uint4*)tails)[q] = rowb + r < NR ? *(const uint4*)(rec0 + (size_t)r * 1488 + 1440 + i * 16) : make_uint4(0, 0, 0, 0);
    }
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int lr = warp * 16 + g;            // row within the block (and lr + 8)
    const bool live = rowb + warp * 16 < NR;
    const uint32_t* xp = (const uint32_t*)(x + (size_t)min(g, cols - 1) * ldx) + t;
    const bool xon = g < cols;
    float c0 = 0.f, c1 = 0.f, c2 = 0.f, c3 = 0.f;
    for (int ph = 0; ph < 3; ph++) {
        __syncthreads();                     // table / tails staged, or the previous third is used up
        for (int q = threadIdx.x; q < 128 * 30; q += 256) {
            const int r = q / 30, i = q % 30;
            codes[q] = rowb + r < NR ? *(const uint4*)(rec0 + (size_t)r * 1488 + (ph * 30 + i) * 16) : make_uint4(0, 0, 0, 0);
        }
        __syncthreads();
        if (!live) continue;
        const uint8_t *tA = tails + lr * 48, *tB = tails + (lr + 8) * 48;
        const uint32_t baseA = tA[45], baseB = tB[45];
#pragma unroll 2
        for (int i = 0; i < 30; i++) {
            const int b = ph * 30 + i;
            const uint4 wa = codes[lr * 30 + i], wb = codes[(lr + 8) * 30 + i];
            const float sa = __int_as_float((int)(baseA + ((tA[b >> 1] >> ((b & 1) * 4)) & 15u)) << 23);
            const float sb = __int_as_float((int)(baseB + ((tB[b >> 1] >> ((b & 1) * 4)) & 15u)) << 23);
            float p0 = 0.f, p1 = 0.f, p2 = 0.f, p3 = 0.f;
#pragma unroll
            for (int half = 0; half < 2; half++) {
                const uint32_t alo = half ? wa.z : wa.x, ahi = half ? wa.w : wa.y;
                const uint32_t blo = half ? wb.z : wb.x, bhi = half ? wb.w : wb.y;
                const uint32_t a0 = tab[(alo >> (8 * t)) & 255u], a1 = tab[(blo >> (8 * t)) & 255u];
                const uint32_t a2 = tab[(ahi >> (8 * t)) & 255u], a3 = tab[(bhi >> (8 * t)) & 255u];
                const int k0 = b * 16 + half * 8;
                uint32_t b0 = xp[k0], b1 = xp[k0 + 4];
                if (!xon) b0 = b1 = 0u;
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                             : "+f"(p0), "+f"(p1), "+f"(p2), "+f"(p3)
                             : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            }
            c0 += p0 * sa;
            c1 += p1 * sa;
            c2 += p2 * sb;
            c3 += p3 * sb;
        }
    }
    if (!live) return;
    const int row0 = rowb + warp * 16;
    const float bA = bf2f(bias[(size_t)e * NR + row0 + g]), bB = bf2f(bias[(size_t)e * NR + row0 + g + 8]);
    c0 += bA;
    c1 += bA;
    c2 += bB;
    c3 += bB;
    const float u0 = __shfl_xor_sync(0xffffffffu, c0, 4), u1 = __shfl_xor_sync(0xffffffffu, c1, 4);
    const float u2 = __shfl_xor_sync(0xffffffffu, c2, 4), u3 = __shfl_xor_sync(0xffffffffu, c3, 4);
    if (g & 1) return;
    const int unitA = (row0 + g) / 2, unitB = unitA + 4;
    bf16* ak = act + (size_t)blockIdx.y * cols * lda;   // [k][column][units]
    const float* rk = rw + blockIdx.y * cols;
    if (2 * t < cols) {
        ak[(size_t)(2 * t) * lda + unitA] = __float2bfloat16_rn(swiglu(c0, u0) * rk[2 * t]);
        ak[(size_t)(2 * t) * lda + unitB] = __float2bfloat16_rn(swiglu(c2, u2) * rk[2 * t]);
    }
    if (2 * t + 1 < cols) {
        ak[(size_t)(2 * t + 1) * lda + unitA] = __float2bfloat16_rn(swiglu(c1, u1) * rk[2 * t + 1]);
        ak[(size_t)(2 * t + 1) * lda + unitB] = __float2bfloat16_rn(swiglu(c3, u3) * rk[2 * t + 1]);
    }
}

// argmax of n logits (ties: the lowest index; NaN never wins, all-NaN gives index 0); res = {value, index + v0 as int bits}
__global__ void __launch_bounds__(1024) k_argmax(const float* lg, int n, int v0, float* res) {
    __shared__ float bv[32];
    __shared__ int bi[32];
    lg += (size_t)blockIdx.x * n;   // row of the step
    res += 2 * blockIdx.x;
    float val = NEG_INF;
    int idx = threadIdx.x < n ? threadIdx.x : 0x7fffffff;
    for (int i = threadIdx.x; i < n; i += 1024) {
        const float x = lg[i];
        if (x > val) {
            val = x;
            idx = i;
        }
    }
    for (int o = 16; o; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, val, o);
        const int oi = __shfl_xor_sync(0xffffffffu, idx, o);
        if (ov > val || (ov == val && oi < idx)) {
            val = ov;
            idx = oi;
        }
    }
    if ((threadIdx.x & 31) == 0) {
        bv[threadIdx.x >> 5] = val;
        bi[threadIdx.x >> 5] = idx;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int k = 1; k < 32; k++)
            if (bv[k] > val || (bv[k] == val && bi[k] < idx)) {
                val = bv[k];
                idx = bi[k];
            }
        res[0] = val;
        res[1] = __int_as_float(idx + v0);
    }
}

