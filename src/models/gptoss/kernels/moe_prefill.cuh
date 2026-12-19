// gpt-oss kernels: fused MXFP4 GEMM (prefill, GPTOSS_PF_MOE=fused): first and second forms, activation, sums. Lines 2918-3085 of src/gptoss/gptoss_kernels.cuh before the split.
// Holds: mx_frag, k_mx_gemm, k_mx_gemm2, k_act_all, k_sum4.
// A piece of kernels.cuh, included there inside namespace gptoss after kv_fp8.cuh; not a standalone header.
// ---------------------------------------------------------------- fused MXFP4 GEMM (prefill, switch GPTOSS_PF_MOE=fused)
// out[o + i][row] = X[o + i] . W_e[row] for every unit (expert e, first sorted row o, cnt <= 32 rows): the weights
// are built as bf16 MMA fragments straight from the MXFP4 bytes (code x block scale is exact in bf16), fp32
// accumulation. Block = 128 weight rows (a warp owns 16) x one unit; a warp's 4 accumulator tiles are the unit's
// 4 x 8 token rows. First step towards the k_mx_gemm of the design (no shared-memory staging of X yet).
__device__ __forceinline__ uint32_t mx_frag(uint32_t byte, float sc) {   // two codes of one byte -> bf16 pair
    const float2 v = fp4pair((byte & 15u) | ((byte >> 4) << 16));
    const bf162 r = __floats2bfloat162_rn(v.x * sc, v.y * sc);
    return *(const uint32_t*)&r;
}
__global__ void __launch_bounds__(256) k_mx_gemm(const uint8_t* cod, int NRW, int KB, const bf16* X,
                                                 int ldx, const int* units, float* out, int ldo) {
    const int u = blockIdx.y;
    const int e = units[3 * u], o = units[3 * u + 1], cnt = units[3 * u + 2];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int row0 = blockIdx.x * 128 + warp * 16;
    if (row0 >= NRW) return;
    const size_t rA = (size_t)e * NRW + row0 + g, rB = rA + 8;
    const uint8_t *cA = cod + rA * mx_rs(KB), *cB = cod + rB * mx_rs(KB);
    float c[4][4];
#pragma unroll
    for (int i = 0; i < 4; i++)
#pragma unroll
        for (int j = 0; j < 4; j++) c[i][j] = 0.f;
    const bf16* xr[4];
#pragma unroll
    for (int i = 0; i < 4; i++) xr[i] = X + (size_t)(o + min(i * 8 + g, cnt - 1)) * ldx + 2 * t;   // clamped: masked below
    for (int b = 0; b < KB; b++) {
        const uint4 wa = *(const uint4*)(cA + b * 16), wb = *(const uint4*)(cB + b * 16);
        const float sa = mx_scale((uint8_t)mx_sbyte(cA, KB, b)), sb = mx_scale((uint8_t)mx_sbyte(cB, KB, b));
#pragma unroll
        for (int half = 0; half < 2; half++) {
            const uint32_t alo = half ? wa.z : wa.x, ahi = half ? wa.w : wa.y;
            const uint32_t blo = half ? wb.z : wb.x, bhi = half ? wb.w : wb.y;
            const uint32_t a0 = mx_frag((alo >> (8 * t)) & 255u, sa), a1 = mx_frag((blo >> (8 * t)) & 255u, sb);
            const uint32_t a2 = mx_frag((ahi >> (8 * t)) & 255u, sa), a3 = mx_frag((bhi >> (8 * t)) & 255u, sb);
            const int k0 = b * 32 + half * 16;
#pragma unroll
            for (int i = 0; i < 4; i++) {
                uint32_t b0 = *(const uint32_t*)(xr[i] + k0), b1 = *(const uint32_t*)(xr[i] + k0 + 8);
                if (i * 8 + g >= cnt) b0 = b1 = 0u;
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                             : "+f"(c[i][0]), "+f"(c[i][1]), "+f"(c[i][2]), "+f"(c[i][3])
                             : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            }
        }
    }
#pragma unroll
    for (int i = 0; i < 4; i++)
#pragma unroll
        for (int j = 0; j < 2; j++) {
            const int tok = i * 8 + 2 * t + j;
            if (tok < cnt) {
                float* po = out + (size_t)(o + tok) * ldo + row0 + g;
                po[0] = c[i][j];
                po[8] = c[i][2 + j];
            }
        }
}
// Second form (plan P3 pieces): the unit's activations are staged k-tiled in shared memory (32 rows x 480 columns,
// 30 KB, coalesced 16 B loads instead of 4 B global loads per MMA), the fragments come from a 256-entry byte ->
// bf16-pair table (unscaled codes), and the block scale multiplies the block's partial sums (exact: a power of two)
// instead of every weight.
__global__ void __launch_bounds__(256) k_mx_gemm2(const uint8_t* cod, int NRW, int KB, const bf16* X,
                                                  int ldx, const int* units, float* out, int ldo) {
    __shared__ uint32_t tab[256];
    __shared__ __align__(16) bf16 xs[32 * 480];
    {
        const float2 v = fp4pair((threadIdx.x & 15u) | ((threadIdx.x >> 4) << 16));
        const bf162 r = __floats2bfloat162_rn(v.x * 16384.f, v.y * 16384.f);
        tab[threadIdx.x] = *(const uint32_t*)&r;
    }
    const int u = blockIdx.y;
    const int e = units[3 * u], o = units[3 * u + 1], cnt = units[3 * u + 2];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int row0 = blockIdx.x * 128 + warp * 16;
    const bool live = row0 < NRW;
    const size_t rA = (size_t)e * NRW + (live ? row0 : 0) + g, rB = rA + 8;
    const uint8_t *cA = cod + rA * mx_rs(KB), *cB = cod + rB * mx_rs(KB);
    float c[4][4];
#pragma unroll
    for (int i = 0; i < 4; i++)
#pragma unroll
        for (int j = 0; j < 4; j++) c[i][j] = 0.f;
    for (int ks = 0; ks * 15 < KB; ks++) {
        __syncthreads();   // the table (first pass) / every warp is done with the previous tile
        for (int q = threadIdx.x; q < 32 * 60; q += 256) {
            const int tok = q / 60, col = q % 60;
            // (columns past the row's K stay zero: the last tile is short when KB % 15 != 0, e.g. the 4-card plan)
            ((uint4*)xs)[q] = tok < cnt && ks * 480 + col * 8 < KB * 32 ? *(const uint4*)(X + (size_t)(o + tok) * ldx + ks * 480 + col * 8)
                                                                        : make_uint4(0, 0, 0, 0);
        }
        __syncthreads();
        if (!live) continue;
        const int nb = min(15, KB - ks * 15);
        for (int b = 0; b < nb; b++) {
            const int bb = ks * 15 + b;
            const uint4 wa = *(const uint4*)(cA + bb * 16), wb = *(const uint4*)(cB + bb * 16);
            const float sa = __int_as_float((int)mx_sbyte(cA, KB, bb) << 23), sb = __int_as_float((int)mx_sbyte(cB, KB, bb) << 23);
            float p[4][4];
#pragma unroll
            for (int i = 0; i < 4; i++)
#pragma unroll
                for (int j = 0; j < 4; j++) p[i][j] = 0.f;
#pragma unroll
            for (int half = 0; half < 2; half++) {
                const uint32_t alo = half ? wa.z : wa.x, ahi = half ? wa.w : wa.y;
                const uint32_t blo = half ? wb.z : wb.x, bhi = half ? wb.w : wb.y;
                const uint32_t a0 = tab[(alo >> (8 * t)) & 255u], a1 = tab[(blo >> (8 * t)) & 255u];
                const uint32_t a2 = tab[(ahi >> (8 * t)) & 255u], a3 = tab[(bhi >> (8 * t)) & 255u];
                const int k0 = b * 32 + half * 16 + 2 * t;
#pragma unroll
                for (int i = 0; i < 4; i++) {
                    const bf16* xr = xs + (i * 8 + g) * 480 + k0;
                    const uint32_t b0 = *(const uint32_t*)xr, b1 = *(const uint32_t*)(xr + 8);
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                                 : "+f"(p[i][0]), "+f"(p[i][1]), "+f"(p[i][2]), "+f"(p[i][3])
                                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
                }
            }
#pragma unroll
            for (int i = 0; i < 4; i++) {
                c[i][0] += p[i][0] * sa;
                c[i][1] += p[i][1] * sa;
                c[i][2] += p[i][2] * sb;
                c[i][3] += p[i][3] * sb;
            }
        }
    }
    if (!live) return;
#pragma unroll
    for (int i = 0; i < 4; i++)
#pragma unroll
        for (int j = 0; j < 2; j++) {
            const int tok = i * 8 + 2 * t + j;
            if (tok < cnt) {
                float* po = out + (size_t)(o + tok) * ldo + row0 + g;
                po[0] = c[i][j];
                po[8] = c[i][2 + j];
            }
        }
}
// k_act_rows over all sorted rows of a chunk: row r belongs to expert ex[r]
__global__ void k_act_all(const float* GU, const bf16* bias, const int* ex, const float* w, int n, int NR, bf16* A) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int half = NR / 2;
    if (i >= (size_t)n * half) return;
    const size_t r = i / half;
    const int j = (int)(i % half);
    const float* g = GU + r * NR;
    const bf16* b = bias + (size_t)ex[r] * NR;
    A[i] = __float2bfloat16_rn(swiglu(g[2 * j] + bf2f(b[2 * j]), g[2 * j + 1] + bf2f(b[2 * j + 1])) * w[r]);
}
// part[t] = sum_k O[inv[t][k]] (+ on rank 0 sum_k w[t][k] * bias[ids[t][k]]), k order as in the decode step
__global__ void k_sum4(const float* O, const int* inv, const int* ids, const float* rw, const bf16* bias, int T, float* part) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)T * 2880) return;
    const size_t t = i / 2880;
    const int c = (int)(i % 2880);
    float v = 0.f;
#pragma unroll
    for (int k = 0; k < 4; k++) v += O[(size_t)inv[t * 4 + k] * 2880 + c];
    if (bias)
#pragma unroll
        for (int k = 0; k < 4; k++) v += rw[t * 4 + k] * bf2f(bias[(size_t)ids[t * 4 + k] * 2880 + c]);
    part[i] = v;
}

