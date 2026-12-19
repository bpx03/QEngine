// GLM kernels: prefill: merge + the next block's mixes in one pass. Lines 3558-3667 of src/glm/glm_kernels.cu before the split.
// Holds: bfly_step, k_merge_mix_pf, merge_mix_pf, merge_mix_pf_parts.
// A piece of kernels.cu, included there inside namespace glm after head.cuh; not a standalone header.
// ---------------------------------------------------------------- prefill: merge + the next block's mixes in one pass
// R_i <- post_i a + sum_j comb[j][i] R_j, then the parts of mix[t][j] = fn[j] . R_new[t] (24 dots over the 4 x 4096 new
// streams, fp32) and of the sum of squares of a block of MMC columns, as partials mixp[t][H / MMC][25] (k_mhc_pre sums
// them in a fixed order): the separate fp32 SGEMM pass over R goes away. a == nullptr: no merge (after the embedding).
// Grid (H / MMC column blocks, row blocks); the block's slice of fn stays in shared memory (48 KB); a warp takes two
// rows at a time, a lane 4 columns of each stream (512-byte row segments per warp load); the 2 x 25 per-lane dot
// partials are reduced over the warp with a butterfly reduce-scatter (62 shuffles).
constexpr int MMC = 128, MMNB = H / MMC, MMRPC = 256;
template <int HALF, int M>
__device__ __forceinline__ void bfly_step(float (&v)[64], int ln) {
    const bool up = ln & M;
#pragma unroll
    for (int i = 0; i < HALF; i++) {
        const float send = up ? v[i] : v[HALF + i];
        const float keep = up ? v[HALF + i] : v[i];
        v[i] = keep + __shfl_xor_sync(0xffffffffu, send, M);
    }
}
__global__ void __launch_bounds__(256, 1) k_merge_mix_pf(float* R, const float* __restrict__ post,
                                                         const float* __restrict__ comb, const float* a,
                                                         const float* __restrict__ fn, float* mixp, int T) {
    extern __shared__ __align__(16) float fsm[];  // [j * 4 + s][MMC]
    const int cb = blockIdx.x, c0 = cb * MMC, tid = threadIdx.x, w = tid >> 5, ln = tid & 31;
    for (int i = tid; i < NMIX * 4 * MMC / 4; i += 256) {
        const int js = i / (MMC / 4), c4 = i % (MMC / 4), j = js >> 2, s_ = js & 3;
        reinterpret_cast<float4*>(fsm)[i] = *reinterpret_cast<const float4*>(fn + (size_t)j * RW + s_ * H + c0 + 4 * c4);
    }
    __syncthreads();
    const int rbeg = blockIdx.y * MMRPC, rend = min(T, rbeg + MMRPC);
    for (int r = rbeg + 2 * w; r < rend; r += 16) {
        float v[64];
        float4 y[2][4];
#pragma unroll
        for (int h = 0; h < 2; h++) {
            const int t = r + h;
            float q = 0.f;
            if (t < rend) {
                float* rr = R + (size_t)t * RW + c0 + 4 * ln;
                float4 x[4];
#pragma unroll
                for (int k = 0; k < 4; k++) x[k] = *reinterpret_cast<const float4*>(rr + k * H);
                if (a) {
                    const float4 av = *reinterpret_cast<const float4*>(a + (size_t)t * H + c0 + 4 * ln);
                    const float* p = post + t * 4;
                    const float* c = comb + t * 16;
#pragma unroll
                    for (int k = 0; k < 4; k++) {
                        const float pk = __ldg(p + k), ck0 = __ldg(c + k), ck1 = __ldg(c + 4 + k), ck2 = __ldg(c + 8 + k),
                                    ck3 = __ldg(c + 12 + k);
                        y[h][k].x = pk * av.x + ck0 * x[0].x + ck1 * x[1].x + ck2 * x[2].x + ck3 * x[3].x;
                        y[h][k].y = pk * av.y + ck0 * x[0].y + ck1 * x[1].y + ck2 * x[2].y + ck3 * x[3].y;
                        y[h][k].z = pk * av.z + ck0 * x[0].z + ck1 * x[1].z + ck2 * x[2].z + ck3 * x[3].z;
                        y[h][k].w = pk * av.w + ck0 * x[0].w + ck1 * x[1].w + ck2 * x[2].w + ck3 * x[3].w;
                    }
#pragma unroll
                    for (int k = 0; k < 4; k++) *reinterpret_cast<float4*>(rr + k * H) = y[h][k];
                } else {
#pragma unroll
                    for (int k = 0; k < 4; k++) y[h][k] = x[k];
                }
#pragma unroll
                for (int k = 0; k < 4; k++) q += y[h][k].x * y[h][k].x + y[h][k].y * y[h][k].y + y[h][k].z * y[h][k].z + y[h][k].w * y[h][k].w;
            } else {
#pragma unroll
                for (int k = 0; k < 4; k++) y[h][k] = make_float4(0.f, 0.f, 0.f, 0.f);
            }
            v[h * 32 + NMIX] = q;
#pragma unroll
            for (int j = NMIX + 1; j < 32; j++) v[h * 32 + j] = 0.f;
        }
#pragma unroll
        for (int j = 0; j < NMIX; j++) {
            float d0 = 0.f, d1 = 0.f;
#pragma unroll
            for (int k = 0; k < 4; k++) {
                const float4 f = reinterpret_cast<const float4*>(fsm + (j * 4 + k) * MMC)[ln];
                d0 += f.x * y[0][k].x + f.y * y[0][k].y + f.z * y[0][k].z + f.w * y[0][k].w;
                d1 += f.x * y[1][k].x + f.y * y[1][k].y + f.z * y[1][k].z + f.w * y[1][k].w;
            }
            v[j] = d0;
            v[32 + j] = d1;
        }
        // butterfly reduce-scatter of v[64] over the 32 lanes: after the steps lane ln holds the warp sums of
        // indices idx and idx + 1, idx = 32 b4 + 16 b3 + 8 b2 + 4 b1 + 2 b0 (b = bits of ln, b4 = bit 4)
        bfly_step<32, 16>(v, ln);
        bfly_step<16, 8>(v, ln);
        bfly_step<8, 4>(v, ln);
        bfly_step<4, 2>(v, ln);
        bfly_step<2, 1>(v, ln);
        const int idx = ((ln >> 4) & 1) * 32 + ((ln >> 3) & 1) * 16 + ((ln >> 2) & 1) * 8 + ((ln >> 1) & 1) * 4 + (ln & 1) * 2;
#pragma unroll
        for (int e = 0; e < 2; e++) {
            const int id = idx + e, h = id >> 5, j = id & 31, t = r + h;
            if (j <= NMIX && t < rend) mixp[((size_t)t * MMNB + cb) * (NMIX + 1) + j] = v[e];
        }
    }
}
void merge_mix_pf(float* R, const float* post, const float* comb, const float* a, const float* fn, float* mixp, int T,
                  cudaStream_t st) {
    static int done[8] = {};
    int dev = 0;
    cudaGetDevice(&dev);
    if (!done[dev & 7]) {
        cudaFuncSetAttribute(k_merge_mix_pf, cudaFuncAttributeMaxDynamicSharedMemorySize, NMIX * 4 * MMC * 4);
        done[dev & 7] = 1;
    }
    k_merge_mix_pf<<<dim3(MMNB, (T + MMRPC - 1) / MMRPC), 256, NMIX * 4 * MMC * 4, st>>>(R, post, comb, a, fn, mixp, T);
}
int merge_mix_pf_parts() { return MMNB; }

