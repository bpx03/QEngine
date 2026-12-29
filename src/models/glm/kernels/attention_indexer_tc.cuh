// GLM kernels: indexer scores on tensor cores (prefill). Lines 2294-2380 of src/glm/glm_kernels.cu before the split.
// Holds: k_idx_tc, idx_score_tc.
// A piece of kernels.cu, included there inside namespace glm after attention_mla.cuh; not a standalone header.
// indexer scores on tensor cores (prefill): 8 queries x 32 heads (= 256 rows, a warp per query) against tiles of 64
// pooled keys, bf16 mma with fp32 accumulators, epilogue s[p] = sum_h w_h relu(acc / sqrt(128)) reduced in the warp.
// grid (pool tiles, ceil(T / 8)), 256 threads. Values for p >= vis of a query are not written (never read).
constexpr int IXQ = 8, IXP = 64, IXLD = ID + 8;
template <class F>
__global__ void __launch_bounds__(256) k_idx_tc(const float* qi, int ldq, const float* wi, const typename F::key_t* pk, float* sc,
                                               int ld, int n0, int T) {
    extern __shared__ __align__(16) unsigned char smem[];
    bf16* Qs = reinterpret_cast<bf16*>(smem);          // [IXQ * 32][IXLD]
    bf16* Ks = Qs + IXQ * IH * IXLD;                    // [IXP][IXLD]
    const int w = threadIdx.x >> 5, ln = threadIdx.x & 31, g = ln >> 2, q4 = ln & 3;
    const int tq0 = blockIdx.y * IXQ, p0 = blockIdx.x * IXP;
    const int tl = min(T - 1, tq0 + IXQ - 1);
    if (p0 >= (n0 + tl + 1) / POOL) return;
    for (int i = threadIdx.x; i < IXQ * IH * ID; i += 256) {
        const int r = i / ID, d = i % ID, t = tq0 + r / IH, h = r % IH;
        Qs[r * IXLD + d] = __float2bfloat16(t < T ? qi[(size_t)t * ldq + h * ID + d] : 0.f);
    }
    if constexpr (F::ID_ == KV_BF16) {
        for (int i = threadIdx.x; i < IXP * ID; i += 256) {
            const int r = i / ID, d = i % ID, p = p0 + r;
            Ks[r * IXLD + d] = __float2bfloat16(p < ld ? pk[(size_t)p * c_pst + d] : 0.f);
        }
    } else {
        for (int i = threadIdx.x; i < IXP * ID / 4; i += 256) {   // four values a thread
            const int r = i / (ID / 4), d4 = i % (ID / 4), p = p0 + r;
            const float4 v = p < ld ? F::key4(pk + (size_t)p * c_pst, d4) : make_float4(0.f, 0.f, 0.f, 0.f);
            *reinterpret_cast<uint2*>(Ks + r * IXLD + d4 * 4) =
                make_uint2(pack2(__float2bfloat16(v.x), __float2bfloat16(v.y)), pack2(__float2bfloat16(v.z), __float2bfloat16(v.w)));
        }
    }
    __syncthreads();
    const int t = tq0 + w;
    if (t >= T) return;
    const int vis = (n0 + t + 1) / POOL;
    if (p0 >= vis) return;
    float acc[2][8][4];
#pragma unroll
    for (int mt = 0; mt < 2; mt++)
#pragma unroll
        for (int j = 0; j < 8; j++)
#pragma unroll
            for (int c = 0; c < 4; c++) acc[mt][j][c] = 0.f;
#pragma unroll
    for (int kk = 0; kk < ID; kk += 16) {
        unsigned a[2][4];
#pragma unroll
        for (int mt = 0; mt < 2; mt++) {
            const bf16* qr = Qs + (w * IH + 16 * mt + g) * IXLD + kk + 2 * q4;
            a[mt][0] = *reinterpret_cast<const unsigned*>(qr);
            a[mt][1] = *reinterpret_cast<const unsigned*>(qr + 8 * IXLD);
            a[mt][2] = *reinterpret_cast<const unsigned*>(qr + 8);
            a[mt][3] = *reinterpret_cast<const unsigned*>(qr + 8 * IXLD + 8);
        }
#pragma unroll
        for (int j = 0; j < 8; j++) {
            const bf16* kr = Ks + (8 * j + g) * IXLD + kk + 2 * q4;
            unsigned b[2];
            b[0] = *reinterpret_cast<const unsigned*>(kr);
            b[1] = *reinterpret_cast<const unsigned*>(kr + 8);
            mma16816(acc[0][j], a[0], b);
            mma16816(acc[1][j], a[1], b);
        }
    }
    const float rs = rsqrtf((float)ID);
    const float* ww = wi + (size_t)t * IH;
    const float w0 = ww[g], w1 = ww[g + 8], w2 = ww[16 + g], w3 = ww[24 + g];
#pragma unroll
    for (int j = 0; j < 8; j++) {
        float s0 = w0 * fmaxf(acc[0][j][0] * rs, 0.f) + w1 * fmaxf(acc[0][j][2] * rs, 0.f) +
                   w2 * fmaxf(acc[1][j][0] * rs, 0.f) + w3 * fmaxf(acc[1][j][2] * rs, 0.f);
        float s1 = w0 * fmaxf(acc[0][j][1] * rs, 0.f) + w1 * fmaxf(acc[0][j][3] * rs, 0.f) +
                   w2 * fmaxf(acc[1][j][1] * rs, 0.f) + w3 * fmaxf(acc[1][j][3] * rs, 0.f);
#pragma unroll
        for (int o = 4; o < 32; o <<= 1) {
            s0 += __shfl_xor_sync(0xffffffffu, s0, o);
            s1 += __shfl_xor_sync(0xffffffffu, s1, o);
        }
        const int p = p0 + 8 * j + 2 * q4;
        if (g == 0) {
            if (p < vis) sc[(size_t)t * ld + p] = s0;
            if (p + 1 < vis) sc[(size_t)t * ld + p + 1] = s1;
        }
    }
}
void idx_score_tc(const float* qi, int ldq, const float* wi, const float* pk, float* sc, int ld, int n0, int T,
                  cudaStream_t st) {
    const size_t sm = (size_t)(IXQ * IH + IXP) * IXLD * 2;
    static bool init[KV_IDS][16] = {};   // per device
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    const int vmax = (n0 + T) / POOL;
    kv_launch([&](auto x) {
        using F = decltype(x);
        if (!init[F::ID_][dev]) { CUDA_CHECK(cudaFuncSetAttribute(k_idx_tc<F>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm)); init[F::ID_][dev] = true; }
        k_idx_tc<F><<<dim3((vmax + IXP - 1) / IXP, (T + IXQ - 1) / IXQ), 256, sm, st>>>(qi, ldq, wi, (const typename F::key_t*)pk, sc, ld, n0, T);
    });
    CUDA_CHECK(cudaGetLastError());
}

