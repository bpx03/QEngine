// GLM kernels: MLA prep, pooled index keys, indexer scores. Lines 1062-1297 of src/glm/glm_kernels.cu before the split.
// Holds: k_mla_prep, mla_prep, k_pool, pool_keys, k_pool_dec, pool_keys_dec, k_idx_score, k_idx_dec, idx_dec_launch, sel2_init, idx_dec_init and more (each top-level name is in the piece).
// A piece of kernels.cu, included there inside namespace glm after attention_mla_prefill.cuh; not a standalone header.
// ---------------------------------------------------------------- MLA + DSA indexer

// per token: proj [qa 1536][kva 512][wk 128][wp 32][gate 128] -> qr bf16, cache rows (c, ki, gs), wi
template <class F>
__global__ void k_mla_prep(const float* proj, const float* qaln, const float* kvln, const float* ikw, const float* ikb,
                           bf16* qr, typename F::lat_t* kc, float* ki, float* gsc, float* wi, int n0, const int* dp, int ring) {
    __shared__ float sh[32];
    if (dp) n0 += *dp;
    const int t = blockIdx.x;
    const float* p = proj + (size_t)t * MLA_IN;
    float s = 0.f;
    for (int i = threadIdx.x; i < QLR; i += blockDim.x) s += p[i] * p[i];
    s = block_sum(s, sh);
    float iv = rsqrtf(s / QLR + EPS);
    for (int i = threadIdx.x; i < QLR; i += blockDim.x) qr[(size_t)t * QLR + i] = __float2bfloat16(p[i] * iv * qaln[i]);
    s = 0.f;
    for (int i = threadIdx.x; i < KVLR; i += blockDim.x) s += p[QLR + i] * p[QLR + i];
    s = block_sum(s, sh);
    iv = rsqrtf(s / KVLR + EPS);
    const size_t row = (size_t)(n0 + t);
    for (int i = threadIdx.x; i < KVLR; i += blockDim.x) F::put_lat(kc + row * c_kst, i, p[QLR + i] * iv * kvln[i]);
    const size_t rr = row % ring;  // index keys / gate scores: ring (they only feed the pooled keys)
    // LayerNorm of wk x (eps 1e-6, weight + bias)
    const float* kx = p + QLR + KVLR;
    float mu = 0.f;
    for (int i = threadIdx.x; i < ID; i += blockDim.x) mu += kx[i];
    mu = block_sum(mu, sh) / ID;
    float var = 0.f;
    for (int i = threadIdx.x; i < ID; i += blockDim.x) var += (kx[i] - mu) * (kx[i] - mu);
    var = block_sum(var, sh) / ID;
    const float ivs = rsqrtf(var + LN_EPS);
    for (int i = threadIdx.x; i < ID; i += blockDim.x) {
        ki[rr * ID + i] = (kx[i] - mu) * ivs * ikw[i] + ikb[i];
        gsc[rr * ID + i] = p[QLR + KVLR + ID + IH + i];
    }
    for (int i = threadIdx.x; i < IH; i += blockDim.x) wi[t * IH + i] = p[QLR + KVLR + ID + i] * rsqrtf((float)IH);
}
void mla_prep(const float* proj, const float* qaln, const float* kvln, const float* ikw, const float* ikb, bf16* qr,
              bf16* kc, float* ki, float* gsc, float* wi, int n0, int T, cudaStream_t st, const int* dp, int ring) {
    kv_launch([&](auto x) {
        using F = decltype(x);
        k_mla_prep<F><<<T, 256, 0, st>>>(proj, qaln, kvln, ikw, ikb, qr, (typename F::lat_t*)kc, ki, gsc, wi, n0, dp, ring);
    });
}

// pooled keys of pools [p0, p1): per channel softmax over the 4 positions of (gs + ape)
template <class F>
__global__ void k_pool(const float* ki, const float* gsc, const float* ape, typename F::key_t* pk, int p0, int ring) {
    const int p = p0 + blockIdx.x, c = threadIdx.x;
    float gv[POOL], mx = -FLT_MAX;
#pragma unroll
    for (int j = 0; j < POOL; j++) { gv[j] = gsc[(size_t)((p * POOL + j) % ring) * ID + c] + ape[j * ID + c]; mx = fmaxf(mx, gv[j]); }
    float s = 0.f, acc = 0.f;
#pragma unroll
    for (int j = 0; j < POOL; j++) { const float e = expf(gv[j] - mx); s += e; acc += e * ki[(size_t)((p * POOL + j) % ring) * ID + c]; }
    F::put_key(pk + (size_t)p * c_pst, c, acc / s);
}
void pool_keys(const float* ki, const float* gsc, const float* ape, float* pk, int p0, int p1, cudaStream_t st, int ring) {
    if (p1 > p0) kv_launch([&](auto x) {
        using F = decltype(x);
        k_pool<F><<<p1 - p0, ID, 0, st>>>(ki, gsc, ape, (typename F::key_t*)pk, p0, ring);
    });
}
// decode: the pool completed by the token at position *dp (if any)
template <class F>
__global__ void k_pool_dec(const float* ki, const float* gsc, const float* ape, typename F::key_t* pk, const int* dp, int ring) {
    const int pos = *dp + blockIdx.x;  // row blockIdx.x of the step
    if ((pos + 1) % POOL) return;
    const int p = (pos + 1) / POOL - 1, c = threadIdx.x;
    float gv[POOL], mx = -FLT_MAX;
#pragma unroll
    for (int j = 0; j < POOL; j++) { gv[j] = gsc[(size_t)((p * POOL + j) % ring) * ID + c] + ape[j * ID + c]; mx = fmaxf(mx, gv[j]); }
    float s = 0.f, acc = 0.f;
#pragma unroll
    for (int j = 0; j < POOL; j++) { const float e = expf(gv[j] - mx); s += e; acc += e * ki[(size_t)((p * POOL + j) % ring) * ID + c]; }
    F::put_key(pk + (size_t)p * c_pst, c, acc / s);
}
void pool_keys_dec(const float* ki, const float* gsc, const float* ape, float* pk, const int* dp, int T, cudaStream_t st,
                   int ring) {
    kv_launch([&](auto x) {
        using F = decltype(x);
        k_pool_dec<F><<<T, ID, 0, st>>>(ki, gsc, ape, (typename F::key_t*)pk, dp, ring);
    });
}

// indexer scores of query t over its visible pools: s[p] = sum_h w_h relu(qi_h . pk_p / sqrt(128)); grid (tiles, T)
// decode / prefill indexer scores: 4 consecutive threads per pool, each 8 of the 32 heads (the per-pool head loop was
// 4,096 serial FMAs per thread with ~vis threads in flight); the 4 partial sums are added in lane order
template <class F>
__global__ void k_idx_score(const float* qi, int ldq, const float* wi, const typename F::key_t* pk, float* sc, int ld, int n0,
                            const int* dp, int vlim = 0) {
    __shared__ float sq[IH][ID + 1];  // padded: the 4 head groups of a pool read different banks
    __shared__ float sw[IH];
    if (dp) n0 += *dp;
    const int t = blockIdx.y;
    const int vis = (n0 + t + 1) / POOL;
    if (dp && vis <= TOPB) return;  // decode: dense attention, no scores needed
    if (dp && vlim > 0 && (n0 + (int)gridDim.y) / POOL > vlim) return;  // round 26: deeper steps take k_idx_dec
    // round 26 (D4 a, GLM_IDX_GRID): a decode grid smaller than the configured context's tiles strides over the visible
    // pools only (same per-pool arithmetic; the select reads pools < vis only, so nothing is written past them)
    const bool strided = (int)gridDim.x * (blockDim.x / 4) < ld;
    bool loaded = false;
    for (int p0 = blockIdx.x * (blockDim.x / 4); p0 < ld; p0 += gridDim.x * (blockDim.x / 4)) {
        if (p0 >= vis) {
            if (strided) return;
            for (int i = threadIdx.x; i < blockDim.x / 4; i += blockDim.x)
                if (p0 + i < ld) sc[(size_t)t * ld + p0 + i] = -FLT_MAX;
            return;
        }
        if (!loaded) {
            for (int i = threadIdx.x; i < IH * ID; i += blockDim.x) sq[i / ID][i % ID] = qi[(size_t)t * ldq + i];
            if (threadIdx.x < IH) sw[threadIdx.x] = wi[t * IH + threadIdx.x];
            __syncthreads();
            loaded = true;
        }
        const int p = p0 + threadIdx.x / 4, g = threadIdx.x & 3;
        float s = 0.f;
        if (p < vis) {
            float kv[ID];
            const typename F::key_t* k4 = pk + (size_t)p * c_pst;
#pragma unroll
            for (int i = 0; i < ID / 4; i++) { const float4 x = F::key4(k4, i); kv[4 * i] = x.x; kv[4 * i + 1] = x.y; kv[4 * i + 2] = x.z; kv[4 * i + 3] = x.w; }
            for (int hh = g * (IH / 4); hh < (g + 1) * (IH / 4); hh++) {
                float d = 0.f;
#pragma unroll
                for (int i = 0; i < ID; i++) d += sq[hh][i] * kv[i];
                s += sw[hh] * fmaxf(d * rsqrtf((float)ID), 0.f);
            }
        }
        const float s1 = __shfl_down_sync(0xffffffffu, s, 1), s2 = __shfl_down_sync(0xffffffffu, s, 2),
                    s3 = __shfl_down_sync(0xffffffffu, s, 3);
        if (g == 0 && p < ld) sc[(size_t)t * ld + p] = p < vis ? ((s + s1) + s2) + s3 : -FLT_MAX;
    }
}
// round 26 (D4 depth form, exact): decode indexer scores of all RT rows of a step in one block, PP pools per thread.
// k_idx_score re-reads every pool's key per row and issues one shared load per FMA (load-bound at depth: 157 us per
// pass at 100K). Here a thread holds one head group (8 heads, as there) of PP pools for all RT rows: the key is read
// once for the rows, every shared float4 of the queries feeds PP FMAs. Per (row, pool, head) the FMA chain over the
// 128 dims runs in the same order, the 8 heads of a group are summed in the same order and the 4 groups as
// ((s0 + s1) + s2) + s3: the same bits as k_idx_score.
int g_idx_dec = -1;  // GLM_IDX_DEC (-1: not read yet; the kernel bench sets it)
constexpr int IXG = 8 * ID + 4;  // floats per (row, group) in shared memory (+4: the 4 groups start in other banks)
template <int RT, int PP, class F>
__global__ void __launch_bounds__(256) k_idx_dec(const float* qi, int ldq, const float* wi, const typename F::key_t* pk, float* sc,
                                                 int ld, const int* dp, int vlim) {
    extern __shared__ __align__(16) float ism[];
    float* sq = ism;                   // [RT][4][IXG]
    float* sw = ism + RT * 4 * IXG;    // [RT][IH]
    const int n0 = *dp;
    int vis[RT], vmax = 0;
#pragma unroll
    for (int t = 0; t < RT; t++) { vis[t] = (n0 + t + 1) / POOL; vmax = max(vmax, vis[t]); }
    if (vmax <= TOPB || vmax <= vlim) return;  // dense attention for every row / shallow: k_idx_score has the step
    if (blockIdx.x * 64 * PP >= vmax) return;  // review r26b-L5: no pools for this block: no query load either
    for (int i = threadIdx.x; i < RT * IH * ID; i += blockDim.x) {
        const int t = i / (IH * ID), r = i % (IH * ID), hh = r / ID, d = r % ID;
        sq[(t * 4 + hh / 8) * IXG + (hh % 8) * ID + d] = qi[(size_t)t * ldq + r];
    }
    for (int i = threadIdx.x; i < RT * IH; i += blockDim.x) sw[i] = wi[i];
    __syncthreads();
    const int g = threadIdx.x & 3, pl = threadIdx.x >> 2;  // head group, pool lane (64 per block)
    for (int pb = blockIdx.x * 64 * PP; pb < vmax; pb += gridDim.x * 64 * PP) {
        float d[PP][RT][8];
#pragma unroll
        for (int a = 0; a < PP; a++)
#pragma unroll
            for (int t = 0; t < RT; t++)
#pragma unroll
                for (int h = 0; h < 8; h++) d[a][t][h] = 0.f;
        const typename F::key_t* k4[PP];
#pragma unroll
        for (int a = 0; a < PP; a++) k4[a] = pk + (size_t)min(pb + a * 64 + pl, vmax - 1) * c_pst;
#pragma unroll 2
        for (int i4 = 0; i4 < ID / 4; i4++) {
            float4 kv[PP];
#pragma unroll
            for (int a = 0; a < PP; a++) kv[a] = F::key4(k4[a], i4);
#pragma unroll
            for (int t = 0; t < RT; t++)
#pragma unroll
                for (int h = 0; h < 8; h++) {
                    const float4 q = *reinterpret_cast<const float4*>(sq + (t * 4 + g) * IXG + h * ID + 4 * i4);
#pragma unroll
                    for (int a = 0; a < PP; a++) {
                        float x = d[a][t][h];
                        x += q.x * kv[a].x;
                        x += q.y * kv[a].y;
                        x += q.z * kv[a].z;
                        x += q.w * kv[a].w;
                        d[a][t][h] = x;
                    }
                }
        }
#pragma unroll
        for (int a = 0; a < PP; a++) {
            const int p = pb + a * 64 + pl;
#pragma unroll
            for (int t = 0; t < RT; t++) {
                float s = 0.f;
#pragma unroll
                for (int h = 0; h < 8; h++) s += sw[t * IH + g * 8 + h] * fmaxf(d[a][t][h] * rsqrtf((float)ID), 0.f);
                const float s1 = __shfl_down_sync(0xffffffffu, s, 1), s2 = __shfl_down_sync(0xffffffffu, s, 2),
                            s3 = __shfl_down_sync(0xffffffffu, s, 3);
                if (g == 0 && p < vis[t] && p < ld && vis[t] > TOPB) sc[(size_t)t * ld + p] = ((s + s1) + s2) + s3;
            }
        }
    }
}
template <int RT, int PP> static void idx_dec_launch(const float* qi, int ldq, const float* wi, const float* pk, float* sc,
                                                     int ld, const int* dp, int gx, int vlim, cudaStream_t st) {
    const size_t sm = ((size_t)RT * 4 * IXG + RT * IH) * 4;  // (attribute set per card by idx_dec_init at load)
    kv_launch([&](auto x) {
        using F = decltype(x);
        k_idx_dec<RT, PP, F><<<gx, 256, sm, st>>>(qi, ldq, wi, (const typename F::key_t*)pk, sc, ld, dp, vlim);
    });
}
void sel2_init();
void idx_dec_init() {  // the shared-memory attribute on the current card (called per card at load)
    if (g_idx_dec < 0) { const char* e = getenv("GLM_IDX_DEC"); g_idx_dec = e ? atoi(e) : 1; }  // review r26b L4: at load
    kv_launch([&](auto x) {
        using F = decltype(x);
        for (int r = 1; r <= 4; r++) {
            const int sm = (r * 4 * IXG + r * IH) * 4;
            if (r == 1) CUDA_CHECK(cudaFuncSetAttribute(k_idx_dec<1, 2, F>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm));
            if (r == 2) CUDA_CHECK(cudaFuncSetAttribute(k_idx_dec<2, 2, F>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm));
            if (r == 3) CUDA_CHECK(cudaFuncSetAttribute(k_idx_dec<3, 2, F>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm));
            if (r == 4) CUDA_CHECK(cudaFuncSetAttribute(k_idx_dec<4, 2, F>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm));
        }
    });
    sel2_init();
}
void idx_score(const float* qi, int ldq, const float* wi, const float* pk, float* sc, int ld, int n0, int T,
               cudaStream_t st, const int* dp) {
    // blocks per row; round 26 default 64 (ctx 163,840: -41 / -26 us per verify at 25 / 8K positions, exact), 0 = off
    static const int cap = [] { const char* e = getenv("GLM_IDX_GRID"); return e ? atoi(e) : 64; }();
    // round 26: decode steps take the row-shared form (GLM_IDX_DEC=0: k_idx_score per row); n0 is 0 there (dp holds it)
    if (g_idx_dec < 0) { const char* e = getenv("GLM_IDX_DEC"); g_idx_dec = e ? atoi(e) : 1; }
    // both kernels sit in the captured step and pick the step by its depth on the device: k_idx_score up to vlim
    // visible pools (fewer, lighter blocks win there), k_idx_dec beyond (GLM_IDX_VLIM pools, default 2,560 = 10K positions; kbench: 8K 27.6 vs 29.2 us, 12.5K 40.0 vs 37.1, 100K 275 vs 128)
    static const int vlim = [] { const char* e = getenv("GLM_IDX_VLIM"); return e ? atoi(e) : 2560; }();
    int vl = 0;
    if (dp && g_idx_dec && T >= 1 && T <= 4 && n0 == 0) {
        vl = std::max(0, vlim);
        const int gx = std::max(1, std::min(cap > 0 ? cap : 1 << 20, (ld + 127) / 128));
        if (T == 1) idx_dec_launch<1, 2>(qi, ldq, wi, pk, sc, ld, dp, gx, vl, st);
        else if (T == 2) idx_dec_launch<2, 2>(qi, ldq, wi, pk, sc, ld, dp, gx, vl, st);
        else if (T == 3) idx_dec_launch<3, 2>(qi, ldq, wi, pk, sc, ld, dp, gx, vl, st);
        else idx_dec_launch<4, 2>(qi, ldq, wi, pk, sc, ld, dp, gx, vl, st);
        if (vl == 0) return;
    }
    int gx = (ld + 63) / 64;
    if (dp && cap > 0) gx = std::min(gx, cap);
    kv_launch([&](auto x) {
        using F = decltype(x);
        k_idx_score<F><<<dim3(gx, T), 256, 0, st>>>(qi, ldq, wi, (const typename F::key_t*)pk, sc, ld, n0, dp, vl);
    });
}

