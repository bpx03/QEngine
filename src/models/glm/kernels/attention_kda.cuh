// GLM kernels: KDA. Lines 475-886 of src/glm/glm_kernels.cu before the split.
// Holds: k_kda_prep, k_kda_prep_f, kda_prep_f, k_kgates, kda_gates, k_kda_out_f, kda_out_f, k_transpose, transpose, k_kda_hist, k_conv_rows and more (each top-level name is in the piece).
// A piece of kernels.cu, included there inside namespace glm after hc_boundary.cuh; not a standalone header.
// ---------------------------------------------------------------- KDA

// grid (T, nh), 128 threads (channel d). proj rows [q nh*128][k nh*128][v nh*128][fa 128][ga 128][b nh], ld = ldp
__global__ void k_kda_prep(const float* proj, int ldp, int nh, const float* convw, const float* hist, const float* gf,
                           const float* A, const float* dt, float* q, float* k, float* v, float* g, float* beta, int r0,
                           const float* prev, float* rows_out) {
    __shared__ float sh[32];
    const int t = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    const int C = 3 * nh * KD;
    float o[3];
#pragma unroll
    for (int s = 0; s < 3; s++) {
        const int c = s * nh * KD + h * KD + d;
        float acc = 0.f;
#pragma unroll
        for (int j = 0; j < CONV; j++) {
            const int tt = t + j - (CONV - 1);  // input index: xx[t + j] = hist (tt < 0) or proj row tt
            const int ta = r0 + tt;             // verify group r0..: earlier rows of the step from prev (conv_rows)
            const float x = tt >= 0 ? proj[(size_t)tt * ldp + c]
                                    : (ta < 0 ? hist[(size_t)(CONV - 1 + ta) * C + c] : prev[(size_t)ta * C + c]);
            acc += convw[c * CONV + j] * x;
        }
        o[s] = silu(acc);
        if (rows_out) rows_out[(size_t)t * C + c] = proj[(size_t)t * ldp + c];  // verify rows: conv inputs for the commit
    }
    const float qq = block_sum(o[0] * o[0], sh);
    const float kk = block_sum(o[1] * o[1], sh);
    const size_t i = ((size_t)t * nh + h) * KD + d;
    q[i] = o[0] / sqrtf(qq + 1e-6f) * rsqrtf((float)KD);
    k[i] = o[1] / sqrtf(kk + 1e-6f);
    v[i] = o[2];
    const float x = __expf(A[h]) * (gf[(size_t)t * nh * KD + h * KD + d] + dt[h * KD + d]);
    g[i] = __expf(GLB * sigm(x));  // the decay factor itself (k_kda_rec multiplies by it)
    if (d == 0) beta[t * nh + h] = sigm(proj[(size_t)t * ldp + 3 * nh * KD + 2 * KD + h]);
}
// decode verify rows: kda_prep with the f gate GEMV inline (gf = f_b f_a, f_b transposed [128][nh 128]) and the conv
// inputs of the rows written for the commit (replaces cuBLAS sgemm + k_conv_rows)
__global__ void k_kda_prep_f(const float* proj, int ldp, int nh, const float* convw, const float* hist, const float* fbT,
                             const float* A, const float* dt, float* q, float* k, float* v, float* g, float* beta, int r0,
                             const float* prev, float* rows_out) {
    __shared__ float sh[32], fa[KD];
    const int t = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    const int C = 3 * nh * KD, HK = nh * KD;
    fa[d] = proj[(size_t)t * ldp + 3 * HK + d];
    float o[3];
#pragma unroll
    for (int s = 0; s < 3; s++) {
        const int c = s * nh * KD + h * KD + d;
        float acc = 0.f;
#pragma unroll
        for (int j = 0; j < CONV; j++) {
            const int tt = t + j - (CONV - 1);
            const int ta = r0 + tt;
            const float x = tt >= 0 ? proj[(size_t)tt * ldp + c]
                                    : (ta < 0 ? hist[(size_t)(CONV - 1 + ta) * C + c] : prev[(size_t)ta * C + c]);
            acc += convw[c * CONV + j] * x;
        }
        o[s] = silu(acc);
        rows_out[(size_t)t * C + c] = proj[(size_t)t * ldp + c];
    }
    __syncthreads();
    float gfv = 0.f;
#pragma unroll 8
    for (int j = 0; j < KD; j++) gfv += fbT[(size_t)j * HK + h * KD + d] * fa[j];
    const float qq = block_sum(o[0] * o[0], sh);
    const float kk = block_sum(o[1] * o[1], sh);
    const size_t i = ((size_t)t * nh + h) * KD + d;
    q[i] = o[0] / sqrtf(qq + 1e-6f) * rsqrtf((float)KD);
    k[i] = o[1] / sqrtf(kk + 1e-6f);
    v[i] = o[2];
    const float x = __expf(A[h]) * (gfv + dt[h * KD + d]);
    g[i] = __expf(GLB * sigm(x));  // the decay factor itself (k_kda_rec multiplies by it)
    if (d == 0) beta[t * nh + h] = sigm(proj[(size_t)t * ldp + 3 * nh * KD + 2 * KD + h]);
}
void kda_prep_f(const float* proj, int ldp, int nh, const float* convw, const float* hist, const float* fbT, const float* A,
                const float* dt, float* q, float* k, float* v, float* g, float* beta, int T, cudaStream_t st, float* rows_out,
                int r0, const float* prev) {
    k_kda_prep_f<<<dim3(T, nh), KD, 0, st>>>(proj, ldp, nh, convw, hist, fbT, A, dt, q, k, v, g, beta, r0, prev, rows_out);
}
// decode rows (T <= 4): both KDA gate GEMVs (gf = f_b f_a, gate = g_b g_a; weights transposed [128][HK]) in one kernel:
// grid (HK / 32, 2), 8 k-slices of 16 x 32 columns, slices summed in a fixed order
__global__ void __launch_bounds__(256) k_kgates(const float* fbT, const float* gbT, const float* proj, int ldp, int HK,
                                                int T, float* gf, float* gate) {
    __shared__ float xa[4][KD], red[8][4][32];
    const int z = blockIdx.y, col = blockIdx.x * 32 + (threadIdx.x & 31), ks = threadIdx.x >> 5;
    const float* W = z ? gbT : fbT;
    for (int i = threadIdx.x; i < T * KD; i += 256) xa[i / KD][i % KD] = proj[(size_t)(i / KD) * ldp + 3 * HK + z * KD + i % KD];
    __syncthreads();
    float w[16];
#pragma unroll
    for (int j = 0; j < 16; j++) w[j] = W[(size_t)(ks * 16 + j) * HK + col];
    for (int t = 0; t < T; t++) {
        float a = 0.f;
#pragma unroll
        for (int j = 0; j < 16; j++) a += w[j] * xa[t][ks * 16 + j];
        red[ks][t][threadIdx.x & 31] = a;
    }
    __syncthreads();
    if (threadIdx.x < 32 * T) {
        const int t = threadIdx.x >> 5, c = threadIdx.x & 31;
        float a = 0.f;
        for (int k = 0; k < 8; k++) a += red[k][t][c];
        (z ? gate : gf)[(size_t)t * HK + blockIdx.x * 32 + c] = a;
    }
}
void kda_gates(const float* fbT, const float* gbT, const float* proj, int ldp, int HK, int T, float* gf, float* gate,
               cudaStream_t st) {
    k_kgates<<<dim3(HK / 32, 2), 256, 0, st>>>(fbT, gbT, proj, ldp, HK, T, gf, gate);
}
// output gate inline: gate = g_b g_a (g_b transposed)
__global__ void k_kda_out_f(const float* o, const float* proj, int ldp, const float* gbT, const float* w, bf16* out, int nh) {
    __shared__ float sh[32], ga[KD];
    const int t = blockIdx.x, h = blockIdx.y, d = threadIdx.x, HK = nh * KD;
    ga[d] = proj[(size_t)t * ldp + 3 * HK + KD + d];
    __syncthreads();
    float gv = 0.f;
#pragma unroll 8
    for (int j = 0; j < KD; j++) gv += gbT[(size_t)j * HK + h * KD + d] * ga[j];
    const size_t i = ((size_t)t * nh + h) * KD + d;
    const float x = o[i];
    const float ss = block_sum(x * x, sh);
    out[i] = __float2bfloat16(x * rsqrtf(ss / KD + EPS) * w[d] * sigm(gv));
}
void kda_out_f(const float* o, const float* proj, int ldp, const float* gbT, const float* w, bf16* out, int T, int nh,
               cudaStream_t st) {
    k_kda_out_f<<<dim3(T, nh), KD, 0, st>>>(o, proj, ldp, gbT, w, out, nh);
}
__global__ void k_transpose(const float* a, float* b, int n, int m) {  // b[m][n] = a[n][m]
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < (size_t)n * m) b[(i % m) * n + i / m] = a[i];
}
void transpose(const float* a, float* b, int n, int m, cudaStream_t st) {
    k_transpose<<<(unsigned)(((size_t)n * m + 255) / 256), 256, 0, st>>>(a, b, n, m);
}

// conv history <- last 3 inputs of [hist; proj rows]
__global__ void k_kda_hist(const float* proj, int ldp, int C, int T, float* hist) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float x[CONV - 1];
#pragma unroll
    for (int j = 0; j < CONV - 1; j++) {
        const int tt = T - (CONV - 1) + j;
        x[j] = tt < 0 ? hist[(size_t)(CONV - 1 + tt) * C + c] : proj[(size_t)tt * ldp + c];
    }
#pragma unroll
    for (int j = 0; j < CONV - 1; j++) hist[(size_t)j * C + c] = x[j];
}
// rows of the conv inputs -> dense [T][C] (decode verify: committed later)
__global__ void k_conv_rows(const float* proj, int ldp, int C, float* rows) {
    const int t = blockIdx.y;
    for (int c = blockIdx.x * blockDim.x + threadIdx.x; c < C; c += gridDim.x * blockDim.x)
        rows[(size_t)t * C + c] = proj[(size_t)t * ldp + c];
}
void kda_prep(const float* proj, int ldp, int nh, const float* convw, float* hist, const float* gf, const float* A,
              const float* dt, float* q, float* k, float* v, float* g, float* beta, int T, cudaStream_t st,
              float* conv_rows, int r0, const float* prev_rows) {
    k_kda_prep<<<dim3(T, nh), KD, 0, st>>>(proj, ldp, nh, convw, hist, gf, A, dt, q, k, v, g, beta, r0, prev_rows,
                                           conv_rows);
    const int C = 3 * nh * KD;
    if (conv_rows) return;
    k_kda_hist<<<(C + 255) / 256, 256, 0, st>>>(proj, ldp, C, T, hist);
}

// delta rule, blocks per (head, 32 value columns), TPC threads per value column (each holds KD / TPC of the 128 k rows
// of the state S[h][v][k] in registers); dots combined with shuffles. The value columns are independent, so splitting a
// head over KCS blocks keeps every column's arithmetic. More threads per column = shorter dependency chains and more
// warps per SM (the recurrence is latency-bound: 22 heads x 128 columns per card)
constexpr int KTILE = 16;
template <int TPC, int KCS>
__global__ void __launch_bounds__(TPC * KD / KCS) k_kda_rec(const float* q, const float* k, const float* v, const float* g,
                                                            const float* beta, float* S, float* o, int T, int nh, float* snap,
                                                            const int* pend) {
    constexpr int KPT = KD / TPC;
    __shared__ float sq[KTILE][KD], sk[KTILE][KD], se[KTILE][KD], sv[KTILE][KD], sb[KTILE];
    const int h = blockIdx.x, c = blockIdx.y * (KD / KCS) + threadIdx.x / TPC, hf = threadIdx.x % TPC, kb = hf * KPT;
    float s[KPT];
    float* Sp = S + ((size_t)h * KD + c) * KD + kb;
    // round 11: commit by pointer selection: the state after the last accepted row of the previous verify is still in
    // its snapshot (pend = accepted rows); each thread reads its own slice before it overwrites that slice's snapshots
    const int pa = pend ? *pend : 0;
    const float* Sr = pa > 0 ? snap + (size_t)(pa - 1) * nh * KD * KD + ((size_t)h * KD + c) * KD + kb : Sp;
#pragma unroll
    for (int i = 0; i < KPT; i += 4) {
        const float4 x = *reinterpret_cast<const float4*>(Sr + i);
        s[i] = x.x; s[i + 1] = x.y; s[i + 2] = x.z; s[i + 3] = x.w;
    }
    for (int t0 = 0; t0 < T; t0 += KTILE) {
        const int nt = min(KTILE, T - t0);
        __syncthreads();
        for (int i = threadIdx.x; i < nt * KD / 4; i += blockDim.x) {  // float4 loads; g holds exp(g) (kda_prep)
            const int j = i / (KD / 4), d = (i % (KD / 4)) * 4;
            const size_t b = ((size_t)(t0 + j) * nh + h) * KD + d;
            *reinterpret_cast<float4*>(&sq[j][d]) = *reinterpret_cast<const float4*>(q + b);
            *reinterpret_cast<float4*>(&sk[j][d]) = *reinterpret_cast<const float4*>(k + b);
            *reinterpret_cast<float4*>(&se[j][d]) = *reinterpret_cast<const float4*>(g + b);
            *reinterpret_cast<float4*>(&sv[j][d]) = *reinterpret_cast<const float4*>(v + b);
        }
        if (threadIdx.x < nt) sb[threadIdx.x] = beta[(t0 + threadIdx.x) * nh + h];
        __syncthreads();
        for (int j = 0; j < nt; j++) {
            float kv0 = 0.f, kv1 = 0.f;
#pragma unroll
            for (int i = 0; i < KPT; i += 2) {
                s[i] *= se[j][kb + i];
                s[i + 1] *= se[j][kb + i + 1];
                kv0 += s[i] * sk[j][kb + i];
                kv1 += s[i + 1] * sk[j][kb + i + 1];
            }
            float kv = kv0 + kv1;
#pragma unroll
            for (int m = 1; m < TPC; m <<= 1) kv += __shfl_xor_sync(0xffffffffu, kv, m);
            const float u = (sv[j][c] - kv) * sb[j];
            float o0 = 0.f, o1 = 0.f;
#pragma unroll
            for (int i = 0; i < KPT; i += 2) {
                s[i] += sk[j][kb + i] * u;
                s[i + 1] += sk[j][kb + i + 1] * u;
                o0 += s[i] * sq[j][kb + i];
                o1 += s[i + 1] * sq[j][kb + i + 1];
            }
            float oo = o0 + o1;
#pragma unroll
            for (int m = 1; m < TPC; m <<= 1) oo += __shfl_xor_sync(0xffffffffu, oo, m);
            if (hf == 0) o[((size_t)(t0 + j) * nh + h) * KD + c] = oo;
            if (snap) {  // verify rows: state after every row, S itself untouched
                float* sp = snap + (((size_t)(t0 + j) * nh + h) * KD + c) * KD + kb;
#pragma unroll
                for (int i = 0; i < KPT; i += 4) *reinterpret_cast<float4*>(sp + i) = make_float4(s[i], s[i + 1], s[i + 2], s[i + 3]);
            }
        }
    }
    if (snap) return;
#pragma unroll
    for (int i = 0; i < KPT; i += 4) *reinterpret_cast<float4*>(Sp + i) = make_float4(s[i], s[i + 1], s[i + 2], s[i + 3]);
}
// round 24 ([glm-r24-kdapk]): the prefill form (2 threads per column, 32 columns per unit) with G units per block, so the
// 88 units of a card take ~88 / G SMs instead of ~one each: a dense GEMM CTA (256 x 222 registers, 72 KB) does not fit
// next to a unit, so the GEMMs that overlap the recurrence (krst stream) had almost no SMs. Per column the same
// arithmetic in the same order as k_kda_rec<2, 4> (bit-identical); prefill only (no snapshots / pend).
template <int G>
__global__ void __launch_bounds__(64 * G) k_kda_rec_pk(const float* q, const float* k, const float* v, const float* g,
                                                       const float* beta, float* S, float* o, int T, int nh) {
    constexpr int TPC = 2, KCS = 4, KPT = KD / TPC, UT = TPC * KD / KCS;  // 64 threads per unit
    extern __shared__ float pk_sm[];
    const int u = threadIdx.x / UT, lt = threadIdx.x % UT, unit = blockIdx.x * G + u;
    const bool live = unit < nh * KCS;
    const int h = live ? unit / KCS : 0, c = (unit % KCS) * (KD / KCS) + lt / TPC, hf = lt % TPC, kb = hf * KPT;
    float (*sq)[KD] = reinterpret_cast<float (*)[KD]>(pk_sm + (size_t)u * (4 * KTILE * KD + KTILE));
    float (*sk)[KD] = sq + KTILE;
    float (*se)[KD] = sk + KTILE;
    float (*sv)[KD] = se + KTILE;
    float* sb = &sv[KTILE][0];
    float s[KPT];
    float* Sp = S + ((size_t)h * KD + c) * KD + kb;
#pragma unroll
    for (int i = 0; i < KPT; i += 4) {
        float4 x = make_float4(0.f, 0.f, 0.f, 0.f);
        if (live) x = *reinterpret_cast<const float4*>(Sp + i);
        s[i] = x.x; s[i + 1] = x.y; s[i + 2] = x.z; s[i + 3] = x.w;
    }
    for (int t0 = 0; t0 < T; t0 += KTILE) {
        const int nt = min(KTILE, T - t0);
        __syncthreads();
        if (live) {
            for (int i = lt; i < nt * KD / 4; i += UT) {
                const int j = i / (KD / 4), d = (i % (KD / 4)) * 4;
                const size_t b = ((size_t)(t0 + j) * nh + h) * KD + d;
                *reinterpret_cast<float4*>(&sq[j][d]) = *reinterpret_cast<const float4*>(q + b);
                *reinterpret_cast<float4*>(&sk[j][d]) = *reinterpret_cast<const float4*>(k + b);
                *reinterpret_cast<float4*>(&se[j][d]) = *reinterpret_cast<const float4*>(g + b);
                *reinterpret_cast<float4*>(&sv[j][d]) = *reinterpret_cast<const float4*>(v + b);
            }
            if (lt < nt) sb[lt] = beta[(t0 + lt) * nh + h];
        }
        __syncthreads();
        if (!live) continue;
        for (int j = 0; j < nt; j++) {
            float kv0 = 0.f, kv1 = 0.f;
#pragma unroll
            for (int i = 0; i < KPT; i += 2) {
                s[i] *= se[j][kb + i];
                s[i + 1] *= se[j][kb + i + 1];
                kv0 += s[i] * sk[j][kb + i];
                kv1 += s[i + 1] * sk[j][kb + i + 1];
            }
            float kv = kv0 + kv1;
#pragma unroll
            for (int m = 1; m < TPC; m <<= 1) kv += __shfl_xor_sync(0xffffffffu, kv, m);
            const float uu = (sv[j][c] - kv) * sb[j];
            float o0 = 0.f, o1 = 0.f;
#pragma unroll
            for (int i = 0; i < KPT; i += 2) {
                s[i] += sk[j][kb + i] * uu;
                s[i + 1] += sk[j][kb + i + 1] * uu;
                o0 += s[i] * sq[j][kb + i];
                o1 += s[i + 1] * sq[j][kb + i + 1];
            }
            float oo = o0 + o1;
#pragma unroll
            for (int m = 1; m < TPC; m <<= 1) oo += __shfl_xor_sync(0xffffffffu, oo, m);
            if (hf == 0) o[((size_t)(t0 + j) * nh + h) * KD + c] = oo;
        }
    }
    if (!live) return;
#pragma unroll
    for (int i = 0; i < KPT; i += 4) *reinterpret_cast<float4*>(Sp + i) = make_float4(s[i], s[i + 1], s[i + 2], s[i + 3]);
}
template <int G>
static void kda_rec_pk(const float* q, const float* k, const float* v, const float* g, const float* beta, float* S, float* o,
                       int T, int nh, cudaStream_t st) {
    const size_t sm = (size_t)G * (4 * KTILE * KD + KTILE) * 4;
    k_kda_rec_pk<G><<<(nh * 4 + G - 1) / G, 64 * G, sm, st>>>(q, k, v, g, beta, S, o, T, nh);
}
// the dynamic shared-memory attributes of both packed forms on the current device (at load, every card)
void kda_rec_pk_init() {
    CUDA_CHECK(cudaFuncSetAttribute(k_kda_rec_pk<2>, cudaFuncAttributeMaxDynamicSharedMemorySize, 2 * (4 * KTILE * KD + KTILE) * 4));
    CUDA_CHECK(cudaFuncSetAttribute(k_kda_rec_pk<3>, cudaFuncAttributeMaxDynamicSharedMemorySize, 3 * (4 * KTILE * KD + KTILE) * 4));
}
void kda_rec(const float* q, const float* k, const float* v, const float* g, const float* beta, float* S, float* o,
             int T, int nh, cudaStream_t st, float* snap, const int* pend) {
    static const int cfg = [] { const char* e = getenv("GLM_KDA_CFG"); return e ? atoi(e) : 0; }();
    switch (cfg) {
#define KR(t, c) k_kda_rec<t, c><<<dim3(nh, c), t * KD / c, 0, st>>>(q, k, v, g, beta, S, o, T, nh, snap, pend); break
        case 1: KR(2, 1);
        case 2: KR(2, 4);
        case 3: KR(4, 4);
        case 4: KR(8, 4);
        case 5: KR(4, 2);
        case 6: KR(8, 8);
        case 7: KR(16, 8);
        case 8: KR(4, 8);
        case 9: KR(2, 8);
        default:  // prefill: 2 threads per column, 4 blocks per head (0.64 us per token, kbench); decode rows: 16 x 8 (11 us)
            if (T > MR && !snap && !pend) {
                static const int pk = [] {
                    const char* e = getenv("GLM_KDA_PK");
                    const int v = e ? atoi(e) : 2;
                    if (v < 1 || v > 3) fprintf(stderr, "[glm] GLM_KDA_PK=%s is not 1, 2 or 3: unpacked recurrence\n", e);  // review r24 L2
                    return v;
                }();  // r24: default G = 2 (GLM_KDA_PK=1: k_kda_rec<2,4>)
                if (pk == 2) { kda_rec_pk<2>(q, k, v, g, beta, S, o, T, nh, st); break; }
                if (pk == 3) { kda_rec_pk<3>(q, k, v, g, beta, S, o, T, nh, st); break; }
            }
            if (T > MR) { KR(2, 4); }
            else { KR(16, 8); }
#undef KR
    }
}

// verify commit of every KDA layer: S <- snap[a - 1]; conv history <- last 3 of [hist; rows[0..a)]
// grid (layers, 64), 256 threads; tables of per-layer pointers
__global__ void k_kda_commit(float* const* S, float* const* snap, float* const* hist, float* const* rows, int nst,
                             int C, const int* acc, bool ptr) {
    const int l = blockIdx.x, a = *acc;
    if (ptr) {  // round 11: S stays stale; the next verify reads snap[a - 1] (acc[1] = pending rows)
        if (l == 0 && blockIdx.y == 0 && threadIdx.x == 0) const_cast<int*>(acc)[1] = a;
    } else {
        const float4* src = reinterpret_cast<const float4*>(snap[l] + (size_t)(a - 1) * nst);
        float4* dst = reinterpret_cast<float4*>(S[l]);
        for (int i = blockIdx.y * blockDim.x + threadIdx.x; i < nst / 4; i += gridDim.y * blockDim.x) dst[i] = src[i];
    }
    // conv history: new[j] (j = 0..2) = combined[a + j], combined = [hist 0..2; rows 0..a-1]
    for (int c = blockIdx.y * blockDim.x + threadIdx.x; c < C; c += gridDim.y * blockDim.x) {
        // unrolled with compile-time indices (a runtime-indexed x[] was a stack frame)
        float x[CONV - 1 + MR];
#pragma unroll
        for (int j = 0; j < CONV - 1; j++) x[j] = hist[l][(size_t)j * C + c];
#pragma unroll
        for (int j = 0; j < MR; j++) x[CONV - 1 + j] = j < a ? rows[l][(size_t)j * C + c] : 0.f;
#pragma unroll
        for (int j = 0; j < CONV - 1; j++) {
            float v = x[j];
#pragma unroll
            for (int q = 1; q <= MR; q++)
                if (q == a) v = x[q + j];
            hist[l][(size_t)j * C + c] = v;
        }
    }
}
void kda_commit(float* const* S, float* const* snap, float* const* hist, float* const* rows, int nl, int nst, int C,
                const int* acc, cudaStream_t st, bool ptr) {
    k_kda_commit<<<dim3(nl, 64), 256, 0, st>>>(S, snap, hist, rows, nst, C, acc, ptr);
}
// round 11: materialize S from the pending snapshot (before a prefill / sequence switch); acc[1] = 0 afterwards
__global__ void k_kda_mat(float* const* S, float* const* snap, int nst, int* acc) {
    const int l = blockIdx.x, a = acc[1];
    if (a > 0) {
        const float4* src = reinterpret_cast<const float4*>(snap[l] + (size_t)(a - 1) * nst);
        float4* dst = reinterpret_cast<float4*>(S[l]);
        for (int i = blockIdx.y * blockDim.x + threadIdx.x; i < nst / 4; i += gridDim.y * blockDim.x) dst[i] = src[i];
    }
}
__global__ void k_kda_mat_fin(int* acc) { acc[1] = 0; }
void kda_materialize(float* const* S, float* const* snap, int nl, int nst, int* acc, cudaStream_t st) {
    k_kda_mat<<<dim3(nl, 64), 256, 0, st>>>(S, snap, nst, acc);
    k_kda_mat_fin<<<1, 1, 0, st>>>(acc);
}

// o -> rms(o) * w * sigmoid(gate) -> bf16 ; grid (T, nh), 128 threads
__global__ void k_kda_out(const float* o, const float* gate, const float* w, bf16* out, int nh) {
    __shared__ float sh[32];
    const int t = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    const size_t i = ((size_t)t * nh + h) * KD + d;
    const float x = o[i];
    const float ss = block_sum(x * x, sh);
    out[i] = __float2bfloat16(x * rsqrtf(ss / KD + EPS) * w[d] * sigm(gate[i]));
}
void kda_out(const float* o, const float* gate, const float* w, bf16* out, int T, int nh, cudaStream_t st) {
    k_kda_out<<<dim3(T, nh), KD, 0, st>>>(o, gate, w, out, nh);
}

