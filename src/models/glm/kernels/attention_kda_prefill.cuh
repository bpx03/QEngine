// GLM kernels: prefill KDA, chunked delta rule (round 10, P-5). Lines 3668-3844 of src/glm/glm_kernels.cu before the split.
// Holds: kda_chunk_floats, k_kda_c1, k_kda_c2, kda_chunk_rec.
// A piece of kernels.cu, included there inside namespace glm after hc_prefill.cuh; not a standalone header.
// ---------------------------------------------------------------- prefill KDA, chunked delta rule (round 10, P-5)
// Chunks of KC = 16 tokens per head (tools/glm/glm_model.py kda_chunk, WY form, fp32). With G_t the cumulative log decay
// inside the chunk:  (I + A) [W1 | W2] = [beta V | beta (K exp G)],  A_ts = beta_t sum_k k_tk k_sk exp(G_t - G_s)_k (s < t),
// M_ts = sum_k q_tk k_sk exp(G_t - G_s)_k (s <= t). Then, sequentially over chunks: U = W1 - W2 S, O = (Q exp G) S + M U,
// S = exp(G_C) S + (K exp(G_C - G))^T U.  Phase 1 (k_kda_c1) is chunk-parallel; phase 2 (k_kda_c2) runs the chunks of a
// head in order, the state split by value columns over KVB blocks (the columns are independent).
constexpr int KC = 16, KCF = KC * KD * 4 + KC * KC + KD;  // floats per (chunk, head): W1, W2, QG, KG, M, GC
constexpr int KVB = 4, KVC = KD / KVB;                    // phase 2: column blocks per head, columns per block
size_t kda_chunk_floats(int T, int nh) { return (size_t)((T + KC - 1) / KC) * nh * KCF; }
__global__ void __launch_bounds__(128) k_kda_c1(const float* q, const float* k, const float* v, const float* g,
                                                const float* beta, int T, int nh, float* out) {
    __shared__ float Gs[KC][KD], ks[KC][KD], qs[KC][KD], As[KC][KC + 1], Ms[KC][KC + 1], bs[KC];
    const int c = blockIdx.x, h = blockIdx.y, d = threadIdx.x, w = d >> 5, ln = d & 31;
    const int t0 = c * KC;
    float acc = 0.f;
    float vv[KC];
#pragma unroll
    for (int t = 0; t < KC; t++) {
        const int tt = t0 + t;
        const bool ok = tt < T;
        const size_t i = ((size_t)tt * nh + h) * KD + d;
        acc += ok ? __logf(g[i]) : 0.f;
        Gs[t][d] = acc;
        ks[t][d] = ok ? k[i] : 0.f;
        qs[t][d] = ok ? q[i] : 0.f;
        vv[t] = ok ? v[i] : 0.f;
        if (d == 0) bs[t] = ok ? beta[tt * nh + h] : 0.f;
    }
    __syncthreads();
    // A, M: pairs s <= t (136), a warp per pair, lanes over the channels
    for (int pr = w; pr < KC * (KC + 1) / 2; pr += 4) {
        const int t = (int)((sqrtf(8.f * pr + 1.f) - 1.f) * 0.5f + 1e-4f);
        const int s = pr - t * (t + 1) / 2;
        float a = 0.f, m = 0.f;
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const int dd = ln + 32 * j;
            const float e = __expf(Gs[t][dd] - Gs[s][dd]);
            const float ke = ks[s][dd] * e;
            a += ks[t][dd] * ke;
            m += qs[t][dd] * ke;
        }
#pragma unroll
        for (int o = 16; o; o >>= 1) {
            a += __shfl_xor_sync(0xffffffffu, a, o);
            m += __shfl_xor_sync(0xffffffffu, m, o);
        }
        if (ln == 0) {
            As[t][s] = s < t ? bs[t] * a : 0.f;
            Ms[t][s] = m;
        }
    }
    __syncthreads();
    float* o = out + ((size_t)c * nh + h) * KCF;
    float* W1 = o;                    // [KC][KD]
    float* W2 = W1 + KC * KD;         // [KC][KD]
    float* QG = W2 + KC * KD;         // [KC][KD]
    float* KG = QG + KC * KD;         // [KC][KD]
    float* M = KG + KC * KD;          // [KC][KC]
    float* GC = M + KC * KC;          // [KD]
    // forward substitution, thread d: column d of both right-hand sides
    float w1[KC], w2[KC];
#pragma unroll
    for (int i = 0; i < KC; i++) {
        float x1 = bs[i] * vv[i], x2 = bs[i] * ks[i][d] * __expf(Gs[i][d]);
#pragma unroll
        for (int j = 0; j < i; j++) { x1 -= As[i][j] * w1[j]; x2 -= As[i][j] * w2[j]; }
        w1[i] = x1; w2[i] = x2;
        W1[i * KD + d] = x1;
        W2[i * KD + d] = x2;
    }
    const float gc = Gs[KC - 1][d];
#pragma unroll
    for (int i = 0; i < KC; i++) {
        QG[i * KD + d] = qs[i][d] * __expf(Gs[i][d]);
        KG[i * KD + d] = ks[i][d] * __expf(gc - Gs[i][d]);
    }
    GC[d] = __expf(gc);
    for (int i = d; i < KC * KC; i += 128) M[i] = (i % KC) <= (i / KC) ? Ms[i / KC][i % KC] : 0.f;
}
// phase 2: grid (nh, KVB), 128 threads; S block [KD][KVC] in smem (rows padded), thread r keeps row r of the new state.
// The chunk data (W1 columns, W2, QG, KG, M, GC) are read through L1 (every CTA of the grid must be resident at once:
// the chunks run in sequence, a second wave would double the time)
__global__ void __launch_bounds__(256) k_kda_c2(const float* __restrict__ cf, float* S, float* o, int T, int nh) {
    __shared__ __align__(16) float Ss[KD][KVC + 4];
    __shared__ __align__(16) float Us[KC][KVC + 4];
    __shared__ __align__(16) float Ps[2][KC][KVC + 4];  // k-half partials of U (P in Ps[1] after the combine)
    const int h = blockIdx.x, cb = blockIdx.y, c0 = cb * KVC, tid = threadIdx.x, kh = tid >> 7, lt = tid & 127;
    const int nc = (T + KC - 1) / KC;
    for (int i = tid; i < KD * KVC; i += 256) {
        const int vv = i / KD, kk = i % KD;
        Ss[kk][vv] = S[((size_t)h * KD + c0 + vv) * KD + kk];
    }
    const int i_ = lt >> 3, jq = lt & 7;  // U / P partials: row i_, columns 4 jq.., k in [64 kh, 64 kh + 64)
    static_assert(KVC == 32, "phase 2 mapping: 32 columns per block");
    __syncthreads();
    for (int c = 0; c < nc; c++) {
        const float* W1 = cf + ((size_t)c * nh + h) * KCF;
        const float* W2 = W1 + KC * KD;
        const float* QG = W2 + KC * KD;
        const float* KG = QG + KC * KD;
        const float* M = KG + KC * KD;
        const float* GC = M + KC * KC;
        const int kk = lt;
        float kg[KC];
#pragma unroll
        for (int s_ = 0; s_ < KC; s_++) kg[s_] = __ldg(KG + s_ * KD + kk);
        const float gk = __ldg(GC + kk);
        float4 u = make_float4(0.f, 0.f, 0.f, 0.f), pq = make_float4(0.f, 0.f, 0.f, 0.f);
        const float4* w2 = reinterpret_cast<const float4*>(W2 + i_ * KD + 64 * kh);
        const float4* qg = reinterpret_cast<const float4*>(QG + i_ * KD + 64 * kh);
        float4 a2v[16], aqv[16];
#pragma unroll
        for (int k4 = 0; k4 < 16; k4++) { a2v[k4] = __ldg(w2 + k4); aqv[k4] = __ldg(qg + k4); }
#pragma unroll
        for (int k4 = 0; k4 < 16; k4++) {
            const float av[4] = {a2v[k4].x, a2v[k4].y, a2v[k4].z, a2v[k4].w};
            const float qv[4] = {aqv[k4].x, aqv[k4].y, aqv[k4].z, aqv[k4].w};
#pragma unroll
            for (int e = 0; e < 4; e++) {
                const float4 sv = *reinterpret_cast<const float4*>(&Ss[64 * kh + 4 * k4 + e][4 * jq]);
                u.x += av[e] * sv.x; u.y += av[e] * sv.y; u.z += av[e] * sv.z; u.w += av[e] * sv.w;
                pq.x += qv[e] * sv.x; pq.y += qv[e] * sv.y; pq.z += qv[e] * sv.z; pq.w += qv[e] * sv.w;
            }
        }
        if (kh) {
            *reinterpret_cast<float4*>(&Ps[0][i_][4 * jq]) = u;
            *reinterpret_cast<float4*>(&Ps[1][i_][4 * jq]) = pq;
        }
        __syncthreads();
        if (!kh) {
            const float4 w1 = __ldg(reinterpret_cast<const float4*>(W1 + i_ * KD + c0 + 4 * jq));
            const float4 u1 = *reinterpret_cast<const float4*>(&Ps[0][i_][4 * jq]);
            const float4 p1 = *reinterpret_cast<const float4*>(&Ps[1][i_][4 * jq]);
            u = make_float4(w1.x - (u.x + u1.x), w1.y - (u.y + u1.y), w1.z - (u.z + u1.z), w1.w - (u.w + u1.w));
            pq.x += p1.x; pq.y += p1.y; pq.z += p1.z; pq.w += p1.w;
            *reinterpret_cast<float4*>(&Us[i_][4 * jq]) = u;
        }
        __syncthreads();
        if (!kh) {  // O = P + M U
#pragma unroll
            for (int s_ = 0; s_ < KC; s_++) {
                const float mm = __ldg(M + i_ * KC + s_);
                const float4 us = *reinterpret_cast<const float4*>(&Us[s_][4 * jq]);
                pq.x += mm * us.x; pq.y += mm * us.y; pq.z += mm * us.z; pq.w += mm * us.w;
            }
            const int t = c * KC + i_;
            if (t < T) *reinterpret_cast<float4*>(o + ((size_t)t * nh + h) * KD + c0 + 4 * jq) = pq;
        }
        // S = GC S + KG^T U: thread (kh, kk): row kk, columns 16 kh .. 16 kh + 15
#pragma unroll
        for (int j4 = 4 * kh; j4 < 4 * kh + 4; j4++) {
            float4 x = *reinterpret_cast<float4*>(&Ss[kk][4 * j4]);
            x.x *= gk; x.y *= gk; x.z *= gk; x.w *= gk;
#pragma unroll
            for (int s_ = 0; s_ < KC; s_++) {
                const float4 us = *reinterpret_cast<const float4*>(&Us[s_][4 * j4]);
                x.x += kg[s_] * us.x; x.y += kg[s_] * us.y; x.z += kg[s_] * us.z; x.w += kg[s_] * us.w;
            }
            *reinterpret_cast<float4*>(&Ss[kk][4 * j4]) = x;
        }
        __syncthreads();
    }
    for (int i = tid; i < KD * KVC; i += 256) {
        const int vv = i / KD, kk = i % KD;
        S[((size_t)h * KD + c0 + vv) * KD + kk] = Ss[kk][vv];
    }
}
int kda_chunk_dbg = 3;  // kbench: bit 1 phase 1, bit 2 phase 2
void kda_chunk_rec(const float* q, const float* k, const float* v, const float* g, const float* beta, float* S, float* o,
                   int T, int nh, float* scratch, cudaStream_t st) {
    const int nc = (T + KC - 1) / KC;
    if (kda_chunk_dbg & 1) k_kda_c1<<<dim3(nc, nh), 128, 0, st>>>(q, k, v, g, beta, T, nh, scratch);
    if (!(kda_chunk_dbg & 2)) return;
    k_kda_c2<<<dim3(nh, KVB), 256, 0, st>>>(scratch, S, o, T, nh);
}

