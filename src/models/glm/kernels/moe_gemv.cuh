// GLM kernels: expert GEMV (decode / verify rows). Lines 2570-2871 of src/glm/glm_kernels.cu before the split.
// Holds: nib8, k_xgu, k_xglu, k_xdown, k_xsum, k_xglu2, k_xsum2, k_setn, expert_gemv.
// A piece of kernels.cu, included there inside namespace glm after moe.cuh; not a standalone header.
// ---------------------------------------------------------------- expert GEMV (decode / verify rows)
// 1) gate/up: grid (n / 64, jobs, KSPL), 256 threads = 16 column-quads (uint4 = 4 columns) x 16 k-lanes
//    -> gu[job][split][r][2n]
// 2) glu: h[job][r][n] = silu(min(g, 10)) * clamp(u) * w (fixed split order)
// 3) down: grid (H / 128, jobs, DKS), 256 threads = 32 column-quads x 8 k-lanes -> yp[job][ks][r][H]
// 4) sum: out[row][c] += sum over jobs / splits in a fixed order
constexpr int DKS = 2;
// 8 nibbles of w (nibble j = bits 4j..4j+3) -> floats (q - 8), exact: each byte is placed under the exponent of 2^23
// (prmt) and 2^23 + 8 is subtracted (full-rate int / fp32 pipes instead of the quarter-rate I2F)
__device__ __forceinline__ void nib8(unsigned w, float* f) {
    const unsigned lo = w & 0x0F0F0F0Fu, hi = (w >> 4) & 0x0F0F0F0Fu;
#pragma unroll
    for (int b = 0; b < 4; b++) {
        f[2 * b] = __int_as_float(__byte_perm(lo, 0x4B000000u, 0x7440u | b)) - 8388616.f;
        f[2 * b + 1] = __int_as_float(__byte_perm(hi, 0x4B000000u, 0x7440u | b)) - 8388616.f;
    }
}
__global__ void __launch_bounds__(256) k_xgu(const XJob* jobs, const int* njp, const float* x, float* gu, int n) {
    __shared__ float red[16][2][64];
    if (njp && (int)blockIdx.y >= *njp) return;
    const XJob& J = jobs[blockIdx.y];
    const int cq = threadIdx.x & 15, kl = threadIdx.x >> 4;
    const int col = blockIdx.x * 64 + cq * 4;
    const int nr = J.nr;
    float ag[JR][4], au[JR][4];
#pragma unroll
    for (int r = 0; r < JR; r++)
#pragma unroll
        for (int c = 0; c < 4; c++) { ag[r][c] = 0.f; au[r][c] = 0.f; }
    auto step = [&](int k8, const unsigned* wgs, const unsigned* wus) {
        const uint2 sgr = *reinterpret_cast<const uint2*>(J.x.gs + (size_t)(k8 >> 4) * J.x.ld + J.x.c0 + col);
        const uint2 sur = *reinterpret_cast<const uint2*>(J.x.us + (size_t)(k8 >> 4) * J.x.ld + J.x.c0 + col);
        const __half* sgh = reinterpret_cast<const __half*>(&sgr);
        const __half* suh = reinterpret_cast<const __half*>(&sur);
        float xx[JR][8];
#pragma unroll
        for (int r = 0; r < JR; r++) {
            if (r >= nr) break;
            const float4* xv = reinterpret_cast<const float4*>(x + (size_t)J.r[r] * H + k8 * 8);
            const float4 a = xv[0], b = xv[1];
            xx[r][0] = a.x; xx[r][1] = a.y; xx[r][2] = a.z; xx[r][3] = a.w;
            xx[r][4] = b.x; xx[r][5] = b.y; xx[r][6] = b.z; xx[r][7] = b.w;
        }
#pragma unroll
        for (int c = 0; c < 4; c++) {  // decode once, use for every row (same per-row arithmetic order)
            float fg[8], fu[8];
            nib8(wgs[c], fg);
            nib8(wus[c], fu);
            const float sg = __half2float(sgh[c]), su = __half2float(suh[c]);
#pragma unroll
            for (int r = 0; r < JR; r++) {
                if (r >= nr) break;
                float dg = 0.f, du = 0.f;
#pragma unroll
                for (int j = 0; j < 8; j++) { dg += fg[j] * xx[r][j]; du += fu[j] * xx[r][j]; }
                ag[r][c] += dg * sg;
                au[r][c] += du * su;
            }
        }
    };
    if (J.x.g3) {  // INT3 slot (round 6, D-3 warm tier): lane kl owns the 32-row block kb = split * 16 + kl
        const int kb = blockIdx.z * (128 / KSPL) + kl;
        const int* gb = J.x.gq + (size_t)kb * 3 * J.x.ld + J.x.c0 + col;
        const int* ub = J.x.uq + (size_t)kb * 3 * J.x.ld + J.x.c0 + col;
        const uint4 gl = __ldg(reinterpret_cast<const uint4*>(gb)), gh = __ldg(reinterpret_cast<const uint4*>(gb + J.x.ld)),
                    gt = __ldg(reinterpret_cast<const uint4*>(gb + 2 * J.x.ld));
        const uint4 ul = __ldg(reinterpret_cast<const uint4*>(ub)), uh = __ldg(reinterpret_cast<const uint4*>(ub + J.x.ld)),
                    ut = __ldg(reinterpret_cast<const uint4*>(ub + 2 * J.x.ld));
#pragma unroll
        for (int t = 0; t < 4; t++) {
            const uint4 g2 = t < 2 ? gl : gh, u2 = t < 2 ? ul : uh;
            const unsigned wgs[4] = {gu3_word(g2.x, gt.x, t), gu3_word(g2.y, gt.y, t), gu3_word(g2.z, gt.z, t), gu3_word(g2.w, gt.w, t)};
            const unsigned wus[4] = {gu3_word(u2.x, ut.x, t), gu3_word(u2.y, ut.y, t), gu3_word(u2.z, ut.z, t), gu3_word(u2.w, ut.w, t)};
            step(4 * kb + t, wgs, wus);
        }
    } else {
    const int k8n = 512 / KSPL, kb = blockIdx.z * k8n;
#pragma unroll
    for (int it = 0; it < 512 / KSPL / 16; it++) {  // fixed trip count: the loads of all iterations in flight
        const int k8 = kb + kl + 16 * it;
        const uint4 wg = __ldg(reinterpret_cast<const uint4*>(J.x.gq + (size_t)k8 * J.x.ld + J.x.c0 + col));
        const uint4 wu = __ldg(reinterpret_cast<const uint4*>(J.x.uq + (size_t)k8 * J.x.ld + J.x.c0 + col));
        const unsigned wgs[4] = {wg.x, wg.y, wg.z, wg.w}, wus[4] = {wu.x, wu.y, wu.z, wu.w};
        step(k8, wgs, wus);
    }
    }
#pragma unroll
    for (int r = 0; r < JR; r++) {
        if (r >= nr) break;
        __syncthreads();
#pragma unroll
        for (int c = 0; c < 4; c++) { red[kl][0][cq * 4 + c] = ag[r][c]; red[kl][1][cq * 4 + c] = au[r][c]; }
        __syncthreads();
        if (threadIdx.x < 128) {
            const int w = threadIdx.x >> 6, c = threadIdx.x & 63;
            float s = 0.f;
            for (int q = 0; q < 16; q++) s += red[q][w][c];
            gu[(((size_t)blockIdx.y * KSPL + blockIdx.z) * JR + r) * 2 * n + w * n + blockIdx.x * 64 + c] = s;
        }
    }
}
__global__ void k_xglu(const XJob* jobs, const int* njp, const float* gu, float* hb, int n) {
    const int jb = blockIdx.y;
    if (jb >= *njp) return;
    const XJob& J = jobs[jb];
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < J.nr * n; i += gridDim.x * blockDim.x) {
        const int r = i / n, c = i % n;
        float g = 0.f, u = 0.f;
        for (int s = 0; s < KSPL; s++) {
            const float* o = gu + (((size_t)jb * KSPL + s) * JR + r) * 2 * n;
            g += o[c];
            u += o[n + c];
        }
        g = fminf(g, CLAMP);
        u = fminf(fmaxf(u, -CLAMP), CLAMP);
        hb[((size_t)jb * JR + r) * n + c] = silu(g) * u * J.w[r];
    }
}
__global__ void __launch_bounds__(256) k_xdown(const XJob* jobs, const int* njp, const float* hb, float* yp, int n) {
    __shared__ float red[8][128];
    if ((int)blockIdx.y >= *njp) return;
    const XJob& J = jobs[blockIdx.y];
    const int nr = J.nr;
    const int cq = threadIdx.x & 31, kl = threadIdx.x >> 5;
    const int col = blockIdx.x * 128 + cq * 4;
    const int k8n = n / 8 / DKS, kb = blockIdx.z * k8n;
    const float* h = hb + (size_t)blockIdx.y * JR * n;
    float a[JR][4];
#pragma unroll
    for (int r = 0; r < JR; r++)
#pragma unroll
        for (int c = 0; c < 4; c++) a[r][c] = 0.f;
    for (int k8 = kb + kl; k8 < kb + k8n; k8 += 8) {
        const uint4 w = __ldg(reinterpret_cast<const uint4*>(J.x.dq + (size_t)(J.x.r0 / 8 + k8) * H + col));
        const uint2 sr = *reinterpret_cast<const uint2*>(J.x.ds + (size_t)((J.x.r0 + k8 * 8) >> 6) * H + col);
        const __half* sh = reinterpret_cast<const __half*>(&sr);
        const unsigned ws[4] = {w.x, w.y, w.z, w.w};
        float hh[JR][8];
#pragma unroll
        for (int r = 0; r < JR; r++) {
            if (r >= nr) break;
            const float4* hv = reinterpret_cast<const float4*>(h + (size_t)r * n + k8 * 8);
            const float4 p = hv[0], q = hv[1];
            hh[r][0] = p.x; hh[r][1] = p.y; hh[r][2] = p.z; hh[r][3] = p.w;
            hh[r][4] = q.x; hh[r][5] = q.y; hh[r][6] = q.z; hh[r][7] = q.w;
        }
#pragma unroll
        for (int c = 0; c < 4; c++) {
            float f[8];
            nib8(ws[c], f);
            const float sc = __half2float(sh[c]);
#pragma unroll
            for (int r = 0; r < JR; r++) {
                if (r >= nr) break;
                float d = 0.f;
#pragma unroll
                for (int j = 0; j < 8; j++) d += f[j] * hh[r][j];
                a[r][c] += d * sc;
            }
        }
    }
#pragma unroll
    for (int r = 0; r < JR; r++) {
        if (r >= nr) break;
        __syncthreads();
#pragma unroll
        for (int c = 0; c < 4; c++) red[kl][cq * 4 + c] = a[r][c];
        __syncthreads();
        if (threadIdx.x < 128) {
            float s = 0.f;
            for (int q = 0; q < 8; q++) s += red[q][threadIdx.x];
            yp[(((size_t)blockIdx.y * DKS + blockIdx.z) * JR + r) * H + blockIdx.x * 128 + threadIdx.x] = s;
        }
    }
}
// grid (H / 128, m): each thread one (row, column); the (job, slot) pairs of the row in job order, sums in the same
// order as before (job ascending, split inner), independent loads
__global__ void k_xsum(const XJob* jobs, const int* njp, const float* yp, float* out, int m) {
    __shared__ int pj[MXE * 2];
    __shared__ int np;
    const int r = blockIdx.y, c = blockIdx.x * 128 + threadIdx.x;
    if (threadIdx.x < 32) {  // lane j = job j (at most one slot of row r per job), ordered compaction by ballot
        const int nj = *njp, j = threadIdx.x;
        int slot = -1;
        if (j < nj) {
            const XJob& J = jobs[j];
            for (int i = 0; i < J.nr; i++)
                if (J.r[i] == r) slot = i;
        }
        const unsigned b = __ballot_sync(0xffffffffu, slot >= 0);
        if (slot >= 0) pj[__popc(b & ((1u << j) - 1u))] = (j * DKS) * JR + slot;
        if (j == 0) np = __popc(b);
    }
    __syncthreads();
    const int n = np;
    float acc = 0.f;
    int q = 0;
    for (; q + 4 <= n; q += 4) {
        float v[4][DKS];
#pragma unroll
        for (int u = 0; u < 4; u++)
#pragma unroll
            for (int k = 0; k < DKS; k++) v[u][k] = yp[(size_t)(pj[q + u] + k * JR) * H + c];
#pragma unroll
        for (int u = 0; u < 4; u++) {
            float s = 0.f;
#pragma unroll
            for (int k = 0; k < DKS; k++) s += v[u][k];
            acc += s;
        }
    }
    for (; q < n; q++) {
        float s = 0.f;
#pragma unroll
        for (int k = 0; k < DKS; k++) s += yp[(size_t)(pj[q] + k * JR) * H + c];
        acc += s;
    }
    out[(size_t)r * H + c] += acc;
}
// round 22 ([glm-r22-xgemv], bit-identical to k_xglu / k_xsum, ~-2 us per call at 20 jobs): glu with one element per
// thread (all split loads in flight, 9-11 blocks per job instead of 4); job sum with 8 jobs' loads in flight
__global__ void k_xglu2(const XJob* jobs, const int* njp, const float* gu, float* hb, int n) {
    const int jb = blockIdx.y;
    if (jb >= *njp) return;
    const XJob& J = jobs[jb];
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= J.nr * n) return;
    const int r = i / n, c = i % n;
    float gv[KSPL], uv[KSPL];
#pragma unroll
    for (int s = 0; s < KSPL; s++) {
        const float* o = gu + (((size_t)jb * KSPL + s) * JR + r) * 2 * n;
        gv[s] = o[c];
        uv[s] = o[n + c];
    }
    float g = 0.f, u = 0.f;
#pragma unroll
    for (int s = 0; s < KSPL; s++) { g += gv[s]; u += uv[s]; }
    g = fminf(g, CLAMP);
    u = fminf(fmaxf(u, -CLAMP), CLAMP);
    hb[((size_t)jb * JR + r) * n + c] = silu(g) * u * J.w[r];
}
template <int U, int NSP = DKS>
__global__ void k_xsum2(const XJob* jobs, const int* njp, const float* yp, float* out, int m) {
    __shared__ int pj[MXE * 2];
    __shared__ int np;
    const int r = blockIdx.y, c = blockIdx.x * 128 + threadIdx.x;
    if (threadIdx.x < 32) {
        const int nj = *njp, j = threadIdx.x;
        int slot = -1;
        if (j < nj) {
            const XJob& J = jobs[j];
            for (int i = 0; i < J.nr; i++)
                if (J.r[i] == r) slot = i;
        }
        const unsigned b = __ballot_sync(0xffffffffu, slot >= 0);
        if (slot >= 0) pj[__popc(b & ((1u << j) - 1u))] = (j * NSP) * JR + slot;
        if (j == 0) np = __popc(b);
    }
    __syncthreads();
    const int n = np;
    float acc = 0.f;
    int q = 0;
    for (; q + U <= n; q += U) {
        float v[U][NSP];
#pragma unroll
        for (int u = 0; u < U; u++)
#pragma unroll
            for (int k = 0; k < NSP; k++) v[u][k] = yp[(size_t)(pj[q + u] + k * JR) * H + c];
#pragma unroll
        for (int u = 0; u < U; u++) {
            float s = 0.f;
#pragma unroll
            for (int k = 0; k < NSP; k++) s += v[u][k];
            acc += s;
        }
    }
    for (; q < n; q++) {
        float s = 0.f;
#pragma unroll
        for (int k = 0; k < NSP; k++) s += yp[(size_t)(pj[q] + k * JR) * H + c];
        acc += s;
    }
    out[(size_t)r * H + c] += acc;
}
__global__ void k_setn(int* p, int n) { *p = n; }
void expert_gemv(const XJob* jobs, int njobs, const float* x, float* gu, float* out, int n, int m, cudaStream_t st,
                 const int* njp, float* hb, float* yp, int* njtmp) {
    if (!njobs) return;
    if (!njp) {
        k_setn<<<1, 1, 0, st>>>(njtmp, njobs);
        njp = njtmp;
    }
    k_xgu<<<dim3(n / 64, njobs, KSPL), 256, 0, st>>>(jobs, njp, x, gu, n);
    static const bool old = getenv("GLM_XG_OLD") && atoi(getenv("GLM_XG_OLD"));  // off-switch: round-21 glu / sum
    if (old) k_xglu<<<dim3(4, njobs), 256, 0, st>>>(jobs, njp, gu, hb, n);
    else k_xglu2<<<dim3((JR * n + 255) / 256, njobs), 256, 0, st>>>(jobs, njp, gu, hb, n);
    k_xdown<<<dim3(H / 128, njobs, DKS), 256, 0, st>>>(jobs, njp, hb, yp, n);
    if (old) k_xsum<<<dim3(H / 128, m), 128, 0, st>>>(jobs, njp, yp, out, m);
    else k_xsum2<8><<<dim3(H / 128, m), 128, 0, st>>>(jobs, njp, yp, out, m);
}

