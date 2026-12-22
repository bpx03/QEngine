// Mistral 5 NemoChonk CUDA kernels (sm_80+). Every reduction runs in FP32.
#include "engine.h"
#include "tier_lane.h"
#include <cfloat>
#include <algorithm>

namespace m5 {

__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
    return v;
}
template <int NT>
__device__ __forceinline__ float block_sum(float v, float* sh) {
    v = warp_sum(v);
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
    if (l == 0) sh[w] = v;
    __syncthreads();
    float r = (threadIdx.x < NT / 32) ? sh[threadIdx.x] : 0.f;
    if (w == 0) r = warp_sum(r);
    if (threadIdx.x == 0) sh[0] = r;
    __syncthreads();
    r = sh[0];
    __syncthreads();
    return r;
}
__device__ __forceinline__ float sigm(float x) { return 1.f / (1.f + __expf(-x)); }
__device__ __forceinline__ float siluf(float x) { return x / (1.f + __expf(-x)); }

// ---- wide residual ----
struct F3 { float a, b, c; };
__global__ void wide_read_norm_k(const float* __restrict__ s, F3 f, const bf16* __restrict__ w, bf16* ob, float* of) {
    __shared__ float sh[32];
    const int t = blockIdx.x;
    const float* r = s + (size_t)t * NS * D;
    float x[D / 512 + 1];
    float ss = 0.f;
    int n = 0;
    for (int i = threadIdx.x; i < D; i += 512, n++) {
        float v = f.a * r[i] + f.b * r[D + i] + f.c * r[2 * D + i];
        x[n] = v;
        ss += v * v;
    }
    ss = block_sum<512>(ss, sh);
    const float inv = rsqrtf(ss / D + EPS);
    n = 0;
    for (int i = threadIdx.x; i < D; i += 512, n++) {
        float v = x[n] * inv * __bfloat162float(w[i]);
        if (ob) ob[(size_t)t * D + i] = __float2bfloat16(v);
        if (of) of[(size_t)t * D + i] = v;
    }
}
void k_wide_read_norm(const float* streams, int T, const float* f, const bf16* w, bf16* out_bf, float* out_f, cudaStream_t st) {
    wide_read_norm_k<<<T, 512, 0, st>>>(streams, F3{f[0], f[1], f[2]}, w, out_bf, out_f);
}
__global__ void wide_write_k(float* s, int T, const float* __restrict__ u, F3 wr, F3 rt) {
    const size_t n = (size_t)T * D;
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        const size_t t = i / D, d = i - t * D;
        float* r = s + t * NS * D + d;
        const float v = u[i];
        r[0] = r[0] * rt.a + v * wr.a;
        r[D] = r[D] * rt.b + v * wr.b;
        r[2 * D] = r[2 * D] * rt.c + v * wr.c;
    }
}
void k_wide_write(float* streams, int T, const float* upd, const float* wr, const float* ret, cudaStream_t st) {
    const int n = T * D;
    wide_write_k<<<min((n + 255) / 256, 1024), 256, 0, st>>>(streams, T, upd, F3{wr[0], wr[1], wr[2]}, F3{ret[0], ret[1], ret[2]});
}
__global__ void wide_wr_k(float* s, const float* __restrict__ u, F3 wr, F3 rt, int nr, F3 fa, const bf16* __restrict__ wa,
                          bf16* oa, F3 fb, const bf16* __restrict__ wb, bf16* ob) {
    __shared__ float sh[32];
    const int t = blockIdx.x;
    float* r = s + (size_t)t * NS * D;
    float xa[D / 512 + 1], xb[D / 512 + 1];
    float sa = 0.f, sb = 0.f;
    int n = 0;
    for (int i = threadIdx.x; i < D; i += 512, n++) {
        const float v = u[(size_t)t * D + i];
        const float s0 = r[i] * rt.a + v * wr.a, s1 = r[D + i] * rt.b + v * wr.b, s2 = r[2 * D + i] * rt.c + v * wr.c;
        r[i] = s0; r[D + i] = s1; r[2 * D + i] = s2;
        xa[n] = fa.a * s0 + fa.b * s1 + fa.c * s2;
        sa += xa[n] * xa[n];
        if (nr > 1) { xb[n] = fb.a * s0 + fb.b * s1 + fb.c * s2; sb += xb[n] * xb[n]; }
    }
    if (nr == 0) return;
    sa = block_sum<512>(sa, sh);
    if (nr > 1) sb = block_sum<512>(sb, sh);
    const float ia = rsqrtf(sa / D + EPS), ib = rsqrtf(sb / D + EPS);
    n = 0;
    for (int i = threadIdx.x; i < D; i += 512, n++) {
        oa[(size_t)t * D + i] = __float2bfloat16(xa[n] * ia * __bfloat162float(wa[i]));
        if (nr > 1) ob[(size_t)t * D + i] = __float2bfloat16(xb[n] * ib * __bfloat162float(wb[i]));
    }
}
void k_wide_write_read(float* streams, int T, const float* upd, const float* wr, const float* ret, int nreads, const float* fa, const bf16* wa,
                       bf16* oa, const float* fb, const bf16* wb, bf16* ob, cudaStream_t st) {
    const float z[3] = {0, 0, 0};
    if (!fa) fa = z;
    if (!fb) fb = z;
    wide_wr_k<<<T, 512, 0, st>>>(streams, upd, F3{wr[0], wr[1], wr[2]}, F3{ret[0], ret[1], ret[2]}, nreads, F3{fa[0], fa[1], fa[2]}, wa, oa,
                                 F3{fb[0], fb[1], fb[2]}, wb, ob);
}
__global__ void embed_streams_k(const bf16* __restrict__ rows, int T, float* s) {
    const size_t n = (size_t)T * D;
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        const size_t t = i / D, d = i - t * D;
        const float v = __bfloat162float(rows[i]);
        float* r = s + t * NS * D + d;
        r[0] = v; r[D] = v; r[2 * D] = v;
    }
}
void k_embed_streams(const bf16* rows, int T, float* streams, cudaStream_t st) {
    embed_streams_k<<<min((T * D + 255) / 256, 1024), 256, 0, st>>>(rows, T, streams);
}

// ---- GDP (gated DeltaProduct) ----
// qkvz row: [q (gh*GK) | k (gh*NHH*GK) | v (gh*NHH*GV) | z (gh*GV)], conv over the first CC channels.
__global__ void gdp_conv_k(const float* __restrict__ x, int ld, const float* __restrict__ cs, const float* __restrict__ cw,
                           int T, int CC, float* __restrict__ out) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (c >= CC) return;
    float acc = 0.f;
#pragma unroll
    for (int j = 0; j < CONVW; j++) {
        const int tau = t + j - (CONVW - 1);
        const float xv = tau >= 0 ? x[(size_t)tau * ld + c] : cs[(size_t)(CONVW - 1 + tau) * CC + c];
        acc += cw[(size_t)c * CONVW + j] * xv;
    }
    out[(size_t)t * CC + c] = siluf(acc);
}
__global__ void gdp_state_k(const float* __restrict__ x, int ld, float* cs, int T, int CC) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= CC) return;
    for (int j = 0; j < CONVW - 1; j++) {  // ascending: reads cs[T+j] before it is overwritten
        const int tau = T - (CONVW - 1) + j;
        cs[(size_t)j * CC + c] = tau >= 0 ? x[(size_t)tau * ld + c] : cs[(size_t)(CONVW - 1 + tau) * CC + c];
    }
}
// l2norm of every 128-vector of q and k (in conv out), decay and beta
__global__ void gdp_norm_k(float* __restrict__ co, int CC, int nvec, const float* __restrict__ db, int lddb, int gh,
                           const float* __restrict__ alog, const float* __restrict__ dtb, int T, float* ldec, float* beta) {
    const int v = blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5);
    const int l = threadIdx.x & 31;
    if (v < T * nvec) {
        const int t = v / nvec, j = v - t * nvec;  // vector j of token t: q heads then k (head, hh)
        float* p = co + (size_t)t * CC + (size_t)j * GK;
        float a[4], ss = 0.f;
#pragma unroll
        for (int i = 0; i < 4; i++) { a[i] = p[l + 32 * i]; ss += a[i] * a[i]; }
        ss = warp_sum(ss);
        const float inv = rsqrtf(ss + 1e-6f);
#pragma unroll
        for (int i = 0; i < 4; i++) p[l + 32 * i] = a[i] * inv;
    }
    const int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid < T * gh) {
        const int t = gid / gh, h = gid - t * gh;
        const float xx = db[(size_t)t * lddb + h] + dtb[h];
        const float sp = xx <= 20.f ? log1pf(__expf(xx)) : xx;
        ldec[gid] = fmaxf(-__expf(alog[h]) * sp, DECAY_LB);
        for (int j = 0; j < NHH; j++) beta[(size_t)gid * NHH + j] = sigm(db[(size_t)t * lddb + gh + h * NHH + j]);
    }
}
__global__ void __launch_bounds__(128) gdp_prep1_k(const float* __restrict__ x, float* cs, const float* __restrict__ cw, int CC, int nqk,
                                                    const float* __restrict__ db, int gh, const float* __restrict__ alog,
                                                    const float* __restrict__ dtb, float* __restrict__ out, float* ldec, float* beta) {
    // T == 1: conv + SiLU + conv-state shift for 128 channels per block, l2norm of q/k vectors; last block: decay/beta
    __shared__ float sh[32];
    if (blockIdx.x == gridDim.x - 1) {
        if (threadIdx.x < gh) {
            const int h = threadIdx.x;
            const float xx = db[h] + dtb[h];
            const float sp = xx <= 20.f ? log1pf(__expf(xx)) : xx;
            ldec[h] = fmaxf(-__expf(alog[h]) * sp, DECAY_LB);
            for (int j = 0; j < NHH; j++) beta[h * NHH + j] = sigm(db[gh + h * NHH + j]);
        }
        return;
    }
    const int c = blockIdx.x * 128 + threadIdx.x;
    float v = 0.f;
    if (c < CC) {
        const float s0 = cs[c], s1 = cs[CC + c], s2 = cs[2 * CC + c], x0 = x[c];
        v = siluf(cw[c * 4] * s0 + cw[c * 4 + 1] * s1 + cw[c * 4 + 2] * s2 + cw[c * 4 + 3] * x0);
        cs[c] = s1; cs[CC + c] = s2; cs[2 * CC + c] = x0;
    }
    if (blockIdx.x < nqk) {  // q and k vectors are 128-aligned chunks
        const float ss = block_sum<128>(v * v, sh);
        v *= rsqrtf(ss + 1e-6f);
    }
    if (c < CC) out[c] = v;
}
// T = 2..VMAX rows in one launch: 128 channels per block (all rows), q/k l2norm per row; last block: decay/beta.
// cs_save / cin (verify): the conv window before these rows and the rows' conv inputs (what a rollback rebuilds from).
__global__ void __launch_bounds__(128) gdp_prepn_k(const float* __restrict__ x, int ld, float* cs, const float* __restrict__ cw, int CC, int nqk,
                                                    const float* __restrict__ db, int lddb, int gh, const float* __restrict__ alog,
                                                    const float* __restrict__ dtb, int T, float* __restrict__ out, float* ldec, float* beta,
                                                    float* __restrict__ cs_save, float* __restrict__ cin) {
    __shared__ float sh[32];
    if (blockIdx.x == gridDim.x - 1) {
        for (int i = threadIdx.x; i < T * gh; i += 128) {
            const int t = i / gh, h = i - t * gh;
            const float xx = db[(size_t)t * lddb + h] + dtb[h];
            const float sp = xx <= 20.f ? log1pf(__expf(xx)) : xx;
            ldec[i] = fmaxf(-__expf(alog[h]) * sp, DECAY_LB);
            for (int j = 0; j < NHH; j++) beta[(size_t)i * NHH + j] = sigm(db[(size_t)t * lddb + gh + h * NHH + j]);
        }
        return;
    }
    const int c = blockIdx.x * 128 + threadIdx.x;
    float w[CONVW - 1 + VMAX], v[VMAX];
    if (c < CC) {
#pragma unroll
        for (int j = 0; j < CONVW - 1; j++) w[j] = cs[(size_t)j * CC + c];
        for (int t = 0; t < T; t++) w[CONVW - 1 + t] = x[(size_t)t * ld + c];
        if (cs_save) {
#pragma unroll
            for (int j = 0; j < CONVW - 1; j++) cs_save[(size_t)j * CC + c] = w[j];
        }
        if (cin) for (int t = 0; t < T; t++) cin[(size_t)t * CC + c] = w[CONVW - 1 + t];
        const float c0 = cw[c * 4], c1 = cw[c * 4 + 1], c2 = cw[c * 4 + 2], c3 = cw[c * 4 + 3];
        for (int t = 0; t < T; t++) v[t] = siluf(c0 * w[t] + c1 * w[t + 1] + c2 * w[t + 2] + c3 * w[t + 3]);
#pragma unroll
        for (int j = 0; j < CONVW - 1; j++) cs[(size_t)j * CC + c] = w[T + j];
    } else {
        for (int t = 0; t < T; t++) v[t] = 0.f;
    }
    for (int t = 0; t < T; t++) {
        float vt = v[t];
        if (blockIdx.x < nqk) {  // q and k vectors are 128-aligned chunks
            const float ss = block_sum<128>(vt * vt, sh);
            vt *= rsqrtf(ss + 1e-6f);
        }
        if (c < CC) out[(size_t)t * CC + c] = vt;
    }
}
void k_gdp_prep(const float* qkvz, int ldq, const float* db, int lddb, float* conv_state, const float* convw, const float* alog, const float* dtb,
                int T, int gh, float* q, float* ldec, float* beta, cudaStream_t st, float* cs_save, float* cin) {
    if (T >= 2 && T <= VMAX) {
        const int CC = gh * GK + gh * NHH * GK + gh * NHH * GV;
        const int nqk = (gh * GK + gh * NHH * GK) / 128, nch = (CC + 127) / 128;
        gdp_prepn_k<<<nch + 1, 128, 0, st>>>(qkvz, ldq, conv_state, convw, CC, nqk, db, lddb, gh, alog, dtb, T, q, ldec, beta, cs_save, cin);
        return;
    }
    k_gdp_prep(qkvz, ldq, db, lddb, conv_state, convw, alog, dtb, T, gh, q, ldec, beta, st);
}
void k_gdp_prep(const float* qkvz, int ldq, const float* db, int lddb, float* conv_state, const float* convw, const float* alog, const float* dtb,
                int T, int gh, float* q, float* ldec, float* beta, cudaStream_t st) {
    // conv-out buffer q: [T][CC] (q at col 0, k at gh*GK, v at gh*GK + gh*NHH*GK)
    const int CC = gh * GK + gh * NHH * GK + gh * NHH * GV;
    if (T == 1) {
        const int nqk = (gh * GK + gh * NHH * GK) / 128, nch = (CC + 127) / 128;
        gdp_prep1_k<<<nch + 1, 128, 0, st>>>(qkvz, conv_state, convw, CC, nqk, db, gh, alog, dtb, q, ldec, beta);
        return;
    }
    const int ld = ldq;
    gdp_conv_k<<<dim3((CC + 255) / 256, T), 256, 0, st>>>(qkvz, ld, conv_state, convw, T, CC, q);
    gdp_state_k<<<(CC + 255) / 256, 256, 0, st>>>(qkvz, ld, conv_state, T, CC);
    const int nvec = gh + gh * NHH;
    const int nw = max(T * nvec, T * gh);
    gdp_norm_k<<<(nw + 7) / 8 + 1, 256, 0, st>>>(q, CC, nvec, db, lddb, gh, alog, dtb, T, ldec, beta);
}
// One CTA per (head, 8-row block of the 64 value rows); 128 threads: 16 threads per row, 8 key columns each.
// 80 CTAs (gh=10 * 8) saturate all 82 SMs on RTX 3090 (vs 40 CTAs before) and halve register pressure (s[8] vs s[16]).
__global__ void __launch_bounds__(128) gdp_scan_k(const float* __restrict__ co, int CC, int gh, const float* __restrict__ ldec,
                                                   const float* __restrict__ beta, float* S, int T, float* __restrict__ o, float* __restrict__ srow) {
    const int h = blockIdx.x >> 3, rb = blockIdx.x & 7;
    const int tid = threadIdx.x, row = rb * 8 + (tid >> 4), c0 = (tid & 15) * 8;
    __shared__ float kq[(NHH + 1) * GK];
    __shared__ float vv[NHH][8];
    float s[8];
    float* Sp = S + ((size_t)h * GV + row) * GK + c0;
#pragma unroll
    for (int i = 0; i < 8; i++) s[i] = Sp[i];
    const int qo = h * GK, ko = gh * GK + h * NHH * GK, vo = gh * GK + gh * NHH * GK + h * NHH * GV;
    const float qs = rsqrtf((float)GK);
    for (int t = 0; t < T; t++) {
        const float* rowp = co + (size_t)t * CC;
        for (int i = tid; i < NHH * GK; i += 128) kq[i] = rowp[ko + i];
        kq[NHH * GK + tid] = rowp[qo + tid];
        if (tid < NHH * 8) vv[tid >> 3][tid & 7] = rowp[vo + (tid >> 3) * GV + rb * 8 + (tid & 7)];
        __syncthreads();
        const float dec = __expf(ldec[(size_t)t * gh + h]);
#pragma unroll
        for (int i = 0; i < 8; i++) s[i] *= dec;
#pragma unroll
        for (int j = 0; j < NHH; j++) {
            const float* kk = kq + j * GK + c0;
            float d = 0.f;
#pragma unroll
            for (int i = 0; i < 8; i++) d += s[i] * kk[i];
            d += __shfl_xor_sync(0xffffffff, d, 1);
            d += __shfl_xor_sync(0xffffffff, d, 2);
            d += __shfl_xor_sync(0xffffffff, d, 4);
            d += __shfl_xor_sync(0xffffffff, d, 8);
            const float u = beta[((size_t)t * gh + h) * NHH + j] * (vv[j][tid >> 4] - d);
#pragma unroll
            for (int i = 0; i < 8; i++) s[i] += u * kk[i];
        }
        const float* qq = kq + NHH * GK + c0;
        float d = 0.f;
#pragma unroll
        for (int i = 0; i < 8; i++) d += s[i] * qq[i];
        d += __shfl_xor_sync(0xffffffff, d, 1);
        d += __shfl_xor_sync(0xffffffff, d, 2);
        d += __shfl_xor_sync(0xffffffff, d, 4);
        d += __shfl_xor_sync(0xffffffff, d, 8);
        if ((tid & 15) == 0) o[((size_t)t * gh + h) * GV + row] = d * qs;
        if (srow && t < T - 1) {  // state after row t (verify rows; the last row's state is the live one)
            float* sp = srow + (((size_t)t * gh + h) * GV + row) * GK + c0;
#pragma unroll
            for (int i = 0; i < 8; i++) sp[i] = s[i];
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 8; i++) Sp[i] = s[i];
}
void k_gdp_scan(const float* q, const float* k, const float* v, const float* ldec, const float* beta, float* S, int T, int gh, float* o, cudaStream_t st,
                float* srow) {
    (void)k; (void)v;
    const int CC = gh * GK + gh * NHH * GK + gh * NHH * GV;
    gdp_scan_k<<<gh * 8, 128, 0, st>>>(q, CC, gh, ldec, beta, S, T, o, srow);
}

// ---- Chunkwise-32 Parallel TF32/FP32 GDP Prefill (M5_GDP_CHUNK=1) ----
// Exact WY-form over chunks of GC=32 tokens (GU=96 rank-1 Householder updates) with full FP32 recurrent state S
// and SM80+ TF32 Tensor Cores (full 8-bit FP32 exponent range, zero FP16 overflow/underflow):
//   (I + L) W = diag(b g) K,   (I + L) U~ = diag(b) V
//   M = -K'^T W,   N = K'^T U~,   P = diag(g) (qs Q) - A W,   O~ = A U~
//   O_c = O~_c + P_c S_c^T,   S_{c+1}^T = g_C S_c^T + M_c S_c^T + N_c.
namespace {
constexpr int GDP_GC = 32;
constexpr int GDP_GU = NHH * GDP_GC;  // 96
constexpr int GDP_SUBC = 32;          // chunks per sub-batch (1024 tokens -> ~39 MiB on TP=4, lives inside K.pfr!)
constexpr size_t GDP_OFF_M = 0;
constexpr size_t GDP_OFF_N = GDP_OFF_M + (size_t)GK * GK;             // 16384
constexpr size_t GDP_OFF_P = GDP_OFF_N + (size_t)GK * GV;             // 24576
constexpr size_t GDP_OFF_O = GDP_OFF_P + (size_t)GDP_GC * GK;         // 28672
constexpr size_t GDP_OFF_G = GDP_OFF_O + (size_t)GDP_GC * GV;         // 30720
constexpr size_t GDP_CH_FLOATS = GDP_OFF_G + 64;                      // 30784 floats = 123,136 B (256B-aligned)

__device__ __forceinline__ uint32_t f2tf32(float x) {
    uint32_t r;
    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(r) : "f"(x));
    return r;
}
__device__ __forceinline__ void mma_tf32(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// Stage 1-3 per (chunk c, head h): computes M[128][128], N[128][64], P[32][128], O~[32][64], g_C into ws.
// Dynamic SMEM: 90,624 B (88.5 KiB <= 99 KiB on SM86/SM89, bank-conflict-free +1 padded strides).
constexpr int S_K1 = GK + 1;     // 129
constexpr int S_L1 = GDP_GU + 1; // 97
constexpr int S_X1 = 64 + 1;     // 65
constexpr size_t GDP_PREP_SMEM = ((size_t)GDP_GU * S_K1 + (size_t)GDP_GU * S_L1 + 512) * sizeof(float);  // 88,832 B

__global__ void __launch_bounds__(256) gdp_chunk_prep_k(const float* __restrict__ co, int CC, int gh,
                                                        const float* __restrict__ ldec, const float* __restrict__ beta,
                                                        int T_rem, float* __restrict__ ws) {
    extern __shared__ __align__(16) float sm[];
    // Stage 1 SMEM map:
    //   sm_K [0 .. 96*129)         = 49,536 B
    //   sm_L [96*129 .. +96*97)    = 37,248 B (Stage 1a temporarily uses sm_L for Q[32*129] + A[32*97] = 28,928 B!)
    //   fac  [96*129 + 96*97 ..)   =  2,048 B
    // Stage 2-3 SMEM map (L stays intact at sm_L!):
    //   sm_A    [0 .. 32*97)              = 12,416 B
    //   sm_Xsub [32*97 .. +96*65)         = 24,960 B
    //   sm_Ksub [32*97 + 96*65 .. +16*129)=  8,256 B  (total 45,632 B < 49,536 B -> zero overlap with sm_L!)
    float* sm_K = sm;
    float* sm_L = sm + GDP_GU * S_K1;
    float* fac  = sm_L + GDP_GU * S_L1;
    float* gl_tok = fac;           // 32
    float* g_tok  = fac + 32;      // 32
    float* gl     = fac + 64;      // 96
    float* be     = fac + 160;     // 96
    float* bg     = fac + 256;     // 96
    float* kf     = fac + 352;     // 96

    const int c = blockIdx.x, h = blockIdx.y;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, lc = lane & 3;
    const int t0 = c * GDP_GC;
    const int n = min(GDP_GC, T_rem - t0);
    const int qo = h * GK, ko = gh * GK + h * NHH * GK, vo = gh * GK + gh * NHH * GK + h * NHH * GV;
    const float qs = rsqrtf((float)GK);
    float* dst = ws + ((size_t)c * gh + h) * GDP_CH_FLOATS;

    // 0. Compute cumulative log-decays and per-update factors (warp 0)
    if (warp == 0) {
        const bool on = lane < n;
        const float d = on ? ldec[(size_t)(t0 + lane) * gh + h] : 0.f;
        gl_tok[lane] = d;
        __syncwarp();
        float run = 0.f, gC_log = 0.f;
#pragma unroll
        for (int i = 0; i < GDP_GC; i++) {
            gC_log += gl_tok[i];
            if (i <= lane) run = gC_log;
        }
        __syncwarp();
        gl_tok[lane] = run;
        const float ev = __expf(run);
        const float kv = __expf(gC_log - run);
        g_tok[lane] = ev;
#pragma unroll
        for (int j = 0; j < NHH; j++) {
            const float bv = on ? beta[((size_t)(t0 + lane) * gh + h) * NHH + j] : 0.f;
            gl[lane * NHH + j] = run;
            be[lane * NHH + j] = bv;
            bg[lane * NHH + j] = bv * ev;
            kf[lane * NHH + j] = kv;
        }
        if (lane == 0) dst[GDP_OFF_G] = __expf(gC_log);
    }

    // 1. Load K[96][128] into sm_K and Q[32][128] (scaled by qs) into sm_Q (inside sm_L region)
    float* sm_Q = sm_L;
    float* sm_A_tmp = sm_Q + GDP_GC * S_K1;  // 32*129 + 32*97 = 7,232 < 9,312 = 96*97!
    for (int idx = tid; idx < GDP_GU * GK; idx += 256) {
        const int u = idx >> 7, d = idx & 127;
        const int i = u / NHH, j = u - i * NHH;
        sm_K[u * S_K1 + d] = (i < n) ? co[(size_t)(t0 + i) * CC + ko + j * GK + d] : 0.f;
    }
    for (int idx = tid; idx < GDP_GC * GK; idx += 256) {
        const int i = idx >> 7, d = idx & 127;
        sm_Q[i * S_K1 + d] = (i < n) ? (qs * co[(size_t)(t0 + i) * CC + qo + d]) : 0.f;
    }
    __syncthreads();

    // 1a. Compute A[32][96] = causal_decay(Q @ K^T) into sm_A_tmp and save to dst[GDP_OFF_M] (unused until Stage 3)
    for (int tile = warp; tile < 2 * 12; tile += 8) {
        const int mt = tile / 12, nt = tile % 12;  // 16 rows of Q x 8 cols of K
        float acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int kk = 0; kk < GK / 8; kk++) {
            const int k0 = kk * 8;
            const uint32_t a0 = f2tf32(sm_Q[(mt * 16 + g)     * S_K1 + k0 + lc]);
            const uint32_t a1 = f2tf32(sm_Q[(mt * 16 + g + 8) * S_K1 + k0 + lc]);
            const uint32_t a2 = f2tf32(sm_Q[(mt * 16 + g)     * S_K1 + k0 + lc + 4]);
            const uint32_t a3 = f2tf32(sm_Q[(mt * 16 + g + 8) * S_K1 + k0 + lc + 4]);
            const uint32_t b0 = f2tf32(sm_K[(nt * 8 + g) * S_K1 + k0 + lc]);
            const uint32_t b1 = f2tf32(sm_K[(nt * 8 + g) * S_K1 + k0 + lc + 4]);
            mma_tf32(acc, a0, a1, a2, a3, b0, b1);
        }
        const int r0 = mt * 16 + g, r1 = r0 + 8, c0 = nt * 8 + 2 * lc, c1 = c0 + 1;
        const int e0 = r0 * NHH + (NHH - 1), e1 = r1 * NHH + (NHH - 1);
        const float gr0 = gl_tok[r0], gr1 = gl_tok[r1], gc0 = gl[c0], gc1 = gl[c1];
        sm_A_tmp[r0 * S_L1 + c0] = (c0 <= e0) ? acc[0] * __expf(gr0 - gc0) : 0.f;
        sm_A_tmp[r0 * S_L1 + c1] = (c1 <= e0) ? acc[1] * __expf(gr0 - gc1) : 0.f;
        sm_A_tmp[r1 * S_L1 + c0] = (c0 <= e1) ? acc[2] * __expf(gr1 - gc0) : 0.f;
        sm_A_tmp[r1 * S_L1 + c1] = (c1 <= e1) ? acc[3] * __expf(gr1 - gc1) : 0.f;
    }
    __syncthreads();
    for (int idx = tid; idx < GDP_GC * GDP_GU; idx += 256) {
        const int r = idx / GDP_GU, col = idx - r * GDP_GU;
        dst[GDP_OFF_M + idx] = sm_A_tmp[r * S_L1 + col];
    }
    __syncthreads();

    // 1b. Compute strictly-lower L[96][96] = lower(diag(b) exp_diff (K @ K^T)) into sm_L
    // Upper tiles zeroed; lower 16x8 tiles computed with TF32 MMA!
    for (int tile = warp; tile < 6 * 12; tile += 8) {
        const int mt = tile / 12, nt = tile % 12;
        if (nt * 8 >= (mt + 1) * 16) {
            const int r0 = mt * 16 + g, r1 = r0 + 8, c0 = nt * 8 + 2 * lc;
            sm_L[r0 * S_L1 + c0] = 0.f; sm_L[r0 * S_L1 + c0 + 1] = 0.f;
            sm_L[r1 * S_L1 + c0] = 0.f; sm_L[r1 * S_L1 + c0 + 1] = 0.f;
            continue;
        }
        float acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int kk = 0; kk < GK / 8; kk++) {
            const int k0 = kk * 8;
            const uint32_t a0 = f2tf32(sm_K[(mt * 16 + g)     * S_K1 + k0 + lc]);
            const uint32_t a1 = f2tf32(sm_K[(mt * 16 + g + 8) * S_K1 + k0 + lc]);
            const uint32_t a2 = f2tf32(sm_K[(mt * 16 + g)     * S_K1 + k0 + lc + 4]);
            const uint32_t a3 = f2tf32(sm_K[(mt * 16 + g + 8) * S_K1 + k0 + lc + 4]);
            const uint32_t b0 = f2tf32(sm_K[(nt * 8 + g) * S_K1 + k0 + lc]);
            const uint32_t b1 = f2tf32(sm_K[(nt * 8 + g) * S_K1 + k0 + lc + 4]);
            mma_tf32(acc, a0, a1, a2, a3, b0, b1);
        }
        const int r0 = mt * 16 + g, r1 = r0 + 8, c0 = nt * 8 + 2 * lc, c1 = c0 + 1;
        const float gr0 = gl[r0], gr1 = gl[r1], gc0 = gl[c0], gc1 = gl[c1];
        const float b0r = be[r0], b1r = be[r1];
        sm_L[r0 * S_L1 + c0] = (c0 < r0) ? acc[0] * __expf(gr0 - gc0) * b0r : 0.f;
        sm_L[r0 * S_L1 + c1] = (c1 < r0) ? acc[1] * __expf(gr0 - gc1) * b0r : 0.f;
        sm_L[r1 * S_L1 + c0] = (c0 < r1) ? acc[2] * __expf(gr1 - gc0) * b1r : 0.f;
        sm_L[r1 * S_L1 + c1] = (c1 < r1) ? acc[3] * __expf(gr1 - gc1) * b1r : 0.f;
    }
    __syncthreads();

    // 1c. Invert the six 16x16 diagonal blocks of (I + L) IN PLACE inside sm_L (warps 0..5, lane = column 0..15)
    if (warp < 6) {
        const int b0 = warp * 16;
        float x[16];
#pragma unroll
        for (int r = 0; r < 16; r++) x[r] = (r == lane) ? 1.f : 0.f;
        if (lane < 16) {
            for (int l = lane; l < 15; l++) {
                const float xl = x[l];
                for (int r = l + 1; r < 16; r++) x[r] -= sm_L[(b0 + r) * S_L1 + (b0 + l)] * xl;
            }
        }
        __syncwarp();
        if (lane < 16) {
#pragma unroll
            for (int r = 0; r < 16; r++) sm_L[(b0 + r) * S_L1 + (b0 + lane)] = (r < lane) ? 0.f : x[r];
        }
    }
    __syncthreads();

    // 2 & 3. Reload A into sm_A [0..32*97), then process 3 panels of 64 columns: p=0 (W[:,0:64]), p=1 (W[:,64:128]), p=2 (U~[:,0:64])
    float* sm_A    = sm;
    float* sm_Xsub = sm_A + GDP_GC * S_L1;
    float* sm_Ksub = sm_Xsub + GDP_GU * S_X1;
    for (int idx = tid; idx < GDP_GC * GDP_GU; idx += 256) {
        const int r = idx / GDP_GU, col = idx - r * GDP_GU;
        sm_A[r * S_L1 + col] = dst[GDP_OFF_M + idx];
    }
    __syncthreads();

    for (int p = 0; p < 3; p++) {
        // Fill RHS into sm_Xsub[96][64]
        for (int idx = tid; idx < GDP_GU * 64; idx += 256) {
            const int u = idx >> 6, d = idx & 63;
            const int i = u / NHH, j = u - i * NHH;
            float val = 0.f;
            if (i < n) {
                if (p < 2) val = bg[u] * co[(size_t)(t0 + i) * CC + ko + j * GK + p * 64 + d];
                else       val = be[u] * co[(size_t)(t0 + i) * CC + vo + j * GV + d];
            }
            sm_Xsub[u * S_X1 + d] = val;
        }
        __syncthreads();

        // Blocked forward substitution on the 64 columns of sm_Xsub (warp owns columns [warp*8 .. warp*8+7])
        const int wcol = warp * 8;
        for (int b = 0; b < 6; b++) {
            const int r0 = b * 16;
            if (b > 0) {
                float acc[4] = {
                    -sm_Xsub[(r0 + g)     * S_X1 + wcol + 2 * lc],
                    -sm_Xsub[(r0 + g)     * S_X1 + wcol + 2 * lc + 1],
                    -sm_Xsub[(r0 + g + 8) * S_X1 + wcol + 2 * lc],
                    -sm_Xsub[(r0 + g + 8) * S_X1 + wcol + 2 * lc + 1],
                };
                for (int kk = 0; kk < b * 2; kk++) {
                    const int k0 = kk * 8;
                    const uint32_t a0 = f2tf32(sm_L[(r0 + g)     * S_L1 + k0 + lc]);
                    const uint32_t a1 = f2tf32(sm_L[(r0 + g + 8) * S_L1 + k0 + lc]);
                    const uint32_t a2 = f2tf32(sm_L[(r0 + g)     * S_L1 + k0 + lc + 4]);
                    const uint32_t a3 = f2tf32(sm_L[(r0 + g + 8) * S_L1 + k0 + lc + 4]);
                    const uint32_t b0 = f2tf32(sm_Xsub[(k0 + lc)     * S_X1 + wcol + g]);
                    const uint32_t b1 = f2tf32(sm_Xsub[(k0 + lc + 4) * S_X1 + wcol + g]);
                    mma_tf32(acc, a0, a1, a2, a3, b0, b1);
                }
                sm_Xsub[(r0 + g)     * S_X1 + wcol + 2 * lc]     = -acc[0];
                sm_Xsub[(r0 + g)     * S_X1 + wcol + 2 * lc + 1] = -acc[1];
                sm_Xsub[(r0 + g + 8) * S_X1 + wcol + 2 * lc]     = -acc[2];
                sm_Xsub[(r0 + g + 8) * S_X1 + wcol + 2 * lc + 1] = -acc[3];
                __syncwarp();
            }
            float sol[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int kk = 0; kk < 2; kk++) {
                const int k0 = r0 + kk * 8;
                const uint32_t a0 = f2tf32(sm_L[(r0 + g)     * S_L1 + k0 + lc]);
                const uint32_t a1 = f2tf32(sm_L[(r0 + g + 8) * S_L1 + k0 + lc]);
                const uint32_t a2 = f2tf32(sm_L[(r0 + g)     * S_L1 + k0 + lc + 4]);
                const uint32_t a3 = f2tf32(sm_L[(r0 + g + 8) * S_L1 + k0 + lc + 4]);
                const uint32_t b0 = f2tf32(sm_Xsub[(k0 + lc)     * S_X1 + wcol + g]);
                const uint32_t b1 = f2tf32(sm_Xsub[(k0 + lc + 4) * S_X1 + wcol + g]);
                mma_tf32(sol, a0, a1, a2, a3, b0, b1);
            }
            sm_Xsub[(r0 + g)     * S_X1 + wcol + 2 * lc]     = sol[0];
            sm_Xsub[(r0 + g)     * S_X1 + wcol + 2 * lc + 1] = sol[1];
            sm_Xsub[(r0 + g + 8) * S_X1 + wcol + 2 * lc]     = sol[2];
            sm_Xsub[(r0 + g + 8) * S_X1 + wcol + 2 * lc + 1] = sol[3];
            __syncwarp();
        }
        __syncthreads();

        // 3a. P[:, p*64..+64] = diag(g) (qs Q) - A @ X_sub (p<2), or O~[:, 0..64] = A @ X_sub (p==2)
        for (int mt = 0; mt < 2; mt++) {
            float acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int kk = 0; kk < GDP_GU / 8; kk++) {
                const int k0 = kk * 8;
                const uint32_t a0 = f2tf32(sm_A[(mt * 16 + g)     * S_L1 + k0 + lc]);
                const uint32_t a1 = f2tf32(sm_A[(mt * 16 + g + 8) * S_L1 + k0 + lc]);
                const uint32_t a2 = f2tf32(sm_A[(mt * 16 + g)     * S_L1 + k0 + lc + 4]);
                const uint32_t a3 = f2tf32(sm_A[(mt * 16 + g + 8) * S_L1 + k0 + lc + 4]);
                const uint32_t b0 = f2tf32(sm_Xsub[(k0 + lc)     * S_X1 + wcol + g]);
                const uint32_t b1 = f2tf32(sm_Xsub[(k0 + lc + 4) * S_X1 + wcol + g]);
                mma_tf32(acc, a0, a1, a2, a3, b0, b1);
            }
            const int r0 = mt * 16 + g, r1 = r0 + 8, c0 = wcol + 2 * lc, c1 = c0 + 1;
            if (p < 2) {
                const float g0 = g_tok[r0], g1 = g_tok[r1];
                const float q00 = (r0 < n) ? (qs * co[(size_t)(t0 + r0) * CC + qo + p * 64 + c0]) : 0.f;
                const float q01 = (r0 < n) ? (qs * co[(size_t)(t0 + r0) * CC + qo + p * 64 + c1]) : 0.f;
                const float q10 = (r1 < n) ? (qs * co[(size_t)(t0 + r1) * CC + qo + p * 64 + c0]) : 0.f;
                const float q11 = (r1 < n) ? (qs * co[(size_t)(t0 + r1) * CC + qo + p * 64 + c1]) : 0.f;
                dst[GDP_OFF_P + r0 * GK + p * 64 + c0] = g0 * q00 - acc[0];
                dst[GDP_OFF_P + r0 * GK + p * 64 + c1] = g0 * q01 - acc[1];
                dst[GDP_OFF_P + r1 * GK + p * 64 + c0] = g1 * q10 - acc[2];
                dst[GDP_OFF_P + r1 * GK + p * 64 + c1] = g1 * q11 - acc[3];
            } else {
                dst[GDP_OFF_O + r0 * GV + c0] = acc[0];
                dst[GDP_OFF_O + r0 * GV + c1] = acc[1];
                dst[GDP_OFF_O + r1 * GV + c0] = acc[2];
                dst[GDP_OFF_O + r1 * GV + c1] = acc[3];
            }
        }

        // 3b. M[:, p*64..+64] = -K'^T @ X_sub (p<2), or N[:, 0..64] = +K'^T @ X_sub (p==2)
        // Warp `warp` owns row tile `mt = warp` (16 rows of K'^T) across all 8 column tiles `nt = 0..7` (64 cols).
        float m_acc[8][4] = {};
        const int mt = warp;
        for (int u0 = 0; u0 < GDP_GU; u0 += 16) {
            for (int idx = tid; idx < 16 * GK; idx += 256) {
                const int du = idx >> 7, d = idx & 127;
                const int u = u0 + du;
                const int i = u / NHH, j = u - i * NHH;
                sm_Ksub[du * S_K1 + d] = (i < n) ? (kf[u] * co[(size_t)(t0 + i) * CC + ko + j * GK + d]) : 0.f;
            }
            __syncthreads();
#pragma unroll
            for (int kk = 0; kk < 2; kk++) {
                const int du0 = kk * 8;
                const uint32_t a0 = f2tf32(sm_Ksub[(du0 + lc)     * S_K1 + mt * 16 + g]);
                const uint32_t a1 = f2tf32(sm_Ksub[(du0 + lc)     * S_K1 + mt * 16 + g + 8]);
                const uint32_t a2 = f2tf32(sm_Ksub[(du0 + lc + 4) * S_K1 + mt * 16 + g]);
                const uint32_t a3 = f2tf32(sm_Ksub[(du0 + lc + 4) * S_K1 + mt * 16 + g + 8]);
#pragma unroll
                for (int nt = 0; nt < 8; nt++) {
                    const uint32_t b0 = f2tf32(sm_Xsub[(u0 + du0 + lc)     * S_X1 + nt * 8 + g]);
                    const uint32_t b1 = f2tf32(sm_Xsub[(u0 + du0 + lc + 4) * S_X1 + nt * 8 + g]);
                    mma_tf32(m_acc[nt], a0, a1, a2, a3, b0, b1);
                }
            }
            __syncthreads();
        }
        const int r0 = mt * 16 + g, r1 = r0 + 8;
        if (p < 2) {
#pragma unroll
            for (int nt = 0; nt < 8; nt++) {
                const int c0 = p * 64 + nt * 8 + 2 * lc;
                dst[GDP_OFF_M + r0 * GK + c0]     = -m_acc[nt][0];
                dst[GDP_OFF_M + r0 * GK + c0 + 1] = -m_acc[nt][1];
                dst[GDP_OFF_M + r1 * GK + c0]     = -m_acc[nt][2];
                dst[GDP_OFF_M + r1 * GK + c0 + 1] = -m_acc[nt][3];
            }
        } else {
#pragma unroll
            for (int nt = 0; nt < 8; nt++) {
                const int c0 = nt * 8 + 2 * lc;
                dst[GDP_OFF_N + r0 * GV + c0]     = m_acc[nt][0];
                dst[GDP_OFF_N + r0 * GV + c0 + 1] = m_acc[nt][1];
                dst[GDP_OFF_N + r1 * GV + c0]     = m_acc[nt][2];
                dst[GDP_OFF_N + r1 * GV + c0 + 1] = m_acc[nt][3];
            }
        }
    }
}

// Sequential chunk scan per (head h, VS=16 value rows): 10 warps (320 threads).
// Warps 0..7 update S^T[128][16] in exact FP32 + TF32 MMA; warps 8..9 compute O[32][16] in parallel!
__global__ void __launch_bounds__(320) gdp_chunk_scan_k(const float* __restrict__ ws, int gh, int nc, int T_rem,
                                                        float* __restrict__ S, float* __restrict__ o) {
    constexpr int VS = 16;
    __shared__ float sm_S[2][VS * S_K1];  // double-buffered S tile [16][129] = 16.5 KiB
    const int h = blockIdx.x >> 2, vs = blockIdx.x & 3;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, lc = lane & 3;
    const bool is_out = warp >= 8;
    const int mt = is_out ? (warp - 8) : warp;
    float* Sp = S + ((size_t)h * GV + vs * VS) * GK;

    float s_reg[2][4];  // exact FP32 recurrent state for warps 0..7 (2 col tiles of 8 value rows x 16 key rows)
    if (!is_out) {
#pragma unroll
        for (int nt = 0; nt < 2; nt++) {
            const int v0 = nt * 8 + 2 * lc, v1 = v0 + 1, k0 = mt * 16 + g, k1 = k0 + 8;
            s_reg[nt][0] = Sp[v0 * GK + k0];
            s_reg[nt][1] = Sp[v1 * GK + k0];
            s_reg[nt][2] = Sp[v0 * GK + k1];
            s_reg[nt][3] = Sp[v1 * GK + k1];
            sm_S[0][v0 * S_K1 + k0] = s_reg[nt][0];
            sm_S[0][v1 * S_K1 + k0] = s_reg[nt][1];
            sm_S[0][v0 * S_K1 + k1] = s_reg[nt][2];
            sm_S[0][v1 * S_K1 + k1] = s_reg[nt][3];
        }
    }
    __syncthreads();

    for (int c = 0; c < nc; c++) {
        const float* src = ws + ((size_t)c * gh + h) * GDP_CH_FLOATS;
        const float* cur_S = sm_S[c & 1];
        float* nxt_S = sm_S[(c + 1) & 1];
        if (!is_out) {
            const float gC = src[GDP_OFF_G];
            const float* Mp = src + GDP_OFF_M;
            const float* Np = src + GDP_OFF_N;
            float r[2][4];
#pragma unroll
            for (int nt = 0; nt < 2; nt++) {
                const int v0 = vs * VS + nt * 8 + 2 * lc, v1 = v0 + 1, k0 = mt * 16 + g, k1 = k0 + 8;
                r[nt][0] = fmaf(gC, s_reg[nt][0], Np[k0 * GV + v0]);
                r[nt][1] = fmaf(gC, s_reg[nt][1], Np[k0 * GV + v1]);
                r[nt][2] = fmaf(gC, s_reg[nt][2], Np[k1 * GV + v0]);
                r[nt][3] = fmaf(gC, s_reg[nt][3], Np[k1 * GV + v1]);
            }
            for (int kk = 0; kk < GK / 8; kk++) {
                const int k0 = kk * 8;
                const uint32_t a0 = f2tf32(Mp[(mt * 16 + g)     * GK + k0 + lc]);
                const uint32_t a1 = f2tf32(Mp[(mt * 16 + g + 8) * GK + k0 + lc]);
                const uint32_t a2 = f2tf32(Mp[(mt * 16 + g)     * GK + k0 + lc + 4]);
                const uint32_t a3 = f2tf32(Mp[(mt * 16 + g + 8) * GK + k0 + lc + 4]);
#pragma unroll
                for (int nt = 0; nt < 2; nt++) {
                    const uint32_t b0 = f2tf32(cur_S[(nt * 8 + g) * S_K1 + k0 + lc]);
                    const uint32_t b1 = f2tf32(cur_S[(nt * 8 + g) * S_K1 + k0 + lc + 4]);
                    mma_tf32(r[nt], a0, a1, a2, a3, b0, b1);
                }
            }
#pragma unroll
            for (int nt = 0; nt < 2; nt++) {
                const int v0 = nt * 8 + 2 * lc, v1 = v0 + 1, k0 = mt * 16 + g, k1 = k0 + 8;
                s_reg[nt][0] = r[nt][0]; s_reg[nt][1] = r[nt][1]; s_reg[nt][2] = r[nt][2]; s_reg[nt][3] = r[nt][3];
                nxt_S[v0 * S_K1 + k0] = r[nt][0];
                nxt_S[v1 * S_K1 + k0] = r[nt][1];
                nxt_S[v0 * S_K1 + k1] = r[nt][2];
                nxt_S[v1 * S_K1 + k1] = r[nt][3];
            }
        } else {
            const float* Pp = src + GDP_OFF_P;
            const float* Op = src + GDP_OFF_O;
            float r[2][4];
#pragma unroll
            for (int nt = 0; nt < 2; nt++) {
                const int v0 = vs * VS + nt * 8 + 2 * lc, v1 = v0 + 1, row0 = mt * 16 + g, row1 = row0 + 8;
                r[nt][0] = Op[row0 * GV + v0];
                r[nt][1] = Op[row0 * GV + v1];
                r[nt][2] = Op[row1 * GV + v0];
                r[nt][3] = Op[row1 * GV + v1];
            }
            for (int kk = 0; kk < GK / 8; kk++) {
                const int k0 = kk * 8;
                const uint32_t a0 = f2tf32(Pp[(mt * 16 + g)     * GK + k0 + lc]);
                const uint32_t a1 = f2tf32(Pp[(mt * 16 + g + 8) * GK + k0 + lc]);
                const uint32_t a2 = f2tf32(Pp[(mt * 16 + g)     * GK + k0 + lc + 4]);
                const uint32_t a3 = f2tf32(Pp[(mt * 16 + g + 8) * GK + k0 + lc + 4]);
#pragma unroll
                for (int nt = 0; nt < 2; nt++) {
                    const uint32_t b0 = f2tf32(cur_S[(nt * 8 + g) * S_K1 + k0 + lc]);
                    const uint32_t b1 = f2tf32(cur_S[(nt * 8 + g) * S_K1 + k0 + lc + 4]);
                    mma_tf32(r[nt], a0, a1, a2, a3, b0, b1);
                }
            }
            const int t0 = c * GDP_GC + mt * 16 + g, t1 = t0 + 8;
#pragma unroll
            for (int nt = 0; nt < 2; nt++) {
                const int v0 = vs * VS + nt * 8 + 2 * lc, v1 = v0 + 1;
                if (t0 < T_rem) {
                    o[((size_t)t0 * gh + h) * GV + v0] = r[nt][0];
                    o[((size_t)t0 * gh + h) * GV + v1] = r[nt][1];
                }
                if (t1 < T_rem) {
                    o[((size_t)t1 * gh + h) * GV + v0] = r[nt][2];
                    o[((size_t)t1 * gh + h) * GV + v1] = r[nt][3];
                }
            }
        }
        __syncthreads();
    }

    if (!is_out) {
#pragma unroll
        for (int nt = 0; nt < 2; nt++) {
            const int v0 = nt * 8 + 2 * lc, v1 = v0 + 1, k0 = mt * 16 + g, k1 = k0 + 8;
            Sp[v0 * GK + k0] = s_reg[nt][0];
            Sp[v1 * GK + k0] = s_reg[nt][1];
            Sp[v0 * GK + k1] = s_reg[nt][2];
            Sp[v1 * GK + k1] = s_reg[nt][3];
        }
    }
}
}  // namespace

size_t gdp_chunk_ws_bytes(int T, int gh) {
    const int nc = std::min(GDP_SUBC, (std::max(1, T) + GDP_GC - 1) / GDP_GC);
    return (size_t)nc * (size_t)gh * GDP_CH_FLOATS * sizeof(float);
}

void k_gdp_scan_chunk(const float* co, const float* ldec, const float* beta, float* S, int T, int gh, float* o,
                      void* ws, size_t ws_bytes, cudaStream_t st) {
    static std::atomic<unsigned> sm_ready{0u};
    int dev = 0;
    cudaGetDevice(&dev);
    const unsigned bit = 1u << (dev & 31);
    if (!(sm_ready.load(std::memory_order_acquire) & bit)) {
        cudaFuncSetAttribute(gdp_chunk_prep_k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)GDP_PREP_SMEM);
        sm_ready.fetch_or(bit, std::memory_order_release);
    }
    const int CC = gh * GK + gh * NHH * GK + gh * NHH * GV;
    const size_t per_ch = (size_t)gh * GDP_CH_FLOATS * sizeof(float);
    const int max_c = std::max(1, std::min(GDP_SUBC, (int)(ws_bytes / per_ch)));
    const int sub_T = max_c * GDP_GC;
    float* wsf = static_cast<float*>(ws);
    for (int t0 = 0; t0 < T; t0 += sub_T) {
        const int tn = std::min(sub_T, T - t0);
        const int nc = (tn + GDP_GC - 1) / GDP_GC;
        gdp_chunk_prep_k<<<dim3(nc, gh), 256, GDP_PREP_SMEM, st>>>(
            co + (size_t)t0 * CC, CC, gh,
            ldec + (size_t)t0 * gh,
            beta + (size_t)t0 * gh * NHH,
            tn, wsf);
        gdp_chunk_scan_k<<<gh * 4, 320, 0, st>>>(wsf, gh, nc, tn, S, o + (size_t)t0 * gh * GV);
    }
}
// accept(a) < T - 1: recurrent state <- state after row a; conv window <- the CONVW-1 inputs ending at row a
__global__ void gdp_rollback_k(float* S, const float* __restrict__ srow, int a, size_t ns, float* cs, const float* __restrict__ cs_save,
                               const float* __restrict__ cin, int CC) {
    const size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i < ns) S[i] = srow[(size_t)a * ns + i];
    if (i < (size_t)CC) {
        for (int j = 0; j < CONVW - 1; j++) {
            const int tau = a - (CONVW - 2) + j;
            cs[(size_t)j * CC + i] = tau >= 0 ? cin[(size_t)tau * CC + i] : cs_save[(size_t)(CONVW - 1 + tau) * CC + i];
        }
    }
}
// every GDP layer of a rank in one launch: blockIdx.y = layer, pointer table [5][ngdp] = S, srow, cs, cs_save, cin
__global__ void gdp_rollback_all_k(float* const* __restrict__ tab, int ngdp, int a, size_t ns, int CC) {
    const int l = blockIdx.y;
    float* S = tab[l];
    const float* srow = tab[ngdp + l];
    float* cs = tab[2 * ngdp + l];
    const float* cs_save = tab[3 * ngdp + l];
    const float* cin = tab[4 * ngdp + l];
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < ns || i < (size_t)CC; i += (size_t)gridDim.x * blockDim.x) {
        if (i < ns) S[i] = srow[(size_t)a * ns + i];
        if (i < (size_t)CC) {
            for (int j = 0; j < CONVW - 1; j++) {
                const int tau = a - (CONVW - 2) + j;
                cs[(size_t)j * CC + i] = tau >= 0 ? cin[(size_t)tau * CC + i] : cs_save[(size_t)(CONVW - 1 + tau) * CC + i];
            }
        }
    }
}
void k_gdp_rollback_all(float* const* tab, int ngdp, int a, int gh, cudaStream_t st) {
    const int CC = gh * GK + gh * NHH * GK + gh * NHH * GV;
    const size_t ns = (size_t)gh * GV * GK;
    gdp_rollback_all_k<<<dim3(64, ngdp), 256, 0, st>>>(tab, ngdp, a, ns, CC);
}
void k_gdp_rollback(float* S, const float* srow, int a, int gh, float* cs, const float* cs_save, const float* cin, cudaStream_t st) {
    const int CC = gh * GK + gh * NHH * GK + gh * NHH * GV;
    const size_t ns = (size_t)gh * GV * GK;
    gdp_rollback_k<<<(unsigned)((std::max(ns, (size_t)CC) + 255) / 256), 256, 0, st>>>(S, srow, a, ns, cs, cs_save, cin, CC);
}
// y = groupRMS(o * silu(z)) * w, group = GV per head (loops warps when gh > 32, e.g. TP=1 gh=40)
__global__ void gdp_out_k(const float* __restrict__ o, const float* __restrict__ qkvz, int ld, int zoff, const bf16* __restrict__ w,
                          int gh, bf16* __restrict__ y) {
    const int t = blockIdx.x, l = threadIdx.x & 31, nw = blockDim.x >> 5;
    for (int h = threadIdx.x >> 5; h < gh; h += nw) {
        float a[2], ss = 0.f;
#pragma unroll
        for (int i = 0; i < 2; i++) {
            const int d = l + 32 * i;
            const float z = qkvz[(size_t)t * ld + zoff + h * GV + d];
            a[i] = o[((size_t)t * gh + h) * GV + d] * siluf(z);
            ss += a[i] * a[i];
        }
        ss = warp_sum(ss);
        const float inv = rsqrtf(ss / GV + EPS);
#pragma unroll
        for (int i = 0; i < 2; i++) {
            const int d = l + 32 * i;
            y[(size_t)t * gh * GV + h * GV + d] = __float2bfloat16(a[i] * inv * __bfloat162float(w[h * GV + d]));
        }
    }
}
void k_gdp_out(const float* o, const float* qkvz, int ldq, const bf16* onorm, int T, int gh, bf16* y, cudaStream_t st) {
    const int CC = gh * GK + gh * NHH * GK + gh * NHH * GV;
    const int nth = std::min(32 * gh, 1024);
    gdp_out_k<<<T, nth, 0, st>>>(o, qkvz, ldq, CC, onorm, gh, y);
}

// ---- sparse MQA (NoPE, 1 KV head, HD 256) ----
__global__ void kv_append_k(const float* __restrict__ qkv, int ld, int koff, int T, bf16* kc, bf16* vc, int pos0, const int* dpos) {
    if (dpos) pos0 = *dpos;
    const int t = blockIdx.x, d = threadIdx.x;
    kc[(size_t)(pos0 + t) * HD + d] = __float2bfloat16(qkv[(size_t)t * ld + koff + d]);
    vc[(size_t)(pos0 + t) * HD + d] = __float2bfloat16(qkv[(size_t)t * ld + koff + HD + d]);
}
// one CTA per (query t, head h); 256 threads; keys: dense causal (sel == null) or the ITOPK selected positions
__global__ void __launch_bounds__(256) mqa_k(const float* __restrict__ qkv, int ld, int hq, const bf16* __restrict__ kc,
                                             const bf16* __restrict__ vc, int pos0, const int* dpos, const int* __restrict__ sel, bf16* __restrict__ out) {
    if (dpos) pos0 = *dpos;
    extern __shared__ float sm[];  // [HD] q, [ITOPK] scores, [32] red
    float* qs = sm;
    float* sc = sm + HD;
    float* red = sc + ITOPK;
    const int t = blockIdx.x / hq, h = blockIdx.x - t * hq;
    const int p = pos0 + t;
    const int nk = sel ? ITOPK : p + 1;
    qs[threadIdx.x] = qkv[(size_t)t * ld + h * HD + threadIdx.x];
    __syncthreads();
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
    float mx = -FLT_MAX;
    for (int i = w; i < nk; i += 8) {  // warp per key
        const int s = sel ? sel[(size_t)t * ITOPK + i] : i;
        float d = 0.f;
        if (s >= 0) {
            const bf16* kr = kc + (size_t)s * HD;
#pragma unroll
            for (int j = 0; j < HD / 32; j++) d += qs[l + 32 * j] * __bfloat162float(kr[l + 32 * j]);
            d = warp_sum(d) * 0.0625f;  // HD^-0.5
        } else {
            d = -FLT_MAX;
        }
        if (l == 0) sc[i] = d;
        mx = fmaxf(mx, d);
    }
    if (l == 0) red[w] = mx;
    __syncthreads();
    mx = red[0];
    for (int i = 1; i < 8; i++) mx = fmaxf(mx, red[i]);
    __syncthreads();
    float sum = 0.f;
    for (int i = threadIdx.x; i < nk; i += 256) {
        const float e = sc[i] == -FLT_MAX ? 0.f : __expf(sc[i] - mx);
        sc[i] = e;
        sum += e;
    }
    sum = block_sum<256>(sum, red);
    const float inv = 1.f / sum;
    float acc = 0.f;
    for (int i = 0; i < nk; i++) {
        const int s = sel ? sel[(size_t)t * ITOPK + i] : i;
        if (s >= 0) acc += sc[i] * __bfloat162float(vc[(size_t)s * HD + threadIdx.x]);
    }
    out[(size_t)t * hq * HD + h * HD + threadIdx.x] = __float2bfloat16(acc * inv);
}
void k_mqa_attn(const float* qkv, int ld, int T, int hq, bf16* kc, bf16* vc, int pos0, const int* dpos, const int* sel, bf16* out, cudaStream_t st) {
    kv_append_k<<<T, HD, 0, st>>>(qkv, ld, hq * HD, T, kc, vc, pos0, dpos);
    const size_t smem = (HD + ITOPK + 32) * sizeof(float);
    mqa_k<<<T * hq, 256, smem, st>>>(qkv, ld, hq, kc, vc, pos0, dpos, sel, out);
}

// ---- DSA lightning indexer ----
// kw [T][IHD + IH]: key -> LayerNorm(w, b) -> BF16 cache row; head weights scaled by IHD^-0.5 * IH^-0.5
__global__ void indexer_keys_k(const float* __restrict__ kw, int ldk, const bf16* __restrict__ w, const bf16* __restrict__ b, bf16* ikc,
                               int pos0, const int* dpos, float* wts) {
    if (dpos) pos0 = *dpos;
    const int t = blockIdx.x, l = threadIdx.x;  // 32 threads
    const float* r = kw + (size_t)t * ldk;
    float a[4], s = 0.f;
#pragma unroll
    for (int i = 0; i < 4; i++) { a[i] = r[l + 32 * i]; s += a[i]; }
    const float mean = warp_sum(s) / IHD;
    float v = 0.f;
#pragma unroll
    for (int i = 0; i < 4; i++) { a[i] -= mean; v += a[i] * a[i]; }
    const float inv = rsqrtf(warp_sum(v) / IHD + IEPS);
#pragma unroll
    for (int i = 0; i < 4; i++) {
        const int d = l + 32 * i;
        ikc[(size_t)(pos0 + t) * IHD + d] = __float2bfloat16(a[i] * inv * __bfloat162float(w[d]) + __bfloat162float(b[d]));
    }
    if (l < IH) wts[(size_t)t * IH + l] = r[IHD + l] * (rsqrtf((float)IHD) * rsqrtf((float)IH));
}
void k_indexer_keys(const float* kw, int ldk, const bf16* knw, const bf16* knb, int T, bf16* ikc, int pos0, const int* dpos, float* wts, cudaStream_t st) {
    indexer_keys_k<<<T, 32, 0, st>>>(kw, ldk, knw, knb, ikc, pos0, dpos, wts);
}
__global__ void layernorm_bf_k(const bf16* __restrict__ x, const bf16* __restrict__ w, const bf16* __restrict__ b, int n, float eps, bf16* out) {
    __shared__ float sh[32];
    const int t = blockIdx.x;
    const bf16* r = x + (size_t)t * n;
    float s = 0.f;
    for (int i = threadIdx.x; i < n; i += 512) s += __bfloat162float(r[i]);
    const float mean = block_sum<512>(s, sh) / n;
    float v = 0.f;
    for (int i = threadIdx.x; i < n; i += 512) { const float a = __bfloat162float(r[i]) - mean; v += a * a; }
    const float inv = rsqrtf(block_sum<512>(v, sh) / n + eps);
    for (int i = threadIdx.x; i < n; i += 512)
        out[(size_t)t * n + i] = __float2bfloat16((__bfloat162float(r[i]) - mean) * inv * __bfloat162float(w[i]) + __bfloat162float(b[i]));
}
void k_layernorm_bf(const bf16* x, const bf16* w, const bf16* b, int T, int n, float eps, bf16* out, cudaStream_t st) {
    layernorm_bf_k<<<T, 512, 0, st>>>(x, w, b, n, eps, out);
}
// scores[t][s] = sum_h wts[t][h] * relu(q[t][h] . k[s]) for s <= p, else -inf (one warp per (t, s))
__global__ void indexer_scores_k(const float* __restrict__ iq, const float* __restrict__ wts, const bf16* __restrict__ ikc, int T,
                                 int pos0, int L, const int* dpos, float* __restrict__ sc) {
    if (dpos) { pos0 = *dpos; L = pos0 + T; }
    const size_t gw = (blockIdx.x * (size_t)blockDim.x + threadIdx.x) >> 5;
    const int l = threadIdx.x & 31;
    if (gw >= (size_t)T * L) return;
    const int t = (int)(gw / L), s = (int)(gw - (size_t)t * L);  // row stride L (live L in graph mode, T == 1)
    if (s > pos0 + t) { if (l == 0) sc[gw] = -FLT_MAX; return; }
    float kk[4];
#pragma unroll
    for (int i = 0; i < 4; i++) kk[i] = __bfloat162float(ikc[(size_t)s * IHD + l + 32 * i]);
    float tot = 0.f;
    for (int h = 0; h < IH; h++) {
        const float* q = iq + ((size_t)t * IH + h) * IHD;
        float d = 0.f;
#pragma unroll
        for (int i = 0; i < 4; i++) d += q[l + 32 * i] * kk[i];
        d = warp_sum(d);
        tot += wts[(size_t)t * IH + h] * fmaxf(d, 0.f);
    }
    if (l == 0) sc[gw] = tot;
}
__device__ __forceinline__ unsigned fkey(float f) {  // order-preserving float -> uint
    const unsigned u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
// exact top-ITOPK per row by 4-pass radix select over the order-preserving keys; one CTA (1024 threads) per row
__global__ void __launch_bounds__(1024) topk_rows_k(const float* __restrict__ sc, int L, const int* dpos, int T, int* __restrict__ sel) {
    if (dpos) L = *dpos + T;
    __shared__ unsigned hist[256];
    __shared__ unsigned prefix_s, need_s, cnt_gt, cnt_eq;
    const int t = blockIdx.x;
    const float* r = sc + (size_t)t * L;
    unsigned prefix = 0, need = ITOPK;
    for (int pass = 0; pass < 4; pass++) {
        const int shift = 24 - 8 * pass;
        for (int i = threadIdx.x; i < 256; i += 1024) hist[i] = 0;
        __syncthreads();
        const unsigned maskhi = pass == 0 ? 0u : (0xffffffffu << (32 - 8 * pass));
        for (int i = threadIdx.x; i < L; i += 1024) {
            const unsigned k = fkey(r[i]);
            if ((k & maskhi) == (prefix & maskhi)) atomicAdd(&hist[(k >> shift) & 255], 1u);
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            unsigned acc = 0;
            int b = 255;
            for (; b > 0; b--) {
                if (acc + hist[b] >= need) break;
                acc += hist[b];
            }
            prefix_s = prefix | ((unsigned)b << shift);
            need_s = need - acc;
        }
        __syncthreads();
        prefix = prefix_s;
        need = need_s;
    }
    // prefix = exact key of the ITOPK-th largest; take all > prefix and the first 'need' == prefix
    if (threadIdx.x == 0) { cnt_gt = 0; cnt_eq = 0; }
    __syncthreads();
    const unsigned ngt = ITOPK - need;
    for (int i = threadIdx.x; i < L; i += 1024) {
        const unsigned k = fkey(r[i]);
        if (k > prefix) {
            const unsigned slot = atomicAdd(&cnt_gt, 1u);
            sel[(size_t)t * ITOPK + slot] = i;
        } else if (k == prefix) {
            const unsigned slot = atomicAdd(&cnt_eq, 1u);
            if (slot < need) sel[(size_t)t * ITOPK + ngt + slot] = r[i] == -FLT_MAX ? -1 : i;
        }
    }
}
void k_indexer_select(const float* iq, const float* wts, const bf16* ikc, int T, int pos0, const int* dpos, int Lmax, int* sel, float* scratch, cudaStream_t st) {
    // dpos != null (graph replay): the grid covers Lmax keys and the kernels read the live position
    const int L = dpos ? Lmax : pos0 + T;
    const size_t nw = (size_t)T * L;
    indexer_scores_k<<<(unsigned)((nw * 32 + 255) / 256), 256, 0, st>>>(iq, wts, ikc, T, pos0, L, dpos, scratch);
    topk_rows_k<<<T, 1024, 0, st>>>(scratch, L, dpos, T, sel);
}

// ---- MoE router: keys = logits + bias, top-10, weights = normalized sigmoid(logits) * routed_scale ----
// top-TOPK of (logit + bias) per row, one warp per row (16 experts per lane), ties to the lower index; weights =
// sigmoid(logit) of the picks, normalized, * RSCALE. steer (drafter only): experts without a VRAM slot rank after all
// resident ones (their logits are untouched).
__global__ void router_k(const float* __restrict__ lg, int ldl, const float* __restrict__ rb, const int* __restrict__ steer, int T, int* ids, float* wts) {
    const int t = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    if (t >= T) return;
    float v[NE / 32];
#pragma unroll
    for (int j = 0; j < NE / 32; j++) {
        const int i = j * 32 + lane;
        v[j] = lg[(size_t)t * ldl + i] + rb[i];
        if (steer && steer[i] < 0) v[j] -= 1e4f;
    }
    int pick[TOPK];
#pragma unroll
    for (int k = 0; k < TOPK; k++) {
        float best = -FLT_MAX;
        int bj = -1;
#pragma unroll
        for (int j = 0; j < NE / 32; j++) if (v[j] > best) { best = v[j]; bj = j; }
        int bix = bj >= 0 ? bj * 32 + lane : 0x7fffffff;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffff, best, o);
            const int oi = __shfl_xor_sync(0xffffffff, bix, o);
            if (ov > best || (ov == best && oi < bix)) { best = ov; bix = oi; }
        }
        pick[k] = bix;
#pragma unroll
        for (int j = 0; j < NE / 32; j++) if (bix == j * 32 + lane) v[j] = -FLT_MAX;
    }
    if (lane == 0) {
        float s[TOPK], tot = 0.f;
        for (int k = 0; k < TOPK; k++) { s[k] = 1.f / (1.f + expf(-lg[(size_t)t * ldl + pick[k]])); tot += s[k]; }
        for (int k = 0; k < TOPK; k++) { ids[t * TOPK + k] = pick[k]; wts[t * TOPK + k] = s[k] / tot * RSCALE; }
    }
}
void k_router(const float* logits, int ldl, const float* rbias, int T, int* ids, float* wts, cudaStream_t st, const int* steer) {
    router_k<<<(T * 32 + 255) / 256, 256, 0, st>>>(logits, ldl, rbias, steer, T, ids, wts);
}

// ---- elementwise ----
__global__ void crelu2_k(const float* __restrict__ x, size_t n, bf16* __restrict__ o) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        const float c = fmaxf(CLAMP * tanhf(x[i] * (1.f / CLAMP)), 0.f);
        o[i] = __float2bfloat16(c * c);
    }
}
void k_crelu2_bf(const float* x, int n, bf16* out, cudaStream_t st) {
    crelu2_k<<<min((n + 255) / 256, 4096), 256, 0, st>>>(x, (size_t)n, out);
}
__global__ void rms_bf_k(const float* __restrict__ x, const bf16* __restrict__ w, int n, float eps, bf16* o) {
    __shared__ float sh[32];
    const float* r = x + (size_t)blockIdx.x * n;
    float ss = 0.f;
    for (int i = threadIdx.x; i < n; i += 512) ss += r[i] * r[i];
    const float inv = rsqrtf(block_sum<512>(ss, sh) / n + eps);
    for (int i = threadIdx.x; i < n; i += 512) o[(size_t)blockIdx.x * n + i] = __float2bfloat16(r[i] * inv * __bfloat162float(w[i]));
}
void k_rms_bf(const float* x, const bf16* w, int T, int n, float eps, bf16* out, cudaStream_t st) {
    rms_bf_k<<<T, 512, 0, st>>>(x, w, n, eps, out);
}
__global__ void rms_b2b_k(const bf16* __restrict__ x, const bf16* __restrict__ w, int n, float eps, bf16* o) {
    __shared__ float sh[32];
    const bf16* r = x + (size_t)blockIdx.x * n;
    float ss = 0.f;
    for (int i = threadIdx.x; i < n; i += 512) { const float v = __bfloat162float(r[i]); ss += v * v; }
    const float inv = rsqrtf(block_sum<512>(ss, sh) / n + eps);
    for (int i = threadIdx.x; i < n; i += 512) o[(size_t)blockIdx.x * n + i] = __float2bfloat16(__bfloat162float(r[i]) * inv * __bfloat162float(w[i]));
}
void k_rms_b2b(const bf16* x, const bf16* w, int T, int n, float eps, bf16* out, cudaStream_t st) { rms_b2b_k<<<T, 512, 0, st>>>(x, w, n, eps, out); }
__global__ void add_f32_k(float* __restrict__ x, const float* __restrict__ y, size_t n) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) x[i] += y[i];
}
void k_add_f32(float* x, const float* y, size_t n, cudaStream_t st) { add_f32_k<<<(unsigned)std::min<size_t>((n + 255) / 256, 4096), 256, 0, st>>>(x, y, n); }
__global__ void f2bf_k(const float* __restrict__ x, size_t n, bf16* __restrict__ o) {
    const size_t n8 = n >> 3;
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n8; i += (size_t)gridDim.x * blockDim.x) {
        const float4 a = reinterpret_cast<const float4*>(x)[2 * i];
        const float4 b = reinterpret_cast<const float4*>(x)[2 * i + 1];
        __nv_bfloat162 h0 = __floats2bfloat162_rn(a.x, a.y), h1 = __floats2bfloat162_rn(a.z, a.w);
        __nv_bfloat162 h2 = __floats2bfloat162_rn(b.x, b.y), h3 = __floats2bfloat162_rn(b.z, b.w);
        reinterpret_cast<uint4*>(o)[i] = make_uint4(*reinterpret_cast<unsigned*>(&h0), *reinterpret_cast<unsigned*>(&h1),
                                                    *reinterpret_cast<unsigned*>(&h2), *reinterpret_cast<unsigned*>(&h3));
    }
    for (size_t i = n8 * 8 + blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
        o[i] = __float2bfloat16_rn(x[i]);
}
void k_f32_to_bf(const float* x, int n, bf16* out, cudaStream_t st) { f2bf_k<<<min((n / 8 + 255) / 256 + 1, 2048), 256, 0, st>>>(x, (size_t)n, out); }
__global__ void bf2f_k(const bf16* __restrict__ x, size_t n, float* __restrict__ o) {
    const size_t n8 = n >> 3;
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n8; i += (size_t)gridDim.x * blockDim.x) {
        const uint4 v = reinterpret_cast<const uint4*>(x)[i];
        reinterpret_cast<float4*>(o)[2 * i] = make_float4(__uint_as_float(v.x << 16), __uint_as_float(v.x & 0xffff0000u),
                                                          __uint_as_float(v.y << 16), __uint_as_float(v.y & 0xffff0000u));
        reinterpret_cast<float4*>(o)[2 * i + 1] = make_float4(__uint_as_float(v.z << 16), __uint_as_float(v.z & 0xffff0000u),
                                                              __uint_as_float(v.w << 16), __uint_as_float(v.w & 0xffff0000u));
    }
    for (size_t i = n8 * 8 + blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
        o[i] = __bfloat162float(x[i]);
}
void k_bf_to_f32(const bf16* x, int n, float* out, cudaStream_t st) { bf2f_k<<<min((n / 8 + 255) / 256 + 1, 2048), 256, 0, st>>>(x, (size_t)n, out); }
__global__ void argmax_k(const float* __restrict__ x, int n, int base, float* bv, int* bi) {
    __shared__ float sv[32];
    __shared__ int si[32];
    float b = -FLT_MAX;
    int ix = 0x7fffffff;
    for (int i = threadIdx.x; i < n; i += 1024) if (x[i] > b) { b = x[i]; ix = i; }
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffff, b, o);
        const int oi = __shfl_xor_sync(0xffffffff, ix, o);
        if (ov > b || (ov == b && oi < ix)) { b = ov; ix = oi; }
    }
    if ((threadIdx.x & 31) == 0) { sv[threadIdx.x >> 5] = b; si[threadIdx.x >> 5] = ix; }
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int w = 1; w < 32; w++) if (sv[w] > b || (sv[w] == b && si[w] < ix)) { b = sv[w]; ix = si[w]; }
        b = sv[0]; ix = si[0];
        for (int w = 1; w < 32; w++) if (sv[w] > b || (sv[w] == b && si[w] < ix)) { b = sv[w]; ix = si[w]; }
        *bv = b;
        *bi = ix + base;
    }
}
void k_argmax_slice(const float* logits, int n, int base, float* best_v, int* best_i, cudaStream_t st) {
    argmax_k<<<1, 1024, 0, st>>>(logits, n, base, best_v, best_i);
}

// ---- P2P-free all-reduce through mapped pinned host memory ----
// hb: [2 slots][R+1][maxn] floats (slot R+0..: ranks, slot R: CPU lane), fl: [2][R+1] sequence flags.
// Every rank sums the partials in rank order (then the CPU part), so all ranks get bit-identical results.
__global__ void __launch_bounds__(1024) allreduce_k(const float* __restrict__ part, float* __restrict__ out, int n, int rank, int R,
                                                    unsigned* dseq, float* hb, unsigned* fl, int has_cpu, size_t maxn, unsigned* ctr) {
    const unsigned seq = *(volatile unsigned*)dseq + 1;  // every block reads it before the last block bumps it
    const int slot = seq & 1;
    float* mine = hb + ((size_t)slot * (R + 1) + rank) * maxn;
    const size_t gt = blockIdx.x * (size_t)blockDim.x + threadIdx.x, gs = (size_t)gridDim.x * blockDim.x;
    const int n4 = n >> 2;
    for (size_t i = gt; i < (size_t)n4; i += gs) reinterpret_cast<float4*>(mine)[i] = reinterpret_cast<const float4*>(part)[i];
    for (size_t i = (size_t)n4 * 4 + gt; i < (size_t)n; i += gs) mine[i] = part[i];
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        if (atomicAdd(ctr, 1u) == gridDim.x - 1) {
            *ctr = 0;
            *dseq = seq;
            __threadfence_system();
            atomicExch(&fl[(slot * (R + 1) + rank) * 16], seq);
        }
        const int nq = R + (has_cpu ? 1 : 0);
        for (int q = 0; q < nq; q++) {
            volatile unsigned* f = fl + (slot * (R + 1) + q) * 16;
            while (*f != seq) __nanosleep(64);
        }
        __threadfence_system();
    }
    __syncthreads();
    const int nq = R + (has_cpu ? 1 : 0);
    for (size_t i = gt; i < (size_t)n4; i += gs) {
        float4 s = make_float4(0.f, 0.f, 0.f, 0.f);
        for (int q = 0; q < nq; q++) {  // own partial from local memory (the same values, the same order: bit-identical)
            const float4 v = q == rank ? reinterpret_cast<const float4*>(part)[i] : __ldcv(reinterpret_cast<const float4*>(hb + ((size_t)slot * (R + 1) + q) * maxn) + i);
            s.x += v.x; s.y += v.y; s.z += v.z; s.w += v.w;
        }
        reinterpret_cast<float4*>(out)[i] = s;
    }
    for (size_t i = (size_t)n4 * 4 + gt; i < (size_t)n; i += gs) {
        float s = 0.f;
        for (int q = 0; q < nq; q++) s += q == rank ? part[i] : __ldcv(hb + ((size_t)slot * (R + 1) + q) * maxn + i);
        out[i] = s;
    }
}
__device__ __forceinline__ void bf8_from(const float* p, uint4& o) {
    const float4 a = reinterpret_cast<const float4*>(p)[0], b = reinterpret_cast<const float4*>(p)[1];
    __nv_bfloat162 h0 = __floats2bfloat162_rn(a.x, a.y), h1 = __floats2bfloat162_rn(a.z, a.w), h2 = __floats2bfloat162_rn(b.x, b.y), h3 = __floats2bfloat162_rn(b.z, b.w);
    o.x = *reinterpret_cast<unsigned*>(&h0); o.y = *reinterpret_cast<unsigned*>(&h1); o.z = *reinterpret_cast<unsigned*>(&h2); o.w = *reinterpret_cast<unsigned*>(&h3);
}
__device__ __forceinline__ void bf8_add(uint4 v, float* s) {
    s[0] += __uint_as_float(v.x << 16); s[1] += __uint_as_float(v.x & 0xffff0000u);
    s[2] += __uint_as_float(v.y << 16); s[3] += __uint_as_float(v.y & 0xffff0000u);
    s[4] += __uint_as_float(v.z << 16); s[5] += __uint_as_float(v.z & 0xffff0000u);
    s[6] += __uint_as_float(v.w << 16); s[7] += __uint_as_float(v.w & 0xffff0000u);
}
__global__ void __launch_bounds__(1024) allreduce_bf_k(const float* __restrict__ part, float* __restrict__ out, int n, int rank, int R, unsigned* dseq,
                                                       float* hb, unsigned* fl, int has_cpu, size_t maxn, unsigned* ctr) {
    const unsigned seq = *(volatile unsigned*)dseq + 1;
    const int slot = seq & 1;
    uint4* mine = reinterpret_cast<uint4*>(hb + ((size_t)slot * (R + 1) + rank) * maxn);
    const size_t gt = blockIdx.x * (size_t)blockDim.x + threadIdx.x, gs = (size_t)gridDim.x * blockDim.x;
    const int n8 = n >> 3;
    for (size_t i = gt; i < (size_t)n8; i += gs) { uint4 o; bf8_from(part + 8 * i, o); mine[i] = o; }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        if (atomicAdd(ctr, 1u) == gridDim.x - 1) {
            *ctr = 0;
            *dseq = seq;
            __threadfence_system();
            atomicExch(&fl[(slot * (R + 1) + rank) * 16], seq);
        }
        const int nq = R + (has_cpu ? 1 : 0);
        for (int q = 0; q < nq; q++) {
            volatile unsigned* f = fl + (slot * (R + 1) + q) * 16;
            while (*f != seq) __nanosleep(64);
        }
        __threadfence_system();
    }
    __syncthreads();
    for (size_t i = gt; i < (size_t)n8; i += gs) {
        float s[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        for (int q = 0; q < R; q++) {
            uint4 v;
            if (q == rank) bf8_from(part + 8 * i, v);
            else v = __ldcv(reinterpret_cast<const uint4*>(hb + ((size_t)slot * (R + 1) + q) * maxn) + i);
            bf8_add(v, s);
        }
        if (has_cpu) {  // the CPU lane writes FP32
            const float* c = hb + ((size_t)slot * (R + 1) + R) * maxn + 8 * i;
            const float4 a = __ldcv(reinterpret_cast<const float4*>(c)), b = __ldcv(reinterpret_cast<const float4*>(c) + 1);
            s[0] += a.x; s[1] += a.y; s[2] += a.z; s[3] += a.w; s[4] += b.x; s[5] += b.y; s[6] += b.z; s[7] += b.w;
        }
        reinterpret_cast<float4*>(out + 8 * i)[0] = make_float4(s[0], s[1], s[2], s[3]);
        reinterpret_cast<float4*>(out + 8 * i)[1] = make_float4(s[4], s[5], s[6], s[7]);
    }
}
void k_allreduce(const float* part, float* out, int n, int rank, int R, unsigned* dseq, float* hb, unsigned* fl, int has_cpu,
                 size_t maxn, unsigned* ctr, cudaStream_t st, bool ar_bf) {
    static const bool bf = !getenv("M5_AR_BF16") || atoi(getenv("M5_AR_BF16")) != 0;
    if (ar_bf && bf && n % 8 == 0) {
        const int blocks = min(max((n / 8 + 1023) / 1024, 1), 32);
        allreduce_bf_k<<<blocks, 1024, 0, st>>>(part, out, n, rank, R, dseq, hb, fl, has_cpu, maxn, ctr);
        return;
    }
    const int blocks = min(max((n / 4 + 1023) / 1024, 1), 32);
    allreduce_k<<<blocks, 1024, 0, st>>>(part, out, n, rank, R, dseq, hb, fl, has_cpu, maxn, ctr);
}
// ---- glm_ar.cu port: decode/verify all-reduce of the GPU partials (no CPU part) through mapped host memory ----
// Tags are the all-reduce sequence (dseq + 1, the same on every rank), 8 slots; the summation runs in rank order over
// the BF16-rounded partials (the own one rounded too), so every rank gets bit-identical FP32 sums.
__device__ __forceinline__ uint4 pack_bf8(const float* p) {
    const float4 a = reinterpret_cast<const float4*>(p)[0], b = reinterpret_cast<const float4*>(p)[1];
    __nv_bfloat162 x0 = __floats2bfloat162_rn(a.x, a.y), x1 = __floats2bfloat162_rn(a.z, a.w);
    __nv_bfloat162 y0 = __floats2bfloat162_rn(b.x, b.y), y1 = __floats2bfloat162_rn(b.z, b.w);
    return make_uint4(*reinterpret_cast<unsigned*>(&x0), *reinterpret_cast<unsigned*>(&x1), *reinterpret_cast<unsigned*>(&y0), *reinterpret_cast<unsigned*>(&y1));
}
__device__ __forceinline__ void add_bf2(unsigned w, float& a, float& b) { a += __uint_as_float(w << 16); b += __uint_as_float(w & 0xffff0000u); }
// one row: flagless LL, 6 BF16 values + the 32-bit tag per 16-byte store (no fence, no flag round trip)
__global__ void __launch_bounds__(1024) ar_ll6_k(const float* __restrict__ part, float* __restrict__ out, int n, int rank, int R, unsigned* dseq, uint4* ll,
                                                int lls, WideEp ep) {
    const unsigned seq = *(volatile unsigned*)dseq + 1;
    const int slot = seq & 7, w = threadIdx.x, nw = (n + 5) / 6, i0 = w * 6;
    float acc[6] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    if (w < nw) {
        float v[6];
#pragma unroll
        for (int q = 0; q < 6; q++) v[q] = i0 + q < n ? part[i0 + q] : 0.f;
        __nv_bfloat162 b0 = __floats2bfloat162_rn(v[0], v[1]), b1 = __floats2bfloat162_rn(v[2], v[3]), b2 = __floats2bfloat162_rn(v[4], v[5]);
        const unsigned u0 = *reinterpret_cast<unsigned*>(&b0), u1 = *reinterpret_cast<unsigned*>(&b1), u2 = *reinterpret_cast<unsigned*>(&b2);
        uint4* dst = ll + ((size_t)slot * R + rank) * lls + w;
        asm volatile("st.volatile.global.v4.u32 [%0], {%1, %2, %3, %4};" ::"l"(dst), "r"(u0), "r"(u1), "r"(u2), "r"(seq) : "memory");
        const uint4* base = ll + (size_t)slot * R * lls + w;
        for (int g = 0; g < R; g++) {
            uint4 x;
            if (g == rank) x = make_uint4(u0, u1, u2, seq);
            else {
                for (;;) {
                    asm volatile("ld.volatile.global.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(x.x), "=r"(x.y), "=r"(x.z), "=r"(x.w) : "l"(base + (size_t)g * lls) : "memory");
                    if (x.w == seq) break;
                    __nanosleep(64);
                }
            }
            add_bf2(x.x, acc[0], acc[1]);
            add_bf2(x.y, acc[2], acc[3]);
            add_bf2(x.z, acc[4], acc[5]);
        }
    }
    __syncthreads();  // every thread read dseq before it moves on
    if (ep.s) {  // one row (n == D): update the streams, then the next block's normalized reads (coalesced, all loads first)
        __shared__ float su[6 * 1024];
        __shared__ float sh[32];
        if (w < nw) {
#pragma unroll
            for (int q = 0; q < 6; q++) if (i0 + q < n) su[i0 + q] = acc[q];
        }
        __syncthreads();
        float* r = ep.s;
        float s0[6], s1[6], s2[6], sa = 0.f, sb = 0.f;
#pragma unroll
        for (int j = 0; j < 6; j++) {
            const int i = w + 1024 * j;
            if (i < n) { s0[j] = r[i]; s1[j] = r[D + i]; s2[j] = r[2 * D + i]; }
        }
#pragma unroll
        for (int j = 0; j < 6; j++) {
            const int i = w + 1024 * j;
            if (i >= n) continue;
            const float v = su[i];
            s0[j] = s0[j] * ep.rt[0] + v * ep.wr[0];
            s1[j] = s1[j] * ep.rt[1] + v * ep.wr[1];
            s2[j] = s2[j] * ep.rt[2] + v * ep.wr[2];
            r[i] = s0[j];
            r[D + i] = s1[j];
            r[2 * D + i] = s2[j];
            const float xa = ep.fa[0] * s0[j] + ep.fa[1] * s1[j] + ep.fa[2] * s2[j], xb = ep.fb[0] * s0[j] + ep.fb[1] * s1[j] + ep.fb[2] * s2[j];
            sa += xa * xa;
            sb += xb * xb;
        }
        if (ep.nr) {
            sa = block_sum<1024>(sa, sh);
            if (ep.nr > 1) sb = block_sum<1024>(sb, sh);
            const float ia = rsqrtf(sa / D + EPS), ib = rsqrtf(sb / D + EPS);
#pragma unroll
            for (int j = 0; j < 6; j++) {
                const int i = w + 1024 * j;
                if (i >= n) continue;
                ep.oa[i] = __float2bfloat16((ep.fa[0] * s0[j] + ep.fa[1] * s1[j] + ep.fa[2] * s2[j]) * ia * __bfloat162float(ep.wa[i]));
                if (ep.nr > 1) ep.ob[i] = __float2bfloat16((ep.fb[0] * s0[j] + ep.fb[1] * s1[j] + ep.fb[2] * s2[j]) * ib * __bfloat162float(ep.wb[i]));
            }
        }
    } else if (w < nw) {
#pragma unroll
        for (int q = 0; q < 6; q++) if (i0 + q < n) out[i0 + q] = acc[q];
    }
    if (w == 0) *dseq = seq;
}
// 2..VMAX rows: one block, coalesced bf16x8, one release flag per rank (64-byte padded), acquire spins, __ldcv reads
template <int NTH>
__global__ void __launch_bounds__(NTH) ar_bf8_k(const float* __restrict__ part, float* __restrict__ out, int n8, int rank, int R, unsigned* dseq, uint4* bf,
                                               int maxn8, unsigned* flags, WideEp ep) {
    float sa[VMAX] = {}, sb[VMAX] = {};  // epilogue: per-row sums of squares of this thread's elements
    const unsigned seq = *(volatile unsigned*)dseq + 1;
    const int slot = seq & 7;
    uint4* my = bf + ((size_t)slot * R + rank) * maxn8;
    for (int i = threadIdx.x; i < n8; i += NTH) my[i] = pack_bf8(part + 8 * (size_t)i);
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(flags + ((size_t)slot * R + rank) * 16), "r"(seq) : "memory");
    if (threadIdx.x < R && threadIdx.x != rank) {
        const unsigned* pf = flags + ((size_t)slot * R + threadIdx.x) * 16;
        unsigned got = 0;
        for (;;) {
            asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(got) : "l"(pf) : "memory");
            if (got == seq) break;
            __nanosleep(64);
        }
    }
    __syncthreads();
    const uint4* base = bf + (size_t)slot * R * maxn8;
    for (int i = threadIdx.x; i < n8; i += NTH) {
        const uint4 own = pack_bf8(part + 8 * (size_t)i);
        uint4 pv[4];
#pragma unroll
        for (int g = 0; g < 4; g++) if (g < R && g != rank) pv[g] = __ldcv(base + (size_t)g * maxn8 + i);
        float s[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int g = 0; g < 4; g++) {
            if (g >= R) break;
            const uint4 v = g == rank ? own : pv[g];
            add_bf2(v.x, s[0], s[1]); add_bf2(v.y, s[2], s[3]); add_bf2(v.z, s[4], s[5]); add_bf2(v.w, s[6], s[7]);
        }
        if (!ep.s) {
            reinterpret_cast<float4*>(out + 8 * (size_t)i)[0] = make_float4(s[0], s[1], s[2], s[3]);
            reinterpret_cast<float4*>(out + 8 * (size_t)i)[1] = make_float4(s[4], s[5], s[6], s[7]);
            continue;
        }
        const int row = 8 * i / D, c0 = 8 * i - row * D;
        float* r = ep.s + (size_t)row * NS * D + c0;
        float qa = 0.f, qb = 0.f;
#pragma unroll
        for (int q = 0; q < 8; q++) {
            const float v = s[q];
            const float s0 = r[q] * ep.rt[0] + v * ep.wr[0], s1 = r[D + q] * ep.rt[1] + v * ep.wr[1], s2 = r[2 * D + q] * ep.rt[2] + v * ep.wr[2];
            r[q] = s0;
            r[D + q] = s1;
            r[2 * D + q] = s2;
            const float xa = ep.fa[0] * s0 + ep.fa[1] * s1 + ep.fa[2] * s2, xb = ep.fb[0] * s0 + ep.fb[1] * s1 + ep.fb[2] * s2;
            qa += xa * xa;
            qb += xb * xb;
        }
#pragma unroll
        for (int t = 0; t < VMAX; t++) if (t == row) { sa[t] += qa; sb[t] += qb; }
    }
    if (ep.s && ep.nr) {  // per-row norms, then the reads from this thread's updated streams
        __shared__ float sh[NTH / 32][2 * VMAX];
        const int T = n8 * 8 / D, wi = threadIdx.x >> 5, l = threadIdx.x & 31;
#pragma unroll
        for (int t = 0; t < VMAX; t++) {
            float a = sa[t], b = sb[t];
            for (int o = 16; o > 0; o >>= 1) { a += __shfl_xor_sync(0xffffffffu, a, o); b += __shfl_xor_sync(0xffffffffu, b, o); }
            if (l == 0) { sh[wi][t] = a; sh[wi][VMAX + t] = b; }
        }
        __syncthreads();
        float ia[VMAX], ib[VMAX];
#pragma unroll
        for (int t = 0; t < VMAX; t++) {
            float a = 0.f, b = 0.f;
            for (int w2 = 0; w2 < NTH / 32; w2++) { a += sh[w2][t]; b += sh[w2][VMAX + t]; }
            ia[t] = rsqrtf(a / D + EPS);
            ib[t] = rsqrtf(b / D + EPS);
        }
        for (int i = threadIdx.x; i < n8; i += NTH) {
            const int row = 8 * i / D, c0 = 8 * i - row * D;
            if (row >= T) break;
            const float* r = ep.s + (size_t)row * NS * D + c0;
            float fa_ = 0.f, fb_ = 0.f;
#pragma unroll
            for (int t = 0; t < VMAX; t++) if (t == row) { fa_ = ia[t]; fb_ = ib[t]; }
#pragma unroll
            for (int q = 0; q < 8; q++) {
                const float s0 = r[q], s1 = r[D + q], s2 = r[2 * D + q];
                const int c = c0 + q;
                ep.oa[(size_t)row * D + c] = __float2bfloat16((ep.fa[0] * s0 + ep.fa[1] * s1 + ep.fa[2] * s2) * fa_ * __bfloat162float(ep.wa[c]));
                if (ep.nr > 1)
                    ep.ob[(size_t)row * D + c] = __float2bfloat16((ep.fb[0] * s0 + ep.fb[1] * s1 + ep.fb[2] * s2) * fb_ * __bfloat162float(ep.wb[c]));
            }
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) *dseq = seq;
}
// latent all-reduce with the CPU lane (one block, n <= 6 * lls): the GPU partials through the LL lines as ar_ll6_k (BF16,
// rank order), then the CPU lane's FP32 partial once its flag shows this sequence (skipped when ncpu says no pair is
// on the CPU: the lane then publishes zeros nobody reads). The same order on every rank: bit-identical sums.
__global__ void __launch_bounds__(1024) ar_ll6c_k(const float* __restrict__ part, float* __restrict__ out, int n, int rank, int R, unsigned* dseq, uint4* ll,
                                                 int lls, const float* hb, const unsigned* fl, size_t maxn, const int* ncpu) {
    const unsigned seq = *(volatile unsigned*)dseq + 1;
    const int slot = seq & 7, w = threadIdx.x, nw = (n + 5) / 6, i0 = w * 6;
    float acc[6] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    if (w < nw) {
        float v[6];
#pragma unroll
        for (int q = 0; q < 6; q++) v[q] = i0 + q < n ? part[i0 + q] : 0.f;
        __nv_bfloat162 b0 = __floats2bfloat162_rn(v[0], v[1]), b1 = __floats2bfloat162_rn(v[2], v[3]), b2 = __floats2bfloat162_rn(v[4], v[5]);
        const unsigned u0 = *reinterpret_cast<unsigned*>(&b0), u1 = *reinterpret_cast<unsigned*>(&b1), u2 = *reinterpret_cast<unsigned*>(&b2);
        uint4* dst = ll + ((size_t)slot * R + rank) * lls + w;
        asm volatile("st.volatile.global.v4.u32 [%0], {%1, %2, %3, %4};" ::"l"(dst), "r"(u0), "r"(u1), "r"(u2), "r"(seq) : "memory");
        const uint4* base = ll + (size_t)slot * R * lls + w;
        for (int g = 0; g < R; g++) {
            uint4 x;
            if (g == rank) x = make_uint4(u0, u1, u2, seq);
            else {
                for (;;) {
                    asm volatile("ld.volatile.global.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(x.x), "=r"(x.y), "=r"(x.z), "=r"(x.w) : "l"(base + (size_t)g * lls) : "memory");
                    if (x.w == seq) break;
                    __nanosleep(64);
                }
            }
            add_bf2(x.x, acc[0], acc[1]);
            add_bf2(x.y, acc[2], acc[3]);
            add_bf2(x.z, acc[4], acc[5]);
        }
    }
    if (!ncpu || *(volatile const int*)ncpu > 0) {
        if (w == 0) {
            const volatile unsigned* f = fl + ((seq & 1) * (R + 1) + R) * 16;
            while (*f != seq) __nanosleep(64);
            __threadfence_system();
        }
        __syncthreads();
        if (w < nw) {
            const float* c = hb + ((size_t)(seq & 1) * (R + 1) + R) * maxn + i0;
#pragma unroll
            for (int q = 0; q < 6; q++) if (i0 + q < n) acc[q] += __ldcv(c + q);
        }
    }
    __syncthreads();  // every thread read dseq (and its part) before it moves on
    if (w < nw) {
#pragma unroll
        for (int q = 0; q < 6; q++) if (i0 + q < n) out[i0 + q] = acc[q];
    }
    if (w == 0) *dseq = seq;
}
// the same with FP32 payloads (3 values + the tag per 16-byte line, up to 2 lines per thread: n <= 6144, lls >= 2048):
// GPU partials summed in rank order, then the CPU part, as allreduce_k does: the same FP32 sums as the multi-block kernel
__global__ void __launch_bounds__(1024) ar_ll3c_k(const float* __restrict__ part, float* __restrict__ out, int n, int rank, int R, unsigned* dseq, uint4* ll,
                                                 int lls, const float* hb, const unsigned* fl, size_t maxn) {
    const unsigned seq = *(volatile unsigned*)dseq + 1;
    const int slot = seq & 7, w = threadIdx.x, nl = (n + 2) / 3;
    float acc[6] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    uint4 mine[2];
#pragma unroll
    for (int j = 0; j < 2; j++) {
        const int line = w + 1024 * j, i0 = 3 * line;
        if (line >= nl) break;
        const float v0 = part[i0], v1 = i0 + 1 < n ? part[i0 + 1] : 0.f, v2 = i0 + 2 < n ? part[i0 + 2] : 0.f;
        mine[j] = make_uint4(__float_as_uint(v0), __float_as_uint(v1), __float_as_uint(v2), seq);
        uint4* dst = ll + ((size_t)slot * R + rank) * lls + line;
        asm volatile("st.volatile.global.v4.u32 [%0], {%1, %2, %3, %4};" ::"l"(dst), "r"(mine[j].x), "r"(mine[j].y), "r"(mine[j].z), "r"(seq) : "memory");
    }
#pragma unroll
    for (int j = 0; j < 2; j++) {
        const int line = w + 1024 * j;
        if (line >= nl) break;
        const uint4* base = ll + (size_t)slot * R * lls + line;
        for (int g = 0; g < R; g++) {
            uint4 x;
            if (g == rank) x = mine[j];
            else {
                for (;;) {
                    asm volatile("ld.volatile.global.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(x.x), "=r"(x.y), "=r"(x.z), "=r"(x.w) : "l"(base + (size_t)g * lls) : "memory");
                    if (x.w == seq) break;
                    __nanosleep(64);
                }
            }
            acc[3 * j] += __uint_as_float(x.x);
            acc[3 * j + 1] += __uint_as_float(x.y);
            acc[3 * j + 2] += __uint_as_float(x.z);
        }
    }
    if (w == 0) {
        const volatile unsigned* f = fl + ((seq & 1) * (R + 1) + R) * 16;
        while (*f != seq) __nanosleep(64);
        __threadfence_system();
    }
    __syncthreads();
    const float* c = hb + ((size_t)(seq & 1) * (R + 1) + R) * maxn;
#pragma unroll
    for (int j = 0; j < 2; j++) {
        const int line = w + 1024 * j, i0 = 3 * line;
        if (line >= nl) break;
#pragma unroll
        for (int q = 0; q < 3; q++) if (i0 + q < n) acc[3 * j + q] += __ldcv(c + i0 + q);
    }
    __syncthreads();  // every thread read dseq and its part before it moves on
#pragma unroll
    for (int j = 0; j < 2; j++) {
        const int line = w + 1024 * j, i0 = 3 * line;
        if (line >= nl) break;
#pragma unroll
        for (int q = 0; q < 3; q++) if (i0 + q < n) out[i0 + q] = acc[3 * j + q];
    }
    if (w == 0) *dseq = seq;
}
void k_allreduce_cpu(const float* part, float* out, int n, int rank, int R, unsigned* dseq, uint4* ll, int lls, const float* hb, const unsigned* fl,
                     size_t maxn, const int* ncpu, cudaStream_t st) {
    ar_ll6c_k<<<1, 1024, 0, st>>>(part, out, n, rank, R, dseq, ll, lls, hb, fl, maxn, ncpu);
}
void k_allreduce_cpu32(const float* part, float* out, int n, int rank, int R, unsigned* dseq, uint4* ll, int lls, const float* hb, const unsigned* fl,
                       size_t maxn, cudaStream_t st) {
    ar_ll3c_k<<<1, 1024, 0, st>>>(part, out, n, rank, R, dseq, ll, lls, hb, fl, maxn);
}
__global__ void __launch_bounds__(1024) logit_stats_k(const float* __restrict__ x, int nv, int off, float* __restrict__ st,
                                                      LogitCand* __restrict__ cand, int* __restrict__ ncand, float cand_margin) {
    __shared__ float sm[32];
    __shared__ int si[32];
    __shared__ int sh_cnt;
    const int t = blockIdx.x, w = threadIdx.x >> 5, l = threadIdx.x & 31;
    const float* r = x + (size_t)t * nv;
    float m = -INFINITY;
    int mi = 0x7fffffff;
    for (int i = threadIdx.x; i < nv; i += 1024) {
        const float v = r[i];
        if (v > m) { m = v; mi = i; }
    }
    for (int o = 16; o > 0; o >>= 1) {
        const float m2 = __shfl_xor_sync(0xffffffffu, m, o);
        const int i2 = __shfl_xor_sync(0xffffffffu, mi, o);
        if (m2 > m || (m2 == m && i2 < mi)) { m = m2; mi = i2; }
    }
    if (l == 0) { sm[w] = m; si[w] = mi; }
    if (threadIdx.x == 0) sh_cnt = 0;
    __syncthreads();
    if (w == 0) {
        m = sm[l];
        mi = si[l];
        for (int o = 16; o > 0; o >>= 1) {
            const float m2 = __shfl_xor_sync(0xffffffffu, m, o);
            const int i2 = __shfl_xor_sync(0xffffffffu, mi, o);
            if (m2 > m || (m2 == m && i2 < mi)) { m = m2; mi = i2; }
        }
        if (l == 0) { sm[0] = m; si[0] = mi; }
    }
    __syncthreads();
    const float M = sm[0];
    const int MI = si[0];
    const float cthr = M - cand_margin;
    __syncthreads();
    float s = 0.f;
    LogitCand* co = cand ? cand + (size_t)t * LCAND : nullptr;
    for (int i = threadIdx.x; i < nv; i += 1024) {
        const float v = r[i];
        s += expf(v - M);
        if (co && v >= cthr) {
            const int idx = atomicAdd(&sh_cnt, 1);
            if (idx < LCAND) { co[idx].val = v; co[idx].id = i + off; }
        }
    }
    s = block_sum<1024>(s, sm);
    if (threadIdx.x == 0) {
        st[4 * t] = M;
        st[4 * t + 1] = __int_as_float(MI + off);
        st[4 * t + 2] = s;
        if (ncand) ncand[t] = sh_cnt;
    }
}
void k_logit_stats(const float* x, int nv, int rows, int off, float* st, cudaStream_t s, LogitCand* cand, int* ncand, float cand_margin) {
    logit_stats_k<<<rows, 1024, 0, s>>>(x, nv, off, st, cand, ncand, cand_margin);
}
bool k_allreduce_dec(const float* part, float* out, int n, int rank, int R, unsigned* dseq, uint4* ll, int lls, uint4* bf, int maxn8, unsigned* flags,
                     cudaStream_t st, const WideEp* ep) {
    if (R > 4) return false;
    WideEp e0{};
    if (ep && (n % D || n / D > VMAX || (n <= 6 * lls && n <= 6 * 1024 && n != D))) return false;  // epilogue: whole rows only
    const WideEp& E = ep ? *ep : e0;
    if (n <= 6 * lls && n <= 6 * 1024) {
        ar_ll6_k<<<1, 1024, 0, st>>>(part, out, n, rank, R, dseq, ll, lls, E);
        return true;
    }
    if (n % 8 || n / 8 > maxn8) return false;
    if (n / 8 <= 1536) ar_bf8_k<512><<<1, 512, 0, st>>>(part, out, n / 8, rank, R, dseq, bf, maxn8, flags, E);
    else ar_bf8_k<1024><<<1, 1024, 0, st>>>(part, out, n / 8, rank, R, dseq, bf, maxn8, flags, E);
    return true;
}
__global__ void publish_k(const int* __restrict__ ids, const float* __restrict__ wts, const float* __restrict__ xl, int T, const unsigned* dseq,
                          int plus, int layer, int mode, int* hi, float* hw, float* hx, CpuJob* job) {
    const unsigned seq = *dseq + plus;
    for (int i = threadIdx.x; i < T * TOPK; i += blockDim.x) { hi[i] = ids[i]; hw[i] = wts[i]; }
    for (int i = threadIdx.x; i < T * LAT; i += blockDim.x) hx[i] = xl[i];
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        job->layer = layer;
        job->T = T;
        job->mode = mode;
        __threadfence_system();
        atomicExch((unsigned*)&job->seq, seq);
    }
}
void k_publish_route(const int* ids, const float* wts, const float* xlat, int T, const unsigned* dseq, int plus, int layer, int mode, int* h_ids,
                     float* h_wts, float* h_xlat, CpuJob* job, cudaStream_t st) {
    publish_k<<<1, 1024, 0, st>>>(ids, wts, xlat, T, dseq, plus, layer, mode, h_ids, h_wts, h_xlat, job);
}
}  // namespace m5
