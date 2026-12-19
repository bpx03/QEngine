// Inkling engine: message gates of the loop passes (+ router fold). Lines 1096-1297 of src/inkling/ink.cu before the split.
// Holds: MgArgs, A_mgz, b_mgz, k_mgz, RouteF, rf_block, k_rpart, A_mgo, b_mgo, k_mgo, k_mgoT.
// A piece of engine.cu, included there inside namespace ink after hc_bres.cuh; not a standalone header.
// message gates, up to 3 at once (grid.z): z = down([rms(h), rms(m)]) (rank 64), then
// out = (1 - tanh(F z)) h + tanh(G z) m. Two kernels so that one token spreads over many SMs.
struct MgArgs {
    const float* h[3];
    const float* m[3];
    const bf16* down[3];
    const bf16* f[3];
    const bf16* g[3];
    float* out[3];
};
// grid (GR/8, T, ng), 256 threads: warp -> one z row; z: [ng][T][GR]
struct A_mgz {
    MgArgs a;
    float* z;
};
__device__ __forceinline__ void b_mgz(const A_mgz& A_, const dim3 bid_, const dim3 gdim_) {
    const auto& a = A_.a;
    const auto& z = A_.z;

    __shared__ float red[66];
    const int t = bid_.y, gi = bid_.z, T = gdim_.y;
    const float* hs = a.h[gi] + (size_t)t * H;
    const float* ms = a.m[gi] + (size_t)t * H;
    float ss[2] = {0.f, 0.f};
    for (int c = threadIdx.x; c < H; c += 256) {
        ss[0] += hs[c] * hs[c];
        ss[1] += ms[c] * ms[c];
    }
    block_sum<2>(ss, red);
    const float ih = rsqrtf(ss[0] / H + 1e-6f), im = rsqrtf(ss[1] / H + 1e-6f);
    const int lane = threadIdx.x & 31, r = bid_.x * 8 + (threadIdx.x >> 5);
    const bf16* row = a.down[gi] + (size_t)r * 2 * H;
    float s0 = 0.f, s1 = 0.f;
    for (int c = lane * 8; c < H; c += 256) {
        const uint4 wa = *(const uint4*)(row + c), wb = *(const uint4*)(row + H + c);
        const float4 h0 = *(const float4*)(hs + c), h1 = *(const float4*)(hs + c + 4);
        const float4 m0 = *(const float4*)(ms + c), m1 = *(const float4*)(ms + c + 4);
        const float hv[8] = {h0.x, h0.y, h0.z, h0.w, h1.x, h1.y, h1.z, h1.w};
        const float mv[8] = {m0.x, m0.y, m0.z, m0.w, m1.x, m1.y, m1.z, m1.w};
        const uint32_t wv[4] = {wa.x, wa.y, wa.z, wa.w}, uv[4] = {wb.x, wb.y, wb.z, wb.w};
#pragma unroll
        for (int k = 0; k < 4; k++) {
            s0 += __uint_as_float(wv[k] << 16) * hv[2 * k] + __uint_as_float(wv[k] & 0xffff0000u) * hv[2 * k + 1];
            s1 += __uint_as_float(uv[k] << 16) * mv[2 * k] + __uint_as_float(uv[k] & 0xffff0000u) * mv[2 * k + 1];
        }
    }
    s0 = warp_sum(s0);
    s1 = warp_sum(s1);
    if (lane == 0) z[((size_t)gi * T + t) * GR + r] = s0 * ih + s1 * im;
}
__global__ void __launch_bounds__(256) k_mgz(const __grid_constant__ A_mgz A_) { b_mgz(A_, blockIdx, gridDim); }

// [ink-audit-mgor] passes 2-3, MLP side: norm + router + top-8 of MIG without the ident k_bres256 launch. Block b (256
// channels) of token t: partial router dots P[t][b][e] = sum_c Wr[e][c] (nw[c] o[c]) and ss[t][b] = sum_c o[c]^2; the
// token's last block (ticket): inv from the 9 partial ss in order, XMF = nw (o inv) (the ident form's formula), logits
// = inv x sum_b P[t][b][e] in order, sigmoid, top-8. Same math as the ident form up to fp32 order (set-2 gate). One
// device function for the plain step (folded into k_mgo) and row steps (k_rpart after k_mgoT): the same bits.
constexpr int RF_NB = H / 256;
struct RouteF {
    const bf16* Wr = nullptr;
    const bf16* nw;
    const float* bias;
    float* P;      // [MROW][RF_NB][NE]
    float* ss;     // [MROW][RF_NB]
    int* cnt;      // [MROW] tickets (reset by the last block)
    const float* mig;
    float* xmf;
    float* sc;
    int* ids;
    float* wts;
};
__device__ __forceinline__ void rf_block(const RouteF& r, int t, int b, float o) {
    __shared__ float xw[256];
    __shared__ float red[33];
    __shared__ int last;
    __shared__ float scs[NE];
    __shared__ int esr[2];
    const int c = b * 256 + threadIdx.x, lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    uint4 wv[NE / 8];   // this warp's 16 experts x this lane's 8 channels, loads first
#pragma unroll
    for (int i = 0; i < NE / 8; i++) wv[i] = __ldg((const uint4*)(r.Wr + (size_t)(w * (NE / 8) + i) * H + b * 256 + lane * 8));
    xw[threadIdx.x] = __bfloat162float(r.nw[c]) * o;
    float s1[1] = {o * o};
    block_sum<1>(s1, red);   // its barriers also publish xw
    float xv[8];
#pragma unroll
    for (int k = 0; k < 8; k++) xv[k] = xw[lane * 8 + k];
    float* P = r.P + ((size_t)t * RF_NB + b) * NE;
#pragma unroll
    for (int i = 0; i < NE / 8; i++) {
        const uint32_t ww[4] = {wv[i].x, wv[i].y, wv[i].z, wv[i].w};
        float d = 0.f;
#pragma unroll
        for (int k = 0; k < 4; k++) d += __uint_as_float(ww[k] << 16) * xv[2 * k] + __uint_as_float(ww[k] & 0xffff0000u) * xv[2 * k + 1];
        d = warp_sum(d);
        if (lane == 0) P[w * (NE / 8) + i] = d;
    }
    if (threadIdx.x == 0) r.ss[t * RF_NB + b] = s1[0];
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) last = atomicAdd(r.cnt + t, 1) == RF_NB - 1;
    __syncthreads();
    if (!last) return;
    __threadfence();
    float tot = 0.f;
#pragma unroll
    for (int bb = 0; bb < RF_NB; bb++) tot += __ldcg(r.ss + t * RF_NB + bb);
    const float inv = rsqrtf(tot / H + 1e-6f);
#pragma unroll
    for (int i = 0; i < RF_NB; i++) {
        const int cc = threadIdx.x + 256 * i;
        r.xmf[(size_t)t * H + cc] = __bfloat162float(r.nw[cc]) * (__ldcg(r.mig + (size_t)t * H + cc) * inv);
    }
    if (threadIdx.x < NE) {
        const float* Pt = r.P + (size_t)t * RF_NB * NE + threadIdx.x;
        float sm = 0.f;
#pragma unroll
        for (int bb = 0; bb < RF_NB; bb++) sm += __ldcg(Pt + bb * NE);
        const float v = 1.f / (1.f + expf(-(inv * sm)));
        scs[threadIdx.x] = v;
        r.sc[(size_t)t * NE + threadIdx.x] = v;
    }
    __syncthreads();
    block_topk_rank(scs, r.bias, r.ids + t * TOPK, r.wts + t * TOPK, esr);
    if (threadIdx.x == 0) r.cnt[t] = 0;
}
// row steps: grid (RF_NB, T) after k_mgoT
__global__ void __launch_bounds__(256) k_rpart(const __grid_constant__ RouteF r) {
    const int t = blockIdx.y, b = blockIdx.x;
    rf_block(r, t, b, r.mig[(size_t)t * H + b * 256 + threadIdx.x]);
}
// grid (H/256, T, ng), 256 threads: one output channel per thread
struct A_mgo {
    MgArgs a;
    const float* z;
    RouteF rf{};   // [ink-audit-mgor] Wr set (ng 1): the router of the output folded in
};
__device__ __forceinline__ void b_mgo(const A_mgo& A_, const dim3 bid_, const dim3 gdim_) {
    const auto& a = A_.a;
    const auto& z = A_.z;

    __shared__ float zs[GR];
    const int t = bid_.y, gi = bid_.z, T = gdim_.y;
    if (threadIdx.x < GR) zs[threadIdx.x] = z[((size_t)gi * T + t) * GR + threadIdx.x];
    BSYNC(256);
    const int c = bid_.x * 256 + threadIdx.x;
    const uint4* fr = (const uint4*)(a.f[gi] + (size_t)c * GR);
    const uint4* gr = (const uint4*)(a.g[gi] + (size_t)c * GR);
    float f = 0.f, g = 0.f;
#pragma unroll
    for (int j = 0; j < GR / 8; j++) {
        const uint4 fv = fr[j], gv = gr[j];
        const uint32_t fw[4] = {fv.x, fv.y, fv.z, fv.w}, gw[4] = {gv.x, gv.y, gv.z, gv.w};
#pragma unroll
        for (int k = 0; k < 4; k++) {
            f += __uint_as_float(fw[k] << 16) * zs[8 * j + 2 * k] + __uint_as_float(fw[k] & 0xffff0000u) * zs[8 * j + 2 * k + 1];
            g += __uint_as_float(gw[k] << 16) * zs[8 * j + 2 * k] + __uint_as_float(gw[k] & 0xffff0000u) * zs[8 * j + 2 * k + 1];
        }
    }
    const size_t i = (size_t)t * H + c;
    const float ov = (1.f - tanhf(f)) * a.h[gi][i] + tanhf(g) * a.m[gi][i];
    a.out[gi][i] = ov;
    if (A_.rf.Wr) rf_block(A_.rf, t, bid_.x, ov);   // [ink-audit-mgor]
}
__global__ void __launch_bounds__(256) k_mgo(const __grid_constant__ A_mgo A_) { b_mgo(A_, blockIdx, gridDim); }
// [ink-b-small] row steps: a block takes TB tokens of its 256 channels, the f / g rows read once (registers) instead of
// once per token; per (token, channel) the same arithmetic in the same order as b_mgo. grid (H/256, ceil(T/TB), ng)
template <int TB>
__global__ void __launch_bounds__(256) k_mgoT(const __grid_constant__ A_mgo A_, int T) {
    const auto& a = A_.a;
    __shared__ float zs[TB][GR];
    const int t0 = blockIdx.y * TB, gi = blockIdx.z, nt = min(TB, T - t0);
    for (int x = threadIdx.x; x < TB * GR; x += 256)
        if (x / GR < nt) zs[x / GR][x % GR] = A_.z[((size_t)gi * T + t0 + x / GR) * GR + x % GR];
    const int c = blockIdx.x * 256 + threadIdx.x;
    const uint4* fr = (const uint4*)(a.f[gi] + (size_t)c * GR);
    const uint4* gr = (const uint4*)(a.g[gi] + (size_t)c * GR);
    uint4 fv[GR / 8], gv[GR / 8];
#pragma unroll
    for (int j = 0; j < GR / 8; j++) {
        fv[j] = fr[j];
        gv[j] = gr[j];
    }
    BSYNC(256);
    for (int tt = 0; tt < nt; tt++) {
        const float* zt = zs[tt];
        float f = 0.f, g = 0.f;
#pragma unroll
        for (int j = 0; j < GR / 8; j++) {
            const uint32_t fw[4] = {fv[j].x, fv[j].y, fv[j].z, fv[j].w}, gw[4] = {gv[j].x, gv[j].y, gv[j].z, gv[j].w};
#pragma unroll
            for (int k = 0; k < 4; k++) {
                f += __uint_as_float(fw[k] << 16) * zt[8 * j + 2 * k] + __uint_as_float(fw[k] & 0xffff0000u) * zt[8 * j + 2 * k + 1];
                g += __uint_as_float(gw[k] << 16) * zt[8 * j + 2 * k] + __uint_as_float(gw[k] & 0xffff0000u) * zt[8 * j + 2 * k + 1];
            }
        }
        const size_t i = (size_t)(t0 + tt) * H + c;
        a.out[gi][i] = (1.f - tanhf(f)) * a.h[gi][i] + tanhf(g) * a.m[gi][i];
    }
}


