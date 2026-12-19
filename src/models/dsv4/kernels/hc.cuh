// DSV4 kernels: mHC (hyper-connection) mixing.
// Holds: k_hc_dot, k_sumsq, k_hc_finish, k_hc_pre / _pre_rms, k_hc_post, k_hc_fused, k_hc_fused_r / _r4.
// Piece of kernels.cuh (R5 split), included in namespace dsv4 after kernels/format_deq.cuh; not standalone.
// ---------------------------------------------------------------- mHC

// mixes for decode rows: m[i][j] = <x_i, fn_j> (x_i = 4 streams flat, 20480), ss[i] = sum x_i^2; block per (row, j)
__global__ void k_hc_dot(const float* x, const float* fn, float* m, float* ss) {
    __shared__ float red[32];
    int i = blockIdx.y, j = blockIdx.x;   // j in 0..24 (24 = sum of squares)
    const float4* xr = (const float4*)(x + (size_t)i * HC * D);
    const float4* fr = (const float4*)(fn + (size_t)(j < NMIX ? j : 0) * HC * D);
    float s = 0.f;
    for (int k = threadIdx.x; k < HC * D / 4; k += blockDim.x) {
        float4 a = xr[k];
        float4 b = j < NMIX ? fr[k] : a;
        s += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
    }
    s = warp_sum(s);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = s;
    __syncthreads();
    if (threadIdx.x < 32) {
        float t = threadIdx.x < (blockDim.x >> 5) ? red[threadIdx.x] : 0.f;
        t = warp_sum(t);
        if (threadIdx.x == 0) {
            if (j < NMIX) m[(size_t)i * NMIX + j] = t;
            else ss[i] = t;
        }
    }
}
// sum of squares per row (prefill path, the dots come from a GEMM)
__global__ void k_sumsq(const float* x, int K, float* ss) {
    __shared__ float red[32];
    const float4* xr = (const float4*)(x + (size_t)blockIdx.x * K);
    float s = 0.f;
    for (int k = threadIdx.x; k < K / 4; k += blockDim.x) {
        float4 a = xr[k];
        s += a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w;
    }
    s = warp_sum(s);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = s;
    __syncthreads();
    if (threadIdx.x < 32) {
        float t = threadIdx.x < (blockDim.x >> 5) ? red[threadIdx.x] : 0.f;
        t = warp_sum(t);
        if (threadIdx.x == 0) ss[blockIdx.x] = t;
    }
}
// pre [4], post [4], comb [4][4] (comb[j][k]: from stream j to stream k), as hc_split_sinkhorn; one warp per row,
// lane j < 16 holds comb entry (a, b) = (j / 4, j % 4); row sums over lanes 4a..4a+3, column sums over b, b+4, ..
__global__ void k_hc_finish(const float* m, const float* ss, const float* scale, const float* base, int n, float* pre,
                            float* post, float* comb) {
    int i = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    if (i >= n) return;
    float r = rsqrtf(ss[i] / (float)(HC * D) + EPS);
    const float* mi = m + (size_t)i * NMIX;
    if (lane < HC) {
        pre[i * HC + lane] = sigmoidf_(mi[lane] * r * scale[0] + base[lane]) + HC_EPS;
        post[i * HC + lane] = 2.f * sigmoidf_(mi[HC + lane] * r * scale[1] + base[HC + lane]);
    }
    const int j = lane & 15;
    float c = mi[2 * HC + j] * r * scale[2] + base[2 * HC + j];
    // softmax over b within row a (lanes 4a .. 4a + 3)
    float mx = fmaxf(c, __shfl_xor_sync(0xffffffffu, c, 1));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
    float e = expf(c - mx);
    float se = e + __shfl_xor_sync(0xffffffffu, e, 1);
    se += __shfl_xor_sync(0xffffffffu, se, 2);
    c = e / se + HC_EPS;
    auto rowsum = [&](float v) {
        float t = v + __shfl_xor_sync(0xffffffffu, v, 1);
        return t + __shfl_xor_sync(0xffffffffu, t, 2);
    };
    auto colsum = [&](float v) {   // over a: lanes j, j ^ 4, j ^ 8, j ^ 12 (same b), fixed order a = 0..3
        float v0 = __shfl_sync(0xffffffffu, v, (j & 3));
        float v1 = __shfl_sync(0xffffffffu, v, (j & 3) + 4);
        float v2 = __shfl_sync(0xffffffffu, v, (j & 3) + 8);
        float v3 = __shfl_sync(0xffffffffu, v, (j & 3) + 12);
        return v0 + v1 + v2 + v3;
    };
    for (int it = 0; it < HC_ITERS; it++) {
        if (it > 0) {
            // row sum in the reference order c0 + c1 + c2 + c3
            int a4 = j & ~3;
            float r0 = __shfl_sync(0xffffffffu, c, a4), r1 = __shfl_sync(0xffffffffu, c, a4 + 1),
                  r2 = __shfl_sync(0xffffffffu, c, a4 + 2), r3 = __shfl_sync(0xffffffffu, c, a4 + 3);
            c = c / (r0 + r1 + r2 + r3 + HC_EPS);
        }
        c = c / (colsum(c) + HC_EPS);
    }
    (void)rowsum;
    if (lane < 16) comb[(size_t)i * 16 + j] = c;
}
// x[i] = sum_j pre[i][j] h[i][j]
__global__ void k_hc_pre(const float* h, const float* pre, int n, float* x) {
    size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (size_t)n * D) return;
    int i = (int)(t / D), d = (int)(t % D);
    const float* hi = h + (size_t)i * HC * D + d;
    const float* p = pre + i * HC;
    x[t] = p[0] * hi[0] + p[1] * hi[D] + p[2] * hi[2 * D] + p[3] * hi[3 * D];
}

// fused hc_pre + rms: x[i] = rms(sum_j pre[i][j] h[i][j]) * w; one block (1024 threads) per row (round 3)
__global__ void __launch_bounds__(1024) k_hc_pre_rms(const float* h, const float* pre, const float* w, int n, float* x) {
    __shared__ float red[32];
    const int i = blockIdx.x;
    const float* hi = h + (size_t)i * HC * D;
    const float* p = pre + i * HC;
    float p0 = p[0], p1 = p[1], p2 = p[2], p3 = p[3];
    float v[5];
    float ss = 0.f;
#pragma unroll
    for (int u = 0; u < 5; u++) {
        int d = threadIdx.x + 1024 * u;
        v[u] = p0 * hi[d] + p1 * hi[D + d] + p2 * hi[2 * D + d] + p3 * hi[3 * D + d];
        ss += v[u] * v[u];
    }
    ss = warp_sum(ss);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = ss;
    __syncthreads();
    if (threadIdx.x < 32) {
        float t = warp_sum(red[threadIdx.x]);
        if (threadIdx.x == 0) red[0] = rsqrtf(t / (float)D + EPS);
    }
    __syncthreads();
    float r = red[0];
#pragma unroll
    for (int u = 0; u < 5; u++) {
        int d = threadIdx.x + 1024 * u;
        x[(size_t)i * D + d] = v[u] * r * w[d];
    }
}

// h[i][k] = post[i][k] out[i] + sum_j comb[i][j][k] h[i][j]   (in place)
__global__ void k_hc_post(float* h, const float* out, const float* post, const float* comb, int n) {
    size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (size_t)n * D) return;
    int i = (int)(t / D), d = (int)(t % D);
    float* hi = h + (size_t)i * HC * D + d;
    float r[4] = {hi[0], hi[D], hi[2 * D], hi[3 * D]};
    float o = out[t];
    const float* c = comb + (size_t)i * 16;
    for (int k = 0; k < 4; k++)
        hi[(size_t)k * D] = post[i * HC + k] * o + (c[0 * 4 + k] * r[0] + c[1 * 4 + k] * r[1] + c[2 * 4 + k] * r[2] +
                                                    c[3 * 4 + k] * r[3]);
}

// R10 fused mHC boundary for one decode row (bit-identical to k_hc_post + k_hc_dot + k_hc_finish + k_hc_pre_rms: every
// output uses the same arithmetic and the same reduction order). Grid NMIX + 2 blocks of 1024 threads:
//   POST: h = post * out + comb^T h (elementwise, all blocks), then a grid barrier (all 26 blocks are co-resident);
//   blocks 0 .. NMIX: the mix dots of h with fn rows (threads < 256, k_hc_dot's order; block NMIX = sum of squares),
//   the last of them to finish runs the Sinkhorn finish (k_hc_finish's warp) -> pre_o, post_o, comb_o;
//   block NMIX + 1: x = rms(pre_x . h) * w (k_hc_pre_rms's order; pre_x is an earlier pre, independent of the mixes).
// bar: 3 counters of this card (zero at rest). h is read with ld.cg after the barrier (other blocks wrote it).
template <bool POST>
__global__ void __launch_bounds__(1024) k_hc_fused(float* h, const float* out, const float* post_in, const float* comb_in,
                                                   const float* fn, const float* scale, const float* base, float* mix,
                                                   float* ssq, float* pre_o, float* post_o, float* comb_o,
                                                   const float* pre_x, const float* w, float* x, unsigned* bar,
                                                   bf16* xq = nullptr) {
    __shared__ float red[32];
    __shared__ int last;
    const int b = blockIdx.x, tid = threadIdx.x;
    if (POST) {
        const int t = b * 1024 + tid;
        if (t < D) {
            float* hi = h + t;
            float r[4] = {hi[0], hi[D], hi[2 * D], hi[3 * D]};
            float o = out[t];
            for (int k = 0; k < 4; k++)
                hi[(size_t)k * D] = post_in[k] * o + (comb_in[0 * 4 + k] * r[0] + comb_in[1 * 4 + k] * r[1] +
                                                      comb_in[2 * 4 + k] * r[2] + comb_in[3 * 4 + k] * r[3]);
        }
        __syncthreads();
        if (tid == 0) {
            volatile unsigned* gen = bar + 1;
            const unsigned g0 = *gen;
            __threadfence();
            if (atomicAdd(bar, 1u) == gridDim.x - 1) {
                bar[0] = 0;
                __threadfence();
                atomicAdd(bar + 1, 1u);
            } else {
                while (*gen == g0) __nanosleep(32);
            }
            __threadfence();
        }
        __syncthreads();
    }
    if (b == NMIX + 1) {   // pre_rms (k_hc_pre_rms, row 0)
        float p0 = pre_x[0], p1 = pre_x[1], p2 = pre_x[2], p3 = pre_x[3];
        float v[5];
        float ss = 0.f;
#pragma unroll
        for (int u = 0; u < 5; u++) {
            int d = tid + 1024 * u;
            v[u] = p0 * __ldcg(h + d) + p1 * __ldcg(h + D + d) + p2 * __ldcg(h + 2 * D + d) + p3 * __ldcg(h + 3 * D + d);
            ss += v[u] * v[u];
        }
        ss = warp_sum(ss);
        if ((tid & 31) == 0) red[tid >> 5] = ss;
        __syncthreads();
        if (tid < 32) {
            float t = warp_sum(red[tid]);
            if (tid == 0) red[0] = rsqrtf(t / (float)D + EPS);
        }
        __syncthreads();
        float r = red[0];
#pragma unroll
        for (int u = 0; u < 5; u++) {
            int d = tid + 1024 * u;
            const float y = v[u] * r * w[d];
            x[d] = y;
            if (xq) {   // R10: q_fp8 of x (a warp holds 32 consecutive d: k_q_fp8's blocks), bf16 (exact)
                float am = fmaxf(warp_max(fabsf(y)), 1e-4f);
                float s8 = pow2ceil_f(am * (1.f / 448.f));
                xq[d] = __float2bfloat16(e4m3_rne(fminf(fmaxf(y / s8, -448.f), 448.f)) * s8);
            }
        }
        return;
    }
    {   // dots (k_hc_dot, row 0, mix j = b; j = NMIX: sum of squares), 256 threads
        const int j = b;
        const float4* xr = (const float4*)h;
        const float4* fr = (const float4*)(fn + (size_t)(j < NMIX ? j : 0) * HC * D);
        float s = 0.f;
        if (tid < 256) {
            for (int k = tid; k < HC * D / 4; k += 256) {
                float4 a = __ldcg(xr + k);
                float4 bb = j < NMIX ? fr[k] : a;
                s += a.x * bb.x + a.y * bb.y + a.z * bb.z + a.w * bb.w;
            }
            s = warp_sum(s);
            if ((tid & 31) == 0) red[tid >> 5] = s;
        }
        __syncthreads();
        if (tid < 32) {
            float t = tid < 8 ? red[tid] : 0.f;
            t = warp_sum(t);
            if (tid == 0) {
                if (j < NMIX) mix[j] = t;
                else ssq[0] = t;
                __threadfence();
                last = atomicAdd(bar + 2, 1u) == NMIX;
            }
        }
        __syncthreads();
        if (!last) return;
    }
    if (tid >= 32) return;
    if (tid == 0) bar[2] = 0;
    __threadfence();
    {   // finish (k_hc_finish, row 0): lane = tid
        const int lane = tid;
        float r = rsqrtf(__ldcg(ssq) / (float)(HC * D) + EPS);
        if (lane < HC) {
            pre_o[lane] = sigmoidf_(__ldcg(mix + lane) * r * scale[0] + base[lane]) + HC_EPS;
            post_o[lane] = 2.f * sigmoidf_(__ldcg(mix + HC + lane) * r * scale[1] + base[HC + lane]);
        }
        const int j = lane & 15;
        float c = __ldcg(mix + 2 * HC + j) * r * scale[2] + base[2 * HC + j];
        float mx = fmaxf(c, __shfl_xor_sync(0xffffffffu, c, 1));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
        float e = expf(c - mx);
        float se = e + __shfl_xor_sync(0xffffffffu, e, 1);
        se += __shfl_xor_sync(0xffffffffu, se, 2);
        c = e / se + HC_EPS;
        auto colsum = [&](float v) {
            float v0 = __shfl_sync(0xffffffffu, v, (j & 3));
            float v1 = __shfl_sync(0xffffffffu, v, (j & 3) + 4);
            float v2 = __shfl_sync(0xffffffffu, v, (j & 3) + 8);
            float v3 = __shfl_sync(0xffffffffu, v, (j & 3) + 12);
            return v0 + v1 + v2 + v3;
        };
        for (int it = 0; it < HC_ITERS; it++) {
            if (it > 0) {
                int a4 = j & ~3;
                float r0 = __shfl_sync(0xffffffffu, c, a4), r1 = __shfl_sync(0xffffffffu, c, a4 + 1),
                      r2 = __shfl_sync(0xffffffffu, c, a4 + 2), r3 = __shfl_sync(0xffffffffu, c, a4 + 3);
                c = c / (r0 + r1 + r2 + r3 + HC_EPS);
            }
            c = c / (colsum(c) + HC_EPS);
        }
        if (lane < 16) comb_o[j] = c;
    }
}

// R20 [dsv4-r20-hcfr]: k_hc_fused for n rows (2 .. MAXR, verify passes): the same 26 blocks, each looping over the
// rows; every output of row i uses the arithmetic and reduction order of the one-row kernel (= k_hc_post + k_hc_dot +
// k_hc_finish + k_hc_pre_rms of that row): bit-identical per row. The finish runs one warp per row in the last block.
template <bool POST>
__global__ void __launch_bounds__(1024) k_hc_fused_r(float* h, const float* out, const float* post_in, const float* comb_in,
                                                     const float* fn, const float* scale, const float* base, float* mix,
                                                     float* ssq, float* pre_o, float* post_o, float* comb_o,
                                                     const float* pre_x, const float* w, float* x, unsigned* bar, int n,
                                                     bf16* xq = nullptr) {
    __shared__ float red[32];
    __shared__ int last;
    const int b = blockIdx.x, tid = threadIdx.x;
    if (POST) {
        for (int t = b * 1024 + tid; t < n * D; t += gridDim.x * 1024) {
            const int i = t / D, d = t % D;
            float* hi = h + (size_t)i * HC * D + d;
            const float* pi = post_in + i * HC;
            const float* ci = comb_in + i * 16;
            float r[4] = {hi[0], hi[D], hi[2 * D], hi[3 * D]};
            float o = out[t];
            for (int k = 0; k < 4; k++)
                hi[(size_t)k * D] = pi[k] * o + (ci[0 * 4 + k] * r[0] + ci[1 * 4 + k] * r[1] + ci[2 * 4 + k] * r[2] +
                                                 ci[3 * 4 + k] * r[3]);
        }
        __syncthreads();
        if (tid == 0) {
            volatile unsigned* gen = bar + 1;
            const unsigned g0 = *gen;
            __threadfence();
            if (atomicAdd(bar, 1u) == gridDim.x - 1) {
                bar[0] = 0;
                __threadfence();
                atomicAdd(bar + 1, 1u);
            } else {
                while (*gen == g0) __nanosleep(32);
            }
            __threadfence();
        }
        __syncthreads();
    }
    if (b == NMIX + 1) {   // pre_rms (k_hc_pre_rms), row by row
        for (int i = 0; i < n; i++) {
            const float* hi = h + (size_t)i * HC * D;
            const float* px = pre_x + i * HC;
            float p0 = px[0], p1 = px[1], p2 = px[2], p3 = px[3];
            float v[5];
            float ss = 0.f;
#pragma unroll
            for (int u = 0; u < 5; u++) {
                int d = tid + 1024 * u;
                v[u] = p0 * __ldcg(hi + d) + p1 * __ldcg(hi + D + d) + p2 * __ldcg(hi + 2 * D + d) + p3 * __ldcg(hi + 3 * D + d);
                ss += v[u] * v[u];
            }
            ss = warp_sum(ss);
            __syncthreads();   // (red reused per row)
            if ((tid & 31) == 0) red[tid >> 5] = ss;
            __syncthreads();
            if (tid < 32) {
                float t = warp_sum(red[tid]);
                if (tid == 0) red[0] = rsqrtf(t / (float)D + EPS);
            }
            __syncthreads();
            float r = red[0];
#pragma unroll
            for (int u = 0; u < 5; u++) {
                int d = tid + 1024 * u;
                const float y = v[u] * r * w[d];
                x[(size_t)i * D + d] = y;
                if (xq) {
                    float am = fmaxf(warp_max(fabsf(y)), 1e-4f);
                    float s8 = pow2ceil_f(am * (1.f / 448.f));
                    xq[(size_t)i * D + d] = __float2bfloat16(e4m3_rne(fminf(fmaxf(y / s8, -448.f), 448.f)) * s8);
                }
            }
        }
        return;
    }
    {   // dots (k_hc_dot's 256-thread order), mix j = b of every row (j = NMIX: sums of squares)
        const int j = b;
        const float4* fr = (const float4*)(fn + (size_t)(j < NMIX ? j : 0) * HC * D);
        for (int i = 0; i < n; i++) {
            const float4* xr = (const float4*)(h + (size_t)i * HC * D);
            float s = 0.f;
            if (tid < 256) {
                for (int k = tid; k < HC * D / 4; k += 256) {
                    float4 a = __ldcg(xr + k);
                    float4 bb = j < NMIX ? fr[k] : a;
                    s += a.x * bb.x + a.y * bb.y + a.z * bb.z + a.w * bb.w;
                }
                s = warp_sum(s);
            }
            __syncthreads();   // (red reused per row)
            if (tid < 256 && (tid & 31) == 0) red[tid >> 5] = s;
            __syncthreads();
            if (tid < 32) {
                float t = tid < 8 ? red[tid] : 0.f;
                t = warp_sum(t);
                if (tid == 0) {
                    if (j < NMIX) mix[(size_t)i * NMIX + j] = t;
                    else ssq[i] = t;
                }
            }
        }
        if (tid == 0) {
            __threadfence();
            last = atomicAdd(bar + 2, 1u) == NMIX;
        }
        __syncthreads();
        if (!last) return;
    }
    const int i = tid >> 5;
    if (tid == 0) bar[2] = 0;
    __threadfence();
    if (i >= n) return;
    {   // finish (k_hc_finish), warp i = row i
        const int lane = tid & 31;
        const float* mi = mix + (size_t)i * NMIX;
        float r = rsqrtf(__ldcg(ssq + i) / (float)(HC * D) + EPS);
        if (lane < HC) {
            pre_o[i * HC + lane] = sigmoidf_(__ldcg(mi + lane) * r * scale[0] + base[lane]) + HC_EPS;
            post_o[i * HC + lane] = 2.f * sigmoidf_(__ldcg(mi + HC + lane) * r * scale[1] + base[HC + lane]);
        }
        const int j = lane & 15;
        float c = __ldcg(mi + 2 * HC + j) * r * scale[2] + base[2 * HC + j];
        float mx = fmaxf(c, __shfl_xor_sync(0xffffffffu, c, 1));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
        float e = expf(c - mx);
        float se = e + __shfl_xor_sync(0xffffffffu, e, 1);
        se += __shfl_xor_sync(0xffffffffu, se, 2);
        c = e / se + HC_EPS;
        auto colsum = [&](float v) {
            float v0 = __shfl_sync(0xffffffffu, v, (j & 3));
            float v1 = __shfl_sync(0xffffffffu, v, (j & 3) + 4);
            float v2 = __shfl_sync(0xffffffffu, v, (j & 3) + 8);
            float v3 = __shfl_sync(0xffffffffu, v, (j & 3) + 12);
            return v0 + v1 + v2 + v3;
        };
        for (int it = 0; it < HC_ITERS; it++) {
            if (it > 0) {
                int a4 = j & ~3;
                float r0 = __shfl_sync(0xffffffffu, c, a4), r1 = __shfl_sync(0xffffffffu, c, a4 + 1),
                      r2 = __shfl_sync(0xffffffffu, c, a4 + 2), r3 = __shfl_sync(0xffffffffu, c, a4 + 3);
                c = c / (r0 + r1 + r2 + r3 + HC_EPS);
            }
            c = c / (colsum(c) + HC_EPS);
        }
        if (lane < 16) comb_o[(size_t)i * 16 + j] = c;
    }
}

// [dsv4-dec2-hcfr2] k_hc_fused_r4: 256-thread blocks (two earlier layouts were slower: test history in the plan). Block j < NMIX + 1 = mix j for every row (k_hc_dot's block):
// thread t's 20 fn float4 are loaded at once before the rows (the old kernels' loop chained ~20 DRAM latencies), then per
// row its 20 h float4 at once and the same ordered sum (s += ...), warp sums, warp i reduces row i's 8 warp values with
// lanes 0..7 (k_hc_dot's final step). pre_rms: one block per row emulating the 1024-thread block (virtual thread
// q 256 + tid, q < 4; a virtual warp = 32 consecutive d as before). The last dot block runs the finish (warp i = row i).
// Bit-identical to k_hc_fused_r / k_hc_fused (n = 1); grid NMIX + 1 + n blocks (co-resident for the POST barrier).
inline unsigned hcfr4_grid(int n) { return (unsigned)(NMIX + 1 + n); }
template <bool POST>
__global__ void __launch_bounds__(256) k_hc_fused_r4(float* h, const float* out, const float* post_in, const float* comb_in,
                                                     const float* fn, const float* scale, const float* base, float* mix,
                                                     float* ssq, float* pre_o, float* post_o, float* comb_o,
                                                     const float* pre_x, const float* w, float* x, unsigned* bar, int n,
                                                     bf16* xq = nullptr) {
    __shared__ float red[MAXR * 8];
    __shared__ int last;
    const int b = blockIdx.x, tid = threadIdx.x, lane = tid & 31, wp = tid >> 5;
    constexpr int NK = HC * D / 4 / 256;   // 20 float4 per thread
    float4 f[NK];
    if (!POST && b < NMIX) {   // (POST: h changes first; fn does not, but its loads would hold registers across the barrier)
        const float4* fr = (const float4*)(fn + (size_t)b * HC * D);
#pragma unroll
        for (int m = 0; m < NK; m++) f[m] = fr[tid + 256 * m];
    }
    if (POST) {
        for (int t = b * 256 + tid; t < n * D; t += gridDim.x * 256) {
            const int i = t / D, d = t % D;
            float* hi = h + (size_t)i * HC * D + d;
            const float* pi = post_in + i * HC;
            const float* ci = comb_in + i * 16;
            float r[4] = {hi[0], hi[D], hi[2 * D], hi[3 * D]};
            float o = out[t];
            for (int k = 0; k < 4; k++)
                hi[(size_t)k * D] = pi[k] * o + (ci[0 * 4 + k] * r[0] + ci[1 * 4 + k] * r[1] + ci[2 * 4 + k] * r[2] +
                                                 ci[3 * 4 + k] * r[3]);
        }
        if (b < NMIX) {   // fn loads in flight across the barrier wait
            const float4* fr = (const float4*)(fn + (size_t)b * HC * D);
#pragma unroll
            for (int m = 0; m < NK; m++) f[m] = fr[tid + 256 * m];
        }
        __syncthreads();
        if (tid == 0) {
            volatile unsigned* gen = bar + 1;
            const unsigned g0 = *gen;
            __threadfence();
            if (atomicAdd(bar, 1u) == gridDim.x - 1) {
                bar[0] = 0;
                __threadfence();
                atomicAdd(bar + 1, 1u);
            } else {
                while (*gen == g0) __nanosleep(32);
            }
            __threadfence();
        }
        __syncthreads();
    }
    if (b >= NMIX + 1) {   // pre_rms (k_hc_pre_rms) of row b - NMIX - 1, 1024 virtual threads
        const int i = b - NMIX - 1;
        const float* hi = h + (size_t)i * HC * D;
        const float* px = pre_x + i * HC;
        float p0 = px[0], p1 = px[1], p2 = px[2], p3 = px[3];
        float v[4][5];
        float ssv[4];
#pragma unroll
        for (int q = 0; q < 4; q++) {
            const int vt = q * 256 + tid;
            float ss = 0.f;
#pragma unroll
            for (int u = 0; u < 5; u++) {
                int d = vt + 1024 * u;
                v[q][u] = p0 * __ldcg(hi + d) + p1 * __ldcg(hi + D + d) + p2 * __ldcg(hi + 2 * D + d) + p3 * __ldcg(hi + 3 * D + d);
                ss += v[q][u] * v[q][u];
            }
            ssv[q] = ss;
        }
        __shared__ float red32[32];
#pragma unroll
        for (int q = 0; q < 4; q++) {
            const float ss = warp_sum(ssv[q]);
            if (lane == 0) red32[(q * 256 + tid) >> 5] = ss;
        }
        __syncthreads();
        if (tid < 32) {
            float t = warp_sum(red32[tid]);
            if (tid == 0) red32[0] = rsqrtf(t / (float)D + EPS);
        }
        __syncthreads();
        float r = red32[0];
#pragma unroll
        for (int q = 0; q < 4; q++) {
            const int vt = q * 256 + tid;
#pragma unroll
            for (int u = 0; u < 5; u++) {
                int d = vt + 1024 * u;
                const float y = v[q][u] * r * w[d];
                x[(size_t)i * D + d] = y;
                if (xq) {
                    float am = fmaxf(warp_max(fabsf(y)), 1e-4f);
                    float s8 = pow2ceil_f(am * (1.f / 448.f));
                    xq[(size_t)i * D + d] = __float2bfloat16(e4m3_rne(fminf(fmaxf(y / s8, -448.f), 448.f)) * s8);
                }
            }
        }
        return;
    }
    {   // dots: block j, every row (j = NMIX: the sums of squares)
        const int j = b;
        for (int i = 0; i < n; i++) {
            const float4* xr = (const float4*)(h + (size_t)i * HC * D);
            float4 a[NK];
#pragma unroll
            for (int m = 0; m < NK; m++) a[m] = __ldcg(xr + tid + 256 * m);
            float s = 0.f;
#pragma unroll
            for (int m = 0; m < NK; m++) {
                const float4 bb = j < NMIX ? f[m] : a[m];
                // k_hc_fused_r's compiled form, spelled out (FMUL x, FFMA y, z, w, FADD): no other contraction
                const float d = __fmaf_rn(a[m].w, bb.w, __fmaf_rn(a[m].z, bb.z, __fmaf_rn(a[m].y, bb.y, __fmul_rn(a[m].x, bb.x))));
                s = __fadd_rn(s, d);
            }
            s = warp_sum(s);
            if (lane == 0) red[i * 8 + wp] = s;
        }
        __syncthreads();
        if (wp < n) {   // warp i: row i's 8 warp sums (lanes 0..7)
            const int i = wp;
            float t = lane < 8 ? red[i * 8 + lane] : 0.f;
            t = warp_sum(t);
            if (lane == 0) {
                if (j < NMIX) mix[(size_t)i * NMIX + j] = t;
                else ssq[i] = t;
                __threadfence();
            }
        }
        __syncthreads();
        if (tid == 0) last = atomicAdd(bar + 2, 1u) == NMIX;
        __syncthreads();
        if (!last) return;
    }
    const int i = wp;
    if (tid == 0) bar[2] = 0;
    __threadfence();
    if (i >= n) return;
    {   // finish (k_hc_finish), warp i = row i
        const float* mi = mix + (size_t)i * NMIX;
        float r = rsqrtf(__ldcg(ssq + i) / (float)(HC * D) + EPS);
        if (lane < HC) {
            pre_o[i * HC + lane] = sigmoidf_(__ldcg(mi + lane) * r * scale[0] + base[lane]) + HC_EPS;
            post_o[i * HC + lane] = 2.f * sigmoidf_(__ldcg(mi + HC + lane) * r * scale[1] + base[HC + lane]);
        }
        const int jj = lane & 15;
        float c = __ldcg(mi + 2 * HC + jj) * r * scale[2] + base[2 * HC + jj];
        float mx = fmaxf(c, __shfl_xor_sync(0xffffffffu, c, 1));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
        float e = expf(c - mx);
        float se = e + __shfl_xor_sync(0xffffffffu, e, 1);
        se += __shfl_xor_sync(0xffffffffu, se, 2);
        c = e / se + HC_EPS;
        auto colsum = [&](float v) {
            float v0 = __shfl_sync(0xffffffffu, v, (jj & 3));
            float v1 = __shfl_sync(0xffffffffu, v, (jj & 3) + 4);
            float v2 = __shfl_sync(0xffffffffu, v, (jj & 3) + 8);
            float v3 = __shfl_sync(0xffffffffu, v, (jj & 3) + 12);
            return v0 + v1 + v2 + v3;
        };
        for (int it = 0; it < HC_ITERS; it++) {
            if (it > 0) {
                int a4 = jj & ~3;
                float r0 = __shfl_sync(0xffffffffu, c, a4), r1 = __shfl_sync(0xffffffffu, c, a4 + 1),
                      r2 = __shfl_sync(0xffffffffu, c, a4 + 2), r3 = __shfl_sync(0xffffffffu, c, a4 + 3);
                c = c / (r0 + r1 + r2 + r3 + HC_EPS);
            }
            c = c / (colsum(c) + HC_EPS);
        }
        if (lane < 16) comb_o[(size_t)i * 16 + jj] = c;
    }
}

