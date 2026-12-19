// GLM kernels: embedding / mHC. Lines 40-239 of src/glm/glm_kernels.cu before the split.
// Holds: k_embed, embed, k_mhc_mix, mhc_mix, k_mhc_pre, k_mhc_pre_pf, mhc_pre_pf, mhc_pre.
// A piece of kernels.cu, included there inside namespace glm; not a standalone header.
// ---------------------------------------------------------------- embedding / mHC

__global__ void k_embed(const int* tok, const bf16* emb, float* R) {
    const int t = blockIdx.x;
    const bf16* e = emb + (size_t)tok[t] * H;
    float* r = R + (size_t)t * RW;
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        const float v = __bfloat162float(e[i]);
        r[i] = v; r[H + i] = v; r[2 * H + i] = v; r[3 * H + i] = v;
    }
}
void embed(const int* tok, const bf16* emb, float* R, int T, cudaStream_t st) {
    k_embed<<<T, 512, 0, st>>>(tok, emb, R);
}

// decode rows: mixraw[t][j] = fn[j] . R[t] (24 blocks per row), plain dot (the rms scale is applied in k_mhc_pre)
__global__ void k_mhc_mix(const float* R, const float* fn, float* mixraw) {
    __shared__ float sh[32];
    const int j = blockIdx.x, t = blockIdx.y;
    const float4* r = reinterpret_cast<const float4*>(R + (size_t)t * RW);
    const float4* w = reinterpret_cast<const float4*>(fn + (size_t)j * RW);
    float s = 0.f, q = 0.f;
    for (int i = threadIdx.x; i < RW / 4; i += blockDim.x) {
        const float4 a = r[i], b = w[i];
        s += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
        if (j == 0) q += a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w;
    }
    s = block_sum(s, sh);
    if (threadIdx.x == 0) mixraw[t * MIXS + j] = s;
    if (j == 0) {
        __syncthreads();
        q = block_sum(q, sh);
        if (threadIdx.x == 0) mixraw[t * MIXS + NMIX] = q;  // sum of squares of the streams
    }
}
void mhc_mix(const float* R, const float* fn, float* mixraw, int T, cudaStream_t st) {
    k_mhc_mix<<<dim3(NMIX, T), 512, 0, st>>>(R, fn, mixraw);
}

// per token: mix = mixraw / rms(R) ; pre / post / comb (Sinkhorn) ; col = sum pre_i R_i ; x = rms(col) * ln
__global__ void k_mhc_pre(const float* R, const float* mixraw, const float* base, const float* scale, const float* ln,
                          float* post, float* comb, float* xf, bf16* xb, bool has_ss, const float* ssp, const float* mixp,
                          int nbp) {
    __shared__ float sh[32];
    __shared__ float m[NMIX], pre[4], cb[16], mp[NMIX + 1];
    const int t = blockIdx.x;
    const float* r = R + (size_t)t * RW;
    if (mixp) {  // mixes and the sum of squares from the merge's per-block partials (fixed order)
        if (threadIdx.x <= NMIX) {
            float a = 0.f;
            for (int q = 0; q < nbp; q++) a += mixp[((size_t)t * nbp + q) * (NMIX + 1) + threadIdx.x];
            mp[threadIdx.x] = a;
        }
        __syncthreads();
        has_ss = true;
    }
    const float* mr = mixp ? mp : mixraw + (size_t)t * MIXS;
    float ss;
    if (has_ss) ss = mr[NMIX];
    else if (ssp) {  // partial sums of squares from the merge (16 blocks of 256 columns, fixed order)
        ss = 0.f;
        for (int j = 0; j < H / 256; j++) ss += ssp[t * (H / 256) + j];
    } else {
        ss = 0.f;
        for (int i = threadIdx.x; i < RW; i += blockDim.x) ss += r[i] * r[i];
        ss = block_sum(ss, sh);
    }
    const float inv = rsqrtf(ss / RW + EPS);
    if (threadIdx.x < NMIX) m[threadIdx.x] = mr[threadIdx.x] * inv;
    __syncthreads();
    if (threadIdx.x < 32) {
        // lane l < 16 holds comb[i = l / 4][j = l % 4]: softmax over j, then Sinkhorn with shuffles
        const int ln = threadIdx.x, i = (ln >> 2) & 3;
        if (ln < 4) {
            pre[ln] = sigm(m[ln] * scale[0] + base[ln]) + HC_EPS;
            post[t * 4 + ln] = 2.f * sigm(m[4 + ln] * scale[1] + base[4 + ln]);
        }
        float c = m[8 + (ln & 15)] * scale[2] + base[8 + (ln & 15)];
        float mx = fmaxf(c, __shfl_xor_sync(0xffffffffu, c, 1));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
        c = expf(c - mx);
        float s = c + __shfl_xor_sync(0xffffffffu, c, 1);
        s += __shfl_xor_sync(0xffffffffu, s, 2);
        c = c / s + HC_EPS;
        (void)i;
        for (int it = 0; it < SINK; it++) {
            if (it > 0) {  // row pass (sum over j: lanes xor 1, 2)
                float r = c + __shfl_xor_sync(0xffffffffu, c, 1);
                r += __shfl_xor_sync(0xffffffffu, r, 2);
                c /= r + HC_EPS;
            }
            // column pass (sum over i: lanes xor 4, 8)
            float q = c + __shfl_xor_sync(0xffffffffu, c, 4);
            q += __shfl_xor_sync(0xffffffffu, q, 8);
            c /= q + HC_EPS;
        }
        if (ln < 16) { cb[ln] = c; comb[t * 16 + ln] = c; }
    }
    __syncthreads();
    float cs = 0.f;
    float* xo = xf + (size_t)t * H;
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        const float v = pre[0] * r[i] + pre[1] * r[H + i] + pre[2] * r[2 * H + i] + pre[3] * r[3 * H + i];
        xo[i] = v;
        cs += v * v;
    }
    cs = block_sum(cs, sh);
    const float iv = rsqrtf(cs / H + EPS);
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        const float v = xo[i] * iv * ln[i];
        xo[i] = v;
        xb[(size_t)t * H + i] = __float2bfloat16(v);
    }
}
// prefill variant (round 10): 256 threads per row, the row's 4 streams loaded into registers before the mixes /
// Sinkhorn (latency overlapped), x kept in registers (no write-back and re-read of xf); mixes from the merge's
// partials mixp[t][nbp][25] (index 24: sum of squares). Same arithmetic as k_mhc_pre except the order of the rms sum.
__global__ void __launch_bounds__(256) k_mhc_pre_pf(const float* R, const float* base, const float* scale,
                                                    const float* ln, float* post, float* comb, float* xf, bf16* xb,
                                                    const float* mixp, int nbp) {
    __shared__ float sh[32];
    __shared__ float m[NMIX], pre[4], mp[NMIX + 1];
    const int t = blockIdx.x, tid = threadIdx.x;
    const float4* r4 = reinterpret_cast<const float4*>(R + (size_t)t * RW);
    float4 x[4][4];  // [stream][k]: columns 4 tid + 1024 k
#pragma unroll
    for (int i = 0; i < 4; i++)
#pragma unroll
        for (int k = 0; k < 4; k++) x[i][k] = r4[i * (H / 4) + tid + 256 * k];
    if (tid <= NMIX) {
        float a = 0.f;
        for (int q = 0; q < nbp; q++) a += mixp[((size_t)t * nbp + q) * (NMIX + 1) + tid];
        mp[tid] = a;
    }
    __syncthreads();
    const float inv = rsqrtf(mp[NMIX] / RW + EPS);
    if (tid < NMIX) m[tid] = mp[tid] * inv;
    __syncthreads();
    if (tid < 32) {
        const int lnn = tid;
        if (lnn < 4) {
            pre[lnn] = sigm(m[lnn] * scale[0] + base[lnn]) + HC_EPS;
            post[t * 4 + lnn] = 2.f * sigm(m[4 + lnn] * scale[1] + base[4 + lnn]);
        }
        float c = m[8 + (lnn & 15)] * scale[2] + base[8 + (lnn & 15)];
        float mx = fmaxf(c, __shfl_xor_sync(0xffffffffu, c, 1));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
        c = expf(c - mx);
        float s = c + __shfl_xor_sync(0xffffffffu, c, 1);
        s += __shfl_xor_sync(0xffffffffu, s, 2);
        c = c / s + HC_EPS;
        for (int it = 0; it < SINK; it++) {
            if (it > 0) {
                float rr = c + __shfl_xor_sync(0xffffffffu, c, 1);
                rr += __shfl_xor_sync(0xffffffffu, rr, 2);
                c /= rr + HC_EPS;
            }
            float q = c + __shfl_xor_sync(0xffffffffu, c, 4);
            q += __shfl_xor_sync(0xffffffffu, q, 8);
            c /= q + HC_EPS;
        }
        if (lnn < 16) comb[t * 16 + lnn] = c;
    }
    __syncthreads();
    const float p0 = pre[0], p1 = pre[1], p2 = pre[2], p3 = pre[3];
    float4 v[4];
    float cs = 0.f;
#pragma unroll
    for (int k = 0; k < 4; k++) {
        v[k].x = p0 * x[0][k].x + p1 * x[1][k].x + p2 * x[2][k].x + p3 * x[3][k].x;
        v[k].y = p0 * x[0][k].y + p1 * x[1][k].y + p2 * x[2][k].y + p3 * x[3][k].y;
        v[k].z = p0 * x[0][k].z + p1 * x[1][k].z + p2 * x[2][k].z + p3 * x[3][k].z;
        v[k].w = p0 * x[0][k].w + p1 * x[1][k].w + p2 * x[2][k].w + p3 * x[3][k].w;
        cs += v[k].x * v[k].x + v[k].y * v[k].y + v[k].z * v[k].z + v[k].w * v[k].w;
    }
    cs = block_sum(cs, sh);
    const float iv = rsqrtf(cs / H + EPS);
    const float4* l4 = reinterpret_cast<const float4*>(ln);
    float4* xo = reinterpret_cast<float4*>(xf + (size_t)t * H);
    uint2* xbo = reinterpret_cast<uint2*>(xb + (size_t)t * H);
#pragma unroll
    for (int k = 0; k < 4; k++) {
        const int c4 = tid + 256 * k;
        const float4 w = l4[c4];
        const float4 o = make_float4(v[k].x * iv * w.x, v[k].y * iv * w.y, v[k].z * iv * w.z, v[k].w * iv * w.w);
        xo[c4] = o;
        const bf162 a = __floats2bfloat162_rn(o.x, o.y), b = __floats2bfloat162_rn(o.z, o.w);
        xbo[c4] = make_uint2(*reinterpret_cast<const unsigned*>(&a), *reinterpret_cast<const unsigned*>(&b));
    }
}
void mhc_pre_pf(const float* R, const float* base, const float* scale, const float* ln, float* post, float* comb,
                float* xf, bf16* xb, int T, const float* mixp, int nbp, cudaStream_t st) {
    k_mhc_pre_pf<<<T, 256, 0, st>>>(R, base, scale, ln, post, comb, xf, xb, mixp, nbp);
}
void mhc_pre(const float* R, const float* mixraw, const float* base, const float* scale, const float* ln, float* post,
             float* comb, float* xf, bf16* xb, int T, cudaStream_t st, bool has_ss, const float* ssp, const float* mixp,
             int nbp) {
    k_mhc_pre<<<T, 1024, 0, st>>>(R, mixraw, base, scale, ln, post, comb, xf, xb, has_ss, ssp, mixp, nbp);
}

