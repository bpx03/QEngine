// GLM kernels: MTP (layer 45, no mHC). Lines 3371-3420 of src/glm/glm_kernels.cu before the split.
// Holds: k_mtp_in, mtp_in, k_add_rms, add_rms.
// A piece of kernels.cu, included there inside namespace glm after step_w8a8.cuh; not a standalone header.
// ---------------------------------------------------------------- MTP (layer 45, no mHC)

// xcat[t] = bf16([enorm(emb(tok[t])), hnorm(h[t])]) ; one block per row
__global__ void k_mtp_in(const int* tok, const bf16* emb, const float* h, const float* enw, const float* hnw, bf16* xcat) {
    __shared__ float sh[32];
    const int t = blockIdx.x;
    const bf16* e = emb + (size_t)tok[t] * H;
    const float* hr = h + (size_t)t * H;
    float se = 0.f, shh = 0.f;
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        const float a = __bfloat162float(e[i]);
        se += a * a;
        shh += hr[i] * hr[i];
    }
    se = block_sum(se, sh);
    shh = block_sum(shh, sh);
    const float ie = rsqrtf(se / H + EPS), ih = rsqrtf(shh / H + EPS);
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        xcat[(size_t)t * 2 * H + i] = __float2bfloat16(__bfloat162float(e[i]) * ie * enw[i]);
        xcat[(size_t)t * 2 * H + H + i] = __float2bfloat16(hr[i] * ih * hnw[i]);
    }
}
void mtp_in(const int* tok, const bf16* emb, const float* h, const float* enw, const float* hnw, bf16* xcat, int T,
            cudaStream_t st) {
    k_mtp_in<<<T, 512, 0, st>>>(tok, emb, h, enw, hnw, xcat);
}
// optional x += a first; then xf / xb = rms(x) * w
__global__ void k_add_rms(float* x, const float* a, const float* w, float* xf, bf16* xb) {
    __shared__ float sh[32];
    const int t = blockIdx.x;
    float* r = x + (size_t)t * H;
    float s = 0.f;
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        float v = r[i];
        if (a) { v += a[(size_t)t * H + i]; r[i] = v; }
        s += v * v;
    }
    s = block_sum(s, sh);
    if (!w) return;
    const float iv = rsqrtf(s / H + EPS);
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        const float v = r[i] * iv * w[i];
        if (xf) xf[(size_t)t * H + i] = v;
        if (xb) xb[(size_t)t * H + i] = __float2bfloat16(v);
    }
}
void add_rms(float* x, const float* a, const float* w, float* xf, bf16* xb, int T, cudaStream_t st) {
    k_add_rms<<<T, 512, 0, st>>>(x, a, w, xf, xb);
}

