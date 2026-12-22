// ---------------------------------------------------------------- small GPU kernels & BLAS helpers

static __global__ void k_f2bf2(const float* src, int sld, bf16* dst, int dld, int rows, int cols) {
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < (size_t)rows * cols;
         i += (size_t)gridDim.x * blockDim.x) {
        const int r = (int)(i / (size_t)cols), cc = (int)(i % (size_t)cols);
        dst[(size_t)r * dld + cc] = __float2bfloat16(src[(size_t)r * sld + cc]);
    }
}

static __global__ void k_fill_f32(float* dst, float v, size_t n) {
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
        dst[i] = v;
}

static __global__ void k_set_i32(int* arr, int idx, int val) { arr[idx] = val; }

static __global__ void k_evict_range(int* arr, int lo, int hi) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e < NE && arr[e] >= lo && arr[e] < hi) arr[e] = -1;
}

// [hy4-v2] Load-time GPU BF16 -> compressed-tensors group-128 symmetric INT8 quantizer (for post-absorption a_wq_abs)
static __global__ void k_quant_bf16_g128_i32(const bf16* __restrict__ w, int N, int K,
                                             int32_t* __restrict__ out_pk, bf16* __restrict__ out_sc) {
    const int ng = K >> 7;
    const size_t gid = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (gid >= (size_t)N * ng) return;
    const int row = (int)(gid / (size_t)ng);
    const int g = (int)(gid % (size_t)ng);
    const bf16* src = w + (size_t)row * K + g * 128 + lane * 4;
    float v[4];
    float am = 0.f;
#pragma unroll
    for (int u = 0; u < 4; u++) {
        v[u] = __bfloat162float(src[u]);
        am = fmaxf(am, fabsf(v[u]));
    }
    am = warp_max(am);
    float best_err = FLT_MAX;
    float best_s = 1.f;
    bf16 best_sb = __float2bfloat16(0.f);
    if (am > 0.f) {
        for (int step = 0; step <= 16; step++) {
            const float ratio = 1.f - 0.20f * ((float)step / 16.f);
            bf16 sb = __float2bfloat16(am * (ratio / 127.f));
            float s = __bfloat162float(sb);
            if (!(s > 0.f)) {
                sb = __float2bfloat16(1.e-37f);
                s = __bfloat162float(sb);
            }
            float e = 0.f;
#pragma unroll
            for (int u = 0; u < 4; u++) {
                const float q = fminf(fmaxf(rintf(v[u] / s), -127.f), 127.f);
                const float d = fabsf(q * s - v[u]);
                e += d * d * sqrtf(d);
            }
            e = warp_sum(e);
            if (e < best_err) {
                best_err = e;
                best_s = s;
                best_sb = sb;
            }
        }
    }
    uint32_t pk = 0;
#pragma unroll
    for (int u = 0; u < 4; u++) {
        const int qi = (am == 0.f) ? 0 : (int)rintf(fminf(fmaxf(v[u] / best_s, -127.f), 127.f));
        pk |= ((uint32_t)(qi + 128) & 0xFFu) << (8 * u);
    }
    out_pk[(size_t)row * (K >> 2) + g * 32 + lane] = (int32_t)pk;
    if (lane == 0) out_sc[(size_t)row * ng + g] = best_sb;
}

static void rms(cudaStream_t s, const float* x, int ldx, const float* w, float* y, int ldy, int n, int K) {
    if (n > 0) k_rms<<<n, 256, 0, s>>>(x, ldx, w, y, ldy, K);
}

static void rope(cudaStream_t s, float* x, int ldx, int n, int nh, int hd, const float* inv_freq, int pos0,
                 int pstride = 1, int inv = 0, const int* rope3 = nullptr) {
    if (n > 0) k_rope_otf<<<n, 256, 0, s>>>(x, ldx, n, nh, hd, inv_freq, pos0, pstride, inv, rope3);
}

static void gemm_bf16(cublasHandle_t h, const bf16* X, int ldx, const bf16* W, int ldw, float* C, int ldc, int n, int N,
                      int K) {
    const float one = 1.f, zero = 0.f;
    const cublasStatus_t st =
        cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, N, n, K, &one, W, CUDA_R_16BF, ldw, X, CUDA_R_16BF, ldx, &zero, C,
                     CUDA_R_32F, ldc, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    if (st != CUBLAS_STATUS_SUCCESS) {
        size_t fb = 0, tb = 0;
        cudaMemGetInfo(&fb, &tb);
        DCHECK(false, "gemm_bf16 %d x %d x %d failed: cublas=%d cuda=%s vram_free=%.1f/%.1f MB",
               n, N, K, (int)st, cudaGetErrorString(cudaGetLastError()), fb / 1e6, tb / 1e6);
    }
}

static void sgemm(cublasHandle_t h, const float* X, int ldx, const float* W, int ldw, float* C, int ldc, int n, int N,
                  int K) {
    const float one = 1.f, zero = 0.f;
    const cublasStatus_t st = cublasSgemm(h, CUBLAS_OP_T, CUBLAS_OP_N, N, n, K, &one, W, ldw, X, ldx, &zero, C, ldc);
    if (st != CUBLAS_STATUS_SUCCESS) {
        size_t fb = 0, tb = 0;
        cudaMemGetInfo(&fb, &tb);
        DCHECK(false, "sgemm %d x %d x %d failed: cublas=%d cuda=%s vram_free=%.1f/%.1f MB",
               n, N, K, (int)st, cudaGetErrorString(cudaGetLastError()), fb / 1e6, tb / 1e6);
    }
}

static void rope_inv_freqs(int kind, float out[32]) {
    const double base = kind ? 10000000.0 : 10000.0;
    for (int j = 0; j < 32; j++) out[j] = 1.f / powf((float)base, (float)(2 * j) / (float)RD);
}

// Tensor upload helpers (all strictly checked for dtype and shape)
static float* up_f32(const TensorInfo& t, int r0 = 0, int nr = -1) {
    const size_t cols = (t.shape.size() == 2) ? (size_t)t.shape[1] : 1;
    const size_t nrows = (nr < 0) ? ((size_t)t.shape[0] - (size_t)r0) : (size_t)nr;
    const size_t n = nrows * cols;
    std::vector<float> buf(n);
    if (t.dtype == "F32") {
        memcpy(buf.data(), t.data + (size_t)r0 * cols * 4, n * 4);
    } else if (t.dtype == "BF16") {
        const uint16_t* s = (const uint16_t*)t.data + (size_t)r0 * cols;
        for (size_t i = 0; i < n; i++) {
            uint32_t u = (uint32_t)s[i] << 16;
            memcpy(&buf[i], &u, 4);
        }
    } else {
        DCHECK(false, "up_f32: unsupported dtype %s", t.dtype.c_str());
    }
    float* d = (float*)dmalloc(n * 4);
    DCK(cudaMemcpy(d, buf.data(), n * 4, cudaMemcpyHostToDevice));
    return d;
}

static const bf16* up_bf16_rows(const TensorInfo& t, int r0 = 0, int nr = -1) {
    DCHECK(t.dtype == "BF16" && t.shape.size() == 2, "up_bf16_rows: expected 2D BF16, got %s dim %zu",
           t.dtype.c_str(), t.shape.size());
    const size_t K = (size_t)t.shape[1];
    const size_t rows = (nr < 0) ? ((size_t)t.shape[0] - (size_t)r0) : (size_t)nr;
    const size_t nb = rows * K * 2;
    bf16* d = (bf16*)dmalloc(nb);
    DCK(cudaMemcpy(d, t.data + (size_t)r0 * K * 2, nb, cudaMemcpyHostToDevice));
    return d;
}

static const bf16* up_bf16_cols(const TensorInfo& t, int c0, int nc) {
    DCHECK(t.dtype == "BF16" && t.shape.size() == 2, "up_bf16_cols: expected 2D BF16, got %s dim %zu",
           t.dtype.c_str(), t.shape.size());
    const size_t N = (size_t)t.shape[0], K = (size_t)t.shape[1];
    DCHECK(c0 >= 0 && nc > 0 && (size_t)(c0 + nc) <= K, "up_bf16_cols: [%d, %d) out of K=%zu", c0, c0 + nc, K);
    const size_t nb = N * (size_t)nc * 2;
    if (c0 == 0 && (size_t)nc == K) {
        bf16* d = (bf16*)dmalloc(nb);
        DCK(cudaMemcpy(d, t.data, nb, cudaMemcpyHostToDevice));
        return d;
    }
    std::vector<uint16_t> tmp(N * (size_t)nc);
    const uint16_t* src = (const uint16_t*)t.data;
    for (size_t r = 0; r < N; r++) memcpy(&tmp[r * (size_t)nc], src + r * K + c0, (size_t)nc * 2);
    bf16* d = (bf16*)dmalloc(nb);
    DCK(cudaMemcpy(d, tmp.data(), nb, cudaMemcpyHostToDevice));
    return d;
}

