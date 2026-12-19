// GLM kernels: MLP / MoE: glu, expert dequant, gather / scatter. Lines 2467-2569 of src/glm/glm_kernels.cu before the split.
// Holds: k_glu, glu, k_deq_gu, k_deq_d, deq_expert, deq_expert16, k_gather16, gather_rows16, k_glu16, glu16, k_scatter16, scatter_add16, k_gather and more (each top-level name is in the piece).
// A piece of kernels.cu, included there inside namespace glm after router.cuh; not a standalone header.
__global__ void k_glu(const float* gu, bf16* out, int n, int ldgu) {
    const int t = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float g = fminf(gu[(size_t)t * ldgu + i], CLAMP);
    const float u = fminf(fmaxf(gu[(size_t)t * ldgu + n + i], -CLAMP), CLAMP);
    out[(size_t)t * n + i] = __float2bfloat16(silu(g) * u);
}
void glu(const float* gu, bf16* out, int n, int T, cudaStream_t st, int ldgu) {
    k_glu<<<dim3((n + 255) / 256, T), 256, 0, st>>>(gu, out, n, ldgu < 0 ? 2 * n : ldgu);
}

// dequantize an expert slice to bf16 for the GEMM path. gate/up: qweight [512][ld] i32 (cols c0..c0+n), scales
// [32][ld] f16 -> W [2n][4096] (gate rows then up rows). down: qweight rows [r0/8 ..) of [*][4096], scales rows r0/128..
// -> W [4096][n]
template <class OT>
__global__ void k_deq_gu(const int* gq, const __half* gs, const int* uq, const __half* us, int ld, int c0, int n,
                         OT* W) {
    // block: 32 output rows (cols of q) x 256 k ; thread handles one (row, k-octet)
    const int col = blockIdx.x * 32 + (threadIdx.x & 31);
    const int k8 = blockIdx.y * 8 + (threadIdx.x >> 5);  // octet index 0..511
    const int which = blockIdx.z;
    if (col >= n) return;
    const int* q = which ? uq : gq;
    const __half* s = which ? us : gs;
    const unsigned w = (unsigned)q[(size_t)k8 * ld + c0 + col];
    const float sc = __half2float(s[(size_t)(k8 / 16) * ld + c0 + col]);
    OT* o = W + ((size_t)which * n + col) * H + k8 * 8;
    __align__(16) OT v[8];
#pragma unroll
    for (int j = 0; j < 8; j++) v[j] = (OT)((float)((int)((w >> (4 * j)) & 15) - 8) * sc);
    *reinterpret_cast<uint4*>(o) = *reinterpret_cast<uint4*>(v);
}
template <class OT>
__global__ void k_deq_d(const int* dq, const __half* ds, int r0, int n, OT* W) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;  // output row (hidden) 0..4095
    const int k8 = blockIdx.y;                                // octet of the slice's K (n / 8)
    const unsigned w = (unsigned)dq[(size_t)(r0 / 8 + k8) * H + col];
    const float sc = __half2float(ds[(size_t)((r0 + k8 * 8) / 64) * H + col]);
    __align__(16) OT v[8];
#pragma unroll
    for (int j = 0; j < 8; j++) v[j] = (OT)((float)((int)((w >> (4 * j)) & 15) - 8) * sc);
    *reinterpret_cast<uint4*>(W + (size_t)col * n + k8 * 8) = *reinterpret_cast<uint4*>(v);
}
void deq_expert(const XPtr& x, int n, bf16* Wgu, bf16* Wd, cudaStream_t st) {
    k_deq_gu<bf16><<<dim3((n + 31) / 32, 512 / 8, 2), 256, 0, st>>>(x.gq, x.gs, x.uq, x.us, x.ld, x.c0, n, Wgu);
    k_deq_d<bf16><<<dim3(H / 256, n / 8), 256, 0, st>>>(x.dq, x.ds, x.r0, n, Wd);
}
void deq_expert16(const XPtr& x, int n, __half* Wgu, __half* Wd, cudaStream_t st) {
    k_deq_gu<__half><<<dim3((n + 31) / 32, 512 / 8, 2), 256, 0, st>>>(x.gq, x.gs, x.uq, x.us, x.ld, x.c0, n, Wgu);
    k_deq_d<__half><<<dim3(H / 256, n / 8), 256, 0, st>>>(x.dq, x.ds, x.r0, n, Wd);
}
// FP16 path of the prefill expert GEMMs: gather bf16 rows -> fp16, glu fp16 -> fp16, scatter from fp16
__global__ void k_gather16(const bf16* x, const int* rows, __half* out) {
    const int i = blockIdx.x;
    const bf16* s = x + (size_t)rows[i] * H;
    __half* d = out + (size_t)i * H;
    for (int j = threadIdx.x; j < H; j += blockDim.x) d[j] = __float2half(__bfloat162float(s[j]));
}
void gather_rows16(const bf16* x, const int* rows, __half* out, int n, cudaStream_t st) {
    if (n) k_gather16<<<n, 256, 0, st>>>(x, rows, out);
}
__global__ void k_glu16(const __half* gu, __half* out, int n) {
    const int t = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float g = fminf(__half2float(gu[(size_t)t * 2 * n + i]), CLAMP);
    const float u = fminf(fmaxf(__half2float(gu[(size_t)t * 2 * n + n + i]), -CLAMP), CLAMP);
    out[(size_t)t * n + i] = __float2half(silu(g) * u);
}
void glu16(const __half* gu, __half* out, int n, int T, cudaStream_t st) {
    k_glu16<<<dim3((n + 255) / 256, T), 256, 0, st>>>(gu, out, n);
}
__global__ void k_scatter16(float* out, const __half* y, const int* rows, const float* w) {
    const int i = blockIdx.x;
    float* d = out + (size_t)rows[i] * H;
    const __half* s = y + (size_t)i * H;
    const float ww = w[i];
    for (int j = threadIdx.x; j < H; j += blockDim.x) d[j] += ww * __half2float(s[j]);
}
void scatter_add16(float* out, const __half* y, const int* rows, const float* w, int n, cudaStream_t st) {
    if (n) k_scatter16<<<n, 256, 0, st>>>(out, y, rows, w);
}

// rows gather / weighted scatter-add (sequential per expert -> deterministic)
__global__ void k_gather(const bf16* x, const int* rows, bf16* out) {
    const int i = blockIdx.x;
    const uint4* s = reinterpret_cast<const uint4*>(x + (size_t)rows[i] * H);
    uint4* d = reinterpret_cast<uint4*>(out + (size_t)i * H);
    for (int j = threadIdx.x; j < H / 8; j += blockDim.x) d[j] = s[j];
}
void gather_rows(const bf16* x, const int* rows, bf16* out, int n, cudaStream_t st) {
    if (n) k_gather<<<n, 256, 0, st>>>(x, rows, out);
}
__global__ void k_scatter(float* out, const float* y, const int* rows, const float* w) {
    const int i = blockIdx.x;
    float* d = out + (size_t)rows[i] * H;
    const float* s = y + (size_t)i * H;
    const float ww = w[i];
    for (int j = threadIdx.x; j < H; j += blockDim.x) d[j] += ww * s[j];
}
void scatter_add(float* out, const float* y, const int* rows, const float* w, int n, cudaStream_t st) {
    if (n) k_scatter<<<n, 256, 0, st>>>(out, y, rows, w);
}

