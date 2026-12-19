// 27B tensor-core attention: bench and precision helpers. Lines 3794-3890 of attn_prefill.cu before the q27 split.
// Holds: pf_hash, pattn_fill, pattn_reference.
// Piece of attn_prefill.cu, included there at file scope, last; not a standalone file.
// ---------------------------------------------------------------- bench / precision helpers
namespace {
__device__ __forceinline__ unsigned pf_hash(unsigned x) {
    x ^= x >> 16; x *= 0x7feb352dU; x ^= x >> 15; x *= 0x846ca68bU; x ^= x >> 16;
    return x;
}
__device__ __forceinline__ float pf_normal(size_t i, unsigned seed) {
    const unsigned a = pf_hash((unsigned)i * 2u + seed * 0x9e3779b9u), b = pf_hash((unsigned)(i >> 31) ^ a ^ 0x68e31da4u);
    const float u1 = (a >> 8) * (1.f / 16777216.f) + 1e-7f, u2 = (b >> 8) * (1.f / 16777216.f);
    return sqrtf(-2.f * logf(u1)) * cospif(2.f * u2);
}
__global__ void pattn_fill_kernel(void* p, size_t n, int kind, float scale, unsigned seed) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        const float x = pf_normal(i, seed) * scale;
        if (kind == 0) {  // e4m3 (|x| <= 448), round to nearest via fp32 -> e4m3 by hand
            float a = fminf(fabsf(x), 448.f);
            unsigned char b = 0;
            if (a >= 0.015625f) {  // normal: exponent e - 7
                int e;
                float f = frexpf(a, &e);         // a = f * 2^e, f in [0.5, 1)
                int mant = __float2int_rn((f * 2.f - 1.f) * 8.f);  // 3 bits
                int ex = e - 1 + 7;
                if (mant == 8) { mant = 0; ex++; }
                if (ex > 15 || (ex == 15 && mant == 7)) { ex = 15; mant = 6; }
                b = (unsigned char)((ex << 3) | mant);
            } else {  // subnormal: m * 2^-9
                b = (unsigned char)min(7, __float2int_rn(a * 512.f));
            }
            if (x < 0 && b) b |= 0x80;
            reinterpret_cast<unsigned char*>(p)[i] = b;
        } else {
            reinterpret_cast<bf16*>(p)[i] = __float2bfloat16(x);
        }
    }
}
__device__ __forceinline__ float e4m3_to_float(unsigned char b) {
    const int s = b >> 7, e = (b >> 3) & 15, mm = b & 7;
    const float v = e ? ldexpf(1.f + mm / 8.f, e - 7) : ldexpf(mm / 8.f, -6);
    return s ? -v : v;
}
// block = (row, head), 256 threads: fp32 scores in shared memory chunks, two passes
__global__ void pattn_ref_kernel(const bf16* __restrict__ q, const unsigned char* __restrict__ kc,
                                 const unsigned char* __restrict__ vc, const AttnShape s, const int* __restrict__ pos,
                                 int r0, float* __restrict__ ref) {
    const int row = r0 + blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    const int kv = s.q2kv[h];
    const PosMap pm = s.kv_pm[kv];
    const int qp = pos[0] + row;
    const int L = pm_rank(pm, qp + 1);  // local keys with position <= qp
    __shared__ float qs[256];
    __shared__ float red[8];
    __shared__ float sc[1024];
    qs[d] = __bfloat162float(q[((size_t)row * s.nq + h) * 256 + d]);
    __syncthreads();
    const unsigned char* kb = kc + head_rows(s, kv, s.max_t) * 256;
    const unsigned char* vb = vc + head_rows(s, kv, s.max_t) * 256;
    const int warp = d >> 5, lane = d & 31;
    float mx = -FLT_MAX, den = 0.f, acc = 0.f;
    for (int c0 = 0; c0 < L; c0 += 1024) {
        const int n = min(1024, L - c0);
        for (int j = warp; j < n; j += 8) {  // warp per key
            const unsigned char* kr = kb + (size_t)(c0 + j) * 256;
            float a = 0.f;
            for (int e = lane; e < 256; e += 32) a += qs[e] * e4m3_to_float(kr[e]);
            for (int o = 16; o; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
            if (lane == 0) sc[j] = a * s.ks * 0.0625f;
        }
        __syncthreads();
        float cm = mx;
        for (int j = 0; j < n; j++) cm = fmaxf(cm, sc[j]);
        const float f = expf(mx - cm);
        acc *= f;
        den *= f;
        for (int j = 0; j < n; j++) {
            const float p = expf(sc[j] - cm);
            den += p;
            acc += p * e4m3_to_float(vb[(size_t)(c0 + j) * 256 + d]) * s.vs;
        }
        mx = cm;
        __syncthreads();
    }
    (void)red;
    ref[((size_t)blockIdx.x * s.nq + h) * 256 + d] = acc / den;
}
}  // namespace

void pattn_fill(void* p, size_t n, int kind, float scale, unsigned seed, cudaStream_t st) {
    pattn_fill_kernel<<<1024, 256, 0, st>>>(p, n, kind, scale, seed);
    CUDA_CHECK(cudaGetLastError());
}
void pattn_reference(const bf16* q, const void* kc, const void* vc, const AttnShape& s, const int* pos, int m,
                     int r0, int nr, float* ref, cudaStream_t st) {
    (void)m;
    pattn_ref_kernel<<<dim3(nr, s.nq), 256, 0, st>>>(q, (const unsigned char*)kc, (const unsigned char*)vc, s, pos, r0,
                                                     ref);
    CUDA_CHECK(cudaGetLastError());
}
