// Inkling engine: expert down (MXFP8), f2bf, argmax. Lines 3456-3612 of src/inkling/ink.cu before the split.
// Holds: A_dn8, b_dn8, k_dn8, k_dn8r, k_dn8pp, k_f2bf, k_argmax.
// A piece of engine.cu, included there inside namespace ink after moe_dn.cuh; not a standalone header.

struct A_dn8 {
    const uint8_t* cod;
    const uint8_t* scl;
    const float* act;
    const int* ids;
    float* out;
    float* cst;
    const float* cw;
    const float* add;
    int tfast;
    int ua = 0, nu = I / 32;   // [ink-tp-dec1] as A_dn4
    TpPush pp{};               // [ink-tpf-ppush] k_dn8pp
};
template <bool PP = false>
__device__ __forceinline__ void b_dn8(const A_dn8& A_, const dim3 bid_, const dim3 gdim_) {
    const auto& cod = A_.cod;
    const auto& scl = A_.scl;
    const auto& act = A_.act;
    const auto& ids = A_.ids;
    const auto& out = A_.out;
    const auto& cst = A_.cst;
    const auto& cw = A_.cw;
    const auto& add = A_.add;

    const int t = bid_.y, lane = threadIdx.x & 31, r = bid_.x * 8 + (threadIdx.x >> 5);
    const int NB = 2 * A_.nu;   // 72 blocks of 16 per row (the rank's: 2 nu, from column 32 ua)
    unsigned ptag = 0u;
    TpConvPre cpre;
    if constexpr (PP) {
        ptag = tp_push_tag(A_.pp);
        if (A_.pp.np && lane == 0) tp_conv_pre(A_.pp, r, cpre);   // [ink-tpf-pred]
    }
    __shared__ int sid[TOPK];
    if (threadIdx.x < TOPK) sid[threadIdx.x] = ids[t * TOPK + threadIdx.x];
    BSYNC(256);
    float acc = 0.f;
    int s = lane / NB, b = lane % NB;   // (slot, block) of j = lane + 32 k, stepped without a division
#pragma unroll 6
    for (int j = lane; j < TOPK * NB; j += 32) {
        const size_t row = (size_t)sid[s] * H + r;
        acc += fp8dot16(*(const uint4*)(cod + row * (NB * 16) + b * 16), act + ((size_t)t * TOPK + s) * I + 32 * A_.ua + b * 16) *
               __uint_as_float((uint32_t)scl[row * A_.nu + (b >> 1)] << 23);
        b += 32;
        while (b >= NB) {
            b -= NB;
            s++;
        }
    }
    acc = warp_sum(acc);
    if (lane == 0) {
        if (cst) out[r] = conv1(acc * 256.f, r, cst, cw, add);
        else {
            if constexpr (PP) {   // T == 1 (host rule)
                tp_push1(A_.pp, ptag, r, acc * 256.f);
                if (A_.pp.np) {   // [ink-tpf-pred] sum + conv here
                    float sm;
                    if (tp_reduce1(A_.pp, ptag, r, acc * 256.f, sm)) tp_conv_fin(A_.pp, r, sm, cpre);
                } else
                    out[(size_t)t * H + r] = acc * 256.f;
            } else
                out[(size_t)t * H + r] = acc * 256.f;
        }
    }
}
__global__ void __launch_bounds__(256) k_dn8(const __grid_constant__ A_dn8 A_) {
    b_dn8<>(A_, A_.tfast ? dim3(blockIdx.y, blockIdx.x, 0) : dim3(blockIdx), gridDim);
}
// [ink-tp-x8sh] MXFP8 down of row steps: a warp owns RW hidden rows that share each act unit load (b_dn8 is L1-bound
// like b_gu8: 4 B of fp32 act per weight byte, used for one row). Per row the b_dn8 lane list and order: bitwise.
// grid (T, H / (8 RW)).
template <int RW>
__global__ void __launch_bounds__(256) k_dn8r(const __grid_constant__ A_dn8 A_) {
    const int t = blockIdx.x, lane = threadIdx.x & 31, r0 = (blockIdx.y * 8 + (threadIdx.x >> 5)) * RW;
    const int NB = 2 * A_.nu;
    __shared__ int sid[TOPK];
    if (threadIdx.x < TOPK) sid[threadIdx.x] = A_.ids[t * TOPK + threadIdx.x];
    BSYNC(256);
    float acc[RW];
#pragma unroll
    for (int q = 0; q < RW; q++) acc[q] = 0.f;
    int s = lane / NB, b = lane % NB;
#pragma unroll 3
    for (int j = lane; j < TOPK * NB; j += 32) {
        float xr[16];
        const float4* ap = (const float4*)(A_.act + ((size_t)t * TOPK + s) * I + 32 * A_.ua + b * 16);
#pragma unroll
        for (int k = 0; k < 4; k++) *(float4*)(xr + 4 * k) = ap[k];
        const size_t row = (size_t)sid[s] * H + r0;
        uint4 w[RW];
        uint8_t sc[RW];
#pragma unroll
        for (int q = 0; q < RW; q++) {
            w[q] = *(const uint4*)(A_.cod + (row + q) * (NB * 16) + b * 16);
            sc[q] = A_.scl[(row + q) * A_.nu + (b >> 1)];
        }
#pragma unroll
        for (int q = 0; q < RW; q++) acc[q] += fp8dot16(w[q], xr) * __uint_as_float((uint32_t)sc[q] << 23);
        b += 32;
        while (b >= NB) {
            b -= NB;
            s++;
        }
    }
#pragma unroll
    for (int q = 0; q < RW; q++) acc[q] = warp_sum(acc[q]);
    if (lane < RW) {
        float v = acc[0];
#pragma unroll
        for (int q = 1; q < RW; q++)
            if (lane == q) v = acc[q];
        A_.out[(size_t)t * H + r0 + lane] = v * 256.f;
    }
}
__global__ void __launch_bounds__(256) k_dn8pp(const __grid_constant__ A_dn8 A_) {   // [ink-tpf-ppush] plain step, TP producer push
    b_dn8<true>(A_, dim3(blockIdx), gridDim);
}


__global__ void k_f2bf(const float* x, bf16* y, size_t n) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = __float2bfloat16(x[i]);
}

__global__ void __launch_bounds__(1024) k_argmax(const float* x, int n, int* out) {
    __shared__ float bv[32];
    __shared__ int bi[32];
    float v = -INFINITY;
    int id = 0;
    for (int i = threadIdx.x; i < n; i += 1024)
        if (x[i] > v) {
            v = x[i];
            id = i;
        }
    for (int o = 16; o; o >>= 1) {
        const float v2 = __shfl_xor_sync(0xffffffffu, v, o);
        const int i2 = __shfl_xor_sync(0xffffffffu, id, o);
        if (v2 > v || (v2 == v && i2 < id)) {
            v = v2;
            id = i2;
        }
    }
    if ((threadIdx.x & 31) == 0) {
        bv[threadIdx.x >> 5] = v;
        bi[threadIdx.x >> 5] = id;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int j = 1; j < 32; j++)
            if (bv[j] > v || (bv[j] == v && bi[j] < id)) {
                v = bv[j];
                id = bi[j];
            }
        *out = id;
    }
}

