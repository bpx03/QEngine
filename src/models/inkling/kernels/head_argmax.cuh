// Inkling engine: argmax over the head GEMV's block maxima. Lines 2638-2686 of src/inkling/ink.cu before the split.
// Holds: A_argmax2, b_argmax2, k_argmax2.
// A piece of engine.cu, included there inside namespace ink after format_g15.cuh; not a standalone header.
// argmax over the head GEMV's block maxima (ties: lower row)
struct A_argmax2 {
    const float* bmax;
    int n;
    int* out;
};
template <int NT = 1024>
__device__ __forceinline__ void b_argmax2(const A_argmax2& A_, const dim3 bid_, const dim3 gdim_) {
    const auto& bmax = A_.bmax;
    const auto& n = A_.n;
    const auto& out = A_.out;

    __shared__ float bv[32];
    __shared__ int bi[32];
    float v = -INFINITY;
    int id = 1 << 30;
    for (int i = threadIdx.x; i < n; i += NT) {
        const float x = bmax[2 * i];
        const int j = __float_as_int(bmax[2 * i + 1]);
        if (x > v || (x == v && j < id)) {
            v = x;
            id = j;
        }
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
    BSYNC(NT);
    if (threadIdx.x == 0) {
        for (int j = 1; j < NT / 32; j++)
            if (bv[j] > v || (bv[j] == v && bi[j] < id)) {
                v = bv[j];
                id = bi[j];
            }
        *out = id;
    }
}
__global__ void __launch_bounds__(1024) k_argmax2(const __grid_constant__ A_argmax2 A_) { b_argmax2<1024>(A_, blockIdx, gridDim); }


