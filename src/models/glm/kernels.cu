// GLM-5.3-Flash kernels (our own code; math of tools/glm/glm_model.py)
#include "kernels.h"
#include "format_kv.h"

#include <cfloat>

namespace glm {

// round 26 ([glm-p3-mlapos]): row strides (elements) of the MLA latent cache kc and the pooled index keys pk. Default:
// one array per layer (KVLR / ID). Position-major (GLM_MLA_POS): the rows of every MLA layer at one position side by
// side ([pos][layer][512], [pool][layer][128]); a layer's pointer is base + layer * 512 (128). Set per card at load.
// [glm-kv-bits] The strides count units of the row form (format_kv.h: lat_t / key_t); the kernels that touch rows are
// templates on the form, launched through kv_launch with the form of the process (kv_set_form, before the first launch).
__constant__ int c_kst = KVLR;
__constant__ int c_pst = ID;
static_assert(KV_LAT == KVLR && KV_KEY == ID, "row sizes of format_kv.h");
static KvId g_kv = KV_BF16;
void kv_set_form(KvId id) { g_kv = id; }
template <class Fn> static void kv_launch(Fn&& f) { kv_dispatch(g_kv, f); }
void mla_set_strides(int kst, int pst) {
    CUDA_CHECK(cudaMemcpyToSymbol(c_kst, &kst, sizeof(int)));
    CUDA_CHECK(cudaMemcpyToSymbol(c_pst, &pst, sizeof(int)));
}

__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
    for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
// block sum (blockDim multiple of 32, <= 1024); sh >= 32 floats
__device__ float block_sum(float v, float* sh) {
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31, nw = blockDim.x >> 5;
    v = warp_sum(v);
    __syncthreads();
    if (l == 0) sh[w] = v;
    __syncthreads();
    float r = l < nw ? sh[l] : 0.f;
    r = warp_sum(r);
    return r;
}
__device__ __forceinline__ float sigm(float x) { return 1.f / (1.f + __expf(-x)); }
__device__ __forceinline__ float silu(float x) { return x / (1.f + __expf(-x)); }

// Device pieces (kernels/, role names), included here inside namespace glm in their original order: the compiler
// sees the old glm_kernels.cu token stream (old line -> new: tools/path_map.py line).
#include "kernels/hc.cuh"
#include "kernels/hc_boundary.cuh"
#include "kernels/attention_kda.cuh"
#include "kernels/attention_mla_prefill.cuh"
#include "kernels/attention_indexer.cuh"
#include "kernels/attention_indexer_select.cuh"
#include "kernels/attention_mla.cuh"
#include "kernels/attention_indexer_tc.cuh"
#include "kernels/router.cuh"
#include "kernels/moe.cuh"
#include "kernels/moe_gemv.cuh"
#include "kernels/format_int8.cuh"
#include "kernels/step_w8a8.cuh"
#include "kernels/drafter_mtp.cuh"
#include "kernels/head.cuh"
#include "kernels/hc_prefill.cuh"
#include "kernels/attention_kda_prefill.cuh"
}  // namespace glm
