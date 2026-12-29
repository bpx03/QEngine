// The window attention over 4-bit keys (GLIMMER_KV=4) and its launch: k_attention with the warps that widen tiles, as in the global layers. A source file of its own, so that the default's
// kernels (attention.cu) stay the instructions that were measured.
#include <stdexcept>
#include <string>
#include "kernels/attention.cuh"

namespace gl {

template <bool DEC, int GIN> static void launch(cudaStream_t st, int dev, int sms, const AttP& a) {
    static bool set[16] = {};
    auto* k = k_attention<false, DEC, GIN, KEYS_ALL, KV_K4>;
    auto ck = [](cudaError_t e) { if (e != cudaSuccess) throw std::runtime_error(std::string("attention, 4-bit window: ") + cudaGetErrorString(e)); };
    if (!set[dev & 15]) ck(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, F_SMEM<KV_K4>)), set[dev & 15] = true;
    k<<<sms, F_TH<KV_K4>, F_SMEM<KV_K4>, st>>>(a);
    ck(cudaGetLastError());
}
void att_launch_small(cudaStream_t st, int dev, int sms, const AttP& a, bool dec) {
    if (a.gate_in && a.gate_tiles) launch<false, 2>(st, dev, sms, a);
    else if (a.gate_in) launch<false, 1>(st, dev, sms, a);
    else if (dec) launch<true, 0>(st, dev, sms, a);
    else launch<false, 0>(st, dev, sms, a);
}

}  // namespace gl
