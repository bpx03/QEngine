// The attention kernels of GLIMMER_KV=16 (kernels/attention_wide.cuh) and their launch. A source file of its own for its compiler options (build.sh, CMakeLists.txt).
#include <stdexcept>
#include <string>
#include "kernels/attention_wide.cuh"

namespace gl {

template <bool GLOB, bool DEC, int GIN, int KEYS> static void launch(cudaStream_t st, int dev, int sms, const AttP& a) {
    constexpr int F = GLOB ? KV_K4P : KV_BF16;
    static bool set[16] = {};
    auto* k = k_attention<GLOB, DEC, GIN, KEYS, F>;
    auto ck = [](cudaError_t e) { if (e != cudaSuccess) throw std::runtime_error(std::string("attention, wide: ") + cudaGetErrorString(e)); };
    if (!set[dev & 15]) ck(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, F_SMEM<F>)), set[dev & 15] = true;
    k<<<sms, F_TH<F>, F_SMEM<F>, st>>>(a);
    ck(cudaGetLastError());
}
// the cases of att_launch (attention.cu)
void att_launch_wide(cudaStream_t st, int dev, int sms, const AttP& a, bool global, bool dec, int keys) {
    if (global && a.d.nq && a.d.nh != 16) throw std::runtime_error("attention: a global layer with other than 16 query heads a K/V head");
    const bool gin = a.gate_in;
    if (gin && a.gate_tiles) {
        if (keys != KEYS_ALL) throw std::runtime_error("attention: gates from tiles beside fronts");
        if (global) launch<true, false, 2, KEYS_ALL>(st, dev, sms, a); else launch<false, false, 2, KEYS_ALL>(st, dev, sms, a);
    } else if (keys == KEYS_FRONT) launch<true, false, 0, KEYS_FRONT>(st, dev, sms, a);
    else if (keys == KEYS_REST) { if (gin) launch<true, false, 1, KEYS_REST>(st, dev, sms, a); else launch<true, false, 0, KEYS_REST>(st, dev, sms, a); }
    else if (global) { if (gin) launch<true, false, 1, KEYS_ALL>(st, dev, sms, a); else if (dec) launch<true, true, 0, KEYS_ALL>(st, dev, sms, a); else launch<true, false, 0, KEYS_ALL>(st, dev, sms, a); }
    else { if (gin) launch<false, false, 1, KEYS_ALL>(st, dev, sms, a); else if (dec) launch<false, true, 0, KEYS_ALL>(st, dev, sms, a); else launch<false, false, 0, KEYS_ALL>(st, dev, sms, a); }
}

}  // namespace gl
