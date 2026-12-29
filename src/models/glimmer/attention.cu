// The attention kernels of Muse Glimmer 1.5 (kernels/attention.cuh) and their launch. A source file of its own for one option of the assembler, --register-usage-level=6
// (build.sh, CMakeLists.txt): the global loop runs at its register limit, and with the usual level it takes 8 % longer. The option counts for a whole file, and other kernels
// have not been measured with it.
#include <stdexcept>
#include <string>
#include "kernels/attention.cuh"
#include "kernels/attention_zero.cuh"

namespace gl {

template <bool GLOB, bool DEC, int GIN, int KEYS> static void launch(cudaStream_t st, int dev, int sms, const AttP& a) {
    static bool set[16] = {};                                // the limit of shared memory, by card
    auto* k = k_attention<GLOB, DEC, GIN, KEYS>;
    auto ck = [](cudaError_t e) { if (e != cudaSuccess) throw std::runtime_error(std::string("attention: ") + cudaGetErrorString(e)); };
    if (!set[dev & 15]) ck(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, A_SMEM<GLOB>)), set[dev & 15] = true;
    k<<<sms, A_TH<GLOB>, A_SMEM<GLOB>, st>>>(a);
}

// the window attention of a round of one run by its plan AttP::zero (kernels/attention_zero.cuh)
template <bool DEC> static void launch_zero(cudaStream_t st, int dev, int sms, const AttP& a) {
    static bool set[16] = {};
    auto* k = k_winzero<DEC, false>;
    auto ck = [](cudaError_t e) { if (e != cudaSuccess) throw std::runtime_error(std::string("attention: ") + cudaGetErrorString(e)); };
    if (!set[dev & 15]) ck(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, WZ_SMEM)), set[dev & 15] = true;
    k<<<sms, WZ_TH, WZ_SMEM, st>>>(a, a.zero, nullptr);
    ck(cudaGetLastError());
}

void att_launch(cudaStream_t st, int dev, int sms, const AttP& a, bool global, bool dec, int keys, int format) {
    if (KV_FORM[format].wide) return att_launch_wide(st, dev, sms, a, global, dec, keys);
    if (!global && format != KV_I8) return att_launch_small(st, dev, sms, a, dec);
    if (global && a.d.nq && a.d.nh != 16) throw std::runtime_error("attention: a global layer with other than 16 query heads a K/V head");   // rows of a tile are one token
    const bool gin = a.gate_in;                              // several cards: never in decode form
    if (gin && a.gate_tiles) {                               // few rows: without fronts
        if (keys != KEYS_ALL) throw std::runtime_error("attention: gates from tiles beside fronts");
        if (global) launch<true, false, 2, KEYS_ALL>(st, dev, sms, a); else if (a.zero) launch_zero<false>(st, dev, sms, a); else launch<false, false, 2, KEYS_ALL>(st, dev, sms, a);
    } else if (keys == KEYS_FRONT) launch<true, false, false, KEYS_FRONT>(st, dev, sms, a);
    else if (keys == KEYS_REST) { if (gin) launch<true, false, true, KEYS_REST>(st, dev, sms, a); else launch<true, false, false, KEYS_REST>(st, dev, sms, a); }
    else if (global) { if (gin) launch<true, false, true, KEYS_ALL>(st, dev, sms, a); else if (dec) launch<true, true, false, KEYS_ALL>(st, dev, sms, a); else launch<true, false, false, KEYS_ALL>(st, dev, sms, a); }
    else if (a.zero) { if (dec && !gin) launch_zero<true>(st, dev, sms, a); else launch_zero<false>(st, dev, sms, a); }
    else { if (gin) launch<false, false, true, KEYS_ALL>(st, dev, sms, a); else if (dec) launch<false, true, false, KEYS_ALL>(st, dev, sms, a); else launch<false, false, false, KEYS_ALL>(st, dev, sms, a); }
}

}  // namespace gl
