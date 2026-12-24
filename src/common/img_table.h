#pragma once
// The image table of multimodal prompts (Flash-Next / Qwen4, Mistral 5): the vision encoder's rows of the prompts in flight,
// bf16 [rows, width] in pinned host memory mapped for every card (the kernels read it zero-copy, kernels/img_rows.cuh).
// Moved from Flash-Next's qe_start_mm (capi_prefill.inc), unchanged. A prompt's image rows sit in the first gap the other
// image prompts in flight leave (first_gap); its device ids name them (dev_ids), its host ids keep their content values for prefix matching.
#include "common.h"
#include "img_place.h"   // first_gap (host only: the C APIs without CUDA headers include it alone)
#include <algorithm>
#include <cstring>
#include <vector>

namespace qe_img {

// room for `need` rows (the capacity doubles at least); rows [0, keep) are copied over. install(t) puts the new table on the
// cards before the old one is freed (the caller has made sure that no running work reads the old one). false: room already
template <class F>
inline bool grow(bf16*& tab, size_t& cap, size_t need, size_t keep, size_t width, int dev, F&& install) {
    if (need <= cap) return false;
    const size_t c = std::max<size_t>(need, 2 * cap);
    bf16* t = nullptr;
    CUDA_CHECK(cudaSetDevice(dev));
    CUDA_CHECK(cudaHostAlloc((void**)&t, c * width * sizeof(bf16), cudaHostAllocMapped | cudaHostAllocPortable));
    if (keep) memcpy(t, tab, keep * width * sizeof(bf16));
    install(t);
    if (tab) CUDA_CHECK(cudaFreeHost(tab));
    tab = t;
    cap = c;
    return true;
}
// the device ids of a prompt whose image rows start at table row `base`: image positions (>= kImgToken) in their order
inline void dev_ids(const int* ids, int n, int base, std::vector<int>& out) {
    out.assign(ids, ids + n);
    for (int i = 0, j = 0; i < n; i++)
        if (ids[i] >= kImgToken) out[i] = kImgToken + base + j++;
}

}  // namespace qe_img
