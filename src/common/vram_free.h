#pragma once
// [vram-others] free memory of the current card for reserves and pool sizes. Under WDDM (Windows) cudaMemGetInfo counts against this process's budget and
// does not see what other programs hold on the card: a desktop, a browser, a video call. On a card that drives a display a reserve taken from it is
// smaller by the desktop's memory (measured: CUDA 23,332 MiB free on all three cards, NVML 22,737 MiB on the one with the desktop's 1,586 MiB; Mistral 5's
// 1.5 GB reserve left 0.78 GB). Windows: the smaller of the two, NVML's from the driver's nvml.dll (src/compat/win); without it CUDA's alone.
// QE_VRAM_NVML=0: CUDA's alone. Elsewhere: cudaMemGetInfo, nothing changes
#include <cuda_runtime.h>
#include <cstdlib>
#ifdef _WIN32
extern "C" long long qe_win_vram_free(const char* pci_bus_id);
#endif

inline cudaError_t qe_mem_info(size_t* free_b, size_t* total_b) {
    const cudaError_t e = cudaMemGetInfo(free_b, total_b);
#ifdef _WIN32
    static const bool on = [] { const char* v = getenv("QE_VRAM_NVML"); return !(v && v[0] == '0'); }();
    int d = 0;
    char bus[32];
    if (e == cudaSuccess && on && cudaGetDevice(&d) == cudaSuccess) {
        if (cudaDeviceGetPCIBusId(bus, (int)sizeof bus, d) != cudaSuccess) { (void)cudaGetLastError(); return e; }   // (its own error only)
        const long long n = qe_win_vram_free(bus);
        if (n >= 0 && (unsigned long long)n < (unsigned long long)*free_b) *free_b = (size_t)n;
    }
#endif
    return e;
}
