// [win] the host memory of the exchanges without P2P (m5::link_alloc, src/common/kernels/comm_probe.cuh comm_host_words): zeroed, writable, and at the
// same address on the host and on every card, as the decode kernels and the staged prefill copies use it. Before the fix WDDM gave registered memory
// another device address and the allocation threw. Needs a CUDA card (exit 77: none).
#include <cuda_runtime.h>

#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "models/mistral5/exchange_comm.h"

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || !n) { printf("SKIP: no CUDA card\n"); return 77; }
    int bad = 0;
    auto check = [&](bool ok, const char* what, int card, size_t b) { if (!ok) bad++; printf("%s %s (card %d, %zu bytes)\n", ok ? "ok  " : "FAIL", what, card, b); };
    for (int r = 0; r < n; r++)
        for (size_t b : {(size_t)100, (size_t)8 << 20}) {
            char* p = nullptr;
            try { p = (char*)m5::link_alloc(b, r); } catch (const std::exception& x) { printf("FAIL link_alloc: %s\n", x.what()); bad++; continue; }
            bool zero = true, same = true, copied = true;
            for (size_t i = 0; i < b; i++) zero &= !p[i];
            for (int g = 0; g < n; g++) {
                void *d = nullptr, *v = nullptr;
                cudaSetDevice(g);
                same &= cudaHostGetDevicePointer(&d, p, 0) == cudaSuccess && d == p;
                std::vector<char> in(b, (char)(g + 1));
                copied &= cudaMalloc(&v, b) == cudaSuccess && cudaMemcpy(v, in.data(), b, cudaMemcpyHostToDevice) == cudaSuccess && cudaMemcpy(p, v, b, cudaMemcpyDefault) == cudaSuccess &&
                          !memcmp(p, in.data(), b);
                cudaFree(v);
            }
            check(zero, "zeroed", r, b), check(same, "one address on the host and all cards", r, b), check(copied, "every card writes it", r, b);
            m5::link_free(p);
        }
    printf("%s\n", bad ? "FAILED" : "passed");
    return bad != 0;
}
