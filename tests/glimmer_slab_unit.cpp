// [win] the host slabs of Muse Glimmer's idle conversations (src/models/glimmer/memory_slab.h): while a slab is pinned beside running work (aside), no other
// call into the driver may wait long, and every unit of the slab must take copies to and from a card. Before the fix Windows pinned a slab (66 MB) with one
// cudaHostAlloc: each call of another thread waited some 4 ms meanwhile (WDDM). GLIMMER_SLAB_WHOLE=1 runs it as before (and should fail).
// GLIMMER_HOST_PAGEABLE=1 (ctest glimmer_slab_unit_pageable): the slabs in pageable memory, nothing pinned; the same checks.
// Needs a CUDA card (exit 77: none).
#include <cuda_runtime.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <thread>
#include <vector>

#include "models/glimmer/memory_slab.h"

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || !n) { printf("SKIP: no CUDA card\n"); return 77; }
    constexpr size_t UNIT = 565248, UNITS = 118, SLAB = UNIT * UNITS, PIECE = 3 * UNIT;   // Engine::UNIT_AT, SLAB_UNITS, HOST_PIECE (engine.h, engine.cu)
    constexpr int SLABS = 6;
    constexpr double MOST_MS = 3.;                            // the old way: 4 to 5 ms on an RTX 3090 under WDDM
    cudaSetDevice(0);
    cudaStream_t s;
    cudaStreamCreate(&s);
    char* d = nullptr;
    cudaMalloc(&d, UNIT);
    std::vector<char*> slabs(SLABS, nullptr);
    std::atomic<bool> done{false};
    std::thread t([&] { cudaSetDevice(0); for (char*& p : slabs) p = gl::slab_alloc(SLAB, PIECE, true); done = true; });
    double most = 0;
    long calls = 0;
    while (!done) {                                           // the steps of another thread: small calls into the driver, each timed
        const auto a = std::chrono::steady_clock::now();
        cudaMemsetAsync(d, calls & 0xff, 256, s);
        most = std::max(most, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count()), calls++;
        if (!(calls % 64)) cudaStreamSynchronize(s);
    }
    t.join();
    cudaStreamSynchronize(s);
    int bad = 0;
    printf("%s %ld calls beside the pinning of %d slabs, the longest %.2f ms (at most %.1f)\n", most <= MOST_MS ? "ok  " : "FAIL", calls, SLABS, most, MOST_MS);
    bad += most > MOST_MS;
    std::vector<char> h(UNIT), back(UNIT);
    for (int k = 0; k < SLABS; k++) {
        if (!slabs[k]) { printf("FAIL slab %d refused\n", k); bad++; continue; }
        int wrong = 0;
        for (size_t u = 0; u < UNITS; u++) {                  // every unit: host -> slab (memcpy), slab -> card -> slab (copies, as Engine::Impl::page), compared
            char* x = slabs[k] + u * UNIT;
            for (size_t i = 0; i < UNIT; i++) h[i] = (char)(i * 31 + u * 7 + k);
            memcpy(x, h.data(), UNIT);
            cudaMemcpyAsync(d, x, UNIT, cudaMemcpyHostToDevice, s);
            cudaStreamSynchronize(s);                         // (the copy reads the slab when it runs)
            memset(x, 0, UNIT);
            cudaMemcpyAsync(x, d, UNIT, cudaMemcpyDeviceToHost, s);
            cudaStreamSynchronize(s);
            wrong += memcmp(x, h.data(), UNIT) != 0;
        }
        printf("%s slab %d: %zu units through a card, %d wrong\n", wrong ? "FAIL" : "ok  ", k, UNITS, wrong);
        bad += wrong != 0;
        gl::slab_free(slabs[k], SLAB, PIECE);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) printf("FAIL %s\n", cudaGetErrorString(e)), bad++;
    printf("%s\n", bad ? "FAILED" : "passed");
    return bad ? 1 : 0;
}
