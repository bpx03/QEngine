// Pinned host memory that can be fetched while the cards write. cudaHostAlloc keeps the driver busy for the whole slab, and a step launched meanwhile waits: 27 ms for 66 MB, whatever
// state the host's memory is in. So the pages are touched first and then pinned piece by piece, with a pause for the launches in between: nothing waits (tools/glimmer/slab_bench.cu).
// A copy must stay inside a piece. Windows: registered memory has other addresses on a card there, so as before. arch: public (a bench includes it)
#pragma once
#include <algorithm>
#include <chrono>
#include <cstddef>
#include <thread>
#include <cuda_runtime.h>
#ifndef _WIN32
#include <sys/mman.h>
#endif

namespace gl {

inline void slab_free(char* p, size_t bytes, size_t piece) {
    if (!p) return;
#ifdef _WIN32
    (void)bytes, (void)piece, cudaFreeHost(p);
#else
    for (size_t at = 0; at < bytes; at += piece) cudaHostUnregister(p + at);
    munmap(p, bytes);
#endif
}
// piece: whole pages. aside: somebody else launches steps meanwhile; else as fast as it goes. null: refused
inline char* slab_alloc(size_t bytes, size_t piece, bool aside) {
#ifdef _WIN32
    void* q = nullptr;
    (void)piece, (void)aside;
    return cudaHostAlloc(&q, bytes, cudaHostAllocPortable) == cudaSuccess ? static_cast<char*>(q) : nullptr;
#else
    void* const m = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (m == MAP_FAILED) return nullptr;
    char* const p = static_cast<char*>(m);
    madvise(p, bytes, MADV_NOHUGEPAGE);                       // else a host without free 2 MB blocks makes some first, inside a page fault
    for (size_t i = 0; i < bytes; i += 4096) const_cast<volatile char*>(p)[i] = 0;
    for (size_t at = 0; at < bytes; at += piece) {
        if (cudaHostRegister(p + at, std::min(piece, bytes - at), cudaHostRegisterPortable) != cudaSuccess) {
            for (size_t b = 0; b < at; b += piece) cudaHostUnregister(p + b);
            munmap(p, bytes);
            return nullptr;
        }
        if (aside) std::this_thread::sleep_for(std::chrono::microseconds(500));
    }
    return p;
#endif
}

}  // namespace gl
