// Pinned host memory that can be fetched while the cards write. cudaHostAlloc keeps the driver busy for the whole slab, and a step launched meanwhile waits: 27 ms for 66 MB, whatever
// state the host's memory is in. So the pages are touched first and then pinned piece by piece, with a pause for the launches in between: nothing waits (tools/glimmer/slab_bench.cu).
// A copy must stay inside a piece. arch: public (a bench includes it)
// Windows: the same, over VirtualAlloc (src/compat/win, sys/mman.h). Registered memory has other addresses on a card there, but only copies (Engine::Impl::window, page) read
// and write the slabs, and they take the host's address. With one cudaHostAlloc a slab kept every launch waiting some 4 ms (WDDM; 42 times in two rounds of 8 replies at
// once); GLIMMER_SLAB_WHOLE=1: as then. A system that refuses to pin memory which is there already gets such a slab too (slabs_of_driver)
#pragma once
#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdlib>
#include <thread>
#include <cuda_runtime.h>
#include <sys/mman.h>
#ifdef _WIN32
#include <mutex>
#include <set>
#include "../../common/memory_host.h"
#endif

namespace gl {

#ifdef _WIN32
inline const bool slab_whole = [] { const char* e = getenv("GLIMMER_SLAB_WHOLE"); return e && atoi(e) != 0; }();   // a slab in one cudaHostAlloc, as before
// GLIMMER_HOST_PAGEABLE=1: slabs in pageable memory, never pinned. The system may page them out, and they are not part of the memory that the cards map. A copy
// then holds its thread until it is done (cudaMemcpyAsync with pageable memory), through the driver's own pinned buffers: measured on PCIe 4, a load 20 GB/s
// instead of 24, a save 10 GB/s, a window's (66 MB) 6.6 ms at the begin of a reply. Default: 1 below 48 GB of RAM (16-32 GB machines), else 0
inline const bool slab_pageable = [] { const char* e = getenv("GLIMMER_HOST_PAGEABLE"); return e && *e ? atoi(e) != 0 : qe_hostmem::total() < (size_t)48e9; }();
// slabs from cudaHostAlloc because cudaHostRegister was refused at their first piece
struct DriverSlabs {
    std::mutex m;
    std::set<char*> p;
    char* add(size_t bytes) {
        (void)cudaGetLastError();                             // (the refusal)
        void* q = nullptr;
        if (cudaHostAlloc(&q, bytes, cudaHostAllocPortable) != cudaSuccess) { (void)cudaGetLastError(); return nullptr; }
        std::lock_guard<std::mutex> l(m);
        return *p.insert(static_cast<char*>(q)).first;
    }
    bool drop(char* s) {
        { std::lock_guard<std::mutex> l(m); if (!p.erase(s)) return false; }
        cudaFreeHost(s);
        return true;
    }
};
inline DriverSlabs slabs_of_driver;
#else
constexpr bool slab_whole = false, slab_pageable = false;
#endif

inline void slab_free(char* p, size_t bytes, size_t piece) {
    if (!p) return;
#ifdef _WIN32
    if (slabs_of_driver.drop(p)) return;
#endif
    if (slab_whole) { cudaFreeHost(p); return; }
    if (!slab_pageable) for (size_t at = 0; at < bytes; at += piece) cudaHostUnregister(p + at);
    munmap(p, bytes);
}
// piece: whole pages. aside: somebody else launches steps meanwhile; else as fast as it goes. null: refused
inline char* slab_alloc(size_t bytes, size_t piece, bool aside) {
    if (slab_whole) {
        void* q = nullptr;
        return cudaHostAlloc(&q, bytes, cudaHostAllocPortable) == cudaSuccess ? static_cast<char*>(q) : nullptr;
    }
    void* const m = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (m == MAP_FAILED) return nullptr;
    char* const p = static_cast<char*>(m);
    madvise(p, bytes, MADV_NOHUGEPAGE);                       // else a host without free 2 MB blocks makes some first, inside a page fault
    for (size_t i = 0; i < bytes; i += 4096) const_cast<volatile char*>(p)[i] = 0;
    if (slab_pageable) return p;
    for (size_t at = 0; at < bytes; at += piece) {
        if (cudaHostRegister(p + at, std::min(piece, bytes - at), cudaHostRegisterPortable) != cudaSuccess) {
            for (size_t b = 0; b < at; b += piece) cudaHostUnregister(p + b);
            munmap(p, bytes);
#ifdef _WIN32
            if (!at) return slabs_of_driver.add(bytes);
#endif
            return nullptr;
        }
        if (aside) std::this_thread::sleep_for(std::chrono::microseconds(500));
    }
    return p;
}

}  // namespace gl
