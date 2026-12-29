// [win] the host slabs of Muse Glimmer's idle conversations on a system that refuses cudaHostRegister for memory which is there already (src/models/glimmer/memory_slab.h, the Windows
// branch): a slab then comes from cudaHostAlloc, and each slab goes back the way it came. A stand-in for the CUDA runtime, no GPU, any system; glimmer_slab_unit.cpp is the one on a card.
//   g++ -std=c++20 -O1 -Isrc -I<cuda>/include -o /tmp/gsr tests/glimmer_slab_refused_unit.cpp && /tmp/gsr
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <mutex>
#include <set>
#include <thread>
#include <cuda_runtime.h>
#include <sys/mman.h>
#include "common/memory_host.h"
#ifndef _WIN32
#define _WIN32 1                                             // (everything of the system is included above: only the branches of memory_slab.h see it)
#endif
#include "models/glimmer/memory_slab.h"

static std::map<void*, size_t> pinned;                       // by cudaHostRegister
static std::set<void*> driver;                               // from cudaHostAlloc
static int asked = 0, refuse_from = 0, wrong = 0;            // refuse_from: the n-th piece from now on and all behind it, 0: none
static bool full = false;                                    // cudaHostAlloc fails too
extern "C" {
cudaError_t cudaHostRegister(void* p, size_t n, unsigned) { if (++asked >= refuse_from && refuse_from) return cudaErrorMemoryAllocation; pinned[p] = n; return cudaSuccess; }
cudaError_t cudaHostUnregister(void* p) { wrong += !pinned.erase(p); return cudaSuccess; }
cudaError_t cudaHostAlloc(void** p, size_t n, unsigned) { if (full) return cudaErrorMemoryAllocation; *p = malloc(n), driver.insert(*p); return cudaSuccess; }
cudaError_t cudaFreeHost(void* p) { wrong += !driver.erase(p); free(p); return cudaSuccess; }
cudaError_t cudaGetLastError() { return cudaSuccess; }
}

int main() {
    if (gl::slab_whole || gl::slab_pageable) { printf("SKIP: GLIMMER_SLAB_WHOLE or GLIMMER_HOST_PAGEABLE (also the default below 48 GB of RAM; set it to 0)\n"); return 77; }
    constexpr size_t PIECE = 3 * 565248, SLAB = 118 * 565248;
    int bad = 0;
    auto is = [&](bool ok, const char* what) { printf("%s  %s\n", ok ? "ok  " : "FAIL", what), bad += !ok; };
    char* a = gl::slab_alloc(SLAB, PIECE, false);
    is(a && pinned.size() == (SLAB + PIECE - 1) / PIECE && driver.empty(), "a slab is pinned in pieces");
    asked = 0, refuse_from = 1;
    char* b = gl::slab_alloc(SLAB, PIECE, true);
    is(b && driver.size() == 1 && asked == 1, "the first piece is refused: the slab comes from cudaHostAlloc");
    if (b) b[0] = b[SLAB - 1] = 1;
    asked = 0, refuse_from = 5;
    const size_t before = pinned.size();
    is(!gl::slab_alloc(SLAB, PIECE, false) && pinned.size() == before && driver.size() == (b ? 1u : 0u), "a later piece is refused (no more memory to pin): no slab, nothing stays pinned");
    asked = 0, refuse_from = 1, full = true;
    is(!gl::slab_alloc(SLAB, PIECE, false), "both are refused: no slab");
    gl::slab_free(b, SLAB, PIECE), gl::slab_free(a, SLAB, PIECE), gl::slab_free(nullptr, SLAB, PIECE);
    is(pinned.empty() && driver.empty() && !wrong, "each slab goes back the way it came");
    printf(bad ? "FAILED\n" : "all passed\n");
    return bad != 0;
}
