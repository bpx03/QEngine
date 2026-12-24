#pragma once
// [dyn-slots-r3] P2 ( section 4): a reserved device address range whose physical memory is
// mapped in chunks on demand and released again. Moved out of the 27B KV pool (model.cpp alloc_pool / pool_map_upto /
// pool_release_above, unchanged behaviour) so the Qwen4 / Flash-Next slot state blocks use the same code: the address stays
// fixed for the process lifetime (pointer tables never change), only the backing comes and goes.
// Chunks are mapped read / write for the owning card and every card with peer access to it, and zeroed on `zero_on` (then
// that stream is synchronized). Where the memory comes from is the caller's business (27B: the pool tail; Qwen4 / Flash-Next:
// resident expert chunks moved to host first, Worker::ss_map). Header only; needs the CUDA driver API (cuMem*).
// [dyn-slots-r3fix] (review M4) the error paths are the 27B pool's before the move: memset and syncs CUDA_CHECKed (a sticky CUDA
// error is fatal, never reported as out of memory), an unmap failure goes through CHECK (qe_fatal_check: the peers trap at once)
#include "common.h"
#include <cuda.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace qe_vmm {

// VMM on this device (the driver attribute); false: the caller allocates the whole buffer instead
inline bool supported(int dev) {
    CUdevice cd;
    int vmm = 0;
    if (cuDeviceGet(&cd, dev) != CUDA_SUCCESS) return false;
    cuDeviceGetAttribute(&vmm, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, cd);
    return vmm != 0;
}

// ... and host-located VMM chunks (the resident expert chunks move to host memory through them: Worker::vram_move)
inline bool supported_host(int dev) {
    CUdevice cd;
    int a = 0, b = 0;
    if (cuDeviceGet(&cd, dev) != CUDA_SUCCESS) return false;
    cuDeviceGetAttribute(&a, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, cd);
    cuDeviceGetAttribute(&b, CU_DEVICE_ATTRIBUTE_HOST_NUMA_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, cd);
    return a && b;
}

struct Range {
    char* base = nullptr;
    size_t chunk = 0, total = 0;
    int dev = -1;
    std::vector<unsigned long long> ch;  // per chunk: the handle, 0 = not mapped
    const char* what = "vmm range";      // (the unmap failure message)

    // [dyn-slots-r3fix] (review L3) one owner per range: no copies (a copy then free_all would release the chunks twice); a move
    // leaves the source empty
    Range() = default;
    Range(const Range&) = delete;
    Range& operator=(const Range&) = delete;
    Range(Range&& o) noexcept { take(o); }
    Range& operator=(Range&& o) noexcept {
        if (this != &o) take(o);
        return *this;
    }
    void take(Range& o) {
        base = o.base, chunk = o.chunk, total = o.total, dev = o.dev, what = o.what;
        ch = std::move(o.ch);
        o.ch.clear();
        o.base = nullptr, o.chunk = o.total = 0, o.dev = -1;
    }

    bool empty() const { return ch.empty(); }
    size_t mapped_bytes() const {
        size_t n = 0;
        for (auto h : ch) n += h ? chunk : 0;
        return n;
    }
    // reserve `bytes` (rounded up to whole chunks) on device d, chunk_req rounded down to the allocation granularity (at
    // least one granule); false: VMM unavailable or the reserve failed (nothing held)
    bool reserve(int d, size_t bytes, size_t chunk_req, const char* label) {
        what = label;
        CUdevice cd;
        if (cuDeviceGet(&cd, d) != CUDA_SUCCESS) return false;
        CUmemAllocationProp pr = {};
        pr.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        pr.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        pr.location.id = cd;
        size_t g = 0;
        if (cuMemGetAllocationGranularity(&g, &pr, CU_MEM_ALLOC_GRANULARITY_MINIMUM) != CUDA_SUCCESS || !g) return false;
        const size_t c = chunk_req / g * g;
        if (!c) return false;
        const size_t t = (bytes + c - 1) / c * c;
        CUdeviceptr va = 0;
        if (cuMemAddressReserve(&va, t, g, 0, 0) != CUDA_SUCCESS) { (void)cudaGetLastError(); return false; }
        base = (char*)(uintptr_t)va;
        chunk = c;
        total = t;
        dev = d;
        ch.assign(t / c, 0);
        return true;
    }
    // chunks up to `bytes` mapped (zeroed on zero_on, which is synchronized); added: bytes newly mapped. false: out of memory
    // (the chunks mapped before the failure stay mapped and counted). A CUDA error other than the allocation's stops the process.
    // [dyn-slots-r3fix] peers = false (review L1): only the owning card gets access (the slot state blocks: no BAR1 aperture
    // used on the other cards); host_numa >= 0: the chunks are host memory on that NUMA node, mapped for the card (the slot
    // block's last-resort backing, review L4)
    bool map_upto(size_t bytes, cudaStream_t zero_on, size_t* added = nullptr, bool peers = true, int host_numa = -1) {
        return map_chunks(0, (bytes + (chunk ? chunk : 1) - 1) / (chunk ? chunk : 1), zero_on, added, peers, host_numa);
    }
    // [dyn-slots-r4] chunks [i0, i1) mapped (the ones not mapped yet), as map_upto; a range of chunks anywhere in the reserve
    // (Inkling: one slot's ring piece, the rows of every KV-head region of its pool). false: out of memory (the chunks mapped
    // before the failure stay mapped and counted)
    bool map_chunks(size_t i0, size_t i1, cudaStream_t zero_on, size_t* added = nullptr, bool peers = true, int host_numa = -1) {
        if (added) *added = 0;
        if (ch.empty()) return true;
        CUdevice cd;
        cuDeviceGet(&cd, dev);
        CUmemAllocationProp pr = {};
        pr.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        pr.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        pr.location.id = cd;
        if (host_numa >= 0) {
            pr.location.type = CU_MEM_LOCATION_TYPE_HOST_NUMA;
            pr.location.id = host_numa;
        }
        std::vector<CUmemAccessDesc> ad;  // this card and the cards with peer access to it
        int nd = 0;
        cudaGetDeviceCount(&nd);
        for (int d = 0; d < nd; d++) {
            int can = d == dev;
            if (!can && peers) cudaDeviceCanAccessPeer(&can, d, dev);
            if (!can) continue;
            CUmemAccessDesc x = {};
            x.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
            x.location.id = d;
            x.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
            ad.push_back(x);
        }
        const size_t n = std::min(ch.size(), i1);
        for (size_t i = i0; i < n; i++) {
            if (ch[i]) continue;
            CUmemGenericAllocationHandle h;
            CUdeviceptr va = (CUdeviceptr)(uintptr_t)base + i * chunk;
            if (cuMemCreate(&h, chunk, &pr, 0) != CUDA_SUCCESS) {
                (void)cudaGetLastError();
                CUDA_CHECK(cudaStreamSynchronize(zero_on));
                return false;
            }
            if (cuMemMap(va, chunk, 0, h, 0) != CUDA_SUCCESS || cuMemSetAccess(va, chunk, ad.data(), ad.size()) != CUDA_SUCCESS) {
                cuMemUnmap(va, chunk);
                cuMemRelease(h);
                (void)cudaGetLastError();
                CUDA_CHECK(cudaStreamSynchronize(zero_on));
                return false;
            }
            ch[i] = (unsigned long long)h;
            if (added) *added += chunk;
            // (fresh memory: zeroed on the owner's stream, ordered before every write there; waited for below)
            CUDA_CHECK(cudaMemsetAsync((void*)(uintptr_t)va, 0, chunk, zero_on));
        }
        CUDA_CHECK(cudaStreamSynchronize(zero_on));  // (review N-M1: the legacy-stream memset was not ordered with it)
        return true;
    }
    // chunks [i0, i1) that lie in host memory (map_chunks with host_numa): readable and writable by the host's own code at their addresses too (the access of this card stays). false: the
    // driver refuses; then the host must not touch the addresses
    bool host_access(size_t i0, size_t i1, int host_numa) {
        CUmemAccessDesc ad[2] = {};
        ad[0].location.type = CU_MEM_LOCATION_TYPE_HOST_NUMA, ad[0].location.id = host_numa, ad[0].flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        ad[1].location.type = CU_MEM_LOCATION_TYPE_DEVICE, ad[1].location.id = dev, ad[1].flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        for (size_t i = i0; i < std::min(ch.size(), i1); i++) {
            if (!ch[i]) continue;
            if (cuMemSetAccess((CUdeviceptr)(uintptr_t)base + i * chunk, chunk, ad, 2) != CUDA_SUCCESS) { (void)cudaGetLastError(); return false; }
        }
        return true;
    }
    // chunks wholly at / past `bytes` unmapped and released; bytes freed (an unmap failure stops the process: the range would
    // be in an unknown state)
    size_t release_above(size_t bytes) {
        if (ch.empty()) return 0;
        return release_chunks((bytes + chunk - 1) / chunk, ch.size());
    }
    // [dyn-slots-r4] chunks [i0, i1) unmapped and released (the mapped ones); bytes freed. The caller makes sure no work in
    // flight reads them (a device sync before)
    size_t release_chunks(size_t i0, size_t i1) {
        size_t freed = 0;
        if (ch.empty()) return 0;
        for (size_t i = i0; i < std::min(i1, ch.size()); i++) {
            if (!ch[i]) continue;
            CUdeviceptr va = (CUdeviceptr)(uintptr_t)base + i * chunk;
            CHECK(cuMemUnmap(va, chunk) == CUDA_SUCCESS, "%s: unmap failed", what);
            cuMemRelease((CUmemGenericAllocationHandle)ch[i]);
            ch[i] = 0;
            freed += chunk;
        }
        return freed;
    }
    // everything released and the address range freed
    void free_all() {
        if (ch.empty()) return;
        release_above(0);
        cuMemAddressFree((CUdeviceptr)(uintptr_t)base, total);
        (void)cudaGetLastError();
        ch.clear();
        base = nullptr;
        total = chunk = 0;
    }
};

}  // namespace qe_vmm
