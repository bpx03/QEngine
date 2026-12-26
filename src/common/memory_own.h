#pragma once
// [pr97-vmm-peer] (PR #97) Device memory that only its own card maps, and access for single peers on demand. With peer access on, the peers map
// every cudaMalloc buffer and every VMM range that names them, and the room for such mappings can be smaller than the card's memory
// (RTX 3080 with 20 GB: about 10.5 GB): allocations then fail with gigabytes free. A range mapped for its own card takes nothing of
// that room; a copy or a kernel of another card fails on it, so a peer that reads it is granted first (Grants).
// Flash-Next / Qwen4: Worker::dalloc_local, vmm_groups, grant_group_peer. Header only; tests/vmm_own_unit.cpp (a driver in the test).
#include "memory_vmm.h"
#include <map>

namespace qe_vmm {

// read / write access for card d
inline CUmemAccessDesc access_rw(int d) {
    CUmemAccessDesc x = {};
    x.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    x.location.id = d;
    x.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    return x;
}

// a buffer of one card that no other card reads
struct OwnBuf {
    void* p = nullptr;
    std::vector<size_t> segs;  // the sizes of its mappings in order; empty: a cudaMalloc buffer
    size_t bytes() const {
        size_t n = 0;
        for (size_t s : segs) n += s;
        return n;
    }
};
// the mappings and the address range of a VMM buffer; as cudaFree, it waits for the card's work first (cuMemUnmap does not)
inline void own_unmap(int dev, OwnBuf& o) {
    int cur = dev;
    CUDA_CHECK(cudaGetDevice(&cur));
    if (cur != dev) CUDA_CHECK(cudaSetDevice(dev));
    CUDA_CHECK(cudaDeviceSynchronize());
    if (cur != dev) CUDA_CHECK(cudaSetDevice(cur));
    size_t off = 0;
    for (size_t s : o.segs) {
        CHECK(cuMemUnmap((CUdeviceptr)(uintptr_t)o.p + off, s) == CUDA_SUCCESS, "own memory of a card: unmap failed");
        off += s;
    }
    cuMemAddressFree((CUdeviceptr)(uintptr_t)o.p, off);
    o = OwnBuf();
}
// at least `bytes` on card dev in chunks of 32 MB, mapped for dev only, not zeroed; false: no VMM or no memory (nothing held)
inline bool own_map(int dev, size_t bytes, OwnBuf& o) {
    o = OwnBuf();
    CUdevice cd;
    if (!bytes || !supported(dev) || cuDeviceGet(&cd, dev) != CUDA_SUCCESS) return false;
    CUmemAllocationProp pr = {};
    pr.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    pr.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    pr.location.id = cd;
    size_t g = 0;
    if (cuMemGetAllocationGranularity(&g, &pr, CU_MEM_ALLOC_GRANULARITY_MINIMUM) != CUDA_SUCCESS || !g) return false;
    const size_t total = (bytes + g - 1) / g * g, chunk = (((size_t)32 << 20) + g - 1) / g * g;
    CUdeviceptr va = 0;
    if (cuMemAddressReserve(&va, total, g, 0, 0) != CUDA_SUCCESS) return false;
    size_t off = 0;
    bool ok = true;
    while (ok && off < total) {
        const size_t s = std::min(chunk, total - off);
        CUmemGenericAllocationHandle h;
        ok = cuMemCreate(&h, s, &pr, 0) == CUDA_SUCCESS;
        if (!ok) break;
        ok = cuMemMap(va + off, s, 0, h, 0) == CUDA_SUCCESS;
        cuMemRelease(h);  // the mapping keeps it
        if (ok) o.segs.push_back(s), off += s;
    }
    const CUmemAccessDesc me = access_rw(cd);
    if (ok) ok = cuMemSetAccess(va, total, &me, 1) == CUDA_SUCCESS;
    if (!ok) {  // (never used: nothing to wait for)
        off = 0;
        for (size_t s : o.segs) cuMemUnmap(va + off, s), off += s;
        cuMemAddressFree(va, total);
        (void)cudaGetLastError();
        o = OwnBuf();
        return false;
    }
    o.p = (void*)(uintptr_t)va;
    return true;
}
// a buffer only card dev (the current one) reads: cudaMalloc, else own_map (fallback false: cudaMalloc alone; force, tests: own_map first)
inline cudaError_t own_malloc(int dev, size_t bytes, OwnBuf& o, bool fallback, bool force = false) {
    o = OwnBuf();
    if (fallback && force && own_map(dev, bytes, o)) return cudaSuccess;
    const cudaError_t r = cudaMalloc(&o.p, bytes);
    if (r == cudaSuccess) return r;
    o.p = nullptr;
    if (r != cudaErrorMemoryAllocation) return r;
    (void)cudaGetLastError();
    return fallback && own_map(dev, bytes, o) ? cudaSuccess : r;
}
inline void own_free(int dev, OwnBuf& o) {
    if (!o.p) return;
    if (!o.segs.empty()) { own_unmap(dev, o); return; }
    CUDA_CHECK(cudaFree(o.p));
    o = OwnBuf();
}
// the other cards that were given access to a range mapped for its own card, by the range's address (cards 0..63, one bit each)
struct Grants {
    std::map<uintptr_t, uint64_t> peers;
    bool grant(uintptr_t base, size_t bytes, int d) {
        if (d < 0 || d >= 64) return false;
        if (peers[base] >> d & 1) return true;
        const CUmemAccessDesc x = access_rw(d);
        if (cuMemSetAccess((CUdeviceptr)base, bytes, &x, 1) != CUDA_SUCCESS) { (void)cudaGetLastError(); return false; }
        peers[base] |= 1ull << d;
        return true;
    }
    // what a piece of the range that is mapped again needs: its own card and every peer granted so far
    std::vector<CUmemAccessDesc> access(uintptr_t base, int own) const {
        std::vector<CUmemAccessDesc> v = {access_rw(own)};
        const auto it = peers.find(base);
        for (int d = 0; it != peers.end() && d < 64; d++)
            if ((it->second >> d & 1) && d != own) v.push_back(access_rw(d));
        return v;
    }
};

}  // namespace qe_vmm
