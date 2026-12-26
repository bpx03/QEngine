// [pr97-vmm-peer] (PR #97) src/common/memory_own.h over a driver in this file: four cards of 20 GB whose memory the peers can map up to 10.5 GB
// (4 x RTX 3080 20 GB with P2P, issue #9). No card, no CUDA library. Buffers of one card alone fall back to a range mapped for that
// card, the expert groups are mapped for their own card, a peer that reads them is granted, and a chunk that moved keeps the grants.
#include "common/memory_own.h"
#include <cstdarg>
#include <cstdio>
#include <set>
#include <vector>

void qe_fatal_cuda(int err, const char* file, int line) {
    printf("FAIL: CUDA error %d at %s:%d\n", err, file, line);
    std::exit(1);
}
void qe_fatal_check() {
    printf("FAIL: CHECK\n");
    std::exit(1);
}
#define EXPECT(c) do { if (!(c)) { printf("FAIL line %d: %s\n", __LINE__, #c); fails++; } } while (0)
static int fails = 0;

// ---------------------------------------------------------------- the driver
static const size_t MB = 1 << 20, GB = 1000000000, kCard = 20 * GB, kPeers = 10 * GB + GB / 2, GRAN = 2 * MB;
struct Map { size_t n; int dev; unsigned long long h; std::set<int> acc; };
static std::map<unsigned long long, Map> g_map;                         // address -> mapping (a cudaMalloc buffer: h 0)
static std::map<unsigned long long, std::pair<size_t, int>> g_mem;      // handle -> bytes, card
static std::map<unsigned long long, bool> g_kept;                       // handle not released
static std::map<unsigned long long, size_t> g_va;                       // reserved ranges
static unsigned long long g_next = 1ull << 40, g_h = 1;
static int g_dev = 0, g_syncs = 0;
static bool g_vmm = true, g_p2p = true;
static size_t used(int d) {
    size_t n = 0;
    for (auto& [h, m] : g_mem) n += m.second == d ? m.first : 0;
    for (auto& [a, m] : g_map) n += !m.h && m.dev == d ? m.n : 0;
    return n;
}
static size_t peer_mapped(int d) {  // memory of card d that another card maps
    size_t n = 0;
    for (auto& [a, m] : g_map) n += m.dev == d && (m.acc.size() > 1 || (m.acc.size() == 1 && !m.acc.count(d))) ? m.n : 0;
    return n;
}
static void drop(unsigned long long h) {
    if (!h || g_kept[h]) return;
    for (auto& [a, m] : g_map) if (m.h == h) return;
    g_mem.erase(h);
}
static bool reads(int card, const void* p, size_t n) {  // may `card` read [p, p + n)?
    const unsigned long long a0 = (uintptr_t)p, e = a0 + n;
    for (unsigned long long a = a0; a < e;) {
        auto it = g_map.upper_bound(a);
        if (it == g_map.begin()) return false;
        --it;
        if (a >= it->first + it->second.n || !it->second.acc.count(card)) return false;
        a = it->first + it->second.n;
    }
    return true;
}
extern "C" {
CUresult cuDeviceGet(CUdevice* d, int i) { *d = i; return i >= 0 && i < 4 ? CUDA_SUCCESS : CUDA_ERROR_INVALID_DEVICE; }
CUresult cuDeviceGetAttribute(int* v, CUdevice_attribute, CUdevice) { *v = g_vmm; return CUDA_SUCCESS; }
CUresult cuMemGetAllocationGranularity(size_t* g, const CUmemAllocationProp*, CUmemAllocationGranularity_flags) { *g = GRAN; return CUDA_SUCCESS; }
CUresult cuMemAddressReserve(CUdeviceptr* p, size_t n, size_t, CUdeviceptr, unsigned long long) {
    *p = g_next, g_va[g_next] = n, g_next += n + (1ull << 30);
    return CUDA_SUCCESS;
}
CUresult cuMemAddressFree(CUdeviceptr p, size_t n) {
    EXPECT(g_va.count(p) && g_va[p] == n);
    for (auto& [a, m] : g_map) EXPECT(!(m.h && a >= p && a < p + n));  // still mapped
    g_va.erase(p);
    return CUDA_SUCCESS;
}
CUresult cuMemCreate(CUmemGenericAllocationHandle* h, size_t n, const CUmemAllocationProp* pr, unsigned long long) {
    if (used(pr->location.id) + n > kCard) return CUDA_ERROR_OUT_OF_MEMORY;
    *h = g_h++, g_mem[*h] = {n, pr->location.id}, g_kept[*h] = true;
    return CUDA_SUCCESS;
}
CUresult cuMemRelease(CUmemGenericAllocationHandle h) { g_kept[h] = false; drop(h); return CUDA_SUCCESS; }
CUresult cuMemMap(CUdeviceptr p, size_t n, size_t, CUmemGenericAllocationHandle h, unsigned long long) {
    if (g_map.count(p)) return CUDA_ERROR_INVALID_VALUE;
    g_map[p] = {n, g_mem[h].second, h, {}};
    return CUDA_SUCCESS;
}
CUresult cuMemUnmap(CUdeviceptr p, size_t n) {
    auto it = g_map.find(p);
    if (it == g_map.end() || it->second.n != n) return CUDA_ERROR_INVALID_VALUE;
    const auto h = it->second.h;
    g_map.erase(it);
    drop(h);
    return CUDA_SUCCESS;
}
CUresult cuMemSetAccess(CUdeviceptr p, size_t n, const CUmemAccessDesc* d, size_t nd) {
    std::vector<Map*> in;
    size_t cov = 0;
    for (auto& [a, m] : g_map) if (a >= p && a < p + n) in.push_back(&m), cov += m.n;
    if (in.empty() || cov != n) return CUDA_ERROR_INVALID_VALUE;  // a hole
    const auto keep = g_map;
    for (Map* m : in)
        for (size_t i = 0; i < nd; i++) m->acc.insert(d[i].location.id);
    if (peer_mapped(in[0]->dev) > kPeers) { g_map = keep; return CUDA_ERROR_OUT_OF_MEMORY; }
    return CUDA_SUCCESS;
}
cudaError_t cudaMalloc(void** p, size_t n) {
    std::set<int> acc = {g_dev};
    if (g_p2p) acc = {0, 1, 2, 3};
    if (used(g_dev) + n > kCard || (g_p2p && peer_mapped(g_dev) + n > kPeers)) return cudaErrorMemoryAllocation;
    g_map[g_next] = {n, g_dev, 0, acc};
    *p = (void*)(uintptr_t)g_next;
    g_next += n + (1ull << 30);
    return cudaSuccess;
}
cudaError_t cudaFree(void* p) {
    auto it = g_map.find((uintptr_t)p);
    if (it == g_map.end() || it->second.h) return cudaErrorInvalidValue;  // (a mapped range is not cudaFree's)
    g_map.erase(it);
    return cudaSuccess;
}
cudaError_t cudaGetDevice(int* d) { *d = g_dev; return cudaSuccess; }
cudaError_t cudaSetDevice(int d) { g_dev = d; return cudaSuccess; }
cudaError_t cudaDeviceSynchronize() { g_syncs++; return cudaSuccess; }
cudaError_t cudaGetLastError() { return cudaSuccess; }
// (memory_vmm.h's Range: linked, not used here)
cudaError_t cudaGetDeviceCount(int* n) { *n = 4; return cudaSuccess; }
cudaError_t cudaDeviceCanAccessPeer(int* c, int, int) { *c = g_p2p; return cudaSuccess; }
cudaError_t cudaStreamSynchronize(cudaStream_t) { return cudaSuccess; }
cudaError_t cudaMemsetAsync(void*, int, size_t, cudaStream_t) { return cudaSuccess; }
}

using namespace qe_vmm;

static bool clean() { return g_map.empty() && g_va.empty() && g_mem.empty(); }

int main() {
    {   // a buffer of one card where cudaMalloc has no room: 13 GB of expert groups beside 5 GB that the peers map
        void* kv = nullptr;
        EXPECT(cudaMalloc(&kv, 5 * GB) == cudaSuccess);
        OwnBuf b;
        EXPECT(own_malloc(0, 13 * GB, b, false) == cudaErrorMemoryAllocation && !b.p && b.segs.empty());  // the state before the PR
        EXPECT(own_malloc(0, 13 * GB, b, true) == cudaSuccess && b.p && !b.segs.empty() && b.bytes() >= 13 * GB && b.bytes() % GRAN == 0);
        EXPECT(peer_mapped(0) == 5 * GB && reads(0, b.p, 13 * GB) && !reads(1, b.p, 1));
        OwnBuf c;  // the card is full: nothing is left behind
        EXPECT(own_malloc(0, 3 * GB, c, true) == cudaErrorMemoryAllocation && !c.p && c.segs.empty() && g_va.size() == 1);
        void* more = nullptr;  // room for the peers' buffers of the rest of the load
        EXPECT(cudaMalloc(&more, GB) == cudaSuccess);
        EXPECT(cudaFree(more) == cudaSuccess);
        const int s0 = g_syncs;
        g_dev = 2;
        own_free(0, b);  // waits for the card (kernels may still read it), leaves the current device alone
        EXPECT(g_syncs == s0 + 1 && g_dev == 2 && !b.p);
        g_dev = 0;
        own_free(0, b);
        EXPECT(cudaFree(kv) == cudaSuccess && clean());
    }
    {   // cudaMalloc first; forced (FLASH_TEST_VMM_FALLBACK=1): the range first; without VMM and with the switch off: cudaMalloc alone
        OwnBuf b;
        EXPECT(own_malloc(1, 0, b, true) != cudaErrorInvalidValue);
        own_free(1, b);
        g_map.clear();
        g_dev = 1;
        EXPECT(own_malloc(1, 5 * MB, b, true) == cudaSuccess && b.segs.empty() && reads(3, b.p, 5 * MB));
        own_free(1, b);
        EXPECT(own_malloc(1, 5 * MB, b, true, true) == cudaSuccess && b.segs.size() == 1 && b.bytes() == 6 * MB && !reads(3, b.p, 1));
        own_free(1, b);
        EXPECT(own_malloc(1, 70 * MB, b, true, true) == cudaSuccess && b.segs.size() == 3 && b.bytes() == 70 * MB);
        own_free(1, b);
        EXPECT(own_malloc(1, 5 * MB, b, false, true) == cudaSuccess && b.segs.empty());
        own_free(1, b);
        g_vmm = false;
        EXPECT(own_malloc(1, 5 * MB, b, true, true) == cudaSuccess && b.segs.empty());
        own_free(1, b);
        EXPECT(own_malloc(1, 11 * GB, b, true) == cudaErrorMemoryAllocation && !b.p);
        g_vmm = true;
        g_dev = 0;
        EXPECT(clean());
    }
    {   // a layer's groups of card 0 in the fallback's range, then read by a stage of card 2 (view_groups -> grant_group_peer)
        OwnBuf b;
        EXPECT(own_malloc(0, 300 * MB, b, true, true) == cudaSuccess);
        const uintptr_t a = (uintptr_t)b.p;
        Grants g;
        EXPECT(g.access(a, 0).size() == 1 && !reads(2, b.p, 300 * MB));
        EXPECT(g.grant(a, b.bytes(), 2) && reads(2, b.p, b.bytes()) && reads(0, b.p, b.bytes()) && !reads(1, b.p, 1));
        EXPECT(g.grant(a, b.bytes(), 2) && peer_mapped(0) == b.bytes());  // twice: once
        EXPECT(!g.grant(a, b.bytes(), 64) && !g.grant(a, b.bytes(), -1));
        // a chunk moves (vram_move): unmapped, new memory at its address, access as before. Without the grant card 2 would lose it
        const size_t c = b.segs[0];
        CUmemAllocationProp pr = {};
        pr.location.id = 0;
        CUmemGenericAllocationHandle h;
        EXPECT(cuMemCreate(&h, c, &pr, 0) == CUDA_SUCCESS && cuMemUnmap(a + c, c) == CUDA_SUCCESS);
        EXPECT(!Grants().grant(a, b.bytes(), 1));  // (a grant beside a move would fail: the worker's lock keeps them apart)
        EXPECT(cuMemMap(a + c, c, 0, h, 0) == CUDA_SUCCESS && cuMemRelease(h) == CUDA_SUCCESS);
        const auto ad = g.access(a, 0);
        EXPECT(ad.size() == 2 && ad[0].location.id == 0 && ad[1].location.id == 2);
        EXPECT(cuMemSetAccess(a + c, c, ad.data(), ad.size()) == CUDA_SUCCESS && reads(2, b.p, b.bytes()) && !reads(1, b.p, 1));
        own_free(0, b);
        EXPECT(clean());
    }
    {   // no room left for a peer's mapping: the grant says no (view_groups takes its host copy), the owner keeps its access
        OwnBuf b;
        EXPECT(own_malloc(0, 12 * GB, b, true) == cudaSuccess);
        Grants g;
        EXPECT(!g.grant((uintptr_t)b.p, b.bytes(), 1) && !reads(1, b.p, 1) && reads(0, b.p, b.bytes()));
        EXPECT(g.access((uintptr_t)b.p, 0).size() == 1);
        own_free(0, b);
        EXPECT(clean());
    }
    if (fails) { printf("vmm_own_unit: %d FAILED\n", fails); return 1; }
    printf("vmm_own_unit: all passed\n");
    return 0;
}
