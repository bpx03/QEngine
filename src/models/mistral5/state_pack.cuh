// Memory of a card that stays, one tensor or buffer behind the other in an address range of its own (VMM) that grows at its end. Piece of engine.cu.
// cudaMalloc gives everything above 1 MiB whole pieces of 2 MiB: about 560 tensors and buffers lost 0.4 to 0.5 GiB of a card at their ends [m5-vram-pack].
// Nothing in it is given back alone: what may go has a range of its own (Card::lone; Card::sl: the slices that whole matrices replace, load_own.cuh).
// The peers reach a range only if it was made for that: what a card can map of its peers has a limit (#191), and cudaMalloc memory counts there as a whole. A card has one range for itself and one that
// peers copy out of and store into. Without VMM, or with M5_PACK=0: a cudaMalloc each, which every peer reaches
static bool pack_on(int dev) { return env_int("M5_PACK", 1) && qe_vmm::supported(dev); }   // 0: a cudaMalloc for every tensor and buffer instead of one address range a card
struct Packed {
    char* base = nullptr;
    u64 va = 0, end = 0, at = 0, gran = 0;               // bytes of the range, mapped, in use; the smallest piece of memory
    std::vector<std::pair<CUmemGenericAllocationHandle, u64>> part;   // the mapped memory, one behind the other
    std::vector<void*> loose;                            // without a range
    std::vector<CUmemAccessDesc> who;
    bool off = false;
    // b bytes, a multiple of 256; null: no memory (or no room for the peers to reach it). On the current card, dev
    void* take(u64 b, int dev, bool peers) {
        if (!base && !off) off = !open(dev, peers);
        if (off) {
            void* p = nullptr;
            if (cudaMalloc(&p, b) != cudaSuccess) return nullptr;
            loose.push_back(p), at += b;
            return p;
        }
        if (at + b > end && !grow(at + b - end, dev)) return nullptr;
        char* const p = base + at;
        at += b;
        return p;
    }
    void align(u64 n) { if (!off) at = (at + n - 1) / n * n; }
    bool open(int dev, bool peers) {
        CUdevice cd;
        size_t f = 0, t = 0;
        if (!pack_on(dev) || cuDeviceGet(&cd, dev) != CUDA_SUCCESS || cudaMemGetInfo(&f, &t) != cudaSuccess) return false;
        const CUmemAllocationProp pr = prop(cd);
        size_t g = 0;
        if (cuMemGetAllocationGranularity(&g, &pr, CU_MEM_ALLOC_GRANULARITY_MINIMUM) != CUDA_SUCCESS || !g) return false;
        gran = g, va = (t + g - 1) / g * g;
        CUdeviceptr x = 0;
        if (cuMemAddressReserve(&x, va, 0, 0, 0) != CUDA_SUCCESS) return false;
        base = (char*)(uintptr_t)x;
        for (int g = -1; g < (peers ? NG : 0); g++) {        // the engine's own cards, no other visible one
            const int d = g < 0 ? dev : dev_of(g);
            int can = g < 0;
            if (std::any_of(who.begin(), who.end(), [&](const CUmemAccessDesc& x) { return x.location.id == d; })) continue;   // (tests: several ranks on a card)
            if (!can) cudaDeviceCanAccessPeer(&can, d, dev);
            if (!can) continue;
            CUmemAccessDesc a{};
            a.location.type = CU_MEM_LOCATION_TYPE_DEVICE, a.location.id = d, a.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
            who.push_back(a);
        }
        return true;
    }
    static CUmemAllocationProp prop(CUdevice cd) {
        CUmemAllocationProp pr{};
        pr.type = CU_MEM_ALLOCATION_TYPE_PINNED, pr.location.type = CU_MEM_LOCATION_TYPE_DEVICE, pr.location.id = cd;
        return pr;
    }
    bool grow(u64 more, int dev) {
        more = (more + gran - 1) / gran * gran;
        CUdevice cd;
        if (end + more > va || cuDeviceGet(&cd, dev) != CUDA_SUCCESS) return false;
        const CUmemAllocationProp pr = prop(cd);
        const CUdeviceptr x = (CUdeviceptr)(uintptr_t)(base + end);
        CUmemGenericAllocationHandle h;
        if (cuMemCreate(&h, more, &pr, 0) != CUDA_SUCCESS) return false;
        if (cuMemMap(x, more, 0, h, 0) != CUDA_SUCCESS) { cuMemRelease(h); return false; }
        if (cuMemSetAccess(x, more, who.data(), who.size()) != CUDA_SUCCESS) { cuMemUnmap(x, more), cuMemRelease(h); return false; }
        part.push_back({h, more}), end += more;
        return true;
    }
    void close() {                                       // the card is idle, and nobody uses an address of it any more
        for (void* p : loose) cudaFree(p);
        u64 a = 0;
        for (auto& x : part) cuMemUnmap((CUdeviceptr)(uintptr_t)(base + a), x.second), cuMemRelease(x.first), a += x.second;
        if (base) cuMemAddressFree((CUdeviceptr)(uintptr_t)base, va);
        *this = Packed{};
    }
};
