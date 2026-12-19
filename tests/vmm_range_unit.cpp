// [dyn-slots-r3fix] (dyn_slots_r3_review L9) qe_vmm::Range (src/common/memory_vmm.h) on a real card: reserve, map, partial map,
// release_above, free_all, chunk >= the request, mapped_bytes, zeroing, move-only ownership. Needs a CUDA card with VMM;
// without one it exits 77 (ctest: skipped). Uses the first visible card and about 8 MB of VRAM.
#include "common/memory_vmm.h"
#include <cstdio>
#include <type_traits>
#include <vector>

// the fatal paths of common.h (the engines link kernels/watchdog.cu): a test failure here
void qe_fatal_cuda(int err, const char* file, int line) {
    printf("FAIL: CUDA error %d at %s:%d\n", err, file, line);
    std::abort();
}
void qe_fatal_check() {
    printf("FAIL: CHECK\n");
    std::abort();
}

#define EXPECT(c) do { if (!(c)) { printf("FAIL line %d: %s\n", __LINE__, #c); fails++; } } while (0)
static int fails = 0;

static_assert(!std::is_copy_constructible_v<qe_vmm::Range> && !std::is_copy_assignable_v<qe_vmm::Range>, "Range is move-only (L3)");
static_assert(std::is_nothrow_move_constructible_v<qe_vmm::Range>, "Range moves");

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n < 1 || cuInit(0) != CUDA_SUCCESS) {
        printf("vmm_range_unit: no CUDA card: skipped\n");
        return 77;
    }
    const int dev = 0;
    cudaSetDevice(dev);
    if (!qe_vmm::supported(dev)) {
        printf("vmm_range_unit: no VMM on card 0: skipped\n");
        return 77;
    }
    cudaStream_t st;
    CUDA_CHECK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    const size_t MB = 1 << 20;
    {
        qe_vmm::Range r;
        EXPECT(r.empty() && r.mapped_bytes() == 0 && r.release_above(0) == 0);
        size_t add = 7;
        EXPECT(r.map_upto(MB, st, &add) && add == 0);  // empty range: nothing to map, success
        // 5 MB in chunks of 2 MB (the granularity on current cards): 3 chunks reserved, total 6 MB
        EXPECT(r.reserve(dev, 5 * MB, 2 * MB, "test range"));
        EXPECT(!r.empty() && r.chunk >= 2 * MB && r.total >= 5 * MB && r.total % r.chunk == 0 && r.mapped_bytes() == 0);
        const size_t c = r.chunk, nch = r.total / c;
        // partial map: the first chunk only
        EXPECT(r.map_upto(1, st, &add) && add == c && r.mapped_bytes() == c);
        EXPECT(r.map_upto(c, st, &add) && add == 0);  // already mapped
        // write, then map the rest (zeroed) and check that the first chunk kept its bytes and the rest is zero
        CUDA_CHECK(cudaMemsetAsync(r.base, 0x5a, c, st));
        EXPECT(r.map_upto(r.total, st, &add) && add == (nch - 1) * c && r.mapped_bytes() == r.total);
        std::vector<unsigned char> h(r.total);
        CUDA_CHECK(cudaMemcpy(h.data(), r.base, r.total, cudaMemcpyDeviceToHost));
        bool first = true, rest = true;
        for (size_t i = 0; i < c; i++) first = first && h[i] == 0x5a;
        for (size_t i = c; i < r.total; i++) rest = rest && h[i] == 0;
        EXPECT(first && rest);
        // release_above: chunks wholly at / past the byte count
        EXPECT(r.release_above(c + 1) == (nch - 2) * c && r.mapped_bytes() == 2 * c);
        EXPECT(r.release_above(c) == c && r.mapped_bytes() == c);
        char* const base = r.base;
        // move: the target owns it, the source is empty (no double release)
        qe_vmm::Range m(std::move(r));
        EXPECT(r.empty() && r.base == nullptr && m.base == base && m.mapped_bytes() == c);
        qe_vmm::Range m2;
        m2 = std::move(m);
        EXPECT(m.empty() && m2.mapped_bytes() == c);
        // owner-only mapping (L1) works the same
        EXPECT(m2.map_upto(m2.total, st, &add, false) && m2.mapped_bytes() == m2.total);
        m2.free_all();
        EXPECT(m2.empty() && m2.base == nullptr && m2.total == 0);
        m2.free_all();  // twice: nothing
    }
    {   // a chunk request below the granularity: refused (nothing held); above it: rounded down to whole granules
        qe_vmm::Range r;
        EXPECT(!r.reserve(dev, MB, 4096, "tiny chunk") && r.empty());
        EXPECT(r.reserve(dev, 3 * MB, 3 * MB, "odd chunk") && r.chunk % (2 * MB) == 0 && r.chunk <= 3 * MB && r.total >= 3 * MB);
        r.free_all();
    }
    CUDA_CHECK(cudaStreamDestroy(st));
    if (fails) { printf("vmm_range_unit: %d FAILED\n", fails); return 1; }
    printf("vmm_range_unit: all passed\n");
    return 0;
}
