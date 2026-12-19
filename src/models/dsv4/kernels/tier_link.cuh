#pragma once
// [d14-200-i1-link] link lane device side (DSV4_LINKLANE=dev; host logic in tier_link.h, wiring in engine.cu, ordering test
// tests/test_link_gpu.cu). Words:
//   lz   [R][NE] fp32 (host-mapped): layer l's early-router logits, published at layer l-1's MoE; lzf[0] = seq after them
//   it   [IW] (host-mapped, written by the host pull thread): [0] seq, [1] n, n x {e, card, lidx, ring, use}
//   land [ring] (device, per card): use id of the last copy that landed in each ring slot (written on the link stream)
//   pat  [MAXN] (device, per card and layer): experts this card patched into its pool table (for the revert)
//   rel  (host-mapped, per card and layer): seq of the last pass whose pool kernels on this card are done with the slots
// Waits are bounded by %globaltimer (a host thread or copy that never comes traps, never a silent hang).
#include <cstdint>
#include "../tier_link.h"

namespace lkdev {
constexpr int NE = linklane::NE, MAXN = linklane::MAXN, IW = linklane::IW, IE = linklane::IE;

__device__ __forceinline__ void spin_eq(const volatile int* f, int v, unsigned long long bound_ns) {
    unsigned long long t0, t;
    asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t0));
    for (unsigned it = 0; *f != v; it++) {
        __nanosleep(64);
        if ((it & 1023) == 1023) {
            asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t));
            if (t - t0 > bound_ns) __trap();
        }
    }
}
// after the early-router GEMV (lg [R][NE] on this card): + the ridge bias (bias may be null), in place (the L3
// prefetch's k_route_pub reads lg after this), copy to the host-mapped lz, then flag = seq. One block of NE threads.
__global__ void __launch_bounds__(NE) k_link_pub(float* lg, const float* bias, int R, float* lz, volatile int* flag, int seq) {
    const int e = threadIdx.x;
    for (int r = 0; r < R; r++) {
        float v = lg[(size_t)r * NE + e];
        if (bias) v += bias[e];
        lg[(size_t)r * NE + e] = v;
        ((volatile float*)lz)[(size_t)r * NE + e] = v;
    }
    __syncthreads();
    if (e == 0) {
        __threadfence_system();
        *flag = seq;
        __threadfence_system();
    }
}
// before card `card`'s pool GEMV of the layer (its stream): wait for the pass's pull list, enter this card's pulls into
// its pool table (dls[e] = in-layer slot index), keep them in pat for the revert, then wait for the landing of every
// pull this pass's routing chose (ids [nids], the card's copy of the routed ids). Pulls nobody chose are not waited for.
__global__ void k_link_apply(int* dls, const volatile int* it, int seq, int card, const int* ids, int nids,
                             const volatile int* land, int* pat) {
    if (threadIdx.x != 0) return;
    spin_eq(it, seq, 125000000000ull);   // review L6: after the host's 120 s DCHECK
    __threadfence_system();
    const int n = min(it[1], MAXN);
    int k = 0;
    int wr[MAXN], wu[MAXN], nw = 0;
    for (int i = 0; i < n; i++) {
        const volatile int* x = it + 2 + i * IE;
        if (x[1] != card) continue;
        const int e = x[0];
        dls[e] = x[2];
        pat[k++] = e;
        bool chosen = false;
        for (int q = 0; q < nids; q++) chosen |= ids[q] == e;
        if (chosen) { wr[nw] = x[3]; wu[nw] = x[4]; nw++; }
    }
    for (; k < MAXN; k++) pat[k] = -1;
    for (int i = 0; i < nw; i++) spin_eq(land + wr[i], wu[i], 125000000000ull);
    __threadfence();
}
// after the card's last reader of the layer's pool table (its stream): the pulls out of the table again, then rel = seq
__global__ void k_link_revert(int* dls, int* pat, volatile int* rel, int seq) {
    if (threadIdx.x != 0) return;
    for (int k = 0; k < MAXN; k++) {
        const int e = pat[k];
        if (e >= 0) dls[e] = -1;
        pat[k] = -1;
    }
    __threadfence_system();
    *rel = seq;
    __threadfence_system();
}
// on the card's link stream after a pull's copy (and its gq8 repack): the slot holds use id `use`
__global__ void k_link_landed(volatile int* land, int use) {
    __threadfence();
    *land = use;
    __threadfence();
}
// load the four kernels on the current device now (lazy module loading: a first launch while a link kernel spins would
// wait for it, a deadlock; the GPU2 test hit it). Synchronous, at init only. scratch = 64 device ints (zeroed here).
inline cudaError_t warm(int* scratch, cudaStream_t st) {
    cudaMemsetAsync(scratch, 0, 64 * 4, st);
    k_link_landed<<<1, 1, 0, st>>>(scratch, 0);
    k_link_apply<<<1, 32, 0, st>>>(scratch + 8, scratch, 0, -1, scratch + 40, 0, scratch, scratch + 48);   // it[0] = 0 = seq, n 0
    k_link_revert<<<1, 32, 0, st>>>(scratch + 8, scratch + 48, scratch + 56, 0);
    k_link_pub<<<1, NE, 0, st>>>(nullptr, nullptr, 0, nullptr, scratch + 60, 0);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) return e;
    return cudaStreamSynchronize(st);
}
}  // namespace lkdev
