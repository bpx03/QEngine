#pragma once
// [d14-200-seedtier] the W13 stream order in one place, used by the engine (engine.cu st_copy) and by
// tests/test_seedtier_gpu.cu (review M3): the caller forks after every read of src on its compute stream s; the seed
// copy runs on the side stream; the events that free src are recorded on the side stream right after the copy (the
// only read of src there), before the repack (review M1: the stage ring does not wait for a low-priority repack on
// another card); late_free (DSV4_GQ8CHK, whose checker copies src after the pack) records them after the pack instead.
#include <cuda_runtime.h>

namespace seedtier {

template <class Pack>
inline cudaError_t fork_copy(cudaStream_t s, cudaEvent_t fork, cudaStream_t side, void* dst, const void* src, size_t n,
                             const cudaEvent_t* frees, int nfree, bool late_free, Pack&& pack, int dst_dev = -1,
                             int src_dev = -1) {
    cudaError_t e;
    if ((e = cudaEventRecord(fork, s)) != cudaSuccess) return e;
    if ((e = cudaStreamWaitEvent(side, fork, 0)) != cudaSuccess) return e;
    // [dsv4-vram-headroom] dst_dev / src_dev given: a peer copy (the only one that works into a VMM pool without peer access)
    if ((e = dst_dev >= 0 ? cudaMemcpyPeerAsync(dst, dst_dev, src, src_dev, n, side)
                          : cudaMemcpyAsync(dst, src, n, cudaMemcpyDeviceToDevice, side)) != cudaSuccess)
        return e;
    if (!late_free)
        for (int i = 0; i < nfree; i++)
            if ((e = cudaEventRecord(frees[i], side)) != cudaSuccess) return e;
    pack();
    if (late_free)
        for (int i = 0; i < nfree; i++)
            if ((e = cudaEventRecord(frees[i], side)) != cudaSuccess) return e;
    return cudaSuccess;
}

// review M1, second half: the repack off the copy stream. A pack on the side stream itself (or one the side stream
// waits for) still holds the next seed copy, and so the next free event, behind it: the ring waits for the repack
// anyway (seedtier_gpu_test measures it). pack_on runs fn(ps) on its own stream ps after the copy; nobody but the
// final join waits for ps (the caller records an event on ps after the last pack and joins it before the tables)
template <class Fn>
inline cudaError_t pack_on(cudaStream_t side, cudaEvent_t ev, cudaStream_t ps, Fn&& fn) {
    cudaError_t e;
    if ((e = cudaEventRecord(ev, side)) != cudaSuccess) return e;
    if ((e = cudaStreamWaitEvent(ps, ev, 0)) != cudaSuccess) return e;
    fn(ps);
    return cudaSuccess;
}

}  // namespace seedtier
