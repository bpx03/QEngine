// How the cards reach each other: the start-up choice of the other engines (src/common/kernels/comm.cu), called as the 27B calls it (q27/engine_setup.inc). A TU of its own: the
// engine's device code does not see it. Names, probe, data check and log lines are the common ones: QE_P2P=0, QE_COMM=auto|p2p|ce|host (prompts), QE_DECODE_COMM=auto|p2p|host.
#include "exchange_comm.h"

#include <cstdio>
#include <cstdlib>
#include <stdexcept>

#include "../../common/kernels/comm.cu"

// What comm.cu's collectives, which this engine does not launch, ask of the other engines' files
bool qe_fault_skip(int, const char*) { return false; }
void qe_wd_register(void (*)(const QeWdDev&)) {}          // no device watchdog here: the waits of kernels/ have their own limit (WAIT_NS)
int gemm_i8_variant() { return 0; }
void steer_fix(float*, int, int, const SteerArg&, const bf16*, float, bf16*, __half*, cudaStream_t) { throw std::logic_error("mistral5: no steering"); }
extern "C" __attribute__((visibility("hidden"))) const char* qe_internal_build_id() { return "mistral5"; }   // key of the probe's start-up cache (comm_cache.h); cards, links and driver are in the key too

namespace m5 {
LinkPick link_pick(int ng, int hidden) {
    int dev[4] = {0, 1, 2, 3};
    Comm c = comm_create(ng, 64 * hidden, hidden);          // small: only the choice is used
    if (comm_enable_p2p(c, dev)) fprintf(stderr, "P2P: peer access between all %d GPUs (the paths: [comm] prefill transfers, [comm] decode collectives)\n", ng);
    if (comm_select_path(c, dev, "QE_COMM", false) == kXferHost && c.p2p) {   // false: the P2P path copies with the copy engines
        comm_free_p2p(c, dev);
        fprintf(stderr, "QE_COMM: collectives through pinned host memory (no peer access)\n");
    }
    const LinkPick p{c.p2p, !c.p2p || c.dxfer == kXferHost};
    comm_free_p2p(c, dev);
    for (int i = 0; i < ng; i++) for (uint2* q : {c.hrs[i], c.hag[i]}) if (q) cudaHostUnregister(q), free(q);
    for (void* q : {(void*)c.ll, (void*)c.data, (void*)c.flags}) if (q) cudaFreeHost(q);
    return p;
}
void* link_alloc(size_t bytes, int card) { return comm_host_alloc(bytes, gpu_numa_node(card)); }
void link_free(void* p) { comm_host_free(p); }
}  // namespace m5
