// Qwen3.8-Flash-Next worker: loading of one card's slice and the decode forward (see engine.h).
#include <cstdarg>
#include "../../common/env.h"
#include "../../common/idle_probe.cuh"  // [q35-idle] QE_IDLE_PROBE_SITE (empty unless QE_IDLE_PROBE)
#include "../../common/qe_log.h"
#include "../../common/drv_gate.h"
#define QE_FLASH_DEV_TU  // [q35-int6-rev L4] the one TU whose c_grp_bytes is set (engine.h)
#include "engine.h"
#include "exchange_pp_plan.h"
#include "../../common/kv_slots.h"
#include "../../common/drafter_lookup.h"
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cerrno>
#include <atomic>
#include <new>
#include <cstring>
#include "kernels.cuh"
#include "kernels/prefill_quant.cuh"
#include "w8_repack.cuh"
#include "../../common/kernels/watchdog.cuh"
#include "../../common/gpu_diag.h"
#include "../../common/memory_host.h"
#include "../../common/memory_pressure.h"
#include <unistd.h>
#include "../../common/kernels/ops.cuh"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <sstream>
#include <thread>
#include <mutex>
#include <chrono>
#include <functional>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <dirent.h>
#include <deque>
#include <memory>
#include <condition_variable>
#include <cuda.h>
#include <fcntl.h>
#include <unistd.h>
#include "tier_disk.h"       // [disk-tier-r3] tier margin / floor
#include "../../common/smem_limit.h"  // a kernel's shared-memory limit per card, only ever raised
#include "tier_disk_file.h"  // [disk-tier-r2] the group file
#include "tier_disk_ram.h"   // [disk-tier-r3] the RAM tier's bookkeeping
#include "tier_disk_gate.h"  // [disk-tier-r23fix] the gate's host side
#include "tier_disk_io.h"    // [disk-tier-r23fix] the group file's reader pool
#include "tier_disk_hint.h"
#include "tier_seed.h"  // [qfn2-ecdecay-p2p] expert-cache prior seeds  // [disk-tier-r4] reads ahead of the gates (lookahead, prefill ahead)
#include "tier_disk_stage.h" // [disk-tier-r45fix] the staging ring request (state machine)
#include "tier_disk_ngram.h"  // [disk-tier-r4] n-gram rows of the disk tier
#include "tier_disk_groups.h"     // [disk-tier-r45fix] a layer's group map + cold list
#include <random>
#include <sys/file.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#include "balance_plan.h"
#include "../../common/kernels/comm_rule.h"

// CUDA module loading EAGER, set when the library / flash_run is loaded (before the first CUDA call). With lazy loading
// the first launch of a kernel loads its module, and in the eager first batch of a graph key that load can wait while
// the device spins on a peer's flags whose card waits for this one: FLASH_COMM=ce + pfsel deadlocked 2 of 2 runs at the
// base, 0 of 8 with EAGER (qfn_ce_eager_2026-10-27). A value set by the user is kept (CUDA_MODULE_LOADING=LAZY: off).
//
// The only environment write of this engine, here because no engine thread exists yet (the server keeps numpy's OpenBLAS
// pool from starting before this: server/app.py): setenv may realloc environ and a getenv on another thread then walks
// freed memory (issue #11). Any other setting is a variable. When CUDA is already up (torch for --vision), the write comes
// too late to change anything and other threads exist: skipped, the engine loads its kernels itself (preload_kernels).
//
// The GEMM autotuner picks per process by timing (choices and so the rounding differ between processes); the cost model's
// choice is as fast for the flash shapes (text 928 prefill 169.6 vs 169.7 ms) and the same in every process: off unless
// QE_GEMM_TUNE is set explicitly.
__attribute__((constructor)) static void qe_process_env() {
    int nd = 0;  // the driver API does not start CUDA: NOT_INITIALIZED until someone has
    if (!env_set("CUDA_MODULE_LOADING") && cuDeviceGetCount(&nd) == CUDA_ERROR_NOT_INITIALIZED)
        setenv("CUDA_MODULE_LOADING", "EAGER", 1);  // empty = unset (env.h)
    gemm_tune_default(false);
}
#ifdef _WIN32
// [win] MSVC has no constructor attribute: a static initializer of this translation unit runs it at load the same way
static const int qe_process_env_init = (qe_process_env(), 0);
#endif

namespace flash {

// Topic pieces (src/models/qfn/, canonical role names), included here inside namespace flash in their original
// order, so every translation unit sees the same code as before the R5 split.
#include "load.cuh"
#include "format.cuh"   // [r5-qtypes] expert-format branches (kf_levels16, nf4_layer_format), sizes vs qtypes
#include "load_weights.cuh"
#include "load_alloc.cuh"
#include "memory.cuh"
#include "memory_lend.cuh"
#include "tier_cache.cuh"
#include "steer_host.cuh"
#include "step_layer.cuh"
#include "step.cuh"
#include "prefill_batch.cuh"
#include "prefill_batch_cp.cuh"
#include "prefill_multi.cuh"
#include "step_spec.cuh"
#include "kv_stream_host.cuh"

#include "drafter_dfl.cuh"  // [q35-dflash-build] DFlash2 block drafter (Worker::dfl_*)

}  // namespace flash

#include "step_rows.cuh"  // batched steps over several sequence slots

// FLASH_XBYTES=1: the bytes this card sent to its peers in the prefill forwards so far, per exchange kind, per prompt
// (prefill only: xb_add counts while pf_; decode's allreduce_ll16 / batched steps are not counted, issue #80)
// token and per token and layer of that kind (QSA kinds: per QSA layer)
void flash::Worker::xb_report(size_t ntok) const {
    static const char* kn[8] = {"mixer RS (bf16 partials)", "MoE-input AG (xh fp16)", "MoE RS (bf16 partials)",
                                "mixer-input AG (xh fp16)", "QSA q (fp16)", "QSA partials (fp16 + m, l)",
                                "QSA indexer keys", "last-row residual"};
    int nq = 0;
    for (const Layer& L : L_) nq += L.full;
    double tot = 0, trunk_pl = 0;
    for (int k = 0; k < XB_N; k++) tot += xb_[k];
    fprintf(stderr, "[xbytes] rank %d (prefill only; decode exchanges are not counted): %.1f MB sent to peers for %zu prompt tokens = %.1f KB/token (%d layers, %d QSA)\n", p_.rank,
            tot / 1e6, ntok, ntok ? tot / ntok / 1e3 : 0.0, LAYERS, nq);
    for (int k = 0; k < XB_N; k++) {
        if (!xb_[k]) continue;
        const bool q = (k & 7) >= XB_Q && (k & 7) <= XB_IDX;
        const int nl = k >= 8 ? 1 : q ? nq : LAYERS;
        const double pl = ntok ? (double)xb_[k] / ntok / nl : 0.0;
        if (k < 8) trunk_pl += ntok ? (double)xb_[k] / ntok / LAYERS : 0.0;
        fprintf(stderr, "[xbytes] rank %d %s%-28s %9.1f MB  %8.0f B/token/%s\n", p_.rank, k >= 8 ? "MTP " : "", kn[k & 7],
                xb_[k] / 1e6, pl, k >= 8 ? "block" : q ? "QSA layer" : "layer");
    }
    fprintf(stderr, "[xbytes] rank %d trunk average %.0f B/token/layer\n", p_.rank, trunk_pl);
}
