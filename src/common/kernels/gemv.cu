// Shared decode GEMVs: INT4 (bf16 / fp16 accumulate, packed rows), W16, INT8 (W8 / W8V / W8S), Q8, quantizers, the
// early-launch experiment, warp picks and launchers. The pieces below are included in their old order (pure split;
// path map gemv.tsv); the anonymous namespace opened in gemv_w4.cuh closes in gemv_early.cuh.
#include "../env.h"
#include <atomic>
#include <cstdint>
#include <climits>
#include "../idle_probe.cuh"  // [q35-idle] QE_IDLE_PROBE_SITE (empty unless QE_IDLE_PROBE)
#include "gemv.cuh"
#include "fzar.cuh"
#include "gemv_h16.cuh"
#include "q8_layout.h"
#include "ar_fused.cuh"

#include "gemv_w4.cuh"
#include "gemv_w4h.cuh"
#include "gemv_q8.cuh"
#include "gemv_early.cuh"
#include "gemv_host.cuh"
