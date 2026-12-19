// Shared collectives: tagged all-reduce (rows, RS, LL16, ar1 norm), all-gather, own-rows RS, copy-engine and staged
// HC all-reduce, link emulation, the comm probe. The pieces below are included in their old order (pure split;
// path map comm.tsv); the anonymous namespace opened in comm_ar.cuh closes in comm_ll16.cuh.
#include "../env.h"
#include "../idle_probe.cuh"  // [q35-idle] QE_IDLE_PROBE_SITE (empty unless QE_IDLE_PROBE)
#include <type_traits>
#include <algorithm>
#include <atomic>
#include <mutex>
#include <unordered_map>

#include "comm.cuh"
#include "watchdog.cuh"

int gemm_i8_variant();  // gemm.cu: W4A8 kernel variant (record format of the fused quantization)
#include "gemv_h16.cuh"

#include "comm_ar.cuh"
#include "comm_ll16.cuh"
#include "comm_host.cuh"
#include "comm_ce.cuh"
#include "comm_hc_staged.cuh"
