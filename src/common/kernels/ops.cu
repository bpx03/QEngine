// Shared ops: embedding, RMSnorm, RoPE, attention prep / split / combine, Gated DeltaNet (conv, qk, core, replay,
// commit, dn_core2-4), argmax, sibling rows. The pieces below are included in their old order (pure split; path
// map ops.tsv); the anonymous namespace opened in ops_attn.cuh closes in ops_dn.cuh.
#include <atomic>
#include "../idle_probe.cuh"  // [q35-idle] QE_IDLE_PROBE_SITE (empty unless QE_IDLE_PROBE)
#include <climits>
#include "../env.h"
#include <algorithm>
#include <cfloat>

#include <cuda_fp8.h>

#include "ops.cuh"
#include "watchdog.cuh"
#include "gemv_h16.cuh"

#include "ops_attn.cuh"
#include "ops_dn.cuh"
#include "ops_host.cuh"
#include "ops_dn_core.cuh"
#include "ops_dn_host.cuh"
#include "ops_sib.cuh"
