// 27B worker (Worker, one card): KV pool and slots, exchanges, weight load, snapshots, graphs, decode / batch / spec
// forwards, LSA, prefill, head, MTP, steering, lookup drafts. The pieces below are included in their old order (q27
// split, a pure move; path map q27_model.tsv). Layout: AGENTS.md of the 27B engine.
#include <functional>
#include <cuda.h>
#include <atomic>
#include <unistd.h>
#include "../../common/env.h"
#include "../../common/vram_free.h"
#include <unistd.h>
#include <chrono>
#include "engine_worker.h"
#include "format_w4.h"
#include "../../common/kernels/ar_fused.cuh"
#include "../../common/kernels/watchdog.cuh"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

#include "kv_pool.inc"
#include "exchange.inc"
#include "load.inc"
#include "kv_snap.inc"
#include "sample.inc"
#include "step_graph.inc"
#include "step.inc"
#include "step_rows.inc"
#include "attention_lsa.inc"
#include "prefill.inc"
#include "head.inc"
#include "drafter_mtp.inc"
#include "steer_capture.inc"
#include "prefill_chunk.inc"
#include "drafter_spec.inc"
