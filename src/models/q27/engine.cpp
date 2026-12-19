// 27B engine (Engine): sequence slots, KV pool plan, host archive and disk tier, admission, decode / batch / spec
// steps, VRAM pressure, DFlash2 setup. The pieces below are included in their old order (q27 split, a pure move;
// path map q27_engine.tsv). Layout: AGENTS.md of the 27B engine.
#include <atomic>
#include <cuda_profiler_api.h>
#include "../../common/env.h"
#include "engine.h"
#include "../../common/drv_gate.h"
#include "../../common/kernels/watchdog.cuh"
#include "../../common/kernels/gemv.cuh"
#include "../../common/memory_others.h"
#include "../../common/memory_budget.h"

#include <sys/mman.h>
#include "kv_snap_policy.h"
#include "kv_disk_eager.h"
#include "../../common/kv_order.h"
#include "../../common/kv_slots.h"
#include "../../common/kernels/comm_cache.h"

#include <array>
#include <chrono>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <tuple>

#include <dirent.h>
#include <fcntl.h>
#include <limits.h>
#include <sys/stat.h>
#include <unistd.h>

LoadDrop g_load_drop27;  // load-time page cache of the layer tensors (engine_worker.h; set up before the load)

extern std::atomic<bool> g_qe_loaded;
static double vnow_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
size_t qe_release_load_scratch();  // engine_worker.cpp
extern std::function<bool(Worker*, size_t)> g_pool_emergency;  // engine_worker.cpp
#include "engine_setup.inc"
#include "kv_plan.inc"
#include "kv_park.inc"
#include "kv_prefix.inc"
#include "kv_host.inc"
#include "memory_pressure.inc"
#include "kv_archive.inc"
#include "kv_disk.inc"
#include "engine_control.inc"
#include "prefill_start.inc"
#include "step_launch.inc"
#include "memory.inc"
#include "step_calibrate.inc"
#include "drafter_dfl.inc"
