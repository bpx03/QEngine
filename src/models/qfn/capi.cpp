// C API of the Flash-Next engine for the server (server/qe_capi.h: tier 0, chunked prefill, cache, archive, monitor
// and the single functions). One sequence is resident on the GPUs; the other conversations wait in a host-RAM archive
// (KV segments + recurrent states, FLASH_KV_ARCHIVE_GB) and come back without a re-prefill; a new prompt starts from
// the longest cached prefix (the live sequence, an archived end state, or a checkpoint of the committed state at the
// system end / every FLASH_CKPT tokens / the prompt end - 1, or a pinned system-prompt prefix). The system-end
// checkpoint of every agent kind is also pinned (KV [0, system end) + its state) outside the archive's LRU, in its own
// host budget FLASH_PREFIX_GB: a full archive never makes the next agent of a known kind prefill its system prompt
// again (27B QE_PREFIX_GB). Built as libqflash.so.
#include "../../common/env.h"
#include "../../common/vram_free.h"
#include "../../common/qe_log.h"
#include "../../common/drv_gate.h"
#include "../../common/img_table.h"
#include "prefill_pick.h"
#include "tier_disk.h"
#include "prefill_ngram.h"
#include "../../common/kv_order.h"
#include "../../common/drafter_lookup.h"
#include "drafter_mtp_k.h"  // the draft-count cap, in a CUDA-free header a unit test can read
#include "../../common/kv_slots.h"
#include "../../common/kernels/watchdog.cuh"
#include <optional>
#include <dirent.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <cerrno>
#include <csignal>
#include <limits.h>
#include <cuda_profiler_api.h>
#include <sys/mman.h>
#include <malloc.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cfloat>
#include <cmath>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <condition_variable>
#include <new>
#include <sstream>
#include <string>
#include <thread>
#include <future>
#include <unordered_set>
#include <vector>

#include "../../common/json.h"
#include "engine.h"
#include "exchange_pp_plan.h"
#include "exchange_pp.h"
#include "../../common/kernels/comm_cache.h"
#include "load_probe.h"
#include "steer.h"
#include "capi_guard.h"
#include "kv_evict.h"
#include "memory_slabs.h"
#include "kv_disk.h"
#include "kv_disk_turns.h"
#include "../../common/memory_host.h"
#include "../../common/memory_budget.h"
[[noreturn]] void qe_wd_host_timeout(const char* what);  // kernels/watchdog.cu: report + exit 75
#include "../../common/gpu_guard.h"
#include "../../common/memory_pressure.h"
#include "../../common/gpu_diag.h"

using namespace flash;

namespace {
std::vector<std::string> split(const std::string& s, char c) {
    std::vector<std::string> v;
    std::string cur;
    for (char ch : s) {
        if (ch == c) { v.push_back(cur); cur.clear(); }
        else cur += ch;
    }
    if (!cur.empty()) v.push_back(cur);
    return v;
}

void ngram_row(const HostTables& ht, const std::vector<int>& h, int t, bf16* out) {
    // shifted token s is used iff no EOS sits in [t - s, t - 1] (the previous EOS ends the segment): only the two
    // previous positions decide (prefill-r4: the scan back to the last EOS was O(t) per token, O(n^2) per prompt:
    // 100K prompt 14 -> 60 ms of host time per 4K batch, serial with the GPU)
    // image rows (content ids >= kImgToken) hash as <|image_pad|>, like the HF / vLLM PLE input ids
    long long sh[3];
    sh[0] = dev_tok(h[t]);
    sh[1] = (t >= 1 && h[t - 1] != EOS) ? dev_tok(h[t - 1]) : EOS;
    sh[2] = (t >= 2 && h[t - 1] != EOS && h[t - 2] != EOS) ? dev_tok(h[t - 2]) : EOS;
    auto mul = [](long long a, long long b) { return (long long)((unsigned long long)a * (unsigned long long)b); };
    const long long big = mul(sh[0], ht.mult[0]) ^ mul(sh[1], ht.mult[1]);
    const long long tri = big ^ mul(sh[2], ht.mult[2]);
    for (int k = 0; k < PLE_HEADS; k++) {
        long long r = (k < 8 ? big : tri) % ht.vsz[k];
        if (r < 0) r += ht.vsz[k];
        const long long row = r + ht.voff[k];
        ht.row(row, out + k * PLE_DIM);
    }
}

// rows t0 .. t0 + m - 1 of the n-gram embedding (PLE input) in parallel: host reads of the n-gram table, serial with
// the GPU between prefill batches (prefill-r4)
// (persistent workers, prefill_ngram.h: no thread spawns per batch)
static void ngram_rows(const HostTables& ht, const std::vector<int>& h, int t0, int m, bf16* out,
                       const std::atomic<bool>* cancel = nullptr) {
    flash_ng::rows_par(h, t0, m, (unsigned short*)out, H, [&ht](const std::vector<int>& hh, int t, unsigned short* o) { ngram_row(ht, hh, t, (bf16*)o); },
                       cancel);
}

// Topic pieces (capi_<sub>.inc, canonical role names), included here in their original order, so the
// translation unit sees the same code as before the R5 split. Pieces 1-4 sit inside the anonymous namespace
// (pieces 1-4 hold struct FE), pieces 5-10 inside extern "C".
#include "capi_state.inc"
#include "capi_kv.inc"
#include "capi_kv_disk.inc"
#include "capi_kv_preempt.inc"
}  // namespace

extern "C" {
#include "capi_pp_prefill.inc"
#include "capi_pp.inc"
#include "capi_load.inc"
#include "capi_prefill.inc"
#include "capi_step.inc"
#include "capi_control.inc"
}  // extern "C"
