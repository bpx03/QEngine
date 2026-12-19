// 27B tensor-core attention (prefill chunks, decode / MTP verification, FP8 cache). The pieces below are included in
// their old order (q27 split, a pure move; path map q27_attn_prefill.tsv); the anonymous
// namespace opened in attention_prefill_tc.cuh closes in attention_prefill_persist.cuh.
// Tensor-core attention (head_dim 256) for prefill chunks and for decode / MTP verification.
//
// One kernel template covers both:
//   prefill: block = 64 query rows of one local q head (4 warps x 16 rows), keys [0, causal end)
//   decode : block = one sequence split of one kv head; rows = (head in GQA group, new token)
//            pairs padded to NW*16, writes unnormalized partials for attn_combine
// Keys stream from the kv cache in tiles of 32. With an FP8 (e4m3) cache, tiles arrive as fp8
// through a double-buffered cp.async stage (half the bytes) and are widened to bf16 in shared
// memory; the per-tensor k/v scales are folded into the score scale and the output.
#include "../env.h"
#include <algorithm>
#include <chrono>
#include <cstring>
#include <thread>
#include <functional>
#include <vector>
#include <cfloat>

#include <cuda_fp8.h>

#include "ops.cuh"
#include "watchdog.cuh"

#include "attention_prefill_tc.cuh"
#include "attention_prefill_pf8.cuh"
#include "attention_prefill_pp8.cuh"
#include "attention_dec8.cuh"
#include "attention_prefill_kvpre.cuh"
#include "attention_prefill_persist.cuh"
#include "attention_prefill_host.cuh"
#include "attention_prefill_bench.cuh"
