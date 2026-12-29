# GLM engine (GLM-5.3-Flash INT4, 3 x 24 GB + host RAM): agent notes

TP over the cards (KDA / MLA heads, expert and dense MLP columns), mHC residual 4 x 4096 in fp32, routed experts INT4
g128 in a per-card VRAM cache backed by pinned host RAM, cold experts on the CPU lane, MTP drafts. Namespace `glm`.
Needs 3 x 24 GB cards and about 192 GB of host RAM (the experts, about 157 GB, stay pinned there).

## Layout

Several translation units (CMake target `qglm`). The three big ones are umbrellas that include their role pieces in a
fixed order inside `namespace glm`; pieces are not standalone headers.

| File | Holds |
|---|---|
| `engine.h` | constants, `Plan`, slice layouts, `Worker` / `Engine` structs and the API (`capi.cpp` uses it) |
| `format_kv.h` | row forms of the K/V cache (`GLM_KV`: `bf16`, `fp8`, `k4`): size, pack, unpack, name; host and device |
| `kernels.h` | declarations of the kernel launchers of `kernels.cu` |
| `engine.cu` (TU) | head: includes, timers, `CUBLAS_CHECK`; pieces below |
| `load_util.cuh`, `load_worker.cuh`, `load.cuh` | checkpoint access + upload helpers; `Worker::init` (one card); `Engine::host_barrier`, `run_all`, `load` |
| `memory_acts.cuh` | activation / sequence buffers, banks, views |
| `step_ops.cuh` | worker GEMM / projection wrappers (`lin`), all-reduce, mHC pre / merge |
| `attention_kda.cuh`, `attention_mla.cuh` | KDA layer; MLA + DSA indexer layer |
| `moe.cuh` | dense MLP, routed experts (prefill body), cold-expert staging, CPU lane hand-off |
| `exchange_ce.cuh`, `prefill_owner.cuh` | copy-engine prefill all-reduce; row-owner prefill and the layer forms (`layer`) |
| `prefill.cuh` | `Engine::forward`, MTP prefill, `reset` |
| `step.cu` (TU) | decode / verify step; head: device helpers; pieces below |
| `kernels/tier_admit.cuh`, `kernels/steer_step.cuh` | step kernels: expert plan, host requests, read-through admissions, lane waits; steering write |
| `step_layer.cuh`, `drafter_chain.cuh` | worker side of a step (graphs, MoE decode, MLA decode, MTP); draft chain on the device |
| `step_spec.cuh`, `step_release.cuh`, `sample.cuh` | `Engine` decode / verify / speculative steps; constrained steps, stop trim, `generate`; sampling |
| `memory_lend.cuh`, `tier_coord.cuh` | prefill buffers lent from the slab tail, MLA pages; host coordinator (admission policy) |
| `kernels.cu` (TU) + `kernels/*.cuh` | device code by role (below) |
| `exchange_ar.cu` | fp32 P2P all-reduce of decode rows |
| `moe_prefill8.cu`, `prefill_gemm8.cu` | prefill routed experts on INT8 tensor cores (W4A8); prefill dense projections on INT8 tensor cores |
| `kv_snap.cu` | prefix snapshots for longest-common-prefix reuse |
| `tier_lane.cpp/.h`, `tier_lane_isa.cpp` | CPU lane (cold experts on host cores); its kernels, built twice (AVX-512, AVX2) |
| `load_plan.cpp` | card plan and host slice layout (shared with the lane test) |
| `capi.cpp` | C API of `libqglm.so` (server) |
| `SWITCHES.md` | generated list of every env switch |

`kernels/` pieces of `kernels.cu`: `hc.cuh` (embedding, mHC), `hc_boundary.cuh` (fused decode block boundary),
`hc_prefill.cuh` (merge + next mixes, prefill), `attention_kda.cuh`, `attention_kda_prefill.cuh` (chunked delta rule),
`attention_mla.cuh`, `attention_mla_prefill.cuh` (tensor-core query blocks), `attention_indexer.cuh` (MLA prep, pooled
keys, scores), `attention_indexer_select.cuh` (token selection), `attention_indexer_tc.cuh` (prefill scores on tensor
cores), `router.cuh`, `moe.cuh` (glu, dequant, gather / scatter), `moe_gemv.cuh` (decode expert GEMV), `format_int8.cuh`,
`step_w8a8.cuh` (W8A8 decode GEMV), `drafter_mtp.cuh`, `head.cuh` (argmax, top-k, dtype copies).

Small launch-site kernels stay next to their host code (`k_seq_inc` in the `step.cu` head, `k_chain_put`,
`k_hist_io`, `k_ce_out`, `k_lane_gather`, ...): each piece's `Holds:` line names them.

From common: none (shared code used: `src/common/{common,env,json,load_safetensors,memory_host,steer,gpu_diag}.h`, `src/common/kernels/comm.cuh` + `watchdog.cuh`, objects of `qkernels`).

Not used: config, state, main (constants and structs in `engine.h`; no standalone runner: the server drives `libqglm.so`).

## Build

`cmake --build build --target qglm` -> `build/libqglm.so` (Linux only; block in the top-level `CMakeLists.txt`). The
lane kernels are built twice (`glm_cpu_avx512`, `glm_cpu_avx2`, picked from cpuid; `GLM_CPU_ISA=avx2` forces AVX2); no
`-march`. `GLM_SRC_DIR` (build-time repo root) is the fallback for the data files in `tools/glm/`.

## Flags

- User settings: `docs/models/glm-5.3-flash.md` and `docs/advanced.md`.
- `GLM_MARGIN_MB` (card memory left free, MiB, one value for all cards): the server sets it for `--free-vram`.
- No drafts: the server's `--mtp-k 0`, which sets `GLM_MTP=0`: `spec_start` with k = 0 for every reply, and prompts do not write the MTP
  layer's rows. k = 0 in `qe_start3` alone still writes them: the next reply on them may draft. The layer stays loaded: snapshots and
  parked replies (several conversations take turns) have its rows in their layout and are off without it.
- Every env switch: `SWITCHES.md` (grep it). `kind` `user`, `internal` (A/B, debug, probes) or `test` (test hooks).

## Checks before a PR

- ctest: `glm_drafts_off` (`GLM_MTP=0`, the start of a reply and a prompt over a mock) and `glm_kvform_unit` (the row forms of the cache, `format_kv.h`). Nothing else covers this dir; the engine must build.
- Output and speed need 3 cards and the host RAM, through the server (`CONTRIBUTING.md`). `GLM_DET=1` (the default)
  makes a reply independent of the expert-cache state, so a greedy reply must be equal before and after.

## K/V cache

11 MLA layers and the MTP layer keep rows (the KDA layers keep states, no rows): a latent row of 512 values per token and
an index key of 128 values per 4 tokens, the same on every card, at the end of the expert slab. `GLM_KV` picks their form
at the start, by name or bits (16, 8, 4); an unknown value ends it:

| `GLM_KV` | latent row + key | KB per token and card | 262,144 tokens, per card |
|---|---|---:|---:|
| `bf16` (default) | 1,024 + 512 B | 13.8 | 3.62 GB |
| `fp8` | 512 + 128 B, 8 bits a value | 6.5 | 1.71 GB |
| `k4` | 272 + 128 B, 4 bits a latent value, 8 a key value | 3.6 | 0.96 GB |

- What a smaller form frees holds experts, so it pays at long contexts. The start line says how many slots.
- `Layer::kc` / `pk` keep their old pointer types, the bytes are the form's: reach rows only through `Engine::kc_row`,
  `pk_row`, `kvf` and the kernel templates. A new form = a struct in `format_kv.h` and its place in `KvForms`.
- Besides the cache, the buffers that read a prompt grow with the context (`alloc_acts`: index scores of 8,192 rows,
  2.1 GB at 262,144 tokens; `ukb`, 0.27 GB). They are lent from the slab while a prompt is read.

## Pitfalls

- Pieces are included in a fixed order; a new kernel goes into the `kernels/` piece of its role.
- `src/common/kernels/comm.cu` holds GLM's owner-mode reduce-scatter (`QE_AR_RS_ROWS`): a change there touches GLM too.
