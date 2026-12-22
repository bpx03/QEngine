# Mistral 5 Nano engine (95B-A7B, 3 x 24 GB; 2 and 4 cards: own builds)

Tensor parallel on three cards (else: "2 and 4 cards"). Chunked prefill, decode of 1 to 32 conversations, greedy
or sampled, drafts from the checkpoint's MTP layer, image input. Namespace `m5`.

A block is a mixer (32 GDP: recurrent, 24 heads, three Householder writes per token; 8 sparse MQA: an indexer picks 2,048 rows) and an
FFN (28 MoE with a shared expert, 4 dense, 8 none). Three residual streams; routed experts read those before the mixer.

## Layout

| File | Holds |
|---|---|
| `engine.h` | model constants, `Config`, the `Engine` API used by `main.cpp` |
| `state.cuh`, `state_split.h` | block pattern, `Layer`, `Card`, `Engine::Impl`; shares of 2, 3, 4 cards |
| `step_vram.cuh`, `memory_start.h` | 4 cards: VRAM guess, start plan |
| `step_rank.cuh` | rank to card; `-DM5_TEST_MAP`: `M5_TEST_CARDS=0,1,2,0` |
| `load.cuh` | slices, repack; only `load_experts` knows how w1, w2 lie |
| `step_launch.cuh` | jobs of a launch, launch order |
| `step_rows.cuh` | steps of several rows: `rows_block`, `Engine::step`, `commit`; `M5_SEL_PRUNE`, `M5_SCAN_CH` |
| `step_plan.h` | row places, commit lists, times for the choice of drafts |
| `step_mtp.cuh` | MTP drafter: passes (`M5_MTP_WIN`), number of drafts, `round`, `feed`, `feed_multi` |
| `sample_rule.h`, `sample_pick.h`, `step_sample.cuh` | sampling rule, noise: same bits |
| `capi.cpp`, `capi_srv.*` | server library (`server/qe_capi.h`): API, `qe_vram_lend`; slots, the worker |
| `capi_cache.cpp`, `capi_archive.h` | start, prompt calls, growth, end; archive; `M5_WARM` |
| `kv_pool.h`, `step_pool.cuh` | pages of K/V rows, states; VMM range, tables, host copies; `--kv ram`; images |
| `step_batch.cuh` | many conversations with drafts: passes, rows |
| `kv_split.h`, `step_split.cuh`; `kv_plan.h`, `step_uneven.cuh` | split K/V cache; `M5_KV_SPLIT` |
| `step_steer.cuh`, `kernels/steer.cuh` | steering: vectors, choice per sequence; its all-reduce |
| `load_basis.cuh` | directions of the draft head |
| `exchange_comm.*` | P2P or host memory |
| `step.cuh` | construction, reset, graphs, decode loop |
| `prefill.cuh` | chunked prefill: lanes, collectives, history |
| `*_check.cuh`, `step_{fault,taps,profile}.cuh` | test only |
| `moe_heat.h` | experts by routing counts (`tools/mistral5/m5_heat.py`) |
| `main.cpp`, `build.sh` | `m5_run` |

| `kernels/` | |
|---|---|
| `format.cuh` | decoding, block FP8 of activations, tensor-core fragments, layouts |
| `step_jobs.cuh` | control block, jobs of a launch, dependencies in it, L2 prefetch |
| `step_gemv.cuh`, `step_gemv_tc.cuh` | GEMVs: scalar (bf16 rows, head screen); tensor cores |
| `step_gemv_col.cuh` | w2: only columns with a non-zero input |
| `step_gemv_rows.cuh` | several rows: `TcR`, `ExS`, `ColL`, `ColM`; many: `GdpW`, `BfW`, `ColW`, `UpW`; 9 to 16: `TcR2` |
| `step_rows.cuh` | row table, counter reset (`RowsIn`), list of experts (`UnionJ`) |
| `hc.cuh`, `exchange_ar.cuh` | streams: write, reads; tagged-word exchanges, all-reduce, step begin |
| `router.cuh`, `moe.cuh` | gather + top 10; latent all-reduce |
| `attention_gdp.cuh` | GDP delta rule, rows in order (`Delta16`, `DeltaR`, `DeltaRF`), accepted rows (`k_commit`) |
| `kv.cuh`, `attention_indexer.cuh`, `attention.cuh` | K/V and index rows; scores, top-2,048; attention over them |
| `attention_split.cuh`, `kv_place.cuh` | the same, split cache (`AttnC`); places (SP 2: uneven) |
| `attention_topk.cuh` | index scan on tensor cores (`M5_SCAN_TC`) |
| `prefill_gemm.cuh` | GEMM of all weight formats |
| `prefill_gemm8.cuh` | INT8 tensor cores (lossy): routed experts, GDP projections |
| `router_prefill.cuh`, `exchange_prefill.cuh` | top 10, packets, lists; row owner; latent sum |
| `attention_gdp_prefill.cuh` | delta rule, groups of 32 |
| `attention_{prefill,select,history}.cuh` | K/V; top rows; split |
| `head.cuh` | greedy head: 4-bit screen with a bound per row, exact logits of rows that pass |
| `head_sample.cuh` | sampled rows: noise on the bounds, proof of the winner |
| `drafter.cuh` | MTP passes; `..R`: many rows |

From common: memory (`_budget.h`, `_host.h`, `_vmm.h`: pool), `load_safetensors.*`, `drv_gate.h`, `img_table.h`, `kernels/img_rows.cuh`, `kernels/comm.cu`, `vram_reserve.h`, `steer.h`.

Not used: config, tier, sample.

## 2 and 4 cards

- `NG=2|4 bash build.sh` -> `build_mistral5_2/`, `_4/`. Shapes: `kernels.cuh`. Arms behind `M5_NG` name their card counts (`ng_pick`, no
  bare `#else`: `tests/mistral5_ng_arms_test.py`). 4 head groups (`NGRP`).
- 2: one peer (`poll1`), states in 7 pages of 5 layers. 4: peers polled together, 3 of 11. **4: run only as 4 ranks on 3 cards.**
- Cold experts (`load.cuh`, `--cold`): experts, gate rows, bias in `moe_heat.h` order (router ids are places in it); loaded last, a VMM range
  per tensor, its tail in host memory. 3, 4 cards: off.
- Not on 2 cards: `--kv copy`; `--profile`, `--fault` assume 3.

## Without P2P

- Chosen as on the 27B (`QE_P2P`, `QE_COMM`). Decode: receive buffers (`Card::rx`) in host memory, same kernels. No kernel may read a peer.
- Prefill, `M5_XZC`: 0 `staged`, copy engines; 1 by kernels; 2 (Windows, 3 cards) `early`: a store waits for its source alone.

## Weights

The vendor's formats but `--gdp`: `int8` (default, "fast": GDP projections in INT8 g128) or `bf16` ("original"). FP8 linears are
rounded at load.

## Build and run

- `bash src/models/mistral5/build.sh` (Windows: `CMakeLists.txt`): `build_mistral5/m5_run`, `libqmistral5.so`; `PROF=1`: `m5_run_prof`; `OUT=`, `CXX=`, `EXTRA=`, `NG=`, `ARCHS=`.
- `m5_run --ids FILE --gen N`; `--mtp 5`: drafts; `--help`.
- Server: `server/run.sh PORT --model DIR` (`QE_DEVICES` of 2 cards: `build_mistral5_2`); `M5_GDP=bf16`: original mode; `SWITCHES.md`.
- K/V cache: split by position; `--kv copy`: all on each; `--kv ram`: K/V rows in host RAM, index rows and a row cache (`KvC`, `Need`) on the cards; `--kv-split 4,1,4`: shares.
- Images (`--vision 1`): PyTorch encoder in the server (`features/vision_mistral.py`); an encode borrows free pool pages (`KvPool::lend`); ids >= kImgToken
  read the image table (`emb_row`).

## Rules of the code

- Blocks of a launch are dispatched in index order: a job waits only for jobs before it. `Select` and `ArS` wait for their own: `on_card`.
- A wait inside a launch does not invalidate L1: no job may read a buffer before it waits for it there, not even as a prefetch.
- Dependency counters accumulate: every captured graph adds the same number per step to a counter (`Nop`).
- Scratch shared by layers: a tag per layer.
- A graph holds addresses in page 0 of the pool; a sequence's pages come from tables.
- Tags in a row's buffers count the row's steps (`Ctl::cnt`), not the engine's: top of `exchange_ar.cuh`.
- A row's result does not depend on the rows of the step, bit for bit: change one- and multi-row kernels together.
- Prefill: chunks start anywhere, end at multiples of 32 (`piece_end`): same bits for any cuts
- Steering: every stream write goes through `Ar` / `ArR` (`StOf` swaps in the steered form) or `k_pf_own`: change both forms.
- A token depends on seed, position and logits alone.
- Rules of a part: top of its file. After a change there:

| File | Run |
|---|---|
| `prefill.cuh` | `tests/mistral5_events_test.py`, `--fault late`, `--check-cuts` |
| `step_rows.cuh` | `--check-rows 16` |
| `step_batch.cuh` (passes rely on `rows_alloc`) | `--churn 20`, `--batch`, `--check-batch`, with `--mtp 5` |
| `step_mtp.cuh` | `--check-mtp 160`, `--jobs`: same text |
| `sample_rule.h`, `head_sample.cuh` | `--check-sample 800` |
| `steer.cuh`, `k_pf_own` | `--check-steer`, `--batch --steer FILE --steer-mix` |
| `capi*`, `*_pool*` | `tests/mistral5_server_test.py`, `_multi_`, `_cache_`, `_params_` (`QE_THINK_TAIL=0`), `_vision_server_` |

- NaN and Inf do not survive the stores: the fp32 sums before them are tested (`bad_at`, `mark_bad`); `reset` clears.
- Worker jobs and rounds are driver-gate steps: no API call while holding `qe_drv_gate`.
- After a stopped card (`Impl::dead`) nothing may wait for the cards or free memory.
- Activation rounding is a step function: use `--check --iso`.
