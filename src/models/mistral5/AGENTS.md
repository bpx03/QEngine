# Mistral 5 Nano engine (95B-A7B, 3 x 24 GB; 2 cards: own build)

Tensor parallel on three cards (two: "2 cards"). Chunked prefill, decode of 1 to 32 conversations, greedy
or sampled, drafts from the checkpoint's MTP layer, image input. Namespace `m5`.

A block is a mixer (32 GDP: recurrent, 24 heads, three Householder writes per token; 8 sparse MQA: an indexer picks 2,048 rows) and an
FFN (28 MoE with a shared expert, 4 dense, 8 none). Three residual streams; routed experts read those before the mixer.

## Layout

| File | Holds |
|---|---|
| `engine.h` | model constants, `Config`, the `Engine` API used by `main.cpp` |
| `state.cuh` | block pattern, split over the cards, `Layer`, `Card`, `Engine::Impl` |
| `load.cuh` | safetensors, slices, repack; only `load_experts` knows how w1 / w2 are stored |
| `promote.cuh` | online dynamic hot-expert promotion (`M5_PROMOTE`): GPU routing counters + symmetrical VRAM/host expert+router swaps |
| `step_launch.cuh` | jobs of a launch, launch order |
| `step_rows.cuh` | steps of several rows: `rows_block`, `Engine::step`, `commit` |
| `step_plan.h` | no CUDA: row places, commit lists, times for the choice of drafts |
| `step_mtp.cuh` | MTP drafter: passes, number of drafts, `round`, `feed`, `feed_multi` |
| `sample_rule.h`, `step_sample.cuh` | sampling rule and noise, same bits on cards and host |
| `capi.cpp`, `capi_srv.*` | server library (`server/qe_capi.h`): API, `qe_vram_lend`; slots, the worker |
| `capi_cache.cpp`, `capi_archive.h` | start, prompt calls, growth, end of a request; archive |
| `kv_pool.h`, `step_pool.cuh` | pages of K/V rows, states; VMM range, tables, host copies; `--kv ram`; images |
| `step_batch.cuh` | many conversations with drafts: passes, rows |
| `kv_split.h`, `step_split.cuh` | split K/V cache: places, buffers, jobs |
| `load_basis.cuh` | directions of the draft head |
| `exchange_comm.*` | P2P or host memory (`comm.cu`) |
| `step.cuh` | construction, reset, graphs, decode loop |
| `prefill.cuh` | chunked prefill: lanes, steps of a block, collectives, K/V windows |
| `*_check.cuh`, `step_{fault,taps,profile}.cuh` | test only: `--check*`, `--fault`, `--taps`, stages |
| `moe_heat.h` | experts by routing counts (`tools/mistral5/m5_heat.py`) |
| `main.cpp`, `build.sh` | `m5_run` CLI |

| `kernels/` | |
|---|---|
| `format.cuh` | MXFP4 / FP8 / INT8 / bf16 decoding, block FP8 of activations, tensor-core fragments, layouts |
| `step_jobs.cuh` | control block, jobs of a launch, dependencies in it, L2 prefetch |
| `step_gemv.cuh`, `step_gemv_tc.cuh` | scalar GEMVs (bf16 rows, head screen); tensor-core GEMVs (all others) |
| `step_gemv_col.cuh` | w2 by column: only columns with a non-zero input |
| `step_gemv_rows.cuh` | several rows: `TcR`, `ExS`, `ColL`, `ColM`; many rows: walks over the weights (`GdpW`, `BfW`, `ColW`, `UpW`) |
| `step_rows.cuh` | row table and counter reset (`RowsIn`), list of the distinct experts (`UnionJ`) |
| `hc.cuh`, `exchange_ar.cuh` | streams: write, reads; tagged-word exchanges, all-reduce with write and reads in its tail, step begin |
| `router.cuh`, `moe.cuh` | gather + top 10; latent all-reduce |
| `attention_gdp.cuh` | GDP delta rule; several rows in order (`DeltaR`), accepted rows into the state (`k_commit`) |
| `kv.cuh`, `attention_indexer.cuh`, `attention.cuh` | K/V and index rows; scores, top-2,048; attention over them |
| `attention_split.cuh` | the same, split cache |
| `prefill_gemm.cuh` | GEMM of all weight formats |
| `prefill_gemm8.cuh` | INT8 tensor cores, activations in 8 bits (lossy): routed experts, GDP projections |
| `router_prefill.cuh`, `exchange_prefill.cuh` | top 10, expert row lists; row owner; latent sum |
| `attention_gdp_prefill.cuh` | delta rule over 32-token chunks |
| `attention_prefill.cuh` | K/V rows, scores, top rows as bit masks, attention |
| `head.cuh` | certified greedy head: 4-bit screen with a bound per row (`Screen`), exact logits of rows that pass |
| `head_sample.cuh` | head of sampled rows: noise on the bounds, proof that the winner is in the kept set |
| `drafter.cuh` | MTP passes: inputs, cheap draft head, draft, probability; `..R`: many rows |
| `load_pack.cuh` | loader kernels |

From common: memory (`_budget.h`, `_host.h`, `_vmm.h`: pool), `load_safetensors.*`, `drv_gate.h`, `img_table.h`, `kernels/img_rows.cuh`, `kernels/comm.cu`, `vram_reserve.h`.

Not used: config, tier, sample, steer.

## 2 cards

- `NG=2 bash build.sh` -> `build_mistral5_2/`. Shapes: `state.cuh`, `kernels.cuh`; `#if M5_NG == 3` keeps the 3-card code (same SASS). One peer
  (`poll1`), 4 head groups (`NGRP`), a state in 7 pages of 5 layers.
- Cold experts (`load.cuh`, `--cold`): experts, gate rows, bias in `moe_heat.h` order (router ids are places in it); loaded last, a VMM range
  per tensor, its tail in host memory. 3 cards: off.
- Online hot-expert promotion (`promote.cuh`, `M5_PROMOTE=1`): counts live expert hits on card 0 in `Gather` and `k_pf_plan`, then periodically
  swaps hot host-RAM experts with cool VRAM experts symmetrically across `ew1`, `ew2`, `lo1`, `lo2`, `rd`, `bias`, and `perm_ids` (graph-safe, zero decode overhead; disabled under `weight_watch`).
- Not on 2 cards: `--kv copy`; `--profile`, `--fault` assume 3.

## Without P2P

- Chosen as on the 27B (`QE_P2P`, `QE_COMM`). Decode: receive buffers (`Card::rx`) in host memory, same kernels. No kernel may read a peer.
- Prefill, `M5_XZC`: 0 `staged`, copy engines; 1 by kernels; 2 (Windows, 3 cards) `early`: a store waits for its source alone.

## Weights

The vendor's formats but `--gdp`: `int8` (default, "fast": GDP projections in INT8 g128) or `bf16` ("original"). FP8 linears are
rounded at load (the checkpoint holds unrounded bf16). The embedding is in host memory.

## Build and run

- `bash src/models/mistral5/build.sh` (Windows: `CMakeLists.txt`): `build_mistral5/m5_run`, `libqmistral5.so`; `PROF=1`: `m5_run_prof`; `OUT=`, `CXX=`, `EXTRA=`, `NG=`, `ARCHS=`. IEEE math.
- `m5_run --ids FILE --gen N`; `--mtp 5`: drafts; `--jobs FILE`: many prompts, plain and with drafts; `--help`.
- Server: `server/run.sh PORT --model DIR` (`QE_DEVICES` of 2 cards: `build_mistral5_2`); `M5_GDP=bf16`: original mode; `SWITCHES.md`.
- K/V cache: split by position; `--kv copy`: all on each; `--kv ram`: K/V rows in host RAM, index rows and a row cache (`KvC`, `Need`) on the cards.
- Lossy prefill forms, on with `--gdp int8`: `--pf-exp`, `--pf-gdp`, `--pf-link 16`.
- Images (`--vision 1`): PyTorch encoder in the server (`features/vision_mistral.py`); an encode borrows free pool pages (`KvPool::lend`); ids >= kImgToken
  read the image table (`emb_row`).

## Rules of the code

- Blocks of a launch are dispatched in index order: a job waits only for jobs before it. `Select` waits for its own: `on_card`.
- A wait inside a launch does not invalidate L1: no job may read a buffer before it waits for it there, not even as a prefetch.
- Dependency counters accumulate: every captured graph adds the same number per step to a counter (`Nop`).
- A launch gets its largest job's registers: top of `step_launch.cuh`.
- Scratch shared by layers: a tag per layer.
- A graph holds addresses inside page 0 of the pool, never a sequence's pages: those come from tables.
- Tags in a row's buffers count the row's steps (`Ctl::cnt`), not the engine's: top of `exchange_ar.cuh`.
- A row's result does not depend on the number of rows in the step, bit for bit: multi-row kernels keep the one-row kernels' sums; change both.
- Prefill: a result does not depend on the split of the prompt while chunks start at multiples of 32. Small windows: `EXTRA=-DM5_KWIN=36864`.
- A token depends on seed, position and logits alone, not on drafts, places or path.
- Rules of a part: top of its file. After a change there:

| File | Run |
|---|---|
| `prefill.cuh` | `tests/mistral5_events_test.py`, `--fault late` |
| `step_rows.cuh` | `--check-rows 16` |
| `step_batch.cuh` (passes rely on `rows_alloc`) | `--churn 20`, `--batch`, `--check-batch`, with `--mtp 5` |
| `step_mtp.cuh` | `--check-mtp 160`, `--jobs`: same text |
| `sample_rule.h`, `head_sample.cuh` | `--check-sample 800` |
| `capi*`, `*_pool*` | `tests/mistral5_server_test.py`, `_multi_`, `_cache_`, `_params_` (`QE_THINK_TAIL=0`), `_vision_server_` |

- NaN and Inf do not survive the stores: the fp32 sums before them are tested (`bad_at`, `mark_bad`); `reset` clears.
- Worker jobs and rounds are driver-gate steps: no API call while holding `qe_drv_gate`.
- After a stopped card (`Impl::dead`) nothing may wait for the cards or free memory (prefill gives up after 10 s, decode after 4 s).
- Activation rounding is a step function: use `--check --iso`.
