# Mistral 5 Nano engine (95B-A7B, 1 to 4 cards)

Tensor parallel. 1 to 32 conversations. Namespace `m5`.

A block is a mixer (32 GDP: recurrent; 8 sparse MQA: an indexer picks 2,048 rows) and an
FFN (28 MoE with a shared expert, 4 dense, 8 none). Three residual streams; routed experts read those before the mixer.

## Layout

| File | Holds |
|---|---|
| `engine.h`, `engine.cu` | `Config`, `Engine` API; host code |
| `cards*`, `prefill_{run,cards}.cuh` | launches by number of cards |
| `state_split.h` | `shape_of(ng)`: shares, sizes |
| `state{,_pack}.cuh` | blocks, `Layer`, `Card`, `Engine::Impl`; VRAM |
| `step_vram.cuh`, `memory_{need.cuh,start.h,one.h}` | VRAM before a load (`--need`); start plans |
| `step_rank.cuh` | rank to card; `-DM5_TEST_MAP`: `M5_TEST_CARDS=0,1,2,0` |
| `load.cuh` | slices, repack; how w1, w2 lie: `load_experts` |
| `step_launch.cuh` | jobs of a launch, launch order |
| `step_{rows,call,pass}.cuh` | rows: `rows_block`; `Engine::step`, `commit`; passes |
| `step_plan.h` | row places, commit lists, draft choice; copied drafts between turns (`LkRest`) |
| `step_mtp{.cuh,_stat.cuh}` | MTP: passes, drafts, `round`, `feed`, `feed_multi` |
| `sample_rule.h`, `sample_pick.h`, `step_sample.cuh` | sampling rule, noise: same bits |
| `capi.cpp`, `capi_srv.*` | server library (`server/qe_capi.h`): API; slots, worker |
| `capi_cache.cpp`, `capi_archive.h` | start, prompt calls, growth, end; archive |
| `kv_pool.h`, `step_pool.cuh` | pages of K/V rows, states; host copies; `--kv ram`; images |
| `step_batch.cuh` | many conversations with drafts: passes, rows |
| `kv_form.h` | forms of a K/V row |
| `kv_split.h`, `step_split.cuh`; `kv_plan.h`, `step_uneven.cuh` | split K/V cache; `M5_KV_SPLIT` |
| `step_steer.cuh`, `kernels/steer.cuh` | steering vectors per sequence; its all-reduce |
| `load_basis.cuh` | draft head |
| `load_own*` | prefill: whole matrices |
| `exchange_*` | P2P or host |
| `step{,_graph,_cache}.cuh` | start, `cards_new`; graphs; row cache |
| `prefill.cuh` | lanes, collectives, history |
| `*_check.cuh`, `step_{fault,taps,profile}.cuh` | test only |
| `moe_heat.h`, `moe_cold.h`, `moe_lane*`, `moe_promote.*` | experts by routing; cold ones; on CPU; swaps |

| `kernels/` | |
|---|---|
| `format.cuh` | decoding, block FP8, fragments, layouts |
| `step_jobs.cuh` | control block, jobs of a launch, dependencies, L2 prefetch |
| `step_gemv{,_tc}.cuh` | GEMVs: scalar (bf16, head screen); tensor cores |
| `step_gemv_col.cuh` | w2: columns with a non-zero input |
| `step_gemv_rows.cuh` | rows: `TcR`, `ExS`, `ColL`, `ColM`; many: `GdpW`, `BfW`, `ColW`, `UpW`; 9 to 16: `TcR2` |
| `step_rows.cuh` | row table, counters (`RowsIn`), experts (`UnionJ`) |
| `step_gemv_{zero,walk}.cuh` | FFN, 5 to 8 rows (`M5_ROWZERO`); GDP, 4 to 8 (`M5_TURNS`) |
| `hc.cuh`, `exchange_ar.cuh` | streams: write, reads; tagged exchanges, all-reduce, step begin |
| `router.cuh`, `moe.cuh`, `moe_{keep,promote}.cuh` | gather + top 10; latent all-reduce; kept experts, swaps |
| `attention_gdp.cuh` | GDP delta rule, rows in order (`Delta16`, `DeltaR`, `DeltaRF`), accepted rows (`k_commit`) |
| `kv{,_codes}.cuh`, `attention{,_indexer}.cuh` | K/V and index rows; attention; scores, top-2,048 |
| `attention_split.cuh`, `kv_place.cuh` | the same, split cache (`AttnC`); places (SP 2: uneven) |
| `attention_topk.cuh` | index scan on tensor cores |
| `prefill_gemm.cuh` | GEMM, all formats |
| `prefill_{gemm8,units}.cuh` | INT8 (lossy): experts, GDP; unit lists |
| `router_prefill.cuh`, `exchange_prefill.cuh` | top 10, packets, lists; row owner; latent sum |
| `attention_gdp_prefill.cuh` | delta rule, groups of 32 |
| `attention_{prefill,select,history*}.cuh` | K/V; top rows; split |
| `head.cuh` | greedy head: 4-bit screen with a bound, exact logits |
| `head_sample.cuh` | noise on the bounds |
| `drafter.cuh` | passes |

From common: `memory_{budget,host,vmm}.h`, `load_safetensors.*`, `drv_gate.h`, `img_table.h`, `vram_reserve.h`, `steer.h`, `kernels/{img_rows.cuh,comm.cu}`.

Not used: config, tier.

## Number of cards

- One library; the start takes the number (`Config::cards`). Host: `sh` (`Shape`), arrays of `MAXCARDS`. Kernels: `NG`, `S` in `engine_cardsN.cu`, in `kernels_base.cuh` a template argument `C`; `cards_new` alone
  chooses. No `#if`, no `-D` (`tests/cards_at_start_test.py`), no table by number: `shape_of`, its properties (`places`, `swaps`).
- A new buffer goes into `step_buffers`, `mtp_buffers`, `batch_buffers` or `Prefill::buffers`: they also count on paper (`Card::dry`).
- 2: one peer (`poll1`), states in 7 pages of 5 layers. 4: peers polled together, 3 of 11.
- Cold experts (`load.cuh`, `--cold`; 3, 4 cards: off): in `moe_heat.h` order (router ids: places in it); a VMM range per tensor, tail: host RAM. Prompts: units between the others'; 2 cards: the likeliest copied ahead (`bring`).
- 2 cards: picked cold experts swap places with idle ones between steps (`M5_PROMOTE`): data by expert number goes into `PromoL`. Server: `--kv ram` (`rows_to_host`); no `--kv copy`.

## Without P2P

- Steps: as on the 27B; prompts: timed at the start (`QE_P2P`, `QE_COMM`). Decode: receive buffers (`Card::rx`) in host memory, same kernels. No kernel may read a peer.
- Prefill, `M5_XZC`: 0 `staged`; 1 by kernels; 2 (Windows, 3 cards) `early`.

## Weights

The vendor's formats but `--gdp`: `int8` (default, "fast": GDP projections in INT8 g128) or `bf16` ("original").

## Build

- `bash src/models/mistral5/build.sh` (Windows: CMake; 1 card: Linux): `build_mistral5/m5_run`, `libqmistral5.so`; `PROF=1`: `m5_run_prof`; `OUT=`, `CXX=`, `EXTRA=`, `ARCHS=`.
- `m5_run --help`
- Server: `server/run.sh PORT --model DIR`; `M5_GDP=bf16`: original; `--mtp-k 0` (`M5_MTP`): no drafts, no MTP layer; `SWITCHES.md`.
- K/V cache: split by position; `--kv copy`: all on each; `--kv ram`: K/V rows in host RAM, index rows and a row cache on the cards (1 card: `M5_KV_RAM_TOKENS` before the experts); `--kv-split 4,1,4`: shares.
- `M5_KV_BITS`, `--kv-bits`: 8, 16, 4: kernels' argument `F`; index rows: FP8. New form: `kv_form.h`, `kv_pick`.
- Images (`--vision 1`): PyTorch encoder (`features/vision_mistral*.py`) in pool pages (`KvPool::lend`); ids >= kImgToken:
  image table (`emb_row`).

## Rules of the code

- Blocks start in index order: a job waits only for earlier jobs. `Select` and `ArS` wait for their own: `on_card`.
- A wait inside a launch does not invalidate L1: no job reads a buffer before its wait, not even as a prefetch.
- Counters accumulate: every graph adds the same number per step to one (`Nop`). Scratch shared by layers: a tag per layer.
- `--kv ram`: who writes a host row takes it out of `KvC`.
- VRAM: `Card::mal`: this card; `seen`: a peer uses it. Free: `qe_mem_info`.
- A graph holds addresses in page 0 of the pool; pages come from tables.
- Tags in a row's buffers count the row's steps (`Ctl::cnt`), not the engine's: top of `exchange_ar.cuh`.
- A row's bits do not depend on the rows of the step: change one- and multi-row kernels together.
- Prompt chunks end at multiples of 32
- Steering: every stream write goes through `Ar` / `ArR` (`StOf` swaps in the steered form) or `k_pf_own`: change both forms.
- A token depends on seed, position, logits alone.
- Rules of a part: top of its file. After a change:

| File | Run |
|---|---|
| `prefill.cuh` | `tests/mistral5_events_test.py`, `--fault late`, `--check-cuts` |
| `step_rows.cuh` | `--check-rows 16` |
| `step_batch.cuh` (passes rely on `rows_alloc`) | `--churn 20`, `--batch`, `--check-batch`, with `--mtp 5` |
| `step_mtp.cuh` | `--check-mtp 160`, `--jobs`: same text |
| `sample_rule.h`, `head_sample.cuh` | `--check-sample 800` |
| `steer.cuh`, `k_pf_own` | `--check-steer`, `--batch --steer FILE --steer-mix` |
| `moe_lane*` | `tests/mistral5_cpu_lane_unit.cpp` |
| `kv*`, `attention*` | `tests/mistral5_kv_lanes_unit.cpp` (CPU) |
| `capi*`, `*_pool*` | `tests/mistral5_server_test.py`, `_multi_`, `_cache_`, `_params_` (`QE_THINK_TAIL=0`), `_vision_server_` |

- NaN, Inf do not survive the stores: the sums before are tested (`bad_at`).
- `Impl::dead`: wait for no card, free nothing. No API call while holding `qe_drv_gate`.
