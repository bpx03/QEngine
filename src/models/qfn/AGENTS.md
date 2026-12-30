# Flash-Next engine (qfn): agent notes

Qwen3.8-Flash-Next INT4 on 2 or more cards (tuned for 3 and 2 x RTX 3090; one card is not supported): EP experts,
TP GDN / QSA heads, hyper-connections. The same code builds Qwen4-35B-A3B (one card and up) with `-DQE_Q35` (thin
model dir `src/models/qwen4/`). Namespace `flash`.

## Layout

| File(s) | Holds |
|---|---|
| `config.h` | model dims (H, LAYERS, NE, TOPK, ...); Qwen4's are `../qwen4/config.h` (QE_Q35) |
| `engine.h` | Worker / Plan / Layer structs, constants, inline helpers |
| `engine.cu` | the main TU: includes the worker pieces below in order inside `namespace flash` (`kv_seq.cu`, `load_probe.cu` hold a few kernels too) |
| `load*.cuh`, `load_probe.*` | setup, plan, weight / expert loaders, allocation; per-card calibration |
| `memory*.cuh`, `memory_graph.h`, `memory_slabs.h` | VRAM pressure, PP lending, graph OOM policy, archive slabs |
| `tier_cache.cuh`, `tier_disk.cuh`, `tier_seed.h` | expert cache, disk tier, expert-cache prior seeds |
| `tier_disk_*.h`, `tier_disk.h` | disk tier host side (unit-tested on CPU): plan, group file, RAM tier, gate, hints, staging, cold groups, n-gram rows |
| `step*.cuh`, `step_rows.cuh` | layer forward, decode / spec steps, batched slots (`step_rows` outside the namespace) |
| `prefill_*.cuh`, `prefill_ngram.h`, `prefill_pick.h` | batched / CP / multi-prompt prefill; next batch's n-gram rows built ahead; who shares a batch |
| `kv_seq.cu`, `kv_*.h`, `kv_stream_host.cuh` | sequence state (slots, archive), eviction, KV on disk, KV streaming, admission placement and refill rules (`kv_place.h`) |
| `drafter_dfl.cuh` | DFlash2 block drafter (Qwen4 default); lookup-draft policy and ring: `src/common/drafter_lookup.h` |
| `exchange_pp.*`, `exchange_pp_plan.h` | pipeline-parallel driver and its pure-host planner |
| `drafter_mtp_k.h` | the draft-count law (`flash::mtp_k_eff`: the request's k under the `FLASH_MTP_K` cap), host-only for `tests/mtp_k_unit.cpp` |
| `format.cuh`, `format_ngram.h` | expert-format branches (`nf4_layer_format`; group sizes and the NF4 / kf kernel levels checked against `src/common/qtypes.h` at compile time); n-gram (PLE) table formats |
| `steer*.h/.cuh` | activation steering |
| `capi.cpp` + `capi_*.inc`, `capi_guard.h` | C API for the server (one TU); NaN-guard abort rule |
| `main.cpp` | stand-alone runner `flash_run` |
| `kernels.cuh` + `kernels/*.cuh` | device kernels by role, below |
| `SWITCHES.md` | generated: every env switch |

`kernels/` (pieces of `kernels.cuh` unless noted):

| File | Holds |
|---|---|
| `hc_proj.cuh` | packed single-row Qwen4 SM86 INT8 projections from joined HC |
| `attention_dn.cuh` | Gated DeltaNet: conv, recurrence, out |
| `attention_dn_single.cuh` | SM86 Qwen4 single-row DeltaNet projections, preparation and recurrence (included by `step_rows.cuh`) |
| `attention_indexer.cuh`, `_live.cuh` | QSA block selection (score / select) |
| `attention_index_sm86.cuh` | Qwen4 single-row SM86 BF16 projection shared by the indexer and DeltaNet A/B |
| `attention_qsa.cuh` | QSA KV reads, q / k prep, first attention form |
| `attention_qsa_dec.cuh` | QSA decode / verify form; transposed prefill forms (Qwen4) |
| `attention_qsa_cohort.cuh` | Qwen4 SM86 opt-in single-row decode tiles and split merge |
| `attention_qsa_prefill.cuh` | QSA prefill forms, split merge (block-selection form: `prefill_quant.cuh`) |
| `attention_rope.cuh` | RoPE, M-RoPE, YaRN, image rows |
| `drafter_lookup.cuh` | lookup drafts in the step graph; `k_nonfinite` (lm_head input guard) |
| `drafter_verify.cuh` | speculative verify: acceptance, confidence, n-gram rows |
| `exchange.cuh`, `exchange_h16.cuh` | P2P exchanges (row all-gather, QSA partials, staged sends); fp16 records |
| `hc.cuh`, `hc_prefill.cuh` | hyper-connections, decode (+ embed, MTP input, steering) / prefill forms |
| `kv_stream.cuh` | KV streaming residency (`FLASH_KV_STREAM`) |
| `moe.cuh` | MoE expert GEMV (decode) |
| `moe_prefill.cuh` | MoE prefill: jobs, fp16 expert GEMMs (`k_moe_gu_pf2`, `k_moe_dn_pf`), slot sums |
| `moe_prefill_quant.cuh` | MoE prefill W4A8 GEMMs: `k_moe_gu_q`, `k_act_to_q`, `k_moe_dn_q`, `k_moe_dn_q2` (included by `prefill_quant.cuh`) |
| `prefill_gemm.cuh` | many-row GEMV / GEMM of prefill chunks (+ `k_qsa_comb`) |
| `prefill_quant.cuh` | own header: INT8 activation quant + dequant helpers, AGQ pack, W8A8 row GEMMs (`k_rows_qt` / `_qm`), DeltaNet out + R8 quant (`k_dn_out_r8*`), QSA prefill attention with block selection (`k_qsa_pfsel`, `k_qpf_*`) |
| `router.cuh` | router, top-k, job lists |

From common: head (`src/common/head.cuh`), sample (`src/common/sample.cuh`), image rows (`src/common/img_table.h`, `src/common/kernels/img_rows.cuh`).
Not used: state (the engine structs are in `engine.h`). Shared host headers: `src/common/README.md`.

## Build

`cmake --build build --target flash_run qflash` (Qwen4: `flash_run_q35 qflash_q35`). The engine TUs compile once per
variant into an OBJECT library (`qfn_obj`; Qwen4 `qwen4_obj`) that the runner and the C API library both link: same
device code by construction. Also built on Windows.

## Flags

- User settings: `docs/models/qwen3.8-flash-next.md` and `docs/advanced.md`.
- Every env switch with its read site and default: `SWITCHES.md` (grep it). `kind` `user`,
  `internal` (A/B, debug, probes) or `test` (test hooks).
- A default can differ between Flash-Next and Qwen4: look for `#ifdef QE_Q35` at the read site.
- The host archive's default (`FLASH_KV_ARCHIVE_GB` unset) comes from the shared host-RAM plan (`../../common/memory_budget.h`
  [arch-host], `capi_load.inc`): a third of what the host has left after the experts and the n-gram table, at least 48 GB where that fits.
- `FLASH_LK_DFL*` switches act only with the DFlash2 drafter (Qwen4; `../qwen4/AGENTS.md`).

## Checks before a PR

- CPU units (ctest): `qfn_pp_plan_unit`, `kv_evict_unit`, `kv_disk_unit`, `kv_place_unit`, `prefill_pick_unit`, `guard_rule_unit`,
  `graph_oom_unit`, `ec_seed_unit`, `lk_budget_unit`, `ring_fuzz_unit`, `disk_tier_plan_unit`, `disk_tier_ram_unit`,
  `ngram_rowcache_unit`, `smem_limit_unit`, `mtp_k_unit`, `vmm_own_unit`.
- Output and speed on 2 or 3 cards: `flash_run`, before and after in one session (`CONTRIBUTING.md`):
  `FLASH_DETERMINISTIC=1 FLASH_LOOKUP=0 build/flash_run --model <dir> --dev 0,1 --ids @ids.txt --gen 384 --k 3`.
- Image positions (GPU): `QE_LIB=build/libqflash_q35.so DEVICES=0,1 python3 tests/test_mm_tables.py <dir> d3` (Qwen4, 2 cards).
- A change here also changes Qwen4: build both and check the ones your cards can run.

## Pitfalls

- One TU: pieces are `.cuh` included by `engine.cu` in a fixed order; they are not standalone headers.
- Free card memory for a reserve or a pool: `qe_mem_info` (`src/common/vram_free.h`), not `cudaMemGetInfo`, which on Windows misses other programs.
- `QE_FLASH_DEV_TU`: the device group size (`c_grp_bytes`) is set only in `engine.cu` (`kernels.cuh` defines the macro for microbenchmarks); other engine TUs must not launch those kernels.
- Memory another card reads or writes (K/V, state, exchange buffers) comes from `dalloc`; weights, expert slots and rings from
  `dalloc_local`, which may map it for this card alone (freed with `dfree_buf`, never `cudaFree`). A stage that reads another
  card's `L.groups` asks for access first (`grant_group_peer`).
- `#include "kernels/x.cuh"` resolves from this dir first; never name a piece like a file in `src/common/kernels/`.
- Token bans (`qe_ban_tokens`) and `logit_bias` (`qe_logit_bias`) hook into every target head (`step.cuh` `ban_apply`,
  `bias_apply`; on the two-stage head also `bias_trim`, `bias_cand`; `bias_floor` before the sampler). Their kernels
  are in the heads only after the first use in the process (graphs dropped once). A new target head needs all of
  them. A banned token is -1e4, not -inf: grammar masks win.
- `FLASH_PAR=pp`: a prompt's micro-batches are cut when it is queued, but the K/V rows in use can rise before they run. A
  stage asks `Worker::pf_fits` before each one and runs it in pieces that always fit (`flash_pp::batch_pieces`).
- `flash_run` never loads the C API (`capi.cpp`, `capi_*.inc`): test there through the server. A single step sets `rb_pos` and `remain`.
- Two workers can share a card (Qwen4 on 2 cards: TP rank + context-parallel prefill worker). `__device__` variables and
  kernel attributes are one per card and process: pass a worker's pointers as kernel arguments (`MmPos`), and set a
  shared-memory limit that depends on the worker with `smem_raise` (`src/common/smem_limit.h`), never directly.
