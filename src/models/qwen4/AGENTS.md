# Qwen4-35B-A3B (qwen4): agent notes

Thin model dir. The engine code is the Flash-Next family base `src/models/qfn/`, compiled with
`-DQE_Q35`. Read `src/models/qfn/AGENTS.md` for the code layout; this file holds only what differs. Runs on one 24 GB
card (or 8-16 GB in small-VRAM mode), 2 or 3 cards.

## Layout

| File | Holds |
|---|---|
| `config.h` | the Qwen4 dims (H 2048, 40 layers, 256 experts, top-8, ...), included by `qfn/engine.h` under `QE_Q35` |
| `SWITCHES.md` | generated pointer to the qfn switch list (same code) |

From common: head (`src/common/head.cuh`), sample (`src/common/sample.cuh`), image rows (`src/common/img_table.h`, `src/common/kernels/img_rows.cuh`).
Not used: state (the engine structs are in `engine.h`).
The other `QE_Q35` differences (HC low rank, PLE dims, prefill chunk 2048, 1M native context, DFlash2 on, fp16 slot
state, INT6 / NF4 expert groups, Windows CP partition off) stay as `#ifdef QE_Q35` at their use in the qfn code.

## Build

`cmake --build build --target flash_run_q35 qflash_q35`: the qfn sources with `QE_Q35=1`, compiled once into the
OBJECT library `qwen4_obj` that both targets link. Also built on Windows (`qflash_q35.dll`).

## Flags

Same switches as qfn (the archive's default too, `../qfn/AGENTS.md`): `docs/models/qwen4-35b-a3b.md`, `docs/advanced.md`; every switch: `../qfn/SWITCHES.md`. A default
can differ where the read sits in an `#ifdef QE_Q35` branch (e.g. `FLASH_STATE16` 1). Where the larger ones live:

| Switch | Default | What it does | Code |
|---|---|---|---|
| `FLASH_DFLASH` | 1 (can be 0 in small-VRAM mode) | DFlash2 block drafter; 0 = MTP drafts | `drafter_dfl.cuh` |
| `FLASH_EC_ADAPT` | on for one card, one worker, Linux | the expert cache switches to its small-card policy while the decode miss rate is >= 6 %, back below 2 %; outputs unchanged | `tier_cache.cuh` `ec_adapt_apply`, `tier_seed.h` `Adapt` |
| `FLASH_EC_REFILL` | 1 | placement at admission + expert-cache refill from unused KV room | `kv_place.h` |
| `FLASH_KV_AUTO_1CARD` | 0 | 1: one card with more than 24 GiB sizes its K/V pool from the VRAM left once every routed expert is resident (2 and more cards always do) | `load_alloc.cuh` `alloc_state`, `exchange_pp_plan.h` `pool_from_vram` |
| `FLASH_LK_DFL` | 1 | copied lookup drafts beside the DFlash2 drafter (needs `FLASH_LOOKUP=1`); `FLASH_LK_DFL_*` = match lengths and back-off | `drafter_lookup.h` (`dfl_hi`, `LkAdapt`), `step_spec.cuh` |
| `FLASH_IDX_LIVE` | 1 | block selection over the live length: same scores, thresholds and lists, faster from about 16K tokens on; lists on one card, scores on every card | `kernels/attention_indexer_live.cuh`, `step_layer.cuh` `idx_live_init` |
| `FLASH_MOE_GUG_NT` | 1 | batched MoE gate_up compiled for 2, 3 or 4 tiles of 8 rows; same bits | `kernels/moe.cuh` `k_moe_gu_g` |
| `FLASH_IDX_TC_DEC` | 0 | decode indexer scores on tensor cores; replies can change at near-ties | `kernels/attention_indexer.cuh` `k_idx_score_tcb` |
| `FLASH_IDX_SELSEG256` | 0 | segmented block selection for 8-row steps at the 262,144 context | `kernels/attention_indexer.cuh` `k_idx_select_seg` |

## Checks before a PR

- CPU units: the qfn list (`../qfn/AGENTS.md`).
- Output and speed on one card: `flash_run_q35`, before and after in one session (`CONTRIBUTING.md`):
  `FLASH_DETERMINISTIC=1 FLASH_LOOKUP=0 build/flash_run_q35 --model <dir> --dev 0 --ids @ids.txt --gen 600 --k 2 --ctx 32768`.

## Pitfalls

- A change in `src/models/qfn/` changes both models: check both.
- Qwen4-only kernels (`k_qsa_rowt` / `k_qsa_rowp`) assume 8 q heads per kv head; Flash-Next has 12.
