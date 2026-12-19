# gpt-oss engine (gpt-oss-120B MXFP4, 3 x 24 GB): agent notes

Tensor parallel over all 36 layers (KV heads and expert blocks split by card), MXFP4 experts, sliding / full attention
with sinks, harmony format in the server. Namespace `gptoss`. Tested on three 24 GB cards, all weights in VRAM; 2 or 4
cards are accepted untested (two 24 GB cards cannot hold the weights), one card is refused.

## Layout

One device translation unit, `engine.cu`: it includes the role pieces in a fixed order inside `namespace gptoss`.
Pieces are not standalone headers.

| File | Holds |
|---|---|
| `engine.h` | model constants (`NL`, `H`, `NE`, `VOCAB`, ...), `Config` (every A/B switch with its env name), the `Engine` API used by `main.cpp` / `capi.cpp` |
| `engine.cu` | the umbrella: error macros (`GCHECK`, `CU`, `CB`), `pin_try`, then the pieces below |
| `load_index.cuh`, `load.cuh`, `load_build.cuh` | shard index (`Tens`, `Files`) + card plan (`make_plan`); per-card load (`load_rank`, 12-bit repack, K/V row sizing, `alloc_ctx`); `Engine` construction (`build`), destructor, getters |
| `state.cuh` | rank threads (`Pool`, `Barrier`), `LayerW`, `Rank`, `RouteLay`, `Impl`, YaRN tables |
| `step_launch.cuh`, `step.cuh` | launch order of one decode step on a card (`launch_step`); entry points (`decode`, `decode_rows`, `step_rows`, `prefill`, `vram_table`) |
| `prefill.cuh`, `moe_prefill.cuh` | chunked prefill (lanes, collectives, `prefill_chunk`); host launch of the fused expert GEMM forms |
| `capi_hooks.cuh` | `Engine` methods the C API calls: sampling setters, penalties, slot bind, K/V row and ring copies |
| `drafter_dflash.cuh`, `drafter_policy.h` | DFlash block drafter host side (loader, passes, `Engine::draft_*`); block size per step from measured costs (host only, used by `main.cpp`) |
| `capi.cpp`, `capi_srv.cpp/.h`, `capi_cache.cpp` | C API of `libqgptoss.so` (server/qe_capi.h); slots, sampling and lookup drafts; host-RAM prompt store |
| `main.cpp` | `gptoss_run` CLI (dumps, A/B runs, `--lookup`, `--dflash`) |
| `kernels.cuh` + `kernels/` | device code by role, below |
| `SWITCHES.md` | generated list of every env switch |

`kernels/` (pieces of `kernels.cuh` unless noted):

| File | Holds |
|---|---|
| `format.cuh`, `format_d12.cuh` | MXFP4 decode helpers; lossless 12-bit dense layout (`GPTOSS_DENSE=12`) |
| `exchange_ar.cuh`, `exchange_ar_split.cuh` | residual norm + all-reduce kernels (`k_ar`, `k_ar_t`, `k_ar_host`); split all-reduce (`GPTOSS_AR=split`) |
| `step_gemv.cuh`, `step_rows.cuh` | dense decode GEMV; dense products with the step's rows as tensor-core columns |
| `attention.cuh` | decode attention (`k_attn`, `k_attn_win`, `k_attn_comb`) |
| `router_gemv.cuh`, `router.cuh`, `router_prefill.cuh` | router logits GEMV + warp top-4; top-4, router rows, slot order; prefill routing lists on the device |
| `moe.cuh`, `moe_rows.cuh`, `moe_union.cuh`, `moe_tc.cuh` | expert GEMVs: one row; multi-row with inputs in registers; expert union (`GPTOSS_ROW_UNION`); gate_up on tensor cores |
| `head.cuh` | certified two-stage lm_head (byte-plane screen, rescore) |
| `prefill.cuh`, `attention_prefill.cuh` | prefill row helpers; prefill attention (`k_attn_pf`, flash form on tensor cores) |
| `moe_prefill.cuh`, `moe_prefill_gemm.cuh` | fused MXFP4 expert GEMMs: forms 1-2, activation, sums; forms 3-4 (default), row gather |
| `kv_fp8.cuh` | 8-bit / 12-bit K/V store of the full layers (`GPTOSS_KV`) |
| `sample_head.cuh`, `drafter_dflash.cuh` | own headers, included by `engine.cu`: sampled decode head (Gumbel draw, top-64); DFlash drafter kernels |

From common: none (shared code used: `src/common/gpu_diag.h` in `capi.cpp`).

Not used: config, hc, tier, memory, steer (constants in `engine.h` / `kernels.cuh`; no hyper-connections; all experts in VRAM; K/V pool sizing in `load.cuh`; no steering).

## Build

`bash src/models/gptoss/build.sh` builds `build_gptoss/gptoss_run` and `build_gptoss/libqgptoss.so` at the repository
root (not in CMake). `OUT=<dir>` moves it (a relative `OUT` is taken from `src/models/gptoss/`), `CXX=` picks the host
compiler (default `g++-15`, else `g++`), `EXTRA=` adds defines. Flags that must not change: no `--use_fast_math`, no
`-march`, sm_86 only.

## Flags

- User settings: `docs/models/gpt-oss-120b.md` and `docs/advanced.md`.
- Every env switch: `SWITCHES.md` (grep it). `kind` `user`, `internal` (A/B, debug, probes) or `test` (test hooks).
- Engine A/B switches are `Config` fields in `engine.h`; `load_build.cuh` (`build`) reads their env overrides; the C API
  reads its own in `capi*.cpp`.

## Checks before a PR

- CPU: `tests/test_gptoss_cache_cpu.py` (about 2 GiB of free RAM), `tests/gptoss_capi_unit.cpp` (build line in its
  header), `tests/test_gptoss_server.py` (`QE_GPTOSS_MODEL=<dir>`; skipped without it).
- Output and speed on 3 cards, before and after in one session (`CONTRIBUTING.md`):
  `build_gptoss/gptoss_run --model <dir> --ids ids.txt --gen 256`. The `gen` line (token ids) must be equal; the `decode`
  and `prefill` lines give tok/s.

## Pitfalls

- The decode collectives use step tags in 32 bits (`GPTOSS_AR_CLEAR`, `GPTOSS_STEP0` for wrap tests).
- The two-stage lm_head rests on a rounding margin measured on RTX 3090 tensor cores: other cards run the full head.
