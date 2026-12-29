# Inkling engine (Inkling-2-Mini, 1 x 24 GB; TP over two cards optional): agent notes

Text-only engine at the official checkpoint precision: NVFP4 / MXFP8 experts read bit-exact, BF16 weights with FP32
math (default dense weights INT8 GPTQ), 24 layers with loop layers 6-17 run 3 passes (48 applications per token),
block attention residuals, message gates, DSpark drafter. Namespace `ink`. Cards of compute capability 8.6 only.

## Layout

One device translation unit, `engine.cu`: it includes the role pieces in a fixed order. `*.cuh` pieces sit inside `namespace ink`, `*.inc` pieces inside `struct
Engine::Impl` (its member functions and fields); pieces are not standalone headers.

| File | Holds |
|---|---|
| `engine.h` | model constants (`H`, `NE`, `NAPP`, `VR`, ...), `Opts`, the `Engine` API used by `main.cpp` / `capi*.cpp` |
| `engine.cu` | the umbrella: error macros (`ICHECK`, `CU`, `CB`), the `struct Engine::Impl` head, then the pieces |
| `load_tensors.cuh`, `format_g15_enc.cuh` | safetensors file (mmapped); G15 lossless 12-bit encoder (host) |
| `kv_form.h` | the forms of a K / V row (`INK_KV`): sizes, names, pack, unpack, rotation; plain C++ and device code |
| `state.cuh` | `Layer`, `AppState` (one layer application), `DLayer`, `TpCtx` |
| `exchange_tp.inc`, `exchange_plan.h`, `exchange_tp_engine.cuh` | TP-N collectives of a rank; partition planner (host only); the outer TP engine (ranks, recovery) |
| `kv_pool.inc`, `kv_slots.inc` | slot pool + lazy (VMM) ring / pool backing; slots and server hooks (bind, row / ring copies) |
| `sample_filter.inc`, `step_views.inc`, `drafter_policy.inc` | per-slot sampling / filtered rows; offset tables, views, steering rows; speculative policy tables |
| `load_upload.inc`, `load_tp.inc`, `load.inc`, `memory.inc` | weight uploads + load self-tests; a rank's part of a layer; `load()`; memory fit and state allocation |
| `prefill_impl.inc` | prefill path of `Impl` (kernels: `kernels/prefill.cuh`) |
| `drafter.inc` | DSpark drafter host side |
| `step_ops.inc`, `step_layer.inc`, `step_verify.inc`, `step.inc`, `step_rows.inc` | GEMM / launch helpers; one layer application (`layer_`); lookup, forward, graphs, verify; plain step; batched row / speculative steps |
| `step_api.cuh`, `capi_hooks.cuh` | `Engine` entry points; `Engine` methods of the server (pool, lazy slots, rings, spec stats; own `namespace ink` blocks) |
| `capi.cpp`, `capi.h`, `capi_cache.cpp` | C API of `libqinkling.so` (server/qe_capi.h); handle, slot pool; prompt cache across slots / host-RAM archive |
| `main.cpp` | `ink_run` CLI (spec / dump / bench modes) |
| `SWITCHES.md` | generated list of every env switch |

`kernels/` (device code; included by `engine.cu` in this order): `step_util.cuh` (barriers, block sums, embedding
norm), `exchange_push.cuh` (TP producer push), `hc_bres.cuh` (block attention residual + router fold), `hc_gate.cuh`
(message gates), `attention_prep.cuh` (norms, q post, K / V conv), `steer_write.cuh`, `attention.cuh` (decode
attention), `router.cuh`, `step_fold.cuh` (T = 1 folds), `step_gemv.cuh`, `format_g15.cuh` (G15 GEMV),
`head_argmax.cuh`, `moe_gu.cuh`, `moe_dn.cuh`, `moe_tcx.cuh` (hybrid tensor-core experts, opt-in), `moe_dn8.cuh`,
`head.cuh` (exact two-stage head), `step_rows.cuh` (verify rows), `drafter.cuh`, `format_g15_tc.cuh` (tensor-core G15
GEMV), `exchange_ar.cuh` (TP-N all-reduce), `sample_head.cuh` (filtered sampling), `attention_tb.cuh`,
`attention_tc3.cuh`, `attention_tb3.cuh` (decode attention forms); `prefill.cuh` is self-contained (only `engine.h` and
`kv_form.h`) and included first.

From common: none (shared code used: `src/common/{json,memory_vmm,kv_slots,kv_order,steer,gpu_diag}.h`).

Not used: config, tier (constants in `engine.h`; every expert stays on the card).

## Build

`OUT=build_srv bash src/models/inkling/build.sh` builds `build_srv/ink_run` and `build_srv/libqinkling.so`, where the
server looks (not in CMake). Without `OUT` it builds into `build_inkling/`; a relative `OUT` is taken from the caller's
directory; `LIB=0` builds only `ink_run`. Flags that must not change: no `--use_fast_math`, no `-march`, sm_86 only. The
script checks `k_q8tc` / `k_q8w` / `k_dec8` for register spills: a spill warning is a speed loss to fix.

## Flags

- User settings: `docs/models/inkling-2-mini.md` and `docs/advanced.md`.
- Every env switch: `SWITCHES.md` (grep it). `kind` `user`, `internal` (A/B, debug, probes) or `test` (test hooks).

## K/V cache forms

`INK_KV` (or the common `QE_KV_BITS` = 16, 8, 4), read once before the memory fit (`kv_form_init`, `kv_pool.inc`):

| value | row (K + V of one token and KV head) | what |
|---|---|---|
| `bf16` | 512 B | the values the model computes |
| `int8` (also `fp8`, `8`; default) | 260 B | int8 codes, one fp16 scale a row |
| `k4` (also `4`) | 144 B | 16 levels, an fp16 scale per 32 values, best of 4 clips |

- The default is one line, `KV_DEFAULT` in `kv_form.h`. The setup and the docs take theirs from `kv_format.d` in `tools/setup/capabilities.json`;
  `tests/test_capabilities.py` fails while the two differ. `INK_POOL=5.5G` (GiB of every card)
  counts with the form that runs and with the card that has the most K/V heads (`kv_start`, `tp_kv_heads`).
- The form covers the pool: the 8 full-attention applications. The sliding layers' rings stay BF16, the drafter's rows E4M3.
- Packed rows are rotated (Hadamard, `kv_form.h`): q in `k_qpost_rot` / `k_qkv1_f` / `k_qkv1R_f`, the output back at the end of
  the attention kernels.
- A new form: a struct in `kv_form.h` (sizes, `code`, `level`, `pair`), its line in `KV_FORMS`, its branch in `kv_dispatch`.
  Kernels, sizes, archive and tests follow from it. Never write a row's bytes as a number: `s.cb`, `s.scb`, `kf.row()`.
- On one card the pool is backed in chunks of 2 MB per KV head: 8,192 rows (`bf16`), 16,384 (`int8`), 32,768 (`k4`). A smaller
  pool takes the ordinary fit (steps of 1,024 rows, no lazy ring sets). The scales are allocated whole at the start.
- `k_attn_tb3_f` and `k_pattn<false, false, F>` are the only readers. A check or an old attention form (`INK_AB`,
  `INK_ATTN_CMP`, `INK_PATTN_CMP`, `INK_PFX=0`, `INK_PFATT=0`) keeps the rows BF16 and says so.

## Checks before a PR

- CPU: `tests/test_inkling_kv_form.py`, `tests/test_inkling_ctx.py`, `tests/test_inkling_pool_full.py`, `tests/test_inkling_toolcall.py`,
  `tests/test_inkling_cache_cpu.py` (about 2 GiB of free RAM).
- Output on one card: a greedy reply through the server, before and after (`CONTRIBUTING.md`).
- Speed on one card: `build_srv/ink_run bench --model <dir> --max-ctx 16384 --pf 8192,8192,8192 --ctx 0 --n 64`
  (prefill and decode tok/s).

## Pitfalls

- `logprobs`: `qe_logits_capture` goes behind `qe_start_begin`; such a slot steps one row without drafts and `qe_logits_read` has row 0 only.
  Penalties change `h.logits`, so the kept row is read before them.
- `*.inc` pieces are members of `Engine::Impl`: code moved out of the struct (or into it) changes meaning.
- `kernels/prefill.cuh` must stay self-contained: include nothing but `engine.h` and `kv_form.h`.
