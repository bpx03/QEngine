# Qwen3.8-27B engine (q27): agent notes

Qwen3.8-27B INT4 (dense, Gated DeltaNet + full-attention layers, MTP and DFlash2 drafts) on 1-3 x RTX 3090, tensor
parallel over the cards. Host C++ (g++) in this dir; device code in the `.cu` TUs below and in `src/common/kernels/`. Library
`libqengine.so` (C API for `server/`); no stand-alone runner.

## Layout

Two host TUs are umbrellas that include their `.inc` pieces in a fixed order.

| File(s) | Holds |
|---|---|
| `config.h`, `config.cpp` | `Config` read from the checkpoint's config.json (dims, layer kinds, RoPE / YaRN, KV split) |
| `engine.h` | `Engine`: slots, KV pool, host archive, scheduler state; the API used by `capi.cpp` |
| `engine.cpp` | Engine TU: includes `engine_setup`, `kv_plan`, `kv_park`, `kv_prefix`, `kv_host`, `memory_pressure`, `kv_archive`, `kv_disk`, `engine_control`, `prefill_start`, `step_launch`, `memory`, `step_calibrate`, `drafter_dfl` (`.inc`) |
| `engine_worker.h` | `Worker`: one card's weights, KV, buffers, graphs, exchanges |
| `engine_worker.cpp` | Worker TU: includes `kv_pool`, `exchange`, `load`, `kv_snap`, `sample`, `step_graph`, `step`, `step_rows`, `attention_lsa`, `prefill`, `head`, `drafter_mtp`, `steer_capture`, `prefill_chunk`, `drafter_spec` (`.inc`) |
| `engine_setup.inc` | Engine constructor / destructor: workers, load, pool, slots, DFlash2, archive |
| `kv_*.inc`, `kv_*.h` | slot plan and pool placement, park / pause, shared prefixes, host archive, disk tier, Worker pool / regions, snapshots; pure-host policies `kv_archive_order.h`, `kv_disk_eager.h` (ctest units) and `kv_snap_policy.h` |
| `memory.inc`, `memory_pressure.inc` | VRAM marks, pool shrink / regrow, lazy slots; host RAM budget and pressure |
| `prefill_start.inc`, `prefill.inc`, `prefill_chunk.inc` | slot choice and prompt start; prefill forward; chunks and context size |
| `step*.inc` | decode forward + all-reduces, batched rows, graphs, step launch / batch / spec, decode calibration |
| `drafter.cpp`, `drafter_*.inc` | DFlash2 block drafter (host), its engine setup; MTP drafts; lookup drafts and spec steps |
| `attention_lsa.inc`, `head.inc`, `sample.inc`, `steer_capture.inc`, `exchange.inc`, `load.inc` | LSA, LM head, sampling setters and masks, steering / capture, exchanges + CE loop, weight load |
| `format_w4.h` | W4 checkpoint layout check (unit-tested) |
| `capi.cpp` | C API for the server (`server/qe_capi.h`) |
| `SWITCHES.md` | generated: every env switch with its read site |

Device code (separate `.cu` TUs, listed in `KERNELS` in `CMakeLists.txt`):

| File(s) | Holds |
|---|---|
| `attention_lsa.cu`, `kernels/attention_lsa.cuh` | LSA kernels (select, prefill, decode) and their API |
| `attention_dn_ab.cu` | DeltaNet a / b gate projection of a prefill micro-batch |
| `drafter_dflash.cu`, `kernels/drafter_dflash.cuh` | DFlash2 block-drafter kernels and their API |
| `drafter_spec.cu` | MTP / lookup draft bookkeeping kernels (`SpecState` is in `src/common/kernels/spec.cuh`) |
| `arch/gemm_d8.cu`, `arch/gemm_d8.cuh` | W4A8 decode GEMM for 17-64 batched rows (dense-model only) |
| `arch/bench_spin.cu`, `arch/bench_inventor.cu` | co-scheduling and AR-latency microbench hooks called through the C API (not used by the engine) |

Shared kernels and host headers (GEMM, GEMV, all-reduce, env, log, safetensors, ...): `src/common/README.md`.

Not used: hc, moe, router, tier, main, state (the engine structs are in `engine.h` / `engine_worker.h`).

## Build

`cmake --build build --target qengine` -> `build/libqengine.so` (`KERNELS` + this dir's `.cpp` +
`src/common/load_safetensors.cpp` + `src/common/build_id.cpp`). Also built on Windows.

## Flags

- User settings: `docs/models/qwen3.8-27b.md` (`QE_PREFIX_GB` and the other 27B settings) and `docs/advanced.md`.
- The host archive's default (`QE_KV_ARCHIVE_GB` unset) comes from the shared host-RAM plan (`../../common/memory_budget.h` [arch-host],
  `engine_setup.inc`): a third of what the host has left, at least 32 GiB where that fits; the pool pins it after the load.
- No drafts: `--mtp-k 0` or a model folder without an MTP file. One row a conversation, alone (`spec_step`) and in batched steps
  (`run_spec_batch` with kd < 0: no MTP pass, no lookup histories). The drafters stay loaded; `QE_DRAFTER=mtp` leaves DFlash2 out.
- Every env switch with its read site and default: `SWITCHES.md` (grep it). `kind` `user`, `internal` (A/B, debug) or `test` (test hooks).

## Checks before a PR

- CPU units (ctest): `archive_order_unit`, `disk_eager_unit`, `w4_layout_unit`, `gemm_tune_key_unit`, `xchg_seq_unit`,
  `q27_drafts_off_unit` (the step code without drafts over fake cards).
  On one card: `d8_unit` (links the engine).
- Output and speed: through the server, before and after in one session (`CONTRIBUTING.md`). Set `QE_TUNE_FILE=<file>`
  to the same file for both builds: the GEMM tile choices in it decide near-tied tokens.

## Pitfalls

- One TU per umbrella: the order of the `.inc` pieces matters; they are not standalone headers.
- A prompt's end state is saved in front of its last token (`snap_end_cut`: long prompts, new images), since the next turn parts from it there. The last token then has a pass of
  its own, whose rounding can change a near-tied first token (`QE_END_CUT=0`: no such pass).
- Free card memory for a reserve or a pool: `qe_mem_info` (`src/common/vram_free.h`), not `cudaMemGetInfo`, which on Windows misses other programs.
- `KERNELS` compile into `qengine` AND into `qkernels` (linked by Flash-Next, Qwen4, GLM, `qe_w8q`): a change to a
  shared kernel touches those engines too.
- The GEMM tuning table is keyed by a hash of `src/common/kernels/gemm.cu` (with its `//@piece` files), `gemv.cuh` and
  `q8_layout.h`. An edit there makes every machine tune again, and near-tied greedy tokens can change.
- A new `.cu` file must be added to `KERNELS` (no glob).
