# Hy4 engine (Tencent HY-V4-Flash W8A16 + Engram + DFly2, N-GPU TP): agent notes

N-GPU tensor-parallel (1..12 GPUs, P2P and no-P2P host-RAM collectives) W8A16 MoE engine for Hy4-flash
(`Hy4-Flash-W8A16-EngramINT8` and `Hy4-Flash-FullW8A16-EngramINT8`). Hot experts live in a synchronized unified
Q8 VRAM pool (`c.dpool`), cold experts run on a portable AVX2 INT16 CPU lane (with automatic GPU fallback on
pre-AVX2 CPUs and auto-off on `all_vram` or `TP >= 8` at `>= 75%` VRAM), with 3:1 SWA/DSA MLA attention,
query-sharded FlashCompressedIndexer with lazy CUDA VMM `x_ik`, 4-layer Engram conditional memory (disk mmap or
parallel RAM preload), and a TP-sharded 5-layer DFly2 speculative drafter. Namespace `hy4`.

## Layout

One device translation unit, `engine.cu`, includes the role-named `.cuh` pieces in a fixed order inside
`namespace hy4`. Kernel pieces live under `kernels/` plus `arch/engram.cuh`, included by `kernels.cuh`.

| File | Holds |
|---|---|
| `engine.h` | model constants (`D`, `NL`, `NE`, `ELAT`, `KVW`, `EG_*`, `DFLY_*`), `Options`, `StepTimes`, C++ engine API |
| `engine_plan.h/.cpp` | N-GPU TP sharding plan (attention heads, MoE 128-wide groups, dense MLP, vocab, indexer ownership) |
| `memory_vmm.cuh` | VRAM accounting (`MT_*`), zero-`-lcuda` CUDA VMM driver helper (`Hy4VRange`, `vr_grow`, `vr_try_grow`), NUMA interleave, `RLIMIT_MEMLOCK` check |
| `step_launch.cuh` | small utility kernels (`k_fill_f32`, `k_set_i32`, `k_evict_range`), cuBLAS/RoPE/RMS wrappers |
| `state.cuh` | `RankLayer`, `RankState`, `DynLayer`, `Q8DecScratch`, `EgShared`, `EgAsync`, `Engine` |
| `step_engram.cuh` | Engram n-gram hashing and host gathering (`load_hash`, `eg_hash`, `gather_engram_block`) |
| `load_util.cuh` | `lin32`, `absorb_kv_b_slice`, routing prior I/O, `WsBump` + `bind_ws_slab` (Option 1 decode/prefill slabs), 3-tier `plan_dpool_layout` (`[0..static)` / `[static..base)` / `[base..max)`), `setup_hybrid_pool_and_ws` (fine `2 MiB` VMM tail) |
| `load.cuh` | `create()` (non-expert load, lazy VMM `x_ik` + `kvw`, DFly2 load, parallel N-GPU expert load, parallel `--engram-ram 1` preload, CPU lane init), `drop_dec_graphs()`, `destroy()` |
| `attention.cuh` | `run_dec_graph`, `hc_mixes_rank`, `engram_rank`, `hy4_indexer_rank`, `attention_rank` (`HY4_KV_BIG_STAGE`), `dense_mlp_rank` |
| `tier_slots.cuh` | `dyn_apply_all`, `verify_pool_integrity` (`HY4_CHECK_POOL=1`), `evict_slot_range`, `pf_ws_borrow`/`pf_ws_release`, `ensure_x_ik_capacity`/`shrink_x_ik_to_base` (VMM `x_ik` + VRAM `kvw`), `engine_vram_lend`/`engine_vram_lent`/`engine_needs_vmm_grow` (on-demand CUDA vision), `pfs_copy_*`, `dyn_update_decode` |
| `moe_prefill.cuh` | `moe_prefill_rank` (grouped TC + big-expert GEMM + zero-PCIe `pfs_ring` warm seeding with pre-lookahead `seeded_e` capture) |
| `moe_decode.cuh` | overlapped 3-graph CPU+GPU MoE decode (`moe_decode_stage_{a,b,c}`, `moe_decode_cpu_rank0`, `HY4_CPU_VERIFY`, `moe_decode_rank`) |
| `step_layer.cuh` | `layer_fwd_rank` (3-graph decode & prefill), `head_eval`, `run_forward_block` |
| `drafter.cuh` | TP-sharded 5-layer DFly2 drafter (`dfly_save_target_h`, `dfly_draft_tp`) |
| `kv_snap.cuh` | periodic checkpoints (`HY4_CP_STEP`), `pf_warm_cache_tp`, prompt-end snapshots (`capture_snap_tp`) |
| `prefill.cuh` | `set_mm`, `prefill()` (chunking with `PrefillWsGuard` and `m <= MAXR` graph-safe release) |
| `step.cuh` | `decode_impl`, `decode`, `lookup_find`, `decode_spec_tp`, `forward_rows`, `reset`, `set_sampling`, `tier_reset` |
| `kv_seq.cuh` | sequence save/load (`seq_save`/`seq_load`), `snap_*`, `trim`, runtime setters |
| `exchange_comm.cuh/.cu` | P2P & no-P2P host-RAM TP collectives (`allreduce_f32`, `allgather_i32_slices`, barriers) |
| `tier_lane.h/.cpp` | portable topology-aware 15-bit AVX2 INT16 CPU cold-expert lane (SMT dedup, CCD/L3 striping, Intel P+E separation) |
| `format_q8.h/.cu` | safetensors W8A16 expert slice loader, Q8 repack, and `gemm_w4` dispatch |
| `kv_disk.h` | v2 32K partial-prefix NVMe disk KV cache (backwards-compatible with v1) |
| `sample.h/.cu` | sampling over `src/common/kernels/sample.cu` |
| `stubs.cpp` | standalone `qe_fatal_check` / `qe_wd_register` stubs for shared `gemv.cu` |
| `capi.cpp`, `main.cpp` | thread-safe C API of `libqhy4.so` (`mu` + `cv_lend`, `hy4_vram_lend`, used by `server/hy4_engine.py`); `hy4_run` CLI |
| `kernels.cuh` + `kernels/` | device kernels split by role (`format`, `hc`, `attention`, `attention_prefill`, `attention_indexer*`, `router`, `moe*`, `drafter*`, `exchange`) |

`arch/` (Hy4 only): `arch/engram.cuh` (INT8/BF16 Engram row gather, RMSNorm, and HyperCloud gating kernels).

## Build

CMake targets `hy4_run` and `qhy4` (`libqhy4.so`), defined in `CMakeLists.txt` here (Linux only, not in `all`).

- `bash src/models/hy4/build.sh`: configures and builds `build_hy4/`, where the server looks.
- Overrides: `CU=<cuda-root>` (uses `$CU/bin/nvcc`), `CXX=<g++>=13>`, `OUT=<dir>`, `CUDA_ARCH="80;86;89;90"` (alias `ARCHS`, multi-arch SASS + PTX; default: host GPUs via `nvidia-smi` + `86`), `CPU_TUNE=generic` (`-mtune` only, never `-march=native`).

## Key Env Switches

- `HY4_KV=ram|vram`, `HY4_KV_RAM_TOKENS=4M`, `HY4_KV_BIG_STAGE=1|0`
- `HY4_KV_VMM=1|0`, `HY4_KV_BASE_CTX=8192` (lazy CUDA VMM for VRAM-resident DSA KV when `--kv-ram vram`; default `1`)
- `HY4_EXPERT_PRIOR=<path>`, `HY4_CPU_LANE=auto|0|1`, `HY4_CPU_THREADS=<N>`, `HY4_OS_CPUS`/`HY4_OS_CORES`, `HY4_CPU_PCT_R1`, `HY4_CPU_PCT_BATCH`
- `HY4_CPU_ISA=auto|avx2|scalar` (diagnostic ISA override; `scalar` exercises non-AVX2 fallback)
- `HY4_BORROW=1|0` (Option 1: borrow prefill workspace slab from `c.dpool` tail slots; default `1`)
- `HY4_XIK_VMM=1|0`, `HY4_XIK_BASE_CTX=32768` (Option 2: lazy CUDA VMM for DSA `x_ik` paired with shrinkable `c.dpool` tail; default `1`)
- `HY4_BLAS_WS_MB=8` (cuBLAS workspace per GPU; default `8 MiB`)
- `HY4_GRAPH=1|0`, `HY4_AR_EARLY=1|0`, `HY4_CHECK_POOL=1` (full slot/byte integrity audit), `HY4_CPU_VERIFY=1`

## Checks before a PR

- Engine build: `bash src/models/hy4/build.sh` (plus multi-arch check `CUDA_ARCH="80;86;89;90"`)
- CPU topology + ISA portability (`ctest`, no GPU):
  `cmake --build build_hy4 --target hy4_topo_unit hy4_isa_audit kv_disk_unit && ctest --test-dir build_hy4 -R '^(hy4_topo_unit|hy4_isa_audit|kv_disk_unit)$' --output-on-failure`
  and `HY4_CPU_ISA=scalar build_hy4/hy4_topo_unit` (`0` unauthorized AVX/VEX/EVEX insns outside `*_avx2` / `*_avx512`)
- Frozen-tier GPU parity:
  `build_hy4/hy4_run --ckpt <model> --ctx 1M --kv-ram ram --kv-ram-tokens 4M --dyn-window -1 --no-cpu-lane --jobs <jobs>`
  (`tfgr` and `snapchk` must be bit-identical: `0` diffs, `max |dlogit| 0`)
- Dynamic-tier & VMM integrity: `HY4_CHECK_POOL=1` across `256 -> 4.1K -> 40K (VMM grow) -> reset (shrink) -> 256`, `--kv-ram vram` VMM grow/shrink (`8K -> 16K -> reset`), and on-demand CUDA vision `hy4_vram_lend` borrow/release must report `struct_errs=0 dslot_mis=0 byte_mis=0`, `lent rem 0 MiB`, and `max_KL=0.00000000`.
- Server tests: `tests/test_hy4_format.py`, `tests/test_async_prompt.py` (CPU, no GPU).

## Pitfalls

- `c.dec_ws_slab` pointers are captured by decode CUDA Graphs (`n <= MAXR`), so `pf_ws_release(E)` must run before any `m <= MAXR` chunk in `prefill()`.
- In `moe_prefill_rank()`, always capture `seeded_e` before `pfs_copy_layer(l + 2)` reuses `c.pfs_map[l & 1]`.
- Any live victim eviction before async `c.cp` overwrites `c.dpool` must clear `h_dslot` + `d_dslot` and order `c.cp` behind `c.st` via `ev_adm_cut`.
- `plan_dpool_layout()` keeps static prior-pinned slots strictly in `[0 .. static_slots_total)` (0 host RAM): `engine_vram_lend()` must never unmap below `c.dpool_lend_floor_bytes`, and `start_safe` / `hy4_resume` / VMM-growing `hy4_step` must wait on `h->cv_lend` while `engine_vram_lent(E) > 0`.
