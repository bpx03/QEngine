# src/common: code shared by the engines

One line per file. A file with a canonical role name (root `AGENTS.md` "Code layout rules") is the shared
implementation of that role; a model dir without its own file of the role uses it (its AGENTS.md lists it on "From
common:").

| File | Holds | CPU unit (ctest) |
|---|---|---|
| `common.h` | CUDA / CHECK error macros, bf16 helpers, `env_int` | |
| `env.h` | environment switches (empty value = unset) | `env_unit` |
| `build_id.cpp` | the build hash, compiled into the CMake engines (27B, Flash-Next, Qwen4, GLM) | |
| `qe_log.h` | log streams (async stdout / stderr; Windows plain) | |
| `qe_ledger.h` | step ledger (`QE_LEDGER`) | |
| `json.h` | minimal JSON reader (config.json, safetensors headers) | |
| `load_safetensors.h`, `.cpp` | safetensors reader (27B, Flash-Next, Qwen4, GLM, DSV4) | `load_drop_unit` |
| `qtypes.h` | weight-format table, sizes, host dequant references `deq()` of the non-GGUF formats (Python twin `tools/qformats/qtypes.py`) | |
| `qtypes_gguf.h`, `qtypes_gguf_grids.h` | GGUF scalar decoders + `deq_gguf()` (the GGUF types `deq()` returns false for); the i-quant grids (generated, 92 KB): include only where GGUF blocks are decoded | |
| `steer.h` | activation-steering vectors (control-vector GGUF) | |
| `head.cuh`, `sample.cuh` | LM head and sampling kernels | |
| `gpu_diag.h`, `gpu_guard.h` | start-up diagnostics and fatal-signal handler; one engine process per GPU (lock files) | |
| `drv_gate.h` | host-memory registration vs step launches gate | `drv_gate_unit` |
| `idle_probe.cuh` | per-block SM occupancy probe (`QE_IDLE_PROBE` builds) | |
| `memory_budget.h`, `memory_host.h`, `memory_pressure.h` | host-RAM budget at boot; KV archive host guard; runtime host-memory pressure | `host_budget_unit`, `host_pressure_unit` |
| `memory_others.h`, `memory_vmm.h` | VRAM other processes took; lazily mapped device address ranges | `vmm_range_unit` (needs a card) |
| `memory_own.h` | device memory that only its own card maps, access for single peers on demand | `vmm_own_unit` |
| `vram_reserve.h` | VRAM kept free per card: `QE_RESERVE_GB` list, more on a card that drives a display (NVML) (Mistral 5) | |
| `smem_limit.h` | a kernel's shared-memory limit per card, only ever raised (several workers on a card) | `smem_limit_unit` |
| `kv_order.h`, `kv_slots.h` | KV pool sequence orders (pause / resume); dynamic conversation slots | `pool_order_unit`, `slot_policy_unit` |
| `img_table.h`, `img_place.h`, `kernels/img_rows.cuh` | image rows of multimodal prompts: the mapped host table, where a prompt's new rows go (first gap) and its device ids (both host only); `emb_row` (a piece included inside the engine's namespace) (Flash-Next / Qwen4, Mistral 5) | |
| `drafter_lookup.h` | lookup drafts, host side: scan window and corpus ring, back-off, batch row budget (Flash-Next, Qwen4; back-off: Mistral 5) | `lk_budget_unit`, `ring_fuzz_unit` |
| `lookup_host.h` | lookup drafts chosen on the host: token history with a 4-gram index, longest earlier match, length rule (twin of the device scan; Mistral 5) | `lookup_host_unit` |

`kernels/`: shared device code, compiled into `qengine` and `qkernels` (Flash-Next, Qwen4, GLM, `qe_w8q`); list `KERNELS`
in `CMakeLists.txt`.

| File | Holds | CPU unit (ctest) |
|---|---|---|
| `gemm.cu`, `gemm_*.cuh`, `gemm_tune_key.h` | prefill GEMMs (W4, W4A8), tile choice, tuning table and its key | `gemm_tune_key_unit` |
| `gemv.cu`, `gemv_*.cuh`, `gemv_x.cu`, `skinny.cu` | decode GEMVs and few-row GEMMs | |
| `q8_layout.h` | INT8 weight layout of the 27B | `q8_layout_unit` |
| `comm.cu`, `comm_*.cuh`, `comm_rule.h`, `comm_cache.h` | all-reduce, gathers, copy engine; link probe, path choice and its cache | `comm_rule_unit` |
| `ar_fused.cuh`, `fzar.cuh` | all-reduce of a decode row inside its consumer GEMV; fused into producer and consumer | |
| `xchg_seq.h` | flag protocol of the 27B KV-split exchange | `xchg_seq_unit` |
| `ops.cu`, `ops_*.cuh`, `dn_chunk.cu` | norms, RoPE, attention prep, Gated DeltaNet; its chunked prefill form | |
| `attn_prefill.cu`, `attention_*.cuh` | tensor-core prefill attention, FP8 KV cache | |
| `head4r.cu`, `sample.cu`, `sample_rng.h`, `spec.cuh` | INT4-screened verify head; sampling and its random numbers; device-side draft bookkeeping | `sample_rng_unit` |
| `sample.cuh` | forwarder to `../sample.cuh` | |
| `steer.cu`, `watchdog.cu` | steering kernels; spin-wait watchdog | |

A header used by one engine only lives in that engine's dir.
