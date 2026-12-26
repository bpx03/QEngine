# Flash-Next INT8 (W8) checkpoints

This page is for users of Qwen3.8-Flash-Next: what the INT8 checkpoint format is, how to convert a
checkpoint, what the runtime needs from the machine, and which modes have been tested.

## The format

The converter (`tools/quant_int8.py`) writes a self-contained checkpoint directory with manifest schema
`qfn-int8-v2`:

- `model-00001-of-000NN.safetensors` body shards, each at most 20 GiB, grouped by transformer layer;
- converted matrices carry `.weight_packed` (offset-binary INT8 codes), `.weight_scale` (BF16, one scale
  per 128-wide group) and `.weight_shape`; every other tensor is stored byte-identical to the source;
- `qfn-int8-manifest.json` maps every tensor to its shard, records the source digests, and carries the
  n-gram table identity with a `sha256`;
- the INT8 n-gram table is copied into the checkpoint (`ngram_int8.safetensors`) by default; `--link-ngram`
  hard-links it instead, and `--external-ngram` records the identity only and expects the table to be
  mounted with `FLASH_NGRAM_PATH`.

The server detects the format from the checkpoint itself (`qfn-int8-manifest.json` present) and routes it to the
dedicated W8A16 engine (`src/models/qfn_w8/` -> `build/libqflash_w8.so` / `build/flash_w8_run`). The upstream W4A16
engine (`src/models/qfn/` -> `build/libqflash.so` / `build/libqflash_q35.so`) is completely untouched, so INT4
checkpoints keep loading identically as before.

## Converting

    python3 tools/quant_int8.py --src <bf16 checkpoint dir> --out <int8 dir> \
        --ngram-from <ngram_int8.safetensors> --search 100 --norm 2.4 --dev cuda

Optional: `--link-ngram`, `--external-ngram`, `--max-shard-bytes`, `--search`, `--norm` (default `2.0`; e.g. `--search 100 --norm 2.4` for L_2.4 BF16-grid clip-ratio search), `--dev`. Afterwards verify
the output (passing the same `--search` and `--norm` used during conversion):

    python3 tools/quant_int8.py --check <int8 dir> --search 100 --norm 2.4            # shards, manifest, n-gram identity
    python3 tools/quant_int8.py --check <int8 dir> --src <dir> --search 100 --norm 2.4  # also re-quantizes and compares codes/scales

`--check` is the acceptance gate: a directory it rejects is not served.

## Serving

Serve the directory like any other checkpoint (engine config or `--model` path); `server/model_profile.py`
detects `qfn-int8-manifest.json` and loads `build/libqflash_w8.so` (served name `qwen3.8-flash-next-w8a16`),
leaving `bpx03` W4A16 checkpoints on `build/libqflash.so`. W8 checkpoints automatically use a
symmetric per-(row, head) **INT8 KV cache** (256 signed INT8 bytes + 1 float scale = 1,040 B/token/QSA layer,
zero FP8 or FP4 anywhere) via `FLASH_KV_FMT=auto` (override with `FLASH_KV_FMT=int8` or `FLASH_KV_FMT=fp8`).
Standalone CLI runs use `build/flash_w8_run`. Useful overrides (all toggleable via both env vars and CLI flags):
- `FLASH_NGRAM_PIN=1|0` / `--engram-ram 1|0` (pin 51.8 GB INT8 n-gram table in host RAM vs NVMe/page-cache host-staged)
- `FLASH_KV=ram|vram` / `--kv-ram 1|0` and `FLASH_KV_RAM_TOKENS=4M` / `--kv-ram-tokens 4M`
- `FLASH_EC_PF=0|1` / `--ec-pf 0|1` (next-layer expert prefetch; defaults OFF for W8A16, ON for W4A16)
- `FLASH_PF_WARM=1|0` / `--pf-warm 1|0` (prefill-driven expert cache warmup; defaults ON)
- `FLASH_EC_MULT=1|0` / `--ec-mult 1|0` (multiplicity-weighted expert cache scoring; defaults ON for W8A16)
- `FLASH_PCIE_BAL=1|0` / `--pcie-bal 1|0` (concurrent all-GPU H2D PCIe probe + heterogeneous free-VRAM balancing via `src/models/qfn_w8/balance_plan.h`, computing a Zipf-damped expert split for asymmetric PCIe/NBIO rigs [`FLASH_PCIE_BAL_THRESH=1.20`, `FLASH_PCIE_BAL_ALPHA=0.25`] and mixed-VRAM cards [`FLASH_VRAM_BAL_THRESH=1.15`, `>= 1.5 GiB` delta]; defaults ON, exact no-op on symmetric equal-VRAM or 100%-VRAM-resident setups)
- `FLASH_NUMA_INTERLEAVE=1|0` (automatic multi-socket Linux `SYS_mbind` placement across all large pinned host allocations including archive slabs; silent no-op on 1-NUMA hosts; emits actionable Docker seccomp guidance on `EPERM`/`EACCES`)
- `FLASH_PAR=auto|tp|pp|pptp` (automatically selects `TP4` host-staged collectives via `FLASH_AR_HOST_FAST` under `FLASH_KV=ram` on 4 non-P2P GPUs, rolls back partial P2P peer enables on mid-way failure, and supports `PP`/`PP×TP` up to 16 GPUs)
- `FLASH_KV_CACHE_DEC_BLOCKS=2048` / `--kv-dec-blocks N` (decode KV RAM block-cache cap; scales with active sequences while big prefills use full `FLASH_KV_CACHE_BLOCKS=16384`; defaults `2048`)
- `FLASH_KV_CACHE_IDLE_S=30` / `--kv-idle-s S` (idle cooldown seconds from turn end before shrinking KV RAM block cache; prevents inter-turn EC eviction churn; defaults `30`)
- `FLASH_KV_PF_EXPAND_TOKS=8192` / `--kv-pf-expand-toks N` and `FLASH_KV_PF_MID_BLOCKS=4096` / `--kv-pf-mid-blocks N` (3-tier streaming-KV prefill block cap: decode cap `<256` rows, mid-tier `4096` blocks for `256..8191`-token continuation turns, full `16384` blocks for `>=8192` cold prompts; paired with `FLASH_KV_EC_RESTORE=1` / `--kv-ec-restore 1|0`)
- `FLASH_IDX_LEND=1|0` / `--idx-lend 1|0` and `FLASH_IDX_LEND_SUB=1|0` / `--idx-lend-sub 1|0` (lends unused upper indexer scratch rows `[64..idx_rows_)` to expert cache during decode and uses `MAXM=64`-row QSA sub-chunking on `<=pfbn_base_` continuation turns so continuation prefills avoid `bt` EC evictions; `FLASH_IDX_SCRATCH_MB=280` scales `idx_rows_` adaptively `512` at `1M` / `256` at `2M` / `128` at `4M` to preserve static VRAM residency)
- `FLASH_IDX_SMEM_KEYS=16384` (adaptive shared-memory radix merge cap when `idx_seg_gm_` activates at `2M–4M` context; keeps active contexts up to `1M` 100% in shared memory even when booted at `--max-ctx 2M` or `--max-ctx 4M`, seamlessly falling back to L2 radix above)
- `FLASH_GRAPH_MB=512` (CUDA graph pool budget per card; auto-defaults to `512` MB on `>=20 GiB` GPUs / `320` MB on smaller cards for zero live graph evictions across multi-turn + long-context decode)
- `FLASH_EC_RECLAIM_SS_S=60` (idle state-block reclaim cooldown under `FLASH_KV=ram`; defaults `60` s vs `10` s in VRAM mode to prevent mid-session panic archive / NVMe flush storms during tool pauses)
- `FLASH_IDX_TC_DEC=1|0` / `--idx-tc-dec 1|0` (Tensor Core BF16 hi+lo decode indexer scoring; defaults ON, `0.0000` KL drift)
- `FLASH_KV_DEV_ROWS=262144` (caps device K/V backing array under `FLASH_KV=ram` so `2M–4M` context preserves `1M` static expert VRAM residency instead of doubling `L.kc`/`L.vc`)
- `FLASH_KV_FAST_PIN=1|0` (parallel NUMA-placed `pin_host` for `FLASH_KV=ram` host pools; defaults ON)
- `FLASH_DISK_PAUSE_BUSY=1|0` / `--disk-pause 1|0` (pauses background `.qfk` disk-cache hashing/writes while decode or prefill is active; defaults ON)
- `FLASH_CPU_LANE=auto|0|1` / `--cpu-lane auto|0|1` (`--no-cpu-lane` alias for `0`): portable zero-extra-RAM AVX2 `INT16 vpmaddwd` CPU cold-expert decode lane reading `L.hgroups` in-place via a lock-free 4-slot mapped-pinned CUDA-Graph doorbell ring with zero-contention cache-line-padded worker barriers and direct AVX2 BF16→INT16 input quantization (zero CPU wait on warm layers; auto-gates off when 100% experts are in VRAM, VRAM residency `>= FLASH_CPU_AUTO_VRAM_PCT` [default `60%`, where balanced Pure GPU TP4 outperforms CPU sync on `c=1`], `< 2` physical lane cores, or CPU lacks AVX2+FMA+F16C)
- `FLASH_CPU_THREADS=0` / `--cpu-threads N`, `FLASH_OS_CPUS=-1` / `--os-cpus N`, `FLASH_CPU_PIN=1|0` / `--cpu-pin 1|0`, `FLASH_CPU_ISA=auto|avx2|scalar` / `--cpu-isa auto|avx2|scalar`, `FLASH_CPU_PCT=50` / `--cpu-pct N`, `FLASH_CPU_PCT_B=50` / `--cpu-pct-b N`, `FLASH_CPU_MIN_COLD=2` / `--cpu-min-cold N`, `FLASH_CPU_MAX_SINGLE=2` / `--cpu-max-single N`, `FLASH_CPU_PCIE_AWARE=auto|0|1` / `--cpu-pcie-aware 1|0` (auto-defaults OFF when `FLASH_PCIE_BAL=1` already balanced GPU expert splits), `FLASH_CPU_M1_FIRST=1|0` / `--cpu-m1-first 1|0` (offloads single-row cold groups first), `FLASH_CPU_BTOUCH=0|1` / `--cpu-btouch 0|1` (opt-in Phase-1 barrier pre-touch of own Phase-2 `down_proj` tiles), `FLASH_CPU_FP32=1`, `FLASH_CPU_VERIFY=1`, `FLASH_CPU_SMT=1`, `FLASH_CPU_ECORES=1`, `FLASH_CPU_SPIN_US`, `FLASH_CPU_STATS=1`
- `FLASH_AR_HOST_FAST=1|0` / `--ar-host-fast 1|0` (dedicated single-flag cache-line-separated write-through host-RAM BF16 allreduce + fused CPU cold-expert epilogue on non-P2P / host-collective rigs; bit-identical to LL16 MODE 1; defaults ON)
- `FLASH_EC_ADAPT=0|1` / `--ec-adapt 0|1` (adaptive expert-cache admission rate under decode misses; defaults OFF on multi-GPU W8A16 to avoid saturating shared PCIe links with 1 MB/group DMA bursts, ON on 1-card Linux)
- `FLASH_EC_LATE=1|0` (moves single-seq and batched expert-cache candidate scan & DMA admission queueing behind `cudaGraphLaunch` so the host turnaround overlaps GPU execution; defaults ON)
- `FLASH_MTP_WIN=0` / `--mtp-win N` (optional local MTP attention window in tokens; defaults `0` = full exact indexer)
- `FLASH_CHECK_POOL=0|1` / `--check-pool 0|1` (opt-in host-side expert-cache pool invariant checker)
- `QE_VISION_ONDEMAND=1|0` (defaults ON for `qfn_w8`; keeps weights + `inv_freq` in pinned host RAM and returns 0 B allocated / 0 B reserved VRAM to PyTorch between encodes so GPU3 stays free for expert cache; `--vision-device cpu` runs native FP32 with 0 CUDA context, `QE_VISION_CPU_BF16=1` opt-in)
- Build overrides (`CMakeLists.txt` & `Dockerfile`): honors `CUDA_ARCH` / `ARCHS` / `CMAKE_CUDA_ARCHITECTURES` (verified 5-arch `80;86;89;90;120` native SASS + forward PTX) and `CPU_TUNE` / `QE_CPU_TUNE` (default `generic`; portable `-O3 -mtune=<CPU_TUNE>` across all `qfn_w8` host C++ TUs, verified 0 unauthorized AVX/VEX/EVEX instructions by `ctest` `test_qfn_w8_isa`)
- `FLASH_NGRAM_PATH` (external table), `FLASH_MTP_FILE` / `FLASH_MTP_K` (MTP weights and draft depth).

## What the machine needs

INT8 expert groups are 998,400 B per 128-wide group (against 506,880 B at INT4), so all routed expert
groups together are roughly 123 GB. The cards keep only what fits in their free VRAM next to everything
else; the rest is pinned host RAM: about **92 GB on a 2-card host, ~74 GB on a 3-card host, and ~44-48 GB
on a 4-card host**, plus the base the server itself needs (process, pinned embeddings, KV archive and
pinned prefixes, and the 51.8 GB n-gram table while it stays pinned).

The experts are the one budget the start-up plan never reduces: when the host-backed experts do not fit,
the plan says so at boot (a warning naming the experts' GB against the host's free RAM) and the pin guard
refuses the load when the memory is really not there - the same rule INT4 follows. What does degrade is
the n-gram table: on a host where it does not fit next to the experts it is served from the page cache
instead of pinned, and the boot log says so (`n-gram table not pinned ... read from the page cache
instead`). The start-up line prints the plan either way; the full plan table is printed by the CPU unit test
`tests/host_budget_unit.cpp` when run with `QE_HOST_BUDGET_TABLE=1` (a test knob, not a server option). VRAM needs
are the same as INT4: resident groups are chosen from the free memory reported per card at boot.

## Tested modes and performance

Measured on 4 x RTX 3090 (24 GB each, `sm_86`, 290 W cap, PCIe Gen4 x16 without GPU P2P, CUDA 13.5, 340 GiB usable RAM,
pinned 51.8 GB INT8 n-gram table, **`1M` default context** with **`2M` and `4M` verified via `--max-ctx 2M|4M`**, `4M` INT8 KV RAM offload, `200 GB` NVMe disk KV cache) on
`Qwen/Qwen3.8-Flash-Next` quantized with `--search 100 --norm 2.4` and default symmetric per-head INT8 KV cache
(`FLASH_KV_FMT=auto`, zero FP8/FP4), running QEngine `v2.6.2-cu135` (`qengine-w8:2.6.2-cu135`, build `4faf1f7`, CUDA 13.5, `CPU_TUNE=generic`) with `FLASH_PCIE_BAL_ALPHA=0.25` (`0.05 ms` cross-card `moe` skew), `FLASH_CPU_LANE=auto` (auto-OFF at `63.2%` VRAM residency), `FLASH_KV_PF_MID_BLOCKS=4096`, `FLASH_IDX_LEND_SUB=1`, `FLASH_EC_RECLAIM_SS_S=60`, and `FLASH_GRAPH_MB=512`:

- **club-3090 `bench.sh` (`4x RTX 3090`, TP4, `--max-ctx 1M --mtp-k 3 --vision 1`, `QE_VISION_ONDEMAND=1`, Pure GPU TP4 auto):**
  - **Code decode / wall:** **248.3–260.9 / 241.6–251.9 tok/s** (peak **278.68 tok/s**, TTFT **80–83 ms**; `4faf1f7`: `248.30` mean / `257.08` peak decode; `6a2a2e4`: `260.92` mean / `278.68` peak).
  - **Narrative decode / wall:** **202.61 / 197.92 tok/s** (`4faf1f7`, peak **207.11 tok/s**, CV **1.8%**, TTFT **117 ms**; `6a2a2e4`: `201.76 / 197.15 tok/s`, CV `1.0%`).
  - **Prefill-10K / Decode @ 10K depth:** **2,213–2,386 tok/s** (peak `2,435.6 tok/s`) / **185.9–192.0 tok/s** (peak **218.50 tok/s**).
  - **Prefill-90K / Decode @ 90K depth:** **2,679–2,692 tok/s** / **209.5–235.2 tok/s** (`0` live CUDA graph evictions: peak `427 MB` of `512 MB` across bench + 250K 6-turn).
  - **club-3090 `verify-full.sh`:** **10/10 PASS** (MTP acceptance length `5.90`, Vision `4/4` with `QE_VISION_ONDEMAND=1`, `0 B` swap).
- **Multi-rig & portability verification (`4faf1f7`, `/opt/standards/generalization/generalizations.md` §6):**
  - **ISA & 5-arch CUDA audit:** `test_qfn_w8_isa.py` passed (`0` unauthorized AVX/VEX/EVEX across all 7 `qfn_w8` objects); `CUDA_ARCH="80;86;89;90;120" CPU_TUNE=generic` compiled cleanly with native SASS + forward PTX on all 5 architectures.
  - **Unit & kernel parity:** `ctest` `7/7` (`qfn_w8_topo_unit`: 8 CPU topologies incl. non-contiguous cpuset + 6 heterogeneous GPU balance configs + AVX2/INT16/scalar math parity); `./build/flash_w8_unit` `PASS`; `FLASH_GRAPH=1` vs `0` `24/24` exact greedy token match; `FLASH_CPU_ISA=scalar`, `FLASH_CPU_FP32=1 + FLASH_CPU_PIN=0`, and AVX2 INT16 (`FLASH_CPU_VERIFY=1 FLASH_CHECK_POOL=1`) all `0` alerts.
  - **Multi-topology runtime:** `TP=2` (`29.4%` VRAM -> CPU lane auto-ON), `TP=3` (`46.5%` VRAM -> CPU lane auto-ON), `TP=4` uneven `--w 3,2,2,1`, `PP=4` (`--kv-ram 0 --engram-ram 0 --k 3`, `59.9 tok/s`), `FLASH_PAR=auto + FLASH_KV=ram + QE_P2P=0` (auto TP4 host-staged collectives), exact `RLIMIT_MEMLOCK` pre-check warning, `--vision-device cpu` FP32 (`0` CUDA ctx), `--vision-device cuda:3` on-demand (`0 B` alloc/resv after encode), and real 425K-token HuggingFace GIL-release `test_async_prompt.py` (`/health` max `1124.6 ms -> 12.8 ms`).
- **Long-context `c=1` scaling (`1K -> 250K -> 952K`, Pure GPU TP4 `alpha=0.25`):**
  - **`1K`:** `mean 14.85 ms`, `p50 14.14 ms`, `187.4 tok/s` (`AL 2.78` on hard novel reasoning).
  - **`250K` cold + `+2K` in-place continuation:** cold prefill `2,683 tok/s`, `mean 15.36 ms`, `p50 14.79 ms` (`94.1%` EC hit rate); `+2K` continuation prefill `1,207–1,335 tok/s` (`1.53 s`), `evicted kv 468` (`13x` reduction), first-32 decode `225–274 tok/s`.
  - **`952K` (~1M):** cold `950K` prefill `2,490 tok/s`, warm `952K` decode `p50 15.93 ms` / `mean 16.62 ms` (**`197.9 tok/s`**, `attention_qsa` only `+0.94 ms` vs `250K`).
  - **Live HTTP `250K` 6-turn stability (cold Turn 0 + 5 `+1.8K` turns with 15 s idle pauses):** cold T0 `2,646 tok/s` pf, T1–T5 TTFT `1.44–1.56 s` (`1,173–1,267 tok/s`), decode `295–465 tok/s`, `0` 10 s slot evictions, `0` mid-session `.qfk` flush storms, `0` graph evictions, `0 B` swap.
  - **Optional `2M` & `4M` context safety (`FLASH_CHECK_POOL=1 FLASH_LEND_CHECK=1`):** verified `--max-ctx 1M` (`63.3%` VRAM residency, `174.8 GB` pinned), `--max-ctx 2M` (`YaRN 8.0`, `idx_rows=256`, `smem_cap=16384`, `62.9%` VRAM residency, `175.2 GB` pinned), and `--max-ctx 4M` (`YaRN 16.0`, `idx_rows=128`, live L2 radix merge exercised at `300K`, `62.1%` VRAM residency, `178.7 GB` pinned) — all with **0 overlaps, 0 pool errors, and 0 B swap**.
- **Optional CPU cold-expert lane (`--cpu-lane 1` / `FLASH_CPU_LANE=1`):** auto-activates when VRAM residency `< 60%` (e.g. 2–3 card rigs) and remains available on 4-card rigs via `--cpu-lane 1` for batched `c=4/c=8` workloads (`c=4`: `352.0 tok/s`, `c=8`: `406.5 tok/s`).
- **club-3090 max-intelligence quality (`REASONING_EFFORT=xhigh`, `--enable-thinking --thinking-max-tokens 16384 --max-tokens 4096`):**
  - **`lcb-v6-30`:** **29 / 30 (97% pass@1, 0 flaky)** in **32m27s** (v2.6.2 standalone) · **26 / 30 (86.7% pass@1) / 29 / 30 (96.7% pass@3)** in the sequential 7-domain marathon.
  - **`--full` (8 packs, 150 scenarios):** **129 / 150 (86.0%, pass@3 138/150)** in **58m26s** (`hermesagent-20` 17/20 = 85%).
- **7-Domain Evaluation Suite (`local-llm-quality-pack v1.0.0`, 169 tasks, `reasoning_effort=xhigh`, `max_tokens=16384`):**
  - **Total:** **135 / 169 (79.9%)** in **2h10m** (`7,825.1 s`, `1.166M` tokens generated, `0` errors, `0 B` swap; `113 / 136 = 83.1%` on the executable/objective subset excluding 33 Rapticore regexes):
    - `lcb`: `26/30` (86.7% p@1, `29/30` = 96.7% p@3) · `devops_workload`: `38/44` (86.4%, `shell_agent` `6/6`) · `devops_eng`: `7/8` (87.5%) · `security`: `25/37` (67.6%, mean `0.777`) · `network`: `17/18` (94.4%, mean `0.950`, NetOps `10/10`) · `agent`: `7/10` (70.0%, mean `0.802`) · `docs`: `8/12` (66.7%, mean `0.866`) · `websearch`: `7/10` (70.0%, mean `0.774`).
- **QEngine `v2.7.0` CI & mock-server verification:** `docker build --target test` passed **78/78 `ctest`** (incl. `flash_checkpoint_unit`, `qfn_w8_topo_unit`, `test_qfn_w8_isa`) + **23/23 Python CPU tests**; `test_server_mock.py`, `test_think_budget.py`, `test_tool_choice.py`, `test_vision_recover.py`, and `test_quant_int8.py` all passed with `0 B` diff on `src/models/qfn/` and `src/common/kernels/`.

### Quality vs official BF16 reference (`tools/flash_kl_ref.py`)

Scored on 7 multi-domain cases (3,187 positions: `arithmetic_65`, `ja_prose_129`, `zh_tech_257`,
`rust_code_257`, `en_prose_129`, `structured_257`, `wiki2_r0`) from `jyohukuchan/qwen38-flash-next-bf16-logits`
using 3-card teacher-forced decode:

| Configuration | 7-case macro mean KL | Top-1 agreement | `wiki2_r0` KL |
|---|---:|---:|---:|
| **W8A16 (`--search 100 --norm 2.4`) + INT8 KV + CPU AVX2 INT16 lane (`100%` cold offload)** | **0.02951** | **92.78%** | **0.08843** |
| **W8A16 (`--search 100 --norm 2.4`) + INT8 KV (GPU-only baseline)** | **0.03556** | **92.69%** | **0.12446** |
| W8A16 (`--search 100 --norm 2.4`) + FP8 KV (`FLASH_KV_FMT=fp8`) | 0.03386 | 91.87% | 0.12434 |
| XeStrata EXL3 3.05 bpw (same 7 cases, reference dataset) | 0.12633 | — | 0.45932 |

Against `bpx03` W4A16-Autoround (`0.114` full-set macro KL, `89.6%` top-1) and EXL3 3.05 bpw (`0.126` on the
same 7 cases), W8A16 with zero-FP8 INT8 KV reduces KL divergence against BF16 by **~3.2-3.5x** while matching
FP8 KV within the BF16 noise floor and improving top-1 agreement by `+0.82%` (6 of 7 cases).
