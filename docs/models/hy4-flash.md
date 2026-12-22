# Tencent Hy4-flash

Back to the [README](../../README.md). Settings for every model: [common settings](../advanced.md#common-settings).

**Tencent Hy4-flash** (`220B` total / `11.3B` active text + `0.43B` SigLIP2-So400m vision, `1M` native context, 4-layer Engram conditional memory, 5-layer DFly2 speculative drafter), served by QEngine's standalone N-GPU tensor-parallel CUDA engine (`src/models/hy4/`, `build_hy4/libqhy4.so`) across **1–12 NVIDIA GPUs** (P2P or no-P2P).

## Supported Checkpoints (Auto-Detected by the Same Binary)

Both ready-to-run W8A16 + INT8 Engram checkpoints are detected automatically per tensor with zero extra flags:

| Checkpoint | Non-Routed Trunk + DFly2 | Disk Footprint | Best Suited For |
|---|---|---:|---|
| [**`dgaglioni/Hy4-Flash-W8A16-EngramINT8`**](https://huggingface.co/dgaglioni/Hy4-Flash-W8A16-EngramINT8) | Unquantized `BF16` (`14.22 GB`) | `232.28 GB` (`216.32 GiB`) | `4+ × 24 GB` (`≥96 GB` VRAM) or maximum non-thinking (instruct) fidelity |
| [**`dgaglioni/Hy4-Flash-FullW8A16-EngramINT8`**](https://huggingface.co/dgaglioni/Hy4-Flash-FullW8A16-EngramINT8) | **W8A16 group-128** (`8.54 GB`, `0.661%` mean L2 err) + bundled `expert_prior.bin` | **`226.60 GB`** (`211.04 GiB`) | `2–6× 24 GB` (`48–144 GB` VRAM) & thinking/agentic workloads; on `4× RTX 3090` frees **~5.9 GB** total VRAM (`252 → 284 / 512` resident experts/layer with borrowed prefill workspaces + lazy VMM `x_ik`) and trims host expert RAM by `27.6 GiB` |

---

## Hardware Requirements & Scaling

### 1. Multi-GPU VRAM & Minimum Host RAM (`512K` & `1M` Context, `HY4_KV=ram`)

Hy4-flash shards routed MoE experts across `NGRP = 12` 128-wide intermediate groups. Exact divisors (**`2, 3, 4, 6, 12` GPUs**) distribute VRAM uniformly across all cards. On **`8×` or `10×` 24 GB** cards, lower ranks hold `2` groups while upper ranks hold `1` group, capping uniform VRAM pool residency to `~79–86%` (`~93–96%` hit rate) unless higher-VRAM GPUs occupy the lower ranks (`HY4_TP_GROUPS`).

| GPU Configuration | Checkpoint | VRAM Experts / 512 | Host Expert RAM (`prior` / no-prior) | Min RAM @ **512K** (NVMe / `--engram-ram 1`) | Min RAM @ **1M** (NVMe / `--engram-ram 1`) | Recommended RAM (NVMe / `--engram-ram 1`) | CPU Decode (`--cpu-lane auto`) |
|---|---|---:|---:|---:|---:|---|---|
| **2× 24 GB** (48 GB) | Full-W8A16 | `122` (23.8%) | `129.9 / 140.5 GiB` | `145 / 206 GiB` | `152 / 213 GiB` | `192 GB / 256 GB` | **ON** |
| **2× 24 GB** (48 GB) | BF16-Trunk | `95` (18.6%) | `132.8 / 140.5 GiB` | `148 / 209 GiB` | `155 / 216 GiB` | `192 GB / 256 GB` | **ON** |
| **3× 24 GB** (72 GB) | Full-W8A16 | `198` (38.7%) | `121.5 / 140.5 GiB` | `137 / 198 GiB` | `144 / 205 GiB` | `192 GB / 256 GB` | **ON** |
| **3× 24 GB** (72 GB) | BF16-Trunk | `169` (32.9%) | `124.8 / 140.5 GiB` | `140 / 201 GiB` | `147 / 208 GiB` | `192 GB / 256 GB` | **ON** |
| **4× 24 GB** (96 GB) | Full-W8A16 | **`284` (55.5%)** | **`111.7 / 140.5 GiB`** *(86 @ `STATIC_FRAC=0.8`)* | `127 / 188 GiB` *(101 w/ `0.8`)* | `135 / 195 GiB` *(108 w/ `0.8`)* | `192 GB` *(128 GB w/ `0.8`)* / `256 GB` | **ON** |
| **4× 24 GB** (96 GB) | BF16-Trunk | **`252` (49.2%)** | **`115.3 / 140.5 GiB`** *(92.5 @ `STATIC_FRAC=0.8`)* | `131 / 192 GiB` *(108 w/ `0.8`)* | `138 / 199 GiB` *(115 w/ `0.8`)* | `192 GB` *(128 GB w/ `0.8`)* / `256 GB` | **ON** |
| **6× 24 GB** (144 GB) | Full-W8A16 | `426` (83.2%) | `96.5 / 140.5 GiB` | `112 / 173 GiB` | `119 / 180 GiB` | `128–192 GB / 256 GB` | **ON** *(light)* |
| **6× 24 GB** (144 GB) | BF16-Trunk | `389` (75.9%) | `100.6 / 140.5 GiB` | `116 / 177 GiB` | `123 / 184 GiB` | `128–192 GB / 256 GB` | **ON** *(light)* |
| **8× 24 GB** (192 GB) | Full / BF16 | `433 / 402` (85 / 79%) | `95.7 / 99.2 GiB` | `111–114 / 172–175 GiB` | `118–121 / 179–182 GiB` | `128–192 GB / 256 GB` | **OFF (`auto`)**, `--cpu-lane 1` opt-in |
| **10× 24 GB** (240 GB) | Full / BF16 | `438 / 410` (86 / 80%) | `95.2 / 98.3 GiB` | `110–113 / 171–174 GiB` | `117–121 / 178–181 GiB` | `128–192 GB / 256 GB` | **OFF (`auto`)**, `--cpu-lane 1` opt-in |
| **12× 24 GB** (288 GB) | Full / BF16 | **`512` (100% `all_vram`)** | **`0.0 GiB`** | **`16 / 77 GiB`** | **`23 / 84 GiB`** | **`32–64 GB / 128 GB`** | **OFF (`all_vram`)** |
| **`≥192 GB` uniform VRAM**<br>*(2×96 GB, 4×48 GB, 6×32 GB, 8×32 GB, 3–4×80 GB)* | Full / BF16 | **`512` (100% `all_vram`)** | **`0.0 GiB`** | **`16 / 77 GiB`** | **`23 / 84 GiB`** | **`32–64 GB / 128 GB`** | **OFF (`all_vram`)** |

*Notes:*
- *Active host-RAM DSA KV (`HY4_KV=ram`): `6.75 GiB` KV + `0.38 GiB` indexer mirror (`7.13 GiB`) at `512K`, `13.50 GiB` + `0.75 GiB` (`14.25 GiB`) at `1M`. Extra archived conversations (`--kv-ram-tokens > --max-ctx`) grow lazily at `14.25 GiB` per `1M` tokens (pass `--archive-gib 0` on tight-RAM hosts).*
- *`--engram-ram 1` preloads all 4 INT8 Engram tables (`60.24 GiB`, plus a `4 GiB` `MemAvailable` guard; falls back to NVMe automatically if host RAM is short).*
- *128 GB RAM + `4× 24 GB` tip: pass `-e HY4_STATIC_FRAC=0.80` with `expert_prior.bin` and `--archive-gib 0` to keep host expert RAM at `86–92.5 GiB` so `512K`/`1M` context fits inside 128 GB RAM with 0 swap.*
- *Without `expert_prior.bin`, BF16-trunk uses `140.54 GiB` pinned host expert RAM on all `<12× 24 GB` hybrid setups.*

### 2. CPU, L3 Cache, Memory Channels, NUMA & PCIe Guidance

- **Supported CPUs (`AVX2 + FMA + F16C`, runtime CPUID checked):**
  - **AMD:** EPYC 7002 (Rome) / 7003 (Milan) / 9004 (Genoa) / 9005 (Turin), Threadripper / PRO 3000 / 5000 / 7000 / 9000, Ryzen 3000 / 5000 / 7000 / 9000 (including X3D).
  - **Intel:** Xeon E5 v3 (Haswell-EP) / v4 (Broadwell-EP) / Scalable (Skylake through Granite Rapids), Intel Core i5/i7/i9 6th Gen (first DDR4 gen) through 14th Gen & Core Ultra.
  - Pre-AVX2 CPUs safely fall back to GPU-only execution (no `SIGILL`: `src/models/hy4/tier_lane.cpp` compiles baseline x86-64 with function-level `target("avx2,fma,f16c")` + runtime CPUID check).
  - The 15-bit `INT16` `vpmaddwd` kernel uses **integer AVX2** (Intel license L1), avoiding heavy FP/AVX-512 turbo downclocking on Xeon v3/v4 and Skylake-SP while halving instruction count vs FP32 FMA.
- **Topology-aware core pinning (`build_cpu_core_map()`):**
  - **Bare-metal SMT/HT deduplication:** Reads Linux `sysfs` `physical_package_id` and `core_id` to place at most 1 AVX2 lane worker per physical core (preventing L1D thrashing and barrier doubling).
  - **Real L3 / CCD domain striping:** Reads `cache/index3/shared_cpu_list` to spread threads evenly across CCDs/sockets (falling back to 8-core striping only when a hypervisor flattens virtual L3 topology).
  - **Intel Hybrid (P-cores + E-cores, 12th–14th Gen / Core Ultra):** Automatically detects `/sys/devices/cpu_core/cpus` and `/sys/devices/cpu_atom/cpus`, placing `os_cpus` on **E-cores** (zero P-cores lost to HTTP/OS/Engram I/O), pinning GPU `tp_cpus` strictly onto **P-cores**, and running `lane_cpus` on **1 thread per physical P-core** (avoiding E-core synchronous barrier stragglers; opt-in `HY4_CPU_ECORES=1`).
  - **Compact low-core & capped high-core scaling:** On 6–16 physical core CPUs (`4–8×` GPUs), `tp_cpus` share P-core SMT siblings or P-cores instead of starving the CPU lane, and `HY4_CPU_SPIN_US` automatically defaults to **`0`** whenever `tp_cpus` and `lane_cpus` share physical cores (preventing busy-spin starvation on hybrid client CPUs such as Intel Core Ultra 8P+16E). On 64–128C servers, auto lane threads cap at `32` (1P) / `48` (2P+) to prevent barrier contention (override with `--cpu-threads`).
- **L3 Cache & 3D V-Cache behavior:**
  - **Consumer Ryzen X3D** (`96 MB` on 1-CCD 5800X3D/7800X3D/9800X3D; `128 MB` on 2-CCD 7900X3D/7950X3D/9900X3D/9950X3D, `96 MB` CCD0 + `32 MB` CCD1): Gives **minimal decode speedup (~0–3%)** over non-X3D counterparts because each cold expert is `7.19 MB`, the cold pool is `86–140 GiB` (hot experts already sit in GPU VRAM), and dual-channel DDR4/DDR5 (~40–85 GB/s) is the bandwidth ceiling.
  - **Where L3 cache helps in Hy4:** (1) L1/L2/L3 activation & 2 KB weight-group reuse across DFly2 rows (`R=1..6`); (2) `bar_touch` Phase-2 Down-proj L2/L3 prefetch while waiting at the Phase-1 barrier; (3) hot frequent n-gram Engram lookups (`--engram-ram 1` + `MADV_HUGEPAGE`); (4) no-P2P host-RAM AllReduce (`SumPool`) and recently attended sparse Top-2048 DSA KV rows; (5) **huge server L3** (EPYC Milan-X / Genoa-X `768 MB–1.1 GB`, Xeon EMR/GNR `300–504 MB`), which caches ~40–150 borderline-cold experts bouncing just outside the VRAM LFU pool.
- **Memory bandwidth & channel tuning:**
  - **2-ch DDR4 (~40 GB/s)** & **4-ch DDR4 Xeon v3/v4 (~50–60 GB/s):** Host DRAM is shared with GPU PCIe DMA; try `HY4_CPU_PCT_R1=55..70` / `HY4_CPU_PCT_BATCH=50..65` if CPU becomes slower than GPU PCIe.
  - **2-ch DDR5-6000 (~70–85 GB/s)** ≈ **4-ch DDR4-3200 (~75–90 GB/s)**; **4-ch DDR5 (~140–175 GB/s)** ≈ **8-ch DDR4-3200 (~130–170 GB/s)** (sweet spot for default `80/85%` offload); **8–12-ch DDR5 (250–480 GB/s)** delivers 2–3× higher lane throughput.
- **Multi-socket NUMA (2P EPYC / 2P Xeon):**
  - Automatically detected via `/sys/devices/system/node/online`. On multi-NUMA hosts, `host_alloc_mapped()` and `--engram-ram 1` automatically invoke `mbind(MPOL_INTERLEAVE)` across all online nodes so every socket contributes full local DRAM bandwidth (`HY4_NUMA_INTERLEAVE=0` disables). If Docker's seccomp blocks `mbind`, a clear startup `WARNING` advises launching with `numactl --interleave=all` or Docker `--cap-add=SYS_NICE`.
- **PCIe recommendations (Gen4/Gen3, x16/x8/x4, mixed lanes, P2P):**
  - **GPU P2P is optional** (host-RAM collectives + automatic rollback on Linux's 8-peer/GPU limit for `10–12×` GPUs).
  - **PCIe 3.0 guidance:** Avoid PCIe 3.0 x8/x4 for `<6× 3090` if long-context prefill speed matters (prefill `pfs_ring` H2D scales with the slowest card's PCIe link). PCIe 3.0 x16 works well at `≥6× 3090` (76–83% VRAM experts).
  - **Narrow / mixed PCIe (`x8`, `x4`, mixed Gen4/Gen3):** During decode, CPU cold-expert decode moves **0 expert weight bytes over PCIe** — set `HY4_CPU_PCT_R1=95..100` / `HY4_CPU_PCT_BATCH=95..100` to hide narrow risers. For mixed VRAM or mixed-lane rigs, `HY4_TP_GROUPS` (12 groups total, e.g., `HY4_TP_GROUPS=4,4,2,2`) assigns fewer expert groups to smaller/slower cards.
- **Linux `memlock`:** Pinning `113–155 GiB` of host RAM requires `--ulimit memlock=-1` (Docker) or `ulimit -l unlimited` (bare-metal); startup warns automatically if `RLIMIT_MEMLOCK` is too low.

---

## Quickstart (Docker)

```bash
docker build --build-arg CUDA_ARCHS=86 --build-arg VISION=1 -t qengine-hy4 .

docker run -d --name qengine-hy4-w8a16 \
  --gpus all --ipc=host --ulimit memlock=-1 --restart unless-stopped \
  -p 8000:8080 -p 9393:9393 \
  -v /path/to/models:/opt/models:ro \
  -v /root/.cache/qengine:/root/.cache/qengine \
  -e QE_GPUS=0,1,2,3 \
  -e QE_MODEL=/opt/models/Hy4-Flash-W8A16-EngramINT8 \
  -e HY4_KV=ram \
  -e HY4_KV_RAM_TOKENS=4M \
  -e HY4_STATS=1 \
  -e QE_EXTRA_ARGS="--served-name hy4-flash-w8a16 --max-ctx 1M --think 1 --reasoning-effort high --thinking-budget 0 --disk-cache /root/.cache/qengine/hy4-w8 --disk-cache-gb 200 --persist-idle 120 --preempt-max 16384 --vision 1 --max-image-pixels 8400000 --engram-ram 1" \
  qengine-hy4
```

*(For dual-socket NUMA servers in Docker, add `--cap-add=SYS_NICE` so automatic `mbind(MPOL_INTERLEAVE)` succeeds without warning.)*

---

## Complete Hy4 Flags & Environment Variables Reference

### Server CLI Flags (`server/app.py`)

| Flag | Default | Description |
|---|---|---|
| `--max-ctx` | `262144` | Active context per conversation (supports up to `1M` native with `--kv-ram ram`) |
| `--kv-ram {auto,ram,vram,0,1}` | `auto` | Active DSA KV cache placement (`auto` = host RAM when `--max-ctx > 65536` or `HY4_KV=ram`; `ram`/`1` = shared pinned host RAM; `vram`/`0` = lazy CUDA VMM GPU VRAM, `HY4_KV_VMM=1`, grows from 8K base and shrinks back on reset) |
| `--kv-ram-tokens N` | `4M` | Total host-RAM KV capacity across active (`--max-ctx`) + archived conversations (`HY4_KV_RAM_TOKENS`) |
| `--archive-gib F` | `32.0` *(auto-sized from `--kv-ram-tokens`)* | Explicit cap on host-RAM KV conversation archive (`0` disables RAM archive on tight-RAM hosts) |
| `--disk-cache DIR` | *(off)* | Persistent NVMe disk KV cache directory (v2 `.hy4k` format with embedded 32K partial-prefix checkpoints; backwards-compatible with v1) |
| `--disk-cache-gb F` | `200` | Disk KV cache budget in GB (`HY4_DISK_CACHE_GB`) |
| `--persist-idle S` | `120` | Seconds idle before live conversations persist to `--disk-cache` |
| `--disk-eager` | *(off)* | Async persist every finished turn `>= HY4_DISK_MIN_TOKENS` to `--disk-cache` immediately after reply (`HY4_DISK_EAGER=1`); default already persists eagerly after huge prefills `>= HY4_DISK_EAGER_TOKS` (`65536`) |
| `--cpu-lane {auto,0,1}` | `auto` | AVX2 CPU cold-expert decode lane (`auto` = ON for 2–6 GPU hybrid, OFF for `all_vram` or `TP >= 8` with `>= 75%` VRAM residency; `0` = GPU-only; `1` = force ON) |
| `--no-cpu-lane` | *(off)* | Shorthand for `--cpu-lane 0` (disable CPU cold-expert decode) |
| `--cpu-threads N` | `0` *(auto)* | Explicit CPU cold-expert lane worker count (`0` = topology-aware physical-core auto; also `HY4_CPU_THREADS`) |
| `--engram-ram {0,1}` | `0` | `0` = on-demand NVMe Engram (`0 GiB` RAM); `1` = parallel 16-thread `pread()` preload into host RAM (`60.24 GiB`, `~19 s`) |
| `--no-dfly` | *(off)* | Disable built-in 5-layer DFly2 speculative drafter |
| `--dfly-tau F` | `0.45` | DFly2 confidence-head survival threshold (`0` = always verify all 5 drafts) |
| `--think {0,1}` / `--reasoning-effort` | `1` / `high` | Hy4's chat template supports `high` (full reasoning) and `no_think`; pair with `--thinking-budget 0` for unbounded reasoning |
| `--vision {0,1}` / `--vision-device` / `--max-image-pixels` | `0` / `cpu` / `8400000` | SigLIP2-So400m vision encoder (`cpu` default = 0 MiB VRAM, 0 CUDA context, native FP32; `--vision-device cuda:N` defaults to on-demand pinned-host streaming via `hy4_vram_lend` with 0 permanent MoE slot loss, `~0.41 s` at `1536×1536`, `cos=0.999968` vs CPU FP32; `QE_VISION_ONDEMAND=0` switches to resident mode) |
| `--max-active N` / `--serial` | `8` / *(off)* | Concurrent time-sliced requests (`--serial` forces 1 at a time) |
| `--route-margin F` / `--drop-w F` | *(off / 0)* | Optional lossy cache-aware routing / adaptive top-k (both OFF / exact routing by default) |

### Key Engine Environment Variables (`HY4_*`)

| Variable | Default | Description |
|---|---|---|
| `HY4_TP` | all visible GPUs (`1..12`) | Override tensor-parallel GPU count |
| `HY4_TP_GROUPS` | balanced (`ceil/floor(12/N)`) | Heterogeneous per-rank expert group split summing to `12` (e.g. `4,4,2,2` for mixed VRAM / PCIe) |
| `HY4_NOP2P` | `0` | `1` = force no-P2P host-RAM collectives even if P2P is available |
| `HY4_KV` / `HY4_KV_RAM_TOKENS` | `auto` / `4M` | Host-RAM DSA KV mode (`ram`/`vram`) and total token pool |
| `HY4_KV_VMM` / `HY4_KV_BASE_CTX` | `1` / `8192` | Lazy CUDA VMM for VRAM-resident DSA KV (`--kv-ram vram`): maps base `8K` tokens upfront (`10 MiB/layer`), grows in `2 MiB` steps via 1:1 handover from `dpool_vmm`, shrinks back on `reset()` (`0` disables VMM) |
| `HY4_XIK_VMM` / `HY4_XIK_BASE_CTX` | `1` / `32768` | Lazy CUDA VMM for DSA compressed-indexer keys `W.x_ik`: maps `2 MiB/layer` base (`32K` ctx), grows on demand up to `1M` via `dpool_vmm` tail handover, shrinks back on `reset()` (`0` disables VMM) |
| `HY4_BORROW` / `HY4_BLAS_WS_MB` | `1` / `8` | Borrow prefill activation workspace slab from `c.dpool` tail (`1`) and return 100% of slots to decode; pre-reserved cuBLAS workspace per GPU in MiB |
| `HY4_EXPERT_PRIOR` / `HY4_STATIC_FRAC` / `HY4_NO_PRIOR` | `<ckpt>/expert_prior.bin` / `0.40` / `0` | Routing prior path, static VRAM pinning fraction (`0.80` shrinks 4×3090 host expert RAM to `86–92.5 GiB` for 128 GB hosts), or disable |
| `HY4_QABS_W8` | `1` (Full-W8) / `0` (BF16) | Load-time W8 quantization of post-absorption MLA `a_wq_abs` (`0` keeps BF16, halving math KL on Full-W8A16) |
| `HY4_CPU_LANE` / `HY4_CPU_THREADS` / `HY4_OS_CPUS` | `auto` / `0` / `auto` | CPU lane enable (`auto`/`0`/`1`), explicit worker count, explicit OS core reservation (also accepts `HY4_OS_CORES`) |
| `HY4_CPU_PCT_R1` / `HY4_CPU_PCT_BATCH` | `80/85` (`>=14` th) or `70/65` (`<14` th) | Percentage of cold experts offloaded to CPU at `R=1` and `R>1` (try `95–100` on narrow x4 risers, `55–70` on 2–4 ch DDR4) |
| `HY4_CPU_ISA` / `HY4_CPU_VERIFY` | `auto` / `0` | Diagnostic CPU ISA override (`auto`/`avx2`/`scalar` to test scalar fallback); `1` = runtime INT16-vs-FP32 CPU-lane parity verifier |
| `HY4_CPU_ECORES` / `HY4_CPU_SMT` / `HY4_CPU_FP32` / `HY4_CPU_SPIN_US` | `0` / `0` / `0` / `auto` (`0` if TP/lane share cores, else `3000`) | Opt-in Intel E-cores in CPU lane, opt-in SMT sibling workers, FP32 FMA (`1`) instead of 15-bit `INT16` `vpmaddwd`, or busy-spin window in µs |
| `HY4_NUMA_INTERLEAVE` | `1` | Auto `mbind(MPOL_INTERLEAVE)` on multi-NUMA hosts (`0` disables) |
| `HY4_CP_STEP` / `HY4_DISK_EAGER_TOKS` / `HY4_DISK_EAGER` | `32768` / `65536` / `0` | Periodic partial-prefix KV checkpoint stride, large-prefill eager persist threshold, and per-turn eager persist toggle |
| `HY4_KV_BIG_STAGE` / `HY4_PF_WARM` / `HY4_AR_EARLY` / `HY4_BG_BOUND` | `1` / `1` / `1` / `1` | Long-context prefill KV staging, post-prefill cache warm, early MoE AllReduce overlap, post-DFly2 H2D deferral |
| `HY4_ENGRAM_THREADS` / `HY4_ENGRAM_SCALE` | `clamp(ncpu/2,4,16)` / `0` | Parallel `pread()` thread count for `--engram-ram 1`; force explicit scale load in NVMe mode |
| `HY4_DFLY_ADAPT` / `HY4_GRAPH` / `HY4_STATS` | `1` / `1` / `0` | Adaptive DFly2 EMA cooldown, decode CUDA Graphs, per-request throughput/lane telemetry |
| `HY4_CHECK_POOL` | `0` | `1` = runtime integrity check verifying `D_.h_dslot` / `D_.dyn_e` / `W.d_dslot` / VRAM expert bytes across dynamic evictions, VMM grow/shrink, and vision lending (zero overhead when `0`) |
| `QE_VISION_ONDEMAND` / `QE_VISION_WAIT_S` / `QE_ASYNC_PROMPT` | `1` / `600` / `0` | On-demand CUDA vision (`hy4_vram_lend`, `0` = resident `--reserve-gb 1.5`); max wait for lent VRAM pages; opt-in `1` = offload prompt tokenization & CPU vision off FastAPI's event loop (`asyncio.to_thread`) |

### Source Build Overrides & Portability Self-Tests

`src/models/hy4/build.sh` and `src/models/hy4/CMakeLists.txt` support portable cross-rig builds (no `-march=native`):

```bash
# Default: auto-detect host GPUs via nvidia-smi (always including sm_86), generic x86-64 tuning
bash src/models/hy4/build.sh

# Multi-arch SASS + PTX (Ampere A100/3090, Ada 4090, Hopper H100) + custom CUDA toolkit root
CU=/usr/local/cuda CUDA_ARCH="80;86;89;90" CPU_TUNE=generic OUT=/path/to/build_hy4 bash src/models/hy4/build.sh

# CPU-only portability & ISA verification (no GPU required)
cmake --build build_hy4 --target hy4_topo_unit hy4_isa_audit kv_disk_unit
ctest --test-dir build_hy4 -R '^(hy4_topo_unit|hy4_isa_audit|kv_disk_unit)$' --output-on-failure
```

- `hy4_topo_unit` verifies `build_cpu_core_map_from_topo()` across bare-metal EPYC, ESXi/KVM flattened-L3 VMs, 1-CCD/2-CCD Ryzen X3D, Intel Hybrid P+E (with & without HT, verifying `tp_lane_shared` → auto `spin_us=0`), 2P Xeon/EPYC (44C–192C), 12-GPU high-TP, plus INT16 vs FP32 Q8 CPU-lane slice parity.
- `hy4_isa_audit` (`tests/test_hy4_isa.py`) runs `objdump -d -C` on compiled `tier_lane.cpp.o` objects and enforces **0** unauthorized AVX/VEX/EVEX instructions outside target-attributed `*_avx2` / `*_avx512` functions.
- **Bit-identical parity contract (`tfgr` / `tfcmp` / `snapchk` / spec-vs-plain):** Pass `--dyn-window -1 --no-cpu-lane` (frozen tier, GPU-only) for bit-identical (`max |dlogit| = 0`) parity gates. With default dynamic admissions (`--dyn-window 16`) + the CPU `INT16` lane active, moving experts between CPU (`vpmaddwd` + post-AllReduce `m_xl_up`) and GPU (`FP16 MMA` + fused AllReduce) introduces ~`2–3e-4` relative difference per layer (verified via `HY4_CPU_VERIFY=1`, harmless for quality, but enough over 41 layers to shift near-tie greedy tokens when residency changes mid-run; `HY4_CPU_FP32=1` + `HY4_AR_EARLY=0` tightens CPU-vs-GPU to ~1 ULP).

---

## Verified Benchmarks

Measured on **4× NVIDIA GeForce RTX 3090** (24 GB, 290 W cap, PCIe Gen4 x16, **no-P2P** VMware), **1× AMD EPYC 7R13** (dedicated `16C/32T` across 6 CCDs, 8-channel DDR4-3200), `1M` context, `HY4_KV=ram` (`4M` pool), `--engram-ram 1`, Vision ON (CPU), Thinking ON (`--think 1 --reasoning-effort high --thinking-budget 0`), **`Hy4-Flash-W8A16-EngramINT8`**:

- **Startup & Engram preload:** `60.24 GiB` INT8 Engram preloaded in **`18.8 s`** (`3,275–3,288 MB/s`, 38.6× faster than single-threaded mmap); full server ready in `~96–130 s`.
- **[`club-3090`](https://github.com/noonghunna/club-3090) `bench.sh` (`v2.6.1`, Thinking ON):** Narrative **`72.44 tok/s`** (peak `76.65`, TTFT `40 ms`) · Code **`79.36 tok/s`** (peak `85.33`, TTFT `41 ms`) · 10K PP **`947.2 tok/s`** / decode **`52.56 tok/s`** · 90K PP **`1,040.6 tok/s`** / decode **`55.34 tok/s`** · `0 B` swap.
- **602K Long-Context Prefill (synthetic, 4× RTX 3090):** **`921.0 tok/s` avg** (`772 tok/s` at 600K, `+40%`), `50.23 tok/s` decode at 600K.
- **Full 7-Domain Quality Suite via [`local-llm-quality-pack`](https://github.com/dgaglioni/local-llm-quality-pack) (Thinking ON, `--reasoning-effort high --thinking-budget 0`, 350 reqs, `910k` tokens generated, `61.19 tok/s` avg engine decode, `0` errors, `0` empty replies, `0 B` swap):**
  - **`140/169` (82.8%)** in `15,540 s` *(up from `135/169 (79.9%)` in `19,863 s` before Option 1+2 + dual pool-race fixes: **+5 tasks / +2.9 pp** and **-21.8% wall time**, matching GLM-5.3-Flash's `140/169`)*:
    - [LiveCodeBench v6](https://github.com/LiveCodeBench/LiveCodeBench): **`29/30` (96.7%)** (`p@1=29, p@3=30`, `-33.3%` wall time)
    - [llm-devops-benchmark](https://github.com/miguelcallejasp/llm-devops-benchmark): **`37/44` (84.1%)** (`shell_agent 6/6`) + **`8/8` (100.0%)**
    - [llm-security-benchmark](https://github.com/rapticore/llm-security-benchmark) + [PinchBench](https://github.com/pinchbench/skill) forensics: **`22/37` (59.5%)**, mean `0.728`
    - [PeeringLLM-Bench](https://github.com/PeeringLLM-Bench/PeeringLLM-Bench) + [NetOps](https://github.com/dgaglioni/local-llm-quality-pack): **`18/18` (100.0%)**, mean `0.982`
    - [PinchBench](https://github.com/pinchbench/skill) Agent: **`8/10` (80.0%)**, mean `0.857`
    - [WritingBench](https://github.com/X-PLUG/WritingBench) + [PinchBench](https://github.com/pinchbench/skill) Docs: **`10/12` (83.3%)**, mean `0.920`
    - [Multi-hop WebSearch](https://github.com/dgaglioni/local-llm-quality-pack): **`8/10` (80.0%)**, mean `0.933`
  - All 7 domains can be reproduced end-to-end against any local OpenAI-compatible server using the unified runner in [`dgaglioni/local-llm-quality-pack`](https://github.com/dgaglioni/local-llm-quality-pack).
- **[`club-3090`](https://github.com/noonghunna/club-3090) Official 8-Pack (Thinking ON):** **`128/150` (85.3%)** p@1 / **`134/150` (89.3%)** p@3 *(Full-W8A16 ties at `129/150` p@1 / `134/150` p@3)*
- **`Hy4-Flash-FullW8A16-EngramINT8` (`v2.6.1`, 4× RTX 3090, `283.8/512` VRAM experts, bundled `expert_prior.bin`):** `club-3090` `bench.sh` Narrative **`80.05 tok/s`** (peak `83.29`) · Code **`102.19 tok/s`** (peak `107.55`) · 10K PP **`1,009.7`** / dec **`57.90`** · 90K PP **`1,090.8`** / dec **`55.96 tok/s`**; 7-Domain [`local-llm-quality-pack`](https://github.com/dgaglioni/local-llm-quality-pack) **`134/169` (79.3%)** in `13,577 s` (`-12.6%` faster, `0` errors, `0 B` swap; `263/319 = 82.4%` combined Thinking ON). *(Recommended on 4× 16 GB cards such as 4× RTX 5080 to reclaim ~5.9 GB VRAM + auto-load `expert_prior.bin`.)*
