# Mistral 5 Flash

Back to the [README](../../README.md). Settings for every model: [common settings](../advanced.md#common-settings).

**Mistral 5 Flash** runs Mistral's official checkpoint
[mistralai/NemoChonk-Flash-422B-A24B-Preview](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview) directly
as published (240.5 GiB SafeTensors, no offline conversion): a 422B-parameter / 24B-active sparse MoE with 40 recurrent
GDP layers, 13 sparse DSA MQA attention layers, 37 MoE layers (512 routed MXFP4 experts, top-10 + shared expert), 15 dense
FFNs, 1-layer MoE MTP drafter, 30-layer Pixtral vision encoder, and a native **1,048,576-token (1M) context**.

## How it runs

- **Engine (`src/models/mistral5_flash/`):** Arbitrary **1..12 GPU tensor parallelism** (including odd counts such as
  `TP=3` on 3× 24 GB and heterogeneous splits via `M5_TP_GROUPS`), dynamic CUDA VMM expert caching (zero `-lcuda` stub
  link dependency), automatic P2P probe with mid-way rollback to host-RAM collectives, chunkwise-32 parallel TF32/FP32
  GDP prefill (`M5_GDP_CHUNK=1`, zero extra decode VRAM), 4-split online-softmax MQA prefill with contiguous line-cache
  bypass, windowed MTP attention over the last 2,048 ring rows (`M5_MTP_WIN=1`), host-side 4-gram prompt-lookup
  drafting (`M5_LOOKUP=1`, greedy-only), zero-copy GPU-candidate `top_k`/`top_p`/`min_p` speculative sampling, and a
  portable baseline x86-64 CPU cold-expert lane using column-major zero-skipping `W2` tiles (`M5_W2_COL=1`, 0 extra
  bytes) with per-function AVX2 `vpmaddwd` INT16 activations, runtime CPUID dispatch, and exact scalar fallback.
- **Precision:**
  - **Routed MoE experts (206.4 GiB):** 100% native **MXFP4** (unpacked lossless into BF16 Tensor Cores on GPU; lossless
    15-bit signed INT16 activations in AVX2 `vpmaddwd` on CPU, `M5_CPU_FP32=1` for FP32 reference).
  - **Dense trunk projections (31.0 GiB):** Quantized on-the-fly at load (~1.8 s on 4 GPUs) from BF16 → **W8A16 INT8**
    (group size 128, BF16 scales, FP32 accumulation; `M5_INT8=1` default, `M5_INT8=0` pure native BF16 trunk).
  - **Routers, KV cache, indexer keys, norms, embeddings, GDP state, and Pixtral vision:** Native **BF16 / FP32** (never
    quantized; no FP8 KV).
- **Server (`server/m5flash_engine.py`):** Plugs directly into QEngine's unified server (`server/app.py`), sharing
  `server/formats/tekken.py` (zero `mistral_common` dependency), `server/formats/mistral.py` (v15 Tekken format,
  `reasoning_effort` `low`/`high`/`max`, tool calling with broken-argument mending, structured JSON output, thinking
  budgets), `server/features/vision_mistral.py` (lazy 0-VRAM on-demand Pixtral via `vram_lend`), OpenAI
  `/v1/chat/completions`, Anthropic `/v1/messages`, `:9393` live dashboard, and TP-independent RAM + NVMe `.m5k`
  conversation archiving.

## Hardware requirements

- **GPUs:** Any `1..12` NVIDIA GPUs (Ampere / Ada / Hopper / Blackwell, `sm_80;86;89;90` + forward PTX). Tested on
  4× RTX 3090 (24 GB each, ~35% of routed experts cached in VRAM via dynamic VMM, ~6,640 slots/GPU at 8K context and
  ~5,990 slots/GPU at 885K context); works on 3× 24 GB (`TP=3`) and larger VRAM cards.
- **Host RAM:** ~225 GiB+ free RAM recommended (206.4 GiB pinned MXFP4 routed experts + unified 1M BF16 KV cache +
  configurable `--archive-gib` RAM archive). Multi-socket systems automatically interleave host arenas via NUMA
  (`M5_NUMA_INTERLEAVE=1`).
- **GPU P2P is optional:** Probed automatically at startup; falls back cleanly to host-RAM collectives without P2P
  (`M5_NOP2P=1` forces host-RAM).

## Build and start

```bash
# Download official checkpoint (240.5 GiB, no conversion needed)
hf download mistralai/NemoChonk-Flash-422B-A24B-Preview --local-dir models/NemoChonk-Flash-422B-A24B-Preview

# Build portable library + CLI (override CUDA_ARCH="80;86;89;90", CPU_TUNE=generic, CXX, CU, OUT as needed)
bash src/models/mistral5_flash/build.sh
# Or via CMake:
cmake -B build -G Ninja && cmake --build build --target m5flash_run qm5flash

# Start unified QEngine server (OpenAI + Anthropic + :9393 dashboard + lazy vision + RAM/NVMe archive)
server/run.sh 8080 --model models/NemoChonk-Flash-422B-A24B-Preview \
  --vision 1 --archive-gib 32 --disk-cache /path/to/kvcache --disk-cache-gb 200 --persist-idle 15
```

## Measured performance (4× RTX 3090, no P2P, EPYC 16C/32T DDR4)

- **Decode (`m5flash_run` 4-prompt greedy sweep, 796 tok, `M5_W2_COL=1`):**
  - Plain (`k=0`): **79.4–81.6 tok/s** (CPU lane effective BW **127–138 GB/s**, up `+28%` from `107 GB/s` row-major)
  - MTP (`k=1`): **100.0 tok/s** (up `+12.8%` from `88.7 tok/s`)
  - MTP (`k=3`, `M5_DF_OPT=1`): **107.1 tok/s** (up `+13.8%` from `94.1 tok/s`; up to **154.5 tok/s** on verbatim code edits with `M5_LOOKUP=1`; **120.1 tok/s** at 65K context)
- **Live unified server (`club-3090` `bench.sh`, `T=0.6, top_p=0.95, top_k=20, min_p=0.0`):**
  - Narrative decode (1,000 tok, n=5): **85.8 tok/s** (wall 81.4 tok/s, TTFT 627 ms)
  - Code decode (n=5): **87.8 tok/s** (wall 80.9 tok/s, TTFT 632 ms)
  - Prefill-10K (cache-busted fresh haystack, n=3): **1,093.6 tok/s** (CV 0.9%)
  - Prefill-90K (96,667 fresh tokens): **1,216.3 tok/s** (TTFT 79.5 s), decode @ 90K depth: **87.6 tok/s**
  - Prefill-65K (`m5flash_run`, warm + MTP drafter): **1,196.8 tok/s** (`gdp_core` 2.0× faster via `M5_GDP_CHUNK=1`, MTP catch-up only 0.08 s); **0 ms** on RAM/NVMe `.m5k` prefix reuse
- **Numerical & behavioral parity:**
  - Mean KL vs. full FP32/BF16 reference `0.0012–0.0020`; bit-identical `top5` logits across `W2_COL=1`/`0`, GPU-only `--no-cpu-lane` UVA fallback, and `M5_CPU_ISA=scalar`; 0 slot/byte mismatches under `M5_CHECK_POOL=1` across VMM grow/shrink and heterogeneous `M5_TP_GROUPS=4,4,2,2`.
  - `club-3090` `quality-test.sh --full` (150 scenarios, 392 requests, 0 server errors, 0 verify alerts): **129/150 pass@1 (86.0%) / 137/150 pass@3 (91.3%)** in 28.9 min (`instructfollow-15` 15/15, `bugfind-15` 15/15, `reasonmath-15` 14/15 pass@1 & 15/15 pass@3).

## Key settings

| Setting | Default | Purpose |
|---|---|---|
| `M5_INT8` | `1` | Load-time W8A16 INT8 dense trunk (`0` = pure native BF16 trunk) |
| `M5_W2_COL` | `1` | Column-major zero-skipping `W2` expert tiles (`0` extra bytes, `+28%` CPU lane BW; `0` = row-major) |
| `M5_GDP_CHUNK` | `1` | Chunkwise-32 parallel TF32/FP32 GDP prefill for `T >= 256` (`0` decode VRAM; `0` = serial scan) |
| `M5_MTP_WIN` | `1` | Windowed MTP attention over last 2,048 VRAM-ring rows (zero indexer/fill; `0` = full DSA indexer) |
| `M5_LOOKUP` | `1` | Host-side 4-gram prompt-lookup drafting for greedy decode (`M5_LK_MIN=6`, `M5_LK_HI=12`, `M5_LK_MAX=3`; `0` = off) |
| `M5_DF_OPT` | `1` | Adaptive MTP draft depth (marginal-cost speculative pruning over `0..3` drafts/step) |
| `--no-mtp` / `--mtp-k` | `3` | Disable or cap MTP speculative draft depth (`0..3`) |
| `--cpu-lane auto\|0\|1` / `--no-cpu-lane` | `auto` | CPU cold-expert lane (`0` = GPU PCIe UVA fallback; auto disables on all-VRAM or pre-AVX2) |
| `M5_CPU_ISA` | `auto` | CPU lane ISA dispatch: `auto`, `avx2`, or `scalar` (0 AVX instructions outside `*_avx2`) |
| `M5_CPU_FP32` | `0` | `1` = FP32 AVX2 reference math in CPU lane (default `0` = lossless 15-bit INT16 `vpmaddwd`) |
| `--cpu-threads` / `M5_CPU_THREADS` | `0` | CPU lane worker threads (`0` = topology-aware auto: cgroup, SMT dedup, L3 striping, P+E split) |
| `M5_TP_GROUPS` | unset | Comma-separated heterogeneous GPU expert-column weights (e.g. `4,4,2,2`) |
| `M5_NOP2P` | `0` | `1` = disable GPU P2P and force host-RAM collectives |
| `--kv-ram auto\|ram\|vram` | `auto` | KV placement (`auto`/`ram` = unified 1M host KV + lazy line cache; `vram` = VMM VRAM) |
| `--archive-gib` / `QE_KV_ARCHIVE_GB` | `32` | Host RAM LRU budget (GiB) for idle conversation KV+GDP archives (`0` = off) |
| `--disk-cache` / `--disk-cache-gb` | off | Persistent TP-independent `.m5k` NVMe conversation cache directory & GB budget |
| `M5_CHECK_POOL` | `0` | Opt-in VRAM expert-pool integrity auditor (`1` = sampled bytes, `2` = full) |
| `M5_CPU_VERIFY` | `0` | Opt-in CPU-vs-GPU numerical verification of cold-expert jobs |
