# Muse Glimmer 1.5 engine (glimmer): agent notes

Meta Muse Glimmer 1.5 (30B dense VLM text decoder + ViT-G/14 vision encoder, `fractional_q4` g256 QAT checkpoint
`meta-models/Muse-Glimmer-1.5-30B-INT4`) plus optional **DFlash-2 Assistant**
(`meta-models/Muse-Glimmer-1.5-30B-INT4-assistant`) on 1–2 × NVIDIA GPUs (`sm_86+`), tensor parallel over
Q/KV/gate/o/MLP/lm_head with NVLink P2P device barriers.

## Architecture & Kernels

- **Model:** 52 dense layers (`[SWA-2048 w/ RoPE theta=500K, SWA, SWA, Global w/ NoPE] × 13`), `H = 6656`,
  `I = 22016` (`11008`/GPU on TP2), `32 Q / 2 KV` heads (`head_dim = 128`, GQA 16:1 → `16 Q / 1 KV` per GPU on TP2),
  weightless FP32 QK-RMSNorm + `qk_scale_factor = 3.87`, elementwise sigmoid attention output gate (`gate_proj`),
  4 sandwich RMSNorms with `+1` weight offset (`rms_norm_eps = 1e-5`, `post_norm_eps = 1e-8`), scaleless embed RMSNorm,
  `output_multiplier` + `final_logit_softcapping = 20.0`.
- **Weights (`FQ4`):** Native `uint4` nibbles + exact checkpoint `__half2(scale, offset)` per 256 weights (`7.53 GB/GPU` on TP2, zero re-quantization).
- **Single-Stream Decode (`m = 1`):** Shape-dispatched `uint2` + LOP3 (`0x4B000000`) GEMV/GLU (`~98%` peak HBM BW), zero-stack 512-thread single-pass NVLink P2P `k_sandwich_add_norm`, static CUDA Graph decode with device-side `d_args->pos` and dynamic `active_splits`.
- **Batched Decode (`C = 1..32`, Tier 3):** 32-slot paged Global NoPE KV pool + per-slot SWA-2048 rings, lazy per-`(B, mode, steered)` static CUDA graphs, GQA-16 Tensor Core (`mma.m16n8k16`) shared-KV decode attention (BF16 & `Q4-g32`), skinny `M<=32` QAT-native `W4A8` INT8 TC GEMM + fused SwiGLU (`B >= 17`), and fused BF16 P2P sandwich AR + W4A8 EO-quant (`k_sandwich_add_norm_bf16_w4a8`).
- **DFlash-2 Speculative Decoding (`m = 2..16`):** 5-layer parallel drafter (`src/models/glimmer/dflash.cuh`) with 2-tap group-16 dynamic conv, 2080-slot context KV ring, P2P top-16 + bilinear rank-256 selector, fused Draft+Verify CUDA graph, BF16 Tensor Core `mma.m16n8k16` skinny GEMM/GLU, and 16× KV-sharing verify attention.
- **Prefill (`m > 16`, `kGlimmerChunk = 2048`, plus `qe_prefill_multi`):**
  - Default QAT-native `W4A8` INT8 TC GEMM & fused `SwiGLU` (`k_fq4_w4a8_128x128`, `mma.m16n8k32.s8.u8`, zero weight repacking; override via `GLIMMER_W4A8=0`).
  - Tensor Core FlashAttention-2 (`k_attn_prefill_d128`, `Br=64, Bc=32`, `mma.m16n8k16`, fused `sigmoid(gate)`).
  - BF16 NVLink prefill all-reduce partials (`k_sandwich_add_norm_bf16`, `GLIMMER_BF16_AR=1`).
- **KV Cache & Tiers 4/5:** `39` rollback-safe `2064`-row SWA-2048 BF16 rings + paged `13` Global NoPE pool in BF16 (default `<=512K` TP2 / `<=128K` TP1) or exact Meta QAT `fractional_q4` g32 (`GLIMMER_KV4=1`, `2.22 GB/GPU` for 1M context on TP2). Tier 4 SWA-safe prefix reuse + active-donor copy; Tier 5 host-RAM + CRC64-verified atomic disk KV archive (`archive.h`), warm system-prompt snapshots, `qe_mem_guard` shedding, and `GLIMMER_ARCHIVE_MIN_TOKENS` / `GLIMMER_DISK_MIN_TOKENS`.
- **Tiers 7, 8, 9, 10:** `qe_watch_stops` / `qe_trim` (Tier 7); `llguidance` grammar masks + multi-draft verify, `tool_choice`, `qe_force`, `qe_ban_tokens`, `qe_logit_bias`, `qe_cut_after`, exact double-LSE `qe_logits_top` (Tier 8); on-demand streaming plain-PyTorch ViT-G/14 vision encoder `server/features/vision_glimmer.py` + `qe_start_mm` with `0 MB` resident VRAM (Tier 9); `src/common/steer.h` activation steering + `qe_capture` with separate unsteered/steered CUDA graphs and `SteerSel`-keyed Tier 4/5 caches (Tier 10).

## Layout

| File | Holds |
|---|---|
| `config.h` | `Config` parsed from `config.json` / `generation_config.json` |
| `kernels.cuh` | `FQ4` pack/GEMV/GLU, BF16 MMA skinny GEMM/GLU, QAT `W4A8` INT8 TC GEMM/GLU (prefill & `M<=32` batch), scaleless embed norm, device P2P barrier + sandwich norm (FP32, BF16, fused W4A8), `D=128` attn prep/dec/GQA-16 MMA/verify/FA2 prefill (BF16 & `Q4-g32`), KV pack/unpack, grammar/bias/LSE, image scatter, Tier 10 steer & capture |
| `dflash.cuh` | DFlash-2 assistant kernels (raw embed, Qwen3 RMSNorm, dynamic 2-tap conv, non-causal ring attn, TP2 P2P merge, bilinear selector, verification & rollback) |
| `archive.h` | Tier 5 host-RAM + async atomic CRC64 disk KV archive, warm system-prompt snapshots, `SteerSel` keying, `qe_mem_guard` pressure shedding |
| `engine.h`, `engine.cu` | `Engine`: sharded safetensors loader, TP1/TP2 NVLink P2P, 32-slot paged pool, graphed decode/batch/DFlash-2, chunked & batched prefill, Tiers 0–10 |
| `capi.cpp` | Full QEngine C API (`server/qe_capi.h` Tiers 0–10) for `libqglimmer.so` |
| `main.cpp` | `glimmer_run` standalone CLI (`--model`, `--devices`, `--draft`, `--draft-block`, `--dump-dir`, `--bench-pf`, `--gen`, `--bench-reps`, `--profile`, `--max-ctx`) |

## Runtime Environment Knobs

| Env Var | Default | Meaning |
|---|---|---|
| `GLIMMER_SLOTS` (`QE_MAX_SEQS`) | `32` | Max concurrent slots (`1..32`) |
| `GLIMMER_POOL_TOKENS` | auto | Total pooled Global NoPE KV tokens across slots |
| `GLIMMER_DRAFT` | unset | Path to DFlash-2 assistant dir (auto-loaded by `Engine` / `libqglimmer.so`) |
| `GLIMMER_DRAFT_B` | `16` (or config) | Speculative block size `2..16` (`8` recommended for general chat, `16` for math/code) |
| `GLIMMER_W4A8` | `1` | `1`: QAT-native `W4A8` INT8 TC prefill (`m>16`); `0`: BF16 cuBLAS prefill; `2`: force W4A8 for all `m` |
| `GLIMMER_BATCH_W4A8_MIN` | `17` | Min batch size `B` to use skinny `M<=32` W4A8 GEMM + BF16 P2P AR |
| `GLIMMER_KV4` | auto | `1`: QAT `fractional_q4` g32 on 13 global NoPE layers; `0`: BF16; unset: auto `>512K` (TP2) / `>128K` (TP1) |
| `GLIMMER_BF16_AR` | `1` | `1`: BF16 NVLink partials during prefill (`m>16`); `0`: FP32 partials |
| `GLIMMER_CHUNK` | `2048` | Prefill chunk size (`64..2048`) |
| `GLIMMER_GRAPH` | `1` | `1`: static CUDA graphs for decode, batched decode & DFlash-2; `0`: eager |
| `GLIMMER_P2P_BAR` | `1` | `1`: device-side NVLink P2P flag barrier; `0`: host barrier fallback |
| `GLIMMER_KV_ARCHIVE_GB` (`QE_KV_ARCHIVE_GB`) | `16` | Host-RAM KV archive budget in GiB (`0` disables) |
| `GLIMMER_ARCHIVE_MIN_TOKENS` / `GLIMMER_DISK_MIN_TOKENS` | `0` | Skip archiving short conversations to RAM / disk below threshold |
| `GLIMMER_PREFIX_SNAP` / `GLIMMER_PREFIX_MB` | `1` / `1024` | Protect shared system-prompt prefix snapshots (up to 32K) past SWA-2048 wrap |
| `GLIMMER_CKPT` / `GLIMMER_CKPT_GB` | `1` / auto (`<=8`) | Host-RAM SWA-only ring checkpoints at system end, message starts (`<\|start\|>`), periodic & tail boundaries, and prompt end |
| `GLIMMER_CKPT_KEEP` / `GLIMMER_ARCH_CKPTS` | `10` / `4` | Max rolling SWA checkpoints per live slot / carried into RAM archive entries |
| `GLIMMER_CKPT_EVERY` / `GLIMMER_TAIL_CKPT` / `GLIMMER_TAIL_STEP` | `8192` / `16384` / `1024` | Periodic & fine-tail SWA checkpoint spacing (tokens) for prompts `> 2048` |
| `QE_VISION_ONDEMAND` | `1` | Stream ViT-G/14 layers from pinned RAM on demand (`0 MB` resident VRAM) |
| `QE_STEER` / `QE_STEER_DIR` / `QE_STEER_DEFAULT` | unset / `off` | Tier 10 activation steering (`add` / `project`, `src/common/steer.h`) |

## Build & Verification

```bash
cmake -B build -G Ninja -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build build --target qglimmer glimmer_run
```

- PyTorch oracles: `tools/glimmer_ref.py --model <dir>` (`--int8-act` for QAT INT8) & `tools/glimmer_verify.py --model <dir>`
- Format tests: `python3 tests/test_glimmer_format.py` (set `QE_GLIMMER_MODEL=<dir>` to include tokenizer-dependent `MuseGlimmerTier` / `LogprobTrack` checks)
- Server format & vision: `server/formats/muse_glimmer.py`, `server/features/vision_glimmer.py`
