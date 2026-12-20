# Muse Glimmer 1.5 engine (glimmer): agent notes

Meta Muse Glimmer 1.5 (30B dense VLM text decoder, `fractional_q4` g256 QAT checkpoint `meta-models/Muse-Glimmer-1.5-30B-INT4`)
plus optional **DFlash-2 Assistant** (`meta-models/Muse-Glimmer-1.5-30B-INT4-Assistant`) on 1–2 × NVIDIA GPUs (`sm_86+`),
tensor parallel over Q/KV/gate/o/MLP/lm_head with NVLink P2P device barriers.

## Architecture & Kernels

- **Model:** 52 dense layers (`[SWA-2048 w/ RoPE theta=500K, SWA, SWA, Global w/ NoPE] × 13`), `H = 6656`,
  `I = 22016` (`11008`/GPU on TP2), `32 Q / 2 KV` heads (`head_dim = 128`, GQA 16:1 → `16 Q / 1 KV` per GPU on TP2),
  weightless FP32 QK-RMSNorm + `qk_scale_factor = 3.87`, elementwise sigmoid attention output gate (`gate_proj`),
  4 sandwich RMSNorms with `+1` weight offset (`rms_norm_eps = 1e-5`, `post_norm_eps = 1e-8`), scaleless embed RMSNorm,
  `output_multiplier` + `final_logit_softcapping = 20.0`.
- **Weights (`FQ4`):** Native `uint4` nibbles + exact checkpoint `__half2(scale, offset)` per 256 weights (`7.53 GB/GPU` on TP2, zero re-quantization).
- **Decode (`m = 1`):** Shape-dispatched `uint2` + LOP3 (`0x4B000000`) GEMV/GLU (`~98%` peak HBM BW), zero-stack 512-thread single-pass NVLink P2P `k_sandwich_add_norm`, static CUDA Graph decode with device-side `d_args->pos` and dynamic `active_splits`.
- **DFlash-2 Speculative Decoding (`m = 2..16`):** 5-layer parallel drafter (`src/models/glimmer/dflash.cuh`) with 2-tap group-16 dynamic conv, 2080-slot context KV ring, P2P top-16 + bilinear rank-256 selector, fused Draft+Verify CUDA graph, BF16 Tensor Core `mma.m16n8k16` skinny GEMM (`k_fq4_mma_64r_sk`, fused Gate+Up `k_fq4_mma_glu_32r`), and 16× KV-sharing verify attention (`k_attn_verify_d128`).
- **Prefill (`m > 16`, `kGlimmerChunk = 2048`):**
  - Default QAT-native `W4A8` INT8 Tensor Core GEMM & fused `SwiGLU` (`k_fq4_w4a8_128x128`, `mma.m16n8k32.s8.u8`, 32-col even/odd `Xq` + `ldmatrix.x4`, zero weight repacking, zero spills, up to `231 TOPS` fused GLU; override to BF16 cuBLAS via `GLIMMER_W4A8=0`).
  - Tensor Core FlashAttention-2 (`k_attn_prefill_d128`, `Br=64, Bc=32`, `mma.m16n8k16`, fused `sigmoid(gate)`).
  - BF16 NVLink prefill all-reduce partials (`k_sandwich_add_norm_bf16`, `GLIMMER_BF16_AR=1`).
- **KV Cache:** `39` rollback-safe `2064`-row SWA-2048 BF16 rings + `13` Global NoPE caches in BF16 (default `<=512K` TP2 / `<=128K` TP1) or exact Meta QAT `fractional_q4` g32 (`GLIMMER_KV4=1`, `80 B/head` = `3.2×` smaller → **`2.22 GB/GPU` for 1M context** on TP2).

## Layout

| File | Holds |
|---|---|
| `config.h` | `Config` parsed from `config.json` / `generation_config.json` |
| `kernels.cuh` | `FQ4` pack/GEMV/GLU, BF16 MMA skinny verify GEMM/GLU, QAT `W4A8` INT8 TC prefill GEMM/GLU, scaleless embed norm, device P2P barrier + sandwich norm (FP32 & BF16), `D=128` attn prep/dec/verify/FA2 prefill (BF16 & `Q4-g32`), softcap + argmax/top-K |
| `dflash.cuh` | DFlash-2 assistant kernels (raw embed, Qwen3 RMSNorm, dynamic 2-tap conv, non-causal ring attn, TP2 P2P merge, bilinear selector, verification & rollback) |
| `engine.h`, `engine.cu` | `Engine`: multi-shard safetensors loader, TP1/TP2 NVLink P2P, graphed decode & DFlash-2 spec step, chunked prefill, safe SWA prefix reuse, greedy + top-k/top-p/min-p sampling |
| `capi.cpp` | QEngine C API (`server/qe_capi.h` Tiers 0, 1, 2) for `libqglimmer.so` |
| `main.cpp` | `glimmer_run` standalone CLI (`--draft`, `--draft-block`, `--dump-dir`, `--bench-pf`, `--gen`, `--bench-reps`, `--profile`, `--max-ctx`) |

## Runtime Environment Knobs

| Env Var | Default | Meaning |
|---|---|---|
| `GLIMMER_DRAFT` | unset | Path to DFlash-2 assistant dir (auto-loaded by `Engine` / `libqglimmer.so`) |
| `GLIMMER_DRAFT_B` | `16` (or config) | Speculative block size `2..16` (`8` recommended for general chat, `16` for math/code) |
| `GLIMMER_W4A8` | `1` | `1`: QAT-native `W4A8` INT8 TC prefill (`m>16`); `0`: BF16 cuBLAS prefill; `2`: force W4A8 for all `m` |
| `GLIMMER_KV4` | auto | `1`: QAT `fractional_q4` g32 on 13 global NoPE layers; `0`: BF16; unset: auto `>512K` (TP2) / `>128K` (TP1) |
| `GLIMMER_BF16_AR` | `1` | `1`: BF16 NVLink partials during prefill (`m>16`); `0`: FP32 partials |
| `GLIMMER_CHUNK` | `2048` | Prefill chunk size (`64..2048`) |
| `GLIMMER_GRAPH` | `1` | `1`: static CUDA graphs for decode & DFlash-2 spec step; `0`: eager |
| `GLIMMER_P2P_BAR` | `1` | `1`: device-side NVLink P2P flag barrier; `0`: host barrier fallback |

## Build & Verification

```bash
PATH="/usr/local/cuda-13.5/bin:$PATH" cmake -B build -G Ninja -DCMAKE_CUDA_ARCHITECTURES=86
PATH="/usr/local/cuda-13.5/bin:$PATH" cmake --build build --target qglimmer glimmer_run
```

- PyTorch oracles: `tools/glimmer_ref.py` (`--int8-act` for QAT INT8) & `tools/glimmer_verify.py`
- Optimization benchmarks & ledger: `bench/glimmer_opt/{THEORY.md,PLAN.md,bench_glimmer.py,bench_dflash_panel.py,ledger.jsonl}`
- Server format: `server/formats/muse_glimmer.py` (Muse Spark Open format: `to=self`, `to=commentary`, `to=user`, `<atem:function_calls>`)
