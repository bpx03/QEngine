# Theoretical Ceilings: Muse Glimmer 1.5 (30B QAT INT4) on `sarah`

**Date:** 2026-12-20
**Host:** `sarah` — `2 × NVIDIA GeForce RTX 3090 Ti` (24 GiB each, `47.14 GiB` usable VRAM, NV4 NVLink P2P, 400 W limit, `sm_86`)
**Model:** `meta-models/Muse-Glimmer-1.5-30B-INT4` (`fractional_q4` g256) + `Muse-Glimmer-1.5-30B-INT4-assistant` (DFlash-2, `block=16`)

---

## 1. Measured Hardware Ceilings (`sarah`)

| Resource | Per Card | Aggregate (2 Cards) | Source |
|---|---:|---:|---|
| VRAM Bandwidth (D2D copy, 2 × 512 MB) | **904.3 GB/s** | **1,808.6 GB/s** | Measured on `sarah` (`1,008 GB/s` spec) |
| FP16 / BF16 Tensor Core (`8192³`) | **151.6 TFLOPS** | **303.2 TFLOPS** | Measured on `sarah` |
| INT8 Tensor Core (`sm_86`, 2× FP16) | **~303.2 TOPS** | **~606.4 TOPS** | Ampere `mma.m16n8k32.s32.s8` = 2× FP16 rate |
| Usable VRAM | **23.57 GiB** | **47.14 GiB** | `nvidia-smi` free |

---

## 2. Exact Checkpoint Tensor Sizes (Measured from `.safetensors` Headers)

### Target LLM (`Muse-Glimmer-1.5-30B-INT4`, 52 layers, `H=6656`, `I=19968`, `32Q/2KV`, `D=128`, `V=202048`)

| Component | Exact Checkpoint Bytes | Read / Target Step | Notes |
|---|---:|---:|---|
| Attention linears (`q, k, v, gate, o` × 52) | `2.2843 GB` | `2.2843 GB` | Sharded TP2 (`1.142 GB/GPU`) |
| MLP linears (`gate, up, down` × 52) | `10.6907 GB` | `10.6907 GB` | Sharded TP2 (`5.345 GB/GPU`) |
| `lm_head` (`[202048, 6656]`) | `0.6934 GB` | `0.6934 GB` | Sharded TP2 (`0.347 GB/GPU`) |
| Norms (209 × BF16 `[6656]`) | `0.0028 GB` | `0.0028 GB` | Replicated |
| `embed_tokens` (`[202048, 6656]`) | `0.6934 GB` | `~0.000003 GB` | 1 row/tok lookup |
| **Total Read / Step (exact `half2` meta)** | **`14.3647 GB`** | **`13.6712 GB`** | **`6.836 GB/GPU`** |
| *PoC `float2` meta overhead (+4 B / 256-group)* | *`+0.415 GB`* | *`14.086 GB`* | *Eliminated when switching meta to `half2`* |

### DFlash-2 Drafter (`Muse-Glimmer-1.5-30B-INT4-assistant`, 5 layers, `block=16`, `32Q/8KV`, `D=128`)

| Component | Exact Checkpoint Bytes | Notes |
|---|---:|---|
| `fc` (`[6656, 33280]`, 5 tapped layers) | `0.1142 GB` | Runs on `1..16` accepted target rows |
| Attention linears (5 layers, `FQ4` g256) | `0.1757 GB` | Shardable TP2 (`16Q/4KV` per GPU) |
| MLP linears (5 layers, `FQ4` g256) | `1.0280 GB` | Shardable TP2 (`I/2 = 9984` per GPU) |
| Dynamic conv `kernel_projection` (10 × BF16 `[1664, 6656]`) | `0.2220 GB` | Quantizable to INT8 (`0.111 GB`) or sharded TP2 |
| Candidate selector (`hidden_proj` + 2× `[202048, 256]` codebooks) | `0.2103 GB` | Only 16 rows fetched per position (`~0.13 MB/step`) |
| Draft LM head (shares target `lm_head`!) | `0.6934 GB` | Prunable/screenable for draft step |
| **Total Read / Draft Step (full head, BF16 conv)** | **`2.233 GB`** | **`~1.12 GB/GPU` on TP2** |
| **Total Read / Draft Step (pruned 32K head + INT8 conv)** | **`~1.54 GB`** | **`~0.77 GB/GPU` on TP2** |

---

## 3. Practical Speed Ceilings (`2 × RTX 3090 Ti`, `1,808.6 GB/s`, `303.2 TFLOPS` FP16)

### A. Single-User Decode (`c1`, short context)

| Mode | Active GB / Step | Floor Step Time | Expected `a` | Practical Ceiling |
|---|---:|---:|---:|---:|
| **No-spec (TP1, 1 card, `904.3 GB/s`)** | `13.67 GB` | `15.12 ms` | `1.0` | **66.1 tok/s** (`64.2` w/ `float2` meta) |
| **No-spec (TP2, 2 cards, `1,808.6 GB/s`)** | `13.67 GB` | `7.56 ms` | `1.0` | **132.3 tok/s** (`128.4` w/ `float2` meta) |
| **DFlash-2 (`block=16`, TP2, prose)** | `15.90 GB` | `8.79 ms` | `4.0` | **455 tok/s** |
| **DFlash-2 (`block=16`, TP2, reasoning/mixed)** | `15.90 GB` | `8.79 ms` | `5.5` | **626 tok/s** |
| **DFlash-2 (`block=16`, TP2, code)** | `15.90 GB` | `8.79 ms` | `7.5` | **853 tok/s** |

*(KV cache traffic at context $L$: 39 SWA layers = fixed `81.8 MB/step` (2048 rows BF16); 13 Global layers = `13.3 KB/tok` BF16 → `+218 MB` at 16K, `+1.74 GB` at 128K; or `4.16 KB/tok` in QAT `Q4` g32 → `+68 MB` at 16K, `+0.54 GB` at 128K.)*

### B. Prefill (`0.5 × measured peak FLOPs`)

Linear FLOPs/tok = $2 \times 25.164\text{B} = 50.33\text{ GFLOPs/tok}$.
Attention FLOPs/tok (causal mean):
- 39 SWA-2048 layers (cap $L_{\text{swa}} = \min(L/2, 2048)$): $39 \times 4 \times 32 \times 128 \times L_{\text{swa}} = 0.639\text{ MFLOPs} \times L_{\text{swa}}$ (`1.31 GFLOPs/tok` max)
- 13 Global layers: $13 \times 4 \times 32 \times 128 \times (L/2) = 0.1065\text{ MFLOPs} \times L$

| Context $L$ | Mean FLOPs/tok | BF16 Practical Ceiling (`151.6 TFLOPS`) | QAT `W4A8` INT8 Practical Ceiling (`303.2 TOPS` linear + `151.6` attn) |
|---:|---:|---:|---:|
| **4,096** | `52.08 GF` | **2,911 tok/s** | **5,650 tok/s** |
| **16,384** | `53.39 GF` | **2,840 tok/s** | **5,360 tok/s** |
| **32,768** | `55.13 GF` | **2,750 tok/s** | **5,020 tok/s** |
| **131,072** | `65.60 GF` | **2,311 tok/s** | **3,670 tok/s** |

### C. Memory Budget (`47.14 GiB` usable across 2 cards)

- LLM weights (`7.55 GB/GPU` w/ `half2` meta) + DFlash-2 (`~0.95 GB/GPU` TP2) + runtime/scratch (`~0.5 GB/GPU`) = **`~9.0 GB/GPU`**.
- Remaining for KV pool: **`~14.5 GB/GPU`** (`~29.0 GB` total):
  - **BF16 Global KV** (`6.66 KB/tok/GPU`): up to **~2.1M pooled tokens** in VRAM!
  - **QAT `fractional_q4` g32 Global KV** (`2.08 KB/tok/GPU`): up to **~6.9M pooled tokens** in VRAM!
