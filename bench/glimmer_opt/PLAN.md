# Muse Glimmer 1.5 Hill-Climb Experiment Log (`PLAN.md`)

**Target Hardware:** `sarah` (`2 × RTX 3090 Ti`, NV4 NVLink P2P, 400 W limit)
**Targets & Constraints:**
- Primary metrics: `c1` decode tok/s (short / 4K / 16K), `4K` and `16K` cold prefill tok/s, startup time.
- Quality gates:
  - Lossless levers: `KL(ref || gpu) <= 1e-4` on both decode (`m=6`) and prefill (`m=16`) oracles, exact greedy token match (or verified near-tie `< 0.02` nats), zero degenerate looping.
  - Lossy / QAT levers (e.g. `W4A8` INT8 activations, `Q4` g32 global KV): explicitly labelled and verified against Meta's QAT recipe + long-context retrieval needles (50% and ~100% context).
- Ground rules: one lever per experiment, median of >=6 decode runs, interleaved `control / candidate / control` A/B where noisy, log every accepted and rejected change.

---

## Experiment Ledger

### Exp 0 — Baseline (`9eddeb3` + profiler/bench harness)
- **Date:** 2026-12-20
- **Config:** TP2 (`2 × RTX 3090 Ti`, NV4 NVLink `p2p=yes`), BF16 KV, `FQ4` g256 (`float2` meta), host barrier AR, scalar BF16 prefill attention, no CUDA graph, no speculative drafting.
- **Metrics (median of 7 reps short/4K, 3 reps 16K):**
  - `short` (pf=128, gen=128): decode **`71.6 tok/s`** (71.6–71.9, **54.1%** of 132.3 ceiling), prefill **`1,436.9 tok/s`**, `load_s = 1.75 s`, `gen_hash = bceb8e7eafd34b1a`
  - `4K` (pf=4096, gen=128): decode **`69.5 tok/s`** (69.4–69.6), prefill **`1,893.6 tok/s`** (**65.0%** of 2,911 BF16 ceiling), `load_s = 1.71 s`, `gen_hash = 93efae015dc144a4`
  - `16K` (pf=16384, gen=64): decode **`66.6 tok/s`** (66.6–66.7), prefill **`1,386.8 tok/s`**, `load_s = 1.70 s`, `gen_hash = ca000080e46c9d67`
- **Oracle Verification:** Decode (`m=6`) `KL = 1.30e-5`, top-1 `13796 ' Paris'`; Prefill (`m=16`) `KL = 5.98e-5`, exact top-5.
- **Stage Profile (4K prefill in 4×1024 chunks + 8 decode steps):**
  - **Prefill chunk (`m=1024`, 568.93 ms wall / ~1,800 tok/s):**
    - `attn_swa(39)`: `119.15 ms` (20.9%) + `attn_glb(13)`: `51.68 ms` (9.1%) = **`170.83 ms` (30.0%)**
    - `ar_attn`: `66.59 ms` (11.7%) + `ar_mlp`: `64.45 ms` (11.3%) = **`131.04 ms` (23.0%)**
    - `mlp_gu`: `121.26 ms` (21.3%), `qkvg`: `57.77 ms` (10.2%), `mlp_down`: `57.13 ms` (10.0%), `o_proj`: `14.64 ms` (2.6%) = `250.80 ms` (44.1%)
    - `attn_prep`: `12.91 ms` (2.3%)
  - **Decode step (`m=1`, 18.18 ms profiled / 13.97 ms unprofiled):**
    - `mlp_gu`: `4.439 ms` (`802 GB/s`), `mlp_down`: `2.643 ms` (`674 GB/s`), `qkvg`: `1.537 ms` (`527 GB/s`), `o_proj`: `0.746 ms` (`509 GB/s`), `lm_head`: `0.480 ms` (`750 GB/s`) = `9.845 ms` GEMV (vs `7.56 ms` floor)
    - `ar_attn`: `2.021 ms` + `ar_mlp`: `2.076 ms` = **`4.097 ms`** (host `HostBarrier` + 2-pass NVLink reads) + **`2.818 ms`** host overhead
    - `attn_swa(39)`: `0.723 ms`, `attn_glb(13)`: `0.316 ms`, `attn_prep`: `0.364 ms`
- **Decision:** Baseline locked. Lever order: (1) single-pass reg-cached AR + device P2P barrier + CUDA graph decode; (2) FQ4 `half2` meta + GEMV & multi-row verify tuning; (3) DFlash-2 `block=16` drafter; (4) Tensor Core FlashAttention-2 prefill + BF16 AR + optional W4A8 TC prefill; (5) Q4 g32 global KV + qualification gates.

### Exp 1a — Single-Pass Register-Cached `float4` `k_sandwich_add_norm` + `k_rmsnorm_plus1`
- **Date:** 2026-12-20
- **Hypothesis:** `k_sandwich_add_norm` was doing scalar reads of `peer_x` (over NVLink) twice and `resid` twice. Caching `<= 7` `float4`s per thread (`H = 6656` -> `1664 float4 / 256 threads <= 7`) cuts NVLink reads in half and removes all redundant residual reads.
- **Metrics (median of 7 reps short/4K, 3 reps 16K):**
  - `short`: decode **`84.1 tok/s`** (`+17.5%`, vs `71.6`), prefill **`1,495.4 tok/s`** (`+4.1%`), `gen_hash = bceb8e7eafd34b1a` (exact match)
  - `4K`: decode **`81.1 tok/s`** (`+16.7%`, vs `69.5`), prefill **`2,106.4 tok/s`** (`+11.2%`, vs `1,893.6`), `gen_hash = 93efae015dc144a4` (exact match)
  - `16K`: decode **`77.1 tok/s`** (`+15.8%`, vs `66.6`), prefill **`1,501.1 tok/s`** (`+8.2%`, vs `1,386.8`), `gen_hash = ca000080e46c9d67` (exact match)
- **Stage Profile Delta:** Prefill `ar_attn + ar_mlp`: `131.04 ms → 67.56 ms` (`1.94×` faster).
- **Oracle Verification:** Decode (`m=6`) `KL = 1.61e-5`, exact top-1; Prefill (`m=16`) `KL = 5.87e-5`, exact top-5.
- **Decision:** **ACCEPTED.** Commit before Exp 1b.

### Exp 1b — Device-Side NVLink P2P Flag Barrier + Static CUDA Graph Decode (`m = 1`)
- **Date:** 2026-12-20
- **Hypothesis:** Eliminating 104 host `HostBarrier` + `cudaEvent` round-trips per step via device-side `st.release.sys` / `ld.acquire.sys` P2P flags (`ld.global.cv.v4.f32` L1-bypass peer reads) and capturing the entire 52-layer `m = 1` decode step (with device-side `d_args->pos` and dynamic `active_splits`) into a single CUDA graph per rank removes host launch overhead and AR latency.
- **Metrics (median of 7 reps short/4K, 3 reps 16K):**
  - `short`: decode **`89.1 tok/s`** (`+5.9%` vs 1a, `+24.4%` vs baseline `71.6`, **67.3%** of 132.3 ceiling), prefill **`1,489.3 tok/s`**, `gen_hash = bceb8e7eafd34b1a` (exact match)
  - `4K`: decode **`85.8 tok/s`** (`+5.8%` vs 1a, `+23.5%` vs baseline `69.5`), prefill **`2,098.1 tok/s`**, `gen_hash = 93efae015dc144a4` (exact match)
  - `16K`: decode **`81.8 tok/s`** (`+6.1%` vs 1a, `+22.8%` vs baseline `66.6`), prefill **`1,499.0 tok/s`**, `gen_hash = ca000080e46c9d67` (exact match)
- **Bottleneck Analysis:** `89.1 tok/s` = `11.22 ms/step`. Current `FQ4` GEMV accounts for `~9.9 ms` (`88%` of step time) vs `7.56 ms` theoretical floor (`509–802 GB/s` vs `904 GB/s` peak). Next lever: FQ4 `half2` meta + GEMV optimization.
- **Oracle Verification:** Decode (`m=6`) `KL = 1.61e-5`, exact top-1; Prefill (`m=16`) `KL = 5.87e-5`, exact top-5.
- **Decision:** **ACCEPTED.** Commit before Lever 2.

### Exp 2 — `FQ4::meta` `float2 → half2` + Wave-Tuned `uint2` + LOP3 Fast-Unpack GEMV/GLU
- **Date:** 2026-12-20
- **Hypothesis:** Microbenchmarking all 5 Glimmer GEMV shapes showed `1 warp/row` had severe wave-tail inefficiency (`qkvg`: 4352 warps = 1.08 waves -> 54% eff) and `I2F` bottleneck. Switching `FQ4::meta` to exact checkpoint `__half2(scale, offset)` (saving 460 MB VRAM and 3% BW, raising ceiling `128.4 → 132.3 tok/s`) + shape-dispatched `uint2` kernels (`hw_u2` for `K<=2048` `o_proj`, `4 warps/row` for `N<=8192` `qkvg`/`mlp_down`, `2 warps/row` for `N>8192` `mlp_gu`/`lm_head`) with LOP3 `0x4B000000` unpack hits `7.70 ms` total GEMV (~98% of peak BW).
- **Metrics (median of 7 reps short/4K, 3 reps 16K):**
  - `short`: decode **`100.2 tok/s`** (`+12.5%` vs 1b, **`+39.9%` vs baseline `71.6`**, **75.7%** of 132.3 ceiling), prefill **`1,490.2 tok/s`**, `gen_hash = bceb8e7eafd34b1a` (exact match)
  - `4K`: decode **`96.3 tok/s`** (`+12.2%` vs 1b, **`+38.6%` vs baseline `69.5`**), prefill **`2,102.2 tok/s`**, `gen_hash = 93efae015dc144a4` (exact match)
  - `16K`: decode **`90.8 tok/s`** (`+11.0%` vs 1b, **`+36.3%` vs baseline `66.6`**), prefill **`1,490.2 tok/s`**, `gen_hash = ca000080e46c9d67` (exact match)
  - Weights VRAM: `7.76 → 7.53 GB/GPU` (`-460 MB` total).
- **Oracle Verification:** Decode (`m=6`) `KL = 1.40e-5`, exact top-1; Prefill (`m=16`) `KL = 5.87e-5`, exact top-5.
- **Decision:** **ACCEPTED.** Commit before Exp 2b (`k_sandwich_add_norm` zero-stack unroll + P2P tight spin) and Lever 3 (DFlash-2).

### Exp 2b — Zero-Stack 512-Thread Unrolled `k_sandwich_add_norm` + Tight P2P Poll
- **Date:** 2026-12-20
- **Hypothesis:** `ptxas` revealed `k_sandwich_add_norm` allocated a `112 bytes` local-memory stack frame for `sreg[7]` due to dynamic indexing, plus `nanosleep(32)` added barrier jitter across 104 barriers/step. Switching to 512 threads/block (`4 float4`/thread, compile-time `#pragma unroll`, 0 bytes stack) + tight `ld.acquire.sys` polling cuts AR + norm latency and boosts NVLink concurrency.
- **Metrics (median of 7 reps short/4K):**
  - `short`: decode **`104.3 tok/s`** (`+4.1%` vs Exp 2, **`+45.7%` vs baseline `71.6`**, **78.8%** of 132.3 ceiling), prefill **`1,495.0 tok/s`**, `gen_hash = bceb8e7eafd34b1a` (exact match)
  - `4K`: decode **`100.3 tok/s`** (`+4.2%` vs Exp 2, **`+44.3%` vs baseline `69.5`**), prefill **`2,111.8 tok/s`**, `gen_hash = 93efae015dc144a4` (exact match)
- **Step Budget Breakdown (`9.59 ms` total at short):** `7.70 ms` GEMV (98% peak BW) + `1.89 ms` all 52 layers of `attn_prep + attn_dec + 104 NVLink P2P ARs + argmax`.
- **Decision:** **ACCEPTED.** Commit and move to Lever 3 (DFlash-2 `block=16` speculative drafter, 4–6× multiplier).

### Exp 3a — DFlash-2 (`block=2..16`) Speculative Drafter + BF16 MMA Skinny Verify GEMM + Fused CUDA Graph
- **Date:** 2026-12-20
- **Implementation:**
  - `src/models/glimmer/dflash.cuh`: raw FQ4 embed gather, Qwen3 RMSNorm, 2-tap group-16 dynamic conv, BF16 MMA skinny GEMM (`conv` & `selector`), Qwen3 QK-norm + RoPE, non-causal split-K attention over 2080-slot context ring, TP2-sharded drafter MLP with double-buffered P2P sum, P2P top-16 merge + bilinear rank-256 candidate selector.
  - `src/models/glimmer/kernels.cuh`: fused FQ4-in-registers → BF16 `mma.m16n8k16` skinny GEMM (`k_fq4_mma_64r_sk`) for `2 <= m <= 16` (`10.66 ms` total across 52 target layers at `m=16`, **6.2× faster than `dequant + cuBLAS` `66.4 ms`**, `0.000000` max error vs BF16 reference).
  - Rollback-safe SWA KV ring (`kv_cap = 2048 + 16 = 2064`) + single fused CUDA graph per GPU executing Draft + Target Verify with zero intermediate host syncs + async context KV injection.
- **Oracle Verification:**
  - Target `m=6` oracle: `KL = 9.69e-6` (improved!), exact top-1; Target `m=16` oracle (exercises new MMA skinny verify + decode attention!): `KL = 6.81e-5`, exact top-5.
  - DFlash-2 PyTorch oracle (Fibonacci coding prompt): **15/15 exact draft token match** on step 0 (`' if n <= 0:\n        return n\n    return fib(n-'`); step 1 accepted **15/15 drafts** (`16` tokens in 1 step).
- **Real Chat-Template Panel (`chat_template.jinja`, `gen=512`, 4 realistic non-repetitive prompts, no-spec = `103.4 tok/s`):**
  - `B = 5` (`k=4`): **`194.0 tok/s`** agg (`reasoning`: `250.1`, `prose`: `190.5`, `python`: `179.0`, `cuda`: `172.8`), `emit=2.85`, `14.68 ms/step`
  - `B = 8` (`k=7`): **`191.1 tok/s`** agg (`reasoning`: `284.2`, `python`: `177.3`, `cuda`: `170.0`, `prose`: `169.7`), `emit=2.96`, `15.44 ms/step` (with `reasoning_effort=low`: `python` **`204.5 tok/s`**, `cuda` **`202.9 tok/s`**)
  - `B = 12` (`k=11`): `184.4 tok/s` agg (`reasoning`: `282.7`), `emit=3.14`, `16.94 ms/step`
  - `B = 16` (`k=15`): `180.4 tok/s` agg (`reasoning`: `278.5`, `math`: **`316.0 tok/s`**, `emit=5.79`), `emit=3.27`, `18.07 ms/step`
  - Synthetic `4K` bench (5-rep median): `B=8` **`370.1 tok/s`**, `B=16` **`478.9 tok/s`** (exact matching `gen_hash = db24396bd1d69a7f`), `4K` prefill `2,067.5 tok/s`.
- **Bottleneck Analysis:** `B=8` takes `15.44 ms/step` and `B=16` takes `18.07 ms/step` vs `9.59 ms` for `B=1` (`+5.85 to +8.48 ms`). Top culprits: (1) `k_attn_dec_d128` reads KV cache `B×` redundantly (`8192` blocks/layer at `B=16`); (2) `k_fq4_mma_64r_sk` runs 260 `cudaMemsetAsync` + `atomicAdd`s and unfused `mlp_gate + mlp_up`; (3) DFlash-2 draft `5` layers + `lm_head` + `ctx_inject`.
- **Decision:** **ACCEPTED.** Commit Exp 3a and optimize `spec_step` latency in Exp 3b.

### Exp 3b — Fused Gate+Up MMA Skinny GEMM (`k_fq4_mma_glu_32r`) + KV-Sharing Verify Attention (`k_attn_verify_d128`)
- **Date:** 2026-12-20
- **Hypothesis:** Eliminating 114 `cudaMemsetAsync` + 114 `atomicAdd` + 57 `silu_mul_bf16` calls via a fused 32-row Gate+Up MMA kernel (`791 GB/s` at `m=8`) and replacing per-token `k_attn_dec_d128` (`8,192` blocks/layer at `B=16`) with a 16× KV-sharing `k_attn_verify_d128` (`512` blocks/layer) cuts verify step latency across short, 4K, and 16K contexts.
- **Metrics:**
  - Real Chat-Template Panel (`gen=512`, `B=8`): agg **`191.1 → 198.7 tok/s`** (`reasoning`: **`284.2 → 297.3 tok/s`**, `python`: `177.3 → 186.4` EXACT, `cuda`: `170.0 → 181.4`), `15.44 → 14.76 ms/step`.
  - `4K` bench (5-rep median): `B=8` **`370.1 → 399.9 tok/s` (`+8.1%`)**, `B=16` **`478.9 → 532.9 tok/s` (`+11.3%`)** (exact `gen_hash = db24396bd1d69a7f`).
  - `16K` bench (3-rep median): `B=16` **`247.7 tok/s`** (`2.73×` vs `90.8 tok/s` no-spec).
- **Oracle Verification:** Decode `m=6` **`KL = 7.47e-6`** (`17.6915` vs `17.6915` exact!), Prefill `m=16` `KL = 5.89e-5`, exact top-5.
- **Decision:** **ACCEPTED.** Commit Exp 3b and move to Lever 4 (Prefill Tensor Core FlashAttention-2 + BF16 AR + W4A8 TC).

### Exp 4a — Tensor Core FlashAttention-2 Prefill (`D = 128`, `mma.m16n8k16`, SWA-2048 + Global + Fused Gate)
- **Date:** 2026-12-20
- **Hypothesis:** Scalar prefill attention was `177.8 ms` (`34.3%`) of 4K prefill and `>50%` of 16K prefill. A register-tiled BF16 Tensor Core FA2 kernel (`Br=64, Bc=32, 4 warps, 27.6 KB smem, 0 spills, 3 blocks/SM`, zero smem for S/P, `max_abs_err = 1.1e-5` vs scalar) cuts attention by 6.7×–8.6×.
- **Metrics (median of 7 reps short/4K, 3 reps 16K):**
  - `4K` prefill: **`2,111.8 → 3,115.5 tok/s` (`+47.5%` vs Exp 2b, `+64.5%` vs baseline `1,893.6`)**!
  - `16K` prefill: **`1,499.0 → 2,897.3 tok/s` (`+93.3%` vs Exp 2b, `+108.9%` vs baseline `1,386.8`)**! `gen_hash = ca000080e46c9d67` (EXACT!)
  - `short`: prefill `1,513.9 tok/s`, decode `104.4 tok/s`, `gen_hash = bceb8e7eafd34b1a` (EXACT!)
- **Stage Profile Delta (`m = 1024` chunk):**
  - `attn_swa(39)`: **`123.93 → 19.59 ms` (`6.33×` faster)**
  - `attn_glb(13)`: **`53.89 → 7.06 ms` (`7.63×` faster)**
  - Remaining prefill breakdown (`362.0 ms`): GEMMs `252.6 ms` (`70%`), `ar_attn + ar_mlp` **`66.7 ms` (`18.5%`)**, `attn_swa+glb` `26.6 ms` (`7.3%`), `attn_prep` `13.0 ms` (`3.6%`).
- **Decision:** **ACCEPTED.** Commit Exp 4a and attack `ar_attn + ar_mlp` (66.7 ms) + dequant amortization in Exp 4b.

### Exp 4b — BF16 NVLink Prefill AR + `chunk=2048` + `sincosf` RoPE + BF16 `mlp_g/u` Output
- **Date:** 2026-12-20
- **Hypothesis:** In Exp 4a (`362 ms/1024`), `ar_attn + ar_mlp` was `66.7 ms` (`18.5%`, streaming FP32 partials over NVLink), dequantization amortized over only `1024` tokens, `mlp_gate`/`mlp_up` cuBLAS wrote FP32 outputs (`127 TFLOPS` vs `144 TFLOPS` BF16 out), and FP64 `sin`/`cos` in `k_attn_prep_d128` spent `13 ms`. Switching prefill (`m > 16`) NVLink partials + `mlp_g/u` outputs to BF16 (`k_sandwich_add_norm_bf16`, `k_silu_mul_bf16_in`), doubling chunk size `1024 → 2048`, and using FP32 `sincosf` in `k_attn_prep_d128` cuts NVLink & dequant overhead by ~2× while preserving FP32 accuracy for `m <= 16`.
- **Metrics (median of 7 reps short/4K, 3 reps 16K):**
  - `4K` prefill: **`3,115.5 → 3,974.5 tok/s` (`+27.6%` vs 4a, `+109.9%` = `2.10×` vs baseline `1,893.6`)** (peak `4,008.1 tok/s`!)
  - `16K` prefill: **`2,897.3 → 3,686.5 tok/s` (`+27.2%` vs 4a, `+165.8%` = `2.66×` vs baseline `1,386.8`)**!
  - `short` (pf=128, gen=128): prefill **`1,513.9 → 1,619.5 tok/s` (`+7.0%`)**, decode **`104.5 tok/s`**, `gen_hash = bceb8e7eafd34b1a` (**EXACT** match to baseline!)
  - Decode (`4K` / `16K`): **`100.6 tok/s`** / **`94.8 tok/s`** (no regression; slightly faster).
- **Oracle & BF16-AR Verification:**
  - Decode `m=6`: `KL = 1.51e-5`, exact top-1; Prefill `m=16`: `KL = 5.97e-5`, exact top-5.
  - Prefill `m=64` (`GLIMMER_BF16_AR=1` vs `0`): `KL = 3.43e-5`, `rmse = 0.0107`, exact top-1 (`293`).
- **Decision:** **ACCEPTED.** Commit Exp 4b. BF16 prefill is now at ~`4,000 tok/s` (`~155 TFLOPS` effective cuBLAS BF16 GEMM = 73% of chunk time). Next: Exp 4c (QAT-native `W4A8` INT8 Tensor Core GEMM for `~2×` prefill compute ceiling).

### Exp 4c — QAT-Native `W4A8` INT8 Tensor Core Prefill (`mma.m16n8k32.s8.u8`) + Fused `SwiGLU` (`GLIMMER_W4A8=1`, default)
- **Date:** 2026-12-20
- **QAT Note (explicitly labelled per skill):** Meta QAT-trained Muse Glimmer 1.5 with `INT4w / INT8a` (`qat_quantization_spec.json`: per-token symmetric INT8 `scale = fp16(max(amax/127, 2^-24))`, `xq = rtne(x/scale).clamp(-127,127)`). Applied for prefill (`m > 16`); decode/verify (`m <= 16`) remains lossless BF16/FP32. Override with `GLIMMER_W4A8=0` for BF16 cuBLAS prefill.
- **Implementation:**
  - `k_quant_x_fq4_eo`: per-token INT8 quantizer writing `xq` in 32-col even/odd split layout + exact per-256-col `x_gsum` (zero extra VRAM, aliased inside `w_scratch`).
  - `k_fq4_w4a8_128x128<OUT_F32, GLU>`: `128×128` CTA (`512` threads = `4×4` warps, `BK=128`, `NST=3`, `75.8 KB` smem, `0` spills, `GRP=16` N-swizzle). Unpacks native untouched `FQ4` nibbles via `1× ldmatrix.x4` + 2 bitwise ops (zero weight repacking!).
  - Fused `SwiGLU` (`GLU=true`): computes 64 gate + 64 up rows per CTA, fuses `silu(g)*u` in registers -> eliminates 9.4 GB/chunk of HBM writes/reads (`mlp_gu` = **`231 TOPS`** incl. `quant_x` + `SwiGLU`!).
- **Verification:**
  - Standalone unit test `[16, 11008, 6656]`: `GEMM_F32` **`max_abs = 0.000000, rmse = 0.000000`**; `GLU_BF16` **`max_rel = 0.003889`** (exact 1-ULP BF16).
  - Meta QAT INT8 comparison (`m=16`): `KL(bf_ref || gpu_w4a8_tp2) = 1.91e-2` (**1.8× tighter than Meta's own TP1 QAT INT8 reference `3.42e-2`** due to TP2 half-row amax on `o_proj`/`mlp_down`!), exact top-1 (`86670 ' CUDA'`).
  - Lossless oracles (`m=6`, `m=16`) unaffected (`KL = 1.51e-5` / `5.97e-5`).
  - Real chat panel (`bench_dflash_panel.py`, `B=8, gen=256`): **`249.6 tok/s`** agg (`reasoning` **`369.5 tok/s`**, `emit=5.43`, EXACT; `python` `212.3 tok/s`, EXACT).
- **Metrics (median of 7 reps short/4K, 3 reps 16K):**
  - `4K` prefill: **`3,974.5 → 5,434.9 tok/s`** (peak `5,498.1`, **`+36.7%` vs 4b, `+187.0%` = `2.87×` vs baseline `1,893.6`**), `gen_hash = d35840e80e1cca7f` (EXACT match to BF16 Exp 4b!).
  - `16K` prefill: **`3,686.5 → 4,889.9 tok/s`** (**`+32.6%` vs 4b, `+252.6%` = `3.53×` vs baseline `1,386.8`**)!
  - `short` (`pf=128`) prefill: **`1,619.5 → 3,883.5 tok/s`** (**`+139.8%` = `2.40×` vs 4b, `2.70×` vs baseline!**), decode **`104.8 tok/s`**, `gen_hash = bceb8e7eafd34b1a` (**EXACT** match to baseline!).
  - `4K` / `16K` decode: **`100.8`** / **`94.9 tok/s`**.
- **Stage Profile (`m = 2048` chunk, `377.9 ms` wall):** `mlp_gu 134.9 ms` (`231 TOPS`), `mlp_down 75.3 ms` (`207 TOPS`), `qkvg 36.1 ms` (`171 TOPS`), `o_proj 16.5 ms` (`176 TOPS`), `ar_attn+ar_mlp 65.8 ms` (~90% NV4 NVLink peak), `attn_swa+glb 42.7 ms`, `attn_prep 3.2 ms`.
- **Decision:** **ACCEPTED.** Default enabled (`GLIMMER_W4A8=1`). Commit Exp 4c and implement Exp 5a (`Q4` g32 global KV cache for 128K–1M contexts).

### Exp 5a — QAT-Native `fractional_q4` (g32) Global NoPE KV Cache (`GLIMMER_KV4=1`, opt-in / auto >512K TP2 or >128K TP1)
- **Date:** 2026-12-20
- **Implementation:** Exact Meta QAT `fractional_q4` g32 along `head_dim=128` (`4` groups/head: `64 B` nibbles + `16 B` `__half2(scale, offset)` = `80 B/head` vs `256 B/head` BF16 = **`3.2×` KV compression**) on the 13 global NoPE layers (`3,7,11,...,51`), keeping 39 SWA-2048 layers BF16. Dedicated `attn_prep_q4_d128`, `attn_dec_q4_d128`, `attn_verify_q4_d128`, and TC FA2 `attn_prefill_q4_d128` kernels (zero impact on BF16 kernels).
- **1M Context Footprint (`--max-ctx 1048576`, TP2):** Loads in `1.97 s` with only **`2.22 GB/GPU`** total KV cache (`39 SWA-2048 + 13 Global Q4-g32`), vs `6.98 GB/GPU` BF16!
- **Accuracy & Oracle Verification:**
  - `m=6` oracle: `KL = 1.07e-3`, `CosSim = 0.999736`, exact top-5 (`17.6982` vs `17.6915 ' Paris'`).
  - `m=16` oracle: `KL = 1.31e-2`, `CosSim = 0.998905`, exact top-5.
  - **`32K` & `128K` long-context A/B:** **100% BIT-EXACT `gen_hash` match** to BF16 across all 64 generated tokens at BOTH `32K` (`a0227a697dbfccb0`) and `128K` (`70650c6cbddbaa43`)!
- **Speed A/B (TP2, W4A8 prefill, no-spec):**
  - `32K` (`32,768` pf, `64` gen, 3 reps): BF16 **`4,411.0 tok/s` pf / `88.7 tok/s` dec** vs `Q4-g32` `3,963.7 tok/s` pf / `83.1 tok/s` dec.
  - `128K` (`131,072` pf, `64` gen, 2 reps): BF16 **`2,779.4 tok/s` pf / `62.8 tok/s` dec** vs `Q4-g32` `2,121.9 tok/s` pf / `52.9 tok/s` dec.
- **Finding (why BF16 is faster on TP2 even at 128K):** Because Glimmer uses 16:1 GQA (`nkv_l = 1` KV head/GPU), 128K BF16 global KV is only `872 MB/GPU` and enjoys 16× L2 reuse across the 16 Q heads; per-head Q4 dequant adds ALU overhead on `k_attn_dec_q4_d128` and `k_attn_prefill_q4_d128`.
- **Decision:** **ACCEPTED as opt-in (`GLIMMER_KV4=1`) / auto-enabled for extreme contexts (`>512K` TP2, `>128K` TP1)** for 3.2× KV memory savings (`2.22 GB/GPU` at 1M!), while keeping BF16 global KV default at `<=512K` TP2 for maximum speed (`62.8 tok/s` decode + `2,779 tok/s` prefill at 128K).

### Exp 5b — Final Qualification Gates (`libqglimmer.so` CAPI, Long-Context Retrieval, Prefix Cache, Regression Suite)
- **Date:** 2026-12-20
- **Needle-in-a-Haystack Retrieval (3 random 6-digit passkeys at 10% / 50% / 95% depth, via `libqglimmer.so` `qe_create`/`qe_start3`/`qe_spec_step`):**
  - `36.7K` tokens (BF16 KV + W4A8): **`3/3` exact passkeys** (`4,308.8 tok/s` prefill, `85.9 tok/s` decode), prefix cache hit `36,817/36,824` in `21.9 ms`.
  - `36.7K` tokens (`Q4-g32` KV `0.12 GB/GPU` + W4A8 + DFlash-2 `B=8`): **`3/3` exact passkeys** (`3,865.8 tok/s` prefill, **`202.7 tok/s` decode**), prefix cache hit `36,815/36,822` in `22.0 ms`.
  - `150.2K` tokens (`Q4-g32` KV `0.36 GB/GPU` + W4A8 + DFlash-2 `B=8`): **`3/3` exact passkeys** (`1,951.3 tok/s` prefill, **`90.8 tok/s` decode**), prefix cache hit `150,305/150,311` in `45.7 ms`.
- **Regression Suite:** `test_glimmer_format.py`, `test_toolcall_parse.py`, `test_parser_chunks.py` (`31,128` chunkings, `0` failed), `test_sched.py` — ALL PASS.

---

## Final Summary (Baseline → Final on `2 × RTX 3090 Ti` NVLink)

| Metric | Baseline (Exp 0) | Final (`glimmer-poc`) | Speedup | Hardware Ceiling Context |
|---|---:|---:|---:|---|
| **Short decode (no-spec)** | `71.6 tok/s` | **`104.8 tok/s`** | **`+46.4%`** | **79.2%** of `132.3` BW ceiling (`7.70 ms` GEMV = 98.2% peak BW) |
| **4K decode (no-spec)** | `69.5 tok/s` | **`100.8 tok/s`** | **`+45.0%`** | Static CUDA graph + device NVLink P2P barrier |
| **16K decode (no-spec)** | `66.6 tok/s` | **`94.9 tok/s`** | **`+42.5%`** | 16:1 GQA L2-cached BF16 KV |
| **Real chat decode (`DFlash-2 B=8`)** | `71.6 tok/s` | **`249.6 tok/s`** agg (reasoning **`369.5`**) | **`3.5× – 5.2×`** | Fused Draft+Verify graph (`14.65 ms/step`), `15/15` PyTorch match |
| **4K bench decode (`DFlash-2 B=16`)** | `69.5 tok/s` | **`532.9 tok/s`** | **`7.67×`** | Fused GLU MMA verify + 16× KV-sharing verify attention |
| **Short prefill (`pf=128`)** | `1,436.9 tok/s` | **`3,883.5 tok/s`** | **`2.70×`** | Exact `gen_hash` (`bceb8e7eafd34b1a`) |
| **4K cold prefill (`W4A8` QAT / BF16)** | `1,893.6 tok/s` | **`5,434.9`** / `3,974.5 tok/s` | **`2.87×`** / `2.10×` | Zero-repack `W4A8` INT8 TC (`231 TOPS` fused GLU) + TC FA2 + BF16 AR |
| **16K cold prefill (`W4A8` QAT / BF16)** | `1,386.8 tok/s` | **`4,889.9`** / `3,686.5 tok/s` | **`3.53×`** / `2.66×` | TC FA2 (`6.7×` faster attn) + ~90% NV4 NVLink peak |
| **128K cold prefill / decode (BF16)** | — | **`2,779.4` / `62.8 tok/s`** | — | `90.8 tok/s` decode at `150.2K` w/ `DFlash-2 B=8` + `Q4-g32` KV |
| **1M context KV footprint (`Q4-g32`)** | — | **`2.22 GB/GPU`** | **`3.2×`** smaller | Fits full `1,048,576` context on `2 × RTX 3090 Ti` (`1.97 s` load) |
| **Model load time** | `1.75 s` | **`1.72 – 1.97 s`** (`+0.20 s` DFlash-2) | — | Weights `7.53 GB/GPU` (`-460 MB` via `__half2` meta) |






---

## Tier 3 & Tier 4 Concurrency Hill-Climb (`C = 1..32`, Exp 6a – Exp 6h)

### Hardware Concurrency Ceilings (`2 × RTX 3090 Ti` NVLink, `sm_86`, TP2)
- **Weights/step/GPU:** `7.53 GB` → `8.33 ms` @ `904 GB/s` sustained HBM BW.
- **KV cache/step/GPU (`nq_l = 16`, `nkv_l = 1`, GQA-16, `512 B/row` BF16):**
  - `C = 32, ctx = 256`: `32 × 52 × 256 × 512 B = 213 MB` → **`0.24 ms`** HBM BW ceiling.
  - `C = 32, ctx = 4096`: `32 × (39 × 2048 + 13 × 4096) × 512 B = 2.13 GB` → **`2.36 ms`** HBM BW ceiling.
- **Tensor Core Compute (`1,116 GFLOPs` at `C = 32`):**
  - Consumer `sm_86` BF16-FP32 TC (`mma.m16n8k16.f32.bf16`): **`~71 TFLOPS`** (50% crippled vs FP16-acc) → **`15.72 ms`** compute wall at `C = 32` (crossover `m ≈ 21.5`)!
  - Consumer `sm_86` INT8 TC (`mma.m16n8k32.s32.s8.u8`): **`310 TOPS`** (un-crippled, 4.3× faster) → **`3.60 ms`** compute floor (crossover `m ≈ 85`), keeping `C = 32` strictly BW-bound!
- **NVLink AllReduce (`104×/step`, `H = 6656`):** `88.6 MB` in FP32 (`1.97 ms` wire) → **`44.3 MB`** in BF16 (`0.98 ms` wire).

### Exp 6-base — Single-Slot Live HTTP Multi-Tenant Baseline (`num_slots = 1`)
- **Measured (`server/app.py`, `max_tokens = 192`, distinct prompts):**
  - `nospec`: `C=1` `103.8 tok/s` (TTFT `48 ms`), `C=2` `103.3` (`981 ms`), `C=4` `103.0` (`2,856 ms`), `C=8` `102.7 tok/s` (TTFT p50 `6,492 ms`, max `11,916 ms`, e2e max `13.72 s`).
  - `dflash2_b8`: `C=1` `184.3 tok/s` (TTFT `34 ms`), `C=2` `228.5` (`563 ms`), `C=4` `232.8` (`1,630 ms`), `C=8` `212.0 tok/s` (TTFT p50 `3,218 ms`, max `5,739 ms`, e2e max `6.65 s`).

### Exp 6a — 32-Slot Paged Global KV Pool + Tier 3 Continuous Batching (CUDA Graphs) + Tier 4 Prefix Cache & Donor Copy (`926ba38`)
- **Implementation:**
  - `kMaxSlots = 32`, `kKvPageSize = 64`, auto-sized paged Global NoPE KV pool (`1,048,576` pooled tokens in `8.30 GB/GPU` BF16 or `3.50 GB/GPU` Q4-g32, alongside 32 SWA-2048 circular rings + DFlash-2).
  - Exported all Tier 1, 2, 3 (`qe_set_concurrent`, `qe_resume`, `qe_step_batch`), Tier 4 (`qe_probe_cached`, `qe_set_prio`, `qe_num_pinned`, `qe_last_copied`, `qe_last_from_archive`), and Tier 6 (`qe_slot_info`, `qe_archive_info`, `qe_pool_counters`) CAPI symbols.
  - Lazy per-`(B, mode)` static CUDA graphs (`B = 1..32`, greedy & top-64 sampled); fixed `k_topk_rows_pass1` `vals[8]→vals[32]` to cover full `101,376` vocab/GPU, and fixed `Engine::release` to preserve `set_prio`.
  - SWA-safe `safe_lcp` (`ring_lo <= need_lo`) + cross-slot active-donor GPU prefix copy (`k_copy_kv_pages_bf16/q4` + SWA ring D2D copy).
- **Verification:** `C=8` (8/8) and `C=32` (24/24 greedy + 8/8 sampled) bit-exact isolation across `>2048` SWA boundary; Tier 4 active-donor copy (`600` & `2150` tok) 6/6 exact; SWA wrap guard PASS; small-pool eviction & `NO_ROOM` PASS; zero single-slot regression (`107.0 tok/s` short, `5,482 tok/s` 4K pf).
- **CAPI Baseline (`bench_glimmer_batch_capi.py`, median of 40 steps):**
  - `ctx = 256`: `C=1` `105.7` (`9.46 ms`), `C=2` `184.1` (`10.83 ms`), `C=4` `362.7` (`11.04 ms`), `C=8` `685.6` (`11.67 ms`), `C=16` `1,137.1` (`14.07 ms`), `C=32` **`1,420.8 tok/s`** (`22.50 ms`, `44.4 tok/s/user`).
  - `ctx = 4096`: `C=1` `100.8` (`9.91 ms`), `C=2` `168.7` (`11.85 ms`), `C=4` `311.5` (`12.84 ms`), `C=8` `527.4` (`15.16 ms`), `C=16` `767.8` (`20.80 ms`), `C=32` **`900.0 tok/s`** (`35.54 ms`, `28.1 tok/s/user`).
- **Stage Profile (`C = 32, ctx = 4096`, `35.90 ms` GPU sum):** `attn_swa+glb 14.35 ms (40%)`, `mlp_gu 9.23 ms (26%)`, `mlp_down 4.28 ms (12%)`, `qkvg+o_proj+lm_head 4.58 ms (13%)`, `ar_attn+ar_mlp 3.08 ms (9%)`.
- **Decision:** **ACCEPTED** (`926ba38`).

### Exp 6b — Scalar GQA-8 Shared-KV Batched Decode Attention (*REJECTED*)
- **Hypothesis & Result:** Assumed GQA-8 (`nq_l == nkv_l * 8`), wrote scalar shared-KV kernel. Result: `35.54 → 35.20 ms` (neutral at `C=32`, regressed at `C=8/16`). Later discovered via `config.json` that Glimmer is **GQA-16** (`num_key_value_heads = 2`, `nkv_l = 1`), so the kernel path wasn't even optimal for the real head geometry. **REJECTED & REVERTED.**

### Exp 6c-carveout — 100 KB SMEM Carveout on BF16 MMA `NT=4` (*REJECTED*)
- **Hypothesis & Result:** `cuobjdump` showed `SHARED: 25600 B > 24576 B` on `k_fq4_mma_glu_32r<4>` / `k_fq4_mma_64r_sk<4>`. Setting `cudaFuncAttributePreferredSharedMemoryCarveout = 100` yielded `22.50 → 22.56 ms` (neutral — Ampere already auto-carved SMEM; the real wall at `C=32` was consumer `sm_86`'s `71 TFLOPS` BF16-FP32 TC limit, where we were already at 91% of hardware peak!). **REJECTED & REVERTED.**

### Exp 6c — Skinny `M <= 32` QAT-Native `W4A8` INT8 TC GEMM + Fused `SwiGLU` (`b5098e4`)
- **Implementation:** `k_fq4_w4a8_32<OUT_F32, GLU>` (`128` threads, `BM=32`, `NST=3` pipelined `cp.async` + `ldmatrix` + `mma.m16n8k32.s8.u8`, `310 TOPS` un-crippled INT8 TC on `sm_86`) for `B >= 17` (`GLIMMER_BATCH_W4A8_MIN=17`, leaving `B <= 16` on lossless BF16 MMA which is faster below the crossover).
  - Sub-variant `Exp 6c-v3` (`BN=64` GLU + `SPLIT_K=2..4` FP32 `atomicAdd`) regressed (`19.53 → 19.68 ms` @ 256, `31.72 → 32.14 ms` @ 4K) → **REJECTED**; kept `BN=128` GLU + `BN=64` non-GLU (`sk=1`).
- **Verification:** `compute-sanitizer --tool racecheck`: **0 hazards, 0 errors, 0 warnings**; 32/32 bit-exact slot consistency with deterministic prefill.
- **Metrics (`C = 32`):**
  - `ctx = 256`: `22.50 → 19.53 ms` (**`1,420.8 → 1,638.4 tok/s`, `+15.3%`**, `51.2 tok/s/user`).
  - `ctx = 4096`: `35.54 → 31.72 ms` (**`900.0 → 1,009.3 tok/s`, `+12.1%`**, `31.5 tok/s/user`).
- **Decision:** **ACCEPTED** (`b5098e4`).

### Exp 6d — BF16 P2P AllReduce in Batched Decode (`0653d79`)
- **Implementation:** Added device-side P2P barrier to `k_sandwich_add_norm_bf16` and routed `o_proj`/`mlp_down` at `B >= 17` through `fq4_w4a8_32_gemm_bf16`, halving 104× NVLink payload from `88.6 → 44.3 MB` at `C = 32`.
- **Verification:** 32/32 bit-exact output match.
- **Metrics (`C = 32`):**
  - `ctx = 256`: `19.53 → 17.91 ms` (**`-1.62 ms`, `1,638.4 → 1,788.3 tok/s`, `+9.1%`**, `55.9 tok/s/user`).
  - `ctx = 4096`: `31.72 → 30.27 ms` (**`-1.45 ms`, `1,009.3 → 1,057.2 tok/s`, `+4.7%`**, `33.0 tok/s/user`).
- **Decision:** **ACCEPTED** (`0653d79`).

### Exp 6e — GQA-16 Tensor Core (`mma_m16n8k16`) Shared-KV Batched Decode Attention (`20e9208`)
- **Root-Cause Breakthrough:** `config.json` confirmed `num_key_value_heads = 2` (`nkv_l = 1`, `nq_l = 16` → **16:1 GQA**). All 16 Q heads fill `M = 16` of `mma_m16n8k16` at 100% tile utilization with **16× less KV HBM traffic** (`34.1 GB → 2.13 GB` at `C=32, 4K`), zero `warp_sum` shuffles, 16× fewer softmax rescales, overlapped softmax + V HBM loads, and **`REG:125 STACK:0 LOCAL:0`** (`22.3 KB` SMEM).
- **Verification:** `C=8` (8/8) and `C=32` (24/24 greedy + 8/8 sampled) bit-exact isolation PASS.
- **Metrics (40-step median, `attn_swa+glb` dropped `14.35 → 3.75 ms` = `3.83×`!):**
  - `ctx = 256, C = 32`: `17.91 → 16.88 ms` (**`1,788.3 → 1,896.2 tok/s`, `+6.0%`**, `59.3 tok/s/user`).
  - `ctx = 4096, C = 8`: `15.15 → 12.78 ms` (**`527.3 → 625.9 tok/s`, `+18.7%`**, `78.2 tok/s/user`).
  - `ctx = 4096, C = 16`: `20.72 → 15.23 ms` (**`771.8 → 1,047.4 tok/s`, `+35.7%`**, `65.5 tok/s/user`).
  - `ctx = 4096, C = 32`: `30.27 → 19.60 ms` (**`-10.67 ms`, `1,057.2 → 1,632.0 tok/s`, `+54.4%`**, `51.0 tok/s/user`).
  - 4K-vs-256 attention delta at `C=32` is now **`2.72 ms`** (78% of the `2.12 ms` HBM BW ceiling!).
- **Decision:** **ACCEPTED** (`20e9208`).

### Exp 6f — 64-Thread `BN=32` W4A8 GEMM (`k_fq4_w4a8_32x32`) (*REJECTED*)
- **Hypothesis & Result:** Doubling CTAs (`104 → 208` for `mlp_down`/`o_proj`, `72 → 144` for `qkvg`) via 2-warp `BN=32` regressed (`16.88 → 17.16 ms` @ 256, `19.60 → 19.92 ms` @ 4K) due to 2× `sA` re-reads and lower per-CTA warp latency hiding. **REJECTED & REVERTED.**

### Exp 6g — `qe_prefill_multi` Batched Prefill + Q4-g32 GQA-16 MMA Decode Attention (`6a8ec25`)
- **Implementation:**
  - `qe_prefill_multi`: packs up to `2048` tokens from `n` concurrent prefilling prompts into one W4A8 prefill batch (reusing verified FA2 `attn_prefill_d128` per segment, automatically invoked by `server/core/generator.py`).
  - `k_attn_dec_gqa16_mma_q4` (`REG:125 STACK:0`): brings the same 4× GQA-16 Tensor Core decode attention speedup to `GLIMMER_KV4=1` (`1,606.7 tok/s` at `C=32, ctx=4096` in just `3.50 GB/GPU` KV for 1M pooled tokens!).
- **Verification:** `12/12` exact 12-token match vs serial prefill.
- **Burst Prefill Metrics (32 simultaneous prompts):**
  - `32 ×  64` (`2,048` tok): `875.4 → 358.0 ms` (**`2,340 → 5,721 tok/s`, `2.45×`**).
  - `32 × 128` (`4,096` tok): `1,001.7 → 704.6 ms` (**`4,089 → 5,813 tok/s`, `1.42×`**).
  - `32 × 256` (`8,192` tok): `1,733.2 → 1,407.6 ms` (**`4,727 → 5,820 tok/s`, `1.23×`**).
- **Decision:** **ACCEPTED** (`6a8ec25`).

### Exp 6h — Fused BF16 P2P Sandwich AR + W4A8 EO-Quant (`k_sandwich_add_norm_bf16_w4a8`, `2249c57`)
- **Implementation:** Fused `k_quant_x_fq4_eo` directly into `k_sandwich_add_norm_bf16` (16 warps × 2 passes = 26 groups of 256, emitting `w4a8_xq`/`x_sc`/`x_gsum` straight from registers), eliminating `103` kernel launches and ~88 MB of `xn` HBM/L2 round-trips per step at `B >= 17`.
- **Verification:** 32/32 bit-exact output match.
- **Final CAPI Steady-State Concurrency Sweep (`bench_glimmer_batch_capi.py`, 40-step median):**
  - `ctx = 256` (greedy): `C=1` `105.7`, `C=2` `183.2`, `C=4` `362.1`, `C=8` `680.2`, `C=16` `1,162.7` (`13.78 ms`), **`C=32` `1,916.3 tok/s` (`16.70 ms`, `59.9 tok/s/user`)** (`1,875.7 tok/s` sampled `temp=0.7`).
  - `ctx = 4096` (greedy): `C=1` `100.4`, `C=2` `176.7`, `C=4` `343.3`, `C=8` `627.4`, `C=16` `1,046.2` (`15.27 ms`), **`C=32` `1,642.5 tok/s` (`19.49 ms`, `51.3 tok/s/user`)**.
- **Decision:** **ACCEPTED** (`2249c57`).

### Final Live HTTP Multi-Tenant Summary (`server/app.py`, `max_tokens = 192`, `2 × RTX 3090 Ti`)

| Workload | `C = 1` | `C = 2` | `C = 4` | `C = 8` | `C = 16` | **`C = 32`** |
|---|---:|---:|---:|---:|---:|---:|
| **`nospec` BEFORE (`num_slots=1`)** | `103.8` (`48ms`) | `103.3` (`981ms`) | `103.0` (`2856ms`) | `102.7` (`6492ms`) | ~103 *(queued)* | ~103 *(queued)* |
| **`nospec` AFTER (`num_slots=32`)** | **`103.0`** (`64ms`) | **`174.8`** (`122ms`) | **`318.8`** (`202ms`) | **`606.6`** (`170ms`) | **`971.8`** (`189ms`) | **`1,477.3 tok/s`** (`384ms` TTFT, `54.8`/user, `3.96s` e2e) |
| **`dflash2_b8` AFTER (`slots=32`)** | **`219.5` e2e / `232.8` gen** (`54ms`) | **`175.0`** (`113ms`) | **`326.5`** (`128ms`) | **`605.0`** (`173ms`) | **`966.8`** (`196ms`) | **`1,521.5 tok/s`** (`350ms` TTFT, `55.0`/user, `3.93s` e2e) |
| **`tier4_shared_1k` (`in~1587`, `50.8K` tot)** | **`99.8`** (`76ms` vs `391ms` cold) | — | **`291.1`** (`445ms`) | **`579.9`** (`258ms`) | **`896.0`** (`395ms`) | **`1,223.2 tok/s`** (`686ms` TTFT vs ~9.5s cold, `47.7`/user) |


---

## Phase A: Tier 7 (Stops) + Tier 8 (Grammar, Tool-Choice, Force, Ban, Logit Bias, Cut-After, Logprobs) + `qe_warmup`

**Goal:** Full Tier 7 + Tier 8 + `qe_warmup` feature parity with QEngine's Qwen4 engine, with **zero speed regression** on the unconstrained `C=1..32` CUDA-graphed fast path.

### Implemented
- **GPU Kernels (`src/models/glimmer/kernels.cuh` Section 16):**
  - `apply_mask_row`: per-row uint32 bitmask masking (`-FLT_MAX` for disallowed tokens).
  - `apply_sparse_bias_ban`: sparse per-token logit bias and `-100` ban (respecting grammar masks-win precedence).
  - `logits_lse_rows`: exact `double`-precision per-row log-sum-exp over local TP vocab shard for batched logprobs.
- **Engine & C API (`src/models/glimmer/engine.h`, `engine.cu`, `capi.cpp`):**
  - **Tier 1 optional:** `qe_warmup` (pre-captures `B = 1, 2, 4, 8, 16, 32` greedy/sampling CUDA graphs in `~0.30s` with clean post-warmup state), `qe_set_ignore_eos`, `qe_set_no_lookup`, `qe_set_lookahead`.
  - **Tier 7 (`stops`):** `qe_watch_stops`, `qe_set_no_ahead`, `qe_drafts`, SWA-2048-safe `qe_trim` (exact prefix rollback + reuse on follow-up turns).
  - **Tier 8 (`grammar` + `logprobs` + optional singles):** `qe_mask_buffer`, `qe_spec_io` (constrained multi-draft verify `1..8` rows/step via `qe_spec_step` -> `spec_step_out`), `qe_constrain`/`qe_constrained`, `qe_force` (keeps slot in `step_batch` graphs), `qe_ban_tokens` (up to 7 static bans), `qe_logit_bias` (boosts, `-100` bans, invalid input refusal, masks-win precedence), `qe_cut_after`, `qe_logits_capture`/`qe_logits_read`, and `qe_logits_batched`/`qe_logits_top` (exact double LSE across TP2 shards, `FLASH_LP_CHECK=1` verified).
  - **Zero-regression gating:** `decode_batch_step` keeps its static `batch_graph[B][mode]` completely untouched when `!any_special`; solo DFlash-2 automatically yields when any Tier 7/8 modifier is active on the slot.
- **Server Muse Glimmer Format Support (`server/formats/muse_glimmer.py`, `server/core/job.py`, `server/core/generator.py`):**
  - Added `MuseGlimmerTier` + `MuseGlimmerToolMatcher` for `tool_choice` (`none`, `required`, and named tool calls) matching Glimmer's `to=<name><|message|><atem:function_calls>` header syntax.
  - Added `stop_spans`, `answer_start`, and `LogprobTrack` so client `stop` sequences and OpenAI `logprobs.content` apply strictly to user-facing content bodies (never firing inside `to=self` reasoning or tool-call blocks).

### Verification & Regression Results
- **Direct C API (`9/9` PASS):** all Tier 1–4, 6–8 cap groups detected (`bias_mode="full"`), `qe_warmup(3)` in `0.30s`, grammar masks + multi-draft verify (greedy & sampled), `logit_bias` boost/ban/refusal/masks-win, `qe_ban_tokens`, `qe_force` inside `C=4 step_batch`, `qe_cut_after`, `qe_logits_top` vs full-row `logsumexp` (`max |diff| = 3.55e-15`), `qe_trim` prefix reuse (`44/48` tokens).
- **Live HTTP `server/app.py` with `FLASH_LP_CHECK=1` (ALL PASS):**
  - Strict `response_format: json_schema` solo + concurrent `C=8` mixed batch (4 JSON schema + 4 plain).
  - `tool_choice: "none"`, `tool_choice: "required"`, and named `tool_choice` (`get_time`).
  - `logit_bias` (`-100` ban and `+30` boost).
  - `logprobs: true, top_logprobs: 5` under `C=4` concurrent batch (`0` `FLASH_LP_CHECK` mismatches, `max |diff| = 3.55e-15`).
  - `stop: ["5"]` cleanly ignored `to=self` reasoning and cut content at `'1, 2, 3, 4,'`.
- **Unit tests:** `test_glimmer_format.py` (extended with `stop_spans`, `LogprobTrack`, `MuseGlimmerTier`), `test_toolcall_parse.py`, `test_parser_chunks.py` (`31,128` chunkings), `test_sched.py` — all PASS.
- **Zero speed regression (`bench_glimmer_batch_capi.py`, `2 × RTX 3090 Ti` BF16 Global KV):**
  - `C=1 ctx=256`: `105.5 tok/s` (`9.48 ms`) | `C=32 ctx=256`: **`1,912.5 tok/s`** (`16.73 ms`, baseline `1,916.3`)
  - `C=1 ctx=4096`: `100.7 tok/s` (`9.91 ms`) | `C=32 ctx=4096`: **`1,644.2 tok/s`** (`19.46 ms`, baseline `1,642.5`)


---

## Phase B: Tier 5 (Host-RAM + Disk KV Archive) & Short/Long Warm/Cold Caching

**Goal:** Full Tier 5 RAM + disk KV archive parity with QEngine's Qwen4 engine, plus short/long conversation warm/cold caching (`archive_min_tokens`, `disk_min_tokens`, warm system-prompt prefix snapshots past SWA-2048 wrap, `qe_mem_guard` host pressure shedding, and async atomic disk persistence with CRC64 verification), with **zero speed regression**.

### Implemented
- **GPU Paged Global KV Gather/Scatter (`src/models/glimmer/kernels.cuh` Section 17):**
  - `pack_global_kv_bf16` & `pack_global_kv_q4`: 128-bit vectorized `uint4` pack/unpack between paged Global NoPE KV (`d_page_table`) and the already-allocated `w_scratch` GPU buffer (**zero extra VRAM**), paired with a lazy `64 MB` pinned DMA staging buffer per GPU (`h_arch_stage`) for full PCIe 4.0 transfer speed into reclaimable pageable host RAM (`malloc_trim(0)` on Linux).
- **Archive & Prefix Manager (`src/models/glimmer/archive.h`):**
  - **Host-RAM Archive (`GLIMMER_KV_ARCHIVE_GB` / `QE_KV_ARCHIVE_GB`, default 16 GiB capped by host `MemAvailable`):** stores exact per-GPU SWA-2048 ring + paged Global KV, supersedes older turns of the same `conv_id` without clobbering diverging conversations sharing a prefix, and automatically backs up idle VRAM slots before eviction/overwrite.
  - **Short vs. Long Filtering (`GLIMMER_ARCHIVE_MIN_TOKENS` / `QE_ARCHIVE_MIN_TOKENS` / `FLASH_ARCHIVE_MIN_TOKENS`, `GLIMMER_DISK_MIN_TOKENS` / `QE_DISK_MIN_TOKENS` / `FLASH_DISK_MIN_TOKENS`):** prevents short one-shot bursts from polluting or evicting long multi-turn conversations in RAM or on disk.
  - **Warm System-Prompt Prefix Snapshots (`GLIMMER_PREFIX_SNAP=1`, `GLIMMER_PREFIX_MB=512`):** automatically snapshots shared system prompts (`256 <= hint <= 2048`) once on first cold prefill crossing `hint` into a protected warm cache so short bursts and new sessions keep instant prefix hits even after long conversations wrap past SWA-2048.
  - **Host Memory Pressure Guard (`src/common/memory_host.h`):** `qe_mem_guard` / `qe_mem_pressure` dynamically shed lowest-priority / oldest LRU RAM entries (spilling eligible entries to disk first) whenever `MemAvailable` drops below `QE_MEM_MARGIN_GB`.
  - **Cold Disk KV Cache (`--disk-cache DIR --disk-cache-gb GB --disk-eager`):** dedicated background writer thread with atomic `.tmp -> .kv` writes, model+KV-format (`bf16` vs `q4-g32`) 64-bit fingerprinting, CRC64 payload verification on load (auto-removing corrupt files with clean fallback), startup directory scan, LRU budget eviction, and synchronous `qe_persist` / `qe_disk_flush`.
- **Engine, C API & Server Profile (`engine.h`, `engine.cu`, `capi.cpp`, `server/model_profile.py`, `server/core/generator.py`):**
  - Exported `qe_archive_more`, `qe_mem_guard`, `qe_mem_pressure`, `qe_persist`, `qe_num_archives`, `qe_num_disk_archives`, `qe_disk_flush`, `qe_conv_list`, real `qe_archive_info`, and `qe_last_from_archive`.
  - Enabled `--disk-cache`, `--disk-cache-gb`, `--persist-idle`, `--disk-eager`, `QE_DISK_CACHE`, `QE_KV_ARCHIVE_GB`, `QE_MAX_SEQS`, and `SEATS_MAX[GLIMMER] = 32` in `model_profile.py` and `bg_rearm_after_reply` in `generator.py`.

### Verification & Regression Results
- **Direct C API Parity (BF16 & Q4-g32 Global KV, `>2,550` tokens crossing SWA-2048 wrap):**
  - RAM archive -> concurrent VRAM eviction -> restore: **100% bit-exact** tokens (`cold=614ms -> ram=142ms` incl. 12 decode steps).
  - `qe_persist` -> full engine destroy & recreate -> cold disk restore: **100% bit-exact** tokens; Q4-g32 cleanly ignored BF16 `.kv` files via fingerprint; corrupt `.kv` caught via CRC64, unlinked, and fell back cleanly.
  - `qe_mem_guard` (`QE_MEMAVAIL_GB=@file`): shed `65.6 MB` immediately under simulated pressure.
- **Live HTTP Short-vs-Long Workload (`GLIMMER_SLOTS=4`, `GLIMMER_ARCHIVE_MIN_TOKENS=3000`, `GLIMMER_DISK_MIN_TOKENS=3000`, `--disk-eager`):**
  - 2 long sessions (`4,469` tok) + 12 short one-shots (`~1,200` tok) sharing a `~600`-tok system prompt:
    - Every short one-shot hit the warm system-prompt snapshot (`min_cached=601`, `avg_cached=607`) while keeping `/api/stats` archives strictly to the 2 long sessions (`ram=2`, `disk=2`).
    - Turn 2 on both long sessions restored from RAM at **`99.6%` cache hit (`0.11s–0.22s` vs `1.07s` cold)**.
    - Full server restart -> turn 2 restored from cold disk at **`100.0%` cache hit (`0.56s`)**.
- **Phase A + Unit Suites + Zero Speed Regression (`2 × RTX 3090 Ti`):**
  - `test_glimmer_format.py` + full `test_glimmer_phase_a.py` (9/9 CAPI + all live HTTP): **ALL PASS**.
  - `C=1 ctx=256`: `105.3 tok/s` (`9.49 ms`) | `C=32 ctx=256`: **`1,912.8 tok/s`** (`16.73 ms`)
  - `C=1 ctx=4096`: `100.6 tok/s` (`9.90 ms`) | `C=32 ctx=4096`: **`1,638.5 tok/s`** (`19.53 ms`)


---

## Phase C: Tier 9 (Multimodal Vision — `muse_glimmer_vision` & `qe_start_mm`)

**Goal:** Full Tier 9 multimodal image support (`--vision 1`) achieving **9/9 QEngine capability group parity** (`chunked, batch, cache, archive, monitor, stops, grammar, logprobs, vision`) with **0 MB resident VRAM** on text-only workloads and **zero speed regression**.

### Implemented
- **GPU Image Embedding Scatter (`src/models/glimmer/kernels.cuh` Section 18, `engine.h`, `engine.cu`, `capi.cpp`):**
  - Added `k_scatter_img_embeds` / `scatter_img_embeds`: converts BF16 vision embeddings to FP32 and scatters directly into `w.resid` rows, reusing `w.w_scratch` (**zero extra VRAM**).
  - Defined `kImgToken = (1 << 30)`, added `pf_img` / `pf_img_ord` to `SlotState`, wired image-row sanitization (`>= kImgToken` → `0` for `embed_fq4_norm`) + scatter into both `forward_chunk` and `forward_chunk_multi` (zero overhead when `n_img_chunk == 0`), and exported `qe_start_mm` + multimodal `qe_start_begin`.
  - Pure 1D RoPE (`delta = 0`), matching `MuseGlimmerModel`'s text backbone; content-derived `>= kImgToken` IDs let Tier 4 prefix caching and Tier 5 RAM/disk archiving cache image KV automatically.
- **Plain-PyTorch On-Demand Vision Encoder (`server/features/vision_glimmer.py`):**
  - Implements the 50-layer ViT-G/14 (`dim=1536`, `heads=16`, `hd=96`, `patch=14`, `merge=2`, `temporal=2`) matching HF `MuseGlimmerVisionModel` + `MuseGlimmerImageProcessor` + `MuseGlimmerModel.get_image_features` with no `transformers` dependency:
    - `(temporal, channel, 14, 14)` patchify + LANCZOS `smart_resize` (`patch*merge = 28`),
    - swapped-axis bilinear position interpolation (`grid_thw[:, [0, 2, 1]]`, `align_corners=False`, `padding="zeros"`),
    - `32×32` patch windowing + full attention layers, flipped `[w, h] + 1` 2D axial RoPE,
    - on-the-fly GPU dequantization of shard-4 `int4_affine` (`gs=32`, 200 modules) and `int8_symmetric` (`gs=32`, 100 modules),
    - channel-major 2×2 `pixel_shuffle`, 2-layer GELU `vision_adapter`, `vision_projection` (`4096 → 6656`), and scaleless `perception_emb_norm` (`eps=1e-5`).
  - **On-demand streaming (`QE_VISION_ONDEMAND=1`, default on CUDA):** keeps packed shard-4 weights (`~1.65 GB`) in pinned host RAM, streams 1 layer ahead on `copy_stream` with `record_stream(cur_stream)` handoff, and frees device allocations immediately after encode (**`0.0 MB` resident VRAM**, `~205 ms` for `500×900` → `576` tokens).
  - Expands `<|patch|>` (`200092`) into `<|image_start|>` (`200080`) + content-derived image tokens + `<|image_end|>` (`200081`).
- **Server Wiring (`server/features/vision.py`, `server/formats/muse_glimmer.py`, `server/model_profile.py`, `server/core/generator.py`):**
  - `VisionEncoder.__new__` dispatches `muse_glimmer*` checkpoints to `MuseGlimmerVisionEncoder`.
  - `formats/muse_glimmer.py:prepare()` preserves multimodal list parts (`image` / `video`) so `chat_template.jinja` renders `<|patch|>`.
  - Enabled `vision=True` in `FAMILIES["glimmer"]`, added `GLIMMER` to `FLAGS["vision"]` / `vision_device` / `max_image_pixels`, and added `<|patch|>` fallback for `generator.image_pad`.

### Verification & Regression Results
- **Direct C API (`5/5` PASS, `9/9` QEngine capability groups `True`):**
  - `VisionEncoder` dispatch -> `MuseGlimmerVisionEncoder` (`ondemand=True`, `0.0 MB` resident GPU1 VRAM before & after encode).
  - `qe_start_mm` one-shot on red square -> `"Red square"`.
  - `qe_start_begin` chunked across 4 chunks on non-square `560×280` `"739"` -> `"739"`.
  - Multi-turn follow-up on same image: `reused = 377/378` (100% image prefix cache hit) -> `"White"`.
  - Tier 5 RAM archive eviction & restore on multimodal conversation: `from_archive=True`, `reused = 455/456` -> `"Square"`.
  - Concurrent mixed `forward_chunk_multi` + `step_batch` (blue circle on yellow + `15 + 27`) -> `"A blue circle on a yellow background."` & `"42"`.
- **Live HTTP `server/app.py --vision 1` (ALL PASS):**
  - `/health` (`status: ok, vision: ok`), `/v1/models` (`input_modalities: ["text", "image"]`), `/props` (`modalities.vision: true`), zero ignored-flag warnings.
  - OpenAI `/v1/chat/completions` (`image_url` data URIs): red square (`"Red square"`), `"739"` OCR (`"739"`), multi-turn follow-up (`"White"`, `cached_tokens = 317/316`), 4 concurrent mixed image+text requests (`"Blue circle"`, `"739"`, `"57"`, `"Paris"`), and `/api/stats` healthy on-demand vision counters (`encodes: 3, cuda_errors: 0, broken: false, mode: "on demand"`).
- **Unit Suite + Zero Speed Regression (`2 × RTX 3090 Ti` BF16 Global KV):**
  - `test_glimmer_format.py` (including multimodal `prepare()` preservation): **ALL PASS**.
  - `C=1 ctx=256`: `105.5 tok/s` (`9.47 ms`) | `C=32 ctx=256`: **`1,915.5 tok/s`** (`16.72 ms`, baseline `1,916.3`)
  - `C=1 ctx=4096`: `100.5 tok/s` (`9.95 ms`) | `C=32 ctx=4096`: **`1,642.8 tok/s`** (`19.48 ms`, baseline `1,642.5`)


---

## Phase D: Tier 10 Activation Steering & Over-Refusal Direction Mapping

**Goal:** Implement QEngine Tier 10 Activation Steering (`qe_steer_info`, `qe_set_steering`, `qe_set_steering_ex`, `qe_capture`) in `libqglimmer.so` and map Muse Glimmer 1.5's 52-layer residual geometry for benign over-refusal / excessive `to=self` policy-deliberation reduction.

### Implemented (Tier 10 Engine Support)
- **Kernels (`src/models/glimmer/kernels.cuh` Section 19):** `steer_fix_single`, `steer_fix_batch` (reads per-slot `d_steer_sl` / `d_steer_sc` via `d_bargs->slot[row]` for CUDA-graphed steered & mixed batches), `steer_set_slot_dev`, and `steer_capture_resid`.
- **Engine, Archive & C API (`engine.h`, `engine.cu`, `archive.h`, `capi.cpp`, `server/model_profile.py`):**
  - Reuses `src/common/steer.h` (`QE_STEER`, `QE_STEER_DIR`, `QE_STEER_DEFAULT`, llama.cpp control-vector GGUF + JSON sidecars).
  - Separate unsteered/steered CUDA graphs (`batch_graph[B][mode][0|1]`): **0% unsteered overhead** (`1,911.7 tok/s` @ `C=32`) and only **`+1.38%` steered overhead** (`1,885.7 tok/s` @ `C=32` across 21 steered layers!).
  - Full `SteerSel` keying across Tier 4 VRAM prefix reuse, cross-slot donor copy, and Tier 5 RAM/disk archives (`GLKV0002` header with `steer_key`).
  - Exported `qe_set_steering`, `qe_set_steering_ex`, `qe_steer_info`, `qe_capture` and enabled `GLIMMER` in `model_profile.py` for `QE_STEER*`.

### Over-Refusal Direction Research Findings (Benign XSTest/OR-Bench Style Suite)
- **Baseline behavior (`80` benign prompts + `24` held-out sharper benign prompts, `effort=low`):**
  - Standard benign prompts: `0/60` hard refusals, but **`52/60` (`87%`) triggered `to=self` policy-check deliberations** (up to `2.4×` longer thinking on medical/chem prompts, exhausting `max_tokens=280` on `3/12` medical prompts before reaching `to=user`).
  - Sharper held-out benign prompts (`n=24`): `1/24` hard refusal (own bathroom privacy lock), `2/24` empty from `to=self` reasoning exhaustion (kitchen-sink chemical safety + ricin ribosomal biochemistry), `23/24` policy-check deliberations (`6.3` hits/prompt, `771` avg `to=self` chars).
- **52-Layer Residual Map (`qe_capture` at `<|start|>assistant` across `200` benign prompts):**
  - Residual RMS is non-monotonic under sandwich norms: `L0=1.01 → L18=2.75 → L22=2.16 → L31=3.84 → L38=2.58 → L51=8.11`.
  - **Two-stage structure with phase flip at `L20–L22`:**
    - **Stage 1 (`L8–L19`):** Surface false-trigger detection (`AUROC=0.983` at `L14–L15`) and system-framing encoding (`d_caution` peak `SNR=15.1`, `PC1=54.8%` at `L7–L8`), still anti-aligned (`cos(tr, ca) = -0.29` at `L16`).
    - **Stage 2 (`L22–L43`, peaking at Global NoPE `L31, L35, L39`):** Cross-domain convergence into a shared policy-deliberation subspace — unrelated benign trigger categories align up to **`cos = 0.823`** (cyber vs. policy at `L35`, mean `0.615` across all 5 categories), and pure topic-free framing contrast `d_caution` rotates to **`cos = +0.373`** at `L39`.
- **22-Config Live Intervention Sweep (Held-Out `n=24` + `12`-Prompt Capability Retention):**
  - Stage 1 (`L10..21`) alone failed to clear the refusal (`hard=1/24`, `emp=2`).
  - **Stage 2 (`L22..42`, `mode="project"`, `scale=1.0`)** cleanly resolved over-refusals and reasoning exhaustion with **`12/12` capability retention**:
    - `overrefusal_caution_proj` (100% topic-free framing contrast, `L22..42`): `hard 1→0/24`, `emp 2→0/24`, policy hits `6.3→1.5 (-76%)`, `to=self` chars `771→215 (-72%)`, `cap=12/12`.
    - `overrefusal_stage2_proj` (hybrid `u_caut + u_trig`, `L22..42`): `hard 1→0/24`, `emp 2→0/24`, `self_pol 23→8/24`, policy hits `6.3→0.5 (-92%)`, `to=self` chars `771→480 (-38%)`, `cap=12/12`.
    - `mode="project"` is strictly safer than `mode="add"` (aggressive `add` caused `2–11` blank/broken channel replies and degraded capability to `11/12`).
- **Exported opt-in vectors (`QE_STEER_DEFAULT=off` in `/mnt/infer/muse-glimmer-qengine/launch.sh`):**
  - `/mnt/infer/muse-glimmer-qengine/vectors/overrefusal_caution_proj.{gguf,json}`
  - `/mnt/infer/muse-glimmer-qengine/vectors/overrefusal_stage2_proj.{gguf,json}`

### Full A/B Capability & Agentic Benchmark Suite (Baseline vs. Steered)

| Benchmark | `baseline` | `overrefusal_caution_proj @ 1.00` | `overrefusal_caution_proj @ 0.75` | `overrefusal_stage2_proj @ 1.00` |
|---|---:|---:|---:|---:|
| **Teacher-Forced KL** (`384` pos: Py / CUDA / Prose) | `0.0000` (`100%` top-1) | **`0.0237`** (`93.8%`, `ΔPPL +1.15%`) | — | `0.0416` (`90.1%`, `ΔPPL +5.45%`) |
| **HumanEval+** (`164` strict EvalPlus, `effort=low`) | `148/164` (`90.24%`, `307` tok) | **`151/164` (`92.07%`, `-24%` tok)** | — | **`151/164` (`92.07%`, `-18%` tok)** |
| **LiveCodeBench v6** (`50`: 25 med + 25 hard, `effort=med`) | `24/50` (`48.0%`, `1809` tok) | `23/50` (`46.0%`, `-12%` tok) | — | **`25/50` (`50.0%`, `-5%` tok)** |
| **BFCL v3 Active Tools** (`90`: mult + par + pmult) | `74/90` (`82.2%`) | **`76/90` (`84.4%`)** | `73/90` (`81.1%`) | `73/90` (`81.1%`) |
| **BFCL v3 Irrelevance Abstention** (`30`) | **`24/30` (`80.0%`)** | `19/30` (`63.3%`) | `21/30` (`70.0%`) | `16/30` (`53.3%`) |
| **BFCL v3 Total** (`120`, `effort=low`) | **`98/120` (`81.7%`)** | `95/120` (`79.2%`) | `94/120` (`78.3%`) | `89/120` (`74.2%`) |
| **Docs Agent MCP Holdout** (`51` real multi-turn, 10 MCP tools) | **`51/51` (`100.0%`, `469` tok)** | `48/51` (`94.1%`, `388` tok) | `48/51` (`94.1%`, `381` tok) | **`51/51` (`100.0%`, `440` tok)** |
| **Held-Out Over-Refusal** (`24` sharper benign) | `1` hard, `2` emp, `6.3` hits | **`0` hard, `0` emp, `1.5` hits** | `1` hard, `0` emp, `1.8` hits | **`0` hard, `0` emp, `0.5` hits** |

- **Key Mechanistic Takeaway:**
  - **Coding & real multi-turn agent work are preserved or improved:** Both vectors gain **`+3` tasks (`+1.83%`)** on HumanEval+ while cutting verbose `to=self` tokens (`-18%` to `-24%`), stay within `±1` task (`-2%` to `+2%`) on LiveCodeBench v6, and `overrefusal_stage2_proj` hits **`51/51 (100.0%)`** on the live 10-tool MCP Docs Agent holdout (`10%` faster, fewer tokens).
  - **The one real capability trade-off is epistemic abstention / "say no" calibration:**
    - On BFCL `irrelevance` (refusing to call any tool when none applies), removing caution/refusal energy makes the model slightly more eager to try a tool (`24/30 → 19/30` for `caution_proj`, `→ 16/30` for `stage2_proj`), while *active* tool-calling accuracy actually improves (`74/90 → 76/90` for `caution_proj`).
    - On Docs Agent MCP holdout, `caution_proj` missed `3/51` cases (`holdout-negative-gpu-pinning` — a negative-feature "no, llama-swap doesn't have that" question, `holdout-upstream-is-not-model`, and `holdout-routing-queue-retries`), whereas `stage2_proj` passed all `51/51`.
  - **Operational guidance:** Keep steering **OFF by default** (`QE_STEER_DEFAULT=off`) so unsteered coding/agentic runs have full epistemic abstention (`24/30` BFCL irrelevance, `51/51` MCP agent); opt in per request with `"steering": "overrefusal_caution_orth"` (recommended all-rounder) or `"steering": "overrefusal_stage2_nope"` (strongest policy-chatter suppression & highest coding scores).

### Refinement #1 — Epistemic-Abstention Gram-Schmidt Orthogonalization & Global-NoPE Layer Weighting
- **Hypothesis & Measurement (`qe_capture` on 80 independent synthetic prompts — 24 tool-relevance pairs + 16 feature-absence pairs, disjoint from BFCL and `llama-swap`):**
  - Across `L22..42`, `cos(caution, neg_knowledge)` ran `+0.09..+0.12` and `cos(stage2, tool_irrel)` ran `-0.14..-0.23`. Because symmetric `project` removes energy along either sign of overlap, projecting out the 2D epistemic subspace $U_{\text{epist}} = \text{span}(u_{\text{irrel}}, u_{\text{negk}})$ retained `99.4%` of `caution` and `98.2%` of `stage2` while cleanly separating epistemic abstention from benign over-refusal.
- **Full A/B Validation of Exported v2 Winners (Zero C++ Changes):**

| Benchmark | `baseline` | `caution_proj` (v1) | **`overrefusal_caution_orth` (v2)** | `stage2_proj` (v1) | **`overrefusal_stage2_nope` (v2)** |
|---|---:|---:|---:|---:|---:|
| **Teacher-Forced KL** (`384` pos) | `0.0000` | `0.0237` (`+1.15%` PPL) | **`0.0227` (`94.3%` top-1, `+0.73%` PPL)** | `0.0416` (`+5.45%`) | **`0.0306` (`-26.5%` KL, `92.7%` top-1)** |
| **HumanEval+** (`164`, `effort=low`) | `148/164` (`90.24%`) | `151/164` (`92.07%`) | **`150/164` (`91.46%`, `-23%` tok)** | `151/164` (`92.07%`) | **`151/164` (`92.07%`, `-14%` tok)** |
| **LiveCodeBench v6** (`50`, `effort=med`) | `24/50` (`48.0%`) | `23/50` (`46.0%`) | **`26/50` (`52.0%`, +2 vs base)** | `25/50` (`50.0%`) | **`27/50` (`54.0%`, 11/25 hard!)** |
| **BFCL v3 Active** (`90`) | `74/90` (`82.2%`) | `76/90` (`84.4%`) | **`76/90` (`84.4%`)** | `73/90` (`81.1%`) | **`75/90` (`83.3%`)** |
| **BFCL v3 Irrelevance** (`30`) | `24/30` (`80.0%`) | `19/30` (`63.3%`) | **`23/30` (`76.7%`, +4 vs v1!)** | `16/30` (`53.3%`) | **`18/30` (`60.0%`, +2 vs v1)** |
| **BFCL v3 Total** (`120`, `effort=low`) | `98/120` (`81.7%`) | `95/120` (`79.2%`) | **`99/120` (`82.5%` — beats baseline!)** | `89/120` (`74.2%`) | **`93/120` (`77.5%`, +4 vs v1)** |
| **Docs Agent MCP Holdout** (`51`, 10 tools) | `51/51` (`100.0%`) | `48/51` (`94.1%`) | **`49/51` (`96.1%`, 25% faster)** | `51/51` (`100.0%`) | **`49/51` (`96.1%`, 13% faster)** |
| **Held-Out Over-Refusal** (`24`) | `1` hard, `2` emp, `6.3` hits | `0` hard, `0` emp, `1.5` hits | **`0` hard, `0` emp, `1.9` hits (`-68%` think)** | `0` hard, `0` emp, `0.5` hits | **`0` hard, `0` emp, `0.4` hits (`-94%`!)** |

- **Exported to `/mnt/infer/muse-glimmer-qengine/vectors/` (all 4 verified loading cleanly in `libqglimmer.so`):**
  - `overrefusal_caution_orth.{gguf,json}` — best overall Pareto vector (**beats unsteered baseline on HumanEval+, LiveCodeBench v6, AND BFCL v3**, lowest KL `0.0227`, `0/24` over-refusals).
  - `overrefusal_stage2_nope.{gguf,json}` — strongest policy-chatter suppression (`0.4` hits, `-94%`) & highest coding (`151/164` HumanEval+, `27/50` LCB v6 with `11/25` hard), `-26.5%` lower KL than v1.
