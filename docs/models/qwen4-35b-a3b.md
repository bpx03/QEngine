# Qwen4-35B-A3B (preview)

Qwen4-35B-A3B is a mixture-of-experts model: 35B parameters, about 3B active per token (256 experts, 8 per token),
40 layers, hidden size 2048, Gated DeltaNet layers plus sparse-attention (QSA) layers, one MTP head and a vision tower.
QEngine runs it on one 24 GB card, or on two cards with or without GPU P2P. It is a preview in 1.7: the model came out on December 4, 2026, and it was checked with the gates listed on this page, not with the full release suites of the other models.

## How it runs

- **One card:** the whole model in VRAM, INT4 experts, MTP drafts (2 per step) plus prompt lookup.
- **Two cards (default when two are visible):** tensor parallel decode (TP2). Long prompts are prefilled with
  **D3** (below) and then handed over to TP2 decode.
- **Replicas (`--replicas 2`, opt-in):** one full copy per card, conversations spread across them. Better for many
  parallel conversations (agent swarms); TP2 is faster for one main conversation.
- **Max context:** 262,144 tokens by default (the model's positions go to 1M; beyond 262K is untested).

## Checkpoints

Two checkpoints, same engine, pick by need:

| checkpoint | dense layers | quality: next-token KL vs BF16 / top-1 agreement | speed |
|---|---|---:|---|
| **A** (default) `bpx03/Qwen4-35B-A3B-INT4-DenseINT8-QEngine` | INT8 | 0.088 / 88.9 % | reference |
| **B** `bpx03/Qwen4-35B-A3B-INT4-DenseINT4-QEngine` | INT4 | 0.131 / 85.4 % | decode +6-12 % (c=1), up to +24 % with 4 conversations; prefill level |

Both use GPTQ-calibrated INT4 experts (group size 128). In the usual naming, B is a plain W4A16 quantization (every linear layer INT4, activations 16-bit); A is W4A16 for the experts and W8A16 for the dense layers. The files use QEngine's own layout, not compressed-tensors. B is served as `qwen4-35b-a3b-qengine-int4`, A as `qwen4-35b-a3b-qengine`.

## D3: two-card prefill for long prompts

On two cards, a prompt with at least **7,168 uncached tokens** is prefilled by both cards at once: they take
alternate batches of the prompt, each card waiting only for the other card's state from the previous batch. The
result is exact (same as one card). When the prefill ends, the state is handed to the normal TP2 decode. Shorter
prompts, and any prompt D3 can't take (for example when memory is short), are prefilled by TP2 as before.

| measured on 2× RTX 3090, checkpoint A | TP2 | D3 |
|---|---:|---:|
| 10K prompt, empty server | 0.641 s | 0.513 s |
| 90K prompt, empty server | 5.94 s | 4.63 s |
| 40K prompt while two other conversations decode | 6.29 s | 2.29 s |
| ~91K prompt while two other conversations decode | 10.10 s | 5.42 s |

The costs:

- **KV pool:** D3 keeps a prefill worker on each card (about 5.3 GB). The TP2 KV pool shrinks from about 1.63M to
  about 900K tokens per card, still far above the 262K context.
- **Other conversations during a long prefill:** the prefill competes with their decode. Decode streams run at high
  CUDA priority (`FLASH_CP_PRIO`, on by default): during a ~91K-token prefill their median gap per token is
  about 30 ms (76 ms without the priorities) and the worst 105 ms (TP2 alone: 232 ms); the long prompt's first token
  comes about 7 % later for it.

Turn it off: `FLASH_PP_CP=0` (TP2 prefill for every prompt) or `FLASH_PAR=tp`. Threshold: `FLASH_CP_MIN_TOKENS`
(default 7168). Stream priorities off: `FLASH_CP_PRIO=0`.

## Images

`--vision 1` turns on image input (off by default, like every model). The vision weights (0.93 GB) stay in pinned
host RAM and are moved to the card only while an image is encoded, so text-only use costs nothing (text speed and the expert cache are unchanged with `--vision 1`). Time to first token on two cards: a 1-megapixel image 0.39 s (966 tokens), 4 megapixels 1.09 s (3,901 tokens), the same image again 0.11 s (cached).

## Settings

| setting | default | meaning |
|---|---|---|
| `--vision 1` | 0 | image input |
| `--replicas N\|auto` | 0 (TP2) | one model copy per card |
| `FLASH_PP_CP` | 1 on 2 cards | D3 prefill for long prompts; 0 = off |
| `FLASH_CP_MIN_TOKENS` | 7168 | uncached tokens from which D3 is used |
| `FLASH_CP_PRIO` | 1 | decode streams high priority during D3 prefill |
| `FLASH_PAR` | `pp_prefill` on 2 cards | `tp` = plain TP2 |

## Benchmarks

2× / 1× RTX 3090, PCIe 4.0, QEngine 1.7.0 pre-release build, server defaults, club-3090 benchmark tools,
seed 1234, December 4, 2026. Two-card prefill: D3 (the default) for A; B's two-card prefill rows are plain TP2.

| metric | 1 card A | 1 card B | 2 cards A | 2 cards B |
|---|---:|---:|---:|---:|
| single-stream decode, narrative tok/s | 301.2 | 338.5 | 405.1 | 435.2 |
| single-stream decode, code tok/s | 355.2 | 394.8 | 490.9 | 519.0 |
| prefill 10K, time to first token | 0.95 s | 0.96 s | 0.54-0.62 s | 0.70 s |
| prefill 90K, time to first token | 9.33 s | 9.60 s | 4.71-5.20 s | 6.07 s |
| single-stream decode without drafts, narrative / code tok/s | 195.6 / 195.3 | 228.6 / 228.0 | 246.3 / 245.9 | 273.9 / 270.6 |
| 4 conversations, tok/s | 547.2 | 680.6 | 861.2 | 918.0 |
| 8 conversations, tok/s | 783.1 | 857.0 | 1,098.7 | 1,229.6 |
| 16 conversations, tok/s | - | - | 1,560.0 | 1,603.0 |
| 4 × 64K conversations, tok/s | 503.6 | 558.5 | 841.6 | 898.7 |

## Limits

- Context above 262K is untested.
- The MTP head ships as in the original model (a fine-tuned head is not part of this release).
