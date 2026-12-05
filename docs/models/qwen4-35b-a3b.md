# Qwen4-35B-A3B

Qwen4-35B-A3B is a mixture-of-experts model: 35B parameters, about 3B active per token (256 experts, 8 per token),
40 layers, hidden size 2048, Gated DeltaNet layers plus sparse-attention (QSA) layers, one MTP head and a vision tower.
QEngine runs it on one 24 GB card, or on two cards with or without GPU P2P.

## How it runs

- **One card:** the whole model in VRAM, INT4 experts, drafts from the DFlash2 block drafter or the MTP head (below)
  plus prompt lookup.
- **Two cards (default when two are visible):** tensor parallel decode (TP2). Long prompts are prefilled with
  **D3** (below) and then handed over to TP2 decode.
- **Replicas (`--replicas 2`, opt-in):** one full copy per card, conversations spread across them. Better for many
  parallel conversations (agent swarms); TP2 is faster for one main conversation.
- **Max context:** 262,144 tokens by default; up to 1M with `--max-ctx 1M` (see below).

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
  about 23-30 ms (76 ms without the priorities) and the worst about 105-130 ms (TP2 alone: 232 ms). The
  prefill also keeps 16 SMs per card free while others decode (`FLASH_CP_SMRES`): their median gap drops to about
  16 ms and the worst to about 90-105 ms, and the long prompt's prefill takes about 13 % longer, only while they decode.

Prefix reuse works with D3 too: D3 saves checkpoints at message starts, the end of the system prompt and along the
prompt, so a second question about the same long document starts from the cache (105K-token document: 0.68 s instead
of 5.7 s; as the system prompt: 0.06 s). `FLASH_CP_CKPT=0` turns the D3 checkpoints off.

When other processes hold GPU memory at start, the server checks whether D3's prefill workers still fit after the TP2
load; if not, it starts in plain TP2 and says so in the log (`FLASH_CP_FIT=0` skips the check).

Turn it off: `FLASH_PP_CP=0` (TP2 prefill for every prompt) or `FLASH_PAR=tp`. Threshold: `FLASH_CP_MIN_TOKENS`
(default 7168). Stream priorities off: `FLASH_CP_PRIO=0`. Reserved SMs: `FLASH_CP_SMRES=0` off, a higher value gives the others faster decode and the long prompt a slower prefill.

## DFlash2 drafter

With the DFlash2 block drafter ([RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2),
0.23 GB per card in VRAM) a decode step can draft up to 7 tokens instead of the MTP head's 2. It is used by default when
its file is found; without it the engine uses the MTP head as before (one log line at start says which). Download it
into the model directory, which also works when Docker mounts only that directory:

```bash
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir <model dir>/dflash2
```

- **When it helps:** code, math and text that repeats its context. Each conversation measures how many drafted tokens
  are accepted and switches between DFlash2 and the MTP head on its own, so prose (where DFlash2 drafts are accepted
  less often) stays on the MTP head. Several conversations decoding together use the MTP head.
- **Output:** verification is unchanged (greedy and sampled), so the drafter changes speed, not the output
  distribution.
- **Settings:** `FLASH_DFLASH=0` turns it off; `FLASH_DFLASH_MODEL=<file>` points to the drafter file.

Same server session, 2 × RTX 3090, checkpoint A, club-3090 benchmark tools (sampled), December 5, 2026:

| single-stream decode | MTP head only (`FLASH_DFLASH=0`) | DFlash2 (default) |
|---|---:|---:|
| code, tok/s | 474.7 | 607.7 (+28 %) |
| narrative, tok/s | 403.6 | 405.3 |

In other languages than English the drafter is accepted less often, so those conversations mostly stay on the MTP
head (about level with it; Polish prose measured up to 5 % slower on 2 cards).

## Context up to 1M tokens

Qwen4-35B-A3B is trained for 1,048,576 positions, so `--max-ctx 1M` needs no RoPE scaling and keeps the KV cache in
GPU memory (FP8, 6.4 GB per card for one 1M conversation on 2 cards). On 2 cards the engine picks the mode from the
context: up to 786,432 it keeps D3 (prompts of up to 262,144 tokens prefill on both cards at once, longer ones with
TP2); above that it runs plain TP2, because D3's prefill workers take about 4.5 GB per card of the KV pool (1.63M ->
0.89M tokens on 24 GB cards). One card serves what its memory fits (about 512K with 16 slots; the start-up line says
so). Above 262,144 the RoPE angles are computed in double precision (`FLASH_ROPE_ACC=0` turns that off).

Measured on 2 × RTX 3090 (GPU P2P), checkpoint A, a needle in public source-code text:

| context | prompt | needle found | prompt time | decode at that depth |
|---|---:|---|---:|---:|
| `--max-ctx 512K` | 504,708 tokens | yes | 45 s | 308 tok/s |
| `--max-ctx 1M` | 1,040,380 tokens | yes | 123 s | 236 tok/s |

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
| `FLASH_DFLASH` | 1 | DFlash2 drafter when its file is found; 0 = MTP head only |
| `FLASH_DFLASH_MODEL` | `<model dir>/dflash2/model.safetensors` | drafter file |

## Benchmarks

2× / 1× RTX 3090, PCIe 4.0, server defaults, club-3090 benchmark tools, seed 1234. The two single-stream decode rows:
QEngine 1.7.2 with the DFlash2 drafter, December 5, 2026; every other row: the 1.7.0 pre-release build, December 4, 2026
(those rows use the MTP head either way: no drafts, or several conversations at once). Two-card prefill: D3 (the default) for A; B's two-card prefill rows are plain TP2.

| metric | 1 card A | 1 card B | 2 cards A | 2 cards B |
|---|---:|---:|---:|---:|
| single-stream decode, narrative tok/s | 304.6 | 339.2 | 400.2 | 441.8 |
| single-stream decode, code tok/s | 452.4 | 509.9 | 592.9 | 659.0 |
| prefill 10K, time to first token | 0.95 s | 0.96 s | 0.54-0.62 s | 0.70 s |
| prefill 90K, time to first token | 9.33 s | 9.60 s | 4.71-5.20 s | 6.07 s |
| single-stream decode without drafts, narrative / code tok/s | 195.6 / 195.3 | 228.6 / 228.0 | 246.3 / 245.9 | 273.9 / 270.6 |
| 4 conversations, tok/s | 547.2 | 680.6 | 861.2 | 918.0 |
| 8 conversations, tok/s | 783.1 | 857.0 | 1,098.7 | 1,229.6 |
| 16 conversations, tok/s | - | - | 1,560.0 | 1,603.0 |
| 4 × 64K conversations, tok/s | 503.6 | 558.5 | 841.6 | 898.7 |

## Limits

- The MTP head ships as in the original model (a fine-tuned head is not part of this release).
