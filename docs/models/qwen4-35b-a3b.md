# Qwen4-35B-A3B

Back to the [README](../../README.md).

**What it is for:** an all-round model for chat, code and agents, and the one that runs on almost any card: on one 24 GB card at full speed, on 8 to
16 GB more slowly. It is a mixture of experts with 35 billion parameters, of which about 3 billion work on each token, and it reads images.

## What you need

| | |
|---|---|
| Cards | one with 24 GB, or one with 8 to 16 GB (slower), or two or three. RTX 3000, 4000 or 5000 series |
| RAM | 32 GB, 64 GB recommended. With less, a small card reads parts of the model [from disk](#small-vram-mode-one-8-12-or-16-gb-card) |
| Disk | 46 GB for the recommended version |
| P2P between the cards | not needed; long prompts are faster with it |
| System | Linux, Docker or Windows |

## Start

```bash
./start.sh qwen4
```

It asks which version of the model you want, downloads it, builds the engine and starts it. [Every question explained](../start.md). Without questions: `./start.sh qwen4
--yes`. With Docker: [Quick start](../../README.md#linux-with-docker).

## Settings

What a setting costs is calculated for RTX 3090 cards of which one drives a desktop; the engine fits the exact values at the start. What every
option means in general: [Common options](../advanced.md#common-options).

| Setting | On this model | Card memory and RAM | Change it when |
|---|---|---|---|
| Version of the model (a question of the setup) | 4-bit (recommended), 6-bit (nearest to the original, two cards), and two older 4-bit ones: [Checkpoints](#checkpoints) | 6-bit: 8 GB more on disk, the experts take 1.5 times the memory | quality matters more than speed |
| `--max-ctx 262K` | up to 1M. One 24 GB card holds about 512K, 1M needs two | in 8 bits a token takes 12,144 bytes on one card, 6,072 on each of two: a full conversation of 262K is 3.2 GB or 2 × 1.6 GB. One card, 512K instead of 262K: 3.2 GB more of the model in RAM | you work with very long texts |
| `--kv-bits 4` | how exactly conversations are stored: 8 bits (default) or 4. Distance to the original 0.074 instead of 0.072 ([details](#smaller-kv-cache-4-bit-opt-in)) | 7,040 bytes a token on one card instead of 12,144, so 1.3 GB less of the model lie in RAM. Two cards: room for 724K tokens instead of 420K | the card is small, or several long conversations run |
| `--max-seqs 4` | 32 by default (16 on three cards for each of the two engines, 4 or fewer on small cards) | one card: 3.9 GB of the model in RAM with 4, 6.3 GB with 32 | you are alone: fewer leave more of the model on the card |
| `--split tp` | two cards: automatic reads long prompts with both cards at once ([D3](#d3-two-card-prefill-for-long-prompts)); `tp` gives that memory to the conversations. Three cards: automatic runs [two engines](#three-cards-mixed-replicas); `tp` makes them one, about a fifth faster for a single user | two cards: 4.5 GB of each card, room for 1.12M tokens instead of 420K (8 bits) | one user on three cards, or many long conversations on two |
| `--drafts mtp` | `auto` takes DFlash2 where it fits; `mtp` the smaller drafts of the model itself, `off` none, or the folder of a DFlash2 that lies elsewhere ([DFlash2](#dflash2-drafter)) | not counted | you compare, or write mostly prose on a small card |
| `--links host` | the cards exchange through RAM, as without P2P; two cards then read long prompts without [D3](#d3-two-card-prefill-for-long-prompts), more slowly | none | long prompts fail with `non-finite values`, or are slower than they should be |
| `--free-vram 1.5` | 0.25 by default | what stays free is missing for the model: on one card its experts move to RAM | the desktop stutters |
| `--vision 1` | image input ([Images](#images)) | about 0.9 GB of RAM, on the card only while an image is read | you send images |
| `--free-ram 16` | 8 GB or 5 % of the RAM by default, the larger; 8 % at the start | less for waiting conversations | other programs run short of RAM |
| `--disk-cache DIR` | conversations survive a restart. **It wears out the SSD:** each save writes the whole conversation again, 2 to 4 GB for 100K tokens ([warning](../advanced.md#disk-cache)) | up to 200 GB of disk | you restart often and accept the wear |

Everything else that this engine knows: [Settings of single engines](../engine-settings.md#qwen4-35b-a3b).

## Speed and quality

| RTX 3090 | 1 card | 2 cards |
|---|---:|---:|
| one conversation, text / code (tok/s) | 306 / 535 | 417 / 681 |
| 4 / 32 conversations, all together (tok/s) ([how](../benchmarks.md#how-they-were-measured)) | 631 / 1,258 | 830 / 1,879 |

Three cards: 991 / 1,971 tok/s at 4 / 16 conversations. The distance to the BF16 original is 0.072 (KLD), with the same most likely token at 90.0 % of the
places. Builds and method:

### Benchmarks

**A-KF (the recommended checkpoint).** 2× / 1× RTX 3090, PCIe 4.0, server defaults (DFlash2 drafter, D3 on 2 cards),
the 2.4.0 release build (single-stream: mean of 10 runs, club-3090 benchmark tools; 4 and 32
conversations: the concurrency probe, greedy, 256-token prompts and replies, thinking on, total tokens per second; 32
conversations run in one batched step since 2.4). The prefill row is older: the 1.7.3 candidate build,
three runs (the range is shown).

| metric | 1 card A-KF | 2 cards A-KF |
|---|---:|---:|
| single-stream decode, narrative tok/s | 298.4 | 403.4 |
| single-stream decode, code tok/s | 487.4 | 672.4 |
| 4 conversations, tok/s | 641.7 | 875.6 |
| 32 conversations, tok/s | 1,281.3 | 1,868.7 |
| prefill 10K / 90K, time to first token (1.7.3) | not measured | 0.59-0.62 s / 5.06-5.19 s |

Several conversations decode in one batched step since 1.7.4: thinking closes inside it, and structured output,
logprobs and stop sequences stay in it.

**Checkpoints A and B (older builds).** 2× / 1× RTX 3090, PCIe 4.0, server defaults, club-3090 benchmark tools, seed 1234. The two single-stream decode rows:
QEngine 1.7.2 with the DFlash2 drafter; every other row: the 1.7.0 pre-release build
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

<a id="how-it-runs"></a>
## How it works

40 layers with 256 experts each, 8 of them for a token: Gated DeltaNet layers and sparse-attention (QSA) layers with a hidden size of 2048, one MTP head and a vision tower.

- **One card:** the whole model in VRAM, INT4 experts, drafts from the DFlash2 block drafter or the MTP head (below)
  plus prompt lookup.
- **Two cards (default when two are visible):** tensor parallel decode (TP2). Long prompts are prefilled with
  **D3** (below) and then handed over to TP2 decode.
- **Three cards (default when three cards of 22 GB or more are visible): mixed replicas** (below). A TP2 engine
  on two cards plus a one-card engine on the third, behind one port. Built for several conversations and agents at
  once (+8.5 % at 4 streams, +16.7 % at 16, +70-90 % on an agent workload); one conversation alone runs on the TP2
  engine, about 18 % slower than tensor parallel over three cards. `--split tp` runs tensor
  parallel over all three instead: the better choice for a single user with one conversation at a time.
- **Separate copies (`--split copies`, opt-in):** one full copy per card, conversations spread across them. Better for many
  parallel conversations (agent swarms); TP2 is faster for one main conversation.
- **Max context:** 262,144 tokens by default; up to 1M with `--max-ctx 1M` (see below).
- **One small card (8, 12 or 16 GB): small-VRAM mode**, picked automatically (below).

## Checkpoints

Four checkpoints, same engine. They differ in how the routed experts are stored; pick by cards and by what matters more,
quality or speed:

| checkpoint | routed experts | shared expert, PLE k/v | dense layers | next-token KL vs BF16 / top-1 | decode speed vs A | cards | QEngine |
|---|---|---|---|---:|---|---|---|
| **A-KF** (recommended) [bpx03/Qwen4-35B-A3B-KF4-DenseINT8-QEngine](https://huggingface.co/bpx03/Qwen4-35B-A3B-KF4-DenseINT8-QEngine) | 4-bit "kf" grid | INT8 | INT8 | 0.072 / 90.0 % | about the same (decode step +1-2 %) | 1 or 2 | 1.7.3+ |
| **A-INT6** (highest quality) [bpx03/Qwen4-35B-A3B-INT6-DenseINT8-QEngine](https://huggingface.co/bpx03/Qwen4-35B-A3B-INT6-DenseINT8-QEngine) | INT6 | INT8 | INT8 | 0.041 / 92 % | 2 cards: -8 to -10 % for one conversation, about -25 % with 4 at once; no D3 | 2 | 1.7.3+ |
| **A** [bpx03/Qwen4-35B-A3B-INT4-DenseINT8-QEngine](https://huggingface.co/bpx03/Qwen4-35B-A3B-INT4-DenseINT8-QEngine) | INT4 | INT4 | INT8 | 0.088 / 88.9 % | reference | 1 or 2 | 1.7.0+ |
| **B** (fastest) [bpx03/Qwen4-35B-A3B-INT4-DenseINT4-QEngine](https://huggingface.co/bpx03/Qwen4-35B-A3B-INT4-DenseINT4-QEngine) | INT4 | INT4 | INT4 | 0.131 / 85.4 % | decode +6-12 % (c=1), up to +24 % with 4 conversations | 1 or 2 | 1.7.0+ |

- **A-KF** stores each expert weight in 4 bits like A, but the 16 levels are not evenly spaced: a sign bit plus 8
  magnitudes placed for normally distributed weights (no zero level), with an fp16 scale per group of 128. Same bytes
  as A, so the same memory and almost the same speed; the error is about 20 % lower than A's. On held-out text
  (35 documents, 71.6K tokens) the NLL of the true tokens is 0.020 lower than A's.
- **A-INT6** keeps 6 bits per expert weight: about half of A's error (held-out NLL 0.026 lower than A's, lower in 32
  of 35 documents). The experts are 1.5x larger, which costs decode speed (more bytes per token, most at several
  conversations at once) and leaves no room for D3 on 24 GB cards, so a 2-card server prefills long prompts with plain
  TP2 (10K / 90K prompt 0.76 / 6.3 s instead of about 0.61 / 5.1 s) and gives the memory to the KV pool (about 900K
  tokens per card). `--max-ctx 1M` works. On one card it runs with part of the experts in host RAM, about 40 % slower;
  use A-KF there.
- **A and B** use INT4 experts (GPTQ, group size 128). In the usual naming, B is a plain W4A16 quantization (every
  linear layer INT4, activations 16-bit); A is W4A16 for the experts and W8A16 for the dense layers.
- All four use GPTQ-calibrated experts and QEngine's own file layout (not compressed-tensors). B is served as
  `qwen4-35b-a3b-qengine-int4`, the others as `qwen4-35b-a3b-qengine`. Releases before 1.7.3 refuse A-KF and A-INT6
  at load.
- The KV cache is FP8 for all of them by default (`--kv-bits 4`: a 4-bit cache, [below](#smaller-kv-cache-4-bit-opt-in));
  this model is sensitive to small changes (they flip which experts run), so even with BF16 experts and the rest in
  INT8 / FP8 the top-1 agreement with BF16 stays about 92 %.

## Three cards: mixed replicas

With three cards, QEngine starts two engines behind one port:
- **The TP2 engine** (with D3) runs on the two cards that have the least memory in use and peer access between them. A card that drives a desktop gets the one-card engine.
- **The one-card engine** runs on the third card.

The start-up line names the cards and says why they were picked.

Each request goes to the engine that should give it its first token soonest. The estimate counts the prompt tokens that engine has not cached yet, its prefill speed, and how busy it is. In practice:
- the first streams run on TP2;
- with many conversations, about a quarter go to the one-card engine;
- a conversation stays on the engine that holds its prompt cache;
- a prompt longer than an engine's context goes to the other one.

A tools + system prompt shared by many conversations (one agent harness) counts as cached on both engines, so agent conversations spread over the two.

`/v1/models` and `/props` report the larger context and the seats of both engines, and `/props` lists each engine. The monitor on `--metrics-port` covers both, and each engine's own monitor is on the next ports.

| measured on 3× RTX 3090, A-KF, aggregate tok/s | mixed (default) | TP3 (`--split tp`) | TP2 alone (2 cards) |
|---|---:|---:|---:|
| 1 stream (256-token prompt, 256-token reply) | 438 | 455 | 441 |
| 4 streams | 1,054 | 894 | 847 |
| 8 streams | 1,486 | - | 1,200 |
| 16 streams | 2,069 | - | 1,580 |
| 4 agent sessions (15K-token shared prompt, +1-8K tokens per turn) | 247 | 146 | 133 |
| 8 agent sessions | 233 | 122 | 140 |

Time to the first token in the agent runs, mean over all turns:
- 4 sessions: 0.79 s mixed, 1.21 s TP3.
- 8 sessions: 1.81 s mixed, 2.40 s TP3.

The table above is from a development build of 2.4 (the build that added mixed replicas). The 2.4.0 release suite, same session, A-KF, 256-token prompts and replies, greedy:

| 3× RTX 3090, A-KF | mixed (2.4.0 default) | TP3 (`--split tp`) | change |
|---|---:|---:|---:|
| 1 stream, tok/s per stream | 459 | 551 (2.4.0 build), 560 (2.3.0 build) | about -18 % |
| 4 streams, aggregate tok/s | 956 | 881 (2.3.0 build) | +8.5 % |
| 16 streams, aggregate tok/s | 2,123 | 1,820 (2.3.0 build) | +16.7 % |

Who it is for: several conversations or agents at once (an agent harness, a team on one server) gain the most. A single conversation runs on the TP2 engine alone and is about 18 % slower than TP3 (459 vs 551-560 tok/s; the run of the development build above had measured a 4 % gap). If one user with one conversation at a time is your case, start with `--split tp`.

The default is used only when the three cards each have 22 GB or more. Other card counts, smaller cards and `--split tp` keep tensor parallel.

The two engines are separate processes:
- each keeps its own prompt cache;
- an out-of-memory degrade or a crash in one leaves the other serving, and the crashed one restarts on its own;
- if one engine fails its first start, the other serves and the failed one gets two more tries.

## D3: two-card prefill for long prompts

On two cards, a prompt with at least **6,144 uncached tokens** (4,097 while another conversation is decoding) is prefilled by both cards at once: they take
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
  CUDA priority: during a ~91K-token prefill their median gap per token is
  about 23-30 ms (76 ms without the priorities) and the worst about 105-130 ms (TP2 alone: 232 ms). The
  prefill also keeps 16 SMs per card free while others decode (not on Windows): their median gap drops to about
  16 ms and the worst to about 90-105 ms, and the long prompt's prefill takes about 13 % longer, only while they decode.

Prefix reuse works with D3 too: D3 saves checkpoints at message starts, the end of the system prompt and along the
prompt, so a second question about the same long document starts from the cache (105K-token document: 0.68 s instead
of 5.7 s; as the system prompt: 0.06 s).

When other processes hold GPU memory at start, the server checks whether D3's prefill workers still fit after the TP2
load; if not, it starts in plain TP2, gives that memory to the KV pool and the expert cache, and says so in the log.

`--split tp` turns it off: every prompt is then prefilled by TP2, and the memory of the workers goes to the conversations. With two conversations decoding, a 5K-token prompt starts after 0.50 s instead of 0.76 s with TP2 prefill (their tokens come about every 16 ms instead of 7 ms during that half second). The thresholds and priorities are [settings of the engine](../engine-settings.md#qwen4-35b-a3b).

## DFlash2 drafter

With the DFlash2 block drafter ([RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2),
0.23 GB per card in VRAM) a decode step can draft up to 7 tokens instead of the MTP head's 2. It is on by default.
The server looks for it in
`<model dir>/dflash2/model.safetensors` and `Qwen4-35B-A3B-DFlash2/model.safetensors` next to the model directory.
When none has it, the first start downloads it once (0.79 GB, pinned revision, checked against its sha256) into
`~/.cache/qengine/dflash2-q35` (Docker: the `qengine-cache` volume), and later starts use the cached file. The start waits for the download (at most
`QE_FETCH_WAIT_S`, 120 s) on cards where the drafter loads by default (16 GB free on one card, 9.4 GB each on more);
on smaller cards it downloads in the background. Without the drafter (no network, a download not finished in time,
or `QE_FETCH_ASSETS=0`) the engine uses the MTP head, which decodes a single conversation at about 0.55-0.75x of the
drafter's speed; one log line at start says which. To place it by hand:

```bash
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir <model dir>/dflash2
```

- **When it helps:** code, math and text that repeats its context. Each step verifies 0 to 7 drafts, picked from the
  drafter's own confidence and the measured cost of each verify width: long drafts where the drafter is sure (code),
  short ones on prose. Each conversation also measures its speed and moves to the MTP head where that is faster
  (mostly prose in other languages than English). Several conversations decoding together use the MTP head.
  When the reply copies a long run of earlier text
  (a function signature, a file being edited), a single conversation also verifies up to 16 tokens copied from its
  history in one step; with long histories it asks for a longer match and pauses after a copy that did not hold.
  Since 2.7.1 drafts are also copied from the last replies to other conversations.
- **Output:** verification is unchanged (greedy and sampled), so the drafter changes speed, not the output
  distribution. Greedy text can still differ at near-ties when another number of drafts is checked in a step (another setting, another card).
- **Settings:** `--drafts mtp` turns it off, `--drafts dflash` on, and `--drafts FOLDER` names the one to use.

Same server session, 2 × RTX 3090, checkpoint A, club-3090 benchmark tools (sampled), 1.7.2:

| single-stream decode | MTP head only | DFlash2 (default) |
|---|---:|---:|
| code, tok/s | 474.7 | 607.7 (+28 %) |
| narrative, tok/s | 403.6 | 405.3 |

In other languages than English the drafter is accepted less often, so those conversations mostly stay on the MTP
head (about level with it; Polish prose measured up to 5 % slower on 2 cards).

Draft length per step (since 2.3), 1 × RTX 3090, checkpoint A-KF, greedy, single stream, same session, a development build of 2.3,
tok/s:

| prompt | fixed 5 drafts (2.2.0) | 0-7 drafts per step |
|---|---:|---:|
| short code (600 tokens) | 509.0 | 576.4 (+13 %) |
| quicksort (800 tokens) | 452.1 | 538.2 (+19 %) |
| B-tree (8,192 tokens) | 402.0 | 468.4 (+17 %) |
| narrative (1,000 tokens) | 309.2 | 323.6 (+5 %) |
| short code, 2 cards | 676.9 | 728.4 (+8 %) |

## Context up to 1M tokens

Qwen4-35B-A3B is trained for 1,048,576 positions, so `--max-ctx 1M` needs no RoPE scaling and keeps the KV cache in
GPU memory (FP8, 6.4 GB per card for one 1M conversation on 2 cards). On 2 cards the engine picks the mode from the
context: up to 786,432 it keeps D3 (prompts of up to 262,144 tokens prefill on both cards at once, longer ones with
TP2); above that it runs plain TP2, because D3's prefill workers take about 4.5 GB per card of the KV pool (1.63M ->
0.89M tokens on 24 GB cards). One card serves what its memory fits (about 512K with 16 slots; the start-up line says
so). Above 262,144 the RoPE angles are computed in double precision.

Measured on 2 × RTX 3090 (GPU P2P), checkpoint A, a needle in public source-code text:

| context | prompt | needle found | prompt time | decode at that depth |
|---|---:|---|---:|---:|
| `--max-ctx 512K` | 504,708 tokens | yes | 45 s | 308 tok/s |
| `--max-ctx 1M` | 1,040,380 tokens | yes | 123 s | 236 tok/s |

On cards with less memory the KV cache decides it. One 1M conversation takes about 6.4 GB per card of FP8 KV on 2 cards,
on top of about 14 GB per card of weights and state. By default the server keeps every expert on the cards and lowers
the context to what fits (2 x 16 GB: 696,320 tokens). Its start-up line shows the memory the fit plans for (about 20 GB
per card at 1M with 16 slots; the fit is cautious for this model) and lists the options to try, in this order:

- `--max-seqs 1` (one conversation at a time): more room, so a longer context (2 x 16 GB: 802,816 tokens).
- Keep every token of `--max-ctx 1M` ([a setting of the engine](../engine-settings.md#qwen4-35b-a3b)): the expert groups that do not fit are read from host RAM. The line
  estimates how much: on 2 x 16 GB about 5.6 of the 8.3 GB of expert groups per card with 16 slots, 4.7 GB with
  `--max-seqs 1` (measured: 5.6 / 4.6 GB). When even the part without experts (KV, slot state, dense weights) does
  not fit, the line says this option does not help. If you set it anyway, the server ignores it, logs why, and serves
  the fitted context instead of running out of memory (2 x 16 GB with 4 GB more held by other programs: about 12.7 GB
  per card needed for 1M, 11 GB free, served about 300K).

The server does not pick the second option on its own: experts read from host RAM slow decode down (see below), so
that trade is left to you.

Reported on 2 x RTX 5080 16 GB with `--max-ctx 1M --max-seqs 1` and the second option, checkpoint A: a
1,040,343-token prompt took 120 s and decode ran at about 168 tok/s, with about 3.5 GB per card of expert groups in host RAM.
D3 does not fit next to TP2 on 16 GB cards, so those cards always run plain TP2.

## Small-VRAM mode (one 8, 12 or 16 GB card)

On one card with less than 18 GiB the server switches to small-VRAM mode by itself; no flag is needed. The dense
weights, the conversation state and the KV cache stay on the card. The routed experts live in pinned host RAM, and the
ones in use are cached on the card. Every cache miss crosses PCIe, so decode is slower than on a 24 GB card. What it
changes:
- **Slots and context:** up to 4 conversations at once by default (`--max-seqs` sets the max), picked before the
  context. The context is fitted to the part of the model without experts. Since 2.1 the slots are dynamic (one at
  start, more as needed; see [dynamic slots](../api.md#serving-behaviour)), and on Linux, where the context would be
  short (8 GB), the fit counts one slot's state: the other slots get their memory from the expert cache when they are
  first used, so a higher max no longer costs context.
- **Drafts:** the MTP head instead of DFlash2. DFlash2's larger verify blocks touch more experts, which costs more
  than it gains here. Measured on a 3090 limited to the card size (a development build of 2.2; A-KF, c=1, a mix of code, math and
  prose in English and Polish), DFlash2 against MTP: 8 GB -8.4 %, 12 GB -6.6 %, 16 GB -0.8 % over the mix. On 16 GB it
  wins on English code (+11.7 %) and math (+7.9 %) and loses on other-language code (-11.3 %) and prose (-4 to -6 %),
  so for mostly English code or math on a 16 GB card it can pay to turn DFlash2 on with `--drafts dflash`.
- **Expert cache:** follows recent use faster.

The start-up log line shows the card size, the slots and these settings. If the load still runs out of memory, the
engine frees what it loaded and loads again with a smaller context (and then one slot) instead of stopping; this
happens inside the running server, the same way on Linux and Windows. `--kv-place ram` also works in this mode: the
context and the KV pool are fitted so that it starts on the first try (the pool's index keys stay in VRAM). Cards of 18 GiB and more, and three or more cards, keep the normal
rules; two cards: see the next paragraph.

**Two small cards.** Two cards whose smaller one has less than 14 GiB (2 x 8, 2 x 12, or a mixed pair such as 8 + 16 or
12 + 24 GB) run plain TP2 with this mode on each card: the context is fitted per card (each card holds half of the dense
part and of the KV cache), the expert cache settings above, and no D3 (its workers do not fit next to the model on such
cards). Slots: 16 when every slot fits at the whole context with room left for the expert cache (2 x 12 GB), else up to
4 (2 x 8 GB). Drafts: DFlash2 when each card has at least 9.4 GiB free, MTP below that (2 x 8 GB). In a mixed pair the
bigger card takes more of the expert groups (30 / 70 %, by the memory each card has left after the rest of the model;
the start-up log shows the split), so the small card
no longer holds the pair back. If the cards run out of memory while loading (for example a desktop app grows on one of
them), the engine loads again in the same process with a smaller context; if nothing fits it stops with a clear message.
`--kv-place ram` is fitted on two cards too. 2 x 16 GB keeps the normal two-card rules (every expert on the cards at
262,144 tokens). Measured on two RTX 3090s limited to 8 / 12 / 16 GB each (a development build of 2.2; A-KF, greedy, c=1, thinking
off; code / narrative reply, 512 tokens; GPU P2P on):

| cards | context at start | slots | decode code / narrative (tok/s) | first token, 8K prompt (s) |
|---|---:|---:|---:|---:|
| 2 x 8 GB | 262,144 (before: 49,152) | 4 | 256 / 212 | 0.66 (1.07 without P2P) |
| 2 x 12 GB | 262,144 | 16 | 655 / 381 | 0.63 |
| 8 + 16 GB | 262,144 | 4 | 463 / 358 | - |
| 12 + 24 GB | 262,144 | 16 | 665 / 395 | - |

On 2 x 12 GB, 8 conversations at once give 1,272 tok/s in total (time to first token 0.30 s). Without GPU P2P, 2 x 8 GB
decodes 237 / 194 tok/s; 4 conversations at once give 440 tok/s in total. Host RAM: about 7.6 GB of experts per card on
2 x 8 GB plus the n-gram table.

Measured on one RTX 3090 (PCIe 4.0 x16) with the rest of its memory taken by another process before the start
(a development build of 2.0; checkpoint A-KF, server defaults; decode = greedy, c=1, thinking off; prefill = a 7,238-token code
prompt). A real 8-16 GB card has less memory bandwidth than a 3090, so expect lower decode; an x8 slot halves the
host-link speed:

| card | context at start | slots | decode c=1, short reply (tok/s) | decode at 7K context (tok/s) | prefill (tok/s) |
|---|---:|---:|---:|---:|---:|
| 8 GB | 40,960 (2.1 on Linux: 57,344) | 4 | 75 | 54 | 5,580 |
| 12 GB | 262,144 | 4 | 145 | 98 | 7,180 |
| 16 GB | 262,144 | 4 | 207 | 184 | 10,210 |

**8 GB since 2.1 (Linux).** The context at start is 57,344 tokens at a max of 4 and also at a max of 16 (2.0:
40,960 at 4, and 16 did not start), measured with a development build of 2.1; a needle at 8K is found at 57,344. The larger KV cache
leaves less room for experts, so one conversation decodes slightly slower: 76.4 instead of 78.6 tok/s on a narrative
reply (the same build with every slot reserved at start), while 4 conversations at once are faster, 113.6 instead of
106.9 tok/s in total. The short-reply probe of the table gave 76.6 tok/s with the 2.1 build.
Windows keeps the 2.0 fit, because lazy
slot memory is off there (it needs a Linux driver feature): 40,960 tokens at the automatic max of 4, and a higher max
lowers the context or does not start on 8 GB. 12 and 16 GB already reach 262,144 tokens with every slot, so nothing
changes there.

On 8 GB, checkpoint B (dense INT4) leaves more room for experts: 83 tok/s short, 66 at 7K. Every greedy test output
matched the full-card output token for token, and a needle at 8K was found. Host RAM: the experts not on the card
(up to 16.6 GB) plus the 20.8 GB n-gram table, so 64 GB of RAM holds everything.

**Small host RAM: experts from disk (since 2.2).** When host RAM cannot hold the experts that are not on the card(s)
(for example 16 or 24 GB of RAM next to one 8-12 GB card or two 8 GB cards; with 16 GB, 2.1 refused to start), the engine
keeps every routed expert in one file on disk and only the most used ones in pinned RAM; no flag is needed, the
start-up log says `disk tier on` with the sizes. It works on one card and on two small cards.
- **The file:** written once at the first start (16.7 GB for A-KF; the first start takes longer by the write), next to
  the model when that folder is writable, else under `~/.cache/qengine/` (`%LOCALAPPDATA%\qengine` on Windows). Later starts check it against the checkpoint and reuse it; a file that does not
  match is written again. Reads go straight to RAM (`O_DIRECT`, no page cache). An NVMe drive is recommended: on a
  SATA SSD it runs, but slowly.
- **RAM given back:** when another program needs memory, the engine gives RAM-tier memory back within a step or two
  (also while idle) and keeps serving; after about 30 s with free RAM again it takes it back, step by step.
- **Prompts:** a long prompt reads each layer's experts once per prompt (8,192-row prefill batches), so the first
  token of an 8K prompt takes 1.5-2.3 s instead of several seconds.
- Windows has the same code path, but I have tested the disk tier on Linux only.
- Hosts where everything fits (32 GB and more next to an 8 GB card) never use it. Its settings: [settings of the engine](../engine-settings.md#qwen4-35b-a3b).

Measured on RTX 3090s limited to the card size, host RAM limited by a cgroup without swap, Gen4 NVMe (a development build of 2.2;
A-KF, greedy, c=1, code reply of 512 tokens; flash_run):

| card(s) | host RAM | RAM part of the experts | decode (tok/s) | first token, 8K prompt (s) |
|---|---:|---:|---:|---:|
| 8 GB | 16 GB | 3.5 GB | 37.5 | 2.30 |
| 12 GB | 16 GB | 3.5 GB | 66.6 | 1.70 |
| 8 GB | 24 GB | 10.0 GB | 68.4 | 1.46 |
| 2 x 8 GB | 16 GB | 3.5 GB | 83.3 | 1.72 |
| 2 x 8 GB | 24 GB | 10.1 GB | 211.5 | 0.85 |

With all experts in RAM (64 GB host) the same 8 GB card decodes 93.3 tok/s. The server on one 8 GB card with 16 GB of
RAM (a development build of 2.2) decodes a short reply at 38.7 tok/s; a 7,238-token prompt gets its first token after 2.9 s and
then decodes at 26.2 tok/s. On 2 x 8 GB with 16 GB of RAM: 99.4 tok/s for a short reply, 2.6 s for the 7K prompt. Every greedy output matched the all-in-RAM output token for token.

## Smaller KV cache: 4-bit (opt-in)

`--kv-bits 4` keeps the attention K/V cache in 4 bits instead of FP8 (the Flash-Next format: rows rotated by a
Hadamard transform, groups of 32 values with an fp16 scale; the MTP layer too). A token then takes 7,040 instead of
12,144 bytes (VRAM pool and `--kv-place ram` pool alike). The default stays FP8. It works with one card, two cards (TP2
and D3), small-VRAM mode, `--kv-place ram`, DFlash2 and MTP; disk-cache files of the two formats never mix.

What it buys depends on the setup:
- **One 8 GB card:** the context at start goes from 57,344 to 106,496 tokens (90,112 with `--kv-place ram`).
- **One 12-24 GB card:** the context is 262,144 either way (one card keeps a pool of one context, shared by the
  conversations); the saved memory holds more experts on the card (24 GB: 37,274 instead of 33,743 of 40,960 expert
  groups; 16 GB: 18,446 instead of 15,043).
- **Two cards:** the KV pool is sized from the memory left after the experts, so it holds 1.73x the tokens: 2 x 24 GB
  1,451,008 instead of 840,704 tokens per card, more long conversations kept on the cards.

Accuracy (A-KF, a development build of 2.3, same build): next-token KL against BF16 on the standard 10-case set 0.0742
instead of 0.0717 with FP8 (top-1 agreement 0.889 instead of 0.900); on five 64K-token windows the NLL of the text
changes by +0.003 (+-0.003) nats. Needles at 110K, 188K and 255K tokens are found.

Speed against FP8 on the same cards (A-KF, server, same session): one 24 GB card c=1 code 478.5 vs 492.1 tok/s,
narrative 270.4 vs 258.6, 4 conversations 632.7 vs 631.1 in total, a 110K-token prompt 11.2 vs 11.5 s to the first
token; two cards (D3) a short reply 337.7 vs 348.0 tok/s. One 8 GB card: a short reply 77.3 tok/s (FP8 76.5).

## Long-context decode on one card

On one card the largest cost of a long-context decode step is expert groups read from host RAM: the KV pool reserved
for the whole 262,144-token context takes memory that could hold experts. Two defaults address this:
- **The cache follows the text** (one card, Linux): while decode steps miss the expert cache often, the cache fills
  faster (the small-card policy), and returns to the normal policy when the misses fall. The output is the same
  either way.
- **Unused room holds experts:** the part of the KV pool a context does not use yet holds expert groups. When a
  growing context takes that memory back, its expert groups move elsewhere on the card instead of being dropped; empty
  places are filled with the most used experts between decode steps; and when a new long prompt would push the KV
  cache far into that memory, idle conversations move to the host-RAM archive first (least recently used first, each
  comes back with one host-to-card copy on its next turn). The full 262,144-token context stays reserved, so long
  prompts are not slowed.

Measured on 1 x RTX 3090, PCIe 4.0, checkpoint A-KF, the one-card server at its defaults, the 2.4.0
release build and the 2.5.0 build in turns in one session, 2 runs each. RULER tasks: 4 at 32K and 4 at 128K tokens,
greedy, thinking on, up to 512 tokens per reply; decode speed, median over the tasks:

| tasks | 2.4.0 | 2.5.0 |
|---|---:|---:|
| RULER, 4 tasks at 128K tokens (tok/s) | 367.4 | 439.3 (+19.6 %) |
| RULER, 4 tasks at 32K tokens (tok/s) | 456.5 | 481.7 (+5.5 %) |
| RULER, all 8 tasks (tok/s) | 421.0 | 481.1 (+14.3 %) |
| HumanEval+, 30 short coding tasks (tok/s) | 612.7 | 666.2 (+8.7 %) |

The RULER tasks were the first work of a freshly started server. Before 2.5 this speed depended on what the server had done earlier: when 4
short conversations ran first, the old engine gave 402 tok/s at 128K (one run), so the gain was about 9 % there; 2.5
gives 438-440 tok/s either way. RULER answers: 8 of 8 right in every run of both builds. HumanEval+ runs short prompts, where the gain comes from the copied
drafts; they change how many tokens one step checks, so a greedy text can differ at near-ties: 27 of 30
tasks passed instead of 28. A 253,950-token prompt, short prompts, a 27K-token prompt and 4 conversations at once keep
their speed (within 3 %, against the build before these changes).

**Since 2.7.2** the engine picks the parts of the history that a token attends to with less work. The choice and the text
are the same, bit for bit, and the longer the context, the more it brings. 1 x RTX 3090, checkpoint A-KF, engine without the server, default
settings (context 262,144, for the longer case 524,288), a development build of 2.7.2 against 2.7.1, one run per number, one
conversation with 9 later turns and replies of up to 384 tokens:

| context | point | 2.7.1 | 2.7.2 |
|---|---|---:|---:|
| 150,000 tokens | writing (tok/s) | 322.4 | 342.1 (+6.1 %) |
| 150,000 tokens | reading the later messages (tok/s) | 6,953 | 7,185 (+3.3 %) |
| 150,000 tokens | reading all of it for the first time (s) | 15.75 | 15.62 |
| 400,000 tokens | writing (tok/s) | 247.0 | 294.8 (+19.4 %) |
| 400,000 tokens | reading the later messages (tok/s) | 4,081 | 4,679 (+14.7 %) |
| 400,000 tokens | reading all of it for the first time (s) | 51.14 | 46.58 (-8.9 %) |

Eight conversations at once with one draft each write 1,002.9 instead of 959.7 tok/s in total (short contexts, engine alone), four with
50,000 tokens each 611.4 instead of 595.0. A single conversation with a short context is as fast as before (638.4 against 638.6).
On two cards the gain is small: 758.3 instead of 745.5 tok/s at 128,000 tokens (one run).

## Images

`--vision 1` turns on image input (off by default, like every model). The vision weights (0.93 GB) stay in pinned
host RAM and are moved to the card only while an image is encoded, so text-only use costs nothing (text speed and the expert cache are unchanged with `--vision 1`). Time to first token on two cards: a 1-megapixel image 0.39 s (966 tokens), 4 megapixels 1.09 s (3,901 tokens), the same image again 0.11 s (cached).

## Limits

- The MTP head ships as in the original model (a fine-tuned head is not part of this release).
- Adaptive DFlash2 draft lengths (2.3) are calibrated on greedy replies of up to 512 tokens. With sampling (temperature
  0.6) the gain is smaller (short code at the 2.2.0 level, prose +7.8 %), and long structured replies can gain less than
  a fixed long block (checkpoint B, an 8,192-token B-tree reply: -2.4 % against 2.2.0, one card).

<a id="download-and-start"></a>
## By hand

Without the setup, for those who want to see every step. [Build from source](../build.md) explains them.

One download, 46 GB (the recommended checkpoint). Host RAM: 32 GB, 64 GB recommended; with less
the experts are read [from disk](#small-vram-mode-one-8-12-or-16-gb-card) on small cards. From source, in the `QEngine` folder after
the [setup](../build.md#setup):

```bash
hf download bpx03/Qwen4-35B-A3B-KF4-DenseINT8-QEngine --exclude "qengine-assets/*" \
  --local-dir models/Qwen4-35B-A3B-KF4-DenseINT8-QEngine
./build.sh qwen4
server/run.sh --port 8080 --model models/Qwen4-35B-A3B-KF4-DenseINT8-QEngine
```

Docker: `-e QE_MODEL=/app/models/Qwen4-35B-A3B-KF4-DenseINT8-QEngine`.

The `qengine-assets/` folder (0.7 GB) is only for [converting your own model](../convert.md#what-you-download).
