# Inkling-2-Mini

Back to the [README](../../README.md).

**What it is for:** a small and quick model for chat and code on one RTX 3000 card with 24 GB, very near to the original. It is a mixture of experts with 26.4 billion parameters, 3.4 billion active,
whose middle layers run three times for each token. It reads text only. It runs from Thinking Machines' checkpoint
[thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (NVFP4 and MXFP8 experts as published) with two small files of mine,
[bpx03/Inkling-2-Mini-QEngine](https://huggingface.co/bpx03/Inkling-2-Mini-QEngine): the attention weights in INT8 and a DSpark drafter that I trained further.

## What you need

- **One RTX 3090 or 3090 Ti with 24 GB.** Two work with `--cards 0,1`, but only if they can exchange data directly ([P2P](../hardware.md#with-and-without-gpu-p2p)). Without it the start stops and says so. Other series do not work: the
  engine is built for compute capability 8.6 (sm_86) only. Three cards also start, with an uneven split, but I do not test that for a release.
- **RAM** only for the server and for conversations that wait (below); the model itself stays on the cards.
- Linux and an NVIDIA driver with CUDA 13.1 support, as for the other models.

## Start

```bash
./start.sh inkling
```

It downloads both parts (21.5 GB together), builds the engine and starts it on one card. [Every question explained](../start.md). Without questions: `./start.sh inkling --yes`. With
Docker: [Docker](#docker).

## Settings

What a setting costs is calculated for RTX 3090 cards of which one drives a desktop; the engine fits the exact values at the start. What every
option means in general: [Common options](../advanced.md#common-options).

| Setting | On this model | Card memory and RAM | Change it when |
|---|---|---|---|
| `--cards 0,1` | one by default; two need P2P between them | with conversations in 8 bits (the default) two cards hold about 1M tokens for all of them, one about 175K beside a desktop | you want longer conversations |
| `--max-ctx 100K` | by default as long as fits | in 8 bits it takes 18,752 bytes per token on one card, 10,432 on each of two: 100K tokens are 1.9 or 1.1 GB | you want a fixed limit |
| `--kv-bits 16` | how exactly conversations are stored: 8 bits (default), 16 or 4. 8 bits are as good as exact: the distance to 16 bits is 0.0042, and two exact computations already differ by 0.0045. 4 bits are a little less exact (0.0099) ([more](../kv-cache.md#inkling-2-mini)) | one card beside a desktop: 175K tokens with 8 bits, 95K with 16, 287K with 4. Two cards: 980K with 8, 552K with 16, more than 1M with 4 | you want the exact values (16), or even longer conversations (4). 16 bits are slower in long conversations: with 100K tokens in it, one card writes 87.9 tok/s, with 8 bits 105.8 and with 4 bits 116.1 (no drafts) |
| `--max-seqs 4` | 8 by default; more has no effect | two cards: 0.34 GB of each card for every conversation, 980K tokens with 4 conversations and 857K with 8 (stored in 8 bits). One card: only while it is used | you want more context on two cards |
| `--kv-pool 60K` | room for all conversations together; by default all that is free. `--free-vram` has no effect here | 60K tokens on one card: 1.1 GB in 8 bits, 2.1 GB in 16 | the desktop or another program needs card memory |
| `--weights original` | the attention weights as published instead of INT8 ([Dense weights](#thinking-off-dense-weights-and-slots)) | 0.3 GB of one card: 159K instead of 175K tokens (8 bits) | you want the last bit of exactness; writing is about 10 % slower |
| `--drafts off` | on by default (DSpark); also the folder of a drafter that lies elsewhere | one card: about 1 GB, so 255K tokens instead of 175K (8 bits) | you want more context, or `logprobs`, or to compare. It writes one token per step then |
| `--idle-ram 40` | up to 137 GB by default | what you allow. A conversation of 100K tokens takes 2.6 GB in 8 bits | other programs need the RAM |
| `--free-ram 16` | 8.6 GB by default: RAM that stays free, waiting conversations make room first | less for waiting conversations | other programs run short of RAM |

`--links` has no effect: two cards of this model exchange directly or not at all. Everything else that this engine knows: [Settings of single engines](../engine-settings.md#inkling-2-mini).

## Speed and quality

| RTX 3090 | 1 card | 2 cards |
|---|---:|---:|
| one conversation, text / code (tok/s) | 162 / 223 | 230 / 330 |
| reading a prompt of 10K / 90K tokens (tok/s) | 6,186 / 4,945 | 9,430 / 8,860 |

The distance to the model in fp32 is 0.00539 (KLD), with the same most likely token at 97.6 % of the places in 25K tokens. The published bf16 model itself measures 0.00592.
I measured these speeds and distances with 1.6.0 and a development build of it, with conversations in 16 bits, the default until 2.7.2. The 8 bits that are the default now differ from 16 by 0.0042, less than two computations with 16 bits differ from each other; what they do to the speed
is in [K/V formats in numbers](../kv-speeds.md).

### Benchmarks

**Development build of 1.6** (GPU 0, and GPUs 0 + 2 with P2P; defaults: INT8 dense weights, trained
drafter; engine tool, greedy):

| Inkling-2-Mini, RTX 3090 | 2 cards | 1 card |
|---|---:|---:|
| plain decode step at 512 tokens of context, no drafts (ms; tok/s) | 4.99; 200 | 7.10; 141 |
| single-stream decode with drafts, mix of 9 prompt types (prose, code, JSON, tables, edits, math; 128 tokens each, harmonic mean, tok/s) | 320 | 214 |
| prefill, 2K / 8K / 120K-token prompt, engine tool (tok/s) | 10,804 / 12,369 / 9,202 | – |
| context per conversation, default slots, conversations in 16 bits (tokens) | 565,216 (8 slots) | 122,848 (max 8, dynamic slots; a development build of 2.1) |
| ready after start, server, files in the page cache (s; 1.6.0 release candidate) | 15 | 9 |

Club-3090 tools (1.6.0 release build, server defaults; the club sampler `top_p` 0.95 / `top_k`
20 runs on the device with drafts): single-stream decode narrative / code 230 / 330 tok/s on 2 cards, 162 / 223 on one
card; prefill 10K / 90K 9,430 / 8,860 tok/s (first token 1.07 / 10.2 s) on 2 cards, 6,186 / 4,945 (1.57 / 17.6 s) on
one card; 213 / 362 / 431 tok/s total at 1 / 4 / 8 streams on 2 cards (8 slots), 147 at 1 stream on one card (2 slots).

Quality: next-token KL against an fp32 reference of the model on a 25K-token text set: 0.00539 with the
INT8 dense weights through the decode path (0.00544 through the prefill path; one card 0.00538 / 0.00558), 0.00495
with the original weights (`--weights original`); the official bf16 forward measures 0.00592 on the same set. Top-1 agreement 97.6 %.

<a id="how-it-runs"></a>
## How it works

Thinking Machines' Inkling 2 Mini: 24 layers of which layers 6-17 run three times per token (48 layer applications), a
sparse mixture of experts (26.4B parameters, 3.4B active per token) with NVFP4 experts in layers 0-19 and MXFP8 in
20-23, sliding-window attention (1,024 tokens) on 40 of the 48 applications and full attention on 8, and its own chat
format. QEngine runs the text part with its own engine (`src/models/inkling`): on one 24 GB card, or split over two cards
with tensor parallelism. Same server and API as the other models, with the limits below.

**Model files.** The official checkpoint, read as it is (I tested revision `b85c3cfa`, about 19 GB), plus two files of
mine next to it in the same directory (about 1.3 GB):

- `dense8.safetensors` (0.65 GB): the dense attention weights in INT8 with one scale per 128 inputs, rounded with GPTQ
  (error feedback against activations of public text), so decode reads fewer bytes. Without it the engine uses the
  original bf16 weights (`g15`, see the table below) and says so at start.
- `mtp_qe.safetensors` (0.64 GB): the model's DSpark drafter, fine-tuned by me on the model's own outputs (same shapes,
  less over-confident, with its own stop policy). Without it the engine uses the official `mtp.safetensors` of the
  checkpoint. Drafts never change the
  text: every drafted token is checked against the model's own choice.

The server recognises the model from `config.json` (`model_type` `inkling2_loop`) and loads the Inkling engine
(`build_srv/libqinkling.so`, built by `./build.sh inkling`; the Docker image has it). Without that
library the start stops and says how to build it. The chat template is the model's own `chat_template.jinja`. The
server is ready about 9 s (one card) or 15 s (2 cards) after start with the files in the page cache.

**What works**

- The same server and API as the other models: OpenAI `POST /v1/chat/completions` (streaming or not), Anthropic
  `POST /v1/messages` and `count_tokens`, `GET /v1/models`, `GET /health`.
- **Thinking**: the template's `reasoning_effort` (`none`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max`, or a
  number from 0 to 0.99); thinking off (`enable_thinking: false`) is effort 0; without one the model's default 0.9.
  The reasoning comes back in `reasoning_content` (OpenAI) or thinking blocks (Anthropic).
- **Tool calls** in the OpenAI and Anthropic formats (the model's `content_invoke_tool_json` messages).
- **DSpark drafts** for greedy and plain-temperature replies: the drafter proposes up to 7 tokens, one multi-row step
  checks them, and the text is exactly the text without drafts.
- **Several conversations at once**: up to 8 (when they don't fit the server serves fewer and says
  so). On one card the slots are dynamic (since 2.1): a slot's fixed state (~0.34 GB) is taken from the K/V pool only
  while the slot is used and goes back when the pool needs the room, so the max costs no context. They share one K/V
  pool, and one conversation may use all of it: per conversation up to about 1M tokens on 2 cards and 229K on one card without a desktop
  (in 8 bits, the default since 2.7.3). Replies decode together in one step,
  and a reply's tokens are the same as when it runs alone.
- **Prompt cache**: a follow-up turn reuses its conversation's K/V; idle conversations move to host RAM
  (`--idle-ram`, default 137 GB, never closer than 8 GiB to `MemAvailable`) and
  come back with a copy; after every finished reply the copy is made in the background; with `--park 1`
  (off by default) replies beyond the seats are parked in host memory.
- **Sampling**: `temperature` (default 1.0, from the model's `generation_config.json`), `top_p`, `top_k`, `min_p`,
  `seed`, presence / frequency penalties. Temperature with `top_k` up to 64, `top_p` and `min_p` is sampled on the
  GPU with drafts on, at about the greedy speed: the engine finds the exact top logits, keeps the same set as the
  usual rule (top_k, then min_p, then the smallest top_p prefix) and draws from it with seeded noise, so drafts never
  change the text and a seed gives the same reply alone or in a batch. Without `top_k` the kept set has to end
  inside the 64 most likely tokens; a token where it doesn't (`top_p` near 1 on very flat text) is picked on the CPU
  with the same rule and seed, and a conversation where that happens often runs without drafts. `top_k` above 64
  and presence / frequency penalties are picked on the CPU without drafts.

**Known limits**

- Text only: an image part is answered with `[image omitted: this server runs without vision]` in its place.
- `logprobs` (since 2.7.1) work without drafts: such a reply gets one token per step, about 88 tok/s for one conversation on one
  RTX 3090. Only the text of the reply has entries, not the reasoning.
- No structured output (HTTP 400); `tool_choice` `required` / named are not supported (`none` works:
  the reply ends at its first call); the thinking budget is ignored.
- Without GPU P2P only one card.
- One card at the default max of 8 conversations, with conversations in 16 bits: 122,848 tokens per conversation (about 229K in 8 bits, the default now), a little below 2.0's one-card
  default of 2 fixed slots (125,920). With all 8 slots in use at once
  the shared pool holds 57,344 tokens (2.0 at 8 slots: 62,464). Dynamic slots are one card only: on two cards every
  slot is reserved at start, as in 2.0.

## Thinking off, dense weights and slots

Inkling-2-Mini with thinking off runs at reasoning effort `none`, and the model still writes a short thought (one or two
sentences) before most replies; the server returns it as reasoning (`reasoning_content` / a thinking block), never
mixed into the answer.

Inkling-2-Mini lets you pick the form of its dense attention weights with `--weights`, on any card count:

| form | what it is | decode step, 2 cards / one card | quality (set-2 KL vs the FP32 reference, decode form; BF16 bar 0.00592) | context per conversation in 16 bits, 2 cards / one card |
|---|---|---|---|---|
| `--weights fast` (default) | GPTQ INT8, one scale per 128 inputs, from `dense8.safetensors` next to the checkpoint: faster, small quality loss | ~4.9 / ~7.1 ms | 0.00539 (one card 0.00538) | ~565K / ~126K |
| `--weights original` | original weights (lossless, bit-exact to the checkpoint, stored in a 12-bit form) | ~5.5 / ~8.0 ms | 0.00495 | ~544K / ~117K |

Prefill runs at about the same speed in both forms (within 1 %). Without `dense8.safetensors` the original weights are used, and the
server logs one line about it. A start-up line names the active form, `int8` or `g15`, and the served context.

Inkling-2-Mini serves up to 8 conversation slots. On one card each slot's fixed state (~0.34 GB) comes out of the K/V
pool, so since 2.1 the slots are dynamic there: the start reserves one slot's state, and a new conversation backs
another slot from the pool's top rows only when the pool keeps every resident conversation (or every idle one is busy
or likely to come back); otherwise it takes the slot of an idle conversation, which moves to the host-RAM archive. An
empty slot's state goes back to the pool when a longer prompt needs the room. Measured on one RTX 3090 with 16-bit conversations (a development build of 2.1):
122,848 tokens per conversation at the max of 8 with the drafter on (2.0: 62,432 at 8 slots, 125,920 at its
one-card default of 2); a 118K-token prompt right after 8 parallel chats ran; with all 8 slots in use the shared pool
holds 57,344 tokens (2.0 at 8 slots: 62,464). The pool moves in steps of 8,192 tokens, so the context per conversation
can be up to 8,191 tokens below what the free memory would hold. On two cards, and on a card where the slots' state cannot be taken from the pool on use (no VMM support),
Inkling-2-Mini runs 2.0's fixed slots and slot choice exactly (one card then starts from 2 slots).

After every finished reply Inkling-2-Mini copies the idle conversation to host RAM in the background. A 109K-token conversation then comes back in about 0.3 s instead of a 12.7 s prefill, and a new long
prompt that needs its room does not wait for the copy.

## Docker

- Inkling-2-Mini: mount the model directory with `dense8.safetensors` and `mtp_qe.safetensors` in it, e.g.
  `-v /path/to/Inkling-2-Mini:/app/models/inkling:ro -e QE_MODEL=/app/models/inkling`. It runs on one card (the first
  of `--gpus`) unless you name the cards (`--cards 0,1` at the end of the command: two cards, needs GPU P2P). The image
  carries the Inkling engine for sm_86 only.

<a id="download-and-start"></a>
## By hand

Without the setup, for those who want to see every step. [Build from source](../build.md) explains them.

Two downloads into the same folder, 21.5 GB together. From source, in the `QEngine` folder after the [setup](../build.md#setup):

```bash
hf download thinkingmachines/Inkling-2-Mini --revision b85c3cfa --local-dir models/Inkling-2-Mini
hf download bpx03/Inkling-2-Mini-QEngine dense8.safetensors mtp_qe.safetensors --local-dir models/Inkling-2-Mini
./build.sh inkling
server/run.sh --port 8080 --model models/Inkling-2-Mini                    # one card (GPU 0)
server/run.sh --port 8080 --model models/Inkling-2-Mini --cards 0,1     # or two cards, needs GPU P2P
```

Docker: `-e QE_MODEL=/app/models/Inkling-2-Mini`.
