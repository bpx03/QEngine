# gpt-oss-120B

Back to the [README](../../README.md).

**What it is for:** OpenAI's open model with 120 billion parameters, all of it in the memory of three cards, for chat, tools and agents. It reads text only, thinks before every
answer, and a conversation can be up to 131K tokens long. It runs from OpenAI's checkpoint as it is, [openai/gpt-oss-120b](https://huggingface.co/openai/gpt-oss-120b): MXFP4
experts, bf16 for the rest.

## What you need

- **Three NVIDIA cards with 24 GB each, RTX 3090 or 3090 Ti.** RTX 4000 cards can probably run it, a little slower, but I could not test that. RTX 5000 cards do not work. Two or four cards are not tested, and two with
  24 GB are too small for the 65 GB of weights.
- **GPU P2P between the cards is not needed.** With it the cards write into each other's memory. Without it (the
  stock GeForce driver) they exchange through RAM, with the same output bit for bit: on my cards the
  path through RAM reaches about 94 % of the speed ([numbers](#p2p-numbers)). A start-up line says which path runs.
- **RAM** only for the server and for conversations that wait (below); the model itself stays on the cards.
- Linux and an NVIDIA driver with CUDA 13.1 support, as for the other models.

## Start

```bash
./start.sh gpt-oss
```

It downloads the model (65 GB), builds the engine and starts it. [Every question explained](../start.md). Without questions: `./start.sh gpt-oss --yes`. With Docker: [Docker](#docker).

## Settings

What a setting costs is calculated for RTX 3090 cards of which one drives a desktop; the engine fits the exact values at the start. What every
option means in general: [Common options](../advanced.md#common-options).

| Setting | On this model | Card memory and RAM | Change it when |
|---|---|---|---|
| `--kv-bits 12` | how exactly conversations are stored: 16 bits (default), 12 (keys only) or 8. Distance to the exact numbers on short texts: 0.112, 0.119 and 0.174 (KLD). On texts of 32K tokens and more, 12 and 8 bits are only 0.001 to 0.003 from 16 ([more](../kv-speeds.md)) | the cards are almost full, so the room depends on your desktop. Calculated: about 133K tokens for all conversations with 16 bits, 207K with 12, 258K with 8. Measured on my computer with a desktop: 102K, 159K and 198K, and once only 30K with 16 bits, because the desktop took 0.6 GB more | you have long texts or many agents (12). 8 bits lose something on short texts |
| `--max-ctx 131K` | 131K is the most | it takes 13,824 bytes per token on the fullest card in 16 bits: 131K tokens are 1.8 GB. 12 bits: 1.2 GB, 8 bits: 0.9 GB | you want shorter ones to leave room for others |
| `--max-seqs 4` | 8 by default; more has no effect | almost none | you want fewer at once |
| `--kv-pool 100K` | room for all conversations together; by default all that is free | 100K tokens: 1.4 GB of the fullest card in 16 bits, 0.7 GB in 8 | another program needs card memory |
| `--free-vram 0.7` | 0.7 by default, one value for all cards | 1 GB more on each card leaves about 31K tokens instead of 133K (16 bits). 3 GB do not fit | the desktop needs a little more |
| `--links host` | the cards exchange through RAM, as without P2P | about 0.5 GB of RAM | you want to rule out a faulty P2P link. It keeps about 94 % of its speed |
| `--drafts off` | on by default: words copied from earlier in the conversation. It has no draft model | almost none | you compare runs |
| `--idle-ram 60` | up to 137 GB by default | what you allow; a conversation of 100K tokens takes 3.7 GB in 16 bits | other programs need the RAM |
| `--free-ram 16` | 8.6 GB by default | less for waiting conversations | other programs run short of RAM |
| `--reasoning-effort low` | low, medium (default), high. It always thinks | none | answers take too long |

Everything else that this engine knows: [Settings of single engines](../engine-settings.md#gpt-oss-120b).

## Speed and quality

Three RTX 3090: one conversation writes 301 tok/s on text and on code; 4 / 8 / 16 together 594 / 731 / 835. A prompt of 10K / 90K tokens is read at 13,280 / 5,055 tok/s. The distance to the
model in fp32 is 0.118 (KLD), with the same most likely token at 86.9 % of the places in 11 texts.

### Benchmarks

**1.5.0** (3 cards, P2P, defaults; club-3090 tools): single-stream decode narrative / code 301 /
301 tok/s, prefill 10K / 90K 13,280 / 5,055 tok/s (first token 0.74 / 17.6 s), 306 / 594 / 731 / 835 tok/s total at 1
/ 4 / 8 / 16 streams (started with 16 slots for 16).

More points (1.5.0 release build; 3 cards, defaults, greedy, engine tool, mean of two runs; the no-P2P
column with the exchange forced through RAM):

| gpt-oss-120B, 3x RTX 3090 | P2P | no P2P |
|---|---:|---:|
| single-stream decode, short context (tok/s) | 337 | 321 |
| 8 conversations at once (total output tok/s) | 1,013 | 952 |
| prefill, 10K-token prompt (tok/s) | 13,120 | 12,310 |
| ready after start, server, files in the page cache (s) | 10.6 | – |

In the release stress run a 129K-token prompt with all 8 slots busy found its needle.

Quality (1.5.0 build): every layer's output agrees with an fp32 reference of the model within the bar (worst median
row error 3.96e-4 through the decode path, 5.46e-4 through the prefill path); next-token KL against fp32 0.118 and
top-1 agreement 86.9 % on 11 items through the prefill path (0.112 through the decode path); needles at 90K: 3 of 3.

<a id="p2p-numbers"></a>**Without P2P** (a development build of 1.5.0, engine tool): 314 against 333 tok/s for one conversation, 951 against 1,009 tok/s for eight, a 10K-token prompt at 13.1K against 13.8K tok/s. The path through RAM takes the same card memory and
about 0.5 GB of pinned RAM. When the computer cannot pin that memory at the start, the engine falls back by itself (the one-lane host form, a smaller prefill chunk, pageable row copies; one WARNING line each, slower prefill) and keeps serving.

**Other cards.** The engine has code for compute capability 8.6 only (sm_86). RTX 4000 cards (8.9) can run that code too. There the output head is computed in full, because the rounding margin of its fast two-stage form is measured on 3090s only;
a start-up line says so. On my 3090s the full head makes one conversation about 6 % slower. A100 (8.0), RTX 5000 (12.0) and others are refused at the start.

**Long texts.** In a text of 94,000 tokens with 12 hidden code words it found 8, and the same 8 when the text was read again from the start. In one of 79,000 tokens it missed one of two (2.7.3).

<a id="how-it-runs"></a>
## How it works

OpenAI's gpt-oss-120B: 36 layers, 128 experts per layer (4 active per token), MXFP4 expert weights, grouped attention
with every second layer on a 128-token window, and the harmony chat format. QEngine runs it on three 24 GB cards, all of
it in VRAM, with its own engine (`src/models/gptoss`). It runs in the same server and API as the other
models, with the limits listed below.

**Model files.** The official checkpoint as OpenAI publishes it, read as it is: the MXFP4 experts and the bf16 dense
weights, nothing converted, nothing of mine to download. I tested revision `b5c939de`; the
`original/` and `metal/` folders are not needed.

The server recognises the model from `config.json` (`model_type` `gpt_oss`) and loads the gpt-oss engine
(`build_gptoss/libqgptoss.so`, built by `./build.sh gpt-oss`; the Docker image has it). Without that library the
start stops and says how to build it. The chat template is the model's own `chat_template.jinja`. The server is ready
about 11 s after start with the files in the page cache.

**What works**

- The same server and API as the other models: OpenAI `POST /v1/chat/completions` (streaming or not), Anthropic
  `POST /v1/messages` and `count_tokens`, `GET /v1/models`, `GET /health`.
- **Reasoning** always runs (the model has no off switch). `reasoning_effort` `low` / `medium` (default) / `high`;
  other APIs' names are mapped: `max` and `xhigh` to `high`, `minimal` and `none` to `low`, thinking off
  (`enable_thinking: false`) to `low`. The reasoning comes back in `reasoning_content` (OpenAI) or thinking blocks
  (Anthropic); the thinking budget (`--thinking-budget`, a request's budget) closes it at its count.
- **Tool calls** (the harmony `functions` namespace) in the OpenAI and Anthropic formats, `tool_choice` (`auto`,
  `none`, `required`, a named tool) and **structured output** (`response_format` `json_object` / `json_schema`). A
  history with several tool calls in one assistant turn (from another model) is rendered as one call and its result
  after the other, as harmony expects; several system / developer messages at the start are joined into one.
- **Several conversations at once**: 8 slots when the context per conversation is at least 32,768 tokens (the default
  131,072), else 4; they share one K/V pool (3x24 GB: 144,611 rows in bf16). Greedy and plain-temperature replies decode together in one step, and a reply's tokens are
  the same as when it runs alone. A reply that cannot grow because the pool is full ends with `finish_reason`
  `length`; a new prompt waits until the running replies have room to grow.
- **Prompt cache**: a follow-up turn reuses its conversation's K/V; a shared system prompt (tools included) is kept
  once for all conversations that start with it; idle conversations move to host RAM (`--idle-ram`, default
  137 GB, never closer than 8 GiB to `MemAvailable`; least recently used out first) and
  come back with a copy. `cache_prompt: false` forces a full prefill. The date in the system message is that of the
  conversation's first request (since 2.7.2), so a conversation is not read again after midnight;
  `chat_template_kwargs.current_date` sets another one.
- **Lookup drafts** for greedy replies: tokens that repeat earlier text (edits, code) are checked
  in one multi-row step; the text is exactly the plain greedy text.
- **Sampling**: `temperature` (default 1.0, OpenAI's recommendation), `top_p` (default 1.0), `top_k`, `min_p`, `seed`.
  Plain temperature sampling decodes at greedy speed; requests with `top_p` < 1, `top_k` or `min_p` run the full
  output head one row per step (slower: about 6 % for one conversation on my cards, more with several at once).
- **Presence / frequency penalties** (`presence_penalty`, `frequency_penalty`, OpenAI's definition: a token's logit
  drops by `frequency_penalty` times its count in the reply so far, plus `presence_penalty` once it has appeared;
  before the temperature), per conversation, on the GPU and at the plain decode speed, also for several conversations
  at once. A greedy request with a penalty takes the highest penalised logit. A reply with a penalty runs without
  lookup drafts.
- **Stop strings** (`stop`), matched in the final answer only, never in the reasoning.
- **A device fault ends the process** (exit code 75) after the open requests get an error, so llama-swap or Docker
  restarts it instead of a server that answers `/health` and fails every request.

**Known limits**

- Text only: an image part is answered with `[image omitted: this server runs without vision]` in its place. No
  logprobs (HTTP 400). No activation
  steering, no disk cache (`--disk-cache` is ignored with a start-up line).
- One tool call per reply (the model's format); the built-in `browser` and `python` tools are not run by the server.
- Constrained replies (structured output, `tool_choice` `required` / named / `none`) decode one row per step.
- The DFlash drafter is not used by the server.
- A greedy or seeded reply in a reused conversation can differ from the same prompt sent fresh where two tokens are
  nearly tied: rows computed by decode and by prefill differ in rounding. The same holds for a conversation that
  shares its beginning with another one the server still holds (the same system prompt, or just the harmony header):
  the shared rows are reused, so the rest of the prompt is computed in a call of another size, which rounds
  differently. The text is equally valid either way; requests that start from the same server state give the same
  reply.
- Context per conversation: 131,072 tokens (the model's own limit, `--max-ctx`); the pool is shared by all slots.
- The weights take nearly all of each 24 GB card, and the engine does not start with a smaller pool when a card has
  less free memory: it stops with `only 0 context rows fit in the free VRAM`. A desktop on one of the cards that uses
  about 1.6 GB still fit on my machine; about 2.7 GB did not (a smaller prefill chunk does not help then). Close
  the programs on that card, or run the desktop on another card.

## Docker

- gpt-oss-120B: mount the `openai/gpt-oss-120b` directory, e.g.
  `-v /path/to/gpt-oss-120b:/app/models/gpt-oss-120b:ro -e QE_MODEL=/app/models/gpt-oss-120b`. Options go at the end of
  the command. The image carries the gpt-oss engine for sm_86 only.

<a id="download-and-start"></a>
## By hand

Without the setup, for those who want to see every step. [Build from source](../build.md) explains them.

One download, about 65 GB. From source, in the `QEngine` folder after the [setup](../build.md#setup):

```bash
hf download openai/gpt-oss-120b --revision b5c939de --exclude "original/*" --exclude "metal/*" \
  --local-dir models/gpt-oss-120b
./build.sh gpt-oss
server/run.sh --port 8080 --model models/gpt-oss-120b
```

Docker: `-e QE_MODEL=/app/models/gpt-oss-120b`.
