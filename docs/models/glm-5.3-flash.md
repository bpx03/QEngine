# GLM-5.3-Flash

Back to the [README](../../README.md).

**What it is for:** a very large model on three cards, when the computer has 192 GB of RAM: a mixture of experts with 288 experts in each layer, 8 of them active. The experts lie in
RAM, the cards and the processor compute together. It reads text only and answers one conversation at a time; several take turns. It runs from my INT4 version
[bpx03/GLM-5.3-Flash-INT4-QEngine](https://huggingface.co/bpx03/GLM-5.3-Flash-INT4-QEngine) (experts and KDA layers in INT4), and only from that one.

## What you need

- **Three NVIDIA cards with 24 GB each** (tuned and tested on RTX 3090s). Two cards also work, with fewer expert slots
  per card (slower decode). Since 2.2 four cards work too (a community contribution: 16 attention heads and a quarter
  of the expert columns per card; I have not tested it, as I have three cards); with five or more the engine uses the
  first four.
- **GPU P2P is optional.** Without it (the stock GeForce driver) the all-reduces go through host memory and the
  prefill indexer runs on every card instead of split across them (a 32K prompt prefills about 10 % slower than with
  P2P; 2K-8K prompts and decode are about level). A start-up line says which path runs.
- **About 192 GB of host RAM**: the experts (about 157 GB) stay pinned in host RAM, plus the conversation archive
  (below, up to 32 GB by default). Less RAM means a smaller archive; the experts themselves have to fit.
- **An x86-64 CPU with AVX2.** The CPU expert lane is built twice and picks its kernels at start: AVX-512 when the
  CPU has the full Zen 4 set (with VNNI and BF16: Zen 4, Sapphire Rapids and later), else AVX2. The lane's thread placement is derived from the CPU topology at start (one log line).
- Linux and an NVIDIA driver with CUDA 13.1 support, as for the other models.

## Start

```bash
./start.sh glm
```

It downloads the model (186 GB), builds the engine and starts it. [Every question explained](../start.md). Without questions: `./start.sh glm --yes`. With Docker: [Docker](#docker).

## Settings

What a setting costs is calculated for RTX 3090 cards of which one drives a desktop; the engine fits the exact values at the start. What every
option means in general: [Common options](../advanced.md#common-options).

| Setting | On this model | Card memory and RAM | Change it when |
|---|---|---|---|
| `--max-ctx 262K` | 262K is the most | a conversation of 262K takes 3.6 GB of each card from the experts while it is answered (16 bits); short ones take almost nothing. With `--max-ctx 65536` prompts above 32K are read about 6 % faster | your prompts stay short |
| `--kv-bits 8` | how exactly conversations are stored: 16 bits (default), 8 or 4. 8 bits cost a little, 4 bits are clearly less exact. The distance to 16 bits is 0.24 to 0.35 with 8 bits and 0.32 to 0.49 with 4, depending on the texts; 16 bits are 0.15 from numbers that were not rounded ([more](../kv-cache.md#glm-53-flash)) | a conversation of 262K takes 1.7 GB of each card with 8 bits and 1.0 with 4, instead of 3.6. The rest stays with the experts | a long conversation does not fit well: 8 bits first. They also read long prompts 3 to 8 % faster ([numbers](../kv-speeds.md)) |
| `--cpu-threads 24` | by default the engine takes them from the processor's cores; at most 64, and one always stays for the thread that leads the step | none | other programs need the processor |
| `--links host` | the cards exchange through RAM, as without P2P | none | you want to rule out a faulty P2P link. A 32K prompt is read about 10 % slower |
| `--drafts off` | on by default (MTP) | not counted | you compare runs. It writes one token per step then |
| `--idle-ram 32` | 32 GB by default | what you allow; a conversation of 100K tokens takes about 1.5 GB (16 bits). The 157 GB of experts always stay in RAM | the RAM is short |
| `--max-seqs 8` | replies take turns on the cards; up to 64 | one at a time is on the cards; what waits lies in RAM | many agents. The total speed does not grow |
| `--free-ram 16` | 8 GB or 5 % of the RAM by default, the larger | less for waiting conversations | other programs run short of RAM |
| `--free-vram 1.5` | 0.3 by default, one value for all cards | what stays free is missing for the experts | the desktop stutters |
| `--cards 0,1,2` | three, or four (not tested by me). `server/run.sh` also takes fewer | fewer cards hold fewer experts | you have more than three cards |
| `--reasoning-effort low` | off, low, high, max (default) | none | answers take too long |

How the experts are divided, the length of a turn and everything else that this engine knows: [Settings of single engines](../engine-settings.md#glm-53-flash).

## Speed and quality

Three RTX 3090: one conversation writes 110 tok/s on text and 92 on code; a prompt of 10K / 90K tokens is read at 2,920 / 3,572 tok/s. The distance to the official FP8 model is
0.45, 0.54 and 0.77 (KLD) on three prompts, with the same most likely token at 79.4, 74.6 and 69.0 % of the places. That is a clear difference: the INT4 version is lossy.

### Benchmarks

**1.5.0** (3 cards, P2P, defaults; club-3090 tools): single-stream decode narrative / code 110 /
92 tok/s, prefill 10K / 90K 2,920 / 3,572 tok/s (first token 3.42 / 25.4 s), 72 / 55 / 50 / 44 tok/s total at 1 / 4 /
8 / 16 streams (replies take turns; `--max-seqs 16` for 16). Server, one conversation: prefill of an 8K / 32K /
143K-token prompt 2,996 / 3,443 / 3,917 tok/s, decode at 100K context 94.9 tok/s. Quality: next-token KL against the
official FP8 model 0.448 / 0.541 / 0.772 on three prompts (a README, a git log, an agent turn), argmax agreement 79.4
/ 74.6 / 69.0 %; 8-pack under [Quality](../benchmarks.md#quality). Ready after start: about 60 s with the files in the page cache.

<a id="how-it-runs"></a>
## How it works

Z.ai's GLM-5.3-Flash: 45 layers, 288 routed experts per layer (8 active per token) plus a shared expert, attention
layers with a sparse indexer for long prompts next to KDA linear-attention layers, and one MTP layer. QEngine runs it
on three 24 GB cards plus host RAM, with its own engine (`src/models/glm`): the experts used most often sit in VRAM, the full
set in pinned host RAM, and the rest of a step's experts run on the CPU next to the cards. It runs in the same
server and API as the other models, with the limits listed below.

**Model files.** My INT4 quant of GLM-5.3-Flash,
[bpx03/GLM-5.3-Flash-INT4-QEngine](https://huggingface.co/bpx03/GLM-5.3-Flash-INT4-QEngine)
(routed experts and KDA layers in INT4; lossy, see the limits). **The GLM engine runs only from this checkpoint**: it
holds my GPTQ INT4 experts and KDA layers in QEngine's own layout, so other GLM-5.3-Flash quants, GGUF files and the
original weights do not load.

The server recognises the model from `config.json` (`model_type` `glm5_next`) and loads the GLM engine
(`build/libqglm.so`, built by `./build.sh glm`; the Docker image has it). The MTP
draft vocabulary and the expert prior (`tools/glm/draft_vocab_49k.i32`, `tools/glm/expert_prior_gen.f32`) are read
from next to the library (`<root>/build/libqglm.so` -> `<root>/tools/glm/`); without them the engine still runs, with
the full drafter head and an empty expert cache at start (a start-up line says so). The chat template is the model's
own `chat_template.jinja`. Loading takes about 60 s with the files in the page cache.

**What works**

- The same server and API as the other models: OpenAI `POST /v1/chat/completions` (streaming or not), Anthropic
  `POST /v1/messages` and `count_tokens`, `GET /v1/models`, `GET /health`.
- **Tool calls** in the GLM format (`<tool_call>` with `<arg_key>` / `<arg_value>`), returned in the OpenAI and
  Anthropic formats; `tool_choice` `auto`, `none`, `required` and a named tool; **structured output**
  (`response_format` `json_schema` / `json_object`).
- **Reasoning** on or off (`enable_thinking`, Anthropic thinking), `reasoning_effort` as the model's template takes it
  (`low`, `high`, `max`); the thinking budget (`--thinking-budget`, a request's budget) closes the reasoning at its
  count.
- **logprobs** / `top_logprobs`, **stop strings** (`stop`) with an exact rollback of the tokens past the match.
- **Prompt cache**: a follow-up turn reuses the prefix it shares with earlier turns; idle conversations go to a
  conversation archive in pinned host RAM and come back with a copy instead of a new prefill.
- **MTP speculative decoding** with the model's own MTP layer.
- **Several conversations at once** (8 by default, `--max-seqs`): replies take turns on the GPUs. A switch parks the
  running reply between two decode steps (its state, and its expert cache contents, saved to host RAM) and resumes the
  other one exactly where it stopped, so each reply is bit-identical to the same reply served alone. A new prompt starts
  once the running reply has had its turn, so short replies end
  without a switch; long replies are sliced (2 seconds, at least 8x the measured cost of a switch: a park,
  ~0.06 s, plus the later resume, ~0.3-0.6 s, so about 4-5 s per turn). With 8 agents (agent replay: 2-16K-token
  prompts, 64-token replies) the first token comes in 13.2 s p50 instead of 28.3 s one at a time, and the total output
  is 22.4 instead of 12.6 tok/s; 4 clients with 256-token replies get the same total output as one at a time (70.5 vs
  70.7 tok/s); one conversation alone runs as before.
- **Long prompts return between layers**: the prefill runs in host slices of about one second, so the server keeps
  reporting progress; a cancel (or a client that disconnects) stops the prompt at the next layer, within about half a
  second, and the cache goes back exactly to the start of the interrupted prefill window.

**Known limits**

- **One reply decodes at a time**: several conversations share the GPUs in turns (see above), not in one batch, so the
  total output speed does not grow with the number of conversations; a switch between two long replies costs ~0.3 s
  (the expert cache contents of the reply that resumes are copied back).
- Parked replies and the snapshots of up to 3 x `--max-seqs` conversations use pinned host RAM (about 150 MB each, plus
  the archived attention rows); under host-RAM pressure a parked reply whose rows were given back is prefilled again
  (logged; that reply is then no longer bit-identical to a run alone).
- Greedy output is deterministic for the same request on the same machine and settings, but it depends on the number
  of expert slots (free VRAM, the context setting, the number of cards) and on how the prompt was split across
  prefill windows: a prompt resumed from the cache can differ in the last bits from one prefilled at once.
- Constrained replies (structured output, forced tool calls) and logprobs are slower: each step reads the full logits
  on the host.
- The default checkpoint is a lossy INT4 quant (routed experts and KDA layers).
- Text only (no image input), no presence / frequency penalties (accepted and ignored), no disk cache. Activation steering works with your own vectors (`--steer`, hidden size 4096, layers
  0..44; see [Activation steering](../advanced.md#activation-steering)); no vector is included for this model.

## Docker

- GLM-5.3-Flash: mount the `bpx03/GLM-5.3-Flash-INT4-QEngine` directory, e.g.
  `-v /path/to/GLM-5.3-Flash-INT4-QEngine:/app/models/glm:ro -e QE_MODEL=/app/models/glm`. The experts are pinned in
  host RAM (about 157 GB), so `--ipc=host --ulimit memlock=-1` matter here. Options go at the end of the command.

<a id="download-and-start"></a>
## By hand

Without the setup, for those who want to see every step. [Build from source](../build.md) explains them.

One download, about 186 GB. From source, in the `QEngine` folder after the [setup](../build.md#setup):

```bash
hf download bpx03/GLM-5.3-Flash-INT4-QEngine --local-dir models/GLM-5.3-Flash-INT4-QEngine
./build.sh glm
server/run.sh --port 8080 --model models/GLM-5.3-Flash-INT4-QEngine
```

Docker: `-e QE_MODEL=/app/models/GLM-5.3-Flash-INT4-QEngine`.
