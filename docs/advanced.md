# QEngine: advanced settings

`./start.sh` asks for everything most people need, and [Setup, question by question](start.md) explains each question. Look
here when you want to

- start the server by hand, from Docker or from llama-swap, and need the name of an option;
- know what an option means on your model, and what it costs in card memory and RAM;
- tune the server for many users, very long prompts or little memory;
- find out what a line in the log means ([Troubleshooting](#troubleshooting)).

The defaults are the best configuration I measured. Most of the settings below turn something off or trade one kind of speed for
another. Settings that only one engine knows (`FLASH_...`, `M5_...` and so on) are on a page of their own: [Settings of single
engines](engine-settings.md). You do not need them to use QEngine.

- [Common options](#common-options)
  - [What each option costs](#what-each-option-costs)
  - [What an option means on each model](#what-an-option-means-on-each-model)
  - [Older names](#older-names)
- [Common settings](#common-settings)
- [Image input](#image-input)
- [Context up to 1M tokens (YaRN, opt-in)](#context-up-to-1m-tokens-yarn-opt-in)
- [Server: scheduling, thinking, logs](#server-scheduling-thinking-logs)
- [Failure handling and host memory](#failure-handling-and-host-memory)
- [Disk cache](#disk-cache)
- [Converter settings](#converter-settings-toolsqengine_convertpy) ([Bring your own model](convert.md))
- [Activation steering](#activation-steering)
- [Troubleshooting](#troubleshooting)
- [Repository layout and tests](#repository-layout-and-tests)
- [Moved to the settings of single engines](#moved-to-the-settings-of-single-engines)

## Common options

An option has the same name on every model that has the function. They are the same in `./start.sh NAME --yes ...`, in
`server/run.sh ...` and at the end of a `docker run` command. When a model cannot follow an option, the server says so in one
`[settings]` line and starts as usual.

Amounts: `K` and `M` count tokens (1K = 1,024; `262K` and `256K` both mean 262,144), `GB` counts memory (1 GB = 1,000,000,000 bytes). A value for each card is a comma list
in the order of the cards; a short list repeats its last value.

| Option | What it does | Change it when |
|---|---|---|
| `--cards 0,2` | the graphics cards to use, by the numbers `nvidia-smi` shows. Default: all the model can use; Inkling-2-Mini one, DeepSeek-V4.1-Flash three | another program needs a card |
| `--free-vram 1.5` | card memory in GB that stays free for the desktop and other programs, one number for all cards or one per card (`0.5,2,0.5`) | the desktop stutters, or a game runs beside the model |
| `--max-ctx 262K` | the longest one conversation may get, in tokens | a conversation hits its limit, or the memory is short |
| `--kv-bits 4` | how exactly the conversation memory (K/V cache) is stored: 16, 8 or 4 bits (gpt-oss-120B also 12). Every model has a choice; the [default and its reason](kv-cache.md#format) differ | you want longer or more conversations in the same memory |
| `--kv-place ram` | conversations lie in RAM (`ram`) or on the cards (`vram`); three models have the choice | a long context does not fit on the cards |
| `--kv-pool 3M` | room for all conversations together: tokens (`3M`) or memory (`20GB`: of RAM with `--kv-place ram`, else of each card) | several long conversations should stay ready, or other programs need the memory |
| `--max-seqs 4` | how many conversations are answered at once; the others wait | you run many agents or users, or only one |
| `--idle-ram 40` | RAM in GB for conversations that wait for their next message; `0` = none | other programs need the RAM, or conversations are read again too often |
| `--free-ram 16` | RAM in GB that stays free for other programs; waiting conversations make room first. At least 2. Default: 8, or more on a large machine | a program that starts later runs short of RAM, or the computer begins to swap |
| `--disk-cache DIR` | keeps conversations on disk as well, over a restart. **It wears out the SSD:** each save writes the whole conversation again, 2 to 4 GB for 100K tokens ([read this first](#disk-cache)) | you restart the server often and accept the wear |
| `--split tp` | how several cards share the work: `tp` (side by side), `pp` (one after the other), `2+1`, `copies`, `auto` | long prompts on slow slots, or many short chats |
| `--links host` | how several cards exchange data: `p2p` (from card to card), `host` (through RAM), `auto` (default: what is there and works, and where it is measured, the faster one) | long prompts come out wrong, or several cards are slower than one |
| `--cpu-threads 16` | processor threads that compute the experts in RAM: GLM-5.3-Flash, DeepSeek-V4.1-Flash, and Mistral 5 Nano on one card | other programs need the processor, or replies are slower than expected |
| `--drafts off` | drafts are tokens guessed ahead and then checked, so writing is faster and the text stays the model's own. `auto` (default), `off`, `mtp` or `dflash` where a model has both, or the folder of a draft model that lies elsewhere | you compare runs, or the memory of the draft model is worth more to you |
| `--weights original` | `original`: the weights as published; `fast`: the default, some of them rounded a little | you want the last bit of exactness |
| `--sparse-prompts 1` | very long prompts are read faster and a little less exactly | documents of 512K tokens and more on Qwen3.8-27B |
| `--steer FILE` | a [steering vector](#activation-steering) for every request; `off` = none | you have a vector |
| `--vision 1` | image input | the model should see images |
| `--think 0`, `--reasoning-effort low`, `--thinking-budget 4096` | thinking off; how long it thinks; the most tokens it may think | answers take too long |
| `--port 8080`, `--host 0.0.0.0` | the address; `0.0.0.0` lets other computers in | the port is taken, or a laptop should connect |

### What each option costs

A conversation takes memory for every token it really holds, not for the longest it might get. So a large `--max-ctx` costs little while
the conversations are short, on most models.

**An example.** Muse Glimmer 1.5 on one card needs 4,256 bytes for each token. A conversation of 262,144 tokens, about 600 pages, is then
262,144 × 4,256 bytes = 1.1 GB. The same on Qwen3.8-27B with two cards and conversations in 8 bits: 262,144 × 17,408 bytes = 4.6 GB on each card.

What a conversation takes depends on its [K/V format](kv-cache.md#format), so each number has the format beside it:

| Model, K/V format | Bytes per token on each card: 1 card | 2 cards | 3 cards | A full conversation of 262K tokens, on each card | With `--kv-place ram`, in RAM |
|---|---:|---:|---:|---|---|
| Qwen4-35B-A3B, 8 bits | 12,144 | 6,072 | - | 3.2 GB on one, 1.6 GB on two | 11,440 bytes per token: 3.0 GB (little tested) |
| Qwen4-35B-A3B, 4 bits | 7,040 | 3,520 | - | 1.8 GB on one, 0.9 GB on two | 6,336 bytes per token: 1.7 GB |
| Muse Glimmer 1.5, every format | 4,256 | 2,128 | 2,128 | 1.1 GB on one, 0.6 GB on two or three | - |
| Mistral 5 Nano, 8 bits (FP8) | 5,940 | 2,970 | 1,980 (four: 1,485) | 0.5 GB on three | 4,752 bytes per token: 1.2 GB |
| Mistral 5 Nano, 4 bits | 3,636 | 1,818 | 1,212 (four: 909) | 0.3 GB on three | 2,448 bytes per token: 0.6 GB |
| Mistral 5 Nano, 16 bits | 10,404 | 5,202 | 3,468 (four: 2,601) | 0.9 GB on three | 9,216 bytes per token: 2.4 GB |
| Qwen3.8-27B, 8 bits | 34,816 | 17,408 | 11,800 | 4.6 GB on two, 3.1 GB on three | - |
| Qwen3.8-27B, 4 bits | 20,480 | 10,240 | 6,827 | 2.7 GB on two, 1.8 GB on three | - |
| Qwen3.8-27B, 16 bits | 69,632 | 34,816 | 34,816 | 9.1 GB on two and on three | - |
| Qwen3.8-Flash-Next, 8 bits | - | 7,176 | 4,784 | 1.9 GB on two, 1.3 GB on three | 13,520 bytes per token: 3.5 GB |
| Qwen3.8-Flash-Next, 4 bits | - | 4,160 | 2,773 | 1.1 GB on two, 0.7 GB on three | 7,488 bytes per token: 2.0 GB |
| gpt-oss-120B, 16 bits | - | - | 13,824 on the fullest | 1.8 GB for 131K, its most | - |
| gpt-oss-120B, 12 bits | - | - | 8,856 on the fullest | 1.2 GB for 131K | - |
| gpt-oss-120B, 8 bits | - | - | 7,128 on the fullest | 0.9 GB for 131K | - |
| Inkling-2-Mini, 8 bits | 18,752 | 10,432 | - | 4.9 GB on one, 2.7 GB on two | - |
| Inkling-2-Mini, 16 bits | 34,880 | 18,496 | - | 4.6 GB on one for 131K, 4.8 GB on two for 262K | - |
| Inkling-2-Mini, 4 bits | 11,328 | 6,720 | - | 3.0 GB on one, 1.8 GB on two | - |
| GLM-5.3-Flash, 16 bits | - | - | 13,824 | 3.6 GB while it is answered, taken from the model's experts | - |
| GLM-5.3-Flash, 8 bits | - | - | 6,528 | 1.7 GB, in the same way | - |
| GLM-5.3-Flash, 4 bits | - | - | 3,648 | 1.0 GB, in the same way | - |
| DeepSeek-V4.1-Flash, 16 bits | - | 3,200 | 3,200 | 0.85 GB with its position tables while it is answered, taken from the model's experts | - |
| DeepSeek-V4.1-Flash, 4 bits (packed) | - | about 890 | about 890 | 0.32 GB with its position tables, in the same way | - |

Mistral 5 Nano and Qwen3.8-Flash-Next with conversations in RAM also keep an index on the cards. Mistral's takes 1,224 bytes a token in every format, shared by the cards: 0.4 GB of each of three for a million tokens.

These numbers follow from the sizes in the engines (calculated, for cards of equal size). What the other options cost, also calculated, on RTX 3090 cards of which one drives a desktop, with
4 conversations at once and every model in its default K/V format unless another is named:

| Option | Card memory | RAM |
|---|---|---|
| `--max-seqs`, Muse Glimmer 1.5 | 0.1 GB of each card for every conversation that runs, beside its text | - |
| `--max-seqs`, Qwen3.8-27B | 0.1 to 0.2 GB of each card for every conversation that runs | - |
| `--max-seqs`, Inkling-2-Mini | 0.3 GB of each card for every conversation that runs | - |
| `--max-seqs`, Mistral 5 Nano | almost nothing with two or three cards | - |
| `--max-seqs`, Qwen4-35B-A3B on one card | room for each is kept, and a part of the model moves to RAM for it | 3.9 GB of the model with 4 conversations, 6.3 GB with 32 |
| `--max-seqs`, Qwen3.8-Flash-Next on three cards | the same | 11.0 GB of the model with 4 conversations, 16.8 GB with 32 |
| `--kv-pool 3M` with `--kv-place ram` | Mistral 5 Nano on three cards: 1.3 GB of each for the index. On one card 3.8 GB, which its experts then lack | Mistral 14.7 GB (FP8), Flash-Next 42.5 GB (8 bits) |
| `--free-vram` 1 GB more on each card | that GB, on every card. Room for conversations in 8 bits: Mistral on three cards 437K tokens less, Muse Glimmer on one 227K less, Qwen4 on two 157K less, Qwen3.8-27B on two 55K less | Qwen4 on one card 1.0 GB, Mistral on two 2.0 GB, Flash-Next on three 3.0 GB more of the model in RAM |
| `--idle-ram` | none | what you allow, taken while conversations wait. One of 100K tokens in the default format: 0.5 GB on Muse Glimmer, 0.8 on Mistral, 2.0 on Qwen4, 2.4 on Flash-Next, 2.6 on Inkling, 3.7 on gpt-oss, 4.0 on Qwen3.8-27B |
| `--free-ram` | none | conversations that wait get that much less |
| `--drafts off` | about 1.6 GB of one card more for conversations on Muse Glimmer 1.5, about 0.6 GB of each of three on Mistral 5 Nano, 1 GB on Inkling-2-Mini | - |
| `--links`, `--cpu-threads` | none | `--links host`: about 0.5 GB on gpt-oss-120B; not counted on the others |
| `--vision 1` | Qwen3.8-27B 1.4 GB, Flash-Next and DeepSeek 0.7 GB of one card; on Qwen4, Mistral and Glimmer only while an image is read | Mistral 3.3 GB, Glimmer 1.7 GB, DeepSeek 1.0 GB, Qwen4 0.9 GB, Flash-Next 0.8 GB for the encoder |
| `--weights original` | Mistral on three cards 0.3 GB of each: room for 0.94M tokens instead of 1.1M (8 bits). Inkling on one card 0.3 GB: 159K instead of 175K (8 bits) | - |
| `--split tp` | Qwen4 on two cards: 4.5 GB of each card go to the conversations (1.1M tokens instead of 420K, 8 bits); long prompts are read more slowly | - |
| `--steer` | at most 5 MB of each card | - |

All of these are [estimates](start.md#estimates); the engine fits the exact values when it starts. `./start.sh NAME --dry-run` with your options prints the command, and the wizard's summary shows the memory for your own cards.

### What an option means on each model

✅ works, 🟡 works with limits, ❌ no effect (the server says why in one line).

| Option | Qwen4-35B-A3B | Muse Glimmer 1.5 | Mistral 5 Nano | Qwen3.8-27B | Qwen3.8-Flash-Next | gpt-oss-120B | Inkling-2-Mini | GLM-5.3-Flash | DeepSeek-V4.1-Flash |
|---|---|---|---|---|---|---|---|---|---|
| `--cards` | ✅ 1 to 3 | ✅ 1 to 3 | ✅ 1 to 4 | ✅ 1 to 3 | ✅ 2 or more | ✅ 3 | 🟡 1; 2 with P2P | 🟡 3; 2 and 4 untested by me | 🟡 3; 2 and 4 opt-in |
| `--free-vram` (default, GB) | ✅ 0.25 | ✅ 0.6 | ✅ 0.8 (1.3 with a screen) | ✅ 1.5 | ✅ 0.25 | 🟡 0.7, one value | ❌ use a smaller `--kv-pool` | 🟡 0.3, one value | ✅ 0.6 |
| `--max-ctx` (default, most) | ✅ 262K, 1M | ✅ 262K, 1M | ✅ 262K, 1M | ✅ 262K, 1M | ✅ 262K, 1M | ✅ 131K, 131K | ✅ what fits, 1M | ✅ 262K, 262K | ✅ 262K, 1M |
| `--kv-bits` (default first) | ✅ 8, 4 | ✅ 8, 4, 16, for 39 of 52 layers | ✅ 8, 4, 16 | ✅ 8, 4, 16 | ✅ 8, 4 | ✅ 16, 12, 8 | ✅ 8, 16, 4 | ✅ 16, 8, 4 | ✅ 16, 4 (same values) |
| `--kv-place ram` | 🟡 little tested | ❌ | ✅ default on 1 and 2 cards | ❌ | ✅ needed above 262K | ❌ | ❌ | ❌ | ❌ |
| `--kv-pool` | 🟡 only in RAM | ✅ | 🟡 only in RAM (default on 1 and 2 cards); on one card it takes the place of experts | ✅ | 🟡 only in RAM | ✅ | ✅ | ❌ | ❌ |
| `--max-seqs` (default, most) | ✅ 32, 32 | ✅ 16, 32 | ✅ 32, 32 | ✅ 16, 32 | ✅ 32 (16 on 2 or 4 cards), 32 | 🟡 8, 8; the older name takes 16 | 🟡 8, 8; the older name takes 16 | 🟡 8, 64, in turns | 🟡 8, 64, in turns |
| `--idle-ram` | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| `--free-ram` | ✅ | ✅ | 🟡 for the plan at the start | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ 12.9 GB at least |
| `--disk-cache` | ✅ | ❌ | ❌ | ✅ | 🟡 experimental | ❌ | ❌ | ❌ | ❌ |
| `--split` | ✅ all ways | ❌ always side by side | ❌ always side by side | ❌ always side by side | ✅ `tp`, `pp` | ❌ always side by side | ❌ always side by side | ❌ always side by side | ❌ its own way |
| `--links` | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ❌ two cards need P2P | ✅ | ✅ |
| `--cpu-threads` | ❌ | ❌ | 🟡 one card only | ❌ | ❌ | ❌ | ❌ | ✅ at most 64 | ✅ 24 by default |
| `--drafts` (beside `auto`, `off`) | `mtp`, `dflash`, a folder | `dflash`, a folder | `mtp` | `mtp`, `dflash`, a folder | `mtp` | - | a folder | `mtp` | a folder |
| `--weights original` | ❌ other versions are downloads | ❌ | ✅ | ❌ other versions are downloads | ❌ | ❌ | ✅ | ❌ | ❌ |
| `--sparse-prompts` | built in | ❌ reads everything | built in | ✅ | built in | ❌ reads everything | ❌ reads everything | built in | built in |
| `--steer` | 🟡 never tested | ✅ | ✅ | ✅ | ✅ | ❌ | ✅ | ✅ | ✅ |
| `--vision 1` | ✅ | ✅ on by default | ✅ | ✅ | ✅ | ❌ | ❌ | ❌ | ✅ one more download |
| `--think 0` | ✅ | 🟡 served as `low` | 🟡 served as `low` | ✅ | ✅ | 🟡 served as `low` | 🟡 a short thought remains | ✅ | ✅ |
| `--reasoning-effort` (default in bold) | off, low, **high**, xhigh | low, medium, high, **xhigh** | low, **high**, max | off, low, medium, **xhigh** | off, low, medium, **xhigh** | low, **medium**, high | off, low, medium, **high**, max | off, low, high, **max** | off, low, **high**, max |
| `--thinking-budget` | 🟡 about right, not exact | ✅ | ✅ | ✅ | ✅ | ✅ | ❌ | ✅ | ✅ |

On a model with one kind of drafts its name does the same as `auto`. The formats of `--kv-bits`, what each costs in exactness, and why not every model can keep conversations in RAM: [K/V cache](kv-cache.md).

### Older names

<a id="one-name-on-every-model"></a>Before 2.7.3 most of these options had another name on each engine. The old names still work, and when both are set, the common option wins. Which one
belongs to which: [What the engines call the common options](engine-settings.md#what-the-engines-call-the-common-options).

## Common settings

The server's own settings, the same on every model. The start-up log has a `[settings]` line for each one that a model ignores
([Feature matrix](features.md)).
A value per card is a comma list in GPU order (a short list repeats its last value). The watchdog, the stream
keep-alive and the log file are under [Failure handling](#failure-handling-and-host-memory) and [Server](#server-scheduling-thinking-logs).

| setting | default | what it does |
|---|---|---|
| `QE_DEVICES` (Docker: also `QE_GPUS`) | every card (Inkling-2-Mini one, DeepSeek-V4.1-Flash three) | the cards, as `--cards`; with neither set and no `nvidia-smi`, `0,1,2` |
| `QE_START_FILE` | `1` | the server writes every start to `~/.cache/qengine/last-start.md` (and `.json`): each setting, who chose it and why, what the engine really took, every warning. It holds no folders, names or keys, so it can go into a GitHub issue. `0`, `off` or `no` = nothing is written |
| `QE_SETUP_NOTE` | set by `./start.sh` | tells the server which settings the setup chose and why, for that file: JSON such as `{"max_ctx": "why"}`, or the path of a JSON file. Nothing to set by hand |
| `server/run.sh` | - | starts the server on `127.0.0.1:8080` or the port of `--port`, from any folder (a port as the first argument works too); extra arguments go to `server/app.py` |
| `--model <dir>` (Docker `QE_MODEL`) | `models/Qwen3.8-27B-INT4` | the model directory; the engine is picked from its `config.json` (DeepSeek-V4.1-Flash: the GGUF files; Mistral 5 Nano: `params.json` and `tekken.json`) |
| `--reasoning-effort` / `QE_REASONING_EFFORT` | the template's (`xhigh`) | default effort: `xhigh`, `high` / `max` (= `xhigh`), `medium`, `low`, `minimal` (= `low`), `none` (thinking off). Qwen4-35B-A3B: its template's levels `xhigh`, `high` (its default), `low` and `off` (thinking off); `medium` = `high`, `max` = `xhigh`, `minimal` = `low` |
| `--thinking-budget` / `QE_THINKING_BUDGET` | `0` (off) | default thinking budget in tokens, or one per effort (`low:4096,medium:16384,xhigh:32768[,default:N]`) |
| `QE_THINK_TAIL` | `auto` | room kept for the answer: 1/8 of `max_tokens` but at least 512 tokens and at most half of `max_tokens` (64 to 2048 tokens); a number; `0` = off |
| `QE_THINK_LOOP_GUARD` | Qwen4-35B-A3B `1`, the other models `0` | inside the thinking, a cycle of 2 or 3 tokens repeated 4 times in a row, or one token repeated 8 times in a row, where every token holds a letter and the cycle holds at least 2 letters (any script), gets the same close as a thinking budget (with its own wrap-up sentence), and the model goes on to its answer; a run whose text also stands in the request's prompt (a quoted hash, key or sequence) is not counted while the prompt holds as many copies; one log line per close (`[think] loop guard: request ...`); `0` = off, `1` = on (since 2.6.0 on by default for Qwen4-35B-A3B only, the one model that looped) |
| `--empty-retry` / `QE_EMPTY_RETRY` | `2` | resample a non-streamed empty reply up to N times; `0` = off |
| `--temperature`, `--top-p`, `--top-k`, `--min-p` | model card, per mode: `1.0`, `0.95`, `20`, `0` thinking; `0.7`, `0.80`, `20`, `0` non-thinking | sampling defaults for requests that send none; a set value applies to both modes. `0` is a value: `--top-k 0` = no top-k cut, `--top-p 0` = greedy ([sampling](api.md#api)) |
| `--presence-penalty` / `QE_PRESENCE_PENALTY` | model card, per mode: `0` thinking, `1.5` non-thinking | presence penalty for sampled requests that send none; a set value applies to both modes |
| `--frequency-penalty` / `QE_FREQUENCY_PENALTY` | `0` | frequency penalty for sampled requests that send none |
| `--logit-bias-file` / `QE_LOGIT_BIAS_FILE` | none | JSON file `{"token id": bias}`: the default [`logit_bias`](api.md#api) of every request, on both APIs (`-100` bans a token); a request's own map wins token by token. A file with a wrong id or value stops the start with a message ([example](#ban-a-script-or-other-tokens-logit_bias)) |
| `--served-name` | per model | the model id in the API |
| `--host`, `--port`, `--metrics-port` | `127.0.0.1`, `8080`, `9393` | where the API and the monitoring listen (`--metrics-port 0` = off) |
| `QE_API_KEY` | none (off) | require an API key on every route of the API port except `GET /health` (main server, replica router and DSV4-legacy, including `/`, `/v1/models`, `/props`, `/v1/steering`, `/replicas`, OpenAI and Anthropic; `GET /health` stays public for liveness and readiness probes such as llama-swap): `Authorization: Bearer <key>` or `x-api-key: <key>`; a missing or wrong key gets HTTP 401 (OpenAI shape, or Anthropic shape on `/v1/messages` and `/v1/messages/count_tokens`). Leading/trailing whitespace is stripped; control characters are refused at start. The value is left out of the start-up and fault logs. Keys travel in HTTP headers, so use TLS (a reverse proxy) outside a trusted network. The separate monitoring port (`9393`) is **not** protected by it and includes `POST /api/reset`: keep it on loopback (`--metrics-host 127.0.0.1`) or turn it off (`--metrics-port 0`) when publishing the API |
| `QE_PORT`, `QE_METRICS_PORT` (Docker) | `8080`, `9393` | the ports the API and the monitoring listen on inside the container (publish them with `-p`) |
| `QE_STEERING` (Docker) | `0` | `1`: the included steering vector is the default; `<name>`: that vector |

<a id="archive-default"></a>**Archive size by default (27B, Flash-Next, Qwen4, Mistral 5 Nano).** Idle conversations
wait in an archive in RAM. Without `--idle-ram` its size comes from the RAM of the computer. At start the engine plans its host memory: the reserve
for the system, the server process, what the model itself keeps in RAM (pinned buffers, Flash-Next's experts and n-gram
table, a KV pool in RAM) and a free margin. The archive gets a third of what is left after that and after the pinned
system prompts. It never gets less than the old fixed size (27B 32 GiB, Flash-Next and Qwen4 48 GB, Mistral 5 Nano
128 GiB) when that still fits. On a small machine it gets whatever is left. The other two thirds stay free for the page
cache (model files, the next model you load) and for a second server on the same machine. The start-up line
`host RAM plan: ...` shows the size, for example on a 256 GB machine with 3 cards:

| model | archive | on a 64 GB machine | on a 512 GB machine |
|---|---|---|---|
| Qwen3.8-27B | 64.5 GB | under 32 GB | about 145 GB |
| Qwen3.8-Flash-Next | 50.6 GB | about 18 GB | about 130 GB |
| Qwen4-35B-A3B (2 cards) | 65.6 GB | about 20 GB | about 145 GB |
| Mistral 5 Nano | 137.4 GB (128 GiB) | about 45 GB | about 155 GB |

A set `--idle-ram` is used as it is, with a warning when it does not fit. Either way
the archive stays below `MemAvailable` minus the margin while it fills ([host RAM safety](#host-ram-safety)).

### Ban a script or other tokens (`logit_bias`)

Qwen4-35B-A3B sometimes puts single Chinese characters into German or Portuguese answers. If your deployment never needs them, ban every token that can
write one. This script makes the list from the model's tokenizer; change `RANGES` for another script:

```python
# ban_script.py MODEL_DIR OUT.json: every token that holds a Han character, or the first bytes of one
import json, sys
from tokenizers import Tokenizer

RANGES = [(0x3400, 0x4DBF), (0x4E00, 0x9FFF), (0xF900, 0xFAFF), (0x20000, 0x323AF)]  # Han; Hangul: (0xAC00, 0xD7A3)
starts = {chr(c).encode()[:n] for a, b in RANGES for c in range(a, b + 1) for n in (1, 2, 3) if n < len(chr(c).encode())}
keep = [*range(33, 127), *range(161, 173), *range(174, 256)]  # byte-level BPE: how the vocabulary spells each byte
byte = {chr(b): b for b in keep}
byte.update({chr(256 + i): b for i, b in enumerate(b for b in range(256) if b not in keep)})

tok = Tokenizer.from_file(sys.argv[1] + "/tokenizer.json")
special, bans = tok.get_added_tokens_decoder(), {}
for text, i in tok.get_vocab().items():
    if i in special:
        continue
    raw = bytes(byte[c] for c in text)
    if any(a <= ord(c) <= b for c in raw.decode("utf-8", "ignore") for a, b in RANGES) or any(raw[-n:] in starts for n in (1, 2, 3)):
        bans[str(i)] = -100
json.dump(bans, open(sys.argv[2], "w"))
print(len(bans), "tokens banned")
```

```
python3 ban_script.py models/Qwen4-A-KF han.json        # 55,663 tokens banned
server/run.sh --port 8080 --model models/Qwen4-A-KF --logit-bias-file han.json
```

The list has to hold the byte pieces too: without them the model can spell a banned character from its bytes.

Measured on Qwen4-35B-A3B A-KF (two RTX 3090, a development build of 2.5), thinking on, the same 20 German prompts: 17 of 20 answers with Chinese characters
without the list, 0 of 20 with it; ten Portuguese prompts: 5 of 10 and 0 of 10. Over 80 German, Portuguese and English replies per side, no reply looped
and 2 hit `max_tokens`, with the list and without.

Speed with the list as the server default, 512-token replies: one card 270 tok/s at one conversation and 613 at four (272 and 608 without the list), two
cards 367 and 830 (371 and 841), at most 1.3 % less. Sent with every request instead, the 1 MB list cost 2 to 5 %, so use the file for a list this long.

The list stops the characters, not the mixing of languages: sometimes an English word stands where a Chinese one would have been. A request that has to
write Chinese sends those ids with `0`, or goes to a server without the list.

## Image input

With `--vision 1` (the Qwen models; the other models follow below):

| variable | default | what it does |
|---|---|---|
| `QE_VISION_STREAM` | Qwen3.8-Flash-Next `1`, Qwen3.8-27B `0` | `1` keeps the encoder's block weights in pinned host RAM and copies them to the GPU during each encode; `0` keeps them on the GPU (same encode speed, ~0.77 GB more VRAM on that card, about 4 % lower Flash-Next agent throughput at 8 concurrent requests). |
| `QE_VISION_DTYPE` | Flash-Next `fp16`, 27B `bf16` | Precision of the encoder's matrix products (`fp16` or `bf16`); on Flash-Next `bf16` is less accurate at the same speed. |
| `QE_VISION_RES32` | Flash-Next `1`, 27B `0` | `1` keeps the encoder's residual stream in fp32. `0` only for comparison. |
| `QE_VISION_CACHE_MB` | `2048` | Host-RAM cache of encoded images, so an image repeated in a conversation is encoded once. Raise it when conversations carry many distinct images. |
| `QE_VISION_RETRY_S` | `60` | Seconds between retries of an encoder that failed on the GPU. A CUDA error or out-of-memory in the encoder first frees its memory, has the engine lend room and retries once (one `vision: encoder CUDA error` log line). Only if that fails too is the encoder marked unavailable: image requests get HTTP 503 while text is served as usual, `/health` says `degraded` with `vision: broken`, and the encoder is tried again at most this often. |

`--vision-device` picks the GPU of the encoder (default: the last one; DeepSeek-V4.1-Flash: the first), `--max-image-pixels` the largest image
(default 4.2 MPix = 4,096 image tokens; larger images are downscaled). `--min-image-pixels` (Qwen models, since 2.7.1; default: the
checkpoint's own minimum, 65,536) scales smaller images up to that area before they are encoded, for screenshots whose
details are too small to be read: `--min-image-pixels 2359296` turns a 963 x 547 screenshot from 510 image tokens into
2,368. It never goes past `--max-image-pixels`; `/api/stats` counts the enlarged images in `vision.floored`.

How it works on Flash-Next: the same 27-block vision tower as the 27B, fp16 matrix products with an fp32 residual
stream. The block weights stay in pinned host memory (~0.8 GB) and are copied to the GPU block by block while the
previous block computes, so the GPU keeps only ~0.65 GB for the encoder. Image tokens get the model's 3-D
(time, height, width) M-RoPE positions in the sparse-attention layers, their indexer and the MTP layer; the n-gram table
sees `<|image_pad|>` for image tokens, as in the reference implementation. Image tokens take part in prefix reuse,
checkpoints and the RAM archive, keyed on the image content. Document / file parts become a short
"[document omitted …]" note. A non-finite fp16 output (not seen in testing) is re-encoded in bf16.

Measured (3× RTX 3090, a development build before 1.3.1): encoder output against Hugging Face transformers in fp32, per-token cosine
min 0.996 / mean 0.99998; a 1,437-token prompt with a 1600×900 screenshot reaches its first token in about 0.7 s;
agent throughput at 8 at once 536 tok/s with `--vision 1` against 537 without it. Against an fp32 reference of the
whole model, the next-token distributions after an image prompt differ more than after a text prompt (mean KL 0.014
vs 0.003 over 33 positions). These models take no videos. No vision quality benchmark yet.

**Mistral 5 Nano** has its own encoder (Pixtral form, 1.67B parameters, fp16 matrix products with an fp32 residual).
Its weights (3.3 GB) stay in host RAM and stream to the cards for each image. The server reads them in the background
after the start, while nobody asks for anything; an image that comes earlier waits for the rest of them. Images that
arrive together share one pass, and larger ones are computed on several cards. The memory comes from what is free beside
the K/V pool, else from free pages of the pool, which it gets back afterwards. For five minutes after an image some of the
weights may stay in free VRAM, so that the next image is faster. They leave as soon as something else needs the room, and
none stay on a card that drives a display. Images from earlier turns are not decoded again. The settings of this encoder
(`QE_VISION_DTYPE`, `QE_VISION_CARDS`, `QE_VISION_KEEP_S`, `QE_VISION_WAIT_S`) are in the
[Mistral 5 Nano table](engine-settings.md#mistral-5-nano). `QE_VISION_CACHE_MB`, `QE_VISION_RETRY_S` and `--vision-device` work as above; `QE_VISION_STREAM` and
`QE_VISION_RES32` do not apply. The long side of an image is scaled down to 1540 pixels, or to the square root of
`--max-image-pixels` if that is smaller; an image of 1540 x 1540 takes 3,080 prompt tokens.

**DeepSeek-V4.1-Flash** (since 2.7.1) has its own encoder too, with weights that are [a download of their own](models/deepseek-v4.1-flash.md#images).
`QE_VISION_DTYPE`, `QE_VISION_CACHE_MB`, `QE_VISION_RETRY_S` and `--vision-device` work ([defaults](engine-settings.md#deepseek-v41-flash)); `QE_VISION_STREAM`,
`QE_VISION_RES32`, `--max-image-pixels` and `--min-image-pixels` do not apply. An image takes at most 1,024 prompt tokens.

**Muse Glimmer 1.5** has its encoder inside the engine. Images and [videos](models/muse-glimmer-1.5.md#videos) are on without
`--vision 1` and need no PyTorch. Images need Pillow. Videos need OpenCV (`opencv-python-headless`) or, where that is missing, the programs
`ffmpeg` and `ffprobe` on the PATH; `requirements.txt` has Pillow and OpenCV. The weights (1.7 GB) go to host RAM after the start, once
nobody has asked for anything for 10 seconds, or with an image that comes earlier. They are copied to a card only while they are used, and
the memory for the work is borrowed from the K/V cache. An image is computed on the first card, the frames of a video on all cards
(`QE_VISION_CARDS`, [below](engine-settings.md#muse-glimmer-15)). `--max-image-pixels` works as above (one token per 28 x 28 pixels, at most 4,096 per image);
two frames of a video take at most 256 tokens, fewer only with a limit below 200,704 pixels. The other settings of this section do not apply.

## Context up to 1M tokens (YaRN, opt-in)

Qwen3.8-Flash-Next is trained for 262,144 tokens. Its model card extends that to about 1M with YaRN RoPE scaling
(factor 4, original context 262,144). QEngine applies it only on request:

```bash
./start.sh flash-next --max-ctx 1M --kv-place ram
server/run.sh --port 8080 --model models/Qwen3.8-Flash-Next-QE-INT4 --max-ctx 1M --kv-place ram      # by hand
```

- A `--max-ctx` above 262,144 turns YaRN on with factor `context / 262,144`: 4 for `1M` (1,048,576 tokens), 2 for
  `512K`. The model card suggests a factor that fits your typical length.
- It needs `--kv-place ram`, because the VRAM pool holds 262,144 tokens. Without it the server stays at 262,144 and
  logs a line.
- YaRN is static: it applies to every request of that server, short ones too. The card warns that this can lower
  quality on short texts. In my checks at 16K the answers stayed the same (a needle, a 160-token continuation, a
  coding answer that was worded differently but just as good). Still, use it only on a server that is meant for
  long documents. The default (262,144, native RoPE) is unchanged, bit for bit.
- YaRN changes the 12 sparse-attention layers, their indexer and the MTP layer. The DeltaNet layers have no
  positions.

Measured on RTX 3090 cards (a development build of 1.3.2) with `flash_run`, `--ctx 1048576` (factor 4), needle in the middle of
source-code text:

| cards | prompt | needle found | prompt time | decode, single stream |
|---:|---:|---|---:|---:|
| 3 | 524,288 tokens | yes | 114 s (4.6K tok/s) | 175 tok/s |
| 3 | 1,040,000 tokens | yes | 278 s (3.7K tok/s) | 140 tok/s |
| 2 | 1,040,000 tokens | yes | 547 s (1.9K tok/s) | 79 tok/s |

On 2 cards, decode at 1M is limited by the expert cache: with its smaller budget about half of the cold expert
groups a step needs come from host memory.

Memory for one 1M-token conversation:

- **Host RAM:** 13,520 bytes per token, so about **14.2 GB per 1M tokens**. This is the pool of
  `--kv-place ram` (`--kv-pool`, at least the context), pinned at start. It comes on top of the usual host memory (the
  52 GB n-gram table and the archive). The host-RAM plan counts it: on a host that is short of RAM the pool gets
  smaller first (never below one window), before the n-gram table leaves pinned memory.
- **VRAM per card (3 cards):** 291 MB of indexer keys, plus a block cache of up to 3.5 GB (calculated; 886 MB up to 2.7.0,
  with which the speeds here were measured) while the long context runs. The per-position buffers sized for 1M also cut the expert cache by about 3.5 GB per card, though their
  unused part is lent back to it. Short-request decode on such a server was about 1 % slower (347 vs 351 tok/s).
- **VRAM per card (2 cards):** each card holds half of the positions, so it needs 436 MB of indexer keys plus the
  same block cache, and the expert cache shrinks by about 5.6 GB per card (from 15.8 to 10.1 GB). Short-request
  decode on such a server was about 2 % slower (283 vs 289 tok/s).

### Qwen3.8-27B with YaRN

Qwen3.8-27B is also trained for 262,144 tokens, and its model card gives the same YaRN recipe (factor 4, original
context 262,144). QEngine applies it the same way, only on request, with the KV cache in VRAM:

```bash
server/run.sh --port 8080 --model models/Qwen3.8-27B-INT4 --max-ctx 1M
```

- A `--max-ctx` above 262,144 turns YaRN on with factor `context / 262,144`. The default (262,144, native RoPE) is unchanged, bit for bit.
- YaRN changes the 16 attention layers and the MTP layer. The DeltaNet layers have no positions.
- The context is capped by the KV pool in VRAM (34,816 bytes per token over all cards): on 3 cards the pool holds
  1,232,896 tokens, so one 1M conversation fits. On 2 cards use `--max-ctx 512K`:
  the pool holds 623,616 tokens. A larger `--max-ctx` is lowered at start to what one conversation can reach in the pool, and the YaRN
  factor with it (logged), since static YaRN should be no larger than needed.
- A `config.json` edited as the model card describes (`rope_type: yarn`, `factor`, `original_max_position_embeddings`)
  is honoured: YaRN with that factor on every request.
- Archives in the disk cache (`--disk-cache`) record the YaRN factor: a server with another factor or native RoPE
  does not reuse them.
- At 16K the outputs with YaRN on matched those with it off (a needle, a 160-token continuation, a coding answer
  worded slightly differently). As with Flash-Next, use it only on a server meant for long documents.

Measured on 3 RTX 3090 cards (a development build of 1.3.5), `--max-ctx 1M` (factor 4), needle in the middle of source-code text:

| prompt | needle found | prompt time | decode, single stream |
|---:|---|---:|---:|
| 524,288 tokens | yes | 225 s (2.3K tok/s) | 155 tok/s |
| 1,040,000 tokens | yes | 736 s (1.4K tok/s) | 106 tok/s |

<a id="sparse-attention-for-long-prompts-opt-in"></a>**Very long prompts on Qwen3.8-27B.** `--sparse-prompts 1` makes the attention of long prompts sparse: a prompt of 524,288
tokens takes 103 to 114 s instead of 225 s, one of 1,040,000 tokens 239 s instead of 736 s, and writing at that depth is about twice as fast
(three RTX 3090, a development build of 1.3.5). Each token then reads a few thousand of its keys instead of all, so it is less exact. It costs about 0.5 GB on each
card and needs GPU P2P. How it works, its limits and what I checked: [Sparse
attention](engine-settings.md#sparse-attention-for-long-prompts-opt-in).

## Server: scheduling, thinking, logs

| setting | default | what it does |
|---|---|---|
| `--prefill-chunk` | `2048` (Flash-Next with copy-bound prefill passes: `4096`; Mistral 5 Nano `8192`; Muse Glimmer 1.5 `2048`, on one card `1024`, and `8192` while no reply is running) | prompt chunk (tokens) between decode bursts of the running conversations (`0`: a prompt is prefilled at once) larger chunks finish cold long prompts sooner when many arrive at once (most with experts in host RAM, where every pass brings the experts over the link again), at the cost of longer pauses for the conversations decoding on the same card: e.g. 0.28 s at 2048, 0.52 s at 8192, 0.96 s at 16384 in a community 24 GB replica run. The default favours interactive use; batch-style agent loads can use 8192 |
| `--prefill-chunk-idle` | Flash-Next `4096`, gpt-oss-120B and Inkling-2-Mini `10240`, others = `--prefill-chunk` | chunk while nothing else decodes or waits |
| `--prefill-share` | `0.5` | share of the GPU time running conversations keep while another prompt is prefilled (27B and Flash-Next on 3+ cards: the upper bound of the queue-aware split) |
| `--prefill-share-min` | 27B and Mistral 5 Nano `0.10`, Muse Glimmer 1.5 on two and three cards `0.10`, Flash-Next `0.10` (TP mode on 3+ cards), else = `--prefill-share` | queue-aware split: the running conversations' floor share over the last 2 s, and the lower bound of their share by head count while a long prompt is prefilled; Flash-Next (shared prefill batches): while the prompts to prefill next are short, the running conversations get this share after every pass, and requests that arrive meanwhile join the next shared batch. Equal to `--prefill-share` = the fixed split of 1.3.6 and earlier (also Flash-Next on 2 cards and in mode B, not measured there) |
| `--prefill-short` | `4096` | queue-aware split: a prompt with at most this many tokens to prefill counts as short (27B: its passes run back to back with one decode step between them, and it may start between the chunks of a longer one; Flash-Next: the fixed `--prefill-share-min` window after every pass) |
| `--park` | 27B `1`; Flash-Next `1` on 3+ cards in `tp` mode; else `0` | when more requests are open than there are decode seats and the seats are full, a reply gets its first token from one of the `--park-reserve` seats kept for prompts and is then parked in host memory (its KV rows and recurrent state, plus the next step's drafts; it resumes bit-identical, greedy and sampled replies alike), resuming oldest first when a decode seat frees; `0`: such requests wait for a seat before their prefill, as in 1.3.6. Not for replies with structured output, logprobs, images or a tool-choice ban (27B: nor steering). Flash-Next: parked replies hold at most 3/4 of the host archive (`--idle-ram`); past that a reply waits for a seat as before |
| `--park-reserve` | 27B `2`, Flash-Next `4` | seats kept for prompts while replies are parked (`--park`); Flash-Next's prompts on them share prefill passes |
| `--prefill-aging` | `4000` | queue order: least prefill work first; every second of waiting counts as this many tokens |
| `--burst-wait` | `5` | ms an idle server waits after the first request of a burst (at most 30 ms), so the burst shares one prefill batch; `0` = start at once |
| `--preempt-max` / `--preempt-min` | `1024` / `8192` (Flash-Next with `--long-share` on: `8192` / not used; 27B with the queue-aware split: `--prefill-short` instead, `--preempt-max 0` still turns cut-ins off) | a queued request with at most this many tokens to prefill starts between the chunks of a prefill with at least `--preempt-min` tokens left |
| `--long-share` | Flash-Next with copy-bound prefill passes: `0.5`, else `0` | Flash-Next shared prefill batches: a request with up to `--preempt-max` tokens to prefill (a tool result of a cached conversation) joins the next batch at once, and the longest prompt in flight keeps this share of the batch rows, so its time grows at most about 2x while others keep cutting in. A request that cannot join (too large, a new image) and has waited `--backfill-wait` seconds stops new joins until it starts. `0` = the older rule (cut-ins up to 1024 tokens, once per `--preempt-min` tokens of the long prompt) |
| `--cutin-images` | `1` (every model with image input) | `1` = a text message in a conversation with an earlier image starts between the chunks of another conversation's long prompt, within the same limits as any other text, as long as its images are still in the caches. `0` = a request with an image anywhere in its conversation waits until no other prompt is being read. A request with a new image waits in both cases. No gain with `--split pp`, where prompts queue one behind the other, nor on DeepSeek beside a long prompt that started alone: it is read in one piece, and text waits for it too. Beside a running reply it helps there too (first token 4.6 s instead of 26 s in a test); every message that cuts in, with an image or without, makes the long prompt a little longer |
| `--backfill-wait` | `30` | seconds a request that does not fit the pool lets smaller ones start first; `0` = strict order |
| `--pause-wait` | `3` | seconds a request that does not fit the pool waits before it pauses the most recently admitted decoding conversations (never while one is paused already: that one resumes first) |
| `--fill-passes` | `0` | Flash-Next shared prefill batches with `--long-share` on: `1` = the other prompts in flight take each batch first, oldest first, and the longest prompt fills the rest of every pass, keeping at least `--long-share` of its rows; `0` = the long prompt gets whole passes while it is owed its share (measured better for short appends). While a prompt with images or a forced format (JSON, tool choice, logprobs) is being read, the rule of `0` holds |
| `--main-bonus` | ignored | removed (no main-thread priority); still accepted so old command lines start, with a one-line note |
| `--main-agent-re` / `QE_MAIN_AGENT_RE` | auto | regex for the main agent thread (system prompt or tool names); a label for logs and `/api/stats`, no scheduling effect |
| `--bg-archive` | `64` | MB per GPU per step of archiving idle conversations while the server is idle; `0` = archive only when a slot is taken |
| `--sort-tools` | `1` | render tools sorted by name with sorted JSON keys (`0`: the client's order) |
| `QE_TOOL_BAN` | `1` | `tool_choice: none` bans the tool-call token in the normal decode path; `0` = the constrained mask path as before (only for debugging) |
| `QE_FORCED_CLOSE_BATCH` | `1` | when a reply reaches its thinking budget, the server hands the closing tokens (`</think>` and what follows) to the engine as forced tokens of the normal batched step instead of stepping that reply alone; `0` = the old one-reply path (only for debugging) |
| `QE_EFFORT_BY_MODEL` | unset | `name=effort,...`: requests that name such a model think at that effort whatever they send, e.g. `qe-off=none,qe-low=low` for llama-swap aliases of one server; other names keep their own setting |
| `QE_SAMPLING_THINKING` / `QE_SAMPLING_NON_THINKING` | unset | sampling defaults per mode, e.g. `temperature=0.6,top_p=0.95,top_k=20`; values a request sends win |
| `QE_LOG_EFFORT` | unset | log which thinking setting each request resolved to |
| `QE_JSON_WS` | auto | JSON layout structured output allows: schemas that name their properties get the compact `json.dumps` layout (`", "` / `": "`, no free whitespace), free-form objects any whitespace; `compact` or `flexible` forces one layout for every schema |
| `QE_JSON_UESC` | `none` | `\uXXXX` escapes in structured-output strings: `none` = no `\u` escapes (the model writes the UTF-8 character), `all` = any escape (valid JSON, but escaped non-ASCII text costs about 2x the tokens), `control` = llguidance's default (for reference only) |
| `--drop-empty-turns` | Flash-Next `1`, 27B `0` | leave earlier reasoning-only assistant turns out of the prompt |
| `--merge-system` | Flash-Next `1`, 27B `0` | merge several leading system messages into one |
| `--loop-guard-tokens` | `600` | end a reply whose last N tokens are one short fragment repeated; `0` = off |
| `--loop-guard-turns` / `QE_LOOP_GUARD_TURNS` | `3` on Qwen4-35B-A3B, `0` on the other models (since 2.6.0) | cross-turn loop guard after N turns that repeat earlier (reply, tool result) turns, one call or a cycle (tool calls must match exactly, ids included, a shell call's `description` ignored; results must be the same non-empty text, in full); guarded at N, 2N and 4N turns, then every 24 turns; `0` = off, else 2 to 24 (the flag with another value stops the start, the env value warns and keeps the model's default) |
| `--loop-guard-think` / `QE_LOOP_GUARD_THINK` | `2048` | a guarded turn of a request without thinking is generated with reasoning on, at most N reasoning tokens on top of `max_tokens` (stop sequences apply to the answer only); `0` = off |
| `--loop-guard-penalty` / `QE_LOOP_GUARD_PENALTY` | `1.5` | presence penalty of a guarded turn (2.0 from twice the turn count) |
| `--loop-guard-note` / `QE_LOOP_GUARD_NOTE` | `1` | append a short server note to the latest tool result of a guarded turn; `0` = off |
| `QE_GEN_TURNS_TOKENS` | `8000000` | token ids of recent generated turns kept (about 32 MB; on Mistral 5 Nano and Muse Glimmer 1.5 each reply counts 200 tokens more, for what it takes beside its tokens), so an old turn that holds a real control token tokenizes the same when the client resends it, instead of being prefilled again |
| `QE_PROMPT_KEEP` | `1` | the server keeps the messages of the latest conversations and what it made of them (up to about 128 MB of messages and 128 MB of finished prompt text), so a new turn is prepared from its new messages only, not from the whole history again. It saves milliseconds per turn in long conversations; the prompt and its tokens are the same. The finished text is kept for the chat templates the server knows; any other template is rendered whole each time. `0` = every request is prepared from the start, and `QE_PROMPT_THREAD` is off too |
| `QE_PROMPT_THREAD` | `1` | a request with more than 32 KB of new text is prepared in a thread of its own, so the replies of other conversations go on streaming meanwhile. `0` = it is prepared in the server's main loop |
| `QE_GC_FREEZE` | `1` | after the start, Python's garbage collector no longer looks through the objects that stay for good; its full passes stopped everything for 25 to 31 ms on my machine. `0` = as before |
| `QE_TURN_KEY_CANON` | `1` | a resent assistant turn finds its generated tokens even when the client re-serialized its tool-call `arguments` with the keys in another order (values must be unchanged), so the reply is not prefilled again; the diag log calls such a turn `REPLY_REORDERED` (`REPLY_CHANGED` when the text really differs). `0`: the turn must come back in the generated key order |
| `QE_STATS_LOG` | `1` | per-request statistics lines; `0` = off |
| `QE_DIAG_LOG` | `~/.local/state/qengine/diag.log` | file of anomalies worth a look (the server's own reply prefilled again, a reply sent back different from what was generated, tool calls without their required arguments), also printed to the log; full texts go to `raw/` next to it; an empty value (`QE_DIAG_LOG=`) turns the file off, the lines still go to the log |
| `--log-file` / `QE_LOG_FILE` | `auto` (`~/.cache/qengine/logs/<name>.log`; the profiles of the Windows installer: [`%LOCALAPPDATA%\QEngine\logs`](windows.md#logs)) | persistent log path; the last line of a run, `output closed`, says how the server ended; `--log-file ''`, or the value `0`, `off` or `none`, turns it off (an empty `QE_LOG_FILE` counts as unset: the log stays on) |
| `--log-mb` / `QE_LOG_MB` | `64` (the profiles of the Windows installer: `16`) | size before the log is rotated (3 old files kept) |
| `--stats-file` | `~/.cache/qengine/stats.json` | all-time monitoring totals |
| `--metrics-host` | `127.0.0.1` | address the monitoring port listens on (the Docker image sets `0.0.0.0` inside the container) |
| `--engine-lib` / `QE_LIB` | `build/libqengine.so` (27B), `build/libqflash.so` (Flash-Next), `build/libqglm.so` (GLM-5.3-Flash), `build_gptoss/libqgptoss.so` (gpt-oss-120B), `build_srv/libqinkling.so` (Inkling-2-Mini), `build_mistral5/libqmistral5.so` (Mistral 5 Nano, for one to four cards), `build_glimmer/libqglimmer.so` (Muse Glimmer 1.5); DeepSeek-V4.1-Flash: `QE_DSV4_LIB` | the engine shared library to load |
| `--disk-cache DIR`, `--disk-cache-gb`, `--persist-idle` | off, `200`, `120` | **wears out the SSD** ([warning](#disk-cache)); persistent prompt cache (both models; Flash-Next: see [Disk cache](#disk-cache)), its size, and the idle seconds before live conversations are saved; on the 27B, steered conversations are not saved, and a conversation attached to a shared system prompt (`QE_SHARE_PREFIX=1`, the default) is saved with that system prompt in its own file (each file restores alone; it is larger by the system prompt's rows: 0.41 GB for a 7K-token system prompt on one card, so a 7K-token conversation file is about 0.75 GB). `--disk-eager` writes after every reply (see [Disk cache](#disk-cache)). The flag also moves the start-up cache there. `QE_DISK_CACHE` alone (without the flag) turns the 27B's persistent prompt cache on in that directory (size `QE_DISK_CACHE_GB`, `200`); on Flash-Next it moves only the start-up cache |

Per-request statistics lines, e.g.:

```
[stats] SpecDecoding metrics: Mean acceptance length: 3.21, Accepted throughput: 99.80 tokens/s, Drafted throughput: 131.20 tokens/s, Accepted: 482 tokens, Drafted: 634 tokens, Avg Draft acceptance rate: 76.0% (MTP 401/517, lookup 81/117, 150 steps)
[stats] prompt eval time =     412.31 ms /  8192 tokens (    0.05 ms per token, 19868.31 tokens per second)
[stats]        eval time =    4829.10 ms /   632 tokens (    7.64 ms per token,   130.87 tokens per second)
```

Drafts count MTP and lookup drafts; the mean acceptance length is tokens per verify step. The prompt line counts the
tokens actually computed (cached prefix tokens excluded).

`/api/stats` counters (monitoring port): `version` and `build` (the release, e.g. `1.3.4.2`, and the engine's build hash;
since 1.3.4.2, shown in the qetop and dashboard headers), `thinking` (`requests_with_budget`, `forced_budget`, `forced_max_tokens`,
`forced_failed`, `empty_replies`, `empty_stop`, `empty_length`, `empty_after_forced_close`, `empty_retried`,
`empty_retry_recovered`, `empty_retry_exhausted`; since 1.3.4.3 `budget_default` (the `--thinking-budget` number or
per-effort map), `effort_rules` (how the chat template names efforts) and `budget_from` (thinking replies per budget
source: `request`, `effort:<level>`, `default`, `off`, `none`; an empty-reply retry counts again)), `history_drops` (reasoning-only turns left out; since 1.3.4.2, earlier `history`), `parallel` (Flash-Next
mode, reason, probe numbers), `graphs` (Flash-Next cached CUDA graphs per card: `est_mb`, `peak_mb`, `budget_mb`,
`budget_evictions`, `evicted`, `too_big`, `oom`, `eager`, `pf_eager` (prompt steps run without a graph because their
shape did not come back within `FLASH_PFGRAPH_WINDOW`), `pf_noroom` (prompt steps without a graph because the decode
graphs keep the room); a fast-growing `budget_evictions` under steady traffic means
`FLASH_GRAPH_MB` is too small for the working set).

## Failure handling and host memory

| setting | default | what it does |
|---|---|---|
| `QE_HANG_S` | `180` | no scheduler progress for this long: open requests fail at once, new ones are refused, diagnostics, exit 75. Also active during a shutdown, with twice the time. A process paused for longer (`docker pause`, SIGSTOP) also exits when it resumes. `0` = off |
| `QE_SSE_KEEPALIVE` | `10` | streamed replies (OpenAI and Anthropic APIs, every model): after this many seconds without an event the server sends a keep-alive, the SSE comment `: keep-alive` (OpenAI) or a `ping` event (Anthropic), so proxies and clients with a read timeout keep a stream whose request is queued, prefilled or waits for its turn (GLM / DSV4 time slicing), also while the reply's text is held back (a tool call being generated, hidden reasoning). Non-streamed replies send nothing until the end. `0` = off (for clients that parse every line as JSON) |
| `QE_HANG_DIAG_S` | `30` | time the watchdog gives its diagnostics (stacks, `nvidia-smi`) before the exit |
| `QE_HANG_PERSIST_S` | `3600` | watchdog limit while conversations are saved to `--disk-cache` |
| `QE_HANG_PREFILL_TPS` | `250` | DeepSeek-V4.1-Flash: an engine call that may prefill gets `QE_HANG_S` plus its tokens at this rate before the watchdog acts (a 262K-token prompt: about 20 min) |
| `QE_DISK_FLUSH_S` | `600` | Flash-Next `--disk-cache`: how long the exit waits for the files in the queue |
| `QE_EXIT_HOOK_S` | `5` | on a fatal engine error, the time the server gets to send the open requests their error |
| `QE_START_RETRY_S` | `60` | how long a start refused for lack of room waits for a running conversation to finish; then it ends with an error |
| `QE_NO_ROOM_S` | `10` | how long a queued request that fits nowhere waits with nothing running (27B: the KV pool shrank because another process took VRAM); then it ends with an error, and the server keeps serving; `0` = no deadline |
| `QE_NO_PROGRESS_STEPS` / `QE_NO_PROGRESS_S` | `64` / `10` | a conversation without a token for this many steps and seconds (not paused) fails with an error; either `0` = off |
| `QE_GPU_LOCK_WAIT_S` | `60` | 27B and Flash-Next (the other engines take no GPU lock): at start, wait for a previous engine that is still exiting, also one in another container (the old name `FLASH_PIN_WAIT_S` is still read when this one is not set); `0` = fail at once |
| `QE_ALLOW_SHARED_GPU` | `0` | 27B and Flash-Next: `1` skips the one-engine-per-GPU lock (`~/.cache/qengine/locks/`); GLM-5.3-Flash, DeepSeek-V4.1-Flash, gpt-oss-120b and Inkling-2-Mini take no lock |
| `QE_COLL_TIMEOUT_MS` | `20000` | 27B and Flash-Next: every wait of a GPU for another card's data (all-reduces, exchanges) is bounded (GLM-5.3-Flash: its prefill all-reduces only; its decode all-reduce waits are not bounded by this setting); past this many ms the process stops with `qengine: collective timeout: GPUx (rank r) waited ... s in ...` and exits with code 75. Raise it (e.g. `120000`) to see whether a stall clears on its own; `0` = off |
| `QE_LOG_ASYNC` | `1` | Flash-Next: the engine's log lines go to a memory buffer and a writer thread passes them on to stdout / stderr, so a slow log reader (a stalled `tee`, a rate-limited journal) never holds up a GPU step; before this, such a stall could end the process with a collective timeout at a slot hand-off ([#32](https://github.com/bpx03/QEngine/issues/32)). On every exit path, including a crash signal, the buffered lines are written out first (at most 5 s when the reader takes nothing). `0`: plain blocking writes (off-switch) |
| `QE_LOG_BUF_MB` | `64` | with `QE_LOG_ASYNC=1`: buffered log bytes per stream while the reader is behind; past this, lines are dropped and counted (`[qengine] log: N bytes dropped`) |
| `QE_CORE_DUMP` | `0` | `1` keeps core dumps of a crash (off: writing the core of a process with tens of GB of pinned memory took minutes and held the GPUs); a crash prints native and Python stacks to the log either way. In the Docker image too: its init (tini) keeps the server from being PID 1. Where the core goes is the host's `kernel.core_pattern` (a file path there is a path inside the container); the container's core limit must allow it (Docker's default usually does; otherwise `--ulimit core=-1`) |
| `--free-ram` | while serving max(8 GB, 5 % of RAM), at the start max(8 GB, 8 % of RAM) | free RAM (`MemAvailable`) the archives keep while serving; below it they stop growing and give memory back. The plan at the start leaves it out too when it sizes the n-gram table, the archive and the pinned prompts ([Host memory](hardware.md#host-memory-flash-next)). The two amounts can be set apart in the [engine settings](engine-settings.md#what-the-engines-call-the-common-options) |
| `QE_MEMP` | `1` | both models: the runtime host-memory pressure response ([Host RAM safety](#host-ram-safety) below). A background thread watches the kernel's memory pressure (`/proc/pressure/memory`), the swap-in rate and `MemAvailable`; under pressure the engine gives memory back in stages, one log line each (`host memory pressure: stage N (...)`), and returns to normal slowly once the host stays calm. `0` = off (only the `MemAvailable` margin acts, as in 1.3.6) |
| `QE_MEMP_MAX_STAGE` | `5` | the deepest stage the response may reach: 1 hold growth, 2 free archive slabs back, 3 shrink the archive, 4 drop pinned prompts, 5 (Flash-Next) unpin the n-gram table (rows from the page cache, as the start-up fallback; it stays there until the next start). 27B stops at 3 |
| `QE_MEMP_SOME_PCT` / `QE_MEMP_FULL_PCT` | `10` / `5` | pressure thresholds: share of time at least one task (some) or every task (full, the faster escalation) waited for memory over the last ~1 s / 10 s. They count only while free RAM is within `QE_MEMP_RECOVER_GB` of the margin (the kernel's figure is host-wide: another program re-reading files on a roomy host is not a reason to shed) |
| `QE_MEMP_SAMPLE_MS` | `1000` | how often the pressure response reads its counters (at least 50) |
| `QE_MEMP_SWAPIN_MBS` | `8` | swap-in rate (MB/s) that counts as pressure while free RAM is near the margin (`4x`: the faster escalation) |
| `QE_MEMP_ESCALATE_S` / `QE_MEMP_RECOVER_S` | `3` / `30` | under pressure, the next action (or stage) after this many seconds (1 s when severe); back one stage per this many seconds of calm (doubled, up to 8x, when pressure returns soon after a step back) |
| `QE_MEMP_STEP_GB` / `QE_MEMP_RECOVER_GB` | `4` / max(4, margin / 2) | archive or pinned-prompt memory given back per action; how far above the margin (`--free-ram`) free RAM must be to count as calm |
| `QE_RAM_WAIT_S` | `20` | Flash-Next and Qwen4-35B-A3B, at start: seconds the host-RAM plan waits for free RAM (`MemAvailable`) when it is short of the full plan, as long as it rises or while the previous QEngine server on these cards is still exiting with 1 GB or more on them; `0` plans at once ([Host memory](hardware.md#host-memory-flash-next)) |
| `QE_HOST_BASE_GB` | `6` | host-RAM plan: RAM counted for the server process (Python, vision encoder, CUDA) |
| `QE_LOAD_DROP` | Flash-Next `1`, 27B auto | during the load, a layer's model-file pages leave the page cache once every card has read that layer, so the files do not fill RAM next to the memory being pinned (in a memory-limited container this took the kernel's direct reclaim to its limit). Flash-Next: on (its n-gram table keeps its pages; `FLASH_WEIGHTS_COLD=0` turns it off too). 27B auto: on only when free RAM is short of the files plus the default archive and pinned prompts; otherwise the files stay cached for a quick restart. `0` = off, `1` = on |

<a id="host-ram-safety"></a>**Host RAM safety.** The archives (`--idle-ram`) never take the machine below
`MemAvailable` minus the margin of `--free-ram`: pinning stops there and the archive's budget shrinks, with a log line
(`archive: host memory low, budget capped at …`). When another process takes memory later, the archive gives it back
(free pinned memory first, then conversations in eviction order, one at a time until the host is above the margin)
instead of the kernel's OOM killer ending the server. Free RAM alone reacts late (by the time it is below the margin the host may
already swap), so near the margin the engine also watches the kernel's memory-pressure stall times and the swap-in rate
(`QE_MEMP`, on by default). Under pressure it acts in stages, each with a log line: it stops growing (no pinning, the
archive capped at its size), returns the archive's free pinned memory, shrinks the archive a few GB at a time (least
recently used conversations first), drops pinned system prompts, and as the last step on Flash-Next unpins the n-gram
table, whose rows then come from the page cache (the same bytes, so replies don't change; decode is a few percent slower
until the next start). Every unpin runs between GPU steps. When the host has stayed calm for 30 s it steps back one
stage at a time, and growth resumes at the end; `/api/stats` shows the stage under `host_memory.pressure`. Pinning at start that finds no host memory (for example right after a crash) is retried for up to a
minute, and the log names the processes holding the most memory. On Flash-Next, pinned system prompts go only after
every conversation copy. When the Flash-Next archive is full, whole conversations go in the same order (least recently
used first, every conversation alike); nothing is trimmed, a conversation stays complete or goes.

**Known limitation (Flash-Next): under host RAM pressure the archive can lose more than it gives back.** Pinned archive
memory is held in 1 GB slabs, conversations share slabs, and a slab goes back to the system only when it is completely
empty. So when another program takes host RAM and the archive must give back 1 GB, it may have to drop several
conversations first; in simulation, 1.9 to 11.9 GB of conversations for 1 GB returned. The engine keeps serving, each
dropped conversation is logged and is recomputed when it returns, and output stays correct. A full archive with RAM to
spare doesn't do this, since new writes reuse the free room inside slabs. To avoid it, set `--idle-ram` so the
archive stays below what your machine can spare with your other programs running (RAM minus their use minus
`--free-ram`).

## Disk cache

> [!WARNING]
> **This wears out your SSD.** A save does not add what is new: it writes the **whole conversation again**, 2 to 4 GB for one of 100K tokens. It saves after two minutes without a request, when a conversation
> leaves the cards, and at the end. One long conversation with 30 pauses a day is 60 to 120 GB of writing a day; several agents write several times that. Compare it with the written terabytes (TBW) that the maker
> of your drive allows. `--disk-eager` is worse: it writes everything again after **every reply**.
>
> You rarely need it. Conversations that wait are kept in RAM on every model, without any wear, and are lost only when the server restarts. If you do want it, use a drive that you can spare, a hard disk for example, or save
> less often with a larger `--persist-idle` (seconds).

`--disk-cache DIR` keeps conversations in files under `DIR`, so they survive a restart. It is off by default, and without the
flag nothing changes. On Flash-Next it is experimental (1.3.5.3).

Flash-Next, what it does:

- **When it writes.** When a conversation leaves VRAM (at most once a minute per conversation), after `--persist-idle` seconds
  with no request, and at shutdown (a second Ctrl-C or `docker stop` ends the wait; give `docker stop` a longer `-t`). The writes
  run in the background and do not hold up requests. So the guarantee is a graceful restart: a `kill -9` (or a crash or power
  loss) before the next of these writes loses what the conversation added since its last file. `--disk-eager` closes that
  window (below). Conversations under 2048 tokens are not written. Steered conversations are, and each file records its steering: the vector's name and contents, mode, layers and scale.
- **What comes back.** A prompt that matches a file further than anything in memory reads it back into the host archive: all of
  it when the conversation continues, or only the part up to the last checkpoint in the match, e.g. the end of a shared
  system prompt. Other conversations keep generating during the read. After 30 seconds the prompt prefills instead.
- **Which files are used.** Only files from the same engine build, the same weights (path, size and date of each file), the
  same number of cards, the same layout (`tp` and `pp` don't share files, as in the archive), the same YaRN factor. A steered file serves only requests with the same vector contents, mode, layers and scale, and an unsteered file only unsteered requests. A changed or removed vector means its files are no longer used, while unsteered files stay usable. A file
  from an earlier version is not used, so an upgrade starts empty. Files from another configuration are kept and go first
  when room is needed. A truncated or damaged file is refused and removed, checked by a checksum on every read, and the prompt
  prefills.
- **Size.** Each conversation's file holds its KV (about 13.5 KB per token with the default FP8 KV) and a few recurrent states
  (the end state and the kept checkpoints, a fixed amount per state), so short files are dominated by the states: 1.08 GB for
  a 27K-token conversation (about 42 KB per token at that length), about 2.3 GB at 95K tokens (measured). A read-back copies
  less than the file: only what the prompt needs, e.g. 0.51 GB of the 27K file (the KV and one state). The cache stays below
  `--disk-cache-gb` and keeps 1 GB free on the disk; the least recently used file goes first.
- **When the disk fails.** A directory it can't write, a full disk or a write error costs only the cache. A warning goes to
  the log and the server keeps serving. After a failed write, it tries again after a minute, then less often.

**`--disk-eager` (opt-in, Qwen3.8-27B and Flash-Next).** With `--disk-cache`, each conversation is also written right after
every finished reply: the server copies it to the host archive while it is idle and the file goes to the background writer.
Requests are not held up (the copy runs between requests in small pieces; the write is off the request path): in a tight
agent loop at ~106K tokens the time to first token stayed at 0.09 s on Flash-Next (3 cards) and 0.08 s on the 27B at 33K.
At most one write per conversation runs at a time; a newer one waits and replaces a queued older one, so back-to-back
turns write about every other turn on Flash-Next (2.2 GB per file at 106K); the 27B with half-second tool gaps wrote a
file after every turn (1.8 GB at 33K, 0.2 s after the reply). A `kill -9` after that keeps the last turn. At most 8
writes wait in the queue; past that a conversation keeps its previous file and the newer one is written at the next
save. The old file of a conversation is deleted only after its newer file is on the drive. The cost is disk wear: the whole conversation file is rewritten after every turn (several GB per turn for
a long agent session), which is why it is off by default.

Not covered: conversations that didn't fit the host archive are not written, a file is rewritten whole each time, and
one server per directory (a second one runs without the cache and says so).

The limits of these writes are in [Settings of single engines](engine-settings.md#disk-cache-of-qwen4-35b-a3b-and-flash-next).

## Converter settings (`tools/qengine_convert.py`)

The converter's options beyond the [guide](convert.md). Flags go to the subcommand (`convert`, `report`, ...).

| setting | default | what it does |
|---|---|---|
| `--target FAMILY:FORMAT` | the family's recommended one (`qwen4:a-kf`, `q27:int4`, ...) | output format; `targets` lists them |
| `--mode auto\|exact\|fast\|quality` | `auto` (exact for W4A16 sources, fast for BF16) | how changed tensors are quantized |
| `--base DIR`, `--manifest FILE` | -, `DIR/qengine-assets/qengine_manifest.json` (else `DIR/qengine_manifest.json`) | (fast, quality) the official checkpoint and its manifest |
| `--trust-base` | off | skip the sha256 of the base's files against the manifest (sizes, headers and the checkpoint id are still checked) |
| `--no-delta` | off | quantize every unit the source holds again instead of reusing unchanged official codes |
| `--lora DIR`, `--lora-id ID`, `--source-id ID` | - | a PEFT adapter merged into `--src`; identities written into the record |
| `--hessians FILE` | - | (quality) the base's layer-mean Hessians instead of a calibration forward |
| `--calib FILE` | - | (quality) calibration cases `[{id, token_ids}]` (`calib build`) for a forward of the source |
| `--device cpu\|cuda:N` | `cpu` | (quality) where the forward and GPTQ run; N in PCI order; GPU steps take the `--gpu-lock` flock. `--hessians`, `--calib`, `--device`, `--work`, `--keep-work`, `--threads` and `--ref-python` are refused without `--mode quality` |
| `--work DIR`, `--keep-work` | `<out>.work`, off | (quality) work directory (new, empty or the tool's own; resumed by content key, removed after success) |
| `--threads N` | all | (quality) CPU threads of the forward / GPTQ (the A / B recipe uses 8 host threads on a GPU, part of its bit identity) |
| `--ref-python PATH` | `.venv-ref/bin/python` | (quality, report) the Python with torch + transformers (requirements-ref.txt) |
| `--gpu-lock FILE` | `<repo>/.gpu.lock` | (quality, report, assets) flock that serializes GPU jobs; a `.gpu.priority` file next to it makes them wait (`QE_IGNORE_PRIORITY=1` overrides) |
| `--llama-swap URL` / `QE_LLAMA_SWAP_URL` | none | (quality, report, assets) wait while this llama-swap has a model loaded; report `--llama-swap-mode unload` asks it to unload instead |
| `--workers N` | `8` | parallel writers (fast mode, the Flash-Next backend) |
| `--kv-from DIR` | `models/Qwen3.8-27B-INT4` | (27B) checkpoint whose FP8 KV scales and tokenizer files are copied (`''` = none; in Docker give `/models/...`) |
| `--extras-from DIR`, `--no-extras` | the `--kv-from` checkpoint, off | (27B) where the tuned extras (`model_mtp_ft.safetensors`, `token_rank.bin`) are taken from when their shapes fit; `--no-extras` copies none |
| `--tokenizer-from auto\|ref\|src` | `auto` | (27B) tokenizer files from the reference checkpoint or the source (`auto`: the reference's when they are equal) |
| `--mtp-dequant` | off | (27B) write every quantized MTP projection as BF16 (the engine rounds it to INT4 again at load) instead of keeping the 4-bit symmetric group-128 ones packed with their own codes |
| `--dflash DIR` | `QE_DFLASH`, else a `dflash2/` next to the output or the reference, else `~/.cache/qengine/dflash2` | (27B) the DFlash2 drafter whose config is checked against the import (the server fetches the drafter; nothing is copied) |
| `--force` | off | (27B) `--out` may hold an earlier import |
| `--dense-gptq DIR` | - | (`qfn:*`) calibrated `dense_LXX.safetensors` for the shared expert and PLE k / v instead of RTN |
| `--verify N` | 8 (27B), 4 (Flash-Next) | (exact) matrices checked bit for bit while writing |
| `--checkpoint-id ID` | derived from the source id, the tool version and the recipe | `qengine_checkpoint` of the output (never the base's) |
| `--no-verify-out` | off | skip the format check of the output after `convert` |
| `QE_W8Q` | `build/qe_w8q` | (`qfn:d2`) the engine's INT8 kernel binary that stores the DeltaNet projections |
| `QE_CONV_THREADS` | `6` | (Flash-Next backend) torch threads per layer worker |
| `QE_NGRAM_EXTERNAL=1` | off | (Flash-Next backend) index an existing `ngram_int8.safetensors` instead of linking the source's BF16 shards |
| report `--kl-cases FILE`, `--kl-ids LIST\|qwen4` | -, all cases | KL cases and the ones to use |
| report `--ref-base DIR` | - | stored reference rows of the base for the KL cases (skips that CPU reference) |
| report `--quick`, `--fresh`, `--merge-loss` | off | no KL part; ignore cached results; also measure the LoRA merge's bf16 rounding |
| report `--port N`, `--dev N`, `--prompts DIR`, `--ref-threads N` | `8181`, `0`, built-in, all | server port of the start check, GPU, speed prompts (`code_en.txt` / `narr_en.txt` token ids), reference threads |
| report `--official DIR`, `--base-src DIR`, `--name TAG` | -, `--src`, the model directory's name | the conversion's base (survived share), the BF16 the official checkpoint was made from, the file tag in the work directory |
| report `--llama-swap-mode wait\|unload` | `wait` | wait while llama-swap has a model loaded, or ask it to unload |
| `verify DIR --full`, `--samples N` | off, `4` | decode every quantized tensor whole; layers sampled otherwise |
| `calib build --budget N`, `--maxlen N`, `--seed N`, `--exclude FILE` | `300000`, `2048`, `0`, - | tokens in all, longest sequence, the shuffle seed, an evaluation case file whose 12-grams the set leaves out (repeatable) |
| `manifest --base-id ID`, `--source-id ID` | the checkpoint id or directory name, the source directory name | the ids written into a manifest (the source is identified by its index sha256) |
| `assets --source-id ID`, `--base-id TARGET=ID`, `--made DATE`, `--work DIR`, `--threads N` | the directory name, the target's official repo, none, `<out>.work`, all | release assets: the ids, an optional date in the Hessian files, the work directory (resumed), CPU threads |
| `index DIR --out FILE` / `--write` | print counts | rebuild `model.safetensors.index.json` from the files (a linked index is replaced, never written through); exit 0, or 2 on an unreadable directory or file header |

## Activation steering

Qwen3.8-27B, Qwen3.8-Flash-Next, DeepSeek-V4.1-Flash, GLM-5.3-Flash, Inkling-2-Mini, Mistral 5 Nano and Muse Glimmer 1.5 can steer the model with control vectors: a direction per
layer (or one direction for all layers) that is added to the residual stream at a layer's output (`add`), or whose
component is removed from it (`project`). A vector changes one documented trait of
the replies (for example the answer language or the tone) without changing the prompt.

### Loading vectors

`--steer FILE` loads one vector for every request ([Common options](#common-options)). That is all most people need:

```bash
./start.sh flash-next --steer vectors/refusal_projection.gguf
```

For several vectors, from which each request picks one, there are the variables below.

Vectors are loaded when the server starts; a vector that fails a check is not loaded (see below), and one asked for explicitly stops the start with the reason. Without these
variables nothing is loaded and the engine runs exactly as without the feature.

| variable | meaning |
|---|---|
| `--steer <file.gguf>[:scale]` (an option) | one vector file (its sidecar: `<file>.json`, or `QE_STEER_META=<path>`); the optional scale replaces the sidecar's default. A single vector is also the default vector |
| `QE_STEER_DIR=<dir>` | every `*.gguf` in the directory, each with its sidecar; names must be unique. The file of `--steer` may lie there too: it is loaded once |
| `QE_STEER_DEFAULT=<name>` | the vector applied to requests without a `steering` field (default: the vector of `--steer` when it is the only one loaded, else none; `off` = none) |

The log shows one line per vector (`steering: <file>, mode=…, layers lo..hi …`).

`build/flash_run` (Flash-Next, `flash_run_q35` for Qwen4-35B-A3B) loads vectors with the same variables, but it has no
requests, so these pick the run's selection (the server ignores them; use the request's `steering` field there):

| variable | default | meaning |
|---|---|---|
| `QE_STEER_VEC=<name>` | the default vector (the only one, when one is loaded) | the vector of the run |
| `QE_STEER_OFF` | `0` | `1`: no vector |
| `QE_STEER_MODE` | the vector's | `add` or `project` |
| `QE_STEER_LAYERS=lo:hi` | the mode's range | the layer range |
| `QE_STEER_SCALE` | `1` | multiplies the mode's default scale |

### Vector format

- **`<name>.gguf`**: a llama.cpp control-vector file: GGUF version 3, `general.architecture = "controlvector"`,
  `controlvector.layer_count`, and one F32 tensor `direction.<L>` of shape `[hidden_size]` per layer `L` (a contiguous
  range; 27B: hidden size 5120, layers 0..63; Flash-Next: 2560, layers 0..47; DeepSeek-V4.1-Flash: 5120, layers
  0..39; GLM-5.3-Flash: 4096, layers 0..44; Inkling-2-Mini: 2304, layers 0..47 = the 48 layer visits, see below). `direction.L` acts at layer `L`. With the sidecar's `"dir": "shared"` the file holds exactly one tensor
  (`controlvector.layer_count` 1, any index) and that one direction applies at every layer (a directional-ablation
  vector fitted at one layer); layer ranges then cover all layers of the model.
- **`<name>.json`** (the sidecar), required: `direction` (how the vector was measured), `effects.intended` (the
  behaviour change it is meant to cause), `mode` (`"add"` or `"project"`, the default mode). Optional: `name`,
  `description`, `scale` (default 1), `layer_range` `[lo, hi]`, `per_layer_strength` `{"L": alpha}`, `modes`
  (`{"<other mode>": {"layer_range", "scale", "per_layer_strength"}}`), `hidden_size`, `compatibility.model`
  (one checkpoint or a list: matched against the checkpoint's `qengine_checkpoint` in its `config.json`, e.g.
  `bpx03/Qwen3.8-Flash-Next-QEngine@1.3.4.1`; checkpoints without that field are matched by directory name),
  `vector_file_sha256` (checked when present), `dir` (`"per-layer"`, the default, or `"shared"`). For a GGUF model
  directory without `config.json` (DeepSeek-V4.1-Flash) `compatibility.model` is matched against the directory name
  (e.g. `UD-IQ2_XXS`).

Per row and per layer `L` in the selected range, with `h` the residual after layer `L`:

- `add`: `h ← h + scale · alpha_L · v_L`;
- `project`: `h ← h − scale · alpha_L · (h · v̂_L) v̂_L` with `v̂_L` the unit direction (`scale` 1 removes the
  component completely).

DeepSeek-V4.1-Flash keeps 4 hyper-connection streams per token instead of one residual. There `project` removes the
direction from every write into them: the attention output and the MoE output (shared and routed experts, including the
CPU-computed ones) of every steered layer become `y − scale · alpha_L · (y · v̂_L) v̂_L` before they enter the streams,
on every path (decode, draft verification, prompt chunks, all cards). `add` adds `scale · alpha_L · v_L` to each of the
4 streams at the layer's output. The DSpark draft head is not steered.

GLM-5.3-Flash has 4 such streams too and is steered the same way: `project` removes the direction from every
attention, dense MLP and MoE output (shared and routed experts, including the rows the CPU lane computes) of every
steered layer before it enters the streams, on every path (decode, draft verification, prompt windows and parts, all
cards; with `GLM_SEQS=2` each sequence's rows by their own request). `add` adds `scale · alpha_L · v_L` to the layer's
MLP / MoE output. The MTP draft head is not steered. `GLM_LANE_DEFER` (opt-in) would add the CPU lane's rows past the
projection: while vectors are loaded it is turned off (one warning).

Inkling-2-Mini runs its 24 layers as 48 layer visits (layers 6-17 three times), and its steering layers are those
visits: 0-5 = layers 0-5, 6-17 / 18-29 / 30-41 = layers 6-17 in passes 1 / 2 / 3, 42-47 = layers 18-23. `project`
removes the direction from both writes of every steered visit (the attention output and the MoE output, each after its
short convolution, before the residual and the block states take it), on every path (decode, draft verification,
batched rows of several conversations, each by its own request, prompt chunks, one or two cards). `add` adds
`scale · alpha_L · v_L` to the visit's MoE output. The embedding is not projected, the DSpark draft head is not steered.

The engine refuses a file with another architecture or GGUF version, a wrong shape or dtype, non-finite values,
missing or repeated layers, a missing sidecar or one without `direction` / `effects.intended`, an unknown mode, a
negative project strength, a sha256 mismatch, a name already loaded, or a vector measured on another checkpoint
(`QE_STEER_MODEL_CHECK=0` skips that check). A refused vector is not loaded, and the server starts without it: one
`[steering] WARN` line in the log says which file and why, and `GET /v1/steering` and `/api/stats` (`steering`) list it
under `dropped`. A vector asked for explicitly (`QE_STEER_DEFAULT`, Docker `QE_STEERING=<name>` or `1`, a lone
`--steer` file) that cannot be loaded stops the start with one message instead; a request naming a dropped vector
gets a 400 with the reason. Own vectors: add the checkpoint's `qengine_checkpoint` to `compatibility.model`.

### Per-request selection

Every OpenAI and Anthropic request may carry a `steering` field; at most one vector is active per request:

```json
"steering": "french"
"steering": {"vector": "french", "scale": 0.5}
"steering": {"vector": "french", "mode": "project"}
"steering": {"vector": "french", "mode": "add", "scale": 0.5, "layers": [2, 8]}
"steering": false
```

- Without the field (or `true`) the server default applies; `false` turns steering off. `"ablate": true` / `false` is
  accepted as an alias of `"steering": true` / `false` (`steering` wins when both are given).
- `scale` multiplies the chosen mode's default scale. `mode` overrides the default mode; without `layers` the chosen
  mode's default range applies. `layers` (`[lo, hi]`, inclusive) must lie within the file's layers.
- An unknown vector (the reply lists the loaded ones), a bad mode, a bad layer range or an unknown field gets HTTP 400.
- `GET /v1/steering` lists the loaded vectors with their defaults, file layers and per-mode defaults.

Requests with different steering are batched together; a request without steering gives the same tokens as on a
server without vectors. The draft head (MTP / DSpark) is not steered (drafts are verified by the steered model). Not available in
Flash-Next's `pp` mode. Cached prompts, kept conversations and shared system-prompt starts are keyed by the steering
selection: a request never reuses a state computed with other steering (DeepSeek-V4.1-Flash: the held conversation, its
prompt-end restore point, the host-RAM archive and the shared prefixes alike; GLM-5.3-Flash: the live conversation,
every prefix / prompt-end / answer-end snapshot, the parked replies of time slicing and the archive behind them;
Inkling-2-Mini: the slots, the prefix store and the parked replies).

### Included vector (Flash-Next)

`vectors/refusal_projection.gguf` with its sidecar (`project` mode, layers 8-33), **off by default**. It projects a
refusal direction out of the residual stream, so the model declines far fewer requests.

- Removing refusals removes a safety behaviour of the model. You are responsible for what the model outputs with it.
- It shifts the model's predictions slightly on ordinary text as well. All published numbers are measured with
  steering off.

**Docker:** `QE_STEERING` picks what is loaded and the default vector:

| `QE_STEERING` | effect |
|---|---|
| `0` (default) | nothing is loaded |
| `1` | the included `refusal_projection` is the default of every request |
| `<name>` | the vector of that name (included or your own) is the default of every request |

With any value but `0`, the included vectors and your own are all loaded, so a request can pick any of them or send
`"steering": false`. Your own vectors: mount a directory at `/vectors` (read-only) with each `*.gguf` and its sidecar;
a mounted vector with the same name as an included one replaces it. A `<name>` that is not loaded stops the container
at start with the list of available names. On every model but Flash-Next the included vector is not loaded (it is for Flash-Next), and `QE_STEERING=1` loads only your own vectors with no default.
Compose: `QE_STEERING=1 docker compose up -d`; for your own vectors uncomment the `/vectors` volume line and set
`QE_VECTORS_DIR`.

**From source:**

```bash
./start.sh flash-next --steer vectors/refusal_projection.gguf
server/run.sh --port 8080 --model models/Qwen3.8-Flash-Next-QE-INT4 --steer vectors/refusal_projection.gguf      # by hand
```

The vector is then the default of every request. With `QE_STEER_DEFAULT=off` in front of the command it is loaded, but only requests with `"steering": "refusal_projection"` use it.

Credit: the vector comes from [sergqwer/Strata-pr](https://github.com/sergqwer/Strata-pr) (commit 841f8c9,
`data/experimental-speed-projection`), building on [Niko1221/Strata](https://github.com/Niko1221/Strata). Thanks to
both. That repository is MIT-licensed; the vector itself is derived from the model's activations and falls under the
model's license (Qwen Community License 1.0).

### Notes

- **KV reuse is per steering setting**: cached prefixes, checkpoints, the archive and shared prefixes are kept per
  (vector, mode, layers, scale). Changing the steering in the middle of a conversation recomputes the prompt once.
- **A vector belongs to one checkpoint**: the engine checks the hidden size, the layer range and, when the sidecar
  names it, the checkpoint. Keep one vector directory per model.
- Large `add` scales (or many layers at once) degrade the text; `project` is safe over wide ranges with scale ≤ 1.

## Troubleshooting

### Common questions

**An agent stops early, or a benchmark scores tasks as zero.**

- Look for `WARNING empty reply` in the log. A reasoning-only turn ends many agent loops. Non-streamed requests are
  resampled (`--empty-retry`); streamed ones cannot be. If the line says `finish length` and `</think> no`, the reply
  ran out of `max_tokens` while thinking: set a thinking budget (`--thinking-budget`, or per request) or raise
  `max_tokens`.
- Check the context. Agent prompts grow large (AutomationBench sales reaches 94K tokens); a harness ends a task when a
  prompt no longer fits. In a replay of AutomationBench sales (1.3.3), a 32K-token context cut 48 of 100
  tasks and left 40 at zero, against 6 with the default 262K. Check `max_model_len` in `/v1/models`: `--max-ctx`
  or a single card lower it, and so can a proxy in between.
- `history: ... reasoning only; left out of the prompt` is informational, not an error.

**No P2P (stock driver, dual-socket server, cloud box).** Nothing to set: both engines detect it and use host-staged
exchanges (see [With and without GPU P2P](hardware.md#with-and-without-gpu-p2p)). For long-prompt work on Flash-Next try
`--split pp`, which needs no fast link.

**Long prompts fail with `non-finite values`, or the log shows `GUARD` lines.** Start with `--links host`, so that nothing is sent directly from card to card, and
report the `[comm]` start-up lines of the start before.

**Slow decode, or poor scaling with concurrent requests, on a board with a high P2P co-run tax.** See the end of
[Link probe](hardware.md#link-probe-and-flash_comm--qe_comm).

**The server says another engine holds the GPU.** Each card serves one engine process. Stop the other one, or wait if
it is still exiting after a crash; check `dmesg` for Xid lines.

**The server restarted with exit code 75.** The engine stalled (`collective timeout`) or the watchdog saw no progress
(`[hang]`). The open requests got an error first. Please report the log, which holds the diagnostics.

**Does it run on Windows?** Yes, with the installer: Qwen4-35B-A3B, Qwen3.8-Flash-Next, Qwen3.8-27B, Mistral 5 Nano on two cards or more and, experimental, Muse Glimmer 1.5 ([Windows](windows.md)). The other models are Linux only. WSL2 / Docker Desktop is untested: WSL2 has no GPU P2P and limits pinned host memory.

### Log lines and symptoms

Lines that name a variable of one engine are in [Settings of single engines](engine-settings.md#log-lines-of-single-engines).

| symptom (log line or behaviour) | what it means | what to try |
|---|---|---|
| `[comm] P2P data check FAILED (...)` at start | Data sent over P2P between two cards arrived corrupt on this machine (a PCIe / chipset problem, not a model problem). With `auto` the engine does not use the failing transport. | Nothing, if the server runs well with `auto`. If you had set `--links p2p`, take it out. Check `sudo dmesg \| grep -iE "aer\|pcie bus error"` for link errors. `QE_COMM_CHECK=0` turns the check off (default 4 rounds per pair and transport). |
| Prefill errors, NaN or garbage output only on long prompts, only on P2P | The P2P link may corrupt data in ways the startup check did not catch. | `--links host` as a workaround. Faster ones, and how to find which direction is at fault: [Link probe](engine-settings.md#link-probe-and-flash_comm--qe_comm). Please report it with the `[comm]` startup lines. |
| Slow decode or poor scaling with concurrent requests on a board with a high P2P co-run tax (`[comm] co-run tax` / `probe GB/s` lines with store tax of 20x or more and load tax of about 3x) | Decode sends small messages several times per layer; on some boards SM stores into another card stall that card's other work far more than on fast x16 links. With `auto`, the engine times real decode steps on both paths at start-up and keeps the faster one. | The `[comm] decode collectives` line shows both measured paths and the pick. If the timings are close or your runs disagree, compare `--links host` and `--links p2p` at 1 and 4 concurrent requests and report both with the `[comm]` lines. They move prompts as well; for replies alone there is a [setting of the engines](engine-settings.md#link-probe-and-flash_comm--qe_comm). |
| `[comm] GPU0 has 36 SMs: the prefill all-reduce grids (grid-wide barrier) are capped at 29 blocks (64 asked, 7 SMs kept spare); first capped kernel: 80 registers, 1 blocks of 512 threads per SM, 36 resident blocks` (an example from a 36-SM card; once per card, at the first long prompt on 2 or more cards) | Information, not an error (since 2.1). The prefill all-reduce kernels wait at a barrier for all their thread blocks, so all of them must run on the card at once. On a card with fewer than 79 SMs (e.g. an RTX 5060 Ti: 36) the usual 64 blocks may not fit, and before 2.1 the first prompt over 32 tokens on two such cards could hang until the watchdog ended the process (`rows / rs_rows exchange`, exit code 75). The engine now launches at most the card's SM count minus a fifth; the results are the same. The rest of the line (registers, blocks per SM, resident blocks) is for bug reports. A 3090 (82 SMs) keeps its 64 blocks and prints no line. | Nothing. `QE_AR_RS_ROWS=0`, the workaround for that hang in 2.0, is no longer needed from 2.1 on; remove it. If a first long prompt still hangs, please report the log with this line. |
| `[hang] the scheduler has not advanced for N s ...` followed by stacks, exit code 75 | The server's watchdog (`QE_HANG_S`) saw no progress. Open requests got an error at once and new ones are refused; the stacks (gdb when installed and no thread is stuck in the driver, nvidia-smi) are bounded by `QE_HANG_DIAG_S` (30 s), then the process exits. | Report the log; it holds the stacks. |
| `[sched] start of N tokens refused after admission (KV pool full ...): requeued until a running sequence finishes` | A prompt that was admitted found no room when it started (for example its cached prefix is still being generated from). It tries again when a running sequence or prompt finishes, for up to `QE_START_RETRY_S` (60) seconds; when nothing is running the refusal is final at once. A prompt the engine rejects as invalid or too long fails at once with that message. | Nothing; it fails with "KV pool full" only if the pool stays full that long. |
| `[sched] ERROR, the request ends, the server goes on: no room in the KV pool: ...` | A queued request fit nowhere with nothing running for `QE_NO_ROOM_S` (10 s). The line and the HTTP 500 say whether another process took the GPU memory (the pool is smaller than at start) or the request just doesn't fit, with the sizes and the free VRAM per card. | Free the GPU memory or shorten the request, then send it again. The server is still running. |
| `stopping at a generated <\|im_start\|> after N tokens (prompt P): turn starts '...', ends '...'`; the reply ends with `stop` | The model began a new turn without closing its own (`<\|im_end\|>`), so the server ended the reply there instead of streaming a made-up turn. Markers quoted in the conversation's content are plain text, so the model does not copy this token from a pasted template or source. | Rare. If it repeats, report the log line (the first and last tokens of the reply show where it happened) with the prompt length. `"ignore_eos": true` turns off this stop together with the end-of-turn stop (benchmarks only). |
| `engine error: no progress on slot ...` | A sequence produced no token for 64 steps and 10 s while not paused (`QE_NO_PROGRESS_STEPS`, `QE_NO_PROGRESS_S`; either `0` = off); the request fails with an error instead of waiting forever. | Report the log line (it includes the pool state). |
| `qflash: ...: cudaErrorInitializationError ... a previous engine process still holds them ...` at start | CUDA could not be used: usually the previous engine is still exiting after a crash, or the driver is in an error state. The start waits up to `QE_GPU_LOCK_WAIT_S` (60) s for a previous engine that is still exiting, also one it cannot see (e.g. in another container). | Wait for the listed process to end; check `dmesg` for Xid lines; reboot if the GPUs stay busy. |
| `[gemm] GPU<n> <buffer>: out of memory growing to ... MB: ..., retrying` | A GEMM workspace had to grow after start and did not fit; the engine dropped cached graphs and retried. | As above. |
| The server does not start: `not enough GPU memory for a KV cache` (27B) | Too many sequence slots for the free VRAM (e.g. one card). | Lower `--max-seqs`, leave `--vision` off, or lower `--free-vram`. |
| A desktop on one of the cards stutters or runs out of VRAM | The engine filled the card. | Leave more free on that card: `--free-vram 0.8,3,0.8`, one value a card in GB, here with the screen on the second one. Inkling-2-Mini has no such option: give it a smaller `--kv-pool`. |

### Is greedy output reproducible?

Not in every case. At temperature 0 the model always takes the most likely token, but where two tokens are nearly tied, a different rounding can
decide. The rounding depends on what shares a step with your request, on what is in the cache and on the number of cards. Both texts are equally valid.

- **Muse Glimmer 1.5** gave the same bits on one, two and three cards, with and without GPU P2P, in every comparison I ran.
- **Mistral 5 Nano**: a greedy reply does not depend on what else is running, but it can depend on the cache.
- **Qwen3.8-27B, Qwen4-35B-A3B, Qwen3.8-Flash-Next** and the others: a reply can differ between a cached and a fresh prompt, and with the number of
  requests that share a step.

To compare runs or reproduce a report, send one request at a time to a freshly started server. The settings that make single engines repeat a text
exactly, and what they cost: [Reproducible text](engine-settings.md#reproducible-text).

## Repository layout and tests

```
src/models/q27/  Qwen3.8-27B engine (libqengine.so): slots, prompt cache, MTP, scheduling, per-GPU worker, C API, 27B-only kernels
src/common/      code shared by the engines; kernels/ = the shared GPU kernels (GEMM, GEMV, all-reduce, attention, DeltaNet)
src/models/qfn/   Qwen3.8-Flash-Next engine (libqflash.so, flash_run): kernels/, pipeline modes; Qwen4-35B-A3B = the same code with -DQE_Q35 (src/models/qwen4/config.h)
src/models/dsv4/  DeepSeek-V4.1-Flash engine (libqdsv4.so; CMake targets dsv4_run / qdsv4, build.sh -> build_dsv4/): GGUF reader, CPU expert lane, DSpark drafts
src/models/glm/      GLM-5.3-Flash engine (libqglm.so, from the CMake build): host-RAM experts, CPU lane, MTP
src/models/gptoss/   gpt-oss-120B engine (libqgptoss.so, build.sh): MXFP4 experts, harmony format (server/formats/harmony.py)
src/models/inkling/  Inkling-2-Mini engine (libqinkling.so, build.sh): one card or TP over two, DSpark drafts
src/models/mistral5/ Mistral 5 Nano engine (libqmistral5.so, build.sh -> build_mistral5/): one to four cards, MTP drafts, page pool
src/models/glimmer/  Muse Glimmer 1.5 engine (libqglimmer.so, build.sh -> build_glimmer/): one to three cards, drafts by the assistant model, image encoder inside
server/           run.sh, app.py (entry); core/ (routes, request checks, scheduler, streams), formats/ (chat formats per
                  model), features/ (think_budget, loop_guard, tool_choice, grammar, vision, steering), engine.py
                  (ctypes) + qe_capi.h (the C API), model_profile.py (per-model defaults), metrics.py, dashboard.html,
                  qetop.py (monitoring), templates/ (chat template)
tests/            regression tests (engines, server, kernels)
tools/            setup/ (./start.sh and the questions of ./build.sh), model conversion (convert_flash_next.py, convert_ngram_int8.py, convert_ngram_lowbit.py, convert_ngram_fp8.py), KL against BF16 (flash_kl_ref.py, flash_kl_compare.py), reference dumps, draft vocabulary,
                  GLM-5.3-Flash data files (tools/glm/), DeepSeek-V4.1-Flash file set and image weights (tools/dsv4/)
bench/            serving_suite.py and the benchmark harness
docs/             start.md: the setup, question by question; advanced.md: common options, server settings, steering, troubleshooting;
                  engine-settings.md: settings of single engines, measurements; kv-cache.md;
                  models/ (one page per model), hardware.md, docker.md, build.md, clients.md, features.md (feature matrix),
                  api.md, benchmarks.md, convert.md, formats.md, windows.md; howto/ (guides for code changes)
```

For code work start with [AGENTS.md](../AGENTS.md) (engines, build targets, layout rules); each engine and the server have
their own `AGENTS.md`. What a pull request needs: [CONTRIBUTING.md](../CONTRIBUTING.md).

The tests in `tests/` check invariants of the engines (cached, batched, speculative and archived paths reproduce a
fresh computation; sampling keeps its distribution; kernels match torch). CPU-only examples:

```bash
python3 -m pip install -r requirements-dev.txt
# no model needed
python3 tests/test_toolcall_parse.py && python3 tests/test_parser_chunks.py && python3 tests/test_sched.py
# a model directory needed (tokenizer, chat template and configs; the weights are not read)
export QE_MOCK_MODEL=models/Qwen3.8-Flash-Next-QE-INT4                    # server end to end on a mock engine
python3 tests/test_server_mock.py && python3 tests/test_think_budget.py
QE_MODEL=models/Qwen3.8-27B-INT4 python3 tests/test_grammar.py
```

The full list of Python tests that need neither a GPU nor a model is in the `test` stage of the `Dockerfile`.

Most other tests need the GPUs and a model (`QE_TEST_MODEL`, `QE_LIB=build/libqflash.so` for Flash-Next).

The C++ unit tests need no GPU either (the CUDA toolkit is needed to configure the build). Build just them, not the
engines:

```bash
cmake -B build -G Ninja
T=$(ctest --test-dir build -N | sed -n 's/^ *Test *#[0-9]*: //p' | grep -vxE 'vmm_range_unit|d8_unit')
cmake --build build --target $T
ctest --test-dir build -E '^(vmm_range_unit|d8_unit)$' --output-on-failure
```

`vmm_range_unit` and `d8_unit` link the CUDA driver library and report themselves as skipped without a CUDA card;
`d8_unit` also builds the 27B engine. Two unit tests are left out on
purpose: `page_out_unit` needs a path on a real disk file system as its argument, and `gptoss_capi_unit` links the
gpt-oss C API, which `./build.sh gpt-oss` builds outside CMake (its build line is at the top of the file).

**In Docker.** `docker build --target test .` runs the CPU test lane in a container: it builds on the image's build
stage, installs `requirements-dev.txt` (without torch), runs `ctest` and the model-free Python tests, and fails the
build if any test fails. No GPU and no model are needed (`vmm_range_unit` and `d8_unit` are left out there: the build
container has no CUDA driver). The release workflow pushes the images only after this stage passes.

**Mock engine.** `tests/mock_engine.c` is a stand-in for the engine library with scripted replies (`QE_MOCK_SCRIPT`,
`QE_MOCK_MASK`, `QE_MOCK_LOG`; compile-time `MOCK_TIER0` / `MOCK_GRAMMAR` / `MOCK_BAN`). The server loads it like a
real engine, so the API, scheduling, admission, parsing and error paths can be tested without a GPU or a model
(`tests/test_server_mock.py` shows how). You can use it for contributions; it checks behaviour and response shapes,
never speed or numerics. Its build flags and variables follow the server's C API and can change with it.

**`FLASH_TEST_*` and other `*_TEST_*` variables** are internal test hooks (fault injection, emulated slow links or
small cards) used to reproduce reported bugs. They are not a stable interface: they can change or disappear in any
release, and none of them belongs in a production setup.

## Moved to the settings of single engines

Older links end here. Each line leads to the new place.

- <a id="tuning"></a>[Tuning](engine-settings.md#tuning)
- <a id="qwen38-flash-next"></a>[Qwen3.8-Flash-Next](engine-settings.md#qwen38-flash-next)
- <a id="parallel-modes-flash_par"></a>[Parallel modes](engine-settings.md#parallel-modes-flash_par)
- <a id="large-prefill-batches-flash_pfb_big"></a>[Large prefill batches](engine-settings.md#large-prefill-batches-flash_pfb_big)
- <a id="kv-cache-in-host-ram-flash-next"></a>[K/V cache in host RAM (Flash-Next)](engine-settings.md#kv-cache-in-host-ram-flash-next)
- <a id="disk-mode-for-the-n-gram-table"></a>[Disk mode for the n-gram table](engine-settings.md#disk-mode-for-the-n-gram-table)
- <a id="low-bit-n-gram-table"></a>[Low-bit n-gram table](engine-settings.md#low-bit-n-gram-table)
- <a id="qwen4-35b-a3b"></a>[Qwen4-35B-A3B](engine-settings.md#qwen4-35b-a3b)
- <a id="qwen38-27b"></a><a id="qwen38-27b-1"></a>[Qwen3.8-27B](engine-settings.md#qwen38-27b)
- <a id="deepseek-v41-flash"></a>[DeepSeek-V4.1-Flash](engine-settings.md#deepseek-v41-flash)
- <a id="glm-53-flash"></a>[GLM-5.3-Flash](engine-settings.md#glm-53-flash)
- <a id="gpt-oss-120b"></a>[gpt-oss-120B](engine-settings.md#gpt-oss-120b)
- <a id="inkling-2-mini"></a>[Inkling-2-Mini](engine-settings.md#inkling-2-mini)
- <a id="mistral-5-nano"></a>[Mistral 5 Nano](engine-settings.md#mistral-5-nano)
- <a id="muse-glimmer-15"></a>[Muse Glimmer 1.5](engine-settings.md#muse-glimmer-15)
- <a id="windows-and-setups-without-gpu-p2p"></a>[Windows and setups without GPU P2P](engine-settings.md#windows-and-setups-without-gpu-p2p)
- <a id="how-flash_commauto--qe_commauto-choose-a-path"></a>[How the path between the cards is chosen](engine-settings.md#how-flash_commauto--qe_commauto-choose-a-path)
- <a id="profiling-a-decode-step-qwen4-35b-a3b-qwen38-flash-next-deepseek-v41-flash"></a>[Profiling a decode step](engine-settings.md#profiling-a-decode-step-qwen4-35b-a3b-qwen38-flash-next-deepseek-v41-flash)
- <a id="profiling"></a>[Profiling](engine-settings.md#profiling)
- <a id="build-the-flash-next-model-directory-yourself"></a>[Build the Flash-Next model directory yourself](engine-settings.md#build-the-flash-next-model-directory-yourself)
- <a id="measurements"></a>[Measurements](engine-settings.md#measurements)
