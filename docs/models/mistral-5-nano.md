# Mistral 5 Nano

Back to the [README](../../README.md). Settings for every model: [common settings](../advanced.md#common-settings).

**Mistral 5 Nano**, run from Mistral's own checkpoint
[mistralai/NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) as it is
published, with no conversion and no extra files: a sparse mixture-of-experts model (95B parameters, 7B active) with
recurrent and sparse-attention layers, on three 24 GB cards, or on [one](#one-card) or [two](#two-cards) with part of the
experts in host RAM. MTP drafts, up to 32 conversations at once (16 on one card), contexts up to 1M tokens and image input.

## How it runs

The model has 40 blocks: 32 recurrent (GDP) layers and 8 sparse attention layers, in which an indexer picks the 2,048
most relevant earlier tokens for each new one. 28 blocks have a mixture of experts with a shared expert, 4 a dense
feed-forward layer. The routed experts are stored in MXFP4, as published. QEngine runs it with its own engine
(`src/models/mistral5`), tensor parallel over three cards, or over [two](#two-cards) or [four](#four-cards) with builds of their own.
[One card](#one-card) has a build of its own too.

**Two modes:**

- **Fast mode** (default): the projections of the 32 recurrent layers in INT8 (one scale per 128 inputs), computed at
  load from the checkpoint, and 8-bit activations in some prompt-reading steps. On three cards decode with drafts is 17 % faster than
  in the original mode (546 against 467 tok/s, one conversation, 8 kinds of text), and a prompt of 10,604 tokens is read 68 % faster
  (23,014 against 13,698 tok/s; 2.7.0).
- **Original mode** (`M5_GDP=bf16`): the recurrent layers' projections as published (bf16).

The checkpoint's FP8 layers are rounded once at load, so both modes compute from the weights Mistral published.

**How close the fast mode is.** The engine's next-token probabilities were compared with a CPU reference that computes
Mistral's published weights in fp32, with the FP8 layers rounded at load the way Mistral's own code does (a run of
Mistral's own code was not available), on 768 next-token positions over 8 kinds of text. The difference is given as KLD
(0 = the same probabilities):

| mode | mean KLD | 99th percentile | same top token |
|---|---:|---:|---:|
| fast (default), development build of 2.7 | 0.0056 | 0.0534 | 97.0 % |
| original (`M5_GDP=bf16`), 2.6.0 | 0.0052 | 0.0468 | 97.4 % |

The INT8 recurrent layers of the fast mode add little to a difference that is small already. The original mode is
not at zero either, because the cards compute in lower precision than the fp32 reference, as Mistral's own code does.
The club-3090 8-pack (2.6.0) agrees: 128 / 135 of 150 in fast mode, 128 / 132 in the original mode (reasoning effort low / high).
For that small difference the fast mode is clearly faster, so it is the default.

**Model files.** The checkpoint, read as it is (tested with revision `8b1fcd46`, 59 GB):

```bash
hf download mistralai/NemoChonk-Nano-95B-A7B-Preview --revision 8b1fcd46eae2d962c3ccdab0d1dc929990ac2a07 \
  --local-dir models/Mistral-5-Nano
```

The server recognises the model from `params.json` and `tekken.json` (the checkpoint has no `config.json` and no chat
template; the server writes the prompt format itself) and loads `build_mistral5/libqmistral5.so`, or the library for one, two or
four cards when `QE_DEVICES` lists that many.

**From source:**

```bash
bash QEngine/src/models/mistral5/build.sh            # three cards -> QEngine/build_mistral5/
NG=1 bash QEngine/src/models/mistral5/build.sh       # one card -> QEngine/build_mistral5_1/
NG=2 bash QEngine/src/models/mistral5/build.sh       # two cards -> QEngine/build_mistral5_2/
NG=4 bash QEngine/src/models/mistral5/build.sh       # four cards -> QEngine/build_mistral5_4/
QEngine/server/run.sh 8080 --model "$PWD/models/Mistral-5-Nano"
```

**What it needs**

- **Three NVIDIA cards with 24 GB or more** (or [two](#two-cards), or on Linux [one](#one-card)), or [four with 16 GB or more](#four-cards),
  RTX 3000, 4000 or 5000 series. I can test on RTX 3090 cards only. With more cards, pick the ones to use with `QE_DEVICES`, e.g. `QE_DEVICES=0,1,2`.
- **GPU P2P is optional.** It is detected at start and needs no setting. Without it the cards exchange their data through
  host RAM: same text, slower ([with and without GPU P2P](../hardware.md#with-and-without-gpu-p2p)).
- **Host RAM:** about 12 GB for the server, plus the archive of idle conversations (below), 3.3 GB for the image encoder
  with `--vision 1`, and with `M5_KV=ram`, the default on [two cards](#two-cards), the K/V cache (about 4.75 GB per million tokens). Two cards
  also keep 12.6 GiB of the model there. [One card](#one-card) needs much more:
  a computer with 64 GB or more.
- Linux or [Windows](#windows), and an NVIDIA driver with CUDA 13.1 support, as for the other models.

**What works**

- The same server and API as the other models: OpenAI `POST /v1/chat/completions` (streaming or not), Anthropic
  `POST /v1/messages`, `GET /v1/models`, `GET /health`. The model name is `mistral-5-nano-qengine`.
- **Tool calls** in the OpenAI and Anthropic formats, `tool_choice` (`required`, a named tool), structured output
  (`response_format` with a JSON schema).
- **Reasoning effort** `low`, `high` (default) or `max`. The model has no mode without reasoning: thinking off is
  served as effort `low`, with one log line. Thinking budgets work as on the other models. The loop guards are off by default
  (the model has not looped); `QE_THINK_LOOP_GUARD=1` and `--loop-guard-turns 3` turn them on.
- **Sampling** on the cards, with the model card's defaults: temperature 1.0, top_p 1.0, min_p 0.005. Mistral warns that
  a lower top_p makes endless replies more likely. Presence and frequency penalties, `logit_bias` and `logprobs` work;
  requests that use penalties or a bias are decoded more slowly.
- **MTP drafts** from the checkpoint's own MTP layer: 0 to 5 drafts per step, chosen by the drafter's confidence.
  Drafts never change the text: every drafted token is checked against the model's own choice.
- **Lookup drafts** beside the MTP drafts: where the reply repeats text from earlier in the conversation (file edits,
  quoted code), what followed there is proposed as drafts; `M5_LOOKUP=0` turns them off.
- **Up to 32 conversations at once** ([one card](#one-card): 16 with the default context). The K/V rows and recurrent states of all conversations come from one shared pool
  of pages, so one conversation can use nearly all of it. Since 2.6.2 a conversation keeps its pages between two messages
  and gives them up only when another one needs the room (`M5_WARM`). Several prompts are read in
  the same step, and a new prompt beside running replies does not stall them. A reply that finds no free page waits in
  host memory and goes on when pages are free.
- **Prefix reuse and RAM archive.** At the end of every request a copy of the conversation goes to host RAM. The next
  request goes on in the pages it still has, or from the longest saved prefix: a message of 604 tokens in a conversation of
  200,000 tokens has its first token after 0.07 s, while reading all of it takes 9.7 s ([numbers](#long-conversations)).
- **Images** with `--vision 1` (below).

[Steering vectors](../advanced.md#activation-steering) work since 2.6.2, in `add` and `project` mode, on two and three
cards, and since 2.7 on one card too. Writing is about 3 % slower for a conversation with a vector and unchanged for one without. Without GPU P2P
a vector in `project` mode costs 5 to 6 % since 2.7.1; in 2.7.0 it cost about a third. Load your own with `QE_STEER`,
or the published refusal direction that I tested: [download and command](../../vectors/README.md#mistral5_refusal-mistral-5-nano-since-262).

Not supported: the disk cache (`--disk-cache`).

If you stop a request while its long prompt is still being read and then continue exactly from there with a short message, the first
reply can be written more slowly (up to 2,048 tokens), because the drafts are less often right. The text is not affected.

### One card

**New in 2.7.** One 24 GB card runs the model if the computer has enough RAM. It needs a build of its own
(`NG=1 bash src/models/mistral5/build.sh`, into `build_mistral5_1/`); the server loads it by itself when `QE_DEVICES` lists one card,
e.g. `QE_DEVICES=0`. The Docker image carries it (`-e QE_GPUS=0`). The Windows installer has no
library for one card, so there the model needs two or more, or [a build of your own](#one-card-on-windows).

Some of the experts lie on the card and the others in host RAM, and while the model writes they are exchanged, so that the ones in use
are on the card as often as possible. The processor computes some of those that are not there. The text does not depend on where an expert lies or on who
computes it.

**What it needs**

- **A card with 24 GB.** I tested an RTX 3090.
- **Enough host RAM.** With every expert kept in host RAM, also those on the card, about 46 GiB are pinned. The conversations, the server
  and the archive come on top. With less memory the server keeps fewer of the experts in both places: on a 64 GB machine it works and is
  slower: 93 instead of 142 tok/s for one conversation, 173 instead of 238 for four. I tried that by letting the server count only 58 GiB as free, not on a real 64 GB machine. If even that does not fit, the start
  prints a warning and goes on, but the system may then swap or end the server.
- **A processor with AVX2.** It helps with short pieces of a prompt (below 4,096 tokens) and, if it has 16 threads or more with AVX-512 or
  20 with AVX2, also while a reply is written. Half of its threads do this, at most 16. Without AVX2 the card does all the work, which is
  slower. If replies are slower than you expect, try fewer threads (`M5_LANE_WORKERS=8`) or none while a reply is written (`M5_LANE_STEP=0`).
  2.7.0 kept nearly all threads of a desktop processor busy: bound to 20 threads and AVX2, my computer wrote 89 tok/s on code with it, and 125
  since 2.7.1.

**What is different from more cards**

- **At most 16 conversations run at once with the default context;** more wait their turn. Each one's recurrent state takes the room of 62,464
  tokens in the pool, and the pool holds 1,045,504. With `--max-ctx 1M` the pool is larger: 24 of 24 conversations started at once and wrote
  578 tok/s together.
- While a long prompt of another conversation is read, a running reply can pause for up to about 1.4 s. Set up like a 64 GB machine and with
  only 10 GB of host memory left, I saw 2.7 s.
- `--max-ctx 1M` is lowered to about 1,007,616 tokens. The default is 262,144, as with more cards.
- The K/V cache lies in host RAM by default (`M5_KV=ram`). `M5_KV=split` puts it on the card, which then holds fewer experts.
- `M5_COLD`, `M5_COLD_FOLLOW`, `M5_PROMOTE` and `M5_KV_SPLIT` do nothing on one card, and the log says so.
- In the original mode the processor does not help with prompts.
- The text is not bit-identical to that of more cards, for the reasons given under [two cards](#two-cards).

Tool calls, images, sampling, drafts and both modes work as on three cards.

**Cards with 16 or 12 GB are calculated, never run.** I have none. By the calculation a 16 GB card holds about 12 % of the experts and a 12 GB
card about 3 %, so nearly all of them are used from host RAM, about 45 to 53 GiB are pinned, and a 64 GB machine is at its limit. The
server does not refuse such a card. If you try one, please tell me how it goes.

Release build of 2.7.0 (night of December 24, 2026), one run per number; the replies of 1,000 tokens are the second of two runs.
The computer has a Threadripper 7960X (24 cores, AVX-512) and 256 GB of DDR5-4800 in four channels. On one card the processor and the host
RAM take part in every reply, so a desktop processor with two memory channels can be slower.

| 1 × RTX 3090, card 2, fast mode, every expert also in host RAM | |
|---|---:|
| one conversation, engine, 8 kinds of text, no drafts / drafts (tok/s) | 132 / 167 |
| one conversation, server: Python / JSON / English prose, mean of two texts each (tok/s) | 174 / 209 / 159 |
| replies of 1,000 tokens, server: one conversation / four at once, all tokens (tok/s) | 142 / 238 |
| the same with memory as on a 64 GB machine (tok/s) | 93 / 173 |
| 4 / 8 / 16 conversations, server, all tokens (tok/s) | 295 / 391 / 536 |
| club-3090, one conversation: narrative / code (tok/s) | 151 / 151 |
| prompt reading, engine: 10,604 / 32,768 / 131,072 tokens (tok/s) | 3,924 / 5,524 / 5,266 |
| club-3090 prompt reading: 10K / 90K tokens (tok/s) | 3,766 / 5,158 |
| first token, a message of 7,652 / 30,512 / 121,940 tokens (s) | 1.45 / 6.06 / 23.6 |
| first token, the next message behind each of them (s) | 0.07 / 0.06 / 0.06 |
| context with `--max-ctx 1M` (tokens) | 1,007,616 |
| next-token KLD against the published weights / same top token (development build) | 0.0065 / 1,018 of 1,056 |

### Two cards

Two 24 GB cards work too, with or without P2P. They need their own build (`NG=2 bash src/models/mistral5/build.sh`, into
`build_mistral5_2/`); the server loads it by itself when `QE_DEVICES` lists two cards, e.g. `QE_DEVICES=0,2`. The Docker
image carries this build too (`-e QE_GPUS=0,2`).

Two cards cannot hold all the experts, so the least-used experts of each layer stay in host RAM and the cards read them
over PCIe. The start picks them from how often the model routes to each expert over a mix of code,
JSON, agent turns, prose in two languages and reasoning. Since 2.7 the experts from host RAM that were used last stay on the cards while a
reply is written.

2.7.2 has two changes that keep more of the experts in use on the cards. The text stays the same, bit for bit:

- **The K/V cache lies in host RAM,** as on [one card](#one-card), and experts take its place on the cards: 28 % of them are in host RAM now,
  6.3 GiB per card, instead of 37 % and 8.3 GiB. The pool of all conversations together grew from 1,202,176 to 2,037,760 tokens. With the cache in host RAM
  each running conversation takes 57,344 of them for its recurrent state, before it was 14,336; 32 conversations still run at once. A full pool takes
  9.9 GB of host RAM (on Linux as it fills), while the experts take 4.4 GB less than before, so 2.7.2 needs at most about 5.5 GB more. I
  recommend 48 GB of RAM or more; with a limit of 28 GiB the server still started, without an archive of idle conversations. `M5_KV=split` puts the cache back on the cards. If you had set `M5_KV`, `M5_COLD` or `M5_COLD_KEEP_GB`, nothing changes for you.
- **Experts change places while the server runs.** One in host RAM that the model uses often goes to the cards, and one that it hardly uses
  goes to host RAM. So the cards follow what you work on. `M5_PROMOTE=0` turns it off.

| two RTX 3090, tok/s | before | 2.7.2 |
|---|---:|---:|
| one conversation: code / prose, mean of three texts each | 381 / 306 | 410 / 343 |
| 4 / 8 / 16 / 32 conversations, all tokens | 511 / 574 / 629 / 663 | 654 / 814 / 913 / 962 |
| one conversation without GPU P2P: code / prose | 373 / 297 | 411 / 343 |
| 4 / 8 conversations without GPU P2P | 488 / 543 | 662 / 800 |
| first token of a message of 38,804 / 96,790 tokens (s) | 3.36 / 7.82 | 3.01 / 7.23 |

Development build, December 29, 2026, greedy, one run per number, over HTTP; four conversations: mean of two groups. The text was the same in all
of them. Not measured on Windows, where the pool is planned with 1.3 million tokens and its host RAM, about 6 GB, is taken at the start.

Everything else works as on three cards: tools, images, MTP drafts, both modes; only `M5_KV=copy` needs three cards.
The text is not bit-identical to three cards (the sums run in a different order, and near-ties in the router can pick
another expert), just as the split and the copied K/V cache differ on three cards.

More speeds of 2.7.0 are under [Benchmarks](#benchmarks). The message that follows one of 121,940 tokens gets its first token after 0.04 s (2.7.0), and
`--max-ctx 1M` serves 1,048,576 tokens (974,848 in 2.6.0).

### Four cards

**Experimental since 2.6.2.** I own three cards, so I checked this build with four processes on three RTX 3090: up to 16 conversations at
once give the same text as each one alone, and the distance from the original model is that of three cards.

It has also run on four real cards, RTX 5080 with 16 GB each and direct links between them
([#190](https://github.com/bpx03/QEngine/issues/190)). The texts match the official model, an 8K prompt is read at 31,622 tok/s, one
conversation writes at 711 tok/s and nine together at 2,130. The largest images (1540 x 1540) were refused there at first. The start now
keeps more room for them on 16 GB cards, and the same computer has confirmed it.

Four RTX 3090 with 24 GB each have run it too, and none of the 26 checks failed
([#188](https://github.com/bpx03/QEngine/issues/188)). On that computer 2.6.2 sent the prompts directly from card to card, although
the way through host memory was more than twice as fast there. Since 2.7 the start measures both ways and takes the faster one. If you
are still on 2.6.2 and long prompts are slow on four cards, try `QE_P2P=0`.

Four cards need their own build too (`NG=4 bash src/models/mistral5/build.sh`, into `build_mistral5_4/`; the Docker image and the
Windows installer carry it). The server loads it when `QE_DEVICES` lists four cards.

If you have four cards, one script checks them and measures the speed. Nothing else should use the cards meanwhile:

1. Get the source of the release and the model.
2. Build for four cards: `NG=4 bash src/models/mistral5/build.sh`
3. Run `bash tools/mistral5/check_cards.sh --model /path/to/Mistral-5-Nano --devices 0,1,2,3`
4. It prints a table and saves it as `check_cards/table.md`. Every line should say `ok` or `-`.
5. Please send me the table. For a line that says `FAILED`, add the log with that name from the same folder (for the `server_` lines
   it is `server.log`).

In the Docker image, without the build, the script checks only the server.

On cards with 24 GB everything stays in VRAM and the fourth card mostly adds room for conversations. On cards with 16 GB the start
makes room by itself, in this order: K/V rows in host RAM, 16 or 8 rows per step instead of 32 (`M5_ROWS`; that many conversations run
at once, the others wait), a smaller row cache, and at last a few of the least-used experts in host RAM. The log says what it chose.
Whatever you set yourself stays as you set it.

## Context and memory

The default context is 262,144 tokens per conversation. `--max-ctx` takes up to 1,048,576, the model's limit.

**K/V cache split over the cards** (default): each card holds the K/V rows of a third of the positions, so contexts are
about 75 % longer than with a full copy on every card, and decode at 128K is 9.5 % faster. With 8 or 32 conversations at
once it is 2.5 to 2.9 % slower than the copy. `M5_KV=copy` keeps a full copy on every card.

| `--max-ctx` (desktop on one card) | context served | pool for all conversations |
|---|---:|---:|
| 262,144 (default) | 262,144 | 992,256 tokens |
| `512K` | 524,288 | 909,312 tokens |
| `1M` | 749,568 | 752,640 tokens |

Measured on the 2.6.0 release build; the pool is what the free VRAM holds at the start, so it is smaller when the
desktop holds more (755,712 tokens at the default in another start). The card that drives a desktop keeps 1.25 GiB free (the others 0.75 GiB, `QE_RESERVE_GB`), which costs about a quarter
of the 1M context: without a desktop, `--max-ctx 1M` serves about 1,040,000 tokens. A context that does not fit is lowered
at start with a warning; the `ready` line shows what is served. On cards with 64 GB or more the pool uses at most 32 GiB of each card (about
11.5 million tokens on two cards): a prompt cannot read further than that yet.

**K/V cache in host RAM** (`M5_KV=ram`; the default on [one](#one-card) and [two cards](#two-cards), opt-in on more): the K/V rows live in host memory, the cards keep the index rows and a
cache of recently used rows. The pool grows to millions of tokens, so many long conversations fit at once: with
`M5_KV_RAM_TOKENS=4M`, `--max-ctx 1M` and a desktop on one card it holds all of the 4 million tokens asked for (3.27 million
on 2.6.1), and the full 1,048,576 tokens of context are served. It costs 2.9 % of
decode speed at 32K tokens and 4.8 % at 128K (measured on 2.6.0); the text is the same as in the default mode. A prompt of 965,552 tokens
was answered correctly in this mode.

The pool takes 4.75 GB of host RAM per million tokens, 19 GB when 4 million are in use. On Linux the server takes it as the
pool fills and gives it back after 30 seconds without requests; on Windows it takes all of it at the start.
`M5_KV_RAM_TOKENS` limits the pool, `M5_KV_CACHE_ROWS` sets the cache on the cards
([settings](../advanced.md#mistral-5-nano)). The index rows need VRAM on every card, so the card with the least free memory
limits the pool; when equal shares would hold too little, the cards get shares by their free VRAM (`M5_KV_SPLIT`). If the
host has too little RAM for the context asked, the context is lowered
instead.

**Archive of idle conversations:** its size follows the host's RAM: a third of what is left after the rest of the
server, at least 128 GiB where that fits (137.4 GB on a 256 GB machine, about 45 GB on a 64 GB one;
[archive size](../advanced.md#archive-default)). It never takes the host below its safety margin of free memory.
`QE_KV_ARCHIVE_GB` sets a size in GiB, `0` turns it off (nothing is reused).

## Images

`--vision 1` turns image input on (Docker: the `vision` image). The image encoder (1.67 billion parameters, kept in
host RAM) uses GPU memory that is free beside the K/V pool, or else borrows free pages of the pool and gives them back
after the image. With vision on, text-only use runs at the same speed and keeps the same pool; the first
image leaves less than 0.1 GB per card in use for the life of the server.

- An image takes up to 3,080 prompt tokens (the largest, 1540 × 1540; larger images are scaled down).
- Several images in one request are encoded together, and larger ones on several cards. Images from earlier turns are not
  encoded again. What a new image adds to the time to the first token on three RTX 3090 (2.7.0): 0.11 s at 224 × 224, 0.21 s at
  1024 × 768, 0.66 s at 1540 × 1540; the first image after a start takes about half a second longer. On one RTX 3090 I measured only the
  encoder alone, with 2.6.0: 0.14, 0.31 and 1.13 s.
- For five minutes after an image, parts of the encoder may stay in VRAM that nothing else uses, so that the next image is
  faster (`QE_VISION_KEEP_S`, `0` turns that off).
- When the pool has no free pages, an image request waits for them, up to `QE_VISION_WAIT_S` (600 s), then gets
  HTTP 503. Text requests go on meanwhile and share the cards with the encoder. Longest pause of a reply beside four new images at once: 0.09 s (three RTX 3090).
- Images are accepted in user messages. An image in a tool result is moved into the next user part.
- `QE_VISION_DTYPE=fp32` computes the encoder in fp32: closer to the reference, the same facts in the tested answers,
  about 4.5 times slower.

## Docker

- Mount the checkpoint directory and point `QE_MODEL` at it, e.g.
  `-v /path/to/Mistral-5-Nano:/app/models/mistral5:ro -e QE_MODEL=/app/models/mistral5`. `-e QE_GPUS=0,1,2`
  picks three cards on a machine with more; one, two or four cards run the builds for [one](#one-card), [two](#two-cards) and [four](#four-cards). Add `--vision 1`
  at the end and use the `vision` image for images. The image carries the engine for the RTX 3000, 4000 and 5000 series (tested on RTX 3090 only).

## Windows

The Windows installer includes this model, for two, three or four cards; for one card see [below](#one-card-on-windows). The panel downloads the
checkpoint and sets up a profile with 262,144 tokens of context for each number of cards, and one with 1M tokens on three. Cards on
Windows have no GPU P2P, so it is slower there than the numbers below. [Speeds and details](../windows.md#mistral-5-nano)

### One card on Windows

Experimental, since 2.7.2: you build the library for [one card](#one-card) yourself. I have not run it. NightKnight64, who wrote this build, ran it
on an RTX 3090 with 128 GB of RAM and driver 610.88, with prompts up to 61,138 tokens
([#220](https://github.com/bpx03/QEngine/pull/220)). It needs Visual Studio 2022 or its Build Tools, the CUDA toolkit (13.3.1 in that test), CMake,
Ninja, and Python with the packages of `requirements.txt`. In PowerShell, in the QEngine folder, with the toolkit's folder in `$cuda` and the model's in `$model`:

```powershell
./packaging/windows/build_engines.ps1 -MistralOneOnly -Cuda $cuda -Archs 86 -Build build-m5-one -Out out-m5-one
$env:M5_LANE = "0"
$env:M5_LANE_STEP = "0"
$env:QE_MAX_SEQS = "1"
$env:M5_KV_RAM_TOKENS = "196608"
python server/app.py --engine-lib out-m5-one/qmistral5_1.dll --model $model --devices 0 --max-ctx 65536 --host 127.0.0.1
```

- `-Archs 86` is the RTX 3000 series; `89` is the 4000 and `120` the 5000 series.
- The driver must let the card use memory that lies in host RAM. If it does not, the start stops with a message that names
  `HOST_NUMA_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED`.
- Windows takes all of the K/V cache in host RAM at the start, so the example keeps it small: one conversation, 196,608 tokens. The two `M5_LANE`
  settings leave the processor out of the computing. These are the settings of that test, not the fastest ones.
- Without `--engine-lib` the server asks for two cards or more. Use a new PowerShell window for other models, because the settings stay in this one.

## Settings

The [common settings](../advanced.md#common-settings) apply (`--max-ctx`, `--reasoning-effort`, `--thinking-budget`,
`--temperature`, `--top-p`, `--top-k`, `--min-p`, `--presence-penalty`, `--frequency-penalty`, `--logit-bias-file`,
`--vision`, `--served-name`, `--host`, `--port`, `--metrics-port`). `--think 0` is served as effort `low`.

| setting | default | what it does |
|---|---|---|
| `--model <dir>` (Docker `QE_MODEL`) | – | the checkpoint directory (`params.json`, `tekken.json`, `consolidated-*.safetensors`) |
| `QE_DEVICES` | every GPU | three cards, e.g. `0,1,2`; [one](#one-card) (e.g. `0`), [two](#two-cards) (e.g. `0,2`) or [four](#four-cards) use builds of their own |
| `M5_GDP` | `int8` | `int8`: fast mode; `bf16`: original mode |
| `M5_KV` | `split`; on one and two cards `ram` | `split`: K/V rows split over the cards (one card: all on it); `copy`: a full copy on every card (three or four cards); `ram`: K/V rows in host RAM ([above](#context-and-memory)) |
| `M5_SLOTS` | `32` | conversations served at once (1-32, at most `M5_ROWS`; [one card](#one-card): 16 fit with the default context); more wait in the queue |
| `M5_ROWS` | `32` | rows a decode step can have: `8`, `16` or `32`. Fewer need less VRAM (`8`: about 0.35 GB and 200 bytes per token of context less on each card) and run at most that many conversations at once |
| `M5_LOOKUP` | `1` | lookup drafts beside the MTP drafts; `0`: off |
| `QE_RESERVE_GB` | `0.75` GiB per card, `1.25` on a card that drives a display | GB each card keeps free beside the K/V pool; one value or one per card, e.g. `0.8,2,0.8` |
| `QE_KV_ARCHIVE_GB` | by host RAM, at least `128` where it fits | host RAM for idle conversations, in GiB; `0` = off |
| `QE_VISION_WAIT_S` | `600` | how long an image request waits for free pool pages before HTTP 503 |
| `QE_VISION_DTYPE` | `fp16` | precision of the image encoder; `bf16`: as up to 2.6.2, `fp32`: the reference, slower |
| `QE_READ_AHEAD` | `1` | after a start the server reads the system prompts and tools of the last three conversations again, from token ids it keeps on disk ([details](../advanced.md#mistral-5-nano)); `0`: off, nothing is kept |

All engine settings: [docs/advanced.md](../advanced.md#mistral-5-nano).

## Benchmarks

**2.7.0** (night of December 24, 2026), fast mode, RTX 3090 cards with GPU P2P, stock clocks, one run per number (club-3090 decode: mean of 5 replies):

The column of two cards is older than the changes of 2.7.2; the numbers since then are under [Two cards](#two-cards).

| point | 3 cards | 2 cards |
|---|---:|---:|
| one conversation, server: Python / JSON / English prose, mean of two texts each (tok/s) | 700 / 744 / 466 | 405 / 397 / 303 |
| 4 / 8 / 16 / 32 conversations, server, all tokens (tok/s) | 1,114 / 1,506 / 1,928 / 2,203 | 623 / 771 / 920 / 1,016 |
| one conversation, engine, 8 kinds of text: no drafts / drafts (tok/s) | 393 / 546 | 263 / 338 |
| club-3090, one conversation: narrative / code (tok/s) | 535 / 671 | 381 / 458 (2.7.2) |
| prompt reading, engine: 10,604 / 32,768 / 131,072 tokens (tok/s) | 23,014 / 21,973 / 21,537 | 11,981 / 13,405 / 12,772 |
| club-3090 prompt reading: 10K / 90K tokens (tok/s) | 20,815 / 20,263 | 13,148 / 14,261 (2.7.2) |
| first token, a message of 7,652 / 30,512 / 121,940 tokens (s) | 0.35 / 1.53 / 6.04 | 0.58 / 2.41 / 9.75 |

Original mode on three cards (2.7.0, engine): 306 / 467 tok/s without / with drafts, a prompt of 10,604 tokens at 13,698 tok/s.

**2.6.0,** both modes. Release build of 2.6.0 (December 21, 2026), RTX 3090 cards with GPU P2P, stock clocks, one run per point (club-3090 decode:
mean of 5 runs). Server points go through the HTTP API with greedy decoding; for several conversations the numbers are the
tokens of all of them together while every reply runs. Engine points use the engine's own tool, no server. The club-3090
points use its `bench.sh` with thinking off (this model then reasons at effort `low`). 2 cards: cards 0 and 2 with the
[two-card build](#two-cards). The numbers of one card are under [One card](#one-card). The totals above 1,000 tok/s are for many short conversations at once.
The method is the same in both tables; the texts are not all the same.

| point | 3 cards, fast | 3 cards, original | 2 cards, fast | 2 cards, original |
|---|---:|---:|---:|---:|
| one conversation, server: Python / JSON / English prose (tok/s) | 672 / 730 / 452 | 572 / 649 / 381 | 339 / 307 / 270 | 283 / 262 / 214 |
| 4 conversations, server, all tokens (tok/s) | 1,057 | 956 | 493 | 406 |
| 8 conversations | 1,416 | 1,284 | 604 | 520 |
| 16 conversations | 1,775 | 1,636 | 709 | 602 |
| 32 conversations | 2,065 | 1,886 | 794 | 676 |
| one conversation, engine, 8 kinds of text: no drafts / MTP and lookup drafts (tok/s) | 393 / 540 | 306 / 448 | 237 / 295 | 182 / 242 |
| club-3090, one conversation: narrative / code (tok/s) | 498 / 606 | 451 / 524 | 256 / 303 | 205 / 251 |
| prompt reading, engine: 8K / 32K / 128K tokens (tok/s) | 16,784 / 15,122 / 13,148 | 14,335 / 12,917 / 11,521 | 9,098 / 8,701 / 7,698 | 6,657 / 6,426 / 5,820 |
| club-3090 prompt reading: 10K / 90K tokens (tok/s) | 14,141 / 12,401 | 12,196 / 10,863 | 7,978 / 7,684 | 6,532 / 6,273 |
| context of one conversation with `--max-ctx 1M` (tokens) | 749,568 | 573,440 | 974,848 | 974,848 |
| experts in host RAM (server defaults) | none | none | 38 % (8.4 GiB per card) | 41 % (9.2 GiB per card) |

### Long conversations

The table above is for short prompts. This one is for agents and long chats: 3 cards, fast mode, `M5_KV=ram`,
`M5_KV_RAM_TOKENS=4M`, `--max-ctx 1M`, greedy, one run per number; 2.6.1 and 2.6.2: December 22, 2026, 2.7.0: December 24, 2026 ("-": not measured).

| point | 2.6.1 | 2.6.2 | 2.7.0 |
|---|---:|---:|---:|
| first token, 604 new tokens in a conversation of 200K tokens (ms) | 346 | 85 | 70 |
| first token, mean of eight messages of 604 to 7,004 tokens in that conversation (ms) | 756 | 281 | 262 |
| reading 202,015 / 314,601 tokens for the first time (s) | 18.8 / 31.1 | 10.6 / 17.2 | 9.7 / - |
| six agents, 315K tokens each, 3 turns: whole session / one turn, mean (s) | 25.4 / 7.85 | 15.1 / 4.61 | - |
| four agents, 242K tokens each, 5 turns: whole session / one turn, mean (s) | 26.0 / 4.61 | 15.8 / 2.75 | - |
| one coding agent, 10 turns from 60K tokens on: whole session / one turn, mean (s) | 14.2 / 1.40 | 8.5 / 0.83 | - |

Fresh prompts, engine alone, at the points of 2.6.0 (tok/s):

| prompt | 2.6.0 | 2.6.2 | 2.7.0 |
|---|---:|---:|---:|
| 10,604 tokens | 15,282 | 21,890 | 23,014 |
| 32,768 tokens | 15,122 | 20,619 | 21,973 |
| 131,072 tokens | 13,148 | 20,503 | 21,537 |
| 10,604 tokens, original mode | 12,800 | 13,676 | 13,698 |
| 10,604 tokens, two cards | 7,756 | 9,431 | 11,981 |

On 2.6.2, beside three running replies, a prompt of 1,007,336 tokens got its first token after 192 s; the longest pause of a reply was 2.2 s.

Writing speed hardly depends on the length of the history any more (2.6.2, same setup, tok/s of all conversations together):

| history of each conversation | 1 conversation | 4 conversations |
|---|---:|---:|
| 62K tokens | 428 | 959 |
| 202K tokens | 432 | 900 |
| 332K tokens | 439 | 897 |

When several agents branch off one long conversation at the same moment, the first reply can take up to 5 s to start, because
each of them copies the conversation first.

Texts of long conversations can differ slightly from 2.6.1, because the attention over the history is rounded in another way:
from 16,384 tokens on for prompts, and for the writing sometimes earlier (seen after 8,193 tokens). I measured the quality as
equal within the noise.

Measured on an earlier build of 2.6.0, 3 cards, fast mode: 8 prompts of 6,674 tokens sent at once are read at 13,087 tok/s
until the last first token.
