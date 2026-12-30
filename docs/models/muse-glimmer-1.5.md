# Muse Glimmer 1.5

Back to the [README](../../README.md).

**What it is for:** chat, code and agents on one card, and the only model here that watches videos. It is Meta's dense model with 29.8 billion parameters, run from Meta's own INT4
checkpoint [meta-models/Muse-Glimmer-1.5-30B-INT4](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4) and its assistant
[meta-models/Muse-Glimmer-1.5-30B-INT4-assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4-assistant) as they are published, with no conversion. A
conversation can be up to 1M tokens long, also on one 24 GB card.

<a id="what-it-needs"></a>
## What you need

- **One card with 24 GB, or two or three with 16 GB or more**, RTX 3000, 4000 or 5000 series. I can test on RTX 3090 cards only. Users
  have run it on one RTX 4090 ([#200](https://github.com/bpx03/QEngine/issues/200)) and on one to three RTX 5080 ([#196](https://github.com/bpx03/QEngine/issues/196)).
- **On two cards with 16 GB** prompts are read in smaller pieces, because the cards do not hold all the weights twice. That takes longer; I have
  not measured it.
- **One card with 16 GB** starts too, without the assistant, so it writes one token per step. How much context fits depends on what is free. On a
  3090 with the rest of its memory taken by another program I saw 120,832 tokens with about 16 GB free and 57,344 with 15.5 GB; an RTX 5080 with
  16.4 GB free served the default 262,144 ([#196](https://github.com/bpx03/QEngine/issues/196)).
- The engine takes all the cards that help, at most three, and the log says which ones and why another was left out. `--cards 0` or
  `--cards 0,2` picks them yourself.
- **GPU P2P is optional.** It is found at the start. Without it the cards exchange their data through host RAM: the same text, but
  slower: one conversation writes 430 instead of 526 tok/s on three cards (18 % less) ([with and without GPU P2P](../hardware.md#with-and-without-gpu-p2p)).
- **Cards of different size** work together.
- **Host RAM:** 32 GB is enough to run it. More RAM keeps more waiting conversations (below).
- Linux or [Windows](#windows), and an NVIDIA driver with CUDA 13.1 support, as for the other models.

The text does not depend on the number of cards. One, two and three RTX 3090 gave the same bits in every comparison I ran, with and
without P2P.

## Start

```bash
./start.sh glimmer
```

It downloads the model and its assistant (17.8 GB together), builds the engine and starts it. [Every question explained](../start.md). Without questions: `./start.sh glimmer
--yes`. With Docker: [By hand](#download-and-start).

## Settings

What a setting costs is calculated for RTX 3090 cards of which one drives a desktop; the engine fits the exact values at the start. What every
option means in general: [Common options](../advanced.md#common-options).

| Setting | On this model | Card memory and RAM | Change it when |
|---|---|---|---|
| `--cards 0,2` | all cards that help, at most three | the weights are shared: about 13 GB on one card, a third of it on each of three | another program needs a card |
| `--max-ctx 262K` | up to 1M, on one 24 GB card too | it takes 4,256 bytes per token on one card, 2,128 on two or three, in every K/V format: a full conversation of 262K is 1.1 GB, or 0.6 GB on each | you work with very long texts |
| `--kv-pool 1M` | room for all conversations together. By default all that is free: about 1.35M tokens on one card, 3.2M on two | 1M tokens: 4.5 GB on one card, 2.2 GB on each of two | a game or another program needs card memory |
| `--kv-bits 4` | how exactly the 39 layers that see the last 2,048 tokens are stored: 8 bits (default), 4 or 16. 8 are as near to the original as Meta's own scheme (0.072 against 0.070), 4 a little less (0.081); 16 is Meta's scheme to the letter and no nearer (0.077) ([more](../kv-cache.md#muse-glimmer-15)) | for each conversation that runs: 4 bits 33 MB less, 16 bits 85 MB more | many short conversations on a small card (4). 4 bits write about 5 % slower; 16 bits write 14 to 21 % slower and read about 26 % slower ([numbers](../kv-speeds.md)) |
| `--max-seqs 4` | 16 by default, up to 32 | about 0.1 GB for each conversation that runs, beside its text (8 bits) | many agents or users |
| `--drafts off` | on by default (the assistant); also the folder of an assistant that lies elsewhere | about 1.6 GB: room for 1.75M tokens on one card instead of 1.35M | you need the room more than the speed: it writes less than half as fast |
| `--links host` | the cards exchange through RAM, as without P2P; the same text | none | you want to rule out a faulty P2P link. Three cards: 430 instead of 526 tok/s |
| `--free-vram 1.5` | 0.6 at least | 3 instead of 1.5 on one card: room for 1.02M tokens instead of 1.35M | the desktop stutters |
| `--idle-ram 20` | 35 % of the RAM by default | what you allow; a conversation of 100K tokens takes 0.5 GB | other programs need the RAM |
| `--free-ram 16` | 8 GB or 5 % of the RAM by default, the larger | less for waiting conversations | other programs run short of RAM |
| `--vision 0` | images and videos are on by default | 1.7 GB of RAM for the encoder, up to 2 GB for recent images; on the card only while an image is read | you never send any |
| `--reasoning-effort low` | low, medium, high, xhigh (default). It always thinks; `--think 0` is served as `low` | none | answers take too long |

The 13 layers that see the whole text always have the 4 bits they were trained with. Everything else that this engine knows: [Settings of single
engines](../engine-settings.md#muse-glimmer-15).

## Speed and quality

| RTX 3090 | 1 card | 2 cards | 3 cards |
|---|---:|---:|---:|
| one conversation, text / code (tok/s) | 160 / 288 | 243 / 411 | 339 / 590 |
| first token, a short message in a conversation of 103K to 122K tokens (s) | 0.11 | 0.07 | 0.06 |

The distance to Meta's INT4 model is 0.036 (KLD), with the same most likely token at 807 of 864 places. How that was measured is under [How it works](#how-it-runs).

### Benchmarks

Release build of 2.7.0, RTX 3090 cards with GPU P2P, stock clocks, one run per number. The first row is all tokens
over all the time of 27 answers of 700 tokens, club-3090 decode the mean of 5 replies. The club-3090 points use its `bench.sh` with thinking off, which this model serves as effort
`low`. The rows marked "engine" use the engine's own tool, the others go through the server.

| point | 1 card | 2 cards | 3 cards |
|---|---:|---:|---:|
| one conversation, nine kinds of text, temperature 1 (tok/s) | 249 | 385 | 526 |
| 2 / 4 / 8 conversations, engine, greedy, all tokens (tok/s) | 499 / 753 / 1,088 | 774 / 1,090 / 1,531 | 933 / 1,261 / 1,672 |
| reading a prompt of 25K / 100K tokens (tok/s) | 3,540 / 3,020 | 6,871 / 5,830 | 9,897 / 8,450 |
| reading 2,048 tokens behind a history of 194K, engine (tok/s) | 1,983 | 3,889 | 5,760 |
| club-3090, one conversation: narrative / code (tok/s) | 160 / 288 | 243 / 411 | 339 / 590 |
| club-3090 prompt reading: 10K / 90K tokens (tok/s) | 3,683 / 3,054 | 7,067 / 5,919 | 10,232 / 8,631 |
| first token, a message of 132 tokens in a conversation of 103K to 122K tokens (s) | 0.11 | 0.07 | 0.06 |
| first token, a question about one minute of video at 1280 × 720 (s) | 15.6 | 8.1 | 5.6 |

**A board with one slow link** (three cards). On some boards a card is very slow when it sends to two others at once. The start measures this (a line `stores ... bytes a tick into two cards at once` for each card), and such a card then sends to one
card only, which passes the data on. On the machine it was written for, one conversation went from 190 to 401 tok/s. Where no card is slow, nothing changes. Since 2.7.1.

**Cards of different size** (another number of cores, for example an RTX 4070 Ti SUPER and an RTX 3060) work since 2.7.1. In 2.7.0 a prompt of about 200 tokens or more could end the server there with `unspecified launch failure`.

<a id="how-it-runs"></a>
## How it works

The model has 52 layers. 39 of them (the local layers) look at the last 2,048 tokens only, the other 13 (the global layers) at the
whole conversation. It has an engine of its own (`src/models/glimmer`), one library for one, two or three cards.

**Number formats.** Meta trained the INT4 model for this scheme: weights in INT4, the inputs of all linear layers in INT8, the K/V
cache of the global layers in 4 bits and that of the local layers in BF16 or FP16. By default QEngine follows it except in the attention, where
it rounds more:

- **The K/V cache of the local layers is INT8,** not BF16 or FP16.
- **The attention is computed in INT8, in all 52 layers.** Queries, keys and values are INT8 (the 4-bit K/V of the global layers is
  widened to INT8 first), and the attention weights are rounded to 8 bits. Meta's scheme does not round these steps to 8 bits.

Since 2.7.3 `--kv-bits 16` keeps these K/V in BF16 and computes the attention over them in FP16, as in Meta's scheme. To see what the default costs, I computed the model outside the engine with one rounding at a time (5 short texts)
and compared the squared error that each adds to the output of a layer. The INT8 attention, with the INT8 K/V, makes up about 1 % of
the total. Nearly all the rest comes from Meta's own scheme, most of it from the INT8 inputs.

BF16 is not exact either. On 3,072 tokens I computed the model three times outside the engine, with only the attention changed:

| Attention | KLD against fp32 | Same top token | Mean negative log-likelihood |
|---|---:|---:|---:|
| fp32 | - | - | 2.1242 |
| Q, K, V and the result rounded to BF16 | 0.0319 | 2,830 of 3,072 | 2.1285 |
| INT8 in all layers, as the engine does it | 0.0343 | 2,816 of 3,072 | 2.1273 |

So on this text the INT8 attention moves the model about as far as rounding to BF16 does.

<a id="kv-cache"></a>**K/V cache in short:** 4 bits in the 13 global layers, always. In the 39 local ones 8 bits by default, or 16 or 4 with `--kv-bits`. Compared with the original model without any rounding, computed outside the
engine on five short texts (480 places): Meta's scheme 0.070, 8 bits 0.072, 16 bits 0.077, 4 bits 0.081. The first three are as close together as two computations of the same scheme, so 16 bits bring nothing; 4 bits lose a little
([how to read this](../kv-cache.md#how-to-read-the-distance)). 8 bits in the global layers would not bring the model nearer either, and long conversations would take twice the memory, so there is no setting for that.

**Drafts.** The assistant proposes the next tokens in blocks of up to 15 and the model checks them all in one step. They never change
the text: with and without the assistant you get the same tokens, greedy or sampled.

**Quality.** The mean next-token KLD is 0.036, with the same most likely token at 807 of 864 places (9 texts). The reference is Meta's
scheme as published, with BF16 K/V in the local layers and everything Meta does not round in fp32, so the number includes the
differences above. It is not zero for an exact computation either: on five of these texts, the same reference computed on the CPU and
on a card differs from itself by 0.043, and the engine from the CPU reference by 0.033. This does not compare with the original BF16
model; for that step Meta's model card gives an average accuracy loss of 2.0 %.

On 3,072 tokens of another text the mean negative log-likelihood is 2.127 with the engine and 2.124 with a reference that has the
local K/V and the attention in fp32. The engine's side of all this was measured on development builds. club-3090 8-pack, effort
`xhigh`: 133 of 150.

## What works

- The same server and API as the other models: OpenAI `POST /v1/chat/completions` (streaming or not), Anthropic
  `POST /v1/messages`, `GET /v1/models`, `GET /health`.
- **Tool calls** in the OpenAI and Anthropic formats, `tool_choice` (`required`, a named tool), structured output
  (`response_format` with a JSON schema).
- **Reasoning effort** `low`, `medium`, `high` or `xhigh` (default). `minimal` is served as `low` and `max` as `xhigh`. The model has no mode
  without reasoning, so thinking off is served as `low`. Thinking budgets work as on the other models.
- **Sampling** with the defaults of the model card: temperature 1.0, top_p 0.95, top_k 64. Presence and frequency penalties,
  `logit_bias` and `logprobs` work.
- **[Images](#images) and [videos](#videos)**, with nothing to turn on.
- **Several conversations at once:** 16 by default, up to 32 with `--max-seqs`. They share one pool of K/V pages, so a single
  conversation can use nearly all of it. Several prompts are read in the same step, and replies go on while a new prompt is read.
- **Prefix reuse:** a conversation goes on from where it was, and a new one that begins like another (the same system prompt and tools)
  starts from the shared part. The model's template writes the date into the system message; a conversation keeps the date of its first
  request, so nothing is read again after midnight (`chat_template_kwargs.current_date` sets another one). Idle conversations have a copy in host RAM and come back from there when the cards needed the room.
- **[Steering vectors](../advanced.md#activation-steering)** in `add` and `project` mode. QEngine includes none for this model.
- **Memory for other programs:** when a game or another program takes card memory while the server runs, the pool gives way, and grows
  again when the memory is free.

With many clients at once, long prompts wait. In a test with 24 clients on three cards, half of the prompts of 8,000 to 40,000 tokens
got their first token after 28 seconds or more, with 8 clients on one card after 41. With more and longer prompts the queue grows
quickly: in a run of ten minutes before this version's queue settings it was 170 seconds. On two and three cards, reading gets more of the
time while more prompts wait than replies run, so the replies are written more slowly then (32 instead of 58 tok/s each in that test);
`--prefill-share-min 0.5` turns that off. With a few conversations at once none of this matters.

Not supported: audio (the sound of a video is ignored), K/V in host RAM, and more than three cards.

`--disk-cache DIR` keeps complete host copies of idle conversations in `DIR` (one `.bin` file per conversation, up to `--disk-cache-gb`), so they survive a restart; a file is written when a conversation leaves host memory or at `--persist-idle` and shutdown, and refused after a change of what it was written for: the K/V format (`GLIMMER_KV`), the window, unit or page size, the model's shape or folder, or (not on Windows) the size or time of a weight file or `config.json`. **It wears out the SSD:** each write stores the whole conversation again.

## Context and memory

The default context is 262,144 tokens per conversation. `--max-ctx 1M` raises it to 1,048,576, the model's limit, and one 24 GB card can
serve that: the pool of one RTX 3090 held 1.94 million tokens for all conversations together (development build). If the context does not fit, the server
lowers it at the start and logs a warning.

If a card has too little free memory for everything, the start does without the assistant first, and then with smaller buffers for
prompts. The log says so.

**Idle conversations** may take up to 35 % of the RAM. `--idle-ram` sets another limit in GB. The server gives this memory back when
the machine runs low. On Windows with less than 48 GB of RAM they are kept in ordinary RAM that Windows may page out, and on one card
the token embedding (0.69 GB) is on the card instead of in pinned RAM ([windows.md](../windows.md#ram-and-the-pagefile)).

## Images

Image input is on from the start. The image encoder is part of the engine, so it needs no PyTorch and works in the standard Docker
image, not only in the `vision` one. It takes card memory only while it computes, and gives it back afterwards.

- An image takes one token per 28 × 28 pixels, at most 4,096. Larger images are scaled down; `--max-image-pixels` sets a lower limit.
- Time in the encoder on an RTX 3090: 65 ms for an image of 256 tokens, 144 ms for 736 and 0.90 s for 3,996. An image is computed
  on one card, so it takes as long with two or three.
- The encoder's weights take 1.7 GB of host RAM. The server reads them after the start, once nobody has asked for anything for 10 seconds;
  an image that comes earlier waits for them. A cache of up to 2 GB keeps encoded images. An
  image that stays in the conversation is encoded once, also when a long conversation (more than about 100 large images) has more of them
  than the cache holds (an image given as a URL is then fetched and encoded again). On Windows with less than 64 GB of RAM the weights are read by the first image, and the cache is 1/32 of the RAM (at most
  2 GB).
- Images work in user messages and in tool results.
- `--vision 0` turns images and videos off.

## Videos

Videos work the same way: nothing to turn on, on both APIs, in user messages and in tool results. [How to send one](../api.md#videos).

- **What the model sees:** single frames with their times, 2 a second and at most 600, spread evenly from the first frame to the last. A
  video of more than 5 minutes is seen more thinly, but never cut. The request can ask for more or fewer frames a second (`fps`) and set
  a lower limit (`max_frames`). The sound is ignored.
- **Prompt tokens:** two frames take up to 256 tokens and about 8 for their time. A minute of video is up to 16,000 tokens, five minutes
  and more up to 80,000. A lower `fps` or `max_frames` makes the prompt shorter.
- **Files:** MP4, MOV, MKV, WebM, AVI, FLV, Ogg, MPEG and TS. H.264, H.265, VP8, VP9, MPEG-2 and MPEG-4 work. **AV1 needs `ffmpeg`**
  and `ffprobe` on the PATH: the OpenCV version that comes with QEngine cannot decode it. The Docker images have no `ffmpeg`, so there the
  server answers HTTP 400, and the video has to be converted first, for example to H.264.
- **Limits:** 180 seconds for decoding, 35 million pixels a frame (8192 × 4320), 432,000 frames in the file (2 hours at 60 a second), and
  for a video from a URL 512 MB and 120 seconds for the download. Above a limit the server answers HTTP 400 and says which one it was.
  The whole file is decoded even when few frames are used, so `max_frames` saves tokens but not decoding time.
- **Damaged files:** a video file that is cut off is read as far as it goes, and its last readable frame stands for the rest. In a later
  turn that frame can look slightly different, and a very long cut-off file can run into the time limit (HTTP 400).
- **Several cards** share the work of a video, each with its own frames.
- **The next message** about the same video starts from the cache, and nothing is decoded again.
- **Decoder:** OpenCV, which is in both Docker images, in the Windows package and in `requirements.txt`. Without it the server uses the
  programs `ffmpeg` and `ffprobe` if it finds both. It needs no PyTorch.

So far I have run the model on MP4 videos of up to one minute with frames of 1280 × 720. Longer videos and the other file types I have
tested only up to the point where their frames go to the model. Please tell me if one of yours does not work.

## Docker

The standard image and the `vision` image both run this model, with images and videos. Mount the folder that holds both downloads, as in the
[start command](#download-and-start). `--cards 0` or `--cards 0,2` at the end of the command picks the cards.

## Windows

**Experimental.** Tested on Windows 11 with three RTX 3090 cards: one, two and three cards, chat, tools and images; users have run it on one
RTX 4090 ([#200](https://github.com/bpx03/QEngine/issues/200)) and on two cards of different size ([#201](https://github.com/bpx03/QEngine/issues/201)).
The installer has the engine, and the panel downloads both parts of the model and sets up profiles for one, two and three cards.

| club-3090, one conversation, RTX 3090, Windows | 1 card | 2 cards | 3 cards |
|---|---:|---:|---:|
| narrative / code (tok/s) | 158 / 303 | 215 / 365 | 263 / 477 |
| prompt reading, 10K tokens (tok/s) | 3,967 | 6,758 | 9,850 |

One card matches Linux. Cards on Windows have no GPU P2P, so several cards write 11 to 22 % slower than on Linux with P2P. Without P2P the
window attention of small rounds (`k_winzero`) is on for two and three cards on Windows, as for one card.
When the 3-card profile includes the card that drives the screen, the launcher keeps 1.5 GB free on it.
[More about Windows](../windows.md)

<a id="download-and-start"></a>
## By hand

Without the setup, for those who want to see every step. [Build from source](../build.md) explains them.

**The model is two downloads**, 17.8 GB together: the model (16 GB) and its assistant (1.75 GB), which writes the drafts. Without the assistant
the model runs too, but much slower: 60 instead of about 160 tok/s on one RTX 3090.

From source, in the `QEngine` folder after the [setup](../build.md#setup):

```bash
hf download meta-models/Muse-Glimmer-1.5-30B-INT4 --revision a40eef960bfbb0afd41ced4ba1fc168f46d968bf \
  --local-dir models/Muse-Glimmer-1.5-30B-INT4
hf download meta-models/Muse-Glimmer-1.5-30B-INT4-assistant --revision 1966a87abdb368b106ae19d1382667ecf6d0b928 \
  --local-dir models/Muse-Glimmer-1.5-30B-INT4-assistant
./build.sh glimmer
server/run.sh --port 8080 --model models/Muse-Glimmer-1.5-30B-INT4
```

The server looks for the assistant beside the model, in a folder with the same name plus `-assistant`. If yours is elsewhere, name it:
`--drafts /path/to/assistant`. The revisions are the ones I tested.

With Docker, download both folders as above, into `models` (the [README](../../README.md#linux-with-docker) has the steps before that), then:

```bash
docker run -d --name qengine --restart unless-stopped \
  --gpus all --ipc=host --ulimit memlock=-1 \
  -p 127.0.0.1:8080:8080 -p 127.0.0.1:9393:9393 \
  -v "$PWD/models:/app/models:ro" -v qengine-cache:/root/.cache/qengine \
  -e QE_MODEL=/app/models/Muse-Glimmer-1.5-30B-INT4 \
  ghcr.io/bpx03/qengine:latest
```

The model name in requests is `muse-glimmer-1.5-30b-qengine`.
