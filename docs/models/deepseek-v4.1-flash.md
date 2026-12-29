# DeepSeek-V4.1-Flash

Back to the [README](../../README.md).

**What it is for:** the largest model here, when the computer has 192 GB of RAM or more and a fast SSD: a mixture of experts with 384 experts in each layer. It reads text and
[images](#images), and a conversation can be up to 1M tokens long. It runs from the 1214 checkpoint,
[bpx03/DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-QEngine](https://huggingface.co/bpx03/DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-QEngine): Unsloth's UD-IQ2_XXS experts with 2.31 bits for each weight, and my
conversion of the other weights (Q8_0, the Engram tables Q6_K, the drafter). The tokenizer, the chat template and most of the metadata are Unsloth's too. It answers one
conversation at a time; several take turns.

## What you need

- **Three NVIDIA cards with 24 GB each** ([two](#two-cards) and [four](#four-cards) are opt-in), compute capability 8.6 or 8.9 (RTX 3090 / 3090 Ti, RTX 4090; tuned
  on the 3090). The DSV4 engine is built for sm_86 only, which runs on RTX 4000 (sm_89) cards as is; RTX 5000 cards
  (sm_120) have no code of their own: the driver translates the engine's code for them. I have none; a user has run the model on
  RTX 5080 cards with 16 GB ([#172](https://github.com/bpx03/QEngine/pull/172)). The engine uses the first three cards; a fourth is
  ignored unless `--cards` names four, and two need `--cards 0,1` (without it the start stops with a message when fewer than three are there). The expert pool on each card is sized from its free VRAM, so a card that drives a
  desktop works, with fewer experts in VRAM.
- **GPU P2P between every pair of cards is recommended, not required.** With it, the context reservation is lazy:
  `--max-ctx` defaults to 262,144 and short chats run as fast as at 32K, because the long-context memory is taken from
  the expert pool only while a long prompt needs it and given back after. Without it (a stock driver) the reservation is static: `--max-ctx` still defaults to 262,144, but its memory is held for the
  whole run, so fewer experts fit in VRAM (on my cards without P2P, decode 2-3 % slower at short context than with
  `--max-ctx 32768`). When that context does not
  leave 8 GiB free on the fullest card, the start halves it (down to 32,768) with a WARNING line. Without P2P the cards
  also exchange through pinned host memory. A start-up line says which reservation runs. An explicit `--max-ctx`
  always wins.
- **Host RAM: about 170 GB free** for the full setup (on my machine `MemAvailable` drops by about 165 GB while it loads
  and serves prompts up to 100K tokens). With less, the engine keeps fewer host copies of the experts and reads the rarest
  ones from the GGUF files; I tested that under a RAM hog taken while it serves, not on a machine with less RAM. It never allocates past `MemAvailable` minus
  a safety margin: it serves slower instead of running into the out-of-memory killer, and gives memory back while
  serving when the host runs short.
- **An NVMe drive for the model files.** The two Engram shards (files 6 and 7, about 161 GB) stay on disk and are read row by
  row while a prompt is processed. A hard disk or a network share is far too slow for this.
- **A CPU with AVX-512 is recommended; AVX2 is the minimum** (x86-64-v3: AVX2, FMA, F16C, BMI2). The experts that are
  not in VRAM run on the CPU. The engine picks its CPU kernels at start: the AVX-512 kernels need the Zen 4 set
  (AVX-512 with VNNI, VBMI, BITALG, BF16: AMD Zen 4 / Zen 5, Intel Sapphire Rapids and later); other CPUs get the AVX2
  kernels, with the same output but slower decode. Skylake-SP, Cascade Lake and Cooper Lake Xeons can try the AVX-512BW
  kernels ([a setting of the engine](../engine-settings.md#deepseek-v41-flash), the same output; measured by a user on two Xeon Platinum 8163). The start-up line
  `CPU lane: N threads, AVX-512 kernels` shows which. The CPU part uses 24 threads by default; `--cpu-threads` sets another number.
- Linux and an NVIDIA driver with CUDA 13.1 support, as for the other models.

## Start

```bash
./start.sh deepseek
```

It downloads the model (344 GB), builds the engine and starts it on three cards. [Every question explained](../start.md). Without questions: `./start.sh deepseek --yes`. With Docker:
[Docker](#docker).

## Settings

What a setting costs is calculated for RTX 3090 cards of which one drives a desktop; the engine fits the exact values at the start. What every
option means in general: [Common options](../advanced.md#common-options).

| Setting | On this model | Card memory and RAM | Change it when |
|---|---|---|---|
| `--cards 0,1` | three by default. [Two](#two-cards) (experimental) and [four](#four-cards) only when you name them | the RAM it needs stays the same | you have two or four cards |
| `--max-ctx 262K` | up to 1M | a conversation of 262K takes about 0.85 GB of each card from the model's experts while it is answered (16 bits); short ones take almost nothing | you work with very long texts |
| `--kv-bits 4` | packs the conversation memory. The values stay the same, and so does the speed in my runs ([Packed rows](#packed-kv-rows)) | 0.32 GB instead of 0.85 GB on each card for 262K | long contexts, small cards |
| `--idle-ram 34` | about 34 GB by default; `0` = off, and then one request at a time | what you allow. Beside the 157 GB of experts it is the only large part you can change | the RAM is short |
| `--max-seqs 8` | requests in service at once, in turns; up to 64 | almost none | many agents. The total speed stays that of one |
| `--free-vram 0.6,0.6,1.5` | 0.6 by default | what stays free is missing for the experts, which then come from RAM | the desktop stutters |
| `--cpu-threads 16` | 24 by default: the threads that compute the experts in RAM | none | other programs need the processor, or it has fewer cores |
| `--links host` | the cards exchange through RAM, as without P2P | room for the whole `--max-ctx` is held from the start, so fewer experts lie on the cards | you want to rule out a faulty P2P link. With the default context replies are 2 to 3 % slower |
| `--drafts off` | on by default (DSpark); also the folder of a drafter that lies elsewhere | not counted | you compare runs. Much slower |
| `--free-ram 16` | 12.9 GB by default, and at least that: with less the experts would leave the RAM before the conversations | less for waiting conversations | other programs run short of RAM |
| `--vision 1` | image input, after [one more download](#images) of 0.97 GB | 0.7 GB of the first card | you send images |

Two more are only on this model: `--route-margin 0.05` runs a similar expert that is already on the card instead of one in RAM (7 to 20 % faster, less exact), and `--tier-reset` makes a repeated
request give the same text (one request at a time). Both, and everything else that this engine knows: [Settings of
single engines](../engine-settings.md#deepseek-v41-flash).

## Speed and quality

| RTX 3090 | 3 cards | 2 cards |
|---|---:|---:|
| one conversation, text / code (tok/s) | 96 / 123 | 79 / 96 |
| reading a prompt of 10K / 90K tokens (tok/s) | 4,136 / 4,886 | 3,440 / 4,190 |

### Quality

Closeness to the original weights: next-token KL divergence against a reference run of the original 1214 checkpoint, in my own
fp32 implementation of the model. Only the routed experts were swapped for the quantized ones, so this shows the expert
quantization alone, not the Q8_0 dense weights or the Q6_K Engram tables. Lower KL is closer.

| text | positions | mean KL | top-1 agreement |
|---|---:|---:|---:|
| replies of the earlier 1017 version (greedy, 10 prompts) | 2,130 | 0.058 | 94.4 % |
| WikiText-2 | 6,138 | 0.150 | 91.3 % |
| long book text (12K tokens of context) | 3,071 | 0.104 | 86.4 % |

Scale: the same original weights with only another order of float additions give 0.010 / 0.020 / 0.012 on the three texts.
I also scored three more prompts (code, a readme, a git-log agent session; 1,609 positions) and left them out of the table because they are too sensitive to judge by: KL 0.83,
top-1 72.0 %, where the order of the float additions alone already gives KL 0.51.
club-3090 8-pack, 2.5.0 release build, one sampled run: 128 of 150 scenarios passed with thinking off, 135 with thinking on ([per pack](../benchmarks.md#quality)).
Tool calls: 0 of 24 malformed (24 requests, 4 at a time, thinking on, a tool call required, two tools offered, temperature 0.6).

### Benchmarks

**1214 checkpoint, 2.5.0 candidate build** (3x RTX 3090, P2P, server defaults; club-3090 `bench.sh`,
means of 3 runs after warm-up, the 90K prompt one run):

| | |
|---|---:|
| single-stream decode, narrative / code | 96 / 123 tok/s |
| prefill, 10K-token prompt (9,976 tokens; time to first token) | 4,136 tok/s (2.4 s) |
| prefill, 90K-token prompt (87,000 tokens; time to first token) | 4,886 tok/s (17.8 s) |

**Up to 1M tokens of context** (`--max-ctx 1048576`; the default stays 262,144). One run each on three RTX 3090s with P2P, a development build of 2.5: a source-text
prompt with two facts hidden in it, one early and one in the middle, thinking off:

| prompt | prefill | first token after | decode | facts found |
|---|---:|---:|---:|---:|
| 496,359 tokens | 3,522 tok/s | 141 s | 81 tok/s | 2 of 2 |
| 996,874 tokens | 2,648 tok/s | 377 s | 84 tok/s | 2 of 2 |

Short chats on that server ran as fast as with the default context: narrative 77 and 82 tok/s against 75 and 83, code 124 and 145 against 120 and 143. The
expert pool starts 30 slots per card smaller (of 1,443 to 1,980); a long prompt borrows up to 3.8 GB per card from it and gives it back. Right after the 1M prompt
short chats were up to 15 % slower, after 45 seconds of rest the speed was back. I did not test answer quality at this length beyond the two facts.

The 2.5 defaults against the same build with them off (engine runs; a starting expert ranking measured on this
checkpoint, 2 runs each, up to 1,024 tokens of reply):

| prompt | decode, off | decode, on | host RAM read per token, off | on |
|---|---:|---:|---:|---:|
| 3,543 tokens | 98.0 tok/s | 117.6 tok/s | 0.678 GB | 0.522 GB |
| 6,514 tokens | 92.9 tok/s | 108.5 tok/s | 0.742 GB | 0.549 GB |
| 1,893 tokens | 94.5 tok/s | 109.4 tok/s | 0.741 GB | 0.596 GB |

**1.5.0, the 1017 checkpoint with the Maya-S files** (3 cards, P2P, defaults; club-3090 tools): single-stream decode narrative / code 88 /
120 tok/s, prefill 10K / 90K 4,217 / 4,895 tok/s (first token 2.35 / 17.8 s), 70 / 73 / 78 / 78 tok/s total at 1 / 4
/ 8 / 16 streams (requests take turns; `--max-seqs 16` for 16). Quality: negative log-likelihood 1.635 on my gate
texts (no full-precision reference fits on this machine); 8-pack under [Quality](../benchmarks.md#quality).

More points, also the 1017 checkpoint (1.5.0 release build; 3 cards, defaults unless noted, greedy, DSpark on; one run each):

| DeepSeek-V4.1-Flash, 3x RTX 3090 | P2P | no P2P |
|---|---:|---:|
| single-stream decode, engine, three prompts: git log / code / narrative (tok/s) | 104.0 / 105.5 / 76.3 | 99.8 / 97.9 / 69.7 |
| same, `--route-margin 0.05` | 124.7 / 119.3 / 81.9 | – |
| prefill, 2.5K-token prompt first / second time, 10K-token prompt (s) | 1.44 / 1.28, 2.87 | – |
| prefill, 117K / 233K-token prompt, server (s) | 27.0 / 56.2 | – |
| decode with 117K / 233K tokens of context, server (tok/s) | 103.0 / 91.2 | – |
| 4 agents at once, unrelated prompts, server (total output tok/s; slowest first token) | 65.5; 5.2 s | – |
| 4 / 8 agents at once, shared 7K system prompt, server (total output tok/s; slowest first token) | 99.6 / 97.6; 2.3 / 10.2 s | – |
| ready after start, files in the page cache (s) | 40.9 | – |

The no-P2P column ran with the default 262,144 context, so its reservation is static (P2P turned off on the same
machine).

<a id="how-it-runs"></a>
## How it works

DeepSeek-V4.1-Flash-1214: 40 layers, 384 routed experts per layer plus a shared expert, Engram n-gram memory tables and
compressed sparse attention. QEngine runs it on three 24 GB cards (or [two](#two-cards) or [four](#four-cards), opt-in) plus host RAM, with the DSpark draft model for
speculative decoding. It runs in the same server and API as the other models, with the
limits listed below.

**Model files.** What is in the download:

| part | files | size | in memory |
|---|---|---:|---|
| dense weights, tokenizer, metadata | `UD-IQ2_XXS/*-00001-of-00007.gguf` | 9.2 GB | VRAM |
| routed experts (IQ1_S / IQ2_XXS / IQ2_XS / IQ2_S / Q2_K / IQ3_XXS, 2.31 bits per weight) | files 2-5 | 165.3 GB | the busiest in VRAM, all in host RAM |
| Engram tables (Q6_K) | files 6-7 | 161.3 GB | stay on the NVMe drive |
| DSpark drafter | `dspark/` | 8.0 GB | VRAM |

`gguf_set.py check` says which files are missing, incomplete or wrong and prints the command that fetches them (`--full`
reads every byte and compares the SHA-256). Keep `UD-IQ2_XXS/` and `dspark/` next to each other.

**If you already have Unsloth's files** (`UD-IQ2_XXS` of
[unsloth/DeepSeek-V4.1-Flash-1214-GGUF](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF), revision `d84dcdef`,
files 2-5), you can skip 165 GB of the download:

    hf download bpx03/DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-QEngine --exclude "UD-IQ2_XXS/*-0000[2-5]-of-*" --local-dir models/DeepSeek-V4.1-Flash-1214-QEngine
    python3 tools/dsv4/gguf_set.py assemble models/DeepSeek-V4.1-Flash-1214-QEngine --from /path/to/unsloth/UD-IQ2_XXS

The script checks your files first, then makes the set's expert files from them: without extra disk space when both are on the same btrfs or XFS
filesystem, with `--mode copy` as a full copy, or with `--mode inplace` by changing a few header bytes of your files (`gguf_set.py
restore` puts them back, bit by bit; until then other programs cannot load them). Unsloth's files alone do not run: some of
their dense weights, their single Engram table and their drafter are in formats the engine does not read.

The server recognises the model from the GGUF metadata (architecture `deepseek41`) and loads the DSV4 engine
(`build_dsv4/libqdsv4.so`, built by `./build.sh deepseek`; the Docker image has it). Other files are not tested: the
start checks the model's dimensions and stops with the reason if they differ. The first start writes a few derived
files (tokenizer, the drafter's experts re-packed for the GPU, Engram hash constants) into
`~/.cache/qengine/dsv4/<model id>` (`--cache-dir` moves it; Docker: the `qengine-cache` volume), so the first start takes longer. After that the server
is ready after about 35 s on my machine (files read from NVMe, derived files already written).

<a id="two-cards"></a>**Two cards (opt-in, experimental, since 2.7.1)**

    ./start.sh deepseek --cards 0,1

Two cards hold fewer experts, so the processor and the host RAM do more of the work. The RAM it needs is the same as with three cards.
[wannagoxuf](https://github.com/bpx03/QEngine/pull/172) wrote this and runs it on two RTX 4090. My numbers, `UD-IQ2_XXS`, replies of 256 tokens, greedy, second of two runs:

| RTX 3090 | code | prose | prompt of 6,800 tokens |
|---|---:|---:|---:|
| three cards, P2P | 125 tok/s | 75 tok/s | 3,430 tok/s |
| two cards, P2P | 98 tok/s | 65 tok/s | 2,900 tok/s |
| two cards, no P2P | 82 tok/s | 53 tok/s | 1,920 tok/s |

- **A crash right after a start is fixed, as far as I can tell.** On two RTX 5080 a development version stopped twice with `unspecified launch failure`.
  I could make the same failure happen on my cards: a GPU program was loaded in the middle of a pass while another card waited for it. All of them
  are loaded at the start now. I have no RTX 5080 to check it on, so if it comes back, please open an issue with the log.
- A prompt is split over both cards (42,000 tokens: 3,730 tok/s, without the split 2,400).

<a id="four-cards"></a>**Four cards (opt-in, since 2.5)**

    ./start.sh deepseek --cards 0,1,2,3

The attention, the experts and the output head are split over the first four visible cards, and the fourth card holds more
experts in VRAM. [ben0112](https://github.com/bpx03/QEngine/discussions/170) ran it on four RTX 3090 (2.5.0, PCIe 3.0, P2P): with the same
experts in VRAM 13 of 13 checks were equal to three cards, and 4,000 one-token steps on each way of exchange ran without a
difference. Against three cards on that machine, decode was 3 to 29 % faster (code 65.4 -> 79.4 tokens per second), a prompt of
20K tokens about the same and one of 138K 5 % slower. I have no machine with four cards myself, so it stays off by default.
More results are welcome.

- **GPU P2P between every pair is recommended, not required**, the same as for three cards. When a pair has no P2P, all cards
  exchange through pinned host memory, which is slower; a line at start says which way is used.
- The start tests the exchange between every pair of cards and stops with the reason when data arrives wrong or not at all.
  If a card waits 20 seconds for another one while serving, the server stops with a message that names four cards. To go back
  to three cards, start with `--cards 0,1,2`.
- More cards also exchange more data for every layer, so four cards can be slower than three, above all for decode at long
  context. Compare both on your machine before you keep it:

      python3 tools/dsv4/cards_compare.py --model models/DeepSeek-V4.1-Flash-1214-QEngine/UD-IQ2_XXS

  It checks the machine, then that three and four cards compute the same, then runs a few thousand steps on every way the cards
  can exchange data, then measures both. `--no-p2p` runs everything through host memory. It uploads nothing; the result file holds
  numbers, hardware names and, after a failure, how far each card got.
- Greedy text can differ from three cards after a while, as with another amount of free VRAM (see Known limits).
- One card, or more than four, are not supported.

<a id="images"></a>**Images (since 2.7.1)**

The GGUF files hold the text model only. The weights for images (0.97 GB) come from DeepSeek's own repository, once. The script is in the
source tree, not in the Docker images, and needs only Python 3:

    python3 tools/dsv4/get_vision.py models/DeepSeek-V4.1-Flash-1214-QEngine/vision
    server/run.sh --port 8080 --model models/DeepSeek-V4.1-Flash-1214-QEngine/UD-IQ2_XXS --vision 1

`./start.sh deepseek --vision 1` does both.

The server looks for `vision/vision.safetensors` in the model's directory and beside it. From source it needs PyTorch,
as for the Qwen models; with Docker take the [`vision` image](#docker). Requests are the same as for the other models ([API](../api.md)): several images in one
message, images in earlier turns and in tool results.

- An image takes up to 1,024 tokens, larger ones are scaled down to that as in the original, very small ones up. A new image is computed in about 0.1 s
  (0.2 s for a full screenshot), the last ones are kept.
- The encoder follows DeepSeek's published code and is compared with it number by number: its rows are 2 to 10 times nearer to a run in fp32 than
  those of the published bf16 code. The text model treats an image as the original does, including the separate choice of experts for image positions.
- It keeps about 0.7 GB of the first card (`--vision-device` picks another one), so a few experts fewer fit there. The speed of text was the same in
  my runs, and without `--vision` nothing changes.
- Tested on three and on two RTX 3090: 14 of 14 questions about numbers, shapes, a chart, photos and small print on each, and on three cards eight
  conversations side by side, each with its own picture. I have not run it on cards with 16 GB.

**What works**

- The same server and API as the other models: OpenAI `POST /v1/chat/completions` (streaming or not), Anthropic
  `POST /v1/messages` and `count_tokens`, `GET /v1/models`, `GET /health`. Responses carry `timings` (prompt and
  decode tokens and seconds).
- **Thinking** on by default (`--think`, a request's `enable_thinking`). `reasoning_effort`: `low`, `medium` / `high`,
  `max` / `xhigh`, or a number 1-100 (default 75); `none` turns thinking off. The reasoning comes back in
  `reasoning_content` (OpenAI) or thinking blocks (Anthropic). The thinking budget (`--thinking-budget`, a request's
  `thinking.budget_tokens` / `thinking_budget`) closes the reasoning at its count.
- **[Images](#images)** with `--vision 1`, since 2.7.1.
- **Tool calls** in the OpenAI and Anthropic formats (the model's own DSML call blocks are parsed into tool calls),
  `tool_choice` (`auto`, `none`, `required`, a named tool) and **structured output** (`response_format` `json_object`
  / `json_schema`).
- **Several requests at once** (agents): up to `--max-seqs 8` are in service, more wait in the queue. They take turns
  on the GPU: a long prompt in chunks of 10,240 tokens, an answer in slices of 16 decode passes, so a short request does
  not wait behind a long prompt or a long answer. The engine decodes one conversation at a time, so the total speed
  stays that of one request; a switch between conversations is exact (each one's text is the same as served alone with
  the same expert state).
- **Shared system prompts** (agent teams): when a second conversation starts with the same system message (tools
  included, at least 1,024 tokens) as an earlier one, that part is kept once, and every later conversation with it
  starts from the kept copy and computes only its own part. `--no-prefix-share` turns it off.
- **Multi-turn reuse and a host-RAM archive**: a follow-up turn reuses the cached prompt, also with thinking on;
  regenerating a reply reuses it too. Idle conversations move to host RAM (`--idle-ram`, default 34 GB, least
  recently used out first) and come back with a copy instead of a recompute. `cache_prompt: false` in a request forces
  a full prefill. `usage.prompt_tokens_details.cached_tokens` shows what was reused.
- **Experts seeded from the prompt** (since 2.5): during a long prompt, the experts it uses most are copied into
  VRAM from the prefill's own staging buffers (no extra host-memory read), so the reply that follows reads fewer
  experts from host RAM and decodes faster. It changes which experts sit in VRAM, so it is one more reason greedy text
  can differ (see Known limits).
- **Stop strings** (`stop`), matched in the answer only, never inside the reasoning.
- **Sampling**: `temperature`, `top_p`, `top_k`, `min_p`, `seed`; defaults from the GGUF metadata (temperature 1.0,
  top_p 1.0) unless set with `--temperature` / `--top-p`. Speculative decoding with DSpark keeps the sampled
  distribution exact.
- **Monitoring**: `qetop` and the dashboard on the metrics port (`/api/stats` has a DSV4 panel: held conversation,
  archive, K/V pool, prefix entries, passes). A conversation that has to be computed again because it left the archive
  shows up as a refill, counted with the prefill.

**Known limits**

- No logprobs, no presence / frequency penalty (the DSV4 sampler has none). Activation
  steering works with your own vectors (`--steer`: hidden size 5120, layers 0..39, or one shared
  direction; see [Activation steering](../advanced.md#activation-steering)); no vector is included for this model.
- **Constrained replies**: structured output and `tool_choice` `required` / a named tool decode greedy replies
  (temperature 0) on DSpark passes, each pass checked against the grammar (the same text as one masked step per
  token, about 1.6x faster); sampled constrained replies decode one token per step without drafts, so they are slower.
- **One conversation decodes at a time.** Several requests share the GPU in turns, so the total output speed with 8
  agents is about that of one, and each agent gets its share.
- **Greedy text depends on more than the prompt.** Which experts sit in VRAM changes as the model runs, and the GPU and
  CPU paths round differently, so the same greedy request can give a different text after unrelated requests, with
  another amount of free VRAM (a desktop on a card), with another `--cpu-threads`, with another `--max-ctx` and when a
  prompt is fed in chunks (beside other requests, or after a shared system prompt). The last three come from the
  prefill's CPU expert split, which can be [turned off](../engine-settings.md#deepseek-v41-flash) at a prefill cost. `--tier-reset` makes repeats of
  a request give the same text (see Settings).
- **VRAM taken by another program after the start** (a desktop or browser on one of the cards): the engine gives
  expert memory back when a card falls under 128 MB free and keeps serving. This needs the
  default long context with peer access, or no peer access at all (the expert pool can shrink in both). With peer
  access and `--max-ctx` 32768 or less it cannot: the engine only warns and can still stop on a later allocation;
  `--free-vram` leaves room at the start instead.
  The guard can give back a limited part of the expert pool. In a test where another program took 3 GB on each of the three cards in the middle
  of a 197K-token prompt, about 1.5 GB per card came back; that request then ended with an error (HTTP 500, "no VRAM for
  this request's context K/V"), and the other requests and the server went on.
- Editing an earlier message re-processes the prompt from that point (reuse works when the new prompt extends an old
  one or a kept system prompt).
- Quality is that of the 2.31-bit experts, not of the original checkpoint: see [Quality](#quality). club-3090 8-pack (one sampled run,
  of 150): 128 passed with thinking off, 135 with thinking on.
- The expert ranking that fills VRAM at start (`data/dsv4/expert_profile_maya_s.txt`) was measured on the 1017 checkpoint.
  It only sets the starting point: the engine moves experts in and out of VRAM while it runs.

**The older 1017 checkpoint** ([peasantsmith/DeepSeek-V4.1-Flash-1017-Maya-GGUF](https://huggingface.co/peasantsmith/DeepSeek-V4.1-Flash-1017-Maya-GGUF),
Maya-S files, revision `c33d87b8`): nothing to convert or download again, the same `--model .../Maya-S` command still applies. I measured the
2.5 defaults on the 1214 checkpoint only.

## Packed K/V rows

**Packed K/V rows (opt-in, `--kv-bits 4`)**

The model rounds its compressed K/V rows to 4-bit values, and the engine stores them as 16-bit numbers. With this switch it
stores the 4-bit codes and their scales and unpacks them on reading: the same values in 3.6 times less memory. The cards also hold position tables, which do not change. With them a long
conversation takes 2.6 times less of each card: at 262K tokens at most 0.32 instead of 0.85 GB.

| context (`--max-ctx`) | rows and index keys per card | packed |
|---|---:|---:|
| 32,768 | 106 MB | 29 MB |
| 262,144 | 840 MB | 234 MB |
| 1,048,576 | 3,356 MB | 934 MB |

With the lazy reservation (P2P) this memory is taken only while a long prompt needs it, so a short chat gains little. It
matters most for a very long context on small cards, and for a static reservation, where the memory is held from the start.
Measured on three RTX 3090s with a development build before 2.7, one to three runs, with a fixed set of experts in VRAM so that runs can be
compared: the same text with and without it, a prompt of 40,000 tokens took 11.7 s both ways, one of 100,000 tokens 28.3 s with
it and 28.2 s without, and the writing speed was level.

## Docker

- DeepSeek-V4.1-Flash: mount the package directory, which holds both `UD-IQ2_XXS/` and `dspark/`, and point `QE_MODEL` at
  `UD-IQ2_XXS`, e.g. `-v /path/to/DeepSeek-V4.1-Flash-1214-QEngine:/app/models/dsv4:ro -e QE_MODEL=/app/models/dsv4/UD-IQ2_XXS`.
  Symbolic links inside the mount must resolve inside the container (mount their targets at the same paths). The
  image carries the DSV4 engine built for sm_86 only (it runs on sm_89 cards as is). Options go at the end of the command
  (`--route-margin 0.05`).
- **Images:** fetch the weights on the host into `vision/` beside `UD-IQ2_XXS/` ([above](#images)), take `ghcr.io/bpx03/qengine:vision` and add
  `--vision 1` after the image name. The mount above holds the folder already.
- Docker's default seccomp profile blocks io_uring, so the engine reads its Engram rows with plain reads and logs
  `engram: io_uring unavailable (Operation not permitted): sync preads` at start. Typical prose is barely affected;
  prompts with many Engram reads lose around 10 % of prefill speed. [io_uring and seccomp](../docker.md#io_uring-and-seccomp)
  shows a profile that allows only the io_uring calls.

<a id="download-and-start"></a>
## By hand

Without the setup, for those who want to see every step. [Build from source](../build.md) explains them.

One download, 344 GB, ready to run. From source, in the `QEngine` folder after the [setup](../build.md#setup):

```bash
hf download bpx03/DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-QEngine --local-dir models/DeepSeek-V4.1-Flash-1214-QEngine
python3 tools/dsv4/gguf_set.py check models/DeepSeek-V4.1-Flash-1214-QEngine
./build.sh deepseek
server/run.sh --port 8080 --model models/DeepSeek-V4.1-Flash-1214-QEngine/UD-IQ2_XXS
```

`--model` names the `UD-IQ2_XXS` folder inside the download. Docker: `-e QE_MODEL=/app/models/DeepSeek-V4.1-Flash-1214-QEngine/UD-IQ2_XXS`.
