# Benchmarks

Back to the [README](../README.md).

How fast each model is, and how close it stays to its original. I measured everything here myself, on one computer with three RTX 3090 cards. Your numbers will differ, but the order of the models and the gain from another card should be similar.

**First:** [How I test](#how-they-were-measured)

**Then each model:**

- [Qwen4-35B-A3B](#qwen4-35b-a3b): runs on 1, 2 or 3 cards
- [Muse Glimmer 1.5](#muse-glimmer-15): runs on 1, 2 or 3 cards
- [Mistral 5 Nano](#mistral-5-nano): runs on 1, 2 or 3 cards
- [Qwen3.8-27B](#qwen38-27b): runs on 1, 2 or 3 cards
- [Inkling-2-Mini](#inkling-2-mini): runs on 1 or 2 cards
- [Qwen3.8-Flash-Next](#qwen38-flash-next): runs on 2 or 3 cards
- [gpt-oss-120B](#gpt-oss-120b): runs on 3 cards
- [DeepSeek-V4.1-Flash](#deepseek-v41-flash): runs on 2 or 3 cards
- [GLM-5.3-Flash](#glm-53-flash): runs on 3 cards

**At the end:** [All models side by side](#headline-numbers) · [Quality tests in detail](#quality) · [Measure your own setup](#measure-your-own-setup)

<a id="how-they-were-measured"></a><a id="writing"></a><a id="several-conversations-at-once"></a><a id="reading-a-prompt"></a><a id="how-close-to-the-original"></a>
## How I test

**The computer:** three RTX 3090 cards with 24 GB each, in PCIe 4.0 x16 slots. They exchange data directly (P2P, through the patched driver). "2 cards" are two of them.

**The settings:** those that each model has by default, so with [drafts](features.md#every-model-has), on every number of cards that it runs on.

**Where the numbers come from.** From two test programs of the [club-3090](https://github.com/noonghunna/club-3090) project, which are not mine. They talk to the running server like any app, through its API:

| Numbers | Program | What it does |
|---|---|---|
| Plain text, Code | [`bench.sh`](https://github.com/noonghunna/club-3090/blob/master/scripts/bench.sh) | asks for an essay of 800 words about transformer attention, and for a quicksort in Python with comments. Three answers to warm up, then five that count; the table shows their mean. Only the writing is timed. |
| Reading 10K, 90K | `bench.sh` | sends a new text of 10,000 and one of 90,000 tokens, and times how long the first word takes |
| Conversations at once | [`concurrency-probe.sh`](https://github.com/noonghunna/club-3090/blob/master/scripts/concurrency-probe.sh) | sends 1, 4, 8, 16 or 32 different prompts of about 256 tokens at the same moment, and each answer has 256 tokens. All tokens of all answers are divided by the time from the first request to the last word, so reading the prompts is part of it. Three rounds; the table shows the last. |

To repeat it, start the server and run these in the folder of club-3090:

```bash
./start.sh qwen4 --max-seqs 32                    # in the folder of QEngine

URL=http://127.0.0.1:8080 RUNS=5 WARMUPS=3 ENABLE_THINKING=0 bash scripts/bench.sh
URL=http://127.0.0.1:8080 CONCURRENCY=16 PROMPT_TOKENS=256 GEN_TOKENS=256 ROUNDS=3 bash scripts/concurrency-probe.sh
```

The first numbers were measured with room for 4 conversations, as the setup recommends, those of many conversations with room for 32 (`--max-seqs 32`), or for as many as the model takes. My own runs send new prompts at every step, so that no model answers from its memory of the step before.

Every speed is in tokens per second and varies from run to run: plain text by about 3 %, code by up to 9 %. One token is about three quarters of a word. For each model you find:

| In the tables | What it means |
|---|---|
| Plain text, Code | How fast the answer appears, for one conversation. 160 tokens per second are about 120 words per second, far faster than anyone reads. Code is faster, because it is easier to predict. |
| Reading 10K, 90K | How fast the model reads a prompt of 10,000 or 90,000 tokens before it answers. At 10,000 tokens per second a file of 5,000 words is read in less than a second. In a conversation that goes on, only your new message is read. |
| Conversations at once | What all of them write **together**, for agents or for more than one person. With 1,600 for 16 conversations each one gets about 100. |
| Distance (KLD) | How much the predictions differ from the original; 0 is no difference ([more](kv-cache.md#how-to-read-the-distance)). |
| Same top token | How often both would choose the same next token. |
| Quality test | How many of 150 tasks the model solved ([the tasks](#quality)). |

- One conversation has another number in the second table than in the first: the prompts are different, the answers are short, and the reading counts.
- The models are compared with different originals, so do not compare one model with another by the distance.

<details>
<summary><b>Which release, how many runs, small print</b></summary>

Writing and reading are the mean of so many runs, each with five replies:

| Model | Release | Runs |
|---|---|:---:|
| Muse Glimmer 1.5 | 2.7.0 | 1 |
| Mistral 5 Nano | 2.7.0; two cards 2.7.2 | 1 |
| Qwen4-35B-A3B | 2.7.3 | 1 |
| Qwen3.8-27B | one card 2.7.3; two before 2.0; three 1.5.0 | 1; 6 on three |
| Inkling-2-Mini | 1.6.0 | 1 |
| Qwen3.8-Flash-Next | two cards 2.7.3; three: writing 2.4.0, reading 1.5.0 | 1; 2 on three |
| gpt-oss-120B | 1.5.0 | 1 |
| GLM-5.3-Flash | 1.5.0 | 4 |
| DeepSeek-V4.1-Flash | two cards 2.7.3; three before 2.5.0 | 1; 2 on three |

- All numbers of 2.7.3: thinking off, without images, room for 4 conversations as the setup recommends. Before that the Qwen3.8 models ran with thinking on at effort low and with images on. Mistral 5 Nano and Muse Glimmer 1.5 ran with thinking off, which both serve as effort `low`.
- 1.5.0 stands for its release candidates. GLM-5.3-Flash: 3 runs for writing. gpt-oss-120B read prompts of 86,786 to 89,999 tokens, five times.
- The distances come from the same builds, except: Inkling-2-Mini a development build of 1.6, Muse Glimmer 1.5 and Mistral 5 Nano of 2.7 (`--weights original` 2.6.0), DeepSeek-V4.1-Flash a separate program.
- Conversations at once: 2.7.3 for every model. The last of three rounds; one round for DeepSeek-V4.1-Flash and GLM-5.3-Flash with 16 and 32. DeepSeek-V4.1-Flash on three cards with 4: the second, because another program disturbed the third.
- Since 1.3.6 the server counts the token that ends a reply ([details](api.md#thinking-budget-and-the-answer-tail)), so newer numbers hold one token more per reply than older ones on the pages of the models.

</details>

## Qwen4-35B-A3B

The fastest on one and two cards, and on three with 8 or more conversations at once. [About the model](models/qwen4-35b-a3b.md)

| | Plain text | Code | Reading 10K | Reading 90K |
|---|:---:|:---:|:---:|:---:|
| **1 card** | 306 | 535 | 10,342 | 9,808 |
| **2 cards** | 417 | 681 | 16,472 | 18,402 |
| **3 cards** | 401 | 680 | 16,506 | 18,243 |

| Conversations at once | 1 | 4 | 8 | 16 | 32 |
|---|:---:|:---:|:---:|:---:|:---:|
| **1 card** | 338 | 631 | 956 | 1,149 | 1,258 |
| **2 cards** | 427 | 830 | 1,360 | 1,681 | 1,879 |
| **3 cards** | 426 | 991 | 1,516 | 1,971 | 2,428 |

There are four versions, and the setup asks which one you want. The tables above show the recommended one.

| Version | Distance | Same top token | Writing speed |
|---|:---:|:---:|:---:|
| 4-bit, recommended | 0.072 | 90.0 % | as above |
| 6-bit, nearest to the original, needs two cards | 0.041 | 92 % | -8 to -10 % |
| 4-bit everywhere, a little faster | 0.131 | 85.4 % | +6 to +12 % |
| 4-bit, first version | 0.088 | 88.9 % | about the same |

Distance: compared with the original in 16 bits.

- On three cards one conversation uses two of them, and others go to the third. `--split tp` gives it all three ([more](models/qwen4-35b-a3b.md#three-cards-mixed-replicas)).
- Long conversations: [on one card](models/qwen4-35b-a3b.md#long-context-decode-on-one-card).

## Muse Glimmer 1.5

Runs on one card, and gains from every further one. [About the model](models/muse-glimmer-1.5.md)

| | Plain text | Code | Reading 10K | Reading 90K |
|---|:---:|:---:|:---:|:---:|
| **1 card** | 160 | 288 | 3,683 | 3,054 |
| **2 cards** | 243 | 411 | 7,067 | 5,919 |
| **3 cards** | 339 | 590 | 10,232 | 8,631 |

| Conversations at once | 1 | 4 | 8 | 16 | 32 |
|---|:---:|:---:|:---:|:---:|:---:|
| **1 card** | 234 | 610 | 751 | 989 | 940 |
| **2 cards** | 368 | 957 | 1,229 | 1,466 | 1,305 |
| **3 cards** | 513 | 1,169 | 1,455 | 1,627 | 1,638 |

**How close:** distance 0.036, same top token 807 of 864, compared with the published INT4 model in 32 bits.  
**Quality test:** 133 of 150 (effort `xhigh`).

- It computes the same bits on one, two and three cards.

## Mistral 5 Nano

The fastest on three cards for one conversation. [About the model](models/mistral-5-nano.md)

| | Plain text | Code | Reading 10K | Reading 90K |
|---|:---:|:---:|:---:|:---:|
| **1 card** | 151 | 151 | 3,766 | 5,158 |
| **2 cards** | 381 | 458 | 13,148 | 14,261 |
| **3 cards** | 535 | 671 | 20,815 | 20,263 |

| Conversations at once | 1 | 4 | 8 | 16 | 32 |
|---|:---:|:---:|:---:|:---:|:---:|
| **1 card** | 138 | 229 | 311 | 407 | 360 |
| **2 cards** | 343 | 717 | 779 | 1,019 | 1,125 |
| **3 cards** | 556 | 932 | 1,251 | 1,450 | 1,671 |

**How close:** distance 0.0056, same top token 97.0 %, compared with the published weights in 32 bits.  
**Quality test:** 128 of 150 with effort `low`, 135 with `high`.

- On one card the experts lie in RAM. There the distance is 0.0065.
- Nearer to the original: `--weights original`, 0.0052 and 97.4 %.
- Long conversations: [on the page of the model](models/mistral-5-nano.md#long-conversations). The numbers of 2.6.0: [below](#mistral-5-nano-260).

## Qwen3.8-27B

A dense model: it needs more computing for every word than the others of its size. [About the model](models/qwen3.8-27b.md)

| | Plain text | Code | Reading 10K | Reading 90K |
|---|:---:|:---:|:---:|:---:|
| **1 card** | 138 | 261 | 2,563 | 1,974 |
| **2 cards** | 211 | 401 | 4,462 | 3,604 |
| **3 cards** | 275 | 524 | 6,188 | 4,994 |

| Conversations at once | 1 | 4 | 8 | 16 | 32 |
|---|:---:|:---:|:---:|:---:|:---:|
| **1 card** | 218 | 376 | 396 | 435 | 449 |
| **2 cards** | 338 | 602 | 797 | 833 | 998 |
| **3 cards** | 385 | 731 | 974 | 1,018 | 1,181 |

**How close:** distance 0.0154, same top token 95.3 %, compared with the original in 16 bits.  
**Quality test:** 114 of 150 without thinking, 128 with it.

- On one card at most six conversations run at once, and the others wait. That is why the total hardly grows from 8 on.
- There is an [INT8 version](models/qwen3.8-27b.md#int8-weights-27b-opt-in-experimental) that is nearer to the original.

## Inkling-2-Mini

Nearest to its original. Runs on one or two RTX 3000 cards. [About the model](models/inkling-2-mini.md)

| | Plain text | Code | Reading 10K | Reading 90K |
|---|:---:|:---:|:---:|:---:|
| **1 card** | 162 | 223 | 6,186 | 4,945 |
| **2 cards** | 230 | 330 | 9,430 | 8,860 |

| Conversations at once | 1 | 4 | 8 |
|---|:---:|:---:|:---:|
| **1 card** | 157 | 269 | 331 |
| **2 cards** | 218 | 398 | 448 |

**How close:** distance 0.00539, same top token 97.6 %, compared with the model in 32 bits.  
**Quality test:** 122 of 150 without thinking, 124 with it.

- It takes at most 8 conversations at once.
- The published 16-bit model itself has a distance of 0.00592, so this one is not further away.
- With drafts and nine kinds of text it writes about 320 tokens per second on two cards and 214 on one.

## Qwen3.8-Flash-Next

A large model that keeps a part of itself in RAM. [About the model](models/qwen3.8-flash-next.md)

| | Plain text | Code | Reading 10K | Reading 90K |
|---|:---:|:---:|:---:|:---:|
| **2 cards** | 225 | 305 | 4,978 | 5,952 |
| **3 cards** | 315 | 480 | 8,254 | 8,390 |

| Conversations at once | 1 | 4 | 8 | 16 | 32 |
|---|:---:|:---:|:---:|:---:|:---:|
| **2 cards** | 203 | 475 | 578 | 576 | 427 |
| **3 cards** | 496 | 756 | 1,066 | 1,232 | 1,402 |

**How close:** distance 0.114, same top token 89.6 %, compared with the original in 16 bits.  
**Quality test:** 120 of 150 without thinking, 125 with it.

- Two sets of weights are compared under [Quality tests](#quality).

## gpt-oss-120B

Needs three cards. [About the model](models/gpt-oss-120b.md)

| | Plain text | Code | Reading 10K | Reading 90K |
|---|:---:|:---:|:---:|:---:|
| **3 cards** | 301 | 301 | 13,280 | 5,055 |

| Conversations at once | 1 | 4 | 8 |
|---|:---:|:---:|:---:|
| **3 cards** | 303 | 497 | 601 |

**How close:** distance 0.118, same top token 86.9 %, compared with the model in 32 bits.  
**Quality test:** 110 of 150 with effort `low`, 116 with `medium`.

- It takes 8 conversations at once. With `GPTOSS_SLOTS=16` it takes 16, and they write 835 tokens per second together (1.5.0).

## DeepSeek-V4.1-Flash

The largest model here; most of it lies in RAM. It answers one conversation at a time. [About the model](models/deepseek-v4.1-flash.md)

| | Plain text | Code | Reading 10K | Reading 90K |
|---|:---:|:---:|:---:|:---:|
| **2 cards** | 79 | 96 | 3,440 | 4,190 |
| **3 cards** | 96 | 123 | 4,136 | 4,886 |

| Conversations at once | 1 | 4 | 8 | 16 | 32 |
|---|:---:|:---:|:---:|:---:|:---:|
| **2 cards** | 57 | 58 | 58 | 57 | 57 |
| **3 cards** | 75 | 73 | 73 | 71 | 72 |

**How close:** distance 0.058, same top token 94.4 %, compared with the original weights.  
**Quality test:** 128 of 150 without thinking, 135 with it.

- Conversations take turns, so the total stays that of one.
- The distance is that of the experts only, on replies of the model. On WikiText-2 it is 0.150 and 91.3 %.

## GLM-5.3-Flash

A very large model; its experts lie in RAM. It answers one conversation at a time. [About the model](models/glm-5.3-flash.md)

| | Plain text | Code | Reading 10K | Reading 90K |
|---|:---:|:---:|:---:|:---:|
| **3 cards** | 110 | 92 | 2,920 | 3,572 |

| Conversations at once | 1 | 4 | 8 | 16 | 32 |
|---|:---:|:---:|:---:|:---:|:---:|
| **3 cards** | 69 | 70 | 67 | 49 | 40 |

**How close:** distance 0.59, same top token 69 to 79 %, compared with the official FP8 model.  
**Quality test:** 121 of 150 without thinking, 133 with it.

- Conversations take turns, so more of them do not write more.
- The distance is the middle of three prompts, 0.45 to 0.77.

<a id="headline-numbers"></a>
## All models side by side

Tokens per second. **Plain text** and **code**: one conversation. **8 at once**: eight conversations, all of them together. Bold: the fastest.

**One card**

| Model | Plain text | Code | 8 at once |
|---|:---:|:---:|:---:|
| [Qwen4-35B-A3B](#qwen4-35b-a3b) | **306** | **535** | **956** |
| [Inkling-2-Mini](#inkling-2-mini) | 162 | 223 | 331 |
| [Muse Glimmer 1.5](#muse-glimmer-15) | 160 | 288 | 751 |
| [Mistral 5 Nano](#mistral-5-nano) | 151 | 151 | 311 |
| [Qwen3.8-27B](#qwen38-27b) | 138 | 261 | 396 |

**Two cards**

| Model | Plain text | Code | 8 at once |
|---|:---:|:---:|:---:|
| [Qwen4-35B-A3B](#qwen4-35b-a3b) | **417** | **681** | **1,360** |
| [Mistral 5 Nano](#mistral-5-nano) | 381 | 458 | 779 |
| [Muse Glimmer 1.5](#muse-glimmer-15) | 243 | 411 | 1,229 |
| [Inkling-2-Mini](#inkling-2-mini) | 230 | 330 | 448 |
| [Qwen3.8-Flash-Next](#qwen38-flash-next) | 225 | 305 | 578 |
| [Qwen3.8-27B](#qwen38-27b) | 211 | 401 | 797 |
| [DeepSeek-V4.1-Flash](#deepseek-v41-flash) | 79 | 96 | 58 |

**Three cards**

| Model | Plain text | Code | 8 at once |
|---|:---:|:---:|:---:|
| [Mistral 5 Nano](#mistral-5-nano) | **535** | 671 | 1,251 |
| [Qwen4-35B-A3B](#qwen4-35b-a3b) | 401 | **680** | **1,516** |
| [Muse Glimmer 1.5](#muse-glimmer-15) | 339 | 590 | 1,455 |
| [Qwen3.8-Flash-Next](#qwen38-flash-next) | 315 | 480 | 1,066 |
| [gpt-oss-120B](#gpt-oss-120b) | 301 | 301 | 601 |
| [Qwen3.8-27B](#qwen38-27b) | 275 | 524 | 974 |
| [GLM-5.3-Flash](#glm-53-flash) | 110 | 92 | 67 |
| [DeepSeek-V4.1-Flash](#deepseek-v41-flash) | 96 | 123 | 73 |

<a id="quality"></a>
## Quality tests in detail

**Closeness to BF16.** Next-token KL divergence against the official BF16 model on a public reference set (21 cases,
32,359 positions: prose, code, Japanese, Chinese, SQL, agent turns and WikiText-2), scored with the set's own
`compare.py`; every position through QEngine's decode path (forwards of up to 16 tokens) on 3 cards (1.3.6 release
build, identical to 1.3.5 to every digit; the 1.3.4 row: a development build before 1.3.5). The last column scores the last 512 positions of the long cases after the context before them went through
the server's batched prefill (my own harness, not part of the command below). Lower is closer to BF16. The 1.5.0 build gives the same numbers as 1.3.6 to every digit. The set: [jyohukuchan/qwen38-flash-next-bf16-logits](https://huggingface.co/datasets/jyohukuchan/qwen38-flash-next-bf16-logits).

| Flash-Next weights | mean KL | top-1 agreement | WikiText-2 KL | KL, context by batched prefill (last 512 positions) |
|---|---:|---:|---:|---:|
| default | 0.114 | 89.6 % | 0.125 | 0.126 |
| 1.3.4 (`--revision v1.3.4`) | 0.267 | 83.3 % | 0.329 | 0.358 |

To measure it yourself (3 cards; ~32 GB download, ~65 GB of scratch space):

```bash
hf download jyohukuchan/qwen38-flash-next-bf16-logits --repo-type dataset \
  --revision 5294aa9ab94b0956742fc4c6528c21c1c3c08e42 --local-dir data/kl-ref \
  --include "reference/*" "corpus/*" compare.py vocab.json manifest.json
python3 tools/flash_kl_ref.py --model models/Qwen3.8-Flash-Next-QE-INT4 --ref data/kl-ref --work /path/to/scratch
```

The same from the Docker image (no source build; the downloaded set at `/ref`, the scratch space at `/work`):

```bash
docker run --rm --gpus all -e QE_GPUS=0,1,2 -e QE_MODEL=/app/models/Qwen3.8-Flash-Next-QE-INT4 \
  -v /path/to/models:/app/models:ro -v $PWD/data/kl-ref:/ref:ro -v /path/to/scratch:/work \
  ghcr.io/bpx03/qengine:latest kl --ref /ref --work /work
```

`--cases en_prose_129,python_code_513` scores only those cases (a quick check, not the numbers above); the result
is printed and written to `/work/summary.json`.

To compare two settings (say two n-gram tables), run each into its own `--work` directory and pass them to
`tools/flash_kl_compare.py BASE OTHER...`: the per-case KL differences against the first, with a bootstrap 95 % interval.

club-3090 8-pack (benchlocal, 150 scenarios, 4,096-token answer budget per scenario), QEngine 1.5.0,
one full run per model on 3 cards (Inkling-2-Mini on 2 cards, below), each on a fresh server with its defaults (the two Qwen models with vision on
and the club's launch settings, reasoning effort low). Scenarios passed, thinking off / on (gpt-oss-120B always
reasons: reasoning effort low / medium):

| pack | N | Qwen3.8-27B | Qwen3.8-Flash-Next | DeepSeek-V4.1-Flash (1017 checkpoint) | DeepSeek-V4.1-Flash (1214 checkpoint, 2.5.0) | GLM-5.3-Flash | gpt-oss-120B | Inkling-2-Mini | Mistral 5 Nano (2.6.0) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| toolcall | 15 | 12 / 13 | 13 / 14 | 12 / 13 | 13 / 13 | 13 / 13 | 11 / 13 | 13 / 14 | 13 / 13 |
| instructfollow | 15 | 11 / 15 | 13 / 14 | 12 / 15 | 13 / 15 | 9 / 15 | 14 / 14 | 15 / 15 | 15 / 15 |
| structoutput | 15 | 12 / 12 | 14 / 14 | 12 / 14 | 14 / 14 | 12 / 14 | 13 / 14 | 15 / 14 | 13 / 13 |
| dataextract | 15 | 10 / 13 | 10 / 12 | 12 / 13 | 12 / 14 | 13 / 14 | 11 / 9 | 13 / 14 | 12 / 14 |
| reasonmath | 15 | 13 / 15 | 13 / 14 | 12 / 14 | 13 / 14 | 14 / 15 | 12 / 13 | 13 / 15 | 14 / 15 |
| bugfind | 15 | 14 / 15 | 15 / 14 | 15 / 15 | 14 / 15 | 15 / 15 | 11 / 12 | 15 / 15 | 14 / 15 |
| hermesagent | 20 | 15 / 14 | 12 / 12 | 15 / 14 | 16 / 14 | 15 / 15 | 12 / 13 | 15 / 13 | 15 / 16 |
| cli | 40 | 27 / 31 | 30 / 31 | 32 / 35 | 33 / 36 | 30 / 32 | 26 / 28 | 23 / 24 | 32 / 34 |
| **total** | 150 | **114 / 128** | **120 / 125** | **122 / 133** | **128 / 135** | **121 / 133** | **110 / 116** | **122 / 124** | **128 / 135** |

DeepSeek-V4.1-Flash, 1214 checkpoint: the 2.5.0 release build, the downloadable UD-IQ2_XXS set, 3 cards, server defaults. It is another checkpoint and another quantization than the 1017 column, so the two do not compare builds.

Mistral 5 Nano: the 2.6.0 release build, 3 cards, server defaults (fast mode), one sampled run, reasoning effort low / high
(the model always reasons). In the original mode (`--weights original`): 128 / 132 of 150. With 2.7.0, effort high: 134 of 150 (toolcall 12, instructfollow 15, structoutput 13, dataextract 14, reasonmath 15 and bugfind 15 of 15 each, hermesagent 16 of 20, cli 34 of 40).

Muse Glimmer 1.5 with 2.7.0, one sampled run, effort `xhigh` (the model always reasons), 3 cards: 133 of 150 (toolcall 14, instructfollow 15, structoutput 14, dataextract 14, reasonmath 15 and bugfind 15 of 15 each, hermesagent 15 of 20, cli 31 of 40).

Inkling-2-Mini: a development build of 1.6, 2 cards (GPUs 0 and 2), server defaults; with thinking
off it runs at reasoning effort `none` and still writes a short thought, so the club tools mark that leg as not
thinking-free. No engine errors and no graph fallbacks in any of the runs. Earlier releases published the mean of three runs; from
1.5 on it is a single run, because running it for all models takes a long time.

The earlier result, Flash-Next on QEngine 1.3.6, three full runs, each on a fresh server.
Scenarios passed: run 1 / 2 / 3, mean pass@1, mean pass@3 (up to 3 attempts per scenario):

| pack | N | thinking off: runs | mean | pass@3 | thinking on: runs | mean | pass@3 |
|---|---:|---|---:|---:|---|---:|---:|
| toolcall | 15 | 13 / 13 / 13 | 13.0 | 13.0 | 14 / 14 / 13 | 13.7 | 14.0 |
| instructfollow | 15 | 15 / 13 / 13 | 13.7 | 13.7 | 14 / 15 / 15 | 14.7 | 15.0 |
| structoutput | 15 | 13 / 14 / 14 | 13.7 | 14.0 | 13 / 13 / 13 | 13.0 | 13.7 |
| dataextract | 15 | 11 / 9 / 11 | 10.3 | 11.0 | 11 / 13 / 12 | 12.0 | 13.3 |
| reasonmath | 15 | 13 / 15 / 15 | 14.3 | 14.3 | 15 / 15 / 14 | 14.7 | 14.7 |
| bugfind | 15 | 15 / 14 / 15 | 14.7 | 15.0 | 15 / 15 / 14 | 14.7 | 15.0 |
| hermesagent | 20 | 14 / 14 / 14 | 14.0 | 16.7 | 14 / 15 / 14 | 14.3 | 17.0 |
| cli | 40 | 31 / 29 / 30 | 30.0 | 35.0 | 29 / 30 / 29 | 29.3 | 32.3 |
| **total** | 150 | 125 / 121 / 125 | **123.7** | 132.7 | 125 / 130 / 124 | **126.3** | 135.0 |

No engine errors, no empty replies and no graph fallbacks in the three runs. On 1.3.5 the same suite gave
120.7 / 126.7 (thinking off / on).

AutomationBench sales (Zapier, 100 tasks, a 1.3.4 pre-release build with default settings, Flash-Next on 3 cards,
16 at once): 47 % of tasks passed, mean partial credit 0.78; the 5 zero-score tasks were wrong
decisions of the model, none came from the server. The image encoder was checked against Hugging Face transformers
and the INT8 n-gram table against the BF16 one (next-token KL); see
[Settings of single engines](engine-settings.md#measurements).

## Measure your own setup

```bash
python3 -m pip install -r requirements-dev.txt
python3 bench/serving_suite.py --engine-name qengine --base-url http://127.0.0.1:8080 \
    --model qwen3.8-flash-next-qengine --tokenizer models/Qwen3.8-Flash-Next-QE-INT4 --quick
```

`--quick` runs short requests at 1 at once plus two live-traffic scenarios. For the 27B use
`--model qwen3.8-27b-qengine` (no `--tokenizer`). The ShareGPT scenario needs
`ShareGPT_V3_unfiltered_cleaned_split.json` from
[anon8231489123/ShareGPT_Vicuna_unfiltered](https://huggingface.co/datasets/anon8231489123/ShareGPT_Vicuna_unfiltered)
in `bench/data/`.

<a id="mistral-5-nano-260"></a>
## Mistral 5 Nano, 2.6.0

**2.6.0,** both modes. Release build of 2.6.0, RTX 3090 cards with GPU P2P, stock clocks, one run per point (club-3090 decode:
mean of 5 runs). Server points go through the HTTP API with greedy decoding; for several conversations the numbers are the
tokens of all of them together while every reply runs. Engine points use the engine's own tool, no server. The club-3090
points use its `bench.sh` with thinking off (this model then reasons at effort `low`). 2 cards: cards 0 and 2 with the
build for two cards that 2.6.0 had. The numbers of one card are under [One card](models/mistral-5-nano.md#one-card). The totals above 1,000 tok/s are for many short conversations at once.
The method is that of the table for 2.7.0 on the [model page](models/mistral-5-nano.md#benchmarks); the texts are not all the same.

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
