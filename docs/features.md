# What each model can do

Back to the [README](../README.md).

**First:** [Every model has](#every-model-has) · [Compare the models](#compare-the-models)

**Then what is special about each model:**

- [Qwen4-35B-A3B](#qwen4-35b-a3b)
- [Muse Glimmer 1.5](#muse-glimmer-15)
- [Mistral 5 Nano](#mistral-5-nano)
- [Qwen3.8-27B](#qwen38-27b)
- [Inkling-2-Mini](#inkling-2-mini)
- [Qwen3.8-Flash-Next](#qwen38-flash-next)
- [gpt-oss-120B](#gpt-oss-120b)
- [DeepSeek-V4.1-Flash](#deepseek-v41-flash)
- [GLM-5.3-Flash](#glm-53-flash)

## Every model has

- a chat API like that of OpenAI and of Anthropic, with streaming ([API](api.md))
- a memory for conversations: what was read once is not read again, and a system prompt that many conversations share is kept once
- idle conversations in RAM, so that the cards are free for those that run ([more](kv-cache.md))
- drafts for faster writing, which you can switch off (`--drafts off`)
- a choice of bits for the K/V cache (`--kv-bits`, [what each costs](kv-speeds.md))
- its own speed in every answer ([`timings`](api.md#per-request-timings))
- a [Docker image](docker.md)

## Compare the models

✅ yes · 🟡 partly, or only when you switch it on: see the notes of the model · ❌ no

### Chat

| | [Qwen4](#qwen4-35b-a3b) | [Glimmer](#muse-glimmer-15) | [Mistral](#mistral-5-nano) | [27B](#qwen38-27b) | [Inkling](#inkling-2-mini) | [Flash-Next](#qwen38-flash-next) | [gpt-oss](#gpt-oss-120b) | [DeepSeek](#deepseek-v41-flash) | [GLM](#glm-53-flash) |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| Tool calls | ✅ | ✅ | ✅ | ✅ | 🟡 | ✅ | ✅ | ✅ | ✅ |
| Answers in a fixed form, such as JSON (`response_format`) | ✅ | ✅ | ✅ | ✅ | ❌ | ✅ | ✅ | ✅ | ✅ |
| Thinking can be switched off | ✅ | 🟡 | 🟡 | ✅ | 🟡 | ✅ | 🟡 | ✅ | ✅ |
| Limit for the thinking (`thinking_budget`) | 🟡 | ✅ | ✅ | ✅ | ❌ | ✅ | ✅ | ✅ | ✅ |
| Reads images | ✅ | ✅ | ✅ | ✅ | ❌ | ✅ | ❌ | ✅ | ❌ |
| Watches videos | ❌ | ✅ | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ |

### Conversations

| | [Qwen4](#qwen4-35b-a3b) | [Glimmer](#muse-glimmer-15) | [Mistral](#mistral-5-nano) | [27B](#qwen38-27b) | [Inkling](#inkling-2-mini) | [Flash-Next](#qwen38-flash-next) | [gpt-oss](#gpt-oss-120b) | [DeepSeek](#deepseek-v41-flash) | [GLM](#glm-53-flash) |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| Longest conversation | 1M | 1M | 1M | 1M | 1M | 1M | 131K | 1M | 262K |
| Longest one if you set nothing | 262K | 262K | 262K | 262K | 1M | 262K | 131K | 262K | 262K |
| Conversations that write at the same time, at most | 32 | 32 | 32 | 32 | 8 | 32 | 8 | 1 | 1 |
| Formats of the K/V cache, in bits (`--kv-bits`) | 8, 4 | 8, 4, 16 | 8, 4, 16 | 8, 4, 16 | 8, 4, 16 | 8, 4 | 16, 12, 8 | 16, 4 | 16, 8, 4 |
| Running conversations in RAM (`--kv-place ram`) | 🟡 | ❌ | ✅ | ❌ | ❌ | ✅ | ❌ | ❌ | ❌ |
| Idle conversations on disk (`--disk-cache`) | ✅ | ❌ | ❌ | ✅ | ❌ | ✅ | ❌ | ❌ | ❌ |

### Speed

| | [Qwen4](#qwen4-35b-a3b) | [Glimmer](#muse-glimmer-15) | [Mistral](#mistral-5-nano) | [27B](#qwen38-27b) | [Inkling](#inkling-2-mini) | [Flash-Next](#qwen38-flash-next) | [gpt-oss](#gpt-oss-120b) | [DeepSeek](#deepseek-v41-flash) | [GLM](#glm-53-flash) |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| Drafts, the guesses that speed up writing | DFlash2 | DFlash2 | MTP | DFlash2 | DSpark | MTP | lookup | DSpark | MTP |
| Weights as published instead of the fast form (`--weights original`) | 🟡 | ❌ | ✅ | ❌ | ✅ | ❌ | ❌ | ❌ | ❌ |
| Reads very long prompts without looking at everything | ✅ | ❌ | ✅ | 🟡 | ❌ | ✅ | ❌ | ✅ | ✅ |

### Your computer

| | [Qwen4](#qwen4-35b-a3b) | [Glimmer](#muse-glimmer-15) | [Mistral](#mistral-5-nano) | [27B](#qwen38-27b) | [Inkling](#inkling-2-mini) | [Flash-Next](#qwen38-flash-next) | [gpt-oss](#gpt-oss-120b) | [DeepSeek](#deepseek-v41-flash) | [GLM](#glm-53-flash) |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| Number of cards | 1–3 | 1–3 | 1–4 | 1–3 | 1–2 | 2–4 | 3 | 2–4 | 3 |
| RTX 4000 series | ✅ | ✅ | ✅ | ✅ | ❌ | ✅ | 🟡 | ✅ | ✅ |
| RTX 5000 series | ✅ | ✅ | ✅ | ✅ | ❌ | ✅ | ❌ | 🟡 | ✅ |
| One card with 8 to 16 GB | ✅ | 🟡 | 🟡 | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ |
| Several cards without P2P | ✅ | ✅ | ✅ | ✅ | ❌ | ✅ | ✅ | ✅ | ✅ |
| Windows | ✅ | 🟡 | ✅ | ✅ | ❌ | ✅ | ❌ | ❌ | ❌ |
| Your own version of the model ([how](convert.md)) | ✅ | ❌ | ❌ | 🟡 | ❌ | 🟡 | ❌ | ❌ | ❌ |

### For developers

| | [Qwen4](#qwen4-35b-a3b) | [Glimmer](#muse-glimmer-15) | [Mistral](#mistral-5-nano) | [27B](#qwen38-27b) | [Inkling](#inkling-2-mini) | [Flash-Next](#qwen38-flash-next) | [gpt-oss](#gpt-oss-120b) | [DeepSeek](#deepseek-v41-flash) | [GLM](#glm-53-flash) |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `logprobs` | ✅ | ✅ | ✅ | ✅ | 🟡 | ✅ | ❌ | ❌ | ✅ |
| Presence and frequency penalty | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ❌ | ❌ |
| `logit_bias` | ✅ | ✅ | ✅ | 🟡 | ❌ | ✅ | ❌ | ❌ | ❌ |
| Steering vectors (`--steer`) | 🟡 | ✅ | ✅ | ✅ | ✅ | ✅ | ❌ | ✅ | ✅ |
| Closes a thinking that goes in circles | ✅ | 🟡 | 🟡 | 🟡 | ❌ | 🟡 | 🟡 | 🟡 | 🟡 |
| Replies beyond the seats wait half written (`--park`) | ❌ | 🟡 | 🟡 | ✅ | 🟡 | ✅ | ❌ | ❌ | ❌ |

<sub>A thinking that goes in circles: 🟡 is off until you set `QE_THINK_LOOP_GUARD=1` ([more](api.md#serving-behaviour)).</sub>

## Qwen4-35B-A3B

[About the model](models/qwen4-35b-a3b.md) · [Speeds](benchmarks.md#qwen4-35b-a3b)

- **Thinking limit:** about right, not exact. With a limit of 64 it used 90 tokens.
- **Weights:** you choose among four versions when you download it ([compared](benchmarks.md#qwen4-35b-a3b)).
- **Small cards:** one card with 8 to 16 GB works by itself, but more slowly. When the RAM is short too, a part of the model stays on the SSD ([more](models/qwen4-35b-a3b.md)).
- **Running conversations in RAM:** only tried on one 8 GB card.
- **Three cards:** a two-card engine and a one-card engine side by side. `--split tp` makes one engine of all three.
- **Drafts:** DFlash2, MTP and lookup. DFlash2 is downloaded at the first start if it is missing.
- **Steering vectors:** possible, but there is none for it and I have not tested it.
- **Your own version:** fine-tunes and LoRA adapters too.

## Muse Glimmer 1.5

[About the model](models/muse-glimmer-1.5.md) · [Speeds](benchmarks.md#muse-glimmer-15)

- **Thinking:** it always thinks; `low` is the least.
- **Images and videos:** on from the start. A video can have up to 600 frames, without sound.
- **K/V cache:** the choice of bits is for the 39 layers that see the last 2,048 tokens. The 13 others always have the 4 bits that they were trained with.
- **One card with 16 GB:** without drafts, so more slowly. A user runs it on an RTX 5080.
- **Windows:** experimental ([what I tried](windows.md#muse-glimmer-15)).
- **RTX 4000 and 5000:** run by users; I test on RTX 3090.
- **`--park`:** not needed. A reply that finds no room waits in RAM and goes on by itself.

## Mistral 5 Nano

[About the model](models/mistral-5-nano.md) · [Speeds](benchmarks.md#mistral-5-nano)

- **Thinking:** it always thinks; `low` is the least.
- **Running conversations in RAM:** the default on one and two cards, a choice on three.
- **One million tokens:** all of it with `--kv-place ram`. On three cards that are free they fit there, too. If one of them also draws your desktop, about 500,000 to 900,000 fit, by what the desktop takes; the setup then offers the RAM.
- **One card:** a part of the model lies in RAM. 12 and 16 GB are only calculated, nobody has tried them. On Windows one card works [only by hand](models/mistral-5-nano.md#one-card-on-windows).
- **Four cards:** experimental.
- **Penalties:** they make writing slower.
- **Steering vectors:** there is one to download.
- **`--park`:** not needed. A reply that finds no room waits in RAM and goes on by itself.
- **Drafts:** MTP and lookup.

## Qwen3.8-27B

[About the model](models/qwen3.8-27b.md) · [Speeds](benchmarks.md#qwen38-27b)

- **One card:** experimental, with a context of about 165,000 tokens and at most six conversations at once.
- **Very long prompts:** `--sparse-prompts 1` reads them much faster from 512,000 tokens on.
- **`logit_bias`:** can only forbid tokens (-100).
- **Drafts:** DFlash2, MTP and lookup.
- **Weights:** there is an [INT8 version](models/qwen3.8-27b.md#int8-weights-27b-opt-in-experimental) that is nearer to the original.
- **Your own version:** 4-bit checkpoints (W4A16).

## Inkling-2-Mini

[About the model](models/inkling-2-mini.md) · [Speeds](benchmarks.md#inkling-2-mini)

- **Tool calls:** they work, but you cannot force one (`tool_choice` knows only `none`).
- **JSON:** a request with `response_format` is refused with an error.
- **Thinking:** switched off, a short thought remains. A limit is ignored.
- **Longest conversation:** as far as the memory goes. In 8 bits about 1 million tokens on two cards and 229,000 on one; in 4 bits 393,000 on one.
- **Cards:** one is the default. Two need P2P.
- **`logprobs`:** the reply is then written without drafts.
- **`--park`:** off until you set `--park 1`.
- **Weights:** the attention weights in 8 bits or as published.

## Qwen3.8-Flash-Next

[About the model](models/qwen3.8-flash-next.md) · [Speeds](benchmarks.md#qwen38-flash-next)

- **More than 262,000 tokens:** needs `--kv-place ram`.
- **Four cards or more:** possible ([how](hardware.md)).
- **Idle conversations on disk:** experimental.
- **Drafts:** MTP and lookup.
- **Steering vectors:** one is included.
- **Less RAM:** a smaller [n-gram table](engine-settings.md#low-bit-n-gram-table).
- **Your own version:** AutoRound checkpoints.

## gpt-oss-120B

[About the model](models/gpt-oss-120b.md) · [Speeds](benchmarks.md#gpt-oss-120b)

- **Thinking:** it always thinks; `low` is the least.
- **Conversations at once:** 8, and room for each is set aside at the start. 16 with `GPTOSS_SLOTS=16`.
- **RTX 4000:** should work, but nobody has tried it.
- **K/V cache:** 12 bits means the keys only.

## DeepSeek-V4.1-Flash

[About the model](models/deepseek-v4.1-flash.md) · [Speeds](benchmarks.md#deepseek-v41-flash)

- **Conversations at once:** several can be open, and they answer in turns.
- **Images:** one more download, from DeepSeek ([how](models/deepseek-v4.1-flash.md#images)).
- **Cards:** three is the default; [two](models/deepseek-v4.1-flash.md#two-cards) and [four](models/deepseek-v4.1-flash.md#four-cards) on request.
- **RTX 5000:** the driver translates the engine for these cards. A user runs it on RTX 5080.
- **K/V cache:** 4 bits hold the same values as 16, only packed.
- **Penalties and `logit_bias`:** ignored. `logprobs` is refused with an error.

## GLM-5.3-Flash

[About the model](models/glm-5.3-flash.md) · [Speeds](benchmarks.md#glm-53-flash)

- **Conversations at once:** up to 8 can be open, and they answer in turns.
- **Two or four cards:** the engine starts, but I do not test it.
- **Penalties and `logit_bias`:** ignored.

## If you set something that a model does not have

The server says so and goes on. For an option there is one line at the start that begins with `[settings]`, for example `--kv-place ram has no effect on gpt-oss-120B`. For a part of a request there is one line with `[api]`; it is ignored, or answered with an error (HTTP 400) where the notes say so.

`n > 1` and `parallel_tool_calls: false` are ignored on every model. What each option does: [Common options](advanced.md#what-an-option-means-on-each-model).
