# What fits on which cards

<!-- made by tools/setup/add_result.py --table; do not edit by hand -->

Back to the [README](../README.md).

Real starts: which settings, how much memory they took, and how much text fitted. For your own computer `./start.sh` tells it before you start.

**Models:** [Qwen4-35B-A3B](#qwen4-35b-a3b) · [Muse Glimmer 1.5](#muse-glimmer-15) · [Mistral 5 Nano](#mistral-5-nano) · [Qwen3.8-27B](#qwen38-27b) · [Qwen3.8-Flash-Next](#qwen38-flash-next) · [gpt-oss-120B](#gpt-oss-120b) · [Inkling-2-Mini](#inkling-2-mini) · [GLM-5.3-Flash](#glm-53-flash) · [DeepSeek-V4.1-Flash](#deepseek-v41-flash)

## How to read the tables

- **My computer:** up to three RTX 3090 cards with 24 GB and 251 GB of RAM. Every row is one start, measured after the first answer.
- **RAM:** what the model itself takes. Conversations that wait come on top, in RAM that is free ([how much each takes](kv-cache.md)); you can limit them with `--idle-ram`.
- **Each card:** what the server takes of it. Most models fill the cards on purpose, because free memory becomes room for conversations.
- **One conversation, all together:** the longest conversation, and the room for all that run, in tokens. 1K is about 1,000 tokens, or 750 words.

Is your computer another one? Start a model and run `./start.sh --share` in a second terminal. It shows a text without anything private and the address of the form. So far nobody has sent one.

## Qwen4-35B-A3B

| Cards | Settings | RAM | What lies in RAM | Each card | One conversation | All together |
|---|---|:---:|---|:---:|:---:|:---:|
| 1 | `--kv-bits 4`, `--max-ctx 1M`, `--drafts off`, `--vision 1`, `--max-seqs 4` | 31 GB | part of the model (about 25 GB) | 25 GB | 802K | 802K |
| 2 | `--max-ctx 131K`, `--max-seqs 4` | 27 GB | part of the model (about 21 GB) | 24 / 24 GB | 131K | 834K |
| 3 | **as the setup recommends** | 34 GB | part of the model (about 25 GB) | 24 / 22 / 24 GB | 262K | 1.06M |

Smaller cards, imitated: a card of 24 GB was told to use less. The RAM was not measured in these starts.

| Cards | Settings | One conversation | All together |
|---|---|:---:|:---:|
| 1 x 16 GB | usual settings | 262K | 262K |
| 1 x 12 GB | usual settings | 262K | 262K |
| 1 x 8 GB | usual settings | 57K | 57K |
| 1 x 8 GB | `--kv-bits 4` | 106K | 106K |
| 1 x 8 GB | `--kv-bits 4`, `--kv-place ram` | 90K | 417K |
| 2 x 16 GB | int6 version | 262K | 262K |
| 2 x 12 GB | int6 version | 262K | 262K |
| 2 x 8 GB | int6 version | 262K | 262K |

## Muse Glimmer 1.5

| Cards | Settings | RAM | Each card | One conversation | All together |
|---|---|:---:|:---:|:---:|:---:|
| 1 | `--kv-bits 16`, `--max-ctx 1M`, `--drafts off`, `--vision 1`, `--max-seqs 4` | 5 GB | 25 GB | 1M | 2.18M |
| 2 | `--max-ctx 131K`, `--max-seqs 4` | 5 GB | 25 / 25 GB | 131K | 4.07M |
| 3 | **as the setup recommends** | 5 GB | 25 / 16 / 25 GB | 262K | 4.19M |

The model and its running conversations lie on the cards; the RAM is what the server itself needs.

## Mistral 5 Nano

| Cards | Settings | RAM | What lies in RAM | Each card | One conversation | All together |
|---|---|:---:|---|:---:|:---:|:---:|
| 1 | **as the setup recommends** | 58 GB | part of the model (about 51 GB), running conversations (about 4 GB) | 25 GB | 262K | 752K |
| 1 | `--kv-bits 4`, `--max-ctx 1M`, `--drafts off`, `--weights original`, `--vision 1`, `--kv-place ram`, `--kv-pool 2M`, `--max-seqs 4` | 61 GB | part of the model (about 50 GB), running conversations (about 4 GB) | 24 GB | 984K | 1.94M |
| 2 | `--max-ctx 131K`, `--max-seqs 4` | 30 GB | part of the model (about 13 GB), running conversations (about 9 GB) | 25 / 25 GB | 131K | 2.26M |
| 3 | **as the setup recommends** | 6 GB | nothing of it | 22 / 22 / 22 GB | 262K | 626K |

## Qwen3.8-27B

| Cards | Settings | RAM | Each card | One conversation | All together |
|---|---|:---:|:---:|:---:|:---:|
| 1 | **as the setup recommends** | 12 GB | 24 GB | 166K | 166K |
| 1 | `--kv-bits 4`, `--max-ctx 1M`, `--drafts off`, `--vision 1`, `--max-seqs 4` | 12 GB | 24 GB | 252K | 253K |
| 2 | `--max-ctx 131K`, `--max-seqs 4` | 13 GB | 24 / 24 GB | 131K | 818K |
| 3 | **as the setup recommends** | 14 GB | 24 / 23 / 24 GB | 262K | 1.31M |

The model and its running conversations lie on the cards; the RAM is what the server itself needs.

## Qwen3.8-Flash-Next

| Cards | Settings | RAM | What lies in RAM | Each card | One conversation | All together |
|---|---|:---:|---|:---:|:---:|:---:|
| 2 | `--max-ctx 131K`, `--max-seqs 4` | 82 GB | part of the model (about 79 GB) | 25 / 25 GB | 131K | 131K |
| 2 | `--kv-bits 4`, `--max-ctx 1M`, `--drafts off`, `--links host`, `--vision 1`, `--kv-place ram`, `--kv-pool 2M`, `--max-seqs 4` | 110 GB | part of the model (about 90 GB), running conversations (about 16 GB) | 25 / 25 GB | 1M | 2M |
| 3 | **as the setup recommends** | 64 GB | part of the model (about 63 GB) | 25 / 22 / 25 GB | 262K | 262K |

## gpt-oss-120B

| Cards | Settings | RAM | Each card | One conversation | All together |
|---|---|:---:|:---:|:---:|:---:|
| 3 | **as the setup recommends** | 2 GB | 24 / 24 / 24 GB | 119K | 136K |
| 3 | `--kv-bits 12`, `--drafts off`, `--links host`, `--max-seqs 4` | 2 GB | 24 / 24 / 24 GB | 131K | 213K |

The model and its running conversations lie on the cards; the RAM is what the server itself needs.

## Inkling-2-Mini

| Cards | Settings | RAM | Each card | One conversation | All together |
|---|---|:---:|:---:|:---:|:---:|
| 1 | `--kv-bits 16`, `--drafts off`, `--weights original`, `--max-seqs 4` | 1 GB | 25 GB | 163K | 163K |
| 2 | **as the setup recommends** | 2 GB | 25 / 25 GB | 1M | 1.09M |
| 2 | `--max-ctx 131K`, `--max-seqs 4` | 2 GB | 25 / 25 GB | 131K | 979K |

The model and its running conversations lie on the cards; the RAM is what the server itself needs.

## GLM-5.3-Flash

| Cards | Settings | RAM | What lies in RAM | Each card | One conversation | All together |
|---|---|:---:|---|:---:|:---:|:---:|
| 3 | **as the setup recommends** | 163 GB | part of the model (about 158 GB) | 24 / 22 / 24 GB | 262K | shared with the model |
| 3 | `--kv-bits 8`, `--drafts off`, `--links host`, `--max-seqs 4` | 163 GB | part of the model (about 158 GB) | 24 / 22 / 24 GB | 262K | shared with the model |

## DeepSeek-V4.1-Flash

| Cards | Settings | RAM | What lies in RAM | Each card | One conversation | All together |
|---|---|:---:|---|:---:|:---:|:---:|
| 2 | `--max-ctx 131K`, `--max-seqs 4` | 159 GB | part of the model (about 157 GB) | 24 / 25 GB | 131K | shared with the model |
| 2 | `--kv-bits 4`, `--max-ctx 1M`, `--drafts off`, `--links host`, `--vision 1`, `--max-seqs 4` | 161 GB | part of the model (about 157 GB) | 25 / 25 GB | 1M | shared with the model |
| 3 | **as the setup recommends** | 159 GB | part of the model (about 157 GB) | 25 / 23 / 25 GB | 262K | shared with the model |

