# The K/V cache: format and place

Back to the [README](../README.md).

The K/V cache is what the server keeps of a conversation so that it does not read it again for every new word. It grows with
every token, so it decides how long a conversation can get and how many fit at once. Three things about it can be changed:

| Option | What it does | Models |
|---|---|---|
| `--kv-bits` | how exactly it is stored; fewer bits, more room | every model, since 2.7.3 ([below](#format)) |
| `--kv-place ram` | keep it in RAM instead of on the cards | three ([below](#place)) |
| `--kv-pool` | room for all conversations together, for example `3M` or `20GB` | all but GLM-5.3-Flash and DeepSeek-V4.1-Flash; on Qwen4-35B-A3B, Qwen3.8-Flash-Next and Mistral 5 Nano only with conversations in RAM |

`./start.sh` asks about all three where your model has the choice ([Setup, question by question](start.md#how-exactly-should-conversations-be-stored)), and what each one takes of card memory and RAM is in
[What each option costs](advanced.md#what-each-option-costs).

The defaults are right for most people. Change them when a conversation should get longer than it can now, or when more long
conversations should stay ready at the same time.

<a id="format"></a>
## Format: `--kv-bits`

`--kv-bits 4` stores the conversations in 4 bits, on every model that has them. A number that a model does not have changes nothing: the log says so in one line, and the
model starts with its default.

| Model | Default, and why | Take another one when |
|---|---|---|
| Qwen4-35B-A3B | 8 bits: very near to the original, half the size of 16 | you need more room: 4 bits, next to no loss |
| Qwen3.8-27B | 8 bits: very near to 16 bits, half the size | you need more room: 4 bits. You compare: 16 bits are exact, with a third of the room on three cards and half on two |
| Qwen3.8-Flash-Next | 8 bits: very near to the original, half the size of 16 | a very long conversation does not fit: 4 bits. They can find less in very long texts |
| Mistral 5 Nano | 8 bits (FP8): Mistral publishes the model with exactly this format, so nothing is lost | you need more room, or have little RAM: 4 bits. 16 bits bring nothing |
| Muse Glimmer 1.5 | 8 bits ([in 39 of 52 layers](#muse-glimmer-15)): as near to the original as Meta's own scheme | you have many short conversations on a small card: 4 bits. 16 bits bring nothing |
| Inkling-2-Mini | 8 bits (16 until 2.7.2): no loss that I can measure, and nearly twice the room of 16 | you need even longer conversations: 4 bits. You want the exact values: 16 bits |
| GLM-5.3-Flash | 16 bits: nearest to the original, and only very long conversations take much of the cards | a long conversation does not fit: 8 bits first, 4 bits only if nothing else helps |
| gpt-oss-120B | 16 bits: exact, and its conversations end at 131,072 tokens anyway | you have long texts: 12 bits. 8 bits lose something on short texts |
| DeepSeek-V4.1-Flash | 16 bits: the older of two forms with the same values. The newer one is not tested enough to be the default | you want long conversations or have small cards: 4 bits, the same values and as fast in my runs |

How exact and how fast each format is, and how much text fits: [K/V formats in numbers](kv-speeds.md).

<a id="how-to-read-the-distance"></a>
### How to read the distance

The model gives every possible next token a probability. The distance (KL divergence, KLD) says how much these probabilities change on average; 0 means that nothing changed.

It hardly ever gets to 0. When the work is divided differently, a card adds the numbers in another order, and the rounding changes. So even two exact computations lie a little apart. **Compare the distance with that number. If both are about
the same, I cannot measure any loss.** Twice as large is a small but real loss.

Compare only the formats of one model, never two models: the texts differ, and so does what they are compared with. Muse Glimmer and Qwen4 are compared with the original model without any rounding, so their distance also holds the loss of the 4-bit
weights. Mistral is compared with its published form, gpt-oss with the model computed in 32 bits, and the others with another format of the same model.

### Inkling-2-Mini

One RTX 3090 with nothing else on it, or two with P2P. The room is measured with drafts on, the speeds with drafts off. Measured with 2.7.3.

| | 16 bits | 8 bits | 4 bits |
|---|---:|---:|---:|
| bytes per token, one card / each of two | 34,880 / 18,496 | 18,752 / 10,432 | 11,328 / 6,720 |
| room for all conversations, one card (tokens) | 122,880 | 229,376 | 393,216 |
| room for all conversations, two cards (tokens) | 565,248 | 1,002,496 | 1,557,504 |
| writing, 4,096 tokens in the conversation (tok/s) | 134.9 | 136.5 | 137.5 |
| writing, 100,000 tokens in the conversation (tok/s) | 87.9 | 105.8 | 116.1 |
| reading a prompt of 32,768 tokens (tok/s) | 7,280 | 7,214 | 7,270 |
| a sentence hidden in 30K to 99K tokens, one card | found 6 of 6 | found 6 of 6 | found 6 of 6 |

Fewer bits also make long conversations faster here, because the card has less to read for each word.

### GLM-5.3-Flash

| | 16 bits | 8 bits | 4 bits |
|---|---:|---:|---:|
| distance to 16 bits | - | 0.24 to 0.35 | 0.32 to 0.49 |
| what the attention reads is off by | 0.2 % | 1.6 % | 8.9 % |
| card memory of a conversation of 262K tokens, on each card | 3.6 GB | 1.7 GB | 1.0 GB |
| a sentence hidden in 32K and in 240K tokens | found 6 of 6 | found 6 of 6 | found 6 of 6 |

The distance depends on the texts, so it is a range. 16 bits themselves are 0.15 from numbers that were not rounded at all. So 8 bits cost a little, and **4 bits are clearly less exact.** Take them only when a long conversation has to fit and
nothing else helps.

What a smaller format frees goes to the model's experts. Without drafts, 8 and 4 bits write about 4 % faster in a conversation of 100,000 tokens and read about 10 % faster. With drafts, the default, they read 3 to 8 % faster; how the writing changes
depends on the text.

### Muse Glimmer 1.5

The 13 layers that see the whole text always have the 4 bits they were trained with. `--kv-bits` changes only the 39 layers that see the last 2,048 tokens. So a token takes the same room in every format. What changes is what a running conversation
needs beside its text: 85 MB with 8 bits, 170 MB with 16, 52 MB with 4 (calculated). 4 bits help with many short conversations and hardly with one long one.

One RTX 3090, and three with P2P. Measured with 2.7.3.

| | 16 bits | 8 bits | 4 bits |
|---|---:|---:|---:|
| one step of writing, 4,096 tokens in the conversation, one card / three (ms) | 23.1 / 11.1 | 21.9 / 9.8 | 22.3 / 10.0 |
| the same with 32,768 tokens (ms) | 24.7 / 11.4 | 22.6 / 10.0 | 22.8 / 10.3 |
| the same with 200,000 tokens (ms) | 29.8 / 14.6 | 24.2 / 11.0 | 24.6 / 11.4 |
| reading near token 30,000, one card / three (tok/s) | 2,785 / 7,154 | 3,422 / 9,245 | 3,424 / 9,148 |
| reading near token 200,000 (tok/s) | 1,165 / 3,200 | 2,030 / 5,660 | 2,030 / 5,660 |

A step writes several tokens at once when the drafts are right. How many depends on the text and not on the format, so the table has the time of a step. 16 bits are slower everywhere and no nearer to the original. Take them only to compare.

The distances to the original are 0.072 with 8 bits, 0.077 with 16 and 0.081 with 4. Meta's own scheme has 0.070.

<a id="place"></a>
## Place: `--kv-place ram`

| Model | In RAM? | Why |
|---|---|---|
| Mistral 5 Nano | yes; the default on one and two cards | reads only the parts it needs. The room on the cards goes to the experts |
| Qwen3.8-Flash-Next | yes; needed above 262,144 tokens | reads only the parts it needs |
| Qwen4-35B-A3B | yes, little tested | reads only the parts it needs |
| GLM-5.3-Flash, DeepSeek-V4.1-Flash | not yet | they read only parts, too, so it could work; I have not built it |
| Qwen3.8-27B, Muse Glimmer 1.5, gpt-oss-120B, Inkling-2-Mini | no | they read the whole conversation for every word |

**Why do some models keep running conversations on the cards?** It depends on how the model looks back at the conversation.

Some models pick about two thousand places of the conversation for each new word and read only those. That is little data, so it can
come from RAM over PCIe in time.

The others read all of it, for every word, in many layers. A graphics card reads its own memory at 500 to 840 GB/s in this step, and
PCIe 4.0 brings about 27 GB/s from RAM. For gpt-oss-120B on three RTX 3090 cards I measured the reading and calculated what it would mean:

| Length of the conversation | on the cards | in RAM (calculated) |
|---|---:|---:|
| 16K tokens | 295 tok/s | 87 tok/s |
| 64K tokens | 222 tok/s | 27 tok/s |
| 131K tokens | 170 tok/s | 14 tok/s |

Keeping only the newest part on the card does not help, because the older part is still read for every word. So these models do not offer
it. When you set it anyway, the server says so in one line and starts as usual.

**What to do instead** when a conversation does not fit on one of these models: [fewer bits](#format), another card,
or a smaller `--max-ctx` so that more conversations fit. Muse Glimmer 1.5 rarely needs any of it: it needs only 2 to 4 KB per token on each card.

## Conversations that wait

This is only about conversations that are being answered at the moment. One that waits for you moves to RAM on **every** model, and comes
back from there without being read again. `--idle-ram` sets how much RAM they may use, and `--free-ram` how much they leave to other programs. The three Qwen models can also keep them on the disk
over a restart ([`--disk-cache`](advanced.md#disk-cache)). **It wears out the SSD:** each save writes the whole conversation again, 2 to 4 GB for 100K tokens, so it is off by default.
