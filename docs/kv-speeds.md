# K/V formats in numbers

Back to the [README](../README.md). What the K/V cache is: [The K/V cache](kv-cache.md).

`--kv-bits` says how exactly conversations are stored. Fewer bits need less memory and are a little less exact. **The default is right for most people. Change it only when your text does not fit.**

| Model | Default | Take another one when |
|---|---|---|
| Qwen4-35B-A3B | 8 bits | you need more room: 4 bits, about 1.6 times the room, as fast |
| Muse Glimmer 1.5 | 8 bits | you have many short conversations on a small card: 4 bits. 16 bits bring nothing |
| Mistral 5 Nano | 8 bits | you need more room: 4 bits, 1.3 to 1.7 times the room, as fast. 16 bits bring nothing |
| Qwen3.8-27B | 8 bits | you need more room: 4 bits, about 1.7 times the room. 16 bits are exact, but leave a third of the room on three cards |
| Qwen3.8-Flash-Next | 8 bits | a very long conversation does not fit: 4 bits. They can find less in very long texts |
| gpt-oss-120B | 16 bits | you have long texts: 12 bits. 8 bits lose something on short texts |
| Inkling-2-Mini | 8 bits | you need even longer conversations: 4 bits. 16 bits are exact, with about half the room |
| GLM-5.3-Flash | 16 bits | a long conversation does not fit: 8 bits first, 4 bits only if nothing else helps |
| DeepSeek-V4.1-Flash | 16 bits | you want more room for long texts: 4 bits. They hold the same values |

## How to read the numbers

- **Compare only the formats of one model.** The speeds come from my computer: RTX 3090 cards on PCIe 4.0, one of them with a desktop on it. Yours will be faster or slower.
- **Distance (KLD):** how much the predictions of the model change. 0 is no change. What it is compared with differs from model to model.
- **Room:** how many tokens all conversations can have together, with the settings that `./start.sh` recommends, on my computer with a desktop on one card. One conversation gets at most what `--max-ctx` says, 262,144 tokens unless you
  change it.
- **Writing and reading:** one conversation without drafts. "Short" means that the conversation already has 4,400 to 5,000 tokens. The percentage compares with the default; without one the two are less than 2 % apart, or no further than the runs of one format.

<!-- kv-speeds: written by tools/setup/kv_speed.py table -->

### Qwen4-35B-A3B

Three cards. The long conversation has 108K tokens. Distance: compared with the original model without any rounding.

| | 8 bits (default) | 4 bits |
|---|---:|---:|
| Distance (KLD) | 0.072 | 0.074 |
| Room for all conversations (tokens) | 1,113,088 | 1,729,536 |
| Writing, short conversation (tok/s) | 231.1 | 233.4 |
| Writing, long conversation (tok/s) | 223.2 | 223.8 |
| Reading a long prompt (tok/s) | 18,616 | 19,524 (+5 %) |

### Muse Glimmer 1.5

Three cards. The long conversation has 97K tokens. Distance: compared with the original model without any rounding; Meta's own scheme has 0.070.

| | 8 bits (default) | 16 bits | 4 bits |
|---|---:|---:|---:|
| Distance (KLD) | 0.072 | 0.077 | 0.081 |
| Room for all conversations (tokens) | 4,398,592 | 4,327,424 | 4,413,952 |
| Writing, short conversation (tok/s) | 165.1 | 142.6 (-14 %) | 154.7 (-6 %) |
| Writing, long conversation (tok/s) | 147.4 | 116.1 (-21 %) | 139.3 (-5 %) |
| Reading a long prompt (tok/s) | 8,636 | 6,423 (-26 %) | 8,608 |

### Mistral 5 Nano

Three cards. The long conversation has 100K tokens. Distance: compared with the published model.

| | 8 bits (default) | 4 bits | 16 bits |
|---|---:|---:|---:|
| Distance (KLD) | 0.0056 | 0.0086 | 0.0056 |
| Room for all conversations (tokens) | 1,050,624 | 1,751,040 | 565,248 |
| Writing, short conversation (tok/s) | 367.2 | 367.1 | 367.3 |
| Writing, long conversation (tok/s) | 364.2 | 360.3 | 362.9 |
| Reading a long prompt (tok/s) | 20,833 | 22,620 (+9 %) | 20,606 |

### Qwen3.8-27B

Three cards. The long conversation has 108K tokens. Distance: compared with 16 bits.

| | 8 bits (default) | 4 bits | 16 bits |
|---|---:|---:|---:|
| Distance (KLD) | 0.0015 | 0.0044 | reference |
| Room for all conversations (tokens) | 1,360,896 | 2,280,448 | 434,176 |
| Writing, short conversation (tok/s) | 124.2 | 123.4 | 126.2 |
| Writing, long conversation (tok/s) | 105.9 | 105.3 | 84.5 (-20 %) |
| Reading a long prompt (tok/s) | 4,841 | 4,607 (-5 %) | 4,345 (-10 %) |

### Qwen3.8-Flash-Next

Three cards. The long conversation has 108K tokens. Distance: compared with 8 bits. Two runs with 8 bits already differ by 0.025.

| | 8 bits (default) | 4 bits |
|---|---:|---:|
| Distance (KLD) | reference | 0.05 |
| Room for all conversations (tokens) | 262,656 | 262,656 |
| Writing, short conversation (tok/s) | 164.4 | 165.2 |
| Writing, long conversation (tok/s) | 157.9 | 159.0 |
| Reading a long prompt (tok/s) | 9,002 | 9,238 (+3 %) |

### gpt-oss-120B

Three cards. The long conversation has 69K tokens. Distance: compared with the model computed in 32 bits, on short texts. In texts of 32K and 64K tokens 12 and 8 bits are only 0.001 to 0.003 from 16 bits.

| | 16 bits (default) | 12 bits | 8 bits |
|---|---:|---:|---:|
| Distance (KLD) | 0.112 | 0.119 | 0.174 |
| Room for all conversations (tokens) | 88,462 | 138,023 | 171,499 |
| Writing, short conversation (tok/s) | 303.8 | 314.5 | 314.6 |
| Writing, long conversation (tok/s) | 216.8 | 239.6 (+11 %) | 248.3 (+15 %) |
| Reading a long prompt (tok/s) | 6,237 | 6,229 | 6,238 |

### Inkling-2-Mini

Two cards. The long conversation has 109K tokens. Distance: compared with 16 bits. Two computations with 16 bits already differ by 0.0045.

| | 8 bits (default) | 16 bits | 4 bits |
|---|---:|---:|---:|
| Distance (KLD) | 0.0042 | reference | 0.0099 |
| Room for all conversations (tokens) | 1,143,808 | 645,120 | 1,776,640 |
| Writing, short conversation (tok/s) | 183.9 | 182.7 | 183.5 |
| Writing, long conversation (tok/s) | 149.3 | 128.0 (-14 %) | 159.6 (+7 %) |
| Reading a long prompt (tok/s) | 8,232 | 8,609 (+5 %) | 8,893 (+8 %) |

### GLM-5.3-Flash

Three cards. The long conversation has 101K tokens. Distance: compared with 16 bits, which themselves are 0.15 from numbers without rounding. The lower value is from the texts of that comparison, the higher one from all texts.

| | 16 bits (default) | 8 bits | 4 bits |
|---|---:|---:|---:|
| Distance (KLD) | reference | 0.24 to 0.35 | 0.32 to 0.49 |
| Room for all conversations (tokens) | 262,144 | 262,144 | 262,144 |
| Writing, short conversation (tok/s) | 67.2 | 67.9 | 66.2 |
| Writing, long conversation (tok/s) | 62.6 | 65.4 (+4 %) | 64.8 (+4 %) |
| Reading a long prompt (tok/s) | 3,619 | 3,968 (+10 %) | 3,968 (+10 %) |

### DeepSeek-V4.1-Flash

Three cards. The long conversation has 101K tokens. Distance: compared with 16 bits. Both formats hold the same values.

| | 16 bits (default) | 4 bits |
|---|---:|---:|
| Distance (KLD) | reference | 0 |
| Room for all conversations (tokens) | 262,144 | 262,144 |
| Writing, short conversation (tok/s) | 74.4 | 74.8 |
| Writing, long conversation (tok/s) | 71.7 | 71.4 |
| Reading a long prompt (tok/s) | 4,142 | 4,127 |

<!-- /kv-speeds -->

## What the numbers do not say

**The percentages are a guide, not a promise.** They fit best for writing in long conversations with the same number of cards. There many models read the whole conversation again for every word, so fewer bytes help. In other cases your gain can be
larger, smaller or none:

- **Mistral 5 Nano reads faster with 4 bits** because they left enough room for a faster way to read prompts. With less free memory the gain can be 0.
- **GLM-5.3-Flash and Qwen3.8-Flash-Next** give the room that a smaller format frees to their experts. How much that helps depends on the text and on the card.
- **Muse Glimmer 1.5 is slower with 16 bits** because they need more computing, not because of their size.
- **Qwen3.8-27B with 16 bits** divides the work among three cards in an older way.
- **Qwen4-35B-A3B on three cards** is one engine on two cards and a second one on the third. The speeds are those of the two cards; the room is that of both engines together.

**With drafts,** which are on by default, every format is faster. How much the formats then differ depends on the text, because each one writes a slightly different text. On GLM-5.3-Flash I saw 8 bits write from 9 % slower to 16 % faster than 16
bits, and read 3 to 8 % faster.

**The room does not always grow.** On Qwen3.8-Flash-Next, GLM-5.3-Flash and DeepSeek-V4.1-Flash the room is one full conversation in every format. On DeepSeek a longer `--max-ctx` can use what a smaller format frees. GLM ends at 262K, and Flash-Next
needs `--kv-place ram` above that.

**How I measured.** Room and speed: 2.7.3, one start for each format; the middle one of three short and of two long conversations, 256 new tokens each. The distances of Qwen4, Qwen3.8-27B, Flash-Next and gpt-oss-120B are from older
development builds: of 2.3 (Qwen4), 1.3.6 (Qwen3.8-27B, Flash-Next) and 1.5.0 (gpt-oss-120B). Those of Muse Glimmer 1.5 and GLM-5.3-Flash were computed outside the engine.

**Does the model still find things?** I hid a code word in each long text and asked for it afterwards, when the server had read the other long text as well. Every format of every model found both words (2 of 2). On gpt-oss-120B I had to use shorter
texts: with 79,000 tokens it missed one of two with 16 bits, and in a harder test with 94,000 tokens it found 8 of 12. It missed the same four when the text was read again from the start. So the stored
conversation is not the reason. Whether it is the model itself, I have not checked.

<a id="distance"></a>
## More about some distances

- **Muse Glimmer 1.5** is compared with the original model without any rounding. Meta's own scheme has 0.070, so 8 and 16 bits (0.072 and 0.077) cannot be told apart from it.
- **Mistral 5 Nano** has 0.0056 to 0.0059 with 8 bits, depending on the number of cards and on how prompts are read.
- **gpt-oss-120B** is compared with the model computed in 32 bits, on short texts. On texts of 32K and 64K tokens 12 and 8 bits are only 0.001 to 0.003 from 16 bits.
- **Inkling-2-Mini:** two computations with 16 bits already differ by 0.0045, more than 8 bits differ from them (0.0042).
- **Qwen3.8-Flash-Next:** two runs with 8 bits already differ by 0.025. 4 bits have 0.05.
- **GLM-5.3-Flash:** the distance to 16 bits is 0.24 to 0.35 with 8 bits and 0.32 to 0.49 with 4, depending on the texts. 16 bits themselves are 0.15 from numbers without rounding.

## Your numbers

`./start.sh --share` measures your computer and prepares a report that you can send me. The more there are, the better the estimates of the setup get: [Results](results.md).
