# Feature matrix

Back to the [README](../README.md).

This table lists what each of the nine engines supports (✅ yes, 🟡 partly, ❌ no).

| feature | Qwen3.8-27B | Qwen4-35B-A3B | Qwen3.8-Flash-Next | DeepSeek-V4.1-Flash | GLM-5.3-Flash | gpt-oss-120B | Inkling-2-Mini | Mistral 5 Nano | Muse Glimmer 1.5 |
|---|---| --- |---|---|---|---|---|---|---|
| Tool calls, streaming, OpenAI + Anthropic APIs | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| Structured output (`response_format`) | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ❌ HTTP 400 | ✅ | ✅ |
| `tool_choice` required / named / none | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | 🟡 none only (the reply ends at its first call) | ✅ | ✅ |
| `logprobs` | ✅ | ✅ | ✅ | ❌ HTTP 400 | ✅ | ❌ HTTP 400 | ✅ since 2.7.1 (without drafts) | ✅ | ✅ |
| Presence / frequency penalty | ✅ | ✅ | ✅ | ❌ ignored | ❌ ignored | ✅ | ✅ | ✅ (decoded more slowly) | ✅ |
| `logit_bias`, server-wide default list ([API](api.md#api), since 2.5) | 🟡 bans (-100) only | ✅ | ✅ | ❌ ignored | ❌ ignored | ❌ ignored | ❌ ignored | ✅ | ✅ |
| Thinking budget | ✅ | 🟡 approximate (a budget of 64 used 90 reasoning tokens) | ✅ | ✅ | ✅ | ✅ | ❌ ignored | ✅ | ✅ |
| Thinking off | ✅ | ✅ | ✅ | ✅ | ✅ | 🟡 always reasons (effort low) | 🟡 effort `none`: a short thought remains | 🟡 always reasons (effort low) | 🟡 always reasons (effort low) |
| Images (`--vision 1`) | ✅ | ✅ (weights in host RAM until an image comes) | ✅ | ✅ since 2.7.1 ([weights](models/deepseek-v4.1-flash.md#images) from DeepSeek's repository) | ❌ | ❌ | ❌ | ✅ (the encoder borrows free K/V pages per image) | ✅ on by default, no PyTorch needed |
| Videos ([API](api.md#videos)) | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ | ✅ on by default, up to 600 frames, no sound |
| Activation steering | ✅ | 🟡 path present, no vector shipped (untested) | ✅ | ✅ | ✅ | ❌ | ✅ | ✅ since 2.6.2, no vector included | ✅ no vector included |
| Per-request `timings` in responses ([API](api.md#per-request-timings), since 2.2) | ✅ + draft counters | ✅ + draft counters | ✅ + draft counters | ✅ | ✅ | ✅ | ✅ + draft counters | ✅ + draft counters | ✅ + draft counters |
| Thinking loop guard (a short token cycle inside the thinking gets the thinking closed; [API](api.md#serving-behaviour), since 2.2; on by default for Qwen4-35B-A3B only since 2.6.0) | 🟡 opt-in (`QE_THINK_LOOP_GUARD=1`) | ✅ | 🟡 opt-in (`QE_THINK_LOOP_GUARD=1`) | 🟡 opt-in (`QE_THINK_LOOP_GUARD=1`) | 🟡 opt-in (`QE_THINK_LOOP_GUARD=1`) | 🟡 opt-in (`QE_THINK_LOOP_GUARD=1`) | ❌ (no thinking budget) | 🟡 opt-in (`QE_THINK_LOOP_GUARD=1`) | 🟡 opt-in (`QE_THINK_LOOP_GUARD=1`) |
| Prefix cache, shared system prompt | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| Idle conversations in host RAM | ✅ | ✅ | ✅ | ✅ | ✅ (8 at once, one decodes at a time) | ✅ | ✅ | ✅ | ✅ |
| [Dynamic conversation slots](api.md#conversations-at-once-dynamic-slots) (set only a max, since 2.1) | ✅ (with the VMM KV pool, `QE_VRAM_ADAPT`; Linux only, Windows keeps fixed slots) | ✅ (not with `FLASH_PAR=pp`) | ✅ (not with `FLASH_PAR=pp` / `pptp`) | not needed (virtual slots, almost no VRAM each) | not needed (virtual slots, almost no VRAM each) | ❌ fixed slot count | ✅ one card (on 2-3 cards every slot is reserved; a slot costs little there) | not needed (one page pool; an idle conversation gives its pages up when another one needs them) | not needed (one page pool; an idle conversation gives its pages up when another one needs them) |
| Disk cache (`--disk-cache`) | ✅ | ✅ | ✅ | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ |
| Write after every reply (`--disk-eager`, opt-in) | ✅ | 🟡 untested | ✅ | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ |
| KV cache in host RAM (`FLASH_KV=ram`) | ❌ | 🟡 tested in small-VRAM mode (one 8 GB card); not with `FLASH_PAR=pp` | ✅ | ❌ | ❌ | ❌ | ❌ | ✅ opt-in (`M5_KV=ram`), on one and two cards the default | ❌ |
| Smaller K/V formats (opt-in) | ✅ 4-bit | ✅ 4-bit (`FLASH_KV_BITS=4`) | ✅ 4-bit | ❌ | ❌ | ✅ FP8, 12-bit K | ❌ | ❌ | no choice: 4-bit in the global layers, as the model was trained, INT8 in the local ones (trained with BF16) |
| Dense weight form choice (`--dense-weights`) | ❌ | 🟡 by checkpoint (A INT8 / B INT4) | ❌ | ❌ | ❌ | ❌ | ✅ `int8` (GPTQ) / `g15` (original weights, lossless) | 🟡 `M5_GDP=int8` (fast) / `bf16` (original): the recurrent layers' projections | ❌ (INT4 as published) |
| Max context (default) | 256K, 1M with YaRN | 262K, up to 1M with `--max-ctx 1M` (2 cards) | 256K, 1M with YaRN + KV in RAM | 256K, up to 1M with `--max-ctx 1M` | 256K | 128K | 1M, served up to the KV pool (~565K on 2 cards with INT8 dense weights, ~544K lossless; ~126K on one card, ~117K lossless) | 262K, up to 1M with `--max-ctx 1M` (about 750K with a desktop on one card, about 1.04M without; the full 1M with `M5_KV=ram`; one card: 1,007,616) | 262K, up to 1M with `--max-ctx 1M` (one 24 GB card) |
| Parked replies beyond the seats (`--park`) | ✅ | ❌ (needs 3+ cards) | ✅ (3+ cards) | ❌ | ❌ | ❌ | ✅ opt-in (`--park 1`) | 🟡 no `--park`; a reply that finds no free pool page waits in host memory and goes on when pages are free | 🟡 no `--park`; a reply that finds no free page waits in host memory and goes on when pages are free |
| Drafts | MTP, DFlash2 (drafters with their own config.json, BF16 ones too, since 2.3), lookup | DFlash2 (default; downloaded on the first start when the model folder has none, since 2.4; 0-7 drafts per step from the drafter's confidence since 2.3) + MTP, lookup | MTP, lookup | DSpark | MTP | prompt lookup | DSpark | MTP, lookup | the assistant model (DFlash2) |
| Lookup drafts with `FLASH_PAR=pp` (`FLASH_PP_LOOKUP=1`, opt-in, since 2.3) | ❌ | ✅ | 🟡 same code, untested | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ |
| Low-bit n-gram table (`FLASH_NGRAM=q6`, opt-in, since 2.3; [advanced](advanced.md#low-bit-n-gram-table)) | ❌ | 🟡 decoder unit-tested, no server run here | ✅ | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ |
| Sparse attention for long prompts | ✅ LSA (opt-in) | built in | built in | built in | built in | ❌ | ❌ (sliding window on most layers) | built in (the model's own indexer) | ❌ (a window of 2,048 tokens in 39 of 52 layers) |
| Cards | 3 (tuned), 2, 1 (experimental); 4 accepted, untested | 1, or 2 (TP2 + D3 prefill; `--replicas 2`), or 3 (default: TP2 + a one-card engine, faster with several conversations, one stream alone about 18 % slower; `--replicas 0`: TP3); one 8-16 GB card or two cards whose smaller one has 8-12 GB (TP2) in small-VRAM mode | 2-4 TP, more in PP | 3; 2 (`DSV4_NC=2`, experimental, since 2.7.1) and 4 (`DSV4_NC=4`, run by a user on four RTX 3090) are opt-in | 3 (2 with fewer expert slots; 4 since 2.2, untested) | 3 (2-4 accepted, untested) | 1 by default, 2-3 TP with `QE_DEVICES` (needs P2P) | 3; 1 (Linux), 2 and 4 (experimental) with builds of their own (`NG=1`, `2`, `4`); on 1 and 2 cards part of the experts in host RAM (2 cards on 2.7.0: one conversation 338 tok/s, three cards 546; 2.7.2 is [faster on two](models/mistral-5-nano.md#two-cards)) | 1, 2 or 3 with one library, picked at the start |
| Without GPU P2P | ✅ | ✅ (plain TP2; D3 prefill needs P2P) | ✅ | ✅ | ✅ | ✅ | 🟡 one card only | ✅ | ✅ |
| One 8-16 GB card | ❌ | ✅ small-VRAM mode (automatic, slower) | ❌ | ❌ | ❌ | ❌ | ❌ | 🟡 12 and 16 GB: [calculated, never run](models/mistral-5-nano.md#one-card) (Linux, 64 GB of RAM or more) | 🟡 16 GB: without the assistant, slower (run by a user on an RTX 5080) |
| Experts from disk when host RAM is short (since 2.2) | ❌ | ✅ small-VRAM mode, 1 or 2 cards (automatic; NVMe recommended; tested on Linux) | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ (no experts) |
| Windows (installer, [docs/windows.md](windows.md)) | ✅ | ✅ | ✅ | ❌ | ❌ | ❌ | ❌ | ✅ (2, 3 or 4 cards; one card needs Linux) | 🟡 experimental, run by users, not by me |
| Docker image | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| [Bring your own model](convert.md) (`qengine_convert.py`) | 🟡 W4A16 imports (exact) | ✅ BF16 fine-tunes + LoRA adapters (fast / quality), quality report, W4A16 imports (exact) | 🟡 AutoRound W4A16 imports (exact) | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ |

`n > 1` and `parallel_tool_calls: false` are ignored on every model.

Inkling-2-Mini with thinking off, its dense weight forms and its slots: [model page](models/inkling-2-mini.md#thinking-off-dense-weights-and-slots).

At start the server logs one `[settings]` line for every flag or environment variable that is set but does nothing for
the loaded model, e.g. `FLASH_KV=ram is set but has no effect for gpt-oss-120B (KV stays in VRAM ...)`. A request
parameter the model doesn't support gets one `[api]` line the first time it shows up; the request is then served as
the table says (ignored, or HTTP 400).
