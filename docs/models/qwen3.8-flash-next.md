# Qwen3.8-Flash-Next

Back to the [README](../../README.md).

**What it is for:** a large model for agents and long tasks when the computer has a lot of RAM: a mixture of experts with 512 experts in each layer, on two or more cards. It reads
images, and a conversation can be up to 1M tokens long. It runs from my checkpoint
[bpx03/Qwen3.8-Flash-Next-QEngine](https://huggingface.co/bpx03/Qwen3.8-Flash-Next-QEngine): the experts in INT4 from Intel's AutoRound quantization, repacked bit for bit, and the parts
that every token passes through in INT8 or calibrated INT4.

## What you need

| | |
|---|---|
| Cards | two or more with 24 GB (tuned for two and three). Smaller ones work, more slowly: [measured with 8 and 12 GB](../hardware.md#gpus). RTX 3000, 4000 or 5000 series |
| RAM | 140 GB for full speed on three cards, 160 GB on two. It starts from about 28 GB free and says what it had to leave out ([Host memory](../hardware.md#host-memory-flash-next)) |
| Disk | 129 GB |
| P2P between the cards | not needed ([with and without](../hardware.md#with-and-without-gpu-p2p)) |
| System | Linux, Docker or Windows |

## Start

```bash
./start.sh flash-next
```

It downloads the model, builds the engine and starts it. [Every question explained](../start.md). Without questions: `./start.sh flash-next --yes`. With Docker: [Quick
start](../../README.md#linux-with-docker).

## Settings

What a setting costs is calculated for RTX 3090 cards of which one drives a desktop; the engine fits the exact values at the start. What every
option means in general: [Common options](../advanced.md#common-options).

| Setting | On this model | Card memory and RAM | Change it when |
|---|---|---|---|
| `--max-seqs 4` | 32 by default on three cards, 16 on two or four | the cards keep room for each, and experts move to RAM for it: three cards 11.0 GB of experts in RAM with 4, 16.8 GB with 32; two cards 32.4 and 38.1 GB | you are alone (fewer), or many agents (more) |
| `--max-ctx 262K` | up to 1M, with `--kv-place ram`; above 262K the model is stretched beyond what it was trained for | in 8 bits a token takes 7,176 bytes on each of two cards, 4,784 on each of three: a full conversation of 262K is 1.9 or 1.3 GB on each | long documents, on a server of their own |
| `--kv-place ram` | conversations in RAM; needed above 262K, and good for several long ones | 13,520 bytes of RAM a token in 8 bits: 13.5 GB for a million, taken at the start. An index stays on the cards: 0.28 GB of each of three for a million | many long conversations. Short requests are about 12 % slower |
| `--kv-pool 4M` | room for all conversations together, with conversations in RAM; 1M by default | 4M tokens: 56.7 GB of RAM in 8 bits, 31.4 GB in 4 | several conversations of 1M |
| `--kv-bits 4` | how exactly conversations are stored: 8 bits (default) or 4, which finds a little less in very long texts ([more](../kv-cache.md#format)) | in RAM 7,488 bytes a token instead of 13,520. On three cards 2,773 instead of 4,784, so 1.5 GB less of the experts lie in RAM | RAM is short |
| `--split pp` | the cards work one after the other: faster for long prompts, slower for one conversation. By default the engine picks ([Parallel mode](../hardware.md#parallel-mode-flash-next-flash_par)) | none | long prompts with short answers, cards of different size, slow slots |
| `--links host` | the cards exchange through RAM, as without P2P | none | long prompts fail with `non-finite values`, or are slower than they should be |
| `--drafts off` | on by default (MTP, and words copied from earlier in the conversation) | not counted | you compare runs. It writes one token per step then |
| `--free-vram 0.25,0.25,1.5` | 0.25 by default | what stays free is missing for the experts, which move to RAM | the desktop stutters |
| `--idle-ram 50` | 48 GB or more by default, when it fits. `0` also turns off that a prompt is reused by another conversation | what you allow; a conversation of 100K tokens takes 2.4 GB in 8 bits | other programs need the RAM |
| `--free-ram 16` | 8 GB or 5 % of the RAM by default, the larger; 8 % at the start | less for waiting conversations; when it is very short, the word tables are read from disk | other programs run short of RAM |
| `--vision 1` | image input | about 0.7 GB of the last card, 0.8 GB of RAM | you send images |
| `--steer vectors/refusal_projection.gguf` | the [included steering vector](../advanced.md#included-vector-flash-next), or your own | under 1 MB | you want fewer refusals; you are responsible for the output |
| `--disk-cache DIR` | conversations survive a restart (experimental). **It wears out the SSD:** each save writes the whole conversation again, 2 to 4 GB for 100K tokens ([warning](../advanced.md#disk-cache)) | up to 200 GB of disk | you restart often and accept the wear |

Everything else that this engine knows: [Settings of single engines](../engine-settings.md#qwen38-flash-next).

## Speed and quality

| RTX 3090 | 2 cards | 3 cards |
|---|---:|---:|
| one conversation, text / code (tok/s) | 225 / 305 | 315 / 480 |
| reading a prompt of 10K / 90K tokens (tok/s) | 4,978 / 5,952 | 8,254 / 8,390 |

Three cards: 756 / 1,232 tok/s at 4 / 16 conversations ([how](../benchmarks.md#how-they-were-measured)). The distance to the BF16 original is 0.114 (KLD), with the same most likely token at 89.6 % of 32,359 places
([how it was measured](../benchmarks.md#quality)).

### Benchmarks

**1.7.4** (3 cards, P2P, defaults, default checkpoint revision, the club-3090 concurrency probe: greedy, 256-token prompts and
replies, thinking on): 8 conversations at once 882 tok/s total (1.7.3: 744). The forced close at the thinking budget
now runs inside the batched step.

**1.7.0** (its Flash-Next batched-decode changes, measured with an earlier build of the same Flash-Next code; 3 cards, P2P, defaults, engine benchmark: greedy, MTP k=3, short prompts): decode of 1 / 4 /
8 sequences at once 9.25 / 16.25 / 22.75 ms per step (401 / 761 / 1,104 tok/s total).

**1.5.0** (3 cards, P2P, the club-3090 `rebench-full.sh` setup: 8 slots, thinking on, effort low,
vision on): single-stream decode narrative / code 310 / 452 tok/s, prefill 10K / 90K 8,254 / 8,390 tok/s (first token
1.23 / 10.5 s), decode at 10K / 90K depth 350 / 306 tok/s, 1 / 2 / 4 requests at once 302 / 421 / 647 tok/s total, soak
median decode 402.7 tok/s, verify-stress 8/8, soak PASS. Concurrency probe (16 slots, greedy, 256-token prompts and
replies): 300 / 642 / 880 / 1,061 tok/s total at 1 / 4 / 8 / 16 streams.

**1.3.6** (3 cards, P2P, the club-3090 `rebench-full.sh` setup: 8 slots, thinking on, effort low,
vision on): single-stream decode narrative / code 305.6 / 449.3 tok/s, prefill 10K / 90K 8,207 / 8,394 tok/s, decode
at 10K / 90K depth 315 / 296 tok/s, 1 / 2 / 4 requests at once 305 / 422 / 653 tok/s total, soak median decode 411.4
tok/s, verify-stress 8/8, soak PASS. The club bench sends no presence penalty, so the server's non-thinking default
1.5 applies; with `--presence-penalty 0` (the default before 1.3.5.3) the same run gives 325.0 / 444.4 tok/s
single-stream. Plain defaults (`server/run.sh`, 16 slots): 311 / 454 tok/s single-stream, prefill 8,057 / 8,372, 8
agents at once 760 tok/s (mean of 7 runs, 709-828; real-text prompts 976-993). 2 cards (0, 2), plain defaults: 201 /
226 tok/s single-stream, prefill 4,265 / 7,134, 8 agents at once 198 tok/s (224-256 with presence 0); a 262K-token
prompt with image traffic passes on both.

**Many agents in flight** (1.5.0 code; 3 cards, P2P, defaults; the 27B's agent replay ([27B benchmarks](qwen3.8-27b.md#benchmarks))
with 64-token replies, warm-up 20 s (64 agents: 60 s), 60 s window,
one run per point). Median / 95th percentile time to first token, total output:

| agents in flight | 1 | 4 | 16 | 32 | 64 |
|---|---:|---:|---:|---:|---:|
| before (1.3.6 scheduling, same day) | 0.16 / 0.46 s, 131 tok/s | 0.44 / 1.42 s, 154 | 1.91 / 7.2 s, 165 | 3.93 / 9.4 s, 154 | 7.1 / 33 s, 144 |
| prompt-end state + queue-aware split | 0.13 / 0.38 s, 150 tok/s | 0.25 / 0.67 s, 175 | 0.37 / 1.46 s, 191 | 2.83 / 3.54 s, 170 | 8.0 / 9.0 s, 157 |
| 1.5.0 (+ parking beyond the seats) | 0.13 / 0.38 s, 149 tok/s | 0.25 / 0.65 s, 169 | 0.36 / 1.23 s, 197 | 0.26 / 0.79 s, 179 | 0.75 / 2.0 s, 171 |

At 32 and 64 agents the 16 decode seats are full. Without parking a prompt got a seat only when a reply ended; now
it is prefilled on one of four seats kept for prompts, sends its first token and waits parked in host memory (greedy
replies resume bit-identical). At 64 parked replies may hold up to 3/4 of the host archive (`--idle-ram`,
48 GB in that run): past that a reply waits for a seat as before, so a larger archive parks more. Since 2.5, 3 cards
start with 32 seats (`--max-seqs`) that decode in one batched launch: 32 concurrent requests 1,331 instead of
1,119 tok/s total.

**1.3.5** (3 cards, P2P, the club-3090 `rebench-full.sh` setup: 8 slots, thinking on, effort low, vision on): single-stream decode narrative / code 313.6 / 404.8 tok/s, prefill 10K / 90K 6,128 / 7,515 tok/s, decode at 10K / 90K depth 350 / 290 tok/s (one reply each), 1 / 2 / 4 requests at once 293 / 430 / 651 tok/s total, soak median decode 372.4 tok/s, verify-stress 8/8, soak PASS. At the plain defaults, thinking off: 3 cards 312.9 / 410.7 tok/s, prefill 6,186 / 7,249, 8 agents at once (`vllm bench serve`, 500 tokens in, 2,000 out) 867 tok/s, a noisy point, other runs 935 and 956. 2 cards (0, 2): 208.7 / 220.7 tok/s, prefill 3,797 / 6,357, 8 agents at once 285 tok/s, a 262K-token prompt and image traffic pass.

**1.3.4.2** (3 cards, P2P, the club-3090 `rebench-full.sh` setup: 8 slots, thinking on, effort low,
vision on; in brackets 1.3.4.1 on the same day with the same desktop load on GPU1): single-stream decode narrative /
code 314.3 / 401.4 tok/s (292.4 / 368.4), prefill 10K / 90K 6,137 / 6,877 tok/s (6,061 / 6,675), decode at 10K / 90K
depth 328 / 307 tok/s (294 / 275), 1 / 2 / 4 requests at once 288 / 414 / 581 tok/s total (273 / 382 / 555), soak
median decode 359.9 tok/s (333.9), 8 agents at once (`vllm bench serve`, ~500-token real-text prompts, 2,000 output
tokens) 1,022 tok/s (897), verify-stress 8/8, soak PASS. 2 cards (0, 2): 8 agents at once 359 tok/s, a 262K-token
prompt and image traffic pass.

**1.3.4.1** (3 cards, P2P, the club-3090 `rebench-full.sh` setup: 8 slots, thinking on, effort low,
vision on; in brackets the 1.3.4 weights on the same day with the same desktop load on GPU1): single-stream decode
narrative / code 292.4 / 368.4 tok/s (CV 2.7 / 2.2 %; 300.0 / 389.9), prefill 10K / 90K 6,061 / 6,675 tok/s (5,940 /
6,749), decode at 10K / 90K depth 294 / 275 tok/s (318 / 282), 1 / 2 / 4 requests at once 273 / 382 / 555 tok/s total
(293 / 407 / 566), 8 agents at once (`vllm bench serve`, ~500-token real-text prompts, 2,000 output tokens) 897 tok/s
(944 with the 1.3.4 weights, same day), verify-stress 8/8, soak PASS. `flash_run`: 10K / 90K-token prefill 1.561 /
14.995 s (1.554 / 14.96 s). 2 cards (0, 2): 8 agents at once 370 tok/s, a 262K-token prompt and image traffic pass.

Measured during the 1.3.1 release validation. Single-stream decode and prefill: club-3090
`scripts/bench.sh` (thinking off); agents: `vllm bench serve` as the client, ~500-token real-text prompts, 2,000
output tokens; long conversations: 4 conversations of ~64K tokens, then rounds where all 4 send a follow-up at once.

| tok/s, higher is better | 3 cards | 2 cards |
|---|---:|---:|
| single-stream decode, narrative | 307 | 210 |
| single-stream decode, code | 388 | 248 |
| prefill, 10K-token prompt | 5,960 | 3,760 |
| prefill, 90K-token prompt | 6,410 | 5,179 |
| agents, 8 at once (total output) | 941 | 390 |
| agents, 16 at once (total output) | 1,104 | 468 |
| 4 × 64K conversations, follow-up rounds (output) | 455 (`--kv-place ram`: 580) | 233 (`--kv-place ram`: 332) |

1.3.4 speed check against 1.3.3 (3 cards, P2P, `flash_run`): 90K-token prefill 13.01 s (1.3.3:
13.10 s); decode on a code prompt 343.8 tok/s (deterministic mode 367.6 tok/s; 1.3.3: 365.5).

The parallel modes and the no-P2P path (1.3.4) are measured in
[Parallel mode](../hardware.md#parallel-mode-flash-next-flash_par) and [With and without GPU P2P](../hardware.md#with-and-without-gpu-p2p).
Burst prefill, slow links and the KV-in-RAM runs: [Settings of single engines](../engine-settings.md#measurements).

<a id="how-it-runs"></a>
## How it works

48 layers (36 Gated DeltaNet + 12 sparse-attention layers), 512 routed experts (top-10) plus a shared expert,
4-stream hyper-connections and a per-layer n-gram embedding table. What the engine does:

- experts split over the cards in 128-wide groups (3 cards: 176/160/176, so the middle card can drive a desktop;
  a list of numbers in `--split` sets one weight per card); INT4 expert GEMV / GEMM, dense parts INT4 or INT8 (stored that way in the
  checkpoint, or converted to INT8 at load where the file carries BF16; see the precision table below);
- an expert cache: the least-used expert groups live in pinned host memory and are copied into free VRAM while hot;
- attention KV in FP8, split by position over the cards, with the indexer's top-512 block selection beyond 2K
  tokens; 262,144 tokens of context per conversation;
- MTP drafts plus lookup drafts (one conversation decoding alone: 3 to 5 drafts per step, picked from the draft head's
  confidence; batched steps: up to 3), since 2.7.1 also copied from the last replies to other conversations;
  steps launched ahead, CUDA graphs;
- up to 16 conversations at once by default, 32 on 3 cards of 24 GB (`--max-seqs`, 1 to 32), with batched decoding
  (above 16 decoding conversations one launch of up to 64 rows); since 2.1 the slots are
  dynamic: the server starts with one, takes more as conversations need them and gives idle ones' memory back to the
  expert cache ([dynamic slots](../api.md#serving-behaviour)); prompts that arrive together share prefill batches (the
  expert weights are read once for all of them);
- prefix reuse, checkpoints and a host-RAM archive of conversations; image input (`--vision 1`); structured output.

**Model files.** The [Hugging Face download](https://huggingface.co/bpx03/Qwen3.8-Flash-Next-QEngine) is ready to
run. Since 1.3.4.1 its default revision stores the DeltaNet projections (in_proj_qkv / z / out_proj) as INT8 (group
128) and has the shared expert and the n-gram key/value projections calibrated with GPTQ (INT4); the routed experts
are unchanged. That brings the model about twice as close to BF16 (see
[Quality](../benchmarks.md#quality)) and costs decode speed: about 5 % with 8 conversations, about 4 % single-stream on the club-3090 bench and up to
9 % at one request in the concurrency test (the DeltaNet projections are read on every step, 0.35 GB more per card);
prefill speed is unchanged. The download is about 1 GB larger. The engine reads the format from the files, so the previous weights
still work as they are (QEngine 1.3.4 and older stop at load on the new files with `tensor not found:
...linear_attn.in_proj_qkv.weight_packed`: update QEngine, or download `--revision v1.3.4`):

```bash
hf download bpx03/Qwen3.8-Flash-Next-QEngine --revision v1.3.4 --local-dir models/Qwen3.8-Flash-Next-QE-INT4-v1.3.4
server/run.sh --port 8080 --model models/Qwen3.8-Flash-Next-QE-INT4-v1.3.4       # Docker: -e QE_MODEL=/app/models/...-v1.3.4
```

**What runs in which precision** (1.3.4.1 default weights; the files store exactly these formats except where noted):

| part | precision | note |
|---|---|---|
| routed experts (512 per layer) | INT4, group 128 | Intel's AutoRound quantization, repacked bit-exact |
| DeltaNet projections (in_proj_qkv / z / out_proj) | INT8, group 128 | 1.3.4 weights: INT4 |
| shared expert, n-gram key / value projections | INT4, group 128 | calibrated with GPTQ (1.3.4 weights: round-to-nearest) |
| attention q / k / v / o, lm_head, router, hyper-connection mix matrices | INT8, group 128 | BF16 in the files, converted at load |
| embeddings, n-gram table | BF16 / INT8 | the n-gram table ships as INT8 |
| norms, gates, DeltaNet a / b and conv, indexer | BF16 | |
| activations, accumulation | BF16 / FP16, FP32 accumulation | prefill GEMMs use INT8 activations |
| attention KV cache | FP8 (E4M3) | 4-bit opt-in: `--kv-bits 4` |
| MTP draft head | INT8, group 128 (experts and shared expert INT4) | attention and fc BF16 in the files, converted at load |

**Context up to 1M tokens (opt-in)**: `./start.sh flash-next --max-ctx 1M --kv-place ram` turns on the
model card's YaRN RoPE scaling (Qwen3.8-27B: `--max-ctx 1M` on 3 cards, `--max-ctx 512K` on 2, no `--kv-place`). It applies to every request of that server, so use it only on a server meant for long
documents; see [docs/advanced.md](../advanced.md#context-up-to-1m-tokens-yarn-opt-in).

**KV cache in host RAM (opt-in)**: by default the attention KV of all conversations shares one VRAM pool of 262,144
tokens. With `--kv-place ram` it lives in pinned host RAM (`--kv-pool`, default `1M`, 13,520 bytes per token
for the whole machine) and VRAM keeps the indexer keys and a cache of recent blocks; output is bit-identical. Many
long conversations then stay resident: with 4 conversations of ~64K tokens sending follow-ups at once, output went
from 455 to 580 tok/s on 3 cards and from 233 to 332 tok/s on 2 cards (1.3.1). It is not the default
because short-request throughput is about 12 % lower (the indexer keys and block cache take VRAM from the experts).
Details: [Settings of single engines](../engine-settings.md#kv-cache-in-host-ram-flash-next).

<a id="download-and-start"></a>
## By hand

Without the setup, for those who want to see every step. [Build from source](../build.md) explains them.

One download, about 129 GB, ready to run: converted weights, INT8 n-gram table and three small files. This
checkpoint is the supported way to run the model. Host RAM: about 140 GB for the full defaults; the server starts
with about 28 GB free ([Host memory](../hardware.md#host-memory-flash-next)). From source, in the `QEngine` folder after the
[setup](../build.md#setup):

```bash
hf download bpx03/Qwen3.8-Flash-Next-QEngine --local-dir models/Qwen3.8-Flash-Next-QE-INT4
./build.sh flash-next
server/run.sh --port 8080 --model models/Qwen3.8-Flash-Next-QE-INT4
```

Docker: `-e QE_MODEL=/app/models/Qwen3.8-Flash-Next-QE-INT4`.
