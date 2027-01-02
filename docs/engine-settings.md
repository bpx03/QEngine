# Settings of single engines

Back to the [README](../README.md).

These are for tests, measurements and old setups. **You do not need them to use QEngine:** `./start.sh` and the [common options](advanced.md#common-options)
cover everything a normal setup needs, with one name on every model.

Each engine reads settings of its own as environment variables. Their names start with the engine's: `FLASH_` (Qwen3.8-Flash-Next and Qwen4-35B-A3B), `QE_` (Qwen3.8-27B, and
the server), `M5_` (Mistral 5 Nano), `GLIMMER_`, `GPTOSS_`, `INK_`, `GLM_` and `DSV4_` (DeepSeek-V4.1-Flash). They are read when the server starts:

```bash
FLASH_LOOKUP=0 ./start.sh qwen4 --yes          # from source
docker run ... -e FLASH_LOOKUP=0 ...           # Docker
```

- Most of them turn one part off, so that two runs can be compared. The defaults are the best I measured.
- Where a common option does the same, use the option: it wins when both are set. The [table of their names](#what-the-engines-call-the-common-options) has the pairs.
- For most variables an empty value counts as unset, and a value that does not parse logs one warning and uses the default. Some are read without that check: an
  empty or malformed `QE_LOG_ASYNC` turns the async log off, `QE_EXIT_HOOK_S` (gpt-oss-120B, Inkling-2-Mini, Mistral 5 Nano) and most engine variables of the
  other engines (`DSV4_*`, `GLM_*`, `GPTOSS_*`, `INK_*`) take it as `0`, the switches described as "set" (`DSV4_NOCPUPF`, ...) count an empty value as
  set, and a malformed `QE_GEN_TURNS_TOKENS` stops the start. An empty `QE_DIAG_LOG` turns the diagnostics file off.
- They can change or disappear in a release. The common options stay.

**On this page**

- [What the engines call the common options](#what-the-engines-call-the-common-options)
- [Qwen3.8-Flash-Next](#qwen38-flash-next)
  - [Parallel modes (FLASH_PAR)](#parallel-modes-flash_par)
  - [Large prefill batches: FLASH_PFB_BIG](#large-prefill-batches-flash_pfb_big)
  - [KV cache in host RAM (Flash-Next)](#kv-cache-in-host-ram-flash-next)
  - [Disk mode for the n-gram table](#disk-mode-for-the-n-gram-table)
  - [Low-bit n-gram table](#low-bit-n-gram-table)
- [Qwen4-35B-A3B](#qwen4-35b-a3b)
- [Qwen3.8-27B](#qwen38-27b)
  - [Sparse attention for long prompts (opt-in)](#sparse-attention-for-long-prompts-opt-in)
- [Mistral 5 Nano](#mistral-5-nano)
- [Muse Glimmer 1.5](#muse-glimmer-15)
- [DeepSeek-V4.1-Flash](#deepseek-v41-flash)
- [GLM-5.3-Flash](#glm-53-flash)
- [gpt-oss-120B](#gpt-oss-120b)
- [Inkling-2-Mini](#inkling-2-mini)
- [Link probe and FLASH_COMM / QE_COMM](#link-probe-and-flash_comm--qe_comm)
  - [How FLASH_COMM=auto / QE_COMM=auto choose a path](#how-flash_commauto--qe_commauto-choose-a-path)
- [Windows and setups without GPU P2P](#windows-and-setups-without-gpu-p2p)
- [Server switches of single engines](#server-switches-of-single-engines)
  - [Failure handling](#failure-handling)
  - [Disk cache of Qwen4-35B-A3B and Flash-Next](#disk-cache-of-qwen4-35b-a3b-and-flash-next)
- [One name on every model, since 2.5.0](#one-name-on-every-model-since-250)
- [Log lines of single engines](#log-lines-of-single-engines)
- [Reproducible text](#reproducible-text)
- [Profiling a decode step (Qwen4-35B-A3B, Qwen3.8-Flash-Next, DeepSeek-V4.1-Flash)](#profiling-a-decode-step-qwen4-35b-a3b-qwen38-flash-next-deepseek-v41-flash)
- [Profiling](#profiling)
- [Build the Flash-Next model directory yourself](#build-the-flash-next-model-directory-yourself)
- [Measurements](#measurements)

## What the engines call the common options

The [common options](advanced.md#common-options) have one name on every model. Before 2.7.3 most of them had another one on each engine. The old names still work; when a common option is given
as well, it wins, and one line in the log says so.

| Option | Qwen4-35B-A3B | Muse Glimmer 1.5 | Mistral 5 Nano | Qwen3.8-27B | Qwen3.8-Flash-Next | gpt-oss-120B | Inkling-2-Mini | GLM-5.3-Flash | DeepSeek-V4.1-Flash |
|---|---|---|---|---|---|---|---|---|---|
| `--weights` | – | – | `M5_GDP=bf16` | – | – | – | `--dense-weights g15` | – | – |
| `--drafts` | `FLASH_DFLASH`, `FLASH_LOOKUP`, `--mtp-k`, `FLASH_DFLASH_MODEL` | `GLIMMER_DRAFTER`, `--assistant` | `M5_LOOKUP`, `--mtp-k` | `QE_DRAFTER`, `QE_LOOKUP`, `--mtp-k`, `QE_DFLASH` | `FLASH_LOOKUP`, `--mtp-k` | `GPTOSS_LOOKUP` | `INK_DRAFTER`, `INK_DRAFTER_FILE` | `GLM_MTP`, `--mtp-k` | `--no-dspark` |
| `--cards` | `QE_DEVICES` | `QE_DEVICES` | `QE_DEVICES` | `QE_DEVICES` | `QE_DEVICES` | `QE_DEVICES` | `QE_DEVICES` | `QE_DEVICES` | `QE_DEVICES` and `DSV4_NC` |
| `--free-vram` | `FLASH_EC_MARGIN_MB` | `GLIMMER_KEEP_GB` | `QE_RESERVE_GB` | `QE_RESERVE_GB` | `FLASH_EC_MARGIN_MB` | `GPTOSS_POOL_RESERVE_MB` | – | `GLM_MARGIN_MB` | `--engine-args "--reserve-gb N"`, `DSV4_DISPLAY_RESERVE_GB` |
| `--links` | `QE_P2P`, `QE_COMM` (`FLASH_COMM`), `QE_DECODE_COMM` | `QE_P2P` | `QE_P2P`, `QE_COMM`, `QE_DECODE_COMM` | `QE_P2P`, `QE_COMM`, `QE_DECODE_COMM` | `QE_P2P`, `QE_COMM` (`FLASH_COMM`), `QE_DECODE_COMM` | `GPTOSS_COMM` | – | `QE_P2P`, `GLM_P2P` | `DSV4_NOP2P` |
| `--cpu-threads` | – | – | `M5_LANE_WORKERS` | – | – | – | – | `GLM_CPU_THREADS` | `--engine-args "--cpu-threads N"` |
| `--kv-bits` | `FLASH_KV_BITS` | `GLIMMER_KV` | `M5_KV_BITS` | `QE_KV_BITS`, `QE_KV_FP8` | `FLASH_KV_BITS` | `GPTOSS_KV` | `INK_KV` | `GLM_KV` | `DSV4_KV_PACKED` |
| `--kv-pool` | – | `GLIMMER_POOL_GB` | `M5_KV_RAM_TOKENS` | `QE_POOL_TOKENS` | `FLASH_KV_RAM_TOKENS` | `GPTOSS_POOL_ROWS` | `INK_POOL` | – | – |
| `--kv-place` | `FLASH_KV=ram` | – | `M5_KV=ram` | – | `FLASH_KV=ram` | – | – | – | – |
| `--split` | `FLASH_PAR`, `--replicas` | – | – | – | `FLASH_PAR` | – | – | – | – |
| `--max-seqs` | `FLASH_MAX_SEQS` | `GLIMMER_SLOTS` | `M5_SLOTS` | `QE_MAX_SEQS` | `FLASH_MAX_SEQS` | `GPTOSS_SLOTS` | `INK_SLOTS` | `GLM_CONVS` | `--max-active` |
| `--idle-ram` | `FLASH_KV_ARCHIVE_GB` | `GLIMMER_HOST_GB` | `QE_KV_ARCHIVE_GB` | `QE_KV_ARCHIVE_GB` | `FLASH_KV_ARCHIVE_GB` | `QE_KV_ARCHIVE_GB` | `QE_KV_ARCHIVE_GB` | `GLM_ARC_GB` | `--archive-gib` |
| `--free-ram` | `QE_MEM_MARGIN_GB`, `QE_HOST_RESERVE_GB` | `QE_MEM_MARGIN_GB` | `QE_HOST_RESERVE_GB` | `QE_MEM_MARGIN_GB`, `QE_HOST_RESERVE_GB` | `QE_MEM_MARGIN_GB`, `QE_HOST_RESERVE_GB` | `QE_KV_ARCHIVE_MARGIN_GB` | `QE_KV_ARCHIVE_MARGIN_GB` | `QE_MEM_MARGIN_GB` | `DSV4_ARCH_FLOOR_GIB` |
| `--sparse-prompts` | – | – | – | `--lsa` | – | – | – | – | – |
| `--steer` | `QE_STEER` | `QE_STEER` | `QE_STEER` | `QE_STEER` | `QE_STEER` | – | `QE_STEER` | `QE_STEER` | `QE_STEER` |

- Units differ: `--free-vram`, `--idle-ram` and `--free-ram` count GB (1,000,000,000 bytes). `QE_KV_ARCHIVE_GB`, `QE_KV_ARCHIVE_MARGIN_GB`, `--archive-gib` and `DSV4_ARCH_FLOOR_GIB` count GiB (1.074 GB), and names that end in `_MB` MiB.
  `GPTOSS_POOL_RESERVE_MB` comes on top of 384 MiB that the engine always keeps.
- `QE_MAX_SEQS`, `QE_KV_ARCHIVE_GB` and `QE_KV_BITS` work on every model that has the function ([since 2.5.0](#one-name-on-every-model-since-250)).
- **`--free-ram` sets two amounts at once** where the engine has two. `QE_HOST_RESERVE_GB` (default: the larger of 8 GB and 8 % of the RAM) acts once, at the start: the plan for the RAM leaves it out. `QE_MEM_MARGIN_GB` (default: the larger of 8 GB and 5 %) acts
  all the time: below it the archive stops growing and gives memory back. On Mistral 5 Nano `--free-ram` sets only the first, because the second also counts against the experts in RAM there.
- **`--links host`** is `QE_P2P=0` where the engine knows it: nothing goes directly from card to card, neither for prompts nor for replies. `QE_COMM` sets the way of the prompts alone, `QE_DECODE_COMM` that of the replies ([Link probe](#link-probe-and-flash_comm--qe_comm)).
- `GLM_MARGIN_MB` (default `300`) is what GLM-5.3-Flash leaves free on every card, one value for all.

<a id="tuning"></a>

## Qwen3.8-Flash-Next

Qwen4-35B-A3B runs on the same engine, so most of this holds for it too.

The main ones (until 2.7.2 this table was on the [model page](models/qwen3.8-flash-next.md)):

| setting | default | what it does |
|---|---|---|
| `FLASH_PAR` | `auto` | `auto`, `tp`, `pp`, `pptp` (experimental), `pp_prefill` (pipelined prefill, `tp` decode; 58 GB or more per card); see [Parallel mode](hardware.md#parallel-mode-flash-next-flash_par) |
| `FLASH_PAR_AUTO_P` | `8192` | prompt length `auto` weighs; `32768` favours long-prompt work |
| `FLASH_CARD_CAL` | `1` | per-card speed calibration at start-up (the `cards:` line): feeds the pipeline split and the `FLASH_PAR=auto` pick on heterogeneous cards; `0` off |
| `QE_COMM` (or `FLASH_COMM`) | `auto` | prefill transfer path: `auto`, `p2p`, `ce`, `host` (also `pull` / `push`) |
| `QE_DECODE_COMM` | `auto` | decode collectives: `auto` (timed on real decode steps at start-up, cached; keeps P2P or the host path per mode), `remeasure`, `p2p` (SM stores into the peers), `host` (the no-peer host path, the `QE_P2P=0` kernels, with peer access kept for prefill); also for the 27B |
| `QE_COMM_CACHE` | `1` | start-up cache of the link probe and decode calibration: `0` off, `refresh` measure again |
| `QE_MAX_SEQS` (or `FLASH_MAX_SEQS`) | `32` on 3 cards of 22 GiB or more (not in the pipeline modes `pp` / `pptp` / `pp_prefill`, not in a `--replicas` worker), else `16` | the most conversations served at once (1 to 32; pipeline mode `pp` at most 16); `QE_MAX_SEQS` takes 1 to 32 on cards of 22 GiB or more (above 16 only with 16 GiB free per card at the start, 18 GiB with one card, and the KV cache in VRAM) and 1 to 16 on smaller cards; when more is asked for than fits, the automatic number is used, and `FLASH_MAX_SEQS` sets an exact value ([One name on every model](advanced.md#one-name-on-every-model)); a slot without a conversation lends its state memory to the expert cache (`FLASH_SS_LEND`), and since 2.1 a new conversation takes a fresh slot only when it needs one, otherwise an idle conversation's slot (`FLASH_DYN_SLOTS`, see [dynamic slots](api.md#serving-behaviour)), so a high max no longer holds that memory. The start-up fit still counts every slot's state, so fewer slots leave room for a longer context. More open requests than slots are parked in the host archive (`--park`). 3 cards, 32 concurrent requests: 1,331 tok/s total, 1,119 in 2.4.0 with 16 slots (+19 %, a development build of 2.5); 1 and 16 requests and a 32K-token prompt at the same speed; the context stays 262,144 tokens |
| `FLASH_BATCH_ROWS` | `64` | rows of one batched decode step above 16 decoding conversations (32 to 64): 17-32 conversations decode in one launch with one draft each; `32` = the older groups of 16 |
| `FLASH_EC_MARGIN_MB` | `256` | VRAM per card left free next to the expert cache; e.g. `256,2048,256` when GPU1 drives a desktop |
| `FLASH_EC_REFILL` | `1` | KV cache in VRAM: the part of the KV pool a context does not use yet holds expert groups, refilled with the most used experts between decode steps; idle conversations move to the host-RAM archive before a long prompt would push the KV cache into those groups. RULER tasks at 128K on two cards 203 tok/s, 190 in 2.4.0 (+7 %); on three cards +1 %; short work unchanged (a development build of 2.5); see [advanced](advanced.md). `0` = off |
| `FLASH_GRAPH_MB` | `256` | VRAM per card for cached CUDA graphs: 128 MB of it (at most half of `FLASH_EC_MARGIN_MB`) comes out of that margin, the rest is kept on top; `0` = graphs share the margin (1.3.4) |
| `FLASH_PFGRAPH_WINDOW` | `64` | a prompt-shaped graph is captured only when its shape was used within the last N prompt steps, and never evicts a decode graph; `0` = off |
| `FLASH_ATTN_DMIN` | `16` | decode attention of batched steps (more than one wave of blocks): a row uses one key split per N key tiles (at most 8), so short contexts do not pay for 8 splits; `0` = always 8 splits |
| `FLASH_KV` | `vram` | `ram`: KV cache in pinned host RAM |
| `FLASH_KV_RAM_TOKENS` | `1M` | with `FLASH_KV=ram`: KV tokens of all conversations together (`K` / `M` / `G`); the host-RAM plan lowers it when the host is short (at least one window) |
| `QE_KV_BITS` (or `FLASH_KV_BITS`) | `8` | `4`: 4-bit KV cache (opt-in, not lossless against FP8): 7,488 instead of 13,520 bytes per token, about 1.8x the tokens with `FLASH_KV=ram`; see [Host memory](hardware.md#host-memory-flash-next) |
| `QE_KV_ARCHIVE_GB` (or `FLASH_KV_ARCHIVE_GB`) | by host RAM: at least `48` where it fits (50.6 GB on 256 GB; [archive size](advanced.md#archive-default)) | host-RAM archive of conversations; `0` = off, which on Flash-Next also turns off the pinned prompts and prefix reuse across slots, with `FLASH_KV=ram` too; a set value wins over the [host-RAM plan](hardware.md#host-memory-flash-next). The archive's memory is pinned in the background, 1 GB at a time, only while the engine is idle and the host has at least 8 GB to spare above `QE_MEM_MARGIN_GB` (never next to a running step: [#32](https://github.com/bpx03/QEngine/issues/32)); a registration slower than 1 s, which is a sign of host memory pressure, pauses pinning for 30 s, and the pause doubles each time it repeats, up to 8 min. Until the pool has grown, new archive copies use plain memory (slower copies, same result) |
| `FLASH_PREFIX_GB` | `8` (less on smaller machines) | host RAM for pinned system prompts; `0` = off |
| `FLASH_NGRAM_PIN` | set by the host-RAM plan (`1` when it fits) | `1`: pin the n-gram table; `0`: read it through the page cache |
| `FLASH_WEIGHTS_COLD` | `1` | after the load, drop the page cache of the model files the engine no longer reads (all but the n-gram table in page-cache mode); `0` = keep it, and also turns off the load-time drop (`QE_LOAD_DROP`) |
| `FLASH_TP_SPIN_US` | `5000` | µs a tensor-parallel helper thread spins after its last job before it sleeps (an idle server then uses no CPU); `-1` = always spin |
| `FLASH_VRAM_ADAPT` | `1` | Flash-Next: when another process takes GPU memory while serving, move resident expert groups to host memory and back later; `0` off |
| `FLASH_VRAM_LOW_MB` / `FLASH_VRAM_TARGET_MB` | `128` / `256` | free memory per card below which groups move to host memory / up to which they move; they come back as soon as the other processes give the memory back (keeping 16 MB above the low mark free) |
| `FLASH_CTX_FIT` | `1` | Flash-Next: lower the context at start to the largest that fits the smallest card (logged); `0` keeps `--max-ctx` as given |
| `FLASH_PRELOAD` | `1` | Flash-Next: when CUDA was started before the engine (the vision encoder) with lazy module loading, load the engine's kernels at start instead of at their first use; `0` off |
| `QE_RAM_WAIT_S` | `20` | seconds the start waits for free host RAM (MemAvailable) when it is short of the full plan (as long as it rises, or while the previous QEngine server on these cards is still exiting with 1 GB or more on them); `0` plans at once |
| `QE_NO_ROOM_S` | `10` | seconds a queued request that fits nowhere waits with nothing running, then it ends with an error that says why; `0` = no deadline |
| `FLASH_NGRAM_SPIN_MS` | `50` | page-cache mode of the n-gram table: ms the row-copy thread spins after the last request, then it polls every 50 µs (1 ms after a second); `-1` = always spin |
| `QE_HOST_RESERVE_GB` | max(8, 8 % of RAM) | at start only: RAM the plan leaves to the system and the desktop (both models). `QE_MEM_MARGIN_GB` is the one that acts while serving |
| `FLASH_RUN_TIMEOUT_S` | `120` | engine step monitor in seconds; `0` = off |

All of them:

| variable | default | what it does | when to change it |
|---|---|---|---|
| `QE_KV_BITS` / `FLASH_KV_BITS` | `8` | `4`: the 4-bit KV cache (rotated rows, 32 values per fp16 scale, the MTP layer too): 7,488 instead of 13,520 bytes per token, so `FLASH_KV=ram` holds 1.8x the tokens in the same RAM; KL against the FP8 cache 4.95e-2 (FP8 run-to-run 2.52e-2), MTP acceptance about 3 % lower. Disk-cache files of the two formats never mix. `FLASH_ATTN_TC` other than `2`, `FLASH_ATTN_DEC=0` keep FP8 (logged). One report on 4 cards (#25): 83 % of a 1M window filled vs 91 % with FP8; keep FP8 for maximum reach. See [Host memory](hardware.md#host-memory-flash-next). | More conversations or longer contexts in host RAM. |
| `FLASH_KV_CACHE_BLOCKS` | one conversation of the whole context, at most `65536` | With `FLASH_KV=ram`: the VRAM cache of recently used KV blocks (4 positions each), sized to the running conversations: with Qwen4 at 262K up to 1.5 GB per card on two cards and 3 GB on one while long contexts run (Flash-Next: about a fifth more), ~3 MB idle; the unused part is used by the expert cache. Up to 2.7.0 the default was `16384`, and prompts above about 150K tokens on two cards were read several times slower. | Lower it only if decode next to very long contexts matters more than their prefill. |
| `FLASH_EC_RECLAIM_S` | auto | KV cache in VRAM: an idle conversation moves to the host-RAM archive so the expert cache gets its VRAM back; its next turn is restored from host memory (measured: under 0.05 s up to 128K, about 0.1 s at 240K). By default the wait depends on pressure: while the expert cache holds less than 90 % of its slots, another conversation is decoding and the idle conversations are what keeps the cache short, an idle conversation leaves after `FLASH_EC_RECLAIM_FAST_S` seconds, otherwise after 30 s. Setting this variable fixes the wait to that many seconds. Every conversation is treated alike, the main agent thread too: least recently used first. A conversation leaves only through a complete archive write. When the archive is full, under that pressure this move may evict what is older (least recently used first, each loss is logged), never anything newer and never the conversation being moved; when the write still does not fit, the oldest such conversation leaves VRAM anyway, one per check, and if it has no earlier state in the archive it is lost with a log line and recomputed when it returns (any conversation, the main thread too). Without that pressure it evicts nothing and the conversation stays in VRAM. Nothing moves with `FLASH_KV_ARCHIVE_GB=0`. | `0` keeps idle conversations in VRAM. |
| `FLASH_ARCHIVE_GUARD_BOUND` | `1` | host RAM short of the margin: the archive guard evicts at most the shortfall (plus 1 GB) per pressure episode, counting each evicted conversation's own bytes, and waits (up to 30 s) while a slab it could empty is busy; a shortfall of more than half the margin evicts at once within a per-episode cap. Order: rows of conversations still in the RAM pool, then their checkpoints except the last turn end, then the least recently used conversation, pinned prompts last. | `0` evicts until the host is back above the margin |
| `FLASH_ARCHIVE_COMPACT` | `1` | the archive returns memory to the host only as whole free 1 GB slabs: under pressure it moves live entries out of the least used slabs (planned per slab, outside the pool lock) so they can be released, instead of evicting more conversations | `0` off |
| `FLASH_ARCHIVE_COMPACT_MB` | `2048` | copy budget of that compaction per second | |
| `FLASH_EC_RECLAIM_FAST_S` | `2` | The idle wait used while the expert cache is short of slots (see `FLASH_EC_RECLAIM_S`). | A larger value keeps idle conversations in VRAM longer under pressure. |
| `FLASH_EC_RECLAIM_ABOVE_S` | `0.5` | Under the same pressure, an idle conversation that sits above every conversation still generating (for example a finished subagent above the main thread) leaves after this many seconds instead of `FLASH_EC_RECLAIM_FAST_S`, but only through a complete archive write. Its region alone keeps the expert cache out of the VRAM above it. With the KV cache in VRAM, a growing conversation also no longer moves above idle ones: the idle ones move out of its way. | A negative value turns the early move off. `FLASH_EC_RECLAIM_ABOVE_MIN=1` limits it to conversations holding at least 1/16 of the KV pool. |
| `FLASH_EC_RECLAIM_SS` | `1` | When the expert cache reads experts from host memory and an idle conversation holds its sequence slot's recurrent state (about 117 MB on Qwen4), which the cache borrows while the slot is empty: while another conversation decodes, the idle one moves to the archive after `FLASH_EC_RECLAIM_SS_S` seconds and its state memory goes back to the cache, one conversation per second at most. It only shortens the wait: a conversation leaves VRAM only with a complete archive copy, and no other archived conversation is evicted for it. Before, one-at-a-time traffic that kept starting new conversations held every slot's state for 30 s and decoded slower. | `0` turns this off (idle conversations then wait 30 s unless the KV pool is short). |
| `FLASH_EC_RECLAIM_SS_S` | `10` | The idle wait of the rule above, in seconds. The default keeps an agent's conversation in VRAM through tool calls of up to about 10 s, so its next turn needs no restore. | Values of 30 or more turn the shorter wait off. |
| `FLASH_EC_REFILL` | `1` | KV cache in VRAM: memory a conversation's KV cache does not use yet holds expert groups (the expert cache). Three additions keep that memory useful. (1) When a growing context takes cache slots back, their expert groups move to empty slots on the card instead of being dropped. (2) Empty slots are filled with the most used experts right away, between decode steps (during a prompt's prefill, or when a conversation leaves VRAM), instead of one by one as decoding misses them. (3) When a new prompt would push the KV cache far into the expert cache (by at least 1/16 of the KV pool) and the cache would then run short, idle conversations move to the host-RAM archive first, least recently used first, only with a complete archive copy or a write no larger than the prompt itself. One RTX 3090, RULER tasks (a development build of 2.5): 128K +13 %, 32K +5 %, no expert-cache misses during decode; a 254K prompt, short tasks, 4 conversations at once and two cards within ±3 %; output unchanged. These numbers compare the switch on and off. Flash-Next, on two cards 2.5.0 against 2.4.0: RULER tasks at 128K 203 instead of 190 tok/s (+7 %), at 32K 184 instead of 177 (+4 %); on three cards the switch gives +1 % at 128K; one and four conversations and a 32K prompt within ±0.3 %; output unchanged. Not with the disk tier or the pipeline modes. | `0`: the 2.4 behaviour. |
| `FLASH_EC_REFILL_MB`, `FLASH_EC_REFILL_GAP_MB`, `FLASH_EC_REFILL_QUIET_MS` | `64`, `256`, `100` | With `FLASH_EC_REFILL`: the most expert-group bytes filled into empty slots per prefill step, and when a conversation leaves VRAM or a prompt's KV room is set up; no filling within `FLASH_EC_REFILL_QUIET_MS` milliseconds of a decode step, so it never slows another user's reply or a short prompt that arrives while one decodes. | Lower the first two only if a prompt's prefill shares the host link with something else that matters more. |
| `FLASH_SLOT_LOG` | `0` | `1` logs KV cache events on stderr: each request's start (tokens reused and from where), archive writes, slot moves, evictions, pauses and resumes. | Set it to see why a conversation left VRAM or was recomputed, or to attach to a bug report. |
| `--burst-wait` (server) | `5` | ms: on an idle server the first request waits until none has arrived for this long (at most 30 ms), so a burst of requests shares one prefill batch. | `0` starts at once. |
| `FLASH_KV_RAM_LAZY` | `0` | With `FLASH_KV=ram`: `0` pins the whole host-RAM pool at start; `1` pins it in 443 MB slabs per card as the conversations grow (only on GPUs that can use registered host memory directly; otherwise the pool is pinned at start). | `1` if the pinned RAM should grow only with use. With `1` one full conversation window is pinned from the start and never given back, so a conversation of the full `--max-ctx` always fits; more conversations get room while the host can still pin it (otherwise they wait, or idle ones leave the pool, as with a full pool). The server's "KV pool" (start-up `context:` line, the no-room error) then means what is pinned plus what the host can still pin. |
| `FLASH_KV_RAM_HEADROOM` | `0.75` | With `FLASH_KV=ram`: the share (0.05 to 1) of the host RAM free above the margin (`MemAvailable` minus `QE_MEM_MARGIN_GB`, read once when the pool is sized) that the pool may take, with `FLASH_KV_RAM_LAZY=1` as well. A larger `FLASH_KV_RAM_TOKENS` is capped with a log line. | Towards `1` on a host with much RAM, where a quarter of the free memory is more than the archive, the pinned prefixes and the page cache need (on a 1 TB host the default keeps about 240 GB out of the pool). The `host RAM plan` line at start shows the archive and prefix budgets that still fit next to the pool; `1` takes the pool as the host RAM plan fits it and leaves nothing for what is pinned after it: with a `FLASH_KV_RAM_TOKENS` larger than the host holds, the start can then end with `not enough host RAM`, where the default caps the pool. Set the tokens to what fits. |
| `FLASH_MAX_PREFILLS` | `8` | Prompts that may be in the prefill at the same time. While several are waiting, they share prefill batches (the expert weights are read once for all of them). | Rarely; lower it to limit how many requests start prefilling together. |
| `FLASH_PF_MULTI` | `1` | Several waiting prompts share one prefill batch. `0`: one prompt per prefill batch, as before 1.3.1. | `0` only to rule the feature out while debugging. |
| `FLASH_PF_STAGE_SKIP` | `1` | A large prefill batch copies only the host-backed expert groups that have no live copy in the expert cache; the others are read from their cache slot (same weights: identical results). Such batches run without a CUDA graph. With the KV cache in RAM at 1M on 3 cards a 4096-row pass staged 5.6 instead of 11.2 GB: 620 -> 530 ms, a 31K prompt 5.3 -> 4.2 s; KV in VRAM 31K 4.6 -> 4.0 s. | `0` stages every host-backed group again (graph replays). |
| `FLASH_PF_STAGE_XMB` | `1024` (`2048` on `FLASH_PAR=pp` stages) | Size cap (MB per card) of the ring that stages host-backed expert groups for large prefill batches. The part above 512 MB is lent to the expert cache between large prefill batches and taken back for each one. It matters on 2 cards, where about half of the expert groups live in host RAM; on 3 cards 512 MB already hold a layer. | `0` restores the fixed 512 MB ring (to rule it out while debugging); otherwise leave it. |
| `FLASH_PF_STAGE_MIN` | `1024` with peer access when the staging ring holds a whole layer's host-backed expert groups (3 cards), else `2048` | Prefill batches of at least this many rows (and at least two 512-row chunks) copy their host-backed expert groups into the staging ring beside the compute; shorter ones read them straight from host RAM inside the MoE kernels. On 3 cards with peer access, appends of 1,024-2,047 tokens to a long conversation (the agent case) now stage: a 1,024-token turn on a 90K conversation 193-229 -> 179-181 ms to the first token, on 16K about 3 % faster, same output. Without peer access, or on 2 cards where the ring does not hold a layer, staging these batches is slower, so they keep `2048`. | `2048` restores the earlier threshold. |
| `FLASH_NGRAM` | auto | n-gram embedding table: `int8` when `ngram_int8.safetensors` exists in the model directory, else a low-bit copy (`q6`, `q5`, `q4g32`) when one is the only table there, else `bf16`. | `q6` uses the 6-bit copy (39.0 GB pinned instead of 51.8 GB, same quality within noise; see [Low-bit n-gram table](#low-bit-n-gram-table)). `bf16` forces the BF16 table (needs the original shard and 102 GB of pinned RAM). |
| `FLASH_NGRAM_PIN` | set by the host-RAM plan (`1` when the table fits) | `0`: disk mode, the quantized n-gram table (INT8 or a low-bit copy) is read through the file mapping instead of being pinned; `1`: pinned even if the plan says it does not fit (see [Host memory](hardware.md#host-memory-flash-next); measurements under [Disk mode](#disk-mode-for-the-n-gram-table)). | Leave unset: the start-up picks it from the RAM. |
| `QE_NUMA` | unset | Machines with several NUMA nodes (both models): the nodes of the pinned host buffers (n-gram table, host-backed experts, staging buffers), e.g. `0,1,2,3`; several nodes interleave the pages, one prefers it. Unset: each card's node from sysfs, and when sysfs does not know it (`numa_node` -1, `GPU NUMA ID: N/A` in `nvidia-smi topo -m`, seen on Threadripper Pro boards set to several nodes) the pages are interleaved over all nodes, logged once at start. No effect on a single-node machine. | Set it to keep the buffers on chosen nodes. |
| `FLASH_WEIGHTS_COLD` | `1` | After the load, the engine drops the page cache of the model files it no longer reads: every weight file, and the n-gram table file too when the table is pinned. In disk mode the table's file is kept, so the weights' page cache (about 70 GB, read last) no longer pushes the table out. The mappings stay valid; nothing reads them during serving. | `0` keeps the page cache (only to rule it out); it also turns off the load-time drop (`QE_LOAD_DROP`). |
| `FLASH_TP_SPIN_US` | `5000` | Tensor parallel: µs a helper thread (one per card after the first) spins after its last job before it sleeps until the next one. The jobs of a decode step and consecutive steps come within this window, so serving speed is unchanged, and an idle server uses no CPU (1.3.4.2 and earlier: one core per helper). | `-1` spins all the time (the old behaviour). |
| `FLASH_NGRAM_SPIN_MS` | `50` | Disk mode: ms the row-copy thread of each card spins after the last request; then it only polls, every 50 µs during the first second and every 1 ms after, so an idle server costs almost no CPU (1.3.4.2 and earlier: about a third of a core per card). The first decode step after a pause waits at most one poll. | `-1` spins all the time; `0` polls at every step (slower). |
| `FLASH_LOOKUP` | `1` | Lookup drafts: when the recent tokens repeat an earlier part of the conversation, drafts are copied from there. | `0` turns them off (with `FLASH_DETERMINISTIC=1` for reproducible runs). |
| `FLASH_PP_LOOKUP` | `0` | With `FLASH_PAR=pp`: `1` keeps batched lookup drafts on the pipeline stages (without it they are off, as before). The drafts ride the persistent pipeline; the per-slot histories are kept on every stage. | Rows longer than `k + 1` also need `FLASH_BLK_HI` above 0 (default 12); `--mtp-k` above 0. |
| `FLASH_BLK_HI` / `FLASH_BLK_LMAX` | `12` / `8` | Batched steps: a conversation whose reply copies at least 12 tokens from its context (file edits, quoted code) gets up to 8 lookup drafts (more rows than the other conversations) in its next batched step. The drafts are verified, so the output is the same. Flash-Next, 2 cards, 4 agents with 64K-token contexts sending edit-shaped follow-ups: 256 tok/s total in 2.5.0, 238 in 2.4.0 (+8 %); 4 short requests at once stay level. | `FLASH_BLK_HI=0` turns it off. |
| `FLASH_CORPUS` | `1048576`; `0` with `FLASH_PAR=pp` | Flash-Next and Qwen4: the engine keeps the tokens of the replies it wrote last (4 bytes each, in the memory of every card) and copies drafts from them when a new conversation asks for something similar. Qwen4 on two RTX 3090, code asked for again with one change: 735 instead of 710 tok/s; the same request again: 811 instead of 716 (Flash-Next on three cards: 763 instead of 484). Other texts, and four requests at once, stay the same, and so does the output. Nothing is written to disk. | `0` turns it off (up to 2.7.0 the default). With `FLASH_PAR=pp` it needs `FLASH_PP_LOOKUP=1` too. |
| `FLASH_CORPUS_SCAN` | `2097152` | Corpus ring positions the batched lookup scans per step (the newest ones, ending at the latest reply, also after the ring wraps); `0` scans the whole ring. | A smaller window costs less per step. |
| `FLASH_CORPUS_MIN` | `12` | Shortest corpus match the batched lookup uses. | |
| `FLASH_LK_STATS` | `0` | `1`: log lookup counters (share of lookup steps, accept rate, rows per step, corpus picks, history uploads) every `FLASH_LK_STATS_EVERY` steps (default 256). | Pipeline batched path. |
| `FLASH_PP_LK_CTX` | `0` | With `FLASH_PP_LOOKUP=1`: how many trailing tokens of a slot's history the stages keep; `0` keeps all of them. | |
| `FLASH_PREFIX_GB` | `8` | Host RAM for pinned system prompts: the KV and state at the end of each agent kind's system prompt (and tools) are kept outside the conversation archive, so a new agent of that kind starts after its system prompt even when the archive is full (a 20K-token system prompt takes about 0.4 GB). Used only as prefixes appear; the least recently used one gives way when it is full. Needs the archive (`FLASH_KV_ARCHIVE_GB` > 0). | Lower it on a machine short of RAM; `0` turns it off. |
| `FLASH_ARCHIVE_MIN_TOKENS` | `0` | Flash-Next and Qwen4: an idle conversation with fewer tokens than this behind its pinned system prompt (`FLASH_PREFIX_GB`) is not written to the host-RAM archive; its next turn starts from the system prompt. Paused conversations are always kept. `0`: every conversation is kept. | Many short requests beside a few long conversations: e.g. `4096`, so the short ones do not push the long ones out. |
| `FLASH_CKPT` | `8192` | With the host archive on: a prompt keeps the recurrent state every this many tokens along it (periodic checkpoints), so a later prompt that diverges inside it resumes from the nearest one. Divergence points, prompt ends and the other kinds below stay. | `0` (or a negative value): no periodic checkpoints. |
| `FLASH_CKPT_MIN` | `512` | A conversation gets a checkpoint where it diverges from a cached one at least this many tokens in (prefix reuse across conversations). A turn that resumes from a cached point gets no periodic checkpoint within this many tokens after it, so a short append is not split into a few-token batch plus the rest (`FLASH_CKPT_NEAR=1`: the old checkpoints). | Rarely. |
| `FLASH_CKPT_PE` | `1` | Every prompt keeps the state at its own end (no extra prefill batch: it is the state the prefill ends with). An agent client that sends back another text for the reply, or drops its reasoning, resumes its next turn there instead of recomputing the last turn (agent replay: about a third of the prefill work before). One such state per conversation, the latest. Costs about 2 ms per prompt on 3 cards. | `0` turns it off (the old resume points). |
| `FLASH_CKPT_KEEP` | `3` | Recurrent states a conversation keeps (about 0.12 GB of host RAM each): its system end, its latest prompt end, and the newest other one (a periodic one, a divergence point, a turn end, or the last row of a long prompt for an identical retry). With many agents the host archive then holds more conversations (64 agents of ~11K tokens: none lost in the 48 GB archive; with 6 it lost live ones). | `6` (the old value) keeps more restore points far back in long conversations, at more host RAM per conversation. |
| `FLASH_CKPT_TAIL` | `2` | Recurrent states at the starts of a prompt's last N messages (the `<|im_start|>` role marker; not the generation prompt; only when the message starts more than `FLASH_CKPT_MIN` tokens after the point the prompt resumed from, so an append-only agent loop plans none). They have their own quota (the newest N per conversation, about 0.12 GB of host RAM each, outside `FLASH_CKPT_KEEP`). A client that changes or drops its last message(s) on the next request (a trailing runtime-context message, reasoning left out of the last reply) resumes there instead of the end of the system prompt (125K conversation: 15.5 s -> 0.5 s per turn). Each planned state costs one extra prefill pass (about 50-80 ms). | `0`: off. |
| `FLASH_CKPT_TAIL_SNAP` | `0` | Cards with more than 10 GB of host-backed experts (2 cards, TP or the pipelined prefill), where every prefill batch copies those experts again: `1` plans the `FLASH_CKPT_TAIL` states there too, each cutting the prompt like the system end (67K conversation on 2 cards: a tail turn 10.3 s -> 0.95 s; a cold multi-message prompt 10.9 -> 11.6 s). Off by default there; 3 cards plan them always. | `1`: on, for clients that change the prompt tail. |
| `FLASH_CKPT_FP16` | `0` | Qwen4-35B-A3B: `1` stores the states kept inside a prompt (system end, message starts, periodic ones, prompt end) with fp16 recurrent state and without the drafter's context, so more conversations fit the host archive. Measured on one card, 48 GB archive, conversations that fit with `0` / `1`: 1K tokens 308 / 403, 8K 146 / 196, 32K 68 / 84, 128K 25 / 27 (2 and 3 cards: within 2 %). The price: a reply that starts from a cached prompt can differ slightly from the same reply without the cache. Finished turns and parked replies stay exact with both. States saved to the disk cache with one setting are used with the other too. Where it does nothing (Flash-Next by default, `FLASH_PAR=pp`, archive off) the start log says so. | `1` with many conversations or little RAM: a machine with 32 GB gets an archive of about 0.6 GB on one card by default (calculated), which holds one conversation of 32K tokens with `1` and none with `0`. |
| `FLASH_START_SLOW_MS` | `200` | A request start (slot, cached prefix copy or restore) that takes at least this long prints one log line with its phases. | `0` turns the line off. |
| `FLASH_DETERMINISTIC` | `0` | `1`: fixed-order reductions in prefill, so a run repeats exactly. Slower. | For reproducible runs of one conversation, together with `FLASH_LOOKUP=0`. |
| `FLASH_ATTN_CHUNK` | `0` | `1`: the same request gives the same text whatever shares a step and whatever state the machine is in (Flash-Next). On Qwen4-35B-A3B this flag alone does not guarantee it: a reply can still change when it shares steps with a conversation that repeats itself (that one gets long lookup drafts), or differ from the same request running alone; add `FLASH_STATE16=0 FLASH_BLK_HI=0` there (measured on one card). By default the text can differ between runs at near-ties; I measured no sign of lower quality from that, and the KL numbers under [Quality](benchmarks.md#quality) are taken at the default. It does not improve KL. Cost, measured on one build (3 cards): 8 agents at once -8.6 % (2 runs each), a burst of 8 short prompts about +125 ms to the first token, because they are prefilled one after another, and -2.3 % on 8 short concurrent sequences with no server. | `1` when you compare runs, reproduce a report or run tests. |
| `FLASH_PF_SP_MIN` | `80` with peer access, `513` without | A prompt prefilled on its own uses the sequence-parallel path (the one shared prefill batches use) from this many tokens per batch; with peer access it is faster from about 80 tokens (200 tokens: 57 vs 64 ms, 500 tokens: 94 vs 115 ms on 3 cards). Without peer access the exchanges cost more and the other path wins (96 tokens: 40 vs 46 ms), so `513`, one more than a prefill batch, keeps it off. | `513` restores the earlier choice with peer access. |
| `FLASH_DEC_INV` | `1` | Decode and verify steps of more than 8 rows (lookup drafts) use the same attention kernel and exchange as shorter steps, so a row's result does not depend on how many rows share the step; no cost measured. | `0` restores the earlier kernels, which changes the output against the default; only to compare with an older build. |
| `FLASH_PF_MULTI_MIN` | `0` (`FLASH_PF_SP_MIN` with `FLASH_ATTN_CHUNK=1`) | Prompt pieces shorter than this are prefilled on their own instead of sharing a prefill batch. | Follows `FLASH_ATTN_CHUNK`; rarely by hand. |
| `FLASH_GUARD` | `1` | Output-head guard: a request whose forward produced non-finite values fails with an error instead of emitting tokens. `2` only logs, `3` stops at the first fault (debugging), `0` = off. | Rarely. |
| `FLASH_NF_SITES` | `0` | debug (Qwen4 / Flash-Next): `1` checks the decode buffers layer by layer and prints one `[flash] NF-SITE` line with the first layer and site that turned non-finite, also when the guard does not fire; costs decode speed (about 8 % on one card) |
| `FLASH_LP_CHECK` | `0` | debug: `1` keeps the full logit rows of batched `logprobs` replies and checks the GPU reduction against them |
| `FLASH_OOM_RESERVE_MB` | `64` | Emergency VRAM per card, given up before a step runs without a CUDA graph; taken back once there is clearly room. | `0` = off. |
| `FLASH_PIN_VRAM_MB_PER_GB` | `2` | VRAM per GB of host memory registered after start (archive, pinned prompts), kept out of the expert cache (the driver maps registered host memory with 2 MB of GPU page tables per GB on every card). | `0` = the pre-1.3.3 budget. |
| `FLASH_PIN_THP` | `0` | Host memory the engine pins at start (the host-backed expert groups and the model files it copies) uses 4 KB pages. `1` asks for 2 MB pages: on a host whose RAM is fragmented (a large page cache, a big pinned `FLASH_KV=ram` pool) each page fault then compacts memory first, which slowed the expert load from about 40 s to over 3 minutes here (1.3.5.8 and earlier used 2 MB pages for the expert groups). | Rarely; only to compare with an older build. |
| `QE_ARCHIVE_THP` | `1` | The 27B's host archive pool (idle conversations kept in RAM) asks for 2 MB pages on its slabs before they are registered with the driver. With 4 KB pages the registration covers millions of pages and every decode step got about 1.5 ms slower. `0` uses 4 KB pages. Unlike `FLASH_PIN_THP`, the default is on: the archive is filled in the background after start, so a fragmented host costs load time there, not decode speed. | Rarely; only to compare page sizes. |
| `FLASH_ARCHIVE_THP` | `1` | The same for Flash-Next's host archive pool (`FLASH_KV_ARCHIVE_GB`). `0` uses 4 KB pages. | Rarely; only to compare page sizes. |
| `FLASH_CE_PREWAIT` | `1` | With `FLASH_COMM=ce`: one GPU block waits for the other cards' attention data before the kernel that uses it, only where a kernel runs next to the transfers; `2` = always. | `0` only for debugging. |
| `FLASH_QPF_CE` | `1` | With `FLASH_COMM=ce` (or `auto` picking the copy engine): prompt rows with block selection use the same attention kernel as on the P2P and host-staged paths, so the choice of transport does not change the output; same prefill speed. `0` restores the per-row kernel of earlier releases, which gives other values for long prompts over the copy engine. | `0` only for debugging. |
| `QE_AR_SPLIT` | `1` | Decode all-reduces without a fused norm (Flash-Next) spread each row over several 128-thread blocks, so more SMs send and poll; same results. | `0` restores one block per row (only for debugging). |
| `QE_AG_LL` | `1` | With peer access (both models): the small all-gathers of each decode step (argmax, top-k, lookup agreement) go GPU to GPU as tagged words instead of through host memory; same results. | `0` restores the host-memory path (only for debugging). |
| `QE_SAMPLE_PAR` | `1` | Sampled replies (both models): the verify rows of a speculative step are sampled in parallel, one GPU block per row (27B acceptance: one warp per row), instead of one after another; the emitted tokens are the same. With a presence or frequency penalty (the non-thinking default is presence 1.5) Flash-Next decodes about 13 % faster at 8 concurrent replies, and the 27B's per-step acceptance drops from about 0.28 ms to 0.01 ms. | `0` restores the serial sampling (only for debugging). |
| `FLASH_QX16_DEC` | `1` | Decode and MTP steps send the attention queries to the other cards as fp16 (the values the attention kernel uses anyway, so results are identical); half the bytes. | `0` sends fp32 (only for debugging). |
| `FLASH_VRAM_CHECK_MS` | `200` | How often a running server looks at the cards' free memory, to react when another program takes VRAM. | Rarely. |
| `FLASH_VRAM_LOW_MB` / `FLASH_VRAM_TARGET_MB` | `128` / `256` | Free memory per card below which resident expert groups move to host memory / up to which they move. They come back as soon as the other programs give the memory back (keeping 16 MB above the low mark free). | When another program on the cards needs more headroom. |
| `FLASH_VRAM_CHUNK_MB` | `32` | Resident expert groups are held in chunks of this size, so they can move to host memory and back at the same address when another program takes VRAM. | Rarely. |
| `FLASH_VRAM_STEP_MB` | `256` | The most memory one such move handles at a time, which bounds the host time per step. | Rarely. |
| `FLASH_VMM_FALLBACK` | `1` | Flash-Next and Qwen4: where a normal allocation fails although the card has free memory (with P2P some cards let the others map only part of it, e.g. about 10.5 GB of a 20 GB RTX 3080), weights and expert buffers get memory mapped for their own card alone (since 2.7.1). The K/V cache still needs the shared part, so Qwen4 on two such cards may not start with its default pool. | `0` turns it off, to compare. |
| `FLASH_ATTN_DMIN` | `16` | Decode attention of batched steps (launches of more than one wave of blocks): a row uses one key split per this many key tiles (at most 8 splits), so short contexts do not pay for 8 splits. Single-conversation steps keep every split. | `0`: always 8 splits. |
| `FLASH_K0_SINGLE` | `0` | Without drafts (`--mtp-k 0`), several conversations decode in one batched step. `1` steps each conversation on its own, as before 1.7.0, which is slower (1.7.0 release, Qwen4-35B-A3B on one card, 4 conversations: 156 tok/s stepped one by one vs 481 tok/s batched). Also Qwen4-35B-A3B. | Only to compare with an older build. |
| `FLASH_PRELOAD` | `1` | When CUDA was started before the engine (the vision encoder) with lazy module loading, the engine's kernels are loaded at start instead of at their first use. | `0`: off. |
| `FLASH_IDX_TC` | `1` | Prefill block scores of the attention index on tensor cores. `0`: the older fp32 kernel, which is slower. | `0` only to rule the feature out while debugging. |
| `FLASH_IDX_TILE_DEC` | `1` | Decode and verify steps (2-8 rows of one conversation) score the attention index in one tile kernel that reads the index keys once per step instead of once per row; same scores. Also Qwen4-35B-A3B. | `0` only to rule the feature out while debugging. |
| `FLASH_RQ_TA` | `0` | Weight-block width of the DeltaNet projection kernel: `0` picks one per shape; `2`, `3` or `4` forces it. Results are bit-identical for every width. | Only for kernel measurements. |
| `FLASH_MOE_WIN` | `1` | Large prefill batches sum the expert outputs in order, in windows. `0`: the older unordered sums, whose output can differ from run to run. | `0` only to rule the feature out while debugging. |
| `FLASH_HCD_KS` | `2` | Key split of the prefill's hyper-connection down step. `2` keeps greedy output the same across server restarts; `4` is the older split, whose output can differ from run to run. On a 2-card Qwen4-35B-A3B server, `4` also turns D3 off (plain TP2 prefill; a startup line says so). | `4` only to rule the feature out while debugging. |
| `FLASH_MOE_DN_PK` | `1` | Prefill expert down kernel with paired stores and three blocks per SM, bit-identical to the older kernel and about 10 % faster. `0`: the older kernel. | `0` only to rule the feature out while debugging. |
| `FLASH_PF_CACHEPREF` | `1` | Prefill passes ask the GPU for the shared-memory-heavy L1 configuration, so the compute and communication kernels of a pass share one SM configuration (about 1.5 % faster prefill); decode keeps the driver default. Skipped on pipeline stage workers and when several workers share a card. `0`: off. | `0` only to rule the feature out while debugging. |
| `FLASH_PF_CARVE` | `100` | Shared-memory carveout (percent) on every kernel of the prefill CUDA graphs, for the same reason. `-1`: off. | `-1` only to rule the feature out while debugging. |
| `FLASH_MTPB_KV` | `1` | With MTP drafts on, prefill batches that do not end the prompt fill only the draft layer's attention cache instead of running the whole draft layer; the output is the same. `0`: the whole draft layer in every batch. | `0` only to rule the feature out while debugging. |
| `FLASH_MTP_1ROW` | `1` | With MTP drafts on, the batch that ends a prompt longer than 512 tokens fills the draft layer's attention cache for all its rows but runs the rest of the draft layer only for the last row, the one that makes the first draft (about 3 % faster time to first token at 4K); the output is the same. `0`: the whole draft layer for every row. | `0` only to rule the feature out while debugging. |
| `FLASH_EC_SCAN_FULL` | `0` | Expert cache: before each decode step the engine picks the groups to copy into VRAM and their victims in one pass over the cache slots (same choice as before, less host time between steps). `1`: the older full lists. | `1` only to rule the feature out while debugging. |
| `FLASH_SS_LEND` | `1` | Expert cache: a conversation slot that holds no conversation (of the `FLASH_MAX_SEQS` slots) lends its recurrent-state memory (about 69 MB per slot and card on 3 cards) to the expert cache; the slot takes it back, zeroed, when a conversation starts in it. Fewer expert groups are read from host RAM while fewer conversations run than there are slots (measured, 3 cards, short context: 8 concurrent sequences 25.6 -> 23.9 ms per decode step, 4 sequences 17.5 -> 16.5 ms, one 9.49 -> 9.31 ms), with the same output. Off in `FLASH_PAR=pp` / `pptp`. | `0` turns the lending off (only for debugging). |
| `FLASH_DYN_SLOTS` | `1` | Qwen4 / Flash-Next: dynamic conversation slots. `FLASH_MAX_SEQS` is the most conversations held at once. A new conversation takes a fresh slot only while the expert cache has room to spare, while every resident conversation is busy, or while the idle ones are likely to come back soon. Otherwise it takes the slot of an idle one-shot conversation, which moves to the host-RAM archive. This happens only when that conversation fits in the archive without pushing anything else out and the archive keeps room after it; with the archive off or nearly full, the new conversation takes a fresh slot as in 2.0, so no conversation is lost. This keeps the lent slot memory in the expert cache (measured on a 16 GB card: cache slots after 16 one-shot chats 11,327 instead of 9,618, decode +3 %). `/props` shows `slots_active` and `slots_peak`. Not in `FLASH_PAR=pp` / `pptp` (no lending there). | `0` = 2.0's order (a never-used slot first). |
| `FLASH_DYN_WARM_S` | `10` | How long an idle conversation counts as likely to come back (it had two or more requests, or holds `FLASH_DYN_WARM_TOKENS` tokens). While it does, a new conversation takes a fresh slot instead of its slot. The default is `FLASH_EC_RECLAIM_SS_S`, so an agent's conversation stays in VRAM through tool calls. | `0`: idle conversations always give up their slot. |
| `FLASH_DYN_WARM_TOKENS` | `4096` | Context length from which a one-request idle conversation already counts as likely to come back. | |
| `FLASH_DYN_PREARCHIVE` | `1` | Qwen4 / Flash-Next: while the expert cache is short, the idle conversation whose slot the next new conversation would take is copied to the archive in idle time (it stays in VRAM), so the new request does not wait for that copy. The copy is made in small pieces between decode steps, and a long conversation (`FLASH_DYN_WARM_TOKENS` or more) is copied from half of `FLASH_DYN_WARM_S` on, so it is in the archive by the time it can give up its slot. | `0`: the copy is made when the slot is taken. |
| `FLASH_DYN_PREARCHIVE_MB`, `FLASH_DYN_PREARCHIVE_MS` | `32`, `30` | Size of one piece of that idle-time copy per GPU, and the shortest time between two pieces. A decode step or a new request waits for at most one piece. | |
| `FLASH_DYN_WRITE_MB` | `256` | Qwen4 / Flash-Next: the largest archive copy (MB per GPU) a new request waits for when it takes an idle conversation's slot. A larger idle conversation keeps its slot for now: the new conversation takes a fresh slot, and the idle one moves to the archive in idle time. | A negative value: no limit; `0`: only conversations already copied in idle time give up their slot. |
| `FLASH_DYN_KVRAM` | `1` | With `FLASH_KV=ram`: dynamic slots work the same way, and an idle conversation also gives its slot memory back to the expert cache after `FLASH_EC_RECLAIM_SS_S` seconds (10) while the cache is short and another conversation decodes, one per second at most, only with a complete archive copy (measured on a 16 GB card: decode +9-11 % after 16 one-shot chats; one 8 GB card +13 %). | `0`: with KV in RAM, idle conversations keep their slot below the max, as in 2.0. Also off with `FLASH_DYN_SLOTS=0`. |
| `FLASH_SLOT_LAZY` | `1` | Qwen4 / Flash-Next on Linux: lazy slot memory. With `1` the slots beyond the first get only reserved address space at start and their state memory (about 117 MB per slot on Qwen4) the first time they are used, taken from the coldest expert groups held in VRAM; the start-up fit then counts one slot's state instead of every slot's. `1` does this only where it buys context: one card in small-VRAM mode (`FLASH_SMALL_VRAM`) whose context with every slot's state would be shorter, in practice an 8 GB card (57,344 tokens instead of 40,960 at a max of 4, and a max of 16 starts too; one conversation decodes about 3 % slower there because the larger KV cache leaves less room for experts, 76.4 vs 78.6 tok/s, while 4 at once are faster, 113.6 vs 106.9 tok/s, a development build of 2.1). Elsewhere every slot's memory is allocated at start and lent to the expert cache, which measured faster. A slot that cannot get its memory on every card takes an idle conversation's slot or waits in the queue; nothing fails. The start-up lines say `dynamic slots: lazy slot memory: context ... instead of ...` and `lazy: only reserved until a slot is first used`. Never in `FLASH_PAR=pp` / `pptp`, with `FLASH_VRAM_ADAPT=0`, or on a driver without the needed virtual-memory support. Off on Windows (it needs host-NUMA virtual memory, as far as I know a Linux driver feature): every slot's memory is allocated at start, and in small-VRAM mode the log says so once. | `0`: every slot's memory at start (2.0's fit: 40,960 tokens on 8 GB at a max of 4). `2`: always, wherever it can run (slower on larger cards: measured on 12 GB, 1 card 24 GB and 2 cards). |
| `FLASH_SLOT_MAP_RETRY_S` | `2` | With lazy slot memory: after a slot could not get its memory, it is not tried again for this many seconds (the new conversations take idle slots or wait meanwhile). | |
| `FLASH_SS_SEED` | `1` | Qwen4 / Flash-Next: the state memory that unused slots lend to the expert cache is filled at start with the most used expert groups (from the router statistics), like the rest of the cache. Before, it started empty and filled during the first request (12 GB card, 16 slots, first request after the start: 149.0 instead of 135.2 tok/s; later requests unchanged). | `0`: the lent memory starts empty. |
| `FLASH_ROUTER_KS`, `FLASH_DNAB_KS` | `2`, `4` | Flash-Next batched decode steps of 17 to 32 rows with at least two conversations: the router and the DeltaNet a/b projections split their inner dimension over 2 / 4 blocks per output tile, so more SMs work on these small matrices (8 concurrent sequences: 24.3 -> 23.6 ms per decode step). The sums run in another order; next-token KL against BF16 stayed level (0.113 vs 0.114). Off in the `FLASH_ATTN_CHUNK=1` mode. | `1` turns a split off. |
| `FLASH_JOBS_NB` | `16` | Flash-Next batched decode steps (more than 8 rows): the per-layer list of expert jobs is built on this many thread blocks instead of one. The list is the same, so results are bit-identical; the job builder takes 8.1 -> 5.9 us per layer at 8 concurrent sequences. | `1`: the one-block builder. |
| `FLASH_BLOOKAHEAD` | `1` | Flash-Next batched decode: after a step of every decoding conversation, the next step for the same conversations is queued before the tokens go back to the server, so the GPUs run it while the server handles the tokens (as the single-conversation lookahead does). Not after an end token, at a reply's token limit, after a step in which a stop string may begin (a reply with stop sequences keeps it on all other steps), while a prompt is being prefilled, or with a grammar-constrained reply. Output is the same. | `0`: no batched lookahead. |
| `FLASH_QX16_B` | `1` | Flash-Next batched decode: the attention query rows go to the other cards as fp16 (the values the attention converts them to anyway), half the bytes of fp32. Results are bit-identical. | `0`: fp32 query rows. |
| `FLASH_QX_SIDE_B` | `1` | Flash-Next batched decode: the attention query exchange runs on a side stream beside the block-selection kernels instead of before them. Results are bit-identical. | `0`: on the main stream. |
| `FLASH_EC_LATE` | `1` | Flash-Next batched decode: the expert-cache admissions (which host-resident expert groups to copy to the GPU) are decided after the step is launched, so the GPUs do not wait for that host work. Only what is cached changes, not the results. | `0`: decided before the launch. |
| `FLASH_HCL2B` | `1` | Flash-Next batched decode (more than 8 rows): the next hyper-connection read's weights are prefetched into L2 while the all-reduce runs. Results are bit-identical. | `0`: no prefetch in batched steps. |
| `FLASH_PF_TAIL_MERGE` | `1` | Prefill: when a batch's last 512-row chunk is very small (32 rows or fewer), its rows are grouped with the chunk before for the cross-card collectives, so the batch keeps the fast sequence-parallel path (a 4,097-token prompt about 35 % faster, same output). The same rule applies to batches shared by several prompts, which no longer fall back to one batch per prompt when the last piece is tiny (2 cards: about 11 % faster on such bursts). `0`: the older grouping. | `0` only to rule the feature out while debugging. |
| `FLASH_PF_AHEAD` | `1` | Prefill: the next batch's n-gram input rows are built on a helper thread while the current batch runs on the GPUs, in pinned memory the cards copy from directly; the GPUs no longer wait about 8 ms for the host between batches (time to first token 1-2 % lower at 8K-90K, same output). `0`: rows built between batches as before. | `0` only to rule the feature out while debugging. |
| `FLASH_MTP_CONF` | `1` | One conversation decoding alone: the number of MTP drafts per step follows the draft head's confidence: at least `FLASH_MTP_CONF_KMIN` (`3`), more while the product of its top-1 probabilities stays at or above `FLASH_MTP_TAU` (`0.60`), at most `FLASH_MTP_CONF_KMAX` (`5`). Faster single-stream replies; batched steps are unchanged. Greedy text can differ at near-ties, because the verify width changes. Off in `FLASH_PAR=pp`, and off by itself (one log line) when the tensor-parallel cards differ in compute capability. It starts from the count the request asks for (`--mtp-k`, capped by `FLASH_MTP_K`): one above 5 drops to at most 5 after the first step, one below `FLASH_MTP_CONF_KMIN` keeps a fixed number. | `0`: a fixed number of drafts per step, as in 1.3.5.9: the count the caller asks for (`--mtp-k` on the server, capped by `FLASH_MTP_K`; `--k` on `flash_run`, without a cap). |
| `FLASH_MTP_K` | `3` | Server, also Qwen4-35B-A3B: the most MTP drafts per step a request gets when it asks for more. It is a cap, not the count: the count is `--mtp-k` (default Flash-Next `3`, Qwen4-35B-A3B `2`), so a larger `FLASH_MTP_K` alone adds no drafts and a smaller one lowers the count. At most 16; `0`: no drafts at all, as `--mtp-k 0`. The log says once when a request was shortened. | Together with `--mtp-k`, to try more than 3. |
| `FLASH_QD_KV1` | `1` | Attention of prompt rows uses the two-blocks-per-SM layout (bit-identical, faster prefill). Off by itself when two ranks share a card. `0`: the decode layout everywhere. | `0` only to rule the feature out while debugging. |
| `FLASH_QD_KV1_DEC` | `1` | With `FLASH_QD_KV1`: batched decode / verify launches of more than 16 rows use the same layout (same results, faster at depth); `0` = prompt rows only, `2` = every decode launch. | `0` only to rule the feature out while debugging. |
| `FLASH_TAILPF` | `1` | Single-stream decode: the kernel before a dense projection prefetches the start of its weights into L2 (same results, faster steps). Off by itself when two ranks share a card. | `0` only to rule the feature out while debugging. |
| `FLASH_TAILPF_MB` | `3` | With `FLASH_TAILPF`: MB of each weight matrix prefetched from its start; `0` = the whole matrix. | Only for kernel measurements. |
| `FLASH_DNCONVF` | `1` | Single-stream decode: the DeltaNet causal convolution runs inside the in-projection kernel (one launch less per DeltaNet layer). Results are bit-identical. | `0`: two kernels. |
| `FLASH_XLL` | `1` | Decode steps of up to 8 rows: the attention exchanges between the cards carry their sequence number inside each 16-byte data word, so the receiver reads the data without a separate flag round. Needs peer access (P2P); without it the flag protocol is used. Results are bit-identical. | `0`: flag protocol. |
| `FLASH_XLLQ3` | `1` | With `FLASH_XLL` on 3 or 4 cards (an even split of the 24 query heads): the query exchange uses the tagged words too, and the query / partial-result sends are done by the kernels that produce them. Results are bit-identical. | `0`: on 3 or 4 cards the query exchange keeps the flag protocol and the sends run as separate kernels. |
| `FLASH_DNF` | `1` | Prefill: the DeltaNet front end (convolution, q / k norms, decay) is computed inside the chunk preparation instead of separate passes. Results are bit-identical. | `0`: separate kernels. |
| `FLASH_RQ_MB` | `1` | Prefill: the INT8 row GEMMs (DeltaNet and attention projections) use a pipelined block (per-stage barriers instead of block-wide ones). Results are bit-identical. | `0`: the previous block. |
| `FLASH_MOE_DN_FX` | follows `FLASH_ATTN_CHUNK` | Decode expert sums in exact fixed point, part of what `FLASH_ATTN_CHUNK=1` does. | Rarely on its own. |
| `FLASH_GRAPH_PRIO` | `0` | Opt-in: CUDA graph replays keep their stream priorities. `1`: prefill batches of at least `FLASH_GRAPH_PRIO_MIN` rows (`4096`); `2`: every graph. Off by default: long prefills get faster, but in the server the decode after them stayed about 20 % slower. | Only when you serve long prompts one at a time and decode speed does not matter. |
| `FLASH_LOAD_THREADS` | `8` | Threads that gather the expert rows from the model files at load. | Rarely; a slow or fast disk may prefer another count. |

The engine reads more `FLASH_*` variables: kernel variants kept as off-switches and experiments, and trace switches
for bug hunting. The defaults are the measured best.

Server-side: `--prefill-chunk` (2048) is the prefill chunk while other requests decode, `--prefill-chunk-idle`
(4096 for Flash-Next, 10240 for gpt-oss-120B and Inkling-2-Mini) the chunk when nothing else runs or waits. On gpt-oss a prompt alone
then runs in the engine's own 10,240-row chunks (prefill at 10K / 90K about 35 % / 27 % faster than in 2,048-token
calls); a request that arrives meanwhile waits for the call in flight (up to ~3.5 s at 90K depth) and the next calls
are 2048 again. `--prefill-chunk-idle 0` turns it off. On a Flash-Next server whose prefill passes are bound by the
copies of host-backed experts (more than 8 GB of them on a card, e.g. a 1M context with the KV cache in RAM), the
4096 chunk is also used while others decode: each pass costs about the same whatever its size, so twice the prompt
rows per pass cost the decoding conversations about 0.1 s more per stall. `--prefill-chunk 2048` turns it off.

**Draft count on another card class.** Flash-Next has no drafter cost table to calibrate: the number of MTP drafts per
step follows the draft head's confidence, with `FLASH_MTP_CONF_KMIN` (`3`), `FLASH_MTP_TAU` (`0.60`) and
`FLASH_MTP_CONF_KMAX` (`5`), and that trio is the thing to sweep when a verify row costs differently on your cards.
Keep the prompt set fixed, sweep the three (or set `FLASH_MTP_CONF=0` and sweep the fixed count with `--mtp-k`), and
keep the best. For a fixed count or a `FLASH_MTP_CONF_KMIN` above 3, raise both `--mtp-k` and its cap `FLASH_MTP_K`
(default `3`) to that number; otherwise every step stays at 3 drafts. Greedy text can move at near-ties because the
verify width changes. `FLASH_CARD_CAL` is not a drafter table: it
measures each card's speed at start-up (the `cards:` line) and feeds the pipeline split and the `FLASH_PAR=auto` pick,
which is what heterogeneous cards need.

`FLASH_YARN=<factor>` sets the YaRN factor of a [context above 262K](advanced.md#context-up-to-1m-tokens-yarn-opt-in) directly, `FLASH_YARN=0` turns it off (Qwen3.8-27B: `QE_YARN`).

### Parallel modes (`FLASH_PAR`)

How Flash-Next shares the cards; the [Parallel mode](hardware.md#parallel-mode-flash-next-flash_par) section explains the modes and the automatic pick, with measurements.

| variable | default | what it does |
|---|---|---|
| `FLASH_PAR` | `auto` (server), `tp` (`flash_run`) | `tp`: every layer split over the cards. `pp`: pipeline, each card holds a contiguous range of layers; prompts flow through in micro-batches and several conversations decode as groups that move card to card (also between the server's calls). `pptp`: pipeline over tensor-parallel groups (experimental, opt-in, untested on 4 cards). `pp_prefill`: pipelined prefill, then the state moves to `tp` for decode; it needs 58 GB or more per card; on smaller cards a 2- or 3-card server runs `tp` instead, and on 4 or more cards the start is refused. `auto`: picks `tp` or `pp` at start. |
| `FLASH_PAR_AUTO_P` | `8192` | Uncached prompt tokens of the typical request `auto` models. `32768` makes long-prompt work count. |
| `FLASH_PAR_AUTO_D` | `512` | Reply tokens of that request. |
| `FLASH_PAR_AUTO_C` | `1,4,8` | Concurrencies `auto` averages over (capped at `FLASH_MAX_SEQS`). |
| `FLASH_PAR_MARGIN` | `0.10` | How much faster per request `pp` must be over the mix to be picked. |
| `FLASH_CARD_CAL` | `1` | The short per-card speed calibration at start (used by `auto` and by the `pp` layer split); `0` = treat the cards as equal. |
| `FLASH_PP_LAYERS` | the planner's | `pp`: layers per stage as counts, e.g. `17,17,14` on 3 cards (48 in all). |
| `FLASH_PP_CARD_SPLIT` | `1` | `pp` on uneven cards: split the layers by the calibrated speeds; `0` = the equal-card split. |
| `FLASH_PP_MAP` | - | `pptp`: the stage groups, `,` inside a stage, `|` between stages (e.g. `0,1|2,3`); device indices as in `--devices`. |
| `FLASH_PP_TP` | `2` | `pptp` without `FLASH_PP_MAP`: group size over consecutive cards. |
| `FLASH_PPB_DSHARE` | `0.5` | `pp`: the decoders' share of the time while a prompt is prefilled. |
| `FLASH_BOX_REPORT` | on for 4+ cards and `pptp` | Logs a `[box]` report at start (build, CUDA archs, driver, per-card PCIe / NUMA / host rate, per-pair peer access and copy rate) for remote diagnosis. `1` turns it on everywhere. |

In `pp`, image input works since 1.3.5.1 (experimental, lightly tested); `pptp` refuses it. `FLASH_COMM` does not apply to plain `pp`: its stages have no per-layer exchanges, and the rows hop between stages as copies, over P2P or through pinned host memory (`FLASH_PP_P2P`, shown by the `pipeline boundary` start-up line). In `pptp` it applies inside the TP groups. Steering vectors are not loaded (also when `auto` picks `pp` on 4 or more cards),
`FLASH_KV=ram` makes a 2- or 3-card server run `tp` instead; on 4 cards `auto` runs `tp` with verified peer access and otherwise refuses the start (since 1.3.5.4; before it, refused); on 5 or more cards the start is refused, activation
capture is refused and lookup drafts are off. Structured output and the thinking budget work; a constrained step runs
through the stages as a batch of one.

Two modes that `--split` does not offer, and a recipe for cards that pair up:

| mode | `FLASH_PAR` | what it does | recommended for | picked by `auto`? | how to force / options |
|---|---|---|---|---|---|
| pipeline over TP groups (experimental, untested on 4 cards) | `pptp` | a pipeline whose stages are tensor-parallel groups of 2-3 cards; per-layer exchanges stay inside a group | 4+ cards where P2P exists only inside card pairs (two PCIe switches, two CPU sockets) | no, opt-in only | `FLASH_PAR=pptp FLASH_PP_MAP=0,1\|2,3` (`,` inside a stage, `\|` between stages); without a map `FLASH_PP_TP=2` pairs consecutive cards |
| pipelined prefill, `tp` decode | `pp_prefill` | prompts run through the layer pipeline, then the state moves to `tp` for decode | cards with 58 GB or more each (on smaller cards a 2- or 3-card server runs `tp` instead; on 4 or more cards the start is refused) | no, opt-in only | `FLASH_PAR=pp_prefill` |

With 5 or more cards whose pairs have P2P, try `FLASH_PAR=pptp FLASH_PP_MAP='0,1|2,3'`. I tested `pptp` only in a 3-card layout (`0,1|2`), where its next-token probabilities match `tp` within the run-to-run noise. A card may hold several stages
(`--devices 0,1,2,0`; a test layout, it adds no compute). `FLASH_PAR_AUTO_P=32768` lets `auto` weigh 32K-token prompts instead of 8K.

In `pp` on 2 cards a prompt's end checkpoint moves to the end of its last prefill batch, so retrying the exact same
prompt can recompute up to one batch.

### Large prefill batches: `FLASH_PFB_BIG`

`FLASH_PFB_BIG` is the number of rows of a large prefill batch, used for a prompt when no other request is decoding.
The default is `10240` on 2 cards, `8192` in `pp` (and for Qwen4-35B-A3B on 2 cards), `4096` on 3 cards, and `16384` on
a slow host link. A larger batch means fewer batches for a long prompt, so on 2 cards the host-backed expert groups are
copied to the GPUs less often; with `10240` a prompt of about 10K tokens fits in one batch.

The batch buffers above the always-present 2048 rows are lent to the expert cache outside prefill. On 2 cards the rows
past 4096 are mapped onto the end of the KV cache arrays, the part that holds expert-cache slots while the
conversations are shorter than the pool. So the large batch takes no memory from the experts that stay on the GPU,
and decode is as fast as with `4096` (`10240` costs 4 resident expert groups per card). A batch uses those rows only
while the KV cache in use ends below them (with `10240` the first 62 % of the pool, about 162K tokens on 2 cards with
the default 256K context; with `8192` the first 75 %); past that, batches of 4096 rows are used. When the KV pool is
too small for the large batches' share of it (a small `--max-ctx`), the start logs it and keeps 4096-row batches.
`FLASH_PFB_ALIAS=0` turns the mapping off; then `8192` costs about 880 resident expert groups per card (agent
throughput at 8 concurrent requests about 1 % lower). The mapping needs the KV cache in VRAM; with `FLASH_KV=ram` the
default stays `4096`.

Measured on 2× RTX 3090 (PCIe 4.0 x16), a development build of 1.3.2, `8192` (the 2-card default then) against `4096`:

| measurement | 4096 | 8192 |
|---|---|---|
| server prefill, 10K prompt | 3,958 tok/s | 4,163 tok/s (+5 %) |
| server prefill, 90K prompt | 5,180 tok/s | 5,362 tok/s (+4 %) |
| `flash_run` 90K prompt | 16.6 s | 15.1 s (-9 % time) |
| agent, 8 concurrent requests | 452.6 tok/s | 450.9 tok/s (same within noise) |
| single-stream decode (narrative / code) | 218 / 235 tok/s | 218 / 234 tok/s |

On 3 cards `8192` gives no gain (`flash_run` 10K and 90K unchanged): the prefill staging ring already holds a whole
layer's host-backed groups, so the host copies are not the bottleneck. `0` turns the large batches off (2048-row
batches only).

### KV cache in host RAM (Flash-Next)

By default the attention KV of all conversations shares one VRAM pool of 262,144 tokens. With `FLASH_KV=ram` the K/V
rows of the 12 sparse-attention layers and the MTP layer live in pinned host RAM, and VRAM keeps the indexer keys of
every position plus a cache of recently used KV blocks. The blocks the indexer selects that are not in the cache are
copied from host RAM inside the step (the selection changes little from step to step). Output is bit-identical to the
VRAM pool. One conversation is still limited to 262,144 tokens unless you turn on the 1M context (below).

Host RAM is 13,520 bytes per token for the whole machine, on 3 or 2 cards alike (about 74K tokens per GB), pinned at
start (`FLASH_KV_RAM_LAZY=1` pins it as the conversations grow). The start-up log prints what the setting means
(`KV in RAM: 1.00M tokens = ~13.5 GB pinned ...`). A size above 3/4 of the host RAM that is free above the safety
margin when the pool is sized (`MemAvailable` minus `QE_MEM_MARGIN_GB`, then times 0.75) is capped with a log line
(`... fit the host ...: pool capped`). The other quarter is left for the archive, the pinned prefixes and the page
cache; `FLASH_KV_RAM_HEADROOM` sets the share (`1` = the pool as set, within the host RAM plan).

| `FLASH_KV_RAM_TOKENS` | host RAM (all cards) | VRAM per card for indexer keys, 3 cards / 2 cards |
|---:|---:|---:|
| 1M | 13.5 GB | 277 / 416 MB |
| 4M | 54 GB | 1.1 / 1.7 GB |
| 10M | 135 GB | 2.8 / 4.2 GB |

The unused part of the indexer-key memory is lent to the expert cache, but it is reserved at start: with 10M on 3
cards, the 2.8 GB per card come out of the resident experts and a 32K prompt took 11 % longer. The VRAM block cache
takes up to 1.5 GB per card with Qwen4 at 262K on two cards, only while long contexts run (`FLASH_KV_CACHE_BLOCKS`). Measurements: see
[Measurements](#measurements).

### Disk mode for the n-gram table

`FLASH_NGRAM_PIN=0` (a quantized table only: INT8 or a low-bit copy): the 52 GB (q6: 39 GB) n-gram table is not pinned. It stays in the file mapping, and each
step a host thread copies the rows it needs (from the page cache, or from disk on a miss) into a small pinned buffer.
Since 1.3.4 the start-up also picks this mode by itself when the table does not fit the machine's RAM (the host-RAM
plan, see [Host memory](hardware.md#host-memory-flash-next)); it no longer needs the NVIDIA open kernel modules
(only `FLASH_NGRAM_HMM=1`, where the GPU reads the file mapping itself, does). Measured on 3× RTX 3090
with the table on a PCIe 4.0 NVMe SSD, archive off, output tok/s (a development build before 1.3):

| | short, 1 at once | agent, 1 at once | agent, 8 at once |
|---|---:|---:|---:|
| pinned table (default) | 262 | 448 | 805 |
| disk mode, table fully in the page cache (warm) | 250 | 389 | 793 |
| disk mode, whole server limited to 12 GB of RAM incl. page cache (cold) | 127 | 356 | 493 |

Cold, every n-gram row that is not in the page cache is a random 4 KB disk read (median time to first token 1.7 s in
the cold run, 0.22 s pinned). With more free RAM the page cache keeps more of the table and the numbers move toward
the warm row. Since 1.3.4.3 the engine drops the weight files' page cache after the load (`FLASH_WEIGHTS_COLD`), so the table is
the only model file that competes for the page cache.

### Low-bit n-gram table

The INT8 table is the largest single use of host RAM (Flash-Next 51.8 GB, Qwen4-35B-A3B 20.8 GB).
`tools/convert_ngram_lowbit.py` makes a smaller copy of it from the model's `ngram_int8.safetensors` (both models; the
row width comes from the table). `--verify N` re-checks N sampled rows per shard byte for byte after the conversion.
The table is written as `ngram_q6.safetensors.partial` and renamed only when it is complete and checked, so an
interrupted run never leaves a file the engine would load:

```bash
python3 tools/convert_ngram_lowbit.py --format q6 --model <model dir> --verify 64   # -> ngram_q6.safetensors
```

Start with `FLASH_NGRAM=q6`. The file must be in the model directory: the engine finds the table by tensor name among
the directory's `.safetensors` files. With Docker, copy it into the model directory on the host: a bind mount of the
file alone into the read-only model mount fails at container start. Once `ngram_int8.safetensors` is deleted, the q6
copy is used without the setting.
The pinned table, disk mode (`FLASH_NGRAM_PIN=0`) and the small-card disk tier all take the format, and with
`--replicas` (Qwen4) the shared copy is the table the replicas use. A table of another model or format is refused at
start.

| format | bytes / row (Flash-Next / Qwen4) | table (Flash-Next / Qwen4) | row error vs the INT8 rows (mean / p99) |
|---|---:|---:|---|
| `int8` | 162 / 130 | 51.8 / 20.8 GB | (0.66 % vs BF16) |
| `q6`: 6-bit, fp16 scale per row | 122 / 98 | 39.0 / 15.7 GB | 2.66 / 3.61 % |
| `q5`: 5-bit, fp16 scale per row | 102 / 82 | 32.6 / 13.1 GB | 5.30 / 7.20 % |
| `q4g32`: 4-bit, fp16 scale per 32 values | 90 / 72 | 28.8 / 11.5 GB | 9.07 / 10.89 % |

Next-token KL against BF16 on the reference set in [Quality](benchmarks.md#quality) (21 cases, 3× RTX 3090, 1.6.0),
each format compared with INT8 case by case (two INT8 runs were bit-identical), bootstrap 95 % interval over the cases
(`tools/flash_kl_compare.py` on the runs' `--work` directories):

| table | mean KL | change vs INT8 [95 % CI] | WikiText-2 KL (10 cases) |
|---|---:|---|---:|
| `int8` | 0.1142 | | 0.1246 |
| `q6` | 0.1152 | +0.0010 [-0.0038, +0.0075] | 0.1242 |
| `q5` | 0.1158 | +0.0016 [-0.0048, +0.0073] | 0.1353 (+8.7 %, 8 of 10 cases worse) |
| `q4g32` | 0.1268 | +0.0127 [+0.0034, +0.0238] | 0.1534 (+23 %) |

A second check against the checkpoint's own BF16 n-gram table (Flash-Next, 2× RTX 3090, 4 texts × 192
teacher-forced rows, a development build of 2.3): next-token KL vs the BF16 table 0.0314 with the INT8 table and 0.0338 with
`q6`, top-1 agreement 92.58 % for both; INT8 and `q6` give the same speed (and INT8 the same output as before this
change).

`q6` is the one to use: within noise overall and flat on WikiText. `q5` loses on WikiText; `q4g32` is clearly worse.
Speed is unchanged: on 3× RTX 3090, `q5` (the same decode work as `q6`) against INT8 was within the run-to-run spread
of INT8 for decode, 10K / 90K prefill and a 4 × 50K agent test; on 4× RTX 5080 with 4-bit KV, `q6` against INT8 the
same for prefill up to 270K and the agent test. On the 5080 box the 12.8 GB
went to the archive (19.2 -> 30.2 GB) and pinned prefixes (3.2 -> 5.0 GB).

## Qwen4-35B-A3B

The main ones (until 2.7.2 this table was on the [model page](models/qwen4-35b-a3b.md)):

| setting | default | meaning |
|---|---|---|
| `--vision 1` | 0 | image input |
| `--replicas N\|auto\|mixed\|2+1` | mixed on 3 cards of 22+ GB, else 0 (TP2) | N / auto: one model copy per card; mixed / 2+1: a TP2 engine + one-card engines behind one port; 0: tensor parallel over all cards |
| `FLASH_PP_CP` | 1 on 2 cards | D3 prefill for long prompts; 0 = off |
| `FLASH_CP_MIN_TOKENS` | 6144 | uncached tokens from which D3 is used |
| `FLASH_CP_MIN_TOKENS_BUSY` | 4097 | the same while another conversation decodes; 0 = off |
| `FLASH_CP_PRIO` | 1 | decode streams high priority during D3 prefill |
| `FLASH_PAR` | `pp_prefill` on 2 cards | `tp` = plain TP2 |
| `FLASH_DFLASH` | 1 (0 in small-VRAM mode) | DFlash2 drafter when its file is found; 0 = MTP head only |
| `FLASH_DFLASH_ADAPT` | 1 | 0-7 drafts per DFlash2 step from the drafter's confidence; 0 = fixed 5 drafts (2.2.0) |
| `FLASH_SMALL_VRAM` | 1 | small-VRAM mode on one card below 18 GiB; 0 = off (the 24 GB rules) |
| `FLASH_SLOT_LAZY` | 1 | Linux, small-VRAM mode where it buys context (8 GB): slots beyond the first get their memory on first use, the fit counts one; 0 = every slot at start (the 2.0 fit); off on Windows |
| `QE_MAX_SEQS` (or `FLASH_MAX_SEQS`) | 32 on 1 or 2 cards of 24 GB (plain TP2 / D3, not in a `--replicas` worker; 1 card: up to a 262,144-token `--max-ctx`, 24 with `FLASH_STATE16=0`); else 16; small-VRAM mode 4 (2 or 1 when 4 do not fit) | the most conversations at once (1 to 32); `QE_MAX_SEQS` takes 1 to 32 on cards of 22 GiB or more (above 16 only with 16 GiB free per card at the start, 18 GiB with one card, and the KV cache in VRAM) and any number up to the automatic one on smaller cards; when more is asked for than fits, the automatic number is used, and `FLASH_MAX_SEQS` sets an exact value ([One name on every model](advanced.md#one-name-on-every-model)); slots are dynamic since 2.1 (`FLASH_DYN_SLOTS=0`: 2.0's order) |
| `FLASH_STATE16` | 1 | each conversation's DeltaNet recurrent state stored as fp16 between batched steps (the math and the prefill stay fp32; a conversation that leaves its slot keeps the precision it had); 0 = fp32 (the 2.3 behaviour, 24 conversations on one card); 2 = fp16 with stochastic rounding |
| `FLASH_BATCH_ROWS` | 64 | rows of one batched decode step above 16 conversations (32 to 64): 17-32 conversations decode in one step with one draft each; 32 = the 2.3 behaviour (groups of 16) |
| `FLASH_DFLASH_MODEL` | `<model dir>/dflash2/model.safetensors` | drafter file |
| `QE_KV_BITS` (or `FLASH_KV_BITS`) | 8 (FP8) | 4 = the 4-bit KV cache ([above](models/qwen4-35b-a3b.md#smaller-kv-cache-4-bit-opt-in)): 7,040 instead of 12,144 bytes per token |
| `FLASH_EC_REFILL` | 1 | the unused KV pool holds experts, refilled between decode steps; idle conversations make room before a long prompt ([above](models/qwen4-35b-a3b.md#long-context-decode-on-one-card)); 0 = off |
| `FLASH_EC_ADAPT` | 1 (one card, Linux; not in a `--replicas` worker) | the expert cache fills faster while decode misses it often ([above](models/qwen4-35b-a3b.md#long-context-decode-on-one-card)); 0 = off |

All of them:

The Flash-Next engine compiled with Qwen4's dimensions, so the Flash-Next settings above apply too, except where a
row below or the [model page](models/qwen4-35b-a3b.md) says otherwise.

| setting | default | meaning |
|---|---|---|
| `FLASH_PAR` | `pp_prefill` on 2 cards | `tp` = plain TP2 for every prompt (no D3) |
| `QE_KV_BITS` / `FLASH_KV_BITS` | `8` | `4`: the 4-bit KV cache (the Flash-Next format, MTP layer too): 7,040 instead of 12,144 bytes per token. One 8 GB card: context 106,496 instead of 57,344; one 12-24 GB card: the same 262,144 context with more experts on the card; two cards: a 1.73x KV pool (2 x 24 GB: 1.45M instead of 0.84M tokens per card). KL against BF16 0.0742 instead of 0.0717 (A-KF, 10-case set); speed within about 3 % of FP8 (one 24 GB card: code -2.8 %, narrative +4.6 %, c=4 level, 110K prompt 2.6 % faster). `FLASH_ATTN_TC` other than `2`, `FLASH_ATTN_DEC=0`, `FLASH_DEC_NOPF` and `FLASH_QSA_A` keep FP8 (logged). See the [model page](models/qwen4-35b-a3b.md#smaller-kv-cache-4-bit-opt-in) |
| `FLASH_LK_DFL` | 1 | with the DFlash2 drafter and one conversation decoding: when the recent tokens repeat an earlier part of the conversation, up to 16 tokens copied from there are verified in one step instead of the drafter's block (since 2.5). Up to 8,192 tokens of history a repeat of 16 tokens is enough; past that it takes 32, and a copy that mostly fails pauses these steps for a while. 0 = only the drafter's block (the 2.4 behaviour). Needs `FLASH_LOOKUP=1` (the default) |
| `FLASH_EC_ADAPT` | 1 on one card on Linux, where it applies | adaptive expert-cache policy: while the decode steps miss the expert cache often (moving miss rate 6 % or more with 16 or more misses per step, e.g. one 24 GB card at 32K-128K tokens), the cache takes the small-card policy (decay 0.99, 64 / 128 copies per single / batched step); below 2 % the previous policy returns. Only where the expert groups are read from changes, so the output is the same. Applies with one engine on one card, no disk tier, not on a small card (which runs that policy already), and not with `FLASH_EC_DECAY` / `FLASH_EC_COPIES` / `FLASH_EC_COPIES_B` set. The default is off in a `--replicas` worker and on Windows; `1` turns it on there. Only `0` turns it off |
| `FLASH_STATE16` | 1 (Flash-Next: 0) | each conversation's DeltaNet recurrent state stored as fp16 between batched steps (the math and the prefill stay fp32): half the bytes every batched step reads and writes, half the memory per slot; 0 = fp32 (the 2.3 behaviour); 2 = fp16 with stochastic rounding. Greedy text: single-stream replies are the same either way; batched replies (several conversations at once) differ from 2.3 (8 parallel greedy replies, 2 cards: 8 of 8 differ from `FLASH_STATE16=0`, each setting repeats its own text 8 of 8). The rounding happens only in batched steps: a reply that runs alone is computed in fp32, and is rounded when it joins others in a batched step (also once more when a batched step that was started early is dropped because a request arrives). Since 2.5.0 a conversation that leaves its slot (parked, idle, in the host archive or the disk cache) and a prompt that starts from a cached prefix keep the precision they had, so they go on exactly as if they had stayed; before, they were rounded on the way out. Exceptions: the host archive turned off (`FLASH_KV_ARCHIVE_GB=0`), `FLASH_PAR=pp`, and `FLASH_KV=ram` with a full archive (an idle conversation's copy may find no room); a later turn then goes on from the rounded state. A check that compares batched greedy text with 2.3 sets `FLASH_STATE16=0`; batched text never equals single-stream text on this model (0 of 8 with either setting). Flash-Next keeps 0: there the fp16 state's KL is at, not under, the noise of a changed batching order, and on 3 cards a single-stream greedy reply changed with it in one run (not in a later one). See the [model page](models/qwen4-35b-a3b.md) |
| `FLASH_PP_CP` | 1 on 2 cards with GPU P2P | D3: prompts with many uncached tokens are prefilled by both cards at once, then decoded with TP2; 0 = off. Without peer access (unless `FLASH_CP_HOST` is on, the Windows default), or with a debug switch that disables the one-card prefill path D3 runs (`FLASH_PF1R=0`, `FLASH_HCD_KS=4`, `FLASH_DETERMINISTIC=1`, ...), the server starts in plain TP2 and logs why |
| `FLASH_CP_MIN_TOKENS` | 6144 | uncached tokens from which a prompt takes D3 on an otherwise idle server |
| `FLASH_CP_MIN_TOKENS_BUSY` | 4097 | the same while another conversation is decoding (D3 then wins from its minimum, 4097; a value above `FLASH_CP_MIN_TOKENS` sends fewer prompts to D3 while others decode); 0 = use `FLASH_CP_MIN_TOKENS` in both cases |
| `FLASH_CP_PRIO` | 1 | decode streams get high CUDA priority while D3 prefills; 0 = off |
| `FLASH_CP_SMRES` | 16 (Windows: 0) | SMs per card kept free of the D3 prefill while other conversations decode (only then); higher = faster decode for the others, slower long prompt; 0 = off. Off by default on Windows, where the reserved-SM partition next to the decode stalled it in a test |
| `FLASH_D3_AHEAD` | 1 | while a long prompt prefills through D3, the other conversations keep queueing their next decode step ahead (as when no prompt is in flight); 0 = off |
| `FLASH_CP_HOST` | 0 on Linux, 1 on Windows | Qwen4 on 2 cards without peer access: 1 = run D3 anyway, with its exchanges through pinned host memory (same output as with P2P; on Linux experimental, not measured against plain TP2 on a no-P2P board yet); 0 = plain TP2 |
| `FLASH_CP_POOL_BORROW_MB` | 1024 | with `FLASH_CP_HOST=1`: at most this much of the KV pool's reserve may be borrowed for D3's host-staged buffers; 0 = off |
| `FLASH_CP_HOST_EXCL` / `FLASH_CP_YIELD_BATCHES` | 1 / 1 | with `FLASH_CP_HOST=1`: D3's host copies and the decode copies take turns (decode first, one prefill batch at a time); 0 = let them overlap (only for debugging) |
| `FLASH_CP_FIT` | 1 | at start, D3 is used only if its two prefill workers fit in the memory left after the TP2 load (other processes on the cards can take it); otherwise the server starts in plain TP2, logs what D3 would need, and gives that memory to the expert cache (that part of the cache is the first to go back when other processes need the VRAM, and it returns when they free it). When the workers' memory cannot fit next to a full KV pool, the server decides this before the KV pool is sized, so that memory goes straight to the KV pool and the expert cache. 0 = skip the check (a worker that still does not fit is freed again and the server falls back to TP2 the same way) |
| `FLASH_D3_OFF_RESTART_GB` | 1 | when loading D3's prefill workers runs out of memory at start (rare: the fit check passed) and at least this many GB per card would stay unused (no expert left for the cache to take), the server restarts itself once in plain TP2 (same process ID, one log), so the KV pool is as large as with `FLASH_PAR=tp`; that start loads the model twice. 0 = keep the first start |
| `FLASH_PP_A_MIN_GB` | 20 | cards with less memory start in plain TP2 without trying D3 (it cannot fit next to the TP2 load there; the log line says what it would need); `FLASH_PP_A_FORCE=1` skips this check (the `FLASH_CP_FIT` check after the load still applies) |
| `FLASH_CP_CKPT` | 1 | D3 saves checkpoints inside its prefill (message starts, end of the system prompt, along the prompt; about 64 MB per card), so a later prompt that shares the start of a long D3-prefilled prompt is served from the cache; 0 = off (only the prompt end is kept) |
| `FLASH_CTX_FIT` | 1 | the start-up fit lowers `--max-ctx` to what fits with every expert on the cards and prints the options (fewer slots with `FLASH_MAX_SEQS`, then this switch); 0 = keep the requested context and read the expert groups that do not fit from host RAM (slower decode); Qwen4: only when the part without experts (KV, slot state, dense weights) fits, otherwise the fit still applies and the log says why |
| `FLASH_SMALL_VRAM` | 1 | Qwen4 on one card below 18 GiB (8 / 12 / 16 GB), or on two cards in plain TP2 whose smaller one is below 14 GiB (two cards: 16 slots where they all fit at the whole context with 2 GB of expert cache left, else up to 4; DFlash2 kept while each card has >= 9.4 GiB free; mixed pairs split the expert groups by free memory, see `FLASH_SMALL_SPLIT`; a load-time out of memory reloads both cards at one smaller context): small-VRAM mode (up to 4 slots picked before the context, the context fitted without the experts; on Linux, where the context is short (8 GB), the fit counts one slot's state and the other slots get theirs on first use, see `FLASH_SLOT_LAZY`; MTP drafts instead of DFlash2, expert cache decay 0.99 and 64 copies per step; a load-time out of memory loads again in the same process with a smaller context, then one slot; `FLASH_KV=ram`: the context and the pool's VRAM index keys are fitted too); 0 = off. The start-up line shows the values in use; `FLASH_MAX_SEQS`, `FLASH_DFLASH`, `FLASH_EC_DECAY` / `FLASH_EC_COPIES` override single parts |
| `FLASH_SMALL_SPLIT` | 1 | Qwen4, two cards of different sizes in small-VRAM mode (totals more than 1 GiB apart) without `--split`: the expert groups go to the cards by the memory each has left after the rest of the model (30-70 %, 5 % steps; the start-up line shows it), so both cards hold the same share of their groups. 0 = even split |
| `FLASH_DISK_TIER` | auto | small-VRAM mode (one card, or two cards in plain TP2) when the host plan cannot pin every expert that is not on the cards: every routed expert lives in one group file on disk and the most used ones in a pinned RAM tier that shrinks when other programs need memory and grows back after ~30 s of free RAM ([model page](models/qwen4-35b-a3b.md#small-vram-mode-one-8-12-or-16-gb-card)). 1 = on even where everything fits; 0 = off (a host too small for the pinned experts then refuses to start, as in 2.1) |
| `FLASH_DISK_DIR` | unset | folder of the group file; unset = the model folder when it is writable, else `QE_CACHE_DIR` / `~/.cache/qengine/<id>/` (`%LOCALAPPDATA%\qengine` on Windows). The file (16.7 GB for A-KF) is written at the first start that needs it and reused after a check against the checkpoint |
| `FLASH_DISK_RAM_GB` | the host plan | caps the RAM tier (GB); it never goes below a floor of a few hundred experts |
| `FLASH_DISK_CHECK` / `FLASH_DISK_VERIFY` | 1 / 0 | each expert's first read since start is checked against the file's checksum (a mismatch is read again, then the file is marked bad and rewritten at the next start); `FLASH_DISK_CHECK=0` skips it. `FLASH_DISK_VERIFY=1` checks every read, 2 compares every group the load made with the file (debug) |
| `FLASH_DISK_PFB` | 8192 | with the disk tier on: prefill batches of this many rows in their own memory, so a prompt of up to this size reads each layer's experts once; capped to what fits; 0 = the usual batch |
| `FLASH_DISK_PF_AHEAD` / `FLASH_DISK_XSTAGE` | 1 / 1 | prefill: the next layer's experts are read while this layer computes; the experts a batch touches are copied once into the staging ring. 0 = off |
| `FLASH_DISK_THREADS` | 8 | reader threads per card (`O_DIRECT` reads into the RAM tier) |
| `FLASH_NGRAM_ROWCACHE` / `FLASH_NGRAM_ROWCACHE_MB` / `FLASH_NGRAM_READ_THREADS` | 1 / 512 / 16 | with the disk tier on and the n-gram table not pinned: rows are read from the file by parallel direct reads into a RAM cache of this size (one per process); 0 = the older single staging thread over the file mapping |
| `FLASH_DISK_PREFETCH`, `FLASH_DISK_STAGE` | 0 | opt-in experiments: decode read-ahead from the next layer's router (most reads were wasted), predicted prefill staging (replaced by `FLASH_DISK_XSTAGE`). `FLASH_DISK_HINT_*`, `FLASH_DISK_STAGE*_*`, `FLASH_DISK_XSTAGE_*`, `FLASH_DISK_PF_*`, `FLASH_DISK_SPIN_MS`, `FLASH_RTRACE*` are their tuning and trace knobs (the routing trace file is written when the engine shuts down cleanly, so a server killed by a signal leaves none) |
| `FLASH_CP_MAX_CTX` | 262144 | longest prompt D3 prefills on both cards; longer prompts prefill TP2 |
| `FLASH_CP_AUTO_CTX` | 786432 | a `--max-ctx` above this runs plain TP2 instead of D3 on 2 cards (D3 costs ~4.5 GB per card of KV pool); `FLASH_PAR=pp_prefill` forces D3 |
| `FLASH_IDX_TILE_DEC` / `FLASH_IDX_SELSEG_TP` | 1 / 1 | decode steps: the indexer scores all rows of a step in one tile kernel (the keys read once per step), and on 2 cards the block selection runs over segments instead of one block per row; same output, faster decode at long contexts; 0 = off |
| `FLASH_IDX_SEG_GM` | 1 | long contexts (above ~360K positions per card): the indexer's merge reads from L2 instead of one block per row (+11 % decode at 1M); 0 = off |
| `FLASH_ROPE_ACC` | 1 | above a 262,144 context: RoPE frequencies and sin / cos in double precision; 0 = off |
| `FLASH_DFLASH` | 1 | DFlash2 block drafter for single-conversation decode when its checkpoint is found (see the [model page](models/qwen4-35b-a3b.md#dflash2-drafter)); each conversation starts on DFlash2 and switches to the MTP head only where that is faster (measured tokens per ms, e.g. prose in other languages than English); batched steps use MTP. 0 = MTP only |
| `FLASH_DFLASH_ADAPT` | 1 | each DFlash2 step verifies 0 to 7 drafts, chosen from the drafter's own confidence and the measured cost of each verify width (long drafts on code, short ones on prose); 0 = every step verifies 5 drafts with the older picker (the 2.2.0 behaviour) |
| `FLASH_DFLASH_B` | 8 (6 with `FLASH_DFLASH_ADAPT=0`) | most drafter rows per step (2 to 8): at most this minus 1 drafts are verified |
| `FLASH_DFLASH_COSTS` / `FLASH_DFLASH_MTPCOST` | measured table (1 card 5.82 to 9.02 ms for 0 to 7 drafts; 2 cards 4.62 to 6.78) / 6.63 ms (2 cards 4.97) | with `FLASH_DFLASH_ADAPT=1`: the step cost by verified drafts (8 comma-separated ms values) and the MTP step cost the length choice and the DFlash2 / MTP picker use; only worth changing on a card much faster or slower than an RTX 3090. Fixed at load, so the output stays deterministic |
| `FLASH_DFLASH_RLO`, `FLASH_DFLASH_MTP_PRIOR`, `FLASH_DFLASH_REXPLORE` / `FLASH_DFLASH_REXPLORE_MAX` | 0.9, 2.0, 48 / 384 | with `FLASH_DFLASH_ADAPT=1`, the picker's tuning: a conversation leaves DFlash2 when its tokens per ms fall below this share of the MTP rate; the MTP tokens per step assumed before MTP was seen; MTP steps before a short DFlash2 retry (doubled after each failed retry, up to the max). `FLASH_DFLASH_KFIX`, `FLASH_DFLASH_CAL=identity` and `FLASH_DFLASH_CALDUMP` are measurement knobs |
| `FLASH_DFLASH_MODEL` | unset | path of the drafter's `model.safetensors`; unset = `<model dir>/dflash2/model.safetensors`, then `<models>/Qwen4-35B-A3B-DFlash2/model.safetensors`; none found = MTP drafts with a `WARNING` start-up line that says where to put the drafter |
| `FLASH_DFLASH_STORE` | 1 | keeps each conversation's drafter context in host RAM (~11 MB per slot and card) so it comes back after another conversation ran; 0 = off (weaker drafts after a switch, output unchanged) |
| `FLASH_HEAD4R` | 16 (Flash-Next: 0) | output head: an INT4 copy of the head screens each row, then the top N candidates per row are rescored exactly from the BF16 head rows kept in pinned host RAM (about 1 GB). Greedy output follows the BF16 head; the INT8 head it replaces is not exact. I checked it with a development build of 2.2 against the full BF16 head on 8,054 rows up to 64K tokens deep: the exact top token was always inside the screened candidates, and sampling with `top_k` 20 (the usual Qwen setting) was unchanged within 2e-5 on average. Without that much pinned host memory the engine uses the INT8 head and says so in the log. 0 = the INT8 head |
| `FLASH_HEAD_INT8` | 0 | with `FLASH_HEAD4R` on, the INT8 head (about 0.5 GB of VRAM) is not loaded, and that memory goes to the expert cache and KV; every row, sampled ones included, then takes the two-stage head. 1 = keep the INT8 head for the rows below (the head is also kept when the draft vocabulary file is missing or `FLASH_DRAFT_BAL=0`) |
| `FLASH_HEAD4R_SAMPLE` / `FLASH_HEAD4R_TOPK` | 1 / 20 (Flash-Next: 0 / 20) | only while the INT8 head is loaded (`FLASH_HEAD_INT8=1`): sampled rows take the two-stage head when no grammar mask or token ban applies and every sampling request in the step has a `top_k` of at most `FLASH_HEAD4R_TOPK`; others use the INT8 head. 0 = sampled rows always use the INT8 head |
| `FLASH_QSA_ROWT` / `FLASH_QSA_ROWT_TP` | 1 / 1 | prefill: the sparse-attention rows of a long prompt run in a tensor-core form that packs the 8 query heads of each key head into one tile (`_TP`: also on 2 cards). Faster prefill; the results differ only by rounding. I checked this row, `FLASH_QSA_ROWP` and `FLASH_PFSEL_MAX` together with a development build of 2.2 against a BF16 reference at 10K-64K tokens (1 and 2 cards, A-KF and A-INT6): no difference beyond the rounding noise of the exact path. 0 = the per-row kernel |
| `FLASH_QSA_ROWP` | 1 | with `FLASH_QSA_ROWT`: two prompt rows at a time over their shared selected blocks. 0 = one row at a time |
| `FLASH_PFSEL_MAX` | 0 (Flash-Next: 8192) | the prompt position from which prefill rows attend one row (or, with `FLASH_QSA_ROWP`, two rows) at a time, in the tile form of `FLASH_QSA_ROWT`, instead of through the block-selection prefill kernel; Qwen4 does this from the first position. 8192 = Flash-Next's split |
| `FLASH_W4PF8` | 1 (Flash-Next: 0) | checkpoint B (dense layers INT4): prefill expands each dense INT4 matrix to INT8 when it is used (the same values) and runs the INT8 matrix path the A checkpoints use; decode keeps INT4. 0 = INT4 matrix kernels in prefill |
| `FLASH_DN_FUSE`, `FLASH_DNO8` / `FLASH_DNO8W`, `QE_DNF_PREP2`, `FLASH_MOE_WT2`, `FLASH_MOE_DN2`, `FLASH_MOE_1WIN`, `FLASH_PFM_LEND`, `FLASH_IDX_SEG`, `FLASH_IDX_SEL1S`, `FLASH_QSA_MCOMB`, `FLASH_HCU3` / `FLASH_HCU3_TP`, `FLASH_XS_BLK`, `FLASH_WAIT_SLEEP` | on (`QE_DNF_PREP2` 3, `FLASH_XS_BLK` 8, `FLASH_WAIT_SLEEP` 0) | faster kernel forms that Qwen4 uses by default (Flash-Next keeps most of them off: they did not gain there; it uses `FLASH_IDX_SEG` too, same speed within 0.6 % at 2K-128K tokens, and `FLASH_HCU3` / `FLASH_HCU3_TP` for its prefill rows). Each gives the same output as its older form. 0 (`FLASH_WAIT_SLEEP=1`, `FLASH_XS_BLK=0`) = the older form, only to rule one out while debugging |
| `FLASH_CP_LEND_TAILS` | 1 | with the drafter loaded on 2 cards: when D3's band fits only without the big prefill batches' tail space, D3 wins; 0 = keep the big batches and drop D3 |
| `FLASH_VRAM_LOG` | 0 | 1 = one log line per VRAM-pressure check (own vs other processes' memory per card), to diagnose expert moves to host RAM |
| `FLASH_KV_AUTO_1CARD` | 0 | 1 = one card with more than 24 GiB sizes its KV pool from the VRAM left once every expert is on the card (2 and more cards always do), so several long conversations stay in VRAM; each is still limited to `--max-ctx`. A 24 GiB card has nothing to spare, so the switch does nothing there. 8,192 MB stay free for the rest of the load; `FLASH_KV_AUTO_RESERVE_MB` overrides that |
| `FLASH_BATCH_WIDE` | 1 (Flash-Next: 0) | only with `FLASH_BATCH_ROWS=32` (the 2.3 row budget): more than 16 decoding conversations run as one batched launch of up to 32 rows without drafts instead of groups of 16 with one draft each; 0 = the groups. At the default `FLASH_BATCH_ROWS` (64) up to 32 conversations keep one draft each in one launch |
| `FLASH_PF_UNIT_IN` / `FLASH_PF_UNIT_OUT` | 1 / 1 | Flash-Next on 2+ cards: the DeltaNet in-projection (and with it the out-projection) of a prompt batch runs once per 1,024-row unit instead of once per 512-row chunk (same output). 0 = per chunk |
| `FLASH_PF_PACK` | 1 | before a prompt's first big prefill batch, idle conversations are moved down the KV pool when the pool top reaches the big-batch scratch area, so big batches stay available; 0 = off |
| `FLASH_ARCHIVE_CHECK` | 0 | debug: checksum every archived conversation at save and check it at restore, and scan it for non-finite values; for diagnosing a FAULT after an archive restore |
| `--vision 1` | 0 | image input; the vision weights stay in host RAM until an image comes |
| `--replicas` / `QE_REPLICAS` | mixed on 3 cards that each have 22 GB or more (not with `FLASH_PAR` set), else 0 | independent engines behind one port. Each conversation stays on one engine for its prompt cache. Values: N / auto = one model copy per card; mixed or `2+1` = a TP2 engine on the two least-used cards with peer access, plus a one-card engine on each other card; 0 = tensor parallel over all cards. Qwen4 on 3 cards, 2.4.0 release suite: mixed 956 / 2,123 tok/s aggregate at 4 / 16 streams vs TP3 881 / 1,820, but one stream alone 459 vs 551 tok/s (about -18 %): `QE_REPLICAS=0` for a single user |
| `QE_REPLICA_WEIGHTS` | 3,1 for a TP2 + one-card set | capacity of each engine, biggest first. Placement compares the requests in flight per unit of capacity |
| `QE_REPLICA_PF_TPS` | 10700,15400,19000 | prefill tok/s the placement assumes: one card; TP2; TP2 with D3 (from 6,144 new tokens) |
| `QE_REPLICA_LOAD_S` / `QE_REPLICA_MOVE_S` | 0.75 / 0.75 | the placement picks the engine with the lowest estimated time to the first token: uncached tokens / prefill rate + LOAD_S per request in flight per unit of capacity. A conversation moves off the engine holding its cache only when another engine is faster by more than MOVE_S |
| `QE_REPLICA_START_TRIES` | 3 | starts of an engine of a mixed set that never came up before it is left off (the others keep serving) |
| `QE_REPLICA_LOG` | 0 | 1 = one log line per routing decision |

`FLASH_DFLASH_URL` sets a mirror for the download of the DFlash2 drafter, `QE_DFLASH_DIR` and `QE_DISK_CACHE` the folder it goes to.

## Qwen3.8-27B

The main ones (until 2.7.2 this table was on the [model page](models/qwen3.8-27b.md)):

| setting | default | what it does |
|---|---|---|
| `QE_MAX_SEQS` | `16` | conversations kept in the KV pool, 1 to 32 on any card count. With dynamic slots (default) a slot's state is taken from the KV pool only while it is used, so the max costs no context (one card: 204,800 tokens per conversation at 16 instead of 57,344); with `QE_SLOT_LAZY=0` a start whose cards cannot hold that many lowers it (logged). For long conversations on one card use 1 to 4. More open requests than slots are parked beyond the seats (`--park`). `32` seats 32 at once, but leaves a smaller KV pool (2 cards: 417,792 against 623,616 tokens; one 262,144-token conversation still fits, two very long ones at once do not) |
| `QE_SLOT_LAZY` | `1` | dynamic slots: slots beyond the first get their recurrent state from the KV pool's top on first use and give it back when the pool needs room and they hold nothing; `0` = every slot's state at start (2.0; `QE_DYN_SLOTS=0` / `FLASH_DYN_SLOTS=0` too). Needs the VMM pool (`QE_VRAM_ADAPT`); off on Windows |
| `QE_DYN_WARM_S`, `QE_DYN_WARM_TOKENS` | `10`, `4096` | dynamic slots: how long an idle conversation with two or more requests (or this many tokens) counts as likely to come back; a new conversation then gets a fresh slot instead of overwriting it |
| `QE_ADMIT_BY_LIMIT` | `1` | a running conversation is counted at admission with at most its reply's `max_tokens` + 1,024 tokens of growth (else 8,192); `0` = always 8,192 |
| `QE_ARCH_REPLY` | `1` | a conversation's next turn that leaves its cached tokens only inside its last reply (a client that sends another assistant text or drops the reasoning) no longer copies the whole conversation to the host archive first; `0` = copy it, as before |
| `QE_ARCH_SUBS` | `2` | 27B: recurrent-state checkpoints an archived conversation keeps besides its end state (1 to 4; each is about 151 MB of host RAM). With many agents at once, `1` lets the host archive hold about a third more conversations; the second one is what an edited or retried last turn resumes from |
| `QE_ARCH_DEMOTE` | `1` | 27B: an archived conversation whose next turn replaced its last reply (a client that sends another assistant text) goes first when the archive needs room, instead of being kept as recently used; `0` = keep it as before |
| `QE_SNAP_DEMOTE` | `1` | 27B: when a prompt-end state is saved, the same slot's older prompt-end states of that conversation (its earlier turns) go first when the state store needs room, instead of aging like the live ones; with many conversations per slot count a waiting turn no longer loses its own state. The resume point of a repeated prompt and of a fork is kept. `0` = plain least-recently-used order, as before |
| `QE_DF_BATCH` | `2` on one card, `0` on more | batched steps of up to this many conversations draft with [DFlash2](models/qwen3.8-27b.md#dflash2-block-drafter-27b-on-when-it-fits) (one context ring each, 43 MB per card); `0`: batched steps draft with MTP |
| `QE_DRAFTER` | `auto` | drafter of a conversation that decodes alone: `auto` loads [DFlash2](models/qwen3.8-27b.md#dflash2-block-drafter-27b-on-when-it-fits) when the requested context and slots fit with it (logged, with the `--max-ctx` that would fit); since 2.1 one card started without `--max-ctx` loads it and serves the largest context that fits next to it (166,912 tokens on 24 GB; an explicit `--max-ctx` above that runs MTP with the larger context, e.g. `--max-ctx 204800`), `dflash2` always (context shrinks to fit), `mtp` never (no download) |
| `QE_DFLASH` | – | path to a local DFlash2 checkpoint (directory or file) instead of the download |
| `QE_KV_BITS` | `8` | `4`: 4-bit KV cache (opt-in, not lossless against FP8): about 1.5x the context on small cards; `--lsa` is then off (logged); see [Smaller cards](hardware.md#gpus) |
| `QE_HEAD4R` | `16` | 27B verify head: INT4 screen + exact BF16 rescore of the top N per row (pinned host RAM); `0` = INT8 head |
| `QE_RESERVE_GB` | `1.5` | VRAM per card left outside the KV pool; e.g. `1.5,3,1.5` for a desktop on GPU1 |
| `QE_KV_ARCHIVE_GB` | by host RAM: at least `32` where it fits (64.5 GB on 256 GB; [archive size](advanced.md#archive-default)) | host-RAM archive of conversations; `0` = off; a set value wins |
| `QE_PREFIX_GB` | `8` (less below 64 GB of RAM) | host RAM for pinned system prompts |
| `QE_COMM` | `auto` | prefill transfer path: `auto`, `p2p`, `ce`, `host` |
| `QE_FETCH_ASSETS` | `1` | `0`: no downloads at start: not the tuned MTP head and draft ranking, not the DFlash2 drafter (MTP drafts only), not the `--lsa` index map (full attention) |
| `QE_PAUSE_TIMEOUT_S` | `900` | seconds a reply may wait for GPU memory another process holds before it ends with an error, counted from when that wait began: one that cannot continue, or a paused one that cannot resume because the KV cache gave memory back; a reply paused only to make room for another start has no deadline |
| `QE_DECODE_COMM` | `auto` | decode collectives: `auto` (timed on real decode steps at start-up, cached; keeps P2P or the host path per mode), `remeasure`, `p2p`, `host`; as on [Flash-Next](models/qwen3.8-flash-next.md#settings) |
| `QE_HOST_RESERVE_GB` | max(8, 8 % of RAM) | at start only: RAM the host-RAM plan leaves to the system and the desktop when it sizes the archive and the pinned prompts |
| `--disk-cache DIR` | off | **wears out the SSD**, each save writes the whole conversation again ([warning](advanced.md#disk-cache)); persistent prompt cache that survives restarts (Flash-Next: experimental, since 1.3.5.3) |
| `--disk-eager` | off | with `--disk-cache`: also write each conversation after every reply (NVMe wear: the whole file per turn) |

All of them:

| variable | default | what it does |
|---|---|---|
| `QE_YARN` | auto | YaRN RoPE factor: unset = `--max-ctx` / 262,144 above 262,144 (else native RoPE, or the factor of a `rope_type: yarn` config.json); `<factor>` sets it (also at 262,144); `0` = native RoPE. See [Context up to 1M tokens](advanced.md#context-up-to-1m-tokens-yarn-opt-in). |
| `QE_KV_BITS` | `8` | `4`: the 4-bit KV cache (rotated rows, 32 values per fp16 scale; MTP layer FP8): 1.6-1.7x the KV pool for more context on small cards, KL against a bf16 cache 4.4e-3 vs FP8 1.5e-3. Not with `QE_LSA` or `QE_KV_FP8=0`. See [Smaller cards](hardware.md#gpus). |
| `QE_LSA` | off | `auto`: the released index map, downloaded once and cached (as `--lsa`); or the path of a D-LSA index map (safetensors, or the released `.pt`): sparse attention in the 16 attention layers for long contexts (`--lsa` wins). See [Sparse attention for long prompts](#sparse-attention-for-long-prompts-opt-in). |
| `QE_LSA_PF_MIN` | `65536` | With `QE_LSA`: prompt rows from this position on attend sparsely; before it the full attention runs (faster there, exact). |
| `QE_LSA_DEC_MIN` | `196608` | With `QE_LSA`: decode steps from this context length on attend sparsely. |
| `QE_LSA_DIR` | `$QE_DISK_CACHE/lsa`, else `~/.cache/qengine/lsa` | Where `--lsa` keeps the downloaded, converted index map. |
| `QE_LSA_URL` | the pinned release URL | Download the index map from a mirror instead (the sha256 check stays). |
| `QE_LSA_MODE` | auto | With `QE_LSA`: `block` (4-key blocks, 2,048 keys per token; default below `--max-ctx 1M`) or `dlsa` (content buckets, 4,096 keys; default from 1M). Any other value runs `dlsa`, without a warning. |
| `QE_LSA_STATS` | `0` | `1`: with `QE_LSA`, print how many rows took the exact fallback since the last report. | To see whether a workload leaves the sparse path. |
| `QE_LSA_TC`, `QE_LSA_FASTSEL`, `QE_LSA_FB_SPLIT` | `1` | With `QE_LSA`: the tensor-core attention kernel, the fast selection and the split fallback in decode. `0` uses the slower variant of each. | `0` only to rule one out while debugging. |
| `QE_LSA_SEL_ROWS` | `64` | With `QE_LSA`: rows per pass of the older selection path and of the fallback scoring. | Rarely. |
| `QE_LSA_QK16` | `0` | With `QE_LSA`: `1` computes Q K^T in fp16. No faster in my measurements, with twice the error. | Only for kernel measurements. |
| `QE_POOL_TOKENS` | auto | KV pool size in tokens (default: all free memory). |
| `QE_SLOTS` | unset | Legacy: `a,b,c` = that many slots sharing a KV pool of a+b+c tokens (it replaces `QE_MAX_SEQS` and `QE_POOL_TOKENS`). |
| `QE_POOL_MIN_HEAD` | `2048` | Least headroom in tokens a conversation's KV region grows by when the pool is tight (or 1/16 of the conversation, if larger). |
| `QE_ADMIT_HEADROOM` | `8192` | KV tokens reserved per running sequence when admitting a new one. |
| `QE_VRAM_CHECK_MS` | `200` | How often a running server looks at the cards' free memory, to react when another program takes VRAM. |
| `QE_VRAM_CHUNK_MB` | `64` | The KV pool is held in chunks of this size, so it can shrink and grow back when another program takes VRAM and gives it up. |
| `QE_VRAM_ADAPT` | `1` | The KV pool shrinks when another program takes VRAM while serving and grows back when it is free again. `0` = off. |
| `QE_VRAM_NVML` | `1` (Windows) | free VRAM for reserves and pools is the smaller of CUDA's figure and the driver's (NVML): under WDDM CUDA's does not count what other programs (the desktop) hold on a card. `0` = CUDA's alone. Every model; Linux: not used |
| `QE_VRAM_LOW_MB` / `QE_VRAM_TARGET_MB` | `384` / `1024` (scaled down with a `QE_RESERVE_GB` below 1.5) | Free memory per card below which the KV pool gives memory back / up to which it gives it back. |
| `QE_SLOT_FIT_LOG` | `0` | `1`: log how the sequence slots were fitted to the memory at start. |
| `QE_P2P` | auto | `0` forces the host-memory communication path (every collective through pinned host memory). |
| `QE_DECODE_COMM` | `auto` | decode collectives: `auto` = time real decode steps on both paths at start-up (cached) and keep P2P or the host path per mode; `p2p` = SM stores into the peers' memory; `host` = the host path: the same kernels as without peer access (`QE_P2P=0`), each card writes its words once into pinned host memory and the others read them, while peer access stays on for prefill; `remeasure` = auto without the start-up cache; see the `[comm] decode collectives` line. |
| `QE_COMM_CACHE` | `1` | start-up cache of the link probe and the decode calibration: `0` off, `refresh` measure again and rewrite. |
| `QE_MTP_FILE` | auto | MTP head file. INT4 checkpoints (and Flash-Next): `model_mtp_ft.safetensors` from the model directory, else the copy the server downloaded into `~/.cache/qengine/assets`; INT8 checkpoints (unless `QE_INT8_MTP_FT=1`) and without that file: the checkpoint's own `model_mtp.safetensors`. |
| `QE_TOKEN_RANK_FILE` | auto | Token ranking of the MTP draft vocabulary (default: `<model dir>/token_rank.bin`, else the server's downloaded copy in `~/.cache/qengine/assets`). |
| `QE_FETCH_ASSETS` | `1` | `0`: the server downloads nothing at start: not the missing `model_mtp_ft.safetensors` / `token_rank.bin` from the release 2.4.0 (it only logs a warning), not the DFlash2 drafter (MTP drafts only, one line), not the `--lsa` index map (full attention, one line). `HF_HUB_OFFLINE=1` also stops the DFlash2 download. |
| `QE_FETCH_WAIT_S` | `120` | Seconds the server start waits for the asset download; after that it starts with the stock head and the download finishes in the background for the next start. | Raise it to always start with the tuned files on a slow link; `0` = never wait. |
| `QE_DFLASH_DIR` | `$QE_DISK_CACHE/dflash2`, else `~/.cache/qengine/dflash2` | Where the server keeps the downloaded DFlash2 drafter. |
| `QE_ASSETS_DIR` | `~/.cache/qengine/assets` | Where the server keeps the downloaded `model_mtp_ft.safetensors` / `token_rank.bin`. |
| `QE_ASSETS_URL` | `https://github.com/bpx03/QEngine/releases/download/v2.4.0` | Download those files from a mirror instead (the `SHA256SUMS` check stays). |
| `QE_TUNE_FILE` | `$XDG_CACHE_HOME/qengine`, else `~/.cache/qengine`, one file per model and setup | Both models: the GEMM tuning table written at the first start on a card count. It is keyed by the GEMM code (since 2.2; before, every new version tuned again), so an upgrade that leaves the GEMM kernels unchanged keeps the stored choices (no retune). On Windows the folder is `.cache\qengine` inside the QEngine data folder. Starts with images on and off share one table (the key has no CUDA runtime version; a table written by 2.2.0 is taken over without a retune); the newest 8 tables per model are kept. A path uses that file; `off` or `0` = no table (tuned again at every start). |
| `QE_TUNE_RETUNE` | `0` | Both models: `1` tunes the GEMMs again and overwrites the table (e.g. after a hardware change the table's key does not see). |
| `QE_GEMM_TUNE` | 27B `1`; Flash-Next and Qwen4-35B-A3B `0` | `1`: the GEMM tile of each shape is picked by timing the candidates at the first start (stored in the table above); `0`: the cost model's pick, without timing, the same in every process (as fast for the Flash-family shapes). |
| `QE_KV_SCALES` | unset | Safetensors file with `k_scale` / `v_scale` for a checkpoint without FP8 KV scales, e.g. the `model.safetensors` of the 27B INT4 checkpoint. Without them the KV cache is bf16: half the pool, no KV position split. |
| `QE_INT8_MTP_FT` | `0` | INT8 checkpoints: `1` uses the fine-tuned MTP head (`model_mtp_ft.safetensors`, trained on INT4 outputs) instead of the checkpoint's own. An explicit `--mtp-file` always wins. |
| `QE_DRAFT_VOCAB` | `98304` | Draft vocabulary of the 27B draft heads: the most frequent tokens (`0` = full vocabulary). The DFlash2 drafter uses all of them (98,304 reaches the full vocabulary's acceptance; 65,536 before); MTP drafts use the first `QE_MTP_VOCAB` of them. Drafts only: outputs are unchanged. |
| `QE_MTP_VOCAB` | `65536` | Most frequent tokens the 27B MTP draft head scores (a part of the `QE_DRAFT_VOCAB` rows, no second copy); larger costs batched decode speed (c=8 -1.4 % at 98,304). |
| `QE_DF_UNARY_EXACT` | `1` | One card with the INT4 verify head (`QE_HEAD4R` > 0): the DFlash2 selector scores its 16 candidates per draft from the exact BF16 head rows (the verify head's pinned host rows, about 1.2 MB over PCIe per block) instead of the INT4 draft head; more drafts accepted, outputs unchanged. `0` = INT4 scores (also the multi-card path). On a card behind a narrow PCIe link (x4 / x8 chipset slot) try `0`. |
| `QE_DRAFTER` | `auto` | 27B: the drafter of a conversation that decodes alone. `auto` loads DFlash2 when the requested context fits next to it; since 2.1 one card started without `--max-ctx` loads it and serves the largest context that fits (166,912 tokens on 24 GB), and an explicit `--max-ctx` above that runs MTP with the larger context (start-up line with the `--max-ctx` that would fit). `dflash2` always (the context shrinks to fit), `mtp` never (no download). See [DFlash2](models/qwen3.8-27b.md#dflash2-block-drafter-27b-on-when-it-fits). |
| `QE_DF_BATCH` | `2` on one card, `0` on more | Batched steps of up to this many conversations draft with DFlash2, each with its own context ring (see [DFlash2](models/qwen3.8-27b.md#dflash2-block-drafter-27b-on-when-it-fits)); `0` = batched steps draft with MTP. |
| `QE_DF_SIB` | `1` | 27B on one card, greedy replies: when the DFlash2 drafter is unsure about the first three drafts, a step verifies four drafts plus the drafter's second choice for each of the first three positions, in the same 8 rows; when a second choice is right the step keeps one more token. Same text as without it. About 3.5 % faster on mixed prompts (1.5-2.7 % at 32K-96K). `0` = plain 7-draft steps. |
| `QE_DF_SIB_TW` | `0.5` | The confidence below which a step verifies second choices (product of the drafter's top probabilities at the first three positions). |
| `QE_DF_SIB_MAXPOS` | unlimited | Second-choice steps only below this context length. |
| `QE_DF_MTPKV_DEFER` | `1` | 27B DFlash2 steps keep the MTP layer's cache with one pass per ~16 accepted tokens instead of one per step; the cache is completed before anything else reads it (batched steps, a second conversation, grammar), so outputs and MTP drafts are unchanged. `0` = one pass per step. |
| `QE_SNAP_ASYNC` | `1` | The state at the end of a prompt is copied to the host beside the first decode step instead of before it (about 6 ms less to the first token on one card, 2 ms on three; 16 MB of VRAM per card for the staged convolution rings). `0` = the copy before the first step, as before. |
| `QE_SNAP_DEMOTE` | `1` | 27B: when a prompt-end state is saved, the same slot's older prompt-end states of that conversation (its earlier turns) go first when the state store needs room, instead of aging like the live ones; with many conversations per slot count a waiting turn no longer loses its own state. The resume point of a repeated prompt and of a fork is kept. `0` = plain least-recently-used order, as before |
| `QE_SNAPSHOTS` | auto | 27B: size of the prompt-cache state store (snapshots of the recurrent state, about 150 MB of pinned host RAM each): by default up to 8 per slot while they take at most 8 % of the host's RAM (or of a container's memory limit), at least 4 per slot and at least 32; a number sets it |
| `QE_ARCHIVE_WAIT_S` | `30` | 27B: at start-up the engine waits up to this many seconds for the pinned host archive and the prompt-cache state store to finish pinning before it serves (it stops waiting early when host memory is short or a registration is slow); pinning that ran on while serving could hold a decode step for one slab registration. Pinning left after the wait runs only while the engine is idle, so under steady load new archives use pageable memory meanwhile. `0` = no wait (the state store then also pins only as it fills) |
| `QE_SAMPLE_PAR` | `1` | Sampled replies: a step's verify rows are sampled and accepted in parallel; same tokens. Both models, see the [Flash-Next table](#qwen38-flash-next). `0` only for debugging. |
| `QE_HEAD4R_DEDUP` | `1` | With the INT4 verify head: the exact BF16 rescore reads each candidate row once for all rows of a step that share it; same results. `0` only for debugging. |
| `QE_DF_PLAIN` | `1` | With lookup drafts on: DFlash2 block steps run a CUDA graph without the lookup's conditional node; same results. `0` only for debugging. |
| `QE_DF_ATTN_MMA` | `1` | DFlash2 drafter attention on tensor cores. `0` = the older per-key loop (only for debugging). |
| `QE_GEMV_NW_RULE` | `1` | One card: the split rule for three INT4 GEMV shapes (DeltaNet input, full-attention qkv, the INT4 verify head), the same split for every row count. `0` only for debugging. |
| `QE_AR1_SPLIT` | `1` | One card: the residual add and norm after each layer spread each row over several blocks; same results. `0` = one block per row (only for debugging). |
| `QE_DN_CPT` | `3` | Batched DeltaNet verify core: `3` = the segmented core with padded rows (bit-identical, faster with several conversations); `2` / `4` / `5` other variants of it; `0` = the core used before 1.3.6. Only for debugging. |
| `QE_DN_CORE3_PAD` | `1` | Padded rows in the older batched DeltaNet core (used when `QE_DN_CPT=0` or the segmented core does not fit); bit-identical. `0` only for debugging. |
| `QE_DEC_GEMM` | `33` | Batched decode passes of at least this many rows use the W4A8 GEMM instead of the GEMV (`0` = off). |
| `QE_DEC_D8` | `17` | Since 2.4: batched decode passes (draft verification, several conversations) of at least this many rows run their INT4 matrices, the verify head's screen included, on a W4A8 decode GEMM that reads each weight once for all rows (one card at 32 rows 28.1 instead of 32.1 ms per step; up to 32 rows the smallest matrices keep the 16-bit GEMV). Next-token KL of these passes against the 16-bit path 5-7e-4. Greedy text: single-stream replies are unchanged; batched replies change, and which passes reach the row threshold depends on how many requests share a step, so the same 8 parallel greedy requests gave the same text only 4 of 8 times between two runs. With `0` (the 2.3 rules) the 8 batched replies equal the single-stream ones 8 of 8 and repeat 8 of 8 (2 cards). A check that needs reproducible batched greedy text sets `QE_DEC_D8=0`. `0` = off (the 2.3 rules). |
| `QE_D8_MAX` | `64` | With `QE_DEC_D8`: most rows of one such pass (17 to 64; values outside are clamped with a log line). `56` = the range of the first version (passes of 57-64 rows on the older INT8 GEMV path). |
| `QE_D8_GLUQ` | `1` | With `QE_DEC_D8`: the gate/up GEMM's epilogue also writes the INT8 activations the down GEMM reads next (same values, one pass less). `0` only for debugging. |
| `QE_LOOKUP` | `1` | Lookup drafts from the token history (`0` = off). |
| `QE_HOST_CE` | `2` | Without P2P: the prefill all-reduce copies its rows through pinned host memory by DMA (3 cards, and 2 cards unless `QE_HOST_CE_2C=0`). `1` uses the driver's peer copies, `0` the pre-1.3.4 path. |
| `QE_HOST_CE_2C` | `1` | 2 cards without P2P: the prefill all-reduce takes the host-staged copy-engine path of `QE_HOST_CE` (faster prefill, decode unchanged, about 63 MB more VRAM per card). `0` = the older path (SM loads and stores on mapped host memory). |
| `QE_KV_SPLIT` | auto | Position split of the KV heads 1 and 2 (3 cards with P2P only); `0` = the old layout. |
| `QE_STEER`, `QE_STEER_DIR`, `QE_STEER_DEFAULT` | - | Activation steering (Qwen3.8-27B, Flash-Next, DeepSeek-V4.1-Flash, GLM-5.3-Flash, Inkling-2-Mini, Mistral 5 Nano, Muse Glimmer 1.5), see [Activation steering](advanced.md#activation-steering). |

**One or two cards (27B).** Every slot holds its DeltaNet state (on one card about 0.3 GB, the KV pool of about 9K
tokens). On one card the default `QE_MAX_SEQS=16` starts, but the slots leave each conversation only a small part of
the context, and when they would leave the pool under a 32K context the start lowers their number (logged). Any value
from 1 to 32 is accepted on any card count and lowered the same way. For long
conversations on one card use `QE_MAX_SEQS` between 1 and 4, leave `--vision` off, and lower `QE_RESERVE_GB` (e.g.
`1.0`) only if you need a bit more context. The
three-card-only optimizations (KV position split, copy-engine all-reduce with P2P) switch off by themselves on other
counts; 2 cards without P2P use the host-staged copy-engine all-reduce (`QE_HOST_CE_2C`).
Pick cards that do not drive a desktop: a display takes 1-2 GB of VRAM and the KV pool shrinks accordingly.

`QE_DFLASH_URL` sets a mirror for the download of the DFlash2 drafter, `QE_DFLASH=<folder or file>` names a copy of your own.

### Sparse attention for long prompts (opt-in)

**Trade-off.** You gain speed on long prompts: a 512K prompt about 2× faster, 1M about 3×, decode at 1M about 2×.
Below a prompt position of ~64K and a context of ~192K nothing changes, because the full attention runs there. You
give up exactness: each token reads 2,048 to 4,096 of its keys, which carry about 60–80 % of the full attention
weight in my measurement on real prompts. I checked it on two retrieval tasks at 128K and 512K and one needle at
1M, where it gave the same answers as the full attention; I did not run RULER or measure reasoning quality over
long documents. Only one conversation at a time benefits, the KV pool is about 0.5 GB per card smaller, and it needs
P2P and the FP8 KV cache, up to 1.87M tokens. It builds on YaRN (above), which is static for the whole server: keep
long documents on a server of their own.

At these lengths most of the 27B prompt time is attention: every token reads every key before it, which is two
thirds of the prompt time at 512K and four fifths at 1M. `--lsa MAP` switches the 16 attention layers to sparse
attention after Latent Sparse Attention ([arXiv 2610.42147](https://arxiv.org/abs/2610.42147), a design by
Prefrontal AI and ETH Zürich; QEngine has its own CUDA kernels for it). Every 4 keys get a 64-dimensional index key
from the released index map; a token scores them and attends to the best ones, the 512 most recent keys and the
first 4 tokens, with one list for all heads. The selection runs on the GPUs. Two ways to group the keys:

- `--max-ctx` below 1M: blocks of 4 consecutive keys, 2,048 selected keys per token (block-sparse).
- `--max-ctx 1M`: buckets of about 8 keys grouped by content inside each 512-key block (D-LSA), 4,096 selected keys
  per token.
- `QE_LSA_MODE=block` or `dlsa` picks one (for example `block` on a 1M server whose prompts stay near 512K).

```bash
server/run.sh --port 8080 --model models/Qwen3.8-27B-INT4 --max-ctx 1M --lsa
# Docker: -e QE_EXTRA_ARGS="--max-ctx 1M --lsa" (or -e QE_LSA=auto), with the qengine-cache volume mounted
```

The index map is the distilled one released with the paper: file
`qwen38_27b__long-16k-1M-heavy-key-and-query-d2048.pt` (6.3 MB) of the GitHub release `d-lsa-weights-v1` of
[Prefrontal-AI/latent-sparse-attention](https://github.com/Prefrontal-AI/latent-sparse-attention/releases/tag/d-lsa-weights-v1),
a repository under the Apache-2.0 license. QEngine does not ship it. On the first start with `--lsa` the server
downloads it from that pinned URL, checks its sha256, converts it to safetensors (in plain Python: the file's
pickle is read by a restricted reader that accepts only the names a tensor dictionary needs, so nothing in the file
runs, and torch is not needed), checks the result's sha256 too, and keeps it in `~/.cache/qengine/lsa`. Later starts
use the cached file without network. The start-up log names the map, its source and the cache path:
`LSA: map qwen38_27b_d2048.safetensors (...) from the cache /root/.cache/qengine/lsa/qwen38_27b_d2048.safetensors`.

- In Docker the file goes into the `qengine-cache` volume (`/root/.cache/qengine`), so only the first start of a
  new volume downloads it; the image itself does not contain it.
- Where it is kept: `QE_LSA_DIR`, else `$QE_DISK_CACHE/lsa` (also set by `--disk-cache`), else
  `~/.cache/qengine/lsa`.
- The first start waits at most `QE_FETCH_WAIT_S` (120 s) for the download; if it takes longer, that start runs
  with the full attention and the map is used from the next start.
- Without network (or with `QE_FETCH_ASSETS=0`) and no cached map, the server starts with the full attention and
  logs `LSA: off: ...` with a `curl` line: put the `.pt` into the cache directory and start again, and it is
  converted there without network. `QE_LSA_URL` points the download at a mirror (the sha256 check stays).
- `--lsa MAP` (or `QE_LSA=MAP`) still takes a converted safetensors map; a `.pt` path is converted into the cache.
  `tools/lsa/convert_map.py` (torch) writes the same file byte for byte.
- A checkpoint other than Qwen3.8-27B (INT4 or INT8) has no released map: `--lsa` logs that and the server runs
  with the full attention. Flash-Next ignores `--lsa`; it has its own sparse indexer.

Measured on 3 RTX 3090 cards (a development build of 1.3.5), same prompts as above, `--max-ctx 1M`:

| prompt | prompt time without / with `--lsa` | decode, single stream, without / with `--lsa` |
|---:|---:|---:|
| 524,288 tokens | 225 s / 114 s (D-LSA), 103 s (block) | 155 / 234 tok/s (both) |
| 1,040,000 tokens | 736 s / 239 s (D-LSA) | 106 / 227 tok/s |

It is lossy: a token reads a few thousand of its keys. In my retrieval check (8 hidden key-value facts and 2
chains of variables in one 128K and one 512K document, greedy) both modes gave the same answers as the full
attention. For the D-LSA mode the paper reports, on Qwen3.8-27B, long-context scores (RULER, and its own PaperTrail
set) within 5 points of full attention up to 1M tokens (its setup: BF16 KV cache, YaRN factor 40); it does not cover
the block mode, which uses the same index map without the paper's training for blocks.

- Prompt rows before position 65,536 and decode steps below 196,608 tokens of context use the full attention,
  which is faster there (`QE_LSA_PF_MIN`, `QE_LSA_DEC_MIN`).
- One conversation at a time uses it: the index belongs to the conversation whose long prompt (past position
  65,536) came last, and only a long prompt of another conversation takes it over. Short requests (also in the same
  slot), batched decode steps and requests that run on a pinned shared system prompt use the full attention and
  leave the index alone. The conversation keeps its index when it comes back from the archive (after an eviction
  or a pause) with its tokens unchanged.
- With two long conversations taking turns, the one that does not hold the index decodes with the full attention,
  and each switch rebuilds the index from the KV cache (logged as `LSA: index moves`): 0.6 s for a 246K-token
  conversation in my measurement, so about 2.6 s at 1M.
- About 0.5 GB per card at `--max-ctx 1M` (index and selection buffers; block mode below 1M up to twice the index);
  the KV pool is that much smaller (one 1M conversation still fits on 3 cards). The mode and the buffers follow
  `--max-ctx` and what the pool can hold: on 2 cards `--max-ctx 1M` is lowered to what the pool holds (560,128 tokens
  in my measurement on two 24 GB cards), and the
  sparse attention then runs in block mode with buffers for that context.
- Needs peer access (P2P) between the cards (up to 4), the FP8 KV cache (the default), a context of at most
  1,874,943 tokens, a card split that keeps each group of query heads sharing a KV head on one card (the default
  splits do; `QE_KV_SPLIT=0` on 3 cards or uneven `QE_SPLIT` weights do not), and room in the KV pool for one
  conversation above the native 262,144 tokens. Otherwise the server starts with `LSA off: <reason>` in its log and
  uses the full attention.

<a id="qwen38-27b-1"></a>

## Mistral 5 Nano

The main ones (until 2.7.2 this table was on the [model page](models/mistral-5-nano.md)):

| setting | default | what it does |
|---|---|---|
| `--model <dir>` (Docker `QE_MODEL`) | – | the checkpoint directory (`params.json`, `tekken.json`, `consolidated-*.safetensors`) |
| `QE_DEVICES` | every GPU, at most four | [one](models/mistral-5-nano.md#one-card) (e.g. `0`), [two](models/mistral-5-nano.md#two-cards) (e.g. `0,2`), three or [four](models/mistral-5-nano.md#four-cards) cards; one library for all of them since 2.7.3 |
| `M5_GDP` | `int8` | `int8`: fast mode; `bf16`: original mode |
| `M5_KV` | `split`; on one and two cards `ram` | `split`: K/V rows split over the cards (one card: all on it); `copy`: a full copy on every card (three or four cards); `ram`: K/V rows in host RAM ([above](models/mistral-5-nano.md#context-and-memory)) |
| `M5_SLOTS` | `32` | conversations served at once (1-32, at most `M5_ROWS`; [one card](models/mistral-5-nano.md#one-card): 16 fit with the default context); more wait in the queue |
| `M5_ROWS` | `32` | rows a decode step can have: `8`, `16` or `32`. Fewer need less VRAM (`8`: about 0.35 GB and 200 bytes per token of context less on each card) and run at most that many conversations at once |
| `M5_LOOKUP` | `1` | lookup drafts beside the MTP drafts; `0`: off |
| `QE_RESERVE_GB` | `0.75` GiB per card, `1.25` on a card that drives a display | GB each card keeps free beside the K/V pool; one value or one per card, e.g. `0.8,2,0.8` |
| `QE_KV_ARCHIVE_GB` | by host RAM, at least `128` where it fits | host RAM for idle conversations, in GiB; `0` = off |
| `QE_VISION_WAIT_S` | `600` | how long an image request waits for free pool pages before HTTP 503 |
| `QE_VISION_DTYPE` | `fp16` | precision of the image encoder; `bf16`: as up to 2.6.2, `fp32`: the reference, slower |
| `QE_READ_AHEAD` | `1` | after a start the server reads the system prompts and tools of the last three conversations again, from token ids it keeps on disk ([details](engine-settings.md#mistral-5-nano)); `0`: off, nothing is kept |

The [model page's settings table](models/mistral-5-nano.md#settings) has the settings most people need. All of them:

| setting | default | what it does |
|---|---|---|
| `M5_GDP` | `int8` | `int8`: fast mode (the recurrent layers' projections in INT8, one scale per 128 inputs, computed at load; 8-bit activations in some prefill steps); `bf16`: original mode, the projections as published. Any other value stops the start |
| `M5_KV` | `split`; on one and two cards `ram` | `split`: each card holds the K/V rows of its share of the positions (a third on three cards, all of them on one); `copy`: every card holds all of them (three or four cards; shorter contexts, 2.5-2.9 % faster with 8 or 32 conversations); `ram`: K/V rows in host RAM, index rows and a row cache on the cards ([model page](models/mistral-5-nano.md#context-and-memory)) |
| `M5_KV_RAM_TOKENS` | what VRAM and host RAM allow | `M5_KV=ram`: the pool of all conversations together, as positions (`4000000`, `500K`, `4M`) or as GiB of host RAM (`20G`); a million positions take 4.75 GB in the default format. On one card the room it needs on the card is taken before the experts get the rest, so a larger pool leaves fewer experts there (since 2.7.3; before, it could only make the pool smaller). A value that does not parse stops the start |
| `M5_KV_BITS` | `8` | format of the K/V rows: `8` = FP8 as published, `4`, `16` ([what they cost](kv-cache.md#format)). The keys of the index stay FP8 in every format. Since 2.7.3; `--kv-bits` sets it |
| `M5_MTP` | `5` | the most drafts of a step, 0 to 5. `0`: no drafts of any kind, also none copied from the text, and the MTP layer is not loaded. The server sets it from `--mtp-k`; `--drafts off` is the same as `0`. Since 2.7.3 |
| `M5_KV_CACHE_ROWS` | `32768` | `M5_KV=ram`: K/V rows per layer that each card keeps in its cache (at least 256); fewer leave more VRAM for the pool and read more rows from host RAM |
| `M5_KV_SPLIT` | `auto` | `M5_KV=ram` on 3 cards, Linux: how the index rows are divided. `auto`: equal thirds, or shares by the free VRAM of the cards when thirds would hold much less than `M5_KV_RAM_TOKENS` asks for (or less than two whole contexts); `equal`: always thirds; `4,1,4`: these shares for cards 0, 1, 2. Unequal shares make room for more long conversations beside a busy desktop and decode 12-16 % slower (measured on 2.6.1) |
| `M5_COLD` | two cards: what VRAM needs; three: `0` | routed experts per layer kept in host RAM, the least used first; the cards read them over PCIe. Unset on two cards: as many as needed to keep `M5_COLD_KEEP_GB` free. Set on two cards, the context is worked out from what stays on the cards (since 2.7.2; before, cards with less than about 21 GiB free got 4,096 tokens). Unset on three cards: `0`, but when another program holds so much VRAM that not even a 4,096-token context fits, the server starts with the two-card rule instead (a WARNING line says so; decode speed in this fallback is not measured). No effect on one card, where the start fills the card with as many experts as fit |
| `M5_COLD_KEEP_GB` | two cards: about `2`; `4` with `M5_KV` or `M5_COLD` set | two cards (and three cards in that fallback, `4`): GiB each card keeps free after loading the experts, for the K/V pool and buffers. Unset, two cards keep what the context, a pool for 32 conversations and with `--vision 1` the largest image need. If you set it, the K/V rows stay on the cards unless `M5_KV=ram` is set too. More gives a longer context and puts more experts in host RAM. On one card it is unset: the start works out what the context needs, and a value replaces that |
| `M5_COLD_FOLLOW` | `1` | two cards with experts in host RAM: while a reply is written, the experts from host RAM that were used last stay in VRAM, in memory that only prompts need otherwise. `0`: they are read from host RAM every time. The text is the same. Gain, measured on a development build with two RTX 3090 behind a prompt of 8,193 tokens: one conversation with drafts 256 -> 294 tok/s, four conversations 568 -> 643 |
| `M5_PROMOTE` | two cards: `1` | two cards with experts in host RAM: `1` lets experts in host RAM that are used often change places with experts on the cards that are hardly used, between two steps of a reply. `0`: every expert stays where the start put it. The text is the same. Gain with two RTX 3090 on top of the K/V cache in host RAM: 0 to 7 % with one conversation, 7 to 14 % with 4 to 16; long prompts are read 2 to 3 % slower with it. No effect on one, three and four cards |
| `M5_OWN_FFN` | what the pool can spare | fast mode: each card keeps the whole matrices of some layers instead of its share, so less has to travel between the cards while a prompt is read. On three cards all of them take about 0.8 GiB more on each. Unset, the start takes as much of this as the K/V pool can spare without a shorter context, and the log says what it chose; on two cards, where the start puts experts into host RAM, it stays off, and on one card there is nothing to share. `0`: never; `1`: without the four dense layers (about 0.6 GiB); `2`: all; `3`: only the output projections of the recurrent layers (about 0.1 GiB). The sums are rounded in another place, so a greedy reply can differ between two values. Gain, measured on a development build with three RTX 3090: pieces of a prompt of 604 to 8,014 tokens are read 7 to 18 % faster with GPU P2P, 15 to 22 % without |
| `M5_SLOTS` | `32` | conversations served at once (1-32, at most `M5_ROWS`; on one card 16 fit with the default context); more wait in the queue. A free slot costs no memory (`QE_MAX_SEQS` sets it too) |
| `M5_ROWS` | `32` | rows a decode step can have: `8`, `16` or `32`. Fewer need less VRAM (`8` instead of `32`: about 0.35 GB and 200 bytes per token of context on each card), and no more conversations than that run at once. On four small cards the start chooses it, like `M5_KV`, `M5_KV_CACHE_ROWS` and `M5_COLD`, unless you set it |
| `M5_VISION_ROOM` | set by the server | Four cards only: what the largest image needs on the card of the image encoder, with room for what the start and the first image take, `card:bytes`. With `--vision 1` the server fills it in, and a card under 20 GB keeps that much free. Nothing to set by hand; `--max-image-pixels` makes it smaller. |
| `M5_WARM` | `1` | a conversation keeps its place in the K/V pool between two messages, so the next one goes on at once; the least recently used one gives it up when another conversation needs the room. `0`: it leaves the pool after every reply and is copied back from the archive for the next message, as up to 2.6.1. The text is the same |
| `QE_RESERVE_GB` | `0.75` GiB per card, `1.25` on a card that drives a display | GB each card keeps free beside the K/V pool; one value or one per card, e.g. `0.8,2,0.8` |
| `M5_LOOKUP` | `1` | lookup drafts beside the MTP drafts: where the reply repeats text from earlier in the conversation (file edits, quoted code), the words that followed there are proposed as drafts; `0`: off |
| `M5_PLAN` | `1` | several conversations at once: the engine chooses the rows and drafts of each step by the speed of the last whole rounds, with step times it learns while it runs. `0`: the rule of 2.6.2. The text is the same, and a conversation that runs alone is not affected. Gain, measured on a development build with three RTX 3090, agents at work: six at once 1,411 -> 1,466 tok/s, four 1,203 -> 1,245; on recorded sessions about 1 %, which is near the noise |
| `M5_START_LINGER_US` | `300` | a request that starts beside running replies: how long, in microseconds, the engine waits for the next call of that start before it computes another round of the other replies. The new request gets its first token sooner. 0 to 5000, `0` = off; anything but a number stops the start. Gain, measured on a development build with three RTX 3090: first token of 24 short messages beside two running replies, median 80 -> 53 ms |
| `M5_PAUSE_MS` | `350` on three cards | while a reply is being written, one chunk of another prompt takes at most about this many milliseconds, so the reply does not stand still for longer. A long prompt beside a reply gets its first token slightly later. `0`: no limit, as in 2.6.2, and the default on one, two and four cards. On one card a limit makes each pause shorter, but there are more of them and the prompt takes much longer. Gain, measured on a development build with three RTX 3090: longest pause of a reply beside a prompt of 199,039 tokens 406 -> 382 ms, first token of the prompt 18.3 -> 18.7 s; beside 598,929 tokens 628 -> 383 ms against the build before the limit, 65.1 -> 66.2 s |
| `M5_ARCHIVE_MIN_TOKENS` | `0` | a conversation with fewer tokens than this behind its shared system prompt is not kept when its reply is done, and its next turn starts from the system prompt; `0`: every one is kept. With many short requests beside a few long conversations e.g. `4096`, so the short ones do not push the long ones out of the archive |
| `M5_LANE_WORKERS` | half of the processor's threads, at most `16` | One card: how many threads compute experts, for prompts and while a reply is written. The rest is for the threads that write the reply and drive the card; more is often slower. At most all but 4; `0`: no threads of its own. The log shows the number (`the processor lane: ... workers`) |
| `M5_LANE` | `1` where the processor can do it | One card: `0` = the processor computes no experts at all, the card reads them from host RAM |
| `M5_LANE_STEP` | `1` from 16 threads with AVX-512 or 20 with AVX2, else `0` | One card: the processor computes experts while a reply is written too. `0`: only for prompts; try it when other programs keep the processor busy |
| `M5_LINKS` | `1` | where the start has chosen GPU P2P, it also times how fast a prompt's data moves between the cards by P2P and through host RAM, and prompts go through host RAM where that is clearly faster. The result is kept in the start-up cache (`QE_COMM_CACHE=refresh` measures again), and a line `steps exchange ..., prompts ...` shows the choice. `0`: not timed, as in 2.6.2; the same when `QE_COMM` names a path or `QE_COMM_PROBE=0` |
| `QE_KV_ARCHIVE_GB` | set by the host's RAM, at least `128` where that fits ([archive size](advanced.md#archive-default)) | host RAM for idle conversations, in GiB; kept below `MemAvailable` minus a margin while it fills; `0` = off (nothing is reused) |
| `QE_READ_AHEAD` | `1` | after a start, and only while nobody asks for anything, the server reads the system prompt and tools of the last three conversations again, so a new session that begins with the same ones gets its first token sooner. For that it keeps them on disk as token ids, from 4,096 tokens on, in `~/.cache/qengine/heads` (Docker: the `qengine-cache` volume), readable only by your user; the messages are never kept there. `0`: nothing is kept and nothing is read, which is what you want for benchmarks. Files from before stay until you delete them. Gain, measured on a development build with three RTX 3090: first token of a first prompt of 21,400 tokens, 19,520 of them known, 1.12 -> 0.15 s |
| `QE_SIDE_EFFORT` | `low` | reasoning effort (`low`, `high` or `max`; `0` = off) for Claude Code's requests on `/v1/messages` that sum up a web page or name a session. Nobody sees their reasoning. The server knows them by their form: a single message, no tools, and Claude Code's own session in `metadata.user_id`. Other clients are not affected. A request that names its reasoning itself (`thinking`, `reasoning`, `reasoning_effort`, `enable_thinking`, `thinking_budget`, `max_thinking_tokens`, `thinking_token_budget`, `custom_params` or `chat_template_kwargs`) keeps its own; `output_config.effort` alone does not count, because Claude Code sends the session's effort there. `0`: they run at the effort of the request or the server, as in 2.6.2 |
| `QE_VISION_WAIT_S` | `600` | `--vision 1`: how long an image request waits for free pool pages for its encode before HTTP 503 |
| `QE_VISION_DTYPE` | `fp16` | `--vision 1`: precision of the image encoder's matrix products. `bf16`: as up to 2.6.2, less accurate at the same speed; `fp32`: the reference, about 4.5 times slower (the tested answers had the same facts) |
| `QE_VISION_CARDS` | all | `--vision 1`: `1` computes every image on one card. By default larger images, and several at once, use more of them |
| `QE_VISION_KEEP_S` | `300` | `--vision 1`: seconds that parts of the encoder's weights may stay in free VRAM after an image; `0`: they leave at once |
| `QE_EXIT_HOOK_S` | `5` | seconds the open requests get to receive their error before the process exits after a device fault (exit code 75, for a restart) |

One library runs on [one](models/mistral-5-nano.md#one-card), [two](models/mistral-5-nano.md#two-cards), three or [four](models/mistral-5-nano.md#four-cards) cards; the start takes the number from the list of cards
(one card on Windows: [by hand](models/mistral-5-nano.md#one-card-on-windows)). On one card `M5_COLD`, `M5_COLD_FOLLOW`, `M5_PROMOTE` and
`M5_KV_SPLIT` do nothing, and the log says so. The other `M5_*` names are for tests and measurements. When a pair of cards has
no peer access (P2P), all exchanges go through pinned host memory, which is slower; the `[comm]` lines at start show the path.
`QE_P2P=0`, `QE_COMM` and `QE_DECODE_COMM` work as on the 27B, except that `QE_DECODE_COMM=auto` follows the link probe and
times no decode steps, and `QE_COMM=p2p` copies with the copy engines, as `ce` does. A context that does not fit the free VRAM (or, with `M5_KV=ram`, the host RAM) is
lowered at start with a `WARNING context reduced` line.

### Mistral 5 Nano on one card on Windows

Not supported: the server refuses one card there, unless the library is named by hand. The settings are those of the one test that I know of ([#220](https://github.com/bpx03/QEngine/pull/220), with a library of 2.7.2), not the fastest ones. In
PowerShell, with the model's folder in `$model`:

```powershell
cd "$env:LOCALAPPDATA\Programs\QEngine"
$env:M5_LANE = "0"
$env:M5_LANE_STEP = "0"
python\python.exe server\app.py --engine-lib build\qmistral5.dll --model $model --cards 0 --max-ctx 65536 --max-seqs 1 --kv-pool 192K --host 127.0.0.1
```

- The driver must let the card use memory that lies in host RAM. If it does not, the start stops with a message that names `HOST_NUMA_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED`.
- Windows takes all of the K/V cache in host RAM at the start, so the example keeps it small: one conversation, 196,608 tokens. The two variables leave the processor out of the computing.
- Use a new PowerShell window for other models, because the variables stay in this one.

## Muse Glimmer 1.5

The main ones (until 2.7.2 this table was on the [model page](models/muse-glimmer-1.5.md)):

| setting | default | what it does |
|---|---|---|
| `--model <dir>` (Docker `QE_MODEL`) | – | the model's folder; the assistant lies beside it |
| `QE_DEVICES` | every GPU | cards to choose from, e.g. `0` or `0,2`; at most three are used |
| `QE_MAX_SEQS` (or `GLIMMER_SLOTS`) | `16` | conversations served at once, 1 to 32; more wait in the queue |
| `QE_KV_ARCHIVE_GB` | 35 % of the RAM | host RAM for idle conversations, in GiB; `0` = none |
| `GLIMMER_POOL_GB` | what is free, less 0.6 GB | card memory for the K/V pool, in GB per card. A smaller value leaves room for other programs |
| `--assistant <dir>` (or `GLIMMER_DRAFTER`) | `<model folder>-assistant` | folder of the assistant; `off`: no drafts, about 1.6 GB more for conversations |
| `GLIMMER_KV` | `8` | format of the K/V cache in the 39 layers that see the last 2,048 tokens: `8`, `16` (Meta's scheme) or `4`. The 13 others always have the 4 bits they were trained with. Since 2.7.3; `--kv-bits` sets it ([what they cost](kv-cache.md#format)) |

The [model page](models/muse-glimmer-1.5.md#settings) has the settings most people need. All of them:

| setting | default | what it does |
|---|---|---|
| `GLIMMER_SLOTS` | `QE_MAX_SEQS`, else `16` | conversations served at once, 1 to 32; more wait in the queue. Each one keeps room for its last 2,048 tokens on the cards (about 0.1 GB), so fewer leave more for long histories |
| `GLIMMER_HOST_GB` | 35 % of the RAM | host RAM for copies of idle conversations, in GB of 10^9 bytes (`QE_KV_ARCHIVE_GB` sets the same in GiB); `0` = none. It is given back when the machine runs low |
| `GLIMMER_POOL_GB` | what is free, less 0.6 GB | card memory for the K/V pool, in GB per card. The pool holds all conversations; a smaller one leaves room for other programs. Without this setting the engine takes the memory of its recorded steps into account, and with a [steering vector](advanced.md#activation-steering) those of steered steps too: the log's `K/V pool … with room for the graphs` line has the final size |
| `GLIMMER_KV` | `8` | as above. `16` and `4` also change the arithmetic of the attention in these layers, so a greedy reply can differ from that of `8`. Another value stops the start |
| `GLIMMER_KEEP_GB` | 0.6 on every card | card memory left free for other programs, in GB, one value per card in the order in which `--devices` names them (e.g. `0.6,1.5,0.6`; not given: 0, 1, 2). The value stays with its card, also when the engine puts the cards in another order or leaves one out. Values below 0.6, and cards without a value, count as 0.6. The K/V pool and, on the middle one of three cards, the copies of old keys and the image tower stop there. The Windows launcher sets 1.5 on a card that drives a display (3-card profile) |
| `GLIMMER_TOWER_AHEAD` | 1; on Windows 1 with 64 GB of RAM or more, else 0 | `1`: the image tower's weights (1.7 GB of pinned RAM) are read behind the start; `0`: by the first image, which then waits for them |
| `GLIMMER_TOWER_REST_S` | 0; on Windows 120 with less than 48 GB of RAM | seconds without an image after which the image tower's weights (1.7 GB of pinned RAM) go back to the system, while nobody asks for anything; the next new image reads them again (about 0.3 s more from the file cache). `0` = keep them |
| `GLIMMER_SPARE_SLABS` | 8; on Windows one per 8 GB of RAM, 2 to 8 | host slabs of 66 MB (pinned) kept free for copies of conversations that end |
| `GLIMMER_HOST_PAGEABLE` | 0; on Windows 1 with less than 48 GB of RAM | `1`: the copies of idle conversations and the spare slabs in ordinary RAM that Windows may page out, instead of pinned RAM. Bringing a conversation back is about 20 % slower (20 instead of 24 GB/s on PCIe 4), and saving one holds the server for the time of the copy (10 GB/s; about 7 ms at the start of each reply). Windows only |
| `GLIMMER_SLAB_WHOLE` | `0` | `1`: each host slab (66 MB) is pinned in one call, as in 2.7.1, instead of piece by piece; every step that starts meanwhile then waits about 4 ms. For comparisons. Windows only |
| `GLIMMER_EMBED_VRAM` | 0; on Windows 1 on one card with less than 48 GB of RAM | `1`: the token embedding (0.69 GB) on every card instead of in pinned RAM. The K/V pool is as much smaller (one 24 GB card: 1.17 instead of 1.33 million positions); speed and output are the same |
| `GLIMMER_IMAGE_CACHE_GB` | 2.1 (2 GiB); on Windows 1/32 of the RAM, at most that | pinned RAM for the rows of recent images, so that an image sent again is not computed again; it grows with use. A conversation that goes on does not need it for the images of its earlier turns, except for those given as an http(s) URL |
| `GLIMMER_DRAFTER` (or `--assistant`) | `<model folder>-assistant` | folder of the assistant model that writes the drafts; `off`: one token per step, and about 1.6 GB more for conversations. The text is the same |
| `GLIMMER_FRONT` | on | three cards: the middle card keeps copies of the oldest parts of long conversations and computes on them, so new text behind a long history is read faster (up to a tenth). It uses what is free there and leaves 0.6 GB; when another program asks for memory the copies go. `0` = off, the memory of that card stays free. The text is the same |
| `QE_VISION_CARDS` | all cards in use | how many cards compute the frames of a [video](models/muse-glimmer-1.5.md#videos); `1` = the first card only, which takes longer. The middle one of three cards helps only while `GLIMMER_FRONT` is on. Images are always computed on the first card. The text is the same |
| `GLIMMER_BG_REARM` | `1` | a finished reply is copied to host RAM while the server is idle; `0` = off |
| `GLIMMER_KEEP_DISTINCT` | off | `1`: for many different questions about a few long documents. Each question takes a slot of its own, so many of them about one document push another document out, and the next question about that one reads it again. With `1`, when all slots are taken, a conversation whose prompt another idle one repeats, except for its last 512 tokens, gives up its slot before the least recently used one. While slots are free it changes nothing. The text is the same |
| `QE_TOOL_GUIDE` | `1` | a forced tool call (`tool_choice` required or named): the grammar holds only the head of the call, and the arguments are written at full speed with drafts; `0` = the grammar holds the whole call |
| `QE_GL_DATE_MEMO` | `1` | the server hashes the text of each message once, not with every request, to find the date a conversation keeps: 8 ms less before the first token when a prompt of 480,000 tokens is sent again. The prompt is the same. `0` = with every request |
| `QE_GL_IMAGE_SKIP` | `1` | an image or video of an earlier turn that has left the image cache is decoded again only when the conversation itself has left the cache too. The text is the same. One given as an http(s) URL is always fetched again then, since it may show something else by now. `0` = all of them with every request |
| `QE_WARMUP` | `1` | the engine records the GPU work of its common steps at the start (about 2 seconds), so no reply waits for it. `0` = each kind of step at its first use, in card memory that the K/V pool did not count. For tests |
| `QE_VRAM_ADAPT` | `1` | the K/V pool gives memory back when another program on the card needs it, and grows again later; `0` = the pool keeps its size |
| `QE_P2P` | auto | `0`: the cards exchange everything through host RAM. The text is the same |
| `GLIMMER_ROUTE` | `1` | three cards with GPU P2P, for boards on which a card is far slower at storing into two other cards at once than into one (seen on EPYC boards). `1` = measured at the start (the log has a line for each card); such a card stores into one card, which passes the data on to the third. Nothing changes where no card is slow. `0` = off: every card stores into both. `2` = all cards pass data on in any case, for tests. The text is the same |
| `QE_WIN_PIN_CAP_GB` | 85 % of the driver's shared-memory budget, divided by the cards | Windows: pinned host memory per card. Copies of idle conversations stay below it |
| `QE_EXIT_HOOK_S` | `5` | seconds the open requests get to receive their error before the process exits after a device fault (exit code 75, for a restart) |

The engine takes the cards that make it faster, at most three, from `QE_DEVICES`. It leaves out a card that is much slower than the
others, or one with so little free memory that the longest conversation would get shorter; the log says which and why. When the start on several cards fails for
want of memory, it tries once more on one card. The other `GLIMMER_*` names are for tests and measurements.

`GLIMMER_ZERO=0` turns off the window attention of small rounds (`k_winzero`).

## DeepSeek-V4.1-Flash

The main ones (until 2.7.2 this table was on the [model page](models/deepseek-v4.1-flash.md)):

| setting | default | what it does |
|---|---|---|
| `--model <dir>` (Docker `QE_MODEL`) | – | the `UD-IQ2_XXS` directory of the GGUF files; the DSpark drafter is read from `<dir>/../dspark` |
| `--max-ctx` | `262144` | context per conversation; with P2P the long-context memory is taken from the expert pool only while needed (short chats as at 32K); without it, it is reserved at start (halved, down to 32,768, when it would leave less than 8 GiB free on a card; logged); a start-up line says which; an explicit value wins, up to `1048576` ([measured](models/deepseek-v4.1-flash.md#benchmarks)) |
| `QE_KV_ARCHIVE_GB` (or `--archive-gib`) | `32` | host RAM for idle conversations (least recently used out first; it shrinks when the host runs short); `0` = off, and then one request at a time |
| `QE_MAX_SEQS` (or `--max-active`) | `8` | requests in service at once (they take turns); more wait in the queue |
| `--route-margin` | off | opt-in, **approximates** the routing: when the router picks an expert that is not in VRAM and a VRAM-resident expert scored within this margin, the resident one runs; `0.05` is the tested value (measured on the 1017 checkpoint: decode 7-20 % faster on three prompts, negative log-likelihood 1.641 against 1.623 on my gate texts); logged at start |
| `--tier-reset` | off | opt-in: after each request the expert placement goes back to its state after loading, so repeating a greedy request gives the same text; serves one request at a time and turns prefix sharing off; costs decode speed |
| `--no-prefix-share` | off | off-switch: no shared copies of system prompts |
| `--no-dspark` | off | off-switch: decode without the draft model (much slower) |
| `--engine-args "<flags>"` | – | engine flags, e.g. `--cpu-threads N` (default 24), `--reserve-gb X` (VRAM left free per card, default 0.6) |
| `DSV4_NC` | `3` | cards: `2` is opt-in and experimental ([above](models/deepseek-v4.1-flash.md#two-cards)), `4` is opt-in, measured by a user on four RTX 3090 ([above](models/deepseek-v4.1-flash.md#four-cards)) |
| `DSV4_KV_PACKED` | off | `1`: context memory about 3.6x smaller, same values ([below](models/deepseek-v4.1-flash.md#packed-kv-rows)) |
| `DSV4_EGMIRROR` | off | faster long prompts on btrfs / XFS through reflink copies of the two Engram shards ([docs](engine-settings.md#deepseek-v41-flash)) |
| context (`--max-ctx`) | rows and index keys per card | packed |
|---|---:|---:|
| 32,768 | 106 MB | 29 MB |
| 262,144 | 840 MB | 234 MB |
| 1,048,576 | 3,356 MB | 934 MB |

Server flags (the [common settings](advanced.md#common-settings) apply too; the main ones are on the
[model page](models/deepseek-v4.1-flash.md#settings)):

| setting | default | what it does |
|---|---|---|
| `--max-ctx` | `262144` | context per conversation, with the lazy reservation (peer access between all cards) and the static one alike; a static reservation that would leave less than 8 GiB free on a card is halved at start (down to 32,768, a WARNING line); see the [model page](models/deepseek-v4.1-flash.md#how-it-runs); an explicit value wins |
| `QE_KV_ARCHIVE_GB` / `--archive-gib` | `32` | host RAM for idle conversations (their K/V and state, least recently used out first); lowered at start to what `MemAvailable` allows and given back while serving when the host runs short; `0` = off (then one request at a time, and another conversation drops the held one) |
| `--kv-pool-mib` | `0` | VRAM per card for the compressed K/V of idle conversations beyond one `--max-ctx` sequence, so they switch back without a host copy; `0`: idle conversations keep their K/V in the part of the pool the active one does not use yet. More pool = fewer experts in VRAM |
| `QE_MAX_SEQS` / `--max-active` | `8` | requests in service at once (time-sliced); more wait in the queue |
| `--slice-passes` | `16` | decode passes of one request before the next one in service takes its turn |
| `--prefill-chunk` | `10240` | a prompt is fed in chunks of this many tokens while other requests are in service (alone: in one call) |
| `--prefill-turns` | `slices` | `slices`: every decoding request gets one slice between two prompt chunks; `time`: `--prefill-share` of the time |
| `--no-prefix-share` | off | off-switch: no shared system-prompt entries (also off with `--tier-reset`) |
| `--serial` | off | off-switch: one request at a time to its end (also implied by `--tier-reset` and `--archive-gib 0`) |
| `--tier-reset` | off | after each request the expert placement goes back to its post-load state (in the background): repeating a greedy request gives the same text; one request at a time, no prefix sharing |
| `--route-margin <v>` | off | opt-in approximation ([model page](models/deepseek-v4.1-flash.md#settings)); `0.05` is the tested value; `<= 0` = off; above 1 is refused; also `DSV4_ROUTE_MARGIN` (the flag wins) |
| `--drop-w <w>` | `0` (exact routing) | experimental, lossy: leaves out the 5th / 6th expert choice when its weight is below `w`; measured worse quality at equal speed; also `DSV4_DROP_W` |
| `--no-dspark` | off | off-switch: plain decode without the DSpark drafter |
| `--cache-dir` | `$XDG_CACHE_HOME/qengine/dsv4` or `~/.cache/qengine/dsv4` | derived files of the first start |
| `--engine-lib` / `QE_DSV4_LIB` | `build_dsv4/libqdsv4.so` | the engine library |
| `--stats-file` | `~/.cache/qengine/stats-dsv4.json` | persistent counters for the dashboard |
| `--engine-args "<flags>"` | – | engine flags, below |

Engine flags through `--engine-args` (an unknown one stops the start with the reason):

| flag | default | what it does |
|---|---|---|
| `--dspark-dir <dir>` | `<model dir>/../dspark` | the DSpark drafter (`dspark.bin` + `dspark.json`) |
| `--profile <file>` / `--profile learned` | the shipped `data/dsv4/expert_profile_maya_s.txt` (measured on the 1017 checkpoint) | the expert ranking that seeds the VRAM pool at start; `learned` keeps and reuses a ranking learned from your own traffic (faster on that traffic; greedy text can then change between restarts) |
| `--cpu-threads N` | `24` | threads of the CPU expert lane (pinned to CPUs 0 .. N-1) and of the prefill CPU path |
| `--reserve-gb X` | `0.6` | VRAM per card left free after the expert pool; raise it on a card that drives a desktop |
| `--host-budget-gib X` | `0` (= MemTotal - 26 GiB) | pinned host RAM for expert copies |
| `--chunk N` | `10240` | prefill tokens per layer pass |
| `--dspark-tau X` | `0.5` | drafts are verified while the product of their confidences stays at or above this |

Environment variables:

| variable | default | what it does |
|---|---|---|
| `DSV4_NC` | `3` | cards the engine runs on, taken from the first visible ones: `3`, `2` (opt-in, experimental, see [two cards](models/deepseek-v4.1-flash.md#two-cards)), or `4` (opt-in since 2.5; P2P recommended, not required; measured by a user on four RTX 3090, see the [model page](models/deepseek-v4.1-flash.md#four-cards)). The exchange between the cards is tested at start. Any other value, too few cards or a failed test stops the start with the reason |
| `DSV4_PD2` | `1` | two cards (since 2.7.1): a prompt is split over both, as on three. `0`: slower, for comparisons |
| `DSV4_VISION_DIR` | `vision/` in or beside the model's directory | `--vision 1`: the directory with `vision.safetensors` ([images](models/deepseek-v4.1-flash.md#images)). `QE_VISION_DTYPE` (`fp16`; `bf16`, `fp32`), `QE_VISION_CACHE_MB` (`512` here) and `QE_VISION_RETRY_S` work as for the Qwen models. The server hands the file to the engine as `DSV4_IMAGES`, which nobody has to set |
| `DSV4_ARCH_FLOOR_GIB` | 12 + 3 % of the RAM, at least 16 | GiB of host RAM that stay free before the archive drops idle conversations; at least 12, else the engine gives up expert copies first, which slows down replies |
| `DSV4_XRING` | `vram` | four cards with P2P only: `host` sends the decode exchanges through pinned host memory instead of card to card, to compare the two |
| `DSV4_EGMIRROR` | unset (off) | `<mirror of the first Engram file>,<mirror of the second>` (files 6 and 7 of the 1214 set): reflink copies of the two Engram shards, read beside the originals for faster long prompts. Only on btrfs or XFS, made with `cp --reflink=always` on the same filesystem (no extra disk space). Checked at start (same size, not older, same data blocks, sampled pages equal); anything else is logged and ignored, and a mirror that changes while the server runs is dropped |
| `DSV4_EGURING` | `1` | Engram rows are read with io_uring (a few threads with deep queues); `0`: plain reads. If io_uring cannot start, the engine falls back to plain reads and logs `engram: io_uring unavailable (...): sync preads`; in Docker that is the default seccomp profile ([io_uring and seccomp](docker.md#io_uring-and-seccomp)) |
| `DSV4_EGUTHREADS`, `DSV4_EGUQD` | 8 threads (at most a quarter of the CPU threads), `128` | io_uring rings and reads in flight per ring |
| `DSV4_NOCTXLAZY` | unset | set: static context reservation even with peer access (the context memory is held for the whole run; fewer experts fit in VRAM) |
| `DSV4_CTX_HOLD_S` | `30` | seconds after the last long prompt before the long-context memory goes back to the expert pool (on a short prompt; always at a tier reset) |
| `DSV4_NOP2P` | unset | set: never enable peer access, even when the driver offers it (the host-memory paths; static reservation) |
| `DSV4_NOCPUPF` | unset | set: no CPU experts in prefill: greedy text no longer depends on `--cpu-threads`, `--max-ctx` or prompt chunking, at a prefill cost |
| `DSV4_CPU_ISA` | `auto` | `avx2` forces AVX2, `skx` opts into the AVX-512BW kernels (Skylake-SP / Cascade Lake / Cooper Lake, falling back to AVX2 if unsupported), `avx512` / `auto` keep the default (Zen 4 AVX-512 when present, else AVX2) |
| `DSV4_NO_ROW4` | `0` | With `DSV4_CPU_ISA=skx`: `1` computes one row of a matrix at a time instead of four, to compare the two |
| `DSV4_GUARD_GIB` | `8` | while serving: below this much `MemAvailable`, host copies of VRAM-resident experts are freed until 4 GiB more are free (the archive gives memory back first) |
| `DSV4_DISPLAY_RESERVE_GB` | `0` | at load: extra VRAM (GB) left free on a card where other processes already hold at least 256 MB (a desktop), for their growth after the load (costs expert slots; without it the VRAM guard `DSV4_VRAM_FLOOR_MB` gives memory back when needed) |
| `DSV4_VRAM_FLOOR_MB` | `128` | while serving: when a card has less free VRAM than this (another process took it), expert pool memory is given back to the driver (with the default long context, or without peer access between the cards) until 256 MB more are free; `0` = off |
| `DSV4_SEEDTIER` | `1` | since 2.5: the experts a long prompt uses most are copied into VRAM from the prefill's staging buffers, so the reply reads fewer experts from host RAM; it changes which experts sit in VRAM, so greedy text can differ from 2.4. `0` = off |
| `DSV4_CP1`, `DSV4_X1A` | `1` | since 2.5: shorter decode steps with the same output: one GPU block per card waits for the CPU experts instead of all of them (`DSV4_CP1`), and the other cards start their share of the attention earlier (`DSV4_X1A`, with peer access). `0` = the 2.4 paths |
| `DSV4_HOSTGUARD_GIB` | `4` | at load: what is still to be allocated must fit in `MemAvailable` minus this, else the load keeps fewer host copies |
| `DSV4_NOPESNAP` | unset | `1`: no prompt-end snapshot (thinking-on follow-up turns and regenerates then re-process the prompt); for bug reports |
| `DSV4_NOGRAPH` | unset | set: no CUDA graphs (for bug reports) |
| `DSV4_CTX_BASE` | `32768` | lazy reservation: positions of the context mapped at load; longer prompts take the rest from the expert pool while they need it |
| `DSV4_KV_PACKED` | `0` (off) | opt-in: `1` stores the compressed K/V rows and index keys as packed 4-bit rows, 356 instead of 1,280 bytes per row, with the same values; a long context then takes less VRAM from the expert pool ([sizes](models/deepseek-v4.1-flash.md#packed-kv-rows)). Read once at start; a start-up line says when it is on |
| `DSV4_KVH_CACHE_MIB` | `4096` | pinned host buffers kept for the K/V copies of idle conversations after they are freed (at most half of `MemAvailable` above the archive floor) |
| `DSV4_KVH_PINNED` | `1` | `0`: the K/V copies of idle conversations in pageable memory (slower switches; for hosts that cannot pin) |
| `DSV4_LOOKUP` | `0` (off) | experiment, opt-in: prompt-lookup drafts beside DSpark; `N` = the shortest repeat of the recent tokens (in tokens) that proposes drafts |
| `DSV4_STATS` | `0` | `1` (for benchmarks): the engine sums decode-pass statistics (passes, tokens, pass, CPU lane and routing ms, host and lane GB) since the start; the server logs them after each request and shows them under `passes` in `/api/stats` |
| `QE_DSV4_CACHE_DIR` | `~/.cache/qengine/dsv4` | where the server caches the tokenizer it builds from the GGUF metadata (the engine's derived files follow `--cache-dir`) |
| `QE_DSV4_LEGACY` | `0` | `1`: the separate DSV4 server module of 1.4 development instead of the shared server (off-switch; same API) |
| `XDG_CACHE_HOME` | `~/.cache` | base of the derived-file cache |

The engine reads more `DSV4_*` variables: kernel and pipeline variants kept as off-switches and experiments, and
trace switches for bug hunting. The defaults are the measured best; change them only when a bug report asks for it.

Make the Engram mirrors next to the originals:

    M=$PWD/models/DeepSeek-V4.1-Flash-1214-QEngine/UD-IQ2_XXS
    for n in 6 7; do f=$(ls $M/*-0000$n-of-00007.gguf); cp --reflink=always "$f" "$f.egmirror"; done
    DSV4_EGMIRROR=$(ls $M/*00006-of*.egmirror),$(ls $M/*00007-of*.egmirror) server/run.sh --port 8080 --model $M

`QE_DSV4_GRAM_PASS=0`: greedy replies with a fixed form (structured output, forced tool calls) are written one token a step, without DSpark passes.

## GLM-5.3-Flash

The main ones (until 2.7.2 this table was on the [model page](models/glm-5.3-flash.md)):

| setting | default | what it does |
|---|---|---|
| `--model <dir>` (Docker `QE_MODEL`) | – | the `bpx03/GLM-5.3-Flash-INT4-QEngine` directory |
| `--max-ctx` / `GLM_MAX_CTX` | `262144` | context; the engine lowers it with a warning when its attention cache does not fit (`GLM_MAX_CTX` caps it). The cache of a 262K context leaves room for 32K-row prefill windows instead of 64K: if your prompts stay under 64K, `--max-ctx 65536` prefills prompts above 32K about 6 % faster |
| `--devices` / `QE_DEVICES` | every visible card | the cards: one to four (of more, the first four; four since 2.2, untested by me; one card holds every dense weight, VRAM permitting) |
| `--split` | `704,640,704` (4 cards: `512,512,512,512`) | routed expert columns per card, multiples of 64 summing to 2048, one value per card; by default the 640 goes to the card with the least free VRAM |
| `GLM_PF_SLICE_MS` | `1000` | host slice of a prefill in ms (progress and cancel between slices); `0` = the whole prompt in one call |
| `QE_MAX_SEQS` (or `GLM_CONVS`) | `8` | conversations served at once (time-sliced, exact); `1` = one at a time, the others wait in the queue |
| `GLM_SLICE_MS` / `GLM_SLICE_X` | `2000` / `8` | a reply's turn while others wait: at least this many ms and this many times the measured switch cost (park + resume) |
| `GLM_PREEMPT_MS` | the slice | how long the running reply decodes before a new prompt's prefill parks it |
| `GLM_PF_CANCEL_MID` | `1` | `0` = a cancel waits for the next prefill window start (the older rule) |
| `GLM_CPU_ISA` | `auto` | CPU expert lane kernels: `auto` (AVX-512 when present), `avx2`, `avx512` |
| `GLM_LANE_CPUS` / `GLM_CPU_THREADS` | from the CPU topology | the CPU lane's cores (a list of ranges) / its thread count, instead of the derived placement |
| `GLM_KV` | `bf16` | format of the K/V cache: `bf16` (16 bits), `fp8` (8) or `k4` (4), 13,824 / 6,528 / 3,648 bytes a token on each card. An unknown value runs the default. Since 2.7.3; `--kv-bits` sets it ([what they cost](kv-cache.md#glm-53-flash)) |
| `GLM_P2P` | `1` | `0` = off-switch: the all-reduces go through host memory even when P2P is there |

The [model page's settings table](models/glm-5.3-flash.md#settings) has the switches most people need (`--split`, `GLM_PF_SLICE_MS`, `GLM_CPU_ISA`, ...). The
ones below are **off-switches or experiments**: the defaults are the measured best.

| setting | default | what it does |
|---|---|---|
| `QE_KV_ARCHIVE_GB` / `GLM_ARC_GB` | 32 GB | pinned host RAM for the conversation archive (never past the host-memory margin); `QE_KV_ARCHIVE_GB` is in GiB, `GLM_ARC_GB` in GB of 10^9 bytes and wins when both are set |
| `GLM_PF_GATE_MIN` | `8192` | prompts shorter than this many tokens prefill in one call (no returns between layers) |
| `GLM_ARC` | `1` | `0`: no archive (only the live conversation's prefix is reused) |
| `GLM_CK` | `1` | `0`: no prefix snapshots (every turn is prefilled in full) |
| `GLM_MTP` | `1` | `0`: no MTP drafts (plain decode), as `--drafts off`. Up to 2.7.2 the first request ended the server with it |
| `GLM_DRAFT_VOCAB` | `tools/glm/draft_vocab_49k.i32` | the drafter's vocabulary list (int32 token ids); `0` = the full head |
| `GLM_PRIOR` | `tools/glm/expert_prior_gen.f32` | expert prior that fills the VRAM expert slots at start |
| `GLM_ECOLS` | – | the same as `--split` (expert columns per card) |
| `GLM_EGROUPS` | – | the expert columns per card in groups of 128, one value per card summing to 16 (e.g. `6,5,5`, 4 cards `4,4,4,4`); a list of the wrong length or sum is ignored with a log line |
| `GLM_SLOTS` | as many as fit | the most expert slots per card (by default the free VRAM sets the count) |
| `GLM_MTP_FILE` | – | a safetensors file with tuned MTP weights (same tensor names) used instead of the checkpoint's |
| `GLM_LOOKUP` | `0` | `1`: lookup drafts (three trigram drafts) beside MTP; slower on my standard prompt set |
| `GLM_IDX_SPLIT` | `1` | prefill indexer and top-k split by query rows over the cards; off by itself when the cards have no P2P (the indexer then runs on every card); `0` = off |
| `GLM_WARM` | `4096` | rows of the warm-up prefill at load (`0` = off; the first request then pays the first-use module loads) |
| `GLM_CPU_FIRST` | `1` | first core of the CPU lane when `GLM_CPU_THREADS` is set |
| `GLM_LANE_SPIN_US` / `GLM_COORD_SPIN_US` / `GLM_POOL_SPIN_US` | `20000` | µs the CPU lane's workers, the step coordinator and the host worker pool spin after their last job before they block (about one decode step, so serving speed is unchanged and an idle server uses no CPU); `-1` = always spin |
| `GLM_LANE_PF_SPIN_US` | `1000000` | the same for the CPU lane after a prefill job (the next prefill window follows within it) |

The engine reads more `GLM_*` variables: kernel, prefill and scheduling variants kept as off-switches and
experiments, and trace switches. The defaults are the measured best.

## gpt-oss-120B

The main ones (until 2.7.2 this table was on the [model page](models/gpt-oss-120b.md)):

| setting | default | what it does |
|---|---|---|
| `--model <dir>` (Docker `QE_MODEL`) | – | the `openai/gpt-oss-120b` directory |
| `--max-ctx` / `GPTOSS_MAX_CTX` | `131072` | context per conversation (the model's limit; `GPTOSS_MAX_CTX` caps it) |
| `QE_MAX_SEQS` (or `GPTOSS_SLOTS`) | `8` (context per conversation >= 32,768), else `4` | conversations decoded at once (1-16); `QE_MAX_SEQS` takes any number up to the automatic one, above it the automatic number is used, and `GPTOSS_SLOTS` sets an exact value ([One name on every model](advanced.md#one-name-on-every-model)) |
| `GPTOSS_POOL_ROWS` | every row that fits | K/V rows shared by all slots; a number pins it (never below one conversation) |
| `GPTOSS_POOL_RESERVE_MB` | `320` | VRAM per card left free beside the pool (decode graphs, other processes) |
| `GPTOSS_KV` | `bf16` | opt-in `k12` (12-bit K, 1.56x the rows) or `fp8` (8-bit K and V, 1.94x the rows): lossy, for many agents with long contexts (KL to the bf16 store at 32K / 64K context: k12 1.2e-3 / 2.2e-3, fp8 2.9e-3 / 2.3e-3) |
| `GPTOSS_ADMIT_REPLY_ROWS` | `2048` | rows a new prompt leaves free for the running replies to grow (at most 1/16 of the pool) |
| `GPTOSS_LOOKUP` | `9` | rows per step of the lookup drafts on greedy replies (a token and up to 8 drafts); `0` = off-switch |
| `GPTOSS_COMM` | auto | `host` forces the all-reduce through host memory, `p2p` requires P2P |
| `GPTOSS_CHUNK` | `10240` | prefill chunk in tokens |
| `GPTOSS_ARCHIVE_SYNC_ROWS` | all | an evicted conversation goes to host RAM whatever its size; a number bounds the copy |
| `QE_KV_ARCHIVE_GB` / `QE_KV_ARCHIVE_MARGIN_GB` | `128` / `8` | host RAM for idle conversations / what it leaves free below `MemAvailable` |
| `GPTOSS_BG_REARM` | `1` | after every finished reply an idle conversation is copied to host RAM in the background, so the next long prompt does not wait for that copy; `0` = off-switch |
| `GPTOSS_BROKEN_EXIT` | `1` | after a device fault the process exits with code 75 (for a restart); `0` = off-switch (keeps the failed process for debugging) |

The [model page's settings table](models/gpt-oss-120b.md#settings) has the switches most people need (`GPTOSS_SLOTS`, `GPTOSS_POOL_ROWS`, `GPTOSS_KV`, ...).
The engine's other switches are below. Each one is an **off-switch or an experiment**: the defaults are the measured
best, and every off-switch that says "the same sums" gives bit-identical text.

Server and pool:

| setting | default | what it does |
|---|---|---|
| `GPTOSS_SLOT_GROW` | `2048` | rows a conversation's interval grows by when it needs room (fewer moves against more spare rows) |
| `GPTOSS_BATCH` | on | `0`: every slot steps alone (no joint steps of several conversations) |
| `GPTOSS_LOOKUP_MIN` | `8` | the shortest match with earlier text (tokens, 6-64) that proposes lookup drafts |
| `GPTOSS_SNAP` | `1` | `0`: no prompt-end snapshot: a follow-up turn whose history differs inside the previous reply (another reply text, dropped reasoning) is prefilled in full instead of from the end of the previous prompt |
| `GPTOSS_CACHE_LOG` | off | `1`: one log line per prompt start (archive copy, room, cache source and times) |
| `QE_EXIT_HOOK_S` | `5` | seconds the open requests get to receive their error before the process exits after a device fault |

Decode (all default on unless noted; every off-switch gives the same sums unless noted):

| setting | what it does |
|---|---|
| `GPTOSS_LM=full` | full output head instead of the two-stage head (exact either way; the two-stage head is off on cards other than compute capability 8.6) |
| `GPTOSS_SAMP=full` | sampled rows take the full head (the same tokens for the same seed) |
| `GPTOSS_LM_SCREEN=scalar` | the head screen of a multi-row step row by row instead of one tensor-core pass |
| `GPTOSS_DENSE_MMA=0` / `2` | dense projections on the scalar kernels for every step / for single-row steps only (`2` makes a batched reply differ from the same reply alone in the last bits) |
| `GPTOSS_AR_TRAIL=0`, `GPTOSS_AR_PUSH=0` | the decode all-reduce with the tag in the payload (without P2P: the older 8-byte host words) / the collective sends the partial sums itself |
| `GPTOSS_ROUTER_R=0`, `GPTOSS_ATTN_EP=0`, `GPTOSS_ATTN_GRID=0`, `GPTOSS_SLOT_ORDER=0`, `GPTOSS_XREG=0`, `GPTOSS_DN_OLD=1` | older forms of the router, attention, split count, expert order and expert kernels |
| `GPTOSS_ROW_UNION=1` | experiment: multi-row steps read each distinct expert once (measured slower) |
| `GPTOSS_DENSE=12` | experiment: dense decode weights from a lossless 12-bit copy (+0.5 GiB per card) |
| `GPTOSS_AR=split`, `GPTOSS_ATTN=win` | experiments: split all-reduce, one-kernel window attention (single sequence only) |
| `GPTOSS_TAILPF_MB`, `GPTOSS_TAILPF_DN_MB`, `GPTOSS_PF_DN_KB` | experiments: L2 prefetch sizes (`0` = off) |

Prefill:

| setting | what it does |
|---|---|
| `GPTOSS_PF_ATTN=flashx` / `sgemm` | the default flash form (`flashq`) sends a low part of q through a second tensor-core product; `flashx` does the same for the probabilities too (closer to fp32; a 90K prompt takes about 12 % longer); `sgemm` computes the attention through fp32 sgemm (needs the bf16 K/V store); `flash` and `flash2` are older one-part forms |
| `GPTOSS_PF_MOE=blas` | experts through dequant + cuBLAS instead of the fused MXFP4 GEMM; `GPTOSS_PF_GEMM=1..4` older GEMM forms |
| `GPTOSS_PF_GU_EP=0` | SwiGLU outside the gate_up epilogue (the same sums) |
| `GPTOSS_PF_LANES=0`, `GPTOSS_PF_NLANES=N`, `GPTOSS_PF_STAGGER=0` | one lane per chunk / a fixed lane count / lanes layer by layer |
| `GPTOSS_AR_CLEAR=N` | the cards clear their exchange words every N steps (default 4,194,304), so a tag of an old step can never be taken for a new one on a long-running server |
| `GPTOSS_PF_HOSTLANES=0` | without P2P: one lane per prefill chunk, chunk 4,096 at most, peer copies staged by the driver (the path before 1.5; slower) |
| `GPTOSS_PF_ROUTE=host` | routing lists built on the host (automatic with mixed cards) |
| `GPTOSS_PF_AR=rs` / `pull` | other forms of the prefill all-reduce |
| `GPTOSS_PF_SKIP=0` | the last layer in full for every prompt row |

`GPTOSS_KV=fp8sim` and `GPTOSS_KV_SIM` are quality emulations for tests. `GPTOSS_DFLASH` (a DFlash drafter directory)
is for the engine's own tool only in 1.6; the server ignores it with a start-up line. `GPTOSS_TEST_FAULT_STEP`,
`GPTOSS_TEST_CAPTURE_FAIL` and `GPTOSS_TEST_PIN_FAIL` (failed pinned host allocations) inject faults for tests. The engine tool `build_gptoss/gptoss_run` reads its model from
`--model`, else `GPTOSS_MODEL`, else `models/gpt-oss-120b` next to its build directory (`GPTOSS_DFLASH_MODEL` likewise
for its drafter).

## Inkling-2-Mini

The main ones (until 2.7.2 this table was on the [model page](models/inkling-2-mini.md)):

| setting | default | what it does |
|---|---|---|
| `--model <dir>` (Docker `QE_MODEL`) | – | the `thinkingmachines/Inkling-2-Mini` directory (with `dense8.safetensors` and `mtp_qe.safetensors` next to it) |
| `QE_DEVICES` / `--devices` | `0` (one card) | the cards; two (`0,1`) split the model with tensor parallelism (needs GPU P2P). Docker: `QE_GPUS` / `QE_DEVICES`, else one card |
| `--max-ctx` | the model's 1,048,576 | context per conversation, served up to what the K/V pool holds (one start-up `context` line) |
| `--dense-weights` / `INK_DENSE8` | `int8` when `dense8.safetensors` is there, else `g15` | `g15` (`INK_DENSE8=0`) = the original weights, lossless; `int8` (`INK_DENSE8=1`) without the file = RTN INT8 at load (lower quality, logged); the flag wins |
| `QE_MAX_SEQS` (or `INK_SLOTS`) | `8` | conversations decoded at once (1-16); `QE_MAX_SEQS` takes any number up to the automatic one (8, fewer when memory is short), above it the automatic number is used, and `INK_SLOTS` sets an exact value ([One name on every model](advanced.md#one-name-on-every-model)) |
| `INK_DYN_SLOTS` | `1` | one card: dynamic slots (a slot's state is taken from the K/V pool only while it is used); `0` = 2.0's fixed slots, 2 on one card by default (`FLASH_DYN_SLOTS=0` also turns it off) |
| `INK_DRAFTER` | `1` | `0`: no drafter (plain decoding, about 1 GB more K/V room) |
| `INK_DRAFTER_FILE` | `mtp_qe.safetensors` when present, else `mtp.safetensors` | drafter weights: a file name in the model directory or a path |
| `QE_KV_ARCHIVE_GB` / `QE_KV_ARCHIVE_MARGIN_GB` | `128` / `8` | host RAM for idle conversations / what it leaves free below `MemAvailable` |
| `INK_BG_REARM` | `1` | after every finished reply the idle conversation is copied to host RAM in the background; `0` = off-switch |
| `INK_ADMIT_REPLY_ROWS` | `2048` | rows a new prompt leaves free for the running replies to grow |
| `INK_ARCHIVE_SYNC_ROWS` | all | an evicted conversation goes to host RAM whatever its size; a number bounds the copy |

The [model page's settings table](models/inkling-2-mini.md#settings) has the switches most people need (`--dense-weights`, `INK_SLOTS`, `INK_DRAFTER`, ...).
The engine's other switches are below. Each one is an **off-switch or an experiment**: the defaults are the measured
best.

| setting | default | what it does |
|---|---|---|
| `INK_DENSE8_FILE` | `<model>/dense8.safetensors` | another INT8 dense weight file; a set path that does not exist stops the start |
| `INK_DENSE8_RTN` | off | `1`: INT8 dense weights rounded to nearest at load, even when `dense8.safetensors` is there (lower quality: KL 0.00589 against 0.00539) |
| `INK_PF8WOB` | `1` | `0`: keep a bf16 copy of the attention output weights for prefill (about 10K fewer tokens of context on 2 cards, prefill under 1 % faster) |
| `INK_MAX_CTX` | `1048576` | caps the context per conversation below the model's limit |
| `INK_KV` | `int8` | format of the K/V cache: `int8` (8 bits), `bf16` (16) or `k4` (4); the bits as a number work too. An unknown value stops the start. The rows of the sliding layers stay in 16 bits. Since 2.7.3; `--kv-bits` sets it ([what they cost](kv-cache.md#inkling-2-mini)) |
| `INK_POOL` | every row that fits | room for all conversations: a number of rows (`65536`), or since 2.7.3 GiB of every card (`5.5G`), which the engine divides by the bytes of its format |
| `INK_DRAFT_MIN_CTX` | `16384` | the drafter stays loaded only while the K/V pool keeps at least this many rows with it; below that it is dropped at start to keep the context |
| `INK_TAU`, `INK_DCAL` | the drafter file's own | the drafter's confidence stop and its 20-value calibration table |
| `INK_SNAP` | `1` | `0`: no prompt-end snapshot (a follow-up turn whose history differs inside the previous reply is prefilled in full) |
| `INK_SLOT_LAZY` | `1` | one card: the slots' fixed state (rings) is reserved and backed from the K/V pool on use when that buys context (the load fit charges one slot); `2`: always (also outside the server); `0`: every slot's state at load (as `INK_DYN_SLOTS=0`, but with the dynamic slot choice) |
| `INK_DYN_WARM_S`, `INK_DYN_WARM_TOKENS` | `10`, `4096` | dynamic slots: an idle conversation counts as likely to come back for this long when it had two or more requests or holds this many tokens; a new conversation then backs a fresh slot instead of taking its slot |
| `INK_SLOT_GROW` | `2048` | rows a conversation's interval grows by when it needs room |
| `INK_PREEMPT` | `1` | a reply that has no room to grow pauses the most recently admitted decoding reply (possibly itself) until rows free, instead of ending with finish_reason `length`. Its state goes to host memory and it resumes exactly where it stopped. `0`: the reply ends with `length` (the old behaviour) |
| `INK_RESUME_ROOM` | `reply` | rows a paused reply needs free for every running conversation before it resumes: `reply` = `INK_ADMIT_REPLY_ROWS` (2048, at most pool / 16) each, `growth` = each one's whole remaining reply, `bounded` = that but at most pool / 8. Always capped by the context the conversation has left; a paused reply that is alone always resumes |
| `INK_BATCH` | `1` | `0`: every slot steps alone (no joint steps of several conversations) |
| `INK_SAMP_DEV` | `1` | `0`: top_k / top_p / min_p are picked on the CPU from the full logits, without drafts (before 1.6: about half the decode speed of the GPU path) |
| `INK_CHUNK` | per card count and memory | prefill chunk in tokens (64-8192) |
| `INK_CACHE_LOG` | off | `1`: one log line per prompt start (archive copy, room, cache source and times) |
| `INK_BROKEN_EXIT` | `1` | after a device fault the process exits (for a restart); `0` = off-switch |
| `QE_EXIT_HOOK_S` | `5` | seconds the open requests get to receive their error before the process exits after a device fault |

The other `INK_*` names the engine reads are kernel variants, self-tests and traces (`INK_TB*`, `INK_TCX*`, `INK_Q8*`,
`INK_PF*`, `INK_*_CHK`, `INK_PROF`, `INK_VIRTUAL_TP` and similar); they are for engine work, not for serving.

## Link probe and `FLASH_COMM` / `QE_COMM`

At start both engines measure every GPU pair for a few milliseconds (P2P loads and stores, copy-engine copies, copies
staged through host memory), how much each transfer slows a kernel running next to it (the co-run tax), and whether
data sent over P2P really arrives intact:

```
[comm] topology: numa -1,-1,-1 (1 node), PCIe x16,x16,x16, P2P rank 0-1:0 0-2:0 1-2:0
[comm] P2P data check: SM loads, SM stores and copy engine ok on every pair (...)
[comm] prefill transfers: P2P SM loads / stores, ... (FLASH_COMM=auto, auto: ...: P2P kept: tax over the cap, under the 1 NUMA node cap)
[comm] decode collectives (QE_DECODE_COMM=auto, real decode steps, median of 4 interleaved rounds of 12): single sequence: P2P SM stores (P2P ..., host memory ... ms/step, host faster in 0/4); batched (4 sequences): ...; calibration ... ms
```

With `auto` (the default) Flash-Next keeps P2P on fast links, moves the prefill transfers to the copy engine on slow,
narrow (e.g. an x4 slot) or cross-socket links, and never uses a transport that failed the data check. The line ends
with the reason. `FLASH_COMM` (Flash-Next) and `QE_COMM` (27B) force a path: `p2p`, `ce` (copy engine), `host`.
The rule and its thresholds: [Settings of single engines](engine-settings.md#how-flash_commauto--qe_commauto-choose-a-path).

Decode sends only small messages, but several per layer and step (all-reduces, the attention exchanges): either as
SM stores into the other cards' memory (P2P) or through the host path, with the same results. The host path is the
one the engines use without peer access (`QE_P2P=0`): each card writes its words once into pinned host memory and the
others read them; peer access stays on for prefill. Which one is faster depends on the board: peer stores can stall the
other kernels running on a card, and only the real model shows by how much. With `auto` both engines time a few real
decode steps on each path at the end of the start-up (one sequence, and four batched sequences), keep P2P or the host
path for each, and print both timings on the `[comm] decode collectives` line. `QE_DECODE_COMM=p2p` or `host` forces
the decode path (both engines; prefill keeps its own path). Before 1.3.5.6 the host candidate was a slower path
(about 45 % more time per step on 3 cards), so boards where P2P stores are expensive decoded slower than on 1.3.4.3. The measurements are cached in `~/.cache/qengine` (the Docker volume) and reused while the cards, links, driver and
build stay the same; `QE_COMM_CACHE=refresh` measures again. A cached decode line says `from the start-up cache, not
measured this boot` and carries the date of the measurement, so compare its ms/step across boots with care; a round
that was not measured (with fewer than 4 slots there is no batched round) prints `n/a`.

Set `QE_COMM=ce` yourself when the `[comm]` line says P2P but:

- long prompts fail with `non-finite values` (HTTP 500) or the log shows `GUARD` lines;
- a card sits behind something the link width does not show (a PCIe switch, a riser or extension cable, a chipset
  slot, a bifurcated slot);
- the cards differ (e.g. a 3090 next to a 3090 Ti) or sit in slots of different PCIe generations, and the line shows a
  P2P co-run tax of about 1.9 or more;
- prefill is clearly slower than the numbers here.

The copy engine gives the same output; on fast x16 links P2P is a few percent faster in prefill.

**NUMA.** On a machine with several NUMA nodes, Flash-Next places pinned host memory by GPU (each card's host-backed
experts and staging buffers on its node, the n-gram table interleaved over the GPUs' nodes). When the system does not
report a card's node (`GPU NUMA ID: N/A`), those buffers are interleaved over all nodes; `QE_NUMA` sets the nodes by hand.

**Slow decode, or poor scaling with concurrent requests, on a board with a high P2P co-run tax.** Look at the
`[comm] decode collectives` start-up line: it shows the measured ms per decode step on both paths and the pick for
one and for several sequences. If the two timings are close, or your own runs disagree with the pick, compare
`QE_DECODE_COMM=host` and `QE_DECODE_COMM=p2p` at 1 and 4 concurrent requests and report the `[comm]` lines with
both numbers. Before 1.3.5, decode always used P2P stores when peer access worked; `QE_P2P=0` was the only way off
them, and it also moves prefill to the slower host-staged path. On 1.3.5 to 1.3.5.5 the host candidate was slower than
`QE_P2P=0` itself; on such a board use 1.3.5.6 or later, or `QE_P2P=0` on the older versions.

### How `FLASH_COMM=auto` / `QE_COMM=auto` choose a path

At startup both engines measure every GPU pair for a few milliseconds (SM stores into the peer, SM loads by the
receiver, copy-engine copies, copies staged through pinned host memory) and how much a local compute kernel slows
down while each transfer runs next to it (the co-run tax). They also check that data written over P2P really
arrives (a pattern written on one card and read on the other by SM loads, SM stores and the copy engine, also through
the real exchange buffers). Flash-Next then picks its prefill transfer path:

- **P2P, per pair:** the receiving card pulls the rows with SM loads, unless loads are markedly slower than stores on
  that pair (`QE_COMM_PULL_RATIO`, default 0.7). A transport that fails the data check is not used: if SM loads
  fail, that pair pushes; if SM stores fail, peer access is turned off and every transfer goes through host memory;
  if the chosen copy engine fails, the copies are staged through host memory.
- **Copy engine** when one of these holds:
  - the P2P co-run tax is above `QE_COMM_TAX` (default 1.30), markedly above the copy engine's, and the GPUs sit on
    different NUMA nodes (the `SYS` case in `nvidia-smi topo -m`, e.g. one GPU per CPU socket);
  - the P2P co-run tax is severe: at least `QE_COMM_TAX_SEVERE` (default 3.0) and markedly above the copy engine's,
    on any NUMA layout (a slow link, e.g. two cards on PCIe Gen2 x8, can measure ~100x);
  - on one NUMA node, the P2P co-run tax reaches `QE_COMM_TAX_1NODE` (default 1.90), is markedly above the copy
    engine's, and a GPU of the set sits on a narrow link: fewer than `QE_COMM_NARROW_X` (8) PCIe lanes, or P2P probe
    bandwidth under `QE_COMM_NARROW_GBPS` (10 GB/s) (e.g. a card in a gen4 x4 slot: tax ~2.1, P2P ~6.5 GB/s);
  - P2P bandwidth is below half of the best alternative on some pair (`QE_COMM_RATIO`, 0.5).
- **Host staging** replaces the copy engine only when host-staged bandwidth is far higher.
- Otherwise, on one NUMA node, a tax between `QE_COMM_TAX` and `QE_COMM_TAX_SEVERE` keeps P2P: there the probe
  over-reads a fast PCIe link (median 1.36, rarely up to ~2.2 on 3× RTX 3090 at x16, where P2P is the fastest path). `QE_COMM_XNUMA=0` lets `QE_COMM_TAX` decide on
  one node too; `QE_COMM_CORUN=0` skips the tax probe; `QE_COMM_PROBE=0` skips the bandwidth probe.

The `[comm]` startup lines show the measurements, the data check and the reason for the choice.

**Decode collectives** (`QE_DECODE_COMM`, both engines): the decode all-reduces, the small all-gathers, the
Flash-Next attention exchanges (q, partial outputs, indexer keys) and the 27B's split-head attention exchange (3 cards)
go either as SM stores into the peers' memory
(P2P) or through the host path. The host path is the one the engines use without peer access (`QE_P2P=0`): each card
writes its words once into pinned host memory, the other cards read them there, and Flash-Next copies its attention
exchanges into device memory in one step before it uses them. Peer access stays on, so prefill keeps its own path. Both paths give
bit-identical results. `auto` picks P2P or the host path by measuring: at the end
of the start-up the engine runs a short dummy decode on each path (greedy, lookup off), with one sequence and with
four batched sequences: `QE_DECODE_CAL_ROUNDS` (4) interleaved rounds of `QE_DECODE_CAL_STEPS` (12) steps per path,
and keeps the faster path for each mode: host memory only when its median is faster by `QE_DECODE_CAL_MARGIN`
(default 5 %) and it was faster in at least 3 of 4 rounds (a short phase of a slow step must not decide). It takes a
few seconds and runs once per hardware and configuration (cached, see below). The attention exchanges of decode
steps use host memory only when both modes picked it; when the picks differ, the host mode (with the attention
exchanges on P2P, the combination that then runs) is timed in two more pairs interleaved with P2P legs and kept only
if it wins both. Prefill exchanges keep their own path (the prefill
probe). The calibration does not run in pipeline mode B or without peer access. The line reports both timings and
the cost of the calibration. Neither the co-run tax nor an idle all-reduce benchmark predicts the result: on
3× RTX 3090 at x16 the SM-store tax reads 12-16x and an idle all-reduce is 2-3x slower through host memory, yet one
sequence decodes only about 4 % slower on the host path there (8.3 against 8.0 ms per step on Flash-Next); on other
boards the host path decodes faster. `QE_DECODE_CAL=0` uses the rule above instead (decode leaves P2P when the
prefill rule does); `flash_run` always does. `QE_DECODE_COMM=p2p` or `host` forces the path; without peer access
everything goes through the host path anyway. In 1.3.5 to 1.3.5.5 the host candidate was a different and slower path
(the P2P kernels over per-receiver host buffers, 12.1 against 8.3 ms per step on 3× RTX 3090), so `auto` could only
choose between P2P and that; since 1.3.5.6 the host candidate is the no-peer path, and the fence setting of the old
path is gone.

Since 1.3.5.4, the `[qflash] parallel mode` line shows the prefill path, and decode's path when it is already known. With `auto` it says "timed at the end of the start-up", and a closing line gives the result per mode.

On exactly 4 cards `auto` needs the data check: with `QE_COMM_CHECK=0`, or a forced `FLASH_COMM` on a transport that failed it, it keeps `pp`. `FLASH_RUN_TIMEOUT_S` (120 s) also bounds that check; if it stalls, the server restarts in `pp`. `QE_P2P=0` or `FLASH_PAR=pp` skips the check.

Rarely needed settings of this measurement: `QE_DECODE_CAL_WARM` (3) warm-up steps per leg, `QE_DECODE_CAL_K` (3)
MTP drafts per step, `QE_DECODE_CAL_NB` (4, Flash-Next) sequences in the batched leg (`0` = none), `QE_DECODE_CAL_PAUSE_MS` (3000) the
longest wait for background pinning to pause before it starts. The start-up cache key reads the trained PCIe link of each
card for up to `QE_COMM_LINK_MS` (200). `QE_DECODE_HOST_MAX` (4.0) is the veto of the rule above, applied only when the
diagnostic all-reduce benchmark runs (`QE_DECODE_BENCH=1`).

**Start-up cache.** The link probe's bandwidth and co-run tax numbers and the decode calibration are stored in
`$QE_DISK_CACHE` or `~/.cache/qengine` (in Docker the `/root/.cache/qengine` volume; without a volume each start
measures again) and reused on the next start while nothing that can change them has changed: the engine build, the
model, the number of cards and their order, each card's UUID, PCI address, link speed and width and NUMA node, peer
access between the cards, the driver and CUDA versions, and the collectives' settings. The `[comm]` lines say when
a number comes from the cache and when it was measured. The P2P data check runs at every start. `QE_COMM_CACHE=0`
turns the cache off, `QE_COMM_CACHE=refresh` measures everything again and rewrites it, `QE_DECODE_COMM=remeasure`
does that for the decode calibration only. Files are replaced atomically, so two servers starting at once are safe.
A measurement is not stored when another process used the cards while it ran: NVML's per-process utilization,
polled every `QE_COMM_BUSY_POLL_MS` (100) ms during the measurement, shows another process above `QE_COMM_BUSY_PCT`
(2) % SM, memory bandwidth, encoder or decoder on one of them (a copy-only job counts too: an H2D stream at 27 GB/s
reads 77-93 % "SM" there) (an idle desktop, browser or editor does not count; a WebGPU
tab, a video decode, another server loading its weights or another CUDA job does); another compute context on a card
(outside a container) counts at any load; or NVML cannot tell (no NVML, an error, a container where this server is
not identifiable, or a poll that does not return within `QE_COMM_BUSY_JOIN_MS`, 2000 ms). NVML reports running
processes only, so a job shorter than one poll can pass unseen; load on cards outside the set (shared root complex,
host memory) is not seen. On a cached start no poll runs. Drivers without per-process
utilization fall back to the process lists (other processes except the display's own clients; more names:
`QE_COMM_CACHE_IGNORE=name,...`). A host pick that did not win every round is not
stored either (the next start measures again; a P2P pick is). Entries expire after `QE_COMM_CACHE_DAYS` (30). The key also holds
each card's power limit, clocks, clock offset, BAR1 size, the PCIe link as trained under load (polled for at most
200 ms of copies),
the IOMMU state, the model's real path and checkpoint, the requested context, and the engine settings that change a
decode step. Locked clocks (`nvidia-smi -lgc`) are not readable (NVML and `nvidia-smi` report the VBIOS range), so after
changing them run once with `QE_COMM_CACHE=refresh`.

For the 27B the prefill all-reduce runs on the copy engine already; `QE_COMM=p2p` selects the SM-store
all-reduce and `QE_COMM=host` turns peer access off.

## Windows and setups without GPU P2P

Windows has no GPU P2P, so every multi-card Windows setup takes the paths without peer access; on Linux the same
switches apply to cards without P2P. Defaults are the measured best; the switches are off-switches and tuning knobs.

| setting | default | what it does |
|---|---|---|
| `FLASH_XZC` | `3` | Qwen4 / Flash-Next without P2P: exchanges through mapped host memory (zero copy) instead of staged copies; bit mask: 1 decode all-reduce, 2 row all-gather, 4 / 8 / 16 sparse-attention queries / partials / indexer keys. `0` = staged copies |
| `FLASH_XZC_CB` | `8` | blocks of 256 threads of the zero-copy kernel (16 and 32 were slower) |
| `FLASH_XZC_B` | `0` | blocks of the zero-copy pack / sum kernels; `0` = the kernel's own count |
| `FLASH_PFS_SMCOPY` | `8` | without P2P: prefill exchange copies by 8 blocks of SM threads; `0` = the copy engine |
| `FLASH_EC_COPIES_B` | Linux: as `FLASH_EC_COPIES`; Windows, small-VRAM mode and Flash-Next cards with at least a third of their expert groups in host memory: 128 | expert-cache admissions per batched step (the single-conversation cap is `FLASH_EC_COPIES`; Windows and those Flash-Next cards (2 cards) also use expert-cache decay 0.99 per launch instead of 0.999; the start-up line shows it) |
| `FLASH_EC_PF` | `1` | Flash-Next where at least a third of a card's expert groups are in host memory (2 cards; not pipeline mode): batched steps of 9 rows or more copy the experts the next layer will most likely need into VRAM while the link is idle (same weights, same output); `0` = off. `FLASH_EC_PF_N` (6 groups per layer) and `FLASH_EC_PF_MIN_ROWS` (9) tune it; `FLASH_EC_PF_STATS=1` counts picks, switches and hits on the device and prints them at shutdown (measurement) |
| `QE_AR_CE` | `1` | 27B, 3 cards without P2P: the decode all-reduce goes through the host-staged copy-engine path of `QE_HOST_CE`; `0` = the older host path |
| `QE_EARLY_GEMV` / `QE_EARLY_FUSED` | `0` / `1` | 27B: early all-reduce consumers (bit mask: 1 = all sites, 2 attention qkv, 4 DeltaNet input; off by default) / their fused form (only with P2P) |
| `QE_COMM_PROBE_MB` | `16` | size of the start-up link probe transfer, in MB |
| `FLASH_ARCHIVE_SLAB_MB` | `128` | size of one pinned slab of the conversation archive in host RAM (larger slabs register faster but hold the archive longer under memory pressure) |
| `FLASH_ARCHIVE_EARLY` | Windows: `1` with `FLASH_KV=ram`, else `0` | Windows: pin the archive pool before the model load (a late registration of a large pool failed under WDDM) |
| `FLASH_WIN_PF_EAGER` | `1` | Windows, Flash-Next without P2P: multi-chunk prefill passes run eagerly instead of as CUDA graphs (a replayed graph could stall at its first exchange under WDDM); `0` = graphs |
| `FLASH_WIN_SHARED_CARD` | `0` | Windows: two TP ranks on one card are refused at start (they stall in the first prefill under WDDM); `1` allows it |
| `QE_WIN_PIN_CAP_GB` | 85 % of the driver's shared-memory budget per card | Windows: cap of pinned host memory per card (WDDM limits what a card can map) |

## Server switches of single engines

Parts of the server that only some engines have.

| setting | default | what it does |
|---|---|---|
| `QE_DEVICES` (Docker and compose: `QE_DEVICES`, else `QE_GPUS`) | `CUDA_VISIBLE_DEVICES` if set, else every GPU present (`nvidia-smi -L`; `0,1,2` without `nvidia-smi`); Inkling-2-Mini: one card unless set; GLM-5.3-Flash uses up to 4 (of more, the first 4; 4 cards are untested by me); DeepSeek-V4.1-Flash takes 3, or 2 or 4 with [`DSV4_NC`](#deepseek-v41-flash); Mistral 5 Nano one to four ([one card](models/mistral-5-nano.md#one-card): Linux, on Windows by hand); Muse Glimmer 1.5 takes those of the listed cards that help, at most 3 | physical GPU ids, e.g. `0,2` |
| `--max-ctx` | `262144` | context per conversation (`256K`, `512K`, `1M` accepted); above 262,144 turns on YaRN RoPE scaling (factor context / 262,144; Flash-Next also needs `FLASH_KV=ram`; 27B: up to what the VRAM pool holds, 1,232,896 tokens on 3 cards and 623,616 on 2 with the defaults (16 slots; with `QE_MAX_SEQS=32` 1,075,200 and 417,792); `QE_KV_BITS=4` raises it) |
| `--lsa` / `QE_LSA=auto` | off | 27B: sparse attention for long prompts (opt-in, lossy): 512K prompts about 2x faster, 1M about 3x, decode at 1M 2x. The released index map (Prefrontal AI, Apache-2.0) is downloaded on the first start into `~/.cache/qengine/lsa` (Docker: the `qengine-cache` volume); offline without it the server runs with full attention. `--lsa MAP` / `QE_LSA=MAP` takes a map file ([docs](#sparse-attention-for-long-prompts-opt-in)) |
| `--think` | `1` | thinking on by default (a request's `chat_template_kwargs.enable_thinking`, or a top-level `enable_thinking`, wins) |
| `--vision` | `0`; Muse Glimmer 1.5 `1` | `1`: image input (Docker: the `vision` image; Muse Glimmer 1.5 reads images and videos in the standard one too) |

| setting | default | what it does |
|---|---|---|
| `QE_TOOL_THINK_BAN` | `1` | Qwen4 / Flash-Next: `tool_choice` required / named replies think under a token ban in the normal decode path and get the call header as forced tokens; `0` = masks through the thinking and the header as before (only for debugging) |
| `FLASH_LP_BATCH` | `1` | Qwen4 / Flash-Next (`tp`): a `logprobs` reply without structured output decodes inside the batched step with its drafts, its rows reduced on the GPU (top 64 per card and the log-sum-exp); `0` = it steps alone, one token per step, as before (only for debugging) |
| `FLASH_STOP_AHEAD` | `1` | Qwen4 / Flash-Next: a reply with stop sequences keeps the batched lookahead on every step except one in which a stop may begin (the check covers every draft the next step verifies, long lookup drafts included); `0` = no batched lookahead for such a reply, as before (only for debugging) |
| `FLASH_CON_BATCH` | `1` | Qwen4 / Flash-Next: a structured-output (grammar) reply decodes inside the batched step with the other conversations, its masks applied to its own rows; `0` = it steps alone as before (only for debugging) |
| `FLASH_FORCE_BATCH` | `1` | engine side of the above (Qwen4 / Flash-Next): forced tokens ride in the batched step; `0` = refuse them, the server falls back to the old path |
| `FLASH_CUT_AFTER` | `1` | Qwen4 / Flash-Next: a `tool_choice` required / named reply ends its decode step at the model's own `</think>` (rows verified past it are undone) so the call header can follow as forced tokens; `0` = the masked path through the thinking (only for debugging) |
| `QE_THINK_WRAP` | the default sentence | the wrap-up sentence before a forced `</think>` |
| `--mtp-k` | 27B `7`, Flash-Next `3`, Mistral 5 Nano `5` | the most MTP drafts per step (adaptive below that); on Flash-Next and Qwen4-35B-A3B more than 3 also needs `FLASH_MTP_K`. `0` on Mistral 5 Nano: no drafts at all. To turn drafts off on any model use `--drafts off` |

**Set by the server, do not set by hand.** The server passes these to the engine processes it starts; a value of your
own breaks that hand-over:


| variable | set by | what it carries |
|---|---|---|
| `FLASH_PAR_FALLBACK` | the engine, when it restarts itself in another parallel mode (Flash-Next, Qwen4-35B-A3B) | why it restarted: `tp` could not start (restart in `pp`), or D3 ended off at the first start (restart in plain TP2) |
| `FLASH_NGRAM_FD` | `--replicas` | the n-gram table pages all engines of the set map and share instead of each pinning its own copy |
| `QE_REPLICA_ID` | `--replicas` | the engine's index in the set |
| `QE_REPLICA_SHARE` | `--replicas` | how many engines share the host: each plans that share of the host-RAM budgets |

### Failure handling

| setting | default | what it does |
|---|---|---|
| `FLASH_RUN_TIMEOUT_S` | `120` | Flash-Next engine step monitor; off by itself under `ncu`, `nsys`, `compute-sanitizer` or a debugger unless set; `0` = off |
| `QE_GRAPH_RESERVE_MB` | `128` | 27B: VRAM per card kept for CUDA graphs. When another process takes all free VRAM, the engine uses it instead of stopping; `0` turns it off |
| `QE_UNPARK_CHUNK` (27B) / `FLASH_UNPARK_CHUNK` (Flash-Next) | `4096` | a parked reply whose held copy is gone (rare: the copy could not be written) prefills the rest of its conversation in pieces of this many tokens, and the other requests run between the pieces |
| `QE_PIN_WAIT_S` (27B) / `FLASH_PIN_WAIT_S` (Flash-Next) | `60` | at start, pinning host memory that finds none free (e.g. right after a crash, while the previous process's memory is still held) is retried for this many seconds, with the largest processes in the log, before it fails (`FLASH_PIN_WAIT_S` is also the old name of `QE_GPU_LOCK_WAIT_S`) |
| `FLASH_FATAL_BT` | `1` | every model (since 2.1; earlier releases: Flash-Next and Qwen4 only): on a fatal signal (SIGSEGV, SIGBUS, SIGFPE, SIGILL, SIGABRT) the engine prints `qengine: fatal signal ...` with the faulting address, the engine job in progress and a native backtrace of the faulting thread, then Python's own handler prints the Python stacks. `0` leaves only the Python stacks |
| `FLASH_ARCHIVE_HEADROOM_GB` | the whole archive budget | Flash-Next: how far ahead of use the archive's memory is pinned. By default the whole budget is pinned in the background right after the load, when that is fast; `n`: only `n` GB ahead of what is used |

### Disk cache of Qwen4-35B-A3B and Flash-Next

| variable | default | what it does |
|---|---|---|
| `FLASH_DISK_CACHE`, `FLASH_DISK_CACHE_GB`, `FLASH_DISK_EAGER` | unset, `200`, `0` | the engine's form of the server flags: the server sets them from `--disk-cache DIR`, `--disk-cache-gb` and `--disk-eager` (`1`) and removes a `FLASH_DISK_CACHE` / `FLASH_DISK_EAGER` set by hand, so use the flags |
| `FLASH_DISK_MIN_TOKENS` | `2048` | shorter conversations are not written |
| `FLASH_DISK_MIN_S` | `60` | at most one file per conversation per this many seconds when it leaves VRAM |
| `FLASH_DISK_LOAD_S` | `30` | how long a prompt waits for its file before it prefills |
| `FLASH_DISK_RESERVE_GB` | `1` | free room left on the disk |

## One name on every model, since 2.5.0

The first set of common names. The [common options](advanced.md#common-options) replaced it in 2.7.3; these variables still work.

Since 2.5.0 the main settings have the same name on every model that has the function. Each model's own name keeps
working; when both are set, the model's own name wins and the start-up log says so. The line
`[settings] common names for ...` shows what was set.

| setting | what it does | default | the model's own name |
|---|---|---|---|
| `QE_MAX_SEQS` | the most conversations at once; GLM-5.3-Flash and DeepSeek-V4.1-Flash serve them in turns | 27B `16`; Flash-Next `32` on 3 cards of 22 GiB or more, else `16`; Qwen4-35B-A3B `32` on 1 or 2 cards of 24 GB, else `16`, small cards `4` or fewer; gpt-oss-120B `8` (`4` with a context below 32,768); GLM, DeepSeek, Inkling `8`; Mistral 5 Nano `32`; Muse Glimmer 1.5 `16` | Flash-Next and Qwen4 `FLASH_MAX_SEQS`, gpt-oss `GPTOSS_SLOTS`, GLM `GLM_CONVS`, Inkling `INK_SLOTS`, DeepSeek `--max-active`, Mistral 5 Nano `M5_SLOTS`, Muse Glimmer 1.5 `GLIMMER_SLOTS` |
| `QE_KV_ARCHIVE_GB` | host RAM for idle conversations, in GiB; `0` = off (DeepSeek then also serves one request at a time) | 27B, Flash-Next, Qwen4, Mistral 5 Nano: set by the host's RAM ([below](advanced.md#archive-default)); DeepSeek `32`; gpt-oss, Inkling `128`; GLM 32 GB (29.8 GiB); Muse Glimmer 1.5 35 % of the RAM; less on machines short of RAM | Flash-Next and Qwen4 `FLASH_KV_ARCHIVE_GB`, GLM `GLM_ARC_GB`, Muse Glimmer 1.5 `GLIMMER_HOST_GB` (all three in GB of 10^9 bytes), DeepSeek `--archive-gib` |
| `QE_KV_BITS` | the format of the K/V cache in bits: `16`, `12`, `8` or `4`, as far as the model has it; on every model since 2.7.3, before on the 27B, Flash-Next and Qwen4 only | by model ([table](kv-cache.md#format)) | Flash-Next and Qwen4 `FLASH_KV_BITS`, gpt-oss `GPTOSS_KV`, Inkling `INK_KV`, GLM `GLM_KV`, DeepSeek `DSV4_KV_PACKED`, Mistral 5 Nano `M5_KV_BITS`, Muse Glimmer 1.5 `GLIMMER_KV` |
| `QE_COMM` | transfer path between the cards during prompts: `auto`, `p2p`, `ce`, `host` (also `pull`, `push`); 27B, Flash-Next, Qwen4 and Mistral 5 Nano only | `auto` | Flash-Next and Qwen4 `FLASH_COMM` |

Before 2.5.0 these four names did nothing on Flash-Next and Qwen4. If one of them is set for all your models, it now
takes effect there too. A common name never keeps a model from starting. A value that is too high for
the model or the card is lowered, or the automatic choice stays, and one `[settings] warning:` line shows what was wanted,
what is used and why:

- `QE_MAX_SEQS`: a number at or below the automatic one is always honoured. Flash-Next and Qwen4 take 1 to 32 on cards of
  22 GiB or more. Above 16 that needs 16 GiB free on every card at the start (18 GiB with one card), and not `FLASH_KV=ram` or
  `FLASH_CTX_FIT=0`; more conversations can leave a shorter context when `--max-ctx` is very long. GLM and DeepSeek take 1
  to 64. Everywhere else (small cards, gpt-oss, Inkling) the automatic number is the most you get. In the pipeline modes it is
  at most 16.
- `QE_KV_ARCHIVE_GB`: at most the host's RAM minus 8 GiB (minus 5 % on large machines), shared by the replicas. On Windows
  Flash-Next and Qwen4 take only `0`. gpt-oss and Inkling cap the archive as it fills.
- `QE_KV_BITS` and `QE_COMM`: a value the model doesn't know keeps the default; so does `QE_COMM` on four or more cards with
  `FLASH_KV=ram`.

To set an exact value, use the model's own name; it is never changed. The 27B reads the `QE_` names itself, so there they are
exact. With `--replicas` on Qwen4 the values count for each replica. The old DeepSeek server (`QE_DSV4_LEGACY=1`) doesn't read the common names. The VRAM kept free per card has no common name, because the models count it differently: the 27B's
`QE_RESERVE_GB` (default 1.5) includes the memory for later work buffers, Flash-Next's and Qwen4's `FLASH_EC_MARGIN_MB`
(default 256) has that added on top.

## Log lines of single engines

| symptom (log line or behaviour) | what it means | what to try |
|---|---|---|
| `[qflash] FAULT non-finite values in the forward ...`; the request gets an error (HTTP 500 or an `error` event in a stream) | The output-head guard (`FLASH_GUARD=1`, default) caught non-finite values before they became tokens. The request fails, its conversation is dropped from the cache, the server goes on. | Note the prompt and the log lines and report them. The same fault repeated (same tokens, position and step) counts once; more than `FLASH_GUARD_MAX` (default 4) distinct faults within 5 minutes stop the process so a supervisor can restart it. `FLASH_GUARD=2` only logs, `FLASH_GUARD=3` stops at the first fault (for debugging), `0` turns the guard off. |
| Non-finite values that appear only in long-prompt prefill | Possibly the prefill attention with block selection. | Diagnostic only: `FLASH_ATTN_PFSEL=0` uses the per-row prefill attention kernel (slower at long prompts). If that fixes it, please report it. |
| `graph instantiate out of memory (N MB free): dropped K cached graphs, retrying` | A CUDA graph for a new conversation shape did not fit next to the expert cache. The engine dropped its cached graphs and retried. Since 1.3.4.1 the graphs have their own room (`FLASH_GRAPH_MB`), so this should be rare. | Nothing; graphs are rebuilt as needed. If it repeats, raise `FLASH_GRAPH_MB`. |
| `graph instantiate still out of memory (...): this step and the next 64 new shapes run without graphs` | The retry did not fit either; those steps run without a graph (same output, slower only for those steps). | If it shows up often, raise `FLASH_GRAPH_MB` (default 256 per card, e.g. `384`), at a small cost in decode and prefill speed. |
| `graph instantiate out of memory ...: freed the 64 MB emergency reserve, retrying`, then `dropped K of N cached graphs (least recently used), retrying` / `still out of memory: dropped the other ...` | Since 1.3.4 the engine first gives up a small reserve (`FLASH_OOM_RESERVE_MB`, default 64 per card; taken back only once there is clearly room again), then drops the least recently used half of its cached graphs, then the rest, before it runs a step without a graph. A graph launch that runs out of memory uses the reserve too. | Nothing; `FLASH_GRAPH_LRU_FRAC=1` drops all graphs at once, `FLASH_OOM_RESERVE_MB=0` turns the reserve off. |
| `collective timeout (host): engine job '<name>' not finished after 120 s ...; ranks still in it: ...`, exit code 75 | An engine step did not finish: a card or the driver stalled (`FLASH_RUN_TIMEOUT_S`). The open requests get an error (`[fatal] the engine is ending the process ...`), then the process ends so that it can be restarted. | Check `dmesg` for Xid lines; report the log with the line. Profiling the server with a tool that is not detected: `FLASH_RUN_TIMEOUT_S=0`. |

## Reproducible text

Flash-Next: not by default. At temperature 0, two runs can differ where two tokens are nearly tied, depending on what shares a step and on what ran on the cards before. `FLASH_ATTN_CHUNK=1` makes the same request give the same text whatever shares a step and whatever state the machine is in; use it to compare runs, reproduce a report or run tests (Qwen4-35B-A3B: together with `FLASH_STATE16=0 FLASH_BLK_HI=0`). It does not make answers closer to BF16, and it costs speed (see `FLASH_ATTN_CHUNK` under [Tuning](#qwen38-flash-next)). It holds per setup: a different number of cards can give different text, and I didn't measure it across cache hits and misses. I found the class of the cause (float sums in the decode path), but I can't explain why earlier load on the cards changes the result. For one conversation run through long prefills, add `FLASH_DETERMINISTIC=1 FLASH_LOOKUP=0`.

Mistral 5 Nano: in my tests a greedy reply doesn't depend on what else is running, but it can depend on the cache. When a prompt
continues from a state the server still holds and adds at most 24 new tokens, those go in as decode steps instead of a prompt
chunk, and the two round differently. So the same prompt can give a different, equally valid text the second time, or when
several requests with the same beginning arrive together.

27B: not bit for bit across cache hits and
misses, batch sizes or shared prefill batches (different kernels split near-ties differently). On every engine this
includes conversations that share their beginning with one the server still holds (the same system prompt, for
example): the shared part is reused, the rest is computed in a call of another size, and where two tokens are nearly
tied the reply can differ from the same request sent to a freshly started server. Greedy output is reproducible within
one installation: the 27B times its GEMM kernels once and keeps the choice in `~/.cache/qengine`, so a fresh tune (a
new version whose GEMM code changed, a cleared cache, or a container without a persistent `~/.cache/qengine` volume) can change tokens where
two are nearly tied. A fresh tune can settle a few near-equal tile choices differently; the step time is the same either
way, but the greedy text, and with it how often the drafts are accepted, can differ. So single-stream numbers with
drafts can differ between setups: on my 3 cards the 27B concurrency probe at one stream gave about 315 or 370 tok/s
with two tables that differ in one of 144 choices, at the same step time (a development build of 2.2).

## Profiling a decode step (Qwen4-35B-A3B, Qwen3.8-Flash-Next, DeepSeek-V4.1-Flash)

| setting | default | what it does |
|---|---|---|
| `QE_LEDGER` | off | path of a JSON file (`1`: `./qe_ledger_<pid>.json`): the engine records the GPU time of every phase of the single-sequence decode step (HC, attention, router, experts, head, drafter; DeepSeek-V4.1-Flash also the CPU expert lane) per card and writes the file at exit. Output is unchanged; the step is slower while it is on (Qwen4-35B-A3B: about +9 % GPU step time) |
| `QE_LEDGER_EVERY` | `1` | with `QE_LEDGER`: read the phase times of every n-th step only |

## Profiling

- **Prefill under `nsys`**: set `FLASH_GRAPH=0`. Prefill batches run as captured CUDA graphs, and a default `nsys`
  trace (`--cuda-graph-trace=graph`) records each replay as one graph activity, without its kernels. With
  `FLASH_GRAPH=0` every kernel is launched eagerly and shows up in the kernel table. It turns off the graphs of decode
  too, so use it for profiling only. Known limit: `--cuda-graph-trace=node` was reported to crash the engine at the
  start of prefill (1.7.3, Qwen4 on 4 cards); use `FLASH_GRAPH=0` instead.
- **One range of prefill passes** (server, Flash-Next and Qwen4): `FLASH_PROF_PF=a,b` calls `cudaProfilerStart` before
  prefill pass `a` and `cudaProfilerStop` after pass `b` (1-based; `FLASH_PF_PASS_LOG=1` prints every pass with its
  rows and time), for `nsys profile --capture-range=cudaProfilerApi`. Since 2.1 every card finishes its queued work
  before the start and the stop, so the range holds whole passes (earlier releases captured only the head of a pass).
  `flash_run` has the same for its batches: `FLASH_PROF_BATCHES=a,b,...`.
- **Bytes between the cards** (`flash_run`, test only): `FLASH_XBYTES=1` prints, after the prompt, the bytes each card
  sent to its peers per exchange kind. It counts **prefill only**; the decode all-reduces are not counted, so a second
  report after generation shows the same numbers.

## Build the Flash-Next model directory yourself

**Use my checkpoint instead:** [bpx03/Qwen3.8-Flash-Next-QEngine](https://huggingface.co/bpx03/Qwen3.8-Flash-Next-QEngine)
is the supported way to run Flash-Next. This section is for people who want to reproduce the conversion or convert
another checkpoint. The converter quantizes the BF16 dense parts of a third-party checkpoint itself: the DeltaNet
projections to INT8, the shared expert and the n-gram key / value projections to INT4 round-to-nearest, without the
calibration my checkpoint has. That costs quality: on the public BF16 set (see [Quality](benchmarks.md#quality)) a conversion with
these formats measured a mean KL of about 0.145, against 0.114 for my checkpoint (and 0.267 for the older all-INT4
round-to-nearest conversion). Everything needed is in this repository plus Intel's checkpoint (169 GB download):

```bash
# 1. Intel's INT4 AutoRound checkpoint
hf download Intel/Qwen3.8-Flash-Next-W4A16-AutoRound --local-dir models/Qwen3.8-Flash-Next-W4A16-AutoRound
# 2. convert -> models/Qwen3.8-Flash-Next-QE-INT4 (experts repacked, DeltaNet projections INT8 g128, other dense
#    parts RTN INT4 / BF16, INT4 MTP head). --int8 computes the INT8 values with the engine's own kernel
#    (build/qe_w8q, needs one GPU), so they equal what the engine would compute from BF16
cmake --build build --target qe_w8q
python3 tools/convert_flash_next.py --mtp-int4 --int8 in_proj_qkv,in_proj_z,out_proj
# 3. INT8 n-gram table -> models/Qwen3.8-Flash-Next-QE-INT4/ngram_int8.safetensors (51.8 GB)
python3 tools/convert_ngram_int8.py
#    optional: a 6-bit copy, 12.8 GB less pinned RAM (see "Low-bit n-gram table")
#    python3 tools/convert_ngram_lowbit.py --format q6
# 4. the three small files (shipped in data/flash-next/)
cp data/flash-next/token_rank.bin data/flash-next/expert_prior.bin data/flash-next/cold_experts.json \
   models/Qwen3.8-Flash-Next-QE-INT4/
# 5. optional, to free 169 GB: delete the download and the link to its n-gram shard
#    (the engine opens every .safetensors file in the directory, so a dangling link must go)
rm -rf models/Qwen3.8-Flash-Next-W4A16-AutoRound
rm models/Qwen3.8-Flash-Next-QE-INT4/model-00016-of-00017.safetensors
```

The Hugging Face download differs from this build in one step: its shared expert and n-gram key/value projections
are INT4 calibrated with GPTQ on my own calibration text instead of round-to-nearest (next-token KL against BF16 on
the reference set in [Quality](benchmarks.md#quality): 0.114 for the download; with round-to-nearest for those two
classes I measured 0.145). Without `--int8` the DeltaNet projections are INT4 as well, which is the 1.3.4 format
(0.267; about 4-5 % faster decode, up to 9 % at one request, about 1 GB smaller).

`convert_flash_next.py` links the n-gram shard of the download (`model-00016-of-00017.safetensors`, 102 GB) into the
converted directory; `convert_ngram_int8.py` reads it once. The engine uses the INT8 table when
`ngram_int8.safetensors` is present. Skip step 5 to keep the BF16 table (`FLASH_NGRAM=bf16`, needs the shard and
102 GB of pinned RAM). In Docker, a kept BF16 shard link must resolve inside the container: mount the download at the
same absolute path too. The converted directory is about 68 GB plus 52 GB for the INT8 table.

The three small files are optional (without them: full-vocabulary drafting, cold groups chosen by index):

| file | size | what |
|---|---:|---|
| `token_rank.bin` | 972 KB | MTP draft vocabulary ranking (the same file as the 27B's, same tokenizer) |
| `expert_prior.bin` | 96 KB | per-token routing probabilities, seed order of the expert cache |
| `cold_experts.json` | 5 KB | the expert groups that start in host memory |

The two expert files can be generated from routing counts of your own prompts (not bit-identical to the shipped
files, which come from a router trace):

```bash
FLASH_STATS=stats.bin build/flash_run --model models/Qwen3.8-Flash-Next-QE-INT4 --ids @prompt.ids --gen 512 --k 3
python3 tools/flash_expert_prior.py stats.bin models/Qwen3.8-Flash-Next-QE-INT4/expert_prior.bin
python3 tools/flash_cold_experts.py stats.bin > models/Qwen3.8-Flash-Next-QE-INT4/cold_experts.json
```

`build/flash_run --model <dir> --ids @prompt.ids --gen 256 --k 3` is a command-line runner on token ids (it uses every
GPU in `CUDA_VISIBLE_DEVICES`).

## Measurements

All on my machine (3× RTX 3090, PCIe 4.0 x16, P2P unless noted; "2 cards" are two of its cards), Flash-Next.

**Requests that arrive together** share prefill batches since 1.3.1. Burst of N simultaneous
requests with distinct prompts, prefill throughput until the last first token and the slowest time to first token,
one prompt per batch → shared batches:

| burst | 3 cards: prefill tok/s | 3 cards: slowest TTFT | 2 cards: prefill tok/s | 2 cards: slowest TTFT |
|---|---:|---:|---:|---:|
| 4 × 1K tokens | 4,816 → 7,311 | 0.87 → 0.57 s | 2,211 → 5,169 | 1.89 → 0.81 s |
| 8 × 1K tokens | 4,246 → 6,269 | 1.97 → 1.33 s | 1,961 → 3,360 | 4.26 → 2.48 s |
| 8 × 16K tokens | 5,850 → 6,080 | 21.9 → 21.1 s | 3,061 → 4,434 | 41.9 → 28.9 s |

With 8 agents at once on 2 cards the median time to first token went from 1.10 to 0.66 s (p90 3.9 → 0.8 s) at the
same decode speed.

**Slow links.** Two cards whose link carries only 3.3 GB/s per direction (PCIe Gen2 x8 class, emulated with the
copy-engine path): prefill 4.1K tok/s at 10K and 4.5K tok/s at 90K tokens (1.3.1).

**KV cache in host RAM** (`FLASH_KV=ram` with 1M tokens against the VRAM pool, 3 cards, a development build before 1.3.1):

- 4 agent conversations of 128K each, then rounds where all 4 send a follow-up at once: 2.5 s instead of 3.5 s per
  round; time to first token 0.2-0.4 s instead of 1.0-1.3 s (with the VRAM pool only 2 of them fit);
- 8 agent conversations of 64K each: 3.2-4.7 s instead of 4.3-4.7 s per round;
- a 250K prompt arriving next to 8 decoding streams: started at once and answered in 102 s, against 166 s of waiting
  for room; the 8 streams kept their speed;
- agent throughput at 8 at once with short prompts: 818 against 926 tok/s, about 12 % lower;
- one conversation at 32K: decode step 1.2 % slower, prompt 2-3 % slower.

On 1.3.1, 4 conversations of ~64K tokens, then 3 rounds where all 4 send a follow-up at once:
output 455 → 580 tok/s and time to first token 0.48 → 0.24 s on 3 cards; 233 → 332 tok/s and 0.90 → 0.40 s on 2 cards.
10 of 10 runs with 8 conversations of 64K each completed every request without an error.

**2 cards against 3**: next-token KL of the 2-card engine against the 3-card engine 9.1e-5, within its run-to-run
noise. **INT8 n-gram table against BF16**: next-token KL on 72 held-out prompts below the run-to-run noise, the same
greedy agreement and MTP acceptance, needles found at 5K-200K tokens.
