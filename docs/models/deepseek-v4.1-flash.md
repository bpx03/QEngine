# DeepSeek-V4.1-Flash

Back to the [README](../../README.md). Settings for every model: [common settings](../advanced.md#common-settings).

**DeepSeek-V4.1-Flash**, run from the third-party Maya-S GGUF files as they are
([peasantsmith/DeepSeek-V4.1-Flash-1017-Maya-GGUF](https://huggingface.co/peasantsmith/DeepSeek-V4.1-Flash-1017-Maya-GGUF)): a large sparse
mixture-of-experts model (384 routed experts per layer, Engram n-gram memory, compressed sparse attention) on three
24 GB cards plus about 170 GB of host RAM, with a DSpark draft model, 262K context. RTX 3000 / 4000 series only.

**Weights**: the Maya-S GGUF files as they are: experts IQ2_XXS / IQ2_S / IQ3_XXS / IQ3_S, dense Q8_0, Engram Q6_K. Headline speed and quality: the [model table](../../README.md#models).

## How it runs

DeepSeek-V4.1-Flash-1017: 40 layers, 384 routed experts per layer plus a shared expert, Engram n-gram memory tables and
compressed sparse attention. QEngine runs it on three 24 GB cards plus host RAM, with the DSpark draft model for
speculative decoding. It runs in the same server and API as the other models, with the
limits listed below.

**Model files.** I do not ship weights for this model. QEngine runs from the **Maya-S GGUF files** on Hugging Face
([peasantsmith/DeepSeek-V4.1-Flash-1017-Maya-GGUF](https://huggingface.co/peasantsmith/DeepSeek-V4.1-Flash-1017-Maya-GGUF),
revision `c33d87b8`), read as they are: the routed experts (IQ2_XXS / IQ2_S / IQ3_XXS / IQ3_S), the dense weights
(Q8_0), the Engram tables (Q6_K), the tokenizer and the chat format from the GGUF metadata, and the DSpark drafter from
the `dspark/` folder next to `Maya-S/`. Nothing is converted on disk and the model directory is never written. About
347 GB with the drafter (`dspark.*`; the other `dspark-xs*` files there are not read):

    hf download peasantsmith/DeepSeek-V4.1-Flash-1017-Maya-GGUF --revision c33d87b8 \
      --include "Maya-S/*" "dspark/dspark.*" --local-dir models/DeepSeek-V4.1-Flash-1017-GGUF
    server/run.sh 8080 --model models/DeepSeek-V4.1-Flash-1017-GGUF/Maya-S

The server recognises the model from the GGUF metadata (architecture `deepseek41`) and loads the DSV4 engine
(`build_dsv4/libqdsv4.so`, built by `src/dsv4/build.sh`; the Docker image has it). Other revisions are not tested: the
start checks the model's dimensions and stops with the reason if they differ. The first start writes a few derived
files (tokenizer, the drafter's experts re-packed for the GPU, Engram hash constants) into
`~/.cache/qengine/dsv4/<model id>` (`--cache-dir` moves it; Docker: the `qengine-cache` volume), so the first start takes longer. After that the server
is ready about 41 s after start with the files in the page cache.

**What it needs**

- **TP3 by default:** the first three CUDA-visible 24 GB GPUs (sm_86 or sm_89) unless you select a subset/order
  with `--devices`. The executable is built for sm_86, which runs on sm_89; sm_120 is not supported.
  Six-card operation is opt-in; see [TP6 bring-up](#tp6-bring-up) below. Each card's expert pool is sized from its free VRAM.
- **For TP3, all-pairs GPU P2P is recommended, not required.** With it, the context reservation is lazy:
  `--max-ctx` defaults to 262,144 and short chats run as fast as at 32K, because the long-context memory is taken from
  the expert pool only while a long prompt needs it and given back after. Without it (a stock driver, or
  `DSV4_NOCTXLAZY=1`) the reservation is static: `--max-ctx` still defaults to 262,144, but its memory is held for the
  whole run, so fewer experts fit in VRAM (on my cards without P2P, decode 2-3 % slower at short context than with
  `--max-ctx 32768`). When that context does not
  leave 8 GiB free on the fullest card, the start halves it (down to 32,768) with a WARNING line. Without P2P the cards
  also exchange through pinned host memory. A start-up line says which reservation runs. An explicit `--max-ctx`
  always wins.
- **Host RAM: about 170 GB free** for the full setup (on my machine `MemAvailable` drops by about 165 GB while it
  serves a 233K-token conversation). With less, the engine keeps fewer host copies of the experts and reads the rarest
  ones from the GGUF files; I tested that under a RAM hog taken while it serves, not on a machine with less RAM. It never allocates past `MemAvailable` minus
  a safety margin: it serves slower instead of running into the out-of-memory killer, and gives memory back while
  serving when the host runs short.
- **An NVMe drive for the model files.** The two Engram shards (5 and 6, about 161 GB) stay on disk and are read row by
  row while a prompt is processed. A hard disk or a network share is far too slow for this.
- **A CPU with AVX-512 is recommended; AVX2 is the minimum** (x86-64-v3: AVX2, FMA, F16C, BMI2). The experts that are
  not in VRAM run on the CPU. The engine picks its CPU kernels at start: the AVX-512 kernels need the Zen 4 set
  (AVX-512 with VNNI, VBMI, BITALG, BF16: AMD Zen 4 / Zen 5, Intel Sapphire Rapids and later); other CPUs get the AVX2
  kernels, with the same output but slower decode. The start-up line
  `CPU lane: N threads, AVX-512 kernels` shows which. The CPU part uses 24 threads by default
  (`--engine-args "--cpu-threads N"`).
- Linux and an NVIDIA driver with CUDA 13.1 support, as for the other models.

**What works**

- The same server and API as the other models: OpenAI `POST /v1/chat/completions` (streaming or not), Anthropic
  `POST /v1/messages` and `count_tokens`, `GET /v1/models`, `GET /health`. Responses carry `timings` (prompt and
  decode tokens and seconds).
- **Thinking** on by default (`--think`, a request's `enable_thinking`). `reasoning_effort`: `low`, `medium` / `high`,
  `max` / `xhigh`, or a number 1-100 (default 75); `none` turns thinking off. The reasoning comes back in
  `reasoning_content` (OpenAI) or thinking blocks (Anthropic). The thinking budget (`--thinking-budget`, a request's
  `thinking.budget_tokens` / `thinking_budget`) closes the reasoning at its count.
- **Tool calls** in the OpenAI and Anthropic formats (the model's own DSML call blocks are parsed into tool calls),
  `tool_choice` (`auto`, `none`, `required`, a named tool) and **structured output** (`response_format` `json_object`
  / `json_schema`).
- **Several requests at once** (agents): up to `--max-active 8` are in service, more wait in the queue. They take turns
  on the GPU: a long prompt in chunks of 10,240 tokens, an answer in slices of 16 decode passes, so a short request does
  not wait behind a long prompt or a long answer. The engine decodes one conversation at a time, so the total speed
  stays that of one request; a switch between conversations is exact (each one's text is the same as served alone with
  the same expert state).
- **Shared system prompts** (agent teams): when a second conversation starts with the same system message (tools
  included, at least 1,024 tokens) as an earlier one, that part is kept once, and every later conversation with it
  starts from the kept copy and computes only its own part. `--no-prefix-share` turns it off.
- **Multi-turn reuse and a host-RAM archive**: a follow-up turn reuses the cached prompt, also with thinking on;
  regenerating a reply reuses it too. Idle conversations move to host RAM (`--archive-gib`, default 32 GiB, least
  recently used out first) and come back with a copy instead of a recompute. `cache_prompt: false` in a request forces
  a full prefill. `usage.prompt_tokens_details.cached_tokens` shows what was reused.
- **Stop strings** (`stop`), matched in the answer only, never inside the reasoning.
- **Sampling**: `temperature`, `top_p`, `top_k`, `min_p`, `seed`; defaults from the GGUF metadata (temperature 1.0,
  top_p 1.0) unless set with `--temperature` / `--top-p`. Speculative decoding with DSpark keeps the sampled
  distribution exact.
- **Monitoring**: `qetop` and the dashboard on the metrics port (`/api/stats` has a DSV4 panel: held conversation,
  archive, K/V pool, prefix entries, passes). A conversation that has to be computed again because it left the archive
  shows up as a refill, counted with the prefill.

**Known limits**

- Text only: no images. No logprobs, no presence / frequency penalty (the DSV4 sampler has none). Activation
  steering works with your own vectors (`QE_STEER` / `QE_STEER_DIR`: hidden size 5120, layers 0..39, or one shared
  direction; see [Activation steering](../advanced.md#activation-steering)); no vector is included for this model.
- **Constrained replies**: structured output and `tool_choice` `required` / a named tool decode greedy replies
  (temperature 0) on DSpark passes, each pass checked against the grammar (the same text as one masked step per
  token, about 1.6x faster); sampled constrained replies decode one token per step without drafts, so they are slower.
  `QE_DSV4_GRAM_PASS=0` turns the passes off.
- **One conversation decodes at a time.** Several requests share the GPU in turns, so the total output speed with 8
  agents is about that of one (on my cards 66 tok/s for 4 agents with unrelated prompts, 98 tok/s for 8 agents that
  share a system prompt), and each agent gets its share.
- **Greedy text depends on more than the prompt.** Which experts sit in VRAM changes as the model runs, and the GPU and
  CPU paths round differently, so the same greedy request can give a different text after unrelated requests, with
  another amount of free VRAM (a desktop on a card), with another `--cpu-threads`, with another `--max-ctx` and when a
  prompt is fed in chunks (beside other requests, or after a shared system prompt). The last three come from the
  prefill's CPU expert split: `DSV4_NOCPUPF=1` removes them at a prefill cost. `--tier-reset` makes repeats of
  a request give the same text (see Settings).
- Editing an earlier message re-processes the prompt from that point (reuse works when the new prompt extends an old
  one or a kept system prompt).
- Quality is that of the Maya-S quantization (2- to 3-bit experts, Q8_0 dense weights, Q6_K Engram), not of the
  original checkpoint.
- Decode speed at long context (256-token replies, greedy, on my cards): 103 tok/s with 117K tokens of context and 91
  tok/s with 233K, against 76-106 tok/s for three prompts at short context.

## Docker

- DeepSeek-V4.1-Flash: mount the folder that holds both `Maya-S/` and `dspark/` and point `QE_MODEL` at
  `Maya-S`, e.g. `-v /path/to/DeepSeek-V4.1-Flash-1017-GGUF:/app/models/dsv4:ro -e QE_MODEL=/app/models/dsv4/Maya-S`.
  Symbolic links inside the mount must resolve inside the container (mount their targets at the same paths). The
  image carries the DSV4 engine built for sm_86 only (it runs on sm_89 cards as is). Engine settings go in with `-e`
  (`-e DSV4_EGMIRROR=...`), server flags in `QE_EXTRA_ARGS` (`--route-margin 0.05`).

## TP6 bring-up

TP6 is one tensor-parallel mesh of six RTX 3090s, not two pipelines of three. **All 30 directed CUDA peer links
must be usable.** A bridge or `nvidia-smi topo -m` alone does not establish that. The engine enumerates the real CUDA
devices, checks `cudaDeviceCanAccessPeer` and enables every ordered link before loading weights. It refuses to start
on a missing GPU or link, or with `DSV4_NOP2P` set. There is no TP3 or host-exchange fallback for TP6.

The existing Maya-S GGUF is used in place. TP6 assigns whole 8-head `wo_a` groups: `[1, 2, 2, 1, 1, 1]`, owner first,
then helpers in CUDA ordinal order. `wq_b` covers those same heads (512 rows per head); `wo_a` uses 1,024 rows per
group, and `wo_b` uses `[832, 864, 864, 864, 864, 832]` output rows in 32-row tiles. The owner performs all 32 indexer
heads and sends the selected keys and K/V to the other ranks. Decode gathers tagged X2/X3 and expert X4/X5 records
from up to five peers; the expert sum still consumes route choices in the same order. Long prefill sends selection
and K/V to each helper and synchronizes its projection/`wo_b` completion before the owner can reuse the buffers;
short chunks or a failed cuBLASLt shape check can use the owner's full attention staging, with expert work still
distributed. The head shards the 129,280 vocabulary rows at 8-row boundaries, with all five helper completions
consumed by the final rank. Stock TP3 keeps `2/3/3` attention groups and `1696/1728/1696` projection rows.
Different expert placement and floating-point reduction grouping do not promise bitwise TP3/TP6 equality.
Variable-width groundwork: [wannagoxuf, QEngine #147](https://github.com/bpx03/QEngine/pull/147) at
`04ced8aeae8553459306ed6f075e96926c94acfa`; that upstream result measured four 4090s, not TP6.

**Build on Linux/x86-64.** From the source archive root with CUDA 13.1.1 and GCC ≥ 13 (Ubuntu 24.04), run:

```bash
CXX=g++ OUT="$PWD/build_dsv4" bash src/dsv4/build.sh
```

Or build the same ELF CLI and shared library from Windows Docker Desktop (Linux containers) or Linux, using
a Git archive/extraction with LF shell files, not a CRLF Windows checkout:

```bash
docker run --rm --platform linux/amd64 \
  --mount "type=bind,source=$PWD,target=/src" -w /src -e OUT=/src/build_dsv4 -e CXX=g++ \
  nvidia/cuda:13.1.1-devel-ubuntu24.04@sha256:9cf8694a27722418a1f175d90f85d5afb5a728fd4a9907d7f0565efecfa14d32 \
  bash src/dsv4/build.sh
```

The package's `dsv4_run` and `libqdsv4.so` go in `build_dsv4/` in the matching source tree. Native launch needs a
compatible NVIDIA driver, CUDA/cuBLAS 13.1 runtime and the server's Python requirements. Check `ldd` on the target
for `not found` before using a transferred binary; use the container on a host without matching glibc/cuBLAS.

**Map the six GPUs and check peer access on the rig before loading the model.** Inspect the mapping and set
`GPU_UUIDS` to six distinct `GPU-…` UUIDs, comma-separated in the desired order. Rank 0 is the first UUID, rank 5
the sixth. Use the same UUIDs/order in the preflight and server. The preflight logs every CUDA rank's PCI address.

```bash
nvidia-smi --query-gpu=index,uuid,pci.bus_id,name,memory.total --format=csv
nvidia-smi topo -m
nvidia-smi topo -p2p r
nvidia-smi topo -p2p w
: "${GPU_UUIDS:?set the six RTX 3090 UUIDs in rank order}"
DSV4_NC=6 CUDA_VISIBLE_DEVICES="$GPU_UUIDS" build_dsv4/dsv4_run --check-devices
```

Proceed only after `DSV4 TP6: all 30 directed CUDA peer links enabled`. On a missing link, retain the rank/PCI and
error output; do not install or change drivers as part of this test. `QE_DEVICES` (or `QE_GPUS` in Docker) sets the
visibility mask, not the TP width: without opt-in, the first three GPUs in mask order are used even if four, five,
or six are visible. Set `DSV4_NC=6` or explicitly pass six distinct `--devices` indices within the visibility mask
to request TP6. The engine rejects TP6 if the final expert pool has zero slots across all ranks; TP3 retains its
fallback. An explicit six-rank request cannot silently use a TP3 library.

**Native server** (existing weights path; Python dependencies installed in the selected environment):

```bash
export MAYA_ROOT=/path/to/DeepSeek-V4.1-Flash-1017-GGUF  # contains Maya-S/ and optionally dspark/
DSV4_NC=6 QE_DEVICES="$GPU_UUIDS" DSV4_PPROF=1 \
  server/run.sh 8080 --model "$MAYA_ROOT/Maya-S" --max-ctx 32768 --no-dspark --think 0 \
  2>&1 | tee dsv4-tp6.log
```

**Docker alternative** (same GPU UUIDs; do not use the stock image):

```bash
docker build --build-arg VISION=0 --build-arg CUDA_ARCHS=86 \
  --build-arg REVISION="$QE_REVISION" -t qengine:dsv4-tp6 .
docker run --rm --gpus all -e DSV4_NC=6 -e CUDA_VISIBLE_DEVICES="$GPU_UUIDS" \
  --entrypoint /app/build_dsv4/dsv4_run qengine:dsv4-tp6 --check-devices
docker run --rm --name dsv4-tp6 --gpus all --ipc host --ulimit memlock=-1 \
  -p 127.0.0.1:8080:8080 -v "$MAYA_ROOT:/app/models/dsv4:ro" \
  -v dsv4-tp6-cache:/root/.cache/qengine \
  -e DSV4_NC=6 -e QE_DEVICES="$GPU_UUIDS" -e QE_MODEL=/app/models/dsv4/Maya-S \
  -e DSV4_PPROF=1 qengine:dsv4-tp6 --max-ctx 32768 --no-dspark --think 0 \
  2>&1 | tee dsv4-tp6.log
```

Set `QE_REVISION` to the source tip SHA when building from an archive. Substitute the host-side `MAYA_ROOT` above;
do not download or duplicate the shards. `DSV4_PPROF=1` is diagnostic, not a benchmark setting.

**One turn.** Wait for `curl -fsS http://127.0.0.1:8080/health`. In another terminal, capture per-card activity while
the request runs (`nvidia-smi --query-gpu=timestamp,index,uuid,utilization.gpu,memory.used --format=csv -lms 200 |
tee dsv4-tp6-gpus.csv`; stop it after the response). From a Linux shell:

```bash
python3 -c 'import json; print(json.dumps({"model":"deepseek-v4.1-flash-qengine","messages":[{"role":"user","content":"firefly "*768+"\nWrite two short sentences about fireflies."}],"temperature":0,"max_tokens":64,"stream":False}))' |
  curl -fsS http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' --data-binary @- |
  tee dsv4-tp6-turn.json
python3 -c 'import json; d=json.load(open("dsv4-tp6-turn.json")); u=d["usage"]; assert u["prompt_tokens"]>=512 and u["completion_tokens"]>1; print(u, d["choices"][0]["finish_reason"], d["choices"][0]["message"]["content"])'
```

Retain the six rank/PCI, attention-role, pool, head and ready lines, and the per-card `pprof` and utilization samples.
Confirm all six contribute during prefill/decode, then repeat against the same prompt with DSpark enabled (omit
`--no-dspark`) if its files are present. Before deployment, also compare TP3 vs TP6 golden completions/logits and
exercise long-context growth and resume. No six-GPU throughput or hardware correctness is established by the build.

## Settings

The [common settings](../advanced.md#common-settings) apply (`--max-ctx`, `--think`, `--reasoning-effort`, `--thinking-budget`, `--temperature`,
`--top-p`, `--served-name`, `--host`, `--port`, `--metrics-port`); presence / frequency penalties and `--vision` do
not; activation steering (`QE_STEER*`) does. The full list is in [docs/advanced.md](../advanced.md#deepseek-v41-flash).

| setting | default | what it does |
|---|---|---|
| `--model <dir>` (Docker `QE_MODEL`) | – | the `Maya-S` directory of the GGUF files; the DSpark drafter is read from `<dir>/../dspark` |
| `DSV4_NC` | `3` | `6` opts into one TP6 mesh; requires six real devices with peer access between every ordered pair |
| `--max-ctx` | `262144` | context per conversation; with P2P the long-context memory is taken from the expert pool only while needed (short chats as at 32K); without it, it is reserved at start (halved, down to 32,768, when it would leave less than 8 GiB free on a card; logged); a start-up line says which; an explicit value wins |
| `--archive-gib` | `32` | host RAM for idle conversations (least recently used out first; it shrinks when the host runs short); `0` = off |
| `--max-active` | `8` | requests in service at once (they take turns); more wait in the queue |
| `--route-margin` | off | opt-in, **approximates** the routing: when the router picks an expert that is not in VRAM and a VRAM-resident expert scored within this margin, the resident one runs; `0.05` is the tested value (decode 7-20 % faster on three prompts, negative log-likelihood 1.641 against 1.623 on my gate texts); logged at start |
| `--tier-reset` | off | opt-in: after each request the expert placement goes back to its state after loading, so repeating a greedy request gives the same text; serves one request at a time and turns prefix sharing off; costs decode speed |
| `--no-prefix-share` | off | off-switch: no shared copies of system prompts |
| `--no-dspark` | off | off-switch: decode without the draft model (much slower) |
| `--engine-args "<flags>"` | – | engine flags, e.g. `--cpu-threads N` (default 24), `--reserve-gb X` (VRAM left free per card, default 0.6) |
| `DSV4_EGMIRROR` | off | faster long prompts on btrfs / XFS through reflink copies of the two Engram shards ([docs](../advanced.md#deepseek-v41-flash)) |

## Benchmarks

**1.5.0** (November 19, 2026; 3 cards, P2P, defaults; club-3090 tools): single-stream decode narrative / code 88 /
120 tok/s, prefill 10K / 90K 4,217 / 4,895 tok/s (first token 2.35 / 17.8 s), 70 / 73 / 78 / 78 tok/s total at 1 / 4
/ 8 / 16 streams (requests take turns; `--max-active 16` for 16). Quality: negative log-likelihood 1.635 on my gate
texts (no full-precision reference fits on this machine); 8-pack under [Quality](../benchmarks.md#quality).

More points (November 20, 2026, release build; 3 cards, defaults unless noted, greedy, DSpark on; one run each):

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

The no-P2P column ran with the default 262,144 context, so its reservation is static (`DSV4_NOP2P=1` on the same
machine).
