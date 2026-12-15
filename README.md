# QEngine

![QEngine: fast local AI on RTX 3000, 4000 and 5000 series cards](docs/img/qengine.jpg)

<p align="center">
  <a href="https://buymeacoffee.com/bpx03"><img src="https://cdn.buymeacoffee.com/buttons/v2/default-yellow.png" alt="Buy me a coffee" height="60"></a>
  <br>
  <sub>Built and tested on one home machine. If QEngine helps you, a coffee keeps it going.</sub>
  <br><br>
  <sub><b>🏆 Hall of Fame</b>: thank you to everyone who supports QEngine<br>
  Hazelhof, bolhaskutya, Predictor Andrzej (also known as Jensen Huang and Sam Altman), HenryK, paul, voidwalker, eddietheengineer, Jun, L2892, shaxs, florett</sub>
</p>

QEngine is an open-source (MIT) inference engine for seven models on NVIDIA RTX 3000, 4000 and 5000 series cards, with
nothing extra to install or set for any of them (tuned on the RTX 3090). It runs on **Linux and Windows**: on Windows a
simple installer sets up Qwen4-35B-A3B, Qwen3.8-Flash-Next and Qwen3.8-27B with a local chat and control panel, and
needs only the NVIDIA driver ([Windows](docs/windows.md)); the other models are Linux only for now. One server serves any of them through an
**OpenAI-compatible** and an **Anthropic-compatible** API (it works with agent clients such as Claude Code). The
C++/CUDA engines are built as shared libraries; the Python server loads them and handles the API, tool calls,
structured output, scheduling and caching.

**Community benchmarks:** results from people running QEngine on their own cards (RTX 3090, RTX 4090, 16 GB RTX 5080, CMP 170HX,
4- and 6-card setups and more) are in [Discussions → Benchmarks](https://github.com/bpx03/QEngine/discussions/categories/benchmarks).
Post yours there too: cards, setup, model, numbers.

## Models

| model | cards | weights | single-stream decode, narrative / code (tok/s) | prefill, 10K / 90K-token prompt (tok/s) | quality against a reference |
|---|---|---|---:|---:|---|
| [Qwen3.8-Flash-Next](docs/models/qwen3.8-flash-next.md) | 2 or more (tuned for 3 and 2) | [bpx03/Qwen3.8-Flash-Next-QEngine](https://huggingface.co/bpx03/Qwen3.8-Flash-Next-QEngine) | 315 / 480 | 8,254 / 8,390 | next-token KL 0.114 against BF16, top-1 agreement 89.6 % |
| [Qwen4-35B-A3B](docs/models/qwen4-35b-a3b.md) | 1 × 24 GB, or 2 (P2P not needed), or 3 ([mixed replicas](docs/models/qwen4-35b-a3b.md#three-cards-mixed-replicas) by default: TP2 + one card behind one port, 956 / 2,123 tok/s aggregate at 4 / 16 streams; one stream alone 459 tok/s, `QE_REPLICAS=0` = TP3 at 551 for single-user setups); one 8-16 GB card or two cards whose smaller one has 8-12 GB in small-VRAM mode (slower) | A-KF (recommended, 1.7.3+): [bpx03/Qwen4-35B-A3B-KF4-DenseINT8-QEngine](https://huggingface.co/bpx03/Qwen4-35B-A3B-KF4-DenseINT8-QEngine); A-INT6 (highest quality, 2 cards): [bpx03/Qwen4-35B-A3B-INT6-DenseINT8-QEngine](https://huggingface.co/bpx03/Qwen4-35B-A3B-INT6-DenseINT8-QEngine); A: [bpx03/Qwen4-35B-A3B-INT4-DenseINT8-QEngine](https://huggingface.co/bpx03/Qwen4-35B-A3B-INT4-DenseINT8-QEngine); B (fastest): [bpx03/Qwen4-35B-A3B-INT4-DenseINT4-QEngine](https://huggingface.co/bpx03/Qwen4-35B-A3B-INT4-DenseINT4-QEngine); [which one](docs/models/qwen4-35b-a3b.md#checkpoints) | A-KF: 2 cards 403 / 672, 1 card 298 / 487 (A-INT6, 2 cards: 368 / 563; B: 442 / 659) | A, 2 cards (D3): ~17,000 / ~18,300 (time to first token 0.54-0.62 / 4.71-5.20 s); A, 1 card: 10,890 / 9,774; A-KF, 2 cards (D3): time to first token 0.59-0.62 / 5.06-5.19 s | next-token KL against BF16: A-KF 0.072, A-INT6 0.041, A 0.088, B 0.131 |
| [Qwen3.8-27B](docs/models/qwen3.8-27b.md) | 3 (tuned), 2, 1 as an experiment | [RedHatAI/Qwen3.8-27B-INT4](https://huggingface.co/RedHatAI/Qwen3.8-27B-INT4) plus its MTP head; INT8 opt-in: [bpx03/Qwen3.8-27B-INT8-QEngine](https://huggingface.co/bpx03/Qwen3.8-27B-INT8-QEngine) | 275 / 524 | 6,188 / 4,994 | next-token KL 0.0154 against BF16, top-1 agreement 95.3 % |
| [DeepSeek-V4.1-Flash](docs/models/deepseek-v4.1-flash.md) | 3 × 24 GB plus about 170 GB of host RAM; RTX 3000 / 4000 series only | [peasantsmith/DeepSeek-V4.1-Flash-1017-Maya-GGUF](https://huggingface.co/peasantsmith/DeepSeek-V4.1-Flash-1017-Maya-GGUF) (third-party Maya-S GGUF files, as they are) | 88 / 120 | 4,217 / 4,895 | negative log-likelihood 1.635 on my test texts (no full-precision reference fits on this machine) |
| [GLM-5.3-Flash](docs/models/glm-5.3-flash.md) | 3 × 24 GB plus about 192 GB of host RAM | [bpx03/GLM-5.3-Flash-INT4-QEngine](https://huggingface.co/bpx03/GLM-5.3-Flash-INT4-QEngine) (my INT4 quant) | 110 / 92 | 2,920 / 3,572 | next-token KL 0.59 against the official FP8 model (three prompts: 0.45-0.77) |
| [gpt-oss-120B](docs/models/gpt-oss-120b.md) | 3 × 24 GB, all in VRAM; compute capability 8.6 (8.9 runs, untested) | [openai/gpt-oss-120b](https://huggingface.co/openai/gpt-oss-120b) (OpenAI's checkpoint as it is) | 301 / 301 | 13,280 / 5,055 | next-token KL 0.118 against an fp32 reference of the model, top-1 agreement 86.9 % |
| [Inkling-2-Mini](docs/models/inkling-2-mini.md) | 1 × 24 GB, or 2 with GPU P2P; compute capability 8.6 only | [thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) plus two small files: [bpx03/Inkling-2-Mini-QEngine](https://huggingface.co/bpx03/Inkling-2-Mini-QEngine) | 2 cards: 230 / 330; 1 card: 162 / 223 | 2 cards: 9,430 / 8,860; 1 card: 6,186 / 4,945 | next-token KL 0.00539 against an fp32 reference of the model, top-1 agreement 97.6 % (the official bf16 forward: 0.00592) |

Measured on my machine (3× RTX 3090, 24 GB, PCIe 4.0 x16, GPU P2P on), the QEngine 1.5.0 release-candidate builds
with their default settings and the club-3090 benchmark tools (November 19, 2026); Qwen4-35B-A3B: A-KF decode with the 2.4.0 release build and its DFlash2 drafter (December 15, 2026), A-INT6 decode with the 1.7.3 build (December 6, 2026), B decode with the 1.7.2 build (December 5, 2026), A prefill with the 1.7.0 pre-release build (December 4, 2026), A-KF prefill with the 1.7.3 candidate build (December 6, 2026); Flash-Next decode with the 2.4.0 release build, 3 cards (December 15, 2026); Inkling-2-Mini with the 1.6.0
release build (November 26, 2026; its KL: a development build, November 25, 2026).
How they were measured: [Benchmarks](docs/benchmarks.md#headline-numbers); task results of every model (8-pack):
[Quality](docs/benchmarks.md#quality). Each model page has what it needs, its model files, what works, its limits,
its settings and more numbers.

The current release is **QEngine 2.4.0** (`latest`): Qwen4-35B-A3B on three cards runs a two-card engine plus a one-card engine behind one port by default ([mixed replicas](docs/models/qwen4-35b-a3b.md#three-cards-mixed-replicas): more total output with several conversations or agents; one conversation alone is about 18 % slower than with `QE_REPLICAS=0`), holds 32 conversations on one or two 24 GB cards with an fp16 conversation state (about 21-23 % more output at 32 concurrent requests) and fetches its DFlash2 drafter by itself on the first start; Qwen3.8-Flash-Next decodes several conversations faster on two cards (expert prefetch); faster prefill (Flash-Next, Qwen4-35B-A3B) and batched decode on Qwen3.8-27B (a W4A8 decode GEMM for 17-64 rows). 2.3.0 brought adaptive DFlash2 draft lengths for Qwen4-35B-A3B, its opt-in 4-bit KV cache, low-bit n-gram tables, lookup drafts on pipeline stages, 27B drafters from their own config.json and a vision encoder that recovers after a GPU out-of-memory. 2.2.0 brought Qwen4-35B-A3B with only 16-24 GB of host RAM (the experts are
read from an NVMe drive, [small host RAM](docs/models/qwen4-35b-a3b.md#small-vram-mode-one-8-12-or-16-gb-card)) and on
two small cards (2 x 8 or 12 GB, or mixed pairs such as 8 + 16 GB), [bring your own model](#bring-your-own-model)
(`tools/qengine_convert.py`: a Qwen4-35B-A3B fine-tune or LoRA adapter in the layout of an official checkpoint, with a
quality report), a thinking loop guard (on by default), per-request `timings` in every response, GLM-5.3-Flash on four
cards, a 27B GEMM tuning table that survives upgrades, and bug fixes. 2.1.0 brought
[dynamic conversation slots](#conversations-at-once-dynamic-slots) (set only a max; idle conversations give their
memory back) and Qwen3.8-27B on one card with the DFlash2 drafter by default. 2.0.0 brought Windows support with an
installer, a local chat and a control panel ([Windows](docs/windows.md)) and Qwen4-35B-A3B on one 8-16 GB card
([small-VRAM mode](docs/models/qwen4-35b-a3b.md#small-vram-mode-one-8-12-or-16-gb-card)). What changed in every release: [releases page](https://github.com/bpx03/QEngine/releases).

## Documentation

<a id="contents"></a>Everything beyond the quick start is in these pages:

- Models: [Qwen4-35B-A3B](docs/models/qwen4-35b-a3b.md), [Qwen3.8-Flash-Next](docs/models/qwen3.8-flash-next.md), [Qwen3.8-27B](docs/models/qwen3.8-27b.md), [DeepSeek-V4.1-Flash](docs/models/deepseek-v4.1-flash.md), [GLM-5.3-Flash](docs/models/glm-5.3-flash.md), [gpt-oss-120B](docs/models/gpt-oss-120b.md), [Inkling-2-Mini](docs/models/inkling-2-mini.md)
- [Hardware and interconnect](docs/hardware.md): GPUs and smaller cards, GPU P2P, parallel modes, the link probe, host
  memory, operating system
- [API and serving behaviour](docs/api.md): endpoints, tool calls, sampling, thinking budget, empty replies, timings, images,
  steering, scheduling, agents, failure handling, logs
- [Benchmarks](docs/benchmarks.md): method, quality (KL, 8-pack), measuring your own setup
- [Advanced settings](docs/advanced.md): common settings, tuning, failure handling, disk cache, the
  Flash-Next model build, activation steering, measurements, the troubleshooting table, repository layout and tests
- [Bring your own model](docs/convert.md): `tools/qengine_convert.py` converts a fine-tune, a LoRA adapter or a
  W4A16 export into a checkpoint QEngine serves at the official speed, and measures it (quality report)
- [Checkpoint formats](docs/formats.md): the file layouts of the 27B, Flash-Next and Qwen4 checkpoints (INT4, INT8, NF4,
  kf, INT6, the n-gram table, side files) and `tools/qengine_convert.py verify`, which checks a directory against them
- [Changelog](#changelog)

## Quick start

On Windows, use the installer instead: [Windows](docs/windows.md). On Linux you need RTX 3000, 4000 or 5000 series cards (how many depends on the model: the cards column of the
[model table](#models); see [Hardware](#hardware-and-interconnect)), an NVIDIA driver with CUDA 13.1
support, and enough host RAM (Flash-Next: about 140 GB for the full defaults; with less, the start-up sizes its host
memory to the machine, and it starts with about 28 GB free; see [Host memory](docs/hardware.md#host-memory-flash-next)).

### 1. Get a model

The `hf` command comes with the Hugging Face hub client: `pip install -U "huggingface_hub[cli]"`.

```bash
# Qwen3.8-Flash-Next: my checkpoint is the supported way to run it (~129 GB, ready to run: converted weights,
# INT8 n-gram table and three small files)
hf download bpx03/Qwen3.8-Flash-Next-QEngine --local-dir models/Qwen3.8-Flash-Next-QE-INT4
# (the previous, 1.3.4 weights: add --revision v1.3.4; see docs/models/qwen3.8-flash-next.md)

# Qwen3.8-27B (incl. its MTP head); two small tuned files are fetched automatically at the first start
hf download RedHatAI/Qwen3.8-27B-INT4 --local-dir models/Qwen3.8-27B-INT4
# other 27B W4A16 packs (AutoRound / GPTQ / compressed-tensors) convert exactly with tools/import_checkpoint.py:
# docs/models/qwen3.8-27b.md#importing-autoround--gptq--compressed-tensors-checkpoints-27b
```

The other four models: see "Model files" on their pages ([DeepSeek-V4.1-Flash](docs/models/deepseek-v4.1-flash.md#how-it-runs),
[GLM-5.3-Flash](docs/models/glm-5.3-flash.md#how-it-runs), [gpt-oss-120B](docs/models/gpt-oss-120b.md#how-it-runs),
[Inkling-2-Mini](docs/models/inkling-2-mini.md#how-it-runs)).

### 2a. Run with Docker

Requirements on the host: the NVIDIA driver and the
[NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/). One image serves all
models; it picks the engine from the model's `config.json` (DeepSeek-V4.1-Flash: from the GGUF files).

```bash
docker run -d --name qengine --restart unless-stopped --gpus all --ipc=host --ulimit memlock=-1 \
  -p 127.0.0.1:8080:8080 -p 127.0.0.1:9393:9393 \
  -v /path/to/models:/app/models:ro -v qengine-cache:/root/.cache/qengine \
  -e QE_MODEL=/app/models/Qwen3.8-Flash-Next-QE-INT4 \
  ghcr.io/bpx03/qengine:latest
```

- Without `QE_MODEL` the container serves `/app/models/Qwen3.8-27B-INT4`.
- The API listens on 127.0.0.1 only, as the source start does. To reach it from other machines, publish it as
  `-p 8080:8080` (all interfaces) and put a firewall or an authenticating proxy in front: the server has no API keys.
- `--restart unless-stopped` matters: after a stalled GPU the server exits with code 75 and relies on a restart (see
  [Failure handling](docs/api.md#serving-behaviour)).
- The image has its own init (tini), so the server is not PID 1: `docker stop` ends it cleanly, its exit code is the
  container's (an abort is 134), and `-e QE_CORE_DUMP=1` keeps a core dump of a crash. `--init` is not needed (it
  does no harm).
- Images: `latest` / `2.4.0` (text only) and `vision` / `2.4.0-vision` (with the image encoder). Earlier: `2.3.0`, `2.3.0-vision`, `2.2.0`, `2.2.0-vision`, `2.1.0`, `2.1.0-vision`, `2.0.0`, `2.0.0-vision`, `1.7.4`, `1.7.4-vision`, `1.7.3`, `1.7.3-vision`, `1.7.2`, `1.7.2-vision`, `1.7.1`, `1.7.1-vision`, `1.7.0`, `1.7.0-vision`, `1.6.2`, `1.6.2-vision`, `1.6.1`, `1.6.1-vision`, `1.6.0`, `1.6.0-vision`, `1.5.1`, `1.5.1-vision`, `1.5.0`, `1.5.0-vision`, `1.3.6`, `1.3.6-vision`, `1.3.5.9`, `1.3.5.9-vision`, `1.3.5.8`, `1.3.5.8-vision`, `1.3.5.7`, `1.3.5.7-vision`, `1.3.5.6`, `1.3.5.6-vision`, `1.3.5` and `1.3.5-vision`; experimental `1.3.5.5`, `1.3.5.5-vision`, `1.3.5.4`, `1.3.5.4-vision`, `1.3.5.3`, `1.3.5.3-vision`, `1.3.5.2`, `1.3.5.2-vision`, `1.3.5.1`, `1.3.5.1-vision`.
  Earlier releases stay available under their version tags.
- `QE_GPUS=0,2` picks the GPUs (host ids with `--gpus all`; default: every GPU in the container, Inkling-2-Mini one;
  `QE_DEVICES`, if set, wins over `QE_GPUS`). Settings are environment variables
  (`-e FLASH_PAR=pp`); anything after the image name, or `QE_EXTRA_ARGS`, goes to the server (`--think 0`,
  `--vision 1`).
- Keep the `qengine-cache` volume: it holds the GEMM tuning table, the downloaded 27B files and the stats.
- `--ipc=host` and `--ulimit memlock=-1` are needed for the pinned host memory. On SELinux hosts (Fedora, RHEL) add
  `--security-opt label=disable`.
- Port 8080: the API. Port 9393: monitoring dashboard, `/api/stats`, Prometheus `/metrics`.
- Compose: `QE_MODELS_DIR=/path/to/models docker compose up -d` (see `docker-compose.yml`). It builds the image
  from this checkout (it does not pull `ghcr.io/bpx03/qengine`) and serves the 27B; for Flash-Next add
  `QE_MODEL: /app/models/Qwen3.8-Flash-Next-QE-INT4` under `environment:`. It passes `QE_GPUS` and `QE_DEVICES`
  from your shell (`QE_DEVICES=0,2 docker compose up -d`); with neither set it uses every GPU, as `docker run` does.
  Unlike the `docker run` line above, it publishes the API on **all interfaces** (`QE_HOST_PORT`, default 8080) and the monitoring on 127.0.0.1
  (`QE_METRICS_HOST_PORT`, 9393). The server has no API keys, so anyone who can reach that port can use it: set
  `QE_HOST_PORT=127.0.0.1:8080` to keep it on this machine, or put it behind a firewall or an authenticating proxy.
  `QE_VISION_BUILD=0` builds the text-only image, `QE_REVISION` sets the build hash.
- DeepSeek-V4.1-Flash, GLM-5.3-Flash, gpt-oss-120B and Inkling-2-Mini: the mount and the settings are under
  "Docker" on each model page. The DSV4, GLM, gpt-oss and Inkling engines add cuBLAS to the image.
- Build it yourself: `docker build -t qengine .` (with vision), `--build-arg VISION=0` (text only),
  `--build-arg CUDA_ARCHS=86` (RTX 3090 code only, faster build), `--build-arg REVISION=$(git rev-parse HEAD)` (the
  build hash the monitoring headers show; without it they say `build unknown`). A rebuild on the same machine
  recompiles only the changed engine files (compiler cache in a BuildKit cache mount; `docker builder prune` clears it).

### 2b. Or build from source

Requirements: CUDA Toolkit **13.1**, CMake ≥ 3.24 and Ninja (or Make), a host compiler nvcc 13.1 accepts (it
rejects GCC 16; `CMakeLists.txt` uses `/usr/bin/g++-15` when present, otherwise pass e.g.
`-DCMAKE_CXX_COMPILER=g++-14 -DCMAKE_CUDA_HOST_COMPILER=g++-14`), Python 3.12.

```bash
cmake -B build -G Ninja
cmake --build build                          # -> build/libqengine.so (27B), build/libqflash.so + build/flash_run (Flash-Next)
python3 -m pip install -r requirements.txt   # torch: install the CUDA build matching your driver (see the file)
```

A source build contains code for the GPUs of the machine it is configured on (their compute capabilities from
`nvidia-smi`; the cmake output names them), always plus RTX 3090 code (sm_86). To build for other cards, name
them: `cmake -B build -G Ninja -DCMAKE_CUDA_ARCHITECTURES="86;120"` (or `"86;89;120"`, or just `120`).

```bash
server/run.sh 8080 --model models/Qwen3.8-Flash-Next-QE-INT4   # Flash-Next on every GPU present, API on 127.0.0.1:8080
server/run.sh 8080                                             # Qwen3.8-27B (the default model directory)
python3 server/app.py --help                                   # all command-line options
```

### 3. Recipes by card count

| setup | command (source; Docker: the same variables with `-e`, GPUs with `QE_GPUS`) | notes |
|---|---|---|
| 3 cards (tuned) | `server/run.sh 8080 --model <dir>` | the default: every GPU present (`nvidia-smi -L`); on a machine with more cards, `QE_DEVICES=0,1,2` picks three |
| 2 cards | `QE_DEVICES=0,2 server/run.sh 8080 --model <dir>` | Flash-Next keeps about half of its experts in host RAM; the 27B serves 16 slots, as on 3 cards (`QE_MAX_SEQS=32` for 32) |
| 1 card (27B only, experimental) | `QE_DEVICES=0 server/run.sh 8080` | since 2.1 the [DFlash2](docs/models/qwen3.8-27b.md#dflash2-block-drafter-27b-on-when-it-fits) drafter with the largest context that fits next to it (166,912 tokens on my 24 GB card); `--max-ctx 204800` gives the whole 204,800 tokens with MTP drafts (`QE_DRAFTER=mtp` too); `QE_MAX_SEQS` takes 1 to 32 (default 16; a slot's state is taken from the KV pool only while it is used, so the max costs no context) |
| a card also drives a desktop | Flash-Next `FLASH_EC_MARGIN_MB=256,2048,256`; 27B `QE_RESERVE_GB=1.5,3,1.5` | more free VRAM on that card (values in GPU order) |
| 4 or more cards (Flash-Next) | `QE_DEVICES=0,1,2,3 server/run.sh 8080 --model <dir>` | exactly 4 equal cards with verified P2P: `tp`, otherwise a pipeline (`pp`); see [4 or more cards](docs/hardware.md#4-or-more-cards) |
| long documents, short answers (Flash-Next) | `FLASH_PAR=pp` | pipeline mode: faster long prompts, slower single-stream decode |
| many long conversations (Flash-Next) | `FLASH_KV=ram FLASH_KV_RAM_TOKENS=4M` | KV cache in host RAM, ~74K tokens per GB |
| more KV per GB (Flash-Next) | `FLASH_KV_BITS=4` | 4-bit KV cache: 7,488 instead of 13,520 bytes per token (~134K tokens per GB with `FLASH_KV=ram`); see [Host memory](docs/hardware.md#host-memory-flash-next) |
| small cards, more context (27B) | `QE_KV_BITS=4` | 4-bit KV cache: about 1.5x the context on 8-12 GB cards; see [Smaller cards](docs/hardware.md#gpus) |
| small cards, more context (Qwen4-35B-A3B) | `FLASH_KV_BITS=4` | 4-bit KV cache: 7,040 instead of 12,144 bytes per token; one 8 GB card 106,496 instead of 57,344 tokens of context, 2 x 24 GB 1.45M instead of 0.84M tokens of KV pool per card; next-token KL against BF16 0.0742 instead of 0.0717; see [the model page](docs/models/qwen4-35b-a3b.md#smaller-kv-cache-4-bit-opt-in) |

The first start on a new card count tunes the GEMMs and caches the table in `~/.cache/qengine`.

### 4. First request

```bash
curl -s http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "qwen3.8-flash-next-qengine",
  "messages": [{"role": "user", "content": "Write a haiku about PCIe."}],
  "max_tokens": 1024
}'
```

The served names are `qwen3.8-flash-next-qengine`, `qwen3.8-27b-qengine`, `qwen4-35b-a3b-qengine` (checkpoint B: `qwen4-35b-a3b-qengine-int4`) (and `deepseek-v4.1-flash-qengine`, `glm-5.3-flash-qengine`, `gpt-oss-120b-qengine`, `inkling-2-mini-qengine`; `--served-name` changes it).
For **Claude Code**, set `ANTHROPIC_BASE_URL=http://127.0.0.1:8080` and `CLAUDE_CODE_ATTRIBUTION_HEADER=0`.

### 5. Behind llama-swap (or another model switcher)

I run QEngine behind [llama-swap](https://github.com/mostlygeek/llama-swap) myself. A source build:

```yaml
healthCheckTimeout: 900          # the first start of a model takes longer (see below)
models:
  qwen3.8-flash-next-qengine:
    cmd: bash -c 'cd /path/to/QEngine && exec server/run.sh ${PORT} --model /path/to/models/Qwen3.8-Flash-Next-QE-INT4'
    checkEndpoint: /health
  qwen3.8-27b-qengine:
    cmd: bash -c 'cd /path/to/QEngine && exec server/run.sh ${PORT} --model /path/to/models/Qwen3.8-27B-INT4'
    checkEndpoint: /health
```

The Docker form (the switcher stops the container by name):

```yaml
  qwen3.8-flash-next-qengine:
    cmd: >
      docker run --rm --name qengine-fn --gpus all --ipc=host --ulimit memlock=-1
      -p 127.0.0.1:${PORT}:8080 -v /path/to/models:/app/models:ro -v qengine-cache:/root/.cache/qengine
      -e QE_MODEL=/app/models/Qwen3.8-Flash-Next-QE-INT4 ghcr.io/bpx03/qengine:latest
    cmdStop: docker stop -t 60 qengine-fn
    checkEndpoint: /health
```

- `exec` matters: it makes the server the process the switcher stops, so a stop ends the engine and frees the cards.
- `GET /health` answers only once the model is loaded and the API is up, so it is the readiness check.
- Every response carries llama.cpp-style `timings` (prompt and decode rates, cached tokens, draft counters), so
  llama-swap's activity page shows each request's speed ([per-request timings](docs/api.md#per-request-timings)).
- A start takes longer the first time on a machine: the GEMMs are tuned for the card count, the 27B downloads its
  tuned MTP head and draft ranking and the DFlash2 drafter (about 1.28 GB), Qwen4-35B-A3B its DFlash2 drafter (about
  0.79 GB) when the model directory has none, and with `--lsa` the index map. All of it is cached in `~/.cache/qengine`
  (Docker: keep the `qengine-cache` volume), so later starts skip it.
- The 27B and Flash-Next lock the cards they use. A second one of them that starts while the first is still exiting
  waits up to `QE_GPU_LOCK_WAIT_S` (60 s) and then stops with the first one's pid and command line. GLM-5.3-Flash,
  DeepSeek-V4.1-Flash, gpt-oss-120b and Inkling-2-Mini take no lock: nothing stops one of them on cards already in
  use. So the switcher must stop one QEngine model before it starts another on the same GPUs (llama-swap does that by default: one model at a time).
  Two models side by side need separate cards (`QE_DEVICES`, Docker `QE_GPUS`).

## Conversations at once (dynamic slots)

Since 2.1, Qwen4-35B-A3B and Qwen3.8-Flash-Next use dynamic conversation slots. You set only the most conversations
that run at once (`FLASH_MAX_SEQS`, on Windows the panel's "Max conversations at once"); the rest is automatic:

- The server starts with one active slot. A new conversation gets another slot only when it needs one: when every
  other conversation is busy, when an idle one is likely to come back soon (an agent between tool calls), or when the
  expert cache has memory to spare. Otherwise it takes over the slot of an idle conversation.
- A slot without a conversation gives its memory to the model's expert cache, so a high max costs little speed.
  On one 8 GB card (Linux) the slots beyond the first don't even take memory until they are first used, so the max no
  longer costs context.
- An idle conversation that gives up its slot moves to the host-RAM archive, and its next turn is restored from there.
  It is never lost for this: when its copy would not fit in the archive (or the archive is off), it keeps its slot and
  the new conversation gets a fresh one instead.
- Beyond the max, new requests wait in the queue, as before.
- Qwen4-35B-A3B holds up to 32 conversations by default on one or two 24 GB cards (16 elsewhere, and on one card with
  `--max-ctx` above 262,144), and above 16 they decode in one batched step of up to 64 rows (`FLASH_BATCH_ROWS`)
  instead of two groups of 16. Each conversation's recurrent (DeltaNet) state is kept in fp16 between steps
  (`FLASH_STATE16=0` keeps fp32): half the bytes every batched step reads and writes, and half the memory per
  conversation, so one card keeps its experts resident with 32 conversations. Total output at 32 concurrent short
  requests is about 23 % higher than in 2.3 on one RTX 3090 and about 21 % higher on two (TP2); single-request speed
  and first-token time are unchanged. Over 8,192-token generations the fp16 state differs from fp32 less than two fp32
  runs with a different batch size differ from each other.
- Inkling-2-Mini on one card works the same way with `INK_SLOTS` as the max (8 by default now): a slot's fixed state
  (~0.34 GB) is taken from the KV pool only while the slot is used, so one conversation keeps 122,848 tokens of context
  at the max of 8 instead of 62,432 (`INK_DYN_SLOTS=0`: the fixed slots of 2.0).
- Qwen3.8-27B works the same way with `QE_MAX_SEQS` as the max: a slot's recurrent state is taken from the KV pool's top
  only while the slot is used, so the KV pool at the default max of 16 holds 1,374,208 tokens on 3 cards (2.0: 1,229,824),
  815,104 on 2 (623,616), and one card serves 204,800 tokens per conversation instead of 57,344 (`QE_SLOT_LAZY=0`: 2.0). On one card the
  default since 2.1 is the DFlash2 drafter with the context that fits next to it (166,912 tokens; one conversation
  +21-22 % faster); `--max-ctx 204800` gives the whole 204,800 with MTP.

What it gave on my machine (one RTX 3090 limited to 16 or 8 GB, December 8-9, 2026, against the 2.0 behaviour):
after 16 one-shot conversations on 16 GB, the expert cache keeps 11,327 slots instead of 9,618 (decode about 3 %
faster), and 15,040 instead of 10,650 with the KV cache in host RAM (`FLASH_KV=ram`, decode 9-11 % faster); one 8 GB
card with `FLASH_KV=ram` decodes one conversation at 86.4-86.6 instead of 76.4 tok/s; on 8 GB (Linux) the context at
start is 57,344 tokens instead of 40,960, also with the max at 16, which did not start before. The switches are under
[Advanced settings](docs/advanced.md#qwen38-flash-next) (`FLASH_DYN_SLOTS`, `FLASH_SLOT_LAZY`); details in
[Serving behaviour](docs/api.md#serving-behaviour).

## Bring your own model

`tools/qengine_convert.py` ([guide](docs/convert.md)) converts your own Qwen4-35B-A3B fine-tune, or a PEFT LoRA adapter
on the base, into the layout of an official checkpoint (A-KF by default; A, A-INT6, B), so it runs with the same kernels
at the same speed:

- **fast** (CPU, numpy): tensors your fine-tune left unchanged keep my calibrated codes; only the changed ones are
  quantized again. Enough for LoRAs and abliterations.
- **quality** (`--mode quality`, reference venv, CPU or one GPU): the changed experts get GPTQ codes with the official
  recipe, from the layer-mean Hessians published in each official checkpoint's `qengine-assets/` folder (`--hessians`,
  no forward of your model) or from a calibration forward of your model on a public calibration set (`--calib`). For
  full fine-tunes.
- **report**: KL against your BF16 model (+ LoRA), how much of your edit survived next to the official checkpoint, a
  real server start, drafter acceptance and c=1 speed, and a verdict (PASS / WARN / FAIL).

It also imports Qwen3.8-27B W4A16 exports (GPTQ, AutoRound, compressed-tensors), Qwen3.8-Flash-Next AutoRound exports
and Qwen4-35B-A3B AutoRound / GPTQ W4A16 exports (quantized MTP layer included) exactly (the integer codes kept word for
word). Everything is checked and refused before a byte is written; the
output carries a record of what was done (`qengine_convert.json`). The formats are documented in
[Checkpoint formats](docs/formats.md).

```bash
python3 tools/qengine_convert.py convert --src models/Qwen4-35B-A3B --lora my-lora \
    --base models/Qwen4-A-KF --out models/my-model    # models/Qwen4-A-KF: the official A-KF download (guide)
```

## Hardware and interconnect

QEngine is tuned on 3× RTX 3090 with GPU P2P and plenty of host RAM, but it adapts by itself to machines that differ
from that:

- **no P2P** (stock driver, x4 / x8 slots, dual-socket or NUMA): both engines exchange through pinned host memory by
  DMA, close to the P2P speed ([details](docs/hardware.md#with-and-without-gpu-p2p));
- **long prompts on slow links**: `FLASH_PAR=pp`, a layer pipeline, picked automatically where it wins
  ([Parallel mode](docs/hardware.md#parallel-mode-flash-next-flash_par));
- **small host RAM** (e.g. 64-96 GB): the host-memory plan adapts, with no swapping at the defaults
  ([Host memory](docs/hardware.md#host-memory-flash-next));
- **mixed or uneven cards**: a per-card calibration and a layer split by speed;
- **4 or more cards**: see [4 or more cards](docs/hardware.md#4-or-more-cards); `FLASH_PAR=pptp` is experimental;
- **small cards** (8-16 GB): Qwen4-35B-A3B runs on one such card, or on two cards whose smaller one has 8-12 GB (mixed pairs too), in an automatic small-VRAM mode ([model page](docs/models/qwen4-35b-a3b.md#small-vram-mode-one-8-12-or-16-gb-card)); since 2.2 also with only 16-24 GB of host RAM, with the experts read from an NVMe drive; the others: [Smaller cards](docs/hardware.md#gpus);
- **RTX 3000, 4000 and 5000 series**: built in, nothing to set ([what has run where](docs/hardware.md#gpus)).

If a setup like this is still slow or misbehaves, please open an issue with the start-up log, started with
`FLASH_BOX_REPORT=1` (it adds `[box]` lines on each card and link; on 4 or more cards they are on by default): those,
the `[qflash] parallel mode` line and the `host RAM plan` line are what I need to look into it.

Details, on [docs/hardware.md](docs/hardware.md):

- <a id="gpus"></a>[GPUs](docs/hardware.md#gpus): what has run where, cards per model, smaller cards, the 27B 4-bit KV cache, GPU selection
- <a id="with-and-without-gpu-p2p"></a>[With and without GPU P2P](docs/hardware.md#with-and-without-gpu-p2p)
- <a id="parallel-mode-flash-next-flash_par"></a>[Parallel mode (Flash-Next, `FLASH_PAR`)](docs/hardware.md#parallel-mode-flash-next-flash_par), <a id="4-or-more-cards"></a>[4 or more cards](docs/hardware.md#4-or-more-cards)
- <a id="link-probe-and-flash_comm--qe_comm"></a>[Link probe and `FLASH_COMM` / `QE_COMM`](docs/hardware.md#link-probe-and-flash_comm--qe_comm), NUMA
- <a id="host-memory-flash-next"></a>[Host memory (Flash-Next)](docs/hardware.md#host-memory-flash-next): the host-RAM plan, the Flash-Next 4-bit KV cache, overrides
- <a id="operating-system"></a>[Operating system](docs/hardware.md#operating-system)

## Feature matrix

The seven engines don't all do the same things. This table is what each one supports today (✅ yes, 🟡 partly, ❌ no).

| feature | Qwen3.8-27B | Qwen4-35B-A3B | Qwen3.8-Flash-Next | DeepSeek-V4.1-Flash | GLM-5.3-Flash | gpt-oss-120B | Inkling-2-Mini |
|---|---| --- |---|---|---|---|---|
| Tool calls, streaming, OpenAI + Anthropic APIs | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| Structured output (`response_format`) | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ❌ HTTP 400 |
| `tool_choice` required / named / none | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | 🟡 none only (the reply ends at its first call) |
| `logprobs` | ✅ | ✅ | ✅ | ❌ HTTP 400 | ✅ | ❌ HTTP 400 | ❌ HTTP 400 |
| Presence / frequency penalty | ✅ | ✅ | ✅ | ❌ ignored | ❌ ignored | ✅ | ✅ |
| Thinking budget | ✅ | 🟡 approximate (a budget of 64 used 90 reasoning tokens) | ✅ | ✅ | ✅ | ✅ | ❌ ignored |
| Thinking off | ✅ | ✅ | ✅ | ✅ | ✅ | 🟡 always reasons (effort low) | 🟡 effort `none`: a short thought remains |
| Images (`--vision 1`) | ✅ | ✅ (weights in host RAM until an image comes) | ✅ | ❌ | ❌ | ❌ | ❌ |
| Activation steering | ✅ | 🟡 path present, no vector shipped (untested) | ✅ | ✅ | ✅ | ❌ | ✅ |
| Per-request `timings` in responses ([API](docs/api.md#per-request-timings), since 2.2) | ✅ + draft counters | ✅ + draft counters | ✅ + draft counters | ✅ | ✅ | ✅ | ✅ + draft counters |
| Thinking loop guard (a short token cycle inside the thinking gets the thinking closed; [API](docs/api.md#serving-behaviour), since 2.2) | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ❌ (no thinking budget) |
| Prefix cache, shared system prompt | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| Idle conversations in host RAM | ✅ | ✅ | ✅ | ✅ | ✅ (8 at once, one decodes at a time) | ✅ | ✅ |
| [Dynamic conversation slots](#conversations-at-once-dynamic-slots) (set only a max, since 2.1) | ✅ (with the VMM KV pool, `QE_VRAM_ADAPT`; Linux only, Windows keeps fixed slots) | ✅ (not with `FLASH_PAR=pp`) | ✅ (not with `FLASH_PAR=pp` / `pptp`) | not needed (virtual slots, almost no VRAM each) | not needed (virtual slots, almost no VRAM each) | ❌ fixed slot count | ✅ one card (on 2-3 cards every slot is reserved; a slot costs little there) |
| Disk cache (`--disk-cache`) | ✅ | ✅ | ✅ | ❌ | ❌ | ❌ | ❌ |
| Write after every reply (`--disk-eager`, opt-in) | ✅ | 🟡 untested | ✅ | ❌ | ❌ | ❌ | ❌ |
| KV cache in host RAM (`FLASH_KV=ram`) | ❌ | 🟡 tested in small-VRAM mode (one 8 GB card); not with `FLASH_PAR=pp` | ✅ | ❌ | ❌ | ❌ | ❌ |
| Smaller K/V formats (opt-in) | ✅ 4-bit | ✅ 4-bit (`FLASH_KV_BITS=4`) | ✅ 4-bit | ❌ | ❌ | ✅ FP8, 12-bit K | ❌ |
| Dense weight form choice (`--dense-weights`) | ❌ | 🟡 by checkpoint (A INT8 / B INT4) | ❌ | ❌ | ❌ | ❌ | ✅ `int8` (GPTQ) / `g15` (original weights, lossless) |
| Max context (default) | 256K, 1M with YaRN | 262K, up to 1M with `--max-ctx 1M` (2 cards) | 256K, 1M with YaRN + KV in RAM | 256K | 256K | 128K | 1M, served up to the KV pool (~565K on 2 cards with INT8 dense weights, ~544K lossless; ~126K on one card, ~117K lossless) |
| Parked replies beyond the seats (`--park`) | ✅ | ❌ (needs 3+ cards) | ✅ (3+ cards) | ❌ | ❌ | ❌ | ✅ opt-in (`--park 1`) |
| Drafts | MTP, DFlash2 (drafters with their own config.json, BF16 ones too, since 2.3), lookup | DFlash2 (default; downloaded on the first start when the model folder has none, since 2.4; 0-7 drafts per step from the drafter's confidence since 2.3) + MTP, lookup | MTP, lookup | DSpark | MTP | prompt lookup | DSpark |
| Lookup drafts with `FLASH_PAR=pp` (`FLASH_PP_LOOKUP=1`, opt-in, since 2.3) | ❌ | ✅ | 🟡 same code, untested | ❌ | ❌ | ❌ | ❌ |
| Low-bit n-gram table (`FLASH_NGRAM=q6`, opt-in, since 2.3; [advanced](docs/advanced.md#low-bit-n-gram-table)) | ❌ | 🟡 decoder unit-tested, no server run here | ✅ | ❌ | ❌ | ❌ | ❌ |
| Sparse attention for long prompts | ✅ LSA (opt-in) | built in | built in | built in | built in | ❌ | ❌ (sliding window on most layers) |
| Cards | 3 (tuned), 2, 1 (experimental); 4 accepted, untested | 1, or 2 (TP2 + D3 prefill; `--replicas 2`), or 3 (default: TP2 + a one-card engine, faster with several conversations, one stream alone about 18 % slower; `--replicas 0`: TP3); one 8-16 GB card or two cards whose smaller one has 8-12 GB (TP2) in small-VRAM mode | 2-4 TP, more in PP | 3 | 3 (2 with fewer expert slots; 4 since 2.2, untested) | 3 (2-4 accepted, untested) | 1 by default, 2-3 TP with `QE_DEVICES` (needs P2P) |
| Without GPU P2P | ✅ | ✅ (plain TP2; D3 prefill needs P2P) | ✅ | ✅ | ✅ | ✅ | 🟡 one card only |
| One 8-16 GB card | ❌ | ✅ small-VRAM mode (automatic, slower) | ❌ | ❌ | ❌ | ❌ | ❌ |
| Experts from disk when host RAM is short (since 2.2) | ❌ | ✅ small-VRAM mode, 1 or 2 cards (automatic; NVMe recommended; tested on Linux) | ❌ | ❌ | ❌ | ❌ | ❌ |
| Windows (installer, [docs/windows.md](docs/windows.md)) | ✅ | ✅ | ✅ | ❌ | ❌ | ❌ | ❌ |
| Docker image | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| [Bring your own model](docs/convert.md) (`qengine_convert.py`) | 🟡 W4A16 imports (exact) | ✅ BF16 fine-tunes + LoRA adapters (fast / quality), quality report, W4A16 imports (exact) | 🟡 AutoRound W4A16 imports (exact) | ❌ | ❌ | ❌ | ❌ |

`n > 1`, `logit_bias` and `parallel_tool_calls: false` are ignored on every model.

Inkling-2-Mini with thinking off, its dense weight forms and its slots: [model page](docs/models/inkling-2-mini.md#thinking-off-dense-weights-and-slots).

At start the server logs one `[settings]` line for every flag or environment variable that is set but does nothing for
the loaded model, e.g. `FLASH_KV=ram is set but has no effect for gpt-oss-120B (KV stays in VRAM ...)`. A request
parameter the model doesn't support gets one `[api]` line the first time it shows up; the request is then served as
the table says (ignored, or HTTP 400).

## Troubleshooting and FAQ

**An agent stops early, or a benchmark scores tasks as zero.**

- Look for `WARNING empty reply` in the log. A reasoning-only turn ends many agent loops. Non-streamed requests are
  resampled (`--empty-retry`); streamed ones cannot be. If the line says `finish length` and `</think> no`, the reply
  ran out of `max_tokens` while thinking: set a thinking budget (`--thinking-budget`, or per request) or raise
  `max_tokens`.
- Check the context. Agent prompts grow large (AutomationBench sales reaches 94K tokens); a harness ends a task when a
  prompt no longer fits. In a replay of AutomationBench sales (November 1, 2026), a 32K-token context cut 48 of 100
  tasks and left 40 at zero, against 6 with the default 262K. Check `max_model_len` in `/v1/models`: `--max-ctx`,
  a small `QE_MAX_SEQS` or a single card lower it, and so can a proxy in between.
- `history: ... reasoning only; left out of the prompt` is informational, not an error.

**No P2P (stock driver, dual-socket server, cloud box).** Nothing to set: both engines detect it and use host-staged
exchanges (see [With and without GPU P2P](docs/hardware.md#with-and-without-gpu-p2p)). For long-prompt work on Flash-Next try
`FLASH_PAR=pp`, which needs no fast link.

**Long prompts fail with `non-finite values`, or the log shows `GUARD` lines.** Set `FLASH_COMM=ce` (27B:
`QE_COMM=ce`) and report the `[comm]` start-up lines.

**Slow decode, or poor scaling with concurrent requests, on a board with a high P2P co-run tax.** See the end of
[Link probe](docs/hardware.md#link-probe-and-flash_comm--qe_comm).

**`not enough GPU memory for a KV cache` (27B).** Too many slots for the free VRAM, e.g. on one card: lower
`QE_MAX_SEQS`, leave `--vision` off.

**A desktop on one of the cards stutters.** Flash-Next `FLASH_EC_MARGIN_MB=256,2048,256`, 27B
`QE_RESERVE_GB=1.5,3,1.5` (the larger value at that card's position).

**The server says another engine holds the GPU.** Each card serves one engine process. Stop the other one, or wait if
it is still exiting after a crash; check `dmesg` for Xid lines.

**The server restarted with exit code 75.** The engine stalled (`collective timeout`) or the watchdog saw no progress
(`[hang]`). The open requests got an error first. Please report the log, which holds the diagnostics.

**Does it run on Windows?** Yes, with the installer: Qwen4-35B-A3B, Qwen3.8-Flash-Next and Qwen3.8-27B ([Windows](docs/windows.md)). The other models are Linux only. WSL2 / Docker Desktop is untested: WSL2 has no GPU P2P and limits pinned host memory.

**Is greedy output reproducible?** Per engine, and the settings for it: [docs/advanced.md](docs/advanced.md#is-greedy-output-reproducible).

More symptoms and log lines: [docs/advanced.md](docs/advanced.md#troubleshooting).

## Model details

Each model has its own page now; these headings keep older links working.

### Qwen4-35B-A3B

[docs/models/qwen4-35b-a3b.md](docs/models/qwen4-35b-a3b.md): how it runs on one or two cards, the two checkpoints, D3 prefill for long prompts, images, settings, benchmarks, limits.

### Qwen3.8-Flash-Next

[docs/models/qwen3.8-flash-next.md](docs/models/qwen3.8-flash-next.md): how it runs, model files, precision, context up to 1M, KV cache in host RAM, settings, benchmarks.

### Qwen3.8-27B

[docs/models/qwen3.8-27b.md](docs/models/qwen3.8-27b.md): verify head, release files, <a id="dflash2-block-drafter-27b-on-when-it-fits"></a>[DFlash2 block drafter](docs/models/qwen3.8-27b.md#dflash2-block-drafter-27b-on-when-it-fits), <a id="int8-weights-27b-opt-in-experimental"></a>[INT8 weights](docs/models/qwen3.8-27b.md#int8-weights-27b-opt-in-experimental), <a id="long-documents-27b-opt-in"></a>[long documents](docs/models/qwen3.8-27b.md#long-documents-27b-opt-in), settings, benchmarks. <a id="both-models-context-and-the-kv-archive"></a>Context and the KV archive of both Qwen models: [docs/api.md](docs/api.md#both-models-context-and-the-kv-archive).

### DeepSeek-V4.1-Flash

[docs/models/deepseek-v4.1-flash.md](docs/models/deepseek-v4.1-flash.md)

### GLM-5.3-Flash

[docs/models/glm-5.3-flash.md](docs/models/glm-5.3-flash.md)

### gpt-oss-120B

[docs/models/gpt-oss-120b.md](docs/models/gpt-oss-120b.md)

### Inkling-2-Mini

[docs/models/inkling-2-mini.md](docs/models/inkling-2-mini.md)

## API

[docs/api.md](docs/api.md#api): endpoints, tool calls, `tool_choice`, structured output, sampling, `logprobs`, thinking
and reasoning effort, <a id="thinking-budget-and-the-answer-tail"></a>[thinking budget and the answer tail](docs/api.md#thinking-budget-and-the-answer-tail), <a id="empty-replies-are-sampled-again"></a>[empty replies](docs/api.md#empty-replies-are-sampled-again), <a id="per-request-timings"></a>[per-request timings](docs/api.md#per-request-timings), <a id="images"></a>[images](docs/api.md#images), <a id="activation-steering"></a>[activation steering](docs/api.md#activation-steering).

## Serving behaviour

[docs/api.md](docs/api.md#serving-behaviour): scheduling, agents, the KV pool under pressure, speculative decoding, loops,
turn end, template markers, failure handling, logs, monitoring.

## Settings

<a id="both-models"></a>Common settings: [docs/advanced.md](docs/advanced.md#common-settings). Per model: [Qwen4-35B-A3B](docs/models/qwen4-35b-a3b.md#settings), <a id="qwen38-flash-next-1"></a>[Qwen3.8-Flash-Next](docs/models/qwen3.8-flash-next.md#settings), <a id="qwen38-27b-1"></a>[Qwen3.8-27B](docs/models/qwen3.8-27b.md#settings), <a id="deepseek-v41-flash-1"></a>[DeepSeek-V4.1-Flash](docs/models/deepseek-v4.1-flash.md#settings), <a id="glm-53-flash-1"></a>[GLM-5.3-Flash](docs/models/glm-5.3-flash.md#settings), <a id="gpt-oss-120b-1"></a>[gpt-oss-120B](docs/models/gpt-oss-120b.md#settings), <a id="inkling-2-mini-1"></a>[Inkling-2-Mini](docs/models/inkling-2-mini.md#settings).

## Benchmarks

[docs/benchmarks.md](docs/benchmarks.md): the method. Per model: [Qwen4-35B-A3B](docs/models/qwen4-35b-a3b.md#benchmarks), <a id="qwen38-flash-next-2"></a>[Qwen3.8-Flash-Next](docs/models/qwen3.8-flash-next.md#benchmarks), <a id="qwen38-27b-2"></a>[Qwen3.8-27B](docs/models/qwen3.8-27b.md#benchmarks), <a id="deepseek-v41-flash-2"></a>[DeepSeek-V4.1-Flash](docs/models/deepseek-v4.1-flash.md#benchmarks), <a id="glm-53-flash-2"></a>[GLM-5.3-Flash](docs/models/glm-5.3-flash.md#benchmarks), <a id="gpt-oss-120b-2"></a>[gpt-oss-120B](docs/models/gpt-oss-120b.md#benchmarks), <a id="inkling-2-mini-2"></a>[Inkling-2-Mini](docs/models/inkling-2-mini.md#benchmarks).

### Quality

[docs/benchmarks.md](docs/benchmarks.md#quality): Flash-Next KL against BF16 and how to measure it, the club-3090 8-pack
of every model, AutomationBench. <a id="measure-your-own-setup"></a>[Measure your own setup](docs/benchmarks.md#measure-your-own-setup).

## Repository layout and tests

[docs/advanced.md](docs/advanced.md#repository-layout-and-tests)

## Changelog

Every release has notes on the [releases page](https://github.com/bpx03/QEngine/releases), with the fixes, new
settings and how to upgrade.

## Support

<p align="center"><a href="https://buymeacoffee.com/bpx03"><img src="https://cdn.buymeacoffee.com/buttons/v2/default-yellow.png" alt="Buy me a coffee" height="50"></a></p>

QEngine is built and tested on one machine at home, and every release goes through long benchmark, quality and
stress runs before it ships. If it saves you money or lets you run something you couldn't before, you can
[buy me a coffee](https://buymeacoffee.com/bpx03). It pays for power, disks and memory for new models, and the time
it takes to fix the bugs you report. Bug reports and benchmark results from your own hardware help just as much.

## License

QEngine is licensed under the MIT License, see [LICENSE](LICENSE). Versions up to 1.3.5.7 were released under the
PolyForm Noncommercial License 1.0.0.

The model weights are not part of this repository; they are distributed by their authors under their own licenses.
`server/templates/qwen38_syssafe.jinja` is a modified version of the model's chat template. The included steering
vector falls under the model's license (see [docs/advanced.md](docs/advanced.md#included-vector-flash-next)).

## Disclaimer

QEngine is provided "as is", without warranty of any kind, express or implied, including but not limited to
the warranties of merchantability, fitness for a particular purpose and non-infringement. As far as the law
allows, the author is not liable for any claim, damages or other liability arising from the use of the
software, including hardware damage, data loss, incorrect model output or downtime. It is experimental
software, tested on a single machine (3× RTX 3090); use it at your own risk. Benchmark results describe that
machine and may not reproduce on other hardware, drivers or software versions. See [LICENSE](LICENSE) for the
binding terms.
